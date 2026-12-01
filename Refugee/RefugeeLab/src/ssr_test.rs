//! Screen Space Reflections Test: a clean, plain floor of polished metal (metallic 1, no texture, nothing on it but its reflections),
//! with coloured boxes and pillars standing on it, bright bars floating over it, and cubes that spin and orbit. A window on the right
//! switches the reflections on and off, the temporal anti-aliasing (which averages the noise of a rough floor's reflection), picks
//! how rough the floor is (a mirror, polished, satin, brushed) and a camera (a low grazing view is where reflections are strongest),
//! and edits every setting of the effect live in the properties editor, with a debug view of the reflection alone or of how sure each hit is.
//!
//! Controls: WASD to move relative to the camera, hold the right mouse button and move to look. Shift is faster.
//! Environment: SSRT_FLOOR=0..3 (mirror, polished, satin, brushed), SSRT_VIEW=0..3 (the camera; fixed and frozen), SSRT_OFF=1 starts
//! with the reflections off, SSRT_TAA=1 starts with the temporal anti-aliasing on, SSRT_SET="Name=value;Name=value" sets properties of the
//! effect (an enum by its index) before the editor is built, SSRT_TIME=<s> fixes the animation's clock.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use refugee_engine::glam::{Quat, Vec3};
use refugee_engine::scene::{CameraComponent, LightComponent, NodeId, RenderType, SceneGraph, StaticMeshComponent, Transform};
use refugee_engine::{
    AppState, ControlId, FontRole, GameUI, IControl, IDropdown, IToggle, IVBox, IWindow, Input, KeyCode, PostProcess, PostStack, PreFrame, PropertyValue, Rect,
    Renderer3d, ShadowView, Ssr, SmartDraw, StateContext, Taa, ThemeColor, property_editor,
};

use crate::common::{back_button, new_ui, place_back};
use crate::raytrace_test::{box_mesh, textured};
use crate::render_test::FlyCamera;

const FLY_SPEED: f32 = 5.0;
const FLY_SPEED_FAST: f32 = 16.0;
const FOV_DEGREES: f32 = 55.0;
/// The floors: (name, roughness). The roughness is the material's factor (what the reflections read).
const FLOORS: [(&str, f32); 4] = [("Mirror (0.02)", 0.02), ("Polished (0.08)", 0.08), ("Satin (0.2)", 0.2), ("Brushed (0.4)", 0.4)];
/// The cameras: (name, eye, target).
const VIEWS: [(&str, [f32; 3], [f32; 3]); 4] = [
    ("Low, grazing", [0.0, 0.9, 9.5], [0.0, 1.0, -2.0]),
    ("Mid", [0.0, 2.2, 9.0], [0.0, 0.9, -2.0]),
    ("High, looking down", [0.0, 6.5, 6.0], [0.0, 0.0, -2.0]),
    ("Close, among them", [-3.0, 1.1, 2.5], [1.0, 0.9, -3.0]),
];
/// The window of controls (design units).
const WINDOW: (f32, f32, f32, f32) = (880.0, 100.0, 376.0, 540.0);

/// How a node moves.
#[derive(Clone, Copy)]
enum Motion {
    /// Spins about Y where it is.
    Spin(f32),
    /// Circles `(centre.x, centre.z)` at `radius`, `speed` radians a second, from `phase`.
    Orbit { radius: f32, speed: f32, phase: f32 },
}

struct Mover {
    node: NodeId,
    base: Vec3,
    motion: Motion,
}

struct World {
    scene: SceneGraph,
    camera: NodeId,
    fly: FlyCamera,
    movers: Vec<Mover>,
}

/// A plain box (no texture: its colour, metal and roughness are the material's factors) with its own node.
fn add_plain(scene: &mut SceneGraph, root: NodeId, name: &str, at: Vec3, half: Vec3, rotation: Quat, colour: [f32; 3], metallic: f32, roughness: f32, emissive: Option<([f32; 3], f32)>) -> Option<NodeId> {
    let mut factors = textured(metallic, roughness);
    factors.base_color = [colour[0], colour[1], colour[2], 1.0];
    if let Some((glow, strength)) = emissive {
        factors.emissive = glow;
        factors.emissive_strength = strength;
    }
    let mesh = Rc::new(box_mesh(name, Vec3::ZERO, half, factors, None));
    let id = scene.add(name, Some(root))?;
    if let Some(node) = scene.get_mut(id) {
        node.transform = Transform { translation: at, rotation, scale: Vec3::ONE };
        node.add_component(StaticMeshComponent::new(mesh));
    }
    scene.set_render_type(id, RenderType::Rasterizer);
    Some(id)
}

/// The scene: the metal floor with `roughness`, what stands on it, a sun that casts shadows, and a camera from `view`.
fn build_world(roughness: f32, view: usize) -> World {
    let mut scene = SceneGraph::new();
    let root = scene.add("Root", None).expect("root");
    let rp = RenderType::Rasterizer;
    let _ = rp;
    // The floor: a large plain slab of polished metal, nearly white, so what it reflects is what you see.
    add_plain(&mut scene, root, "Metal floor", Vec3::new(0.0, -0.05, 0.0), Vec3::new(60.0, 0.05, 60.0), Quat::IDENTITY, [0.92, 0.93, 0.96], 1.0, roughness, None);

    // The sun, and its shadows (the objects cast them on the floor).
    let sun = scene.add("Sun", Some(root)).expect("sun");
    if let Some(node) = scene.get_mut(sun) {
        let eye = Vec3::new(-12.0, 20.0, 16.0);
        node.transform = Transform::from_matrix(refugee_engine::glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y).inverse());
        let mut light = LightComponent::directional(Vec3::new(1.0, 0.95, 0.88), 3.0);
        light.casts_shadows = true;
        node.add_component(light);
    }

    // An arc of coloured pillars and boxes standing on the floor.
    let colours: [[f32; 3]; 7] = [[0.9, 0.12, 0.1], [0.95, 0.55, 0.08], [0.95, 0.85, 0.1], [0.12, 0.7, 0.2], [0.1, 0.55, 0.85], [0.25, 0.2, 0.9], [0.8, 0.2, 0.7]];
    for (k, colour) in colours.iter().enumerate() {
        let a = -1.15 + k as f32 * 0.383;
        let (x, z) = (a.sin() * 7.0, -a.cos() * 7.0 + 1.0);
        let h = 0.7 + (k % 3) as f32 * 0.55;
        add_plain(&mut scene, root, &format!("Pillar {k}"), Vec3::new(x, h, z), Vec3::new(0.45, h, 0.45), Quat::from_rotation_y(a), *colour, 0.0, 0.55, None);
    }
    // Boxes nearer the camera, of different sizes and a gold one.
    add_plain(&mut scene, root, "White box", Vec3::new(-2.0, 0.5, 1.5), Vec3::splat(0.5), Quat::from_rotation_y(0.4), [0.9, 0.9, 0.9], 0.0, 0.6, None);
    add_plain(&mut scene, root, "Gold box", Vec3::new(2.2, 0.4, 0.5), Vec3::new(0.9, 0.4, 0.5), Quat::from_rotation_y(-0.3), [1.0, 0.75, 0.25], 1.0, 0.2, None);
    add_plain(&mut scene, root, "Tall box", Vec3::new(0.2, 1.1, -2.0), Vec3::new(0.4, 1.1, 0.4), Quat::IDENTITY, [0.85, 0.85, 0.95], 0.0, 0.5, None);
    // Bright bars floating over the floor: their reflections are streaks of light.
    for (k, (colour, x)) in [([1.0, 0.25, 0.2], -4.0f32), ([0.3, 1.0, 0.4], 0.0), ([0.3, 0.5, 1.0], 4.0)].into_iter().enumerate() {
        add_plain(&mut scene, root, &format!("Light bar {k}"), Vec3::new(x, 2.6, -4.5), Vec3::new(0.08, 0.08, 1.6), Quat::IDENTITY, [0.05, 0.05, 0.05], 0.0, 0.5, Some((colour, 9.0)));
    }
    // What moves: two cubes that spin and one that circles.
    let mut movers = Vec::new();
    for (name, at, size, motion) in [
        ("Spinner 0", Vec3::new(-3.5, 0.8, -1.0), 0.6, Motion::Spin(1.1)),
        ("Spinner 1", Vec3::new(3.6, 1.0, -2.5), 0.7, Motion::Spin(-0.8)),
        ("Orbiter", Vec3::new(0.0, 0.4, -1.0), 0.35, Motion::Orbit { radius: 2.4, speed: 0.9, phase: 0.0 }),
    ] {
        if let Some(node) = add_plain(&mut scene, root, name, at, Vec3::splat(size), Quat::IDENTITY, [0.95, 0.4, 0.3], 0.0, 0.5, None) {
            movers.push(Mover { node, base: at, motion });
        }
    }

    let (_, eye, target) = (VIEWS[view].0, Vec3::from(VIEWS[view].1), Vec3::from(VIEWS[view].2));
    let fly = FlyCamera::look_at(eye, target);
    let camera = scene.add("Camera", None).expect("camera");
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform { translation: fly.position, rotation: fly.rotation(), scale: Vec3::ONE };
        node.add_component(CameraComponent::new(FOV_DEGREES, 0.1, 300.0));
    }
    scene.set_active_camera(Some(camera));
    World { scene, camera, fly, movers }
}

/// The values the window's controls are bound to.
struct Controls {
    ssr_on: Rc<Cell<bool>>,
    taa_on: Rc<Cell<bool>>,
    floor: Rc<Cell<usize>>,
    view: Rc<Cell<usize>>,
}

pub struct StateSsrTest {
    ui: Option<GameUI>,
    back: Rc<Cell<bool>>,
    back_id: Option<ControlId>,
    c: Controls,
    /// The editor's edits of the effect, taken in `on_post`.
    edits: Rc<RefCell<Vec<(&'static str, PropertyValue)>>>,
    built: bool,
    /// The index of the reflections in the post stack.
    ssr_index: Option<usize>,
    world: Option<World>,
    shown_floor: usize,
    shown_view: usize,
    frozen: bool,
    renderer: Option<Renderer3d>,
    aspect: f32,
    time: f32,
    jitter: [f32; 2],
    fps_frames: u32,
    fps_time: f32,
    fps_text: String,
    report: Option<String>,
}

impl StateSsrTest {
    pub fn new() -> Self {
        Self {
            ui: None,
            back: Rc::new(Cell::new(false)),
            back_id: None,
            c: Controls { ssr_on: Rc::new(Cell::new(true)), taa_on: Rc::new(Cell::new(false)), floor: Rc::new(Cell::new(0)), view: Rc::new(Cell::new(0)) },
            edits: Rc::new(RefCell::new(Vec::new())),
            built: false,
            ssr_index: None,
            world: None,
            shown_floor: usize::MAX,
            shown_view: usize::MAX,
            frozen: false,
            renderer: None,
            aspect: 16.0 / 9.0,
            time: 0.0,
            jitter: [0.0, 0.0],
            fps_frames: 0,
            fps_time: 0.0,
            fps_text: String::from("FPS: measuring"),
            report: None,
        }
    }

    /// Builds the window once the stack's effects are known: the switches, the floor and the camera, then the reflections' properties.
    fn build_window(&mut self, post: &PostStack, theme: &dyn refugee_engine::AppTheme) {
        self.ssr_index = post.effects().iter().position(|(name, _)| *name == "Screen-space reflections");
        let m = theme.metrics();
        let width = WINDOW.2 - 2.0 * m.border_width;
        let mut column = IVBox::new().sized(width, 0.0).padding(m.padding).spacing(6.0).stretch().shrink_to_fit();
        column.add_child(Box::new(IToggle::new("Screen-space reflections", true).bound(self.c.ssr_on.clone())));
        column.add_child(Box::new(IToggle::new("Temporal anti-aliasing", false).bound(self.c.taa_on.clone())));
        let floors: Vec<&str> = FLOORS.iter().map(|f| f.0).collect();
        column.add_child(Box::new(IDropdown::new("Floor", &floors).bound(self.c.floor.clone())));
        let views: Vec<&str> = VIEWS.iter().map(|v| v.0).collect();
        column.add_child(Box::new(IDropdown::new("Camera", &views).bound(self.c.view.clone())));
        if let Some(index) = self.ssr_index {
            let edits = self.edits.clone();
            column.add_child(Box::new(property_editor(
                &post.properties_of(index),
                width - 2.0 * m.padding,
                0.0,
                Rc::new(move |name, value| edits.borrow_mut().push((name, value))),
            )));
        }
        let (x, y, w, h) = WINDOW;
        let mut window = IWindow::new().at(x, y).sized(w, h).with_title("Screen-space reflections");
        window.add_child(Box::new(column));
        if let Some(ui) = &mut self.ui {
            ui.add(window);
        }
        self.built = true;
    }
}

impl AppState for StateSsrTest {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        let theme = ctx.theme();
        self.back_id = Some(back_button(&mut ui, &*theme, &self.back));
        self.ui = Some(ui);
        let env = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<usize>().ok());
        if let Some(f) = env("SSRT_FLOOR") {
            self.c.floor.set(f.min(FLOORS.len() - 1));
        }
        if let Some(v) = env("SSRT_VIEW") {
            self.c.view.set(v.min(VIEWS.len() - 1));
            self.frozen = true;
        }
        if std::env::var("SSRT_OFF").as_deref() == Ok("1") {
            self.c.ssr_on.set(false);
        }
        if std::env::var("SSRT_TAA").as_deref() == Ok("1") {
            self.c.taa_on.set(true);
        }
        self.world = Some(build_world(FLOORS[self.c.floor.get()].1, self.c.view.get()));
        self.shown_floor = self.c.floor.get();
        self.shown_view = self.c.view.get();
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        self.fps_frames += 1;
        self.fps_time += input.delta_time();
        if self.fps_time >= 0.5 {
            self.fps_text = format!("FPS: {:.0}   frame: {:.2} ms", self.fps_frames as f32 / self.fps_time, self.fps_time * 1000.0 / self.fps_frames as f32);
            self.fps_frames = 0;
            self.fps_time = 0.0;
        }
        if let (Some(ui), Some(id)) = (&mut self.ui, self.back_id) {
            ui.update(input);
            place_back(ui, id);
        }
        // A new floor rebuilds the scene (the camera stays where it is); a new camera moves it.
        let floor = self.c.floor.get().min(FLOORS.len() - 1);
        let view = self.c.view.get().min(VIEWS.len() - 1);
        if floor != self.shown_floor {
            let fly = self.world.as_ref().map(|w| w.fly);
            let mut world = build_world(FLOORS[floor].1, view);
            if let Some(fly) = fly {
                world.fly = fly;
            }
            self.world = Some(world);
            self.shown_floor = floor;
        }
        let dt = input.delta_time();
        self.time = match std::env::var("SSRT_TIME").ok().and_then(|v| v.parse::<f32>().ok()) {
            Some(t) => t,
            None => self.time + dt,
        };
        let time = self.time;
        let fly_speed = if input.key_down(KeyCode::ShiftLeft) { FLY_SPEED_FAST } else { FLY_SPEED };
        let frozen = self.frozen;
        if let Some(world) = &mut self.world {
            if view != self.shown_view {
                world.fly = FlyCamera::look_at(Vec3::from(VIEWS[view].1), Vec3::from(VIEWS[view].2));
                self.shown_view = view;
            }
            if !frozen {
                world.fly.update(input, dt, fly_speed);
            }
            if let Some(node) = world.scene.get_mut(world.camera) {
                node.transform = Transform { translation: world.fly.position, rotation: world.fly.rotation(), scale: Vec3::ONE };
            }
            for mover in &world.movers {
                let Some(node) = world.scene.get_mut(mover.node) else { continue };
                match mover.motion {
                    Motion::Spin(speed) => node.transform.rotation = Quat::from_rotation_y(time * speed) * Quat::from_rotation_x(time * speed * 0.4),
                    Motion::Orbit { radius, speed, phase } => {
                        let a = time * speed + phase;
                        node.transform.translation = mover.base + Vec3::new(a.cos() * radius, 0.0, a.sin() * radius);
                        node.transform.rotation = Quat::from_rotation_y(a * 2.0);
                    }
                }
            }
            // World transforms are updated here; the motion pass compares them with the last update's.
            world.scene.update(dt);
        }
        if self.back.get() {
            ctx.pop();
        }
    }

    fn on_pre_render(&mut self, _ctx: &mut StateContext, frame: &PreFrame) {
        let (width, height) = frame.size();
        self.aspect = width as f32 / height.max(1) as f32;
        if self.renderer.is_none() {
            match Renderer3d::new(frame) {
                Ok(renderer) => self.renderer = Some(renderer),
                Err(error) => {
                    self.report = Some(format!("Renderer could not be created: {error}"));
                    return;
                }
            }
        }
        let (Some(world), Some(renderer)) = (&self.world, &mut self.renderer) else { return };
        renderer.set_jitter(self.jitter[0], self.jitter[1]);
        // The motion pass: the depth and the surfaces (the normal, roughness and metallic) the reflections read, and the velocity the
        // temporal anti-aliasing reads.
        if self.c.ssr_on.get() || self.c.taa_on.get() {
            if let Err(error) = renderer.draw_motion(frame, &world.scene) {
                eprintln!("[ssr test] the motion pass could not be drawn: {error}");
            }
        }
        if let Some(lens) = world.scene.get(world.camera).and_then(|n| n.camera().map(|c| (n.world(), *c))) {
            let (node_world, lens) = lens;
            let view = ShadowView {
                position: node_world.w_axis.truncate(),
                forward: node_world.transform_vector3(-Vec3::Z).normalize_or_zero(),
                fov_y: lens.fov_y,
                aspect: self.aspect,
                distance: 60.0,
            };
            if let Err(error) = renderer.update_directional_shadows(frame, &world.scene, &view, true) {
                eprintln!("[ssr test] the sun's shadows could not be drawn: {error}");
            }
        }
    }

    fn on_post(&mut self, post: &mut PostStack) {
        if !self.built {
            // SSRT_SET="Name=value;..." sets properties of the reflections before the editor is built.
            if let (Ok(list), Some(index)) = (std::env::var("SSRT_SET"), post.effects().iter().position(|(n, _)| *n == "Screen-space reflections")) {
                let properties = post.properties_of(index);
                for pair in list.split(';') {
                    let Some((name, text)) = pair.split_once('=') else { continue };
                    let Ok(number) = text.trim().parse::<f32>() else { continue };
                    let Some(property) = properties.iter().find(|p| p.desc.name == name.trim()) else { continue };
                    let value = match property.value {
                        PropertyValue::Float(_) => PropertyValue::Float(number),
                        PropertyValue::Int(_) => PropertyValue::Int(number as i32),
                        PropertyValue::Enum(_) => PropertyValue::Enum(number as usize),
                        PropertyValue::Bool(_) => PropertyValue::Bool(number != 0.0),
                        other => other,
                    };
                    post.set_property_of(index, property.desc.name, value);
                }
            }
            let theme: Rc<dyn refugee_engine::AppTheme> = self.ui.as_ref().map(|ui| ui.theme().clone()).unwrap_or_else(|| Rc::new(refugee_engine::DefaultTheme));
            self.build_window(post, &*theme);
        }
        // The editor's edits of the reflections.
        if let Some(index) = self.ssr_index {
            for (name, value) in self.edits.borrow_mut().drain(..) {
                post.set_property_of(index, name, value);
            }
            post.set_enabled_of(index, self.c.ssr_on.get());
        }
        let Some(world) = &self.world else { return };
        let Some(node) = world.scene.get(world.camera) else { return };
        let Some(lens) = node.camera() else { return };
        let node_world = node.world();
        if let Some(ssr) = post.get_mut::<Ssr>() {
            ssr.set_camera(node_world, lens.fov_y, lens.near, lens.far);
        }
        if let Some(taa) = post.get_mut::<Taa>() {
            taa.set_enabled(self.c.taa_on.get());
            self.jitter = taa.next_jitter();
        }
        post.set_exposure(1.0);
    }

    fn on_render(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        let mut drew = false;
        if let (Some(world), Some(renderer)) = (&self.world, &mut self.renderer) {
            let aspect = sd.width() / sd.height();
            let mut frame = renderer.begin(sd);
            frame.set_ambient(1.0);
            if !world.scene.render(&mut frame, aspect) {
                eprintln!("[ssr test] the scene has no camera");
            }
            drew = true;
        }
        if drew {
            // Starting 3D flushed the 2D batch: begin again (the lab's draw flushes it).
            sd.begin();
        }
    }

    fn on_overlay(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        if let Some(font) = theme.font(FontRole::Title) {
            sd.draw_text(font, "Screen Space Reflections Test", 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            sd.draw_text(font, &self.fps_text, 40.0, 60.0, theme.color(ThemeColor::Text));
            sd.draw_text(font, "WASD to fly, right mouse to look, Shift faster. The window: the reflections' switch, the floor, the camera, and the effect's properties.", 40.0, 84.0, theme.color(ThemeColor::TextDim));
            let line = format!(
                "Reflections: {}    Temporal anti-aliasing: {}    Floor: {}    Camera: {}",
                if self.c.ssr_on.get() { "ON" } else { "OFF" },
                if self.c.taa_on.get() { "ON" } else { "OFF" },
                FLOORS[self.c.floor.get().min(FLOORS.len() - 1)].0,
                VIEWS[self.c.view.get().min(VIEWS.len() - 1)].0
            );
            sd.draw_text(font, &line, 40.0, 108.0, theme.color(ThemeColor::Text));
            if let Some(report) = &self.report {
                sd.draw_text(font, report, 40.0, 132.0, theme.color(ThemeColor::AccentHover));
            }
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
        let _ = Rect::new(0.0, 0.0, 0.0, 0.0);
    }
}
