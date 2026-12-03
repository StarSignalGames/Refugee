//! Post Processing Test 2: the post processes with a properties editor. A window on the right picks a scene (Edges: thin fences and
//! rails that alias; Motion: cubes and bars that orbit and spin, to show ghosting; Lights: the grid of cubes under coloured lights,
//! for bloom and depth of field), picks an effect (temporal anti-aliasing, depth of field, motion blur, bloom, indirect light,
//! volumetric light), switches it on or off, and edits its properties live: every setting the effect lists (see
//! `PostProcess::properties`) is a row in the form widgets: ints, floats, enums, toggles and vectors (2, 3, 4).
//!
//! Controls: WASD to move relative to the camera, hold the right mouse button and move to look. Shift is faster.
//! Environment: POST2_SCENE=0..2 starts in that scene, POST2_ENABLE=taa,bloom,... switches those effects on (taa, ssr, dof, motion,
//! bloom, gi, volume), POST2_EFFECT=0..6 selects that effect in the editor, POST2_VIEW=<n> a fixed camera (frozen).

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use nano_engine::glam::{Quat, Vec3};
use nano_engine::scene::rfmesh;
use nano_engine::scene::{CameraComponent, LightComponent, NodeId, RenderType, SceneGraph, StaticMeshComponent, Transform};
use nano_engine::{
    AppState, ControlId, FontRole, GameUI, IControl, IDropdown, IToggle, IVBox, IWindow, Input, KeyCode, PostStack, PreFrame,
    PropertyValue, Rect, Renderer3d, RtCamera, ShadowView, SmartDraw, StateContext, Taa, ThemeColor, property_editor,
};

use crate::bench_test::{SCENE_PATH, StateBench};
use crate::common::{DESIGN, back_button, new_ui, place_back};
use crate::raytrace_test::{add_box, box_mesh, pbr_set, textured};
use crate::render_test::FlyCamera;

const FLY_SPEED: f32 = 5.0;
const FLY_SPEED_FAST: f32 = 16.0;
const FOV_DEGREES: f32 = 60.0;
/// The effects the test can feed, by the name they have in the post stack (the editor lists these).
const EFFECTS: [(&str, &str); 7] = [
    ("Temporal anti-aliasing", "taa"),
    ("Screen-space reflections", "ssr"),
    ("Depth of field", "dof"),
    ("Motion blur", "motion"),
    ("Bloom", "bloom"),
    ("Indirect light", "gi"),
    ("Volumetric lighting", "volume"),
];
const SCENE_NAMES: [&str; 6] = ["Edges", "Motion", "Lights", "Depth", "Bounce", "Mirror"];
/// The window of controls: where it is, and how big (design units).
const WINDOW: (f32, f32, f32, f32) = (880.0, 100.0, 376.0, 540.0);
/// Blocks of cubes along each side, and lights among them, in the Lights scene (as the first post test).
const CUBES: usize = 3;
const LIGHTS: usize = 5;
/// How fast the Lights scene's moving cubes go round, in radians per second.
const MOVE_SPEED: f32 = 6.0;

/// How a node moves in the Motion scene.
#[derive(Clone, Copy)]
enum Motion {
    /// Circles `centre` at `radius`, at `speed` radians a second, spinning as it goes.
    Orbit { centre: Vec3, radius: f32, speed: f32, phase: f32, spin: f32 },
    /// Spins about Y where it is.
    Spin { speed: f32 },
    /// Slides along X back and forth.
    Slide { amplitude: f32, speed: f32 },
}

struct Mover {
    node: NodeId,
    base: Vec3,
    motion: Motion,
}

/// One of the scenes, with its camera and what moves.
struct World {
    scene: SceneGraph,
    camera: Option<NodeId>,
    fly: Option<FlyCamera>,
    movers: Vec<Mover>,
}

/// A box with its own node (so it can move or turn), `half` big, at `at`.
fn add_node_box(scene: &mut SceneGraph, root: NodeId, name: &str, at: Vec3, half: Vec3, rotation: Quat, metallic: f32, roughness: f32) -> Option<NodeId> {
    let mesh = Rc::new(box_mesh(name, Vec3::ZERO, half, textured(metallic, roughness), Some(pbr_set("Bricks113A", "Bricks113A_1K-JPG"))));
    let id = scene.add(name, Some(root))?;
    if let Some(node) = scene.get_mut(id) {
        node.transform = Transform { translation: at, rotation, scale: Vec3::ONE };
        node.add_component(StaticMeshComponent::new(mesh));
    }
    scene.set_render_type(id, RenderType::Rasterizer);
    Some(id)
}

/// The ground, a sun that casts shadows (with `sun`), and a camera looking from `eye` at `target`, its lens focused at `focus.0` metres
/// at f/`focus.1`, with a field of view of `focus.2` degrees (a narrow one is a long lens: a shallow depth of field).
fn base_scene(eye: Vec3, target: Vec3, sun: bool, focus: (f32, f32, f32)) -> (SceneGraph, NodeId, NodeId, FlyCamera) {
    let mut scene = SceneGraph::new();
    let root = scene.add("Root", None).expect("root");
    let tiles = || pbr_set("Tiles141", "Tiles141_1K-JPG");
    add_box(&mut scene, root, "Ground", Vec3::new(0.0, -0.1, 0.0), Vec3::new(80.0, 0.1, 80.0), textured(0.0, 0.9), tiles(), RenderType::Rasterizer);
    if sun {
        let sun = scene.add("Sun", Some(root)).expect("sun");
        if let Some(node) = scene.get_mut(sun) {
            let eye = Vec3::new(-14.0, 22.0, 18.0);
            node.transform = Transform::from_matrix(nano_engine::glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y).inverse());
            let mut light = LightComponent::directional(Vec3::new(1.0, 0.95, 0.85), 3.0);
            light.casts_shadows = true;
            node.add_component(light);
        }
    }
    let fly = FlyCamera::look_at(eye, target);
    let camera = scene.add("Camera", None).expect("camera");
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform { translation: fly.position, rotation: fly.rotation(), scale: Vec3::ONE };
        let mut lens = CameraComponent::new(focus.2, 0.1, 400.0);
        lens.focus_distance = focus.0;
        lens.f_stop = focus.1;
        node.add_component(lens);
    }
    scene.set_active_camera(Some(camera));
    (scene, root, camera, fly)
}

/// Edges: a picket fence, rails, and rows of thin slats at angles: the long thin edges and the steps along them that anti-aliasing is
/// for.
fn build_edges() -> World {
    let (mut scene, root, camera, fly) = base_scene(Vec3::new(0.0, 2.0, 12.0), Vec3::new(0.0, 1.4, -6.0), true, (16.0, 2.8, FOV_DEGREES));
    let wood = Quat::IDENTITY;
    for i in 0..60 {
        let x = -14.75 + i as f32 * 0.5;
        add_node_box(&mut scene, root, &format!("Picket {i}"), Vec3::new(x, 1.2, -4.0), Vec3::new(0.04, 1.2, 0.04), wood, 0.0, 0.8);
    }
    for (k, y) in [0.5, 1.2, 1.9].into_iter().enumerate() {
        add_node_box(&mut scene, root, &format!("Rail {k}"), Vec3::new(0.0, y, -4.1), Vec3::new(15.0, 0.02, 0.025), wood, 0.0, 0.8);
    }
    // Slats leaning at angles, behind the fence, so the edges run in every direction.
    for i in 0..24 {
        let a = i as f32 * 0.26 - 3.0;
        add_node_box(
            &mut scene,
            root,
            &format!("Slat {i}"),
            Vec3::new(-11.0 + i as f32 * 0.95, 1.6, -9.0),
            Vec3::new(0.03, 1.6, 0.03),
            Quat::from_rotation_z(a * 0.35),
            0.0,
            0.7,
        );
    }
    // Some bulk for the eye, and for the shadows.
    for k in 0..6 {
        add_node_box(&mut scene, root, &format!("Block {k}"), Vec3::new(-7.5 + k as f32 * 3.0, 0.6, -14.0), Vec3::new(0.6, 0.6 + (k % 3) as f32 * 0.5, 0.6), Quat::from_rotation_y(k as f32 * 0.4), 0.0, 0.9);
    }
    World { scene, camera: Some(camera), fly: Some(fly), movers: Vec::new() }
}

/// Motion: cubes orbiting and spinning, a spinning bar, a sliding slab: everything the history must follow without leaving ghosts.
fn build_motion() -> World {
    let (mut scene, root, camera, fly) = base_scene(Vec3::new(0.0, 4.0, 14.0), Vec3::new(0.0, 1.5, 0.0), true, (14.0, 2.8, FOV_DEGREES));
    let mut movers = Vec::new();
    for k in 0..8 {
        let a = k as f32 * std::f32::consts::TAU / 8.0;
        let centre = Vec3::new(0.0, 1.2, 0.0);
        if let Some(node) = add_node_box(&mut scene, root, &format!("Orbiter {k}"), centre, Vec3::splat(0.55), Quat::IDENTITY, 0.0, 0.8) {
            movers.push(Mover { node, base: centre, motion: Motion::Orbit { centre, radius: 6.0, speed: 0.9, phase: a, spin: 2.0 } });
        }
    }
    if let Some(node) = add_node_box(&mut scene, root, "Bar", Vec3::new(0.0, 2.0, 0.0), Vec3::new(3.0, 0.04, 0.04), Quat::IDENTITY, 0.0, 0.6) {
        movers.push(Mover { node, base: Vec3::new(0.0, 2.0, 0.0), motion: Motion::Spin { speed: 1.5 } });
    }
    if let Some(node) = add_node_box(&mut scene, root, "Slab", Vec3::new(0.0, 0.6, -6.0), Vec3::new(1.2, 0.6, 0.1), Quat::IDENTITY, 0.0, 0.9) {
        movers.push(Mover { node, base: Vec3::new(0.0, 0.6, -6.0), motion: Motion::Slide { amplitude: 7.0, speed: 1.2 } });
    }
    for k in 0..5 {
        add_node_box(&mut scene, root, &format!("Post {k}"), Vec3::new(-8.0 + k as f32 * 4.0, 1.5, -10.0), Vec3::new(0.05, 1.5, 0.05), Quat::IDENTITY, 0.0, 0.8);
    }
    World { scene, camera: Some(camera), fly: Some(fly), movers }
}

/// Depth: pillars from near to far along a line of sight, and small bright lights scattered at every distance: a lens focused at 14 m
/// blurs what is nearer and farther, and the lights become discs (bokeh).
fn build_depth() -> World {
    // A long lens (24 degrees), wide open: focused 14 m away, what is nearer and farther goes soft.
    let (mut scene, root, camera, fly) = base_scene(Vec3::new(0.0, 1.6, 16.0), Vec3::new(0.0, 1.5, -30.0), true, (14.0, 1.4, 24.0));
    let bricks = || pbr_set("Bricks113A", "Bricks113A_1K-JPG");
    // Two in front of the focus (the foreground), then the line of them into the distance.
    for (k, (x, z)) in [(-1.3f32, 11.5f32), (1.2, 8.5)].into_iter().enumerate() {
        add_box(&mut scene, root, &format!("Near pillar {k}"), Vec3::new(x, 1.5, z), Vec3::new(0.3, 1.5, 0.3), textured(0.0, 0.8), bricks(), RenderType::Rasterizer);
    }
    for k in 0..14 {
        let z = 2.0 - k as f32 * 3.5;
        let side = if k % 2 == 0 { -2.2 } else { 2.2 };
        add_box(&mut scene, root, &format!("Pillar {k}"), Vec3::new(side, 1.5, z), Vec3::new(0.35, 1.5, 0.35), textured(0.0, 0.8), bricks(), RenderType::Rasterizer);
    }
    // The lights: small boxes that glow far over 1.0, in colours, scattered over the depth and the height.
    for k in 0..40 {
        let t = k as f32 / 40.0;
        let z = -4.0 - t * 46.0;
        let x = ((k * 37 % 19) as f32 - 9.0) * 0.55;
        let y = 0.4 + (k * 53 % 13) as f32 * 0.22;
        let hue = (k * 7 % 12) as f32 / 12.0 * std::f32::consts::TAU;
        let mut glow = textured(0.0, 0.5);
        glow.base_color = [0.1, 0.1, 0.1, 1.0];
        glow.emissive = [0.6 + 0.4 * hue.cos(), 0.6 + 0.4 * (hue + 2.1).cos(), 0.6 + 0.4 * (hue + 4.2).cos()];
        glow.emissive_strength = 12.0;
        add_box(&mut scene, root, &format!("Light {k}"), Vec3::new(x, y, z), Vec3::splat(0.07), glow, bricks(), RenderType::Rasterizer);
    }
    World { scene, camera: Some(camera), fly: Some(fly), movers: Vec::new() }
}

/// Bounce: a room with a red wall and a green one, white boxes, and a lamp in the ceiling; the indirect light carries the walls' colour
/// onto the white surfaces beside them.
fn build_bounce() -> World {
    let (mut scene, root, camera, fly) = base_scene(Vec3::new(0.0, 2.4, 10.5), Vec3::new(0.0, 2.2, 0.0), false, (10.0, 2.8, FOV_DEGREES));
    let tiles = || pbr_set("Tiles141", "Tiles141_1K-JPG");
    let wall = |r: f32, g: f32, b: f32| {
        let mut f = textured(0.0, 0.9);
        f.base_color = [r, g, b, 1.0];
        f
    };
    let rp = RenderType::Rasterizer;
    add_box(&mut scene, root, "Ceiling", Vec3::new(0.0, 5.1, 0.0), Vec3::new(4.2, 0.1, 4.2), wall(0.8, 0.8, 0.8), tiles(), rp);
    add_box(&mut scene, root, "Back wall", Vec3::new(0.0, 2.5, -4.1), Vec3::new(4.2, 2.6, 0.1), wall(0.8, 0.8, 0.8), tiles(), rp);
    add_box(&mut scene, root, "Red wall", Vec3::new(-4.1, 2.5, 0.0), Vec3::new(0.1, 2.6, 4.2), wall(0.9, 0.1, 0.08), tiles(), rp);
    add_box(&mut scene, root, "Green wall", Vec3::new(4.1, 2.5, 0.0), Vec3::new(0.1, 2.6, 4.2), wall(0.1, 0.8, 0.15), tiles(), rp);
    add_node_box(&mut scene, root, "Tall box", Vec3::new(-1.6, 1.5, -1.6), Vec3::new(1.0, 1.5, 1.0), Quat::from_rotation_y(0.35), 0.0, 0.9);
    add_node_box(&mut scene, root, "Short box", Vec3::new(1.5, 0.75, 0.6), Vec3::splat(0.75), Quat::from_rotation_y(-0.3), 0.0, 0.9);
    let lamp = scene.add("Lamp", Some(root)).expect("lamp");
    if let Some(node) = scene.get_mut(lamp) {
        node.transform = Transform::from_translation(Vec3::new(0.0, 4.6, 0.0));
        let mut light = LightComponent::point(Vec3::new(1.0, 0.95, 0.85), 28.0, 16.0);
        light.casts_shadows = false;
        node.add_component(light);
    }
    World { scene, camera: Some(camera), fly: Some(fly), movers: Vec::new() }
}

/// Mirror: a polished floor and a chrome pillar with coloured boxes standing on it, and a cube spinning: what the screen-space
/// reflections have to reflect.
fn build_mirror() -> World {
    let (mut scene, root, camera, fly) = base_scene(Vec3::new(0.0, 2.2, 9.0), Vec3::new(0.0, 0.8, -1.0), true, (10.0, 2.8, FOV_DEGREES));
    let tiles = || pbr_set("Tiles141", "Tiles141_1K-JPG");
    let rp = RenderType::Rasterizer;
    let paint = |r: f32, g: f32, b: f32, metallic: f32, roughness: f32| {
        let mut f = textured(metallic, roughness);
        f.base_color = [r, g, b, 1.0];
        f
    };
    // The polished floor: a slab on the ground (smooth, so it reflects).
    add_box(&mut scene, root, "Polished floor", Vec3::new(0.0, 0.01, -2.0), Vec3::new(10.0, 0.01, 8.0), paint(0.5, 0.5, 0.55, 0.0, 0.04), tiles(), rp);
    add_box(&mut scene, root, "Chrome pillar", Vec3::new(-3.0, 1.6, -3.5), Vec3::new(0.5, 1.6, 0.5), paint(0.9, 0.9, 0.9, 1.0, 0.04), tiles(), rp);
    add_box(&mut scene, root, "Red box", Vec3::new(-0.8, 0.6, -1.5), Vec3::new(0.6, 0.6, 0.6), paint(0.9, 0.12, 0.1, 0.0, 0.5), tiles(), rp);
    add_box(&mut scene, root, "Green box", Vec3::new(1.4, 0.9, -3.0), Vec3::new(0.5, 0.9, 0.5), paint(0.1, 0.8, 0.15, 0.0, 0.5), tiles(), rp);
    add_box(&mut scene, root, "Blue box", Vec3::new(3.2, 0.5, -1.0), Vec3::new(0.7, 0.5, 0.7), paint(0.1, 0.25, 0.9, 0.0, 0.5), tiles(), rp);
    add_box(&mut scene, root, "Gold slab", Vec3::new(1.0, 0.3, 1.5), Vec3::new(1.4, 0.3, 0.5), paint(1.0, 0.75, 0.25, 1.0, 0.25), tiles(), rp);
    let mut movers = Vec::new();
    if let Some(node) = add_node_box(&mut scene, root, "Spinner", Vec3::new(-1.5, 1.1, 1.0), Vec3::splat(0.4), Quat::IDENTITY, 0.0, 0.8) {
        movers.push(Mover { node, base: Vec3::new(-1.5, 1.1, 1.0), motion: Motion::Spin { speed: 1.2 } });
    }
    World { scene, camera: Some(camera), fly: Some(fly), movers }
}

/// Lights: the first post test's grid of cubes under coloured lights over 1.0 (some cells move), from the Blender scene.
fn build_lights() -> Option<World> {
    let nodes = rfmesh::load(std::path::Path::new(SCENE_PATH)).ok()?;
    let scene = StateBench::grid_scene(&nodes, CUBES, LIGHTS);
    let camera = scene.active_camera();
    let fly = camera.and_then(|id| scene.get(id)).map(|node| FlyCamera::look_at(node.transform.translation, Vec3::ZERO));
    let mut movers = Vec::new();
    for id in scene.nodes_in_order() {
        let Some(node) = scene.get(id) else { continue };
        let Some(rest) = node.name.strip_prefix("Cell ") else { continue };
        let mut parts = rest.split_whitespace().filter_map(|p| p.parse::<usize>().ok());
        let (Some(i), Some(j)) = (parts.next(), parts.next()) else { continue };
        if (i + j) % 2 == 0 {
            movers.push(Mover { node: id, base: node.transform.translation, motion: Motion::Orbit { centre: node.transform.translation, radius: 1.5, speed: MOVE_SPEED, phase: (i * CUBES + j) as f32 * 0.7, spin: 0.0 } });
        }
    }
    Some(World { scene, camera, fly, movers })
}

/// The values the window's controls are bound to.
struct Controls {
    scene: Rc<Cell<usize>>,
    effect: Rc<Cell<usize>>,
    enabled: Rc<Cell<bool>>,
}

/// A change the editor made: the effect (the index in the editor's list), the property's name, and the new value.
type Edit = (usize, &'static str, PropertyValue);

pub struct StatePostProcess2 {
    ui: Option<GameUI>,
    back: Rc<Cell<bool>>,
    back_id: Option<ControlId>,
    c: Controls,
    /// Requests from the controls, taken in `on_post`.
    enable_request: Rc<Cell<Option<bool>>>,
    edits: Rc<RefCell<Vec<Edit>>>,
    /// The editor is built (in `on_post`, the first time: it needs the stack's effects and their properties), and the columns of
    /// properties, one per listed effect.
    built: bool,
    columns: Vec<ControlId>,
    /// The index in the post stack of each listed effect, and whether each is on.
    listed: Vec<usize>,
    on: Vec<bool>,
    /// The effect whose properties are shown, and the scene on show.
    shown_effect: usize,
    worlds: Vec<World>,
    active: usize,
    renderer: Option<Renderer3d>,
    aspect: f32,
    time: f32,
    frame_seconds: f32,
    /// This frame's jitter (from the temporal anti-aliasing), given to the renderer in `on_pre_render`.
    jitter: [f32; 2],
    motion_pass: bool,
    frozen: bool,
    fps_frames: u32,
    fps_time: f32,
    fps_text: String,
    report: Option<String>,
}

impl StatePostProcess2 {
    pub fn new() -> Self {
        Self {
            ui: None,
            back: Rc::new(Cell::new(false)),
            back_id: None,
            c: Controls { scene: Rc::new(Cell::new(0)), effect: Rc::new(Cell::new(0)), enabled: Rc::new(Cell::new(false)) },
            enable_request: Rc::new(Cell::new(None)),
            edits: Rc::new(RefCell::new(Vec::new())),
            built: false,
            columns: Vec::new(),
            listed: Vec::new(),
            on: Vec::new(),
            shown_effect: usize::MAX,
            worlds: Vec::new(),
            active: 0,
            renderer: None,
            aspect: 16.0 / 9.0,
            time: 0.0,
            frame_seconds: 1.0 / 60.0,
            jitter: [0.0, 0.0],
            motion_pass: false,
            frozen: false,
            fps_frames: 0,
            fps_time: 0.0,
            fps_text: String::from("FPS: measuring"),
            report: None,
        }
    }

    fn world(&self) -> Option<&World> {
        self.worlds.get(self.active)
    }

    /// Builds the window once the stack's effects are known: the scene choice, the effect dropdown, its on/off toggle, and a column of
    /// property rows for each listed effect (only the chosen effect's is shown).
    fn build_window(&mut self, post: &PostStack, theme: &dyn nano_engine::AppTheme) {
        let effects = post.effects();
        self.listed = EFFECTS.iter().filter_map(|(name, _)| effects.iter().position(|(n, _)| n == name)).collect();
        self.on = vec![false; effects.len()];
        // POST2_ENABLE=taa,bloom,... starts those effects on.
        if let Ok(list) = std::env::var("POST2_ENABLE") {
            for key in list.split(',') {
                if let Some(slot) = EFFECTS.iter().position(|(_, k)| *k == key.trim()) {
                    if let Some(&index) = self.listed.get(slot) {
                        self.on[index] = true;
                    }
                }
            }
        }
        if let Some(e) = std::env::var("POST2_EFFECT").ok().and_then(|v| v.parse::<usize>().ok()) {
            self.c.effect.set(e.min(self.listed.len().saturating_sub(1)));
        }
        let m = theme.metrics();
        let width = WINDOW.2 - 2.0 * m.border_width;
        let mut column = IVBox::new().sized(width, 0.0).padding(m.padding).spacing(6.0).stretch().shrink_to_fit();
        column.add_child(Box::new(IDropdown::new("Scene", &SCENE_NAMES).bound(self.c.scene.clone())));
        let names: Vec<&str> = self.listed.iter().map(|&i| effects[i].0).collect();
        column.add_child(Box::new(IDropdown::new("Effect", &names).bound(self.c.effect.clone())));
        let request = self.enable_request.clone();
        column.add_child(Box::new(IToggle::new("Effect on", false).bound(self.c.enabled.clone()).on_change(move |on| request.set(Some(on)))));
        for (slot, &index) in self.listed.iter().enumerate() {
            let edits = self.edits.clone();
            let rows = property_editor(
                &post.properties_of(index),
                width - 2.0 * m.padding,
                0.0,
                Rc::new(move |name, value| edits.borrow_mut().push((slot, name, value))),
            );
            self.columns.push(column.add_child(Box::new(rows)));
        }
        let (x, y, w, h) = WINDOW;
        let mut window = IWindow::new().at(x, y).sized(w, h).with_title("Post processing");
        window.add_child(Box::new(column));
        if let Some(ui) = &mut self.ui {
            ui.add(window);
        }
        self.built = true;
    }
}

impl AppState for StatePostProcess2 {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        let theme = ctx.theme();
        self.back_id = Some(back_button(&mut ui, &*theme, &self.back));
        self.ui = Some(ui);

        self.worlds.push(build_edges());
        self.worlds.push(build_motion());
        match build_lights() {
            Some(world) => self.worlds.push(world),
            None => {
                self.report = Some("the Lights scene could not be loaded".to_string());
                self.worlds.push(build_edges());
            }
        }
        self.worlds.push(build_depth());
        self.worlds.push(build_bounce());
        self.worlds.push(build_mirror());
        if let Some(s) = std::env::var("POST2_SCENE").ok().and_then(|v| v.parse::<usize>().ok()) {
            self.c.scene.set(s.min(self.worlds.len() - 1));
        }
        // POST2_VIEW=<n>: a fixed camera, frozen (for repeatable shots).
        if let Some(view) = std::env::var("POST2_VIEW").ok().and_then(|v| v.parse::<usize>().ok()) {
            self.frozen = true;
            let (eye, target) = match view {
                1 => (Vec3::new(3.0, 1.6, 6.0), Vec3::new(-2.0, 1.4, -6.0)),
                2 => (Vec3::new(-6.0, 2.5, 10.0), Vec3::new(2.0, 1.5, -4.0)),
                _ => (Vec3::new(0.0, 2.0, 12.0), Vec3::new(0.0, 1.4, -6.0)),
            };
            if let Some(world) = self.worlds.get_mut(0) {
                world.fly = Some(FlyCamera::look_at(eye, target));
            }
        }
        self.active = self.c.scene.get();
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
        self.active = self.c.scene.get().min(self.worlds.len().saturating_sub(1));
        let fly_speed = if input.key_down(KeyCode::ShiftLeft) { FLY_SPEED_FAST } else { FLY_SPEED };
        // POST2_TIME=<seconds> fixes the animation's clock (a repeatable still); otherwise it runs.
        let dt = input.delta_time();
        self.frame_seconds = dt.max(1e-4);
        self.time = match std::env::var("POST2_TIME").ok().and_then(|v| v.parse::<f32>().ok()) {
            Some(t) => t,
            None => self.time + dt,
        };
        let (time, frozen) = (self.time, self.frozen);
        if let Some(world) = self.worlds.get_mut(self.active) {
            if let (Some(fly), Some(camera)) = (&mut world.fly, world.camera) {
                if !frozen {
                    fly.update(input, dt, fly_speed);
                }
                if let Some(node) = world.scene.get_mut(camera) {
                    node.transform = Transform { translation: fly.position, rotation: fly.rotation(), scale: Vec3::ONE };
                }
            }
            for mover in &world.movers {
                let Some(node) = world.scene.get_mut(mover.node) else { continue };
                match mover.motion {
                    Motion::Orbit { centre, radius, speed, phase, spin } => {
                        let a = time * speed + phase;
                        let offset = Vec3::new(a.cos() * radius, (time * 2.0 + phase).sin().abs() * 0.6, a.sin() * radius);
                        node.transform.translation = if spin > 0.0 { centre + offset } else { mover.base + Vec3::new(a.cos() * 1.5, offset.y, a.sin() * 1.5) };
                        if spin > 0.0 {
                            node.transform.rotation = Quat::from_rotation_y(time * spin + phase) * Quat::from_rotation_x(time * spin * 0.5);
                        }
                    }
                    Motion::Spin { speed } => node.transform.rotation = Quat::from_rotation_z(time * speed),
                    Motion::Slide { amplitude, speed } => node.transform.translation = mover.base + Vec3::new((time * speed).sin() * amplitude, 0.0, 0.0),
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
        let (Some(world), Some(renderer)) = (self.worlds.get(self.active), &mut self.renderer) else { return };
        // The temporal anti-aliasing's jitter, for the frame about to be drawn.
        renderer.set_jitter(self.jitter[0], self.jitter[1]);
        // The motion pass (the velocity the anti-aliasing and the motion blur read), when either is on.
        if self.motion_pass {
            if let Err(error) = renderer.draw_motion(frame, &world.scene) {
                eprintln!("[post test 2] the motion pass could not be drawn: {error}");
            }
        }
        // The sun's shadows (they are also what the volumetric light scatters).
        if let Some(node) = world.camera.and_then(|id| world.scene.get(id)) {
            if let Some(lens) = node.camera() {
                let node_world = node.world();
                let view = ShadowView {
                    position: node_world.w_axis.truncate(),
                    forward: node_world.transform_vector3(-Vec3::Z).normalize_or_zero(),
                    fov_y: lens.fov_y,
                    aspect: self.aspect,
                    distance: 60.0,
                };
                if let Err(error) = renderer.update_directional_shadows(frame, &world.scene, &view, !world.movers.is_empty()) {
                    eprintln!("[post test 2] the sun's shadows could not be drawn: {error}");
                }
            }
        }
    }

    fn on_post(&mut self, post: &mut PostStack) {
        if !self.built {
            // The window is built here, the first time: the stack's effects and their properties are known now.
            // The depth of field starts with the Depth scene's lens (a long one, focused at 14 m), so the editor shows its real values.
            let lens = self.worlds.get(3).and_then(|w| w.camera.and_then(|id| w.scene.get(id))).and_then(|n| n.camera());
            if let (Some(lens), Some(dof)) = (lens, post.get_mut::<nano_engine::DepthOfField>()) {
                dof.set_camera(lens);
            }
            let theme: Rc<dyn nano_engine::AppTheme> = self.ui.as_ref().map(|ui| ui.theme().clone()).unwrap_or_else(|| Rc::new(nano_engine::DefaultTheme));
            // POST2_SET="Name=value;Name=value" sets properties of the chosen effect before the editor is built (an enum by its index,
            // a bool as 0 or 1; a vector is not settable this way): for repeatable shots.
            if let Ok(list) = std::env::var("POST2_SET") {
                let effects = post.effects();
                let listed: Vec<usize> = EFFECTS.iter().filter_map(|(name, _)| effects.iter().position(|(n, _)| n == name)).collect();
                let chosen = std::env::var("POST2_EFFECT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
                if let Some(&index) = listed.get(chosen) {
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
            }
            self.build_window(post, &*theme);
        }
        // Edits from the editor, and the on/off toggle: into the stack.
        let selected = self.c.effect.get().min(self.listed.len().saturating_sub(1));
        for (slot, name, value) in self.edits.borrow_mut().drain(..) {
            if let Some(&index) = self.listed.get(slot) {
                post.set_property_of(index, name, value);
            }
        }
        if let (Some(on), Some(&index)) = (self.enable_request.take(), self.listed.get(selected)) {
            self.on[index] = on;
        }
        // The chosen effect changed: its column shows, and the toggle shows its state.
        if selected != self.shown_effect {
            self.shown_effect = selected;
            if let Some(ui) = &mut self.ui {
                for (slot, &id) in self.columns.iter().enumerate() {
                    ui.with_control(id, |c| c.base_mut().visible = slot == selected);
                }
            }
            if let Some(&index) = self.listed.get(selected) {
                self.c.enabled.set(self.on[index]);
            }
        }
        // Every effect is on or off as the editor says (the ones the test cannot feed stay off).
        for index in 0..self.on.len() {
            let on = self.on[index] && self.listed.contains(&index);
            post.set_enabled_of(index, on);
        }
        self.motion_pass = false;
        for (slot, (name, _)) in EFFECTS.iter().enumerate() {
            if let Some(&index) = self.listed.get(slot) {
                if self.on[index] && (*name == "Temporal anti-aliasing" || *name == "Motion blur" || *name == "Screen-space reflections") {
                    self.motion_pass = true;
                }
            }
        }

        // What the effects need of the scene, every frame.
        let (Some(world), Some(renderer)) = (self.worlds.get(self.active), &self.renderer) else { return };
        let Some(node) = world.camera.and_then(|id| world.scene.get(id)) else { return };
        let Some(lens) = node.camera() else { return };
        let node_world = node.world();
        let camera = RtCamera {
            view_proj: lens.projection_matrix(self.aspect) * CameraComponent::view_matrix(&node_world),
            position: node_world.w_axis.truncate(),
            forward: node_world.transform_vector3(-Vec3::Z).normalize_or_zero(),
            near: lens.near,
            far: lens.far,
        };
        if let Some(taa) = post.get_mut::<Taa>() {
            self.jitter = taa.next_jitter();
        }
        if let Some(ssr) = post.get_mut::<nano_engine::Ssr>() {
            ssr.set_camera(node_world, lens.fov_y, lens.near, lens.far);
        }
        if let Some(gi) = post.get_mut::<nano_engine::GlobalIllumination>() {
            gi.set_camera(node_world, lens.fov_y, lens.near, lens.far);
        }
        if let Some(dof) = post.get_mut::<nano_engine::DepthOfField>() {
            // The lens (focus, f-stop, ...) was taken from the Depth scene's camera when the window was built; the editor owns it.
            dof.near = lens.near;
            dof.far = lens.far;
        }
        if let Some(motion) = post.get_mut::<nano_engine::MotionBlur>() {
            motion.frame_seconds = self.frame_seconds;
            motion.near = lens.near;
            motion.far = lens.far;
        }
        let sun = renderer.sun_volume(&world.scene);
        if let Some(volume) = post.get_mut::<nano_engine::Volumetrics>() {
            volume.prepare(camera, sun);
            volume.set_sun_disc(false);
        }
        post.set_exposure(1.0);
    }

    fn on_render(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        let mut drew = false;
        if let (Some(world), Some(renderer)) = (self.worlds.get(self.active), &mut self.renderer) {
            let aspect = sd.width() / sd.height();
            let mut frame = renderer.begin(sd);
            frame.set_ambient(1.0);
            if !world.scene.render(&mut frame, aspect) {
                eprintln!("[post test 2] the scene has no camera");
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
        sd.draw_rect(Rect::new(0.0, 0.0, 0.0, 0.0), theme.color(ThemeColor::Background));
        if let Some(font) = theme.font(FontRole::Title) {
            sd.draw_text(font, "Post Processing Test 2", 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            sd.draw_text(font, &self.fps_text, 40.0, 60.0, theme.color(ThemeColor::Text));
            sd.draw_text(font, "WASD to fly, right mouse to look, Shift faster. The window on the right: scene, effect, on/off and the effect's properties.", 40.0, 84.0, theme.color(ThemeColor::TextDim));
            let scene = SCENE_NAMES.get(self.active).copied().unwrap_or("");
            let on: Vec<&str> = EFFECTS.iter().enumerate().filter(|(slot, _)| self.listed.get(*slot).is_some_and(|&i| self.on.get(i).copied().unwrap_or(false))).map(|(_, (n, _))| *n).collect();
            let line = format!(
                "Scene: {scene}    Effects on: {}    Jitter: ({:+.2}, {:+.2}) px    {}",
                if on.is_empty() { "none".to_string() } else { on.join(", ") },
                self.jitter[0],
                self.jitter[1],
                self.world().map_or(String::new(), |w| format!("{} moving", w.movers.len()))
            );
            sd.draw_text(font, &line, 40.0, 108.0, theme.color(ThemeColor::Text));
            if let Some(report) = &self.report {
                sd.draw_text(font, report, 40.0, 132.0, theme.color(ThemeColor::AccentHover));
            }
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
        let _ = DESIGN;
    }
}
