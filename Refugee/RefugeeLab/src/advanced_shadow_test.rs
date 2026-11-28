//! Advanced Point Shadows: a floor, a grid of cubes, and point lights that cast shadows, for
//! measuring the cost of point shadows before optimising them. Fly with WASD and right-drag; G
//! switches between the forward and the deferred renderer.
//!
//! Options, from environment variables:
//! - `SHADOW_CUBES=N`: the grid is N x N cubes (default 6);
//! - `SHADOW_LIGHTS=N`: N point lights that cast shadows, in a ring (default 6);
//! - `SHADOW_DEFERRED=1`: start with the deferred renderer (default: forward);
//! - `SHADOW_MOVERS=N`: N cubes that wander in bursts, then rest (default 4);
//! - `SHADOW_STILL=1`: start with the lights still;
//! - `SHADOW_LOOK_AWAY=1`: start with the camera turned away from the scene.
//!
//! The shadow savings can each be turned off, to measure them: `SHADOW_SLEEP=0`,
//! `SHADOW_FACE_KEYS=0`, `SHADOW_VIEW_CULL=0` (see the scene graph).
//!
//! The frame rate is shown, and the average over one-second windows is the baseline to beat.

use refugee_engine::glam::{Quat, Vec3};
use refugee_engine::scene::rfmesh::{self, RfMeshNode};
use refugee_engine::scene::Movement;
use refugee_engine::scene::{CameraComponent, LightComponent, NodeId, SceneGraph, Transform};
use refugee_engine::{
    AppState, ControlId, Font, GameUI, Input, KeyCode, PreFrame, Rect, Renderer3d, SmartDraw, StateContext, ThemeColor,
};

use crate::bench_test::SCENE_PATH;
use crate::common::{DESIGN, back_button, new_ui, place_back};
use crate::render_test::FlyCamera;

/// Spacing of the cubes, the height of the lights, and the range of the shadows.
const SPACING: f32 = 3.0;
const LIGHT_HEIGHT: f32 = 7.0;
const LIGHT_RANGE: f32 = 40.0;
const LIGHT_INTENSITY: f32 = 15.0;
/// Half-width of the ring the lights stand on.
const RING_RADIUS: f32 = 9.0;
const FLY_SPEED: f32 = 12.0;
/// The floor's width and depth, as a multiple of the file's floor.
const FLOOR_SCALE: f32 = 3.0;
/// The font of the body text and the title, in pixels.
const BODY_TEXT_SIZE: f32 = 22.0;
const TITLE_TEXT_SIZE: f32 = 30.0;
/// The lab's font (the same file the theme uses).
const FONT_BYTES: &[u8] = include_bytes!("../assets/fonts/Unispace.otf");
const CAMERA_FOV_DEGREES: f32 = 60.0;

fn env_number(name: &str, default: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Builds the scene: the file's floor, a grid of its cubes, a ring of shadow-casting point lights,
/// and a camera looking at the middle.
/// A cube that wanders: it moves for `WANDER_MOVE_TIME` seconds out of every `WANDER_PERIOD`,
/// then rests (and, resting, falls asleep for the shadows). Each has its own phase.
struct Wanderer {
    node: NodeId,
    base: Vec3,
    phase: f32,
    angle: f32,
}

const WANDER_PERIOD: f32 = 8.0;
const WANDER_MOVE_TIME: f32 = 2.0;

/// A light that moves: its node, and the phase and speed of its orbit.
#[derive(Clone, Copy)]
struct LightMotion {
    node: NodeId,
    phase: f32,
    speed: f32,
}

/// Where a moving light is at `time` seconds: it circles the scene and bobs up and down.
fn light_position(motion: &LightMotion, time: f32) -> Vec3 {
    let angle = motion.phase + time * motion.speed;
    let height = LIGHT_HEIGHT + 1.5 * (time * 0.7 + motion.phase).sin();
    Vec3::new(angle.cos() * RING_RADIUS, height, angle.sin() * RING_RADIUS)
}

fn shadow_scene(nodes: &[RfMeshNode], cubes: usize, lights: usize, movers: usize) -> (SceneGraph, Vec<LightMotion>, Vec<Wanderer>) {
    let mut scene = SceneGraph::new();
    let root = scene.add("Shadow scene", None).expect("root");

    // The floor: the file's floor, once. The file is Z-up (Blender's), so it is turned to Y-up
    // under its own node, as the render tests do for the whole scene.
    let floor_root = scene.add("Floor", Some(root)).expect("floor");
    if let Some(node) = scene.get_mut(floor_root) {
        // Scaled in the file's own axes before the turn: x and y are the floor, z is its height.
        node.transform = Transform {
            translation: Vec3::ZERO,
            rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
            scale: Vec3::new(FLOOR_SCALE, FLOOR_SCALE, 1.0),
        };
    }
    let floor: Vec<RfMeshNode> = nodes.iter().filter(|n| n.name == "Floor").cloned().collect();
    rfmesh::instantiate(&mut scene, floor, Some(floor_root));
    scene.set_movement(floor_root, Movement::Static);

    // The cubes, in a grid centred on the origin.
    let cube_nodes: Vec<RfMeshNode> = nodes.iter().filter(|n| n.name == "Cube").cloned().collect();
    let half = (cubes as f32 - 1.0) * 0.5 * SPACING;
    // The cells that wander, spread over the grid.
    let wander_cells: std::collections::HashSet<(usize, usize)> =
        (0..movers).map(|k| ((k * cubes / movers.max(1)) % cubes, (k * 3 + 1) % cubes)).collect();
    let mut wanderers = Vec::new();
    for i in 0..cubes {
        for j in 0..cubes {
            let base = Vec3::new(i as f32 * SPACING - half, 1.0, j as f32 * SPACING - half);
            let cell = scene.add(format!("Cell {i} {j}"), Some(root)).expect("cell");
            if let Some(node) = scene.get_mut(cell) {
                // The cubes are 2 units tall and centred on their origin: lifted by 1 so they stand on the floor.
                node.transform = Transform::from_translation(base);
            }
            rfmesh::instantiate(&mut scene, cube_nodes.clone(), Some(cell));
            if wander_cells.contains(&(i, j)) {
                // A cube that wanders stays dynamic (and sleeps when it rests).
                let phase = wanderers.len() as f32 * WANDER_PERIOD / movers.max(1) as f32;
                wanderers.push(Wanderer { node: cell, base, phase, angle: 0.0 });
            } else {
                scene.set_movement(cell, Movement::Static);
            }
        }
    }

    // The lights: spread round a ring above the scene, each one casting shadows and moving.
    let mut motions = Vec::with_capacity(lights);
    for k in 0..lights {
        let phase = k as f32 / lights.max(1) as f32 * std::f32::consts::TAU;
        let hue = k as f32 / lights.max(1) as f32;
        let color = Vec3::new(0.5 + 0.5 * (hue * 6.28).cos(), 0.5 + 0.5 * (hue * 6.28 + 2.1).cos(), 0.5 + 0.5 * (hue * 6.28 + 4.2).cos());
        let light = scene.add(format!("Light {k}"), Some(root)).expect("light");
        let motion = LightMotion { node: light, phase, speed: 0.4 + 0.15 * (k % 3) as f32 };
        if let Some(node) = scene.get_mut(light) {
            node.transform = Transform::from_translation(light_position(&motion, 0.0));
            // Point lights cast shadows by default.
            node.add_component(LightComponent::point(color, LIGHT_INTENSITY, LIGHT_RANGE));
        }
        motions.push(motion);
    }

    // The camera, high and back, looking at the middle of the scene.
    let eye = Vec3::new(0.0, 24.0 + half, 40.0 + half);
    let camera = scene.add("Camera", None).expect("camera");
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform::from_matrix(refugee_engine::glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y).inverse());
        node.add_component(CameraComponent::new(CAMERA_FOV_DEGREES, 0.1, 500.0));
    }
    scene.set_active_camera(Some(camera));
    (scene, motions, wanderers)
}

pub struct StateAdvancedShadows {
    ui: Option<GameUI>,
    back: std::rc::Rc<std::cell::Cell<bool>>,
    back_id: Option<ControlId>,
    renderer: Option<Renderer3d>,
    scene: Option<SceneGraph>,
    camera: Option<NodeId>,
    fly: Option<FlyCamera>,
    cubes: usize,
    lights: usize,
    motions: Vec<LightMotion>,
    /// The cubes that wander, and the clock they move by (it runs even when the lights are still).
    movers: Vec<Wanderer>,
    wander_time: f32,
    wander_count: usize,
    look_away: bool,
    time: f32,
    /// Whether the lights move (space toggles it). Paused, they hold their positions.
    lights_moving: bool,
    space_was_down: bool,
    body_font: Option<Font>,
    title_font: Option<Font>,
    deferred: bool,
    g_was_down: bool,
    frame_seconds: f32,
    window_seconds: f32,
    window_frames: u32,
    fps: f32,
    report: Option<String>,
}

impl StateAdvancedShadows {
    pub fn new() -> Self {
        Self {
            ui: None,
            back: std::rc::Rc::new(std::cell::Cell::new(false)),
            back_id: None,
            renderer: None,
            scene: None,
            camera: None,
            fly: None,
            cubes: env_number("SHADOW_CUBES", 6.0) as usize,
            lights: env_number("SHADOW_LIGHTS", 6.0) as usize,
            motions: Vec::new(),
            movers: Vec::new(),
            wander_time: 0.0,
            wander_count: env_number("SHADOW_MOVERS", 4.0) as usize,
            look_away: std::env::var("SHADOW_LOOK_AWAY").is_ok_and(|v| v != "0"),
            time: 0.0,
            // SHADOW_STILL=1 starts with the lights still (space starts them).
            lights_moving: std::env::var("SHADOW_STILL").map_or(true, |v| v == "0"),
            space_was_down: false,
            body_font: None,
            title_font: None,
            deferred: std::env::var("SHADOW_DEFERRED").is_ok_and(|v| v != "0"),
            g_was_down: false,
            frame_seconds: 0.0,
            window_seconds: 0.0,
            window_frames: 0,
            fps: 0.0,
            report: None,
        }
    }

    fn mode_name(&self) -> &'static str {
        if self.deferred { "deferred" } else { "forward" }
    }
}

impl AppState for StateAdvancedShadows {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        self.back_id = Some(back_button(&mut ui, &*ctx.theme(), &self.back));
        self.ui = Some(ui);
        // The text is rasterised at its own size, so it stays sharp (scaling a small font blurs it).
        let font = |size: f32| Font::from_bytes(ctx.graphics(), FONT_BYTES, size).ok();
        self.body_font = font(BODY_TEXT_SIZE);
        self.title_font = font(TITLE_TEXT_SIZE);
        match rfmesh::load(std::path::Path::new(SCENE_PATH)) {
            Ok(nodes) => {
                let (scene, motions, movers) = shadow_scene(&nodes, self.cubes, self.lights, self.wander_count);
                self.motions = motions;
                self.movers = movers;
                self.camera = scene.active_camera();
                if let Some(node) = self.camera.and_then(|id| scene.get(id)) {
                    let eye = node.transform.translation;
                    // Looking away: turned along the x axis, so the scene is behind and to the side.
                    let target = if self.look_away { eye + Vec3::new(100.0, 0.0, 0.0) } else { Vec3::ZERO };
                    self.fly = Some(FlyCamera::look_at(eye, target));
                }
                self.scene = Some(scene);
            }
            Err(error) => self.report = Some(format!("could not load the test scene: {error}")),
        }
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        if let (Some(ui), Some(id)) = (&mut self.ui, self.back_id) {
            ui.update(input);
            place_back(ui, id);
        }
        // G switches the renderer, once per press.
        let g_down = input.key_down(KeyCode::KeyG);
        if g_down && !self.g_was_down {
            self.deferred = !self.deferred;
            if let Some(renderer) = &mut self.renderer {
                renderer.set_deferred(self.deferred);
            }
        }
        self.g_was_down = g_down;
        // Space toggles the moving lights, once per press.
        let space_down = input.key_down(KeyCode::Space);
        if space_down && !self.space_was_down {
            self.lights_moving = !self.lights_moving;
        }
        self.space_was_down = space_down;
        self.wander_time += input.delta_time();
        // The lights move (their clock stops while they are paused).
        if self.lights_moving {
            self.time += input.delta_time();
        }
        if let Some(scene) = &mut self.scene {
            for motion in &self.motions {
                if let Some(node) = scene.get_mut(motion.node) {
                    node.transform.translation = light_position(motion, self.time);
                }
            }
            // The wandering cubes: each moves for a few seconds out of every few, then rests.
            for wanderer in &mut self.movers {
                let cycle = (self.wander_time + wanderer.phase) % WANDER_PERIOD;
                if cycle < WANDER_MOVE_TIME {
                    wanderer.angle += input.delta_time() * 1.5;
                }
                if let Some(node) = scene.get_mut(wanderer.node) {
                    node.transform.translation = wanderer.base + Vec3::new(wanderer.angle.cos() - 1.0, 0.0, wanderer.angle.sin()) * 1.5;
                }
            }
        }
        // The fly controls move the camera node.
        if let (Some(fly), Some(camera), Some(scene)) = (&mut self.fly, self.camera, &mut self.scene) {
            fly.update(input, input.delta_time(), FLY_SPEED);
            if let Some(node) = scene.get_mut(camera) {
                node.transform = Transform { translation: fly.position, rotation: fly.rotation(), scale: Vec3::ONE };
            }
        }
        if let Some(scene) = &mut self.scene {
            scene.update(input.delta_time());
        }
        // Frame timing, averaged over one-second windows.
        self.frame_seconds = input.delta_time();
        self.window_seconds += input.delta_time();
        self.window_frames += 1;
        if self.window_seconds >= 1.0 {
            self.fps = self.window_frames as f32 / self.window_seconds;
            let shadow = self.renderer.as_ref().map(|r| r.shadow_cull_stats()).unwrap_or_default();
            eprintln!(
                "[shadows] {} {} cubes, {} lights: {:.1} fps ({:.2} ms per frame) faces redrawn {} kept {} hidden {}",
                self.mode_name(),
                self.cubes * self.cubes,
                self.lights,
                self.fps,
                1000.0 / self.fps.max(1e-6),
                shadow.faces_drawn,
                shadow.faces_kept,
                shadow.faces_hidden
            );
            self.window_seconds = 0.0;
            self.window_frames = 0;
        }
        if self.back.get() {
            ctx.pop();
        }
    }

    fn on_pre_render(&mut self, _ctx: &mut StateContext, frame: &PreFrame) {
        let Some(scene) = &self.scene else { return };
        if self.renderer.is_none() {
            match Renderer3d::new(frame) {
                Ok(mut renderer) => {
                    renderer.set_deferred(self.deferred);
                    self.renderer = Some(renderer);
                }
                Err(error) => {
                    self.report = Some(format!("the renderer could not start: {error}"));
                    return;
                }
            }
        }
        let Some(renderer) = &mut self.renderer else { return };
        // The point-light shadow maps for this frame, before the frame's own passes.
        match renderer.begin_shadows(frame) {
            Ok(mut shadows) => {
                scene.render_shadows(&mut shadows);
                shadows.finish();
            }
            Err(error) => eprintln!("[shadows] the shadow maps could not be drawn: {error}"),
        }
        // The deferred renderer's G-buffer, when it is on.
        let (width, height) = frame.size();
        let aspect = width as f32 / height.max(1) as f32;
        if let Err(error) = renderer.render_gbuffer(frame, scene, aspect) {
            eprintln!("[shadows] the G-buffer could not be drawn: {error}");
        }
    }

    fn on_render(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        sd.draw_rect(Rect::new(0.0, 0.0, DESIGN.0, DESIGN.1), theme.color(ThemeColor::Background));

        let mut drew = false;
        if let (Some(scene), Some(renderer)) = (&self.scene, &mut self.renderer) {
            let aspect = sd.width() / sd.height();
            let mut frame = renderer.begin(sd);
            if !scene.render(&mut frame, aspect) {
                eprintln!("[shadows] the scene has no camera");
            }
            drew = true;
        }
        if drew {
            sd.begin();
        }

        // The main view's culling, on the GPU in both renderers (the counts come a few frames
        // late; with FORWARD_GPU_CULL=0 the forward renderer draws every node). Then the shadow
        // passes' culling.
        let nodes = self.scene.as_ref().map_or(0, |scene| scene.mesh_count());
        let (rendered, culled) = match self.renderer.as_ref().map(|r| r.cull_stats()) {
            Some(stats) if stats.total > 0 => (stats.visible as usize, stats.total.saturating_sub(stats.visible) as usize),
            _ => (nodes, 0),
        };
        let shadow = self.renderer.as_ref().map(|r| r.shadow_cull_stats()).unwrap_or_default();
        let lines = [
            format!("Renderer: {} (G to switch)", self.mode_name()),
            format!("FPS {:.0}  ({:.2} ms per frame)", self.fps, self.frame_seconds * 1000.0),
            format!("Nodes {}  Rendered:{}  Culled:{}", nodes, rendered, culled),
            format!("Shadow casts {}  Drawn:{}  Culled:{}", shadow.tested, shadow.tested.saturating_sub(shadow.culled), shadow.culled),
            format!("Shadow faces: redrawn {}  kept {}  hidden {}", shadow.faces_drawn, shadow.faces_kept, shadow.faces_hidden),
            format!("{} x {} cubes, {} point lights casting shadows", self.cubes, self.cubes, self.lights),
            format!("WASD to move, right mouse button to look. Space: lights {}", if self.lights_moving { "moving" } else { "static" }),
        ];
        if let Some(font) = &self.title_font {
            sd.draw_text(font, "Advanced Point Shadows", 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = &self.body_font {
            for (i, line) in lines.iter().enumerate() {
                sd.draw_text(font, line, 40.0, 90.0 + i as f32 * 34.0, theme.color(ThemeColor::Text));
            }
            if let Some(report) = &self.report {
                sd.draw_text(font, report, 40.0, 260.0, theme.color(ThemeColor::AccentHover));
            }
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
