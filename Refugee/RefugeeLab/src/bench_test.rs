//! Lighting benchmark: a grid of cubes lit by many point lights, drawn by the forward renderer or
//! the deferred one, and timed. The run lasts `BENCH_SECONDS` (default 12), the first second
//! excluded, then it prints the average frame rate and shows it on screen.
//!
//! Options, from environment variables:
//! - `BENCH_DEFERRED=1`: the deferred renderer (default: forward);
//! - `BENCH_CUBES=N`: the grid is N x N cubes (default 10; each cube is one mesh);
//! - `BENCH_LIGHTS=N`: N point lights, spread over the grid, without shadows (default 48);
//! - `BENCH_SECONDS=S`: how long to time (default 12).

use refugee_engine::glam::{Mat4, Vec3};
use refugee_engine::scene::rfmesh::{self, RfMeshNode};
use refugee_engine::scene::{CameraComponent, LightComponent, NodeId, SceneGraph, Transform};
use refugee_engine::{
    AppState, ControlId, FontRole, GameUI, Input, PreFrame, Rect, Renderer3d, SmartDraw, StateContext, ThemeColor,
};

use crate::common::{DESIGN, back_button, new_ui, place_back};
use crate::render_test::FlyCamera;
use refugee_engine::{KeyCode};

/// The test scene: the cube and the floor, from the early render test.
pub(crate) const SCENE_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/earlytest/test_scene.rfmesh");
/// Spacing between cubes, in scene units.
const SPACING: f32 = 3.0;
/// Height of the point lights above the floor, and their range.
const LIGHT_HEIGHT: f32 = 9.0;
const LIGHT_RANGE: f32 = 200.0;
/// How fast the fly camera moves, in scene units per second.
const FLY_SPEED: f32 = 12.0;
const CAMERA_FOV_DEGREES: f32 = 60.0;
/// Size of the on-screen text, as a multiple of the lab's normal size.
pub(crate) const TEXT_SCALE: f32 = 2.0;

fn env_number(name: &str, default: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

pub struct StateBench {
    ui: Option<GameUI>,
    back: std::rc::Rc<std::cell::Cell<bool>>,
    back_id: Option<ControlId>,
    renderer: Option<Renderer3d>,
    scene: Option<SceneGraph>,
    deferred: bool,
    cubes: usize,
    lights: usize,
    seconds: f32,
    /// Time since the test opened, and the frames drawn after the warm-up second.
    elapsed: f32,
    timed_frames: u32,
    timed_seconds: f32,
    report: Option<String>,
    /// The camera: its node, and the fly controls that move it (WASD, and right-drag to look).
    camera: Option<NodeId>,
    fly: Option<FlyCamera>,
    /// Whether the deferred-switch key (G) was down last frame, so a press switches once.
    g_was_down: bool,
}

impl StateBench {
    pub fn new() -> Self {
        Self {
            ui: None,
            back: std::rc::Rc::new(std::cell::Cell::new(false)),
            back_id: None,
            renderer: None,
            scene: None,
            deferred: std::env::var("BENCH_DEFERRED").is_ok_and(|v| v != "0"),
            cubes: env_number("BENCH_CUBES", 10.0) as usize,
            lights: env_number("BENCH_LIGHTS", 48.0) as usize,
            seconds: env_number("BENCH_SECONDS", 12.0),
            elapsed: 0.0,
            timed_frames: 0,
            timed_seconds: 0.0,
            report: None,
            camera: None,
            fly: None,
            g_was_down: false,
        }
    }

    fn mode_name(&self) -> &'static str {
        if self.deferred { "deferred" } else { "forward" }
    }

    /// Builds the scene: a grid of cubes, the lights above it, and a camera looking down on it.
    /// The grid scene: `cubes` x `cubes` cubes from the file's cube mesh, and `lights` point
    /// lights over them, and a camera looking down at the centre.
    pub(crate) fn grid_scene(nodes: &[RfMeshNode], cubes: usize, lights: usize) -> SceneGraph {
        let mut scene = SceneGraph::new();
        let root = scene.add("Bench", None).expect("root");
        let cube_nodes: Vec<RfMeshNode> = nodes.iter().filter(|n| n.name == "Cube").cloned().collect();
        let half = (cubes as f32 - 1.0) * 0.5 * SPACING;
        for i in 0..cubes {
            for j in 0..cubes {
                let cell = scene.add(format!("Cell {i} {j}"), Some(root)).expect("cell");
                if let Some(node) = scene.get_mut(cell) {
                    node.transform = Transform::from_translation(Vec3::new(i as f32 * SPACING - half, 0.0, j as f32 * SPACING - half));
                }
                rfmesh::instantiate(&mut scene, cube_nodes.clone(), Some(cell));
            }
        }
        // The lights, spread over the grid at a fixed height, each with its own colour. Positions
        // come from a fixed pattern, so every run lights the same places.
        let spread = (cubes as f32 - 1.0) * SPACING;
        for k in 0..lights {
            let fx = (k as f32 * 0.618_034).fract();
            let fz = (k as f32 * 0.754_877).fract();
            let hue = k as f32 / lights.max(1) as f32;
            let color = Vec3::new(0.5 + 0.5 * (hue * 6.28).cos(), 0.5 + 0.5 * (hue * 6.28 + 2.1).cos(), 0.5 + 0.5 * (hue * 6.28 + 4.2).cos());
            let light = scene.add(format!("Light {k}"), Some(root)).expect("light");
            if let Some(node) = scene.get_mut(light) {
                node.transform = Transform::from_translation(Vec3::new((fx - 0.5) * spread, LIGHT_HEIGHT, (fz - 0.5) * spread));
                let mut point = LightComponent::point(color, 15.0, LIGHT_RANGE);
                point.casts_shadows = false;
                node.add_component(point);
            }
        }
        // The camera, high and back, looking at the centre.
        let eye = Vec3::new(0.0, half + 4.0 + SPACING * cubes as f32 * 0.5, half + 6.0 + SPACING * cubes as f32 * 0.5);
        let camera = scene.add("Camera", None).expect("camera");
        if let Some(node) = scene.get_mut(camera) {
            node.transform = Transform::from_matrix(refugee_engine::glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y).inverse());
            node.add_component(CameraComponent::new(CAMERA_FOV_DEGREES, 0.1, 500.0));
        }
        scene.set_active_camera(Some(camera));
        scene
    }
}

impl AppState for StateBench {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        self.back_id = Some(back_button(&mut ui, &*ctx.theme(), &self.back));
        self.ui = Some(ui);
        match rfmesh::load(std::path::Path::new(SCENE_PATH)) {
            Ok(nodes) => {
                let scene = Self::grid_scene(&nodes, self.cubes, self.lights);
                // The fly camera starts at the camera node build_scene placed, looking at the centre.
                self.camera = scene.active_camera();
                if let Some(node) = self.camera.and_then(|id| scene.get(id)) {
                    self.fly = Some(FlyCamera::look_at(node.transform.translation, Vec3::ZERO));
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
        // The fly controls move the camera node.
        if let (Some(fly), Some(camera), Some(scene)) = (&mut self.fly, self.camera, &mut self.scene) {
            fly.update(input, input.delta_time(), FLY_SPEED);
            if let Some(node) = scene.get_mut(camera) {
                node.transform = Transform { translation: fly.position, rotation: fly.rotation(), scale: Vec3::ONE };
            }
        }
        // G switches between the deferred and the forward renderer, once per press.
        let g_down = input.key_down(KeyCode::KeyG);
        if g_down && !self.g_was_down {
            self.deferred = !self.deferred;
            if let Some(renderer) = &mut self.renderer {
                renderer.set_deferred(self.deferred);
            }
        }
        self.g_was_down = g_down;
        // World transforms are updated here (the renderer draws them as of the last update).
        if let Some(scene) = &mut self.scene {
            scene.update(input.delta_time());
        }
        if self.report.is_none() && self.scene.is_some() {
            // The first second is warm-up (shader and pipeline setup, the first frames' uploads).
            self.elapsed += input.delta_time();
            if self.elapsed > 1.0 {
                self.timed_frames += 1;
                self.timed_seconds += input.delta_time();
            }
            if self.elapsed >= self.seconds {
                let fps = self.timed_frames as f32 / self.timed_seconds.max(1e-6);
                let line = format!(
                    "[bench] {}: {} self.cubes ({} meshes), {} point self.lights: {} frames in {:.2} s = {:.1} fps ({:.2} ms per frame)",
                    self.mode_name(),
                    self.cubes * self.cubes,
                    self.cubes * self.cubes * 2,
                    self.lights,
                    self.timed_frames,
                    self.timed_seconds,
                    fps,
                    1000.0 / fps.max(1e-6)
                );
                println!("{line}");
                eprintln!("{line}");
                // The result stays on screen: the lab does not quit, so the fly controls and Back still work.
                self.report = Some(line);
            }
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
        let (width, height) = frame.size();
        let aspect = width as f32 / height.max(1) as f32;
        if let Err(error) = renderer.render_gbuffer(frame, scene, aspect) {
            eprintln!("[bench] the G-buffer could not be drawn: {error}");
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
                eprintln!("[bench] the scene has no camera");
            }
            drew = true;
        }
        if drew {
            sd.begin();
        }

        if let Some(font) = theme.font(FontRole::Title) {
            sd.set_transform(Mat4::from_scale(Vec3::splat(TEXT_SCALE)));
            sd.draw_text(font, "Lighting Benchmark", 40.0, 30.0, theme.color(ThemeColor::Text));
            sd.set_transform(Mat4::IDENTITY);
        }
        // The text is drawn at twice its size: every position is halved under a 2x transform.
        sd.set_transform(Mat4::from_scale(Vec3::splat(TEXT_SCALE)));
        if let Some(font) = theme.font(FontRole::Body) {
            let lines = [
                format!("Renderer: {} (BENCH_DEFERRED=1 for deferred)", self.mode_name()),
                format!("{} x {} self.cubes ({} meshes), {} point self.lights, no shadows", self.cubes, self.cubes, self.cubes * self.cubes * 2, self.lights),
                format!("Timing {:.0} s after a 1 s warm-up. The result is printed to the console.", self.seconds),
                "Controls: WASD to move, hold the right mouse button and move to look, G to switch renderer".to_string(),
            ];
            for (i, line) in lines.iter().enumerate() {
                sd.draw_text(font, line, 40.0, 80.0 + i as f32 * 26.0, theme.color(ThemeColor::Text));
            }
            if let Some(report) = &self.report {
                sd.draw_text(font, report, 40.0, 180.0, theme.color(ThemeColor::AccentHover));
            }
        }
        sd.set_transform(Mat4::IDENTITY);
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
