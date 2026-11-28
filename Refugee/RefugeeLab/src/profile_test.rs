//! Deferred renderer profile: a grid of cubes with the fly camera (WASD, and right-drag to look),
//! drawn only by the deferred renderer, and the GPU culling's counts on screen: how many nodes
//! there are, how many were rendered, and how many were culled.
//!
//! Options, from environment variables:
//! - `PROFILE_CUBES=N`: the grid is N x N cubes (default 40);
//! - `PROFILE_LIGHTS=N`: N point lights over the grid (default 16).
//!
//! The counts come back from the GPU a few frames late. The frame time is shown too.

use refugee_engine::glam::{Mat4, Vec3};
use refugee_engine::scene::rfmesh::{self};
use refugee_engine::scene::{NodeId, SceneGraph, Transform};
use refugee_engine::{
    AppState, ControlId, FontRole, GameUI, Input, PreFrame, Rect, Renderer3d, SmartDraw, StateContext, ThemeColor,
};

use crate::bench_test::{SCENE_PATH, StateBench, TEXT_SCALE};
use crate::common::{DESIGN, back_button, new_ui, place_back};
use crate::render_test::FlyCamera;

/// How fast the fly camera moves, in scene units per second.
const FLY_SPEED: f32 = 14.0;

fn env_number(name: &str, default: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

pub struct StateProfile {
    ui: Option<GameUI>,
    back: std::rc::Rc<std::cell::Cell<bool>>,
    back_id: Option<ControlId>,
    renderer: Option<Renderer3d>,
    scene: Option<SceneGraph>,
    camera: Option<NodeId>,
    fly: Option<FlyCamera>,
    cubes: usize,
    lights: usize,
    /// Frame timing: the last frame's duration, and the average over the last second.
    frame_seconds: f32,
    window_seconds: f32,
    window_frames: u32,
    fps: f32,
    report: Option<String>,
}

impl StateProfile {
    pub fn new() -> Self {
        Self {
            ui: None,
            back: std::rc::Rc::new(std::cell::Cell::new(false)),
            back_id: None,
            renderer: None,
            scene: None,
            camera: None,
            fly: None,
            cubes: env_number("PROFILE_CUBES", 40.0) as usize,
            lights: env_number("PROFILE_LIGHTS", 16.0) as usize,
            frame_seconds: 0.0,
            window_seconds: 0.0,
            window_frames: 0,
            fps: 0.0,
            report: None,
        }
    }
}

impl AppState for StateProfile {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        self.back_id = Some(back_button(&mut ui, &*ctx.theme(), &self.back));
        self.ui = Some(ui);
        match rfmesh::load(std::path::Path::new(SCENE_PATH)) {
            Ok(nodes) => {
                let scene = StateBench::grid_scene(&nodes, self.cubes, self.lights);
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
        if let Some(scene) = &mut self.scene {
            scene.update(input.delta_time());
        }
        // Frame timing, averaged over one-second windows.
        self.frame_seconds = input.delta_time();
        self.window_seconds += input.delta_time();
        self.window_frames += 1;
        if self.window_seconds >= 1.0 {
            self.fps = self.window_frames as f32 / self.window_seconds;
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
                    // This test profiles the deferred renderer only.
                    renderer.set_deferred(true);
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
            eprintln!("[profile] the G-buffer could not be drawn: {error}");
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
                eprintln!("[profile] the scene has no camera");
            }
            drew = true;
        }
        if drew {
            sd.begin();
        }

        // The counts: nodes, the ones rendered (visible to the GPU culling) and the ones culled.
        let stats = self.renderer.as_ref().map(|r| r.cull_stats()).unwrap_or_default();
        let culled = stats.total.saturating_sub(stats.visible);
        let lines = [
            format!("Nodes {}  Rendered:{}  Culled:{}", stats.total, stats.visible, culled),
            format!("FPS {:.0}  ({:.2} ms per frame)", self.fps, self.frame_seconds * 1000.0),
            format!("{} x {} cubes, {} point lights. WASD to move, right mouse to look.", self.cubes, self.cubes, self.lights),
        ];
        // Drawn at twice the lab's text size: every position is halved under a 2x transform.
        sd.set_transform(Mat4::from_scale(Vec3::splat(TEXT_SCALE)));
        if let Some(font) = theme.font(FontRole::Title) {
            sd.draw_text(font, "Deferred Profile", 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            for (i, line) in lines.iter().enumerate() {
                sd.draw_text(font, line, 40.0, 80.0 + i as f32 * 26.0, theme.color(ThemeColor::Text));
            }
            if let Some(report) = &self.report {
                sd.draw_text(font, report, 40.0, 200.0, theme.color(ThemeColor::AccentHover));
            }
        }
        sd.set_transform(Mat4::IDENTITY);
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
