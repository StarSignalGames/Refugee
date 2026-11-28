//! The post-processing test: a lit scene (lights over 1.0, so the bloom has something to catch)
//! with cubes that move fast (so the motion blur has something to blur). The motion pass draws each
//! mesh's motion, the scene goes into an HDR target, and the post processes run on it in order
//! (motion blur, then bloom). A panel on the right switches each effect on and off. Every post
//! process is tested here: add it to the panel.
//!
//! Controls: WASD to move relative to the camera, hold the right mouse button and move to look.
//! B toggles bloom, M toggles motion blur (the panel does the same).
//! POST_BLOOM=0 and POST_MOTION=0 start with that effect off.

use std::cell::Cell;
use std::rc::Rc;

use refugee_engine::glam::Vec3;
use refugee_engine::scene::rfmesh;
use refugee_engine::scene::{NodeId, SceneGraph, Transform};
use refugee_engine::{
    AppState, Bloom, ControlId, FontRole, GameUI, IButton, Input, KeyCode, MotionBlur, PostProcess, PostStack, PreFrame, Rect, Renderer3d,
    SmartDraw, StateContext, ThemeColor,
};

use crate::bench_test::{SCENE_PATH, StateBench};
use crate::common::{back_button, new_ui, place_back};
use crate::render_test::FlyCamera;

/// Blocks of cubes along each side, and lights among them.
const CUBES: usize = 3;
const LIGHTS: usize = 5;
const FLY_SPEED: f32 = 10.0;
/// How fast the moving cubes go round, in radians per second.
const MOVE_SPEED: f32 = 20.0;

/// The side panel: where it is, in design units.
const PANEL_X: f32 = 880.0;
const PANEL_Y: f32 = 120.0;
const PANEL_W: f32 = 360.0;
const PANEL_H: f32 = 440.0;

/// A cell of cubes that moves: its node, where it rests, and its phase.
struct Mover {
    node: NodeId,
    base: Vec3,
    phase: f32,
}

pub struct StatePostProcess {
    ui: Option<GameUI>,
    back: Rc<Cell<bool>>,
    back_id: Option<ControlId>,
    /// The effects' switches, shared with the panel's buttons.
    bloom_on: Rc<Cell<bool>>,
    motion_on: Rc<Cell<bool>>,
    /// The motion blur's shutter, shared with the panel's buttons.
    shutter: Rc<Cell<f32>>,
    b_was_down: bool,
    m_was_down: bool,
    time: f32,
    /// How long the last frame took, in seconds.
    frame_seconds: f32,
    movers: Vec<Mover>,
    scene: Option<SceneGraph>,
    renderer: Option<Renderer3d>,
    fly: Option<FlyCamera>,
    camera: Option<NodeId>,
    report: Option<String>,
}

/// Whether the effect named by `name` starts on: on unless its variable is set to 0.
fn starts_on(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| v != "0")
}

impl StatePostProcess {
    pub fn new() -> Self {
        Self {
            ui: None,
            back: Rc::new(Cell::new(false)),
            back_id: None,
            bloom_on: Rc::new(Cell::new(starts_on("POST_BLOOM"))),
            motion_on: Rc::new(Cell::new(starts_on("POST_MOTION"))),
            shutter: Rc::new(Cell::new(1.0)),
            b_was_down: false,
            m_was_down: false,
            time: 0.0,
            frame_seconds: 1.0 / 60.0,
            movers: Vec::new(),
            scene: None,
            renderer: None,
            fly: None,
            camera: None,
            report: None,
        }
    }
}

impl AppState for StatePostProcess {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        let theme = ctx.theme();
        let height = theme.metrics().button_height;
        self.back_id = Some(back_button(&mut ui, &*theme, &self.back));

        let bloom = self.bloom_on.clone();
        ui.add(
            IButton::new("Toggle bloom")
                .at(PANEL_X + 20.0, PANEL_Y + 180.0)
                .sized(220.0, height)
                .on_click(move || bloom.set(!bloom.get())),
        );
        let motion = self.motion_on.clone();
        ui.add(
            IButton::new("Toggle motion blur")
                .at(PANEL_X + 20.0, PANEL_Y + 300.0)
                .sized(220.0, height)
                .on_click(move || motion.set(!motion.get())),
        );
        let shutter = self.shutter.clone();
        ui.add(
            IButton::new("Shutter -")
                .at(PANEL_X + 20.0, PANEL_Y + 350.0)
                .sized(105.0, height)
                .on_click(move || shutter.set((shutter.get() - 0.1).max(0.0))),
        );
        let shutter = self.shutter.clone();
        ui.add(
            IButton::new("Shutter +")
                .at(PANEL_X + 135.0, PANEL_Y + 350.0)
                .sized(105.0, height)
                .on_click(move || shutter.set((shutter.get() + 0.1).min(1.0))),
        );
        self.ui = Some(ui);

        match rfmesh::load(std::path::Path::new(SCENE_PATH)) {
            Ok(nodes) => {
                let scene = StateBench::grid_scene(&nodes, CUBES, LIGHTS);
                // Every other cell moves. The cells are the nodes named "Cell i j".
                for id in scene.nodes_in_order() {
                    let Some(node) = scene.get(id) else { continue };
                    let Some(rest) = node.name.strip_prefix("Cell ") else { continue };
                    let mut parts = rest.split_whitespace().filter_map(|p| p.parse::<usize>().ok());
                    let (Some(i), Some(j)) = (parts.next(), parts.next()) else { continue };
                    if (i + j) % 2 == 0 {
                        self.movers.push(Mover { node: id, base: node.transform.translation, phase: (i * CUBES + j) as f32 * 0.7 });
                    }
                }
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
        // B toggles bloom, M motion blur: once per press.
        let b_down = input.key_down(KeyCode::KeyB);
        if b_down && !self.b_was_down {
            self.bloom_on.set(!self.bloom_on.get());
        }
        self.b_was_down = b_down;
        let m_down = input.key_down(KeyCode::KeyM);
        if m_down && !self.m_was_down {
            self.motion_on.set(!self.motion_on.get());
        }
        self.m_was_down = m_down;

        // The fly controls move the camera node.
        if let (Some(fly), Some(camera), Some(scene)) = (&mut self.fly, self.camera, &mut self.scene) {
            fly.update(input, input.delta_time(), FLY_SPEED);
            if let Some(node) = scene.get_mut(camera) {
                node.transform = Transform { translation: fly.position, rotation: fly.rotation(), scale: Vec3::ONE };
            }
        }
        // The moving cells circle their rest places.
        self.time += input.delta_time();
        self.frame_seconds = input.delta_time().max(1e-4);
        if let Some(scene) = &mut self.scene {
            for mover in &self.movers {
                let t = self.time * MOVE_SPEED + mover.phase;
                let offset = Vec3::new(t.cos() * 1.5, (2.0 * t).sin().abs() * 0.8, t.sin() * 1.5);
                if let Some(node) = scene.get_mut(mover.node) {
                    node.transform.translation = mover.base + offset;
                }
            }
            // World transforms are updated here; the motion pass compares them with the last update's.
            scene.update(input.delta_time());
        }
        if self.back.get() {
            ctx.pop();
        }
    }

    fn on_pre_render(&mut self, _ctx: &mut StateContext, frame: &PreFrame) {
        if self.scene.is_none() {
            return;
        }
        if self.renderer.is_none() {
            match Renderer3d::new(frame) {
                Ok(renderer) => self.renderer = Some(renderer),
                Err(error) => {
                    self.report = Some(format!("Renderer could not be created: {error}"));
                    return;
                }
            }
        }
        // The motion pass, when the blur is on: its velocity is what the blur reads.
        if self.motion_on.get() {
            if let (Some(scene), Some(renderer)) = (&self.scene, &mut self.renderer) {
                if let Err(error) = renderer.draw_motion(frame, scene) {
                    eprintln!("[post test] the motion pass could not be drawn: {error}");
                }
            }
        }
    }

    fn on_post(&mut self, post: &mut PostStack) {
        if let Some(bloom) = post.get_mut::<Bloom>() {
            bloom.set_enabled(self.bloom_on.get());
        }
        if let Some(motion) = post.get_mut::<MotionBlur>() {
            motion.set_enabled(self.motion_on.get());
            motion.shutter = self.shutter.get();
            motion.frame_seconds = self.frame_seconds;
        }
    }

    fn on_render(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        // The scene, into the HDR target (the post processes take it from there).
        let mut drew = false;
        if let (Some(scene), Some(renderer)) = (&mut self.scene, &mut self.renderer) {
            let aspect = sd.width() / sd.height();
            let mut frame = renderer.begin(sd);
            if !scene.render(&mut frame, aspect) {
                eprintln!("[post test] the scene has no camera");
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
            sd.draw_text(font, "Post Processing", 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            let mut y = 80.0;
            let lines = [
                format!("Scene: {CUBES}x{CUBES} cubes ({} moving), {LIGHTS} coloured point lights (over 1.0).", self.movers.len()),
                "The motion pass draws each mesh's motion, then the scene goes into an HDR target; the".to_string(),
                "post processes run on it in order (motion blur, bloom), then the UI is drawn over the result.".to_string(),
                "Controls: WASD to move relative to the camera, hold the right mouse button and move to look.".to_string(),
            ];
            for line in &lines {
                sd.draw_text(font, line, 40.0, y, theme.color(ThemeColor::Text));
                y += 26.0;
            }
            if let Some(report) = &self.report {
                sd.draw_text(font, report, 40.0, y, theme.color(ThemeColor::AccentHover));
            }
        }

        // The panel: a window to the side, with each effect and its state.
        let panel = Rect::new(PANEL_X, PANEL_Y, PANEL_W, PANEL_H);
        sd.draw_rect(panel, theme.color(ThemeColor::Border));
        sd.draw_rect(panel.inset(2.0), theme.color(ThemeColor::Surface));
        if let Some(font) = theme.font(FontRole::Title) {
            sd.draw_text(font, "Effects", PANEL_X + 20.0, PANEL_Y + 18.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            let state = |on: bool| if on { ("ON", ThemeColor::Accent) } else { ("OFF", ThemeColor::TextDim) };
            let (text, color) = state(self.bloom_on.get());
            sd.draw_text(font, &format!("Bloom (streaks)  {text}"), PANEL_X + 20.0, PANEL_Y + 70.0, theme.color(color));
            sd.draw_text(font, "Blue anamorphic streaks from", PANEL_X + 20.0, PANEL_Y + 110.0, theme.color(ThemeColor::TextDim));
            sd.draw_text(font, "the light over 1.0 in the scene.", PANEL_X + 20.0, PANEL_Y + 136.0, theme.color(ThemeColor::TextDim));

            let (text, color) = state(self.motion_on.get());
            let label = format!("Motion blur  {text}  (shutter {:.1})", self.shutter.get());
            sd.draw_text(font, &label, PANEL_X + 20.0, PANEL_Y + 230.0, theme.color(color));
            sd.draw_text(font, "Per pixel, from each mesh's motion", PANEL_X + 20.0, PANEL_Y + 262.0, theme.color(ThemeColor::TextDim));
            sd.draw_text(font, &format!("exposure 1/{:.0} s, any frame rate.", 24.0 / self.shutter.get().max(0.01)), PANEL_X + 20.0, PANEL_Y + 282.0, theme.color(ThemeColor::TextDim));

            sd.draw_text(font, "Order: motion blur, bloom, screen.", PANEL_X + 20.0, PANEL_Y + 405.0, theme.color(ThemeColor::TextDim));
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
