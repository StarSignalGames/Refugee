//! The motion blur test: cubes sliding left and right, each at its own speed, so the blur can be
//! judged per speed. Still cubes stand beside the path to show whether the blur of a moving cube
//! reaches the still ones (it should only cover them where the moving cube really passes in front).
//!
//! Controls: M toggles motion blur (the panel does the same); the shutter buttons set how long the
//! exposure is. Bloom is off in this test, so only the blur shows.

use std::cell::Cell;
use std::rc::Rc;

use refugee_engine::glam::Vec3;
use refugee_engine::scene::rfmesh;
use refugee_engine::scene::{CameraComponent, LightComponent, NodeId, SceneGraph, Transform};
use refugee_engine::{
    AppState, Bloom, ControlId, FontRole, GameUI, IButton, Input, KeyCode, MotionBlur, PostProcess, PostStack, PreFrame, Rect, Renderer3d,
    SmartDraw, StateContext, ThemeColor,
};

use crate::bench_test::SCENE_PATH;
use crate::common::{back_button, new_ui, place_back};

/// Half the distance each cube travels, left to right, in scene units.
const TRAVEL: f32 = 8.0;
/// The speed of each moving cube (units per second), one per row, from the slowest to the fastest.
const SPEEDS: [f32; 5] = [1.0, 4.0, 10.0, 20.0, 35.0];
/// The rows' depths (z). The rows are one cube apart, so each cube has room to pass the others.
const ROWS_Z: [f32; 5] = [-6.0, -3.0, 0.0, 3.0, 6.0];
/// Where the still cubes stand: beside the path, on the left.
const STILL_X: f32 = -12.0;
/// The backdrop wall's depth (z), behind the rows.
const BACKDROP_Z: f32 = -12.0;
/// Distance from the camera to the rows, and how high it is.
const CAMERA_DISTANCE: f32 = 24.0;
const CAMERA_HEIGHT: f32 = 4.0;
const CAMERA_FOV_DEGREES: f32 = 60.0;

/// The side panel: where it is, in design units.
const PANEL_X: f32 = 880.0;
const PANEL_Y: f32 = 120.0;
const PANEL_W: f32 = 360.0;
const PANEL_H: f32 = 440.0;

/// One moving cube: its node, and the speed it moves at.
struct Slider {
    node: NodeId,
    speed: f32,
    row: usize,
}

pub struct StateMotionBlurTest {
    ui: Option<GameUI>,
    back: Rc<Cell<bool>>,
    back_id: Option<ControlId>,
    motion_on: Rc<Cell<bool>>,
    shutter: Rc<Cell<f32>>,
    m_was_down: bool,
    /// Space pauses the scene: the cubes hold still and the last frame's motion stays on screen.
    paused: bool,
    space_was_down: bool,
    time: f32,
    frame_seconds: f32,
    sliders: Vec<Slider>,
    scene: Option<SceneGraph>,
    renderer: Option<Renderer3d>,
    report: Option<String>,
}

impl StateMotionBlurTest {
    pub fn new() -> Self {
        Self {
            ui: None,
            back: Rc::new(Cell::new(false)),
            back_id: None,
            // POST_MOTION=0 starts with the blur off.
            motion_on: Rc::new(Cell::new(std::env::var("POST_MOTION").map_or(true, |v| v != "0"))),
            shutter: Rc::new(Cell::new(1.0)),
            m_was_down: false,
            paused: false,
            space_was_down: false,
            time: 0.0,
            frame_seconds: 1.0 / 60.0,
            sliders: Vec::new(),
            scene: None,
            renderer: None,
            report: None,
        }
    }
}

/// A position along the path at `time`: from -TRAVEL to +TRAVEL and back, at `speed` units per second.
fn position_at(time: f32, speed: f32, phase: f32) -> f32 {
    // A triangle wave: the phase advances speed / (4 TRAVEL) per second, so the cube moves at `speed`.
    let p = (time * speed / (4.0 * TRAVEL) + phase).fract();
    let tri = 1.0 - (2.0 * p - 1.0).abs();
    -TRAVEL + 2.0 * TRAVEL * tri
}

/// Builds the scene: a row of moving cubes per speed, still cubes beside the path, two lights and a camera.
fn build_scene(nodes: &[rfmesh::RfMeshNode]) -> (SceneGraph, Vec<Slider>) {
    let mut scene = SceneGraph::new();
    let root = scene.add("Motion blur test", None).expect("root");
    let cube_nodes: Vec<rfmesh::RfMeshNode> = nodes.iter().filter(|n| n.name == "Cube").cloned().collect();
    let mut sliders = Vec::new();
    for (row, (&z, &speed)) in ROWS_Z.iter().zip(SPEEDS.iter()).enumerate() {
        let mover = scene.add(format!("Mover {row}"), Some(root)).expect("mover");
        if let Some(node) = scene.get_mut(mover) {
            node.transform = Transform::from_translation(Vec3::new(0.0, 0.0, z));
        }
        rfmesh::instantiate(&mut scene, cube_nodes.clone(), Some(mover));
        sliders.push(Slider { node: mover, speed, row });

        let still = scene.add(format!("Still {row}"), Some(root)).expect("still");
        if let Some(node) = scene.get_mut(still) {
            node.transform = Transform::from_translation(Vec3::new(STILL_X, 0.0, z));
        }
        rfmesh::instantiate(&mut scene, cube_nodes.clone(), Some(still));
    }
    // A backdrop wall behind the rows: the trails of the cubes land on it.
    let backdrop = scene.add("Backdrop", Some(root)).expect("backdrop");
    if let Some(node) = scene.get_mut(backdrop) {
        node.transform = Transform { translation: Vec3::new(0.0, 0.0, BACKDROP_Z), rotation: Default::default(), scale: Vec3::new(40.0, 16.0, 1.0) };
    }
    rfmesh::instantiate(&mut scene, cube_nodes.clone(), Some(backdrop));
    for (k, position) in [Vec3::new(-6.0, 6.0, 4.0), Vec3::new(6.0, 6.0, -4.0)].into_iter().enumerate() {
        let light = scene.add(format!("Light {k}"), Some(root)).expect("light");
        if let Some(node) = scene.get_mut(light) {
            node.transform = Transform::from_translation(position);
            let mut point = LightComponent::point(Vec3::new(1.0, 0.95, 0.9), 6.0, 40.0);
            point.casts_shadows = false;
            node.add_component(point);
        }
    }
    let eye = Vec3::new(0.0, CAMERA_HEIGHT, CAMERA_DISTANCE);
    let camera = scene.add("Camera", None).expect("camera");
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform::from_matrix(refugee_engine::glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y).inverse());
        node.add_component(CameraComponent::new(CAMERA_FOV_DEGREES, 0.1, 500.0));
    }
    scene.set_active_camera(Some(camera));
    (scene, sliders)
}

impl AppState for StateMotionBlurTest {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        let theme = ctx.theme();
        let height = theme.metrics().button_height;
        self.back_id = Some(back_button(&mut ui, &*theme, &self.back));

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
                let (scene, sliders) = build_scene(&nodes);
                self.sliders = sliders;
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
        let m_down = input.key_down(KeyCode::KeyM);
        if m_down && !self.m_was_down {
            self.motion_on.set(!self.motion_on.get());
        }
        self.m_was_down = m_down;

        let space_down = input.key_down(KeyCode::Space);
        if space_down && !self.space_was_down {
            self.paused = !self.paused;
        }
        self.space_was_down = space_down;

        // While paused nothing is updated: the transforms of the last frame stay as they are, so
        // the motion pass measures the same motion every frame and the blur holds still on screen.
        if !self.paused {
            self.time += input.delta_time();
            self.frame_seconds = input.delta_time().max(1e-4);
            if let Some(scene) = &mut self.scene {
                for slider in &self.sliders {
                    let x = position_at(self.time, slider.speed, slider.row as f32 * 0.37);
                    if let Some(node) = scene.get_mut(slider.node) {
                        let z = ROWS_Z[slider.row];
                        node.transform.translation = Vec3::new(x, 0.0, z);
                    }
                }
                // World transforms are updated here; the motion pass compares them with the last update's.
                scene.update(input.delta_time());
            }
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
        if self.motion_on.get() {
            if let (Some(scene), Some(renderer)) = (&self.scene, &mut self.renderer) {
                if let Err(error) = renderer.draw_motion(frame, scene) {
                    eprintln!("[motion blur test] the motion pass could not be drawn: {error}");
                }
            }
        }
    }

    fn on_post(&mut self, post: &mut PostStack) {
        if let Some(bloom) = post.get_mut::<Bloom>() {
            bloom.set_enabled(false);
        }
        if let Some(motion) = post.get_mut::<MotionBlur>() {
            motion.set_enabled(self.motion_on.get());
            motion.shutter = self.shutter.get();
            motion.frame_seconds = self.frame_seconds;
        }
    }

    fn on_render(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        let mut drew = false;
        if let (Some(scene), Some(renderer)) = (&mut self.scene, &mut self.renderer) {
            let aspect = sd.width() / sd.height();
            let mut frame = renderer.begin(sd);
            if !scene.render(&mut frame, aspect) {
                eprintln!("[motion blur test] the scene has no camera");
            }
            drew = true;
        }
        if drew {
            sd.begin();
        }
    }

    fn on_overlay(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        if let Some(font) = theme.font(FontRole::Title) {
            sd.draw_text(font, "Motion Blur Test", 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            let mut y = 80.0;
            let lines = [
                "Five cubes slide left and right, each at its own speed (top row slowest, bottom row fastest).".to_string(),
                "The still cubes on the left stand beside the path: the blur must not spread onto them".to_string(),
                "except where a moving cube really passes in front of them.".to_string(),
            ];
            for line in &lines {
                sd.draw_text(font, line, 40.0, y, theme.color(ThemeColor::Text));
                y += 26.0;
            }
            if let Some(report) = &self.report {
                sd.draw_text(font, report, 40.0, y, theme.color(ThemeColor::AccentHover));
            }
            // The speeds, one line per row, top of the screen (the farthest row) first.
            let mut speeds_y = 200.0;
            for (row, speed) in SPEEDS.iter().enumerate() {
                let line = format!("row {}: {:.0} units/s", row + 1, speed);
                sd.draw_text(font, &line, 40.0, speeds_y, theme.color(ThemeColor::TextDim));
                speeds_y += 24.0;
            }
        }

        let panel = Rect::new(PANEL_X, PANEL_Y, PANEL_W, PANEL_H);
        sd.draw_rect(panel, theme.color(ThemeColor::Border));
        sd.draw_rect(panel.inset(2.0), theme.color(ThemeColor::Surface));
        if let Some(font) = theme.font(FontRole::Title) {
            sd.draw_text(font, "Motion blur", PANEL_X + 20.0, PANEL_Y + 18.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            let on = self.motion_on.get();
            let (text, color) = if on { ("ON", ThemeColor::Accent) } else { ("OFF", ThemeColor::TextDim) };
            let shutter = self.shutter.get();
            sd.draw_text(font, &format!("Motion blur  {text}"), PANEL_X + 20.0, PANEL_Y + 70.0, theme.color(color));
            sd.draw_text(font, &format!("Shutter {shutter:.1}: exposure 1/{:.0} s", 24.0 / shutter.max(0.01)), PANEL_X + 20.0, PANEL_Y + 110.0, theme.color(ThemeColor::Text));
            sd.draw_text(font, "The same at any frame rate.", PANEL_X + 20.0, PANEL_Y + 136.0, theme.color(ThemeColor::TextDim));
            sd.draw_text(font, "Bloom is off in this test.", PANEL_X + 20.0, PANEL_Y + 385.0, theme.color(ThemeColor::TextDim));
            let (text, color) = if self.paused { ("PAUSED", ThemeColor::Accent) } else { ("Space: pause", ThemeColor::TextDim) };
            sd.draw_text(font, text, PANEL_X + 20.0, PANEL_Y + 415.0, theme.color(color));
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
