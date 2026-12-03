// Console subsystem: the app always runs with a console window for log output alongside the Vulkan window.
#![windows_subsystem = "console"]

//! Refugee Scene Test: an app that opens a scene exported from Blender (File > Export > Refugee Scene) and plays it. The scene
//! is read from its folder: the graph, the one camera the scene uses, the lights, the animation of every node that has keyframes
//! (looping), the post-process settings (each effect on or off with its settings, set in Blender) and the environment map, which
//! is both the lighting and the skybox.
//!
//! Run it with the scene folder as the argument, or set SCENE_DIR; without either it opens the bundled Nano Engine intro (assets/nanoEngine; the earlier scenes are in assets/intro3 and assets/logo).
//! It runs until its window is closed.
//!
//! Environment: SCENE_SPEED=<x> plays faster or slower (1 by default); SCENE_TIME=<s> holds the animation at a time (for stills).

mod theme;

use std::path::PathBuf;
use std::rc::Rc;

use nano_engine::glam::Vec3;
use nano_engine::scene::rfscene::{self, GeoView, SceneFile, SceneInstance};
use nano_engine::scene::{CameraComponent, SceneGraph};
use nano_engine::{
    App, AppConfig, AppTheme, Environment, FontRole, GameAudio, GlobalIllumination, Graphics, Input, MotionBlur, PostStack, PreFrame, RtCamera,
    Renderer3d, ShadowView, SmartDraw, Ssr, Taa, ThemeColor, Volumetrics, WindowMode,
};

use theme::ThemeScene;

/// The bundled scene, relative to this crate.
const BUNDLED_SCENE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/nanoEngine");
/// The effects that need the motion pass (their velocity, surfaces and depth).
const MOTION_EFFECTS: [&str; 3] = ["Temporal anti-aliasing", "Screen-space reflections", "Motion blur"];

struct SceneApp {
    theme: Option<Rc<dyn AppTheme>>,
    folder: PathBuf,
    scene: Option<SceneGraph>,
    instance: Option<SceneInstance>,
    file: Option<SceneFile>,
    environment: Option<Environment>,
    renderer: Option<Renderer3d>,
    /// Whether the post-process settings were applied (once, at the first frame).
    applied: bool,
    /// Whether the motion pass runs (an effect that reads it is on in the scene's settings).
    motion: bool,
    /// The animation's clock, in seconds, and its speed.
    time: f32,
    speed: f32,
    hold_time: Option<f32>,
    /// How long the last frame took, and the aspect of the picture.
    frame_seconds: f32,
    aspect: f32,
    /// The exposure the scene asks for (a multiplier; Blender's stops as 2^stops).
    exposure: f32,
    /// The picture's height in pixels (lines are kept about a pixel wide at least).
    height_px: f32,
    /// This frame's jitter (from the temporal anti-aliasing, in post_process; given to the renderer in pre_draw).
    jitter: [f32; 2],
    /// What the app could not do, shown on screen.
    report: Vec<String>,
    fps_frames: u32,
    fps_time: f32,
    fps_text: String,
    /// SHOT=path saves a frame there and closes the app (for checking a scene from the command line).
    frames: u32,
    shot_taken: bool,
    /// SCENE_DT=<seconds>: the clock advances this much each frame instead of by the real time (plays like a steady frame rate, for
    /// captures). SEQ_DIR=<folder> SEQ_FRAMES=<a,b,c>: saves the picture at each of those animation frames, then closes.
    fixed_dt: Option<f32>,
    seq_dir: Option<PathBuf>,
    seq_frames: Vec<i32>,
    seq_next: usize,
    seq_pending: Option<i32>,
    /// SEQ_RUN=<seconds>:<count> (with SEQ_DIR): saves `count` consecutive pictures from that time, one per frame, to see what changes
    /// from one frame to the next.
    seq_run: Option<(f32, usize)>,
    seq_saved: usize,
}

impl SceneApp {
    fn new() -> Self {
        let folder = std::env::args().nth(1).map(PathBuf::from).or_else(|| std::env::var("SCENE_DIR").ok().map(PathBuf::from)).unwrap_or_else(|| PathBuf::from(BUNDLED_SCENE));
        Self {
            theme: None,
            folder,
            scene: None,
            instance: None,
            file: None,
            environment: None,
            renderer: None,
            applied: false,
            motion: false,
            time: 0.0,
            speed: std::env::var("SCENE_SPEED").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
            hold_time: std::env::var("SCENE_TIME").ok().and_then(|v| v.parse().ok()),
            frame_seconds: 1.0 / 60.0,
            aspect: 16.0 / 9.0,
            exposure: 1.0,
            height_px: 720.0,
            jitter: [0.0, 0.0],
            report: Vec::new(),
            fps_frames: 0,
            fps_time: 0.0,
            fps_text: String::from("FPS: measuring"),
            frames: 0,
            shot_taken: false,
            fixed_dt: std::env::var("SCENE_DT").ok().and_then(|v| v.parse().ok()),
            seq_dir: std::env::var("SEQ_DIR").ok().map(PathBuf::from),
            seq_frames: std::env::var("SEQ_FRAMES").ok().map(|v| v.split(',').filter_map(|f| f.trim().parse().ok()).collect()).unwrap_or_default(),
            seq_next: 0,
            seq_pending: None,
            seq_run: std::env::var("SEQ_RUN").ok().and_then(|v| {
                let (a, b) = v.split_once(':')?;
                Some((a.parse().ok()?, b.parse().ok()?))
            }),
            seq_saved: 0,
        }
    }

    /// The camera's shadow view, and its view for the effects.
    fn camera(&self) -> Option<(ShadowView, RtCamera)> {
        let scene = self.scene.as_ref()?;
        let camera = self.instance.as_ref()?.camera;
        let node = scene.get(camera)?;
        let lens = node.camera()?;
        let world = node.world();
        let position = world.w_axis.truncate();
        let forward = world.transform_vector3(-Vec3::Z).normalize_or_zero();
        let view = ShadowView { position, forward, fov_y: lens.fov_y, aspect: self.aspect, distance: 80.0 };
        let rt = RtCamera { view_proj: lens.projection_matrix(self.aspect) * CameraComponent::view_matrix(&world), position, forward, near: lens.near, far: lens.far };
        Some((view, rt))
    }

    /// Reads the scene folder and builds the scene into a graph.
    fn load(&mut self, gfx: &Graphics) {
        let file = match rfscene::load_folder(&self.folder) {
            Ok(file) => file,
            Err(error) => {
                self.report.push(format!("{}: {error}", self.folder.display()));
                return;
            }
        };
        let mut scene = SceneGraph::new();
        let instance = match rfscene::instantiate(&mut scene, &self.folder, &file) {
            Ok(instance) => instance,
            Err(error) => {
                self.report.push(format!("{}: {error}", self.folder.display()));
                return;
            }
        };
        if !instance.skipped.is_empty() {
            self.report.push(format!("not drawn yet (skeletal): {}", instance.skipped.join(", ")));
        }
        if let Some(env) = &instance.settings.environment {
            let path = self.folder.join(env);
            match Environment::load(gfx, &path) {
                Ok(environment) => self.environment = Some(environment),
                Err(error) => self.report.push(format!("environment {}: {error}", path.display())),
            }
        }
        self.motion = instance.settings.post.iter().any(|e| e.enabled && MOTION_EFFECTS.contains(&e.effect.as_str())) || MOTION_EFFECTS.iter().any(|e| instance.animates_switch(e));
        instance.apply(&mut scene, 0.0);
        scene.update(0.0);
        self.scene = Some(scene);
        self.instance = Some(instance);
        self.file = Some(file);
    }
}

impl App for SceneApp {
    fn config(&self) -> AppConfig {
        AppConfig {
            title: "Refugee Scene Test".into(),
            width: 1280,
            height: 720,
            window_mode: WindowMode::Windowed,
            vsync: false,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        }
    }

    fn create_theme(&mut self, gfx: &Graphics) -> Rc<dyn AppTheme> {
        Rc::new(ThemeScene::new(gfx))
    }

    fn start(&mut self, gfx: &Graphics, _audio: &GameAudio, theme: &Rc<dyn AppTheme>) {
        self.theme = Some(theme.clone());
        self.load(gfx);
    }

    fn wants_screenshot(&mut self) -> bool {
        self.frames += 1;
        if let (Some(_), Some((from, count))) = (&self.seq_dir, self.seq_run) {
            return self.time >= from && self.seq_saved + usize::from(self.seq_pending.is_some()) < count;
        }
        if self.seq_dir.is_some() {
            // A capture: ask for the picture the first time the animation reaches each wanted frame.
            if self.seq_pending.is_none() && self.seq_next < self.seq_frames.len() {
                let (fps, start) = self.file.as_ref().map(|f| (f.fps, f.frame_start)).unwrap_or((24.0, 1));
                let frame = start + (self.time * fps).floor() as i32;
                if frame >= self.seq_frames[self.seq_next] {
                    self.seq_pending = Some(self.seq_frames[self.seq_next]);
                    return true;
                }
            }
            return false;
        }
        std::env::var("SHOT").is_ok() && self.frames > 200 && !self.shot_taken
    }

    fn on_screenshot(&mut self, shot: &nano_engine::Screenshot) {
        if let (Some(dir), Some((_, count))) = (&self.seq_dir, self.seq_run) {
            let _ = std::fs::create_dir_all(dir);
            let path = dir.join(format!("r{:03}.png", self.seq_saved));
            if let Err(e) = shot.save_png(&path) {
                println!("[shot] could not save {}: {e}", path.display());
            }
            self.seq_saved += 1;
            if self.seq_saved >= count {
                self.shot_taken = true;
            }
            return;
        }
        if let Some(dir) = &self.seq_dir {
            let frame = self.seq_pending.take().unwrap_or(0);
            let _ = std::fs::create_dir_all(dir);
            let path = dir.join(format!("f{frame:04}.png"));
            if let Err(e) = shot.save_png(&path) {
                println!("[shot] could not save {}: {e}", path.display());
            }
            self.seq_next += 1;
            if self.seq_next >= self.seq_frames.len() {
                self.shot_taken = true;
            }
            return;
        }
        if let Ok(path) = std::env::var("SHOT") {
            match shot.save_png(&path) {
                Ok(()) => println!("[shot] saved {path}"),
                Err(e) => println!("[shot] could not save: {e}"),
            }
        }
        self.shot_taken = true;
    }

    fn wants_exit(&self) -> bool {
        self.shot_taken
    }

    fn update(&mut self, input: &Input) {
        self.fps_frames += 1;
        self.fps_time += input.delta_time();
        if self.fps_time >= 0.5 {
            self.fps_text = format!("FPS: {:.0}   frame: {:.2} ms", self.fps_frames as f32 / self.fps_time, self.fps_time * 1000.0 / self.fps_frames as f32);
            self.fps_frames = 0;
            self.fps_time = 0.0;
        }
        let dt = self.fixed_dt.unwrap_or(input.delta_time());
        self.frame_seconds = dt.max(1e-4);
        // The animation loops for as long as the app is open (or stays at SCENE_TIME).
        self.time += dt * self.speed;
        let time = self.hold_time.unwrap_or(self.time);
        let view = self.camera().map(|(v, _)| GeoView { eye: v.position, fov_y: v.fov_y, height_px: self.height_px });
        if let (Some(scene), Some(instance)) = (&mut self.scene, &mut self.instance) {
            instance.apply(scene, time);
            // The geometry nodes' meshes for this frame; the ones they replace go back to the renderer.
            for problem in instance.update_geometry(scene, time, view) {
                eprintln!("[scene] {problem}");
                self.report.push(problem);
            }
            let retired = instance.take_retired();
            if let Some(renderer) = &mut self.renderer {
                for mesh in &retired {
                    renderer.release_mesh(mesh);
                }
            }
            scene.update(dt);
        }
    }

    fn pre_draw(&mut self, frame: &PreFrame) {
        let (width, height) = frame.size();
        self.aspect = width as f32 / height.max(1) as f32;
        self.height_px = height.max(1) as f32;
        if self.renderer.is_none() && self.scene.is_some() {
            match Renderer3d::new(frame) {
                Ok(renderer) => self.renderer = Some(renderer),
                Err(error) => {
                    self.report.push(format!("the renderer could not be created: {error}"));
                    return;
                }
            }
        }
        let Some((view, _)) = self.camera() else { return };
        let (Some(scene), Some(renderer)) = (&self.scene, &mut self.renderer) else { return };
        renderer.set_jitter(self.jitter[0], self.jitter[1]);
        if self.motion {
            if let Err(error) = renderer.draw_motion(frame, scene) {
                eprintln!("[scene] the motion pass could not be drawn: {error}");
            }
        }
        if let Err(error) = renderer.update_directional_shadows(frame, scene, &view, true) {
            eprintln!("[scene] the sun's shadows could not be drawn: {error}");
        }
    }

    fn post_process(&mut self, post: &mut PostStack) {
        // The scene's settings, once: each effect on or off, with its settings (set in Blender).
        if !self.applied {
            self.applied = true;
            if let Some(instance) = &self.instance {
                if let Some((transform, stops)) = &instance.settings.tonemap {
                    // Blender's AgX and Filmic roll highlights off the same way; Standard keeps the engine's own curve.
                    post.set_tone_curve(if transform == "Standard" { nano_engine::post::ToneCurve::Reinhard } else { nano_engine::post::ToneCurve::AgX });
                    self.exposure = 2.0f32.powf(*stops);
                }
                for problem in rfscene::apply_post_settings(post, &instance.settings) {
                    eprintln!("[scene] {problem}");
                    self.report.push(problem);
                }
            }
        }
        // The animated post-process values, at this frame's time (a switch, a setting or the exposure keyed in Blender).
        post.set_exposure(self.exposure);
        if let Some(instance) = &self.instance {
            let time = self.hold_time.unwrap_or(self.time);
            for problem in instance.apply_post(post, time) {
                if !self.report.contains(&problem) {
                    eprintln!("[scene] {problem}");
                    self.report.push(problem);
                }
            }
        }
        let (Some((_, rt)), Some(instance), Some(scene)) = (self.camera(), &self.instance, &self.scene) else { return };
        let Some(camera_node) = scene.get(instance.camera) else { return };
        let Some(lens) = camera_node.camera().copied() else { return };
        let world = camera_node.world();
        if let Some(ssr) = post.get_mut::<Ssr>() {
            ssr.set_camera(world, lens.fov_y, lens.near, lens.far);
        }
        if let Some(gi) = post.get_mut::<GlobalIllumination>() {
            gi.set_camera(world, lens.fov_y, lens.near, lens.far);
        }
        if let Some(motion) = post.get_mut::<MotionBlur>() {
            motion.frame_seconds = self.frame_seconds;
            motion.near = lens.near;
            motion.far = lens.far;
        }
        if let Some(taa) = post.get_mut::<Taa>() {
            self.jitter = taa.next_jitter();
        }
        // The volumetric light: the lights that scatter (the sun with its shadows, and the lamps with their flag set in Blender).
        let sun = self.renderer.as_ref().and_then(|r| r.sun_volume(scene));
        let locals = self.renderer.as_ref().map(|r| r.volume_lights(scene));
        if let Some(volume) = post.get_mut::<Volumetrics>() {
            volume.prepare(rt, sun);
            if let Some(locals) = locals {
                volume.set_local_lights(locals);
            }
        }
    }

    fn draw(&mut self, sd: &mut SmartDraw) {
        sd.begin();
        let aspect = sd.width() / sd.height();
        let environment = self.environment.as_ref();
        if let (Some(scene), Some(renderer)) = (&mut self.scene, &mut self.renderer) {
            let mut frame = renderer.begin(sd);
            match environment {
                // The environment lights the scene and the reflections; its skybox is drawn behind everything.
                Some(environment) => {
                    if let Err(error) = frame.use_environment(environment) {
                        eprintln!("[scene] the environment could not be used: {error}");
                    }
                }
                // No environment: no ambient light either, so a dark surface stays dark (the lights and the emission still show).
                None => frame.set_ambient(0.0),
            }
            if !scene.render(&mut frame, aspect) {
                eprintln!("[scene] the scene has no camera");
            }
            if environment.is_some() {
                if let Err(error) = frame.draw_sky() {
                    eprintln!("[scene] the skybox could not be drawn: {error}");
                }
            }
        }
        sd.flush();
    }

    fn draw_overlay(&mut self, sd: &mut SmartDraw) {
        sd.begin();
        self.draw_text_lines(sd);
        sd.flush();
    }

    fn shutdown(&mut self) {
        // The GPU resources go before the engine tears Vulkan down.
        self.renderer = None;
        self.environment = None;
        self.scene = None;
        self.theme = None;
    }
}

impl SceneApp {
    /// The status lines, on top of the picture.
    fn draw_text_lines(&self, sd: &mut SmartDraw) {
        let Some(theme) = self.theme.clone() else { return };
        let Some(font) = theme.font(FontRole::Body) else { return };
        let title = match &self.file {
            Some(file) if !file.name.is_empty() => format!("Refugee Scene Test: {}", file.name),
            _ => "Refugee Scene Test".to_string(),
        };
        if let Some(title_font) = theme.font(FontRole::Title) {
            sd.draw_text(title_font, &title, 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        sd.draw_text(font, &self.fps_text, 40.0, 60.0, theme.color(ThemeColor::Text));
        if let (Some(instance), Some(file)) = (&self.instance, &self.file) {
            let length = instance.duration();
            let shown = if length > 0.0 { self.hold_time.unwrap_or(self.time).rem_euclid(length) } else { 0.0 };
            let line = format!(
                "{} nodes, {} animated, camera \"{}\"    {:.2} s of {:.2} s, looping",
                file.nodes.len(),
                file.nodes.iter().filter(|n| n.animated).count(),
                file.nodes[file.camera].name,
                shown,
                length,
            );
            sd.draw_text(font, &line, 40.0, 84.0, theme.color(ThemeColor::TextDim));
            let effects: Vec<&str> = instance.settings.post.iter().filter(|e| e.enabled).map(|e| e.effect.as_str()).collect();
            let on = if effects.is_empty() { "none".to_string() } else { effects.join(", ") };
            let env = self.environment.as_ref().map(|e| e.name().to_string()).unwrap_or_else(|| "none".to_string());
            sd.draw_text(font, &format!("Effects on: {on}    Environment (lighting and skybox): {env}"), 40.0, 108.0, theme.color(ThemeColor::TextDim));
        }
        sd.draw_text(font, &self.folder.display().to_string(), 40.0, 132.0, theme.color(ThemeColor::TextDim));
        for (line_index, report) in self.report.iter().enumerate() {
            sd.draw_text(font, report, 40.0, 156.0 + line_index as f32 * 22.0, theme.color(ThemeColor::AccentHover));
        }
    }

}

fn main() {
    nano_engine::run(SceneApp::new());
}
