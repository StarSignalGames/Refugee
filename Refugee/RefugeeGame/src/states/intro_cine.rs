//! The opening cinematic: a man wakes in a jungle and finds a utopian city beyond the trees. It is a Blender export in
//! `assets/scenes/IntroCine` (built by `BlenderXPort/scenes/make_introcine_scene.py`), cut to the narration, which it
//! follows. The scene switches the sky system on, so the engine's procedural sky lights it and is drawn behind it.
//! A left click, Space or Escape skips it. When it ends the state pops, back to whatever pushed it.
//!
//! For checking the pictures, `REFUGEE_CINE_SHOTS="4,12.5,31"` renders those moments (in seconds), saves each as a PNG
//! into `REFUGEE_CINE_OUT` (the current folder by default) and quits.

use std::path::{Path, PathBuf};

use nano_engine::glam::Vec3;
use nano_engine::post::PostStack;
use nano_engine::scene::rfscene::{self, SceneInstance};
use nano_engine::scene::{CameraComponent, SceneGraph};
use nano_engine::serde_json::Value;
use nano_engine::{
    AppState, Clouds, DepthOfField, GlobalIllumination, Input, KeyCode, MotionBlur, MouseButton,
    Music, PlaybackState, PreFrame, Renderer3d, RtCamera, Screenshot, ShadowView, SmartDraw, Sky,
    Ssr, StateContext, Taa, Volumetrics,
};

use super::logo::PostBefore;
use crate::ASSETS;

const SCENE: &str = "scenes/IntroCine";
const NARRATION: &str = "Narration/IntroCine/Where the Hell Am I.mp3";
/// The most a silent cinematic advances in one frame, so a hitch does not skip part of it.
const MAX_STEP: f32 = 0.1;
/// Skips are ignored this long, so the click that started the cinematic does not end it.
const SKIP_GRACE: f32 = 0.5;
/// Frames drawn at a moment before its screenshot, for the temporal effects to settle.
const SETTLE_FRAMES: u32 = 40;

/// One shot of the cinematic (`cine.json`).
struct Shot {
    start: f32,
    /// How far the sun's shadows reach (metres).
    shadow_distance: f32,
    /// The haze's density in the volumetric light.
    fog: f32,
}

struct Cine {
    graph: SceneGraph,
    instance: SceneInstance,
    sky: Option<Sky>,
    ambient: f32,
    shots: Vec<Shot>,
    length: f32,
}

impl Cine {
    fn load(folder: &Path) -> Result<Self, String> {
        let file = rfscene::load_folder(folder).map_err(|e| e.to_string())?;
        let mut graph = SceneGraph::new();
        let instance = rfscene::instantiate(&mut graph, folder, &file).map_err(|e| e.to_string())?;
        for name in &instance.skipped {
            eprintln!("[cine] not loaded: {name}");
        }
        let (mut sky, mut ambient) = (None, 0.0);
        if let Some(scene_sky) = &instance.settings.sky {
            sky = Some(Sky::with_settings(scene_sky.settings.clone()));
            ambient = scene_sky.ambient;
        }

        let text = std::fs::read(folder.join("cine.json")).map_err(|e| format!("cine.json: {e}"))?;
        let json: Value = nano_engine::serde_json::from_slice(&text).map_err(|e| format!("cine.json: {e}"))?;
        let number = |v: &Value, default: f32| v.as_f64().map_or(default, |x| x as f32);
        let shots: Vec<Shot> = json["shots"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|s| Shot {
                start: number(&s["start"], 0.0),
                shadow_distance: number(&s["shadow_distance"], 60.0),
                fog: number(&s["fog"], 0.005),
            })
            .collect();
        if shots.is_empty() {
            return Err("cine.json has no shots".into());
        }
        let length = number(&json["length"], instance.duration());

        instance.apply(&mut graph, 0.0);
        graph.update(0.0);
        Ok(Self { graph, instance, sky, ambient, shots, length })
    }

    fn shot_index(&self, time: f32) -> usize {
        self.shots.iter().rposition(|s| s.start <= time + 1e-4).unwrap_or(0)
    }

    /// The time to pose the scene at. The animation is sampled between frames, which across a cut would sweep the
    /// camera from one shot to the next, so the last frame before a cut is held.
    fn pose_time(&self, time: f32) -> f32 {
        let frame = 1.0 / 24.0;
        for shot in &self.shots[1..] {
            if time > shot.start - frame && time < shot.start - 1e-4 {
                return shot.start - frame;
            }
        }
        time
    }

    fn camera(&self, aspect: f32) -> Option<(ShadowView, RtCamera, CameraComponent)> {
        let node = self.graph.get(self.instance.camera)?;
        let lens = *node.camera()?;
        let world = node.world();
        let position = world.w_axis.truncate();
        let forward = world.transform_vector3(-Vec3::Z).normalize_or_zero();
        let distance = 60.0;
        let view = ShadowView { position, forward, fov_y: lens.fov_y, aspect, distance };
        let rt = RtCamera {
            view_proj: lens.projection_matrix(aspect) * CameraComponent::view_matrix(&world),
            position,
            forward,
            near: lens.near,
            far: lens.far,
        };
        Some((view, rt, lens))
    }
}

/// The screenshot run (`REFUGEE_CINE_SHOTS`).
struct Capture {
    times: Vec<f32>,
    next: usize,
    frames: u32,
    folder: PathBuf,
    waiting: bool,
}

impl Capture {
    fn from_env() -> Option<Self> {
        let list = std::env::var("REFUGEE_CINE_SHOTS").ok()?;
        let times: Vec<f32> = list.split(',').filter_map(|t| t.trim().parse().ok()).collect();
        let folder = std::env::var("REFUGEE_CINE_OUT").unwrap_or_else(|_| ".".into()).into();
        (!times.is_empty()).then_some(Self { times, next: 0, frames: 0, folder, waiting: false })
    }
}

pub struct StateIntroCine {
    cine: Option<Cine>,
    renderer: Option<Renderer3d>,
    music: Option<Music>,
    capture: Option<Capture>,
    entered: bool,
    /// The cinematic's clock, in seconds.
    time: f32,
    /// Real seconds on screen, for the skip's grace time.
    shown: f32,
    shot: usize,
    /// This frame is the first of a new shot.
    cut: bool,
    leaving: bool,
    post_before: Option<PostBefore>,
    post_applied: bool,
    post_restored: bool,
    popped: bool,
    exposure: f32,
    jitter: [f32; 2],
    size: (f32, f32),
    frame_seconds: f32,
}

impl StateIntroCine {
    pub fn new() -> Self {
        Self {
            cine: None,
            renderer: None,
            music: None,
            capture: Capture::from_env(),
            entered: false,
            time: 0.0,
            shown: 0.0,
            shot: 0,
            cut: false,
            leaving: false,
            post_before: None,
            post_applied: false,
            post_restored: false,
            popped: false,
            exposure: 1.0,
            jitter: [0.0, 0.0],
            size: (1280.0, 720.0),
            frame_seconds: 1.0 / 60.0,
        }
    }

    /// Moves the clock on. While the narration plays it follows its position, so the two stay together.
    fn advance(&mut self, delta: f32) {
        if let Some(capture) = &self.capture {
            self.time = capture.times[capture.next.min(capture.times.len() - 1)];
            return;
        }
        self.time += match &self.music {
            Some(music) if music.state() == PlaybackState::Playing => {
                (music.position() as f32 - self.time).max(0.0)
            }
            _ => delta.min(MAX_STEP),
        };
    }
}

impl AppState for StateIntroCine {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.entered {
            return;
        }
        self.entered = true;
        ctx.stop_music(); // the menu's theme; the menu starts it again
        match Cine::load(&Path::new(ASSETS).join(SCENE)) {
            Ok(cine) => {
                println!("[cine] loaded {SCENE}");
                self.cine = Some(cine);
            }
            Err(e) => {
                eprintln!("[cine] {SCENE}: {e}");
                self.leaving = true;
                return;
            }
        }
        if self.capture.is_none() {
            let path = Path::new(ASSETS).join(NARRATION);
            match Music::open(ctx.audio(), &path) {
                Ok(music) => self.music = Some(music),
                Err(e) => eprintln!("[cine] {}: {e}", path.display()),
            }
        }
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        if self.post_restored {
            if !self.popped {
                self.popped = true;
                self.music = None;
                self.renderer = None;
                self.cine = None;
                ctx.pop();
            }
            return;
        }
        if self.leaving || self.renderer.is_none() {
            return; // the clock starts once the scene can be drawn
        }
        self.frame_seconds = input.delta_time().max(1e-4);
        self.shown += input.delta_time();
        self.advance(input.delta_time());

        let skipped = self.capture.is_none()
            && self.shown > SKIP_GRACE
            && (input.mouse_pressed(MouseButton::Left)
                || input.key_down(KeyCode::Space)
                || input.key_down(KeyCode::Escape));

        if let Some(capture) = &mut self.capture {
            if capture.next >= capture.times.len() {
                ctx.quit();
                return;
            }
            capture.frames += 1;
            if capture.frames == SETTLE_FRAMES && !capture.waiting {
                capture.waiting = true;
                ctx.request_screenshot();
            }
        }

        let Some(cine) = &mut self.cine else { return };
        if skipped || self.time >= cine.length {
            println!("[cine] {}", if skipped { "skipped" } else { "finished" });
            if let Some(music) = &self.music {
                music.stop();
            }
            self.leaving = true;
            return;
        }

        let shot = cine.shot_index(self.time);
        self.cut = shot != self.shot;
        self.shot = shot;

        let pose = cine.pose_time(self.time);
        cine.instance.apply(&mut cine.graph, pose);
        if let Some(sky) = &mut cine.sky {
            if let Some(node) = cine.graph.get(cine.instance.camera) {
                sky.set_observer(node.world().w_axis.truncate());
            }
            sky.update(input.delta_time());
            sky.apply(&mut cine.graph, None);
        }
        cine.graph.update(input.delta_time());
    }

    fn on_post(&mut self, post: &mut PostStack) {
        let before = self.post_before.get_or_insert_with(|| PostBefore::of(post));
        if self.leaving {
            before.restore(post);
            self.post_restored = true;
            return;
        }
        let aspect = self.size.0 / self.size.1;
        let (Some(cine), Some(renderer)) = (&self.cine, &self.renderer) else {
            post.set_exposure(0.0); // black until the scene can be drawn
            return;
        };

        if !self.post_applied {
            self.post_applied = true;
            if let Some((transform, stops)) = &cine.instance.settings.tonemap {
                post.set_tone_curve(if transform == "Standard" {
                    nano_engine::post::ToneCurve::Reinhard
                } else {
                    nano_engine::post::ToneCurve::AgX
                });
                self.exposure = 2.0f32.powf(*stops);
            }
            for problem in rfscene::apply_post_settings(post, &cine.instance.settings) {
                eprintln!("[cine] {problem}");
            }
        }
        // The keyed values (fades, depth of field), then the sky's adaptation over the exposure.
        post.set_exposure(self.exposure);
        for problem in cine.instance.apply_post(post, cine.pose_time(self.time)) {
            eprintln!("[cine] {problem}");
        }
        if let Some(sky) = &cine.sky {
            post.set_exposure(post.exposure() * sky.exposure());
        }

        let Some((_, rt, lens)) = cine.camera(aspect) else { return };
        let Some(world) = cine.graph.get(cine.instance.camera).map(|n| n.world()) else { return };
        if let Some(ssr) = post.get_mut::<Ssr>() {
            ssr.set_camera(world, lens.fov_y, lens.near, lens.far);
        }
        if let Some(gi) = post.get_mut::<GlobalIllumination>() {
            gi.set_camera(world, lens.fov_y, lens.near, lens.far);
        }
        if let Some(dof) = post.get_mut::<DepthOfField>() {
            dof.near = lens.near;
            dof.far = lens.far;
        }
        if let Some(blur) = post.get_mut::<MotionBlur>() {
            blur.frame_seconds = self.frame_seconds;
            blur.near = lens.near;
            blur.far = lens.far;
            // No smear from one shot into the next.
            if self.cut {
                nano_engine::PostProcess::set_enabled(blur, false);
            } else {
                nano_engine::PostProcess::set_enabled(blur, true);
            }
        }
        if let Some(taa) = post.get_mut::<Taa>() {
            if self.cut {
                taa.reset();
            }
            self.jitter = taa.next_jitter();
        }
        if let (Some(sky), Some(clouds)) = (&cine.sky, post.get_mut::<Clouds>()) {
            clouds.prepare(renderer, rt, sky);
        }
        let sun = renderer.sun_volume(&cine.graph);
        let fog = cine.shots[self.shot].fog;
        if let Some(volume) = post.get_mut::<Volumetrics>() {
            volume.prepare(rt, sun);
            volume.set_local_lights(renderer.volume_lights(&cine.graph));
            volume.set_fog_density(fog);
            volume.set_sun_scatter_intensity(2.2);
            volume.set_sky_haze(fog * 0.04);
            if let Some(sky) = &cine.sky {
                volume.set_sun_disc(false); // the sky draws its own
                volume.set_ambient(sky.ambient_radiance() * 0.35);
            }
        }
    }

    fn on_pre_render(&mut self, _ctx: &mut StateContext, frame: &PreFrame) {
        let (width, height) = frame.size();
        self.size = (width.max(1) as f32, height.max(1) as f32);
        let aspect = self.size.0 / self.size.1;
        if self.leaving {
            return;
        }
        let Some(cine) = &self.cine else { return };
        if self.renderer.is_none() {
            match Renderer3d::new(frame) {
                Ok(mut renderer) => {
                    // Many meshes and several lights: deferred draws each mesh once.
                    renderer.set_deferred(true);
                    self.renderer = Some(renderer);
                    if let Some(music) = &self.music {
                        music.play();
                    }
                }
                Err(error) => {
                    eprintln!("[cine] the renderer could not be created: {error}");
                    self.leaving = true;
                    return;
                }
            }
        }
        let Some(renderer) = &mut self.renderer else { return };
        let Some((mut view, ..)) = cine.camera(aspect) else { return };
        view.distance = cine.shots[self.shot].shadow_distance;
        renderer.set_jitter(self.jitter[0], self.jitter[1]);
        if let Some(sky) = &cine.sky
            && let Err(error) = renderer.update_sky(frame, sky)
        {
            eprintln!("[cine] the sky could not be made: {error}");
        }
        if let Err(error) = renderer.skin_meshes(frame, &cine.graph) {
            eprintln!("[cine] the man could not be posed: {error}");
        }
        match renderer.begin_shadows(frame) {
            Ok(mut shadows) => {
                cine.graph.render_shadows(&mut shadows);
                shadows.finish();
            }
            Err(error) => eprintln!("[cine] point light shadows could not be drawn: {error}"),
        }
        if let Err(error) = renderer.update_directional_shadows(frame, &cine.graph, &view, true) {
            eprintln!("[cine] the sun's shadows could not be drawn: {error}");
        }
        if let Err(error) = renderer.draw_motion(frame, &cine.graph) {
            eprintln!("[cine] the motion pass could not be drawn: {error}");
        }
        if let Err(error) = renderer.render_gbuffer(frame, &cine.graph, aspect) {
            eprintln!("[cine] the G-buffer could not be drawn: {error}");
        }
    }

    fn on_render(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        if self.leaving {
            return;
        }
        let aspect = sd.width() / sd.height();
        let (Some(cine), Some(renderer)) = (&self.cine, &mut self.renderer) else { return };
        let mut frame = renderer.begin(sd);
        frame.set_ambient(cine.ambient);
        if let Some(sky) = &cine.sky
            && let Err(error) = frame.use_sky(sky)
        {
            eprintln!("[cine] {error}");
        }
        if !cine.graph.render(&mut frame, aspect) {
            eprintln!("[cine] the scene has no camera");
        }
        if cine.sky.is_some()
            && let Err(error) = frame.draw_sky()
        {
            eprintln!("[cine] the sky could not be drawn: {error}");
        }
        drop(frame);
        sd.begin();
    }

    fn on_screenshot(&mut self, _ctx: &mut StateContext, shot: &Screenshot) {
        let Some(capture) = &mut self.capture else { return };
        let Some(&time) = capture.times.get(capture.next) else { return };
        let path = capture.folder.join(format!("cine_{:05.1}.png", time));
        match shot.save_png(&path) {
            Ok(()) => println!("[cine] saved {} ({:.1} ms a frame)", path.display(), self.frame_seconds * 1000.0),
            Err(e) => eprintln!("[cine] {}: {e}", path.display()),
        }
        capture.next += 1;
        capture.frames = 0;
        capture.waiting = false;
    }
}
