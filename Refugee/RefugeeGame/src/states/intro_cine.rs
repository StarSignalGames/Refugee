//! The opening cinematic: a man wakes in a jungle and finds a utopian city beyond the trees. It is a Blender export in
//! `assets/scenes/IntroCine` (built by `BlenderXPort/scenes/make_introcine_scene.py`), cut to the narration, which it
//! follows. The scene switches the sky system on, so the engine's procedural sky lights it and is drawn behind it.
//! A left click, Space or Escape skips it. When it ends the state pops, back to whatever pushed it.
//!
//! For checking the pictures, `REFUGEE_CINE_SHOTS="4,12.5,31"` renders those moments (in seconds), saves each as a PNG
//! into `REFUGEE_CINE_OUT` (the current folder by default) and quits.

use std::path::{Path, PathBuf};

use nano_engine::glam::Vec3;
use nano_engine::post::{PostStack, SkinScattering};
use nano_engine::scene::fx::{atmospheres_from_json, Atmosphere, FxBatch, FxCamera, FxLight};
use nano_engine::scene::rfscene::{self, GeoView, SceneInstance};
use nano_engine::scene::{CameraComponent, SceneGraph};
use nano_engine::serde_json::Value;
use nano_engine::{
    AppState, Clouds, DepthOfField, GlobalIllumination, Input, KeyCode, MotionBlur, MouseButton,
    Music, PlaybackState, PreFrame, Renderer3d, RtCamera, Screenshot, ShadowView, SmartDraw, Sky,
    Ssr, StateContext, Taa, Volumetrics,
};

use super::logo::PostBefore;
use crate::narration::Narration;
use crate::playback::{Keys, Move, Transport};
use crate::ASSETS;

const SCENE: &str = "scenes/IntroCine";
const NARRATION: &str = "Narration/IntroCine/Where the Hell Am I.mp3";
/// The narration's lines, timed to it (a subtitle file).
const NARRATION_TEXT: &str = "Narration/IntroCine/Where the Hell Am I.srt";
/// The most a silent cinematic advances in one frame, so a hitch does not skip part of it.
const MAX_STEP: f32 = 0.1;
/// How far behind the narration the clock may fall before it jumps to it (smaller errors are eased out).
const RESYNC: f32 = 0.1;

/// The clock's next value while the narration plays. The audio's position only moves when the mixer takes another block (about
/// every 11 ms), so following it directly froze every other frame and jumped the next, and everything that moved shook. The
/// clock runs on the frame time instead, and is eased towards the audio; it never goes backwards.
fn follow_audio(time: f32, delta: f32, audio: f32) -> f32 {
    let step = delta.min(MAX_STEP);
    let behind = audio - (time + step);
    if behind > RESYNC {
        return audio;
    }
    time + (step + behind * (delta * 2.0).min(1.0)).max(0.0)
}
/// Skips are ignored this long, so the click that started the cinematic does not end it.
const SKIP_GRACE: f32 = 0.5;
/// Frames drawn at a moment before its screenshot, for the temporal effects to settle.
const SETTLE_FRAMES: u32 = 40;

/// How strongly each plant mesh of the scene sways in the wind (by the start of its name; anything else holds still).
pub(super) fn wind_strength(mesh: &str) -> f32 {
    const PLANTS: [(&str, f32); 10] = [
        ("Grass_", 1.8),
        ("Fern_", 1.4),
        ("Broad_", 1.2),
        ("Flower_", 1.0),
        ("Palm_", 1.1),
        ("Tree_", 0.9),
        ("CanopyRoof", 0.7),
        ("VinesRoof", 1.0),
        ("Curtain_LVines", 1.0),
        ("Curtain_RVines", 1.0),
    ];
    if let Some((_, strength)) = PLANTS.iter().find(|(name, _)| mesh.starts_with(name)) {
        return *strength;
    }
    if mesh.starts_with("Curtain_") { 0.6 } else { 0.0 }
}

/// One shot of the cinematic (`cine.json`).
struct Shot {
    start: f32,
    /// How far the sun's shadows reach (metres).
    shadow_distance: f32,
    /// The haze's density in the volumetric light.
    fog: f32,
    /// The haze changing during the shot: from this time to that one (seconds), to this density.
    fog_fade: Option<[f32; 3]>,
}

impl Shot {
    /// The haze's density at `time` (seconds).
    fn fog_at(&self, time: f32) -> f32 {
        let Some([from, to, density]) = self.fog_fade else { return self.fog };
        let t = ((time - from) / (to - from).max(1e-3)).clamp(0.0, 1.0);
        self.fog + (density - self.fog) * t * t * (3.0 - 2.0 * t)
    }
}

struct Cine {
    graph: SceneGraph,
    instance: SceneInstance,
    sky: Option<Sky>,
    ambient: f32,
    shots: Vec<Shot>,
    length: f32,
    /// The worlds in the sky (cine.json), each with the air round it.
    worlds: Vec<Atmosphere>,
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
                fog_fade: s["fog_fade"]
                    .as_array()
                    .filter(|a| a.len() == 3)
                    .map(|a| [number(&a[0], 0.0), number(&a[1], 0.0), number(&a[2], 0.0)]),
            })
            .collect();
        if shots.is_empty() {
            return Err("cine.json has no shots".into());
        }
        let length = number(&json["length"], instance.duration());

        instance.apply(&mut graph, 0.0);
        graph.update(0.0);
        let worlds = std::str::from_utf8(&text).ok().and_then(|t| atmospheres_from_json(t, rfscene::blender_to_engine()).ok()).unwrap_or_default();
        Ok(Self { graph, instance, sky, ambient, shots, length, worlds })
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

/// REFUGEE_CINE_OFF=clouds,volume,gi,motion,sunshadows,lampshadows,sky,dof,bloom,taa,wind,skin: features left out, to measure their cost.
fn off(feature: &str) -> bool {
    std::env::var("REFUGEE_CINE_OFF").is_ok_and(|list| list.split(',').any(|f| f.trim() == feature))
}

/// How often the sky moves on (seconds): see `on_update`.
const SKY_STEP: f32 = 0.25;

pub struct StateIntroCine {
    narration: Narration,
    sky_wait: f32,
    sky_started: bool,
    shadow_frame: u32,
    /// The wind's clock as of the last frame drawn.
    wind_time: f32,
    /// REFUGEE_CINE_PROFILE: (seconds rebuilding titles, frames, meshes replaced, largest rebuild in vertices, seconds).
    profile: Option<(f32, u32, usize, usize, f32)>,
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
    /// Set when previewed (the Cine Viewer): pause and wind instead of skip, and the last frame stays up.
    viewer: Option<Transport>,
    /// The clock is being wound this frame.
    winding: bool,
}

impl StateIntroCine {
    pub fn new() -> Self {
        Self {
            narration: Narration::new(),
            sky_wait: 0.0,
            sky_started: false,
            shadow_frame: 0,
            wind_time: 0.0,
            profile: std::env::var_os("REFUGEE_CINE_PROFILE").map(|_| (0.0, 0, 0, 0, 0.0)),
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
            viewer: None,
            winding: false,
        }
    }

    /// The cinematic with viewing controls (see [`Transport`]); Escape leaves it.
    pub fn preview() -> Self {
        Self { capture: None, viewer: Some(Transport::default()), ..Self::new() }
    }

    /// A previewed cinematic's last moment: it is held there.
    fn end(&self) -> f32 {
        self.cine.as_ref().map_or(0.0, |c| c.length - 1.0 / 48.0)
    }

    /// Moves the clock on. While the narration plays it follows its position, so the two stay together.
    fn advance(&mut self, delta: f32) {
        if let Some(capture) = &self.capture {
            self.time = capture.times[capture.next.min(capture.times.len() - 1)];
            return;
        }
        self.time = match &self.music {
            Some(music) if music.state() == PlaybackState::Playing => follow_audio(self.time, delta, music.position() as f32),
            _ => self.time + delta.min(MAX_STEP),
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
        if let Some(viewer) = &mut self.viewer {
            viewer.load_font(ctx.graphics());
        }
        match Narration::from_srt(Path::new(ASSETS).join(NARRATION_TEXT)) {
            Ok(narration) => self.narration = narration,
            Err(e) => eprintln!("[cine] {e}"), // the cinematic plays without its text
        }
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
        let before = self.time;
        let end = self.end();
        let movement = match &mut self.viewer {
            Some(viewer) => viewer.update(Keys::of(input), self.time, end, input.delta_time(), self.music.as_ref()),
            None => Move::Play,
        };
        match movement {
            Move::Play => self.advance(input.delta_time()),
            Move::Hold => {}
            Move::Jump(time) => self.time = time,
        }
        let viewing = self.viewer.is_some();
        if viewing {
            self.time = self.time.min(end);
        }
        self.winding = matches!(movement, Move::Jump(_));
        // How far the scene's own motion (its sky, its graph) moves on: not at all while the clock stands.
        let moved = if movement == Move::Play { input.delta_time() } else { (self.time - before).abs() };
        // The narration's text follows the narration (the clock follows the audio's position).
        self.narration.update(ctx.graphics(), Some(self.time), input.delta_time(), self.size.1);

        let skipped = if viewing {
            input.key_down(KeyCode::Escape)
        } else {
            self.capture.is_none()
                && self.shown > SKIP_GRACE
                && (input.mouse_pressed(MouseButton::Left)
                    || input.key_down(KeyCode::Space)
                    || input.key_down(KeyCode::Escape))
        };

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
        if skipped || (!viewing && self.time >= cine.length) {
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
        if let Some(viewer) = &mut self.viewer {
            viewer.zoom.restore(&mut cine.graph, cine.instance.camera);
        }
        // Where the scene is seen from (last frame's camera), so the titles' traced lines stay at least a pixel wide.
        let view = cine.camera(1.0).map(|(v, ..)| GeoView {
            eye: v.position,
            fov_y: v.fov_y,
            height_px: self.size.1,
        });
        let anim_scope = nano_engine::profile::scope("cine: animation");
        cine.instance.apply(&mut cine.graph, pose);
        drop(anim_scope);
        let _titles_scope = nano_engine::profile::scope("cine: titles (geometry nodes)");
        // The titles are geometry nodes: their meshes for this frame, the ones they replace back to the renderer.
        let started = std::time::Instant::now();
        for problem in cine.instance.update_geometry(&mut cine.graph, pose, view) {
            eprintln!("[cine] {problem}");
        }
        let retired = cine.instance.take_retired();
        if let Some(profile) = &mut self.profile {
            // REFUGEE_CINE_PROFILE: the titles' cost, once a second
            profile.0 += started.elapsed().as_secs_f32();
            profile.1 += 1;
            profile.2 += retired.len();
            profile.3 = profile.3.max(retired.iter().map(|m| m.vertices.len()).sum());
            profile.4 += input.delta_time();
            if profile.4 >= 1.0 {
                println!(
                    "[cine] t={:.1}s  frame {:.1} ms  titles rebuilt {:.1} ms/frame  meshes replaced {}  largest rebuild {} vertices",
                    self.time,
                    profile.4 / profile.1 as f32 * 1000.0,
                    profile.0 / profile.1 as f32 * 1000.0,
                    profile.2,
                    profile.3
                );
                *profile = (0.0, 0, 0, 0, 0.0);
            }
        }
        if let Some(renderer) = &mut self.renderer {
            for mesh in &retired {
                renderer.release_mesh(mesh);
            }
        }
        drop(_titles_scope);
        let sky_scope = nano_engine::profile::scope("cine: sky");
        if let Some(sky) = &mut cine.sky {
            // The sky moves on (its clouds, and where it is seen from) a few times a second, not every frame: each change
            // makes the renderer remake the sky's lighting cube and weather maps (3 to 6 ms), and the sun does not move here.
            self.sky_wait += moved;
            if self.sky_wait >= SKY_STEP || self.cut || !self.sky_started {
                if let Some(node) = cine.graph.get(cine.instance.camera) {
                    sky.set_observer(node.world().w_axis.truncate());
                }
                sky.update(self.sky_wait);
                self.sky_wait = 0.0;
                self.sky_started = true;
            }
            sky.apply(&mut cine.graph, None);
        }
        drop(sky_scope);
        let _graph_scope = nano_engine::profile::scope("cine: scene graph update");
        if let Some(viewer) = &mut self.viewer {
            viewer.zoom.apply(&mut cine.graph, cine.instance.camera, self.size.0 / self.size.1);
        }
        cine.graph.update(moved);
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
        if off("skin") && let Some(skin) = post.get_mut::<SkinScattering>() {
            skin.strength = 0.0;
        }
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
            // No smear from one shot into the next, nor while winding through.
            if self.cut || self.winding || self.viewer.as_ref().is_some_and(|v| v.zoom.moved()) {
                nano_engine::PostProcess::set_enabled(blur, false);
            } else {
                nano_engine::PostProcess::set_enabled(blur, true);
            }
        }
        if let Some(taa) = post.get_mut::<Taa>() {
            if self.cut || self.viewer.as_ref().is_some_and(|v| v.zoom.switched()) {
                taa.reset();
            }
            self.jitter = taa.next_jitter();
        }
        if let (Some(sky), Some(clouds)) = (&cine.sky, post.get_mut::<Clouds>()) {
            clouds.prepare(renderer, rt, sky);
            if off("clouds") {
                nano_engine::PostProcess::set_enabled(clouds, false);
            }
        }
        for (name, feature) in [("Indirect light", "gi"), ("Depth of field", "dof"), ("Bloom", "bloom"), ("Temporal anti-aliasing", "taa"),
                                ("Motion blur", "motion"), ("Volumetric lighting", "volume")] {
            if off(feature) && let Some(index) = post.effects().iter().position(|(n, _)| *n == name) {
                post.set_enabled_of(index, false);
            }
        }
        let sun = renderer.sun_volume(&cine.graph);
        let fog = cine.shots[self.shot].fog_at(self.time);
        if let Some(volume) = post.get_mut::<Volumetrics>()
            && !off("volume")
        {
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
                    // REFUGEE_CINE_RENDERER=forward draws it forward (each mesh once per light); deferred is the default.
                    let forward = std::env::var("REFUGEE_CINE_RENDERER").is_ok_and(|v| v.eq_ignore_ascii_case("forward"));
                    renderer.set_deferred(!forward);
                    println!("[cine] {} renderer", if forward { "forward" } else { "deferred" });
                    // The plants sway (REFUGEE_CINE_OFF=wind holds them still).
                    if !off("wind") {
                        for id in cine.graph.nodes_in_order() {
                            let Some(node) = cine.graph.get(id) else { continue };
                            for drawn in node.components().iter().filter_map(|c| c.as_static_mesh()) {
                                renderer.set_mesh_wind(&drawn.mesh, wind_strength(&drawn.mesh.name));
                            }
                        }
                    }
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
        // The wind runs on the cinematic's clock (held still, with its motion, across a cut).
        let previous = if self.cut { self.time } else { self.wind_time };
        renderer.set_wind_time(self.time, previous);
        self.wind_time = self.time;
        view.distance = cine.shots[self.shot].shadow_distance;
        renderer.set_jitter(self.jitter[0], self.jitter[1]);
        if let Some(sky) = &cine.sky
            && !off("sky")
            && let Err(error) = renderer.update_sky(frame, sky)
        {
            eprintln!("[cine] the sky could not be made: {error}");
        }
        if let Err(error) = renderer.skin_meshes(frame, &cine.graph) {
            eprintln!("[cine] the man could not be posed: {error}");
        }
        match renderer.begin_shadows(frame) {
            Ok(_) if off("lampshadows") => {}
            Ok(mut shadows) => {
                cine.graph.render_shadows(&mut shadows);
                shadows.finish();
            }
            Err(error) => eprintln!("[cine] point light shadows could not be drawn: {error}"),
        }
        // The sun's shadows keep what does not move and redraw only what does each frame (see the engine's dirshadow.rs);
        // everything is redrawn at a cut.
        self.shadow_frame = self.shadow_frame.wrapping_add(1);
        let redraw = self.cut || self.viewer.as_ref().is_some_and(|v| v.zoom.switched());
        if !off("sunshadows") && let Err(error) = renderer.update_directional_shadows(frame, &cine.graph, &view, redraw) {
            eprintln!("[cine] the sun's shadows could not be drawn: {error}");
        }
        // The G-buffer first: the motion pass draws its culled instances too.
        if let Err(error) = renderer.render_gbuffer(frame, &cine.graph, aspect) {
            eprintln!("[cine] the G-buffer could not be drawn: {error}");
        }
        if !off("motion") && let Err(error) = renderer.draw_motion(frame, &cine.graph) {
            eprintln!("[cine] the motion pass could not be drawn: {error}");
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
        if !cine.worlds.is_empty()
            && let Some(node) = cine.graph.get(cine.instance.camera)
        {
            let camera = FxCamera::from_world(&node.world());
            let sun = cine.sky.as_ref().map_or(Vec3::Y, |s| s.sun_direction());
            let mut batch = FxBatch::new();
            for world in &cine.worlds {
                batch.atmosphere(&camera, world, (self.time / 40.0).fract(), sun);
            }
            let light = FxLight { sun_dir: sun, ..FxLight::default() };
            if let Err(error) = frame.draw_fx(&batch, &light, self.time) {
                eprintln!("[cine] the effects could not be drawn: {error}");
            }
        }
        drop(frame);
        sd.begin();
    }

    fn on_overlay(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        if !self.leaving {
            self.narration.draw(sd);
            if let Some(viewer) = &self.viewer {
                viewer.draw(sd, "Opening Cinematic", self.time, self.end());
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shots_haze_fades_between_its_two_times() {
        let shot = Shot { start: 0.0, shadow_distance: 1.0, fog: 0.004, fog_fade: Some([10.0, 14.0, 0.002]) };
        assert_eq!(shot.fog_at(5.0), 0.004);
        assert!((shot.fog_at(12.0) - 0.003).abs() < 1e-6);
        assert!((shot.fog_at(20.0) - 0.002).abs() < 1e-6);
        assert_eq!(Shot { fog_fade: None, ..shot }.fog_at(20.0), 0.004);
    }

    #[test]
    fn the_clock_moves_evenly_under_a_stepping_audio_position() {
        // 5 ms frames against a position that moves in 10.67 ms blocks, as the mixer reports it.
        let (mut time, mut real) = (0.0f32, 0.0f32);
        let mut steps = Vec::new();
        for _ in 0..2000 {
            real += 0.005;
            let audio = (real / 0.010667).floor() * 0.010667;
            let next = follow_audio(time, 0.005, audio);
            steps.push(next - time);
            time = next;
        }
        assert!(steps.iter().skip(200).all(|s| (0.0048..0.0052).contains(s)), "uneven steps");
        assert!((time - real).abs() < 0.015, "drifted: {time} against {real}");
        // A hitch is caught up at once, and the clock never runs backwards.
        assert_eq!(follow_audio(1.0, 0.005, 2.0), 2.0);
        assert!(follow_audio(2.0, 0.005, 1.0) >= 2.0);
    }
}
