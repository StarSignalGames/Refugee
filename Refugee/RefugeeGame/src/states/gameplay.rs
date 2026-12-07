//! The gameplay state: loads a level, then plays it.
//!
//! `StateGameplay::new("level1_verdant")` loads `assets/levels/level1_verdant` (a Blender scene export carrying its
//! gameplay, see `gameplay::level`). The first frame shows a loading screen, the next loads, and play follows. Esc or
//! Start pauses; quitting from the pause menu pops the state.
//!
//! For testing: `REFUGEE_LEVEL=level1_verdant` starts the game in a level. `REFUGEE_LEVEL_SHOTS="6,36:0:crawl,66:2.6"`
//! puts the player at each `x[:y[:crawl|wake]]`, saves a picture of each into `REFUGEE_LEVEL_OUT` and quits.

use std::path::{Path, PathBuf};

use nano_engine::glam::Vec2;
use nano_engine::post::{PostStack, ToneCurve};
use nano_engine::scene::CameraComponent;
use nano_engine::scene::rfscene;
use nano_engine::{
    AppState, Clouds, GlobalIllumination, Input, PreFrame, Renderer3d, RtCamera, Screenshot, ShadowView, SmartDraw,
    Ssr, StateContext, Taa, Volumetrics,
};

use super::logo::PostBefore;
use crate::ASSETS;
use crate::gameplay::controls::{ControlReader, Controls, Held};
use crate::gameplay::hud::{Hud, PAUSE_ITEMS, prompt_text};
use crate::gameplay::level::Level;
use crate::gameplay::player::{Player, State};
use crate::gameplay::view::{FAR, LevelView, NEAR};
use crate::gameplay::world::World;

/// How often the sky moves on (seconds): each change remakes its lighting.
const SKY_STEP: f32 = 0.25;
/// Frames drawn at a place before its screenshot, for the temporal effects and the camera to settle.
const SETTLE_FRAMES: u32 = 90;

struct Loaded {
    world: World,
    view: LevelView,
}

enum Phase {
    /// Waiting for the loading screen to have been drawn.
    Loading { frames: u32 },
    Playing(Box<Loaded>),
    Paused(Box<Loaded>, usize),
    /// Giving the post effects back before the state pops.
    Leaving,
}

struct Shot {
    position: Vec2,
    pose: String,
}

/// A film of play for checking the animation: the player starts at a place, a script of held keys drives him with a fixed
/// time step, and a picture is taken at regular moments. `REFUGEE_LEVEL_FILM="x:y[:wake]"`,
/// `REFUGEE_LEVEL_SCRIPT="0:R,1.2:RS,2.0:RSU,2.1:RS"` (from that second: L R U D, S = run; `-` for nothing),
/// `REFUGEE_LEVEL_EVERY` (seconds between pictures, 0.15), `REFUGEE_LEVEL_FRAMES` (how many, 12), `REFUGEE_LEVEL_AT` (the first one's time, 0).
struct Film {
    start: Vec2,
    wake: bool,
    script: Vec<(f32, Held)>,
    every: f32,
    count: usize,
    at: f32,
    clock: f32,
    before: f32,
    taken: usize,
    started: bool,
}

impl Film {
    fn from_env() -> Option<Self> {
        let spec = std::env::var("REFUGEE_LEVEL_FILM").ok()?;
        let mut parts = spec.split(':');
        let x = parts.next()?.parse().ok()?;
        let y = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
        let wake = parts.next() == Some("wake");
        let number = |key: &str, default: f32| std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
        let script = std::env::var("REFUGEE_LEVEL_SCRIPT")
            .unwrap_or_default()
            .split(',')
            .filter_map(|item| {
                let (t, keys) = item.trim().split_once(':')?;
                let mut held = Held::default();
                for k in keys.chars() {
                    match k {
                        'L' => held.x = -1,
                        'R' => held.x = 1,
                        'U' => held.up = true,
                        'D' => held.down = true,
                        'S' => held.run = true,
                        _ => {}
                    }
                }
                Some((t.parse().ok()?, held))
            })
            .collect();
        Some(Self {
            start: Vec2::new(x, y),
            wake,
            script,
            every: number("REFUGEE_LEVEL_EVERY", 0.15),
            count: number("REFUGEE_LEVEL_FRAMES", 12.0) as usize,
            at: number("REFUGEE_LEVEL_AT", 0.0),
            clock: 0.0,
            before: 0.0,
            taken: 0,
            started: false,
        })
    }

    fn time(&self) -> f32 {
        self.clock
    }

    /// What is held at second `t` of the script.
    fn held(&self, t: f32) -> Held {
        self.script.iter().rev().find(|(from, _)| *from <= t).map_or(Held::default(), |&(_, h)| h)
    }
}

struct Capture {
    shots: Vec<Shot>,
    next: usize,
    frames: u32,
    folder: PathBuf,
    waiting: bool,
    film: Option<Film>,
}

impl Capture {
    fn from_env() -> Option<Self> {
        let film = Film::from_env();
        let list = std::env::var("REFUGEE_LEVEL_SHOTS").unwrap_or_default();
        let shots: Vec<Shot> = list
            .split(',')
            .filter_map(|item| {
                let mut parts = item.trim().split(':');
                let x = parts.next()?.parse().ok()?;
                let y = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                Some(Shot { position: Vec2::new(x, y), pose: parts.next().unwrap_or("").to_string() })
            })
            .collect();
        let folder = std::env::var("REFUGEE_LEVEL_OUT").unwrap_or_else(|_| ".".into()).into();
        (!shots.is_empty() || film.is_some()).then_some(Self { shots, next: 0, frames: 0, folder, waiting: false, film })
    }
}

pub struct StateGameplay {
    name: String,
    phase: Phase,
    renderer: Option<Renderer3d>,
    reader: ControlReader,
    hud: Hud,
    post_before: Option<PostBefore>,
    post_applied: bool,
    post_restored: bool,
    popped: bool,
    exposure: f32,
    jitter: [f32; 2],
    size: (f32, f32),
    sky_wait: f32,
    wind_time: f32,
    clock: f32,
    capture: Option<Capture>,
}

impl StateGameplay {
    pub fn new(level: impl Into<String>) -> Self {
        Self {
            name: level.into(),
            phase: Phase::Loading { frames: 0 },
            renderer: None,
            reader: ControlReader::default(),
            hud: Hud::default(),
            post_before: None,
            post_applied: false,
            post_restored: false,
            popped: false,
            exposure: 1.0,
            jitter: [0.0, 0.0],
            size: (1640.0, 960.0),
            sky_wait: SKY_STEP,
            wind_time: 0.0,
            clock: 0.0,
            capture: Capture::from_env(),
        }
    }

    fn load(&self) -> Result<Loaded, String> {
        let started = std::time::Instant::now();
        let folder = Path::new(ASSETS).join("levels").join(&self.name);
        let (file, level) = Level::load(&folder)?;
        let view = LevelView::load(&folder, Path::new(ASSETS), &file)?;
        println!("[gameplay] loaded {} ({}) in {:.2} s", self.name, level.zone, started.elapsed().as_secs_f32());
        let mut world = World::new(level);
        if self.capture.is_some() {
            world.wake = 0.0;
        }
        Ok(Loaded { world, view })
    }

    fn loaded(&self) -> Option<&Loaded> {
        match &self.phase {
            Phase::Playing(l) | Phase::Paused(l, _) => Some(l),
            _ => None,
        }
    }

    /// The camera's shadow view and its view for the effects.
    fn camera(&self) -> Option<(ShadowView, RtCamera, CameraComponent, nano_engine::glam::Mat4)> {
        let loaded = self.loaded()?;
        let (world, lens) = loaded.view.camera()?;
        let aspect = self.size.0 / self.size.1;
        let position = world.w_axis.truncate();
        let forward = world.transform_vector3(-nano_engine::glam::Vec3::Z).normalize_or_zero();
        let distance = loaded.world.level.shadow_distance;
        let shadow = ShadowView { position, forward, fov_y: lens.fov_y, aspect, distance };
        let rt = RtCamera {
            view_proj: lens.projection_matrix(aspect) * CameraComponent::view_matrix(&world),
            position,
            forward,
            near: NEAR,
            far: FAR,
        };
        Some((shadow, rt, lens, world))
    }

    /// Runs the screenshot list: puts the player at each place and asks for the picture once it has settled.
    fn capture_step(&mut self, ctx: &mut StateContext) {
        let (Some(capture), Phase::Playing(loaded)) = (&mut self.capture, &mut self.phase) else { return };
        if self.renderer.is_none() {
            return;
        }
        if let Some(film) = &mut capture.film {
            if !film.started {
                if capture.frames == 0 {
                    let world = &mut loaded.world;
                    world.player = Player::new(film.start, 1.0);
                    world.camera = crate::gameplay::camera::CameraRig::new(&world.player);
                    world.wake = 0.0;
                }
                capture.frames += 1;
                if capture.frames > SETTLE_FRAMES {
                    film.started = true; // the script's clock starts
                    film.clock = 0.0;
                    film.before = -1.0;
                    if film.wake {
                        loaded.world.wake = crate::gameplay::world::WAKE_TIME;
                    }
                }
            } else if !capture.waiting {
                let due = film.at + film.taken as f32 * film.every;
                if film.time() >= due {
                    capture.waiting = true;
                    ctx.request_screenshot();
                }
            }
            return;
        }
        let Some(shot) = capture.shots.get(capture.next) else {
            ctx.quit();
            return;
        };
        if capture.frames == 0 {
            let world = &mut loaded.world;
            world.player = Player::new(shot.position, 1.0);
            world.camera = crate::gameplay::camera::CameraRig::new(&world.player);
            world.wake = 0.0;
            match shot.pose.as_str() {
                "crawl" => world.player.state = State::Crawl,
                "wake" => world.wake = crate::gameplay::world::WAKE_TIME,
                _ => {}
            }
        }
        if shot.pose == "wake" {
            loaded.world.wake = crate::gameplay::world::WAKE_TIME;
        }
        capture.frames += 1;
        if capture.frames == SETTLE_FRAMES && !capture.waiting {
            capture.waiting = true;
            ctx.request_screenshot();
        }
    }
}

impl AppState for StateGameplay {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        ctx.stop_music(); // the menu's theme; the menu starts it again
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        let dt = input.delta_time();
        if self.post_restored {
            if !self.popped {
                self.popped = true;
                self.renderer = None;
                ctx.pop();
            }
            return;
        }
        let controls = self.reader.read(input);
        // A film runs on its own clock (a 60th of a second a frame, standing still while a picture is saved), and the world and
        // the animation both take it, so they stay in step however slow the frames are.
        let film_step = self.capture.as_ref().and_then(|c| {
            let film = c.film.as_ref()?;
            film.started.then_some(if c.waiting { 0.0 } else { 1.0 / 60.0 })
        });

        match std::mem::replace(&mut self.phase, Phase::Leaving) {
            Phase::Loading { frames } if frames < 2 => self.phase = Phase::Loading { frames: frames + 1 },
            Phase::Loading { .. } => match self.load() {
                Ok(loaded) => self.phase = Phase::Playing(Box::new(loaded)),
                Err(e) => eprintln!("[gameplay] cannot load {}: {e}", self.name), // stays Leaving
            },
            Phase::Playing(mut loaded) => {
                // The world holds still until it can be seen.
                let ready = self.renderer.is_some();
                if controls.pause_pressed && ready {
                    self.phase = Phase::Paused(loaded, 0);
                } else {
                    if ready {
                        let capturing = self.capture.is_some();
                        let (controls, dt) = match self.capture.as_mut().and_then(|c| c.film.as_mut()) {
                            Some(film) if film.started => {
                                let step = film_step.unwrap_or(0.0);
                                let (before, now) = (film.held(film.before), film.held(film.clock));
                                film.before = film.clock;
                                film.clock += step;
                                (Controls::from_held(before, now), step)
                            }
                            _ if capturing => (Controls::default(), dt),
                            _ => (controls, dt),
                        };
                        for event in loaded.world.update(&controls, dt) {
                            if !matches!(event, crate::gameplay::world::WorldEvent::Player(_)) {
                                println!("[gameplay] {event:?}");
                            }
                        }
                    }
                    self.phase = Phase::Playing(loaded);
                }
            }
            Phase::Paused(loaded, mut selected) => {
                if controls.up_pressed {
                    selected = selected.saturating_sub(1);
                }
                if controls.down_pressed {
                    selected = (selected + 1).min(PAUSE_ITEMS.len() - 1);
                }
                self.phase = if controls.pause_pressed || (controls.confirm_pressed && selected == 0) {
                    Phase::Playing(loaded)
                } else if controls.confirm_pressed {
                    Phase::Leaving
                } else {
                    Phase::Paused(loaded, selected)
                };
            }
            Phase::Leaving => {}
        }
        self.capture_step(ctx);

        let prompt = match &self.phase {
            Phase::Playing(l) if self.capture.is_none() => l.world.prompt.map(|p| prompt_text(p, self.reader.device)),
            _ => None,
        };
        self.hud.update(ctx.graphics(), prompt, self.size.1, dt);

        // The picture: everything but a paused level moves.
        if let Phase::Playing(loaded) = &mut self.phase {
            self.clock += dt;
            let observer = loaded.view.camera().map(|(world, _)| world.w_axis.truncate());
            if let Some(sky) = &mut loaded.view.sky {
                self.sky_wait += dt;
                if self.sky_wait >= SKY_STEP {
                    if let Some(observer) = observer {
                        sky.set_observer(observer);
                    }
                    sky.update(self.sky_wait);
                    self.sky_wait = 0.0;
                }
                sky.apply(&mut loaded.view.graph, None);
            }
            loaded.view.update(&loaded.world, film_step.unwrap_or(dt));
        }
    }

    fn on_post(&mut self, post: &mut PostStack) {
        let before = self.post_before.get_or_insert_with(|| PostBefore::of(post));
        if matches!(self.phase, Phase::Leaving) {
            before.restore(post);
            self.post_restored = true;
            return;
        }
        let camera = self.camera();
        let (Phase::Playing(loaded) | Phase::Paused(loaded, _)) = &self.phase else { return };
        let Some(renderer) = &self.renderer else {
            post.set_exposure(0.0);
            return;
        };
        let settings = &loaded.view.instance.settings;
        if !self.post_applied {
            self.post_applied = true;
            if let Some((transform, stops)) = &settings.tonemap {
                post.set_tone_curve(if transform == "Standard" { ToneCurve::Reinhard } else { ToneCurve::AgX });
                self.exposure = 2.0f32.powf(*stops);
            }
            for problem in rfscene::apply_post_settings(post, settings) {
                eprintln!("[gameplay] {problem}");
            }
        }
        let sky = loaded.view.sky.as_ref();
        post.set_exposure(self.exposure * sky.map_or(1.0, |s| s.exposure()));
        let Some((_, rt, lens, world)) = camera else { return };
        if let Some(ssr) = post.get_mut::<Ssr>() {
            ssr.set_camera(world, lens.fov_y, NEAR, FAR);
        }
        if let Some(gi) = post.get_mut::<GlobalIllumination>() {
            gi.set_camera(world, lens.fov_y, NEAR, FAR);
        }
        if let Some(taa) = post.get_mut::<Taa>() {
            self.jitter = taa.next_jitter();
        }
        if let (Some(sky), Some(clouds)) = (sky, post.get_mut::<Clouds>()) {
            clouds.prepare(renderer, rt, sky);
        }
        let sun = renderer.sun_volume(&loaded.view.graph);
        if let Some(volume) = post.get_mut::<Volumetrics>() {
            let fog = loaded.world.level.fog;
            volume.prepare(rt, sun);
            volume.set_local_lights(renderer.volume_lights(&loaded.view.graph));
            volume.set_fog_density(fog);
            volume.set_sun_scatter_intensity(0.9);
            volume.set_sky_haze(fog * 0.04);
            if let Some(sky) = sky {
                volume.set_sun_disc(false);
                volume.set_ambient(sky.ambient_radiance() * 0.7);
            }
        }
    }

    fn on_pre_render(&mut self, _ctx: &mut StateContext, frame: &PreFrame) {
        let (width, height) = frame.size();
        self.size = (width.max(1) as f32, height.max(1) as f32);
        let camera = self.camera();
        let (Phase::Playing(loaded) | Phase::Paused(loaded, _)) = &self.phase else { return };
        if self.renderer.is_none() {
            match Renderer3d::new(frame) {
                Ok(mut renderer) => {
                    renderer.set_deferred(true);
                    loaded.view.set_wind(&mut renderer);
                    self.renderer = Some(renderer);
                }
                Err(error) => {
                    eprintln!("[gameplay] the renderer could not be created: {error}");
                    self.phase = Phase::Leaving;
                    return;
                }
            }
        }
        let (Some(renderer), Some((view, ..))) = (&mut self.renderer, camera) else { return };
        let graph = &loaded.view.graph;
        renderer.set_wind_time(self.clock, self.wind_time);
        self.wind_time = self.clock;
        renderer.set_jitter(self.jitter[0], self.jitter[1]);
        if let Some(sky) = &loaded.view.sky
            && let Err(error) = renderer.update_sky(frame, sky)
        {
            eprintln!("[gameplay] the sky could not be made: {error}");
        }
        if let Err(error) = renderer.skin_meshes(frame, graph) {
            eprintln!("[gameplay] the player could not be posed: {error}");
        }
        match renderer.begin_shadows(frame) {
            Ok(mut shadows) => {
                graph.render_shadows(&mut shadows);
                shadows.finish();
            }
            Err(error) => eprintln!("[gameplay] point light shadows: {error}"),
        }
        if let Err(error) = renderer.update_directional_shadows(frame, graph, &view, false) {
            eprintln!("[gameplay] the sun's shadows: {error}");
        }
        let aspect = self.size.0 / self.size.1;
        if let Err(error) = renderer.render_gbuffer(frame, graph, aspect) {
            eprintln!("[gameplay] the G-buffer: {error}");
        }
        if let Err(error) = renderer.draw_motion(frame, graph) {
            eprintln!("[gameplay] the motion pass: {error}");
        }
    }

    fn on_render(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        let aspect = sd.width() / sd.height();
        let (Phase::Playing(loaded) | Phase::Paused(loaded, _)) = &self.phase else { return };
        let Some(renderer) = &mut self.renderer else { return };
        let mut frame = renderer.begin(sd);
        frame.set_ambient(loaded.view.ambient);
        if let Some(sky) = &loaded.view.sky
            && let Err(error) = frame.use_sky(sky)
        {
            eprintln!("[gameplay] {error}");
        }
        if !loaded.view.graph.render(&mut frame, aspect) {
            eprintln!("[gameplay] the scene has no camera");
        }
        if loaded.view.sky.is_some()
            && let Err(error) = frame.draw_sky()
        {
            eprintln!("[gameplay] the sky could not be drawn: {error}");
        }
        drop(frame);
        sd.begin();
    }

    fn on_overlay(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        match &self.phase {
            Phase::Loading { .. } => self.hud.draw_loading(sd, "Loading"),
            Phase::Playing(l) if self.renderer.is_some() => {
                // Coming out of black as the wake-up begins.
                let waking = if self.capture.is_some() { 0.0 } else { (l.world.wake - 2.8).clamp(0.0, 1.0) };
                self.hud.draw(sd, l.world.flash(), l.world.fade().max(waking));
            }
            Phase::Playing(_) => self.hud.draw_loading(sd, "Loading"),
            Phase::Paused(l, selected) => {
                self.hud.draw_pause(sd, &l.world.level.zone, l.world.shards_collected(), *selected);
            }
            Phase::Leaving => {}
        }
    }

    fn on_screenshot(&mut self, ctx: &mut StateContext, shot: &Screenshot) {
        let Some(capture) = &mut self.capture else { return };
        if let Some(film) = &mut capture.film {
            let path = capture.folder.join(format!("film_{:02}.png", film.taken));
            match shot.save_png(&path) {
                Ok(()) => {
                    let state = match &self.phase {
                        Phase::Playing(l) => format!("{:?} at {:.2},{:.2}", l.world.player.state, l.world.player.position.x, l.world.player.position.y),
                        _ => String::new(),
                    };
                    println!("[gameplay] saved {} at {:.2} s: {state}", path.display(), film.time());
                }
                Err(e) => eprintln!("[gameplay] {}: {e}", path.display()),
            }
            film.taken += 1;
            capture.waiting = false;
            if film.taken >= film.count {
                ctx.quit();
            }
            return;
        }
        let Some(place) = capture.shots.get(capture.next) else { return };
        let path = capture.folder.join(format!("level_{:02}_{:.0}.png", capture.next, place.position.x));
        match shot.save_png(&path) {
            Ok(()) => println!("[gameplay] saved {}", path.display()),
            Err(e) => eprintln!("[gameplay] {}: {e}", path.display()),
        }
        capture.next += 1;
        capture.frames = 0;
        capture.waiting = false;
        if capture.next >= capture.shots.len() {
            ctx.quit();
        }
    }
}
