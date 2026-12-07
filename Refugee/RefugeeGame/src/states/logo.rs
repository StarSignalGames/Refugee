//! The logos: plays the CompanyLogo scene, then the NanoEngine scene, then goes to the main
//! menu. Both are Blender exports in `assets/scenes/`. A logo's music plays once, from its
//! first frame. A left click skips the one playing, music and all.

use std::path::Path;

use nano_engine::glam::Vec3;
use nano_engine::post::{PostStack, ToneCurve};
use nano_engine::scene::rfscene::{self, GeoView, SceneInstance};
use nano_engine::scene::{CameraComponent, SceneGraph};
use nano_engine::{
    AppState, GlobalIllumination, Input, MotionBlur, MouseButton, Music, PlaybackState,
    PreFrame, Renderer3d, RtCamera, ShadowView, SmartDraw, Ssr, StateContext, Taa, Volumetrics,
    KeyCode,
};

use super::StateMainMenu;
use crate::playback::{Keys, Move, Transport, Zoom};
use crate::ASSETS;

/// The logo scenes, in the order they play, each with its music if it has any. The paths are
/// relative to the assets folder.
const SCENES: [(&str, Option<&str>); 2] = [
    ("scenes/CompanyLogo", Some("Music/Logos/companylogo.mp3")),
    ("scenes/NanoEngine", Some("Music/Logos/nanoengine.mp3")),
];
/// The effects that need the motion pass (their velocity, surfaces and depth).
const MOTION_EFFECTS: [&str; 3] =
    ["Temporal anti-aliasing", "Screen-space reflections", "Motion blur"];
/// The length of the last animation frame. Playback stops before it: the animation blends
/// it back into the first frame (for looping), which would flash after a fade out.
const LAST_FRAME: f32 = 1.0 / 24.0;
/// The most a silent animation advances in one frame, so a hitch does not skip part of a logo.
const MAX_STEP: f32 = 0.1;

/// One loaded logo scene and where its playback is.
struct LogoScene {
    graph: SceneGraph,
    instance: SceneInstance,
    /// Each scene has its own renderer, so its GPU resources go when it is dropped.
    renderer: Option<Renderer3d>,
    /// Whether the motion pass runs (an effect that reads it is on).
    motion: bool,
    /// Whether the post-process settings were applied (once, at the first frame).
    applied: bool,
    /// The exposure the scene asks for (a multiplier).
    exposure: f32,
    /// The animation's clock, in seconds.
    time: f32,
    /// Ready to play; it starts with the animation and stops when the scene is dropped.
    music: Option<Music>,
}

impl LogoScene {
    fn load(folder: &Path) -> Result<Self, rfscene::SceneFileError> {
        let file = rfscene::load_folder(folder)?;
        let mut graph = SceneGraph::new();
        let instance = rfscene::instantiate(&mut graph, folder, &file)?;
        let motion = instance
            .settings
            .post
            .iter()
            .any(|e| e.enabled && MOTION_EFFECTS.contains(&e.effect.as_str()))
            || MOTION_EFFECTS.iter().any(|e| instance.animates_switch(e));
        instance.apply(&mut graph, 0.0);
        graph.update(0.0);
        Ok(Self {
            graph,
            instance,
            renderer: None,
            motion,
            applied: false,
            exposure: 1.0,
            time: 0.0,
            music: None,
        })
    }

    fn finished(&self) -> bool {
        self.time >= self.instance.duration() - LAST_FRAME
    }

    /// The camera's shadow view and its view for the effects.
    fn camera(&self, aspect: f32) -> Option<(ShadowView, RtCamera, CameraComponent)> {
        let node = self.graph.get(self.instance.camera)?;
        let lens = *node.camera()?;
        let world = node.world();
        let position = world.w_axis.truncate();
        let forward = world.transform_vector3(-Vec3::Z).normalize_or_zero();
        let view = ShadowView { position, forward, fov_y: lens.fov_y, aspect, distance: 80.0 };
        let rt = RtCamera {
            view_proj: lens.projection_matrix(aspect) * CameraComponent::view_matrix(&world),
            position,
            forward,
            near: lens.near,
            far: lens.far,
        };
        Some((view, rt, lens))
    }

    /// How far to advance this frame, `delta` seconds after the last. While the music plays
    /// the animation follows its position, so the two stay together through a hitch.
    fn step(&self, delta: f32) -> f32 {
        match &self.music {
            Some(music) if music.state() == PlaybackState::Playing => {
                (music.position() as f32 - self.time).max(0.0)
            }
            _ => delta.min(MAX_STEP),
        }
    }

    /// Advances the animation by `dt` seconds. `height_px` is the picture's height.
    fn advance(&mut self, dt: f32, height_px: f32, mut zoom: Option<(&mut Zoom, f32)>) {
        self.time += dt;
        if self.finished() {
            return; // keep the last frame: the animation would loop back to the start
        }
        if let Some((zoom, _)) = &mut zoom {
            zoom.restore(&mut self.graph, self.instance.camera);
        }
        let view = self.camera(1.0).map(|(v, ..)| GeoView {
            eye: v.position,
            fov_y: v.fov_y,
            height_px,
        });
        self.instance.apply(&mut self.graph, self.time);
        // The geometry nodes' meshes for this frame; the ones they replace go back to the
        // renderer.
        for problem in self.instance.update_geometry(&mut self.graph, self.time, view) {
            eprintln!("[logo] {problem}");
        }
        let retired = self.instance.take_retired();
        if let Some(renderer) = &mut self.renderer {
            for mesh in &retired {
                renderer.release_mesh(mesh);
            }
        }
        if let Some((zoom, aspect)) = zoom {
            zoom.apply(&mut self.graph, self.instance.camera, aspect);
        }
        self.graph.update(dt.max(0.0));
    }

    /// A previewed logo's last moment: it is held there (past it the animation would loop).
    fn end(&self) -> f32 {
        self.instance.duration() - LAST_FRAME - 0.001
    }
}

/// The post stack's settings from before the logos, put back before the menu.
pub(super) struct PostBefore {
    enabled: Vec<bool>,
    tone_curve: ToneCurve,
    exposure: f32,
    grade: nano_engine::post::ColorGrade,
}

impl PostBefore {
    pub(super) fn of(post: &PostStack) -> Self {
        Self {
            // The clouds switch themselves off while the sky has none, so their flag is not the user's choice: always on.
            enabled: post.effects().iter().map(|&(name, on)| on || name.to_lowercase().contains("cloud")).collect(),
            tone_curve: post.tone_curve(),
            exposure: post.exposure(),
            grade: post.grade(),
        }
    }

    pub(super) fn restore(&self, post: &mut PostStack) {
        for (index, &on) in self.enabled.iter().enumerate() {
            post.set_enabled_of(index, on);
        }
        post.set_tone_curve(self.tone_curve);
        post.set_exposure(self.exposure);
        post.set_grade(self.grade);
    }
}

pub struct StateLogo {
    /// The scenes still to play; the first is the one playing.
    scenes: Vec<LogoScene>,
    loaded: bool,
    post_before: Option<PostBefore>,
    post_restored: bool,
    pushed_menu: bool,
    /// This frame's camera jitter (from the temporal anti-aliasing).
    jitter: [f32; 2],
    /// The picture's size in pixels, as of the last frame.
    size: (f32, f32),
    /// How long the last frame took, for the motion blur.
    frame_seconds: f32,
    /// Set when previewed (the Cine Viewer): which scene, its name, and the viewing controls.
    viewer: Option<(usize, &'static str, Transport)>,
}

impl StateLogo {
    pub fn new() -> Self {
        Self {
            scenes: Vec::new(),
            loaded: false,
            post_before: None,
            post_restored: false,
            pushed_menu: false,
            jitter: [0.0, 0.0],
            size: (1280.0, 720.0),
            frame_seconds: 1.0 / 60.0,
            viewer: None,
        }
    }

    /// One of the logos (0: the company's, 1: NanoEngine's) with viewing controls (see [`Transport`]); Escape leaves it.
    pub fn preview(index: usize, title: &'static str) -> Self {
        Self { viewer: Some((index, title, Transport::default())), ..Self::new() }
    }

    fn aspect(&self) -> f32 {
        self.size.0 / self.size.1
    }
}

impl AppState for StateLogo {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.loaded {
            return;
        }
        self.loaded = true;
        // Both are loaded up front. One that fails to load is left out.
        let only = self.viewer.as_ref().map(|v| v.0);
        if let Some((_, _, transport)) = &mut self.viewer {
            ctx.stop_music();
            transport.load_font(ctx.graphics());
        }
        for (index, (name, music)) in SCENES.into_iter().enumerate() {
            if only.is_some_and(|wanted| wanted != index) {
                continue;
            }
            let folder = Path::new(ASSETS).join(name);
            match LogoScene::load(&folder) {
                Ok(mut scene) => {
                    println!("[logo] loaded {name}");
                    if let Some(music) = music {
                        let path = Path::new(ASSETS).join(music);
                        match Music::open(ctx.audio(), &path) {
                            Ok(music) => scene.music = Some(music),
                            // The logo plays silently.
                            Err(e) => eprintln!("[logo] {}: {e}", path.display()),
                        }
                    }
                    self.scenes.push(scene);
                }
                Err(e) => eprintln!("[logo] {}: {e}", folder.display()),
            }
        }
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        let height = self.size.1;
        let aspect = self.aspect();
        self.frame_seconds = input.delta_time().max(1e-4);
        if let Some((_, _, transport)) = &mut self.viewer {
            if input.key_down(KeyCode::Escape) {
                self.scenes.clear();
            }
            match self.scenes.first_mut() {
                Some(scene) if scene.renderer.is_some() => {
                    let end = scene.end();
                    let movement =
                        transport.update(Keys::of(input), scene.time, end, input.delta_time(), scene.music.as_ref());
                    let target = match movement {
                        Move::Play => (scene.time + scene.step(input.delta_time())).min(end),
                        Move::Hold => scene.time,
                        Move::Jump(time) => time,
                    };
                    scene.advance(target - scene.time, height, Some((&mut transport.zoom, aspect)));
                }
                Some(_) => {} // not drawable yet
                None if self.post_restored && !self.pushed_menu => {
                    self.pushed_menu = true; // (here: gone, back to the list)
                    ctx.pop();
                }
                None => {}
            }
            return;
        }
        if let Some(scene) = self.scenes.first_mut() {
            // The clock starts once the scene can be drawn.
            if scene.renderer.is_some() {
                scene.advance(scene.step(input.delta_time()), height, None);
            }
            let skipped = input.mouse_pressed(MouseButton::Left);
            if skipped || scene.finished() {
                println!("[logo] {}", if skipped { "skipped" } else { "finished" });
                self.scenes.remove(0); // frees its renderer and meshes
            }
        } else if self.post_restored && !self.pushed_menu {
            // Pushed only now: the menu must not be drawn through the logos' post effects.
            self.pushed_menu = true;
            ctx.push(StateMainMenu::new());
        }
    }

    fn on_post(&mut self, post: &mut PostStack) {
        let before = self.post_before.get_or_insert_with(|| PostBefore::of(post));
        let aspect = self.size.0 / self.size.1;
        let Some(scene) = self.scenes.first_mut() else {
            before.restore(post);
            self.post_restored = true;
            return;
        };

        // The scene's settings, once: each effect on or off, with its settings (set in Blender).
        if !scene.applied {
            scene.applied = true;
            before.restore(post); // nothing carries over from the scene before
            if let Some((transform, stops)) = &scene.instance.settings.tonemap {
                post.set_tone_curve(if transform == "Standard" {
                    ToneCurve::Reinhard
                } else {
                    ToneCurve::AgX
                });
                scene.exposure = 2.0f32.powf(*stops);
            }
            for problem in rfscene::apply_post_settings(post, &scene.instance.settings) {
                eprintln!("[logo] {problem}");
            }
            if let Some(taa) = post.get_mut::<Taa>() {
                taa.reset(); // a cut: no history from the scene before
            }
        }
        // The animated values at this time, over the fixed exposure (a keyed fade replaces it).
        post.set_exposure(scene.exposure);
        let time = scene.time.min(scene.instance.duration());
        for problem in scene.instance.apply_post(post, time) {
            eprintln!("[logo] {problem}");
        }

        let Some((_, rt, lens)) = scene.camera(aspect) else { return };
        let Some(world) = scene.graph.get(scene.instance.camera).map(|n| n.world()) else {
            return;
        };
        if let Some(ssr) = post.get_mut::<Ssr>() {
            ssr.set_camera(world, lens.fov_y, lens.near, lens.far);
        }
        if let Some(gi) = post.get_mut::<GlobalIllumination>() {
            gi.set_camera(world, lens.fov_y, lens.near, lens.far);
        }
        if let Some(blur) = post.get_mut::<MotionBlur>() {
            blur.frame_seconds = self.frame_seconds;
            blur.near = lens.near;
            blur.far = lens.far;
        }
        if let Some(taa) = post.get_mut::<Taa>() {
            if self.viewer.as_ref().is_some_and(|(_, _, t)| t.zoom.switched()) {
                taa.reset();
            }
            self.jitter = taa.next_jitter();
        }
        let sun = scene.renderer.as_ref().and_then(|r| r.sun_volume(&scene.graph));
        let locals = scene.renderer.as_ref().map(|r| r.volume_lights(&scene.graph));
        if let Some(volume) = post.get_mut::<Volumetrics>() {
            volume.prepare(rt, sun);
            if let Some(locals) = locals {
                volume.set_local_lights(locals);
            }
        }
    }

    fn on_pre_render(&mut self, _ctx: &mut StateContext, frame: &PreFrame) {
        let (width, height) = frame.size();
        self.size = (width.max(1) as f32, height.max(1) as f32);
        let aspect = self.aspect();
        let Some(scene) = self.scenes.first_mut() else { return };
        if scene.renderer.is_none() {
            match Renderer3d::new(frame) {
                Ok(renderer) => {
                    scene.renderer = Some(renderer);
                    // The animation's clock starts now, and the music with it.
                    if let Some(music) = &scene.music {
                        music.play();
                    }
                }
                Err(error) => {
                    eprintln!("[logo] the renderer could not be created: {error}");
                    self.scenes.clear(); // on to the menu
                    return;
                }
            }
        }
        let Some((view, ..)) = scene.camera(aspect) else { return };
        let Some(renderer) = &mut scene.renderer else { return };
        renderer.set_jitter(self.jitter[0], self.jitter[1]);
        if scene.motion {
            if let Err(error) = renderer.draw_motion(frame, &scene.graph) {
                eprintln!("[logo] the motion pass could not be drawn: {error}");
            }
        }
        if let Err(error) = renderer.update_directional_shadows(frame, &scene.graph, &view, true) {
            eprintln!("[logo] the sun's shadows could not be drawn: {error}");
        }
    }

    fn on_overlay(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        if let (Some((_, title, transport)), Some(scene)) = (&self.viewer, self.scenes.first()) {
            transport.draw(sd, title, scene.time, scene.end());
        }
    }

    fn on_render(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        let aspect = sd.width() / sd.height();
        let Some(scene) = self.scenes.first_mut() else { return };
        let Some(renderer) = &mut scene.renderer else { return };
        let mut frame = renderer.begin(sd);
        // The logos have no environment map: no ambient light, so dark surfaces stay dark.
        frame.set_ambient(0.0);
        if !scene.graph.render(&mut frame, aspect) {
            eprintln!("[logo] the scene has no camera");
        }
    }
}
