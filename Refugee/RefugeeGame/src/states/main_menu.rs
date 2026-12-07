//! The main menu: the MainMenu image as the background, and a window, pitched 20 degrees,
//! holding the New Game / Load Game / Config / Exit buttons.

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use nano_engine::glam::{EulerRot, Quat, Vec3, Vec4};
use nano_engine::scene::fx::{atmospheres_from_json, Atmosphere, FxBatch, FxCamera, FxLight};
use nano_engine::scene::water::{falls_from_json, Waterfall};
use nano_engine::post::{PostStack, ToneCurve};
use nano_engine::scene::rfscene::{self, GeoView, SceneInstance};
use nano_engine::scene::{CameraComponent, NodeId, SceneGraph, Transform};
use nano_engine::{
    AppState, Clouds, ControlId, GameUI, GlobalIllumination, IButton, IControl, IImage, ImageFit, IWindow, Input,
    MotionBlur, MouseButton, PreFrame, Renderer3d, RtCamera, Screenshot, ShadowView, SmartDraw, Sky, Ssr, StateContext, TDRotation,
    Taa, Tex2D, Volumetrics,
};

use super::intro_cine::wind_strength;
use super::logo::PostBefore;
use super::{StateGameplay, StateIntroCine};
use crate::ASSETS;

/// The background: a looping 3D scene (`BlenderXPort/scenes/make_mainmenu_scene.py`), the view from the ridge over the lake to
/// the city, with flying cars crossing it. If it will not load the MainMenu picture is shown instead.
const SCENE: &str = "scenes/MainMenu";

/// The scene folder (REFUGEE_MENU_SCENE=scenes/CloudTest shows a test scene in its place).
fn scene_folder() -> String {
    std::env::var("REFUGEE_MENU_SCENE").unwrap_or_else(|_| SCENE.to_string())
}
/// How far the sun's shadows reach (metres), and the haze's density in the volumetric light.
const SHADOW_DISTANCE: f32 = 250.0;
const FOG: f32 = 0.00006;
/// How often the sky moves on (seconds): each change remakes the sky's lighting.
const SKY_STEP: f32 = 0.25;
/// The most the animation advances in one frame, so a hitch does not jump it.
const MAX_STEP: f32 = 0.1;
/// Frames drawn before a screenshot (`REFUGEE_MENU_SHOTS`), for the temporal effects to settle.
const SETTLE_FRAMES: u32 = 40;

/// The loaded background scene and its playback.
struct MenuScene {
    graph: SceneGraph,
    instance: SceneInstance,
    sky: Option<Sky>,
    ambient: f32,
    renderer: Option<Renderer3d>,
    /// Where the looping animation is (seconds), and a clock that never wraps (for the wind).
    time: f32,
    clock: f32,
    wind_time: f32,
    sky_wait: f32,
    sky_started: bool,
    applied: bool,
    exposure: f32,
    jitter: [f32; 2],
    /// The waterfalls (from the scene's fx.json): simulated by the engine, drawn after the sky.
    falls: Vec<Waterfall>,
    /// The world in the sky and the air round it (from fx.json).
    worlds: Vec<Atmosphere>,
    fx: FxBatch,
    /// The 3D menu buttons designed in Blender (empty if the scene has none).
    buttons: Vec<Button3d>,
}

/// One button of the 3D menu: its hit-test node, its moving parts, and how hovered it is.
struct Button3d {
    action: MenuAction,
    button: NodeId,
    base: Transform,
    parts: Vec<Part3d>,
    half: (f32, f32),
    /// A springy 0..1 (it overshoots), its speed, and whether the mouse is over it.
    spring: f32,
    velocity: f32,
    press: f32,
    /// The idle loop's clock: it runs faster while hovered.
    clock: f32,
}

/// A part of a button with how it moves when hovered (authored in Blender as `rf_*` props).
struct Part3d {
    node: NodeId,
    base: Transform,
    shift: Vec3,
    turn: Vec3,
    grow: f32,
    scale_from_to: Option<(f32, f32)>,
    spin: Vec3,
    angle: Vec3,
    /// The idle loop: how far it swings, how fast (Hz), where in the cycle, whether it travels, and its scale pulse.
    swing: Vec3,
    rate: f32,
    phase: f32,
    travel: bool,
    pulse: f32,
}

fn menu_buttons(graph: &SceneGraph, instance: &SceneInstance) -> Vec<Button3d> {
    let mut out = Vec::new();
    for i in 0..4 {
        let name = format!("Menu_Button_{i}");
        let Some(button) = instance.node_named(&name) else { continue };
        let action = match instance.prop_of(&name, "menu").and_then(|v| v.as_str()) {
            Some("new") => MenuAction::NewGame,
            Some("load") => MenuAction::LoadGame,
            Some("config") => MenuAction::Config,
            Some("exit") => MenuAction::Exit,
            _ => continue,
        };
        let num = |key: &str, default: f32| instance.prop_of(&name, key).and_then(|v| v.as_f64()).map_or(default, |v| v as f32);
        let mut parts = Vec::new();
        for (part_name, node) in instance.nodes_with_prefix(&format!("Menu_{i}_")) {
            let p = |key: &str| instance.prop_of(&part_name, key).and_then(|v| v.as_f64()).map(|v| v as f32);
            let v3 = |x: &str, y: &str, z: &str| Vec3::new(p(x).unwrap_or(0.0), p(y).unwrap_or(0.0), p(z).unwrap_or(0.0));
            parts.push(Part3d {
                node,
                base: graph.get(node).map(|n| n.transform).unwrap_or_default(),
                shift: v3("mx", "my", "mz"),
                turn: v3("rx", "ry", "rz"),
                grow: p("sc").unwrap_or(1.0),
                scale_from_to: p("s0").zip(p("s1")),
                spin: v3("spx", "spy", "spz"),
                angle: Vec3::ZERO,
                swing: v3("ax", "ay", "az"),
                rate: p("af").unwrap_or(0.0),
                phase: p("ap").unwrap_or(0.0),
                travel: p("aw").unwrap_or(0.0) > 0.5,
                pulse: p("as").unwrap_or(0.0),
            });
        }
        out.push(Button3d {
            action,
            button,
            base: graph.get(button).map(|n| n.transform).unwrap_or_default(),
            parts,
            half: (num("w", 0.95) * 0.5, num("h", 0.22) * 0.5),
            spring: 0.0,
            velocity: 0.0,
            press: 0.0,
            clock: 0.0,
        });
    }
    out
}

impl MenuScene {
    fn load(folder: &Path) -> Result<Self, String> {
        let file = rfscene::load_folder(folder).map_err(|e| e.to_string())?;
        let mut graph = SceneGraph::new();
        let instance = rfscene::instantiate(&mut graph, folder, &file).map_err(|e| e.to_string())?;
        for name in &instance.skipped {
            eprintln!("[main menu] not loaded: {name}");
        }
        let (mut sky, mut ambient) = (None, 0.0);
        if let Some(scene_sky) = &instance.settings.sky {
            sky = Some(Sky::with_settings(scene_sky.settings.clone()));
            ambient = scene_sky.ambient;
        }
        instance.apply(&mut graph, 0.0);
        graph.update(0.0);
        let mut falls = Vec::new();
        let mut worlds = Vec::new();
        if let Ok(text) = std::fs::read_to_string(folder.join("fx.json")) {
            worlds = atmospheres_from_json(&text, rfscene::blender_to_engine()).unwrap_or_default();
            match falls_from_json(&text, rfscene::blender_to_engine()) {
                Ok(specs) => {
                    for spec in specs {
                        let mut fall = Waterfall::new(spec);
                        for _ in 0..600 {
                            fall.update(0.05, Vec3::ZERO); // already running when the menu opens
                        }
                        falls.push(fall);
                    }
                }
                Err(error) => eprintln!("[main menu] fx.json: {error}"),
            }
        }
        let buttons = menu_buttons(&graph, &instance);
        Ok(Self {
            falls,
            worlds,
            fx: FxBatch::new(),
            buttons,
            graph,
            instance,
            sky,
            ambient,
            renderer: None,
            time: 0.0,
            clock: 0.0,
            wind_time: 0.0,
            sky_wait: 0.0,
            sky_started: false,
            applied: false,
            exposure: 1.0,
            jitter: [0.0, 0.0],
        })
    }

    fn camera(&self, aspect: f32) -> Option<(ShadowView, RtCamera, CameraComponent)> {
        let node = self.graph.get(self.instance.camera)?;
        let lens = *node.camera()?;
        let world = node.world();
        let position = world.w_axis.truncate();
        let forward = world.transform_vector3(-Vec3::Z).normalize_or_zero();
        let view = ShadowView { position, forward, fov_y: lens.fov_y, aspect, distance: SHADOW_DISTANCE };
        let rt = RtCamera {
            view_proj: lens.projection_matrix(aspect) * CameraComponent::view_matrix(&world),
            position,
            forward,
            near: lens.near,
            far: lens.far,
        };
        Some((view, rt, lens))
    }

    /// Hover, press and click for the 3D menu. `mouse` is in 0..1 of the picture. Returns the
    /// action clicked, if any.
    fn update_menu(&mut self, dt: f32, aspect: f32, mouse: Option<(f32, f32)>, click: bool) -> Option<MenuAction> {
        if self.buttons.is_empty() {
            return None;
        }
        let view_proj = self.camera(aspect).map(|(_, rt, _)| rt.view_proj);
        let mut hit = None;
        if let (Some(vp), Some((mx, my))) = (view_proj, mouse) {
            for (i, b) in self.buttons.iter().enumerate() {
                let Some(node) = self.graph.get(b.button) else { continue };
                let world = node.world();
                let (mut lo, mut hi) = ((f32::MAX, f32::MAX), (f32::MIN, f32::MIN));
                let mut visible = true;
                for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    let p = world * Vec4::new(sx * b.half.0 / b.base.scale.x.max(1e-4), sy * b.half.1 / b.base.scale.y.max(1e-4), 0.0, 1.0);
                    let c = vp * p;
                    if c.w <= 0.01 {
                        visible = false;
                        break;
                    }
                    let (x, y) = (c.x / c.w * 0.5 + 0.5, c.y / c.w * 0.5 + 0.5);
                    lo = (lo.0.min(x), lo.1.min(y));
                    hi = (hi.0.max(x), hi.1.max(y));
                }
                if std::env::var("REFUGEE_MENU_DEBUG").is_ok() {
                    println!("[menu3d] {i} visible {visible} lo {lo:?} hi {hi:?}");
                }
                if visible && mx >= lo.0 && mx <= hi.0 && my >= lo.1 && my <= hi.1 {
                    hit = Some(i);
                }
            }
        }
        if std::env::var("REFUGEE_MENU_DEBUG").is_ok() {
            println!("[menu3d] hit {hit:?} mouse {mouse:?} hover {:?}", self.buttons.iter().map(|b| b.spring).collect::<Vec<_>>());
        }
        let mut clicked = None;
        for (i, b) in self.buttons.iter_mut().enumerate() {
            let on = hit == Some(i);
            if on && click {
                b.press = 1.0;
                clicked = Some(b.action);
            }
            b.press = (b.press - dt * 5.0).max(0.0);
            // A damped spring towards 1 (hovered) or 0: it overshoots and rocks to rest both ways.
            let target = if on { 1.0 } else { 0.0 };
            let (stiffness, damping) = (150.0, 17.0); // settles with only a slight overshoot
            let steps = 4;
            for _ in 0..steps {
                let h = dt / steps as f32;
                b.velocity += ((target - b.spring) * stiffness - b.velocity * damping) * h;
                b.spring += b.velocity * h;
            }
            let t = b.spring;
            b.clock += dt * (1.0 + 1.2 * t.clamp(0.0, 1.0));
            let clock = b.clock;
            let lift = 0.025 * t - 0.02 * b.press;
            if let Some(n) = self.graph.get_mut(b.button) {
                n.transform = b.base;
                n.transform.translation = b.base.translation + b.base.rotation * Vec3::new(0.0, 0.0, lift);
            }
            for part in &mut b.parts {
                part.angle += part.spin * t.max(0.0) * dt;
                let Some(n) = self.graph.get_mut(part.node) else { continue };
                n.transform = part.base;
                // The idle loop: a swing (or, when travelling, a slide across that fades in and out).
                let cycle = clock * part.rate + part.phase;
                let (wave, fade) = if part.travel {
                    let f = cycle.rem_euclid(1.0);
                    (f - 0.5, (f * std::f32::consts::PI).sin().max(0.0).sqrt())
                } else {
                    ((cycle * std::f32::consts::TAU).sin(), 1.0 + part.pulse * (cycle * std::f32::consts::TAU).sin())
                };
                n.transform.translation = part.base.translation + part.shift * t + part.swing * wave;
                // (Blender's XYZ Euler turns about X first; the nodes' local frame is Blender's.)
                let turn = Quat::from_euler(
                    EulerRot::ZYX,
                    (part.turn.z * t + part.angle.z).to_radians(),
                    (part.turn.y * t + part.angle.y).to_radians(),
                    (part.turn.x * t + part.angle.x).to_radians(),
                );
                n.transform.rotation = part.base.rotation * turn;
                n.transform.scale = match part.scale_from_to {
                    Some((from, to)) => Vec3::splat((from + (to - from) * t.clamp(0.0, 1.3)).max(0.0001)),
                    None => part.base.scale * (1.0 + (part.grow - 1.0) * t) * fade.max(0.0001),
                };
            }
        }
        clicked
    }

    /// Moves the animation on by `dt` seconds (it loops), or sets it to `at`.
    fn advance(&mut self, dt: f32, at: Option<f32>, height_px: f32, renderer_ready: bool) {
        self.clock += dt;
        let length = self.instance.duration().max(0.1);
        self.time = at.unwrap_or((self.time + dt) % length);
        let view = self.camera(1.0).map(|(v, ..)| GeoView { eye: v.position, fov_y: v.fov_y, height_px });
        self.instance.apply(&mut self.graph, self.time);
        // The title is geometry nodes: its mesh for this frame; the one it replaces goes back to the renderer.
        for problem in self.instance.update_geometry(&mut self.graph, self.time, view) {
            eprintln!("[main menu] {problem}");
        }
        let retired = self.instance.take_retired();
        if let (Some(renderer), true) = (&mut self.renderer, renderer_ready) {
            for mesh in &retired {
                renderer.release_mesh(mesh);
            }
        }
        if let Some(sky) = &mut self.sky {
            self.sky_wait += dt;
            if self.sky_wait >= SKY_STEP || !self.sky_started {
                if let Some(node) = self.graph.get(self.instance.camera) {
                    sky.set_observer(node.world().w_axis.truncate());
                }
                sky.update(self.sky_wait);
                self.sky_wait = 0.0;
                self.sky_started = true;
            }
            sky.apply(&mut self.graph, None);
        }
        self.graph.update(dt);
        let wind = Vec3::new(0.6 + 0.4 * (self.clock * 0.35).sin(), 0.0, 0.25 * (self.clock * 0.2).cos());
        for fall in &mut self.falls {
            fall.update(dt, wind);
        }
    }

    /// This frame's effects: the waterfalls, and the sun's flare when it is in view.
    fn effects(&mut self) -> Option<(FxLight, f32)> {
        let node = self.graph.get(self.instance.camera)?;
        let camera = FxCamera::from_world(&node.world());
        let forward = node.world().transform_vector3(-Vec3::Z).normalize_or_zero();
        let sun = self.sky.as_ref().map_or(Vec3::Y, |s| s.sun_direction());
        self.fx.clear();
        let phase = (self.time / self.instance.duration().max(0.1)).fract();
        for fall in &self.falls {
            fall.build(&camera, &mut self.fx);
        }
        // The sun of the picture the menu is made after: low in the top-left corner, shining through the leaves. It is set in the
        // view (not the sky's own sun) so the composition holds as the camera breathes.
        let world = node.world();
        let toward = (forward * 1.0 - camera.right * 0.62 + camera.up * 0.5).normalize_or_zero();
        let breath = 1.0 + 0.06 * (self.clock * 0.7).sin();
        self.fx.flare(&camera, camera.position + toward * 3000.0, 1500.0, [1.0, 0.92, 0.75, 1.0 * breath]);
        let _ = world;
        // The title's bloom: a hot streak right across the picture through its middle letter, and a glow there.
        if let Some(title) = self.instance.node_named("Title_Refugee").and_then(|id| self.graph.get(id)) {
            let at = title.world().w_axis.truncate();
            let across = (at - camera.position).length() * 2.0;
            let pulse = 1.0 + 0.06 * (self.clock * 1.1).sin();
            self.fx.streak_across(&camera, at, across * 0.9, across * 0.06, [0.62, 0.80, 0.95, 0.6 * pulse]);
            self.fx.flare(&camera, at, across * 0.13, [0.68, 0.84, 0.98, 0.35 * pulse]);
        }
        for planet in &self.worlds {
            self.fx.atmosphere(&camera, planet, phase, toward);
        }
        // Glints of the sun on the lake, twinkling.
        let mut seed = 0x2545_F491u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let lake = self.falls.first().and_then(|f| f.spec.water).map_or(-41.0, |w| w.point.y) + 0.3;
        // The city's lights standing in the water: long columns running from its shore towards the camera.
        let shore = -(214.0 + 420.0);
        for i in 0..46 {
            let (x, len, phase) = (-60.0 + 520.0 * next(), 70.0 + 120.0 * next(), next());
            let hue = if i % 3 == 0 { [0.9, 0.95, 1.0] } else { [0.45, 0.85, 1.0] };
            let (w, z0) = (3.0 + 5.0 * next(), shore + 4.0);
            let (a, b) = (Vec3::new(x - w, lake + 0.1, z0), Vec3::new(x + w, lake + 0.1, z0 + len));
            self.fx.quad(
                [a, Vec3::new(b.x + 0.0, a.y, a.z) + Vec3::new(2.0 * w, 0.0, 0.0), b, Vec3::new(a.x, a.y, b.z)],
                [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
                [hue[0], hue[1], hue[2], 1.6],
                [nano_engine::scene::fx::kind::REFLECTION, phase, 0.0],
            );
        }
        for _ in 0..70 {
            let (x, depth, phase) = (-160.0 + 380.0 * next(), 110.0 + 240.0 * next(), next());
            let at = Vec3::new(x, lake, -depth);
            let size = 0.014 * (at - camera.position).length();
            self.fx.sprite(&camera, at, size, [0.7, 0.95, 1.0, 0.9], [nano_engine::scene::fx::kind::GLINT, phase, 0.0]);
        }
        let light = FxLight { sun_dir: sun, sun_color: Vec3::new(2.2, 2.0, 1.7), zenith: Vec3::new(0.12, 0.3, 0.8), horizon: Vec3::new(0.45, 0.62, 0.9) };
        Some((light, self.clock))
    }
}

/// The screenshot run (`REFUGEE_MENU_SHOTS="0,10,20"`: those moments of the loop, in seconds, each saved as a PNG in
/// `REFUGEE_MENU_OUT` (the current folder by default), then the game quits).
struct Capture {
    times: Vec<f32>,
    next: usize,
    frames: u32,
    folder: PathBuf,
    waiting: bool,
}

impl Capture {
    fn from_env() -> Option<Self> {
        let list = std::env::var("REFUGEE_MENU_SHOTS").ok()?;
        let times: Vec<f32> = list.split(',').filter_map(|t| t.trim().parse().ok()).collect();
        let folder = std::env::var("REFUGEE_MENU_OUT").unwrap_or_else(|_| ".".into()).into();
        (!times.is_empty()).then_some(Self { times, next: 0, frames: 0, folder, waiting: false })
    }
}

/// What the player chose. Buttons only record the choice; the state acts on it in `on_update`,
/// where it can change states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MenuAction {
    NewGame,
    LoadGame,
    Config,
    Exit,
}

/// The buttons, top to bottom.
const BUTTONS: [(&str, MenuAction); 4] = [
    ("New Game", MenuAction::NewGame),
    ("Load Game", MenuAction::LoadGame),
    ("Config", MenuAction::Config),
    ("Exit", MenuAction::Exit),
];

/// The theme music, relative to the assets folder. It starts with the menu (the intro video
/// has its own sound).
const THEME: &str = "Music/Menu/ThemeSong.mp3";

/// The level a new game starts in, a folder of `assets/levels`.
const FIRST_LEVEL: &str = "level1_verdant";

// All sizes are in UI units: the UI is designed for 1920x1080 and scaled to the real screen.
const WINDOW_WIDTH: f32 = 460.0;
/// Space between buttons.
const BUTTON_GAP: f32 = 18.0;
/// Space between the window and the bottom edge of the screen.
const BOTTOM_MARGIN: f32 = 70.0;

pub struct StateMainMenu {
    ui: Option<GameUI>,
    /// The menu window, which is kept at the bottom center of the screen.
    window: Option<ControlId>,
    chosen: Rc<Cell<Option<MenuAction>>>,
    scene: Option<MenuScene>,
    capture: Option<Capture>,
    /// The picture's size in pixels, as of the last frame, and how long the last frame took.
    size: (f32, f32),
    frame_seconds: f32,
    post_before: Option<PostBefore>,
    /// A game is starting: the post settings are put back (in `on_post`), then the states are pushed.
    starting: Option<MenuAction>,
    post_restored: bool,
    /// Frames shown (for REFUGEE_MENU_PICK).
    shown: u32,
}

impl StateMainMenu {
    pub fn new() -> Self {
        Self {
            ui: None,
            window: None,
            chosen: Rc::new(Cell::new(None)),
            scene: None,
            capture: Capture::from_env(),
            size: (1640.0, 960.0),
            frame_seconds: 1.0 / 60.0,
            post_before: None,
            starting: None,
            post_restored: false,
            shown: 0,
        }
    }

    fn build_ui(&self, ctx: &mut StateContext, with_picture: bool) -> (GameUI, ControlId) {
        let theme = ctx.theme();
        let m = theme.metrics();
        let mut ui = GameUI::with_theme(theme);

        // The still picture, only when the 3D background is not there: fills the window, keeping its aspect ratio.
        if with_picture {
            match Tex2D::load(ctx.graphics(), format!("{ASSETS}/Images/Menu/MainMenu.png")) {
                Ok(tex) => {
                    let mut background = IImage::new(tex).with_fit(ImageFit::Cover);
                    background.base_mut().name = "main-menu".into();
                    background.base_mut().fill_parent = true;
                    background.set_mouse_enabled(false);
                    ui.add(background);
                }
                Err(e) => eprintln!("[main menu] {e}"),
            }
        }

        // The window is sized so that all buttons fit (so no scrollbar): the buttons plus
        // padding all round inside the frame and below the title bar.
        let button_width = WINDOW_WIDTH - 2.0 * m.border_width - 2.0 * m.padding;
        let buttons_height =
            BUTTONS.len() as f32 * m.button_height + (BUTTONS.len() - 1) as f32 * BUTTON_GAP;
        let window_height = m.title_bar_height + m.border_width + 2.0 * m.padding + buttons_height;

        // Positioned at the bottom center by `on_update`.
        let mut window = IWindow::new()
            .sized(WINDOW_WIDTH, window_height)
            .with_title("MAIN MENU");
        window.base_mut().name = "main-menu-window".into();
        // Tipped back 20 degrees: the top edge leans away from the viewer. Everything in it,
        // buttons included, follows, and the mouse hits each button where it is drawn.
        window.set_rotation(TDRotation::from_degrees(20.0, 0.0, 0.0));

        for (i, (label, action)) in BUTTONS.into_iter().enumerate() {
            let chosen = self.chosen.clone();
            let y = m.padding + i as f32 * (m.button_height + BUTTON_GAP);
            window.add_child(Box::new(
                IButton::new(label)
                    .at(m.padding, y)
                    .sized(button_width, m.button_height)
                    .on_click(move || chosen.set(Some(action))),
            ));
        }
        let window_id = ui.add(window);
        (ui, window_id)
    }
}

impl AppState for StateMainMenu {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        // Does nothing if the theme is already playing (e.g. we are entered again).
        ctx.start_music(format!("{ASSETS}/{THEME}"));
        self.starting = None;
        self.post_restored = false;
        if self.scene.is_none() {
            match MenuScene::load(&Path::new(ASSETS).join(scene_folder())) {
                Ok(scene) => {
                    println!("[main menu] loaded {SCENE}");
                    self.scene = Some(scene);
                }
                Err(e) => eprintln!("[main menu] {SCENE}: {e} (showing the picture)"),
            }
        }
        // Entered again after a state above it was popped: the GUI is already built.
        if self.ui.is_some() {
            return;
        }
        println!("[main menu] enter");
        let (ui, window) = self.build_ui(ctx, self.scene.is_none());
        self.ui = Some(ui);
        self.window = Some(window);
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        if self.post_restored {
            // The post settings are back as they were: the game's states go on top, and the scene's resources are freed.
            if let Some(action) = self.starting.take() {
                self.scene = None;
                self.post_restored = false;
                if action == MenuAction::NewGame {
                    println!("[main menu] New Game");
                    ctx.push(StateGameplay::new(FIRST_LEVEL));
                    ctx.push(StateIntroCine::new());
                }
            }
            return;
        }
        if self.starting.is_some() {
            return;
        }
        self.frame_seconds = input.delta_time().max(1e-4);
        // The 3D menu: the mouse (0..1 over the picture) hovers and clicks its buttons.
        let mut clicked = None;
        if let Some(scene) = &mut self.scene {
            let (mx, my) = input.mouse_position();
            let mut mouse = Some((mx / self.size.0, my / self.size.1));
            if let Ok(v) = std::env::var("REFUGEE_MENU_MOUSE") {
                let p: Vec<f32> = v.split(',').filter_map(|t| t.trim().parse().ok()).collect();
                if p.len() == 2 {
                    mouse = Some((p[0], p[1]));
                }
            }
            let click = input.mouse_pressed(MouseButton::Left);
            clicked = scene.update_menu(input.delta_time().min(MAX_STEP), self.size.0 / self.size.1, mouse, click);
        }
        if let Some(action) = clicked {
            self.chosen.set(Some(action));
        }
        if let Some(scene) = &mut self.scene {
            // The clock starts once the scene can be drawn.
            if scene.renderer.is_some() {
                let dt = input.delta_time().min(MAX_STEP);
                let at = self.capture.as_ref().and_then(|c| c.times.get(c.next).copied());
                scene.advance(dt, at, self.size.1, true);
            }
        }
        // REFUGEE_MENU_PICK=new chooses New Game after a second, for checking the hand-over.
        self.shown += 1;
        if self.shown == 60 && std::env::var("REFUGEE_MENU_PICK").is_ok_and(|v| v == "new") {
            self.chosen.set(Some(MenuAction::NewGame));
        }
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
        let has_3d = self.scene.as_ref().is_some_and(|s| !s.buttons.is_empty());
        if let (Some(ui), Some(window), false) = (&mut self.ui, self.window, has_3d) {
            ui.update(input);
            // Bottom center of the screen, whatever its size or aspect ratio: `bounds()` is
            // the whole visible screen in UI units.
            let screen = ui.bounds();
            ui.with_control(window, |w| {
                let (width, height) = w.size();
                w.set_position(
                    screen.x + (screen.w - width) * 0.5,
                    screen.bottom() - height - BOTTOM_MARGIN,
                );
            });
        }
        match self.chosen.take() {
            None => {}
            Some(MenuAction::Exit) => {
                println!("[main menu] Exit");
                ctx.quit();
            }
            // The game opens with its cinematic. The first level waits underneath and loads when the cinematic ends.
            // (The post settings are put back first: see `on_post`.)
            Some(MenuAction::NewGame) => self.starting = Some(MenuAction::NewGame),
            // These screens do not exist yet.
            Some(action) => println!("[main menu] {action:?} (not implemented yet)"),
        }
    }

    fn on_post(&mut self, post: &mut PostStack) {
        let before = self.post_before.get_or_insert_with(|| PostBefore::of(post));
        if self.starting.is_some() {
            before.restore(post);
            self.post_restored = true;
            return;
        }
        let aspect = self.size.0 / self.size.1;
        let Some(scene) = &mut self.scene else { return };
        let Some(renderer) = &scene.renderer else {
            post.set_exposure(0.0); // black until the scene can be drawn
            return;
        };
        if !scene.applied {
            scene.applied = true;
            before.restore(post); // nothing carries over from the state before
            if let Some((transform, stops)) = &scene.instance.settings.tonemap {
                post.set_tone_curve(if transform == "Standard" { ToneCurve::Reinhard } else { ToneCurve::AgX });
                scene.exposure = 2.0f32.powf(*stops);
            }
            // The colour grade is the scene's own (scene.json "grade", set in Blender), applied with the post settings.
            for problem in rfscene::apply_post_settings(post, &scene.instance.settings) {
                eprintln!("[main menu] {problem}");
            }
        }
        post.set_exposure(scene.exposure);
        for problem in scene.instance.apply_post(post, scene.time) {
            eprintln!("[main menu] {problem}");
        }
        if let Some(sky) = &scene.sky {
            post.set_exposure(post.exposure() * sky.exposure());
        }
        let Some((_, rt, lens)) = scene.camera(aspect) else { return };
        let Some(world) = scene.graph.get(scene.instance.camera).map(|n| n.world()) else { return };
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
            scene.jitter = taa.next_jitter();
        }
        if let (Some(sky), Some(clouds)) = (&scene.sky, post.get_mut::<Clouds>()) {
            clouds.prepare(renderer, rt, sky);
        }
        let sun = renderer.sun_volume(&scene.graph);
        if let Some(volume) = post.get_mut::<Volumetrics>() {
            volume.prepare(rt, sun);
            volume.set_local_lights(renderer.volume_lights(&scene.graph));
            volume.set_fog_density(FOG);
            volume.set_sun_scatter_intensity(2.2);
            volume.set_sky_haze(FOG * 0.04);
            if let Some(sky) = &scene.sky {
                volume.set_sun_disc(false); // the sky draws its own
                volume.set_ambient(sky.ambient_radiance() * 0.35);
            }
        }
    }

    fn on_pre_render(&mut self, _ctx: &mut StateContext, frame: &PreFrame) {
        let (width, height) = frame.size();
        self.size = (width.max(1) as f32, height.max(1) as f32);
        let aspect = self.size.0 / self.size.1;
        if self.starting.is_some() {
            return;
        }
        let Some(scene) = &mut self.scene else { return };
        if scene.renderer.is_none() {
            match Renderer3d::new(frame) {
                Ok(mut renderer) => {
                    renderer.set_deferred(true);
                    // The plants sway in the wind.
                    for id in scene.graph.nodes_in_order() {
                        let Some(node) = scene.graph.get(id) else { continue };
                        for drawn in node.components().iter().filter_map(|c| c.as_static_mesh()) {
                            renderer.set_mesh_wind(&drawn.mesh, wind_strength(&drawn.mesh.name));
                        }
                    }
                    scene.renderer = Some(renderer);
                }
                Err(error) => {
                    eprintln!("[main menu] the renderer could not be created: {error}");
                    self.scene = None; // the picture instead is built when the menu is entered again; the buttons stay
                    return;
                }
            }
        }
        let Some((view, ..)) = scene.camera(aspect) else { return };
        let Some(renderer) = &mut scene.renderer else { return };
        renderer.set_wind_time(scene.clock, scene.wind_time);
        scene.wind_time = scene.clock;
        renderer.set_jitter(scene.jitter[0], scene.jitter[1]);
        if let Some(sky) = &scene.sky
            && let Err(error) = renderer.update_sky(frame, sky)
        {
            eprintln!("[main menu] the sky could not be made: {error}");
        }
        match renderer.begin_shadows(frame) {
            Ok(mut shadows) => {
                scene.graph.render_shadows(&mut shadows);
                shadows.finish();
            }
            Err(error) => eprintln!("[main menu] point light shadows could not be drawn: {error}"),
        }
        // The sun's shadows keep what does not move and redraw what does.
        if let Err(error) = renderer.update_directional_shadows(frame, &scene.graph, &view, false) {
            eprintln!("[main menu] the sun's shadows could not be drawn: {error}");
        }
        if let Err(error) = renderer.render_gbuffer(frame, &scene.graph, aspect) {
            eprintln!("[main menu] the G-buffer could not be drawn: {error}");
        }
        if let Err(error) = renderer.draw_motion(frame, &scene.graph) {
            eprintln!("[main menu] the motion pass could not be drawn: {error}");
        }
    }

    fn on_render(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        if self.starting.is_some() {
            return;
        }
        let aspect = sd.width() / sd.height();
        let Some(scene) = &mut self.scene else { return };
        let effects = scene.effects();
        let Some(renderer) = &mut scene.renderer else { return };
        let mut frame = renderer.begin(sd);
        frame.set_ambient(scene.ambient);
        if let Some(sky) = &scene.sky
            && let Err(error) = frame.use_sky(sky)
        {
            eprintln!("[main menu] {error}");
        }
        if !scene.graph.render(&mut frame, aspect) {
            eprintln!("[main menu] the scene has no camera");
        }
        if scene.sky.is_some()
            && let Err(error) = frame.draw_sky()
        {
            eprintln!("[main menu] the sky could not be drawn: {error}");
        }
        if let Some((light, time)) = effects
            && let Err(error) = frame.draw_fx(&scene.fx, &light, time)
        {
            eprintln!("[main menu] the effects could not be drawn: {error}");
        }
        drop(frame);
        sd.begin();
    }

    /// The buttons are drawn after the post effects, so they stay sharp.
    fn on_overlay(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        if self.starting.is_some() {
            return;
        }
        if self.scene.as_ref().is_some_and(|s| !s.buttons.is_empty()) {
            return;
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }

    fn on_screenshot(&mut self, _ctx: &mut StateContext, shot: &Screenshot) {
        let Some(capture) = &mut self.capture else { return };
        let Some(&time) = capture.times.get(capture.next) else { return };
        let path = capture.folder.join(format!("menu_{:05.1}.png", time));
        match shot.save_png(&path) {
            Ok(()) => println!("[main menu] saved {} ({:.1} ms a frame)", path.display(), self.frame_seconds * 1000.0),
            Err(e) => eprintln!("[main menu] {}: {e}", path.display()),
        }
        capture.next += 1;
        capture.frames = 0;
        capture.waiting = false;
    }
}
