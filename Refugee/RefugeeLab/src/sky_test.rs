//! Sky system test: a day and night cycle with a real sun and moon (see `render3d::Sky`). The sky is an atmosphere drawn
//! per pixel (blue by day, orange and red at dawn and dusk, dark with stars and a moon at night), the suns and moons are
//! directional lights that follow it, and the sun's light scatters in the volumetric haze, so its shafts show through dust.
//!
//! Three scenes (the "Scene" choice): Outdoor (a wide ground, a ring of obelisks, a pavilion whose slatted roof lets the sun in as
//! shafts through its dust, and the open sky), Hall (the first volumetric test's hall) and Holes (the second volumetric test's room
//! of walls with holes).
//!
//! All the controls are in one window on the right ("Sky controls"), in the engine's form widgets: a choice (the scene, the cloud
//! type), dropdowns (the time preset, the clock, the moon, the cloud layers, the suns and moons, the alien air), steppers with up and
//! down arrows (the time, the day, the cloud cover, the wind, the height), and on/off toggles (the volumetric lighting, the sun's own
//! shafts, the multiple scattering). The window scrolls. "New seed" makes a whole new sky. WASD and the right mouse fly the camera
//! (Shift is faster).
//! Clouds: a volume of up to three layers; the height is the camera's in cloud space (in and between the layers), and the clouds
//! follow the camera's travel (SkySettings::cloud_motion_scale, 20: a step is twenty in the sky).
//! Bodies: "Suns and moons" steps through our sky and alien ones (binary suns, three suns, three moons, a blue and a red sun with three
//! moons, no sun and two moons). Every body that lights the world well casts shadows of its own, and each one's clouds' shadows.
//! Alien air: colours of sky Earth does not have (a golden Saturn sky, Mars's butterscotch with blue sunsets, a yellow-green Venus,
//! purple, green and red worlds): SkySettings::alien and alien_hue.
//! Environment: SKY_WORLD=outdoor|hall|holes, SKY_TIME=<hours>, SKY_VIEW=<n> (a fixed camera), SKY_SPEED=<seconds a day takes>,
//! SKY_DAY=<n>, SKY_SEED=<n>, SKY_MOON=<0..1> (a fixed phase), SKY_MS=0 (no multiple scattering), SKY_VOLUMETRICS=0 and
//! SKY_SUN_SHAFTS=0 (the lighting's switches), SKY_ALIEN=<0..6>, SKY_BODIES=<0..5>, SKY_LAYERS=<0..3>, SKY_CLOUDS=<factor>,
//! SKY_CLOUD_TYPE=<0..1>, SKY_WIND=<m/s>, SKY_CLOUD_TIME=<s>, SKY_HEIGHT=<m>, SKY_X=<m>, SKY_Z=<m>, SKY_PITCH=<degrees>.

use std::cell::Cell;
use std::rc::Rc;

use nano_engine::glam::Vec3;
use nano_engine::render3d::{CloudLayer, Moon, Renderer3d, Sky, Sun};
use nano_engine::scene::textures::{MaterialFactors, PbrMaps};
use nano_engine::scene::{CameraComponent, Mesh, NodeId, RenderType, SceneGraph, StaticMeshComponent, Submesh, Transform, Vertex};
use nano_engine::{
    AppState, Clouds, ControlId, FogNoise, FogVolume, FontRole, GameUI, IButton, IChoice, IControl, IDropdown, IStepper, IToggle, IVBox,
    IWindow, Input, KeyCode, PostProcess, PostStack, PreFrame, Rect, RtCamera, ShadowView, SmartDraw, StateContext, ThemeColor, Volumetrics,
};

use crate::common::{DESIGN, back_button, new_ui, place_back};
use crate::raytrace_test::{add_box, pbr_set, textured};
use crate::render_test::FlyCamera;
use crate::volume_test::{build_holes, build_room};

const FLY_SPEED: f32 = 4.0;
const FLY_SPEED_FAST: f32 = 14.0;
const FOV_DEGREES: f32 = 60.0;
/// How far from the camera the sun's shadows reach.
const SHADOW_DISTANCE: f32 = 70.0;
/// The scenes, in the scene choice's order.
const SCENES: [Kind; 3] = [Kind::Outdoor, Kind::Hall, Kind::Holes];
/// The clock's speeds: (label, the seconds a day takes; 0 stops the clock).
const SPEEDS: [(&str, f32); 4] = [("Stopped", 0.0), ("A day in 240 s", 240.0), ("A day in 60 s", 60.0), ("A day in 20 s", 20.0)];
/// The moon's modes: the real orbit, then fixed phases (see `SkySettings::moon_phase_override`).
const MOON_MODES: [(Option<f32>, &str); 4] = [(None, "real orbit"), (Some(0.5), "full (fixed)"), (Some(0.0), "new (fixed)"), (Some(0.25), "first quarter (fixed)")];
/// The time presets' names, and their hours.
const PRESET_NAMES: [&str; 5] = ["Dawn", "Noon", "Golden hour", "Sunset", "Night"];
const PRESET_HOURS: [f32; 5] = [4.75, 12.0, 18.25, 19.3, 23.5];
/// The cloud layers' sets: the names, and the layers (see `layers_of`).
const LAYER_SETS: [&str; 4] = ["cumulus", "cumulus + cirrus", "stratus + cumulus", "stratus + cumulus + cirrus"];
/// The cloud types: mixed (each layer's own), then all flat (0), all tall (1).
const CLOUD_TYPE_NAMES: [&str; 3] = ["Mixed", "Flat", "Tall"];
const CLOUD_TYPE_VALUES: [Option<f32>; 3] = [None, Some(0.0), Some(1.0)];
/// The sets of suns and moons: our sky, then alien worlds.
const BODY_SETS: [&str; 6] = ["one sun, one moon", "binary suns (yellow + red dwarf)", "three suns", "three moons", "alien: blue + red suns, three moons", "no sun: two moons"];

/// The airs the alien dropdown lists: (name, alien, hue, aerosol). Earth's, then colours Earth does not have.
const ALIEN_AIRS: [(&str, f32, f32, f32); 7] = [
    ("Earth", 0.0, 42.0, 1.0),
    ("Saturn gold", 1.0, 42.0, 1.0),
    ("Mars butterscotch", 0.8, 28.0, 3.0),
    ("Venus yellow-green", 1.0, 72.0, 3.5),
    ("purple world", 1.0, 285.0, 1.0),
    ("green world", 1.0, 125.0, 1.0),
    ("red world", 1.0, 358.0, 1.5),
];

/// The width of the controls' window (design pixels), and where it sits.
const WINDOW: (f32, f32, f32, f32) = (880.0, 140.0, 376.0, 500.0);

/// One of the scenes, with its own camera and its own sky (they share the time and the settings: the active one's are
/// copied over when the scene changes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Outdoor,
    Hall,
    Holes,
}

impl Kind {
    fn label(self) -> &'static str {
        match self {
            Kind::Outdoor => "Outdoor",
            Kind::Hall => "Hall",
            Kind::Holes => "Holes",
        }
    }
}

struct World {
    kind: Kind,
    scene: SceneGraph,
    camera: NodeId,
    fly: FlyCamera,
    sky: Sky,
    /// The scene's own lights, hidden: the sky's sun is the light.
    hidden: Vec<NodeId>,
    /// The holes room's west wall (hidden: the sun comes in there).
    west: Option<NodeId>,
}

/// A big tiled ground: a quad of `half` metres either side, its texture repeating every `tile` metres.
fn ground_mesh(half: f32, tile: f32, factors: MaterialFactors, maps: PbrMaps) -> Mesh {
    let repeats = 2.0 * half / tile;
    let corners = [(-half, -half, [0.0, 0.0]), (half, -half, [repeats, 0.0]), (half, half, [repeats, repeats]), (-half, half, [0.0, repeats])];
    let vertices: Vec<Vertex> = corners.iter().map(|&(x, z, uv)| Vertex { position: [x, 0.0, z], normal: [0.0, 1.0, 0.0], uv }).collect();
    // Clockwise seen from above, as the box meshes are.
    let mut indices = vec![0u32, 1, 2, 0, 2, 3];
    let p = |i: u32| Vec3::from(vertices[i as usize].position);
    if (p(indices[1]) - p(indices[0])).cross(p(indices[2]) - p(indices[0])).dot(Vec3::Y) > 0.0 {
        indices = vec![0, 2, 1, 0, 3, 2];
    }
    let texture = maps.base_color.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let submesh = Submesh { texture, first_index: 0, index_count: 6, maps: Some(maps), alpha_mask: None, factors: Some(factors) };
    Mesh { name: "Ground".into(), vertices, indices, submeshes: vec![submesh] }
}

/// The outdoor scene: the ground, a ring of obelisks, a pavilion with a slatted roof (the sun comes in as shafts through
/// its dust), and some crates under it. The pavilion stands 6 m south of the origin, the camera north of it.
fn build_outdoor() -> (SceneGraph, NodeId) {
    let mut scene = SceneGraph::new();
    let root = scene.add("Outdoor", None).expect("root");
    let tiles = || pbr_set("Tiles141", "Tiles141_1K-JPG");
    let bricks = || pbr_set("Bricks113A", "Bricks113A_1K-JPG");
    let wood = || pbr_set("Wood099", "Wood099_1K-JPG");
    let metal = || pbr_set("Metal064", "Metal064_1K-JPG");
    let r = RenderType::Rasterizer;

    let ground = scene.add("Ground", Some(root)).expect("ground");
    if let Some(node) = scene.get_mut(ground) {
        // A greyer ground than the bare texture: the sun at noon would wash it out to white.
        let mut ground_factors = textured(0.0, 0.9);
        ground_factors.base_color = [0.55, 0.55, 0.55, 1.0];
        node.add_component(StaticMeshComponent::new(Rc::new(ground_mesh(600.0, 4.0, ground_factors, tiles()))));
    }
    scene.set_render_type(ground, r);

    // A ring of obelisks, of different heights: their long shadows show the sun's height and direction.
    for k in 0..10 {
        let a = k as f32 * std::f32::consts::TAU / 10.0 + 0.2;
        let height = 5.0 + 4.0 * ((k * 7) % 5) as f32 / 4.0;
        let at = Vec3::new(a.cos() * 24.0, height / 2.0, a.sin() * 24.0 + 2.0);
        let maps = if k % 2 == 0 { bricks() } else { tiles() };
        add_box(&mut scene, root, &format!("Obelisk {k}"), at, Vec3::new(0.55, height / 2.0, 0.55), textured(0.0, 0.9), maps, r);
    }
    // Two tall pillars near the camera, for shadows to fall across the ground in front of it.
    add_box(&mut scene, root, "Pillar west", Vec3::new(-11.0, 2.2, -2.0), Vec3::new(0.5, 2.2, 0.5), textured(0.0, 0.9), bricks(), r);
    add_box(&mut scene, root, "Pillar east", Vec3::new(11.0, 3.0, 0.0), Vec3::new(0.6, 3.0, 0.6), textured(0.0, 0.9), tiles(), r);
    add_box(&mut scene, root, "Metal monolith", Vec3::new(-8.0, 1.4, 1.0), Vec3::new(0.35, 1.4, 1.1), textured(1.0, 0.45), metal(), r);

    // The pavilion: four posts, two beams, and a roof of slats with gaps, over a floor of crates and a table.
    let (cx, cz) = (0.0, 6.0);
    for (dx, dz) in [(-3.75, -3.75), (3.75, -3.75), (-3.75, 3.75), (3.75, 3.75)] {
        add_box(&mut scene, root, "Post", Vec3::new(cx + dx, 1.6, cz + dz), Vec3::new(0.2, 1.6, 0.2), textured(0.0, 0.8), wood(), r);
    }
    for dz in [-3.75, 3.75] {
        add_box(&mut scene, root, "Beam", Vec3::new(cx, 3.3, cz + dz), Vec3::new(4.1, 0.14, 0.18), textured(0.0, 0.8), wood(), r);
    }
    for k in 0..18 {
        let z = cz - 3.75 + k as f32 * 0.44;
        add_box(&mut scene, root, &format!("Roof slat {k}"), Vec3::new(cx, 3.5, z), Vec3::new(4.1, 0.05, 0.15), textured(0.0, 0.8), wood(), r);
    }
    add_box(&mut scene, root, "Table", Vec3::new(cx - 0.6, 0.45, cz + 0.4), Vec3::new(1.1, 0.45, 0.6), textured(0.0, 0.7), wood(), r);
    add_box(&mut scene, root, "Crate", Vec3::new(cx + 2.2, 0.4, cz - 1.5), Vec3::splat(0.4), textured(0.0, 0.8), wood(), r);
    add_box(&mut scene, root, "Crate stack", Vec3::new(cx + 2.2, 1.05, cz - 1.5), Vec3::splat(0.25), textured(1.0, 0.5), metal(), r);
    add_box(&mut scene, root, "Block", Vec3::new(cx - 2.6, 0.5, cz - 2.2), Vec3::splat(0.5), textured(0.0, 0.9), bricks(), r);

    let camera = scene.add("Camera", None).expect("camera");
    let (eye, target) = outdoor_view(0);
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform::from_matrix(nano_engine::glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y).inverse());
        node.add_component(CameraComponent::new(FOV_DEGREES, 0.1, 1500.0));
    }
    scene.set_active_camera(Some(camera));
    (scene, camera)
}

fn bodies_of(set: usize) -> (Vec<Sun>, Vec<Moon>) {
    match set {
        0 => (vec![Sun::yellow()], vec![Moon::pale()]),
        1 => (vec![Sun::yellow(), Sun::red_dwarf().at(42.0, 4.0)], vec![Moon::pale()]),
        2 => (vec![Sun::yellow(), Sun::red_dwarf().at(40.0, 3.0), Sun::blue_giant().at(-75.0, -6.0).with_year(120.0)], vec![Moon::pale()]),
        3 => (vec![Sun::yellow()], vec![Moon::pale(), Moon::small_fast(), Moon::large_slow()]),
        4 => (vec![Sun::blue_giant(), Sun::red_dwarf().at(55.0, 5.0)], vec![Moon::pale(), Moon::small_fast(), Moon::large_slow()]),
        _ => (vec![], vec![Moon::pale().with_phase(0.5), Moon::large_slow().with_phase(0.5)]),
    }
}

fn layers_of(set: usize) -> Vec<CloudLayer> {
    match set {
        0 => vec![CloudLayer::cumulus()],
        1 => vec![CloudLayer::cumulus(), CloudLayer::cirrus()],
        2 => vec![CloudLayer::stratus(), CloudLayer::cumulus()],
        _ => vec![CloudLayer::stratus(), CloudLayer::cumulus(), CloudLayer::cirrus()],
    }
}

/// The outdoor scene's fixed cameras (SKY_VIEW): 0 looking south at the pavilion (the sun rises at the left and sets at the
/// right); 1 looking east (sunrise); 2 looking west (sunset); 3 looking north, away from the sun; 4 straight up (the dome and
/// the stars); 5 under the pavilion; 6 low and far back.
fn outdoor_view(index: usize) -> (Vec3, Vec3) {
    match index {
        1 => (Vec3::new(-12.0, 1.7, 4.0), Vec3::new(12.0, 3.2, 4.0)),
        2 => (Vec3::new(12.0, 1.7, 4.0), Vec3::new(-12.0, 3.2, 4.0)),
        3 => (Vec3::new(0.0, 1.7, 14.0), Vec3::new(0.0, 3.5, -12.0)),
        4 => (Vec3::new(0.0, 1.7, -2.0), Vec3::new(0.3, 11.7, -1.9)),
        5 => (Vec3::new(0.0, 1.5, 3.2), Vec3::new(0.0, 2.3, 10.0)),
        6 => (Vec3::new(0.0, 0.8, -14.0), Vec3::new(0.0, 2.8, 6.0)),
        _ => (Vec3::new(0.0, 1.7, -9.0), Vec3::new(0.0, 2.3, 6.0)),
    }
}

/// The hall's and the holes room's fixed cameras: (eye, target) for SKY_VIEW 0, 1, 2.
fn interior_view(kind: Kind, index: usize) -> (Vec3, Vec3) {
    match (kind, index) {
        (Kind::Hall, 1) => (Vec3::new(5.0, 1.0, -4.0), Vec3::new(-2.4, 0.6, -1.2)),
        (Kind::Hall, 2) => (Vec3::new(5.5, 0.6, 4.0), Vec3::new(-1.0, 0.6, -1.0)),
        (Kind::Hall, _) => (Vec3::new(6.5, 2.0, 6.5), Vec3::new(0.0, 1.0, 0.0)),
        (_, 1) => (Vec3::new(0.0, 1.8, 11.5), Vec3::new(0.0, 1.6, 0.0)),
        (_, 2) => (Vec3::new(6.5, 1.8, 0.8), Vec3::new(-6.0, 1.8, 0.0)),
        _ => (Vec3::new(8.5, 3.2, 10.5), Vec3::new(-1.0, 1.6, 0.0)),
    }
}

/// The haze of a scene: the clear air everywhere, and the dusty box. `ambient`: how much of the sky's ambient light the
/// haze scatters; `sun_scatter` how brightly the sun scatters.
struct Haze {
    clear_air: f32,
    dust: Option<(Vec3, Vec3, f32)>,
    ambient: f32,
    sun_scatter: f32,
    /// The scene's own ambient strength (the lit surfaces' environment light): an interior gets little sky light.
    surface_ambient: f32,
}

fn haze(kind: Kind) -> Haze {
    match kind {
        Kind::Outdoor => Haze { clear_air: 0.0025, dust: Some((Vec3::new(-4.0, 0.0, 2.0), Vec3::new(4.0, 3.4, 10.0), 0.12)), ambient: 1.0, sun_scatter: 3.5, surface_ambient: 1.0 },
        Kind::Hall => Haze { clear_air: 0.004, dust: Some((Vec3::new(-3.2, 0.0, -7.25), Vec3::new(8.0, 3.4, 7.5), 0.2)), ambient: 0.5, sun_scatter: 6.0, surface_ambient: 0.3 },
        Kind::Holes => Haze { clear_air: 0.004, dust: Some((Vec3::new(-7.0, 0.0, -4.0), Vec3::new(7.0, 4.0, 4.0), 0.09)), ambient: 0.5, sun_scatter: 6.0, surface_ambient: 0.3 },
    }
}

fn make_world(kind: Kind, view: Option<usize>, settings: &nano_engine::render3d::SkySettings) -> World {
    let (scene, camera, hidden, west, eye, target) = match kind {
        Kind::Outdoor => {
            let (scene, camera) = build_outdoor();
            let (eye, target) = outdoor_view(view.unwrap_or(0));
            (scene, camera, Vec::new(), None, eye, target)
        }
        Kind::Hall => {
            let (scene, camera, sun, point, spot) = build_room();
            let (eye, target) = interior_view(kind, view.unwrap_or(0));
            (scene, camera, vec![sun, point, spot], None, eye, target)
        }
        Kind::Holes => {
            let (scene, camera, sun, point, spot, west) = build_holes();
            let (eye, target) = interior_view(kind, view.unwrap_or(0));
            (scene, camera, vec![sun, point, spot], west, eye, target)
        }
    };
    let mut world = World { kind, scene, camera, fly: FlyCamera::look_at(eye, target), sky: Sky::with_settings(settings.clone()), hidden, west };
    for &id in &world.hidden {
        world.scene.set_visible(id, false);
    }
    if let Some(west) = world.west {
        // The holes room's west end is open for the sun.
        world.scene.set_visible(west, false);
    }
    world
}

/// The values the window's controls are bound to. The controls write them; the per-frame code reads them into the sky.
struct Controls {
    scene: Rc<Cell<usize>>,
    time: Rc<Cell<f32>>,
    day: Rc<Cell<f32>>,
    clock: Rc<Cell<usize>>,
    volumetrics: Rc<Cell<bool>>,
    shafts: Rc<Cell<bool>>,
    multiple: Rc<Cell<bool>>,
    moon: Rc<Cell<usize>>,
    layers: Rc<Cell<usize>>,
    cover: Rc<Cell<f32>>,
    cloud_type: Rc<Cell<usize>>,
    wind: Rc<Cell<f32>>,
    height: Rc<Cell<f32>>,
    bodies: Rc<Cell<usize>>,
    alien: Rc<Cell<usize>>,
}

impl Controls {
    fn new() -> Self {
        Self {
            scene: Rc::new(Cell::new(0)),
            time: Rc::new(Cell::new(9.0)),
            day: Rc::new(Cell::new(0.0)),
            clock: Rc::new(Cell::new(0)),
            volumetrics: Rc::new(Cell::new(true)),
            shafts: Rc::new(Cell::new(true)),
            multiple: Rc::new(Cell::new(true)),
            moon: Rc::new(Cell::new(0)),
            layers: Rc::new(Cell::new(0)),
            cover: Rc::new(Cell::new(1.0)),
            cloud_type: Rc::new(Cell::new(0)),
            wind: Rc::new(Cell::new(8.0)),
            height: Rc::new(Cell::new(2.0)),
            bodies: Rc::new(Cell::new(0)),
            alien: Rc::new(Cell::new(0)),
        }
    }
}

pub struct StateSky {
    ui: Option<GameUI>,
    back: Rc<Cell<bool>>,
    back_id: Option<ControlId>,
    c: Controls,
    /// Requests from the window's controls, taken in `on_update`.
    scrub: Rc<Cell<Option<f32>>>,
    preset_request: Rc<Cell<Option<usize>>>,
    day_request: Rc<Cell<Option<i32>>>,
    height_request: Rc<Cell<Option<f32>>>,
    seed_request: Rc<Cell<bool>>,
    worlds: Vec<World>,
    active: usize,
    renderer: Option<Renderer3d>,
    aspect: f32,
    fps_frames: u32,
    fps_time: f32,
    fps_text: String,
    report: Option<String>,
    /// The seed the new-seed button last made (0 until pressed, unless SKY_SEED).
    seed: u64,
    /// Frames for which the sun's shadows are redrawn whole (after the scene changed).
    redraw_frames: u32,
    /// The fixed view (SKY_VIEW) freezes the fly camera.
    frozen: bool,
    /// Leaving: the post settings are put back (in `on_post`), then the state pops.
    leaving: bool,
    reset_done: bool,
}

impl StateSky {
    pub fn new() -> Self {
        Self {
            ui: None,
            back: Rc::new(Cell::new(false)),
            back_id: None,
            c: Controls::new(),
            scrub: Rc::new(Cell::new(None)),
            preset_request: Rc::new(Cell::new(None)),
            day_request: Rc::new(Cell::new(None)),
            height_request: Rc::new(Cell::new(None)),
            seed_request: Rc::new(Cell::new(false)),
            worlds: Vec::new(),
            active: 0,
            renderer: None,
            aspect: 16.0 / 9.0,
            fps_frames: 0,
            fps_time: 0.0,
            fps_text: String::from("FPS: measuring"),
            report: None,
            seed: 0,
            redraw_frames: 3,
            frozen: false,
            leaving: false,
            reset_done: false,
        }
    }

    fn world(&self) -> Option<&World> {
        self.worlds.get(self.active)
    }

    /// Changes scene: the sky's settings (the time, the switches) carry over.
    fn switch_to(&mut self, kind: Kind) {
        let Some(index) = self.worlds.iter().position(|w| w.kind == kind) else { return };
        if index == self.active {
            return;
        }
        let settings = self.worlds[self.active].sky.settings.clone();
        self.active = index;
        self.worlds[index].sky.settings = settings;
        self.worlds[index].sky.update(0.0);
        self.redraw_frames = 3;
    }

    fn sky(&self) -> Option<&Sky> {
        self.world().map(|w| &w.sky)
    }

    /// The window: every control bound to its value in `self.c`.
    fn build_window(&self, ui: &mut GameUI, theme: &dyn nano_engine::AppTheme) {
        let m = theme.metrics();
        let c = &self.c;
        let width = WINDOW.2 - 2.0 * m.border_width;
        let mut column = IVBox::new().sized(width, 0.0).padding(m.padding).spacing(6.0).stretch().shrink_to_fit();

        column.add_child(Box::new(IChoice::new("Scene", &SCENES.map(|k| k.label())).bound(c.scene.clone())));
        let request = self.preset_request.clone();
        column.add_child(Box::new(IDropdown::new("Time preset", &PRESET_NAMES).on_change(move |k| request.set(Some(k)))));
        let scrub = self.scrub.clone();
        column.add_child(Box::new(
            IStepper::new("Time of day", 0.0, 24.0, 9.0).step(0.25).decimals(2).suffix(" h").bound(c.time.clone()).on_change(move |v| scrub.set(Some(v))),
        ));
        let names: Vec<&str> = SPEEDS.iter().map(|s| s.0).collect();
        column.add_child(Box::new(IDropdown::new("Clock", &names).bound(c.clock.clone())));
        let request = self.day_request.clone();
        column.add_child(Box::new(
            IStepper::new("Day", 0.0, 9999.0, 0.0).integer().bound(c.day.clone()).on_change(move |v| request.set(Some(v as i32))),
        ));
        let seed = self.seed_request.clone();
        column.add_child(Box::new(IButton::new("New seed").sized(120.0, 36.0).on_click(move || seed.set(true))));
        column.add_child(Box::new(IToggle::new("Volumetric lighting", true).bound(c.volumetrics.clone())));
        column.add_child(Box::new(IToggle::new("Sun shafts (the sun's own)", true).bound(c.shafts.clone())));
        column.add_child(Box::new(IToggle::new("Multiple scattering", true).bound(c.multiple.clone())));
        let names: Vec<&str> = MOON_MODES.iter().map(|m| m.1).collect();
        column.add_child(Box::new(IDropdown::new("Moon", &names).bound(c.moon.clone())));
        column.add_child(Box::new(IDropdown::new("Cloud layers", &LAYER_SETS).bound(c.layers.clone())));
        column.add_child(Box::new(IStepper::new("Cloud cover", 0.0, 2.5, 1.0).step(0.1).decimals(1).suffix(" x").bound(c.cover.clone())));
        column.add_child(Box::new(IChoice::new("Cloud type", &CLOUD_TYPE_NAMES).bound(c.cloud_type.clone())));
        column.add_child(Box::new(IStepper::new("Wind", 0.0, 100.0, 8.0).step(1.0).integer().suffix(" m/s").bound(c.wind.clone())));
        let request = self.height_request.clone();
        column.add_child(Box::new(
            IStepper::new("Height (cloud space)", 0.0, 10000.0, 2.0).step(100.0).integer().suffix(" m").bound(c.height.clone()).on_change(move |v| request.set(Some(v))),
        ));
        column.add_child(Box::new(IDropdown::new("Suns and moons", &BODY_SETS).bound(c.bodies.clone())));
        let names: Vec<&str> = ALIEN_AIRS.iter().map(|a| a.0).collect();
        column.add_child(Box::new(IDropdown::new("Alien air", &names).bound(c.alien.clone())));

        let (x, y, w, h) = WINDOW;
        let mut window = IWindow::new().at(x, y).sized(w, h).with_title("Sky controls");
        window.add_child(Box::new(column));
        ui.add(window);
    }
}

impl AppState for StateSky {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        // The settings of the sky for all the scenes: the environment can start the test at a time and a speed, and the
        // controls start where the environment says.
        let mut settings = nano_engine::render3d::SkySettings::default();
        if let Some(seed) = std::env::var("SKY_SEED").ok().and_then(|v| v.parse::<u64>().ok()) {
            settings = nano_engine::render3d::SkySettings::seeded(seed);
            self.seed = seed;
        }
        if let Some(t) = std::env::var("SKY_TIME").ok().and_then(|v| v.parse::<f32>().ok()) {
            settings.time = t;
            self.c.time.set(t);
        }
        if let Some(d) = std::env::var("SKY_SPEED").ok().and_then(|v| v.parse::<f32>().ok()) {
            settings.day_length = d;
        }
        if let Some(d) = std::env::var("SKY_DAY").ok().and_then(|v| v.parse::<i32>().ok()) {
            settings.day = d;
        }
        if let Some(p) = std::env::var("SKY_MOON").ok().and_then(|v| v.parse::<f32>().ok()) {
            self.c.moon.set(MOON_MODES.iter().position(|m| m.0 == Some(p)).unwrap_or(1));
        }
        // SKY_LAYERS=0..3 the cloud layers; SKY_CLOUDS=<factor> the coverage factor; SKY_CLOUD_TYPE=<0..1> flat to tall; SKY_WIND=<m/s>;
        // SKY_CLOUD_TIME=<seconds the wind has blown>; SKY_HEIGHT=<m> the camera's height; SKY_BODIES=0..5 the suns and moons;
        // SKY_ALIEN=0..6 the colour of the air.
        if let Some(a) = std::env::var("SKY_ALIEN").ok().and_then(|v| v.parse::<usize>().ok()) {
            self.c.alien.set(a.min(ALIEN_AIRS.len() - 1));
        }
        if let Some(b) = std::env::var("SKY_BODIES").ok().and_then(|v| v.parse::<usize>().ok()) {
            self.c.bodies.set(b.min(BODY_SETS.len() - 1));
        }
        if let Some(l) = std::env::var("SKY_LAYERS").ok().and_then(|v| v.parse::<usize>().ok()) {
            self.c.layers.set(l.min(LAYER_SETS.len() - 1));
        }
        if let Some(c) = std::env::var("SKY_CLOUDS").ok().and_then(|v| v.parse::<f32>().ok()) {
            self.c.cover.set(c.clamp(0.0, 2.5));
        }
        if let Some(c) = std::env::var("SKY_CLOUD_TYPE").ok().and_then(|v| v.parse::<f32>().ok()) {
            self.c.cloud_type.set(CLOUD_TYPE_VALUES.iter().position(|x| *x == Some(c)).unwrap_or(0));
        }
        if let Some(w) = std::env::var("SKY_WIND").ok().and_then(|v| v.parse::<f32>().ok()) {
            self.c.wind.set(w.clamp(0.0, 100.0));
        }
        if let Some(t) = std::env::var("SKY_CLOUD_TIME").ok().and_then(|v| v.parse::<f64>().ok()) {
            settings.cloud_time = t;
        }
        let start_height = std::env::var("SKY_HEIGHT").ok().and_then(|v| v.parse::<f32>().ok());
        if let Some(h) = start_height {
            self.c.height.set(h);
        }
        if std::env::var("SKY_MS").as_deref() == Ok("0") {
            self.c.multiple.set(false);
        }
        if std::env::var("SKY_VOLUMETRICS").as_deref() == Ok("0") {
            self.c.volumetrics.set(false);
        }
        if std::env::var("SKY_SUN_SHAFTS").as_deref() == Ok("0") {
            self.c.shafts.set(false);
        }
        let view = std::env::var("SKY_VIEW").ok().and_then(|v| v.parse::<usize>().ok());
        self.frozen = view.is_some();
        for kind in SCENES {
            self.worlds.push(make_world(kind, view, &settings));
        }
        // SKY_X=<m>, SKY_Z=<m> move every camera on the ground plane (the clouds follow its travel).
        let shift = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        let (dx, dz) = (shift("SKY_X"), shift("SKY_Z"));
        for world in &mut self.worlds {
            world.fly.position.x += dx;
            world.fly.position.z += dz;
        }
        // SKY_PITCH=<degrees> tilts every camera (negative looks down).
        if let Some(p) = std::env::var("SKY_PITCH").ok().and_then(|v| v.parse::<f32>().ok()) {
            for world in &mut self.worlds {
                world.fly.pitch = p.to_radians();
            }
        }
        if let Some(h) = start_height {
            for world in &mut self.worlds {
                world.fly.position.y = h / world.sky.settings.cloud_motion_scale;
            }
        }
        self.active = match std::env::var("SKY_WORLD").as_deref() {
            Ok("hall") => 1,
            Ok("holes") => 2,
            _ => 0,
        };
        self.c.scene.set(self.active);
        self.c.time.set(settings.time);
        if settings.day_length > 0.0 {
            self.c.clock.set(SPEEDS.iter().position(|s| (s.1 - settings.day_length).abs() < 1.0).unwrap_or(0));
        }

        // The window of controls, in the theme.
        let theme = ctx.theme();
        let mut ui = new_ui(ctx);
        self.back_id = Some(back_button(&mut ui, &*theme, &self.back));
        self.build_window(&mut ui, &*theme);
        self.ui = Some(ui);
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        self.fps_frames += 1;
        self.fps_time += input.delta_time();
        if self.fps_time >= 0.5 {
            let fps = self.fps_frames as f32 / self.fps_time;
            let ms = self.fps_time * 1000.0 / self.fps_frames as f32;
            self.fps_text = format!("FPS: {fps:.0}   frame: {ms:.2} ms");
            self.fps_frames = 0;
            self.fps_time = 0.0;
        }
        if let (Some(ui), Some(id)) = (&mut self.ui, self.back_id) {
            ui.update(input);
            place_back(ui, id);
        }

        // The requests of the controls.
        let scene = SCENES[self.c.scene.get().min(SCENES.len() - 1)];
        self.switch_to(scene);
        if let Some(k) = self.preset_request.take() {
            if let Some(w) = self.worlds.get_mut(self.active) {
                w.sky.set_time(PRESET_HOURS[k]);
            }
        }
        if let Some(v) = self.scrub.take() {
            if let Some(w) = self.worlds.get_mut(self.active) {
                w.sky.set_time(v);
            }
        }
        if let Some(target) = self.day_request.take() {
            if let Some(w) = self.worlds.get_mut(self.active) {
                let delta = target - w.sky.day();
                if delta != 0 {
                    w.sky.advance_days(delta);
                }
            }
        }
        if let Some(h) = self.height_request.take() {
            if let Some(w) = self.worlds.get_mut(self.active) {
                // The heights are in the clouds' space: the camera's own is the clouds' scaled down.
                w.fly.position.y = h / w.sky.settings.cloud_motion_scale;
            }
        }
        if self.seed_request.replace(false) {
            // A new seed gives a whole new sky: its own day, moon, stars and haze.
            self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407).max(1);
            if let Some(w) = self.worlds.get_mut(self.active) {
                let new = nano_engine::render3d::SkySettings::seeded(self.seed);
                w.sky.settings.seed = new.seed;
                w.sky.settings.day = new.day;
                w.sky.settings.aerosol_variation = new.aerosol_variation;
            }
        }

        // The sky: the controls' values into its settings, the clock forward, and its light into the scene.
        let speed = SPEEDS[self.c.clock.get().min(SPEEDS.len() - 1)].1;
        let sun_volumetric = self.c.shafts.get();
        let moon = MOON_MODES[self.c.moon.get().min(MOON_MODES.len() - 1)].0;
        let multiple = if self.c.multiple.get() { 1.0 } else { 0.0 };
        let layer_set = self.c.layers.get().min(LAYER_SETS.len() - 1);
        let factor = self.c.cover.get();
        let cloud_type = CLOUD_TYPE_VALUES[self.c.cloud_type.get().min(CLOUD_TYPE_VALUES.len() - 1)];
        let wind = self.c.wind.get();
        let body_set = self.c.bodies.get().min(BODY_SETS.len() - 1);
        let alien = ALIEN_AIRS[self.c.alien.get().min(ALIEN_AIRS.len() - 1)];
        let fly_speed = if input.key_down(KeyCode::ShiftLeft) { FLY_SPEED_FAST } else { FLY_SPEED };

        let frozen = self.frozen;
        if let Some(world) = self.worlds.get_mut(self.active) {
            world.sky.settings.day_length = speed;
            world.sky.settings.volumetric = sun_volumetric;
            // The suns and moons of the chosen set; the moon mode holds the first moon's phase.
            let (suns, mut moons) = bodies_of(body_set);
            if let (Some(first), Some(phase)) = (moons.first_mut(), moon) {
                first.phase_override = Some(phase);
            }
            if world.sky.settings.suns != suns || world.sky.settings.moons.len() != moons.len() || moon != world.sky.settings.moons.first().and_then(|m| m.phase_override) {
                world.sky.settings.suns = suns;
                world.sky.settings.moons = moons;
            }
            world.sky.settings.multiple_scattering = multiple;
            let mut layers = layers_of(layer_set);
            for layer in &mut layers {
                layer.coverage = (layer.coverage * factor).clamp(0.0, 1.0);
                if let Some(kind) = cloud_type {
                    layer.kind = kind;
                }
            }
            world.sky.settings.cloud_layers = layers;
            world.sky.settings.alien = alien.1;
            world.sky.settings.alien_hue = alien.2;
            world.sky.settings.aerosol = alien.3;
            world.sky.settings.cloud_wind = wind;
            // The sky's observer is the camera: its height is the air the sky and the lighting are seen through.
            let position = world.fly.position;
            world.sky.set_observer(position);
            world.sky.update(input.delta_time());
            let World { sky, scene, .. } = world;
            sky.apply(scene, None);
            if !frozen {
                world.fly.update(input, input.delta_time(), fly_speed);
            }
            if let Some(node) = world.scene.get_mut(world.camera) {
                node.transform = Transform { translation: world.fly.position, rotation: world.fly.rotation(), scale: Vec3::ONE };
            }
            world.scene.update(input.delta_time());
            // The controls show the sky's own: the time, the day, the height (the clock and the camera move them too).
            self.c.time.set(world.sky.time());
            self.c.day.set(world.sky.day() as f32);
            self.c.height.set(world.fly.position.y * world.sky.settings.cloud_motion_scale);
        }
        if self.back.get() {
            self.leaving = true;
        }
        if self.reset_done {
            ctx.pop();
        }
    }

    fn on_pre_render(&mut self, _ctx: &mut StateContext, frame: &PreFrame) {
        let (width, height) = frame.size();
        self.aspect = width as f32 / height.max(1) as f32;
        if self.renderer.is_none() && !self.worlds.is_empty() {
            match Renderer3d::new(frame) {
                Ok(renderer) => self.renderer = Some(renderer),
                Err(error) => self.report = Some(format!("the renderer could not start: {error}")),
            }
        }
        let Some(world) = self.worlds.get(self.active) else { return };
        let Some(renderer) = &mut self.renderer else { return };
        if let Err(error) = renderer.update_sky(frame, &world.sky) {
            eprintln!("[sky] the sky could not be made: {error}");
        }
        match renderer.begin_shadows(frame) {
            Ok(mut shadows) => {
                world.scene.render_shadows(&mut shadows);
                shadows.finish();
            }
            Err(error) => eprintln!("[sky] point light shadows could not be drawn: {error}"),
        }
        if let Some(node) = world.scene.get(world.camera) {
            if let Some(lens) = node.camera() {
                let node_world = node.world();
                let view = ShadowView {
                    position: node_world.w_axis.truncate(),
                    forward: node_world.transform_vector3(-Vec3::Z).normalize_or_zero(),
                    fov_y: lens.fov_y,
                    aspect: self.aspect,
                    // From high up the objects are far: the shadows reach further (the cascades' windows would otherwise end between the
                    // casters and their shadows, which then seem to float).
                    distance: SHADOW_DISTANCE + 3.0 * node_world.w_axis.y.max(0.0),
                };
                let changed = self.redraw_frames > 0;
                if let Err(error) = renderer.update_directional_shadows(frame, &world.scene, &view, changed) {
                    eprintln!("[sky] the sun's shadows could not be drawn: {error}");
                }
                self.redraw_frames = self.redraw_frames.saturating_sub(1);
            }
        }
    }

    fn on_post(&mut self, post: &mut PostStack) {
        if self.leaving {
            // Put the post settings back for the next test, then let the state pop.
            post.set_exposure(1.0);
            if let Some(clouds) = post.get_mut::<Clouds>() {
                clouds.set_enabled(false);
                clouds.set_enabled(true);
            }
            if let Some(volume) = post.get_mut::<Volumetrics>() {
                volume.set_enabled(true);
                volume.set_sun_disc(true);
                volume.set_fog_density(0.04);
                volume.set_fog_volumes(&[]);
                volume.set_fog_noise(None);
                volume.set_ambient(Vec3::splat(0.25));
                volume.set_sun_scatter_intensity(2.5);
                volume.set_local_scatter_intensity(2.5);
                volume.set_ray_strength(0.15);
                volume.set_shaft_strength(1.0);
            }
            self.reset_done = true;
            return;
        }
        let (Some(world), Some(renderer)) = (self.worlds.get(self.active), &self.renderer) else { return };
        let Some(node) = world.scene.get(world.camera) else { return };
        let Some(lens) = node.camera() else { return };
        let node_world = node.world();
        let camera = RtCamera {
            view_proj: lens.projection_matrix(self.aspect) * nano_engine::CameraComponent::view_matrix(&node_world),
            position: node_world.w_axis.truncate(),
            forward: node_world.transform_vector3(-Vec3::Z).normalize_or_zero(),
            near: lens.near,
            far: lens.far,
        };
        post.set_exposure(world.sky.exposure());
        if let Some(clouds) = post.get_mut::<Clouds>() {
            // The clouds are drawn from the camera (it can fly into them).
            clouds.prepare(renderer, camera, &world.sky);
        }
        let haze = haze(world.kind);
        let sun = renderer.sun_volume(&world.scene);
        let locals = renderer.volume_lights(&world.scene);
        if let Some(volume) = post.get_mut::<Volumetrics>() {
            // The global switch: off, nothing scatters whatever the lights' flags say.
            volume.set_enabled(self.c.volumetrics.get());
            volume.prepare(camera, sun);
            volume.set_local_lights(locals);
            // The sky draws its own sun disc.
            volume.set_sun_disc(false);
            volume.set_fog_density(haze.clear_air);
            volume.set_sun_scatter_intensity(haze.sun_scatter);
            volume.set_ambient(world.sky.ambient_radiance() * haze.ambient);
            let volumes: Vec<FogVolume> = haze.dust.iter().map(|&(min, max, density)| FogVolume { min, max, density, edge: 0.5 }).collect();
            volume.set_fog_volumes(&volumes);
            volume.set_fog_noise(Some(FogNoise { scale: 2.5, strength: 1.0, wind: Vec3::new(0.25, 0.05, 0.1) }));
        }
    }

    fn on_render(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        sd.draw_rect(Rect::new(0.0, 0.0, DESIGN.0, DESIGN.1), theme.color(ThemeColor::Background));
        let mut drew = false;
        if let (Some(world), Some(renderer)) = (self.worlds.get(self.active), &mut self.renderer) {
            let aspect = sd.width() / sd.height();
            let mut frame = renderer.begin(sd);
            frame.set_ambient(haze(world.kind).surface_ambient);
            if let Err(error) = frame.use_sky(&world.sky) {
                eprintln!("[sky] {error}");
            }
            world.scene.render(&mut frame, aspect);
            if let Err(error) = frame.draw_sky() {
                eprintln!("[sky] the sky could not be drawn: {error}");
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
            let title = match (&self.report, self.world()) {
                (Some(report), _) => report.clone(),
                (None, Some(world)) => format!("Sky system test: {}", world.kind.label()),
                (None, None) => String::new(),
            };
            sd.draw_text(font, &title, 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            sd.draw_text(font, &self.fps_text, 40.0, 60.0, theme.color(ThemeColor::Text));
            sd.draw_text(font, "WASD to fly, right mouse to look, Shift faster. The controls are in the window on the right: arrows step a number, the wheel too.", 40.0, 84.0, theme.color(ThemeColor::TextDim));
            if let Some(sky) = self.sky() {
                let speed = if SPEEDS[self.c.clock.get().min(SPEEDS.len() - 1)].1 > 0.0 { SPEEDS[self.c.clock.get().min(SPEEDS.len() - 1)].0 } else { "clock stopped" };
                let line = format!(
                    "{} {}  sun {:+.1} deg, moon {:+.1} deg ({}, {:.0}% lit)  light x{:.2}  exposure x{:.2}  {}",
                    sky.date_text(),
                    sky.time_text(),
                    sky.sun_elevation_degrees(),
                    sky.moon_elevation_degrees(),
                    sky.moon_phase_name(),
                    sky.moon_illumination() * 100.0,
                    sky.light_intensity(),
                    sky.exposure(),
                    speed
                );
                sd.draw_text(font, &line, 40.0, 108.0, theme.color(ThemeColor::Text));
            }
            let on = |b: bool| if b { "ON" } else { "OFF" };
            let line = format!(
                "Volumetrics (global): {}    Sun shafts (the sun's own flag): {}    Multiple scattering: {}    Moon: {}    Seed {}  haze x{:.2}    Clouds: {} (sky {:.0}%, light x{:.2}), wind {:.0} m/s, camera in cloud space {:.0} m high    Bodies: {}    Air: {}",
                on(self.c.volumetrics.get()),
                on(self.c.shafts.get()),
                on(self.c.multiple.get()),
                MOON_MODES[self.c.moon.get().min(MOON_MODES.len() - 1)].1,
                self.sky().map_or(0, |s| s.seed()),
                self.sky().map_or(1.0, |s| s.aerosol()),
                LAYER_SETS[self.c.layers.get().min(LAYER_SETS.len() - 1)],
                self.sky().map_or(0.0, |s| s.cloud_cover() * 100.0),
                self.sky().map_or(1.0, |s| s.cloud_shadow()),
                self.c.wind.get(),
                self.world().map_or(0.0, |w| w.fly.position.y * w.sky.settings.cloud_motion_scale),
                BODY_SETS[self.c.bodies.get().min(BODY_SETS.len() - 1)],
                ALIEN_AIRS[self.c.alien.get().min(ALIEN_AIRS.len() - 1)].0
            );
            sd.draw_text(font, &line, 40.0, 132.0, theme.color(ThemeColor::Text));
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
