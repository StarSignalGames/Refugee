//! The depth of field test, on three scenes (switch with the buttons at the top of the presets panel):
//! - Cubes: a row of cubes running away from the camera, from 2.5 to 38.5 units away, with a field
//!   of blocks of every size far behind them;
//! - Sponza: the Crytek Sponza atrium, imported from glTF (assets/sponza, for local testing only:
//!   see its LICENSE-NOTE.txt). DOF_SCENE=sponza starts on it;
//! - Chess: A Beautiful Game (Khronos glTF samples, CC BY 4.0). DOF_SCENE=chess starts on it.
//! The camera's lens (focus distance, f-stop, focal length, aperture blades) is set from the panel,
//! and the depth of field takes it from the camera each frame.
//!
//! Controls: WASD to move, hold the right mouse button and move to look; the lens panel's sliders
//! set the lens (drag, or use the mouse wheel over them); the presets panel jumps to a camera place
//! and lens at once; F toggles the depth of field. DOF_PRESET=n starts on preset n (from 0).

use std::cell::Cell;
use std::rc::Rc;

use nano_engine::glam::Vec3;
use nano_engine::render3d::probes::{BakeOptions, ProbeGrid, SkyMap};
use nano_engine::Graphics;
use nano_engine::scene::rfmesh::{self, RfMeshNode};
use nano_engine::scene::gltf_import;
use nano_engine::scene::{CameraComponent, LightComponent, NodeId, SceneGraph, Transform};
use nano_engine::{
    AppState, Bloom, ControlId, DebugTools, DepthOfField, GlobalIllumination, RenderQuality, RendererChoice, ShadowQuality, ShadowView, FontRole, GameUI, IButton, ISlider, Input, KeyCode, MotionBlur, PostProcess, PostStack, PreFrame, Rect,
    Environment, Renderer3d, SmartDraw, StateContext, ThemeColor,
};

use crate::bench_test::SCENE_PATH;

/// The sky the probes' sky rays read (testing only: the scene's own lighting does not use it). The
/// sharp level of the prefiltered environment.
const PROBE_SKY_FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/earlytest/env/sky");

/// The Sponza glTF, beside its textures.
const SPONZA_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/sponza/Sponza.gltf");
/// Amazon Lumberyard Bistro (CC BY 4.0, converted from the ORCA FBX with Blender). Testing only.
const BISTRO_EXTERIOR_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/testscenes/bistro/exterior/bistro_exterior.gltf");
const BISTRO_INTERIOR_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/testscenes/bistro/interior/bistro_interior.gltf");
/// San Miguel (pbrt scene by Guillermo M. Leal Llaguno, no licence stated; private testing only),
/// converted from pbrt with Blender: the courtyard, without the instanced foliage.
const SAN_MIGUEL_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/testscenes/san/sanmiguel_courtyard/sanmiguel_courtyard.gltf");
/// Sibenik cathedral (pbrt-v2 scenes, Marko Dabrovic; public domain per Clara.io listings; private testing only).
const SIBENIK_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/testscenes/sibenik/sibenik_cathedral/sibenik_cathedral.gltf");
/// The lamps of the two converted scenes (see tools/scene_convert): the area lights as point lights.
const BISTRO_INTERIOR_LIGHTS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/testscenes/bistro/interior/lights.json");
const SIBENIK_LIGHTS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/testscenes/sibenik/sibenik_cathedral/lights.json");
/// A Beautiful Game, the Khronos chess set (CC BY 4.0: see its LICENSE-NOTE.txt).
const CHESS_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/chess/ABeautifulGame.gltf");
use crate::common::{back_button, new_ui, place_back, DESIGN};
use crate::render_test::FlyCamera;

/// How many cubes, the first one's distance, and the gap between them (scene units, metres).
const CUBES: usize = 10;
const FIRST_DISTANCE: f32 = 2.5;
const SPACING: f32 = 4.0;
/// The background field of cubes: how many, and the space they fill (behind the row).
const BACKGROUND_CUBES: usize = 70;
const BACKGROUND_NEAR: f32 = 42.0;
const BACKGROUND_FAR: f32 = 90.0;
const BACKGROUND_HALF_WIDTH: f32 = 28.0;
/// Small bright points down the way, for the bokeh, and how far away they are.
const FAIRY_LIGHTS: usize = 8;
const FAIRY_DISTANCE: f32 = 45.0;
const FLY_SPEED: f32 = 6.0;

const PANEL_X: f32 = 880.0;
const PANEL_Y: f32 = 120.0;
const PANEL_W: f32 = 360.0;
const PANEL_H: f32 = 480.0;
/// The presets panel, on the left.
const PRESETS_X: f32 = 40.0;
const PRESETS_Y: f32 = 180.0;
const PRESETS_W: f32 = 300.0;
/// The lighting panel (Sponza), at the bottom centre.
const LIGHTING_X: f32 = 360.0;
const LIGHTING_Y: f32 = 580.0;
const LIGHTING_W: f32 = 510.0;
/// Where the preset buttons start, below the scene buttons.
const PRESET_LIST_Y: f32 = 165.0;
/// The scene picker's height: its buttons are in rows of four.
const PICKER_H: f32 = 150.0;

/// A camera place and lens to jump to.
#[derive(Clone, Copy)]
struct Preset {
    name: &'static str,
    eye: Vec3,
    target: Vec3,
    /// The distance in focus; 0 for the distance to `target`.
    focus: f32,
    f_stop: f32,
    focal_mm: f32,
    blades: f32,
    highlights: f32,
}

/// The scenes the test can show.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SceneKind {
    Cubes,
    Sponza,
    Chess,
    BistroExterior,
    BistroInterior,
    SanMiguel,
    Sibenik,
}

/// The scenes the Shift+F1 Scene menu loads, in its order. Showing one re-bakes the world probes
/// (see `show_scene`, which marks them dirty).
const SCENE_CHOICES: [(SceneKind, &str); 7] = [
    (SceneKind::Cubes, "Cubes"),
    (SceneKind::Sponza, "Sponza"),
    (SceneKind::Chess, "Chess set"),
    (SceneKind::BistroExterior, "Bistro exterior (test only)"),
    (SceneKind::BistroInterior, "Bistro interior (test only)"),
    (SceneKind::SanMiguel, "San Miguel courtyard (test only)"),
    (SceneKind::Sibenik, "Sibenik cathedral (test only)"),
];

// Each preset stands back from the cubes, looks at one, and focuses exactly on it (the focus is
// the distance from the eye to the target). The cubes are at 2.5 + 4k, on x = -1.5 for even k and
// +1.5 for odd k; they are large, so the cameras stand back to keep several in the frame.
const CUBE_PRESETS: [Preset; 6] = [
    Preset { name: "Portrait: 85 mm f/1.4", eye: Vec3::new(0.0, 1.5, 10.0), target: Vec3::new(1.5, 0.5, -6.5), focus: 0.0, f_stop: 1.4, focal_mm: 85.0, blades: 0.0, highlights: 2.0 },
    Preset { name: "Deep focus: 24 mm f/11", eye: Vec3::new(0.0, 1.5, 2.0), target: Vec3::new(0.0, 0.5, -15.0), focus: 0.0, f_stop: 11.0, focal_mm: 24.0, blades: 0.0, highlights: 2.0 },
    Preset { name: "Focus far: 135 mm f/2", eye: Vec3::new(0.0, 1.5, 10.0), target: Vec3::new(1.5, 0.5, -30.5), focus: 0.0, f_stop: 2.0, focal_mm: 135.0, blades: 0.0, highlights: 2.0 },
    Preset { name: "Close-up: 100 mm f/2.8", eye: Vec3::new(0.0, 1.5, 6.0), target: Vec3::new(1.5, 0.5, -6.5), focus: 0.0, f_stop: 2.8, focal_mm: 100.0, blades: 0.0, highlights: 2.0 },
    Preset { name: "Hexagon bokeh: 200 mm", eye: Vec3::new(0.0, 2.0, 10.0), target: Vec3::new(1.5, 2.0, -6.5), focus: 0.0, f_stop: 1.4, focal_mm: 200.0, blades: 6.0, highlights: 6.0 },
    Preset { name: "Low and long: 50 mm f/1.4", eye: Vec3::new(3.0, 0.4, 4.0), target: Vec3::new(-1.5, 0.5, -10.5), focus: 0.0, f_stop: 1.4, focal_mm: 50.0, blades: 0.0, highlights: 2.0 },
];

/// The names of the Sponza presets. The last has no place of its own: free flight keeps the camera and
/// lens as they are, for roaming the map (WASD, the right mouse button to look, Shift to go faster).
const SPONZA_NAMES: [&str; 7] = [
    "Nave: 35 mm f/2.8",
    "Urns: 85 mm f/1.4",
    "Deep focus: 24 mm f/11",
    "Lion wall: 135 mm f/2",
    "Hexagon bokeh: 135 mm",
    "Low angle: 50 mm f/1.8",
    "Free flight: roam the map",
];
/// Sponza's shadows: how far from the camera the sun's reach, how much ambient light is left (low
/// enough that shadows read), and the sun's place (its elevation and its angle around the atrium).
const SHADOW_DISTANCE: f32 = 45.0;
const SPONZA_AMBIENT: f32 = 0.3;
const SUN_ELEVATION: f32 = 1.0;
const SUN_AZIMUTH: f32 = 0.8;
/// The brightness of the sun and of each nave point light when they are on.
const SUN_INTENSITY: f32 = 3.0;
const POINT_INTENSITY: f32 = 4.0;
/// The Sun panel (Sponza), in the middle column above the lighting panel.
const SUN_PANEL_X: f32 = 360.0;
const SUN_PANEL_Y: f32 = 300.0;
const SUN_PANEL_W: f32 = 300.0;
const SUN_PANEL_H: f32 = 180.0;
/// Holding Shift multiplies the flying speed by this.
const SPRINT: f32 = 3.0;

pub struct StateDofTest {
    /// The full-scene test: Sponza and the chess set, lit and shadowed, with no depth of field.
    full: bool,
    ui: Option<GameUI>,
    /// The debug menu and inspector (Shift+F1).
    debug: Option<DebugTools>,
    back: Rc<Cell<bool>>,
    back_id: Option<ControlId>,
    dof_on: Rc<Cell<bool>>,
    focus: Rc<Cell<f32>>,
    f_stop: Rc<Cell<f32>>,
    focal: Rc<Cell<f32>>,
    blades: Rc<Cell<f32>>,
    highlights: Rc<Cell<f32>>,
    /// The preset a button asked for, applied on the next update.
    preset: Rc<Cell<Option<usize>>>,
    /// The scene a button asked for, switched to on the next update.
    switch_to: Rc<Cell<Option<SceneKind>>>,
    kind: SceneKind,
    /// The presets of the scene on show, and the buttons of each scene's presets.
    presets: Vec<Preset>,
    preset_buttons: Vec<(SceneKind, ControlId)>,
    /// The files' nodes, read once: the cubes, and Sponza the first time it is asked for.
    cube_nodes: Vec<RfMeshNode>,
    sponza_nodes: Option<Vec<RfMeshNode>>,
    chess_nodes: Option<Vec<RfMeshNode>>,
    bistro_exterior_nodes: Option<Vec<RfMeshNode>>,
    bistro_interior_nodes: Option<Vec<RfMeshNode>>,
    san_miguel_nodes: Option<Vec<RfMeshNode>>,
    sibenik_nodes: Option<Vec<RfMeshNode>>,
    /// The controls of the lit scenes (the lighting toggles and the sun's sliders): shown in every
    /// scene but the cubes.
    lit_controls: Vec<ControlId>,
    f_was_down: bool,
    /// Sponza's shadow quality (Q cycles it), and whether Q was down last frame.
    quality: RenderQuality,
    q_was_down: bool,
    /// Whether Sponza has its ambient light (E toggles it): off shows the lights and shadows alone.
    ambient_on: Rc<Cell<bool>>,
    e_was_down: bool,
    /// Whether the sun and the point lights are on (1 and 2 toggle them), and their nodes.
    sun_on: Rc<Cell<bool>>,
    points_on: Rc<Cell<bool>>,
    digit_was_down: [bool; 2],
    /// Whether the sun casts shadows (R toggles it; off by default while the sun's map is being debugged).
    sun_shadows: bool,
    r_was_down: bool,
    /// Whether the screen-space indirect light is on (H toggles it; GI=1 starts it on).
    gi_on: bool,
    /// The Global Illumination test: the full-scene test with the indirect light's own controls.
    gi_test: bool,
    /// The indirect light's intensity, set by the test's slider.
    gi_intensity: Rc<Cell<f32>>,
    h_was_down: bool,
    /// Frame timing for the console: frames and seconds since the last report.
    fps_frames: u32,
    fps_time: f32,
    /// Whether the indirect light also takes the world probes (P toggles it, as does its button).
    gi_probes: Rc<Cell<bool>>,
    p_was_down: bool,
    /// The probes are baked again before the next frame: the scene or its lights have changed.
    probes_dirty: bool,
    /// The baked probes of the scene, and whether they are applied (to the scene's ambient light
    /// and the indirect light post process) this frame.
    probe_grid: Option<ProbeGrid>,
    /// The HDR sky the probes' sky rays read (see [`PROBE_SKY_FOLDER`]).
    probe_sky: Option<SkyMap>,
    /// The same sky as a cube map, drawn behind the scene (it lights nothing).
    sky_environment: Option<Environment>,
    probes_applied: Option<bool>,
    /// The indirect light post process needs the probe grid uploaded.
    gi_upload_pending: bool,
    /// The lighting toggles as last seen: a change re-bakes the probes.
    lighting_seen: [bool; 3],
    /// The GPU, kept to upload the probes (set when the state enters).
    gfx: Option<Graphics>,
    /// The sun's pitch and yaw in degrees, set by the Sun panel's sliders.
    sun_pitch: Rc<Cell<f32>>,
    sun_yaw: Rc<Cell<f32>>,
    sun_node: Option<NodeId>,
    point_nodes: Vec<NodeId>,
    /// Enter prints the camera (see `print_camera`); the line is kept to show on screen, and Enter was down last frame.
    camera_note: Option<String>,
    enter_was_down: bool,
    /// Free flight is on: the last preset picked was free flight (it keeps the camera and the lens).
    free_flight: bool,
    scene: Option<SceneGraph>,
    renderer: Option<Renderer3d>,
    fly: Option<FlyCamera>,
    camera: Option<NodeId>,
    report: Option<String>,
}

impl StateDofTest {
    /// The full-scene test (see `full`): starts on Sponza, with the depth of field off.
    pub fn new_full() -> Self {
        Self { full: true, ..Self::new() }
    }

    /// The Global Illumination test: Sponza with the screen-space indirect light on, and a slider for
    /// its intensity (H turns it off and on).
    pub fn new_gi() -> Self {
        Self { full: true, gi_test: true, gi_on: true, ..Self::new() }
    }

    pub fn new() -> Self {
        Self {
            full: false,
            ui: None,
            debug: None,
            back: Rc::new(Cell::new(false)),
            back_id: None,
            // POST_DOF=0 starts with the depth of field off.
            dof_on: Rc::new(Cell::new(std::env::var("POST_DOF").map_or(true, |v| v != "0"))),
            // Focused on the second cube, wide open on a portrait lens: a shallow depth of field.
            focus: Rc::new(Cell::new(6.5)),
            f_stop: Rc::new(Cell::new(1.4)),
            focal: Rc::new(Cell::new(85.0)),
            blades: Rc::new(Cell::new(0.0)),
            highlights: Rc::new(Cell::new(2.0)),
            // DOF_PRESET=n starts on preset n (from 0).
            preset: Rc::new(Cell::new(std::env::var("DOF_PRESET").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&i| i < 7))),
            // DOF_SCENE=sponza starts on Sponza.
            switch_to: Rc::new(Cell::new(std::env::var("DOF_SCENE").ok().and_then(|v| match v.as_str() {
                "sponza" => Some(SceneKind::Sponza),
                "chess" => Some(SceneKind::Chess),
                "bistro-exterior" => Some(SceneKind::BistroExterior),
                "bistro-interior" => Some(SceneKind::BistroInterior),
                "san-miguel" => Some(SceneKind::SanMiguel),
                "sibenik" => Some(SceneKind::Sibenik),
                _ => None,
            }))),
            kind: SceneKind::Cubes,
            presets: Vec::new(),
            preset_buttons: Vec::new(),
            cube_nodes: Vec::new(),
            sponza_nodes: None,
            chess_nodes: None,
            bistro_exterior_nodes: None,
            bistro_interior_nodes: None,
            san_miguel_nodes: None,
            sibenik_nodes: None,
            lit_controls: Vec::new(),
            f_was_down: false,
            free_flight: false,
            camera_note: None,
            enter_was_down: false,
            // DOF_QUALITY=ultra, high, mid or low starts on that shadow quality.
            quality: RenderQuality {
                shadows: match std::env::var("DOF_QUALITY").unwrap_or_default().as_str() {
                    "ultra" => ShadowQuality::Ultra,
                    "high" => ShadowQuality::High,
                    "low" => ShadowQuality::Low,
                    _ => ShadowQuality::Mid,
                },
            },
            q_was_down: false,
            // DOF_AMBIENT=0 starts with the ambient light off.
            ambient_on: Rc::new(Cell::new(std::env::var("DOF_AMBIENT").map_or(true, |v| v != "0"))),
            e_was_down: false,
            // DOF_SUN=0 / DOF_POINTS=0 start with that light off (as the toggles do).
            sun_on: Rc::new(Cell::new(std::env::var("DOF_SUN").map_or(true, |v| v != "0"))),
            points_on: Rc::new(Cell::new(std::env::var("DOF_POINTS").map_or(true, |v| v != "0"))),
            digit_was_down: [false; 2],
            sun_shadows: false,
            r_was_down: false,
            gi_on: std::env::var("GI").is_ok(),
            gi_test: false,
            gi_intensity: Rc::new(Cell::new(0.15)),
            h_was_down: false,
            fps_frames: 0,
            fps_time: 0.0,
            gi_probes: Rc::new(Cell::new(false)),
            p_was_down: false,
            probes_dirty: false,
            probe_grid: None,
            probe_sky: None,
            sky_environment: None,
            probes_applied: None,
            gi_upload_pending: false,
            lighting_seen: [false; 3],
            gfx: None,
            // DOF_SUN_PITCH and DOF_SUN_YAW (degrees) start the sun elsewhere.
            sun_pitch: Rc::new(Cell::new(std::env::var("DOF_SUN_PITCH").ok().and_then(|v| v.parse().ok()).unwrap_or(SUN_ELEVATION.to_degrees()))),
            sun_yaw: Rc::new(Cell::new(std::env::var("DOF_SUN_YAW").ok().and_then(|v| v.parse().ok()).unwrap_or(SUN_AZIMUTH.to_degrees()))),
            sun_node: None,
            point_nodes: Vec::new(),
            scene: None,
            renderer: None,
            fly: None,
            camera: None,
            report: None,
        }
    }
}

/// The cubes along the way, a field of blocks behind them, the lights and the camera.
fn build_scene(nodes: &[rfmesh::RfMeshNode]) -> (SceneGraph, NodeId) {
    let mut scene = SceneGraph::new();
    let root = scene.add("Depth of field test", None).expect("root");
    let cube_nodes: Vec<rfmesh::RfMeshNode> = nodes.iter().filter(|n| n.name == "Cube").cloned().collect();
    for k in 0..CUBES {
        let distance = FIRST_DISTANCE + k as f32 * SPACING;
        let x = if k % 2 == 0 { -1.5 } else { 1.5 };
        let cell = scene.add(format!("Cube at {distance}"), Some(root)).expect("cube");
        if let Some(node) = scene.get_mut(cell) {
            node.transform = Transform::from_translation(Vec3::new(x, 0.0, -distance));
        }
        rfmesh::instantiate(&mut scene, cube_nodes.clone(), Some(cell));
    }
    // The background: a field of cubes of every size behind the row, placed by a fixed seed so
    // every run is the same. Real geometry, so each block blurs by its own distance.
    let mut seed = 0x2545_F491_u32;
    let mut random = move || {
        // xorshift32: a small, repeatable generator.
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32) / (u32::MAX as f32)
    };
    for k in 0..BACKGROUND_CUBES {
        let size = 0.3 + 3.2 * random() * random();
        let x = (random() - 0.5) * 2.0 * BACKGROUND_HALF_WIDTH;
        let z = -(BACKGROUND_NEAR + random() * (BACKGROUND_FAR - BACKGROUND_NEAR));
        // Most sit on the ground; some float higher, so the field has depth upwards too.
        let y = if random() < 0.7 { size * 0.5 - 0.5 } else { 1.0 + random() * 8.0 };
        let block = scene.add(format!("Background {k}"), Some(root)).expect("block");
        if let Some(node) = scene.get_mut(block) {
            let turn = nano_engine::glam::Quat::from_rotation_y(random() * std::f32::consts::TAU);
            node.transform = Transform { translation: Vec3::new(x, y, z), rotation: turn, scale: Vec3::splat(size) };
        }
        rfmesh::instantiate(&mut scene, cube_nodes.clone(), Some(block));
    }
    for (k, position) in [
        Vec3::new(-4.0, 5.0, -8.0),
        Vec3::new(4.0, 5.0, -28.0),
        Vec3::new(0.0, 8.0, -50.0),
        Vec3::new(-14.0, 10.0, -65.0),
        Vec3::new(14.0, 10.0, -70.0),
    ]
    .into_iter()
    .enumerate()
    {
        let light = scene.add(format!("Light {k}"), Some(root)).expect("light");
        if let Some(node) = scene.get_mut(light) {
            node.transform = Transform::from_translation(position);
            let mut point = LightComponent::point(Vec3::new(1.0, 0.95, 0.9), 20.0, 45.0);
            point.casts_shadows = false;
            node.add_component(point);
        }
    }
    // Small bright points far down the way, each lit hard by a light of its own: out of focus,
    // they show the shape of the aperture (bokeh).
    for k in 0..FAIRY_LIGHTS {
        let x = -6.0 + 12.0 * k as f32 / (FAIRY_LIGHTS - 1) as f32;
        let y = 2.5 + 0.8 * (k as f32 * 1.7).sin();
        let point = scene.add(format!("Fairy light {k}"), Some(root)).expect("point");
        if let Some(node) = scene.get_mut(point) {
            node.transform = Transform { translation: Vec3::new(x, y, -FAIRY_DISTANCE), rotation: Default::default(), scale: Vec3::splat(0.06) };
        }
        rfmesh::instantiate(&mut scene, cube_nodes.clone(), Some(point));
        let lamp = scene.add(format!("Fairy lamp {k}"), Some(root)).expect("lamp");
        if let Some(node) = scene.get_mut(lamp) {
            node.transform = Transform::from_translation(Vec3::new(x, y, -FAIRY_DISTANCE + 0.4));
            let mut light = LightComponent::point(Vec3::new(1.0, 0.85, 0.6), 60.0, 1.5);
            light.casts_shadows = false;
            node.add_component(light);
        }
    }
    let eye = Vec3::new(0.0, 1.5, 0.0);
    let camera = scene.add("Camera", None).expect("camera");
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform::from_translation(eye);
        node.add_component(CameraComponent::new(40.0, 0.1, 200.0));
    }
    scene.set_active_camera(Some(camera));
    (scene, camera)
}

/// The sun's transform for a pitch (height above the horizon) and yaw (angle around the atrium), in
/// degrees. A directional light shines along its node's -Z, so it looks from the sun at the atrium's
/// centre.
fn sun_transform(pitch_deg: f32, yaw_deg: f32) -> Transform {
    let (pitch, yaw) = (pitch_deg.to_radians(), yaw_deg.to_radians());
    let centre = Vec3::new(0.0, 2.0, 0.0);
    let toward_sun = Vec3::new(yaw.cos() * pitch.cos(), pitch.sin(), yaw.sin() * pitch.cos());
    Transform::from_matrix(nano_engine::glam::camera::rh::view::look_at_mat4(centre + toward_sun * 30.0, centre, Vec3::Y).inverse())
}

/// The chess set: the sun and two lights over the board, and presets framed around it. The board is
/// about 0.7 metres across.
fn build_chess(nodes: &[RfMeshNode]) -> (SceneGraph, NodeId, Vec<Preset>) {
    let mut scene = SceneGraph::new();
    let root = scene.add("Chess", None).expect("root");
    rfmesh::instantiate(&mut scene, nodes.to_vec(), Some(root));
    let sun = scene.add("Sun", Some(root)).expect("sun");
    if let Some(node) = scene.get_mut(sun) {
        node.transform = sun_transform(SUN_ELEVATION.to_degrees(), SUN_AZIMUTH.to_degrees());
        let mut light = LightComponent::directional(Vec3::new(1.0, 0.9, 0.75), SUN_INTENSITY);
        light.casts_shadows = true;
        node.add_component(light);
    }
    for (k, position) in [Vec3::new(-0.5, 0.6, 0.4), Vec3::new(0.5, 0.6, -0.4)].into_iter().enumerate() {
        let light = scene.add(format!("Light {k}"), Some(root)).expect("light");
        if let Some(node) = scene.get_mut(light) {
            node.transform = Transform::from_translation(position);
            node.add_component(LightComponent::point(Vec3::new(1.0, 0.92, 0.8), POINT_INTENSITY, 3.0));
        }
    }
    let centre = Vec3::new(0.0, 0.07, 0.0);
    let eye = centre + Vec3::new(0.0, 0.5, 1.8);
    let camera = scene.add("Camera", None).expect("camera");
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform::from_translation(eye);
        node.add_component(CameraComponent::new(40.0, 0.01, 20.0));
    }
    scene.set_active_camera(Some(camera));

    let at = |offset: Vec3| centre + offset;
    let presets = vec![
        Preset { name: CHESS_NAMES[0], eye: at(Vec3::new(0.0, 0.5, 1.8)), target: centre, focus: 0.0, f_stop: 2.8, focal_mm: 85.0, blades: 0.0, highlights: 2.0 },
        Preset { name: CHESS_NAMES[1], eye: at(Vec3::new(0.15, 0.25, 0.5)), target: at(Vec3::new(0.0, 0.07, 0.0)), focus: 0.0, f_stop: 2.0, focal_mm: 100.0, blades: 0.0, highlights: 2.0 },
        Preset { name: CHESS_NAMES[2], eye: at(Vec3::new(-0.2, 0.2, 1.2)), target: at(Vec3::new(-0.2, 0.05, 0.2)), focus: 0.0, f_stop: 2.0, focal_mm: 135.0, blades: 0.0, highlights: 2.0 },
        Preset { name: CHESS_NAMES[3], eye: at(Vec3::new(0.0, 0.9, 1.4)), target: centre, focus: 0.0, f_stop: 5.6, focal_mm: 35.0, blades: 0.0, highlights: 2.0 },
        Preset { name: CHESS_NAMES[4], eye: at(Vec3::new(0.0, 0.1, 1.2)), target: at(Vec3::new(0.0, 0.1, -0.4)), focus: 0.0, f_stop: 1.4, focal_mm: 135.0, blades: 6.0, highlights: 6.0 },
        Preset { name: CHESS_NAMES[5], eye: at(Vec3::new(0.6, 0.05, 0.5)), target: at(Vec3::new(0.0, 0.1, 0.0)), focus: 0.0, f_stop: 1.8, focal_mm: 50.0, blades: 0.0, highlights: 2.0 },
    ];
    (scene, camera, presets)
}

/// The names of the chess presets, and the last entry (free flight) like the other scenes.
const CHESS_NAMES: [&str; 6] = [
    "Board: 85 mm f/2.8",
    "Queens close: 100 mm f/2",
    "Pawns: 135 mm f/2",
    "Wide: 35 mm f/5.6",
    "Hexagon bokeh: 135 mm",
    "Low angle: 50 mm f/1.8",
];

/// Sponza: the imported atrium, the sun and a row of lights down its length (all casting shadows),
/// and the camera. Also returns the presets. The atrium is a fixed asset (metres,
/// floor at y = -1, the nave along x from about -11 to +10, the lion-head wall at the +x end), so the
/// places are absolute.
/// Adds the point lights of a converted scene's `lights.json` (written by tools/scene_convert): each
/// entry has a `position` (glTF space), a `color`, an `intensity` and a `range`. They cast shadows
/// like any point light (their cube maps are sized by the clusters, so small lamps stay cheap).
fn add_point_lights(scene: &mut SceneGraph, root: NodeId, path: &str) {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) => {
            println!("no lights for this scene ({path}): {error}");
            return;
        }
    };
    let list: Vec<nano_engine::serde_json::Value> = match nano_engine::serde_json::from_str(&text) {
        Ok(list) => list,
        Err(error) => {
            println!("could not read the lights in {path}: {error}");
            return;
        }
    };
    let triple = |v: &nano_engine::serde_json::Value| -> Vec3 {
        let a = v.as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect::<Vec<f32>>()).unwrap_or_default();
        Vec3::new(a.first().copied().unwrap_or(0.0), a.get(1).copied().unwrap_or(0.0), a.get(2).copied().unwrap_or(0.0))
    };
    for (k, light) in list.iter().enumerate() {
        let position = triple(&light["position"]);
        let color = triple(&light["color"]);
        let intensity = light["intensity"].as_f64().unwrap_or(1.0) as f32;
        let range = light["range"].as_f64().unwrap_or(10.0) as f32;
        // LAMP_RADIUS=x overrides every lamp's radius (for testing; 0 turns the soft shadows off).
        let radius = std::env::var("LAMP_RADIUS").ok().and_then(|v| v.parse().ok()).unwrap_or(light["radius"].as_f64().unwrap_or(0.0) as f32);
        let id = scene.add(format!("Lamp {k}"), Some(root)).expect("lamp");
        if let Some(node) = scene.get_mut(id) {
            node.transform = Transform::from_translation(position);
            let mut lamp = LightComponent::sphere(color, intensity, range, radius);
            // LAMP_SHADOWS=0 turns the lamps' shadows off (for timing).
            lamp.casts_shadows = std::env::var("LAMP_SHADOWS").map_or(true, |v| v != "0");
            node.add_component(lamp);
        }
    }
    println!("{} lamps from {path}", list.len());
}

/// A converted test scene (Bistro, San Miguel, Sibenik) with the same sun as Sponza and a camera at
/// `eye` looking at `target`. The scene's own emissive surfaces are not lights: the probes and the
/// sun light it. The fly camera moves it from there.
fn build_test_scene(nodes: &[RfMeshNode], name: &str, eye: Vec3, target: Vec3, lights: Option<&str>) -> (SceneGraph, NodeId, Vec<Preset>) {
    let mut scene = SceneGraph::new();
    let root = scene.add(name, None).expect("root");
    let ids = rfmesh::instantiate(&mut scene, nodes.to_vec(), Some(root)).unwrap_or_default();
    // The lamps' own fixtures (shades, bulbs) do not cast shadows: each lamp sits inside its fixture,
    // so the fixture would shadow the whole room. The glTF has no such flag, so they are found by name.
    if name == "Bistro interior" {
        for id in ids {
            let fixture = scene.get(id).is_some_and(|n| n.name.contains("Light") || n.name.contains("Lamp"));
            if fixture {
                scene.set_casts_shadows(id, false);
            }
        }
    }
    let sun = scene.add("Sun", Some(root)).expect("sun");
    if let Some(node) = scene.get_mut(sun) {
        let centre = Vec3::new(0.0, 2.0, 0.0);
        let toward_sun = Vec3::new(SUN_AZIMUTH.cos() * SUN_ELEVATION.cos(), SUN_ELEVATION.sin(), SUN_AZIMUTH.sin() * SUN_ELEVATION.cos());
        node.transform = Transform::from_matrix(nano_engine::glam::camera::rh::view::look_at_mat4(centre + toward_sun * 30.0, centre, Vec3::Y).inverse());
        let mut light = LightComponent::directional(Vec3::new(1.0, 0.9, 0.75), SUN_INTENSITY);
        light.casts_shadows = true;
        node.add_component(light);
    }
    if let Some(path) = lights {
        add_point_lights(&mut scene, root, path);
    }
    let camera = scene.add("Camera", None).expect("camera");
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform::from_translation(eye);
        node.add_component(CameraComponent::new(40.0, 0.1, 400.0));
    }
    scene.set_active_camera(Some(camera));
    let presets = vec![Preset { name: "Test view", eye, target, focus: 0.0, f_stop: 2.8, focal_mm: 35.0, blades: 0.0, highlights: 2.0 }];
    (scene, camera, presets)
}

fn build_sponza(nodes: &[RfMeshNode]) -> (SceneGraph, NodeId, Vec<Preset>) {
    let mut scene = SceneGraph::new();
    let root = scene.add("Sponza", None).expect("root");
    rfmesh::instantiate(&mut scene, nodes.to_vec(), Some(root));

    // The sun first (a shadow-casting light must be among the first eight lights): it shines in
    // through the open top of the atrium, at SUN_ELEVATION above the horizon.
    let sun = scene.add("Sun", Some(root)).expect("sun");
    if let Some(node) = scene.get_mut(sun) {
        let centre = Vec3::new(0.0, 2.0, 0.0);
        let toward_sun = Vec3::new(SUN_AZIMUTH.cos() * SUN_ELEVATION.cos(), SUN_ELEVATION.sin(), SUN_AZIMUTH.sin() * SUN_ELEVATION.cos());
        // A directional light shines along its node's -Z.
        node.transform = Transform::from_matrix(nano_engine::glam::camera::rh::view::look_at_mat4(centre + toward_sun * 30.0, centre, Vec3::Y).inverse());
        let mut light = LightComponent::directional(Vec3::new(1.0, 0.9, 0.75), SUN_INTENSITY);
        light.casts_shadows = true;
        node.add_component(light);
    }
    // Lights down the middle of the nave, at about half its height, each casting shadows.
    for k in 0..6 {
        let x = -11.0 + 21.0 * k as f32 / 5.0;
        let light = scene.add(format!("Light {k}"), Some(root)).expect("light");
        if let Some(node) = scene.get_mut(light) {
            node.transform = Transform::from_translation(Vec3::new(x, 4.5, 0.0));
            node.add_component(LightComponent::point(Vec3::new(1.0, 0.92, 0.8), POINT_INTENSITY, 16.0));
        }
    }

    let eye = Vec3::new(-10.0, 0.8, 0.0);
    let camera = scene.add("Camera", None).expect("camera");
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform::from_translation(eye);
        node.add_component(CameraComponent::new(40.0, 0.1, 200.0));
    }
    scene.set_active_camera(Some(camera));

    let lion = Vec3::new(9.0, 1.8, 0.0);
    let presets = vec![
        Preset { name: SPONZA_NAMES[0], eye, target: lion, focus: 0.0, f_stop: 2.8, focal_mm: 35.0, blades: 0.0, highlights: 2.0 },
        Preset { name: SPONZA_NAMES[1], eye: Vec3::new(-10.0, 0.8, 0.8), target: Vec3::new(-5.0, 0.3, 1.5), focus: 0.0, f_stop: 1.4, focal_mm: 85.0, blades: 0.0, highlights: 2.0 },
        Preset { name: SPONZA_NAMES[2], eye, target: lion, focus: 0.0, f_stop: 11.0, focal_mm: 24.0, blades: 0.0, highlights: 2.0 },
        Preset { name: SPONZA_NAMES[3], eye, target: lion, focus: 0.0, f_stop: 2.0, focal_mm: 135.0, blades: 0.0, highlights: 2.0 },
        Preset { name: SPONZA_NAMES[4], eye: Vec3::new(-10.0, 0.8, 0.5), target: Vec3::new(4.0, 1.0, 0.5), focus: 5.0, f_stop: 1.4, focal_mm: 135.0, blades: 6.0, highlights: 6.0 },
        Preset { name: SPONZA_NAMES[5], eye: Vec3::new(-9.0, -0.4, -1.5), target: Vec3::new(8.0, 0.4, 1.5), focus: 0.0, f_stop: 1.8, focal_mm: 50.0, blades: 0.0, highlights: 2.0 },
    ];
    (scene, camera, presets)
}

impl StateDofTest {
    /// The camera's place and view, the lens and the lights, as one line. The `DOF_EYE` and `DOF_LOOK`
    /// values in it start the test at this view (look is 10 units ahead of the eye).
    fn camera_line(&self) -> Option<String> {
        let fly = self.fly.as_ref()?;
        let eye = fly.position;
        let forward = fly.rotation() * Vec3::NEG_Z;
        let look = eye + forward * 10.0;
        let state = |on: bool| if on { "1" } else { "0" };
        Some(format!(
            "DOF_EYE=\"{:.2},{:.2},{:.2}\" DOF_LOOK=\"{:.2},{:.2},{:.2}\"
forward {:.2},{:.2},{:.2}   lens {:.0} mm f/{:.1}  focus {:.1}  blades {:.0}
scene {}  ambient {} sun {} points {}  shadows {}\nsun pitch {:.0} yaw {:.0}",
            eye.x, eye.y, eye.z, look.x, look.y, look.z, forward.x, forward.y, forward.z,
            self.focal.get(), self.f_stop.get(), self.focus.get(), self.blades.get().round(),
            match self.kind {
                SceneKind::Cubes => "cubes",
                SceneKind::Sponza => "sponza",
                SceneKind::Chess => "chess",
                SceneKind::BistroExterior => "bistro exterior",
                SceneKind::BistroInterior => "bistro interior",
                SceneKind::SanMiguel => "san miguel",
                SceneKind::Sibenik => "sibenik",
            },
            state(self.ambient_on.get()), state(self.sun_on.get()), state(self.points_on.get()),
            self.quality.shadows.name(),
            self.sun_pitch.get(), self.sun_yaw.get()
        ))
    }

    /// The full-scene test's update: the camera flies, and the scene's own lights and shadows are
    /// all there is. Nothing else changes them. Escape leaves the test.
    fn update_full(&mut self, ctx: &mut StateContext, input: &Input) {
        if input.key_down(KeyCode::Escape) {
            ctx.pop();
            return;
        }
        // The picker's layout and hover (it is the only control).
        if let Some(ui) = &mut self.ui {
            ui.update(input);
        }
        if let Some(kind) = self.switch_to.take() {
            if kind != self.kind || self.scene.is_none() {
                self.show_scene(kind);
            }
        }
        if let (Some(scene), Some(camera)) = (&mut self.scene, self.camera) {
            if let Some(node) = scene.get_mut(camera) {
                if let Some(fly) = &mut self.fly {
                    let speed = if input.key_down(KeyCode::ShiftLeft) || input.key_down(KeyCode::ShiftRight) { FLY_SPEED * SPRINT } else { FLY_SPEED };
                    fly.update(input, input.delta_time(), speed);
                    node.transform = Transform { translation: fly.position, rotation: fly.rotation(), scale: Vec3::ONE };
                }
            }
            if let Some(debug) = &mut self.debug {
                debug.update(input, scene);
            }
            scene.update(input.delta_time());
        }
    }

    /// Shows `kind`: builds its scene (reading Sponza's files the first time), puts the camera where
    /// the scene starts it, and shows that scene's preset buttons.
    fn show_scene(&mut self, kind: SceneKind) {
        let (scene, camera, presets) = match kind {
            SceneKind::Cubes => {
                let (scene, camera) = build_scene(&self.cube_nodes);
                (scene, camera, CUBE_PRESETS.to_vec())
            }
            SceneKind::Chess => {
                if self.chess_nodes.is_none() {
                    match gltf_import::load(CHESS_PATH) {
                        Ok(nodes) => self.chess_nodes = Some(nodes),
                        Err(error) => {
                            self.report = Some(format!("could not load the chess set: {error}"));
                            return;
                        }
                    }
                }
                build_chess(self.chess_nodes.as_ref().expect("read above"))
            }
            SceneKind::Sponza => {
                if self.sponza_nodes.is_none() {
                    match gltf_import::load(SPONZA_PATH) {
                        Ok(nodes) => self.sponza_nodes = Some(nodes),
                        Err(error) => {
                            self.report = Some(format!("could not load Sponza: {error}"));
                            return;
                        }
                    }
                }
                build_sponza(self.sponza_nodes.as_ref().expect("read above"))
            }
            SceneKind::BistroExterior | SceneKind::BistroInterior => {
                let exterior = kind == SceneKind::BistroExterior;
                let (slot, path) = if exterior { (&mut self.bistro_exterior_nodes, BISTRO_EXTERIOR_PATH) } else { (&mut self.bistro_interior_nodes, BISTRO_INTERIOR_PATH) };
                if slot.is_none() {
                    match gltf_import::load(path) {
                        Ok(nodes) => *slot = Some(nodes),
                        Err(error) => {
                            self.report = Some(format!("could not load Bistro: {error}"));
                            return;
                        }
                    }
                }
                // The interior's camera stands by its first lamp (converted to glTF space: see lights.json).
                let (eye, target) = if exterior {
                    (Vec3::new(0.0, 1.7, 0.0), Vec3::new(0.0, 1.7, -10.0))
                } else {
                    (Vec3::new(9.0, 1.6, -9.4), Vec3::new(9.0, 1.6, -17.4))
                };
                let lights = (!exterior).then_some(BISTRO_INTERIOR_LIGHTS);
                build_test_scene(slot.as_ref().expect("read above"), if exterior { "Bistro exterior" } else { "Bistro interior" }, eye, target, lights)
            }
            SceneKind::SanMiguel => {
                if self.san_miguel_nodes.is_none() {
                    match gltf_import::load(SAN_MIGUEL_PATH) {
                        Ok(nodes) => self.san_miguel_nodes = Some(nodes),
                        Err(error) => {
                            self.report = Some(format!("could not load San Miguel: {error}"));
                            return;
                        }
                    }
                }
                // pbrt's camera (z up) in glTF space: (x, z, -y). The scene's own lights are not
                // positional (its only area lights have no shape), so only the sun lights it.
                build_test_scene(
                    self.san_miguel_nodes.as_ref().expect("read above"),
                    "San Miguel courtyard",
                    Vec3::new(22.87, 1.95, 12.93),
                    Vec3::new(22.21, 2.05, 12.18),
                    None,
                )
            }
            SceneKind::Sibenik => {
                if self.sibenik_nodes.is_none() {
                    match gltf_import::load(SIBENIK_PATH) {
                        Ok(nodes) => self.sibenik_nodes = Some(nodes),
                        Err(error) => {
                            self.report = Some(format!("could not load Sibenik: {error}"));
                            return;
                        }
                    }
                }
                // pbrt's camera (z up) in glTF space: (x, z, -y), from sibenik-igi.pbrt's LookAt.
                build_test_scene(
                    self.sibenik_nodes.as_ref().expect("read above"),
                    "Sibenik cathedral",
                    Vec3::new(10.0, 7.0, 0.0),
                    Vec3::new(0.0, 4.0, 0.0),
                    Some(SIBENIK_LIGHTS),
                )
            }
        };
        self.report = None;
        self.sun_node = None;
        self.point_nodes.clear();
        for id in scene.nodes_in_order() {
            let Some(node) = scene.get(id) else { continue };
            if node.name == "Sun" {
                self.sun_node = Some(id);
            } else if node.name.starts_with("Light ") {
                self.point_nodes.push(id);
            }
        }
        if let Some(node) = scene.get(camera) {
            // Cubes starts looking down the row; Sponza looks down the nave (its first preset).
            let target = match kind {
                SceneKind::Cubes => Vec3::new(0.0, 0.5, -20.0),
                _ => presets[0].target,
            };
            let mut eye = node.transform.translation;
            let mut target = target;
            // DOF_EYE="x,y,z" and DOF_LOOK="x,y,z" place the camera by hand (for finding views).
            let vector = |name: &str| {
                let text = std::env::var(name).ok()?;
                let v: Vec<f32> = text.split(',').filter_map(|p| p.trim().parse().ok()).collect();
                (v.len() == 3).then(|| Vec3::new(v[0], v[1], v[2]))
            };
            if let (Some(e), Some(t)) = (vector("DOF_EYE"), vector("DOF_LOOK")) {
                eye = e;
                target = t;
            }
            self.fly = Some(FlyCamera::look_at(eye, target));
        }
        self.camera = Some(camera);
        self.scene = Some(scene);
        self.probes_dirty = true;
        self.presets = presets;
        self.kind = kind;
        // Only this scene's preset buttons show.
        if let Some(ui) = &mut self.ui {
            for (button_kind, id) in &self.preset_buttons {
                let visible = *button_kind == kind;
                ui.with_control(*id, |c| c.set_visible(visible));
            }
            for id in &self.lit_controls {
                let visible = kind != SceneKind::Cubes;
                ui.with_control(*id, |c| c.set_visible(visible));
            }
        }
    }
}

impl AppState for StateDofTest {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        self.gfx = Some(ctx.graphics().clone());
        if self.sky_environment.is_none() {
            match Environment::load(ctx.graphics(), PROBE_SKY_FOLDER) {
                Ok(env) => self.sky_environment = Some(env),
                Err(error) => println!("sky: could not load the sky ({error})"),
            }
        }
        if self.probe_sky.is_none() {
            match SkyMap::load(std::path::Path::new(PROBE_SKY_FOLDER)) {
                Ok(sky) => self.probe_sky = Some(sky),
                Err(error) => println!("world probes: no sky for the sky rays ({error})"),
            }
        }
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        let theme = ctx.theme();
        let height = theme.metrics().button_height;
        self.back_id = if self.full { None } else { Some(back_button(&mut ui, &*theme, &self.back)) };

        if !self.full {
            // One slider per lens setting, each bound to its value (so a preset moves it too); the
            // first three by ratio (their useful ranges span several orders).
            ui.add(
                ISlider::new("Focus distance", 0.5, 150.0, self.focus.get())
                    .logarithmic()
                    .decimals(1)
                    .at(PANEL_X + 20.0, PANEL_Y + 120.0)
                    .sized(320.0, 48.0)
                    .bound(self.focus.clone()),
            );
            ui.add(
                ISlider::new("Aperture (f-stop)", 1.4, 22.0, self.f_stop.get())
                    .logarithmic()
                    .decimals(1)
                    .at(PANEL_X + 20.0, PANEL_Y + 182.0)
                    .sized(320.0, 48.0)
                    .bound(self.f_stop.clone()),
            );
            ui.add(
                ISlider::new("Focal length", 24.0, 200.0, self.focal.get())
                    .logarithmic()
                    .decimals(0)
                    .suffix(" mm")
                    .at(PANEL_X + 20.0, PANEL_Y + 244.0)
                    .sized(320.0, 48.0)
                    .bound(self.focal.clone()),
            );
            ui.add(
                ISlider::new("Aperture blades (0: round)", 0.0, 9.0, self.blades.get())
                    .decimals(0)
                    .at(PANEL_X + 20.0, PANEL_Y + 306.0)
                    .sized(320.0, 48.0)
                    .bound(self.blades.clone()),
            );
            ui.add(
                ISlider::new("Bokeh highlights", 0.0, 8.0, self.highlights.get())
                    .decimals(1)
                    .at(PANEL_X + 20.0, PANEL_Y + 368.0)
                    .sized(320.0, 48.0)
                    .bound(self.highlights.clone()),
            );
            let dof = self.dof_on.clone();
            ui.add(
                IButton::new("Toggle depth of field")
                    .at(PANEL_X + 20.0, PANEL_Y + 430.0)
                    .sized(320.0, height)
                    .on_click(move || dof.set(!dof.get())),
            );
        }
        // The scene buttons, side by side at the top of the presets panel.
        {
            let full = self.full;
        // Every test scene, in rows of four (the GI test has no cubes).
        let scenes = [
            ("Cubes", SceneKind::Cubes),
            ("Sponza", SceneKind::Sponza),
            ("Chess", SceneKind::Chess),
            ("Bistro E", SceneKind::BistroExterior),
            ("Bistro I", SceneKind::BistroInterior),
            ("San M.", SceneKind::SanMiguel),
            ("Sibenik", SceneKind::Sibenik),
        ];
        for (i, (label, kind)) in scenes
            .into_iter()
            .filter(|(_, k)| !full || *k != SceneKind::Cubes)
            .enumerate()
        {
                let chosen = self.switch_to.clone();
                let (col, row) = ((i % 4) as f32, (i / 4) as f32);
                ui.add(
                    IButton::new(label)
                        .at(PRESETS_X + 12.0 + col * 70.0, PRESETS_Y + 46.0 + row * (height + 6.0))
                        .sized(64.0, height)
                        .on_click(move || chosen.set(Some(kind))),
                );
            }
        }
        if !self.full {
            // The presets: one button each, for each scene (only the scene on show's are visible).
            let test_view = vec!["Test view"];
            let names: [(SceneKind, Vec<&'static str>); 7] = [
                (SceneKind::Cubes, CUBE_PRESETS.iter().map(|p| p.name).collect()),
                (SceneKind::Sponza, SPONZA_NAMES.to_vec()),
                (SceneKind::Chess, CHESS_NAMES.to_vec()),
                (SceneKind::BistroExterior, test_view.clone()),
                (SceneKind::BistroInterior, test_view.clone()),
                (SceneKind::SanMiguel, test_view.clone()),
                (SceneKind::Sibenik, test_view),
            ];
            for (kind, names) in names {
                for (i, name) in names.into_iter().enumerate() {
                    let chosen = self.preset.clone();
                    let id = ui.add(
                        IButton::new(name)
                            .at(PRESETS_X + 20.0, PRESETS_Y + PRESET_LIST_Y + i as f32 * (height + 8.0))
                            .sized(PRESETS_W - 40.0, height)
                            .on_click(move || chosen.set(Some(i))),
                    );
                    self.preset_buttons.push((kind, id));
                }
            }
            // The Sun panel's sliders (Sponza): the sun's pitch and yaw, in degrees.
            let pitch = ISlider::new("Pitch (height above horizon)", 5.0, 85.0, self.sun_pitch.get())
                .decimals(0)
                .suffix(" deg")
                .at(SUN_PANEL_X + 14.0, SUN_PANEL_Y + 40.0)
                .sized(272.0, 48.0)
                .bound(self.sun_pitch.clone());
            let id = ui.add(pitch);
            self.lit_controls.push(id);
            let yaw = ISlider::new("Yaw (around the atrium)", 0.0, 360.0, self.sun_yaw.get())
                .decimals(0)
                .suffix(" deg")
                .at(SUN_PANEL_X + 14.0, SUN_PANEL_Y + 110.0)
                .sized(272.0, 48.0)
                .bound(self.sun_yaw.clone());
            let id = ui.add(yaw);
            self.lit_controls.push(id);

            // The lighting toggles (Sponza): ambient, sun and point lights, side by side in a panel at the
            // bottom centre. Each is also a key.
            let switches: [(&str, Rc<Cell<bool>>); 3] = [
                ("Ambient (E)", self.ambient_on.clone()),
                ("Sun (1)", self.sun_on.clone()),
                ("Point lights (2)", self.points_on.clone()),
            ];
            for (i, (label, switch)) in switches.into_iter().enumerate() {
                let id = ui.add(
                    IButton::new(label)
                        .at(LIGHTING_X + 14.0 + i as f32 * 166.0, LIGHTING_Y + 34.0)
                        .sized(158.0, height)
                        .on_click(move || switch.set(!switch.get())),
                );
                self.lit_controls.push(id);
            }
        }
        if self.gi_test {
            ui.add(
                ISlider::new("Indirect light intensity", 0.0, 1.0, self.gi_intensity.get())
                    .decimals(2)
                    .at(PRESETS_X, PRESETS_Y + 130.0)
                    .sized(PRESETS_W, 48.0)
                    .bound(self.gi_intensity.clone()),
            );
            let probes = self.gi_probes.clone();
            let id = ui.add(
                IButton::new("World probes (P)")
                    .at(PRESETS_X, PRESETS_Y + 190.0)
                    .sized(PRESETS_W, 40.0)
                    .on_click(move || probes.set(!probes.get())),
            );
            self.lit_controls.push(id);
        }
        self.ui = Some(ui);
        let names: Vec<&str> = SCENE_CHOICES.iter().map(|(_, name)| *name).collect();
        self.debug = Some(DebugTools::with_scenes(ctx.theme(), DESIGN, RendererChoice { shadow: self.quality.shadows, deferred: std::env::var("DOF_DEFERRED").is_ok_and(|v| v != "0") }, &names));

        match rfmesh::load(std::path::Path::new(SCENE_PATH)) {
            Ok(nodes) => {
                self.cube_nodes = nodes.into_iter().filter(|n| n.name == "Cube").collect();
                // Cubes always loads (its own files are small); Sponza is read when asked for.
                self.show_scene(if self.full { SceneKind::Sponza } else { SceneKind::Cubes });
            }
            Err(error) => self.report = Some(format!("could not load the test scene: {error}")),
        }
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        // The frame rate, printed every two seconds (for measuring a scene).
        self.fps_frames += 1;
        self.fps_time += input.delta_time();
        if self.fps_time >= 2.0 {
            println!("[fps] {:.1} fps, {:.2} ms per frame, scene {:?}", self.fps_frames as f32 / self.fps_time, self.fps_time * 1000.0 / self.fps_frames as f32, self.kind == SceneKind::BistroInterior);
            self.fps_frames = 0;
            self.fps_time = 0.0;
        }
        // The Shift+F1 Scene menu asked for a scene: load it (show_scene marks the probes dirty, so
        // they are re-baked for the new scene before the next frame).
        if let Some(index) = self.debug.as_mut().and_then(|debug| debug.take_scene_request()) {
            let (kind, _) = SCENE_CHOICES[index];
            self.show_scene(kind);
            if let Some(debug) = &mut self.debug {
                debug.set_current_scene(Some(index));
            }
        }
        // The lights decide the probes' light: a change re-bakes them.
        let lighting = [self.ambient_on.get(), self.sun_on.get(), self.points_on.get()];
        if lighting != self.lighting_seen {
            self.lighting_seen = lighting;
            self.probes_dirty = true;
        }
        // H turns the screen-space indirect light on and off, once per press.
        let h_down = input.key_down(KeyCode::KeyH);
        if h_down && !self.h_was_down {
            self.gi_on = !self.gi_on;
        }
        self.h_was_down = h_down;
        // P turns the world probes' light on and off, once per press.
        let p_down = input.key_down(KeyCode::KeyP);
        if p_down && !self.p_was_down {
            self.gi_probes.set(!self.gi_probes.get());
        }
        self.p_was_down = p_down;
        if self.full {
            self.update_full(ctx, input);
            return;
        }
        if let (Some(ui), Some(id)) = (&mut self.ui, self.back_id) {
            ui.update(input);
            place_back(ui, id);
        }
        let f_down = input.key_down(KeyCode::KeyF);
        if f_down && !self.f_was_down {
            self.dof_on.set(!self.dof_on.get());
        }
        self.f_was_down = f_down;
        let q_down = input.key_down(KeyCode::KeyQ);
        if q_down && !self.q_was_down {
            self.quality.shadows = self.quality.shadows.next();
            if let Some(debug) = &mut self.debug {
                debug.set_shadow_quality(self.quality.shadows);
            }
        }
        self.q_was_down = q_down;
        let e_down = input.key_down(KeyCode::KeyE);
        if e_down && !self.e_was_down {
            self.ambient_on.set(!self.ambient_on.get());
        }
        self.e_was_down = e_down;
        let r_down = input.key_down(KeyCode::KeyR);
        if r_down && !self.r_was_down {
            self.sun_shadows = !self.sun_shadows;
        }
        self.r_was_down = r_down;
        // Enter prints where the camera is, for describing a view.
        let enter_down = input.key_down(KeyCode::Enter) || input.key_down(KeyCode::NumpadEnter);
        if enter_down && !self.enter_was_down {
            self.camera_note = self.camera_line();
            if let Some(line) = &self.camera_note {
                eprintln!("[dof test] camera: {}", line.replace("\n", "  |  "));
            }
        }
        self.enter_was_down = enter_down;
        for (i, (key, switch)) in [(KeyCode::Digit1, &self.sun_on), (KeyCode::Digit2, &self.points_on)].into_iter().enumerate() {
            let down = input.key_down(key);
            if down && !self.digit_was_down[i] {
                switch.set(!switch.get());
            }
            self.digit_was_down[i] = down;
        }

        // A scene switch, from the buttons.
        if let Some(kind) = self.switch_to.take() {
            if kind != self.kind || self.scene.is_none() {
                self.show_scene(kind);
            }
        }

        // A preset: the camera's place and the lens, at once (the sliders follow the values).
        if let Some(i) = self.preset.take() {
            if i >= self.presets.len() {
                // Free flight: nothing moves or changes. The camera and lens stay as they are.
                self.free_flight = true;
            } else {
                self.free_flight = false;
                let preset = &self.presets[i];
                self.fly = Some(FlyCamera::look_at(preset.eye, preset.target));
                // Focused exactly on what it looks at (unless the preset sets its own focus).
                self.focus.set(if preset.focus > 0.0 { preset.focus } else { (preset.target - preset.eye).length() });
                self.f_stop.set(preset.f_stop);
                self.focal.set(preset.focal_mm);
                self.blades.set(preset.blades);
                self.highlights.set(preset.highlights);
                self.dof_on.set(true);
            }
        }

        if let (Some(scene), Some(camera)) = (&mut self.scene, self.camera) {
            if let Some(node) = scene.get_mut(camera) {
                if let Some(fly) = &mut self.fly {
                    let speed = if input.key_down(KeyCode::ShiftLeft) || input.key_down(KeyCode::ShiftRight) { FLY_SPEED * SPRINT } else { FLY_SPEED };
                    fly.update(input, input.delta_time(), speed);
                    node.transform = Transform { translation: fly.position, rotation: fly.rotation(), scale: Vec3::ONE };
                }
                // The lens, from the panel.
                if let Some(lens) = node.camera_mut() {
                    lens.focus_distance = self.focus.get();
                    lens.f_stop = self.f_stop.get();
                    lens.set_focal_length_mm(self.focal.get());
                    lens.aperture_blades = self.blades.get().round() as u32;
                }
            }
            // The sun follows the Sun panel's pitch and yaw.
            if let Some(sun) = self.sun_node {
                if let Some(node) = scene.get_mut(sun) {
                    node.transform = sun_transform(self.sun_pitch.get(), self.sun_yaw.get());
                }
            }
            // The sun and the point lights, on or off: an off light has no brightness and casts no shadow.
            let (sun_on, points_on) = (self.sun_on.get(), self.points_on.get());
            let sun_shadows = self.sun_shadows;
            let switches = self.sun_node.map(|id| (id, sun_on, SUN_INTENSITY, sun_shadows)).into_iter().chain(self.point_nodes.iter().map(|&id| (id, points_on, POINT_INTENSITY, true)));
            for (id, on, intensity, shadows) in switches {
                if let Some(light) = scene.get_mut(id).and_then(|node| node.light_mut()) {
                    light.intensity = if on { intensity } else { 0.0 };
                    light.casts_shadows = on && shadows;
                }
            }
            if let Some(debug) = &mut self.debug {
                debug.update(input, scene);
            }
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
        if self.probes_dirty {
            self.probes_dirty = false;
            let started = std::time::Instant::now();
            let sky = self.probe_sky.as_ref();
            self.probe_grid = self.scene.as_ref().and_then(|scene| ProbeGrid::bake(scene, &BakeOptions::default(), sky));
            match &self.probe_grid {
                Some(grid) => println!("world probes: {} baked in {:.0} ms ({})", grid.count(), started.elapsed().as_secs_f32() * 1000.0, grid.summary()),
                None => println!("world probes: none (the scene draws nothing)"),
            }
            self.probes_applied = None;
            self.gi_upload_pending = true;
        }
        if let Some(renderer) = &mut self.renderer {
            let want = self.gi_probes.get() && self.probe_grid.is_some();
            if self.probes_applied != Some(want) {
                if let Err(e) = renderer.set_world_probes(if want { self.probe_grid.as_ref() } else { None }) {
                    self.report = Some(format!("world probes could not be uploaded: {e}"));
                }
                self.probes_applied = Some(want);
            }
        }
        if self.renderer.is_none() {
            match Renderer3d::new(frame) {
                Ok(renderer) => self.renderer = Some(renderer),
                Err(error) => self.report = Some(format!("Renderer could not be created: {error}")),
            }
            return;
        }
        // The renderer settings chosen in the debug tools (the Renderer window), applied every frame.
        let choice = self.debug.as_ref().map(|debug| debug.renderer_choice());
        let Some(renderer) = &mut self.renderer else { return };
        renderer.set_quality(RenderQuality { shadows: choice.map_or(self.quality.shadows, |c| c.shadow) });
        renderer.set_deferred(choice.is_some_and(|c| c.deferred));
        // The deferred renderer's G-buffer (it does nothing when forward is in use). Drawn for every
        // scene, so the renderer can switch at any time.
        if let Some(scene) = &self.scene {
            let (width, height) = frame.size();
            let aspect = width as f32 / height.max(1) as f32;
            if let Err(error) = renderer.render_gbuffer(frame, scene, aspect) {
                eprintln!("[dof test] the G-buffer could not be drawn: {error}");
            }
        }
        // Sponza's shadows, before the frame's own passes: the point lights' cube maps, and the
        // sun's cascades fitted to what the camera sees.
        if self.kind == SceneKind::Cubes {
            return;
        }
        let Some(scene) = &self.scene else { return };
        match renderer.begin_shadows(frame) {
            Ok(mut shadows) => {
                scene.render_shadows(&mut shadows);
                shadows.finish();
            }
            Err(error) => eprintln!("[dof test] point light shadows could not be drawn: {error}"),
        }
        if let (Some(fly), Some(camera)) = (&self.fly, self.camera.and_then(|id| scene.get(id)).and_then(|node| node.camera())) {
            let (width, height) = frame.size();
            let view = ShadowView {
                position: fly.position,
                forward: fly.rotation() * Vec3::NEG_Z,
                fov_y: camera.fov_y,
                aspect: width as f32 / height.max(1) as f32,
                distance: SHADOW_DISTANCE,
            };
            if let Err(error) = renderer.update_directional_shadows(frame, scene, &view, false) {
                eprintln!("[dof test] the sun's shadows could not be drawn: {error}");
            }
        }
    }

    fn on_post(&mut self, post: &mut PostStack) {
        // Only the depth of field in this test.
        if let Some(bloom) = post.get_mut::<Bloom>() {
            bloom.set_enabled(false);
        }
        if let Some(motion) = post.get_mut::<MotionBlur>() {
            motion.set_enabled(false);
        }
        let camera = self.camera.and_then(|id| self.scene.as_ref()?.get(id)?.camera().copied());
        if let Some(gi) = post.get_mut::<GlobalIllumination>() {
            if self.gi_upload_pending {
                self.gi_upload_pending = false;
                if let (Some(grid), Some(gfx)) = (&self.probe_grid, &self.gfx) {
                    if let Err(e) = gi.set_probes(gfx, grid) {
                        self.report = Some(format!("world probes could not be uploaded: {e}"));
                    }
                }
            }
            gi.set_enabled(self.gi_on);
            gi.use_probes = self.gi_probes.get();
            if self.gi_test {
                gi.intensity = self.gi_intensity.get();
            }
            if let Some(node) = self.camera.and_then(|id| self.scene.as_ref()?.get(id)) {
                if let Some(lens) = node.camera() {
                    gi.set_camera(node.world(), lens.fov_y, lens.near, lens.far);
                }
            }
        }
        if let Some(dof) = post.get_mut::<DepthOfField>() {
            dof.set_enabled(self.dof_on.get() && !self.full);
            if let Some(camera) = camera {
                dof.set_camera(&camera);
            }
            dof.highlight_boost = self.highlights.get();
        }
    }

    fn on_render(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        let mut drew = false;
        let kind = self.kind;
        // The full-scene test adds no ambient light: only the scene's own lights light it.
        let ambient = if self.full || !self.ambient_on.get() { 0.0 } else { SPONZA_AMBIENT };
        if let (Some(scene), Some(renderer)) = (&mut self.scene, &mut self.renderer) {
            let aspect = sd.width() / sd.height();
            let mut frame = renderer.begin(sd);
            if kind != SceneKind::Cubes {
                frame.set_ambient(ambient);
            }
            if !scene.render(&mut frame, aspect) {
                eprintln!("[dof test] the scene has no camera");
            }
            // The sky behind the scene, from the HDR environment. It does not light the meshes.
            if let Some(sky) = &self.sky_environment {
                if let Err(error) = frame.show_sky(sky).and_then(|_| frame.draw_sky()) {
                    self.report = Some(format!("sky could not be drawn: {error}"));
                }
            }
            // Glass (transmission) over the opaque surfaces, after the sky.
            if let Err(error) = frame.draw_glass() {
                self.report = Some(format!("glass could not be drawn: {error}"));
            }
            drew = true;
        }
        if drew {
            sd.begin();
        }
    }

    fn on_overlay(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        if self.full {
            if self.gi_test {
                if let Some(font) = theme.font(FontRole::Title) {
                    sd.draw_text(font, "Global Illumination Test", 40.0, 30.0, theme.color(ThemeColor::Text));
                }
                if let Some(font) = theme.font(FontRole::Body) {
                    sd.draw_text(font, "Screen-space indirect light: H toggles it, the slider sets its strength.", 40.0, 70.0, theme.color(ThemeColor::TextDim));
                }
            }
            // Only the scene picker: the scenes light and shadow themselves.
            let picker = Rect::new(PRESETS_X, PRESETS_Y, PRESETS_W, PICKER_H);
            sd.draw_rect(picker, theme.color(ThemeColor::Border));
            sd.draw_rect(picker.inset(2.0), theme.color(ThemeColor::Surface));
            if let Some(font) = theme.font(FontRole::Title) {
                sd.draw_text(font, "Scene", PRESETS_X + 20.0, PRESETS_Y + 18.0, theme.color(ThemeColor::Text));
            }
            if let Some(ui) = &mut self.ui {
                ui.render(sd);
            }
            if let Some(debug) = &mut self.debug {
                debug.render(sd);
            }
            return;
        }
        if let Some(font) = theme.font(FontRole::Title) {
            let title = if self.full { "Full Scene Test" } else { "Depth Of Field Test" };
            sd.draw_text(font, title, 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            let first = match self.kind {
                SceneKind::Cubes => format!(
                    "{CUBES} cubes from {FIRST_DISTANCE} to {:.1} units away; behind them a field of {BACKGROUND_CUBES} blocks, {BACKGROUND_NEAR} to {BACKGROUND_FAR} away.",
                    FIRST_DISTANCE + (CUBES - 1) as f32 * SPACING
                ),
                SceneKind::Sponza => "Crytek Sponza, imported from glTF (local test asset, see assets/sponza/LICENSE-NOTE.txt).".to_string(),
                SceneKind::Chess => "A Beautiful Game, a chess set (CC BY 4.0: MaterialX Project / ASWF, Ed Mackey; see assets/chess/LICENSE-NOTE.txt).".to_string(),
                SceneKind::BistroExterior => "Amazon Lumberyard Bistro, exterior (CC BY 4.0, NVIDIA ORCA; private testing only).".to_string(),
                SceneKind::BistroInterior => "Amazon Lumberyard Bistro, interior (CC BY 4.0, NVIDIA ORCA; private testing only).".to_string(),
                SceneKind::SanMiguel => "San Miguel courtyard, from the pbrt scene by Guillermo M. Leal Llaguno (no licence stated; private testing only). Foliage instances left out.".to_string(),
                SceneKind::Sibenik => "Sibenik cathedral, from the pbrt-v2 scenes (Marko Dabrovic; private testing only).".to_string(),
            };
            let lines = [
                first,
                if self.full { "Lit and shadowed: the sun, the point lights and the shadow quality, as in the scenes.".to_string() } else { "The lens is set on the camera; the depth of field reads it each frame.".to_string() },
                "Controls: WASD to move, hold the right mouse button and move to look, F toggles the effect, R the sun's shadows, Enter prints the camera.".to_string(),
            ];
            let mut y = 80.0;
            for line in &lines {
                sd.draw_text(font, line, 40.0, y, theme.color(ThemeColor::Text));
                y += 26.0;
            }
            if let Some(note) = &self.camera_note {
                // The camera lines from Enter, in the free space at the top centre.
                for (i, line) in note.lines().enumerate() {
                    sd.draw_text(font, line, 360.0, 190.0 + 26.0 * i as f32, theme.color(ThemeColor::Accent));
                }
            }
            if self.free_flight {
                sd.draw_text(font, "Free flight: WASD to move, hold the right mouse button to look, hold Shift to go faster.", 40.0, y, theme.color(ThemeColor::Accent));
                y += 26.0;
            }
            if let Some(report) = &self.report {
                sd.draw_text(font, report, 40.0, y, theme.color(ThemeColor::AccentHover));
            }
        }

        // The presets panel, on the left.
        let presets = Rect::new(PRESETS_X, PRESETS_Y, PRESETS_W, PRESET_LIST_Y + 12.0 + self.presets.len().max(6) as f32 * (theme.metrics().button_height + 8.0) + if self.kind != SceneKind::Cubes { theme.metrics().button_height + 8.0 } else { 0.0 });
        sd.draw_rect(presets, theme.color(ThemeColor::Border));
        sd.draw_rect(presets.inset(2.0), theme.color(ThemeColor::Surface));
        if let Some(font) = theme.font(FontRole::Title) {
            sd.draw_text(font, "Presets", PRESETS_X + 20.0, PRESETS_Y + 18.0, theme.color(ThemeColor::Text));
        }

        if self.kind != SceneKind::Cubes {
            let sun_panel = Rect::new(SUN_PANEL_X, SUN_PANEL_Y, SUN_PANEL_W, SUN_PANEL_H);
            sd.draw_rect(sun_panel, theme.color(ThemeColor::Border));
            sd.draw_rect(sun_panel.inset(2.0), theme.color(ThemeColor::Surface));
            if let Some(font) = theme.font(FontRole::Title) {
                sd.draw_text(font, "Sun", SUN_PANEL_X + 14.0, SUN_PANEL_Y + 10.0, theme.color(ThemeColor::Text));
            }
        }
        if self.kind != SceneKind::Cubes {
            let lighting = Rect::new(LIGHTING_X, LIGHTING_Y, LIGHTING_W, 108.0);
            sd.draw_rect(lighting, theme.color(ThemeColor::Border));
            sd.draw_rect(lighting.inset(2.0), theme.color(ThemeColor::Surface));
            if let Some(font) = theme.font(FontRole::Body) {
                sd.draw_text(font, "Lighting", LIGHTING_X + 14.0, LIGHTING_Y + 8.0, theme.color(ThemeColor::Text));
                let state = |on: bool| if on { "on" } else { "off" };
                let text = format!(
                    "Lights: ambient {}, sun {} (shadows {}, R), points {}.   Shadows: {} ({} px per face), Q to change.",
                    state(self.ambient_on.get()),
                    state(self.sun_on.get()),
                    state(self.sun_shadows),
                    state(self.points_on.get()),
                    self.quality.shadows.name(),
                    self.quality.shadows.resolution()
                );
                sd.draw_text(font, &text, LIGHTING_X + 14.0, LIGHTING_Y + 84.0, theme.color(ThemeColor::TextDim));
            }
        }

        if !self.full {
            let panel = Rect::new(PANEL_X, PANEL_Y, PANEL_W, PANEL_H);
            sd.draw_rect(panel, theme.color(ThemeColor::Border));
            sd.draw_rect(panel.inset(2.0), theme.color(ThemeColor::Surface));
            if let Some(font) = theme.font(FontRole::Title) {
                sd.draw_text(font, "Lens", PANEL_X + 20.0, PANEL_Y + 18.0, theme.color(ThemeColor::Text));
            }
            if let Some(font) = theme.font(FontRole::Body) {
                let on = self.dof_on.get();
                let (text, color) = if on { ("ON", ThemeColor::Accent) } else { ("OFF", ThemeColor::TextDim) };
                sd.draw_text(font, &format!("Depth of field  {text}"), PANEL_X + 20.0, PANEL_Y + 70.0, theme.color(color));
                sd.draw_text(font, "Sensor: 24 mm (full frame)", PANEL_X + 20.0, PANEL_Y + 100.0, theme.color(ThemeColor::TextDim));
            }
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
        if let Some(debug) = &mut self.debug {
            debug.render(sd);
        }
    }
}
