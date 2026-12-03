//! Volumetric lighting tests: a room lit by one light at a time, so each light type can be judged on its own. Two
//! scenes (see [`Variant`]): the hall of cubes and slats ("Volumetric Lighting Test"), and the holes room ("Volumetric
//! Lighting Test 2"): four walls across a long dusty room with holes of different kinds (round portholes, random holes,
//! a perforated plate, tall slots), so the light's shafts can be followed through them one after another. The UI selects
//! the setup:
//! - Sun: a directional light with cascaded shadows. Its light shafts through the haze are the volumetric lighting
//!   (the ray-marched pass in `post::Volumetrics`).
//! - Point: a lamp hanging low in the middle of the hall, among the central pillar, the metal cube and the crates:
//!   their shadows cut its glow in the dust into dark wedges reaching away from it.
//! - Spot: a spotlight high on the east wall, aimed down across the hall: the metal cube and the central pillar stand
//!   in its cone and cut shadows into the beam.
//! Point and spot lights scatter in the haze with their cube shadows (see `post::Volumetrics::set_local_lights`).
//! VOL_SETUP=sun|point|spot starts with that setup (for screenshots).
//!
//! Controls: WASD and the right mouse button fly the camera; hold Shift to fly faster. The FPS and the frame time are
//! shown on screen. Press Escape or Back to leave.

use std::cell::Cell;
use std::rc::Rc;

use nano_engine::glam::Vec3;
use nano_engine::render3d::Renderer3d;
use nano_engine::scene::{CameraComponent, LightComponent, NodeId, RenderType, SceneGraph, StaticMeshComponent, Transform};
use nano_engine::{
    AppState, ControlId, FontRole, GameUI, IButton, Input, KeyCode, PostStack, PreFrame, Rect, RtCamera, ShadowView, SmartDraw, StateContext,
    ThemeColor, Volumetrics,
};

use crate::common::{DESIGN, back_button, new_ui, place_back};
use crate::hole_models::{self, Hole, Lcg};
use crate::raytrace_test::{add_box, box_mesh, pbr_set, textured};
use crate::render_test::FlyCamera;

/// The ambient light of the room: dim, so the lights and their haze are what reads.
const AMBIENT: f32 = 0.2;
/// The fly camera's speed (units per second), and the speed with Shift held.
const FLY_SPEED: f32 = 3.0;
const FLY_SPEED_FAST: f32 = 9.0;
/// How far from the camera the sun's shadows reach.
const SHADOW_DISTANCE: f32 = 25.0;
const CAMERA_FOV_DEGREES: f32 = 50.0;
/// The haze: thin clear air everywhere, and dusty air inside the room (the fog volume between the slatted wall, the
/// floor, the ceiling and the back wall), per metre.
const ROOM_CLEAR_AIR: f32 = 0.004;
const ROOM_DUST: f32 = 0.2;
/// The light the haze scatters besides the sun: a closed hall gets little sky light, so its dark air stays dark and
/// the beams stand out (the engine default is a grey of 0.25).
const HALL_AMBIENT: f32 = 0.08;
/// How brightly the sun scatters in the hall's dust (the engine default is 2.5): bright beams through the slats.
const HALL_SUN_SCATTER: f32 = 6.0;
/// How brightly the lamp and the spotlight scatter in the hall's dust (the engine default is 2.5).
const HALL_LOCAL_SCATTER: f32 = 3.0;
/// The holes room's haze: dust along the whole room (14 m, so a thinner dust than the hall's), little ambient, and the
/// lights' scatter.
const HOLES_DUST: f32 = 0.09;
const HOLES_AMBIENT: f32 = 0.06;
const HOLES_SUN_SCATTER: f32 = 6.0;
const HOLES_LOCAL_SCATTER: f32 = 3.5;

/// The scene: the hall of cubes and slats, or the room of walls with holes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    Hall,
    Holes,
}

/// The haze of a scene: the clear air everywhere, the dusty box, and how brightly the lights scatter in it.
struct Haze {
    clear_air: f32,
    dust_min: Vec3,
    dust_max: Vec3,
    dust: f32,
    ambient: f32,
    sun_scatter: f32,
    local_scatter: f32,
}

fn haze(variant: Variant) -> Haze {
    match variant {
        Variant::Hall => Haze {
            clear_air: ROOM_CLEAR_AIR,
            dust_min: Vec3::new(-3.2, 0.0, -7.25),
            dust_max: Vec3::new(8.0, 3.4, 7.5),
            dust: ROOM_DUST,
            ambient: HALL_AMBIENT,
            sun_scatter: HALL_SUN_SCATTER,
            local_scatter: HALL_LOCAL_SCATTER,
        },
        Variant::Holes => Haze {
            clear_air: 0.004,
            dust_min: Vec3::new(-7.0, 0.0, -4.0),
            dust_max: Vec3::new(7.0, 4.0, 4.0),
            dust: HOLES_DUST,
            ambient: HOLES_AMBIENT,
            sun_scatter: HOLES_SUN_SCATTER,
            local_scatter: HOLES_LOCAL_SCATTER,
        },
    }
}

/// The light setups the UI selects between.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Setup {
    Sun,
    Point,
    Spot,
}

impl Setup {
    fn label(self) -> &'static str {
        match self {
            Setup::Sun => "Sun",
            Setup::Point => "Point",
            Setup::Spot => "Spot",
        }
    }
}

/// The direction from the room towards the sun.
fn toward_sun() -> Vec3 {
    Vec3::new(-0.5, 0.7, 0.4).normalize()
}

/// Fixed camera positions for testing the haze from several angles, chosen with VOL_VIEW=<index>:
/// (eye, target). 0 looks away from the sun across the room; 1 looks towards the sun; 2 from the side; 3 low across
/// the cubes; 4 from behind the cubes, back towards the sun; 5 low behind the slatted wall, straight at the sun.
/// VOL_SHAFTS=0 turns the light shaft occlusion off (for comparing).
fn fixed_view(variant: Variant, index: usize) -> Option<(Vec3, Vec3)> {
    if variant == Variant::Holes {
        return holes_view(index);
    }
    let sun = toward_sun();
    Some(match index {
        0 => (Vec3::new(6.5, 2.0, 6.5), Vec3::new(0.0, 1.0, 0.0)),
        1 => {
            let eye = Vec3::new(0.5, 1.0, -5.0);
            (eye, eye + sun * 5.0)
        }
        2 => (Vec3::new(-7.0, 2.0, 0.5), Vec3::new(0.0, 1.0, 0.0)),
        3 => (Vec3::new(5.5, 0.6, 4.0), Vec3::new(-1.0, 0.6, -1.0)),
        4 => (Vec3::new(5.0, 1.0, -4.0), Vec3::new(-2.4, 0.6, -1.2)),
        5 => {
            let eye = Vec3::new(-1.5, 0.3, 0.4);
            (eye, eye + sun * 5.0)
        }
        _ => return None,
    })
}

/// The holes room's fixed views (VOL_VIEW=<index>): 0 from the east end looking west, along the room, at the four
/// walls; 1 from outside the open south side, south-east; 2 between the first two walls looking east, the lights behind;
/// 3 from above the north-east corner; 4 low at the floor looking west; 5 from the west end, by the lights, looking east
/// through the holes; 6 from outside the south side, facing the middle of the room; 7 the same, at the west half.
fn holes_view(index: usize) -> Option<(Vec3, Vec3)> {
    Some(match index {
        0 => (Vec3::new(6.5, 1.8, 0.8), Vec3::new(-6.0, 1.8, 0.0)),
        1 => (Vec3::new(8.5, 3.2, 10.5), Vec3::new(-1.0, 1.6, 0.0)),
        2 => (Vec3::new(-3.4, 1.6, 2.4), Vec3::new(3.0, 1.6, -1.0)),
        3 => (Vec3::new(5.6, 3.6, -3.4), Vec3::new(-3.0, 1.2, 0.8)),
        4 => (Vec3::new(4.0, 0.5, 0.2), Vec3::new(-6.0, 1.5, 0.0)),
        5 => (Vec3::new(-6.5, 1.9, 0.6), Vec3::new(6.0, 1.8, 0.0)),
        6 => (Vec3::new(0.0, 1.8, 11.5), Vec3::new(0.0, 1.6, 0.0)),
        7 => (Vec3::new(-4.0, 2.0, 10.0), Vec3::new(-1.5, 1.6, 0.0)),
        _ => return None,
    })
}

/// The direction from the holes room towards its sun: low in the west, so its light runs the length of the room.
fn holes_toward_sun() -> Vec3 {
    Vec3::new(-0.93, 0.26, 0.12).normalize()
}

/// The holes room: a long dusty room (x from -7 to 7, 8 wide, 4 high) with four walls across it, each filling the
/// room's section and each with holes of its own kind, so light enters only through the holes. The room is open at the
/// west end (where the sun comes in); the west wall (returned) closes it for the lamp and the spotlight, which stand
/// at that end, aimed along the room.
pub(crate) fn build_holes() -> (SceneGraph, NodeId, NodeId, NodeId, NodeId, Option<NodeId>) {
    let mut scene = SceneGraph::new();
    let root = scene.add("Holes room", None).expect("root");
    let tiles = || pbr_set("Tiles141", "Tiles141_1K-JPG");
    let bricks = || pbr_set("Bricks113A", "Bricks113A_1K-JPG");
    let wood = || pbr_set("Wood099", "Wood099_1K-JPG");
    let metal = || pbr_set("Metal064", "Metal064_1K-JPG");
    // The room's shell.
    // The room is open on its south side, so the shafts between the walls can be seen from outside.
    add_box(&mut scene, root, "Floor", Vec3::new(0.0, -0.25, 3.0), Vec3::new(9.0, 0.25, 8.0), textured(0.0, 1.0), tiles(), RenderType::Rasterizer);
    add_box(&mut scene, root, "Ceiling", Vec3::new(0.0, 4.15, 0.0), Vec3::new(7.2, 0.15, 4.4), textured(0.0, 1.0), tiles(), RenderType::Rasterizer);
    add_box(&mut scene, root, "North wall", Vec3::new(0.0, 2.0, -4.2), Vec3::new(7.2, 2.1, 0.2), textured(0.0, 1.0), tiles(), RenderType::Rasterizer);
    add_box(&mut scene, root, "East wall", Vec3::new(7.2, 2.0, 0.0), Vec3::new(0.2, 2.1, 4.4), textured(0.0, 1.0), tiles(), RenderType::Rasterizer);
    // The west wall: closes the room's lit end for the lamp and the spotlight (hidden for the sun, which comes in there).
    let west = scene.add("West wall", Some(root)).expect("west wall");
    if let Some(node) = scene.get_mut(west) {
        node.add_component(StaticMeshComponent::new(Rc::new(box_mesh("West wall", Vec3::new(-7.2, 2.0, 0.0), Vec3::new(0.2, 2.1, 4.4), textured(0.0, 1.0), Some(tiles())))));
    }
    scene.set_render_type(west, RenderType::Rasterizer);

    // The four walls across the room, 3.2 m apart. Each spans the room (8 wide, 4 high), thick enough to show its
    // holes' insides. A wall's plane faces along the room (yaw a quarter turn).
    let section = 8.0;
    let height = 4.0;
    let turn = std::f32::consts::FRAC_PI_2;
    // 1. Portholes: a 3 x 3 grid of round holes. The middle one is on the room's axis, where the lights aim.
    let third_w = section / 3.0;
    let third_h = height / 3.0;
    let portholes = hole_models::grid(&[third_w; 3], &[third_h; 3], |_, _, _, _| Some(Hole::circle(0.55)));
    let mesh = hole_models::wall_mesh("Portholes", &portholes, 0.3, 0.4, textured(0.0, 1.0), Some(bricks()));
    hole_models::add_wall(&mut scene, root, "Portholes", mesh, Vec3::new(-5.0, 0.0, 0.0), turn);
    // 2. Random holes: columns and rows of random sizes, a hole in most cells, of random size and place in the cell.
    let mut rng = Lcg(7);
    let mut sized = |count: usize, total: f32, lo: f32, hi: f32| {
        let raw: Vec<f32> = (0..count).map(|_| rng.range(lo, hi)).collect();
        let sum: f32 = raw.iter().sum();
        raw.iter().map(|v| v * total / sum).collect::<Vec<f32>>()
    };
    let widths = sized(6, section, 0.9, 1.8);
    let heights = sized(3, height, 1.0, 1.8);
    let mut rng = Lcg(21);
    let random = hole_models::grid(&widths, &heights, |_, _, w, h| {
        if rng.next() < 0.25 {
            return None;
        }
        let half = 0.5 * w.min(h);
        let r = rng.range(0.3, 0.8) * half;
        let room_x = (0.5 * w - r) * 0.6;
        let room_y = (0.5 * h - r) * 0.6;
        Some(Hole { offset: (rng.range(-room_x, room_x), rng.range(-room_y, room_y)), rx: r, ry: r * rng.range(0.8, 1.25).min((0.5 * h - 0.02) / r.max(1e-3)) })
    });
    let mesh = hole_models::wall_mesh("Random holes", &random, 0.3, 0.4, textured(0.0, 1.0), Some(wood()));
    hole_models::add_wall(&mut scene, root, "Random holes", mesh, Vec3::new(-1.8, 0.0, 0.0), turn);
    // 3. A perforated plate: sixteen by eight small round holes, like a colander (many narrow beams).
    let plate = hole_models::grid(&[0.5; 16], &[0.5; 8], |_, _, _, _| Some(Hole::circle(0.15)));
    let mesh = hole_models::wall_mesh("Perforated plate", &plate, 0.25, 0.5, textured(1.0, 0.6), Some(metal()));
    hole_models::add_wall(&mut scene, root, "Perforated plate", mesh, Vec3::new(1.4, 0.0, 0.0), turn);
    // 4. Tall slots: five elliptical holes, of different heights.
    let slot_heights = [1.0, 1.5, 1.8, 1.5, 1.0];
    let slots = hole_models::grid(&[section / 5.0; 5], &[height], |col, _, _, _| Some(Hole { offset: (0.0, 0.0), rx: 0.35, ry: slot_heights[col] }));
    let mesh = hole_models::wall_mesh("Slots", &slots, 0.3, 0.4, textured(0.0, 1.0), Some(tiles()));
    hole_models::add_wall(&mut scene, root, "Slots", mesh, Vec3::new(4.6, 0.0, 0.0), turn);

    // The sun: low in the west, so its light runs the length of the room.
    let sun = scene.add("Sun", Some(root)).expect("sun");
    if let Some(node) = scene.get_mut(sun) {
        node.transform = Transform::from_matrix(nano_engine::glam::camera::rh::view::look_at_mat4(holes_toward_sun() * 30.0, Vec3::ZERO, Vec3::Y).inverse());
        let mut light = LightComponent::directional(Vec3::new(1.0, 0.92, 0.8), 2.2);
        light.casts_shadows = true;
        node.add_component(light);
    }
    // The lamp: at the west end on the room's axis, so its light fans out through the holes of every wall.
    let point = scene.add("Point light", Some(root)).expect("point");
    if let Some(node) = scene.get_mut(point) {
        node.transform = Transform::from_translation(Vec3::new(-6.2, 2.0, 0.0));
        node.add_component(LightComponent::point(Vec3::new(1.0, 0.8, 0.55), 8.0, 16.0));
    }
    // The spotlight: behind the lamp's place, aimed along the room's axis: a beam that passes the middle porthole.
    let spot = scene.add("Spot light", Some(root)).expect("spot");
    if let Some(node) = scene.get_mut(spot) {
        node.transform = Transform::from_matrix(nano_engine::glam::camera::rh::view::look_at_mat4(Vec3::new(-6.8, 2.0, 0.0), Vec3::new(6.0, 1.7, 0.0), Vec3::Y).inverse());
        node.add_component(LightComponent::spot(Vec3::new(0.85, 0.92, 1.0), 16.0, 18.0, 20.0, 34.0));
    }

    let camera = scene.add("Camera", None).expect("camera");
    let (eye, target) = holes_view(1).expect("view 1");
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform::from_matrix(nano_engine::glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y).inverse());
        node.add_component(CameraComponent::new(CAMERA_FOV_DEGREES, 0.1, 100.0));
    }
    scene.set_active_camera(Some(camera));
    (scene, camera, sun, point, spot, Some(west))
}

/// The room: a floor and cubes of different sizes and materials, with the sun and the point light placed so each
/// casts shadows across the room (the point light hangs over the central pillar).
pub(crate) fn build_room() -> (SceneGraph, NodeId, NodeId, NodeId, NodeId) {
    let mut scene = SceneGraph::new();
    let root = scene.add("Volume room", None).expect("root");
    add_box(&mut scene, root, "Floor", Vec3::new(0.0, -0.25, 0.0), Vec3::new(8.0, 0.25, 8.0), textured(0.0, 1.0), pbr_set("Tiles141", "Tiles141_1K-JPG"), RenderType::Rasterizer);
    add_box(&mut scene, root, "Central pillar", Vec3::new(0.0, 1.5, 0.0), Vec3::new(0.45, 1.5, 0.45), textured(0.0, 1.0), pbr_set("Bricks113A", "Bricks113A_1K-JPG"), RenderType::Rasterizer);
    add_box(&mut scene, root, "Wood cube", Vec3::new(-2.4, 0.6, -1.2), Vec3::splat(0.6), textured(0.0, 1.0), pbr_set("Wood099", "Wood099_1K-JPG"), RenderType::Rasterizer);
    add_box(&mut scene, root, "Metal cube", Vec3::new(2.2, 0.9, -0.8), Vec3::splat(0.9), textured(1.0, 1.0), pbr_set("Metal064", "Metal064_1K-JPG"), RenderType::Rasterizer);
    add_box(&mut scene, root, "Small brick cube", Vec3::new(-0.9, 0.35, 2.0), Vec3::splat(0.35), textured(0.0, 1.0), pbr_set("Bricks113A", "Bricks113A_1K-JPG"), RenderType::Rasterizer);
    add_box(&mut scene, root, "Back wall", Vec3::new(0.0, 2.0, -7.5), Vec3::new(8.0, 2.0, 0.25), textured(0.0, 1.0), pbr_set("Tiles141", "Tiles141_1K-JPG"), RenderType::Rasterizer);
    // A slatted wall on the sun's side, floor to ceiling along the whole room: wide slats with narrow gaps, so the
    // sun comes in as thin shafts through mostly dark air (the hall is closed everywhere else, but for the roof gap).
    for k in 0..30 {
        let z = -7.25 + k as f32 * 0.5;
        add_box(&mut scene, root, &format!("Slat {k}"), Vec3::new(-3.2, 1.7, z), Vec3::new(0.06, 1.7, 0.17), textured(0.0, 1.0), pbr_set("Wood099", "Wood099_1K-JPG"), RenderType::Rasterizer);
    }
    // The hall's other walls (the back wall is above): closed to the south and the east.
    add_box(&mut scene, root, "South wall", Vec3::new(2.4, 1.7, 7.5), Vec3::new(5.6, 1.7, 0.25), textured(0.0, 1.0), pbr_set("Tiles141", "Tiles141_1K-JPG"), RenderType::Rasterizer);
    add_box(&mut scene, root, "East wall", Vec3::new(8.0, 1.7, 0.0), Vec3::new(0.25, 1.7, 7.75), textured(0.0, 1.0), pbr_set("Tiles141", "Tiles141_1K-JPG"), RenderType::Rasterizer);
    // A ceiling with a gap across the middle: the sun comes through it as a shaft onto the floor.
    add_box(&mut scene, root, "Ceiling north", Vec3::new(2.4, 3.4, -4.6), Vec3::new(5.6, 0.08, 2.9), textured(0.0, 1.0), pbr_set("Tiles141", "Tiles141_1K-JPG"), RenderType::Rasterizer);
    add_box(&mut scene, root, "Ceiling south", Vec3::new(2.4, 3.4, 4.5), Vec3::new(5.6, 0.08, 3.0), textured(0.0, 1.0), pbr_set("Tiles141", "Tiles141_1K-JPG"), RenderType::Rasterizer);
    // More cubes and pillars, at different heights, to cast shadows across the shafts.
    add_box(&mut scene, root, "Tall pillar", Vec3::new(3.5, 1.2, -4.5), Vec3::new(0.4, 1.2, 0.4), textured(0.0, 1.0), pbr_set("Metal064", "Metal064_1K-JPG"), RenderType::Rasterizer);
    add_box(&mut scene, root, "Low crate", Vec3::new(-1.9, 0.25, -3.5), Vec3::splat(0.25), textured(0.0, 1.0), pbr_set("Wood099", "Wood099_1K-JPG"), RenderType::Rasterizer);
    add_box(&mut scene, root, "Crate stack base", Vec3::new(0.6, 0.3, 3.0), Vec3::splat(0.3), textured(0.0, 1.0), pbr_set("Bricks113A", "Bricks113A_1K-JPG"), RenderType::Rasterizer);
    add_box(&mut scene, root, "Crate stack top", Vec3::new(0.6, 0.85, 3.0), Vec3::splat(0.25), textured(1.0, 1.0), pbr_set("Metal064", "Metal064_1K-JPG"), RenderType::Rasterizer);
    add_box(&mut scene, root, "Far cube", Vec3::new(-0.8, 0.5, -5.0), Vec3::splat(0.5), textured(0.0, 1.0), pbr_set("Bricks113A", "Bricks113A_1K-JPG"), RenderType::Rasterizer);

    // The sun: from high on the left, low enough that its shadows fall across the room.
    let toward_sun = toward_sun();
    let sun = scene.add("Sun", Some(root)).expect("sun");
    if let Some(node) = scene.get_mut(sun) {
        node.transform = Transform::from_matrix(nano_engine::glam::camera::rh::view::look_at_mat4(toward_sun * 30.0, Vec3::ZERO, Vec3::Y).inverse());
        let mut light = LightComponent::directional(Vec3::new(1.0, 0.92, 0.8), 2.2);
        light.casts_shadows = true;
        node.add_component(light);
    }

    // The lamp: hanging low in the middle of the hall, between the central pillar, the metal cube and the crates, so
    // their shadows cut its glow in the dust into dark wedges reaching away from it.
    let point = scene.add("Point light", Some(root)).expect("point");
    if let Some(node) = scene.get_mut(point) {
        node.transform = Transform::from_translation(Vec3::new(1.2, 1.9, 0.9));
        node.add_component(LightComponent::point(Vec3::new(1.0, 0.8, 0.55), 4.0, 5.5));
    }

    // The spotlight: high on the east wall, aimed down across the hall, so the metal cube and the central pillar stand
    // in its cone and cut shadows into the beam.
    let spot = scene.add("Spot light", Some(root)).expect("spot");
    if let Some(node) = scene.get_mut(spot) {
        node.transform = Transform::from_matrix(nano_engine::glam::camera::rh::view::look_at_mat4(Vec3::new(7.4, 3.1, 3.5), Vec3::new(0.0, 0.2, -1.0), Vec3::Y).inverse());
        node.add_component(LightComponent::spot(Vec3::new(0.85, 0.92, 1.0), 10.0, 14.0, 14.0, 22.0));
    }

    // The camera, looking across the room.
    let eye = Vec3::new(6.5, 2.0, 6.5);
    let camera = scene.add("Camera", None).expect("camera");
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform::from_matrix(nano_engine::glam::camera::rh::view::look_at_mat4(eye, Vec3::new(0.0, 1.0, 0.0), Vec3::Y).inverse());
        node.add_component(CameraComponent::new(CAMERA_FOV_DEGREES, 0.1, 100.0));
    }
    scene.set_active_camera(Some(camera));
    (scene, camera, sun, point, spot)
}

pub struct StateVolume {
    variant: Variant,
    /// The holes room's west wall (visible for the lamp and the spotlight, hidden for the sun).
    west_wall: Option<NodeId>,
    ui: Option<GameUI>,
    back: Rc<Cell<bool>>,
    back_id: Option<ControlId>,
    setup_buttons: Vec<(Setup, ControlId)>,
    request: Rc<Cell<Option<Setup>>>,
    setup: Setup,
    scene: Option<SceneGraph>,
    camera: Option<NodeId>,
    sun: Option<NodeId>,
    point: Option<NodeId>,
    spot: Option<NodeId>,
    fly: Option<FlyCamera>,
    renderer: Option<Renderer3d>,
    aspect: f32,
    fps_frames: u32,
    fps_time: f32,
    fps_text: String,
    report: Option<String>,
    /// Frames since entering, for the VOL_MOVE test motion.
    move_frame: u32,
}

impl StateVolume {
    /// The hall of cubes and slats.
    pub fn new() -> Self {
        Self::with_variant(Variant::Hall)
    }

    /// The room of walls with holes.
    pub fn holes() -> Self {
        Self::with_variant(Variant::Holes)
    }

    fn with_variant(variant: Variant) -> Self {
        Self {
            variant,
            west_wall: None,
            ui: None,
            back: Rc::new(Cell::new(false)),
            back_id: None,
            setup_buttons: Vec::new(),
            request: Rc::new(Cell::new(None)),
            setup: Setup::Sun,
            scene: None,
            camera: None,
            sun: None,
            point: None,
            spot: None,
            fly: None,
            renderer: None,
            aspect: 16.0 / 9.0,
            fps_frames: 0,
            fps_time: 0.0,
            fps_text: String::from("FPS: measuring"),
            report: None,
            move_frame: 0,
        }
    }

    fn title(&self) -> &'static str {
        match self.variant {
            Variant::Hall => "Volumetric lighting",
            Variant::Holes => "Volumetric lighting 2 (holes)",
        }
    }

    /// Shows the chosen setup's light and hides the other: one light at a time.
    fn apply_setup(&mut self) {
        let Some(scene) = &mut self.scene else { return };
        if let Some(sun) = self.sun {
            scene.set_visible(sun, self.setup == Setup::Sun);
        }
        if let Some(point) = self.point {
            scene.set_visible(point, self.setup == Setup::Point);
        }
        if let Some(spot) = self.spot {
            scene.set_visible(spot, self.setup == Setup::Spot);
        }
        if let Some(west) = self.west_wall {
            scene.set_visible(west, self.setup != Setup::Sun);
        }
    }
}

impl AppState for StateVolume {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        self.back_id = Some(back_button(&mut ui, &*ctx.theme(), &self.back));
        let height = ctx.theme().metrics().button_height;
        for setup in [Setup::Sun, Setup::Point, Setup::Spot] {
            let request = self.request.clone();
            let id = ui.add(IButton::new(setup.label()).sized(120.0, height).on_click(move || request.set(Some(setup))));
            self.setup_buttons.push((setup, id));
        }
        self.ui = Some(ui);
        // VOL_SETUP=sun|point|spot starts with that setup.
        self.setup = match std::env::var("VOL_SETUP").as_deref() {
            Ok("point") => Setup::Point,
            Ok("spot") => Setup::Spot,
            _ => Setup::Sun,
        };

        let variant = self.variant;
        let (scene, camera, sun, point, spot, west) = match variant {
            Variant::Hall => {
                let (scene, camera, sun, point, spot) = build_room();
                (scene, camera, sun, point, spot, None)
            }
            Variant::Holes => build_holes(),
        };
        self.west_wall = west;
        // VOL_VIEW=<index> puts the camera at a fixed view and stops the fly controls, so shots are repeatable.
        let view = std::env::var("VOL_VIEW").ok().and_then(|v| v.parse::<usize>().ok()).and_then(|i| fixed_view(variant, i));
        if let Some(node) = scene.get(camera) {
            let look = if variant == Variant::Holes { Vec3::new(-1.0, 1.6, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
            let (eye, target) = view.unwrap_or((node.transform.translation, look));
            self.fly = Some(FlyCamera::look_at(eye, target));
        }
        self.camera = Some(camera);
        self.sun = Some(sun);
        self.point = Some(point);
        self.spot = Some(spot);
        self.scene = Some(scene);
        self.apply_setup();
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
            // The setup buttons, in a row from the bottom left.
            let screen = ui.bounds();
            for (k, &(_, button)) in self.setup_buttons.iter().enumerate() {
                ui.with_control(button, |b| {
                    let (_, h) = b.size();
                    b.set_position(24.0 + k as f32 * 130.0, screen.bottom() - h - 24.0);
                });
            }
        }
        if let Some(setup) = self.request.take() {
            self.setup = setup;
            self.apply_setup();
        }
        let variant = self.variant;
        if let (Some(fly), Some(camera), Some(scene)) = (&mut self.fly, self.camera, &mut self.scene) {
            let speed = if input.key_down(KeyCode::ShiftLeft) { FLY_SPEED_FAST } else { FLY_SPEED };
            if std::env::var_os("VOL_VIEW").is_none() {
                fly.update(input, input.delta_time(), speed);
            } else if std::env::var_os("VOL_MOVE").is_some() {
                // VOL_MOVE (with VOL_VIEW): the fixed view slides from side to side, one frame at a time (not by the
                // clock, so shots are repeatable), for checking the haze's temporal pass while the camera moves.
                let view = std::env::var("VOL_VIEW").ok().and_then(|v| v.parse::<usize>().ok()).and_then(|i| fixed_view(variant, i));
                if let Some((eye, target)) = view {
                    let side = (target - eye).cross(Vec3::Y).normalize_or_zero();
                    let offset = side * (self.move_frame as f32 * 0.03).sin() * 1.0;
                    *fly = FlyCamera::look_at(eye + offset, target + offset);
                }
                self.move_frame += 1;
            }
            if let Some(node) = scene.get_mut(camera) {
                node.transform = Transform { translation: fly.position, rotation: fly.rotation(), scale: Vec3::ONE };
            }
        }
        if let Some(scene) = &mut self.scene {
            scene.update(input.delta_time());
        }
        if self.back.get() {
            ctx.pop();
        }
    }

    fn on_pre_render(&mut self, _ctx: &mut StateContext, frame: &PreFrame) {
        let (width, height) = frame.size();
        self.aspect = width as f32 / height.max(1) as f32;
        if self.renderer.is_none() && self.scene.is_some() {
            match Renderer3d::new(frame) {
                Ok(renderer) => self.renderer = Some(renderer),
                Err(error) => self.report = Some(format!("the renderer could not start: {error}")),
            }
        }
        let (Some(renderer), Some(scene)) = (&mut self.renderer, &self.scene) else { return };
        match renderer.begin_shadows(frame) {
            Ok(mut shadows) => {
                scene.render_shadows(&mut shadows);
                shadows.finish();
            }
            Err(error) => eprintln!("[volume] point light shadows could not be drawn: {error}"),
        }
        if let Some(node) = self.camera.and_then(|id| scene.get(id)) {
            if let Some(lens) = node.camera() {
                let world = node.world();
                let view = ShadowView {
                    position: world.w_axis.truncate(),
                    forward: world.transform_vector3(-Vec3::Z).normalize_or_zero(),
                    fov_y: lens.fov_y,
                    aspect: self.aspect,
                    distance: SHADOW_DISTANCE,
                };
                if let Err(error) = renderer.update_directional_shadows(frame, scene, &view, false) {
                    eprintln!("[volume] the sun's shadows could not be drawn: {error}");
                }
            }
        }
    }

    fn on_post(&mut self, post: &mut PostStack) {
        let (Some(scene), Some(camera)) = (&self.scene, self.camera) else { return };
        let Some(node) = scene.get(camera) else { return };
        let Some(lens) = node.camera() else { return };
        let world = node.world();
        let view = CameraComponent::view_matrix(&world);
        let rt_camera = RtCamera {
            view_proj: lens.projection_matrix(self.aspect) * view,
            position: world.w_axis.truncate(),
            forward: world.transform_vector3(-Vec3::Z).normalize_or_zero(),
            near: lens.near,
            far: lens.far,
        };
        // The sun's haze in the Sun setup (the sun is hidden otherwise); the lamp's or the spotlight's in theirs (the
        // hidden lights are not drawn, so only the setup's light is given).
        let sun = if self.setup == Setup::Sun {
            self.renderer.as_ref().and_then(|r| r.sun_volume(scene))
        } else {
            None
        };
        let locals = self.renderer.as_ref().map(|r| r.volume_lights(scene));
        if let Some(volume) = post.get_mut::<Volumetrics>() {
            volume.prepare(rt_camera, sun);
            if let Some(locals) = locals {
                volume.set_local_lights(locals);
            }
            let haze = haze(self.variant);
            volume.set_local_scatter_intensity(haze.local_scatter);
            // The room's air is dusty: a fog volume fills it, over a thin global haze (the clear air outside). This is
            // what keeps the slats' shadows strong looking towards the sun. VOL_FOG_VOLUMES=0 compares with the old
            // even haze everywhere.
            if std::env::var("VOL_FOG_VOLUMES").as_deref() == Ok("0") {
                volume.set_fog_density(0.04);
                volume.set_fog_volumes(&[]);
            } else {
                volume.set_fog_density(haze.clear_air);
                volume.set_ambient(Vec3::splat(haze.ambient));
                volume.set_sun_scatter_intensity(haze.sun_scatter);
                volume.set_fog_volumes(&[nano_engine::FogVolume { min: haze.dust_min, max: haze.dust_max, density: haze.dust, edge: 0.5 }]);
            }
            if std::env::var("VOL_SHAFTS").as_deref() == Ok("0") {
                volume.set_shaft_strength(0.0);
            }
            // Uneven, drifting dust in the room (VOL_NOISE=0 for even dust), and the sun's rays (VOL_RAYS=0 off).
            let noise = std::env::var("VOL_NOISE").as_deref() != Ok("0");
            volume.set_fog_noise(noise.then_some(nano_engine::FogNoise { scale: 2.5, strength: 1.0, wind: Vec3::new(0.25, 0.05, 0.1) }));
            if std::env::var("VOL_RAYS").as_deref() == Ok("0") {
                volume.set_ray_strength(0.0);
            }
        }
    }

    fn on_render(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        sd.draw_rect(Rect::new(0.0, 0.0, DESIGN.0, DESIGN.1), theme.color(ThemeColor::Background));
        let mut drew = false;
        if let (Some(scene), Some(renderer)) = (&self.scene, &mut self.renderer) {
            let aspect = sd.width() / sd.height();
            let mut frame = renderer.begin(sd);
            frame.set_ambient(AMBIENT);
            scene.render(&mut frame, aspect);
            drew = true;
        }
        if drew {
            sd.begin();
        }
    }

    fn on_overlay(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        if let Some(font) = theme.font(FontRole::Title) {
            let title = match &self.report {
                Some(report) => report.clone(),
                None => match self.setup {
                    Setup::Sun => format!("{}: Sun (cascaded shadows, ray-marched haze)", self.title()),
                    Setup::Point => format!("{}: Point (cube shadows, ray-marched haze)", self.title()),
                    Setup::Spot => format!("{}: Spot (cone, cube shadows, ray-marched haze)", self.title()),
                },
            };
            sd.draw_text(font, &title, 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            sd.draw_text(font, &self.fps_text, 40.0, 60.0, theme.color(ThemeColor::Text));
            sd.draw_text(font, "WASD to fly, right mouse to look, Shift to fly faster. Sun / Point / Spot select the light.", 40.0, 84.0, theme.color(ThemeColor::TextDim));
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
