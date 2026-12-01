//! Raytracing test: a small scene (a reflective floor and three cubes) drawn by the rasterizer and the
//! ray tracer together.
//!
//! The render types (see `RenderType`): the floor and the green cube are `RasterizerRT`, drawn by the
//! rasterizer and also traced, so the green cube's reflection shows in the floor and the floor's in the
//! cube; the red cube is `Raytraced`, drawn only by the ray tracer (it is not rasterized, so it has no
//! rasterized shadow, and it is shaded by the ray tracer's lights); the blue cube is `RasterizerRT`
//! with no metal, so it is rasterized and only traced for shadows-to-come.
//!
//! Start it from the menu ("Raytracing Test"). The fly camera moves with WASD and the right mouse.

use std::rc::Rc;

use std::f32::consts::FRAC_PI_2;

use refugee_engine::glam::{Quat, Vec3};
use refugee_engine::render3d::Renderer3d;
use refugee_engine::scene::textures::{MaterialFactors, PbrMaps, find_maps};
use refugee_engine::scene::emitters::add_emitter_lights;
use refugee_engine::scene::{CameraComponent, LightComponent, Mesh, NodeId, RenderType, SceneGraph, SkinInstance, StaticMeshComponent, Submesh, Transform, Vertex, gltf_import, rfmesh, rfskel};
use refugee_engine::{AppState, ControlId, Environment, FontRole, GameUI, IButton, Input, KeyCode, PostStack, PreFrame, Rect, RayTracing, RayTracingQuality, RtCamera, SmartDraw, Volumetrics, StateContext, ThemeColor};

/// The sky: an HDR environment (CC0, Poly Haven's kloofendal, sharp level). It is the skybox the
/// rasteriser draws, and what the ray tracer's misses see.
// The ambient strength of both the rasteriser and the traced pass, so the two agree on the environment light.
const AMBIENT: f32 = 1.0;
const SKY_FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/earlytest/env/sky");
/// The character of the skeletal variant (the skeletal test's hero), posed on the GPU each frame.
const HERO_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/skeletaltest/hero.rfskel");
/// The scale test: a low-poly house interior (Poly Pizza, CC BY 3.0, see testscenes/LICENSE-NOTE.txt): 278
/// meshes and 20 flat materials, so it measures the ray tracer on many instances rather than on texture work.
const HOUSE_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/testscenes/polypizza_house/house.glb");
/// The classroom's ambient light: indoors, the sky's ambient is turned down, so the lamps and the window's
/// sunlight show (the sky would otherwise light the room as if it were outside).
const REALWORLD_AMBIENT: f32 = 0.0;
/// The window sunlight of the classroom (the only light in the scene: the lamps are off).
const REALWORLD_SUN_INTENSITY: f32 = 2.2;
/// The classroom's own camera (from its glTF: the node renderCam.001, a root node).
const CLASSROOM_CAMERA_POSITION: Vec3 = Vec3::new(2.576_395, 1.094_476, 4.465_751);
const CLASSROOM_CAMERA_ROTATION: Quat = Quat::from_xyzw(0.005_554, 0.127_061, -0.000_713, 0.991_879);
/// The real-world test: Christophe Seux's Classroom (CC0, see testscenes/LICENSE-NOTE.txt): 330 meshes and 78
/// materials with embedded textures, some with normal and metallic-roughness maps.
const CLASSROOM_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/testscenes/classroom2/classroom2.glb");
/// Where the character stands: in front of the cubes, toward the camera, turned from Blender's Z up.
const HERO_POSITION: Vec3 = Vec3::new(0.0, 0.0, 2.6);

use crate::common::{DESIGN, back_button, new_ui, place_back};
use crate::render_test::FlyCamera;

/// How fast the fly camera moves, in scene units per second.
const FLY_SPEED: f32 = 4.0;

/// A box centred on `centre` with half-sizes `half`, with one submesh using `factors` and `maps`.
pub(crate) fn box_mesh(name: &str, centre: Vec3, half: Vec3, factors: MaterialFactors, maps: Option<PbrMaps>) -> Mesh {
    let faces: [(Vec3, Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (Vec3::NEG_X, Vec3::Y, Vec3::NEG_Z),
        (Vec3::Y, Vec3::NEG_Z, Vec3::X),
        (Vec3::NEG_Y, Vec3::Z, Vec3::X),
        (Vec3::Z, Vec3::Y, Vec3::NEG_X),
        (Vec3::NEG_Z, Vec3::Y, Vec3::X),
    ];
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for (normal, up, right) in faces {
        let base = vertices.len() as u32;
        let centre_face = centre + normal * half * normal.abs();
        let u = right * half * right.abs();
        let v = up * half * up.abs();
        for (su, sv, uv) in [(-1.0, -1.0, [0.0, 0.0]), (1.0, -1.0, [1.0, 0.0]), (1.0, 1.0, [1.0, 1.0]), (-1.0, 1.0, [0.0, 1.0])] {
            let p = centre_face + u * su + v * sv;
            vertices.push(Vertex { position: p.into(), normal: normal.into(), uv });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let texture = maps.as_ref().and_then(|m| m.base_color.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let submesh = Submesh { texture, first_index: 0, index_count: indices.len() as u32, maps, alpha_mask: None, factors: Some(factors) };
    Mesh { name: name.into(), vertices, indices, submeshes: vec![submesh] }
}

/// The factors of a textured material: the maps supply the colour, and the metallic and roughness
/// factors scale their maps (or stand in for them when there is no map).
pub(crate) fn textured(metallic: f32, roughness: f32) -> MaterialFactors {
    MaterialFactors { base_color: [1.0; 4], emissive: [0.0; 3], emissive_strength: 1.0, metallic, roughness, transmission: 0.0 }
}

/// The maps of one of the downloaded PBR sets (CC0, from ambientCG), in `assets/pbr/<set>`. `prefix` is
/// the set's file prefix, for example `Wood099_1K-JPG`.
pub(crate) fn pbr_set(set: &str, prefix: &str) -> PbrMaps {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/pbr").join(set).join(format!("{prefix}_Color.jpg"));
    find_maps(&path)
}

/// A square of half-size `half` in the plane z = centre.z, facing +z, with one submesh using `factors`,
/// `maps`, and an alpha mask (`alpha_mask`: the rasteriser's cutoff, times 1000).
fn quad_mesh(name: &str, centre: Vec3, half: f32, factors: MaterialFactors, maps: Option<PbrMaps>, alpha_mask: Option<u16>) -> Mesh {
    let corners = [(-1.0, -1.0, [0.0, 1.0]), (1.0, -1.0, [1.0, 1.0]), (1.0, 1.0, [1.0, 0.0]), (-1.0, 1.0, [0.0, 0.0])];
    let vertices = corners.iter().map(|&(x, y, uv)| Vertex { position: (centre + Vec3::new(x * half, y * half, 0.0)).into(), normal: [0.0, 0.0, 1.0], uv }).collect();
    let indices = vec![0, 1, 2, 0, 2, 3];
    let texture = maps.as_ref().and_then(|m| m.base_color.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let submesh = Submesh { texture, first_index: 0, index_count: 6, maps, alpha_mask, factors: Some(factors) };
    Mesh { name: name.into(), vertices, indices, submeshes: vec![submesh] }
}

/// Adds a box as a node of the scene, with its render type.
pub(crate) fn add_box(scene: &mut SceneGraph, root: NodeId, name: &str, centre: Vec3, half: Vec3, factors: MaterialFactors, maps: PbrMaps, render_type: RenderType) {
    let mesh = Rc::new(box_mesh(name, centre, half, factors, Some(maps)));
    if let Some(id) = scene.add(name, Some(root)) {
        if let Some(node) = scene.get_mut(id) {
            node.add_component(StaticMeshComponent::new(mesh));
        }
        scene.set_render_type(id, render_type);
    }
}

/// The real-world scene: the classroom from its glTF, every mesh traced, lit by a sun that stands in for the
/// file's directional light (the engine does not import KHR_lights_punctual yet), from the file's own camera.
fn build_realworld() -> Result<(SceneGraph, NodeId), String> {
    let nodes = gltf_import::load(CLASSROOM_PATH).map_err(|e| format!("Could not load the classroom: {e}"))?;
    if gltf_import::world_bounds(&nodes).is_none() {
        return Err("the classroom has no geometry".into());
    }
    let mut scene = SceneGraph::new();
    let root = scene.add("Classroom", None).ok_or("no root")?;
    let ids = rfmesh::instantiate(&mut scene, nodes, Some(root)).ok_or("could not add the classroom")?;
    for id in ids {
        scene.set_render_type(id, RenderType::Raytraced);
    }
    // Low and from the window side (the windows are on the room's right): the light comes in along the room.
    let toward_sun = Vec3::new(1.0, 0.3, 0.1).normalize();
    let sun = scene.add("Sun", Some(root)).ok_or("no sun")?;
    if let Some(node) = scene.get_mut(sun) {
        node.transform = Transform::from_matrix(refugee_engine::glam::camera::rh::view::look_at_mat4(toward_sun * 30.0, Vec3::ZERO, Vec3::Y).inverse());
        let mut light = LightComponent::directional(Vec3::new(1.0, 0.9, 0.8), REALWORLD_SUN_INTENSITY);
        light.casts_shadows = true;
        node.add_component(light);
    }
    // The file's own camera (its node is a root node, so its transform is the world one).
    let camera = scene.add("Camera", None).ok_or("no camera")?;
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform { translation: CLASSROOM_CAMERA_POSITION, rotation: CLASSROOM_CAMERA_ROTATION, scale: Vec3::ONE };
        node.add_component(CameraComponent::new(40.0, 0.1, 100.0));
    }
    scene.set_active_camera(Some(camera));
    Ok((scene, camera))
}

/// The scale scene: the house interior from its glTF, every mesh traced, lit by a sun. The camera stands
/// at the house's bounds, looking at its middle.
fn build_scale() -> Result<(SceneGraph, NodeId), String> {
    let nodes = gltf_import::load(HOUSE_PATH).map_err(|e| format!("Could not load the house: {e}"))?;
    let (min, max) = gltf_import::world_bounds(&nodes).ok_or("the house has no geometry")?;
    let mut scene = SceneGraph::new();
    let root = scene.add("House", None).ok_or("no root")?;
    let ids = rfmesh::instantiate(&mut scene, nodes, Some(root)).ok_or("could not add the house")?;
    for id in ids {
        scene.set_render_type(id, RenderType::Raytraced);
    }
    let centre = (min + max) * 0.5;
    let size = (max - min).max_element();
    let toward_sun = Vec3::new(0.3, 0.9, 0.4).normalize();
    let sun = scene.add("Sun", Some(root)).ok_or("no sun")?;
    if let Some(node) = scene.get_mut(sun) {
        node.transform = Transform::from_matrix(refugee_engine::glam::camera::rh::view::look_at_mat4(toward_sun * 30.0, Vec3::ZERO, Vec3::Y).inverse());
        let mut light = LightComponent::directional(Vec3::new(1.0, 0.95, 0.85), 2.2);
        light.casts_shadows = true;
        node.add_component(light);
    }
    let eye = centre + Vec3::new(0.0, size * 0.1, size * 0.6);
    let camera = scene.add("Camera", None).ok_or("no camera")?;
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform::from_matrix(refugee_engine::glam::camera::rh::view::look_at_mat4(eye, centre, Vec3::Y).inverse());
        node.add_component(CameraComponent::new(45.0, 0.05, 1000.0));
    }
    scene.set_active_camera(Some(camera));
    Ok((scene, camera))
}

/// The correctness scene: each feature the tracer must match the rasteriser on has its own object, so the
/// two renders (RT_OFF=1 is the rasteriser's) can be compared region by region. Features: an alpha mask
/// (a quad whose holes show what is behind), glass in front of a cube, a sphere light (soft shadows), and an
/// emissive panel that lights the floor through the emitter lights (`add_emitter_lights`).
fn build_checks() -> (SceneGraph, NodeId) {
    let mut scene = SceneGraph::new();
    let root = scene.add("Raytracing checks", None).expect("root");
    add_box(&mut scene, root, "Floor (tiles)", Vec3::new(0.0, -0.25, 0.0), Vec3::new(8.0, 0.25, 8.0), textured(0.0, 1.0), pbr_set("Tiles141", "Tiles141_1K-JPG"), RenderType::Raytraced);
    // The alpha mask: holes in an orange panel, cut at 0.5. What is behind shows through the holes.
    let mask = PbrMaps { base_color: std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/raytrace_checks/mask/Mask_Color.png"), ..PbrMaps::default() };
    let panel = MaterialFactors { base_color: [1.0; 4], emissive: [0.0; 3], emissive_strength: 1.0, metallic: 0.0, roughness: 1.0, transmission: 0.0 };
    let leaf = quad_mesh("Alpha mask", Vec3::new(-2.0, 1.1, -0.2), 0.9, panel, Some(mask), Some(500));
    if let Some(id) = scene.add("Alpha mask", Some(root)) {
        if let Some(node) = scene.get_mut(id) {
            node.add_component(StaticMeshComponent::new(Rc::new(leaf)));
        }
        scene.set_render_type(id, RenderType::Raytraced);
    }
    // A wood cube: the sphere light's shadow falls from it.
    add_box(&mut scene, root, "Wood cube", Vec3::new(-0.2, 0.6, -1.4), Vec3::splat(0.6), textured(0.0, 1.0), pbr_set("Wood099", "Wood099_1K-JPG"), RenderType::Raytraced);
    // A brick cube, behind the glass.
    add_box(&mut scene, root, "Brick cube", Vec3::new(1.8, 0.6, -0.6), Vec3::splat(0.6), textured(0.0, 1.0), pbr_set("Bricks113A", "Bricks113A_1K-JPG"), RenderType::Raytraced);
    // The glass: a pane in front of the brick cube, tinted green, 90% transmitting.
    let glass = MaterialFactors { base_color: [0.6, 0.9, 0.7, 1.0], emissive: [0.0; 3], emissive_strength: 1.0, metallic: 0.0, roughness: 0.05, transmission: 0.9 };
    let pane = quad_mesh("Glass", Vec3::new(1.8, 1.0, 0.7), 0.9, glass, None, None);
    if let Some(id) = scene.add("Glass", Some(root)) {
        if let Some(node) = scene.get_mut(id) {
            node.add_component(StaticMeshComponent::new(Rc::new(pane)));
        }
        scene.set_render_type(id, RenderType::Raytraced);
    }
    // The emissive panel, high on the back wall: its emitter light lights the floor.
    let emissive = MaterialFactors { base_color: [0.2, 0.2, 0.2, 1.0], emissive: [1.0, 0.8, 0.5], emissive_strength: 4.0, metallic: 0.0, roughness: 1.0, transmission: 0.0 };
    let lamp = quad_mesh("Emissive panel", Vec3::new(0.0, 2.6, -2.4), 0.8, emissive, None, None);
    if let Some(id) = scene.add("Emissive panel", Some(root)) {
        if let Some(node) = scene.get_mut(id) {
            node.add_component(StaticMeshComponent::new(Rc::new(lamp)));
        }
        scene.set_render_type(id, RenderType::Raytraced);
    }
    add_emitter_lights(&mut scene, Some(root), 0.5, 8.0);
    // The sphere light, of radius 0.3: its shadows are soft.
    let sphere = scene.add("Sphere light", Some(root)).expect("sphere light");
    if let Some(node) = scene.get_mut(sphere) {
        node.transform = Transform::from_translation(Vec3::new(-0.8, 2.4, 1.2));
        node.add_component(LightComponent::sphere(Vec3::new(1.0, 0.95, 0.9), 6.0, 12.0, 0.3));
    }
    let camera = scene.add("Camera", None).expect("camera");
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform::from_matrix(refugee_engine::glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 1.8, 6.5), Vec3::new(0.0, 0.9, 0.0), Vec3::Y).inverse());
        node.add_component(CameraComponent::new(45.0, 0.1, 100.0));
    }
    scene.set_active_camera(Some(camera));
    (scene, camera)
}

/// The test scene: the floor, three cubes, a sun, and a point light.
fn build_scene() -> (SceneGraph, NodeId) {
    let mut scene = SceneGraph::new();
    let root = scene.add("Raytracing test", None).expect("root");
    // The floor: a reflective metal, drawn by the rasterizer and traced (its reflections).
    // The floor: tiles, ray traced only, so its shading and shadows are traced.
    add_box(&mut scene, root, "Floor (tiles)", Vec3::new(0.0, -0.25, 0.0), Vec3::new(8.0, 0.25, 8.0), textured(0.0, 1.0), pbr_set("Tiles141", "Tiles141_1K-JPG"), RenderType::Raytraced);
    // A metal cube: rasterized, and its reflection traced.
    add_box(&mut scene, root, "Metal cube", Vec3::new(0.0, 0.8, -1.2), Vec3::splat(0.8), textured(1.0, 1.0), pbr_set("Metal064", "Metal064_1K-JPG"), RenderType::RasterizerRT);
    // A wooden cube: ray traced only.
    add_box(&mut scene, root, "Wood cube (ray traced)", Vec3::new(-1.6, 0.75, 0.0), Vec3::splat(0.75), textured(0.0, 1.0), pbr_set("Wood099", "Wood099_1K-JPG"), RenderType::Raytraced);
    // A brick cube: rasterized and in the ray traced scene.
    add_box(&mut scene, root, "Brick cube", Vec3::new(1.6, 0.6, 0.6), Vec3::new(0.6, 0.6, 0.6), textured(0.0, 1.0), pbr_set("Bricks113A", "Bricks113A_1K-JPG"), RenderType::RasterizerRT);

    // The sun, from the upper right.
    let toward_sun = Vec3::new(0.4, 0.8, 0.5).normalize();
    let sun = scene.add("Sun", Some(root)).expect("sun");
    if let Some(node) = scene.get_mut(sun) {
        node.transform = Transform::from_matrix(refugee_engine::glam::camera::rh::view::look_at_mat4(toward_sun * 30.0, Vec3::ZERO, Vec3::Y).inverse());
        let mut light = LightComponent::directional(Vec3::new(1.0, 0.95, 0.85), 2.2);
        light.casts_shadows = true;
        node.add_component(light);
    }
    // A point light above the cubes.
    let lamp = scene.add("Lamp", Some(root)).expect("lamp");
    if let Some(node) = scene.get_mut(lamp) {
        node.transform = Transform::from_translation(Vec3::new(0.0, 2.6, 2.0));
        node.add_component(LightComponent::point(Vec3::new(1.0, 0.9, 0.8), 6.0, 12.0));
    }

    // The camera.
    let eye = Vec3::new(0.0, 2.2, 6.5);
    let camera = scene.add("Camera", None).expect("camera");
    if let Some(node) = scene.get_mut(camera) {
        node.transform = Transform::from_matrix(refugee_engine::glam::camera::rh::view::look_at_mat4(eye, Vec3::new(0.0, 0.5, 0.0), Vec3::Y).inverse());
        node.add_component(CameraComponent::new(45.0, 0.1, 100.0));
    }
    scene.set_active_camera(Some(camera));
    (scene, camera)
}

/// Adds the skeletal test's character, under a node that stands it on the floor (Blender's Z up to Y up).
/// Its render type is Raytraced: the character is shaded and shadowed by the ray tracer.
fn add_character(scene: &mut SceneGraph) -> Result<NodeId, String> {
    let hero = rfskel::load(HERO_PATH).map_err(|e| format!("Could not load {HERO_PATH}: {e}"))?;
    let root = scene.add("Character", None).ok_or("no node for the character")?;
    if let Some(node) = scene.get_mut(root) {
        node.transform = Transform { translation: HERO_POSITION, rotation: Quat::from_rotation_x(-FRAC_PI_2), scale: Vec3::ONE };
    }
    let id = rfskel::instantiate(scene, hero, Some(root)).ok_or("could not add the character")?;
    scene.set_render_type(id, RenderType::Raytraced);
    Ok(id)
}

pub struct StateRaytrace {
    ui: Option<GameUI>,
    back: std::rc::Rc<std::cell::Cell<bool>>,
    back_id: Option<ControlId>,
    scene: Option<SceneGraph>,
    camera: Option<NodeId>,
    fly: Option<FlyCamera>,
    renderer: Option<Renderer3d>,
    aspect: f32,
    report: Option<String>,
    /// Frame timing for the console: frames and seconds since the last report.
    fps_frames: u32,
    fps_time: f32,
    /// The sky (see `SKY_FOLDER`), loaded when the test starts.
    environment: Option<Environment>,
    /// The ray tracing quality preset (Q cycles it; RT_QUALITY=low|medium|high|ultra sets the start).
    rt_quality: RayTracingQuality,
    q_was_down: bool,
    /// The preset buttons' request (set by a click, applied in on_update), and the buttons.
    quality_request: Rc<std::cell::Cell<Option<RayTracingQuality>>>,
    quality_buttons: Vec<ControlId>,
    /// The correctness variant (see `build_checks`).
    checks: bool,
    /// The scale variant: the house interior, all of it traced (see `HOUSE_PATH`).
    scale: bool,
    /// The real-world variant: the classroom, all of it traced (see `CLASSROOM_PATH`).
    realworld: bool,
    /// The skeletal variant: the character's node, and its keys (N plays the next animation, Space pauses).
    skeletal: bool,
    hero: Option<NodeId>,
    n_was_down: bool,
    space_was_down: bool,
    paused: bool,
}

impl StateRaytrace {
    pub fn new() -> Self {
        Self {
            ui: None,
            back: std::rc::Rc::new(std::cell::Cell::new(false)),
            back_id: None,
            scene: None,
            camera: None,
            fly: None,
            renderer: None,
            aspect: 16.0 / 9.0,
            report: None,
            fps_frames: 0,
            fps_time: 0.0,
            environment: None,
            rt_quality: match std::env::var("RT_QUALITY").as_deref() {
                Ok("low") => RayTracingQuality::Low,
                Ok("medium") => RayTracingQuality::Medium,
                Ok("ultra") => RayTracingQuality::Ultra,
                _ => RayTracingQuality::High,
            },
            q_was_down: false,
            quality_request: Rc::new(std::cell::Cell::new(None)),
            quality_buttons: Vec::new(),
            checks: false,
            scale: false,
            realworld: false,
            skeletal: false,
            hero: None,
            n_was_down: false,
            space_was_down: false,
            paused: false,
        }
    }

    /// The ambient strength of this scene, shared by the rasteriser and the traced pass.
    fn ambient(&self) -> f32 {
        if self.realworld { REALWORLD_AMBIENT } else { AMBIENT }
    }

    /// The real-world variant: the classroom, traced (see `build_realworld`).
    pub fn with_realworld() -> Self {
        Self { realworld: true, ..Self::new() }
    }

    /// The scale variant: the house interior, traced (see `build_scale`).
    pub fn with_scale() -> Self {
        Self { scale: true, ..Self::new() }
    }

    /// The correctness variant: alpha masks, glass, a sphere light and an emitter, one feature each.
    pub fn with_checks() -> Self {
        Self { checks: true, ..Self::new() }
    }

    /// The variant with the skeletal test's character standing in front of the cubes.
    pub fn with_character() -> Self {
        Self { skeletal: true, ..Self::new() }
    }

    /// The playing clip: (name, its number, how many there are, seconds in, its length, paused).
    fn clip_status(&mut self) -> Option<(String, usize, usize, f32, f32)> {
        let hero = self.hero?;
        let skeletal = self.scene.as_mut()?.get_mut(hero)?.skeletal_mut()?;
        let index = skeletal.current_clip()?;
        let clip = &skeletal.skinned().clips[index];
        Some((clip.name.clone(), index, skeletal.skinned().clips.len(), skeletal.time(), clip.duration()))
    }
}

impl AppState for StateRaytrace {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        self.back_id = Some(back_button(&mut ui, &*ctx.theme(), &self.back));
        // One button per ray tracing quality preset, along the bottom left: click one to switch to it.
        let height = ctx.theme().metrics().button_height;
        for quality in RayTracingQuality::ALL {
            let request = self.quality_request.clone();
            let id = ui.add(IButton::new(quality.name()).sized(120.0, height).on_click(move || request.set(Some(quality))));
            self.quality_buttons.push(id);
        }
        self.ui = Some(ui);
        match Environment::load(ctx.graphics(), SKY_FOLDER) {
            Ok(env) => self.environment = Some(env),
            Err(error) => self.report = Some(format!("could not load the sky: {error}")),
        }
        let (mut scene, camera) = if self.realworld {
            match build_realworld() {
                Ok(built) => built,
                Err(error) => {
                    self.report = Some(error);
                    build_scene()
                }
            }
        } else if self.scale {
            match build_scale() {
                Ok(built) => built,
                Err(error) => {
                    self.report = Some(error);
                    build_scene()
                }
            }
        } else if self.checks {
            build_checks()
        } else {
            build_scene()
        };
        if self.skeletal {
            match add_character(&mut scene) {
                Ok(hero) => self.hero = Some(hero),
                Err(error) => self.report = Some(error),
            }
        }
        // RT_OFF=1 draws every node with the rasterizer alone (to time the ray traced pass).
        if std::env::var("RT_OFF").is_ok_and(|v| v != "0") {
            for id in scene.nodes_in_order() {
                scene.set_render_type(id, RenderType::Rasterizer);
            }
        }
        if let Some(node) = scene.get(camera) {
            // The fly camera starts where the camera is and looks where it looks (the classroom's own view).
            let target = if self.realworld { node.transform.translation + node.transform.rotation * Vec3::NEG_Z } else { Vec3::new(0.0, 0.5, 0.0) };
            self.fly = Some(FlyCamera::look_at(node.transform.translation, target));
        }
        self.camera = Some(camera);
        self.scene = Some(scene);
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        self.fps_frames += 1;
        self.fps_time += input.delta_time();
        if self.fps_time >= 2.0 {
            println!("[fps] {:.1} fps, {:.2} ms per frame (raytracing test)", self.fps_frames as f32 / self.fps_time, self.fps_time * 1000.0 / self.fps_frames as f32);
            self.fps_frames = 0;
            self.fps_time = 0.0;
        }
        if let (Some(ui), Some(id)) = (&mut self.ui, self.back_id) {
            ui.update(input);
            place_back(ui, id);
            // The preset buttons, in a row from the bottom left.
            let screen = ui.bounds();
            for (k, &button) in self.quality_buttons.iter().enumerate() {
                ui.with_control(button, |b| {
                    let (_, h) = b.size();
                    b.set_position(24.0 + k as f32 * 130.0, screen.bottom() - h - 24.0);
                });
            }
        }
        if let Some(quality) = self.quality_request.take() {
            self.rt_quality = quality;
            println!("[raytrace] quality: {}", quality.name());
        }
        if let (Some(fly), Some(camera), Some(scene)) = (&mut self.fly, self.camera, &mut self.scene) {
            // LAB_FROZEN_CAMERA=1 keeps the camera where it starts (for comparable captures).
            if std::env::var("LAB_FROZEN_CAMERA").is_err() {
                fly.update(input, input.delta_time(), FLY_SPEED);
            }
            if let Some(node) = scene.get_mut(camera) {
                node.transform = Transform { translation: fly.position, rotation: fly.rotation(), scale: Vec3::ONE };
            }
        }
        // Q cycles the ray tracing quality preset (Low, Medium, High, Ultra), and says which is on.
        let q = input.key_down(KeyCode::KeyQ);
        if q && !self.q_was_down {
            self.rt_quality = self.rt_quality.next();
            println!("[raytrace] quality: {}", self.rt_quality.name());
        }
        self.q_was_down = q;
        // N plays the character's next animation (from its start); Space pauses and resumes.
        let next = input.key_down(KeyCode::KeyN);
        let space = input.key_down(KeyCode::Space);
        if let (Some(scene), Some(hero)) = (&mut self.scene, self.hero) {
            if let Some(skeletal) = scene.get_mut(hero).and_then(|n| n.skeletal_mut()) {
                if next && !self.n_was_down {
                    let count = skeletal.skinned().clips.len();
                    if count > 0 {
                        let following = skeletal.current_clip().map_or(0, |i| (i + 1) % count);
                        skeletal.play_index(following);
                    }
                }
                if space && !self.space_was_down {
                    self.paused = !self.paused;
                }
                skeletal.speed = if self.paused { 0.0 } else { 1.0 };
            }
        }
        self.n_was_down = next;
        self.space_was_down = space;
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
        // The shadow maps: the point lights' cubes, and the sun's cascades around the camera.
        let (Some(renderer), Some(scene)) = (&mut self.renderer, &self.scene) else { return };
        // The character is posed first: the shadow maps and the ray traced structures read its posed vertices.
        if self.hero.is_some() {
            if let Err(error) = renderer.skin_meshes(frame, scene) {
                eprintln!("[raytrace] skinning failed: {error}");
            }
        }
        match renderer.begin_shadows(frame) {
            Ok(mut shadows) => {
                scene.render_shadows(&mut shadows);
                shadows.finish();
            }
            Err(error) => eprintln!("[raytrace] point light shadows could not be drawn: {error}"),
        }
        if let Some(node) = self.camera.and_then(|id| scene.get(id)) {
            if let Some(lens) = node.camera() {
                let world = node.world();
                let view = refugee_engine::ShadowView {
                    position: world.w_axis.truncate(),
                    forward: world.transform_vector3(-Vec3::Z).normalize_or_zero(),
                    fov_y: lens.fov_y,
                    aspect: self.aspect,
                    distance: 45.0,
                };
                // The character moves every frame, so the sun's shadows are redrawn whole.
                if let Err(error) = renderer.update_directional_shadows(frame, scene, &view, self.hero.is_some()) {
                    eprintln!("[raytrace] the sun's shadows could not be drawn: {error}");
                }
            }
        }
    }

    fn on_post(&mut self, post: &mut PostStack) {
        // The ray traced scene is built from the scene and the camera, before the frame is recorded.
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
        let renderer = self.renderer.as_ref();
        // The volumetric haze takes the sun from the renderer (it needs the cascades this frame's shadow pass made).
        let sun = renderer.and_then(|r| r.sun_volume(scene));
        if let Some(volume) = post.get_mut::<Volumetrics>() {
            volume.prepare(rt_camera, sun);
        }
        if let Some(rt) = post.get_mut::<RayTracing>() {
            rt.set_environment(self.environment.as_ref().map(|env| env.cube().clone()));
            rt.set_quality(self.rt_quality);
            rt.set_ambient(self.ambient());
            // A skinned character's structures are built over its posed vertices (see skin_meshes).
            if let Err(error) = rt.prepare(scene, rt_camera, &|instance: &SkinInstance| renderer.and_then(|r| r.posed_address(instance))) {
                eprintln!("[raytrace] the ray traced scene could not be built: {error}");
            }
        }
    }

    fn on_render(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        sd.draw_rect(Rect::new(0.0, 0.0, DESIGN.0, DESIGN.1), theme.color(ThemeColor::Background));
        let mut drew = false;
        let ambient = self.ambient();
        if let (Some(scene), Some(renderer)) = (&self.scene, &mut self.renderer) {
            let aspect = sd.width() / sd.height();
            let mut frame = renderer.begin(sd);
            frame.set_ambient(ambient);
            // The same environment the traced pass uses, so the rasteriser lights the scene from it too.
            if let Some(env) = &self.environment {
                if let Err(error) = frame.use_environment(env) {
                    eprintln!("[raytrace] the environment could not be used: {error}");
                }
            }
            if !scene.render(&mut frame, aspect) {
                eprintln!("[raytrace] the scene has no camera");
            }
            // The skybox: the sky behind the scene, drawn where nothing covers it.
            if let Some(env) = &self.environment {
                if let Err(error) = frame.show_sky(env).and_then(|_| frame.draw_sky()) {
                    eprintln!("[raytrace] the sky could not be drawn: {error}");
                }
            }
            // The glass (rasterised only when the node is not traced): blended over what is drawn.
            if let Err(error) = frame.draw_glass() {
                eprintln!("[raytrace] the glass could not be drawn: {error}");
            }
            drew = true;
        }
        if drew {
            sd.begin();
        }
    }

    /// The text and the UI are drawn here, on top of the scene and the ray traced composite: the composite writes the
    /// whole picture, so anything drawn in `on_render` would be overwritten.
    fn on_overlay(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        if let Some(font) = theme.font(FontRole::Title) {
            let line = match &self.report {
                Some(report) => report.clone(),
                None if self.realworld => "Raytraced Realworld test: the classroom, traced".to_string(),
                None if self.scale => "Raytracing Scale Test: the house interior, traced".to_string(),
                None if self.skeletal => "Raytracing Skeletal Test: a skinned character, traced, among the cubes. N: next animation, Space: pause".to_string(),
                None => "Raytracing Test: wood (traced only), metal, brick and tiles floor. PBR sets from ambientCG (CC0).".to_string(),
            };
            sd.draw_text(font, &line, 40.0, 30.0, theme.color(ThemeColor::Text));
            if self.scale {
                sd.draw_text(font, "Raytracing Scale Test: a low-poly house interior, every mesh traced (CC BY 3.0, Poly Pizza)", 40.0, 56.0, theme.color(ThemeColor::Text));
            }
            if self.skeletal {
                let clip = match self.clip_status() {
                    Some((name, index, count, time, length)) => format!(
                        "Animation: {name} ({} of {count})  {time:.2} / {length:.2} s{}",
                        index + 1,
                        if self.paused { ", paused" } else { "" }
                    ),
                    None => "Animation: none".to_string(),
                };
                sd.draw_text(font, &clip, 40.0, 64.0, theme.color(ThemeColor::Text));
            }
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
