//! A level on screen: its scene graph, the things in it that move (moths, petals, the shard, flickering tech), the camera
//! and the player's figure.

use std::path::Path;

use nano_engine::glam::{Mat4, Quat, Vec2, Vec3};
use nano_engine::scene::rfscene::{self, SceneFile, SceneInstance};
use std::rc::Rc;

use nano_engine::scene::textures::MaterialFactors;
use nano_engine::scene::{CameraComponent, Mesh, NodeId, SceneGraph, StaticMeshComponent, Submesh, Transform, Vertex};
use nano_engine::serde_json::Value;
use nano_engine::{Sky, Sun};

use super::camera::View;
use super::character::Character;
use super::world::{SHARD_FLIGHT, ShardState, World};

pub const NEAR: f32 = 0.3;
pub const FAR: f32 = 3000.0;
/// The bloom's petals lie this far from upright, closed and open (degrees).
const PETAL_CLOSED: f32 = 12.0;
const PETAL_OPEN: f32 = 74.0;
const BLOOM_TIME: f32 = 1.6;
/// Moths flee from him within this distance.
const SCARE: f32 = 2.8;

/// How strongly each plant sways in the wind, by the start of its mesh's name.
fn wind_strength(mesh: &str) -> f32 {
    const PLANTS: [(&str, f32); 7] =
        [("Grass_", 1.4), ("Fern_", 1.0), ("Broad_", 0.9), ("Flower_", 0.8), ("Palm_", 0.9), ("Tree_", 0.6), ("VinesRoof", 0.8)];
    PLANTS.iter().find(|(name, _)| mesh.starts_with(name)).map_or(0.0, |(_, s)| *s)
}

/// A node as the export placed it: Blender's coordinates under the scene's root, (x, away from the camera, up).
#[derive(Clone, Copy)]
struct Placed {
    id: NodeId,
    home: Transform,
}

enum Animated {
    Moth { node: Placed, offset: Vec3, velocity: Vec3, phase: f32 },
    Flicker { node: Placed, intensity: f32, phase: f32 },
    Petal { node: Placed, bloom: u32, spoke: f32 },
    BloomLight { node: Placed, bloom: u32, intensity: f32, heart: bool },
    ShardMesh { node: Placed, shard: u32 },
    ShardLight { node: Placed, shard: u32, intensity: f32 },
}

pub struct LevelView {
    pub graph: SceneGraph,
    pub instance: SceneInstance,
    pub sky: Option<Sky>,
    pub ambient: f32,
    camera: NodeId,
    character: Character,
    /// Each vine's segments, in the world's order: a node per rigid body.
    vines: Vec<Vec<NodeId>>,
    animated: Vec<Animated>,
    time: f32,
}

fn prop(props: &nano_engine::serde_json::Map<String, Value>, key: &str) -> f32 {
    props.get(key).and_then(Value::as_f64).unwrap_or(0.0) as f32
}

/// A flicker's brightness (0..1) at `t`: mostly on, with quick broken stretches.
fn flicker(t: f32, phase: f32) -> f32 {
    let wave = (t * 13.0 + phase * 7.0).sin() * (t * 7.3 + phase).sin() * (t * 2.1 + phase * 3.0).sin();
    if wave > 0.25 { 0.15 } else { 0.85 + 0.15 * (t * 31.0 + phase).sin() }
}

impl LevelView {
    pub fn load(folder: &Path, assets: &Path, file: &SceneFile) -> Result<Self, String> {
        let mut graph = SceneGraph::new();
        let instance = rfscene::instantiate(&mut graph, folder, file).map_err(|e| e.to_string())?;
        for name in &instance.skipped {
            eprintln!("[gameplay] not loaded: {name}");
        }
        let (mut sky, mut ambient) = (None, 1.0);
        if let Some(scene_sky) = &instance.settings.sky {
            let mut settings = scene_sky.settings.clone();
            // The spec's two suns: the large golden one, and its small white companion.
            if let Some(second) = settings.suns.get_mut(1) {
                *second = Sun { colour: Vec3::new(0.92, 0.95, 1.0), radius: 0.45, ..*second };
            }
            sky = Some(Sky::with_settings(settings));
            ambient = scene_sky.ambient;
        }

        let mut animated = Vec::new();
        for (index, source) in file.nodes.iter().enumerate() {
            let (Some(props), Some(id)) = (&source.props, instance.nodes[index]) else { continue };
            if props.get("noshadow").is_some() {
                graph.set_casts_shadows(id, false);
            }
            let Some(kind) = props.get("type").and_then(Value::as_str) else { continue };
            let Some(home) = graph.get(id).map(|n| n.transform) else { continue };
            let node = Placed { id, home };
            let intensity = graph.get_mut(id).and_then(|n| n.light_mut()).map_or(0.0, |l| l.intensity);
            let phase = index as f32 * 1.618;
            let number = prop(props, "id") as u32;
            let item = match kind {
                "moth" => Animated::Moth { node, offset: Vec3::ZERO, velocity: Vec3::ZERO, phase },
                "flicker" => Animated::Flicker { node, intensity, phase },
                "bloom_petal" => Animated::Petal { node, bloom: number, spoke: prop(props, "spoke") },
                "bloom_light" => Animated::BloomLight { node, bloom: number, intensity, heart: false },
                "bloom_heart" => Animated::BloomLight { node, bloom: number, intensity: 0.0, heart: true },
                "shard_mesh" => Animated::ShardMesh { node, shard: number },
                "shard_light" => Animated::ShardLight { node, shard: number, intensity },
                _ => continue,
            };
            animated.push(item);
        }

        let character = Character::new(&mut graph, assets)?;
        let mut vines = Vec::new();
        for (index, spec) in world_vines(file).iter().enumerate() {
            let length = spec.length / spec.segments.max(2) as f32;
            let mesh = Rc::new(vine_mesh(length, index as u32));
            let mut nodes = Vec::new();
            for i in 0..spec.segments.max(2) {
                let node = graph.add(format!("vine {index} segment {i}"), None).ok_or("cannot add a vine")?;
                graph.get_mut(node).ok_or("cannot add a vine")?.add_component(StaticMeshComponent::new(Rc::clone(&mesh)));
                nodes.push(node);
            }
            vines.push(nodes);
        }
        let camera = graph.add("game camera", None).ok_or("cannot add the camera")?;
        graph.get_mut(camera).ok_or("cannot add the camera")?.add_component(CameraComponent::new(35.0, NEAR, FAR));
        graph.set_active_camera(Some(camera));
        Ok(Self { graph, instance, sky, ambient, camera, character, vines, animated, time: 0.0 })
    }

    /// Marks the plants that sway; call once the renderer exists.
    pub fn set_wind(&self, renderer: &mut nano_engine::Renderer3d) {
        for id in self.graph.nodes_in_order() {
            let Some(node) = self.graph.get(id) else { continue };
            for drawn in node.components().iter().filter_map(|c| c.as_static_mesh()) {
                renderer.set_mesh_wind(&drawn.mesh, wind_strength(&drawn.mesh.name));
            }
        }
    }

    /// Brings the picture up to date with the world.
    pub fn update(&mut self, world: &World, dt: f32) {
        self.time += dt;
        let t = self.time;
        let player = world.player.position;

        for item in &mut self.animated {
            match item {
                Animated::Moth { node, offset, velocity, phase } => {
                    let home = Vec2::new(node.home.translation.x, node.home.translation.z);
                    let at = home + Vec2::new(offset.x, offset.z);
                    let away = at - (player + Vec2::new(0.0, 0.9));
                    let near = (1.0 - away.length() / SCARE).max(0.0);
                    // Pushed away and up while he is close, drawn back home once he has gone.
                    let flee = away.normalize_or_zero() * near * 14.0;
                    *velocity += Vec3::new(flee.x, (phase.sin()) * near * 4.0, flee.y + near * 6.0) * dt;
                    *velocity -= (*offset * 0.9 + *velocity * 1.6) * dt;
                    *offset += *velocity * dt;
                    let drift = Vec3::new(
                        (t * 0.7 + *phase).sin() * 0.25,
                        (t * 0.5 + *phase * 2.0).sin() * 0.2,
                        (t * 0.9 + *phase * 3.0).sin() * 0.16,
                    );
                    let beat = 0.25 + 0.75 * (t * 17.0 + *phase * 5.0).sin().abs();
                    if let Some(n) = self.graph.get_mut(node.id) {
                        n.transform.translation = node.home.translation + *offset + drift;
                        n.transform.scale = Vec3::new(beat, 1.0, 1.0);
                    }
                }
                Animated::Flicker { node, intensity, phase } => {
                    let level = flicker(t, *phase);
                    if let Some(light) = self.graph.get_mut(node.id).and_then(|n| n.light_mut()) {
                        light.intensity = *intensity * level;
                    } else {
                        self.graph.set_visible(node.id, level > 0.5);
                    }
                }
                Animated::Petal { node, bloom, spoke } => {
                    let open = opened(world, *bloom);
                    let tilt = (PETAL_CLOSED + (PETAL_OPEN - PETAL_CLOSED) * open).to_radians();
                    if let Some(n) = self.graph.get_mut(node.id) {
                        n.transform.rotation = Quat::from_rotation_z(*spoke) * Quat::from_rotation_x(tilt);
                    }
                }
                Animated::BloomLight { node, bloom, intensity, heart } => {
                    let open = opened(world, *bloom);
                    if *heart {
                        if let Some(n) = self.graph.get_mut(node.id) {
                            n.transform.scale = node.home.scale * (0.6 + 0.4 * open + 0.06 * (t * 2.0).sin() * open);
                        }
                    } else if let Some(light) = self.graph.get_mut(node.id).and_then(|n| n.light_mut()) {
                        light.intensity = *intensity * (0.12 + 0.88 * open);
                    }
                }
                Animated::ShardMesh { node, shard } => {
                    let position = shard_position(world, *shard, node.home.translation);
                    self.graph.set_visible(node.id, position.is_some());
                    if let (Some(position), Some(n)) = (position, self.graph.get_mut(node.id)) {
                        n.transform.translation = position;
                        n.transform.rotation = Quat::from_rotation_z(t * 4.0);
                    }
                }
                Animated::ShardLight { node, shard, intensity } => {
                    let position = shard_position(world, *shard, node.home.translation);
                    if let Some(n) = self.graph.get_mut(node.id) {
                        if let Some(position) = position {
                            n.transform.translation = position;
                        }
                        if let Some(light) = n.light_mut() {
                            light.intensity = if position.is_some() { *intensity } else { 0.0 };
                        }
                    }
                }
            }
        }

        // the vines: each segment where its body is
        for (nodes, rope) in self.vines.iter().zip(&world.vines) {
            for (node, (top, angle)) in nodes.iter().zip(rope.segment_poses()) {
                if let Some(n) = self.graph.get_mut(*node) {
                    n.transform = Transform { translation: Vec3::new(top.x, top.y, 0.0), rotation: Quat::from_rotation_z(angle), scale: Vec3::ONE };
                }
            }
        }

        self.character.update(&mut self.graph, world, dt);
        self.place_camera(world.camera.view());
        self.graph.update(dt);
    }

    fn place_camera(&mut self, view: View) {
        if let Some(node) = self.graph.get_mut(self.camera) {
            let look = nano_engine::glam::camera::rh::view::look_at_mat4(view.eye, view.eye + view.forward, Vec3::Y);
            node.transform = Transform::from_matrix(look.inverse());
            if let Some(lens) = node.camera_mut() {
                lens.fov_y = view.fov_y;
            }
        }
    }

    pub fn camera(&self) -> Option<(Mat4, CameraComponent)> {
        let node = self.graph.get(self.camera)?;
        Some((node.world(), *node.camera()?))
    }
}

/// How far open rest bloom `id` is (0 to 1).
fn opened(world: &World, id: u32) -> f32 {
    let index = world.level.rest_blooms.iter().position(|b| b.id == id);
    let since = index.and_then(|i| world.blooms[i]).map_or(0.0, |at| ((world.time - at) / BLOOM_TIME).clamp(0.0, 1.0));
    since * since * (3.0 - 2.0 * since)
}

/// Where a shard is while it floats to him (in Blender's coordinates), or `None` when it is not to be seen.
fn shard_position(world: &World, id: u32, origin: Vec3) -> Option<Vec3> {
    let index = world.level.shards.iter().position(|s| s.id == id)?;
    let ShardState::Flying(t) = world.shards[index] else { return None };
    let u = (t / SHARD_FLIGHT).clamp(0.0, 1.0);
    let s = u * u * (3.0 - 2.0 * u);
    let p = &world.player;
    let hand = Vec3::new(p.position.x + p.facing * 0.35, 0.0, p.position.y + 1.15);
    Some(origin.lerp(hand, s) + Vec3::new(0.0, 0.0, (u * std::f32::consts::PI).sin() * 0.7))
}

/// The vines the level places (the world builds its ropes from the same list, so the two match by index).
fn world_vines(file: &SceneFile) -> Vec<super::vine::VineSpec> {
    super::level::Level::from_scene(file).map(|l| l.vines).unwrap_or_default()
}

/// A vine segment `length` long hanging down from its origin: a woody, slightly twisted stem, thinner at the bottom, with
/// a pair of leaves (both sides drawn). `seed` varies the leaves from vine to vine.
fn vine_mesh(length: f32, seed: u32) -> Mesh {
    const SIDES: usize = 8;
    let (top_r, bottom_r) = (super::vine::RADIUS * 1.15, super::vine::RADIUS * 0.95);
    let mut vertices = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    // the stem: two rings, a little overlap at each end so the joints do not show gaps as they bend
    for (y, r, v) in [(0.04, top_r, 0.0), (-length - 0.04, bottom_r, 1.0)] {
        for i in 0..=SIDES {
            let a = i as f32 / SIDES as f32 * std::f32::consts::TAU;
            let (sin, cos) = a.sin_cos();
            vertices.push(Vertex { position: [sin * r, y, cos * r], normal: [sin, 0.0, cos], uv: [i as f32 / SIDES as f32, v] });
        }
    }
    let ring = (SIDES + 1) as u32;
    for i in 0..SIDES as u32 {
        let (t0, t1, b0, b1) = (i, i + 1, ring + i, ring + i + 1);
        indices.extend([b0, b1, t1, b0, t1, t0]);
    }
    let stem_count = indices.len() as u32;
    // the leaves: a diamond each side, facing the camera and away
    let side = if seed % 2 == 0 { 1.0 } else { -1.0 };
    for (k, (at, s)) in [(0.3, side), (0.72, -side)].into_iter().enumerate() {
        let y = -length * at;
        let size = 1.0 + 0.15 * ((seed as usize + k) % 3) as f32;
        let outline = [(0.0, y), (s * 0.13 * size, y - 0.08 * size), (s * 0.3 * size, y - 0.03 * size), (s * 0.14 * size, y + 0.06 * size)];
        // counter-clockwise seen from the camera (+z) for the front
        let area: f32 = (0..4).map(|i| outline[i].0 * outline[(i + 1) % 4].1 - outline[(i + 1) % 4].0 * outline[i].1).sum();
        let front: Vec<usize> = if area > 0.0 { vec![0, 1, 2, 3] } else { vec![3, 2, 1, 0] };
        for (normal, order) in [(1.0, front.clone()), (-1.0, front.iter().rev().copied().collect::<Vec<_>>())] {
            let first = vertices.len() as u32;
            for &i in &order {
                let (x, y) = outline[i];
                vertices.push(Vertex { position: [x, y, 0.06 * normal], normal: [0.0, 0.0, normal], uv: [0.5, 0.5] });
            }
            indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
        }
    }
    let material = |colour: [f32; 3], roughness: f32| {
        let mut factors = MaterialFactors::for_maps(None);
        factors.base_color = [colour[0], colour[1], colour[2], 1.0];
        factors.roughness = roughness;
        factors.metallic = 0.0;
        Some(factors)
    };
    let submeshes = vec![
        Submesh { texture: String::new(), first_index: 0, index_count: stem_count, maps: None, alpha_mask: None, factors: material([0.16, 0.12, 0.05], 0.85) },
        Submesh {
            texture: String::new(),
            first_index: stem_count,
            index_count: indices.len() as u32 - stem_count,
            maps: None,
            alpha_mask: None,
            factors: material([0.08, 0.2, 0.04], 0.6),
        },
    ];
    Mesh { name: "VineRope".into(), vertices, indices, submeshes }
}
