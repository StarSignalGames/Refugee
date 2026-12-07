//! [`SceneGraph`]: a tree of [`GraphNode`]s. Each node has a transform (relative to its parent)
//! and a list of components. The graph updates every node's world transform and component, and
//! renders the active camera's view.
//!
//! Frame order: [`SceneGraph::update`], then [`SceneGraph::render`]. Render reads the world
//! transforms that update computed, so call update first each frame.

use glam::{Mat4, Quat, Vec3};

use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;

use super::components::{CameraComponent, Component, LightComponent, LightData, LightKind};
use crate::render3d::clusters;
use std::rc::Rc;

use super::mesh::Mesh;
use super::render::{DrawItem, DrawList, Movement, Pass, RenderSink, SkinnedDrawItem};

/// The view of each cube face (forward, up) for a point light's shadow map, in Vulkan's face
/// order: +X, -X, +Y, -Y, +Z, -Z. Derived from the cube-map sampling table (each face's image
/// has world "up" at the top row). Vulkan cube maps are mirrored relative to a right-handed
/// camera, so the shadow projection also mirrors x (see `render_shadows`).
const SHADOW_FACES: [(Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::Y),
    (Vec3::NEG_X, Vec3::Y),
    (Vec3::Y, Vec3::NEG_Z),
    (Vec3::NEG_Y, Vec3::Z),
    (Vec3::Z, Vec3::Y),
    (Vec3::NEG_Z, Vec3::Y),
];

/// View and projection of one face of a point light's shadow cube (face in Vulkan order).
/// 90 degrees square, near at a thousandth of the range, far at the range. The projection mirrors
/// x: Vulkan samples cube faces left-handed, and a right-handed camera would render them mirrored.
fn shadow_face_camera(position: Vec3, range: f32, face: usize) -> (Mat4, Mat4) {
    let (forward, up) = SHADOW_FACES[face];
    let view = glam::camera::rh::view::look_at_mat4(position, position + forward, up);
    let projection = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0))
        * glam::camera::rh::proj::vulkan::perspective(FRAC_PI_2, 1.0, range * 0.001, range);
    (view, projection)
}

/// Identifies a node in a [`SceneGraph`]. Ids are not reused while the old one is still in
/// use: after a node is removed, its id stops resolving, even if its slot is reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId {
    index: u32,
    generation: u32,
}

/// How a node is rendered. [`Rasterizer`](Self::Rasterizer) is drawn by the rasterizer, as usual.
/// [`Raytraced`](Self::Raytraced) is drawn by the ray tracer only (it is not rasterized, so it casts
/// no rasterized shadow). [`RasterizerRT`](Self::RasterizerRT) is rasterized as usual and also takes
/// part in the ray traced scene, so it receives and casts ray traced shadows and reflections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RenderType {
    #[default]
    Rasterizer,
    Raytraced,
    RasterizerRT,
}

impl RenderType {
    /// Whether the rasterizer draws the node.
    pub fn rasterized(self) -> bool {
        self != RenderType::Raytraced
    }

    /// Whether the node is part of the ray traced scene.
    pub fn raytraced(self) -> bool {
        self != RenderType::Rasterizer
    }
}

/// Position, rotation and scale, relative to the parent. Applied as scale, then rotation, then
/// translation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self { translation: Vec3::ZERO, rotation: Quat::IDENTITY, scale: Vec3::ONE }
    }
}

impl Transform {
    pub fn from_translation(translation: Vec3) -> Self {
        Self { translation, ..Self::default() }
    }

    pub fn to_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    /// The transform equal to `m`. Only exact when `m` has no shear; the decomposition is
    /// approximate otherwise.
    pub fn from_matrix(m: Mat4) -> Self {
        let (scale, rotation, translation) = m.to_scale_rotation_translation();
        Self { translation, rotation, scale }
    }
}

/// A node in the scene: a name, a transform, its components, and its place in the tree.
pub struct GraphNode {
    pub name: String,
    /// Local transform, relative to the parent.
    pub transform: Transform,
    /// Whether the node moves (see [`Movement`]). Dynamic unless set otherwise.
    pub movement: Movement,
    /// How long a dynamic node has held still, and whether it has been still long enough to be
    /// treated as static for shadows (it wakes the moment it moves).
    still_time: f32,
    sleeping: bool,
    previous_world: Mat4,
    /// World transform as of the update before the last one (for the motion pass).
    prior_world: Mat4,
    /// Whether `update` has run for this node.
    updated: bool,
    /// Hidden nodes (and their children) are not drawn, lit or shadowed. They still update.
    hidden: bool,
    /// Whether the node's meshes cast shadows (a lamp's shade, for one, should not shadow its own
    /// lamp). Set with [`SceneGraph::set_casts_shadows`].
    casts_shadows: bool,
    /// How the node is rendered (see [`RenderType`]).
    render_type: RenderType,
    components: Vec<Box<dyn Component>>,
    parent: Option<NodeId>,
    children: Vec<NodeId>,
    /// World transform as of the last [`SceneGraph::update`].
    world: Mat4,
}

impl GraphNode {
    fn new(name: String, parent: Option<NodeId>) -> Self {
        Self {
            name,
            transform: Transform::default(),
            movement: Movement::default(),
            still_time: 0.0,
            sleeping: false,
            previous_world: Mat4::IDENTITY,
            prior_world: Mat4::IDENTITY,
            updated: false,
            hidden: false,
            casts_shadows: true,
            render_type: RenderType::Rasterizer,
            components: Vec::new(),
            parent,
            children: Vec::new(),
            world: Mat4::IDENTITY,
        }
    }

    /// The layer the node's shadow goes into: its movement, except that a dynamic node that has
    /// been still for a while counts as static (until it moves again).
    pub fn layer(&self) -> Movement {
        if self.movement == Movement::Static || self.sleeping { Movement::Static } else { Movement::Dynamic }
    }

    /// World transform as of the last update.
    pub fn world(&self) -> Mat4 {
        self.world
    }

    pub fn parent(&self) -> Option<NodeId> {
        self.parent
    }

    pub fn children(&self) -> &[NodeId] {
        &self.children
    }

    pub fn components(&self) -> &[Box<dyn Component>] {
        &self.components
    }

    pub fn components_mut(&mut self) -> &mut [Box<dyn Component>] {
        &mut self.components
    }

    /// The node's static mesh, if it has one, to swap it.
    pub fn static_mesh_mut(&mut self) -> Option<&mut super::components::StaticMeshComponent> {
        self.components.iter_mut().find_map(|c| c.as_static_mesh_mut())
    }

    /// Takes the node's static mesh off it (it draws nothing until it gets another).
    pub fn remove_static_mesh(&mut self) {
        self.components.retain(|c| c.name() != "StaticMesh");
    }

    /// The node's skeletal mesh, if it has one: to choose which animation it plays.
    pub fn skeletal_mut(&mut self) -> Option<&mut super::skeletal::SkeletalMeshComponent> {
        self.components.iter_mut().find_map(|c| c.as_skeletal_mut())
    }

    /// Adds a component. Components update and render in the order they were added.
    pub fn add_component(&mut self, component: impl Component + 'static) -> &mut Self {
        self.components.push(Box::new(component));
        self
    }

    /// The first camera component on this node, if any.
    pub fn camera(&self) -> Option<&CameraComponent> {
        self.components.iter().find_map(|c| c.as_camera())
    }

    /// The first light component on this node, if any, to change it (its brightness, say).
    pub fn light_mut(&mut self) -> Option<&mut LightComponent> {
        self.components.iter_mut().find_map(|c| c.as_light_mut())
    }

    /// The first camera component on this node, if any, to change it (its lens, say).
    pub fn camera_mut(&mut self) -> Option<&mut CameraComponent> {
        self.components.iter_mut().find_map(|c| c.as_camera_mut())
    }
}

struct Slot {
    generation: u32,
    node: Option<GraphNode>,
}

/// A tree of nodes. Nodes are stored in slots, so ids stay cheap to copy and check.
#[derive(Default)]
pub struct SceneGraph {
    slots: Vec<Slot>,
    free: Vec<u32>,
    roots: Vec<NodeId>,
    active_camera: Option<NodeId>,
    live: usize,
    /// The nodes with a light component, kept as a flat list. A light's index is its position
    /// here. A removed light is replaced by the last one, which moves into its place, so the list
    /// is never rebuilt. `light_slot` gives each light's position.
    lights: Vec<NodeId>,
    light_slot: HashMap<NodeId, usize>,
    /// Hashes of the static and of the dynamic nodes (ids and world transforms), from the last
    /// update. They change whenever that layer's nodes change.
    layer_versions: [u64; 2],
    /// The meshes of each layer as a flat list, for the shadow passes: kept by `update`, rebuilt
    /// only when that layer's version changes. Every light's cube faces draw from these lists.
    shadow_casters: [ShadowCasters; 2],
    /// Counts updates: a layer holding skinned meshes changes every update (they animate).
    update_counter: u64,
}

/// One layer's shadow casters: its static meshes, and its skinned ones.
#[derive(Default)]
struct ShadowCasters {
    built: bool,
    version: u64,
    items: Vec<DrawItem>,
    /// For each item: its world-space bounding sphere (xyz centre, w radius), and a hash of its
    /// mesh and world transform. They tell which casters can reach a shadow face, and whether that
    /// set has changed.
    spheres: Vec<[f32; 4]>,
    hashes: Vec<u64>,
    skinned: Vec<SkinnedDrawItem>,
}

/// Seconds a dynamic node must hold still before its shadow counts as static.
const SLEEP_SECONDS: f32 = 0.5;

/// Each of the three shadow-update savings can be turned off from the environment, to measure it:
/// `SHADOW_SLEEP=0` (still nodes do not become static), `SHADOW_FACE_KEYS=0` (one version per layer
/// instead of one per face), `SHADOW_VIEW_CULL=0` (faces the camera cannot see are redrawn).
fn env_enabled(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| v != "0")
}

fn sleeping_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_enabled("SHADOW_SLEEP"))
}

fn face_keys_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_enabled("SHADOW_FACE_KEYS"))
}

fn view_cull_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_enabled("SHADOW_VIEW_CULL"))
}

/// The planes of a view-projection frustum, normals pointing inside (Vulkan depth 0..1).
fn frustum_planes(view_proj: Mat4) -> [[f32; 4]; 6] {
    let (r0, r1, r2, r3) = (view_proj.row(0), view_proj.row(1), view_proj.row(2), view_proj.row(3));
    [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2].map(|p| {
        let length = p.truncate().length();
        if length > 0.0 { (p / length).to_array() } else { p.to_array() }
    })
}

fn plane_distance(plane: &[f32; 4], point: Vec3) -> f32 {
    plane[0] * point.x + plane[1] * point.y + plane[2] * point.z + plane[3]
}

/// Whether a sphere (xyz centre, w radius) is at least partly inside all the planes.
fn sphere_in_planes(planes: &[[f32; 4]; 6], sphere: [f32; 4]) -> bool {
    let centre = Vec3::new(sphere[0], sphere[1], sphere[2]);
    planes.iter().all(|p| plane_distance(p, centre) >= -sphere[3])
}

/// A mesh box moved to the world: its bounding sphere. No vertices: never culled.
fn world_sphere(bounds: Option<(Vec3, Vec3)>, world: Mat4) -> [f32; 4] {
    let Some((min, max)) = bounds else { return [0.0, 0.0, 0.0, f32::MAX] };
    let centre = world.transform_point3((min + max) * 0.5);
    let scale = world.x_axis.truncate().length().max(world.y_axis.truncate().length()).max(world.z_axis.truncate().length());
    [centre.x, centre.y, centre.z, (max - min).length() * 0.5 * scale]
}

/// What the camera sees: its frustum planes and the eight corners of its volume.
struct ViewFrustum {
    planes: [[f32; 4]; 6],
    corners: [Vec3; 8],
}

/// Whether a point light's cube face (its frustum, from `face_view_proj`) can light anything the
/// camera sees. Conservative: the face is kept unless one volume lies wholly outside a plane of the
/// other, with a margin so that texels sampled across a cube seam are never stale.
fn face_overlaps_view(face_planes: &[[f32; 4]; 6], face_view_proj: Mat4, apex: Vec3, range: f32, view: &ViewFrustum) -> bool {
    let margin = range * 0.15;
    if face_planes.iter().any(|p| view.corners.iter().all(|c| plane_distance(p, *c) < -margin)) {
        return false;
    }
    let inverse = face_view_proj.inverse();
    let mut vertices = [apex; 5];
    for (k, (x, y)) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)].into_iter().enumerate() {
        let p = inverse * glam::Vec4::new(x, y, 1.0, 1.0);
        vertices[k + 1] = p.truncate() / p.w;
    }
    !view.planes.iter().any(|p| vertices.iter().all(|v| plane_distance(p, *v) < -margin))
}

fn hash_caster(mesh: &Rc<Mesh>, world: &Mat4) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    (Rc::as_ptr(mesh) as usize).hash(&mut hasher);
    for value in world.to_cols_array() {
        value.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

impl SceneGraph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of live nodes.
    pub fn len(&self) -> usize {
        self.live
    }

    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Adds a node under `parent`, or as a root when `parent` is `None`. Returns `None` if
    /// `parent` does not exist.
    pub fn add(&mut self, name: impl Into<String>, parent: Option<NodeId>) -> Option<NodeId> {
        if let Some(p) = parent {
            self.get(p)?;
        }
        let node = GraphNode::new(name.into(), parent);
        let id = match self.free.pop() {
            Some(index) => {
                let slot = &mut self.slots[index as usize];
                slot.node = Some(node);
                NodeId { index, generation: slot.generation }
            }
            None => {
                let index = self.slots.len() as u32;
                self.slots.push(Slot { generation: 0, node: Some(node) });
                NodeId { index, generation: 0 }
            }
        };
        match parent {
            Some(p) => self.get_mut(p).expect("parent checked above").children.push(id),
            None => self.roots.push(id),
        }
        self.live += 1;
        Some(id)
    }

    pub fn get(&self, id: NodeId) -> Option<&GraphNode> {
        let slot = self.slots.get(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        slot.node.as_ref()
    }

    pub fn get_mut(&mut self, id: NodeId) -> Option<&mut GraphNode> {
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        slot.node.as_mut()
    }

    pub fn contains(&self, id: NodeId) -> bool {
        self.get(id).is_some()
    }

    /// Top-level nodes, in the order they were added.
    pub fn roots(&self) -> &[NodeId] {
        &self.roots
    }

    /// Removes a node and everything below it. Returns `false` if the id is not live.
    pub fn remove(&mut self, id: NodeId) -> bool {
        if !self.contains(id) {
            return false;
        }
        // Detach from the parent (or the root list) first.
        let parent = self.get(id).and_then(|n| n.parent);
        match parent {
            Some(p) => {
                if let Some(pn) = self.get_mut(p) {
                    pn.children.retain(|&c| c != id);
                }
            }
            None => self.roots.retain(|&r| r != id),
        }
        // Then free the whole subtree.
        let mut stack = vec![id];
        let mut freed = Vec::new();
        while let Some(current) = stack.pop() {
            let Some(slot) = self.slots.get_mut(current.index as usize) else { continue };
            if slot.generation != current.generation {
                continue;
            }
            if let Some(node) = slot.node.take() {
                stack.extend(node.children);
                slot.generation = slot.generation.wrapping_add(1);
                self.free.push(current.index);
                self.live -= 1;
                freed.push(current);
            }
        }
        for node in freed {
            self.untrack_light(node);
        }
        if self.active_camera.is_some_and(|c| !self.contains(c)) {
            self.active_camera = None;
        }
        true
    }

    /// Moves a node (and its subtree) under `new_parent`, or to the root level for `None`.
    /// Returns `false`, and changes nothing, if either id is not live or the move would make a
    /// node its own ancestor.
    pub fn reparent(&mut self, id: NodeId, new_parent: Option<NodeId>) -> bool {
        if !self.contains(id) {
            return false;
        }
        if let Some(p) = new_parent {
            if !self.contains(p) {
                return false;
            }
            // Refuse if `p` is `id` itself or sits below it.
            let mut cursor = Some(p);
            while let Some(c) = cursor {
                if c == id {
                    return false;
                }
                cursor = self.get(c).and_then(|n| n.parent);
            }
        }
        let old_parent = self.get(id).and_then(|n| n.parent);
        match old_parent {
            Some(p) => {
                if let Some(pn) = self.get_mut(p) {
                    pn.children.retain(|&c| c != id);
                }
            }
            None => self.roots.retain(|&r| r != id),
        }
        match new_parent {
            Some(p) => self.get_mut(p).expect("checked above").children.push(id),
            None => self.roots.push(id),
        }
        self.get_mut(id).expect("checked above").parent = new_parent;
        true
    }

    /// Chooses the camera to render from. `None` means the first camera in the graph is used.
    /// An id that is not a live camera also falls back to the first camera.
    pub fn set_active_camera(&mut self, id: Option<NodeId>) {
        self.active_camera = id;
    }

    /// The camera [`render`](Self::render) uses: the chosen one if it is still a camera,
    /// otherwise the first camera in traversal order.
    pub fn active_camera(&self) -> Option<NodeId> {
        if let Some(id) = self.active_camera {
            if self.get(id).is_some_and(|n| n.camera().is_some()) {
                return Some(id);
            }
        }
        self.nodes_in_order().into_iter().find(|&id| self.get(id).is_some_and(|n| n.camera().is_some()))
    }

    /// How a node is rendered (see [`RenderType`]). Rasterizer by default.
    pub fn set_render_type(&mut self, id: NodeId, render_type: RenderType) {
        if let Some(node) = self.get_mut(id) {
            node.render_type = render_type;
        }
    }

    /// The node's render type (see [`RenderType`]).
    pub fn render_type(&self, id: NodeId) -> Option<RenderType> {
        self.get(id).map(|n| n.render_type)
    }

    /// Whether a node's meshes cast shadows (true by default). A node that does not cast a shadow is
    /// still drawn and lit; the point-light shadow maps, and the probes' shadow rays, leave it out.
    /// Applies to the node itself, not its children.
    pub fn set_casts_shadows(&mut self, id: NodeId, casts: bool) {
        if let Some(node) = self.get_mut(id) {
            node.casts_shadows = casts;
        }
    }

    /// Shows or hides a node and everything below it, in drawing, shadows and lighting. Hidden nodes
    /// still update, so they are right when shown again.
    pub fn set_visible(&mut self, id: NodeId, visible: bool) {
        if let Some(node) = self.get_mut(id) {
            node.hidden = !visible;
        }
    }

    /// Whether the node itself is shown (not counting its parents; see [`is_drawn`](Self::is_drawn)).
    pub fn is_visible(&self, id: NodeId) -> bool {
        self.get(id).is_some_and(|node| !node.hidden)
    }

    /// Whether the node is drawn: it and every node above it are shown.
    pub fn is_drawn(&self, id: NodeId) -> bool {
        let mut current = Some(id);
        while let Some(c) = current {
            let Some(node) = self.get(c) else { return false };
            if node.hidden {
                return false;
            }
            current = node.parent;
        }
        true
    }

    /// Every live node, parents before their children, in tree order.
    pub fn nodes_in_order(&self) -> Vec<NodeId> {
        let mut out = Vec::with_capacity(self.live);
        // Depth-first: push roots in reverse so the first root is visited first.
        let mut stack: Vec<NodeId> = self.roots.iter().rev().copied().collect();
        while let Some(id) = stack.pop() {
            let Some(node) = self.get(id) else { continue };
            out.push(id);
            stack.extend(node.children.iter().rev().copied());
        }
        out
    }

    /// Keeps the light list in step with a node: adds it if it has a light now, removes it if not.
    fn track_light(&mut self, id: NodeId, has_light: bool) {
        match (has_light, self.light_slot.get(&id).copied()) {
            (true, None) => {
                self.light_slot.insert(id, self.lights.len());
                self.lights.push(id);
            }
            (false, Some(_)) => self.untrack_light(id),
            _ => {}
        }
    }

    /// Removes a node from the light list: the last light moves into its place.
    fn untrack_light(&mut self, id: NodeId) {
        let Some(slot) = self.light_slot.remove(&id) else { return };
        self.lights.swap_remove(slot);
        if let Some(&moved) = self.lights.get(slot) {
            self.light_slot.insert(moved, slot);
        }
    }

    /// Updates every node's world transform and calls its components' `update`, parents first.
    pub fn update(&mut self, dt: f32) {
        let roots = self.roots.clone();
        for root in roots {
            self.update_subtree(root, Mat4::IDENTITY, dt);
        }
        self.update_counter = self.update_counter.wrapping_add(1);
        self.layer_versions = self.hash_layers();
        for layer in [Movement::Static, Movement::Dynamic] {
            let slot = layer as usize;
            // Skinned meshes animate without moving their nodes: their layer changes every update.
            if !self.shadow_casters[slot].skinned.is_empty() {
                self.layer_versions[slot] ^= self.update_counter.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
            if !self.shadow_casters[slot].built || self.shadow_casters[slot].version != self.layer_versions[slot] {
                self.rebuild_casters(layer);
            }
        }
    }

    /// Collects a layer's meshes into its flat shadow-caster list.
    fn rebuild_casters(&mut self, layer: Movement) {
        let mut list = DrawList::default();
        for id in self.nodes_in_order() {
            let Some(node) = self.get(id) else { continue };
            // Ray traced nodes cast shadows too: the rasterised surfaces are shadowed by them.
            if !self.is_drawn(id) || !node.casts_shadows {
                continue;
            }
            if node.layer() != layer {
                continue;
            }
            for component in &node.components {
                component.render(&node.world, &mut list);
            }
        }
        let spheres = list.items.iter().map(|item| world_sphere(item.mesh.bounds(), item.world)).collect();
        let hashes = list.items.iter().map(|item| hash_caster(&item.mesh, &item.world)).collect();
        self.shadow_casters[layer as usize] =
            ShadowCasters { built: true, version: self.layer_versions[layer as usize], items: list.items, spheres, hashes, skinned: list.skinned };
    }

    /// How many meshes the scene holds (static and skinned), as of the last update.
    pub fn mesh_count(&self) -> usize {
        self.shadow_casters.iter().map(|c| c.items.len() + c.skinned.len()).sum()
    }

    /// Draws a layer's cached shadow casters into `sink`, without walking the nodes.
    fn draw_casters(&self, layer: Movement, sink: &mut dyn RenderSink) {
        let casters = &self.shadow_casters[layer as usize];
        for item in &casters.items {
            sink.draw_mesh(&item.mesh, item.world);
        }
        for item in &casters.skinned {
            sink.draw_skinned(&item.instance, item.world);
        }
    }

    /// A layer's shadow casters as of the last [`update`](Self::update): its meshes and its skinned meshes.
    pub fn shadow_layer(&self, layer: Movement) -> (&[DrawItem], &[SkinnedDrawItem]) {
        let casters = &self.shadow_casters[layer as usize];
        (&casters.items, &casters.skinned)
    }

    /// Sets how a node moves, and everything below it (see [`Movement`]).
    pub fn set_movement(&mut self, id: NodeId, movement: Movement) {
        let mut stack = vec![id];
        while let Some(current) = stack.pop() {
            let Some(node) = self.get_mut(current) else { continue };
            node.movement = movement;
            stack.extend(node.children.iter().copied());
        }
    }

    /// The version of the static (`Movement::Static`) or the dynamic nodes: it changes whenever
    /// one of them is added, removed, moved or given another mesh. Set by [`update`](Self::update).
    pub fn layer_version(&self, movement: Movement) -> u64 {
        self.layer_versions[movement as usize]
    }

    fn hash_layers(&self) -> [u64; 2] {
        use std::hash::{Hash, Hasher};
        let mut hashers = [std::collections::hash_map::DefaultHasher::new(), std::collections::hash_map::DefaultHasher::new()];
        for id in self.nodes_in_order() {
            let Some(node) = self.get(id) else { continue };
            if !self.is_drawn(id) {
                continue;
            }
            // Lights and cameras draw nothing into a shadow map: moving them changes no shadow.
            if node.components.iter().any(|c| c.as_light().is_some() || c.as_camera().is_some()) {
                continue;
            }
            let hasher = &mut hashers[node.layer() as usize];
            id.hash(hasher);
            for column in node.world.to_cols_array() {
                column.to_bits().hash(hasher);
            }
            // A mesh swapped on a node that holds still changes its shadow too. (The caster list keeps the old mesh alive
            // until it is rebuilt, so a new one cannot have its address.)
            node.casts_shadows.hash(hasher);
            for component in &node.components {
                if let Some(drawn) = component.as_static_mesh() {
                    Rc::as_ptr(&drawn.mesh).hash(hasher);
                }
            }
        }
        [hashers[0].finish(), hashers[1].finish()]
    }

    fn update_subtree(&mut self, id: NodeId, parent_world: Mat4, dt: f32) {
        let Some(node) = self.get_mut(id) else { return };
        let world = parent_world * node.transform.to_matrix();
        // The world transform before this update (the motion pass needs last frame's).
        let mut prior = if node.updated { node.world } else { world };
        // A node that appears or vanishes by changing scale (a hidden mesh is drawn at a vanishing scale) did not move: its motion
        // vector would smear it across the picture in the motion blur and the temporal anti-aliasing.
        let (before, after) = (prior.determinant().abs().cbrt(), world.determinant().abs().cbrt());
        if before.max(after) > 100.0 * before.min(after) {
            prior = world;
        }
        node.prior_world = prior;
        node.updated = true;
        node.world = world;
        // A dynamic node that holds still long enough sleeps: its shadow joins the static layer.
        let animated = node.components.iter().any(|c| c.is_animated());
        if node.movement == Movement::Dynamic && !animated && sleeping_enabled() {
            if world == node.previous_world {
                node.still_time += dt;
                if node.still_time >= SLEEP_SECONDS {
                    node.sleeping = true;
                }
            } else {
                node.still_time = 0.0;
                node.sleeping = false;
            }
        } else {
            node.sleeping = false;
        }
        node.previous_world = world;
        for component in node.components.iter_mut() {
            component.update(dt, &world);
        }
        let has_light = node.components.iter().any(|c| c.as_light().is_some());
        let children = node.children.clone();
        self.track_light(id, has_light);
        for child in children {
            self.update_subtree(child, world, dt);
        }
    }

    /// Reports the active camera and the scene's passes to `sink`. With no lights, one unlit pass.
    /// With lights, an ambient pass and then one pass per light, each drawing every mesh.
    /// `aspect` is the viewport's width / height. Returns `false`, and reports nothing, if there
    /// is no camera.
    pub fn render(&self, sink: &mut dyn RenderSink, aspect: f32) -> bool {
        let Some(camera_id) = self.active_camera() else { return false };
        let Some(camera_node) = self.get(camera_id) else { return false };
        let Some(camera) = camera_node.camera() else { return false };
        sink.set_camera(CameraComponent::view_matrix(&camera_node.world), camera.projection_matrix(aspect));

        let lights: Vec<LightData> = self
            .light_list()
            .iter()
            .enumerate()
            .map(|(index, (light, world))| {
                let mut data = light.light_data(world);
                data.shadow_index = light.casts_shadows.then_some(index);
                data
            })
            .collect();

        if lights.is_empty() {
            self.draw_pass(sink, Pass::Unlit);
        } else {
            // A point light whose reach misses the view lights nothing on screen: its pass is skipped
            // (a pass redraws every mesh, so this is the forward renderer's main saving with many lamps).
            let view = self.camera_frustum(aspect);
            self.draw_pass(sink, Pass::Ambient);
            for light in lights {
                if let (Some(view), true) = (&view, light.kind.is_local()) {
                    let p = light.position_or_direction;
                    if !sphere_in_planes(&view.planes, [p.x, p.y, p.z, light.range]) {
                        continue;
                    }
                }
                self.draw_pass(sink, Pass::Light(light));
            }
        }
        true
    }

    /// Reports the motion pass: every mesh with its transform as of the last update, and the one
    /// before it (see [`RenderSink::set_prior_world`]), from the active camera. `false`, and nothing
    /// reported, if there is no camera.
    /// As [`render_motion`](Self::render_motion), without the rasterised nodes' (unskinned) meshes: for a renderer that draws
    /// those from its own list (see the motion pass in render3d), the skinned and the ray traced ones are still drawn here.
    pub fn render_motion_unlisted(&self, sink: &mut dyn RenderSink, aspect: f32) -> bool {
        struct SkinnedOnly<'a>(&'a mut dyn RenderSink);
        impl RenderSink for SkinnedOnly<'_> {
            fn set_camera(&mut self, view: Mat4, projection: Mat4) {
                self.0.set_camera(view, projection);
            }
            fn begin_pass(&mut self, pass: Pass) {
                self.0.begin_pass(pass);
            }
            fn draw_mesh(&mut self, _mesh: &Rc<Mesh>, _world: Mat4) {}
            fn draw_skinned(&mut self, instance: &Rc<crate::scene::SkinInstance>, world: Mat4) {
                self.0.draw_skinned(instance, world);
            }
            fn set_prior_world(&mut self, prior: Mat4) {
                self.0.set_prior_world(prior);
            }
        }
        let Some(camera_id) = self.active_camera() else { return false };
        let Some(camera_node) = self.get(camera_id) else { return false };
        let Some(camera) = camera_node.camera() else { return false };
        sink.set_camera(CameraComponent::view_matrix(&camera_node.world), camera.projection_matrix(aspect));
        for id in self.nodes_in_order() {
            let Some(node) = self.get(id) else { continue };
            if !self.is_drawn(id) {
                continue;
            }
            sink.set_prior_world(node.prior_world);
            let rasterized = node.render_type.rasterized();
            for component in &node.components {
                if rasterized {
                    component.render(&node.world, &mut SkinnedOnly(&mut *sink));
                } else {
                    component.render(&node.world, sink);
                }
            }
        }
        true
    }

    pub fn render_motion(&self, sink: &mut dyn RenderSink, aspect: f32) -> bool {
        let Some(camera_id) = self.active_camera() else { return false };
        let Some(camera_node) = self.get(camera_id) else { return false };
        let Some(camera) = camera_node.camera() else { return false };
        sink.set_camera(CameraComponent::view_matrix(&camera_node.world), camera.projection_matrix(aspect));
        for id in self.nodes_in_order() {
            let Some(node) = self.get(id) else { continue };
            if !self.is_drawn(id) {
                continue;
            }
            sink.set_prior_world(node.prior_world);
            for component in &node.components {
                component.render(&node.world, sink);
            }
        }
        true
    }

    /// Every light in the graph with its node's world transform, in tree order. The position in
    /// this list is the light's index: shadow maps and passes refer to lights by it.
    fn light_list(&self) -> Vec<(LightComponent, Mat4)> {
        self.lights
            .iter()
            .copied()
            .filter(|&id| self.is_drawn(id))
            .filter_map(|id| self.get(id))
            .filter_map(|node| node.components.iter().find_map(|c| c.as_light()).map(|light| (*light, node.world)))
            .collect()
    }

    /// The cluster grid of the scene's camera, in the sink's view. `None` when either is unknown.
    fn cluster_grid(&self, sink: &dyn RenderSink) -> Option<clusters::ClusterGrid> {
        let (width, height) = sink.view_size()?;
        let mut casters = Vec::new();
        let mut all_occupied = false;
        for layer in &self.shadow_casters {
            casters.extend_from_slice(&layer.spheres);
            // Skinned meshes have no sphere to test: they may be anywhere, so every cluster counts.
            all_occupied |= !layer.skinned.is_empty();
        }
        let camera_id = self.active_camera()?;
        let node = self.get(camera_id)?;
        let camera = node.camera()?;
        let world = node.world();
        let view = clusters::GridView {
            position: world.w_axis.truncate(),
            forward: world.transform_vector3(Vec3::NEG_Z),
            fov_y: camera.fov_y,
            aspect: width / height.max(1.0),
            near: camera.near,
            far: camera.far,
        };
        Some(clusters::ClusterGrid::new(&view, (width, height), &casters, all_occupied))
    }

    /// Reports the shadow passes: for each point light that casts shadows, one pass per cube face
    /// that draws every mesh from the light's point of view. Call after [`update`](Self::update).
    pub fn render_shadows(&self, sink: &mut dyn RenderSink) {
        // What the camera sees, to leave out the faces of lights that cannot light it.
        let view = if view_cull_enabled() { sink.view_aspect().and_then(|aspect| self.camera_frustum(aspect)) } else { None };
        let grid = self.cluster_grid(sink);
        for (index, (light, world)) in self.light_list().iter().enumerate() {
            if !light.casts_shadows || !light.kind.is_local() {
                continue;
            }
            let position = world.w_axis.truncate();
            let range = light.range;
            // The face size the view's clusters ask for (0 when the scene cannot tell: the quality's).
            let resolution = grid.as_ref().map_or(0, |g| clusters::face_resolution(clusters::light_resolution(g, position, range) * clusters::FACE_OVERSAMPLE, 4096));
            // A light whose range does not reach the camera's view lights nothing on screen.
            let light_seen = view.as_ref().is_none_or(|v| sphere_in_planes(&v.planes, [position.x, position.y, position.z, range]));
            for face in 0..SHADOW_FACES.len() {
                let (face_view, projection) = shadow_face_camera(position, range, face);
                sink.set_camera(face_view, projection);
                let face_view_proj = projection * face_view;
                let planes = frustum_planes(face_view_proj);
                let visible = view.as_ref().is_none_or(|v| light_seen && face_overlaps_view(&planes, face_view_proj, position, range, v));
                // Each layer (the static nodes, then the dynamic ones) into its own map.
                for layer in [Movement::Static, Movement::Dynamic] {
                    let (version, static_version) = self.face_versions(layer, position, range, &planes);
                    sink.begin_pass(Pass::Shadow { light: index, face: face as u32, position, range, layer, version, static_version, visible, resolution });
                    if !sink.wants_meshes() {
                        continue;
                    }
                    // The layer's casters come from the lists `update` keeps: no walk over the nodes.
                    self.draw_casters(layer, sink);
                    if layer == Movement::Dynamic && sink.includes_static_meshes() {
                        self.draw_casters(Movement::Static, sink);
                    }
                }
            }
        }
    }

    /// The versions a face's keys use: of this layer's meshes that can reach the face (so a mesh
    /// moving where the face cannot see it changes nothing), and for the dynamic layer also of the
    /// static meshes that can (used when the static meshes are drawn into the dynamic map).
    fn face_versions(&self, layer: Movement, position: Vec3, range: f32, planes: &[[f32; 4]; 6]) -> (u64, u64) {
        if !face_keys_enabled() {
            return (self.layer_version(layer), self.layer_version(Movement::Static));
        }
        let reaching = |layer: Movement| -> u64 {
            let casters = &self.shadow_casters[layer as usize];
            let mut version = 0u64;
            for (sphere, hash) in casters.spheres.iter().zip(&casters.hashes) {
                let centre = Vec3::new(sphere[0], sphere[1], sphere[2]);
                if (centre - position).length() <= range + sphere[3] && sphere_in_planes(planes, *sphere) {
                    version = version.wrapping_add(*hash);
                }
            }
            // Skinned meshes animate without moving: they are always counted, and change every update.
            if !casters.skinned.is_empty() {
                version ^= self.update_counter.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
            version
        };
        let own = reaching(layer);
        let static_version = if layer == Movement::Dynamic { reaching(Movement::Static) } else { 0 };
        (own, static_version)
    }

    /// The camera's frustum for a view of this aspect ratio, if the scene has an active camera.
    fn camera_frustum(&self, aspect: f32) -> Option<ViewFrustum> {
        let node = self.get(self.active_camera()?)?;
        let camera = node.camera()?;
        let view_proj = camera.projection_matrix(aspect) * CameraComponent::view_matrix(&node.world);
        let inverse = view_proj.inverse();
        let mut corners = [Vec3::ZERO; 8];
        for (k, corner) in corners.iter_mut().enumerate() {
            let (x, y, z) = (if k & 1 == 0 { -1.0 } else { 1.0 }, if k & 2 == 0 { -1.0 } else { 1.0 }, if k & 4 == 0 { 0.0 } else { 1.0 });
            let p = inverse * glam::Vec4::new(x, y, z, 1.0);
            *corner = p.truncate() / p.w;
        }
        Some(ViewFrustum { planes: frustum_planes(view_proj), corners })
    }

    /// The directional lights that cast shadows: (light index, unit direction towards the light).
    /// The index is the one their `LightData::shadow_index` carries. Call after
    /// [`update`](Self::update).
    pub fn directional_shadow_casters(&self) -> Vec<(usize, Vec3)> {
        self.light_list()
            .iter()
            .enumerate()
            .filter(|(_, (light, _))| light.casts_shadows && light.kind == LightKind::Directional)
            .map(|(index, (light, world))| (index, light.light_data(world).position_or_direction))
            .filter(|(_, direction)| *direction != Vec3::ZERO)
            .collect()
    }

    /// Lets every component draw, with no pass begun: for renderers that draw the whole scene
    /// into something of their own, such as a directional shadow map.
    /// Every drawn mesh, rasterized or ray traced: what the shadow maps are drawn from (a ray traced
    /// node is not rasterized, but it still shadows the rasterized surfaces).
    pub fn draw_shadow_meshes(&self, sink: &mut dyn RenderSink) {
        for id in self.nodes_in_order() {
            let Some(node) = self.get(id) else { continue };
            if !self.is_drawn(id) {
                continue;
            }
            for component in &node.components {
                component.render(&node.world, sink);
            }
        }
    }

    pub fn draw_meshes(&self, sink: &mut dyn RenderSink) {
        for id in self.nodes_in_order() {
            let Some(node) = self.get(id) else { continue };
            if !self.is_drawn(id) || !node.render_type.rasterized() {
                continue;
            }
            for component in &node.components {
                component.render(&node.world, sink);
            }
        }
    }

    /// The world-space box (min, max) around everything the scene draws. `None` when it draws
    /// nothing. Call after [`update`](Self::update).
    pub fn world_bounds(&self) -> Option<(Vec3, Vec3)> {
        let mut bounds: Option<(Vec3, Vec3)> = None;
        for id in self.nodes_in_order() {
            let Some(node) = self.get(id) else { continue };
            if !self.is_drawn(id) {
                continue;
            }
            for (min, max) in node.components.iter().filter_map(|c| c.bounds()) {
                for corner in 0..8 {
                    let local = Vec3::new(
                        if corner & 1 == 0 { min.x } else { max.x },
                        if corner & 2 == 0 { min.y } else { max.y },
                        if corner & 4 == 0 { min.z } else { max.z },
                    );
                    let p = node.world.transform_point3(local);
                    bounds = Some(match bounds {
                        Some((lo, hi)) => (lo.min(p), hi.max(p)),
                        None => (p, p),
                    });
                }
            }
        }
        bounds
    }

    /// Every static mesh drawn in the scene with its world transform, in tree order. Used to bake
    /// lighting from the geometry (see [`render3d::probes`](crate::render3d::probes)).
    /// Every drawn mesh with its world transform, and whether its node casts shadows.
    pub fn drawn_meshes_flagged(&self) -> Vec<(Rc<Mesh>, Mat4, bool)> {
        struct Collect(Vec<(Rc<Mesh>, Mat4)>);
        impl RenderSink for Collect {
            fn set_camera(&mut self, _view: Mat4, _projection: Mat4) {}
            fn begin_pass(&mut self, _pass: Pass) {}
            fn draw_mesh(&mut self, mesh: &Rc<Mesh>, world: Mat4) {
                self.0.push((mesh.clone(), world));
            }
        }
        let mut out = Vec::new();
        for id in self.nodes_in_order() {
            let Some(node) = self.get(id) else { continue };
            if !self.is_drawn(id) {
                continue;
            }
            let mut collect = Collect(Vec::new());
            for component in &node.components {
                component.render(&node.world, &mut collect);
            }
            out.extend(collect.0.into_iter().map(|(mesh, world)| (mesh, world, node.casts_shadows)));
        }
        out
    }

    /// Every drawn mesh of the ray traced scene (the Raytraced and RasterizerRT nodes), with its
    /// world transform and render type.
    pub fn raytraced_meshes(&self) -> Vec<(Rc<Mesh>, Mat4, RenderType)> {
        let mut out = Vec::new();
        for id in self.nodes_in_order() {
            let Some(node) = self.get(id) else { continue };
            if !self.is_drawn(id) || !node.render_type.raytraced() {
                continue;
            }
            for component in &node.components {
                let mut collect = Vec::new();
                struct Collect<'a>(&'a mut Vec<(Rc<Mesh>, Mat4)>);
                impl RenderSink for Collect<'_> {
                    fn set_camera(&mut self, _view: Mat4, _projection: Mat4) {}
                    fn begin_pass(&mut self, _pass: Pass) {}
                    fn draw_mesh(&mut self, mesh: &Rc<Mesh>, world: Mat4) {
                        self.0.push((mesh.clone(), world));
                    }
                }
                component.render(&node.world, &mut Collect(&mut collect));
                out.extend(collect.into_iter().map(|(mesh, world)| (mesh, world, node.render_type)));
            }
        }
        out
    }

    /// Every skinned mesh of the ray traced scene (the Raytraced and RasterizerRT nodes), with its
    /// world transform and render type. The rasteriser skips these; the skinning pass still poses them.
    pub fn raytraced_skinned(&self) -> Vec<(Rc<super::skeletal::SkinInstance>, Mat4, RenderType)> {
        struct Collect(Vec<(Rc<super::skeletal::SkinInstance>, Mat4)>);
        impl RenderSink for Collect {
            fn set_camera(&mut self, _view: Mat4, _projection: Mat4) {}
            fn begin_pass(&mut self, _pass: Pass) {}
            fn draw_mesh(&mut self, _mesh: &Rc<Mesh>, _world: Mat4) {}
            fn draw_skinned(&mut self, instance: &Rc<super::skeletal::SkinInstance>, world: Mat4) {
                self.0.push((instance.clone(), world));
            }
        }
        let mut out = Vec::new();
        for id in self.nodes_in_order() {
            let Some(node) = self.get(id) else { continue };
            if !self.is_drawn(id) || !node.render_type.raytraced() {
                continue;
            }
            let mut collect = Collect(Vec::new());
            for component in &node.components {
                component.render(&node.world, &mut collect);
            }
            out.extend(collect.0.into_iter().map(|(instance, world)| (instance, world, node.render_type)));
        }
        out
    }

    pub fn drawn_meshes(&self) -> Vec<(Rc<Mesh>, Mat4)> {
        struct Collect(Vec<(Rc<Mesh>, Mat4)>);
        impl RenderSink for Collect {
            fn set_camera(&mut self, _view: Mat4, _projection: Mat4) {}
            fn begin_pass(&mut self, _pass: Pass) {}
            fn draw_mesh(&mut self, mesh: &Rc<Mesh>, world: Mat4) {
                self.0.push((mesh.clone(), world));
            }
        }
        let mut collect = Collect(Vec::new());
        for id in self.nodes_in_order() {
            let Some(node) = self.get(id) else { continue };
            if !self.is_drawn(id) {
                continue;
            }
            for component in &node.components {
                component.render(&node.world, &mut collect);
            }
        }
        collect.0
    }

    /// Every drawn light with its node's world transform applied, in the order the renderer
    /// indexes them.
    /// The first directional light that casts shadows, with the shadow index the render walk gives it (see
    /// [`render`](Self::render)): the index its cascades are kept under.
    pub fn shadowed_sun(&self) -> Option<LightData> {
        // The volumetric light follows the one light that scatters (the sky's shadow caster): the others cast shadows only.
        self.light_list().iter().enumerate().find_map(|(index, (light, world))| {
            let mut data = light.light_data(world);
            (data.kind == LightKind::Directional && light.casts_shadows && light.volumetric).then(|| {
                data.shadow_index = Some(index);
                data
            })
        })
    }

    pub fn drawn_lights(&self) -> Vec<LightData> {
        self.light_list().iter().map(|(light, world)| light.light_data(world)).collect()
    }

    /// Begins `pass` and lets every component draw into it.
    fn draw_pass(&self, sink: &mut dyn RenderSink, pass: Pass) {
        sink.begin_pass(pass);
        if !sink.wants_meshes() {
            // The sink draws nothing from the meshes in this pass: skip the walk over the nodes.
            return;
        }
        for id in self.nodes_in_order() {
            let Some(node) = self.get(id) else { continue };
            if !self.is_drawn(id) || !node.render_type.rasterized() {
                continue;
            }
            for component in &node.components {
                component.render(&node.world, sink);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use super::*;
    use crate::scene::components::StaticMeshComponent;
    use crate::scene::mesh::{Mesh, Submesh, Vertex};
    use crate::scene::render::DrawList;

    /// Where Vulkan samples direction `d` in a cube map: (face, s, t), from the spec's cube
    /// face selection table (s to the right, t down the image).
    fn vulkan_cube_texel(d: Vec3) -> (usize, f32, f32) {
        let a = d.abs();
        let (face, ma, sc, tc) = if a.x >= a.y && a.x >= a.z {
            if d.x > 0.0 { (0, a.x, -d.z, -d.y) } else { (1, a.x, d.z, -d.y) }
        } else if a.y >= a.z {
            if d.y > 0.0 { (2, a.y, d.x, d.z) } else { (3, a.y, d.x, -d.z) }
        } else if d.z > 0.0 {
            (4, a.z, d.x, -d.y)
        } else {
            (5, a.z, -d.x, -d.y)
        };
        (face, 0.5 * (sc / ma + 1.0), 0.5 * (tc / ma + 1.0))
    }

    #[test]
    fn hiding_a_node_hides_everything_below_it_until_shown_again() {
        let mut g = SceneGraph::new();
        let a = g.add("a", None).unwrap();
        let b = g.add("b", Some(a)).unwrap();
        assert!(g.is_visible(a) && g.is_drawn(b));
        g.set_visible(a, false);
        assert!(!g.is_visible(a) && !g.is_drawn(a));
        assert!(g.is_visible(b) && !g.is_drawn(b), "the child keeps its own flag, but is not drawn");
        g.set_visible(a, true);
        assert!(g.is_drawn(b));
    }

    #[test]
    fn shadow_faces_render_where_vulkan_samples() {
        // Every direction must land, when rendered through its face's camera, on the same texel
        // the lit pass reads for it. Otherwise shadows appear in the wrong place (or not at all).
        let light = Vec3::new(1.0, 2.0, -3.0);
        let range = 40.0;
        let steps = [-0.93f32, -0.61, -0.27, 0.04, 0.38, 0.72, 0.97];
        let mut checked = 0;
        for &x in &steps {
            for &y in &steps {
                for &z in &steps {
                    let d = Vec3::new(x, y, z);
                    let (face, s, t) = vulkan_cube_texel(d);
                    let (view, projection) = shadow_face_camera(light, range, face);
                    let clip = projection * view * (light + d * 5.0).extend(1.0);
                    let ndc = clip.truncate() / clip.w;
                    // Vulkan framebuffer: x = -1 at the left column, y = -1 at the top row.
                    let (u, v) = (0.5 * (ndc.x + 1.0), 0.5 * (ndc.y + 1.0));
                    assert!((u - s).abs() < 1e-4 && (v - t).abs() < 1e-4, "dir {d:?} face {face}: rendered at ({u}, {v}), sampled at ({s}, {t})");
                    assert!(ndc.z > 0.0 && ndc.z < 1.0, "dir {d:?}: depth {} outside the face's range", ndc.z);
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, steps.len().pow(3));
    }

    fn near(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < 1e-4
    }

    fn quad(name: &str) -> Rc<Mesh> {
        let v = |x: f32, y: f32| Vertex { position: [x, y, 0.0], normal: [0.0, 0.0, 1.0], uv: [x, y] };
        Rc::new(Mesh {
            name: name.into(),
            vertices: vec![v(0.0, 0.0), v(1.0, 0.0), v(0.0, 1.0)],
            indices: vec![0, 1, 2],
            submeshes: vec![Submesh { texture: String::new(), first_index: 0, index_count: 3, maps: None, alpha_mask: None, factors: None }],
        })
    }

    #[test]
    fn a_new_mesh_on_a_still_node_changes_its_shadow_layer() {
        let mut g = SceneGraph::new();
        let a = g.add("a", None).unwrap();
        let first = quad("first");
        g.get_mut(a).unwrap().add_component(StaticMeshComponent::new(first.clone()));
        g.update(0.1);
        let layer = g.get(a).unwrap().layer();
        let version = g.layer_version(layer);
        g.update(0.1);
        assert_eq!(g.layer_version(layer), version);
        let second = quad("second");
        g.get_mut(a).unwrap().static_mesh_mut().unwrap().set_mesh(second.clone());
        g.update(0.1);
        assert_ne!(g.layer_version(layer), version);
        assert!(Rc::ptr_eq(&g.shadow_layer(layer).0[0].mesh, &second));
    }

    #[test]
    fn children_inherit_the_parent_transform() {
        let mut g = SceneGraph::new();
        let a = g.add("a", None).unwrap();
        g.get_mut(a).unwrap().transform = Transform::from_translation(Vec3::new(10.0, 0.0, 0.0));
        let b = g.add("b", Some(a)).unwrap();
        g.get_mut(b).unwrap().transform = Transform::from_translation(Vec3::new(0.0, 5.0, 0.0));
        g.update(0.016);
        let world = g.get(b).unwrap().world().transform_point3(Vec3::ZERO);
        assert!(near(world, Vec3::new(10.0, 5.0, 0.0)), "{world:?}");
    }

    #[test]
    fn rotation_and_scale_apply_to_children() {
        let mut g = SceneGraph::new();
        let a = g.add("a", None).unwrap();
        // Rotate 90 degrees about Y: local +X becomes world -Z.
        g.get_mut(a).unwrap().transform.rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let b = g.add("b", Some(a)).unwrap();
        g.get_mut(b).unwrap().transform = Transform::from_translation(Vec3::new(1.0, 0.0, 0.0));
        g.update(0.0);
        let p = g.get(b).unwrap().world().transform_point3(Vec3::ZERO);
        assert!(near(p, Vec3::new(0.0, 0.0, -1.0)), "{p:?}");

        g.get_mut(a).unwrap().transform = Transform { scale: Vec3::splat(2.0), ..Transform::default() };
        g.update(0.0);
        let p = g.get(b).unwrap().world().transform_point3(Vec3::ZERO);
        assert!(near(p, Vec3::new(2.0, 0.0, 0.0)), "{p:?}");
    }

    #[test]
    fn update_calls_components_with_the_world_transform() {
        struct Spy(Rc<std::cell::Cell<(f32, Vec3)>>);
        impl Component for Spy {
            fn name(&self) -> &'static str {
                "Spy"
            }
            fn update(&mut self, dt: f32, world: &Mat4) {
                self.0.set((dt, world.w_axis.truncate()));
            }
        }
        let seen = Rc::new(std::cell::Cell::new((0.0, Vec3::ZERO)));
        let mut g = SceneGraph::new();
        let n = g.add("n", None).unwrap();
        g.get_mut(n).unwrap().transform = Transform::from_translation(Vec3::new(3.0, 0.0, 0.0));
        g.get_mut(n).unwrap().add_component(Spy(seen.clone()));
        g.update(0.5);
        assert_eq!(seen.get().0, 0.5);
        assert!(near(seen.get().1, Vec3::new(3.0, 0.0, 0.0)));
    }

    #[test]
    fn removing_a_node_removes_its_subtree_and_stale_ids_stop_working() {
        let mut g = SceneGraph::new();
        let a = g.add("a", None).unwrap();
        let b = g.add("b", Some(a)).unwrap();
        let c = g.add("c", Some(b)).unwrap();
        let keep = g.add("keep", None).unwrap();
        assert_eq!(g.len(), 4);
        assert!(g.remove(a));
        assert_eq!(g.len(), 1);
        assert!(!g.contains(a) && !g.contains(b) && !g.contains(c));
        assert_eq!(g.roots(), &[keep]);
        // The freed slot is reused, but the old id must not resolve to the new node.
        let reused = g.add("reused", None).unwrap();
        assert!(!g.contains(a) && !g.contains(c));
        assert!(g.contains(reused));
        assert!(!g.remove(a));
    }

    #[test]
    fn reparent_moves_a_subtree_and_refuses_cycles() {
        let mut g = SceneGraph::new();
        let a = g.add("a", None).unwrap();
        let b = g.add("b", Some(a)).unwrap();
        let c = g.add("c", None).unwrap();
        assert!(!g.reparent(a, Some(b)), "a cannot go under its own child");
        assert!(!g.reparent(a, Some(a)));
        assert!(g.reparent(b, Some(c)));
        assert_eq!(g.get(b).unwrap().parent(), Some(c));
        assert!(g.get(a).unwrap().children().is_empty());
        assert!(g.reparent(b, None));
        assert_eq!(g.roots(), &[a, c, b]);
    }

    #[test]
    fn nodes_come_out_parents_first_in_tree_order() {
        let mut g = SceneGraph::new();
        let a = g.add("a", None).unwrap();
        let a1 = g.add("a1", Some(a)).unwrap();
        let b = g.add("b", None).unwrap();
        let a2 = g.add("a2", Some(a)).unwrap();
        assert_eq!(g.nodes_in_order(), vec![a, a1, a2, b]);
    }

    #[test]
    fn render_without_a_camera_draws_nothing() {
        let mut g = SceneGraph::new();
        let n = g.add("mesh", None).unwrap();
        g.get_mut(n).unwrap().add_component(StaticMeshComponent::new(quad("q")));
        let mut list = DrawList::default();
        assert!(!g.render(&mut list, 1.0));
        assert!(list.items.is_empty());
    }

    #[test]
    fn render_reports_the_camera_and_every_mesh_with_its_world_transform() {
        let mut g = SceneGraph::new();
        let cam = g.add("camera", None).unwrap();
        g.get_mut(cam).unwrap().transform = Transform::from_translation(Vec3::new(0.0, 0.0, 5.0));
        g.get_mut(cam).unwrap().add_component(CameraComponent::new(60.0, 0.1, 100.0));

        let parent = g.add("parent", None).unwrap();
        g.get_mut(parent).unwrap().transform = Transform::from_translation(Vec3::new(2.0, 0.0, 0.0));
        let child = g.add("child", Some(parent)).unwrap();
        g.get_mut(child).unwrap().transform = Transform::from_translation(Vec3::new(0.0, 1.0, 0.0));
        let mesh = quad("q");
        g.get_mut(child).unwrap().add_component(StaticMeshComponent::new(mesh.clone()));
        g.update(0.0);

        let mut list = DrawList::default();
        assert!(g.render(&mut list, 16.0 / 9.0));
        assert_eq!(list.items.len(), 1);
        assert!(Rc::ptr_eq(&list.items[0].mesh, &mesh));
        let at = list.items[0].world.transform_point3(Vec3::ZERO);
        assert!(near(at, Vec3::new(2.0, 1.0, 0.0)), "{at:?}");
        // The view matrix puts the camera's position at the origin.
        let eye = list.view.transform_point3(Vec3::new(0.0, 0.0, 5.0));
        assert!(near(eye, Vec3::ZERO), "{eye:?}");
        // A point straight ahead of the camera ends up on the view's -Z axis.
        let ahead = list.view.transform_point3(Vec3::ZERO);
        assert!(near(ahead, Vec3::new(0.0, 0.0, -5.0)), "{ahead:?}");
    }

    #[test]
    fn a_scene_with_lights_draws_every_mesh_once_per_pass() {
        use super::super::components::{LightComponent, LightKind};
        let mut g = SceneGraph::new();
        let cam = g.add("camera", None).unwrap();
        g.get_mut(cam).unwrap().add_component(CameraComponent::new(60.0, 0.1, 100.0));
        let mesh = quad("q");
        let m1 = g.add("m1", None).unwrap();
        g.get_mut(m1).unwrap().add_component(StaticMeshComponent::new(mesh.clone()));
        let m2 = g.add("m2", None).unwrap();
        g.get_mut(m2).unwrap().add_component(StaticMeshComponent::new(mesh.clone()));
        let sun = g.add("sun", None).unwrap();
        g.get_mut(sun).unwrap().add_component(LightComponent::directional(Vec3::ONE, 2.0));
        let bulb = g.add("bulb", None).unwrap();
        g.get_mut(bulb).unwrap().transform = Transform::from_translation(Vec3::new(1.0, 2.0, 3.0));
        g.get_mut(bulb).unwrap().add_component(LightComponent::point(Vec3::new(1.0, 0.5, 0.0), 1.0, 10.0));
        g.update(0.0);

        let mut list = DrawList::default();
        assert!(g.render(&mut list, 1.0));
        // Ambient, then one pass per light (sun, bulb): 3 passes, 2 meshes each.
        assert_eq!(list.passes.len(), 3);
        assert_eq!(list.passes[0], Pass::Ambient);
        match list.passes[1] {
            Pass::Light(data) => assert_eq!(data.kind, LightKind::Directional),
            other => panic!("expected a directional light pass, got {other:?}"),
        }
        match list.passes[2] {
            Pass::Light(data) => {
                assert_eq!(data.kind, LightKind::Point);
                assert!(near(data.position_or_direction, Vec3::new(1.0, 2.0, 3.0)));
            }
            other => panic!("expected a point light pass, got {other:?}"),
        }
        assert_eq!(list.items.len(), 6);
        assert_eq!(list.items.iter().filter(|i| i.pass == Pass::Ambient).count(), 2);
        if let Pass::Light(data) = list.passes[1] {
            assert!((data.position_or_direction.length() - 1.0).abs() < 1e-4);
            assert_eq!(data.color, Vec3::ONE);
            assert_eq!(data.intensity, 2.0);
            assert!(data.range.is_infinite());
        }
        if let Pass::Light(data) = list.passes[2] {
            assert_eq!(data.range, 10.0);
        }
    }

    #[test]
    fn the_chosen_camera_wins_and_falls_back_when_it_goes_away() {
        let mut g = SceneGraph::new();
        let first = g.add("first", None).unwrap();
        g.get_mut(first).unwrap().add_component(CameraComponent::new(60.0, 0.1, 100.0));
        let second = g.add("second", None).unwrap();
        g.get_mut(second).unwrap().add_component(CameraComponent::new(45.0, 0.1, 100.0));
        assert_eq!(g.active_camera(), Some(first));
        g.set_active_camera(Some(second));
        assert_eq!(g.active_camera(), Some(second));
        g.remove(second);
        assert_eq!(g.active_camera(), Some(first));
    }
}

#[cfg(test)]
mod light_table_tests {
    use super::*;

    #[test]
    fn removing_a_light_moves_the_last_one_into_its_slot() {
        let mut scene = SceneGraph::new();
        let mut ids = Vec::new();
        for i in 0..4 {
            let id = scene.add(format!("L{i}"), None).expect("node");
            scene.get_mut(id).expect("node").add_component(LightComponent::point(Vec3::ONE, 1.0, 1.0));
            ids.push(id);
        }
        scene.update(0.0);
        assert_eq!(scene.lights, ids);

        // Remove the second light: the last one takes its place, and the list shrinks by one.
        scene.remove(ids[1]);
        scene.update(0.0);
        assert_eq!(scene.lights, vec![ids[0], ids[3], ids[2]]);
        assert_eq!(scene.light_slot.get(&ids[3]), Some(&1));
        assert_eq!(scene.light_list().len(), 3);
    }

    #[test]
    fn a_light_component_added_later_joins_the_list() {
        let mut scene = SceneGraph::new();
        let id = scene.add("late", None).expect("node");
        scene.update(0.0);
        assert!(scene.lights.is_empty());
        scene.get_mut(id).expect("node").add_component(LightComponent::point(Vec3::ONE, 1.0, 1.0));
        scene.update(0.0);
        assert_eq!(scene.lights, vec![id]);
    }
}

#[cfg(test)]
mod shadow_face_tests {
    use super::*;
    use glam::{Vec2, Vec4};

    /// Where a direction lands in its face's texels when the face is rendered (the texel coordinates
    /// the rasteriser writes), and where the cube lookup reads it (OpenGL/Vulkan cube convention).
    fn check(face: usize, d: Vec3) -> (Vec2, Vec2) {
        let position = Vec3::ZERO;
        let (view, projection) = shadow_face_camera(position, 10.0, face);
        let clip: Vec4 = projection * view * (d * 5.0).extend(1.0);
        let ndc = Vec2::new(clip.x / clip.w, clip.y / clip.w);
        let rendered = Vec2::new((ndc.x + 1.0) * 0.5, (ndc.y + 1.0) * 0.5);
        let a = d.abs();
        let (sc, tc, ma) = if a.x >= a.y && a.x >= a.z {
            if d.x > 0.0 { (-d.z, -d.y, a.x) } else { (d.z, -d.y, a.x) }
        } else if a.y >= a.z {
            if d.y > 0.0 { (d.x, d.z, a.y) } else { (d.x, -d.z, a.y) }
        } else if d.z > 0.0 {
            (d.x, -d.y, a.z)
        } else {
            (-d.x, -d.y, a.z)
        };
        let sampled = Vec2::new(0.5 * (sc / ma + 1.0), 0.5 * (tc / ma + 1.0));
        (rendered, sampled)
    }

    #[test]
    fn rendered_texels_match_the_cube_lookup() {
        for face in 0..6 {
            let (forward, up) = SHADOW_FACES[face];
            // A direction well inside this face's cone: forward, tilted towards the up and right.
            let right = forward.cross(up);
            for (du, dr) in [(0.0, 0.0), (0.3, 0.0), (0.0, 0.3), (-0.3, 0.2)] {
                let d = (forward + up * du + right * dr).normalize();
                let (rendered, sampled) = check(face, d);
                assert!((rendered - sampled).length() < 1e-3, "face {face} dir {d:?}: rendered {rendered:?} but the lookup reads {sampled:?}");
            }
        }
    }
}
