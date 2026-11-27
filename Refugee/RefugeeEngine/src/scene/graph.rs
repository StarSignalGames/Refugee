//! [`SceneGraph`]: a tree of [`GraphNode`]s. Each node has a transform (relative to its parent)
//! and a list of components. The graph updates every node's world transform and component, and
//! renders the active camera's view.
//!
//! Frame order: [`SceneGraph::update`], then [`SceneGraph::render`]. Render reads the world
//! transforms that update computed, so call update first each frame.

use glam::{Mat4, Quat, Vec3};

use std::f32::consts::FRAC_PI_2;

use super::components::{CameraComponent, Component, LightComponent, LightData, LightKind};
use super::render::{Pass, RenderSink};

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
            components: Vec::new(),
            parent,
            children: Vec::new(),
            world: Mat4::IDENTITY,
        }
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
            }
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

    /// Updates every node's world transform and calls its components' `update`, parents first.
    pub fn update(&mut self, dt: f32) {
        let roots = self.roots.clone();
        for root in roots {
            self.update_subtree(root, Mat4::IDENTITY, dt);
        }
    }

    fn update_subtree(&mut self, id: NodeId, parent_world: Mat4, dt: f32) {
        let Some(node) = self.get_mut(id) else { return };
        let world = parent_world * node.transform.to_matrix();
        node.world = world;
        for component in node.components.iter_mut() {
            component.update(dt, &world);
        }
        let children = node.children.clone();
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
            self.draw_pass(sink, Pass::Ambient);
            for light in lights {
                self.draw_pass(sink, Pass::Light(light));
            }
        }
        true
    }

    /// Every light in the graph with its node's world transform, in tree order. The position in
    /// this list is the light's index: shadow maps and passes refer to lights by it.
    fn light_list(&self) -> Vec<(LightComponent, Mat4)> {
        self.nodes_in_order()
            .into_iter()
            .filter_map(|id| self.get(id))
            .filter_map(|node| node.components.iter().find_map(|c| c.as_light()).map(|light| (*light, node.world)))
            .collect()
    }

    /// Reports the shadow passes: for each point light that casts shadows, one pass per cube face
    /// that draws every mesh from the light's point of view. Call after [`update`](Self::update).
    pub fn render_shadows(&self, sink: &mut dyn RenderSink) {
        for (index, (light, world)) in self.light_list().iter().enumerate() {
            if !light.casts_shadows || light.kind != LightKind::Point {
                continue;
            }
            let position = world.w_axis.truncate();
            let range = light.range;
            for face in 0..SHADOW_FACES.len() {
                let (view, projection) = shadow_face_camera(position, range, face);
                sink.set_camera(view, projection);
                sink.begin_pass(Pass::Shadow { light: index, face: face as u32, position, range });
                for id in self.nodes_in_order() {
                    let Some(node) = self.get(id) else { continue };
                    for component in &node.components {
                        component.render(&node.world, sink);
                    }
                }
            }
        }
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
    pub fn draw_meshes(&self, sink: &mut dyn RenderSink) {
        for id in self.nodes_in_order() {
            let Some(node) = self.get(id) else { continue };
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

    /// Begins `pass` and lets every component draw into it.
    fn draw_pass(&self, sink: &mut dyn RenderSink, pass: Pass) {
        sink.begin_pass(pass);
        for id in self.nodes_in_order() {
            let Some(node) = self.get(id) else { continue };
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
            submeshes: vec![Submesh { texture: String::new(), first_index: 0, index_count: 3, maps: None }],
        })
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
