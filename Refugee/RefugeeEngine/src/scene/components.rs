//! Components: the behaviour and data a [`GraphNode`](super::GraphNode) carries besides its
//! transform. A node can hold any number of them.

use std::rc::Rc;

use glam::Mat4;

use super::mesh::Mesh;
use super::render::RenderSink;

/// Something a node does: it may update each frame and may contribute to rendering.
pub trait Component {
    /// Short name, for debugging and tooling.
    fn name(&self) -> &'static str;

    /// Once per frame, after the node's world transform is up to date.
    fn update(&mut self, _dt: f32, _world: &Mat4) {}

    /// Once per frame when the scene renders. `world` is the node's transform from the last
    /// update.
    fn render(&self, _world: &Mat4, _sink: &mut dyn RenderSink) {}

    /// The camera, if this component is one. Used to find the scene's active camera.
    fn as_camera(&self) -> Option<&CameraComponent> {
        None
    }

    /// The light, if this component is one.
    fn as_light(&self) -> Option<&LightComponent> {
        None
    }

    /// The box (min, max) this component draws in, in the node's own space. Used to fit shadow
    /// maps to the scene. `None` for components that draw nothing.
    fn bounds(&self) -> Option<(glam::Vec3, glam::Vec3)> {
        None
    }

    /// The skeletal mesh, if this component is one: to choose which animation it plays.
    fn as_skeletal_mut(&mut self) -> Option<&mut super::skeletal::SkeletalMeshComponent> {
        None
    }

    /// Whether this component changes what it draws without moving its node (an animated mesh).
    /// Such a node never counts as still.
    fn is_animated(&self) -> bool {
        false
    }
}

/// The kind of light.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightKind {
    /// Parallel rays from infinitely far away, along the node's local `-Z`.
    Directional,
    /// Light radiating from the node's position.
    Point,
}

/// A light as the renderer needs it: where it is, and what it emits. Built from a
/// [`LightComponent`] and its node's world transform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightData {
    pub kind: LightKind,
    /// World space. For a directional light, the unit direction *towards* the light; for a
    /// point light, its position.
    pub position_or_direction: glam::Vec3,
    /// Diffuse colour (linear RGB).
    pub color: glam::Vec3,
    /// Brightness multiplier applied to the colour.
    pub intensity: f32,
    /// Distance at which a point light fades to nothing. Infinite for directional lights.
    pub range: f32,
    /// Index of this light's shadow map, when it casts shadows: a cube map for a point light, a
    /// variance shadow map for a directional light. Set by the scene (the light's index).
    pub shadow_index: Option<usize>,
}

/// A light source. Its direction (directional) or position (point) comes from the node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightComponent {
    pub kind: LightKind,
    /// Diffuse colour (linear RGB).
    pub color: glam::Vec3,
    /// Brightness multiplier.
    pub intensity: f32,
    /// Distance at which a point light fades out, in scene units. Ignored by directional lights.
    pub range: f32,
    /// Whether the light casts shadows: point lights through cube maps (on by default),
    /// directional lights through a scrolling variance shadow map (off by default).
    pub casts_shadows: bool,
}

impl LightComponent {
    /// A directional light (the sun): no range, it reaches every surface.
    pub fn directional(color: glam::Vec3, intensity: f32) -> Self {
        Self { kind: LightKind::Directional, color, intensity, range: f32::INFINITY, casts_shadows: false }
    }

    /// A point light that fades to nothing at `range`.
    pub fn point(color: glam::Vec3, intensity: f32, range: f32) -> Self {
        Self { kind: LightKind::Point, color, intensity, range, casts_shadows: true }
    }

    /// The light as the renderer uses it, placed by the node's world transform.
    pub fn light_data(&self, world: &Mat4) -> LightData {
        let position_or_direction = match self.kind {
            // The light shines along the node's -Z, so towards the light is its +Z.
            LightKind::Directional => world.transform_vector3(glam::Vec3::Z).normalize_or_zero(),
            LightKind::Point => world.w_axis.truncate(),
        };
        LightData {
            kind: self.kind,
            position_or_direction,
            color: self.color,
            intensity: self.intensity,
            range: self.range,
            shadow_index: None,
        }
    }
}

impl Component for LightComponent {
    fn name(&self) -> &'static str {
        "Light"
    }

    fn as_light(&self) -> Option<&LightComponent> {
        Some(self)
    }
}

/// A perspective camera. Looks down the node's local `-Z` axis, with `+Y` up, like the
/// usual right-handed convention. Its position and orientation come from the node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraComponent {
    /// Vertical field of view, in radians.
    pub fov_y: f32,
    /// Distance to the near clip plane. Must be positive.
    pub near: f32,
    /// Distance to the far clip plane. Must be greater than `near`.
    pub far: f32,
}

impl CameraComponent {
    pub fn new(fov_y_degrees: f32, near: f32, far: f32) -> Self {
        Self { fov_y: fov_y_degrees.to_radians(), near, far }
    }

    /// The view matrix for a camera at `world`: the inverse of its transform.
    pub fn view_matrix(world: &Mat4) -> Mat4 {
        world.inverse()
    }

    /// The projection matrix for a viewport with the given width / height ratio. Targets
    /// Vulkan clip space: depth 0 to 1, with Y pointing down.
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        glam::camera::rh::proj::vulkan::perspective(self.fov_y, aspect, self.near, self.far)
    }
}

impl Component for CameraComponent {
    fn name(&self) -> &'static str {
        "Camera"
    }

    fn as_camera(&self) -> Option<&CameraComponent> {
        Some(self)
    }
}

/// Draws a mesh at the node's transform. Meshes are shared, so many nodes can use one.
#[derive(Debug, Clone)]
pub struct StaticMeshComponent {
    pub mesh: Rc<Mesh>,
    /// The mesh's bounds, worked out once (meshes do not change once shared).
    bounds: Option<(glam::Vec3, glam::Vec3)>,
}

impl StaticMeshComponent {
    pub fn new(mesh: Rc<Mesh>) -> Self {
        let bounds = mesh.bounds();
        Self { mesh, bounds }
    }
}

impl Component for StaticMeshComponent {
    fn name(&self) -> &'static str {
        "StaticMesh"
    }

    fn bounds(&self) -> Option<(glam::Vec3, glam::Vec3)> {
        self.bounds
    }

    fn render(&self, world: &Mat4, sink: &mut dyn RenderSink) {
        sink.draw_mesh(&self.mesh, *world);
    }
}
