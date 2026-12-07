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

    /// The camera, if this component is one, to change it.
    fn as_camera_mut(&mut self) -> Option<&mut CameraComponent> {
        None
    }

    /// The light, if this component is one.
    fn as_light(&self) -> Option<&LightComponent> {
        None
    }

    /// The light, if this component is one, to change it.
    fn as_light_mut(&mut self) -> Option<&mut LightComponent> {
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

    /// The static mesh, if this component is one.
    fn as_static_mesh(&self) -> Option<&StaticMeshComponent> {
        None
    }

    /// The static mesh, if this component is one, to swap its mesh (geometry nodes evaluate a new one each frame).
    fn as_static_mesh_mut(&mut self) -> Option<&mut StaticMeshComponent> {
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
    /// Light radiating from the node's position in a cone along the node's local `-Z` (see
    /// [`LightComponent::spot`]). Lit and shadowed as a point light (its cube map), masked by the cone.
    Spot,
}

impl LightKind {
    /// A light at a position, with a range (point and spot lights), as opposed to the sun.
    pub fn is_local(self) -> bool {
        matches!(self, LightKind::Point | LightKind::Spot)
    }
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
    /// The light's radius (a sphere light, scene units); 0 for a point. A radius softens the shadows:
    /// the penumbra widens with the distance from the occluder to the surface.
    pub radius: f32,
    /// A spot light's direction (world, unit, the way it shines); zero for other lights.
    pub direction: glam::Vec3,
    /// A spot light's cone: the cosines of its inner angle (full light inside) and its outer angle (no light
    /// outside), measured from `direction`. [-1, -1] for other lights (no cone).
    pub cone: [f32; 2],
    /// Whether the light scatters in the volumetric haze (see `post::Volumetrics`).
    pub volumetric: bool,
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
    /// The radius of a sphere light (scene units): its shadows are soft, in proportion. 0 is a point.
    pub radius: f32,
    /// A spot light's cone half-angles (radians, from its axis): full light inside `inner_angle`, fading to none
    /// at `outer_angle`. 0 for other lights.
    pub inner_angle: f32,
    pub outer_angle: f32,
    /// Whether the light scatters in the volumetric haze (see `post::Volumetrics`): on by default. A light with it
    /// off still lights the surfaces; it just makes no shafts. (The haze as a whole has its own switch.)
    pub volumetric: bool,
}

impl LightComponent {
    /// A directional light (the sun): no range, it reaches every surface.
    pub fn directional(color: glam::Vec3, intensity: f32) -> Self {
        Self { kind: LightKind::Directional, color, intensity, range: f32::INFINITY, casts_shadows: false, radius: 0.0, inner_angle: 0.0, outer_angle: 0.0, volumetric: true }
    }

    /// A point light that fades to nothing at `range`.
    pub fn point(color: glam::Vec3, intensity: f32, range: f32) -> Self {
        Self { kind: LightKind::Point, color, intensity, range, casts_shadows: true, radius: 0.0, inner_angle: 0.0, outer_angle: 0.0, volumetric: true }
    }

    /// A sphere light: a point light of `radius` (its shadows are soft).
    pub fn sphere(color: glam::Vec3, intensity: f32, range: f32, radius: f32) -> Self {
        Self { radius, ..Self::point(color, intensity, range) }
    }

    /// A spot light: shines along the node's `-Z` in a cone, full strength within `inner_degrees` of the axis, fading
    /// to nothing at `outer_degrees`, and to nothing at `range`. Casts shadows (through a cube map, as a point light).
    pub fn spot(color: glam::Vec3, intensity: f32, range: f32, inner_degrees: f32, outer_degrees: f32) -> Self {
        let outer = outer_degrees.clamp(0.5, 89.0);
        let inner = inner_degrees.clamp(0.0, outer - 0.25);
        Self { kind: LightKind::Spot, inner_angle: inner.to_radians(), outer_angle: outer.to_radians(), ..Self::point(color, intensity, range) }
    }

    /// The light as the renderer uses it, placed by the node's world transform.
    pub fn light_data(&self, world: &Mat4) -> LightData {
        let position_or_direction = match self.kind {
            // The light shines along the node's -Z, so towards the light is its +Z.
            LightKind::Directional => world.transform_vector3(glam::Vec3::Z).normalize_or_zero(),
            LightKind::Point | LightKind::Spot => world.w_axis.truncate(),
        };
        let (direction, cone) = match self.kind {
            LightKind::Spot => (world.transform_vector3(-glam::Vec3::Z).normalize_or_zero(), [self.inner_angle.cos(), self.outer_angle.cos()]),
            _ => (glam::Vec3::ZERO, [-1.0, -1.0]),
        };
        LightData {
            kind: self.kind,
            position_or_direction,
            color: self.color,
            intensity: self.intensity,
            range: self.range,
            shadow_index: None,
            radius: self.radius,
            direction,
            cone,
            volumetric: self.volumetric,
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

    fn as_light_mut(&mut self) -> Option<&mut LightComponent> {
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
    /// The lens, for depth of field. Distances are in scene units, taken as metres.
    /// The distance the lens is focused at: surfaces there are sharp.
    pub focus_distance: f32,
    /// The aperture as an f-number: smaller opens the lens wider, for a shallower depth of field.
    pub f_stop: f32,
    /// The height of the sensor, in millimetres (24 is full-frame 35 mm film). With the field of
    /// view it gives the focal length (see [`focal_length_mm`](Self::focal_length_mm)).
    pub sensor_height_mm: f32,
    /// The aperture's blades: below 3 it is round, otherwise a polygon with this many sides. It
    /// gives the out-of-focus highlights (bokeh) their shape.
    pub aperture_blades: u32,
}

impl CameraComponent {
    pub fn new(fov_y_degrees: f32, near: f32, far: f32) -> Self {
        Self { fov_y: fov_y_degrees.to_radians(), near, far, focus_distance: 10.0, f_stop: 2.8, sensor_height_mm: 24.0, aperture_blades: 0 }
    }

    /// The focal length, in millimetres: the one that gives this field of view on this sensor.
    pub fn focal_length_mm(&self) -> f32 {
        self.sensor_height_mm / (2.0 * (self.fov_y * 0.5).tan())
    }

    /// Sets the focal length, in millimetres, by changing the field of view to match (a longer lens
    /// zooms in, and its depth of field is shallower).
    pub fn set_focal_length_mm(&mut self, focal_length_mm: f32) {
        let f = focal_length_mm.max(1.0);
        self.fov_y = 2.0 * (self.sensor_height_mm / (2.0 * f)).atan();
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

    fn as_camera_mut(&mut self) -> Option<&mut CameraComponent> {
        Some(self)
    }
}

/// Draws a mesh at the node's transform. Meshes are shared, so many nodes can use one.
#[derive(Debug, Clone)]
pub struct StaticMeshComponent {
    pub mesh: Rc<Mesh>,
    /// The mesh's bounds, worked out once (meshes do not change once shared, unless it is swapped with `set_mesh`).
    bounds: Option<(glam::Vec3, glam::Vec3)>,
    /// The mesh is replaced from time to time (evaluated geometry nodes): the node never counts as still.
    dynamic: bool,
}

impl StaticMeshComponent {
    pub fn new(mesh: Rc<Mesh>) -> Self {
        let bounds = mesh.bounds();
        Self { mesh, bounds, dynamic: false }
    }

    /// A mesh that is replaced as the scene plays (see `set_mesh`).
    pub fn dynamic(mesh: Rc<Mesh>) -> Self {
        Self { dynamic: true, ..Self::new(mesh) }
    }

    /// Draws `mesh` from now on. Returns the mesh it replaced, so the renderer can release it.
    pub fn set_mesh(&mut self, mesh: Rc<Mesh>) -> Rc<Mesh> {
        self.bounds = mesh.bounds();
        std::mem::replace(&mut self.mesh, mesh)
    }
}

impl Component for StaticMeshComponent {
    fn name(&self) -> &'static str {
        "StaticMesh"
    }

    fn bounds(&self) -> Option<(glam::Vec3, glam::Vec3)> {
        self.bounds
    }

    fn as_static_mesh(&self) -> Option<&StaticMeshComponent> {
        Some(self)
    }

    fn as_static_mesh_mut(&mut self) -> Option<&mut StaticMeshComponent> {
        Some(self)
    }

    fn is_animated(&self) -> bool {
        self.dynamic
    }

    fn render(&self, world: &Mat4, sink: &mut dyn RenderSink) {
        sink.draw_mesh(&self.mesh, *world);
    }
}
