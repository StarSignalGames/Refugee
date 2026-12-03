//! What a scene draws into. [`SceneGraph::render`](super::SceneGraph::render) walks the graph
//! and reports the camera, then each pass in turn, then every mesh once per pass. The GPU
//! renderer implements [`RenderSink`]; [`DrawList`] records the same information for tests.
//!
//! Passes:
//! - With no lights, one [`Pass::Unlit`] pass draws every mesh with its colour texture only.
//! - With lights, one [`Pass::Ambient`] pass draws every mesh (opaque, writes depth), then one
//!   [`Pass::Light`] pass per light draws every mesh again, adding that light's contribution
//!   (additive blending, depth tested equal to the ambient pass).

use std::rc::Rc;

use glam::Mat4;

use super::components::LightData;
use super::mesh::Mesh;
use super::skeletal::SkinInstance;

/// How a node moves. Static nodes do not move, so their shadows are drawn once into a static
/// shadow map and reused. Dynamic nodes move, so they go into a dynamic map, drawn when it changes.
/// Nodes are dynamic unless they are marked static.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Movement {
    Static,
    #[default]
    Dynamic,
}

/// One pass of a frame. Every mesh is drawn once in each pass the scene asks for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Pass {
    /// Colour texture only: used when the scene has no lights.
    Unlit,
    /// Ambient term of the PBR lighting: opaque, writes depth.
    Ambient,
    /// One light's PBR contribution: added to what is already drawn, reads depth.
    Light(LightData),
    /// One face of a point light's shadow cube map. Each texel records the distance from the
    /// light to the nearest surface, divided by the light's range. `layer` says which map (the
    /// static or the dynamic nodes), and `version` changes whenever that layer's nodes change.
    Shadow {
        light: usize,
        face: u32,
        position: glam::Vec3,
        range: f32,
        layer: Movement,
        /// Changes whenever a mesh of this layer that can reach this face changes.
        version: u64,
        /// For the dynamic layer: the same for the static meshes (used when they are drawn into
        /// the dynamic map because the light moved).
        static_version: u64,
        /// The face size the light asks for, from the view's clusters (0: as large as the quality
        /// allows). The renderer may keep its current size instead (see `clusters`).
        resolution: u32,
        /// Whether the camera can see anything this face lights: a face that cannot be seen is
        /// not redrawn (once it holds something).
        visible: bool,
    },
}

/// Receives one camera, then passes, then the meshes drawn in each pass.
pub trait RenderSink {
    /// Called once per frame before any pass: the view matrix (world to camera) and the
    /// projection matrix (camera to clip space).
    fn set_camera(&mut self, view: Mat4, projection: Mat4);

    /// Starts a pass. Meshes drawn after this belong to it.
    fn begin_pass(&mut self, pass: Pass);

    /// One static mesh to draw in the current pass, with its world transform.
    fn draw_mesh(&mut self, mesh: &Rc<Mesh>, world: Mat4);

    /// One skinned mesh to draw in the current pass, posed by its instance's palette. Sinks that
    /// do not handle skinning ignore it.
    fn draw_skinned(&mut self, _instance: &Rc<SkinInstance>, _world: Mat4) {}

    /// The world transform each following mesh had before the last update, for the motion pass
    /// (see [`SceneGraph::render_motion`](super::SceneGraph::render_motion)). Called before the
    /// node's components draw. Other sinks ignore it.
    fn set_prior_world(&mut self, _prior: Mat4) {}

    /// Whether the current pass needs the scene's meshes. A sink that draws nothing from them in
    /// a pass (the deferred lighting, which reads the G-buffer) says so, and the scene skips the
    /// walk over its nodes.
    fn wants_meshes(&self) -> bool {
        true
    }

    /// The aspect ratio of the view the shadows are for, if the sink knows it. With it, the scene
    /// tells the shadow passes which faces the camera cannot see.
    fn view_aspect(&self) -> Option<f32> {
        None
    }

    /// The size of the view the shadows are for, in pixels, if the sink knows it. With it, the
    /// scene sizes each point light's shadow map to the view (see `clusters`).
    fn view_size(&self) -> Option<(f32, f32)> {
        None
    }

    /// Whether the dynamic shadow pass also draws the static meshes. A moving light's static
    /// shadows are drawn into its dynamic map instead, so the static map is not drawn that frame.
    fn includes_static_meshes(&self) -> bool {
        false
    }
}

/// One skinned mesh draw collected by a [`DrawList`].
#[derive(Debug, Clone)]
pub struct SkinnedDrawItem {
    pub pass: Pass,
    pub instance: Rc<SkinInstance>,
    pub world: Mat4,
}

/// One mesh draw collected by a [`DrawList`].
#[derive(Debug, Clone)]
pub struct DrawItem {
    pub pass: Pass,
    pub mesh: Rc<Mesh>,
    pub world: Mat4,
}

/// A [`RenderSink`] that just records what it was asked to draw.
#[derive(Debug, Clone)]
pub struct DrawList {
    pub view: Mat4,
    pub projection: Mat4,
    /// The passes begun, in order.
    pub passes: Vec<Pass>,
    pub items: Vec<DrawItem>,
    pub skinned: Vec<SkinnedDrawItem>,
    current: Pass,
}

impl Default for DrawList {
    fn default() -> Self {
        Self {
            view: Mat4::IDENTITY,
            projection: Mat4::IDENTITY,
            passes: Vec::new(),
            items: Vec::new(),
            skinned: Vec::new(),
            current: Pass::Unlit,
        }
    }
}

impl RenderSink for DrawList {
    fn set_camera(&mut self, view: Mat4, projection: Mat4) {
        self.view = view;
        self.projection = projection;
    }

    fn begin_pass(&mut self, pass: Pass) {
        self.passes.push(pass);
        self.current = pass;
    }

    fn draw_mesh(&mut self, mesh: &Rc<Mesh>, world: Mat4) {
        self.items.push(DrawItem { pass: self.current, mesh: mesh.clone(), world });
    }

    fn draw_skinned(&mut self, instance: &Rc<SkinInstance>, world: Mat4) {
        self.skinned.push(SkinnedDrawItem { pass: self.current, instance: instance.clone(), world });
    }
}
