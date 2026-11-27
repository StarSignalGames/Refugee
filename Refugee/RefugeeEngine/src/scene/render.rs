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
    /// light to the nearest surface, divided by the light's range.
    Shadow { light: usize, face: u32, position: glam::Vec3, range: f32 },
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
