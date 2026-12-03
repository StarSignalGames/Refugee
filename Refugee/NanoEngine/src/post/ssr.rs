//! Screen-space reflections: shiny surfaces reflect what is on the screen. For each pixel whose surface is smooth enough, the mirror
//! direction is marched through the positions the depth buffer holds, and the picture's colour where the ray meets a surface is added
//! (weighted by the Fresnel reflectance and the surface's smoothness; see `post_ssr.frag`).
//!
//! The pass needs more of the scene than the picture: the depth, and each surface's normal, roughness and metallic factor. They come
//! from the motion pass (`Renderer3d::draw_motion`), which draws them (the normal from the mesh, the roughness and metallic from the
//! material's factors: a roughness map is not read). So, like the temporal anti-aliasing and the motion blur:
//! - call `draw_motion` every frame it is on (otherwise the surfaces are stale);
//! - call [`Ssr::set_camera`] every frame, with the camera's world transform, field of view and clip planes (as the indirect light).
//!
//! It runs before the temporal anti-aliasing, which averages the noise a rough surface's reflection is traced with. Only what is on
//! screen can be reflected: a reflection fades out near the screen's edge, and has nothing of what is behind the camera or hidden.

use std::any::Any;

use ash::vk;
use glam::Mat4;

use super::{HDR_FORMAT, PostBase, PostContext, PostImage, PostProcess, PostPush, PostSetup, Result, SceneInputs};
use crate::Graphics;
use crate::properties::{Property, PropertyValue};

const SSR_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_ssr.frag.spv");

/// What the effect shows (for finding problems).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsrDebug {
    /// The picture with the reflections added.
    Off,
    /// The reflections alone, on black.
    ReflectionOnly,
    /// How sure each hit is (0 no hit, 1 a clear one): the fades at the screen's edge, the ray's end and a surface's back.
    Confidence,
}

impl SsrDebug {
    const ALL: [SsrDebug; 3] = [SsrDebug::Off, SsrDebug::ReflectionOnly, SsrDebug::Confidence];
    const NAMES: [&'static str; 3] = ["Off", "Reflection only", "Confidence"];

    fn from_index(index: usize) -> Self {
        Self::ALL[index.min(Self::ALL.len() - 1)]
    }

    fn index(self) -> usize {
        Self::ALL.iter().position(|d| *d == self).unwrap_or(0)
    }
}

/// The screen-space reflections. Its settings are public: change them between frames.
pub struct Ssr {
    base: PostBase,
    /// How strong the reflections are (1 is the surface's Fresnel reflectance as it is).
    pub intensity: f32,
    /// The longest a ray goes, in scene units: a reflection of something farther is not found.
    pub max_distance: f32,
    /// How thick a surface counts as (scene units): a ray passing behind a thinner one than this is a hit. Larger finds more (and
    /// reflects a thin thing's far side); smaller misses thin things.
    pub thickness: f32,
    /// The steps of the march (more finds thinner things, and costs more).
    pub steps: u32,
    /// The roughness (0..1) above which a surface does not reflect; below it the reflection is weighted by the smoothness and the
    /// ray is turned at random inside a cone (the noise is averaged by the temporal anti-aliasing).
    pub roughness_cutoff: f32,
    /// What it shows.
    pub debug: SsrDebug,
    pipeline: vk::Pipeline,
    /// The camera: its world transform, vertical field of view (radians), and clip planes.
    world: Mat4,
    fov_y: f32,
    near: f32,
    far: f32,
    frame: u32,
}

impl Ssr {
    /// Screen-space reflections, switched on or off with `enabled`.
    pub fn new(setup: &PostSetup, enabled: bool) -> Result<Self> {
        Ok(Self {
            base: PostBase::new("Screen-space reflections", enabled),
            intensity: 1.0,
            max_distance: 40.0,
            thickness: 0.4,
            steps: 48,
            roughness_cutoff: 0.5,
            debug: SsrDebug::Off,
            pipeline: setup.pipeline(SSR_FRAG_SPV, HDR_FORMAT)?,
            world: Mat4::IDENTITY,
            fov_y: 60f32.to_radians(),
            near: 0.1,
            far: 500.0,
            frame: 0,
        })
    }

    /// Takes the camera's transform (camera space to world), vertical field of view and clip planes. Call it every frame.
    pub fn set_camera(&mut self, world: Mat4, fov_y: f32, near: f32, far: f32) {
        self.world = world;
        self.fov_y = fov_y;
        self.near = near;
        self.far = far;
    }
}

impl PostProcess for Ssr {
    fn base(&self) -> &PostBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PostBase {
        &mut self.base
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn resize(&mut self, _gfx: &Graphics, _extent: vk::Extent2D) -> Result<()> {
        Ok(())
    }

    fn record(&mut self, cx: &PostContext, src: vk::ImageView, dst: &PostImage, _frame: usize, scene: &SceneInputs) -> Result<()> {
        let extent = dst.extent();
        let aspect = extent.width.max(1) as f32 / extent.height.max(1) as f32;
        let tan_y = (self.fov_y * 0.5).tan();
        // The world-to-view rotation: its rows are the camera's right, up and back axes in the world.
        let (right, up, back) = (self.world.x_axis, self.world.y_axis, self.world.z_axis);
        let rows = [[right.x, right.y, right.z, tan_y * aspect], [up.x, up.y, up.z, tan_y], [back.x, back.y, back.z, self.near]];
        let mut push = PostPush::for_target(
            extent,
            [self.intensity.max(0.0), self.max_distance.max(0.1), self.thickness.max(0.001), self.steps.clamp(4, 255) as f32],
            [self.roughness_cutoff.clamp(0.01, 1.0), self.debug.index() as f32, (self.frame % 4096) as f32],
        )
        .with_rows(rows);
        push.tint[3] = self.far;
        self.frame = self.frame.wrapping_add(1);
        cx.begin(dst);
        cx.draw(self.pipeline, &[src, scene.depth, scene.surface], push)?;
        cx.end(dst);
        Ok(())
    }

    fn properties(&self) -> Vec<Property> {
        vec![
            Property::float("Intensity", 0.0, 4.0, 0.05, self.intensity),
            Property::float("Max distance", 1.0, 200.0, 1.0, self.max_distance),
            Property::float("Thickness", 0.01, 5.0, 0.05, self.thickness),
            Property::int("Steps", 8, 128, self.steps as i32),
            Property::float("Roughness cutoff", 0.05, 1.0, 0.05, self.roughness_cutoff),
            Property::enumeration("Debug view", &SsrDebug::NAMES, self.debug.index()),
        ]
    }

    fn set_property(&mut self, name: &str, value: PropertyValue) -> bool {
        match (name, value) {
            ("Intensity", PropertyValue::Float(v)) => self.intensity = v,
            ("Max distance", PropertyValue::Float(v)) => self.max_distance = v,
            ("Thickness", PropertyValue::Float(v)) => self.thickness = v,
            ("Steps", PropertyValue::Int(v)) => self.steps = v.clamp(4, 255) as u32,
            ("Roughness cutoff", PropertyValue::Float(v)) => self.roughness_cutoff = v,
            ("Debug view", PropertyValue::Enum(i)) => self.debug = SsrDebug::from_index(i),
            _ => return false,
        }
        true
    }

    fn destroy(&mut self, gfx: &Graphics) {
        unsafe { gfx.device().destroy_pipeline(self.pipeline, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_debug_names_match_the_views() {
        assert_eq!(SsrDebug::NAMES.len(), SsrDebug::ALL.len());
        for (i, debug) in SsrDebug::ALL.iter().enumerate() {
            assert_eq!(debug.index(), i);
            assert_eq!(SsrDebug::from_index(i), *debug);
        }
    }
}
