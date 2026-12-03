//! Screen-space indirect light: light that bounces off the visible surfaces onto their neighbours.
//!
//! Each pixel of a half-size target sends rays over the hemisphere of its surface (the normal comes
//! from the depth buffer). A ray that passes behind a surface picks up that surface's lit colour: the
//! bounced light. Rays that hit something right next to the pixel also record ambient occlusion.
//!
//! Each frame's rays are a different random set, and the results are blended into a history that is
//! reprojected with the camera's motion: a history sample is used only where its surface has the same
//! depth now, so moving cameras, edges and disocclusions do not bring in the wrong light. The blur
//! weights neighbours by how close they lie to the centre's surface plane, so light does not cross
//! creases. The result is added to the picture, tinted by the albedo and darkened where enclosed.
//!
//! It still sees only what is on screen: bounces from off-screen geometry are missing.

use std::any::Any;

use ash::vk;
use glam::Mat4;

use super::{HDR_FORMAT, PostBase, PostContext, PostImage, PostProcess, PostPush, PostSetup, Result, SceneInputs};
use crate::Graphics;
use crate::properties::{Property, PropertyValue};
use crate::render3d::probes::{ProbeGrid, ProbeTexture};

const TRACE_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_gi_trace.frag.spv");
const DEPTH_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_gi_depth.frag.spv");
const ACCUMULATE_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_gi_accumulate.frag.spv");
const BLUR_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_gi_blur.frag.spv");
const COMBINE_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_gi_combine.frag.spv");

/// The history is a ring of this many images. A frame writes one slot and reads the one written two
/// frames before it: that one is finished (the renderer waits for it), so nothing is read while written.
const HISTORY_SLOTS: usize = 4;

/// How much of each frame goes into the history once it is built (the rest is the history itself).
const BLEND: f32 = 0.1;

/// The screen-space indirect light effect. Its settings are public: change them between frames.
pub struct GlobalIllumination {
    base: PostBase,
    /// How strong the bounced light is when added to the picture.
    pub intensity: f32,
    /// The colour bounced light takes: about the surfaces' albedo.
    pub albedo: [f32; 3],
    /// The longest ray, as a fraction of the depth of the pixel it starts from.
    pub reach: f32,
    /// The camera's vertical field of view (radians) and clip planes.
    fov_y: f32,
    near: f32,
    far: f32,
    /// The camera's transform (camera space to world) this frame, and per history slot the one it
    /// was built with.
    world: Mat4,
    worlds: [Mat4; HISTORY_SLOTS],
    /// Frames accumulated since the history was last started.
    age: u32,
    /// Frames recorded so far (the ring slot and the noise pattern follow it).
    counter: u64,
    trace: vk::Pipeline,
    depth: vk::Pipeline,
    accumulate: vk::Pipeline,
    blur: vk::Pipeline,
    combine: vk::Pipeline,
    /// Per frame in flight: the traced bounced light, and its blurred copy (both at half size).
    targets: Vec<[PostImage; 2]>,
    /// The accumulated bounced light and its occlusion, a ring (see `HISTORY_SLOTS`), at half size.
    history: Vec<PostImage>,
    /// The linear depth each history slot was built from, at half size.
    history_depth: Vec<PostImage>,
    /// Whether the bounce light also takes the world probes (see [`set_probes`](Self::set_probes)):
    /// the light from surfaces the screen cannot see. Does nothing until probes are set.
    pub use_probes: bool,
    probes: Option<ProbeTexture>,
}

impl GlobalIllumination {
    /// Indirect light, switched on or off with `enabled`.
    pub fn new(setup: &PostSetup, enabled: bool) -> Result<Self> {
        Ok(Self {
            base: PostBase::new("Indirect light", enabled),
            intensity: 0.15,
            albedo: [0.8, 0.8, 0.8],
            reach: 0.25,
            fov_y: 60f32.to_radians(),
            near: 0.1,
            far: 100.0,
            world: Mat4::IDENTITY,
            worlds: [Mat4::IDENTITY; HISTORY_SLOTS],
            age: 0,
            counter: 0,
            trace: setup.pipeline(TRACE_FRAG_SPV, HDR_FORMAT)?,
            depth: setup.pipeline(DEPTH_FRAG_SPV, HDR_FORMAT)?,
            accumulate: setup.pipeline(ACCUMULATE_FRAG_SPV, HDR_FORMAT)?,
            blur: setup.pipeline(BLUR_FRAG_SPV, HDR_FORMAT)?,
            combine: setup.pipeline(COMBINE_FRAG_SPV, HDR_FORMAT)?,
            targets: Vec::new(),
            history: Vec::new(),
            history_depth: Vec::new(),
            use_probes: false,
            probes: None,
        })
    }

    /// Takes the camera's transform (camera space to world), vertical field of view and clip planes.
    /// The history follows the camera's motion, so the transform is needed every frame.
    pub fn set_camera(&mut self, world: Mat4, fov_y: f32, near: f32, far: f32) {
        self.world = world;
        self.fov_y = fov_y;
        self.near = near;
        self.far = far;
    }

    /// Uploads baked world probes (see [`ProbeGrid::bake`]). They replace any set before.
    pub fn set_probes(&mut self, gfx: &Graphics, grid: &ProbeGrid) -> Result<()> {
        let texture = ProbeTexture::upload(gfx, grid)?;
        self.clear_probes(gfx)?;
        self.probes = Some(texture);
        Ok(())
    }

    /// Drops the world probes; the bounce light then comes from the screen only.
    pub fn clear_probes(&mut self, gfx: &Graphics) -> Result<()> {
        if let Some(mut old) = self.probes.take() {
            // The GPU may still be reading the old probes from the last frame.
            unsafe { gfx.device().device_wait_idle()? };
            old.destroy(gfx);
        }
        Ok(())
    }

    /// Whether world probes are set.
    pub fn has_probes(&self) -> bool {
        self.probes.is_some()
    }
}

/// Half the extent, at least one texel.
fn half(extent: vk::Extent2D) -> vk::Extent2D {
    vk::Extent2D { width: (extent.width / 2).max(1), height: (extent.height / 2).max(1) }
}

impl PostProcess for GlobalIllumination {
    fn base(&self) -> &PostBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PostBase {
        &mut self.base
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn resize(&mut self, gfx: &Graphics, extent: vk::Extent2D) -> Result<()> {
        for mut frame in self.targets.drain(..) {
            for image in &mut frame {
                image.destroy(gfx);
            }
        }
        for mut image in self.history.drain(..).chain(self.history_depth.drain(..)) {
            image.destroy(gfx);
        }
        let h = half(extent);
        for _ in 0..crate::renderer::FRAMES_IN_FLIGHT {
            self.targets.push([PostImage::new(gfx, h, HDR_FORMAT, "indirect trace")?, PostImage::new(gfx, h, HDR_FORMAT, "indirect blur")?]);
        }
        for _ in 0..HISTORY_SLOTS {
            self.history.push(PostImage::new(gfx, h, HDR_FORMAT, "indirect history")?);
            self.history_depth.push(PostImage::new(gfx, h, HDR_FORMAT, "indirect history depth")?);
        }
        // The new images hold nothing: the history starts again.
        self.age = 0;
        self.worlds = [Mat4::IDENTITY; HISTORY_SLOTS];
        Ok(())
    }

    fn record(&mut self, cx: &PostContext, src: vk::ImageView, dst: &PostImage, frame: usize, scene: &SceneInputs) -> Result<()> {
        let write = (self.counter % HISTORY_SLOTS as u64) as usize;
        let read = ((self.counter + 2) % HISTORY_SLOTS as u64) as usize;
        // The history from two frames ago is finished, and was built with the camera it stored.
        let built = self.age >= 2;
        // Takes this frame's view space into the one of the history's frame (a rigid transform).
        let relative = self.worlds[read].inverse() * self.world;
        let row = |i: usize| [relative.x_axis[i], relative.y_axis[i], relative.z_axis[i], relative.w_axis[i]];
        let rows = [row(0), row(1), row(2)];

        let [trace, blurred] = &self.targets[frame];
        let h = trace.extent();
        let extent = dst.extent();
        let aspect = extent.width as f32 / extent.height.max(1) as f32;
        let tan_half = (self.fov_y * 0.5).tan();
        let depth = scene.scene_depth;
        let clip = [self.near, self.far, 0.0];

        // 1. Bounced light and occlusion, traced at half size with this frame's noise.
        cx.begin(trace);
        cx.draw(self.trace, &[src, depth, depth], PostPush::for_target(h, [tan_half, aspect, self.reach, (self.counter % 4096) as f32], clip))?;
        cx.end(trace);

        // 2. The linear depth of this frame, kept with the history.
        cx.begin(&self.history_depth[write]);
        cx.draw(self.depth, &[depth, depth, depth], PostPush::for_target(h, [0.0; 4], clip))?;
        cx.end(&self.history_depth[write]);

        // 3. Blended into the history, reprojected to where the surfaces were.
        let blend = if built { BLEND } else { 1.0 };
        cx.begin(&self.history[write]);
        cx.draw(
            self.accumulate,
            &[trace.view(), self.history[read].view(), self.history_depth[read].view(), depth],
            PostPush::for_target(h, [blend, if built { 1.0 } else { 0.0 }, tan_half, aspect], clip).with_rows(rows),
        )?;
        cx.end(&self.history[write]);

        // 4. Smoothed, weighting by the surface plane. With probes, the light from them is added at
        // each pixel (their transform takes this frame's view space to the world).
        let probe_view = self.probes.as_ref().map(|p| p.view()).unwrap_or(depth);
        let use_probes = if self.use_probes && self.probes.is_some() { 1.0 } else { 0.0 };
        let world_row = |i: usize| [self.world.x_axis[i], self.world.y_axis[i], self.world.z_axis[i], self.world.w_axis[i]];
        let world_rows = [world_row(0), world_row(1), world_row(2)];
        cx.begin(blurred);
        cx.draw(
            self.blur,
            &[self.history[write].view(), depth, probe_view],
            PostPush::for_target(h, [use_probes, 0.0, tan_half, aspect], clip).with_rows(world_rows),
        )?;
        cx.end(blurred);

        // 5. The picture plus the bounced light, tinted by the albedo and darkened where enclosed.
        cx.begin(dst);
        cx.draw(self.combine, &[src, blurred.view(), blurred.view()], PostPush::for_target(extent, [self.intensity, 0.0, 0.0, 0.0], self.albedo))?;
        cx.end(dst);

        self.worlds[write] = self.world;
        self.age = self.age.saturating_add(1);
        self.counter += 1;
        Ok(())
    }

    fn properties(&self) -> Vec<Property> {
        vec![
            Property::float("Intensity", 0.0, 8.0, 0.1, self.intensity),
            Property::vec3("Albedo", 0.0, 1.0, 0.05, self.albedo),
            Property::float("Reach", 0.05, 4.0, 0.05, self.reach),
            Property::boolean("Use probes", self.use_probes),
        ]
    }

    fn set_property(&mut self, name: &str, value: PropertyValue) -> bool {
        match (name, value) {
            ("Intensity", PropertyValue::Float(v)) => self.intensity = v,
            ("Albedo", PropertyValue::Vec3(v)) => self.albedo = v,
            ("Reach", PropertyValue::Float(v)) => self.reach = v,
            ("Use probes", PropertyValue::Bool(v)) => self.use_probes = v,
            _ => return false,
        }
        true
    }

    fn destroy(&mut self, gfx: &Graphics) {
        let device = gfx.device();
        unsafe {
            device.destroy_pipeline(self.trace, None);
            device.destroy_pipeline(self.depth, None);
            device.destroy_pipeline(self.accumulate, None);
            device.destroy_pipeline(self.blur, None);
            device.destroy_pipeline(self.combine, None);
        }
        if let Some(mut probes) = self.probes.take() {
            probes.destroy(gfx);
        }
        for mut frame in self.targets.drain(..) {
            for image in &mut frame {
                image.destroy(gfx);
            }
        }
        for mut image in self.history.drain(..).chain(self.history_depth.drain(..)) {
            image.destroy(gfx);
        }
    }
}
