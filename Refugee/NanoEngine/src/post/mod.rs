//! Post-processing. The scene is drawn into an HDR target (floats, so light over 1.0 survives),
//! then the enabled post processes each read the picture and write the next, and the last one
//! goes to the screen. The UI is drawn after all of it, on top, so it is never affected.
//!
//! Every effect is a [`PostProcess`]. The trait holds what all effects share: a name and an
//! on/off switch, from [`PostBase`], with default methods that read them. An effect says how it
//! records its passes ([`PostProcess::record`]) and which targets it needs ([`PostProcess::resize`]).
//! Add one with [`PostStack::add`]; get it back to change it with [`PostStack::get_mut`].

mod bloom;
mod clouds;
mod gi;
mod depth_of_field;
mod motion_blur;
mod raytrace;
mod skin_scatter;
mod ssr;
mod taa;
mod volume;

use std::any::Any;

use ash::{Device, vk};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;

pub use bloom::Bloom;

/// The tone curve at the end of the chain, for a frame the 3D renderer drew.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToneCurve {
    /// Extended Reinhard: light at 4 and above is white.
    #[default]
    Reinhard,
    /// AgX, as Blender's AgX view transform (Medium High Contrast look): highlights roll off to white without hard clipping.
    AgX,
}
/// The colour grade of a 3D frame, applied after the tone curve at the end of the chain. The default changes nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorGrade {
    /// 1 leaves the colours, 0 is grey, more is richer.
    pub saturation: f32,
    /// 1 leaves the picture, more pulls darks and lights apart around mid grey.
    pub contrast: f32,
    /// A colour the darks are multiplied by, and the lights (white leaves them).
    pub shadows: [f32; 3],
    pub highlights: [f32; 3],
    /// How much the corners darken (0 not at all).
    pub vignette: f32,
}

impl Default for ColorGrade {
    fn default() -> Self {
        Self { saturation: 1.0, contrast: 1.0, shadows: [1.0; 3], highlights: [1.0; 3], vignette: 0.0 }
    }
}

pub use gi::GlobalIllumination;
pub use depth_of_field::DepthOfField;
pub use motion_blur::MotionBlur;
pub use skin_scatter::SkinScattering;
pub use raytrace::{RayTracing, RayTracingQuality, RtCamera};
pub use clouds::Clouds;
pub use ssr::{Ssr, SsrDebug};
pub use taa::{JitterPattern, Taa};
pub use volume::{FogNoise, FogVolume, MAX_FOG_VOLUMES, Volumetrics};

use crate::renderer::{DEPTH_FORMAT, FRAMES_IN_FLIGHT};
use crate::Graphics;
use crate::properties::{Property, PropertyValue};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Format of the HDR scene and of every post target: floats, so bright light is kept.
pub const HDR_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

const FULLSCREEN_VERT_SPV: &[u8] = include_bytes!("../../shaders/fullscreen.vert.spv");
const OUTPUT_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_output.frag.spv");

/// Descriptor sets one frame can allocate for its passes (each pass takes one).
const SETS_PER_FRAME: u32 = 256;
/// Image inputs every pass can read (bindings 0 to 3).
const INPUTS: usize = 5;
/// The format of the motion pass's velocity target: screen-space motion, in UV units.
// 32-bit: a slow surface moves a tiny fraction of a pixel per frame, which 16-bit floats cannot
// hold steadily (they flicker between zero and their smallest steps).
pub const VELOCITY_FORMAT: vk::Format = vk::Format::R32G32_SFLOAT;
/// The format of the motion pass's surface target: the world normal (octahedral, in rg), the roughness (b) and the metallic factor (a).
pub const SURFACE_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// The push constants every post pass takes (see `shaders/post_common.glsl`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PostPush {
    /// 1 / width, 1 / height, width, height of the target being written.
    pub screen: [f32; 4],
    /// Per pass: see its shader.
    pub params: [f32; 4],
    /// A colour (the bloom's tint).
    pub tint: [f32; 4],
    /// Three rows of a transform (the indirect light's reprojection). Passes that do not use them
    /// leave them zero; a shader reads only the part of this block it declares.
    pub ext: [[f32; 4]; 3],
}

impl PostPush {
    /// The push constants for a pass writing a target of `extent`, with the given parameters.
    pub fn for_target(extent: vk::Extent2D, params: [f32; 4], tint: [f32; 3]) -> Self {
        let (w, h) = (extent.width.max(1) as f32, extent.height.max(1) as f32);
        Self { screen: [1.0 / w, 1.0 / h, w, h], params, tint: [tint[0], tint[1], tint[2], 0.0], ext: [[0.0; 4]; 3] }
    }

    /// The same push constants with a transform's rows in `ext`.
    pub fn with_rows(mut self, rows: [[f32; 4]; 3]) -> Self {
        self.ext = rows;
        self
    }
}

/// What every post process has in common: its name, and whether it runs.
pub struct PostBase {
    name: &'static str,
    pub(crate) enabled: bool,
}

impl PostBase {
    pub fn new(name: &'static str, enabled: bool) -> Self {
        Self { name, enabled }
    }
}

/// A post process: reads the picture, writes the next one. Implement [`base`](Self::base),
/// [`base_mut`](Self::base_mut) and [`as_any_mut`](Self::as_any_mut) (one line each), then the
/// effect itself in [`resize`](Self::resize), [`record`](Self::record) and [`destroy`](Self::destroy).
pub trait PostProcess: Any {
    fn base(&self) -> &PostBase;
    fn base_mut(&mut self) -> &mut PostBase;
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// The effect's name, as the test screens show it.
    fn name(&self) -> &'static str {
        self.base().name
    }
    /// Whether the effect runs this frame.
    fn enabled(&self) -> bool {
        self.base().enabled
    }
    fn set_enabled(&mut self, on: bool) {
        self.base_mut().enabled = on;
    }

    /// Whether an enabled effect has anything to do in this frame (the chain skips it when not).
    fn active(&self, _scene: &SceneInputs) -> bool {
        true
    }

    /// Makes the effect's own targets for a picture of `extent`. Called when the size changes,
    /// after the GPU is idle. Replace (and free) whatever it made before.
    fn resize(&mut self, gfx: &Graphics, extent: vk::Extent2D) -> Result<()>;

    /// Records the effect for `frame`: reads `src`, and writes all of `dst`. `dst` is not open:
    /// open it with [`PostContext::begin`] for the pass that writes it, and close it with
    /// [`PostContext::end`] (an effect may open its own targets first, which must be closed again).
    fn record(&mut self, cx: &PostContext, src: vk::ImageView, dst: &PostImage, frame: usize, scene: &SceneInputs) -> Result<()>;

    /// Frees everything the effect made.
    fn destroy(&mut self, gfx: &Graphics);

    /// The settings the effect offers to an editor, with their current values (none by default). The list is written by hand by
    /// each effect (see [`crate::properties`]).
    fn properties(&self) -> Vec<Property> {
        Vec::new()
    }

    /// Writes one of its properties by name; returns whether it was applied (a name it does not have, or a value of the wrong
    /// kind, is not).
    fn set_property(&mut self, _name: &str, _value: PropertyValue) -> bool {
        false
    }
}

/// A colour image a post pass renders into and then samples.
pub struct PostImage {
    image: vk::Image,
    view: vk::ImageView,
    extent: vk::Extent2D,
    allocation: Option<Allocation>,
}

impl PostImage {
    pub(crate) fn new(gfx: &Graphics, extent: vk::Extent2D, format: vk::Format, name: &str) -> Result<Self> {
        Self::create(gfx, extent, format, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED, vk::ImageAspectFlags::COLOR, name)
    }

    /// A depth image: the motion pass draws into it, and the motion blur reads it.
    pub(crate) fn new_depth(gfx: &Graphics, extent: vk::Extent2D, name: &str) -> Result<Self> {
        Self::create(
            gfx,
            extent,
            DEPTH_FORMAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::DEPTH,
            name,
        )
    }

    fn create(gfx: &Graphics, extent: vk::Extent2D, format: vk::Format, usage: vk::ImageUsageFlags, aspect: vk::ImageAspectFlags, name: &str) -> Result<Self> {
        let device = gfx.device();
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width: extent.width.max(1), height: extent.height.max(1), depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let allocation = gfx.allocate(name, reqs, MemoryLocation::GpuOnly, false)?;
        unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset())? };
        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(aspect_range(aspect)),
                None,
            )?
        };
        Ok(Self { image, view, extent, allocation: Some(allocation) })
    }

    pub(crate) fn destroy(&mut self, gfx: &Graphics) {
        let device = gfx.device();
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
        }
        if let Some(allocation) = self.allocation.take() {
            gfx.free(allocation);
        }
    }

    /// The size of the picture this image holds.
    pub fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    /// The view to sample it with.
    pub fn view(&self) -> vk::ImageView {
        self.view
    }
}

fn color_range() -> vk::ImageSubresourceRange {
    aspect_range(vk::ImageAspectFlags::COLOR)
}

fn aspect_range(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }
}

/// Takes an image to a colour attachment for writing (its old contents are discarded).
pub(crate) unsafe fn to_attachment(device: &Device, cmd: vk::CommandBuffer, image: vk::Image) {
    let barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
        .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .image(image)
        .subresource_range(color_range())];
    unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers)) };
}

/// Takes an image from being written to being sampled by the next pass.
pub(crate) unsafe fn to_sampled(device: &Device, cmd: vk::CommandBuffer, image: vk::Image) {
    let barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image(image)
        .subresource_range(color_range())];
    unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers)) };
}

/// This frame's scene buffers for the motion pass: the velocity target and its depth, as the
/// motion pass draws them and the motion blur reads them.
#[derive(Clone, Copy)]
pub(crate) struct MotionTargets {
    pub(crate) velocity: vk::Image,
    pub(crate) velocity_view: vk::ImageView,
    pub(crate) depth: vk::Image,
    pub(crate) depth_view: vk::ImageView,
    /// The surface target (see [`SURFACE_FORMAT`]).
    pub(crate) surface: vk::Image,
    pub(crate) surface_view: vk::ImageView,
    pub(crate) extent: vk::Extent2D,
}

/// The scene's buffers for the effects that read the scene (not the picture): the velocity and
/// the depth views of this frame.
#[derive(Clone, Copy)]
pub struct SceneInputs {
    /// The motion pass's velocity and depth (valid only in frames the motion pass drew).
    pub velocity: vk::ImageView,
    pub depth: vk::ImageView,
    /// The motion pass's surface target: each pixel's world normal (octahedral, in rg), roughness (b) and metallic factor (a), from the
    /// materials' factors (roughness 1 where no mesh is). Valid only in frames the motion pass drew.
    pub surface: vk::ImageView,
    /// The scene's own depth, from the frame's main pass (always valid).
    pub scene_depth: vk::ImageView,
    /// The G-buffer's skin, in frames that drew any (see [`SkinScattering`]).
    pub(crate) skin: Option<crate::renderer::SkinFrame>,
}

/// What a post process records with: the command buffer, and the passes it can draw.
pub struct PostContext<'a> {
    device: &'a Device,
    cmd: vk::CommandBuffer,
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    sampler: vk::Sampler,
}

impl PostContext<'_> {
    /// Opens `target` for a full-screen pass. Its old contents are discarded: the pass writes all of it.
    pub fn begin(&self, target: &PostImage) {
        unsafe {
            to_attachment(self.device, self.cmd, target.image);
        }
        self.begin_view(target.view, target.extent, vk::AttachmentLoadOp::DONT_CARE);
    }

    /// Closes `target` and makes it readable by the next pass.
    pub fn end(&self, target: &PostImage) {
        self.end_rendering();
        unsafe { to_sampled(self.device, self.cmd, target.image) };
    }

    /// Records compute work into the frame (for a pass that is not a picture: ray tracing). The
    /// callback gets the frame's command buffer and the device.
    pub fn compute(&self, record: impl FnOnce(vk::CommandBuffer, &Device)) {
        record(self.cmd, self.device);
    }

    /// Draws one full-screen triangle with `pipeline`, reading up to four images (bindings 0
    /// to 3), with `push`. The target must be open (see [`begin`](Self::begin)).
    pub fn draw(&self, pipeline: vk::Pipeline, inputs: &[vk::ImageView], push: PostPush) -> Result<()> {
        // Inputs not given are bound to the first one (no pass reads them).
        let views: [vk::ImageView; INPUTS] = std::array::from_fn(|i| inputs.get(i).copied().unwrap_or(inputs[0]));
        let device = self.device;
        let set_layouts = [self.set_layout];
        let set = unsafe {
            device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&set_layouts))?[0]
        };
        let infos: [vk::DescriptorImageInfo; INPUTS] = views.map(|view| {
            vk::DescriptorImageInfo::default()
                .sampler(self.sampler)
                .image_view(view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        });
        let writes: Vec<vk::WriteDescriptorSet> = (0..INPUTS)
            .map(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(std::slice::from_ref(&infos[i]))
            })
            .collect();
        let bytes = unsafe { std::slice::from_raw_parts(&push as *const PostPush as *const u8, std::mem::size_of::<PostPush>()) };
        unsafe {
            device.update_descriptor_sets(&writes, &[]);
            device.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_bind_descriptor_sets(self.cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[set], &[]);
            device.cmd_push_constants(self.cmd, self.layout, vk::ShaderStageFlags::FRAGMENT, 0, bytes);
            device.cmd_draw(self.cmd, 3, 1, 0, 0);
        }
        Ok(())
    }

    fn begin_view(&self, view: vk::ImageView, extent: vk::Extent2D, load: vk::AttachmentLoadOp) {
        let color = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(load)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent })
            .layer_count(1)
            .color_attachments(&color);
        let viewport = vk::Viewport { x: 0.0, y: 0.0, width: extent.width as f32, height: extent.height as f32, min_depth: 0.0, max_depth: 1.0 };
        let scissor = vk::Rect2D { offset: vk::Offset2D::default(), extent };
        unsafe {
            self.device.cmd_begin_rendering(self.cmd, &info);
            self.device.cmd_set_viewport(self.cmd, 0, &[viewport]);
            self.device.cmd_set_scissor(self.cmd, 0, &[scissor]);
        }
    }

    fn end_rendering(&self) {
        unsafe { self.device.cmd_end_rendering(self.cmd) };
    }
}

/// What a post process is built with: the device, and the shared layout and shader.
pub struct PostSetup<'a> {
    gfx: &'a Graphics,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
}

impl PostSetup<'_> {
    /// The device, for making resources.
    pub fn graphics(&self) -> &Graphics {
        self.gfx
    }

    /// A full-screen pipeline running `frag_spv` (a fragment shader for `shaders/post_common.glsl`),
    /// writing a target of `format`.
    pub fn pipeline(&self, frag_spv: &[u8], format: vk::Format) -> Result<vk::Pipeline> {
        let device = self.gfx.device();
        let frag = create_shader(device, frag_spv)?;
        let pipeline = create_pipeline(device, self.layout, self.vert, frag, format);
        unsafe { device.destroy_shader_module(frag, None) };
        pipeline
    }
}

/// The effects in order, the targets they share, and the screen pass that ends the chain.
pub struct PostStack {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    sampler: vk::Sampler,
    vert: vk::ShaderModule,
    pools: Vec<vk::DescriptorPool>,
    output: vk::Pipeline,
    processes: Vec<Box<dyn PostProcess>>,
    /// The HDR scene, one per frame in flight: the renderer draws into it.
    scene: Vec<PostImage>,
    /// Two HDR pictures per frame, that the effects take turns writing.
    pong: Vec<[PostImage; 2]>,
    /// Per frame: the velocity target, its depth and the surface target, drawn by the motion pass.
    motion: Vec<(PostImage, PostImage, PostImage)>,
    extent: vk::Extent2D,
    /// The exposure the tone curve applies to a 3D frame (see [`set_exposure`](Self::set_exposure)).
    exposure: f32,
    tone_curve: ToneCurve,
    grade: ColorGrade,
}

impl PostStack {
    /// An empty chain whose last pass writes to a swapchain of `output_format`.
    pub(crate) fn new(gfx: &Graphics, output_format: vk::Format) -> Result<Self> {
        let device = gfx.device();
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..INPUTS as u32)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            })
            .collect();
        let set_layout = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)? };
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(std::mem::size_of::<PostPush>() as u32)];
        let set_layouts = [set_layout];
        let layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&push_ranges), None)?
        };
        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };
        let vert = create_shader(device, FULLSCREEN_VERT_SPV)?;
        let pools = (0..FRAMES_IN_FLIGHT)
            .map(|_| {
                let sizes = [vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(SETS_PER_FRAME * INPUTS as u32)];
                unsafe { device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(SETS_PER_FRAME).pool_sizes(&sizes), None) }
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let setup = PostSetup { gfx, layout, vert };
        let output = setup.pipeline(OUTPUT_FRAG_SPV, output_format)?;
        Ok(Self {
            set_layout,
            layout,
            sampler,
            vert,
            pools,
            output,
            processes: Vec::new(),
            scene: Vec::new(),
            pong: Vec::new(),
            motion: Vec::new(),
            extent: vk::Extent2D::default(),
            exposure: 1.0,
            tone_curve: ToneCurve::default(),
            grade: ColorGrade::default(),
        })
    }

    /// The curve that turns a 3D frame's light into the picture (see [`ToneCurve`]).
    pub fn set_tone_curve(&mut self, curve: ToneCurve) {
        self.tone_curve = curve;
    }

    /// The colour grade of 3D frames (see [`ColorGrade`]).
    pub fn set_grade(&mut self, grade: ColorGrade) {
        self.grade = grade;
    }

    pub fn grade(&self) -> ColorGrade {
        self.grade
    }

    pub fn tone_curve(&self) -> ToneCurve {
        self.tone_curve
    }

    /// The exposure of 3D frames: the light is multiplied by it before the tone curve, at the end of the chain (1 by
    /// default; 2 is one stop brighter). The lit passes write linear HDR light, so every effect works on real light
    /// values and the curve runs once. Frames of 2D drawing only are not tone mapped.
    pub fn set_exposure(&mut self, exposure: f32) {
        self.exposure = exposure.max(0.0);
    }

    pub fn exposure(&self) -> f32 {
        self.exposure
    }

    /// Adds an effect to the end of the chain. `make` builds it from the shared setup.
    pub fn add<P: PostProcess>(&mut self, gfx: &Graphics, make: impl FnOnce(&PostSetup) -> Result<P>) -> Result<()> {
        let mut process = {
            let setup = PostSetup { gfx, layout: self.layout, vert: self.vert };
            make(&setup)?
        };
        if self.extent.width > 0 {
            process.resize(gfx, self.extent)?;
        }
        self.processes.push(Box::new(process));
        Ok(())
    }

    /// The effect of type `P` in the chain, to change it (for example switch it on or off).
    pub fn get_mut<P: PostProcess>(&mut self) -> Option<&mut P> {
        self.processes.iter_mut().find_map(|p| p.as_any_mut().downcast_mut::<P>())
    }

    /// Every effect's name, in the order they run, and whether each is on.
    pub fn effects(&self) -> Vec<(&'static str, bool)> {
        self.processes.iter().map(|p| (p.name(), p.enabled())).collect()
    }

    /// The properties of the `index`th effect (in the order of [`effects`](Self::effects)), with their current values.
    pub fn properties_of(&self, index: usize) -> Vec<Property> {
        self.processes.get(index).map(|p| p.properties()).unwrap_or_default()
    }

    /// Writes a property of the `index`th effect by name; returns whether it was applied.
    pub fn set_property_of(&mut self, index: usize, name: &str, value: PropertyValue) -> bool {
        self.processes.get_mut(index).is_some_and(|p| p.set_property(name, value))
    }

    /// Switches the `index`th effect on or off.
    pub fn set_enabled_of(&mut self, index: usize, on: bool) {
        if let Some(process) = self.processes.get_mut(index) {
            process.set_enabled(on);
        }
    }

    /// Makes the targets for a picture of `extent`. Call after the GPU is idle.
    pub(crate) fn resize(&mut self, gfx: &Graphics, extent: vk::Extent2D) -> Result<()> {
        if extent == self.extent && !self.scene.is_empty() {
            return Ok(());
        }
        self.destroy_targets(gfx);
        for _ in 0..FRAMES_IN_FLIGHT {
            self.scene.push(PostImage::new(gfx, extent, HDR_FORMAT, "scene")?);
            self.pong.push([PostImage::new(gfx, extent, HDR_FORMAT, "post a")?, PostImage::new(gfx, extent, HDR_FORMAT, "post b")?]);
            self.motion.push((
                PostImage::new(gfx, extent, VELOCITY_FORMAT, "velocity")?,
                PostImage::new_depth(gfx, extent, "motion depth")?,
                PostImage::new(gfx, extent, SURFACE_FORMAT, "motion surface")?,
            ));
        }
        for process in &mut self.processes {
            process.resize(gfx, extent)?;
        }
        self.extent = extent;
        Ok(())
    }

    /// This frame's motion targets (the motion pass draws into them).
    pub(crate) fn motion_targets(&self, frame: usize) -> MotionTargets {
        let (velocity, depth, surface) = &self.motion[frame];
        MotionTargets {
            velocity: velocity.image,
            velocity_view: velocity.view,
            depth: depth.image,
            depth_view: depth.view,
            surface: surface.image,
            surface_view: surface.view,
            extent: self.extent,
        }
    }

    /// The HDR scene's view for `frame`, opened for drawing (the renderer draws into it with its
    /// own render pass, then calls [`run`](Self::run)).
    pub(crate) fn begin_scene(&self, device: &Device, cmd: vk::CommandBuffer, frame: usize) -> vk::ImageView {
        unsafe { to_attachment(device, cmd, self.scene[frame].image) };
        self.scene[frame].view
    }

    /// Runs the chain for `frame`: the scene through each enabled effect, then onto `target` (the
    /// swapchain image, already a colour attachment). The scene must have been drawn.
    pub(crate) fn run(&mut self, gfx: &Graphics, cmd: vk::CommandBuffer, frame: usize, target: vk::ImageView, scene_depth: vk::ImageView) -> Result<()> {
        let device = gfx.device();
        unsafe {
            device.reset_descriptor_pool(self.pools[frame], vk::DescriptorPoolResetFlags::empty())?;
            to_sampled(device, cmd, self.scene[frame].image);
        }
        let cx = PostContext { device, cmd, pool: self.pools[frame], set_layout: self.set_layout, layout: self.layout, sampler: self.sampler };
        let mut src = self.scene[frame].view;
        let scene = SceneInputs { velocity: self.motion[frame].0.view(), depth: self.motion[frame].1.view(), surface: self.motion[frame].2.view(), scene_depth, skin: gfx.take_skin() };
        let mut last = None;
        for process in self.processes.iter_mut().filter(|p| p.enabled() && p.active(&scene)) {
            // Write the picture not being read: the scene, or the other pong.
            let k = if last == Some(0) { 1 } else { 0 };
            let dst = &self.pong[frame][k];
            let _p = crate::profile::both(cmd, process.name());
            process.record(&cx, src, dst, frame, &scene)?;
            src = dst.view;
            last = Some(k);
        }
        let extent = self.extent;
        // A frame the 3D renderer drew is tone mapped here, once, with the exposure (see post_output.frag).
        let tone_map = if gfx.take_3d_frame() { 1.0 } else { 0.0 };
        let _p = crate::profile::both(cmd, "output (tone map)");
        cx.begin_output(target, extent);
        let g = self.grade;
        let mut push = PostPush::for_target(extent, [tone_map, self.exposure, if self.tone_curve == ToneCurve::AgX { 1.0 } else { 0.0 }, g.saturation], g.highlights)
            .with_rows([[g.shadows[0], g.shadows[1], g.shadows[2], g.vignette], [0.0; 4], [0.0; 4]]);
        push.tint[3] = g.contrast;
        cx.draw(self.output, &[src], push)?;
        cx.end_output();
        Ok(())
    }

    fn destroy_targets(&mut self, gfx: &Graphics) {
        for image in self.scene.iter_mut().chain(self.pong.iter_mut().flat_map(|p| p.iter_mut())) {
            image.destroy(gfx);
        }
        for (velocity, depth, surface) in self.motion.iter_mut() {
            velocity.destroy(gfx);
            depth.destroy(gfx);
            surface.destroy(gfx);
        }
        self.motion.clear();
        self.scene.clear();
        self.pong.clear();
    }

    /// Frees everything. Call after the GPU is idle, before the device goes.
    pub(crate) fn destroy(&mut self, gfx: &Graphics) {
        let device = gfx.device();
        for process in &mut self.processes {
            process.destroy(gfx);
        }
        self.processes.clear();
        self.destroy_targets(gfx);
        unsafe {
            device.destroy_pipeline(self.output, None);
            for pool in self.pools.drain(..) {
                device.destroy_descriptor_pool(pool, None);
            }
            device.destroy_shader_module(self.vert, None);
            device.destroy_sampler(self.sampler, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

impl PostContext<'_> {
    /// Opens the swapchain image for the last pass. It keeps what is there (the pass covers it).
    fn begin_output(&self, view: vk::ImageView, extent: vk::Extent2D) {
        self.begin_view(view, extent, vk::AttachmentLoadOp::LOAD);
    }

    fn end_output(&self) {
        self.end_rendering();
    }
}

fn create_shader(device: &Device, spv: &[u8]) -> Result<vk::ShaderModule> {
    let words = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
    Ok(unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)? })
}

/// A full-screen graphics pipeline: no vertices, no depth, writes every channel, one colour target.
fn create_pipeline(device: &Device, layout: vk::PipelineLayout, vert: vk::ShaderModule, frag: vk::ShaderModule, format: vk::Format) -> Result<vk::Pipeline> {
    let entry: &std::ffi::CStr = c"main";
    let stages = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vert).name(entry),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(frag).name(entry),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_attachments = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let formats = [format];
    let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);
    let pipelines = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, e)| e)?
    };
    Ok(pipelines[0])
}
