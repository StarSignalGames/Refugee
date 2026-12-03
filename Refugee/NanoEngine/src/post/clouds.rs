//! Volumetric clouds seen from the camera, as a post effect: the clouds of the sky ([`Sky`](crate::render3d::Sky), which has the
//! settings and the weather), ray marched through up to three cloud layers from the camera to the depth of the scene (or to the
//! sky), so the camera can fly into, between and above them, and objects stand in front of and inside them.
//!
//! The march (`shaders/cloud_screen.comp`, with the technique of `cloud_march.glsl`) runs at half the picture's size, every
//! frame, on the GPU; `cloud_apply.frag` then puts the picture through the clouds (picture * transmittance + light), upsampling
//! the march with the depth so the clouds do not bleed over the edges of near objects. The sky draws the sky behind them; the
//! sky's lighting cube already holds the clouds' effect on the ambient light.
//!
//! Use: add it to the post stack with `post.add(&gfx, |setup| Clouds::new(setup))`, and every frame (from `on_post`, after
//! `Renderer3d::update_sky`) call [`prepare`](Clouds::prepare) with the renderer, the camera and the sky. With a sky that has no
//! clouds the effect is off and costs nothing.

use std::any::Any;
use std::rc::Rc;

use ash::vk;

use super::{HDR_FORMAT, PostBase, PostContext, PostImage, PostProcess, PostPush, PostSetup, Result, RtCamera, SceneInputs};
use crate::render3d::sky_clouds::{CloudFrame, CloudResources, HostBuffer, Image, as_bytes, create_image, destroy_image};
use crate::render3d::{Renderer3d, Sky};
use crate::renderer::FRAMES_IN_FLIGHT;
use crate::Graphics;

const SCREEN_SPV: &[u8] = include_bytes!("../../shaders/cloud_screen.comp.spv");
const TEMPORAL_SPV: &[u8] = include_bytes!("../../shaders/cloud_temporal.comp.spv");

/// This frame's weight in the temporal blend: the history keeps the rest, so about 1 / this frames are averaged.
const TEMPORAL_WEIGHT: f32 = 0.12;
const APPLY_FRAG_SPV: &[u8] = include_bytes!("../../shaders/cloud_apply.frag.spv");

/// The march's push constants (see `cloud_screen.comp`).
#[repr(C)]
#[derive(Clone, Copy)]
struct MarchPush {
    inv_view_proj: [f32; 16],
    camera: [f32; 4],
    forward: [f32; 4],
    params: [f32; 4],
    size: [u32; 4],
}

/// The temporal pass's push constants (see `cloud_temporal.comp`).
#[repr(C)]
#[derive(Clone, Copy)]
struct TemporalPush {
    inv_view_proj: [f32; 16],
    prev_view_proj: [f32; 16],
    camera: [f32; 4],
    forward: [f32; 4],
    params: [f32; 4],
    size: [u32; 4],
}

/// A frame's march: the clouds' light and transmittance, the depths (the scene's view depth and the clouds' mean distance) of each
/// texel, and the result after the temporal blend. The frame after reads this slot's result and depths as its history.
struct Slot {
    medium: Image,
    medium_depth: Image,
    history: Image,
}

/// The volumetric clouds, as a post effect (see the module documentation).
pub struct Clouds {
    base: PostBase,
    gfx: Graphics,
    global_on: bool,
    resources: Option<Rc<CloudResources>>,
    camera: Option<RtCamera>,
    block: Option<CloudFrame>,
    counter: u32,
    slots: Vec<Slot>,
    extent: [u32; 2],
    march: vk::Pipeline,
    march_layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    temporal: vk::Pipeline,
    temporal_layout: vk::PipelineLayout,
    temporal_set_layout: vk::DescriptorSetLayout,
    apply: vk::Pipeline,
    pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    temporal_sets: Vec<vk::DescriptorSet>,
    buffers: Vec<HostBuffer>,
    depth_sampler: vk::Sampler,
    history_sampler: vk::Sampler,
    /// Whether the slots' images have been given their layouts.
    initialised: bool,
    /// Whether the history is usable (not after a resize), the last frame recorded, and last frame's view-projection.
    history_valid: bool,
    recorded: u32,
    prev_view_proj: [f32; 16],
}

impl Clouds {
    pub fn new(setup: &PostSetup) -> Result<Self> {
        let gfx = setup.graphics().clone();
        let device = gfx.device().clone();
        let storage = vk::DescriptorType::STORAGE_IMAGE;
        let sampler = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
        // The march: the scene's depth, the two outputs, the table, the noise volumes, the weather maps and the frame's block.
        let types = [sampler, storage, storage, sampler, sampler, sampler, sampler, vk::DescriptorType::UNIFORM_BUFFER];
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = types
            .iter()
            .enumerate()
            .map(|(i, &ty)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(ty).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
            .collect();
        let set_layout = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)? };
        let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<MarchPush>() as u32)];
        let set_layouts = [set_layout];
        let march_layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&range), None)? };
        let march = compute_pipeline(&device, SCREEN_SPV, march_layout)?;
        // The temporal pass: this frame's march and depths, last frame's result and depths, and the result.
        let temporal_types = [storage, storage, sampler, sampler, storage];
        let temporal_bindings: Vec<vk::DescriptorSetLayoutBinding> = temporal_types
            .iter()
            .enumerate()
            .map(|(i, &ty)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(ty).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
            .collect();
        let temporal_set_layout = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&temporal_bindings), None)? };
        let temporal_range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<TemporalPush>() as u32)];
        let temporal_set_layouts = [temporal_set_layout];
        let temporal_layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&temporal_set_layouts).push_constant_ranges(&temporal_range), None)? };
        let temporal = compute_pipeline(&device, TEMPORAL_SPV, temporal_layout)?;
        let apply = setup.pipeline(APPLY_FRAG_SPV, HDR_FORMAT)?;
        let depth_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };
        let history_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };
        let frames = FRAMES_IN_FLIGHT as u32;
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(2 * frames).pool_sizes(&[
                    vk::DescriptorPoolSize::default().ty(sampler).descriptor_count(7 * frames),
                    vk::DescriptorPoolSize::default().ty(storage).descriptor_count(5 * frames),
                    vk::DescriptorPoolSize::default().ty(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(frames),
                ]),
                None,
            )?
        };
        let layouts = vec![set_layout; FRAMES_IN_FLIGHT];
        let sets = unsafe { device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts))? };
        let temporal_layouts = vec![temporal_set_layout; FRAMES_IN_FLIGHT];
        let temporal_sets = unsafe { device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&temporal_layouts))? };
        let buffers = (0..FRAMES_IN_FLIGHT).map(|_| HostBuffer::new(&gfx, "cloud frame", std::mem::size_of::<CloudFrame>() as u64)).collect::<Result<Vec<_>>>()?;
        Ok(Self {
            base: PostBase::new("Clouds", false),
            gfx,
            global_on: true,
            resources: None,
            camera: None,
            block: None,
            counter: 0,
            slots: Vec::new(),
            extent: [0, 0],
            march,
            march_layout,
            set_layout,
            temporal,
            temporal_layout,
            temporal_set_layout,
            apply,
            pool,
            sets,
            temporal_sets,
            buffers,
            depth_sampler,
            history_sampler,
            initialised: false,
            history_valid: false,
            recorded: 0,
            prev_view_proj: [0.0; 16],
        })
    }

    /// Call every frame (from `on_post`, after `Renderer3d::update_sky` for the frame): the effect draws `sky`'s clouds as seen
    /// from `camera`. Without clouds in the sky (or before the renderer has made the sky) it is off.
    pub fn prepare(&mut self, renderer: &Renderer3d, camera: RtCamera, sky: &Sky) {
        self.resources = renderer.cloud_resources();
        self.camera = Some(camera);
        self.counter = self.counter.wrapping_add(1);
        let (block, _) = sky.cloud_frame(self.counter);
        self.block = Some(block);
        self.base.enabled = self.global_on && self.resources.is_some() && sky.has_clouds();
    }

    /// Whether the effect is switched on (see [`PostProcess::set_enabled`]; the sky having no clouds turns it off as well).
    pub fn is_globally_enabled(&self) -> bool {
        self.global_on
    }
}

impl PostProcess for Clouds {
    fn base(&self) -> &PostBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PostBase {
        &mut self.base
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    /// The global switch: `false` turns the clouds off whatever `prepare` is given.
    fn set_enabled(&mut self, on: bool) {
        self.global_on = on;
        if !on {
            self.base.enabled = false;
        }
    }

    fn resize(&mut self, gfx: &Graphics, extent: vk::Extent2D) -> Result<()> {
        for mut slot in self.slots.drain(..) {
            destroy_image(gfx, &mut slot.medium);
            destroy_image(gfx, &mut slot.medium_depth);
            destroy_image(gfx, &mut slot.history);
        }
        // The march runs at half the picture's size.
        self.extent = [extent.width.div_ceil(2).max(1), extent.height.div_ceil(2).max(1)];
        for _ in 0..FRAMES_IN_FLIGHT {
            self.slots.push(Slot {
                medium: create_image(gfx, "cloud medium", vk::ImageType::TYPE_2D, vk::Format::R16G16B16A16_SFLOAT, [self.extent[0], self.extent[1], 1], 1)?,
                medium_depth: create_image(gfx, "cloud medium depth", vk::ImageType::TYPE_2D, vk::Format::R32G32_SFLOAT, [self.extent[0], self.extent[1], 1], 1)?,
                history: create_image(gfx, "cloud history", vk::ImageType::TYPE_2D, vk::Format::R16G16B16A16_SFLOAT, [self.extent[0], self.extent[1], 1], 1)?,
            });
        }
        self.initialised = false;
        self.history_valid = false;
        Ok(())
    }

    fn record(&mut self, cx: &PostContext, src: vk::ImageView, dst: &PostImage, frame: usize, scene: &SceneInputs) -> Result<()> {
        let (Some(camera), Some(block), Some(resources)) = (self.camera, self.block, self.resources.clone()) else { return Ok(()) };
        let device = self.gfx.device().clone();
        self.buffers[frame].write(&block);

        // The slots alternate: this frame's march and result, and last frame's (the history).
        let cur = &self.slots[(self.counter % 2) as usize];
        let prev = &self.slots[((self.counter + 1) % 2) as usize];
        let history_valid = self.history_valid && self.recorded + 1 == self.counter;
        let set = self.sets[frame];
        let temporal_set = self.temporal_sets[frame];
        let sampled = |(view, sampler): (vk::ImageView, vk::Sampler), layout: vk::ImageLayout| [vk::DescriptorImageInfo::default().image_view(view).sampler(sampler).image_layout(layout)];
        let general = |view: vk::ImageView| [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)];
        let read_only = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let depth = sampled((scene.scene_depth, self.depth_sampler), read_only);
        let medium = general(cur.medium.view);
        let medium_depth = general(cur.medium_depth.view);
        let resolved = general(cur.history.view);
        let history_in = sampled((prev.history.view, self.history_sampler), read_only);
        let history_depth_in = sampled((prev.medium_depth.view, self.depth_sampler), read_only);
        let ms = sampled(resources.ms(), read_only);
        let shape = sampled(resources.shape(), read_only);
        let detail = sampled(resources.detail(), read_only);
        let weather = sampled(resources.weather(), vk::ImageLayout::GENERAL);
        let buffer = [vk::DescriptorBufferInfo::default().buffer(self.buffers[frame].buffer).offset(0).range(std::mem::size_of::<CloudFrame>() as u64)];
        let (sampler_ty, storage_ty) = (vk::DescriptorType::COMBINED_IMAGE_SAMPLER, vk::DescriptorType::STORAGE_IMAGE);
        fn write<'a>(set: vk::DescriptorSet, binding: u32, ty: vk::DescriptorType, info: &'a [vk::DescriptorImageInfo]) -> vk::WriteDescriptorSet<'a> {
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).descriptor_type(ty).image_info(info)
        }
        let writes = [
            write(set, 0, sampler_ty, &depth),
            write(set, 1, storage_ty, &medium),
            write(set, 2, storage_ty, &medium_depth),
            write(set, 3, sampler_ty, &ms),
            write(set, 4, sampler_ty, &shape),
            write(set, 5, sampler_ty, &detail),
            write(set, 6, sampler_ty, &weather),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(7).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&buffer),
            write(temporal_set, 0, storage_ty, &medium),
            write(temporal_set, 1, storage_ty, &medium_depth),
            write(temporal_set, 2, sampler_ty, &history_in),
            write(temporal_set, 3, sampler_ty, &history_depth_in),
            write(temporal_set, 4, storage_ty, &resolved),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };

        let inv_view_proj = camera.view_proj.inverse().to_cols_array();
        let camera_pos = [camera.position.x, camera.position.y, camera.position.z, 0.0];
        let forward = [camera.forward.x, camera.forward.y, camera.forward.z, 0.0];
        let push = MarchPush {
            inv_view_proj,
            camera: camera_pos,
            forward,
            params: [camera.near, camera.far, (self.counter % 4096) as f32, 0.0],
            size: [self.extent[0], self.extent[1], 0, 0],
        };
        let temporal_push = TemporalPush {
            inv_view_proj,
            prev_view_proj: self.prev_view_proj,
            camera: camera_pos,
            forward,
            params: [TEMPORAL_WEIGHT, if history_valid { 1.0 } else { 0.0 }, camera.far, 0.0],
            size: [self.extent[0], self.extent[1], 0, 0],
        };
        let (march, march_layout, temporal, temporal_layout) = (self.march, self.march_layout, self.temporal, self.temporal_layout);
        let extent = self.extent;
        let first_use: Vec<vk::Image> = if self.initialised { Vec::new() } else { self.slots.iter().flat_map(|s| [s.medium_depth.image, s.history.image]).collect() };
        let (cur_medium, cur_depth, cur_history) = (cur.medium.image, cur.medium_depth.image, cur.history.image);
        let (history_view, depth_view) = (cur.history.view, cur.medium_depth.view);
        let readers = vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER;
        cx.compute(|cmd, device| unsafe {
            // The scene's depth was written by the frame's pass, the weather maps by this frame's sky update.
            let ready = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::SHADER_STORAGE_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&ready));
            // The first frame: every slot's history and depths get a readable layout (their contents are not used: the history is
            // not valid yet).
            for &image in &first_use {
                transition(device, cmd, image, vk::ImageLayout::UNDEFINED, read_only, vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE, readers, vk::AccessFlags2::SHADER_SAMPLED_READ);
            }
            // Earlier frames' applies read these images: wait for them, and discard what they held.
            for image in [cur_medium, cur_depth, cur_history] {
                transition(device, cmd, image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL, readers, vk::AccessFlags2::NONE, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE);
            }
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, march);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, march_layout, 0, &[set], &[]);
            device.cmd_push_constants(cmd, march_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(&push));
            device.cmd_dispatch(cmd, extent[0].div_ceil(8), extent[1].div_ceil(8), 1);

            let marched = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&marched));
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, temporal);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, temporal_layout, 0, &[temporal_set], &[]);
            device.cmd_push_constants(cmd, temporal_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(&temporal_push));
            device.cmd_dispatch(cmd, extent[0].div_ceil(8), extent[1].div_ceil(8), 1);

            // The result and the depths: read by the apply now, and by the next frame's temporal pass.
            for image in [cur_depth, cur_history] {
                transition(device, cmd, image, vk::ImageLayout::GENERAL, read_only, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE, readers, vk::AccessFlags2::SHADER_SAMPLED_READ);
            }
        });

        // The apply: the picture through the clouds, upsampled with the depth (tint: the depth buffer's planes).
        let apply_push = PostPush::for_target(dst.extent(), [0.0; 4], [camera.near, camera.far, 0.0]);
        cx.begin(dst);
        cx.draw(self.apply, &[src, history_view, depth_view, scene.scene_depth], apply_push)?;
        cx.end(dst);
        self.initialised = true;
        self.history_valid = true;
        self.recorded = self.counter;
        self.prev_view_proj = camera.view_proj.to_cols_array();
        Ok(())
    }

    fn destroy(&mut self, gfx: &Graphics) {
        let device = gfx.device();
        unsafe {
            let _ = device.device_wait_idle();
            device.destroy_pipeline(self.march, None);
            device.destroy_pipeline(self.apply, None);
            device.destroy_pipeline(self.temporal, None);
            device.destroy_pipeline_layout(self.march_layout, None);
            device.destroy_pipeline_layout(self.temporal_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_descriptor_set_layout(self.temporal_set_layout, None);
            device.destroy_sampler(self.depth_sampler, None);
            device.destroy_sampler(self.history_sampler, None);
        }
        for mut buffer in self.buffers.drain(..) {
            buffer.destroy(gfx);
        }
        for mut slot in self.slots.drain(..) {
            destroy_image(gfx, &mut slot.medium);
            destroy_image(gfx, &mut slot.medium_depth);
            destroy_image(gfx, &mut slot.history);
        }
        self.resources = None;
    }
}

/// A compute pipeline running `spv` with `layout`.
fn compute_pipeline(device: &ash::Device, spv: &[u8], layout: vk::PipelineLayout) -> Result<vk::Pipeline> {
    let info = vk::ShaderModuleCreateInfo { code_size: spv.len(), p_code: spv.as_ptr().cast(), ..Default::default() };
    let module = unsafe { device.create_shader_module(&info, None)? };
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    let infos = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
    let pipeline = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &infos, None).map_err(|(_, e)| format!("cloud pipeline: {e:?}"))?[0] };
    unsafe { device.destroy_shader_module(module, None) };
    Ok(pipeline)
}

/// A layout transition of an image, with its synchronisation.
fn transition(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    let barrier = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old)
        .new_layout(new)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 })];
    unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barrier)) };
}
