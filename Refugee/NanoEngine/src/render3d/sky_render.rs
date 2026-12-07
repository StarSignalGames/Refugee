//! The GPU side of the sky (see `sky.rs`): the environment cube map the scene is lit by, remade from the atmosphere (and the
//! clouds) each time the sky changes, and the pipeline that draws the sky itself.
//!
//! The cube is a [`TexCube`] the GPU writes: a compute pass renders the atmosphere and the clouds into the base level of each
//! face (`sky_cube.comp`), and a pass per level averages it into the next (`sky_cube_down.comp`), down to the single texel
//! that holds the whole sky's average (the diffuse light reads it; the levels above it are the reflections of rough
//! surfaces). It is small (64 texels a face): the sky is smooth.
//!
//! Both the cube and the sky draw read the multiple-scattering table, and the cube reads the clouds' noise and weather (see
//! `sky_clouds.rs`: [`CloudResources`], shared with the clouds' post effect). The sky draw draws the sky only: the clouds
//! the camera sees are drawn by the [`Clouds`](crate::Clouds) post effect, which can reach into them.

use std::rc::Rc;

use ash::vk;

use super::sky_clouds::{CLOUD_SHADOW_SIZE, CloudFrame, CloudResources, CloudShadowMap, CloudShadowPush, HostBuffer, Image, WeatherParams, as_bytes, create_image, destroy_image};
use super::{Result, SKY_VERT_SPV, build_pipeline, create_shader};
use crate::renderer::FRAMES_IN_FLIGHT;
use crate::{Graphics, TexCube};

const CUBE_SPV: &[u8] = include_bytes!("../../shaders/sky_cube.comp.spv");
const DOWN_SPV: &[u8] = include_bytes!("../../shaders/sky_cube_down.comp.spv");
const SHADOW_SPV: &[u8] = include_bytes!("../../shaders/cloud_shadow.comp.spv");
const SKY_FRAG_SPV: &[u8] = include_bytes!("../../shaders/sky_procedural.frag.spv");
const VIEW_SPV: &[u8] = include_bytes!("../../shaders/sky_view.comp.spv");
/// The sky-view table's size (see sky_view.glsl: they must match).
const VIEW_W: u32 = 384;
const VIEW_H: u32 = 256;

/// The environment cube's face size, in texels.
const CUBE_SIZE: u32 = 64;

/// The push constants of the sky draw: the inverse view-projection (the sky itself is in the frame's uniform block).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DrawPush {
    pub(crate) inverse_view_proj: [f32; 16],
}

pub(crate) struct SkyGpu {
    gfx: Graphics,
    /// The clouds' resources: the table, the noise, the weather.
    pub(crate) resources: Rc<CloudResources>,
    draw_set_layout: vk::DescriptorSetLayout,
    /// The sets the sky draw binds, per frame in flight: the multiple-scattering table and the frame's block (the sky).
    pub(crate) draw_sets: Vec<vk::DescriptorSet>,
    /// The environment cube map the scene is lit by.
    pub(crate) cube: Rc<TexCube>,
    pool: vk::DescriptorPool,
    write_set_layout: vk::DescriptorSetLayout,
    down_set_layout: vk::DescriptorSetLayout,
    write_layout: vk::PipelineLayout,
    down_layout: vk::PipelineLayout,
    write: vk::Pipeline,
    down: vk::Pipeline,
    /// The cube's base level written, per frame in flight (the frame's block of sky and clouds differs).
    write_sets: Vec<vk::DescriptorSet>,
    frame_buffers: Vec<HostBuffer>,
    /// Level k from level k - 1, for k from 1.
    down_sets: Vec<vk::DescriptorSet>,
    /// The sky draw.
    pub(crate) draw_layout: vk::PipelineLayout,
    pub(crate) draw: vk::Pipeline,
    /// The clouds' shadows: the pass fills this scratch map in for each light, then copies it into that light's own map.
    shadow_map: Rc<CloudShadowMap>,
    shadow_set_layout: vk::DescriptorSetLayout,
    shadow_layout: vk::PipelineLayout,
    shadow_pipeline: vk::Pipeline,
    shadow_sets: Vec<vk::DescriptorSet>,
    /// The sky-view table (see sky_view.glsl): the atmosphere in every direction, remade with the cube; the sky draw reads it.
    view_table: Image,
    view_sampler: vk::Sampler,
    view_set_layout: vk::DescriptorSetLayout,
    view_layout: vk::PipelineLayout,
    view_pipeline: vk::Pipeline,
    view_sets: Vec<vk::DescriptorSet>,
}

impl SkyGpu {
    pub(crate) fn new(gfx: &Graphics, color_format: vk::Format) -> Result<Self> {
        let device = gfx.device().clone();
        let shadow_map = Rc::new(CloudShadowMap::new(gfx)?);
        let resources = Rc::new(CloudResources::new(gfx)?);
        let cube = Rc::new(TexCube::dynamic(gfx, CUBE_SIZE)?);
        let levels = cube.mip_levels();

        let compute_bindings = |types: &[vk::DescriptorType]| -> Result<vk::DescriptorSetLayout> {
            let bindings: Vec<vk::DescriptorSetLayoutBinding> = types
                .iter()
                .enumerate()
                .map(|(i, &ty)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(ty).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
                .collect();
            Ok(unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)? })
        };
        let storage = vk::DescriptorType::STORAGE_IMAGE;
        let sampler = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
        // The cube's base level: the level, the table, the noise volumes, the weather maps and the frame's block.
        let write_set_layout = compute_bindings(&[storage, sampler, sampler, sampler, sampler, vk::DescriptorType::UNIFORM_BUFFER])?;
        let down_set_layout = compute_bindings(&[storage, storage])?;
        // The clouds' shadow map: the map, the noise volumes, the weather maps and the frame's block.
        let shadow_set_layout = compute_bindings(&[storage, sampler, sampler, sampler, vk::DescriptorType::UNIFORM_BUFFER])?;
        // The sky-view table: the table, the multiple-scattering table and the frame's block.
        let view_set_layout = compute_bindings(&[storage, sampler, vk::DescriptorType::UNIFORM_BUFFER])?;
        let draw_set_layout = {
            let bindings = [
                vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(sampler).descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ];
            unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)? }
        };
        let compute_layout = |set_layout: vk::DescriptorSetLayout, push: usize| -> Result<vk::PipelineLayout> {
            let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(push as u32)];
            let layouts = [set_layout];
            Ok(unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&range), None)? })
        };
        let write_layout = compute_layout(write_set_layout, 16)?;
        let down_layout = compute_layout(down_set_layout, 16)?;
        let shadow_layout = compute_layout(shadow_set_layout, std::mem::size_of::<CloudShadowPush>())?;
        let shadow_pipeline = compute_pipeline(&device, SHADOW_SPV, shadow_layout)?;
        let write = compute_pipeline(&device, CUBE_SPV, write_layout)?;
        let down = compute_pipeline(&device, DOWN_SPV, down_layout)?;
        let view_layout = compute_layout(view_set_layout, 16)?;
        let view_pipeline = compute_pipeline(&device, VIEW_SPV, view_layout)?;
        let view_table = create_image(gfx, "sky-view table", vk::ImageType::TYPE_2D, vk::Format::R16G16B16A16_SFLOAT, [VIEW_W, VIEW_H, 1], 2)?;
        // Round the azimuth it wraps; up and down it stops at the zenith and the nadir.
        let view_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };

        // The descriptors: the base level to write (per frame in flight), and each level's source and destination.
        let frames = FRAMES_IN_FLIGHT as u32;
        let down_count = levels - 1;
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(4 * frames + down_count).pool_sizes(&[
                    vk::DescriptorPoolSize::default().ty(storage).descriptor_count(3 * frames + 2 * down_count),
                    vk::DescriptorPoolSize::default().ty(sampler).descriptor_count(9 * frames),
                    vk::DescriptorPoolSize::default().ty(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(4 * frames),
                ]),
                None,
            )?
        };
        let alloc = |layout: vk::DescriptorSetLayout| -> Result<vk::DescriptorSet> {
            let layouts = [layout];
            Ok(unsafe { device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts))? }[0])
        };
        let write_sets = (0..FRAMES_IN_FLIGHT).map(|_| alloc(write_set_layout)).collect::<Result<Vec<_>>>()?;
        let shadow_sets = (0..FRAMES_IN_FLIGHT).map(|_| alloc(shadow_set_layout)).collect::<Result<Vec<_>>>()?;
        let draw_sets = (0..FRAMES_IN_FLIGHT).map(|_| alloc(draw_set_layout)).collect::<Result<Vec<_>>>()?;
        let view_sets = (0..FRAMES_IN_FLIGHT).map(|_| alloc(view_set_layout)).collect::<Result<Vec<_>>>()?;
        let down_sets = (0..down_count).map(|_| alloc(down_set_layout)).collect::<Result<Vec<_>>>()?;
        let frame_buffers = (0..FRAMES_IN_FLIGHT).map(|_| HostBuffer::new(gfx, "sky cloud frame", std::mem::size_of::<CloudFrame>() as u64)).collect::<Result<Vec<_>>>()?;

        let general = |level: u32| [vk::DescriptorImageInfo::default().image_view(cube.storage_view(level)).image_layout(vk::ImageLayout::GENERAL)];
        let sampled = |(view, sampler): (vk::ImageView, vk::Sampler), layout: vk::ImageLayout| [vk::DescriptorImageInfo::default().image_view(view).sampler(sampler).image_layout(layout)];
        let general_view = |view: vk::ImageView| [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)];
        let base = general(0);
        let read_only = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let ms = sampled(resources.ms(), read_only);
        let shape = sampled(resources.shape(), read_only);
        let detail = sampled(resources.detail(), read_only);
        let weather = sampled(resources.weather(), vk::ImageLayout::GENERAL);
        let buffer_infos: Vec<[vk::DescriptorBufferInfo; 1]> =
            frame_buffers.iter().map(|b| [vk::DescriptorBufferInfo::default().buffer(b.buffer).offset(0).range(std::mem::size_of::<CloudFrame>() as u64)]).collect();
        let mut infos: Vec<([vk::DescriptorImageInfo; 1], [vk::DescriptorImageInfo; 1])> = Vec::new();
        for k in 1..levels {
            infos.push((general(k - 1), general(k)));
        }
        let mut writes = Vec::new();
        for (set, buffer) in write_sets.iter().zip(&buffer_infos) {
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(0).descriptor_type(storage).image_info(&base));
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(1).descriptor_type(sampler).image_info(&ms));
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(2).descriptor_type(sampler).image_info(&shape));
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(3).descriptor_type(sampler).image_info(&detail));
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(4).descriptor_type(sampler).image_info(&weather));
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(5).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(buffer));
        }
        let shadow_target = general_view(shadow_map.storage_view());
        for (set, buffer) in shadow_sets.iter().zip(&buffer_infos) {
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(0).descriptor_type(storage).image_info(&shadow_target));
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(1).descriptor_type(sampler).image_info(&shape));
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(2).descriptor_type(sampler).image_info(&detail));
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(3).descriptor_type(sampler).image_info(&weather));
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(4).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(buffer));
        }
        let view_store = general_view(view_table.view);
        let view_read = [vk::DescriptorImageInfo::default().image_view(view_table.view).sampler(view_sampler).image_layout(read_only)];
        for (set, buffer) in view_sets.iter().zip(&buffer_infos) {
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(0).descriptor_type(storage).image_info(&view_store));
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(1).descriptor_type(sampler).image_info(&ms));
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(2).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(buffer));
        }
        for (set, buffer) in draw_sets.iter().zip(&buffer_infos) {
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(0).descriptor_type(sampler).image_info(&view_read));
            writes.push(vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(1).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(buffer));
        }
        for (k, (source, destination)) in infos.iter().enumerate() {
            writes.push(vk::WriteDescriptorSet::default().dst_set(down_sets[k]).dst_binding(0).descriptor_type(storage).image_info(source));
            writes.push(vk::WriteDescriptorSet::default().dst_set(down_sets[k]).dst_binding(1).descriptor_type(storage).image_info(destination));
        }
        unsafe { device.update_descriptor_sets(&writes, &[]) };

        // The sky draw: the sky-view table and the frame's block in a descriptor set, the camera in the push constants.
        let vert = create_shader(&device, SKY_VERT_SPV)?;
        let frag = create_shader(&device, SKY_FRAG_SPV)?;
        let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::FRAGMENT).offset(0).size(std::mem::size_of::<DrawPush>() as u32)];
        let draw_set_layouts = [draw_set_layout];
        let draw_layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&draw_set_layouts).push_constant_ranges(&range), None)? };
        let draw = build_pipeline(&device, draw_layout, vert, Some(frag), false, Some(color_format), Some((vk::CompareOp::LESS_OR_EQUAL, false)), false, vk::SampleCountFlags::TYPE_1);
        unsafe {
            device.destroy_shader_module(vert, None);
            device.destroy_shader_module(frag, None);
        }
        let draw = draw?;

        Ok(Self { gfx: gfx.clone(), resources, draw_set_layout, draw_sets, cube, pool, write_set_layout, down_set_layout, write_layout, down_layout, write, down, write_sets, frame_buffers, down_sets, draw_layout, draw, shadow_map, shadow_set_layout, shadow_layout, shadow_pipeline, shadow_sets, view_table, view_sampler, view_set_layout, view_layout, view_pipeline, view_sets })
    }

    /// Records the update of the weather maps, then the remaking of the environment cube from `frame` (the sky and the clouds)
    /// into `cmd` (outside any render pass): the base level from the atmosphere and the clouds, then each level from the one
    /// above, and the cube is readable by the shaders when it is done.
    pub(crate) fn update(&mut self, cmd: vk::CommandBuffer, frame_index: usize, frame: &CloudFrame, weather: WeatherParams) {
        // The air's colour: the table of the multiple scattering is baked again if it changed.
        let (rayleigh, mie) = frame.sky.air();
        self.resources.update_air(cmd, rayleigh, mie);
        self.resources.update_weather(cmd, weather);
        let slot = frame_index % FRAMES_IN_FLIGHT;
        self.frame_buffers[slot].write(frame);
        let device = self.gfx.device();
        let levels = self.cube.mip_levels();
        let image = self.cube.image();
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: levels, base_array_layer: 0, layer_count: 6 };
        let reads = vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER;
        unsafe {
            // The frames before may still read the cube: wait for them (an execution dependency), and discard what it held.
            let to_general = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(image)
                .subresource_range(range)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_general));

            // The sky-view table, which the sky draw reads (the frames before may still read it: wait for them).
            let view_range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 2 };
            let view_to_general = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(self.view_table.image)
                .subresource_range(view_range)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&view_to_general));
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.view_pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.view_layout, 0, &[self.view_sets[slot]], &[]);
            device.cmd_dispatch(cmd, VIEW_W.div_ceil(8), VIEW_H.div_ceil(8), 1);
            let view_to_read = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(self.view_table.image)
                .subresource_range(view_range)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&view_to_read));

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.write);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.write_layout, 0, &[self.write_sets[slot]], &[]);
            device.cmd_push_constants(cmd, self.write_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(&[CUBE_SIZE, 0u32, 0, 0]));
            device.cmd_dispatch(cmd, CUBE_SIZE.div_ceil(8), CUBE_SIZE.div_ceil(8), 6);

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.down);
            for k in 1..levels {
                let written = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
                device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&written));
                let size = (CUBE_SIZE >> k).max(1);
                device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.down_layout, 0, &[self.down_sets[(k - 1) as usize]], &[]);
                device.cmd_push_constants(cmd, self.down_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(&[size, 0u32, 0, 0]));
                device.cmd_dispatch(cmd, size.div_ceil(8), size.div_ceil(8), 6);
            }

            let to_read = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(reads)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(image)
                .subresource_range(range)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_read));
        }
    }
}

impl SkyGpu {
    /// Records the remaking of a light's clouds' shadow map (outside any render pass; after `update` made this frame's block): the
    /// share of the light the clouds let through, in the plane of the light's far shadow cascade (see `cloud_shadow.comp`). It is
    /// drawn into the scratch map, then copied into `target` (the light's own map, read by its lit passes and its volumetric light).
    pub(crate) fn update_cloud_shadow(&self, cmd: vk::CommandBuffer, frame_index: usize, push: CloudShadowPush, target: &CloudShadowMap) {
        let device = self.gfx.device();
        let slot = frame_index % FRAMES_IN_FLIGHT;
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let reads = vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER;
        let image = self.shadow_map.image();
        let dst = target.image();
        unsafe {
            // The frames before may still read the scratch map: wait for them, and discard what it held.
            let to_general = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(image)
                .subresource_range(range)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_general));
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.shadow_pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.shadow_layout, 0, &[self.shadow_sets[slot]], &[]);
            device.cmd_push_constants(cmd, self.shadow_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(&push));
            device.cmd_dispatch(cmd, CLOUD_SHADOW_SIZE / 8, CLOUD_SHADOW_SIZE / 8, 1);
            // Copy it into the light's map: the scratch map is read, the light's map (read by the frames before) is written.
            let to_copy_src = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(image)
                .subresource_range(range)];
            let to_copy_dst = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(dst)
                .subresource_range(range)];
            let barriers = [to_copy_src[0], to_copy_dst[0]];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
            let region = vk::ImageCopy::default()
                .src_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .dst_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .extent(vk::Extent3D { width: CLOUD_SHADOW_SIZE, height: CLOUD_SHADOW_SIZE, depth: 1 });
            device.cmd_copy_image(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
            // The light's map is read by the lit passes again (and the scratch map is free for the next light).
            let to_read = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(reads)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(dst)
                .subresource_range(range)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_read));
        }
    }
}

impl Drop for SkyGpu {
    fn drop(&mut self) {
        let gfx = self.gfx.clone();
        let device = gfx.device();
        unsafe {
            let _ = device.device_wait_idle();
            device.destroy_pipeline(self.draw, None);
            device.destroy_pipeline_layout(self.draw_layout, None);
            device.destroy_pipeline(self.write, None);
            device.destroy_pipeline(self.down, None);
            device.destroy_pipeline(self.shadow_pipeline, None);
            device.destroy_pipeline(self.view_pipeline, None);
            device.destroy_pipeline_layout(self.view_layout, None);
            device.destroy_descriptor_set_layout(self.view_set_layout, None);
            device.destroy_sampler(self.view_sampler, None);
            device.destroy_pipeline_layout(self.shadow_layout, None);
            device.destroy_descriptor_set_layout(self.shadow_set_layout, None);
            device.destroy_pipeline_layout(self.write_layout, None);
            device.destroy_pipeline_layout(self.down_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_descriptor_set_layout(self.write_set_layout, None);
            device.destroy_descriptor_set_layout(self.down_set_layout, None);
            device.destroy_descriptor_set_layout(self.draw_set_layout, None);
        }
        for buffer in &mut self.frame_buffers {
            buffer.destroy(&gfx);
        }
        destroy_image(&gfx, &mut self.view_table);
    }
}

/// A compute pipeline running `spv` with `layout`.
fn compute_pipeline(device: &ash::Device, spv: &[u8], layout: vk::PipelineLayout) -> Result<vk::Pipeline> {
    let info = vk::ShaderModuleCreateInfo { code_size: spv.len(), p_code: spv.as_ptr().cast(), ..Default::default() };
    let module = unsafe { device.create_shader_module(&info, None)? };
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    let infos = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
    let pipeline = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &infos, None).map_err(|(_, e)| format!("sky pipeline: {e:?}"))?[0] };
    unsafe { device.destroy_shader_module(module, None) };
    Ok(pipeline)
}
