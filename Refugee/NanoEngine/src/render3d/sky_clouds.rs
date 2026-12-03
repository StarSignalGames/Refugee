//! The GPU side of the sky's clouds (see `sky.rs` for the settings and `shaders/cloud_march.glsl` for the technique).
//!
//! [`CloudResources`] holds what every cloud pass reads, all of it made by compute shaders:
//!  - the multiple-scattering table of the atmosphere (`sky_ms_lut.comp`, baked once: the aerial perspective of the clouds
//!    reads it);
//!  - two noise volumes, baked once: the base shape (128^3, Perlin-Worley and Worley) and the detail (32^3, Worley);
//!  - the weather maps (512^2 per cloud layer: coverage and cloud type over 128 km), remade every time the sky is updated,
//!    since the wind moves them and the days evolve them (`cloud_weather.comp`).
//! The sky's lighting cube marches the clouds from the observer (`sky_cube.comp`), and [`Clouds`](crate::Clouds), a post effect,
//! marches them from the camera, to the depth of the scene (`cloud_screen.comp`), so the camera can fly in and through them.

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;

use super::Result;
use super::sky::{MAX_MOONS, MAX_SUNS, SkyParams};
use crate::Graphics;

const MS_SPV: &[u8] = include_bytes!("../../shaders/sky_ms_lut.comp.spv");
const SHAPE_SPV: &[u8] = include_bytes!("../../shaders/cloud_shape.comp.spv");
const DETAIL_SPV: &[u8] = include_bytes!("../../shaders/cloud_detail.comp.spv");
const WEATHER_SPV: &[u8] = include_bytes!("../../shaders/cloud_weather.comp.spv");

/// The most cloud layers (altitude bands) the clouds have.
pub const MAX_CLOUD_LAYERS: usize = 3;
/// The multiple-scattering table's size (see `MS_LUT_SIZE` in atmosphere.glsl).
const MS_SIZE: u32 = 32;
const SHAPE_SIZE: u32 = 128;
const DETAIL_SIZE: u32 = 32;
const WEATHER_SIZE: u32 = 512;

/// The push constants of the weather pass (see `cloud_weather.comp`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WeatherParams {
    /// Wind offset x, wind offset z, evolution.
    pub(crate) a: [f32; 4],
    /// Each layer's coverage (of the day).
    pub(crate) coverage: [f32; 4],
    /// Each layer's cloud type.
    pub(crate) kind: [f32; 4],
    /// The seed's noise offset, and the number of layers.
    pub(crate) seed: [f32; 4],
}

/// What the cloud marches read each frame (a uniform block: `CloudFrame` in cloud_march.glsl).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CloudFrame {
    pub(crate) sky: SkyParams,
    /// Per layer: base height, top height, extinction at full density (0: no such layer), 1 / the scale.
    pub(crate) layers: [[f32; 4]; MAX_CLOUD_LAYERS],
    /// The number of layers, the frame, the sun's cloud light, the motion scale.
    pub(crate) info: [f32; 4],
    /// What each sun lights the clouds with (its colour times its brightness; the march adds the air's share), and each moon.
    pub(crate) sun_cloud: [[f32; 4]; MAX_SUNS],
    pub(crate) moon_cloud: [[f32; 4]; MAX_MOONS],
    /// The sky's ambient radiance.
    pub(crate) ambient: [f32; 4],
    /// The wind's offset.
    pub(crate) wind: [f32; 4],
}

/// The bytes of a plain-data value, for push constants and uniform blocks.
pub(crate) fn as_bytes<T: Copy>(value: &T) -> &[u8] {
    // SAFETY: the values are repr(C) plain data.
    unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}

/// An image with its view and memory.
pub(crate) struct Image {
    pub(crate) image: vk::Image,
    pub(crate) view: vk::ImageView,
    allocation: Option<Allocation>,
}

pub(crate) fn create_image(gfx: &Graphics, name: &str, ty: vk::ImageType, format: vk::Format, size: [u32; 3], layers: u32) -> Result<Image> {
    let device = gfx.device();
    let image = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(ty)
                .format(format)
                .extent(vk::Extent3D { width: size[0], height: size[1], depth: size[2] })
                .mip_levels(1)
                .array_layers(layers)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )?
    };
    let reqs = unsafe { device.get_image_memory_requirements(image) };
    let allocation = gfx.allocate(name, reqs, MemoryLocation::GpuOnly, false)?;
    unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset())? };
    let view_type = if ty == vk::ImageType::TYPE_3D {
        vk::ImageViewType::TYPE_3D
    } else if layers > 1 {
        vk::ImageViewType::TYPE_2D_ARRAY
    } else {
        vk::ImageViewType::TYPE_2D
    };
    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default().image(image).view_type(view_type).format(format).subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: layers,
            }),
            None,
        )?
    };
    Ok(Image { image, view, allocation: Some(allocation) })
}

pub(crate) fn destroy_image(gfx: &Graphics, image: &mut Image) {
    unsafe {
        gfx.device().destroy_image_view(image.view, None);
        gfx.device().destroy_image(image.image, None);
    }
    if let Some(allocation) = image.allocation.take() {
        gfx.free(allocation);
    }
}

/// A uniform buffer the CPU writes every frame (mapped).
pub(crate) struct HostBuffer {
    pub(crate) buffer: vk::Buffer,
    allocation: Option<Allocation>,
}

impl HostBuffer {
    pub(crate) fn new(gfx: &Graphics, name: &str, bytes: u64) -> Result<Self> {
        let device = gfx.device();
        let buffer = unsafe { device.create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::UNIFORM_BUFFER).sharing_mode(vk::SharingMode::EXCLUSIVE), None)? };
        let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let mut allocation = gfx.allocate(name, reqs, MemoryLocation::CpuToGpu, true)?;
        unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())? };
        if allocation.mapped_slice_mut().is_none() {
            return Err("cloud buffer is not mapped".into());
        }
        Ok(Self { buffer, allocation: Some(allocation) })
    }

    /// Writes `value` at the start of the buffer.
    pub(crate) fn write<T: Copy>(&mut self, value: &T) {
        if let Some(mapped) = self.allocation.as_mut().and_then(|a| a.mapped_slice_mut()) {
            mapped[..std::mem::size_of::<T>()].copy_from_slice(as_bytes(value));
        }
    }

    pub(crate) fn destroy(&mut self, gfx: &Graphics) {
        unsafe { gfx.device().destroy_buffer(self.buffer, None) };
        if let Some(allocation) = self.allocation.take() {
            gfx.free(allocation);
        }
    }
}

fn storage_binding(binding: u32) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)
}

fn store_write<'a>(set: vk::DescriptorSet, info: &'a [vk::DescriptorImageInfo]) -> vk::WriteDescriptorSet<'a> {
    vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(info)
}

fn compute_pipeline(device: &ash::Device, spv: &[u8], layout: vk::PipelineLayout) -> Result<vk::Pipeline> {
    let info = vk::ShaderModuleCreateInfo { code_size: spv.len(), p_code: spv.as_ptr().cast(), ..Default::default() };
    let module = unsafe { device.create_shader_module(&info, None)? };
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    let infos = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
    let pipeline = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &infos, None).map_err(|(_, e)| format!("cloud pipeline: {e:?}"))?[0] };
    unsafe { device.destroy_shader_module(module, None) };
    Ok(pipeline)
}

fn range(layers: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: layers }
}

/// The size of the clouds' shadow map (texels a side).
pub(crate) const CLOUD_SHADOW_SIZE: u32 = 256;
/// The clouds' shadow map covers this many times the far shadow cascade's window, about its centre: the clouds' shadows fall
/// hundreds of metres from the clouds (the sun is high), well beyond a cascade. The lit shaders and the volumetric light map a
/// point's cascade coordinates into it (see `deferred.frag`, `mesh_pbr.frag`, `volume_march.comp`: CLOUD_SPAN).
pub(crate) const CLOUD_SHADOW_SPAN: f32 = 12.0;

/// The push constants of the cloud shadow pass (see `cloud_shadow.comp`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CloudShadowPush {
    /// The light's basis (the shadow maps': right, up, towards the light); the window's size in `right.w`.
    pub(crate) right: [f32; 4],
    pub(crate) up: [f32; 4],
    pub(crate) to_light: [f32; 4],
    /// The window's origin in the light's plane, and the observer's place on the ground.
    pub(crate) window: [f32; 4],
}

/// The clouds' shadows on the world: the share of the sun's light the clouds let through, in the plane of the sun's far shadow
/// cascade (see `cloud_shadow.comp`). Made by the renderer from the start, white (no shadow) until the sky's clouds fill it in, so
/// the lit passes and the volumetric light always have it to read. Always in the shader-read layout between frames.
pub struct CloudShadowMap {
    gfx: Graphics,
    image: Image,
    sampler: vk::Sampler,
}

impl CloudShadowMap {
    pub(crate) fn new(gfx: &Graphics) -> Result<Self> {
        let device = gfx.device().clone();
        let image = create_image(gfx, "cloud shadow map", vk::ImageType::TYPE_2D, vk::Format::R8G8B8A8_UNORM, [CLOUD_SHADOW_SIZE, CLOUD_SHADOW_SIZE, 1], 1)?;
        let sampler = unsafe {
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
        // White: no shadow.
        gfx.immediate_submit(|device, cmd| unsafe {
            let barrier = |old, new, src_stage, src_access, dst_stage, dst_access| {
                [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(dst_stage)
                    .dst_access_mask(dst_access)
                    .old_layout(old)
                    .new_layout(new)
                    .image(image.image)
                    .subresource_range(range(1))]
            };
            let to_clear = barrier(vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE, vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_clear));
            device.cmd_clear_color_image(cmd, image.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [1.0; 4] }, &[range(1)]);
            let to_read = barrier(
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_read));
        })?;
        Ok(Self { gfx: gfx.clone(), image, sampler })
    }

    /// The map (shader-read layout) and its sampler.
    pub(crate) fn view_and_sampler(&self) -> (vk::ImageView, vk::Sampler) {
        (self.image.view, self.sampler)
    }

    pub(crate) fn image(&self) -> vk::Image {
        self.image.image
    }

    pub(crate) fn storage_view(&self) -> vk::ImageView {
        self.image.view
    }
}

impl Drop for CloudShadowMap {
    fn drop(&mut self) {
        unsafe {
            let _ = self.gfx.device().device_wait_idle();
            self.gfx.device().destroy_sampler(self.sampler, None);
        }
        let gfx = self.gfx.clone();
        destroy_image(&gfx, &mut self.image);
    }
}

/// What every cloud pass reads (see the module documentation).
pub(crate) struct CloudResources {
    gfx: Graphics,
    ms: Image,
    shape: Image,
    detail: Image,
    weather: Image,
    /// Linear, repeating (the noise volumes), and linear, clamped (the weather, the table).
    repeat: vk::Sampler,
    clamp: vk::Sampler,
    pool: vk::DescriptorPool,
    weather_set_layout: vk::DescriptorSetLayout,
    weather_layout: vk::PipelineLayout,
    weather_pipeline: vk::Pipeline,
    weather_set: vk::DescriptorSet,
    /// The multiple-scattering table's bake, kept: the table is baked again when the air's colour changes (see
    /// `SkySettings::alien`), and the colour it was last baked for.
    ms_set_layout: vk::DescriptorSetLayout,
    ms_layout: vk::PipelineLayout,
    ms_pipeline: vk::Pipeline,
    ms_set: vk::DescriptorSet,
    ms_baked: std::cell::Cell<[f32; 8]>,
}

/// What the multiple-scattering table's bake takes (see `sky_ms_lut.comp`): the air's colour.
#[repr(C)]
#[derive(Clone, Copy)]
struct MsPush {
    rayleigh: [f32; 4],
    mie: [f32; 4],
}

impl CloudResources {
    pub(crate) fn new(gfx: &Graphics) -> Result<Self> {
        let device = gfx.device().clone();
        let ms = create_image(gfx, "sky multiple scattering table", vk::ImageType::TYPE_2D, vk::Format::R16G16B16A16_SFLOAT, [MS_SIZE, MS_SIZE, 1], 1)?;
        let shape = create_image(gfx, "cloud shape noise", vk::ImageType::TYPE_3D, vk::Format::R8G8B8A8_UNORM, [SHAPE_SIZE; 3], 1)?;
        let detail = create_image(gfx, "cloud detail noise", vk::ImageType::TYPE_3D, vk::Format::R8G8B8A8_UNORM, [DETAIL_SIZE; 3], 1)?;
        let weather = create_image(gfx, "cloud weather maps", vk::ImageType::TYPE_2D, vk::Format::R16G16B16A16_SFLOAT, [WEATHER_SIZE, WEATHER_SIZE, 1], MAX_CLOUD_LAYERS as u32)?;

        let sampler = |mode: vk::SamplerAddressMode| -> Result<vk::Sampler> {
            Ok(unsafe {
                device.create_sampler(&vk::SamplerCreateInfo::default().mag_filter(vk::Filter::LINEAR).min_filter(vk::Filter::LINEAR).address_mode_u(mode).address_mode_v(mode).address_mode_w(mode), None)?
            })
        };
        let repeat = sampler(vk::SamplerAddressMode::REPEAT)?;
        let clamp = sampler(vk::SamplerAddressMode::CLAMP_TO_EDGE)?;

        let layout_of = || -> Result<vk::DescriptorSetLayout> {
            Ok(unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&[storage_binding(0)]), None)? })
        };
        let bake_set_layout = layout_of()?;
        let weather_set_layout = layout_of()?;
        let bake_layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[bake_set_layout]), None)? };
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<WeatherParams>() as u32)];
        let weather_layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[weather_set_layout]).push_constant_ranges(&ranges), None)? };
        let ms_range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<MsPush>() as u32)];
        let ms_layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[bake_set_layout]).push_constant_ranges(&ms_range), None)? };
        let ms_pipeline = compute_pipeline(&device, MS_SPV, ms_layout)?;
        let shape_pipeline = compute_pipeline(&device, SHAPE_SPV, bake_layout)?;
        let detail_pipeline = compute_pipeline(&device, DETAIL_SPV, bake_layout)?;
        let weather_pipeline = compute_pipeline(&device, WEATHER_SPV, weather_layout)?;

        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(4).pool_sizes(&[vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(4)]),
                None,
            )?
        };
        let alloc = |layout: vk::DescriptorSetLayout| -> Result<vk::DescriptorSet> {
            let layouts = [layout];
            Ok(unsafe { device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts))? }[0])
        };
        let (ms_set, shape_set, detail_set) = (alloc(bake_set_layout)?, alloc(bake_set_layout)?, alloc(bake_set_layout)?);
        let weather_set = alloc(weather_set_layout)?;
        let general = |view: vk::ImageView| [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)];
        let (ms_info, shape_info, detail_info, weather_info) = (general(ms.view), general(shape.view), general(detail.view), general(weather.view));
        unsafe { device.update_descriptor_sets(&[store_write(ms_set, &ms_info), store_write(shape_set, &shape_info), store_write(detail_set, &detail_info), store_write(weather_set, &weather_info)], &[]) };

        // Bake the table and the noise volumes, once; the weather maps get the general layout.
        let transition = |image: vk::Image, layers: u32, new_layout: vk::ImageLayout| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::NONE)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(new_layout)
                .image(image)
                .subresource_range(range(layers))
        };
        gfx.immediate_submit(|device, cmd| unsafe {
            let to_general = [
                transition(ms.image, 1, vk::ImageLayout::GENERAL),
                transition(shape.image, 1, vk::ImageLayout::GENERAL),
                transition(detail.image, 1, vk::ImageLayout::GENERAL),
                transition(weather.image, MAX_CLOUD_LAYERS as u32, vk::ImageLayout::GENERAL),
            ];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_general));
            // The table, for Earth's air (it is baked again for another colour of air).
            let earth = MsPush { rayleigh: [1.0, 1.0, 1.0, 0.0], mie: [1.0, 1.0, 1.0, 0.0] };
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, ms_pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, ms_layout, 0, &[ms_set], &[]);
            device.cmd_push_constants(cmd, ms_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(&earth));
            device.cmd_dispatch(cmd, MS_SIZE / 8, MS_SIZE / 8, 1);
            for (pipeline, set, groups) in [(shape_pipeline, shape_set, [SHAPE_SIZE / 4; 3]), (detail_pipeline, detail_set, [DETAIL_SIZE / 4; 3])] {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, bake_layout, 0, &[set], &[]);
                device.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
            }
            // The table and the volumes are read-only from here on.
            let to_read = |image: vk::Image| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(image)
                    .subresource_range(range(1))
            };
            let barriers = [to_read(ms.image), to_read(shape.image), to_read(detail.image)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
        })?;
        unsafe {
            for pipeline in [shape_pipeline, detail_pipeline] {
                device.destroy_pipeline(pipeline, None);
            }
            device.destroy_pipeline_layout(bake_layout, None);
        }
        Ok(Self { gfx: gfx.clone(), ms, shape, detail, weather, repeat, clamp, pool, weather_set_layout, weather_layout, weather_pipeline, weather_set, ms_set_layout: bake_set_layout, ms_layout, ms_pipeline, ms_set, ms_baked: std::cell::Cell::new([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]) })
    }

    /// The multiple-scattering table (shader-read layout) and its sampler.
    pub(crate) fn ms(&self) -> (vk::ImageView, vk::Sampler) {
        (self.ms.view, self.clamp)
    }

    /// The base shape and the detail volumes (shader-read layout), sampled repeating.
    pub(crate) fn shape(&self) -> (vk::ImageView, vk::Sampler) {
        (self.shape.view, self.repeat)
    }

    pub(crate) fn detail(&self) -> (vk::ImageView, vk::Sampler) {
        (self.detail.view, self.repeat)
    }

    /// The weather maps (general layout), sampled clamped.
    pub(crate) fn weather(&self) -> (vk::ImageView, vk::Sampler) {
        (self.weather.view, self.clamp)
    }

    /// Bakes the multiple-scattering table again if the air's colour changed since it was last baked (see `SkySettings::alien`):
    /// `rayleigh` and `mie` are the sky block's. Records into `cmd` (outside any render pass); the table is readable when done.
    pub(crate) fn update_air(&self, cmd: vk::CommandBuffer, rayleigh: [f32; 4], mie: [f32; 4]) {
        let wanted = [rayleigh[0], rayleigh[1], rayleigh[2], 0.0, mie[0], mie[1], mie[2], 0.0];
        if wanted == self.ms_baked.get() {
            return;
        }
        self.ms_baked.set(wanted);
        let device = self.gfx.device();
        let push = MsPush { rayleigh: [wanted[0], wanted[1], wanted[2], 0.0], mie: [wanted[4], wanted[5], wanted[6], 0.0] };
        let reads = vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER;
        unsafe {
            // The frames before may still read the table: wait for them (its contents are all rewritten).
            let to_general = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(self.ms.image)
                .subresource_range(range(1))];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_general));
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.ms_pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.ms_layout, 0, &[self.ms_set], &[]);
            device.cmd_push_constants(cmd, self.ms_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(&push));
            device.cmd_dispatch(cmd, MS_SIZE / 8, MS_SIZE / 8, 1);
            let to_read = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(reads)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(self.ms.image)
                .subresource_range(range(1))];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_read));
        }
    }

    /// Records the remaking of the weather maps into `cmd` (outside any render pass). When it is done they are readable by
    /// the shaders.
    pub(crate) fn update_weather(&self, cmd: vk::CommandBuffer, params: WeatherParams) {
        let device = self.gfx.device();
        let compute = vk::PipelineStageFlags2::COMPUTE_SHADER;
        unsafe {
            // The frames before may still read the maps: wait for them.
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(compute)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.weather_pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.weather_layout, 0, &[self.weather_set], &[]);
            device.cmd_push_constants(cmd, self.weather_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(&params));
            device.cmd_dispatch(cmd, WEATHER_SIZE / 8, WEATHER_SIZE / 8, MAX_CLOUD_LAYERS as u32);
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(compute)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER | compute)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        }
    }
}

impl Drop for CloudResources {
    fn drop(&mut self) {
        let device = self.gfx.device().clone();
        unsafe {
            let _ = device.device_wait_idle();
            device.destroy_pipeline(self.weather_pipeline, None);
            device.destroy_pipeline_layout(self.weather_layout, None);
            device.destroy_pipeline(self.ms_pipeline, None);
            device.destroy_pipeline_layout(self.ms_layout, None);
            device.destroy_descriptor_set_layout(self.ms_set_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_descriptor_set_layout(self.weather_set_layout, None);
            device.destroy_sampler(self.repeat, None);
            device.destroy_sampler(self.clamp, None);
        }
        let gfx = self.gfx.clone();
        for image in [&mut self.ms, &mut self.shape, &mut self.detail, &mut self.weather] {
            destroy_image(&gfx, image);
        }
    }
}
