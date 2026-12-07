//! Drawing the effects of [`crate::scene::fx`]: sprites and ribbons blended over the lit scene (see `fx.frag`).
//!
//! The batch is copied into a vertex buffer of the frame's own (one per frame in flight, grown when a frame needs more),
//! and drawn in two goes: the world's effects with the scene's depth test, then the overlay (flares) over everything.

use ash::vk;
use glam::Mat4;
use gpu_allocator::MemoryLocation;

use crate::Graphics;
use crate::renderer::{DEPTH_FORMAT, FRAMES_IN_FLIGHT};
use crate::scene::fx::{FxBatch, FxLight, FxVertex};

use super::{GpuBuffer, Result, create_shader, free_buffer};

const FX_VERT_SPV: &[u8] = include_bytes!("../../shaders/fx.vert.spv");
const FX_FRAG_SPV: &[u8] = include_bytes!("../../shaders/fx.frag.spv");

/// The push constants of `fx.vert` / `fx.frag`: the view-projection, the camera and time, and the light.
#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    view_proj: [f32; 16],
    camera: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    zenith: [f32; 4],
    horizon: [f32; 4],
}

pub(crate) struct FxGpu {
    layout: vk::PipelineLayout,
    /// With the scene's depth test (nothing written).
    world: vk::Pipeline,
    /// Over everything.
    overlay: vk::Pipeline,
    /// Per frame in flight: its vertex buffer and what it holds (in vertices).
    buffers: Vec<Option<(GpuBuffer, usize)>>,
}

impl FxGpu {
    pub(crate) fn new(gfx: &Graphics, color_format: vk::Format) -> Result<Self> {
        let device = gfx.device();
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(std::mem::size_of::<Push>() as u32)];
        let layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None)? };
        let vert = create_shader(device, FX_VERT_SPV)?;
        let frag = create_shader(device, FX_FRAG_SPV)?;
        let world = pipeline(device, layout, vert, frag, color_format, vk::CompareOp::LESS_OR_EQUAL);
        let overlay = pipeline(device, layout, vert, frag, color_format, vk::CompareOp::ALWAYS);
        unsafe {
            device.destroy_shader_module(vert, None);
            device.destroy_shader_module(frag, None);
        }
        Ok(Self { layout, world: world?, overlay: overlay?, buffers: (0..FRAMES_IN_FLIGHT).map(|_| None).collect() })
    }

    pub(crate) fn destroy(&mut self, gfx: &Graphics) {
        let device = gfx.device();
        unsafe {
            device.destroy_pipeline(self.world, None);
            device.destroy_pipeline(self.overlay, None);
            device.destroy_pipeline_layout(self.layout, None);
        }
        for slot in &mut self.buffers {
            if let Some((buffer, _)) = slot.take() {
                free_buffer(gfx, buffer);
            }
        }
    }

    /// Records the batch into `cmd` (inside the lit scene's rendering, with its depth).
    pub(crate) fn draw(
        &mut self,
        gfx: &Graphics,
        cmd: vk::CommandBuffer,
        frame: usize,
        view_proj: Mat4,
        camera: glam::Vec3,
        time: f32,
        light: &FxLight,
        batch: &FxBatch,
    ) -> Result<()> {
        let total = batch.vertices.len() + batch.overlay.len();
        if total == 0 {
            return Ok(());
        }
        let slot = frame % self.buffers.len();
        let fits = matches!(&self.buffers[slot], Some((_, capacity)) if *capacity >= total);
        if !fits {
            // The old buffer may still be read by the frame in flight that used this slot's previous contents: wait for it.
            if let Some((old, _)) = self.buffers[slot].take() {
                unsafe { gfx.device().device_wait_idle()? };
                free_buffer(gfx, old);
            }
            let capacity = (total * 2).max(4096);
            let bytes = capacity * std::mem::size_of::<FxVertex>();
            let device = gfx.device();
            let buffer = unsafe {
                device.create_buffer(
                    &vk::BufferCreateInfo::default().size(bytes as u64).usage(vk::BufferUsageFlags::VERTEX_BUFFER).sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )?
            };
            let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
            let allocation = gfx.allocate("fx vertices", reqs, MemoryLocation::CpuToGpu, true)?;
            unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())? };
            self.buffers[slot] = Some((GpuBuffer { buffer, allocation: Some(allocation) }, capacity));
        }
        let (buffer, _) = self.buffers[slot].as_mut().ok_or("fx buffer")?;
        let target = buffer.allocation.as_mut().and_then(|a| a.mapped_slice_mut()).ok_or("fx buffer is not host-visible")?;
        let world_bytes = batch.vertices.len() * std::mem::size_of::<FxVertex>();
        let overlay_bytes = batch.overlay.len() * std::mem::size_of::<FxVertex>();
        // SAFETY: FxVertex is repr(C) plain floats.
        unsafe {
            std::ptr::copy_nonoverlapping(batch.vertices.as_ptr().cast::<u8>(), target.as_mut_ptr(), world_bytes);
            std::ptr::copy_nonoverlapping(batch.overlay.as_ptr().cast::<u8>(), target.as_mut_ptr().add(world_bytes), overlay_bytes);
        }
        let v4 = |v: glam::Vec3, w: f32| [v.x, v.y, v.z, w];
        let push = Push {
            view_proj: view_proj.to_cols_array(),
            camera: v4(camera, time),
            sun_dir: v4(light.sun_dir, 0.0),
            sun_color: v4(light.sun_color, 0.0),
            zenith: v4(light.zenith, 0.0),
            horizon: v4(light.horizon, 0.0),
        };
        let device = gfx.device();
        let handle = buffer.buffer;
        // SAFETY: `Push` is plain floats.
        let bytes = unsafe { std::slice::from_raw_parts((&push as *const Push).cast::<u8>(), std::mem::size_of::<Push>()) };
        unsafe {
            device.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytes);
            device.cmd_bind_vertex_buffers(cmd, 0, &[handle], &[0]);
            if !batch.vertices.is_empty() {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.world);
                device.cmd_draw(cmd, batch.vertices.len() as u32, 1, 0, 0);
            }
            if !batch.overlay.is_empty() {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.overlay);
                device.cmd_draw(cmd, batch.overlay.len() as u32, 1, batch.vertices.len() as u32, 0);
            }
        }
        Ok(())
    }
}

/// The effect pipeline: `FxVertex` input, blended as (source + what is behind times the source's alpha), depth tested with
/// `compare` and never written.
fn pipeline(device: &ash::Device, layout: vk::PipelineLayout, vert: vk::ShaderModule, frag: vk::ShaderModule, color: vk::Format, compare: vk::CompareOp) -> Result<vk::Pipeline> {
    let entry: &std::ffi::CStr = c"main";
    let stages = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vert).name(entry),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(frag).name(entry),
    ];
    let bindings = [vk::VertexInputBindingDescription::default().binding(0).stride(std::mem::size_of::<FxVertex>() as u32).input_rate(vk::VertexInputRate::VERTEX)];
    let attribute = |location: u32, format: vk::Format, offset: u32| vk::VertexInputAttributeDescription::default().location(location).binding(0).format(format).offset(offset);
    let attributes = [
        attribute(0, vk::Format::R32G32B32_SFLOAT, 0),
        attribute(1, vk::Format::R32G32_SFLOAT, 12),
        attribute(2, vk::Format::R32G32B32A32_SFLOAT, 20),
        attribute(3, vk::Format::R32G32B32_SFLOAT, 36),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&bindings).vertex_attribute_descriptions(&attributes);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).front_face(vk::FrontFace::COUNTER_CLOCKWISE).line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_write_enable(false).depth_compare_op(compare);
    let attachment = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::ONE)
        .dst_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ZERO)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE)
        .alpha_blend_op(vk::BlendOp::ADD)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachment);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let formats = [color];
    let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats).depth_attachment_format(DEPTH_FORMAT);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);
    match unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) } {
        Ok(pipelines) => Ok(pipelines[0]),
        Err((_, e)) => Err(e.into()),
    }
}
