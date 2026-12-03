//! GPU skinning: a compute pass that poses every skinned mesh before the frame draws.
//!
//! Each skinned mesh's bind-pose vertices (with their bones and weights) are uploaded once. Each
//! instance gets, per frame in flight, a palette buffer (its bone matrices, written by the CPU
//! every frame) and an output buffer the compute shader writes the posed vertices into. The
//! output has the ordinary mesh vertex layout, so the normal pipelines (lit passes, both kinds of
//! shadow map) draw it like a static mesh, with the mesh's own index buffer and materials.

use std::collections::HashMap;
use std::rc::Rc;

use ash::vk;
use glam::Mat4;
use gpu_allocator::MemoryLocation;

use crate::Graphics;
use crate::renderer::FRAMES_IN_FLIGHT;
use crate::scene::{SkinInstance, SkinnedMesh};

use super::{GpuBuffer, Result, create_shader, free_buffer};

const SKIN_COMP_SPV: &[u8] = include_bytes!("../../shaders/skin.comp.spv");
/// Largest number of skinned mesh instances drawn at once.
pub(crate) const MAX_SKINNED: u32 = 128;
const GROUP_SIZE: u32 = 64;

/// One source vertex, as `skin.comp` reads it.
#[repr(C)]
#[derive(Clone, Copy)]
struct SkinVertex {
    position_u: [f32; 4],
    normal_v: [f32; 4],
    joints: [u32; 4],
    weights: [f32; 4],
}

/// One instance's buffers and descriptor sets, one of each per frame in flight.
struct InstanceGpu {
    _skinned: Rc<SkinnedMesh>,
    outputs: Vec<GpuBuffer>,
    /// Each output's device address (for the ray tracer's bottom level structures).
    addresses: Vec<u64>,
    palettes: Vec<GpuBuffer>,
    sets: Vec<vk::DescriptorSet>,
    vertex_count: u32,
    bone_count: usize,
}

pub(crate) struct Skinner {
    gfx: Graphics,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    /// Bind-pose source vertices per skinned mesh, keyed by its address (the entry keeps it alive).
    sources: HashMap<usize, (Rc<SkinnedMesh>, GpuBuffer)>,
    instances: HashMap<u64, InstanceGpu>,
}

fn create_buffer(gfx: &Graphics, name: &str, size: u64, usage: vk::BufferUsageFlags, location: MemoryLocation) -> Result<GpuBuffer> {
    let device = gfx.device();
    let buffer = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default().size(size.max(16)).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?
    };
    let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let allocation = gfx.allocate(name, reqs, location, true)?;
    unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())? };
    Ok(GpuBuffer { buffer, allocation: Some(allocation) })
}

impl Skinner {
    pub(crate) fn new(gfx: &Graphics) -> Result<Self> {
        let device = gfx.device();
        let binding = |index: u32| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(index)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let bindings = [binding(0), binding(1), binding(2)];
        let set_layout = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)? };
        let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(4)];
        let layouts = [set_layout];
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&push), None)?
        };
        let module = create_shader(&device, SKIN_COMP_SPV)?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let created = unsafe {
            device.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(pipeline_layout)],
                None,
            )
        };
        unsafe { device.destroy_shader_module(module, None) };
        let pipeline = created.map_err(|(_, e)| e)?[0];
        let sets = MAX_SKINNED * FRAMES_IN_FLIGHT as u32;
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(sets * 3)];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET).max_sets(sets).pool_sizes(&sizes),
                None,
            )?
        };
        Ok(Self { gfx: gfx.clone(), set_layout, pipeline_layout, pipeline, pool, sources: HashMap::new(), instances: HashMap::new() })
    }

    /// The bind-pose source buffer for a skinned mesh, uploading it on first use.
    fn source(&mut self, skinned: &Rc<SkinnedMesh>) -> Result<vk::Buffer> {
        let key = Rc::as_ptr(skinned) as usize;
        if !self.sources.contains_key(&key) {
            let vertices: Vec<SkinVertex> = skinned
                .mesh
                .vertices
                .iter()
                .zip(skinned.joints.iter().zip(&skinned.weights))
                .map(|(v, (j, w))| SkinVertex {
                    position_u: [v.position[0], v.position[1], v.position[2], v.uv[0]],
                    normal_v: [v.normal[0], v.normal[1], v.normal[2], v.uv[1]],
                    joints: [j[0] as u32, j[1] as u32, j[2] as u32, j[3] as u32],
                    weights: *w,
                })
                .collect();
            if vertices.len() != skinned.mesh.vertices.len() {
                return Err(format!("skinned mesh '{}' has bone data for {} of its {} vertices", skinned.name, vertices.len(), skinned.mesh.vertices.len()).into());
            }
            // SAFETY: SkinVertex is repr(C) plain data.
            let bytes = unsafe { std::slice::from_raw_parts(vertices.as_ptr() as *const u8, std::mem::size_of_val(vertices.as_slice())) };
            let buffer = super::upload(&self.gfx, "skin source", bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?;
            self.sources.insert(key, (skinned.clone(), buffer));
        }
        Ok(self.sources[&key].1.buffer)
    }

    /// Creates an instance's per-frame buffers and descriptor sets.
    fn instance(&mut self, instance: &SkinInstance) -> Result<()> {
        if self.instances.contains_key(&instance.id) {
            return Ok(());
        }
        if self.instances.len() >= MAX_SKINNED as usize {
            return Err(format!("more than {MAX_SKINNED} skinned meshes").into());
        }
        let source = self.source(&instance.skinned)?;
        let vertex_count = instance.skinned.mesh.vertices.len() as u32;
        let bone_count = instance.skinned.skeleton.bones.len();
        let output_size = vertex_count as u64 * std::mem::size_of::<crate::scene::Vertex>() as u64;
        let palette_size = (bone_count * std::mem::size_of::<Mat4>()) as u64;
        let device = self.gfx.device();
        let mut outputs = Vec::new();
        let mut addresses = Vec::new();
        let mut palettes = Vec::new();
        let mut sets = Vec::new();
        for _ in 0..FRAMES_IN_FLIGHT {
            let output = create_buffer(
                &self.gfx,
                "skinned vertices",
                output_size,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::VERTEX_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
                MemoryLocation::GpuOnly,
            )?;
            addresses.push(unsafe { device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(output.buffer)) });
            let palette = create_buffer(&self.gfx, "skin palette", palette_size, vk::BufferUsageFlags::STORAGE_BUFFER, MemoryLocation::CpuToGpu)?;
            let layouts = [self.set_layout];
            let set = unsafe { device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&layouts))? }[0];
            let infos = [
                [vk::DescriptorBufferInfo::default().buffer(source).offset(0).range(vk::WHOLE_SIZE)],
                [vk::DescriptorBufferInfo::default().buffer(palette.buffer).offset(0).range(vk::WHOLE_SIZE)],
                [vk::DescriptorBufferInfo::default().buffer(output.buffer).offset(0).range(vk::WHOLE_SIZE)],
            ];
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(binding, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            unsafe { device.update_descriptor_sets(&writes, &[]) };
            outputs.push(output);
            palettes.push(palette);
            sets.push(set);
        }
        self.instances.insert(
            instance.id,
            InstanceGpu { _skinned: instance.skinned.clone(), outputs, addresses, palettes, sets, vertex_count, bone_count },
        );
        Ok(())
    }

    /// Records the compute pass that poses `instances` for frame `frame`, then makes the results
    /// readable as vertex input. Call outside any render pass.
    pub(crate) fn record(&mut self, cmd: vk::CommandBuffer, frame: usize, instances: &[Rc<SkinInstance>]) -> Result<()> {
        if instances.is_empty() {
            return Ok(());
        }
        for instance in instances {
            self.instance(instance)?;
        }
        let gfx = self.gfx.clone();
        let device = gfx.device();
        unsafe { device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline) };
        for instance in instances {
            let gpu = self.instances.get_mut(&instance.id).expect("created above");
            // This frame's palette: the GPU finished with it when this frame slot came round again.
            let palette = instance.palette.borrow();
            let count = palette.len().min(gpu.bone_count);
            // SAFETY: Mat4 is plain f32 data.
            let bytes = unsafe { std::slice::from_raw_parts(palette.as_ptr() as *const u8, count * std::mem::size_of::<Mat4>()) };
            let mapped = gpu.palettes[frame].allocation.as_mut().and_then(|a| a.mapped_slice_mut()).ok_or("skin palette is not host-visible")?;
            mapped[..bytes.len()].copy_from_slice(bytes);
            unsafe {
                device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline_layout, 0, &[gpu.sets[frame]], &[]);
                device.cmd_push_constants(cmd, self.pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, &gpu.vertex_count.to_le_bytes());
                device.cmd_dispatch(cmd, gpu.vertex_count.div_ceil(GROUP_SIZE), 1, 1);
            }
        }
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT)
            .dst_access_mask(vk::AccessFlags2::VERTEX_ATTRIBUTE_READ)];
        unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier)) };
        Ok(())
    }

    /// The posed vertices of `instance` for frame `frame`, if it has been skinned.
    pub(crate) fn vertices(&self, instance: &SkinInstance, frame: usize) -> Option<vk::Buffer> {
        self.instances.get(&instance.id).map(|gpu| gpu.outputs[frame].buffer)
    }

    /// The device address of the posed vertices of `instance` for frame `frame`, if it has been skinned.
    pub(crate) fn posed_address(&self, instance: &SkinInstance, frame: usize) -> Option<u64> {
        self.instances.get(&instance.id).map(|gpu| gpu.addresses[frame])
    }
}

impl Drop for Skinner {
    fn drop(&mut self) {
        let gfx = self.gfx.clone();
        let device = gfx.device();
        unsafe {
            let _ = device.device_wait_idle();
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
        for (_, gpu) in self.instances.drain() {
            for buffer in gpu.outputs.into_iter().chain(gpu.palettes) {
                free_buffer(&gfx, buffer);
            }
        }
        for (_, (_, buffer)) in self.sources.drain() {
            free_buffer(&gfx, buffer);
        }
    }
}
