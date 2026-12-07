//! GPU culling of static meshes for the deferred G-buffer pass.
//!
//! Each frame, the static mesh draws of the scene are gathered into one flat list of instances
//! (one per mesh draw: its world transform and bounding sphere), grouped by mesh. The GPU then:
//! 1. `cull.comp`: tests every instance's sphere against the camera's frustum, and appends each
//!    visible one to its mesh's run of a visible list (counting per mesh);
//! 2. `draw_cmds.comp`: writes one indirect draw per mesh submesh, with the count of visible
//!    instances the cull found, so the CPU never reads the counts back;
//! 3. the G-buffer pass issues those indirect draws, and `mesh_instanced.vert` finds each
//!    instance's transform through the visible list.
//!
//! Skinned meshes are not culled here: they are posed on the GPU already and keep the direct path.

use super::alpha_mask_push;
use super::*;
use crate::scene::{CameraComponent, DrawItem};

/// Matches `Instance` in `cull.comp` (std430): a matrix, a sphere, and the bucket's info.
#[repr(C)]
#[derive(Clone, Copy)]
struct InstanceRecord {
    model: [f32; 16],
    sphere: [f32; 4],
    info: [u32; 4],
    /// The transform last frame (the motion pass's; see velocity_instanced.vert).
    prior: [f32; 16],
}

/// Matches `Source` in `draw_cmds.comp`: one indirect command before its instance count is known.
#[repr(C)]
#[derive(Clone, Copy)]
struct SourceRecord {
    bucket: u32,
    base: u32,
    index_count: u32,
    first_index: u32,
}

/// Matches the push constants of `cull.comp`.
#[repr(C)]
struct CullPush {
    planes: [[f32; 4]; 6],
    count: u32,
    _pad: [u32; 3],
}

/// Matches the push constants of `draw_cmds.comp`.
#[repr(C)]
struct CommandPush {
    count: u32,
}

/// Bytes of one `VkDrawIndexedIndirectCommand`.
pub(super) const COMMAND_BYTES: u64 = 20;
const INSTANCE_BYTES: u64 = std::mem::size_of::<InstanceRecord>() as u64;
const SOURCE_BYTES: u64 = std::mem::size_of::<SourceRecord>() as u64;
const WORKGROUP: u32 = 64;

/// What the GPU culling found: the static mesh instances, and how many of them were visible.
/// Read back from the GPU, so the numbers are from the last time this frame in flight was drawn
/// (a few frames ago), not from this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CullStats {
    pub total: u32,
    pub visible: u32,
}

/// One frame in flight's buffers and descriptor sets. Rebuilt larger when a frame needs more.
struct CullFrame {
    /// Host-visible copy of the per-mesh visible counts, read back for `CullStats`.
    readback: GpuBuffer,
    /// The instance and mesh counts of this frame's last recorded culling.
    last_total: u32,
    last_buckets: u32,
    instances: GpuBuffer,
    visible: GpuBuffer,
    counts: GpuBuffer,
    sources: GpuBuffer,
    commands: GpuBuffer,
    cull_set: vk::DescriptorSet,
    command_set: vk::DescriptorSet,
    instance_set: vk::DescriptorSet,
    instance_capacity: u32,
    bucket_capacity: u32,
    command_capacity: u32,
}

/// One mesh of the frame: its draws are commands `first_command..first_command + submeshes`.
#[derive(Clone)]
pub(super) struct StaticDraw {
    pub(super) mesh: Rc<Mesh>,
    pub(super) first_command: u32,
    pub(super) submeshes: u32,
}

/// The frame's static draws, recorded and ready for the G-buffer pass.
#[derive(Clone)]
pub(super) struct StaticPlan {
    pub(super) frame: usize,
    pub(super) draws: Rc<Vec<StaticDraw>>,
}

/// The static plan's structure, kept between frames (the scene rarely changes which meshes it draws, only where some are): the
/// mesh of each item in the frame's draw list, and where its instance record goes. Per frame in flight, the transforms its
/// instance buffer holds, so only the instances that moved are written again.
#[derive(Default)]
pub(super) struct PlanCache {
    /// Each item's mesh (its address), in the draw list's order.
    meshes: Vec<usize>,
    bounds: Vec<Option<(Vec3, Vec3)>>,
    /// Each item's place in the instance list, and its bucket and the bucket's first place.
    instance_of: Vec<u32>,
    /// Bucket, the bucket's first place, and the mesh's wind strength (its bits).
    info: Vec<[u32; 3]>,
    sources: Vec<SourceRecord>,
    draws: Rc<Vec<StaticDraw>>,
    bucket_count: u32,
    /// Per frame in flight: the transforms now and last frame (in item order) its instance buffer holds; `None`: it must be
    /// written whole.
    uploaded: Vec<Option<Vec<(Mat4, Mat4)>>>,
    /// Each item's transform last frame (empty when the plan is new: nothing moved).
    previous: Vec<Mat4>,
    /// Per frame in flight: its sources are still to be written.
    sources_pending: Vec<bool>,
}

impl PlanCache {
    /// The plan of `items`: grouped by mesh, in first-seen order.
    fn build(items: &[DrawItem], wind: &HashMap<usize, (Rc<Mesh>, f32)>) -> Self {
        // (A mesh's bounds are found from its vertices: once per mesh, not per instance.)
        let mut order: Vec<(Rc<Mesh>, Option<(Vec3, Vec3)>, Vec<usize>)> = Vec::new();
        let mut index_of: HashMap<usize, usize> = HashMap::new();
        for (i, item) in items.iter().enumerate() {
            let key = Rc::as_ptr(&item.mesh) as usize;
            let slot = *index_of.entry(key).or_insert_with(|| {
                order.push((item.mesh.clone(), item.mesh.bounds(), Vec::new()));
                order.len() - 1
            });
            order[slot].2.push(i);
        }
        let mut cache = PlanCache {
            meshes: items.iter().map(|item| Rc::as_ptr(&item.mesh) as usize).collect(),
            bounds: vec![None; items.len()],
            instance_of: vec![0; items.len()],
            info: vec![[0; 3]; items.len()],
            bucket_count: order.len() as u32,
            uploaded: (0..FRAMES_IN_FLIGHT).map(|_| None).collect(),
            sources_pending: vec![true; FRAMES_IN_FLIGHT],
            ..PlanCache::default()
        };
        let mut draws = Vec::new();
        let mut next = 0u32;
        for (bucket, (mesh, bounds, members)) in order.iter().enumerate() {
            let base = next;
            let sway = wind.get(&(Rc::as_ptr(mesh) as usize)).map_or(0.0f32, |(_, strength)| *strength).to_bits();
            for &i in members {
                cache.bounds[i] = *bounds;
                cache.instance_of[i] = next;
                cache.info[i] = [bucket as u32, base, sway];
                next += 1;
            }
            let first_command = cache.sources.len() as u32;
            for submesh in &mesh.submeshes {
                cache.sources.push(SourceRecord { bucket: bucket as u32, base, index_count: submesh.index_count, first_index: submesh.first_index });
            }
            draws.push(StaticDraw { mesh: mesh.clone(), first_command, submeshes: mesh.submeshes.len() as u32 });
        }
        cache.draws = Rc::new(draws);
        cache
    }
}

/// The forward renderer's culled draws for this frame: the plan recorded in pre-render, and
/// whether the scene also holds skinned meshes (which the forward passes draw directly).
pub(super) struct ForwardPlan {
    pub(super) plan: StaticPlan,
    pub(super) has_skinned: bool,
}

/// The GPU culling state: its layouts, pipelines and per-frame buffers.
pub(super) struct GpuCulling {
    cull_layout: vk::DescriptorSetLayout,
    command_layout: vk::DescriptorSetLayout,
    instance_layout: vk::DescriptorSetLayout,
    cull_pipeline_layout: vk::PipelineLayout,
    command_pipeline_layout: vk::PipelineLayout,
    instanced_layout: vk::PipelineLayout,
    cull_pipeline: vk::Pipeline,
    command_pipeline: vk::Pipeline,
    pub(super) instanced_pipeline: vk::Pipeline,
    /// The forward renderer's passes (unlit, ambient, one light) over the culled instances.
    pub(super) forward_unlit: vk::Pipeline,
    pub(super) forward_ambient: vk::Pipeline,
    pub(super) forward_light: vk::Pipeline,
    frames: Vec<Option<CullFrame>>,
    /// The static plan kept between frames.
    plan_cache: PlanCache,
    stats: CullStats,
}

fn storage_layout(device: &Device, count: u32, stages: vk::ShaderStageFlags) -> Result<vk::DescriptorSetLayout> {
    let bindings: Vec<_> = (0..count)
        .map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(stages)
        })
        .collect();
    Ok(unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)? })
}

fn compute_pipeline(device: &Device, layout: vk::PipelineLayout, module: vk::ShaderModule) -> Result<vk::Pipeline> {
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    let pipelines = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) }.map_err(|(_, e)| e)?;
    Ok(pipelines[0])
}

/// Makes a buffer the CPU writes every frame (mapped, host-visible).
fn host_buffer(gfx: &Graphics, name: &str, bytes: u64, usage: vk::BufferUsageFlags) -> Result<GpuBuffer> {
    let device = gfx.device();
    let size = bytes.max(16);
    let buffer = unsafe {
        device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE), None)?
    };
    let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mut allocation = gfx.allocate(name, reqs, MemoryLocation::CpuToGpu, true)?;
    unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())? };
    if allocation.mapped_slice_mut().is_none() {
        return Err("host buffer is not mapped".into());
    }
    Ok(GpuBuffer { buffer, allocation: Some(allocation) })
}

/// Makes a buffer only the GPU uses.
fn device_buffer(gfx: &Graphics, name: &str, bytes: u64, usage: vk::BufferUsageFlags) -> Result<GpuBuffer> {
    let device = gfx.device();
    let size = bytes.max(16);
    let buffer = unsafe {
        device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE), None)?
    };
    let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let allocation = gfx.allocate(name, reqs, MemoryLocation::GpuOnly, false)?;
    unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())? };
    Ok(GpuBuffer { buffer, allocation: Some(allocation) })
}

/// Writes a buffer into a storage binding of a descriptor set (the whole buffer).
fn write_storage(device: &Device, set: vk::DescriptorSet, binding: u32, buffer: vk::Buffer, bytes: u64) {
    let info = [vk::DescriptorBufferInfo::default().buffer(buffer).offset(0).range(bytes.max(16))];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&info);
    unsafe { device.update_descriptor_sets(&[write], &[]) };
}

/// The planes of a view-projection frustum, with normals pointing inside (Vulkan depth 0..1).
pub(super) fn frustum_planes(view_proj: Mat4) -> [[f32; 4]; 6] {
    let (r0, r1, r2, r3) = (view_proj.row(0), view_proj.row(1), view_proj.row(2), view_proj.row(3));
    let raw = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2];
    raw.map(|p| {
        let length = p.truncate().length();
        if length > 0.0 { (p / length).to_array() } else { p.to_array() }
    })
}

/// Whether a sphere (xyz centre, w radius) is at least partly inside all the planes.
pub(super) fn sphere_visible(planes: &[[f32; 4]; 6], sphere: [f32; 4]) -> bool {
    planes.iter().all(|p| p[0] * sphere[0] + p[1] * sphere[1] + p[2] * sphere[2] + p[3] >= -sphere[3])
}

/// The bounding sphere of an instance: its mesh's box, moved and scaled by its world transform.
pub(super) fn instance_sphere(bounds: Option<(Vec3, Vec3)>, world: Mat4) -> [f32; 4] {
    let Some((min, max)) = bounds else {
        // No vertices: never culled.
        return [0.0, 0.0, 0.0, f32::MAX];
    };
    let center = world.transform_point3((min + max) * 0.5);
    let scale = world.x_axis.truncate().length().max(world.y_axis.truncate().length()).max(world.z_axis.truncate().length());
    let radius = (max - min).length() * 0.5 * scale;
    [center.x, center.y, center.z, radius]
}

impl GpuCulling {
    pub(super) fn new(
        gfx: &Graphics,
        pool: vk::DescriptorPool,
        material_layout: vk::DescriptorSetLayout,
        env_layout: vk::DescriptorSetLayout,
        shadow_layout: vk::DescriptorSetLayout,
        color_format: vk::Format,
    ) -> Result<Self> {
        let device = gfx.device();
        let cull_layout = storage_layout(device, 3, vk::ShaderStageFlags::COMPUTE)?;
        let command_layout = storage_layout(device, 3, vk::ShaderStageFlags::COMPUTE)?;
        let instance_layout = storage_layout(device, 2, vk::ShaderStageFlags::VERTEX)?;

        let cull_push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<CullPush>() as u32)];
        let cull_sets = [cull_layout];
        let cull_pipeline_layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&cull_sets).push_constant_ranges(&cull_push), None)?
        };
        let command_push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<CommandPush>() as u32)];
        let command_sets = [command_layout];
        let command_pipeline_layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&command_sets).push_constant_ranges(&command_push), None)?
        };

        // The instanced G-buffer pass: the material (set 0), the environment and shadow sets it
        // shares with the other passes, and the instance lists (set 3).
        let instanced_sets = [material_layout, env_layout, shadow_layout, instance_layout];
        let mesh_push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(PUSH_BYTES as u32)];
        let instanced_layout_handle = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&instanced_sets).push_constant_ranges(&mesh_push), None)?
        };

        let cull_shader = create_shader(device, include_bytes!("../../shaders/cull.comp.spv"))?;
        let command_shader = create_shader(device, include_bytes!("../../shaders/draw_cmds.comp.spv"))?;
        let instanced_vert = create_shader(device, include_bytes!("../../shaders/mesh_instanced.vert.spv"))?;
        let gbuffer_frag = create_shader(device, include_bytes!("../../shaders/gbuffer.frag.spv"))?;
        let cull_pipeline = compute_pipeline(device, cull_pipeline_layout, cull_shader);
        let command_pipeline = compute_pipeline(device, command_pipeline_layout, command_shader);
        let instanced_pipeline = super::build_pipeline_targets(
            device,
            instanced_layout_handle,
            instanced_vert,
            Some(gbuffer_frag),
            true,
            // All four G-buffer targets (albedo, normal, material, emission): with three, the emission target was never
            // written for the culled (static) meshes, so nothing they emit showed with the deferred renderer.
            &[super::deferred::GBUFFER_FORMAT; 4],
            Some((vk::CompareOp::LESS, true)),
            false,
            vk::SampleCountFlags::TYPE_1,
        );
        // The forward renderer's passes, over the same instances: the same vertex stage and layout,
        // with the forward fragment shaders.
        let unlit_frag = create_shader(device, super::UNLIT_FRAG_SPV)?;
        let pbr_frag = create_shader(device, super::PBR_FRAG_SPV)?;
        let forward_unlit = super::make_pipeline(device, instanced_layout_handle, color_format, instanced_vert, unlit_frag, super::Kind::Unlit);
        let forward_ambient = super::make_pipeline(device, instanced_layout_handle, color_format, instanced_vert, pbr_frag, super::Kind::Ambient);
        let forward_light = super::make_pipeline(device, instanced_layout_handle, color_format, instanced_vert, pbr_frag, super::Kind::Light);
        unsafe {
            device.destroy_shader_module(cull_shader, None);
            device.destroy_shader_module(command_shader, None);
            device.destroy_shader_module(instanced_vert, None);
            device.destroy_shader_module(gbuffer_frag, None);
            device.destroy_shader_module(unlit_frag, None);
            device.destroy_shader_module(pbr_frag, None);
        }
        let _ = pool;
        Ok(Self {
            cull_layout,
            command_layout,
            instance_layout,
            cull_pipeline_layout,
            command_pipeline_layout,
            instanced_layout: instanced_layout_handle,
            cull_pipeline: cull_pipeline?,
            command_pipeline: command_pipeline?,
            instanced_pipeline: instanced_pipeline?,
            forward_unlit: forward_unlit?,
            forward_ambient: forward_ambient?,
            forward_light: forward_light?,
            frames: (0..FRAMES_IN_FLIGHT).map(|_| None).collect(),
            plan_cache: PlanCache::default(),
            stats: CullStats::default(),
        })
    }

    /// Frees every buffer and set, and the pipelines and layouts. Call before the pool is destroyed.
    pub(super) fn destroy(&mut self, gfx: &Graphics, pool: vk::DescriptorPool) {
        let device = gfx.device();
        for frame in self.frames.drain(..).flatten() {
            let sets = [frame.cull_set, frame.command_set, frame.instance_set];
            unsafe { device.free_descriptor_sets(pool, &sets).ok() };
            for buffer in [frame.instances, frame.visible, frame.counts, frame.sources, frame.commands, frame.readback] {
                free_buffer(gfx, buffer);
            }
        }
        unsafe {
            device.destroy_pipeline(self.cull_pipeline, None);
            device.destroy_pipeline(self.command_pipeline, None);
            device.destroy_pipeline(self.instanced_pipeline, None);
            device.destroy_pipeline(self.forward_unlit, None);
            device.destroy_pipeline(self.forward_ambient, None);
            device.destroy_pipeline(self.forward_light, None);
            device.destroy_pipeline_layout(self.cull_pipeline_layout, None);
            device.destroy_pipeline_layout(self.command_pipeline_layout, None);
            device.destroy_pipeline_layout(self.instanced_layout, None);
            device.destroy_descriptor_set_layout(self.cull_layout, None);
            device.destroy_descriptor_set_layout(self.command_layout, None);
            device.destroy_descriptor_set_layout(self.instance_layout, None);
        }
    }
}

impl Renderer3d {
    /// The static mesh culling statistics: how many instances there are, and how many were visible
    /// (see [`CullStats`] for the lag).
    pub fn cull_stats(&self) -> CullStats {
        self.culling.stats
    }

    /// Makes `mesh` sway in the wind wherever it is drawn as a static mesh (0 holds it still): leaves, grass, vines. The
    /// camera's picture and its motion vectors sway; shadows are cast by the mesh at rest, so that a sun's static shadow map
    /// stays valid. See `shaders/wind.glsl`, and [`set_wind_time`](Self::set_wind_time).
    pub fn set_mesh_wind(&mut self, mesh: &Rc<Mesh>, strength: f32) {
        let key = Rc::as_ptr(mesh) as usize;
        if strength > 0.0 {
            self.wind_meshes.insert(key, (mesh.clone(), strength));
        } else {
            self.wind_meshes.remove(&key);
        }
        self.culling.plan_cache = PlanCache::default();       // its instances are written again
    }

    /// The wind's clock this frame and last frame (seconds), for the swaying meshes and their motion vectors. Call before
    /// the frame is drawn; pass the same value twice at a cut, or to hold the wind still.
    pub fn set_wind_time(&mut self, now: f32, previous: f32) {
        self.wind_time = [now, previous];
    }

    /// Gathers the scene's static mesh draws into the frame's instance lists, uploads them, and
    /// records the culling and command passes into `cmd`. Call outside any rendering pass.
    /// Returns the plan the G-buffer pass draws from.
    pub(super) fn plan_static_draws(&mut self, cmd: vk::CommandBuffer, frame: usize, items: &[DrawItem], view_proj: Mat4) -> Result<StaticPlan> {
        // The plan's structure (which mesh each instance draws, grouped by mesh) is kept from frame to frame: while the scene
        // draws the same meshes in the same order, only the instances that moved are written again (see PlanCache).
        let same = self.culling.plan_cache.meshes.len() == items.len()
            && items.iter().zip(&self.culling.plan_cache.meshes).all(|(item, &mesh)| Rc::as_ptr(&item.mesh) as usize == mesh);
        if !same {
            // The items keep their order (the scene's) when only meshes change, such as a title rebuilt: their transforms last
            // frame still hold.
            let previous = std::mem::take(&mut self.culling.plan_cache.previous);
            self.culling.plan_cache = PlanCache::build(items, &self.wind_meshes);
            if previous.len() == items.len() {
                self.culling.plan_cache.previous = previous;
            }
        }
        let cache = &self.culling.plan_cache;
        let instance_count = items.len() as u32;
        let bucket_count = cache.bucket_count;
        let command_count = cache.sources.len() as u32;
        let plan = StaticPlan { frame, draws: cache.draws.clone() };
        if instance_count == 0 || command_count == 0 {
            self.culling.stats = CullStats::default();
            return Ok(plan);
        }

        let grew = self.ensure_cull_frame(frame, instance_count, bucket_count, command_count)?;
        let gfx = self.gfx.clone();
        let device = gfx.device().clone();
        let cache = &mut self.culling.plan_cache;
        if grew {
            cache.uploaded[frame] = None;
        }
        let state = self.culling.frames[frame].as_mut().expect("made above");

        // This slot's last culling has finished (the frame fence was waited on), so its readback
        // holds that frame's visible counts.
        let counted: u32 = match state.readback.allocation.as_mut().and_then(|a| a.mapped_slice_mut()) {
            Some(bytes) => bytes[..state.last_buckets as usize * 4]
                .chunks_exact(4)
                .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .sum(),
            None => 0,
        };
        self.culling.stats = CullStats { total: state.last_total, visible: counted };
        let readback = state.readback.buffer;

        // Upload this frame's lists (the buffers are mapped: the GPU reads them after the barrier): all of them the first time
        // this slot draws the plan, then only the instances that moved since it last did.
        // Each item's transform last frame: what the plan drew it with then (a new plan: where it is now). One that appears or
        // vanishes by changing scale did not move (as the scene graph's prior transform: see SceneGraph::update).
        let priors: Vec<Mat4> = if cache.previous.len() == items.len() {
            items
                .iter()
                .zip(&cache.previous)
                .map(|(item, prior)| {
                    let (before, after) = (prior.determinant().abs().cbrt(), item.world.determinant().abs().cbrt());
                    if before.max(after) > 100.0 * before.min(after) { item.world } else { *prior }
                })
                .collect()
        } else {
            items.iter().map(|item| item.world).collect()
        };
        let record = |i: usize, world: &Mat4, prior: &Mat4| InstanceRecord {
            model: world.to_cols_array(),
            sphere: instance_sphere(cache.bounds[i], *world),
            info: [cache.info[i][0], cache.info[i][1], cache.info[i][2], 0],
            prior: prior.to_cols_array(),
        };
        if let Some(bytes) = state.instances.allocation.as_mut().and_then(|a| a.mapped_slice_mut()) {
            let mut write = |i: usize, world: &Mat4, prior: &Mat4| {
                let r = record(i, world, prior);
                let at = cache.instance_of[i] as usize * INSTANCE_BYTES as usize;
                let data = unsafe { std::slice::from_raw_parts((&r as *const InstanceRecord).cast::<u8>(), INSTANCE_BYTES as usize) };
                bytes[at..at + data.len()].copy_from_slice(data);
            };
            match &mut cache.uploaded[frame] {
                Some(held) => {
                    for (i, item) in items.iter().enumerate() {
                        let now = (item.world, priors[i]);
                        if now != held[i] {
                            write(i, &now.0, &now.1);
                            held[i] = now;
                        }
                    }
                }
                slot @ None => {
                    for (i, item) in items.iter().enumerate() {
                        write(i, &item.world, &priors[i]);
                    }
                    *slot = Some(items.iter().zip(&priors).map(|(item, prior)| (item.world, *prior)).collect());
                    cache.sources_pending[frame] = true;
                }
            }
        }
        cache.previous = items.iter().map(|item| item.world).collect();
        if cache.sources_pending[frame] {
            if let Some(bytes) = state.sources.allocation.as_mut().and_then(|a| a.mapped_slice_mut()) {
                let data = unsafe { std::slice::from_raw_parts(cache.sources.as_ptr() as *const u8, cache.sources.len() * std::mem::size_of::<SourceRecord>()) };
                bytes[..data.len()].copy_from_slice(data);
            }
            cache.sources_pending[frame] = false;
        }

        let planes = frustum_planes(view_proj);
        let cull_push = CullPush { planes, count: instance_count, _pad: [0; 3] };
        let command_push = CommandPush { count: command_count };
        let (cull_set, command_set) = (state.cull_set, state.command_set);
        let (counts, commands) = (state.counts.buffer, state.commands.buffer);
        let counts_bytes = (bucket_count as u64) * 4;
        let (cull_pipeline, command_pipeline) = (self.culling.cull_pipeline, self.culling.command_pipeline);
        let (cull_layout, command_layout) = (self.culling.cull_pipeline_layout, self.culling.command_pipeline_layout);
        unsafe {
            // Zero the per-mesh counts; the host's writes to the lists are visible to the compute stage.
            let host_to_compute = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::HOST_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host_to_compute));
            device.cmd_fill_buffer(cmd, counts, 0, counts_bytes.max(4), 0);
            let fill_done = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&fill_done));

            // 1. Cull the instances.
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, cull_pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, cull_layout, 0, &[cull_set], &[]);
            device.cmd_push_constants(cmd, cull_layout, vk::ShaderStageFlags::COMPUTE, 0, bytes_of(&cull_push));
            device.cmd_dispatch(cmd, instance_count.div_ceil(WORKGROUP), 1, 1);

            // 2. Write the commands from the counts.
            let cull_done = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&cull_done));
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, command_pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, command_layout, 0, &[command_set], &[]);
            device.cmd_push_constants(cmd, command_layout, vk::ShaderStageFlags::COMPUTE, 0, bytes_of(&command_push));
            device.cmd_dispatch(cmd, command_count.div_ceil(WORKGROUP), 1, 1);

            // 3. The commands and the visible list are read by the indirect draw and the vertex stage.
            let commands_done = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::VERTEX_SHADER)
                .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::SHADER_STORAGE_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&commands_done));

            // The per-mesh counts go to the readback, for the statistics.
            let counted_out = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&counted_out));
            device.cmd_copy_buffer(cmd, counts, readback, &[vk::BufferCopy::default().size(counts_bytes.max(4))]);
            let copied = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&copied));
        }
        if let Some(state) = self.culling.frames[frame].as_mut() {
            state.last_total = instance_count;
            state.last_buckets = bucket_count;
        }
        let _ = commands;
        Ok(plan)
    }

    /// Draws the plan's meshes in the open G-buffer pass: each submesh is one indirect draw.
    pub(super) fn draw_static_plan(&mut self, cmd: vk::CommandBuffer, plan: &StaticPlan, view_proj: Mat4) -> Result<()> {
        let push = PushData {
            model: [0.0; 16],
            view_proj: view_proj.to_cols_array(),
            camera: [0.0; 4],
            light: [0.0; 4],
            light_color: [0.0; 4],
            params: [0.0; 4],
            shadow: [0.0; 4],
            cascade_mid: [0.0; 4],
            cascade_far: [0.0; 4],
            material: [0.0; 4],
        };
        let (env, shadow) = (self.default_env_set, self.default_shadow_set);
        let pipeline = self.culling.instanced_pipeline;
        self.draw_plan(cmd, plan, pipeline, &push, env, shadow)
    }

    /// Draws the plan's meshes with `pipeline` (one of the instanced ones), whichever pass is open:
    /// each submesh is one indirect draw, with the given push constants and environment and shadow sets.
    pub(super) fn draw_plan(
        &mut self,
        cmd: vk::CommandBuffer,
        plan: &StaticPlan,
        pipeline: vk::Pipeline,
        push: &PushData,
        env: vk::DescriptorSet,
        shadow: vk::DescriptorSet,
    ) -> Result<()> {
        if plan.draws.is_empty() {
            return Ok(());
        }
        let gfx = self.gfx.clone();
        let device = gfx.device().clone();
        let Some(state) = self.culling.frames.get(plan.frame).and_then(|f| f.as_ref()) else { return Ok(()) };
        let (instance_set, commands) = (state.instance_set, state.commands.buffer);
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_push_constants(cmd, self.culling.instanced_layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, push_bytes(push));
        }
        for draw in plan.draws.iter() {
            let (vertices, indices, submeshes) = self.mesh(&draw.mesh)?;
            unsafe {
                device.cmd_bind_vertex_buffers(cmd, 0, &[vertices], &[0]);
                device.cmd_bind_index_buffer(cmd, indices, 0, vk::IndexType::UINT32);
            }
            for (k, (_, _, material)) in submeshes.iter().enumerate().take(draw.submeshes as usize) {
                // Glass is drawn by the glass pass (see Frame3d::draw_glass).
                if material.factors.transmission > 0.0 {
                    continue;
                }
                self.skin_drawn |= material.skin;
                let set = self.material_set(material)?;
                let sets = [set, env, shadow, instance_set];
                let command = draw.first_command as u64 + k as u64;
                let mut masked = *push;
                masked.model[0] = self.wind_time[0];
                masked.material = alpha_mask_push(material.alpha_mask);
                masked.material[2] = if super::shadow_vis_debug() { 1.0 } else { 0.0 };
                unsafe {
                    device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.culling.instanced_layout, 0, &sets, &[]);
                    device.cmd_push_constants(cmd, self.culling.instanced_layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, push_bytes(&masked));
                    device.cmd_draw_indexed_indirect(cmd, commands, command * COMMAND_BYTES, 1, COMMAND_BYTES as u32);
                }
            }
        }
        Ok(())
    }

    /// For the forward renderer: culls the scene's static meshes on the GPU (recorded into the
    /// pre-render command buffer) and keeps the plan for the frame's passes. Skinned meshes are not
    /// culled: the forward passes still draw them directly. Call from `on_pre_render`.
    pub(super) fn prepare_forward_plan(&mut self, frame: &PreFrame, scene: &SceneGraph, aspect: f32) -> Result<()> {
        let Some((view, projection)) = scene
            .active_camera()
            .and_then(|id| scene.get(id))
            .and_then(|node| node.camera().map(|camera| (CameraComponent::view_matrix(&node.world()), camera.projection_matrix(aspect))))
        else {
            return Ok(());
        };
        let view_proj = projection * view;
        let mut list = DrawList::default();
        scene.draw_meshes(&mut list);
        let plan = self.plan_static_draws(frame.cmd, frame.frame_index, &list.items, view_proj)?;
        self.motion_plan = Some((self.gfx.frame_serial(), plan.clone()));
        self.forward_plan = Some(ForwardPlan { plan, has_skinned: !list.skinned.is_empty() });
        Ok(())
    }

    /// Makes sure frame `frame` has buffers and sets for these counts, growing them if needed.
    /// The instance list's descriptor set (see mesh_instanced.vert) and the indirect commands of frame `frame`'s plan, and the
    /// set's layout.
    pub(super) fn plan_buffers(&self, frame: usize) -> Option<(vk::DescriptorSet, vk::Buffer, vk::DescriptorSetLayout)> {
        let state = self.culling.frames.get(frame)?.as_ref()?;
        Some((state.instance_set, state.commands.buffer, self.culling.instance_layout))
    }

    /// Makes sure frame `frame` has buffers big enough; true when it made new ones (empty).
    fn ensure_cull_frame(&mut self, frame: usize, instances: u32, buckets: u32, commands: u32) -> Result<bool> {
        let fits = self.culling.frames[frame]
            .as_ref()
            .is_some_and(|f| f.instance_capacity >= instances && f.bucket_capacity >= buckets && f.command_capacity >= commands);
        if fits {
            return Ok(false);
        }
        let gfx = self.gfx.clone();
        let device = gfx.device().clone();
        // Grow with headroom, so a scene that keeps growing does not rebuild every frame.
        let (instances, buckets, commands) = (instances.max(256).next_power_of_two(), buckets.max(16).next_power_of_two(), commands.max(64).next_power_of_two());
        let old = self.culling.frames[frame].take();
        let (last_total, last_buckets) = old.as_ref().map(|f| (f.last_total, f.last_buckets)).unwrap_or((0, 0));
        if let Some(old) = &old {
            // The old buffers may still be read by an earlier frame's work.
            unsafe { device.device_wait_idle()? };
            unsafe { device.free_descriptor_sets(self.pool, &[old.cull_set, old.command_set, old.instance_set]).ok() };
        }
        let cull_sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool)
                    .set_layouts(&[self.culling.cull_layout, self.culling.command_layout, self.culling.instance_layout]),
            )?
        };
        let instance_bytes = instances as u64 * INSTANCE_BYTES;
        let command_bytes = commands as u64 * COMMAND_BYTES;
        let source_bytes = commands as u64 * SOURCE_BYTES;
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let frame_buffers = CullFrame {
            readback: host_buffer(&gfx, "cull readback", buckets as u64 * 4, vk::BufferUsageFlags::TRANSFER_DST)?,
            last_total,
            last_buckets,
            instances: host_buffer(&gfx, "cull instances", instance_bytes, storage)?,
            visible: device_buffer(&gfx, "cull visible", instances as u64 * 4, storage)?,
            counts: device_buffer(
                &gfx,
                "cull counts",
                buckets as u64 * 4,
                storage | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            )?,
            sources: host_buffer(&gfx, "cull sources", source_bytes, storage)?,
            commands: device_buffer(&gfx, "cull commands", command_bytes, storage | vk::BufferUsageFlags::INDIRECT_BUFFER)?,
            cull_set: cull_sets[0],
            command_set: cull_sets[1],
            instance_set: cull_sets[2],
            instance_capacity: instances,
            bucket_capacity: buckets,
            command_capacity: commands,
        };
        write_storage(&device, frame_buffers.cull_set, 0, frame_buffers.instances.buffer, instance_bytes);
        write_storage(&device, frame_buffers.cull_set, 1, frame_buffers.visible.buffer, instances as u64 * 4);
        write_storage(&device, frame_buffers.cull_set, 2, frame_buffers.counts.buffer, buckets as u64 * 4);
        write_storage(&device, frame_buffers.command_set, 0, frame_buffers.sources.buffer, source_bytes);
        write_storage(&device, frame_buffers.command_set, 1, frame_buffers.counts.buffer, buckets as u64 * 4);
        write_storage(&device, frame_buffers.command_set, 2, frame_buffers.commands.buffer, command_bytes);
        write_storage(&device, frame_buffers.instance_set, 0, frame_buffers.instances.buffer, instance_bytes);
        write_storage(&device, frame_buffers.instance_set, 1, frame_buffers.visible.buffer, instances as u64 * 4);

        if let Some(old) = old {
            for buffer in [old.instances, old.visible, old.counts, old.sources, old.commands, old.readback] {
                free_buffer(&gfx, buffer);
            }
        }
        self.culling.frames[frame] = Some(frame_buffers);
        Ok(true)
    }
}

/// The bytes of a plain `#[repr(C)]` value (push constants).
fn bytes_of<T>(value: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((value as *const T) as *const u8, std::mem::size_of::<T>()) }
}
