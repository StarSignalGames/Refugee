//! Ray tracing: the scene's ray traced nodes (render type [`RenderType::Raytraced`] or
//! [`RenderType::RasterizerRT`]) traced with Vulkan ray queries, and composited with the rasterised
//! picture.
//!
//! [`RayTracing::prepare`] (CPU, once per frame) builds the bottom level structure of each new mesh,
//! and the frame's instances, material table, and lights. The effect's pass then records, into the
//! frame's own command buffer, the top level structure build (updated in place when only transforms
//! changed), and the trace (`shaders/raytrace.comp`), then the compositor (`shaders/composite.frag`)
//! puts the result over the rasterised picture:
//!  - a [`RenderType::Raytraced`] surface, where it is nearer than the rasterised one, replaces it;
//!  - a [`RenderType::RasterizerRT`] surface is drawn by the rasteriser; the reflection the trace finds
//!    for it is added where the rasteriser drew the same surface.
//!
//! The traced surfaces get the full PBR material: base colour, normal, roughness, metallic, occlusion
//! and emission textures (through a texture array indexed per hit), with the sun and point lights and
//! their shadow rays, and one reflection bounce for metals.
//!
//! Per frame in flight: the instance, material and light buffers, the top level structure, and the
//! output images. Nothing waits for the GPU while a frame is recorded, except a new mesh's bottom
//! level structure (built once, when the mesh first appears).

use std::any::Any;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use ash::vk::Handle;
use ash::{khr, vk};
use glam::{Mat4, Vec3};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;

use super::{HDR_FORMAT, PostBase, PostContext, PostImage, PostProcess, PostPush, PostSetup, Result, SceneInputs};
use crate::renderer::FRAMES_IN_FLIGHT;
use crate::scene::textures::MapSource;
use crate::scene::{LightKind, Mesh, RenderType, SceneGraph, SkinInstance, Vertex};
use crate::{Graphics, Tex2D, TexCube};

const RAYTRACE_COMP_SPV: &[u8] = include_bytes!("../../shaders/raytrace.comp.spv");
const COMPOSITE_FRAG_SPV: &[u8] = include_bytes!("../../shaders/composite.frag.spv");
const DENOISE_TEMPORAL_SPV: &[u8] = include_bytes!("../../shaders/denoise_temporal.comp.spv");
const DENOISE_ATROUS_SPV: &[u8] = include_bytes!("../../shaders/denoise_atrous.comp.spv");
const DENOISE_SEGMENT_SPV: &[u8] = include_bytes!("../../shaders/denoise_segment.comp.spv");

/// The ray tracing quality presets. Each one sets how many extra samples a flagged pixel gets (ATAA: zero turns
/// the sparse pass off) and how sensitive the segmentation is to edges. Ultra is for thin geometry seen at a
/// distance (blinds, wires, foliage), where the sub-pixel samples have to be many.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RayTracingQuality {
    Low,
    Medium,
    High,
    Ultra,
}

impl RayTracingQuality {
    /// Every preset, from the lowest.
    pub const ALL: [RayTracingQuality; 4] = [RayTracingQuality::Low, RayTracingQuality::Medium, RayTracingQuality::High, RayTracingQuality::Ultra];

    /// The name of the preset.
    pub fn name(self) -> &'static str {
        match self {
            RayTracingQuality::Low => "Low",
            RayTracingQuality::Medium => "Medium",
            RayTracingQuality::High => "High",
            RayTracingQuality::Ultra => "Ultra",
        }
    }

    /// The extra samples per flagged pixel each frame (zero: no supersampling of flagged pixels).
    pub fn sparse_samples(self) -> u32 {
        match self {
            RayTracingQuality::Low => 16,
            RayTracingQuality::Medium => 4,
            RayTracingQuality::High => 8,
            RayTracingQuality::Ultra => 16,
        }
    }

    /// Whether the segmentation flags finer edges (Ultra): smaller steps in depth and luminance count.
    pub fn aggressive_edges(self) -> bool {
        self == RayTracingQuality::Ultra
    }

    /// The preset after this one, wrapping from Ultra to Low.
    pub fn next(self) -> RayTracingQuality {
        let index = Self::ALL.iter().position(|&q| q == self).unwrap_or(0);
        Self::ALL[(index + 1) % Self::ALL.len()]
    }
}

/// The history of the denoiser is a ring of this many images. A frame writes one slot and reads the one
/// written two frames before it: that one is finished (the renderer waits for it), and the slot the frame
/// before reads is never the one written now.
const HISTORY_SLOTS: usize = 4;
/// The radius of the sun's disc for its shadows, in radians (about 1 degree: softer than the real sun, so that
/// the frames' samples visibly average into a soft edge). The shadow rays are spread over it.
const SUN_SHADOW_RADIUS: f32 = 0.0;
/// The colour edge scale and the position edge scale of the spatial filter (see denoise_atrous.comp).
const DENOISE_COLOUR_EDGE: f32 = 4.0;
const DENOISE_POSITION_EDGE: f32 = 0.02;

/// The temporal stage's push constants (see denoise_temporal.comp).
#[repr(C)]
#[derive(Clone, Copy)]
struct DenoiseTemporalPush {
    prev_view_proj: [f32; 16],
    dims: [u32; 4],
}

/// The spatial stage's push constants (see denoise_atrous.comp).
#[repr(C)]
#[derive(Clone, Copy)]
struct AtrousPush {
    dims: [u32; 4],
    params: [f32; 4],
}

/// Textures the trace can index (the size of the texture array in raytrace.comp).
const MAX_TEXTURES: u32 = 256;
/// Marks an absent texture (the material's factor is then the value).
const NONE: u32 = u32::MAX;
/// Ambient light (linear RGB) the traced surfaces and the misses of reflections receive: a constant.

/// The camera the traced pass shoots its rays from, and the clip planes the compositor uses.
#[derive(Debug, Clone, Copy)]
pub struct RtCamera {
    /// Projection times view (world to clip).
    pub view_proj: Mat4,
    pub position: Vec3,
    /// The camera's forward direction (world).
    pub forward: Vec3,
    pub near: f32,
    pub far: f32,
}

/// One submesh's entry in the material table (see `Entry` in raytrace.comp).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Entry {
    base_color: [f32; 4],
    emissive: [f32; 4],
    /// x: roughness factor; y: metallic factor; z: unused; w: kind (1 Raytraced, 2 RasterizerRT).
    surface: [f32; 4],
    vertices: u64,
    indices: u64,
    first: u32,
    /// base, normal, roughness, metallic, emissive, occlusion (indices into the texture array).
    textures: [u32; 6],
    pad: u32,
}

/// One point light (see `Light` in raytrace.comp).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PointLight {
    position: [f32; 4],
    color: [f32; 4],
    range: [f32; 4],
}

/// The push constants of the traced pass (see `Push` in raytrace.comp).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TracePush {
    inv_view_proj: [f32; 16],
    camera: [f32; 4],
    forward: [f32; 4],
    sun: [f32; 4],
    sun_color: [f32; 4],
    sky: [f32; 4],
    dims: [u32; 4],
    env: [f32; 4],
}

/// A GPU buffer with its allocation and device address.
struct Buffer {
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
    address: u64,
    size: u64,
}

/// A bottom level structure: one mesh's triangles, one geometry per submesh that has triangles.
struct Blas {
    buffer: Buffer,
    accel: vk::AccelerationStructureKHR,
    address: u64,
    /// The submeshes (by index) the geometries are made of, in order.
    submeshes: Vec<usize>,
    /// The mesh, kept alive while the structure is in use.
    _mesh: Rc<Mesh>,
    vertices: Buffer,
    indices: Buffer,
}

/// Frames a skinned structure is refitted before it is rebuilt from scratch. A refit keeps the
/// topology, so the structure's quality decays as the pose moves away from the one it was built in.
const REBUILD_EVERY: u32 = 120;

/// A skinned instance's bottom level structure in one frame in flight. It is built over the instance's
/// posed vertices for that frame slot, then refitted each frame (see `RayTracing::skinned_structures`).
struct SkinnedBlas {
    buffer: Buffer,
    accel: vk::AccelerationStructureKHR,
    address: u64,
    /// The posed vertices it was built over: a different buffer needs a new structure.
    vertices: u64,
    /// Frames since it was last built from scratch.
    age: u32,
}

/// A skinned instance's index buffer (its indices do not change) and its structure in each frame in flight.
struct SkinnedGeometry {
    indices: Buffer,
    slots: Vec<Option<SkinnedBlas>>,
}

/// A skinned instance drawn this frame: where it is in the top level instances, and its geometry.
struct SkinnedDraw {
    id: u64,
    instance: usize,
    vertices: u64,
    vertex_count: u32,
    indices: u64,
    /// Per submesh with triangles: its first index, its triangle count, and whether it is an alpha mask.
    ranges: Vec<(u32, u32, bool)>,
}

/// A skinned structure's build or refit, recorded before the top level structure.
struct PendingBuild {
    accel: vk::AccelerationStructureKHR,
    geometries: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
    counts: Vec<u32>,
    mode: vk::BuildAccelerationStructureModeKHR,
    scratch: u64,
}

/// A submesh's material as its entry holds it: the factors and the texture indices, resolved once (the
/// file checks and the texture loads are not repeated every frame). The kind of hit is not part of it.
#[derive(Clone, Copy)]
struct Resolved {
    base_color: [f32; 4],
    emissive: [f32; 4],
    roughness: f32,
    metallic: f32,
    cutoff: f32,
    textures: [u32; 6],
}

/// A static mesh's bottom level structure while it is built (see `build_blas_batch`).
struct PendingBlas {
    mesh: Rc<Mesh>,
    submeshes: Vec<usize>,
    counts: Vec<u32>,
    geometries: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
    vertices: Buffer,
    indices: Buffer,
    buffer: Buffer,
    handle: vk::AccelerationStructureKHR,
    scratch: Buffer,
}

/// A frame in flight's top level structure.
struct Tlas {
    accel: vk::AccelerationStructureKHR,
    buffer: Buffer,
    /// The instances it was built with.
    count: u32,
}

struct Image {
    image: vk::Image,
    view: vk::ImageView,
    allocation: Option<Allocation>,
}

/// What one frame in flight owns: its descriptors, its output images, its buffers and structure.
struct Slot {
    set: vk::DescriptorSet,
    colour: Image,
    reflect: Image,
    instances: Option<Buffer>,
    entries: Option<Buffer>,
    lights: Option<Buffer>,
    tlas: Option<Tlas>,
    scratch: Option<Buffer>,
    /// The scratch memory of the skinned structures built this frame.
    skin_scratch: Option<Buffer>,
    /// The primary hit's world position (the denoiser reprojects with it).
    aux: Image,
    /// The denoiser's middle image, and its output (the composite reads it).
    temp: Image,
    filtered: Image,
    /// ATAA's flagged pixels (1 where the pixel is supersampled; see denoise_segment.comp).
    flagged: Image,
    /// The denoised coverage: the share of each pixel the traced surfaces cover (see the composite).
    coverage: Image,
    /// What the descriptor set was last written with (see `record`): written again only when it changes.
    bound: Option<[u64; 9]>,
}

/// The ray tracing post effect (see the module docs).
pub struct RayTracing {
    base: PostBase,
    gfx: Graphics,
    accel: Option<khr::acceleration_structure::Device>,
    extent: vk::Extent2D,
    blas: HashMap<usize, Blas>,
    textures: Vec<Tex2D>,
    texture_ids: HashMap<(PathBuf, bool), u32>,
    /// The sky a ray that misses sees (the environment cube), if one is set.
    sky: Option<Rc<TexCube>>,
    /// The ambient strength, as the rasteriser's `Frame::set_ambient` (1 by default).
    ambient: f32,
    /// The quality preset (see `RayTracingQuality`).
    quality: RayTracingQuality,
    /// The frame's data, from `prepare`.
    entries: Vec<Entry>,
    instances: Vec<vk::AccelerationStructureInstanceKHR>,
    /// The resolved materials of each mesh (by its address; the entry keeps the mesh alive), per submesh.
    materials: HashMap<usize, (Rc<Mesh>, Vec<Option<Resolved>>)>,
    /// The denoiser: the history ring (accumulated colour, luminance moments, world positions), the camera
    /// each history slot was built with, the frames since the targets were made, and whether it is on.
    history_colour: Vec<Image>,
    history_moments: Vec<Image>,
    history_aux: Vec<Image>,
    history_camera: Vec<Mat4>,
    frames: u32,
    denoise: bool,
    denoise_pool: vk::DescriptorPool,
    /// Per frame slot: the temporal set, and the two spatial sets (see `denoise_frame`).
    denoise_sets: Vec<[vk::DescriptorSet; 4]>,
    segment_layout: vk::DescriptorSetLayout,
    segment_pipeline_layout: vk::PipelineLayout,
    segment: vk::Pipeline,
    temporal_layout: vk::DescriptorSetLayout,
    atrous_layout: vk::DescriptorSetLayout,
    temporal_pipeline_layout: vk::PipelineLayout,
    atrous_pipeline_layout: vk::PipelineLayout,
    temporal: vk::Pipeline,
    atrous: vk::Pipeline,
    /// The skinned instances (by instance id), and this frame's skinned draws.
    skinned: HashMap<u64, SkinnedGeometry>,
    skinned_draws: Vec<SkinnedDraw>,
    points: Vec<PointLight>,
    sun: Option<(Vec3, Vec3)>,
    camera: Option<RtCamera>,
    slots: Vec<Slot>,
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    compute_layout: vk::PipelineLayout,
    compute: vk::Pipeline,
    composite: vk::Pipeline,
}

impl RayTracing {
    /// The effect. It does nothing unless the GPU can ray trace and the scene has ray traced nodes.
    pub fn new(setup: &PostSetup) -> Result<Self> {
        let gfx = setup.graphics().clone();
        let accel = gfx.acceleration().cloned();
        let mut base = PostBase::new("Ray tracing", false);
        if accel.is_none() {
            return Ok(Self::disabled(gfx, base));
        }
        base.enabled = false;
        let device = gfx.device().clone();

        // Bindings: the top level structure, two output images, the materials, the lights, and the
        // texture array (partly bound: its unused entries need no descriptor).
        let bindings = [
            layout_binding(0, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, 1),
            layout_binding(1, vk::DescriptorType::STORAGE_IMAGE, 1),
            layout_binding(2, vk::DescriptorType::STORAGE_IMAGE, 1),
            layout_binding(3, vk::DescriptorType::STORAGE_BUFFER, 1),
            layout_binding(4, vk::DescriptorType::STORAGE_BUFFER, 1),
            layout_binding(5, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, MAX_TEXTURES),
            layout_binding(6, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 1),
            layout_binding(7, vk::DescriptorType::STORAGE_IMAGE, 1),
            layout_binding(8, vk::DescriptorType::STORAGE_IMAGE, 1),
        ];
        let flags = [
            vk::DescriptorBindingFlags::empty(),
            vk::DescriptorBindingFlags::empty(),
            vk::DescriptorBindingFlags::empty(),
            vk::DescriptorBindingFlags::empty(),
            vk::DescriptorBindingFlags::empty(),
            vk::DescriptorBindingFlags::PARTIALLY_BOUND,
            vk::DescriptorBindingFlags::PARTIALLY_BOUND,
            vk::DescriptorBindingFlags::empty(),
            vk::DescriptorBindingFlags::empty(),
        ];
        let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let set_layout = unsafe {
            device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings).push_next(&mut flags_info), None)?
        };
        let frames = FRAMES_IN_FLIGHT as u32;
        let pool_sizes = [
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR).descriptor_count(frames),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(4 * frames),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(2 * frames),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).descriptor_count((MAX_TEXTURES + 1) * frames),
        ];
        let pool = unsafe {
            device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(frames).pool_sizes(&pool_sizes), None)?
        };
        let layouts = vec![set_layout; FRAMES_IN_FLIGHT];
        let sets = unsafe { device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts))? };

        let push_range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<TracePush>() as u32)];
        let set_layouts = [set_layout];
        let compute_layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&push_range), None)?
        };
        let module = {
            let info = vk::ShaderModuleCreateInfo { code_size: RAYTRACE_COMP_SPV.len(), p_code: RAYTRACE_COMP_SPV.as_ptr().cast(), ..Default::default() };
            unsafe { device.create_shader_module(&info, None)? }
        };
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let compute_info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(compute_layout)];
        let compute = unsafe {
            device
                .create_compute_pipelines(vk::PipelineCache::null(), &compute_info, None)
                .map_err(|(_, e)| format!("ray tracing pipeline: {e:?}"))?[0]
        };
        unsafe { device.destroy_shader_module(module, None) };
        let composite = setup.pipeline(COMPOSITE_FRAG_SPV, HDR_FORMAT)?;

        // The denoiser: a temporal stage (8 images) and a spatial stage (5 images, used twice), each with
        // its own set per frame slot.
        let storage = |binding: u32| {
            vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let temporal_bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..11).map(storage).collect();
        let segment_bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..6).map(storage).collect();
        let segment_layout = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&segment_bindings), None)? };
        let atrous_bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..5).map(storage).collect();
        let temporal_layout = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&temporal_bindings), None)? };
        let atrous_layout = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&atrous_bindings), None)? };
        let temporal_range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<DenoiseTemporalPush>() as u32)];
        let atrous_range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<AtrousPush>() as u32)];
        let temporal_set_layouts = [temporal_layout];
        let atrous_set_layouts = [atrous_layout];
        let segment_set_layouts = [segment_layout];
        let temporal_pipeline_layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&temporal_set_layouts).push_constant_ranges(&temporal_range), None)?
        };
        let atrous_pipeline_layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&atrous_set_layouts).push_constant_ranges(&atrous_range), None)?
        };
        let segment_pipeline_layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&segment_set_layouts).push_constant_ranges(&temporal_range), None)?
        };
        let segment = compute_pipeline(&device, DENOISE_SEGMENT_SPV, segment_pipeline_layout)?;
        let temporal = compute_pipeline(&device, DENOISE_TEMPORAL_SPV, temporal_pipeline_layout)?;
        let atrous = compute_pipeline(&device, DENOISE_ATROUS_SPV, atrous_pipeline_layout)?;
        let denoise_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(4 * frames)
                    .pool_sizes(&[vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(27 * frames)]),
                None,
            )?
        };
        let mut denoise_sets = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
            let layouts = [temporal_layout, atrous_layout, atrous_layout, segment_layout];
            let allocated = unsafe { device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(denoise_pool).set_layouts(&layouts))? };
            denoise_sets.push([allocated[0], allocated[1], allocated[2], allocated[3]]);
        }

        let slots = sets
            .into_iter()
            .map(|set| Slot {
                set,
                colour: Image::null(),
                reflect: Image::null(),
                instances: None,
                entries: None,
                lights: None,
                tlas: None,
                scratch: None,
                skin_scratch: None,
                bound: None,
                aux: Image::null(),
                temp: Image::null(),
                filtered: Image::null(),
                flagged: Image::null(),
                coverage: Image::null(),
            })
            .collect();
        Ok(Self {
            base,
            gfx,
            accel,
            extent: vk::Extent2D { width: 1, height: 1 },
            blas: HashMap::new(),
            textures: Vec::new(),
            texture_ids: HashMap::new(),
            sky: None,
            ambient: 1.0,
            quality: RayTracingQuality::High,
            history_colour: Vec::new(),
            history_moments: Vec::new(),
            history_aux: Vec::new(),
            history_camera: Vec::new(),
            frames: 0,
            denoise: std::env::var("RT_DENOISE").map_or(true, |v| v != "0"),
            denoise_pool,
            denoise_sets,
            segment_layout,
            segment_pipeline_layout,
            segment,
            temporal_layout,
            atrous_layout,
            temporal_pipeline_layout,
            atrous_pipeline_layout,
            temporal,
            atrous,
            entries: Vec::new(),
            instances: Vec::new(),
            materials: HashMap::new(),
            skinned: HashMap::new(),
            skinned_draws: Vec::new(),
            points: Vec::new(),
            sun: None,
            camera: None,
            slots,
            pool,
            set_layout,
            compute_layout,
            compute,
            composite,
        })
    }

    fn disabled(gfx: Graphics, base: PostBase) -> Self {
        Self {
            base,
            gfx,
            accel: None,
            extent: vk::Extent2D { width: 1, height: 1 },
            blas: HashMap::new(),
            textures: Vec::new(),
            texture_ids: HashMap::new(),
            sky: None,
            ambient: 1.0,
            quality: RayTracingQuality::High,
            history_colour: Vec::new(),
            history_moments: Vec::new(),
            history_aux: Vec::new(),
            history_camera: Vec::new(),
            frames: 0,
            denoise: false,
            denoise_pool: vk::DescriptorPool::null(),
            denoise_sets: Vec::new(),
            segment_layout: vk::DescriptorSetLayout::null(),
            segment_pipeline_layout: vk::PipelineLayout::null(),
            segment: vk::Pipeline::null(),
            temporal_layout: vk::DescriptorSetLayout::null(),
            atrous_layout: vk::DescriptorSetLayout::null(),
            temporal_pipeline_layout: vk::PipelineLayout::null(),
            atrous_pipeline_layout: vk::PipelineLayout::null(),
            temporal: vk::Pipeline::null(),
            atrous: vk::Pipeline::null(),
            entries: Vec::new(),
            instances: Vec::new(),
            materials: HashMap::new(),
            skinned: HashMap::new(),
            skinned_draws: Vec::new(),
            points: Vec::new(),
            sun: None,
            camera: None,
            slots: Vec::new(),
            pool: vk::DescriptorPool::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            compute_layout: vk::PipelineLayout::null(),
            compute: vk::Pipeline::null(),
            composite: vk::Pipeline::null(),
        }
    }

    /// Sets the quality preset (see `RayTracingQuality`): the sample count of the supersampled pixels, and the
    /// edge sensitivity of the segmentation.
    pub fn set_quality(&mut self, quality: RayTracingQuality) {
        self.quality = quality;
    }

    /// Scales the ambient lighting, to match the rasteriser's `Frame::set_ambient` for the same frame.
    pub fn set_ambient(&mut self, strength: f32) {
        self.ambient = strength.max(0.0);
    }

    /// Sets the sky the rays that miss see (an environment cube map), or none (a flat grey then).
    pub fn set_environment(&mut self, cube: Option<Rc<TexCube>>) {
        self.sky = cube;
    }

    /// Whether this GPU can ray trace (the effect does nothing otherwise).
    pub fn supports(&self) -> bool {
        self.accel.is_some()
    }

    /// Prepares the frame's ray traced scene from the scene graph: the bottom level structures of new
    /// meshes, and the frame's instances, materials and lights. Call every frame, before the frame is
    /// drawn, after the skinning pass has posed the skinned meshes. `posed` gives a skinned instance's
    /// posed vertices for the frame (their device address), or none while it has not been posed.
    /// The effect is on while the scene has ray traced nodes.
    pub fn prepare(&mut self, scene: &SceneGraph, camera: RtCamera, posed: &dyn Fn(&SkinInstance) -> Option<u64>) -> Result<()> {
        if self.accel.is_none() {
            return Ok(());
        }
        self.camera = Some(camera);
        let meshes = scene.raytraced_meshes();
        let skinned = scene.raytraced_skinned();
        if meshes.is_empty() && skinned.is_empty() {
            self.base.enabled = false;
            return Ok(());
        }
        let mut fresh: Vec<Rc<Mesh>> = Vec::new();
        for (mesh, _, _) in &meshes {
            if !self.blas.contains_key(&(Rc::as_ptr(mesh) as usize)) && !fresh.iter().any(|m| Rc::ptr_eq(m, mesh)) {
                fresh.push(mesh.clone());
            }
        }
        for blas in self.build_blas_batch(&fresh)? {
            self.blas.insert(Rc::as_ptr(&blas._mesh) as usize, blas);
        }
        self.entries.clear();
        self.instances.clear();
        self.skinned_draws.clear();
        for (mesh, world, render_type) in &meshes {
            let key = Rc::as_ptr(mesh) as usize;
            let (blas_address, vertices, indices, submeshes) = {
                let blas = &self.blas[&key];
                (blas.address, blas.vertices.address, blas.indices.address, blas.submeshes.clone())
            };
            let first_entry = self.push_entries(mesh, &submeshes, vertices, indices, kind_of(*render_type));
            self.instances.push(instance_for(world, first_entry, blas_address));
        }
        // The skinned meshes: their structures are built over the posed vertices, in `record`.
        for (instance, world, render_type) in &skinned {
            let Some(vertices) = posed(instance) else { continue };
            let mesh = &instance.skinned.mesh;
            let submeshes: Vec<usize> = mesh.submeshes.iter().enumerate().filter(|(_, s)| s.index_count >= 3).map(|(i, _)| i).collect();
            let ranges: Vec<(u32, u32, bool)> = submeshes
                .iter()
                .map(|&i| (mesh.submeshes[i].first_index, mesh.submeshes[i].index_count / 3, mesh.submeshes[i].alpha_mask.is_some()))
                .collect();
            if ranges.is_empty() {
                continue;
            }
            if !self.skinned.contains_key(&instance.id) {
                let index_bytes = unsafe { std::slice::from_raw_parts(mesh.indices.as_ptr() as *const u8, mesh.indices.len() * 4) };
                let usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR | vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER;
                let indices = make_buffer(&self.gfx, "skinned indices", index_bytes, usage, MemoryLocation::CpuToGpu)?;
                let slots = (0..FRAMES_IN_FLIGHT).map(|_| None).collect();
                self.skinned.insert(instance.id, SkinnedGeometry { indices, slots });
            }
            let indices = self.skinned[&instance.id].indices.address;
            let first_entry = self.push_entries(mesh, &submeshes, vertices, indices, kind_of(*render_type));
            self.skinned_draws.push(SkinnedDraw {
                id: instance.id,
                instance: self.instances.len(),
                vertices,
                vertex_count: mesh.vertices.len() as u32,
                indices,
                ranges,
            });
            // Its bottom level address is set in `record`, once its structure for the frame exists.
            self.instances.push(instance_for(world, first_entry, 0));
        }

        // The sun and the point lights.
        let lights = scene.drawn_lights();
        self.sun = lights.iter().find(|l| l.kind == LightKind::Directional).map(|l| (l.position_or_direction, l.color * l.intensity));
        self.points = lights
            .iter()
            // Spot lights are traced as point lights (no cone in the traced pass yet).
            .filter(|l| l.kind.is_local())
            .map(|l| {
                let p = l.position_or_direction;
                PointLight { position: [p.x, p.y, p.z, 1.0], color: [l.color.x, l.color.y, l.color.z, l.intensity], range: [l.range, l.radius, 0.0, 0.0] }
            })
            .collect();
        self.base.enabled = true;
        Ok(())
    }

    /// Appends one entry per submesh of `mesh` (by index), reading the given vertex and index buffers.
    /// Returns the first entry's index.
    fn push_entries(&mut self, mesh: &Rc<Mesh>, submeshes: &[usize], vertices: u64, indices: u64, kind: f32) -> u32 {
        let first_entry = self.entries.len() as u32;
        for &submesh in submeshes {
            let r = self.resolved(mesh, submesh);
            self.entries.push(Entry {
                base_color: r.base_color,
                emissive: r.emissive,
                surface: [r.roughness, r.metallic, r.cutoff, kind],
                vertices,
                indices,
                first: mesh.submeshes[submesh].first_index,
                textures: r.textures,
                pad: 0,
            });
        }
        first_entry
    }

    /// The resolved material of a submesh, from the cache (resolved on first use).
    fn resolved(&mut self, mesh: &Rc<Mesh>, submesh: usize) -> Resolved {
        let key = Rc::as_ptr(mesh) as usize;
        if let Some((_, list)) = self.materials.get(&key) {
            if let Some(resolved) = list[submesh] {
                return resolved;
            }
        }
        let sub = &mesh.submeshes[submesh];
        let material = sub.material();
        let f = material.factors;
        let emitted = f.emissive.map(|c| c * f.emissive_strength);
        let textures = [
            self.texture_for(&material.base_color, true),
            self.texture_for(&material.normal, false),
            self.texture_for(&material.roughness, false),
            self.texture_for(&material.metallic, false),
            self.texture_for(&material.emissive, true),
            self.texture_for(&material.ambient_occlusion, false),
        ];
        let resolved = Resolved {
            base_color: f.base_color,
            emissive: [emitted[0], emitted[1], emitted[2], f.transmission],
            roughness: f.roughness,
            metallic: f.metallic,
            cutoff: alpha_cutoff(sub.alpha_mask),
            textures,
        };
        let entry = self.materials.entry(key).or_insert_with(|| (mesh.clone(), vec![None; mesh.submeshes.len()]));
        entry.1[submesh] = Some(resolved);
        resolved
    }

    /// This frame's skinned structures. Each skinned draw's structure in this frame's slot is refitted
    /// over its posed vertices, or built from scratch when it is new, its vertices moved to another
    /// buffer, or it is due a rebuild (see `REBUILD_EVERY`). Sets each draw's instance address, and
    /// returns the builds that `record` runs in the command buffer before the top level structure.
    fn skinned_structures(&mut self, frame: usize, accel: &khr::acceleration_structure::Device) -> Result<Vec<PendingBuild>> {
        let gfx = self.gfx.clone();
        let draws = std::mem::take(&mut self.skinned_draws);
        let mut builds = Vec::with_capacity(draws.len());
        for draw in &draws {
            let geometries = skinned_geometries(draw);
            let counts: Vec<u32> = draw.ranges.iter().map(|&(_, count, _)| count).collect();
            let sizes = {
                let info = skinned_info(&geometries, vk::BuildAccelerationStructureModeKHR::BUILD, vk::AccelerationStructureKHR::null());
                let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
                unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &counts, &mut sizes) };
                sizes
            };
            let geometry = self.skinned.get_mut(&draw.id).expect("made by prepare");
            let (blas, mode) = match geometry.slots[frame].take() {
                Some(mut blas) if blas.vertices == draw.vertices && blas.age < REBUILD_EVERY => {
                    blas.age += 1;
                    (blas, vk::BuildAccelerationStructureModeKHR::UPDATE)
                }
                previous => {
                    if let Some(old) = previous {
                        unsafe { accel.destroy_acceleration_structure(old.accel, None) };
                        free(&gfx, old.buffer);
                    }
                    (create_skinned_blas(&gfx, accel, sizes.acceleration_structure_size, draw.vertices)?, vk::BuildAccelerationStructureModeKHR::BUILD)
                }
            };
            let scratch_size = sizes.build_scratch_size.max(sizes.update_scratch_size);
            ensure_buffer(&gfx, &mut self.slots[frame].skin_scratch, scratch_size, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS, "skinned scratch")?;
            let scratch = aligned(self.slots[frame].skin_scratch.as_ref().expect("ensured").address);
            self.instances[draw.instance].acceleration_structure_reference = vk::AccelerationStructureReferenceKHR { device_handle: blas.address };
            builds.push(PendingBuild { accel: blas.accel, geometries, counts, mode, scratch });
            geometry.slots[frame] = Some(blas);
        }
        self.skinned_draws = draws;
        Ok(builds)
    }

    /// The texture array index of a material input (loading the texture on first use), or `NONE`.
    fn texture_for(&mut self, source: &MapSource, srgb: bool) -> u32 {
        let MapSource::File(path) = source else { return NONE };
        self.texture(path, srgb)
    }

    fn texture(&mut self, path: &Path, srgb: bool) -> u32 {
        let key = (path.to_path_buf(), srgb);
        if let Some(&index) = self.texture_ids.get(&key) {
            return index;
        }
        if self.textures.len() as u32 >= MAX_TEXTURES {
            return NONE;
        }
        match Tex2D::load_material(&self.gfx, path, srgb) {
            Ok(texture) => {
                self.textures.push(texture);
                let index = (self.textures.len() - 1) as u32;
                self.texture_ids.insert(key, index);
                index
            }
            Err(error) => {
                eprintln!("[raytrace] {error}; the texture is left out");
                self.texture_ids.insert(key, NONE);
                NONE
            }
        }
    }

    /// Builds the bottom level structures of new meshes, all in one submission. Each is built with its
    /// size unknown, then its compacted size is read back, and it is copied into a structure of exactly
    /// that size (a compacted structure is smaller, and traces no slower).
    fn build_blas_batch(&self, meshes: &[Rc<Mesh>]) -> Result<Vec<Blas>> {
        let accel = self.accel.as_ref().expect("checked by the caller");
        let gfx = &self.gfx;
        let device = gfx.device();
        let mut pending = Vec::with_capacity(meshes.len());
        for mesh in meshes {
            let vertex_bytes = unsafe { std::slice::from_raw_parts(mesh.vertices.as_ptr() as *const u8, mesh.vertices.len() * std::mem::size_of::<Vertex>()) };
            let index_bytes = unsafe { std::slice::from_raw_parts(mesh.indices.as_ptr() as *const u8, mesh.indices.len() * 4) };
            let geometry_usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR | vk::BufferUsageFlags::STORAGE_BUFFER;
            let vertices = make_buffer(gfx, "blas vertices", vertex_bytes, geometry_usage | vk::BufferUsageFlags::VERTEX_BUFFER, MemoryLocation::CpuToGpu)?;
            let indices = make_buffer(gfx, "blas indices", index_bytes, geometry_usage | vk::BufferUsageFlags::INDEX_BUFFER, MemoryLocation::CpuToGpu)?;
            let submeshes: Vec<usize> = mesh.submeshes.iter().enumerate().filter(|(_, s)| s.index_count >= 3).map(|(i, _)| i).collect();
            let geometries: Vec<vk::AccelerationStructureGeometryKHR<'static>> = submeshes
                .iter()
                .map(|&i| {
                    let sub = &mesh.submeshes[i];
                    let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                        .vertex_format(vk::Format::R32G32B32_SFLOAT)
                        .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: vertices.address })
                        .vertex_stride(std::mem::size_of::<Vertex>() as u64)
                        .max_vertex(mesh.vertices.len().saturating_sub(1) as u32)
                        .index_type(vk::IndexType::UINT32)
                        .index_data(vk::DeviceOrHostAddressConstKHR { device_address: indices.address + sub.first_index as u64 * 4 });
                    vk::AccelerationStructureGeometryKHR::default()
                        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                        .flags(geometry_flags(sub.alpha_mask.is_some()))
                        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
                })
                .collect();
            let counts: Vec<u32> = submeshes.iter().map(|&i| mesh.submeshes[i].index_count / 3).collect();
            let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
            {
                let info = static_info(&geometries);
                unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &counts, &mut sizes) };
            }
            let buffer = device_only_buffer(gfx, "blas", sizes.acceleration_structure_size, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)?;
            let scratch = device_only_buffer(gfx, "blas scratch", sizes.build_scratch_size, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)?;
            let handle = unsafe {
                accel.create_acceleration_structure(&vk::AccelerationStructureCreateInfoKHR::default().buffer(buffer.buffer).size(sizes.acceleration_structure_size).ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL), None)?
            };
            pending.push(PendingBlas { mesh: mesh.clone(), submeshes, counts, geometries, vertices, indices, buffer, handle, scratch });
        }
        if pending.is_empty() {
            return Ok(Vec::new());
        }

        // The builds, and the compacted sizes they report, in one submission.
        let query_count = pending.len() as u32;
        let pool = unsafe {
            device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR).query_count(query_count), None)?
        };
        gfx.immediate_submit(|_, cmd| unsafe {
            for p in &pending {
                let info = static_info(&p.geometries).dst_acceleration_structure(p.handle).scratch_data(vk::DeviceOrHostAddressKHR { device_address: aligned(p.scratch.address) });
                let ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR> = p.counts.iter().map(|&c| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(c)).collect();
                let range_slices: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&ranges];
                accel.cmd_build_acceleration_structures(cmd, &[info], &range_slices);
            }
            let built = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&built));
            device.cmd_reset_query_pool(cmd, pool, 0, query_count);
            let handles: Vec<vk::AccelerationStructureKHR> = pending.iter().map(|p| p.handle).collect();
            accel.cmd_write_acceleration_structures_properties(cmd, &handles, vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, pool, 0);
        })?;
        let mut sizes = vec![0u64; pending.len()];
        unsafe { device.get_query_pool_results(pool, 0, &mut sizes, vk::QueryResultFlags::WAIT | vk::QueryResultFlags::TYPE_64)? };
        unsafe { device.destroy_query_pool(pool, None) };

        // The compact structures, filled by copies in a second submission.
        let mut compact = Vec::with_capacity(pending.len());
        for &size in &sizes {
            let buffer = device_only_buffer(gfx, "blas", size, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)?;
            let handle = unsafe {
                accel.create_acceleration_structure(&vk::AccelerationStructureCreateInfoKHR::default().buffer(buffer.buffer).size(size).ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL), None)?
            };
            let address = unsafe { accel.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle)) };
            compact.push((buffer, handle, address));
        }
        gfx.immediate_submit(|_, cmd| unsafe {
            for (p, (_, handle, _)) in pending.iter().zip(&compact) {
                let info = vk::CopyAccelerationStructureInfoKHR::default().src(p.handle).dst(*handle).mode(vk::CopyAccelerationStructureModeKHR::COMPACT);
                accel.cmd_copy_acceleration_structure(cmd, &info);
            }
        })?;

        // The built structures and their scratch are no longer needed: the compact ones replace them.
        let mut out = Vec::with_capacity(pending.len());
        for (p, (buffer, handle, address)) in pending.into_iter().zip(compact) {
            unsafe { accel.destroy_acceleration_structure(p.handle, None) };
            free(gfx, p.buffer);
            free(gfx, p.scratch);
            out.push(Blas { buffer, accel: handle, address, submeshes: p.submeshes, _mesh: p.mesh, vertices: p.vertices, indices: p.indices });
        }
        Ok(out)
    }

    /// Creates the per-frame output images (at the picture's size).
    fn create_targets(&mut self, extent: vk::Extent2D) -> Result<()> {
        for slot in &mut self.slots {
            for image in [
                std::mem::replace(&mut slot.colour, Image::null()),
                std::mem::replace(&mut slot.reflect, Image::null()),
                std::mem::replace(&mut slot.aux, Image::null()),
                std::mem::replace(&mut slot.temp, Image::null()),
                std::mem::replace(&mut slot.filtered, Image::null()),
                std::mem::replace(&mut slot.flagged, Image::null()),
                std::mem::replace(&mut slot.coverage, Image::null()),
            ] {
                destroy_image(&self.gfx, image);
            }
            slot.colour = create_image(&self.gfx, extent, "ray traced colour")?;
            slot.reflect = create_image(&self.gfx, extent, "ray traced reflection")?;
            slot.aux = create_image_as(&self.gfx, extent, POSITION_FORMAT, "ray traced position")?;
            slot.temp = create_image(&self.gfx, extent, "denoised (temporal)")?;
            slot.filtered = create_image(&self.gfx, extent, "denoised")?;
            slot.flagged = create_image_as(&self.gfx, extent, vk::Format::R16_SFLOAT, "ray traced flagged pixels")?;
            slot.coverage = create_image_as(&self.gfx, extent, vk::Format::R16_SFLOAT, "ray traced coverage")?;
        }
        // The history starts again: its images hold nothing, and no frame reads them until it is written.
        for image in self.history_colour.drain(..).chain(self.history_moments.drain(..)).chain(self.history_aux.drain(..)) {
            destroy_image(&self.gfx, image);
        }
        for _ in 0..HISTORY_SLOTS {
            self.history_colour.push(create_image(&self.gfx, extent, "denoise history colour")?);
            self.history_moments.push(create_image(&self.gfx, extent, "denoise history moments")?);
            self.history_aux.push(create_image_as(&self.gfx, extent, POSITION_FORMAT, "denoise history position")?);
        }
        self.history_camera = vec![Mat4::IDENTITY; HISTORY_SLOTS];
        self.frames = 0;
        self.extent = extent;
        Ok(())
    }
}

impl Image {
    fn null() -> Self {
        Self { image: vk::Image::null(), view: vk::ImageView::null(), allocation: None }
    }
}

impl PostProcess for RayTracing {
    fn base(&self) -> &PostBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PostBase {
        &mut self.base
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn resize(&mut self, _gfx: &Graphics, extent: vk::Extent2D) -> Result<()> {
        if self.accel.is_some() {
            self.create_targets(extent)?;
        }
        Ok(())
    }

    fn record(&mut self, cx: &PostContext, src: vk::ImageView, dst: &PostImage, frame: usize, scene: &SceneInputs) -> Result<()> {
        let Some(camera) = self.camera else { return Ok(()) };
        if self.instances.is_empty() {
            return Ok(());
        }
        let gfx = self.gfx.clone();
        let accel = self.accel.clone().expect("the effect is on only when ray tracing works");

        // The skinned structures for this frame (their addresses go into the instances).
        let skinned_builds = self.skinned_structures(frame, &accel)?;

        // This frame's buffers, grown when needed. The frame's slot is free: the renderer waited for it.
        let instance_bytes = as_bytes(&self.instances);
        let entry_bytes = as_bytes(&self.entries);
        let placeholder = [PointLight::default()];
        let light_bytes = if self.points.is_empty() { as_bytes(&placeholder) } else { as_bytes(&self.points) };
        let slot = &mut self.slots[frame];
        ensure_buffer(&gfx, &mut slot.instances, instance_bytes.len() as u64, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS, "tlas instances")?;
        ensure_buffer(&gfx, &mut slot.entries, entry_bytes.len() as u64, vk::BufferUsageFlags::STORAGE_BUFFER, "ray traced materials")?;
        ensure_buffer(&gfx, &mut slot.lights, light_bytes.len() as u64, vk::BufferUsageFlags::STORAGE_BUFFER, "ray traced lights")?;
        write_buffer(slot.instances.as_mut().expect("ensured"), instance_bytes)?;
        write_buffer(slot.entries.as_mut().expect("ensured"), entry_bytes)?;
        write_buffer(slot.lights.as_mut().expect("ensured"), light_bytes)?;
        let instances_address = slot.instances.as_ref().expect("ensured").address;

        // The top level structure: rebuilt when the instance count changed, updated in place otherwise.
        let count = self.instances.len() as u32;
        let geometry = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: vk::AccelerationStructureGeometryInstancesDataKHR::default().array_of_pointers(false).data(vk::DeviceOrHostAddressConstKHR { device_address: instances_address }),
            });
        let geometries = [geometry];
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE)
            .geometries(&geometries);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &[count], &mut sizes) };
        let scratch_size = sizes.build_scratch_size.max(sizes.update_scratch_size);
        let reuse = matches!(&slot.tlas, Some(tlas) if tlas.count == count && tlas.buffer.size >= sizes.acceleration_structure_size);
        if !reuse {
            // A new structure (the old one is free: its frame was waited for).
            if let Some(old) = slot.tlas.take() {
                unsafe { accel.destroy_acceleration_structure(old.accel, None) };
                free(&gfx, old.buffer);
            }
            let buffer = device_only_buffer(&gfx, "tlas", sizes.acceleration_structure_size, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)?;
            let handle = unsafe {
                accel.create_acceleration_structure(&vk::AccelerationStructureCreateInfoKHR::default().buffer(buffer.buffer).size(sizes.acceleration_structure_size).ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL), None)?
            };
            slot.tlas = Some(Tlas { accel: handle, buffer, count });
        }
        ensure_buffer(&gfx, &mut slot.scratch, scratch_size, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS, "tlas scratch")?;
        let scratch_address = aligned(slot.scratch.as_ref().expect("ensured").address);
        let tlas = slot.tlas.as_mut().expect("made above");
        tlas.count = count;
        let handle = tlas.accel;
        let mode = if reuse { vk::BuildAccelerationStructureModeKHR::UPDATE } else { vk::BuildAccelerationStructureModeKHR::BUILD };
        let build = info
            .mode(mode)
            .src_acceleration_structure(if reuse { handle } else { vk::AccelerationStructureKHR::null() })
            .dst_acceleration_structure(handle)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_address });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];
        let range_slices: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&range];

        // The descriptors of this frame.
        let entries_info = [vk::DescriptorBufferInfo::default().buffer(slot.entries.as_ref().expect("ensured").buffer).offset(0).range(vk::WHOLE_SIZE)];
        let lights_info = [vk::DescriptorBufferInfo::default().buffer(slot.lights.as_ref().expect("ensured").buffer).offset(0).range(vk::WHOLE_SIZE)];
        let colour_info = [vk::DescriptorImageInfo::default().image_view(slot.colour.view).image_layout(vk::ImageLayout::GENERAL)];
        let reflect_info = [vk::DescriptorImageInfo::default().image_view(slot.reflect.view).image_layout(vk::ImageLayout::GENERAL)];
        let aux_info = [vk::DescriptorImageInfo::default().image_view(slot.aux.view).image_layout(vk::ImageLayout::GENERAL)];
        let flagged_info = [vk::DescriptorImageInfo::default().image_view(slot.flagged.view).image_layout(vk::ImageLayout::GENERAL)];
        let structures = [handle];
        let mut as_info = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&structures);
        let sky_info: Vec<vk::DescriptorImageInfo> = self
            .sky
            .as_ref()
            .map(|cube| vec![vk::DescriptorImageInfo::default().sampler(cube.sampler()).image_view(cube.view()).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)])
            .unwrap_or_default();
        let texture_infos: Vec<vk::DescriptorImageInfo> = self
            .textures
            .iter()
            .map(|t| vk::DescriptorImageInfo::default().sampler(t.sampler()).image_view(t.view()).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL))
            .collect();
        let set = slot.set;
        let mut writes = vec![
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_count(1).descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR).push_next(&mut as_info),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&colour_info),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&reflect_info),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&entries_info),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(4).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&lights_info),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(7).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&aux_info),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(8).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&flagged_info),
        ];
        if !texture_infos.is_empty() {
            writes.push(vk::WriteDescriptorSet::default().dst_set(set).dst_binding(5).dst_array_element(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&texture_infos));
        }
        if !sky_info.is_empty() {
            writes.push(vk::WriteDescriptorSet::default().dst_set(set).dst_binding(6).dst_array_element(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&sky_info));
        }
        // The descriptors only change when what they point at does: the structures, the buffers, the
        // images, the texture list and the sky. Rewriting them every frame is wasted host work.
        let signature: [u64; 9] = [
            handle.as_raw(),
            slot.entries.as_ref().expect("ensured").buffer.as_raw(),
            slot.lights.as_ref().expect("ensured").buffer.as_raw(),
            slot.colour.view.as_raw(),
            slot.reflect.view.as_raw(),
            slot.aux.view.as_raw(),
            slot.flagged.view.as_raw(),
            self.textures.len() as u64,
            self.sky.as_ref().map_or(0, |cube| cube.view().as_raw()),
        ];
        if slot.bound != Some(signature) {
            unsafe { gfx.device().update_descriptor_sets(&writes, &[]) };
            slot.bound = Some(signature);
        }

        let (sun_dir, sun_colour) = match self.sun {
            Some((d, c)) => (d.normalize_or_zero(), c),
            None => (Vec3::Z, Vec3::ZERO),
        };
        let push = TracePush {
            inv_view_proj: camera.view_proj.inverse().to_cols_array(),
            camera: [camera.position.x, camera.position.y, camera.position.z, 0.0],
            forward: [camera.forward.x, camera.forward.y, camera.forward.z, self.quality.sparse_samples() as f32],
            sun: [sun_dir.x, sun_dir.y, sun_dir.z, if self.sun.is_some() { 1.0 } else { 0.0 }],
            sun_color: [sun_colour.x, sun_colour.y, sun_colour.z, 1.0],
            sky: [0.0, 0.0, 0.0, self.points.len() as f32],
            // dims.w: the frame (the soft shadows draw new samples each frame; see raytrace.comp), // dims.z: 1 when a sky is set (the misses then see it; otherwise they see the constant ambient).
            dims: [self.extent.width, self.extent.height, u32::from(self.sky.is_some()), self.frames],
            // env.x: the sky's highest mip (the rough reflections and the irradiance read it); env.y: ambient strength.
            env: [self.sky.as_ref().map_or(0.0, |c| c.mip_levels().saturating_sub(1) as f32), self.ambient, SUN_SHADOW_RADIUS, 0.0],
        };
        let groups_x = self.extent.width.div_ceil(8);
        let groups_y = self.extent.height.div_ceil(8);
        let (compute, compute_layout) = (self.compute, self.compute_layout);
        let (colour_image, colour_view) = (slot.colour.image, slot.colour.view);
        let aux_image = slot.aux.image;
        let flagged_image = slot.flagged.image;
        let (reflect_image, reflect_view) = (slot.reflect.image, slot.reflect.view);
        cx.compute(|cmd, device| unsafe {
            // The host's writes (the instances, materials, lights) are read by the build and the trace.
            let host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::HOST)
                .src_access_mask(vk::AccessFlags2::HOST_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR | vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
            // The skinned structures: the skinning pass wrote the posed vertices they are built over.
            if !skinned_builds.is_empty() {
                let posed = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ)];
                device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&posed));
                for build in &skinned_builds {
                    let source = if build.mode == vk::BuildAccelerationStructureModeKHR::UPDATE { build.accel } else { vk::AccelerationStructureKHR::null() };
                    let info = skinned_info(&build.geometries, build.mode, source)
                        .dst_acceleration_structure(build.accel)
                        .scratch_data(vk::DeviceOrHostAddressKHR { device_address: build.scratch });
                    let ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR> =
                        build.counts.iter().map(|&c| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(c)).collect();
                    let range_slices: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&ranges];
                    accel.cmd_build_acceleration_structures(cmd, &[info], &range_slices);
                    // Each build waits for the one before it: they share the scratch memory.
                    let between = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                        .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
                        .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                        .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)];
                    device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&between));
                }
            }
            accel.cmd_build_acceleration_structures(cmd, &[build], &range_slices);
            // The trace reads the structure next.
            let built = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::SHADER_STORAGE_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&built));
            for image in [colour_image, reflect_image, aux_image, flagged_image] {
                transition(device, cmd, image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL, vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE);
            }
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, compute);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, compute_layout, 0, &[set], &[]);
            let bytes = std::slice::from_raw_parts(&push as *const TracePush as *const u8, std::mem::size_of::<TracePush>());
            device.cmd_push_constants(cmd, compute_layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            device.cmd_dispatch(cmd, groups_x, groups_y, 1);
            // The pictures stay writable: the sparse pass and the denoiser read and write them (see `denoise_frame`).
        });

        // The denoiser: the temporal stage blends the picture into the history, and the spatial stage filters it.
        // Its history is a ring: this frame writes slot `w`, and reads slot `r`, written two frames ago.
        let use_denoised = self.denoise && self.history_colour.len() == HISTORY_SLOTS;
        if use_denoised {
            let valid = self.frames >= 2;
            let w = (self.frames as usize) % HISTORY_SLOTS;
            let r = (self.frames as usize + 2) % HISTORY_SLOTS;
            self.history_camera[w] = camera.view_proj;
            let prev = if valid { self.history_camera[r] } else { Mat4::IDENTITY };
            self.denoise_frame(cx, frame, prev, valid, w, r, push);
        } else {
            // The picture is shown as the trace wrote it: it becomes readable for the composite.
            let picture = self.slots[frame].colour.image;
            let reflect_picture = self.slots[frame].reflect.image;
            cx.compute(|cmd, device| unsafe {
                for image in [picture, reflect_picture] {
                    transition(device, cmd, image, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE, vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ);
                }
            });
        }
        self.frames = self.frames.saturating_add(1);
        let shown = if use_denoised { self.slots[frame].filtered.view } else { colour_view };
        // The coverage: the denoised one, or (without the denoiser) this frame's, which the reflection image holds.
        let coverage_view = if use_denoised { self.slots[frame].coverage.view } else { reflect_view };

        // The composite: the rasterised picture with the traced surfaces.
        let mut push_composite = PostPush::for_target(dst.extent(), [0.0; 4], [0.0; 3]);
        push_composite.tint = [camera.near, camera.far, if std::env::var("RT_DEBUG_VIEW").is_ok() { 1.0 } else { 0.0 }, 0.0];
        cx.begin(dst);
        cx.draw(self.composite, &[src, shown, reflect_view, scene.scene_depth, coverage_view], push_composite)?;
        cx.end(dst);
        Ok(())
    }

    fn destroy(&mut self, gfx: &Graphics) {
        let device = gfx.device();
        unsafe {
            let _ = device.device_wait_idle();
            if self.compute != vk::Pipeline::null() {
                device.destroy_pipeline(self.compute, None);
                device.destroy_pipeline(self.composite, None);
                device.destroy_pipeline_layout(self.compute_layout, None);
                device.destroy_descriptor_pool(self.pool, None);
                device.destroy_descriptor_set_layout(self.set_layout, None);
            }
        }
        for slot in self.slots.drain(..) {
            if let Some(tlas) = slot.tlas {
                if let Some(accel) = &self.accel {
                    unsafe { accel.destroy_acceleration_structure(tlas.accel, None) };
                }
                free(gfx, tlas.buffer);
            }
            for buffer in [slot.instances, slot.entries, slot.lights, slot.scratch, slot.skin_scratch].into_iter().flatten() {
                free(gfx, buffer);
            }
            destroy_image(gfx, slot.colour);
            destroy_image(gfx, slot.reflect);
            destroy_image(gfx, slot.aux);
            destroy_image(gfx, slot.temp);
            destroy_image(gfx, slot.filtered);
            destroy_image(gfx, slot.flagged);
            destroy_image(gfx, slot.coverage);
        }
        for image in self.history_colour.drain(..).chain(self.history_moments.drain(..)).chain(self.history_aux.drain(..)) {
            destroy_image(gfx, image);
        }
        if self.temporal != vk::Pipeline::null() {
            unsafe {
                device.destroy_pipeline(self.temporal, None);
                device.destroy_pipeline(self.atrous, None);
                device.destroy_pipeline(self.segment, None);
                device.destroy_pipeline_layout(self.segment_pipeline_layout, None);
                device.destroy_descriptor_set_layout(self.segment_layout, None);
                device.destroy_pipeline_layout(self.temporal_pipeline_layout, None);
                device.destroy_pipeline_layout(self.atrous_pipeline_layout, None);
                device.destroy_descriptor_pool(self.denoise_pool, None);
                device.destroy_descriptor_set_layout(self.temporal_layout, None);
                device.destroy_descriptor_set_layout(self.atrous_layout, None);
            }
        }
        for (_, blas) in self.blas.drain() {
            if let Some(accel) = &self.accel {
                unsafe { accel.destroy_acceleration_structure(blas.accel, None) };
            }
            free(gfx, blas.buffer);
            free(gfx, blas.vertices);
            free(gfx, blas.indices);
        }
        for (_, geometry) in self.skinned.drain() {
            for blas in geometry.slots.into_iter().flatten() {
                if let Some(accel) = &self.accel {
                    unsafe { accel.destroy_acceleration_structure(blas.accel, None) };
                }
                free(gfx, blas.buffer);
            }
            free(gfx, geometry.indices);
        }
        self.textures.clear();
    }
}

/// The format of the world positions the denoiser keeps (full precision: a position is read back to test a
/// surface's identity).
const POSITION_FORMAT: vk::Format = vk::Format::R32G32B32A32_SFLOAT;

/// A compute pipeline running `spv` with `layout`.
fn compute_pipeline(device: &ash::Device, spv: &[u8], layout: vk::PipelineLayout) -> Result<vk::Pipeline> {
    let info = vk::ShaderModuleCreateInfo { code_size: spv.len(), p_code: spv.as_ptr().cast(), ..Default::default() };
    let module = unsafe { device.create_shader_module(&info, None)? };
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    let infos = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
    let pipeline = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &infos, None).map_err(|(_, e)| format!("denoiser pipeline: {e:?}"))?[0] };
    unsafe { device.destroy_shader_module(module, None) };
    Ok(pipeline)
}

/// A storage image's descriptor, in the general layout the denoiser uses.
fn storage_info(view: vk::ImageView) -> vk::DescriptorImageInfo {
    vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)
}

/// The write of one storage image into `binding` of `set`.
fn storage_write(set: vk::DescriptorSet, binding: u32, info: &[vk::DescriptorImageInfo]) -> vk::WriteDescriptorSet<'_> {
    vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(info)
}

/// A submesh's alpha cutoff as the shader reads it: the rasteriser's mask cutoff (alpha_mask_push: the
/// stored value over 1000), or -1 when the submesh is not an alpha mask.
fn alpha_cutoff(alpha_mask: Option<u16>) -> f32 {
    alpha_mask.map_or(-1.0, |cutoff| cutoff as f32 / 1000.0)
}

/// The build description of a static mesh's structure: built once, compacted afterwards.
fn static_info<'a>(geometries: &'a [vk::AccelerationStructureGeometryKHR<'a>]) -> vk::AccelerationStructureBuildGeometryInfoKHR<'a> {
    vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(geometries)
}

/// The geometry flags of a submesh: opaque unless it is an alpha mask, whose candidate hits the shader
/// tests (see `alpha_passes` in raytrace.comp).
fn geometry_flags(masked: bool) -> vk::GeometryFlagsKHR {
    if masked { vk::GeometryFlagsKHR::empty() } else { vk::GeometryFlagsKHR::OPAQUE }
}

/// The kind of a drawn node: 1 for a Raytraced node (shaded by the tracer), 2 for a RasterizerRT node.
fn kind_of(render_type: RenderType) -> f32 {
    if render_type == RenderType::Raytraced { 1.0 } else { 2.0 }
}

/// A top level instance of `world`, whose bottom level structure is at `address` and whose entries
/// start at `first_entry`.
fn instance_for(world: &Mat4, first_entry: u32, address: u64) -> vk::AccelerationStructureInstanceKHR {
    let m = world.to_cols_array_2d();
    vk::AccelerationStructureInstanceKHR {
        transform: vk::TransformMatrixKHR {
            matrix: [m[0][0], m[1][0], m[2][0], m[3][0], m[0][1], m[1][1], m[2][1], m[3][1], m[0][2], m[1][2], m[2][2], m[3][2]],
        },
        instance_custom_index_and_mask: vk::Packed24_8::new(first_entry, 0xFF),
        instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, 0),
        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: address },
    }
}

/// One triangle geometry per submesh of a skinned draw, over its posed vertices.
fn skinned_geometries(draw: &SkinnedDraw) -> Vec<vk::AccelerationStructureGeometryKHR<'static>> {
    draw.ranges
        .iter()
        .map(|&(first, _, masked)| {
            let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(vk::Format::R32G32B32_SFLOAT)
                .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: draw.vertices })
                .vertex_stride(std::mem::size_of::<Vertex>() as u64)
                .max_vertex(draw.vertex_count.saturating_sub(1))
                .index_type(vk::IndexType::UINT32)
                .index_data(vk::DeviceOrHostAddressConstKHR { device_address: draw.indices + first as u64 * 4 });
            vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                .flags(geometry_flags(masked))
                .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
        })
        .collect()
}

/// The build description of a skinned structure: refittable, so it can be updated in place.
fn skinned_info<'a>(
    geometries: &'a [vk::AccelerationStructureGeometryKHR<'a>],
    mode: vk::BuildAccelerationStructureModeKHR,
    source: vk::AccelerationStructureKHR,
) -> vk::AccelerationStructureBuildGeometryInfoKHR<'a> {
    vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE)
        .mode(mode)
        .src_acceleration_structure(source)
        .geometries(geometries)
}

/// A skinned structure's storage (not yet built), with its handle and device address.
fn create_skinned_blas(gfx: &Graphics, accel: &khr::acceleration_structure::Device, size: u64, vertices: u64) -> Result<SkinnedBlas> {
    let buffer = device_only_buffer(gfx, "skinned blas", size, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)?;
    let handle = unsafe {
        accel.create_acceleration_structure(&vk::AccelerationStructureCreateInfoKHR::default().buffer(buffer.buffer).size(size).ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL), None)?
    };
    let address = unsafe { accel.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle)) };
    Ok(SkinnedBlas { buffer, accel: handle, address, vertices, age: 0 })
}

fn layout_binding(binding: u32, ty: vk::DescriptorType, count: u32) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_type(ty).descriptor_count(count).stage_flags(vk::ShaderStageFlags::COMPUTE)
}

fn as_bytes<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: the callers pass repr(C) data that the shaders read as written.
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, std::mem::size_of_val(values)) }
}

/// The alignment of an acceleration structure's scratch memory.
const SCRATCH_ALIGN: u64 = 256;

/// `address` rounded up to the scratch alignment (the buffers have room for it: see `device_only_buffer`).
fn aligned(address: u64) -> u64 {
    address.next_multiple_of(SCRATCH_ALIGN)
}

/// Grows a host-visible buffer to hold `needed` bytes (kept across frames, grown by half again).
fn ensure_buffer(gfx: &Graphics, slot: &mut Option<Buffer>, needed: u64, usage: vk::BufferUsageFlags, name: &str) -> Result<()> {
    if slot.as_ref().is_some_and(|b| b.size >= needed) {
        return Ok(());
    }
    if let Some(old) = slot.take() {
        free(gfx, old);
    }
    let size = needed.max(256) + needed / 2;
    *slot = Some(create_buffer(gfx, name, size, usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS, MemoryLocation::CpuToGpu)?);
    Ok(())
}

/// Copies `bytes` into a host-visible buffer.
fn write_buffer(buffer: &mut Buffer, bytes: &[u8]) -> Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    buffer.allocation.as_mut().and_then(|a| a.mapped_slice_mut()).ok_or("buffer memory is not host-visible")?[..bytes.len()].copy_from_slice(bytes);
    Ok(())
}

/// A host-visible buffer holding `bytes`, with its device address (for the geometry built once).
fn make_buffer(gfx: &Graphics, name: &str, bytes: &[u8], usage: vk::BufferUsageFlags, location: MemoryLocation) -> Result<Buffer> {
    let mut buffer = create_buffer(gfx, name, bytes.len() as u64, usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS, location)?;
    write_buffer(&mut buffer, bytes)?;
    Ok(buffer)
}

fn create_buffer(gfx: &Graphics, name: &str, size: u64, usage: vk::BufferUsageFlags, location: MemoryLocation) -> Result<Buffer> {
    let device = gfx.device();
    let size = size.max(16);
    let buffer = unsafe { device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE), None)? };
    // Acceleration structure inputs need their addresses aligned: the allocator places the memory at a
    // multiple of this alignment.
    let mut reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    reqs.alignment = reqs.alignment.max(SCRATCH_ALIGN);
    let allocation = gfx.allocate(name, reqs, location, true)?;
    unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())? };
    let address = unsafe { device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
    Ok(Buffer { buffer, allocation: Some(allocation), address, size })
}

/// A device-only buffer (acceleration structures and their scratch), with room for the scratch alignment.
fn device_only_buffer(gfx: &Graphics, name: &str, size: vk::DeviceSize, usage: vk::BufferUsageFlags) -> Result<Buffer> {
    let device = gfx.device();
    let size = size.max(256) + SCRATCH_ALIGN;
    let buffer = unsafe { device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE), None)? };
    let mut reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    reqs.alignment = reqs.alignment.max(SCRATCH_ALIGN);
    let allocation = gfx.allocate(name, reqs, MemoryLocation::GpuOnly, true)?;
    unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())? };
    let address = unsafe { device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
    Ok(Buffer { buffer, allocation: Some(allocation), address, size })
}

fn free(gfx: &Graphics, mut buffer: Buffer) {
    unsafe { gfx.device().destroy_buffer(buffer.buffer, None) };
    if let Some(allocation) = buffer.allocation.take() {
        gfx.free(allocation);
    }
}

fn create_image(gfx: &Graphics, extent: vk::Extent2D, name: &str) -> Result<Image> {
    create_image_as(gfx, extent, HDR_FORMAT, name)
}

/// A storage image of `format` at `extent` (see `create_image`).
fn create_image_as(gfx: &Graphics, extent: vk::Extent2D, format: vk::Format, name: &str) -> Result<Image> {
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
                .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED)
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
            &vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            }),
            None,
        )?
    };
    Ok(Image { image, view, allocation: Some(allocation) })
}

fn destroy_image(gfx: &Graphics, mut image: Image) {
    if image.view != vk::ImageView::null() {
        unsafe {
            gfx.device().destroy_image_view(image.view, None);
            gfx.device().destroy_image(image.image, None);
        }
    }
    if let Some(allocation) = image.allocation.take() {
        gfx.free(allocation);
    }
}

/// A layout transition of one colour image, with its synchronisation.
#[allow(clippy::too_many_arguments)]
unsafe fn transition(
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
    let barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old)
        .new_layout(new)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 })];
    let dependency = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader reads each entry at 96-byte strides (see `Entry` in raytrace.comp).
    #[test]
    fn entries_are_96_bytes_as_the_shader_reads_them() {
        assert_eq!(std::mem::size_of::<Entry>(), 96);
    }

    /// The shader reads each light at 48-byte strides: position, colour, and range (with the radius in y).
    #[test]
    fn point_lights_are_48_bytes_as_the_shader_reads_them() {
        assert_eq!(std::mem::size_of::<PointLight>(), 48);
    }

    #[test]
    fn alpha_cutoff_is_the_rasterisers_mask_scale() {
        assert_eq!(alpha_cutoff(None), -1.0);
        assert_eq!(alpha_cutoff(Some(500)), 0.5);
        assert_eq!(alpha_cutoff(Some(0)), 0.0);
    }

    #[test]
    fn only_masked_geometry_is_non_opaque() {
        assert_eq!(geometry_flags(false), vk::GeometryFlagsKHR::OPAQUE);
        assert_eq!(geometry_flags(true), vk::GeometryFlagsKHR::empty());
    }
}

impl RayTracing {
    /// The frame's denoising, in order: the segmentation (ATAA) flags the pixels that temporal antialiasing would get
    /// wrong; the sparse pass (the primary trace again, for flagged pixels only) supersamples them; the temporal stage
    /// blends the picture into the history ring's slot `w`, reprojected with the camera `prev` from slot `r` (built
    /// two frames ago; `valid` once there is one), and restarts the flagged pixels' history; the spatial stage filters
    /// the result twice into the frame's output. `trace` is the primary pass's push: the sparse pass runs with it.
    fn denoise_frame(&mut self, cx: &PostContext, frame: usize, prev: Mat4, valid: bool, w: usize, r: usize, trace: TracePush) {
        let size = self.extent;
        let groups = (size.width.div_ceil(8), size.height.div_ceil(8));
        let slot = &self.slots[frame];
        let sets = self.denoise_sets[frame];
        let hist_colour_r = self.history_colour[r].view;
        let hist_moments_r = self.history_moments[r].view;
        let hist_aux_r = self.history_aux[r].view;
        let out_colour_w = self.history_colour[w].view;
        let out_moments_w = self.history_moments[w].view;
        let out_aux_w = self.history_aux[w].view;
        let temporal_infos = [
            storage_info(slot.colour.view),
            storage_info(slot.aux.view),
            storage_info(hist_colour_r),
            storage_info(hist_moments_r),
            storage_info(hist_aux_r),
            storage_info(out_colour_w),
            storage_info(out_moments_w),
            storage_info(out_aux_w),
            storage_info(slot.flagged.view),
            storage_info(slot.reflect.view),
            storage_info(slot.coverage.view),
        ];
        let segment_infos = [
            storage_info(slot.colour.view),
            storage_info(slot.aux.view),
            storage_info(hist_colour_r),
            storage_info(hist_moments_r),
            storage_info(hist_aux_r),
            storage_info(slot.flagged.view),
        ];
        let atrous_first = [
            storage_info(out_colour_w),
            storage_info(out_moments_w),
            storage_info(out_aux_w),
            storage_info(slot.colour.view),
            storage_info(slot.temp.view),
        ];
        let atrous_second = [
            storage_info(slot.temp.view),
            storage_info(out_moments_w),
            storage_info(out_aux_w),
            storage_info(slot.colour.view),
            storage_info(slot.filtered.view),
        ];
        let mut writes = Vec::with_capacity(27);
        for (binding, info) in temporal_infos.iter().enumerate() {
            writes.push(storage_write(sets[0], binding as u32, std::slice::from_ref(info)));
        }
        for (binding, info) in atrous_first.iter().enumerate() {
            writes.push(storage_write(sets[1], binding as u32, std::slice::from_ref(info)));
        }
        for (binding, info) in atrous_second.iter().enumerate() {
            writes.push(storage_write(sets[2], binding as u32, std::slice::from_ref(info)));
        }
        for (binding, info) in segment_infos.iter().enumerate() {
            writes.push(storage_write(sets[3], binding as u32, std::slice::from_ref(info)));
        }
        unsafe { self.gfx.device().update_descriptor_sets(&writes, &[]) };

        let temporal_push = DenoiseTemporalPush {
            prev_view_proj: prev.to_cols_array(),
            dims: [size.width, size.height, u32::from(valid), u32::from(self.quality.aggressive_edges())],
        };
        let samples = self.quality.sparse_samples();
        let first_push = AtrousPush { dims: [size.width, size.height, 0, 0], params: [1.0, DENOISE_COLOUR_EDGE, DENOISE_POSITION_EDGE, 0.0] };
        let second_push = AtrousPush { dims: [size.width, size.height, 0, 0], params: [2.0, DENOISE_COLOUR_EDGE, DENOISE_POSITION_EDGE, 0.0] };
        // The sparse pass: the primary trace, for the flagged pixels (the push's fourth component selects it).
        let sparse_push = TracePush { env: [trace.env[0], trace.env[1], trace.env[2], 1.0], ..trace };
        let (temporal, atrous, segment, trace_pipeline) = (self.temporal, self.atrous, self.segment, self.compute);
        let (temporal_layout, atrous_layout) = (self.temporal_pipeline_layout, self.atrous_pipeline_layout);
        let (segment_layout, trace_layout) = (self.segment_pipeline_layout, self.compute_layout);
        let trace_set = slot.set;
        let history_written = [self.history_colour[w].image, self.history_moments[w].image, self.history_aux[w].image];
        // Without a history, the slot read is not written yet: the stages still bind it, so it is made general here
        // (its contents are not read).
        let history_unread = if valid { Vec::new() } else { vec![self.history_colour[r].image, self.history_moments[r].image, self.history_aux[r].image] };
        let (temp, filtered) = (slot.temp.image, slot.filtered.image);
        let coverage = slot.coverage.image;
        let reflect = slot.reflect.image;

        // 1. The segmentation (it reads the history, so the history is made general first).
        cx.compute(|cmd, device| unsafe {
            for image in history_written.into_iter().chain(history_unread) {
                transition(device, cmd, image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL, vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE);
            }
            let traced = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&traced));
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, segment);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, segment_layout, 0, &[sets[3]], &[]);
            device.cmd_push_constants(cmd, segment_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(std::slice::from_ref(&temporal_push)));
            device.cmd_dispatch(cmd, groups.0, groups.1, 1);
        });

        // 2. The sparse pass: the flagged pixels take their extra samples (the other pixels are left as they are).
        //    The Low preset has none.
        if samples > 0 {
        cx.compute(|cmd, device| unsafe {
            let flagged_done = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&flagged_done));
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, trace_pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, trace_layout, 0, &[trace_set], &[]);
            device.cmd_push_constants(cmd, trace_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(std::slice::from_ref(&sparse_push)));
            device.cmd_dispatch(cmd, groups.0, groups.1, 1);
        });
        }

        // 3. The temporal stage, the spatial stage, and the composite's inputs made readable.
        cx.compute(|cmd, device| unsafe {
            let sparse_done = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&sparse_done));
            for image in [temp, filtered, coverage] {
                transition(device, cmd, image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL, vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE);
            }
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, temporal);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, temporal_layout, 0, &[sets[0]], &[]);
            device.cmd_push_constants(cmd, temporal_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(std::slice::from_ref(&temporal_push)));
            device.cmd_dispatch(cmd, groups.0, groups.1, 1);
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&sparse_done));

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, atrous);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, atrous_layout, 0, &[sets[1]], &[]);
            device.cmd_push_constants(cmd, atrous_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(std::slice::from_ref(&first_push)));
            device.cmd_dispatch(cmd, groups.0, groups.1, 1);
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&sparse_done));

            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, atrous_layout, 0, &[sets[2]], &[]);
            device.cmd_push_constants(cmd, atrous_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(std::slice::from_ref(&second_push)));
            device.cmd_dispatch(cmd, groups.0, groups.1, 1);
            transition(device, cmd, filtered, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE, vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ);
            transition(device, cmd, reflect, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE, vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ);
            transition(device, cmd, coverage, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE, vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ);
        });
    }
}
