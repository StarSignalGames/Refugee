//! GPU drawing of scene meshes.
//!
//! A frame has two parts, both driven by the scene:
//! - **Shadow maps** (in `on_pre_render`, before the frame's pass):
//!   - [`Renderer3d::begin_shadows`]: each point light that casts shadows gets a cube map,
//!     rendered face by face from the light, every frame.
//!   - [`Renderer3d::update_directional_shadows`]: each directional light that casts shadows keeps
//!     a scrolling variance shadow map (see `dirshadow`), redrawn only where it changed.
//! - **The frame** ([`Renderer3d::begin`]): the pass for the lights' ambient term, then one pass
//!   per light. Point lights filter their cube map with PCF; directional lights read their
//!   pre-blurred variance map once per pixel. Both soften shadow edges. Map sizes and filter
//!   widths come from [`RenderQuality`].
//!
//! Lighting: [`Pass::Unlit`] for scenes with no lights; otherwise [`Pass::Ambient`] (image-based
//! lighting from the environment) and one [`Pass::Light`] per light, added together.

mod dirshadow;
mod deferred;
mod environment;
mod fx;
mod recycle;
pub mod probes;
mod gpu_cull;
mod shadow;
mod skin;
mod sky;
pub(crate) mod sky_clouds;
mod sky_render;

pub use environment::Environment;
pub use gpu_cull::CullStats;
pub use sky::{CloudLayer, MAX_MOONS, MAX_SUNS, Moon, Sky, SkySettings, Sun};

use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;

use ash::{Device, vk};
use glam::{Mat4, Vec3};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;

use crate::renderer::{DEPTH_FORMAT, FRAMES_IN_FLIGHT, PreFrame};
use crate::scene::{
    DefaultMap, Movement, DefaultTextures, DrawItem, DrawList, SkinnedDrawItem, LightData, LightKind, MapSource, Mesh, Pass, PbrMaterial, RenderSink, SceneGraph, SkinInstance,
    Vertex,
};
use skin::Skinner;
use crate::{Graphics, SmartDraw, Tex2D, TexCube};

pub use dirshadow::{DirShadowStatus, DirShadowUpdate, ShadowView, shadow_window_for_view};
use dirshadow::{CASCADES, DirLight, DirShadowMap, TexelRect};
pub use shadow::{RenderQuality, ShadowQuality};
pub(crate) mod clusters;
mod motion;
use shadow::{SHADOW_FORMAT, ShadowCube, ShadowDepth, ShadowKey};

const VERT_SPV: &[u8] = include_bytes!("../../shaders/mesh.vert.spv");
const UNLIT_FRAG_SPV: &[u8] = include_bytes!("../../shaders/mesh_unlit.frag.spv");
const PBR_FRAG_SPV: &[u8] = include_bytes!("../../shaders/mesh_pbr.frag.spv");
const SHADOW_FRAG_SPV: &[u8] = include_bytes!("../../shaders/shadow.frag.spv");
const DEPTH_MASK_FRAG_SPV: &[u8] = include_bytes!("../../shaders/depth_mask.frag.spv");
const GLASS_FRAG_SPV: &[u8] = include_bytes!("../../shaders/glass.frag.spv");
const SKY_VERT_SPV: &[u8] = include_bytes!("../../shaders/sky.vert.spv");
const SKY_FRAG_SPV: &[u8] = include_bytes!("../../shaders/sky.frag.spv");
const GBUFFER_FRAG_SPV: &[u8] = include_bytes!("../../shaders/gbuffer.frag.spv");
const DEFERRED_FRAG_SPV: &[u8] = include_bytes!("../../shaders/deferred.frag.spv");

/// One mesh draw for a directional shadow pass: its buffers, transform, and a world-space bounding
/// sphere that decides which strips it can reach (see `sphere_reaches_piece`).
struct ShadowDraw {
    vertices: vk::Buffer,
    indices: vk::Buffer,
    ranges: Vec<ShadowRange>,
    world: Mat4,
    sphere: [f32; 4],
}

/// One glass submesh recorded for the glass pass: its vertices and indices, its range, its
/// material's descriptor set and its world transform.
struct GlassDraw {
    vertices: vk::Buffer,
    indices: vk::Buffer,
    first: u32,
    count: u32,
    set: vk::DescriptorSet,
    world: Mat4,
}

/// One submesh of a directional shadow draw: its indices, and its material's descriptor set (the
/// colour texture is read for an alpha mask) with the mask's push constant.
#[derive(Clone, Copy)]
struct ShadowRange {
    first: u32,
    count: u32,
    set: vk::DescriptorSet,
    mask: [f32; 4],
}

/// Largest number of distinct materials the renderer keeps descriptor sets for at once. A scene may
/// go through any number of them over time (an animated glow is a new material at each value): those
/// no longer drawn are freed to make room. This many can be in use by the frames in flight.
const MAX_MATERIALS: u32 = 256;
/// Largest number of distinct environment cube maps kept in use at once.
const MAX_ENVIRONMENTS: u32 = 16;
/// Largest number of shadow-casting lights in one scene.
/// The most lights that can cast shadows, counting every light in the scene (a light past this has no map).
const MAX_SHADOW_MAPS: u32 = 32;
/// Cube maps kept spare for reuse (see `Renderer3d::cube_pool`).
const CUBE_POOL_LIMIT: usize = 2;

/// A pooled cube of `resolution`, reset and ready to draw into, if the pool has one.
fn spare_cube(pool: &mut Vec<ShadowCube>, resolution: u32) -> Option<ShadowCube> {
    let index = pool.iter().position(|cube| cube.resolution == resolution)?;
    let mut cube = pool.swap_remove(index);
    cube.reset();
    Some(cube)
}
/// Textures per material: base colour, normal, roughness, metallic, occlusion.
/// Textures in a material's descriptor set: base colour, normal, roughness, metallic, occlusion
/// and emission (bindings 0 to 5). Binding 6 holds the material's factors (see `MaterialUniform`).
const MATERIAL_INPUTS: u32 = 6;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Whether the shadow debug view is on (SHADOW_VIS=1): the lit passes then show each point light's
/// visibility, so a lamp that is shadowed shows black.
pub(super) fn shadow_vis_debug() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOW_VIS").is_ok_and(|v| v != "0"))
}

/// A material's factors, as the shaders read them (binding MATERIAL_INPUTS of its set).
#[repr(C)]
#[derive(Clone, Copy)]
struct MaterialUniform {
    /// rgb: base colour; a: opacity. Multiplies the colour map.
    base_color: [f32; 4],
    /// rgb: emitted light, already multiplied by the emissive strength. Multiplies the emission map.
    emissive: [f32; 4],
    /// x: metallic factor; y: roughness factor; z: 1 when the metallic map is used, 2 when the
    /// roughness map is (a map scales its factor; with no map the factor is the value), 4 added for
    /// skin, 8 for hair; w: transmission (glass).
    surface: [f32; 4],
}

impl MaterialUniform {
    fn of(material: &PbrMaterial) -> Self {
        let f = &material.factors;
        let strength = f.emissive_strength;
        let maps = (!material.metallic.is_default()) as u32 as f32 + 2.0 * (!material.roughness.is_default()) as u32 as f32 + 4.0 * material.skin as u32 as f32 + 8.0 * material.hair as u32 as f32;
        Self {
            base_color: f.base_color,
            emissive: [f.emissive[0] * strength, f.emissive[1] * strength, f.emissive[2] * strength, 0.0],
            surface: [f.metallic, f.roughness, maps, f.transmission],
        }
    }
}

/// Push constants shared by every draw. The vertex stage reads the first 128 bytes; the fragment
/// stage reads the rest. The layout matches the shaders.
#[repr(C)]
#[derive(Clone, Copy)]
struct PushData {
    model: [f32; 16],
    view_proj: [f32; 16],
    /// xyz: camera position, or the light's position in a shadow pass.
    camera: [f32; 4],
    /// xyz: direction towards a directional light, or a point light's position; w: 1 for point.
    light: [f32; 4],
    /// rgb: diffuse colour; a: intensity.
    light_color: [f32; 4],
    /// x: 1 in a light pass; y: light range (point lights, and the shadow pass); z: environment lod;
    /// w: ambient strength (ambient pass).
    params: [f32; 4],
    /// x: 1 when the light's shadow map is used; y: PCF samples; z: PCF radius (radians);
    /// w: size of one shadow texel at distance 1 from the light (2 / face resolution).
    /// Directional lights: x: 1 when used; y: depth at 0; z: 1 / depth range; w: the near
    /// cascade's blur sigma (world units).
    shadow: [f32; 4],
    /// Directional lights: the middle and far cascades' window origin x, y, size and blur sigma.
    cascade_mid: [f32; 4],
    cascade_far: [f32; 4],
    /// x: the alpha mask's cutoff; y: 1 when the surface is an alpha mask (see [`alpha_mask_push`]).
    material: [f32; 4],
}

/// The push constant's `material` for a material's alpha mask.
fn alpha_mask_push(alpha: Option<u16>) -> [f32; 4] {
    match alpha {
        Some(cutoff) => [cutoff as f32 / 1000.0, 1.0, 0.0, 0.0],
        None => [0.0; 4],
    }
}

const PUSH_BYTES: usize = std::mem::size_of::<PushData>();

fn push_bytes(push: &PushData) -> &[u8] {
    // SAFETY: PushData is repr(C) and holds only f32 arrays, so every byte is initialised.
    unsafe { std::slice::from_raw_parts(push as *const PushData as *const u8, PUSH_BYTES) }
}

/// Which pipeline a pass uses.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Unlit,
    Ambient,
    Light,
    Shadow,
}

struct GpuBuffer {
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
}

/// A mesh on the GPU. Keeps its source alive, so the address used as its key stays unique.
struct GpuMesh {
    _source: Rc<Mesh>,
    vertices: GpuBuffer,
    indices: GpuBuffer,
    /// The mesh's box in its own space (None when it has no vertices), computed once.
    bounds: Option<(Vec3, Vec3)>,
    /// (first index, index count, material) per submesh.
    submeshes: Vec<(u32, u32, PbrMaterial)>,
}

/// One frame in flight's shadow maps. Each frame has its own, so a frame never writes maps that
/// the GPU is still sampling for an earlier frame.
#[derive(Default)]
struct ShadowFrame {
    /// Cube map per light index (`None` where that light casts no shadow).
    maps: Vec<Option<ShadowCube>>,
    depth: Option<ShadowDepth>,
    /// Lights whose map was written this frame. Only these are sampled: any other map holds an
    /// older frame's distances.
    written: Vec<usize>,
    /// Per light: whether its static cube map is read this frame (false when the light moved and
    /// its static nodes went into the dynamic map instead).
    static_used: Vec<bool>,
}

/// What the point-shadow passes did last frame: how many mesh draws they considered (a face that
/// kept its shadow is not drawn at all, so it counts none), and how many were skipped because the
/// mesh is outside the cube face's frustum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowCullStats {
    pub tested: u32,
    pub culled: u32,
    /// Cube faces (per layer) redrawn this frame, kept as they were (they still hold the right
    /// distances), and left alone because the camera cannot see what they light.
    pub faces_drawn: u32,
    pub faces_kept: u32,
    pub faces_hidden: u32,
}

/// Owns the pipelines, the uploaded meshes, the textures, the environments and the shadow maps.
pub struct Renderer3d {
    gfx: Graphics,
    /// The motion pass's pipelines (see `motion`).
    motion: motion::MotionPipelines,
    /// The camera's view-projection last frame's motion pass drew from.
    prev_view_proj: Option<Mat4>,
    /// The sub-pixel jitter of the camera, in pixels (see `set_jitter`).
    jitter: [f32; 2],
    /// The meshes that sway in the wind and how strongly (by address), and the wind's clock now and last frame.
    wind_meshes: HashMap<usize, (Rc<Mesh>, f32)>,
    wind_time: [f32; 2],
    /// Whether the G-buffer being drawn has skin in it.
    skin_drawn: bool,
    defaults: DefaultTextures,
    set_layout: vk::DescriptorSetLayout,
    env_layout: vk::DescriptorSetLayout,
    shadow_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    unlit: vk::Pipeline,
    ambient: vk::Pipeline,
    light: vk::Pipeline,
    shadow_pipeline: vk::Pipeline,
    /// The sky: the environment cube map, drawn over the background (see `sky.frag`).
    sky_pipeline: vk::Pipeline,
    /// The glass pass (see `Frame3d::draw_glass`).
    glass_pipeline: vk::Pipeline,
    /// Effects: waterfalls, mist, flares (see `Frame3d::draw_fx`).
    fx: fx::FxGpu,
    sky_layout: vk::PipelineLayout,
    /// The deferred renderer is in use (see `deferred.rs`); off, the forward path draws.
    deferred: bool,
    /// The lighting passes' layout: the G-buffer (set 0), the environment (set 1), the shadows (set 2).
    deferred_layout: vk::PipelineLayout,
    gbuffer_layout: vk::DescriptorSetLayout,
    gbuffer_sampler: vk::Sampler,
    gbuffer_pipeline: vk::Pipeline,
    deferred_ambient: vk::Pipeline,
    deferred_light: vk::Pipeline,
    /// One G-buffer per frame in flight, made on first use and remade when the size changes.
    gbuffers: Vec<Option<deferred::GBuffer>>,
    /// GPU culling of static meshes for the G-buffer pass (see `gpu_cull.rs`).
    culling: gpu_cull::GpuCulling,
    /// The forward renderer's culled draws for this frame, when it is using GPU culling.
    forward_plan: Option<gpu_cull::ForwardPlan>,
    textures: HashMap<(PathBuf, bool), Tex2D>,
    /// Each material's descriptor set, and its factors buffer (alive as long as the set).
    materials: recycle::Recycler<PbrMaterial, (vk::DescriptorSet, GpuBuffer)>,
    meshes: HashMap<usize, GpuMesh>,
    /// Meshes released by the scene (replaced by new ones, as geometry nodes do each frame), kept until the frames in flight that
    /// may still read them are done.
    retired_meshes: Vec<(std::time::Instant, GpuMesh)>,
    /// The environment used when a frame does not choose one: a flat grey.
    default_env: Rc<TexCube>,
    default_env_set: vk::DescriptorSet,
    /// Descriptor sets for environments in use, keyed by the cube's address (the entry keeps the
    /// cube alive, so the address stays unique).
    env_sets: HashMap<usize, (Rc<TexCube>, vk::DescriptorSet)>,
    /// The procedural sky's GPU side (made by the first `update_sky`), and the revision of the sky it last drew.
    sky_gpu: Option<sky_render::SkyGpu>,
    sky_revision: u64,
    /// What the clouds were last updated for (see `update_sky`).
    cloud_frame: u32,
    /// The baked world probes the ambient light reads (a zero-spacing texture when there are none).
    world_probes: probes::ProbeTexture,
    /// The shadow used by lights that have none: fully lit. Kept alive for its descriptor set.
    #[allow(dead_code)]
    default_shadow: Rc<TexCube>,
    default_shadow_set: vk::DescriptorSet,
    /// Bound in the shadow set's directional slot by point lights (which do not read it).
    default_flat: Tex2D,
    quality: RenderQuality,
    shadow_frames: Vec<ShadowFrame>,
    /// The frame in flight whose shadow maps were drawn last (by `begin_shadows`): the volumetrics read its cubes.
    shadow_frame: usize,
    /// Directional shadows: the depth-only pipeline that draws light-space depth into the maps.
    depth_pipeline: vk::Pipeline,
    /// Each shadow-casting directional light's map, by light index. Kept between frames.
    dir_maps: HashMap<usize, DirLight>,
    /// The static shadow cube of each point light (kept across frames; see `ShadowPass`).
    static_maps: Vec<Option<ShadowCube>>,
    /// What the point-shadow passes did last frame (see [`ShadowCullStats`]).
    shadow_stats: ShadowCullStats,
    /// Where each point light was last frame, and whether it moved this frame.
    light_positions: Vec<Option<[f32; 3]>>,
    light_moved: Vec<bool>,
    /// Maps replaced or no longer needed, with the updates left before they are freed: frames
    /// still in flight may sample them.
    dir_retired: Vec<(usize, DirLight)>,
    /// The static layer's shadow draws, kept while that layer, its meshes and the material sets stay the same (the key).
    static_shadow_draws: Option<(u64, Rc<Vec<ShadowDraw>>)>,
    /// The G-buffer's culled plan, with the serial of the frame it is for: the motion pass draws it too.
    motion_plan: Option<(u64, gpu_cull::StaticPlan)>,
    /// How many meshes `release_mesh` has let go of (a kept draw list holds their buffers).
    mesh_releases: u64,
    /// Point cube maps and depth scratch replaced by a size change: freed a few frames later, when
    /// no frame in flight can still read them.
    retired_cubes: Vec<(usize, ShadowCube)>,
    /// Cube maps no longer used, kept for a light that needs the same size again (at most
    /// `CUBE_POOL_LIMIT`: a large cube holds a lot of memory).
    cube_pool: Vec<ShadowCube>,
    retired_depths: Vec<(usize, ShadowDepth)>,
    /// What the last update did with the first directional light's cascades (near first).
    dir_status: Vec<DirShadowStatus>,
    /// GPU skinning of skeletal meshes.
    skinner: Skinner,
    /// The frame the skinning pass last posed (the ray tracer reads its posed vertices for it).
    skin_frame: usize,
}

impl Renderer3d {
    /// Creates the pipelines for the frame's colour format. Call from `on_pre_render`, once.
    pub fn new(frame: &PreFrame) -> Result<Self> {
        assert!(PUSH_BYTES <= 256, "push constants must fit the smallest common limit");
        let gfx = frame.graphics().clone();
        let defaults = DefaultTextures::new(&gfx)?;
        let device = gfx.device();

        let mut material_bindings: Vec<_> = (0..MATERIAL_INPUTS)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            })
            .collect();
        material_bindings.push(
            vk::DescriptorSetLayoutBinding::default()
                .binding(MATERIAL_INPUTS)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        );
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&material_bindings),
                None,
            )?
        };
        // Set 1: the environment cube map. Set 2: the light's shadow map: a cube (binding 0, point
        // lights) and a 2D variance map (binding 1, directional lights); a light uses one of them.
        let sampler_binding = |binding: u32| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        };
        let env_bindings = [sampler_binding(0), sampler_binding(1)];
        let env_layout = unsafe {
            device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&env_bindings), None)?
        };
        let shadow_bindings = [sampler_binding(0), sampler_binding(1), sampler_binding(2), sampler_binding(3), sampler_binding(4), sampler_binding(5)];
        let shadow_layout = unsafe {
            device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&shadow_bindings), None)?
        };

        let set_layouts = [set_layout, env_layout, shadow_layout];
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(PUSH_BYTES as u32)];
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&push_ranges),
                None,
            )?
        };

        // Sets can be freed one by one (shadow maps are recreated when the quality changes).
        // Shadow sets hold a cube and one map per cascade. Each directional light has one shadow
        // set; room for twice that, since replaced lights wait a few frames before they are freed.
        let cascades = CASCADES as u32;
        let shadow_sets = MAX_SHADOW_MAPS * FRAMES_IN_FLIGHT as u32 + 3 * MAX_SHADOW_MAPS + 1;
        let max_sets = MAX_MATERIALS + MAX_ENVIRONMENTS + 1 + shadow_sets + 4 * FRAMES_IN_FLIGHT as u32;
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                // Each environment set holds two samplers: the cube and the world probes.
                .descriptor_count(MAX_MATERIALS * MATERIAL_INPUTS + 2 * (MAX_ENVIRONMENTS + 1) + shadow_sets * (2 + cascades) + 5 * FRAMES_IN_FLIGHT as u32),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(8 * FRAMES_IN_FLIGHT as u32),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(MAX_MATERIALS),
        ];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                    .max_sets(max_sets)
                    .pool_sizes(&sizes),
                None,
            )?
        };

        // A flat grey environment, so an unlit or unassigned frame still has one bound.
        let grey = vec![0.25f32, 0.25, 0.25, 1.0];
        let faces = [grey.clone(), grey.clone(), grey.clone(), grey.clone(), grey.clone(), grey];
        let default_env = Rc::new(TexCube::from_faces(&gfx, 1, &faces)?);
        let world_probes = probes::ProbeTexture::upload(&gfx, &probes::ProbeGrid::none())?;
        let default_env_set = write_cube_set(&device, pool, env_layout, default_env.view(), default_env.sampler(), (world_probes.view(), world_probes.sampler()))?;

        // A fully lit shadow: every distance reads 1, the far end of the range.
        let one = vec![1.0f32; 4];
        let faces = [one.clone(), one.clone(), one.clone(), one.clone(), one.clone(), one];
        let default_shadow = Rc::new(TexCube::from_faces(&gfx, 1, &faces)?);
        let default_flat = Tex2D::from_rgba8_linear(&gfx, 1, 1, &[255, 255, 255, 255])?;
        let default_shadow_set = write_shadow_set(
            &device,
            pool,
            shadow_layout,
            (default_shadow.view(), default_shadow.sampler()),
            [(default_flat.view(), default_flat.sampler()); CASCADES],
            (default_shadow.view(), default_shadow.sampler()),
            (default_flat.view(), default_flat.sampler()),
        )?;

        let vert = create_shader(&device, VERT_SPV)?;
        let unlit_frag = create_shader(&device, UNLIT_FRAG_SPV)?;
        let pbr_frag = create_shader(&device, PBR_FRAG_SPV)?;
        let shadow_frag = create_shader(&device, SHADOW_FRAG_SPV)?;
        let format = frame.color_format;
        let unlit = make_pipeline(&device, pipeline_layout, format, vert, unlit_frag, Kind::Unlit);
        let ambient = make_pipeline(&device, pipeline_layout, format, vert, pbr_frag, Kind::Ambient);
        let light = make_pipeline(&device, pipeline_layout, format, vert, pbr_frag, Kind::Light);
        let shadow_pipeline = make_pipeline(&device, pipeline_layout, SHADOW_FORMAT, vert, shadow_frag, Kind::Shadow);
        let glass_frag = create_shader(&device, GLASS_FRAG_SPV)?;
        let glass_pipeline = make_glass_pipeline(&device, pipeline_layout, frame.color_format, vert, glass_frag);
        unsafe { device.destroy_shader_module(glass_frag, None) };
        let glass_pipeline = glass_pipeline?;
        let depth_mask_frag = create_shader(&device, DEPTH_MASK_FRAG_SPV)?;
        let depth_pipeline = make_depth_pipeline(&device, pipeline_layout, vert, depth_mask_frag);
        // The sky reads the environment set only (set 0 of its own layout), and gets its inverse
        // view-projection in a 4x4 push constant.
        let sky_vert = create_shader(&device, SKY_VERT_SPV)?;
        let sky_frag = create_shader(&device, SKY_FRAG_SPV)?;
        let sky_set_layouts = [env_layout];
        let sky_push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::FRAGMENT).offset(0).size(64)];
        let sky_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&sky_set_layouts).push_constant_ranges(&sky_push),
                None,
            )?
        };
        let sky_pipeline = make_sky_pipeline(&device, sky_layout, format, sky_vert, sky_frag);
        let fx = fx::FxGpu::new(&gfx, format)?;
        // The deferred renderer: the G-buffer's layout (four targets), the lighting passes' layout,
        // and the three pipelines (the G-buffer pass, and the lighting's ambient and per-light passes).
        let gbuffer_bindings: Vec<_> = (0..5).map(|binding| sampler_binding(binding)).collect();
        let gbuffer_layout = unsafe {
            device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&gbuffer_bindings), None)?
        };
        let deferred_set_layouts = [gbuffer_layout, env_layout, shadow_layout];
        let deferred_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&deferred_set_layouts).push_constant_ranges(&push_ranges),
                None,
            )?
        };
        let gbuffer_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };
        let culling = gpu_cull::GpuCulling::new(&gfx, pool, set_layout, env_layout, shadow_layout, format)?;
        let gbuffer_frag = create_shader(&device, GBUFFER_FRAG_SPV)?;
        let deferred_frag = create_shader(&device, DEFERRED_FRAG_SPV)?;
        let gbuffer_pipeline = deferred::make_gbuffer_pipeline(&device, pipeline_layout, vert, gbuffer_frag);
        let deferred_ambient = deferred::make_deferred_pipeline(&device, deferred_layout, format, sky_vert, deferred_frag, false);
        let deferred_light = deferred::make_deferred_pipeline(&device, deferred_layout, format, sky_vert, deferred_frag, true);
        unsafe {
            device.destroy_shader_module(gbuffer_frag, None);
            device.destroy_shader_module(deferred_frag, None);
            device.destroy_shader_module(sky_vert, None);
            device.destroy_shader_module(sky_frag, None);
            device.destroy_shader_module(vert, None);
            device.destroy_shader_module(unlit_frag, None);
            device.destroy_shader_module(pbr_frag, None);
            device.destroy_shader_module(shadow_frag, None);
            device.destroy_shader_module(depth_mask_frag, None);
        }
        let (unlit, ambient, light, shadow_pipeline) = (unlit?, ambient?, light?, shadow_pipeline?);
        let depth_pipeline = depth_pipeline?;
        let sky_pipeline = sky_pipeline?;
        let (gbuffer_pipeline, deferred_ambient, deferred_light) = (gbuffer_pipeline?, deferred_ambient?, deferred_light?);
        let skinner = Skinner::new(&gfx)?;

        let motion = motion::MotionPipelines::new(&device)?;
        Ok(Self {
            gfx,
            motion,
            prev_view_proj: None,
            jitter: [0.0, 0.0],
            wind_meshes: HashMap::new(),
            wind_time: [0.0; 2],
            skin_drawn: false,
            defaults,
            set_layout,
            env_layout,
            shadow_layout,
            pipeline_layout,
            pool,
            unlit,
            ambient,
            light,
            shadow_pipeline,
            sky_pipeline,
            glass_pipeline,
            fx,
            sky_layout,
            deferred: false,
            deferred_layout,
            gbuffer_layout,
            gbuffer_sampler,
            gbuffer_pipeline,
            deferred_ambient,
            deferred_light,
            gbuffers: (0..FRAMES_IN_FLIGHT).map(|_| None).collect(),
            culling,
            forward_plan: None,
            textures: HashMap::new(),
            materials: recycle::Recycler::new(MAX_MATERIALS as usize),
            meshes: HashMap::new(),
            retired_meshes: Vec::new(),
            default_env,
            default_env_set,
            env_sets: HashMap::new(),
            sky_gpu: None,
            sky_revision: 0,
            cloud_frame: 0,
            world_probes,
            default_shadow,
            default_shadow_set,
            default_flat,
            quality: RenderQuality::default(),
            shadow_frames: (0..FRAMES_IN_FLIGHT).map(|_| ShadowFrame::default()).collect(),
            shadow_frame: 0,
            depth_pipeline,
            dir_maps: HashMap::new(),
            static_maps: Vec::new(),
            shadow_stats: ShadowCullStats::default(),
            light_positions: Vec::new(),
            light_moved: Vec::new(),
            dir_retired: Vec::new(),
            static_shadow_draws: None,
            motion_plan: None,
            mesh_releases: 0,
            retired_cubes: Vec::new(),
            cube_pool: Vec::new(),
            retired_depths: Vec::new(),
            dir_status: Vec::new(),
            skinner,
            skin_frame: 0,
        })
    }

    /// Nudges the camera of the frames drawn from now on by `x`, `y` pixels (within -0.5..0.5): the jitter of the temporal
    /// anti-aliasing, which gives each frame different samples inside the pixels (see `post::Taa::next_jitter`). Call it before
    /// the frame is drawn (in `on_pre_render`, before `render_gbuffer`). (0, 0) draws the unmoved camera. The motion pass, the
    /// shadows and the volumetric light and clouds use the unmoved camera.
    pub fn set_jitter(&mut self, x: f32, y: f32) {
        self.jitter = [x, y];
    }

    /// `projection` with the jitter in it, for a picture of `extent`.
    pub(crate) fn jittered(&self, mut projection: Mat4, extent: vk::Extent2D) -> Mat4 {
        if self.jitter != [0.0, 0.0] {
            // A shift of the picture by j pixels is 2 j / size in clip space; the perspective divide takes the clip x by -z.
            projection.z_axis.x -= 2.0 * self.jitter[0] / extent.width.max(1) as f32;
            projection.z_axis.y -= 2.0 * self.jitter[1] / extent.height.max(1) as f32;
        }
        projection
    }

    /// What the point-shadow passes did last frame: mesh draws considered, and skipped by culling.
    pub fn shadow_cull_stats(&self) -> ShadowCullStats {
        self.shadow_stats
    }

    /// Sets the global render quality. Shadow maps are rebuilt at the new size on the next frame.
    pub fn set_quality(&mut self, quality: RenderQuality) {
        self.quality = quality;
    }

    pub fn quality(&self) -> RenderQuality {
        self.quality
    }

    /// Brings every shadow-casting directional light's shadow up to date for this frame. Call from
    /// `on_pre_render`, after the scene's `update`, every frame.
    ///
    /// Each light has three cascades fitted to `view`, reaching 15%, 40% and all of the shadow
    /// distance: the nearer, the smaller its window and the sharper its texels. Each covers a
    /// square window in the light's view that scrolls with the camera in whole texels, drawing
    /// only the newly exposed strips. Pass `scene_changed` when
    /// anything in the scene moved or changed (an animated character, say), so they are redrawn
    /// whole; they are also redrawn when the light turns or the quality or distance change.
    pub fn update_directional_shadows(&mut self, frame: &PreFrame, scene: &SceneGraph, view: &ShadowView, scene_changed: bool) -> Result<()> {
        let _p = crate::profile::both(frame.cmd, "sun shadows");
        // Free retired maps once no frame in flight can still be reading them.
        for (frames_left, _) in &mut self.dir_retired {
            *frames_left = frames_left.saturating_sub(1);
        }
        self.dir_retired.retain(|(frames_left, _)| *frames_left > 0);

        let casters = scene.directional_shadow_casters();
        let gone: Vec<usize> = self.dir_maps.keys().copied().filter(|index| !casters.iter().any(|(i, _)| i == index)).collect();
        for index in gone {
            if let Some(light) = self.dir_maps.remove(&index) {
                self.dir_retired.push((FRAMES_IN_FLIGHT + 1, light));
            }
        }
        self.dir_status.clear();
        let Some((lo, hi)) = scene.world_bounds() else { return Ok(()) };
        if casters.is_empty() {
            return Ok(());
        }
        let quality = self.quality.shadows;
        let resolution = quality.resolution();
        let windows = view.cascade_windows();
        // The casters that do not move go into each cascade's static map, redrawn only when they change (or the light, or the
        // window); the moving ones are drawn over a copy of it every frame (see dirshadow.rs).
        let (static_items, static_skinned) = scene.shadow_layer(Movement::Static);
        let (moving_items, moving_skinned) = scene.shadow_layer(Movement::Dynamic);
        let static_key = {
            let mut key = scene.layer_version(Movement::Static)
                ^ self.materials.evictions.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ self.mesh_releases.wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
                ^ (static_items.len() as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
            for item in static_items {
                key = key.rotate_left(7) ^ (Rc::as_ptr(&item.mesh) as usize as u64);
            }
            key
        };
        // NANO_SHADOW_FULL=1 redraws every map whole every frame: the reference the kept maps must match.
        let scene_changed = scene_changed || std::env::var_os("NANO_SHADOW_FULL").is_some();
        // Built when a static map needs them (not on frames where none changes).
        let mut static_draws: Option<Rc<Vec<ShadowDraw>>> = None;
        let moving_draws = self.shadow_draws(moving_items, moving_skinned, frame.frame_index)?;

        for (light_number, (index, to_light)) in casters.into_iter().enumerate() {
            if index >= MAX_SHADOW_MAPS as usize {
                continue;
            }
            let to_light = dirshadow::quantize_direction(to_light);
            let basis = dirshadow::light_basis(to_light);
            let (right, up, forward) = basis;
            // Depth covers the whole scene along the light (casters outside the window still
            // shadow it), with a margin. Both cascades share it.
            let (mut zmin, mut zmax) = (f32::INFINITY, f32::NEG_INFINITY);
            for corner in 0..8 {
                let p = Vec3::new(
                    if corner & 1 == 0 { lo.x } else { hi.x },
                    if corner & 2 == 0 { lo.y } else { hi.y },
                    if corner & 4 == 0 { lo.z } else { hi.z },
                );
                zmin = zmin.min(p.dot(forward));
                zmax = zmax.max(p.dot(forward));
            }
            let margin = (zmax - zmin).max(1e-3) * 0.02 + 0.01;
            let (z0, z1) = (zmin - margin, zmax + margin);

            let mut light = match self.dir_maps.remove(&index) {
                Some(light) if light.resolution() == resolution => light,
                old => {
                    if let Some(old) = old {
                        // Another quality: new maps; the old ones are freed once frames in
                        // flight are done with them.
                        self.dir_retired.push((FRAMES_IN_FLIGHT + 1, old));
                    }
                    DirLight::new(
                        &self.gfx,
                        resolution,
                        self.pool,
                        self.shadow_layout,
                        (self.default_shadow.view(), self.default_shadow.sampler()),
                    )?
                }
            };
            for (map, &(focus, extent)) in light.cascades.iter_mut().zip(windows.iter()) {
                let extent = dirshadow::kept_extent(map.origin.map(|_| map.extent), extent.max(1e-3));
                let resolution = map.resolution;
                let res = resolution as i64;
                let texel = extent / resolution as f32;
                // The window's origin, snapped to whole texels (so shadows do not shimmer).
                let center = (focus.dot(right), focus.dot(up));
                let origin = (((center.0 - extent * 0.5) / texel).floor() as i64, ((center.1 - extent * 0.5) / texel).floor() as i64);
                // Compared with what the map was drawn with (not last frame's values): a slowly
                // turning light must not drift away from its map a little each frame. Any turn at
                // all redraws it, since the lit pass builds its lookup from the light's current
                // direction.
                let depth_tolerance = (z1 - z0) * 1e-4;
                let full = map.origin.is_none()
                    || scene_changed
                    || map.static_version != static_key
                    || (map.to_light - to_light).length() > 1e-6
                    || map.extent != extent
                    || (map.z0 - z0).abs() > depth_tolerance
                    || (map.z1 - z1).abs() > depth_tolerance;
                let dirty = if full { vec![TexelRect::window(origin, res)] } else { dirshadow::dirty_rects(map.origin, origin, res) };
                let rendered: u64 = dirty.iter().map(|r| r.area()).sum();
                map.origin = Some(origin);
                if full {
                    map.to_light = to_light;
                    map.extent = extent;
                    map.z0 = z0;
                    map.z1 = z1;
                    map.static_version = static_key;
                }
                let device = self.gfx.device().clone();
                let cmd = frame.cmd;
                let copy_read = (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_READ);
                let copy_write = (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE);
                let sampled = (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ);
                let mut issued = 0;
                // 1. The static map: its newly exposed strips, or all of it.
                if !dirty.is_empty() {
                    if static_draws.is_none() {
                        let reuse = self.static_shadow_draws.as_ref().filter(|(key, _)| *key == static_key).map(|(_, draws)| draws.clone());
                        let draws = match reuse {
                            Some(draws) => draws,
                            None => {
                                let draws = Rc::new(self.shadow_draws(static_items, static_skinned, frame.frame_index)?);
                                self.static_shadow_draws = Some((static_key, draws.clone()));
                                draws
                            }
                        };
                        static_draws = Some(draws);
                    }
                    let before = if full { (vk::ImageLayout::UNDEFINED, copy_read) } else { (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, copy_read) };
                    issued += self.record_directional_update(
                        cmd,
                        map,
                        map.static_image(),
                        &dirty,
                        full,
                        !full,
                        before,
                        (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, copy_read),
                        basis,
                        static_draws.as_deref().map_or(&[][..], |d| &d[..]),
                    );
                }
                // 2. The map the lit pass reads: the tiles that changed (the static strips, and where the moving casters were
                // and are) copied from the static map, then the moving casters drawn over them.
                let tiles = map.tiles();
                let mut now = vec![false; tiles * tiles];
                let window = TexelRect::window(origin, res);
                for draw in &moving_draws {
                    if let Some(rect) = dirshadow::sphere_rect(draw.sphere, texel, basis, window) {
                        map.mark_tiles(&mut now, rect);
                    }
                }
                let mut copy: Vec<bool> = if full { vec![true; tiles * tiles] } else { now.iter().zip(&map.moving_tiles).map(|(a, b)| *a || *b).collect() };
                if !full {
                    for rect in &dirty {
                        map.mark_tiles(&mut copy, *rect);
                    }
                }
                let regions = map.tile_regions(&copy);
                if !regions.is_empty() {
                    let (depth_image, _) = map.depth_image();
                    let (static_image, _) = map.static_image();
                    let old = if full { vk::ImageLayout::UNDEFINED } else { vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL };
                    unsafe {
                        shadow_barrier(&device, cmd, depth_image, vk::ImageAspectFlags::DEPTH, 1, (old, vk::ImageLayout::TRANSFER_DST_OPTIMAL), sampled, copy_write);
                        device.cmd_copy_image(cmd, static_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, depth_image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions);
                    }
                    if now.iter().any(|&t| t) {
                        issued += self.record_directional_update(
                            cmd,
                            map,
                            map.depth_image(),
                            &[window],
                            false,
                            false,
                            (vk::ImageLayout::TRANSFER_DST_OPTIMAL, copy_write),
                            (vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, sampled),
                            basis,
                            &moving_draws,
                        );
                    } else {
                        unsafe {
                            shadow_barrier(
                                &device,
                                cmd,
                                depth_image,
                                vk::ImageAspectFlags::DEPTH,
                                1,
                                (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                                copy_write,
                                sampled,
                            );
                        }
                    }
                }
                map.moving_tiles = now;
                if light_number == 0 {
                    self.dir_status.push(DirShadowStatus {
                        update: if full {
                            DirShadowUpdate::Full
                        } else if rendered > 0 {
                            DirShadowUpdate::Scrolled
                        } else {
                            DirShadowUpdate::Cached
                        },
                        texels_rendered: rendered,
                        draws: issued,
                        resolution,
                        filter_taps: quality.pcf_samples(),
                        extent: map.extent,
                    });
                }
            }
            // The clouds' shadows, in the plane of this light's far cascade (the first light is the sky's).
            // The clouds' shadows, in this light's plane (its own map, which its lit passes and volumetric light read).
            if let Some(sky) = &self.sky_gpu {
                let window = light.lit_params();
                sky.update_cloud_shadow(
                    frame.cmd,
                    frame.frame_index,
                    sky_clouds::CloudShadowPush {
                        right: [right.x, right.y, right.z, window[10] * sky_clouds::CLOUD_SHADOW_SPAN],
                        up: [up.x, up.y, up.z, 0.0],
                        to_light: [to_light.x, to_light.y, to_light.z, 0.0],
                        // The map's window: the far cascade's, enlarged about its centre (see CLOUD_SHADOW_SPAN).
                        window: [window[8] - 0.5 * (sky_clouds::CLOUD_SHADOW_SPAN - 1.0) * window[10], window[9] - 0.5 * (sky_clouds::CLOUD_SHADOW_SPAN - 1.0) * window[10], view.position.x, view.position.z],
                    },
                    &light.clouds,
                );
            }
            self.dir_maps.insert(index, light);
        }
        Ok(())
    }

    /// What the last [`update_directional_shadows`](Self::update_directional_shadows) did with the
    /// first directional light's cascades, near first. Empty when no directional light casts
    /// shadows.
    pub fn directional_shadow_status(&self) -> &[DirShadowStatus] {
        &self.dir_status
    }

    /// Records one directional map's update: light-space depth drawn over the `dirty` texels of the
    /// persistent map. Only those texels change. The map holds plain depth, so nothing else depends
    /// on them and nothing else is redrawn.
    /// Records depth drawn over the `rects` (absolute texels) of one of a cascade's maps (`target`: its image and view),
    /// from the light's view in the cascade's window. `whole`: every texel is replaced (the earlier contents are dropped);
    /// `clear_rects`: the rects start at the far plane, otherwise the draws go over what is there. The image goes from
    /// `before` (its layout, and the stage and access that last used it) to `after` (the layout, and the next use).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn record_directional_update(
        &self,
        cmd: vk::CommandBuffer,
        map: &DirShadowMap,
        target: (vk::Image, vk::ImageView),
        dirty: &[TexelRect],
        whole: bool,
        clear_rects: bool,
        before: (vk::ImageLayout, (vk::PipelineStageFlags2, vk::AccessFlags2)),
        after: (vk::ImageLayout, (vk::PipelineStageFlags2, vk::AccessFlags2)),
        basis: (Vec3, Vec3, Vec3),
        draws: &[ShadowDraw],
    ) -> u32 {
        let gfx = self.gfx.clone();
        let device = gfx.device();
        let res = map.resolution as i64;
        let texel = map.texel();
        let inv_range = 1.0 / (map.z1 - map.z0).max(1e-6);
        let mut issued = 0u32;
        let whole_rect = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: map.resolution, height: map.resolution } };
        let fragment_tests = vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
        let (depth_image, depth_view) = target;

        unsafe {
            shadow_barrier(
                device,
                cmd,
                depth_image,
                vk::ImageAspectFlags::DEPTH,
                1,
                (if whole { vk::ImageLayout::UNDEFINED } else { before.0 }, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL),
                before.1,
                (fragment_tests, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
            );
            let depth_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(depth_view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(if whole { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::LOAD })
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
            device.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(whole_rect).layer_count(1).depth_attachment(&depth_attachment));
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.depth_pipeline);
            for piece in dirty.iter().flat_map(|r| dirshadow::split_wrapped(*r, res)) {
                let rect = dirshadow::piece_rect(piece, res);
                let viewport = vk::Viewport {
                    x: rect.offset.x as f32,
                    y: rect.offset.y as f32,
                    width: rect.extent.width as f32,
                    height: rect.extent.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                device.cmd_set_viewport(cmd, 0, &[viewport]);
                device.cmd_set_scissor(cmd, 0, &[rect]);
                if clear_rects {
                    // Start these texels at the far plane.
                    device.cmd_clear_attachments(
                        cmd,
                        &[vk::ClearAttachment {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            color_attachment: 0,
                            clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
                        }],
                        &[vk::ClearRect { rect, base_array_layer: 0, layer_count: 1 }],
                    );
                }
                let view_proj = dirshadow::piece_view_proj(piece, texel, basis, map.z0, inv_range);
                for draw in draws {
                    if !dirshadow::sphere_reaches_piece(draw.sphere, piece, texel, basis) {
                        continue;
                    }
                    let (vertices, indices, ranges, world) = (&draw.vertices, &draw.indices, &draw.ranges, &draw.world);
                    let push = PushData {
                        model: world.to_cols_array(),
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
                    device.cmd_bind_vertex_buffers(cmd, 0, &[*vertices], &[0]);
                    device.cmd_bind_index_buffer(cmd, *indices, 0, vk::IndexType::UINT32);
                    for range in ranges {
                        let mut push = push;
                        push.material = range.mask;
                        device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_layout, 0, &[range.set], &[]);
                        device.cmd_push_constants(
                            cmd,
                            self.pipeline_layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            push_bytes(&push),
                        );
                        device.cmd_draw_indexed(cmd, range.count, 1, range.first, 0, 0);
                        issued += 1;
                    }
                }
            }
            device.cmd_end_rendering(cmd);
            shadow_barrier(
                device,
                cmd,
                depth_image,
                vk::ImageAspectFlags::DEPTH,
                1,
                (vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, after.0),
                (vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
                after.1,
            );
        }
        issued
    }

    /// Starts the shadow passes of this frame. Call from `on_pre_render`, then pass the result to
    /// the scene's `render_shadows`, then call [`ShadowPass::finish`].
    pub fn begin_shadows<'a>(&'a mut self, frame: &PreFrame) -> Result<ShadowPass<'a>> {
        let index = frame.frame_index;
        let resolution = self.quality.shadows.resolution();
        let gfx = self.gfx.clone();
        // Resources replaced by a size change may still be read by frames in flight: they wait a few
        // frames before they are freed.
        for (frames_left, cube) in std::mem::take(&mut self.retired_cubes) {
            if frames_left > 1 {
                self.retired_cubes.push((frames_left - 1, cube));
            } else if self.cube_pool.len() < CUBE_POOL_LIMIT {
                self.cube_pool.push(cube);
            }
        }
        for (frames_left, _) in &mut self.retired_depths {
            *frames_left = frames_left.saturating_sub(1);
        }
        self.retired_depths.retain(|(frames_left, _)| *frames_left > 0);
        let state = &mut self.shadow_frames[index];
        if state.depth.as_ref().is_none_or(|d| d.resolution != resolution) {
            if let Some(old) = state.depth.take() {
                self.retired_depths.push((FRAMES_IN_FLIGHT + 1, old));
            }
            state.depth = Some(ShadowDepth::new(&gfx, resolution)?);
        }
        state.written.clear();
        state.static_used.clear();
        self.shadow_frame = index;
        Ok(ShadowPass {
            profile: crate::profile::both(frame.cmd, "point shadows"),
            renderer: self,
            cmd: frame.cmd,
            frame: index,
            resolution,
            cap: resolution,
            screen: (frame.extent.width as f32, frame.extent.height as f32),
            open: false,
            touched: Vec::new(),
            face_dirty: false,
            valid: Vec::new(),
            fold_now: false,
            include_static: false,
            tested: 0,
            culled: 0,
            faces_drawn: 0,
            faces_kept: 0,
            faces_hidden: 0,
            aspect: frame.extent.width as f32 / frame.extent.height.max(1) as f32,
            view_proj: Mat4::IDENTITY,
            planes: [[0.0; 4]; 6],
            light: Vec3::ZERO,
            range: 1.0,
        })
    }

    /// Starts 3D drawing in the frame that is being drawn. Finishes pending 2D batches first.
    pub fn begin<'a>(&'a mut self, sd: &mut SmartDraw) -> Frame3d<'a> {
        let (cmd, extent, frame) = sd.frame_target();
        // The frame now holds linear HDR light: the post chain tone maps it at the end.
        self.gfx.mark_3d_frame();
        {
            let gfx = self.gfx.clone();
            let device = gfx.device();
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: extent.width as f32,
                height: extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let scissor = vk::Rect2D { offset: vk::Offset2D::default(), extent };
            unsafe {
                device.cmd_set_viewport(cmd, 0, &[viewport]);
                device.cmd_set_scissor(cmd, 0, &[scissor]);
            }
        }
        let default_shadow_set = self.default_shadow_set;
        let env = self.default_env_set;
        let env_lod = self.default_env.mip_levels().saturating_sub(1) as f32;
        Frame3d {
            pass_scope: None,
            renderer: self,
            cmd,
            extent,
            frame,
            pass: Pass::Unlit,
            view_proj: Mat4::IDENTITY,
            camera: Vec3::ZERO,
            env,
            env_lod,
            shadow: default_shadow_set,
            shadowed: false,
            dir_params: None,
            static_shadow: false,
            ambient: 1.0,
            sky: false,
            sky_set: env,
            glass: Vec::new(),
            procedural: None,
        }
    }

    /// The buffers to draw `mesh` with: its own, or for a skinned instance, the posed vertices the
    /// skinning pass wrote for `frame` (with the mesh's index buffer and materials). Before an
    /// instance's first skinning it draws in its bind pose.
    fn buffers(&mut self, mesh: &Rc<Mesh>, skin: Option<&SkinInstance>, frame: usize) -> Result<(vk::Buffer, vk::Buffer, Vec<(u32, u32, PbrMaterial)>)> {
        let (vertices, indices, submeshes) = self.mesh(mesh)?;
        let vertices = skin.and_then(|instance| self.skinner.vertices(instance, frame)).unwrap_or(vertices);
        Ok((vertices, indices, submeshes))
    }

    /// Poses every skinned mesh in `scene` for this frame, on the GPU (a compute pass). Call from
    /// `on_pre_render`, after the scene's `update` (which advances the animations) and before the
    /// shadow maps, every frame.
    pub fn skin_meshes(&mut self, frame: &PreFrame, scene: &SceneGraph) -> Result<()> {
        let _p = crate::profile::both(frame.cmd, "skinning");
        self.skin_frame = frame.frame_index;
        let mut list = DrawList::default();
        scene.draw_meshes(&mut list);
        // The ray traced skinned meshes are posed too: the ray tracer builds from their posed vertices.
        let raytraced = scene.raytraced_skinned();
        let mut seen = std::collections::HashSet::new();
        let mut instances = Vec::new();
        for instance in list.skinned.iter().map(|item| &item.instance).chain(raytraced.iter().map(|(instance, _, _)| instance)) {
            if seen.insert(instance.id) {
                // Uploads the mesh's indices and materials, which the skinned draw uses.
                self.mesh(&instance.skinned.mesh)?;
                instances.push(instance.clone());
            }
        }
        self.skinner.record(frame.cmd, frame.frame_index, &instances)
    }

    /// The device address of `instance`'s posed vertices for the frame last posed by
    /// [`skin_meshes`](Self::skin_meshes), if it has been posed.
    pub fn posed_address(&self, instance: &SkinInstance) -> Option<u64> {
        self.skinner.posed_address(instance, self.skin_frame)
    }

    /// Lets go of `mesh`'s GPU buffers: for a mesh the scene no longer draws (one replaced by a new evaluation each frame). The
    /// buffers are freed once the frames in flight that may still read them are done; a mesh that was never drawn is just forgotten.
    pub fn release_mesh(&mut self, mesh: &Rc<Mesh>) {
        self.mesh_releases += 1;
        if let Some(gpu) = self.meshes.remove(&(Rc::as_ptr(mesh) as usize)) {
            self.retired_meshes.push((std::time::Instant::now(), gpu));
        }
        self.free_retired_meshes();
    }

    fn free_retired_meshes(&mut self) {
        const WAIT: std::time::Duration = std::time::Duration::from_millis(600);
        if self.retired_meshes.iter().all(|(at, _)| at.elapsed() < WAIT) {
            return;
        }
        let gfx = self.gfx.clone();
        for (at, gpu) in std::mem::take(&mut self.retired_meshes) {
            if at.elapsed() < WAIT {
                self.retired_meshes.push((at, gpu));
            } else {
                free_buffer(&gfx, gpu.vertices);
                free_buffer(&gfx, gpu.indices);
            }
        }
    }

    /// The GPU buffers and per-submesh materials for `mesh`, uploading it on first use.
    fn mesh(&mut self, mesh: &Rc<Mesh>) -> Result<(vk::Buffer, vk::Buffer, Vec<(u32, u32, PbrMaterial)>)> {
        let key = Rc::as_ptr(mesh) as usize;
        if !self.meshes.contains_key(&key) {
            mesh.validate()?;
            let vertex_bytes = unsafe {
                std::slice::from_raw_parts(
                    mesh.vertices.as_ptr() as *const u8,
                    mesh.vertices.len() * std::mem::size_of::<Vertex>(),
                )
            };
            let index_bytes = unsafe {
                std::slice::from_raw_parts(mesh.indices.as_ptr() as *const u8, mesh.indices.len() * 4)
            };
            let vertices = upload(&self.gfx, "mesh vertices", vertex_bytes, vk::BufferUsageFlags::VERTEX_BUFFER)?;
            let indices = upload(&self.gfx, "mesh indices", index_bytes, vk::BufferUsageFlags::INDEX_BUFFER)?;
            let submeshes = mesh.submeshes.iter().map(|s| (s.first_index, s.index_count, s.material())).collect();
            let bounds = mesh.bounds();
            self.meshes.insert(key, GpuMesh { _source: mesh.clone(), vertices, indices, submeshes, bounds });
        }
        let gpu = &self.meshes[&key];
        Ok((gpu.vertices.buffer, gpu.indices.buffer, gpu.submeshes.clone()))
    }

    /// The mesh's box in its own space, uploading the mesh first if needed.
    /// Every mesh the scene draws, with its buffers and a bounding sphere for culling. Skinned
    /// meshes animate, so they have no sphere to cull with: they are always drawn.
    /// The shadow draws of casters (meshes and skinned meshes): their buffers, material sets and bounding spheres.
    fn shadow_draws(&mut self, items: &[DrawItem], skinned: &[SkinnedDrawItem], frame_index: usize) -> Result<Vec<ShadowDraw>> {
        let mut draws = Vec::with_capacity(items.len() + skinned.len());
        for item in items {
            let (vertices, indices, submeshes) = self.buffers(&item.mesh, None, frame_index)?;
            let sphere = gpu_cull::instance_sphere(self.mesh_bounds(&item.mesh)?, item.world);
            let ranges = self.shadow_ranges(submeshes)?;
            draws.push(ShadowDraw { vertices, indices, ranges, world: item.world, sphere });
        }
        for item in skinned {
            let mesh = &item.instance.skinned.mesh;
            let (vertices, indices, submeshes) = self.buffers(mesh, Some(item.instance.as_ref()), frame_index)?;
            let ranges = self.shadow_ranges(submeshes)?;
            // Posed, it reaches past its rest pose's box: a sphere twice as wide (a figure lying down still fits).
            let sphere = match gpu_cull::instance_sphere(self.mesh_bounds(mesh)?, item.world) {
                [x, y, z, r] if r < f32::MAX => [x, y, z, r * 2.0],
                _ => [0.0, 0.0, 0.0, f32::MAX],
            };
            draws.push(ShadowDraw { vertices, indices, ranges, world: item.world, sphere });
        }
        Ok(draws)
    }

    /// The shadow ranges of a mesh's submeshes: their material sets, and their alpha masks.
    fn shadow_ranges(&mut self, submeshes: Vec<(u32, u32, PbrMaterial)>) -> Result<Vec<ShadowRange>> {
        submeshes
            .into_iter()
            .map(|(first, count, material)| {
                let mask = alpha_mask_push(material.alpha_mask);
                Ok(ShadowRange { first, count, set: self.material_set(&material)?, mask })
            })
            .collect()
    }

    fn mesh_bounds(&mut self, mesh: &Rc<Mesh>) -> Result<Option<(Vec3, Vec3)>> {
        self.mesh(mesh)?;
        Ok(self.meshes[&(Rc::as_ptr(mesh) as usize)].bounds)
    }

    /// The descriptor set holding a material's five textures, creating it on first use.
    fn material_set(&mut self, material: &PbrMaterial) -> Result<vk::DescriptorSet> {
        let now = self.gfx.frame_serial();
        if let Some((set, _)) = self.materials.get(material, now) {
            return Ok(*set);
        }
        let idle = self.materials.make_room(now).ok_or_else(|| format!("more than {MAX_MATERIALS} materials are in use at once"))?;
        for (set, buffer) in idle {
            // SAFETY: no frame in flight uses the set (see `make_room`), and the pool frees sets one by one.
            unsafe { self.gfx.device().free_descriptor_sets(self.pool, &[set])? };
            free_buffer(&self.gfx, buffer);
        }
        let inputs = [
            (&material.base_color, true, DefaultMap::BaseColor),
            (&material.normal, false, DefaultMap::Normal),
            (&material.roughness, false, DefaultMap::Roughness),
            (&material.metallic, false, DefaultMap::Metallic),
            (&material.ambient_occlusion, false, DefaultMap::Occlusion),
            (&material.emissive, true, DefaultMap::Emissive),
        ];
        let mut infos = Vec::with_capacity(inputs.len());
        for (source, srgb, kind) in inputs {
            let (view, sampler) = self.resolve(source, srgb, kind);
            infos.push(
                vk::DescriptorImageInfo::default()
                    .sampler(sampler)
                    .image_view(view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            );
        }

        let gfx = self.gfx.clone();
        let device = gfx.device();
        let layouts = [self.set_layout];
        let sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&layouts),
            )?
        };
        let set = sets[0];
        // The factors, in their own buffer (binding MATERIAL_INPUTS).
        let uniform = MaterialUniform::of(material);
        // SAFETY: MaterialUniform is repr(C) and holds only f32 values.
        let bytes = unsafe { std::slice::from_raw_parts(&uniform as *const MaterialUniform as *const u8, std::mem::size_of::<MaterialUniform>()) };
        let buffer = upload(&gfx, "material factors", bytes, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        let buffer_info = [vk::DescriptorBufferInfo::default().buffer(buffer.buffer).offset(0).range(std::mem::size_of::<MaterialUniform>() as u64)];
        let mut writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(std::slice::from_ref(info))
            })
            .collect();
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(MATERIAL_INPUTS)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&buffer_info),
        );
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        self.materials.insert(material.clone(), (set, buffer), now);
        Ok(set)
    }

    /// The view and sampler for one input: its file (loaded once, then cached), or the default
    /// texture if there is no file or it cannot be loaded.
    fn resolve(&mut self, source: &MapSource, srgb: bool, kind: DefaultMap) -> (vk::ImageView, vk::Sampler) {
        let kind = match source {
            MapSource::Default(k) => *k,
            MapSource::File(_) => kind,
        };
        if let MapSource::File(path) = source {
            let key = (path.clone(), srgb);
            if !self.textures.contains_key(&key) {
                let gfx = self.gfx.clone();
                let loaded = Tex2D::load_material(&gfx, path, srgb);
                match loaded {
                    Ok(tex) => {
                        self.textures.insert(key.clone(), tex);
                    }
                    Err(e) => eprintln!("[render3d] {e}; using the default {} instead", kind.name()),
                }
            }
            if let Some(tex) = self.textures.get(&key) {
                return (tex.view(), tex.sampler());
            }
        }
        let tex = self.defaults.get(kind);
        (tex.view(), tex.sampler())
    }

    /// The descriptor set for an environment cube map, creating it on first use.
    fn env_set(&mut self, cube: &Rc<TexCube>) -> Result<vk::DescriptorSet> {
        let key = Rc::as_ptr(cube) as usize;
        if let Some((_, set)) = self.env_sets.get(&key) {
            return Ok(*set);
        }
        let gfx = self.gfx.clone();
        let probes = (self.world_probes.view(), self.world_probes.sampler());
        let set = write_cube_set(&gfx.device(), self.pool, self.env_layout, cube.view(), cube.sampler(), probes)?;
        self.env_sets.insert(key, (cube.clone(), set));
        Ok(set)
    }

    /// Remakes the procedural sky's environment from `sky`, when the sky has changed (see [`Sky`]). Call it every frame
    /// from `on_pre_render` (the command buffer is open, outside the frame's pass), before the frame that calls
    /// [`Frame3d::use_sky`].
    pub fn update_sky(&mut self, frame: &PreFrame, sky: &Sky) -> Result<()> {
        let _p = crate::profile::both(frame.cmd, "sky cube and weather");
        if self.sky_gpu.is_none() {
            self.sky_gpu = Some(sky_render::SkyGpu::new(&self.gfx, frame.color_format)?);
            self.sky_revision = 0;
        }
        if self.sky_revision != sky.revision() {
            // The sky and its clouds (as seen from the observer): the lighting cube, and the weather maps.
            self.cloud_frame = self.cloud_frame.wrapping_add(1);
            let (block, weather) = sky.cloud_frame(self.cloud_frame);
            if let Some(gpu) = &mut self.sky_gpu {
                gpu.update(frame.cmd, frame.frame_index, &block, weather);
            }
            self.sky_revision = sky.revision();
        }
        Ok(())
    }

    /// What the clouds' passes read (once `update_sky` has made it): the noise, the weather maps and the table. For
    /// [`Clouds`](crate::Clouds).
    pub(crate) fn cloud_resources(&self) -> Option<Rc<sky_clouds::CloudResources>> {
        self.sky_gpu.as_ref().map(|gpu| gpu.resources.clone())
    }

    /// The procedural sky's environment cube (once `update_sky` has made it): what lights the scene when
    /// [`Frame3d::use_sky`] is used. For passes of your own that read the environment, such as `RayTracing`.
    pub fn sky_cube(&self) -> Option<Rc<TexCube>> {
        self.sky_gpu.as_ref().map(|gpu| gpu.cube.clone())
    }

    /// Uploads the world probes the scene's ambient light reads (see [`probes::ProbeGrid`]). `None`
    /// lights the scene without them. Every environment's descriptor set is pointed at the new ones.
    pub fn set_world_probes(&mut self, grid: Option<&probes::ProbeGrid>) -> Result<()> {
        let gfx = self.gfx.clone();
        let texture = probes::ProbeTexture::upload(&gfx, grid.unwrap_or(&probes::ProbeGrid::none()))?;
        // The GPU may still be reading the old probes in the frame in flight.
        unsafe { gfx.device().device_wait_idle()? };
        let mut old = std::mem::replace(&mut self.world_probes, texture);
        old.destroy(&gfx);
        let device = gfx.device();
        let (view, sampler) = (self.world_probes.view(), self.world_probes.sampler());
        let sets: Vec<vk::DescriptorSet> = std::iter::once(self.default_env_set).chain(self.env_sets.values().map(|(_, set)| *set)).collect();
        for set in sets {
            let info = [vk::DescriptorImageInfo::default().sampler(sampler).image_view(view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&info);
            unsafe { device.update_descriptor_sets(&[write], &[]) };
        }
        Ok(())
    }
}

impl Drop for Renderer3d {
    fn drop(&mut self) {
        let gfx = self.gfx.clone();
        let device = gfx.device();
        unsafe {
            let _ = device.device_wait_idle();
            device.destroy_pipeline(self.unlit, None);
            device.destroy_pipeline(self.glass_pipeline, None);
            device.destroy_pipeline(self.ambient, None);
            device.destroy_pipeline(self.light, None);
        }
        self.fx.destroy(&gfx);
        self.motion.destroy(&device);
        // Shadow maps free their descriptor sets when dropped, so they go before the pool.
        self.shadow_frames.clear();
        self.static_maps.clear();
        self.dir_maps.clear();
        self.dir_retired.clear();
        self.retired_cubes.clear();
        self.cube_pool.clear();
        self.retired_depths.clear();
        self.destroy_gbuffers();
        unsafe {
            device.destroy_pipeline(self.shadow_pipeline, None);
            device.destroy_pipeline(self.sky_pipeline, None);
            device.destroy_pipeline_layout(self.sky_layout, None);
            device.destroy_pipeline(self.gbuffer_pipeline, None);
            device.destroy_pipeline(self.deferred_ambient, None);
            self.culling.destroy(&gfx, self.pool);
            device.destroy_pipeline(self.deferred_light, None);
            device.destroy_pipeline_layout(self.deferred_layout, None);
            device.destroy_descriptor_set_layout(self.gbuffer_layout, None);
            device.destroy_sampler(self.gbuffer_sampler, None);
            device.destroy_pipeline(self.depth_pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_descriptor_set_layout(self.env_layout, None);
            device.destroy_descriptor_set_layout(self.shadow_layout, None);
        }
        self.world_probes.destroy(&gfx);
        for (_, buffer) in self.materials.drain() {
            free_buffer(&gfx, buffer);
        }
        for (_, mesh) in self.retired_meshes.drain(..) {
            free_buffer(&gfx, mesh.vertices);
            free_buffer(&gfx, mesh.indices);
        }
        for (_, mesh) in self.meshes.drain() {
            free_buffer(&gfx, mesh.vertices);
            free_buffer(&gfx, mesh.indices);
        }
    }
}

/// The shadow passes of one frame. Feed it to the scene's `render_shadows`, then [`finish`](Self::finish).
pub struct ShadowPass<'a> {
    /// Times the pass (until `finish`).
    profile: crate::profile::Scope,
    renderer: &'a mut Renderer3d,
    cmd: vk::CommandBuffer,
    frame: usize,
    /// The face size the current light is drawn at (see `point_resolution`).
    resolution: u32,
    /// The largest face the quality allows, and the view's size in pixels.
    cap: u32,
    screen: (f32, f32),
    /// Whether a face's render pass is open.
    open: bool,
    /// The cube maps drawn this frame, by light and layer (they are made readable at the end).
    touched: Vec<(usize, Movement)>,
    /// Whether the face begun last is drawn (false: it still holds what it was drawn with).
    face_dirty: bool,
    /// The lights whose dynamic cube is current this frame: only these are sampled.
    valid: Vec<usize>,
    /// The static face begun last is folded into the dynamic map (its light moved), and the
    /// dynamic pass begun last also draws the static meshes.
    fold_now: bool,
    include_static: bool,
    /// This frame's counts: mesh draws considered, and skipped for being outside a face's frustum.
    tested: u32,
    culled: u32,
    faces_drawn: u32,
    faces_kept: u32,
    faces_hidden: u32,
    /// The aspect ratio of the frame, so the scene can find what the camera sees.
    aspect: f32,
    view_proj: Mat4,
    /// The current face's frustum planes (from `view_proj`), for culling meshes that cannot be
    /// seen from it.
    planes: [[f32; 4]; 6],
    light: Vec3,
    range: f32,
}

impl ShadowPass<'_> {
    /// Starts one face of a light's cube: the static one (kept across frames) or this frame's
    /// dynamic one. Returns whether the face is drawn: a face whose key (the light's position and
    /// range, and its layer's version) has not changed still holds its distances, and is left as it is.
    #[allow(clippy::too_many_arguments)]
    fn begin_face(
        &mut self,
        light: usize,
        face: u32,
        position: Vec3,
        range: f32,
        layer: Movement,
        version: u64,
        static_version: u64,
        visible: bool,
    ) -> Result<bool> {
        if light >= MAX_SHADOW_MAPS as usize {
            return Err(format!("more than {MAX_SHADOW_MAPS} shadow-casting lights").into());
        }
        let gfx = self.renderer.gfx.clone();
        let device = gfx.device();
        let cmd = self.cmd;
        let resolution = self.resolution;

        // A dynamic map that holds the static meshes too (its light moved) also changes when they do.
        let version = if layer == Movement::Dynamic && self.fold_now { version ^ static_version.wrapping_mul(31) ^ 0x5F0D } else { version };
        let key: ShadowKey = (position.to_array(), range, version);
        if self.renderer.light_positions.len() <= light {
            self.renderer.light_positions.resize(light + 1, None);
            self.renderer.light_moved.resize(light + 1, false);
        }
        if layer == Movement::Static && face == 0 {
            let moved = self.renderer.light_positions[light] != Some(position.to_array());
            self.renderer.light_positions[light] = Some(position.to_array());
            self.renderer.light_moved[light] = moved;
        }
        let (pool, layout) = (self.renderer.pool, self.renderer.shadow_layout);
        let flat = (self.renderer.default_flat.view(), self.renderer.default_flat.sampler());
        let default_static = (self.renderer.default_shadow.view(), self.renderer.default_shadow.sampler());

        // The static cube: made once per light, and remade when the size changes.
        if self.renderer.static_maps.len() <= light {
            self.renderer.static_maps.resize_with(light + 1, || None);
        }
        if self.renderer.static_maps[light].as_ref().is_none_or(|m| m.resolution != resolution) {
            if let Some(old) = self.renderer.static_maps[light].take() {
                self.renderer.retired_cubes.push((FRAMES_IN_FLIGHT + 1, old));
            }
            // Its own set is not sampled (the lit passes read the dynamic cube's set), so the default stands in.
            let spare = spare_cube(&mut self.renderer.cube_pool, resolution);
            self.renderer.static_maps[light] = Some(match spare {
                Some(cube) => cube,
                None => ShadowCube::new(&gfx, resolution, pool, layout, flat, default_static)?,
            });
        }
        let static_view = self.renderer.static_maps[light].as_ref().expect("made above").sampled();

        // The dynamic cube of this frame reads the static cube, unless the light moved (then the
        // static nodes are in the dynamic cube itself, and the static cube is not read).
        let dynamic_static = if self.fold_now { default_static } else { static_view };
        // The dynamic cube of this frame, pointed at the current static cube.
        let state = &mut self.renderer.shadow_frames[self.frame];
        if state.maps.len() <= light {
            state.maps.resize_with(light + 1, || None);
        }
        if layer == Movement::Dynamic {
            if state.static_used.len() <= light {
                state.static_used.resize(light + 1, false);
            }
            state.static_used[light] = !self.fold_now;
            if state.maps[light].as_ref().is_none_or(|m| m.resolution != resolution) {
                if let Some(old) = state.maps[light].take() {
                    self.renderer.retired_cubes.push((FRAMES_IN_FLIGHT + 1, old));
                }
                let spare = spare_cube(&mut self.renderer.cube_pool, resolution);
                state.maps[light] = Some(match spare {
                    Some(cube) => cube,
                    None => ShadowCube::new(&gfx, resolution, pool, layout, flat, dynamic_static)?,
                });
            }
            state.maps[light].as_ref().expect("made above").set_static_view(device, dynamic_static);
            if !self.valid.contains(&light) {
                self.valid.push(light);
            }
        }
        let depth = state.depth.as_ref().expect("created in begin_shadows");
        let cube: &mut ShadowCube = match layer {
            Movement::Static => self.renderer.static_maps[light].as_mut().expect("made above"),
            Movement::Dynamic => state.maps[light].as_mut().expect("made above"),
        };

        // A moving light's static nodes are drawn into its dynamic map this frame (the static map
        // is left as it was); the dynamic map then gets the static nodes, and the static map is
        // not read (see the dynamic cube's set below).
        if layer == Movement::Static {
            self.fold_now = self.renderer.light_moved[light];
        }
        // A face the camera cannot see is left as it is, once its cube holds something (the first
        // frame draws every face, so no face is ever read before it was drawn).
        if !visible && cube.initialized {
            self.faces_hidden += 1;
            return Ok(false);
        }
        // A face drawn with this key already holds these distances: leave it.
        if cube.keys[face as usize] == Some(key) {
            self.faces_kept += 1;
            return Ok(false);
        }
        if layer == Movement::Static && self.fold_now {
            self.faces_kept += 1;
            return Ok(false);
        }
        self.faces_drawn += 1;
        cube.keys[face as usize] = Some(key);

        unsafe {
            if !self.touched.contains(&(light, layer)) {
                // Some faces are written this frame; the others keep what they hold, so the old
                // contents must survive the layout change (UNDEFINED would discard them).
                let (old_layout, src_stage) = if cube.initialized {
                    (vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::FRAGMENT_SHADER)
                } else {
                    (vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags2::NONE)
                };
                shadow_barrier(
                    device,
                    cmd,
                    cube.image(),
                    vk::ImageAspectFlags::COLOR,
                    6,
                    (old_layout, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
                    (src_stage, vk::AccessFlags2::NONE),
                    (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                );
                self.touched.push((light, layer));
            }
            // Every face shares this depth buffer: wait for the previous face's depth tests and
            // writes before this face clears it (write after write).
            let fragment_tests = vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
            shadow_barrier(
                device,
                cmd,
                depth.image(),
                vk::ImageAspectFlags::DEPTH,
                1,
                (vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL),
                (fragment_tests, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
                (
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                ),
            );

            let color = [vk::RenderingAttachmentInfo::default()
                .image_view(cube.face_views[face as usize])
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [1.0; 4] } })];
            let depth_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(depth.view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
            let info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: resolution, height: resolution } })
                .layer_count(1)
                .color_attachments(&color)
                .depth_attachment(&depth_attachment);
            device.cmd_begin_rendering(cmd, &info);
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: resolution as f32,
                height: resolution as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let scissor = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: resolution, height: resolution } };
            device.cmd_set_viewport(cmd, 0, &[viewport]);
            device.cmd_set_scissor(cmd, 0, &[scissor]);
        }
        self.open = true;
        self.light = position;
        self.range = range;
        Ok(true)
    }

    fn end_face(&mut self) {
        if self.open {
            let device = self.renderer.gfx.device();
            unsafe { device.cmd_end_rendering(self.cmd) };
            self.open = false;
        }
    }

    /// Ends the last face and makes every cube map drawn this frame readable by the lit passes.
    pub fn finish(mut self) {
        let _done = &self.profile; // (dropped with the pass)
        self.end_face();
        let gfx = self.renderer.gfx.clone();
        let device = gfx.device();
        for &(light, layer) in &self.touched {
            let cube: Option<&mut ShadowCube> = match layer {
                Movement::Static => self.renderer.static_maps.get_mut(light).and_then(|c| c.as_mut()),
                Movement::Dynamic => self.renderer.shadow_frames[self.frame].maps.get_mut(light).and_then(|c| c.as_mut()),
            };
            if let Some(cube) = cube {
                unsafe {
                    shadow_barrier(
                        device,
                        self.cmd,
                        cube.image(),
                        vk::ImageAspectFlags::COLOR,
                        6,
                        (vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                        (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                        (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                    );
                }
                cube.initialized = true;
            }
        }
        self.touched.clear();
        self.renderer.shadow_stats = ShadowCullStats {
            tested: self.tested,
            culled: self.culled,
            faces_drawn: self.faces_drawn,
            faces_kept: self.faces_kept,
            faces_hidden: self.faces_hidden,
        };
        if std::env::var("SHADOW_DEBUG").is_ok_and(|v| v != "0") {
            println!("[shadow pass] frame slot {} drawn {} kept {} hidden {} culled {}/{}", self.frame, self.faces_drawn, self.faces_kept, self.faces_hidden, self.culled, self.tested);
        }
        let valid = std::mem::take(&mut self.valid);
        self.renderer.shadow_frames[self.frame].written = valid;
    }

    fn draw(&mut self, mesh: &Rc<Mesh>, world: Mat4, skin: Option<&SkinInstance>) -> Result<()> {
        let (vertices, indices, submeshes) = self.renderer.buffers(mesh, skin, self.frame)?;
        let gfx = self.renderer.gfx.clone();
        let device = gfx.device();
        let cmd = self.cmd;
        let push = PushData {
            model: world.to_cols_array(),
            view_proj: self.view_proj.to_cols_array(),
            camera: [self.light.x, self.light.y, self.light.z, 0.0],
            light: [0.0; 4],
            light_color: [0.0; 4],
            params: [0.0, self.range, 0.0, 0.0],
            shadow: [0.0; 4],
            cascade_mid: [0.0; 4],
            cascade_far: [0.0; 4],
            material: [0.0; 4],
        };
        unsafe {
            device.cmd_bind_vertex_buffers(cmd, 0, &[vertices], &[0]);
            device.cmd_bind_index_buffer(cmd, indices, 0, vk::IndexType::UINT32);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.renderer.shadow_pipeline);
            device.cmd_push_constants(
                cmd,
                self.renderer.pipeline_layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                push_bytes(&push),
            );
            for (first, count, material) in submeshes {
                // A lamp's own fixture does not shadow its light (it would hide the whole room).
                if material.emits() {
                    continue;
                }
                let set = self.renderer.material_set(&material)?;
                let mut push = push;
                push.material = alpha_mask_push(material.alpha_mask);
                device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.renderer.pipeline_layout, 0, &[set], &[]);
                device.cmd_push_constants(
                    cmd,
                    self.renderer.pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    push_bytes(&push),
                );
                device.cmd_draw_indexed(cmd, count, 1, first, 0, 0);
            }
        }
        Ok(())
    }
}

impl RenderSink for ShadowPass<'_> {
    fn set_camera(&mut self, view: Mat4, projection: Mat4) {
        self.view_proj = projection * view;
        self.planes = gpu_cull::frustum_planes(self.view_proj);
    }

    fn begin_pass(&mut self, pass: Pass) {
        self.end_face();
        self.face_dirty = false;
        self.include_static = false;
        if let Pass::Shadow { light, face, position, range, layer, version, static_version, visible, resolution } = pass {
            if face == 0 && layer == Movement::Static {
                self.resolution = self.point_resolution(light, resolution);
            }
            match self.begin_face(light, face, position, range, layer, version, static_version, visible) {
                Ok(dirty) => self.face_dirty = dirty,
                Err(e) => eprintln!("[render3d] shadow face could not start: {e}"),
            }
            if layer == Movement::Dynamic {
                self.include_static = self.fold_now;
            }
        }
    }

    fn wants_meshes(&self) -> bool {
        self.face_dirty
    }

    fn includes_static_meshes(&self) -> bool {
        self.include_static
    }

    fn view_aspect(&self) -> Option<f32> {
        Some(self.aspect)
    }

    fn view_size(&self) -> Option<(f32, f32)> {
        Some(self.screen)
    }

    fn draw_mesh(&mut self, mesh: &Rc<Mesh>, world: Mat4) {
        if self.open {
            // A mesh wholly outside this face's frustum cannot cast into it: skip it.
            self.tested += 1;
            if shadow_culling_enabled() {
            if let Ok(bounds) = self.renderer.mesh_bounds(mesh) {
                let sphere = gpu_cull::instance_sphere(bounds, world);
                if !gpu_cull::sphere_visible(&self.planes, sphere) {
                    self.culled += 1;
                    return;
                }
            }
            }
            if let Err(e) = self.draw(mesh, world, None) {
                eprintln!("[render3d] could not draw '{}' into a shadow map: {e}", mesh.name);
            }
        }
    }

    fn draw_skinned(&mut self, instance: &Rc<SkinInstance>, world: Mat4) {
        if self.open {
            if let Err(e) = self.draw(&instance.skinned.mesh, world, Some(instance)) {
                eprintln!("[render3d] could not draw '{}' into a shadow map: {e}", instance.skinned.name);
            }
        }
    }
}

/// One frame's 3D drawing. Implements [`RenderSink`]: pass it to `SceneGraph::render`.
pub struct Frame3d<'a> {
    /// Times the pass being drawn (each ends when the next begins, or with the frame).
    pass_scope: Option<crate::profile::Scope>,
    renderer: &'a mut Renderer3d,
    cmd: vk::CommandBuffer,
    /// The size of the picture drawn (the jitter is in its pixels).
    extent: vk::Extent2D,
    frame: usize,
    pass: Pass,
    view_proj: Mat4,
    camera: Vec3,
    /// Descriptor set of the environment cube map in use.
    env: vk::DescriptorSet,
    /// The environment's highest mip level, used to blur it for diffuse light and rough
    /// reflections.
    env_lod: f32,
    /// Descriptor set of the shadow map for the current light (or the fully lit default).
    shadow: vk::DescriptorSet,
    /// Whether the current light has a shadow map.
    shadowed: bool,
    /// For a directional light with maps: its cascades' windows and depth range (see
    /// `DirLight::lit_params`).
    dir_params: Option<[f32; 4 * CASCADES + 5]>,
    /// For a point light: whether its static cube map is read (it goes in the push constants).
    static_shadow: bool,
    /// Scale of the ambient (environment) lighting: 1 by default, 0 for direct light only.
    ambient: f32,
    /// Whether an environment was set with `use_environment` or `show_sky`, so the sky can be drawn.
    sky: bool,
    /// The glass surfaces of this frame, recorded in the ambient pass and drawn by `draw_glass`.
    glass: Vec<GlassDraw>,
    /// The environment the sky is drawn from: the lighting's, or one set with `show_sky`.
    sky_set: vk::DescriptorSet,
    /// The procedural sky of `use_sky`, drawn by `draw_sky` in place of the environment's.
    procedural: Option<sky::SkyParams>,
}

impl Frame3d<'_> {
    /// Draws the frame's culled static meshes for one forward pass (see `gpu_cull.rs`): the same
    /// instanced draws in the unlit, ambient or light pass, with that pass's pipeline.
    fn draw_forward_plan(&mut self, pass: Pass) -> Result<()> {
        let (pipeline, mode, light) = match pass {
            Pass::Unlit => (self.renderer.culling.forward_unlit, 2.0, None),
            Pass::Ambient => (self.renderer.culling.forward_ambient, 0.0, None),
            Pass::Light(data) => (self.renderer.culling.forward_light, 1.0, Some(data)),
            Pass::Shadow { .. } => return Ok(()),
        };
        // The same push constants as a direct draw (see `draw`): the instance supplies the model.
        let mut push = self.deferred_push(mode, light);
        push.model = [0.0; 16];
        push.view_proj = self.view_proj.to_cols_array();
        let plan = self.renderer.forward_plan.take();
        let result = match &plan {
            Some(forward) => self.renderer.draw_plan(self.cmd, &forward.plan, pipeline, &push, self.env, self.shadow),
            None => Ok(()),
        };
        self.renderer.forward_plan = plan;
        result
    }

    /// Lights the frame from the G-buffer, over the whole screen: the ambient term, or one light.
    /// The light's shadow set and parameters are already in place (see `begin_pass`).
    fn draw_deferred(&mut self, pass: Pass) -> Result<()> {
        let (pipeline, push) = match pass {
            Pass::Unlit => (self.renderer.deferred_ambient, self.deferred_push(2.0, None)),
            Pass::Ambient => (self.renderer.deferred_ambient, self.deferred_push(0.0, None)),
            Pass::Light(data) => (self.renderer.deferred_light, self.deferred_push(1.0, Some(data))),
            Pass::Shadow { .. } => return Ok(()),
        };
        let gbuffer = self.renderer.gbuffer_set(self.frame).ok_or("this frame has no G-buffer (call render_gbuffer in on_pre_render)")?;
        let gfx = self.renderer.gfx.clone();
        let device = gfx.device();
        let cmd = self.cmd;
        let sets = [gbuffer, self.env, self.shadow];
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.renderer.deferred_layout, 0, &sets, &[]);
            device.cmd_push_constants(cmd, self.renderer.deferred_layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, push_bytes(&push));
            // One full-viewport triangle, with no vertex buffer.
            device.cmd_draw(cmd, 3, 1, 0, 0);
        }
        Ok(())
    }

    /// The push constants of a lighting pass. `model` is the inverse of the camera's
    /// view-projection (the lighting rebuilds world positions with it). `mode`: 0 ambient, 1 one
    /// light, 2 no lights.
    fn deferred_push(&self, mode: f32, light: Option<LightData>) -> PushData {
        let quality = self.renderer.quality.shadows;
        let mut push = PushData {
            model: self.view_proj.inverse().to_cols_array(),
            view_proj: [0.0; 16],
            camera: [self.camera.x, self.camera.y, self.camera.z, 0.0],
            light: [0.0; 4],
            light_color: [0.0; 4],
            params: [mode, 0.0, self.env_lod, self.ambient],
            shadow: [0.0; 4],
            cascade_mid: [0.0; 4],
            cascade_far: [0.0; 4],
            material: [0.0; 4],
        };
        if let Some(data) = light {
            let p = data.position_or_direction;
            let kind = if data.kind.is_local() { 1.0 } else { 0.0 };
            push.light = [p.x, p.y, p.z, kind];
            push.light_color = [data.color.x, data.color.y, data.color.z, data.intensity];
            push.params = [1.0, data.range.min(1.0e6), self.env_lod, 0.0];
            push.shadow = [if self.shadowed { 1.0 } else { 0.0 }, quality.pcf_samples() as f32, quality.pcf_radius(), 2.0 / self.point_face_resolution(data.shadow_index)];
            if let Some(p) = self.dir_params {
                push.camera[3] = p[0];
                push.params[1] = p[1];
                push.params[3] = p[2];
                push.shadow = [quality.pcf_samples() as f32, p[12], p[13], p[3]];
                push.light = [p[14], p[15], p[16], 0.0];
                push.cascade_mid = [p[4], p[5], p[6], p[7]];
                push.cascade_far = [p[8], p[9], p[10], p[11]];
            } else if data.kind.is_local() {
                // cascade_mid.x: 1 when the static cube map is read for this point light (see the shaders).
                push.cascade_mid[0] = if self.static_shadow { 1.0 } else { 0.0 };
                push.cascade_mid[1] = data.radius;
                // Spot lights: cascade_mid.z the cosine of the inner angle, .w 1; cascade_far the direction it shines
                // and the cosine of the outer angle (see the cone in the shaders).
                if data.kind == LightKind::Spot {
                    push.cascade_mid[2] = data.cone[0];
                    push.cascade_mid[3] = 1.0;
                    push.cascade_far = [data.direction.x, data.direction.y, data.direction.z, data.cone[1]];
                }
            }
        }
        push
    }

    /// Scales the ambient lighting (the environment's diffuse light and reflections) for this
    /// frame: 1 by default, 0 leaves only the lights' direct contribution.
    pub fn set_ambient(&mut self, strength: f32) {
        self.ambient = strength.max(0.0);
    }

    /// Lights this frame with an environment: image-based lighting in the ambient pass, reflections
    /// on metallic and rough surfaces. It also sets the sky that [`draw_sky`](Self::draw_sky)
    /// draws, from the same cube map. Frames default to a flat grey environment and no sky.
    pub fn use_environment(&mut self, environment: &Environment) -> Result<()> {
        let cube = environment.cube();
        self.env = self.renderer.env_set(cube)?;
        self.env_lod = cube.mip_levels().saturating_sub(1) as f32;
        self.sky = true;
        self.sky_set = self.env;
        Ok(())
    }

    /// Lights this frame with the procedural sky (see [`Sky`]) and sets it to be drawn by [`draw_sky`](Self::draw_sky):
    /// the ambient light and the reflections come from the sky's environment cube, which follows the sun. Call
    /// [`Renderer3d::update_sky`] first in the frame (from `on_pre_render`).
    pub fn use_sky(&mut self, sky: &Sky) -> Result<()> {
        let cube = self.renderer.sky_gpu.as_ref().ok_or("call Renderer3d::update_sky before use_sky")?.cube.clone();
        self.env = self.renderer.env_set(&cube)?;
        self.env_lod = cube.mip_levels().saturating_sub(1) as f32;
        self.sky = false;
        self.procedural = Some(sky.params());
        Ok(())
    }

    /// Sets the sky from `environment` without lighting the meshes with it: the lighting keeps the
    /// environment it had (the flat grey one unless `use_environment` set another). For showing a
    /// sky that the scene is not lit by.
    pub fn show_sky(&mut self, environment: &Environment) -> Result<()> {
        self.sky_set = self.renderer.env_set(environment.cube())?;
        self.sky = true;
        Ok(())
    }

    /// Draws the glass of this frame: the surfaces whose material has transmission, blended over the
    /// opaque surfaces and tested against their depth. Call it after the scene, like
    /// [`draw_sky`](Self::draw_sky). Glass is drawn over what is there, not refracted (no screen-space
    /// refraction yet).
    pub fn draw_glass(&mut self) -> Result<()> {
        self.pass_scope = None;
        let _p = crate::profile::both(self.cmd, "glass");
        let glass = std::mem::take(&mut self.glass);
        if glass.is_empty() {
            return Ok(());
        }
        let gfx = self.renderer.gfx.clone();
        let device = gfx.device();
        let cmd = self.cmd;
        unsafe { device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.renderer.glass_pipeline) };
        for draw in &glass {
            let push = PushData {
                model: draw.world.to_cols_array(),
                view_proj: self.view_proj.to_cols_array(),
                camera: [self.camera.x, self.camera.y, self.camera.z, 0.0],
                light: [0.0; 4],
                light_color: [0.0; 4],
                // The environment lights the glass's reflection: an ambient pass with full strength.
                params: [0.0, 0.0, self.env_lod, 1.0],
                shadow: [0.0; 4],
                cascade_mid: [0.0; 4],
                cascade_far: [0.0; 4],
                material: [0.0; 4],
            };
            let sets = [draw.set, self.env, self.renderer.default_shadow_set];
            unsafe {
                device.cmd_bind_vertex_buffers(cmd, 0, &[draw.vertices], &[0]);
                device.cmd_bind_index_buffer(cmd, draw.indices, 0, vk::IndexType::UINT32);
                device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.renderer.pipeline_layout, 0, &sets, &[]);
                device.cmd_push_constants(cmd, self.renderer.pipeline_layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, push_bytes(&push));
                device.cmd_draw_indexed(cmd, draw.count, 1, draw.first, 0, 0);
            }
        }
        Ok(())
    }

    /// Draws the sky: the environment set by [`use_environment`](Self::use_environment), seen in
    /// each pixel's direction at full resolution. Call it after the scene (`SceneGraph::render`),
    /// which sets the camera: the sky only fills the pixels that no mesh covers. Draws nothing when
    /// no environment is set.
    /// Draws effects (see [`crate::scene::fx`]) over the lit scene, after the sky: the batch's world-space sprites and
    /// ribbons blended with the scene's depth, then its overlay (flares) over everything. `time` scrolls the water.
    pub fn draw_fx(&mut self, batch: &crate::scene::fx::FxBatch, light: &crate::scene::fx::FxLight, time: f32) -> Result<()> {
        self.pass_scope = None;
        let _p = crate::profile::both(self.cmd, "fx");
        let gfx = self.renderer.gfx.clone();
        self.renderer.fx.draw(&gfx, self.cmd, self.frame, self.view_proj, self.camera, time, light, batch)
    }

    pub fn draw_sky(&mut self) -> Result<()> {
        self.pass_scope = None;
        let _p = crate::profile::both(self.cmd, "sky draw");
        if self.procedural.is_some() {
            // The procedural sky: the atmosphere, suns, moons and stars, from the frame's block (made by `update_sky`).
            let Some(gpu) = self.renderer.sky_gpu.as_ref() else { return Ok(()) };
            let gfx = self.renderer.gfx.clone();
            let device = gfx.device();
            let push = sky_render::DrawPush { inverse_view_proj: self.view_proj.inverse().to_cols_array() };
            unsafe {
                device.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::GRAPHICS, gpu.draw);
                device.cmd_bind_descriptor_sets(self.cmd, vk::PipelineBindPoint::GRAPHICS, gpu.draw_layout, 0, &[gpu.draw_sets[self.frame % gpu.draw_sets.len()]], &[]);
                device.cmd_push_constants(self.cmd, gpu.draw_layout, vk::ShaderStageFlags::FRAGMENT, 0, sky_clouds::as_bytes(&push));
                device.cmd_draw(self.cmd, 3, 1, 0, 0);
            }
            return Ok(());
        }
        if !self.sky {
            return Ok(());
        }
        let gfx = self.renderer.gfx.clone();
        let device = gfx.device();
        let cmd = self.cmd;
        let inverse = self.view_proj.inverse().to_cols_array();
        // SAFETY: `inverse` is 16 f32 values, and the push constant is 64 bytes (see `sky.frag`).
        let bytes = unsafe { std::slice::from_raw_parts(inverse.as_ptr().cast::<u8>(), std::mem::size_of_val(&inverse)) };
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.renderer.sky_pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.renderer.sky_layout, 0, &[self.sky_set], &[]);
            device.cmd_push_constants(cmd, self.renderer.sky_layout, vk::ShaderStageFlags::FRAGMENT, 0, bytes);
            // One full-viewport triangle, with no vertex buffer.
            device.cmd_draw(cmd, 3, 1, 0, 0);
        }
        Ok(())
    }

    fn draw(&mut self, mesh: &Rc<Mesh>, world: Mat4, skin: Option<&SkinInstance>) -> Result<()> {
        let (vertices, indices, submeshes) = self.renderer.buffers(mesh, skin, self.frame)?;
        let gfx = self.renderer.gfx.clone();
        let device = gfx.device();
        let cmd = self.cmd;
        // Glass is drawn after the opaque surfaces (see draw_glass): record it once, in the ambient pass.
        if matches!(self.pass, Pass::Ambient) && !self.renderer.deferred {
            for (first, count, material) in &submeshes {
                if material.factors.transmission > 0.0 {
                    let set = self.renderer.material_set(material)?;
                    self.glass.push(GlassDraw { vertices, indices, first: *first, count: *count, set, world });
                }
            }
        }

        if self.renderer.deferred {
            // The meshes are in the G-buffer already (see deferred.rs): the lighting draws the rest.
            return Ok(());
        }
        if skin.is_none() && self.renderer.forward_plan.is_some() {
            // The static meshes are drawn by the culled plan (see `draw_forward_plan`).
            return Ok(());
        }
        let (pipeline, light) = match self.pass {
            Pass::Unlit => (self.renderer.unlit, None),
            Pass::Ambient => (self.renderer.ambient, None),
            Pass::Light(data) => (self.renderer.light, Some(data)),
            Pass::Shadow { .. } => return Ok(()), // drawn by the shadow pass, not here
        };
        let quality = self.renderer.quality.shadows;
        let mut push = PushData {
            model: world.to_cols_array(),
            view_proj: self.view_proj.to_cols_array(),
            camera: [self.camera.x, self.camera.y, self.camera.z, 0.0],
            light: [0.0; 4],
            light_color: [0.0; 4],
            params: [0.0, 0.0, self.env_lod, self.ambient],
            shadow: [0.0; 4],
            cascade_mid: [0.0; 4],
            cascade_far: [0.0; 4],
            material: [0.0; 4],
        };
        if let Some(data) = light {
            let p = data.position_or_direction;
            let kind = if data.kind.is_local() { 1.0 } else { 0.0 };
            push.light = [p.x, p.y, p.z, kind];
            // rgb: diffuse colour; a: intensity.
            push.light_color = [data.color.x, data.color.y, data.color.z, data.intensity];
            // x: light pass flag; y: range (point lights).
            push.params = [1.0, data.range.min(1.0e6), self.env_lod, 0.0];
            push.shadow = [
                if self.shadowed { 1.0 } else { 0.0 },
                quality.pcf_samples() as f32,
                quality.pcf_radius(),
                2.0 / self.point_face_resolution(data.shadow_index),
            ];
            if let Some(p) = self.dir_params {
                // Directional cascades: their windows and the shared depth range (see mesh_pbr.frag).
                push.camera[3] = p[0];
                push.params[1] = p[1];
                push.params[3] = p[2];
                push.shadow = [quality.pcf_samples() as f32, p[12], p[13], p[3]];
                push.light = [p[14], p[15], p[16], 0.0];
                push.cascade_mid = [p[4], p[5], p[6], p[7]];
                push.cascade_far = [p[8], p[9], p[10], p[11]];
            } else if data.kind.is_local() {
                // cascade_mid.x: 1 when the static cube map is read for this point light (see the shaders);
                // cascade_mid.y: the light's radius (0 for a point; see shadow_visibility).
                push.cascade_mid[0] = if self.static_shadow { 1.0 } else { 0.0 };
                push.cascade_mid[1] = data.radius;
                // Spot lights: cascade_mid.z the cosine of the inner angle, .w 1; cascade_far the direction it shines
                // and the cosine of the outer angle (see the cone in the shaders).
                if data.kind == LightKind::Spot {
                    push.cascade_mid[2] = data.cone[0];
                    push.cascade_mid[3] = 1.0;
                    push.cascade_far = [data.direction.x, data.direction.y, data.direction.z, data.cone[1]];
                }
            }
        }

        unsafe {
            device.cmd_bind_vertex_buffers(cmd, 0, &[vertices], &[0]);
            device.cmd_bind_index_buffer(cmd, indices, 0, vk::IndexType::UINT32);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
        }
        for (first, count, material) in submeshes {
            // Glass is drawn by draw_glass, not here.
            if material.factors.transmission > 0.0 && !self.renderer.deferred {
                continue;
            }
            let set = self.renderer.material_set(&material)?;
            let mut push = push;
            push.material = alpha_mask_push(material.alpha_mask);
            // SHADOW_VIS=1: the debug view of the point lights' shadows (see mesh_pbr.frag).
            push.material[2] = if shadow_vis_debug() { 1.0 } else { 0.0 };
            let sets = [set, self.env, self.shadow];
            unsafe {
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.renderer.pipeline_layout,
                    0,
                    &sets,
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.renderer.pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    push_bytes(&push),
                );
                device.cmd_draw_indexed(cmd, count, 1, first, 0, 0);
            }
        }
        Ok(())
    }
}

impl RenderSink for Frame3d<'_> {
    fn set_camera(&mut self, view: Mat4, projection: Mat4) {
        // The camera is nudged by the sub-pixel jitter (the temporal anti-aliasing's).
        let projection = self.renderer.jittered(projection, self.extent);
        self.view_proj = projection * view;
        self.camera = view.inverse().w_axis.truncate();
    }

    fn begin_pass(&mut self, pass: Pass) {
        self.pass_scope = None;
        self.pass_scope = Some(crate::profile::both(
            self.cmd,
            match pass {
                Pass::Ambient => "ambient pass",
                Pass::Light(data) if data.kind.is_local() => "point light pass",
                Pass::Light(_) => "sun/moon light pass",
                _ => "unlit pass",
            },
        ));
        self.pass = pass;
        // Each light uses its own shadow map: point lights the cube this frame wrote for them,
        // directional lights their (kept) variance map.
        let state = &self.renderer.shadow_frames[self.frame];
        let (set, dir_params) = match pass {
            Pass::Light(data) if data.kind.is_local() => (
                data.shadow_index
                    .filter(|i| state.written.contains(i))
                    .and_then(|i| state.maps.get(i))
                    .and_then(|m| m.as_ref())
                    .map(|m| m.set),
                None,
            ),
            Pass::Light(data) => match data.shadow_index.and_then(|i| self.renderer.dir_maps.get(&i)) {
                Some(light) if light.ready() => (Some(light.lit_set), Some(light.lit_params())),
                _ => (None, None),
            },
            _ => (None, None),
        };
        self.shadow = set.unwrap_or(self.renderer.default_shadow_set);
        self.shadowed = set.is_some();
        self.dir_params = dir_params;
        self.static_shadow = match pass {
            Pass::Light(data) if data.kind.is_local() => {
                data.shadow_index.and_then(|i| state.static_used.get(i).copied()).unwrap_or(false)
            }
            _ => false,
        };
        // SHADOW_DEBUG=1: once per light, what its point shadow is (for finding lamps that are occluded).
        if let Pass::Light(data) = pass {
            if data.kind.is_local() && std::env::var("SHADOW_DEBUG").is_ok_and(|v| v != "0") {
                let written = data.shadow_index.is_some_and(|i| state.written.contains(&i));
                let static_used = self.static_shadow;
                let pos = data.position_or_direction;
                println!(
                    "[shadow] light index {:?} at ({:.4},{:.4},{:.4}) range {:.1}: shadowed {} written {} static {}",
                    data.shadow_index, pos.x, pos.y, pos.z, data.range, self.shadowed, written, static_used
                );
            }
        }
        if self.renderer.deferred {
            if let Err(e) = self.draw_deferred(pass) {
                eprintln!("[render3d] could not light the frame (deferred): {e}");
            }
        } else if self.renderer.forward_plan.is_some() {
            if let Err(e) = self.draw_forward_plan(pass) {
                eprintln!("[render3d] could not draw the culled meshes: {e}");
            }
        }
    }

    fn draw_mesh(&mut self, mesh: &Rc<Mesh>, world: Mat4) {
        if let Err(e) = self.draw(mesh, world, None) {
            eprintln!("[render3d] could not draw '{}': {e}", mesh.name);
        }
    }

    fn draw_skinned(&mut self, instance: &Rc<SkinInstance>, world: Mat4) {
        if let Err(e) = self.draw(&instance.skinned.mesh, world, Some(instance)) {
            eprintln!("[render3d] could not draw '{}': {e}", instance.skinned.name);
        }
    }

    fn wants_meshes(&self) -> bool {
        // Deferred: the meshes are in the G-buffer, and the lighting passes draw none. Forward with
        // GPU culling: the static meshes come from the plan; only skinned meshes need the walk.
        !self.renderer.deferred && self.renderer.forward_plan.as_ref().is_none_or(|p| p.has_skinned)
    }
}

/// Whether point shadows skip the meshes outside each cube face's frustum. On by default;
/// `SHADOW_CULL=0` turns it off (for measuring the difference).
fn shadow_culling_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SHADOW_CULL").map_or(true, |v| v != "0"))
}

/// A descriptor set holding one cube map: its view and sampler, in binding 0.
pub(super) fn write_cube_set(
    device: &Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
    view: vk::ImageView,
    sampler: vk::Sampler,
    probes: (vk::ImageView, vk::Sampler),
) -> Result<vk::DescriptorSet> {
    let layouts = [layout];
    let sets = unsafe {
        device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts))?
    };
    let set = sets[0];
    let cube = [vk::DescriptorImageInfo::default()
        .sampler(sampler)
        .image_view(view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let world = [vk::DescriptorImageInfo::default()
        .sampler(probes.1)
        .image_view(probes.0)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let writes = [
        vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&cube),
        vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&world),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
    Ok(set)
}

/// A light's shadow set: a cube map in binding 0 (point lights) and the cascades' variance maps,
/// near to far, in bindings 1 to 3 (directional lights). Each light reads its own kind; the others
/// hold defaults.
pub(super) fn write_shadow_set(
    device: &Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
    cube: (vk::ImageView, vk::Sampler),
    flats: [(vk::ImageView, vk::Sampler); CASCADES],
    static_cube: (vk::ImageView, vk::Sampler),
    clouds: (vk::ImageView, vk::Sampler),
) -> Result<vk::DescriptorSet> {
    let layouts = [layout];
    let sets = unsafe {
        device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts))?
    };
    let set = sets[0];
    let image = |(view, sampler): (vk::ImageView, vk::Sampler)| {
        [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]
    };
    // (Binding 5: the clouds' shadows; a white texture where there is nothing to shadow.)
    let infos: Vec<_> = std::iter::once(image(cube)).chain(flats.into_iter().map(image)).chain(std::iter::once(image(static_cube))).chain(std::iter::once(image(clouds))).collect();
    let writes: Vec<_> = infos
        .iter()
        .enumerate()
        .map(|(binding, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(binding as u32)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(info)
        })
        .collect();
    unsafe { device.update_descriptor_sets(&writes, &[]) };
    Ok(set)
}

/// A layout transition for `layers` layers of an image, with synchronization2.
#[allow(clippy::too_many_arguments)]
unsafe fn shadow_barrier(
    device: &Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    layers: u32,
    (old_layout, new_layout): (vk::ImageLayout, vk::ImageLayout),
    (src_stage, src_access): (vk::PipelineStageFlags2, vk::AccessFlags2),
    (dst_stage, dst_access): (vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layers,
        })];
    let dependency = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
}

fn upload(gfx: &Graphics, name: &str, bytes: &[u8], usage: vk::BufferUsageFlags) -> Result<GpuBuffer> {
    let device = gfx.device();
    let size = bytes.len().max(4) as u64;
    let buffer = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?
    };
    let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mut allocation = gfx.allocate(name, reqs, MemoryLocation::CpuToGpu, true)?;
    unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())? };
    if !bytes.is_empty() {
        allocation.mapped_slice_mut().ok_or("buffer memory is not host-visible")?[..bytes.len()].copy_from_slice(bytes);
    }
    Ok(GpuBuffer { buffer, allocation: Some(allocation) })
}

fn free_buffer(gfx: &Graphics, mut buffer: GpuBuffer) {
    let device = gfx.device();
    unsafe { device.destroy_buffer(buffer.buffer, None) };
    if let Some(allocation) = buffer.allocation.take() {
        gfx.free(allocation);
    }
}

fn create_shader(device: &Device, spv: &[u8]) -> Result<vk::ShaderModule> {
    let words = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
    Ok(unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)? })
}

/// One graphics pipeline for a pass kind. The depth test and blending differ per kind; the
/// vertex layout and dynamic viewport are shared.
fn make_pipeline(
    device: &Device,
    layout: vk::PipelineLayout,
    color_format: vk::Format,
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
    kind: Kind,
) -> Result<vk::Pipeline> {
    // Ambient, unlit and shadow passes write depth; a light pass only tests against it (equal), so
    // it adds only on the surface the ambient pass drew.
    let depth = match kind {
        Kind::Light => (vk::CompareOp::EQUAL, false),
        _ => (vk::CompareOp::LESS, true),
    };
    build_pipeline(device, layout, vert, Some(frag), true, Some(color_format), Some(depth), kind == Kind::Light, vk::SampleCountFlags::TYPE_1)
}

/// The directional shadow map's depth pass: meshes, depth only (no fragment shader, no colour),
/// multisampled.
/// The glass pipeline: the scene's vertices, drawn after the opaque surfaces. It tests against their
/// depth and writes none, so glass behind glass still blends.
fn make_glass_pipeline(device: &Device, layout: vk::PipelineLayout, color_format: vk::Format, vert: vk::ShaderModule, frag: vk::ShaderModule) -> Result<vk::Pipeline> {
    build_pipeline_blend(device, layout, vert, Some(frag), true, &[color_format], Some((vk::CompareOp::LESS_OR_EQUAL, false)), Blend::Glass, vk::SampleCountFlags::TYPE_1)
}

fn make_depth_pipeline(device: &Device, layout: vk::PipelineLayout, vert: vk::ShaderModule, frag: vk::ShaderModule) -> Result<vk::Pipeline> {
    // The fragment stage only discards the cut-outs of alpha-masked surfaces (depth_mask.frag).
    build_pipeline(device, layout, vert, Some(frag), true, None, Some((vk::CompareOp::LESS, true)), false, vk::SampleCountFlags::TYPE_1)
}

/// The sky: one full-viewport triangle at the far plane, into the frame's colour. It passes only
/// where nothing closer was drawn (depth equal to the cleared far value), and writes no depth.
fn make_sky_pipeline(device: &Device, layout: vk::PipelineLayout, color_format: vk::Format, vert: vk::ShaderModule, frag: vk::ShaderModule) -> Result<vk::Pipeline> {
    build_pipeline(device, layout, vert, Some(frag), false, Some(color_format), Some((vk::CompareOp::LESS_OR_EQUAL, false)), false, vk::SampleCountFlags::TYPE_1)
}

/// A graphics pipeline for dynamic rendering with a dynamic viewport and scissor, no culling.
/// `mesh_input`: reads [`Vertex`] buffers (otherwise no vertex input). `color`: the colour
/// attachment's format, if any. `depth`: compare op and write, with a depth attachment (otherwise
/// none). `additive`: the colour output is added to what is there.
#[allow(clippy::too_many_arguments)]
fn build_pipeline(
    device: &Device,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: Option<vk::ShaderModule>,
    mesh_input: bool,
    color: Option<vk::Format>,
    depth: Option<(vk::CompareOp, bool)>,
    additive: bool,
    samples: vk::SampleCountFlags,
) -> Result<vk::Pipeline> {
    let colors: Vec<vk::Format> = color.into_iter().collect();
    build_pipeline_targets(device, layout, vert, frag, mesh_input, &colors, depth, additive, samples)
}

/// How a pipeline writes its colour.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Blend {
    /// Replaces what is there.
    Off,
    /// Adds to what is there (the lights).
    Additive,
    /// Glass: the colour is added, and what is behind is kept in proportion to the source's alpha
    /// (the glass's transmission times its tint).
    Glass,
}

/// [`build_pipeline`] for any number of colour targets (the G-buffer has three).
#[allow(clippy::too_many_arguments)]
fn build_pipeline_targets(
    device: &Device,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: Option<vk::ShaderModule>,
    mesh_input: bool,
    colors: &[vk::Format],
    depth: Option<(vk::CompareOp, bool)>,
    additive: bool,
    samples: vk::SampleCountFlags,
) -> Result<vk::Pipeline> {
    build_pipeline_blend(device, layout, vert, frag, mesh_input, colors, depth, if additive { Blend::Additive } else { Blend::Off }, samples)
}

/// [`build_pipeline_targets`] with any blend.
#[allow(clippy::too_many_arguments)]
fn build_pipeline_blend(
    device: &Device,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: Option<vk::ShaderModule>,
    mesh_input: bool,
    colors: &[vk::Format],
    depth: Option<(vk::CompareOp, bool)>,
    blend: Blend,
    samples: vk::SampleCountFlags,
) -> Result<vk::Pipeline> {
    let entry: &std::ffi::CStr = c"main";
    let mut stages = vec![vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vert).name(entry)];
    if let Some(frag) = frag {
        stages.push(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(frag).name(entry));
    }

    let bindings = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(std::mem::size_of::<Vertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attributes = [
        vk::VertexInputAttributeDescription::default().location(0).binding(0).format(vk::Format::R32G32B32_SFLOAT).offset(0),
        vk::VertexInputAttributeDescription::default().location(1).binding(0).format(vk::Format::R32G32B32_SFLOAT).offset(12),
        vk::VertexInputAttributeDescription::default().location(2).binding(0).format(vk::Format::R32G32_SFLOAT).offset(24),
    ];
    let vertex_input = if mesh_input {
        vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes)
    } else {
        vk::PipelineVertexInputStateCreateInfo::default()
    };
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);

    let (compare, write) = depth.unwrap_or((vk::CompareOp::ALWAYS, false));
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth.is_some())
        .depth_write_enable(write)
        .depth_compare_op(compare);

    let blend_attachment = if blend == Blend::Additive {
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)
    } else if blend == Blend::Glass {
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ZERO)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)
    } else {
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA)
    };
    let blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> = colors.iter().map(|_| blend_attachment).collect();
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);

    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats: Vec<vk::Format> = colors.to_vec();
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(if depth.is_some() { DEPTH_FORMAT } else { vk::Format::UNDEFINED });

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

impl ShadowPass<'_> {
    /// The face size of `light` this frame: the size the scene asked for (0: the largest the
    /// quality allows). The current size is kept while it is within a factor of two of the one
    /// asked for, so a light does not remake its maps for every small change of the view.
    fn point_resolution(&self, light: usize, desired: u32) -> u32 {
        let wanted = if desired == 0 { self.cap } else { clusters::face_resolution(desired as f32, self.cap) };
        let current = self.renderer.static_maps.get(light).and_then(|m| m.as_ref()).map(|m| m.resolution);
        let result = match current {
            Some(c) if c >= wanted && c < wanted * 2 => c,
            _ => wanted,
        };
        result
    }
}

impl Frame3d<'_> {
    /// The face size of a point light's shadow map (its texel size sets the filter's footprint).
    fn point_face_resolution(&self, shadow_index: Option<usize>) -> f32 {
        let built = shadow_index
            .and_then(|i| self.renderer.shadow_frames[self.frame].maps.get(i))
            .and_then(|m| m.as_ref())
            .map(|m| m.resolution);
        built.unwrap_or_else(|| self.renderer.quality.shadows.resolution()) as f32
    }
}

/// The sun's shadow data for volumetric lighting (see `post::Volumetrics`): its cascades' depth maps, the lit pass's
/// parameters (each cascade's window, then the depth range and the direction towards the light), and its radiance.
pub struct SunVolume {
    pub(crate) depth: [(vk::ImageView, vk::Sampler); CASCADES],
    pub(crate) params: [f32; 4 * CASCADES + 5],
    pub(crate) colour: glam::Vec3,
    pub(crate) to_light: glam::Vec3,
    /// The clouds' shadows in the plane of the far cascade (white where there are none).
    pub(crate) cloud_shadow: (vk::ImageView, vk::Sampler),
}

impl Renderer3d {
    /// The sun's shadow data, if the scene's directional light has cascades ready (see
    /// [`update_directional_shadows`](Self::update_directional_shadows)). `None` when the scene has no sun with shadows.
    pub fn sun_volume(&self, scene: &SceneGraph) -> Option<SunVolume> {
        let light = scene.shadowed_sun()?;
        if !light.volumetric {
            return None;
        }
        let index = light.shadow_index?;
        let sun = self.dir_maps.get(&index).filter(|l| l.ready())?;
        Some(SunVolume {
            depth: std::array::from_fn(|i| sun.cascades[i].depth_for_lighting()),
            params: sun.lit_params(),
            colour: light.color * light.intensity,
            to_light: light.position_or_direction.normalize_or_zero(),
            cloud_shadow: sun.clouds.view_and_sampler(),
        })
    }
}

/// The most point and spot lights the volumetric haze takes (see [`Renderer3d::volume_lights`]).
pub const MAX_VOLUME_LIGHTS: usize = 4;

/// One point or spot light for the volumetric haze: where it is, what it emits, its cone, and its shadow cubes.
#[derive(Clone, Copy)]
pub(crate) struct LocalVolume {
    pub(crate) position: glam::Vec3,
    /// Colour times intensity.
    pub(crate) colour: glam::Vec3,
    pub(crate) range: f32,
    /// A spot light's direction and cone (cosines of the inner and outer angles).
    pub(crate) spot: Option<(glam::Vec3, [f32; 2])>,
    /// This frame's cube of the light's shadows (all the nodes, or only the dynamic ones when `static_shadow` is set).
    pub(crate) shadow: Option<(vk::ImageView, vk::Sampler)>,
    /// The light's static cube, when this frame's lighting reads it.
    pub(crate) static_shadow: Option<(vk::ImageView, vk::Sampler)>,
}

/// The scene's point and spot lights for volumetric lighting (see `post::Volumetrics::set_local_lights`).
pub struct VolumeLights {
    pub(crate) lights: Vec<LocalVolume>,
}

impl VolumeLights {
    /// How many lights there are (at most [`MAX_VOLUME_LIGHTS`]).
    pub fn len(&self) -> usize {
        self.lights.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lights.is_empty()
    }
}

impl Renderer3d {
    /// The scene's point and spot lights for the volumetric haze (the first [`MAX_VOLUME_LIGHTS`] that are drawn),
    /// with the shadow cubes this frame's shadow pass drew for them. Call after `begin_shadows` and the scene's
    /// `render_shadows` in this frame, then pass the result to `Volumetrics::set_local_lights`.
    pub fn volume_lights(&self, scene: &SceneGraph) -> VolumeLights {
        let state = &self.shadow_frames[self.shadow_frame];
        let lights = scene
            .drawn_lights()
            .into_iter()
            .enumerate()
            .filter(|(_, light)| light.kind.is_local() && light.volumetric)
            .take(MAX_VOLUME_LIGHTS)
            .map(|(index, light)| {
                // The light's index in the scene's light list is its shadow index (see SceneGraph::render_shadows).
                let shadow = if state.written.contains(&index) { state.maps.get(index).and_then(|m| m.as_ref()).map(|m| m.sampled()) } else { None };
                let static_shadow = if state.static_used.get(index).copied().unwrap_or(false) {
                    self.static_maps.get(index).and_then(|m| m.as_ref()).map(|m| m.sampled())
                } else {
                    None
                };
                LocalVolume {
                    position: light.position_or_direction,
                    colour: light.color * light.intensity,
                    range: light.range,
                    spot: (light.kind == LightKind::Spot).then_some((light.direction, light.cone)),
                    shadow,
                    static_shadow,
                }
            })
            .collect();
        VolumeLights { lights }
    }
}
