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
mod gpu_cull;
mod shadow;
mod skin;

pub use environment::Environment;
pub use gpu_cull::CullStats;

use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;

use ash::{Device, vk};
use glam::{Mat4, Vec3};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;

use crate::renderer::{DEPTH_FORMAT, FRAMES_IN_FLIGHT, PreFrame};
use crate::scene::{
    DefaultMap, Movement, DefaultTextures, DrawList, LightData, LightKind, MapSource, Mesh, Pass, PbrMaterial, RenderSink, SceneGraph, SkinInstance,
    Vertex,
};
use skin::Skinner;
use crate::{Graphics, SmartDraw, Tex2D, TexCube};

pub use dirshadow::{DirShadowStatus, DirShadowUpdate, ShadowView, shadow_window_for_view};
use dirshadow::{CASCADES, DEPTH_SAMPLES, DirLight, DirShadowMap, EVSM_EXPONENT, MOMENTS_FORMAT, TexelRect, UpdateScratch};
pub use shadow::{RenderQuality, ShadowQuality};
mod motion;
use shadow::{SHADOW_FORMAT, ShadowCube, ShadowDepth, ShadowKey};

const VERT_SPV: &[u8] = include_bytes!("../../shaders/mesh.vert.spv");
const UNLIT_FRAG_SPV: &[u8] = include_bytes!("../../shaders/mesh_unlit.frag.spv");
const PBR_FRAG_SPV: &[u8] = include_bytes!("../../shaders/mesh_pbr.frag.spv");
const SHADOW_FRAG_SPV: &[u8] = include_bytes!("../../shaders/shadow.frag.spv");
const FULLSCREEN_VERT_SPV: &[u8] = include_bytes!("../../shaders/fullscreen.vert.spv");
const VSM_BLUR_FRAG_SPV: &[u8] = include_bytes!("../../shaders/vsm_blur.frag.spv");
const VSM_RESOLVE_FRAG_SPV: &[u8] = include_bytes!("../../shaders/vsm_resolve.frag.spv");
const SKY_VERT_SPV: &[u8] = include_bytes!("../../shaders/sky.vert.spv");
const SKY_FRAG_SPV: &[u8] = include_bytes!("../../shaders/sky.frag.spv");
const GBUFFER_FRAG_SPV: &[u8] = include_bytes!("../../shaders/gbuffer.frag.spv");
const DEFERRED_FRAG_SPV: &[u8] = include_bytes!("../../shaders/deferred.frag.spv");

/// Push constants of the variance-map blur (see `vsm_blur.frag`).
#[repr(C)]
#[derive(Clone, Copy)]
struct BlurPush {
    direction: [f32; 2],
    radius: f32,
    mode: f32,
    exponent: f32,
    resolution: f32,
}

/// Blur radius (texels) of the nearest directional shadow cascade, whatever the quality.
const NEAR_BLUR_RADIUS: u32 = 1;

/// Largest number of distinct materials the renderer keeps descriptor sets for.
const MAX_MATERIALS: u32 = 256;
/// Largest number of distinct environment cube maps kept in use at once.
const MAX_ENVIRONMENTS: u32 = 16;
/// Largest number of shadow-casting lights in one scene.
const MAX_SHADOW_MAPS: u32 = 8;
/// Textures per material: base colour, normal, roughness, metallic, occlusion.
const MATERIAL_INPUTS: u32 = 5;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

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
    materials: HashMap<PbrMaterial, vk::DescriptorSet>,
    meshes: HashMap<usize, GpuMesh>,
    /// The environment used when a frame does not choose one: a flat grey.
    default_env: Rc<TexCube>,
    default_env_set: vk::DescriptorSet,
    /// Descriptor sets for environments in use, keyed by the cube's address (the entry keeps the
    /// cube alive, so the address stays unique).
    env_sets: HashMap<usize, (Rc<TexCube>, vk::DescriptorSet)>,
    /// The shadow used by lights that have none: fully lit. Kept alive for its descriptor set.
    #[allow(dead_code)]
    default_shadow: Rc<TexCube>,
    default_shadow_set: vk::DescriptorSet,
    /// Bound in the shadow set's directional slot by point lights (which do not read it).
    default_flat: Tex2D,
    quality: RenderQuality,
    shadow_frames: Vec<ShadowFrame>,
    /// Directional shadows: one blur input texture per set, a depth-only pipeline for the
    /// light-space depth, and the blur pipeline that turns it into variance moments.
    blur_layout: vk::DescriptorSetLayout,
    blur_pipeline_layout: vk::PipelineLayout,
    blur_pipeline: vk::Pipeline,
    /// The blur's first (horizontal) pass, which also averages the depth samples.
    resolve_pipeline: vk::Pipeline,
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
    /// What the last update did with the first directional light's cascades (near first).
    dir_status: Vec<DirShadowStatus>,
    /// GPU skinning of skeletal meshes.
    skinner: Skinner,
}

impl Renderer3d {
    /// Creates the pipelines for the frame's colour format. Call from `on_pre_render`, once.
    pub fn new(frame: &PreFrame) -> Result<Self> {
        assert!(PUSH_BYTES <= 256, "push constants must fit the smallest common limit");
        let gfx = frame.graphics().clone();
        let defaults = DefaultTextures::new(&gfx)?;
        let device = gfx.device();

        let material_bindings: Vec<_> = (0..MATERIAL_INPUTS)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            })
            .collect();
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
        let one_binding = [sampler_binding(0)];
        let env_layout = unsafe {
            device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&one_binding), None)?
        };
        let shadow_bindings = [sampler_binding(0), sampler_binding(1), sampler_binding(2), sampler_binding(3), sampler_binding(4)];
        let shadow_layout = unsafe {
            device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&shadow_bindings), None)?
        };
        let blur_layout = unsafe {
            device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&one_binding), None)?
        };
        let blur_push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(std::mem::size_of::<BlurPush>() as u32)];
        let blur_set_layouts = [blur_layout];
        let blur_pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&blur_set_layouts).push_constant_ranges(&blur_push),
                None,
            )?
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
        // Shadow sets hold a cube and one map per cascade. Each directional light has a shadow
        // set and two blur-input sets (its depth samples, its half-blurred moments); room for
        // twice that, since replaced lights wait a few frames before they are freed.
        let cascades = CASCADES as u32;
        let shadow_sets = MAX_SHADOW_MAPS * FRAMES_IN_FLIGHT as u32 + 3 * MAX_SHADOW_MAPS + 1;
        let blur_sets = 2 * MAX_SHADOW_MAPS * 2;
        let max_sets = MAX_MATERIALS + MAX_ENVIRONMENTS + 1 + shadow_sets + blur_sets + 4 * FRAMES_IN_FLIGHT as u32;
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(MAX_MATERIALS * MATERIAL_INPUTS + MAX_ENVIRONMENTS + 1 + shadow_sets * (2 + cascades) + blur_sets + 4 * FRAMES_IN_FLIGHT as u32),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(8 * FRAMES_IN_FLIGHT as u32),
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
        let default_env_set = write_cube_set(&device, pool, env_layout, default_env.view(), default_env.sampler())?;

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
        )?;

        let vert = create_shader(&device, VERT_SPV)?;
        let unlit_frag = create_shader(&device, UNLIT_FRAG_SPV)?;
        let pbr_frag = create_shader(&device, PBR_FRAG_SPV)?;
        let shadow_frag = create_shader(&device, SHADOW_FRAG_SPV)?;
        let fullscreen_vert = create_shader(&device, FULLSCREEN_VERT_SPV)?;
        let blur_frag = create_shader(&device, VSM_BLUR_FRAG_SPV)?;
        let resolve_frag = create_shader(&device, VSM_RESOLVE_FRAG_SPV)?;
        let format = frame.color_format;
        let unlit = make_pipeline(&device, pipeline_layout, format, vert, unlit_frag, Kind::Unlit);
        let ambient = make_pipeline(&device, pipeline_layout, format, vert, pbr_frag, Kind::Ambient);
        let light = make_pipeline(&device, pipeline_layout, format, vert, pbr_frag, Kind::Light);
        let shadow_pipeline = make_pipeline(&device, pipeline_layout, SHADOW_FORMAT, vert, shadow_frag, Kind::Shadow);
        let depth_pipeline = make_depth_pipeline(&device, pipeline_layout, vert);
        let blur_pipeline = make_blur_pipeline(&device, blur_pipeline_layout, fullscreen_vert, blur_frag);
        let resolve_pipeline = make_blur_pipeline(&device, blur_pipeline_layout, fullscreen_vert, resolve_frag);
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
        // The deferred renderer: the G-buffer's layout (four targets), the lighting passes' layout,
        // and the three pipelines (the G-buffer pass, and the lighting's ambient and per-light passes).
        let gbuffer_bindings: Vec<_> = (0..4).map(|binding| sampler_binding(binding)).collect();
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
            device.destroy_shader_module(fullscreen_vert, None);
            device.destroy_shader_module(blur_frag, None);
            device.destroy_shader_module(resolve_frag, None);
        }
        let (unlit, ambient, light, shadow_pipeline) = (unlit?, ambient?, light?, shadow_pipeline?);
        let (depth_pipeline, blur_pipeline, resolve_pipeline) = (depth_pipeline?, blur_pipeline?, resolve_pipeline?);
        let sky_pipeline = sky_pipeline?;
        let (gbuffer_pipeline, deferred_ambient, deferred_light) = (gbuffer_pipeline?, deferred_ambient?, deferred_light?);
        let skinner = Skinner::new(&gfx)?;

        let motion = motion::MotionPipelines::new(&device)?;
        Ok(Self {
            gfx,
            motion,
            prev_view_proj: None,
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
            materials: HashMap::new(),
            meshes: HashMap::new(),
            default_env,
            default_env_set,
            env_sets: HashMap::new(),
            default_shadow,
            default_shadow_set,
            default_flat,
            quality: RenderQuality::default(),
            shadow_frames: (0..FRAMES_IN_FLIGHT).map(|_| ShadowFrame::default()).collect(),
            blur_layout,
            blur_pipeline_layout,
            blur_pipeline,
            resolve_pipeline,
            depth_pipeline,
            dir_maps: HashMap::new(),
            static_maps: Vec::new(),
            shadow_stats: ShadowCullStats::default(),
            light_positions: Vec::new(),
            light_moved: Vec::new(),
            dir_retired: Vec::new(),
            dir_status: Vec::new(),
            skinner,
        })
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
        let res = resolution as i64;
        let radius = quality.vsm_blur_radius();
        let windows = view.cascade_windows();

        // Everything the scene draws, uploaded once for all the maps.
        let mut list = DrawList::default();
        scene.draw_meshes(&mut list);
        let mut draws = Vec::with_capacity(list.items.len() + list.skinned.len());
        let meshes = list.items.iter().map(|item| (&item.mesh, None, item.world));
        let skinned = list.skinned.iter().map(|item| (&item.instance.skinned.mesh, Some(item.instance.as_ref()), item.world));
        for (mesh, skin, world) in meshes.chain(skinned) {
            let (vertices, indices, submeshes) = self.buffers(mesh, skin, frame.frame_index)?;
            let ranges: Vec<(u32, u32)> = submeshes.into_iter().map(|(first, count, _)| (first, count)).collect();
            draws.push((vertices, indices, ranges, world));
        }

        for (light_number, (index, to_light)) in casters.into_iter().enumerate() {
            if index >= MAX_SHADOW_MAPS as usize {
                continue;
            }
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
                        self.blur_layout,
                        self.shadow_layout,
                        (self.default_shadow.view(), self.default_shadow.sampler()),
                    )?
                }
            };
            let scratch = light.scratch();
            for (cascade, (map, &(focus, extent))) in light.cascades.iter_mut().zip(windows.iter()).enumerate() {
                // The near cascade blurs least: its texels are small and its edges multisampled, so
                // a wide blur is not needed to hide the texel grid, and a narrow one keeps the
                // floor far behind a body from leaking light onto it near the body's outline.
                let radius = if cascade == 0 { NEAR_BLUR_RADIUS.min(radius) } else { radius };
                let extent = extent.max(1e-3);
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
                    || (map.to_light - to_light).length() > 1e-6
                    || (map.extent - extent).abs() > extent * 1e-5
                    || map.blur_radius != radius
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
                    map.blur_radius = radius;
                }
                if !dirty.is_empty() {
                    self.record_directional_update(frame.cmd, map, &scratch, &dirty, full, basis, &draws);
                }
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
                        resolution,
                        blur_taps: 2 * radius + 1,
                        extent: map.extent,
                    });
                }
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

    /// Records one directional map's update: light-space depth (multisampled) over the `dirty`
    /// texels and the margin the blur reads around them, then the two blur passes over the
    /// texels that change reaches. The depth only lives for the update.
    #[allow(clippy::type_complexity)]
    fn record_directional_update(
        &self,
        cmd: vk::CommandBuffer,
        map: &DirShadowMap,
        scratch: &UpdateScratch,
        dirty: &[TexelRect],
        full: bool,
        basis: (Vec3, Vec3, Vec3),
        draws: &[(vk::Buffer, vk::Buffer, Vec<(u32, u32)>, Mat4)],
    ) {
        let gfx = self.gfx.clone();
        let device = gfx.device();
        let res = map.resolution as i64;
        let texel = map.texel();
        let inv_range = 1.0 / (map.z1 - map.z0).max(1e-6);
        let radius = map.blur_radius as i64;
        let whole = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: map.resolution, height: map.resolution } };
        let full_viewport = vk::Viewport { x: 0.0, y: 0.0, width: map.resolution as f32, height: map.resolution as f32, min_depth: 0.0, max_depth: 1.0 };
        let fragment_tests = vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
        let sampled = (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ);
        let color_write = (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE);
        // A full redraw replaces every texel, so earlier contents can be discarded.
        let kept = |layout: vk::ImageLayout| if full { vk::ImageLayout::UNDEFINED } else { layout };
        let (depth_image, depth_view) = (scratch.depth_image, scratch.depth_view);
        let (moments_image, moments_view) = map.moments_image();
        // The horizontal pass reads `radius` texels either side of the rows it writes, which reach
        // `2 * radius` beyond the dirty texels: depth is drawn over all of that.
        let drawn: Vec<TexelRect> = dirty.iter().map(|r| r.expand(2 * radius, 2 * radius, res)).collect();

        unsafe {
            // 1. Light-space depth, four samples per texel (depth only: no colour output). It is
            // drawn fresh each update, so nothing earlier is kept.
            shadow_barrier(
                device,
                cmd,
                depth_image,
                vk::ImageAspectFlags::DEPTH,
                1,
                (vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL),
                sampled,
                (fragment_tests, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
            );
            let depth_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(depth_view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(if full { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::DONT_CARE })
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
            device.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default().render_area(whole).layer_count(1).depth_attachment(&depth_attachment),
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.depth_pipeline);
            for piece in drawn.iter().flat_map(|r| dirshadow::split_wrapped(*r, res)) {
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
                if !full {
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
                for (vertices, indices, ranges, world) in draws {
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
                    };
                    device.cmd_bind_vertex_buffers(cmd, 0, &[*vertices], &[0]);
                    device.cmd_bind_index_buffer(cmd, *indices, 0, vk::IndexType::UINT32);
                    device.cmd_push_constants(
                        cmd,
                        self.pipeline_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        push_bytes(&push),
                    );
                    for &(first, count) in ranges {
                        device.cmd_draw_indexed(cmd, count, 1, first, 0, 0);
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
                (vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                (vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
                sampled,
            );

            // 2. and 3. The blur: horizontal (depth to moments) into the temporary map, then
            // vertical into the moments the lit pass reads. A changed depth texel reaches `radius`
            // texels each way, and the vertical pass reads `radius` rows of the horizontal one.
            let passes = [
                (self.resolve_pipeline, scratch.blur_image, scratch.blur_view, scratch.depth_set, [1.0f32, 0.0], 0.0f32, (radius, 2 * radius), false),
                (self.blur_pipeline, moments_image, moments_view, scratch.blur_set, [0.0, 1.0], 1.0, (radius, radius), true),
            ];
            for (pipeline, image, view, input, direction, mode, (grow_x, grow_y), keep) in passes {
                // Only the final moments must keep the texels this update does not touch.
                let old = if keep { kept(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) } else { vk::ImageLayout::UNDEFINED };
                shadow_barrier(
                    device,
                    cmd,
                    image,
                    vk::ImageAspectFlags::COLOR,
                    1,
                    (old, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
                    sampled,
                    color_write,
                );
                let color = [vk::RenderingAttachmentInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(if old == vk::ImageLayout::UNDEFINED { vk::AttachmentLoadOp::DONT_CARE } else { vk::AttachmentLoadOp::LOAD })
                    .store_op(vk::AttachmentStoreOp::STORE)];
                device.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(whole).layer_count(1).color_attachments(&color));
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.blur_pipeline_layout, 0, &[input], &[]);
                let push = BlurPush {
                    direction,
                    radius: radius as f32,
                    mode,
                    exponent: EVSM_EXPONENT,
                    resolution: map.resolution as f32,
                };
                // SAFETY: BlurPush is repr(C) and holds only f32s, so every byte is initialised.
                let bytes = std::slice::from_raw_parts(&push as *const BlurPush as *const u8, std::mem::size_of::<BlurPush>());
                device.cmd_push_constants(cmd, self.blur_pipeline_layout, vk::ShaderStageFlags::FRAGMENT, 0, bytes);
                // The whole map as the viewport, so each fragment's position is its texel.
                device.cmd_set_viewport(cmd, 0, &[full_viewport]);
                let grown = dirty.iter().map(|r| r.expand(grow_x, grow_y, res));
                for piece in grown.flat_map(|r| dirshadow::split_wrapped(r, res)) {
                    device.cmd_set_scissor(cmd, 0, &[dirshadow::piece_rect(piece, res)]);
                    device.cmd_draw(cmd, 3, 1, 0, 0);
                }
                device.cmd_end_rendering(cmd);
                shadow_barrier(
                    device,
                    cmd,
                    image,
                    vk::ImageAspectFlags::COLOR,
                    1,
                    (vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                    color_write,
                    sampled,
                );
            }
        }
    }

    /// Starts the shadow passes of this frame. Call from `on_pre_render`, then pass the result to
    /// the scene's `render_shadows`, then call [`ShadowPass::finish`].
    pub fn begin_shadows<'a>(&'a mut self, frame: &PreFrame) -> Result<ShadowPass<'a>> {
        let index = frame.frame_index;
        let resolution = self.quality.shadows.resolution();
        let gfx = self.gfx.clone();
        let state = &mut self.shadow_frames[index];
        if state.depth.as_ref().is_none_or(|d| d.resolution != resolution) {
            state.depth = Some(ShadowDepth::new(&gfx, resolution)?);
        }
        state.written.clear();
        state.static_used.clear();
        Ok(ShadowPass {
            renderer: self,
            cmd: frame.cmd,
            frame: index,
            resolution,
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
            renderer: self,
            cmd,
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
        let mut list = DrawList::default();
        scene.draw_meshes(&mut list);
        let mut seen = std::collections::HashSet::new();
        let mut instances = Vec::new();
        for item in &list.skinned {
            if seen.insert(item.instance.id) {
                // Uploads the mesh's indices and materials, which the skinned draw uses.
                self.mesh(&item.instance.skinned.mesh)?;
                instances.push(item.instance.clone());
            }
        }
        self.skinner.record(frame.cmd, frame.frame_index, &instances)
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
    fn mesh_bounds(&mut self, mesh: &Rc<Mesh>) -> Result<Option<(Vec3, Vec3)>> {
        self.mesh(mesh)?;
        Ok(self.meshes[&(Rc::as_ptr(mesh) as usize)].bounds)
    }

    /// The descriptor set holding a material's five textures, creating it on first use.
    fn material_set(&mut self, material: &PbrMaterial) -> Result<vk::DescriptorSet> {
        if let Some(set) = self.materials.get(material) {
            return Ok(*set);
        }
        let inputs = [
            (&material.base_color, true, DefaultMap::BaseColor),
            (&material.normal, false, DefaultMap::Normal),
            (&material.roughness, false, DefaultMap::Roughness),
            (&material.metallic, false, DefaultMap::Metallic),
            (&material.ambient_occlusion, false, DefaultMap::Occlusion),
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
        let writes: Vec<_> = infos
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
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        self.materials.insert(material.clone(), set);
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
                let loaded = if srgb { Tex2D::load(&gfx, path) } else { Tex2D::load_linear(&gfx, path) };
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
        let set = write_cube_set(&gfx.device(), self.pool, self.env_layout, cube.view(), cube.sampler())?;
        self.env_sets.insert(key, (cube.clone(), set));
        Ok(set)
    }
}

impl Drop for Renderer3d {
    fn drop(&mut self) {
        let gfx = self.gfx.clone();
        let device = gfx.device();
        unsafe {
            let _ = device.device_wait_idle();
            device.destroy_pipeline(self.unlit, None);
            device.destroy_pipeline(self.ambient, None);
            device.destroy_pipeline(self.light, None);
        }
        self.motion.destroy(&device);
        // Shadow maps free their descriptor sets when dropped, so they go before the pool.
        self.shadow_frames.clear();
        self.static_maps.clear();
        self.dir_maps.clear();
        self.dir_retired.clear();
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
            device.destroy_pipeline(self.blur_pipeline, None);
            device.destroy_pipeline(self.resolve_pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_pipeline_layout(self.blur_pipeline_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_descriptor_set_layout(self.env_layout, None);
            device.destroy_descriptor_set_layout(self.shadow_layout, None);
            device.destroy_descriptor_set_layout(self.blur_layout, None);
        }
        for (_, mesh) in self.meshes.drain() {
            free_buffer(&gfx, mesh.vertices);
            free_buffer(&gfx, mesh.indices);
        }
    }
}

/// The shadow passes of one frame. Feed it to the scene's `render_shadows`, then [`finish`](Self::finish).
pub struct ShadowPass<'a> {
    renderer: &'a mut Renderer3d,
    cmd: vk::CommandBuffer,
    frame: usize,
    resolution: u32,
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
            // Its own set is not sampled (the lit passes read the dynamic cube's set), so the default stands in.
            self.renderer.static_maps[light] = Some(ShadowCube::new(&gfx, resolution, pool, layout, flat, default_static)?);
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
                state.maps[light] = Some(ShadowCube::new(&gfx, resolution, pool, layout, flat, dynamic_static)?);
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
            for (first, count, _) in submeshes {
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
        if let Pass::Shadow { light, face, position, range, layer, version, static_version, visible } = pass {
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
    renderer: &'a mut Renderer3d,
    cmd: vk::CommandBuffer,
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
    dir_params: Option<[f32; 4 * CASCADES + 2]>,
    /// For a point light: whether its static cube map is read (it goes in the push constants).
    static_shadow: bool,
    /// Scale of the ambient (environment) lighting: 1 by default, 0 for direct light only.
    ambient: f32,
    /// Whether an environment was set with `use_environment`, so the sky can be drawn.
    sky: bool,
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
        };
        if let Some(data) = light {
            let p = data.position_or_direction;
            let kind = if data.kind == LightKind::Point { 1.0 } else { 0.0 };
            push.light = [p.x, p.y, p.z, kind];
            push.light_color = [data.color.x, data.color.y, data.color.z, data.intensity];
            push.params = [1.0, data.range.min(1.0e6), self.env_lod, 0.0];
            push.shadow = [if self.shadowed { 1.0 } else { 0.0 }, quality.pcf_samples() as f32, quality.pcf_radius(), 2.0 / quality.resolution() as f32];
            if let Some(p) = self.dir_params {
                push.camera[3] = p[0];
                push.params[1] = p[1];
                push.params[3] = p[2];
                push.shadow = [1.0, p[12], p[13], p[3]];
                push.cascade_mid = [p[4], p[5], p[6], p[7]];
                push.cascade_far = [p[8], p[9], p[10], p[11]];
            } else if data.kind == LightKind::Point {
                // cascade_mid.x: 1 when the static cube map is read for this point light (see the shaders).
                push.cascade_mid[0] = if self.static_shadow { 1.0 } else { 0.0 };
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
        Ok(())
    }

    /// Draws the sky: the environment set by [`use_environment`](Self::use_environment), seen in
    /// each pixel's direction at full resolution. Call it after the scene (`SceneGraph::render`),
    /// which sets the camera: the sky only fills the pixels that no mesh covers. Draws nothing when
    /// no environment is set.
    pub fn draw_sky(&mut self) -> Result<()> {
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
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.renderer.sky_layout, 0, &[self.env], &[]);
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
        };
        if let Some(data) = light {
            let p = data.position_or_direction;
            let kind = if data.kind == LightKind::Point { 1.0 } else { 0.0 };
            push.light = [p.x, p.y, p.z, kind];
            // rgb: diffuse colour; a: intensity.
            push.light_color = [data.color.x, data.color.y, data.color.z, data.intensity];
            // x: light pass flag; y: range (point lights).
            push.params = [1.0, data.range.min(1.0e6), self.env_lod, 0.0];
            push.shadow = [
                if self.shadowed { 1.0 } else { 0.0 },
                quality.pcf_samples() as f32,
                quality.pcf_radius(),
                2.0 / quality.resolution() as f32,
            ];
            if let Some(p) = self.dir_params {
                // Directional cascades: their windows and the shared depth range (see mesh_pbr.frag).
                push.camera[3] = p[0];
                push.params[1] = p[1];
                push.params[3] = p[2];
                push.shadow = [1.0, p[12], p[13], p[3]];
                push.cascade_mid = [p[4], p[5], p[6], p[7]];
                push.cascade_far = [p[8], p[9], p[10], p[11]];
            } else if data.kind == LightKind::Point {
                // cascade_mid.x: 1 when the static cube map is read for this point light (see the shaders).
                push.cascade_mid[0] = if self.static_shadow { 1.0 } else { 0.0 };
            }
        }

        unsafe {
            device.cmd_bind_vertex_buffers(cmd, 0, &[vertices], &[0]);
            device.cmd_bind_index_buffer(cmd, indices, 0, vk::IndexType::UINT32);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
        }
        for (first, count, material) in submeshes {
            let set = self.renderer.material_set(&material)?;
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
        self.view_proj = projection * view;
        self.camera = view.inverse().w_axis.truncate();
    }

    fn begin_pass(&mut self, pass: Pass) {
        self.pass = pass;
        // Each light uses its own shadow map: point lights the cube this frame wrote for them,
        // directional lights their (kept) variance map.
        let state = &self.renderer.shadow_frames[self.frame];
        let (set, dir_params) = match pass {
            Pass::Light(data) if data.kind == LightKind::Point => (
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
            Pass::Light(data) if data.kind == LightKind::Point => {
                data.shadow_index.and_then(|i| state.static_used.get(i).copied()).unwrap_or(false)
            }
            _ => false,
        };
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
) -> Result<vk::DescriptorSet> {
    let layouts = [layout];
    let sets = unsafe {
        device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts))?
    };
    let set = sets[0];
    let info = [vk::DescriptorImageInfo::default()
        .sampler(sampler)
        .image_view(view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .image_info(&info);
    unsafe { device.update_descriptor_sets(&[write], &[]) };
    Ok(set)
}

/// A descriptor set holding one 2D texture in binding 0 (the variance-map blur's input).
pub(super) fn write_flat_set(
    device: &Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
    view: vk::ImageView,
    sampler: vk::Sampler,
) -> Result<vk::DescriptorSet> {
    // Same shape as a cube set: one combined image sampler.
    write_cube_set(device, pool, layout, view, sampler)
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
    let infos: Vec<_> = std::iter::once(image(cube)).chain(flats.into_iter().map(image)).chain(std::iter::once(image(static_cube))).collect();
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
fn make_depth_pipeline(device: &Device, layout: vk::PipelineLayout, vert: vk::ShaderModule) -> Result<vk::Pipeline> {
    build_pipeline(device, layout, vert, None, true, None, Some((vk::CompareOp::LESS, true)), false, DEPTH_SAMPLES)
}

/// The sky: one full-viewport triangle at the far plane, into the frame's colour. It passes only
/// where nothing closer was drawn (depth equal to the cleared far value), and writes no depth.
fn make_sky_pipeline(device: &Device, layout: vk::PipelineLayout, color_format: vk::Format, vert: vk::ShaderModule, frag: vk::ShaderModule) -> Result<vk::Pipeline> {
    build_pipeline(device, layout, vert, Some(frag), false, Some(color_format), Some((vk::CompareOp::LESS_OR_EQUAL, false)), false, vk::SampleCountFlags::TYPE_1)
}

/// The variance map's blur: one full-viewport triangle (no vertex buffer) into the moments
/// format, no depth.
fn make_blur_pipeline(device: &Device, layout: vk::PipelineLayout, vert: vk::ShaderModule, frag: vk::ShaderModule) -> Result<vk::Pipeline> {
    build_pipeline(device, layout, vert, Some(frag), false, Some(MOMENTS_FORMAT), None, false, vk::SampleCountFlags::TYPE_1)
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

    let blend_attachment = if additive {
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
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
