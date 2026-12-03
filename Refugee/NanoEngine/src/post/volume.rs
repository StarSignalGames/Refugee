//! Volumetric lighting: the sun's light scattered by a haze, so its shafts show through the air.
//!
//! The method is a per-pixel ray march of the sun's cascaded shadow maps, with a screen-space light shaft occlusion
//! for looking towards the sun, in four stages (see the shaders in `shaders/volume_*`):
//! 1. `volume_march.comp`: for each pixel, the view ray is marched from the camera to the scene's depth (or to the
//!    haze's reach). At each step the sun's cascaded shadow maps say whether that point is in shadow (the nearest
//!    cascade that holds it); the lit steps scatter the sun towards the camera, attenuated by the haze in front of
//!    them. The phase is Henyey-Greenstein, so the shafts brighten when the viewer looks towards the sun. The steps
//!    are jittered, differently every frame.
//! 2. `volume_temporal.comp`: each texel is blended with last frame's result at the point it reprojects to (when
//!    the depth there matches, clamped to this frame's neighbourhood), so the jitter averages out over frames.
//! 3. `volume_shafts.comp`: looking towards the sun, the march's lit fraction is blurred towards the sun's position on
//!    screen (after Mitchell, "Volumetric Light Scattering as a Post-Process", GPU Gems 3, ch. 13, and Unreal's light
//!    shaft occlusion), and scales the scattering there: head on, the long sunlit stretches beyond the occluders
//!    otherwise drown the shadows.
//!    The same pass adds the rays: the haze's bright light (the sun disc and its glow) blurred along the same lines
//!    away from the sun (Unreal's "bloom" light shafts), so streaks radiate from the sun, cut by the occluders.
//! 4. `volume_apply.frag`: the picture becomes picture * transmittance + scattering, upsampled with the depth.
//!
//! The march also draws the sun itself where a ray reaches the sky: a bright disc (far above 1: the frame is linear
//! HDR light, tone mapped at the end of the post chain), seen through the haze in front of it. Fog volumes can carry
//! drifting noise ([`FogNoise`]), so the dust is uneven and the shafts get texture.
//!
//! The haze has a thin global density, plus fog volumes (boxes of denser haze, see [`FogVolume`]): a room's dusty air
//! is far denser than the clear air outside, which is what makes its shafts and shadows stand out, head on as well as
//! side on (looking towards the sun through a window, the long stretch of sunlit air outside would otherwise drown
//! the room's shadows). Unreal's local fog volumes, HDRP's local volumetric fog and Godot's fog volumes are the same.
//!
//! The march runs at a fixed resolution (`MEDIUM`), and it uses the rasteriser's depth, so surfaces drawn by the ray
//! tracer (Raytraced nodes) get no haze in this version.
//!
//! Point and spot lights (up to `MAX_VOLUME_LIGHTS`, from `Renderer3d::volume_lights`, given with
//! [`set_local_lights`](Volumetrics::set_local_lights)) scatter too: the march clips each view ray to the light's sphere
//! (its range) and marches that interval with its own jittered steps (as NVIDIA's and HDRP's volumetrics clamp a
//! spot light to its cone), testing the light's shadow cubes at each step, masking a spot light by its cone, with
//! the same range falloff as the surfaces get. The transmittance to each step is the sun march's, read back from its
//! steps. The effect runs with the sun, with point and spot lights, or both.

use std::any::Any;

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;

use super::{HDR_FORMAT, PostBase, PostContext, PostImage, PostProcess, PostPush, PostSetup, RtCamera, Result, SceneInputs};
use crate::render3d::{MAX_VOLUME_LIGHTS, SunVolume, VolumeLights};
use crate::renderer::FRAMES_IN_FLIGHT;
use crate::properties::{Property, PropertyValue};
use crate::{Graphics, Tex2D, TexCube};

const MARCH_SPV: &[u8] = include_bytes!("../../shaders/volume_march.comp.spv");
const TEMPORAL_SPV: &[u8] = include_bytes!("../../shaders/volume_temporal.comp.spv");
const SHAFTS_SPV: &[u8] = include_bytes!("../../shaders/volume_shafts.comp.spv");
const APPLY_FRAG_SPV: &[u8] = include_bytes!("../../shaders/volume_apply.frag.spv");

/// The march's resolution: the haze is low-frequency, so it is marched at a quarter of a 1080p picture's area.
const MEDIUM: [u32; 2] = [960, 540];
/// The haze's global density (per metre) unless set (see `Volumetrics::set_fog_density`): how much light each metre
/// scatters and absorbs.
const FOG_DENSITY: f32 = 0.04;
/// The haze of the open sky (per metre), where a ray reaches the sky: thin, so the air shows the sun's shafts through the gaps in
/// the clouds without washing the sky out (see `Volumetrics::set_sky_haze`).
const SKY_HAZE: f32 = 0.0003;
/// The most fog volumes the haze reads (see [`FogVolume`]).
pub const MAX_FOG_VOLUMES: usize = 8;
/// The Henyey-Greenstein anisotropy: how strongly the haze scatters forward (towards the sun, seen through it).
const PHASE_G: f32 = 0.7;
/// How much brighter the sun scatters in the haze than it lights surfaces. Engines keep the haze thin and boost the
/// sun's scattering instead (Unreal's directional light has a "volumetric scattering intensity"); it is not physical.
const SUN_SCATTER_INTENSITY: f32 = 2.5;
/// The ambient light the haze scatters when nothing else is set: the renderer's default environment (a flat grey of
/// 0.25) at its default strength (1).
const DEFAULT_AMBIENT: [f32; 3] = [0.25, 0.25, 0.25];
/// How strongly the haze scatters the ambient light, as the sun's `SUN_SCATTER_INTENSITY` (Unreal's sky light has the
/// same "volumetric scattering intensity"). Below 1, so the shadowed air is lifted from black but the shafts keep
/// their contrast.
const AMBIENT_SCATTER_INTENSITY: f32 = 0.35;
/// The sun disc the march draws where a ray reaches the sky: its angular radius (degrees; the real sun is 0.27, a
/// larger disc reads better on screen) and its radiance as a multiple of the sun's light (colour x intensity).
const SUN_DISC_RADIUS_DEGREES: f32 = 0.8;
const SUN_DISC_BRIGHTNESS: f32 = 30.0;
/// How brightly point and spot lights scatter in the haze, relative to how they light surfaces (as the sun's), unless
/// set with `set_local_scatter_intensity`.
const LOCAL_SCATTER_INTENSITY: f32 = 2.5;
/// The rays' strength (see `volume_shafts.comp`; 0 turns them off) unless set with `set_ray_strength`.
const RAY_STRENGTH: f32 = 0.15;
/// The light shaft occlusion (see `volume_shafts.comp`): samples along each texel's line to the sun on screen, how
/// far along it they reach (1 = all the way to the sun), the decay per sample (so the nearer samples count most), and
/// the strength (1 = the blurred lit fraction scales the scattering fully, where the view faces the sun).
const SHAFT_SAMPLES: u32 = 64;
const SHAFT_DENSITY: f32 = 1.0;
const SHAFT_DECAY: f32 = 0.97;
const SHAFT_STRENGTH: f32 = 1.0;
/// This frame's weight in the temporal blend: the history keeps the rest, so about 1 / this frames are averaged.
const TEMPORAL_WEIGHT: f32 = 0.1;

/// A box of denser haze, in world space (axis-aligned): its density is added to the global density inside it,
/// fading in over `edge` metres from its faces (0 for a hard edge). Fill a dusty room with one, so its air is
/// denser than the clear air outside.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FogVolume {
    pub min: glam::Vec3,
    pub max: glam::Vec3,
    /// Added density (per metre).
    pub density: f32,
    /// How far in from the faces the density fades in (metres).
    pub edge: f32,
}

/// Drifting noise in the fog volumes' density (not the global haze): uneven dust, so the shafts get texture and
/// move. The density is scaled by a smooth noise around 1, so the average stays the same.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FogNoise {
    /// The size of the noise's cells (metres): about the size of the dust's clumps.
    pub scale: f32,
    /// 0 for even density, 1 for the full range (from none to twice the volume's density).
    pub strength: f32,
    /// How the noise drifts (metres per second).
    pub wind: glam::Vec3,
}

/// The fog volumes as the march reads them (std140): the count, then each box's corners, with the density in the
/// low corner's w and the edge in the high corner's w.
#[repr(C)]
#[derive(Clone, Copy)]
struct FogBlock {
    count: [u32; 4],
    box_min: [[f32; 4]; MAX_FOG_VOLUMES],
    box_max: [[f32; 4]; MAX_FOG_VOLUMES],
    /// x: 1 / the noise's cell size; y: its strength; z: the time (seconds).
    noise: [f32; 4],
    /// xyz: the noise's drift (metres per second).
    wind: [f32; 4],
    /// x: how many point and spot lights follow.
    light_count: [u32; 4],
    /// Per light: position (xyz) and range (w).
    light_pos: [[f32; 4]; MAX_VOLUME_LIGHTS],
    /// Per light: the radiance it scatters (rgb: colour x intensity x the scatter intensity).
    light_colour: [[f32; 4]; MAX_VOLUME_LIGHTS],
    /// Per light: a spot light's direction (xyz) and the cosine of its outer angle (w).
    light_dir: [[f32; 4]; MAX_VOLUME_LIGHTS],
    /// Per light: x the cosine of a spot light's inner angle; y 1 when it has a shadow cube this frame; z 1 when
    /// its static cube is read too; w 1 for a spot light.
    light_extra: [[f32; 4]; MAX_VOLUME_LIGHTS],
}

/// A buffer the CPU writes every frame (mapped).
struct HostBuffer {
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
}

/// A storage image and its view.
struct Storage {
    image: vk::Image,
    view: vk::ImageView,
    allocation: Option<Allocation>,
}

/// One slot of the history ring: a frame's march, the depth each texel marched to (and its lit fraction), the
/// blended result, and the light shaft occlusion. The frame after reads this slot's depth and result as its history.
struct Slot {
    medium: Storage,
    medium_depth: Storage,
    history: Storage,
    shafts: Storage,
}

/// One frame in flight's descriptor sets (rewritten every frame, so a set is never changed while the GPU reads it).
struct Sets {
    march: vk::DescriptorSet,
    temporal: vk::DescriptorSet,
    shafts: vk::DescriptorSet,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MarchPush {
    inv_view_proj: [f32; 16],
    camera: [f32; 4],
    /// xyz: the camera's forward direction; w: the open sky's haze density (see `Volumetrics::set_sky_haze`).
    forward: [f32; 4],
    /// x: near plane; y: far plane (the depth buffer's); z: density; w: the phase's anisotropy g.
    params: [f32; 4],
    sun_colour: [f32; 4],
    to_sun: [f32; 4],
    windows: [[f32; 4]; 3],
    /// x: depth at 0; y: 1 / depth range.
    shadow: [f32; 4],
    /// x, y: the medium's size in pixels; z: the frame number (for the jitter).
    size: [u32; 4],
    /// rgb: the ambient radiance the haze scatters (the environment's average, times the ambient strength).
    ambient: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TemporalPush {
    inv_view_proj: [f32; 16],
    prev_view_proj: [f32; 16],
    camera: [f32; 4],
    forward: [f32; 4],
    /// x: this frame's weight; y: 1 when the history is valid.
    params: [f32; 4],
    size: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ShaftsPush {
    inv_view_proj: [f32; 16],
    camera: [f32; 4],
    to_sun: [f32; 4],
    /// xy: the sun's position on screen (texture coordinates); z: 1 when the sun is in front of the camera.
    sun_uv: [f32; 4],
    /// x: density; y: decay; z: strength.
    params: [f32; 4],
    /// x, y: the image's size; z: samples per texel.
    size: [u32; 4],
}

/// The volumetric lighting effect (see the module docs). Call [`prepare`](Self::prepare) every frame, before the frame
/// is drawn; without a sun it does nothing.
pub struct Volumetrics {
    base: PostBase,
    gfx: Graphics,
    slots: [Slot; 2],
    sets: Vec<Sets>,
    /// Per frame in flight: the fog volumes, as the march reads them.
    fog_buffers: Vec<HostBuffer>,
    /// The global density, and the fog volumes (see `set_fog_density` and `set_fog_volumes`).
    fog_density: f32,
    /// The open sky's haze (see `set_sky_haze`).
    sky_density: f32,
    fog_volumes: Vec<FogVolume>,
    fog_noise: Option<FogNoise>,
    /// When the effect started: the noise's clock.
    start: std::time::Instant,
    /// The rays' strength (see `set_ray_strength`).
    ray_strength: f32,
    /// How brightly the sun scatters in the haze (see `set_sun_scatter_intensity`).
    sun_scatter: f32,
    /// How brightly the point and spot lights scatter (see `set_local_scatter_intensity`).
    local_scatter: f32,
    /// The global switch (see `set_enabled`): off, the effect does nothing whatever it is given.
    global_on: bool,
    /// Whether the march draws the sun disc where a ray reaches the sky (see `set_sun_disc`).
    sun_disc: bool,
    /// This frame's point and spot lights (see `set_local_lights`; cleared by `prepare`).
    locals: Option<VolumeLights>,
    /// Bound in place of a missing shadow map: a cube and a flat map that read fully lit.
    fallback_cube: Option<TexCube>,
    fallback_flat: Option<Tex2D>,
    /// `prepare` calls, and the one the last recorded frame followed: the history is valid only when the effect
    /// also ran in the frame before.
    prepared: u64,
    recorded: u64,
    pool: vk::DescriptorPool,
    march_set_layout: vk::DescriptorSetLayout,
    march_layout: vk::PipelineLayout,
    march: vk::Pipeline,
    temporal_set_layout: vk::DescriptorSetLayout,
    temporal_layout: vk::PipelineLayout,
    temporal: vk::Pipeline,
    shafts_set_layout: vk::DescriptorSetLayout,
    shafts_layout: vk::PipelineLayout,
    shafts: vk::Pipeline,
    apply: vk::Pipeline,
    depth_sampler: vk::Sampler,
    history_sampler: vk::Sampler,
    /// Frames recorded so far: picks the slot and the jitter.
    counter: u32,
    /// Whether the slots' images have their first layout yet.
    initialised: bool,
    /// Whether last frame's slot holds a result this frame can use (false after the effect was off).
    history_valid: bool,
    /// Last frame's view-projection, for reprojecting into its history.
    prev_view_proj: [f32; 16],
    /// The ambient radiance the haze scatters (see [`set_ambient`](Self::set_ambient)).
    ambient: [f32; 3],
    /// The light shaft occlusion's strength (see [`set_shaft_strength`](Self::set_shaft_strength)).
    shaft_strength: f32,
    /// This frame's inputs, from `prepare`.
    camera: Option<RtCamera>,
    sun: Option<SunVolume>,
}

impl Volumetrics {
    /// The effect. Its pipelines are built here; it is on while [`prepare`](Self::prepare) is given a sun.
    pub fn new(setup: &PostSetup) -> Result<Self> {
        let gfx = setup.graphics().clone();
        let device = gfx.device().clone();
        let base = PostBase::new("Volumetric lighting", false);

        // The march: the three cascade depth maps and the scene's depth (sampled), then the medium and its depths.
        let march_set_layout = set_layout(&device, &[
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::UNIFORM_BUFFER,
            // Bindings 7 to 10: each point or spot light's shadow cube; 11 to 14: its static cube.
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            // Binding 15: the clouds' shadows on the world (in the far cascade's window).
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        ])?;
        // The temporal pass: this frame's medium and depths, last frame's result and depths, and the result.
        let temporal_set_layout = set_layout(&device, &[
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::STORAGE_IMAGE,
        ])?;
        // The light shaft occlusion: the march's depths and lit fractions, and the multiplier it writes.
        let shafts_set_layout = set_layout(&device, &[vk::DescriptorType::COMBINED_IMAGE_SAMPLER, vk::DescriptorType::STORAGE_IMAGE, vk::DescriptorType::COMBINED_IMAGE_SAMPLER])?;
        let march_layout = pipeline_layout(&device, march_set_layout, std::mem::size_of::<MarchPush>())?;
        let shafts_layout = pipeline_layout(&device, shafts_set_layout, std::mem::size_of::<ShaftsPush>())?;
        let shafts = compute_pipeline(&device, SHAFTS_SPV, shafts_layout)?;
        let temporal_layout = pipeline_layout(&device, temporal_set_layout, std::mem::size_of::<TemporalPush>())?;
        let march = compute_pipeline(&device, MARCH_SPV, march_layout)?;
        let temporal = compute_pipeline(&device, TEMPORAL_SPV, temporal_layout)?;
        let apply = setup.pipeline(APPLY_FRAG_SPV, HDR_FORMAT)?;

        // Depths are read at the nearest texel; the history is read bilinearly where it reprojects to.
        let depth_sampler = sampler(&device, vk::Filter::NEAREST)?;
        let history_sampler = sampler(&device, vk::Filter::LINEAR)?;

        let frames_count = FRAMES_IN_FLIGHT as u32;
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(3 * frames_count).pool_sizes(&[
                    vk::DescriptorPoolSize::default().ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).descriptor_count(17 * frames_count),
                    vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(6 * frames_count),
                    vk::DescriptorPoolSize::default().ty(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(frames_count),
                ]),
                None,
            )?
        };
        let mut sets = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
            let allocated = unsafe {
                device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[march_set_layout, temporal_set_layout, shafts_set_layout]))?
            };
            sets.push(Sets { march: allocated[0], temporal: allocated[1], shafts: allocated[2] });
        }
        let slots = [new_slot(&gfx)?, new_slot(&gfx)?];
        let fog_buffers = (0..FRAMES_IN_FLIGHT).map(|_| host_buffer(&gfx, "volume fog volumes", std::mem::size_of::<FogBlock>() as u64)).collect::<Result<Vec<_>>>()?;
        // Fully lit stand-ins: a cube whose every distance reads 1 (the far end of the range), and a white flat map
        // (depth 1) for the sun's cascades when there is no sun.
        let one = vec![1.0f32; 4];
        let fallback_cube = TexCube::from_faces(&gfx, 1, &[one.clone(), one.clone(), one.clone(), one.clone(), one.clone(), one])?;
        let fallback_flat = Tex2D::from_rgba8_linear(&gfx, 1, 1, &[255, 255, 255, 255])?;

        Ok(Self {
            base,
            gfx,
            slots,
            sets,
            fog_buffers,
            fog_density: FOG_DENSITY,
            sky_density: SKY_HAZE,
            fog_volumes: Vec::new(),
            fog_noise: None,
            start: std::time::Instant::now(),
            ray_strength: RAY_STRENGTH,
            sun_scatter: SUN_SCATTER_INTENSITY,
            local_scatter: LOCAL_SCATTER_INTENSITY,
            global_on: true,
            sun_disc: true,
            locals: None,
            fallback_cube: Some(fallback_cube),
            fallback_flat: Some(fallback_flat),
            prepared: 0,
            recorded: 0,
            pool,
            march_set_layout,
            march_layout,
            march,
            temporal_set_layout,
            temporal_layout,
            temporal,
            shafts_set_layout,
            shafts_layout,
            shafts,
            apply,
            depth_sampler,
            history_sampler,
            counter: 0,
            initialised: false,
            history_valid: false,
            prev_view_proj: [0.0; 16],
            ambient: DEFAULT_AMBIENT,
            shaft_strength: SHAFT_STRENGTH,
            camera: None,
            sun: None,
        })
    }

    /// This frame's inputs: the camera, and the sun's shadow data (from `Renderer3d::sun_volume`; `None` for no sun).
    /// Call every frame, first; then [`set_local_lights`](Self::set_local_lights) for point and spot lights. With
    /// neither a sun nor local lights the effect is off.
    pub fn prepare(&mut self, camera: RtCamera, sun: Option<SunVolume>) {
        self.base.enabled = self.global_on && sun.is_some();
        self.camera = Some(camera);
        self.sun = sun;
        self.locals = None;
        self.prepared += 1;
    }

    /// This frame's point and spot lights (from `Renderer3d::volume_lights`, after that frame's shadow pass), after
    /// [`prepare`](Self::prepare). They scatter in the haze with their shadows; spot lights within their cones.
    pub fn set_local_lights(&mut self, lights: VolumeLights) {
        if lights.is_empty() || !self.global_on {
            return;
        }
        self.base.enabled = true;
        self.locals = Some(lights);
    }

    /// Whether the march draws the sun as a disc where a ray reaches the open sky (on by default; it stands in for a
    /// sun in a sky that has none). Turn it off when the sky draws its own sun (see `render3d::Sky`).
    pub fn set_sun_disc(&mut self, on: bool) {
        self.sun_disc = on;
    }

    /// Whether the volumetric lighting is on (see [`PostProcess::set_enabled`], which switches it).
    pub fn is_globally_enabled(&self) -> bool {
        self.global_on
    }

    /// How brightly point and spot lights scatter in the haze, relative to how they light surfaces (2.5 by default,
    /// as the sun's).
    pub fn set_local_scatter_intensity(&mut self, intensity: f32) {
        self.local_scatter = intensity.max(0.0);
    }

    /// The ambient light the haze scatters: the environment's average radiance times the ambient strength (as the
    /// surfaces' ambient term; `Frame3d::set_ambient`). The haze scatters it evenly, so shadowed air is not black.
    /// Defaults to the renderer's default environment (a grey of 0.25).
    pub fn set_ambient(&mut self, radiance: glam::Vec3) {
        self.ambient = radiance.max(glam::Vec3::ZERO).to_array();
    }

    /// The haze's global density (per metre; 0.04 by default). With fog volumes, keep it thin: the clear air outside.
    pub fn set_fog_density(&mut self, density: f32) {
        self.fog_density = density.max(0.0);
    }

    /// The open sky's haze (per metre; 0.0003 by default): where a ray reaches the sky, the march runs out to a few kilometres
    /// through this haze, lit by the sun where the clouds let it through. So the clouds cast god rays (the shafts through their
    /// gaps, cut off by their shadows), as the geometry does in a room. 0 turns the sky's shafts off.
    pub fn set_sky_haze(&mut self, density: f32) {
        self.sky_density = density.max(0.0);
    }

    /// The fog volumes: boxes of denser haze (see [`FogVolume`]). Up to [`MAX_FOG_VOLUMES`]; the rest are ignored.
    pub fn set_fog_volumes(&mut self, volumes: &[FogVolume]) {
        self.fog_volumes = volumes.iter().take(MAX_FOG_VOLUMES).copied().collect();
    }

    /// Drifting noise in the fog volumes' density (see [`FogNoise`]); `None` (the default) for even density.
    pub fn set_fog_noise(&mut self, noise: Option<FogNoise>) {
        self.fog_noise = noise;
    }

    /// How brightly the sun scatters in the haze, relative to how it lights surfaces (2.5 by default; not physical,
    /// as Unreal's "volumetric scattering intensity"). Raise it for stronger shafts; it does not change the surfaces.
    pub fn set_sun_scatter_intensity(&mut self, intensity: f32) {
        self.sun_scatter = intensity.max(0.0);
    }

    /// The rays' strength: the sun's light streaming outwards in screen space when looking towards the sun, cut by the
    /// occluders (0 off; 1 by default).
    pub fn set_ray_strength(&mut self, strength: f32) {
        self.ray_strength = strength.max(0.0);
    }

    /// How strongly the light shaft occlusion darkens the haze's shadows when looking towards the sun: 0 off, 1 (the
    /// default) fully.
    pub fn set_shaft_strength(&mut self, strength: f32) {
        self.shaft_strength = strength.clamp(0.0, 1.0);
    }
}

impl PostProcess for Volumetrics {
    fn base(&self) -> &PostBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PostBase {
        &mut self.base
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn resize(&mut self, _gfx: &Graphics, _extent: vk::Extent2D) -> Result<()> {
        Ok(())
    }

    /// The global switch: `false` turns the volumetric lighting off whatever `prepare` and `set_local_lights` are given
    /// (the lights' own `volumetric` flags still decide which lights scatter while it is on).
    fn set_enabled(&mut self, on: bool) {
        self.global_on = on;
        if !on {
            self.base.enabled = false;
        }
    }

    fn record(&mut self, cx: &PostContext, src: vk::ImageView, dst: &PostImage, frame: usize, scene: &SceneInputs) -> Result<()> {
        let Some(camera) = self.camera else { return Ok(()) };
        if self.sun.is_none() && self.locals.is_none() {
            return Ok(());
        }
        // The history is valid only when the effect also ran in the frame before (it stays put while the effect is off).
        let history_valid = self.history_valid && self.recorded + 1 == self.prepared;
        let gfx = self.gfx.clone();
        let device = gfx.device().clone();

        // This frame's fog volumes.
        let (noise, wind) = match self.fog_noise {
            Some(n) => ([1.0 / n.scale.max(1e-3), n.strength.clamp(0.0, 1.0), self.start.elapsed().as_secs_f32(), 0.0], [n.wind.x, n.wind.y, n.wind.z, 0.0]),
            None => ([1.0, 0.0, 0.0, 0.0], [0.0; 4]),
        };
        let mut block = FogBlock {
            count: [self.fog_volumes.len() as u32, 0, 0, 0],
            box_min: [[0.0; 4]; MAX_FOG_VOLUMES],
            box_max: [[0.0; 4]; MAX_FOG_VOLUMES],
            noise,
            wind,
            light_count: [0; 4],
            light_pos: [[0.0; 4]; MAX_VOLUME_LIGHTS],
            light_colour: [[0.0; 4]; MAX_VOLUME_LIGHTS],
            light_dir: [[0.0; 4]; MAX_VOLUME_LIGHTS],
            light_extra: [[0.0; 4]; MAX_VOLUME_LIGHTS],
        };
        for (i, v) in self.fog_volumes.iter().enumerate() {
            block.box_min[i] = [v.min.x, v.min.y, v.min.z, v.density.max(0.0)];
            block.box_max[i] = [v.max.x, v.max.y, v.max.z, v.edge.max(0.0)];
        }
        // This frame's point and spot lights.
        let locals: Vec<_> = self.locals.as_ref().map(|l| l.lights.clone()).unwrap_or_default();
        block.light_count[0] = locals.len() as u32;
        for (i, light) in locals.iter().enumerate() {
            let c = light.colour * self.local_scatter;
            block.light_pos[i] = [light.position.x, light.position.y, light.position.z, light.range];
            block.light_colour[i] = [c.x, c.y, c.z, 0.0];
            let (dir, cone, spot) = match light.spot {
                Some((dir, cone)) => (dir, cone, 1.0),
                None => (glam::Vec3::ZERO, [-1.0, -1.0], 0.0),
            };
            block.light_dir[i] = [dir.x, dir.y, dir.z, cone[1]];
            block.light_extra[i] = [cone[0], if light.shadow.is_some() { 1.0 } else { 0.0 }, if light.static_shadow.is_some() { 1.0 } else { 0.0 }, spot];
        }
        let fog_buffer = &mut self.fog_buffers[frame];
        let mapped = fog_buffer.allocation.as_mut().and_then(|a| a.mapped_slice_mut()).ok_or("fog volume buffer is not host-visible")?;
        mapped[..std::mem::size_of::<FogBlock>()].copy_from_slice(as_bytes(std::slice::from_ref(&block)));
        let fog_info = [vk::DescriptorBufferInfo::default().buffer(fog_buffer.buffer).offset(0).range(std::mem::size_of::<FogBlock>() as u64)];

        let sets = &self.sets[frame];
        let cur = &self.slots[(self.counter % 2) as usize];
        let prev = &self.slots[((self.counter + 1) % 2) as usize];

        // This frame's descriptors. Without a sun, its cascades are the fully lit stand-in (the march ignores them).
        let sun = self.sun.as_ref();
        let flat = self.fallback_flat.as_ref().map(|t| (t.view(), t.sampler())).ok_or("volumetrics destroyed")?;
        let lit_cube = self.fallback_cube.as_ref().map(|c| (c.view(), c.sampler())).ok_or("volumetrics destroyed")?;
        let cascades: [(vk::ImageView, vk::Sampler); 3] = sun.map_or([flat; 3], |s| s.depth);
        let depth_infos: Vec<vk::DescriptorImageInfo> = cascades
            .iter()
            .map(|&(view, sampler)| vk::DescriptorImageInfo::default().image_view(view).sampler(sampler).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL))
            .collect();
        // Each light's shadow cube and static cube (the stand-in where there is none).
        let cube_infos: Vec<[vk::DescriptorImageInfo; 1]> = (0..2 * MAX_VOLUME_LIGHTS)
            .map(|k| {
                let light = locals.get(k % MAX_VOLUME_LIGHTS);
                let cube = if k < MAX_VOLUME_LIGHTS { light.and_then(|l| l.shadow) } else { light.and_then(|l| l.static_shadow) };
                let (view, sampler) = cube.unwrap_or(lit_cube);
                [vk::DescriptorImageInfo::default().image_view(view).sampler(sampler).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]
            })
            .collect();
        let sampled = |view: vk::ImageView, sampler: vk::Sampler| [vk::DescriptorImageInfo::default().image_view(view).sampler(sampler).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let storage = |view: vk::ImageView| [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)];
        let scene_depth_info = sampled(scene.scene_depth, self.depth_sampler);
        // The clouds' shadows (white, no shadow, without a sun).
        let (cloud_view, cloud_sampler) = sun.map_or(flat, |s| s.cloud_shadow);
        let cloud_shadow_info = sampled(cloud_view, cloud_sampler);
        let medium_info = storage(cur.medium.view);
        let medium_depth_info = storage(cur.medium_depth.view);
        let history_out_info = storage(cur.history.view);
        let history_in_info = sampled(prev.history.view, self.history_sampler);
        let history_depth_info = sampled(prev.medium_depth.view, self.depth_sampler);
        // The shafts read this frame's depths and lit fractions at the nearest texel (32-bit floats need not be
        // filterable); the blur averages many of them.
        let marched_info = sampled(cur.medium_depth.view, self.depth_sampler);
        let shafts_info = storage(cur.shafts.view);
        let resolved_info = sampled(cur.history.view, self.history_sampler);
        fn write<'a>(set: vk::DescriptorSet, binding: u32, ty: vk::DescriptorType, info: &'a [vk::DescriptorImageInfo]) -> vk::WriteDescriptorSet<'a> {
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).descriptor_type(ty).image_info(info)
        }
        let sampler_ty = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
        let storage_ty = vk::DescriptorType::STORAGE_IMAGE;
        let mut writes = vec![
            write(sets.march, 0, sampler_ty, &depth_infos[0..1]),
            write(sets.march, 1, sampler_ty, &depth_infos[1..2]),
            write(sets.march, 2, sampler_ty, &depth_infos[2..3]),
            write(sets.march, 3, sampler_ty, &scene_depth_info),
            write(sets.march, 4, storage_ty, &medium_info),
            write(sets.march, 5, storage_ty, &medium_depth_info),
            vk::WriteDescriptorSet::default().dst_set(sets.march).dst_binding(6).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&fog_info),
            write(sets.temporal, 0, storage_ty, &medium_info),
            write(sets.temporal, 1, storage_ty, &medium_depth_info),
            write(sets.temporal, 2, sampler_ty, &history_in_info),
            write(sets.temporal, 3, sampler_ty, &history_depth_info),
            write(sets.temporal, 4, storage_ty, &history_out_info),
            write(sets.shafts, 0, sampler_ty, &marched_info),
            write(sets.shafts, 1, storage_ty, &shafts_info),
            write(sets.shafts, 2, sampler_ty, &resolved_info),
        ];
        for (k, info) in cube_infos.iter().enumerate() {
            writes.push(write(sets.march, 7 + k as u32, sampler_ty, info));
        }
        writes.push(write(sets.march, 15, sampler_ty, &cloud_shadow_info));
        unsafe { device.update_descriptor_sets(&writes, &[]) };

        // The pushes. The depth is decoded with the depth buffer's own near and far planes.
        // Without a sun: no sun light (sun_colour.w 0), no disc, no shafts.
        let no_params = [0.0f32; 4 * 3 + 5];
        let p = sun.map_or(&no_params, |s| &s.params);
        let (sun_colour, to_sun) = match sun {
            Some(s) => (s.colour * self.sun_scatter, s.to_light.normalize_or_zero()),
            None => (glam::Vec3::ZERO, glam::Vec3::Y),
        };
        let view_proj = camera.view_proj.to_cols_array();
        let inv_view_proj = camera.view_proj.inverse().to_cols_array();
        let camera_pos = [camera.position.x, camera.position.y, camera.position.z, 0.0];
        // w: the open sky's haze density (the march of a sky pixel runs out to the sky's reach with it).
        let forward = [camera.forward.x, camera.forward.y, camera.forward.z, self.sky_density];
        let march_push = MarchPush {
            inv_view_proj,
            camera: camera_pos,
            forward,
            params: [camera.near, camera.far, self.fog_density, PHASE_G],
            sun_colour: [sun_colour.x, sun_colour.y, sun_colour.z, if sun.is_some() { 1.0 } else { 0.0 }],
            to_sun: [to_sun.x, to_sun.y, to_sun.z, SUN_DISC_RADIUS_DEGREES.to_radians().cos()],
            windows: [[p[0], p[1], p[2], p[3]], [p[4], p[5], p[6], p[7]], [p[8], p[9], p[10], p[11]]],
            shadow: [p[12], p[13], 0.0, 0.0],
            size: [MEDIUM[0], MEDIUM[1], self.counter % 1024, 0],
            ambient: [
                self.ambient[0] * AMBIENT_SCATTER_INTENSITY,
                self.ambient[1] * AMBIENT_SCATTER_INTENSITY,
                self.ambient[2] * AMBIENT_SCATTER_INTENSITY,
                // The sun disc's radiance, relative to sun_colour (which carries the scatter intensity).
                if sun.is_some() && self.sun_disc { SUN_DISC_BRIGHTNESS / self.sun_scatter.max(1e-3) } else { 0.0 },
            ],
        };
        let temporal_push = TemporalPush {
            inv_view_proj,
            prev_view_proj: self.prev_view_proj,
            camera: camera_pos,
            forward,
            params: [TEMPORAL_WEIGHT, if history_valid { 1.0 } else { 0.0 }, 0.0, 0.0],
            size: [MEDIUM[0], MEDIUM[1], 0, 0],
        };

        // The sun's position on screen: a point far along the direction to it, projected.
        let sun_clip = camera.view_proj * (camera.position + to_sun * 1000.0).extend(1.0);
        let sun_in_front = sun.is_some() && sun_clip.w > 1e-4;
        let sun_uv = if sun_in_front { [sun_clip.x / sun_clip.w * 0.5 + 0.5, sun_clip.y / sun_clip.w * 0.5 + 0.5] } else { [0.0, 0.0] };
        let shafts_push = ShaftsPush {
            inv_view_proj,
            camera: camera_pos,
            to_sun: [to_sun.x, to_sun.y, to_sun.z, 0.0],
            sun_uv: [sun_uv[0], sun_uv[1], if sun_in_front { 1.0 } else { 0.0 }, 0.0],
            params: [SHAFT_DENSITY, SHAFT_DECAY, self.shaft_strength, self.ray_strength],
            size: [MEDIUM[0], MEDIUM[1], SHAFT_SAMPLES, 0],
        };

        let first_use: Vec<vk::Image> = if self.initialised {
            Vec::new()
        } else {
            self.slots.iter().flat_map(|s| [s.medium_depth.image, s.history.image]).collect()
        };
        let (medium, medium_depth, history, shafts_image) = (cur.medium.image, cur.medium_depth.image, cur.history.image, cur.shafts.image);
        let (shafts, shafts_layout, shafts_set) = (self.shafts, self.shafts_layout, sets.shafts);
        let (march, march_layout, march_set) = (self.march, self.march_layout, sets.march);
        let (temporal, temporal_layout, temporal_set) = (self.temporal, self.temporal_layout, sets.temporal);
        // Earlier frames read these images (the temporal pass and the apply): wait for those reads before writing.
        let readers = vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER;

        cx.compute(|cmd, device| unsafe {
            // The cascades were written by the shadow pass, and sampled by the lit pass: read them after.
            let depth_ready = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::SHADER_STORAGE_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&depth_ready));
            // The first frame: every slot's history and depths get a readable layout (their contents are not used:
            // the history is not valid yet).
            for &image in &first_use {
                transition(&device, cmd, image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE, readers, vk::AccessFlags2::SHADER_SAMPLED_READ);
            }
            for image in [medium, medium_depth, history, shafts_image] {
                transition(&device, cmd, image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL, readers, vk::AccessFlags2::NONE, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE);
            }

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, march);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, march_layout, 0, &[march_set], &[]);
            device.cmd_push_constants(cmd, march_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(std::slice::from_ref(&march_push)));
            device.cmd_dispatch(cmd, MEDIUM[0].div_ceil(8), MEDIUM[1].div_ceil(8), 1);

            let marched = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&marched));
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, temporal);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, temporal_layout, 0, &[temporal_set], &[]);
            device.cmd_push_constants(cmd, temporal_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(std::slice::from_ref(&temporal_push)));
            device.cmd_dispatch(cmd, MEDIUM[0].div_ceil(8), MEDIUM[1].div_ceil(8), 1);

            // The result and the depths: read by the apply now, and by the next frame's temporal pass.
            for image in [medium_depth, history] {
                transition(&device, cmd, image, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE, readers, vk::AccessFlags2::SHADER_SAMPLED_READ);
            }

            // The light shaft occlusion, from this frame's lit fractions (now readable).
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, shafts);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, shafts_layout, 0, &[shafts_set], &[]);
            device.cmd_push_constants(cmd, shafts_layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(std::slice::from_ref(&shafts_push)));
            device.cmd_dispatch(cmd, MEDIUM[0].div_ceil(8), MEDIUM[1].div_ceil(8), 1);
            transition(&device, cmd, shafts_image, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE, readers, vk::AccessFlags2::SHADER_SAMPLED_READ);
        });

        // The apply: the picture through the medium, upsampled with the depth (tint: the depth buffer's planes).
        let push = PostPush::for_target(dst.extent(), [0.0; 4], [camera.near, camera.far, 0.0]);
        cx.begin(dst);
        cx.draw(self.apply, &[src, cur.history.view, cur.medium_depth.view, scene.scene_depth, cur.shafts.view], push)?;
        cx.end(dst);

        self.initialised = true;
        self.history_valid = true;
        self.recorded = self.prepared;
        self.prev_view_proj = view_proj;
        self.counter = self.counter.wrapping_add(1);
        Ok(())
    }

    fn properties(&self) -> Vec<Property> {
        vec![
            Property::float("Fog density", 0.0, 0.2, 0.001, self.fog_density),
            Property::float("Sky haze", 0.0, 0.003, 0.0001, self.sky_density),
            Property::float("Sun scatter", 0.0, 12.0, 0.1, self.sun_scatter),
            Property::float("Local scatter", 0.0, 12.0, 0.1, self.local_scatter),
            Property::float("Ray strength", 0.0, 1.0, 0.05, self.ray_strength),
            Property::float("Shaft strength", 0.0, 2.0, 0.05, self.shaft_strength),
            Property::vec3("Ambient", 0.0, 2.0, 0.05, self.ambient),
            Property::boolean("Sun disc", self.sun_disc),
        ]
    }

    fn set_property(&mut self, name: &str, value: PropertyValue) -> bool {
        match (name, value) {
            ("Fog density", PropertyValue::Float(v)) => self.set_fog_density(v),
            ("Sky haze", PropertyValue::Float(v)) => self.set_sky_haze(v),
            ("Sun scatter", PropertyValue::Float(v)) => self.set_sun_scatter_intensity(v),
            ("Local scatter", PropertyValue::Float(v)) => self.set_local_scatter_intensity(v),
            ("Ray strength", PropertyValue::Float(v)) => self.set_ray_strength(v),
            ("Shaft strength", PropertyValue::Float(v)) => self.set_shaft_strength(v),
            ("Ambient", PropertyValue::Vec3(v)) => self.ambient = v,
            ("Sun disc", PropertyValue::Bool(v)) => self.sun_disc = v,
            _ => return false,
        }
        true
    }

    fn destroy(&mut self, gfx: &Graphics) {
        let device = gfx.device();
        unsafe {
            let _ = device.device_wait_idle();
            device.destroy_pipeline(self.march, None);
            device.destroy_pipeline(self.temporal, None);
            device.destroy_pipeline(self.shafts, None);
            device.destroy_pipeline(self.apply, None);
            device.destroy_pipeline_layout(self.march_layout, None);
            device.destroy_pipeline_layout(self.temporal_layout, None);
            device.destroy_pipeline_layout(self.shafts_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_descriptor_set_layout(self.march_set_layout, None);
            device.destroy_descriptor_set_layout(self.temporal_set_layout, None);
            device.destroy_descriptor_set_layout(self.shafts_set_layout, None);
            device.destroy_sampler(self.depth_sampler, None);
            device.destroy_sampler(self.history_sampler, None);
        }
        self.fallback_cube = None;
        self.fallback_flat = None;
        for mut buffer in self.fog_buffers.drain(..) {
            unsafe { gfx.device().destroy_buffer(buffer.buffer, None) };
            if let Some(allocation) = buffer.allocation.take() {
                gfx.free(allocation);
            }
        }
        for slot in &mut self.slots {
            for storage in [&mut slot.medium, &mut slot.medium_depth, &mut slot.history, &mut slot.shafts] {
                destroy_storage(gfx, storage);
            }
        }
    }
}

/// A uniform buffer of `bytes` the CPU writes every frame (mapped).
fn host_buffer(gfx: &Graphics, name: &str, bytes: u64) -> Result<HostBuffer> {
    let device = gfx.device();
    let buffer = unsafe {
        device.create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::UNIFORM_BUFFER).sharing_mode(vk::SharingMode::EXCLUSIVE), None)?
    };
    let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mut allocation = gfx.allocate(name, reqs, MemoryLocation::CpuToGpu, true)?;
    unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())? };
    if allocation.mapped_slice_mut().is_none() {
        return Err("fog volume buffer is not mapped".into());
    }
    Ok(HostBuffer { buffer, allocation: Some(allocation) })
}

/// A slot of the history ring (see [`Slot`]).
fn new_slot(gfx: &Graphics) -> Result<Slot> {
    Ok(Slot {
        medium: create_storage(gfx, "volume medium", vk::Format::R16G16B16A16_SFLOAT, MEDIUM)?,
        medium_depth: create_storage(gfx, "volume medium depth", vk::Format::R32G32_SFLOAT, MEDIUM)?,
        history: create_storage(gfx, "volume history", vk::Format::R16G16B16A16_SFLOAT, MEDIUM)?,
        shafts: create_storage(gfx, "volume shafts", vk::Format::R16G16B16A16_SFLOAT, MEDIUM)?,
    })
}

/// A compute descriptor set layout with one descriptor of each type, at bindings 0, 1, ...
fn set_layout(device: &ash::Device, types: &[vk::DescriptorType]) -> Result<vk::DescriptorSetLayout> {
    let bindings: Vec<vk::DescriptorSetLayoutBinding> = types
        .iter()
        .enumerate()
        .map(|(i, &ty)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(ty).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
        .collect();
    Ok(unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)? })
}

/// A compute pipeline layout: one set, and push constants of `push_size` bytes.
fn pipeline_layout(device: &ash::Device, set_layout: vk::DescriptorSetLayout, push_size: usize) -> Result<vk::PipelineLayout> {
    let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(push_size as u32)];
    let set_layouts = [set_layout];
    Ok(unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&range), None)? })
}

/// A clamped sampler with `filter`.
fn sampler(device: &ash::Device, filter: vk::Filter) -> Result<vk::Sampler> {
    Ok(unsafe {
        device.create_sampler(
            &vk::SamplerCreateInfo::default()
                .mag_filter(filter)
                .min_filter(filter)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
            None,
        )?
    })
}

/// A 2D storage image of `format` and `extent`, sampled too, with its view.
fn create_storage(gfx: &Graphics, name: &str, format: vk::Format, extent: [u32; 2]) -> Result<Storage> {
    let device = gfx.device();
    let image = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width: extent[0], height: extent[1], depth: 1 })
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
    Ok(Storage { image, view, allocation: Some(allocation) })
}

fn destroy_storage(gfx: &Graphics, storage: &mut Storage) {
    if let Some(allocation) = storage.allocation.take() {
        unsafe {
            gfx.device().destroy_image_view(storage.view, None);
            gfx.device().destroy_image(storage.image, None);
        }
        gfx.free(allocation);
    }
}

/// A compute pipeline running `spv` with `layout`.
fn compute_pipeline(device: &ash::Device, spv: &[u8], layout: vk::PipelineLayout) -> Result<vk::Pipeline> {
    let info = vk::ShaderModuleCreateInfo { code_size: spv.len(), p_code: spv.as_ptr().cast(), ..Default::default() };
    let module = unsafe { device.create_shader_module(&info, None)? };
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    let infos = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
    let pipeline = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &infos, None).map_err(|(_, e)| format!("volumetric pipeline: {e:?}"))?[0] };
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

fn as_bytes<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: the push constants are repr(C) plain data.
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, std::mem::size_of_val(values)) }
}
