//! Shadow quality settings and the GPU resources for point-light shadow maps.
//!
//! A point light's shadow is a cube map: six square faces, one per direction from the light.
//! Each texel stores the distance from the light to the nearest surface along that direction,
//! divided by the light's range. The lit pass compares each pixel's distance against it.

use ash::{Device, vk};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;

use crate::renderer::DEPTH_FORMAT;
use crate::Graphics;

use super::Result;

/// Format of the shadow distances: one float per texel.
pub(crate) const SHADOW_FORMAT: vk::Format = vk::Format::R32_SFLOAT;

/// How sharp and how smooth point-light shadows are. Higher settings use bigger shadow maps and
/// more filter samples, with a tighter filter, so the penumbra is smooth without visible noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShadowQuality {
    Ultra,
    High,
    #[default]
    Mid,
    Low,
}

impl ShadowQuality {
    /// Every setting, from highest to lowest.
    pub const ALL: [ShadowQuality; 4] = [ShadowQuality::Ultra, ShadowQuality::High, ShadowQuality::Mid, ShadowQuality::Low];

    pub fn name(self) -> &'static str {
        match self {
            ShadowQuality::Ultra => "Ultra",
            ShadowQuality::High => "High",
            ShadowQuality::Mid => "Mid",
            ShadowQuality::Low => "Low",
        }
    }

    /// Edge length of each cube face, in texels.
    pub fn resolution(self) -> u32 {
        match self {
            ShadowQuality::Ultra => 4096,
            ShadowQuality::High => 2048,
            ShadowQuality::Mid => 1024,
            ShadowQuality::Low => 512,
        }
    }

    /// How many samples the soft-shadow filter (PCF) takes per pixel.
    pub fn pcf_samples(self) -> u32 {
        match self {
            ShadowQuality::Ultra => 8,
            ShadowQuality::High => 6,
            ShadowQuality::Mid => 4,
            ShadowQuality::Low => 3,
        }
    }

    /// The softness of a point light's shadow edge, as an angle (radians) seen from the light. It
    /// is a look, not a cure for steps: the shader never filters narrower than about a texel and a
    /// half, so each setting is as soft as its texels need and no softer. The settings differ only a
    /// little, so the same scene looks the same at every quality, with more or less noise.
    pub fn pcf_radius(self) -> f32 {
        match self {
            ShadowQuality::Ultra => 0.0035,
            ShadowQuality::High => 0.004,
            ShadowQuality::Mid => 0.0045,
            ShadowQuality::Low => 0.005,
        }
    }

    /// The next setting down, wrapping from Low back to Ultra.
    pub fn next(self) -> Self {
        match self {
            ShadowQuality::Ultra => ShadowQuality::High,
            ShadowQuality::High => ShadowQuality::Mid,
            ShadowQuality::Mid => ShadowQuality::Low,
            ShadowQuality::Low => ShadowQuality::Ultra,
        }
    }
}

/// The renderer's global quality settings. Shadows are the first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RenderQuality {
    pub shadows: ShadowQuality,
}

/// One point light's shadow cube map: distances stored per face, with a view for each face (to
/// render into) and one view of the whole cube (to sample).
/// What a cube face was drawn from: the light's position, its range, and the version of the nodes
/// drawn into it. A face is drawn again only when this changes.
pub(crate) type ShadowKey = ([f32; 3], f32, u64);

pub(crate) struct ShadowCube {
    gfx: Graphics,
    pool: vk::DescriptorPool,
    image: vk::Image,
    pub(crate) cube_view: vk::ImageView,
    pub(crate) face_views: [vk::ImageView; 6],
    sampler: vk::Sampler,
    allocation: Option<Allocation>,
    pub(crate) set: vk::DescriptorSet,
    pub(crate) resolution: u32,
    /// The key each face was last drawn with (None: never drawn).
    pub(crate) keys: [Option<ShadowKey>; 6],
    /// Whether the cube has been drawn into (its image is then in the readable layout).
    pub(crate) initialized: bool,
}

impl ShadowCube {
    /// `default_flat`: the texture bound in the set's directional-map slot, which point lights
    /// leave unused.
    pub(crate) fn new(
        gfx: &Graphics,
        resolution: u32,
        pool: vk::DescriptorPool,
        layout: vk::DescriptorSetLayout,
        default_flat: (vk::ImageView, vk::Sampler),
        static_view: (vk::ImageView, vk::Sampler),
    ) -> Result<Self> {
        let device = gfx.device();
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE)
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(SHADOW_FORMAT)
                    .extent(vk::Extent3D { width: resolution, height: resolution, depth: 1 })
                    .mip_levels(1)
                    .array_layers(6)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let allocation = gfx.allocate("shadow cube", reqs, MemoryLocation::GpuOnly, false)?;
        unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset())? };

        let face_range = |layer: u32| vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: layer,
            layer_count: 1,
        };
        let mut face_views = [vk::ImageView::null(); 6];
        for (layer, view) in face_views.iter_mut().enumerate() {
            *view = unsafe {
                device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(SHADOW_FORMAT)
                        .subresource_range(face_range(layer as u32)),
                    None,
                )?
            };
        }
        let cube_view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::CUBE)
                    .format(SHADOW_FORMAT)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 6,
                    }),
                None,
            )?
        };
        // Nearest: a distance must not be blended with its neighbours before it is compared (that
        // would mix an occluder's distance with the floor's behind it). PCF does the softening.
        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(0.0),
                None,
            )?
        };
        let set = super::write_shadow_set(&device, pool, layout, (cube_view, sampler), [default_flat; super::dirshadow::CASCADES], static_view, default_flat)?;
        Ok(Self {
            gfx: gfx.clone(),
            pool,
            image,
            cube_view,
            face_views,
            sampler,
            allocation: Some(allocation),
            set,
            resolution,
            keys: [None; 6],
            initialized: false,
        })
    }

    pub(crate) fn image(&self) -> vk::Image {
        self.image
    }
}

impl Drop for ShadowCube {
    fn drop(&mut self) {
        let device = self.gfx.device();
        unsafe {
            let _ = device.free_descriptor_sets(self.pool, &[self.set]);
            for view in self.face_views {
                device.destroy_image_view(view, None);
            }
            device.destroy_image_view(self.cube_view, None);
            device.destroy_sampler(self.sampler, None);
            device.destroy_image(self.image, None);
        }
        if let Some(allocation) = self.allocation.take() {
            self.gfx.free(allocation);
        }
    }
}

/// The depth buffer the shadow faces are rendered with (one face at a time).
pub(crate) struct ShadowDepth {
    gfx: Graphics,
    image: vk::Image,
    pub(crate) view: vk::ImageView,
    allocation: Option<Allocation>,
    pub(crate) resolution: u32,
}

impl ShadowDepth {
    pub(crate) fn new(gfx: &Graphics, resolution: u32) -> Result<Self> {
        let device: &Device = gfx.device();
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(DEPTH_FORMAT)
                    .extent(vk::Extent3D { width: resolution, height: resolution, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let allocation = gfx.allocate("shadow depth", reqs, MemoryLocation::GpuOnly, false)?;
        unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset())? };
        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(DEPTH_FORMAT)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )?
        };
        Ok(Self { gfx: gfx.clone(), image, view, allocation: Some(allocation), resolution })
    }

    pub(crate) fn image(&self) -> vk::Image {
        self.image
    }
}

impl Drop for ShadowDepth {
    fn drop(&mut self) {
        let device = self.gfx.device();
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
        }
        if let Some(allocation) = self.allocation.take() {
            self.gfx.free(allocation);
        }
    }
}

impl ShadowCube {
    /// Forgets what the cube holds, so a pooled cube is drawn afresh (its memory and views stay).
    pub(crate) fn reset(&mut self) {
        self.keys = [None; 6];
        self.initialized = false;
    }

    /// The cube's view and sampler, as the lit passes read it.
    pub(crate) fn sampled(&self) -> (vk::ImageView, vk::Sampler) {
        (self.cube_view, self.sampler)
    }

    /// Points binding 4 of this cube's set (the static cube, read beside the dynamic one) at
    /// `static_view`. Called before the lit passes read the set; the frame's set is idle then.
    pub(crate) fn set_static_view(&self, device: &Device, static_view: (vk::ImageView, vk::Sampler)) {
        let info = [vk::DescriptorImageInfo::default()
            .sampler(static_view.1)
            .image_view(static_view.0)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&info);
        unsafe { device.update_descriptor_sets(&[write], &[]) };
    }
}
