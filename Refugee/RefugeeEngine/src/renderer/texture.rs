//! [`Tex2D`]: a 2D GPU texture loaded from an image file or raw RGBA pixels.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;

use super::graphics::Graphics;
use super::swapchain::COLOR_RANGE;
use super::{Result, image_barrier};

/// A new id, unique among everything SmartDraw can draw (never reused). Used to group draws
/// that share a texture.
pub(crate) fn next_resource_id() -> u64 {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

/// A sampled 2D texture living in GPU memory.
///
/// Pixels are stored as `R8G8B8A8_SRGB` (colour data), sampled with linear filtering
/// and clamp-to-edge addressing. The texture frees its GPU objects when dropped.
pub struct Tex2D {
    id: u64,
    gfx: Graphics,
    image: vk::Image,
    view: vk::ImageView,
    sampler: vk::Sampler,
    allocation: Option<Allocation>,
    width: u32,
    height: u32,
}

impl Tex2D {
    const FORMAT: vk::Format = vk::Format::R8G8B8A8_SRGB;

    /// Loads an image file (PNG, JPEG, BMP, TGA) as colour data (sRGB: decoded to linear when sampled).
    pub fn load(gfx: &Graphics, path: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_format(gfx, path, Self::FORMAT)
    }

    /// Loads an image file as non-colour data (normal, roughness, metallic, occlusion): the
    /// values are used as stored, with no sRGB decoding.
    pub fn load_linear(gfx: &Graphics, path: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_format(gfx, path, vk::Format::R8G8B8A8_UNORM)
    }

    fn load_with_format(gfx: &Graphics, path: impl AsRef<Path>, format: vk::Format) -> Result<Self> {
        let path = path.as_ref();
        let img = image::open(path)
            .map_err(|e| format!("failed to load texture '{}': {e}", path.display()))?
            .into_rgba8();
        let (width, height) = img.dimensions();
        let tex = Self::from_rgba8_format(gfx, width, height, img.as_raw(), format)?;
        println!("[engine] Tex2D loaded '{}' ({width}x{height})", path.display());
        Ok(tex)
    }

    /// Creates a colour texture (sRGB) from tightly packed RGBA8 pixels (`width * height * 4` bytes).
    pub fn from_rgba8(gfx: &Graphics, width: u32, height: u32, pixels: &[u8]) -> Result<Self> {
        Self::from_rgba8_format(gfx, width, height, pixels, Self::FORMAT)
    }

    /// Creates a non-colour texture (UNORM, no sRGB decoding) from RGBA8 pixels.
    pub fn from_rgba8_linear(gfx: &Graphics, width: u32, height: u32, pixels: &[u8]) -> Result<Self> {
        Self::from_rgba8_format(gfx, width, height, pixels, vk::Format::R8G8B8A8_UNORM)
    }

    fn from_rgba8_format(gfx: &Graphics, width: u32, height: u32, pixels: &[u8], format: vk::Format) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err("texture size must be non-zero".into());
        }
        let size = width as u64 * height as u64 * 4;
        if pixels.len() as u64 != size {
            return Err(format!(
                "texture data is {} bytes, expected {size} for {width}x{height} RGBA8",
                pixels.len()
            )
            .into());
        }
        let device = gfx.device();

        // 1. Staging buffer in CPU-visible memory, filled with the pixels.
        let staging = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        let reqs = unsafe { device.get_buffer_memory_requirements(staging) };
        let mut staging_mem = gfx.allocate("tex2d staging", reqs, MemoryLocation::CpuToGpu, true)?;
        unsafe { device.bind_buffer_memory(staging, staging_mem.memory(), staging_mem.offset())? };
        staging_mem
            .mapped_slice_mut()
            .ok_or("staging memory is not host-visible")?[..pixels.len()]
            .copy_from_slice(pixels);

        // 2. The GPU image.
        let extent = vk::Extent3D { width, height, depth: 1 };
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(extent)
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let allocation = gfx.allocate("tex2d", reqs, MemoryLocation::GpuOnly, false)?;
        unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset())? };

        // 3. Copy staging -> image and leave it ready for sampling in shaders.
        let upload = gfx.immediate_submit(|device, cmd| unsafe {
            image_barrier(
                device,
                cmd,
                image,
                (vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
                (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE),
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(extent);
            device.cmd_copy_buffer_to_image(
                cmd,
                staging,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            image_barrier(
                device,
                cmd,
                image,
                (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE),
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
            );
        });

        // Staging is no longer needed whether or not the upload succeeded.
        unsafe { device.destroy_buffer(staging, None) };
        gfx.free(staging_mem);
        upload?;

        // 4. View + sampler for shader access.
        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(COLOR_RANGE),
                None,
            )?
        };
        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(vk::LOD_CLAMP_NONE),
                None,
            )?
        };

        Ok(Self {
            id: next_resource_id(),
            gfx: gfx.clone(),
            image,
            view,
            sampler,
            allocation: Some(allocation),
            width,
            height,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// (width, height) in pixels.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Unique id of this texture (never reused), used to group draws by texture.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Image view for binding in descriptor sets (layout: SHADER_READ_ONLY_OPTIMAL).
    pub(crate) fn view(&self) -> vk::ImageView {
        self.view
    }

    pub(crate) fn sampler(&self) -> vk::Sampler {
        self.sampler
    }
}

impl Drop for Tex2D {
    fn drop(&mut self) {
        let device = self.gfx.device();
        unsafe {
            // The texture may still be used by frames in flight. Waiting is simple and
            // safe; a deferred-destruction queue can replace this if it ever matters.
            let _ = device.device_wait_idle();
            device.destroy_sampler(self.sampler, None);
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
        }
        if let Some(allocation) = self.allocation.take() {
            self.gfx.free(allocation);
        }
    }
}
