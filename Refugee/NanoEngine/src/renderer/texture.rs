//! [`Tex2D`]: a 2D GPU texture loaded from an image file or raw RGBA pixels.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::{Device, vk};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;

use super::graphics::Graphics;
use super::swapchain::COLOR_RANGE;
use super::Result;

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

    /// Loads an image file for a 3D material: like [`load`](Self::load) (`srgb`) or
    /// [`load_linear`](Self::load_linear), but wrapping (so tiled UVs repeat) and with a full chain of
    /// mip levels (so it does not shimmer at a distance).
    pub fn load_material(gfx: &Graphics, path: impl AsRef<Path>, srgb: bool) -> Result<Self> {
        let format = if srgb { Self::FORMAT } else { vk::Format::R8G8B8A8_UNORM };
        Self::load_options(gfx, path, format, true)
    }

    fn load_with_format(gfx: &Graphics, path: impl AsRef<Path>, format: vk::Format) -> Result<Self> {
        Self::load_options(gfx, path, format, false)
    }

    fn load_options(gfx: &Graphics, path: impl AsRef<Path>, format: vk::Format, tiled: bool) -> Result<Self> {
        let path = path.as_ref();
        let img = image::open(path)
            .map_err(|e| format!("failed to load texture '{}': {e}", path.display()))?
            .into_rgba8();
        let (width, height) = img.dimensions();
        let tex = Self::from_rgba8_options(gfx, width, height, img.as_raw(), format, tiled)?;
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
        Self::from_rgba8_options(gfx, width, height, pixels, format, false)
    }

    /// `tiled`: wrapping addressing and a full mip chain (see [`load_material`](Self::load_material)).
    fn from_rgba8_options(gfx: &Graphics, width: u32, height: u32, pixels: &[u8], format: vk::Format, tiled: bool) -> Result<Self> {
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
        let mip_levels = if tiled { 32 - width.max(height).leading_zeros() } else { 1 };
        let usage = if tiled {
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED
        } else {
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED
        };
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(extent)
                    .mip_levels(mip_levels)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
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
            mip_barrier(
                device,
                cmd,
                image,
                0,
                mip_levels,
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
            // Each smaller level is the one before it, filtered down.
            let (mut level_width, mut level_height) = (width as i32, height as i32);
            for level in 1..mip_levels {
                mip_barrier(
                    device,
                    cmd,
                    image,
                    level - 1,
                    1,
                    (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
                    (vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::BLIT, vk::AccessFlags2::TRANSFER_WRITE),
                    (vk::PipelineStageFlags2::BLIT, vk::AccessFlags2::TRANSFER_READ),
                );
                let (next_width, next_height) = ((level_width / 2).max(1), (level_height / 2).max(1));
                let blit = vk::ImageBlit::default()
                    .src_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: level - 1, base_array_layer: 0, layer_count: 1 })
                    .src_offsets([vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: level_width, y: level_height, z: 1 }])
                    .dst_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: level, base_array_layer: 0, layer_count: 1 })
                    .dst_offsets([vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: next_width, y: next_height, z: 1 }]);
                device.cmd_blit_image(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[blit],
                    vk::Filter::LINEAR,
                );
                (level_width, level_height) = (next_width, next_height);
            }
            // The levels that were blitted from are source layouts; the last is still a destination.
            if mip_levels > 1 {
                mip_barrier(
                    device,
                    cmd,
                    image,
                    0,
                    mip_levels - 1,
                    (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                    (vk::PipelineStageFlags2::BLIT, vk::AccessFlags2::TRANSFER_READ),
                    (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                );
            }
            mip_barrier(
                device,
                cmd,
                image,
                mip_levels - 1,
                1,
                (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                (vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::BLIT, vk::AccessFlags2::TRANSFER_WRITE),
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
                    .subresource_range(vk::ImageSubresourceRange { level_count: mip_levels, ..COLOR_RANGE }),
                None,
            )?
        };
        let address = if tiled { vk::SamplerAddressMode::REPEAT } else { vk::SamplerAddressMode::CLAMP_TO_EDGE };
        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(address)
                    .address_mode_v(address)
                    .address_mode_w(address)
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

/// A layout change for `levels` mip levels of `image` from `base_level`, in one barrier.
#[allow(clippy::too_many_arguments)]
unsafe fn mip_barrier(
    device: &Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    base_level: u32,
    levels: u32,
    layouts: (vk::ImageLayout, vk::ImageLayout),
    src: (vk::PipelineStageFlags2, vk::AccessFlags2),
    dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)
        .old_layout(layouts.0)
        .new_layout(layouts.1)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange { base_mip_level: base_level, level_count: levels, ..COLOR_RANGE })];
    unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers)) };
}
