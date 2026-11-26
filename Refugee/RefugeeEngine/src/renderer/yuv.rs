//! [`YuvTexture`]: a video frame held as three 8-bit planes on the GPU, plus the math that
//! turns YUV into RGB.
//!
//! Decoders produce frames as planar YUV (usually 4:2:0: a full-size luma plane and two
//! half-size chroma planes). Converting that to RGB on the CPU is the slow part of playing
//! video, so we do not: the three planes are uploaded as they are, as three single-channel
//! textures, and the `yuv.frag` shader does the conversion per pixel. This module owns the
//! textures and works out the constants the shader needs.

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;

use super::graphics::Graphics;
use super::swapchain::COLOR_RANGE;
use super::texture::next_resource_id;
use super::{Result, image_barrier};

/// The colour standard a video was mastered in (what its Y, U and V mean).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YuvColorSpace {
    /// BT.601: standard definition.
    Bt601,
    /// BT.709: HD. The most common.
    Bt709,
    /// BT.2020: UHD.
    Bt2020,
}

/// How to turn a video's Y, U, V samples into RGB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct YuvConversion {
    pub space: YuvColorSpace,
    /// Full range (0..=255 for all planes) rather than the usual limited "TV" range
    /// (16..=235 luma, 16..=240 chroma).
    pub full_range: bool,
}

impl YuvConversion {
    /// The constants `yuv.frag` expects: three matrix rows and an offset, each a vec4, so that
    /// `rgb = M * (yuv - offset)` with `yuv` the raw samples in 0..1.
    pub fn constants(&self) -> [f32; 16] {
        let (kr, kb) = match self.space {
            YuvColorSpace::Bt601 => (0.299, 0.114),
            YuvColorSpace::Bt709 => (0.2126, 0.0722),
            YuvColorSpace::Bt2020 => (0.2627, 0.0593),
        };
        let kg = 1.0 - kr - kb;
        // Undo the range: limited range squeezes luma into 16..235 and chroma into 16..240.
        let (y_scale, c_scale, y_offset) = if self.full_range {
            (1.0, 1.0, 0.0)
        } else {
            (255.0 / 219.0, 255.0 / 224.0, 16.0 / 255.0)
        };
        let c_offset = 128.0 / 255.0;

        // From the definition Y = Kr R + Kg G + Kb B, Cb = (B - Y) / 2(1 - Kb),
        // Cr = (R - Y) / 2(1 - Kr), solved for R, G, B:
        let r_v = 2.0 * (1.0 - kr);
        let b_u = 2.0 * (1.0 - kb);
        let g_u = -kb * b_u / kg;
        let g_v = -kr * r_v / kg;
        [
            y_scale, 0.0, r_v * c_scale, 0.0, // R
            y_scale, g_u * c_scale, g_v * c_scale, 0.0, // G
            y_scale, b_u * c_scale, 0.0, 0.0, // B
            y_offset, c_offset, c_offset, 0.0, // offset
        ]
    }
}

struct Plane {
    image: vk::Image,
    view: vk::ImageView,
    allocation: Option<Allocation>,
    width: u32,
    height: u32,
}

/// A planar 4:2:0 YUV frame on the GPU, replaced in place by [`upload`](Self::upload) each
/// time a new video frame is due.
pub struct YuvTexture {
    gfx: Graphics,
    id: u64,
    width: u32,
    height: u32,
    planes: [Plane; 3],
    sampler: vk::Sampler,
    /// Host-visible buffer the planes are written to before being copied to the images.
    staging: vk::Buffer,
    staging_allocation: Option<Allocation>,
    /// Byte offsets of the three planes in the staging buffer.
    offsets: [usize; 3],
    conversion: YuvConversion,
    /// Whether a frame has been uploaded (before that there is nothing to draw).
    has_frame: bool,
}

fn align4(n: usize) -> usize {
    (n + 3) & !3
}

impl YuvTexture {
    const FORMAT: vk::Format = vk::Format::R8_UNORM;

    /// Creates textures for `width` x `height` video: a full-size luma plane and two
    /// chroma planes of half the size in each direction (rounded up).
    pub fn new(gfx: &Graphics, width: u32, height: u32, conversion: YuvConversion) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err("video size must be non-zero".into());
        }
        let device = gfx.device();
        let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
        let dims = [(width, height), (cw, ch), (cw, ch)];

        let mut planes = Vec::with_capacity(3);
        for (i, &(w, h)) in dims.iter().enumerate() {
            let image = unsafe {
                device.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(Self::FORMAT)
                        .extent(vk::Extent3D { width: w, height: h, depth: 1 })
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
            let allocation = gfx.allocate(["yuv y", "yuv u", "yuv v"][i], reqs, MemoryLocation::GpuOnly, false)?;
            unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset())? };
            let view = unsafe {
                device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(Self::FORMAT)
                        .subresource_range(COLOR_RANGE),
                    None,
                )?
            };
            planes.push(Plane { image, view, allocation: Some(allocation), width: w, height: h });
        }
        let planes: [Plane; 3] = planes.try_into().ok().expect("three planes");

        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };

        let sizes = [(width * height) as usize, (cw * ch) as usize, (cw * ch) as usize];
        let offsets = [0, align4(sizes[0]), align4(sizes[0]) + align4(sizes[1])];
        let total = offsets[2] + sizes[2];
        let staging = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(total as u64)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        let reqs = unsafe { device.get_buffer_memory_requirements(staging) };
        let staging_allocation = gfx.allocate("yuv staging", reqs, MemoryLocation::CpuToGpu, true)?;
        unsafe { device.bind_buffer_memory(staging, staging_allocation.memory(), staging_allocation.offset())? };

        Ok(Self {
            gfx: gfx.clone(),
            id: next_resource_id(),
            width,
            height,
            planes,
            sampler,
            staging,
            staging_allocation: Some(staging_allocation),
            offsets,
            conversion,
            has_frame: false,
        })
    }

    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn conversion(&self) -> YuvConversion {
        self.conversion
    }

    /// Whether any frame has been uploaded yet.
    pub fn has_frame(&self) -> bool {
        self.has_frame
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Image views of the Y, U and V planes (layout `SHADER_READ_ONLY_OPTIMAL`).
    pub(crate) fn views(&self) -> [vk::ImageView; 3] {
        [self.planes[0].view, self.planes[1].view, self.planes[2].view]
    }

    pub(crate) fn sampler(&self) -> vk::Sampler {
        self.sampler
    }

    /// Replaces the picture. The planes are tightly packed (no row padding): `y` is
    /// `width * height` bytes, `u` and `v` are `ceil(width / 2) * ceil(height / 2)` each.
    pub fn upload(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Result<()> {
        let data = [y, u, v];
        for (i, plane) in self.planes.iter().enumerate() {
            let expected = (plane.width * plane.height) as usize;
            if data[i].len() != expected {
                return Err(format!(
                    "plane {i} is {} bytes, expected {expected} for {}x{}",
                    data[i].len(),
                    plane.width,
                    plane.height
                )
                .into());
            }
        }

        // 1. Write the planes into the mapped staging buffer.
        let allocation = self.staging_allocation.as_mut().expect("staging allocation");
        let mapped = allocation.mapped_slice_mut().ok_or("staging memory is not host-visible")?;
        for i in 0..3 {
            mapped[self.offsets[i]..self.offsets[i] + data[i].len()].copy_from_slice(data[i]);
        }

        // 2. Copy to the images. The images may still be read by frames in flight; the
        //    barrier's source stage makes the copy wait for those reads.
        let first = !self.has_frame;
        let (staging, offsets) = (self.staging, self.offsets);
        let planes: Vec<(vk::Image, u32, u32)> =
            self.planes.iter().map(|p| (p.image, p.width, p.height)).collect();
        self.gfx.immediate_submit(|device, cmd| unsafe {
            let (old, src_stage, src_access) = if first {
                (vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE)
            } else {
                (
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                )
            };
            for (i, &(image, w, h)) in planes.iter().enumerate() {
                image_barrier(
                    device,
                    cmd,
                    image,
                    (old, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
                    (src_stage, src_access),
                    (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE),
                );
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(offsets[i] as u64)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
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
            }
        })?;
        self.has_frame = true;
        Ok(())
    }
}

impl Drop for YuvTexture {
    fn drop(&mut self) {
        let device = self.gfx.device();
        unsafe {
            // Frames in flight may still be sampling these.
            let _ = device.device_wait_idle();
            device.destroy_sampler(self.sampler, None);
            for plane in &mut self.planes {
                device.destroy_image_view(plane.view, None);
                device.destroy_image(plane.image, None);
                if let Some(a) = plane.allocation.take() {
                    self.gfx.free(a);
                }
            }
            device.destroy_buffer(self.staging, None);
            if let Some(a) = self.staging_allocation.take() {
                self.gfx.free(a);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The standard forward transform, written independently of `constants()`: RGB in 0..1 to
    /// the raw 8-bit samples (as 0..1 values) a video encoder would store.
    fn encode(space: YuvColorSpace, full_range: bool, rgb: [f32; 3]) -> [f32; 3] {
        let (kr, kb) = match space {
            YuvColorSpace::Bt601 => (0.299, 0.114),
            YuvColorSpace::Bt709 => (0.2126, 0.0722),
            YuvColorSpace::Bt2020 => (0.2627, 0.0593),
        };
        let kg = 1.0 - kr - kb;
        let y = kr * rgb[0] + kg * rgb[1] + kb * rgb[2];
        let cb = (rgb[2] - y) / (2.0 * (1.0 - kb));
        let cr = (rgb[0] - y) / (2.0 * (1.0 - kr));
        let (y8, cb8, cr8) = if full_range {
            (y * 255.0, 128.0 + cb * 255.0, 128.0 + cr * 255.0)
        } else {
            (16.0 + y * 219.0, 128.0 + cb * 224.0, 128.0 + cr * 224.0)
        };
        [y8 / 255.0, cb8 / 255.0, cr8 / 255.0]
    }

    /// What the shader computes: rgb = M * (yuv - offset).
    fn decode(c: &YuvConversion, yuv: [f32; 3]) -> [f32; 3] {
        let k = c.constants();
        let v = [yuv[0] - k[12], yuv[1] - k[13], yuv[2] - k[14]];
        let row = |r: usize| k[r * 4] * v[0] + k[r * 4 + 1] * v[1] + k[r * 4 + 2] * v[2];
        [row(0), row(1), row(2)]
    }

    #[test]
    fn decoding_inverts_encoding_for_every_standard_and_range() {
        let colors = [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.25, 0.5, 0.75],
            [0.9, 0.3, 0.1],
            [0.5, 0.5, 0.5],
        ];
        for space in [YuvColorSpace::Bt601, YuvColorSpace::Bt709, YuvColorSpace::Bt2020] {
            for full_range in [false, true] {
                let conv = YuvConversion { space, full_range };
                for rgb in colors {
                    let back = decode(&conv, encode(space, full_range, rgb));
                    for c in 0..3 {
                        assert!(
                            (back[c] - rgb[c]).abs() < 1e-4,
                            "{space:?} full={full_range} {rgb:?} -> {back:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn limited_range_black_and_white_land_on_16_and_235() {
        let conv = YuvConversion { space: YuvColorSpace::Bt709, full_range: false };
        let black = decode(&conv, [16.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0]);
        let white = decode(&conv, [235.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0]);
        for c in 0..3 {
            assert!(black[c].abs() < 1e-5, "{black:?}");
            assert!((white[c] - 1.0).abs() < 1e-5, "{white:?}");
        }
        // Full range: black is 0 and white is 255.
        let full = YuvConversion { space: YuvColorSpace::Bt709, full_range: true };
        let white = decode(&full, [1.0, 128.0 / 255.0, 128.0 / 255.0]);
        assert!((white[0] - 1.0).abs() < 1e-5 && (white[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn the_standards_really_differ() {
        // The same samples are a different colour under 601 and 709: using the wrong one
        // shifts hues, which is why the standard is passed along with the video.
        let samples = [0.5, 0.3, 0.7];
        let a = decode(&YuvConversion { space: YuvColorSpace::Bt601, full_range: true }, samples);
        let b = decode(&YuvConversion { space: YuvColorSpace::Bt709, full_range: true }, samples);
        assert!((a[0] - b[0]).abs() > 0.01 || (a[1] - b[1]).abs() > 0.01);
    }

    #[test]
    fn plane_offsets_are_aligned() {
        assert_eq!((align4(0), align4(1), align4(4), align4(5)), (0, 4, 4, 8));
    }
}
