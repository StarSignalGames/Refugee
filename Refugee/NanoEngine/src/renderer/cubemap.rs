//! Cube maps: six square faces of floating-point colour with a full mip chain. Used as
//! environments for image-based lighting: the mips give blurred irradiance for diffuse light and
//! progressively blurrier reflections for rough surfaces.

use std::path::Path;

use ash::{Device, vk};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;

use super::graphics::Graphics;
use super::Result;

/// Face data is RGBA32F. Floating point keeps the bright parts of an HDRI.
pub const CUBE_FORMAT: vk::Format = vk::Format::R32G32B32A32_SFLOAT;

/// Face file names, in Vulkan's layer order: +X, -X, +Y, -Y, +Z, -Z.
const FACE_NAMES: [&str; 6] = ["px", "nx", "py", "ny", "pz", "nz"];

pub struct TexCube {
    gfx: Graphics,
    image: vk::Image,
    view: vk::ImageView,
    sampler: vk::Sampler,
    allocation: Option<Allocation>,
    size: u32,
    mip_levels: u32,
    /// For a cube the GPU writes ([`dynamic`](Self::dynamic)): a view of each mip level's six faces, for storage writes.
    storage_views: Vec<vk::ImageView>,
}

impl TexCube {
    /// Loads an environment folder. If it holds `mip0`, `mip1`, ... subfolders (the prefiltered
    /// layout), each level is loaded as stored. Otherwise the folder's six faces are the only
    /// level and the rest of the chain is built by averaging.
    pub fn load(gfx: &Graphics, folder: impl AsRef<Path>) -> Result<Self> {
        let folder = folder.as_ref();
        let mut levels: Vec<(u32, Vec<Vec<f32>>)> = Vec::new();
        let mut level = 0;
        while folder.join(format!("mip{level}")).is_dir() {
            levels.push(load_faces(&folder.join(format!("mip{level}")))?);
            level += 1;
        }
        let cube = if levels.is_empty() {
            let (size, faces) = load_faces(folder)?;
            let faces: [Vec<f32>; 6] = faces.try_into().map_err(|_| "expected six faces")?;
            Self::from_faces(gfx, size, &faces)?
        } else {
            Self::from_levels(gfx, levels)?
        };
        println!("[engine] cube map loaded '{}' ({}x{} x6, {} levels)", folder.display(), cube.size, cube.size, cube.mip_levels);
        Ok(cube)
    }

    /// Creates a cube map from six RGBA32F faces of `size` x `size` texels, in layer order.
    pub fn from_faces(gfx: &Graphics, size: u32, faces: &[Vec<f32>; 6]) -> Result<Self> {
        if size == 0 {
            return Err("cube size must be non-zero".into());
        }
        for (i, face) in faces.iter().enumerate() {
            let expected = (size as usize) * (size as usize) * 4;
            if face.len() != expected {
                return Err(format!("cube face {i} has {} floats, expected {expected}", face.len()).into());
            }
        }

        // Mip chain per face, each level a 2x2 average of the level above.
        let mut levels: Vec<(u32, Vec<Vec<f32>>)> = Vec::new();
        let mut current: Vec<Vec<f32>> = faces.to_vec();
        let mut level_size = size;
        loop {
            levels.push((level_size, current.clone()));
            if level_size == 1 {
                break;
            }
            current = current.iter().map(|f| halve(f, level_size)).collect();
            level_size /= 2;
        }
        Self::from_levels(gfx, levels)
    }

    /// Creates a cube map from prefiltered levels: `(size, six faces)` for each mip, largest first.
    pub fn from_levels(gfx: &Graphics, levels: Vec<(u32, Vec<Vec<f32>>)>) -> Result<Self> {
        if levels.is_empty() {
            return Err("a cube map needs at least one level".into());
        }
        let size = levels[0].0;
        let mip_levels = levels.len() as u32;

        let device = gfx.device();
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE)
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(CUBE_FORMAT)
                    .extent(vk::Extent3D { width: size, height: size, depth: 1 })
                    .mip_levels(mip_levels)
                    .array_layers(6)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let allocation = gfx.allocate("cube map", reqs, MemoryLocation::GpuOnly, false)?;
        unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset())? };

        // All texels go through one staging buffer, one copy region per (mip, face).
        let mut staging_floats: Vec<f32> = Vec::new();
        let mut regions = Vec::new();
        for (mip, (level_size, level_faces)) in levels.iter().enumerate() {
            for (face, data) in level_faces.iter().enumerate() {
                let offset_bytes = (staging_floats.len() * 4) as u64;
                staging_floats.extend_from_slice(data);
                regions.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset_bytes)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: mip as u32,
                            base_array_layer: face as u32,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D { width: *level_size, height: *level_size, depth: 1 }),
                );
            }
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(staging_floats.as_ptr() as *const u8, staging_floats.len() * 4)
        };
        let staging = create_staging(gfx, bytes)?;

        let upload = gfx.immediate_submit(|device, cmd| unsafe {
            cube_barrier(device, cmd, image, mip_levels, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE));
            device.cmd_copy_buffer_to_image(cmd, staging.0, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions);
            cube_barrier(device, cmd, image, mip_levels, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE),
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
        });
        unsafe { device.destroy_buffer(staging.0, None) };
        gfx.free(staging.1);
        upload?;

        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::CUBE)
                    .format(CUBE_FORMAT)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: mip_levels,
                        base_array_layer: 0,
                        layer_count: 6,
                    }),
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
                    .min_lod(0.0)
                    .max_lod(mip_levels as f32),
                None,
            )?
        };

        Ok(Self {
            gfx: gfx.clone(),
            image,
            view,
            sampler,
            allocation: Some(allocation),
            size,
            mip_levels,
            storage_views: Vec::new(),
        })
    }

    /// A cube map the GPU writes (for example the sky's environment): `size` texels square, with a full mip chain, and
    /// no contents until a pass has written it (it is then in the layout the shaders read it in).
    pub(crate) fn dynamic(gfx: &Graphics, size: u32) -> Result<Self> {
        if size == 0 || !size.is_power_of_two() {
            return Err("a dynamic cube's size must be a power of two".into());
        }
        let mip_levels = size.ilog2() + 1;
        let device = gfx.device();
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE)
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(CUBE_FORMAT)
                    .extent(vk::Extent3D { width: size, height: size, depth: 1 })
                    .mip_levels(mip_levels)
                    .array_layers(6)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let allocation = gfx.allocate("dynamic cube map", reqs, MemoryLocation::GpuOnly, false)?;
        unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset())? };
        let range = |base_mip: u32, level_count: u32| vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: base_mip,
            level_count,
            base_array_layer: 0,
            layer_count: 6,
        };
        let view = unsafe {
            device.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::CUBE).format(CUBE_FORMAT).subresource_range(range(0, mip_levels)), None)?
        };
        let storage_views = (0..mip_levels)
            .map(|level| unsafe {
                device.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D_ARRAY).format(CUBE_FORMAT).subresource_range(range(level, 1)), None)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .min_lod(0.0)
                    .max_lod(mip_levels as f32),
                None,
            )?
        };
        Ok(Self { gfx: gfx.clone(), image, view, sampler, allocation: Some(allocation), size, mip_levels, storage_views })
    }

    pub(crate) fn image(&self) -> vk::Image {
        self.image
    }

    /// The storage view of one mip level's six faces (a dynamic cube only).
    pub(crate) fn storage_view(&self, level: u32) -> vk::ImageView {
        self.storage_views[level as usize]
    }

    pub fn size(&self) -> u32 {
        self.size
    }

    /// Number of mip levels, including the full-size level 0.
    pub fn mip_levels(&self) -> u32 {
        self.mip_levels
    }

    pub fn view(&self) -> vk::ImageView {
        self.view
    }

    pub fn sampler(&self) -> vk::Sampler {
        self.sampler
    }
}

impl Drop for TexCube {
    fn drop(&mut self) {
        let device = self.gfx.device();
        unsafe {
            for &view in &self.storage_views {
                device.destroy_image_view(view, None);
            }
            device.destroy_sampler(self.sampler, None);
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
        }
        if let Some(allocation) = self.allocation.take() {
            self.gfx.free(allocation);
        }
    }
}

/// Loads the six faces of one level from `folder`: `px`, `nx`, `py`, `ny`, `pz`, `nz`.
fn load_faces(folder: &Path) -> Result<(u32, Vec<Vec<f32>>)> {
    let mut faces = Vec::with_capacity(6);
    let mut size = 0;
    for name in FACE_NAMES {
        let path = folder.join(format!("{name}.hdr"));
        let img = image::open(&path)
            .map_err(|e| format!("failed to load cube face '{}': {e}", path.display()))?
            .into_rgba32f();
        let (w, h) = img.dimensions();
        if w != h {
            return Err(format!("cube face '{}' is {w}x{h}, faces must be square", path.display()).into());
        }
        if size == 0 {
            size = w;
        } else if w != size {
            return Err(format!("cube face '{}' is {w} wide, the other faces are {size}", path.display()).into());
        }
        faces.push(img.into_raw());
    }
    Ok((size, faces))
}

/// Averages each 2x2 block of an RGBA face into one texel of the next (half-size) level.
fn halve(face: &[f32], size: u32) -> Vec<f32> {
    let n = size as usize;
    let half = n / 2;
    let mut out = vec![0.0f32; half * half * 4];
    for y in 0..half {
        for x in 0..half {
            for c in 0..4 {
                let at = |sx: usize, sy: usize| face[(sy * n + sx) * 4 + c];
                let sum = at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) + at(2 * x, 2 * y + 1) + at(2 * x + 1, 2 * y + 1);
                out[(y * half + x) * 4 + c] = sum * 0.25;
            }
        }
    }
    out
}

/// A host-visible buffer holding `bytes`, returned with its allocation.
fn create_staging(gfx: &Graphics, bytes: &[u8]) -> Result<(vk::Buffer, Allocation)> {
    let device = gfx.device();
    let buffer = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(bytes.len() as u64)
                .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?
    };
    let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mut allocation = gfx.allocate("cube staging", reqs, MemoryLocation::CpuToGpu, true)?;
    unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())? };
    allocation.mapped_slice_mut().ok_or("staging memory is not host-visible")?[..bytes.len()].copy_from_slice(bytes);
    Ok((buffer, allocation))
}

/// A layout transition for every mip and face of a cube map.
#[allow(clippy::too_many_arguments)]
unsafe fn cube_barrier(
    device: &Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    mip_levels: u32,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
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
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: mip_levels,
            base_array_layer: 0,
            layer_count: 6,
        })];
    let dependency = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
}
