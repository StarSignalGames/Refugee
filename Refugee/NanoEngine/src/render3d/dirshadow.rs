//! Directional-light shadows: scrolling cascades of raw light-space depth.
//!
//! Each shadow-casting directional light keeps three cascades, near to far. A cascade is a square
//! window of the light's view, centred near a focus point (usually the camera), with its origin
//! snapped to whole texels so shadows do not shimmer as the camera moves.
//!
//! The window is addressed toroidally: a position's texel is its light-space position divided by
//! the texel size, wrapped around the map. When the window scrolls, the texels still inside it keep
//! their depth, so only the newly exposed strips are rendered. Nothing else depends on them: the
//! map holds plain depth (no blur, no moments), so a texel is valid exactly when it was drawn.
//! Everything is redrawn when the light turns or the quality changes, or when the caller says the
//! scene moved.
//!
//! Each cascade keeps two maps. The static map holds only the casters that do not move (the scene's
//! static layer, see `Movement`), scrolled as above and redrawn whole only when that layer changes.
//! The map the lit pass reads is the static map with the moving casters drawn over it: each frame
//! the tiles (see [`SHADOW_TILE`]) where they were drawn last frame or are drawn now are copied back
//! from the static map, and the moving casters drawn again. So a moving character costs a few tiles
//! a frame, not the whole map.
//!
//! The lit pass filters at lookup instead: it takes a small disk of taps around the shaded point,
//! each compared with the depth stored at its own texel (percentage-closer filtering, as the point
//! lights do). A margin is kept clear of the window's edges, so every tap reads a texel this window
//! holds. Near the edge of a cascade the lookup fades into the next one out.

use ash::vk;
use glam::{Mat4, Vec3, Vec4};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;

use crate::Graphics;
use crate::renderer::DEPTH_FORMAT;

use super::Result;

/// Cascades per directional light, near to far. Each reaches its share of the shadow distance
/// (see [`CASCADE_SPLITS`]) with the same number of texels, so the near ones are much sharper. The
/// lit pass uses the nearest cascade that holds a point, blending into the next across a band at
/// each cascade's edge.
pub(crate) const CASCADES: usize = 3;
/// How far each cascade reaches, as a fraction of the shadow distance. Its window grows with its
/// reach, so its texels do too: about 2.5 times larger from one cascade to the next.
pub(crate) const CASCADE_SPLITS: [f32; CASCADES] = [0.15, 0.4, 1.0];

/// The sun's direction is snapped to this many degrees (in elevation and azimuth), so a slowly
/// turning sun rebuilds its maps in steps rather than every frame. The lit pass uses the snapped
/// direction too, so shadows and shading agree.
pub(crate) const SUN_STEP_DEGREES: f32 = 0.25;

/// The unit direction, snapped to the sun's step (see [`SUN_STEP_DEGREES`]).
pub(crate) fn quantize_direction(d: Vec3) -> Vec3 {
    let step = SUN_STEP_DEGREES.to_radians();
    let elevation = (d.y.clamp(-1.0, 1.0)).asin();
    let azimuth = d.z.atan2(d.x);
    let e = (elevation / step).round() * step;
    let a = (azimuth / step).round() * step;
    Vec3::new(a.cos() * e.cos(), e.sin(), a.sin() * e.cos())
}

/// Whether a world-space bounding sphere reaches the light-space rectangle of `piece`, the texels a
/// depth draw covers. Depth is not tested: the depth range covers the whole scene.
pub(crate) fn sphere_reaches_piece(sphere: [f32; 4], piece: TexelRect, texel: f32, basis: (Vec3, Vec3, Vec3)) -> bool {
    let (right, up, _) = basis;
    let center = Vec3::new(sphere[0], sphere[1], sphere[2]);
    let (cx, cy, r) = (center.dot(right), center.dot(up), sphere[3]);
    let (x0, x1) = (piece.x0 as f32 * texel, piece.x1 as f32 * texel);
    let (y0, y1) = (piece.y0 as f32 * texel, piece.y1 as f32 * texel);
    cx + r >= x0 && cx - r <= x1 && cy + r >= y0 && cy - r <= y1
}

/// The texels (absolute: see [`TexelRect`]) a world-space bounding sphere covers in the light's view, within `window`; `None`
/// when it misses the window.
pub(crate) fn sphere_rect(sphere: [f32; 4], texel: f32, basis: (Vec3, Vec3, Vec3), window: TexelRect) -> Option<TexelRect> {
    if sphere[3] >= f32::MAX {
        return Some(window);
    }
    let (right, up, _) = basis;
    let center = Vec3::new(sphere[0], sphere[1], sphere[2]);
    let (cx, cy, r) = (center.dot(right), center.dot(up), sphere[3]);
    let rect = TexelRect {
        x0: (((cx - r) / texel).floor() as i64 - 1).max(window.x0),
        y0: (((cy - r) / texel).floor() as i64 - 1).max(window.y0),
        x1: (((cx + r) / texel).ceil() as i64 + 1).min(window.x1),
        y1: (((cy + r) / texel).ceil() as i64 + 1).min(window.y1),
    };
    (!rect.is_empty()).then_some(rect)
}

/// How much wider than needed a cascade's window is drawn, and how far the need may shrink below it before it is redrawn.
const EXTENT_MARGIN: f32 = 1.03;
const EXTENT_SLACK: f32 = 0.92;

/// The width of a cascade's window: the `drawn` one while it still covers the `wanted` width without being much wider, else
/// a new one a little wider than wanted. The wanted width follows the camera's field of view, so a slowly zooming lens would
/// otherwise redraw the whole map every frame.
pub(crate) fn kept_extent(drawn: Option<f32>, wanted: f32) -> f32 {
    match drawn {
        Some(drawn) if wanted <= drawn && wanted >= drawn * EXTENT_SLACK => drawn,
        _ => wanted * EXTENT_MARGIN,
    }
}

/// The side of the tiles (texels) the moving casters' area is tracked in (see the module's notes).
pub(crate) const SHADOW_TILE: u32 = 64;

/// The resolution of cascade `cascade` (0 near, the last far) for a base resolution. The far
/// cascade covers the whole shadow distance, so its texels are larger already: half the resolution.
pub(crate) fn cascade_resolution(cascade: usize, base: u32) -> u32 {
    if cascade + 1 == CASCADES { (base / 2).max(512) } else { base }
}

/// What the camera sees, for fitting the directional shadow cascades to it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowView {
    pub position: Vec3,
    /// Unit view direction.
    pub forward: Vec3,
    /// Vertical field of view, in radians.
    pub fov_y: f32,
    /// Width / height.
    pub aspect: f32,
    /// How far from the camera shadows reach.
    pub distance: f32,
}

impl ShadowView {
    /// Each cascade's window (focus, extent): near first.
    pub(crate) fn cascade_windows(&self) -> [(Vec3, f32); CASCADES] {
        CASCADE_SPLITS.map(|split| shadow_window_for_view(self.position, self.forward, self.fov_y, self.aspect, self.distance * split))
    }
}

/// The light's basis (right, up, forward) for a unit direction towards the light. The shader
/// builds the same one.
pub(crate) fn light_basis(to_light: Vec3) -> (Vec3, Vec3, Vec3) {
    let forward = -to_light.normalize();
    let hint = if forward.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
    let right = forward.cross(hint).normalize();
    let up = right.cross(forward);
    (right, up, forward)
}

/// The shadow window (focus, extent) that covers everything a camera sees up to `distance`, for
/// any light direction: the smallest sphere around that part of its view, and a square window as
/// wide as the sphere. Pass the result to `Renderer3d::update_directional_shadows`.
///
/// `position`, `forward`: the camera's position and unit view direction; `fov_y`: its vertical
/// field of view (radians); `aspect`: width / height. The extent depends only on `fov_y`,
/// `aspect` and `distance`, so moving or turning the camera only scrolls the window, which keeps
/// updates cheap.
pub fn shadow_window_for_view(position: Vec3, forward: Vec3, fov_y: f32, aspect: f32, distance: f32) -> (Vec3, f32) {
    // How far the corners of the view at `distance` lie off its axis, per unit of distance.
    let k = (fov_y * 0.5).tan() * (1.0 + aspect * aspect).sqrt();
    // The sphere's centre on the axis is as far from the camera as from those corners; past
    // k = 1 it would lie beyond `distance`, so it stops there and the corners set the radius.
    let (center, radius) = if k <= 1.0 {
        let m = distance * (1.0 + k * k) * 0.5;
        (m, m)
    } else {
        (distance, distance * k)
    };
    (position + forward.normalize() * center, 2.0 * radius)
}

/// A rectangle of texels in the light's absolute texel grid (texel `i` covers light-space
/// `[i * texel, (i + 1) * texel)`). `x1` and `y1` are exclusive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TexelRect {
    pub x0: i64,
    pub y0: i64,
    pub x1: i64,
    pub y1: i64,
}

impl TexelRect {
    /// The whole map's window, from its origin texel.
    pub fn window(origin: (i64, i64), res: i64) -> Self {
        Self { x0: origin.0, y0: origin.1, x1: origin.0 + res, y1: origin.1 + res }
    }

    pub fn is_empty(&self) -> bool {
        self.x0 >= self.x1 || self.y0 >= self.y1
    }

    pub fn area(&self) -> u64 {
        if self.is_empty() { 0 } else { ((self.x1 - self.x0) * (self.y1 - self.y0)) as u64 }
    }
}

/// Splits a rectangle at the map's wrap lines, so each piece is one contiguous block of texels in
/// the map. At most four pieces for a rectangle no larger than the map.
pub(crate) fn split_wrapped(rect: TexelRect, res: i64) -> Vec<TexelRect> {
    let spans = |a: i64, b: i64| {
        let mut out = Vec::new();
        let mut start = a;
        while start < b {
            let end = b.min((start.div_euclid(res) + 1) * res);
            out.push((start, end));
            start = end;
        }
        out
    };
    let mut pieces = Vec::new();
    if rect.is_empty() {
        return pieces;
    }
    for (y0, y1) in spans(rect.y0, rect.y1) {
        for (x0, x1) in spans(rect.x0, rect.x1) {
            pieces.push(TexelRect { x0, y0, x1, y1 });
        }
    }
    pieces
}

/// The texels to redraw when the window moves from `old` to `new` (origins): the strips of the
/// new window that the old one did not cover. Everything when there was no old window or the
/// move is a whole map or more.
pub(crate) fn dirty_rects(old: Option<(i64, i64)>, new: (i64, i64), res: i64) -> Vec<TexelRect> {
    let window = TexelRect::window(new, res);
    let Some(old) = old else { return vec![window] };
    let (dx, dy) = (new.0 - old.0, new.1 - old.1);
    if dx.abs() >= res || dy.abs() >= res {
        return vec![window];
    }
    let mut out = Vec::new();
    // Columns that came into view, over the whole new window's height.
    if dx > 0 {
        out.push(TexelRect { x0: old.0 + res, x1: new.0 + res, ..window });
    } else if dx < 0 {
        out.push(TexelRect { x0: new.0, x1: old.0, ..window });
    }
    // Rows that came into view, over the columns not already covered above.
    let (cx0, cx1) = match dx {
        d if d > 0 => (new.0, old.0 + res),
        d if d < 0 => (old.0, new.0 + res),
        _ => (new.0, new.0 + res),
    };
    if dy > 0 {
        out.push(TexelRect { x0: cx0, x1: cx1, y0: old.1 + res, y1: new.1 + res });
    } else if dy < 0 {
        out.push(TexelRect { x0: cx0, x1: cx1, y0: new.1, y1: old.1 });
    }
    out.retain(|r| !r.is_empty());
    out
}

/// Projection for drawing one piece (a rectangle within one wrap of the map) with the viewport
/// set to that piece: light-space x and y across the piece to clip -1..1 (x0 at the left column,
/// y0 at the top row, as Vulkan draws), depth along the light to 0..1.
pub(crate) fn piece_view_proj(piece: TexelRect, texel: f32, basis: (Vec3, Vec3, Vec3), z0: f32, inv_range: f32) -> Mat4 {
    let (right, up, forward) = basis;
    let (wx, wy) = ((piece.x1 - piece.x0) as f32 * texel, (piece.y1 - piece.y0) as f32 * texel);
    let (sx, sy) = (2.0 / wx, 2.0 / wy);
    let (ox, oy) = (piece.x0 as f32 * texel, piece.y0 as f32 * texel);
    let rows = [
        (right * sx).extend(-ox * sx - 1.0),
        (up * sy).extend(-oy * sy - 1.0),
        (forward * inv_range).extend(-z0 * inv_range),
        Vec4::W,
    ];
    Mat4::from_cols(rows[0], rows[1], rows[2], rows[3]).transpose()
}

/// Where a piece lies in the map: its rectangle in texels (the wrapped position).
pub(crate) fn piece_rect(piece: TexelRect, res: i64) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D { x: piece.x0.rem_euclid(res) as i32, y: piece.y0.rem_euclid(res) as i32 },
        extent: vk::Extent2D { width: (piece.x1 - piece.x0) as u32, height: (piece.y1 - piece.y0) as u32 },
    }
}

/// How the last update of a directional shadow map went, for display.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirShadowUpdate {
    /// The whole map was redrawn (first frame, light moved, settings or scene changed).
    Full,
    /// The window scrolled: only the newly exposed strips were redrawn.
    Scrolled,
    /// Nothing changed: the map was reused as it was.
    Cached,
}

/// What the renderer did with the directional shadow map this frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirShadowStatus {
    pub update: DirShadowUpdate,
    /// Texels whose depth was rendered this frame.
    pub texels_rendered: u64,
    /// Map edge length, in texels.
    pub resolution: u32,
    /// Filter taps the lit pass takes per pixel.
    pub filter_taps: u32,
    /// Window size, in world units.
    pub extent: f32,
    /// Mesh draw calls issued for this cascade this frame.
    pub draws: u32,
}

struct GpuImage {
    image: vk::Image,
    view: vk::ImageView,
    allocation: Option<Allocation>,
}

impl GpuImage {
    fn new(gfx: &Graphics, name: &str, format: vk::Format, usage: vk::ImageUsageFlags, aspect: vk::ImageAspectFlags, res: u32) -> Result<Self> {
        let device = gfx.device();
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width: res, height: res, depth: 1 })
                    .mip_levels(1)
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
        let allocation = gfx.allocate(name, reqs, MemoryLocation::GpuOnly, false)?;
        unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset())? };
        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )?
        };
        Ok(Self { image, view, allocation: Some(allocation) })
    }

    fn destroy(&mut self, gfx: &Graphics) {
        let device = gfx.device();
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
        }
        if let Some(allocation) = self.allocation.take() {
            gfx.free(allocation);
        }
    }
}

/// One cascade of a directional light's shadow: the persistent depth map and what it holds.
pub(crate) struct DirShadowMap {
    gfx: Graphics,
    pub(crate) resolution: u32,
    /// Light-space depth, `DEPTH_FORMAT`. Kept between frames: scrolling redraws only the newly
    /// exposed strips. The lit pass reads it with `texelFetch`, so the sampler is only a placeholder.
    depth: GpuImage,
    /// The static casters only (see the module's notes), kept in `TRANSFER_SRC_OPTIMAL` between updates.
    static_depth: GpuImage,
    sampler: vk::Sampler,
    /// The static layer's version the static map was drawn from.
    pub(crate) static_version: u64,
    /// The tiles (row-major, `tiles() x tiles()`, in the map's own wrapped texels) the moving casters were drawn into last.
    pub(crate) moving_tiles: Vec<bool>,
    /// The window origin (texels) of what the map holds; `None` before the first update.
    pub(crate) origin: Option<(i64, i64)>,
    pub(crate) to_light: Vec3,
    pub(crate) extent: f32,
    pub(crate) z0: f32,
    pub(crate) z1: f32,
}

impl DirShadowMap {
    pub(crate) fn new(gfx: &Graphics, resolution: u32) -> Result<Self> {
        let device = gfx.device();
        let depth = GpuImage::new(
            gfx,
            "dir shadow depth",
            DEPTH_FORMAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::DEPTH,
            resolution,
        )?;
        let static_depth = GpuImage::new(
            gfx,
            "dir shadow static depth",
            DEPTH_FORMAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::ImageAspectFlags::DEPTH,
            resolution,
        )?;
        let tiles = resolution.div_ceil(SHADOW_TILE) as usize;
        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::REPEAT)
                    .max_lod(0.0),
                None,
            )?
        };
        Ok(Self {
            gfx: gfx.clone(),
            resolution,
            depth,
            static_depth,
            sampler,
            static_version: 0,
            moving_tiles: vec![false; tiles * tiles],
            origin: None,
            to_light: Vec3::ZERO,
            extent: 0.0,
            z0: 0.0,
            z1: 0.0,
        })
    }

    pub(crate) fn depth_image(&self) -> (vk::Image, vk::ImageView) {
        (self.depth.image, self.depth.view)
    }

    pub(crate) fn static_image(&self) -> (vk::Image, vk::ImageView) {
        (self.static_depth.image, self.static_depth.view)
    }

    /// The tiles across (and down) the map.
    pub(crate) fn tiles(&self) -> usize {
        self.resolution.div_ceil(SHADOW_TILE) as usize
    }

    /// Marks in `mask` the tiles a rectangle (in absolute texels: wrapped onto the map) touches.
    pub(crate) fn mark_tiles(&self, mask: &mut [bool], rect: TexelRect) {
        let res = self.resolution as i64;
        let tiles = self.tiles();
        for piece in split_wrapped(rect, res) {
            let r = piece_rect(piece, res);
            let (x0, y0) = (r.offset.x as u32 / SHADOW_TILE, r.offset.y as u32 / SHADOW_TILE);
            let x1 = (r.offset.x as u32 + r.extent.width).div_ceil(SHADOW_TILE).min(tiles as u32);
            let y1 = (r.offset.y as u32 + r.extent.height).div_ceil(SHADOW_TILE).min(tiles as u32);
            for ty in y0..y1 {
                for tx in x0..x1 {
                    mask[ty as usize * tiles + tx as usize] = true;
                }
            }
        }
    }

    /// The copy regions for the tiles of `mask`: each row's runs of marked tiles as one region.
    pub(crate) fn tile_regions(&self, mask: &[bool]) -> Vec<vk::ImageCopy> {
        let tiles = self.tiles();
        let layer = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::DEPTH, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let mut regions = Vec::new();
        for ty in 0..tiles {
            let mut tx = 0;
            while tx < tiles {
                if !mask[ty * tiles + tx] {
                    tx += 1;
                    continue;
                }
                let start = tx;
                while tx < tiles && mask[ty * tiles + tx] {
                    tx += 1;
                }
                let x = start as u32 * SHADOW_TILE;
                let y = ty as u32 * SHADOW_TILE;
                let w = (tx as u32 * SHADOW_TILE).min(self.resolution) - x;
                let h = (y + SHADOW_TILE).min(self.resolution) - y;
                let offset = vk::Offset3D { x: x as i32, y: y as i32, z: 0 };
                regions.push(vk::ImageCopy {
                    src_subresource: layer,
                    src_offset: offset,
                    dst_subresource: layer,
                    dst_offset: offset,
                    extent: vk::Extent3D { width: w, height: h, depth: 1 },
                });
            }
        }
        regions
    }

    /// One texel's size in world units.
    pub(crate) fn texel(&self) -> f32 {
        self.extent / self.resolution as f32
    }

    /// The lit pass's view of this cascade: window origin x and y, window size, and the texel size
    /// in world units. Only meaningful after an update.
    pub(crate) fn window_params(&self) -> [f32; 4] {
        let texel = self.texel();
        let (ox, oy) = self.origin.unwrap_or((0, 0));
        [ox as f32 * texel, oy as f32 * texel, self.extent, texel]
    }

    /// The depth map and its sampler, for the lit pass.
    pub(crate) fn depth_for_lighting(&self) -> (vk::ImageView, vk::Sampler) {
        (self.depth.view, self.sampler)
    }
}

impl Drop for DirShadowMap {
    fn drop(&mut self) {
        let gfx = self.gfx.clone();
        unsafe { gfx.device().destroy_sampler(self.sampler, None) };
        self.depth.destroy(&gfx);
        self.static_depth.destroy(&gfx);
    }
}

/// One directional light's shadow: its cascades (near first) and the lit pass's set 2, which holds
/// every cascade's depth.
pub(crate) struct DirLight {
    gfx: Graphics,
    pool: vk::DescriptorPool,
    pub(crate) cascades: Vec<DirShadowMap>,
    pub(crate) lit_set: vk::DescriptorSet,
    /// The clouds' shadows in this light's plane (white until the sky's clouds fill it in; see `CloudShadowMap`).
    pub(crate) clouds: super::sky_clouds::CloudShadowMap,
}

impl DirLight {
    pub(crate) fn new(
        gfx: &Graphics,
        resolution: u32,
        pool: vk::DescriptorPool,
        shadow_layout: vk::DescriptorSetLayout,
        default_cube: (vk::ImageView, vk::Sampler),
    ) -> Result<Self> {
        let cascades = (0..CASCADES).map(|i| DirShadowMap::new(gfx, cascade_resolution(i, resolution))).collect::<Result<Vec<_>>>()?;
        let flats = [cascades[0].depth_for_lighting(), cascades[1].depth_for_lighting(), cascades[2].depth_for_lighting()];
        let clouds = super::sky_clouds::CloudShadowMap::new(gfx)?;
        let lit_set = super::write_shadow_set(&gfx.device(), pool, shadow_layout, default_cube, flats, default_cube, clouds.view_and_sampler())?;
        Ok(Self { gfx: gfx.clone(), pool, cascades, lit_set, clouds })
    }

    pub(crate) fn resolution(&self) -> u32 {
        self.cascades[0].resolution
    }

    /// Whether every cascade holds a map (so the lit pass can use them).
    pub(crate) fn ready(&self) -> bool {
        self.cascades.iter().all(|c| c.origin.is_some())
    }

    /// The lit pass's parameters: each cascade's window (origin x, y, size, texel size), near
    /// first, then the depth at 0 and 1 / depth range (shared: every cascade covers the scene's
    /// whole depth along the light).
    pub(crate) fn lit_params(&self) -> [f32; 4 * CASCADES + 5] {
        let mut out = [0.0; 4 * CASCADES + 5];
        for (i, cascade) in self.cascades.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&cascade.window_params());
        }
        let depth = &self.cascades[0];
        out[4 * CASCADES] = depth.z0;
        out[4 * CASCADES + 1] = 1.0 / (depth.z1 - depth.z0).max(1e-6);
        // The direction the maps were drawn for (towards the light), after the sun's step.
        let to_light = depth.to_light.to_array();
        out[4 * CASCADES + 2..4 * CASCADES + 5].copy_from_slice(&to_light);
        out
    }
}

impl Drop for DirLight {
    fn drop(&mut self) {
        // The cascades are dropped after this, with the images the lit set refers to.
        let gfx = self.gfx.clone();
        unsafe {
            let _ = gfx.device().free_descriptor_sets(self.pool, &[self.lit_set]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn a_slow_zoom_keeps_the_window_and_a_big_one_replaces_it() {
        let first = kept_extent(None, 100.0);
        assert!(first >= 100.0);
        // Zooming in and out a little each frame: the same window, which always covers what is wanted.
        for step in 0..200 {
            let wanted = 100.0 - 0.02 * step as f32;
            assert_eq!(kept_extent(Some(first), wanted), first);
        }
        assert_eq!(kept_extent(Some(first), first), first);
        // Wider than the window, or far narrower: a new one that covers it.
        for wanted in [first * 1.001, 200.0, first * 0.9, 20.0] {
            let next = kept_extent(Some(first), wanted);
            assert!(next != first && next >= wanted && next <= wanted * 1.05);
        }
    }

    fn texels(rects: &[TexelRect]) -> HashSet<(i64, i64)> {
        let mut out = HashSet::new();
        for r in rects {
            for y in r.y0..r.y1 {
                for x in r.x0..r.x1 {
                    out.insert((x, y));
                }
            }
        }
        out
    }

    #[test]
    fn scrolling_redraws_exactly_the_newly_exposed_texels() {
        let res = 8;
        let old = (5, -3);
        for (dx, dy) in [(0, 0), (3, 0), (-2, 0), (0, 4), (0, -1), (2, 3), (-3, 2), (1, -5), (-4, -4)] {
            let new = (old.0 + dx, old.1 + dy);
            let dirty = dirty_rects(Some(old), new, res);
            let expected: HashSet<_> = texels(&[TexelRect::window(new, res)]).difference(&texels(&[TexelRect::window(old, res)])).copied().collect();
            assert_eq!(texels(&dirty), expected, "move ({dx}, {dy})");
            // No texel is drawn twice.
            assert_eq!(dirty.iter().map(|r| r.area()).sum::<u64>(), expected.len() as u64, "move ({dx}, {dy})");
        }
        assert_eq!(dirty_rects(Some(old), (old.0 + 9, old.1), res), vec![TexelRect::window((old.0 + 9, old.1), res)]);
        assert_eq!(dirty_rects(None, old, res), vec![TexelRect::window(old, res)]);
    }

    #[test]
    fn wrapped_pieces_cover_the_rectangle_once_and_stay_inside_the_map() {
        let res = 8;
        for rect in [TexelRect::window((5, -3), res), TexelRect { x0: -2, y0: 6, x1: 3, y1: 13 }, TexelRect { x0: 8, y0: 0, x1: 16, y1: 8 }] {
            let pieces = split_wrapped(rect, res);
            assert_eq!(texels(&pieces), texels(&[rect]));
            assert_eq!(pieces.iter().map(|p| p.area()).sum::<u64>(), rect.area());
            for p in &pieces {
                let r = piece_rect(*p, res);
                assert!(r.offset.x >= 0 && r.offset.y >= 0);
                assert!(r.offset.x as i64 + r.extent.width as i64 <= res && r.offset.y as i64 + r.extent.height as i64 <= res, "{p:?}");
            }
        }
    }

    #[test]
    fn pieces_render_where_the_lit_pass_samples() {
        // A world point must be drawn, by whichever piece holds it, at the map texel the lit pass
        // reads for it: (light-space position / texel) wrapped around the map.
        let res = 16i64;
        let texel = 0.25;
        let to_light = Vec3::new(0.3, 0.8, -0.5).normalize();
        let basis = light_basis(to_light);
        let (right, up, forward) = basis;
        let (z0, inv_range) = (-20.0, 1.0 / 40.0);
        let origin = (-7, 3);
        let pieces = split_wrapped(TexelRect::window(origin, res), res);
        for i in 0..40 {
            let f = i as f32;
            let p = Vec3::new((f * 0.37).sin() * 3.0, (f * 0.11).cos() * 4.0, (f * 0.23).sin() * 2.0);
            let (lx, ly) = (p.dot(right), p.dot(up));
            let (gx, gy) = ((lx / texel).floor() as i64, (ly / texel).floor() as i64);
            let Some(piece) = pieces.iter().find(|q| gx >= q.x0 && gx < q.x1 && gy >= q.y0 && gy < q.y1) else { continue };
            let sample = ((lx / texel).rem_euclid(res as f32), (ly / texel).rem_euclid(res as f32));
            let clip = piece_view_proj(*piece, texel, basis, z0, inv_range) * p.extend(1.0);
            let r = piece_rect(*piece, res);
            let drawn = (
                r.offset.x as f32 + (clip.x / clip.w + 1.0) * 0.5 * r.extent.width as f32,
                r.offset.y as f32 + (clip.y / clip.w + 1.0) * 0.5 * r.extent.height as f32,
            );
            assert!((drawn.0 - sample.0).abs() < 1e-3 && (drawn.1 - sample.1).abs() < 1e-3, "{p:?}: drawn {drawn:?}, sampled {sample:?}");
            let depth = clip.z / clip.w;
            assert!((depth - (p.dot(forward) - z0) * inv_range).abs() < 1e-5);
        }
    }

    #[test]
    fn view_window_holds_everything_the_camera_sees_up_to_the_distance() {
        // Every point of the view between the camera and `distance` must be inside the window,
        // whichever way the light shines: within the sphere of radius extent / 2.
        for (fov_deg, aspect) in [(45.0f32, 16.0 / 9.0), (90.0, 1.0), (70.0, 21.0 / 9.0), (30.0, 1.0)] {
            let fov = fov_deg.to_radians();
            let position = Vec3::new(3.0, 2.0, -1.0);
            let forward = Vec3::new(0.2, -0.4, -1.0).normalize();
            let distance = 25.0;
            let (focus, extent) = shadow_window_for_view(position, forward, fov, aspect, distance);
            let right = forward.cross(Vec3::Y).normalize();
            let up = right.cross(forward);
            let (th, tv) = ((fov * 0.5).tan() * aspect, (fov * 0.5).tan());
            for step in 0..=10 {
                let d = distance * step as f32 / 10.0;
                for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (0.0, 0.0)] {
                    let p = position + forward * d + right * (sx * th * d) + up * (sy * tv * d);
                    assert!((p - focus).length() <= extent * 0.5 + 1e-3, "fov {fov_deg}: {p:?} outside the window");
                }
            }
        }
    }

    #[test]
    fn light_basis_is_orthonormal_and_faces_along_the_light() {
        for d in [Vec3::new(0.3, 0.8, -0.5), Vec3::Y, Vec3::NEG_Y, Vec3::X, Vec3::new(0.0, 0.995, 0.1)] {
            let (r, u, f) = light_basis(d.normalize());
            assert!((r.length() - 1.0).abs() < 1e-5 && (u.length() - 1.0).abs() < 1e-5);
            assert!(r.dot(u).abs() < 1e-5 && r.dot(f).abs() < 1e-5 && u.dot(f).abs() < 1e-5);
            assert!((f + d.normalize()).length() < 1e-5);
        }
    }
}
