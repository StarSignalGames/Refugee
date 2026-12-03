//! [`SmartDraw`]: batched 2D drawing, with optional 3D transforms and clipping.
//!
//! ```ignore
//! sd.begin();
//! sd.draw_tex(&tex, 10.0, 10.0);
//! sd.draw_rect(Rect::new(0.0, 0.0, 50.0, 50.0), Color::RED);
//! sd.flush();
//! ```
//!
//! # Batching
//! Draws are collected between `begin()` and `flush()` and submitted as few GPU draw calls
//! as possible, one per texture batch. Reordering is only done when it cannot change the
//! picture: a new primitive may jump back into an earlier batch that uses the same texture,
//! but only if its on-screen bounds overlap none of the primitives in the batches it jumps
//! over. Primitives that do overlap keep their draw order, which is what splits a batch.
//!
//! # Transforms, perspective and clipping
//! Coordinates passed to the draw calls are *local*: they go through the current
//! [`set_transform`](SmartDraw::set_transform) matrix (local -> UI space, pixels with the
//! origin top-left, `z` toward the viewer) and then through the [`Camera`] (perspective).
//! With the defaults (identity transform, orthographic camera) local coordinates are screen
//! pixels. Textures are mapped perspective-correctly.
//!
//! [`push_clip`](SmartDraw::push_clip) restricts drawing to a rectangle *as seen on screen*,
//! i.e. after transform and perspective, so a rotated rectangle clips to its projected quad.
//! Clip regions nest by intersection. Clipping is done on the CPU in homogeneous space, so it
//! costs no extra draw calls and does not interrupt batching.
//!
//! Colors are linear RGBA and multiply the texture (use [`Color::WHITE`] for no tint).

use std::ffi::CStr;
use std::io::Cursor;

use ash::{Device, vk};
use glam::{Mat4, Vec3};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;

use crate::font::Font;
use crate::transform::Camera;

use super::geometry::{Aabb, ClipStack, Vertex};
use super::graphics::Graphics;
use super::texture::Tex2D;
use super::{FRAMES_IN_FLIGHT, Result};

const VERT_SPV: &[u8] = include_bytes!("../../shaders/sprite.vert.spv");
const FRAG_SPV: &[u8] = include_bytes!("../../shaders/sprite.frag.spv");
const YUV_FRAG_SPV: &[u8] = include_bytes!("../../shaders/yuv.frag.spv");

/// Capacity of the per-frame vertex buffer, in vertices. Draws beyond this in one frame are
/// dropped.
const MAX_VERTICES: usize = 240_000;

/// Linear RGBA color, components 0.0..=1.0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Color {
    pub const WHITE: Color = Color::new(1.0, 1.0, 1.0, 1.0);
    pub const BLACK: Color = Color::new(0.0, 0.0, 0.0, 1.0);
    pub const RED: Color = Color::new(1.0, 0.0, 0.0, 1.0);
    pub const GREEN: Color = Color::new(0.0, 1.0, 0.0, 1.0);
    pub const BLUE: Color = Color::new(0.0, 0.0, 1.0, 1.0);
    pub const TRANSPARENT: Color = Color::new(0.0, 0.0, 0.0, 0.0);

    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    /// A color given the way you see it in an image editor: sRGB, `0xRRGGBB`. Converted to
    /// the linear values the engine works in, so `from_hex(0x0A1428)` looks like that navy.
    pub fn from_hex(rgb: u32) -> Self {
        let channel = |shift: u32| {
            let c = ((rgb >> shift) & 0xFF) as f32 / 255.0;
            if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
        };
        Self::new(channel(16), channel(8), channel(0), 1.0)
    }

    /// The same color with a different opacity.
    pub const fn with_alpha(self, a: f32) -> Self {
        Self { a, ..self }
    }

    /// Mixes toward `other`: `t = 0` is `self`, `t = 1` is `other` (linear interpolation).
    pub fn lerp(self, other: Color, t: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Self::new(mix(self.r, other.r), mix(self.g, other.g), mix(self.b, other.b), mix(self.a, other.a))
    }

    fn to_array(self) -> [f32; 4] {
        [self.r, self.g, self.b, self.a]
    }
}

/// Axis-aligned rectangle in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    pub fn right(&self) -> f32 {
        self.x + self.w
    }

    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }

    /// Whether the point is inside (left/top edges inclusive, right/bottom exclusive).
    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.x && x < self.x + self.w && y >= self.y && y < self.y + self.h
    }

    /// Shrinks by `d` on every side (grows if `d` is negative).
    pub fn inset(&self, d: f32) -> Rect {
        Rect::new(self.x + d, self.y + d, (self.w - 2.0 * d).max(0.0), (self.h - 2.0 * d).max(0.0))
    }
}

/// What SmartDraw submitted during the current frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrawStats {
    /// Quads drawn (after clipping; fully clipped-away quads are not counted).
    pub quads: u32,
    /// GPU draw calls issued (one per batch).
    pub draw_calls: u32,
}

/// Which pipeline draws a batch.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// An ordinary RGBA texture.
    Rgba,
    /// Video: three planes converted from YUV in the shader.
    Yuv,
}

/// What a quad is textured with. `Copy`, so it can be stored in a batch as is.
#[derive(Clone, Copy)]
struct TexRef {
    /// Unique per texture; draws with the same key may share a batch.
    key: u64,
    kind: Kind,
    /// `Rgba` uses only the first view; `Yuv` uses all three (Y, U, V).
    views: [vk::ImageView; 3],
    sampler: vk::Sampler,
    /// `Yuv` only: the conversion constants for the shader.
    conversion: [f32; 16],
}

impl TexRef {
    fn rgba(key: u64, view: vk::ImageView, sampler: vk::Sampler) -> Self {
        Self { key, kind: Kind::Rgba, views: [view; 3], sampler, conversion: [0.0; 16] }
    }
}

/// Primitives sharing one texture, drawn with a single draw call.
struct Batch {
    tex: TexRef,
    /// Triangle list.
    verts: Vec<Vertex>,
    /// Screen bounds of each primitive (one quad, after clipping), for overlap tests.
    prims: Vec<Aabb>,
    /// Union of all primitive bounds, for a cheap early-out in overlap tests.
    bounds: Aabb,
}

impl Batch {
    fn overlaps(&self, b: &Aabb) -> bool {
        self.bounds.overlaps(b) && self.prims.iter().any(|p| p.overlaps(b))
    }
}

struct VertexBuffer {
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
}

pub struct SmartDraw {
    gfx: Graphics,
    color_format: vk::Format,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    // The video pipeline: three samplers (Y, U, V) and the YUV -> RGB constants.
    yuv_set_layout: vk::DescriptorSetLayout,
    yuv_layout: vk::PipelineLayout,
    yuv_pipeline: vk::Pipeline,
    /// One vertex buffer per frame in flight, so the CPU never overwrites data the GPU reads.
    buffers: Vec<VertexBuffer>,
    /// 1x1 white texture used for solid-color rectangles.
    white: Tex2D,

    // Per-frame state, set by the engine through `bind_frame`.
    cmd: vk::CommandBuffer,
    extent: vk::Extent2D,
    frame: usize,
    /// Vertices already written to this frame's buffer (by earlier flushes).
    written: usize,

    // Drawing state.
    camera: Camera,
    transform: Mat4,
    clip: ClipStack,
    /// Scratch polygon for the quad being built.
    poly: Vec<Vertex>,

    begun: bool,
    batches: Vec<Batch>,
    /// Emptied batches kept around to reuse their allocations.
    spare: Vec<Batch>,
    stats: DrawStats,
    warned_overflow: bool,
    warned_not_begun: bool,
}

impl SmartDraw {
    pub(crate) fn new(gfx: &Graphics, color_format: vk::Format) -> Result<Self> {
        let device = gfx.device();

        let white = Tex2D::from_rgba8(gfx, 1, 1, &[255, 255, 255, 255])?;

        // Descriptor layout: one combined image sampler, pushed per batch.
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&bindings),
                None,
            )?
        };
        let set_layouts = [set_layout];
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .offset(0)
            .size(8)]; // vec2 screen size
        let layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push_ranges),
                None,
            )?
        };

        let pipeline = create_pipeline(device, layout, color_format, FRAG_SPV)?;

        // Video: the same vertex shader and vertex layout, with a fragment shader that samples
        // three single-channel planes and converts YUV to RGB. Its push constants are the
        // screen size for the vertex stage (bytes 0..8) and the conversion for the fragment
        // stage (bytes 16..80).
        let yuv_bindings: Vec<_> = (0..3)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            })
            .collect();
        let yuv_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&yuv_bindings),
                None,
            )?
        };
        let yuv_set_layouts = [yuv_set_layout];
        let yuv_push_ranges = [
            vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::VERTEX)
                .offset(0)
                .size(8),
            vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .offset(16)
                .size(64),
        ];
        let yuv_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&yuv_set_layouts)
                    .push_constant_ranges(&yuv_push_ranges),
                None,
            )?
        };
        let yuv_pipeline = create_pipeline(device, yuv_layout, color_format, YUV_FRAG_SPV)?;

        let buffers = (0..FRAMES_IN_FLIGHT)
            .map(|_| create_vertex_buffer(gfx))
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            gfx: gfx.clone(),
            color_format,
            set_layout,
            layout,
            pipeline,
            yuv_set_layout,
            yuv_layout,
            yuv_pipeline,
            buffers,
            white,
            cmd: vk::CommandBuffer::null(),
            extent: vk::Extent2D::default(),
            frame: 0,
            written: 0,
            camera: Camera::ORTHOGRAPHIC,
            transform: Mat4::IDENTITY,
            clip: ClipStack::default(),
            poly: Vec::with_capacity(16),
            begun: false,
            batches: Vec::new(),
            spare: Vec::new(),
            stats: DrawStats::default(),
            warned_overflow: false,
            warned_not_begun: false,
        })
    }

    // ---- engine-facing frame plumbing -------------------------------------------------

    /// Called by the engine at the start of each frame's draw phase.
    /// The format of the frame's colour target.
    pub fn color_format(&self) -> vk::Format {
        self.color_format
    }

    /// Finishes any pending 2D batches and returns the frame's command buffer and size, so
    /// other drawing (3D) can record into the same render pass in order. Only valid inside the
    /// engine's draw phase.
    pub(crate) fn frame_target(&mut self) -> (vk::CommandBuffer, vk::Extent2D, usize) {
        if self.begun {
            self.flush();
        }
        (self.cmd, self.extent, self.frame)
    }

    pub(crate) fn bind_frame(&mut self, cmd: vk::CommandBuffer, extent: vk::Extent2D, frame: usize) {
        self.cmd = cmd;
        self.extent = extent;
        self.frame = frame;
        self.written = 0;
        self.stats = DrawStats::default();
    }

    /// Called by the engine after the app's draw: flushes anything the app forgot to.
    pub(crate) fn finish_frame(&mut self) {
        if self.begun {
            eprintln!("[SmartDraw] begin() without flush() - flushing automatically");
            self.flush();
        }
        self.cmd = vk::CommandBuffer::null();
    }

    // ---- public API -------------------------------------------------------------------

    /// What was drawn so far this frame.
    pub fn stats(&self) -> DrawStats {
        self.stats
    }

    /// Render target width in pixels.
    pub fn width(&self) -> f32 {
        self.extent.width as f32
    }

    /// Render target height in pixels.
    pub fn height(&self) -> f32 {
        self.extent.height as f32
    }

    /// Starts collecting draws. Resets the transform (identity), the camera (orthographic)
    /// and the clip stack (empty).
    pub fn begin(&mut self) {
        if self.begun {
            eprintln!("[SmartDraw] begin() called twice without flush()");
            return;
        }
        self.begun = true;
        self.camera = Camera::ORTHOGRAPHIC;
        self.transform = Mat4::IDENTITY;
        self.clip.clear();
    }

    /// Sets the camera used to project transformed geometry onto the screen.
    pub fn set_camera(&mut self, camera: Camera) {
        self.camera = camera;
    }

    pub fn camera(&self) -> Camera {
        self.camera
    }

    /// Sets the matrix that maps the local coordinates of following draw calls to UI space
    /// (pixels, `z` toward the viewer; the screen is the plane `z = 0`).
    pub fn set_transform(&mut self, transform: Mat4) {
        self.transform = transform;
    }

    pub fn transform(&self) -> Mat4 {
        self.transform
    }

    /// Identity transform: local coordinates are screen pixels again.
    pub fn reset_transform(&mut self) {
        self.transform = Mat4::IDENTITY;
    }

    /// Restricts drawing to `rect` (local coordinates, through the current transform and
    /// camera), intersected with any clip regions already pushed. Must be balanced with
    /// [`pop_clip`](Self::pop_clip).
    pub fn push_clip(&mut self, rect: Rect) {
        let corners = [
            self.project(rect.x, rect.y),
            self.project(rect.x + rect.w, rect.y),
            self.project(rect.x + rect.w, rect.y + rect.h),
            self.project(rect.x, rect.y + rect.h),
        ];
        self.clip.push(corners);
    }

    /// Removes the clip region added by the last `push_clip`.
    pub fn pop_clip(&mut self) {
        self.clip.pop();
    }

    /// Solid-color rectangle.
    pub fn draw_rect(&mut self, rect: Rect, color: Color) {
        self.draw_rect_gradient(rect, color, color);
    }

    /// Rectangle with a vertical gradient from `top` to `bottom`.
    pub fn draw_rect_gradient(&mut self, rect: Rect, top: Color, bottom: Color) {
        let tex = TexRef::rgba(self.white.id(), self.white.view(), self.white.sampler());
        self.push_quad(tex, rect, [[0.0, 0.0], [1.0, 1.0]], 0.0, [top, top, bottom, bottom]);
    }

    /// Draws the current picture of `video` stretched over `dst`, tinted by `tint` (use the
    /// alpha for fades). Nothing is drawn until the video has decoded its first frame.
    /// The picture is converted from YUV to RGB by the GPU, so frames are never converted
    /// on the CPU. To keep the video's aspect ratio, fit `dst` to
    /// [`GameVideo::size`](crate::GameVideo::size) first.
    pub fn draw_video(&mut self, video: &crate::GameVideo, dst: Rect, tint: Color) {
        let Some(yuv) = video.texture().filter(|t| t.has_frame()) else { return };
        let tex = TexRef {
            key: yuv.id(),
            kind: Kind::Yuv,
            views: yuv.views(),
            sampler: yuv.sampler(),
            conversion: yuv.conversion().constants(),
        };
        self.push_quad(tex, dst, [[0.0, 0.0], [1.0, 1.0]], 0.0, [tint; 4]);
    }

    /// Draws `text` with its top-left corner at (`x`, `y`); `\n` starts a new line. Glyphs
    /// are placed on whole pixels so unrotated text stays crisp.
    pub fn draw_text(&mut self, font: &Font, text: &str, x: f32, y: f32, color: Color) {
        let atlas = font.atlas();
        font.data().layout(text, x, y, |glyph, gx, gy| {
            let dst = Rect::new(gx.round(), gy.round(), glyph.src.w, glyph.src.h);
            self.draw_tex_ex(atlas, dst, Some(glyph.src), color, 0.0);
        });
    }

    /// Draws `text` centered in `rect`, both ways.
    pub fn draw_text_centered(&mut self, font: &Font, text: &str, rect: Rect, color: Color) {
        let (w, h) = font.measure(text);
        let (x, y) = (rect.x + (rect.w - w) * 0.5, rect.y + (rect.h - h) * 0.5);
        self.draw_text(font, text, x, y, color);
    }

    /// Texture at its native size with its top-left corner at (`x`, `y`).
    pub fn draw_tex(&mut self, tex: &Tex2D, x: f32, y: f32) {
        let dst = Rect::new(x, y, tex.width() as f32, tex.height() as f32);
        self.draw_tex_ex(tex, dst, None, Color::WHITE, 0.0);
    }

    /// Texture stretched to fill `dst`.
    pub fn draw_tex_sized(&mut self, tex: &Tex2D, dst: Rect) {
        self.draw_tex_ex(tex, dst, None, Color::WHITE, 0.0);
    }

    /// Full control: draw the `src` region of `tex` (pixels; `None` = whole texture) into
    /// `dst`, tinted by `color`, rotated by `rotation` radians (clockwise on screen, in the
    /// local plane) around the center of `dst`.
    pub fn draw_tex_ex(
        &mut self,
        tex: &Tex2D,
        dst: Rect,
        src: Option<Rect>,
        color: Color,
        rotation: f32,
    ) {
        let (tw, th) = (tex.width() as f32, tex.height() as f32);
        let uv = match src {
            Some(s) => [[s.x / tw, s.y / th], [(s.x + s.w) / tw, (s.y + s.h) / th]],
            None => [[0.0, 0.0], [1.0, 1.0]],
        };
        let tex = TexRef::rgba(tex.id(), tex.view(), tex.sampler());
        self.push_quad(tex, dst, uv, rotation, [color; 4]);
    }

    /// Submits every collected draw to the GPU, in as few draw calls as possible, and ends
    /// the batch started by `begin()`.
    pub fn flush(&mut self) {
        if !self.begun {
            return;
        }
        self.begun = false;
        if self.clip.depth() != 0 {
            eprintln!("[SmartDraw] flush() with {} unmatched push_clip", self.clip.depth());
            self.clip.clear();
        }
        if self.batches.is_empty() {
            return;
        }
        if self.cmd == vk::CommandBuffer::null() {
            eprintln!("[SmartDraw] flush() outside of the draw phase - draws discarded");
            self.recycle_batches();
            return;
        }

        let total_verts: usize = self.batches.iter().map(|b| b.verts.len()).sum();
        let total_prims: usize = self.batches.iter().map(|b| b.prims.len()).sum();
        if self.written + total_verts > MAX_VERTICES {
            if !self.warned_overflow {
                self.warned_overflow = true;
                eprintln!("[SmartDraw] more than {MAX_VERTICES} vertices in one frame - draws dropped");
            }
            self.recycle_batches();
            return;
        }

        // Copy vertices into the mapped buffer, batch after batch.
        let buffer = &mut self.buffers[self.frame];
        let allocation = buffer.allocation.as_ref().expect("vertex buffer allocation");
        let base = allocation.mapped_ptr().expect("vertex buffer is mapped").as_ptr() as *mut Vertex;
        let mut cursor = self.written;
        let mut ranges = Vec::with_capacity(self.batches.len());
        for batch in &self.batches {
            // SAFETY: `written + total_verts <= MAX_VERTICES` was checked above, and the
            // buffer holds MAX_VERTICES vertices.
            unsafe {
                std::ptr::copy_nonoverlapping(batch.verts.as_ptr(), base.add(cursor), batch.verts.len());
            }
            ranges.push((cursor as u32, batch.verts.len() as u32));
            cursor += batch.verts.len();
        }
        self.written = cursor;

        // Record the draw calls.
        let device = self.gfx.device();
        let push = &self.gfx.shared.push_descriptor;
        let cmd = self.cmd;
        let screen = [self.extent.width as f32, self.extent.height as f32];
        let mut screen_bytes = [0u8; 8];
        screen_bytes[..4].copy_from_slice(&screen[0].to_ne_bytes());
        screen_bytes[4..].copy_from_slice(&screen[1].to_ne_bytes());
        unsafe {
            device.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: screen[0],
                    height: screen[1],
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            device.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D { offset: vk::Offset2D::default(), extent: self.extent }],
            );
            device.cmd_bind_vertex_buffers(cmd, 0, &[buffer.buffer], &[0]);

            // Switching between the two pipelines also switches pipeline layouts, which
            // invalidates push constants, so the screen size is pushed again each time.
            let mut bound: Option<Kind> = None;
            for (batch, &(first, count)) in self.batches.iter().zip(&ranges) {
                let tex = &batch.tex;
                if bound != Some(tex.kind) {
                    bound = Some(tex.kind);
                    let (pipeline, layout) = match tex.kind {
                        Kind::Rgba => (self.pipeline, self.layout),
                        Kind::Yuv => (self.yuv_pipeline, self.yuv_layout),
                    };
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                    device.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::VERTEX, 0, &screen_bytes);
                }

                match tex.kind {
                    Kind::Rgba => {
                        let image = [vk::DescriptorImageInfo::default()
                            .sampler(tex.sampler)
                            .image_view(tex.views[0])
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                        let write = [vk::WriteDescriptorSet::default()
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&image)];
                        push.cmd_push_descriptor_set(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.layout,
                            0,
                            &write,
                        );
                    }
                    Kind::Yuv => {
                        let images: Vec<[vk::DescriptorImageInfo; 1]> = tex
                            .views
                            .iter()
                            .map(|&view| {
                                [vk::DescriptorImageInfo::default()
                                    .sampler(tex.sampler)
                                    .image_view(view)
                                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]
                            })
                            .collect();
                        let writes: Vec<vk::WriteDescriptorSet> = images
                            .iter()
                            .enumerate()
                            .map(|(binding, info)| {
                                vk::WriteDescriptorSet::default()
                                    .dst_binding(binding as u32)
                                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                                    .image_info(info)
                            })
                            .collect();
                        push.cmd_push_descriptor_set(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.yuv_layout,
                            0,
                            &writes,
                        );
                        let mut bytes = [0u8; 64];
                        for (chunk, value) in bytes.chunks_exact_mut(4).zip(tex.conversion) {
                            chunk.copy_from_slice(&value.to_ne_bytes());
                        }
                        device.cmd_push_constants(
                            cmd,
                            self.yuv_layout,
                            vk::ShaderStageFlags::FRAGMENT,
                            16,
                            &bytes,
                        );
                    }
                }
                device.cmd_draw(cmd, count, 1, first, 0);
            }
        }

        self.stats.quads += total_prims as u32;
        self.stats.draw_calls += self.batches.len() as u32;
        self.recycle_batches();
    }

    // ---- internals --------------------------------------------------------------------

    fn recycle_batches(&mut self) {
        for mut batch in self.batches.drain(..) {
            batch.verts.clear();
            batch.prims.clear();
            self.spare.push(batch);
        }
    }

    /// Local point -> homogeneous screen coordinates `[X, Y, W]`.
    fn project(&self, x: f32, y: f32) -> [f32; 3] {
        let p = self.transform.transform_point3(Vec3::new(x, y, 0.0));
        self.camera.project(p)
    }

    fn push_quad(
        &mut self,
        tex: TexRef,
        dst: Rect,
        uv: [[f32; 2]; 2],
        rotation: f32,
        colors: [Color; 4],
    ) {
        if !self.begun {
            if !self.warned_not_begun {
                self.warned_not_begun = true;
                eprintln!("[SmartDraw] draw call before begin() - ignored");
            }
            return;
        }
        if self.clip.hides_everything() {
            return;
        }

        // Corners: top-left, top-right, bottom-right, bottom-left (local space).
        let mut pos = [
            [dst.x, dst.y],
            [dst.x + dst.w, dst.y],
            [dst.x + dst.w, dst.y + dst.h],
            [dst.x, dst.y + dst.h],
        ];
        if rotation != 0.0 {
            let (sin, cos) = rotation.sin_cos();
            let (cx, cy) = (dst.x + dst.w * 0.5, dst.y + dst.h * 0.5);
            for p in &mut pos {
                let (dx, dy) = (p[0] - cx, p[1] - cy);
                *p = [cx + dx * cos - dy * sin, cy + dx * sin + dy * cos];
            }
        }
        let [[u0, v0], [u1, v1]] = uv;
        let uvs = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];

        self.poly.clear();
        for i in 0..4 {
            let projected = self.project(pos[i][0], pos[i][1]);
            self.poly.push(Vertex { pos: projected, uv: uvs[i], color: colors[i].to_array() });
        }
        // Near-plane and clip-region clipping (no-ops for the common untransformed case).
        if !self.clip.clip(&mut self.poly) {
            return;
        }
        let bounds = Aabb::of(&self.poly);

        let index = match self.find_batch(tex.key, &bounds) {
            Some(i) => {
                self.batches[i].bounds.union(&bounds);
                i
            }
            None => {
                let mut batch = self.spare.pop().unwrap_or_else(|| Batch {
                    tex,
                    verts: Vec::new(),
                    prims: Vec::new(),
                    bounds,
                });
                batch.tex = tex;
                batch.bounds = bounds;
                self.batches.push(batch);
                self.batches.len() - 1
            }
        };
        let batch = &mut self.batches[index];
        batch.prims.push(bounds);
        // Triangle fan: the clipped polygon is convex.
        for k in 1..self.poly.len() - 1 {
            batch.verts.extend_from_slice(&[self.poly[0], self.poly[k], self.poly[k + 1]]);
        }
    }

    /// Finds the earliest batch with texture `key` that a primitive with `bounds` can join
    /// without changing the final image.
    ///
    /// Walks backwards from the newest batch. Joining batch `i` moves the primitive before
    /// every later batch, which is only safe if it overlaps nothing in them. The first
    /// overlap stops the search. A same-texture batch that overlaps is still joinable (the
    /// primitive is appended after the ones it overlaps) but nothing before it is reachable.
    fn find_batch(&self, key: u64, bounds: &Aabb) -> Option<usize> {
        let mut found = None;
        for i in (0..self.batches.len()).rev() {
            let batch = &self.batches[i];
            if batch.tex.key == key {
                found = Some(i);
            }
            if batch.overlaps(bounds) {
                break;
            }
        }
        found
    }
}

impl Drop for SmartDraw {
    fn drop(&mut self) {
        let device = self.gfx.device();
        unsafe {
            let _ = device.device_wait_idle();
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_pipeline(self.yuv_pipeline, None);
            device.destroy_pipeline_layout(self.yuv_layout, None);
            device.destroy_descriptor_set_layout(self.yuv_set_layout, None);
            for b in &mut self.buffers {
                device.destroy_buffer(b.buffer, None);
                if let Some(a) = b.allocation.take() {
                    self.gfx.free(a);
                }
            }
        }
        // `white` is dropped after this, while `gfx` still keeps the device alive.
    }
}

fn create_vertex_buffer(gfx: &Graphics) -> Result<VertexBuffer> {
    let device = gfx.device();
    let size = (MAX_VERTICES * std::mem::size_of::<Vertex>()) as u64;
    let buffer = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::VERTEX_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?
    };
    let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let allocation = gfx.allocate("smartdraw vertices", reqs, MemoryLocation::CpuToGpu, true)?;
    if !allocation
        .memory_properties()
        .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
    {
        eprintln!("[SmartDraw] WARNING: vertex memory is not host-coherent; output may glitch");
    }
    unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())? };
    Ok(VertexBuffer { buffer, allocation: Some(allocation) })
}

fn create_pipeline(
    device: &Device,
    layout: vk::PipelineLayout,
    color_format: vk::Format,
    frag_spv: &[u8],
) -> Result<vk::Pipeline> {
    let vert = create_shader(device, VERT_SPV)?;
    let frag = create_shader(device, frag_spv)?;
    let entry: &CStr = c"main";
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(entry),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(entry),
    ];

    // Vertex layout (see `Vertex`): pos [X, Y, W] | uv | color.
    let bindings = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(std::mem::size_of::<Vertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attributes = [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(12),
        vk::VertexInputAttributeDescription::default()
            .location(2)
            .binding(0)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(20),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attributes);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    // Standard alpha blending (non-premultiplied).
    let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [color_format];
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(super::DEPTH_FORMAT);
    // The 2D pipelines are drawn in a render pass that has a depth buffer, but never test or
    // write it.
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(false)
        .depth_write_enable(false);

    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .depth_stencil_state(&depth_stencil)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);

    let result = unsafe {
        device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
    };
    unsafe {
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
    }
    match result {
        Ok(pipelines) => Ok(pipelines[0]),
        Err((_, e)) => Err(e.into()),
    }
}

fn create_shader(device: &Device, spv: &[u8]) -> Result<vk::ShaderModule> {
    let words = ash::util::read_spv(&mut Cursor::new(spv))?;
    Ok(unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?
    })
}
