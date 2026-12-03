//! Temporal anti-aliasing. Each frame the scene is drawn with the camera's projection nudged by a sub-pixel jitter (a different one
//! every frame, from a low-discrepancy sequence), and this effect blends the frame with the last resolved picture, which it reads
//! where each pixel was last frame (the motion pass's velocity). Over a few frames every pixel gathers samples from different places
//! inside it: smooth edges, and shimmering thin detail (wires, foliage, specular sparkle) that holds still.
//!
//! The history is kept honest by clipping it to the colours of the pixel's 3x3 neighbourhood (see `post_taa.frag`), so a surface that
//! changes or moves does not leave a ghost.
//!
//! To use it:
//! - add nothing: it is in the chain (after the ray tracing, before the depth of field), off until switched on;
//! - every frame, call [`Taa::next_jitter`] (from `on_post`) and give the result to `Renderer3d::set_jitter` (before the frame is drawn);
//! - draw the motion pass every frame it is on (`Renderer3d::draw_motion`): the velocity is what finds the history. In a frame
//!   without it the velocity is stale and the picture smears;
//! - after a cut (the camera jumped, the scene changed) call [`Taa::reset`] so the old history is not blended in.
//!
//! The effects after it (depth of field, motion blur, bloom) work on the resolved picture. The volumetric light and the clouds run
//! before it and are drawn from the unjittered camera: their (soft) result is resolved with the rest.

use std::any::Any;

use ash::vk;

use super::{HDR_FORMAT, PostBase, PostContext, PostImage, PostProcess, PostPush, PostSetup, Result, SceneInputs};
use crate::Graphics;
use crate::properties::{Property, PropertyValue};

const RESOLVE_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_taa.frag.spv");
const OUTPUT_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_taa_output.frag.spv");

/// The sequence of sub-pixel offsets the camera is nudged by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JitterPattern {
    /// Eight points of the Halton (2, 3) sequence: the usual choice.
    Halton8,
    /// Sixteen points: finer, converges more slowly.
    Halton16,
    /// Four points of a rotated grid: converges fastest, edges can show the grid.
    Rotated4,
}

impl JitterPattern {
    const ALL: [JitterPattern; 3] = [JitterPattern::Halton8, JitterPattern::Halton16, JitterPattern::Rotated4];
    const NAMES: [&'static str; 3] = ["Halton 8", "Halton 16", "Rotated grid 4"];

    fn from_index(index: usize) -> Self {
        Self::ALL[index.min(Self::ALL.len() - 1)]
    }

    fn index(self) -> usize {
        Self::ALL.iter().position(|p| *p == self).unwrap_or(0)
    }

    /// The offset for the `frame`th frame, in pixels, within -0.5..0.5 either way.
    pub fn offset(self, frame: u32) -> [f32; 2] {
        match self {
            JitterPattern::Halton8 => halton_offset(frame % 8),
            JitterPattern::Halton16 => halton_offset(frame % 16),
            JitterPattern::Rotated4 => [[0.125, 0.375], [0.375, -0.125], [-0.125, -0.375], [-0.375, 0.125]][(frame % 4) as usize],
        }
    }
}

/// Point `index` of the Halton sequence in bases 2 and 3, centred on the pixel (the sequence starts at 1: point 0 is the corner).
fn halton_offset(index: u32) -> [f32; 2] {
    fn halton(mut i: u32, base: u32) -> f32 {
        let (mut f, mut r) = (1.0f32, 0.0f32);
        while i > 0 {
            f /= base as f32;
            r += f * (i % base) as f32;
            i /= base;
        }
        r
    }
    [halton(index + 1, 2) - 0.5, halton(index + 1, 3) - 0.5]
}

/// The temporal anti-aliasing. Its settings are public: change them between frames.
pub struct Taa {
    base: PostBase,
    /// How much of each new frame goes into the result (0..1): lower is smoother and ghosts longer, higher is crisper and shimmers more.
    pub blend: f32,
    /// How wide, in standard deviations of the neighbourhood's colour, the history is allowed to differ from it before it is clipped.
    pub clip_width: f32,
    /// The size of the jitter, as a fraction of a pixel's (1 is the full sequence; 0 turns the jitter off: the effect is then only
    /// a temporal filter and does not anti-alias).
    pub jitter_scale: f32,
    /// The sequence of jitter offsets.
    pub pattern: JitterPattern,
    /// A sharpen of the output (0 none; 0.2 to 0.5 gives back the softness of the blend). It is not kept in the history.
    pub sharpen: f32,
    /// The speed (pixels per frame) where a moving pixel starts to trust its history less, and where it trusts it half as much as a
    /// still one's weight allows: the less the history is trusted, the less a fast pixel ghosts.
    pub reject_speed: [f32; 2],
    /// The part of the picture it works on (x0, y0, x1, y1 in 0..1 of the screen); the rest is passed through as drawn, for
    /// comparing with and without it side by side.
    pub region: [f32; 4],
    resolve: vk::Pipeline,
    output: vk::Pipeline,
    /// The last two resolved pictures: one read, one written, taking turns.
    history: [Option<PostImage>; 2],
    parity: usize,
    valid: bool,
    frame: u32,
}

impl Taa {
    /// The temporal anti-aliasing, switched on or off with `enabled`.
    pub fn new(setup: &PostSetup, enabled: bool) -> Result<Self> {
        Ok(Self {
            base: PostBase::new("Temporal anti-aliasing", enabled),
            blend: 0.1,
            clip_width: 1.25,
            jitter_scale: 1.0,
            pattern: JitterPattern::Halton8,
            sharpen: 0.25,
            reject_speed: [4.0, 40.0],
            region: [0.0, 0.0, 1.0, 1.0],
            resolve: setup.pipeline(RESOLVE_FRAG_SPV, HDR_FORMAT)?,
            output: setup.pipeline(OUTPUT_FRAG_SPV, HDR_FORMAT)?,
            history: [None, None],
            parity: 0,
            valid: false,
            frame: 0,
        })
    }

    /// The jitter for the next frame, in pixels: give it to `Renderer3d::set_jitter` before drawing the frame. Call it once a frame.
    /// (0, 0) while the effect is off or its jitter scale is 0.
    pub fn next_jitter(&mut self) -> [f32; 2] {
        let frame = self.frame;
        self.frame = self.frame.wrapping_add(1);
        if !self.base.enabled || self.jitter_scale <= 0.0 {
            return [0.0, 0.0];
        }
        let [x, y] = self.pattern.offset(frame);
        [x * self.jitter_scale, y * self.jitter_scale]
    }

    /// Forgets the history (after a cut: the old picture should not be blended into the new).
    pub fn reset(&mut self) {
        self.valid = false;
    }
}

impl PostProcess for Taa {
    fn base(&self) -> &PostBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PostBase {
        &mut self.base
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    /// Switching it on starts from a fresh history (the picture it kept is from before).
    fn set_enabled(&mut self, on: bool) {
        if on && !self.base.enabled {
            self.valid = false;
        }
        self.base.enabled = on;
    }

    fn resize(&mut self, gfx: &Graphics, extent: vk::Extent2D) -> Result<()> {
        for image in self.history.iter_mut() {
            if let Some(mut image) = image.take() {
                image.destroy(gfx);
            }
        }
        self.history = [Some(PostImage::new(gfx, extent, HDR_FORMAT, "taa history a")?), Some(PostImage::new(gfx, extent, HDR_FORMAT, "taa history b")?)];
        self.valid = false;
        Ok(())
    }

    fn record(&mut self, cx: &PostContext, src: vk::ImageView, dst: &PostImage, _frame: usize, scene: &SceneInputs) -> Result<()> {
        let (read, write) = (self.parity, 1 - self.parity);
        let (Some(read_image), Some(write_image)) = (&self.history[read], &self.history[write]) else { return Ok(()) };
        let extent = dst.extent();
        // Until there is a history, the picture itself stands in for it (nothing unwritten is read).
        let history_view = if self.valid { read_image.view() } else { src };
        let region = self.region;
        let push = PostPush::for_target(
            extent,
            [self.blend.clamp(0.01, 1.0), self.clip_width.max(0.1), 0.0, self.reject_speed[0].max(0.0)],
            [self.reject_speed[1].max(self.reject_speed[0] + 1.0), if self.valid { 1.0 } else { 0.0 }, 0.0],
        )
        .with_rows([region, [0.0; 4], [0.0; 4]]);
        cx.begin(write_image);
        cx.draw(self.resolve, &[src, history_view, scene.velocity, scene.depth], push)?;
        cx.end(write_image);

        cx.begin(dst);
        cx.draw(self.output, &[write_image.view()], PostPush::for_target(extent, [self.sharpen.max(0.0), 0.0, 0.0, 0.0], [0.0; 3]))?;
        cx.end(dst);
        self.parity = write;
        self.valid = true;
        Ok(())
    }

    fn properties(&self) -> Vec<Property> {
        vec![
            Property::float("Blend", 0.02, 1.0, 0.02, self.blend),
            Property::float("Clip width", 0.25, 4.0, 0.05, self.clip_width),
            Property::float("Jitter scale", 0.0, 2.0, 0.05, self.jitter_scale),
            Property::enumeration("Jitter pattern", &JitterPattern::NAMES, self.pattern.index()),
            Property::float("Sharpen", 0.0, 1.0, 0.05, self.sharpen),
            Property::vec2("Reject speed (px)", 0.0, 200.0, 1.0, self.reject_speed),
            Property::vec4("Region (x0 y0 x1 y1)", 0.0, 1.0, 0.05, self.region),
        ]
    }

    fn set_property(&mut self, name: &str, value: PropertyValue) -> bool {
        match (name, value) {
            ("Blend", PropertyValue::Float(v)) => self.blend = v,
            ("Clip width", PropertyValue::Float(v)) => self.clip_width = v,
            ("Jitter scale", PropertyValue::Float(v)) => self.jitter_scale = v,
            ("Jitter pattern", PropertyValue::Enum(i)) => self.pattern = JitterPattern::from_index(i),
            ("Sharpen", PropertyValue::Float(v)) => self.sharpen = v,
            ("Reject speed (px)", PropertyValue::Vec2(v)) => self.reject_speed = v,
            ("Region (x0 y0 x1 y1)", PropertyValue::Vec4(v)) => self.region = v,
            _ => return false,
        }
        true
    }

    fn destroy(&mut self, gfx: &Graphics) {
        let device = gfx.device();
        unsafe {
            device.destroy_pipeline(self.resolve, None);
            device.destroy_pipeline(self.output, None);
        }
        for image in self.history.iter_mut() {
            if let Some(mut image) = image.take() {
                image.destroy(gfx);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jitter_stays_inside_the_pixel_and_covers_it() {
        for pattern in JitterPattern::ALL {
            let mut sum = [0.0f32; 2];
            for frame in 0..16 {
                let [x, y] = pattern.offset(frame);
                assert!(x.abs() <= 0.5 && y.abs() <= 0.5, "{pattern:?} frame {frame}: ({x}, {y})");
                sum[0] += x;
                sum[1] += y;
            }
            // The offsets average to about the pixel's centre.
            assert!(sum[0].abs() / 16.0 < 0.1 && sum[1].abs() / 16.0 < 0.1, "{pattern:?}: {sum:?}");
        }
    }

    #[test]
    fn the_sequence_repeats() {
        assert_eq!(JitterPattern::Halton8.offset(3), JitterPattern::Halton8.offset(11));
        assert_ne!(JitterPattern::Halton8.offset(3), JitterPattern::Halton8.offset(4));
    }

    #[test]
    fn the_pattern_names_match_the_patterns() {
        for (i, pattern) in JitterPattern::ALL.iter().enumerate() {
            assert_eq!(pattern.index(), i);
            assert_eq!(JitterPattern::from_index(i), *pattern);
        }
        assert_eq!(JitterPattern::NAMES.len(), JitterPattern::ALL.len());
    }
}
