//! Bloom with anamorphic streaks: the light over 1.0 in the scene is blurred into two levels, a
//! tight glow at half size and a wide horizontal streak at quarter size (the streak is what gives
//! the long light trails of the MGS5 and Mass Effect look), tinted blue, and added to the picture.

use std::any::Any;

use ash::vk;

use super::{HDR_FORMAT, PostBase, PostContext, PostImage, PostProcess, PostPush, PostSetup, Result, SceneInputs};
use crate::Graphics;
use crate::properties::{Property, PropertyValue};

const BRIGHT_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_bright.frag.spv");
const BLUR_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_blur.frag.spv");
const BLOOM_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_bloom.frag.spv");
const MIX_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_mix.frag.spv");

/// The brightest a pixel counts for in the stable prefilter (a single pixel brighter than this adds no more light).
const FIREFLY_LIMIT: f32 = 24.0;

/// Blur steps, in texels of the level being blurred. The glow is tight; the streak is long.
const GLOW_STEP: f32 = 1.5;
/// The streak is built from several small horizontal blurs, one after another: a single wide blur
/// has its taps far apart, which shows as separate copies of the light instead of a smooth trail.
const STREAK_STEP: f32 = 3.0;
const STREAK_PASSES: usize = 5;
/// How the two levels are weighted when added (the streak's share is the larger).
const GLOW_WEIGHT: f32 = 0.3;
const STREAK_WEIGHT: f32 = 0.7;

/// The bloom effect. Its settings are public: change them between frames.
pub struct Bloom {
    base: PostBase,
    /// Brightness above which light blooms (in the HDR scene, where 1.0 is the screen's white).
    pub threshold: f32,
    /// Softness of the threshold's edge.
    pub knee: f32,
    /// How strong the bloom is when added to the picture.
    pub intensity: f32,
    /// The colour of the bloom. Blue for the streaks.
    pub tint: [f32; 3],
    /// 0 to 1: how much of the last frame's bloom is kept (0 none). It damps the flare of a line that appears or moves, which a
    /// single frame's bright pass cannot tell from light that is really brighter.
    pub smoothing: f32,
    /// 0 or 1: the stable prefilter (see `post_bright.frag`): a thin bright line blooms the same wherever it falls on the pixels.
    pub stability: f32,
    bright: vk::Pipeline,
    mix: vk::Pipeline,
    /// The bloom of the last frame, kept for the smoothing: two pairs (half-size glow, quarter-size streak), flipped each frame.
    history: Vec<PostImage>,
    flip: bool,
    history_valid: bool,
    blur: vk::Pipeline,
    combine: vk::Pipeline,
    /// Per frame: the half-size pair (glow, scratch) and the quarter-size pair (streak, scratch).
    targets: Vec<[PostImage; 4]>,
}

impl Bloom {
    /// Bloom, switched on or off with `enabled`.
    pub fn new(setup: &PostSetup, enabled: bool) -> Result<Self> {
        Ok(Self {
            base: PostBase::new("Bloom", enabled),
            threshold: 1.0,
            knee: 0.5,
            intensity: 1.4,
            tint: [0.3, 0.6, 1.0],
            smoothing: 0.0,
            stability: 0.0,
            mix: setup.pipeline(MIX_FRAG_SPV, HDR_FORMAT)?,
            history: Vec::new(),
            flip: false,
            history_valid: false,
            bright: setup.pipeline(BRIGHT_FRAG_SPV, HDR_FORMAT)?,
            blur: setup.pipeline(BLUR_FRAG_SPV, HDR_FORMAT)?,
            combine: setup.pipeline(BLOOM_FRAG_SPV, HDR_FORMAT)?,
            targets: Vec::new(),
        })
    }
}

/// Half the extent, at least one texel.
fn half(extent: vk::Extent2D) -> vk::Extent2D {
    vk::Extent2D { width: (extent.width / 2).max(1), height: (extent.height / 2).max(1) }
}

/// A quarter of the extent, at least one texel.
fn quarter(extent: vk::Extent2D) -> vk::Extent2D {
    vk::Extent2D { width: (extent.width / 4).max(1), height: (extent.height / 4).max(1) }
}

/// The UV step for a blur of `texels` texels in an image of `extent`, along x (or y).
fn step_uv(extent: vk::Extent2D, texels: f32, horizontal: bool) -> [f32; 4] {
    if horizontal {
        [texels / extent.width.max(1) as f32, 0.0, 0.0, 0.0]
    } else {
        [0.0, texels / extent.height.max(1) as f32, 0.0, 0.0]
    }
}

impl PostProcess for Bloom {
    fn base(&self) -> &PostBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PostBase {
        &mut self.base
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn resize(&mut self, gfx: &Graphics, extent: vk::Extent2D) -> Result<()> {
        for mut frame in self.targets.drain(..) {
            for image in &mut frame {
                image.destroy(gfx);
            }
        }
        for mut image in self.history.drain(..) {
            image.destroy(gfx);
        }
        let (h, q) = (half(extent), quarter(extent));
        self.history = vec![
            PostImage::new(gfx, h, HDR_FORMAT, "bloom glow history a")?,
            PostImage::new(gfx, h, HDR_FORMAT, "bloom glow history b")?,
            PostImage::new(gfx, q, HDR_FORMAT, "bloom streak history a")?,
            PostImage::new(gfx, q, HDR_FORMAT, "bloom streak history b")?,
        ];
        self.history_valid = false;
        for _ in 0..crate::renderer::FRAMES_IN_FLIGHT {
            self.targets.push([
                PostImage::new(gfx, h, HDR_FORMAT, "bloom glow")?,
                PostImage::new(gfx, h, HDR_FORMAT, "bloom glow scratch")?,
                PostImage::new(gfx, q, HDR_FORMAT, "bloom streak")?,
                PostImage::new(gfx, q, HDR_FORMAT, "bloom streak scratch")?,
            ]);
        }
        Ok(())
    }

    fn record(&mut self, cx: &PostContext, src: vk::ImageView, dst: &PostImage, frame: usize, _scene: &SceneInputs) -> Result<()> {
        let [glow, glow_scratch, streak, streak_scratch] = &self.targets[frame];
        let (h, q) = (glow.extent(), streak.extent());

        // 1. The bright parts of the scene, at half size.
        cx.begin(glow);
        cx.draw(self.bright, &[src, src, src], PostPush::for_target(h, [self.threshold, self.knee, FIREFLY_LIMIT, if self.stability > 0.5 { 1.0 } else { 0.0 }], [0.0; 3]))?;
        cx.end(glow);

        // 2. A tight glow: blur across, then up and down.
        cx.begin(glow_scratch);
        cx.draw(self.blur, &[glow.view(); 3], PostPush::for_target(h, step_uv(h, GLOW_STEP, true), [0.0; 3]))?;
        cx.end(glow_scratch);
        cx.begin(glow);
        cx.draw(self.blur, &[glow_scratch.view(); 3], PostPush::for_target(h, step_uv(h, GLOW_STEP, false), [0.0; 3]))?;
        cx.end(glow);

        // 3. The streak: down to quarter size, then repeated small blurs across (the trail grows
        // with each), then one short blur up and down. The result ends up in `streak_scratch`.
        cx.begin(streak);
        cx.draw(self.blur, &[glow.view(); 3], PostPush::for_target(q, [0.0; 4], [0.0; 3]))?;
        cx.end(streak);
        for _ in 0..STREAK_PASSES {
            cx.begin(streak_scratch);
            cx.draw(self.blur, &[streak.view(); 3], PostPush::for_target(q, step_uv(q, STREAK_STEP, true), [0.0; 3]))?;
            cx.end(streak_scratch);
            cx.begin(streak);
            cx.draw(self.blur, &[streak_scratch.view(); 3], PostPush::for_target(q, step_uv(q, STREAK_STEP, true), [0.0; 3]))?;
            cx.end(streak);
        }
        cx.begin(streak_scratch);
        cx.draw(self.blur, &[streak.view(); 3], PostPush::for_target(q, step_uv(q, GLOW_STEP, false), [0.0; 3]))?;
        cx.end(streak_scratch);

        // 3b. Smoothing: this frame's glow and streak are let into the last frame's by (1 - smoothing), and the blend is what is drawn
        // and what the next frame blends into.
        let (glow_view, streak_view) = if self.smoothing > 0.0 && self.history.len() == 4 {
            let flip = usize::from(self.flip);
            let weight = if self.history_valid { 1.0 - self.smoothing.clamp(0.0, 0.95) } else { 1.0 };
            let (glow_before, glow_after) = (&self.history[flip], &self.history[1 - flip]);
            let (streak_before, streak_after) = (&self.history[2 + flip], &self.history[3 - flip]);
            cx.begin(glow_after);
            cx.draw(self.mix, &[glow_before.view(), glow.view(), glow.view()], PostPush::for_target(h, [weight, 0.0, 0.0, 0.0], [0.0; 3]))?;
            cx.end(glow_after);
            cx.begin(streak_after);
            cx.draw(self.mix, &[streak_before.view(), streak_scratch.view(), streak_scratch.view()], PostPush::for_target(q, [weight, 0.0, 0.0, 0.0], [0.0; 3]))?;
            cx.end(streak_after);
            let views = (glow_after.view(), streak_after.view());
            self.flip = !self.flip;
            self.history_valid = true;
            views
        } else {
            self.history_valid = false;
            (glow.view(), streak_scratch.view())
        };

        // 4. The picture plus the tinted bloom, into the destination.
        cx.begin(dst);
        cx.draw(
            self.combine,
            &[src, glow_view, streak_view],
            PostPush::for_target(dst.extent(), [self.intensity, 0.0, GLOW_WEIGHT, STREAK_WEIGHT], self.tint),
        )?;
        cx.end(dst);
        Ok(())
    }

    fn properties(&self) -> Vec<Property> {
        vec![
            Property::float("Threshold", 0.0, 8.0, 0.1, self.threshold),
            Property::float("Knee", 0.0, 2.0, 0.05, self.knee),
            Property::float("Intensity", 0.0, 6.0, 0.1, self.intensity),
            Property::vec3("Tint", 0.0, 2.0, 0.05, self.tint),
            Property::float("Smoothing", 0.0, 0.95, 0.05, self.smoothing),
            Property::float("Stability", 0.0, 1.0, 1.0, self.stability),
        ]
    }

    fn set_property(&mut self, name: &str, value: PropertyValue) -> bool {
        match (name, value) {
            ("Threshold", PropertyValue::Float(v)) => self.threshold = v,
            ("Knee", PropertyValue::Float(v)) => self.knee = v,
            ("Intensity", PropertyValue::Float(v)) => self.intensity = v,
            ("Tint", PropertyValue::Vec3(v)) => self.tint = v,
            ("Smoothing", PropertyValue::Float(v)) => self.smoothing = v.clamp(0.0, 0.95),
            ("Stability", PropertyValue::Float(v)) => self.stability = v,
            _ => return false,
        }
        true
    }

    fn destroy(&mut self, gfx: &Graphics) {
        let device = gfx.device();
        unsafe {
            device.destroy_pipeline(self.bright, None);
            device.destroy_pipeline(self.blur, None);
            device.destroy_pipeline(self.combine, None);
            device.destroy_pipeline(self.mix, None);
        }
        for mut image in self.history.drain(..) {
            image.destroy(gfx);
        }
        for mut frame in self.targets.drain(..) {
            for image in &mut frame {
                image.destroy(gfx);
            }
        }
    }
}
