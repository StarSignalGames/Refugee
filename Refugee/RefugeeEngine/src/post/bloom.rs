//! Bloom with anamorphic streaks: the light over 1.0 in the scene is blurred into two levels, a
//! tight glow at half size and a wide horizontal streak at quarter size (the streak is what gives
//! the long light trails of the MGS5 and Mass Effect look), tinted blue, and added to the picture.

use std::any::Any;

use ash::vk;

use super::{HDR_FORMAT, PostBase, PostContext, PostImage, PostProcess, PostPush, PostSetup, Result, SceneInputs};
use crate::Graphics;

const BRIGHT_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_bright.frag.spv");
const BLUR_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_blur.frag.spv");
const BLOOM_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_bloom.frag.spv");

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
    bright: vk::Pipeline,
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
        let (h, q) = (half(extent), quarter(extent));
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
        cx.draw(self.bright, &[src, src, src], PostPush::for_target(h, [self.threshold, self.knee, 0.0, 0.0], [0.0; 3]))?;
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

        // 4. The picture plus the tinted bloom, into the destination.
        cx.begin(dst);
        cx.draw(
            self.combine,
            &[src, glow.view(), streak_scratch.view()],
            PostPush::for_target(dst.extent(), [self.intensity, 0.0, GLOW_WEIGHT, STREAK_WEIGHT], self.tint),
        )?;
        cx.end(dst);
        Ok(())
    }

    fn destroy(&mut self, gfx: &Graphics) {
        let device = gfx.device();
        unsafe {
            device.destroy_pipeline(self.bright, None);
            device.destroy_pipeline(self.blur, None);
            device.destroy_pipeline(self.combine, None);
        }
        for mut frame in self.targets.drain(..) {
            for image in &mut frame {
                image.destroy(gfx);
            }
        }
    }
}
