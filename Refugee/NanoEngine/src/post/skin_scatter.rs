//! Subsurface scattering under skin: light enters it, travels a few millimetres (red furthest) and comes out nearby. A
//! screen-space pass over the pixels the G-buffer marked as skin, with the normalized diffusion profile (`post_skin.frag`).
//! It runs first in the chain, and only in frames that drew skin, so it costs nothing otherwise.

use std::any::Any;

use ash::vk;

use super::{HDR_FORMAT, PostBase, PostContext, PostImage, PostProcess, PostPush, PostSetup, Result, SceneInputs};
use crate::Graphics;
use crate::properties::{Property, PropertyValue};

const SKIN_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_skin.frag.spv");

/// The skin scattering. Its settings are public: change them between frames.
pub struct SkinScattering {
    base: PostBase,
    /// The profile's distance per colour, in millimetres (a world unit being a metre).
    pub radius_mm: [f32; 3],
    /// How much of the scattering shows (0 none, 1 all).
    pub strength: f32,
    pipeline: vk::Pipeline,
    frame: u32,
}

impl SkinScattering {
    pub fn new(setup: &PostSetup) -> Result<Self> {
        Ok(Self {
            base: PostBase::new("Skin scattering", true),
            radius_mm: [1.3, 0.6, 0.35],
            strength: 1.0,
            pipeline: setup.pipeline(SKIN_FRAG_SPV, HDR_FORMAT)?,
            frame: 0,
        })
    }
}

impl PostProcess for SkinScattering {
    fn base(&self) -> &PostBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PostBase {
        &mut self.base
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn active(&self, scene: &SceneInputs) -> bool {
        scene.skin.is_some() && self.strength > 0.0
    }

    fn resize(&mut self, _gfx: &Graphics, _extent: vk::Extent2D) -> Result<()> {
        Ok(())
    }

    fn record(&mut self, cx: &PostContext, src: vk::ImageView, dst: &PostImage, _frame: usize, scene: &SceneInputs) -> Result<()> {
        let Some(skin) = scene.skin else { return Ok(()) };
        let extent = dst.extent();
        let [scale, m22, m32] = skin.projection;
        let mut push = PostPush::for_target(
            extent,
            [scale, m22, m32, (self.frame % 64) as f32],
            self.radius_mm.map(|mm| mm.max(0.0) * 0.001),
        );
        push.tint[3] = self.strength.clamp(0.0, 1.0);
        self.frame = self.frame.wrapping_add(1);
        cx.begin(dst);
        cx.draw(self.pipeline, &[src, skin.albedo, skin.material, scene.scene_depth], push)?;
        cx.end(dst);
        Ok(())
    }

    fn properties(&self) -> Vec<Property> {
        vec![
            Property::float("Strength", 0.0, 1.0, 0.05, self.strength),
            Property::float("Red radius (mm)", 0.0, 6.0, 0.05, self.radius_mm[0]),
            Property::float("Green radius (mm)", 0.0, 6.0, 0.05, self.radius_mm[1]),
            Property::float("Blue radius (mm)", 0.0, 6.0, 0.05, self.radius_mm[2]),
        ]
    }

    fn set_property(&mut self, name: &str, value: PropertyValue) -> bool {
        match (name, value) {
            ("Strength", PropertyValue::Float(v)) => self.strength = v,
            ("Red radius (mm)", PropertyValue::Float(v)) => self.radius_mm[0] = v,
            ("Green radius (mm)", PropertyValue::Float(v)) => self.radius_mm[1] = v,
            ("Blue radius (mm)", PropertyValue::Float(v)) => self.radius_mm[2] = v,
            _ => return false,
        }
        true
    }

    fn destroy(&mut self, gfx: &Graphics) {
        unsafe { gfx.device().destroy_pipeline(self.pipeline, None) };
    }
}
