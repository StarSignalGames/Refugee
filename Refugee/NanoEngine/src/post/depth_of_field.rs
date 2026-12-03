//! Depth of field: surfaces away from the focus distance blur by their circle of confusion, from a
//! thin-lens camera (focal length, f-number, focus distance, sensor size). Three passes:
//! 1. prefilter: the picture at half size, with each pixel's circle of confusion;
//! 2. gather: a scatter-as-gather on a golden-angle spiral at half size (Gustafsson, "Bokeh depth
//!    of field in a single pass"), where each sample spreads as far as its own blur reaches, and a
//!    blurred background cannot bleed over a sharp foreground;
//! 3. composite: the sharp picture where in focus, the blurred one where not, with a blurred
//!    foreground spreading over the sharp pixels behind it.
//!
//! Set the lens from the scene's camera each frame with [`DepthOfField::set_camera`].

use std::any::Any;

use ash::vk;

use super::{HDR_FORMAT, PostBase, PostContext, PostImage, PostProcess, PostPush, PostSetup, Result, SceneInputs};
use crate::Graphics;
use crate::properties::{Property, PropertyValue};
use crate::scene::CameraComponent;

const PREFILTER_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_dof_prefilter.frag.spv");
const GATHER_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_dof_gather.frag.spv");
const COMPOSITE_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_dof_composite.frag.spv");

/// The largest blur diameter, in full-size pixels. The gather reaches a radius of half this.
const MAX_BLUR_PX: f32 = 64.0;

/// The depth of field. Its lens settings are public; [`set_camera`](Self::set_camera) copies them
/// from a camera.
pub struct DepthOfField {
    base: PostBase,
    /// The distance in focus, in scene units (metres).
    pub focus_distance: f32,
    /// The aperture's f-number: smaller is a wider aperture and a shallower depth of field.
    pub f_stop: f32,
    pub focal_length_mm: f32,
    pub sensor_height_mm: f32,
    /// The aperture's blades (below 3: round), for the shape of the bokeh.
    pub aperture_blades: u32,
    /// How much more bright pixels weigh in the blur (0: a plain average). Out-of-focus highlights
    /// then keep their energy and become discs (bokeh) instead of a dim smear.
    pub highlight_boost: f32,
    /// The brightness above which a pixel counts as a highlight (HDR: 1 is the screen's white).
    pub highlight_threshold: f32,
    /// The camera's clip planes, to turn the depth buffer back into distances.
    pub near: f32,
    pub far: f32,
    prefilter: vk::Pipeline,
    gather: vk::Pipeline,
    composite: vk::Pipeline,
    /// Per frame: the half-size picture with its circles of confusion, and the gathered blur.
    targets: Vec<[PostImage; 2]>,
}

impl DepthOfField {
    /// Depth of field, switched on or off with `enabled`, with a 50 mm f/2.8 lens focused at 10.
    pub fn new(setup: &PostSetup, enabled: bool) -> Result<Self> {
        Ok(Self {
            base: PostBase::new("Depth of field", enabled),
            focus_distance: 10.0,
            f_stop: 2.8,
            focal_length_mm: 50.0,
            sensor_height_mm: 24.0,
            aperture_blades: 0,
            highlight_boost: 2.0,
            highlight_threshold: 1.0,
            near: 0.1,
            far: 500.0,
            prefilter: setup.pipeline(PREFILTER_FRAG_SPV, HDR_FORMAT)?,
            gather: setup.pipeline(GATHER_FRAG_SPV, HDR_FORMAT)?,
            composite: setup.pipeline(COMPOSITE_FRAG_SPV, HDR_FORMAT)?,
            targets: Vec::new(),
        })
    }

    /// Takes the lens and the clip planes from `camera`.
    pub fn set_camera(&mut self, camera: &CameraComponent) {
        self.focus_distance = camera.focus_distance;
        self.f_stop = camera.f_stop;
        self.focal_length_mm = camera.focal_length_mm();
        self.sensor_height_mm = camera.sensor_height_mm;
        self.aperture_blades = camera.aperture_blades;
        self.near = camera.near;
        self.far = camera.far;
    }

    /// The push constants for the passes that compute circles of confusion (see dof_common.glsl).
    fn lens_push(&self, target: vk::Extent2D, full: vk::Extent2D) -> PostPush {
        let mut push = PostPush::for_target(
            target,
            [self.focal_length_mm, self.f_stop, self.focus_distance, self.sensor_height_mm],
            [self.near, self.far, full.height as f32],
        );
        push.tint[3] = MAX_BLUR_PX;
        push
    }
}

/// Half the extent, at least one texel.
fn half(extent: vk::Extent2D) -> vk::Extent2D {
    vk::Extent2D { width: (extent.width / 2).max(1), height: (extent.height / 2).max(1) }
}

impl PostProcess for DepthOfField {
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
        let h = half(extent);
        for _ in 0..crate::renderer::FRAMES_IN_FLIGHT {
            self.targets.push([PostImage::new(gfx, h, HDR_FORMAT, "dof half picture")?, PostImage::new(gfx, h, HDR_FORMAT, "dof blur")?]);
        }
        Ok(())
    }

    fn record(&mut self, cx: &PostContext, src: vk::ImageView, dst: &PostImage, frame: usize, scene: &SceneInputs) -> Result<()> {
        let [picture, blur] = &self.targets[frame];
        let full = dst.extent();
        let h = picture.extent();

        // 1. The half-size picture with its circles of confusion.
        cx.begin(picture);
        cx.draw(self.prefilter, &[src, scene.scene_depth], self.lens_push(h, full))?;
        cx.end(picture);

        // 2. The spiral gather, at half size.
        cx.begin(blur);
        cx.draw(
            self.gather,
            &[picture.view(), scene.scene_depth],
            {
                let mut push = PostPush::for_target(
                    h,
                    [full.width as f32, full.height as f32, self.aperture_blades as f32, 0.0],
                    [self.near, self.far, self.highlight_boost],
                );
                push.tint[3] = self.highlight_threshold;
                push
            },
        )?;
        cx.end(blur);

        // 3. Sharp where in focus, blurred where not.
        cx.begin(dst);
        cx.draw(self.composite, &[src, blur.view(), scene.scene_depth], self.lens_push(full, full))?;
        cx.end(dst);
        Ok(())
    }

    fn properties(&self) -> Vec<Property> {
        vec![
            Property::float("Focus distance", 0.1, 200.0, 0.5, self.focus_distance),
            Property::float("F-stop", 0.7, 32.0, 0.1, self.f_stop),
            Property::float("Focal length (mm)", 10.0, 300.0, 1.0, self.focal_length_mm),
            Property::float("Sensor height (mm)", 5.0, 60.0, 1.0, self.sensor_height_mm),
            Property::int("Aperture blades", 0, 12, self.aperture_blades as i32),
            Property::float("Highlight boost", 0.0, 8.0, 0.1, self.highlight_boost),
            Property::float("Highlight threshold", 0.0, 8.0, 0.1, self.highlight_threshold),
        ]
    }

    fn set_property(&mut self, name: &str, value: PropertyValue) -> bool {
        match (name, value) {
            ("Focus distance", PropertyValue::Float(v)) => self.focus_distance = v,
            ("F-stop", PropertyValue::Float(v)) => self.f_stop = v,
            ("Focal length (mm)", PropertyValue::Float(v)) => self.focal_length_mm = v,
            ("Sensor height (mm)", PropertyValue::Float(v)) => self.sensor_height_mm = v,
            ("Aperture blades", PropertyValue::Int(v)) => self.aperture_blades = v.max(0) as u32,
            ("Highlight boost", PropertyValue::Float(v)) => self.highlight_boost = v,
            ("Highlight threshold", PropertyValue::Float(v)) => self.highlight_threshold = v,
            _ => return false,
        }
        true
    }

    fn destroy(&mut self, gfx: &Graphics) {
        let device = gfx.device();
        unsafe {
            device.destroy_pipeline(self.prefilter, None);
            device.destroy_pipeline(self.gather, None);
            device.destroy_pipeline(self.composite, None);
        }
        for mut frame in self.targets.drain(..) {
            for image in &mut frame {
                image.destroy(gfx);
            }
        }
    }
}
