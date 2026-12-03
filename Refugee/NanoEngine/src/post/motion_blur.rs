//! Per-pixel motion blur, from the scene's velocity (the motion pass, see `render3d::motion`).
//!
//! Three passes: each 16x16 tile takes its fastest velocity, each tile then takes the fastest of
//! the tiles around it (so a pixel's blur reaches past its own tile), and the picture is gathered
//! along the motion of each pixel, weighted by depth and by reach (see the gather shader). Nothing
//! carries over from earlier frames: each frame's blur comes from that frame alone.
//!
//! Only enable it in a frame whose scene the motion pass drew (`Renderer3d::draw_motion`): the
//! velocity is otherwise stale.

use std::any::Any;

use ash::vk;

use super::{HDR_FORMAT, PostBase, PostContext, PostImage, PostProcess, PostPush, PostSetup, Result, SceneInputs, VELOCITY_FORMAT};
use crate::Graphics;
use crate::properties::{Property, PropertyValue};

const TILE_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_tile_max.frag.spv");
const NEIGHBOUR_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_neighbor_max.frag.spv");
const BLUR_FRAG_SPV: &[u8] = include_bytes!("../../shaders/post_motion_blur.frag.spv");

/// The tile size in pixels. It must match `TILE` in the shaders.
const TILE: u32 = 16;
/// The length of a film frame: the shutter's exposure is a fraction of it (24 frames a second).
const FILM_FRAME_SECONDS: f32 = 1.0 / 24.0;

/// The motion blur. The blur is the motion over a film exposure: `shutter` is the fraction of a
/// 24 fps film frame the shutter is open (0.5 is the 180 degrees of film: 1/48 s), so the look is
/// the same at any frame rate. `frame_seconds` is the time the last frame took, which the app sets
/// each frame (the motion of a frame is scaled to that exposure). Its settings are public.
pub struct MotionBlur {
    base: PostBase,
    pub shutter: f32,
    pub frame_seconds: f32,
    /// The camera's near and far planes, so depths are compared in scene units (set them to the
    /// camera's own; the defaults suit the lab's cameras).
    pub near: f32,
    pub far: f32,
    tile_pipeline: vk::Pipeline,
    neighbour_pipeline: vk::Pipeline,
    blur_pipeline: vk::Pipeline,
    /// Per frame: the tile velocities, the row maxima, and the neighbourhood velocities.
    targets: Vec<[PostImage; 3]>,
}

impl MotionBlur {
    /// Motion blur, switched on or off with `enabled`.
    pub fn new(setup: &PostSetup, enabled: bool) -> Result<Self> {
        Ok(Self {
            base: PostBase::new("Motion blur", enabled),
            shutter: 0.5,
            frame_seconds: 1.0 / 60.0,
            near: 0.1,
            far: 500.0,
            tile_pipeline: setup.pipeline(TILE_FRAG_SPV, VELOCITY_FORMAT)?,
            neighbour_pipeline: setup.pipeline(NEIGHBOUR_FRAG_SPV, VELOCITY_FORMAT)?,
            blur_pipeline: setup.pipeline(BLUR_FRAG_SPV, HDR_FORMAT)?,
            targets: Vec::new(),
        })
    }
}

/// The number of tiles that cover `extent`.
fn tiles(extent: vk::Extent2D) -> vk::Extent2D {
    vk::Extent2D { width: extent.width.div_ceil(TILE).max(1), height: extent.height.div_ceil(TILE).max(1) }
}

impl PostProcess for MotionBlur {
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
        let t = tiles(extent);
        for _ in 0..crate::renderer::FRAMES_IN_FLIGHT {
            self.targets.push([
                PostImage::new(gfx, t, VELOCITY_FORMAT, "motion tiles")?,
                PostImage::new(gfx, t, VELOCITY_FORMAT, "motion row maxima")?,
                PostImage::new(gfx, t, VELOCITY_FORMAT, "motion neighbourhoods")?,
            ]);
        }
        Ok(())
    }

    fn record(&mut self, cx: &PostContext, src: vk::ImageView, dst: &PostImage, frame: usize, scene: &SceneInputs) -> Result<()> {
        let [tile, row, neighbour] = &self.targets[frame];
        let full = dst.extent();
        let full_px = [full.width as f32, full.height as f32, 0.0, 0.0];
        // The exposure over this frame's own time: how much a frame's motion is stretched.
        let exposure_scale = self.shutter * FILM_FRAME_SECONDS / self.frame_seconds.max(1e-4);
        // MB_DEBUG=1 shows the blur as colour (for finding flicker); off otherwise.
        let debug = if std::env::var("MB_DEBUG").is_ok() { 1.0 } else { 0.0 };

        // 1. The fastest velocity in each tile.
        cx.begin(tile);
        cx.draw(self.tile_pipeline, &[scene.velocity], PostPush::for_target(tile.extent(), full_px, [0.0; 3]))?;
        cx.end(tile);

        // 2. The fastest velocity among the tiles around each tile: across, then down (the maximum
        // over a square is the maximum of its rows' maxima).
        let across = [full_px[0], full_px[1], 1.0, 0.0];
        let down = [full_px[0], full_px[1], 0.0, 1.0];
        cx.begin(row);
        cx.draw(self.neighbour_pipeline, &[tile.view()], PostPush::for_target(row.extent(), across, [0.0; 3]))?;
        cx.end(row);
        cx.begin(neighbour);
        cx.draw(self.neighbour_pipeline, &[row.view()], PostPush::for_target(neighbour.extent(), down, [0.0; 3]))?;
        cx.end(neighbour);

        // 3. The gather, into the destination.
        cx.begin(dst);
        cx.draw(
            self.blur_pipeline,
            &[src, scene.velocity, neighbour.view(), scene.depth],
            PostPush::for_target(full, [exposure_scale, full.width as f32, full.height as f32, debug], [self.near, self.far, 0.0]),
        )?;
        cx.end(dst);
        Ok(())
    }

    fn properties(&self) -> Vec<Property> {
        vec![
            Property::float("Shutter", 0.0, 2.0, 0.05, self.shutter),
            Property::float("Near", 0.01, 5.0, 0.01, self.near),
            Property::float("Far", 10.0, 2000.0, 10.0, self.far),
        ]
    }

    fn set_property(&mut self, name: &str, value: PropertyValue) -> bool {
        match (name, value) {
            ("Shutter", PropertyValue::Float(v)) => self.shutter = v,
            ("Near", PropertyValue::Float(v)) => self.near = v,
            ("Far", PropertyValue::Float(v)) => self.far = v,
            _ => return false,
        }
        true
    }

    fn destroy(&mut self, gfx: &Graphics) {
        let device = gfx.device();
        unsafe {
            device.destroy_pipeline(self.tile_pipeline, None);
            device.destroy_pipeline(self.neighbour_pipeline, None);
            device.destroy_pipeline(self.blur_pipeline, None);
        }
        for mut frame in self.targets.drain(..) {
            for image in &mut frame {
                image.destroy(gfx);
            }
        }
    }
}
