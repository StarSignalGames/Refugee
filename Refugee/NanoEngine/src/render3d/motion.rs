//! The motion pass: each mesh's screen-space motion, this frame against last, camera included,
//! into a velocity target for the motion blur (see `post::motion_blur`). The meshes are drawn
//! again here with their own depth, so each pixel holds the motion of the nearest surface. The
//! pixels no mesh covers get the camera's motion alone.
//!
//! Limits: a skinned mesh's previous pose is not kept, so only its object motion counts.

use super::*;
use crate::post::{MotionTargets, to_attachment, to_sampled};
use crate::scene::{Pass, RenderSink, SceneGraph};

const VELOCITY_VERT_SPV: &[u8] = include_bytes!("../../shaders/velocity.vert.spv");
const VELOCITY_FRAG_SPV: &[u8] = include_bytes!("../../shaders/velocity.frag.spv");
const BACKGROUND_VERT_SPV: &[u8] = include_bytes!("../../shaders/motion_background.vert.spv");
const BACKGROUND_FRAG_SPV: &[u8] = include_bytes!("../../shaders/motion_background.frag.spv");

/// What is pushed to the motion shaders: the mesh's clip transform now, and last frame; the model's transform (for the normal); and the
/// material's roughness and metallic factors (x, y). The background pass uses the first two only.
#[repr(C)]
#[derive(Clone, Copy)]
struct MotionPush {
    now: [f32; 16],
    prev: [f32; 16],
    model: [f32; 16],
    material: [f32; 4],
}

/// The motion pass's pipelines: meshes, and the background (the camera's motion).
pub(super) struct MotionPipelines {
    layout: vk::PipelineLayout,
    mesh: vk::Pipeline,
    background: vk::Pipeline,
}

impl MotionPipelines {
    pub(super) fn new(device: &Device) -> Result<Self> {
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(std::mem::size_of::<MotionPush>() as u32)];
        let layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_ranges), None)?
        };
        let vert = create_shader(device, VELOCITY_VERT_SPV)?;
        let frag = create_shader(device, VELOCITY_FRAG_SPV)?;
        let mesh = build_pipeline_targets(
            device,
            layout,
            vert,
            Some(frag),
            true,
            &[crate::post::VELOCITY_FORMAT, crate::post::SURFACE_FORMAT],
            Some((vk::CompareOp::LESS, true)),
            false,
            vk::SampleCountFlags::TYPE_1,
        )?;
        let bg_vert = create_shader(device, BACKGROUND_VERT_SPV)?;
        let bg_frag = create_shader(device, BACKGROUND_FRAG_SPV)?;
        // Drawn at the far plane, after the meshes: only where no mesh is (the depth is 1 there).
        let background = build_pipeline_targets(
            device,
            layout,
            bg_vert,
            Some(bg_frag),
            false,
            &[crate::post::VELOCITY_FORMAT, crate::post::SURFACE_FORMAT],
            Some((vk::CompareOp::LESS_OR_EQUAL, false)),
            false,
            vk::SampleCountFlags::TYPE_1,
        )?;
        unsafe {
            for module in [vert, frag, bg_vert, bg_frag] {
                device.destroy_shader_module(module, None);
            }
        }
        Ok(Self { layout, mesh, background })
    }

    pub(super) fn destroy(&mut self, device: &Device) {
        unsafe {
            device.destroy_pipeline(self.mesh, None);
            device.destroy_pipeline(self.background, None);
            device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Records the meshes of the motion pass, from the scene's camera.
struct MotionSink<'a> {
    renderer: &'a mut Renderer3d,
    cmd: vk::CommandBuffer,
    frame: usize,
    view_proj: Mat4,
    inverse_view_proj: Mat4,
    prev_view_proj: Mat4,
    prior: Mat4,
}

impl MotionSink<'_> {
    fn draw(&mut self, mesh: &Rc<Mesh>, world: Mat4, skin: Option<&SkinInstance>) -> Result<()> {
        let (vertices, indices, submeshes) = self.renderer.buffers(mesh, skin, self.frame)?;
        let gfx = self.renderer.gfx.clone();
        let device = gfx.device();
        let mut push = MotionPush {
            now: (self.view_proj * world).to_cols_array(),
            prev: (self.prev_view_proj * self.prior).to_cols_array(),
            model: world.to_cols_array(),
            material: [1.0, 0.0, 0.0, 0.0],
        };
        unsafe {
            device.cmd_bind_vertex_buffers(self.cmd, 0, &[vertices], &[0]);
            device.cmd_bind_index_buffer(self.cmd, indices, 0, vk::IndexType::UINT32);
            device.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::GRAPHICS, self.renderer.motion.mesh);
            for (first, count, material) in submeshes {
                // Each material's roughness and metallic (the factors that scale its maps, or stand in for them).
                push.material = [material.factors.roughness, material.factors.metallic, 0.0, 0.0];
                device.cmd_push_constants(
                    self.cmd,
                    self.renderer.motion.layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    push_bytes_motion(&push),
                );
                device.cmd_draw_indexed(self.cmd, count, 1, first, 0, 0);
            }
        }
        Ok(())
    }

    /// The camera's motion for the pixels no mesh covers.
    fn draw_background(&mut self) {
        let gfx = self.renderer.gfx.clone();
        let device = gfx.device();
        let push = MotionPush {
            now: self.inverse_view_proj.to_cols_array(),
            prev: self.prev_view_proj.to_cols_array(),
            model: [0.0; 16],
            material: [0.0; 4],
        };
        unsafe {
            device.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::GRAPHICS, self.renderer.motion.background);
            device.cmd_push_constants(
                self.cmd,
                self.renderer.motion.layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                push_bytes_motion(&push),
            );
            device.cmd_draw(self.cmd, 3, 1, 0, 0);
        }
    }
}

fn push_bytes_motion(push: &MotionPush) -> &[u8] {
    unsafe { std::slice::from_raw_parts(push as *const MotionPush as *const u8, std::mem::size_of::<MotionPush>()) }
}

impl RenderSink for MotionSink<'_> {
    fn set_camera(&mut self, view: Mat4, projection: Mat4) {
        self.view_proj = projection * view;
        self.inverse_view_proj = self.view_proj.inverse();
        // The first frame has no last camera: its camera did not move.
        self.prev_view_proj = self.renderer.prev_view_proj.unwrap_or(self.view_proj);
    }

    fn begin_pass(&mut self, _pass: Pass) {}

    fn draw_mesh(&mut self, mesh: &Rc<Mesh>, world: Mat4) {
        if let Err(e) = self.draw(mesh, world, None) {
            eprintln!("[render3d] could not draw '{}' into the motion pass: {e}", mesh.name);
        }
    }

    fn draw_skinned(&mut self, instance: &Rc<SkinInstance>, world: Mat4) {
        if let Err(e) = self.draw(&instance.skinned.mesh, world, Some(instance)) {
            eprintln!("[render3d] could not draw '{}' into the motion pass: {e}", instance.skinned.name);
        }
    }

    fn set_prior_world(&mut self, prior: Mat4) {
        self.prior = prior;
    }
}

/// Transition of the motion pass's depth image into a depth attachment.
unsafe fn depth_to_attachment(device: &Device, cmd: vk::CommandBuffer, image: vk::Image) {
    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::DEPTH, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
    let barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
        .src_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
        .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
        .image(image)
        .subresource_range(range)];
    unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers)) };
}

/// Transition of the motion pass's depth image from a depth attachment to a sampled image.
unsafe fn depth_to_sampled(device: &Device, cmd: vk::CommandBuffer, image: vk::Image) {
    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::DEPTH, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
    let barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
        .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
        .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image(image)
        .subresource_range(range)];
    unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers)) };
}

impl Renderer3d {
    /// Draws the scene's motion into this frame's velocity target (see the module docs). Call from
    /// `on_pre_render`, after the scene's `update`, every frame the motion blur is on. Starts from
    /// the camera that `scene` has now; the next frame's motion is measured against this one.
    pub fn draw_motion(&mut self, frame: &PreFrame, scene: &SceneGraph) -> Result<()> {
        let targets: MotionTargets = frame.motion;
        let gfx = self.gfx.clone();
        let device = gfx.device();
        let cmd = frame.cmd;
        let extent = targets.extent;
        let aspect = extent.width as f32 / extent.height.max(1) as f32;
        unsafe {
            to_attachment(device, cmd, targets.velocity);
            to_attachment(device, cmd, targets.surface);
            depth_to_attachment(device, cmd, targets.depth);
            let color = [
                vk::RenderingAttachmentInfo::default()
                    .image_view(targets.velocity_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } }),
                // No surface (roughness 1) where no mesh is drawn.
                vk::RenderingAttachmentInfo::default()
                    .image_view(targets.surface_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 1.0, 0.0] } }),
            ];
            let depth = vk::RenderingAttachmentInfo::default()
                .image_view(targets.depth_view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
            let info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent })
                .layer_count(1)
                .color_attachments(&color)
                .depth_attachment(&depth);
            device.cmd_begin_rendering(cmd, &info);
            let viewport = vk::Viewport { x: 0.0, y: 0.0, width: extent.width as f32, height: extent.height as f32, min_depth: 0.0, max_depth: 1.0 };
            let scissor = vk::Rect2D { offset: vk::Offset2D::default(), extent };
            device.cmd_set_viewport(cmd, 0, &[viewport]);
            device.cmd_set_scissor(cmd, 0, &[scissor]);
        }

        let (view_proj, _) = {
            let mut sink = MotionSink {
                renderer: self,
                cmd,
                frame: frame.frame_index,
                view_proj: Mat4::IDENTITY,
                inverse_view_proj: Mat4::IDENTITY,
                prev_view_proj: Mat4::IDENTITY,
                prior: Mat4::IDENTITY,
            };
            scene.render_motion(&mut sink, aspect);
            sink.draw_background();
            (sink.view_proj, sink.prev_view_proj)
        };
        unsafe {
            device.cmd_end_rendering(cmd);
            to_sampled(device, cmd, targets.velocity);
            to_sampled(device, cmd, targets.surface);
            depth_to_sampled(device, cmd, targets.depth);
        }
        self.prev_view_proj = Some(view_proj);
        Ok(())
    }
}
