//! The deferred renderer. Each frame, every mesh is drawn once into a G-buffer (base colour, normal
//! and material), then the lighting is a full-screen pass per light that reads the G-buffer. So the
//! mesh work does not grow with the number of lights; the lights cost per pixel.
//!
//! The forward renderer (the default) is untouched. Switch with [`Renderer3d::set_deferred`].
//!
//! Frame order with the deferred renderer:
//! 1. [`Renderer3d::render_gbuffer`] (pre-render): the scene's meshes into the G-buffer.
//! 2. The draw pass: the scene's own passes (ambient, then one per light) become full-screen
//!    passes ([`Frame3d`] does this when the renderer is deferred), then the sky.

use super::alpha_mask_push;
use super::*;
use crate::scene::CameraComponent;

/// Format of each G-buffer target: floats, so normals and material values keep their precision.
pub(super) const GBUFFER_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// An image the G-buffer renders into (and then reads).
pub(super) struct Target {
    image: vk::Image,
    view: vk::ImageView,
    allocation: Option<Allocation>,
}

/// One frame's G-buffer: the four material targets (albedo, normal, material, emission) and the
/// depth they were drawn with, and the descriptor set that reads them.
pub(super) struct GBuffer {
    extent: vk::Extent2D,
    albedo: Target,
    normal: Target,
    material: Target,
    emissive: Target,
    depth: Target,
    pub(super) set: vk::DescriptorSet,
}

/// Creates an image for one G-buffer target: rendered into, then sampled.
fn create_target(gfx: &Graphics, extent: vk::Extent2D, format: vk::Format, depth: bool) -> Result<Target> {
    let device = gfx.device();
    let usage = if depth {
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED
    } else {
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED
    };
    let image = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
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
    let allocation = gfx.allocate("g-buffer target", reqs, MemoryLocation::GpuOnly, false)?;
    unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset())? };
    let aspect = if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }),
            None,
        )?
    };
    Ok(Target { image, view, allocation: Some(allocation) })
}

fn destroy_target(gfx: &Graphics, target: &mut Target) {
    let device = gfx.device();
    unsafe {
        device.destroy_image_view(target.view, None);
        device.destroy_image(target.image, None);
    }
    if let Some(allocation) = target.allocation.take() {
        gfx.free(allocation);
    }
}

/// Records a layout change for each image in one barrier. `stages` and `access` are the
/// dependency on each side: (source, destination).
#[allow(clippy::too_many_arguments)]
unsafe fn transition(
    device: &Device,
    cmd: vk::CommandBuffer,
    images: &[(vk::Image, vk::ImageAspectFlags)],
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    (src_stage, src_access): (vk::PipelineStageFlags2, vk::AccessFlags2),
    (dst_stage, dst_access): (vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let barriers: Vec<vk::ImageMemoryBarrier2> = images
        .iter()
        .map(|&(image, aspect)| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)
                .old_layout(old_layout)
                .new_layout(new_layout)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 })
        })
        .collect();
    let dependency = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
}

impl Renderer3d {
    /// Switches between the deferred renderer and the forward one (the default).
    pub fn set_deferred(&mut self, on: bool) {
        self.deferred = on;
    }

    /// Whether the deferred renderer is in use.
    pub fn deferred(&self) -> bool {
        self.deferred
    }

    /// Draws the scene's surfaces into this frame's G-buffer. Call from `on_pre_render`, before the
    /// draw pass, with the same scene and aspect ratio that the draw pass uses. Does nothing when
    /// the renderer is not deferred.
    pub fn render_gbuffer(&mut self, frame: &PreFrame, scene: &SceneGraph, aspect: f32) -> Result<()> {
        let _p = crate::profile::both(frame.cmd, if self.deferred { "G-buffer" } else { "forward culling plan" });
        // The forward renderer culls on the GPU too: its plan is made here, and drawn by its passes
        // (FORWARD_GPU_CULL=0 turns that off).
        self.forward_plan = None;
        if !self.deferred {
            if forward_gpu_culling_enabled() {
                self.prepare_forward_plan(frame, scene, aspect)?;
            }
            return Ok(());
        }
        let index = frame.frame_index;
        let extent = frame.extent;
        let gfx = self.gfx.clone();
        let device = gfx.device();

        // (Re)create this frame's targets when the size changed.
        let fits = self.gbuffers.get(index).and_then(|g| g.as_ref()).is_some_and(|g| g.extent == extent);
        if !fits {
            self.destroy_gbuffer_slot(index);
            let gbuffer = self.create_gbuffer(&gfx, extent)?;
            self.gbuffers[index] = Some(gbuffer);
        }
        let gbuffer = self.gbuffers[index].as_ref().expect("created above");
        let colors = [gbuffer.albedo.image, gbuffer.normal.image, gbuffer.material.image, gbuffer.emissive.image];
        let (albedo_view, normal_view, material_view, emissive_view) = (gbuffer.albedo.view, gbuffer.normal.view, gbuffer.material.view, gbuffer.emissive.view);
        let (depth_image, depth_view) = (gbuffer.depth.image, gbuffer.depth.view);
        let cmd = frame.cmd;

        // The camera, and the scene's meshes as one flat list. The static meshes are culled on the
        // GPU and recorded here, before the pass opens (compute work cannot run inside it).
        let Some((view, projection)) = scene
            .active_camera()
            .and_then(|id| scene.get(id))
            .and_then(|node| node.camera().map(|camera| (CameraComponent::view_matrix(&node.world()), camera.projection_matrix(aspect))))
        else {
            eprintln!("[render3d] the scene has no camera");
            return Ok(());
        };
        self.skin_drawn = false;
        // The camera nudged by the temporal anti-aliasing's jitter (the lit pass reads the G-buffer back with the same camera).
        let projection = self.jittered(projection, extent);
        let view_proj = projection * view;
        let mut list = DrawList::default();
        {
            let _p = crate::profile::scope("draw list");
            scene.draw_meshes(&mut list);
        }
        let plan = {
            let _p = crate::profile::scope("cull plan");
            self.plan_static_draws(cmd, index, &list.items, view_proj)?
        };
        // The motion pass draws the same culled instances, when it comes after this in the frame.
        self.motion_plan = Some((self.gfx.frame_serial(), plan.clone()));

        let color_images: Vec<(vk::Image, vk::ImageAspectFlags)> = colors.iter().map(|&i| (i, vk::ImageAspectFlags::COLOR)).collect();
        let depth_images = [(depth_image, vk::ImageAspectFlags::DEPTH)];
        unsafe {
            transition(
                &device,
                cmd,
                &color_images,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
            );
            transition(
                &device,
                cmd,
                &depth_images,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                (
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                ),
            );

            let clear_black = vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } };
            let color_attachments = [albedo_view, normal_view, material_view, emissive_view].map(|view| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(clear_black)
            });
            let depth_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(depth_view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
            let rendering_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent })
                .layer_count(1)
                .color_attachments(&color_attachments)
                .depth_attachment(&depth_attachment);
            device.cmd_begin_rendering(cmd, &rendering_info);
            let viewport = vk::Viewport { x: 0.0, y: 0.0, width: extent.width as f32, height: extent.height as f32, min_depth: 0.0, max_depth: 1.0 };
            device.cmd_set_viewport(cmd, 0, &[viewport]);
            device.cmd_set_scissor(cmd, 0, &[vk::Rect2D { offset: vk::Offset2D::default(), extent }]);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.gbuffer_pipeline);
        }

        // The static meshes, culled and drawn indirectly; then the skinned ones, drawn directly.
        {
            let _p = crate::profile::scope("record draws");
            self.draw_static_plan(cmd, &plan, view_proj)?;
        }
        for item in &list.skinned {
            if let Err(e) = self.draw_gbuffer(cmd, index, &item.instance.skinned.mesh, item.world, Some(&*item.instance), view_proj) {
                eprintln!("[render3d] could not draw '{}' into the G-buffer: {e}", item.instance.skinned.name);
            }
        }

        unsafe {
            device.cmd_end_rendering(cmd);
            // The lighting passes read the targets next.
            transition(
                &device,
                cmd,
                &color_images,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
            );
            transition(
                &device,
                cmd,
                &depth_images,
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                (vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
            );
        }
        if self.skin_drawn {
            // The post chain scatters the light under the skin (post/skin_scatter.rs).
            let p = projection.to_cols_array_2d();
            gfx.mark_skin(crate::renderer::SkinFrame { albedo: albedo_view, material: material_view, projection: [p[1][1].abs() * 0.5, p[2][2], p[3][2]] });
        }
        Ok(())
    }

    /// The G-buffer's descriptor set for frame `frame`, if one was drawn.
    pub(super) fn gbuffer_set(&self, frame: usize) -> Option<vk::DescriptorSet> {
        self.gbuffers.get(frame).and_then(|g| g.as_ref()).map(|g| g.set)
    }

    /// Draws one mesh (or one skinned instance's mesh) into the G-buffer, with its material.
    fn draw_gbuffer(&mut self, cmd: vk::CommandBuffer, frame: usize, mesh: &Rc<Mesh>, world: Mat4, skin: Option<&SkinInstance>, view_proj: Mat4) -> Result<()> {
        let (vertices, indices, submeshes) = self.buffers(mesh, skin, frame)?;
        let device = self.gfx.device().clone();
        let push = PushData {
            model: world.to_cols_array(),
            view_proj: view_proj.to_cols_array(),
            camera: [0.0; 4],
            light: [0.0; 4],
            light_color: [0.0; 4],
            params: [0.0; 4],
            shadow: [0.0; 4],
            cascade_mid: [0.0; 4],
            cascade_far: [0.0; 4],
            material: [0.0; 4],
        };
        unsafe {
            device.cmd_bind_vertex_buffers(cmd, 0, &[vertices], &[0]);
            device.cmd_bind_index_buffer(cmd, indices, 0, vk::IndexType::UINT32);
        }
        for (first, count, material) in submeshes {
            self.skin_drawn |= material.skin;
            let set = self.material_set(&material)?;
            let sets = [set, self.default_env_set, self.default_shadow_set];
            let mut push = push;
            push.material = alpha_mask_push(material.alpha_mask);
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.gbuffer_pipeline);
                device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_layout, 0, &sets, &[]);
                device.cmd_push_constants(cmd, self.pipeline_layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, push_bytes(&push));
                device.cmd_draw_indexed(cmd, count, 1, first, 0, 0);
            }
        }
        Ok(())
    }

    /// Creates one frame's G-buffer: its targets, and the descriptor set that reads them.
    fn create_gbuffer(&mut self, gfx: &Graphics, extent: vk::Extent2D) -> Result<GBuffer> {
        let albedo = create_target(gfx, extent, GBUFFER_FORMAT, false)?;
        let normal = create_target(gfx, extent, GBUFFER_FORMAT, false)?;
        let material = create_target(gfx, extent, GBUFFER_FORMAT, false)?;
        let emissive = create_target(gfx, extent, GBUFFER_FORMAT, false)?;
        let depth = create_target(gfx, extent, DEPTH_FORMAT, true)?;
        let layouts = [self.gbuffer_layout];
        let set = unsafe {
            self.gfx.device().allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&layouts))?[0]
        };
        let views = [albedo.view, normal.view, material.view, depth.view, emissive.view];
        let infos: Vec<[vk::DescriptorImageInfo; 1]> = views
            .iter()
            .map(|&view| {
                [vk::DescriptorImageInfo::default()
                    .sampler(self.gbuffer_sampler)
                    .image_view(view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(info)
            })
            .collect();
        unsafe { self.gfx.device().update_descriptor_sets(&writes, &[]) };
        Ok(GBuffer { extent, albedo, normal, material, emissive, depth, set })
    }

    /// Frees a frame's G-buffer, if it has one.
    fn destroy_gbuffer_slot(&mut self, index: usize) {
        let Some(slot) = self.gbuffers.get_mut(index) else { return };
        if let Some(mut gbuffer) = slot.take() {
            let gfx = self.gfx.clone();
            unsafe { gfx.device().free_descriptor_sets(self.pool, &[gbuffer.set]).ok() };
            for target in [&mut gbuffer.albedo, &mut gbuffer.normal, &mut gbuffer.material, &mut gbuffer.emissive, &mut gbuffer.depth] {
                destroy_target(&gfx, target);
            }
        }
    }

    /// Frees every frame's G-buffer. Call before the descriptor pool is destroyed.
    pub(super) fn destroy_gbuffers(&mut self) {
        for index in 0..self.gbuffers.len() {
            self.destroy_gbuffer_slot(index);
        }
    }
}

/// The G-buffer pass: the surfaces' materials into the three targets, depth tested and written.
pub(super) fn make_gbuffer_pipeline(device: &Device, layout: vk::PipelineLayout, vert: vk::ShaderModule, frag: vk::ShaderModule) -> Result<vk::Pipeline> {
    let colors = [GBUFFER_FORMAT; 4];
    build_pipeline_targets(device, layout, vert, Some(frag), true, &colors, Some((vk::CompareOp::LESS, true)), false, vk::SampleCountFlags::TYPE_1)
}

/// A lighting pass over the whole screen (no mesh). The ambient pass (`light` false) writes the
/// depth the sky tests against, as the surfaces it lit would have. A light pass (`light` true)
/// adds its light to the frame and tests nothing: the depth is already there.
pub(super) fn make_deferred_pipeline(
    device: &Device,
    layout: vk::PipelineLayout,
    color: vk::Format,
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
    light: bool,
) -> Result<vk::Pipeline> {
    let (depth, additive) = if light { ((vk::CompareOp::ALWAYS, false), true) } else { ((vk::CompareOp::ALWAYS, true), false) };
    build_pipeline_targets(device, layout, vert, Some(frag), false, &[color], Some(depth), additive, vk::SampleCountFlags::TYPE_1)
}

/// Whether the forward renderer culls its static meshes on the GPU. On by default.
fn forward_gpu_culling_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("FORWARD_GPU_CULL").map_or(true, |v| v != "0"))
}
