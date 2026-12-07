//! Vulkan renderer (ash). All Vulkan code lives under this module.

mod context;
mod cubemap;
mod geometry;
mod graphics;
mod smartdraw;
mod swapchain;
mod texture;
mod yuv;

use ash::{Device, khr, vk};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;
use winit::window::Window;

use crate::Screenshot;
use crate::post::{SkinScattering, Bloom, Clouds, DepthOfField, GlobalIllumination, HDR_FORMAT, MotionBlur, PostStack, RayTracing, Ssr, Taa, Volumetrics};
use context::VulkanContext;
use swapchain::{COLOR_RANGE, Swapchain};

pub(crate) use graphics::SkinFrame;
pub use graphics::Graphics;
pub use smartdraw::{Color, DrawStats, Rect, SmartDraw};
pub use cubemap::TexCube;
pub use texture::Tex2D;
pub(crate) use yuv::{YuvColorSpace, YuvConversion, YuvTexture};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(crate) const FRAMES_IN_FLIGHT: usize = 2;

/// Format of the depth buffer every frame renders into. The 2D pipelines declare it too (with
/// depth testing off), so one render pass serves both 2D and 3D drawing.
pub(crate) const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;

const DEPTH_RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::DEPTH,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

/// A depth image and its view, one per frame in flight.
struct DepthBuffer {
    image: vk::Image,
    view: vk::ImageView,
    allocation: Option<Allocation>,
}

/// Passed to the draw callback of [`Renderer::render`]: where to record draw commands.
pub(crate) struct FrameInfo {
    /// Command buffer, inside an active dynamic-rendering pass.
    pub cmd: vk::CommandBuffer,
    pub extent: vk::Extent2D,
    /// Index of the frame in flight (0..FRAMES_IN_FLIGHT).
    pub frame_index: usize,
}

/// This frame before its main render pass starts. Work recorded here (such as shadow maps)
/// lands in the same command buffer, ahead of the frame's drawing.
pub struct PreFrame {
    pub(crate) cmd: vk::CommandBuffer,
    pub(crate) extent: vk::Extent2D,
    pub(crate) frame_index: usize,
    pub(crate) gfx: Graphics,
    pub(crate) color_format: vk::Format,
    /// This frame's motion targets (the motion pass draws into them).
    pub(crate) motion: crate::post::MotionTargets,
}

impl PreFrame {
    /// Handle for creating GPU resources.
    pub fn graphics(&self) -> &Graphics {
        &self.gfx
    }

    /// Size of the frame in pixels.
    pub fn size(&self) -> (u32, u32) {
        (self.extent.width, self.extent.height)
    }
}

/// The two stages of a frame, passed to the callback given to [`Renderer::render`].
pub(crate) enum FrameStage<'a> {
    Pre(&'a PreFrame),
    /// The scene, drawn into the HDR target (before the post processes).
    Draw(FrameInfo),
    /// The UI, drawn on the finished picture on the screen.
    Overlay(FrameInfo),
}

#[derive(Clone, Copy)]
struct Frame {
    cmd: vk::CommandBuffer,
    image_available: vk::Semaphore,
    in_flight: vk::Fence,
}

pub struct Renderer {
    swapchain_loader: khr::swapchain::Device,
    swapchain: Swapchain,
    /// One per swapchain image, signalled when rendering to that image is done.
    render_finished: Vec<vk::Semaphore>,
    command_pool: vk::CommandPool,
    frames: Vec<Frame>,
    frame_index: usize,
    width: u32,
    height: u32,
    vsync: bool,
    needs_resize: bool,
    /// A screenshot of the next presented frame was asked for.
    capture_requested: bool,
    /// Host-visible buffer the frame is copied into, sized for the current swapchain.
    capture: Option<CaptureBuffer>,
    /// The finished screenshot, until `take_capture` collects it.
    captured: Option<Screenshot>,
    depth: Vec<DepthBuffer>,
    /// The post processes: the scene's HDR target, the effects, and the pass onto the screen.
    post: PostStack,
    // Declared last so it is dropped after everything above has been destroyed.
    ctx: VulkanContext,
}

struct CaptureBuffer {
    buffer: vk::Buffer,
    allocation: Option<gpu_allocator::vulkan::Allocation>,
    width: u32,
    height: u32,
}

impl Renderer {
    pub fn new(window: &Window, vsync: bool) -> Result<Self> {
        let ctx = VulkanContext::new(window)?;
        let size = window.inner_size();
        let swapchain_loader = khr::swapchain::Device::new(&ctx.instance, &ctx.device);
        let swapchain = Swapchain::create(
            &ctx,
            &swapchain_loader,
            size.width,
            size.height,
            vsync,
            vk::SwapchainKHR::null(),
        )?;
        let render_finished = create_semaphores(&ctx.device, swapchain.images.len())?;
        let swapchain_format = swapchain.format;
        let gfx = (*ctx.gpu).clone();
        // The profiler's timestamp queries (used only while it is on: see profile.rs).
        unsafe {
            let props = ctx.instance.get_physical_device_properties(ctx.physical_device);
            let families = ctx.instance.get_physical_device_queue_family_properties(ctx.physical_device);
            let bits = families.get(ctx.queue_family as usize).map_or(0, |f| f.timestamp_valid_bits);
            crate::profile::gpu_init(&ctx.device, props.limits.timestamp_period, bits, FRAMES_IN_FLIGHT);
        }
        let mut post = PostStack::new(&gfx, swapchain_format)?;
        // Bloom is there from the start, off: the scenes look the same until an app switches it on.
        // Light scattering under skin comes first, on the lit surfaces alone (it does nothing in frames with no skin).
        post.add(&gfx, SkinScattering::new)?;
        // The indirect light runs next: the later effects work on the picture with it in.
        post.add(&gfx, |setup| GlobalIllumination::new(setup, false))?;
        // Ray tracing runs over the picture with the indirect light in, and is on only when the scene
        // has ray traced nodes (and the GPU can ray trace).
        // The volumetric haze runs before ray tracing: it needs the rasterised depth, which the traced surfaces do not have
        // (they keep their own colour in the ray tracing composite, without haze in this version).
        post.add(&gfx, Volumetrics::new)?;
        // The sky's clouds, seen from the camera: after the haze (they carry their own aerial perspective). Off until `prepare`d.
        post.add(&gfx, Clouds::new)?;
        post.add(&gfx, RayTracing::new)?;
        // The screen-space reflections add what the picture holds to its shiny surfaces; before the temporal anti-aliasing, which
        // averages the noise of the rough ones. Off until switched on.
        post.add(&gfx, |setup| Ssr::new(setup, false))?;
        // The temporal anti-aliasing resolves the picture (the lit scene, the haze, the clouds, the ray traced surfaces) before the
        // effects that work on the finished image: depth of field, motion blur, bloom. Off until switched on.
        post.add(&gfx, |setup| Taa::new(setup, false))?;
        post.add(&gfx, |setup| DepthOfField::new(setup, false))?;
        post.add(&gfx, |setup| MotionBlur::new(setup, false))?;
        post.add(&gfx, |setup| Bloom::new(setup, false))?;

        let device = &ctx.device;
        let command_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                    .queue_family_index(ctx.queue_family),
                None,
            )?
        };
        let cmds = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(FRAMES_IN_FLIGHT as u32),
            )?
        };
        let frames = cmds
            .into_iter()
            .map(|cmd| -> Result<Frame> {
                unsafe {
                    Ok(Frame {
                        cmd,
                        image_available: device
                            .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?,
                        in_flight: device.create_fence(
                            &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                            None,
                        )?,
                    })
                }
            })
            .collect::<Result<Vec<_>>>()?;

        let mut renderer = Self {
            swapchain_loader,
            swapchain,
            render_finished,
            command_pool,
            frames,
            frame_index: 0,
            width: size.width,
            height: size.height,
            vsync,
            needs_resize: false,
            capture_requested: false,
            capture: None,
            captured: None,
            depth: Vec::new(),
            post,
            ctx,
        };
        renderer.depth = create_depth_buffers(&renderer.graphics(), renderer.swapchain.extent)?;
        let gfx = renderer.graphics();
        renderer.post.resize(&gfx, renderer.swapchain.extent)?;
        Ok(renderer)
    }

    /// Asks for a screenshot of the next frame that gets presented. Collect it with
    /// [`take_capture`](Self::take_capture) after that frame has been rendered.
    pub fn request_capture(&mut self) {
        self.capture_requested = true;
    }

    /// The screenshot asked for with `request_capture`, once the frame has been rendered.
    pub fn take_capture(&mut self) -> Option<Screenshot> {
        self.captured.take()
    }

    /// Makes sure the readback buffer fits the current swapchain images.
    fn prepare_capture(&mut self) -> Result<()> {
        let (width, height) = (self.swapchain.extent.width, self.swapchain.extent.height);
        if self.capture.as_ref().is_some_and(|c| (c.width, c.height) == (width, height)) {
            return Ok(());
        }
        self.free_capture_buffer();
        let gfx = (*self.ctx.gpu).clone();
        let device = gfx.device();
        let size = width as u64 * height as u64 * 4;
        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let allocation =
            gfx.allocate("screenshot readback", reqs, gpu_allocator::MemoryLocation::CpuToGpu, true)?;
        unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())? };
        self.capture = Some(CaptureBuffer { buffer, allocation: Some(allocation), width, height });
        Ok(())
    }

    fn free_capture_buffer(&mut self) {
        if let Some(mut c) = self.capture.take() {
            unsafe {
                let _ = self.ctx.device.device_wait_idle();
                self.ctx.device.destroy_buffer(c.buffer, None);
            }
            if let Some(a) = c.allocation.take() {
                self.ctx.gpu.free(a);
            }
        }
    }

    /// Reads the captured frame back once its commands have finished.
    fn read_capture(&mut self, frame_fence: vk::Fence) -> Result<()> {
        unsafe { self.ctx.device.wait_for_fences(&[frame_fence], true, u64::MAX)? };
        let capture = self.capture.as_ref().ok_or("no capture buffer")?;
        let allocation = capture.allocation.as_ref().ok_or("no capture memory")?;
        let bytes = allocation.mapped_slice().ok_or("capture memory is not host-visible")?;
        let len = capture.width as usize * capture.height as usize * 4;
        let bgra = matches!(
            self.swapchain.format,
            vk::Format::B8G8R8A8_SRGB | vk::Format::B8G8R8A8_UNORM
        );
        let mut shot = Screenshot::from_pixels(capture.width, capture.height, bytes[..len].to_vec(), bgra);
        // The swapchain is opaque: make the alpha channel say so.
        let _ = &mut shot;
        self.captured = Some(shot);
        Ok(())
    }

    /// Pixel format of the swapchain images (pipelines drawing to the screen must match).
    pub fn color_format(&self) -> vk::Format {
        self.swapchain.format
    }

    /// Pixel format of the scene (what the 3D and 2D pipelines of the scene pass must match).
    pub fn scene_format(&self) -> vk::Format {
        HDR_FORMAT
    }

    /// The post-process chain: add, change or switch its effects.
    pub fn post_stack(&mut self) -> &mut PostStack {
        &mut self.post
    }

    /// Handle for creating GPU resources such as [`Tex2D`].
    pub fn graphics(&self) -> Graphics {
        (*self.ctx.gpu).clone()
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if (width, height) == (self.width, self.height) {
            return;
        }
        self.width = width;
        self.height = height;
        self.needs_resize = true;
    }

    /// Records and presents one frame that clears the screen to `clear_color` (linear RGBA).
    /// `draw` is called while the frame is being recorded, to add draw commands.
    /// Returns `false` if no frame was presented (minimized or swapchain out of date).
    pub(crate) fn render(
        &mut self,
        clear_color: [f32; 4],
        mut hook: impl FnMut(FrameStage),
    ) -> Result<bool> {
        if self.width == 0 || self.height == 0 {
            return Ok(false); // minimized
        }
        if self.needs_resize {
            self.recreate_swapchain()?;
        }
        let capturing = self.capture_requested && self.swapchain.can_capture;
        if capturing {
            self.prepare_capture()?;
        } else if self.capture_requested {
            eprintln!("[renderer] this surface does not allow screenshots");
            self.capture_requested = false;
        }

        let frame = self.frames[self.frame_index];
        let device = &self.ctx.device;

        {
            // Time spent here is the CPU waiting for the GPU: the frame is GPU-bound.
            let _p = crate::profile::scope("wait for GPU");
            unsafe { device.wait_for_fences(&[frame.in_flight], true, u64::MAX)? };
        }

        let acquire_scope = crate::profile::scope("acquire image");
        let acquired = unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain.handle,
                u64::MAX,
                frame.image_available,
                vk::Fence::null(),
            )
        };
        let image_index = match acquired {
            Ok((index, suboptimal)) => {
                self.needs_resize |= suboptimal;
                index
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.needs_resize = true;
                return Ok(false);
            }
            Err(e) => return Err(e.into()),
        };
        drop(acquire_scope);
        let image = self.swapchain.images[image_index as usize];
        let view = self.swapchain.views[image_index as usize];
        let render_finished = self.render_finished[image_index as usize];
        let cmd = frame.cmd;

        unsafe {
            device.reset_fences(&[frame.in_flight])?;
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            crate::profile::gpu_frame_begin(cmd, self.frame_index);

            let pre = PreFrame {
                cmd,
                extent: self.swapchain.extent,
                frame_index: self.frame_index,
                gfx: self.graphics(),
                color_format: HDR_FORMAT,
                motion: self.post.motion_targets(self.frame_index),
            };
            {
                let _p = crate::profile::both(cmd, "pre-draw");
                hook(FrameStage::Pre(&pre));
            }

            image_barrier(
                device,
                cmd,
                image,
                (vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::NONE),
                (
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                ),
            );

            let depth = &self.depth[self.frame_index];
            depth_barrier(device, cmd, depth.image);
            // The scene is drawn into the HDR target, not straight onto the screen.
            let scene_view = self.post.begin_scene(device, cmd, self.frame_index);

            let color_attachments = [vk::RenderingAttachmentInfo::default()
                .image_view(scene_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue { float32: clear_color },
                })];
            let depth_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(depth.view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 },
                });
            let rendering_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: self.swapchain.extent,
                })
                .layer_count(1)
                .color_attachments(&color_attachments)
                .depth_attachment(&depth_attachment);
            let draw_scope = crate::profile::both(cmd, "scene draw");
            device.cmd_begin_rendering(cmd, &rendering_info);
            hook(FrameStage::Draw(FrameInfo {
                cmd,
                extent: self.swapchain.extent,
                frame_index: self.frame_index,
            }));
            device.cmd_end_rendering(cmd);
            drop(draw_scope);
            // The scene's depth, for the post processes that read it (depth of field).
            depth_to_read(device, cmd, depth.image);

            // The post processes take the scene to the screen; then the overlay (the UI) is drawn on top.
            let gfx = (*self.ctx.gpu).clone();
            let depth_view = depth.view;
            {
                let _p = crate::profile::both(cmd, "post processing");
                self.post.run(&gfx, cmd, self.frame_index, view, depth_view)?;
            }
            image_barrier(
                device,
                cmd,
                image,
                (vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                (
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_READ,
                ),
            );
            let overlay_attachments = [vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let overlay_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: self.swapchain.extent })
                .layer_count(1)
                .color_attachments(&overlay_attachments);
            let overlay_scope = crate::profile::both(cmd, "overlay");
            device.cmd_begin_rendering(cmd, &overlay_info);
            hook(FrameStage::Overlay(FrameInfo {
                cmd,
                extent: self.swapchain.extent,
                frame_index: self.frame_index,
            }));
            device.cmd_end_rendering(cmd);
            drop(overlay_scope);

            if capturing {
                // Copy the finished picture into the readback buffer on its way to the screen.
                let buffer = self.capture.as_ref().expect("prepared above").buffer;
                image_barrier(
                    device,
                    cmd,
                    image,
                    (vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
                    (
                        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    ),
                    (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_READ),
                );
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: self.swapchain.extent.width,
                        height: self.swapchain.extent.height,
                        depth: 1,
                    });
                device.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer,
                    &[region],
                );
                image_barrier(
                    device,
                    cmd,
                    image,
                    (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR),
                    (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_READ),
                    (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                );
            } else {
                image_barrier(
                    device,
                    cmd,
                    image,
                    (vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR),
                    (
                        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    ),
                    (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                );
            }
            crate::profile::gpu_frame_end(cmd);
            device.end_command_buffer(cmd)?;
            let _submit_scope = crate::profile::scope("submit + present");

            let waits = [vk::SemaphoreSubmitInfo::default()
                .semaphore(frame.image_available)
                .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
            let signals = [vk::SemaphoreSubmitInfo::default()
                .semaphore(render_finished)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submit = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&waits)
                .command_buffer_infos(&cmd_infos)
                .signal_semaphore_infos(&signals);
            device.queue_submit2(self.ctx.queue, &[submit], frame.in_flight)?;

            let wait_semaphores = [render_finished];
            let swapchains = [self.swapchain.handle];
            let indices = [image_index];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&wait_semaphores)
                .swapchains(&swapchains)
                .image_indices(&indices);
            match self.swapchain_loader.queue_present(self.ctx.queue, &present) {
                Ok(false) => {}
                Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.needs_resize = true,
                Err(e) => return Err(e.into()),
            }
        }

        if capturing {
            self.capture_requested = false;
            self.read_capture(frame.in_flight)?;
        }

        self.frame_index = (self.frame_index + 1) % FRAMES_IN_FLIGHT;
        self.ctx.gpu.end_frame();
        Ok(true)
    }

    fn recreate_swapchain(&mut self) -> Result<()> {
        let device = &self.ctx.device;
        unsafe { device.device_wait_idle()? };

        let new = Swapchain::create(
            &self.ctx,
            &self.swapchain_loader,
            self.width,
            self.height,
            self.vsync,
            self.swapchain.handle,
        )?;
        let old = std::mem::replace(&mut self.swapchain, new);
        old.destroy(device, &self.swapchain_loader);

        destroy_semaphores(device, &self.render_finished);
        self.render_finished = create_semaphores(device, self.swapchain.images.len())?;

        // The depth buffers match the old size: replace them too.
        let old_depth = std::mem::take(&mut self.depth);
        destroy_depth_buffers(&self.graphics(), old_depth);
        self.depth = create_depth_buffers(&self.graphics(), self.swapchain.extent)?;
        let gfx = self.graphics();
        self.post.resize(&gfx, self.swapchain.extent)?;
        self.needs_resize = false;
        Ok(())
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        let device = &self.ctx.device;
        unsafe {
            let _ = device.device_wait_idle();
            crate::profile::gpu_shutdown();
            for f in &self.frames {
                device.destroy_semaphore(f.image_available, None);
                device.destroy_fence(f.in_flight, None);
            }
            destroy_semaphores(device, &self.render_finished);
            device.destroy_command_pool(self.command_pool, None);
        }
        self.free_capture_buffer();
        let depth = std::mem::take(&mut self.depth);
        destroy_depth_buffers(&self.graphics(), depth);
        let gfx = self.graphics();
        self.post.destroy(&gfx);
        let device = &self.ctx.device;
        self.swapchain.destroy(device, &self.swapchain_loader);
        // `ctx` drops after this, destroying the device, surface and instance.
    }
}

/// One depth buffer per frame in flight, sized to the swapchain.
fn create_depth_buffers(gfx: &Graphics, extent: vk::Extent2D) -> Result<Vec<DepthBuffer>> {
    (0..FRAMES_IN_FLIGHT).map(|_| create_depth_buffer(gfx, extent)).collect()
}

fn create_depth_buffer(gfx: &Graphics, extent: vk::Extent2D) -> Result<DepthBuffer> {
    let device = gfx.device();
    let image = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(DEPTH_FORMAT)
                .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )?
    };
    let reqs = unsafe { device.get_image_memory_requirements(image) };
    let allocation = gfx.allocate("depth buffer", reqs, MemoryLocation::GpuOnly, false)?;
    unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset())? };
    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(DEPTH_FORMAT)
                .subresource_range(DEPTH_RANGE),
            None,
        )?
    };
    Ok(DepthBuffer { image, view, allocation: Some(allocation) })
}

fn destroy_depth_buffers(gfx: &Graphics, buffers: Vec<DepthBuffer>) {
    let device = gfx.device();
    for mut buffer in buffers {
        unsafe {
            device.destroy_image_view(buffer.view, None);
            device.destroy_image(buffer.image, None);
        }
        if let Some(allocation) = buffer.allocation.take() {
            gfx.free(allocation);
        }
    }
}

/// Takes the depth image from its previous frame's contents to a writable attachment.
unsafe fn depth_barrier(device: &Device, cmd: vk::CommandBuffer, image: vk::Image) {
    let barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::NONE)
        .src_access_mask(vk::AccessFlags2::NONE)
        .dst_stage_mask(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
        .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
        .image(image)
        .subresource_range(DEPTH_RANGE)];
    let dependency = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
}

/// Takes the scene's depth from the depth attachment it was drawn to, to an image the post
/// processes sample.
unsafe fn depth_to_read(device: &Device, cmd: vk::CommandBuffer, image: vk::Image) {
    let barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
        .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
        .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image(image)
        .subresource_range(DEPTH_RANGE)];
    let dependency = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
}

fn create_semaphores(device: &Device, count: usize) -> Result<Vec<vk::Semaphore>> {
    (0..count)
        .map(|_| unsafe { Ok(device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?) })
        .collect()
}

fn destroy_semaphores(device: &Device, semaphores: &[vk::Semaphore]) {
    for &s in semaphores {
        unsafe { device.destroy_semaphore(s, None) };
    }
}

/// Layout transition with a synchronization2 barrier. `src`/`dst` are (stage, access).
unsafe fn image_barrier(
    device: &Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    (old_layout, new_layout): (vk::ImageLayout, vk::ImageLayout),
    (src_stage, src_access): (vk::PipelineStageFlags2, vk::AccessFlags2),
    (dst_stage, dst_access): (vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .image(image)
        .subresource_range(COLOR_RANGE)];
    let dependency = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
}
