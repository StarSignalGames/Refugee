//! Vulkan renderer (ash). All Vulkan code lives under this module.

mod context;
mod geometry;
mod graphics;
mod smartdraw;
mod swapchain;
mod texture;
mod yuv;

use ash::{Device, khr, vk};
use winit::window::Window;

use context::VulkanContext;
use swapchain::{COLOR_RANGE, Swapchain};

pub use graphics::Graphics;
pub use smartdraw::{Color, DrawStats, Rect, SmartDraw};
pub use texture::Tex2D;
pub(crate) use yuv::{YuvColorSpace, YuvConversion, YuvTexture};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(crate) const FRAMES_IN_FLIGHT: usize = 2;

/// Passed to the draw callback of [`Renderer::render`]: where to record draw commands.
pub(crate) struct FrameInfo {
    /// Command buffer, inside an active dynamic-rendering pass.
    pub cmd: vk::CommandBuffer,
    pub extent: vk::Extent2D,
    /// Index of the frame in flight (0..FRAMES_IN_FLIGHT).
    pub frame_index: usize,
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
    // Declared last so it is dropped after everything above has been destroyed.
    ctx: VulkanContext,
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

        Ok(Self {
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
            ctx,
        })
    }

    /// Pixel format of the swapchain images (pipelines drawing to the screen must match).
    pub fn color_format(&self) -> vk::Format {
        self.swapchain.format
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
    pub fn render(
        &mut self,
        clear_color: [f32; 4],
        draw: impl FnOnce(FrameInfo),
    ) -> Result<bool> {
        if self.width == 0 || self.height == 0 {
            return Ok(false); // minimized
        }
        if self.needs_resize {
            self.recreate_swapchain()?;
        }

        let frame = self.frames[self.frame_index];
        let device = &self.ctx.device;

        unsafe { device.wait_for_fences(&[frame.in_flight], true, u64::MAX)? };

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

            let color_attachments = [vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue { float32: clear_color },
                })];
            let rendering_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: self.swapchain.extent,
                })
                .layer_count(1)
                .color_attachments(&color_attachments);
            device.cmd_begin_rendering(cmd, &rendering_info);
            draw(FrameInfo {
                cmd,
                extent: self.swapchain.extent,
                frame_index: self.frame_index,
            });
            device.cmd_end_rendering(cmd);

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
            device.end_command_buffer(cmd)?;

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

        self.frame_index = (self.frame_index + 1) % FRAMES_IN_FLIGHT;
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
        self.needs_resize = false;
        Ok(())
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        let device = &self.ctx.device;
        unsafe {
            let _ = device.device_wait_idle();
            for f in &self.frames {
                device.destroy_semaphore(f.image_available, None);
                device.destroy_fence(f.in_flight, None);
            }
            destroy_semaphores(device, &self.render_finished);
            device.destroy_command_pool(self.command_pool, None);
        }
        self.swapchain.destroy(device, &self.swapchain_loader);
        // `ctx` drops after this, destroying the device, surface and instance.
    }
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
