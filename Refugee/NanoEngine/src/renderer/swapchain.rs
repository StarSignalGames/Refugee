//! Swapchain images + views for the window surface.

use ash::{Device, khr, vk};

use super::Result;
use super::context::VulkanContext;

pub struct Swapchain {
    pub handle: vk::SwapchainKHR,
    pub format: vk::Format,
    /// Whether the images can be copied from (needed to capture a screenshot).
    pub can_capture: bool,
    pub extent: vk::Extent2D,
    pub images: Vec<vk::Image>,
    pub views: Vec<vk::ImageView>,
}

impl Swapchain {
    pub fn create(
        ctx: &VulkanContext,
        loader: &khr::swapchain::Device,
        width: u32,
        height: u32,
        vsync: bool,
        old: vk::SwapchainKHR,
    ) -> Result<Self> {
        let (pd, surface) = (ctx.physical_device, ctx.surface);
        let caps = unsafe {
            ctx.surface_loader
                .get_physical_device_surface_capabilities(pd, surface)?
        };
        let formats = unsafe { ctx.surface_loader.get_physical_device_surface_formats(pd, surface)? };

        let format = formats
            .iter()
            .copied()
            .find(|f| {
                f.format == vk::Format::B8G8R8A8_SRGB
                    && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .unwrap_or(formats[0]);

        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };

        // FIFO is always supported. Without vsync prefer IMMEDIATE (uncapped, may tear),
        // then MAILBOX (uncapped, no tearing).
        let present_mode = if vsync {
            vk::PresentModeKHR::FIFO
        } else {
            let modes = unsafe {
                ctx.surface_loader
                    .get_physical_device_surface_present_modes(pd, surface)?
            };
            [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX]
                .into_iter()
                .find(|m| modes.contains(m))
                .unwrap_or(vk::PresentModeKHR::FIFO)
        };

        // Images can also be copied from, when the surface allows it, for screenshots.
        let can_capture = caps.supported_usage_flags.contains(vk::ImageUsageFlags::TRANSFER_SRC);
        let mut usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if can_capture {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }

        let mut image_count = caps.min_image_count + 1;
        if caps.max_image_count > 0 {
            image_count = image_count.min(caps.max_image_count);
        }

        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old);

        let handle = unsafe { loader.create_swapchain(&info, None)? };
        let images = unsafe { loader.get_swapchain_images(handle)? };
        let views = images
            .iter()
            .map(|&image| {
                let info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format.format)
                    .subresource_range(COLOR_RANGE);
                unsafe { ctx.device.create_image_view(&info, None) }
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;

        println!(
            "[vulkan] swapchain {}x{}, {} images, {:?}, {:?}",
            extent.width,
            extent.height,
            images.len(),
            format.format,
            present_mode
        );

        Ok(Self { handle, format: format.format, can_capture, extent, images, views })
    }

    pub fn destroy(&self, device: &Device, loader: &khr::swapchain::Device) {
        unsafe {
            for &view in &self.views {
                device.destroy_image_view(view, None);
            }
            loader.destroy_swapchain(self.handle, None);
        }
    }
}

pub const COLOR_RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};
