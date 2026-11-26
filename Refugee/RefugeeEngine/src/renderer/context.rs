//! Core Vulkan objects: instance, debug messenger, surface, physical/logical device, queue.

use std::ffi::{CStr, c_void};
use std::mem::ManuallyDrop;
use std::sync::Arc;

use ash::{Device, Entry, Instance, ext::debug_utils, khr, vk};
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};
use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::window::Window;

use super::Result;
use super::graphics::Graphics;

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

pub struct VulkanContext {
    /// Keeps the Vulkan loader library loaded for the lifetime of the context.
    #[allow(dead_code)]
    pub entry: Entry,
    pub instance: Instance,
    debug: Option<(debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub surface_loader: khr::surface::Instance,
    pub surface: vk::SurfaceKHR,
    pub physical_device: vk::PhysicalDevice,
    /// Function table for the logical device (cheap clone; the device itself is owned by `gpu`).
    pub device: Device,
    pub queue_family: u32,
    pub queue: vk::Queue,
    /// Owns the logical device + memory allocator; shared with GPU resources.
    pub gpu: ManuallyDrop<Graphics>,
}

impl VulkanContext {
    pub fn new(window: &Window) -> Result<Self> {
        let entry = unsafe { Entry::load()? };
        let display = window.display_handle()?.as_raw();
        let win = window.window_handle()?.as_raw();

        // Validation layers in debug builds, when the SDK provides them.
        let want_validation = cfg!(debug_assertions);
        let layer_available = unsafe { entry.enumerate_instance_layer_properties()? }
            .iter()
            .any(|p| unsafe { CStr::from_ptr(p.layer_name.as_ptr()) } == VALIDATION_LAYER);
        let validation = want_validation && layer_available;
        if want_validation && !layer_available {
            println!("[vulkan] validation layer requested but not installed");
        }

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"Refugee")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"RefugeeEngine")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);

        let mut extensions = ash_window::enumerate_required_extensions(display)?.to_vec();
        let mut layers = Vec::new();
        if validation {
            extensions.push(debug_utils::NAME.as_ptr());
            layers.push(VALIDATION_LAYER.as_ptr());
        }

        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&extensions)
            .enabled_layer_names(&layers);
        let instance = unsafe { entry.create_instance(&instance_info, None)? };

        let debug = if validation {
            let loader = debug_utils::Instance::new(&entry, &instance);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                        | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(debug_callback));
            let messenger = unsafe { loader.create_debug_utils_messenger(&info, None)? };
            println!("[vulkan] validation layers enabled");
            Some((loader, messenger))
        } else {
            None
        };

        let surface_loader = khr::surface::Instance::new(&entry, &instance);
        let surface = unsafe { ash_window::create_surface(&entry, &instance, display, win, None)? };

        let (physical_device, queue_family) =
            pick_physical_device(&instance, &surface_loader, surface)?;
        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) };
        println!(
            "[vulkan] GPU: {} (Vulkan {}.{}.{})",
            name.to_string_lossy(),
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version),
            vk::api_version_patch(props.api_version),
        );

        // Vulkan 1.3 core features we rely on: dynamic rendering + synchronization2.
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let priorities = [1.0];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let device_extensions = [khr::swapchain::NAME.as_ptr(), khr::push_descriptor::NAME.as_ptr()];
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&device_extensions)
            .push_next(&mut features13);
        let device = unsafe { instance.create_device(physical_device, &device_info, None)? };
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device,
            debug_settings: Default::default(),
            buffer_device_address: false,
            allocation_sizes: Default::default(),
        })?;
        let push_descriptor = khr::push_descriptor::Device::new(&instance, &device);
        let gpu = Graphics::new(device.clone(), queue, queue_family, allocator, push_descriptor)?;

        Ok(Self {
            entry,
            instance,
            debug,
            surface_loader,
            surface,
            physical_device,
            device,
            queue_family,
            queue,
            gpu: ManuallyDrop::new(gpu),
        })
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            if Arc::strong_count(&self.gpu.shared) > 1 {
                eprintln!(
                    "[vulkan] WARNING: GPU resources (textures, ...) outlived the renderer; \
                     the device is leaked"
                );
            }
            // Destroys the logical device once no resource holds it any more.
            ManuallyDrop::drop(&mut self.gpu);
            self.surface_loader.destroy_surface(self.surface, None);
            if let Some((loader, messenger)) = self.debug.take() {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

/// Picks a Vulkan 1.3 GPU with swapchain support and a graphics queue that can present.
/// Prefers discrete GPUs over integrated ones.
fn pick_physical_device(
    instance: &Instance,
    surface_loader: &khr::surface::Instance,
    surface: vk::SurfaceKHR,
) -> Result<(vk::PhysicalDevice, u32)> {
    let mut best: Option<(vk::PhysicalDevice, u32, u32)> = None;

    for pd in unsafe { instance.enumerate_physical_devices()? } {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        if props.api_version < vk::API_VERSION_1_3 {
            continue;
        }

        let extensions = unsafe { instance.enumerate_device_extension_properties(pd)? };
        let has_extension = |name: &CStr| {
            extensions
                .iter()
                .any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == name)
        };
        if !has_extension(khr::swapchain::NAME) || !has_extension(khr::push_descriptor::NAME) {
            continue;
        }

        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f13);
        unsafe { instance.get_physical_device_features2(pd, &mut f2) };
        if f13.dynamic_rendering != vk::TRUE || f13.synchronization2 != vk::TRUE {
            continue;
        }

        let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let queue_family = families.iter().enumerate().find_map(|(i, f)| {
            let i = i as u32;
            let present = unsafe {
                surface_loader.get_physical_device_surface_support(pd, i, surface)
            }
            .unwrap_or(false);
            (f.queue_flags.contains(vk::QueueFlags::GRAPHICS) && present).then_some(i)
        });
        let Some(queue_family) = queue_family else {
            continue;
        };

        let score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 3,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
            _ => 1,
        };
        if best.is_none_or(|(_, _, s)| score > s) {
            best = Some((pd, queue_family, score));
        }
    }

    best.map(|(pd, qf, _)| (pd, qf))
        .ok_or_else(|| "no Vulkan 1.3 GPU with dynamic rendering + presentation found".into())
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    let msg = unsafe {
        if data.is_null() || (*data).p_message.is_null() {
            "<no message>".into()
        } else {
            CStr::from_ptr((*data).p_message).to_string_lossy()
        }
    };
    let level = if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        "ERROR"
    } else {
        "WARN"
    };
    eprintln!("[vulkan:{level}] {msg}");
    vk::FALSE
}
