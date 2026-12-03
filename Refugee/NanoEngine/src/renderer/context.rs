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
            .engine_name(c"NanoEngine")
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
        // Ray tracing (when the GPU has it): the acceleration structures, ray queries, and buffer device
        // addresses they are built on.
        let ray_tracing = ray_tracing_supported(&instance, physical_device);
        // Ray tracing: buffer device addresses, and a texture array the ray tracer indexes per hit.
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(ray_tracing)
            .descriptor_binding_partially_bound(ray_tracing)
            .shader_sampled_image_array_non_uniform_indexing(ray_tracing);
        let mut accel_features = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(ray_tracing);
        let mut ray_query_features = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(ray_tracing);
        let mut ray_tracing_extensions = vec![khr::acceleration_structure::NAME.as_ptr(), khr::ray_query::NAME.as_ptr(), khr::deferred_host_operations::NAME.as_ptr()];
        if !ray_tracing {
            ray_tracing_extensions.clear();
        }
        println!("[vulkan] ray tracing: {}", if ray_tracing { "available" } else { "not available" });
        let priorities = [1.0];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let mut device_extensions = vec![khr::swapchain::NAME.as_ptr(), khr::push_descriptor::NAME.as_ptr()];
        device_extensions.extend(ray_tracing_extensions);
        // The ray tracing shaders use 64-bit integers (buffer addresses).
        let features10 = vk::PhysicalDeviceFeatures::default()
            .shader_int64(ray_tracing)
            .shader_sampled_image_array_dynamic_indexing(ray_tracing);
        let mut device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&device_extensions)
            .enabled_features(&features10)
            .push_next(&mut features13)
            .push_next(&mut features12);
        if ray_tracing {
            device_info = device_info.push_next(&mut accel_features).push_next(&mut ray_query_features);
        }
        let device = unsafe { instance.create_device(physical_device, &device_info, None)? };
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device,
            debug_settings: Default::default(),
            buffer_device_address: ray_tracing,
            allocation_sizes: Default::default(),
        })?;
        let push_descriptor = khr::push_descriptor::Device::new(&instance, &device);
        let accel = ray_tracing.then(|| khr::acceleration_structure::Device::new(&instance, &device));
        let gpu = Graphics::new(device.clone(), queue, queue_family, allocator, push_descriptor, accel)?;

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
/// Whether the GPU can ray trace with ray queries: the extensions, and the features they need.
fn ray_tracing_supported(instance: &Instance, pd: vk::PhysicalDevice) -> bool {
    let Ok(extensions) = (unsafe { instance.enumerate_device_extension_properties(pd) }) else { return false };
    let has = |name: &CStr| extensions.iter().any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == name);
    if !has(khr::acceleration_structure::NAME) || !has(khr::ray_query::NAME) || !has(khr::deferred_host_operations::NAME) {
        return false;
    }
    let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
    let mut ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
    let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut accel).push_next(&mut ray_query).push_next(&mut vk12);
    unsafe { instance.get_physical_device_features2(pd, &mut features) };
    accel.acceleration_structure == vk::TRUE && ray_query.ray_query == vk::TRUE && vk12.buffer_device_address == vk::TRUE
}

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
