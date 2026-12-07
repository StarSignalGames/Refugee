//! [`Graphics`]: a cheap, cloneable handle to the GPU device that resources
//! (textures, buffers, ...) keep so they can clean themselves up.

use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::{Device, khr, vk};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

use super::Result;

pub(crate) struct GpuShared {
    pub device: Device,
    pub queue: vk::Queue,
    pub push_descriptor: khr::push_descriptor::Device,
    allocator: ManuallyDrop<Mutex<Allocator>>,
    /// Command pool for one-off upload/transfer work (separate from per-frame pools).
    upload_pool: vk::CommandPool,
    /// The acceleration structure loader, when the GPU can ray trace.
    pub accel: Option<khr::acceleration_structure::Device>,
    /// Whether the 3D renderer drew into this frame (set by `Renderer3d::begin`, read once by the post chain):
    /// such a frame holds linear HDR light and is tone mapped at the end.
    drew_3d: AtomicBool,
    skin_frame: std::sync::Mutex<Option<SkinFrame>>,
    /// How many frames have been submitted.
    frame_serial: AtomicU64,
}

impl Drop for GpuShared {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.upload_pool, None);
            // The allocator frees its memory blocks through the device, so it goes first.
            ManuallyDrop::drop(&mut self.allocator);
            self.device.destroy_device(None);
        }
    }
}

/// What the skin scattering pass reads of a frame with skin in it (see post/skin_scatter.rs).
#[derive(Clone, Copy)]
pub(crate) struct SkinFrame {
    pub albedo: ash::vk::ImageView,
    pub material: ash::vk::ImageView,
    /// The projection's terms: [pixels per world unit at distance 1 (per pixel of height), m22, m32].
    pub projection: [f32; 3],
}

/// Shared handle to the GPU. Clone it freely; the device is destroyed when the
/// renderer shuts down, after every resource holding a handle has been dropped.
#[derive(Clone)]
pub struct Graphics {
    pub(crate) shared: Arc<GpuShared>,
}

impl Graphics {
    pub(crate) fn new(
        device: Device,
        queue: vk::Queue,
        queue_family: u32,
        allocator: Allocator,
        push_descriptor: khr::push_descriptor::Device,
        accel: Option<khr::acceleration_structure::Device>,
    ) -> Result<Self> {
        let upload_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                    .queue_family_index(queue_family),
                None,
            )?
        };
        Ok(Self {
            shared: Arc::new(GpuShared {
                device,
                queue,
                push_descriptor,
                allocator: ManuallyDrop::new(Mutex::new(allocator)),
                upload_pool,
                accel,
                drew_3d: AtomicBool::new(false),
                skin_frame: Default::default(),
                frame_serial: AtomicU64::new(0),
            }),
        })
    }

    /// The acceleration structure loader, when the GPU can ray trace (see [`supports_ray_tracing`](Self::supports_ray_tracing)).
    pub fn acceleration(&self) -> Option<&khr::acceleration_structure::Device> {
        self.shared.accel.as_ref()
    }

    /// Whether the GPU can ray trace.
    pub fn supports_ray_tracing(&self) -> bool {
        self.shared.accel.is_some()
    }

    /// Marks this frame as drawn by the 3D renderer (linear HDR light): the post chain tone maps it.
    pub(crate) fn mark_3d_frame(&self) {
        self.shared.drew_3d.store(true, Ordering::Relaxed);
    }

    /// Whether the 3D renderer drew into this frame, clearing the mark for the next.
    pub(crate) fn take_3d_frame(&self) -> bool {
        self.shared.drew_3d.swap(false, Ordering::Relaxed)
    }

    /// Says that this frame's G-buffer holds skin, and where the skin scattering pass finds it.
    pub(crate) fn mark_skin(&self, skin: SkinFrame) {
        *self.shared.skin_frame.lock().unwrap_or_else(|e| e.into_inner()) = Some(skin);
    }

    /// This frame's skin, if any was drawn, clearing it for the next.
    pub(crate) fn take_skin(&self) -> Option<SkinFrame> {
        self.shared.skin_frame.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    /// The serial number of the frame being recorded. A frame at least `FRAMES_IN_FLIGHT` behind it
    /// has finished on the GPU, so what only it (or an earlier one) used can be freed.
    pub(crate) fn frame_serial(&self) -> u64 {
        self.shared.frame_serial.load(Ordering::Relaxed)
    }

    /// Counts a submitted frame.
    pub(crate) fn end_frame(&self) {
        self.shared.frame_serial.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn device(&self) -> &Device {
        &self.shared.device
    }

    pub(crate) fn allocate(
        &self,
        name: &str,
        requirements: vk::MemoryRequirements,
        location: MemoryLocation,
        linear: bool,
    ) -> Result<Allocation> {
        let mut allocator = self.shared.allocator.lock().unwrap();
        Ok(allocator.allocate(&AllocationCreateDesc {
            name,
            requirements,
            location,
            linear,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?)
    }

    pub(crate) fn free(&self, allocation: Allocation) {
        let mut allocator = self.shared.allocator.lock().unwrap();
        if let Err(e) = allocator.free(allocation) {
            eprintln!("[vulkan] failed to free GPU memory: {e}");
        }
    }

    /// Records commands into a one-off command buffer, submits it and waits for it
    /// to finish. Meant for uploads at load time, not per-frame work.
    pub(crate) fn immediate_submit(
        &self,
        record: impl FnOnce(&Device, vk::CommandBuffer),
    ) -> Result<()> {
        let device = self.device();
        unsafe {
            let cmd = device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.shared.upload_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            record(device, cmd);
            device.end_command_buffer(cmd)?;

            let fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submit = vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos);
            let result = device
                .queue_submit2(self.shared.queue, &[submit], fence)
                .and_then(|_| device.wait_for_fences(&[fence], true, u64::MAX));

            device.destroy_fence(fence, None);
            device.free_command_buffers(self.shared.upload_pool, &[cmd]);
            result?;
        }
        Ok(())
    }
}
