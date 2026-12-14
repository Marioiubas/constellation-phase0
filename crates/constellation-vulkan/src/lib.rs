//! Vulkan compute backend (portable AMD / Intel / NVIDIA path).
//!
//! * Loader opened at runtime with `ash::Entry::load` (no link-time Vulkan
//!   dependency); a machine without `libvulkan`/MoltenVK reports
//!   `Error::Unavailable`, never a panic.
//! * Kernels: the portable WGSL op set in `constellation-core/shaders/ops.wgsl`,
//!   compiled per entry point to Vulkan SPIR-V by naga
//!   (`constellation_core::shaders::wgsl_to_spirv`), one compute pipeline per
//!   op, all sharing one descriptor-set layout (bindings 0..3 = in0, in1,
//!   out, params uniform).
//! * Buffers: host-visible + host-coherent memory (device-local when the
//!   device offers it), persistently mapped, so `write`/`read` never touch
//!   the queue (Device ordering contract).
//! * Submission: a per-device queue thread records one command buffer per
//!   submission, submits it with a fence and publishes the completion
//!   (GPU timestamps when the queue supports them).
//!
//! Status: implemented, NOT hardware-validated (the development Mac has no
//! Vulkan loader; see docs/runtime/STATUS.md).

pub mod device;
pub mod dispatch;
pub mod instance;
pub mod resources;
pub mod tracker;
pub mod worker;

pub use device::VulkanDevice;

// The `metal-check` feature only adds dependencies for the macOS hardware
// check in tests/wgsl_on_metal.rs; the library itself does not use them.
#[cfg(all(target_os = "macos", feature = "metal-check"))]
use {naga as _, objc2 as _, objc2_foundation as _, objc2_metal as _};

use constellation_core::{Backend, BackendKind, Device, Error, Result};
use std::sync::Arc;

/// Backend entry point registered by `constellation_ffi::default_registry`.
#[derive(Debug, Default)]
pub struct VulkanBackend;

impl VulkanBackend {
    pub fn new() -> VulkanBackend {
        VulkanBackend
    }
}

/// Boxed backend for registries.
pub fn backend() -> Box<dyn Backend> {
    Box::new(VulkanBackend::new())
}

impl Backend for VulkanBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn probe(&self) -> Result<Vec<Arc<dyn Device>>> {
        let holder = Arc::new(instance::create_instance()?);
        let physicals = instance::enumerate(&holder)?;
        let mut devices: Vec<Arc<dyn Device>> = Vec::new();
        let mut errors = Vec::new();
        for pd in physicals {
            let made = resources::Context::new(holder.clone(), &pd)
                .and_then(|ctx| VulkanDevice::new(pd.info.clone(), ctx));
            match made {
                Ok(d) => devices.push(Arc::new(d)),
                Err(e) => errors.push(format!("{}: {e}", pd.info.name)),
            }
        }
        if devices.is_empty() {
            let why = if errors.is_empty() {
                "no compute-capable Vulkan physical device".to_string()
            } else {
                errors.join("; ")
            };
            return Err(Error::unavailable(BackendKind::Vulkan, why));
        }
        Ok(devices)
    }

    fn describe(&self) -> String {
        "vulkan (ash, runtime-loaded; WGSL->SPIR-V via naga)".to_string()
    }
}
