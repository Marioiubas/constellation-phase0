//! Stable C ABI over the runtime (header: `include/constellation.h`) and the
//! default backend registry shared by the FFI, Python and CLI layers.
//!
//! Every `extern "C"` function catches panics (`std::panic::catch_unwind`)
//! and reports failures as `cst_status` codes (= `Error::code()`, 99 for a
//! caught panic), with the message retrievable via `cst_last_error()`
//! (thread-local). No panic ever unwinds across the boundary.
//!
//! Module map:
//! - [`status`]: last-error storage and the panic/status guard.
//! - [`abi`]: `#[repr(C)]` mirrors of the header structs.
//! - [`context`]: context lifecycle, device/backend enumeration.
//! - [`graph`]: graph construction.
//! - [`run`]: `cst_run` and the run report.

pub mod abi;
pub mod context;
pub mod graph;
pub mod run;
pub mod status;

use constellation_core::BackendRegistry;
use constellation_cpu::{CpuBackend, CpuConfig};
use std::ffi::c_char;

/// `CST_ABI_VERSION` in the header. Bump only on a breaking change.
pub const ABI_VERSION: u32 = 1;

/// Every backend compiled into this build, in probe order: Metal, CUDA,
/// HIP, Level Zero, Vulkan, D3D12, then CPU (CPU last so GPUs get the low
/// device ids). Backends unavailable on this machine report `Unavailable`
/// at probe time. The CPU backend reads `CONSTELLATION_VIRTUAL_CPUS`.
pub fn default_registry() -> BackendRegistry {
    default_registry_with(CpuConfig::from_env())
}

/// As [`default_registry`], with an explicit CPU backend configuration
/// (virtual throttled CPU devices, thread count).
pub fn default_registry_with(cpu: CpuConfig) -> BackendRegistry {
    BackendRegistry::new()
        .with(constellation_metal::backend())
        .with(constellation_cuda::backend())
        .with(constellation_hip::backend())
        .with(constellation_level_zero::backend())
        .with(constellation_vulkan::backend())
        .with(constellation_d3d12::backend())
        .with(Box::new(CpuBackend::with_config(cpu)))
}

static VERSION_C: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");

/// `uint32_t cst_abi_version(void)`
#[unsafe(no_mangle)]
pub extern "C" fn cst_abi_version() -> u32 {
    ABI_VERSION
}

/// `const char *cst_version(void)`: static NUL-terminated string.
#[unsafe(no_mangle)]
pub extern "C" fn cst_version() -> *const c_char {
    VERSION_C.as_ptr().cast()
}

/// `const char *cst_last_error(void)`: last failure message on this thread.
#[unsafe(no_mangle)]
pub extern "C" fn cst_last_error() -> *const c_char {
    status::last_error_ptr()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_matches_core() {
        let s = unsafe { std::ffi::CStr::from_ptr(cst_version()) };
        assert_eq!(s.to_str().unwrap(), constellation_core::VERSION);
        assert_eq!(cst_abi_version(), 1);
    }
}
