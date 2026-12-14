//! Apple Metal backend.
//!
//! On macOS (`cfg(target_os = "macos")`) this is a real backend built on
//! `objc2-metal`:
//! * MSL for the full op set ([`msl::MSL_SOURCE`]) is compiled at probe time
//!   with `newLibraryWithSource:` and `MTLCompileOptions.mathMode = Safe`;
//! * buffers are `MTLStorageModeShared` (host-visible, unified memory),
//!   kept in a mutex-guarded handle table;
//! * each `submit` encodes one command buffer (one serial compute encoder,
//!   launches in order) and returns immediately; an `addCompletedHandler`
//!   block publishes the [`Completion`](constellation_core::Completion)
//!   through a mutex + condvar so `wait` honours its deadline, and the
//!   device time comes from `GPUStartTime`/`GPUEndTime`;
//! * every Objective-C call path runs inside an autorelease pool, and
//!   Objective-C exceptions are caught and mapped to `Error::Device`.
//!
//! Everywhere else [`MetalBackend::probe`] returns `Error::Unavailable`.

use constellation_core::{Backend, BackendKind, Device, Result};
use std::sync::Arc;

pub mod msl;

#[cfg(target_os = "macos")]
mod apple;

#[cfg(target_os = "macos")]
pub use apple::{MetalDevice, MetalProperties};

/// Backend entry point registered by `constellation_ffi::default_registry`.
#[derive(Debug, Default)]
pub struct MetalBackend;

impl MetalBackend {
    pub fn new() -> MetalBackend {
        MetalBackend
    }
}

/// Boxed backend for registries.
pub fn backend() -> Box<dyn Backend> {
    Box::new(MetalBackend::new())
}

/// Enumerate Metal devices with their concrete type (for callers that want
/// [`MetalProperties`]). Same failure modes as [`Backend::probe`].
#[cfg(target_os = "macos")]
pub fn probe_metal() -> Result<Vec<Arc<MetalDevice>>> {
    apple::probe_devices()
}

impl Backend for MetalBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Metal
    }

    fn probe(&self) -> Result<Vec<Arc<dyn Device>>> {
        #[cfg(target_os = "macos")]
        {
            Ok(apple::probe_devices()?
                .into_iter()
                .map(|d| d as Arc<dyn Device>)
                .collect())
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(constellation_core::Error::unavailable(
                BackendKind::Metal,
                "Metal requires macOS; this build targets another platform",
            ))
        }
    }

    fn describe(&self) -> String {
        #[cfg(target_os = "macos")]
        {
            apple::describe()
        }
        #[cfg(not(target_os = "macos"))]
        {
            "metal (not compiled for this platform)".to_string()
        }
    }
}
