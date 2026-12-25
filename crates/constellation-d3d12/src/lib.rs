//! # constellation-d3d12
//!
//! Direct3D 12 compute backend for the Constellation runtime.
//!
//! * **Windows (`cfg(windows)`)**: adapters are enumerated with DXGI
//!   (`IDXGIFactory1::EnumAdapters1`); each hardware adapter becomes one
//!   device with a compute queue, a copy queue, fences, a single root
//!   signature and one compute PSO per op. Kernels are HLSL
//!   ([`hlsl::HLSL_SOURCE`]) compiled at device creation with `D3DCompile`
//!   (`cs_5_0`, IEEE strictness: no fast-math). Device buffers live in the
//!   default heap; `write`/`read` stage through upload/readback heaps on
//!   the copy queue, so they are not ordered behind queued compute work and
//!   time out instead of blocking forever on a hung GPU. Each submission
//!   brackets its launches with timestamp queries for `device_time`.
//! * **Elsewhere**: the crate compiles, and [`D3d12Backend::probe`] returns
//!   [`Error::Unavailable`].
//!
//! Identity: `physical_id` is `pci:0000:bb:dd.f` when D3DKMT reports the
//! address of a hardware adapter (domain assumed 0), else `luid:<hex>`.
//! LUIDs change on every boot, so they are recorded but never used as a
//! persistent key when a PCI address exists (Phase 0 probe lesson).
//!
//! Transfers: the backend never shares memory with another adapter. As the
//! Phase 0 probe showed, D3D12 cross-adapter heaps are a system-memory path
//! anyway, so every cross-device move goes through explicit, priced host
//! staging (`read` then `write`), exactly as the core contract requires.
//!
//! Environment:
//! * `CST_D3D12_WARP=1` also exposes software adapters (WARP and the
//!   "Microsoft Basic Render Driver", kind `Cpu`), hidden otherwise; useful to
//!   exercise the backend on a GPU-less Windows CI machine.
//! * `CST_D3D12_DEBUG=1` enables the D3D12 debug layer when installed.
//! * `CST_D3D12_COPY_TIMEOUT_MS` bounds `write`/`read` (default 30000).
//!
//! Status: implemented, NOT hardware-validated (developed on macOS; CI runs
//! the kernels on the software adapter only, never on a GPU).

pub mod dispatch;
pub mod hlsl;

#[cfg(windows)]
mod win;

use constellation_core::{Backend, BackendKind, Device, Error, Result};
use std::sync::Arc;

/// Backend entry point registered by `constellation_ffi::default_registry`.
#[derive(Debug, Default)]
pub struct D3d12Backend;

impl D3d12Backend {
    pub fn new() -> D3d12Backend {
        D3d12Backend
    }
}

/// Boxed backend for registries.
pub fn backend() -> Box<dyn Backend> {
    Box::new(D3d12Backend::new())
}

/// True when this build contains the real D3D12 implementation.
pub const COMPILED_IN: bool = cfg!(windows);

impl Backend for D3d12Backend {
    fn kind(&self) -> BackendKind {
        BackendKind::D3d12
    }

    fn probe(&self) -> Result<Vec<Arc<dyn Device>>> {
        #[cfg(windows)]
        {
            // A driver bug must never take the process down: report it as
            // an unavailable backend instead.
            match std::panic::catch_unwind(win::probe) {
                Ok(r) => r,
                Err(_) => Err(Error::unavailable(
                    BackendKind::D3d12,
                    "panic while probing D3D12 adapters",
                )),
            }
        }
        #[cfg(not(windows))]
        {
            Err(Error::unavailable(
                BackendKind::D3d12,
                "Direct3D 12 is only available on Windows",
            ))
        }
    }

    fn describe(&self) -> String {
        if COMPILED_IN {
            format!("d3d12 (HLSL {} via D3DCompile)", hlsl::HLSL_TARGET)
        } else {
            "d3d12 (not compiled for this platform)".to_string()
        }
    }
}
