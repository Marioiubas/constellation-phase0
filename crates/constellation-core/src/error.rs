//! The single error type of the runtime. Every backend maps its native
//! failures into these variants; nothing in the runtime panics on a missing
//! driver or device.

use crate::types::{BackendKind, DeviceId, Generation};
use std::time::Duration;

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The backend's driver/runtime library is absent or exposes no usable
    /// device on this machine. Never a panic; probing returns this.
    #[error("backend {backend} unavailable: {reason}")]
    Unavailable {
        backend: BackendKind,
        reason: String,
    },

    /// The op (or feature) is not implemented by this device.
    #[error("unsupported: {0}")]
    Unsupported(String),

    /// Malformed graph: shape mismatch, dangling tensor, cycle, ...
    #[error("invalid graph: {0}")]
    InvalidGraph(String),

    /// Bad argument at an API boundary (FFI, Python, CLI).
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("out of memory on {device}: requested {requested} bytes")]
    OutOfMemory { device: String, requested: u64 },

    /// A native device/driver call failed.
    #[error("device {device}: {message}")]
    Device { device: String, message: String },

    /// Kernel source failed to compile (MSL, NVRTC, hiprtc, naga, HLSL).
    #[error("kernel compile ({backend}): {message}")]
    KernelCompile {
        backend: BackendKind,
        message: String,
    },

    /// A submission did not complete within the executor deadline.
    #[error("timeout on {device} after {after:?}")]
    Timeout { device: String, after: Duration },

    /// A completion arrived for a generation that has been retired
    /// (quarantined). Its results must be discarded.
    #[error("stale completion: device generation is {current}, completion carries {got}")]
    StaleGeneration {
        current: Generation,
        got: Generation,
    },

    /// The device has been quarantined after a fault and accepts no work.
    #[error("device {0} is quarantined")]
    Quarantined(DeviceId),

    /// No usable device for the request.
    #[error("no usable device: {0}")]
    NoDevices(String),

    #[error("io: {0}")]
    Io(String),

    #[error("internal: {0}")]
    Internal(String),
}

impl Error {
    /// Stable numeric status used by the C ABI (`cst_status`). 0 is success.
    pub fn code(&self) -> i32 {
        match self {
            Error::Unavailable { .. } => 1,
            Error::Unsupported(_) => 2,
            Error::InvalidGraph(_) => 3,
            Error::InvalidArgument(_) => 4,
            Error::OutOfMemory { .. } => 5,
            Error::Device { .. } => 6,
            Error::KernelCompile { .. } => 7,
            Error::Timeout { .. } => 8,
            Error::StaleGeneration { .. } => 9,
            Error::Quarantined(_) => 10,
            Error::NoDevices(_) => 11,
            Error::Io(_) => 12,
            Error::Internal(_) => 13,
        }
    }

    pub fn unavailable(backend: BackendKind, reason: impl Into<String>) -> Error {
        Error::Unavailable {
            backend,
            reason: reason.into(),
        }
    }

    pub fn device(device: impl Into<String>, message: impl Into<String>) -> Error {
        Error::Device {
            device: device.into(),
            message: message.into(),
        }
    }

    /// True for faults after which the device must be quarantined (sticky
    /// across runs until `Runtime::restore`) and its in-flight work
    /// re-executed elsewhere. `OutOfMemory` is deliberately NOT a device
    /// fault: see [`Error::is_resource_exhaustion`].
    pub fn is_device_fault(&self) -> bool {
        matches!(self, Error::Device { .. } | Error::Timeout { .. })
    }

    /// True when the device is healthy but the plan does not fit: the
    /// executor replans the rest of THIS run without the device, but does
    /// not quarantine it in the persistent `GenerationGuard`.
    pub fn is_resource_exhaustion(&self) -> bool {
        matches!(self, Error::OutOfMemory { .. })
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e.to_string())
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::InvalidArgument(format!("json: {e}"))
    }
}
