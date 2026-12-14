//! macOS implementation (objc2-metal).

mod device;
mod pipelines;
mod tracker;

pub use device::{MetalDevice, MetalProperties};

use constellation_core::{BackendKind, Error, Result};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSProcessInfo;
use objc2_metal::{MTLCopyAllDevices, MTLCreateSystemDefaultDevice, MTLDevice};
use std::sync::Arc;

/// Owner of a retained Objective-C object that is shared across threads.
///
/// `Shared<T>` is `Send + Sync` ONLY for the object types listed in
/// [`ThreadSafe`] below; wrapping anything else (a command buffer, an
/// encoder, a mutable Foundation collection) compiles but is not
/// `Send`/`Sync`, so it cannot cross threads by accident.
pub(crate) struct Shared<T: ?Sized>(pub(crate) Retained<T>);

mod sealed {
    pub trait Sealed {}
}

/// Marker for Objective-C object types Apple documents as safe to use from
/// any thread. Sealed: it cannot be implemented outside this module.
pub(crate) trait ThreadSafe: sealed::Sealed {}

macro_rules! thread_safe {
    ($($t:ty),* $(,)?) => {$(
        impl sealed::Sealed for $t {}
        impl ThreadSafe for $t {}
    )*};
}

// MTLDevice, MTLCommandQueue, MTLBuffer and MTLComputePipelineState are
// documented thread-safe by Apple ("Metal objects that are thread safe").
// Host access to buffer contents is serialized by the executor's ordering
// contract (see `Device::write`).
thread_safe!(
    ProtocolObject<dyn MTLDevice>,
    ProtocolObject<dyn objc2_metal::MTLCommandQueue>,
    ProtocolObject<dyn objc2_metal::MTLBuffer>,
    ProtocolObject<dyn objc2_metal::MTLComputePipelineState>,
);

// SAFETY: restricted to the thread-safe Metal object types above.
unsafe impl<T: ?Sized + ThreadSafe> Send for Shared<T> {}
// SAFETY: as above.
unsafe impl<T: ?Sized + ThreadSafe> Sync for Shared<T> {}

/// Run `f` and convert an Objective-C exception into `Error::Device`.
pub(crate) fn catch_objc<R>(device: &str, what: &str, f: impl FnOnce() -> R) -> Result<R> {
    objc2::exception::catch(std::panic::AssertUnwindSafe(f)).map_err(|e| {
        let detail = e
            .map(|ex| format!("{ex:?}"))
            .unwrap_or_else(|| "unknown Objective-C exception".to_string());
        Error::device(device, format!("{what}: {detail}"))
    })
}

/// macOS version string, e.g. "Version 26.0 (Build ...)".
pub(crate) fn os_version() -> String {
    autoreleasepool(|_| {
        NSProcessInfo::processInfo()
            .operatingSystemVersionString()
            .to_string()
    })
}

pub(crate) fn describe() -> String {
    format!("metal (macOS {})", os_version())
}

/// Enumerate every Metal device and build a ready [`MetalDevice`] for each
/// (library compiled, pipelines created, queue made).
pub(crate) fn probe_devices() -> Result<Vec<Arc<MetalDevice>>> {
    let raw: Vec<Retained<ProtocolObject<dyn MTLDevice>>> = autoreleasepool(|_| {
        let all = catch_objc("metal", "MTLCopyAllDevices", || MTLCopyAllDevices())
            .map(|arr| arr.to_vec())
            .unwrap_or_default();
        if all.is_empty() {
            MTLCreateSystemDefaultDevice().into_iter().collect()
        } else {
            all
        }
    });
    if raw.is_empty() {
        return Err(Error::unavailable(
            BackendKind::Metal,
            "no Metal device (MTLCopyAllDevices and MTLCreateSystemDefaultDevice returned none)",
        ));
    }
    let mut out = Vec::with_capacity(raw.len());
    for (ordinal, dev) in raw.into_iter().enumerate() {
        out.push(Arc::new(MetalDevice::new(dev, ordinal as u32)?));
    }
    Ok(out)
}
