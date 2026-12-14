//! # constellation-cuda
//!
//! NVIDIA CUDA backend. `libcuda` (driver API) and `libnvrtc` are loaded at
//! runtime with `libloading`, so the crate builds on every platform with no
//! CUDA toolkit installed. The CUDA C++ kernels in `kernels/ops.cu` (the full
//! portable op set, `extern "C" __global__ cst_<op>`) are compiled per device
//! architecture by NVRTC to PTX and loaded with `cuModuleLoadData`.
//!
//! Execution model: one primary context per device, a non-blocking compute
//! stream fed by a worker thread (so `submit` returns promptly and
//! `wait(timeout)` is a real deadline), CUDA events for device-side timing,
//! and a separate non-blocking copy stream for host-immediate `read` and
//! `write`.
//!
//! **Status: implemented, not hardware-validated.** The development machine
//! (Apple M4, macOS) has no NVIDIA GPU or CUDA driver; there `probe` returns
//! `Error::Unavailable`. The hardware tests in `tests/hardware.rs` are
//! `#[ignore]`d and must be run on a machine with an NVIDIA GPU:
//! `cargo test -p constellation-cuda -- --ignored`.
//!
//! Library search can be overridden with `CONSTELLATION_CUDA_LIB` and
//! `CONSTELLATION_NVRTC_LIB` (full paths).

mod api;
mod device;
pub mod kernels;
mod queue;
mod staging;
pub mod util;

pub use device::CudaDevice;

use api::*;
use constellation_core::{Backend, BackendKind, Device, DeviceInfo, DeviceKind, Error, Result};
use device::Inner;
use std::collections::BTreeMap;
use std::ffi::{c_char, c_int};
use std::sync::Arc;

/// Backend entry point registered by `constellation_ffi::default_registry`.
#[derive(Debug, Default)]
pub struct CudaBackend;

impl CudaBackend {
    pub fn new() -> CudaBackend {
        CudaBackend
    }
}

/// Boxed backend for registries.
pub fn backend() -> Box<dyn Backend> {
    Box::new(CudaBackend::new())
}

impl Backend for CudaBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cuda
    }

    fn probe(&self) -> Result<Vec<Arc<dyn Device>>> {
        // Driver calls must never unwind into the registry: convert any
        // unexpected panic into a clean error.
        std::panic::catch_unwind(probe_devices)
            .unwrap_or_else(|_| Err(Error::Internal("CUDA probe panicked".into())))
    }

    fn describe(&self) -> String {
        match init_driver() {
            Ok((d, count)) => {
                let nvrtc = Nvrtc::load()
                    .map(|n| format!("NVRTC {}", n.version_string()))
                    .unwrap_or_else(|e| format!("no NVRTC ({e})"));
                format!(
                    "cuda: driver {} ({}), {count} device(s), {nvrtc}",
                    driver_version(&d),
                    d.path
                )
            }
            Err(e) => format!("cuda: {e}"),
        }
    }
}

/// Load the driver, `cuInit`, and count devices.
fn init_driver() -> Result<(Arc<Driver>, i32)> {
    let d = Arc::new(Driver::load()?);
    // SAFETY: plain driver call.
    let rc = unsafe { (d.cu_init)(0) };
    if rc != CUDA_SUCCESS {
        return Err(unavailable(format!("cuInit: {}", d.error_text(rc))));
    }
    let mut count: c_int = 0;
    // SAFETY: out-pointer.
    let rc = unsafe { (d.cu_device_get_count)(&mut count) };
    if rc == CUDA_ERROR_NO_DEVICE || (rc == CUDA_SUCCESS && count == 0) {
        return Err(unavailable("driver loaded but no CUDA device present"));
    }
    if rc != CUDA_SUCCESS {
        return Err(unavailable(format!(
            "cuDeviceGetCount: {}",
            d.error_text(rc)
        )));
    }
    Ok((d, count))
}

/// `"12.4"` from `cuDriverGetVersion` (12040).
fn driver_version(d: &Driver) -> String {
    let mut v: c_int = 0;
    // SAFETY: out-pointer.
    if unsafe { (d.cu_driver_get_version)(&mut v) } == CUDA_SUCCESS {
        format!("{}.{}", v / 1000, (v % 1000) / 10)
    } else {
        "unknown".into()
    }
}

fn probe_devices() -> Result<Vec<Arc<dyn Device>>> {
    let (driver, count) = init_driver()?;
    let nvrtc = Nvrtc::load()?;
    let mut ptx_cache: BTreeMap<(i32, i32), Vec<u8>> = BTreeMap::new();
    let mut devices: Vec<Arc<dyn Device>> = Vec::new();
    let mut errors: Vec<Error> = Vec::new();
    for ordinal in 0..count {
        match open_device(&driver, &nvrtc, ordinal, &mut ptx_cache) {
            Ok(dev) => devices.push(Arc::new(dev)),
            Err(e) => errors.push(e),
        }
    }
    if devices.is_empty() {
        return Err(match errors.len() {
            1 => errors.remove(0),
            _ => unavailable(format!(
                "no usable CUDA device: {}",
                errors
                    .iter()
                    .map(|e| e.to_string())
                    .collect::<Vec<_>>()
                    .join("; ")
            )),
        });
    }
    Ok(devices)
}

fn attr(d: &Driver, dev: c_int, a: c_int) -> c_int {
    let mut v: c_int = 0;
    // SAFETY: out-pointer; unknown attributes return an error, mapped to 0.
    if unsafe { (d.cu_device_get_attribute)(&mut v, a, dev) } == CUDA_SUCCESS {
        v
    } else {
        0
    }
}

fn open_device(
    driver: &Arc<Driver>,
    nvrtc: &Nvrtc,
    ordinal: i32,
    ptx_cache: &mut BTreeMap<(i32, i32), Vec<u8>>,
) -> Result<CudaDevice> {
    let d = driver.as_ref();
    let label = format!("cuda:{ordinal}");
    let mut dev: CuDevice = 0;
    // SAFETY: out-pointer; ordinal < count.
    d.check(
        unsafe { (d.cu_device_get)(&mut dev, ordinal) },
        &label,
        "cuDeviceGet",
    )?;

    let mut name_buf = [0 as c_char; 256];
    // SAFETY: buffer of the stated length.
    unsafe { (d.cu_device_get_name)(name_buf.as_mut_ptr(), name_buf.len() as c_int, dev) };
    let name = match c_buf_to_string(&name_buf) {
        s if s.is_empty() => format!("NVIDIA CUDA device {ordinal}"),
        s => s,
    };
    let mut mem: usize = 0;
    // SAFETY: out-pointer.
    unsafe { (d.cu_device_total_mem)(&mut mem, dev) };

    let major = attr(d, dev, ATTR_COMPUTE_CAPABILITY_MAJOR);
    let minor = attr(d, dev, ATTR_COMPUTE_CAPABILITY_MINOR);
    let kind = if attr(d, dev, ATTR_INTEGRATED) != 0 {
        DeviceKind::IntegratedGpu
    } else {
        DeviceKind::DiscreteGpu
    };

    let mut info = DeviceInfo::new(BackendKind::Cuda, kind, name, "NVIDIA", ordinal as u32);
    let mut uuid = CuUuid::default();
    // SAFETY: out-pointer to a 16-byte struct.
    if unsafe { (d.cu_device_get_uuid)(&mut uuid, dev) } == CUDA_SUCCESS {
        info.uuid = Some(util::format_uuid("GPU-", &uuid.bytes));
    }
    let mut bus = [0 as c_char; 64];
    // SAFETY: buffer of the stated length.
    if unsafe { (d.cu_device_get_pci_bus_id)(bus.as_mut_ptr(), bus.len() as c_int, dev) }
        == CUDA_SUCCESS
    {
        info.physical_id = util::normalize_pci(&c_buf_to_string(&bus));
    }
    if info.physical_id.is_none() {
        info.physical_id = info
            .uuid
            .as_ref()
            .map(|u| format!("uuid:{}", u.to_lowercase()));
    }
    info.driver = Some(format!(
        "CUDA driver {}, NVRTC {}",
        driver_version(d),
        nvrtc.version_string()
    ));
    info.compute_capability = Some(format!("{major}.{minor}"));
    info.memory_bytes = mem as u64;
    info.unified_memory = kind == DeviceKind::IntegratedGpu;
    info.caps.max_buffer_bytes = (mem as u64).max(4);
    info.caps.device_timestamps = true;
    info.caps.async_submit = true;
    info.caps.peak_gflops_hint = util::peak_gflops(
        attr(d, dev, ATTR_MULTIPROCESSOR_COUNT),
        util::cores_per_sm(major, minor),
        attr(d, dev, ATTR_CLOCK_RATE_KHZ),
    );
    info.caps.mem_bandwidth_gbs_hint = util::bandwidth_gbs(
        attr(d, dev, ATTR_MEMORY_CLOCK_RATE_KHZ),
        attr(d, dev, ATTR_GLOBAL_MEMORY_BUS_WIDTH),
    );

    if major <= 0 {
        return Err(Error::device(&label, "could not read compute capability"));
    }
    let ptx = match ptx_cache.get(&(major, minor)) {
        Some(p) => p.clone(),
        None => {
            let p = kernels::compile_ptx(nvrtc, major, minor)?;
            ptx_cache.insert((major, minor), p.clone());
            p
        }
    };
    let inner = Inner::create(driver.clone(), dev, &ptx, label)?;
    CudaDevice::start(info, inner)
}
