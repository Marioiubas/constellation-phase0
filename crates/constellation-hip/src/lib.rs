//! # constellation-hip
//!
//! AMD HIP backend, the structural twin of `constellation-cuda`. The HIP
//! runtime (`libamdhip64` / `amdhip64_*.dll`) and hiprtc are loaded at
//! runtime with `libloading`, so the crate builds on every platform with no
//! ROCm installed. The HIP C++ kernels in `kernels/ops.hip` (the full
//! portable op set, `extern "C" __global__ cst_<op>`) are compiled per
//! device by hiprtc and loaded with `hipModuleLoadData`.
//!
//! Execution model: a non-blocking compute stream fed by a worker thread
//! (so `submit` returns promptly and `wait(timeout)` is a real deadline),
//! HIP events for device-side timing, and a separate non-blocking copy
//! stream for host-immediate `read` and `write`.
//!
//! **Status: implemented, not hardware-validated.** The development machine
//! (Apple M4, macOS) has no AMD GPU or ROCm; there `probe` returns
//! `Error::Unavailable`. The hardware tests in `tests/hardware.rs` are
//! `#[ignore]`d: `cargo test -p constellation-hip -- --ignored` on a ROCm
//! machine.
//!
//! Overrides: `CONSTELLATION_HIP_LIB`, `CONSTELLATION_HIPRTC_LIB` (library
//! paths) and `CONSTELLATION_HIP_ARCH` (e.g. `gfx1100`; default = the
//! architecture of each device, as chosen by hiprtc for the current device).

mod api;
mod device;
pub mod kernels;
mod queue;
mod staging;
pub mod util;

pub use device::HipDevice;

use api::*;
use constellation_core::{Backend, BackendKind, Device, DeviceInfo, DeviceKind, Error, Result};
use device::Inner;
use std::ffi::{c_char, c_int};
use std::sync::Arc;

/// Backend entry point registered by `constellation_ffi::default_registry`.
#[derive(Debug, Default)]
pub struct HipBackend;

impl HipBackend {
    pub fn new() -> HipBackend {
        HipBackend
    }
}

/// Boxed backend for registries.
pub fn backend() -> Box<dyn Backend> {
    Box::new(HipBackend::new())
}

impl Backend for HipBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Hip
    }

    fn probe(&self) -> Result<Vec<Arc<dyn Device>>> {
        std::panic::catch_unwind(probe_devices)
            .unwrap_or_else(|_| Err(Error::Internal("HIP probe panicked".into())))
    }

    fn describe(&self) -> String {
        match init_runtime() {
            Ok((rt, count)) => {
                let rtc = Hiprtc::load()
                    .map(|n| format!("hiprtc {}", n.version_string()))
                    .unwrap_or_else(|e| format!("no hiprtc ({e})"));
                format!(
                    "hip: runtime {} ({}), {count} device(s), {rtc}",
                    runtime_version(&rt),
                    rt.path
                )
            }
            Err(e) => format!("hip: {e}"),
        }
    }
}

fn init_runtime() -> Result<(Arc<Runtime>, i32)> {
    let rt = Arc::new(Runtime::load()?);
    // SAFETY: plain runtime call.
    let rc = unsafe { (rt.hip_init)(0) };
    if rc != HIP_SUCCESS {
        return Err(unavailable(format!("hipInit: {}", rt.error_text(rc))));
    }
    let mut count: c_int = 0;
    // SAFETY: out-pointer.
    let rc = unsafe { (rt.hip_get_device_count)(&mut count) };
    if rc == HIP_ERROR_NO_DEVICE || (rc == HIP_SUCCESS && count == 0) {
        return Err(unavailable("runtime loaded but no HIP device present"));
    }
    if rc != HIP_SUCCESS {
        return Err(unavailable(format!(
            "hipGetDeviceCount: {}",
            rt.error_text(rc)
        )));
    }
    Ok((rt, count))
}

/// Raw `hipDriverGetVersion` value (kernel-driver interface version).
fn driver_version(rt: &Runtime) -> String {
    let mut v: c_int = 0;
    // SAFETY: out-pointer.
    if unsafe { (rt.hip_driver_get_version)(&mut v) } == HIP_SUCCESS {
        v.to_string()
    } else {
        "unknown".into()
    }
}

/// HIP runtime version, `major*10_000_000 + minor*100_000 + patch` encoded.
fn runtime_version(rt: &Runtime) -> String {
    let mut v: c_int = 0;
    // SAFETY: out-pointer.
    if unsafe { (rt.hip_runtime_get_version)(&mut v) } == HIP_SUCCESS {
        format!("{}.{}", v / 10_000_000, (v / 100_000) % 100)
    } else {
        "unknown".into()
    }
}

fn probe_devices() -> Result<Vec<Arc<dyn Device>>> {
    let (rt, count) = init_runtime()?;
    let rtc = Hiprtc::load()?;
    let arch = std::env::var("CONSTELLATION_HIP_ARCH").ok();
    let mut devices: Vec<Arc<dyn Device>> = Vec::new();
    let mut errors: Vec<Error> = Vec::new();
    for ordinal in 0..count {
        match open_device(&rt, &rtc, ordinal, arch.as_deref()) {
            Ok(dev) => devices.push(Arc::new(dev)),
            Err(e) => errors.push(e),
        }
    }
    if devices.is_empty() {
        return Err(match errors.len() {
            1 => errors.remove(0),
            _ => unavailable(format!(
                "no usable HIP device: {}",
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

fn attr(rt: &Runtime, ordinal: c_int, a: c_int) -> c_int {
    let mut v: c_int = 0;
    // SAFETY: out-pointer; unknown attributes return an error, mapped to 0.
    if unsafe { (rt.hip_device_get_attribute)(&mut v, a, ordinal) } == HIP_SUCCESS {
        v
    } else {
        0
    }
}

fn open_device(
    rt: &Arc<Runtime>,
    rtc: &Hiprtc,
    ordinal: i32,
    arch: Option<&str>,
) -> Result<HipDevice> {
    let r = rt.as_ref();
    let label = format!("hip:{ordinal}");
    let mut dev: HipDeviceT = 0;
    // SAFETY: out-pointer; ordinal < count.
    r.check(
        unsafe { (r.hip_device_get)(&mut dev, ordinal) },
        &label,
        "hipDeviceGet",
    )?;

    let mut name_buf = [0 as c_char; 256];
    // SAFETY: buffer of the stated length.
    unsafe { (r.hip_device_get_name)(name_buf.as_mut_ptr(), name_buf.len() as c_int, dev) };
    let name = match c_buf_to_string(&name_buf) {
        s if s.is_empty() => format!("AMD HIP device {ordinal}"),
        s => s,
    };
    let mut mem: usize = 0;
    // SAFETY: out-pointer.
    unsafe { (r.hip_device_total_mem)(&mut mem, dev) };

    let major = attr(r, ordinal, ATTR_COMPUTE_CAPABILITY_MAJOR);
    let minor = attr(r, ordinal, ATTR_COMPUTE_CAPABILITY_MINOR);
    let kind = if attr(r, ordinal, ATTR_INTEGRATED) != 0 {
        DeviceKind::IntegratedGpu
    } else {
        DeviceKind::DiscreteGpu
    };

    let mut info = DeviceInfo::new(BackendKind::Hip, kind, name, "AMD", ordinal as u32);
    let mut uuid = HipUuid::default();
    // SAFETY: out-pointer to a 16-byte struct.
    if unsafe { (r.hip_device_get_uuid)(&mut uuid, dev) } == HIP_SUCCESS
        && uuid.bytes.iter().any(|&b| b != 0)
    {
        info.uuid = Some(util::format_uuid("", &uuid.bytes));
    }
    let mut bus = [0 as c_char; 64];
    // SAFETY: buffer of the stated length.
    if unsafe { (r.hip_device_get_pci_bus_id)(bus.as_mut_ptr(), bus.len() as c_int, ordinal) }
        == HIP_SUCCESS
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
        "HIP runtime {} (driver {}), hiprtc {}",
        runtime_version(r),
        driver_version(r),
        rtc.version_string()
    ));
    info.compute_capability = Some(format!("{major}.{minor}"));
    info.memory_bytes = mem as u64;
    info.unified_memory = kind == DeviceKind::IntegratedGpu;
    info.caps.max_buffer_bytes = (mem as u64).max(4);
    info.caps.device_timestamps = true;
    info.caps.async_submit = true;
    info.caps.peak_gflops_hint = util::peak_gflops(
        attr(r, ordinal, ATTR_MULTIPROCESSOR_COUNT),
        util::lanes_per_cu(major),
        attr(r, ordinal, ATTR_CLOCK_RATE_KHZ),
    );
    info.caps.mem_bandwidth_gbs_hint = util::bandwidth_gbs(
        attr(r, ordinal, ATTR_MEMORY_CLOCK_RATE_KHZ),
        attr(r, ordinal, ATTR_MEMORY_BUS_WIDTH),
    );

    // hiprtc targets the current device when no arch is given, so make
    // this device current and compile per device (mixed-arch systems).
    // SAFETY: valid ordinal.
    r.check(
        unsafe { (r.hip_set_device)(ordinal) },
        &label,
        "hipSetDevice",
    )?;
    let code = kernels::compile_code_object(rtc, arch)?;
    let inner = Inner::create(rt.clone(), ordinal, &code, label)?;
    HipDevice::start(info, inner)
}
