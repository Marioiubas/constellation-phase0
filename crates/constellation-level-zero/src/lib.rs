//! Intel Level Zero backend: ze_loader loaded dynamically; kernels are
//! OpenCL-flavoured SPIR-V (Capability Kernel, Addresses + Physical64,
//! OpEntryPoint Kernel, CrossWorkgroup pointer args set with
//! zeKernelSetArgumentValue) generated in Rust by [`kernels::opencl_spirv`].
//! NOT the WGSL/naga SPIR-V (that is Vulkan-flavoured and a Level Zero
//! driver rejects it). `kernels/ops.cl` is the equivalent OpenCL C source,
//! kept as documentation / for offline `ocloc` builds (not built here).
//!
//! Runtime path: `zeInit(GPU_ONLY)` → `zeDriverGet` → `zeDeviceGet` (GPU
//! devices) → per device a context, an asynchronous compute command queue,
//! USM shared buffers (`zeMemAllocShared`), modules from SPIR-V
//! (`zeModuleCreate`), and one command list + fence per submission on a
//! queue thread.
//!
//! Status: implemented, NOT hardware-validated on the development Mac (no
//! Level Zero loader); see docs/runtime/STATUS.md.

pub mod device;
pub mod kernels;
pub mod queue;
pub mod worker;
pub mod ze;

pub use device::LevelZeroDevice;

use constellation_core::{Backend, BackendKind, Device, DeviceInfo, DeviceKind, Error, Result};
use std::ffi::CStr;
use std::sync::{Arc, OnceLock};
use ze::{Api, H};

/// Backend entry point registered by `constellation_ffi::default_registry`.
#[derive(Debug, Default)]
pub struct LevelZeroBackend;

impl LevelZeroBackend {
    pub fn new() -> LevelZeroBackend {
        LevelZeroBackend
    }
}

/// Boxed backend for registries.
pub fn backend() -> Box<dyn Backend> {
    Box::new(LevelZeroBackend::new())
}

fn unavailable(reason: impl Into<String>) -> Error {
    Error::unavailable(BackendKind::LevelZero, reason)
}

/// Load the loader and call `zeInit` once per process.
fn api() -> Result<Arc<Api>> {
    static API: OnceLock<std::result::Result<Arc<Api>, String>> = OnceLock::new();
    API.get_or_init(|| {
        // SAFETY: opens the system loader; symbol types match ze_api.h.
        let api = unsafe { Api::load() }.map_err(|e| format!("ze_loader not found: {e}"))?;
        // SAFETY: zeInit may be called repeatedly; GPU-only drivers.
        let r = unsafe { (api.zeInit)(ze::ZE_INIT_FLAG_GPU_ONLY) };
        if r != ze::ZE_RESULT_SUCCESS {
            return Err(format!("zeInit: {}", ze::result_name(r)));
        }
        Ok(Arc::new(api))
    })
    .clone()
    .map_err(unavailable)
}

/// Query helper for the "count, then fill" Level Zero enumeration pattern.
unsafe fn enumerate_handles(f: impl Fn(*mut u32, *mut H) -> ze::ZeResult) -> Result<Vec<H>> {
    let mut count = 0u32;
    let r = f(&mut count, std::ptr::null_mut());
    if r != ze::ZE_RESULT_SUCCESS {
        return Err(unavailable(ze::result_name(r)));
    }
    let mut v = vec![H::NULL; count as usize];
    let r = f(&mut count, v.as_mut_ptr());
    if r != ze::ZE_RESULT_SUCCESS {
        return Err(unavailable(ze::result_name(r)));
    }
    v.truncate(count as usize);
    Ok(v)
}

/// Describe one device; returns `None` for non-GPU devices or devices
/// without a compute queue group.
fn describe(api: &Api, driver: H, dev: H, ordinal: u32) -> Option<(DeviceInfo, u32)> {
    // SAFETY: zero-initialised repr(C) descriptors with stype set; handles
    // from this driver.
    unsafe {
        let mut props: ze::DeviceProperties = ze::zeroed_with_stype(ze::STYPE_DEVICE_PROPERTIES);
        if (api.zeDeviceGetProperties)(dev, &mut props) != 0
            || props.device_type != ze::ZE_DEVICE_TYPE_GPU
        {
            return None;
        }
        let mut ngroups = 0u32;
        (api.zeDeviceGetCommandQueueGroupProperties)(dev, &mut ngroups, std::ptr::null_mut());
        let mut groups: Vec<ze::QueueGroupProperties> = (0..ngroups)
            .map(|_| ze::zeroed_with_stype(ze::STYPE_COMMAND_QUEUE_GROUP_PROPERTIES))
            .collect();
        (api.zeDeviceGetCommandQueueGroupProperties)(dev, &mut ngroups, groups.as_mut_ptr());
        let compute = groups
            .iter()
            .position(|g| g.flags & ze::ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE != 0)?;

        let name = CStr::from_ptr(props.name.as_ptr())
            .to_string_lossy()
            .into_owned();
        let integrated = props.flags & ze::ZE_DEVICE_PROPERTY_FLAG_INTEGRATED != 0;
        let kind = if integrated {
            DeviceKind::IntegratedGpu
        } else {
            DeviceKind::DiscreteGpu
        };
        let vendor = if props.vendor_id == 0x8086 {
            "Intel"
        } else {
            "unknown"
        };
        let mut info = DeviceInfo::new(BackendKind::LevelZero, kind, name, vendor, ordinal);
        let uuid = uuid_string(&props.uuid);
        info.uuid = Some(uuid.clone());
        info.physical_id = Some(format!("uuid:{uuid}"));
        if let Some(pci_fn) = api.zeDevicePciGetPropertiesExt {
            let mut pci: ze::PciExtProperties = ze::zeroed_with_stype(ze::STYPE_PCI_EXT_PROPERTIES);
            if pci_fn(dev, &mut pci) == 0 {
                let a = &pci.address;
                info.physical_id = Some(format!(
                    "pci:{:04x}:{:02x}:{:02x}.{:x}",
                    a.domain, a.bus, a.device, a.function
                ));
            }
        }
        let mut api_ver = 0u32;
        if (api.zeDriverGetApiVersion)(driver, &mut api_ver) == 0 {
            info.driver = Some(format!("Level Zero {}.{}", api_ver >> 16, api_ver & 0xffff));
        }
        info.compute_capability = Some(format!("0x{:04x}", props.device_id));
        let mut nmem = 0u32;
        (api.zeDeviceGetMemoryProperties)(dev, &mut nmem, std::ptr::null_mut());
        let mut mems: Vec<ze::MemoryProperties> = (0..nmem)
            .map(|_| ze::zeroed_with_stype(ze::STYPE_DEVICE_MEMORY_PROPERTIES))
            .collect();
        (api.zeDeviceGetMemoryProperties)(dev, &mut nmem, mems.as_mut_ptr());
        info.memory_bytes = mems.iter().take(nmem as usize).map(|m| m.total_size).sum();
        info.unified_memory = integrated;
        info.caps.max_buffer_bytes = props.max_mem_alloc_size;
        info.caps.device_timestamps = false;
        info.caps.async_submit = true;
        let eus = u64::from(props.num_slices)
            * u64::from(props.num_subslices_per_slice)
            * u64::from(props.num_eus_per_subslice);
        // EUs x SIMD width x 2 (FMA) x clock (MHz) -> GFLOP/s seed only.
        info.caps.peak_gflops_hint = (eus * u64::from(props.physical_eu_simd_width) * 2) as f64
            * f64::from(props.core_clock_rate)
            / 1000.0;
        Some((info, compute as u32))
    }
}

fn uuid_string(u: &[u8; 16]) -> String {
    let h: String = u.iter().map(|b| format!("{b:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &h[0..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..32]
    )
}

impl Backend for LevelZeroBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::LevelZero
    }

    fn probe(&self) -> Result<Vec<Arc<dyn Device>>> {
        let api = api()?;
        // SAFETY: enumeration calls with valid out-pointers.
        let drivers = unsafe { enumerate_handles(|c, p| (api.zeDriverGet)(c, p))? };
        let mut devices: Vec<Arc<dyn Device>> = Vec::new();
        let mut errors = Vec::new();
        let mut ordinal = 0u32;
        for drv in drivers {
            // SAFETY: as above.
            let devs = match unsafe { enumerate_handles(|c, p| (api.zeDeviceGet)(drv, c, p)) } {
                Ok(d) => d,
                Err(e) => {
                    errors.push(e.to_string());
                    continue;
                }
            };
            for dev in devs {
                let Some((info, queue_ordinal)) = describe(&api, drv, dev, ordinal) else {
                    continue;
                };
                ordinal += 1;
                let made =
                    device::ZeContext::new(api.clone(), drv, dev, queue_ordinal, info.name.clone())
                        .and_then(|ctx| LevelZeroDevice::new(info.clone(), ctx));
                match made {
                    Ok(d) => devices.push(Arc::new(d)),
                    Err(e) => errors.push(format!("{}: {e}", info.name)),
                }
            }
        }
        if devices.is_empty() {
            let why = if errors.is_empty() {
                "no Level Zero GPU device".to_string()
            } else {
                errors.join("; ")
            };
            return Err(unavailable(why));
        }
        Ok(devices)
    }

    fn describe(&self) -> String {
        "level-zero (ze_loader, runtime-loaded; OpenCL SPIR-V via rspirv)".to_string()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn uuid_format() {
        let u: [u8; 16] = core::array::from_fn(|i| i as u8);
        assert_eq!(
            super::uuid_string(&u),
            "00010203-0405-0607-0809-0a0b0c0d0e0f"
        );
    }
}
