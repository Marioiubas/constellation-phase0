//! Minimal hand-written Level Zero (oneAPI `ze_api.h`, v1.x) FFI, loaded at
//! runtime from `ze_loader` with `libloading`. Only the entry points the
//! backend uses are declared. Every descriptor struct carries a trailing
//! reserved area so that a newer driver writing a slightly larger struct
//! (or a layout slip on our side) cannot overrun the allocation.

use libloading::Library;
use std::ffi::{c_char, c_void};

pub type ZeResult = u32;
pub const ZE_RESULT_SUCCESS: ZeResult = 0;
pub const ZE_RESULT_NOT_READY: ZeResult = 1;

/// An opaque Level Zero handle (driver, device, context, queue, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct H(pub *mut c_void);
// SAFETY: Level Zero handles are thread-agnostic identifiers; the backend
// serialises use of the non-thread-safe objects (command lists, kernels) on
// its queue thread.
unsafe impl Send for H {}
unsafe impl Sync for H {}

impl H {
    pub const NULL: H = H(std::ptr::null_mut());
}

// ze_structure_type_t values.
pub const STYPE_COMMAND_QUEUE_GROUP_PROPERTIES: u32 = 0x6;
pub const STYPE_DEVICE_PROPERTIES: u32 = 0x3;
pub const STYPE_DEVICE_MEMORY_PROPERTIES: u32 = 0x7;
pub const STYPE_CONTEXT_DESC: u32 = 0xd;
pub const STYPE_COMMAND_QUEUE_DESC: u32 = 0xe;
pub const STYPE_COMMAND_LIST_DESC: u32 = 0xf;
pub const STYPE_FENCE_DESC: u32 = 0x12;
pub const STYPE_DEVICE_MEM_ALLOC_DESC: u32 = 0x15;
pub const STYPE_HOST_MEM_ALLOC_DESC: u32 = 0x16;
pub const STYPE_MODULE_DESC: u32 = 0x1b;
pub const STYPE_KERNEL_DESC: u32 = 0x1d;
pub const STYPE_PCI_EXT_PROPERTIES: u32 = 0x0001_0008;

pub const ZE_INIT_FLAG_GPU_ONLY: u32 = 1;
pub const ZE_DEVICE_TYPE_GPU: u32 = 1;
pub const ZE_DEVICE_PROPERTY_FLAG_INTEGRATED: u32 = 1;
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE: u32 = 1;
pub const ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS: u32 = 2;
pub const ZE_MODULE_FORMAT_IL_SPIRV: u32 = 0;

const RESERVED: usize = 256;

#[repr(C)]
pub struct DeviceProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub device_type: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub flags: u32,
    pub subdevice_id: u32,
    pub core_clock_rate: u32,
    pub max_mem_alloc_size: u64,
    pub max_hardware_contexts: u32,
    pub max_command_queue_priority: u32,
    pub num_threads_per_eu: u32,
    pub physical_eu_simd_width: u32,
    pub num_eus_per_subslice: u32,
    pub num_subslices_per_slice: u32,
    pub num_slices: u32,
    pub timer_resolution: u64,
    pub timestamp_valid_bits: u32,
    pub kernel_timestamp_valid_bits: u32,
    pub uuid: [u8; 16],
    pub name: [c_char; 256],
    pub _reserved: [u8; RESERVED],
}

/// Passed to the driver as an array, so its size is the stride: no
/// `_reserved` tail here.
#[repr(C)]
pub struct MemoryProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub flags: u32,
    pub max_clock_rate: u32,
    pub max_bus_width: u32,
    pub total_size: u64,
    pub name: [c_char; 256],
}

/// Passed to the driver as an array, so its size is the stride: no
/// `_reserved` tail here.
#[repr(C)]
pub struct QueueGroupProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub flags: u32,
    pub max_memory_fill_pattern_size: usize,
    pub num_queues: u32,
}

#[repr(C)]
pub struct PciAddress {
    pub domain: u32,
    pub bus: u32,
    pub device: u32,
    pub function: u32,
}

#[repr(C)]
pub struct PciExtProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub address: PciAddress,
    pub gen_version: i32,
    pub width: i32,
    pub max_bandwidth: i64,
    pub _reserved: [u8; RESERVED],
}

#[repr(C)]
pub struct ContextDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

#[repr(C)]
pub struct CommandQueueDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub ordinal: u32,
    pub index: u32,
    pub flags: u32,
    pub mode: u32,
    pub priority: u32,
}

#[repr(C)]
pub struct CommandListDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub command_queue_group_ordinal: u32,
    pub flags: u32,
}

#[repr(C)]
pub struct FenceDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

#[repr(C)]
pub struct DeviceMemAllocDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub ordinal: u32,
}

#[repr(C)]
pub struct HostMemAllocDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

#[repr(C)]
pub struct ModuleDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub format: u32,
    pub input_size: usize,
    pub p_input_module: *const u8,
    pub p_build_flags: *const c_char,
    pub p_constants: *const c_void,
}

#[repr(C)]
pub struct KernelDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub p_kernel_name: *const c_char,
}

#[repr(C)]
pub struct GroupCount {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

/// Zero-initialised descriptor with `stype` set.
///
/// # Safety
/// `T` must be a plain `repr(C)` struct for which all-zero bytes are valid
/// (true for every struct in this module) whose first field is `stype: u32`.
pub unsafe fn zeroed_with_stype<T>(stype: u32) -> T {
    // SAFETY: per the function contract.
    unsafe {
        let mut v: T = std::mem::zeroed();
        (&mut v as *mut T).cast::<u32>().write(stype);
        v
    }
}

macro_rules! api {
    ($( $field:ident : $sym:literal => fn($($arg:ty),*) ; )*) => {
        /// The loaded entry points. Field = function pointer.
        #[allow(non_snake_case)]
        pub struct Api {
            _lib: Library,
            $( pub $field: unsafe extern "C" fn($($arg),*) -> ZeResult, )*
            pub zeDevicePciGetPropertiesExt:
                Option<unsafe extern "C" fn(H, *mut PciExtProperties) -> ZeResult>,
        }

        impl Api {
            /// # Safety
            /// Calls into the platform loader to open `ze_loader`.
            #[allow(non_snake_case)]
            pub unsafe fn load() -> Result<Api, String> {
                let mut last = String::from("no candidate library name");
                for name in LIB_NAMES {
                    // SAFETY: opening the system Level Zero loader.
                    match unsafe { Library::new(*name) } {
                        Ok(lib) => {
                            // SAFETY: symbol types match ze_api.h v1.x.
                            unsafe {
                                $( let $field = *lib
                                    .get::<unsafe extern "C" fn($($arg),*) -> ZeResult>($sym)
                                    .map_err(|e| format!("{}: {e}", String::from_utf8_lossy($sym)))?; )*
                                let zeDevicePciGetPropertiesExt = lib
                                    .get::<unsafe extern "C" fn(H, *mut PciExtProperties) -> ZeResult>(
                                        b"zeDevicePciGetPropertiesExt\0",
                                    )
                                    .ok()
                                    .map(|s| *s);
                                return Ok(Api { _lib: lib, $( $field, )* zeDevicePciGetPropertiesExt });
                            }
                        }
                        Err(e) => last = format!("{name}: {e}"),
                    }
                }
                Err(last)
            }
        }
    };
}

#[cfg(windows)]
const LIB_NAMES: &[&str] = &["ze_loader.dll"];
#[cfg(target_os = "macos")]
const LIB_NAMES: &[&str] = &["libze_loader.dylib", "libze_loader.1.dylib"];
#[cfg(all(unix, not(target_os = "macos")))]
const LIB_NAMES: &[&str] = &["libze_loader.so.1", "libze_loader.so"];

api! {
    zeInit: b"zeInit\0" => fn(u32);
    zeDriverGet: b"zeDriverGet\0" => fn(*mut u32, *mut H);
    zeDriverGetApiVersion: b"zeDriverGetApiVersion\0" => fn(H, *mut u32);
    zeDeviceGet: b"zeDeviceGet\0" => fn(H, *mut u32, *mut H);
    zeDeviceGetProperties: b"zeDeviceGetProperties\0" => fn(H, *mut DeviceProperties);
    zeDeviceGetMemoryProperties: b"zeDeviceGetMemoryProperties\0" => fn(H, *mut u32, *mut MemoryProperties);
    zeDeviceGetCommandQueueGroupProperties: b"zeDeviceGetCommandQueueGroupProperties\0" => fn(H, *mut u32, *mut QueueGroupProperties);
    zeContextCreate: b"zeContextCreate\0" => fn(H, *const ContextDesc, *mut H);
    zeContextDestroy: b"zeContextDestroy\0" => fn(H);
    zeCommandQueueCreate: b"zeCommandQueueCreate\0" => fn(H, H, *const CommandQueueDesc, *mut H);
    zeCommandQueueDestroy: b"zeCommandQueueDestroy\0" => fn(H);
    zeCommandQueueExecuteCommandLists: b"zeCommandQueueExecuteCommandLists\0" => fn(H, u32, *const H, H);
    zeCommandQueueSynchronize: b"zeCommandQueueSynchronize\0" => fn(H, u64);
    zeCommandListCreate: b"zeCommandListCreate\0" => fn(H, H, *const CommandListDesc, *mut H);
    zeCommandListDestroy: b"zeCommandListDestroy\0" => fn(H);
    zeCommandListClose: b"zeCommandListClose\0" => fn(H);
    zeCommandListReset: b"zeCommandListReset\0" => fn(H);
    zeCommandListAppendLaunchKernel: b"zeCommandListAppendLaunchKernel\0" => fn(H, H, *const GroupCount, H, u32, *mut H);
    zeCommandListAppendBarrier: b"zeCommandListAppendBarrier\0" => fn(H, H, u32, *mut H);
    zeFenceCreate: b"zeFenceCreate\0" => fn(H, *const FenceDesc, *mut H);
    zeFenceDestroy: b"zeFenceDestroy\0" => fn(H);
    zeFenceHostSynchronize: b"zeFenceHostSynchronize\0" => fn(H, u64);
    zeFenceReset: b"zeFenceReset\0" => fn(H);
    zeMemAllocShared: b"zeMemAllocShared\0" => fn(H, *const DeviceMemAllocDesc, *const HostMemAllocDesc, usize, usize, H, *mut *mut c_void);
    zeMemFree: b"zeMemFree\0" => fn(H, *mut c_void);
    zeModuleCreate: b"zeModuleCreate\0" => fn(H, H, *const ModuleDesc, *mut H, *mut H);
    zeModuleDestroy: b"zeModuleDestroy\0" => fn(H);
    zeModuleBuildLogGetString: b"zeModuleBuildLogGetString\0" => fn(H, *mut usize, *mut c_char);
    zeModuleBuildLogDestroy: b"zeModuleBuildLogDestroy\0" => fn(H);
    zeKernelCreate: b"zeKernelCreate\0" => fn(H, *const KernelDesc, *mut H);
    zeKernelDestroy: b"zeKernelDestroy\0" => fn(H);
    zeKernelSetGroupSize: b"zeKernelSetGroupSize\0" => fn(H, u32, u32, u32);
    zeKernelSetArgumentValue: b"zeKernelSetArgumentValue\0" => fn(H, u32, usize, *const c_void);
}

/// Map a non-success `ze_result_t` to a readable name.
pub fn result_name(r: ZeResult) -> String {
    let s = match r {
        0x1 => "ZE_RESULT_NOT_READY",
        0x7000_0001 => "ZE_RESULT_ERROR_DEVICE_LOST",
        0x7000_0002 => "ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY",
        0x7000_0003 => "ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY",
        0x7000_0004 => "ZE_RESULT_ERROR_MODULE_BUILD_FAILURE",
        0x7800_0001 => "ZE_RESULT_ERROR_UNINITIALIZED",
        0x7800_0003 => "ZE_RESULT_ERROR_UNSUPPORTED_FEATURE",
        0x7800_0004 => "ZE_RESULT_ERROR_INVALID_ARGUMENT",
        0x7800_0007 => "ZE_RESULT_ERROR_INVALID_SIZE",
        0x7800_0011 => "ZE_RESULT_ERROR_INVALID_KERNEL_NAME",
        0x7800_0013 => "ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX",
        0x7800_0014 => "ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_SIZE",
        _ => return format!("ze_result_t 0x{r:x}"),
    };
    s.to_string()
}

pub fn is_oom(r: ZeResult) -> bool {
    r == 0x7000_0002 || r == 0x7000_0003
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn struct_layouts_match_ze_api_h() {
        use std::mem::offset_of;
        assert_eq!(offset_of!(DeviceProperties, max_mem_alloc_size), 40);
        assert_eq!(offset_of!(DeviceProperties, timer_resolution), 80);
        assert_eq!(offset_of!(DeviceProperties, uuid), 96);
        assert_eq!(offset_of!(DeviceProperties, name), 112);
        assert_eq!(offset_of!(MemoryProperties, total_size), 32);
        assert_eq!(offset_of!(QueueGroupProperties, num_queues), 32);
        assert_eq!(std::mem::size_of::<ModuleDesc>(), 56);
        assert_eq!(std::mem::size_of::<CommandQueueDesc>(), 40);
        assert_eq!(std::mem::size_of::<GroupCount>(), 12);
        // Array elements: a wrong stride hides every element after the first.
        assert_eq!(std::mem::size_of::<QueueGroupProperties>(), 40);
        assert_eq!(std::mem::size_of::<MemoryProperties>(), 296);
    }

    #[test]
    fn result_names() {
        assert_eq!(result_name(0x7000_0001), "ZE_RESULT_ERROR_DEVICE_LOST");
        assert!(result_name(0x1234).contains("0x1234"));
        assert!(is_oom(0x7000_0003));
    }
}
