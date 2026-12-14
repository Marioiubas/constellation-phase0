//! Dynamically loaded HIP runtime (`libamdhip64` / `amdhip64_*.dll`) and
//! hiprtc. Structural twin of `constellation-cuda/src/api.rs`.
//!
//! Nothing links against ROCm at build time, so the crate compiles on every
//! platform. Every entry point is resolved with `libloading` at probe time;
//! a missing library or symbol becomes `Error::Unavailable`, never a panic.
//! Enum values below are taken from ROCm `hip_runtime_api.h` (HIP 6).

use constellation_core::{BackendKind, Error, Result};
use libloading::Library;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};

pub type HipError = c_int;
pub type HipDeviceT = c_int;
pub type HipModule = *mut c_void;
pub type HipFunction = *mut c_void;
pub type HipStream = *mut c_void;
pub type HipEvent = *mut c_void;
/// `hipDeviceptr_t` is `void*`; stored as an integer address.
pub type HipDevicePtr = u64;

pub const HIP_SUCCESS: HipError = 0;
pub const HIP_ERROR_OUT_OF_MEMORY: HipError = 2;
pub const HIP_ERROR_NO_DEVICE: HipError = 100;
pub const HIP_ERROR_NOT_READY: HipError = 600;
pub const HIP_STREAM_NON_BLOCKING: c_uint = 0x1;

// hipDeviceAttribute_t values (hip_runtime_api.h, HIP >= 5).
pub const ATTR_CLOCK_RATE_KHZ: c_int = 5;
pub const ATTR_INTEGRATED: c_int = 16;
pub const ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 23;
pub const ATTR_MEMORY_BUS_WIDTH: c_int = 59;
pub const ATTR_MEMORY_CLOCK_RATE_KHZ: c_int = 60;
pub const ATTR_COMPUTE_CAPABILITY_MINOR: c_int = 61;
pub const ATTR_MULTIPROCESSOR_COUNT: c_int = 63;

pub const HIPRTC_SUCCESS: c_int = 0;

/// Opaque `hipUUID` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct HipUuid {
    pub bytes: [u8; 16],
}

/// Struct of function pointers plus a loader resolving every symbol from
/// one `Library`, which is kept alive inside the struct.
macro_rules! dyn_api {
    ($name:ident { $( $field:ident = $sym:literal : fn($($arg:ty),*) -> $ret:ty ;)* }) => {
        pub struct $name {
            _lib: Library,
            pub path: String,
            $( pub $field: unsafe extern "C" fn($($arg),*) -> $ret, )*
        }

        impl $name {
            /// # Safety
            /// `lib` must declare these symbols with exactly these signatures.
            unsafe fn from_library(lib: Library, path: String) -> std::result::Result<Self, String> {
                $(
                    // SAFETY: signature guaranteed by the caller; `lib` is
                    // stored in the same struct and outlives the copy.
                    let $field = unsafe {
                        *lib.get::<unsafe extern "C" fn($($arg),*) -> $ret>($sym)
                            .map_err(|e| format!("{path}: missing symbol {}: {e}", $sym))?
                    };
                )*
                Ok($name { _lib: lib, path, $( $field, )* })
            }
        }
    };
}

dyn_api!(Runtime {
    hip_init = "hipInit": fn(c_uint) -> HipError;
    hip_driver_get_version = "hipDriverGetVersion": fn(*mut c_int) -> HipError;
    hip_runtime_get_version = "hipRuntimeGetVersion": fn(*mut c_int) -> HipError;
    hip_get_error_string = "hipGetErrorString": fn(HipError) -> *const c_char;
    hip_get_device_count = "hipGetDeviceCount": fn(*mut c_int) -> HipError;
    hip_device_get = "hipDeviceGet": fn(*mut HipDeviceT, c_int) -> HipError;
    hip_device_get_name = "hipDeviceGetName": fn(*mut c_char, c_int, HipDeviceT) -> HipError;
    hip_device_total_mem = "hipDeviceTotalMem": fn(*mut usize, HipDeviceT) -> HipError;
    hip_device_get_attribute = "hipDeviceGetAttribute": fn(*mut c_int, c_int, c_int) -> HipError;
    hip_device_get_uuid = "hipDeviceGetUuid": fn(*mut HipUuid, HipDeviceT) -> HipError;
    hip_device_get_pci_bus_id = "hipDeviceGetPCIBusId": fn(*mut c_char, c_int, c_int) -> HipError;
    hip_set_device = "hipSetDevice": fn(c_int) -> HipError;
    hip_module_load_data = "hipModuleLoadData": fn(*mut HipModule, *const c_void) -> HipError;
    hip_module_get_function = "hipModuleGetFunction": fn(*mut HipFunction, HipModule, *const c_char) -> HipError;
    hip_module_unload = "hipModuleUnload": fn(HipModule) -> HipError;
    hip_malloc = "hipMalloc": fn(*mut *mut c_void, usize) -> HipError;
    hip_free = "hipFree": fn(*mut c_void) -> HipError;
    hip_host_malloc = "hipHostMalloc": fn(*mut *mut c_void, usize, c_uint) -> HipError;
    hip_host_free = "hipHostFree": fn(*mut c_void) -> HipError;
    hip_memcpy_htod_async = "hipMemcpyHtoDAsync": fn(*mut c_void, *const c_void, usize, HipStream) -> HipError;
    hip_memcpy_dtoh_async = "hipMemcpyDtoHAsync": fn(*mut c_void, *mut c_void, usize, HipStream) -> HipError;
    hip_stream_create_with_flags = "hipStreamCreateWithFlags": fn(*mut HipStream, c_uint) -> HipError;
    hip_stream_destroy = "hipStreamDestroy": fn(HipStream) -> HipError;
    hip_stream_query = "hipStreamQuery": fn(HipStream) -> HipError;
    hip_stream_synchronize = "hipStreamSynchronize": fn(HipStream) -> HipError;
    hip_event_create = "hipEventCreate": fn(*mut HipEvent) -> HipError;
    hip_event_record = "hipEventRecord": fn(HipEvent, HipStream) -> HipError;
    hip_event_synchronize = "hipEventSynchronize": fn(HipEvent) -> HipError;
    hip_event_elapsed_time = "hipEventElapsedTime": fn(*mut f32, HipEvent, HipEvent) -> HipError;
    hip_event_destroy = "hipEventDestroy": fn(HipEvent) -> HipError;
    hip_module_launch_kernel = "hipModuleLaunchKernel": fn(HipFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, HipStream, *mut *mut c_void, *mut *mut c_void) -> HipError;
});

dyn_api!(Hiprtc {
    version = "hiprtcVersion": fn(*mut c_int, *mut c_int) -> c_int;
    create_program = "hiprtcCreateProgram": fn(*mut *mut c_void, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int;
    compile_program = "hiprtcCompileProgram": fn(*mut c_void, c_int, *const *const c_char) -> c_int;
    get_program_log_size = "hiprtcGetProgramLogSize": fn(*mut c_void, *mut usize) -> c_int;
    get_program_log = "hiprtcGetProgramLog": fn(*mut c_void, *mut c_char) -> c_int;
    get_code_size = "hiprtcGetCodeSize": fn(*mut c_void, *mut usize) -> c_int;
    get_code = "hiprtcGetCode": fn(*mut c_void, *mut c_char) -> c_int;
    destroy_program = "hiprtcDestroyProgram": fn(*mut *mut c_void) -> c_int;
});

/// Candidate file names for the HIP runtime. `CONSTELLATION_HIP_LIB`
/// overrides the search.
pub fn runtime_candidates() -> Vec<String> {
    let mut v = env_override("CONSTELLATION_HIP_LIB");
    if cfg!(windows) {
        v.extend([
            "amdhip64_6.dll".into(),
            "amdhip64_7.dll".into(),
            "amdhip64.dll".into(),
        ]);
    } else if cfg!(target_os = "macos") {
        // ROCm does not exist on macOS; listed so probing fails cleanly.
        v.push("libamdhip64.dylib".into());
    } else {
        for name in [
            "libamdhip64.so",
            "libamdhip64.so.7",
            "libamdhip64.so.6",
            "libamdhip64.so.5",
            "/opt/rocm/lib/libamdhip64.so",
        ] {
            v.push(name.into());
        }
    }
    v
}

/// Candidate file names for hiprtc. `CONSTELLATION_HIPRTC_LIB` overrides.
pub fn hiprtc_candidates() -> Vec<String> {
    let mut v = env_override("CONSTELLATION_HIPRTC_LIB");
    if cfg!(windows) {
        for name in [
            "hiprtc0700.dll",
            "hiprtc0602.dll",
            "hiprtc0601.dll",
            "hiprtc0600.dll",
            "hiprtc.dll",
        ] {
            v.push(name.into());
        }
    } else if cfg!(target_os = "macos") {
        v.push("libhiprtc.dylib".into());
    } else {
        for name in [
            "libhiprtc.so",
            "libhiprtc.so.7",
            "libhiprtc.so.6",
            "libhiprtc.so.5",
            "/opt/rocm/lib/libhiprtc.so",
        ] {
            v.push(name.into());
        }
    }
    v
}

fn env_override(var: &str) -> Vec<String> {
    std::env::var(var)
        .ok()
        .filter(|s| !s.is_empty())
        .into_iter()
        .collect()
}

fn open_first(candidates: &[String]) -> std::result::Result<(Library, String), String> {
    let mut errors = Vec::new();
    for name in candidates {
        // SAFETY: loading the documented ROCm libraries runs their
        // initialisers only.
        match unsafe { Library::new(name.as_str()) } {
            Ok(lib) => return Ok((lib, name.clone())),
            Err(e) => errors.push(format!("{name}: {e}")),
        }
    }
    Err(format!("no loadable library ({})", errors.join("; ")))
}

impl Runtime {
    pub fn load() -> Result<Runtime> {
        let (lib, path) = open_first(&runtime_candidates())
            .map_err(|e| unavailable(format!("libamdhip64: {e}")))?;
        // SAFETY: the library is the HIP runtime; signatures match the header.
        unsafe { Runtime::from_library(lib, path) }.map_err(unavailable)
    }

    pub fn error_text(&self, code: HipError) -> String {
        // SAFETY: returns a static NUL-terminated string (or null).
        let p = unsafe { (self.hip_get_error_string)(code) };
        if p.is_null() {
            format!("hipError {code}")
        } else {
            // SAFETY: non-null static string owned by the runtime.
            let s = unsafe { CStr::from_ptr(p) }.to_string_lossy();
            format!("{s} (hipError {code})")
        }
    }

    pub fn check(&self, code: HipError, device: &str, what: &str) -> Result<()> {
        if code == HIP_SUCCESS {
            Ok(())
        } else {
            Err(Error::device(
                device,
                format!("{what}: {}", self.error_text(code)),
            ))
        }
    }
}

impl Hiprtc {
    pub fn load() -> Result<Hiprtc> {
        let (lib, path) =
            open_first(&hiprtc_candidates()).map_err(|e| unavailable(format!("hiprtc: {e}")))?;
        // SAFETY: the library is hiprtc; signatures match hiprtc.h.
        unsafe { Hiprtc::from_library(lib, path) }.map_err(unavailable)
    }

    pub fn version_string(&self) -> String {
        let (mut major, mut minor) = (0, 0);
        // SAFETY: two out-pointers.
        unsafe { (self.version)(&mut major, &mut minor) };
        format!("{major}.{minor}")
    }
}

pub fn unavailable(reason: impl Into<String>) -> Error {
    Error::unavailable(BackendKind::Hip, reason)
}

pub fn c_buf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).trim().to_string()
}
