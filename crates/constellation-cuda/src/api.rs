//! Dynamically loaded CUDA driver API (`libcuda`) and NVRTC (`libnvrtc`).
//!
//! Nothing links against CUDA at build time, so this crate compiles on every
//! platform (including macOS, where CUDA does not exist). Every entry point
//! is resolved with `libloading` at probe time; a missing library or symbol
//! becomes `Error::Unavailable`, never a panic.
//!
//! Only the `_v2` entry points that the CUDA headers map the plain names to
//! are used (`cuMemAlloc_v2`, `cuMemFree_v2`, ...), so the ABI matches what
//! a program compiled with the CUDA 11/12/13 headers would call.

use constellation_core::{BackendKind, Error, Result};
use libloading::Library;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuDevicePtr = u64;

pub const CUDA_SUCCESS: CuResult = 0;
pub const CUDA_ERROR_OUT_OF_MEMORY: CuResult = 2;
pub const CUDA_ERROR_NO_DEVICE: CuResult = 100;
pub const CUDA_ERROR_NOT_READY: CuResult = 600;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
pub const CU_EVENT_DEFAULT: c_uint = 0x0;

// CUdevice_attribute values (cuda.h; stable since CUDA 4).
pub const ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
pub const ATTR_CLOCK_RATE_KHZ: c_int = 13;
pub const ATTR_INTEGRATED: c_int = 18;
pub const ATTR_MEMORY_CLOCK_RATE_KHZ: c_int = 36;
pub const ATTR_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
pub const ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const ATTR_COMPUTE_CAPABILITY_MINOR: c_int = 76;

pub const NVRTC_SUCCESS: c_int = 0;
/// `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`: PTX newer than the driver's JIT.
pub const CUDA_ERROR_UNSUPPORTED_PTX_VERSION: CuResult = 222;

/// Opaque `CUuuid` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CuUuid {
    pub bytes: [u8; 16],
}

/// Generates a struct of function pointers plus a loader resolving every
/// symbol from one `Library`. The library is kept alive inside the struct,
/// so the copied function pointers stay valid for the struct's lifetime.
macro_rules! dyn_api {
    ($name:ident { $( $field:ident = $sym:literal : fn($($arg:ty),*) -> $ret:ty ;)* }) => {
        pub struct $name {
            _lib: Library,
            pub path: String,
            $( pub $field: unsafe extern "C" fn($($arg),*) -> $ret, )*
        }

        impl $name {
            /// Resolve every symbol from `lib`.
            ///
            /// # Safety
            /// `lib` must be the vendor library declaring these symbols with
            /// exactly these C signatures.
            unsafe fn from_library(lib: Library, path: String) -> std::result::Result<Self, String> {
                $(
                    // SAFETY: the caller guarantees the signature; the
                    // function pointer is copied out and `lib` is stored in
                    // the same struct, so it outlives every copy.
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

dyn_api!(Driver {
    cu_init = "cuInit": fn(c_uint) -> CuResult;
    cu_driver_get_version = "cuDriverGetVersion": fn(*mut c_int) -> CuResult;
    cu_get_error_string = "cuGetErrorString": fn(CuResult, *mut *const c_char) -> CuResult;
    cu_device_get_count = "cuDeviceGetCount": fn(*mut c_int) -> CuResult;
    cu_device_get = "cuDeviceGet": fn(*mut CuDevice, c_int) -> CuResult;
    cu_device_get_name = "cuDeviceGetName": fn(*mut c_char, c_int, CuDevice) -> CuResult;
    cu_device_total_mem = "cuDeviceTotalMem_v2": fn(*mut usize, CuDevice) -> CuResult;
    cu_device_get_attribute = "cuDeviceGetAttribute": fn(*mut c_int, c_int, CuDevice) -> CuResult;
    cu_device_get_uuid = "cuDeviceGetUuid": fn(*mut CuUuid, CuDevice) -> CuResult;
    cu_device_get_pci_bus_id = "cuDeviceGetPCIBusId": fn(*mut c_char, c_int, CuDevice) -> CuResult;
    cu_primary_ctx_retain = "cuDevicePrimaryCtxRetain": fn(*mut CuContext, CuDevice) -> CuResult;
    cu_primary_ctx_release = "cuDevicePrimaryCtxRelease_v2": fn(CuDevice) -> CuResult;
    cu_ctx_set_current = "cuCtxSetCurrent": fn(CuContext) -> CuResult;
    cu_module_load_data = "cuModuleLoadData": fn(*mut CuModule, *const c_void) -> CuResult;
    cu_module_get_function = "cuModuleGetFunction": fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
    cu_module_unload = "cuModuleUnload": fn(CuModule) -> CuResult;
    cu_mem_alloc = "cuMemAlloc_v2": fn(*mut CuDevicePtr, usize) -> CuResult;
    cu_mem_free = "cuMemFree_v2": fn(CuDevicePtr) -> CuResult;
    cu_mem_host_alloc = "cuMemHostAlloc": fn(*mut *mut c_void, usize, c_uint) -> CuResult;
    cu_mem_free_host = "cuMemFreeHost": fn(*mut c_void) -> CuResult;
    cu_memcpy_htod_async = "cuMemcpyHtoDAsync_v2": fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult;
    cu_memcpy_dtoh_async = "cuMemcpyDtoHAsync_v2": fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult;
    cu_stream_create = "cuStreamCreate": fn(*mut CuStream, c_uint) -> CuResult;
    cu_stream_destroy = "cuStreamDestroy_v2": fn(CuStream) -> CuResult;
    cu_stream_query = "cuStreamQuery": fn(CuStream) -> CuResult;
    cu_stream_synchronize = "cuStreamSynchronize": fn(CuStream) -> CuResult;
    cu_event_create = "cuEventCreate": fn(*mut CuEvent, c_uint) -> CuResult;
    cu_event_record = "cuEventRecord": fn(CuEvent, CuStream) -> CuResult;
    cu_event_synchronize = "cuEventSynchronize": fn(CuEvent) -> CuResult;
    cu_event_elapsed_time = "cuEventElapsedTime": fn(*mut f32, CuEvent, CuEvent) -> CuResult;
    cu_event_destroy = "cuEventDestroy_v2": fn(CuEvent) -> CuResult;
    cu_launch_kernel = "cuLaunchKernel": fn(CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CuStream, *mut *mut c_void, *mut *mut c_void) -> CuResult;
});

dyn_api!(Nvrtc {
    version = "nvrtcVersion": fn(*mut c_int, *mut c_int) -> c_int;
    create_program = "nvrtcCreateProgram": fn(*mut *mut c_void, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int;
    compile_program = "nvrtcCompileProgram": fn(*mut c_void, c_int, *const *const c_char) -> c_int;
    get_program_log_size = "nvrtcGetProgramLogSize": fn(*mut c_void, *mut usize) -> c_int;
    get_program_log = "nvrtcGetProgramLog": fn(*mut c_void, *mut c_char) -> c_int;
    get_ptx_size = "nvrtcGetPTXSize": fn(*mut c_void, *mut usize) -> c_int;
    get_ptx = "nvrtcGetPTX": fn(*mut c_void, *mut c_char) -> c_int;
    destroy_program = "nvrtcDestroyProgram": fn(*mut *mut c_void) -> c_int;
});

/// Candidate file names for the driver library, most specific first.
/// `CONSTELLATION_CUDA_LIB` overrides the search.
pub fn driver_candidates() -> Vec<String> {
    let mut v = env_override("CONSTELLATION_CUDA_LIB");
    if cfg!(windows) {
        v.push("nvcuda.dll".into());
    } else if cfg!(target_os = "macos") {
        // CUDA 10.2 was the last macOS release; kept for completeness.
        v.push("/usr/local/cuda/lib/libcuda.dylib".into());
        v.push("libcuda.dylib".into());
    } else {
        v.extend(["libcuda.so.1".into(), "libcuda.so".into()]);
    }
    v
}

/// Candidate file names for NVRTC. `CONSTELLATION_NVRTC_LIB` overrides.
pub fn nvrtc_candidates() -> Vec<String> {
    let mut v = env_override("CONSTELLATION_NVRTC_LIB");
    if cfg!(windows) {
        for name in [
            "nvrtc64_130_0.dll",
            "nvrtc64_120_0.dll",
            "nvrtc64_112_0.dll",
            "nvrtc64_111_0.dll",
        ] {
            v.push(name.into());
        }
    } else if cfg!(target_os = "macos") {
        v.push("libnvrtc.dylib".into());
    } else {
        for name in [
            "libnvrtc.so",
            "libnvrtc.so.13",
            "libnvrtc.so.12",
            "libnvrtc.so.11.2",
            "/usr/local/cuda/lib64/libnvrtc.so",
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

/// Open the first loadable library among `candidates`.
fn open_first(candidates: &[String]) -> std::result::Result<(Library, String), String> {
    let mut errors = Vec::new();
    for name in candidates {
        // SAFETY: loading a vendor shared library runs its initialisers;
        // these are the documented CUDA libraries.
        match unsafe { Library::new(name.as_str()) } {
            Ok(lib) => return Ok((lib, name.clone())),
            Err(e) => errors.push(format!("{name}: {e}")),
        }
    }
    Err(format!("no loadable library ({})", errors.join("; ")))
}

impl Driver {
    /// Load `libcuda` and resolve every entry point used by the backend.
    pub fn load() -> Result<Driver> {
        let (lib, path) =
            open_first(&driver_candidates()).map_err(|e| unavailable(format!("libcuda: {e}")))?;
        // SAFETY: the library is the CUDA driver and the declared signatures
        // match cuda.h.
        unsafe { Driver::from_library(lib, path) }.map_err(unavailable)
    }

    /// Human-readable text for a `CUresult`.
    pub fn error_text(&self, code: CuResult) -> String {
        let mut p: *const c_char = std::ptr::null();
        // SAFETY: out-pointer to a static string owned by the driver.
        let ok = unsafe { (self.cu_get_error_string)(code, &mut p) } == CUDA_SUCCESS;
        if ok && !p.is_null() {
            // SAFETY: the driver returns a NUL-terminated static string.
            let s = unsafe { CStr::from_ptr(p) }.to_string_lossy();
            format!("{s} (CUresult {code})")
        } else {
            format!("CUresult {code}")
        }
    }

    /// Map a `CUresult` to `Ok(())` or `Error::Device` naming the call.
    pub fn check(&self, code: CuResult, device: &str, what: &str) -> Result<()> {
        if code == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(Error::device(
                device,
                format!("{what}: {}", self.error_text(code)),
            ))
        }
    }
}

impl Nvrtc {
    /// Load NVRTC. Absence is `Unavailable`: without a compiler the device
    /// has no kernels and cannot be offered to the runtime.
    pub fn load() -> Result<Nvrtc> {
        let (lib, path) =
            open_first(&nvrtc_candidates()).map_err(|e| unavailable(format!("nvrtc: {e}")))?;
        // SAFETY: the library is NVRTC and the signatures match nvrtc.h.
        unsafe { Nvrtc::from_library(lib, path) }.map_err(unavailable)
    }

    /// Virtual architectures this NVRTC can target (e.g. `[50, 52, ..., 90]`),
    /// via `nvrtcGetNumSupportedArchs`/`nvrtcGetSupportedArchs` (NVRTC >=
    /// 11.2). `None` when the symbols are missing (older NVRTC).
    pub fn supported_archs(&self) -> Option<Vec<i32>> {
        type NumFn = unsafe extern "C" fn(*mut c_int) -> c_int;
        type ListFn = unsafe extern "C" fn(*mut c_int) -> c_int;
        // SAFETY: optional symbols with the nvrtc.h signatures; the
        // pointers are used only while `self._lib` is alive.
        unsafe {
            let num = *self._lib.get::<NumFn>(b"nvrtcGetNumSupportedArchs").ok()?;
            let list = *self._lib.get::<ListFn>(b"nvrtcGetSupportedArchs").ok()?;
            let mut n: c_int = 0;
            if num(&mut n) != NVRTC_SUCCESS || n <= 0 || n > 4096 {
                return None;
            }
            let mut v = vec![0 as c_int; n as usize];
            if list(v.as_mut_ptr()) != NVRTC_SUCCESS {
                return None;
            }
            Some(v)
        }
    }

    /// `"major.minor"` of the loaded NVRTC.
    pub fn version_string(&self) -> String {
        let (mut major, mut minor) = (0, 0);
        // SAFETY: two out-pointers.
        unsafe { (self.version)(&mut major, &mut minor) };
        format!("{major}.{minor}")
    }
}

pub fn unavailable(reason: impl Into<String>) -> Error {
    Error::unavailable(BackendKind::Cuda, reason)
}

/// Read a NUL-terminated C string out of a fixed buffer.
pub fn c_buf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).trim().to_string()
}
