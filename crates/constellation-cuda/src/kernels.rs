//! CUDA C++ kernel source, NVRTC compilation and launch geometry.
//!
//! The source lives in `kernels/ops.cu` and is embedded at build time. It is
//! compiled per device architecture (`--gpu-architecture=compute_XY`) to PTX,
//! which the driver JIT-compiles in `cuModuleLoadData`.

use crate::api::{NVRTC_SUCCESS, Nvrtc};
use constellation_core::op::{Dims, OpKind};
use constellation_core::{BackendKind, Error, Result};
use std::ffi::{CString, c_char, c_void};

/// The CUDA C++ source of every portable op (`cst_<op>` entry points).
pub const SOURCE: &str = include_str!("../kernels/ops.cu");

/// Threads per block for 1-D kernels; must match `CST_BLOCK` in ops.cu.
pub const BLOCK: u32 = 256;
/// Matmul tile edge; must match `CST_TILE` in ops.cu.
pub const TILE: u32 = 16;
/// Conservative grid limit for the y dimension (and our cap for x on
/// grid-stride kernels, which keeps launches small for tiny tensors and
/// valid on every architecture).
pub const MAX_GRID: u32 = 65_535;

/// Grid and block dimensions for one launch of `op` at `dims`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
}

/// Dispatch geometry for every op (see the header comment of ops.cu).
/// Every kernel is a grid-stride (or row-strided) loop, so capping the grid
/// never drops work.
pub fn launch_config(op: OpKind, d: Dims) -> LaunchConfig {
    let ceil = |a: u64, b: u64| a.div_ceil(b).max(1);
    match op {
        OpKind::Matmul => LaunchConfig {
            grid: [
                ceil(d.n as u64, TILE as u64) as u32,
                ceil(d.m as u64, TILE as u64).min(MAX_GRID as u64) as u32,
                1,
            ],
            block: [TILE, TILE, 1],
        },
        OpKind::ReduceSum => LaunchConfig {
            grid: [1, 1, 1],
            block: [BLOCK, 1, 1],
        },
        OpKind::SoftmaxRows => LaunchConfig {
            grid: [d.m.clamp(1, MAX_GRID), 1, 1],
            block: [BLOCK, 1, 1],
        },
        _ => LaunchConfig {
            grid: [
                ceil(d.n as u64, BLOCK as u64).min(MAX_GRID as u64) as u32,
                1,
                1,
            ],
            block: [BLOCK, 1, 1],
        },
    }
}

/// NVRTC options for a device of compute capability `major.minor`. No
/// `--use_fast_math` (exp/NaN semantics must match the reference).
pub fn nvrtc_options(major: i32, minor: i32) -> Vec<String> {
    vec![
        format!("--gpu-architecture=compute_{major}{minor}"),
        "--std=c++17".to_string(),
        "--fmad=true".to_string(),
    ]
}

/// Virtual architecture to compile for: the newest one NVRTC supports that
/// is not newer than the device (`cc = 10*major + minor`), so a GPU newer
/// than the installed NVRTC gets forward-compatible PTX (JIT by the driver)
/// instead of a compile error. An empty `supported` list (old NVRTC without
/// the query) means "target the device exactly". `None`: the device is
/// older than every architecture this NVRTC supports.
pub fn clamp_arch(cc: i32, supported: &[i32]) -> Option<i32> {
    if supported.is_empty() {
        return Some(cc);
    }
    supported.iter().copied().filter(|&a| a <= cc).max()
}

fn compile_err(message: impl Into<String>) -> Error {
    Error::KernelCompile {
        backend: BackendKind::Cuda,
        message: message.into(),
    }
}

/// Compile [`SOURCE`] to PTX for compute capability `major.minor`
/// (clamped to the newest architecture NVRTC supports, see
/// [`clamp_arch`]). Returns the NUL-terminated PTX image accepted by
/// `cuModuleLoadData`.
pub fn compile_ptx(nvrtc: &Nvrtc, major: i32, minor: i32) -> Result<Vec<u8>> {
    let cc = major * 10 + minor;
    let supported = nvrtc.supported_archs().unwrap_or_default();
    let arch = clamp_arch(cc, &supported).ok_or_else(|| {
        compile_err(format!(
            "compute capability {major}.{minor} is older than every architecture NVRTC {} \
             supports ({supported:?})",
            nvrtc.version_string()
        ))
    })?;
    let (major, minor) = (arch / 10, arch % 10);
    let src = CString::new(SOURCE).map_err(|e| compile_err(e.to_string()))?;
    let name = CString::new("constellation_ops.cu").map_err(|e| compile_err(e.to_string()))?;
    let opts: Vec<CString> = nvrtc_options(major, minor)
        .into_iter()
        .map(|o| CString::new(o).map_err(|e| compile_err(e.to_string())))
        .collect::<Result<_>>()?;
    let opt_ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();

    let mut prog: *mut c_void = std::ptr::null_mut();
    // SAFETY: valid NUL-terminated strings; zero headers.
    let rc = unsafe {
        (nvrtc.create_program)(
            &mut prog,
            src.as_ptr(),
            name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    if rc != NVRTC_SUCCESS {
        return Err(compile_err(format!("nvrtcCreateProgram failed ({rc})")));
    }
    let result = (|| {
        // SAFETY: `prog` was created above; option pointers outlive the call.
        let rc = unsafe { (nvrtc.compile_program)(prog, opt_ptrs.len() as i32, opt_ptrs.as_ptr()) };
        if rc != NVRTC_SUCCESS {
            return Err(compile_err(format!(
                "nvrtcCompileProgram failed ({rc}): {}",
                program_log(nvrtc, prog)
            )));
        }
        let mut size = 0usize;
        // SAFETY: out-pointer.
        let rc = unsafe { (nvrtc.get_ptx_size)(prog, &mut size) };
        if rc != NVRTC_SUCCESS || size == 0 {
            return Err(compile_err(format!("nvrtcGetPTXSize failed ({rc})")));
        }
        let mut ptx = vec![0u8; size];
        // SAFETY: buffer of the reported size.
        let rc = unsafe { (nvrtc.get_ptx)(prog, ptx.as_mut_ptr().cast()) };
        if rc != NVRTC_SUCCESS {
            return Err(compile_err(format!("nvrtcGetPTX failed ({rc})")));
        }
        if ptx.last() != Some(&0) {
            ptx.push(0);
        }
        Ok(ptx)
    })();
    // SAFETY: destroys the program created above exactly once.
    unsafe { (nvrtc.destroy_program)(&mut prog) };
    result
}

fn program_log(nvrtc: &Nvrtc, prog: *mut c_void) -> String {
    let mut size = 0usize;
    // SAFETY: out-pointer on a live program.
    if unsafe { (nvrtc.get_program_log_size)(prog, &mut size) } != NVRTC_SUCCESS || size == 0 {
        return String::new();
    }
    let mut buf = vec![0 as c_char; size];
    // SAFETY: buffer of the reported size.
    unsafe { (nvrtc.get_program_log)(prog, buf.as_mut_ptr()) };
    crate::api::c_buf_to_string(&buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_declares_every_entry_point() {
        for k in OpKind::ALL {
            let decl = format!("extern \"C\" __global__ void {}(", k.kernel_name());
            assert!(SOURCE.contains(&decl), "missing {decl}");
        }
    }

    #[test]
    fn geometry_covers_work() {
        let d = Dims {
            m: 1,
            n: 1000,
            k: 1,
        };
        let c = launch_config(OpKind::Add, d);
        assert_eq!(c.block, [256, 1, 1]);
        assert_eq!(c.grid, [4, 1, 1]);
        let big = Dims {
            m: 1,
            n: u32::MAX,
            k: 1,
        };
        assert_eq!(launch_config(OpKind::Relu, big).grid[0], MAX_GRID);
        let mm = launch_config(
            OpKind::Matmul,
            Dims {
                m: 33,
                n: 17,
                k: 512,
            },
        );
        assert_eq!(mm.grid, [2, 3, 1]);
        assert_eq!(mm.block, [16, 16, 1]);
        assert_eq!(
            launch_config(OpKind::ReduceSum, big).grid,
            [1, 1, 1],
            "reduce_sum is a single-block launch"
        );
        let sm = launch_config(
            OpKind::SoftmaxRows,
            Dims {
                m: 100_000,
                n: 3,
                k: 1,
            },
        );
        assert_eq!(sm.grid[0], MAX_GRID);
    }

    #[test]
    fn options_have_no_fast_math() {
        assert_eq!(clamp_arch(120, &[75, 80, 86, 89, 90]), Some(90));
        assert_eq!(clamp_arch(86, &[75, 80, 86, 89, 90]), Some(86));
        assert_eq!(clamp_arch(87, &[75, 80, 86, 89, 90]), Some(86));
        assert_eq!(clamp_arch(61, &[75, 80]), None);
        assert_eq!(clamp_arch(89, &[]), Some(89));
        let o = nvrtc_options(8, 9);
        assert!(o.contains(&"--gpu-architecture=compute_89".to_string()));
        assert!(!o.iter().any(|s| s.contains("fast")));
    }
}
