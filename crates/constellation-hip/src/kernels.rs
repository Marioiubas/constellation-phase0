//! HIP C++ kernel source, hiprtc compilation and launch geometry.
//! Structural twin of `constellation-cuda/src/kernels.rs`.
//!
//! The source lives in `kernels/ops.hip` and is embedded at build time.
//! hiprtc compiles it to a code object for the architecture of the
//! *current* device (set with `hipSetDevice` before compiling), or for
//! `CONSTELLATION_HIP_ARCH` (e.g. `gfx90a`) when set; the object is loaded
//! with `hipModuleLoadData`.

use crate::api::{HIPRTC_SUCCESS, Hiprtc};
use constellation_core::op::{Dims, OpKind};
use constellation_core::{BackendKind, Error, Result};
use std::ffi::{CString, c_char, c_void};

/// The HIP C++ source of every portable op (`cst_<op>` entry points).
pub const SOURCE: &str = include_str!("../kernels/ops.hip");

/// Threads per block for 1-D kernels; must match `CST_BLOCK` in ops.hip.
pub const BLOCK: u32 = 256;
/// Matmul tile edge; must match `CST_TILE` in ops.hip.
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

/// Dispatch geometry for every op (see the header comment of ops.hip).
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

/// hiprtc options. No `-ffast-math` (exp/NaN semantics must match the
/// reference). `arch` (e.g. `gfx1100`) pins the target; without it hiprtc
/// targets the current device.
pub fn hiprtc_options(arch: Option<&str>) -> Vec<String> {
    let mut o = vec!["-std=c++17".to_string(), "-O3".to_string()];
    if let Some(a) = arch.filter(|a| !a.is_empty()) {
        o.push(format!("--offload-arch={a}"));
    }
    o
}

fn compile_err(message: impl Into<String>) -> Error {
    Error::KernelCompile {
        backend: BackendKind::Hip,
        message: message.into(),
    }
}

/// Compile [`SOURCE`] to a code object for the current device (or `arch`).
pub fn compile_code_object(rtc: &Hiprtc, arch: Option<&str>) -> Result<Vec<u8>> {
    let src = CString::new(SOURCE).map_err(|e| compile_err(e.to_string()))?;
    let name = CString::new("constellation_ops.hip").map_err(|e| compile_err(e.to_string()))?;
    let opts: Vec<CString> = hiprtc_options(arch)
        .into_iter()
        .map(|o| CString::new(o).map_err(|e| compile_err(e.to_string())))
        .collect::<Result<_>>()?;
    let opt_ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();

    let mut prog: *mut c_void = std::ptr::null_mut();
    // SAFETY: valid NUL-terminated strings; zero headers.
    let rc = unsafe {
        (rtc.create_program)(
            &mut prog,
            src.as_ptr(),
            name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    if rc != HIPRTC_SUCCESS {
        return Err(compile_err(format!("hiprtcCreateProgram failed ({rc})")));
    }
    let result = (|| {
        // SAFETY: `prog` was created above; option pointers outlive the call.
        let rc = unsafe { (rtc.compile_program)(prog, opt_ptrs.len() as i32, opt_ptrs.as_ptr()) };
        if rc != HIPRTC_SUCCESS {
            return Err(compile_err(format!(
                "hiprtcCompileProgram failed ({rc}): {}",
                program_log(rtc, prog)
            )));
        }
        let mut size = 0usize;
        // SAFETY: out-pointer.
        let rc = unsafe { (rtc.get_code_size)(prog, &mut size) };
        if rc != HIPRTC_SUCCESS || size == 0 {
            return Err(compile_err(format!("hiprtcGetCodeSize failed ({rc})")));
        }
        let mut code = vec![0u8; size];
        // SAFETY: buffer of the reported size.
        let rc = unsafe { (rtc.get_code)(prog, code.as_mut_ptr().cast()) };
        if rc != HIPRTC_SUCCESS {
            return Err(compile_err(format!("hiprtcGetCode failed ({rc})")));
        }
        Ok(code)
    })();
    // SAFETY: destroys the program created above exactly once.
    unsafe { (rtc.destroy_program)(&mut prog) };
    result
}

fn program_log(rtc: &Hiprtc, prog: *mut c_void) -> String {
    let mut size = 0usize;
    // SAFETY: out-pointer on a live program.
    if unsafe { (rtc.get_program_log_size)(prog, &mut size) } != HIPRTC_SUCCESS || size == 0 {
        return String::new();
    }
    let mut buf = vec![0 as c_char; size];
    // SAFETY: buffer of the reported size.
    unsafe { (rtc.get_program_log)(prog, buf.as_mut_ptr()) };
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
        let o = hiprtc_options(Some("gfx90a"));
        assert!(o.contains(&"--offload-arch=gfx90a".to_string()));
        assert!(!o.iter().any(|s| s.contains("fast")));
        assert_eq!(hiprtc_options(None).len(), 2);
    }
}
