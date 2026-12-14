//! Tests that run everywhere, including the development Mac with no NVIDIA
//! GPU: clean `Unavailable` detection (no panic) and static checks of the
//! CUDA kernel source. They validate NOTHING about execution on hardware.

use constellation_core::{Backend, BackendKind, Error, OpKind};
use constellation_cuda::{CudaBackend, backend, kernels};
use std::path::Path;
use std::process::Command;

#[test]
fn backend_identity() {
    let b = backend();
    assert_eq!(b.kind(), BackendKind::Cuda);
    assert_eq!(CudaBackend::new().kind(), BackendKind::Cuda);
    let d = b.describe();
    assert!(d.starts_with("cuda"), "{d}");
}

#[test]
fn probe_is_clean_without_driver() {
    let result = backend().probe();
    if cfg!(target_os = "macos") {
        match result {
            Err(Error::Unavailable { backend, reason }) => {
                assert_eq!(backend, BackendKind::Cuda);
                assert!(!reason.is_empty());
                eprintln!("CUDA unavailable here, as expected: {reason}");
            }
            Err(e) => panic!("expected Unavailable on macOS, got {e:?}"),
            Ok(devs) => panic!("unexpected CUDA devices on macOS: {}", devs.len()),
        }
    } else {
        // Elsewhere either a working device list or a clean error.
        match result {
            Ok(devs) => assert!(!devs.is_empty()),
            Err(e) => eprintln!("CUDA probe: {e}"),
        }
    }
}

#[test]
fn probe_twice_is_stable() {
    // Re-probing must not panic or leak into a different error class.
    let a = backend().probe().map(|v| v.len()).map_err(|e| e.code());
    let b = backend().probe().map(|v| v.len()).map_err(|e| e.code());
    assert_eq!(a, b);
}

#[test]
fn kernel_source_has_all_entry_points_extern_c() {
    for k in OpKind::ALL {
        let decl = format!("extern \"C\" __global__ void {}(", k.kernel_name());
        assert_eq!(
            kernels::SOURCE.matches(&decl).count(),
            1,
            "{} must be declared exactly once",
            k.kernel_name()
        );
    }
    // Frozen ABI: params struct mirrors KernelParams; no fast-math intrinsics.
    assert!(kernels::SOURCE.contains("struct alignas(16) CstParams"));
    assert!(
        !kernels::SOURCE.contains("__expf("),
        "no fast-math intrinsics"
    );
    assert_eq!(std::mem::size_of::<constellation_core::KernelParams>(), 32);
}

/// Syntax/semantic check of kernels/ops.cu with the host clang's CUDA
/// front end (`-fsyntax-only`, no CUDA toolkit needed). Fails when clang
/// is missing or lacks CUDA support unless `CST_ALLOW_CLANG_SKIP=1`. This is a compile
/// check of the device code only; it is not execution.
#[test]
fn kernel_source_parses_with_clang_cuda_frontend() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = dir.join("kernels/ops.cu");
    let prelude = dir.join("tests/clang/prelude.h");
    let out = Command::new("clang++")
        .args([
            "-x",
            "cuda",
            "--cuda-device-only",
            "-nocudainc",
            "-nocudalib",
            "--cuda-gpu-arch=sm_70",
            "-std=c++17",
            "-fsyntax-only",
            "-Wall",
            "-Wno-unused-parameter",
            "-Werror",
            "-include",
        ])
        .arg(&prelude)
        .arg(&src)
        .output();
    match out {
        Err(e) => skip_or_fail(&format!("clang++ not runnable: {e}")),
        Ok(o) if o.status.success() => {}
        Ok(o) => {
            let err = String::from_utf8_lossy(&o.stderr);
            if err.contains("Unknown command line") {
                skip_or_fail(&format!("clang lacks the CUDA front end: {err}"));
            } else {
                panic!("ops.cu failed the clang CUDA syntax check:\n{err}");
            }
        }
    }
}

/// The front-end check is evidence for STATUS.md, so it must not pass
/// silently: a missing/unsuitable clang FAILS unless the caller opts in to
/// skipping with `CST_ALLOW_CLANG_SKIP=1`.
fn skip_or_fail(why: &str) {
    if std::env::var("CST_ALLOW_CLANG_SKIP").as_deref() == Ok("1") {
        eprintln!("SKIP (CST_ALLOW_CLANG_SKIP=1): {why}");
    } else {
        panic!("{why}\n(set CST_ALLOW_CLANG_SKIP=1 to allow skipping this check)");
    }
}
