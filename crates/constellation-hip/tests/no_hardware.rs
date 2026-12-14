//! Tests that run everywhere, including the development Mac with no AMD
//! GPU: clean `Unavailable` detection (no panic) and static checks of the
//! HIP kernel source. They validate NOTHING about execution on hardware.

use constellation_core::{Backend, BackendKind, Error, OpKind};
use constellation_hip::{HipBackend, backend, kernels};
use std::path::Path;
use std::process::Command;

#[test]
fn backend_identity() {
    let b = backend();
    assert_eq!(b.kind(), BackendKind::Hip);
    assert_eq!(HipBackend::new().kind(), BackendKind::Hip);
    let d = b.describe();
    assert!(d.starts_with("hip"), "{d}");
}

#[test]
fn probe_is_clean_without_driver() {
    let result = backend().probe();
    if cfg!(target_os = "macos") {
        match result {
            Err(Error::Unavailable { backend, reason }) => {
                assert_eq!(backend, BackendKind::Hip);
                assert!(!reason.is_empty());
                eprintln!("HIP unavailable here, as expected: {reason}");
            }
            Err(e) => panic!("expected Unavailable on macOS, got {e:?}"),
            Ok(devs) => panic!("unexpected HIP devices on macOS: {}", devs.len()),
        }
    } else {
        // Elsewhere either a working device list or a clean error.
        match result {
            Ok(devs) => assert!(!devs.is_empty()),
            Err(e) => eprintln!("HIP probe: {e}"),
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

/// Syntax/semantic check of kernels/ops.hip with the host clang's HIP
/// front end (`-fsyntax-only`, no ROCm needed). Fails when clang is missing
/// or lacks HIP/AMDGPU support unless `CST_ALLOW_CLANG_SKIP=1`. This is a compile
/// check of the device code only; it is not execution.
#[test]
fn kernel_source_parses_with_clang_hip_frontend() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = dir.join("kernels/ops.hip");
    let prelude = dir.join("tests/clang/prelude.h");
    // The clang driver's HIP mode passes LLVM options that need the AMDGPU
    // backend; -cc1 with -fsyntax-only only needs the front end.
    let resource = Command::new("clang")
        .arg("-print-resource-dir")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let host = if cfg!(target_arch = "aarch64") {
        "aarch64-unknown-linux-gnu"
    } else {
        "x86_64-unknown-linux-gnu"
    };
    let out = Command::new("clang++")
        .args([
            "-cc1",
            "-triple",
            "amdgcn-amd-amdhsa",
            "-aux-triple",
            host,
            "-fcuda-is-device",
            "-fms-extensions",
            "-target-cpu",
            "gfx90a",
            "-x",
            "hip",
            "-std=c++17",
            "-fsyntax-only",
            "-Wall",
            "-Wno-unused-parameter",
            "-Werror",
            "-internal-isystem",
        ])
        .arg(format!("{resource}/include"))
        .arg("-include")
        .arg(&prelude)
        .arg(&src)
        .output();
    match out {
        Err(e) => skip_or_fail(&format!("clang++ not runnable: {e}")),
        Ok(o) if o.status.success() => {}
        Ok(o) => {
            let err = String::from_utf8_lossy(&o.stderr);
            if err.contains("Unknown command line") {
                skip_or_fail(&format!("clang lacks the HIP front end: {err}"));
            } else {
                panic!("ops.hip failed the clang HIP syntax check:\n{err}");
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
