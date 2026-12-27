//! `examples/pinned_probe.rs` against a stand-in driver (`stub/cuda_stub.c`):
//! which driver calls it makes, that it waits, and that it refuses wrong
//! bytes. Says nothing about CUDA hardware or speed.

#![cfg(unix)]

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

/// Build the example and the stub once; returns their paths.
fn built() -> &'static (PathBuf, PathBuf) {
    static BUILT: OnceLock<(PathBuf, PathBuf)> = OnceLock::new();
    BUILT.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut cargo = Command::new(env!("CARGO"));
        cargo
            .current_dir(dir)
            .args(["build", "--locked", "--example", "pinned_probe"]);
        if !cfg!(debug_assertions) {
            cargo.arg("--release");
        }
        assert!(cargo.status().expect("run cargo build").success());
        let exe = std::env::current_exe().expect("current_exe");
        let probe = exe
            .ancestors()
            .skip(1)
            .take(6)
            .map(|d| d.join("examples/pinned_probe"))
            .find(|p| p.exists())
            .expect("pinned_probe was built");
        let stub = probe.with_file_name("cuda_stub.so");
        let cc = std::env::var("CC").unwrap_or_else(|_| "clang".into());
        let status = Command::new(&cc)
            .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-O1"])
            .args(["-shared", "-fPIC"])
            .arg(dir.join("tests/stub/cuda_stub.c"))
            .arg("-o")
            .arg(&stub)
            .status()
            .unwrap_or_else(|e| panic!("cannot run C compiler {cc:?}: {e}"));
        assert!(status.success(), "compiling the stub failed");
        (probe, stub)
    })
}

fn probe(env: &[(&str, &str)]) -> (Output, Vec<Value>, String) {
    let (exe, stub) = built();
    let out = Command::new(exe)
        .env("CONSTELLATION_CUDA_LIB", stub)
        .envs([("REPS", "4"), ("MAX_MB", "1"), ("GAP_MS", "0")])
        .envs(env.iter().copied())
        .output()
        .expect("run pinned_probe");
    let rows = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| serde_json::from_str(l).expect("a JSON line"))
        .collect();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    (out, rows, err)
}

#[test]
fn measures_four_arms_and_frees_everything() {
    let (out, rows, err) = probe(&[]);
    assert!(out.status.success(), "{err}");
    // 4 KiB .. 1 MiB in steps of 4: 5 sizes, 4 arms, 4 repeats.
    assert_eq!(rows.len(), 5 * 4 * 4);
    for path in ["driver-pinned", "driver-pageable"] {
        for dir in ["h2d", "d2h"] {
            let arm: Vec<&Value> = rows
                .iter()
                .filter(|r| r["path"] == path && r["dir"] == dir && r["bytes"] == 1 << 20)
                .collect();
            assert_eq!(arm.len(), 4, "{path} {dir}");
            assert!(arm.iter().all(|r| r["seconds"].as_f64().unwrap() > 0.0));
            // Every position in the order exactly once over 4 repeats.
            let mut order: Vec<u64> = arm.iter().map(|r| r["order"].as_u64().unwrap()).collect();
            order.sort_unstable();
            assert_eq!(order, [0, 1, 2, 3], "{path} {dir}");
        }
    }
    // Per size: 4 timed copies per arm, plus 1 h2d and 2 d2h for the checks.
    // Pinned rows really used pinned memory, and nothing stayed allocated.
    assert!(
        err.contains("stub: pinned h2d=25 d2h=30 pageable h2d=25 d2h=30 live=0"),
        "{err}"
    );
}

#[test]
fn wrong_bytes_end_the_run() {
    let (out, rows, err) = probe(&[("STUB_CORRUPT", "1")]);
    assert!(!out.status.success());
    assert!(err.contains("wrong byte at 2048"), "{err}");
    assert!(rows.is_empty(), "no sample before the check passed");
}

#[test]
fn a_failed_pinned_allocation_is_recorded_and_pageable_continues() {
    let (out, rows, err) = probe(&[("STUB_PINNED_LIMIT", "300000")]);
    assert!(out.status.success(), "{err}");
    let at_1m: Vec<&Value> = rows.iter().filter(|r| r["bytes"] == 1 << 20).collect();
    let errors: Vec<_> = at_1m.iter().filter(|r| !r["error"].is_null()).collect();
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0]["path"], "driver-pinned");
    assert!(
        errors[0]["error"]
            .as_str()
            .unwrap()
            .contains("out of memory")
    );
    let timed: Vec<_> = at_1m.iter().filter(|r| r["error"].is_null()).collect();
    assert_eq!(timed.len(), 2 * 4);
    assert!(timed.iter().all(|r| r["path"] == "driver-pageable"));
}

#[test]
fn a_missing_driver_is_an_error_not_an_empty_result() {
    if !cfg!(target_os = "macos") {
        return; // elsewhere a real driver may exist
    }
    let (exe, _) = built();
    let out = Command::new(exe)
        .env("CONSTELLATION_CUDA_LIB", "/nonexistent/libcuda")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
}
