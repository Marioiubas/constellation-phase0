//! A7: compile the C examples in `examples/c/` with clang (or `$CC`)
//! against `include/constellation.h` and the cdylib built by this cargo
//! invocation, run them, and require exit status 0.
//!
//! The library is the one cargo puts in `target/<profile>/`
//! (`libconstellation_ffi.{dylib,so}`). `cargo test` does not update that
//! file, so the tests run `cargo build` first; without it they would link a
//! library from an earlier build, or none.

#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

/// Directory holding the cdylib: `$CST_FFI_LIB_DIR` if set, else the
/// nearest ancestor of this test binary that contains it (`target/<profile>`
/// for both the classic `deps/` layout and the newer `build/<pkg>/<hash>/`
/// build-dir layout).
fn lib_dir() -> PathBuf {
    let name = if cfg!(target_os = "macos") {
        "libconstellation_ffi.dylib"
    } else {
        "libconstellation_ffi.so"
    };
    if let Ok(d) = std::env::var("CST_FFI_LIB_DIR") {
        return PathBuf::from(d);
    }
    static BUILT: OnceLock<()> = OnceLock::new();
    BUILT.get_or_init(|| {
        let mut cargo = Command::new(env!("CARGO"));
        cargo
            .current_dir(repo_root())
            .args(["build", "--locked", "-p", "constellation-ffi"]);
        if !cfg!(debug_assertions) {
            cargo.arg("--release");
        }
        let status = cargo.status().expect("run cargo build");
        assert!(status.success(), "cargo build -p constellation-ffi failed");
    });
    let exe = std::env::current_exe().expect("current_exe");
    exe.ancestors()
        .skip(1)
        .take(6)
        .find(|d| d.join(name).exists())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| panic!("{name} not found above {}", exe.display()))
}

fn compiler() -> String {
    std::env::var("CC").unwrap_or_else(|_| "clang".into())
}

/// Compile `examples/c/<name>.c`, run it, require exit 0 and return
/// (stdout, stderr).
fn build_and_run(name: &str) -> (String, String) {
    let (status, stdout, stderr) = build_and_run_with(name, &repo_root().join("include"), name);
    assert!(
        status.success(),
        "{name} exited with {status}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    (stdout, stderr)
}

/// Same, against the header in `include`, as program `exe_name`, with any
/// exit status.
fn build_and_run_with(name: &str, include: &Path, exe_name: &str) -> (ExitStatus, String, String) {
    let root = repo_root();
    let lib = lib_dir();
    let out_dir = lib.join("c-abi-tests");
    std::fs::create_dir_all(&out_dir).expect("mkdir");
    let exe = out_dir.join(exe_name);
    let src = root.join("examples/c").join(format!("{name}.c"));
    let mut cc = Command::new(compiler());
    cc.arg("-std=c11")
        .args(["-Wall", "-Wextra", "-Werror", "-O1"])
        .arg("-I")
        .arg(include)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .arg("-L")
        .arg(&lib)
        .arg("-lconstellation_ffi")
        .arg(format!("-Wl,-rpath,{}", lib.display()));
    if cfg!(target_os = "linux") {
        cc.args(["-lm", "-lpthread", "-ldl"]);
    }
    let out = cc
        .output()
        .unwrap_or_else(|e| panic!("cannot run C compiler {:?}: {e}", compiler()));
    assert!(
        out.status.success(),
        "compiling {} failed:\n{}{}",
        src.display(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let mut child = Command::new(&exe)
        .env("DYLD_LIBRARY_PATH", &lib)
        .env("LD_LIBRARY_PATH", &lib)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn C example");
    let deadline = Instant::now() + Duration::from_secs(300);
    let status = loop {
        if let Some(s) = child.try_wait().expect("try_wait") {
            break s;
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            panic!("{name} timed out after 300 s");
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let out = child.wait_with_output().expect("output");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    println!("--- {exe_name} stdout ---\n{stdout}--- {exe_name} stderr ---\n{stderr}");
    (status, stdout, stderr)
}

/// Enumeration, versioning and argument-validation paths (no execution).
#[test]
fn c_devices_example_exits_zero() {
    let (stdout, _) = build_and_run("devices");
    assert!(stdout.contains("devices.c: OK"));
}

/// A7 proper: context, devices, multi-op graph across devices, results
/// checked against a C reference, exit 0.
#[test]
fn c_smoke_example_exits_zero() {
    let (stdout, _) = build_and_run("smoke");
    assert!(stdout.contains("smoke.c: OK"));
}

/// Fault injection through `cst_context_options.inject_fault`.
#[test]
fn c_fault_example_exits_zero() {
    let (stdout, _) = build_and_run("fault");
    assert!(stdout.contains("fault.c: OK"));
}

/// A program built for another ABI version must stop before it uses the
/// library. Same sources, but compiled against a header that says one more.
#[test]
fn c_programs_built_for_another_abi_stop_at_once() {
    let header = std::fs::read_to_string(repo_root().join("include/constellation.h")).unwrap();
    let ours = constellation_ffi::ABI_VERSION;
    let define = format!("#define CST_ABI_VERSION {ours}\n");
    assert_eq!(
        header.matches(&define).count(),
        1,
        "header and library agree"
    );
    let other = ours + 1;
    let include = lib_dir().join("c-abi-tests/other-abi");
    std::fs::create_dir_all(&include).unwrap();
    std::fs::write(
        include.join("constellation.h"),
        header.replace(&define, &format!("#define CST_ABI_VERSION {other}\n")),
    )
    .unwrap();
    for name in ["devices", "smoke", "fault"] {
        let (status, stdout, stderr) =
            build_and_run_with(name, &include, &format!("{name}-other-abi"));
        assert_eq!(status.code(), Some(3), "{name}: {status}");
        assert!(
            stderr.contains(&format!("ABI {other}, library has ABI {ours}")),
            "{name}: {stderr}"
        );
        assert_eq!(stdout, "", "{name} went on after the mismatch");
    }
}
