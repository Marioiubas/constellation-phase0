//! End-to-end tests of the `constellation` binary (A11, A12). They run the
//! real backends of this machine: on Apple Silicon the default-registry
//! tests execute on Metal + CPU.

use std::path::PathBuf;
use std::process::{Command, Output};

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_constellation"));
    c.env_remove("CONSTELLATION_VIRTUAL_CPUS");
    for k in [
        "CMESH_JOB",
        "CMESH_TASK_INDEX",
        "CMESH_ATTEMPT",
        "CMESH_GPUS",
    ] {
        c.env_remove(k);
    }
    c
}

fn run(args: &[&str]) -> Output {
    bin().args(args).output().expect("spawn constellation")
}

fn text(o: &Output) -> String {
    format!(
        "{}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

fn ok(args: &[&str]) -> String {
    let o = run(args);
    assert!(o.status.success(), "{args:?} failed: {}", text(&o));
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn json(args: &[&str]) -> serde_json::Value {
    serde_json::from_str(&ok(args)).expect("valid JSON")
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("cst-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn devices_lists_every_compiled_backend() {
    let out = ok(&["devices"]);
    for b in [
        "metal",
        "cuda",
        "hip",
        "level-zero",
        "vulkan",
        "d3d12",
        "cpu",
    ] {
        assert!(out.contains(b), "missing backend {b}: {out}");
    }
    let v = json(&["devices", "--json"]);
    let backends = v["backends"].as_array().unwrap();
    assert_eq!(backends.len(), 7);
    let avail = |k: &str| {
        backends
            .iter()
            .find(|b| b["kind"] == k)
            .map(|b| b["available"].as_bool().unwrap())
    };
    assert_eq!(avail("Cpu"), Some(true));
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    assert_eq!(
        avail("Metal"),
        Some(true),
        "Metal must be usable on Apple Silicon"
    );
    #[cfg(target_os = "macos")]
    for k in ["Cuda", "Hip", "LevelZero", "D3d12"] {
        assert_eq!(avail(k), Some(false), "{k} cannot exist on macOS");
    }
}

#[test]
fn virtual_cpus_and_backend_filter() {
    let v = json(&[
        "--backends",
        "cpu",
        "--virtual-cpus",
        "2,slow:4",
        "devices",
        "--json",
    ]);
    let devs = v["devices"].as_array().unwrap();
    assert_eq!(devs.len(), 3);
    assert_eq!(devs[1]["info"]["kind"], "Virtual");
}

#[test]
fn mesh_tags_follow_the_rules() {
    // CPU + virtual CPUs: never heterogeneous, no GPU tags.
    let v = json(&[
        "--backends",
        "cpu",
        "--virtual-cpus",
        "2",
        "mesh-tags",
        "--json",
    ]);
    let tags: Vec<&str> = v["tags"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap())
        .collect();
    assert_eq!(tags, ["constellation", "cst-cpu"]);
    assert!(v["gpus"].as_array().unwrap().is_empty());
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let v = json(&["cmesh-advertise", "--json"]);
        let tags = v["tags"].to_string();
        assert!(
            tags.contains("\"metal\"") && !tags.contains("\"gpu\""),
            "{tags}"
        );
        assert!(
            tags.contains("cst-hetero") && tags.contains("cst-metal"),
            "{tags}"
        );
        assert_eq!(v["gpus"][0]["kind"], "metal");
        assert_eq!(v["gpus"][0]["vram_mb"], 0);
        let args = v["cmesh_worker_args"].to_string();
        assert!(args.contains("\"--tag\",\"constellation\""), "{args}");
    }
}

#[test]
fn demo_runs_heterogeneously_on_cpu_devices() {
    let out = ok(&[
        "--backends",
        "cpu",
        "--virtual-cpus",
        "3",
        "demo",
        "--size",
        "64",
    ]);
    assert!(out.contains("(heterogeneous)"), "{out}");
    assert!(out.contains("result matches the CPU reference"), "{out}");
    assert!(out.contains("mape%"), "{out}");
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn demo_runs_on_metal_and_cpu() {
    let out = ok(&["run", "--demo", "--size", "128"]);
    assert!(out.contains("(heterogeneous)"), "{out}");
    assert!(out.contains("metal") && out.contains(" cpu "), "{out}");
    assert!(out.contains("result matches the CPU reference"), "{out}");
}

#[test]
fn demo_survives_an_injected_device_failure() {
    let out = ok(&[
        "--backends",
        "cpu",
        "--virtual-cpus",
        "2",
        "--inject-fault",
        "0:1:fail",
        "demo",
        "--size",
        "32",
        "--mode",
        "hetero",
    ]);
    assert!(out.contains("fault: dev0"), "{out}");
    assert!(out.contains("result matches the CPU reference"), "{out}");
}

#[test]
fn run_graph_file_and_export_demo() {
    let d = scratch("run");
    let (g, i, o) = (d.join("g.json"), d.join("i.json"), d.join("r.json"));
    let s = |p: &PathBuf| p.to_str().unwrap().to_string();
    ok(&[
        "export-demo",
        "--size",
        "32",
        "--graph",
        &s(&g),
        "--inputs",
        &s(&i),
    ]);
    ok(&[
        "--backends",
        "cpu",
        "run",
        "--graph",
        &s(&g),
        "--inputs",
        &s(&i),
        "--out",
        &s(&o),
    ]);
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&o).unwrap()).unwrap();
    assert_eq!(v["verified"], true);
    assert_eq!(v["outputs"]["probs"].as_array().unwrap().len(), 32 * 32);
    // Without --inputs: deterministic test data.
    ok(&[
        "--backends",
        "cpu",
        "run",
        "--graph",
        &s(&g),
        "--mode",
        "auto",
    ]);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn bench_and_calibrate_report_prediction_error() {
    let out = ok(&[
        "--backends",
        "cpu",
        "bench",
        "--ops",
        "add,matmul,reduce_sum",
        "--elems",
        "4096",
        "--matrix",
        "32",
        "--repeats",
        "2",
    ]);
    assert!(out.contains("matmul") && out.contains("mape%"), "{out}");
    assert!(!out.contains("WRONG"), "{out}");
    let v = json(&["--backends", "cpu", "calibrate", "--json"]);
    assert!(!v["calibration"]["devices"].as_array().unwrap().is_empty());
}

#[test]
fn calibrate_reports_a_failed_device() {
    let base = ["--backends", "cpu", "--virtual-cpus", "2"];
    let args = [&base[..], &["--inject-fault", "1:0:fail", "calibrate"]].concat();
    let o = run(&args);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success(), "{err}");
    assert!(err.contains("calibration failed on dev1"), "{err}");
}

#[test]
fn mesh_run_is_a_computemesh_task_entry_point() {
    let d = scratch("mesh");
    ok(&[
        "export-demo",
        "--size",
        "16",
        "--graph",
        d.join("graph.json").to_str().unwrap(),
        "--inputs",
        d.join("inputs.json").to_str().unwrap(),
    ]);
    let o = bin()
        .current_dir(&d)
        .env("CMESH_JOB", "12")
        .env("CMESH_TASK_INDEX", "3")
        .env("CMESH_ATTEMPT", "1")
        .env("CMESH_GPUS", "0")
        .args([
            "cmesh-task",
            "--graph",
            "graph.json",
            "--inputs",
            "inputs.json",
            "--out",
            "out",
        ])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", text(&o));
    let r: serde_json::Value =
        serde_json::from_slice(&std::fs::read(d.join("out/result.json")).unwrap()).unwrap();
    assert_eq!(r["ok"], true);
    assert_eq!(r["env"]["job"], "12");
    assert_eq!(r["env"]["gpus"], serde_json::json!([0]));
    let rep = std::fs::read_to_string(d.join("out/report.txt")).unwrap();
    assert!(rep.contains("job=12 task=3 attempt=1"), "{rep}");
    // Malformed inputs: non-zero exit.
    std::fs::write(d.join("bad.json"), r#"{"a":[1]}"#).unwrap();
    let o = bin()
        .current_dir(&d)
        .args(["mesh-run", "graph.json", "--inputs", "bad.json"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(!d.join("out/result.json").exists(), "older success left");
    // No usable backend: fails before the task starts, same rule.
    std::fs::write(d.join("out/result.json"), r#"{"ok":true}"#).unwrap();
    let o = bin()
        .current_dir(&d)
        .args(["--virtual-cpus", "bad spec", "mesh-run", "graph.json"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(!d.join("out/result.json").exists(), "older success left");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn mesh_submit_and_usage_errors() {
    let out = ok(&["mesh-submit", "--graph", "g.json", "--inputs", "in.json"]);
    assert_eq!(
        out.trim(),
        "cmesh submit --require constellation --input g.json:g.json --input in.json:in.json \
         --collect 'out/**' -- 'constellation cmesh-task --graph g.json --inputs in.json --out out'"
    );
    assert_eq!(run(&["no-such-command"]).status.code(), Some(2));
    assert_eq!(run(&["demo", "--mode", "bogus"]).status.code(), Some(1));
}

#[test]
fn raw_samples_reproduce_the_capability_export() {
    let dir = scratch("raw");
    let (out, raw) = (dir.join("export.json"), dir.join("raw.jsonl"));
    ok(&[
        "--backends",
        "cpu",
        "mesh-capabilities",
        "--quick",
        "--out",
        out.to_str().unwrap(),
        "--raw-out",
        raw.to_str().unwrap(),
    ]);
    let read = |p: &PathBuf| std::fs::read_to_string(p).unwrap();
    let export: serde_json::Value = serde_json::from_str(&read(&out)).unwrap();
    assert!(!read(&out).contains("\"pass\""), "export schema unchanged");
    let lines: Vec<serde_json::Value> = read(&raw)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let mut total = 0;
    for g in export["calibration"]["compute"].as_array().unwrap() {
        let same = |l: &&serde_json::Value| {
            ["device", "op", "m", "n", "k", "state"]
                .iter()
                .all(|f| l[*f] == g[*f])
        };
        let mut v: Vec<f64> = lines
            .iter()
            .filter(same)
            .map(|l| l["seconds"].as_f64().unwrap())
            .collect();
        v.sort_by(f64::total_cmp);
        assert_eq!(v.len() as u64, g["samples"].as_u64().unwrap());
        assert_eq!(v[0], g["min_s"].as_f64().unwrap());
        assert_eq!(v[v.len() - 1], g["max_s"].as_f64().unwrap());
        total += v.len();
    }
    assert_eq!(total, lines.len(), "every sample is in one group");
    let at: Vec<f64> = lines
        .iter()
        .map(|l| l["at_unix_s"].as_f64().unwrap())
        .collect();
    assert!(at[0] > 1e9 && at.windows(2).all(|w| w[0] <= w[1]));
    // Cold pass first, then warm, with both present.
    let pass: Vec<&str> = lines.iter().map(|l| l["pass"].as_str().unwrap()).collect();
    let first_warm = pass.iter().position(|p| *p == "warm").unwrap();
    assert!(first_warm > 0 && pass[..first_warm].iter().all(|p| *p == "cold"));
    assert!(pass[first_warm..].iter().all(|p| *p == "warm"));
}
