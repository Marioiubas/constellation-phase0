//! Task-side entry point (A11): env parsing, inputs.json, run_task output.

use constellation_computemesh::{TaskEnv, TaskSummary, parse_inputs, run_task};
use constellation_core::testing::RefDevice;
use constellation_core::{
    BackendStatus, DeviceKind, Graph, GraphBuilder, Runtime, RuntimeConfig, Shape, reference,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

fn vars(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let m: BTreeMap<String, String> = pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    move |k| m.get(k).cloned()
}

#[test]
fn env_parsing() {
    let e = TaskEnv::from_vars(vars(&[
        ("CMESH_JOB", "42"),
        ("CMESH_TASK_INDEX", "7"),
        ("CMESH_ATTEMPT", "2"),
        ("CMESH_GPUS", "3, 1,x,1"),
    ]));
    assert_eq!(e.job.as_deref(), Some("42"));
    assert_eq!((e.task_index, e.attempt), (Some(7), Some(2)));
    assert_eq!(e.gpus, Some(vec![1, 3]));
    let none = TaskEnv::from_vars(vars(&[]));
    assert_eq!(none, TaskEnv::default());
    // Set but malformed: an empty reservation (CPU only), never "all GPUs".
    let bad = TaskEnv::from_vars(vars(&[("CMESH_GPUS", "abc")]));
    assert_eq!(bad.gpus, Some(vec![]));
}

fn graph() -> Graph {
    let mut b = GraphBuilder::new();
    let a = b.input("a", Shape::matrix(8, 16)).unwrap();
    let w = b.input("w", Shape::matrix(16, 4)).unwrap();
    let y = b.matmul(a, w).unwrap();
    let z = b.relu(y).unwrap();
    let s = b.softmax_rows(z).unwrap();
    b.name(s, "probs").unwrap();
    b.output(s).unwrap();
    b.build().unwrap()
}

fn inputs_json() -> String {
    serde_json::json!({
        "a": reference::test_data(128, 1),
        "w": reference::test_data(64, 2),
    })
    .to_string()
}

#[test]
fn inputs_are_name_keyed_and_validated() {
    let g = graph();
    let h = parse_inputs(&g, &inputs_json()).unwrap();
    assert_eq!(h.len(), 2);
    assert_eq!(h[&g.input_by_name("w").unwrap()].len(), 64);
    let missing = serde_json::json!({"a": vec![0.0; 128]}).to_string();
    assert!(parse_inputs(&g, &missing).is_err());
    let short = serde_json::json!({"a": vec![0.0; 3], "w": vec![0.0; 64]}).to_string();
    assert!(parse_inputs(&g, &short).is_err());
    let extra =
        serde_json::json!({"a": vec![0.0; 128], "w": vec![0.0; 64], "q": [1.0]}).to_string();
    assert!(parse_inputs(&g, &extra).is_err());
    assert!(parse_inputs(&g, "not json").is_err());
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("cst-cmesh-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn runtime() -> Runtime {
    let devs = vec![
        RefDevice::new("fast", DeviceKind::Cpu, Duration::ZERO).arc(),
        RefDevice::new("slow", DeviceKind::Virtual, Duration::from_millis(1)).arc(),
    ];
    let status: Vec<BackendStatus> = Vec::new();
    Runtime::from_devices(devs, status, RuntimeConfig::default()).unwrap()
}

#[test]
fn run_task_writes_collectable_results() {
    let dir = scratch("ok");
    let g = graph();
    std::fs::write(dir.join("graph.json"), g.to_json().unwrap()).unwrap();
    std::fs::write(dir.join("inputs.json"), inputs_json()).unwrap();
    let env = TaskEnv::from_vars(vars(&[
        ("CMESH_JOB", "9"),
        ("CMESH_TASK_INDEX", "0"),
        ("CMESH_ATTEMPT", "1"),
        ("CMESH_GPUS", "0"),
    ]));
    let out = dir.join("out");
    let rt = runtime();
    let s = run_task(
        &rt,
        &dir.join("graph.json"),
        &dir.join("inputs.json"),
        &out,
        &env,
    )
    .unwrap();
    assert!(s.ok, "{:?}", s.error);
    let want = reference::run_graph(&g, &parse_inputs(&g, &inputs_json()).unwrap()).unwrap();
    let got = &s.outputs["probs"];
    let exp = &want[&g.outputs[0]];
    assert!(reference::allclose(got, exp, 1e-4, 1e-5));
    let disk: TaskSummary =
        serde_json::from_slice(&std::fs::read(out.join("result.json")).unwrap()).unwrap();
    assert_eq!(disk, s);
    assert!(disk.report.is_some());
    let txt = std::fs::read_to_string(out.join("report.txt")).unwrap();
    assert!(txt.contains("job=9 task=0 attempt=1"), "{txt}");
    assert!(txt.contains("allowed devices: dev0,dev1"), "{txt}");
    // Idempotent: a second attempt into the same dir succeeds identically.
    let again = run_task(
        &rt,
        &dir.join("graph.json"),
        &dir.join("inputs.json"),
        &out,
        &env,
    )
    .unwrap();
    assert_eq!(again.outputs, s.outputs);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn run_task_errors_on_malformed_files() {
    let dir = scratch("bad");
    std::fs::write(dir.join("graph.json"), "{").unwrap();
    std::fs::write(dir.join("inputs.json"), "{}").unwrap();
    let rt = runtime();
    let env = TaskEnv::default();
    assert!(
        run_task(
            &rt,
            &dir.join("graph.json"),
            &dir.join("inputs.json"),
            &dir.join("out"),
            &env
        )
        .is_err()
    );
    assert!(
        run_task(
            &rt,
            &dir.join("missing.json"),
            &dir.join("inputs.json"),
            &dir.join("out"),
            &env
        )
        .is_err()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// result.json must be a faithful copy of the summary: f64 timings parse
/// back bit-exactly (serde_json `float_roundtrip`; without it these values
/// came back 1 ulp off and `run_task_writes_collectable_results` flaked).
#[test]
fn f64_timings_round_trip_exactly_through_json() {
    let vals = [
        0.000056500000000000005f64,
        0.000047666999999999996,
        0.00005650000000000001,
        1.0 / 3.0,
        123.456_789_012_345_67,
    ];
    for v in vals {
        let s = serde_json::to_string(&v).unwrap();
        let back: f64 = serde_json::from_str(&s).unwrap();
        assert_eq!(back.to_bits(), v.to_bits(), "{v:e} -> {s} -> {back:e}");
    }
}

#[test]
fn outputs_sharing_a_name_are_refused() {
    use constellation_computemesh::task::check_output_names;
    let mut b = GraphBuilder::new();
    let a = b.input("a", Shape::vector(4)).unwrap();
    let x = b.relu(a).unwrap();
    let y = b.scale(a, 2.0).unwrap();
    for t in [x, y] {
        b.name(t, "out").unwrap();
        b.output(t).unwrap();
    }
    assert!(check_output_names(&b.build().unwrap()).is_err());
    assert!(check_output_names(&graph()).is_ok());
}
