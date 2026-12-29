//! Faults found by external testing (T4, T5): what `out/result.json` says when a
//! value has no JSON form, and when an attempt fails in a used folder.

use constellation_computemesh::{TaskEnv, TaskSummary, run_task};
use constellation_core::testing::RefDevice;
use constellation_core::{DeviceKind, Graph, GraphBuilder, Result, Runtime, RuntimeConfig, Shape};
use std::path::{Path, PathBuf};
use std::time::Duration;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("cst-reported-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// `y = x * 1e30`: 1e20 overflows to infinity.
fn graph() -> Graph {
    let mut b = GraphBuilder::new();
    let x = b.input("x", Shape::vector(2)).unwrap();
    let y = b.scale(x, 1e30).unwrap();
    b.name(y, "y").unwrap();
    b.output(y).unwrap();
    b.build().unwrap()
}

fn task(dir: &Path, inputs: &str) -> Result<TaskSummary> {
    std::fs::write(dir.join("graph.json"), graph().to_json().unwrap()).unwrap();
    std::fs::write(dir.join("inputs.json"), inputs).unwrap();
    let dev = RefDevice::new("cpu", DeviceKind::Cpu, Duration::ZERO).arc();
    let rt = Runtime::from_devices(vec![dev], Vec::new(), RuntimeConfig::default()).unwrap();
    run_task(
        &rt,
        &dir.join("graph.json"),
        &dir.join("inputs.json"),
        &dir.join("out"),
        &TaskEnv::default(),
    )
}

/// The file must not claim success for an attempt that failed.
fn claims_success(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("out/result.json"))
        .is_ok_and(|s| serde_json::from_str::<serde_json::Value>(&s).unwrap()["ok"] == true)
}

#[test]
fn t4_a_result_that_says_ok_can_be_read_back() {
    let dir = scratch("inf");
    let s = task(&dir, r#"{"x": [1.0, 1e20]}"#).unwrap();
    let text = std::fs::read_to_string(dir.join("out/result.json")).unwrap();
    if claims_success(&dir) {
        let back: TaskSummary = serde_json::from_str(&text).expect("a result that says ok");
        assert_eq!(back.outputs, s.outputs);
    } else {
        assert!(!s.ok, "the file and the exit status must agree");
        assert!(s.error.unwrap().contains('y'), "name the output");
    }
}

#[test]
fn t5_a_failed_attempt_leaves_no_older_success() {
    let dir = scratch("bad-inputs");
    assert!(task(&dir, r#"{"x": [1.0, 2.0]}"#).unwrap().ok);
    assert!(claims_success(&dir));
    task(&dir, "not json").unwrap_err();
    assert!(!claims_success(&dir), "result.json of the attempt before");
}

#[test]
fn t5_a_failed_write_leaves_no_older_success() {
    let dir = scratch("bad-write");
    assert!(task(&dir, r#"{"x": [1.0, 2.0]}"#).unwrap().ok);
    // A folder in the way makes the write fail, as a full disk does.
    std::fs::create_dir(dir.join("out/result.tmp")).unwrap();
    task(&dir, r#"{"x": [1.0, 2.0]}"#).unwrap_err();
    assert!(!claims_success(&dir), "result.json of the attempt before");
}

// The tests above came with the report. Those below cover the rest of the
// repair.

#[test]
fn a_value_that_is_not_finite_fails_the_task_and_is_named() {
    for (tag, x, want) in [
        ("plus", "1e20", "inf at index 1"),
        ("minus", "-1e20", "-inf at index 1"),
    ] {
        let dir = scratch(tag);
        let s = task(&dir, &format!(r#"{{"x": [1.0, {x}]}}"#)).unwrap();
        assert!(!s.ok && s.outputs.is_empty());
        let e = s.error.as_deref().unwrap();
        assert!(e.contains("output \"y\"") && e.contains(want), "{e}");
        // The file says the same, and can be read.
        let disk = std::fs::read(dir.join("out/result.json")).unwrap();
        let back: TaskSummary = serde_json::from_slice(&disk).unwrap();
        assert_eq!(back, s);
        let report = std::fs::read_to_string(dir.join("out/report.txt")).unwrap();
        assert!(report.contains("task failed: output \"y\""), "{report}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A value too large for an f32 is refused as input, not read as infinity.
#[test]
fn an_input_out_of_range_is_refused() {
    let dir = scratch("range");
    let e = task(&dir, r#"{"x": [1.0, 1e60]}"#).unwrap_err();
    assert!(e.to_string().contains("out of range"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// report.txt fails, not result.json: the attempt still failed.
#[test]
fn a_failed_report_leaves_no_success() {
    let dir = scratch("bad-report");
    std::fs::create_dir_all(dir.join("out/report.tmp")).unwrap();
    task(&dir, r#"{"x": [1.0, 2.0]}"#).unwrap_err();
    assert!(!dir.join("out/result.json").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn clearing_results_touches_nothing_else() {
    let dir = scratch("clear");
    for f in ["result.json", "report.txt", "mine.json"] {
        std::fs::write(dir.join(f), "{}").unwrap();
    }
    constellation_computemesh::clear_results(&dir).unwrap();
    assert!(!dir.join("result.json").exists() && !dir.join("report.txt").exists());
    assert!(dir.join("mine.json").exists());
    // Nothing to remove, and no folder at all.
    constellation_computemesh::clear_results(&dir).unwrap();
    constellation_computemesh::clear_results(&dir.join("none")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
