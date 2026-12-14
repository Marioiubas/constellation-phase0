//! Shared fixtures for the workspace-level integration tests in `tests/`.
//!
//! These tests drive the real backends present on the build machine: the
//! Metal GPU (macOS only), the host CPU and throttled virtual CPU devices.
//! On macOS a missing Metal device fails the test; on other platforms the
//! Metal-dependent tests print a SKIP line and return. They never fake a
//! GPU result.

use constellation_core::reference;
use constellation_core::{Device, Graph, GraphBuilder, HostTensors, Shape};
use constellation_cpu::CpuDevice;
use constellation_cpu::CpuDeviceOptions;
use std::sync::Arc;

/// The first Metal device. On macOS a missing Metal device is a test
/// FAILURE (ARCHITECTURE.md section 15: Metal tests never skip silently on
/// the M4); on other platforms this prints a SKIP line and returns `None`.
pub fn metal() -> Option<Arc<dyn Device>> {
    let probed = constellation_metal::backend().probe();
    if cfg!(target_os = "macos") {
        let v = probed.unwrap_or_else(|e| panic!("Metal must be available on macOS: {e}"));
        assert!(!v.is_empty(), "Metal probe returned no devices on macOS");
        return Some(v[0].clone());
    }
    match probed {
        Ok(v) if !v.is_empty() => Some(v[0].clone()),
        Ok(_) => {
            eprintln!("SKIP: Metal probe returned no devices");
            None
        }
        Err(e) => {
            eprintln!("SKIP: Metal unavailable on this platform: {e}");
            None
        }
    }
}

/// The real host CPU device (all hardware threads).
pub fn cpu() -> Arc<dyn Device> {
    CpuDevice::new(CpuDeviceOptions::real(0).with_ordinal(0)).arc()
}

/// A throttled virtual CPU device (`slowdown` >= 1).
pub fn virtual_cpu(name: &str, slowdown: f64, ordinal: u32) -> Arc<dyn Device> {
    CpuDevice::new(
        CpuDeviceOptions::virtual_device(name, slowdown)
            .with_threads(2)
            .with_ordinal(ordinal),
    )
    .arc()
}

/// `k` independent branches `relu(matmul(a_i, b_i))` (square edge `s`)
/// reduced through `add`, then `softmax` and `reduce_sum`: exercises
/// matmul, relu, add, softmax and reduce_sum across a partitioned plan.
pub fn branchy(k: usize, s: u32) -> Graph {
    let mut g = GraphBuilder::new();
    let mut outs = Vec::new();
    for i in 0..k {
        let a = g.input(&format!("a{i}"), Shape::matrix(s, s)).unwrap();
        let b = g.input(&format!("b{i}"), Shape::matrix(s, s)).unwrap();
        let m = g.matmul(a, b).unwrap();
        let sc = g.scale(m, 1.0 / s as f32).unwrap();
        outs.push(g.relu(sc).unwrap());
    }
    let mut acc = outs[0];
    for &o in &outs[1..] {
        acc = g.add(acc, o).unwrap();
    }
    let sm = g.softmax_rows(acc).unwrap();
    g.name(sm, "probs").unwrap();
    g.output(sm).unwrap();
    let total = g.reduce_sum(acc).unwrap();
    g.name(total, "total").unwrap();
    g.output(total).unwrap();
    g.build().unwrap()
}

/// Two-branch elementwise graph on length-`n` vectors (transfer-dominated
/// when `n` is small).
pub fn tiny(n: u32) -> Graph {
    let mut g = GraphBuilder::new();
    let a = g.input("a", Shape::vector(n)).unwrap();
    let b = g.input("b", Shape::vector(n)).unwrap();
    let r = g.relu(a).unwrap();
    let s = g.scale(b, 2.0).unwrap();
    let o = g.add(r, s).unwrap();
    g.output(o).unwrap();
    g.build().unwrap()
}

/// A long elementwise chain (liveness reuse target).
pub fn chain(len: usize, n: u32) -> Graph {
    let mut b = GraphBuilder::new();
    let mut t = b.input("x", Shape::vector(n)).unwrap();
    for i in 0..len {
        t = match i % 3 {
            0 => b.relu(t).unwrap(),
            1 => b.scale(t, 0.75).unwrap(),
            _ => b.add(t, t).unwrap(),
        };
    }
    b.output(t).unwrap();
    b.build().unwrap()
}

/// Deterministic inputs for every graph input.
pub fn inputs_for(g: &Graph) -> HostTensors {
    g.inputs
        .iter()
        .map(|&t| {
            let n = g.tensor(t).shape.numel() as usize;
            (t, reference::test_data(n, 101 + t.0 as u64))
        })
        .collect()
}

/// Assert every output equals the CPU reference oracle within a FIXED
/// graph-level tolerance: per element `|got - want| <= atol + 1e-4 *
/// |want|` with `atol = 1e-4 + rel * max|want|`, `rel = 1e-3` for scalar
/// (reduction) outputs and `1e-4` otherwise. This is deliberately NOT the
/// per-op `reference::tolerance` used by the single-op backend tests
/// (A2); it is a whole-graph bound for the A3-A6 scheduling/fault tests.
pub fn assert_matches_reference(g: &Graph, inputs: &HostTensors, got: &HostTensors) {
    let want = reference::run_graph(g, inputs).unwrap();
    assert_eq!(want.len(), got.len(), "output count");
    for (t, w) in &want {
        let v = got.get(t).unwrap_or_else(|| panic!("missing output {t}"));
        assert_eq!(v.len(), w.len(), "output {t} length");
        let maxabs = w.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let rel = if w.len() == 1 { 1e-3 } else { 1e-4 };
        let tol = 1e-4 + rel * maxabs;
        if let Some((i, a, b)) = reference::first_mismatch(v, w, 1e-4, tol) {
            panic!("output {t} mismatch at {i}: got {a}, want {b} (tol {tol})");
        }
    }
}

/// Assert two result sets agree within the same fixed graph-level
/// tolerance as [`assert_matches_reference`].
pub fn assert_close(a: &HostTensors, b: &HostTensors) {
    assert_eq!(a.len(), b.len());
    for (t, x) in a {
        let y = &b[t];
        let maxabs = y.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let rel = if y.len() == 1 { 1e-3 } else { 1e-4 };
        let tol = 1e-4 + rel * maxabs;
        if let Some((i, p, q)) = reference::first_mismatch(x, y, 1e-4, tol) {
            panic!("output {t} differs at {i}: {p} vs {q}");
        }
    }
}

/// Serialise timing-sensitive tests (calibration + admission) within one
/// test binary so concurrent tests do not distort each other's measurements.
pub fn serial() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
