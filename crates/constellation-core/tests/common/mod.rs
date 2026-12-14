//! Shared helpers for the core integration tests (graphs, devices, checks).
#![allow(dead_code)]

use constellation_core::device::DeviceInfo;
use constellation_core::reference;
use constellation_core::testing::{FixedCostModel, RefDevice};
use constellation_core::{
    BackendKind, DeviceId, DeviceKind, Graph, GraphBuilder, HostTensors, Runtime, RuntimeConfig,
    Shape, Topology,
};
use std::sync::Arc;
use std::time::Duration;

pub fn info(name: &str, kind: DeviceKind) -> DeviceInfo {
    DeviceInfo::new(BackendKind::Cpu, kind, name, "test", 0)
}

/// Seeded topology over `n` devices (dev0 is a GPU-like device).
pub fn topo(n: u32) -> Topology {
    let devs: Vec<(DeviceId, DeviceInfo)> = (0..n)
        .map(|i| {
            let k = if i == 0 {
                DeviceKind::IntegratedGpu
            } else {
                DeviceKind::Cpu
            };
            (DeviceId(i), info(&format!("d{i}"), k))
        })
        .collect();
    Topology::seeded("test-host", &devs)
}

/// Two independent branches `relu(matmul(a,b))`, `relu(matmul(b,a))`
/// joined by an add. `s` is the square edge.
pub fn two_branch_matmul(s: u32) -> Graph {
    let mut g = GraphBuilder::new();
    let a = g.input("a", Shape::matrix(s, s)).unwrap();
    let b = g.input("b", Shape::matrix(s, s)).unwrap();
    let m1 = g.matmul(a, b).unwrap();
    let r1 = g.relu(m1).unwrap();
    let m2 = g.matmul(b, a).unwrap();
    let r2 = g.relu(m2).unwrap();
    let o = g.add(r1, r2).unwrap();
    g.name(o, "out").unwrap();
    g.output(o).unwrap();
    g.build().unwrap()
}

/// Tiny two-branch elementwise graph where moves dominate.
pub fn two_branch_tiny(n: u32) -> Graph {
    let mut g = GraphBuilder::new();
    let a = g.input("a", Shape::vector(n)).unwrap();
    let b = g.input("b", Shape::vector(n)).unwrap();
    let r = g.relu(a).unwrap();
    let s = g.scale(b, 2.0).unwrap();
    let o = g.add(r, s).unwrap();
    g.output(o).unwrap();
    g.build().unwrap()
}

/// `k` independent branches `relu(scale(x_i))` summed pairwise into one
/// output.
pub fn branches(k: usize, n: u32) -> Graph {
    let mut g = GraphBuilder::new();
    let mut outs = Vec::new();
    for i in 0..k {
        let x = g.input(&format!("x{i}"), Shape::vector(n)).unwrap();
        let s = g.scale(x, 0.5 + i as f32).unwrap();
        outs.push(g.relu(s).unwrap());
    }
    let mut acc = outs[0];
    for &o in &outs[1..] {
        acc = g.add(acc, o).unwrap();
    }
    g.name(acc, "out").unwrap();
    g.output(acc).unwrap();
    g.build().unwrap()
}

/// Deterministic inputs for every graph input.
pub fn inputs_for(g: &Graph) -> HostTensors {
    g.inputs
        .iter()
        .map(|&t| {
            let n = g.tensor(t).shape.numel() as usize;
            (t, reference::test_data(n, 11 + t.0 as u64))
        })
        .collect()
}

/// Compare every output against the reference oracle.
pub fn assert_matches_reference(g: &Graph, inputs: &HostTensors, got: &HostTensors) {
    let want = reference::run_graph(g, inputs).unwrap();
    assert_eq!(want.len(), got.len());
    for (t, w) in &want {
        let v = &got[t];
        let tol = 1e-4 + 1e-4 * w.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        if let Some((i, a, b)) = reference::first_mismatch(v, w, 1e-4, tol) {
            panic!("output {t} mismatch at {i}: got {a}, want {b}");
        }
    }
}

pub fn ref_dev(name: &str, kind: DeviceKind, delay_ms: u64) -> Arc<dyn constellation_core::Device> {
    RefDevice::new(name, kind, Duration::from_millis(delay_ms)).arc()
}

/// Runtime over explicit devices with a deterministic cost model.
pub fn runtime(devs: Vec<Arc<dyn constellation_core::Device>>, cfg: RuntimeConfig) -> Runtime {
    let rt = Runtime::from_devices(devs, Vec::new(), cfg).unwrap();
    rt.set_cost_model(Box::new(FixedCostModel::default()));
    rt
}
