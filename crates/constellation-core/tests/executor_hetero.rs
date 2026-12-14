//! Executor end to end on reference devices: A3 heterogeneous execution
//! equals the reference, A6 slot reuse under a slowed reader, timing
//! report, input validation.

mod common;

use common::*;
use constellation_core::memory::plan_memory;
use constellation_core::{
    DeviceId, DeviceKind, GraphBuilder, Location, NodeId, RunOptions, RuntimeConfig, ScheduleMode,
    Shape,
};
use std::collections::BTreeMap;

#[test]
fn a3_auto_admits_and_runs_heterogeneously_matching_reference() {
    let rt = runtime(
        vec![
            ref_dev("gpu-like", DeviceKind::IntegratedGpu, 0),
            ref_dev("cpu-like", DeviceKind::Cpu, 0),
        ],
        RuntimeConfig::default(),
    );
    let g = two_branch_matmul(96);
    let inputs = inputs_for(&g);
    let r = rt.run(&g, &inputs).unwrap();
    let rep = &r.report;
    assert!(rep.plan.decision.admitted, "{:?}", rep.plan.decision);
    assert!(rep.plan.is_heterogeneous());
    assert_matches_reference(&g, &inputs, &r.outputs);
    // Explicit cross-device move happened and was timed.
    assert!(rep.transfers.iter().any(|t| matches!(
        (t.from, t.to),
        (Location::Device(a), Location::Device(b)) if a != b
    )));
    assert_eq!(rep.nodes.len(), g.nodes.len());
    let used: Vec<_> = rep.devices.iter().filter(|d| d.nodes > 0).collect();
    assert_eq!(used.len(), 2);
    assert!(rep.faults.is_empty() && rep.stale_rejected == 0);
    assert!(rep.peak_bytes <= rep.naive_bytes);
}

#[test]
fn a3_forced_split_over_three_dissimilar_devices() {
    let rt = runtime(
        vec![
            ref_dev("gpu-like", DeviceKind::DiscreteGpu, 0),
            ref_dev("cpu", DeviceKind::Cpu, 0),
            ref_dev("virtual-slow", DeviceKind::Virtual, 2),
        ],
        RuntimeConfig::default(),
    );
    let g = branches(6, 4096);
    let inputs = inputs_for(&g);
    let mut pinned = BTreeMap::new();
    pinned.insert(NodeId(0), DeviceId(2));
    pinned.insert(NodeId(2), DeviceId(1));
    let opts = RunOptions {
        mode: Some(ScheduleMode::ForceHeterogeneous),
        pinned,
        ..Default::default()
    };
    let r = rt.run_with(&g, &inputs, &opts).unwrap();
    assert!(r.report.plan.devices_used().len() >= 3);
    assert_matches_reference(&g, &inputs, &r.outputs);
    // Same graph, single device: identical outputs within tolerance.
    let single = RunOptions {
        mode: Some(ScheduleMode::SingleDevice(DeviceId(0))),
        ..Default::default()
    };
    let s = rt.run_with(&g, &inputs, &single).unwrap();
    assert_eq!(s.report.plan.devices_used(), vec![DeviceId(0)]);
    for (t, v) in &s.outputs {
        let h = &r.outputs[t];
        assert!(constellation_core::reference::allclose(h, v, 1e-5, 1e-5));
    }
}

#[test]
fn a6_slowed_reader_slot_reuse_is_fenced() {
    // S (slow) runs p = relu(x) then r = add(p, q) where q comes from F.
    // q's staging copy on S reuses x's slot while relu may still be queued
    // on S: without the release fence the host write would corrupt relu's
    // input.
    let n = 1 << 14;
    let mut b = GraphBuilder::new();
    let x = b.input("x", Shape::vector(n)).unwrap();
    let w = b.input("w", Shape::vector(n)).unwrap();
    let z = b.input("z", Shape::vector(n)).unwrap();
    let p = b.relu(x).unwrap(); // n0 on S
    let q = b.scale(w, 3.0).unwrap(); // n1 on F
    let r = b.add(p, q).unwrap(); // n2 on S
    let u = b.mul(z, z).unwrap(); // n3 on third device
    let o = b.add(r, u).unwrap(); // n4 on S
    b.output(o).unwrap();
    let g = b.build().unwrap();
    let rt = runtime(
        vec![
            ref_dev("fast", DeviceKind::Cpu, 0),
            ref_dev("slow-reader", DeviceKind::Virtual, 60),
            ref_dev("third", DeviceKind::Cpu, 0),
        ],
        RuntimeConfig::default(),
    );
    let (f, s, th) = (DeviceId(0), DeviceId(1), DeviceId(2));
    let mut pinned = BTreeMap::new();
    for (node, d) in [(0, s), (1, f), (2, s), (3, th), (4, s)] {
        pinned.insert(NodeId(node), d);
    }
    let opts = RunOptions {
        pinned,
        ..Default::default()
    };
    let plan = rt.plan(&g, &opts).unwrap();
    let mem = plan_memory(&g, &plan).unwrap();
    let pool = &mem.pools[&s];
    assert!(
        pool.peak_bytes < pool.naive_bytes,
        "slot reuse on the slow device"
    );
    let slot_x = mem.slot_of(s, x).unwrap();
    let reuses_x = pool
        .intervals
        .iter()
        .any(|iv| iv.tensor != x && iv.slot == slot_x);
    assert!(reuses_x, "a later tensor must take x's slot");
    let inputs = inputs_for(&g);
    for _ in 0..3 {
        let res = rt.run_with(&g, &inputs, &opts).unwrap();
        assert_matches_reference(&g, &inputs, &res.outputs);
        assert!(res.report.devices.iter().filter(|d| d.nodes > 0).count() == 3);
    }
}

#[test]
fn report_carries_predicted_vs_actual_and_feeds_the_cost_model() {
    let rt = constellation_core::Runtime::from_devices(
        vec![ref_dev("solo", DeviceKind::Cpu, 0)],
        Vec::new(),
        RuntimeConfig::default(),
    )
    .unwrap();
    let g = branches(2, 2048);
    let inputs = inputs_for(&g);
    let r = rt.run(&g, &inputs).unwrap();
    assert_matches_reference(&g, &inputs, &r.outputs);
    for nt in &r.report.nodes {
        assert!(nt.actual >= 0.0 && nt.predicted.mean > 0.0);
        assert_eq!(nt.attempt, 0);
    }
    // Uploads and the output download were timed and observed.
    assert!(r.report.transfers.iter().any(|t| t.from == Location::Host));
    assert!(r.report.transfers.iter().any(|t| t.to == Location::Host));
    let rep = rt.cost_report();
    assert!(!rep.transfer.is_empty(), "moves feed the cost model");
}

#[test]
fn bad_inputs_are_rejected_without_running() {
    let rt = runtime(
        vec![ref_dev("d", DeviceKind::Cpu, 0)],
        RuntimeConfig::default(),
    );
    let g = two_branch_tiny(8);
    let mut inputs = inputs_for(&g);
    inputs.values_mut().next().unwrap().pop();
    assert!(matches!(
        rt.run(&g, &inputs),
        Err(constellation_core::Error::InvalidArgument(_))
    ));
}
