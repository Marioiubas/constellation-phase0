//! A3 on real hardware: a multi-op graph partitioned by the HEFT scheduler
//! across the Metal GPU, the host CPU and a throttled virtual CPU, run
//! end-to-end with explicit cross-device transfers, equal to both the CPU
//! reference oracle and a single-device Metal run.

use constellation_core::{
    CalibrationOptions, DeviceId, DeviceKind, Location, NodeId, RunOptions, Runtime, RuntimeConfig,
    ScheduleMode,
};
use constellation_integration::*;
use std::collections::BTreeMap;

fn runtime_mcv() -> Option<Runtime> {
    let m = metal()?;
    let devs = vec![m, cpu(), virtual_cpu("slow3x", 3.0, 1)];
    let rt = Runtime::from_devices(devs, Vec::new(), RuntimeConfig::default()).unwrap();
    // Measured (not seeded) costs, so HEFT partitions on real numbers.
    rt.calibrate(&CalibrationOptions::quick()).unwrap();
    Some(rt)
}

#[test]
fn a3_scheduler_partitions_across_metal_and_cpu_and_matches_reference() {
    let Some(rt) = runtime_mcv() else { return };
    let kinds: Vec<DeviceKind> = rt.devices().iter().map(|s| s.device.info().kind).collect();
    assert_eq!(
        kinds[0],
        DeviceKind::IntegratedGpu,
        "dev0 must be the Metal GPU"
    );
    let g = branchy(4, 256);
    let inputs = inputs_for(&g);
    let opts = RunOptions {
        mode: Some(ScheduleMode::ForceHeterogeneous),
        ..Default::default()
    };
    let r = rt.run_with(&g, &inputs, &opts).unwrap();
    let plan = &r.report.plan;
    let used = plan.devices_used();
    eprintln!("A3 forced-hetero placement: used={used:?}");
    for (i, p) in plan.placements.iter().enumerate() {
        eprintln!(
            "  node {i} {:?} -> {}",
            g.node(NodeId(i as u32)).op,
            p.device
        );
    }
    assert!(used.len() >= 2, "scheduler must use >= 2 devices: {used:?}");
    assert!(
        used.contains(&DeviceId(0)),
        "the Metal GPU must receive work: {used:?}"
    );
    let used_kinds: Vec<DeviceKind> = used
        .iter()
        .map(|d| rt.device(*d).unwrap().device.info().kind)
        .collect();
    assert!(
        used_kinds
            .iter()
            .any(|k| matches!(k, DeviceKind::Cpu | DeviceKind::Virtual)),
        "a CPU (host or virtual) must receive work too: {used_kinds:?}"
    );
    assert!(
        used_kinds.iter().any(|k| *k != used_kinds[0]),
        "devices must be dissimilar: {used_kinds:?}"
    );
    // Explicit, priced cross-device transfers were planned and executed.
    let planned = plan.cross_device_transfers().count();
    assert!(planned >= 1, "no cross-device transfers planned");
    for t in plan.cross_device_transfers() {
        assert!(t.predicted.mean > 0.0, "transfer {t:?} priced at zero");
    }
    let executed = r
        .report
        .transfers
        .iter()
        .filter(|t| matches!((t.from, t.to), (Location::Device(a), Location::Device(b)) if a != b))
        .count();
    assert!(executed >= 1, "no cross-device transfer executed");
    assert!(r.report.faults.is_empty());
    assert_matches_reference(&g, &inputs, &r.outputs);
    // Same answer as running everything on the Metal GPU alone.
    let single = RunOptions {
        mode: Some(ScheduleMode::SingleDevice(DeviceId(0))),
        ..Default::default()
    };
    let s = rt.run_with(&g, &inputs, &single).unwrap();
    assert_eq!(s.report.plan.devices_used(), vec![DeviceId(0)]);
    assert_close(&r.outputs, &s.outputs);
}

#[test]
fn a3_three_dissimilar_devices_all_execute_work() {
    let Some(rt) = runtime_mcv() else { return };
    let g = branchy(4, 128);
    let inputs = inputs_for(&g);
    // Branch i is nodes 3i..3i+2 (matmul, scale, relu). Pin branch 1 to the
    // host CPU and branch 2 to the throttled virtual CPU; HEFT places the rest.
    let mut pinned = BTreeMap::new();
    for n in 3..6 {
        pinned.insert(NodeId(n), DeviceId(1));
    }
    for n in 6..9 {
        pinned.insert(NodeId(n), DeviceId(2));
    }
    let opts = RunOptions {
        mode: Some(ScheduleMode::ForceHeterogeneous),
        pinned,
        ..Default::default()
    };
    let r = rt.run_with(&g, &inputs, &opts).unwrap();
    let used = r.report.plan.devices_used();
    assert!(used.contains(&DeviceId(1)) && used.contains(&DeviceId(2)));
    assert!(
        used.len() == 3,
        "expected Metal + CPU + virtual, got {used:?}"
    );
    for d in &r.report.devices {
        eprintln!(
            "  {} {:<24} nodes={} busy={:.3} ms predicted={:.3} ms",
            d.device,
            d.name,
            d.nodes,
            d.busy * 1e3,
            d.predicted_busy * 1e3
        );
        assert!(d.nodes >= 1, "device {} ran nothing", d.device);
    }
    assert_matches_reference(&g, &inputs, &r.outputs);
}
