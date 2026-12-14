//! A5 on real hardware: a device fails or hangs mid-graph. Its in-flight
//! work is quarantined by generation tag, re-executed on the remaining real
//! devices, stale results of the failed generation are rejected, and the
//! final answer equals the reference.
//!
//! Faults are injected with `FaultyDevice` around a REAL device (the Metal
//! GPU or a virtual CPU): the wrapped device does the actual work; only the
//! completion is turned into a failure/timeout. A genuine Metal GPU fault
//! cannot be triggered on demand (see docs/runtime/STATUS.md).

use constellation_core::device::{Completion, CompletionStatus};
use constellation_core::{
    Device, DeviceId, Error, ExecutorConfig, FaultMode, FaultSpec, FaultyDevice, NodeId,
    RunOptions, Runtime, RuntimeConfig, Ticket,
};
use constellation_integration::*;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

fn cfg() -> RuntimeConfig {
    RuntimeConfig {
        executor: ExecutorConfig {
            timeout: Duration::from_millis(400),
            max_recoveries: 2,
            drain_timeout: Duration::from_millis(200),
        },
        ..Default::default()
    }
}

/// Pin the first two branches (nodes 0..6) to `dev` so several submissions
/// are in flight on it when the fault triggers.
fn pinned_to(dev: DeviceId) -> RunOptions {
    let mut pinned = BTreeMap::new();
    for n in 0..6 {
        pinned.insert(NodeId(n), dev);
    }
    RunOptions {
        pinned,
        ..Default::default()
    }
}

/// `devs[victim]` is wrapped with the fault; returns after all checks.
fn run_fault(mut devs: Vec<Arc<dyn Device>>, victim: usize, mode: FaultMode) {
    let fd = FaultyDevice::wrap_typed(
        devs[victim].clone(),
        FaultSpec {
            after_submissions: 1,
            mode,
        },
    );
    devs[victim] = fd.clone();
    let vid = DeviceId(victim as u32);
    let rt = Runtime::from_devices(devs, Vec::new(), cfg()).unwrap();
    let g = branchy(4, 128);
    let inputs = inputs_for(&g);
    let r = rt.run_with(&g, &inputs, &pinned_to(vid)).unwrap();
    let rep = &r.report;
    assert_matches_reference(&g, &inputs, &r.outputs);
    assert_eq!(rep.faults.len(), 1, "{:?}", rep.faults);
    let f = &rep.faults[0];
    eprintln!(
        "{mode:?} on {vid}: error={} reexecuted={:?} abandoned={} stale_rejected={} replans={}",
        f.error,
        f.reexecuted,
        rep.abandoned,
        rep.stale_rejected,
        rep.replans.len()
    );
    assert_eq!(f.device, vid);
    assert!(f.sticky);
    assert_eq!(f.new_generation, f.old_generation.next());
    assert!(!f.reexecuted.is_empty());
    assert!(!rep.replans.is_empty());
    for p in &rep.replans {
        assert!(!p.devices_used().contains(&vid), "replan reused {vid}");
    }
    for n in &f.reexecuted {
        assert!(
            rep.nodes
                .iter()
                .any(|t| t.node == *n && t.attempt > 0 && t.device != vid),
            "node {n} not re-executed on a healthy device"
        );
    }
    assert!(rep.abandoned >= 1);
    if mode == FaultMode::Hang {
        assert!(rep.stale_rejected >= 1, "late result was not rejected");
    }
    assert_eq!(rt.quarantined(), vec![vid]);
    // Any completion from the retired generation is rejected.
    let late = Completion::new(Ticket(1), f.old_generation, CompletionStatus::Ok, None, 0.0);
    assert!(matches!(
        rt.check_completion(vid, &late),
        Err(Error::StaleGeneration { .. })
    ));
    for c in fd.release_hung() {
        assert!(rt.check_completion(vid, &c).is_err());
    }
    // Sticky quarantine: the next run avoids the device and is still correct.
    let again = rt.run(&g, &inputs).unwrap();
    assert!(!again.report.plan.devices_used().contains(&vid));
    assert_matches_reference(&g, &inputs, &again.outputs);
    rt.restore(vid).unwrap();
    assert!(rt.quarantined().is_empty());
}

#[test]
fn a5_metal_failure_mid_graph_recovers_on_cpu() {
    let Some(m) = metal() else { return };
    run_fault(vec![m, cpu()], 0, FaultMode::FailSubmission);
}

#[test]
fn a5_metal_hang_times_out_and_stale_result_is_rejected() {
    let Some(m) = metal() else { return };
    run_fault(
        vec![m, cpu(), virtual_cpu("slow2x", 2.0, 1)],
        0,
        FaultMode::Hang,
    );
}

#[test]
fn a5_virtual_cpu_failure_recovers_on_metal() {
    let Some(m) = metal() else { return };
    run_fault(
        vec![m, virtual_cpu("flaky", 2.0, 1)],
        1,
        FaultMode::FailSubmission,
    );
}
