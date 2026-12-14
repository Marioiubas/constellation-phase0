//! A5 fault tolerance: a device fails or hangs mid-graph; its in-flight
//! work is quarantined by generation, re-executed on the remaining
//! devices, late results are rejected as stale, and `restore` lifts the
//! (sticky) quarantine.

mod common;

use common::*;
use constellation_core::device::{Completion, CompletionStatus};
use constellation_core::{
    Device, DeviceId, DeviceKind, Error, ExecutorConfig, FaultMode, FaultSpec, FaultyDevice,
    Generation, NodeId, RunOptions, RuntimeConfig, Ticket,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

fn cfg(timeout_ms: u64) -> RuntimeConfig {
    RuntimeConfig {
        executor: ExecutorConfig {
            timeout: Duration::from_millis(timeout_ms),
            max_recoveries: 2,
            drain_timeout: Duration::from_millis(150),
        },
        ..Default::default()
    }
}

/// Four branches; the first two (four nodes) are pinned to device 0 so
/// several of its submissions are in flight when the fault triggers.
fn pinned_opts() -> RunOptions {
    let mut pinned = BTreeMap::new();
    for n in 0..4 {
        pinned.insert(NodeId(n), DeviceId(0));
    }
    RunOptions {
        pinned,
        ..Default::default()
    }
}

fn faulty(mode: FaultMode) -> Arc<FaultyDevice> {
    FaultyDevice::wrap_typed(
        ref_dev("flaky-gpu", DeviceKind::DiscreteGpu, 25),
        FaultSpec {
            after_submissions: 1,
            mode,
        },
    )
}

fn run_fault(mode: FaultMode) {
    let fd = faulty(mode);
    let dev0: Arc<dyn Device> = fd.clone();
    let rt = runtime(
        vec![dev0, ref_dev("healthy-cpu", DeviceKind::Cpu, 0)],
        cfg(300),
    );
    let g = branches(4, 4096);
    let inputs = inputs_for(&g);
    let r = rt.run_with(&g, &inputs, &pinned_opts()).unwrap();
    let rep = &r.report;
    // Correct final result despite the fault.
    assert_matches_reference(&g, &inputs, &r.outputs);
    // The faulted device was quarantined by generation (sticky).
    assert_eq!(rep.faults.len(), 1, "{:?}", rep.faults);
    let f = &rep.faults[0];
    assert_eq!(f.device, DeviceId(0));
    assert!(f.sticky);
    assert_eq!(f.new_generation, f.old_generation.next());
    assert!(!f.reexecuted.is_empty());
    assert_eq!(rep.replans.len(), 1);
    assert_eq!(rep.replan_maps.len(), 1);
    assert_eq!(rep.replans[0].devices_used(), vec![DeviceId(1)]);
    // Re-executed nodes are reported in original ids with attempt > 0.
    for n in &f.reexecuted {
        assert!(
            rep.nodes
                .iter()
                .any(|t| t.node == *n && t.attempt > 0 && t.device == DeviceId(1))
        );
    }
    // In-flight work was abandoned; its late completions were rejected.
    assert!(rep.abandoned >= 1);
    assert!(
        rep.stale_rejected >= 1,
        "stale_rejected = {}",
        rep.stale_rejected
    );
    assert!(rep.devices[0].quarantined);
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
    // The runtime's own guard rejects any late result of the old generation.
    let late = Completion::new(Ticket(1), f.old_generation, CompletionStatus::Ok, None, 0.0);
    assert!(matches!(
        rt.check_completion(DeviceId(0), &late),
        Err(Error::StaleGeneration { .. })
    ));
    for c in fd.release_hung() {
        assert!(rt.check_completion(DeviceId(0), &c).is_err());
    }
    // Quarantine is sticky: the next run avoids device 0 entirely.
    let again = rt.run(&g, &inputs).unwrap();
    assert!(!again.report.plan.devices_used().contains(&DeviceId(0)));
    assert!(again.report.faults.is_empty());
    assert_matches_reference(&g, &inputs, &again.outputs);
    // restore lifts the quarantine but never rolls the generation back.
    rt.restore(DeviceId(0)).unwrap();
    assert!(rt.quarantined().is_empty());
    assert!(rt.check_completion(DeviceId(0), &late).is_err());
    let fresh = Completion::new(Ticket(2), f.new_generation, CompletionStatus::Ok, None, 0.0);
    rt.check_completion(DeviceId(0), &fresh).unwrap();
    assert!(rt.restore(DeviceId(7)).is_err());
}

#[test]
fn a5_failed_submission_is_quarantined_and_reexecuted() {
    run_fault(FaultMode::FailSubmission);
}

#[test]
fn a5_hang_times_out_and_late_result_is_stale() {
    run_fault(FaultMode::Hang);
}

#[test]
fn every_device_failing_is_an_error_not_a_hang() {
    let a: Arc<dyn Device> = faulty(FaultMode::FailSubmission);
    let rt = runtime(vec![a], cfg(300));
    let g = branches(2, 256);
    let inputs = inputs_for(&g);
    let e = rt.run(&g, &inputs).unwrap_err();
    assert!(matches!(e, Error::NoDevices(_)), "{e}");
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
}

#[test]
fn run_restricted_to_devices_survives_recovery() {
    // Device 2 is outside the caller's allowed set: recovery must not use it.
    let fd = faulty(FaultMode::FailSubmission);
    let dev0: Arc<dyn Device> = fd;
    let rt = runtime(
        vec![
            dev0,
            ref_dev("allowed", DeviceKind::Cpu, 0),
            ref_dev("reserved", DeviceKind::Cpu, 0),
        ],
        cfg(300),
    );
    let g = branches(4, 1024);
    let inputs = inputs_for(&g);
    let mut opts = pinned_opts();
    opts.devices = Some(vec![DeviceId(0), DeviceId(1)]);
    let r = rt.run_with(&g, &inputs, &opts).unwrap();
    assert_matches_reference(&g, &inputs, &r.outputs);
    assert_eq!(r.report.faults.len(), 1);
    for p in &r.report.replans {
        assert!(!p.devices_used().contains(&DeviceId(2)));
    }
    assert!(r.report.nodes.iter().all(|n| n.device != DeviceId(2)));
    assert_eq!(
        r.report.devices.len(),
        2,
        "report covers the usable slots only"
    );
    let _ = Generation::ZERO;
}

/// Healthy device whose allocations always report out-of-memory.
struct NoMemory(Arc<dyn Device>);

impl Device for NoMemory {
    fn info(&self) -> &constellation_core::DeviceInfo {
        self.0.info()
    }
    fn alloc(&self, bytes: u64) -> constellation_core::Result<constellation_core::BufferHandle> {
        Err(Error::OutOfMemory {
            device: "tiny".into(),
            requested: bytes,
        })
    }
    fn free(&self, b: constellation_core::BufferHandle) -> constellation_core::Result<()> {
        self.0.free(b)
    }
    fn write(
        &self,
        b: constellation_core::BufferHandle,
        o: u64,
        d: &[u8],
    ) -> constellation_core::Result<()> {
        self.0.write(b, o, d)
    }
    fn read(
        &self,
        b: constellation_core::BufferHandle,
        o: u64,
        d: &mut [u8],
    ) -> constellation_core::Result<()> {
        self.0.read(b, o, d)
    }
    fn submit(&self, w: constellation_core::Submission) -> constellation_core::Result<Ticket> {
        self.0.submit(w)
    }
    fn wait(&self, t: Ticket, d: Duration) -> constellation_core::Result<Completion> {
        self.0.wait(t, d)
    }
    fn synchronize(&self) -> constellation_core::Result<()> {
        self.0.synchronize()
    }
}

#[test]
fn out_of_memory_is_a_per_run_exclusion_not_a_quarantine() {
    let small: Arc<dyn Device> = Arc::new(NoMemory(ref_dev("tiny", DeviceKind::Cpu, 0)));
    let rt = runtime(vec![small, ref_dev("big", DeviceKind::Cpu, 0)], cfg(300));
    let g = branches(4, 1024);
    let inputs = inputs_for(&g);
    let r = rt.run_with(&g, &inputs, &pinned_opts()).unwrap();
    assert_matches_reference(&g, &inputs, &r.outputs);
    assert_eq!(r.report.faults.len(), 1);
    assert!(!r.report.faults[0].sticky);
    assert_eq!(
        r.report.faults[0].old_generation,
        r.report.faults[0].new_generation
    );
    assert!(rt.quarantined().is_empty(), "OOM never quarantines");
    assert_eq!(r.report.stale_rejected, 0);
}
