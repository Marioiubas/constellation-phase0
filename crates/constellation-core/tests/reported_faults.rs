//! Faults found by external testing (T2, T3): a device that is only out of
//! memory, and a device that fails while its memory is freed.

mod common;

use common::*;
use constellation_core::device::{Completion, CompletionStatus};
use constellation_core::{
    BufferHandle, Device, DeviceId, DeviceInfo, DeviceKind, Error, GraphBuilder, NodeId, Result,
    RunOptions, RuntimeConfig, Shape, Submission, Ticket,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

/// `oom_waits`: so many completions report out of memory, from the first.
/// `lost_waits`: so many calls of `wait` fail with out of memory themselves,
/// so the launch stays in the queue.
/// `bad_frees`: so many calls of `free` report a device error.
struct Scripted {
    inner: Arc<dyn Device>,
    oom_waits: AtomicU32,
    lost_waits: AtomicU32,
    bad_frees: AtomicU32,
    live: AtomicU32,
}

// Newer toolchains call it `try_update`; older ones know only this name.
#[allow(deprecated)]
fn take(n: &AtomicU32) -> bool {
    n.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_sub(1))
        .is_ok()
}

impl Scripted {
    fn new(oom_waits: u32, lost_waits: u32, bad_frees: u32) -> Arc<Scripted> {
        Arc::new(Scripted {
            inner: ref_dev("scripted", DeviceKind::Cpu, 0),
            oom_waits: AtomicU32::new(oom_waits),
            lost_waits: AtomicU32::new(lost_waits),
            bad_frees: AtomicU32::new(bad_frees),
            live: AtomicU32::new(0),
        })
    }
}

impl Device for Scripted {
    fn info(&self) -> &DeviceInfo {
        self.inner.info()
    }
    fn alloc(&self, bytes: u64) -> Result<BufferHandle> {
        let b = self.inner.alloc(bytes)?;
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(b)
    }
    fn free(&self, b: BufferHandle) -> Result<()> {
        if take(&self.bad_frees) {
            return Err(Error::device("scripted", "lost while freeing"));
        }
        self.inner.free(b)?;
        self.live.fetch_sub(1, Ordering::SeqCst);
        Ok(())
    }
    fn write(&self, b: BufferHandle, o: u64, d: &[u8]) -> Result<()> {
        self.inner.write(b, o, d)
    }
    fn read(&self, b: BufferHandle, o: u64, d: &mut [u8]) -> Result<()> {
        self.inner.read(b, o, d)
    }
    fn submit(&self, w: Submission) -> Result<Ticket> {
        self.inner.submit(w)
    }
    fn wait(&self, t: Ticket, d: Duration) -> Result<Completion> {
        let oom = Error::OutOfMemory {
            device: "scripted".into(),
            requested: 1 << 20,
        };
        if take(&self.lost_waits) {
            return Err(oom);
        }
        let mut c = self.inner.wait(t, d)?;
        if take(&self.oom_waits) {
            c.status = CompletionStatus::Failed(oom);
        }
        Ok(c)
    }
    fn synchronize(&self) -> Result<()> {
        self.inner.synchronize()
    }
    fn abandon(&self, t: Ticket) {
        self.inner.abandon(t)
    }
}

fn pinned_to_dev0(g: &constellation_core::Graph) -> RunOptions {
    let pinned: BTreeMap<NodeId, DeviceId> = g.nodes.iter().map(|n| (n.id, DeviceId(0))).collect();
    RunOptions {
        pinned,
        ..Default::default()
    }
}

/// Three operations in a row: all three wait in the queue at once.
fn chain() -> constellation_core::Graph {
    let mut g = GraphBuilder::new();
    let x = g.input("x", Shape::vector(64)).unwrap();
    let a = g.scale(x, 2.0).unwrap();
    let b = g.relu(a).unwrap();
    let c = g.scale(b, 0.5).unwrap();
    g.output(c).unwrap();
    g.build().unwrap()
}

#[test]
fn t2_out_of_memory_never_quarantines() {
    for failures in 1..=3 {
        let dev = Scripted::new(failures, 0, 0);
        let rt = runtime(
            vec![dev, ref_dev("cpu", DeviceKind::Cpu, 0)],
            RuntimeConfig::default(),
        );
        let g = chain();
        let inputs = inputs_for(&g);
        let r = rt.run_with(&g, &inputs, &pinned_to_dev0(&g)).unwrap();
        assert_matches_reference(&g, &inputs, &r.outputs);
        assert!(!r.report.faults.is_empty());
        for f in &r.report.faults {
            assert!(!f.sticky, "{failures} failed launches: {f:?}");
        }
        assert_eq!(rt.quarantined(), vec![], "{failures} failed launches");
    }
}

/// Passes at 0a79ab6 and has to go on passing: a repair of T2 that never
/// gives up on the device would loop here for ever.
#[test]
fn t2_guard_a_wait_that_keeps_failing_ends() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let dev = Scripted::new(0, u32::MAX, 0);
        let rt = runtime(
            vec![dev, ref_dev("cpu", DeviceKind::Cpu, 0)],
            RuntimeConfig::default(),
        );
        let g = chain();
        let inputs = inputs_for(&g);
        let r = rt.run_with(&g, &inputs, &pinned_to_dev0(&g)).unwrap();
        assert_matches_reference(&g, &inputs, &r.outputs);
        tx.send(()).unwrap();
    });
    rx.recv_timeout(Duration::from_secs(20))
        .expect("the run did not end, or failed");
}

#[test]
fn t3_a_device_error_from_free_is_a_device_fault() {
    let dev = Scripted::new(0, 0, 1);
    let rt = runtime(
        vec![dev.clone(), ref_dev("cpu", DeviceKind::Cpu, 0)],
        RuntimeConfig::default(),
    );
    let g = branches(2, 64);
    let inputs = inputs_for(&g);
    let r = rt.run_with(&g, &inputs, &pinned_to_dev0(&g)).unwrap();
    // The outputs were complete before the memory was freed.
    assert_matches_reference(&g, &inputs, &r.outputs);
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
    assert_eq!(r.report.faults.len(), 1, "{:?}", r.report.faults);
    assert!(r.report.faults[0].sticky);
}

#[test]
fn t3_memory_whose_free_failed_is_not_forgotten() {
    let dev = Scripted::new(0, 0, 1);
    let rt = runtime(
        vec![dev.clone(), ref_dev("cpu", DeviceKind::Cpu, 0)],
        RuntimeConfig::default(),
    );
    let g = branches(2, 64);
    let inputs = inputs_for(&g);
    rt.run_with(&g, &inputs, &pinned_to_dev0(&g)).unwrap();
    rt.restore(DeviceId(0)).unwrap();
    rt.run(&g, &inputs).unwrap();
    assert_eq!(dev.live.load(Ordering::SeqCst), 0, "buffers still held");
}

// The tests above came with the report. Those below cover the rest of the
// repair.

fn with_cpu(dev: &Arc<Scripted>) -> constellation_core::Runtime {
    runtime(
        vec![dev.clone(), ref_dev("cpu", DeviceKind::Cpu, 0)],
        RuntimeConfig::default(),
    )
}

/// A `wait` that fails does not say that the launch is over, so the memory
/// it may use is kept until a later `wait` does.
#[test]
fn memory_is_kept_while_waits_fail() {
    let dev = Scripted::new(0, u32::MAX, 0);
    let rt = with_cpu(&dev);
    let g = chain();
    let r = rt
        .run_with(&g, &inputs_for(&g), &pinned_to_dev0(&g))
        .unwrap();
    assert!(r.report.faults[0].sticky);
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
    assert!(dev.live.load(Ordering::SeqCst) > 0, "freed under a launch");
    dev.lost_waits.store(0, Ordering::SeqCst);
    rt.restore(DeviceId(0)).unwrap();
    assert_eq!(dev.live.load(Ordering::SeqCst), 0, "buffers still held");
}

/// Out of memory from `wait` itself is a device fault on restore too.
#[test]
fn restore_says_that_old_work_cannot_be_waited_for() {
    let dev = Scripted::new(0, u32::MAX, 0);
    let rt = with_cpu(&dev);
    let g = chain();
    rt.run_with(&g, &inputs_for(&g), &pinned_to_dev0(&g))
        .unwrap();
    let e = rt.restore(DeviceId(0)).unwrap_err();
    assert!(matches!(e, Error::OutOfMemory { .. }), "{e}");
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
    assert!(dev.live.load(Ordering::SeqCst) > 0, "freed under a launch");
    dev.lost_waits.store(0, Ordering::SeqCst);
    rt.restore(DeviceId(0)).unwrap();
    assert_eq!(rt.quarantined(), vec![]);
    assert_eq!(dev.live.load(Ordering::SeqCst), 0, "buffers still held");
}

#[test]
fn a_device_fault_after_out_of_memory_quarantines_and_is_named() {
    let dev = Scripted::new(1, 0, 1);
    let rt = with_cpu(&dev);
    let g = chain();
    let inputs = inputs_for(&g);
    let r = rt.run_with(&g, &inputs, &pinned_to_dev0(&g)).unwrap();
    assert_matches_reference(&g, &inputs, &r.outputs);
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
    assert_eq!(r.report.faults.len(), 1, "{:?}", r.report.faults);
    let f = &r.report.faults[0];
    assert!(f.sticky && f.error.contains("lost while freeing"), "{f:?}");
}

/// `free` fails when the attempt ends, when the run ends and on restore,
/// which says so.
#[test]
fn a_free_that_keeps_failing_is_tried_again() {
    let dev = Scripted::new(0, 0, 3);
    let rt = with_cpu(&dev);
    let g = branches(2, 64);
    let inputs = inputs_for(&g);
    rt.run_with(&g, &inputs, &pinned_to_dev0(&g)).unwrap();
    let held = dev.live.load(Ordering::SeqCst);
    assert!(held > 0);
    rt.restore(DeviceId(0)).unwrap_err();
    assert_eq!(dev.live.load(Ordering::SeqCst), held);
    rt.run(&g, &inputs).unwrap();
    assert_eq!(dev.live.load(Ordering::SeqCst), 0, "buffers still held");
}

#[test]
fn calibration_reports_a_device_that_fails_while_freeing() {
    let dev = Scripted::new(0, 0, 1);
    let rt = with_cpu(&dev);
    let opts = constellation_core::CalibrationOptions {
        ops: vec![constellation_core::OpKind::Add],
        ..constellation_core::CalibrationOptions::quick()
    };
    let rep = rt.calibrate(&opts).unwrap();
    assert_eq!(rep.failures.len(), 1);
    assert_eq!(rep.failures[0].device, DeviceId(0));
    assert!(rep.failures[0].quarantined);
    assert_eq!(rep.devices.len(), 1, "the other device is calibrated");
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
}
