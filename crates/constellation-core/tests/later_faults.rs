//! T6: a device that fails while old work and memory are cleared up, after
//! the attempt that left them.

mod common;

use common::*;
use constellation_core::device::Completion;
use constellation_core::{
    BufferHandle, Device, DeviceId, DeviceInfo, DeviceKind, Error, Graph, NodeId, Result,
    RunOptions, Runtime, RuntimeConfig, Submission, Ticket,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
use std::time::Duration;

/// `late`: while set, no launch comes back. `full_frees`: so many calls of
/// `free` report out of memory. `bad_frees`: so many after those report a
/// device error. `live`: buffers held.
struct Scripted {
    inner: Arc<dyn Device>,
    late: AtomicBool,
    full_frees: AtomicU32,
    bad_frees: AtomicU32,
    live: AtomicU32,
}

fn take(n: &AtomicU32) -> bool {
    let v = n.load(SeqCst);
    n.store(v.saturating_sub(1), SeqCst);
    v > 0
}

impl Device for Scripted {
    fn info(&self) -> &DeviceInfo {
        self.inner.info()
    }
    fn alloc(&self, bytes: u64) -> Result<BufferHandle> {
        let b = self.inner.alloc(bytes)?;
        self.live.fetch_add(1, SeqCst);
        Ok(b)
    }
    fn free(&self, b: BufferHandle) -> Result<()> {
        if take(&self.full_frees) {
            return Err(Error::OutOfMemory {
                device: "scripted".into(),
                requested: 0,
            });
        }
        if take(&self.bad_frees) {
            return Err(Error::device("scripted", "lost while freeing"));
        }
        self.inner.free(b)?;
        self.live.fetch_sub(1, SeqCst);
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
        if self.late.load(SeqCst) {
            return Err(Error::Timeout {
                device: "scripted".into(),
                after: d,
            });
        }
        self.inner.wait(t, d)
    }
    fn synchronize(&self) -> Result<()> {
        self.inner.synchronize()
    }
    fn abandon(&self, t: Ticket) {
        self.inner.abandon(t)
    }
}

/// The scripted device is 0, a healthy one is 1.
fn setup(late: bool, full_frees: u32, bad_frees: u32) -> (Arc<Scripted>, Runtime) {
    let dev = Arc::new(Scripted {
        inner: ref_dev("scripted", DeviceKind::Cpu, 0),
        late: AtomicBool::new(late),
        full_frees: AtomicU32::new(full_frees),
        bad_frees: AtomicU32::new(bad_frees),
        live: AtomicU32::new(0),
    });
    let rt = runtime(
        vec![dev.clone(), ref_dev("cpu", DeviceKind::Cpu, 0)],
        RuntimeConfig::default(),
    );
    (dev, rt)
}

fn on_device_0(g: &Graph) -> RunOptions {
    let pinned: BTreeMap<NodeId, DeviceId> = g.nodes.iter().map(|n| (n.id, DeviceId(0))).collect();
    RunOptions {
        pinned,
        ..Default::default()
    }
}

/// `free` fails when the attempt ends, when the run ends, and on restore.
#[test]
fn t6_restore_says_that_the_device_failed_again() {
    let (dev, rt) = setup(false, 0, 3);
    let g = branches(2, 64);
    let inputs = inputs_for(&g);
    rt.run_with(&g, &inputs, &on_device_0(&g)).unwrap();
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
    let e = rt
        .restore(DeviceId(0))
        .expect_err("the device failed again");
    assert!(e.to_string().contains("lost while freeing"), "{e}");
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
    // It is well again, and the operator tries once more.
    rt.restore(DeviceId(0)).unwrap();
    assert_eq!(rt.quarantined(), vec![]);
    assert_eq!(dev.live.load(SeqCst), 0, "buffers still held");
}

/// The old work comes back after the restore, and freeing its memory fails
/// when the next run begins.
#[test]
fn t6_the_next_run_reports_that_the_device_failed_again() {
    let (dev, rt) = setup(true, 0, 0);
    let g = branches(2, 64);
    let inputs = inputs_for(&g);
    rt.run_with(&g, &inputs, &on_device_0(&g)).unwrap();
    rt.restore(DeviceId(0)).unwrap();
    assert!(dev.live.load(SeqCst) > 0);
    dev.late.store(false, SeqCst);
    dev.bad_frees.store(1, SeqCst);
    let r = rt.run_with(&g, &inputs, &on_device_0(&g)).unwrap();
    assert_matches_reference(&g, &inputs, &r.outputs);
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
    assert_eq!(r.report.faults.len(), 1, "{:?}", r.report.faults);
    let f = &r.report.faults[0];
    assert!(f.sticky && f.device == DeviceId(0), "{f:?}");
    assert!(f.error.contains("lost while freeing"), "{f:?}");
    rt.restore(DeviceId(0)).unwrap();
    assert_eq!(dev.live.load(SeqCst), 0, "buffers still held");
}

/// `free` first says out of memory (no quarantine), then, when the run ends,
/// that the device failed.
#[test]
fn t6_a_device_error_after_a_full_free_quarantines() {
    let (_, rt) = setup(false, 1, 1);
    let g = branches(2, 64);
    let inputs = inputs_for(&g);
    let r = rt.run_with(&g, &inputs, &on_device_0(&g)).unwrap();
    assert_matches_reference(&g, &inputs, &r.outputs);
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
    assert_eq!(r.report.faults.len(), 1, "{:?}", r.report.faults);
    let f = &r.report.faults[0];
    assert!(f.sticky && f.error.contains("lost while freeing"), "{f:?}");
}

/// Passes at 90d4f7e and has to go on passing: old work that is merely not
/// back yet is no new fault. Else a device with one lost launch could never
/// be restored.
#[test]
fn t6_guard_old_work_that_is_not_back_does_not_stop_a_restore() {
    let (dev, rt) = setup(true, 0, 0);
    let g = branches(2, 64);
    let inputs = inputs_for(&g);
    rt.run_with(&g, &inputs, &on_device_0(&g)).unwrap();
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
    rt.restore(DeviceId(0)).unwrap();
    assert_eq!(rt.quarantined(), vec![]);
    assert!(dev.live.load(SeqCst) > 0, "freed under a launch");
    dev.late.store(false, SeqCst);
    let r = rt.run_with(&g, &inputs, &on_device_0(&g)).unwrap();
    assert_matches_reference(&g, &inputs, &r.outputs);
    assert!(r.report.faults.is_empty(), "{:?}", r.report.faults);
    assert_eq!(dev.live.load(SeqCst), 0, "buffers still held");
}

// The tests above came with the report. Those below cover the rest of the
// repair.

/// A device in use whose old launch has come back, and which fails when the
/// memory of that launch is freed.
fn about_to_fail(dev: &Scripted, rt: &Runtime, g: &Graph) {
    // Fails when there is no other device or no recovery is allowed.
    let _ = rt.run_with(g, &inputs_for(g), &on_device_0(g));
    rt.restore(DeviceId(0)).unwrap();
    assert!(dev.live.load(SeqCst) > 0);
    dev.late.store(false, SeqCst);
    dev.bad_frees.store(1, SeqCst);
}

#[test]
fn a_device_that_the_run_may_not_use_is_reported_too() {
    let (dev, rt) = setup(true, 0, 0);
    let g = branches(2, 64);
    about_to_fail(&dev, &rt, &g);
    let opts = RunOptions {
        devices: Some(vec![DeviceId(1)]),
        ..Default::default()
    };
    let r = rt.run_with(&g, &inputs_for(&g), &opts).unwrap();
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
    assert_eq!(r.report.faults.len(), 1, "{:?}", r.report.faults);
    assert!(r.report.replans.is_empty(), "the plan did not need it");
    assert!(r.report.nodes.iter().all(|n| n.device == DeviceId(1)));
}

/// Nothing has run yet, so planning again is no recovery and nothing is
/// executed twice.
#[test]
fn planning_again_before_the_run_is_not_a_recovery() {
    let (dev, _) = setup(true, 0, 0);
    let mut config = RuntimeConfig::default();
    config.executor.max_recoveries = 0;
    let rt = runtime(
        vec![dev.clone(), ref_dev("cpu", DeviceKind::Cpu, 0)],
        config,
    );
    let g = branches(2, 64);
    let inputs = inputs_for(&g);
    about_to_fail(&dev, &rt, &g);
    let r = rt.run_with(&g, &inputs, &on_device_0(&g)).unwrap();
    assert_matches_reference(&g, &inputs, &r.outputs);
    assert_eq!(r.report.replans.len(), 1);
    assert!(r.report.faults[0].reexecuted.is_empty());
    assert_eq!(r.report.nodes.len(), g.nodes.len());
    for n in &r.report.nodes {
        assert!(n.attempt == 0 && n.device == DeviceId(1), "{n:?}");
    }
}

#[test]
fn a_run_whose_only_device_has_just_failed_says_why() {
    let (dev, _) = setup(true, 0, 0);
    let rt = runtime(vec![dev.clone()], RuntimeConfig::default());
    let g = branches(2, 64);
    let inputs = inputs_for(&g);
    about_to_fail(&dev, &rt, &g);
    let e = rt.run(&g, &inputs).unwrap_err();
    assert!(matches!(e, Error::NoDevices(_)), "{e}");
    assert!(e.to_string().contains("lost while freeing"), "{e}");
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
    rt.restore(DeviceId(0)).unwrap();
    let r = rt.run(&g, &inputs).unwrap();
    assert_matches_reference(&g, &inputs, &r.outputs);
    assert_eq!(dev.live.load(SeqCst), 0, "buffers still held");
}

/// `restore` answers for the device it was asked about.
#[test]
fn restore_of_one_device_quarantines_another_that_fails() {
    let (dev, rt) = setup(true, 0, 0);
    let g = branches(2, 64);
    about_to_fail(&dev, &rt, &g);
    rt.restore(DeviceId(1)).unwrap();
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
}
