//! Salvage and release edge cases: a device that keeps failing the same
//! host read must not make the run loop forever, and a device that hangs
//! while a fatal error is unwinding the run is still quarantined.

mod common;

use common::*;
use constellation_core::device::Completion;
use constellation_core::{
    BufferHandle, Device, DeviceId, DeviceInfo, DeviceKind, Error, ExecutorConfig, NodeId, Result,
    RunOptions, RuntimeConfig, Submission, Ticket,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc;
use std::time::Duration;

fn cfg(timeout_ms: u64) -> RuntimeConfig {
    RuntimeConfig {
        executor: ExecutorConfig {
            timeout: Duration::from_millis(timeout_ms),
            max_recoveries: 2,
            drain_timeout: Duration::from_millis(100),
        },
        ..Default::default()
    }
}

/// Wraps a device; `read` always reports out-of-memory (as a D3D12/HIP
/// readback staging allocation can), and submission number
/// `fail_submit` (1-based, 0 = never) fails with `InvalidArgument`.
struct Wrapped {
    inner: Arc<dyn Device>,
    read_oom: bool,
    fail_submit: u32,
    reads: AtomicU32,
    submits: AtomicU32,
}

impl Wrapped {
    fn new(inner: Arc<dyn Device>, read_oom: bool, fail_submit: u32) -> Arc<Wrapped> {
        Arc::new(Wrapped {
            inner,
            read_oom,
            fail_submit,
            reads: AtomicU32::new(0),
            submits: AtomicU32::new(0),
        })
    }
}

impl Device for Wrapped {
    fn info(&self) -> &DeviceInfo {
        self.inner.info()
    }
    fn alloc(&self, bytes: u64) -> Result<BufferHandle> {
        self.inner.alloc(bytes)
    }
    fn free(&self, b: BufferHandle) -> Result<()> {
        self.inner.free(b)
    }
    fn write(&self, b: BufferHandle, o: u64, d: &[u8]) -> Result<()> {
        self.inner.write(b, o, d)
    }
    fn read(&self, b: BufferHandle, o: u64, d: &mut [u8]) -> Result<()> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        if self.read_oom {
            return Err(Error::OutOfMemory {
                device: "readback".into(),
                requested: d.len() as u64,
            });
        }
        self.inner.read(b, o, d)
    }
    fn submit(&self, w: Submission) -> Result<Ticket> {
        let n = self.submits.fetch_add(1, Ordering::SeqCst) + 1;
        if n == self.fail_submit {
            return Err(Error::InvalidArgument("injected bad submission".into()));
        }
        self.inner.submit(w)
    }
    fn wait(&self, t: Ticket, d: Duration) -> Result<Completion> {
        self.inner.wait(t, d)
    }
    fn synchronize(&self) -> Result<()> {
        self.inner.synchronize()
    }
    fn abandon(&self, t: Ticket) {
        self.inner.abandon(t)
    }
}

fn pin_all(g: &constellation_core::Graph, d: DeviceId) -> RunOptions {
    let pinned: BTreeMap<NodeId, DeviceId> = g.nodes.iter().map(|n| (n.id, d)).collect();
    RunOptions {
        pinned,
        ..Default::default()
    }
}

/// Run `f` on a thread and fail the test (instead of hanging the suite)
/// if it does not return within `secs`.
fn bounded<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(Duration::from_secs(secs))
        .expect("run did not return in bounded time (salvage loop)")
}

#[test]
fn read_oom_device_is_salvaged_without_looping() {
    let bad = Wrapped::new(ref_dev("oom-read", DeviceKind::DiscreteGpu, 0), true, 0);
    let bad_dyn: Arc<dyn Device> = bad.clone();
    let (reads, r, g, inputs) = bounded(20, move || {
        let rt = runtime(vec![bad_dyn, ref_dev("cpu", DeviceKind::Cpu, 0)], cfg(500));
        let g = branches(2, 256);
        let inputs = inputs_for(&g);
        let r = rt.run_with(&g, &inputs, &pin_all(&g, DeviceId(0)));
        (bad.reads.load(Ordering::SeqCst), r, g, inputs)
    });
    let r = r.expect("recovers on the healthy device");
    assert_matches_reference(&g, &inputs, &r.outputs);
    // The output download failed once; the device is never read again.
    assert_eq!(reads, 1, "faulted device was read {reads} times");
    assert_eq!(r.report.faults.len(), 1, "{:?}", r.report.faults);
    assert_eq!(r.report.faults[0].device, DeviceId(0));
    assert!(!r.report.faults[0].sticky, "OOM is a per-run exclusion");
    assert!(r.report.replans[0].devices_used() == vec![DeviceId(1)]);
}

#[test]
fn read_oom_on_the_only_device_is_an_error_not_a_hang() {
    let bad: Arc<dyn Device> = Wrapped::new(ref_dev("oom-read", DeviceKind::Cpu, 0), true, 0);
    let r = bounded(20, move || {
        let rt = runtime(vec![bad], cfg(500));
        let g = branches(2, 256);
        let inputs = inputs_for(&g);
        let r = rt.run(&g, &inputs);
        // The runtime lock was released: later calls return promptly.
        let _ = rt.quarantined();
        r.map(|_| ())
    });
    let e = r.unwrap_err();
    assert!(matches!(e, Error::NoDevices(_)), "{e}");
}

#[test]
fn device_hung_during_fatal_unwind_is_quarantined() {
    // Submission 1 runs for 1.5 s (longer than the 200 ms timeout);
    // submission 2 is rejected as InvalidArgument (fatal). Releasing the
    // attempt drains the device, which times out: that must quarantine it
    // (generation bumped) rather than be swallowed.
    let dev: Arc<dyn Device> = Wrapped::new(ref_dev("slow", DeviceKind::Cpu, 1500), false, 2);
    let (e, q) = bounded(30, move || {
        let rt = runtime(vec![dev], cfg(200));
        let g = branches(2, 64);
        let inputs = inputs_for(&g);
        let e = rt.run(&g, &inputs).unwrap_err();
        (e, rt.quarantined())
    });
    assert!(matches!(e, Error::InvalidArgument(_)), "{e}");
    assert_eq!(q, vec![DeviceId(0)]);
}
