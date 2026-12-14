//! Executor memory-safety and salvage rules (review round 1):
//! * a non-sticky (OOM) failed completion never turns its garbage output,
//!   or the outputs of later launches that read it, into salvaged data;
//! * a fatal stop never frees a buffer while a submission on another
//!   device may still use it;
//! * buffers of abandoned work still outstanding after a run are kept and
//!   freed once the late completions arrive (on restore / the next run);
//! * calibration survives one failing device.

mod common;

use common::*;
use constellation_core::device::{Completion, CompletionStatus};
use constellation_core::{
    BufferHandle, CalibrationOptions, Device, DeviceId, DeviceInfo, DeviceKind, Error,
    ExecutorConfig, NodeId, Result, RunOptions, RuntimeConfig, Submission, Ticket,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Debug, Clone, PartialEq)]
enum Ev {
    Submitted(Ticket),
    Completed(Ticket),
    Freed(BufferHandle),
}

/// Scriptable wrapper around a reference device.
#[derive(Default)]
struct Script {
    /// Submission index whose completion reports `Failed(OutOfMemory)`
    /// after its output buffer was overwritten with garbage.
    oom_at: Option<u32>,
    /// Every submit returns `InvalidArgument`.
    reject_submit: bool,
    /// While set, waits on submissions with index >= `hang_from` time out.
    hang: Option<(u32, Arc<AtomicBool>)>,
}

struct Scripted {
    inner: Arc<dyn Device>,
    s: Script,
    count: AtomicU32,
    outputs: Mutex<HashMap<Ticket, (u32, BufferHandle, u64)>>,
    log: Arc<Mutex<Vec<Ev>>>,
    allocs: AtomicU32,
}

impl Scripted {
    fn new(inner: Arc<dyn Device>, s: Script) -> Arc<Scripted> {
        Arc::new(Scripted {
            inner,
            s,
            count: AtomicU32::new(0),
            outputs: Mutex::new(HashMap::new()),
            log: Arc::new(Mutex::new(Vec::new())),
            allocs: AtomicU32::new(0),
        })
    }
    fn events(&self) -> Vec<Ev> {
        self.log.lock().unwrap().clone()
    }
    fn push(&self, e: Ev) {
        self.log.lock().unwrap().push(e);
    }
}

impl Device for Scripted {
    fn info(&self) -> &DeviceInfo {
        self.inner.info()
    }
    fn alloc(&self, bytes: u64) -> Result<BufferHandle> {
        self.allocs.fetch_add(1, Ordering::SeqCst);
        self.inner.alloc(bytes)
    }
    fn free(&self, b: BufferHandle) -> Result<()> {
        self.push(Ev::Freed(b));
        self.inner.free(b)
    }
    fn write(&self, b: BufferHandle, o: u64, d: &[u8]) -> Result<()> {
        self.inner.write(b, o, d)
    }
    fn read(&self, b: BufferHandle, o: u64, d: &mut [u8]) -> Result<()> {
        self.inner.read(b, o, d)
    }
    fn submit(&self, w: Submission) -> Result<Ticket> {
        if self.s.reject_submit {
            return Err(Error::InvalidArgument("scripted submit rejection".into()));
        }
        let n = self.count.fetch_add(1, Ordering::SeqCst);
        let out = w.launches[0].output;
        let len = w.launches[0].dims.m as u64 * w.launches[0].dims.n as u64;
        let t = self.inner.submit(w)?;
        self.outputs.lock().unwrap().insert(t, (n, out, len));
        self.push(Ev::Submitted(t));
        Ok(t)
    }
    fn wait(&self, t: Ticket, timeout: Duration) -> Result<Completion> {
        let (n, out, len) = self.outputs.lock().unwrap().get(&t).copied().unwrap();
        if let Some((from, gate)) = &self.s.hang
            && n >= *from
            && gate.load(Ordering::SeqCst)
        {
            std::thread::sleep(timeout.min(Duration::from_millis(50)));
            return Err(Error::Timeout {
                device: "scripted".into(),
                after: timeout,
            });
        }
        let mut c = self.inner.wait(t, timeout)?;
        self.push(Ev::Completed(t));
        if self.s.oom_at == Some(n) {
            let garbage = vec![12345.0f32; len.max(1) as usize];
            let bytes: Vec<u8> = garbage.iter().flat_map(|x| x.to_le_bytes()).collect();
            let _ = self.inner.write(out, 0, &bytes);
            c.status = CompletionStatus::Failed(Error::OutOfMemory {
                device: "scripted".into(),
                requested: 0,
            });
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

fn cfg(timeout_ms: u64, drain_ms: u64) -> RuntimeConfig {
    RuntimeConfig {
        executor: ExecutorConfig {
            timeout: Duration::from_millis(timeout_ms),
            max_recoveries: 2,
            drain_timeout: Duration::from_millis(drain_ms),
        },
        ..Default::default()
    }
}

fn pin(nodes: &[(u32, u32)]) -> RunOptions {
    let pinned: BTreeMap<NodeId, DeviceId> = nodes
        .iter()
        .map(|&(n, d)| (NodeId(n), DeviceId(d)))
        .collect();
    RunOptions {
        pinned,
        ..Default::default()
    }
}

#[test]
fn oom_failed_completion_output_is_never_salvaged() {
    // Device 0 runs branches 0 and 1; its FIRST launch (scale x0) "fails"
    // with OOM after scribbling garbage over its output. The launch after
    // it (relu of that garbage) completes Ok. Neither may be salvaged.
    let d0 = Scripted::new(
        ref_dev("oomy", DeviceKind::DiscreteGpu, 5),
        Script {
            oom_at: Some(0),
            ..Default::default()
        },
    );
    let dev0: Arc<dyn Device> = d0.clone();
    let rt = runtime(
        vec![dev0, ref_dev("cpu", DeviceKind::Cpu, 0)],
        cfg(2000, 500),
    );
    let g = branches(4, 512);
    let inputs = inputs_for(&g);
    let r = rt
        .run_with(&g, &inputs, &pin(&[(0, 0), (1, 0), (2, 0), (3, 0)]))
        .unwrap();
    assert_matches_reference(&g, &inputs, &r.outputs);
    assert_eq!(r.report.faults.len(), 1, "{:?}", r.report.faults);
    assert!(!r.report.faults[0].sticky);
    assert!(
        r.report.faults[0].reexecuted.contains(&NodeId(0)),
        "the failed node is recomputed: {:?}",
        r.report.faults[0].reexecuted
    );
    assert!(rt.quarantined().is_empty());
}

#[test]
fn fatal_stop_frees_buffers_only_after_inflight_work_completes() {
    // Device 0 (slow) gets branch 0; device 1 rejects every submission
    // (InvalidArgument = fatal). Device 0's buffers must not be freed
    // while its launch is still queued.
    let d0 = Scripted::new(
        ref_dev("slow", DeviceKind::DiscreteGpu, 150),
        Script::default(),
    );
    let d1 = Scripted::new(
        ref_dev("rejecting", DeviceKind::Cpu, 0),
        Script {
            reject_submit: true,
            ..Default::default()
        },
    );
    let (a, b): (Arc<dyn Device>, Arc<dyn Device>) = (d0.clone(), d1.clone());
    let rt = runtime(vec![a, b], cfg(5000, 500));
    let g = branches(2, 256);
    let inputs = inputs_for(&g);
    // Branch 0 (nodes 0,1) on device 0; everything else on device 1.
    let opts = pin(&[(0, 0), (1, 0), (2, 1), (3, 1), (4, 1)]);
    let e = rt.run_with(&g, &inputs, &opts).unwrap_err();
    assert!(matches!(e, Error::InvalidArgument(_)), "{e}");
    let ev = d0.events();
    let submitted: HashSet<Ticket> = ev
        .iter()
        .filter_map(|e| match e {
            Ev::Submitted(t) => Some(*t),
            _ => None,
        })
        .collect();
    assert!(
        !submitted.is_empty(),
        "device 0 must have work in flight when device 1 fails: {ev:?}"
    );
    let first_free = ev
        .iter()
        .position(|e| matches!(e, Ev::Freed(_)))
        .expect("device 0 buffers are freed");
    for t in &submitted {
        let done = ev
            .iter()
            .position(|e| *e == Ev::Completed(*t))
            .unwrap_or_else(|| panic!("{t:?} never completed: {ev:?}"));
        assert!(
            done < first_free,
            "buffer freed before {t:?} completed: {ev:?}"
        );
    }
    // Every allocation was released.
    let freed = ev.iter().filter(|e| matches!(e, Ev::Freed(_))).count();
    assert_eq!(freed as u32, d0.allocs.load(Ordering::SeqCst));
}

#[test]
fn outstanding_abandoned_work_keeps_buffers_until_it_returns() {
    let gate = Arc::new(AtomicBool::new(true));
    let d0 = Scripted::new(
        ref_dev("hung", DeviceKind::DiscreteGpu, 0),
        Script {
            hang: Some((1, gate.clone())),
            ..Default::default()
        },
    );
    let dev0: Arc<dyn Device> = d0.clone();
    let rt = runtime(vec![dev0, ref_dev("cpu", DeviceKind::Cpu, 0)], cfg(100, 20));
    let g = branches(4, 256);
    let inputs = inputs_for(&g);
    let r = rt
        .run_with(&g, &inputs, &pin(&[(0, 0), (1, 0), (2, 0), (3, 0)]))
        .unwrap();
    assert_matches_reference(&g, &inputs, &r.outputs);
    assert!(r.report.faults[0].sticky);
    let frees = |d: &Scripted| {
        d.events()
            .iter()
            .filter(|e| matches!(e, Ev::Freed(_)))
            .count()
    };
    // The hung work never came back: its buffers are kept, not freed.
    assert_eq!(frees(&d0), 0, "{:?}", d0.events());
    // The work comes back; restore reclaims the deferred buffers.
    gate.store(false, Ordering::SeqCst);
    rt.restore(DeviceId(0)).unwrap();
    assert_eq!(frees(&d0) as u32, d0.allocs.load(Ordering::SeqCst));
}

#[test]
fn calibration_survives_a_hung_device() {
    let gate = Arc::new(AtomicBool::new(true));
    let d0 = Scripted::new(
        ref_dev("hung", DeviceKind::DiscreteGpu, 0),
        Script {
            hang: Some((0, gate.clone())),
            ..Default::default()
        },
    );
    let dev0: Arc<dyn Device> = d0.clone();
    let rt = runtime(vec![dev0, ref_dev("cpu", DeviceKind::Cpu, 0)], cfg(100, 20));
    let mut opts = CalibrationOptions::quick();
    opts.ops = vec![constellation_core::OpKind::Add];
    let rep = rt.calibrate(&opts).unwrap();
    assert_eq!(rep.devices.len(), 1);
    assert_eq!(rep.devices[0].device, DeviceId(1));
    assert_eq!(rep.failures.len(), 1);
    assert_eq!(rep.failures[0].device, DeviceId(0));
    assert!(rep.failures[0].quarantined);
    assert_eq!(rt.quarantined(), vec![DeviceId(0)]);
    // The abandoned launch's buffers were never freed.
    assert!(!d0.events().iter().any(|e| matches!(e, Ev::Freed(_))));
}
