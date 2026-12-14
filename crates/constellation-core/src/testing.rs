//! Test helpers usable from any crate's tests (core cannot dev-depend on a
//! backend crate without duplicating its types):
//!
//! * [`FixedCostModel`]: deterministic, injectable cost model
//!   (`Runtime::set_cost_model`) so admission/HEFT tests do not depend on
//!   uncalibrated priors (which always decline: std = mean).
//! * [`RefDevice`]: an asynchronous device backed by [`crate::reference`],
//!   with an internal queue thread (so `wait(timeout)` really times out)
//!   and an optional per-launch delay (slowed readers, timeout tests).

use crate::cost::{CostModel, Prediction, PredictionErrorReport};
use crate::device::{Completion, CompletionStatus, Device, DeviceCaps, DeviceInfo, Submission};
use crate::error::{Error, Result};
use crate::op::{Dims, Op};
use crate::reference;
use crate::topology::{Location, Topology};
use crate::types::{BackendKind, BufferHandle, DeviceId, DeviceKind, Seconds, Ticket};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Deterministic cost model: compute = `launch + per_unit[d] * (flops +
/// bytes)`, every move = `move_latency + bytes / move_bandwidth`, sync =
/// `sync`; std = `rel_std * mean`. Observations are ignored.
#[derive(Debug, Clone, PartialEq)]
pub struct FixedCostModel {
    /// Seconds per work unit per device (default `default_per_unit`).
    pub per_unit: BTreeMap<DeviceId, f64>,
    pub default_per_unit: f64,
    pub launch: Seconds,
    pub sync: Seconds,
    pub move_bandwidth: f64,
    pub move_latency: Seconds,
    pub rel_std: f64,
}

impl Default for FixedCostModel {
    fn default() -> Self {
        FixedCostModel {
            per_unit: BTreeMap::new(),
            default_per_unit: 1e-9,
            launch: 5e-6,
            sync: 5e-6,
            move_bandwidth: 8e9,
            move_latency: 20e-6,
            rel_std: 0.05,
        }
    }
}

impl FixedCostModel {
    fn pred(&self, mean: Seconds) -> Prediction {
        Prediction {
            mean,
            std: self.rel_std * mean,
            samples: 100,
        }
    }
    /// Builder: set a device's seconds per work unit.
    pub fn with_device(mut self, d: DeviceId, per_unit: f64) -> Self {
        self.per_unit.insert(d, per_unit);
        self
    }
}

impl CostModel for FixedCostModel {
    fn predict_compute(&self, device: DeviceId, op: &Op, dims: Dims) -> Prediction {
        let u = self
            .per_unit
            .get(&device)
            .copied()
            .unwrap_or(self.default_per_unit);
        self.pred(self.launch + u * (op.flops(dims) + op.bytes_moved(dims)))
    }
    fn predict_transfer(&self, t: &Topology, a: DeviceId, b: DeviceId, bytes: u64) -> Prediction {
        self.predict_move(t, Location::Device(a), Location::Device(b), bytes)
    }
    fn predict_sync(&self, _device: DeviceId) -> Prediction {
        self.pred(self.sync)
    }
    fn predict_move(&self, _t: &Topology, from: Location, to: Location, bytes: u64) -> Prediction {
        if from == to || bytes == 0 {
            return Prediction::exact(0.0);
        }
        self.pred(self.move_latency + bytes as f64 / self.move_bandwidth)
    }
    fn observe_compute(&mut self, _d: DeviceId, _op: &Op, _dims: Dims, _actual: Seconds) {}
    fn observe_transfer(&mut self, _: DeviceId, _: DeviceId, _: u64, _: Seconds, _: Seconds) {}
    fn observe_sync(&mut self, _device: DeviceId, _actual: Seconds) {}
    fn error_report(&self) -> PredictionErrorReport {
        PredictionErrorReport::default()
    }
}

struct Shared {
    bufs: Mutex<HashMap<u64, Vec<f32>>>,
    done: Mutex<HashMap<Ticket, Completion>>,
    cv: Condvar,
    delay: Duration,
}

type Job = (Ticket, Submission, Instant);

/// Asynchronous reference-semantics device for tests.
pub struct RefDevice {
    info: DeviceInfo,
    shared: Arc<Shared>,
    tx: Mutex<mpsc::Sender<Job>>,
    next: AtomicU64,
}

impl RefDevice {
    /// `delay` is added to every launch (Duration::ZERO for none).
    pub fn new(name: &str, kind: DeviceKind, delay: Duration) -> RefDevice {
        let mut info = DeviceInfo::new(BackendKind::Cpu, kind, name, "constellation-test", 0);
        info.memory_bytes = 1 << 30;
        info.unified_memory = true;
        info.caps = DeviceCaps::default();
        let shared = Arc::new(Shared {
            bufs: Mutex::new(HashMap::new()),
            done: Mutex::new(HashMap::new()),
            cv: Condvar::new(),
            delay,
        });
        let (tx, rx) = mpsc::channel::<Job>();
        let sh = Arc::clone(&shared);
        std::thread::spawn(move || {
            while let Ok((ticket, work, t0)) = rx.recv() {
                let status = match run(&sh, &work) {
                    Ok(()) => CompletionStatus::Ok,
                    Err(e) => CompletionStatus::Failed(e),
                };
                let c = Completion::new(
                    ticket,
                    work.generation,
                    status,
                    None,
                    t0.elapsed().as_secs_f64(),
                );
                lock(&sh.done).insert(ticket, c);
                sh.cv.notify_all();
            }
        });
        RefDevice {
            info,
            shared,
            tx: Mutex::new(tx),
            next: AtomicU64::new(1),
        }
    }

    pub fn arc(self) -> Arc<dyn Device> {
        Arc::new(self)
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn run(sh: &Shared, work: &Submission) -> Result<()> {
    for l in &work.launches {
        if !sh.delay.is_zero() {
            std::thread::sleep(sh.delay);
        }
        let lens = reference::input_lens(&l.op, l.dims);
        let ins: Vec<Vec<f32>> = {
            let bufs = lock(&sh.bufs);
            l.inputs
                .iter()
                .zip(&lens)
                .map(|(b, &n)| {
                    bufs.get(&b.0)
                        .filter(|v| v.len() >= n)
                        .map(|v| v[..n].to_vec())
                        .ok_or_else(|| Error::InvalidArgument(format!("bad input buffer {}", b.0)))
                })
                .collect::<Result<_>>()?
        };
        let mut out = vec![0.0f32; reference::output_len(&l.op, l.dims)];
        let refs: Vec<&[f32]> = ins.iter().map(|v| v.as_slice()).collect();
        reference::execute(&l.op, l.dims, &refs, &mut out)?;
        let mut bufs = lock(&sh.bufs);
        let dst = bufs
            .get_mut(&l.output.0)
            .filter(|v| v.len() >= out.len())
            .ok_or_else(|| Error::InvalidArgument(format!("bad output buffer {}", l.output.0)))?;
        dst[..out.len()].copy_from_slice(&out);
    }
    Ok(())
}

impl Device for RefDevice {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }
    fn alloc(&self, bytes: u64) -> Result<BufferHandle> {
        let h = self.next.fetch_add(1, Ordering::SeqCst);
        lock(&self.shared.bufs).insert(h, vec![0.0; bytes.div_ceil(4) as usize]);
        Ok(BufferHandle(h))
    }
    fn free(&self, buf: BufferHandle) -> Result<()> {
        lock(&self.shared.bufs)
            .remove(&buf.0)
            .map(|_| ())
            .ok_or_else(|| Error::InvalidArgument(format!("free of unknown buffer {}", buf.0)))
    }
    fn write(&self, buf: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        let mut bufs = lock(&self.shared.bufs);
        let v = bufs
            .get_mut(&buf.0)
            .ok_or_else(|| Error::InvalidArgument(format!("write to unknown buffer {}", buf.0)))?;
        let bytes = crate::device::helpers::f32_bytes_mut(v);
        let (o, n) = (offset as usize, data.len());
        if o + n > bytes.len() {
            return Err(Error::InvalidArgument("write out of bounds".into()));
        }
        bytes[o..o + n].copy_from_slice(data);
        Ok(())
    }
    fn read(&self, buf: BufferHandle, offset: u64, out: &mut [u8]) -> Result<()> {
        let bufs = lock(&self.shared.bufs);
        let v = bufs
            .get(&buf.0)
            .ok_or_else(|| Error::InvalidArgument(format!("read of unknown buffer {}", buf.0)))?;
        let bytes = crate::device::helpers::f32_bytes(v);
        let (o, n) = (offset as usize, out.len());
        if o + n > bytes.len() {
            return Err(Error::InvalidArgument("read out of bounds".into()));
        }
        out.copy_from_slice(&bytes[o..o + n]);
        Ok(())
    }
    fn submit(&self, work: Submission) -> Result<Ticket> {
        for l in &work.launches {
            crate::device::helpers::check_supported(&self.info, l)?;
        }
        let t = Ticket(self.next.fetch_add(1, Ordering::SeqCst));
        lock(&self.tx)
            .send((t, work, Instant::now()))
            .map_err(|_| Error::device(&self.info.name, "queue thread gone"))?;
        Ok(t)
    }
    fn wait(&self, ticket: Ticket, timeout: Duration) -> Result<Completion> {
        let deadline = Instant::now() + timeout;
        let mut done = lock(&self.shared.done);
        loop {
            if let Some(c) = done.remove(&ticket) {
                return Ok(c);
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(Error::Timeout {
                    device: self.info.name.clone(),
                    after: timeout,
                });
            }
            done = self
                .shared
                .cv
                .wait_timeout(done, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}
