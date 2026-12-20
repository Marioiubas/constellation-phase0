//! The CPU [`Device`]: a buffer table plus an in-order queue served by an
//! internal thread, so `submit` returns promptly and `wait(timeout)` is a
//! real deadline (ARCHITECTURE.md section 3, "Prompt submit").
//!
//! Buffers are individually locked (`RwLock<Vec<f32>>` behind an `Arc`), so
//! host `read`/`write` of one buffer never waits for queued work on other
//! buffers. Virtual devices execute the same kernels and then sleep-pad to
//! `slowdown x` the measured kernel time, plus a fixed per-submission
//! latency; the padding happens with no buffer lock held.

use crate::host;
use constellation_core::device::helpers::{check_supported, f32_bytes, f32_bytes_mut};
use constellation_core::{
    BackendKind, BufferHandle, Completion, CompletionStatus, Device, DeviceCaps, DeviceInfo,
    DeviceKind, Error, Result, Submission, Ticket,
};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock, mpsc};
use std::time::{Duration, Instant};

mod launch;
use launch::run;

/// Upper bound on [`Device::synchronize`], matching the GPU backends.
const SYNC_TIMEOUT: Duration = Duration::from_secs(120);

/// Construction options for one CPU device (real or virtual).
#[derive(Debug, Clone, PartialEq)]
pub struct CpuDeviceOptions {
    pub name: String,
    /// `DeviceKind::Cpu` for the real device, `DeviceKind::Virtual` for
    /// throttled stand-ins.
    pub kind: DeviceKind,
    pub ordinal: u32,
    /// Kernel worker threads (0 = available parallelism).
    pub threads: usize,
    /// Throughput throttle, >= 1.0: each launch is padded to `slowdown x`
    /// its measured kernel time.
    pub slowdown: f64,
    /// Fixed artificial latency added to every submission.
    pub latency: Duration,
    /// Allocation limit in bytes (None = host physical memory; 0 = none).
    pub memory_limit: Option<u64>,
}

impl CpuDeviceOptions {
    /// The real host CPU device.
    pub fn real(threads: usize) -> CpuDeviceOptions {
        CpuDeviceOptions {
            name: host::cpu_name(),
            kind: DeviceKind::Cpu,
            ordinal: 0,
            threads,
            slowdown: 1.0,
            latency: Duration::ZERO,
            memory_limit: None,
        }
    }

    /// A single-threaded virtual device `slowdown` times slower than its
    /// own kernel time.
    pub fn virtual_device(name: impl Into<String>, slowdown: f64) -> CpuDeviceOptions {
        CpuDeviceOptions {
            name: name.into(),
            kind: DeviceKind::Virtual,
            ordinal: 0,
            threads: 1,
            slowdown: slowdown.max(1.0),
            latency: Duration::ZERO,
            memory_limit: None,
        }
    }

    pub fn with_latency(mut self, latency: Duration) -> Self {
        self.latency = latency;
        self
    }
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }
    pub fn with_memory_limit(mut self, bytes: u64) -> Self {
        self.memory_limit = Some(bytes);
        self
    }
    pub fn with_ordinal(mut self, ordinal: u32) -> Self {
        self.ordinal = ordinal;
        self
    }
}

type Buf = Arc<RwLock<Vec<f32>>>;
type Job = (Ticket, Submission, Instant);

struct BufTable {
    map: HashMap<u64, (Buf, u64)>,
    allocated: u64,
}

#[derive(Default)]
struct QueueState {
    done: HashMap<Ticket, Completion>,
    /// Issued and not yet collected by `wait` (running or in `done`).
    issued: HashSet<Ticket>,
    pending: u64,
}

struct Shared {
    name: String,
    threads: usize,
    slowdown: f64,
    latency: Duration,
    bufs: Mutex<BufTable>,
    queue: Mutex<QueueState>,
    cv: Condvar,
}

/// A CPU compute device (see module doc).
pub struct CpuDevice {
    info: DeviceInfo,
    shared: Arc<Shared>,
    tx: Mutex<mpsc::Sender<Job>>,
    next_buf: AtomicU64,
    next_ticket: AtomicU64,
    memory_limit: u64,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl CpuDevice {
    pub fn new(opts: CpuDeviceOptions) -> CpuDevice {
        let threads = if opts.threads == 0 {
            host::available_threads()
        } else {
            opts.threads
        };
        let slowdown = if opts.slowdown.is_finite() {
            opts.slowdown.max(1.0)
        } else {
            1.0
        };
        let host_mem = host::memory_bytes();
        let memory_limit = opts.memory_limit.unwrap_or(host_mem);
        let vendor = match opts.kind {
            DeviceKind::Virtual => "constellation (virtual)",
            _ => host::vendor_of(&opts.name),
        };
        let mut info = DeviceInfo::new(
            BackendKind::Cpu,
            opts.kind,
            &opts.name,
            vendor,
            opts.ordinal,
        );
        info.driver = Some(format!("constellation-cpu {}", env!("CARGO_PKG_VERSION")));
        info.compute_capability = Some(std::env::consts::ARCH.to_string());
        info.memory_bytes = if memory_limit > 0 {
            memory_limit
        } else {
            host_mem
        };
        info.unified_memory = true;
        let mut caps = DeviceCaps::default();
        caps.device_timestamps = true;
        caps.async_submit = true;
        // Seed hints only (replaced by calibration): ~8 GFLOP/s per thread
        // for these straightforward kernels, ~50 GB/s host bandwidth.
        caps.peak_gflops_hint = 8.0 * threads as f64 / slowdown;
        caps.mem_bandwidth_gbs_hint = 50.0 / slowdown;
        if memory_limit > 0 {
            caps.max_buffer_bytes = memory_limit;
        }
        info.caps = caps;

        let shared = Arc::new(Shared {
            name: opts.name.clone(),
            threads,
            slowdown,
            latency: opts.latency,
            bufs: Mutex::new(BufTable {
                map: HashMap::new(),
                allocated: 0,
            }),
            queue: Mutex::new(QueueState::default()),
            cv: Condvar::new(),
        });
        let (tx, rx) = mpsc::channel::<Job>();
        let sh = Arc::clone(&shared);
        let spawned = std::thread::Builder::new()
            .name(format!("cst-cpu-{}", opts.name))
            .spawn(move || queue_thread(sh, rx));
        // If the OS refuses a thread, submissions fail with a Device error
        // (the receiver is dropped, so `send` fails) instead of panicking.
        drop(spawned);
        CpuDevice {
            info,
            shared,
            tx: Mutex::new(tx),
            next_buf: AtomicU64::new(1),
            next_ticket: AtomicU64::new(1),
            memory_limit,
        }
    }

    pub fn arc(self) -> Arc<dyn Device> {
        Arc::new(self)
    }

    /// Kernel worker threads used by this device.
    pub fn threads(&self) -> usize {
        self.shared.threads
    }
    /// Throughput throttle (1.0 for the real device).
    pub fn slowdown(&self) -> f64 {
        self.shared.slowdown
    }
    /// Bytes currently allocated on this device.
    pub fn allocated_bytes(&self) -> u64 {
        lock(&self.shared.bufs).allocated
    }

    fn buf(&self, h: BufferHandle, what: &str) -> Result<Buf> {
        lock(&self.shared.bufs)
            .map
            .get(&h.0)
            .map(|(b, _)| Arc::clone(b))
            .ok_or_else(|| Error::InvalidArgument(format!("{what} of unknown buffer {}", h.0)))
    }
}

fn queue_thread(sh: Arc<Shared>, rx: mpsc::Receiver<Job>) {
    while let Ok((ticket, work, t0)) = rx.recv() {
        crate::kernels::qos();
        let started = Instant::now();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&sh, &work)));
        let status = match result {
            Ok(Ok(())) => CompletionStatus::Ok,
            Ok(Err(e)) => CompletionStatus::Failed(e),
            Err(_) => CompletionStatus::Failed(Error::device(&sh.name, "kernel panicked")),
        };
        let device_time = started.elapsed().as_secs_f64();
        let c = Completion::new(
            ticket,
            work.generation,
            status,
            Some(device_time),
            t0.elapsed().as_secs_f64(),
        );
        let mut q = lock(&sh.queue);
        q.done.insert(ticket, c);
        q.pending = q.pending.saturating_sub(1);
        drop(q);
        sh.cv.notify_all();
    }
}

fn byte_range(len: usize, offset: u64, n: usize, what: &str) -> Result<std::ops::Range<usize>> {
    let o =
        usize::try_from(offset).map_err(|_| Error::InvalidArgument(format!("{what} offset")))?;
    match o.checked_add(n) {
        Some(end) if end <= len => Ok(o..end),
        _ => Err(Error::InvalidArgument(format!(
            "{what} out of bounds: offset {o} + {n} > {len}"
        ))),
    }
}

impl Device for CpuDevice {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn alloc(&self, bytes: u64) -> Result<BufferHandle> {
        let mut t = lock(&self.shared.bufs);
        let oom = || Error::OutOfMemory {
            device: self.info.name.clone(),
            requested: bytes,
        };
        if self.memory_limit > 0 && t.allocated.saturating_add(bytes) > self.memory_limit {
            return Err(oom());
        }
        let elems = usize::try_from(bytes.div_ceil(4)).map_err(|_| oom())?;
        let mut v = Vec::new();
        v.try_reserve_exact(elems).map_err(|_| oom())?;
        v.resize(elems, 0.0f32);
        let h = self.next_buf.fetch_add(1, Ordering::Relaxed);
        t.map.insert(h, (Arc::new(RwLock::new(v)), bytes));
        t.allocated += bytes;
        Ok(BufferHandle(h))
    }

    fn free(&self, buf: BufferHandle) -> Result<()> {
        let mut t = lock(&self.shared.bufs);
        match t.map.remove(&buf.0) {
            Some((_, bytes)) => {
                t.allocated = t.allocated.saturating_sub(bytes);
                Ok(())
            }
            None => Err(Error::InvalidArgument(format!(
                "free of unknown buffer {}",
                buf.0
            ))),
        }
    }

    fn write(&self, buf: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        let b = self.buf(buf, "write")?;
        let mut v = b.write().unwrap_or_else(|e| e.into_inner());
        let bytes = f32_bytes_mut(&mut v);
        let r = byte_range(bytes.len(), offset, data.len(), "write")?;
        bytes[r].copy_from_slice(data);
        Ok(())
    }

    fn read(&self, buf: BufferHandle, offset: u64, out: &mut [u8]) -> Result<()> {
        let b = self.buf(buf, "read")?;
        let v = b.read().unwrap_or_else(|e| e.into_inner());
        let bytes = f32_bytes(&v);
        let r = byte_range(bytes.len(), offset, out.len(), "read")?;
        out.copy_from_slice(&bytes[r]);
        Ok(())
    }

    fn submit(&self, work: Submission) -> Result<Ticket> {
        for l in &work.launches {
            check_supported(&self.info, l)?;
        }
        let t = Ticket(self.next_ticket.fetch_add(1, Ordering::SeqCst));
        {
            let mut q = lock(&self.shared.queue);
            q.pending += 1;
            q.issued.insert(t);
        }
        if lock(&self.tx).send((t, work, Instant::now())).is_err() {
            let mut q = lock(&self.shared.queue);
            q.pending = q.pending.saturating_sub(1);
            q.issued.remove(&t);
            return Err(Error::device(
                &self.info.name,
                "queue thread is not running",
            ));
        }
        Ok(t)
    }

    fn wait(&self, ticket: Ticket, timeout: Duration) -> Result<Completion> {
        if ticket.0 == 0 || ticket.0 >= self.next_ticket.load(Ordering::SeqCst) {
            return Err(Error::InvalidArgument(format!(
                "wait on unknown ticket {}",
                ticket.0
            )));
        }
        let deadline = Instant::now().checked_add(timeout);
        let mut q = lock(&self.shared.queue);
        loop {
            if let Some(c) = q.done.remove(&ticket) {
                q.issued.remove(&ticket);
                return Ok(c);
            }
            // Same contract as the GPU backends: a ticket already collected
            // is an argument error, never a (device-fault) timeout.
            if !q.issued.contains(&ticket) {
                return Err(Error::InvalidArgument(format!(
                    "unknown or already collected ticket {}",
                    ticket.0
                )));
            }
            let now = Instant::now();
            let left = match deadline {
                Some(d) if now >= d => {
                    return Err(Error::Timeout {
                        device: self.info.name.clone(),
                        after: timeout,
                    });
                }
                Some(d) => d - now,
                None => Duration::from_secs(3600),
            };
            q = self
                .shared
                .cv
                .wait_timeout(q, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    fn synchronize(&self) -> Result<()> {
        // Bounded like the GPU backends: a slow virtual device (latency /
        // slowdown) or a wedged queue yields Timeout, never a hang.
        let deadline = Instant::now() + SYNC_TIMEOUT;
        let mut q = lock(&self.shared.queue);
        while q.pending > 0 {
            let now = Instant::now();
            if now >= deadline {
                return Err(Error::Timeout {
                    device: self.info.name.clone(),
                    after: SYNC_TIMEOUT,
                });
            }
            q = self
                .shared
                .cv
                .wait_timeout(q, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        Ok(())
    }
}
