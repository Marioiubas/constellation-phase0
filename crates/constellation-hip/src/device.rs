//! One HIP device: hiprtc-compiled module, buffer table,
//! a non-blocking compute stream driven by a worker thread, and a separate
//! non-blocking copy stream for host-immediate `read`/`write`.
//!
//! Structural twin of `constellation-cuda/src/device.rs`.
//!
//! Threading: every method may be called from any thread, so each one makes
//! the device current first (`hipSetDevice` is cheap and per-thread).
//! Kernel launches happen only on the worker thread, in submission order. `read`/`write` use the copy stream, which is created
//! with `hipStreamNonBlocking`, so they never wait on queued compute work;
//! they poll with a deadline so a hung device yields `Error::Timeout`
//! instead of blocking forever. Copies go through a device-owned pinned
//! staging buffer (see `staging.rs`), so a timed-out async copy can never
//! touch the caller's slice after `read`/`write` returns.

use crate::api::*;
use crate::kernels::{LaunchConfig, launch_config};
use crate::queue::TicketTable;
use crate::staging::{Staging, TEARDOWN_TIMEOUT};
use crate::util::resolve_launch;
use constellation_core::device::helpers::check_supported;
use constellation_core::{
    BufferHandle, Completion, CompletionStatus, Device, DeviceInfo, Error, Generation,
    KernelParams, OpKind, Result, Submission, Ticket,
};
use std::collections::BTreeMap;
use std::ffi::{CString, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy)]
struct Buf {
    ptr: HipDevicePtr,
    bytes: u64,
}

/// Runtime objects owned by one device. Raw HIP handles are plain pointers
/// that may be used from any thread once the device is current, hence the
/// manual `Send`/`Sync`.
pub(crate) struct Inner {
    pub(crate) rt: Arc<Runtime>,
    pub(crate) ordinal: HipDeviceT,
    pub(crate) module: HipModule,
    pub(crate) functions: Vec<HipFunction>,
    pub(crate) compute: HipStream,
    pub(crate) copy: HipStream,
    pub(crate) label: String,
    buffers: Mutex<BTreeMap<u64, Buf>>,
    next_buf: AtomicU64,
    /// Serializes copies and owns the pinned staging buffer.
    copy_lock: Mutex<Staging>,
    pub(crate) tickets: TicketTable,
}

// SAFETY: HIP runtime handles may be used from any thread with the device
// made current (done by `bind`). Mutable state is behind Mutexes/atomics.
unsafe impl Send for Inner {}
// SAFETY: see above.
unsafe impl Sync for Inner {}

impl Inner {
    /// Create streams and module for device `ordinal` from a code object.
    pub(crate) fn create(
        rt: Arc<Runtime>,
        ordinal: HipDeviceT,
        code: &[u8],
        label: String,
    ) -> Result<Inner> {
        let mut inner = Inner {
            rt,
            ordinal,
            module: std::ptr::null_mut(),
            functions: Vec::new(),
            compute: std::ptr::null_mut(),
            copy: std::ptr::null_mut(),
            label,
            buffers: Mutex::new(BTreeMap::new()),
            next_buf: AtomicU64::new(1),
            copy_lock: Mutex::new(Staging::default()),
            tickets: TicketTable::new(),
        };
        // From here on `Drop for Inner` releases whatever was created.
        inner.bind()?;
        let d = inner.rt.clone();
        // SAFETY: out-pointers; device is current.
        unsafe {
            d.check(
                (d.hip_stream_create_with_flags)(&mut inner.compute, HIP_STREAM_NON_BLOCKING),
                &inner.label,
                "hipStreamCreateWithFlags(compute)",
            )?;
            d.check(
                (d.hip_stream_create_with_flags)(&mut inner.copy, HIP_STREAM_NON_BLOCKING),
                &inner.label,
                "hipStreamCreateWithFlags(copy)",
            )?;
        }
        // SAFETY: `code` is a complete code object produced by hiprtc.
        let rc = unsafe { (d.hip_module_load_data)(&mut inner.module, code.as_ptr().cast()) };
        if rc != HIP_SUCCESS {
            return Err(Error::KernelCompile {
                backend: constellation_core::BackendKind::Hip,
                message: format!("{}: hipModuleLoadData: {}", inner.label, d.error_text(rc)),
            });
        }
        for k in OpKind::ALL {
            let name = CString::new(k.kernel_name()).map_err(|e| Error::Internal(e.to_string()))?;
            let mut f: HipFunction = std::ptr::null_mut();
            // SAFETY: module loaded above; name is NUL-terminated.
            let rc = unsafe { (d.hip_module_get_function)(&mut f, inner.module, name.as_ptr()) };
            d.check(
                rc,
                &inner.label,
                &format!("hipModuleGetFunction({})", k.kernel_name()),
            )?;
            inner.functions.push(f);
        }
        Ok(inner)
    }

    /// Make this device current on the calling thread.
    pub(crate) fn bind(&self) -> Result<()> {
        // SAFETY: plain runtime call with a valid ordinal.
        let rc = unsafe { (self.rt.hip_set_device)(self.ordinal) };
        self.rt.check(rc, &self.label, "hipSetDevice")
    }

    fn lookup(&self, h: BufferHandle) -> Option<(u64, u64)> {
        let t = self.buffers.lock().unwrap_or_else(|p| p.into_inner());
        t.get(&h.0).map(|b| (b.ptr, b.bytes))
    }

    fn buffer_range(&self, h: BufferHandle, offset: u64, len: usize) -> Result<HipDevicePtr> {
        let (ptr, bytes) = self.lookup(h).ok_or_else(|| {
            Error::InvalidArgument(format!("{}: unknown buffer {}", self.label, h.0))
        })?;
        let end = offset.checked_add(len as u64);
        if end.is_none_or(|e| e > bytes) {
            return Err(Error::InvalidArgument(format!(
                "{}: range {offset}+{len} outside buffer {} of {bytes} bytes",
                self.label, h.0
            )));
        }
        Ok(ptr + offset)
    }

    /// Run one resolved submission on the compute stream (worker thread).
    /// Returns the GPU-measured duration.
    fn run(&self, job: &Job, events: (HipEvent, HipEvent)) -> Result<Option<f64>> {
        self.bind()?;
        let d = &self.rt;
        let (start, end) = events;
        // SAFETY: events and stream belong to this device.
        d.check(
            unsafe { (d.hip_event_record)(start, self.compute) },
            &self.label,
            "hipEventRecord(start)",
        )?;
        let r = self.launch_all(job, end);
        if r.is_err() {
            // Launches 0..k-1 of this job may still be running: never post
            // a Failed completion (after which the executor frees the
            // job's buffers) while any of its kernels is on the GPU.
            // SAFETY: stream owned by this device; result deliberately
            // ignored (the original error is what we report).
            unsafe {
                (d.hip_stream_synchronize)(self.compute);
            }
        }
        r?;
        let mut ms = 0f32;
        // SAFETY: both events recorded and complete.
        let rc = unsafe { (d.hip_event_elapsed_time)(&mut ms, start, end) };
        Ok((rc == HIP_SUCCESS).then_some(ms as f64 * 1e-3))
    }

    /// Enqueue every launch of `job`, record `end` and wait for it.
    fn launch_all(&self, job: &Job, end: HipEvent) -> Result<()> {
        let d = &self.rt;
        for l in &job.launches {
            let mut ptrs = l.ptrs;
            let mut params = l.params;
            let mut args: [*mut c_void; 4] = [
                (&mut ptrs[0] as *mut u64).cast(),
                (&mut ptrs[1] as *mut u64).cast(),
                (&mut ptrs[2] as *mut u64).cast(),
                (&mut params as *mut KernelParams).cast(),
            ];
            let c = l.cfg;
            // SAFETY: function from our module; `args` points at four live
            // values matching the kernel signature (3 pointers + CstParams).
            let rc = unsafe {
                (d.hip_module_launch_kernel)(
                    self.functions[l.kind.code() as usize],
                    c.grid[0],
                    c.grid[1],
                    c.grid[2],
                    c.block[0],
                    c.block[1],
                    c.block[2],
                    0,
                    self.compute,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            d.check(
                rc,
                &self.label,
                &format!("hipModuleLaunchKernel({})", l.kind.kernel_name()),
            )?;
        }
        // SAFETY: as above.
        unsafe {
            d.check(
                (d.hip_event_record)(end, self.compute),
                &self.label,
                "hipEventRecord(end)",
            )?;
            d.check(
                (d.hip_event_synchronize)(end),
                &self.label,
                "kernel execution",
            )?;
        }
        Ok(())
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        // Best effort teardown; errors are ignored (the device may be in a
        // sticky error state after a fault).
        if self.bind().is_err() {
            return;
        }
        // Bounded waits: a hung GPU must never block shutdown. If either
        // stream does not drain in time, every allocation, stream and the
        // module are leaked -- freeing memory a hung kernel or copy still
        // uses is undefined behaviour.
        let idle = |s: HipStream| s.is_null() || self.stream_idle_within(s, TEARDOWN_TIMEOUT);
        if !(idle(self.compute) && idle(self.copy)) {
            return;
        }
        let d = self.rt.clone();
        // SAFETY: every handle below was created by this Inner and is
        // released exactly once; the worker thread (the only other user)
        // has exited because it holds an Arc to this Inner; both streams
        // are idle.
        unsafe {
            let bufs = std::mem::take(&mut *self.buffers.lock().unwrap_or_else(|p| p.into_inner()));
            for b in bufs.values() {
                (d.hip_free)(b.ptr as *mut c_void);
            }
            let mut st =
                std::mem::take(&mut *self.copy_lock.lock().unwrap_or_else(|p| p.into_inner()));
            st.release(self);
            if !self.copy.is_null() {
                (d.hip_stream_destroy)(self.copy);
            }
            if !self.compute.is_null() {
                (d.hip_stream_destroy)(self.compute);
            }
            if !self.module.is_null() {
                (d.hip_module_unload)(self.module);
            }
        }
    }
}

struct ResolvedLaunch {
    kind: OpKind,
    cfg: LaunchConfig,
    ptrs: [u64; 3],
    params: KernelParams,
}

struct Job {
    ticket: Ticket,
    generation: Generation,
    launches: Vec<ResolvedLaunch>,
    submitted: Instant,
}

/// Worker thread: executes jobs in order and posts completions.
fn worker(inner: Arc<Inner>, rx: std::sync::mpsc::Receiver<Job>) {
    let d = inner.rt.clone();
    let mut events: (HipEvent, HipEvent) = (std::ptr::null_mut(), std::ptr::null_mut());
    let ev_ok = inner.bind().is_ok()
        // SAFETY: out-pointers; device current.
        && unsafe {
            (d.hip_event_create)(&mut events.0) == HIP_SUCCESS
                && (d.hip_event_create)(&mut events.1) == HIP_SUCCESS
        };
    while let Ok(job) = rx.recv() {
        let result = if ev_ok {
            inner.run(&job, events)
        } else {
            Err(Error::device(&inner.label, "hipEventCreate failed"))
        };
        let host_time = job.submitted.elapsed().as_secs_f64();
        let (status, device_time) = match result {
            Ok(t) => (CompletionStatus::Ok, t),
            Err(e) => (CompletionStatus::Failed(e), None),
        };
        inner.tickets.complete(Completion::new(
            job.ticket,
            job.generation,
            status,
            device_time,
            host_time,
        ));
    }
    if inner.bind().is_ok() {
        // SAFETY: events created above (null-checked).
        unsafe {
            for e in [events.0, events.1] {
                if !e.is_null() {
                    (d.hip_event_destroy)(e);
                }
            }
        }
    }
}

/// A HIP device exposed to the runtime.
pub struct HipDevice {
    info: DeviceInfo,
    inner: Arc<Inner>,
    tx: Mutex<Sender<Job>>,
}

impl HipDevice {
    pub(crate) fn start(info: DeviceInfo, inner: Inner) -> Result<HipDevice> {
        let inner = Arc::new(inner);
        let (tx, rx) = channel();
        let w = inner.clone();
        std::thread::Builder::new()
            .name(format!("cst-hip-{}", info.ordinal))
            .spawn(move || worker(w, rx))
            .map_err(|e| Error::Internal(format!("spawn HIP worker: {e}")))?;
        Ok(HipDevice {
            info,
            inner,
            tx: Mutex::new(tx),
        })
    }
}

impl Device for HipDevice {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn alloc(&self, bytes: u64) -> Result<BufferHandle> {
        let inner = &self.inner;
        inner.bind()?;
        let size = usize::try_from(bytes.max(4)).map_err(|_| Error::OutOfMemory {
            device: inner.label.clone(),
            requested: bytes,
        })?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: out-pointer; device current.
        let rc = unsafe { (inner.rt.hip_malloc)(&mut raw, size) };
        let ptr = raw as HipDevicePtr;
        if rc == HIP_ERROR_OUT_OF_MEMORY {
            return Err(Error::OutOfMemory {
                device: inner.label.clone(),
                requested: bytes,
            });
        }
        inner.rt.check(rc, &inner.label, "hipMalloc")?;
        let h = inner.next_buf.fetch_add(1, Ordering::Relaxed);
        let mut t = inner.buffers.lock().unwrap_or_else(|p| p.into_inner());
        t.insert(h, Buf { ptr, bytes });
        Ok(BufferHandle(h))
    }

    fn free(&self, buf: BufferHandle) -> Result<()> {
        let inner = &self.inner;
        let b = {
            let mut t = inner.buffers.lock().unwrap_or_else(|p| p.into_inner());
            t.remove(&buf.0).ok_or_else(|| {
                Error::InvalidArgument(format!("{}: free of unknown buffer {}", inner.label, buf.0))
            })?
        };
        inner.bind()?;
        // Under the copy lock: deferred if a timed-out copy may touch it.
        let mut st = inner.copy_lock.lock().unwrap_or_else(|p| p.into_inner());
        st.free_device(inner, b.ptr)
    }

    fn write(&self, buf: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        let inner = &self.inner;
        // Copy lock first, then resolve the pointer while holding it: a
        // concurrent `free` (which removes the handle, then takes the copy
        // lock) can then never free the range between lookup and copy.
        let mut st = inner.copy_lock.lock().unwrap_or_else(|p| p.into_inner());
        let dst = inner.buffer_range(buf, offset, data.len())?;
        if data.is_empty() {
            return Ok(());
        }
        inner.bind()?;
        st.write(inner, dst, data)
    }

    fn read(&self, buf: BufferHandle, offset: u64, out: &mut [u8]) -> Result<()> {
        let inner = &self.inner;
        // Copy lock first, then resolve the pointer while holding it: a
        // concurrent `free` (which removes the handle, then takes the copy
        // lock) can then never free the range between lookup and copy.
        let mut st = inner.copy_lock.lock().unwrap_or_else(|p| p.into_inner());
        let src = inner.buffer_range(buf, offset, out.len())?;
        if out.is_empty() {
            return Ok(());
        }
        inner.bind()?;
        st.read(inner, src, out)
    }

    fn submit(&self, work: Submission) -> Result<Ticket> {
        let inner = &self.inner;
        let mut launches = Vec::with_capacity(work.launches.len());
        for l in &work.launches {
            check_supported(&self.info, l)?;
            let ptrs = resolve_launch(l, &inner.label, |h| inner.lookup(h))?;
            launches.push(ResolvedLaunch {
                kind: l.kind(),
                cfg: launch_config(l.kind(), l.dims),
                ptrs,
                params: l.op.params(l.dims),
            });
        }
        let ticket = inner.tickets.issue();
        let job = Job {
            ticket,
            generation: work.generation,
            launches,
            submitted: Instant::now(),
        };
        let sent = self
            .tx
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .send(job)
            .is_ok();
        if !sent {
            inner.tickets.cancel(ticket);
            return Err(Error::device(&inner.label, "worker thread has exited"));
        }
        Ok(ticket)
    }

    fn wait(&self, ticket: Ticket, timeout: Duration) -> Result<Completion> {
        self.inner.tickets.wait(ticket, timeout, &self.inner.label)
    }

    fn synchronize(&self) -> Result<()> {
        self.inner
            .tickets
            .wait_idle(Duration::from_secs(120), &self.inner.label)
    }

    fn abandon(&self, ticket: Ticket) {
        self.inner.tickets.abandon(ticket);
    }
}
