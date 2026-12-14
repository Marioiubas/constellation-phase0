//! `LevelZeroDevice`: the `constellation_core::Device` implementation over
//! one Level Zero device. Buffers are USM shared allocations
//! (`zeMemAllocShared`), so `write`/`read` are host memcpys that never touch
//! the queue; launches go through a per-device queue thread
//! ([`crate::worker`]).

use crate::queue::{Job, Tracker};
use crate::worker;
use crate::ze::{self, Api, H};
use constellation_core::device::helpers;
use constellation_core::{
    BufferHandle, Completion, Device, DeviceInfo, Error, Result, Submission, Ticket, reference,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Native objects shared by the front-end and the queue thread.
pub struct ZeContext {
    pub api: Arc<Api>,
    pub context: H,
    pub device: H,
    pub queue: H,
    pub queue_ordinal: u32,
    pub name: String,
    /// handle -> (host/device pointer, size in bytes)
    pub buffers: Mutex<HashMap<u64, (usize, u64)>>,
    /// Set by the queue thread when the queue never went idle at teardown:
    /// Drop then leaks every object (destroying in-use objects is UB).
    pub hung: AtomicBool,
    /// Set by the queue thread when a fence wait failed with a list
    /// possibly still executing: `free` then leaks allocations.
    pub poisoned: AtomicBool,
    /// Allocations freed while poisoned/hung; released in Drop only once
    /// the queue is idle.
    pub graveyard: Mutex<Vec<usize>>,
}

pub fn ze_err(name: &str, what: &str, r: ze::ZeResult) -> Error {
    if ze::is_oom(r) {
        return Error::OutOfMemory {
            device: name.to_string(),
            requested: 0,
        };
    }
    Error::device(name, format!("{what}: {}", ze::result_name(r)))
}

impl ZeContext {
    pub fn new(
        api: Arc<Api>,
        driver: H,
        device: H,
        queue_ordinal: u32,
        name: String,
    ) -> Result<ZeContext> {
        // SAFETY: descriptors are valid repr(C) structs; handles came from
        // this driver; objects are destroyed on error and in Drop.
        unsafe {
            let cdesc = ze::ContextDesc {
                stype: ze::STYPE_CONTEXT_DESC,
                p_next: std::ptr::null(),
                flags: 0,
            };
            let mut context = H::NULL;
            let r = (api.zeContextCreate)(driver, &cdesc, &mut context);
            if r != ze::ZE_RESULT_SUCCESS {
                return Err(ze_err(&name, "zeContextCreate", r));
            }
            let qdesc = ze::CommandQueueDesc {
                stype: ze::STYPE_COMMAND_QUEUE_DESC,
                p_next: std::ptr::null(),
                ordinal: queue_ordinal,
                index: 0,
                flags: 0,
                mode: ze::ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
                priority: 0,
            };
            let mut queue = H::NULL;
            let r = (api.zeCommandQueueCreate)(context, device, &qdesc, &mut queue);
            if r != ze::ZE_RESULT_SUCCESS {
                (api.zeContextDestroy)(context);
                return Err(ze_err(&name, "zeCommandQueueCreate", r));
            }
            Ok(ZeContext {
                api,
                context,
                device,
                queue,
                queue_ordinal,
                name,
                buffers: Mutex::new(HashMap::new()),
                hung: AtomicBool::new(false),
                poisoned: AtomicBool::new(false),
                graveyard: Mutex::new(Vec::new()),
            })
        }
    }
}

impl Drop for ZeContext {
    fn drop(&mut self) {
        // SAFETY: the queue thread (the only other owner) has exited. If
        // the queue may still be executing (hung, or a failed sync after a
        // poisoned wait), everything is leaked: freeing or destroying
        // objects a list still uses is undefined behaviour.
        if *self.hung.get_mut() {
            return;
        }
        unsafe {
            let idle = (self.api.zeCommandQueueSynchronize)(self.queue, 5_000_000_000)
                == ze::ZE_RESULT_SUCCESS;
            if !idle {
                return;
            }
            let bufs = std::mem::take(self.buffers.get_mut().unwrap_or_else(|p| p.into_inner()));
            for (ptr, _) in bufs.values() {
                (self.api.zeMemFree)(self.context, *ptr as *mut _);
            }
            let dead = std::mem::take(self.graveyard.get_mut().unwrap_or_else(|p| p.into_inner()));
            for ptr in dead {
                (self.api.zeMemFree)(self.context, ptr as *mut _);
            }
            (self.api.zeCommandQueueDestroy)(self.queue);
            (self.api.zeContextDestroy)(self.context);
        }
    }
}

pub struct LevelZeroDevice {
    info: DeviceInfo,
    ctx: Arc<ZeContext>,
    tracker: Arc<Tracker>,
    tx: Mutex<Option<Sender<Job>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    shutdown: Arc<AtomicBool>,
    next_buffer: AtomicU64,
}

impl LevelZeroDevice {
    pub fn new(info: DeviceInfo, ctx: ZeContext) -> Result<LevelZeroDevice> {
        let ctx = Arc::new(ctx);
        let tracker = Arc::new(Tracker::default());
        let shutdown = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        let handle = {
            let (ctx, tracker, shutdown) = (ctx.clone(), tracker.clone(), shutdown.clone());
            std::thread::Builder::new()
                .name(format!("cst-l0-{}", info.ordinal))
                .spawn(move || worker::run(ctx, rx, tracker, shutdown))
                .map_err(|e| Error::Internal(format!("spawn level-zero queue thread: {e}")))?
        };
        Ok(LevelZeroDevice {
            info,
            ctx,
            tracker,
            tx: Mutex::new(Some(tx)),
            worker: Mutex::new(Some(handle)),
            shutdown,
            next_buffer: AtomicU64::new(1),
        })
    }

    fn with_buf<R>(&self, buf: BufferHandle, f: impl FnOnce(usize, u64) -> Result<R>) -> Result<R> {
        let bufs = self.ctx.buffers.lock().unwrap_or_else(|p| p.into_inner());
        let &(ptr, size) = bufs.get(&buf.0).ok_or_else(|| {
            Error::InvalidArgument(format!("{}: unknown buffer {}", self.info.name, buf.0))
        })?;
        f(ptr, size)
    }
}

fn check_range(name: &str, offset: u64, len: usize, size: u64) -> Result<()> {
    match offset.checked_add(len as u64) {
        Some(e) if e <= size => Ok(()),
        _ => Err(Error::InvalidArgument(format!(
            "{name}: range {offset}+{len} outside buffer of {size} bytes"
        ))),
    }
}

/// Check a launch's arity and buffer sizes against the reference length
/// rules so a kernel can never index out of bounds.
pub fn check_launch(
    launch: &constellation_core::Launch,
    size_of: impl Fn(u64) -> Option<u64>,
) -> Result<()> {
    let kind = launch.kind();
    if launch.inputs.len() != kind.arity() {
        return Err(Error::InvalidArgument(format!(
            "level-zero: {} takes {} inputs, got {}",
            kind.name(),
            kind.arity(),
            launch.inputs.len()
        )));
    }
    // Zero dims are rejected (as CUDA/HIP/D3D12 do): the kernels have no
    // row guard, so e.g. softmax_rows with m == 0 would still run one
    // work-group and write past a minimum-size output buffer.
    let d = launch.dims;
    let zero = match kind {
        constellation_core::OpKind::Matmul => d.m == 0 || d.n == 0 || d.k == 0,
        constellation_core::OpKind::SoftmaxRows => d.m == 0 || d.n == 0,
        _ => d.n == 0,
    };
    if zero {
        return Err(Error::InvalidArgument(format!(
            "level-zero: {} with a zero dimension {:?}",
            kind.name(),
            d
        )));
    }
    // Checked sizes; the OpenCL SPIR-V kernels index with u32.
    let (ins, out) = reference::launch_bytes_u32(&launch.op, launch.dims).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "level-zero: {} at {:?} exceeds the 32-bit index range of the kernels",
            kind.name(),
            launch.dims
        ))
    })?;
    for (h, need) in launch.inputs.iter().zip(ins).chain([(&launch.output, out)]) {
        let have = size_of(h.0)
            .ok_or_else(|| Error::InvalidArgument(format!("level-zero: unknown buffer {}", h.0)))?;
        if have < need {
            return Err(Error::InvalidArgument(format!(
                "level-zero: {} needs {need} bytes in buffer {}, it has {have}",
                kind.name(),
                h.0
            )));
        }
    }
    Ok(())
}

impl Device for LevelZeroDevice {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn alloc(&self, bytes: u64) -> Result<BufferHandle> {
        if bytes > self.info.caps.max_buffer_bytes {
            return Err(Error::OutOfMemory {
                device: self.info.name.clone(),
                requested: bytes,
            });
        }
        let size = bytes.max(16).next_multiple_of(16);
        let ddesc = ze::DeviceMemAllocDesc {
            stype: ze::STYPE_DEVICE_MEM_ALLOC_DESC,
            p_next: std::ptr::null(),
            flags: 0,
            ordinal: 0,
        };
        let hdesc = ze::HostMemAllocDesc {
            stype: ze::STYPE_HOST_MEM_ALLOC_DESC,
            p_next: std::ptr::null(),
            flags: 0,
        };
        let mut ptr = std::ptr::null_mut();
        // SAFETY: valid context/device and descriptors.
        let r = unsafe {
            (self.ctx.api.zeMemAllocShared)(
                self.ctx.context,
                &ddesc,
                &hdesc,
                size as usize,
                64,
                self.ctx.device,
                &mut ptr,
            )
        };
        if r != ze::ZE_RESULT_SUCCESS || ptr.is_null() {
            return Err(match ze_err(&self.info.name, "zeMemAllocShared", r) {
                Error::OutOfMemory { device, .. } => Error::OutOfMemory {
                    device,
                    requested: bytes,
                },
                e => e,
            });
        }
        let h = self.next_buffer.fetch_add(1, Ordering::Relaxed);
        self.ctx
            .buffers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(h, (ptr as usize, size));
        Ok(BufferHandle(h))
    }

    fn free(&self, buf: BufferHandle) -> Result<()> {
        let (ptr, _) = self
            .ctx
            .buffers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&buf.0)
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "{}: free of unknown buffer {}",
                    self.info.name, buf.0
                ))
            })?;
        if self.ctx.poisoned.load(Ordering::Acquire) || self.ctx.hung.load(Ordering::Acquire) {
            // A list may still be executing: leak (graveyard) instead of
            // zeMemFree on memory the device may still access.
            self.ctx
                .graveyard
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(ptr);
            return Ok(());
        }
        // SAFETY: allocated by zeMemAllocShared in this context; the executor
        // never frees a buffer an in-flight submission uses.
        let r = unsafe { (self.ctx.api.zeMemFree)(self.ctx.context, ptr as *mut _) };
        if r != ze::ZE_RESULT_SUCCESS {
            return Err(ze_err(&self.info.name, "zeMemFree", r));
        }
        Ok(())
    }

    fn write(&self, buf: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        self.with_buf(buf, |ptr, size| {
            check_range(&self.info.name, offset, data.len(), size)?;
            // SAFETY: range checked; shared USM is host-accessible and no
            // submission uses `buf` concurrently (Device contract).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    (ptr as *mut u8).add(offset as usize),
                    data.len(),
                );
            }
            Ok(())
        })
    }

    fn read(&self, buf: BufferHandle, offset: u64, out: &mut [u8]) -> Result<()> {
        self.with_buf(buf, |ptr, size| {
            check_range(&self.info.name, offset, out.len(), size)?;
            // SAFETY: range checked; all writers completed (fence observed).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (ptr as *const u8).add(offset as usize),
                    out.as_mut_ptr(),
                    out.len(),
                );
            }
            Ok(())
        })
    }

    fn submit(&self, work: Submission) -> Result<Ticket> {
        {
            let bufs = self.ctx.buffers.lock().unwrap_or_else(|p| p.into_inner());
            for l in &work.launches {
                helpers::check_supported(&self.info, l)?;
                check_launch(l, |h| bufs.get(&h).map(|b| b.1))?;
            }
        }
        let tx = self.tx.lock().unwrap_or_else(|p| p.into_inner());
        let tx = tx
            .as_ref()
            .ok_or_else(|| Error::device(&self.info.name, "device is shutting down"))?;
        let ticket = self.tracker.issue();
        let job = Job {
            ticket,
            work,
            submitted_at: Instant::now(),
        };
        if tx.send(job).is_err() {
            self.tracker.cancel(ticket);
            return Err(Error::device(&self.info.name, "queue thread has exited"));
        }
        Ok(Ticket(ticket))
    }

    fn wait(&self, ticket: Ticket, timeout: Duration) -> Result<Completion> {
        self.tracker.wait(&self.info.name, ticket.0, timeout)
    }

    fn synchronize(&self) -> Result<()> {
        self.tracker
            .drain(&self.info.name, Duration::from_secs(120))
    }
}

impl Drop for LevelZeroDevice {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        self.tx.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(h) = self.worker.lock().unwrap_or_else(|p| p.into_inner()).take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use constellation_core::{Dims, Launch, Op};

    #[test]
    fn ranges_and_launch_checks() {
        assert!(check_range("d", 0, 16, 16).is_ok());
        assert!(check_range("d", 1, 16, 16).is_err());
        let l = Launch {
            op: Op::Add,
            dims: Dims { m: 1, n: 10, k: 1 },
            inputs: vec![BufferHandle(1), BufferHandle(2)],
            output: BufferHandle(3),
        };
        assert!(check_launch(&l, |_| Some(40)).is_ok());
        assert!(check_launch(&l, |h| Some(if h == 3 { 39 } else { 40 })).is_err());
        let bad = Launch {
            inputs: vec![BufferHandle(1)],
            ..l
        };
        assert!(check_launch(&bad, |_| Some(40)).is_err());
        let huge = Launch {
            op: Op::SoftmaxRows,
            dims: Dims {
                m: 1 << 31,
                n: 1 << 31,
                k: 1,
            },
            inputs: vec![BufferHandle(1)],
            output: BufferHandle(3),
        };
        assert!(check_launch(&huge, |_| Some(40)).is_err());
        // m == 0 needs 0 bytes, so a minimum 16-byte buffer would pass the
        // size check; the zero-dim check must reject it.
        let empty_rows = Launch {
            op: Op::SoftmaxRows,
            dims: Dims { m: 0, n: 64, k: 1 },
            inputs: vec![BufferHandle(1)],
            output: BufferHandle(3),
        };
        assert!(check_launch(&empty_rows, |_| Some(16)).is_err());
        let empty_mm = Launch {
            op: Op::Matmul,
            dims: Dims { m: 4, n: 4, k: 0 },
            inputs: vec![BufferHandle(1), BufferHandle(2)],
            output: BufferHandle(3),
        };
        assert!(check_launch(&empty_mm, |_| Some(1 << 20)).is_err());
    }
}
