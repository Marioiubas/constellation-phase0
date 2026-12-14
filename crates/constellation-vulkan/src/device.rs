//! `VulkanDevice`: the `constellation_core::Device` implementation.

use crate::dispatch;
use crate::resources::Context;
use crate::worker::{self, Job, Tracker};
use ash::vk;
use constellation_core::device::helpers;
use constellation_core::{
    BufferHandle, Completion, Device, DeviceInfo, Error, Result, Submission, Ticket,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub struct VulkanDevice {
    info: DeviceInfo,
    ctx: Arc<Context>,
    tracker: Arc<Tracker>,
    tx: Mutex<Option<Sender<Job>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    shutdown: Arc<AtomicBool>,
    next_buffer: AtomicU64,
}

impl VulkanDevice {
    pub fn new(info: DeviceInfo, ctx: Context) -> Result<VulkanDevice> {
        let ctx = Arc::new(ctx);
        let tracker = Arc::new(Tracker::default());
        let shutdown = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        let handle = {
            let (ctx, tracker, shutdown) = (ctx.clone(), tracker.clone(), shutdown.clone());
            std::thread::Builder::new()
                .name(format!("cst-vulkan-{}", info.ordinal))
                .spawn(move || worker::run(ctx, rx, tracker, shutdown))
                .map_err(|e| Error::Internal(format!("spawn vulkan queue thread: {e}")))?
        };
        Ok(VulkanDevice {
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
        let b = bufs.get(&buf.0).ok_or_else(|| {
            Error::InvalidArgument(format!("{}: unknown buffer {}", self.info.name, buf.0))
        })?;
        f(b.ptr, b.size)
    }
}

fn check_range(name: &str, offset: u64, len: usize, size: u64) -> Result<()> {
    let end = offset.checked_add(len as u64);
    match end {
        Some(e) if e <= size => Ok(()),
        _ => Err(Error::InvalidArgument(format!(
            "{name}: range {offset}+{len} outside buffer of {size} bytes"
        ))),
    }
}

impl Device for VulkanDevice {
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
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let buf = self.ctx.create_buffer(bytes, usage)?;
        let h = self.next_buffer.fetch_add(1, Ordering::Relaxed);
        self.ctx
            .buffers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(h, buf);
        Ok(BufferHandle(h))
    }

    fn free(&self, buf: BufferHandle) -> Result<()> {
        let b = self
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
            // A submission may still be on the GPU: leak the allocation
            // (graveyard) rather than free memory the device may access.
            self.ctx
                .graveyard
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(b);
            return Ok(());
        }
        self.ctx.destroy_buffer(&b);
        Ok(())
    }

    fn write(&self, buf: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        self.with_buf(buf, |ptr, size| {
            check_range(&self.info.name, offset, data.len(), size)?;
            // SAFETY: range checked against the mapped allocation; the
            // executor guarantees no in-flight access (Device contract) and
            // the memory is HOST_COHERENT, so the next vkQueueSubmit sees it.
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
            // SAFETY: range checked; every writer has completed (fence +
            // shader-write -> host-read barrier) per the Device contract.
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
        let max_range = u64::from(self.ctx.limits.max_storage_buffer_range);
        {
            let bufs = self.ctx.buffers.lock().unwrap_or_else(|p| p.into_inner());
            for l in &work.launches {
                helpers::check_supported(&self.info, l)?;
                dispatch::check_launch(l, |h| bufs.get(&h).map(|b| b.size), max_range)?;
                dispatch::group_counts(
                    &l.op,
                    l.dims,
                    self.ctx.limits.max_compute_work_group_count,
                )?;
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

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        // Close the channel so the worker drains and exits; it then drops
        // its Arc<Context>, and ours (dropped after this) destroys the
        // VkDevice, then the instance Arc.
        self.shutdown.store(true, Ordering::Release);
        self.tx.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(h) = self.worker.lock().unwrap_or_else(|p| p.into_inner()).take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::check_range;

    #[test]
    fn ranges() {
        assert!(check_range("d", 0, 16, 16).is_ok());
        assert!(check_range("d", 8, 16, 16).is_err());
        assert!(check_range("d", u64::MAX, 1, 16).is_err());
    }
}
