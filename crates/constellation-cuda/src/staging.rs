//! Host-immediate `write`/`read` through a device-owned pinned staging
//! buffer (`cuMemHostAlloc`).
//!
//! The async copy never touches the caller's slice: data is memcpy'd into
//! the staging buffer before the H2D copy is enqueued, and out of it only
//! after the copy stream reports completion. If the copy stream times out
//! (or reports an error), the staging buffer may still be in use by the
//! runtime, so it is leaked (quarantined) rather than freed or reused; the
//! next copy allocates a fresh one. The caller's memory is therefore never
//! written or read behind Rust's back after `write`/`read` returns -- even
//! when the caller's slice is itself page-locked by another library (e.g.
//! a pinned torch tensor), which would otherwise make the DMA truly
//! asynchronous and let it outlive a timed-out call.
//!
//! Implemented, not hardware-validated (no NVIDIA GPU on the build host).

use crate::api::{CUDA_ERROR_NOT_READY, CUDA_SUCCESS};
use crate::device::Inner;
use constellation_core::{Error, Result};
use std::ffi::c_void;
use std::time::{Duration, Instant};

/// Deadline for host-immediate copies (`read`/`write`).
const COPY_TIMEOUT: Duration = Duration::from_secs(30);

/// Staging buffer size; larger copies are chunked.
pub(crate) const STAGING_BYTES: usize = 8 << 20;

/// Bound on each stream wait during device teardown.
pub(crate) const TEARDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// The device's pinned staging buffer (null until first use / after a
/// quarantine). Guarded by the copy lock, which also serializes copies.
///
/// A timed-out copy also keeps its DEVICE range as a pending operand of
/// the copy stream, so while `copy_hung` is set no device allocation is
/// passed to `cuMemFree`: frees are parked in `limbo` until the copy
/// stream reports idle (checked on every later free and at teardown;
/// leaked if it never does). Mirrors the D3D12 copy graveyard.
pub(crate) struct Staging {
    pub(crate) ptr: *mut u8,
    copy_hung: bool,
    limbo: Vec<u64>,
}

impl Default for Staging {
    fn default() -> Self {
        Staging {
            ptr: std::ptr::null_mut(),
            copy_hung: false,
            limbo: Vec::new(),
        }
    }
}

/// Split `len` bytes into `(offset, size)` chunks of at most `chunk`.
pub(crate) fn chunks(len: usize, chunk: usize) -> impl Iterator<Item = (usize, usize)> {
    let chunk = chunk.max(1);
    (0..len.div_ceil(chunk)).map(move |i| {
        let off = i * chunk;
        (off, chunk.min(len - off))
    })
}

impl Inner {
    /// Poll `stream` until it is idle or `timeout` passes. `false` on
    /// timeout or on a stream error (the stream may still own work).
    pub(crate) fn stream_idle_within(
        &self,
        stream: crate::api::CuStream,
        timeout: Duration,
    ) -> bool {
        let start = Instant::now();
        loop {
            // SAFETY: stream created by this device.
            match unsafe { (self.driver.cu_stream_query)(stream) } {
                CUDA_SUCCESS => return true,
                CUDA_ERROR_NOT_READY if start.elapsed() < timeout => {
                    std::thread::sleep(Duration::from_micros(200));
                }
                _ => return false,
            }
        }
    }

    /// Wait for the copy stream with a deadline.
    pub(crate) fn finish_copy(&self, what: &str) -> Result<()> {
        let start = Instant::now();
        let mut spin = 0u32;
        loop {
            // SAFETY: stream created in `create`.
            let rc = unsafe { (self.driver.cu_stream_query)(self.copy) };
            match rc {
                CUDA_SUCCESS => return Ok(()),
                CUDA_ERROR_NOT_READY => {}
                _ => return self.driver.check(rc, &self.label, what),
            }
            if start.elapsed() > COPY_TIMEOUT {
                return Err(Error::Timeout {
                    device: self.label.clone(),
                    after: COPY_TIMEOUT,
                });
            }
            spin += 1;
            if spin < 64 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_micros(50));
            }
        }
    }
}

impl Staging {
    fn ensure(&mut self, inner: &Inner) -> Result<*mut u8> {
        if self.ptr.is_null() {
            let mut p: *mut c_void = std::ptr::null_mut();
            // SAFETY: out-pointer; device is current (caller bound it).
            let rc = unsafe { (inner.driver.cu_mem_host_alloc)(&mut p, STAGING_BYTES, 0) };
            if rc != CUDA_SUCCESS || p.is_null() {
                return Err(Error::OutOfMemory {
                    device: format!("{} (pinned staging)", inner.label),
                    requested: STAGING_BYTES as u64,
                });
            }
            self.ptr = p.cast();
        }
        Ok(self.ptr)
    }

    /// Give up on the staging buffer after a failed/timed-out copy: the
    /// runtime may still use it, so it is never freed.
    fn quarantine(&mut self) {
        self.ptr = std::ptr::null_mut();
        self.copy_hung = true;
    }

    /// Free device allocation `ptr` (already removed from the buffer
    /// table), unless a timed-out copy may still touch device memory: then
    /// it is parked until the copy stream is idle. Never blocks.
    pub(crate) fn free_device(&mut self, inner: &Inner, ptr: u64) -> Result<()> {
        if self.copy_hung {
            if !inner.stream_idle_within(inner.copy, Duration::ZERO) {
                self.limbo.push(ptr);
                return Ok(());
            }
            self.copy_hung = false;
            for p in std::mem::take(&mut self.limbo) {
                // SAFETY: allocated by cuMemAlloc; the copy stream is idle.
                unsafe { (inner.driver.cu_mem_free)(p) };
            }
        }
        // SAFETY: allocated by cuMemAlloc and removed from the table; no
        // pending copy references it.
        let rc = unsafe { (inner.driver.cu_mem_free)(ptr) };
        inner.driver.check(rc, &inner.label, "cuMemFree")
    }

    /// Free the staging buffer and parked device allocations (device
    /// teardown; the caller verified both streams are idle).
    pub(crate) fn release(&mut self, inner: &Inner) {
        if !self.ptr.is_null() {
            // SAFETY: allocated by cuMemHostAlloc, no copy uses it.
            unsafe { (inner.driver.cu_mem_free_host)(self.ptr.cast()) };
            self.ptr = std::ptr::null_mut();
        }
        for p in std::mem::take(&mut self.limbo) {
            // SAFETY: allocated by cuMemAlloc; streams idle.
            unsafe { (inner.driver.cu_mem_free)(p) };
        }
    }

    pub(crate) fn write(&mut self, inner: &Inner, dst: u64, data: &[u8]) -> Result<()> {
        for (off, n) in chunks(data.len(), STAGING_BYTES) {
            let st = self.ensure(inner)?;
            // SAFETY: `st` holds STAGING_BYTES >= n bytes; no copy in flight
            // uses it (the previous one finished, or it was quarantined).
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().add(off), st, n) };
            // SAFETY: destination range checked by the caller.
            let rc = unsafe {
                (inner.driver.cu_memcpy_htod_async)(dst + off as u64, st.cast(), n, inner.copy)
            };
            let r = inner
                .driver
                .check(rc, &inner.label, "cuMemcpyHtoDAsync")
                .and_then(|_| inner.finish_copy("cuMemcpyHtoDAsync"));
            if let Err(e) = r {
                self.quarantine();
                return Err(e);
            }
        }
        Ok(())
    }

    pub(crate) fn read(&mut self, inner: &Inner, src: u64, out: &mut [u8]) -> Result<()> {
        for (off, n) in chunks(out.len(), STAGING_BYTES) {
            let st = self.ensure(inner)?;
            // SAFETY: source range checked by the caller; `st` holds n bytes.
            let rc = unsafe {
                (inner.driver.cu_memcpy_dtoh_async)(st.cast(), src + off as u64, n, inner.copy)
            };
            let r = inner
                .driver
                .check(rc, &inner.label, "cuMemcpyDtoHAsync")
                .and_then(|_| inner.finish_copy("cuMemcpyDtoHAsync"));
            if let Err(e) = r {
                self.quarantine();
                return Err(e);
            }
            // SAFETY: the copy completed; `st` holds n valid bytes.
            unsafe { std::ptr::copy_nonoverlapping(st, out.as_mut_ptr().add(off), n) };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::chunks;

    #[test]
    fn chunking_covers_every_byte_once() {
        assert_eq!(chunks(0, 4).count(), 0);
        assert_eq!(chunks(4, 4).collect::<Vec<_>>(), vec![(0, 4)]);
        assert_eq!(
            chunks(9, 4).collect::<Vec<_>>(),
            vec![(0, 4), (4, 4), (8, 1)]
        );
    }
}
