//! Host-immediate `write`/`read` through a device-owned pinned staging
//! buffer (`hipHostMalloc`).
//!
//! The async copy never touches the caller's slice: data is memcpy'd into
//! the staging buffer before the H2D copy is enqueued, and out of it only
//! after the copy stream reports completion. If the copy stream times out
//! (or reports an error), the staging buffer may still be in use by the
//! runtime, so it is leaked (quarantined) rather than freed or reused; the
//! next copy allocates a fresh one. The caller's memory is therefore never
//! written or read behind Rust's back after `write`/`read` returns.

use crate::device::Inner;
use constellation_core::{Error, Result};
use std::ffi::c_void;

/// Staging buffer size; larger copies are chunked.
pub(crate) const STAGING_BYTES: usize = 8 << 20;

/// The device's pinned staging buffer (null until first use / after a
/// quarantine). Guarded by the copy lock, which also serializes copies.
pub(crate) struct Staging {
    pub(crate) ptr: *mut u8,
}

impl Default for Staging {
    fn default() -> Self {
        Staging {
            ptr: std::ptr::null_mut(),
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

impl Staging {
    fn ensure(&mut self, inner: &Inner) -> Result<*mut u8> {
        if self.ptr.is_null() {
            let mut p: *mut c_void = std::ptr::null_mut();
            // SAFETY: out-pointer; device is current (caller bound it).
            let rc = unsafe { (inner.rt.hip_host_malloc)(&mut p, STAGING_BYTES, 0) };
            if rc != crate::api::HIP_SUCCESS || p.is_null() {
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
    }

    /// Free the staging buffer (device teardown; no copy in flight).
    pub(crate) fn release(&mut self, inner: &Inner) {
        if !self.ptr.is_null() {
            // SAFETY: allocated by hipHostMalloc, no copy uses it.
            unsafe { (inner.rt.hip_host_free)(self.ptr.cast()) };
            self.ptr = std::ptr::null_mut();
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
                (inner.rt.hip_memcpy_htod_async)(
                    (dst + off as u64) as *mut c_void,
                    st.cast(),
                    n,
                    inner.copy,
                )
            };
            let r = inner
                .rt
                .check(rc, &inner.label, "hipMemcpyHtoDAsync")
                .and_then(|_| inner.finish_copy("hipMemcpyHtoDAsync"));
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
                (inner.rt.hip_memcpy_dtoh_async)(
                    st.cast(),
                    (src + off as u64) as *mut c_void,
                    n,
                    inner.copy,
                )
            };
            let r = inner
                .rt
                .check(rc, &inner.label, "hipMemcpyDtoHAsync")
                .and_then(|_| inner.finish_copy("hipMemcpyDtoHAsync"));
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
