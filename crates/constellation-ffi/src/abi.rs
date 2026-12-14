//! `#[repr(C)]` mirrors of the structs in `include/constellation.h`, plus
//! helpers for the frozen `struct_size` rule and C string handling.
//!
//! Every struct here is the v1 layout. The library rejects a caller
//! `struct_size` smaller than `size_of::<T>()` (the v1 size); a larger one
//! (a newer header) is accepted and only the v1 prefix is touched.

use crate::status::invalid;
use constellation_core::Result;
use std::ffi::{CStr, c_char};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CstDeviceInfo {
    pub struct_size: u32,
    pub id: u32,
    pub backend: u32,
    pub kind: u32,
    pub supported_ops: u32,
    pub memory_bytes: u64,
    pub unified_memory: u32,
    pub ordinal: u32,
    pub quarantined: u32,
    pub name: [c_char; 128],
    pub physical_id: [c_char; 64],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CstBackendStatus {
    pub struct_size: u32,
    pub backend: u32,
    pub available: u32,
    pub devices: u32,
    pub detail: [c_char; 256],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CstTensorData {
    pub tensor: u32,
    pub data: *mut f32,
    pub len: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CstRunOptions {
    pub struct_size: u32,
    pub mode: u32,
    pub device: u32,
    pub timeout_ms: u32,
    pub devices: *const u32,
    pub n_devices: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CstRunReport {
    pub struct_size: u32,
    pub wall_time_s: f64,
    pub predicted_makespan_s: f64,
    pub devices_used: u32,
    pub cross_device_transfers: u32,
    pub admitted: u32,
    pub faults: u32,
    pub stale_rejected: u32,
    pub peak_bytes: u64,
    pub naive_bytes: u64,
    pub replans: u32,
    pub abandoned: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CstContextOptions {
    pub struct_size: u32,
    pub virtual_cpus: *const c_char,
    pub timeout_ms: u32,
    pub inject_fault: *const c_char,
    pub only_backends: *const c_char,
}

pub const CST_SCHEDULE_AUTO: u32 = 0;
pub const CST_SCHEDULE_SINGLE_DEVICE: u32 = 1;
pub const CST_SCHEDULE_FORCE_HETEROGENEOUS: u32 = 2;

/// Read a caller struct that starts with `uint32_t struct_size`.
///
/// # Safety
/// `p` must be NULL or point to at least `struct_size` readable bytes.
pub unsafe fn read_versioned<T: Copy>(p: *const T, what: &str) -> Result<Option<T>> {
    if p.is_null() {
        return Ok(None);
    }
    // SAFETY: every versioned struct begins with a u32 struct_size.
    let size = unsafe { *(p as *const u32) } as usize;
    if size < std::mem::size_of::<T>() {
        return Err(invalid(format!(
            "{what}.struct_size = {size} < v1 size {} (use CST_INIT)",
            std::mem::size_of::<T>()
        )));
    }
    // SAFETY: caller guarantees >= size_of::<T>() readable bytes.
    Ok(Some(unsafe { std::ptr::read_unaligned(p) }))
}

/// Check the caller-set `struct_size` of an output struct.
///
/// # Safety
/// `p` must be non-NULL and point to a writable struct starting with a u32.
pub unsafe fn check_out_size<T>(p: *mut T, what: &str) -> Result<u32> {
    if p.is_null() {
        return Err(invalid(format!("{what} is NULL")));
    }
    // SAFETY: as above.
    let size = unsafe { *(p as *const u32) };
    if (size as usize) < std::mem::size_of::<T>() {
        return Err(invalid(format!(
            "{what}.struct_size = {size} < v1 size {} (use CST_INIT)",
            std::mem::size_of::<T>()
        )));
    }
    Ok(size)
}

/// Copy `s` into a fixed C char array, truncating on a UTF-8 boundary and
/// always NUL-terminating.
pub fn copy_str<const N: usize>(dst: &mut [c_char; N], s: &str) {
    let mut end = s.len().min(N.saturating_sub(1));
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    for (d, b) in dst.iter_mut().zip(s.as_bytes()[..end].iter()) {
        *d = *b as c_char;
    }
    for d in dst.iter_mut().skip(end) {
        *d = 0;
    }
}

/// Optional C string argument (`NULL` = `None`); must be valid UTF-8.
///
/// # Safety
/// `p` must be NULL or a valid NUL-terminated string.
pub unsafe fn opt_str<'a>(p: *const c_char, what: &str) -> Result<Option<&'a str>> {
    if p.is_null() {
        return Ok(None);
    }
    // SAFETY: caller contract.
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map(Some)
        .map_err(|_| invalid(format!("{what} is not valid UTF-8")))
}

/// Optional `(ptr, len)` array argument; `len == 0` yields an empty slice
/// even for NULL.
///
/// # Safety
/// `p` must be valid for `len` reads when `len > 0`.
pub unsafe fn slice<'a, T>(p: *const T, len: usize, what: &str) -> Result<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    if p.is_null() {
        return Err(invalid(format!("{what} is NULL but its length is {len}")));
    }
    // SAFETY: caller contract.
    Ok(unsafe { std::slice::from_raw_parts(p, len) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    /// LP64 sizes; the C examples `_Static_assert` the same numbers.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn v1_sizes_match_header_layout() {
        assert_eq!(size_of::<CstDeviceInfo>(), 240);
        assert_eq!(size_of::<CstBackendStatus>(), 272);
        assert_eq!(size_of::<CstTensorData>(), 24);
        assert_eq!(size_of::<CstRunOptions>(), 32);
        assert_eq!(size_of::<CstRunReport>(), 72);
        assert_eq!(size_of::<CstContextOptions>(), 40);
    }

    #[test]
    fn copy_str_truncates_and_terminates() {
        let mut a = [1 as c_char; 4];
        copy_str(&mut a, "abcdef");
        assert_eq!(a, [b'a' as c_char, b'b' as c_char, b'c' as c_char, 0]);
        copy_str(&mut a, "x");
        assert_eq!(a, [b'x' as c_char, 0, 0, 0]);
        let mut b = [1 as c_char; 3];
        copy_str(&mut b, "\u{e9}\u{e9}"); // 2-byte chars: only one fits
        assert_eq!(b[2], 0);
        assert_eq!(b[0] as u8, 0xc3);
    }
}
