//! Thread-local last-error message and the guard that turns `Result`s and
//! panics into `cst_status` codes.

use constellation_core::{Error, Result};
use std::cell::RefCell;
use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// `cst_status` (`int32_t`).
pub type CstStatus = i32;
pub const CST_OK: CstStatus = 0;
pub const CST_ERR_PANIC: CstStatus = 99;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

/// Store `msg` as this thread's last error (interior NULs become `?`).
pub fn set_last_error(msg: &str) {
    let c = CString::new(msg.replace('\0', "?")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = c);
}

/// Pointer to this thread's last error; valid until the next failure is
/// recorded on this thread.
pub fn last_error_ptr() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Current last error as an owned string (tests, diagnostics).
pub fn last_error() -> String {
    LAST_ERROR.with(|e| e.borrow().to_string_lossy().into_owned())
}

fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".into()
    }
}

/// Run `f`, mapping `Ok` to `CST_OK`, `Err(e)` to `e.code()` and a panic
/// to `CST_ERR_PANIC`, recording the message for `cst_last_error`.
pub fn guard(f: impl FnOnce() -> Result<()>) -> CstStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => CST_OK,
        Ok(Err(e)) => {
            set_last_error(&e.to_string());
            e.code()
        }
        Err(p) => {
            set_last_error(&format!("panic: {}", panic_message(p.as_ref())));
            CST_ERR_PANIC
        }
    }
}

/// Run an infallible-by-signature export (counts, destroy); a panic yields
/// `fallback` and is recorded as the last error.
pub fn guard_value<T>(fallback: T, f: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(p) => {
            set_last_error(&format!("panic: {}", panic_message(p.as_ref())));
            fallback
        }
    }
}

pub fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(msg.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_maps_errors_and_panics() {
        assert_eq!(guard(|| Ok(())), CST_OK);
        assert_eq!(guard(|| Err(invalid("bad thing"))), 4);
        assert!(last_error().contains("bad thing"));
        assert_eq!(guard(|| panic!("boom")), CST_ERR_PANIC);
        assert!(last_error().contains("boom"));
        assert_eq!(guard_value(7usize, || panic!("x")), 7);
    }
}
