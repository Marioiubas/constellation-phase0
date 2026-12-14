//! Host CPU identification (model name, vendor, physical memory). Every
//! query is best effort: unknown values fall back to generic strings / 0
//! and never fail the probe.

/// Number of hardware threads available to this process (>= 1).
pub fn available_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// CPU model string, e.g. "Apple M4".
pub fn cpu_name() -> String {
    platform_cpu_name()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("Host CPU ({})", std::env::consts::ARCH))
}

/// Vendor guessed from the model string.
pub fn vendor_of(name: &str) -> &'static str {
    let l = name.to_ascii_lowercase();
    if l.contains("apple") {
        "Apple"
    } else if l.contains("intel") {
        "Intel"
    } else if l.contains("amd") || l.contains("ryzen") || l.contains("epyc") {
        "AMD"
    } else if l.contains("arm") || l.contains("neoverse") || l.contains("cortex") {
        "ARM"
    } else {
        "unknown"
    }
}

/// Physical memory in bytes, 0 when unknown.
pub fn memory_bytes() -> u64 {
    platform_memory_bytes().unwrap_or(0)
}

#[cfg(target_os = "macos")]
fn sysctl_bytes(name: &str) -> Option<Vec<u8>> {
    use std::ffi::CString;
    let cname = CString::new(name).ok()?;
    let mut len: libc::size_t = 0;
    // SAFETY: valid NUL-terminated name; a null buffer queries the size.
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            std::ptr::null_mut(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len];
    // SAFETY: `buf` has `len` writable bytes, as the kernel just reported.
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    buf.truncate(len);
    Some(buf)
}

#[cfg(target_os = "macos")]
fn platform_cpu_name() -> Option<String> {
    let b = sysctl_bytes("machdep.cpu.brand_string")?;
    let s = b.split(|&c| c == 0).next()?;
    String::from_utf8(s.to_vec()).ok()
}

#[cfg(target_os = "macos")]
fn platform_memory_bytes() -> Option<u64> {
    let b = sysctl_bytes("hw.memsize")?;
    let arr: [u8; 8] = b.get(..8)?.try_into().ok()?;
    Some(u64::from_ne_bytes(arr))
}

#[cfg(target_os = "linux")]
fn platform_cpu_name() -> Option<String> {
    let s = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    s.lines()
        .find(|l| l.starts_with("model name") || l.starts_with("Model"))
        .and_then(|l| l.split_once(':'))
        .map(|(_, v)| v.to_string())
}

#[cfg(target_os = "linux")]
fn platform_memory_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = s.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn platform_cpu_name() -> Option<String> {
    std::env::var("PROCESSOR_IDENTIFIER").ok()
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn platform_memory_bytes() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_queries_do_not_fail() {
        assert!(available_threads() >= 1);
        assert!(!cpu_name().is_empty());
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        assert!(memory_bytes() > 0);
    }

    #[test]
    fn vendor_guess() {
        assert_eq!(vendor_of("Apple M4"), "Apple");
        assert_eq!(vendor_of("Intel(R) Core(TM) i9"), "Intel");
        assert_eq!(vendor_of("AMD Ryzen 9 7950X"), "AMD");
        assert_eq!(vendor_of("mystery"), "unknown");
    }
}
