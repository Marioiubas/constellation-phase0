//! X4, the driver arms: host<->device copies called straight on the CUDA
//! driver, from pinned (`cuMemHostAlloc`) and from pageable host memory, both
//! directions. The runtime's own path (pageable -> 8 MiB pinned staging ->
//! device) is measured by `transfer_probe` in `constellation-cli`.
//!
//! A measurement tool: it shares only the driver bindings with the backend
//! and changes nothing in it. No NVRTC and no kernels are needed.
//!
//! One sample is the copy call plus `cuStreamSynchronize`. The four arms run
//! in rotating order within every repeat. Before and after the timed copies
//! the bytes are checked; a mismatch ends the run with an error.
//!
//! cargo run --release -p constellation-cuda --example pinned_probe
//! Env: ORDINAL (0), REPS (9), MAX_MB (1024), GAP_MS (50, idle between
//! samples).
//! Output: JSON lines on stdout (one per sample, and one with an `error` for
//! each size whose pinned buffer could not be allocated), a summary on stderr.
//!
//! Tested against a stand-in driver (`tests/pinned_probe.rs`), which says
//! nothing about speed. Not yet run on an NVIDIA GPU.

// The backend keeps its bindings private; include the same file instead of
// widening the crate's public API for a tool.
#[allow(dead_code)]
#[path = "../src/api.rs"]
mod api;

use api::*;
use constellation_core::{Error, Result};
use std::ffi::{c_char, c_int, c_void};
use std::time::{Duration, Instant};

const LABEL: &str = "cuda";

fn env(k: &str, d: u64) -> u64 {
    std::env::var(k)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(d)
}

/// Copy between `host` and `dev` and wait until the device is done.
fn copy(d: &Driver, s: CuStream, h2d: bool, host: &mut [u8], dev: CuDevicePtr) -> Result<()> {
    let (p, n) = (host.as_mut_ptr().cast::<c_void>(), host.len());
    // SAFETY: `host` and the device allocation both hold `n` bytes, and
    // `host` stays borrowed until the stream is idle.
    let (rc, what, wait) = unsafe {
        let (rc, what) = if h2d {
            ((d.cu_memcpy_htod_async)(dev, p, n, s), "cuMemcpyHtoDAsync")
        } else {
            ((d.cu_memcpy_dtoh_async)(p, dev, n, s), "cuMemcpyDtoHAsync")
        };
        (rc, what, (d.cu_stream_synchronize)(s))
    };
    d.check(rc, LABEL, what)?;
    d.check(wait, LABEL, "cuStreamSynchronize")
}

fn fill(host: &mut [u8], value: impl Fn(usize) -> u8) {
    for (i, b) in host.iter_mut().enumerate() {
        *b = value(i);
    }
}

fn pattern(i: usize) -> u8 {
    (i % 251) as u8
}

/// Clear `host`, read the device back and compare with the pattern.
fn verify(d: &Driver, s: CuStream, path: &str, host: &mut [u8], dev: CuDevicePtr) -> Result<()> {
    host.fill(0);
    copy(d, s, false, host, dev)?;
    match host.iter().enumerate().position(|(i, &b)| b != pattern(i)) {
        None => Ok(()),
        Some(i) => Err(Error::Internal(format!(
            "{path}, {} bytes: wrong byte at {i}",
            host.len()
        ))),
    }
}

fn main() -> Result<()> {
    let d = Driver::load()?;
    let (ordinal, reps) = (env("ORDINAL", 0) as c_int, env("REPS", 9).max(1) as usize);
    let max = env("MAX_MB", 1024) << 20;
    let gap = Duration::from_millis(env("GAP_MS", 50));

    let (mut dev, mut version, mut mem) = (0 as CuDevice, 0 as c_int, 0usize);
    let (mut major, mut minor) = (0 as c_int, 0 as c_int);
    let mut name = [0 as c_char; 256];
    let mut ctx: CuContext = std::ptr::null_mut();
    let mut stream: CuStream = std::ptr::null_mut();
    // SAFETY: plain driver calls with live out-pointers; `cuInit` comes first
    // and the context is current before the stream is made.
    unsafe {
        d.check((d.cu_init)(0), LABEL, "cuInit")?;
        d.check((d.cu_device_get)(&mut dev, ordinal), LABEL, "cuDeviceGet")?;
        (d.cu_driver_get_version)(&mut version);
        (d.cu_device_get_name)(name.as_mut_ptr(), name.len() as c_int, dev);
        d.check(
            (d.cu_device_total_mem)(&mut mem, dev),
            LABEL,
            "cuDeviceTotalMem",
        )?;
        (d.cu_device_get_attribute)(&mut major, ATTR_COMPUTE_CAPABILITY_MAJOR, dev);
        (d.cu_device_get_attribute)(&mut minor, ATTR_COMPUTE_CAPABILITY_MINOR, dev);
        d.check(
            (d.cu_primary_ctx_retain)(&mut ctx, dev),
            LABEL,
            "cuDevicePrimaryCtxRetain",
        )?;
        d.check((d.cu_ctx_set_current)(ctx), LABEL, "cuCtxSetCurrent")?;
        d.check(
            (d.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING),
            LABEL,
            "cuStreamCreate",
        )?;
    }
    let name = c_buf_to_string(&name);
    let driver = format!("{}.{}", version / 1000, (version % 1000) / 10);
    eprintln!("device {name} (compute capability {major}.{minor}) CUDA driver {driver}");
    eprintln!(
        "{:>10} {:>16} {:>13} {:>13} {:>13} {:>13}",
        "bytes", "host memory", "h2d GB/s p50", "h2d p10", "d2h GB/s p50", "d2h p10"
    );

    let sizes = std::iter::successors(Some(4u64 << 10), |s| Some(s * 4)).take_while(|&s| s <= max);
    for bytes in sizes {
        if bytes > mem as u64 / 2 {
            break;
        }
        let n = bytes as usize;
        let mut buf: CuDevicePtr = 0;
        // SAFETY: out-pointer; context is current.
        let rc = unsafe { (d.cu_mem_alloc)(&mut buf, n) };
        d.check(rc, LABEL, "cuMemAlloc")?;
        let mut pageable = vec![0u8; n];
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: as above.
        let rc = unsafe { (d.cu_mem_host_alloc)(&mut raw, n, 0) };
        let mut hosts: Vec<(&str, &mut [u8])> = vec![("driver-pageable", &mut pageable)];
        if rc == CUDA_SUCCESS && !raw.is_null() {
            // SAFETY: `raw` is a live allocation of `n` bytes used only
            // through this slice until it is freed below.
            let pinned = unsafe { std::slice::from_raw_parts_mut(raw.cast::<u8>(), n) };
            hosts.insert(0, ("driver-pinned", pinned));
        } else {
            let e = format!("cuMemHostAlloc: {}", d.error_text(rc));
            eprintln!("{bytes:>10} {:>16} {e}", "driver-pinned");
            println!(
                "{}",
                serde_json::json!({"device": name, "backend": "Cuda", "driver": driver,
                    "path": "driver-pinned", "bytes": bytes, "error": e})
            );
        }
        for (path, host) in &mut hosts {
            fill(host, pattern);
            copy(&d, stream, true, host, buf)?;
            verify(&d, stream, path, host, buf)?;
        }
        // One list of times per arm; arm = 2 * host memory + direction.
        let mut times = vec![Vec::with_capacity(reps); hosts.len() * 2];
        for r in 0..reps {
            for k in 0..times.len() {
                let arm = (k + r) % times.len();
                let (path, host) = &mut hosts[arm / 2];
                let h2d = arm % 2 == 0;
                std::thread::sleep(gap);
                let t = Instant::now();
                copy(&d, stream, h2d, host, buf)?;
                let dt = t.elapsed().as_secs_f64();
                times[arm].push(dt);
                println!(
                    "{}",
                    serde_json::json!({"device": name, "backend": "Cuda", "driver": driver,
                        "path": path, "bytes": bytes, "dir": if h2d { "h2d" } else { "d2h" },
                        "rep": r, "order": k, "seconds": dt})
                );
            }
        }
        // Bandwidth quantile q uses the time quantile 1-q.
        let gbs = |v: &[f64], q: f64| {
            let mut v = v.to_vec();
            v.sort_by(f64::total_cmp);
            bytes as f64 / v[((v.len() - 1) as f64 * (1.0 - q)).round() as usize] / 1e9
        };
        for (i, (path, host)) in hosts.iter_mut().enumerate() {
            verify(&d, stream, path, host, buf)?;
            let (h, b) = (&times[2 * i], &times[2 * i + 1]);
            eprintln!(
                "{bytes:>10} {path:>16} {:>13.2} {:>13.2} {:>13.2} {:>13.2}",
                gbs(h, 0.5),
                gbs(h, 0.1),
                gbs(b, 0.5),
                gbs(b, 0.1)
            );
        }
        drop(hosts);
        // SAFETY: both allocations are live, the stream is idle and no slice
        // of the pinned one is left.
        unsafe {
            if !raw.is_null() {
                (d.cu_mem_free_host)(raw);
            }
            d.check((d.cu_mem_free)(buf), LABEL, "cuMemFree")?;
        }
    }
    // SAFETY: the stream is idle and nothing uses the context any more. An
    // earlier error return leaves both to process exit.
    unsafe {
        (d.cu_stream_destroy)(stream);
        (d.cu_primary_ctx_release)(dev);
    }
    Ok(())
}
