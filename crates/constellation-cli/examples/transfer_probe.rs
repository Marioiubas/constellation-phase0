//! X4: host<->device transfer curve through the runtime's own path
//! (`Device::write` / `Device::read`), both directions, every usable
//! non-CPU device. Raw samples are kept; nothing is fitted here.
//!
//! What it measures: the runtime path. On CUDA that is a pageable host
//! buffer -> device-owned pinned staging (`cuMemHostAlloc`) -> device, so it
//! is NOT the raw pinned `cudaMemcpy` peak; on Apple unified memory it is a
//! copy within one memory. Compare against the link's negotiated
//! generation/width from `scripts/vector/windows_fingerprint.ps1` taken
//! under load.
//!
//! cargo run --release -p constellation-cli --example transfer_probe
//! Env: BACKENDS (e.g. "cuda" or "metal"; default all GPUs), REPS (9),
//! MAX_MB (1024), GAP_MS (50, idle between samples).
//! Output: JSON lines on stdout (one per sample), a summary on stderr.

use constellation_core::{BackendKind, Result, Runtime, RuntimeConfig};
use std::time::{Duration, Instant};

fn env(k: &str, d: u64) -> u64 {
    std::env::var(k)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(d)
}

fn main() -> Result<()> {
    let only = std::env::var("BACKENDS").ok().map(|s| {
        s.split(',')
            .filter_map(|b| match b.trim() {
                "cuda" => Some(BackendKind::Cuda),
                "metal" => Some(BackendKind::Metal),
                "hip" => Some(BackendKind::Hip),
                "vulkan" => Some(BackendKind::Vulkan),
                "d3d12" => Some(BackendKind::D3d12),
                "level-zero" | "level_zero" => Some(BackendKind::LevelZero),
                _ => None,
            })
            .collect::<Vec<_>>()
    });
    let rt = Runtime::new(
        &constellation_ffi::default_registry(),
        RuntimeConfig {
            only_backends: only,
            ..Default::default()
        },
    )?;
    let reps = env("REPS", 9) as usize;
    let max = env("MAX_MB", 1024) << 20;
    let gap = Duration::from_millis(env("GAP_MS", 50));
    let mut sizes = Vec::new();
    let mut s: u64 = 4 << 10;
    while s <= max {
        sizes.push(s);
        s *= 4;
    }
    for slot in rt.devices() {
        let dev = slot.device.as_ref();
        let info = dev.info();
        if info.backend == BackendKind::Cpu {
            continue;
        }
        eprintln!(
            "device {} ({:?}) driver {:?}",
            info.name, info.backend, info.driver
        );
        eprintln!(
            "{:>10} {:>12} {:>12} {:>12} {:>12}",
            "bytes", "h2d GB/s p50", "h2d p10", "d2h GB/s p50", "d2h p10"
        );
        for &bytes in &sizes {
            if info.memory_bytes > 0 && bytes > info.memory_bytes / 2 {
                break;
            }
            let buf = dev.alloc(bytes)?;
            let host: Vec<u8> = (0..bytes).map(|i| (i % 251) as u8).collect();
            let mut back = vec![0u8; bytes as usize];
            // One untimed round trip (first touch, staging allocation).
            dev.write(buf, 0, &host)?;
            dev.read(buf, 0, &mut back)?;
            if back != host {
                dev.free(buf)?;
                return Err(constellation_core::Error::Internal(format!(
                    "round trip mismatch at {bytes} bytes on {}",
                    info.name
                )));
            }
            let mut h2d = Vec::new();
            let mut d2h = Vec::new();
            for r in 0..reps {
                // Alternate the order so neither direction always runs second.
                for dir in if r % 2 == 0 {
                    ["h2d", "d2h"]
                } else {
                    ["d2h", "h2d"]
                } {
                    std::thread::sleep(gap);
                    let t = Instant::now();
                    if dir == "h2d" {
                        dev.write(buf, 0, &host)?;
                    } else {
                        dev.read(buf, 0, &mut back)?;
                    }
                    let dt = t.elapsed().as_secs_f64();
                    println!(
                        "{}",
                        serde_json::json!({"device": info.name, "backend": format!("{:?}", info.backend),
                            "driver": info.driver, "bytes": bytes, "dir": dir, "rep": r, "seconds": dt})
                    );
                    if dir == "h2d" {
                        h2d.push(dt)
                    } else {
                        d2h.push(dt)
                    }
                }
            }
            dev.free(buf)?;
            let gbs = |v: &mut Vec<f64>, q: f64| {
                v.sort_by(f64::total_cmp);
                // Bandwidth quantile q uses the time quantile 1-q.
                let t = v[((v.len() - 1) as f64 * (1.0 - q)).round() as usize];
                bytes as f64 / t / 1e9
            };
            eprintln!(
                "{:>10} {:>12.2} {:>12.2} {:>12.2} {:>12.2}",
                bytes,
                gbs(&mut h2d, 0.5),
                gbs(&mut h2d, 0.1),
                gbs(&mut d2h, 0.5),
                gbs(&mut d2h, 0.1)
            );
        }
    }
    Ok(())
}
