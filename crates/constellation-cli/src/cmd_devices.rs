//! `constellation devices`: compiled backends (availability) and devices.

use crate::ctx::{Global, bytes};
use constellation_core::{OpKind, Result};
use std::process::ExitCode;

pub fn run(g: &Global, json: bool) -> Result<ExitCode> {
    let rt = g.runtime()?;
    let topo = rt.topology();
    if json {
        let v = serde_json::json!({
            "version": constellation_core::VERSION,
            "host": topo.host,
            "backends": rt.backend_status(),
            "devices": topo.devices,
        });
        println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
        return Ok(ExitCode::SUCCESS);
    }
    println!(
        "constellation {} on {}",
        constellation_core::VERSION,
        topo.host
    );
    println!();
    println!(
        "{:<11} {:<9} {:>7}  detail",
        "backend", "available", "devices"
    );
    for s in rt.backend_status() {
        println!(
            "{:<11} {:<9} {:>7}  {}",
            s.kind.name(),
            if s.available { "yes" } else { "no" },
            s.devices,
            s.detail
        );
    }
    println!();
    println!(
        "{:<5} {:<11} {:<14} {:<30} {:>10} {:<7} {:>4} {:<5} {:<5} {:>9} {:>8}  physical_id",
        "id",
        "backend",
        "kind",
        "name",
        "memory",
        "unified",
        "ops",
        "async",
        "ts",
        "gflops~",
        "GB/s~"
    );
    for slot in rt.devices() {
        let i = slot.device.info();
        let ops = OpKind::ALL
            .iter()
            .filter(|&&k| slot.device.supports(k))
            .count();
        let name: String = i.name.chars().take(30).collect();
        println!(
            "{:<5} {:<11} {:<14} {:<30} {:>10} {:<7} {:>4} {:<5} {:<5} {:>9.1} {:>8.1}  {}",
            format!("dev{}", slot.id.0),
            i.backend.name(),
            format!("{:?}", i.kind),
            name,
            bytes(i.memory_bytes),
            i.unified_memory,
            format!("{ops}/{}", OpKind::ALL.len()),
            i.caps.async_submit,
            i.caps.device_timestamps,
            i.caps.peak_gflops_hint,
            i.caps.mem_bandwidth_gbs_hint,
            i.physical_id.as_deref().unwrap_or("-"),
        );
        let mut extra = Vec::new();
        if let Some(d) = &i.driver {
            extra.push(format!("driver {d}"));
        }
        if let Some(c) = &i.compute_capability {
            extra.push(format!("cc {c}"));
        }
        if !i.vendor.is_empty() {
            extra.push(format!("vendor {}", i.vendor));
        }
        let missing: Vec<&str> = OpKind::ALL
            .iter()
            .filter(|&&k| !slot.device.supports(k))
            .map(|k| k.name())
            .collect();
        if !missing.is_empty() {
            extra.push(format!("unsupported: {}", missing.join(",")));
        }
        if !extra.is_empty() {
            println!("      {}", extra.join("; "));
        }
    }
    println!();
    println!("links (seeded unless calibrated):");
    for d in &topo.devices {
        println!(
            "  dev{}: h2d {:?} {:.1} GB/s {:.1} us{}, d2h {:.1} GB/s",
            d.id.0,
            d.h2d.kind,
            d.h2d.bandwidth / 1e9,
            d.h2d.latency * 1e6,
            if d.h2d.measured { " (measured)" } else { "" },
            d.d2h.bandwidth / 1e9
        );
    }
    Ok(ExitCode::SUCCESS)
}
