//! Global options -> a probed `Runtime` (through the FFI crate's
//! `ContextSpec`, so the CLI, C ABI and Python share one registry).

use clap::Args;
use constellation_core::{Error, Result, Runtime, ScheduleMode};
use constellation_ffi::context::{ContextSpec, parse_backends, parse_fault};
use std::time::Duration;

#[derive(Args, Debug, Clone, Default)]
pub struct Global {
    /// Virtual throttled CPU devices, e.g. "2,4" or "slow:4" (default:
    /// $CONSTELLATION_VIRTUAL_CPUS).
    #[arg(long, global = true, value_name = "SPEC")]
    pub virtual_cpus: Option<String>,
    /// Probe only these backends, e.g. "metal,cpu".
    #[arg(long, global = true, value_name = "LIST")]
    pub backends: Option<String>,
    /// Per-submission completion timeout in milliseconds.
    #[arg(long, global = true, value_name = "MS")]
    pub timeout_ms: Option<u64>,
    /// Fault injection "<device>:<after>:<fail|hang>" (testing).
    #[arg(long, global = true, value_name = "SPEC")]
    pub inject_fault: Option<String>,
}

impl Global {
    pub fn spec(&self) -> Result<ContextSpec> {
        Ok(ContextSpec {
            virtual_cpus: self.virtual_cpus.clone(),
            timeout: self.timeout_ms.map(Duration::from_millis),
            fault: self.inject_fault.as_deref().map(parse_fault).transpose()?,
            only_backends: self
                .backends
                .as_deref()
                .map(parse_backends)
                .transpose()?
                .flatten(),
        })
    }

    pub fn runtime(&self) -> Result<Runtime> {
        self.spec()?.build()
    }
}

/// `auto` | `hetero` | `single:<id>` | `<id>`.
pub fn parse_mode(s: &str) -> Result<ScheduleMode> {
    let s = s.trim().to_ascii_lowercase();
    let id = |x: &str| {
        x.parse::<u32>()
            .map(constellation_core::DeviceId)
            .map_err(|_| Error::InvalidArgument(format!("bad mode {s:?}")))
    };
    match s.as_str() {
        "auto" => Ok(ScheduleMode::Auto),
        "hetero" | "force" | "heterogeneous" => Ok(ScheduleMode::ForceHeterogeneous),
        _ => match s.strip_prefix("single:") {
            Some(x) => Ok(ScheduleMode::SingleDevice(id(x)?)),
            None => Ok(ScheduleMode::SingleDevice(id(&s)?)),
        },
    }
}

/// Human byte count.
pub fn bytes(b: u64) -> String {
    const U: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = b as f64;
    let mut i = 0;
    while v >= 1024.0 && i + 1 < U.len() {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{b} B")
    } else {
        format!("{v:.1} {}", U[i])
    }
}
