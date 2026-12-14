//! The Python module's backend registry: every compiled backend, with the
//! CPU backend configured per `Runtime` (virtual throttled devices), plus
//! optional fault injection (`FaultyDevice`) for fault-tolerance tests.

use constellation_core::{
    BackendKind, BackendRegistry, BackendStatus, DEFAULT_PREFERENCE, Device, Error, FaultMode,
    FaultSpec, FaultyDevice, Result,
};
use constellation_cpu::{CpuBackend, CpuConfig};
use std::sync::Arc;

/// Probed devices (index = future `DeviceId`) and per-backend status.
pub type ProbedDevices = (Vec<Arc<dyn Device>>, Vec<BackendStatus>);

#[derive(Debug, Clone, Default)]
pub struct RegistryOptions {
    /// `CpuConfig::parse` spec, e.g. `"slow:4,slower:8"`; `None` reads
    /// `CONSTELLATION_VIRTUAL_CPUS`.
    pub virtual_cpus: Option<String>,
    /// Worker threads for the real CPU device (0 = available parallelism).
    pub cpu_threads: usize,
    /// Expose the real CPU device.
    pub real_cpu: bool,
    pub only_backends: Option<Vec<BackendKind>>,
    pub backend_preference: Option<Vec<BackendKind>>,
    /// `"<device index>:<after submissions>:<fail|hang>"`, several joined
    /// by `;`. Device index is the dense id after probing.
    pub inject_fault: Option<String>,
}

/// Parse one or more fault specs (`"1:3:hang;0:0:fail"`).
pub fn parse_fault_spec(spec: &str) -> Result<Vec<(usize, FaultSpec)>> {
    let mut v = Vec::new();
    for item in spec.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let parts: Vec<&str> = item.split(':').map(str::trim).collect();
        let bad = || {
            Error::InvalidArgument(format!(
                "fault spec {item:?}: want <dev>:<after>:<fail|hang>"
            ))
        };
        if parts.len() != 3 {
            return Err(bad());
        }
        let dev: usize = parts[0].parse().map_err(|_| bad())?;
        let after: u32 = parts[1].parse().map_err(|_| bad())?;
        let mode = match parts[2] {
            "fail" => FaultMode::FailSubmission,
            "hang" => FaultMode::Hang,
            _ => return Err(bad()),
        };
        v.push((
            dev,
            FaultSpec {
                after_submissions: after,
                mode,
            },
        ));
    }
    Ok(v)
}

/// Parse backend names (`"metal"`, `"cpu"`, ...).
pub fn parse_backends(names: &[String]) -> Result<Vec<BackendKind>> {
    names
        .iter()
        .map(|n| {
            BackendKind::from_name(&n.to_ascii_lowercase())
                .ok_or_else(|| Error::InvalidArgument(format!("unknown backend {n:?}")))
        })
        .collect()
}

fn registry(cpu: CpuConfig) -> BackendRegistry {
    BackendRegistry::new()
        .with(constellation_metal::backend())
        .with(constellation_cuda::backend())
        .with(constellation_hip::backend())
        .with(constellation_level_zero::backend())
        .with(constellation_vulkan::backend())
        .with(constellation_d3d12::backend())
        .with(Box::new(CpuBackend::with_config(cpu)))
}

/// Probe every backend and apply fault injection. Devices are returned in
/// dense-id order (index = future `DeviceId`).
pub fn build_devices(opts: &RegistryOptions) -> Result<ProbedDevices> {
    let mut cpu = match &opts.virtual_cpus {
        Some(s) => CpuConfig::parse(s)?,
        None => CpuConfig::from_env(),
    };
    cpu.threads = opts.cpu_threads;
    cpu.real_device = opts.real_cpu;
    let pref = opts
        .backend_preference
        .clone()
        .unwrap_or_else(|| DEFAULT_PREFERENCE.to_vec());
    let (slots, status) = registry(cpu).probe_all_with(opts.only_backends.as_deref(), &pref);
    let mut devices: Vec<Arc<dyn Device>> = slots.into_iter().map(|s| s.device).collect();
    if let Some(spec) = &opts.inject_fault {
        for (idx, f) in parse_fault_spec(spec)? {
            let d = devices.get(idx).cloned().ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "fault spec device {idx} out of range ({} devices)",
                    devices.len()
                ))
            })?;
            devices[idx] = FaultyDevice::wrap(d, f);
        }
    }
    Ok((devices, status))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fault_spec_parses() {
        let v = parse_fault_spec("1:3:hang; 0:0:fail").unwrap();
        assert_eq!(v.len(), 2);
        assert_eq!(v[0].0, 1);
        assert_eq!(v[0].1.after_submissions, 3);
        assert_eq!(v[0].1.mode, FaultMode::Hang);
        assert_eq!(v[1].1.mode, FaultMode::FailSubmission);
        assert!(parse_fault_spec("1:x:hang").is_err());
        assert!(parse_fault_spec("1:2").is_err());
        assert!(parse_fault_spec("1:2:explode").is_err());
        assert!(parse_fault_spec("").unwrap().is_empty());
    }

    #[test]
    fn backend_names_parse() {
        let v = parse_backends(&["cpu".into(), "Metal".into()]).unwrap();
        assert_eq!(v, vec![BackendKind::Cpu, BackendKind::Metal]);
        assert!(parse_backends(&["nope".into()]).is_err());
    }

    #[test]
    fn virtual_cpus_only_probe() {
        let opts = RegistryOptions {
            virtual_cpus: Some("a:2,b:4".into()),
            real_cpu: true,
            only_backends: Some(vec![BackendKind::Cpu]),
            ..Default::default()
        };
        let (devs, status) = build_devices(&opts).unwrap();
        assert_eq!(devs.len(), 3, "real cpu + 2 virtual");
        assert!(
            status
                .iter()
                .any(|s| s.kind == BackendKind::Cpu && s.available)
        );
        let opts2 = RegistryOptions {
            inject_fault: Some("9:0:fail".into()),
            ..opts
        };
        assert!(build_devices(&opts2).is_err());
    }
}
