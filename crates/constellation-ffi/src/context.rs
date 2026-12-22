//! Context lifecycle and device / backend enumeration.

use crate::abi::{
    CstBackendStatus, CstContextOptions, CstDeviceInfo, check_out_size, copy_str, opt_str,
    read_versioned,
};
use crate::status::{CstStatus, guard, guard_value, invalid};
use constellation_core::{
    BackendKind, CalibrationOptions, DEFAULT_PREFERENCE, DeviceId, Error, FaultMode, FaultSpec,
    FaultyDevice, OpKind, Result, Runtime, RuntimeConfig,
};
use constellation_cpu::CpuConfig;
use std::time::Duration;

/// Opaque `cst_context`.
pub struct CstContext {
    pub runtime: Runtime,
}

/// Parsed `cst_context_options` (Rust-side, also used by tests).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ContextSpec {
    /// `None` = `CONSTELLATION_VIRTUAL_CPUS` environment variable.
    pub virtual_cpus: Option<String>,
    pub timeout: Option<Duration>,
    /// (device index in probe order, fault spec).
    pub fault: Option<(usize, FaultSpec)>,
    pub only_backends: Option<Vec<BackendKind>>,
}

/// Parse `"<device_index>:<after>:<fail|hang>"`.
pub fn parse_fault(s: &str) -> Result<(usize, FaultSpec)> {
    let bad = || {
        invalid(format!(
            "inject_fault {s:?}: want <device>:<after>:<fail|hang>"
        ))
    };
    let parts: Vec<&str> = s.split(':').map(str::trim).collect();
    let [dev, after, mode] = parts.as_slice() else {
        return Err(bad());
    };
    let dev = dev.parse::<usize>().map_err(|_| bad())?;
    let after_submissions = after.parse::<u32>().map_err(|_| bad())?;
    let mode = match mode.to_ascii_lowercase().as_str() {
        "fail" => FaultMode::FailSubmission,
        "hang" => FaultMode::Hang,
        _ => return Err(bad()),
    };
    Ok((
        dev,
        FaultSpec {
            after_submissions,
            mode,
        },
    ))
}

/// Parse a comma list of backend names (`"metal,cpu"`).
pub fn parse_backends(s: &str) -> Result<Option<Vec<BackendKind>>> {
    let mut v = Vec::new();
    for name in s.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        let k = BackendKind::from_name(&name.to_ascii_lowercase().replace('_', "-"))
            .ok_or_else(|| invalid(format!("unknown backend {name:?}")))?;
        if !v.contains(&k) {
            v.push(k);
        }
    }
    Ok((!v.is_empty()).then_some(v))
}

impl ContextSpec {
    /// # Safety
    /// String pointers in `o` must be NULL or valid C strings.
    unsafe fn from_c(o: &CstContextOptions) -> Result<ContextSpec> {
        // SAFETY: forwarded caller contract.
        let (vc, fault, only) = unsafe {
            (
                opt_str(o.virtual_cpus, "virtual_cpus")?,
                opt_str(o.inject_fault, "inject_fault")?,
                opt_str(o.only_backends, "only_backends")?,
            )
        };
        Ok(ContextSpec {
            virtual_cpus: vc.map(str::to_string),
            timeout: (o.timeout_ms > 0).then(|| Duration::from_millis(o.timeout_ms as u64)),
            fault: fault
                .filter(|f| !f.trim().is_empty())
                .map(parse_fault)
                .transpose()?,
            only_backends: only.map(parse_backends).transpose()?.flatten(),
        })
    }

    /// Probe the default registry and build the runtime.
    pub fn build(&self) -> Result<Runtime> {
        let cpu = match &self.virtual_cpus {
            Some(s) => {
                let mut c = CpuConfig::parse(s)?;
                c.threads = CpuConfig::from_env().threads;
                c
            }
            None => CpuConfig::from_env(),
        };
        let registry = crate::default_registry_with(cpu);
        let mut config = RuntimeConfig {
            only_backends: self.only_backends.clone(),
            ..RuntimeConfig::default()
        };
        if let Some(t) = self.timeout {
            config.executor.timeout = t;
        }
        let pref = config
            .backend_preference
            .clone()
            .unwrap_or_else(|| DEFAULT_PREFERENCE.to_vec());
        let (slots, status) = registry.probe_all_with(config.only_backends.as_deref(), &pref);
        let mut devices: Vec<_> = slots.into_iter().map(|s| s.device).collect();
        if let Some((idx, spec)) = self.fault {
            let n = devices.len();
            let d = devices
                .get_mut(idx)
                .ok_or_else(|| invalid(format!("inject_fault device {idx} out of range ({n})")))?;
            *d = FaultyDevice::wrap(d.clone(), spec);
        }
        Runtime::from_devices(devices, status, config)
    }
}

/// # Safety
/// `out` must be a valid pointer to a `cst_context*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cst_context_create(out: *mut *mut CstContext) -> CstStatus {
    // SAFETY: forwarded caller contract.
    unsafe { cst_context_create_ex(std::ptr::null(), out) }
}

/// # Safety
/// `opts` must be NULL or a valid `cst_context_options` (CST_INIT); `out`
/// must be a valid pointer to a `cst_context*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cst_context_create_ex(
    opts: *const CstContextOptions,
    out: *mut *mut CstContext,
) -> CstStatus {
    guard(|| {
        if out.is_null() {
            return Err(invalid("out is NULL"));
        }
        // SAFETY: caller contract.
        unsafe { *out = std::ptr::null_mut() };
        // SAFETY: caller contract.
        let spec = match unsafe { read_versioned(opts, "cst_context_options")? } {
            Some(o) => unsafe { ContextSpec::from_c(&o)? },
            None => ContextSpec::default(),
        };
        let runtime = spec.build()?;
        // SAFETY: checked non-NULL above.
        unsafe { *out = Box::into_raw(Box::new(CstContext { runtime })) };
        Ok(())
    })
}

/// # Safety
/// `ctx` must be NULL or a context from `cst_context_create*` not yet
/// destroyed, with no call on it in progress.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cst_context_destroy(ctx: *mut CstContext) {
    guard_value((), || {
        if !ctx.is_null() {
            // SAFETY: caller contract; ownership returns to Rust.
            drop(unsafe { Box::from_raw(ctx) });
        }
    })
}

/// Borrow a context or fail with `CST_ERR_INVALID_ARG`.
///
/// # Safety
/// `ctx` must be NULL or a live context.
pub unsafe fn ctx_ref<'a>(ctx: *const CstContext) -> Result<&'a CstContext> {
    // SAFETY: caller contract.
    unsafe { ctx.as_ref() }.ok_or_else(|| invalid("context is NULL"))
}

/// # Safety
/// `ctx` must be NULL or a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cst_device_count(ctx: *const CstContext) -> usize {
    // SAFETY: caller contract.
    guard_value(0, || {
        unsafe { ctx.as_ref() }.map_or(0, |c| c.runtime.devices().len())
    })
}

/// # Safety
/// `ctx` must be NULL or a live context; `out` a `cst_device_info` with
/// `struct_size` set.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cst_device_info_get(
    ctx: *const CstContext,
    index: usize,
    out: *mut CstDeviceInfo,
) -> CstStatus {
    guard(|| {
        // SAFETY: caller contract.
        let c = unsafe { ctx_ref(ctx)? };
        let size = unsafe { check_out_size(out, "cst_device_info")? };
        let slots = c.runtime.devices();
        let slot = slots
            .get(index)
            .ok_or_else(|| invalid(format!("device index {index} >= {}", slots.len())))?;
        let info = slot.device.info();
        let ops = OpKind::ALL
            .into_iter()
            .filter(|&k| slot.device.supports(k))
            .fold(0u32, |m, k| m | (1u32 << k.code()));
        let quarantined = c.runtime.quarantined().contains(&slot.id);
        let mut d = CstDeviceInfo {
            struct_size: size,
            id: slot.id.0,
            backend: info.backend.code(),
            kind: info.kind.code(),
            supported_ops: ops,
            memory_bytes: info.memory_bytes,
            unified_memory: info.unified_memory as u32,
            ordinal: info.ordinal,
            quarantined: quarantined as u32,
            name: [0; 128],
            physical_id: [0; 64],
        };
        copy_str(&mut d.name, &info.name);
        copy_str(
            &mut d.physical_id,
            info.physical_id.as_deref().unwrap_or(""),
        );
        // SAFETY: checked size >= v1 size.
        unsafe { std::ptr::write_unaligned(out, d) };
        Ok(())
    })
}

/// # Safety
/// `ctx` must be NULL or a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cst_backend_count(ctx: *const CstContext) -> usize {
    // SAFETY: caller contract.
    guard_value(0, || {
        unsafe { ctx.as_ref() }.map_or(0, |c| c.runtime.backend_status().len())
    })
}

/// # Safety
/// `ctx` must be NULL or a live context; `out` a `cst_backend_status` with
/// `struct_size` set.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cst_backend_status_get(
    ctx: *const CstContext,
    index: usize,
    out: *mut CstBackendStatus,
) -> CstStatus {
    guard(|| {
        // SAFETY: caller contract.
        let c = unsafe { ctx_ref(ctx)? };
        let size = unsafe { check_out_size(out, "cst_backend_status")? };
        let all = c.runtime.backend_status();
        let s = all
            .get(index)
            .ok_or_else(|| invalid(format!("backend index {index} >= {}", all.len())))?;
        let mut b = CstBackendStatus {
            struct_size: size,
            backend: s.kind.code(),
            available: s.available as u32,
            devices: s.devices as u32,
            detail: [0; 256],
        };
        copy_str(&mut b.detail, &s.detail);
        // SAFETY: checked size >= v1 size.
        unsafe { std::ptr::write_unaligned(out, b) };
        Ok(())
    })
}

/// # Safety
/// `ctx` must be NULL or a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cst_calibrate(ctx: *mut CstContext) -> CstStatus {
    guard(|| {
        // SAFETY: caller contract.
        let c = unsafe { ctx_ref(ctx)? };
        let r = c.runtime.calibrate(&CalibrationOptions::quick())?;
        // Failed devices are only listed in the report, which C cannot see.
        match r.failures.as_slice() {
            [] => Ok(()),
            fs => Err(Error::device(
                fs.iter()
                    .map(|f| f.device.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
                format!("calibration failed: {}", fs[0].error),
            )),
        }
    })
}

/// # Safety
/// `ctx` must be NULL or a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cst_device_restore(ctx: *mut CstContext, device: u32) -> CstStatus {
    guard(|| {
        // SAFETY: caller contract.
        let c = unsafe { ctx_ref(ctx)? };
        c.runtime.restore(DeviceId(device))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fault_and_backends() {
        let (d, s) = parse_fault("1:3:hang").unwrap();
        assert_eq!((d, s.after_submissions, s.mode), (1, 3, FaultMode::Hang));
        assert_eq!(
            parse_fault("0:0:FAIL").unwrap().1.mode,
            FaultMode::FailSubmission
        );
        assert!(parse_fault("0:x:fail").is_err());
        assert!(parse_fault("0:1").is_err());
        assert!(parse_fault("0:1:explode").is_err());
        assert_eq!(
            parse_backends("metal, cpu,cpu").unwrap(),
            Some(vec![BackendKind::Metal, BackendKind::Cpu])
        );
        assert_eq!(
            parse_backends("level_zero").unwrap(),
            Some(vec![BackendKind::LevelZero])
        );
        assert_eq!(parse_backends("").unwrap(), None);
        assert!(parse_backends("nope").is_err());
    }
}
