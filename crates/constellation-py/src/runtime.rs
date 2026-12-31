//! `Runtime` Python class: device enumeration, planning, execution,
//! calibration and cost-model reports.

use crate::convert::{OutputTuple, guarded, host_inputs, json, output_tuples, to_py};
use crate::graph::PyGraph;
use crate::raw_guard::RawGuard;
use crate::registry::{RegistryOptions, build_devices, parse_backends};
use crate::runtime_device::PyDevice;
use constellation_core::{
    CalibrationOptions, DeviceId, Error, NodeId, RunOptions, Runtime, RuntimeConfig, ScheduleMode,
};
use pyo3::prelude::*;
use std::collections::BTreeMap;
use std::time::Duration;

/// Parse a schedule mode: `"auto"`, `"hetero"` (force heterogeneous) or
/// `"single:<device id>"`.
pub fn parse_mode(s: &str) -> PyResult<ScheduleMode> {
    let s = s.trim().to_ascii_lowercase();
    match s.as_str() {
        "auto" => Ok(ScheduleMode::Auto),
        "hetero" | "heterogeneous" | "force_heterogeneous" => Ok(ScheduleMode::ForceHeterogeneous),
        _ => {
            let id = s
                .strip_prefix("single:")
                .and_then(|d| d.trim().parse::<u32>().ok())
                .ok_or_else(|| {
                    to_py(Error::InvalidArgument(format!(
                        "mode {s:?}: want auto | hetero | single:<device id>"
                    )))
                })?;
            Ok(ScheduleMode::SingleDevice(DeviceId(id)))
        }
    }
}

fn run_options(
    mode: Option<&str>,
    devices: Option<Vec<u32>>,
    pinned: Option<BTreeMap<u32, u32>>,
    timeout_s: Option<f64>,
) -> PyResult<RunOptions> {
    let mut o = RunOptions {
        mode: mode.map(parse_mode).transpose()?,
        devices: devices.map(|v| v.into_iter().map(DeviceId).collect()),
        ..Default::default()
    };
    if let Some(p) = pinned {
        o.pinned = p
            .into_iter()
            .map(|(n, d)| (NodeId(n), DeviceId(d)))
            .collect();
    }
    if let Some(t) = timeout_s {
        o.timeout = Some(secs(t)?);
    }
    Ok(o)
}

fn secs(t: f64) -> PyResult<Duration> {
    Duration::try_from_secs_f64(t)
        .map_err(|_| to_py(Error::InvalidArgument(format!("bad timeout {t}"))))
}

/// A Constellation runtime over every usable device on this machine.
#[pyclass(name = "Runtime", module = "constellation._native", frozen)]
pub struct PyRuntime {
    pub inner: Runtime,
    /// Raw-API buffer guards, one per device id.
    pub raw: std::sync::Mutex<std::collections::HashMap<u32, std::sync::Arc<RawGuard>>>,
}

#[pymethods]
impl PyRuntime {
    /// Probe backends and build a runtime.
    ///
    /// * `virtual_cpus`: throttled virtual CPU devices, e.g. `"slow:4,slower:8"`.
    /// * `only_backends`: restrict probing, e.g. `["metal", "cpu"]`.
    /// * `cpu`: expose the real CPU device.
    /// * `inject_fault`: `"<dev>:<after>:<fail|hang>"` (tests).
    #[new]
    #[pyo3(signature = (
        virtual_cpus=None, only_backends=None, cpu=true, cpu_threads=0,
        timeout_s=None, calibrate=false, inject_fault=None, host_name=None,
        backend_preference=None, mode=None, max_recoveries=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        virtual_cpus: Option<String>,
        only_backends: Option<Vec<String>>,
        cpu: bool,
        cpu_threads: usize,
        timeout_s: Option<f64>,
        calibrate: bool,
        inject_fault: Option<String>,
        host_name: Option<String>,
        backend_preference: Option<Vec<String>>,
        mode: Option<&str>,
        max_recoveries: Option<u32>,
    ) -> PyResult<Self> {
        let opts = RegistryOptions {
            virtual_cpus,
            cpu_threads,
            real_cpu: cpu,
            only_backends: only_backends
                .as_deref()
                .map(parse_backends)
                .transpose()
                .map_err(to_py)?,
            backend_preference: backend_preference
                .as_deref()
                .map(parse_backends)
                .transpose()
                .map_err(to_py)?,
            inject_fault,
        };
        let mut config = RuntimeConfig {
            only_backends: opts.only_backends.clone(),
            calibrate_on_start: calibrate,
            host_name,
            backend_preference: opts.backend_preference.clone(),
            ..Default::default()
        };
        if let Some(t) = timeout_s {
            config.executor.timeout = secs(t)?;
        }
        if let Some(r) = max_recoveries {
            config.executor.max_recoveries = r;
        }
        if let Some(m) = mode {
            config.scheduler.mode = parse_mode(m)?;
        }
        let inner = guarded(py, move || {
            let (devices, status) = build_devices(&opts)?;
            Runtime::from_devices(devices, status, config)
        })?;
        Ok(PyRuntime {
            inner,
            raw: Default::default(),
        })
    }

    /// JSON list of devices: `DeviceInfo` fields plus `id` and `quarantined`.
    fn devices_json(&self, py: Python<'_>) -> PyResult<String> {
        // Like every call that takes a runtime lock: a run in another thread
        // may hold it for seconds, so wait without the GIL.
        let q = guarded(py, || Ok(self.inner.quarantined()))?;
        let mut v = Vec::new();
        for s in self.inner.devices() {
            let mut info = serde_json::to_value(s.device.info())
                .map_err(|e| to_py(Error::Internal(e.to_string())))?;
            if let Some(o) = info.as_object_mut() {
                o.insert("id".into(), s.id.0.into());
                o.insert("quarantined".into(), q.contains(&s.id).into());
                o.insert("stable_key".into(), s.device.info().stable_key().into());
                let ops: Vec<&str> = s.device.info().caps.ops.iter().map(|k| k.name()).collect();
                o.insert("op_names".into(), ops.into());
            }
            v.push(info);
        }
        json(&v)
    }

    /// Handle for raw buffer / single-op access to one device.
    fn device(&self, id: u32) -> PyResult<PyDevice> {
        let slot = self
            .inner
            .device(DeviceId(id))
            .ok_or_else(|| to_py(Error::InvalidArgument(format!("unknown device {id}"))))?;
        let guard = self
            .raw
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(id)
            .or_default()
            .clone();
        Ok(PyDevice {
            id,
            dev: slot.device.clone(),
            guard,
        })
    }

    fn device_count(&self) -> usize {
        self.inner.devices().len()
    }

    /// JSON list of `BackendStatus` (one per probed backend).
    fn backend_status_json(&self) -> PyResult<String> {
        json(&self.inner.backend_status())
    }

    /// JSON `Topology` snapshot (links are measured after calibration).
    fn topology_json(&self, py: Python<'_>) -> PyResult<String> {
        json(&guarded(py, || Ok(self.inner.topology()))?)
    }

    /// JSON `PredictionErrorReport` (cost model judged on prediction error).
    fn cost_report_json(&self, py: Python<'_>) -> PyResult<String> {
        json(&guarded(py, || Ok(self.inner.cost_report()))?)
    }

    /// Calibrate every non-quarantined device; returns `CalibrationReport` JSON.
    #[pyo3(signature = (quick=true))]
    fn calibrate_json(&self, py: Python<'_>, quick: bool) -> PyResult<String> {
        let opts = if quick {
            CalibrationOptions::quick()
        } else {
            CalibrationOptions::default()
        };
        let rt = &self.inner;
        let r = guarded(py, || rt.calibrate(&opts))?;
        json(&r)
    }

    /// Plan without executing; returns `Plan` JSON.
    #[pyo3(signature = (graph, mode=None, devices=None, pinned=None))]
    fn plan_json(
        &self,
        py: Python<'_>,
        graph: &PyGraph,
        mode: Option<&str>,
        devices: Option<Vec<u32>>,
        pinned: Option<BTreeMap<u32, u32>>,
    ) -> PyResult<String> {
        let o = run_options(mode, devices, pinned, None)?;
        let (rt, g) = (&self.inner, &graph.inner);
        let p = guarded(py, || rt.plan(g, &o))?;
        json(&p)
    }

    /// Plan and execute. `inputs` maps input name (or id) -> data (LE f32
    /// bytes or a list of floats). Returns `(outputs, report_json)` where
    /// outputs are `[(id, name, shape, bytes)]`.
    #[pyo3(signature = (graph, inputs, mode=None, devices=None, pinned=None, timeout_s=None))]
    #[allow(clippy::too_many_arguments)]
    fn run<'py>(
        &self,
        py: Python<'py>,
        graph: &PyGraph,
        inputs: &Bound<'py, PyAny>,
        mode: Option<&str>,
        devices: Option<Vec<u32>>,
        pinned: Option<BTreeMap<u32, u32>>,
        timeout_s: Option<f64>,
    ) -> PyResult<(Vec<OutputTuple<'py>>, String)> {
        let host = host_inputs(&graph.inner, inputs)?;
        let o = run_options(mode, devices, pinned, timeout_s)?;
        let (rt, g) = (&self.inner, &graph.inner);
        let r = guarded(py, || rt.run_with(g, &host, &o))?;
        Ok((output_tuples(py, g, &r.outputs)?, json(&r.report)?))
    }

    /// Device ids currently quarantined after a fault.
    fn quarantined(&self, py: Python<'_>) -> PyResult<Vec<u32>> {
        let q = guarded(py, || Ok(self.inner.quarantined()))?;
        Ok(q.into_iter().map(|d| d.0).collect())
    }

    /// Lift a device's quarantine (its generation is not rolled back).
    /// Raises if the device fails again while its old memory is freed; it is
    /// then back in quarantine, and calling again is safe.
    fn restore(&self, py: Python<'_>, device: u32) -> PyResult<()> {
        guarded(py, || self.inner.restore(DeviceId(device)))
    }

    fn __repr__(&self) -> String {
        let names: Vec<String> = self
            .inner
            .devices()
            .iter()
            .map(|s| {
                format!(
                    "{}:{}({})",
                    s.id.0,
                    s.device.info().name,
                    s.device.info().backend.name()
                )
            })
            .collect();
        format!("Runtime([{}])", names.join(", "))
    }
}
