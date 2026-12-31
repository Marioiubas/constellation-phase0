//! Measured hardware capability and calibration export for ComputeMesh
//! (schema `constellation.capability_export/v1`, see
//! `docs/vector/COMPUTEMESH_EXPORT.md`).
//!
//! ComputeMesh's `NodeInfo` / `GpuInfo` carry identity and free-form tags
//! only; there is no field for measured performance, and this crate does not
//! change the ComputeMesh contract. The export is therefore a separate,
//! versioned JSON document. It joins to a worker's advertisement through
//! [`CapabilityExport::computemesh`] (the same tags and `GpuInfo.index`
//! space as [`crate::advertise`]).
//!
//! Every number in it is MEASURED on this machine, by the runtime's own
//! calibration path, and carries its sample count. Compute timings are
//! reported as raw-sample statistics (median, mean, p10, p90, min, max) per
//! (device, op, size, clock state) rather than one estimator's value: which
//! centre to use is unresolved (`results_runtime/estimators_m4/`). Nothing is
//! extrapolated; a value that was not measured is absent.
//!
//! [`RecordingCostModel`] wraps the runtime's cost model during calibration
//! and keeps every labelled observation; [`build`] summarizes them.

use crate::{GpuInfo, advertise};
use constellation_core::{
    CalibrationReport, ClockState, CostModel, DeviceId, Dims, Heat, HeatParams, LinkEstimate,
    Location, Op, Prediction, PredictionErrorReport, Runtime, Seconds, Topology,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

pub const SCHEMA: &str = "constellation.capability_export/v1";

/// One compute observation fed to the cost model.
#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    pub device: DeviceId,
    pub op: &'static str,
    pub dims: Dims,
    pub work: f64,
    /// Clock-state label the runtime attached (None: unlabelled).
    pub state: Option<ClockState>,
    pub seconds: Seconds,
    /// When the sample was recorded, seconds since the Unix epoch.
    pub at_unix_s: f64,
}

/// Shared log of observations.
pub type ObservationLog = Arc<Mutex<Vec<Observation>>>;

/// A [`CostModel`] that forwards everything to `inner` and records every
/// compute and sync observation in a shared log.
pub struct RecordingCostModel {
    inner: Box<dyn CostModel>,
    log: ObservationLog,
    sync: Arc<Mutex<Vec<(DeviceId, Seconds)>>>,
}

impl RecordingCostModel {
    pub fn new(inner: Box<dyn CostModel>) -> RecordingCostModel {
        RecordingCostModel {
            inner,
            log: Arc::default(),
            sync: Arc::default(),
        }
    }
    pub fn log(&self) -> ObservationLog {
        self.log.clone()
    }
    pub fn sync_log(&self) -> Arc<Mutex<Vec<(DeviceId, Seconds)>>> {
        self.sync.clone()
    }
    fn push(&self, device: DeviceId, op: &Op, dims: Dims, state: Option<ClockState>, t: Seconds) {
        if t.is_finite() && t > 0.0 {
            let mut l = self.log.lock().unwrap_or_else(|e| e.into_inner());
            l.push(Observation {
                device,
                op: op.kind().name(),
                dims,
                work: op.flops(dims) + op.bytes_moved(dims),
                state,
                seconds: t,
                at_unix_s: unix_now(),
            });
        }
    }
}

impl CostModel for RecordingCostModel {
    fn predict_compute(&self, device: DeviceId, op: &Op, dims: Dims) -> Prediction {
        self.inner.predict_compute(device, op, dims)
    }
    fn predict_transfer(
        &self,
        topo: &Topology,
        from: DeviceId,
        to: DeviceId,
        bytes: u64,
    ) -> Prediction {
        self.inner.predict_transfer(topo, from, to, bytes)
    }
    fn predict_sync(&self, device: DeviceId) -> Prediction {
        self.inner.predict_sync(device)
    }
    fn observe_compute(&mut self, device: DeviceId, op: &Op, dims: Dims, actual: Seconds) {
        self.push(device, op, dims, None, actual);
        self.inner.observe_compute(device, op, dims, actual);
    }
    fn observe_transfer(
        &mut self,
        from: DeviceId,
        to: DeviceId,
        bytes: u64,
        predicted: Seconds,
        actual: Seconds,
    ) {
        self.inner
            .observe_transfer(from, to, bytes, predicted, actual);
    }
    fn observe_sync(&mut self, device: DeviceId, actual: Seconds) {
        if actual.is_finite() && actual > 0.0 {
            self.sync
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((device, actual));
        }
        self.inner.observe_sync(device, actual);
    }
    fn error_report(&self) -> PredictionErrorReport {
        self.inner.error_report()
    }
    fn predict_compute_in(
        &self,
        device: DeviceId,
        op: &Op,
        dims: Dims,
        state: ClockState,
    ) -> Prediction {
        self.inner.predict_compute_in(device, op, dims, state)
    }
    fn observe_compute_in(
        &mut self,
        device: DeviceId,
        op: &Op,
        dims: Dims,
        state: ClockState,
        actual: Seconds,
    ) {
        self.push(device, op, dims, Some(state), actual);
        self.inner
            .observe_compute_in(device, op, dims, state, actual);
    }
    fn device_heat(&self, device: DeviceId, at: Seconds) -> Option<Heat> {
        self.inner.device_heat(device, at)
    }
    fn note_busy(&mut self, device: DeviceId, busy: Seconds, end: Seconds) {
        self.inner.note_busy(device, busy, end);
    }
    fn heat_params(&self) -> HeatParams {
        self.inner.heat_params()
    }
    fn heat_params_of(&self, device: DeviceId) -> HeatParams {
        self.inner.heat_params_of(device)
    }
    fn set_heat_params(&mut self, device: DeviceId, params: HeatParams) {
        self.inner.set_heat_params(device, params);
    }
    fn predict_move(
        &self,
        topo: &Topology,
        from: Location,
        to: Location,
        bytes: u64,
    ) -> Prediction {
        self.inner.predict_move(topo, from, to, bytes)
    }
    fn observe_move(
        &mut self,
        from: Location,
        to: Location,
        bytes: u64,
        predicted: Seconds,
        actual: Seconds,
    ) {
        self.inner.observe_move(from, to, bytes, predicted, actual);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapabilityExport {
    pub schema: String,
    /// Seconds since the Unix epoch when the export was built.
    pub produced_at_unix: f64,
    pub producer: Producer,
    pub node: NodeFacts,
    /// Join keys for ComputeMesh: the advertisement of this worker.
    pub computemesh: MeshJoin,
    pub devices: Vec<DeviceEntry>,
    pub calibration: Calibration,
    /// Fixed statements about what the numbers do and do not mean.
    pub validity: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Producer {
    pub name: String,
    pub version: String,
    /// Source revision, when the caller knows it.
    pub source_commit: Option<String>,
}

/// Machine facts. Deliberately no hostname or user name: ComputeMesh
/// already knows its worker's name, and the file may be shared.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeFacts {
    pub os: String,
    pub arch: String,
    pub logical_cpus: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshJoin {
    /// ComputeMesh `NodeInfo`/`GpuInfo` versions this mirrors.
    pub contract: String,
    pub tags: Vec<String>,
    pub gpus: Vec<GpuInfo>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceEntry {
    /// `DeviceInfo::stable_key`; the key used by the rest of this file.
    pub key: String,
    /// `GpuInfo.index` in the ComputeMesh index space; None for CPUs.
    pub computemesh_gpu_index: Option<u32>,
    pub backend: String,
    pub kind: String,
    pub name: String,
    pub vendor: String,
    pub driver: Option<String>,
    pub memory_bytes: u64,
    pub unified_memory: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Calibration {
    /// How the samples were taken (caller-supplied description of the passes).
    pub protocol: Vec<String>,
    pub wall_seconds: f64,
    pub compute: Vec<ComputeStat>,
    pub links: Vec<LinkStat>,
    pub sync: Vec<SyncStat>,
    pub failures: Vec<String>,
}

/// Raw-sample statistics for one (device, op, dims, clock state).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComputeStat {
    pub device: String,
    pub op: String,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    /// flops + bytes moved (the cost model's work feature).
    pub work: f64,
    /// `cold` | `cooling` | `warm` | `unlabelled`.
    pub state: String,
    pub samples: u32,
    pub median_s: f64,
    pub mean_s: f64,
    pub p10_s: f64,
    pub p90_s: f64,
    pub min_s: f64,
    pub max_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinkStat {
    pub device: String,
    /// `h2d` | `d2h` (host staging path of the runtime).
    pub direction: String,
    pub bandwidth_bytes_per_s: f64,
    pub latency_s: f64,
    /// False: a seeded prior, not a measurement (kept so it is visible).
    pub measured: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SyncStat {
    pub device: String,
    pub samples: u32,
    pub median_s: f64,
}

fn unix_now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    let i = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

/// Statistics of a non-empty sample (median of an even count = mean of the
/// two middle values; p10/p90 = nearest rank).
pub fn stats(v: &[f64]) -> (f64, f64, f64, f64, f64, f64) {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    let med = if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    };
    let mean = s.iter().sum::<f64>() / n as f64;
    (
        med,
        mean,
        quantile(&s, 0.1),
        quantile(&s, 0.9),
        s[0],
        s[n - 1],
    )
}

/// Validity statements always written into the export.
pub const VALIDITY: [&str; 6] = [
    "All values were measured on this machine by Constellation's calibration path; they are not vendor figures and not guarantees.",
    "Kernel times depend strongly on clock state: on Apple M4, cold and warm medians differed 1.1-6.4x. Use the state that matches the expected load.",
    "Timings are single-kernel times for Constellation's own kernels at the listed sizes; no other software, model or size is covered, and nothing is extrapolated.",
    "Link figures are the runtime's host staging path (pageable host memory through the backend's staging), not raw interconnect peaks.",
    "Which central estimate to schedule with (median, mean, trimmed mean) is unresolved; raw-sample statistics are given instead of one estimator's value.",
    "No pooled or unified memory across devices is implied; each device's memory is reported separately.",
];

/// Build the export from a calibrated runtime and the recorded observations.
pub fn build(
    rt: &Runtime,
    reports: &[CalibrationReport],
    observations: &[Observation],
    sync: &[(DeviceId, Seconds)],
    protocol: Vec<String>,
    source_commit: Option<String>,
) -> CapabilityExport {
    let topo = rt.topology();
    let adv = crate::advertise(&topo);
    let index: BTreeMap<DeviceId, u32> = advertise::index_space(&topo)
        .into_iter()
        .map(|e| (e.device, e.index))
        .collect();
    let key_of: BTreeMap<DeviceId, String> = topo
        .devices
        .iter()
        .map(|d| (d.id, d.info.stable_key()))
        .collect();
    let devices = topo
        .devices
        .iter()
        .map(|d| DeviceEntry {
            key: d.info.stable_key(),
            computemesh_gpu_index: index.get(&d.id).copied(),
            backend: d.info.backend.name().to_string(),
            kind: format!("{:?}", d.info.kind),
            name: d.info.name.clone(),
            vendor: d.info.vendor.clone(),
            driver: d.info.driver.clone(),
            memory_bytes: d.info.memory_bytes,
            unified_memory: d.info.unified_memory,
        })
        .collect();

    type Key = (String, &'static str, u32, u32, u32, &'static str);
    let mut groups: BTreeMap<Key, (f64, Vec<f64>)> = BTreeMap::new();
    for o in observations {
        let dev = key_of.get(&o.device).cloned().unwrap_or_default();
        let st = o.state.map(ClockState::name).unwrap_or("unlabelled");
        groups
            .entry((dev, o.op, o.dims.m, o.dims.n, o.dims.k, st))
            .or_insert((o.work, Vec::new()))
            .1
            .push(o.seconds);
    }
    let compute = groups
        .into_iter()
        .map(|((device, op, m, n, k, st), (work, v))| {
            let (median_s, mean_s, p10_s, p90_s, min_s, max_s) = stats(&v);
            ComputeStat {
                device,
                op: op.to_string(),
                m,
                n,
                k,
                work,
                state: st.to_string(),
                samples: v.len() as u32,
                median_s,
                mean_s,
                p10_s,
                p90_s,
                min_s,
                max_s,
            }
        })
        .collect();

    // Links: the LAST report that calibrated each device.
    let mut links: BTreeMap<(String, &'static str), LinkEstimate> = BTreeMap::new();
    let mut failures = Vec::new();
    let mut wall = 0.0;
    for r in reports {
        wall += r.wall_time;
        for d in &r.devices {
            let k = key_of.get(&d.device).cloned().unwrap_or_default();
            links.insert((k.clone(), "h2d"), d.h2d);
            links.insert((k, "d2h"), d.d2h);
        }
        for f in &r.failures {
            failures.push(format!(
                "{}: {}{}",
                key_of.get(&f.device).cloned().unwrap_or_default(),
                f.error,
                if f.quarantined { " (quarantined)" } else { "" }
            ));
        }
    }
    let links = links
        .into_iter()
        .map(|((device, dir), l)| LinkStat {
            device,
            direction: dir.to_string(),
            bandwidth_bytes_per_s: l.bandwidth,
            latency_s: l.latency,
            measured: l.measured,
        })
        .collect();

    let mut sync_groups: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (d, t) in sync {
        sync_groups
            .entry(key_of.get(d).cloned().unwrap_or_default())
            .or_default()
            .push(*t);
    }
    let sync = sync_groups
        .into_iter()
        .map(|(device, v)| SyncStat {
            device,
            samples: v.len() as u32,
            median_s: stats(&v).0,
        })
        .collect();

    CapabilityExport {
        schema: SCHEMA.to_string(),
        produced_at_unix: unix_now(),
        producer: Producer {
            name: "constellation".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            source_commit,
        },
        node: NodeFacts {
            os: std::env::consts::OS.into(),
            arch: std::env::consts::ARCH.into(),
            logical_cpus: std::thread::available_parallelism()
                .ok()
                .map(|n| n.get() as u32),
        },
        computemesh: MeshJoin {
            contract: "ComputeMesh NodeInfo.tags / GpuInfo 1.2-1.3 (read-only mirror)".into(),
            tags: adv.tags,
            gpus: adv.gpus,
        },
        devices,
        calibration: Calibration {
            protocol,
            wall_seconds: wall,
            compute,
            links,
            sync,
            failures,
        },
        validity: VALIDITY.iter().map(|s| s.to_string()).collect(),
    }
}
