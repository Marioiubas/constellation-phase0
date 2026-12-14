//! [`CalibratedCostModel`]: online least-squares fits per (device, op), per
//! device sync overhead and per (from, to) transfer link, plus prediction
//! error accounting. Persisted through [`CostSnapshot`], keyed by stable
//! device identity ([`crate::DeviceInfo::stable_key`]) rather than by the
//! process-local `DeviceId`.

use crate::cost::{CostModel, ErrorStat, Prediction, PredictionErrorReport, link_prediction};
use crate::device::DeviceInfo;
use crate::op::{Dims, Op, OpKind};
use crate::topology::{Location, Topology};
use crate::types::{DeviceId, DeviceKind, Seconds};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Online linear model per (device, op): t = a + b * w, where the work
/// feature w = flops + bytes_moved (seeded from device hints, refit by least
/// squares as observations arrive). Transfer links: t = a + b * bytes.
#[derive(Debug, Clone, Default)]
pub struct CalibratedCostModel {
    priors: BTreeMap<DeviceId, (f64, f64)>,
    fits: BTreeMap<(DeviceId, OpKind), LinearFit>,
    sync: BTreeMap<DeviceId, LinearFit>,
    links: BTreeMap<(Location, Location), LinearFit>,
    compute_errs: BTreeMap<(DeviceId, OpKind), ErrAcc>,
    link_errs: BTreeMap<(Location, Location), ErrAcc>,
}

/// Sufficient statistics of a 1-D least-squares fit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct LinearFit {
    n: f64,
    sx: f64,
    sy: f64,
    sxx: f64,
    sxy: f64,
    syy: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct ErrAcc {
    n: u32,
    abs: f64,
    signed: f64,
    max: f64,
}

impl ErrAcc {
    fn add(&mut self, pred: f64, actual: f64) {
        if actual <= 0.0 || !actual.is_finite() || !pred.is_finite() {
            return;
        }
        let rel = (pred - actual) / actual;
        self.n += 1;
        self.abs += rel.abs();
        self.signed += rel;
        self.max = self.max.max(rel.abs());
    }
    fn stat(&self) -> (u32, f64, f64, f64) {
        let n = self.n.max(1) as f64;
        (self.n, self.abs / n, self.signed / n, self.max)
    }
}

impl LinearFit {
    pub fn add(&mut self, x: f64, y: f64) {
        self.n += 1.0;
        self.sx += x;
        self.sy += y;
        self.sxx += x * x;
        self.sxy += x * y;
        self.syy += y * y;
    }
    pub fn count(&self) -> u32 {
        self.n as u32
    }
    /// (a, b, residual std) or None when there are no observations.
    pub fn solve(&self) -> Option<(f64, f64, f64)> {
        if self.n < 1.0 {
            return None;
        }
        let mean_y = self.sy / self.n;
        let var_x = self.sxx - self.sx * self.sx / self.n;
        let (a, b) = if self.n >= 2.0 && var_x > 1e-12 * self.sxx.max(1.0) {
            let b = ((self.sxy - self.sx * self.sy / self.n) / var_x).max(0.0);
            ((mean_y - b * self.sx / self.n).max(0.0), b)
        } else if self.sx > 0.0 {
            (0.0, self.sy / self.sx)
        } else {
            (mean_y, 0.0)
        };
        let rss = self.syy - 2.0 * a * self.sy - 2.0 * b * self.sxy
            + self.n * a * a
            + 2.0 * a * b * self.sx
            + b * b * self.sxx;
        let dof = (self.n - 2.0).max(1.0);
        Some((a, b, (rss.max(0.0) / dof).sqrt()))
    }
}

fn work(op: &Op, d: Dims) -> f64 {
    op.flops(d) + op.bytes_moved(d)
}

/// Serializable cost-model state keyed by stable device identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CostSnapshot {
    pub version: u32,
    pub compute: Vec<(String, OpKind, LinearFit)>,
    pub sync: Vec<(String, LinearFit)>,
    /// Endpoint keys: `"host"` or a device stable key.
    pub links: Vec<(String, String, LinearFit)>,
}

fn key_of(topo: &Topology, d: DeviceId) -> Option<String> {
    topo.device(d).map(|x| x.info.stable_key())
}

fn loc_key(topo: &Topology, l: Location) -> Option<String> {
    match l {
        Location::Host => Some("host".into()),
        Location::Device(d) => key_of(topo, d),
    }
}

impl CalibratedCostModel {
    pub fn new() -> CalibratedCostModel {
        CalibratedCostModel::default()
    }

    /// Seed the prior for a device from its capability hints.
    pub fn seed_device(&mut self, id: DeviceId, info: &DeviceInfo) {
        let gflops = if info.caps.peak_gflops_hint > 0.0 {
            info.caps.peak_gflops_hint
        } else {
            10.0
        };
        let bw = if info.caps.mem_bandwidth_gbs_hint > 0.0 {
            info.caps.mem_bandwidth_gbs_hint
        } else {
            10.0
        };
        let per_unit = 0.5 / (gflops * 1e9) + 0.5 / (bw * 1e9);
        let launch = match info.kind {
            DeviceKind::Cpu | DeviceKind::Virtual => 1e-6,
            _ => 10e-6,
        };
        self.priors.insert(id, (launch, per_unit));
    }

    /// Seed priors for every device of a topology.
    pub fn seeded(topo: &Topology) -> CalibratedCostModel {
        let mut m = CalibratedCostModel::new();
        for d in &topo.devices {
            m.seed_device(d.id, &d.info);
        }
        m
    }

    /// Number of observations behind the (device, op) fit.
    pub fn samples(&self, device: DeviceId, op: OpKind) -> u32 {
        self.fits.get(&(device, op)).map(|f| f.count()).unwrap_or(0)
    }

    /// Export fits keyed by stable device identity (errors not included).
    pub fn snapshot(&self, topo: &Topology) -> CostSnapshot {
        let mut s = CostSnapshot {
            version: 1,
            ..Default::default()
        };
        for (&(d, op), f) in &self.fits {
            if let Some(k) = key_of(topo, d) {
                s.compute.push((k, op, *f));
            }
        }
        for (&d, f) in &self.sync {
            if let Some(k) = key_of(topo, d) {
                s.sync.push((k, *f));
            }
        }
        for (&(a, b), f) in &self.links {
            if let (Some(ka), Some(kb)) = (loc_key(topo, a), loc_key(topo, b)) {
                s.links.push((ka, kb, *f));
            }
        }
        s
    }

    /// Rebuild from a snapshot for the devices of `topo` (priors seeded
    /// from `topo`; fits whose device is absent are dropped).
    pub fn from_snapshot(snap: &CostSnapshot, topo: &Topology) -> CalibratedCostModel {
        let mut m = CalibratedCostModel::seeded(topo);
        let by_key: BTreeMap<String, DeviceId> = topo
            .devices
            .iter()
            .map(|d| (d.info.stable_key(), d.id))
            .collect();
        let loc = |k: &str| -> Option<Location> {
            if k == "host" {
                Some(Location::Host)
            } else {
                by_key.get(k).map(|d| Location::Device(*d))
            }
        };
        for (k, op, f) in &snap.compute {
            if let Some(&d) = by_key.get(k) {
                m.fits.insert((d, *op), *f);
            }
        }
        for (k, f) in &snap.sync {
            if let Some(&d) = by_key.get(k) {
                m.sync.insert(d, *f);
            }
        }
        for (a, b, f) in &snap.links {
            if let (Some(a), Some(b)) = (loc(a), loc(b)) {
                m.links.insert((a, b), *f);
            }
        }
        m
    }
}

impl CostModel for CalibratedCostModel {
    fn predict_compute(&self, device: DeviceId, op: &Op, dims: Dims) -> Prediction {
        let w = work(op, dims);
        if let Some(f) = self.fits.get(&(device, op.kind()))
            && let Some((a, b, s)) = f.solve()
        {
            let mean = a + b * w;
            return Prediction {
                mean,
                std: s.max(0.05 * mean),
                samples: f.count(),
            };
        }
        let (a, b) = self.priors.get(&device).copied().unwrap_or((10e-6, 1e-10));
        let mean = a + b * w;
        Prediction {
            mean,
            std: mean,
            samples: 0,
        }
    }

    fn predict_transfer(
        &self,
        topo: &Topology,
        from: DeviceId,
        to: DeviceId,
        bytes: u64,
    ) -> Prediction {
        self.predict_move(topo, Location::Device(from), Location::Device(to), bytes)
    }

    fn predict_sync(&self, device: DeviceId) -> Prediction {
        match self
            .sync
            .get(&device)
            .and_then(|f| f.solve().map(|r| (r, f)))
        {
            Some(((a, _, s), f)) => Prediction {
                mean: a,
                std: s.max(0.1 * a),
                samples: f.count(),
            },
            None => Prediction {
                mean: 20e-6,
                std: 20e-6,
                samples: 0,
            },
        }
    }

    fn observe_compute(&mut self, device: DeviceId, op: &Op, dims: Dims, actual: Seconds) {
        if !valid_sample(actual) {
            return;
        }
        let pred = self.predict_compute(device, op, dims).mean;
        self.compute_errs
            .entry((device, op.kind()))
            .or_default()
            .add(pred, actual);
        self.fits
            .entry((device, op.kind()))
            .or_default()
            .add(work(op, dims), actual);
    }

    fn observe_transfer(
        &mut self,
        from: DeviceId,
        to: DeviceId,
        bytes: u64,
        predicted: Seconds,
        actual: Seconds,
    ) {
        self.observe_move(
            Location::Device(from),
            Location::Device(to),
            bytes,
            predicted,
            actual,
        );
    }

    fn observe_sync(&mut self, device: DeviceId, actual: Seconds) {
        if !valid_sample(actual) {
            return;
        }
        self.sync.entry(device).or_default().add(0.0, actual);
    }

    fn predict_move(
        &self,
        topo: &Topology,
        from: Location,
        to: Location,
        bytes: u64,
    ) -> Prediction {
        if from == to || bytes == 0 {
            return Prediction::exact(0.0);
        }
        if let Some(f) = self.links.get(&(from, to))
            && f.count() >= 2
            && let Some((a, b, s)) = f.solve()
        {
            let mean = a + b * bytes as f64;
            return Prediction {
                mean,
                std: s.max(0.05 * mean),
                samples: f.count(),
            };
        }
        link_prediction(topo, from, to, bytes)
    }

    fn observe_move(
        &mut self,
        from: Location,
        to: Location,
        bytes: u64,
        predicted: Seconds,
        actual: Seconds,
    ) {
        if from == to || bytes == 0 || !valid_sample(actual) {
            return;
        }
        self.link_errs
            .entry((from, to))
            .or_default()
            .add(predicted, actual);
        self.links
            .entry((from, to))
            .or_default()
            .add(bytes as f64, actual);
    }

    fn error_report(&self) -> PredictionErrorReport {
        let mut r = PredictionErrorReport::default();
        for (&(dev, op), e) in &self.compute_errs {
            let (count, mape, bias, max_abs_rel) = e.stat();
            r.compute.push(ErrorStat {
                device: Some(dev),
                op: Some(op),
                from: None,
                to: None,
                count,
                mape,
                bias,
                max_abs_rel,
            });
        }
        for (&(from, to), e) in &self.link_errs {
            let (count, mape, bias, max_abs_rel) = e.stat();
            r.transfer.push(ErrorStat {
                device: None,
                op: None,
                from: Some(from),
                to: Some(to),
                count,
                mape,
                bias,
                max_abs_rel,
            });
        }
        r
    }
}

/// A measured duration usable as a fit sample (finite, non-negative).
fn valid_sample(actual: Seconds) -> bool {
    actual.is_finite() && actual >= 0.0
}
