//! [`CalibratedCostModel`]: online least-squares fits per (device, op), per
//! device sync overhead and per (from, to) transfer link, plus prediction
//! error accounting. Persisted through [`CostSnapshot`], keyed by stable
//! device identity ([`crate::DeviceInfo::stable_key`]) rather than by the
//! process-local `DeviceId`.

use crate::clock_state::{ClockState, Heat, HeatParams};
use crate::cost::{CostModel, ErrorStat, Prediction, PredictionErrorReport, link_prediction};
use crate::device::DeviceInfo;
use crate::op::{Dims, Op, OpKind};
use crate::size_table::SizeTable;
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
    /// Per-size measured tables (preferred inside their measured range).
    tables: BTreeMap<(DeviceId, OpKind), SizeTable>,
    /// Per-size tables per clock state (samples labelled by the state the
    /// device was in when the launch started; see [`crate::clock_state`]).
    state_tables: BTreeMap<(DeviceId, OpKind, ClockState), SizeTable>,
    /// Per-device heat, on the [`crate::clock_state::now`] clock. Not
    /// persisted: a reloaded model starts with every device cold.
    heat: BTreeMap<DeviceId, Heat>,
    /// Per-device integrator parameters (by device kind when seeded).
    heat_params: BTreeMap<DeviceId, HeatParams>,
    sync: BTreeMap<DeviceId, LinearFit>,
    links: BTreeMap<(Location, Location), LinearFit>,
    compute_errs: BTreeMap<(DeviceId, OpKind), ErrPair>,
    link_errs: BTreeMap<(Location, Location), ErrPair>,
}

/// Sufficient statistics of a 1-D weighted least-squares fit.
///
/// Two weightings are used:
/// * [`LinearFit::add`]: unit weight (absolute-error fit; used for sync).
/// * [`LinearFit::add_rel`]: weight 1/y^2, i.e. the fit minimises squared
///   RELATIVE error. Compute and link fits use this: their samples span
///   ~1000x in duration, and an absolute fit lets the largest samples set
///   the slope while launch-dominated small samples end up 100%+ off.
///
/// A fit is either all-unit or all-relative (`relative` is fixed by the
/// first sample); [`LinearFit::solve`] then returns the residual std in
/// seconds (unit) or as a fraction of the mean (relative).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct LinearFit {
    /// Number of samples.
    n: f64,
    /// Weighted sums: sum w, w*x, w*y, w*x^2, w*x*y, w*y^2. (`sw` absent
    /// in a v1 snapshot deserialises to 0: that fit is then unusable and
    /// the device prior is used until recalibrated.)
    #[serde(default)]
    sw: f64,
    sx: f64,
    sy: f64,
    sxx: f64,
    sxy: f64,
    syy: f64,
    #[serde(default)]
    relative: bool,
}

/// Floor for a relative-weight denominator (1 ns): keeps the weight 1/y^2 of
/// an extremely short sample bounded.
const REL_FLOOR: f64 = 1e-9;

impl LinearFit {
    fn add_w(&mut self, x: f64, y: f64, w: f64) {
        self.n += 1.0;
        self.sw += w;
        self.sx += w * x;
        self.sy += w * y;
        self.sxx += w * x * x;
        self.sxy += w * x * y;
        self.syy += w * y * y;
    }
    /// Unit-weight sample (absolute-error fit).
    pub fn add(&mut self, x: f64, y: f64) {
        if self.n == 0.0 {
            self.relative = false;
        }
        if !self.relative {
            self.add_w(x, y, 1.0);
        }
    }
    /// Relative-error sample: weight 1/y^2. Ignored if this fit already
    /// holds unit-weight samples. A zero duration (a coarse clock) is also
    /// ignored: relative error to 0 is undefined, and any weight large enough
    /// to stand in for it would outweigh every real sample.
    pub fn add_rel(&mut self, x: f64, y: f64) {
        if y <= 0.0 {
            return;
        }
        if self.n == 0.0 {
            self.relative = true;
        }
        if self.relative {
            let d = y.max(REL_FLOOR);
            self.add_w(x, y, 1.0 / (d * d));
        }
    }
    pub fn count(&self) -> u32 {
        self.n as u32
    }
    pub fn is_relative(&self) -> bool {
        self.relative
    }
    /// (a, b, residual std) or None when there are no observations. The
    /// std is in seconds for a unit-weight fit and a fraction of the mean
    /// for a relative fit. a and b are clamped non-negative.
    pub fn solve(&self) -> Option<(f64, f64, f64)> {
        if self.n < 1.0 || self.sw <= 0.0 {
            return None;
        }
        let w = self.sw;
        let mean_y = self.sy / w;
        let var_x = self.sxx - self.sx * self.sx / w;
        let (a, b) = if self.n >= 2.0 && var_x > 1e-12 * self.sxx.max(f64::MIN_POSITIVE) {
            let b = ((self.sxy - self.sx * self.sy / w) / var_x).max(0.0);
            ((mean_y - b * self.sx / w).max(0.0), b)
        } else if self.sx > 0.0 {
            (0.0, self.sy / self.sx)
        } else {
            (mean_y, 0.0)
        };
        let rss = self.syy - 2.0 * a * self.sy - 2.0 * b * self.sxy
            + w * a * a
            + 2.0 * a * b * self.sx
            + b * b * self.sxx;
        let dof = (self.n - 2.0).max(1.0);
        // Weighted RSS normalised to a per-sample variance: for unit
        // weights sw == n; for relative weights this is the relative
        // residual variance.
        let var = rss.max(0.0) / dof * if self.relative { 1.0 } else { self.n / w };
        Some((a, b, var.sqrt()))
    }
    /// Residual std at a predicted mean, in seconds.
    fn std_at(&self, s: f64, mean: f64) -> f64 {
        if self.relative { s * mean } else { s }
    }
}

/// Prediction errors split by what the prediction came from: `warm` =
/// a fitted model (what admission decisions use once calibrated), `cold` =
/// the device prior / seeded link (no observations yet). Mixing the two
/// made the reported MAPE dominated by a handful of uncalibrated guesses.
#[derive(Debug, Clone, Copy, Default)]
struct ErrPair {
    warm: ErrAcc,
    cold: ErrAcc,
}

impl ErrPair {
    fn add(&mut self, warm: bool, pred: f64, actual: f64) {
        if warm {
            self.warm.add(pred, actual)
        } else {
            self.cold.add(pred, actual)
        }
    }
    fn stat(
        &self,
        device: Option<DeviceId>,
        op: Option<OpKind>,
        from: Option<Location>,
        to: Option<Location>,
    ) -> ErrorStat {
        let (count, mape, bias, max_abs_rel) = self.warm.stat();
        let (cold_count, cold_mape, _, _) = self.cold.stat();
        ErrorStat {
            device,
            op,
            from,
            to,
            count,
            mape,
            bias,
            max_abs_rel,
            cold_count,
            cold_mape,
        }
    }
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

fn work(op: &Op, d: Dims) -> f64 {
    op.flops(d) + op.bytes_moved(d)
}

/// Current [`CostSnapshot`] format. v2: fits carry weights (relative-error
/// compute/link fits). v3: adds per-size tables. v4: adds per-clock-state
/// tables. Older snapshots load what they have; v1 is dropped (recalibrate).
pub const SNAPSHOT_VERSION: u32 = 4;

/// Serializable cost-model state keyed by stable device identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CostSnapshot {
    pub version: u32,
    pub compute: Vec<(String, OpKind, LinearFit)>,
    pub sync: Vec<(String, LinearFit)>,
    /// Endpoint keys: `"host"` or a device stable key.
    pub links: Vec<(String, String, LinearFit)>,
    /// Per-size compute tables (v3+).
    #[serde(default)]
    pub tables: Vec<(String, OpKind, SizeTable)>,
    /// Per-clock-state compute tables (v4+).
    #[serde(default)]
    pub state_tables: Vec<(String, OpKind, ClockState, SizeTable)>,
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
        self.heat_params.insert(id, HeatParams::for_kind(info.kind));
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

    /// Size buckets measured in the (device, op, state) table.
    pub fn state_buckets(&self, device: DeviceId, op: OpKind, state: ClockState) -> usize {
        self.state_tables
            .get(&(device, op, state))
            .map_or(0, SizeTable::len)
    }

    fn learn(
        &mut self,
        device: DeviceId,
        op: &Op,
        dims: Dims,
        state: Option<ClockState>,
        actual: Seconds,
    ) {
        if !valid_sample(actual) {
            return;
        }
        let p = match state {
            Some(st) => self.predict_compute_in(device, op, dims, st),
            None => self.predict_compute(device, op, dims),
        };
        self.compute_errs
            .entry((device, op.kind()))
            .or_default()
            .add(p.samples > 0, p.mean, actual);
        let w = work(op, dims);
        self.fits
            .entry((device, op.kind()))
            .or_default()
            .add_rel(w, actual);
        self.tables
            .entry((device, op.kind()))
            .or_default()
            .add(w, actual);
        if let Some(st) = state {
            self.state_tables
                .entry((device, op.kind(), st))
                .or_default()
                .add(w, actual);
        }
    }

    /// Export fits keyed by stable device identity (errors not included).
    pub fn snapshot(&self, topo: &Topology) -> CostSnapshot {
        let mut s = CostSnapshot {
            version: SNAPSHOT_VERSION,
            ..Default::default()
        };
        for (&(d, op), f) in &self.fits {
            if let Some(k) = key_of(topo, d) {
                s.compute.push((k, op, *f));
            }
        }
        for (&(d, op), t) in &self.tables {
            if let Some(k) = key_of(topo, d) {
                s.tables.push((k, op, t.clone()));
            }
        }
        for (&(d, op, st), t) in &self.state_tables {
            if let Some(k) = key_of(topo, d) {
                s.state_tables.push((k, op, st, t.clone()));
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
        if !(2..=SNAPSHOT_VERSION).contains(&snap.version) {
            return m;
        }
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
        for (k, op, t) in &snap.tables {
            if let Some(&d) = by_key.get(k) {
                m.tables.insert((d, *op), t.clone());
            }
        }
        for (k, op, st, t) in &snap.state_tables {
            if let Some(&d) = by_key.get(k) {
                m.state_tables.insert((d, *op, *st), t.clone());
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
            // Per-size table first (captures launch floor and cache
            // transitions); the global line extends it above its range.
            if let Some(t) = self.tables.get(&(device, op.kind()))
                && let Some((mean, rel_sd)) = t.predict(w, Some(b))
            {
                return Prediction {
                    mean,
                    std: (rel_sd * mean).max(0.05 * mean),
                    samples: f.count(),
                };
            }
            let mean = a + b * w;
            return Prediction {
                mean,
                std: f.std_at(s, mean).max(0.05 * mean),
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
        self.learn(device, op, dims, None, actual);
    }

    fn predict_compute_in(
        &self,
        device: DeviceId,
        op: &Op,
        dims: Dims,
        state: ClockState,
    ) -> Prediction {
        // The state's own table inside (and, with the global slope, above)
        // its measured range; else the state-blind model.
        // Then the state's fallback (Cooling -> Warm). A state table answers
        // only inside its own measured range: a sparse state table must not
        // clamp or extrapolate when the pooled model has the data.
        let mut st = Some(state);
        while let Some(cur) = st {
            if let Some(f) = self.fits.get(&(device, op.kind()))
                && let Some((_, b, _)) = f.solve()
                && let Some(t) = self.state_tables.get(&(device, op.kind(), cur))
                && t.covers(work(op, dims))
                && let Some((mean, rel_sd)) = t.predict(work(op, dims), Some(b))
            {
                return Prediction {
                    mean,
                    std: (rel_sd * mean).max(0.05 * mean),
                    samples: f.count(),
                };
            }
            st = cur.fallback();
        }
        self.predict_compute(device, op, dims)
    }

    fn observe_compute_in(
        &mut self,
        device: DeviceId,
        op: &Op,
        dims: Dims,
        state: ClockState,
        actual: Seconds,
    ) {
        self.learn(device, op, dims, Some(state), actual);
    }

    fn device_heat(&self, device: DeviceId, at: Seconds) -> Option<Heat> {
        let h = self.heat.get(&device).copied().unwrap_or_default();
        Some(h.idle_until(at, &self.heat_params_of(device)))
    }

    fn heat_params_of(&self, device: DeviceId) -> HeatParams {
        self.heat_params.get(&device).copied().unwrap_or_default()
    }

    fn set_heat_params(&mut self, device: DeviceId, params: HeatParams) {
        self.heat_params.insert(device, params);
    }

    fn note_busy(&mut self, device: DeviceId, busy: Seconds, end: Seconds) {
        if !(busy.is_finite() && end.is_finite()) {
            return;
        }
        let hp = self.heat_params.get(&device).copied().unwrap_or_default();
        let e = self.heat.entry(device).or_default();
        *e = e.busy(busy, end, &hp);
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
                std: f.std_at(s, mean).max(0.05 * mean),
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
        // Warm iff predict_move would have used the fitted link.
        let warm = self.links.get(&(from, to)).is_some_and(|f| f.count() >= 2);
        self.link_errs
            .entry((from, to))
            .or_default()
            .add(warm, predicted, actual);
        self.links
            .entry((from, to))
            .or_default()
            .add_rel(bytes as f64, actual);
    }

    fn error_report(&self) -> PredictionErrorReport {
        let mut r = PredictionErrorReport::default();
        for (&(dev, op), e) in &self.compute_errs {
            r.compute.push(e.stat(Some(dev), Some(op), None, None));
        }
        for (&(from, to), e) in &self.link_errs {
            r.transfer.push(e.stat(None, None, Some(from), Some(to)));
        }
        r
    }
}

/// A measured duration usable as a fit sample (finite, non-negative).
fn valid_sample(actual: Seconds) -> bool {
    actual.is_finite() && actual >= 0.0
}
