//! Cost estimator: predicts compute and transfer time with uncertainty and
//! is judged on prediction error (never on device utilization — Phase 0
//! ruling). Calibrated per device per op from observed completions.

use crate::clock_state::{ClockState, Heat};
use crate::op::{Dims, Op, OpKind};
use crate::topology::{Location, Topology};
use crate::types::{DeviceId, Seconds};
use serde::{Deserialize, Serialize};

pub use crate::calibrated::{CalibratedCostModel, CostSnapshot, LinearFit};

/// A prediction: mean and standard deviation (seconds), plus how many
/// observations back it (0 = prior only).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct Prediction {
    pub mean: Seconds,
    pub std: Seconds,
    pub samples: u32,
}

impl Prediction {
    pub fn exact(mean: Seconds) -> Prediction {
        Prediction {
            mean,
            std: 0.0,
            samples: u32::MAX,
        }
    }
    pub fn lcb(&self, z: f64) -> Seconds {
        self.mean - z * self.std
    }
    pub fn ucb(&self, z: f64) -> Seconds {
        self.mean + z * self.std
    }
    /// Sum with conservative (fully correlated) std: std(a+b) <= std a + std b.
    pub fn plus(self, o: Prediction) -> Prediction {
        Prediction {
            mean: self.mean + o.mean,
            std: self.std + o.std,
            samples: self.samples.min(o.samples),
        }
    }
}

/// Per (device, op) or per (from, to) link prediction-error summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErrorStat {
    /// Compute entries: the device. Transfer entries: `None`.
    pub device: Option<DeviceId>,
    /// `None` for transfers.
    pub op: Option<OpKind>,
    /// Transfer entries: link endpoints. Compute entries: `None`.
    #[serde(default)]
    pub from: Option<Location>,
    #[serde(default)]
    pub to: Option<Location>,
    /// Predictions made from a FITTED model ("warm"); `mape`, `bias` and
    /// `max_abs_rel` cover only these.
    pub count: u32,
    /// Mean absolute percentage error, |pred-actual|/actual (warm only).
    pub mape: f64,
    /// Mean signed relative error (pred-actual)/actual (bias, warm only).
    pub bias: f64,
    pub max_abs_rel: f64,
    /// Predictions made before any observation (device prior / seeded
    /// link), reported separately so they cannot swamp the fitted error.
    #[serde(default)]
    pub cold_count: u32,
    #[serde(default)]
    pub cold_mape: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct PredictionErrorReport {
    pub compute: Vec<ErrorStat>,
    pub transfer: Vec<ErrorStat>,
}

/// The cost-model contract used by the scheduler and executor.
pub trait CostModel: Send + Sync {
    fn predict_compute(&self, device: DeviceId, op: &Op, dims: Dims) -> Prediction;
    fn predict_transfer(
        &self,
        topo: &Topology,
        from: DeviceId,
        to: DeviceId,
        bytes: u64,
    ) -> Prediction;
    /// Fixed per-submission synchronization overhead on a device (fence,
    /// command-buffer commit/complete) — the `T_sync` term.
    fn predict_sync(&self, device: DeviceId) -> Prediction;
    fn observe_compute(&mut self, device: DeviceId, op: &Op, dims: Dims, actual: Seconds);
    fn observe_transfer(
        &mut self,
        from: DeviceId,
        to: DeviceId,
        bytes: u64,
        predicted: Seconds,
        actual: Seconds,
    );
    fn observe_sync(&mut self, device: DeviceId, actual: Seconds);
    fn error_report(&self) -> PredictionErrorReport;

    /// Prediction conditioned on the device's clock state. Default: the
    /// state-blind [`CostModel::predict_compute`].
    fn predict_compute_in(
        &self,
        device: DeviceId,
        op: &Op,
        dims: Dims,
        state: ClockState,
    ) -> Prediction {
        let _ = state;
        self.predict_compute(device, op, dims)
    }

    /// Observation labelled with the clock state it ran in. Default: the
    /// state-blind [`CostModel::observe_compute`].
    fn observe_compute_in(
        &mut self,
        device: DeviceId,
        op: &Op,
        dims: Dims,
        state: ClockState,
        actual: Seconds,
    ) {
        let _ = state;
        self.observe_compute(device, op, dims, actual);
    }

    /// The device's heat (see [`crate::clock_state`]) as of time `at` on
    /// the [`crate::clock_state::now`] clock, or `None` when this model does
    /// not track clock state (the scheduler then predicts state-blind).
    fn device_heat(&self, device: DeviceId, at: Seconds) -> Option<Heat> {
        let _ = (device, at);
        None
    }

    /// Record that `device` was busy for `busy` seconds ending at `end`
    /// (any work: kernels, calibration, heating). Default: ignored.
    fn note_busy(&mut self, device: DeviceId, busy: Seconds, end: Seconds) {
        let _ = (device, busy, end);
    }

    /// One completed launch: label it with the state the device was in when
    /// it started, learn from it when `learn`, and account its busy time.
    fn record_compute(
        &mut self,
        device: DeviceId,
        op: &Op,
        dims: Dims,
        actual: Seconds,
        end: Seconds,
        learn: bool,
    ) {
        if learn {
            match self.device_heat(device, end - actual) {
                Some(h) => {
                    let st = h.state(&self.heat_params_of(device));
                    self.observe_compute_in(device, op, dims, st, actual);
                }
                None => self.observe_compute(device, op, dims, actual),
            }
        }
        self.note_busy(device, actual, end);
    }

    /// Integrator parameters used by [`CostModel::device_heat`].
    fn heat_params(&self) -> crate::clock_state::HeatParams {
        crate::clock_state::HeatParams::default()
    }

    /// Integrator parameters for one device. Default: [`CostModel::heat_params`].
    fn heat_params_of(&self, device: DeviceId) -> crate::clock_state::HeatParams {
        let _ = device;
        self.heat_params()
    }

    /// Override one device's integrator parameters. Default: ignored.
    fn set_heat_params(&mut self, device: DeviceId, params: crate::clock_state::HeatParams) {
        let _ = (device, params);
    }

    /// Price ANY move, including host uploads/downloads. The scheduler and
    /// executor use ONLY this (never `Topology::upload_time` directly), so
    /// every leg carries uncertainty into the admission LCB. Default:
    /// device->device delegates to `predict_transfer`; host legs use the
    /// topology link with std = mean when unmeasured, 15% when measured.
    fn predict_move(
        &self,
        topo: &Topology,
        from: Location,
        to: Location,
        bytes: u64,
    ) -> Prediction {
        match (from, to) {
            (Location::Device(a), Location::Device(b)) => self.predict_transfer(topo, a, b, bytes),
            _ => link_prediction(topo, from, to, bytes),
        }
    }

    /// Record an observed move (any endpoints). Default: device->device
    /// delegates to `observe_transfer`; host legs are ignored.
    fn observe_move(
        &mut self,
        from: Location,
        to: Location,
        bytes: u64,
        predicted: Seconds,
        actual: Seconds,
    ) {
        if let (Location::Device(a), Location::Device(b)) = (from, to) {
            self.observe_transfer(a, b, bytes, predicted, actual);
        }
    }
}

/// Topology-only prediction for a move: std = mean when the link is a
/// seeded prior, 15% of mean when measured.
pub fn link_prediction(topo: &Topology, from: Location, to: Location, bytes: u64) -> Prediction {
    let link = topo.move_link(from, to);
    let mean = link.time(bytes);
    Prediction {
        mean,
        std: if link.measured { 0.15 * mean } else { mean },
        samples: u32::from(link.measured),
    }
}

/// Read-only view of a cost model with clock state hidden: plans made
/// through it predict state-blind (the pre-clock-state behaviour). Used to
/// compare placements with and without the state input. Observations are
/// dropped.
pub struct StateBlind<'a>(pub &'a dyn CostModel);

impl CostModel for StateBlind<'_> {
    fn predict_compute(&self, device: DeviceId, op: &Op, dims: Dims) -> Prediction {
        self.0.predict_compute(device, op, dims)
    }
    fn predict_transfer(
        &self,
        topo: &Topology,
        from: DeviceId,
        to: DeviceId,
        bytes: u64,
    ) -> Prediction {
        self.0.predict_transfer(topo, from, to, bytes)
    }
    fn predict_sync(&self, device: DeviceId) -> Prediction {
        self.0.predict_sync(device)
    }
    fn predict_move(
        &self,
        topo: &Topology,
        from: Location,
        to: Location,
        bytes: u64,
    ) -> Prediction {
        self.0.predict_move(topo, from, to, bytes)
    }
    fn observe_compute(&mut self, _: DeviceId, _: &Op, _: Dims, _: Seconds) {}
    fn observe_transfer(&mut self, _: DeviceId, _: DeviceId, _: u64, _: Seconds, _: Seconds) {}
    fn observe_sync(&mut self, _: DeviceId, _: Seconds) {}
    fn error_report(&self) -> PredictionErrorReport {
        self.0.error_report()
    }
}
