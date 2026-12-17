//! Cost estimator: predicts compute and transfer time with uncertainty and
//! is judged on prediction error (never on device utilization — Phase 0
//! ruling). Calibrated per device per op from observed completions.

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
