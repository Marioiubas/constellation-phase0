//! Calibration: microbenchmarks that fit the cost model per device per op
//! and measure host<->device link bandwidth/latency into the topology.
//! Calibration quality is reported as prediction error on a held-out
//! repetition, not as utilization.

use crate::cost::CostModel;
use crate::error::Result;
use crate::op::OpKind;
use crate::registry::DeviceSlot;
use crate::topology::{LinkEstimate, Topology};
use crate::types::{DeviceId, Seconds};
use serde::{Deserialize, Serialize};

#[path = "calibrate_run.rs"]
mod imp;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationOptions {
    /// Element counts for elementwise/reduction ops.
    pub sizes: Vec<u32>,
    /// Square matmul / softmax edge sizes.
    pub matrix_sizes: Vec<u32>,
    /// Timed repetitions per (op, size) after one warm-up.
    pub repeats: u32,
    /// Byte sizes for link measurement.
    pub transfer_sizes: Vec<u64>,
    /// Restrict to these ops (all when empty).
    pub ops: Vec<OpKind>,
    /// Sustained-load calibration: before each (op, size) batch, keep the
    /// device busy for this many ms (see [`heat`]) so the batch is timed
    /// at sustained clocks. 0 = off (times reflect whatever state the
    /// device is in). Apple GPUs measured up to 4.7x slower for short
    /// kernels after ~0.5 s idle than under sustained load.
    #[serde(default)]
    pub heat_ms: u32,
    /// Sleep this many ms before EACH timed sample: alone, so short kernels
    /// are measured at idle clocks; after `heat_ms`, to measure a heated
    /// device that has briefly idled (`Cooling`). Every sample is
    /// labelled with the clock state the device was in (see
    /// [`crate::clock_state`]) and feeds that state's table, whatever these
    /// options say. 0 = off.
    #[serde(default)]
    pub cold_gap_ms: u32,
}

impl Default for CalibrationOptions {
    fn default() -> Self {
        CalibrationOptions {
            sizes: vec![1 << 10, 1 << 14, 1 << 18, 1 << 20],
            matrix_sizes: vec![32, 128, 256],
            repeats: 3,
            transfer_sizes: vec![4 << 10, 256 << 10, 4 << 20, 16 << 20],
            ops: Vec::new(),
            heat_ms: 0,
            cold_gap_ms: 0,
        }
    }
}

impl CalibrationOptions {
    /// Small/fast settings for unit tests.
    pub fn quick() -> CalibrationOptions {
        CalibrationOptions {
            sizes: vec![1 << 10, 1 << 16],
            matrix_sizes: vec![16, 64],
            repeats: 2,
            transfer_sizes: vec![4 << 10, 1 << 20],
            ops: Vec::new(),
            heat_ms: 0,
            cold_gap_ms: 0,
        }
    }
}

/// Keep `dev` busy for at least `dur` with back-to-back 512^3 matmuls, so
/// that what is timed next runs at sustained clocks rather than idle ones.
/// Returns the number of launches. A device without matmul is left alone.
pub fn heat(dev: &dyn crate::device::Device, dur: std::time::Duration) -> Result<u32> {
    imp::heat(dev, dur).map(|(n, _)| n)
}

/// Run [`heat`] on several devices AT THE SAME TIME (one thread each);
/// returns (device, launches, busy seconds, end time on the
/// [`crate::clock_state::now`] clock) for the caller to account.
pub fn heat_concurrently(
    slots: &[&DeviceSlot],
    dur: std::time::Duration,
) -> Result<Vec<(DeviceId, u32, Seconds, Seconds)>> {
    std::thread::scope(|s| {
        let hs: Vec<_> = slots
            .iter()
            .map(|slot| {
                s.spawn(move || {
                    imp::heat(slot.device.as_ref(), dur)
                        .map(|(n, busy)| (slot.id, n, busy, crate::clock_state::now()))
                })
            })
            .collect();
        hs.into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| crate::error::Error::Internal("heat thread panicked".into()))?
            })
            .collect()
    })
}

/// [`heat`] a registered device and account the busy time in `cost`, so
/// the cost model's clock state (see [`crate::clock_state`]) sees it.
pub fn heat_device(
    slot: &DeviceSlot,
    cost: &mut dyn CostModel,
    dur: std::time::Duration,
) -> Result<u32> {
    let (n, busy) = imp::heat(slot.device.as_ref(), dur)?;
    if n > 0 {
        cost.note_busy(slot.id, busy, crate::clock_state::now());
    }
    Ok(n)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpCalibration {
    pub op: OpKind,
    pub samples: u32,
    /// Mean observed seconds at the largest calibrated size.
    pub largest_mean: Seconds,
    /// Held-out mean absolute percentage error of the fitted model.
    pub holdout_mape: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceCalibration {
    pub device: DeviceId,
    pub ops: Vec<OpCalibration>,
    pub h2d: LinkEstimate,
    pub d2h: LinkEstimate,
    pub sync: Seconds,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CalibrationReport {
    pub devices: Vec<DeviceCalibration>,
    pub wall_time: Seconds,
    /// Devices whose calibration failed (the others are still calibrated).
    #[serde(default)]
    pub failures: Vec<CalibrationFailure>,
}

/// One device whose calibration failed. `quarantined` is true when the
/// error was a device fault (timeout / device error) and the runtime
/// quarantined the device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationFailure {
    pub device: DeviceId,
    pub error: String,
    pub quarantined: bool,
}

/// Calibrate one device: run every supported op at the configured sizes,
/// feed `cost.observe_compute`, measure h2d/d2h and write the measured
/// links into `topo` (marking them `measured`), and the sync overhead
/// (empty-ish submission round trip) via `observe_sync`.
pub fn calibrate_device(
    slot: &DeviceSlot,
    topo: &mut Topology,
    cost: &mut dyn CostModel,
    opts: &CalibrationOptions,
) -> Result<DeviceCalibration> {
    imp::calibrate_device(slot, topo, cost, opts)
}
