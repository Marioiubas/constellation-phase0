//! Capability export: recording cost model, statistics, export contents.

use constellation_computemesh::capability::{RecordingCostModel, SCHEMA, build, stats};
use constellation_core::testing::RefDevice;
use constellation_core::{
    BackendStatus, CalibratedCostModel, CalibrationOptions, ClockState, CostModel, DeviceId,
    DeviceKind, Dims, Op, Runtime, RuntimeConfig,
};
use std::time::Duration;

#[test]
fn stats_are_exact_on_small_samples() {
    let (med, mean, p10, p90, lo, hi) = stats(&[4.0, 1.0, 3.0, 2.0]);
    assert_eq!(med, 2.5);
    assert_eq!(mean, 2.5);
    assert_eq!((lo, hi), (1.0, 4.0));
    assert_eq!(p10, 1.0);
    assert_eq!(p90, 4.0);
    let (med, ..) = stats(&[7.0]);
    assert_eq!(med, 7.0);
}

#[test]
fn recorder_records_labelled_samples_and_still_trains_the_inner_model() {
    let mut rec = RecordingCostModel::new(Box::new(CalibratedCostModel::new()));
    let log = rec.log();
    let d = Dims {
        m: 1,
        n: 1 << 16,
        k: 1,
    };
    for _ in 0..5 {
        rec.observe_compute_in(DeviceId(0), &Op::Add, d, ClockState::Warm, 1e-4);
    }
    rec.observe_compute(DeviceId(0), &Op::Add, d, 2e-4);
    rec.observe_compute(DeviceId(0), &Op::Add, d, f64::NAN); // ignored by the log
    let l = log.lock().unwrap();
    assert_eq!(l.len(), 6);
    assert_eq!(
        l.iter()
            .filter(|o| o.state == Some(ClockState::Warm))
            .count(),
        5
    );
    assert_eq!(l.iter().filter(|o| o.state.is_none()).count(), 1);
    assert!(l.iter().all(|o| o.op == "add" && o.work > 0.0));
    drop(l);
    let p = rec.predict_compute(DeviceId(0), &Op::Add, d);
    assert!(
        p.mean > 0.0 && p.mean.is_finite(),
        "inner model was not trained"
    );
}

fn runtime(host: &str) -> Runtime {
    let devs = vec![
        RefDevice::new("fast", DeviceKind::Cpu, Duration::ZERO).arc(),
        RefDevice::new("slow", DeviceKind::Virtual, Duration::from_millis(1)).arc(),
    ];
    let status: Vec<BackendStatus> = Vec::new();
    let cfg = RuntimeConfig {
        host_name: Some(host.into()),
        ..RuntimeConfig::default()
    };
    Runtime::from_devices(devs, status, cfg).unwrap()
}

#[test]
fn export_covers_every_device_and_sample_and_leaks_no_host_name() {
    let rt = runtime("SECRET-HOST-NAME");
    let rec = RecordingCostModel::new(Box::new(CalibratedCostModel::new()));
    let (log, sync) = (rec.log(), rec.sync_log());
    rt.set_cost_model(Box::new(rec));
    let report = rt.calibrate(&CalibrationOptions::quick()).unwrap();
    let obs = log.lock().unwrap().clone();
    let sy = sync.lock().unwrap().clone();
    assert!(!obs.is_empty());
    let e = build(&rt, &[report], &obs, &sy, vec!["test".into()], None);

    assert_eq!(e.schema, SCHEMA);
    assert_eq!(e.devices.len(), 2);
    // No GPUs: nothing is in the ComputeMesh GPU index space.
    assert!(e.devices.iter().all(|d| d.computemesh_gpu_index.is_none()));
    assert!(e.computemesh.gpus.is_empty());
    // Every recorded sample is accounted for exactly once.
    let counted: u32 = e.calibration.compute.iter().map(|c| c.samples).sum();
    assert_eq!(counted as usize, obs.len());
    for c in &e.calibration.compute {
        assert!(c.min_s <= c.p10_s && c.p10_s <= c.median_s && c.median_s <= c.p90_s);
        assert!(c.p90_s <= c.max_s && c.min_s <= c.mean_s && c.mean_s <= c.max_s);
    }
    // Both devices have both link directions, each marked measured.
    assert_eq!(e.calibration.links.len(), 4);
    assert!(e.calibration.links.iter().all(|l| l.measured));
    assert!(!e.validity.is_empty());

    let json = serde_json::to_string(&e).unwrap();
    assert!(!json.contains("SECRET-HOST-NAME"), "host name leaked");
    let back: constellation_computemesh::capability::CapabilityExport =
        serde_json::from_str(&json).unwrap();
    assert_eq!(back, e);
}
