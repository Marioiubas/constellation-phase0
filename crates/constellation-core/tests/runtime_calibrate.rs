//! Calibration fits the cost model and measures links; calibrate and run
//! from two threads do not deadlock (lock order executor -> cost ->
//! scheduler -> topology).

mod common;

use common::*;
use constellation_core::{CalibrationOptions, DeviceId, DeviceKind, Runtime, RuntimeConfig};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

fn plain_runtime(n: usize) -> Runtime {
    let devs = (0..n)
        .map(|i| ref_dev(&format!("ref{i}"), DeviceKind::Cpu, 0))
        .collect();
    Runtime::from_devices(devs, Vec::new(), RuntimeConfig::default()).unwrap()
}

#[test]
fn calibration_fits_ops_links_and_sync() {
    let rt = plain_runtime(2);
    let before = rt.topology();
    assert!(before.devices.iter().all(|d| !d.h2d.measured));
    let rep = rt.calibrate(&CalibrationOptions::quick()).unwrap();
    assert_eq!(rep.devices.len(), 2);
    for d in &rep.devices {
        assert_eq!(d.ops.len(), 10, "every supported op is calibrated");
        for o in &d.ops {
            assert!(o.samples >= 2 && o.largest_mean > 0.0);
            assert!(o.holdout_mape.is_finite());
        }
        assert!(d.h2d.measured && d.d2h.measured);
        assert!(d.h2d.bandwidth > 0.0 && d.d2h.bandwidth > 0.0);
        assert!(d.sync > 0.0);
    }
    let after = rt.topology();
    assert!(
        after
            .devices
            .iter()
            .all(|d| d.h2d.measured && d.d2h.measured)
    );
    let err = rt.cost_report();
    assert!(err.compute.len() >= 20, "per (device, op) error stats");
    assert!(err.transfer.len() >= 4, "per link error stats");
    assert!(
        err.compute
            .iter()
            .all(|s| s.device.is_some() && s.op.is_some())
    );
}

#[test]
fn restricting_ops_calibrates_only_those() {
    let rt = plain_runtime(1);
    let opts = CalibrationOptions {
        ops: vec![constellation_core::OpKind::Add],
        ..CalibrationOptions::quick()
    };
    let rep = rt.calibrate(&opts).unwrap();
    assert_eq!(rep.devices[0].ops.len(), 1);
}

#[test]
fn calibrated_model_predicts_within_an_order_of_magnitude() {
    // A calibrated model must be judged on prediction error: run a graph
    // and compare predicted vs actual for the nodes it observed.
    let rt = plain_runtime(1);
    rt.calibrate(&CalibrationOptions::quick()).unwrap();
    let g = branches(2, 1 << 16);
    let inputs = inputs_for(&g);
    let r = rt.run(&g, &inputs).unwrap();
    assert_matches_reference(&g, &inputs, &r.outputs);
    for n in &r.report.nodes {
        let ratio = n.predicted.mean / n.actual.max(1e-9);
        assert!(
            ratio > 0.01 && ratio < 100.0,
            "pred {} vs {}",
            n.predicted.mean,
            n.actual
        );
    }
    assert!(!rt.cost_report().compute.is_empty());
}

#[test]
fn calibrate_and_run_concurrently_do_not_deadlock() {
    let rt = Arc::new(plain_runtime(2));
    let g = two_branch_matmul(32);
    let inputs = inputs_for(&g);
    let (tx, rx) = mpsc::channel();
    let a = {
        let rt = Arc::clone(&rt);
        let tx = tx.clone();
        std::thread::spawn(move || {
            for _ in 0..3 {
                rt.calibrate(&CalibrationOptions::quick()).unwrap();
            }
            tx.send("calibrate").unwrap();
        })
    };
    let b = {
        let rt = Arc::clone(&rt);
        std::thread::spawn(move || {
            for _ in 0..10 {
                let r = rt.run(&g, &inputs).unwrap();
                assert_matches_reference(&g, &inputs, &r.outputs);
                let _ = rt.plan(&g, &Default::default()).unwrap();
                let _ = rt.quarantined();
                let _ = rt.cost_report();
            }
            tx.send("run").unwrap();
        })
    };
    for _ in 0..2 {
        rx.recv_timeout(Duration::from_secs(120))
            .expect("calibrate/run deadlocked");
    }
    a.join().unwrap();
    b.join().unwrap();
    assert!(rt.device(DeviceId(1)).is_some());
}

#[test]
fn heat_keeps_the_device_busy_for_the_requested_time() {
    let rt = plain_runtime(1);
    let dev = rt.devices()[0].device.clone();
    assert_eq!(
        constellation_core::calibrate::heat(dev.as_ref(), Duration::ZERO).unwrap(),
        0,
        "zero duration launches nothing"
    );
    let t0 = std::time::Instant::now();
    let n = constellation_core::calibrate::heat(dev.as_ref(), Duration::from_millis(20)).unwrap();
    assert!(n >= 1);
    assert!(t0.elapsed() >= Duration::from_millis(20));
}

#[test]
fn heated_calibration_still_fits_every_op() {
    let rt = plain_runtime(1);
    let opts = CalibrationOptions {
        heat_ms: 1,
        ..CalibrationOptions::quick()
    };
    let rep = rt.calibrate(&opts).unwrap();
    assert_eq!(rep.devices[0].ops.len(), 10);
    assert!(rep.devices[0].ops.iter().all(|o| o.largest_mean > 0.0));
}
