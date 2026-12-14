//! A4 on real hardware: the net-margin rule
//! LCB(T_saved - T_secondary - T_transfer - T_sync - T_redundant) > delta
//! DECLINES offload of a tiny transfer-dominated graph and ADMITS it for a
//! heavy two-branch graph, using costs measured by calibration on this
//! machine (never GPU utilisation).

use constellation_core::{
    CalibrationOptions, DecisionReason, OpKind, Plan, RunOptions, Runtime, RuntimeConfig,
};
use constellation_integration::*;

fn calibrated_with(
    devs: Vec<std::sync::Arc<dyn constellation_core::Device>>,
    opts: &CalibrationOptions,
) -> Runtime {
    let rt = Runtime::from_devices(devs, Vec::new(), RuntimeConfig::default()).unwrap();
    rt.calibrate(opts).unwrap();
    rt
}

fn calibrated(devs: Vec<std::sync::Arc<dyn constellation_core::Device>>) -> Runtime {
    calibrated_with(devs, &CalibrationOptions::quick())
}

/// Calibration that measures matmul around the size the heavy graph uses,
/// so the admission decision rests on measured (not extrapolated) costs
/// and the linear fit is not dominated by small-size misfit.
fn heavy_calibration() -> CalibrationOptions {
    CalibrationOptions {
        matrix_sizes: vec![128, 192, 256],
        repeats: 6,
        ..CalibrationOptions::quick()
    }
}

/// Held-out error above which a calibration is treated as disturbed (e.g.
/// the OS preempted a 2-thread virtual device mid-measurement): one outlier
/// inflates the fit's residual std, and with it the LCB's uncertainty.
const MAX_MATMUL_HOLDOUT_MAPE: f64 = 0.20;

/// Calibrate a fresh runtime over two identical CPU peers, retrying (with
/// a new runtime, so outliers are discarded) while the matmul fit of
/// either peer has a held-out error above [`MAX_MATMUL_HOLDOUT_MAPE`].
/// The admission assertion is then made against a calibration whose
/// prediction error was checked, never against a disturbed one.
fn calibrated_peers() -> Runtime {
    let mut last = 0.0;
    for attempt in 1..=4 {
        let rt = Runtime::from_devices(
            vec![virtual_cpu("peer-a", 1.0, 1), virtual_cpu("peer-b", 1.0, 2)],
            Vec::new(),
            RuntimeConfig::default(),
        )
        .unwrap();
        let rep = rt.calibrate(&heavy_calibration()).unwrap();
        last = rep
            .devices
            .iter()
            .flat_map(|d| d.ops.iter())
            .filter(|o| o.op == OpKind::Matmul)
            .map(|o| o.holdout_mape)
            .fold(0.0, f64::max);
        if last <= MAX_MATMUL_HOLDOUT_MAPE {
            return rt;
        }
        eprintln!("calibration attempt {attempt}: matmul held-out MAPE {last:.3}, recalibrating");
    }
    panic!("matmul calibration stayed noisy (held-out MAPE {last:.3}) after 4 attempts");
}

fn show(label: &str, p: &Plan) {
    let d = &p.decision;
    let c = &d.candidate;
    eprintln!(
        "{label}: admitted={} {:?} net_mean={:.1} us net_lcb={:.1} us threshold={:.1} us \
         (saved={:.1}+-{:.1} secondary={:.1}+-{:.1} transfer={:.1}+-{:.1} sync={:.1}+-{:.1} \
         redundant={:.1} us) used={:?}",
        d.admitted,
        d.reason,
        d.net_mean * 1e6,
        d.net_lcb * 1e6,
        d.threshold * 1e6,
        c.t_saved.mean * 1e6,
        c.t_saved.std * 1e6,
        c.t_secondary.mean * 1e6,
        c.t_secondary.std * 1e6,
        c.t_transfer.mean * 1e6,
        c.t_transfer.std * 1e6,
        c.t_sync.mean * 1e6,
        c.t_sync.std * 1e6,
        c.t_redundant.mean * 1e6,
        p.devices_used()
    );
}

fn check_declined(rt: &Runtime, label: &str) {
    let delta = rt.config().scheduler.policy.delta;
    let g = tiny(64);
    let inputs = inputs_for(&g);
    let r = rt.run_with(&g, &inputs, &RunOptions::default()).unwrap();
    let p = &r.report.plan;
    show(label, p);
    assert!(!p.decision.admitted);
    assert_eq!(p.decision.reason, DecisionReason::BelowDelta);
    assert!(p.decision.net_lcb <= delta, "declined but LCB > delta");
    assert!(
        p.decision.candidate.t_transfer.mean > 0.0,
        "transfers must be priced"
    );
    assert_eq!(
        p.devices_used().len(),
        1,
        "declined plan must stay on one device"
    );
    assert_matches_reference(&g, &inputs, &r.outputs);
}

#[test]
fn a4_tiny_offload_is_declined_metal_cpu() {
    let _serial = serial();
    let Some(m) = metal() else { return };
    let rt = calibrated(vec![m, cpu(), virtual_cpu("slow2x", 2.0, 1)]);
    check_declined(&rt, "metal+cpu+virtual tiny(64)");
}

#[test]
fn a4_tiny_offload_is_declined_cpu_only() {
    let _serial = serial();
    let rt = calibrated(vec![cpu(), virtual_cpu("peer", 1.0, 1)]);
    check_declined(&rt, "cpu+virtual tiny(64)");
}

#[test]
fn a4_heavy_offload_is_admitted_and_runs_correctly() {
    let _serial = serial();
    // Two identical CPU peers (same thread count, no throttling):
    // offloading one of two large matmul branches clearly pays, even after
    // pricing the transfers.
    let rt = calibrated_peers();
    let delta = rt.config().scheduler.policy.delta;
    let g = branchy(2, 256);
    let inputs = inputs_for(&g);
    let r = rt.run_with(&g, &inputs, &RunOptions::default()).unwrap();
    let p = &r.report.plan;
    show("peer+peer branchy(2,256)", p);
    assert!(p.decision.admitted, "heavy offload should be admitted");
    assert_eq!(p.decision.reason, DecisionReason::Admitted);
    assert!(p.decision.net_lcb > delta);
    assert!(p.decision.net_lcb > p.decision.threshold);
    assert!(p.is_heterogeneous());
    assert!(p.cross_device_transfers().count() >= 1);
    assert_matches_reference(&g, &inputs, &r.outputs);
}
