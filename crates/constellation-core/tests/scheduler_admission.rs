//! Scheduler: HEFT, baseline, net-margin admission (A4), identity,
//! hysteresis, ForceHeterogeneous and dispatch-order rules.

mod common;

use common::*;
use constellation_core::admission::DecisionReason;
use constellation_core::cost::CalibratedCostModel;
use constellation_core::testing::FixedCostModel;
use constellation_core::{
    AdmissionPolicy, DeviceId, Graph, NodeId, Plan, ScheduleMode, Scheduler, SchedulerConfig,
};
use std::collections::BTreeMap;

fn devs(n: u32) -> Vec<DeviceId> {
    (0..n).map(DeviceId).collect()
}

fn assert_topological(g: &Graph, p: &Plan) {
    assert_eq!(p.dispatch_order.len(), g.nodes.len());
    let pos: BTreeMap<NodeId, usize> = p
        .dispatch_order
        .iter()
        .enumerate()
        .map(|(i, n)| (*n, i))
        .collect();
    for n in &g.nodes {
        for pred in g.predecessors(n.id) {
            assert!(pos[&pred] < pos[&n.id], "{pred} must precede {}", n.id);
        }
    }
}

#[test]
fn a4_tiny_graph_is_declined_below_delta() {
    let g = two_branch_tiny(16);
    let t = topo(2);
    let cost = FixedCostModel::default();
    let mut s = Scheduler::new(SchedulerConfig::default());
    let p = s.plan(&g, &t, &cost, &devs(2)).unwrap();
    assert!(!p.decision.admitted);
    assert_eq!(p.decision.reason, DecisionReason::BelowDelta);
    assert!(p.decision.net_lcb <= AdmissionPolicy::default().delta);
    assert!(
        !p.is_heterogeneous(),
        "declined plan falls back to baseline"
    );
    assert!(!s.is_admitted(g.fingerprint(), &devs(2)));
    // The forced split of the same graph shows why: the extra cross-device
    // move costs more than the parallelism saves.
    let mut f = Scheduler::new(SchedulerConfig {
        mode: ScheduleMode::ForceHeterogeneous,
        ..Default::default()
    });
    let fp = f.plan(&g, &t, &cost, &devs(2)).unwrap();
    assert!(fp.is_heterogeneous());
    let c = fp.decision.candidate;
    assert!(c.net_mean() < 0.0, "{c:?}");
    assert!(fp.makespan.mean > p.makespan.mean);
    assert!(fp.cross_device_transfers().count() >= 1);
    assert!(c.net_lcb(AdmissionPolicy::default().z) <= AdmissionPolicy::default().delta);
}

#[test]
fn a4_heavy_two_branch_graph_is_admitted() {
    let g = two_branch_matmul(256);
    let t = topo(2);
    let cost = FixedCostModel::default();
    let mut s = Scheduler::new(SchedulerConfig::default());
    let p = s.plan(&g, &t, &cost, &devs(2)).unwrap();
    assert!(p.decision.admitted, "{:?}", p.decision);
    assert_eq!(p.decision.reason, DecisionReason::Admitted);
    assert!(p.decision.net_lcb > p.decision.threshold);
    assert!(p.is_heterogeneous());
    assert!(p.cross_device_transfers().count() >= 1);
    assert!(p.makespan.mean < p.baseline.makespan.mean);
    assert_topological(&g, &p);
    assert!(s.is_admitted(g.fingerprint(), &[DeviceId(1), DeviceId(0)]));
    // Hysteresis is keyed by the device set: a different set starts fresh.
    assert!(!s.is_admitted(g.fingerprint(), &devs(3)));
}

#[test]
fn net_margin_identity_holds_exactly() {
    for (g, cost) in [
        (two_branch_matmul(128), FixedCostModel::default()),
        (two_branch_tiny(64), FixedCostModel::default()),
        (
            branches(5, 4096),
            FixedCostModel::default().with_device(DeviceId(1), 3e-9),
        ),
    ] {
        let t = topo(3);
        let pol = AdmissionPolicy::default();
        let hetero = Scheduler::heft(&g, &t, &cost, &devs(3), &BTreeMap::new(), &pol).unwrap();
        for d in devs(3) {
            let base = Scheduler::plan_single(&g, &t, &cost, d).unwrap();
            let c = Scheduler::offload_candidate(&g, &hetero, &base, &cost);
            let want = base.makespan.mean - hetero.makespan.mean;
            assert!(
                (c.net_mean() - want).abs() <= 1e-12,
                "net {} vs {want}",
                c.net_mean()
            );
            assert!(c.t_sync.mean >= -1e-12, "sync term is non-negative");
        }
    }
}

#[test]
fn single_device_plan_prices_uploads_and_downloads() {
    let g = two_branch_tiny(1024);
    let t = topo(1);
    let cost = FixedCostModel::default();
    let p = Scheduler::plan_single(&g, &t, &cost, DeviceId(0)).unwrap();
    assert!(!p.is_heterogeneous());
    let uploads = p
        .transfers
        .iter()
        .filter(|x| x.from == constellation_core::Location::Host);
    assert_eq!(uploads.count(), 2);
    assert_eq!(p.decision.reason, DecisionReason::SingleDevice);
    assert_eq!(p.baseline.device, DeviceId(0));
    assert_eq!(p.baseline.makespan, p.makespan);
    // Chain: upload -> 3 nodes (serial on one queue) -> download.
    let sum: f64 = p
        .placements
        .iter()
        .map(|x| x.est_finish - x.est_start)
        .sum::<f64>();
    assert!(p.makespan.mean > sum);
    assert!(p.makespan.std > 0.0);
    assert_topological(&g, &p);
}

#[test]
fn auto_with_one_device_is_single_device() {
    let g = two_branch_matmul(64);
    let t = topo(2);
    let cost = FixedCostModel::default();
    let mut s = Scheduler::new(SchedulerConfig {
        exclude: vec![DeviceId(1)],
        ..Default::default()
    });
    let p = s.plan(&g, &t, &cost, &devs(2)).unwrap();
    assert_eq!(p.devices_used(), vec![DeviceId(0)]);
    assert_eq!(p.decision.reason, DecisionReason::SingleDevice);
}

#[test]
fn uncalibrated_priors_always_decline() {
    let g = two_branch_matmul(256);
    let t = topo(2);
    let cost = CalibratedCostModel::seeded(&t);
    let mut s = Scheduler::new(SchedulerConfig::default());
    let p = s.plan(&g, &t, &cost, &devs(2)).unwrap();
    assert!(!p.decision.admitted, "std = mean priors must decline");
}

#[test]
fn force_heterogeneous_uses_two_devices_even_when_unprofitable() {
    for g in [two_branch_tiny(8), branches(1, 8)] {
        let t = topo(2);
        let cost = FixedCostModel::default();
        let mut s = Scheduler::new(SchedulerConfig {
            mode: ScheduleMode::ForceHeterogeneous,
            ..Default::default()
        });
        let p = s.plan(&g, &t, &cost, &devs(2)).unwrap();
        assert!(p.is_heterogeneous(), "{:?}", p.devices_used());
        assert_eq!(p.decision.reason, DecisionReason::Forced);
        assert!(p.cross_device_transfers().count() >= 1);
        assert_topological(&g, &p);
    }
}

#[test]
fn force_heterogeneous_with_one_device_reports_single_device() {
    let g = two_branch_tiny(8);
    let t = topo(1);
    let cost = FixedCostModel::default();
    let mut s = Scheduler::new(SchedulerConfig {
        mode: ScheduleMode::ForceHeterogeneous,
        ..Default::default()
    });
    let p = s.plan(&g, &t, &cost, &devs(1)).unwrap();
    assert_eq!(p.decision.reason, DecisionReason::SingleDevice);
}

#[test]
fn pins_are_honoured_and_validated() {
    let g = branches(3, 1024);
    let t = topo(3);
    let cost = FixedCostModel::default();
    let mut pins = BTreeMap::new();
    pins.insert(NodeId(0), DeviceId(2));
    pins.insert(NodeId(3), DeviceId(1));
    let mut s = Scheduler::new(SchedulerConfig {
        pinned: pins.clone(),
        ..Default::default()
    });
    let p = s.plan(&g, &t, &cost, &devs(3)).unwrap();
    assert_eq!(p.device_of(NodeId(0)), DeviceId(2));
    assert_eq!(p.device_of(NodeId(3)), DeviceId(1));
    assert_eq!(p.decision.reason, DecisionReason::Forced);
    // Pin to an unusable device is an error, not a silent move.
    pins.insert(NodeId(1), DeviceId(9));
    let mut s = Scheduler::new(SchedulerConfig {
        pinned: pins,
        ..Default::default()
    });
    assert!(s.plan(&g, &t, &cost, &devs(3)).is_err());
}

#[test]
fn heft_prefers_the_faster_device_for_serial_work() {
    // A chain gains nothing from splitting: HEFT keeps it on the fast device.
    let mut b = constellation_core::GraphBuilder::new();
    let x = b
        .input("x", constellation_core::Shape::vector(1 << 16))
        .unwrap();
    let mut t = x;
    for _ in 0..4 {
        t = b.relu(t).unwrap();
    }
    b.output(t).unwrap();
    let g = b.build().unwrap();
    let topo = topo(2);
    let cost = FixedCostModel::default()
        .with_device(DeviceId(0), 4e-9)
        .with_device(DeviceId(1), 1e-9);
    let p = Scheduler::heft(
        &g,
        &topo,
        &cost,
        &devs(2),
        &BTreeMap::new(),
        &AdmissionPolicy::default(),
    )
    .unwrap();
    assert_eq!(p.devices_used(), vec![DeviceId(1)]);
    assert_eq!(p.baseline.device, DeviceId(1));
}

#[test]
fn hysteresis_needs_enter_margin_to_admit() {
    let pol = AdmissionPolicy::default();
    let g = two_branch_matmul(256);
    let t = topo(2);
    let cost = FixedCostModel::default();
    let hetero = Scheduler::heft(&g, &t, &cost, &devs(2), &BTreeMap::new(), &pol).unwrap();
    let base = Scheduler::plan_single(&g, &t, &cost, DeviceId(0)).unwrap();
    let c = Scheduler::offload_candidate(&g, &hetero, &base, &cost);
    let d_new = pol.evaluate(&c, false);
    let d_old = pol.evaluate(&c, true);
    assert!(d_new.threshold > d_old.threshold);
    assert!(d_new.admitted && d_old.admitted);
}

#[test]
fn non_finite_lower_bound_never_admits() {
    use constellation_core::{OffloadCandidate, Prediction};
    let policy = AdmissionPolicy::default();
    for bad in [f64::NAN, f64::INFINITY] {
        let c = OffloadCandidate {
            t_saved: Prediction {
                mean: bad,
                std: 0.0,
                samples: 1,
            },
            ..Default::default()
        };
        for prev in [false, true] {
            let d = policy.evaluate(&c, prev);
            assert!(!d.admitted, "{bad} admitted: {d:?}");
            assert_eq!(d.reason, DecisionReason::BelowDelta);
        }
    }
}

#[test]
fn non_finite_or_negative_samples_do_not_poison_the_fit() {
    use constellation_core::{CostModel, Dims, Op};
    let mut m = CalibratedCostModel::new();
    let d = Dims {
        m: 1,
        n: 1024,
        k: 1,
    };
    for _ in 0..4 {
        m.observe_compute(DeviceId(0), &Op::Add, d, 1e-4);
    }
    m.observe_compute(DeviceId(0), &Op::Add, d, f64::NAN);
    m.observe_compute(DeviceId(0), &Op::Add, d, f64::INFINITY);
    m.observe_compute(DeviceId(0), &Op::Add, d, -1.0);
    m.observe_sync(DeviceId(0), f64::NAN);
    let p = m.predict_compute(DeviceId(0), &Op::Add, d);
    assert!(p.mean.is_finite() && p.std.is_finite(), "{p:?}");
}

#[test]
fn reset_hysteresis_forgets_previous_admissions() {
    let g = two_branch_matmul(256);
    let t = topo(2);
    let cost = FixedCostModel::default();
    let mut s = Scheduler::new(SchedulerConfig::default());
    let p = s.plan(&g, &t, &cost, &devs(2)).unwrap();
    assert!(p.decision.admitted);
    assert!(s.is_admitted(g.fingerprint(), &devs(2)));
    s.reset_hysteresis();
    assert!(!s.is_admitted(g.fingerprint(), &devs(2)));
    // The next decision is a fresh one: it must clear the entry margin.
    let p = s.plan(&g, &t, &cost, &devs(2)).unwrap();
    assert_eq!(
        p.decision.threshold,
        AdmissionPolicy::default().delta + AdmissionPolicy::default().enter_margin
    );
}
