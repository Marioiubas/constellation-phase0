//! Cost-model fit and error-accounting properties (calibration work):
//! relative-error weighted fits, warm/cold error split, snapshot versioning.

use constellation_core::calibrated::{LinearFit, SNAPSHOT_VERSION};
use constellation_core::device::DeviceInfo;
use constellation_core::topology::Topology;
use constellation_core::types::{BackendKind, DeviceId, DeviceKind};
use constellation_core::{CalibratedCostModel, CostModel, Dims, Op, OpKind};

fn rel_err(pred: f64, actual: f64) -> f64 {
    ((pred - actual) / actual).abs()
}

#[test]
fn relative_fit_recovers_exact_line_over_wide_range() {
    let (a, b) = (10e-6, 1e-10);
    let mut f = LinearFit::default();
    for x in [1e3, 1e4, 1e5, 1e6, 1e7] {
        f.add_rel(x, a + b * x);
    }
    let (fa, fb, s) = f.solve().unwrap();
    assert!(rel_err(fa, a) < 1e-6, "a={fa}");
    assert!(rel_err(fb, b) < 1e-6, "b={fb}");
    assert!(s < 1e-6, "residual {s}");
    assert!(f.is_relative());
}

#[test]
fn relative_fit_bounds_small_size_error_better_than_absolute() {
    // Launch-dominated plateau, then bandwidth-bound: not a single line.
    let pts: Vec<(f64, f64)> = [1e3, 1e4, 1e5, 1e6, 1e7]
        .iter()
        .map(|&x| (x, (20e-6f64).max(1e-11 * x) + 1e-6))
        .collect();
    let (mut rel, mut abs) = (LinearFit::default(), LinearFit::default());
    for &(x, y) in &pts {
        rel.add_rel(x, y);
        abs.add(x, y);
    }
    let worst = |f: &LinearFit| {
        let (a, b, _) = f.solve().unwrap();
        pts.iter()
            .map(|&(x, y)| rel_err(a + b * x, y))
            .fold(0.0, f64::max)
    };
    let (wr, wa) = (worst(&rel), worst(&abs));
    assert!(
        wr < wa,
        "relative worst {wr} should beat absolute worst {wa}"
    );
    assert!(wr < 1.0, "relative fit worst-case error {wr}");
}

#[test]
fn relative_fit_std_is_a_fraction_of_the_mean() {
    // +-10% multiplicative noise around a line.
    let mut f = LinearFit::default();
    for (i, x) in [1e3, 1e4, 1e5, 1e6, 1e7, 2e3, 2e4, 2e5, 2e6, 2e7]
        .iter()
        .enumerate()
    {
        let noise = if i % 2 == 0 { 1.1 } else { 0.9 };
        f.add_rel(*x, (5e-6 + 2e-10 * x) * noise);
    }
    let (_, _, s) = f.solve().unwrap();
    assert!((0.03..0.25).contains(&s), "relative residual std {s}");
}

#[test]
fn a_fit_keeps_one_weighting() {
    let mut f = LinearFit::default();
    f.add_rel(1.0, 1.0);
    f.add(2.0, 2.0); // ignored: fit is relative
    assert_eq!(f.count(), 1);
    let mut g = LinearFit::default();
    g.add(1.0, 1.0);
    g.add_rel(2.0, 2.0); // ignored: fit is unit-weight
    assert_eq!(g.count(), 1);
    assert!(!g.is_relative());
}

#[test]
fn prior_predictions_are_reported_separately_from_fitted_ones() {
    let mut m = CalibratedCostModel::new();
    let dev = DeviceId(0);
    // Truth far from the default prior, exactly linear in the work feature.
    let truth = |n: u32| 1e-3 + 1e-8 * f64::from(n);
    let sizes = [1u32 << 10, 1 << 14, 1 << 18, 1 << 20, 1 << 12];
    for &n in &sizes {
        m.observe_compute(dev, &Op::Add, Dims { m: 1, n, k: 1 }, truth(n));
    }
    let rep = m.error_report();
    let e = rep
        .compute
        .iter()
        .find(|e| e.op == Some(OpKind::Add))
        .unwrap();
    assert_eq!(e.cold_count, 1, "only the first prediction is prior-based");
    assert_eq!(e.count, sizes.len() as u32 - 1);
    // Once fitted, a prediction inside the observed range is accurate.
    let p = m.predict_compute(
        dev,
        &Op::Add,
        Dims {
            m: 1,
            n: 1 << 16,
            k: 1,
        },
    );
    assert!(p.samples > 0);
    assert!(rel_err(p.mean, truth(1 << 16)) < 0.05, "pred {}", p.mean);
    // std scales with the mean (relative fit), floored at 5%.
    assert!(p.std >= 0.05 * p.mean * 0.999);
}

#[test]
fn snapshot_round_trips_and_old_versions_are_dropped() {
    let info = DeviceInfo::new(BackendKind::Cpu, DeviceKind::Cpu, "t", "test", 0);
    let topo = Topology::seeded("h", &[(DeviceId(0), info)]);
    let mut m = CalibratedCostModel::seeded(&topo);
    for n in [1u32 << 10, 1 << 16, 1 << 20] {
        m.observe_compute(
            DeviceId(0),
            &Op::Relu,
            Dims { m: 1, n, k: 1 },
            1e-5 + 1e-9 * f64::from(n),
        );
    }
    let snap = m.snapshot(&topo);
    assert_eq!(snap.version, SNAPSHOT_VERSION);
    let back = CalibratedCostModel::from_snapshot(&snap, &topo);
    assert_eq!(back.samples(DeviceId(0), OpKind::Relu), 3);
    let mut old = snap.clone();
    old.version = 1;
    let dropped = CalibratedCostModel::from_snapshot(&old, &topo);
    assert_eq!(dropped.samples(DeviceId(0), OpKind::Relu), 0);
}

mod size_table {
    use constellation_core::size_table::SizeTable;

    fn rel_err(p: f64, a: f64) -> f64 {
        ((p - a) / a).abs()
    }

    #[test]
    fn empty_and_single_bucket() {
        let mut t = SizeTable::default();
        assert!(t.predict(1e6, None).is_none());
        t.add(1e6, 2e-3);
        assert!(rel_err(t.predict(1e6, None).unwrap().0, 2e-3) < 1e-9);
        // A different size cannot be answered from one bucket.
        assert!(t.predict(1e3, None).is_none());
    }

    #[test]
    fn interpolates_linearly_inside_range() {
        let mut t = SizeTable::default();
        t.add(1e3, 1e-5);
        t.add(1e6, 1e-2);
        let (m, _) = t.predict(5.005e5, None).unwrap();
        assert!(rel_err(m, 0.5e-2 + 0.5e-5) < 1e-6, "mean {m}");
    }

    #[test]
    fn clamps_below_and_extends_above() {
        let mut t = SizeTable::default();
        t.add(1e4, 20e-6); // launch floor
        t.add(1e6, 1e-3);
        assert!(rel_err(t.predict(10.0, None).unwrap().0, 20e-6) < 1e-9);
        // Above: linear continuation with the supplied slope.
        let (m, _) = t.predict(2e6, Some(1e-9)).unwrap();
        assert!(rel_err(m, 1e-3 + 1e-9 * 1e6) < 1e-6, "mean {m}");
        // Without a slope: proportional.
        let (m, _) = t.predict(2e6, None).unwrap();
        assert!(rel_err(m, 2e-3) < 1e-6, "mean {m}");
    }

    #[test]
    fn trimmed_mean_resists_outlier_spikes() {
        let mut t = SizeTable::default();
        for i in 0..10 {
            t.add(1e6, if i == 3 { 4e-3 } else { 1e-3 });
        }
        let (m, sd) = t.predict(1e6, None).unwrap();
        assert!(rel_err(m, 1e-3) < 1e-9, "trimmed mean {m}");
        assert!(sd < 1e-9, "spread {sd}");
    }

    #[test]
    fn bimodal_samples_give_the_expected_time_and_a_wide_spread() {
        // Idle-CPU matmul on M4: either ~2 ms or ~8 ms. 6 slow, 4 fast:
        // the median says 8 ms; the expected time is 5.6 ms.
        let mut t = SizeTable::default();
        for i in 0..10 {
            t.add(1e6, if i % 5 < 2 { 2e-3 } else { 8e-3 });
        }
        let (m, sd) = t.predict(1e6, None).unwrap();
        assert!((4.5e-3..7e-3).contains(&m), "mean {m}");
        assert!(sd > 0.3, "spread {sd}");
    }

    #[test]
    fn spread_reflects_multiplicative_noise() {
        let mut t = SizeTable::default();
        for i in 0..20 {
            t.add(1e6, if i % 2 == 0 { 1.2e-3 } else { 0.8e-3 });
        }
        let (_, sd) = t.predict(1e6, None).unwrap();
        assert!((0.1..0.5).contains(&sd), "relative spread {sd}");
    }

    #[test]
    fn ignores_invalid_samples_and_bounds_history() {
        let mut t = SizeTable::default();
        t.add(0.0, 1.0);
        t.add(1.0, -1.0);
        t.add(f64::NAN, 1.0);
        assert!(t.is_empty());
        for i in 0..1000 {
            t.add(1e6, if i < 900 { 9e-3 } else { 1e-3 });
        }
        // Only the most recent KEEP samples count: the old regime is gone.
        assert!(rel_err(t.predict(1e6, None).unwrap().0, 1e-3) < 1e-9);
    }
}

#[test]
fn a_zero_duration_sample_does_not_take_over_a_relative_fit() {
    // A coarse clock can report 0 s. Relative error to 0 is undefined, and
    // weighting it like a 1 ns sample outweighed all real ones by 10^6.
    let (a, b) = (5e-6, 1e-9);
    let mut f = LinearFit::default();
    f.add_rel(1e3, 0.0);
    for x in [1e3, 1e4, 1e5, 1e6] {
        f.add_rel(x, a + b * x);
    }
    f.add_rel(1e4, 0.0);
    let (fa, fb, _) = f.solve().unwrap();
    assert!(rel_err(fa, a) < 1e-6, "a={fa}");
    assert!(rel_err(fb, b) < 1e-6, "b={fb}");
    assert_eq!(f.count(), 4);
    assert!(f.is_relative());
}
