//! Clock-state input to the cost model: per-state tables, labelling of
//! observations by device heat, snapshot persistence, and the scheduler
//! choosing a different device when the GPU is warm vs cold.

mod common;

use common::*;
use constellation_core::clock_state::{self, ClockState};
use constellation_core::cost::StateBlind;
use constellation_core::{
    CalibratedCostModel, CostModel, DeviceId, Dims, Graph, GraphBuilder, Op, OpKind, ScheduleMode,
    Scheduler, SchedulerConfig, Shape,
};

const GPU: DeviceId = DeviceId(0);
const CPU: DeviceId = DeviceId(1);
const N: u32 = 1 << 20;

fn vdims(n: u32) -> Dims {
    Dims { m: 1, n, k: 1 }
}

/// Relu times (seconds at N elements; 2x at 2N) per device and state.
fn model(gpu_cold: f64, gpu_warm: f64, cpu: f64) -> CalibratedCostModel {
    let mut m = CalibratedCostModel::seeded(&topo(2));
    for _ in 0..3 {
        for (n, k) in [(N, 1.0), (2 * N, 2.0)] {
            let d = vdims(n);
            m.observe_compute_in(GPU, &Op::Relu, d, ClockState::Cold, gpu_cold * k);
            m.observe_compute_in(GPU, &Op::Relu, d, ClockState::Warm, gpu_warm * k);
            for st in ClockState::ALL {
                m.observe_compute_in(CPU, &Op::Relu, d, st, cpu * k);
            }
        }
    }
    m
}

fn relu_chain(len: usize) -> Graph {
    let mut g = GraphBuilder::new();
    let mut x = g.input("x", Shape::vector(N)).unwrap();
    for _ in 0..len {
        x = g.relu(x).unwrap();
    }
    g.output(x).unwrap();
    g.build().unwrap()
}

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn per_state_tables_predict_their_own_state() {
    let m = model(0.050, 0.010, 0.020);
    let d = vdims(N);
    let cold = m
        .predict_compute_in(GPU, &Op::Relu, d, ClockState::Cold)
        .mean;
    let warm = m
        .predict_compute_in(GPU, &Op::Relu, d, ClockState::Warm)
        .mean;
    assert!(rel(cold, 0.050) < 1e-6, "cold {cold}");
    assert!(rel(warm, 0.010) < 1e-6, "warm {warm}");
    // The state-blind table pools both states: between them.
    let blind = m.predict_compute(GPU, &Op::Relu, d).mean;
    assert!(blind >= warm && blind <= cold, "blind {blind}");
    assert_eq!(m.state_buckets(GPU, OpKind::Relu, ClockState::Cold), 2);
}

#[test]
fn a_state_without_samples_falls_back_to_the_blind_model() {
    let mut m = CalibratedCostModel::seeded(&topo(2));
    for (n, t) in [(N, 0.010), (2 * N, 0.020)] {
        m.observe_compute_in(GPU, &Op::Relu, vdims(n), ClockState::Warm, t);
    }
    let d = vdims(N);
    assert_eq!(
        m.predict_compute_in(GPU, &Op::Relu, d, ClockState::Cold),
        m.predict_compute(GPU, &Op::Relu, d)
    );
}

#[test]
fn record_compute_labels_by_heat_at_launch_start() {
    let mut m = CalibratedCostModel::seeded(&topo(2));
    let (op, d) = (Op::Relu, vdims(N));
    // 500 ms busy ending at t = 10 s: warm (GPU threshold 300 ms).
    m.note_busy(GPU, 0.500, 10.0);
    // Starts 1 ms later: warm.
    m.record_compute(GPU, &op, d, 0.001, 10.002, true);
    assert_eq!(m.state_buckets(GPU, OpKind::Relu, ClockState::Warm), 1);
    // Starts ~1 s after the last busy interval: cold.
    m.record_compute(GPU, &op, d, 0.001, 11.0, true);
    assert_eq!(m.state_buckets(GPU, OpKind::Relu, ClockState::Cold), 1);
    // learn = false: busy time counts, nothing is learned.
    m.record_compute(GPU, &op, d, 0.400, 11.5, false);
    assert_eq!(m.samples(GPU, OpKind::Relu), 2);
    let hp = m.heat_params_of(GPU);
    assert_eq!(
        m.device_heat(GPU, 11.501).map(|h| h.state(&hp)),
        Some(ClockState::Warm)
    );
    // 30 ms later it has idled: Cooling, still above threshold.
    assert_eq!(
        m.device_heat(GPU, 11.53).map(|h| h.state(&hp)),
        Some(ClockState::Cooling)
    );
}

#[test]
fn state_tables_survive_a_snapshot_and_v3_still_loads() {
    let t = topo(2);
    let m = model(0.050, 0.010, 0.020);
    let snap = m.snapshot(&t);
    let back = CalibratedCostModel::from_snapshot(&snap, &t);
    let d = vdims(N);
    for st in ClockState::ALL {
        assert_eq!(
            back.predict_compute_in(GPU, &Op::Relu, d, st),
            m.predict_compute_in(GPU, &Op::Relu, d, st)
        );
    }
    let json = serde_json::to_string(&snap).unwrap();
    assert!(json.contains("state_tables"));
    // A v3 snapshot has no state tables: loads, state queries fall back.
    let mut v3 = snap.clone();
    v3.version = 3;
    v3.state_tables.clear();
    let old = CalibratedCostModel::from_snapshot(&v3, &t);
    assert_eq!(old.state_buckets(GPU, OpKind::Relu, ClockState::Warm), 0);
    assert_eq!(
        old.predict_compute_in(GPU, &Op::Relu, d, ClockState::Warm),
        old.predict_compute(GPU, &Op::Relu, d)
    );
}

#[test]
fn scheduler_places_on_the_device_that_is_faster_in_its_current_state() {
    let g = relu_chain(1);
    let t = topo(2);
    let devs = [GPU, CPU];
    // GPU: 50 ms idle-clock, 10 ms sustained; CPU: 20 ms either way.
    let mut m = model(0.050, 0.010, 0.020);
    let plan = |m: &dyn CostModel| {
        Scheduler::new(SchedulerConfig::default())
            .plan(&g, &t, m, &devs)
            .unwrap()
    };
    let cold = plan(&m);
    assert_eq!(cold.placements[0].device, CPU);
    // The GPU has just been busy for 50 ms (e.g. a decode loop).
    m.note_busy(GPU, 0.500, clock_state::now());
    let warm = plan(&m);
    assert_eq!(warm.placements[0].device, GPU);
    assert_eq!(warm.placements[0].clock, Some(ClockState::Warm));
    assert!(rel(warm.placements[0].predicted.mean, 0.010) < 1e-6);
    // State-blind: same placement and prediction whatever the heat.
    let blind = plan(&StateBlind(&m));
    assert_eq!(blind.placements[0].clock, None);
    let m0 = model(0.050, 0.010, 0.020);
    assert_eq!(
        plan(&StateBlind(&m0)).placements[0].device,
        blind.placements[0].device
    );
}

#[test]
fn a_long_plan_warms_its_device_in_simulation() {
    // 120 ms per cold relu: after 3 launches (360 ms busy >= 300 ms) the
    // simulated GPU is warm and later launches are predicted at 10 ms.
    let g = relu_chain(6);
    let t = topo(2);
    let m = model(0.120, 0.010, 0.020);
    let p = Scheduler::new(SchedulerConfig {
        mode: ScheduleMode::SingleDevice(GPU),
        ..Default::default()
    })
    .plan(&g, &t, &m, &[GPU, CPU])
    .unwrap();
    let mut by_order: Vec<_> = p.placements.clone();
    by_order.sort_by(|a, b| a.est_start.total_cmp(&b.est_start));
    let states: Vec<_> = by_order.iter().map(|x| x.clock).collect();
    let (c, w) = (Some(ClockState::Cold), Some(ClockState::Warm));
    assert_eq!(states, vec![c, c, c, w, w, w]);
    assert!(rel(by_order[0].predicted.mean, 0.120) < 1e-6);
    assert!(rel(by_order[5].predicted.mean, 0.010) < 1e-6);
}

#[test]
fn cooling_without_its_own_table_borrows_the_warm_one() {
    let m = model(0.050, 0.010, 0.020);
    let d = vdims(N);
    assert_eq!(
        m.predict_compute_in(GPU, &Op::Relu, d, ClockState::Cooling),
        m.predict_compute_in(GPU, &Op::Relu, d, ClockState::Warm)
    );
    let mut m = m;
    for (n, k) in [(N, 1.0), (2 * N, 2.0)] {
        m.observe_compute_in(GPU, &Op::Relu, vdims(n), ClockState::Cooling, 0.020 * k);
    }
    let c = m
        .predict_compute_in(GPU, &Op::Relu, d, ClockState::Cooling)
        .mean;
    assert!(rel(c, 0.020) < 1e-6, "{c}");
}

#[test]
fn heat_parameters_follow_the_device_kind() {
    use constellation_core::HeatParams;
    let m = CalibratedCostModel::seeded(&topo(2));
    assert_eq!(m.heat_params_of(GPU), HeatParams::gpu());
    assert_eq!(m.heat_params_of(CPU), HeatParams::cpu());
}
