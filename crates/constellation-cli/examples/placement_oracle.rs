//! Is the "best placement" that pass 6 compared against really the best?
//!
//! Pass 6 (`admission_probe`) took the fastest of at most four placements:
//! all-GPU, all-CPU and the two planners' choices. This probe runs EVERY
//! placement of small graphs (2^nodes on two devices). Protocol, statistics
//! and decision rules: `results_runtime/placement_oracle_m4/PROTOCOL.md`;
//! evaluator: `python/experiments/placement_oracle_eval.py`.
//!
//! * Stage 1 times every placement R1 times and only SELECTS: `full` = the
//!   lowest median of all placements, `restricted` = the lowest median among
//!   what pass 6 would have compared.
//! * Stage 2 times the selected placements again, R2 times. Results use
//!   stage 2 only: the minimum of many noisy medians is biased low, so
//!   judging a placement by the samples that selected it would overstate it.
//! * `full` is timed twice per stage-2 rep (arms `sel` and `dup`), as a
//!   same-against-same control.
//! * The cost model is frozen after calibration. Otherwise running every
//!   placement would teach the planner what this probe is testing.
//!
//! cargo run --release -p constellation-cli --example placement_oracle > raw.jsonl
//! Env: R1 (3), R2 (10), COLD_MS (300), HEAT_MS (500), COLD_REPEATS (9),
//! GRAPHS (comma list, default all), SEED (1). A placement is written as a
//! bit mask: bit i set = node i on the GPU.

use constellation_core::clock_state::{ClockState, Heat, HeatParams, now};
use constellation_core::cost::PredictionErrorReport;
use constellation_core::reference::{allclose, run_graph, test_data};
use constellation_core::topology::Location;
use constellation_core::{
    BackendKind, CalibratedCostModel, CalibrationOptions, CostModel, DeviceId, Dims, Graph,
    GraphBuilder, HostTensors, NodeId, Op, Plan, Prediction, Result, RunOptions, Runtime,
    RuntimeConfig, Shape, Topology,
};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

fn env(k: &str, d: u64) -> u64 {
    std::env::var(k)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(d)
}

/// The production cost model, except that it stops learning once `frozen`.
/// Clock-state tracking (`note_busy`) carries on: it is an input, not learning.
struct Freezable {
    inner: CalibratedCostModel,
    frozen: Arc<AtomicBool>,
}

impl Freezable {
    fn learning(&self) -> bool {
        !self.frozen.load(Ordering::Relaxed)
    }
}

impl CostModel for Freezable {
    fn predict_compute(&self, d: DeviceId, op: &Op, dims: Dims) -> Prediction {
        self.inner.predict_compute(d, op, dims)
    }
    fn predict_compute_in(&self, d: DeviceId, op: &Op, dims: Dims, s: ClockState) -> Prediction {
        self.inner.predict_compute_in(d, op, dims, s)
    }
    fn predict_transfer(&self, t: &Topology, a: DeviceId, b: DeviceId, bytes: u64) -> Prediction {
        self.inner.predict_transfer(t, a, b, bytes)
    }
    fn predict_move(&self, t: &Topology, a: Location, b: Location, bytes: u64) -> Prediction {
        self.inner.predict_move(t, a, b, bytes)
    }
    fn predict_sync(&self, d: DeviceId) -> Prediction {
        self.inner.predict_sync(d)
    }
    fn observe_compute(&mut self, d: DeviceId, op: &Op, dims: Dims, actual: f64) {
        if self.learning() {
            self.inner.observe_compute(d, op, dims, actual);
        }
    }
    fn observe_compute_in(&mut self, d: DeviceId, op: &Op, dims: Dims, s: ClockState, actual: f64) {
        if self.learning() {
            self.inner.observe_compute_in(d, op, dims, s, actual);
        }
    }
    fn observe_transfer(&mut self, a: DeviceId, b: DeviceId, bytes: u64, pred: f64, actual: f64) {
        if self.learning() {
            self.inner.observe_transfer(a, b, bytes, pred, actual);
        }
    }
    fn observe_move(&mut self, a: Location, b: Location, bytes: u64, pred: f64, actual: f64) {
        if self.learning() {
            self.inner.observe_move(a, b, bytes, pred, actual);
        }
    }
    fn observe_sync(&mut self, d: DeviceId, actual: f64) {
        if self.learning() {
            self.inner.observe_sync(d, actual);
        }
    }
    fn device_heat(&self, d: DeviceId, at: f64) -> Option<Heat> {
        self.inner.device_heat(d, at)
    }
    fn note_busy(&mut self, d: DeviceId, busy: f64, end: f64) {
        self.inner.note_busy(d, busy, end);
    }
    fn heat_params(&self) -> HeatParams {
        self.inner.heat_params()
    }
    fn heat_params_of(&self, d: DeviceId) -> HeatParams {
        self.inner.heat_params_of(d)
    }
    fn set_heat_params(&mut self, d: DeviceId, p: HeatParams) {
        self.inner.set_heat_params(d, p);
    }
    fn error_report(&self) -> PredictionErrorReport {
        self.inner.error_report()
    }
}

/// `a@b + b@a`
fn mm2(s: u32) -> Result<Graph> {
    let mut g = GraphBuilder::new();
    let a = g.input("a", Shape::matrix(s, s))?;
    let b = g.input("b", Shape::matrix(s, s))?;
    let (x, y) = (g.matmul(a, b)?, g.matmul(b, a)?);
    let o = g.add(x, y)?;
    g.output(o)?;
    g.build()
}

/// `(a@b + b@a) + a@a`
fn mm3(s: u32) -> Result<Graph> {
    let mut g = GraphBuilder::new();
    let a = g.input("a", Shape::matrix(s, s))?;
    let b = g.input("b", Shape::matrix(s, s))?;
    let (x, y, z) = (g.matmul(a, b)?, g.matmul(b, a)?, g.matmul(a, a)?);
    let xy = g.add(x, y)?;
    let o = g.add(xy, z)?;
    g.output(o)?;
    g.build()
}

/// `relu(a@b) + softmax_rows(c@d)`: the `admission_sweep.py` graph.
fn mmsoft(s: u32) -> Result<Graph> {
    let mut g = GraphBuilder::new();
    let a = g.input("a", Shape::matrix(s, s))?;
    let b = g.input("b", Shape::matrix(s, s))?;
    let c = g.input("c", Shape::matrix(s, s))?;
    let d = g.input("d", Shape::matrix(s, s))?;
    let (x, y) = (g.matmul(a, b)?, g.matmul(c, d)?);
    let (x, y) = (g.relu(x)?, g.softmax_rows(y)?);
    let o = g.add(x, y)?;
    g.output(o)?;
    g.build()
}

/// `a@b + relu(0.9 c)`: one heavy and one light branch.
fn asym(s: u32) -> Result<Graph> {
    let mut g = GraphBuilder::new();
    let a = g.input("a", Shape::matrix(s, s))?;
    let b = g.input("b", Shape::matrix(s, s))?;
    let c = g.input("c", Shape::matrix(s, s))?;
    let x = g.matmul(a, b)?;
    let y = g.scale(c, 0.9)?;
    let y = g.relu(y)?;
    let o = g.add(x, y)?;
    g.output(o)?;
    g.build()
}

/// `relu(0.9 a) + relu(1.1 b)` on `n` elements.
fn chains2(n: u32) -> Result<Graph> {
    let mut g = GraphBuilder::new();
    let a = g.input("a", Shape::vector(n))?;
    let b = g.input("b", Shape::vector(n))?;
    let (x, y) = (g.scale(a, 0.9)?, g.scale(b, 1.1)?);
    let (x, y) = (g.relu(x)?, g.relu(y)?);
    let o = g.add(x, y)?;
    g.output(o)?;
    g.build()
}

/// `relu(0.9 a + b)`: no independent branches, so no split can help.
fn chain3(n: u32) -> Result<Graph> {
    let mut g = GraphBuilder::new();
    let a = g.input("a", Shape::vector(n))?;
    let b = g.input("b", Shape::vector(n))?;
    let x = g.scale(a, 0.9)?;
    let x = g.add(x, b)?;
    let o = g.relu(x)?;
    g.output(o)?;
    g.build()
}

/// (name, graph, single-device control)
fn graphs() -> Result<Vec<(&'static str, Graph, bool)>> {
    Ok(vec![
        ("mm2_64", mm2(64)?, true),
        ("mm2_128", mm2(128)?, false),
        ("mm2_256", mm2(256)?, false),
        ("mm2_512", mm2(512)?, false),
        ("mm3_512", mm3(512)?, false),
        ("mmsoft_256", mmsoft(256)?, false),
        ("mmsoft_512", mmsoft(512)?, false),
        ("asym_512", asym(512)?, false),
        ("chains2_1M", chains2(1 << 20)?, false),
        ("chains2_4M", chains2(1 << 22)?, false),
        ("chain3_64K", chain3(1 << 16)?, true),
        ("chain3_4M", chain3(1 << 22)?, true),
    ])
}

/// SplitMix64: a reproducible order without a dependency.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, (self.next() % (i as u64 + 1)) as usize);
        }
    }
}

struct Case {
    name: &'static str,
    graph: Graph,
    inputs: HostTensors,
    want: HostTensors,
    gpu_warm: bool,
    cpu_warm: bool,
    /// Stage-1 wall times per mask.
    s1: BTreeMap<u32, Vec<f64>>,
    /// Planner choices seen in stage 1.
    planned: BTreeSet<u32>,
}

impl Case {
    fn all_gpu(&self) -> u32 {
        (1u32 << self.graph.nodes.len()) - 1
    }
    fn state(&self) -> &'static str {
        match (self.gpu_warm, self.cpu_warm) {
            (false, false) => "gpu_cold_cpu_cold",
            (false, true) => "gpu_cold_cpu_warm",
            (true, false) => "gpu_warm_cpu_cold",
            (true, true) => "gpu_warm_cpu_warm",
        }
    }
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    (v[(n - 1) / 2] + v[n / 2]) / 2.0
}

/// Phase marks in wall-clock time, so the runner's log of outside work can
/// be matched to stage-2 reps.
fn mark(phase: &str, rep: u64, edge: &str) {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    println!(
        "{}",
        json!({"kind": "mark", "phase": phase, "rep": rep, "edge": edge, "unix_s": t})
    );
}

struct Ctx {
    rt: Runtime,
    gpu: DeviceId,
    cpu: DeviceId,
    cold: Duration,
    heat: Duration,
}

impl Ctx {
    /// Everything idles `cold`, then the devices marked warm are heated
    /// together (as in pass 6).
    fn prep(&self, c: &Case) -> Result<()> {
        std::thread::sleep(self.cold);
        let mut w = Vec::new();
        if c.gpu_warm {
            w.push(self.gpu);
        }
        if c.cpu_warm {
            w.push(self.cpu);
        }
        if !w.is_empty() {
            self.rt.heat_devices(&w, self.heat)?;
        }
        Ok(())
    }

    fn labels(&self) -> serde_json::Value {
        let l = |d| self.rt.clock_state(d).map(ClockState::name);
        json!({"gpu": l(self.gpu), "cpu": l(self.cpu)})
    }

    fn mask(&self, p: &Plan) -> u32 {
        p.placements
            .iter()
            .filter(|x| x.device == self.gpu)
            .fold(0, |m, x| m | 1 << x.node.0)
    }

    fn pinned(&self, c: &Case, mask: u32) -> RunOptions {
        let dev = |n: NodeId| {
            if mask >> n.0 & 1 == 1 {
                self.gpu
            } else {
                self.cpu
            }
        };
        RunOptions {
            pinned: c.graph.nodes.iter().map(|n| (n.id, dev(n.id))).collect(),
            ..RunOptions::default()
        }
    }

    /// Prepare the state and record both planners' choices. With `all`,
    /// also what the model predicts for every placement.
    fn plan(&self, c: &Case, stage: u32, rep: u64, all: bool) -> Result<(u32, u32)> {
        self.prep(c)?;
        let before = self.labels();
        self.rt.reset_hysteresis();
        let aware = self.rt.plan(&c.graph, &RunOptions::default())?;
        self.rt.reset_hysteresis();
        let blind = self.rt.plan_state_blind(&c.graph, &RunOptions::default())?;
        let mut predicted = BTreeMap::new();
        if all {
            for m in 0..=c.all_gpu() {
                let p = self.rt.plan(&c.graph, &self.pinned(c, m))?;
                predicted.insert(m.to_string(), p.makespan.mean * 1e3);
            }
        }
        let after = self.labels();
        let show = |p: &Plan| {
            json!({"mask": self.mask(p), "admitted": p.decision.admitted,
                   "reason": p.decision.reason, "net_mean_us": p.decision.net_mean * 1e6,
                   "net_lcb_us": p.decision.net_lcb * 1e6, "makespan_ms": p.makespan.mean * 1e3})
        };
        println!(
            "{}",
            json!({"kind": "plan", "stage": stage, "rep": rep, "graph": c.name,
                   "state": c.state(), "labels": before, "labels_after": after,
                   "aware": show(&aware), "blind": show(&blind), "predicted_ms": predicted})
        );
        Ok((self.mask(&aware), self.mask(&blind)))
    }

    /// Prepare the state, run one placement, record it.
    fn run(&self, c: &Case, stage: u32, rep: u64, mask: u32, arm: &str) -> Result<f64> {
        self.prep(c)?;
        let labels = self.labels();
        let at = now();
        let t0 = Instant::now();
        let r = self
            .rt
            .run_with(&c.graph, &c.inputs, &self.pinned(c, mask))?;
        let host = t0.elapsed().as_secs_f64();
        let o = c.graph.outputs[0];
        let ok = allclose(&r.outputs[&o], &c.want[&o], 1e-3, 1e-3)
            && r.report.nodes.iter().all(|n| {
                n.device
                    == if mask >> n.node.0 & 1 == 1 {
                        self.gpu
                    } else {
                        self.cpu
                    }
            });
        println!(
            "{}",
            json!({"kind": "run", "stage": stage, "rep": rep, "graph": c.name,
                   "state": c.state(), "mask": mask, "arm": arm, "t_s": at,
                   "wall_ms": r.report.wall_time * 1e3, "host_ms": host * 1e3,
                   "labels": labels, "ok": ok})
        );
        Ok(r.report.wall_time)
    }
}

fn main() -> Result<()> {
    let (r1, r2) = (env("R1", 3), env("R2", 10));
    let seed = env("SEED", 1);
    let only = std::env::var("GRAPHS").unwrap_or_default();
    let rt = Runtime::new(
        &constellation_ffi::default_registry(),
        RuntimeConfig {
            only_backends: Some(vec![BackendKind::Metal, BackendKind::Cpu]),
            ..Default::default()
        },
    )?;
    let find = |b| {
        rt.devices()
            .iter()
            .find(|s| s.device.info().backend == b)
            .map(|s| s.id)
    };
    let (Some(gpu), Some(cpu)) = (find(BackendKind::Metal), find(BackendKind::Cpu)) else {
        eprintln!("needs a Metal device and the CPU backend");
        std::process::exit(2);
    };
    let mut inner = CalibratedCostModel::new();
    for s in rt.devices() {
        inner.seed_device(s.id, s.device.info());
    }
    let frozen = Arc::new(AtomicBool::new(false));
    rt.set_cost_model(Box::new(Freezable {
        inner,
        frozen: frozen.clone(),
    }));
    let cx = Ctx {
        rt,
        gpu,
        cpu,
        cold: Duration::from_millis(env("COLD_MS", 300)),
        heat: Duration::from_millis(env("HEAT_MS", 500)),
    };

    let mut cases = Vec::new();
    for (name, graph, control) in graphs()? {
        if !only.is_empty() && !only.split(',').any(|x| x == name) {
            continue;
        }
        let inputs: HostTensors = graph
            .inputs
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let n = graph.tensor(t).shape.numel() as usize;
                let v = test_data(n, 17 + i as u64);
                (t, v.iter().map(|x| x * 0.5).collect())
            })
            .collect();
        let want = run_graph(&graph, &inputs)?;
        let ops: Vec<String> = graph
            .nodes
            .iter()
            .map(|n| format!("{:?}", n.op.kind()))
            .collect();
        println!(
            "{}",
            json!({"kind": "graph", "graph": name, "nodes": ops, "control": control})
        );
        for (gpu_warm, cpu_warm) in [(false, false), (false, true), (true, false), (true, true)] {
            cases.push(Case {
                name,
                graph: graph.clone(),
                inputs: inputs.clone(),
                want: want.clone(),
                gpu_warm,
                cpu_warm,
                s1: BTreeMap::new(),
                planned: BTreeSet::new(),
            });
        }
    }
    println!(
        "{}",
        json!({"kind": "meta", "r1": r1, "r2": r2, "seed": seed, "cases": cases.len(),
               "cold_ms": cx.cold.as_millis() as u64, "heat_ms": cx.heat.as_millis() as u64,
               "cold_repeats": env("COLD_REPEATS", 9)})
    );

    // Both clock states, at the graphs' own sizes: this judges decisions,
    // not interpolation.
    let t0 = Instant::now();
    let base = CalibrationOptions {
        sizes: vec![1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20, 1 << 22],
        matrix_sizes: vec![64, 128, 256, 512],
        repeats: 3,
        ..CalibrationOptions::default()
    };
    for opts in [
        CalibrationOptions {
            cold_gap_ms: cx.cold.as_millis() as u32,
            repeats: env("COLD_REPEATS", 9) as u32,
            ..base.clone()
        },
        CalibrationOptions {
            heat_ms: cx.heat.as_millis() as u32,
            ..base
        },
    ] {
        let rep = cx.rt.calibrate(&opts)?;
        if let Some(f) = rep.failures.first() {
            eprintln!("calibration failed: {}", f.error);
            std::process::exit(3);
        }
    }
    frozen.store(true, Ordering::Relaxed);
    eprintln!("calibrated in {:.0} s", t0.elapsed().as_secs_f64());

    let mut rng = Rng(seed);
    // Stage 1: every placement of every case, in one shuffled order per rep.
    for rep in 0..r1 {
        mark("stage1", rep, "begin");
        let mut trials: Vec<(usize, Option<u32>)> = Vec::new();
        for (i, c) in cases.iter().enumerate() {
            trials.push((i, None)); // plan only
            trials.extend((0..=c.all_gpu()).map(|m| (i, Some(m))));
        }
        rng.shuffle(&mut trials);
        for (i, t) in trials {
            match t {
                None => {
                    let (a, b) = cx.plan(&cases[i], 1, rep, true)?;
                    cases[i].planned.extend([a, b]);
                }
                Some(m) => {
                    let w = cx.run(&cases[i], 1, rep, m, "all")?;
                    cases[i].s1.entry(m).or_default().push(w);
                }
            }
        }
        mark("stage1", rep, "end");
        eprintln!("stage 1 rep {rep}: {:.0} s", t0.elapsed().as_secs_f64());
    }

    // Selection, from stage 1 only. Ties go to the lower mask.
    let mut fixed: Vec<(u32, BTreeSet<u32>)> = Vec::new();
    for c in &cases {
        let mut rank: Vec<(f64, u32)> = c.s1.iter().map(|(&m, v)| (median(v), m)).collect();
        rank.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let full = rank[0].1;
        let mut old = c.planned.clone();
        old.extend([0, c.all_gpu()]);
        let restricted = rank.iter().find(|x| old.contains(&x.1)).unwrap().1;
        let mut arms: BTreeSet<u32> = rank.iter().take(3).map(|x| x.1).collect();
        arms.extend([0, c.all_gpu(), restricted]);
        println!(
            "{}",
            json!({"kind": "select", "graph": c.name, "state": c.state(), "full": full,
                   "restricted": restricted, "old_set": old, "arms": arms})
        );
        fixed.push((full, arms));
    }

    // Stage 2: the selected placements plus whatever the planners choose now.
    for rep in 0..r2 {
        mark("stage2", rep, "begin");
        let mut order: Vec<usize> = (0..cases.len()).collect();
        rng.shuffle(&mut order);
        for i in order {
            let (a, b) = cx.plan(&cases[i], 2, rep, false)?;
            let (full, arms) = &fixed[i];
            let mut arms = arms.clone();
            arms.extend([a, b]);
            let mut trials: Vec<(u32, &str)> = arms.into_iter().map(|m| (m, "sel")).collect();
            trials.push((*full, "dup"));
            rng.shuffle(&mut trials);
            for (m, arm) in trials {
                cx.run(&cases[i], 2, rep, m, arm)?;
            }
        }
        mark("stage2", rep, "end");
        eprintln!("stage 2 rep {rep}: {:.0} s", t0.elapsed().as_secs_f64());
    }
    println!(
        "{}",
        json!({"kind": "done", "elapsed_s": t0.elapsed().as_secs_f64()})
    );
    Ok(())
}
