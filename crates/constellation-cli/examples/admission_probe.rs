//! Does the clock-state input change an admission (offload) decision on a
//! multi-op graph, and is the changed decision right?
//!
//! For each graph and each (GPU state, CPU state) in {cold, warm}^2:
//! prepare the states, plan with the state-aware model and with the same
//! model state-blind (hysteresis reset before each, so both are fresh
//! decisions), then EXECUTE every distinct candidate placement (aware
//! choice, blind choice, all-GPU, all-CPU) pinned, each after the same
//! preparation, in rotating order. The fastest measured candidate is the
//! oracle; each model's regret is its choice's median time vs the oracle's.
//!
//! cargo run --release -p constellation-cli --example admission_probe
//! Env: GPU_BACKEND (default "metal"; "cuda" for X5 on the Windows PC; exactly
//! one, never picked for you), ROUNDS (default 5), COLD_REPEATS (9),
//! COLD_MS (300), HEAT_MS (500).
//! Prints one JSON line per (graph, states) and a summary.
//!
//! Known limit, the same on every backend: when both models split the graph
//! but place it differently, only the aware split is run, and the blind model
//! is charged its time. `unmeasured_blind_splits` counts those rounds.

use constellation_core::reference::{allclose, run_graph, test_data};
use constellation_core::{
    BackendKind, CalibrationOptions, DeviceId, Error, Graph, GraphBuilder, HostTensors, NodeId,
    Plan, Result, RunOptions, Runtime, RuntimeConfig, Shape,
};
use constellation_ffi::context::parse_backends;
use std::collections::BTreeMap;
use std::time::Duration;

fn env(k: &str, d: u64) -> u64 {
    std::env::var(k)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(d)
}

/// Two independent elementwise chains of `len` ops on `n` elements,
/// joined by an add.
fn two_chains(len: usize, n: u32) -> Graph {
    let mut g = GraphBuilder::new();
    let a = g.input("a", Shape::vector(n)).unwrap();
    let b = g.input("b", Shape::vector(n)).unwrap();
    let mut x = a;
    let mut y = b;
    for i in 0..len {
        x = match i % 3 {
            0 => g.scale(x, 0.9).unwrap(),
            1 => g.relu(x).unwrap(),
            _ => g.add(x, a).unwrap(),
        };
        y = match i % 3 {
            0 => g.scale(y, 1.1).unwrap(),
            1 => g.relu(y).unwrap(),
            _ => g.mul(y, b).unwrap(),
        };
    }
    let o = g.add(x, y).unwrap();
    g.output(o).unwrap();
    g.build().unwrap()
}

/// `relu(a@b) + relu(b@a)` with square edge `s`.
fn two_matmuls(s: u32) -> Graph {
    let mut g = GraphBuilder::new();
    let a = g.input("a", Shape::matrix(s, s)).unwrap();
    let b = g.input("b", Shape::matrix(s, s)).unwrap();
    let m1 = g.matmul(a, b).unwrap();
    let r1 = g.relu(m1).unwrap();
    let m2 = g.matmul(b, a).unwrap();
    let r2 = g.relu(m2).unwrap();
    let o = g.add(r1, r2).unwrap();
    g.output(o).unwrap();
    g.build().unwrap()
}

fn inputs(g: &Graph) -> HostTensors {
    g.inputs
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let n = g.tensor(t).shape.numel() as usize;
            // Scaled down so long chains stay well inside f32 range.
            let v = test_data(n, 17 + i as u64)
                .iter()
                .map(|x| x * 0.5)
                .collect();
            (t, v)
        })
        .collect()
}

type Placement = BTreeMap<NodeId, DeviceId>;

fn placement(p: &Plan) -> Placement {
    p.placements.iter().map(|x| (x.node, x.device)).collect()
}

fn kind(p: &Placement, gpu: DeviceId, cpu: DeviceId) -> &'static str {
    if p.values().all(|&d| d == gpu) {
        "gpu"
    } else if p.values().all(|&d| d == cpu) {
        "cpu"
    } else {
        "split"
    }
}

struct Ctx<'a> {
    rt: &'a Runtime,
    gpu: DeviceId,
    cpu: DeviceId,
    cold: Duration,
    heat: Duration,
}

impl Ctx<'_> {
    /// Everyone idles `cold`, then the devices marked warm are heated
    /// concurrently (the others keep idling).
    fn prep(&self, gpu_warm: bool, cpu_warm: bool) -> Result<()> {
        std::thread::sleep(self.cold);
        let mut w = Vec::new();
        if gpu_warm {
            w.push(self.gpu);
        }
        if cpu_warm {
            w.push(self.cpu);
        }
        if !w.is_empty() {
            self.rt.heat_devices(&w, self.heat)?;
        }
        Ok(())
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The one GPU backend under test.
fn gpu_backend() -> Result<BackendKind> {
    let s = std::env::var("GPU_BACKEND").unwrap_or_else(|_| "metal".into());
    match parse_backends(&s)?.as_deref() {
        Some([b]) if *b != BackendKind::Cpu => Ok(*b),
        _ => Err(Error::InvalidArgument(format!(
            "GPU_BACKEND={s:?}: name exactly one GPU backend"
        ))),
    }
}

fn main() -> Result<()> {
    let rounds = env("ROUNDS", 5) as usize;
    let backend = gpu_backend()?;
    let rt = Runtime::new(
        &constellation_ffi::default_registry(),
        RuntimeConfig {
            only_backends: Some(vec![backend, BackendKind::Cpu]),
            ..Default::default()
        },
    )?;
    // The CPU alone is enough for `Runtime::new`, so a missing GPU has to be
    // caught here, with the backend's own reason.
    let find = |b: BackendKind| {
        rt.devices()
            .iter()
            .find(|s| s.device.info().backend == b)
            .ok_or_else(|| {
                let why = rt.backend_status().iter().find(|s| s.kind == b);
                Error::unavailable(b, why.map_or("no device".into(), |s| s.detail.clone()))
            })
    };
    let (gs, cs) = (find(backend)?, find(BackendKind::Cpu)?);
    let (gpu, cpu) = (gs.id, cs.id);
    let (gi, ci) = (gs.device.info(), cs.device.info());
    eprintln!(
        "gpu: {} ({}, driver {:?})",
        gi.name,
        backend.name(),
        gi.driver
    );
    eprintln!("cpu: {}", ci.name);
    let cx = Ctx {
        rt: &rt,
        gpu,
        cpu,
        cold: Duration::from_millis(env("COLD_MS", 300)),
        heat: Duration::from_millis(env("HEAT_MS", 500)),
    };
    // Calibrate both regimes at the graphs' own sizes (this experiment
    // judges decisions, not interpolation).
    let base = CalibrationOptions {
        sizes: vec![1 << 16, 1 << 18, 1 << 20, 1 << 22],
        matrix_sizes: vec![64, 128, 256, 512],
        repeats: 3,
        ..CalibrationOptions::default()
    };
    // Idle-CPU timings are bimodal on M4: cold calibration needs more
    // samples per size than warm.
    rt.calibrate(&CalibrationOptions {
        cold_gap_ms: cx.cold.as_millis() as u32,
        repeats: env("COLD_REPEATS", 9) as u32,
        ..base.clone()
    })?;
    rt.calibrate(&CalibrationOptions {
        heat_ms: cx.heat.as_millis() as u32,
        ..base
    })?;
    let graphs: Vec<(String, Graph)> = vec![
        ("chains_8x1M".into(), two_chains(8, 1 << 20)),
        ("chains_32x1M".into(), two_chains(32, 1 << 20)),
        ("chains_8x4M".into(), two_chains(8, 1 << 22)),
        ("matmul_256".into(), two_matmuls(256)),
        ("matmul_512".into(), two_matmuls(512)),
    ];
    let mut summary: Vec<(String, f64, f64, bool, bool)> = Vec::new();
    for (name, g) in &graphs {
        let ins = inputs(g);
        let want = run_graph(g, &ins)?;
        for (gw, cw) in [(false, false), (false, true), (true, false), (true, true)] {
            let states = format!(
                "gpu={} cpu={}",
                if gw { "warm" } else { "cold" },
                if cw { "warm" } else { "cold" }
            );
            let mut decisions = Vec::new();
            let mut times: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
            let mut chosen: Vec<(&'static str, &'static str)> = Vec::new();
            let mut correct = true;
            let mut unmeasured = 0usize;
            for r in 0..rounds {
                cx.prep(gw, cw)?;
                rt.reset_hysteresis();
                let aware = rt.plan(g, &RunOptions::default())?;
                rt.reset_hysteresis();
                let blind = rt.plan_state_blind(g, &RunOptions::default())?;
                let all =
                    |d: DeviceId| -> Placement { g.nodes.iter().map(|n| (n.id, d)).collect() };
                let pa = placement(&aware);
                let pb = placement(&blind);
                let (ka, kb) = (kind(&pa, gpu, cpu), kind(&pb, gpu, cpu));
                chosen.push((ka, kb));
                decisions.push(serde_json::json!({
                    "aware": {"kind": ka, "admitted": aware.decision.admitted,
                              "net_lcb_us": aware.decision.net_lcb * 1e6,
                              "makespan_ms": aware.makespan.mean * 1e3},
                    "blind": {"kind": kb, "admitted": blind.decision.admitted,
                              "net_lcb_us": blind.decision.net_lcb * 1e6,
                              "makespan_ms": blind.makespan.mean * 1e3},
                }));
                // Candidates keyed by kind; a split plan is the aware one
                // if it split, else the blind one.
                let mut cands: Vec<(&'static str, Placement)> =
                    vec![("gpu", all(gpu)), ("cpu", all(cpu))];
                unmeasured += usize::from(ka == "split" && kb == "split" && pa != pb);
                if ka == "split" {
                    cands.push(("split", pa.clone()));
                } else if kb == "split" {
                    cands.push(("split", pb.clone()));
                }
                let nc = cands.len();
                cands.rotate_left(r % nc);
                for (k, p) in cands {
                    cx.prep(gw, cw)?;
                    let opts = RunOptions {
                        pinned: p,
                        ..RunOptions::default()
                    };
                    let res = rt.run_with(g, &ins, &opts)?;
                    let t = g.outputs[0];
                    correct &= allclose(&res.outputs[&t], &want[&t], 1e-3, 1e-3);
                    times.entry(k).or_default().push(res.report.wall_time);
                }
            }
            let med: BTreeMap<&str, f64> = times.iter_mut().map(|(k, v)| (*k, median(v))).collect();
            let (best, tbest) = med
                .iter()
                .min_by(|a, b| a.1.total_cmp(b.1))
                .map(|(k, v)| (*k, *v))
                .unwrap();
            // Majority choice over rounds.
            let maj = |pick: usize| -> &'static str {
                let mut c: BTreeMap<&'static str, usize> = BTreeMap::new();
                for x in &chosen {
                    *c.entry(if pick == 0 { x.0 } else { x.1 }).or_default() += 1;
                }
                c.into_iter()
                    .max_by_key(|x| x.1)
                    .map(|x| x.0)
                    .unwrap_or("?")
            };
            let (ca, cb) = (maj(0), maj(1));
            // A split choice whose split was not measured cannot happen: a
            // split choice always adds the split candidate.
            let ra = (med[ca] / tbest - 1.0) * 100.0;
            let rb = (med[cb] / tbest - 1.0) * 100.0;
            println!(
                "{}",
                serde_json::json!({
                    "graph": name, "states": states, "rounds": rounds,
                    "median_ms": med.iter().map(|(k, v)| (k.to_string(), v * 1e3)).collect::<BTreeMap<_, _>>(),
                    "best": best, "aware_choice": ca, "blind_choice": cb,
                    "aware_regret_pct": ra, "blind_regret_pct": rb,
                    "outputs_correct": correct, "decisions": decisions,
                    "unmeasured_blind_splits": unmeasured,
                    "gpu_backend": backend.name(), "gpu": gi.name, "driver": gi.driver,
                    "cpu": ci.name,
                })
            );
            eprintln!(
                "{name:<13} {states:<19} best {best:<5} | aware {ca:<5} regret {ra:>6.1}% | blind {cb:<5} regret {rb:>6.1}% | {}",
                med.iter()
                    .map(|(k, v)| format!("{k} {:.2}ms", v * 1e3))
                    .collect::<Vec<_>>()
                    .join("  ")
            );
            summary.push((format!("{name} {states}"), ra, rb, ca != cb, correct));
        }
    }
    let n = summary.len() as f64;
    let (sa, sb): (f64, f64) = summary
        .iter()
        .fold((0.0, 0.0), |a, x| (a.0 + x.1, a.1 + x.2));
    let differ = summary.iter().filter(|x| x.3).count();
    eprintln!(
        "summary: {} cases, decisions differ in {differ}; mean regret aware {:.1}% blind {:.1}%; all outputs correct: {}",
        summary.len(),
        sa / n,
        sb / n,
        summary.iter().all(|x| x.4)
    );
    Ok(())
}
