//! Where does a cold device lose time inside a multi-op graph? Runs each
//! graph pinned to one device, cold (idle COLD_MS) and warm (heated
//! HEAT_MS), and splits the wall time into op time (by position in the
//! graph), transfers and the rest, next to the plan's per-op predictions.
//!
//! cargo run --release -p constellation-cli --example cold_graph_probe
//! Env: REPS (default 7), COLD_MS (300), HEAT_MS (500).
//! One JSON line per run on stdout; a summary table on stderr.

use constellation_core::reference::test_data;
use constellation_core::{
    BackendKind, CalibrationOptions, DeviceId, Graph, GraphBuilder, HostTensors, Result,
    RunOptions, Runtime, RuntimeConfig, Shape,
};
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

/// (wall, op sum, transfer sum, predicted op sum, per-op (actual, predicted)).
type Rep = (f64, f64, f64, f64, Vec<(f64, f64)>);

fn main() -> Result<()> {
    let reps = env("REPS", 7) as usize;
    let rt = Runtime::new(
        &constellation_ffi::default_registry(),
        RuntimeConfig {
            only_backends: Some(vec![BackendKind::Metal, BackendKind::Cpu]),
            ..Default::default()
        },
    )?;
    let find = |b: BackendKind| {
        rt.devices()
            .iter()
            .find(|s| s.device.info().backend == b)
            .expect("device")
            .id
    };
    let (gpu, cpu) = (find(BackendKind::Metal), find(BackendKind::Cpu));
    let cx = Ctx {
        rt: &rt,
        gpu,
        cpu,
        cold: Duration::from_millis(env("COLD_MS", 300)),
        heat: Duration::from_millis(env("HEAT_MS", 500)),
    };
    let base = CalibrationOptions {
        sizes: vec![1 << 16, 1 << 18, 1 << 20, 1 << 22],
        matrix_sizes: vec![64, 128, 256, 512],
        repeats: 3,
        ..CalibrationOptions::default()
    };
    if std::env::var("CPU_SPLIT_AB").is_err() {
        rt.calibrate(&CalibrationOptions {
            cold_gap_ms: cx.cold.as_millis() as u32,
            ..base.clone()
        })?;
        rt.calibrate(&CalibrationOptions {
            heat_ms: cx.heat.as_millis() as u32,
            ..base
        })?;
    }
    if std::env::var("CPU_SPLIT_AB").is_ok() {
        // Single-op graphs on the CPU, cold and warm: p10/p50/p90 of the
        // node's device time. Run once per CONSTELLATION_CPU_* setting.
        let one = |big: bool| {
            let mut g = GraphBuilder::new();
            let o = if big {
                let a = g.input("a", Shape::matrix(512, 512)).unwrap();
                let b = g.input("b", Shape::matrix(512, 512)).unwrap();
                g.matmul(a, b).unwrap()
            } else {
                let a = g.input("a", Shape::vector(1 << 22)).unwrap();
                let b = g.input("b", Shape::vector(1 << 22)).unwrap();
                g.add(a, b).unwrap()
            };
            g.output(o).unwrap();
            g.build().unwrap()
        };
        use constellation_cpu::{WorkSplit, set_high_qos, set_work_split};
        let variants = [
            ("static", WorkSplit::Static, false),
            ("static+qos", WorkSplit::Static, true),
            ("dynamic", WorkSplit::Dynamic, false),
            ("dynamic+qos", WorkSplit::Dynamic, true),
        ];
        for (name, g) in [("matmul512", one(true)), ("add4M", one(false))] {
            let ins = inputs(&g);
            for warm in [false, true] {
                let mut v: Vec<Vec<f64>> = vec![Vec::new(); variants.len()];
                for rep in 0..env("REPS", 15) as usize {
                    for k in 0..variants.len() {
                        let i = (k + rep) % variants.len();
                        let (_, split, q) = variants[i];
                        set_work_split(split);
                        set_high_qos(q);
                        cx.prep(false, warm)?;
                        let opts = RunOptions {
                            pinned: g.nodes.iter().map(|n| (n.id, cpu)).collect(),
                            ..RunOptions::default()
                        };
                        v[i].push(rt.run_with(&g, &ins, &opts)?.report.nodes[0].actual * 1e3);
                    }
                }
                for (i, (vn, _, _)) in variants.iter().enumerate() {
                    let x = &mut v[i];
                    x.sort_by(f64::total_cmp);
                    let q = |p: f64| x[((x.len() - 1) as f64 * p).round() as usize];
                    println!(
                        "{}",
                        serde_json::json!({"variant": vn, "op": name, "warm": warm,
                            "p10": q(0.1), "p50": q(0.5), "p90": q(0.9),
                            "mean": x.iter().sum::<f64>() / x.len() as f64, "samples": x})
                    );
                }
            }
        }
        return Ok(());
    }
    if std::env::var("ISOLATE").is_ok() {
        // Same op, same cold preparation: calibration path (fresh runtime,
        // only this op) vs the graph executor path. Interleaved rounds.
        use constellation_core::{ClockState, Dims, Op, OpKind};
        let mm = |s: u32| {
            let mut g = GraphBuilder::new();
            let a = g.input("a", Shape::matrix(s, s)).unwrap();
            let b = g.input("b", Shape::matrix(s, s)).unwrap();
            let o = g.matmul(a, b).unwrap();
            g.output(o).unwrap();
            g.build().unwrap()
        };
        let g = mm(512);
        let ins = inputs(&g);
        for (dn, dev, be) in [
            ("cpu", cpu, BackendKind::Cpu),
            ("gpu", gpu, BackendKind::Metal),
        ] {
            for round in 0..3 {
                let fresh = Runtime::new(
                    &constellation_ffi::default_registry(),
                    RuntimeConfig {
                        only_backends: Some(vec![be]),
                        ..Default::default()
                    },
                )?;
                let fd = fresh.devices()[0].id;
                fresh.calibrate(&CalibrationOptions {
                    sizes: vec![],
                    matrix_sizes: vec![512],
                    transfer_sizes: vec![],
                    ops: vec![OpKind::Matmul],
                    repeats: 7,
                    cold_gap_ms: cx.cold.as_millis() as u32,
                    ..CalibrationOptions::default()
                })?;
                let cal = fresh
                    .predict_compute(
                        fd,
                        &Op::Matmul,
                        Dims {
                            m: 512,
                            n: 512,
                            k: 512,
                        },
                        Some(ClockState::Cold),
                    )
                    .mean;
                drop(fresh);
                let mut v = Vec::new();
                for _ in 0..7 {
                    cx.prep(false, false)?;
                    let opts = RunOptions {
                        pinned: g.nodes.iter().map(|n| (n.id, dev)).collect(),
                        ..RunOptions::default()
                    };
                    let r = rt.run_with(&g, &ins, &opts)?;
                    v.push(r.report.nodes[0].actual * 1e3);
                }
                v.sort_by(f64::total_cmp);
                eprintln!(
                    "{dn} round {round}: calibration-path cold median {:.2} ms | graph-path cold {:?}",
                    cal * 1e3,
                    v.iter()
                        .map(|x| (x * 100.0).round() / 100.0)
                        .collect::<Vec<_>>()
                );
            }
        }
        return Ok(());
    }
    if std::env::var("DEBUG_STATES").is_ok() {
        use constellation_core::{ClockState, Dims, Op};
        for (dn, d) in [("gpu", gpu), ("cpu", cpu)] {
            for (opn, op, dims) in [
                (
                    "matmul512",
                    Op::Matmul,
                    Dims {
                        m: 512,
                        n: 512,
                        k: 512,
                    },
                ),
                (
                    "add4M",
                    Op::Add,
                    Dims {
                        m: 1,
                        n: 1 << 22,
                        k: 1,
                    },
                ),
            ] {
                let p: Vec<String> = [
                    None,
                    Some(ClockState::Cold),
                    Some(ClockState::Cooling),
                    Some(ClockState::Warm),
                ]
                .iter()
                .map(|s| {
                    format!(
                        "{:?}={:.3}",
                        s,
                        rt.predict_compute(d, &op, dims, *s).mean * 1e3
                    )
                })
                .collect();
                eprintln!("{dn} {opn}: {}", p.join(" "));
            }
        }
        for warm in [false, true] {
            for _ in 0..3 {
                cx.prep(warm, warm)?;
                let t = std::time::Instant::now();
                eprintln!(
                    "prep warm={warm}: gpu {:?} cpu {:?} heat gpu {:?} cpu {:?} ({:?} after prep)",
                    rt.clock_state(gpu),
                    rt.clock_state(cpu),
                    rt.device_heat(gpu),
                    rt.device_heat(cpu),
                    t.elapsed()
                );
            }
        }
        return Ok(());
    }
    let graphs: Vec<(&str, Graph)> = vec![
        ("chains_32x1M", two_chains(32, 1 << 20)),
        ("chains_8x4M", two_chains(8, 1 << 22)),
        ("matmul_512", two_matmuls(512)),
    ];
    eprintln!(
        "{:<13} {:<4} {:<5} {:>8} {:>8} {:>8} {:>8} {:>8} | op actual/pred by position: first, 2-4, 5-16, 17+",
        "graph", "dev", "state", "wall", "ops", "xfer", "other", "pred_ops"
    );
    for (name, g) in &graphs {
        let ins = inputs(g);
        for (dn, dev) in [("gpu", gpu), ("cpu", cpu)] {
            for warm in [false, true] {
                let mut rows = Vec::new();
                for _ in 0..reps {
                    cx.prep(warm && dev == gpu, warm && dev == cpu)?;
                    let opts = RunOptions {
                        pinned: g.nodes.iter().map(|n| (n.id, dev)).collect(),
                        ..RunOptions::default()
                    };
                    let res = rt.run_with(g, &ins, &opts)?;
                    let r = &res.report;
                    // Ops in execution (plan) order.
                    let order: Vec<_> = r.plan.placements.iter().map(|p| p.node).collect();
                    let mut ops: Vec<(f64, f64)> = order
                        .iter()
                        .filter_map(|id| r.nodes.iter().find(|t| t.node == *id && t.attempt == 0))
                        .map(|t| (t.actual, t.predicted.mean))
                        .collect();
                    if ops.is_empty() {
                        ops = r
                            .nodes
                            .iter()
                            .map(|t| (t.actual, t.predicted.mean))
                            .collect();
                    }
                    let op_sum: f64 = ops.iter().map(|x| x.0).sum();
                    let pred_sum: f64 = ops.iter().map(|x| x.1).sum();
                    let xfer: f64 = r.transfers.iter().map(|t| t.actual).sum();
                    println!(
                        "{}",
                        serde_json::json!({"graph": name, "device": dn, "warm": warm,
                            "wall_ms": r.wall_time*1e3, "ops_ms": op_sum*1e3,
                            "pred_ops_ms": pred_sum*1e3, "xfer_ms": xfer*1e3,
                            "op_actual_ms": ops.iter().map(|x| x.0*1e3).collect::<Vec<_>>(),
                            "op_pred_ms": ops.iter().map(|x| x.1*1e3).collect::<Vec<_>>()})
                    );
                    rows.push((r.wall_time, op_sum, xfer, pred_sum, ops));
                }
                let med = |f: &dyn Fn(&Rep) -> f64| {
                    let mut v: Vec<f64> = rows.iter().map(f).collect();
                    v.sort_by(f64::total_cmp);
                    v[v.len() / 2]
                };
                let band = |lo: usize, hi: usize| {
                    med(&|x| {
                        let s: Vec<&(f64, f64)> =
                            x.4.iter().skip(lo).take(hi.saturating_sub(lo)).collect();
                        let a: f64 = s.iter().map(|y| y.0).sum();
                        let p: f64 = s.iter().map(|y| y.1).sum();
                        if p > 0.0 { a / p } else { f64::NAN }
                    })
                };
                let (w, o, x, p) = (med(&|x| x.0), med(&|x| x.1), med(&|x| x.2), med(&|x| x.3));
                eprintln!(
                    "{name:<13} {dn:<4} {:<5} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} | {:.2} {:.2} {:.2} {:.2}",
                    if warm { "warm" } else { "cold" },
                    w * 1e3,
                    o * 1e3,
                    x * 1e3,
                    (w - o - x) * 1e3,
                    p * 1e3,
                    band(0, 1),
                    band(1, 4),
                    band(4, 16),
                    band(16, usize::MAX)
                );
            }
        }
    }
    Ok(())
}
