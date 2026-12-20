//! Controlled estimator comparison, data collection (compute track).
//!
//! Collects RAW single-op kernel timings on every Metal and CPU device, for
//! a calibration size grid and a disjoint held-out size grid, under two
//! protocol states, so that every candidate estimator (median, mean,
//! trimmed mean; pooled or conditional on clock state) can later be built
//! from the SAME samples and scored on the SAME held-out runs by
//! `python/experiments/estimator_eval.py`. Nothing is fitted here.
//!
//! Protocol (fixed before any data was collected):
//! * ops and sizes (work feature = flops + bytes moved, as in the cost model)
//!   - matmul n x n x n: calibration n in {128, 256, 512, 1024},
//!     held-out n in {181, 362, 724} (geometric midpoints, other buckets)
//!   - add on n elements: calibration n in {2^18, 2^20, 2^22, 2^24},
//!     held-out n in {2^19, 2^21, 2^23}
//! * states, applied to the measured device before EACH run:
//!   - cold: idle COLD_MS (300 ms; the admission probe's cold condition)
//!   - warm: idle COLD_MS, then heat the device HEAT_MS (500 ms)
//!     The runtime heat tracker's state at run start is recorded alongside
//!     (`tracked`); the protocol state is `proto`.
//! * reps: CAL_REPS (17) per calibration cell, HELD_REPS (11) per held-out
//!   cell; cell = (device, op, size, proto state)
//! * order: rep-major; within a rep every cell once, calibration and
//!   held-out cells interleaved, the cell order rotated by one each rep, so
//!   drift and load spread evenly over all cells and both sample sets
//! * each run: a one-op graph pinned to the device via `Runtime::run_with`
//!   (the execution path admission decisions are made for); `actual` is the
//!   executor's per-node kernel time, `wall` the whole run
//!
//! cargo run --release -p constellation-cli --example estimator_probe > raw.jsonl
//! Env: CAL_REPS (17), HELD_REPS (11), COLD_MS (300), HEAT_MS (500).
//! Output: one JSON line per run on stdout, progress on stderr.

use constellation_core::reference::test_data;
use constellation_core::{
    BackendKind, ClockState, DeviceId, Graph, GraphBuilder, HostTensors, Result, RunOptions,
    Runtime, RuntimeConfig, Shape,
};
use std::time::{Duration, Instant};

fn env(k: &str, d: u64) -> u64 {
    std::env::var(k)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(d)
}

fn graph(op: &str, n: u32) -> Graph {
    let mut g = GraphBuilder::new();
    let o = if op == "matmul" {
        let a = g.input("a", Shape::matrix(n, n)).unwrap();
        let b = g.input("b", Shape::matrix(n, n)).unwrap();
        g.matmul(a, b).unwrap()
    } else {
        let a = g.input("a", Shape::vector(n)).unwrap();
        let b = g.input("b", Shape::vector(n)).unwrap();
        g.add(a, b).unwrap()
    };
    g.output(o).unwrap();
    g.build().unwrap()
}

fn inputs(g: &Graph) -> HostTensors {
    g.inputs
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let n = g.tensor(t).shape.numel() as usize;
            (t, test_data(n, 31 + i as u64))
        })
        .collect()
}

struct Cell {
    set: &'static str,
    dev: DeviceId,
    backend: &'static str,
    op: &'static str,
    n: u32,
    proto: &'static str,
    g: Graph,
    ins: HostTensors,
    work: f64,
}

fn main() -> Result<()> {
    let cal_reps = env("CAL_REPS", 17) as usize;
    let held_reps = env("HELD_REPS", 11) as usize;
    let cold = Duration::from_millis(env("COLD_MS", 300));
    let heat = Duration::from_millis(env("HEAT_MS", 500));
    let rt = Runtime::new(
        &constellation_ffi::default_registry(),
        RuntimeConfig {
            only_backends: Some(vec![BackendKind::Metal, BackendKind::Cpu]),
            ..Default::default()
        },
    )?;
    let devs: Vec<(DeviceId, &'static str)> = rt
        .devices()
        .iter()
        .filter_map(|s| match s.device.info().backend {
            BackendKind::Metal => Some((s.id, "metal")),
            BackendKind::Cpu => Some((s.id, "cpu")),
            _ => None,
        })
        .collect();
    let sizes: [(&str, &str, &[u32]); 4] = [
        ("cal", "matmul", &[128, 256, 512, 1024]),
        ("held", "matmul", &[181, 362, 724]),
        ("cal", "add", &[1 << 18, 1 << 20, 1 << 22, 1 << 24]),
        ("held", "add", &[1 << 19, 1 << 21, 1 << 23]),
    ];
    let mut cells = Vec::new();
    for &(dev, backend) in &devs {
        for &(set, op, ns) in &sizes {
            for &n in ns {
                for proto in ["cold", "warm"] {
                    let g = graph(op, n);
                    let node = &g.nodes[0];
                    let d = g.dims(node.id);
                    let work = node.op.flops(d) + node.op.bytes_moved(d);
                    let ins = inputs(&g);
                    cells.push(Cell {
                        set,
                        dev,
                        backend,
                        op,
                        n,
                        proto,
                        g,
                        ins,
                        work,
                    });
                }
            }
        }
    }
    let t0 = Instant::now();
    let max_reps = cal_reps.max(held_reps);
    let mut seq = 0u64;
    for rep in 0..max_reps {
        let nc = cells.len();
        for j in 0..nc {
            let c = &cells[(j + rep) % nc];
            let reps = if c.set == "cal" { cal_reps } else { held_reps };
            if rep >= reps {
                continue;
            }
            let prep_start = Instant::now();
            std::thread::sleep(cold);
            if c.proto == "warm" {
                rt.heat_devices(&[c.dev], heat)?;
            }
            let prep = prep_start.elapsed().as_secs_f64();
            let tracked = match rt.clock_state(c.dev) {
                Some(ClockState::Cold) => "cold",
                Some(ClockState::Cooling) => "cooling",
                Some(ClockState::Warm) => "warm",
                None => "none",
            };
            let opts = RunOptions {
                pinned: c.g.nodes.iter().map(|n| (n.id, c.dev)).collect(),
                ..RunOptions::default()
            };
            let w = Instant::now();
            let res = rt.run_with(&c.g, &c.ins, &opts)?;
            let wall = w.elapsed().as_secs_f64();
            let actual = res.report.nodes[0].actual;
            println!(
                "{}",
                serde_json::json!({
                    "seq": seq, "rep": rep, "t": t0.elapsed().as_secs_f64(),
                    "set": c.set, "device": c.backend, "op": c.op, "n": c.n,
                    "work": c.work, "proto": c.proto, "tracked": tracked,
                    "actual": actual, "wall": wall, "prep": prep,
                })
            );
            seq += 1;
        }
        eprintln!(
            "rep {rep}/{max_reps} done, {:.0}s, load {:?}",
            t0.elapsed().as_secs_f64(),
            loadavg()
        );
    }
    Ok(())
}

fn loadavg() -> Option<f64> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}
