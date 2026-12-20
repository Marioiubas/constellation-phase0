//! `constellation calibrate` and `constellation bench`: per-device, per-op
//! measured times vs the cost model's predictions (made BEFORE each run),
//! with the prediction error. The cost model is judged on that error.

use crate::ctx::Global;
use clap::Args;
use constellation_core::{
    CalibrationOptions, DeviceId, Error, Graph, GraphBuilder, OpKind, Result, RunOptions,
    ScheduleMode, Shape, reference,
};
use std::process::ExitCode;

pub fn calibrate(g: &Global, full: bool, json: bool) -> Result<ExitCode> {
    let rt = g.runtime()?;
    let opts = if full {
        CalibrationOptions::default()
    } else {
        CalibrationOptions::quick()
    };
    let r = rt.calibrate(&opts)?;
    if json {
        let v = serde_json::json!({"calibration": r, "topology": rt.topology()});
        println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
        return Ok(ExitCode::SUCCESS);
    }
    let topo = rt.topology();
    println!(
        "calibrated {} device(s) in {:.1} ms",
        r.devices.len(),
        r.wall_time * 1e3
    );
    for d in &r.devices {
        let name = topo
            .device(d.device)
            .map_or("?".into(), |t| t.info.name.clone());
        println!("dev{} {name}: sync {:.1} us", d.device.0, d.sync * 1e6);
        if let Some(t) = topo.device(d.device) {
            println!(
                "  h2d {:.2} GB/s + {:.1} us, d2h {:.2} GB/s + {:.1} us (measured={})",
                t.h2d.bandwidth / 1e9,
                t.h2d.latency * 1e6,
                t.d2h.bandwidth / 1e9,
                t.d2h.latency * 1e6,
                t.h2d.measured
            );
        }
        for o in &d.ops {
            println!(
                "  {:<13} samples {:>3}  largest {:>9.3} ms  holdout MAPE {:>6.1}%",
                o.op.name(),
                o.samples,
                o.largest_mean * 1e3,
                o.holdout_mape * 100.0
            );
        }
    }
    Ok(ExitCode::SUCCESS)
}

#[derive(Args, Debug, Clone)]
pub struct BenchArgs {
    /// Element count for elementwise / reduce / softmax ops.
    #[arg(long, default_value_t = 1 << 20)]
    pub elems: u32,
    /// Matrix size N for matmul (N x N x N).
    #[arg(long, default_value_t = 256)]
    pub matrix: u32,
    /// Timed runs per (device, op).
    #[arg(long, default_value_t = 5)]
    pub repeats: u32,
    /// Ops to run (comma list of names); default all.
    #[arg(long)]
    pub ops: Option<String>,
    /// Skip the calibration before measuring (predictions then come from
    /// the seeded priors only).
    #[arg(long)]
    pub no_calibrate: bool,
    /// Calibrate at the quick unit-test sizes (max 64K elements / 64^2)
    /// instead of sizes bracketing the bench workload. Bench predictions are
    /// then extrapolations far outside the calibrated range.
    #[arg(long)]
    pub quick_calibrate: bool,
    /// Sustained-load measurement: keep the device busy this many ms
    /// before each calibration batch and before EACH timed bench run, so
    /// predictions and actuals both refer to sustained clocks. 0 = off
    /// (times then depend on how long the device had been idle).
    #[arg(long, default_value_t = 100)]
    pub heat_ms: u32,
    /// Ratio between consecutive calibration sizes (2 or 4). A denser
    /// grid resolves cache-size transitions; it costs calibration time.
    #[arg(long, default_value_t = 4)]
    pub grid_step: u32,
    #[arg(long)]
    pub json: bool,
}

/// Calibration sizes that BRACKET the bench workload without containing
/// it: every bench prediction is an interpolation inside the calibrated
/// range, never a fit to the very size being judged.
pub fn bracketing_calibration(a: &BenchArgs) -> CalibrationOptions {
    // Power-of-4 grid up to 2x the workload, minus anything within 25% of
    // it, so the bench size is always interpolated, never measured.
    let step = a.grid_step.clamp(2, 16);
    let grid = |lo: u32, target: u32, cap: u32| -> Vec<u32> {
        let mut v = Vec::new();
        let mut s = lo;
        let hi = target.saturating_mul(2).min(cap);
        while s <= hi {
            let r = f64::from(s) / f64::from(target.max(1));
            if !(0.75..=1.25).contains(&r) {
                v.push(s);
            }
            s = s.saturating_mul(step);
            if s == u32::MAX {
                break;
            }
        }
        if v.last().is_none_or(|&l| l < target) {
            v.push(hi.max(target + target / 2 + 1));
        }
        v
    };
    CalibrationOptions {
        sizes: grid(1 << 10, a.elems.max(64), u32::MAX / 2),
        matrix_sizes: grid(16, a.matrix.max(8), 2048),
        repeats: 3,
        transfer_sizes: vec![4 << 10, 256 << 10, 4 << 20],
        ops: Vec::new(),
        heat_ms: a.heat_ms,
    }
}

/// A one-node graph for `op` at the bench sizes.
pub fn single_op_graph(op: OpKind, elems: u32, n: u32) -> Result<Graph> {
    let mut b = GraphBuilder::new();
    let v = Shape::vector(elems);
    let out = match op {
        OpKind::Fill => b.fill(v, 1.5)?,
        OpKind::Copy => {
            let x = b.input("x", v)?;
            b.copy(x)?
        }
        OpKind::Relu => {
            let x = b.input("x", v)?;
            b.relu(x)?
        }
        OpKind::Scale => {
            let x = b.input("x", v)?;
            b.scale(x, 0.5)?
        }
        OpKind::ReduceSum => {
            let x = b.input("x", v)?;
            b.reduce_sum(x)?
        }
        OpKind::Add | OpKind::Mul | OpKind::Saxpy => {
            let x = b.input("x", v.clone())?;
            let y = b.input("y", v)?;
            match op {
                OpKind::Add => b.add(x, y)?,
                OpKind::Mul => b.mul(x, y)?,
                _ => b.saxpy(2.0, x, y)?,
            }
        }
        OpKind::SoftmaxRows => {
            let cols = 256.min(elems.max(1));
            let x = b.input("x", Shape::matrix((elems / cols).max(1), cols))?;
            b.softmax_rows(x)?
        }
        OpKind::Matmul => {
            let x = b.input("a", Shape::matrix(n, n))?;
            let y = b.input("b", Shape::matrix(n, n))?;
            b.matmul(x, y)?
        }
    };
    b.output(out)?;
    b.build()
}

#[derive(Debug, Clone, serde::Serialize)]
struct Row {
    device: u32,
    device_name: String,
    op: &'static str,
    runs: u32,
    predicted_ms: f64,
    actual_ms: f64,
    mape_pct: f64,
    bias_pct: f64,
    /// Coefficient of variation of the measured times (run-to-run noise).
    cv_pct: f64,
    /// MAPE of an oracle that always predicts the median measured time: a
    /// run-to-run noise REFERENCE, not a strict lower bound (under relative
    /// error a few very short outlier runs can inflate it past what a
    /// fitted model achieves).
    floor_mape_pct: f64,
    correct: bool,
    /// Prediction made from calibration alone (before this size was ever
    /// run), relative to the median measured time, in %: the pure
    /// interpolation error.
    interp_err_pct: f64,
    /// Per timed run: (predicted ms, actual ms), in run order (JSON only).
    per_run_ms: Vec<(f64, f64)>,
}

pub fn bench(g: &Global, a: &BenchArgs) -> Result<ExitCode> {
    let rt = g.runtime()?;
    if !a.no_calibrate {
        let opts = if a.quick_calibrate {
            CalibrationOptions {
                heat_ms: a.heat_ms,
                ..CalibrationOptions::quick()
            }
        } else {
            bracketing_calibration(a)
        };
        rt.calibrate(&opts)?;
    }
    let ops: Vec<OpKind> = match &a.ops {
        None => OpKind::ALL.to_vec(),
        Some(s) => s
            .split(',')
            .map(|x| {
                OpKind::ALL
                    .into_iter()
                    .find(|k| k.name() == x.trim())
                    .ok_or_else(|| Error::InvalidArgument(format!("unknown op {x:?}")))
            })
            .collect::<Result<_>>()?,
    };
    let repeats = a.repeats.max(1);
    let mut rows = Vec::new();
    for slot in rt.devices() {
        for &op in &ops {
            if !slot.device.supports(op) {
                continue;
            }
            rows.push(bench_one(&rt, slot.id, op, a, repeats)?);
        }
    }
    let all_ok = rows.iter().all(|r| r.correct);
    if a.json {
        let v = serde_json::json!({"rows": rows, "cost_report": rt.cost_report()});
        println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
    } else {
        println!(
            "{:<5} {:<24} {:<13} {:>4} {:>11} {:>11} {:>8} {:>8} {:>7} {:>8} {:<7}",
            "dev",
            "name",
            "op",
            "runs",
            "pred_ms",
            "actual_ms",
            "mape%",
            "bias%",
            "cv%",
            "noise%",
            "result"
        );
        for r in &rows {
            println!(
                "{:<5} {:<24} {:<13} {:>4} {:>11.4} {:>11.4} {:>8.1} {:>8.1} {:>7.1} {:>8.1} {:>+8.1} {:<7}",
                format!("dev{}", r.device),
                r.device_name.chars().take(24).collect::<String>(),
                r.op,
                r.runs,
                r.predicted_ms,
                r.actual_ms,
                r.mape_pct,
                r.bias_pct,
                r.cv_pct,
                r.floor_mape_pct,
                r.interp_err_pct,
                if r.correct { "ok" } else { "WRONG" }
            );
        }
        let mut by_dev: std::collections::BTreeMap<u32, (u32, f64, f64, f64, f64)> =
            Default::default();
        for r in &rows {
            let s = by_dev.entry(r.device).or_default();
            s.0 += 1;
            s.1 += r.mape_pct;
            s.2 += r.bias_pct;
            s.3 = s.3.max(r.mape_pct);
            s.4 += r.floor_mape_pct;
        }
        println!("bench prediction error (predicted before each run, sizes not calibrated):");
        for (d, (n, m, b, mx, fl)) in by_dev {
            let nn = f64::from(n.max(1));
            println!(
                "  dev{d}: ops={n} mean MAPE {:.1}% mean bias {:+.1}% worst op {:.1}% | median-oracle (noise ref) {:.1}%",
                m / nn,
                b / nn,
                mx,
                fl / nn
            );
        }
        let rep = rt.cost_report();
        println!(
            "cost model online error over every observation (calibration + bench); \
             fitted = predicted from a fit, prior = before any observation:"
        );
        let mut per_dev: std::collections::BTreeMap<u32, (u32, f64, f64, f64, u32, f64)> =
            Default::default();
        for e in &rep.compute {
            let k = e.device.map_or(u32::MAX, |d| d.0);
            let s = per_dev.entry(k).or_default();
            let n = f64::from(e.count);
            s.0 += e.count;
            s.1 += e.mape * n;
            s.2 += e.bias * n;
            s.3 = s.3.max(e.max_abs_rel);
            s.4 += e.cold_count;
            s.5 += e.cold_mape * f64::from(e.cold_count);
        }
        for (d, (n, m, b, mx, cn, cm)) in per_dev {
            let nn = f64::from(n.max(1));
            println!(
                "  compute dev{d}: fitted n={n} MAPE {:.1}% bias {:+.1}% max {:.1}% | prior n={cn} MAPE {:.1}%",
                m / nn * 100.0,
                b / nn * 100.0,
                mx * 100.0,
                cm / f64::from(cn.max(1)) * 100.0
            );
        }
        let loc = |l: &Option<constellation_core::Location>| match l {
            Some(constellation_core::Location::Device(d)) => format!("dev{}", d.0),
            Some(constellation_core::Location::Host) => "host".into(),
            None => "*".into(),
        };
        for e in &rep.transfer {
            println!(
                "  transfer {} -> {}: fitted n={} MAPE {:.1}% bias {:+.1}% | prior n={} MAPE {:.1}%",
                loc(&e.from),
                loc(&e.to),
                e.count,
                e.mape * 100.0,
                e.bias * 100.0,
                e.cold_count,
                e.cold_mape * 100.0
            );
        }
    }
    Ok(if all_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(3)
    })
}

fn bench_one(
    rt: &constellation_core::Runtime,
    dev: DeviceId,
    op: OpKind,
    a: &BenchArgs,
    repeats: u32,
) -> Result<Row> {
    let graph = single_op_graph(op, a.elems, a.matrix)?;
    let inputs = crate::demo::inputs(&graph, 11);
    let opts = RunOptions {
        mode: Some(ScheduleMode::SingleDevice(dev)),
        devices: Some(vec![dev]),
        ..RunOptions::default()
    };
    let (mut pred, mut act, mut mape, mut bias) = (0.0, 0.0, 0.0, 0.0);
    let mut actuals: Vec<f64> = Vec::with_capacity(repeats as usize);
    let mut per_run: Vec<(f64, f64)> = Vec::with_capacity(repeats as usize);
    let mut pred0 = 0.0;
    let mut correct = true;
    let heat_dur = std::time::Duration::from_millis(u64::from(a.heat_ms));
    for i in 0..=repeats {
        if i > 0
            && a.heat_ms > 0
            && let Some(s) = rt.device(dev)
        {
            constellation_core::calibrate::heat(s.device.as_ref(), heat_dur)?;
        }
        let res = rt.run_with(&graph, &inputs, &opts)?;
        if i == 0 {
            // Its prediction was made at plan time, before any run at this
            // size: keep it to judge interpolation from calibration alone.
            pred0 = res.report.nodes.first().map_or(0.0, |n| n.predicted.mean);
            // Warm-up (kernel compile / pipeline creation): verify only.
            let want = reference::run_graph(&graph, &inputs)?;
            let node = &graph.nodes[0];
            let ins: Vec<&[f32]> = node.inputs.iter().map(|t| inputs[t].as_slice()).collect();
            let (rtol, atol) = reference::tolerance_for(
                &node.op,
                graph.dims(node.id),
                &ins,
                reference::Accumulation::Strided256,
            );
            let t = graph.outputs[0];
            correct = reference::allclose(&res.outputs[&t], &want[&t], rtol, atol);
            continue;
        }
        let n = res
            .report
            .nodes
            .first()
            .ok_or_else(|| Error::Internal("no node timing".into()))?;
        pred += n.predicted.mean;
        act += n.actual;
        actuals.push(n.actual);
        per_run.push((n.predicted.mean * 1e3, n.actual * 1e3));
        if n.actual > 0.0 {
            let rel = (n.predicted.mean - n.actual) / n.actual;
            mape += rel.abs();
            bias += rel;
        }
    }
    let r = repeats as f64;
    let (cv_pct, floor_mape_pct) = noise_floor(&actuals);
    let interp_err_pct = {
        let mut v: Vec<f64> = actuals.iter().copied().filter(|x| *x > 0.0).collect();
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2)
            .map_or(0.0, |&med| (pred0 - med) / med * 100.0)
    };
    let name = rt
        .device(dev)
        .map_or("?".into(), |s| s.device.info().name.clone());
    Ok(Row {
        device: dev.0,
        device_name: name,
        op: op.name(),
        runs: repeats,
        predicted_ms: pred / r * 1e3,
        actual_ms: act / r * 1e3,
        mape_pct: mape / r * 100.0,
        bias_pct: bias / r * 100.0,
        cv_pct,
        floor_mape_pct,
        correct,
        interp_err_pct,
        per_run_ms: per_run,
    })
}

/// (CV %, MAPE % of the median predictor) over positive samples.
fn noise_floor(xs: &[f64]) -> (f64, f64) {
    let mut v: Vec<f64> = xs.iter().copied().filter(|x| *x > 0.0).collect();
    if v.is_empty() {
        return (0.0, 0.0);
    }
    v.sort_by(f64::total_cmp);
    let med = v[v.len() / 2];
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    let floor = v.iter().map(|x| ((med - x) / x).abs()).sum::<f64>() / n;
    (var.sqrt() / mean * 100.0, floor * 100.0)
}
