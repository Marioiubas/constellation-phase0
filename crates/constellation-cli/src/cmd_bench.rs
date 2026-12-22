//! `constellation calibrate` and `constellation bench`: per-device, per-op
//! measured times vs the cost model's predictions (made BEFORE each run),
//! with the prediction error. The cost model is judged on that error.

use crate::ctx::Global;
use clap::Args;
use constellation_core::{
    CalibrationOptions, CalibrationReport, ClockState, DeviceId, Error, Graph, GraphBuilder,
    OpKind, Result, RunOptions, ScheduleMode, Shape, reference,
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
    let code = if warn_failures(&r) {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    };
    if json {
        let v = serde_json::json!({"calibration": r, "topology": rt.topology()});
        println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
        return Ok(code);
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
    Ok(code)
}

/// Report devices whose calibration failed on stderr (`Runtime::calibrate`
/// returns `Ok` for them). True if there were any.
pub fn warn_failures(r: &CalibrationReport) -> bool {
    for f in &r.failures {
        let q = if f.quarantined { " (quarantined)" } else { "" };
        eprintln!("calibration failed on {}{q}: {}", f.device, f.error);
    }
    !r.failures.is_empty()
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
    #[arg(long, default_value_t = 500)]
    pub heat_ms: u32,
    /// Ratio between consecutive calibration sizes (2 or 4). A denser
    /// grid resolves cache-size transitions; it costs calibration time.
    #[arg(long, default_value_t = 4)]
    pub grid_step: u32,
    /// Clock regime(s) to measure: `warm` (heat before every run, see
    /// --heat-ms), `cold` (idle --cold-gap-ms before every run), `cooling`
    /// (heat, then idle --cool-gap-ms), `both` (cold+warm) or `all`.
    /// Calibration covers the same regime(s); runs alternate between them.
    #[arg(long, default_value = "warm", value_parser = ["warm", "cold", "cooling", "both", "all"])]
    pub regime: String,
    /// Idle between heating and the run in the `cooling` regime.
    #[arg(long, default_value_t = 20)]
    pub cool_gap_ms: u32,
    /// Clock-state tracker parameters: `kind` (per device kind, fitted to
    /// the duty probe) or `v1` (pass-4 single-probe fit, no Cooling state).
    #[arg(long, default_value = "kind", value_parser = ["kind", "v1"])]
    pub heat_model: String,
    /// Idle before each cold-regime run and each cold calibration sample.
    #[arg(long, default_value_t = 250)]
    pub cold_gap_ms: u32,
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
        cold_gap_ms: 0,
    }
}

/// The regimes selected by `--regime`, cold first.
fn regimes(a: &BenchArgs) -> Vec<ClockState> {
    match a.regime.as_str() {
        "cold" => vec![ClockState::Cold],
        "cooling" => vec![ClockState::Cooling],
        "both" => vec![ClockState::Cold, ClockState::Warm],
        "all" => ClockState::ALL.to_vec(),
        _ => vec![ClockState::Warm],
    }
}

/// Calibration options for one regime.
fn regime_calibration(
    base: CalibrationOptions,
    a: &BenchArgs,
    st: ClockState,
) -> CalibrationOptions {
    match st {
        ClockState::Warm => CalibrationOptions {
            heat_ms: a.heat_ms,
            cold_gap_ms: 0,
            ..base
        },
        ClockState::Cold => CalibrationOptions {
            heat_ms: 0,
            cold_gap_ms: a.cold_gap_ms,
            ..base
        },
        ClockState::Cooling => CalibrationOptions {
            heat_ms: a.heat_ms,
            cold_gap_ms: a.cool_gap_ms,
            ..base
        },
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
    /// Regime the runs were prepared for (`cold` / `warm`).
    regime: &'static str,
    /// Runs whose plan assumed the regime's clock state (the tracker can
    /// disagree, e.g. a long op warming the device during a cold run).
    state_hits: u32,
    /// State-blind prediction (the same model without the clock-state
    /// input), made before each run: mean, MAPE, bias.
    blind_ms: f64,
    blind_mape_pct: f64,
    blind_bias_pct: f64,
}

pub fn bench(g: &Global, a: &BenchArgs) -> Result<ExitCode> {
    let rt = g.runtime()?;
    if a.heat_model == "v1" {
        for s in rt.devices() {
            rt.set_heat_params(s.id, constellation_core::HeatParams::v1());
        }
    }
    let regs = regimes(a);
    if !a.no_calibrate {
        for &st in &regs {
            let base = if a.quick_calibrate {
                CalibrationOptions::quick()
            } else {
                bracketing_calibration(a)
            };
            warn_failures(&rt.calibrate(&regime_calibration(base, a, st))?);
        }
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
            rows.extend(bench_one(&rt, slot.id, op, a, repeats, &regs)?);
        }
    }
    let all_ok = rows.iter().all(|r| r.correct);
    if a.json {
        let v = serde_json::json!({"rows": rows, "cost_report": rt.cost_report()});
        println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
    } else {
        println!(
            "{:<5} {:<7} {:<13} {:>4} {:>11} {:>11} {:>8} {:>8} {:>7} {:>8} {:>8} {:>11} {:>8} {:<7}",
            "dev",
            "state",
            "op",
            "runs",
            "pred_ms",
            "actual_ms",
            "mape%",
            "bias%",
            "cv%",
            "noise%",
            "interp%",
            "blind_ms",
            "blind%",
            "result"
        );
        for r in &rows {
            println!(
                "{:<5} {:<7} {:<13} {:>4} {:>11.4} {:>11.4} {:>8.1} {:>8.1} {:>7.1} {:>8.1} {:>+8.1} {:>11.4} {:>8.1} {:<7}",
                format!("dev{}", r.device),
                r.regime,
                r.op,
                r.runs,
                r.predicted_ms,
                r.actual_ms,
                r.mape_pct,
                r.bias_pct,
                r.cv_pct,
                r.floor_mape_pct,
                r.interp_err_pct,
                r.blind_ms,
                r.blind_mape_pct,
                if r.correct { "ok" } else { "WRONG" }
            );
        }
        print_state_summary(&rows);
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

/// Per (device, regime) clock-state-aware vs state-blind error, and per
/// (regime, op) whether each model ranks the devices like the measurement.
fn print_state_summary(rows: &[Row]) {
    // (ops, aware MAPE sum, blind MAPE sum, state hits, runs)
    type Sums = (u32, f64, f64, u32, u32);
    let mut agg: std::collections::BTreeMap<(u32, &str), Sums> = Default::default();
    for r in rows {
        let s = agg.entry((r.device, r.regime)).or_default();
        s.0 += 1;
        s.1 += r.mape_pct;
        s.2 += r.blind_mape_pct;
        s.3 += r.state_hits;
        s.4 += r.runs;
    }
    println!("clock-state input (mean per-op bench MAPE, predicted before each run):");
    for ((d, reg), (n, aw, bl, hits, runs)) in agg {
        let nn = f64::from(n.max(1));
        println!(
            "  dev{d} {reg}: state-aware {:.1}%  state-blind {:.1}%  (plan assumed {reg} in {hits}/{runs} runs)",
            aw / nn,
            bl / nn
        );
    }
    // Every assignment of a regime to each device (dev0=cold dev1=warm,
    // ...): which device is faster for the op, measured vs predicted.
    let mut devs: Vec<u32> = rows.iter().map(|r| r.device).collect();
    devs.sort_unstable();
    devs.dedup();
    let mut regs: Vec<&str> = rows.iter().map(|r| r.regime).collect();
    regs.sort_unstable();
    regs.dedup();
    let mut ops: Vec<&str> = rows.iter().map(|r| r.op).collect();
    ops.sort_unstable();
    ops.dedup();
    if devs.len() < 2 {
        return;
    }
    let mut assigns: Vec<Vec<&str>> = vec![Vec::new()];
    for _ in &devs {
        assigns = assigns
            .into_iter()
            .flat_map(|a| {
                regs.iter().map(move |r| {
                    let mut b = a.clone();
                    b.push(*r);
                    b
                })
            })
            .collect();
    }
    println!(
        "faster device per op (compute only) for each device state: \
         measured | state-aware | state-blind  [wrong picks]"
    );
    for asg in &assigns {
        let label: Vec<String> = devs
            .iter()
            .zip(asg)
            .map(|(d, r)| format!("dev{d}={r}"))
            .collect();
        let (mut wa, mut wb, mut n) = (0, 0, 0);
        let mut lines = Vec::new();
        for &op in &ops {
            let rs: Vec<&Row> = devs
                .iter()
                .zip(asg)
                .filter_map(|(d, r)| {
                    rows.iter()
                        .find(|x| x.device == *d && x.regime == *r && x.op == op)
                })
                .collect();
            if rs.len() < 2 {
                continue;
            }
            let pick = |f: &dyn Fn(&Row) -> f64| {
                rs.iter()
                    .min_by(|a, b| f(a).total_cmp(&f(b)))
                    .map_or(u32::MAX, |r| r.device)
            };
            let m = pick(&|r| r.actual_ms);
            let aw = pick(&|r| r.predicted_ms);
            let bl = pick(&|r| r.blind_ms);
            n += 1;
            wa += u32::from(aw != m);
            wb += u32::from(bl != m);
            lines.push(format!(
                "    {op:<13} dev{m} | dev{aw}{} | dev{bl}{}",
                if aw == m { "" } else { " WRONG" },
                if bl == m { "" } else { " WRONG" }
            ));
        }
        println!(
            "  {}: {n} ops, wrong picks state-aware {wa}, state-blind {wb}",
            label.join(" ")
        );
        for l in lines {
            println!("{l}");
        }
    }
}

/// Per-regime accumulators for [`bench_one`].
#[derive(Default)]
struct Acc {
    pred: f64,
    act: f64,
    mape: f64,
    bias: f64,
    blind: f64,
    blind_mape: f64,
    blind_bias: f64,
    hits: u32,
    /// Predicted before the warm-up: calibration alone, no run of this size.
    pred0: f64,
    actuals: Vec<f64>,
    per_run: Vec<(f64, f64)>,
}

/// Time `op` on `dev`: one verified warm-up, then `repeats` runs per
/// regime, the regimes ALTERNATING run by run (so the state-blind model
/// sees a mixed history, as a real mixed workload would give it). One row
/// per regime.
fn bench_one(
    rt: &constellation_core::Runtime,
    dev: DeviceId,
    op: OpKind,
    a: &BenchArgs,
    repeats: u32,
    regs: &[ClockState],
) -> Result<Vec<Row>> {
    let graph = single_op_graph(op, a.elems, a.matrix)?;
    let inputs = crate::demo::inputs(&graph, 11);
    let opts = RunOptions {
        mode: Some(ScheduleMode::SingleDevice(dev)),
        devices: Some(vec![dev]),
        ..RunOptions::default()
    };
    let heat_dur = std::time::Duration::from_millis(u64::from(a.heat_ms));
    let gap = std::time::Duration::from_millis(u64::from(a.cold_gap_ms));
    let cool = std::time::Duration::from_millis(u64::from(a.cool_gap_ms));
    let prep = |st: ClockState| -> Result<()> {
        match st {
            ClockState::Warm if a.heat_ms > 0 => {
                rt.heat(dev, heat_dur)?;
            }
            ClockState::Cooling => {
                if a.heat_ms > 0 {
                    rt.heat(dev, heat_dur)?;
                }
                std::thread::sleep(cool);
            }
            ClockState::Cold if !gap.is_zero() => std::thread::sleep(gap),
            _ => {}
        }
        Ok(())
    };
    let node0 = &graph.nodes[0];
    let dims0 = graph.dims(node0.id);
    // Before the warm-up, which already teaches the model this exact size.
    let mut acc: Vec<Acc> = regs
        .iter()
        .map(|&st| Acc {
            pred0: rt.predict_compute(dev, &node0.op, dims0, Some(st)).mean,
            ..Acc::default()
        })
        .collect();
    // Warm-up (kernel compile / pipeline creation): verify only.
    prep(regs[0])?;
    let res = rt.run_with(&graph, &inputs, &opts)?;
    let want = reference::run_graph(&graph, &inputs)?;
    let ins: Vec<&[f32]> = node0.inputs.iter().map(|t| inputs[t].as_slice()).collect();
    let (rtol, atol) =
        reference::tolerance_for(&node0.op, dims0, &ins, reference::Accumulation::Strided256);
    let t = graph.outputs[0];
    let correct = reference::allclose(&res.outputs[&t], &want[&t], rtol, atol);
    for _ in 0..repeats {
        for (k, &st) in regs.iter().enumerate() {
            prep(st)?;
            let bp = rt.predict_compute(dev, &node0.op, dims0, None).mean;
            let res = rt.run_with(&graph, &inputs, &opts)?;
            let n = res
                .report
                .nodes
                .first()
                .ok_or_else(|| Error::Internal("no node timing".into()))?;
            let c = &mut acc[k];
            c.pred += n.predicted.mean;
            c.act += n.actual;
            c.actuals.push(n.actual);
            c.per_run.push((n.predicted.mean * 1e3, n.actual * 1e3));
            if res.report.plan.placements.first().and_then(|p| p.clock) == Some(st) {
                c.hits += 1;
            }
            c.blind += bp;
            if n.actual > 0.0 {
                let rel = (n.predicted.mean - n.actual) / n.actual;
                c.mape += rel.abs();
                c.bias += rel;
                let rel = (bp - n.actual) / n.actual;
                c.blind_mape += rel.abs();
                c.blind_bias += rel;
            }
        }
    }
    let r = f64::from(repeats);
    let name = rt
        .device(dev)
        .map_or("?".into(), |s| s.device.info().name.clone());
    Ok(regs
        .iter()
        .zip(acc)
        .map(|(&st, c)| {
            let (cv_pct, floor_mape_pct) = noise_floor(&c.actuals);
            let interp_err_pct = {
                let mut v: Vec<f64> = c.actuals.iter().copied().filter(|x| *x > 0.0).collect();
                v.sort_by(f64::total_cmp);
                median_sorted(&v).map_or(0.0, |med| (c.pred0 - med) / med * 100.0)
            };
            Row {
                device: dev.0,
                device_name: name.clone(),
                op: op.name(),
                runs: repeats,
                predicted_ms: c.pred / r * 1e3,
                actual_ms: c.act / r * 1e3,
                mape_pct: c.mape / r * 100.0,
                bias_pct: c.bias / r * 100.0,
                cv_pct,
                floor_mape_pct,
                correct,
                interp_err_pct,
                per_run_ms: c.per_run,
                regime: st.name(),
                state_hits: c.hits,
                blind_ms: c.blind / r * 1e3,
                blind_mape_pct: c.blind_mape / r * 100.0,
                blind_bias_pct: c.blind_bias / r * 100.0,
            }
        })
        .collect())
}

fn median_sorted(v: &[f64]) -> Option<f64> {
    let hi = *v.get(v.len() / 2)?;
    Some(if v.len().is_multiple_of(2) {
        (v[v.len() / 2 - 1] + hi) / 2.0
    } else {
        hi
    })
}

/// (CV %, MAPE % of the median predictor) over positive samples.
fn noise_floor(xs: &[f64]) -> (f64, f64) {
    let mut v: Vec<f64> = xs.iter().copied().filter(|x| *x > 0.0).collect();
    v.sort_by(f64::total_cmp);
    let Some(med) = median_sorted(&v) else {
        return (0.0, 0.0);
    };
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    let floor = v.iter().map(|x| ((med - x) / x).abs()).sum::<f64>() / n;
    (var.sqrt() / mean * 100.0, floor * 100.0)
}

#[cfg(test)]
mod tests {
    use super::median_sorted;

    #[test]
    fn median_of_even_and_odd_counts() {
        assert_eq!(median_sorted(&[]), None);
        assert_eq!(median_sorted(&[1.0, 2.0, 9.0]), Some(2.0));
        assert_eq!(median_sorted(&[1.0, 2.0, 4.0, 9.0]), Some(3.0));
    }
}
