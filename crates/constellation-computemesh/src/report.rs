//! Human-readable run report (`out/report.txt`, CLI `demo`/`run`): per
//! device timings, cost-model predictions vs measurements and their error.
//! The cost model is judged on prediction error, never on utilization.

use constellation_core::{DeviceId, ExecutionReport, Location};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Prediction error of one group of samples.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ErrorSummary {
    pub count: u32,
    pub predicted: f64,
    pub actual: f64,
    /// Mean absolute percentage error over samples with `actual > 0`.
    pub mape: f64,
    /// Mean signed relative error `(pred - actual) / actual`.
    pub bias: f64,
    /// Samples behind `mape` and `bias` (`actual > 0`).
    measurable: u32,
}

impl ErrorSummary {
    fn add(&mut self, predicted: f64, actual: f64) {
        self.count += 1;
        self.predicted += predicted;
        self.actual += actual;
        if actual > 0.0 {
            let rel = (predicted - actual) / actual;
            self.measurable += 1;
            let n = self.measurable as f64;
            self.mape += (rel.abs() - self.mape) / n;
            self.bias += (rel - self.bias) / n;
        }
    }
}

/// Per-device compute error (from node timings).
pub fn compute_errors(r: &ExecutionReport) -> BTreeMap<DeviceId, ErrorSummary> {
    let mut m: BTreeMap<DeviceId, ErrorSummary> = BTreeMap::new();
    for n in &r.nodes {
        m.entry(n.device)
            .or_default()
            .add(n.predicted.mean, n.actual);
    }
    m
}

/// Transfer error over every move (host legs included).
pub fn transfer_errors(r: &ExecutionReport) -> ErrorSummary {
    let mut s = ErrorSummary::default();
    for t in &r.transfers {
        s.add(t.predicted, t.actual);
    }
    s
}

fn loc(l: &Location) -> String {
    match l {
        Location::Host => "host".into(),
        Location::Device(d) => format!("dev{}", d.0),
    }
}

fn ms(s: f64) -> String {
    format!("{:.3}", s * 1e3)
}

/// Render the report as plain text.
pub fn render(r: &ExecutionReport) -> String {
    let mut o = String::new();
    let d = &r.plan.decision;
    let _ = writeln!(
        o,
        "plan: {} node(s) on {} device(s){}; decision {:?} admitted={} net_mean={}ms net_lcb={}ms threshold={}ms",
        r.plan.placements.len(),
        r.plan.devices_used().len(),
        if r.plan.is_heterogeneous() {
            " (heterogeneous)"
        } else {
            ""
        },
        d.reason,
        d.admitted,
        ms(d.net_mean),
        ms(d.net_lcb),
        ms(d.threshold),
    );
    let _ = writeln!(
        o,
        "predicted makespan {}ms (baseline dev{} {}ms); wall {}ms",
        ms(r.plan.makespan.mean),
        r.plan.baseline.device.0,
        ms(r.plan.baseline.makespan.mean),
        ms(r.wall_time),
    );
    let errs = compute_errors(r);
    let _ = writeln!(
        o,
        "{:<5} {:<8} {:<28} {:>5} {:>11} {:>11} {:>8} {:>8} {:>10} {:>10} {:>10}",
        "dev",
        "backend",
        "name",
        "nodes",
        "pred_ms",
        "actual_ms",
        "mape%",
        "bias%",
        "bytes_in",
        "bytes_out",
        "peak_B"
    );
    for s in &r.devices {
        let e = errs.get(&s.device).copied().unwrap_or_default();
        let name: String = s.name.chars().take(28).collect();
        let _ = writeln!(
            o,
            "{:<5} {:<8} {:<28} {:>5} {:>11} {:>11} {:>8.1} {:>8.1} {:>10} {:>10} {:>10}{}",
            format!("dev{}", s.device.0),
            s.backend.name(),
            name,
            s.nodes,
            ms(s.predicted_busy),
            ms(s.busy),
            e.mape * 100.0,
            e.bias * 100.0,
            s.bytes_in,
            s.bytes_out,
            s.peak_bytes,
            if s.quarantined { "  QUARANTINED" } else { "" },
        );
    }
    let t = transfer_errors(r);
    let cross = r
        .transfers
        .iter()
        .filter(|x| matches!((x.from, x.to), (Location::Device(a), Location::Device(b)) if a != b))
        .count();
    let _ = writeln!(
        o,
        "transfers: {} ({} cross-device), {} bytes, predicted {}ms actual {}ms, mape {:.1}%",
        r.transfers.len(),
        cross,
        r.transfers.iter().map(|x| x.bytes).sum::<u64>(),
        ms(t.predicted),
        ms(t.actual),
        t.mape * 100.0
    );
    for x in r.transfers.iter().filter(|x| x.from != x.to) {
        let _ = writeln!(
            o,
            "  t{} {} -> {} {}B pred {}ms actual {}ms",
            x.tensor.0,
            loc(&x.from),
            loc(&x.to),
            x.bytes,
            ms(x.predicted),
            ms(x.actual)
        );
    }
    let _ = writeln!(
        o,
        "memory: peak {} B vs naive {} B",
        r.peak_bytes, r.naive_bytes
    );
    for f in &r.faults {
        let _ = writeln!(
            o,
            "fault: dev{} gen {} -> {} ({}), re-executed {} node(s), sticky={}",
            f.device.0,
            f.old_generation.0,
            f.new_generation.0,
            f.error,
            f.reexecuted.len(),
            f.sticky
        );
    }
    if !r.faults.is_empty() || r.stale_rejected > 0 || r.abandoned > 0 {
        let _ = writeln!(
            o,
            "recovery: {} replan(s), {} abandoned ticket(s), {} stale completion(s) rejected",
            r.replans.len(),
            r.abandoned,
            r.stale_rejected
        );
    }
    o
}
