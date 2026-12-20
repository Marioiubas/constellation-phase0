//! Warm-pass gap probe (compute track, diagnostic; C1-R1).
//!
//! Question: when the clock-state tracker labels a warm-pass GPU sample
//! `cooling`, was the device actually slower (it really idled and lost
//! clocks), or was it still fast (the label comes from host-side delays the
//! tracker reads as device idle)?
//!
//! Reproduces the warm pass of `calibrate` (see `calibrate_run::calibrate_op`)
//! on raw devices: one warm-up launch, HEAT_MS of back-to-back 512^3 matmul,
//! then SAMPLES back-to-back launches with no deliberate gap. The tracker is
//! replicated exactly with the public `Heat`/`HeatParams::for_kind` types and
//! the same accounting as `run_noted` (busy = completion duration, end = host
//! clock when `wait` returns, label = state at end - duration).
//! Per rep it also takes two in-run references: a COLD reference (idle
//! COLD_MS, then one launch) and the WARM reference is sample 0 (launched
//! immediately after heating).
//!
//! Targets: Metal and CPU; matmul 512^3 and add 2^20 (both are in the
//! export's size grid).
//! Output: one JSON line per launch on stdout (plus one `kind: "heat"` line
//! per heat phase with launches, wall_ms and busy_ms):
//!   {device, op, rep, kind: "cold_ref"|"sample", idx, label, gap_ms,
//!    dur_ms, host_ms, h}
//! gap_ms = this launch's inferred start - previous busy end (the idle the
//! tracker sees); h = tracker heat at launch start.
//!
//! cargo run --release -p constellation-cli --example gap_probe > raw.jsonl
//! Env: REPS (30), SAMPLES (5), HEAT_MS (500), COLD_MS (300), DEVICES=metal,cpu,
//! HEAT_MODE=wall|busy (default wall: heat for HEAT_MS of wall time, as the
//! calibrator does; busy: heat until the summed launch durations reach
//! HEAT_MS, capped at 5 x HEAT_MS of wall time).

use constellation_core::clock_state::now;
use constellation_core::device::helpers::f32_bytes;
use constellation_core::reference::{input_lens, output_len, test_data};
use constellation_core::{
    BackendKind, Device, Dims, Generation, Heat, HeatParams, Launch, Op, Runtime, RuntimeConfig,
    Submission,
};
use std::time::{Duration, Instant};

fn env(k: &str, d: u64) -> u64 {
    std::env::var(k)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(d)
}

fn mk(dev: &dyn Device, op: Op, d: Dims) -> Launch {
    let inputs = input_lens(&op, d)
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let h = dev.alloc((n * 4) as u64).unwrap();
            dev.write(h, 0, f32_bytes(&test_data(n, 7 + i as u64)))
                .unwrap();
            h
        })
        .collect();
    let output = dev.alloc((output_len(&op, d) * 4) as u64).unwrap();
    Launch {
        op,
        dims: d,
        inputs,
        output,
    }
}

/// One launch; returns (duration as the calibrator uses it, host time).
fn run(dev: &dyn Device, l: &Launch) -> (f64, f64) {
    let t = dev
        .submit(Submission {
            generation: Generation::ZERO,
            launches: vec![l.clone()],
        })
        .unwrap();
    let c = dev.wait(t, Duration::from_secs(60)).unwrap();
    (c.duration(), c.host_time)
}

struct Tracker {
    heat: Heat,
    p: HeatParams,
}

impl Tracker {
    /// Account one finished launch like `run_noted`; returns
    /// (label at start, idle gap seen, heat at start).
    fn note(&mut self, dur: f64) -> (&'static str, f64, f64) {
        let end = now();
        let start = end - dur;
        let at_start = self.heat.idle_until(start, &self.p);
        let gap = start - self.heat.last_busy;
        let label = at_start.state(&self.p).name();
        let h = at_start.h;
        self.heat = self.heat.busy(dur, end, &self.p);
        (label, gap, h)
    }
}

/// Milliseconds as JSON (`null` before any busy interval: gap is infinite).
fn ms(x: f64) -> String {
    if x.is_finite() {
        format!("{:.4}", x * 1e3)
    } else {
        "null".into()
    }
}

fn main() {
    let reps = env("REPS", 30);
    let samples = env("SAMPLES", 5);
    let heat_ms = env("HEAT_MS", 500);
    let busy_mode = match std::env::var("HEAT_MODE").as_deref() {
        Err(_) | Ok("wall") => false,
        Ok("busy") => true,
        Ok(x) => panic!("HEAT_MODE must be wall or busy, not {x}"),
    };
    let cold_ms = env("COLD_MS", 300);
    let want = std::env::var("DEVICES").unwrap_or_else(|_| "metal,cpu".into());
    for name in want.split(',').map(str::trim) {
        let kind = match name {
            "metal" => BackendKind::Metal,
            "cpu" => BackendKind::Cpu,
            x => panic!("unknown device {x}"),
        };
        let rt = Runtime::new(
            &constellation_ffi::default_registry(),
            RuntimeConfig {
                only_backends: Some(vec![kind]),
                ..Default::default()
            },
        )
        .expect("runtime");
        let Some(slot) = rt.devices().first() else {
            eprintln!("no {name} device");
            continue;
        };
        let dev = slot.device.as_ref();
        let heavy = mk(
            dev,
            Op::Matmul,
            Dims {
                m: 512,
                n: 512,
                k: 512,
            },
        );
        let targets = [
            (
                "matmul_512",
                mk(
                    dev,
                    Op::Matmul,
                    Dims {
                        m: 512,
                        n: 512,
                        k: 512,
                    },
                ),
            ),
            (
                "add_1m",
                mk(
                    dev,
                    Op::Add,
                    Dims {
                        m: 1,
                        n: 1 << 20,
                        k: 1,
                    },
                ),
            ),
        ];
        let mut tr = Tracker {
            heat: Heat::default(),
            p: HeatParams::for_kind(dev.info().kind),
        };
        for rep in 0..reps {
            for (op, l) in &targets {
                // Cold reference.
                std::thread::sleep(Duration::from_millis(cold_ms));
                let (d, host) = run(dev, l);
                let (label, gap, h) = tr.note(d);
                println!(
                    "{{\"device\":\"{name}\",\"op\":\"{op}\",\"rep\":{rep},\"kind\":\"cold_ref\",\"idx\":0,\"label\":\"{label}\",\"gap_ms\":{},\"dur_ms\":{:.5},\"host_ms\":{:.5},\"h\":{h:.5}}}",
                    ms(gap),
                    d * 1e3,
                    host * 1e3
                );
                // Warm pass: warm-up, heat, back-to-back samples.
                let (d, _) = run(dev, l);
                tr.note(d);
                let t0 = Instant::now();
                let mut busy = 0.0;
                let mut n = 0;
                let target = heat_ms as f64 / 1e3;
                let cap = Duration::from_millis(5 * heat_ms);
                while n == 0
                    || if busy_mode {
                        busy < target && t0.elapsed() < cap
                    } else {
                        t0.elapsed() < Duration::from_millis(heat_ms)
                    }
                {
                    busy += run(dev, &heavy).0;
                    n += 1;
                }
                tr.heat = tr.heat.busy(busy, now(), &tr.p);
                println!(
                    "{{\"device\":\"{name}\",\"op\":\"{op}\",\"rep\":{rep},\"kind\":\"heat\",\"launches\":{n},\"wall_ms\":{:.3},\"busy_ms\":{:.3}}}",
                    t0.elapsed().as_secs_f64() * 1e3,
                    busy * 1e3
                );
                for i in 0..samples {
                    let (d, host) = run(dev, l);
                    let (label, gap, h) = tr.note(d);
                    println!(
                        "{{\"device\":\"{name}\",\"op\":\"{op}\",\"rep\":{rep},\"kind\":\"sample\",\"idx\":{i},\"label\":\"{label}\",\"gap_ms\":{},\"dur_ms\":{:.5},\"host_ms\":{:.5},\"h\":{h:.5}}}",
                        ms(gap),
                        d * 1e3,
                        host * 1e3
                    );
                }
            }
            eprintln!("{name} rep {}/{reps}", rep + 1);
        }
    }
}
