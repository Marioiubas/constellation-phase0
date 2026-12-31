//! Does a GPU label from recent speed, or from work done, predict the next
//! launch better than the tracker's label from busy time?
//!
//! Times ONE launch on Metal after 300 ms of idling and one preparation, and
//! logs what each rule needs to know. Protocol, rules and decisions:
//! `results_runtime/speed_label_m4/PROTOCOL.md`; evaluator:
//! `python/experiments/speed_label_eval.py`.
//!
//! cargo run --release -p constellation-cli --example speed_label > raw.jsonl
//! Env: BLOCKS (30), SEED (1), TRIAL (0). With TRIAL=1 no target is ever
//! launched; the speed of the load itself is still visible. TRIAL=2 checks the
//! whole path with two other small ops in place of the targets.

use constellation_core::clock_state::{Heat, HeatParams, now};
use constellation_core::device::helpers::f32_bytes;
use constellation_core::reference::{allclose, execute, input_lens, output_len, test_data};
use constellation_core::{
    BackendKind, Device, Dims, Generation, Launch, Op, Result, Runtime, RuntimeConfig, Submission,
};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(60);
const IDLE: Duration = Duration::from_millis(300);
const LOAD: Duration = Duration::from_millis(500);
const SHORT: Duration = Duration::from_millis(150);
/// Launches per submission and submissions in flight when the GPU must never
/// wait for the host.
const FULL: (usize, usize) = (5, 2);
/// Submissions at the end of a load that are logged one by one.
const TAIL: usize = 10;
/// Setup: idle time before a cold launch, length of a warm load, repeats.
const COLD_IDLE: Duration = Duration::from_secs(1);
const WARM_LOAD: Duration = Duration::from_secs(2);
const REFS: usize = 10;
const WARM_TAIL: usize = 20;

struct Prep {
    name: &'static str,
    /// Index into `Cx::loads`: 0 = matmul 512^3, 1 = add 2^22.
    load: Option<usize>,
    with_cpu: bool,
    full: bool,
    dur: Duration,
    /// Idle time between the load and the timed launch.
    then_idle: Duration,
}

const fn prep(name: &'static str, load: Option<usize>, with_cpu: bool, full: bool) -> Prep {
    Prep {
        name,
        load,
        with_cpu,
        full,
        dur: LOAD,
        then_idle: Duration::ZERO,
    }
}

const fn full_then(name: &'static str, idle_ms: u64) -> Prep {
    Prep {
        then_idle: Duration::from_millis(idle_ms),
        ..prep(name, Some(0), false, true)
    }
}

const PREPS: [Prep; 11] = [
    prep("idle", None, false, false),
    prep("idle2", None, false, false),
    prep("own", Some(0), false, false),
    Prep {
        dur: SHORT,
        ..prep("short", Some(0), false, false)
    },
    prep("both", Some(0), true, false),
    prep("full", Some(0), false, true),
    full_then("full_20", 20),
    full_then("full_100", 100),
    full_then("full_300", 300),
    prep("own_add", Some(1), false, false),
    prep("both_add", Some(1), true, false),
];

fn env(k: &str, d: u64) -> u64 {
    std::env::var(k)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(d)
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

/// One op with its buffers on one device.
struct Work {
    name: &'static str,
    launch: Launch,
    want: Vec<f32>,
}

fn work(dev: &dyn Device, name: &'static str, op: Op, d: Dims) -> Result<Work> {
    let data: Vec<Vec<f32>> = input_lens(&op, d)
        .iter()
        .enumerate()
        .map(|(i, &n)| test_data(n, 3 + i as u64))
        .collect();
    let mut inputs = Vec::new();
    for v in &data {
        let h = dev.alloc((v.len() * 4) as u64)?;
        dev.write(h, 0, f32_bytes(v))?;
        inputs.push(h);
    }
    let n = output_len(&op, d);
    let output = dev.alloc((n * 4) as u64)?;
    let mut want = vec![0.0; n];
    let refs: Vec<&[f32]> = data.iter().map(Vec::as_slice).collect();
    execute(&op, d, &refs, &mut want)?;
    Ok(Work {
        name,
        launch: Launch {
            op,
            dims: d,
            inputs,
            output,
        },
        want,
    })
}

/// Run one launch alone. Returns its device time and when the host saw it end.
fn once(dev: &dyn Device, w: &Work) -> Result<(f64, f64)> {
    let t = dev.submit(Submission {
        generation: Generation::ZERO,
        launches: vec![w.launch.clone()],
    })?;
    let c = dev.wait(t, WAIT)?;
    let end = now();
    assert!(c.is_ok(), "a launch failed");
    Ok((c.duration(), end))
}

/// One finished submission of a load: device seconds and host end time.
type Sub = (f64, f64);

/// Submit the load `per` launches at a time, `depth` submissions in flight,
/// until `stop(elapsed)`; then wait for what is in flight.
fn load(
    dev: &dyn Device,
    l: &Launch,
    (per, depth): (usize, usize),
    stop: &dyn Fn(Duration) -> bool,
) -> Result<(Vec<Sub>, f64)> {
    let mut out = Vec::new();
    let mut flight = VecDeque::new();
    let mut sent = false;
    let t0 = Instant::now();
    loop {
        let done = sent && stop(t0.elapsed());
        while !done && flight.len() < depth {
            flight.push_back(dev.submit(Submission {
                generation: Generation::ZERO,
                launches: vec![l.clone(); per],
            })?);
            sent = true;
        }
        let Some(t) = flight.pop_front() else { break };
        let c = dev.wait(t, WAIT)?;
        assert!(c.is_ok(), "a load submission failed");
        out.push((c.duration(), now()));
    }
    Ok((out, t0.elapsed().as_secs_f64()))
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    (v[(n - 1) / 2] + v[n / 2]) / 2.0
}

struct Cx<'a> {
    gpu: &'a dyn Device,
    cpu: &'a dyn Device,
    params: HeatParams,
    /// Fed as `heat_devices` does: a whole load as one busy interval.
    heat: Heat,
    /// Fed one submission at a time, as ordinary launches are.
    heat_each: Heat,
    loads: [Work; 2],
    cpu_load: Work,
    targets: [Work; 2],
}

impl Cx<'_> {
    /// Cold and warm reference times of every op, before any trial.
    fn references(&self, trial: bool) -> Result<Vec<Value>> {
        let gpu = self.gpu;
        let full = |dur: Duration| load(gpu, &self.loads[0].launch, FULL, &|t| t >= dur);
        let mut out = Vec::new();
        let targets = self.targets.iter().filter(|_| !trial).map(|w| (w, true));
        for (w, is_target) in targets.chain(self.loads.iter().map(|w| (w, false))) {
            let mut cold = Vec::new();
            for _ in 0..REFS {
                std::thread::sleep(COLD_IDLE);
                cold.push(once(gpu, w)?.0);
            }
            let mut warm = Vec::new();
            if is_target {
                // As a target is timed: alone, right after a full load.
                full(WARM_LOAD)?;
                for _ in 0..REFS {
                    full(LOAD)?;
                    warm.push(once(gpu, w)?.0);
                }
            } else {
                let (subs, _) = load(gpu, &w.launch, FULL, &|t| t >= WARM_LOAD)?;
                let tail = &subs[subs.len().saturating_sub(WARM_TAIL)..];
                warm.extend(tail.iter().map(|s| s.0 / FULL.0 as f64));
            }
            out.push(
                json!({"kind": "ref", "op": w.name, "cold_ms": median(cold) * 1e3,
                "warm_ms": median(warm) * 1e3}),
            );
        }
        Ok(out)
    }

    fn trial(&mut self, block: u64, p: &Prep, target: Option<usize>) -> Result<()> {
        // Before the idle time: clear the output, so a launch that did
        // nothing cannot pass the check.
        if let Some(i) = target {
            let w = &self.targets[i];
            let zero = vec![0.0f32; w.want.len()];
            self.gpu.write(w.launch.output, 0, f32_bytes(&zero))?;
        }
        std::thread::sleep(IDLE);
        let mut row = json!({"kind": if target.is_some() { "run" } else { "prep" },
            "block": block, "prep": p.name});
        if let Some(i) = p.load {
            let shape = if p.full { FULL } else { (1, 1) };
            let w = &self.loads[i];
            // With the CPU loaded too, the GPU's load ends last.
            let cpu_done = AtomicBool::new(!p.with_cpu);
            let (gpu, cpu, cpu_load, done) = (self.gpu, self.cpu, &self.cpu_load, &cpu_done);
            let (subs, span) = std::thread::scope(|s| {
                let g = s.spawn(move || {
                    load(gpu, &w.launch, shape, &|t| {
                        t >= p.dur && done.load(Ordering::Acquire)
                    })
                });
                if p.with_cpu {
                    s.spawn(move || {
                        let r = load(cpu, &cpu_load.launch, (1, 1), &|t| t >= p.dur);
                        done.store(true, Ordering::Release);
                        r
                    })
                    .join()
                    .expect("CPU load thread")?;
                }
                g.join().expect("GPU load thread")
            })?;
            let busy: f64 = subs.iter().map(|s| s.0).sum();
            let end = subs.last().expect("at least one").1;
            self.heat = self.heat.busy(busy, end, &self.params);
            for &(b, e) in &subs {
                self.heat_each = self.heat_each.busy(b, e, &self.params);
            }
            let tail = &subs[subs.len().saturating_sub(TAIL)..];
            row["load"] = json!({"op": w.name, "per": shape.0, "submissions": subs.len(),
                "busy_s": busy, "span_s": span, "end_s": end,
                "tail_ms": tail.iter().map(|s| s.0 * 1e3 / shape.0 as f64).collect::<Vec<_>>()});
        } else {
            std::thread::sleep(p.dur);
        }
        std::thread::sleep(p.then_idle);
        let at = now();
        row["at_s"] = json!(at);
        row["label"] = json!(self.heat.state_at(at, &self.params).name());
        row["label_each"] = json!(self.heat_each.state_at(at, &self.params).name());
        if let Some(i) = target {
            let w = &self.targets[i];
            let (dur, end) = once(self.gpu, w)?;
            let mut got = vec![0u8; w.want.len() * 4];
            self.gpu.read(w.launch.output, 0, &mut got)?;
            let got: Vec<f32> = got
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_ne_bytes(*b))
                .collect();
            row["op"] = json!(w.name);
            row["device_s"] = json!(dur);
            row["end_s"] = json!(end);
            row["ok"] = json!(allclose(&got, &w.want, 1e-3, 1e-3));
            self.heat = self.heat.busy(dur, end, &self.params);
            self.heat_each = self.heat_each.busy(dur, end, &self.params);
        }
        println!("{row}");
        Ok(())
    }
}

/// Phase marks in wall-clock time, so the runner's log of outside work can
/// be matched to blocks.
fn mark(phase: &str, block: u64, edge: &str) {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    println!(
        "{}",
        json!({"kind": "mark", "phase": phase, "block": block, "edge": edge, "unix_s": t})
    );
}

fn main() -> Result<()> {
    let (blocks, seed) = (env("BLOCKS", 30), env("SEED", 1));
    let trial = env("TRIAL", 0);
    let rt = Runtime::new(
        &constellation_ffi::default_registry(),
        RuntimeConfig {
            only_backends: Some(vec![BackendKind::Metal, BackendKind::Cpu]),
            ..Default::default()
        },
    )?;
    let find = |b| rt.devices().iter().find(|s| s.device.info().backend == b);
    let (Some(gpu), Some(cpu)) = (find(BackendKind::Metal), find(BackendKind::Cpu)) else {
        eprintln!("needs a Metal device and the CPU backend");
        std::process::exit(2);
    };
    let (gpu, cpu) = (gpu.device.as_ref(), cpu.device.as_ref());
    let square = |s| Dims { m: s, n: s, k: s };
    let vector = |n| Dims { m: 1, n, k: 1 };
    let mut cx = Cx {
        gpu,
        cpu,
        params: HeatParams::for_kind(gpu.info().kind),
        heat: Heat::default(),
        heat_each: Heat::default(),
        loads: [
            work(gpu, "matmul_512", Op::Matmul, square(512))?,
            work(gpu, "add_4M", Op::Add, vector(1 << 22))?,
        ],
        cpu_load: work(cpu, "matmul_512", Op::Matmul, square(512))?,
        targets: if trial == 0 {
            [
                work(gpu, "add_1M", Op::Add, vector(1 << 20))?,
                work(gpu, "matmul_256", Op::Matmul, square(256))?,
            ]
        } else {
            [
                work(gpu, "stand_in_mul", Op::Mul, vector(1 << 16))?,
                work(gpu, "stand_in_matmul", Op::Matmul, square(64))?,
            ]
        },
    };
    // Compile the kernels and touch the buffers. Not timed.
    once(cpu, &cx.cpu_load)?;
    for w in cx.loads.iter().chain(&cx.targets) {
        once(gpu, w)?;
    }
    println!(
        "{}",
        json!({"kind": "meta", "blocks": blocks, "seed": seed, "trial": trial != 0, "heat": cx.params})
    );
    let t0 = Instant::now();
    mark("setup", 0, "begin");
    for r in cx.references(trial == 1)? {
        println!("{r}");
    }
    // The setup is not in the log of loads. Its heat is gone after this.
    std::thread::sleep(COLD_IDLE);
    mark("setup", 0, "end");
    let mut rng = Rng(seed);
    for block in 0..blocks {
        mark("block", block, "begin");
        let mut todo = Vec::new();
        for p in &PREPS {
            if trial == 1 {
                todo.push((p, None));
            } else {
                todo.extend((0..2).map(|i| (p, Some(i))));
            }
        }
        rng.shuffle(&mut todo);
        for (p, target) in todo {
            cx.trial(block, p, target)?;
        }
        mark("block", block, "end");
        eprintln!("block {block}: {:.0} s", t0.elapsed().as_secs_f64());
    }
    println!(
        "{}",
        json!({"kind": "done", "elapsed_s": t0.elapsed().as_secs_f64()})
    );
    Ok(())
}
