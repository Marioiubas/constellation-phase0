//! Is one clock state per device enough to know its speed?
//!
//! Times ONE launch on a target device (CPU or Metal) after 300 ms of idling
//! and 500 ms of a preparation: nothing, load on the target, load on the other
//! device, load on both, and variants that separate host activity from GPU
//! activity. Protocol, statistics and decision rules:
//! `results_runtime/clock_coupling_m4/PROTOCOL.md`; evaluator:
//! `python/experiments/clock_coupling_eval.py`.
//!
//! cargo run --release -p constellation-cli --example clock_coupling > raw.jsonl
//! Env: BLOCKS (30), SEED (1), IDLE_MS (300), LOAD_MS (500), TRIAL (0).
//! With TRIAL=1 the preparations run and are described, but no target is
//! ever launched. The speed of the load itself is still visible.

use constellation_core::clock_state::{ClockState, Heat, HeatParams, now};
use constellation_core::device::helpers::f32_bytes;
use constellation_core::reference::{allclose, execute, input_lens, output_len, test_data};
use constellation_core::{
    BackendKind, Device, Dims, Generation, Launch, Op, Result, Runtime, RuntimeConfig, Submission,
};
use serde_json::json;
use std::collections::VecDeque;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(60);
/// Products per submission in `gpu_few` and `both_full`.
const FEW: usize = 50;
const FULL: usize = 5;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Prep {
    Idle,
    Idle2,
    Own,
    Other,
    Both,
    GpuFew,
    HostWake,
    OneCore,
    BothFull,
}

impl Prep {
    const CPU: [Prep; 8] = [
        Prep::Idle,
        Prep::Idle2,
        Prep::Own,
        Prep::Other,
        Prep::Both,
        Prep::GpuFew,
        Prep::HostWake,
        Prep::OneCore,
    ];
    const GPU: [Prep; 6] = [
        Prep::Idle,
        Prep::Idle2,
        Prep::Own,
        Prep::Other,
        Prep::Both,
        Prep::BothFull,
    ];
    fn name(self) -> &'static str {
        match self {
            Prep::Idle => "idle",
            Prep::Idle2 => "idle2",
            Prep::Own => "own",
            Prep::Other => "other",
            Prep::Both => "both",
            Prep::GpuFew => "gpu_few",
            Prep::HostWake => "host_wake",
            Prep::OneCore => "one_core",
            Prep::BothFull => "both_full",
        }
    }
}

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

/// User + system CPU seconds of this process so far.
#[cfg(unix)]
fn process_cpu() -> f64 {
    // SAFETY: getrusage only writes the struct it is given.
    let u = unsafe {
        let mut u: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut u);
        u
    };
    let s = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
    s(u.ru_utime) + s(u.ru_stime)
}

/// The probe needs Metal, so this only has to compile.
#[cfg(not(unix))]
fn process_cpu() -> f64 {
    0.0
}

/// One op with its buffers on one device.
struct Work {
    launch: Launch,
    want: Vec<f32>,
}

fn work(dev: &dyn Device, op: Op, d: Dims) -> Result<Work> {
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
        launch: Launch {
            op,
            dims: d,
            inputs,
            output,
        },
        want,
    })
}

struct Dev<'a> {
    name: &'static str,
    dev: &'a dyn Device,
    params: HeatParams,
    heat: Heat,
    load: Work,
    targets: Vec<(&'static str, Work)>,
}

/// What one load loop did. `busy` is the sum of the device's own times.
#[derive(Default, Clone, Copy)]
struct Load {
    submissions: u32,
    products: u32,
    busy: f64,
    span: f64,
    end: f64,
}

/// Submit the load `per` products at a time, `depth` submissions in flight,
/// until `stop(elapsed)`; then wait for what is in flight.
fn load(
    dev: &dyn Device,
    l: &Launch,
    per: usize,
    depth: usize,
    stop: &dyn Fn(Duration) -> bool,
) -> Result<Load> {
    let mut out = Load::default();
    let mut flight = VecDeque::new();
    let t0 = Instant::now();
    loop {
        let done = out.submissions > 0 && stop(t0.elapsed());
        while !done && flight.len() < depth {
            flight.push_back(dev.submit(Submission {
                generation: Generation::ZERO,
                launches: vec![l.clone(); per],
            })?);
            out.submissions += 1;
            out.products += per as u32;
        }
        let Some(t) = flight.pop_front() else { break };
        let c = dev.wait(t, WAIT)?;
        assert!(c.is_ok(), "a load submission failed");
        out.busy += c.duration();
    }
    out.span = t0.elapsed().as_secs_f64();
    out.end = now();
    Ok(out)
}

/// Seconds between wake-ups and CPU seconds per wake-up.
#[derive(Clone, Copy)]
struct Host {
    every: f64,
    spin: f64,
}

/// `host_wake` copies the median of this many latest GPU-only loads.
const RECENT: usize = 5;

fn median_host(v: &VecDeque<Host>) -> Host {
    let med = |f: fn(&Host) -> f64| {
        let mut x: Vec<f64> = v.iter().map(f).collect();
        x.sort_by(f64::total_cmp);
        x[x.len() / 2]
    };
    Host {
        every: med(|h| h.every),
        spin: med(|h| h.spin),
    }
}

/// Wake `1 / every` times per second and compute for `spin` each time.
fn host_wake(h: &Host, dur: Duration) -> u32 {
    let t0 = Instant::now();
    let mut n = 0u32;
    loop {
        let due = Duration::from_secs_f64(f64::from(n + 1) * h.every);
        if due > dur {
            break;
        }
        if let Some(left) = due.checked_sub(t0.elapsed()) {
            std::thread::sleep(left);
        }
        compute(Duration::from_secs_f64(h.spin));
        n += 1;
    }
    if let Some(left) = dur.checked_sub(t0.elapsed()) {
        std::thread::sleep(left);
    }
    n
}

fn compute(dur: Duration) {
    let t0 = Instant::now();
    let mut x = 1.000_1_f32;
    while t0.elapsed() < dur {
        for _ in 0..64 {
            x = black_box(x * 1.000_01 + 0.000_01);
        }
    }
    black_box(x);
}

struct Cx<'a> {
    cpu: Dev<'a>,
    gpu: Dev<'a>,
    idle: Duration,
    dur: Duration,
    recent: VecDeque<Host>,
}

struct Report {
    cpu: Load,
    gpu: Load,
    host_wakes: u32,
    process_cpu: f64,
}

impl Cx<'_> {
    /// Idle, then the preparation. Every thread that makes load is a fresh
    /// one, so all have the same scheduling class.
    fn prepare(&mut self, on_gpu: bool, p: Prep) -> Result<Report> {
        std::thread::sleep(self.idle);
        let c0 = process_cpu();
        let dur = self.dur;
        let (cpu_load, gpu_load) = match p {
            Prep::Own => (!on_gpu, on_gpu),
            Prep::Other => (on_gpu, !on_gpu),
            Prep::Both | Prep::BothFull => (true, true),
            Prep::GpuFew => (false, true),
            _ => (false, false),
        };
        let (per, depth) = match p {
            Prep::GpuFew => (FEW, 1),
            Prep::BothFull => (FULL, 2),
            _ => (1, 1),
        };
        // With two loads the target's ends last: it runs until the other
        // one has finished.
        let other_done = AtomicBool::new(!(cpu_load && gpu_load));
        let (cpu, gpu) = (&self.cpu, &self.gpu);
        let host = (p == Prep::HostWake).then(|| median_host(&self.recent));
        let run = |d: &Dev, is_target: bool, per: usize, depth: usize| {
            let r = load(d.dev, &d.load.launch, per, depth, &|t| {
                t >= dur && (!is_target || other_done.load(Ordering::Acquire))
            });
            if !is_target {
                other_done.store(true, Ordering::Release);
            }
            r
        };
        let run = &run;
        let (c, g, host_wakes) = std::thread::scope(|s| {
            let c = cpu_load.then(|| s.spawn(move || run(cpu, !on_gpu, 1, 1)));
            let g = gpu_load.then(|| s.spawn(move || run(gpu, on_gpu, per, depth)));
            let h = match p {
                Prep::HostWake => {
                    let h = host.expect("set above");
                    Some(s.spawn(move || host_wake(&h, dur)))
                }
                Prep::OneCore => Some(s.spawn(move || {
                    compute(dur);
                    0
                })),
                _ => None,
            };
            if c.is_none() && g.is_none() && h.is_none() {
                std::thread::sleep(dur);
            }
            let join = |x: Option<std::thread::ScopedJoinHandle<'_, Result<Load>>>| {
                x.map_or(Ok(Load::default()), |x| x.join().expect("load thread"))
            };
            Ok::<_, constellation_core::Error>((
                join(c)?,
                join(g)?,
                h.map_or(0, |h| h.join().expect("host thread")),
            ))
        })?;
        let process_cpu = process_cpu() - c0;
        for (d, l) in [(&mut self.cpu, &c), (&mut self.gpu, &g)] {
            if l.submissions > 0 {
                d.heat = d.heat.busy(l.busy, l.end, &d.params);
            }
        }
        // GPU load alone, one product per submission: what `host_wake` copies.
        if gpu_load && !cpu_load && per == 1 {
            let n = f64::from(g.submissions);
            self.recent.push_back(Host {
                every: g.span / n,
                spin: process_cpu / n,
            });
            if self.recent.len() > RECENT {
                self.recent.pop_front();
            }
        }
        Ok(Report {
            cpu: c,
            gpu: g,
            host_wakes,
            process_cpu,
        })
    }

    fn label(&self, on_gpu: bool) -> ClockState {
        let d = if on_gpu { &self.gpu } else { &self.cpu };
        d.heat.state_at(now(), &d.params)
    }

    fn trial(&mut self, block: u64, on_gpu: bool, p: Prep, op: Option<usize>) -> Result<()> {
        let target = |cx: &Self| -> &'static str { if on_gpu { cx.gpu.name } else { cx.cpu.name } };
        // Before the idle time: clear the output, so a launch that did
        // nothing cannot pass the check.
        if let Some(i) = op {
            let d = if on_gpu { &self.gpu } else { &self.cpu };
            let w = &d.targets[i].1;
            let zero = vec![0.0f32; w.want.len()];
            d.dev.write(w.launch.output, 0, f32_bytes(&zero))?;
        }
        let r = self.prepare(on_gpu, p)?;
        let label = self.label(on_gpu);
        let other_label = self.label(!on_gpu);
        let show = |l: &Load| {
            json!({"submissions": l.submissions, "products": l.products,
                   "busy_ms": l.busy * 1e3, "span_ms": l.span * 1e3})
        };
        let mut row = json!({"kind": if op.is_some() { "run" } else { "prep" }, "block": block,
            "target": target(self), "prep": p.name(), "label": label.name(),
            "other_label": other_label.name(), "cpu_load": show(&r.cpu), "gpu_load": show(&r.gpu),
            "host_wakes": r.host_wakes, "process_cpu_ms": r.process_cpu * 1e3});
        if let Some(i) = op {
            let d = if on_gpu { &mut self.gpu } else { &mut self.cpu };
            let (name, w) = &d.targets[i];
            let sub = Submission {
                generation: Generation::ZERO,
                launches: vec![w.launch.clone()],
            };
            let t0 = Instant::now();
            let ticket = d.dev.submit(sub)?;
            let c = d.dev.wait(ticket, WAIT)?;
            let host = t0.elapsed().as_secs_f64();
            let end = now();
            let mut got = vec![0u8; w.want.len() * 4];
            d.dev.read(w.launch.output, 0, &mut got)?;
            let got: Vec<f32> = got
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_ne_bytes(*b))
                .collect();
            let ok = c.is_ok() && allclose(&got, &w.want, 1e-3, 1e-3);
            row["op"] = json!(name);
            row["device_ms"] = json!(c.duration() * 1e3);
            row["host_ms"] = json!(host * 1e3);
            row["ok"] = json!(ok);
            d.heat = d.heat.busy(c.duration(), end, &d.params);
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
    let trial = env("TRIAL", 0) == 1;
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
    let square = |s| Dims { m: s, n: s, k: s };
    let add = Dims {
        m: 1,
        n: 1 << 20,
        k: 1,
    };
    let mut devs = Vec::new();
    for (name, slot) in [("cpu", cpu), ("gpu", gpu)] {
        let dev = slot.device.as_ref();
        devs.push(Dev {
            name,
            dev,
            params: HeatParams::for_kind(dev.info().kind),
            heat: Heat::default(),
            load: work(dev, Op::Matmul, square(512))?,
            targets: vec![
                ("add_1M", work(dev, Op::Add, add)?),
                ("matmul_256", work(dev, Op::Matmul, square(256))?),
            ],
        });
    }
    // Compile the kernels and touch the buffers. Not timed.
    for d in &devs {
        for l in std::iter::once(&d.load.launch).chain(d.targets.iter().map(|t| &t.1.launch)) {
            let t = d.dev.submit(Submission {
                generation: Generation::ZERO,
                launches: vec![l.clone()],
            })?;
            assert!(d.dev.wait(t, WAIT)?.is_ok(), "warm-up failed");
        }
    }
    let gpu = devs.pop().expect("two devices");
    let cpu = devs.pop().expect("two devices");
    let mut cx = Cx {
        cpu,
        gpu,
        idle: Duration::from_millis(env("IDLE_MS", 300)),
        dur: Duration::from_millis(env("LOAD_MS", 500)),
        recent: VecDeque::new(),
    };
    println!(
        "{}",
        json!({"kind": "meta", "blocks": blocks, "seed": seed, "trial": trial,
               "idle_ms": cx.idle.as_millis() as u64, "load_ms": cx.dur.as_millis() as u64,
               "few": FEW, "full": FULL})
    );
    let t0 = Instant::now();
    mark("setup", 0, "begin");
    // So that the first `host_wake` has something to copy.
    for _ in 0..RECENT {
        cx.prepare(false, Prep::Other)?;
    }
    mark("setup", 0, "end");
    let mut rng = Rng(seed);
    for block in 0..blocks {
        mark("block", block, "begin");
        let mut todo = Vec::new();
        for (on_gpu, preps) in [(false, &Prep::CPU[..]), (true, &Prep::GPU[..])] {
            for &p in preps {
                if trial {
                    todo.push((on_gpu, p, None));
                } else {
                    todo.extend((0..2).map(|i| (on_gpu, p, Some(i))));
                }
            }
        }
        rng.shuffle(&mut todo);
        for (on_gpu, p, op) in todo {
            cx.trial(block, on_gpu, p, op)?;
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
