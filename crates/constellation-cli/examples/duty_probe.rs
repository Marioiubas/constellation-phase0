//! Longer-window clock probe for every device (Metal and CPU): how fast a
//! device ramps up under load, how slowly it decays when idle, and what
//! state a repeated idle/load duty cycle settles into. Times a 1M-element
//! `add` (the "target") after controlled load with 512^3 matmuls (the same
//! load `calibrate::heat` uses). Prints one JSON line per scenario.
//!
//! cargo run --release -p constellation-cli --example duty_probe
//! Env: DEVICES=metal,cpu (default both), REPS (default 5), CYCLES (default 30).

use constellation_core::device::helpers::f32_bytes;
use constellation_core::reference::{input_lens, output_len, test_data};
use constellation_core::{
    BackendKind, Device, Dims, Generation, Launch, Op, Runtime, RuntimeConfig, Submission,
};
use std::time::{Duration, Instant};

fn mk(dev: &dyn Device, op: Op, d: Dims) -> Launch {
    let inputs = input_lens(&op, d)
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let h = dev.alloc((n * 4) as u64).unwrap();
            dev.write(h, 0, f32_bytes(&test_data(n, 3 + i as u64)))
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

fn run(dev: &dyn Device, l: &Launch) -> f64 {
    let t = dev
        .submit(Submission {
            generation: Generation::ZERO,
            launches: vec![l.clone()],
        })
        .unwrap();
    dev.wait(t, Duration::from_secs(60)).unwrap().duration()
}

fn load(dev: &dyn Device, heavy: &Launch, ms: u64) {
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_millis(ms) {
        run(dev, heavy);
    }
}

fn idle(ms: u64) {
    std::thread::sleep(Duration::from_millis(ms));
}

fn env(k: &str, d: u64) -> u64 {
    std::env::var(k)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(d)
}

fn emit(device: &str, scenario: &str, params: &str, v: &[f64]) {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let p50 = s[s.len() / 2] * 1e3;
    let series: Vec<String> = v.iter().map(|x| format!("{:.4}", x * 1e3)).collect();
    println!(
        "{{\"device\":\"{device}\",\"scenario\":\"{scenario}\",{params},\"p50_ms\":{p50:.4},\"series_ms\":[{}]}}",
        series.join(",")
    );
}

fn main() {
    let want = std::env::var("DEVICES").unwrap_or_else(|_| "metal,cpu".into());
    let reps = env("REPS", 5) as usize;
    let cycles = env("CYCLES", 30) as usize;
    let mut kinds = Vec::new();
    for k in want.split(',') {
        kinds.push(match k.trim() {
            "metal" => BackendKind::Metal,
            "cpu" => BackendKind::Cpu,
            x => panic!("unknown device {x}"),
        });
    }
    for kind in kinds {
        let rt = Runtime::new(
            &constellation_ffi::default_registry(),
            RuntimeConfig {
                only_backends: Some(vec![kind]),
                ..Default::default()
            },
        )
        .expect("runtime");
        let Some(slot) = rt.devices().first() else {
            eprintln!("no {kind:?} device");
            continue;
        };
        let dev = slot.device.as_ref();
        let name = format!("{kind:?}").to_lowercase();
        let target = mk(
            dev,
            Op::Add,
            Dims {
                m: 1,
                n: 1 << 20,
                k: 1,
            },
        );
        let heavy = mk(
            dev,
            Op::Matmul,
            Dims {
                m: 512,
                n: 512,
                k: 512,
            },
        );
        run(dev, &target);
        run(dev, &heavy);
        // Reference points: deep cold and deep warm.
        let v: Vec<f64> = (0..reps)
            .map(|_| {
                idle(3000);
                run(dev, &target)
            })
            .collect();
        emit(&name, "deep_cold", "\"idle_ms\":3000", &v);
        load(dev, &heavy, 2000);
        let v: Vec<f64> = (0..reps * 4)
            .map(|_| {
                load(dev, &heavy, 20);
                run(dev, &target)
            })
            .collect();
        emit(&name, "deep_warm", "\"load_ms\":2000", &v);
        // Ramp-up: from deep cold, load H ms, then one target.
        for h in [10u64, 25, 50, 100, 200, 500, 1000, 2000] {
            let v: Vec<f64> = (0..reps)
                .map(|_| {
                    idle(3000);
                    load(dev, &heavy, h);
                    run(dev, &target)
                })
                .collect();
            emit(&name, "ramp", &format!("\"load_ms\":{h}"), &v);
        }
        // Decay: after 2 s of load, idle I ms, then one target.
        for i in [5u64, 20, 50, 100, 200, 500, 1000, 3000] {
            let v: Vec<f64> = (0..reps)
                .map(|_| {
                    load(dev, &heavy, 2000);
                    idle(i);
                    run(dev, &target)
                })
                .collect();
            emit(&name, "decay", &format!("\"idle_ms\":{i}"), &v);
        }
        // Duty cycle: repeat (idle I, load H, one target), from deep cold.
        for (i, h) in [
            (250u64, 25u64),
            (250, 100),
            (250, 400),
            (1000, 100),
            (1000, 400),
            (50, 100),
            (50, 25),
        ] {
            idle(3000);
            let v: Vec<f64> = (0..cycles)
                .map(|_| {
                    idle(i);
                    load(dev, &heavy, h);
                    run(dev, &target)
                })
                .collect();
            emit(
                &name,
                "duty",
                &format!("\"idle_ms\":{i},\"load_ms\":{h}"),
                &v,
            );
        }
    }
}
