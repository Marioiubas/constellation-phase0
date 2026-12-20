//! Clock-regime probe: times one op repeatedly under different load
//! patterns to see what drives the ~3x device-time swings seen in
//! `bench` on Apple GPUs. Prints one JSON line per scenario.
//!
//! cargo run --release -p constellation-metal --example clock_probe

#[cfg(target_os = "macos")]
fn main() {
    use constellation_core::device::helpers::f32_bytes;
    use constellation_core::reference::{input_lens, output_len, test_data};
    use constellation_core::{Backend, Dims, Generation, Launch, Op, Submission};
    use constellation_metal::MetalBackend;
    use std::time::{Duration, Instant};

    let dev = MetalBackend::new().probe().expect("metal")[0].clone();
    let mk = |op: Op, d: Dims| {
        let ins: Vec<_> = input_lens(&op, d)
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                let h = dev.alloc((n * 4) as u64).unwrap();
                dev.write(h, 0, f32_bytes(&test_data(n, 3 + i as u64)))
                    .unwrap();
                h
            })
            .collect();
        let out = dev.alloc((output_len(&op, d) * 4) as u64).unwrap();
        Launch {
            op,
            dims: d,
            inputs: ins,
            output: out,
        }
    };
    let run = |l: &Launch| -> f64 {
        let t = dev
            .submit(Submission {
                generation: Generation::ZERO,
                launches: vec![l.clone()],
            })
            .unwrap();
        let c = dev.wait(t, Duration::from_secs(30)).unwrap();
        c.device_time.unwrap()
    };
    let n: u32 = std::env::var("N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1 << 20);
    let target = mk(Op::Add, Dims { m: 1, n, k: 1 });
    let heavy = mk(
        Op::Matmul,
        Dims {
            m: 1024,
            n: 1024,
            k: 1024,
        },
    );
    run(&target);
    run(&heavy);
    let stats = |v: &[f64]| {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let q = |p: f64| s[((s.len() - 1) as f64 * p).round() as usize] * 1e3;
        (q(0.0), q(0.1), q(0.5), q(0.9), q(1.0))
    };
    let report = |name: &str, v: &[f64]| {
        let (mn, p10, p50, p90, mx) = stats(v);
        let series: Vec<String> = v.iter().map(|x| format!("{:.3}", x * 1e3)).collect();
        println!(
            "{{\"scenario\":\"{name}\",\"n\":{},\"min_ms\":{mn:.3},\"p10\":{p10:.3},\"p50\":{p50:.3},\"p90\":{p90:.3},\"max\":{mx:.3},\"series_ms\":[{}]}}",
            v.len(),
            series.join(",")
        );
    };
    let reps = 40;
    // 1. idle 2 s, then back-to-back
    std::thread::sleep(Duration::from_secs(2));
    let v: Vec<f64> = (0..reps).map(|_| run(&target)).collect();
    report("cold_backtoback", &v);
    // 2. idle gaps between launches
    for gap_ms in [5u64, 50, 200] {
        std::thread::sleep(Duration::from_secs(1));
        let v: Vec<f64> = (0..reps)
            .map(|_| {
                std::thread::sleep(Duration::from_millis(gap_ms));
                run(&target)
            })
            .collect();
        report(&format!("gap_{gap_ms}ms"), &v);
    }
    // 3. heat with heavy matmul for H ms, then back-to-back target
    for heat_ms in [50u64, 200, 1000] {
        std::thread::sleep(Duration::from_secs(2));
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_millis(heat_ms) {
            run(&heavy);
        }
        let v: Vec<f64> = (0..reps).map(|_| run(&target)).collect();
        report(&format!("heat_{heat_ms}ms_then_backtoback"), &v);
    }
    // 4. self-heat: spin the target itself for 300 ms, then measure
    std::thread::sleep(Duration::from_secs(2));
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_millis(300) {
        run(&target);
    }
    let v: Vec<f64> = (0..reps).map(|_| run(&target)).collect();
    report("selfheat_300ms_then_backtoback", &v);
    // 5. heat then gap: does the fast state survive idle?
    for gap_ms in [10u64, 100, 500] {
        std::thread::sleep(Duration::from_secs(2));
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_millis(500) {
            run(&heavy);
        }
        std::thread::sleep(Duration::from_millis(gap_ms));
        let v: Vec<f64> = (0..10).map(|_| run(&target)).collect();
        report(&format!("heat_500ms_idle_{gap_ms}ms"), &v);
    }
}

#[cfg(not(target_os = "macos"))]
fn main() {}
