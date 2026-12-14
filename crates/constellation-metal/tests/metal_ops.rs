//! A2: every op of the portable op set EXECUTES on the real Metal GPU and
//! matches `constellation_core::reference` within `reference::tolerance`.
//!
//! On macOS, Metal being unavailable is a FAILURE, never a skip.

#![cfg(target_os = "macos")]

use constellation_core::device::helpers::{f32_bytes, f32_bytes_mut};
use constellation_core::reference::{self, input_lens, output_len, test_data, tolerance};
use constellation_core::{
    Backend, BackendKind, Device, DeviceKind, Dims, Generation, Launch, Op, OpKind, Submission,
};
use constellation_metal::MetalBackend;
use std::sync::Arc;
use std::time::Duration;

const WAIT: Duration = Duration::from_secs(60);

fn metal() -> Arc<dyn Device> {
    let devs = MetalBackend::new()
        .probe()
        .expect("Metal must be available on this Mac (A2: unavailable is a failure)");
    assert!(!devs.is_empty(), "probe returned no Metal device");
    devs[0].clone()
}

fn upload(dev: &dyn Device, data: &[f32]) -> constellation_core::BufferHandle {
    let h = dev.alloc((data.len() * 4) as u64).expect("alloc");
    dev.write(h, 0, f32_bytes(data)).expect("write");
    h
}

/// Run one op on the GPU and compare with the reference oracle.
fn check(dev: &dyn Device, op: Op, d: Dims, seed: u64) -> Option<f64> {
    let inputs: Vec<Vec<f32>> = input_lens(&op, d)
        .iter()
        .enumerate()
        .map(|(i, &n)| test_data(n, seed + i as u64 * 7919))
        .collect();
    let refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
    let mut want = vec![0.0f32; output_len(&op, d)];
    reference::execute(&op, d, &refs, &mut want).expect("reference");

    let ins: Vec<_> = inputs.iter().map(|v| upload(dev, v)).collect();
    let out = dev.alloc((want.len() * 4) as u64).expect("alloc out");
    // Poison the output so a kernel that writes nothing cannot pass.
    dev.write(out, 0, f32_bytes(&vec![f32::NAN; want.len()]))
        .expect("poison");
    let gen_ = Generation(3);
    let t = dev
        .submit(Submission {
            generation: gen_,
            launches: vec![Launch {
                op,
                dims: d,
                inputs: ins.clone(),
                output: out,
            }],
        })
        .expect("submit");
    let c = dev.wait(t, WAIT).expect("wait");
    assert!(c.is_ok(), "{:?} failed: {:?}", op.kind(), c.status);
    assert_eq!(c.generation, gen_, "completion must echo the generation");
    assert_eq!(c.ticket, t);
    // In-test evidence that a GPU command buffer actually executed.
    let dt = c
        .device_time
        .expect("Metal must report GPUStartTime/GPUEndTime");
    assert!(dt > 0.0, "GPU time {dt}");

    let mut got = vec![0.0f32; want.len()];
    dev.read(out, 0, f32_bytes_mut(&mut got)).expect("read");
    let (rtol, atol) = tolerance(&op, d, &refs);
    if let Some((i, a, b)) = reference::first_mismatch(&got, &want, rtol, atol) {
        panic!(
            "{:?} {:?}: element {i}: metal {a} vs reference {b} (rtol {rtol}, atol {atol})",
            op.kind(),
            d
        );
    }
    for h in ins.into_iter().chain([out]) {
        dev.free(h).expect("free");
    }
    c.device_time
}

fn ew(n: u32) -> Dims {
    Dims { m: 1, n, k: 1 }
}

#[test]
fn probe_reports_real_device() {
    let dev = metal();
    let info = dev.info();
    assert_eq!(info.backend, BackendKind::Metal);
    assert_eq!(info.vendor, "Apple");
    assert!(!info.name.is_empty());
    assert!(info.memory_bytes > 0);
    assert!(info.caps.device_timestamps && info.caps.async_submit);
    assert!(info.caps.max_buffer_bytes > 0);
    let pid = info.physical_id.as_deref().expect("physical_id");
    assert!(pid.starts_with("uuid:"), "{pid}");
    for k in OpKind::ALL {
        assert!(dev.supports(k), "{k:?} unsupported");
    }
    if info.unified_memory {
        assert_eq!(info.kind, DeviceKind::IntegratedGpu);
    }
    let concrete = constellation_metal::probe_metal().expect("probe_metal");
    let p = concrete[0].properties();
    assert!(p.recommended_working_set > 0 && p.max_threads_per_threadgroup >= 256);
    eprintln!(
        "metal device: {} ({:?}) props {:?}",
        info.name, info.kind, p
    );
}

#[test]
fn elementwise_ops_match_reference() {
    let dev = metal();
    let ops = [
        Op::Fill { value: 0.75 },
        Op::Copy,
        Op::Add,
        Op::Mul,
        Op::Scale { alpha: -1.5 },
        Op::Saxpy { alpha: 0.3 },
        Op::Relu,
    ];
    for (i, op) in ops.into_iter().enumerate() {
        for n in [1u32, 255, 256, 257, 4099, 1 << 20, (1 << 20) + 13] {
            check(dev.as_ref(), op, ew(n), 11 + i as u64 * 101 + n as u64);
        }
    }
}

#[test]
fn matmul_matches_reference() {
    let dev = metal();
    let shapes = [
        (1, 1, 1),
        (3, 5, 7),
        (16, 16, 16),
        (17, 33, 15),
        (64, 512, 64),
        (67, 515, 33),
        (128, 1024, 96),
        (256, 2048, 256),
    ];
    for (i, (m, k, n)) in shapes.into_iter().enumerate() {
        let dt = check(dev.as_ref(), Op::Matmul, Dims { m, n, k }, 500 + i as u64);
        if (m, k, n) == (256, 2048, 256) {
            eprintln!("matmul 256x2048x256 gpu time: {dt:?} s");
        }
    }
}

#[test]
fn reduce_sum_matches_reference() {
    let dev = metal();
    for (i, n) in [1u32, 2, 1000, 1024, 65_537, 1 << 20, (1 << 20) + 3, 1 << 24]
        .into_iter()
        .enumerate()
    {
        check(dev.as_ref(), Op::ReduceSum, ew(n), 900 + i as u64);
    }
}

#[test]
fn softmax_rows_matches_reference() {
    let dev = metal();
    let shapes = [(1, 1), (1, 7), (3, 256), (5, 257), (128, 1000), (7, 70_000)];
    for (i, (m, n)) in shapes.into_iter().enumerate() {
        check(
            dev.as_ref(),
            Op::SoftmaxRows,
            Dims { m, n, k: 1 },
            1300 + i as u64,
        );
    }
}

#[test]
fn multi_launch_submission_runs_in_order() {
    // out1 = a + b ; out2 = relu(out1) ; out3 = matmul(out2[4x8], w[8x2])
    let dev = metal();
    let a = test_data(32, 1);
    let b = test_data(32, 2);
    let w = test_data(16, 3);
    let (ha, hb, hw) = (
        upload(dev.as_ref(), &a),
        upload(dev.as_ref(), &b),
        upload(dev.as_ref(), &w),
    );
    let o1 = dev.alloc(128).unwrap();
    let o2 = dev.alloc(128).unwrap();
    let o3 = dev.alloc(32).unwrap();
    let mm = Dims { m: 4, k: 8, n: 2 };
    let t = dev
        .submit(Submission {
            generation: Generation(1),
            launches: vec![
                Launch {
                    op: Op::Add,
                    dims: ew(32),
                    inputs: vec![ha, hb],
                    output: o1,
                },
                Launch {
                    op: Op::Relu,
                    dims: ew(32),
                    inputs: vec![o1],
                    output: o2,
                },
                Launch {
                    op: Op::Matmul,
                    dims: mm,
                    inputs: vec![o2, hw],
                    output: o3,
                },
            ],
        })
        .unwrap();
    let c = dev.wait(t, WAIT).unwrap();
    assert!(c.is_ok());
    let dt = c
        .device_time
        .expect("Metal must report GPUStartTime/GPUEndTime");
    assert!(dt > 0.0, "GPU time {dt}");
    let mut s = vec![0.0; 32];
    reference::execute(&Op::Add, ew(32), &[&a, &b], &mut s).unwrap();
    let mut r = vec![0.0; 32];
    reference::execute(&Op::Relu, ew(32), &[&s], &mut r).unwrap();
    let mut want = vec![0.0; 8];
    reference::execute(&Op::Matmul, mm, &[&r, &w], &mut want).unwrap();
    let mut got = vec![0.0f32; 8];
    dev.read(o3, 0, f32_bytes_mut(&mut got)).unwrap();
    let (rt, at) = tolerance(&Op::Matmul, mm, &[&r, &w]);
    assert!(
        reference::allclose(&got, &want, rt, at),
        "{got:?} vs {want:?}"
    );
}
