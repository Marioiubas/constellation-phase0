//! Hardware validation for the HIP backend. These tests need an AMD GPU,
//! the HIP runtime (libamdhip64 / amdhip64_*.dll) and hiprtc, so they are ignored by
//! default. Run on such a machine with:
//!
//! ```text
//! cargo test -p constellation-hip --test hardware -- --ignored --nocapture
//! ```
//!
//! They have NOT been executed on the development Mac (no AMD hardware);
//! the backend stays "implemented, not hardware-validated" until they pass
//! on real hardware.

use constellation_core::device::helpers::{f32_bytes, f32_bytes_mut};
use constellation_core::reference::{
    execute, first_mismatch, input_lens, output_len, test_data, tolerance,
};
use constellation_core::{Backend, Device, Dims, Generation, Launch, Op, OpKind, Submission};
use constellation_hip::HipBackend;
use std::sync::Arc;
use std::time::Duration;

fn first_device() -> Arc<dyn Device> {
    let devs = HipBackend::new()
        .probe()
        .expect("HIP hardware test requires an AMD GPU, ROCm runtime and hiprtc");
    let d = devs.into_iter().next().expect("at least one device");
    let i = d.info();
    eprintln!(
        "device: {} cc={:?} mem={} phys={:?} driver={:?}",
        i.name, i.compute_capability, i.memory_bytes, i.physical_id, i.driver
    );
    d
}

fn run_op(dev: &dyn Device, op: Op, d: Dims, seed: u64) {
    let inputs: Vec<Vec<f32>> = input_lens(&op, d)
        .iter()
        .enumerate()
        .map(|(i, &n)| test_data(n, seed + i as u64))
        .collect();
    let refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
    let mut want = vec![0f32; output_len(&op, d)];
    execute(&op, d, &refs, &mut want).unwrap();

    let in_bufs: Vec<_> = inputs
        .iter()
        .map(|v| {
            let b = dev.alloc((v.len() * 4) as u64).unwrap();
            dev.write(b, 0, f32_bytes(v)).unwrap();
            b
        })
        .collect();
    let out = dev.alloc((want.len() * 4) as u64).unwrap();
    let t = dev
        .submit(Submission {
            generation: Generation(7),
            launches: vec![Launch {
                op,
                dims: d,
                inputs: in_bufs.clone(),
                output: out,
            }],
        })
        .unwrap();
    let c = dev.wait(t, Duration::from_secs(60)).unwrap();
    assert!(c.is_ok(), "{:?}: {:?}", op.kind(), c.status);
    assert_eq!(c.generation, Generation(7));
    let mut got = vec![0f32; want.len()];
    dev.read(out, 0, f32_bytes_mut(&mut got)).unwrap();
    let (rtol, atol) = tolerance(&op, d, &refs);
    if let Some((i, a, b)) = first_mismatch(&got, &want, rtol, atol) {
        panic!(
            "{:?} {d:?}: mismatch at {i}: got {a}, want {b} (rtol {rtol}, atol {atol})",
            op.kind()
        );
    }
    eprintln!(
        "{:<12} {d:?} ok, device_time={:?}",
        op.kind().name(),
        c.device_time
    );
    for b in in_bufs {
        dev.free(b).unwrap();
    }
    dev.free(out).unwrap();
}

fn cases() -> Vec<(Op, Dims)> {
    let v = |n| Dims { m: 1, n, k: 1 };
    vec![
        (Op::Fill { value: 2.5 }, v(1_000_003)),
        (Op::Copy, v(1_000_003)),
        (Op::Add, v(1_000_003)),
        (Op::Mul, v(4097)),
        (Op::Scale { alpha: -0.75 }, v(4097)),
        (Op::Saxpy { alpha: 1.5 }, v(1_000_003)),
        (Op::Relu, v(1_000_003)),
        (
            Op::Matmul,
            Dims {
                m: 33,
                n: 47,
                k: 512,
            },
        ),
        (
            Op::Matmul,
            Dims {
                m: 256,
                n: 256,
                k: 1024,
            },
        ),
        (Op::Matmul, Dims { m: 1, n: 1, k: 1 }),
        (Op::ReduceSum, v(1 << 20)),
        (Op::ReduceSum, v(3)),
        (
            Op::SoftmaxRows,
            Dims {
                m: 129,
                n: 1000,
                k: 1,
            },
        ),
        (
            Op::SoftmaxRows,
            Dims {
                m: 70_000,
                n: 3,
                k: 1,
            },
        ),
    ]
}

#[test]
#[ignore = "requires an AMD GPU with the ROCm HIP runtime and hiprtc"]
fn every_op_matches_reference() {
    let dev = first_device();
    let mut seen = std::collections::BTreeSet::new();
    for (i, (op, d)) in cases().into_iter().enumerate() {
        run_op(dev.as_ref(), op, d, 100 + i as u64);
        seen.insert(op.kind());
    }
    assert_eq!(seen.len(), OpKind::ALL.len(), "every op exercised");
}

#[test]
#[ignore = "requires an AMD GPU with the ROCm HIP runtime and hiprtc"]
fn multi_launch_submission_and_offsets() {
    let dev = first_device();
    let n = 1000usize;
    let x = test_data(n, 1);
    let bx = dev.alloc((n * 4) as u64).unwrap();
    let by = dev.alloc((n * 4) as u64).unwrap();
    // Two half writes at byte offsets.
    dev.write(bx, 0, f32_bytes(&x[..n / 2])).unwrap();
    dev.write(bx, (n / 2 * 4) as u64, f32_bytes(&x[n / 2..]))
        .unwrap();
    let d = Dims {
        m: 1,
        n: n as u32,
        k: 1,
    };
    let t = dev
        .submit(Submission {
            generation: Generation(1),
            launches: vec![
                Launch {
                    op: Op::Scale { alpha: 2.0 },
                    dims: d,
                    inputs: vec![bx],
                    output: by,
                },
                Launch {
                    op: Op::Relu,
                    dims: d,
                    inputs: vec![by],
                    output: bx,
                },
            ],
        })
        .unwrap();
    assert!(dev.wait(t, Duration::from_secs(30)).unwrap().is_ok());
    let mut got = vec![0f32; n];
    dev.read(bx, 0, f32_bytes_mut(&mut got)).unwrap();
    for (g, v) in got.iter().zip(&x) {
        assert_eq!(*g, (2.0 * v).max(0.0));
    }
    dev.synchronize().unwrap();
    dev.free(bx).unwrap();
    dev.free(by).unwrap();
}

#[test]
#[ignore = "requires an AMD GPU with the ROCm HIP runtime and hiprtc"]
fn bad_launches_are_rejected_not_executed() {
    let dev = first_device();
    let small = dev.alloc(16).unwrap();
    let d = Dims {
        m: 1,
        n: 1 << 20,
        k: 1,
    };
    let r = dev.submit(Submission {
        generation: Generation(1),
        launches: vec![Launch {
            op: Op::Copy,
            dims: d,
            inputs: vec![small],
            output: small,
        }],
    });
    assert!(
        r.is_err(),
        "out-of-bounds launch must be rejected at submit"
    );
    assert!(dev.free(constellation_core::BufferHandle(999_999)).is_err());
    let mut big = vec![0u8; 32];
    assert!(dev.read(small, 0, &mut big).is_err());
    dev.free(small).unwrap();
}
