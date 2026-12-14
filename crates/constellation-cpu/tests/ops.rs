//! Exhaustive op tests for the CPU kernels: every op, many shapes, several
//! thread counts, against (a) independent naive scalar implementations
//! written here with f64 accumulation and (b) the core reference oracle.

use constellation_core::op::{Dims, Op, OpKind};
use constellation_core::reference::{self, input_lens, output_len, test_data, tolerance};
use constellation_cpu::kernels::{self, REDUCE_BLOCK};

const THREADS: [usize; 5] = [1, 2, 3, 4, 8];

/// Independent naive implementation (f64 accumulation, no shared code).
fn naive(op: &Op, d: Dims, ins: &[&[f32]]) -> Vec<f32> {
    let (m, n, k) = (d.m as usize, d.n as usize, d.k as usize);
    match *op {
        Op::Fill { value } => vec![value; n],
        Op::Copy => ins[0].to_vec(),
        Op::Add => (0..n).map(|i| ins[0][i] + ins[1][i]).collect(),
        Op::Mul => (0..n).map(|i| ins[0][i] * ins[1][i]).collect(),
        Op::Scale { alpha } => (0..n).map(|i| alpha * ins[0][i]).collect(),
        Op::Saxpy { alpha } => (0..n).map(|i| alpha * ins[0][i] + ins[1][i]).collect(),
        Op::Relu => (0..n).map(|i| ins[0][i].max(0.0)).collect(),
        Op::Matmul => {
            let mut o = vec![0.0; m * n];
            for i in 0..m {
                for j in 0..n {
                    let s: f64 = (0..k)
                        .map(|p| ins[0][i * k + p] as f64 * ins[1][p * n + j] as f64)
                        .sum();
                    o[i * n + j] = s as f32;
                }
            }
            o
        }
        Op::ReduceSum => vec![ins[0].iter().map(|&x| x as f64).sum::<f64>() as f32],
        Op::SoftmaxRows => {
            let mut o = vec![0.0; m * n];
            for r in 0..m {
                let row = &ins[0][r * n..(r + 1) * n];
                let mx = row.iter().fold(f64::NEG_INFINITY, |a, &x| a.max(x as f64));
                let e: Vec<f64> = row.iter().map(|&x| (x as f64 - mx).exp()).collect();
                let s: f64 = e.iter().sum();
                for c in 0..n {
                    o[r * n + c] = (e[c] / s) as f32;
                }
            }
            o
        }
    }
}

fn op_of(kind: OpKind) -> Op {
    match kind {
        OpKind::Fill => Op::Fill { value: -2.5 },
        OpKind::Copy => Op::Copy,
        OpKind::Add => Op::Add,
        OpKind::Mul => Op::Mul,
        OpKind::Scale => Op::Scale { alpha: 0.75 },
        OpKind::Saxpy => Op::Saxpy { alpha: -1.25 },
        OpKind::Relu => Op::Relu,
        OpKind::Matmul => Op::Matmul,
        OpKind::ReduceSum => Op::ReduceSum,
        OpKind::SoftmaxRows => Op::SoftmaxRows,
    }
}

fn dims_for(kind: OpKind) -> Vec<Dims> {
    let v = |n| Dims { m: 1, n, k: 1 };
    match kind {
        OpKind::Matmul => [
            (1, 1, 1),
            (1, 7, 3),
            (5, 1, 9),
            (17, 13, 11),
            (64, 64, 64),
            (33, 47, 512),
            (96, 80, 600),
        ]
        .iter()
        .map(|&(m, n, k)| Dims { m, n, k })
        .collect(),
        OpKind::SoftmaxRows => [(1, 1), (1, 5), (3, 7), (64, 33), (300, 257), (1024, 128)]
            .iter()
            .map(|&(m, n)| Dims { m, n, k: 1 })
            .collect(),
        OpKind::ReduceSum => [
            1,
            2,
            31,
            REDUCE_BLOCK as u32 - 1,
            REDUCE_BLOCK as u32,
            REDUCE_BLOCK as u32 + 1,
            1 << 20,
            (1 << 20) + 12345,
        ]
        .into_iter()
        .map(v)
        .collect(),
        _ => [1, 2, 3, 63, 1000, (1 << 15) + 7, (1 << 17) + 3, 1 << 20]
            .into_iter()
            .map(v)
            .collect(),
    }
}

fn check_op(op: Op, d: Dims, seed: u64) {
    let ins_owned: Vec<Vec<f32>> = input_lens(&op, d)
        .iter()
        .enumerate()
        .map(|(i, &n)| test_data(n, seed * 31 + i as u64))
        .collect();
    let ins: Vec<&[f32]> = ins_owned.iter().map(|v| v.as_slice()).collect();
    let mut want = vec![0.0f32; output_len(&op, d)];
    reference::execute(&op, d, &ins, &mut want).unwrap();
    let scalar = naive(&op, d, &ins);
    let (rtol, atol) = tolerance(&op, d, &ins);
    let mut first: Option<Vec<f32>> = None;
    for t in THREADS {
        let mut got = vec![f32::NAN; output_len(&op, d)];
        kernels::execute(&op, d, &ins, &mut got, t).unwrap();
        let ctx = format!("{} {d:?} threads={t}", op.kind().name());
        if let Some(m) = reference::first_mismatch(&got, &want, rtol, atol) {
            panic!("{ctx}: vs reference mismatch {m:?} (rtol {rtol}, atol {atol})");
        }
        if let Some(m) = reference::first_mismatch(&got, &scalar, rtol, atol) {
            panic!("{ctx}: vs naive scalar mismatch {m:?}");
        }
        if op.kind() != OpKind::ReduceSum {
            // Same operation order as the oracle: bit-identical.
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{ctx}: not bit-identical to the reference"
            );
        }
        // Deterministic across thread counts.
        match &first {
            None => first = Some(got),
            Some(f) => assert!(
                f.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{ctx}: result depends on thread count"
            ),
        }
    }
}

#[test]
fn every_op_matches_reference_and_naive_at_every_size_and_thread_count() {
    for kind in OpKind::ALL {
        for (i, d) in dims_for(kind).into_iter().enumerate() {
            check_op(op_of(kind), d, i as u64 + 1);
        }
    }
}

#[test]
fn scalar_parameter_variants() {
    let d = Dims {
        m: 1,
        n: 4097,
        k: 1,
    };
    for v in [0.0f32, 1.0, -1.0, 3.5e7, -1e-30] {
        check_op(Op::Fill { value: v }, d, 3);
        check_op(Op::Scale { alpha: v }, d, 4);
        check_op(Op::Saxpy { alpha: v }, d, 5);
    }
}

#[test]
fn softmax_is_stable_for_large_magnitudes() {
    let (m, n) = (4usize, 9usize);
    let d = Dims {
        m: m as u32,
        n: n as u32,
        k: 1,
    };
    let x: Vec<f32> = test_data(m * n, 9).iter().map(|v| v * 1e4).collect();
    let mut got = vec![0.0; m * n];
    kernels::execute(&Op::SoftmaxRows, d, &[&x], &mut got, 4).unwrap();
    assert!(got.iter().all(|v| v.is_finite() && *v >= 0.0));
    for r in 0..m {
        let s: f32 = got[r * n..(r + 1) * n].iter().sum();
        assert!((s - 1.0).abs() < 1e-5, "row {r} sums to {s}");
    }
}

#[test]
fn special_values_follow_reference_semantics() {
    let x = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        -3.0,
        2.0,
    ];
    let d = Dims {
        m: 1,
        n: x.len() as u32,
        k: 1,
    };
    for op in [Op::Relu, Op::Copy, Op::Scale { alpha: 2.0 }] {
        let mut want = vec![0.0; x.len()];
        reference::execute(&op, d, &[&x], &mut want).unwrap();
        let mut got = vec![0.0; x.len()];
        kernels::execute(&op, d, &[&x], &mut got, 3).unwrap();
        for (a, b) in got.iter().zip(&want) {
            assert!(
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                "{op:?}"
            );
        }
    }
}

#[test]
fn reduce_sum_is_deterministic_and_accurate_on_cancelling_data() {
    // Alternating large +/- values plus small noise: order-sensitive in f32.
    let n = (1 << 20) + 3;
    let x: Vec<f32> = (0..n)
        .map(|i| if i % 2 == 0 { 1e4 } else { -1e4 } + (i % 7) as f32 * 1e-3)
        .collect();
    let d = Dims {
        m: 1,
        n: n as u32,
        k: 1,
    };
    let exact: f64 = x.iter().map(|&v| v as f64).sum();
    let mut bits = None;
    for t in THREADS {
        let mut o = [0.0f32];
        kernels::execute(&Op::ReduceSum, d, &[&x], &mut o, t).unwrap();
        assert!(
            (o[0] as f64 - exact).abs() <= 1e-3 * exact.abs().max(1.0),
            "t={t}: {} vs {exact}",
            o[0]
        );
        match bits {
            None => bits = Some(o[0].to_bits()),
            Some(b) => assert_eq!(b, o[0].to_bits(), "thread-count dependent at t={t}"),
        }
    }
}
