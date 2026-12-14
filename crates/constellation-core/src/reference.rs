//! Single-threaded CPU reference implementation of every op: the
//! correctness oracle for all backends and for heterogeneous runs.
//!
//! Tolerance policy (see ARCHITECTURE.md section 15): every backend test
//! compares with [`allclose`] at the bounds returned by [`tolerance`], which
//! scale with the problem: matmul by `k * eps * max|a| * max|b|`,
//! reduce_sum by `n * eps * sum|x|` (summation order differs across
//! devices; FMA contraction is allowed). Elementwise ops use the fixed
//! `RTOL`/`ATOL`.

use crate::error::{Error, Result};
use crate::op::{Dims, Op};

/// Default comparison tolerances for backend-vs-reference checks.
pub const RTOL: f32 = 1e-4;
pub const ATOL: f32 = 1e-5;

/// Expected input lengths for an op launch.
pub fn input_lens(op: &Op, d: Dims) -> Vec<usize> {
    let n = d.n as usize;
    match op {
        Op::Fill { .. } => vec![],
        Op::Copy | Op::Scale { .. } | Op::Relu | Op::ReduceSum => vec![n],
        Op::Add | Op::Mul | Op::Saxpy { .. } => vec![n, n],
        Op::Matmul => vec![d.m as usize * d.k as usize, d.k as usize * d.n as usize],
        Op::SoftmaxRows => vec![d.m as usize * d.n as usize],
    }
}

/// Expected output length for an op launch.
pub fn output_len(op: &Op, d: Dims) -> usize {
    match op {
        Op::ReduceSum => 1,
        Op::Matmul | Op::SoftmaxRows => d.m as usize * d.n as usize,
        _ => d.n as usize,
    }
}

/// Run `op` on host slices. Validates lengths.
pub fn execute(op: &Op, d: Dims, inputs: &[&[f32]], out: &mut [f32]) -> Result<()> {
    let want = input_lens(op, d);
    if inputs.len() != want.len() || inputs.iter().zip(&want).any(|(a, &w)| a.len() != w) {
        return Err(Error::InvalidArgument(format!(
            "{:?}: input lengths {:?}, expected {:?}",
            op.kind(),
            inputs.iter().map(|a| a.len()).collect::<Vec<_>>(),
            want
        )));
    }
    if out.len() != output_len(op, d) {
        return Err(Error::InvalidArgument(format!(
            "{:?}: output length {}, expected {}",
            op.kind(),
            out.len(),
            output_len(op, d)
        )));
    }
    match *op {
        Op::Fill { value } => out.fill(value),
        Op::Copy => out.copy_from_slice(inputs[0]),
        Op::Add => zip2(inputs, out, |a, b| a + b),
        Op::Mul => zip2(inputs, out, |a, b| a * b),
        Op::Scale { alpha } => map1(inputs[0], out, |a| alpha * a),
        Op::Saxpy { alpha } => zip2(inputs, out, |x, y| alpha * x + y),
        Op::Relu => map1(inputs[0], out, |a| if a > 0.0 { a } else { 0.0 }),
        Op::Matmul => {
            let (m, k, n) = (d.m as usize, d.k as usize, d.n as usize);
            let (a, b) = (inputs[0], inputs[1]);
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f32;
                    for p in 0..k {
                        acc += a[i * k + p] * b[p * n + j];
                    }
                    out[i * n + j] = acc;
                }
            }
        }
        Op::ReduceSum => {
            // f64 accumulation: the oracle should be the most accurate party.
            out[0] = inputs[0].iter().map(|&x| x as f64).sum::<f64>() as f32;
        }
        Op::SoftmaxRows => {
            let (m, n) = (d.m as usize, d.n as usize);
            for r in 0..m {
                let row = &inputs[0][r * n..(r + 1) * n];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for (o, &x) in out[r * n..(r + 1) * n].iter_mut().zip(row) {
                    *o = (x - mx).exp();
                    sum += *o;
                }
                for o in &mut out[r * n..(r + 1) * n] {
                    *o /= sum;
                }
            }
        }
    }
    Ok(())
}

fn map1(a: &[f32], out: &mut [f32], f: impl Fn(f32) -> f32) {
    for (o, &x) in out.iter_mut().zip(a) {
        *o = f(x);
    }
}

fn zip2(inputs: &[&[f32]], out: &mut [f32], f: impl Fn(f32, f32) -> f32) {
    for ((o, &a), &b) in out.iter_mut().zip(inputs[0]).zip(inputs[1]) {
        *o = f(a, b);
    }
}

/// Largest violation of `|a-b| <= atol + rtol*|b|`, or `None` if all close.
/// Returns `Some((index, a, b))` for the worst offending element.
pub fn first_mismatch(a: &[f32], b: &[f32], rtol: f32, atol: f32) -> Option<(usize, f32, f32)> {
    if a.len() != b.len() {
        return Some((usize::MAX, a.len() as f32, b.len() as f32));
    }
    a.iter()
        .zip(b)
        .enumerate()
        .find(|(_, (x, y))| {
            let (x, y) = (**x, **y);
            !((x - y).abs() <= atol + rtol * y.abs() || (x.is_nan() && y.is_nan()))
        })
        .map(|(i, (x, y))| (i, *x, *y))
}

/// Comparison bounds `(rtol, atol)` for `op` at `dims` with these inputs.
/// Required by every backend-vs-reference test.
pub fn tolerance(op: &Op, d: Dims, inputs: &[&[f32]]) -> (f32, f32) {
    let eps = f32::EPSILON as f64;
    let maxabs = |v: &[f32]| v.iter().fold(0.0f64, |m, &x| m.max((x as f64).abs()));
    match op {
        Op::Matmul if inputs.len() == 2 => {
            let atol = 2.0 * d.k as f64 * eps * maxabs(inputs[0]) * maxabs(inputs[1]);
            (1e-4, (atol as f32).max(ATOL))
        }
        Op::ReduceSum if !inputs.is_empty() => {
            let sum: f64 = inputs[0].iter().map(|&x| (x as f64).abs()).sum();
            let atol = 2.0 * (d.n as f64).sqrt().max(1.0) * eps * sum;
            (1e-4, (atol as f32).max(ATOL))
        }
        Op::SoftmaxRows => (1e-4, 1e-6_f32.max(ATOL)),
        _ => (RTOL, ATOL),
    }
}

/// `true` if every element satisfies `|a-b| <= atol + rtol*|b|`.
pub fn allclose(a: &[f32], b: &[f32], rtol: f32, atol: f32) -> bool {
    first_mismatch(a, b, rtol, atol).is_none()
}

/// Deterministic pseudo-random test data in [-1, 1) (xorshift; no deps).
pub fn test_data(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Run a whole graph on the reference implementation. `inputs` must hold
/// every graph input; returns the graph outputs.
pub fn run_graph(
    graph: &crate::graph::Graph,
    inputs: &crate::executor::HostTensors,
) -> Result<crate::executor::HostTensors> {
    graph.validate()?;
    let mut vals: std::collections::BTreeMap<crate::types::TensorId, Vec<f32>> = Default::default();
    for &t in &graph.inputs {
        let v = inputs.get(&t).ok_or_else(|| {
            Error::InvalidArgument(format!("missing input {}", graph.tensor(t).name))
        })?;
        if v.len() as u64 != graph.tensor(t).shape.numel() {
            return Err(Error::InvalidArgument(format!(
                "input {}: {} elements, expected {}",
                graph.tensor(t).name,
                v.len(),
                graph.tensor(t).shape.numel()
            )));
        }
        vals.insert(t, v.clone());
    }
    for node in &graph.nodes {
        let d = graph.dims(node.id);
        let mut out = vec![0.0f32; output_len(&node.op, d)];
        {
            let ins: Vec<&[f32]> = node.inputs.iter().map(|t| vals[t].as_slice()).collect();
            execute(&node.op, d, &ins, &mut out)?;
        }
        vals.insert(node.output, out);
    }
    Ok(graph
        .outputs
        .iter()
        .map(|&t| (t, vals.remove(&t).unwrap_or_default()))
        .collect())
}
