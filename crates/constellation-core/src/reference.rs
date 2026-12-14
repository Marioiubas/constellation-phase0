//! Single-threaded CPU reference implementation of every op: the
//! correctness oracle for all backends and for heterogeneous runs.
//!
//! Tolerance policy (see ARCHITECTURE.md section 15): every backend test
//! compares with [`allclose`] at the bounds returned by [`tolerance`], which
//! scale with the problem: matmul by `k * eps * max|a| * max|b|`,
//! reduce_sum by `2*sqrt(n) * eps * sum|x|` for compensated kernels or
//! `(ceil(n/256)+8) * eps * sum|x|` for strided f32 kernels (see
//! [`Accumulation`]); softmax_rows is held to a relative bound (strided
//! row-sum growth) with a negligible absolute floor. Elementwise ops use the fixed `RTOL`/`ATOL`.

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

/// Byte sizes a launch reads from each input and writes to its output,
/// computed with checked arithmetic. `None` if any size overflows `u64`
/// (caller-chosen dims such as softmax at m = n = 2^31 would otherwise
/// wrap `elems * 4` to a tiny number and pass every buffer-size check).
/// Every GPU backend validates launches through this helper.
pub fn launch_bytes(op: &Op, d: Dims) -> Option<(Vec<u64>, u64)> {
    let m = u64::from(d.m);
    let n = u64::from(d.n);
    let k = u64::from(d.k);
    let ins: Vec<u64> = match op {
        Op::Fill { .. } => vec![],
        Op::Copy | Op::Scale { .. } | Op::Relu | Op::ReduceSum => vec![n],
        Op::Add | Op::Mul | Op::Saxpy { .. } => vec![n, n],
        Op::Matmul => vec![m.checked_mul(k)?, k.checked_mul(n)?],
        Op::SoftmaxRows => vec![m.checked_mul(n)?],
    };
    let out = match op {
        Op::ReduceSum => 1,
        Op::Matmul | Op::SoftmaxRows => m.checked_mul(n)?,
        _ => n,
    };
    let ins = ins
        .into_iter()
        .map(|e| e.checked_mul(4))
        .collect::<Option<Vec<_>>>()?;
    Some((ins, out.checked_mul(4)?))
}

/// [`launch_bytes`] for backends whose kernels index with 32-bit
/// integers (WGSL, HLSL, OpenCL SPIR-V): additionally rejects any buffer
/// of more than `u32::MAX` elements.
pub fn launch_bytes_u32(op: &Op, d: Dims) -> Option<(Vec<u64>, u64)> {
    let (ins, out) = launch_bytes(op, d)?;
    let limit = u64::from(u32::MAX) * 4;
    (ins.iter().all(|&b| b <= limit) && out <= limit).then_some((ins, out))
}

/// Numerically careful softmax of one row: f32 max (exact), then the
/// exponentials, their sum and the division in f64, rounded once to f32.
/// Shared by the oracle and the CPU backend so both stay bit-identical.
pub fn softmax_row(row: &[f32], out: &mut [f32]) {
    let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = row.iter().map(|&x| f64::from(x - mx).exp()).sum();
    for (o, &x) in out.iter_mut().zip(row) {
        *o = (f64::from(x - mx).exp() / sum) as f32;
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
                softmax_row(&inputs[0][r * n..(r + 1) * n], &mut out[r * n..(r + 1) * n]);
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

/// How a kernel accumulates long sums (reduce_sum, the softmax row sum).
/// Selects the tolerance class in [`tolerance_for`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Accumulation {
    /// Compensated, pairwise or f64 sums (CPU, MSL, HLSL, CUDA, HIP):
    /// error ~ 2*sqrt(n)*eps.
    Compensated,
    /// Plain-f32 per-lane strided loops over 256 lanes followed by a
    /// log2(256)-level tree (WGSL on Metal/Vulkan, Level Zero rspirv):
    /// worst case (ceil(n/256) + 8) * eps.
    Strided256,
}

/// Comparison bounds `(rtol, atol)` for `op` at `dims` with these inputs,
/// for kernels with compensated accumulation (the tight default).
/// Required by every backend-vs-reference test; see [`tolerance_for`].
pub fn tolerance(op: &Op, d: Dims, inputs: &[&[f32]]) -> (f32, f32) {
    tolerance_for(op, d, inputs, Accumulation::Compensated)
}

/// Comparison bounds for a kernel of accumulation class `acc`.
pub fn tolerance_for(op: &Op, d: Dims, inputs: &[&[f32]], acc: Accumulation) -> (f32, f32) {
    let eps = f32::EPSILON as f64;
    let maxabs = |v: &[f32]| v.iter().fold(0.0f64, |m, &x| m.max((x as f64).abs()));
    let n = d.n as f64;
    // Error growth (in units of eps) of an n-term sum by each class.
    let sqrt_terms = 2.0 * n.sqrt().max(1.0);
    let strided_terms = sqrt_terms.max((n / 256.0).ceil() + 8.0);
    let terms = match acc {
        Accumulation::Compensated => sqrt_terms,
        Accumulation::Strided256 => strided_terms,
    };
    match op {
        Op::Matmul if inputs.len() == 2 => {
            let atol = 2.0 * d.k as f64 * eps * maxabs(inputs[0]) * maxabs(inputs[1]);
            (1e-4, (atol as f32).max(ATOL))
        }
        Op::ReduceSum if !inputs.is_empty() => {
            let sum: f64 = inputs[0].iter().map(|&x| (x as f64).abs()).sum();
            let atol = terms * eps * sum;
            (1e-4, (atol as f32).max(ATOL))
        }
        Op::SoftmaxRows => {
            // Relative bound: a few ulp of exp/division plus the row-sum
            // error. Every shipped softmax kernel (MSL, WGSL, CUDA, HIP,
            // HLSL, rspirv) sums the row with per-lane f32 strided loops
            // and a tree, so the strided growth applies whatever `acc`
            // says. The absolute floor is far below any normal output (it
            // only absorbs denormal flush-to-zero on GPUs), so a
            // normalisation defect cannot hide inside it even for wide rows.
            let rtol = (1e-4f64).max((strided_terms + 8.0) * eps);
            (rtol as f32, 1e-30)
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_bytes_is_checked() {
        let d = Dims { m: 3, n: 5, k: 7 };
        assert_eq!(
            launch_bytes(&Op::Matmul, d),
            Some((vec![3 * 7 * 4, 7 * 5 * 4], 3 * 5 * 4))
        );
        // m * n = 2^62 elements; * 4 bytes wraps u64 to 0 unchecked.
        let huge = Dims {
            m: 1 << 31,
            n: 1 << 31,
            k: 1,
        };
        assert_eq!(launch_bytes(&Op::SoftmaxRows, huge), None);
        // Fits u64 but not the 32-bit kernel index range.
        let wide = Dims {
            m: 1 << 16,
            n: 1 << 17,
            k: 1,
        };
        assert!(launch_bytes(&Op::SoftmaxRows, wide).is_some());
        assert_eq!(launch_bytes_u32(&Op::SoftmaxRows, wide), None);
        assert!(launch_bytes_u32(&Op::SoftmaxRows, d).is_some());
    }

    #[test]
    fn softmax_bound_is_relative() {
        let d = Dims {
            m: 1,
            n: 1 << 20,
            k: 1,
        };
        let (rtol, atol) = tolerance(&Op::SoftmaxRows, d, &[]);
        // Outputs are ~1/n ~ 1e-6: the absolute floor must be far below,
        // and the relative bound well under 0.1 %.
        assert!(atol < 1e-20, "{atol}");
        assert!(rtol < 1e-3, "{rtol}");
        let narrow = Dims {
            m: 4,
            n: 4096,
            k: 1,
        };
        assert_eq!(tolerance(&Op::SoftmaxRows, narrow, &[]).0, 1e-4);
        // reduce_sum: the strided class is looser only for large n.
        let x = vec![1.0f32; 1 << 20];
        let (_, tight) = tolerance(&Op::ReduceSum, d, &[&x]);
        let (_, loose) = tolerance_for(&Op::ReduceSum, d, &[&x], Accumulation::Strided256);
        assert!(loose > 1.9 * tight, "{loose} vs {tight}");
    }
}
