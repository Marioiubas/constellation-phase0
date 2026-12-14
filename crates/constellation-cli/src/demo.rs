//! The demo graph and graph-level verification against the CPU reference.
//!
//! Demo (two independent branches the scheduler can place on different
//! devices, then a join):
//! ```text
//!   p = relu(a @ b)         q = 0.5 * (c @ d)
//!          \                 /
//!           t = p + q ; u = softmax_rows(t) ; v = reduce_sum(u)   outputs u, v
//! ```

use clap::Args;
use constellation_core::{
    Error, Graph, GraphBuilder, HostTensors, Op, Result, Shape, TensorId, reference,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::ExitCode;

#[derive(Args, Debug, Clone)]
pub struct DemoShape {
    /// Matrix size N of the demo graph (N x N matmuls).
    #[arg(long, default_value_t = 256)]
    pub size: u32,
    /// Seed of the deterministic input data.
    #[arg(long, default_value_t = 7)]
    pub seed: u64,
}

pub fn graph(n: u32) -> Result<Graph> {
    if n == 0 {
        return Err(Error::InvalidArgument("--size must be > 0".into()));
    }
    let mut g = GraphBuilder::new();
    let a = g.input("a", Shape::matrix(n, n))?;
    let b = g.input("b", Shape::matrix(n, n))?;
    let c = g.input("c", Shape::matrix(n, n))?;
    let d = g.input("d", Shape::matrix(n, n))?;
    let ab = g.matmul(a, b)?;
    let p = g.relu(ab)?;
    let cd = g.matmul(c, d)?;
    let q = g.scale(cd, 0.5)?;
    let t = g.add(p, q)?;
    let u = g.softmax_rows(t)?;
    let v = g.reduce_sum(u)?;
    g.name(u, "probs")?;
    g.name(v, "total")?;
    g.output(u)?;
    g.output(v)?;
    g.build()
}

/// Deterministic data for every graph input (seed + input position).
pub fn inputs(graph: &Graph, seed: u64) -> HostTensors {
    graph
        .inputs
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let n = graph.tensor(t).shape.numel() as usize;
            (t, reference::test_data(n, seed.wrapping_add(i as u64)))
        })
        .collect()
}

pub fn named(graph: &Graph, h: &HostTensors) -> BTreeMap<String, Vec<f32>> {
    h.iter()
        .map(|(t, v)| (graph.tensor(*t).name.clone(), v.clone()))
        .collect()
}

pub fn export(s: &DemoShape, graph_path: &Path, inputs_path: &Path) -> Result<ExitCode> {
    let g = graph(s.size)?;
    let io = |p: &Path, e: std::io::Error| Error::Io(format!("{}: {e}", p.display()));
    std::fs::write(graph_path, g.to_json()?).map_err(|e| io(graph_path, e))?;
    let v = serde_json::to_string(&named(&g, &inputs(&g, s.seed)))
        .map_err(|e| Error::Internal(e.to_string()))?;
    std::fs::write(inputs_path, v).map_err(|e| io(inputs_path, e))?;
    println!(
        "wrote {} and {}",
        graph_path.display(),
        inputs_path.display()
    );
    Ok(ExitCode::SUCCESS)
}

/// One graph output compared with the reference.
#[derive(Debug, Clone)]
pub struct Check {
    pub name: String,
    pub max_abs_err: f32,
    pub bound: f32,
    pub ok: bool,
}

fn maxabs(v: &[f32]) -> f32 {
    v.iter().fold(0.0f32, |m, &x| m.max(x.abs()))
}

/// Compare `got` with the reference. Each tensor carries an absolute error
/// bound: the producing op's `reference::tolerance_for` at the strided
/// accumulation class (atol + rtol * max|out|)
/// plus the inputs' bounds propagated through the op. Propagation is
/// root-sum-square over accumulated elements (upstream rounding errors are
/// uncorrelated): matmul sqrt(k) * (b_a * max|b| + b_b * max|a|),
/// reduce_sum sqrt(n) * b, softmax_rows 2 * b * max|out| (first-order
/// sensitivity: d out_i = out_i * (d x_i - sum_j out_j d x_j), capped at 1),
/// scale |alpha| * b, mul b_x * max|y| + b_y * max|x|, add/saxpy summed,
/// copy/relu b. A safety factor of 4 covers reassociation differences
/// between backends (FMA, reduction order). This is a heuristic, not a
/// worst-case bound; per-op worst-case tolerances live in
/// `core::reference::tolerance` and are what backend tests use.
pub fn verify(graph: &Graph, inputs: &HostTensors, got: &HostTensors) -> Result<Vec<Check>> {
    let mut all = graph.clone();
    all.outputs = graph.nodes.iter().map(|n| n.output).collect();
    let vals = {
        let mut v = reference::run_graph(&all, inputs)?;
        v.extend(inputs.iter().map(|(k, x)| (*k, x.clone())));
        v
    };
    let mut bound: BTreeMap<TensorId, f32> = graph.inputs.iter().map(|&t| (t, 0.0)).collect();
    for node in &graph.nodes {
        let d = graph.dims(node.id);
        let ins: Vec<&[f32]> = node.inputs.iter().map(|t| vals[t].as_slice()).collect();
        // Backend-agnostic: the looser strided-accumulation class covers
        // every device kind a demo run may place this node on.
        let (rtol, atol) =
            reference::tolerance_for(&node.op, d, &ins, reference::Accumulation::Strided256);
        let out = &vals[&node.output];
        let own = atol + rtol * maxabs(out);
        let b = |i: usize| bound[&node.inputs[i]];
        let prop = match &node.op {
            Op::Fill { .. } => 0.0,
            Op::Matmul => (d.k as f32).sqrt() * (b(0) * maxabs(ins[1]) + b(1) * maxabs(ins[0])),
            Op::ReduceSum => (d.n as f32).sqrt() * b(0),
            // Outputs lie in [0, 1], so 1 caps any absolute error.
            Op::SoftmaxRows => (2.0 * b(0) * maxabs(out)).min(1.0),
            Op::Scale { alpha } => alpha.abs() * b(0),
            Op::Saxpy { alpha } => alpha.abs() * b(0) + b(1),
            Op::Mul => b(0) * maxabs(ins[1]) + b(1) * maxabs(ins[0]),
            Op::Add => b(0) + b(1),
            _ => node.inputs.iter().map(|t| bound[t]).fold(0.0, f32::max),
        };
        bound.insert(node.output, own + prop);
    }
    let mut checks = Vec::new();
    for &t in &graph.outputs {
        let exp = &vals[&t];
        let g = got
            .get(&t)
            .ok_or_else(|| Error::Internal(format!("missing output {t}")))?;
        let lim = 4.0 * bound[&t];
        let err = if g.len() == exp.len() {
            g.iter()
                .zip(exp)
                .map(|(a, b)| {
                    if a.is_nan() != b.is_nan() {
                        f32::INFINITY
                    } else {
                        (a - b).abs()
                    }
                })
                .fold(0.0f32, f32::max)
        } else {
            f32::INFINITY
        };
        checks.push(Check {
            name: graph.tensor(t).name.clone(),
            max_abs_err: err,
            bound: lim,
            ok: err <= lim,
        });
    }
    Ok(checks)
}
