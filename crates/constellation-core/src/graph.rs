//! Graph IR: a DAG of single-output ops over typed tensors.
//!
//! Tensors are values (SSA): each is either a graph input (supplied at run
//! time) or the output of exactly one node. Nodes are appended in a valid
//! topological order by construction, so node index order is always a
//! topological order. Graphs serialize to JSON (ComputeMesh job payloads,
//! the CLI `--graph` flag).

use crate::error::{Error, Result};
use crate::op::{Dims, Op};
use crate::types::{DType, NodeId, Shape, TensorId};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorRole {
    /// Supplied by the caller at run time.
    Input,
    /// Produced by a node.
    Intermediate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorDesc {
    pub id: TensorId,
    pub name: String,
    pub shape: Shape,
    pub dtype: DType,
    pub role: TensorRole,
    /// Producing node, `None` for inputs.
    pub producer: Option<NodeId>,
}

impl TensorDesc {
    pub fn bytes(&self) -> u64 {
        self.shape.bytes(self.dtype)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub id: NodeId,
    pub op: Op,
    pub inputs: Vec<TensorId>,
    pub output: TensorId,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Graph {
    pub tensors: Vec<TensorDesc>,
    pub nodes: Vec<Node>,
    /// Graph inputs in declaration order.
    pub inputs: Vec<TensorId>,
    /// Tensors the caller wants back, in declaration order.
    pub outputs: Vec<TensorId>,
}

impl Graph {
    pub fn tensor(&self, id: TensorId) -> &TensorDesc {
        &self.tensors[id.0 as usize]
    }
    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.0 as usize]
    }
    /// Node ids in a valid topological order (index order).
    pub fn topo_order(&self) -> Vec<NodeId> {
        self.nodes.iter().map(|n| n.id).collect()
    }
    /// Nodes that read `t`.
    pub fn consumers(&self, t: TensorId) -> Vec<NodeId> {
        self.nodes
            .iter()
            .filter(|n| n.inputs.contains(&t))
            .map(|n| n.id)
            .collect()
    }
    /// Predecessor nodes of `n` (producers of its inputs), deduplicated.
    pub fn predecessors(&self, n: NodeId) -> Vec<NodeId> {
        let mut v: Vec<NodeId> = self
            .node(n)
            .inputs
            .iter()
            .filter_map(|&t| self.tensor(t).producer)
            .collect();
        v.sort();
        v.dedup();
        v
    }
    /// Successor nodes of `n` (consumers of its output).
    pub fn successors(&self, n: NodeId) -> Vec<NodeId> {
        self.consumers(self.node(n).output)
    }
    /// Launch dims for a node.
    pub fn dims(&self, n: NodeId) -> Dims {
        let node = self.node(n);
        let ins: Vec<&Shape> = node.inputs.iter().map(|&t| &self.tensor(t).shape).collect();
        node.op.dims(&ins, &self.tensor(node.output).shape)
    }
    pub fn input_by_name(&self, name: &str) -> Option<TensorId> {
        self.inputs
            .iter()
            .copied()
            .find(|&t| self.tensor(t).name == name)
    }

    /// Structural validation (ids in range, SSA, topological, shapes).
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(Error::InvalidGraph(m));
        for (i, t) in self.tensors.iter().enumerate() {
            if t.id.0 as usize != i {
                return bad(format!("tensor index {i} has id {}", t.id));
            }
            check_numel(&t.shape)?;
            // Every portable op is f32; a new dtype must extend the op set
            // and the kernels before it can appear in a graph.
            match t.dtype {
                DType::F32 => {}
            }
            match (t.role, t.producer) {
                (TensorRole::Input, Some(p)) => {
                    return bad(format!("input {} claims producer {p}", t.id));
                }
                (TensorRole::Intermediate, None) => {
                    return bad(format!("intermediate {} has no producer", t.id));
                }
                // The producer must own it: otherwise nothing ever computes
                // the tensor, and an out-of-range id would index past `nodes`.
                (TensorRole::Intermediate, Some(p))
                    if self.nodes.get(p.0 as usize).map(|n| n.output) != Some(t.id) =>
                {
                    return bad(format!("{} is not the output of its producer {p}", t.id));
                }
                _ => {}
            }
            if t.role == TensorRole::Input
                && self.inputs.iter().filter(|&&x| x == t.id).count() != 1
            {
                return bad(format!("input {} must be listed exactly once", t.id));
            }
        }
        for (i, n) in self.nodes.iter().enumerate() {
            if n.id.0 as usize != i {
                return bad(format!("node index {i} has id {}", n.id));
            }
            let Some(out) = self.tensors.get(n.output.0 as usize) else {
                return bad(format!("{}: dangling output {}", n.id, n.output));
            };
            if out.producer != Some(n.id) || out.role != TensorRole::Intermediate {
                return bad(format!("{}: output {} not owned", n.id, n.output));
            }
            let mut shapes = Vec::new();
            for &t in &n.inputs {
                let Some(td) = self.tensors.get(t.0 as usize) else {
                    return bad(format!("{}: dangling input {t}", n.id));
                };
                if let Some(p) = td.producer
                    && p >= n.id
                {
                    return bad(format!("{}: input {t} produced later by {p}", n.id));
                }
                shapes.push(&td.shape);
            }
            let fill = matches!(n.op, Op::Fill { .. }).then_some(&out.shape);
            let want = n.op.output_shape(&shapes, fill)?;
            if want != out.shape {
                return bad(format!(
                    "{}: output shape {} != inferred {want}",
                    n.id, out.shape
                ));
            }
        }
        for &t in &self.inputs {
            if self.tensors.get(t.0 as usize).map(|d| d.role) != Some(TensorRole::Input) {
                return bad(format!("input list holds non-input {t}"));
            }
        }
        if self.outputs.is_empty() {
            return bad("graph has no outputs".into());
        }
        for &t in &self.outputs {
            if t.0 as usize >= self.tensors.len() {
                return bad(format!("dangling output {t}"));
            }
        }
        Ok(())
    }

    /// Stable 64-bit structural fingerprint (FNV-1a over the JSON form);
    /// used to key scheduler hysteresis state across runs.
    pub fn fingerprint(&self) -> u64 {
        let s = serde_json::to_string(self).unwrap_or_default();
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in s.bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// JSON form, readable by [`Graph::from_json`]. An error if an op has an
    /// infinite or NaN parameter: JSON cannot hold one.
    pub fn to_json(&self) -> Result<String> {
        for n in &self.nodes {
            let p = match n.op {
                Op::Fill { value } => value,
                Op::Scale { alpha } | Op::Saxpy { alpha } => alpha,
                _ => 0.0,
            };
            if !p.is_finite() {
                return Err(Error::InvalidGraph(format!(
                    "{}: parameter {p} cannot be written as JSON",
                    n.id
                )));
            }
        }
        Ok(serde_json::to_string_pretty(self)?)
    }
    pub fn from_json(s: &str) -> Result<Graph> {
        let g: Graph = serde_json::from_str(s)?;
        g.validate()?;
        Ok(g)
    }
}

/// Largest supported element count per tensor (kernels index with u32).
pub const MAX_NUMEL: u64 = u32::MAX as u64;

fn check_numel(shape: &Shape) -> Result<()> {
    if shape.checked_numel().is_none_or(|n| n > MAX_NUMEL) {
        return Err(Error::InvalidGraph(format!(
            "tensor {shape} has more than {MAX_NUMEL} elements"
        )));
    }
    Ok(())
}

/// Incremental builder. Every method validates shapes immediately.
#[derive(Debug, Default, Clone)]
pub struct GraphBuilder {
    g: Graph,
}

impl GraphBuilder {
    pub fn new() -> GraphBuilder {
        GraphBuilder::default()
    }

    pub fn input(&mut self, name: &str, shape: Shape) -> Result<TensorId> {
        check_numel(&shape)?;
        if shape.rank() == 0 || shape.numel() == 0 {
            return Err(Error::InvalidGraph(format!("input {name}: empty shape")));
        }
        let id = TensorId(self.g.tensors.len() as u32);
        self.g.tensors.push(TensorDesc {
            id,
            name: name.to_string(),
            shape,
            dtype: DType::F32,
            role: TensorRole::Input,
            producer: None,
        });
        self.g.inputs.push(id);
        Ok(id)
    }

    /// Generic op append. `fill_shape` only for [`Op::Fill`].
    pub fn op(
        &mut self,
        op: Op,
        inputs: &[TensorId],
        fill_shape: Option<Shape>,
    ) -> Result<TensorId> {
        let mut shapes = Vec::with_capacity(inputs.len());
        for &t in inputs {
            let td = self
                .g
                .tensors
                .get(t.0 as usize)
                .ok_or_else(|| Error::InvalidGraph(format!("unknown tensor {t}")))?;
            shapes.push(&td.shape);
        }
        let shape = op.output_shape(&shapes, fill_shape.as_ref())?;
        check_numel(&shape)?;
        let nid = NodeId(self.g.nodes.len() as u32);
        let tid = TensorId(self.g.tensors.len() as u32);
        self.g.tensors.push(TensorDesc {
            id: tid,
            name: format!("{}_{}", op.kind().name(), nid.0),
            shape,
            dtype: DType::F32,
            role: TensorRole::Intermediate,
            producer: Some(nid),
        });
        self.g.nodes.push(Node {
            id: nid,
            op,
            inputs: inputs.to_vec(),
            output: tid,
        });
        Ok(tid)
    }

    pub fn fill(&mut self, shape: Shape, value: f32) -> Result<TensorId> {
        self.op(Op::Fill { value }, &[], Some(shape))
    }
    pub fn copy(&mut self, a: TensorId) -> Result<TensorId> {
        self.op(Op::Copy, &[a], None)
    }
    pub fn add(&mut self, a: TensorId, b: TensorId) -> Result<TensorId> {
        self.op(Op::Add, &[a, b], None)
    }
    pub fn mul(&mut self, a: TensorId, b: TensorId) -> Result<TensorId> {
        self.op(Op::Mul, &[a, b], None)
    }
    pub fn scale(&mut self, a: TensorId, alpha: f32) -> Result<TensorId> {
        self.op(Op::Scale { alpha }, &[a], None)
    }
    pub fn saxpy(&mut self, alpha: f32, x: TensorId, y: TensorId) -> Result<TensorId> {
        self.op(Op::Saxpy { alpha }, &[x, y], None)
    }
    pub fn relu(&mut self, a: TensorId) -> Result<TensorId> {
        self.op(Op::Relu, &[a], None)
    }
    pub fn matmul(&mut self, a: TensorId, b: TensorId) -> Result<TensorId> {
        self.op(Op::Matmul, &[a, b], None)
    }
    pub fn reduce_sum(&mut self, a: TensorId) -> Result<TensorId> {
        self.op(Op::ReduceSum, &[a], None)
    }
    pub fn softmax_rows(&mut self, a: TensorId) -> Result<TensorId> {
        self.op(Op::SoftmaxRows, &[a], None)
    }

    /// Mark a tensor as a graph output (returned by `run`).
    pub fn output(&mut self, t: TensorId) -> Result<()> {
        if t.0 as usize >= self.g.tensors.len() {
            return Err(Error::InvalidGraph(format!("unknown tensor {t}")));
        }
        if !self.g.outputs.contains(&t) {
            self.g.outputs.push(t);
        }
        Ok(())
    }

    /// Rename a tensor (outputs are looked up by name in FFI/Python).
    pub fn name(&mut self, t: TensorId, name: &str) -> Result<()> {
        let td = self
            .g
            .tensors
            .get_mut(t.0 as usize)
            .ok_or_else(|| Error::InvalidGraph(format!("unknown tensor {t}")))?;
        td.name = name.to_string();
        Ok(())
    }

    pub fn shape(&self, t: TensorId) -> Option<&Shape> {
        self.g.tensors.get(t.0 as usize).map(|d| &d.shape)
    }

    pub fn build(self) -> Result<Graph> {
        self.g.validate()?;
        Ok(self.g)
    }
}
