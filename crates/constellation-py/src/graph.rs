//! `Graph` and `GraphBuilder` Python classes.

use crate::convert::{json, make_op, tensor_name, to_py};
use constellation_core::{Error, Graph, GraphBuilder, Shape, TensorId};
use pyo3::prelude::*;

/// An immutable, validated computation graph.
#[pyclass(name = "Graph", module = "constellation._native", frozen)]
#[derive(Clone)]
pub struct PyGraph {
    pub inner: Graph,
}

/// `(tensor_id, name, shape)` description of a tensor.
type TensorTuple = (u32, String, Vec<u32>);

fn describe(g: &Graph, t: TensorId) -> TensorTuple {
    (t.0, tensor_name(g, t), g.tensor(t).shape.0.clone())
}

#[pymethods]
impl PyGraph {
    /// Parse a graph from its JSON form (`Graph::to_json`).
    #[staticmethod]
    fn from_json(s: &str) -> PyResult<PyGraph> {
        let inner = Graph::from_json(s).map_err(to_py)?;
        inner.validate().map_err(to_py)?;
        Ok(PyGraph { inner })
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    /// Structural fingerprint (stable across processes).
    fn fingerprint(&self) -> u64 {
        self.inner.fingerprint()
    }

    /// Graph inputs as `[(id, name, shape)]`, in declaration order.
    #[getter]
    fn inputs(&self) -> Vec<TensorTuple> {
        self.inner
            .inputs
            .iter()
            .map(|&t| describe(&self.inner, t))
            .collect()
    }

    /// Graph outputs as `[(id, name, shape)]`, in declaration order.
    #[getter]
    fn outputs(&self) -> Vec<TensorTuple> {
        self.inner
            .outputs
            .iter()
            .map(|&t| describe(&self.inner, t))
            .collect()
    }

    /// Nodes as `[(node_id, op_name, [input ids], output id)]`.
    #[getter]
    fn nodes(&self) -> Vec<(u32, &'static str, Vec<u32>, u32)> {
        self.inner
            .nodes
            .iter()
            .map(|n| {
                (
                    n.id.0,
                    n.op.kind().name(),
                    n.inputs.iter().map(|t| t.0).collect(),
                    n.output.0,
                )
            })
            .collect()
    }

    /// Total floating-point operations of the graph (cost-model units).
    fn flops(&self) -> f64 {
        self.inner
            .nodes
            .iter()
            .map(|n| n.op.flops(self.inner.dims(n.id)))
            .sum()
    }

    /// The graph serialized as JSON-compatible dict text (alias of to_json).
    fn __repr__(&self) -> String {
        format!(
            "Graph(nodes={}, inputs={}, outputs={}, fingerprint={:#x})",
            self.inner.nodes.len(),
            self.inner.inputs.len(),
            self.inner.outputs.len(),
            self.inner.fingerprint()
        )
    }

    fn __len__(&self) -> usize {
        self.inner.nodes.len()
    }

    /// Dims of every node as `[(m, n, k)]` (index = node id).
    fn node_dims(&self) -> Vec<(u32, u32, u32)> {
        self.inner
            .nodes
            .iter()
            .map(|n| {
                let d = self.inner.dims(n.id);
                (d.m, d.n, d.k)
            })
            .collect()
    }

    /// JSON of the full graph structure (same as `to_json`).
    fn describe_json(&self) -> PyResult<String> {
        json(&self.inner)
    }
}

/// Incremental graph construction. Every op method returns the new tensor
/// id (an `int`). `build()` consumes the builder.
#[pyclass(name = "GraphBuilder", module = "constellation._native")]
pub struct PyGraphBuilder {
    inner: Option<GraphBuilder>,
}

impl PyGraphBuilder {
    fn b(&mut self) -> PyResult<&mut GraphBuilder> {
        self.inner.as_mut().ok_or_else(|| {
            to_py(Error::InvalidArgument(
                "GraphBuilder already built".to_string(),
            ))
        })
    }
}

fn tid(r: constellation_core::Result<TensorId>) -> PyResult<u32> {
    r.map(|t| t.0).map_err(to_py)
}

#[pymethods]
impl PyGraphBuilder {
    #[new]
    fn new() -> Self {
        PyGraphBuilder {
            inner: Some(GraphBuilder::new()),
        }
    }

    fn input(&mut self, name: &str, shape: Vec<u32>) -> PyResult<u32> {
        tid(self.b()?.input(name, Shape::new(&shape)))
    }

    /// Generic op by name: `op("scale", [a], alpha=2.0)`; `fill` needs `shape`.
    #[pyo3(signature = (op, inputs, shape=None, alpha=1.0, value=0.0))]
    fn op(
        &mut self,
        op: &str,
        inputs: Vec<u32>,
        shape: Option<Vec<u32>>,
        alpha: f32,
        value: f32,
    ) -> PyResult<u32> {
        let op = make_op(op, alpha, value)?;
        let ins: Vec<TensorId> = inputs.into_iter().map(TensorId).collect();
        let shape = shape.map(|s| Shape::new(&s));
        tid(self.b()?.op(op, &ins, shape))
    }

    fn fill(&mut self, shape: Vec<u32>, value: f32) -> PyResult<u32> {
        tid(self.b()?.fill(Shape::new(&shape), value))
    }
    fn copy(&mut self, a: u32) -> PyResult<u32> {
        tid(self.b()?.copy(TensorId(a)))
    }
    fn add(&mut self, a: u32, b: u32) -> PyResult<u32> {
        tid(self.b()?.add(TensorId(a), TensorId(b)))
    }
    fn mul(&mut self, a: u32, b: u32) -> PyResult<u32> {
        tid(self.b()?.mul(TensorId(a), TensorId(b)))
    }
    fn scale(&mut self, a: u32, alpha: f32) -> PyResult<u32> {
        tid(self.b()?.scale(TensorId(a), alpha))
    }
    fn saxpy(&mut self, alpha: f32, x: u32, y: u32) -> PyResult<u32> {
        tid(self.b()?.saxpy(alpha, TensorId(x), TensorId(y)))
    }
    fn relu(&mut self, a: u32) -> PyResult<u32> {
        tid(self.b()?.relu(TensorId(a)))
    }
    fn matmul(&mut self, a: u32, b: u32) -> PyResult<u32> {
        tid(self.b()?.matmul(TensorId(a), TensorId(b)))
    }
    fn reduce_sum(&mut self, a: u32) -> PyResult<u32> {
        tid(self.b()?.reduce_sum(TensorId(a)))
    }
    fn softmax_rows(&mut self, a: u32) -> PyResult<u32> {
        tid(self.b()?.softmax_rows(TensorId(a)))
    }

    /// Mark a tensor as a graph output (optionally naming it).
    #[pyo3(signature = (t, name=None))]
    fn output(&mut self, t: u32, name: Option<&str>) -> PyResult<()> {
        let b = self.b()?;
        if let Some(n) = name {
            b.name(TensorId(t), n).map_err(to_py)?;
        }
        b.output(TensorId(t)).map_err(to_py)
    }

    fn name(&mut self, t: u32, name: &str) -> PyResult<()> {
        self.b()?.name(TensorId(t), name).map_err(to_py)
    }

    fn shape(&mut self, t: u32) -> PyResult<Option<Vec<u32>>> {
        Ok(self.b()?.shape(TensorId(t)).map(|s| s.0.clone()))
    }

    fn build(&mut self) -> PyResult<PyGraph> {
        let b = self.inner.take().ok_or_else(|| {
            to_py(Error::InvalidArgument(
                "GraphBuilder already built".to_string(),
            ))
        })?;
        Ok(PyGraph {
            inner: b.build().map_err(to_py)?,
        })
    }
}
