//! Conversions between Python objects and core types, error mapping and the
//! GIL-releasing, panic-catching call guard.

use constellation_core::executor::HostTensors;
use constellation_core::{Error, Graph, Op, OpKind, TensorId};
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict};
use std::panic::{AssertUnwindSafe, catch_unwind};

pyo3::create_exception!(
    _native,
    ConstellationError,
    PyException,
    "Runtime error. args = (message, code, kind); code = Error::code()."
);

/// `(tensor_id, name, shape, LE-f32 bytes)` for one output tensor.
pub type OutputTuple<'py> = (u32, String, Vec<u32>, Bound<'py, PyBytes>);

/// Short variant name for an error (stable; used by Python subclasses).
pub fn error_kind(e: &Error) -> &'static str {
    match e.code() {
        1 => "unavailable",
        2 => "unsupported",
        3 => "invalid_graph",
        4 => "invalid_argument",
        5 => "out_of_memory",
        6 => "device",
        7 => "kernel_compile",
        8 => "timeout",
        9 => "stale_generation",
        10 => "quarantined",
        11 => "no_devices",
        12 => "io",
        _ => "internal",
    }
}

pub fn to_py(e: Error) -> PyErr {
    ConstellationError::new_err((e.to_string(), e.code(), error_kind(&e)))
}

fn panic_message(p: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".into()
    }
}

/// Run `f` with the GIL released, converting `Err` and panics into
/// `ConstellationError` (panics become code 13, kind "internal").
pub fn guarded<T, F>(py: Python<'_>, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> constellation_core::Result<T> + Send,
{
    match py.detach(move || catch_unwind(AssertUnwindSafe(f))) {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(to_py(e)),
        Err(p) => Err(ConstellationError::new_err((
            format!("internal panic: {}", panic_message(p)),
            13,
            "internal",
        ))),
    }
}

fn le_bytes_to_f32(b: &[u8]) -> PyResult<Vec<f32>> {
    if !b.len().is_multiple_of(4) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "float32 byte buffer length {} is not a multiple of 4",
            b.len()
        )));
    }
    let (chunks, _) = b.as_chunks::<4>();
    Ok(chunks.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

/// Tensor data from Python: `bytes`/`bytearray` of little-endian f32, or
/// any sequence of numbers.
pub fn f32_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    if let Ok(b) = obj.cast::<PyBytes>() {
        return le_bytes_to_f32(b.as_bytes());
    }
    if let Ok(b) = obj.cast::<PyByteArray>() {
        return le_bytes_to_f32(&b.to_vec());
    }
    obj.extract::<Vec<f32>>()
}

pub fn f32_pybytes<'py>(py: Python<'py>, v: &[f32]) -> Bound<'py, PyBytes> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    PyBytes::new(py, &b)
}

/// Resolve a graph input by name (`str`) or tensor id (`int`).
pub fn resolve_input(graph: &Graph, key: &Bound<'_, PyAny>) -> PyResult<TensorId> {
    if let Ok(name) = key.extract::<String>() {
        return graph.input_by_name(&name).ok_or_else(|| {
            to_py(Error::InvalidArgument(format!(
                "no graph input named {name}"
            )))
        });
    }
    let id: u32 = key.extract()?;
    let t = TensorId(id);
    if graph.inputs.contains(&t) {
        Ok(t)
    } else {
        Err(to_py(Error::InvalidArgument(format!(
            "tensor {id} is not a graph input"
        ))))
    }
}

/// Build `HostTensors` from a dict `{name|id: data}`.
pub fn host_inputs(graph: &Graph, inputs: &Bound<'_, PyAny>) -> PyResult<HostTensors> {
    let dict = inputs.cast::<PyDict>()?;
    let mut m = HostTensors::new();
    for (k, v) in dict.iter() {
        m.insert(resolve_input(graph, &k)?, f32_vec(&v)?);
    }
    Ok(m)
}

/// Display name of a tensor (`t<id>` when unnamed).
pub fn tensor_name(graph: &Graph, t: TensorId) -> String {
    let n = &graph.tensor(t).name;
    if n.is_empty() {
        format!("t{}", t.0)
    } else {
        n.clone()
    }
}

/// Graph outputs as tuples, in `graph.outputs` order.
pub fn output_tuples<'py>(
    py: Python<'py>,
    graph: &Graph,
    out: &HostTensors,
) -> PyResult<Vec<OutputTuple<'py>>> {
    graph
        .outputs
        .iter()
        .map(|&t| {
            let data = out
                .get(&t)
                .ok_or_else(|| to_py(Error::Internal(format!("output tensor {} missing", t.0))))?;
            Ok((
                t.0,
                tensor_name(graph, t),
                graph.tensor(t).shape.0.clone(),
                f32_pybytes(py, data),
            ))
        })
        .collect()
}

/// Construct an `Op` from its name and scalar parameters.
pub fn make_op(name: &str, alpha: f32, value: f32) -> PyResult<Op> {
    let kind = OpKind::from_name(name)
        .ok_or_else(|| to_py(Error::InvalidArgument(format!("unknown op {name:?}"))))?;
    Ok(match kind {
        OpKind::Fill => Op::Fill { value },
        OpKind::Copy => Op::Copy,
        OpKind::Add => Op::Add,
        OpKind::Mul => Op::Mul,
        OpKind::Scale => Op::Scale { alpha },
        OpKind::Saxpy => Op::Saxpy { alpha },
        OpKind::Relu => Op::Relu,
        OpKind::Matmul => Op::Matmul,
        OpKind::ReduceSum => Op::ReduceSum,
        OpKind::SoftmaxRows => Op::SoftmaxRows,
    })
}

pub fn json<T: serde::Serialize>(v: &T) -> PyResult<String> {
    serde_json::to_string(v).map_err(|e| to_py(Error::Internal(format!("serialize: {e}"))))
}
