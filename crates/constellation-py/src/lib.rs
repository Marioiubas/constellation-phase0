//! Python bindings: module `constellation._native`, wrapped by the pure
//! Python package in `python/constellation`.
//!
//! Design: the native layer is deliberately thin. Tensor data crosses the
//! boundary as little-endian `f32` `bytes` (or a list of floats); complex
//! reports (device info, plans, execution and cost reports) cross as JSON
//! strings that the Python package parses. This keeps the module abi3
//! (no buffer protocol before Python 3.11 in the limited API) and keeps
//! the report schema identical to the serde schema used by the CLI and the
//! C ABI.
//!
//! Every call that can block (run, plan, calibrate, launch) releases the
//! GIL, and catches Rust panics, turning them into `ConstellationError`.

use pyo3::prelude::*;

mod convert;
mod graph;
mod raw_guard;
mod registry;
mod runtime;
mod runtime_device;

pub use convert::ConstellationError;
pub use graph::{PyGraph, PyGraphBuilder};
pub use registry::{RegistryOptions, build_devices, parse_fault_spec};
pub use runtime::PyRuntime;

/// Reference (CPU oracle) execution of a whole graph.
/// `inputs` maps input name -> data (bytes of LE f32, or list of floats).
/// Returns `[(tensor_id, name, shape, bytes)]` for the graph outputs.
#[pyfunction]
fn reference_run<'py>(
    py: Python<'py>,
    graph: &PyGraph,
    inputs: &Bound<'py, PyAny>,
) -> PyResult<Vec<convert::OutputTuple<'py>>> {
    let host = convert::host_inputs(&graph.inner, inputs)?;
    let g = graph.inner.clone();
    let out = convert::guarded(py, move || {
        constellation_core::reference::run_graph(&g, &host)
    })?;
    convert::output_tuples(py, &graph.inner, &out)
}

/// Reference execution of one op. Returns `(bytes, rtol, atol)` where the
/// tolerance is `constellation_core::reference::tolerance` for these inputs.
#[pyfunction]
#[pyo3(signature = (op, m, n, k, inputs, alpha=1.0, value=0.0))]
#[allow(clippy::too_many_arguments)]
fn reference_op<'py>(
    py: Python<'py>,
    op: &str,
    m: u32,
    n: u32,
    k: u32,
    inputs: Vec<Bound<'py, PyAny>>,
    alpha: f32,
    value: f32,
) -> PyResult<(Bound<'py, pyo3::types::PyBytes>, f32, f32)> {
    use constellation_core::{Dims, reference};
    let op = convert::make_op(op, alpha, value)?;
    let d = Dims { m, n, k };
    let data: Vec<Vec<f32>> = inputs
        .iter()
        .map(convert::f32_vec)
        .collect::<PyResult<_>>()?;
    let (out, rtol, atol) = convert::guarded(py, move || {
        let ins: Vec<&[f32]> = data.iter().map(Vec::as_slice).collect();
        let len = reference::output_len(&op, d);
        check_len(len)?;
        let mut out = vec![0.0f32; len];
        reference::execute(&op, d, &ins, &mut out)?;
        let (rtol, atol) = reference::tolerance(&op, d, &ins);
        Ok((out, rtol, atol))
    })?;
    Ok((convert::f32_pybytes(py, &out), rtol, atol))
}

/// Deterministic test data in [-1, 1) (`reference::test_data`) as LE f32 bytes.
#[pyfunction]
fn test_data(py: Python<'_>, len: usize, seed: u64) -> PyResult<Bound<'_, pyo3::types::PyBytes>> {
    let v = convert::guarded(py, || {
        check_len(len)?;
        Ok(constellation_core::reference::test_data(len, seed))
    })?;
    Ok(convert::f32_pybytes(py, &v))
}

/// Refuse a length no allocation can satisfy, instead of panicking or
/// aborting inside `Vec`.
fn check_len(len: usize) -> constellation_core::Result<()> {
    Vec::<f32>::new()
        .try_reserve_exact(len)
        .map_err(|e| constellation_core::Error::InvalidArgument(format!("{len} f32 elements: {e}")))
}

/// Names of the portable op set, in `OpKind::ALL` order.
#[pyfunction]
fn op_names() -> Vec<&'static str> {
    constellation_core::OpKind::ALL
        .iter()
        .map(|k| k.name())
        .collect()
}

/// Names of every backend kind, in `BackendKind::ALL` order.
#[pyfunction]
fn backend_names() -> Vec<&'static str> {
    constellation_core::BackendKind::ALL
        .iter()
        .map(|k| k.name())
        .collect()
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", constellation_core::VERSION)?;
    m.add(
        "ConstellationError",
        m.py().get_type::<ConstellationError>(),
    )?;
    m.add_class::<PyGraph>()?;
    m.add_class::<PyGraphBuilder>()?;
    m.add_class::<PyRuntime>()?;
    m.add_function(wrap_pyfunction!(reference_run, m)?)?;
    m.add_function(wrap_pyfunction!(reference_op, m)?)?;
    m.add_function(wrap_pyfunction!(test_data, m)?)?;
    m.add_function(wrap_pyfunction!(op_names, m)?)?;
    m.add_function(wrap_pyfunction!(backend_names, m)?)?;
    Ok(())
}
