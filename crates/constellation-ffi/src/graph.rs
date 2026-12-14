//! Graph construction over [`GraphBuilder`].

use crate::abi::{opt_str, slice};
use crate::status::{CstStatus, guard, guard_value, invalid};
use constellation_core::{GraphBuilder, Op, OpKind, Result, Shape, TensorId};
use std::ffi::c_char;

/// Opaque `cst_graph`: a builder; `cst_run` validates and freezes a copy.
#[derive(Default)]
pub struct CstGraph {
    pub builder: GraphBuilder,
}

/// # Safety
/// `g` must be NULL or a live graph.
pub unsafe fn graph_mut<'a>(g: *mut CstGraph) -> Result<&'a mut CstGraph> {
    // SAFETY: caller contract.
    unsafe { g.as_mut() }.ok_or_else(|| invalid("graph is NULL"))
}

/// # Safety
/// `g` must be NULL or a live graph.
pub unsafe fn graph_ref<'a>(g: *const CstGraph) -> Result<&'a CstGraph> {
    // SAFETY: caller contract.
    unsafe { g.as_ref() }.ok_or_else(|| invalid("graph is NULL"))
}

/// # Safety
/// `out` must point to a writable pointer.
unsafe fn write_out<T: Copy>(out: *mut T, v: T) -> Result<()> {
    if out.is_null() {
        return Err(invalid("out pointer is NULL"));
    }
    // SAFETY: checked non-NULL; caller contract.
    unsafe { *out = v };
    Ok(())
}

/// Build an [`Op`] from a `cst_op_kind` code and its scalar params.
pub fn make_op(code: u32, params: &[f32]) -> Result<Op> {
    let kind = OpKind::from_code(code).ok_or_else(|| invalid(format!("unknown op code {code}")))?;
    let p0 = || {
        params
            .first()
            .copied()
            .ok_or_else(|| invalid(format!("op {} needs params[0]", kind.name())))
    };
    Ok(match kind {
        OpKind::Fill => Op::Fill { value: p0()? },
        OpKind::Copy => Op::Copy,
        OpKind::Add => Op::Add,
        OpKind::Mul => Op::Mul,
        OpKind::Scale => Op::Scale { alpha: p0()? },
        OpKind::Saxpy => Op::Saxpy { alpha: p0()? },
        OpKind::Relu => Op::Relu,
        OpKind::Matmul => Op::Matmul,
        OpKind::ReduceSum => Op::ReduceSum,
        OpKind::SoftmaxRows => Op::SoftmaxRows,
    })
}

/// # Safety
/// `out` must be a valid pointer to a `cst_graph*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cst_graph_create(out: *mut *mut CstGraph) -> CstStatus {
    guard(|| {
        // SAFETY: caller contract.
        unsafe { write_out(out, std::ptr::null_mut())? };
        let g = Box::into_raw(Box::<CstGraph>::default());
        // SAFETY: checked non-NULL above.
        unsafe { *out = g };
        Ok(())
    })
}

/// # Safety
/// `g` must be NULL or a graph from `cst_graph_create` not yet destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cst_graph_destroy(g: *mut CstGraph) {
    guard_value((), || {
        if !g.is_null() {
            // SAFETY: caller contract; ownership returns to Rust.
            drop(unsafe { Box::from_raw(g) });
        }
    })
}

/// # Safety
/// `g` live graph; `name` a C string; `shape` valid for `rank` reads;
/// `out_tensor` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cst_graph_input(
    g: *mut CstGraph,
    name: *const c_char,
    shape: *const u32,
    rank: usize,
    out_tensor: *mut u32,
) -> CstStatus {
    guard(|| {
        // SAFETY: caller contract for every pointer.
        let g = unsafe { graph_mut(g)? };
        let name = unsafe { opt_str(name, "name")? }.ok_or_else(|| invalid("name is NULL"))?;
        let dims = unsafe { slice(shape, rank, "shape")? };
        if out_tensor.is_null() {
            return Err(invalid("out_tensor is NULL"));
        }
        let t = g.builder.input(name, Shape::new(dims))?;
        unsafe { write_out(out_tensor, t.0) }
    })
}

/// # Safety
/// `g` live graph; array arguments valid for their lengths; `out_tensor`
/// writable.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cst_graph_op(
    g: *mut CstGraph,
    op: u32,
    inputs: *const u32,
    n_inputs: usize,
    params: *const f32,
    n_params: usize,
    shape: *const u32,
    rank: usize,
    out_tensor: *mut u32,
) -> CstStatus {
    guard(|| {
        // SAFETY: caller contract for every pointer.
        let g = unsafe { graph_mut(g)? };
        let ins = unsafe { slice(inputs, n_inputs, "inputs")? };
        let ps = unsafe { slice(params, n_params, "params")? };
        let dims = unsafe { slice(shape, rank, "shape")? };
        if out_tensor.is_null() {
            return Err(invalid("out_tensor is NULL"));
        }
        let op = make_op(op, ps)?;
        if ins.len() != op.arity() {
            return Err(invalid(format!(
                "op {} takes {} inputs, got {}",
                op.kind().name(),
                op.arity(),
                ins.len()
            )));
        }
        let fill = match op {
            Op::Fill { .. } if dims.is_empty() => {
                return Err(invalid("CST_OP_FILL needs a shape"));
            }
            Op::Fill { .. } => Some(Shape::new(dims)),
            _ if !dims.is_empty() => {
                return Err(invalid(format!(
                    "shape is only accepted for CST_OP_FILL, not {}",
                    op.kind().name()
                )));
            }
            _ => None,
        };
        let ins: Vec<TensorId> = ins.iter().map(|&t| TensorId(t)).collect();
        let t = g.builder.op(op, &ins, fill)?;
        unsafe { write_out(out_tensor, t.0) }
    })
}

/// # Safety
/// `g` must be NULL or a live graph.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cst_graph_output(g: *mut CstGraph, tensor: u32) -> CstStatus {
    guard(|| {
        // SAFETY: caller contract.
        unsafe { graph_mut(g)? }.builder.output(TensorId(tensor))
    })
}

/// # Safety
/// `g` must be NULL or a live graph; `out_len` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cst_graph_tensor_len(
    g: *const CstGraph,
    tensor: u32,
    out_len: *mut usize,
) -> CstStatus {
    guard(|| {
        // SAFETY: caller contract.
        let g = unsafe { graph_ref(g)? };
        let shape = g
            .builder
            .shape(TensorId(tensor))
            .ok_or_else(|| invalid(format!("unknown tensor {tensor}")))?;
        unsafe { write_out(out_len, shape.numel() as usize) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn make_op_requires_params() {
        assert_eq!(make_op(4, &[2.0]).unwrap(), Op::Scale { alpha: 2.0 });
        assert!(make_op(4, &[]).is_err());
        assert!(make_op(0, &[]).is_err());
        assert_eq!(make_op(7, &[]).unwrap(), Op::Matmul);
        assert!(make_op(10, &[]).is_err());
    }
}
