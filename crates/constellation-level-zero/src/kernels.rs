//! OpenCL-kernel SPIR-V for the portable op set, generated with rspirv.
//!
//! Kernel ABI (core::op): args 0 = in0, 1 = in1 (dummy when unused),
//! 2 = out (all `CrossWorkgroup float*`), 3 = params (`KernelParams` by
//! value, 32 bytes). Entry point name = `OpKind::kernel_name()`.
//! `kernels/ops.cl` (crate root) is the equivalent OpenCL C source, kept as
//! the human-readable reference and for offline `ocloc` builds.
//!
//! Dispatch geometry (see [`group_counts`]): elementwise ops use groups of
//! [`WG`] over `n`; matmul uses 16x16 groups over (n, m); reduce_sum is ONE
//! group of [`WG`]; softmax_rows is one group of [`WG`] per row.

mod emit;

use constellation_core::{Dims, Error, OpKind, Result};
use emit::{BResult, CL_EXP, CL_FMA, CL_FMAX, Emitter, P_ALPHA, P_K, P_M, P_N, P_VALUE};
use rspirv::spirv::BuiltIn;

/// Work-group size of the 1-D kernels.
pub const WG: u32 = 256;
/// Work-group edge of `cst_matmul`.
pub const TILE: u32 = 16;

/// Work-group size (`zeKernelSetGroupSize`) for `op`; equals the
/// `LocalSize` execution mode in the module.
pub fn group_size(op: OpKind) -> [u32; 3] {
    match op {
        OpKind::Matmul => [TILE, TILE, 1],
        _ => [WG, 1, 1],
    }
}

/// Group counts (`ze_group_count_t`) for one launch.
pub fn group_counts(op: OpKind, d: Dims) -> [u32; 3] {
    match op {
        OpKind::ReduceSum => [1, 1, 1],
        OpKind::SoftmaxRows => [d.m.max(1), 1, 1],
        OpKind::Matmul => [d.n.div_ceil(TILE).max(1), d.m.div_ceil(TILE).max(1), 1],
        _ => [d.n.div_ceil(WG).max(1), 1, 1],
    }
}

/// SPIR-V words of a module containing the single kernel for `op`.
/// Contains `OpCapability Kernel` and `OpEntryPoint Kernel` and does NOT
/// contain `OpCapability Shader`.
pub fn opencl_spirv(op: OpKind) -> Result<Vec<u32>> {
    build(op).map_err(|e| Error::Internal(format!("rspirv {}: {e:?}", op.kernel_name())))
}

fn build(op: OpKind) -> BResult<Vec<u32>> {
    let name = op.kernel_name();
    let local = group_size(op);
    let mut e = Emitter::begin()?;
    match op {
        OpKind::Matmul => matmul(&mut e)?,
        OpKind::ReduceSum => reduce_sum(&mut e)?,
        OpKind::SoftmaxRows => softmax_rows(&mut e)?,
        _ => elementwise(&mut e, op)?,
    }
    e.finish(name, local)
}

/// `size_t i = get_global_id(0); if (i < n) out[i] = f(in0[i], in1[i]);`
fn elementwise(e: &mut Emitter, op: OpKind) -> BResult<()> {
    let i = e.builtin(BuiltIn::GlobalInvocationId, 0)?;
    let n = e.param_u64(P_N)?;
    let inside = e.ult(i, n)?;
    e.if_then(inside, |e| {
        let f = e.f32_;
        let v = match op {
            OpKind::Fill => e.param_f32(P_VALUE)?,
            OpKind::Copy => e.load_global(e.in0, i)?,
            OpKind::Add | OpKind::Mul => {
                let a = e.load_global(e.in0, i)?;
                let b = e.load_global(e.in1, i)?;
                if op == OpKind::Add {
                    e.b.f_add(f, None, a, b)?
                } else {
                    e.b.f_mul(f, None, a, b)?
                }
            }
            OpKind::Scale => {
                let alpha = e.param_f32(P_ALPHA)?;
                let a = e.load_global(e.in0, i)?;
                e.b.f_mul(f, None, alpha, a)?
            }
            OpKind::Saxpy => {
                let alpha = e.param_f32(P_ALPHA)?;
                let x = e.load_global(e.in0, i)?;
                let y = e.load_global(e.in1, i)?;
                e.cl(CL_FMA, &[alpha, x, y])?
            }
            OpKind::Relu => {
                // x > 0 ? x : 0 (NaN -> 0, like the reference oracle).
                let x = e.load_global(e.in0, i)?;
                let zero = e.const_f32(0.0);
                let gt = e.b.f_ord_greater_than(e.bool_, None, x, zero)?;
                e.b.select(f, None, gt, x, zero)?
            }
            other => unreachable!("not elementwise: {other:?}"),
        };
        e.store_global(e.out, i, v)
    })
}

/// Naive matmul: one work-item per output element, fma accumulation.
fn matmul(e: &mut Emitter) -> BResult<()> {
    let p = e.var_u64();
    let acc = e.var_f32();
    let col = e.builtin(BuiltIn::GlobalInvocationId, 0)?;
    let row = e.builtin(BuiltIn::GlobalInvocationId, 1)?;
    let m = e.param_u64(P_M)?;
    let n = e.param_u64(P_N)?;
    let k = e.param_u64(P_K)?;
    let rin = e.ult(row, m)?;
    let cin = e.ult(col, n)?;
    let inside = e.and(rin, cin)?;
    e.if_then(inside, |e| {
        let zero = e.const_f32(0.0);
        e.store(acc, zero)?;
        let a_row = e.mul_u64(row, k)?;
        let start = e.const_u64(0);
        e.for_loop(
            p,
            start,
            |e, i| e.ult(i, k),
            |e, i| {
                let one = e.const_u64(1);
                e.add_u64(i, one)
            },
            |e, i| {
                let ai = e.add_u64(a_row, i)?;
                let bi0 = e.mul_u64(i, n)?;
                let bi = e.add_u64(bi0, col)?;
                let a = e.load_global(e.in0, ai)?;
                let b = e.load_global(e.in1, bi)?;
                let s = e.load_f32(acc)?;
                let r = e.cl(CL_FMA, &[a, b, s])?;
                e.store(acc, r)
            },
        )?;
        let oi0 = e.mul_u64(row, n)?;
        let oi = e.add_u64(oi0, col)?;
        let v = e.load_f32(acc)?;
        e.store_global(e.out, oi, v)
    })
}

/// Tree reduction of `scratch` (WG entries) with `combine`; every work-item
/// of the group must call it (it contains barriers). Result in scratch[0].
fn tree(
    e: &mut Emitter,
    scratch: u32,
    lid: u32,
    s_var: u32,
    combine: fn(&mut Emitter, u32, u32) -> BResult<u32>,
) -> BResult<()> {
    let half = e.const_u64(u64::from(WG / 2));
    e.for_loop(
        s_var,
        half,
        |e, s| {
            let zero = e.const_u64(0);
            e.ult(zero, s)
        },
        |e, s| {
            let one = e.const_u64(1);
            e.b.shift_right_logical(e.u64_, None, s, one)
        },
        |e, s| {
            let active = e.ult(lid, s)?;
            e.if_then(active, |e| {
                let other = e.add_u64(lid, s)?;
                let a = e.load_local(scratch, lid)?;
                let b = e.load_local(scratch, other)?;
                let r = combine(e, a, b)?;
                e.store_local(scratch, lid, r)
            })?;
            e.barrier()
        },
    )
}

fn fadd(e: &mut Emitter, a: u32, b: u32) -> BResult<u32> {
    let f = e.f32_;
    e.b.f_add(f, None, a, b)
}

fn fmax(e: &mut Emitter, a: u32, b: u32) -> BResult<u32> {
    e.cl(CL_FMAX, &[a, b])
}

/// Strided `acc = fold(acc, g(in0[base + j]))` over `j = lid; j < n; j += WG`.
fn strided(
    e: &mut Emitter,
    j_var: u32,
    acc: u32,
    lid: u32,
    base: u32,
    n: u32,
    step: impl FnOnce(&mut Emitter, u32, u32) -> BResult<u32>,
) -> BResult<()> {
    e.for_loop(
        j_var,
        lid,
        |e, j| e.ult(j, n),
        |e, j| {
            let wg = e.const_u64(u64::from(WG));
            e.add_u64(j, wg)
        },
        |e, j| {
            let idx = e.add_u64(base, j)?;
            let x = e.load_global(e.in0, idx)?;
            let cur = e.load_f32(acc)?;
            let r = step(e, cur, x)?;
            e.store(acc, r)
        },
    )
}

/// One work-group: strided partial sums, then a tree in local memory.
fn reduce_sum(e: &mut Emitter) -> BResult<()> {
    let j = e.var_u64();
    let s = e.var_u64();
    let acc = e.var_f32();
    let scratch = e.local_array();
    let lid = e.builtin(BuiltIn::LocalInvocationId, 0)?;
    let n = e.param_u64(P_N)?;
    let zero = e.const_f32(0.0);
    e.store(acc, zero)?;
    let base = e.const_u64(0);
    strided(e, j, acc, lid, base, n, fadd)?;
    let partial = e.load_f32(acc)?;
    e.store_local(scratch, lid, partial)?;
    e.barrier()?;
    tree(e, scratch, lid, s, fadd)?;
    let z = e.const_u64(0);
    let first = e.b.i_equal(e.bool_, None, lid, z)?;
    e.if_then(first, |e| {
        let z = e.const_u64(0);
        let total = e.load_local(scratch, z)?;
        e.store_global(e.out, z, total)
    })
}

/// One work-group per row: max pass, exp-sum pass, normalise pass.
fn softmax_rows(e: &mut Emitter) -> BResult<()> {
    let j = e.var_u64();
    let s = e.var_u64();
    let acc = e.var_f32();
    let scratch = e.local_array();
    let lid = e.builtin(BuiltIn::LocalInvocationId, 0)?;
    let row = e.builtin(BuiltIn::WorkgroupId, 0)?;
    let n = e.param_u64(P_N)?;
    let base = e.mul_u64(row, n)?;
    let zero_u = e.const_u64(0);

    let lowest = e.const_f32(f32::MIN);
    e.store(acc, lowest)?;
    strided(e, j, acc, lid, base, n, fmax)?;
    let v = e.load_f32(acc)?;
    e.store_local(scratch, lid, v)?;
    e.barrier()?;
    tree(e, scratch, lid, s, fmax)?;
    let row_max = e.load_local(scratch, zero_u)?;
    e.barrier()?;

    let zero = e.const_f32(0.0);
    e.store(acc, zero)?;
    strided(e, j, acc, lid, base, n, move |e, cur, x| {
        let f = e.f32_;
        let d = e.b.f_sub(f, None, x, row_max)?;
        let ex = e.cl(CL_EXP, &[d])?;
        e.b.f_add(f, None, cur, ex)
    })?;
    let v = e.load_f32(acc)?;
    e.store_local(scratch, lid, v)?;
    e.barrier()?;
    tree(e, scratch, lid, s, fadd)?;
    let total = e.load_local(scratch, zero_u)?;
    let one = e.const_f32(1.0);
    let inv = e.b.f_div(e.f32_, None, one, total)?;

    let wg = e.const_u64(u64::from(WG));
    e.for_loop(
        j,
        lid,
        |e, jj| e.ult(jj, n),
        |e, jj| e.add_u64(jj, wg),
        |e, jj| {
            let f = e.f32_;
            let idx = e.add_u64(base, jj)?;
            let x = e.load_global(e.in0, idx)?;
            let d = e.b.f_sub(f, None, x, row_max)?;
            let ex = e.cl(CL_EXP, &[d])?;
            let y = e.b.f_mul(f, None, ex, inv)?;
            e.store_global(e.out, idx, y)
        },
    )
}
