//! The portable op set. Every backend must implement every op with the
//! semantics of [`crate::reference`], which is the correctness oracle.
//!
//! All ops are f32, single-output, row-major. Dimension conventions in
//! [`Dims`] (shared by every kernel in every backend):
//!
//! | op            | inputs                 | output     | dims                    |
//! |---------------|------------------------|------------|-------------------------|
//! | fill          | -                      | [n]-shaped | n = numel               |
//! | copy          | a                      | like a     | n = numel               |
//! | add, mul      | a, b (same shape)      | like a     | n = numel               |
//! | scale         | a                      | like a     | n = numel, alpha        |
//! | saxpy         | x, y (same shape)      | like x     | n = numel, alpha: a*x+y |
//! | relu          | a                      | like a     | n = numel               |
//! | matmul        | a[m,k], b[k,n]         | [m,n]      | m, k, n                 |
//! | reduce_sum    | a (any shape)          | [1]        | n = numel(a)            |
//! | softmax_rows  | a[m,n]                 | [m,n]      | m = rows, n = cols      |

use crate::error::{Error, Result};
use crate::types::Shape;
use serde::{Deserialize, Serialize};

/// An op with its scalar parameters. Sizes come from tensor shapes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    Fill { value: f32 },
    Copy,
    Add,
    Mul,
    Scale { alpha: f32 },
    Saxpy { alpha: f32 },
    Relu,
    Matmul,
    ReduceSum,
    SoftmaxRows,
}

/// Parameter-free op discriminant (capability sets, cost-model keys, FFI).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpKind {
    Fill,
    Copy,
    Add,
    Mul,
    Scale,
    Saxpy,
    Relu,
    Matmul,
    ReduceSum,
    SoftmaxRows,
}

impl OpKind {
    pub const ALL: [OpKind; 10] = [
        OpKind::Fill,
        OpKind::Copy,
        OpKind::Add,
        OpKind::Mul,
        OpKind::Scale,
        OpKind::Saxpy,
        OpKind::Relu,
        OpKind::Matmul,
        OpKind::ReduceSum,
        OpKind::SoftmaxRows,
    ];

    /// Stable name; also the kernel entry point suffix: every backend names
    /// its kernel `cst_<name>` (e.g. `cst_softmax_rows`).
    pub fn name(self) -> &'static str {
        match self {
            OpKind::Fill => "fill",
            OpKind::Copy => "copy",
            OpKind::Add => "add",
            OpKind::Mul => "mul",
            OpKind::Scale => "scale",
            OpKind::Saxpy => "saxpy",
            OpKind::Relu => "relu",
            OpKind::Matmul => "matmul",
            OpKind::ReduceSum => "reduce_sum",
            OpKind::SoftmaxRows => "softmax_rows",
        }
    }

    /// Kernel entry-point name shared by MSL, CUDA, HIP, WGSL and HLSL sources.
    pub fn kernel_name(self) -> &'static str {
        match self {
            OpKind::Fill => "cst_fill",
            OpKind::Copy => "cst_copy",
            OpKind::Add => "cst_add",
            OpKind::Mul => "cst_mul",
            OpKind::Scale => "cst_scale",
            OpKind::Saxpy => "cst_saxpy",
            OpKind::Relu => "cst_relu",
            OpKind::Matmul => "cst_matmul",
            OpKind::ReduceSum => "cst_reduce_sum",
            OpKind::SoftmaxRows => "cst_softmax_rows",
        }
    }

    pub fn from_name(s: &str) -> Option<OpKind> {
        OpKind::ALL.into_iter().find(|k| k.name() == s)
    }

    /// Stable integer used by the C ABI (`cst_op_kind`), equal to the index
    /// in [`OpKind::ALL`].
    pub fn code(self) -> u32 {
        OpKind::ALL.iter().position(|&k| k == self).unwrap_or(0) as u32
    }

    pub fn from_code(c: u32) -> Option<OpKind> {
        OpKind::ALL.get(c as usize).copied()
    }

    pub fn arity(self) -> usize {
        match self {
            OpKind::Fill => 0,
            OpKind::Add | OpKind::Mul | OpKind::Saxpy | OpKind::Matmul => 2,
            _ => 1,
        }
    }

    /// Bit in an [`OpSet`].
    pub fn bit(self) -> u32 {
        1 << self.code()
    }
}

/// Bitset of supported ops (device capabilities).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct OpSet(pub u32);

impl OpSet {
    pub const EMPTY: OpSet = OpSet(0);
    pub fn all() -> OpSet {
        OpSet(OpKind::ALL.iter().fold(0, |acc, k| acc | k.bit()))
    }
    pub fn contains(self, k: OpKind) -> bool {
        self.0 & k.bit() != 0
    }
    pub fn with(self, k: OpKind) -> OpSet {
        OpSet(self.0 | k.bit())
    }
    pub fn iter(self) -> impl Iterator<Item = OpKind> {
        OpKind::ALL.into_iter().filter(move |k| self.contains(*k))
    }
}

/// Launch dimensions; see the module table for per-op meaning. Unused
/// fields are 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Dims {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

/// The uniform/constant parameter block every kernel receives, in every
/// backend (MSL `constant`, CUDA/HIP by-value struct, WGSL `uniform`, HLSL
/// cbuffer, OpenCL by-value kernel arg). 32 bytes, 16-byte aligned,
/// std140-compatible.
///
/// Kernel ABI (frozen, identical for EVERY op and EVERY backend):
/// * binding/arg 0 = in0, 1 = in1, 2 = out, 3 = params ([`BINDING_IN0`] ..
///   [`BINDING_PARAMS`]). Ops with fewer inputs bind a dummy buffer (any
///   valid buffer, e.g. the output) in the unused input slots, so one
///   descriptor-set layout / root signature / argument list serves all ops.
/// * Entry points are `cst_<op>` ([`OpKind::kernel_name`]); CUDA and HIP
///   kernels are declared `extern "C" __global__` so the symbol is unmangled.
/// * Backends own dispatch geometry (workgroup size, grid) and may allocate
///   private scratch. `reduce_sum` is specified as a single-launch
///   reduction: one workgroup, strided loop over n, tree reduction in shared
///   memory (WGSL has no f32 atomics). Backends may do better internally as
///   long as the result is within [`crate::reference::tolerance`].
/// * FMA contraction is allowed. Fast-math that changes `exp`/NaN semantics
///   is NOT (Metal: `MTLCompileOptions.mathMode = Safe`).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct KernelParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub _pad0: u32,
    /// Scale / saxpy alpha.
    pub alpha: f32,
    /// Fill value.
    pub value: f32,
    pub _pad1: [f32; 2],
}

/// Binding index of the first input.
pub const BINDING_IN0: u32 = 0;
/// Binding index of the second input (dummy-bound when unused).
pub const BINDING_IN1: u32 = 1;
/// Binding index of the output.
pub const BINDING_OUT: u32 = 2;
/// Binding index of the [`KernelParams`] block.
pub const BINDING_PARAMS: u32 = 3;

impl KernelParams {
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: repr(C), plain-old-data of u32/f32 with explicit padding
        // fields, so every byte is initialised.
        unsafe {
            std::slice::from_raw_parts(
                (self as *const KernelParams).cast::<u8>(),
                std::mem::size_of::<KernelParams>(),
            )
        }
    }
}

impl Op {
    pub fn kind(&self) -> OpKind {
        match self {
            Op::Fill { .. } => OpKind::Fill,
            Op::Copy => OpKind::Copy,
            Op::Add => OpKind::Add,
            Op::Mul => OpKind::Mul,
            Op::Scale { .. } => OpKind::Scale,
            Op::Saxpy { .. } => OpKind::Saxpy,
            Op::Relu => OpKind::Relu,
            Op::Matmul => OpKind::Matmul,
            Op::ReduceSum => OpKind::ReduceSum,
            Op::SoftmaxRows => OpKind::SoftmaxRows,
        }
    }

    pub fn arity(&self) -> usize {
        self.kind().arity()
    }

    /// Output shape given input shapes. `fill_shape` is required for
    /// [`Op::Fill`] (which has no inputs) and ignored otherwise.
    pub fn output_shape(&self, inputs: &[&Shape], fill_shape: Option<&Shape>) -> Result<Shape> {
        let kind = self.kind();
        if inputs.len() != kind.arity() {
            return Err(Error::InvalidGraph(format!(
                "{} takes {} inputs, got {}",
                kind.name(),
                kind.arity(),
                inputs.len()
            )));
        }
        let nonempty = |s: &Shape| -> Result<()> {
            if s.rank() == 0 || s.numel() == 0 {
                Err(Error::InvalidGraph(format!(
                    "{}: empty shape {s}",
                    kind.name()
                )))
            } else {
                Ok(())
            }
        };
        for s in inputs {
            nonempty(s)?;
        }
        match self {
            Op::Fill { .. } => {
                let s =
                    fill_shape.ok_or_else(|| Error::InvalidGraph("fill needs a shape".into()))?;
                nonempty(s)?;
                Ok(s.clone())
            }
            Op::Copy | Op::Scale { .. } | Op::Relu => Ok(inputs[0].clone()),
            Op::Add | Op::Mul | Op::Saxpy { .. } => {
                if inputs[0] != inputs[1] {
                    return Err(Error::InvalidGraph(format!(
                        "{}: shape mismatch {} vs {}",
                        kind.name(),
                        inputs[0],
                        inputs[1]
                    )));
                }
                Ok(inputs[0].clone())
            }
            Op::Matmul => {
                let (a, b) = (inputs[0], inputs[1]);
                if a.rank() != 2 || b.rank() != 2 || a.dims()[1] != b.dims()[0] {
                    return Err(Error::InvalidGraph(format!(
                        "matmul: incompatible {a} x {b}"
                    )));
                }
                Ok(Shape::matrix(a.dims()[0], b.dims()[1]))
            }
            Op::ReduceSum => Ok(Shape::vector(1)),
            Op::SoftmaxRows => {
                if inputs[0].rank() != 2 {
                    return Err(Error::InvalidGraph(format!(
                        "softmax_rows needs rank 2, got {}",
                        inputs[0]
                    )));
                }
                Ok(inputs[0].clone())
            }
        }
    }

    /// Launch dims from input shapes and the output shape.
    pub fn dims(&self, inputs: &[&Shape], output: &Shape) -> Dims {
        let n_out = output.numel() as u32;
        match self {
            Op::Matmul => Dims {
                m: inputs[0].dims()[0],
                k: inputs[0].dims()[1],
                n: inputs[1].dims()[1],
            },
            Op::ReduceSum => Dims {
                m: 1,
                n: inputs[0].numel() as u32,
                k: 1,
            },
            Op::SoftmaxRows => Dims {
                m: output.dims()[0],
                n: output.dims()[1],
                k: 1,
            },
            _ => Dims {
                m: 1,
                n: n_out,
                k: 1,
            },
        }
    }

    /// The params block for a launch.
    pub fn params(&self, dims: Dims) -> KernelParams {
        let mut p = KernelParams {
            m: dims.m,
            n: dims.n,
            k: dims.k,
            ..Default::default()
        };
        match *self {
            Op::Fill { value } => p.value = value,
            Op::Scale { alpha } | Op::Saxpy { alpha } => p.alpha = alpha,
            _ => {}
        }
        p
    }

    /// Floating-point operations (cost-model feature).
    pub fn flops(&self, d: Dims) -> f64 {
        let n = d.n as f64;
        match self {
            Op::Fill { .. } | Op::Copy => 0.0,
            Op::Add | Op::Mul | Op::Scale { .. } | Op::Relu | Op::ReduceSum => n,
            Op::Saxpy { .. } => 2.0 * n,
            Op::Matmul => 2.0 * d.m as f64 * d.n as f64 * d.k as f64,
            Op::SoftmaxRows => 5.0 * d.m as f64 * n,
        }
    }

    /// Bytes read + written by a straightforward implementation (cost-model
    /// feature).
    pub fn bytes_moved(&self, d: Dims) -> f64 {
        let n = d.n as f64 * 4.0;
        match self {
            Op::Fill { .. } => n,
            Op::Copy | Op::Scale { .. } | Op::Relu => 2.0 * n,
            Op::Add | Op::Mul | Op::Saxpy { .. } => 3.0 * n,
            Op::ReduceSum => n + 4.0,
            Op::SoftmaxRows => 2.0 * n * d.m as f64,
            Op::Matmul => {
                4.0 * (d.m as f64 * d.k as f64 + d.k as f64 * d.n as f64 + d.m as f64 * d.n as f64)
            }
        }
    }
}
