//! MSL compilation, per-op compute pipelines and dispatch geometry.

use super::{Shared, catch_objc};
use crate::msl::{ELEMENTWISE_TG, MATMUL_TILE, MSL_SOURCE, REDUCE_TG_MAX, SOFTMAX_TG_MAX};
use constellation_core::{BackendKind, Dims, Error, Op, OpKind, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
    MTLLibrary, MTLMathMode, MTLSize,
};
use std::ptr::NonNull;

/// One compiled kernel.
pub(crate) struct Pipeline {
    pub(crate) state: Shared<ProtocolObject<dyn MTLComputePipelineState>>,
    /// `maxTotalThreadsPerThreadgroup` of this pipeline.
    pub(crate) max_threads: u64,
}

/// Pipelines for every op, indexed by `OpKind::code()`.
pub(crate) struct Pipelines {
    pub(crate) by_op: Vec<Pipeline>,
    pub(crate) thread_execution_width: u64,
}

fn kc(message: impl Into<String>) -> Error {
    Error::KernelCompile {
        backend: BackendKind::Metal,
        message: message.into(),
    }
}

/// Compile [`MSL_SOURCE`] (safe math) and create a pipeline per op.
pub(crate) fn build(
    device: &ProtocolObject<dyn MTLDevice>,
    device_name: &str,
) -> Result<Pipelines> {
    let options = MTLCompileOptions::new();
    // mathMode exists on macOS 15+; fall back to the older fastMathEnabled
    // switch when the selector is missing (raises an ObjC exception).
    if catch_objc(device_name, "setMathMode", || {
        options.setMathMode(MTLMathMode::Safe)
    })
    .is_err()
    {
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
    }
    let source = NSString::from_str(MSL_SOURCE);
    let library: Retained<ProtocolObject<dyn MTLLibrary>> =
        catch_objc(device_name, "newLibraryWithSource", || {
            device.newLibraryWithSource_options_error(&source, Some(&options))
        })?
        .map_err(|e| kc(format!("MSL compile failed: {}", e.localizedDescription())))?;

    let mut by_op = Vec::with_capacity(OpKind::ALL.len());
    let mut width = 32;
    for kind in OpKind::ALL {
        let name = NSString::from_str(kind.kernel_name());
        let func = library
            .newFunctionWithName(&name)
            .ok_or_else(|| kc(format!("entry point {} not found", kind.kernel_name())))?;
        let state = catch_objc(device_name, "newComputePipelineState", || {
            device.newComputePipelineStateWithFunction_error(&func)
        })?
        .map_err(|e| {
            kc(format!(
                "pipeline {}: {}",
                kind.kernel_name(),
                e.localizedDescription()
            ))
        })?;
        width = state.threadExecutionWidth() as u64;
        by_op.push(Pipeline {
            max_threads: state.maxTotalThreadsPerThreadgroup() as u64,
            state: Shared(state),
        });
    }
    Ok(Pipelines {
        by_op,
        thread_execution_width: width,
    })
}

/// The matmul kernel needs exactly `MATMUL_TILE^2` threads per threadgroup
/// (its tile is fixed in the MSL). A pipeline whose
/// `maxTotalThreadsPerThreadgroup` is smaller (register pressure, other
/// GPU families) cannot run it; the device then drops matmul from its caps
/// (submits get a clean `Unsupported`).
pub(crate) fn matmul_fits(max_threads: u64) -> bool {
    max_threads >= MATMUL_TILE * MATMUL_TILE
}

/// Largest power of two `<= min(cap, limit)` (at least 1).
fn pow2_at_most(cap: u64, limit: u64) -> u64 {
    let v = cap.min(limit).max(1);
    1u64 << (63 - v.leading_zeros())
}

fn size(w: u64, h: u64) -> MTLSize {
    MTLSize {
        width: w as usize,
        height: h as usize,
        depth: 1,
    }
}

/// `(threadgroups per grid, threads per threadgroup)` for a launch, or
/// `None` when there is nothing to do (empty problem).
pub(crate) fn geometry(op: &Op, d: Dims, p: &Pipeline) -> Option<(MTLSize, MTLSize)> {
    let n = d.n as u64;
    match op.kind() {
        OpKind::Matmul => {
            // Never reached when !matmul_fits: the op is removed from caps.
            if d.m == 0 || d.n == 0 || !matmul_fits(p.max_threads) {
                return None;
            }
            let t = MATMUL_TILE;
            Some((size(n.div_ceil(t), (d.m as u64).div_ceil(t)), size(t, t)))
        }
        OpKind::ReduceSum => {
            // Always one launch, even for n == 0 (writes 0).
            let tg = pow2_at_most(REDUCE_TG_MAX, p.max_threads);
            Some((size(1, 1), size(tg, 1)))
        }
        OpKind::SoftmaxRows => {
            if d.m == 0 || d.n == 0 {
                return None;
            }
            let tg = pow2_at_most(SOFTMAX_TG_MAX, p.max_threads);
            Some((size(d.m as u64, 1), size(tg, 1)))
        }
        _ => {
            if n == 0 {
                return None;
            }
            let tg = ELEMENTWISE_TG.min(p.max_threads).max(1);
            Some((size(n.div_ceil(tg), 1), size(tg, 1)))
        }
    }
}

/// Encode one launch into `enc`. `bufs` are `[in0, in1, out]` with dummy
/// (output) buffers already substituted for unused input slots.
pub(crate) fn encode(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &Pipeline,
    op: &Op,
    d: Dims,
    bufs: [&ProtocolObject<dyn MTLBuffer>; 3],
) {
    let Some((groups, threads)) = geometry(op, d, pipeline) else {
        return;
    };
    let params = op.params(d);
    let bytes = params.as_bytes();
    enc.setComputePipelineState(&pipeline.state.0);
    // SAFETY: the buffers are retained by the command buffer (default
    // retained references) and sized by the caller's validation; indices
    // are the frozen ABI slots 0..=3; `bytes` is a 32-byte POD block that
    // Metal copies before `setBytes` returns.
    unsafe {
        for (slot, b) in bufs.iter().enumerate() {
            enc.setBuffer_offset_atIndex(Some(b), 0, slot);
        }
        enc.setBytes_length_atIndex(
            NonNull::from(bytes).cast(),
            bytes.len(),
            constellation_core::op::BINDING_PARAMS as usize,
        );
    }
    enc.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
}

#[cfg(test)]
mod tests {
    use super::{matmul_fits, pow2_at_most};

    #[test]
    fn matmul_threadgroup_limit() {
        assert!(matmul_fits(1024));
        assert!(matmul_fits(256));
        assert!(!matmul_fits(255));
        assert!(!matmul_fits(128));
    }

    #[test]
    fn pow2_rounding() {
        assert_eq!(pow2_at_most(1024, 1024), 1024);
        assert_eq!(pow2_at_most(1024, 896), 512);
        assert_eq!(pow2_at_most(256, 1), 1);
        assert_eq!(pow2_at_most(0, 0), 1);
    }
}
