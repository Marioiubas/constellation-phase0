//! Metal Shading Language source for the full portable op set.
//!
//! Compiled at probe time with `MTLDevice newLibraryWithSource:` and
//! `MTLCompileOptions.mathMode = Safe` (the build host has no `metal` CLI,
//! and fast-math would change `exp`/NaN semantics). The kernel ABI is the
//! frozen one from `constellation_core::op`: buffer(0) = in0, buffer(1) =
//! in1, buffer(2) = out, buffer(3) = `KernelParams` (32 bytes). Unused input
//! slots are bound to the output buffer by the host.
//!
//! This module is platform independent so that the source can be inspected
//! (and its entry points tested) on every platform.

/// Threads per threadgroup for elementwise kernels.
pub const ELEMENTWISE_TG: u64 = 256;
/// Matmul tile edge (threadgroup = TILE x TILE threads).
pub const MATMUL_TILE: u64 = 16;
/// Upper bound on the reduce_sum threadgroup size (size of its shared array).
pub const REDUCE_TG_MAX: u64 = 1024;
/// Upper bound on the softmax_rows threadgroup size (size of its shared array).
pub const SOFTMAX_TG_MAX: u64 = 256;

/// The complete MSL library. Entry points are `cst_<op>`.
pub const MSL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Mirrors constellation_core::op::KernelParams (repr(C), 32 bytes).
struct Params {
    uint m;
    uint n;
    uint k;
    uint pad0;
    float alpha;
    float value;
    float pad1[2];
};

#define CST_ARGS                                   \
    device const float* in0 [[buffer(0)]],         \
    device const float* in1 [[buffer(1)]],         \
    device float* out       [[buffer(2)]],         \
    constant Params& p      [[buffer(3)]]

kernel void cst_fill(CST_ARGS, uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    out[gid] = p.value;
}

kernel void cst_copy(CST_ARGS, uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    out[gid] = in0[gid];
}

kernel void cst_add(CST_ARGS, uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    out[gid] = in0[gid] + in1[gid];
}

kernel void cst_mul(CST_ARGS, uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    out[gid] = in0[gid] * in1[gid];
}

kernel void cst_scale(CST_ARGS, uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    out[gid] = p.alpha * in0[gid];
}

kernel void cst_saxpy(CST_ARGS, uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    out[gid] = fma(p.alpha, in0[gid], in1[gid]);
}

kernel void cst_relu(CST_ARGS, uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    float a = in0[gid];
    out[gid] = a > 0.0f ? a : 0.0f;
}

// a[m,k] . b[k,n] -> out[m,n]; 16x16 shared-memory tiles.
#define TILE 16
kernel void cst_matmul(CST_ARGS,
                       uint2 tid  [[thread_position_in_threadgroup]],
                       uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float As[TILE][TILE];
    threadgroup float Bs[TILE][TILE];
    ulong row = (ulong)tgid.y * TILE + tid.y;
    ulong col = (ulong)tgid.x * TILE + tid.x;
    ulong M = p.m, N = p.n, K = p.k;
    float acc = 0.0f;
    for (ulong t = 0; t < K; t += TILE) {
        ulong ak = t + tid.x;
        ulong bk = t + tid.y;
        As[tid.y][tid.x] = (row < M && ak < K) ? in0[row * K + ak] : 0.0f;
        Bs[tid.y][tid.x] = (bk < K && col < N) ? in1[bk * N + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < TILE; ++i) {
            acc = fma(As[tid.y][i], Bs[i][tid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < M && col < N) {
        out[row * N + col] = acc;
    }
}

// Single launch, single threadgroup (power-of-two size <= 1024): strided
// Kahan-compensated partial sums, then a shared-memory tree reduction.
kernel void cst_reduce_sum(CST_ARGS,
                           uint tid [[thread_index_in_threadgroup]],
                           uint tpg [[threads_per_threadgroup]]) {
    threadgroup float sh[1024];
    float sum = 0.0f;
    float c = 0.0f;
    ulong n = p.n;
    for (ulong i = tid; i < n; i += tpg) {
        float y = in0[i] - c;
        float t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sh[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh[tid] += sh[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out[0] = sh[0];
    }
}

// One threadgroup (power-of-two size <= 256) per row; max-subtracted.
kernel void cst_softmax_rows(CST_ARGS,
                             uint tid [[thread_index_in_threadgroup]],
                             uint tpg [[threads_per_threadgroup]],
                             uint row [[threadgroup_position_in_grid]]) {
    threadgroup float sh[256];
    if (row >= p.m) return;  // uniform across the threadgroup
    ulong base = (ulong)row * p.n;
    uint n = p.n;

    float mx = -INFINITY;
    for (uint j = tid; j < n; j += tpg) {
        mx = max(mx, in0[base + j]);
    }
    sh[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh[tid] = max(sh[tid], sh[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rmax = sh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum = 0.0f;
    for (uint j = tid; j < n; j += tpg) {
        sum += precise::exp(in0[base + j] - rmax);
    }
    sh[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh[tid] += sh[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float total = sh[0];

    for (uint j = tid; j < n; j += tpg) {
        out[base + j] = precise::exp(in0[base + j] - rmax) / total;
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use constellation_core::OpKind;

    #[test]
    fn every_op_has_an_entry_point() {
        for k in OpKind::ALL {
            let sig = format!("kernel void {}(", k.kernel_name());
            assert!(MSL_SOURCE.contains(&sig), "missing {sig}");
        }
    }

    #[test]
    fn params_layout_matches_core() {
        assert_eq!(
            std::mem::size_of::<constellation_core::KernelParams>(),
            32,
            "MSL Params struct assumes a 32-byte KernelParams"
        );
    }
}
