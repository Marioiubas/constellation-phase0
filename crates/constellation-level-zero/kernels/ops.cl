// Constellation portable op set, OpenCL C reference source for the Level
// Zero backend.
//
// The backend does NOT compile this file at runtime: it loads the
// equivalent OpenCL-kernel SPIR-V generated in Rust by
// constellation_level_zero::kernels::opencl_spirv (rspirv), one module per
// op. This file documents those kernels line for line and can be built
// offline, e.g. `ocloc compile -file ops.cl -device <target> -spv_only`.
//
// Kernel ABI (core::op::KernelParams): arg 0 = in0, 1 = in1 (dummy when
// unused), 2 = out, 3 = params by value (32 bytes). Entry points cst_<op>.
// Geometry: elementwise local 256 over n; matmul local 16x16 over (n, m);
// reduce_sum ONE group of 256; softmax_rows one group of 256 per row.

typedef struct {
    uint m, n, k, _pad0;
    float alpha, value, _pad1, _pad2;
} KernelParams;

#define WG 256

#define ELEMENTWISE(NAME, EXPR)                                              \
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))                     \
void NAME(__global const float *in0, __global const float *in1,              \
          __global float *out, KernelParams p)                               \
{                                                                            \
    size_t i = get_global_id(0);                                             \
    if (i < (size_t)p.n) { out[i] = (EXPR); }                                \
}

ELEMENTWISE(cst_fill, p.value)
ELEMENTWISE(cst_copy, in0[i])
ELEMENTWISE(cst_add, in0[i] + in1[i])
ELEMENTWISE(cst_mul, in0[i] * in1[i])
ELEMENTWISE(cst_scale, p.alpha * in0[i])
ELEMENTWISE(cst_saxpy, fma(p.alpha, in0[i], in1[i]))
ELEMENTWISE(cst_relu, in0[i] > 0.0f ? in0[i] : 0.0f)

__kernel __attribute__((reqd_work_group_size(16, 16, 1)))
void cst_matmul(__global const float *a, __global const float *b,
                __global float *out, KernelParams p)
{
    size_t col = get_global_id(0), row = get_global_id(1);
    size_t m = p.m, n = p.n, k = p.k;
    if (row < m && col < n) {
        float acc = 0.0f;
        for (size_t i = 0; i < k; i++) {
            acc = fma(a[row * k + i], b[i * n + col], acc);
        }
        out[row * n + col] = acc;
    }
}

static void tree_sum(__local float *s, size_t lid)
{
    for (size_t w = WG / 2; w > 0; w >>= 1) {
        if (lid < w) { s[lid] = s[lid] + s[lid + w]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

static void tree_max(__local float *s, size_t lid)
{
    for (size_t w = WG / 2; w > 0; w >>= 1) {
        if (lid < w) { s[lid] = fmax(s[lid], s[lid + w]); }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void cst_reduce_sum(__global const float *in0, __global const float *in1,
                    __global float *out, KernelParams p)
{
    __local float scratch[WG];
    size_t lid = get_local_id(0), n = p.n;
    float acc = 0.0f;
    for (size_t j = lid; j < n; j += WG) { acc = acc + in0[j]; }
    scratch[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    tree_sum(scratch, lid);
    if (lid == 0) { out[0] = scratch[0]; }
}

__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void cst_softmax_rows(__global const float *in0, __global const float *in1,
                      __global float *out, KernelParams p)
{
    __local float scratch[WG];
    size_t lid = get_local_id(0), n = p.n;
    size_t base = get_group_id(0) * n;
    float acc = -FLT_MAX;
    for (size_t j = lid; j < n; j += WG) { acc = fmax(acc, in0[base + j]); }
    scratch[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    tree_max(scratch, lid);
    float row_max = scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    acc = 0.0f;
    for (size_t j = lid; j < n; j += WG) { acc = acc + exp(in0[base + j] - row_max); }
    scratch[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    tree_sum(scratch, lid);
    float inv = 1.0f / scratch[0];
    for (size_t j = lid; j < n; j += WG) {
        out[base + j] = exp(in0[base + j] - row_max) * inv;
    }
}
