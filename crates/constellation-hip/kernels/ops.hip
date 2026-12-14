// Constellation portable op set: HIP C++ kernels.
//
// Compiled at runtime by hiprtc (no hipcc on the build host) and loaded with
// hipModuleLoadData. Kept structurally identical to
// crates/constellation-cuda/kernels/ops.cu.
//
// Frozen kernel ABI (docs/runtime/ARCHITECTURE.md section 5):
//   * entry points `cst_<op>`, declared extern "C" __global__ (unmangled);
//   * argument 0 = in0, 1 = in1, 2 = out, 3 = params (CstParams by value);
//     unused input slots receive a dummy pointer (the output buffer);
//   * CstParams mirrors constellation_core::op::KernelParams (32 bytes,
//     16-byte aligned);
//   * no fast math: expf, not __expf; hiprtc is invoked without
//     -ffast-math. FMA contraction is allowed (hiprtc default).
//
// Launch geometry is chosen by the host (src/kernels.rs `launch_config`):
//   elementwise: 1-D, 256 threads, grid-stride loop over n;
//   matmul:      16x16 threads, grid (ceil(n/16), min(ceil(m/16), 65535)),
//                row tiles strided by gridDim.y;
//   reduce_sum:  ONE block of 256 threads (strided loop + shared-memory tree);
//   softmax:     one 256-thread block per row, rows strided by gridDim.x.
//
// No headers are included: hiprtc pre-includes the HIP device runtime,
// which provides threadIdx, __syncthreads, expf, fmaxf, __int_as_float.
// The tree reductions use only __syncthreads (no warp shuffles), so they
// are correct for both wave32 (RDNA) and wave64 (CDNA/GCN).

typedef unsigned int cst_u32;
typedef unsigned long long cst_u64;

struct alignas(16) CstParams {
    cst_u32 m;
    cst_u32 n;
    cst_u32 k;
    cst_u32 _pad0;
    float alpha;
    float value;
    float _pad1[2];
};

#define CST_BLOCK 256
#define CST_TILE 16

#define CST_GRID_STRIDE(i, count)                                              \
    for (cst_u64 i = (cst_u64)blockIdx.x * blockDim.x + threadIdx.x;           \
         i < (cst_u64)(count); i += (cst_u64)blockDim.x * gridDim.x)

extern "C" __global__ void cst_fill(const float* in0, const float* in1, float* out, CstParams p)
{
    CST_GRID_STRIDE(i, p.n) { out[i] = p.value; }
}

extern "C" __global__ void cst_copy(const float* in0, const float* in1, float* out, CstParams p)
{
    CST_GRID_STRIDE(i, p.n) { out[i] = in0[i]; }
}

extern "C" __global__ void cst_add(const float* in0, const float* in1, float* out, CstParams p)
{
    CST_GRID_STRIDE(i, p.n) { out[i] = in0[i] + in1[i]; }
}

extern "C" __global__ void cst_mul(const float* in0, const float* in1, float* out, CstParams p)
{
    CST_GRID_STRIDE(i, p.n) { out[i] = in0[i] * in1[i]; }
}

extern "C" __global__ void cst_scale(const float* in0, const float* in1, float* out, CstParams p)
{
    CST_GRID_STRIDE(i, p.n) { out[i] = p.alpha * in0[i]; }
}

extern "C" __global__ void cst_saxpy(const float* in0, const float* in1, float* out, CstParams p)
{
    CST_GRID_STRIDE(i, p.n) { out[i] = p.alpha * in0[i] + in1[i]; }
}

extern "C" __global__ void cst_relu(const float* in0, const float* in1, float* out, CstParams p)
{
    CST_GRID_STRIDE(i, p.n)
    {
        float x = in0[i];
        out[i] = x > 0.0f ? x : 0.0f;
    }
}

// out[m,n] = a[m,k] * b[k,n], shared-memory tiles of CST_TILE x CST_TILE.
// The row-tile loop depends only on blockIdx, so every thread of a block
// takes the same number of iterations and the barriers are uniform.
extern "C" __global__ void cst_matmul(const float* a, const float* b, float* out, CstParams p)
{
    __shared__ float as[CST_TILE][CST_TILE];
    __shared__ float bs[CST_TILE][CST_TILE];
    const cst_u32 tx = threadIdx.x;
    const cst_u32 ty = threadIdx.y;
    const cst_u64 col = (cst_u64)blockIdx.x * CST_TILE + tx;
    const cst_u64 tiles_m = ((cst_u64)p.m + CST_TILE - 1) / CST_TILE;
    for (cst_u64 tm = blockIdx.y; tm < tiles_m; tm += gridDim.y) {
        const cst_u64 row = tm * CST_TILE + ty;
        float acc = 0.0f;
        for (cst_u64 t = 0; t < p.k; t += CST_TILE) {
            as[ty][tx] = (row < p.m && t + tx < p.k) ? a[row * p.k + t + tx] : 0.0f;
            bs[ty][tx] = (col < p.n && t + ty < p.k) ? b[(t + ty) * p.n + col] : 0.0f;
            __syncthreads();
            for (cst_u32 q = 0; q < CST_TILE; ++q) {
                acc += as[ty][q] * bs[q][tx];
            }
            __syncthreads();
        }
        if (row < p.m && col < p.n) {
            out[row * p.n + col] = acc;
        }
    }
}

// Single launch, ONE block of CST_BLOCK threads: strided per-thread partial
// sums (accumulated in double, like the f64 reference), then a tree
// reduction in shared memory.
extern "C" __global__ void cst_reduce_sum(const float* in0, const float* in1, float* out, CstParams p)
{
    __shared__ double partial[CST_BLOCK];
    const cst_u32 tid = threadIdx.x;
    double acc = 0.0;
    for (cst_u64 i = tid; i < p.n; i += blockDim.x) {
        acc += (double)in0[i];
    }
    partial[tid] = acc;
    __syncthreads();
    for (cst_u32 w = CST_BLOCK / 2; w > 0; w >>= 1) {
        if (tid < w) {
            partial[tid] += partial[tid + w];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[0] = (float)partial[0];
    }
}

// Row-wise softmax, max-subtracted: out[r, j] = exp(a[r,j] - max_r) / sum_r.
// One CST_BLOCK-thread block per row; rows strided by gridDim.x.
extern "C" __global__ void cst_softmax_rows(const float* in0, const float* in1, float* out, CstParams p)
{
    __shared__ float red[CST_BLOCK];
    const cst_u32 tid = threadIdx.x;
    const cst_u64 n = p.n;
    for (cst_u64 r = blockIdx.x; r < p.m; r += gridDim.x) {
        const float* row = in0 + r * n;
        float* o = out + r * n;

        float mx = __int_as_float(0xff800000u); // -infinity
        for (cst_u64 j = tid; j < n; j += blockDim.x) {
            mx = fmaxf(mx, row[j]);
        }
        red[tid] = mx;
        __syncthreads();
        for (cst_u32 w = CST_BLOCK / 2; w > 0; w >>= 1) {
            if (tid < w) {
                red[tid] = fmaxf(red[tid], red[tid + w]);
            }
            __syncthreads();
        }
        mx = red[0];
        __syncthreads();

        float sum = 0.0f;
        for (cst_u64 j = tid; j < n; j += blockDim.x) {
            const float e = expf(row[j] - mx);
            o[j] = e;
            sum += e;
        }
        red[tid] = sum;
        __syncthreads();
        for (cst_u32 w = CST_BLOCK / 2; w > 0; w >>= 1) {
            if (tid < w) {
                red[tid] += red[tid + w];
            }
            __syncthreads();
        }
        const float total = red[0];
        for (cst_u64 j = tid; j < n; j += blockDim.x) {
            o[j] = o[j] / total;
        }
        __syncthreads();
    }
}
