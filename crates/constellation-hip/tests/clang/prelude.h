// Test-only prelude: lets a host clang syntax-check kernels/ops.hip without
// ROCm (declares what hiprtc provides implicitly). Not shipped.
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
__device__ unsigned __cst_tid(int);
__device__ unsigned __cst_bid(int);
__device__ unsigned __cst_bdim(int);
__device__ unsigned __cst_gdim(int);
#define CST_V(NAME, FN) struct NAME##_t { \
  __declspec(property(get = gx)) unsigned x; __declspec(property(get = gy)) unsigned y; __declspec(property(get = gz)) unsigned z; \
  __device__ unsigned gx() const { return FN(0); } __device__ unsigned gy() const { return FN(1); } __device__ unsigned gz() const { return FN(2); } }; \
  extern const __device__ NAME##_t NAME;
CST_V(threadIdx, __cst_tid) CST_V(blockIdx, __cst_bid) CST_V(blockDim, __cst_bdim) CST_V(gridDim, __cst_gdim)
__device__ void __syncthreads();
__device__ float expf(float);
__device__ float fmaxf(float, float);
__device__ float __int_as_float(int);
