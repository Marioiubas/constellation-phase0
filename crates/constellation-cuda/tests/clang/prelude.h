// Test-only prelude: lets a host clang syntax-check kernels/ops.cu without
// the CUDA toolkit (declares what NVRTC provides implicitly). Not shipped.
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#define __host__ __attribute__((host))
#include "__clang_cuda_builtin_vars.h"
__device__ void __syncthreads();
__device__ float expf(float);
__device__ float fmaxf(float, float);
__device__ float __int_as_float(int);
