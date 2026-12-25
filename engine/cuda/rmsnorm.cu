#include "common.cuh"

#include <math.h>
#include <stddef.h>

namespace {

template <typename T>
__global__ void rmsnorm_kernel(
    const T* __restrict__ x,
    const float* __restrict__ scale,
    T* __restrict__ out,
    int groups,
    int size,
    float eps
) {
    const int block_idx = blockIdx.x;
    const int row = block_idx / groups;
    const int g = block_idx % groups;

    const size_t group_offset = static_cast<size_t>(g) * static_cast<size_t>(size);
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(groups) * static_cast<size_t>(size) + group_offset;

    const T* row_x = x + base;
    T* row_out = out + base;
    const float* group_scale = scale + group_offset;

    float sum_sq = 0.0f;
    for (size_t j = threadIdx.x; j < static_cast<size_t>(size); j += blockDim.x) {
        const float v = qwen4::to_f32(row_x[j]);
        sum_sq += v * v;
    }

    const float total = qwen4::block_reduce_sum(sum_sq);
    const float inv = 1.0f / sqrtf(total / static_cast<float>(size) + eps);
    for (size_t j = threadIdx.x; j < static_cast<size_t>(size); j += blockDim.x) {
        const float v = qwen4::to_f32(row_x[j]) * inv * group_scale[j];
        row_out[j] = qwen4::from_f32<T>(v);
    }
}

template <typename T>
int launch_rmsnorm(
    const T* x,
    const float* scale,
    T* out,
    int rows,
    int groups,
    int size,
    float eps,
    cudaStream_t stream
) {
    if (rows <= 0 || groups <= 0 || size <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int threads = qwen4::pick_threads(size);
    const int blocks = rows * groups;
    rmsnorm_kernel<T><<<blocks, threads, 0, stream>>>(x, scale, out, groups, size, eps);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

int qwen4_cuda_set_device(int device_id) {
    return static_cast<int>(cudaSetDevice(device_id));
}

const char* qwen4_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}

int qwen4_rmsnorm_f32(
    const float* x,
    const float* scale,
    float* out,
    int rows,
    int groups,
    int size,
    float eps,
    cudaStream_t stream
) {
    return launch_rmsnorm<float>(x, scale, out, rows, groups, size, eps, stream);
}

int qwen4_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const float* scale,
    __nv_bfloat16* out,
    int rows,
    int groups,
    int size,
    float eps,
    cudaStream_t stream
) {
    return launch_rmsnorm<__nv_bfloat16>(x, scale, out, rows, groups, size, eps, stream);
}

}  // extern "C"
