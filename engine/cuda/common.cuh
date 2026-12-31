#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define QWEN4_CUDA_CHECK_LAST()                              \
    do {                                                     \
        const cudaError_t _q4_err = cudaGetLastError();      \
        if (_q4_err != cudaSuccess) {                        \
            return static_cast<int>(_q4_err);                \
        }                                                    \
    } while (0)

namespace qwen4 {

struct DecodeStepParams {
    uint32_t token_id;
    uint32_t pos[3];
    int32_t past_len;
    uint32_t last2[2];
};

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ float from_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

__host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float total = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) total = warp_reduce_sum(total);
    if (threadIdx.x == 0) smem[0] = total;
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float total = (threadIdx.x < nwarps) ? smem[threadIdx.x] : -INFINITY;
    if (warp == 0) total = warp_reduce_max(total);
    if (threadIdx.x == 0) smem[0] = total;
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

// Vectorized BF16 dot product over 8-element `uint4` chunks with arbitrary starting index and stride.
__device__ __forceinline__ float dot_bf16_vec8(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    int n8,
    int start,
    int stride
) {
    const uint4* a8 = reinterpret_cast<const uint4*>(a);
    const uint4* b8 = reinterpret_cast<const uint4*>(b);
    float acc = 0.0f;
    for (int i = start; i < n8; i += stride) {
        const uint4 av = a8[i];
        const uint4 bv = b8[i];
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float2 fa = __bfloat1622float2(a2[c]);
            const float2 fb = __bfloat1622float2(b2[c]);
            acc = fmaf(fa.x, fb.x, acc);
            acc = fmaf(fa.y, fb.y, acc);
        }
    }
    return acc;
}

// 3D mRoPE cos/sin table computation matching `Model::rotation`.
template <typename T>
__device__ __forceinline__ void compute_mrope_cos_sin(
    const uint32_t pos[3],
    const int32_t* __restrict__ inv_axis,
    const float* __restrict__ inv_freq,
    T* __restrict__ cos_out,
    T* __restrict__ sin_out,
    int rotary
) {
    const int half = rotary >> 1;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        const int ax = inv_axis[j];
        const float angle = static_cast<float>(pos[ax]) * inv_freq[j];
        float s, c;
        sincosf(angle, &s, &c);
        const T tc = from_f32<T>(c);
        const T ts = from_f32<T>(s);
        cos_out[j] = tc;
        cos_out[j + half] = tc;
        sin_out[j] = ts;
        sin_out[j + half] = ts;
    }
}

// Floor power-of-two thread count in [32, 256] (preserves exact existing launch configs).
inline int pick_threads(int n) {
    if (n >= 256) return 256;
    if (n >= 128) return 128;
    if (n >= 64) return 64;
    return 32;
}

// Ceiling power-of-two thread count in [32, max_t].
inline int next_pow2_clamped(int n, int max_t = 256) {
    int t = 32;
    while (t < n && t < max_t) t <<= 1;
    return t;
}

// Thread-safe cached check for Ampere+ (SM >= 80) BF16 WMMA support on the active CUDA device.
inline bool device_supports_bf16_wmma() {
    static int cache[64] = {};  // 0 = unknown, 1 = no, 2 = yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
    if (dev < 64) {
        const int v = __atomic_load_n(&cache[dev], __ATOMIC_RELAXED);
        if (v != 0) return v == 2;
    }
    int major = 0;
    const bool ok =
        (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) && (major >= 8);
    if (dev < 64) {
        __atomic_store_n(&cache[dev], ok ? 2 : 1, __ATOMIC_RELAXED);
    }
    return ok;
}

}  // namespace qwen4

extern "C" {
int qwen4_cuda_set_device(int device_id);
const char* qwen4_cuda_error_string(int code);
}
