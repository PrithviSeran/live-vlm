#include "common.cuh"

#include <math.h>
#include <stddef.h>

namespace {

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

template <typename T>
__global__ void layernorm_kernel(
    const T* __restrict__ x,
    const float* __restrict__ scale,
    const float* __restrict__ shift,
    T* __restrict__ out,
    int cols,
    float eps
) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    const size_t n = static_cast<size_t>(cols);
    const T* row_x = x + row * n;
    T* row_out = out + row * n;

    __shared__ float smem[8];
    __shared__ float s_val;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    // Pass 1: exact FP32 mean.
    float sum = 0.0f;
    for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
        sum += qwen4::to_f32(row_x[j]);
    }
    sum = qwen4::warp_reduce_sum(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();

    float total = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) total = qwen4::warp_reduce_sum(total);
    if (threadIdx.x == 0) s_val = total / static_cast<float>(cols);
    __syncthreads();
    const float mean = s_val;

    // Pass 2: exact FP32 variance around mean (avoids catastrophic cancellation).
    float sum_sq = 0.0f;
    for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
        const float d = qwen4::to_f32(row_x[j]) - mean;
        sum_sq += d * d;
    }
    sum_sq = qwen4::warp_reduce_sum(sum_sq);
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    float total_sq = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) total_sq = qwen4::warp_reduce_sum(total_sq);
    if (threadIdx.x == 0) s_val = 1.0f / sqrtf(total_sq / static_cast<float>(cols) + eps);
    __syncthreads();
    const float inv = s_val;

    // Pass 3: affine output.
    for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
        const float v = (qwen4::to_f32(row_x[j]) - mean) * inv * scale[j] + shift[j];
        row_out[j] = qwen4::from_f32<T>(v);
    }
}

template <typename T>
__global__ void vit_qkv_rope_split_kernel(
    const T* __restrict__ qkv,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    T* __restrict__ q_out,
    T* __restrict__ k_out,
    T* __restrict__ v_out,
    int n_tokens,
    int heads,
    int dim
) {
    const int blk = blockIdx.x;
    const int h = blk / n_tokens;
    const int t = blk % n_tokens;
    const size_t half = static_cast<size_t>(dim >> 1);
    const size_t d = static_cast<size_t>(dim);
    const size_t H = static_cast<size_t>(heads);
    const size_t N = static_cast<size_t>(n_tokens);

    const size_t q_in = ((static_cast<size_t>(t) * 3 + 0) * H + h) * d;
    const size_t k_in = ((static_cast<size_t>(t) * 3 + 1) * H + h) * d;
    const size_t v_in = ((static_cast<size_t>(t) * 3 + 2) * H + h) * d;
    const size_t out_base = (static_cast<size_t>(h) * N + t) * d;
    const size_t cs_base = static_cast<size_t>(t) * d;

    for (size_t j = threadIdx.x; j < half; j += blockDim.x) {
        const float c0 = cos_tab[cs_base + j];
        const float s0 = sin_tab[cs_base + j];
        const float c1 = cos_tab[cs_base + j + half];
        const float s1 = sin_tab[cs_base + j + half];

        const float q0 = qwen4::to_f32(qkv[q_in + j]);
        const float q1 = qwen4::to_f32(qkv[q_in + j + half]);
        q_out[out_base + j] = qwen4::from_f32<T>(q0 * c0 - q1 * s0);
        q_out[out_base + j + half] = qwen4::from_f32<T>(q1 * c1 + q0 * s1);

        const float k0 = qwen4::to_f32(qkv[k_in + j]);
        const float k1 = qwen4::to_f32(qkv[k_in + j + half]);
        k_out[out_base + j] = qwen4::from_f32<T>(k0 * c0 - k1 * s0);
        k_out[out_base + j + half] = qwen4::from_f32<T>(k1 * c1 + k0 * s1);

        v_out[out_base + j] = qkv[v_in + j];
        v_out[out_base + j + half] = qkv[v_in + j + half];
    }
}

template <typename T>
__global__ void softmax_scale_inplace_kernel(
    T* __restrict__ data,
    int cols,
    float scale
) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    const size_t n = static_cast<size_t>(cols);
    T* row_ptr = data + row * n;

    __shared__ float smem[16];
    __shared__ float s_val;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    // Pass 1: row max (strictly -INFINITY init so all-negative rows work).
    float local_max = -INFINITY;
    for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
        const float v = qwen4::to_f32(row_ptr[j]) * scale;
        local_max = fmaxf(local_max, v);
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) smem[warp] = local_max;
    __syncthreads();

    float row_max = (threadIdx.x < nwarps) ? smem[threadIdx.x] : -INFINITY;
    if (warp == 0) row_max = warp_reduce_max(row_max);
    if (threadIdx.x == 0) s_val = row_max;
    __syncthreads();
    row_max = s_val;

    if (!isfinite(row_max) && row_max < 0.0f) {
        for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
            row_ptr[j] = qwen4::from_f32<T>(0.0f);
        }
        return;
    }

    // Pass 2: exp sum.
    float local_sum = 0.0f;
    for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
        const float v = qwen4::to_f32(row_ptr[j]) * scale;
        local_sum += expf(v - row_max);
    }
    local_sum = qwen4::warp_reduce_sum(local_sum);
    if (lane == 0) smem[warp] = local_sum;
    __syncthreads();

    float row_sum = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) row_sum = qwen4::warp_reduce_sum(row_sum);
    if (threadIdx.x == 0) s_val = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
    __syncthreads();
    const float inv_sum = s_val;

    // Pass 3: normalize and write back.
    for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
        const float v = qwen4::to_f32(row_ptr[j]) * scale;
        row_ptr[j] = qwen4::from_f32<T>(expf(v - row_max) * inv_sum);
    }
}

// Fast single-read / single-write register-cached BF16 softmax for 16B-aligned rows with cols <= 4096 (cols % 8 == 0).
// Each of the 512 threads loads at most one 128-bit uint4 (8 BF16s), keeping all values and expf() in registers.
__global__ void softmax_scale_inplace_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ data,
    int cols,
    float scale
) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    const size_t n = static_cast<size_t>(cols);
    const size_t n8 = n >> 3;
    uint4* row_vec = reinterpret_cast<uint4*>(data + row * n);

    __shared__ float smem[16];
    __shared__ float s_val;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    float vals[8];
    const bool active = static_cast<size_t>(threadIdx.x) < n8;
    float local_max = -INFINITY;
    if (active) {
        const uint4 raw = row_vec[threadIdx.x];
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(p2[k]);
            vals[2 * k] = f.x * scale;
            vals[2 * k + 1] = f.y * scale;
            local_max = fmaxf(local_max, fmaxf(vals[2 * k], vals[2 * k + 1]));
        }
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) smem[warp] = local_max;
    __syncthreads();

    float row_max = (threadIdx.x < nwarps) ? smem[threadIdx.x] : -INFINITY;
    if (warp == 0) row_max = warp_reduce_max(row_max);
    if (threadIdx.x == 0) s_val = row_max;
    __syncthreads();
    row_max = s_val;

    if (!isfinite(row_max) && row_max < 0.0f) {
        if (active) {
            row_vec[threadIdx.x] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    float local_sum = 0.0f;
    if (active) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            vals[k] = expf(vals[k] - row_max);
            local_sum += vals[k];
        }
    }
    local_sum = qwen4::warp_reduce_sum(local_sum);
    if (lane == 0) smem[warp] = local_sum;
    __syncthreads();

    float row_sum = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) row_sum = qwen4::warp_reduce_sum(row_sum);
    if (threadIdx.x == 0) s_val = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
    __syncthreads();
    const float inv_sum = s_val;

    if (active) {
        uint4 out_raw;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            o2[k] = __float22bfloat162_rn(make_float2(vals[2 * k] * inv_sum, vals[2 * k + 1] * inv_sum));
        }
        row_vec[threadIdx.x] = out_raw;
    }
}

template <typename T>
__global__ void vit_heads_to_tokens_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int heads,
    int n_tokens,
    int dim
) {
    const int blk = blockIdx.x;
    const int h = blk / n_tokens;
    const int t = blk % n_tokens;
    const size_t d = static_cast<size_t>(dim);
    const size_t H = static_cast<size_t>(heads);
    const size_t N = static_cast<size_t>(n_tokens);

    const size_t in_base = (static_cast<size_t>(h) * N + t) * d;
    const size_t out_base = (static_cast<size_t>(t) * H + h) * d;
    for (size_t j = threadIdx.x; j < d; j += blockDim.x) {
        dst[out_base + j] = src[in_base + j];
    }
}

int pick_threads(int n) {
    if (n >= 256) return 256;
    if (n >= 128) return 128;
    if (n >= 64) return 64;
    return 32;
}

template <typename T>
int launch_layernorm(const T* x, const float* scale, const float* shift, T* out, int rows, int cols, float eps, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return static_cast<int>(cudaSuccess);
    layernorm_kernel<T><<<rows, pick_threads(cols), 0, stream>>>(x, scale, shift, out, cols, eps);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_vit_qkv_rope_split(
    const T* qkv, const float* cos_tab, const float* sin_tab, T* q_out, T* k_out, T* v_out,
    int n_tokens, int heads, int dim, cudaStream_t stream
) {
    if (n_tokens <= 0 || heads <= 0 || dim <= 0) return static_cast<int>(cudaSuccess);
    const int blocks = heads * n_tokens;
    const int threads = pick_threads(dim >> 1);
    vit_qkv_rope_split_kernel<T><<<blocks, threads, 0, stream>>>(qkv, cos_tab, sin_tab, q_out, k_out, v_out, n_tokens, heads, dim);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_softmax_scale_inplace(T* data, int rows, int cols, float scale, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return static_cast<int>(cudaSuccess);
    softmax_scale_inplace_kernel<T><<<rows, pick_threads(cols), 0, stream>>>(data, cols, scale);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_vit_heads_to_tokens(const T* src, T* dst, int heads, int n_tokens, int dim, cudaStream_t stream) {
    if (heads <= 0 || n_tokens <= 0 || dim <= 0) return static_cast<int>(cudaSuccess);
    const int blocks = heads * n_tokens;
    vit_heads_to_tokens_kernel<T><<<blocks, pick_threads(dim), 0, stream>>>(src, dst, heads, n_tokens, dim);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

int qwen4_layernorm_f32(const float* x, const float* scale, const float* shift, float* out, int rows, int cols, float eps, cudaStream_t stream) {
    return launch_layernorm<float>(x, scale, shift, out, rows, cols, eps, stream);
}

int qwen4_layernorm_bf16(const __nv_bfloat16* x, const float* scale, const float* shift, __nv_bfloat16* out, int rows, int cols, float eps, cudaStream_t stream) {
    return launch_layernorm<__nv_bfloat16>(x, scale, shift, out, rows, cols, eps, stream);
}

int qwen4_vit_qkv_rope_split_f32(const float* qkv, const float* cos_tab, const float* sin_tab, float* q_out, float* k_out, float* v_out, int n_tokens, int heads, int dim, cudaStream_t stream) {
    return launch_vit_qkv_rope_split<float>(qkv, cos_tab, sin_tab, q_out, k_out, v_out, n_tokens, heads, dim, stream);
}

int qwen4_vit_qkv_rope_split_bf16(const __nv_bfloat16* qkv, const float* cos_tab, const float* sin_tab, __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out, int n_tokens, int heads, int dim, cudaStream_t stream) {
    return launch_vit_qkv_rope_split<__nv_bfloat16>(qkv, cos_tab, sin_tab, q_out, k_out, v_out, n_tokens, heads, dim, stream);
}

int qwen4_softmax_scale_inplace_f32(float* data, int rows, int cols, float scale, cudaStream_t stream) {
    return launch_softmax_scale_inplace<float>(data, rows, cols, scale, stream);
}

int qwen4_softmax_scale_inplace_bf16(__nv_bfloat16* data, int rows, int cols, float scale, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return static_cast<int>(cudaSuccess);
    if ((cols & 7) == 0 && cols <= 4096 && (reinterpret_cast<uintptr_t>(data) & 15u) == 0) {
        const int n8 = cols >> 3;
        int threads = 32;
        while (threads < n8 && threads < 512) {
            threads <<= 1;
        }
        softmax_scale_inplace_bf16_vec8_kernel<<<rows, threads, 0, stream>>>(data, cols, scale);
        return static_cast<int>(cudaGetLastError());
    }
    return launch_softmax_scale_inplace<__nv_bfloat16>(data, rows, cols, scale, stream);
}

int qwen4_vit_heads_to_tokens_f32(const float* src, float* dst, int heads, int n_tokens, int dim, cudaStream_t stream) {
    return launch_vit_heads_to_tokens<float>(src, dst, heads, n_tokens, dim, stream);
}

int qwen4_vit_heads_to_tokens_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int heads, int n_tokens, int dim, cudaStream_t stream) {
    return launch_vit_heads_to_tokens<__nv_bfloat16>(src, dst, heads, n_tokens, dim, stream);
}

}  // extern "C"
