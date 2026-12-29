#include "common.cuh"

#include <math.h>
#include <stddef.h>

namespace {

// Fuses Layer-1 Ngram gating + 3 grouped RmsNorms (`key_norm`, `query_norm`, `conv_norm`) in one pass:
//   key   = key_norm(k_raw)                     [T, streams, hidden]
//   query = query_norm(x)                       [T, streams, hidden]
//   match = sum(key * query) / sqrt(hidden)     [T, streams]
//   str   = sqrt(max(|match|, 1e-6)) * sign(match)
//   gated = val * sigmoid(str)                  [T, streams, hidden]
//   cin   = conv_norm(gated)                    [T, streams, hidden]
// Grid = dim3(tokens, streams), Block = pick_threads(hidden) (<= 256).
template <typename T>
__global__ void ngram_gate_conv_norm_kernel(
    const T* __restrict__ x,
    const T* __restrict__ k_raw,
    const T* __restrict__ val,
    const float* __restrict__ key_scale,
    const float* __restrict__ query_scale,
    const float* __restrict__ conv_scale,
    T* __restrict__ gated_out,
    T* __restrict__ conv_in_out,
    int hidden,
    int streams,
    float eps
) {
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const size_t H = static_cast<size_t>(hidden);
    const size_t S = static_cast<size_t>(streams);
    const size_t stream_off = static_cast<size_t>(s) * H;
    const size_t base = static_cast<size_t>(t) * S * H + stream_off;

    const T* x_ptr = x + base;
    const T* k_ptr = k_raw + base;
    const T* v_ptr = val + static_cast<size_t>(t) * H;
    const float* ks = key_scale + stream_off;
    const float* qs = query_scale + stream_off;
    const float* cs = conv_scale + stream_off;
    T* g_out = gated_out + base;
    T* c_out = conv_in_out + base;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float smem_a[8];
    __shared__ float smem_b[8];
    __shared__ float s_inv_k;
    __shared__ float s_inv_q;

    // Pass 1: RMS denominators for k_raw and x simultaneously behind one sync.
    float sum_k2 = 0.0f;
    float sum_x2 = 0.0f;
    for (size_t j = tid; j < H; j += blockDim.x) {
        const float kv = qwen4::to_f32(k_ptr[j]);
        const float xv = qwen4::to_f32(x_ptr[j]);
        sum_k2 = fmaf(kv, kv, sum_k2);
        sum_x2 = fmaf(xv, xv, sum_x2);
    }
    sum_k2 = qwen4::warp_reduce_sum(sum_k2);
    sum_x2 = qwen4::warp_reduce_sum(sum_x2);
    if (lane == 0) {
        smem_a[warp] = sum_k2;
        smem_b[warp] = sum_x2;
    }
    __syncthreads();

    float tk = (tid < nwarps) ? smem_a[tid] : 0.0f;
    float tx = (tid < nwarps) ? smem_b[tid] : 0.0f;
    if (warp == 0) {
        tk = qwen4::warp_reduce_sum(tk);
        tx = qwen4::warp_reduce_sum(tx);
    }
    if (tid == 0) {
        s_inv_k = 1.0f / sqrtf(tk / static_cast<float>(hidden) + eps);
        s_inv_q = 1.0f / sqrtf(tx / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    const float inv_k = s_inv_k;
    const float inv_q = s_inv_q;

    // Pass 2: dot(key_norm, query_norm) after T round-trip to match model.rs bit-for-bit.
    float dot = 0.0f;
    for (size_t j = tid; j < H; j += blockDim.x) {
        const float kn = qwen4::to_f32(qwen4::from_f32<T>(qwen4::to_f32(k_ptr[j]) * inv_k * ks[j]));
        const float qn = qwen4::to_f32(qwen4::from_f32<T>(qwen4::to_f32(x_ptr[j]) * inv_q * qs[j]));
        dot = fmaf(kn, qn, dot);
    }
    const float total_dot = qwen4::block_reduce_sum(dot);
    const float m = total_dot / sqrtf(static_cast<float>(hidden));
    const float sgn = (m > 0.0f) ? 1.0f : ((m < 0.0f) ? -1.0f : 0.0f);
    const float gate = qwen4::sigmoid_f32(sqrtf(fmaxf(fabsf(m), 1e-6f)) * sgn);

    // Pass 3: compute gated = val * gate, write gated_out, and compute sum_sq for conv_norm.
    float sum_g2 = 0.0f;
    for (size_t j = tid; j < H; j += blockDim.x) {
        const T g_val = qwen4::from_f32<T>(qwen4::to_f32(v_ptr[j]) * gate);
        g_out[j] = g_val;
        const float gf = qwen4::to_f32(g_val);
        sum_g2 = fmaf(gf, gf, sum_g2);
    }
    const float tg = qwen4::block_reduce_sum(sum_g2);
    const float inv_c = 1.0f / sqrtf(tg / static_cast<float>(hidden) + eps);

    // Pass 4: write conv_in_out = conv_norm(gated).
    for (size_t j = tid; j < H; j += blockDim.x) {
        c_out[j] = qwen4::from_f32<T>(qwen4::to_f32(g_out[j]) * inv_c * cs[j]);
    }
}

// Causal dilated depthwise conv1d + silu + residual add (`gated + silu(near)`) + exact `new_past` output.
// Works for arbitrary T >= 1, kernel_size >= 1, dilation >= 1 (keep = (kernel_size - 1) * dilation).
// Safe when `past_in == past_out` whenever `keep <= 16` (register-buffered per channel).
// Grid = dim3(ceil(wide / 256)), Block = 256. Each thread owns one channel `c` across `tokens` and `keep`.
template <typename T>
__global__ void ngram_dilated_conv_silu_add_kernel(
    const T* __restrict__ conv_in,
    const T* past_in,
    const T* __restrict__ weight,
    const T* __restrict__ gated,
    T* __restrict__ out,
    T* past_out,
    int tokens,
    int wide,
    int kernel_size,
    int dilation
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= wide) return;

    const size_t W = static_cast<size_t>(wide);
    const size_t C = static_cast<size_t>(c);
    const int keep = (kernel_size - 1) * dilation;
    constexpr int MAX_REG_KEEP = 16;

    T past_reg[MAX_REG_KEEP];
    const bool use_reg = (keep <= MAX_REG_KEEP);
    if (use_reg) {
        for (int r = 0; r < keep; ++r) {
            past_reg[r] = past_in[static_cast<size_t>(r) * W + C];
        }
    }

    auto read_joined = [&](int r) -> float {
        if (r < keep) {
            return qwen4::to_f32(use_reg ? past_reg[r] : past_in[static_cast<size_t>(r) * W + C]);
        }
        return qwen4::to_f32(conv_in[static_cast<size_t>(r - keep) * W + C]);
    };

    for (int t = 0; t < tokens; ++t) {
        float acc = 0.0f;
        for (int j = 0; j < kernel_size; ++j) {
            const float w = qwen4::to_f32(weight[static_cast<size_t>(j) * W + C]);
            acc = fmaf(read_joined(t + j * dilation), w, acc);
        }
        const size_t idx = static_cast<size_t>(t) * W + C;
        out[idx] = qwen4::from_f32<T>(qwen4::to_f32(gated[idx]) + qwen4::silu_f32(acc));
    }

    for (int r = 0; r < keep; ++r) {
        const int src_r = tokens + r;
        const T val = (src_r < keep)
            ? (use_reg ? past_reg[src_r] : past_in[static_cast<size_t>(src_r) * W + C])
            : conv_in[static_cast<size_t>(src_r - keep) * W + C];
        past_out[static_cast<size_t>(r) * W + C] = val;
    }
}

template <typename T>
int launch_ngram(
    const T* x,
    const T* k_raw,
    const T* val,
    const float* key_scale,
    const float* query_scale,
    const float* conv_scale,
    const T* past_in,
    const T* conv_w,
    T* scratch_gated,
    T* scratch_conv_in,
    T* out,
    T* past_out,
    int tokens,
    int hidden,
    int streams,
    int kernel_size,
    int dilation,
    float eps,
    cudaStream_t stream
) {
    if (tokens <= 0 || hidden <= 0 || streams <= 0) return static_cast<int>(cudaSuccess);
    const int threads = qwen4::pick_threads(hidden);

    const dim3 gate_grid(tokens, streams);
    ngram_gate_conv_norm_kernel<T><<<gate_grid, threads, 0, stream>>>(
        x, k_raw, val, key_scale, query_scale, conv_scale, scratch_gated, scratch_conv_in, hidden, streams, eps
    );
    QWEN4_CUDA_CHECK_LAST();

    const int wide = streams * hidden;
    const int conv_blocks = (wide + 255) / 256;
    ngram_dilated_conv_silu_add_kernel<T><<<conv_blocks, 256, 0, stream>>>(
        scratch_conv_in, past_in, conv_w, scratch_gated, out, past_out, tokens, wide, kernel_size, dilation
    );
    return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------- GPU Ngram Table Gather (Stage P2.7F)

__device__ __forceinline__ int64_t wrap_mul_i64(uint32_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}

__device__ __forceinline__ int64_t rem_euclid_i64(int64_t a, int64_t b) {
    const int64_t r = a % b;
    return (r < 0) ? (r + b) : r;
}

// Computes exact `Ngram::rows` hashes on GPU and gathers `tokens * num_heads` rows of width `width`
// directly from GPU-resident shards (`shard_ptrs[r / part_rows]`) into `out[tokens, num_heads * width]`.
// Grid = dim3(tokens, num_heads), Block = next_pow2_clamped(width, 128).
template <typename T>
__global__ void ngram_gather_gpu_kernel(
    const uint32_t* __restrict__ tok_ids,
    const uint32_t* __restrict__ last2,
    const uint64_t* __restrict__ shard_ptrs,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ sizes,
    const int64_t* __restrict__ offsets,
    T* __restrict__ out,
    int tokens,
    int num_heads,
    int per_ngram,
    int width,
    size_t part_rows,
    uint32_t eos
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= tokens || h >= num_heads) return;

    const uint32_t cur = tok_ids[t];
    const uint32_t one = (t == 0) ? last2[1] : tok_ids[t - 1];
    const uint32_t prev2 = (t == 0) ? last2[0] : ((t == 1) ? last2[1] : tok_ids[t - 2]);
    const uint32_t two = (one == eos) ? eos : prev2;

    int64_t mix = wrap_mul_i64(cur, multipliers[0]) ^ wrap_mul_i64(one, multipliers[1]);
    if (h >= per_ngram) {
        mix ^= wrap_mul_i64(two, multipliers[2]);
    }
    const size_t row = static_cast<size_t>(rem_euclid_i64(mix, sizes[h]) + offsets[h]);
    const size_t shard_idx = row / part_rows;
    const size_t local_row = row % part_rows;

    const T* src = reinterpret_cast<const T*>(static_cast<uintptr_t>(shard_ptrs[shard_idx]))
        + local_row * static_cast<size_t>(width);
    T* dst = out + (static_cast<size_t>(t) * static_cast<size_t>(num_heads) + static_cast<size_t>(h)) * static_cast<size_t>(width);

    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        dst[j] = src[j];
    }
}

template <typename T>
int launch_ngram_gather_gpu(
    const uint32_t* tok_ids,
    const uint32_t* last2,
    const uint64_t* shard_ptrs,
    const int64_t* multipliers,
    const int64_t* sizes,
    const int64_t* offsets,
    T* out,
    int tokens,
    int num_heads,
    int per_ngram,
    int width,
    size_t part_rows,
    uint32_t eos,
    cudaStream_t stream
) {
    if (tokens <= 0 || num_heads <= 0 || width <= 0) return static_cast<int>(cudaSuccess);
    const int threads = qwen4::next_pow2_clamped(width, 128);
    ngram_gather_gpu_kernel<T><<<dim3(tokens, num_heads), threads, 0, stream>>>(
        tok_ids, last2, shard_ptrs, multipliers, sizes, offsets, out,
        tokens, num_heads, per_ngram, width, part_rows, eos
    );
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

int qwen4_ngram_f32(
    const float* x, const float* k_raw, const float* val,
    const float* key_scale, const float* query_scale, const float* conv_scale,
    const float* past_in, const float* conv_w,
    float* scratch_gated, float* scratch_conv_in, float* out, float* past_out,
    int tokens, int hidden, int streams, int kernel_size, int dilation, float eps, cudaStream_t stream
) {
    return launch_ngram<float>(
        x, k_raw, val, key_scale, query_scale, conv_scale, past_in, conv_w,
        scratch_gated, scratch_conv_in, out, past_out,
        tokens, hidden, streams, kernel_size, dilation, eps, stream
    );
}

int qwen4_ngram_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* k_raw, const __nv_bfloat16* val,
    const float* key_scale, const float* query_scale, const float* conv_scale,
    const __nv_bfloat16* past_in, const __nv_bfloat16* conv_w,
    __nv_bfloat16* scratch_gated, __nv_bfloat16* scratch_conv_in, __nv_bfloat16* out, __nv_bfloat16* past_out,
    int tokens, int hidden, int streams, int kernel_size, int dilation, float eps, cudaStream_t stream
) {
    return launch_ngram<__nv_bfloat16>(
        x, k_raw, val, key_scale, query_scale, conv_scale, past_in, conv_w,
        scratch_gated, scratch_conv_in, out, past_out,
        tokens, hidden, streams, kernel_size, dilation, eps, stream
    );
}

int qwen4_ngram_gate_conv_norm_f32(
    const float* x, const float* k_raw, const float* val,
    const float* key_scale, const float* query_scale, const float* conv_scale,
    float* gated_out, float* conv_in_out,
    int tokens, int hidden, int streams, float eps, cudaStream_t stream
) {
    if (tokens <= 0 || hidden <= 0 || streams <= 0) return static_cast<int>(cudaSuccess);
    const int threads = qwen4::pick_threads(hidden);
    ngram_gate_conv_norm_kernel<float><<<dim3(tokens, streams), threads, 0, stream>>>(
        x, k_raw, val, key_scale, query_scale, conv_scale, gated_out, conv_in_out, hidden, streams, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_ngram_gate_conv_norm_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* k_raw, const __nv_bfloat16* val,
    const float* key_scale, const float* query_scale, const float* conv_scale,
    __nv_bfloat16* gated_out, __nv_bfloat16* conv_in_out,
    int tokens, int hidden, int streams, float eps, cudaStream_t stream
) {
    if (tokens <= 0 || hidden <= 0 || streams <= 0) return static_cast<int>(cudaSuccess);
    const int threads = qwen4::pick_threads(hidden);
    ngram_gate_conv_norm_kernel<__nv_bfloat16><<<dim3(tokens, streams), threads, 0, stream>>>(
        x, k_raw, val, key_scale, query_scale, conv_scale, gated_out, conv_in_out, hidden, streams, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_ngram_gather_gpu_f32(
    const uint32_t* tok_ids, const uint32_t* last2, const uint64_t* shard_ptrs,
    const int64_t* multipliers, const int64_t* sizes, const int64_t* offsets,
    float* out, int tokens, int num_heads, int per_ngram, int width, size_t part_rows, uint32_t eos,
    cudaStream_t stream
) {
    return launch_ngram_gather_gpu<float>(
        tok_ids, last2, shard_ptrs, multipliers, sizes, offsets, out,
        tokens, num_heads, per_ngram, width, part_rows, eos, stream
    );
}

int qwen4_ngram_gather_gpu_bf16(
    const uint32_t* tok_ids, const uint32_t* last2, const uint64_t* shard_ptrs,
    const int64_t* multipliers, const int64_t* sizes, const int64_t* offsets,
    __nv_bfloat16* out, int tokens, int num_heads, int per_ngram, int width, size_t part_rows, uint32_t eos,
    cudaStream_t stream
) {
    return launch_ngram_gather_gpu<__nv_bfloat16>(
        tok_ids, last2, shard_ptrs, multipliers, sizes, offsets, out,
        tokens, num_heads, per_ngram, width, part_rows, eos, stream
    );
}

}  // extern "C"
