#include "common.cuh"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

// Shared ABI structs (must match #[repr(C)] layouts in engine/src/stt/cuda.rs byte-for-byte).
static constexpr int STT_MAX_B = 8;

struct SttConvBatchArgs {
    uint64_t prev_in_ptrs[STT_MAX_B];
    uint64_t prev_out_ptrs[STT_MAX_B];
    uint32_t pad_modes[STT_MAX_B];  // 0 = read prev_in, 1 = zero pad, 2 = replicate xs[:, :, 0]
};

struct SttMimiRingArgs {
    uint64_t k_ptrs[STT_MAX_B];
    uint64_t v_ptrs[STT_MAX_B];
    uint32_t start_pos[STT_MAX_B];
    int32_t start_offset[STT_MAX_B];
};

struct SttLmStepParams {
    uint32_t valid_mask;
    uint32_t use_dev_text_tok;
    uint32_t out_step_idx;
    uint32_t codes_stride_bytes;
    uint32_t text_tok[STT_MAX_B];
    uint32_t pos[STT_MAX_B];
    int32_t slot[STT_MAX_B];
    int32_t seq_len_after[STT_MAX_B];
    uint64_t codes_ptrs[STT_MAX_B];
    uint64_t next_codes_base[STT_MAX_B];
    uint64_t k_cache_base[STT_MAX_B];
    uint64_t v_cache_base[STT_MAX_B];
};

namespace {

// ---------------------------------------------------------------- Argmax / Argmin Helpers

// Ranks valid non-NaN floats above NaN (including -INFINITY), inactive lanes (0xffffffffu) last,
// and breaks ties by lowest index.
__device__ __forceinline__ bool stt_is_better_argmax(
    float cand_v,
    uint32_t cand_i,
    float cur_v,
    uint32_t cur_i
) {
    if (cand_i == 0xffffffffu) return false;
    if (cur_i == 0xffffffffu) return true;
    const bool cand_nan = isnan(cand_v);
    const bool cur_nan = isnan(cur_v);
    if (cand_nan != cur_nan) return !cand_nan;
    if (cand_nan) return cand_i < cur_i;
    return cand_v > cur_v || (cand_v == cur_v && cand_i < cur_i);
}

// Ranks lowest non-NaN float first, inactive lanes (0xffffffffu) last, tie-break lowest index.
__device__ __forceinline__ bool stt_is_better_argmin(
    float cand_v,
    uint32_t cand_i,
    float cur_v,
    uint32_t cur_i
) {
    if (cand_i == 0xffffffffu) return false;
    if (cur_i == 0xffffffffu) return true;
    const bool cand_nan = isnan(cand_v);
    const bool cur_nan = isnan(cur_v);
    if (cand_nan != cur_nan) return !cand_nan;
    if (cand_nan) return cand_i < cur_i;
    return cand_v < cur_v || (cand_v == cur_v && cand_i < cur_i);
}

__device__ __forceinline__ float gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float elu_1_f32(float x) {
    return (x > 0.0f) ? x : expm1f(x);
}

// ---------------------------------------------------------------- Legacy Single-Step STT LM Kernels

template <typename T>
__global__ void stt_embed_sum_kernel(
    const T* __restrict__ text_emb,
    const T* __restrict__ audio_emb,
    const uint32_t* __restrict__ codes,
    T* __restrict__ out,
    uint32_t text_tok,
    int n_q,
    int audio_vocab,
    int d_model
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= d_model) return;
    float acc = qwen4::to_f32(text_emb[static_cast<size_t>(text_tok) * static_cast<size_t>(d_model) + d]);
    for (int q = 0; q < n_q; ++q) {
        const uint32_t code = codes[q];
        if (code < static_cast<uint32_t>(audio_vocab)) {
            const size_t row = static_cast<size_t>(q) * static_cast<size_t>(audio_vocab) + static_cast<size_t>(code);
            acc += qwen4::to_f32(audio_emb[row * static_cast<size_t>(d_model) + d]);
        }
    }
    out[d] = qwen4::from_f32<T>(acc);
}

template <typename T>
__global__ void stt_qkv_rope_ring_kernel(
    const T* __restrict__ qkv,
    const float* __restrict__ inv_freq,
    T* __restrict__ q_out,
    T* __restrict__ k_cache,
    T* __restrict__ v_cache,
    uint32_t pos,
    int slot,
    int heads,
    int context,
    int head_dim
) {
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const int half = head_dim >> 1;
    if (h >= heads || i >= half) return;

    const float angle = static_cast<float>(pos) * inv_freq[i];
    float s, c;
    sincosf(angle, &s, &c);

    const size_t d_model = static_cast<size_t>(heads) * static_cast<size_t>(head_dim);
    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim) + static_cast<size_t>(2 * i);

    const float q0 = qwen4::to_f32(qkv[h_off]);
    const float q1 = qwen4::to_f32(qkv[h_off + 1]);
    q_out[h_off] = qwen4::from_f32<T>(q0 * c - q1 * s);
    q_out[h_off + 1] = qwen4::from_f32<T>(q0 * s + q1 * c);

    const float k0 = qwen4::to_f32(qkv[d_model + h_off]);
    const float k1 = qwen4::to_f32(qkv[d_model + h_off + 1]);
    const size_t kv_off =
        (static_cast<size_t>(h) * static_cast<size_t>(context) + static_cast<size_t>(slot)) *
            static_cast<size_t>(head_dim) +
        static_cast<size_t>(2 * i);
    k_cache[kv_off] = qwen4::from_f32<T>(k0 * c - k1 * s);
    k_cache[kv_off + 1] = qwen4::from_f32<T>(k0 * s + k1 * c);

    v_cache[kv_off] = qkv[2 * d_model + h_off];
    v_cache[kv_off + 1] = qkv[2 * d_model + h_off + 1];
}

template <typename T>
__global__ void stt_silu_mul_kernel(
    const T* __restrict__ gate_up,
    T* __restrict__ out,
    int hidden
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const float g = qwen4::to_f32(gate_up[i]);
    const float u = qwen4::to_f32(gate_up[hidden + i]);
    out[i] = qwen4::from_f32<T>(qwen4::silu_f32(g) * u);
}

template <typename T>
__global__ void stt_silu_mul_batch_kernel(
    const T* __restrict__ gate_up,
    T* __restrict__ out,
    int batch_b,
    int hidden
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= batch_b || i >= hidden) return;
    const size_t in_off = static_cast<size_t>(b) * static_cast<size_t>(2 * hidden);
    const size_t out_off = static_cast<size_t>(b) * static_cast<size_t>(hidden);
    const float g = qwen4::to_f32(gate_up[in_off + i]);
    const float u = qwen4::to_f32(gate_up[in_off + hidden + i]);
    out[out_off + i] = qwen4::from_f32<T>(qwen4::silu_f32(g) * u);
}

template <typename T>
__global__ void stt_pack_out_kernel(
    const T* __restrict__ logits,
    const T* __restrict__ extra2,
    float* __restrict__ out_pair,
    int vocab,
    int extra_dim
) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];

    float best_v = -INFINITY;
    uint32_t best_i = 0xffffffffu;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = qwen4::to_f32(logits[i]);
        const uint32_t idx = static_cast<uint32_t>(i);
        if (stt_is_better_argmax(v, idx, best_v, best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float ov = s_val[threadIdx.x + stride];
            const uint32_t oi = s_idx[threadIdx.x + stride];
            if (stt_is_better_argmax(ov, oi, s_val[threadIdx.x], s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = ov;
                s_idx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const uint32_t winner = (s_idx[0] == 0xffffffffu) ? 0u : s_idx[0];
        out_pair[0] = __uint_as_float(winner);

        float max_e = -INFINITY;
        for (int j = 0; j < extra_dim; ++j) {
            const float v = qwen4::to_f32(extra2[j]);
            if (!isnan(v)) {
                max_e = fmaxf(max_e, v);
            }
        }
        float sum_e = 0.0f;
        float e0 = 0.0f;
        if (isfinite(max_e)) {
            for (int j = 0; j < extra_dim; ++j) {
                const float v = qwen4::to_f32(extra2[j]);
                const float ex = isnan(v) ? 0.0f : expf(v - max_e);
                if (j == 0) e0 = ex;
                sum_e += ex;
            }
        }
        out_pair[1] = (isfinite(max_e) && sum_e > 0.0f) ? (e0 / sum_e) : 0.0f;
    }
}

// ---------------------------------------------------------------- Fused Mimi Kernels (F32, B = 1..8)

// Assembles [B, C, in_len] from per-lane prev_in (or zero/replicate left pad) + xs,
// and saves the [offset .. offset + rem] tail into per-lane ping-pong prev_out (zero aliasing).
__global__ void stt_conv_batch_cat_and_save_f32_kernel(
    SttConvBatchArgs args,
    const float* __restrict__ xs,
    float* __restrict__ in_buf,
    int batch_b,
    int channels,
    int prev_len,
    int xs_len,
    int offset,
    int rem
) {
    const int in_len = prev_len + xs_len;
    const int total_per_b = channels * in_len;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= batch_b || idx >= total_per_b) return;

    const int c = idx / in_len;
    const int t = idx - c * in_len;
    const float* xs_bc = xs + (static_cast<size_t>(b) * static_cast<size_t>(channels) + static_cast<size_t>(c)) *
                                  static_cast<size_t>(xs_len);

    float val;
    if (t < prev_len) {
        const uint32_t mode = args.pad_modes[b];
        if (mode == 0u) {
            const float* prev_in = reinterpret_cast<const float*>(args.prev_in_ptrs[b]);
            val = prev_in[static_cast<size_t>(c) * static_cast<size_t>(prev_len) + static_cast<size_t>(t)];
        } else if (mode == 2u) {
            val = xs_bc[0];
        } else {
            val = 0.0f;
        }
    } else {
        val = xs_bc[t - prev_len];
    }

    in_buf[static_cast<size_t>(b) * static_cast<size_t>(total_per_b) + static_cast<size_t>(idx)] = val;

    if (t >= offset && t < offset + rem) {
        float* prev_out = reinterpret_cast<float*>(args.prev_out_ptrs[b]);
        prev_out[static_cast<size_t>(c) * static_cast<size_t>(rem) + static_cast<size_t>(t - offset)] = val;
    }
}

// Fused conv post-op: out[b, c, t] = act(conv[b, c, t] + bias[c]) + residual[b, c, t] (bias/elu/residual optional).
__global__ void stt_mimi_bias_act_f32_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int batch_b,
    int channels,
    int length,
    int apply_elu
) {
    const size_t total = static_cast<size_t>(batch_b) * static_cast<size_t>(channels) * static_cast<size_t>(length);
    const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
    if (idx >= total) return;

    const size_t c = (idx / static_cast<size_t>(length)) % static_cast<size_t>(channels);
    float v = conv_out[idx];
    if (bias != nullptr) v += bias[c];
    if (apply_elu != 0) v = elu_1_f32(v);
    if (residual != nullptr) v += residual[idx];
    out[idx] = v;
}

// Fused Mimi TF QKV split + FP32 interleaved RoPE + per-lane ring KV cache write.
// qkv: [B * T, 3 * heads * head_dim]
// q_out: [B, heads, T, head_dim]
// k_ptrs[b], v_ptrs[b]: [heads, context, head_dim]
__global__ void stt_mimi_qkv_rope_ring_t2_f32_kernel(
    SttMimiRingArgs args,
    const float* __restrict__ qkv,
    const float* __restrict__ inv_freq,
    float* __restrict__ q_out,
    int batch_b,
    int t_len,
    int heads,
    int context,
    int head_dim
) {
    const int h = blockIdx.x;
    const int ti = blockIdx.y;
    const int b = blockIdx.z;
    const int i = threadIdx.x;
    const int half = head_dim >> 1;
    if (b >= batch_b || ti >= t_len || h >= heads || i >= half) return;

    const uint32_t pos = args.start_pos[b] + static_cast<uint32_t>(ti);
    const int slot = (args.start_offset[b] + ti) % context;
    const float angle = static_cast<float>(pos) * inv_freq[i];
    float s, c;
    sincosf(angle, &s, &c);

    const size_t d_model = static_cast<size_t>(heads) * static_cast<size_t>(head_dim);
    const size_t row_base = (static_cast<size_t>(b) * static_cast<size_t>(t_len) + static_cast<size_t>(ti)) * (3 * d_model);
    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim) + static_cast<size_t>(2 * i);

    const float q0 = qkv[row_base + h_off];
    const float q1 = qkv[row_base + h_off + 1];
    const size_t q_dst =
        ((static_cast<size_t>(b) * static_cast<size_t>(heads) + static_cast<size_t>(h)) * static_cast<size_t>(t_len) +
         static_cast<size_t>(ti)) *
            static_cast<size_t>(head_dim) +
        static_cast<size_t>(2 * i);
    q_out[q_dst] = q0 * c - q1 * s;
    q_out[q_dst + 1] = q0 * s + q1 * c;

    const float k0 = qkv[row_base + d_model + h_off];
    const float k1 = qkv[row_base + d_model + h_off + 1];
    const size_t kv_off =
        (static_cast<size_t>(h) * static_cast<size_t>(context) + static_cast<size_t>(slot)) *
            static_cast<size_t>(head_dim) +
        static_cast<size_t>(2 * i);

    float* k_cache = reinterpret_cast<float*>(args.k_ptrs[b]);
    float* v_cache = reinterpret_cast<float*>(args.v_ptrs[b]);
    k_cache[kv_off] = k0 * c - k1 * s;
    k_cache[kv_off + 1] = k0 * s + k1 * c;

    v_cache[kv_off] = qkv[row_base + 2 * d_model + h_off];
    v_cache[kv_off + 1] = qkv[row_base + 2 * d_model + h_off + 1];
}

// Fused Mimi TF ring-buffer causal attention with inline causal mask (zero CPU mask / H2D copy).
// q: [B, heads, T, head_dim]
// out: [B * T, heads * head_dim] (already transposed back to token-major for out_proj!)
// Block: 256 threads (8 warps). Dynamic SMEM: (9 * head_dim + context) * sizeof(float).
__global__ void stt_mimi_attn_ring_t2_f32_kernel(
    SttMimiRingArgs args,
    const float* __restrict__ q,
    float* __restrict__ out,
    int batch_b,
    int t_len,
    int heads,
    int context,
    int head_dim,
    float scale
) {
    const int h = blockIdx.x;
    const int j = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= batch_b || j >= t_len || h >= heads) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_v_part = s_q + head_dim;
    float* s_scores = s_v_part + 8 * head_dim;

    const size_t q_base =
        ((static_cast<size_t>(b) * static_cast<size_t>(heads) + static_cast<size_t>(h)) * static_cast<size_t>(t_len) +
         static_cast<size_t>(j)) *
        static_cast<size_t>(head_dim);
    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d] = q[q_base + d];
    }
    __syncthreads();

    const int64_t start_pos = static_cast<int64_t>(args.start_pos[b]);
    const int64_t start_off = static_cast<int64_t>(args.start_offset[b]);
    const int64_t t64 = static_cast<int64_t>(t_len);
    const int64_t ctx64 = static_cast<int64_t>(context);
    const int64_t upd_offset = (start_off + t64) % ctx64;
    const int64_t cache_out_len64 = (start_pos + t64 < ctx64) ? (start_pos + t64) : ctx64;
    const int cache_out_len = static_cast<int>(cache_out_len64);
    const int64_t t_pos = start_pos + static_cast<int64_t>(j);

    const float* k_head = reinterpret_cast<const float*>(args.k_ptrs[b]) +
                          static_cast<size_t>(h) * static_cast<size_t>(context) * static_cast<size_t>(head_dim);
    const float* v_head = reinterpret_cast<const float*>(args.v_ptrs[b]) +
                          static_cast<size_t>(h) * static_cast<size_t>(context) * static_cast<size_t>(head_dim);

    const bool fast_d64 = (head_dim == 64) && ((reinterpret_cast<uintptr_t>(k_head) & 7u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(v_head) & 7u) == 0u);

    // Pass 1: scores + inline causal mask + warp max.
    float local_max = -INFINITY;
    if (fast_d64) {
        const float q0 = s_q[2 * lane];
        const float q1 = s_q[2 * lane + 1];
        for (int i = warp; i < cache_out_len; i += 8) {
            const int64_t pos_cache = start_pos + t64 + static_cast<int64_t>(i) - upd_offset;
            const int64_t k_pos = (static_cast<int64_t>(i) < upd_offset) ? pos_cache : (pos_cache - ctx64);
            const bool valid = (k_pos <= t_pos) && (t_pos <= k_pos + ctx64);
            if (!valid) {
                if (lane == 0) s_scores[i] = -INFINITY;
                continue;
            }
            const float2 kv = __ldg(reinterpret_cast<const float2*>(k_head + static_cast<size_t>(i) * 64u) + lane);
            float dot = fmaf(q0, kv.x, q1 * kv.y);
            dot = qwen4::warp_reduce_sum(dot);
            if (lane == 0) {
                const float sc = dot * scale;
                s_scores[i] = sc;
                local_max = fmaxf(local_max, sc);
            }
        }
    } else {
        for (int i = warp; i < cache_out_len; i += 8) {
            const int64_t pos_cache = start_pos + t64 + static_cast<int64_t>(i) - upd_offset;
            const int64_t k_pos = (static_cast<int64_t>(i) < upd_offset) ? pos_cache : (pos_cache - ctx64);
            const bool valid = (k_pos <= t_pos) && (t_pos <= k_pos + ctx64);
            if (!valid) {
                if (lane == 0) s_scores[i] = -INFINITY;
                continue;
            }
            const float* k_row = k_head + static_cast<size_t>(i) * static_cast<size_t>(head_dim);
            float dot = 0.0f;
            for (int d = lane; d < head_dim; d += 32) {
                dot = fmaf(s_q[d], k_row[d], dot);
            }
            dot = qwen4::warp_reduce_sum(dot);
            if (lane == 0) {
                const float sc = dot * scale;
                s_scores[i] = sc;
                local_max = fmaxf(local_max, sc);
            }
        }
    }
    const float max_s = qwen4::block_reduce_max(local_max);

    // Pass 2: exp + sum.
    float local_sum = 0.0f;
    for (int i = tid; i < cache_out_len; i += blockDim.x) {
        const float sc = s_scores[i];
        const float w = (isfinite(max_s) && sc > -INFINITY) ? expf(sc - max_s) : 0.0f;
        s_scores[i] = w;
        local_sum += w;
    }
    const float sum_w = qwen4::block_reduce_sum(local_sum);
    const float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;

    // Pass 3: weighted sum over V.
    float* out_row =
        out +
        ((static_cast<size_t>(b) * static_cast<size_t>(t_len) + static_cast<size_t>(j)) * static_cast<size_t>(heads) +
         static_cast<size_t>(h)) *
            static_cast<size_t>(head_dim);

    if (fast_d64) {
        float a0 = 0.0f;
        float a1 = 0.0f;
        for (int i = warp; i < cache_out_len; i += 8) {
            const float w = s_scores[i] * inv_sum;
            if (w == 0.0f) continue;
            const float2 vv = __ldg(reinterpret_cast<const float2*>(v_head + static_cast<size_t>(i) * 64u) + lane);
            a0 = fmaf(w, vv.x, a0);
            a1 = fmaf(w, vv.y, a1);
        }
        s_v_part[warp * 64 + 2 * lane] = a0;
        s_v_part[warp * 64 + 2 * lane + 1] = a1;
        __syncthreads();
        if (tid < 64) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_v_part[w * 64 + tid];
            out_row[tid] = sum;
        }
    } else {
        for (int d_base = 0; d_base < head_dim; d_base += 32) {
            const int d = d_base + lane;
            float acc = 0.0f;
            if (d < head_dim) {
                for (int i = warp; i < cache_out_len; i += 8) {
                    const float w = s_scores[i] * inv_sum;
                    if (w != 0.0f) {
                        acc = fmaf(w, v_head[static_cast<size_t>(i) * static_cast<size_t>(head_dim) + d], acc);
                    }
                }
                s_v_part[warp * head_dim + d] = acc;
            }
        }
        __syncthreads();
        for (int d = tid; d < head_dim; d += blockDim.x) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_v_part[w * head_dim + d];
            out_row[d] = sum;
        }
    }
}

__global__ void stt_mimi_gelu_erf_inplace_f32_kernel(float* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = gelu_erf_f32(x[i]);
}

__global__ void stt_mimi_gelu_ls_add_f32_kernel(
    const float* __restrict__ xs,
    const float* __restrict__ y,
    const float* __restrict__ ls,
    float* __restrict__ out,
    int rows,
    int d_model,
    int apply_gelu
) {
    const int total = rows * d_model;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = idx % d_model;
    float v = y[idx];
    if (apply_gelu != 0) v = gelu_erf_f32(v);
    out[idx] = fmaf(v, ls[d], xs[idx]);
}

// Fuses xs_out = xs + y * ls AND h_out = layernorm(xs_out, ln_w, ln_b, eps) in 1 kernel.
__global__ void stt_mimi_ls_add_layernorm_f32_kernel(
    const float* __restrict__ xs,
    const float* __restrict__ y,
    const float* __restrict__ ls,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ xs_out,
    float* __restrict__ h_out,
    int d_model,
    float eps
) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    const size_t n = static_cast<size_t>(d_model);
    const size_t base = row * n;

    float sum = 0.0f;
    for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
        const float v = fmaf(y[base + j], ls[j], xs[base + j]);
        xs_out[base + j] = v;
        sum += v;
    }
    const float mean = qwen4::block_reduce_sum(sum) / static_cast<float>(d_model);

    float sum_sq = 0.0f;
    for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
        const float diff = xs_out[base + j] - mean;
        sum_sq = fmaf(diff, diff, sum_sq);
    }
    const float inv = 1.0f / sqrtf(qwen4::block_reduce_sum(sum_sq) / static_cast<float>(d_model) + eps);

    for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
        h_out[base + j] = fmaf((xs_out[base + j] - mean) * inv, ln_w[j], ln_b[j]);
    }
}

// 1-kernel persistent 32-stage RVQ encoder (replaces 163 serial Candle ops -> 1 launch!).
// Supports arbitrary N = B * T (1 block per item, 1024 threads = 32 warps).
// Exact L2 argmin matching mimi.rs: score(c) = c2[q, c] - dot(residual, emb[q, c, :]).
__global__ void stt_rvq32_encode_f32_kernel(
    const float* __restrict__ first_in,
    const float* __restrict__ rest_in,
    const float* __restrict__ embeddings,
    const float* __restrict__ c2,
    uint32_t* __restrict__ codes_out,
    int n_items,
    int n_q,
    int cb_size,
    int dim
) {
    const int item = blockIdx.x;
    if (item >= n_items) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* s_vec = reinterpret_cast<float*>(smem_raw);
    __shared__ float s_warp_val[32];
    __shared__ uint32_t s_warp_idx[32];
    __shared__ uint32_t s_winner;

    // Load stage-0 vector (`first_in[item]`) into SMEM.
    const float* first_row = first_in + static_cast<size_t>(item) * static_cast<size_t>(dim);
    for (int d = tid; d < dim; d += blockDim.x) {
        s_vec[d] = first_row[d];
    }
    __syncthreads();

    const bool vec4_ok = ((dim & 3) == 0) && ((reinterpret_cast<uintptr_t>(embeddings) & 15u) == 0u);
    const int dim4 = dim >> 2;
    const size_t cb_stride = static_cast<size_t>(cb_size) * static_cast<size_t>(dim);

    for (int q = 0; q < n_q; ++q) {
        const float* emb_q = embeddings + static_cast<size_t>(q) * cb_stride;
        const float* c2_q = c2 + static_cast<size_t>(q) * static_cast<size_t>(cb_size);

        float best_v = INFINITY;
        uint32_t best_i = 0xffffffffu;

        if (vec4_ok) {
            const float4* s4 = reinterpret_cast<const float4*>(s_vec);
            for (int c = warp; c < cb_size; c += nwarps) {
                const float4* e4 = reinterpret_cast<const float4*>(emb_q + static_cast<size_t>(c) * static_cast<size_t>(dim));
                float dot = 0.0f;
                for (int j = lane; j < dim4; j += 32) {
                    const float4 sv = s4[j];
                    const float4 ev = __ldg(e4 + j);
                    dot = fmaf(sv.x, ev.x, dot);
                    dot = fmaf(sv.y, ev.y, dot);
                    dot = fmaf(sv.z, ev.z, dot);
                    dot = fmaf(sv.w, ev.w, dot);
                }
                dot = qwen4::warp_reduce_sum(dot);
                if (lane == 0) {
                    const float score = c2_q[c] - dot;
                    const uint32_t idx = static_cast<uint32_t>(c);
                    if (stt_is_better_argmin(score, idx, best_v, best_i)) {
                        best_v = score;
                        best_i = idx;
                    }
                }
            }
        } else {
            for (int c = warp; c < cb_size; c += nwarps) {
                const float* e_row = emb_q + static_cast<size_t>(c) * static_cast<size_t>(dim);
                float dot = 0.0f;
                for (int j = lane; j < dim; j += 32) {
                    dot = fmaf(s_vec[j], e_row[j], dot);
                }
                dot = qwen4::warp_reduce_sum(dot);
                if (lane == 0) {
                    const float score = c2_q[c] - dot;
                    const uint32_t idx = static_cast<uint32_t>(c);
                    if (stt_is_better_argmin(score, idx, best_v, best_i)) {
                        best_v = score;
                        best_i = idx;
                    }
                }
            }
        }

        if (lane == 0) {
            s_warp_val[warp] = best_v;
            s_warp_idx[warp] = best_i;
        }
        __syncthreads();

        if (warp == 0) {
            float wv = (lane < nwarps) ? s_warp_val[lane] : INFINITY;
            uint32_t wi = (lane < nwarps) ? s_warp_idx[lane] : 0xffffffffu;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wv, offset);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, wi, offset);
                if (stt_is_better_argmin(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                const uint32_t win = (wi == 0xffffffffu) ? 0u : wi;
                s_winner = win;
                codes_out[static_cast<size_t>(item) * static_cast<size_t>(n_q) + static_cast<size_t>(q)] = win;
            }
        }
        __syncthreads();

        if (q == 0) {
            if (n_q > 1) {
                const float* rest_row = rest_in + static_cast<size_t>(item) * static_cast<size_t>(dim);
                for (int d = tid; d < dim; d += blockDim.x) {
                    s_vec[d] = rest_row[d];
                }
                __syncthreads();
            }
        } else if (q + 1 < n_q) {
            const float* win_emb = emb_q + static_cast<size_t>(s_winner) * static_cast<size_t>(dim);
            for (int d = tid; d < dim; d += blockDim.x) {
                s_vec[d] -= win_emb[d];
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------- Graph-Capturable Batched STT LM Kernels (B = 1..8)

template <typename T>
__global__ void stt_lm_embed_sum_graph_kernel(
    const SttLmStepParams* __restrict__ params,
    const uint32_t* __restrict__ dev_text_tok,
    const T* __restrict__ text_emb,
    const T* __restrict__ audio_emb,
    T* __restrict__ out,
    int batch_b,
    int text_vocab,
    int n_q,
    int audio_vocab,
    int d_model
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= batch_b || d >= d_model) return;

    T* out_row = out + static_cast<size_t>(b) * static_cast<size_t>(d_model);
    if ((params->valid_mask & (1u << b)) == 0u) {
        out_row[d] = qwen4::from_f32<T>(0.0f);
        return;
    }

    const uint32_t tok = (params->use_dev_text_tok != 0u) ? dev_text_tok[b] : params->text_tok[b];
    float acc = 0.0f;
    if (tok < static_cast<uint32_t>(text_vocab)) {
        acc = qwen4::to_f32(text_emb[static_cast<size_t>(tok) * static_cast<size_t>(d_model) + d]);
    }
    const uint32_t* codes = reinterpret_cast<const uint32_t*>(params->codes_ptrs[b]);
    if (codes != nullptr) {
        for (int q = 0; q < n_q; ++q) {
            const uint32_t code = codes[q];
            if (code < static_cast<uint32_t>(audio_vocab)) {
                const size_t row = static_cast<size_t>(q) * static_cast<size_t>(audio_vocab) + static_cast<size_t>(code);
                acc += qwen4::to_f32(audio_emb[row * static_cast<size_t>(d_model) + d]);
            }
        }
    }
    out_row[d] = qwen4::from_f32<T>(acc);
}

template <typename T>
__global__ void stt_lm_qkv_rope_ring_graph_kernel(
    const SttLmStepParams* __restrict__ params,
    const T* __restrict__ qkv,
    const float* __restrict__ inv_freq,
    T* __restrict__ q_out,
    int layer_idx,
    int batch_b,
    int heads,
    int context,
    int head_dim
) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int i = threadIdx.x;
    const int half = head_dim >> 1;
    if (b >= batch_b || h >= heads || i >= half) return;
    if ((params->valid_mask & (1u << b)) == 0u) return;

    const uint32_t pos = params->pos[b];
    const int slot = params->slot[b];
    const float angle = static_cast<float>(pos) * inv_freq[i];
    float s, c;
    sincosf(angle, &s, &c);

    const size_t d_model = static_cast<size_t>(heads) * static_cast<size_t>(head_dim);
    const size_t qkv_base = static_cast<size_t>(b) * (3 * d_model);
    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim) + static_cast<size_t>(2 * i);

    const float q0 = qwen4::to_f32(qkv[qkv_base + h_off]);
    const float q1 = qwen4::to_f32(qkv[qkv_base + h_off + 1]);
    const size_t q_dst = static_cast<size_t>(b) * d_model + h_off;
    q_out[q_dst] = qwen4::from_f32<T>(q0 * c - q1 * s);
    q_out[q_dst + 1] = qwen4::from_f32<T>(q0 * s + q1 * c);

    const float k0 = qwen4::to_f32(qkv[qkv_base + d_model + h_off]);
    const float k1 = qwen4::to_f32(qkv[qkv_base + d_model + h_off + 1]);
    const size_t layer_stride = static_cast<size_t>(heads) * static_cast<size_t>(context) * static_cast<size_t>(head_dim);
    const size_t kv_off =
        static_cast<size_t>(layer_idx) * layer_stride +
        (static_cast<size_t>(h) * static_cast<size_t>(context) + static_cast<size_t>(slot)) *
            static_cast<size_t>(head_dim) +
        static_cast<size_t>(2 * i);

    T* k_cache = reinterpret_cast<T*>(params->k_cache_base[b]);
    T* v_cache = reinterpret_cast<T*>(params->v_cache_base[b]);
    k_cache[kv_off] = qwen4::from_f32<T>(k0 * c - k1 * s);
    k_cache[kv_off + 1] = qwen4::from_f32<T>(k0 * s + k1 * c);

    v_cache[kv_off] = qkv[qkv_base + 2 * d_model + h_off];
    v_cache[kv_off + 1] = qkv[qkv_base + 2 * d_model + h_off + 1];
}

// Fused ring-buffer attention for SttLm (T = 1, B = 1..8, graph-capturable).
// Reads (seq_len_after, k_cache_base, v_cache_base) from device params.
// Block: 256 threads (8 warps). Dynamic SMEM: (9 * head_dim + context) * sizeof(float).
template <typename T>
__global__ void stt_lm_attn_ring_kernel(
    const SttLmStepParams* __restrict__ params,
    const T* __restrict__ q,
    T* __restrict__ out,
    int layer_idx,
    int batch_b,
    int heads,
    int context,
    int head_dim,
    float scale
) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= batch_b || h >= heads) return;
    if ((params->valid_mask & (1u << b)) == 0u) return;

    const int seq_len = params->seq_len_after[b];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t d_model = static_cast<size_t>(heads) * static_cast<size_t>(head_dim);
    const size_t q_off = static_cast<size_t>(b) * d_model + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    T* out_row = out + q_off;

    if (seq_len <= 0) {
        for (int d = tid; d < head_dim; d += blockDim.x) out_row[d] = qwen4::from_f32<T>(0.0f);
        return;
    }

    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_v_part = s_q + head_dim;
    float* s_scores = s_v_part + 8 * head_dim;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d] = qwen4::to_f32(q[q_off + d]);
    }
    __syncthreads();

    const size_t layer_stride = static_cast<size_t>(heads) * static_cast<size_t>(context) * static_cast<size_t>(head_dim);
    const size_t head_off = static_cast<size_t>(layer_idx) * layer_stride +
                            static_cast<size_t>(h) * static_cast<size_t>(context) * static_cast<size_t>(head_dim);
    const T* k_head = reinterpret_cast<const T*>(params->k_cache_base[b]) + head_off;
    const T* v_head = reinterpret_cast<const T*>(params->v_cache_base[b]) + head_off;

    float local_max = -INFINITY;
    if constexpr (sizeof(T) == 2) {
        const bool fast_d128 = (head_dim == 128) && ((reinterpret_cast<uintptr_t>(k_head) & 7u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(v_head) & 7u) == 0u);
        if (fast_d128) {
            const float q0 = s_q[4 * lane + 0];
            const float q1 = s_q[4 * lane + 1];
            const float q2 = s_q[4 * lane + 2];
            const float q3 = s_q[4 * lane + 3];
            for (int i = warp; i < seq_len; i += 8) {
                const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_head + static_cast<size_t>(i) * 128u) + lane);
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
                const float2 kf0 = __bfloat1622float2(k2[0]);
                const float2 kf1 = __bfloat1622float2(k2[1]);
                float dot = fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y)));
                dot = qwen4::warp_reduce_sum(dot);
                if (lane == 0) {
                    const float sc = dot * scale;
                    s_scores[i] = sc;
                    local_max = fmaxf(local_max, sc);
                }
            }
            const float max_s = qwen4::block_reduce_max(local_max);
            float local_sum = 0.0f;
            for (int i = tid; i < seq_len; i += blockDim.x) {
                const float w = isfinite(max_s) ? expf(s_scores[i] - max_s) : 0.0f;
                s_scores[i] = w;
                local_sum += w;
            }
            const float sum_w = qwen4::block_reduce_sum(local_sum);
            const float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int i = warp; i < seq_len; i += 8) {
                const float w = s_scores[i] * inv_sum;
                const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_head + static_cast<size_t>(i) * 128u) + lane);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
                const float2 vf0 = __bfloat1622float2(v2[0]);
                const float2 vf1 = __bfloat1622float2(v2[1]);
                a0 = fmaf(w, vf0.x, a0);
                a1 = fmaf(w, vf0.y, a1);
                a2 = fmaf(w, vf1.x, a2);
                a3 = fmaf(w, vf1.y, a3);
            }
            float* vp = s_v_part + warp * 128 + 4 * lane;
            vp[0] = a0;
            vp[1] = a1;
            vp[2] = a2;
            vp[3] = a3;
            __syncthreads();
            if (tid < 128) {
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) sum += s_v_part[w * 128 + tid];
                out_row[tid] = qwen4::from_f32<T>(sum);
            }
            return;
        }
    }

    // Generic fallback for F32 or arbitrary head_dim.
    for (int i = warp; i < seq_len; i += 8) {
        const T* k_row = k_head + static_cast<size_t>(i) * static_cast<size_t>(head_dim);
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot = fmaf(s_q[d], qwen4::to_f32(k_row[d]), dot);
        }
        dot = qwen4::warp_reduce_sum(dot);
        if (lane == 0) {
            const float sc = dot * scale;
            s_scores[i] = sc;
            local_max = fmaxf(local_max, sc);
        }
    }
    const float max_s = qwen4::block_reduce_max(local_max);

    float local_sum = 0.0f;
    for (int i = tid; i < seq_len; i += blockDim.x) {
        const float w = isfinite(max_s) ? expf(s_scores[i] - max_s) : 0.0f;
        s_scores[i] = w;
        local_sum += w;
    }
    const float sum_w = qwen4::block_reduce_sum(local_sum);
    const float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;

    for (int d_base = 0; d_base < head_dim; d_base += 32) {
        const int d = d_base + lane;
        if (d < head_dim) {
            float acc = 0.0f;
            for (int i = warp; i < seq_len; i += 8) {
                const float w = s_scores[i] * inv_sum;
                acc = fmaf(w, qwen4::to_f32(v_head[static_cast<size_t>(i) * static_cast<size_t>(head_dim) + d]), acc);
            }
            s_v_part[warp * head_dim + d] = acc;
        }
    }
    __syncthreads();
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_v_part[w * head_dim + d];
        out_row[d] = qwen4::from_f32<T>(sum);
    }
}

// Batched pack_out for SttLmCudaGraph: writes dev_text_tok[b] AND out_pairs[(out_step_idx * batch_b + b) * 2 .. +2].
template <typename T>
__global__ void stt_lm_pack_out_graph_kernel(
    const SttLmStepParams* __restrict__ params,
    const T* __restrict__ logits,
    const T* __restrict__ extra2,
    uint32_t* __restrict__ dev_text_tok,
    float* __restrict__ out_pairs,
    int batch_b,
    int vocab,
    int extra_dim
) {
    const int b = blockIdx.x;
    if (b >= batch_b) return;
    if ((params->valid_mask & (1u << b)) == 0u) return;

    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];

    const T* row_logits = logits + static_cast<size_t>(b) * static_cast<size_t>(vocab);
    const T* row_extra2 = extra2 + static_cast<size_t>(b) * static_cast<size_t>(extra_dim);

    float best_v = -INFINITY;
    uint32_t best_i = 0xffffffffu;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = qwen4::to_f32(row_logits[i]);
        const uint32_t idx = static_cast<uint32_t>(i);
        if (stt_is_better_argmax(v, idx, best_v, best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float ov = s_val[threadIdx.x + stride];
            const uint32_t oi = s_idx[threadIdx.x + stride];
            if (stt_is_better_argmax(ov, oi, s_val[threadIdx.x], s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = ov;
                s_idx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const uint32_t winner = (s_idx[0] == 0xffffffffu) ? 0u : s_idx[0];
        dev_text_tok[b] = winner;

        float max_e = -INFINITY;
        for (int j = 0; j < extra_dim; ++j) {
            const float v = qwen4::to_f32(row_extra2[j]);
            if (!isnan(v)) max_e = fmaxf(max_e, v);
        }
        float sum_e = 0.0f;
        float e0 = 0.0f;
        if (isfinite(max_e)) {
            for (int j = 0; j < extra_dim; ++j) {
                const float v = qwen4::to_f32(row_extra2[j]);
                const float ex = isnan(v) ? 0.0f : expf(v - max_e);
                if (j == 0) e0 = ex;
                sum_e += ex;
            }
        }
        const float prob = (isfinite(max_e) && sum_e > 0.0f) ? (e0 / sum_e) : 0.0f;
        const size_t out_off = (static_cast<size_t>(params->out_step_idx) * static_cast<size_t>(batch_b) +
                                static_cast<size_t>(b)) *
                               2u;
        out_pairs[out_off] = __uint_as_float(winner);
        out_pairs[out_off + 1u] = prob;
    }
}

// Advances SttLmStepParams in-place on device at the end of a graph step so multi-step silence
// flushes can replay the exact same CUDA Graph back-to-back with 0 H2D copies and 1 D2H readback.
__global__ void stt_lm_advance_params_kernel(SttLmStepParams* params, int batch_b, int context) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const uint32_t step_idx = params->out_step_idx;
    params->use_dev_text_tok = 1u;
    for (int b = 0; b < batch_b; ++b) {
        if ((params->valid_mask & (1u << b)) == 0u) continue;
        const uint32_t next_pos = params->pos[b] + 1u;
        params->pos[b] = next_pos;
        params->slot[b] = (params->slot[b] + 1) % context;
        const int next_len = static_cast<int>(next_pos + 1u);
        params->seq_len_after[b] = (next_len < context) ? next_len : context;
        if (params->next_codes_base[b] != 0u) {
            params->codes_ptrs[b] =
                params->next_codes_base[b] + static_cast<uint64_t>(step_idx) * static_cast<uint64_t>(params->codes_stride_bytes);
        }
    }
    params->out_step_idx = step_idx + 1u;
}

// ---------------------------------------------------------------- Launch Wrappers

template <typename T>
int launch_embed_sum(
    const T* text_emb, const T* audio_emb, const uint32_t* codes, T* out,
    uint32_t text_tok, int n_q, int audio_vocab, int d_model, cudaStream_t stream
) {
    const int threads = 256;
    const int blocks = (d_model + threads - 1) / threads;
    stt_embed_sum_kernel<T><<<blocks, threads, 0, stream>>>(
        text_emb, audio_emb, codes, out, text_tok, n_q, audio_vocab, d_model
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_qkv_rope_ring(
    const T* qkv, const float* inv_freq, T* q_out, T* k_cache, T* v_cache,
    uint32_t pos, int slot, int heads, int context, int head_dim, cudaStream_t stream
) {
    const int threads = head_dim >> 1;
    stt_qkv_rope_ring_kernel<T><<<heads, threads, 0, stream>>>(
        qkv, inv_freq, q_out, k_cache, v_cache, pos, slot, heads, context, head_dim
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_silu_mul(const T* gate_up, T* out, int hidden, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = (hidden + threads - 1) / threads;
    stt_silu_mul_kernel<T><<<blocks, threads, 0, stream>>>(gate_up, out, hidden);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_silu_mul_batch(const T* gate_up, T* out, int batch_b, int hidden, cudaStream_t stream) {
    const int threads = 256;
    const dim3 grid((hidden + threads - 1) / threads, batch_b);
    stt_silu_mul_batch_kernel<T><<<grid, threads, 0, stream>>>(gate_up, out, batch_b, hidden);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_pack_out(const T* logits, const T* extra2, float* out_pair, int vocab, int extra_dim, cudaStream_t stream) {
    stt_pack_out_kernel<T><<<1, 256, 0, stream>>>(logits, extra2, out_pair, vocab, extra_dim);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_lm_embed_sum_graph(
    const void* params, const uint32_t* dev_text_tok, const T* text_emb, const T* audio_emb, T* out,
    int batch_b, int text_vocab, int n_q, int audio_vocab, int d_model, cudaStream_t stream
) {
    const int threads = 256;
    const dim3 grid((d_model + threads - 1) / threads, batch_b);
    stt_lm_embed_sum_graph_kernel<T><<<grid, threads, 0, stream>>>(
        reinterpret_cast<const SttLmStepParams*>(params), dev_text_tok, text_emb, audio_emb, out,
        batch_b, text_vocab, n_q, audio_vocab, d_model
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_lm_qkv_rope_ring_graph(
    const void* params, const T* qkv, const float* inv_freq, T* q_out,
    int layer_idx, int batch_b, int heads, int context, int head_dim, cudaStream_t stream
) {
    const dim3 grid(heads, batch_b);
    const int threads = head_dim >> 1;
    stt_lm_qkv_rope_ring_graph_kernel<T><<<grid, threads, 0, stream>>>(
        reinterpret_cast<const SttLmStepParams*>(params), qkv, inv_freq, q_out,
        layer_idx, batch_b, heads, context, head_dim
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_lm_attn_ring(
    const void* params, const T* q, T* out,
    int layer_idx, int batch_b, int heads, int context, int head_dim, float scale, cudaStream_t stream
) {
    const dim3 grid(heads, batch_b);
    const size_t smem = static_cast<size_t>(9 * head_dim + context) * sizeof(float);
    stt_lm_attn_ring_kernel<T><<<grid, 256, smem, stream>>>(
        reinterpret_cast<const SttLmStepParams*>(params), q, out,
        layer_idx, batch_b, heads, context, head_dim, scale
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_lm_pack_out_graph(
    const void* params, const T* logits, const T* extra2, uint32_t* dev_text_tok, float* out_pairs,
    int batch_b, int vocab, int extra_dim, cudaStream_t stream
) {
    stt_lm_pack_out_graph_kernel<T><<<batch_b, 256, 0, stream>>>(
        reinterpret_cast<const SttLmStepParams*>(params), logits, extra2, dev_text_tok, out_pairs,
        batch_b, vocab, extra_dim
    );
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

// ---- Legacy single-step STT LM kernels ----

int stt_embed_sum_f32(
    const float* text_emb, const float* audio_emb, const uint32_t* codes, float* out,
    uint32_t text_tok, int n_q, int audio_vocab, int d_model, cudaStream_t stream
) {
    return launch_embed_sum<float>(text_emb, audio_emb, codes, out, text_tok, n_q, audio_vocab, d_model, stream);
}

int stt_embed_sum_bf16(
    const __nv_bfloat16* text_emb, const __nv_bfloat16* audio_emb, const uint32_t* codes, __nv_bfloat16* out,
    uint32_t text_tok, int n_q, int audio_vocab, int d_model, cudaStream_t stream
) {
    return launch_embed_sum<__nv_bfloat16>(text_emb, audio_emb, codes, out, text_tok, n_q, audio_vocab, d_model, stream);
}

int stt_qkv_rope_ring_f32(
    const float* qkv, const float* inv_freq, float* q_out, float* k_cache, float* v_cache,
    uint32_t pos, int slot, int heads, int context, int head_dim, cudaStream_t stream
) {
    return launch_qkv_rope_ring<float>(qkv, inv_freq, q_out, k_cache, v_cache, pos, slot, heads, context, head_dim, stream);
}

int stt_qkv_rope_ring_bf16(
    const __nv_bfloat16* qkv, const float* inv_freq, __nv_bfloat16* q_out, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    uint32_t pos, int slot, int heads, int context, int head_dim, cudaStream_t stream
) {
    return launch_qkv_rope_ring<__nv_bfloat16>(qkv, inv_freq, q_out, k_cache, v_cache, pos, slot, heads, context, head_dim, stream);
}

int stt_silu_mul_f32(const float* gate_up, float* out, int hidden, cudaStream_t stream) {
    return launch_silu_mul<float>(gate_up, out, hidden, stream);
}

int stt_silu_mul_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int hidden, cudaStream_t stream) {
    return launch_silu_mul<__nv_bfloat16>(gate_up, out, hidden, stream);
}

int stt_silu_mul_batch_f32(const float* gate_up, float* out, int batch_b, int hidden, cudaStream_t stream) {
    return launch_silu_mul_batch<float>(gate_up, out, batch_b, hidden, stream);
}

int stt_silu_mul_batch_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int batch_b, int hidden, cudaStream_t stream) {
    return launch_silu_mul_batch<__nv_bfloat16>(gate_up, out, batch_b, hidden, stream);
}

int stt_pack_out_f32(const float* logits, const float* extra2, float* out_pair, int vocab, int extra_dim, cudaStream_t stream) {
    return launch_pack_out<float>(logits, extra2, out_pair, vocab, extra_dim, stream);
}

int stt_pack_out_bf16(const __nv_bfloat16* logits, const __nv_bfloat16* extra2, float* out_pair, int vocab, int extra_dim, cudaStream_t stream) {
    return launch_pack_out<__nv_bfloat16>(logits, extra2, out_pair, vocab, extra_dim, stream);
}

// ---- Fused Mimi F32 kernels (B = 1..8) ----

int stt_conv_batch_cat_and_save_f32(
    const void* args_ptr, const float* xs, float* in_buf,
    int batch_b, int channels, int prev_len, int xs_len, int offset, int rem, cudaStream_t stream
) {
    if (batch_b <= 0 || channels <= 0 || prev_len + xs_len <= 0) return static_cast<int>(cudaSuccess);
    SttConvBatchArgs args = *reinterpret_cast<const SttConvBatchArgs*>(args_ptr);
    const int total_per_b = channels * (prev_len + xs_len);
    const int threads = 256;
    const dim3 grid((total_per_b + threads - 1) / threads, batch_b);
    stt_conv_batch_cat_and_save_f32_kernel<<<grid, threads, 0, stream>>>(
        args, xs, in_buf, batch_b, channels, prev_len, xs_len, offset, rem
    );
    return static_cast<int>(cudaGetLastError());
}

int stt_mimi_bias_act_f32(
    const float* conv_out, const float* bias, const float* residual, float* out,
    int batch_b, int channels, int length, int apply_elu, cudaStream_t stream
) {
    const size_t total = static_cast<size_t>(batch_b) * static_cast<size_t>(channels) * static_cast<size_t>(length);
    if (total == 0) return static_cast<int>(cudaSuccess);
    const int threads = 256;
    const int blocks = static_cast<int>((total + static_cast<size_t>(threads) - 1u) / static_cast<size_t>(threads));
    stt_mimi_bias_act_f32_kernel<<<blocks, threads, 0, stream>>>(
        conv_out, bias, residual, out, batch_b, channels, length, apply_elu
    );
    return static_cast<int>(cudaGetLastError());
}

int stt_mimi_qkv_rope_ring_t2_f32(
    const void* args_ptr, const float* qkv, const float* inv_freq, float* q_out,
    int batch_b, int t_len, int heads, int context, int head_dim, cudaStream_t stream
) {
    if (batch_b <= 0 || t_len <= 0 || heads <= 0 || head_dim <= 0) return static_cast<int>(cudaSuccess);
    SttMimiRingArgs args = *reinterpret_cast<const SttMimiRingArgs*>(args_ptr);
    const dim3 grid(heads, t_len, batch_b);
    const int threads = head_dim >> 1;
    stt_mimi_qkv_rope_ring_t2_f32_kernel<<<grid, threads, 0, stream>>>(
        args, qkv, inv_freq, q_out, batch_b, t_len, heads, context, head_dim
    );
    return static_cast<int>(cudaGetLastError());
}

int stt_mimi_attn_ring_t2_f32(
    const void* args_ptr, const float* q, float* out,
    int batch_b, int t_len, int heads, int context, int head_dim, float scale, cudaStream_t stream
) {
    if (batch_b <= 0 || t_len <= 0 || heads <= 0 || head_dim <= 0) return static_cast<int>(cudaSuccess);
    SttMimiRingArgs args = *reinterpret_cast<const SttMimiRingArgs*>(args_ptr);
    const dim3 grid(heads, t_len, batch_b);
    const size_t smem = static_cast<size_t>(9 * head_dim + context) * sizeof(float);
    stt_mimi_attn_ring_t2_f32_kernel<<<grid, 256, smem, stream>>>(
        args, q, out, batch_b, t_len, heads, context, head_dim, scale
    );
    return static_cast<int>(cudaGetLastError());
}

int stt_mimi_gelu_erf_inplace_f32(float* x, int n, cudaStream_t stream) {
    if (n <= 0) return static_cast<int>(cudaSuccess);
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    stt_mimi_gelu_erf_inplace_f32_kernel<<<blocks, threads, 0, stream>>>(x, n);
    return static_cast<int>(cudaGetLastError());
}

int stt_mimi_gelu_ls_add_f32(
    const float* xs, const float* y, const float* ls, float* out,
    int rows, int d_model, int apply_gelu, cudaStream_t stream
) {
    const int total = rows * d_model;
    if (total <= 0) return static_cast<int>(cudaSuccess);
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    stt_mimi_gelu_ls_add_f32_kernel<<<blocks, threads, 0, stream>>>(xs, y, ls, out, rows, d_model, apply_gelu);
    return static_cast<int>(cudaGetLastError());
}

int stt_mimi_ls_add_layernorm_f32(
    const float* xs, const float* y, const float* ls, const float* ln_w, const float* ln_b,
    float* xs_out, float* h_out, int rows, int d_model, float eps, cudaStream_t stream
) {
    if (rows <= 0 || d_model <= 0) return static_cast<int>(cudaSuccess);
    const int threads = qwen4::pick_threads(d_model);
    stt_mimi_ls_add_layernorm_f32_kernel<<<rows, threads, 0, stream>>>(
        xs, y, ls, ln_w, ln_b, xs_out, h_out, d_model, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int stt_rvq32_encode_f32(
    const float* first_in, const float* rest_in, const float* embeddings, const float* c2,
    uint32_t* codes_out, int n_items, int n_q, int cb_size, int dim, cudaStream_t stream
) {
    if (n_items <= 0 || n_q <= 0 || cb_size <= 0 || dim <= 0) return static_cast<int>(cudaSuccess);
    const size_t smem = static_cast<size_t>(dim) * sizeof(float);
    stt_rvq32_encode_f32_kernel<<<n_items, 1024, smem, stream>>>(
        first_in, rest_in, embeddings, c2, codes_out, n_items, n_q, cb_size, dim
    );
    return static_cast<int>(cudaGetLastError());
}

// ---- Graph-capturable Batched STT LM kernels (B = 1..8) ----

int stt_lm_embed_sum_graph_f32(
    const void* params, const uint32_t* dev_text_tok, const float* text_emb, const float* audio_emb, float* out,
    int batch_b, int text_vocab, int n_q, int audio_vocab, int d_model, cudaStream_t stream
) {
    return launch_lm_embed_sum_graph<float>(
        params, dev_text_tok, text_emb, audio_emb, out, batch_b, text_vocab, n_q, audio_vocab, d_model, stream
    );
}

int stt_lm_embed_sum_graph_bf16(
    const void* params, const uint32_t* dev_text_tok, const __nv_bfloat16* text_emb, const __nv_bfloat16* audio_emb,
    __nv_bfloat16* out, int batch_b, int text_vocab, int n_q, int audio_vocab, int d_model, cudaStream_t stream
) {
    return launch_lm_embed_sum_graph<__nv_bfloat16>(
        params, dev_text_tok, text_emb, audio_emb, out, batch_b, text_vocab, n_q, audio_vocab, d_model, stream
    );
}

int stt_lm_qkv_rope_ring_graph_f32(
    const void* params, const float* qkv, const float* inv_freq, float* q_out,
    int layer_idx, int batch_b, int heads, int context, int head_dim, cudaStream_t stream
) {
    return launch_lm_qkv_rope_ring_graph<float>(
        params, qkv, inv_freq, q_out, layer_idx, batch_b, heads, context, head_dim, stream
    );
}

int stt_lm_qkv_rope_ring_graph_bf16(
    const void* params, const __nv_bfloat16* qkv, const float* inv_freq, __nv_bfloat16* q_out,
    int layer_idx, int batch_b, int heads, int context, int head_dim, cudaStream_t stream
) {
    return launch_lm_qkv_rope_ring_graph<__nv_bfloat16>(
        params, qkv, inv_freq, q_out, layer_idx, batch_b, heads, context, head_dim, stream
    );
}

int stt_lm_attn_ring_f32(
    const void* params, const float* q, float* out,
    int layer_idx, int batch_b, int heads, int context, int head_dim, float scale, cudaStream_t stream
) {
    return launch_lm_attn_ring<float>(params, q, out, layer_idx, batch_b, heads, context, head_dim, scale, stream);
}

int stt_lm_attn_ring_bf16(
    const void* params, const __nv_bfloat16* q, __nv_bfloat16* out,
    int layer_idx, int batch_b, int heads, int context, int head_dim, float scale, cudaStream_t stream
) {
    return launch_lm_attn_ring<__nv_bfloat16>(params, q, out, layer_idx, batch_b, heads, context, head_dim, scale, stream);
}

int stt_lm_pack_out_graph_f32(
    const void* params, const float* logits, const float* extra2, uint32_t* dev_text_tok, float* out_pairs,
    int batch_b, int vocab, int extra_dim, cudaStream_t stream
) {
    return launch_lm_pack_out_graph<float>(params, logits, extra2, dev_text_tok, out_pairs, batch_b, vocab, extra_dim, stream);
}

int stt_lm_pack_out_graph_bf16(
    const void* params, const __nv_bfloat16* logits, const __nv_bfloat16* extra2, uint32_t* dev_text_tok,
    float* out_pairs, int batch_b, int vocab, int extra_dim, cudaStream_t stream
) {
    return launch_lm_pack_out_graph<__nv_bfloat16>(
        params, logits, extra2, dev_text_tok, out_pairs, batch_b, vocab, extra_dim, stream
    );
}

int stt_lm_advance_params(void* params, int batch_b, int context, cudaStream_t stream) {
    stt_lm_advance_params_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<SttLmStepParams*>(params), batch_b, context
    );
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
