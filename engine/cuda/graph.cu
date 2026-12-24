#include "common.cuh"

#include <cublas_v2.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>

namespace {

constexpr int GRAPH_ATTN_SPLITS = 64;
constexpr int GRAPH_ATTN_TILE_KV = 4;
constexpr int GRAPH_SCORE_BLOCKS = 256;

struct DecodeStepParams {
    uint32_t token_id;
    uint32_t pos[3];
    int32_t past_len;
};

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint32_t graph_float_to_ord_u32(float v) {
    if (isnan(v)) return 0u;
    const float norm = v + 0.0f;
    const uint32_t bits = __float_as_uint(norm);
    const uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ int graph_block_exclusive_scan_256(int flag, int& total_out) {
    __shared__ int s_warp_totals[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    const unsigned mask = __ballot_sync(0xffffffffu, flag != 0);
    const int in_warp_excl = __popc(mask & ((1u << lane) - 1u));
    const int warp_sum = __popc(mask);

    if (lane == 0) s_warp_totals[warp] = warp_sum;
    __syncthreads();

    int warp_offset = 0;
    int total = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) warp_offset += s_warp_totals[w];
        total += s_warp_totals[w];
    }
    __syncthreads();
    total_out = total;
    return warp_offset + in_warp_excl;
}

int graph_next_pow2_clamped(int n) {
    int t = 32;
    while (t < n && t < 256) t <<= 1;
    return t;
}

// ---------------------------------------------------------------- Embed / Replicate + 3D mRoPE (T = 1)

// Replicates either embed_table[d_params->token_id] (when from_table != 0) or x_in (when from_table == 0)
// into h_out[hc_count * hidden], AND computes cos_out[rotary], sin_out[rotary] from d_params->pos[0..3].
// Grid: ceil((hc_count * hidden) / 256), Block: 256.
template <typename T>
__global__ void graph_embed_rope_1tok_kernel(
    const DecodeStepParams* __restrict__ params,
    const T* __restrict__ embed_table,
    const T* __restrict__ x_in,
    const int32_t* __restrict__ inv_axis,
    const float* __restrict__ inv_freq,
    T* __restrict__ h_out,
    T* __restrict__ cos_out,
    T* __restrict__ sin_out,
    int hidden,
    int hc_count,
    int rotary,
    int from_table
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int wide = hc_count * hidden;
    if (idx < wide) {
        const int d = idx % hidden;
        const T val = from_table
            ? embed_table[static_cast<size_t>(params->token_id) * hidden + d]
            : x_in[d];
        h_out[idx] = val;
    }

    const int half = rotary >> 1;
    if (blockIdx.x == 0) {
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            const int axis = inv_axis[i];
            const float angle = static_cast<float>(params->pos[axis]) * inv_freq[i];
            float s, c;
            sincosf(angle, &s, &c);
            const T ct = qwen4::from_f32<T>(c);
            const T st = qwen4::from_f32<T>(s);
            cos_out[i] = ct;
            cos_out[i + half] = ct;
            sin_out[i] = st;
            sin_out[i + half] = st;
        }
    }
}

// In-place residual add: dst[i] += add[i] (used for Layer-1 Ngram output into 4-stream h).
template <typename T>
__global__ void graph_add_inplace_kernel(
    T* __restrict__ dst,
    const T* __restrict__ add,
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = qwen4::from_f32<T>(qwen4::to_f32(dst[i]) + qwen4::to_f32(add[i]));
    }
}

// ---------------------------------------------------------------- Static-Grid T = 1 Sparse Attention (reads past_len from GPU)

// Combined Kernel 1: Q/K/SQ RMSNorm + partial mRoPE + KV slab write + tail/index_slab update in ONE static-grid launch!
// Grid: heads + kv_heads + search_heads + 1, Block: next_pow2_clamped(max(dim, search_dim)).
template <typename T>
__global__ void graph_attn_prep_1tok_kernel(
    const DecodeStepParams* __restrict__ params,
    const T* __restrict__ proj,
    const T* __restrict__ cos_in,
    const T* __restrict__ sin_in,
    const float* __restrict__ q_scale,
    const float* __restrict__ k_scale,
    const float* __restrict__ sq_scale,
    const float* __restrict__ sk_scale,
    T* __restrict__ q_out,
    float* __restrict__ sq_out,
    T* __restrict__ k_slab,
    T* __restrict__ v_slab,
    float* __restrict__ index_slab,
    T* __restrict__ tail,
    int heads,
    int kv_heads,
    int dim,
    int search_heads,
    int search_dim,
    int rotary,
    int group,
    float eps
) {
    const int b = blockIdx.x;
    const int past_len = params->past_len;
    const int k_off = heads * 2 * dim;
    const int v_off = k_off + kv_heads * dim;
    const int sq_off = v_off + kv_heads * dim;
    const int sk_off = sq_off + search_heads * search_dim;
    const int half = rotary >> 1;

    __shared__ float s_vec[256];
    __shared__ float s_inv;

    if (b < heads) {
        const T* src = proj + static_cast<size_t>(b) * (2 * dim);
        float sq = 0.0f;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            const float v = qwen4::to_f32(src[d]);
            s_vec[d] = v;
            sq = fmaf(v, v, sq);
        }
        sq = qwen4::block_reduce_sum(sq);
        if (threadIdx.x == 0) s_inv = rsqrtf(sq / static_cast<float>(dim) + eps);
        __syncthreads();
        const float inv = s_inv;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            s_vec[d] = s_vec[d] * inv * q_scale[d];
        }
        __syncthreads();

        T* dst = q_out + static_cast<size_t>(b) * dim;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float val = s_vec[d];
            if (d < rotary) {
                const float c = qwen4::to_f32(cos_in[d]);
                const float s = qwen4::to_f32(sin_in[d]);
                const float partner = (d < half) ? -s_vec[d + half] : s_vec[d - half];
                val = fmaf(val, c, partner * s);
            }
            dst[d] = qwen4::from_f32<T>(val);
        }
    } else if (b < heads + kv_heads) {
        const int kh = b - heads;
        const T* k_src = proj + k_off + static_cast<size_t>(kh) * dim;
        const T* v_src = proj + v_off + static_cast<size_t>(kh) * dim;
        float sq = 0.0f;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            const float v = qwen4::to_f32(k_src[d]);
            s_vec[d] = v;
            sq = fmaf(v, v, sq);
        }
        sq = qwen4::block_reduce_sum(sq);
        if (threadIdx.x == 0) s_inv = rsqrtf(sq / static_cast<float>(dim) + eps);
        __syncthreads();
        const float inv = s_inv;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            s_vec[d] = s_vec[d] * inv * k_scale[d];
        }
        __syncthreads();

        const size_t kv_idx = (static_cast<size_t>(past_len) * kv_heads + kh) * dim;
        T* k_dst = k_slab + kv_idx;
        T* v_dst = v_slab + kv_idx;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float val = s_vec[d];
            if (d < rotary) {
                const float c = qwen4::to_f32(cos_in[d]);
                const float s = qwen4::to_f32(sin_in[d]);
                const float partner = (d < half) ? -s_vec[d + half] : s_vec[d - half];
                val = fmaf(val, c, partner * s);
            }
            k_dst[d] = qwen4::from_f32<T>(val);
            v_dst[d] = v_src[d];
        }
    } else if (b < heads + kv_heads + search_heads) {
        const int sh = b - heads - kv_heads;
        const T* src = proj + sq_off + static_cast<size_t>(sh) * search_dim;
        float sq = 0.0f;
        for (int d = threadIdx.x; d < search_dim; d += blockDim.x) {
            const float v = qwen4::to_f32(src[d]);
            s_vec[d] = v;
            sq = fmaf(v, v, sq);
        }
        sq = qwen4::block_reduce_sum(sq);
        if (threadIdx.x == 0) s_inv = rsqrtf(sq / static_cast<float>(search_dim) + eps);
        __syncthreads();
        const float inv = s_inv;
        for (int d = threadIdx.x; d < search_dim; d += blockDim.x) {
            s_vec[d] = s_vec[d] * inv * sq_scale[d];
        }
        __syncthreads();

        float* dst = sq_out + static_cast<size_t>(sh) * search_dim;
        for (int d = threadIdx.x; d < search_dim; d += blockDim.x) {
            float val = s_vec[d];
            if (d < rotary) {
                const float c = qwen4::to_f32(cos_in[d]);
                const float s = qwen4::to_f32(sin_in[d]);
                const float partner = (d < half) ? -s_vec[d + half] : s_vec[d - half];
                val = fmaf(val, c, partner * s);
            }
            dst[d] = val;
        }
    } else {
        // Last block: tail append (if tail_len + 1 < group) OR complete 1 group into index_slab[past_len / group].
        const int tail_len = past_len % group;
        const int tail_stride = search_dim + 2 * rotary;
        const T* sk_src = proj + sk_off;

        if (tail_len + 1 < group) {
            T* dst = tail + static_cast<size_t>(tail_len) * tail_stride;
            for (int c = threadIdx.x; c < tail_stride; c += blockDim.x) {
                if (c < search_dim) dst[c] = sk_src[c];
                else if (c < search_dim + rotary) dst[c] = cos_in[c - search_dim];
                else dst[c] = sin_in[c - search_dim - rotary];
            }
        } else {
            const float inv_g = 1.0f / static_cast<float>(group);
            float sq = 0.0f;
            for (int d = threadIdx.x; d < search_dim; d += blockDim.x) {
                float sum = qwen4::to_f32(sk_src[d]);
                for (int m = 0; m < tail_len; ++m) {
                    sum += qwen4::to_f32(tail[static_cast<size_t>(m) * tail_stride + d]);
                }
                const float mean_v = sum * inv_g;
                s_vec[d] = mean_v;
                sq = fmaf(mean_v, mean_v, sq);
            }
            sq = qwen4::block_reduce_sum(sq);
            if (threadIdx.x == 0) s_inv = rsqrtf(sq / static_cast<float>(search_dim) + eps);
            __syncthreads();
            const float inv = s_inv;
            for (int d = threadIdx.x; d < search_dim; d += blockDim.x) {
                s_vec[d] = s_vec[d] * inv * sk_scale[d];
            }
            __syncthreads();

            const T* cos0 = (tail_len > 0) ? (tail + search_dim) : cos_in;
            const T* sin0 = (tail_len > 0) ? (tail + search_dim + rotary) : sin_in;
            float* dst = index_slab + static_cast<size_t>(past_len / group) * search_dim;
            for (int d = threadIdx.x; d < search_dim; d += blockDim.x) {
                float val = s_vec[d];
                if (d < rotary) {
                    const float c = qwen4::to_f32(cos0[d]);
                    const float s = qwen4::to_f32(sin0[d]);
                    const float partner = (d < half) ? -s_vec[d + half] : s_vec[d - half];
                    val = fmaf(val, c, partner * s);
                }
                dst[d] = val;
            }
        }
    }
}

// Static-grid (GRAPH_SCORE_BLOCKS=256) T=1 indexer scoring kernel reading past_len from GPU.
__global__ void graph_attn_indexer_score_1tok_kernel(
    const DecodeStepParams* __restrict__ params,
    const float* __restrict__ sq,
    const float* __restrict__ index_slab,
    float* __restrict__ scores_out,
    int search_heads,
    int search_dim,
    int group,
    int max_groups
) {
    const int complete = (params->past_len + 1) / group;
    if (complete <= max_groups) return;

    extern __shared__ float s_sq[];
    const int sq_elems = search_heads * search_dim;
    for (int i = threadIdx.x; i < sq_elems; i += blockDim.x) {
        s_sq[i] = sq[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * 8;
    const float inv_sqrt_sd = rsqrtf(static_cast<float>(search_dim));

    for (int g = blockIdx.x * 8 + warp; g < complete; g += stride) {
        const float* idx_row = index_slab + static_cast<size_t>(g) * search_dim;
        float total_score = 0.0f;
        for (int sh = 0; sh < search_heads; ++sh) {
            const float* sq_h = s_sq + sh * search_dim;
            float dot = 0.0f;
            for (int d = lane; d < search_dim; d += 32) {
                dot = fmaf(sq_h[d], idx_row[d], dot);
            }
            dot = qwen4::warp_reduce_sum(dot);
            if (lane == 0 && dot > 0.0f) {
                total_score += dot;
            }
        }
        if (lane == 0) {
            scores_out[g] = total_score * inv_sqrt_sd;
        }
    }
}

// Static-grid (1 block, 256 threads) T=1 deterministic Radix Top-K reading past_len from GPU.
__global__ void graph_attn_indexer_topk_1tok_kernel(
    const DecodeStepParams* __restrict__ params,
    const float* __restrict__ scores,
    int* __restrict__ selected_groups,
    int group,
    int max_groups
) {
    const int complete = (params->past_len + 1) / group;
    if (complete <= max_groups) return;

    const int tid = threadIdx.x;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int s_rem_k;
    __shared__ int s_out_pos;
    __shared__ int s_eq_left;

    if (tid == 0) {
        s_prefix = 0u;
        s_prefix_mask = 0u;
        s_rem_k = max_groups;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        const uint32_t pmask = s_prefix_mask;
        for (int g = tid; g < complete; g += 256) {
            const uint32_t key = graph_float_to_ord_u32(scores[g]);
            if ((key & pmask) == pref) {
                atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_rem_k;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int cnt = static_cast<int>(s_hist[b]);
                if (rem <= cnt) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= cnt;
            }
            s_prefix = pref | (chosen << shift);
            s_prefix_mask = pmask | (0xffu << shift);
            s_rem_k = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    if (tid == 0) {
        s_out_pos = 0;
        s_eq_left = s_rem_k;
    }
    __syncthreads();

    for (int base = 0; base < complete; base += 256) {
        const int g = base + tid;
        const bool in_range = (g < complete);
        const uint32_t key = in_range ? graph_float_to_ord_u32(scores[g]) : 0u;
        const int is_gt = (in_range && key > thresh) ? 1 : 0;
        const int is_eq = (in_range && key == thresh) ? 1 : 0;

        int eq_total = 0;
        const int eq_rank = graph_block_exclusive_scan_256(is_eq, eq_total);
        const int take = (is_gt || (is_eq && eq_rank < s_eq_left)) ? 1 : 0;

        int take_total = 0;
        const int take_rank = graph_block_exclusive_scan_256(take, take_total);
        if (take) {
            selected_groups[s_out_pos + take_rank] = g;
        }
        __syncthreads();
        if (tid == 0) {
            s_out_pos += take_total;
            s_eq_left = (s_eq_left > eq_total) ? (s_eq_left - eq_total) : 0;
        }
        __syncthreads();
    }
}

// Static-grid (64, kv_heads) T=1 Split-K Sparse Flash Decoding reading past_len from GPU.
template <typename T>
__global__ void graph_attn_sparse_decode_splitk_1tok_kernel(
    const DecodeStepParams* __restrict__ params,
    const T* __restrict__ q,
    const T* __restrict__ k_slab,
    const T* __restrict__ v_slab,
    const int* __restrict__ selected_groups,
    float* __restrict__ partial_lse,
    float* __restrict__ partial_out,
    int heads,
    int kv_heads,
    int dim,
    int group,
    int max_groups,
    float scale
) {
    const int split = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int share = heads / kv_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh = kv_h * share + warp;

    const int total_tokens = params->past_len + 1;
    const int complete = total_tokens / group;
    const bool is_sparse = (complete > max_groups);
    const int sparse_body = max_groups * group;
    const int tail_rem = total_tokens - complete * group;
    const int M = is_sparse ? (sparse_body + tail_rem) : total_tokens;

    const int chunk = (M + GRAPH_ATTN_SPLITS - 1) / GRAPH_ATTN_SPLITS;
    const int start = split * chunk;
    const int end = (start + chunk < M) ? (start + chunk) : M;

    if (start >= end) {
        if (lane == 0) {
            partial_lse[static_cast<size_t>(split) * heads + qh] = -INFINITY;
        }
        for (int d = lane; d < dim; d += 32) {
            partial_out[(static_cast<size_t>(split) * heads + qh) * dim + d] = 0.0f;
        }
        return;
    }

    float q_reg[8];
    float acc[8];
    const T* q_row = q + static_cast<size_t>(qh) * dim;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int d = lane + m * 32;
        q_reg[m] = (d < dim) ? qwen4::to_f32(q_row[d]) : 0.0f;
        acc[m] = 0.0f;
    }

    __shared__ float s_k[GRAPH_ATTN_TILE_KV][256];
    __shared__ float s_v[GRAPH_ATTN_TILE_KV][256];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    const int block_threads = share * 32;

    for (int idx0 = start; idx0 < end; idx0 += GRAPH_ATTN_TILE_KV) {
        const int tile_n = (idx0 + GRAPH_ATTN_TILE_KV <= end) ? GRAPH_ATTN_TILE_KV : (end - idx0);
        const int total_elems = tile_n * dim;

        for (int elem = threadIdx.x; elem < total_elems; elem += block_threads) {
            const int r = elem / dim;
            const int d = elem - r * dim;
            const int idx = idx0 + r;
            const int kv_pos = is_sparse
                ? ((idx < sparse_body) ? (selected_groups[idx / group] * group + (idx % group))
                                       : (complete * group + (idx - sparse_body)))
                : idx;
            const size_t kv_off = (static_cast<size_t>(kv_pos) * kv_heads + kv_h) * dim + d;
            s_k[r][d] = qwen4::to_f32(k_slab[kv_off]);
            s_v[r][d] = qwen4::to_f32(v_slab[kv_off]);
        }
        __syncthreads();

        for (int r = 0; r < tile_n; ++r) {
            float dot = 0.0f;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int d = lane + m * 32;
                if (d < dim) dot = fmaf(q_reg[m], s_k[r][d], dot);
            }
            dot = qwen4::warp_reduce_sum(dot) * scale;

            const float m_new = fmaxf(m_i, dot);
            const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
            const float p = expf(dot - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int d = lane + m * 32;
                if (d < dim) acc[m] = fmaf(p, s_v[r][d], acc[m] * alpha);
            }
        }
        __syncthreads();
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    if (lane == 0) {
        partial_lse[static_cast<size_t>(split) * heads + qh] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -INFINITY;
    }
    float* out_row = partial_out + (static_cast<size_t>(split) * heads + qh) * dim;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int d = lane + m * 32;
        if (d < dim) out_row[d] = acc[m] * inv_l;
    }
}

template <typename T>
__global__ void graph_attn_decode_combine_gate_1tok_kernel(
    const float* __restrict__ partial_lse,
    const float* __restrict__ partial_out,
    const T* __restrict__ proj,
    T* __restrict__ out,
    int heads,
    int dim
) {
    const int qh = blockIdx.x;
    __shared__ float s_lse[GRAPH_ATTN_SPLITS];
    __shared__ float s_w[GRAPH_ATTN_SPLITS];

    for (int s = threadIdx.x; s < GRAPH_ATTN_SPLITS; s += blockDim.x) {
        s_lse[s] = partial_lse[static_cast<size_t>(s) * heads + qh];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float max_l = -INFINITY;
        for (int s = 0; s < GRAPH_ATTN_SPLITS; ++s) {
            max_l = fmaxf(max_l, s_lse[s]);
        }
        float sum_w = 0.0f;
        for (int s = 0; s < GRAPH_ATTN_SPLITS; ++s) {
            const float w = (s_lse[s] > -INFINITY && isfinite(max_l)) ? expf(s_lse[s] - max_l) : 0.0f;
            s_w[s] = w;
            sum_w += w;
        }
        const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
        for (int s = 0; s < GRAPH_ATTN_SPLITS; ++s) {
            s_w[s] *= inv;
        }
    }
    __syncthreads();

    const T* gate_row = proj + static_cast<size_t>(qh) * (2 * dim) + dim;
    T* dst = out + static_cast<size_t>(qh) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float val = 0.0f;
        for (int s = 0; s < GRAPH_ATTN_SPLITS; ++s) {
            const float w = s_w[s];
            if (w > 0.0f) {
                val = fmaf(w, partial_out[(static_cast<size_t>(s) * heads + qh) * dim + d], val);
            }
        }
        val *= sigmoid_f32(qwen4::to_f32(gate_row[d]));
        dst[d] = qwen4::from_f32<T>(val);
    }
}

template <typename T>
int launch_graph_attn_1tok(
    const DecodeStepParams* params,
    const T* proj, const T* cos_in, const T* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    T* scratch_q, float* scratch_sq, float* scratch_scores, int* scratch_sel,
    float* scratch_lse, float* scratch_part_out,
    T* k_slab, T* v_slab, float* index_slab, T* tail,
    T* out,
    int heads, int kv_heads, int dim, int search_heads, int search_dim, int rotary,
    int limit, int group, float eps, cudaStream_t stream
) {
    const int max_d = (dim > search_dim) ? dim : search_dim;
    const int prep_threads = graph_next_pow2_clamped(max_d);
    const int prep_blocks = heads + kv_heads + search_heads + 1;
    graph_attn_prep_1tok_kernel<T><<<prep_blocks, prep_threads, 0, stream>>>(
        params, proj, cos_in, sin_in, q_scale, k_scale, sq_scale, sk_scale,
        scratch_q, scratch_sq, k_slab, v_slab, index_slab, tail,
        heads, kv_heads, dim, search_heads, search_dim, rotary, group, eps
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const int max_groups = limit / group;
    const size_t score_smem = static_cast<size_t>(search_heads) * search_dim * sizeof(float);
    graph_attn_indexer_score_1tok_kernel<<<GRAPH_SCORE_BLOCKS, 256, score_smem, stream>>>(
        params, scratch_sq, index_slab, scratch_scores, search_heads, search_dim, group, max_groups
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    graph_attn_indexer_topk_1tok_kernel<<<1, 256, 0, stream>>>(
        params, scratch_scores, scratch_sel, group, max_groups
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const float scale = rsqrtf(static_cast<float>(dim));
    const int share = heads / kv_heads;
    const dim3 split_grid(GRAPH_ATTN_SPLITS, kv_heads);
    graph_attn_sparse_decode_splitk_1tok_kernel<T><<<split_grid, share * 32, 0, stream>>>(
        params, scratch_q, k_slab, v_slab, scratch_sel, scratch_lse, scratch_part_out,
        heads, kv_heads, dim, group, max_groups, scale
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const int comb_threads = graph_next_pow2_clamped(dim);
    graph_attn_decode_combine_gate_1tok_kernel<T><<<heads, comb_threads, 0, stream>>>(
        scratch_lse, scratch_part_out, proj, out, heads, dim
    );
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

// ---------------------------------------------------------------- cuBLAS & CUDA Graph C wrappers

int qwen4_cublas_create(void** out_handle, void* workspace, size_t ws_bytes, cudaStream_t stream) {
    cublasHandle_t h = nullptr;
    cublasStatus_t st = cublasCreate(&h);
    if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
    st = cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    if (st != CUBLAS_STATUS_SUCCESS) { cublasDestroy(h); return static_cast<int>(st); }
    st = cublasSetStream(h, stream);
    if (st != CUBLAS_STATUS_SUCCESS) { cublasDestroy(h); return static_cast<int>(st); }
    if (workspace != nullptr && ws_bytes > 0) {
        st = cublasSetWorkspace(h, workspace, ws_bytes);
        if (st != CUBLAS_STATUS_SUCCESS) { cublasDestroy(h); return static_cast<int>(st); }
    }
    *out_handle = reinterpret_cast<void*>(h);
    return 0;
}

int qwen4_cublas_destroy(void* handle) {
    if (handle == nullptr) return 0;
    return static_cast<int>(cublasDestroy(reinterpret_cast<cublasHandle_t>(handle)));
}

int qwen4_cublas_set_stream(void* handle, cudaStream_t stream) {
    return static_cast<int>(cublasSetStream(reinterpret_cast<cublasHandle_t>(handle), stream));
}

// Computes row-major Y[1, N] = X[1, K] @ W^T (trans_w == 1, W is [N, K]) or X[1, K] @ W (trans_w == 0, W is [K, N]).
int qwen4_cublas_gemm_1tok(
    void* handle, int trans_w, const void* x, const void* w, void* y, int n, int k, int is_bf16
) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cudaDataType_t dt = is_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    const cublasOperation_t op_a = trans_w ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int lda = trans_w ? k : n;
    cublasStatus_t st = cublasGemmEx(
        reinterpret_cast<cublasHandle_t>(handle),
        op_a,
        CUBLAS_OP_N,
        n,
        1,
        k,
        &alpha,
        w,
        dt,
        lda,
        x,
        dt,
        k,
        &beta,
        y,
        dt,
        n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT
    );
    return static_cast<int>(st);
}

int qwen4_cuda_malloc_host(void** ptr, size_t bytes) {
    return static_cast<int>(cudaMallocHost(ptr, bytes));
}

int qwen4_cuda_free_host(void* ptr) {
    if (ptr == nullptr) return 0;
    return static_cast<int>(cudaFreeHost(ptr));
}

int qwen4_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return 0;
    return static_cast<int>(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
}

int qwen4_cuda_memcpy_d2h_sync(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return 0;
    cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaStreamSynchronize(stream));
}

int qwen4_cuda_stream_create_nonblocking(void** out_stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out_stream = reinterpret_cast<void*>(s);
    return 0;
}

int qwen4_cuda_stream_sync(cudaStream_t stream) {
    return static_cast<int>(cudaStreamSynchronize(stream));
}

int qwen4_cuda_stream_destroy(cudaStream_t stream) {
    if (stream == nullptr) return 0;
    return static_cast<int>(cudaStreamDestroy(stream));
}

int qwen4_cuda_event_create_notiming(void** out_event) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out_event = reinterpret_cast<void*>(ev);
    return 0;
}

int qwen4_cuda_event_sync(void* event) {
    if (event == nullptr) return 0;
    return static_cast<int>(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(event)));
}

int qwen4_graph_begin_capture(cudaStream_t stream) {
    return static_cast<int>(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
}

int qwen4_graph_end_capture_and_instantiate(cudaStream_t stream, void** out_exec) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
    err = cudaGraphInstantiate(&exec, graph, 0);
#else
    err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out_exec = reinterpret_cast<void*>(exec);
    return 0;
}

void qwen4_graph_abort_capture(cudaStream_t stream) {
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
        cudaGraphDestroy(graph);
    }
}

int qwen4_graph_launch(void* exec, cudaStream_t stream) {
    return static_cast<int>(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec), stream));
}

int qwen4_graph_destroy(void* exec) {
    if (exec == nullptr) return 0;
    return static_cast<int>(cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec)));
}

// ---------------------------------------------------------------- Graph kernel entry points

int qwen4_graph_embed_rope_1tok_f32(
    const void* params, const float* embed_table, const float* x_in,
    const int32_t* inv_axis, const float* inv_freq,
    float* h_out, float* cos_out, float* sin_out,
    int hidden, int hc_count, int rotary, int from_table, cudaStream_t stream
) {
    const int wide = hc_count * hidden;
    const int blocks = (wide + 255) / 256;
    graph_embed_rope_1tok_kernel<float><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const DecodeStepParams*>(params), embed_table, x_in, inv_axis, inv_freq,
        h_out, cos_out, sin_out, hidden, hc_count, rotary, from_table
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_graph_embed_rope_1tok_bf16(
    const void* params, const __nv_bfloat16* embed_table, const __nv_bfloat16* x_in,
    const int32_t* inv_axis, const float* inv_freq,
    __nv_bfloat16* h_out, __nv_bfloat16* cos_out, __nv_bfloat16* sin_out,
    int hidden, int hc_count, int rotary, int from_table, cudaStream_t stream
) {
    const int wide = hc_count * hidden;
    const int blocks = (wide + 255) / 256;
    graph_embed_rope_1tok_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const DecodeStepParams*>(params), embed_table, x_in, inv_axis, inv_freq,
        h_out, cos_out, sin_out, hidden, hc_count, rotary, from_table
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_graph_add_inplace_f32(float* dst, const float* add, int n, cudaStream_t stream) {
    graph_add_inplace_kernel<float><<<(n + 255) / 256, 256, 0, stream>>>(dst, add, n);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_graph_add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* add, int n, cudaStream_t stream) {
    graph_add_inplace_kernel<__nv_bfloat16><<<(n + 255) / 256, 256, 0, stream>>>(dst, add, n);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_graph_attn_1tok_f32(
    const void* params,
    const float* proj, const float* cos_in, const float* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    float* scratch_q, float* scratch_sq, float* scratch_scores, int* scratch_sel,
    float* scratch_lse, float* scratch_part_out,
    float* k_slab, float* v_slab, float* index_slab, float* tail,
    float* out,
    int heads, int kv_heads, int dim, int search_heads, int search_dim, int rotary,
    int limit, int group, float eps, cudaStream_t stream
) {
    return launch_graph_attn_1tok<float>(
        reinterpret_cast<const DecodeStepParams*>(params), proj, cos_in, sin_in,
        q_scale, k_scale, sq_scale, sk_scale,
        scratch_q, scratch_sq, scratch_scores, scratch_sel, scratch_lse, scratch_part_out,
        k_slab, v_slab, index_slab, tail, out,
        heads, kv_heads, dim, search_heads, search_dim, rotary, limit, group, eps, stream
    );
}

int qwen4_graph_attn_1tok_bf16(
    const void* params,
    const __nv_bfloat16* proj, const __nv_bfloat16* cos_in, const __nv_bfloat16* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    __nv_bfloat16* scratch_q, float* scratch_sq, float* scratch_scores, int* scratch_sel,
    float* scratch_lse, float* scratch_part_out,
    __nv_bfloat16* k_slab, __nv_bfloat16* v_slab, float* index_slab, __nv_bfloat16* tail,
    __nv_bfloat16* out,
    int heads, int kv_heads, int dim, int search_heads, int search_dim, int rotary,
    int limit, int group, float eps, cudaStream_t stream
) {
    return launch_graph_attn_1tok<__nv_bfloat16>(
        reinterpret_cast<const DecodeStepParams*>(params), proj, cos_in, sin_in,
        q_scale, k_scale, sq_scale, sk_scale,
        scratch_q, scratch_sq, scratch_scores, scratch_sel, scratch_lse, scratch_part_out,
        k_slab, v_slab, index_slab, tail, out,
        heads, kv_heads, dim, search_heads, search_dim, rotary, limit, group, eps, stream
    );
}

}  // extern "C"
