#include "common.cuh"

#include <limits.h>
#include <math.h>
#include <stddef.h>

namespace {

constexpr int ATTN_NUM_SPLITS = 64;
constexpr int ATTN_TILE_KV = 4;

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// IEEE-754 monotonic float -> uint32 key:
// - NaN maps to 0 (strictly lowest)
// - -0.0f normalized to +0.0f (so -0.0 and +0.0 tie identically)
// - For finite/inf values, a > b iff float_to_ord_u32(a) > float_to_ord_u32(b).
__device__ __forceinline__ uint32_t float_to_ord_u32(float v) {
    if (isnan(v)) return 0u;
    const float norm = v + 0.0f;
    const uint32_t bits = __float_as_uint(norm);
    const uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

// Exclusive prefix sum over 256 binary (0/1) flags across a 256-thread block.
// Returns (exclusive_rank_for_thread, total_count_in_block).
__device__ __forceinline__ int block_exclusive_scan_256(int flag, int& total_out) {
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

// ---------------------------------------------------------------- Kernel 1a: Q/K/SQ RMSNorm + partial mRoPE + KV slab write

// Handles both T = 1 decode and T > 1 prefill.
// proj[T, proj_cols] layout:
//   [0 .. heads*2*dim): interleaved (q[dim], gate[dim]) per head
//   [k_off .. k_off + kv_heads*dim): K
//   [v_off .. v_off + kv_heads*dim): V
//   [sq_off .. sq_off + search_heads*search_dim): SQ
//   [sk_off .. sk_off + search_dim): SK (consumed by Kernel 1b)
// Grid: (tokens, heads + kv_heads + search_heads), Block: min(256, pow2 >= max(dim, search_dim)).
template <typename T>
__global__ void attn_qk_norm_rope_kv_write_kernel(
    const T* __restrict__ proj,
    const T* __restrict__ cos_in,
    const T* __restrict__ sin_in,
    const float* __restrict__ q_scale,
    const float* __restrict__ k_scale,
    const float* __restrict__ sq_scale,
    T* __restrict__ q_out,
    float* __restrict__ sq_out,
    T* __restrict__ k_slab,
    T* __restrict__ v_slab,
    int tokens,
    int past_len,
    int heads,
    int kv_heads,
    int dim,
    int search_heads,
    int search_dim,
    int rotary,
    int proj_cols,
    float eps
) {
    const int t = blockIdx.x;
    const int b = blockIdx.y;
    if (t >= tokens) return;

    const int k_off = heads * 2 * dim;
    const int v_off = k_off + kv_heads * dim;
    const int sq_off = v_off + kv_heads * dim;
    const T* p_row = proj + static_cast<size_t>(t) * proj_cols;
    const T* cos_row = cos_in + static_cast<size_t>(t) * rotary;
    const T* sin_row = sin_in + static_cast<size_t>(t) * rotary;
    const int half = rotary >> 1;

    // Shared memory holds normalized vector before rotate_half (max dim <= 256).
    __shared__ float s_vec[256];
    __shared__ float s_inv;

    if (b < heads) {
        // Query head b: RMSNorm + partial mRoPE -> q_out[t, b, 0..dim]
        const T* src = p_row + static_cast<size_t>(b) * (2 * dim);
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

        T* dst = q_out + (static_cast<size_t>(t) * heads + b) * dim;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float val = s_vec[d];
            if (d < rotary) {
                const float c = qwen4::to_f32(cos_row[d]);
                const float s = qwen4::to_f32(sin_row[d]);
                const float partner = (d < half) ? -s_vec[d + half] : s_vec[d - half];
                val = fmaf(val, c, partner * s);
            }
            dst[d] = qwen4::from_f32<T>(val);
        }
    } else if (b < heads + kv_heads) {
        // KV head kh: RMSNorm(K) + partial mRoPE -> k_slab[past_len + t, kh, 0..dim], copy V -> v_slab.
        const int kh = b - heads;
        const T* k_src = p_row + k_off + static_cast<size_t>(kh) * dim;
        const T* v_src = p_row + v_off + static_cast<size_t>(kh) * dim;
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

        const size_t kv_idx = (static_cast<size_t>(past_len + t) * kv_heads + kh) * dim;
        T* k_dst = k_slab + kv_idx;
        T* v_dst = v_slab + kv_idx;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float val = s_vec[d];
            if (d < rotary) {
                const float c = qwen4::to_f32(cos_row[d]);
                const float s = qwen4::to_f32(sin_row[d]);
                const float partner = (d < half) ? -s_vec[d + half] : s_vec[d - half];
                val = fmaf(val, c, partner * s);
            }
            k_dst[d] = qwen4::from_f32<T>(val);
            v_dst[d] = v_src[d];
        }
    } else {
        // Search query head sh: RMSNorm(SQ) + partial mRoPE -> sq_out[t, sh, 0..search_dim] (FP32).
        const int sh = b - heads - kv_heads;
        if (sh >= search_heads) return;
        const T* src = p_row + sq_off + static_cast<size_t>(sh) * search_dim;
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

        float* dst = sq_out + (static_cast<size_t>(t) * search_heads + sh) * search_dim;
        for (int d = threadIdx.x; d < search_dim; d += blockDim.x) {
            float val = s_vec[d];
            if (d < rotary) {
                const float c = qwen4::to_f32(cos_row[d]);
                const float s = qwen4::to_f32(sin_row[d]);
                const float partner = (d < half) ? -s_vec[d + half] : s_vec[d - half];
                val = fmaf(val, c, partner * s);
            }
            dst[d] = val;
        }
    }
}

// ---------------------------------------------------------------- Kernel 1b: Group index compression + tail update

// Part 1: Computes `new_groups = (tail_len + tokens) / group` index keys into `index_slab[old_complete + g]`.
// Reads old `tail[0..tail_len]` without mutating `tail` (race-free!).
// Grid: new_groups, Block: min(256, pow2 >= search_dim).
template <typename T>
__global__ void attn_compress_groups_kernel(
    const T* __restrict__ proj,
    const T* __restrict__ cos_in,
    const T* __restrict__ sin_in,
    const T* __restrict__ tail_in,
    const float* __restrict__ sk_scale,
    float* __restrict__ index_slab,
    int past_len,
    int group,
    int search_dim,
    int rotary,
    int proj_cols,
    int sk_offset,
    float eps
) {
    const int g = blockIdx.x;
    const int tail_len = past_len % group;
    const int old_complete = past_len / group;
    const int tail_stride = search_dim + 2 * rotary;
    const int idx0 = g * group;
    const int half = rotary >> 1;

    __shared__ float s_mean[256];
    __shared__ float s_inv;

    const float inv_g = 1.0f / static_cast<float>(group);
    float sq = 0.0f;
    for (int d = threadIdx.x; d < search_dim; d += blockDim.x) {
        float sum = 0.0f;
        for (int m = 0; m < group; ++m) {
            const int wi = idx0 + m;
            const float v = (wi < tail_len)
                ? qwen4::to_f32(tail_in[static_cast<size_t>(wi) * tail_stride + d])
                : qwen4::to_f32(proj[static_cast<size_t>(wi - tail_len) * proj_cols + sk_offset + d]);
            sum += v;
        }
        const float mean_v = sum * inv_g;
        s_mean[d] = mean_v;
        sq = fmaf(mean_v, mean_v, sq);
    }
    sq = qwen4::block_reduce_sum(sq);
    if (threadIdx.x == 0) s_inv = rsqrtf(sq / static_cast<float>(search_dim) + eps);
    __syncthreads();
    const float inv = s_inv;
    for (int d = threadIdx.x; d < search_dim; d += blockDim.x) {
        s_mean[d] = s_mean[d] * inv * sk_scale[d];
    }
    __syncthreads();

    // Rotate with the FIRST token of the group (`idx0`) so 3D image mRoPE matches model.rs:394-396.
    const T* cos0 = (idx0 < tail_len)
        ? (tail_in + static_cast<size_t>(idx0) * tail_stride + search_dim)
        : (cos_in + static_cast<size_t>(idx0 - tail_len) * rotary);
    const T* sin0 = (idx0 < tail_len)
        ? (tail_in + static_cast<size_t>(idx0) * tail_stride + search_dim + rotary)
        : (sin_in + static_cast<size_t>(idx0 - tail_len) * rotary);

    float* dst = index_slab + static_cast<size_t>(old_complete + g) * search_dim;
    for (int d = threadIdx.x; d < search_dim; d += blockDim.x) {
        float val = s_mean[d];
        if (d < rotary) {
            const float c = qwen4::to_f32(cos0[d]);
            const float s = qwen4::to_f32(sin0[d]);
            const float partner = (d < half) ? -s_mean[d + half] : s_mean[d - half];
            val = fmaf(val, c, partner * s);
        }
        dst[d] = val;
    }
}

// Part 2: Writes the remaining `rem = (tail_len + tokens) % group` unfinished rows into `tail[0..rem]`.
// When new_groups == 0, only appends new rows at tail[tail_len .. tail_len + tokens]; when new_groups > 0,
// all remaining rows come purely from proj/cos/sin (strictly after tail_in), so this is always in-place race-free.
// Grid: 1, Block: 256.
template <typename T>
__global__ void attn_write_tail_kernel(
    const T* __restrict__ proj,
    const T* __restrict__ cos_in,
    const T* __restrict__ sin_in,
    T* __restrict__ tail,
    int tokens,
    int past_len,
    int group,
    int search_dim,
    int rotary,
    int proj_cols,
    int sk_offset
) {
    const int tail_len = past_len % group;
    const int have = tail_len + tokens;
    const int new_groups = have / group;
    const int rem = have - new_groups * group;
    if (rem == 0) return;

    const int tail_stride = search_dim + 2 * rotary;
    const int start_r = (new_groups == 0) ? tail_len : 0;
    const int base_wi = new_groups * group;

    for (int r = start_r; r < rem; ++r) {
        const int t = (base_wi + r) - tail_len;
        const T* sk_src = proj + static_cast<size_t>(t) * proj_cols + sk_offset;
        const T* cos_src = cos_in + static_cast<size_t>(t) * rotary;
        const T* sin_src = sin_in + static_cast<size_t>(t) * rotary;
        T* dst = tail + static_cast<size_t>(r) * tail_stride;
        for (int c = threadIdx.x; c < tail_stride; c += blockDim.x) {
            if (c < search_dim) dst[c] = sk_src[c];
            else if (c < search_dim + rotary) dst[c] = cos_src[c - search_dim];
            else dst[c] = sin_src[c - search_dim - rotary];
        }
    }
}

// ---------------------------------------------------------------- Kernel 2a: Fused Indexer Scoring

// Computes scores[t, g] = sum_{h=0..search_heads-1} relu(dot(sq[t, h], index_slab[g])) / sqrt(search_dim).
// Grid: (ceil(complete_total / 8), tokens), Block: 256 (8 warps, 1 warp per group g).
__global__ void attn_indexer_score_kernel(
    const float* __restrict__ sq,
    const float* __restrict__ index_slab,
    float* __restrict__ scores_out,
    int tokens,
    int complete_total,
    int search_heads,
    int search_dim
) {
    const int g_base = blockIdx.x * 8;
    const int t = blockIdx.y;
    if (t >= tokens) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = g_base + warp;

    // Load sq[t, 0..search_heads, 0..search_dim] into SMEM once per block (4*128*4 = 2 KB on Qwen4).
    extern __shared__ float s_sq[];
    const int sq_elems = search_heads * search_dim;
    const float* sq_t = sq + static_cast<size_t>(t) * sq_elems;
    for (int i = threadIdx.x; i < sq_elems; i += blockDim.x) {
        s_sq[i] = sq_t[i];
    }
    __syncthreads();

    if (g >= complete_total) return;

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
        scores_out[static_cast<size_t>(t) * complete_total + g] = total_score * rsqrtf(static_cast<float>(search_dim));
    }
}

// ---------------------------------------------------------------- Kernel 2b: Deterministic Radix Top-K (Exact ReLU-zero tie-break)

// For each token t in 0..tokens, selects the exact `max_groups` highest-scoring groups from `scores[t, 0..complete_t]`,
// breaking all ties (including -0.0 / +0.0 ReLU zeros) deterministically by lowest group index g first,
// and emits the selected group indices sorted in ascending order into `selected_groups[t, 0..max_groups]`.
// Skips tokens with `complete_t <= max_groups` (those attend densely).
// Grid: tokens, Block: 256.
__global__ void attn_indexer_topk_kernel(
    const float* __restrict__ scores,
    int* __restrict__ selected_groups,
    int tokens,
    int past_len,
    int complete_stride,
    int group,
    int max_groups
) {
    const int t = blockIdx.x;
    if (t >= tokens) return;

    const int seen_t = past_len + t + 1;
    const int complete_t = seen_t / group;
    if (complete_t <= max_groups) return;

    const int tid = threadIdx.x;
    const float* row = scores + static_cast<size_t>(t) * complete_stride;
    int* out = selected_groups + static_cast<size_t>(t) * max_groups;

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

    // 4-pass 8-bit MSB radix select to find exact K-th largest sortable u32 key `s_prefix`
    // and exact number of tie elements `s_rem_k` needed at `key == s_prefix`.
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        const uint32_t pmask = s_prefix_mask;
        for (int g = tid; g < complete_t; g += 256) {
            const uint32_t key = float_to_ord_u32(row[g]);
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

    // Deterministic single pass in ascending g order: take all (key > thresh) + first s_eq_left of (key == thresh).
    for (int base = 0; base < complete_t; base += 256) {
        const int g = base + tid;
        const bool in_range = (g < complete_t);
        const uint32_t key = in_range ? float_to_ord_u32(row[g]) : 0u;
        const int is_gt = (in_range && key > thresh) ? 1 : 0;
        const int is_eq = (in_range && key == thresh) ? 1 : 0;

        int eq_total = 0;
        const int eq_rank = block_exclusive_scan_256(is_eq, eq_total);
        const int take = (is_gt || (is_eq && eq_rank < s_eq_left)) ? 1 : 0;

        int take_total = 0;
        const int take_rank = block_exclusive_scan_256(take, take_total);
        if (take) {
            out[s_out_pos + take_rank] = g;
        }
        __syncthreads();
        if (tid == 0) {
            s_out_pos += take_total;
            s_eq_left = (s_eq_left > eq_total) ? (s_eq_left - eq_total) : 0;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------- Kernel 3: Split-K Sparse Flash Decoding (T = 1)

// Static grid (ATTN_NUM_SPLITS=64, kv_heads), Block = share * 32 (1 warp per GQA query head).
// Requires dim <= 256 (<= 8 floats/lane in registers; Qwen4 dim=256, tiny dim=32).
template <typename T>
__global__ void attn_sparse_decode_splitk_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k_slab,
    const T* __restrict__ v_slab,
    const int* __restrict__ selected_groups,
    float* __restrict__ partial_lse,
    float* __restrict__ partial_out,
    int total_tokens,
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

    const int complete = total_tokens / group;
    const bool is_sparse = (complete > max_groups);
    const int sparse_body = max_groups * group;
    const int tail_rem = total_tokens - complete * group;
    const int M = is_sparse ? (sparse_body + tail_rem) : total_tokens;

    const int chunk = (M + ATTN_NUM_SPLITS - 1) / ATTN_NUM_SPLITS;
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

    // Load query vector for this warp into registers (<= 8 floats/lane for dim <= 256).
    float q_reg[8];
    float acc[8];
    const T* q_row = q + static_cast<size_t>(qh) * dim;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int d = lane + m * 32;
        q_reg[m] = (d < dim) ? qwen4::to_f32(q_row[d]) : 0.0f;
        acc[m] = 0.0f;
    }

    __shared__ float s_k[ATTN_TILE_KV][256];
    __shared__ float s_v[ATTN_TILE_KV][256];

    float m_i = -INFINITY;
    float l_i = 0.0f;

    const int block_threads = share * 32;
    for (int idx0 = start; idx0 < end; idx0 += ATTN_TILE_KV) {
        const int tile_n = (idx0 + ATTN_TILE_KV <= end) ? ATTN_TILE_KV : (end - idx0);
        const int total_elems = tile_n * dim;

        // Cooperative coalesced load of tile_n KV rows into SMEM, shared across all GQA query warps!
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

// Combines ATTN_NUM_SPLITS partials for head qh, optionally fuses `* sigmoid(gate)` from `proj` (when proj != nullptr).
// Grid: heads, Block: min(256, pow2 >= dim).
template <typename T>
__global__ void attn_decode_combine_gate_kernel(
    const float* __restrict__ partial_lse,
    const float* __restrict__ partial_out,
    const T* __restrict__ proj,
    T* __restrict__ out,
    int heads,
    int dim
) {
    const int qh = blockIdx.x;
    __shared__ float s_lse[ATTN_NUM_SPLITS];
    __shared__ float s_w[ATTN_NUM_SPLITS];

    for (int s = threadIdx.x; s < ATTN_NUM_SPLITS; s += blockDim.x) {
        s_lse[s] = partial_lse[static_cast<size_t>(s) * heads + qh];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float max_l = -INFINITY;
        for (int s = 0; s < ATTN_NUM_SPLITS; ++s) {
            max_l = fmaxf(max_l, s_lse[s]);
        }
        float sum_w = 0.0f;
        for (int s = 0; s < ATTN_NUM_SPLITS; ++s) {
            const float w = (s_lse[s] > -INFINITY && isfinite(max_l)) ? expf(s_lse[s] - max_l) : 0.0f;
            s_w[s] = w;
            sum_w += w;
        }
        const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
        for (int s = 0; s < ATTN_NUM_SPLITS; ++s) {
            s_w[s] *= inv;
        }
    }
    __syncthreads();

    const T* gate_row = (proj != nullptr) ? (proj + static_cast<size_t>(qh) * (2 * dim) + dim) : nullptr;
    T* dst = out + static_cast<size_t>(qh) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float val = 0.0f;
        for (int s = 0; s < ATTN_NUM_SPLITS; ++s) {
            const float w = s_w[s];
            if (w > 0.0f) {
                val = fmaf(w, partial_out[(static_cast<size_t>(s) * heads + qh) * dim + d], val);
            }
        }
        if (gate_row != nullptr) {
            val *= sigmoid_f32(qwen4::to_f32(gate_row[d]));
        }
        dst[d] = qwen4::from_f32<T>(val);
    }
}

// ---------------------------------------------------------------- Kernel 4: Sparse FlashAttention Prefill (T > 1)

// Grid: (tokens, kv_heads), Block: share * 32 (1 warp per GQA query head).
// When proj != nullptr, fuses `* sigmoid(gate)` and writes `out[t, qh * dim + d]` (`[T, heads * dim]`).
// When proj == nullptr (standalone `CudaOps::sparse_attention`), writes `out[qh, t, d]` (`[heads, T, dim]`).
template <typename T>
__global__ void attn_sparse_prefill_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k_slab,
    const T* __restrict__ v_slab,
    const int* __restrict__ selected_groups,
    const T* __restrict__ proj,
    T* __restrict__ out,
    int tokens,
    int past_len,
    int heads,
    int kv_heads,
    int dim,
    int group,
    int max_groups,
    int proj_cols,
    float scale,
    bool q_is_htd
) {
    const int t = blockIdx.x;
    const int kv_h = blockIdx.y;
    if (t >= tokens) return;

    const int share = heads / kv_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh = kv_h * share + warp;

    const int seen_t = past_len + t + 1;
    const int complete_t = seen_t / group;
    const bool is_sparse = (complete_t > max_groups);
    const int sparse_body = max_groups * group;
    const int tail_rem = seen_t - complete_t * group;
    const int M = is_sparse ? (sparse_body + tail_rem) : seen_t;
    const int* sel_t = is_sparse ? (selected_groups + static_cast<size_t>(t) * max_groups) : nullptr;

    float q_reg[8];
    float acc[8];
    const T* q_row = q_is_htd
        ? (q + (static_cast<size_t>(qh) * tokens + t) * dim)
        : (q + (static_cast<size_t>(t) * heads + qh) * dim);
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int d = lane + m * 32;
        q_reg[m] = (d < dim) ? qwen4::to_f32(q_row[d]) : 0.0f;
        acc[m] = 0.0f;
    }

    __shared__ float s_k[ATTN_TILE_KV][256];
    __shared__ float s_v[ATTN_TILE_KV][256];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    const int block_threads = share * 32;

    for (int idx0 = 0; idx0 < M; idx0 += ATTN_TILE_KV) {
        const int tile_n = (idx0 + ATTN_TILE_KV <= M) ? ATTN_TILE_KV : (M - idx0);
        const int total_elems = tile_n * dim;

        for (int elem = threadIdx.x; elem < total_elems; elem += block_threads) {
            const int r = elem / dim;
            const int d = elem - r * dim;
            const int idx = idx0 + r;
            const int kv_pos = is_sparse
                ? ((idx < sparse_body) ? (sel_t[idx / group] * group + (idx % group))
                                       : (complete_t * group + (idx - sparse_body)))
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
    const T* gate_row = (proj != nullptr)
        ? (proj + static_cast<size_t>(t) * proj_cols + static_cast<size_t>(qh) * (2 * dim) + dim)
        : nullptr;
    T* dst = (proj != nullptr)
        ? (out + static_cast<size_t>(t) * (static_cast<size_t>(heads) * dim) + static_cast<size_t>(qh) * dim)
        : (out + (static_cast<size_t>(qh) * tokens + t) * dim);

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int d = lane + m * 32;
        if (d < dim) {
            float val = acc[m] * inv_l;
            if (gate_row != nullptr) {
                val *= sigmoid_f32(qwen4::to_f32(gate_row[d]));
            }
            dst[d] = qwen4::from_f32<T>(val);
        }
    }
}

// ---------------------------------------------------------------- Host launchers

int next_pow2_clamped(int n) {
    int t = 32;
    while (t < n && t < 256) t <<= 1;
    return t;
}

template <typename T>
int launch_attn_prep_and_slab_update(
    const T* proj, const T* cos_in, const T* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    T* q_out, float* sq_out, T* k_slab, T* v_slab, float* index_slab, T* tail,
    int tokens, int past_len, int heads, int kv_heads, int dim,
    int search_heads, int search_dim, int rotary, int group, float eps, cudaStream_t stream
) {
    const int k_off = heads * 2 * dim;
    const int v_off = k_off + kv_heads * dim;
    const int sq_off = v_off + kv_heads * dim;
    const int sk_off = sq_off + search_heads * search_dim;
    const int proj_cols = sk_off + search_dim;

    const int max_d = (dim > search_dim) ? dim : search_dim;
    const int prep_threads = next_pow2_clamped(max_d);
    const dim3 prep_grid(tokens, heads + kv_heads + search_heads);
    attn_qk_norm_rope_kv_write_kernel<T><<<prep_grid, prep_threads, 0, stream>>>(
        proj, cos_in, sin_in, q_scale, k_scale, sq_scale,
        q_out, sq_out, k_slab, v_slab,
        tokens, past_len, heads, kv_heads, dim, search_heads, search_dim, rotary, proj_cols, eps
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const int tail_len = past_len % group;
    const int have = tail_len + tokens;
    const int new_groups = have / group;
    const int rem = have - new_groups * group;

    if (new_groups > 0) {
        const int comp_threads = next_pow2_clamped(search_dim);
        attn_compress_groups_kernel<T><<<new_groups, comp_threads, 0, stream>>>(
            proj, cos_in, sin_in, tail, sk_scale, index_slab,
            past_len, group, search_dim, rotary, proj_cols, sk_off, eps
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    if (rem > 0) {
        attn_write_tail_kernel<T><<<1, 256, 0, stream>>>(
            proj, cos_in, sin_in, tail, tokens, past_len, group, search_dim, rotary, proj_cols, sk_off
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    return static_cast<int>(cudaSuccess);
}

template <typename T>
int launch_attn_sparse_forward(
    const T* q, const T* k_slab, const T* v_slab,
    const float* sq, const float* index_slab, const T* proj,
    float* scratch_scores, int* scratch_sel, float* scratch_lse, float* scratch_part_out,
    T* out,
    int tokens, int past_len, int heads, int kv_heads, int dim,
    int search_heads, int search_dim, int limit, int group, int proj_cols,
    bool q_is_htd, bool has_precomputed_scores, cudaStream_t stream
) {
    const int total_tokens = past_len + tokens;
    const int complete_total = total_tokens / group;
    const int max_groups = limit / group;
    const float scale = rsqrtf(static_cast<float>(dim));
    const int share = heads / kv_heads;
    const int block_threads = share * 32;

    if (complete_total > max_groups) {
        if (!has_precomputed_scores) {
            const dim3 score_grid((complete_total + 7) / 8, tokens);
            const size_t smem = static_cast<size_t>(search_heads) * search_dim * sizeof(float);
            attn_indexer_score_kernel<<<score_grid, 256, smem, stream>>>(
                sq, index_slab, scratch_scores, tokens, complete_total, search_heads, search_dim
            );
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return static_cast<int>(err);
        }

        attn_indexer_topk_kernel<<<tokens, 256, 0, stream>>>(
            scratch_scores, scratch_sel, tokens, past_len, complete_total, group, max_groups
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    if (tokens == 1) {
        const dim3 split_grid(ATTN_NUM_SPLITS, kv_heads);
        attn_sparse_decode_splitk_kernel<T><<<split_grid, block_threads, 0, stream>>>(
            q, k_slab, v_slab, scratch_sel, scratch_lse, scratch_part_out,
            total_tokens, heads, kv_heads, dim, group, max_groups, scale
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);

        const int comb_threads = next_pow2_clamped(dim);
        attn_decode_combine_gate_kernel<T><<<heads, comb_threads, 0, stream>>>(
            scratch_lse, scratch_part_out, proj, out, heads, dim
        );
        return static_cast<int>(cudaGetLastError());
    }

    const dim3 prefill_grid(tokens, kv_heads);
    attn_sparse_prefill_kernel<T><<<prefill_grid, block_threads, 0, stream>>>(
        q, k_slab, v_slab, scratch_sel, proj, out,
        tokens, past_len, heads, kv_heads, dim, group, max_groups, proj_cols, scale, q_is_htd
    );
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

int qwen4_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    if (bytes == 0 || dst == src) return static_cast<int>(cudaSuccess);
    return static_cast<int>(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream));
}

int qwen4_attn_prep_and_slab_update_f32(
    const float* proj, const float* cos_in, const float* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    float* q_out, float* sq_out, float* k_slab, float* v_slab, float* index_slab, float* tail,
    int tokens, int past_len, int heads, int kv_heads, int dim,
    int search_heads, int search_dim, int rotary, int group, float eps, cudaStream_t stream
) {
    return launch_attn_prep_and_slab_update<float>(
        proj, cos_in, sin_in, q_scale, k_scale, sq_scale, sk_scale,
        q_out, sq_out, k_slab, v_slab, index_slab, tail,
        tokens, past_len, heads, kv_heads, dim, search_heads, search_dim, rotary, group, eps, stream
    );
}

int qwen4_attn_prep_and_slab_update_bf16(
    const __nv_bfloat16* proj, const __nv_bfloat16* cos_in, const __nv_bfloat16* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    __nv_bfloat16* q_out, float* sq_out, __nv_bfloat16* k_slab, __nv_bfloat16* v_slab, float* index_slab, __nv_bfloat16* tail,
    int tokens, int past_len, int heads, int kv_heads, int dim,
    int search_heads, int search_dim, int rotary, int group, float eps, cudaStream_t stream
) {
    return launch_attn_prep_and_slab_update<__nv_bfloat16>(
        proj, cos_in, sin_in, q_scale, k_scale, sq_scale, sk_scale,
        q_out, sq_out, k_slab, v_slab, index_slab, tail,
        tokens, past_len, heads, kv_heads, dim, search_heads, search_dim, rotary, group, eps, stream
    );
}

int qwen4_attn_sparse_forward_f32(
    const float* q, const float* k_slab, const float* v_slab,
    const float* sq, const float* index_slab, const float* proj,
    float* scratch_scores, int* scratch_sel, float* scratch_lse, float* scratch_part_out,
    float* out,
    int tokens, int past_len, int heads, int kv_heads, int dim,
    int search_heads, int search_dim, int limit, int group, int proj_cols,
    int q_is_htd, int has_precomputed_scores, cudaStream_t stream
) {
    return launch_attn_sparse_forward<float>(
        q, k_slab, v_slab, sq, index_slab, proj,
        scratch_scores, scratch_sel, scratch_lse, scratch_part_out, out,
        tokens, past_len, heads, kv_heads, dim, search_heads, search_dim, limit, group, proj_cols,
        q_is_htd != 0, has_precomputed_scores != 0, stream
    );
}

int qwen4_attn_sparse_forward_bf16(
    const __nv_bfloat16* q, const __nv_bfloat16* k_slab, const __nv_bfloat16* v_slab,
    const float* sq, const float* index_slab, const __nv_bfloat16* proj,
    float* scratch_scores, int* scratch_sel, float* scratch_lse, float* scratch_part_out,
    __nv_bfloat16* out,
    int tokens, int past_len, int heads, int kv_heads, int dim,
    int search_heads, int search_dim, int limit, int group, int proj_cols,
    int q_is_htd, int has_precomputed_scores, cudaStream_t stream
) {
    return launch_attn_sparse_forward<__nv_bfloat16>(
        q, k_slab, v_slab, sq, index_slab, proj,
        scratch_scores, scratch_sel, scratch_lse, scratch_part_out, out,
        tokens, past_len, heads, kv_heads, dim, search_heads, search_dim, limit, group, proj_cols,
        q_is_htd != 0, has_precomputed_scores != 0, stream
    );
}

int qwen4_attn_indexer_topk_f32(
    const float* scores, int* selected_groups,
    int tokens, int past_len, int complete_stride, int group, int max_groups, cudaStream_t stream
) {
    attn_indexer_topk_kernel<<<tokens, 256, 0, stream>>>(
        scores, selected_groups, tokens, past_len, complete_stride, group, max_groups
    );
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
