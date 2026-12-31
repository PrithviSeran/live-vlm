#pragma once

#include "common.cuh"

namespace qwen4 {

constexpr int ATTN_NUM_SPLITS = 64;

template <typename T>
__host__ __device__ __forceinline__ constexpr int attn_tile_kv() {
    return (sizeof(T) == 2) ? 16 : 8;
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

// Applies RMSNorm + partial mRoPE to a vector already loaded in `s_vec[0..dim]` with partial `sq`.
// `UseRsqrt` selects `rsqrtf` vs `1.0f / sqrtf` (1 ULP in IEEE mode); `RoundBeforeRope` selects
// whether normalized values and FP32 outputs round-trip through `T` to match exact call-site semantics.
template <typename OutT, typename T, bool UseRsqrt = true, bool RoundBeforeRope = false>
__device__ __forceinline__ void rmsnorm_partial_rope_smem(
    float* s_vec,
    float sq,
    const float* __restrict__ scale,
    const T* __restrict__ cos_row,
    const T* __restrict__ sin_row,
    OutT* __restrict__ dst,
    int dim,
    int rotary,
    float eps
) {
    __shared__ float s_inv;
    sq = block_reduce_sum(sq);
    if (threadIdx.x == 0) {
        const float denom = sq / static_cast<float>(dim) + eps;
        s_inv = UseRsqrt ? rsqrtf(denom) : (1.0f / sqrtf(denom));
    }
    __syncthreads();
    const float inv = s_inv;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float v = s_vec[d] * inv * scale[d];
        s_vec[d] = RoundBeforeRope ? to_f32(from_f32<T>(v)) : v;
    }
    __syncthreads();

    const int half = rotary >> 1;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float val = s_vec[d];
        if (d < rotary) {
            const float c = to_f32(cos_row[d]);
            const float s = to_f32(sin_row[d]);
            const float partner = (d < half) ? -s_vec[d + half] : s_vec[d - half];
            val = fmaf(val, c, partner * s);
        }
        if constexpr (RoundBeforeRope && sizeof(OutT) == 4 && sizeof(T) == 2) {
            dst[d] = to_f32(from_f32<T>(val));
        } else {
            dst[d] = from_f32<OutT>(val);
        }
    }
}

template <typename OutT, typename T, bool UseRsqrt = true, bool RoundBeforeRope = false>
__device__ __forceinline__ void rmsnorm_partial_rope_from_src(
    float* s_vec,
    const T* __restrict__ src,
    const float* __restrict__ scale,
    const T* __restrict__ cos_row,
    const T* __restrict__ sin_row,
    OutT* __restrict__ dst,
    int dim,
    int rotary,
    float eps
) {
    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float v = to_f32(src[d]);
        s_vec[d] = v;
        sq = fmaf(v, v, sq);
    }
    rmsnorm_partial_rope_smem<OutT, T, UseRsqrt, RoundBeforeRope>(
        s_vec, sq, scale, cos_row, sin_row, dst, dim, rotary, eps
    );
}

// Warp-level indexer score for one group g: sum_{sh} relu(dot(s_sq[sh], idx_row)).
__device__ __forceinline__ float attn_indexer_score_group(
    const float* __restrict__ s_sq,
    const float* __restrict__ idx_row,
    int search_heads,
    int search_dim,
    int lane
) {
    float total_score = 0.0f;
    if ((search_dim & 3) == 0 && is_aligned16(s_sq) && is_aligned16(idx_row)) {
        const int n4 = search_dim >> 2;
        const float4* k4 = reinterpret_cast<const float4*>(idx_row);
        if (n4 <= 32) {
            const float4 kv = (lane < n4) ? k4[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int sh = 0; sh < search_heads; ++sh) {
                const float4* q4 = reinterpret_cast<const float4*>(s_sq + sh * search_dim);
                float dot = 0.0f;
                if (lane < n4) {
                    const float4 qv = q4[lane];
                    dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0 && dot > 0.0f) {
                    total_score += dot;
                }
            }
            return total_score;
        }
        for (int sh = 0; sh < search_heads; ++sh) {
            const float4* q4 = reinterpret_cast<const float4*>(s_sq + sh * search_dim);
            float dot = 0.0f;
            for (int d = lane; d < n4; d += 32) {
                const float4 qv = q4[d];
                const float4 kv = k4[d];
                dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, fmaf(qv.w, kv.w, dot))));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0 && dot > 0.0f) {
                total_score += dot;
            }
        }
        return total_score;
    }

    for (int sh = 0; sh < search_heads; ++sh) {
        const float* sq_h = s_sq + sh * search_dim;
        float dot = 0.0f;
        for (int d = lane; d < search_dim; d += 32) {
            dot = fmaf(sq_h[d], idx_row[d], dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0 && dot > 0.0f) {
            total_score += dot;
        }
    }
    return total_score;
}

// Deterministic 256-thread 4-pass 8-bit MSB radix top-K (breaks all ties by lowest index first, outputs ascending).
__device__ __forceinline__ void radix_topk_block_256(
    const float* __restrict__ row,
    int* __restrict__ out,
    int complete,
    int max_groups
) {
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
            const uint32_t key = float_to_ord_u32(row[g]);
            if ((key & pmask) == pref) {
                atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        // Parallel 8-warp reverse prefix scan over the 256 histogram buckets (tid 0 -> bucket 255).
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int cnt = static_cast<int>(s_hist[255 - tid]);
        int val = cnt;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, val, offset);
            if (lane >= offset) val += n;
        }
        __shared__ int s_warp_sum[8];
        if (lane == 31) s_warp_sum[warp] = val;
        __syncthreads();

        int warp_excl = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) warp_excl += s_warp_sum[w];
        }
        const int incl = warp_excl + val;
        const int excl = incl - cnt;
        const int rem = s_rem_k;
        if (excl < rem && rem <= incl) {
            const uint32_t chosen = static_cast<uint32_t>(255 - tid);
            s_prefix = pref | (chosen << shift);
            s_prefix_mask = pmask | (0xffu << shift);
            s_rem_k = rem - excl;
        } else if (tid == 0 && rem <= 0) {
            s_prefix_mask = pmask | (0xffu << shift);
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

// Tiled cooperative-SMEM online-softmax loop shared across GQA query warps (dim <= 256).
// When `Contig8 == true` (BF16, dim == 256), lane owns contiguous elements [lane*8 .. lane*8+7]
// and reads `s_k[r]` / `s_v[r]` via conflict-free 128-bit `uint4` SMEM loads.
template <typename T, bool Contig8 = false>
__device__ __forceinline__ void attn_flash_kv_loop(
    const float q_reg[8],
    float acc[8],
    float& m_i,
    float& l_i,
    const T* __restrict__ k_slab,
    const T* __restrict__ v_slab,
    const int* __restrict__ sel_groups,
    int start,
    int end,
    bool is_sparse,
    int sparse_body,
    int complete,
    int group,
    int kv_h,
    int kv_heads,
    int dim,
    float scale,
    int block_threads,
    int lane
) {
    constexpr int TILE_KV = attn_tile_kv<T>();
    __shared__ __align__(16) T s_k[TILE_KV][256];
    __shared__ __align__(16) T s_v[TILE_KV][256];

    const bool use_vec8 = (sizeof(T) == 2) && ((dim & 7) == 0)
        && is_aligned16(k_slab) && is_aligned16(v_slab);

    for (int idx0 = start; idx0 < end; idx0 += TILE_KV) {
        const int tile_n = (idx0 + TILE_KV <= end) ? TILE_KV : (end - idx0);

        if constexpr (sizeof(T) == 2) {
            if (use_vec8) {
                const int n8 = dim >> 3;
                const int total_vec = tile_n * n8;
                for (int elem = threadIdx.x; elem < total_vec; elem += block_threads) {
                    const int r = elem / n8;
                    const int d8 = elem - r * n8;
                    const int idx = idx0 + r;
                    const int kv_pos = is_sparse
                        ? ((idx < sparse_body) ? (sel_groups[idx / group] * group + (idx % group))
                                               : (complete * group + (idx - sparse_body)))
                        : idx;
                    const size_t kv_base = (static_cast<size_t>(kv_pos) * kv_heads + kv_h) * dim;
                    reinterpret_cast<uint4*>(s_k[r])[d8] = reinterpret_cast<const uint4*>(k_slab + kv_base)[d8];
                    reinterpret_cast<uint4*>(s_v[r])[d8] = reinterpret_cast<const uint4*>(v_slab + kv_base)[d8];
                }
            } else {
                const int total_elems = tile_n * dim;
                for (int elem = threadIdx.x; elem < total_elems; elem += block_threads) {
                    const int r = elem / dim;
                    const int d = elem - r * dim;
                    const int idx = idx0 + r;
                    const int kv_pos = is_sparse
                        ? ((idx < sparse_body) ? (sel_groups[idx / group] * group + (idx % group))
                                               : (complete * group + (idx - sparse_body)))
                        : idx;
                    const size_t kv_off = (static_cast<size_t>(kv_pos) * kv_heads + kv_h) * dim + d;
                    s_k[r][d] = k_slab[kv_off];
                    s_v[r][d] = v_slab[kv_off];
                }
            }
        } else {
            const int total_elems = tile_n * dim;
            for (int elem = threadIdx.x; elem < total_elems; elem += block_threads) {
                const int r = elem / dim;
                const int d = elem - r * dim;
                const int idx = idx0 + r;
                const int kv_pos = is_sparse
                    ? ((idx < sparse_body) ? (sel_groups[idx / group] * group + (idx % group))
                                           : (complete * group + (idx - sparse_body)))
                    : idx;
                const size_t kv_off = (static_cast<size_t>(kv_pos) * kv_heads + kv_h) * dim + d;
                s_k[r][d] = k_slab[kv_off];
                s_v[r][d] = v_slab[kv_off];
            }
        }
        __syncthreads();

        if constexpr (Contig8 && sizeof(T) == 2) {
            for (int r = 0; r < tile_n; ++r) {
                const uint4 kv = reinterpret_cast<const uint4*>(s_k[r])[lane];
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
                float dot = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float2 kf = __bfloat1622float2(k2[c]);
                    dot = fmaf(q_reg[2 * c], kf.x, dot);
                    dot = fmaf(q_reg[2 * c + 1], kf.y, dot);
                }
                dot = warp_reduce_sum(dot) * scale;

                const float m_new = fmaxf(m_i, dot);
                const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
                const float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;

                const uint4 vv = reinterpret_cast<const uint4*>(s_v[r])[lane];
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float2 vf = __bfloat1622float2(v2[c]);
                    acc[2 * c] = fmaf(p, vf.x, acc[2 * c] * alpha);
                    acc[2 * c + 1] = fmaf(p, vf.y, acc[2 * c + 1] * alpha);
                }
            }
        } else {
            for (int r = 0; r < tile_n; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int d = lane + m * 32;
                    if (d < dim) dot = fmaf(q_reg[m], to_f32(s_k[r][d]), dot);
                }
                dot = warp_reduce_sum(dot) * scale;

                const float m_new = fmaxf(m_i, dot);
                const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
                const float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;

                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int d = lane + m * 32;
                    if (d < dim) acc[m] = fmaf(p, to_f32(s_v[r][d]), acc[m] * alpha);
                }
            }
        }
        __syncthreads();
    }
}

// Split-K combine + optional `* sigmoid(gate)` for 1 token, 1 block per head `qh = blockIdx.x`.
template <typename T, int NumSplits = ATTN_NUM_SPLITS>
__device__ __forceinline__ void attn_decode_combine_gate_block(
    const float* __restrict__ partial_lse,
    const float* __restrict__ partial_out,
    const T* __restrict__ proj,
    T* __restrict__ out,
    int heads,
    int dim
) {
    const int qh = blockIdx.x;
    __shared__ float s_lse[NumSplits];
    __shared__ float s_w[NumSplits];

    float lmax = -INFINITY;
    for (int s = threadIdx.x; s < NumSplits; s += blockDim.x) {
        const float v = partial_lse[static_cast<size_t>(s) * heads + qh];
        s_lse[s] = v;
        lmax = fmaxf(lmax, v);
    }
    const float max_l = block_reduce_max(lmax);

    float lsum = 0.0f;
    for (int s = threadIdx.x; s < NumSplits; s += blockDim.x) {
        const float v = s_lse[s];
        const float w = (v > -INFINITY && isfinite(max_l)) ? expf(v - max_l) : 0.0f;
        s_w[s] = w;
        lsum += w;
    }
    const float sum_w = block_reduce_sum(lsum);
    const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    for (int s = threadIdx.x; s < NumSplits; s += blockDim.x) {
        s_w[s] *= inv;
    }
    __syncthreads();

    const T* gate_row = (proj != nullptr) ? (proj + static_cast<size_t>(qh) * (2 * dim) + dim) : nullptr;
    T* dst = out + static_cast<size_t>(qh) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float val = 0.0f;
        for (int s = 0; s < NumSplits; ++s) {
            const float w = s_w[s];
            if (w > 0.0f) {
                val = fmaf(w, partial_out[(static_cast<size_t>(s) * heads + qh) * dim + d], val);
            }
        }
        if (gate_row != nullptr) {
            val *= sigmoid_f32(to_f32(gate_row[d]));
        }
        dst[d] = from_f32<T>(val);
    }
}

// Split-K Sparse Flash Decoding kernel body (T = 1), shared by sparse_attn.cu (host past_len),
// graph.cu (device past_len), and batch.cu (configurable NumSplits).
template <typename T, int NumSplits = ATTN_NUM_SPLITS>
__device__ __forceinline__ void attn_sparse_decode_splitk_body(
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

    const int chunk = (M + NumSplits - 1) / NumSplits;
    const int start = split * chunk;
    const int end = (start + chunk < M) ? (start + chunk) : M;

    if (start >= end) {
        if (lane == 0) partial_lse[static_cast<size_t>(split) * heads + qh] = -INFINITY;
        for (int d = lane; d < dim; d += 32) {
            partial_out[(static_cast<size_t>(split) * heads + qh) * dim + d] = 0.0f;
        }
        return;
    }

    float q_reg[8];
    float acc[8];
    const T* q_row = q + static_cast<size_t>(qh) * dim;
    float* out_row = partial_out + (static_cast<size_t>(split) * heads + qh) * dim;
    float m_i = -INFINITY;
    float l_i = 0.0f;

    if constexpr (sizeof(T) == 2) {
        if (dim == 256 && is_aligned16(q_row) && is_aligned16(out_row)) {
            const uint4 qv = reinterpret_cast<const uint4*>(q_row)[lane];
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float2 qf = __bfloat1622float2(q2[c]);
                q_reg[2 * c] = qf.x;
                q_reg[2 * c + 1] = qf.y;
                acc[2 * c] = 0.0f;
                acc[2 * c + 1] = 0.0f;
            }
            attn_flash_kv_loop<T, true>(
                q_reg, acc, m_i, l_i, k_slab, v_slab, selected_groups,
                start, end, is_sparse, sparse_body, complete, group, kv_h, kv_heads, dim, scale, share * 32, lane
            );
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            if (lane == 0) {
                partial_lse[static_cast<size_t>(split) * heads + qh] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -INFINITY;
            }
            float4* out4 = reinterpret_cast<float4*>(out_row);
            out4[2 * lane] = make_float4(acc[0] * inv_l, acc[1] * inv_l, acc[2] * inv_l, acc[3] * inv_l);
            out4[2 * lane + 1] = make_float4(acc[4] * inv_l, acc[5] * inv_l, acc[6] * inv_l, acc[7] * inv_l);
            return;
        }
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int d = lane + m * 32;
        q_reg[m] = (d < dim) ? to_f32(q_row[d]) : 0.0f;
        acc[m] = 0.0f;
    }

    attn_flash_kv_loop<T, false>(
        q_reg, acc, m_i, l_i, k_slab, v_slab, selected_groups,
        start, end, is_sparse, sparse_body, complete, group, kv_h, kv_heads, dim, scale, share * 32, lane
    );

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    if (lane == 0) {
        partial_lse[static_cast<size_t>(split) * heads + qh] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -INFINITY;
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int d = lane + m * 32;
        if (d < dim) out_row[d] = acc[m] * inv_l;
    }
}

}  // namespace qwen4
