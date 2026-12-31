#include "attn_common.cuh"

#include <limits.h>
#include <math.h>
#include <mma.h>
#include <stddef.h>

namespace {

// ---------------------------------------------------------------- Kernel 1a: Q/K/SQ RMSNorm + partial mRoPE + KV slab write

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

    __shared__ float s_vec[256];

    if (b < heads) {
        qwen4::rmsnorm_partial_rope_from_src<T, T>(
            s_vec, p_row + static_cast<size_t>(b) * (2 * dim), q_scale, cos_row, sin_row,
            q_out + (static_cast<size_t>(t) * heads + b) * dim, dim, rotary, eps
        );
    } else if (b < heads + kv_heads) {
        const int kh = b - heads;
        const size_t kv_idx = (static_cast<size_t>(past_len + t) * kv_heads + kh) * dim;
        qwen4::rmsnorm_partial_rope_from_src<T, T>(
            s_vec, p_row + k_off + static_cast<size_t>(kh) * dim, k_scale, cos_row, sin_row,
            k_slab + kv_idx, dim, rotary, eps
        );
        const T* v_src = p_row + v_off + static_cast<size_t>(kh) * dim;
        T* v_dst = v_slab + kv_idx;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            v_dst[d] = v_src[d];
        }
    } else {
        const int sh = b - heads - kv_heads;
        if (sh >= search_heads) return;
        qwen4::rmsnorm_partial_rope_from_src<float, T>(
            s_vec, p_row + sq_off + static_cast<size_t>(sh) * search_dim, sq_scale, cos_row, sin_row,
            sq_out + (static_cast<size_t>(t) * search_heads + sh) * search_dim, search_dim, rotary, eps
        );
    }
}

// KV-only slab write for MTP prefill/catchup (`proj` is packed `[K, V, SK]` with `2*kv_heads*dim + search_dim` cols).
template <typename T>
__global__ void attn_kv_write_only_kernel(
    const T* __restrict__ proj,
    const T* __restrict__ cos_in,
    const T* __restrict__ sin_in,
    const float* __restrict__ k_scale,
    T* __restrict__ k_slab,
    T* __restrict__ v_slab,
    int tokens,
    int past_len,
    int kv_heads,
    int dim,
    int rotary,
    int proj_cols,
    float eps
) {
    const int t = blockIdx.x;
    const int kh = blockIdx.y;
    if (t >= tokens || kh >= kv_heads) return;

    const int v_off = kv_heads * dim;
    const T* p_row = proj + static_cast<size_t>(t) * proj_cols;
    const T* cos_row = cos_in + static_cast<size_t>(t) * rotary;
    const T* sin_row = sin_in + static_cast<size_t>(t) * rotary;
    const size_t kv_idx = (static_cast<size_t>(past_len + t) * kv_heads + kh) * dim;

    __shared__ float s_vec[256];
    qwen4::rmsnorm_partial_rope_from_src<T, T>(
        s_vec, p_row + static_cast<size_t>(kh) * dim, k_scale, cos_row, sin_row,
        k_slab + kv_idx, dim, rotary, eps
    );
    const T* v_src = p_row + v_off + static_cast<size_t>(kh) * dim;
    T* v_dst = v_slab + kv_idx;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        v_dst[d] = v_src[d];
    }
}

// ---------------------------------------------------------------- Kernel 1b: Group index compression + tail update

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

    __shared__ float s_mean[256];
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

    const T* cos0 = (idx0 < tail_len)
        ? (tail_in + static_cast<size_t>(idx0) * tail_stride + search_dim)
        : (cos_in + static_cast<size_t>(idx0 - tail_len) * rotary);
    const T* sin0 = (idx0 < tail_len)
        ? (tail_in + static_cast<size_t>(idx0) * tail_stride + search_dim + rotary)
        : (sin_in + static_cast<size_t>(idx0 - tail_len) * rotary);

    qwen4::rmsnorm_partial_rope_smem<float, T>(
        s_mean, sq, sk_scale, cos0, sin0,
        index_slab + static_cast<size_t>(old_complete + g) * search_dim, search_dim, rotary, eps
    );
}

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

// ---------------------------------------------------------------- Kernel 2a/2b: Indexer Score & Radix Top-K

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

    extern __shared__ float s_sq[];
    const int sq_elems = search_heads * search_dim;
    const float* sq_t = sq + static_cast<size_t>(t) * sq_elems;
    for (int i = threadIdx.x; i < sq_elems; i += blockDim.x) {
        s_sq[i] = sq_t[i];
    }
    __syncthreads();

    if (g >= complete_total) return;

    const float total_score = qwen4::attn_indexer_score_group(
        s_sq, index_slab + static_cast<size_t>(g) * search_dim, search_heads, search_dim, lane
    );
    if (lane == 0) {
        scores_out[static_cast<size_t>(t) * complete_total + g] = total_score * rsqrtf(static_cast<float>(search_dim));
    }
}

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
    const int complete_t = (past_len + t + 1) / group;
    if (complete_t <= max_groups) return;
    qwen4::radix_topk_block_256(
        scores + static_cast<size_t>(t) * complete_stride,
        selected_groups + static_cast<size_t>(t) * max_groups,
        complete_t,
        max_groups
    );
}

// ---------------------------------------------------------------- Kernel 3: Split-K Sparse Flash Decoding (T = 1)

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
    qwen4::attn_sparse_decode_splitk_body<T>(
        q, k_slab, v_slab, selected_groups, partial_lse, partial_out,
        total_tokens, heads, kv_heads, dim, group, max_groups, scale
    );
}

template <typename T>
__global__ void attn_decode_combine_gate_kernel(
    const float* __restrict__ partial_lse,
    const float* __restrict__ partial_out,
    const T* __restrict__ proj,
    T* __restrict__ out,
    int heads,
    int dim
) {
    qwen4::attn_decode_combine_gate_block<T>(partial_lse, partial_out, proj, out, heads, dim);
}

// ---------------------------------------------------------------- Kernel 4: Sparse FlashAttention Prefill (T > 1)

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

    float m_i = -INFINITY;
    float l_i = 0.0f;
    qwen4::attn_flash_kv_loop<T>(
        q_reg, acc, m_i, l_i, k_slab, v_slab, sel_t,
        0, M, is_sparse, sparse_body, complete_t, group, kv_h, kv_heads, dim, scale, share * 32, lane
    );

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
                val *= qwen4::sigmoid_f32(qwen4::to_f32(gate_row[d]));
            }
            dst[d] = qwen4::from_f32<T>(val);
        }
    }
}

// Stage P2.7G (G2): Q-tiled BF16 WMMA dense causal FlashAttention prefill (BQ=16, BKV=16, 4 warps = 128 threads).
// Cuts K/V HBM traffic 16x and runs Q@K^T and P@V on BF16 Tensor Cores with FP32 online softmax and fused gate.
// Dynamic SMEM: 128 * dim + 4800 bytes (36.7 KB at dim=256, <= 48 KB).
__global__ void attn_dense_prefill_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_slab,
    const __nv_bfloat16* __restrict__ v_slab,
    const __nv_bfloat16* __restrict__ proj,
    __nv_bfloat16* __restrict__ out,
    int tokens,
    int past_len,
    int heads,
    int kv_heads,
    int dim,
    int proj_cols,
    float scale,
    bool q_is_htd
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    const int q_start = blockIdx.x * 16;
    const int qh = blockIdx.y;
    if (q_start >= tokens || qh >= heads) return;

    const int q_count = (tokens - q_start < 16) ? (tokens - q_start) : 16;
    const int share = heads / kv_heads;
    const int kv_h = qh / share;
    const int kv_limit = past_len + q_start + q_count;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ unsigned char smem_raw[];
    __nv_bfloat16* s_q = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* s_kv = s_q + static_cast<size_t>(16) * dim;
    float* s_o = reinterpret_cast<float*>(s_kv + static_cast<size_t>(16) * dim);
    float* s_pv = s_o + static_cast<size_t>(16) * dim;
    __nv_bfloat16* s_p = reinterpret_cast<__nv_bfloat16*>(s_pv + 4 * 256);
    float* s_m = reinterpret_cast<float*>(s_p + 256);
    float* s_l = s_m + 16;
    float* s_alpha = s_l + 16;

    const int dim8 = dim >> 3;
    const int total_q8 = 16 * dim8;
    for (int idx = tid; idx < total_q8; idx += 128) {
        const int r = idx / dim8;
        const int c8 = idx - r * dim8;
        if (r < q_count) {
            const int t = q_start + r;
            const __nv_bfloat16* q_row = q_is_htd
                ? (q + (static_cast<size_t>(qh) * tokens + t) * dim)
                : (q + (static_cast<size_t>(t) * heads + qh) * dim);
            reinterpret_cast<uint4*>(s_q + r * dim)[c8] = reinterpret_cast<const uint4*>(q_row)[c8];
        } else {
            reinterpret_cast<uint4*>(s_q + r * dim)[c8] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const int total_o = 16 * dim;
    for (int idx = tid; idx < total_o; idx += 128) {
        s_o[idx] = 0.0f;
    }
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    __syncthreads();

    for (int kv0 = 0; kv0 < kv_limit; kv0 += 16) {
        const int kv_count = (kv_limit - kv0 < 16) ? (kv_limit - kv0) : 16;

        // 1. Load K tile [kv_count, dim] into s_kv (zero-padded to 16 rows).
        for (int idx = tid; idx < total_q8; idx += 128) {
            const int r = idx / dim8;
            const int c8 = idx - r * dim8;
            if (r < kv_count) {
                const size_t k_off = (static_cast<size_t>(kv0 + r) * kv_heads + kv_h) * dim;
                reinterpret_cast<uint4*>(s_kv + r * dim)[c8] = reinterpret_cast<const uint4*>(k_slab + k_off)[c8];
            } else {
                reinterpret_cast<uint4*>(s_kv + r * dim)[c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2. Compute S = Q @ K^T by splitting dim across the 4 warps.
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
        for (int d0 = warp * 16; d0 < dim; d0 += 64) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fk;
            wmma::load_matrix_sync(fq, s_q + d0, dim);
            wmma::load_matrix_sync(fk, s_kv + d0, dim);
            wmma::mma_sync(s_frag, fq, fk, s_frag);
        }
        wmma::store_matrix_sync(s_pv + warp * 256, s_frag, 16, wmma::mem_row_major);
        __syncthreads();

        // 3. Simultaneously: (a) threads 0..15 reduce warp partials + causal mask + online softmax into s_p/s_alpha,
        //    (b) all 128 threads load V tile [kv_count, dim] into s_kv (disjoint SMEM from s_pv/s_p/s_m/s_l/s_alpha).
        if (tid < 16) {
            const int r = tid;
            const int q_pos = past_len + q_start + r;
            float row_s[16];
            float tile_max = -INFINITY;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int k_pos = kv0 + c;
                if (r < q_count && c < kv_count && k_pos <= q_pos) {
                    const int cell = r * 16 + c;
                    const float v = (s_pv[cell] + s_pv[256 + cell] + s_pv[512 + cell] + s_pv[768 + cell]) * scale;
                    row_s[c] = v;
                    tile_max = fmaxf(tile_max, v);
                } else {
                    row_s[c] = -INFINITY;
                }
            }
            const float old_m = s_m[r];
            const float new_m = fmaxf(old_m, tile_max);
            const float alpha = (old_m == -INFINITY) ? 0.0f : expf(old_m - new_m);
            float tile_l = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const float p = (row_s[c] == -INFINITY) ? 0.0f : expf(row_s[c] - new_m);
                s_p[r * 16 + c] = qwen4::from_f32<__nv_bfloat16>(p);
                tile_l += p;
            }
            s_m[r] = new_m;
            s_l[r] = s_l[r] * alpha + tile_l;
            s_alpha[r] = alpha;
        }
        for (int idx = tid; idx < total_q8; idx += 128) {
            const int r = idx / dim8;
            const int c8 = idx - r * dim8;
            if (r < kv_count) {
                const size_t v_off = (static_cast<size_t>(kv0 + r) * kv_heads + kv_h) * dim;
                reinterpret_cast<uint4*>(s_kv + r * dim)[c8] = reinterpret_cast<const uint4*>(v_slab + v_off)[c8];
            } else {
                reinterpret_cast<uint4*>(s_kv + r * dim)[c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 4. Accumulate O = alpha * O + P @ V across the 4 warps (disjoint d0 columns per warp).
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fp;
        wmma::load_matrix_sync(fp, s_p, 16);
        for (int d0 = warp * 16; d0 < dim; d0 += 64) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fv;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv_frag;
            wmma::fill_fragment(pv_frag, 0.0f);
            wmma::load_matrix_sync(fv, s_kv + d0, dim);
            wmma::mma_sync(pv_frag, fp, fv, pv_frag);
            float* wpv = s_pv + warp * 256;
            wmma::store_matrix_sync(wpv, pv_frag, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                const int r = idx >> 4;
                const int c = idx & 15;
                float& dst_o = s_o[r * dim + d0 + c];
                dst_o = fmaf(dst_o, s_alpha[r], wpv[idx]);
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // 5. Epilogue: normalize by l and apply optional sigmoid(gate).
    const int out_elems = q_count * dim;
    for (int idx = tid; idx < out_elems; idx += 128) {
        const int r = idx / dim;
        const int d = idx - r * dim;
        const int t = q_start + r;
        const float l_val = s_l[r];
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float val = s_o[r * dim + d] * inv_l;
        if (proj != nullptr) {
            const __nv_bfloat16* gate_row = proj + static_cast<size_t>(t) * proj_cols + static_cast<size_t>(qh) * (2 * dim) + dim;
            val *= qwen4::sigmoid_f32(qwen4::to_f32(gate_row[d]));
            out[(static_cast<size_t>(t) * heads + qh) * dim + d] = qwen4::from_f32<__nv_bfloat16>(val);
        } else {
            out[(static_cast<size_t>(qh) * tokens + t) * dim + d] = qwen4::from_f32<__nv_bfloat16>(val);
        }
    }
#endif
}

// Stage P2.8: GQA-8 BF16 WMMA Tensor-Core Sparse Attention Prefill (16x16x16 MMA, BKV=32, 4 warps = 128 threads).
// When `complete_total > max_groups` (kv > 2048, 100% of live `--full-frames` prefills), all `share` (<= 16, Qwen4=8)
// GQA query heads of token `t` share identical `selected_groups[t]` and K/V tokens. Packing the `share` heads into the
// 16-row WMMA M-dimension runs Q_gqa @ K_sparse^T and P @ V_sparse on Tensor Cores with uint4 SMEM staging and strict
// FP32 online softmax + fused sigmoid(gate). Dynamic SMEM: 160 * dim + 5440 bytes (46,400 B <= 48 KB at dim = 256).
__global__ void attn_sparse_prefill_gqa_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_slab,
    const __nv_bfloat16* __restrict__ v_slab,
    const int* __restrict__ selected_groups,
    const __nv_bfloat16* __restrict__ proj,
    __nv_bfloat16* __restrict__ out,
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    const int t = blockIdx.x;
    const int kv_h = blockIdx.y;
    if (t >= tokens || kv_h >= kv_heads) return;

    const int share = heads / kv_heads;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int seen_t = past_len + t + 1;
    const int complete_t = seen_t / group;
    const bool is_sparse = (complete_t > max_groups);
    const int sparse_body = max_groups * group;
    const int tail_rem = seen_t - complete_t * group;
    const int M = is_sparse ? (sparse_body + tail_rem) : seen_t;
    const int* sel_t = is_sparse ? (selected_groups + static_cast<size_t>(t) * max_groups) : nullptr;

    extern __shared__ unsigned char smem_raw[];
    __nv_bfloat16* s_q = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* s_kv = s_q + static_cast<size_t>(16) * dim;
    float* s_o = reinterpret_cast<float*>(s_kv + static_cast<size_t>(32) * dim);
    float* s_pv = s_o + static_cast<size_t>(16) * dim;
    __nv_bfloat16* s_p = reinterpret_cast<__nv_bfloat16*>(s_pv + 4 * 256);
    float* s_m = reinterpret_cast<float*>(s_p + 16 * 32);
    float* s_l = s_m + 16;
    float* s_alpha = s_l + 16;
    int* s_kv_pos = reinterpret_cast<int*>(s_alpha + 16);

    const int dim8 = dim >> 3;
    const int total_q8 = 16 * dim8;
    for (int idx = tid; idx < total_q8; idx += 128) {
        const int r = idx / dim8;
        const int c8 = idx - r * dim8;
        if (r < share) {
            const int qh = kv_h * share + r;
            const __nv_bfloat16* q_row = q_is_htd
                ? (q + (static_cast<size_t>(qh) * tokens + t) * dim)
                : (q + (static_cast<size_t>(t) * heads + qh) * dim);
            reinterpret_cast<uint4*>(s_q + r * dim)[c8] = reinterpret_cast<const uint4*>(q_row)[c8];
        } else {
            reinterpret_cast<uint4*>(s_q + r * dim)[c8] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const int total_o = share * dim;
    for (int idx = tid; idx < total_o; idx += 128) {
        s_o[idx] = 0.0f;
    }
    for (int idx = tid; idx < 16 * 32; idx += 128) {
        s_p[idx] = qwen4::from_f32<__nv_bfloat16>(0.0f);
    }
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    __syncthreads();

    const int total_kv8 = 32 * dim8;
    const int kv_half = warp >> 1;  // 0 -> KV rows 0..15, 1 -> KV rows 16..31
    const int d_phase = warp & 1;   // 0 -> d = 0,32,..., 1 -> d = 16,48,...

    for (int idx0 = 0; idx0 < M; idx0 += 32) {
        const int tile_n = (M - idx0 < 32) ? (M - idx0) : 32;

        // 0. Precompute the 32 gathered KV token positions once per tile.
        if (tid < 32) {
            if (tid < tile_n) {
                const int pos = idx0 + tid;
                s_kv_pos[tid] = is_sparse
                    ? ((pos < sparse_body) ? (sel_t[pos / group] * group + (pos % group))
                                           : (complete_t * group + (pos - sparse_body)))
                    : pos;
            } else {
                s_kv_pos[tid] = 0;
            }
        }
        __syncthreads();

        // 1. Coalesced uint4 load of K tile [32, dim] into s_kv.
        for (int idx = tid; idx < total_kv8; idx += 128) {
            const int r = idx / dim8;
            const int c8 = idx - r * dim8;
            if (r < tile_n) {
                const size_t k_off = (static_cast<size_t>(s_kv_pos[r]) * kv_heads + kv_h) * dim;
                reinterpret_cast<uint4*>(s_kv + r * dim)[c8] = reinterpret_cast<const uint4*>(k_slab + k_off)[c8];
            } else {
                reinterpret_cast<uint4*>(s_kv + r * dim)[c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2. Compute S[16, 32] = Q[16, dim] @ K[32, dim]^T on BF16 Tensor Cores (2 warps/16-col K-half).
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
        const __nv_bfloat16* k_half_ptr = s_kv + static_cast<size_t>(kv_half * 16) * dim;
        for (int d0 = d_phase * 16; d0 < dim; d0 += 32) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fk;
            wmma::load_matrix_sync(fq, s_q + d0, dim);
            wmma::load_matrix_sync(fk, k_half_ptr + d0, dim);
            wmma::mma_sync(s_frag, fq, fk, s_frag);
        }
        wmma::store_matrix_sync(s_pv + warp * 256, s_frag, 16, wmma::mem_row_major);
        __syncthreads();

        // 3. Simultaneously: (a) threads 0..share-1 reduce warp partials + online softmax into s_p/s_alpha,
        //    (b) all 128 threads load V tile [32, dim] into s_kv (disjoint SMEM from s_pv/s_p/s_m/s_l/s_alpha).
        if (tid < share) {
            const int r = tid;
            float row_s[32];
            float tile_max = -INFINITY;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                if (c < tile_n) {
                    const int cell = r * 16 + c;
                    const float v = (s_pv[cell] + s_pv[256 + cell]) * scale;
                    row_s[c] = v;
                    tile_max = fmaxf(tile_max, v);
                } else {
                    row_s[c] = -INFINITY;
                }
            }
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                if (16 + c < tile_n) {
                    const int cell = r * 16 + c;
                    const float v = (s_pv[512 + cell] + s_pv[768 + cell]) * scale;
                    row_s[16 + c] = v;
                    tile_max = fmaxf(tile_max, v);
                } else {
                    row_s[16 + c] = -INFINITY;
                }
            }
            const float old_m = s_m[r];
            const float new_m = fmaxf(old_m, tile_max);
            const float alpha = (old_m == -INFINITY) ? 0.0f : expf(old_m - new_m);
            float tile_l = 0.0f;
            #pragma unroll
            for (int c = 0; c < 32; ++c) {
                const float p = (row_s[c] == -INFINITY) ? 0.0f : expf(row_s[c] - new_m);
                s_p[r * 32 + c] = qwen4::from_f32<__nv_bfloat16>(p);
                tile_l += p;
            }
            s_m[r] = new_m;
            s_l[r] = s_l[r] * alpha + tile_l;
            s_alpha[r] = alpha;
        }
        for (int idx = tid; idx < total_kv8; idx += 128) {
            const int r = idx / dim8;
            const int c8 = idx - r * dim8;
            if (r < tile_n) {
                const size_t v_off = (static_cast<size_t>(s_kv_pos[r]) * kv_heads + kv_h) * dim;
                reinterpret_cast<uint4*>(s_kv + r * dim)[c8] = reinterpret_cast<const uint4*>(v_slab + v_off)[c8];
            } else {
                reinterpret_cast<uint4*>(s_kv + r * dim)[c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 4. Accumulate O[share, dim] = alpha * O + P[16, 32] @ V[32, dim] across all 4 warps (disjoint d0).
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fp0, fp1;
        wmma::load_matrix_sync(fp0, s_p, 32);
        if (tile_n > 16) {
            wmma::load_matrix_sync(fp1, s_p + 16, 32);
        }
        for (int d0 = warp * 16; d0 < dim; d0 += 64) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fv0;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv_frag;
            wmma::fill_fragment(pv_frag, 0.0f);
            wmma::load_matrix_sync(fv0, s_kv + d0, dim);
            wmma::mma_sync(pv_frag, fp0, fv0, pv_frag);
            if (tile_n > 16) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fv1;
                wmma::load_matrix_sync(fv1, s_kv + static_cast<size_t>(16) * dim + d0, dim);
                wmma::mma_sync(pv_frag, fp1, fv1, pv_frag);
            }
            float* wpv = s_pv + warp * 256;
            wmma::store_matrix_sync(wpv, pv_frag, 16, wmma::mem_row_major);
            __syncwarp();
            const int valid_elems = share * 16;
            for (int idx = lane; idx < valid_elems; idx += 32) {
                const int r = idx >> 4;
                const int c = idx & 15;
                float& dst_o = s_o[r * dim + d0 + c];
                dst_o = fmaf(dst_o, s_alpha[r], wpv[idx]);
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // 5. Epilogue: normalize by l and apply optional sigmoid(gate).
    for (int idx = tid; idx < total_o; idx += 128) {
        const int r = idx / dim;
        const int d = idx - r * dim;
        const int qh = kv_h * share + r;
        const float l_val = s_l[r];
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float val = s_o[idx] * inv_l;
        if (proj != nullptr) {
            const __nv_bfloat16* gate_row = proj + static_cast<size_t>(t) * proj_cols + static_cast<size_t>(qh) * (2 * dim) + dim;
            val *= qwen4::sigmoid_f32(qwen4::to_f32(gate_row[d]));
            out[(static_cast<size_t>(t) * heads + qh) * dim + d] = qwen4::from_f32<__nv_bfloat16>(val);
        } else {
            out[(static_cast<size_t>(qh) * tokens + t) * dim + d] = qwen4::from_f32<__nv_bfloat16>(val);
        }
    }
#endif
}

// ---------------------------------------------------------------- Host launchers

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
    attn_qk_norm_rope_kv_write_kernel<T><<<dim3(tokens, heads + kv_heads + search_heads), qwen4::next_pow2_clamped(max_d), 0, stream>>>(
        proj, cos_in, sin_in, q_scale, k_scale, sq_scale,
        q_out, sq_out, k_slab, v_slab,
        tokens, past_len, heads, kv_heads, dim, search_heads, search_dim, rotary, proj_cols, eps
    );
    QWEN4_CUDA_CHECK_LAST();

    const int tail_len = past_len % group;
    const int have = tail_len + tokens;
    const int new_groups = have / group;
    const int rem = have - new_groups * group;

    if (new_groups > 0) {
        attn_compress_groups_kernel<T><<<new_groups, qwen4::next_pow2_clamped(search_dim), 0, stream>>>(
            proj, cos_in, sin_in, tail, sk_scale, index_slab,
            past_len, group, search_dim, rotary, proj_cols, sk_off, eps
        );
        QWEN4_CUDA_CHECK_LAST();
    }

    if (rem > 0) {
        attn_write_tail_kernel<T><<<1, 256, 0, stream>>>(
            proj, cos_in, sin_in, tail, tokens, past_len, group, search_dim, rotary, proj_cols, sk_off
        );
        QWEN4_CUDA_CHECK_LAST();
    }
    return static_cast<int>(cudaSuccess);
}

template <typename T>
int launch_attn_prep_kv_only(
    const T* proj, const T* cos_in, const T* sin_in,
    const float* k_scale, const float* sk_scale,
    T* k_slab, T* v_slab, float* index_slab, T* tail,
    int tokens, int past_len, int kv_heads, int dim,
    int search_dim, int rotary, int group, float eps, cudaStream_t stream
) {
    if (tokens <= 0) return static_cast<int>(cudaSuccess);
    const int sk_off = 2 * kv_heads * dim;
    const int proj_cols = sk_off + search_dim;

    const int max_d = (dim > search_dim) ? dim : search_dim;
    attn_kv_write_only_kernel<T><<<dim3(tokens, kv_heads), qwen4::next_pow2_clamped(max_d), 0, stream>>>(
        proj, cos_in, sin_in, k_scale, k_slab, v_slab,
        tokens, past_len, kv_heads, dim, rotary, proj_cols, eps
    );
    QWEN4_CUDA_CHECK_LAST();

    const int tail_len = past_len % group;
    const int have = tail_len + tokens;
    const int new_groups = have / group;
    const int rem = have - new_groups * group;

    if (new_groups > 0) {
        attn_compress_groups_kernel<T><<<new_groups, qwen4::next_pow2_clamped(search_dim), 0, stream>>>(
            proj, cos_in, sin_in, tail, sk_scale, index_slab,
            past_len, group, search_dim, rotary, proj_cols, sk_off, eps
        );
        QWEN4_CUDA_CHECK_LAST();
    }

    if (rem > 0) {
        attn_write_tail_kernel<T><<<1, 256, 0, stream>>>(
            proj, cos_in, sin_in, tail, tokens, past_len, group, search_dim, rotary, proj_cols, sk_off
        );
        QWEN4_CUDA_CHECK_LAST();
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
    const int block_threads = (heads / kv_heads) * 32;

    if (complete_total > max_groups) {
        if (!has_precomputed_scores) {
            const dim3 score_grid((complete_total + 7) / 8, tokens);
            const size_t smem = static_cast<size_t>(search_heads) * search_dim * sizeof(float);
            attn_indexer_score_kernel<<<score_grid, 256, smem, stream>>>(
                sq, index_slab, scratch_scores, tokens, complete_total, search_heads, search_dim
            );
            QWEN4_CUDA_CHECK_LAST();
        }
        attn_indexer_topk_kernel<<<tokens, 256, 0, stream>>>(
            scratch_scores, scratch_sel, tokens, past_len, complete_total, group, max_groups
        );
        QWEN4_CUDA_CHECK_LAST();
    }

    if (tokens == 1) {
        attn_sparse_decode_splitk_kernel<T><<<dim3(qwen4::ATTN_NUM_SPLITS, kv_heads), block_threads, 0, stream>>>(
            q, k_slab, v_slab, scratch_sel, scratch_lse, scratch_part_out,
            total_tokens, heads, kv_heads, dim, group, max_groups, scale
        );
        QWEN4_CUDA_CHECK_LAST();

        attn_decode_combine_gate_kernel<T><<<heads, qwen4::next_pow2_clamped(dim), 0, stream>>>(
            scratch_lse, scratch_part_out, proj, out, heads, dim
        );
        return static_cast<int>(cudaGetLastError());
    }

    if constexpr (sizeof(T) == 2) {
        const int share = heads / kv_heads;
        const bool wmma_common = qwen4::device_supports_bf16_wmma()
            && ((dim & 15) == 0) && (dim > 0) && (dim <= 256)
            && ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(k_slab) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(v_slab) & 15u) == 0u);
        const bool can_wmma_dense = wmma_common && (complete_total <= max_groups) && (tokens >= 16);
        if (can_wmma_dense) {
            const size_t smem = static_cast<size_t>(128) * static_cast<size_t>(dim) + 4800u;
            const dim3 grid((tokens + 15) / 16, heads);
            attn_dense_prefill_wmma_bf16_kernel<<<grid, 128, smem, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(q),
                reinterpret_cast<const __nv_bfloat16*>(k_slab),
                reinterpret_cast<const __nv_bfloat16*>(v_slab),
                reinterpret_cast<const __nv_bfloat16*>(proj),
                reinterpret_cast<__nv_bfloat16*>(out),
                tokens, past_len, heads, kv_heads, dim, proj_cols, scale, q_is_htd
            );
            return static_cast<int>(cudaGetLastError());
        }
        const bool can_wmma_sparse_gqa = wmma_common && (share >= 2) && (share <= 16);
        if (can_wmma_sparse_gqa) {
            const size_t smem = static_cast<size_t>(160) * static_cast<size_t>(dim) + 5440u;
            const dim3 grid(tokens, kv_heads);
            attn_sparse_prefill_gqa_wmma_bf16_kernel<<<grid, 128, smem, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(q),
                reinterpret_cast<const __nv_bfloat16*>(k_slab),
                reinterpret_cast<const __nv_bfloat16*>(v_slab),
                scratch_sel,
                reinterpret_cast<const __nv_bfloat16*>(proj),
                reinterpret_cast<__nv_bfloat16*>(out),
                tokens, past_len, heads, kv_heads, dim, group, max_groups, proj_cols, scale, q_is_htd
            );
            return static_cast<int>(cudaGetLastError());
        }
    }

    attn_sparse_prefill_kernel<T><<<dim3(tokens, kv_heads), block_threads, 0, stream>>>(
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

int qwen4_attn_prep_kv_only_f32(
    const float* proj, const float* cos_in, const float* sin_in,
    const float* k_scale, const float* sk_scale,
    float* k_slab, float* v_slab, float* index_slab, float* tail,
    int tokens, int past_len, int kv_heads, int dim,
    int search_dim, int rotary, int group, float eps, cudaStream_t stream
) {
    return launch_attn_prep_kv_only<float>(
        proj, cos_in, sin_in, k_scale, sk_scale, k_slab, v_slab, index_slab, tail,
        tokens, past_len, kv_heads, dim, search_dim, rotary, group, eps, stream
    );
}

int qwen4_attn_prep_kv_only_bf16(
    const __nv_bfloat16* proj, const __nv_bfloat16* cos_in, const __nv_bfloat16* sin_in,
    const float* k_scale, const float* sk_scale,
    __nv_bfloat16* k_slab, __nv_bfloat16* v_slab, float* index_slab, __nv_bfloat16* tail,
    int tokens, int past_len, int kv_heads, int dim,
    int search_dim, int rotary, int group, float eps, cudaStream_t stream
) {
    return launch_attn_prep_kv_only<__nv_bfloat16>(
        proj, cos_in, sin_in, k_scale, sk_scale, k_slab, v_slab, index_slab, tail,
        tokens, past_len, kv_heads, dim, search_dim, rotary, group, eps, stream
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
