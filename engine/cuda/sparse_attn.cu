#include "attn_common.cuh"

#include <limits.h>
#include <math.h>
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
