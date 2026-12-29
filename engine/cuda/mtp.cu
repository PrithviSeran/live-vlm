#include "attn_common.cuh"
#include "gdn_common.cuh"

#include <cublas_v2.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>

namespace {

constexpr int MTP_MAX_V = 8;
constexpr int MTP_SCORE_BLOCKS = 256;
constexpr int MTP_ARGMAX_BLOCKS = 64;

struct MtpDraftParams {
    uint32_t base_pos[3];
    int32_t base_past_len;
};

struct MtpVerifyParams {
    uint32_t tokens[MTP_MAX_V];
    uint32_t base_pos[3];
    int32_t past_len;
};

struct MtpCatchupParams {
    uint32_t token_id;
    uint32_t pos[3];
    int32_t past_len;
    int32_t h_src_row;
};

__device__ __forceinline__ bool mtp_better_score(float val, int idx, float best_v, int best_i) {
    const float v = isnan(val) ? -INFINITY : val;
    const float b = isnan(best_v) ? -INFINITY : best_v;
    return (v > b) || (v == b && idx < best_i);
}

__device__ __forceinline__ void mtp_warp_reduce_argmax(float& val, int& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, val, offset);
        const int oi = __shfl_down_sync(0xffffffffu, idx, offset);
        if (mtp_better_score(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ bool mtp_better_u32(float val, uint32_t idx, float best_v, uint32_t best_i) {
    if (idx == UINT_MAX) return false;
    if (best_i == UINT_MAX) return true;
    const bool na = isnan(val);
    const bool nb = isnan(best_v);
    if (na != nb) return !na;
    if (na) return idx < best_i;
    return (val > best_v) || (val == best_v && idx < best_i);
}

__device__ __forceinline__ void mtp_warp_reduce_argmax_u32(float& val, uint32_t& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, val, offset);
        const uint32_t oi = __shfl_down_sync(0xffffffffu, idx, offset);
        if (mtp_better_u32(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
}

// ---------------------------------------------------------------- 1. MTP Draft & Catchup Prep

template <typename T>
__device__ __forceinline__ void mtp_prep_1tok_body(
    uint32_t tok_id,
    const uint32_t pos_arr[3],
    int32_t past_len,
    const T* __restrict__ embed_table,
    const T* __restrict__ h_row,
    const float* __restrict__ emb_scale,
    const float* __restrict__ hid_scale,
    const int32_t* __restrict__ inv_axis,
    const float* __restrict__ inv_freq,
    qwen4::DecodeStepParams* __restrict__ step_params_out,
    T* __restrict__ e_norm_out,
    T* __restrict__ h_norm_out,
    T* __restrict__ cos_out,
    T* __restrict__ sin_out,
    int hidden,
    int hc_count,
    int rotary,
    float eps
) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        step_params_out->token_id = tok_id;
        step_params_out->pos[0] = pos_arr[0];
        step_params_out->pos[1] = pos_arr[1];
        step_params_out->pos[2] = pos_arr[2];
        step_params_out->past_len = past_len;
    }

    const int wide = hc_count * hidden;
    const T* emb_row = embed_table + static_cast<size_t>(tok_id) * static_cast<size_t>(hidden);

    float sum_e = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = qwen4::to_f32(emb_row[i]);
        sum_e = fmaf(v, v, sum_e);
    }
    sum_e = qwen4::block_reduce_sum(sum_e);

    float sum_h = 0.0f;
    for (int i = tid; i < wide; i += blockDim.x) {
        const float v = qwen4::to_f32(h_row[i]);
        sum_h = fmaf(v, v, sum_h);
    }
    sum_h = qwen4::block_reduce_sum(sum_h);

    const float inv_e = 1.0f / sqrtf(sum_e / static_cast<float>(hidden) + eps);
    const float inv_h = 1.0f / sqrtf(sum_h / static_cast<float>(wide) + eps);
    for (int i = tid; i < hidden; i += blockDim.x) {
        e_norm_out[i] = qwen4::from_f32<T>(qwen4::to_f32(emb_row[i]) * inv_e * emb_scale[i]);
    }
    for (int i = tid; i < wide; i += blockDim.x) {
        h_norm_out[i] = qwen4::from_f32<T>(qwen4::to_f32(h_row[i]) * inv_h * hid_scale[i]);
    }

    qwen4::compute_mrope_cos_sin<T>(pos_arr, inv_axis, inv_freq, cos_out, sin_out, rotary);
}

template <typename T>
__global__ void mtp_draft_prep_1tok_kernel(
    const MtpDraftParams* __restrict__ params,
    const uint32_t* __restrict__ draft_toks,
    const T* __restrict__ embed_table,
    const T* __restrict__ h_in,
    const float* __restrict__ emb_scale,
    const float* __restrict__ hid_scale,
    const int32_t* __restrict__ inv_axis,
    const float* __restrict__ inv_freq,
    qwen4::DecodeStepParams* __restrict__ step_params_out,
    T* __restrict__ e_norm_out,
    T* __restrict__ h_norm_out,
    T* __restrict__ cos_out,
    T* __restrict__ sin_out,
    int step,
    int hidden,
    int hc_count,
    int rotary,
    float eps
) {
    const uint32_t pos_arr[3] = {
        params->base_pos[0] + static_cast<uint32_t>(step),
        params->base_pos[1] + static_cast<uint32_t>(step),
        params->base_pos[2] + static_cast<uint32_t>(step),
    };
    mtp_prep_1tok_body<T>(
        draft_toks[step], pos_arr, params->base_past_len + step,
        embed_table, h_in, emb_scale, hid_scale, inv_axis, inv_freq,
        step_params_out, e_norm_out, h_norm_out, cos_out, sin_out, hidden, hc_count, rotary, eps
    );
}

template <typename T>
__global__ void mtp_catchup_prep_1tok_kernel(
    const MtpCatchupParams* __restrict__ params,
    const T* __restrict__ embed_table,
    const T* __restrict__ commit_pending_h,
    const float* __restrict__ emb_scale,
    const float* __restrict__ hid_scale,
    const int32_t* __restrict__ inv_axis,
    const float* __restrict__ inv_freq,
    qwen4::DecodeStepParams* __restrict__ step_params_out,
    T* __restrict__ e_norm_out,
    T* __restrict__ h_norm_out,
    T* __restrict__ cos_out,
    T* __restrict__ sin_out,
    int hidden,
    int hc_count,
    int rotary,
    float eps
) {
    const size_t wide = static_cast<size_t>(hc_count) * static_cast<size_t>(hidden);
    mtp_prep_1tok_body<T>(
        params->token_id, params->pos, params->past_len,
        embed_table, commit_pending_h + static_cast<size_t>(params->h_src_row) * wide,
        emb_scale, hid_scale, inv_axis, inv_freq,
        step_params_out, e_norm_out, h_norm_out, cos_out, sin_out, hidden, hc_count, rotary, eps
    );
}

template <typename T>
__global__ void mtp_fuse_add_kernel(
    const T* __restrict__ e_proj,
    const T* __restrict__ h_proj,
    T* __restrict__ out,
    int hidden,
    int wide
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < wide) {
        out[idx] = qwen4::from_f32<T>(qwen4::to_f32(e_proj[idx % hidden]) + qwen4::to_f32(h_proj[idx]));
    }
}

// KV/index/tail-only 1-token MTP catch-up kernel (`proj` is packed `[K, V, SK]` with `2*kv_heads*dim + search_dim` cols).
// Bit-exact match with the K/V/index/tail portion of `graph_attn_prep_1tok_kernel`, skipping Q, SQ, Attention, and MoE.
template <typename T>
__global__ void graph_attn_kv_only_1tok_kernel(
    const qwen4::DecodeStepParams* __restrict__ params,
    const T* __restrict__ proj,
    const T* __restrict__ cos_in,
    const T* __restrict__ sin_in,
    const float* __restrict__ k_scale,
    const float* __restrict__ sk_scale,
    T* __restrict__ k_slab,
    T* __restrict__ v_slab,
    float* __restrict__ index_slab,
    T* __restrict__ tail,
    int kv_heads,
    int dim,
    int search_dim,
    int rotary,
    int group,
    float eps
) {
    const int b = blockIdx.x;
    const int past_len = params->past_len;
    const int kv_dim = kv_heads * dim;

    __shared__ float s_vec[256];

    if (b < kv_heads) {
        const size_t kv_idx = (static_cast<size_t>(past_len) * kv_heads + b) * dim;
        qwen4::rmsnorm_partial_rope_from_src<T, T>(
            s_vec, proj + static_cast<size_t>(b) * dim, k_scale, cos_in, sin_in,
            k_slab + kv_idx, dim, rotary, eps
        );
        const T* v_src = proj + kv_dim + static_cast<size_t>(b) * dim;
        T* v_dst = v_slab + kv_idx;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            v_dst[d] = v_src[d];
        }
    } else if (b == kv_heads) {
        const int tail_len = past_len % group;
        const int tail_stride = search_dim + 2 * rotary;
        const T* sk_src = proj + 2 * kv_dim;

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
            const T* cos0 = (tail_len > 0) ? (tail + search_dim) : cos_in;
            const T* sin0 = (tail_len > 0) ? (tail + search_dim + rotary) : sin_in;
            qwen4::rmsnorm_partial_rope_smem<float, T>(
                s_vec, sq, sk_scale, cos0, sin0,
                index_slab + static_cast<size_t>(past_len / group) * search_dim, search_dim, rotary, eps
            );
        }
    }
}

// ---------------------------------------------------------------- 2. Verify (T = V) Embed + RoPE

template <typename T>
__global__ void verify_embed_rope_v_kernel(
    const MtpVerifyParams* __restrict__ params,
    const T* __restrict__ embed_table,
    const int32_t* __restrict__ inv_axis,
    const float* __restrict__ inv_freq,
    T* __restrict__ h_out,
    T* __restrict__ cos_out,
    T* __restrict__ sin_out,
    int hidden,
    int hc_count,
    int rotary,
    int v_tokens
) {
    const int t = blockIdx.y;
    if (t >= v_tokens) return;
    const int wide = hc_count * hidden;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < wide) {
        h_out[static_cast<size_t>(t) * wide + idx] =
            embed_table[static_cast<size_t>(params->tokens[t]) * hidden + (idx % hidden)];
    }
    if (blockIdx.x == 0) {
        const uint32_t pos_arr[3] = {
            params->base_pos[0] + static_cast<uint32_t>(t),
            params->base_pos[1] + static_cast<uint32_t>(t),
            params->base_pos[2] + static_cast<uint32_t>(t),
        };
        qwen4::compute_mrope_cos_sin<T>(
            pos_arr, inv_axis, inv_freq,
            cos_out + static_cast<size_t>(t) * rotary,
            sin_out + static_cast<size_t>(t) * rotary,
            rotary
        );
    }
}

// ---------------------------------------------------------------- 3. Verify (T = V) Gated DeltaNet

template <typename T>
__global__ void verify_gdn_conv_save_v_kernel(
    const T* __restrict__ proj,
    T* past_inout,
    const T* __restrict__ conv_w,
    float* __restrict__ mixed_f32,
    T* __restrict__ commit_qkv,
    int proj_cols,
    int qkv_dim,
    int kernel_size,
    int v_tokens
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= qkv_dim) return;

    const int keep = kernel_size - 1;
    T hist[8 + MTP_MAX_V];
    for (int j = 0; j < keep; ++j) hist[j] = past_inout[static_cast<size_t>(j) * qkv_dim + c];
    for (int t = 0; t < v_tokens; ++t) {
        const T x_cur = proj[static_cast<size_t>(t) * proj_cols + c];
        hist[keep + t] = x_cur;
        commit_qkv[static_cast<size_t>(t) * qkv_dim + c] = x_cur;
    }

    float w_reg[9];
    for (int k = 0; k < kernel_size; ++k) w_reg[k] = qwen4::to_f32(conv_w[static_cast<size_t>(k) * qkv_dim + c]);

    for (int t = 0; t < v_tokens; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < kernel_size; ++k) acc = fmaf(qwen4::to_f32(hist[t + k]), w_reg[k], acc);
        mixed_f32[static_cast<size_t>(t) * qkv_dim + c] = qwen4::silu_f32(acc);
    }
    for (int j = 0; j < keep; ++j) past_inout[static_cast<size_t>(j) * qkv_dim + c] = hist[v_tokens + j];
}

template <typename T>
__global__ void verify_gdn_state_v_kernel(
    const float* __restrict__ mixed_f32,
    const T* __restrict__ proj,
    const float* __restrict__ decay_w,
    const float* __restrict__ dt_bias,
    float* state_inout,
    float* __restrict__ y_out,
    float* __restrict__ commit_steps,
    int proj_cols,
    int qkv_dim,
    int key_heads,
    int heads,
    int kd,
    int vd,
    int a_offset,
    int b_offset,
    int v_tokens
) {
    const int h = blockIdx.x;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int v = blockIdx.y * 16 + tx;

    const int kh = h / (heads / key_heads);
    const int keys_total = key_heads * kd;
    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(kd) * static_cast<size_t>(vd);
    const size_t step_stride = static_cast<size_t>(kd + vd + 2);

    float s_reg[8];
    qwen4::gdn_load_state_16x16(state_inout, h_off, kd, vd, v, ty, s_reg);

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_g;
    __shared__ float s_beta;

    for (int t = 0; t < v_tokens; ++t) {
        const float* m_row = mixed_f32 + static_cast<size_t>(t) * qkv_dim;
        const T* p_row = proj + static_cast<size_t>(t) * proj_cols;
        const float* q_raw = m_row + static_cast<size_t>(kh) * kd;
        const float* k_raw = m_row + static_cast<size_t>(keys_total + kh * kd);
        const float* v_raw = m_row + static_cast<size_t>(2 * keys_total + h * vd);

        qwen4::gdn_prep_qk_gb_16x16(
            q_raw, k_raw, p_row, decay_w, dt_bias, h, kd, a_offset, b_offset, tid, s_q, s_k, s_g, s_beta
        );

        float* c_dst = commit_steps + (static_cast<size_t>(t) * heads + h) * step_stride;
        if (blockIdx.y == 0) {
            if (tid < kd) c_dst[tid] = s_k[tid];
            if (tid == 0) {
                c_dst[kd + vd] = s_g;
                c_dst[kd + vd + 1] = s_beta;
            }
        }
        if (ty == 0 && v < vd) c_dst[kd + v] = v_raw[v];

        qwen4::gdn_rank1_step_16x16<true>(
            s_reg, s_q, s_k, v_raw, s_g, s_beta, kd, vd, tx, ty, v,
            y_out + (static_cast<size_t>(t) * heads + h) * vd
        );
        __syncthreads();
    }

    qwen4::gdn_store_state_16x16(state_inout, h_off, kd, vd, v, ty, s_reg);
}

template <typename T>
__global__ void verify_gdn_epilogue_v_kernel(
    const float* __restrict__ y_in,
    const T* __restrict__ proj,
    const float* __restrict__ norm_w,
    T* __restrict__ gated_out,
    int proj_cols,
    int z_offset,
    int heads,
    int vd,
    float eps
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const float* y_row = y_in + (static_cast<size_t>(t) * heads + h) * vd;
    const T* z_row = proj + static_cast<size_t>(t) * proj_cols + z_offset + static_cast<size_t>(h) * vd;
    T* out_row = gated_out + (static_cast<size_t>(t) * heads + h) * vd;

    float sum_sq = 0.0f;
    for (int j = threadIdx.x; j < vd; j += blockDim.x) {
        const float yv = y_row[j];
        sum_sq = fmaf(yv, yv, sum_sq);
    }
    const float inv = 1.0f / sqrtf(qwen4::block_reduce_sum(sum_sq) / static_cast<float>(vd) + eps);
    for (int j = threadIdx.x; j < vd; j += blockDim.x) {
        out_row[j] = qwen4::from_f32<T>(y_row[j] * inv * norm_w[j] * qwen4::sigmoid_f32(qwen4::to_f32(z_row[j])));
    }
}

// ---------------------------------------------------------------- 4. Verify (T = V) Sparse Attention

template <typename T>
__global__ void verify_attn_prep_v_kernel(
    const MtpVerifyParams* __restrict__ params,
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
    T* __restrict__ commit_sk_cs,
    int heads,
    int kv_heads,
    int dim,
    int search_heads,
    int search_dim,
    int rotary,
    int group,
    int v_tokens,
    float eps
) {
    const int past_len = params->past_len;
    const int tid = threadIdx.x;
    const int q_total = heads * 2 * dim;
    const int kv_total = kv_heads * dim;
    const int proj_cols = q_total + 2 * kv_total + (search_heads + 1) * search_dim;
    const int tail_stride = search_dim + 2 * rotary;

    __shared__ float s_buf[256];

    const int b = blockIdx.x;
    if (b < heads) {
        for (int t = 0; t < v_tokens; ++t) {
            const T* p_row = proj + static_cast<size_t>(t) * proj_cols;
            qwen4::rmsnorm_partial_rope_from_src<T, T, false, true>(
                s_buf, p_row + static_cast<size_t>(b) * 2 * dim, q_scale,
                cos_in + static_cast<size_t>(t) * rotary, sin_in + static_cast<size_t>(t) * rotary,
                q_out + (static_cast<size_t>(t) * heads + b) * dim, dim, rotary, eps
            );
            __syncthreads();
        }
        return;
    }

    if (b < heads + kv_heads) {
        const int h = b - heads;
        for (int t = 0; t < v_tokens; ++t) {
            const T* p_row = proj + static_cast<size_t>(t) * proj_cols;
            const size_t dst_off = (static_cast<size_t>(past_len + t) * kv_heads + h) * dim;
            qwen4::rmsnorm_partial_rope_from_src<T, T, false, true>(
                s_buf, p_row + q_total + static_cast<size_t>(h) * dim, k_scale,
                cos_in + static_cast<size_t>(t) * rotary, sin_in + static_cast<size_t>(t) * rotary,
                k_slab + dst_off, dim, rotary, eps
            );
            const T* v_src = p_row + q_total + kv_total + static_cast<size_t>(h) * dim;
            if (tid < dim) v_slab[dst_off + tid] = v_src[tid];
            __syncthreads();
        }
        return;
    }

    if (b < heads + kv_heads + search_heads) {
        const int h = b - heads - kv_heads;
        for (int t = 0; t < v_tokens; ++t) {
            const T* p_row = proj + static_cast<size_t>(t) * proj_cols;
            qwen4::rmsnorm_partial_rope_from_src<float, T, false, true>(
                s_buf, p_row + q_total + 2 * kv_total + static_cast<size_t>(h) * search_dim, sq_scale,
                cos_in + static_cast<size_t>(t) * rotary, sin_in + static_cast<size_t>(t) * rotary,
                sq_out + (static_cast<size_t>(t) * search_heads + h) * search_dim, search_dim, rotary, eps
            );
            __syncthreads();
        }
        return;
    }

    // Last block: sequential tail + index_slab update over t = 0..V-1, saving (sk, cos, sin) for rollback.
    for (int t = 0; t < v_tokens; ++t) {
        const int pos_idx = past_len + t;
        const int tail_slot = pos_idx % group;
        const T* p_row = proj + static_cast<size_t>(t) * proj_cols;
        const T* c_row = cos_in + static_cast<size_t>(t) * rotary;
        const T* s_row = sin_in + static_cast<size_t>(t) * rotary;
        const T* sk_src = p_row + q_total + 2 * kv_total + static_cast<size_t>(search_heads) * search_dim;
        T* tail_dst = tail + static_cast<size_t>(tail_slot) * tail_stride;
        T* commit_dst = commit_sk_cs + static_cast<size_t>(t) * tail_stride;

        for (int j = tid; j < tail_stride; j += blockDim.x) {
            const T val = (j < search_dim)
                ? sk_src[j]
                : ((j < search_dim + rotary) ? c_row[j - search_dim] : s_row[j - search_dim - rotary]);
            tail_dst[j] = val;
            commit_dst[j] = val;
        }
        __syncthreads();

        if ((pos_idx + 1) % group == 0) {
            float avg = 0.0f;
            if (tid < search_dim) {
                float acc = 0.0f;
                for (int r = 0; r < group; ++r) acc += qwen4::to_f32(tail[static_cast<size_t>(r) * tail_stride + tid]);
                avg = acc / static_cast<float>(group);
                s_buf[tid] = avg;
            }
            qwen4::rmsnorm_partial_rope_smem<float, T, false, true>(
                s_buf, avg * avg, sk_scale, tail + search_dim, tail + search_dim + rotary,
                index_slab + static_cast<size_t>(pos_idx / group) * search_dim, search_dim, rotary, eps
            );
            __syncthreads();
        }
    }
}

__global__ void verify_attn_indexer_score_v_kernel(
    const MtpVerifyParams* __restrict__ params,
    const float* __restrict__ sq,
    const float* __restrict__ index_slab,
    float* __restrict__ scores_out,
    int search_heads,
    int search_dim,
    int group,
    int max_groups,
    int score_stride,
    int v_tokens
) {
    const int t = blockIdx.y;
    if (t >= v_tokens) return;
    const int complete = (params->past_len + t + 1) / group;
    if (complete <= max_groups) return;

    const float scale = rsqrtf(static_cast<float>(search_dim));
    const float* sq_t = sq + static_cast<size_t>(t) * search_heads * search_dim;
    float* sc_t = scores_out + static_cast<size_t>(t) * score_stride;

    const int stride = gridDim.x * blockDim.x;
    for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < complete; g += stride) {
        const float* key = index_slab + static_cast<size_t>(g) * search_dim;
        float total = 0.0f;
        for (int h = 0; h < search_heads; ++h) {
            const float* qh = sq_t + static_cast<size_t>(h) * search_dim;
            float dot = 0.0f;
            for (int d = 0; d < search_dim; ++d) dot = fmaf(qh[d], key[d], dot);
            if (dot > 0.0f) total += dot;
        }
        sc_t[g] = total * scale;
    }
}

__global__ void verify_attn_indexer_topk_v_kernel(
    const MtpVerifyParams* __restrict__ params,
    const float* __restrict__ scores,
    int* __restrict__ out_indices,
    int group,
    int max_groups,
    int score_stride,
    int v_tokens
) {
    const int t = blockIdx.x;
    if (t >= v_tokens) return;
    const int complete = (params->past_len + t + 1) / group;
    if (complete <= max_groups) return;
    qwen4::radix_topk_block_256(
        scores + static_cast<size_t>(t) * score_stride,
        out_indices + static_cast<size_t>(t) * max_groups,
        complete,
        max_groups
    );
}

template <typename T>
__global__ void verify_attn_sparse_splitk_v_kernel(
    const MtpVerifyParams* __restrict__ params,
    const T* __restrict__ q,
    const T* __restrict__ k_slab,
    const T* __restrict__ v_slab,
    const int* __restrict__ sel_groups,
    float* __restrict__ partial_lse,
    float* __restrict__ partial_out,
    int heads,
    int kv_heads,
    int dim,
    int group,
    int max_groups,
    int v_tokens
) {
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= v_tokens) return;

    const int kv_len = params->past_len + t + 1;
    const int complete = kv_len / group;
    const int tail_len = kv_len % group;
    const bool is_sparse = complete > max_groups;
    const int attended = is_sparse ? (max_groups * group + tail_len) : kv_len;

    const int share = heads / kv_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh = kvh * share + warp;

    const int per_split = (attended + qwen4::ATTN_NUM_SPLITS - 1) / qwen4::ATTN_NUM_SPLITS;
    const int start_i = split * per_split;
    const int end_i = (start_i + per_split < attended) ? (start_i + per_split) : attended;

    const size_t split_base = (static_cast<size_t>(t) * qwen4::ATTN_NUM_SPLITS + split) * heads + qh;
    if (start_i >= end_i) {
        if (lane == 0) partial_lse[split_base] = -INFINITY;
        for (int d = lane; d < dim; d += 32) partial_out[split_base * dim + d] = 0.0f;
        return;
    }

    const int* sel_t = sel_groups + static_cast<size_t>(t) * max_groups;
    const T* q_ptr = q + (static_cast<size_t>(t) * heads + qh) * dim;
    float q_reg[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int d = lane + m * 32;
        q_reg[m] = (d < dim) ? qwen4::to_f32(q_ptr[d]) : 0.0f;
    }

    extern __shared__ float smem[];
    float* s_k = smem;
    float* s_v = smem + qwen4::ATTN_TILE_KV * dim;

    const float scale = rsqrtf(static_cast<float>(dim));
    const int tail_start = complete * group;
    const int sparse_sel_tokens = max_groups * group;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int tile_start = start_i; tile_start < end_i; tile_start += qwen4::ATTN_TILE_KV) {
        const int tile_cnt = (tile_start + qwen4::ATTN_TILE_KV <= end_i) ? qwen4::ATTN_TILE_KV : (end_i - tile_start);
        for (int idx = threadIdx.x; idx < tile_cnt * dim; idx += blockDim.x) {
            const int r = idx / dim;
            const int d = idx % dim;
            const int a_pos = tile_start + r;
            const int tok = !is_sparse
                ? a_pos
                : ((a_pos < sparse_sel_tokens) ? (sel_t[a_pos / group] * group + (a_pos % group))
                                               : (tail_start + (a_pos - sparse_sel_tokens)));
            const size_t kv_off = (static_cast<size_t>(tok) * kv_heads + kvh) * dim + d;
            s_k[idx] = qwen4::to_f32(k_slab[kv_off]);
            s_v[idx] = qwen4::to_f32(v_slab[kv_off]);
        }
        __syncthreads();

        for (int r = 0; r < tile_cnt; ++r) {
            const float* kr = s_k + r * dim;
            const float* vr = s_v + r * dim;
            float dot = 0.0f;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int d = lane + m * 32;
                if (d < dim) dot = fmaf(q_reg[m], kr[d], dot);
            }
            const float score = qwen4::warp_reduce_sum(dot) * scale;
            const float m_new = fmaxf(m_val, score);
            const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
            const float p = expf(score - m_new);
            l_val = fmaf(l_val, alpha, p);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int d = lane + m * 32;
                if (d < dim) acc[m] = fmaf(acc[m], alpha, p * vr[d]);
            }
            m_val = m_new;
        }
        __syncthreads();
    }

    if (lane == 0) partial_lse[split_base] = (l_val > 0.0f) ? (m_val + logf(l_val)) : -INFINITY;
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int d = lane + m * 32;
        if (d < dim) partial_out[split_base * dim + d] = acc[m] * inv_l;
    }
}

template <typename T>
__global__ void verify_attn_combine_gate_v_kernel(
    const float* __restrict__ partial_lse,
    const float* __restrict__ partial_out,
    const T* __restrict__ proj,
    T* __restrict__ out,
    int heads,
    int dim,
    int proj_cols,
    int v_tokens
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= v_tokens || d >= dim) return;

    const size_t t_base = static_cast<size_t>(t) * qwen4::ATTN_NUM_SPLITS * heads;

    float m_max = -INFINITY;
    for (int s = 0; s < qwen4::ATTN_NUM_SPLITS; ++s) {
        const float lse = partial_lse[t_base + static_cast<size_t>(s) * heads + h];
        if (lse > m_max) m_max = lse;
    }

    float denom = 0.0f;
    float acc = 0.0f;
    if (m_max > -INFINITY) {
        for (int s = 0; s < qwen4::ATTN_NUM_SPLITS; ++s) {
            const size_t idx = t_base + static_cast<size_t>(s) * heads + h;
            const float lse = partial_lse[idx];
            if (lse > -INFINITY) {
                const float w = expf(lse - m_max);
                denom += w;
                acc = fmaf(w, partial_out[idx * dim + d], acc);
            }
        }
    }

    const float attn_val = (denom > 0.0f) ? (acc / denom) : 0.0f;
    const T* p_row = proj + static_cast<size_t>(t) * proj_cols;
    const float gate = qwen4::sigmoid_f32(qwen4::to_f32(p_row[static_cast<size_t>(h) * 2 * dim + dim + d]));
    out[(static_cast<size_t>(t) * heads + h) * dim + d] = qwen4::from_f32<T>(attn_val * gate);
}

// ---------------------------------------------------------------- 5. Verify (T = V) Deduplicated MoE

template <typename T>
__global__ void verify_silu_mul_v_kernel(const T* __restrict__ gate_up, T* __restrict__ out, int inner, int v_tokens) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= v_tokens || n >= inner) return;
    const T* row = gate_up + static_cast<size_t>(t) * 2 * inner;
    out[static_cast<size_t>(t) * inner + n] = qwen4::from_f32<T>(qwen4::silu_f32(qwen4::to_f32(row[n])) * qwen4::to_f32(row[inner + n]));
}

template <typename T>
__global__ void verify_moe_route_group_v_kernel(
    const T* __restrict__ router_sg,
    uint32_t* __restrict__ top_idx,
    float* __restrict__ top_w,
    float* __restrict__ shared_w,
    uint32_t* __restrict__ unique_e,
    uint32_t* __restrict__ unique_mask,
    uint8_t* __restrict__ unique_slot,
    int32_t* __restrict__ num_unique,
    int num_experts,
    int top_k,
    int v_tokens
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int stride = num_experts + 1;

    __shared__ float smem_v[8];
    __shared__ int smem_i[8];
    __shared__ uint32_t picked_idx[32];
    __shared__ float picked_prob[32];

    for (int t = 0; t < v_tokens; ++t) {
        const T* row = router_sg + static_cast<size_t>(t) * stride;

        float local_max = -INFINITY;
        for (int e = tid; e < num_experts; e += blockDim.x) {
            local_max = fmaxf(local_max, qwen4::to_f32(row[e]));
        }
        const float row_max = qwen4::block_reduce_max(local_max);

        float local_sum = 0.0f;
        for (int e = tid; e < num_experts; e += blockDim.x) {
            local_sum += isfinite(row_max) ? expf(qwen4::to_f32(row[e]) - row_max) : 0.0f;
        }
        const float bsum = qwen4::block_reduce_sum(local_sum);
        const float inv_sum = (bsum > 0.0f) ? (1.0f / bsum) : 0.0f;

        float cached_p = 0.0f;
        if (num_experts <= 256 && tid < num_experts) {
            cached_p = isfinite(row_max) ? (expf(qwen4::to_f32(row[tid]) - row_max) * inv_sum) : 0.0f;
        }

        for (int k = 0; k < top_k; ++k) {
            auto is_taken = [&](int e) {
                for (int p = 0; p < k; ++p) {
                    if (picked_idx[p] == static_cast<uint32_t>(e)) return true;
                }
                return false;
            };
            float best_v = -INFINITY;
            int best_i = INT_MAX;
            if (num_experts <= 256) {
                if (tid < num_experts && !is_taken(tid)) {
                    best_v = cached_p;
                    best_i = tid;
                }
            } else {
                for (int e = tid; e < num_experts; e += blockDim.x) {
                    if (!is_taken(e)) {
                        const float prob = isfinite(row_max) ? (expf(qwen4::to_f32(row[e]) - row_max) * inv_sum) : 0.0f;
                        if (mtp_better_score(prob, e, best_v, best_i)) { best_v = prob; best_i = e; }
                    }
                }
            }
            mtp_warp_reduce_argmax(best_v, best_i);
            if (lane == 0) { smem_v[warp] = best_v; smem_i[warp] = best_i; }
            __syncthreads();
            if (warp == 0) {
                float wv = (lane < 8) ? smem_v[lane] : -INFINITY;
                int wi = (lane < 8) ? smem_i[lane] : INT_MAX;
                mtp_warp_reduce_argmax(wv, wi);
                if (lane == 0) {
                    if (wi < 0 || wi >= num_experts) { wi = 0; wv = 0.0f; }
                    picked_idx[k] = static_cast<uint32_t>(wi);
                    picked_prob[k] = isnan(wv) ? 0.0f : wv;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            float wsum = 0.0f;
            for (int k = 0; k < top_k; ++k) wsum += picked_prob[k];
            const float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
            const size_t base = static_cast<size_t>(t) * top_k;
            for (int k = 0; k < top_k; ++k) {
                top_idx[base + k] = picked_idx[k];
                top_w[base + k] = picked_prob[k] * inv;
            }
            shared_w[t] = qwen4::sigmoid_f32(qwen4::to_f32(row[num_experts]));
        }
        __syncthreads();
    }

    if (tid == 0) {
        int u_cnt = 0;
        for (int t = 0; t < v_tokens; ++t) {
            for (int k = 0; k < top_k; ++k) {
                const uint32_t e = top_idx[static_cast<size_t>(t) * top_k + k];
                int found = -1;
                for (int u = 0; u < u_cnt; ++u) {
                    if (unique_e[u] == e) { found = u; break; }
                }
                if (found < 0) {
                    found = u_cnt++;
                    unique_e[found] = e;
                    unique_mask[found] = 0u;
                }
                unique_mask[found] |= (1u << t);
                unique_slot[found * MTP_MAX_V + t] = static_cast<uint8_t>(k);
            }
        }
        *num_unique = u_cnt;
    }
}

template <typename T>
__global__ void verify_moe_gate_up_silu_v_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gate_up,
    const uint32_t* __restrict__ unique_e,
    const uint32_t* __restrict__ unique_mask,
    const uint8_t* __restrict__ unique_slot,
    const int32_t* __restrict__ num_unique,
    T* __restrict__ inter,
    int hidden,
    int inner,
    int top_k
) {
    const int u = blockIdx.y;
    if (u >= *num_unique) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= inner) return;

    const uint32_t e = unique_e[u];
    const uint32_t mask = unique_mask[u];
    const int cnt = __popc(mask);

    const size_t e_base = static_cast<size_t>(e) * 2 * inner * hidden;
    const T* w_g = gate_up + e_base + static_cast<size_t>(row) * hidden;
    const T* w_u = gate_up + e_base + static_cast<size_t>(inner + row) * hidden;
    const bool use_vec8 = (sizeof(T) == 2) && ((hidden & 7) == 0)
        && qwen4::is_aligned16(w_g) && qwen4::is_aligned16(w_u) && qwen4::is_aligned16(x);

    if (cnt == 1) {
        const int t0 = __ffs(mask) - 1;
        const int s0 = static_cast<int>(unique_slot[u * MTP_MAX_V + t0]);
        const T* x0 = x + static_cast<size_t>(t0) * hidden;
        float ag = 0.0f, au = 0.0f;
        bool vec = false;
        if constexpr (sizeof(T) == 2) {
            if (use_vec8) {
                const int n8 = hidden >> 3;
                const uint4* wg8 = reinterpret_cast<const uint4*>(w_g);
                const uint4* wu8 = reinterpret_cast<const uint4*>(w_u);
                const uint4* x8 = reinterpret_cast<const uint4*>(x0);
                for (int j = lane; j < n8; j += 32) {
                    const uint4 gv = wg8[j], uv = wu8[j], xv = x8[j];
                    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
                    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 xf = __bfloat1622float2(x2[c]);
                        const float2 gf = __bfloat1622float2(g2[c]);
                        const float2 uf = __bfloat1622float2(u2[c]);
                        ag = fmaf(xf.x, gf.x, ag); ag = fmaf(xf.y, gf.y, ag);
                        au = fmaf(xf.x, uf.x, au); au = fmaf(xf.y, uf.y, au);
                    }
                }
                vec = true;
            }
        }
        if (!vec) {
            for (int j = lane; j < hidden; j += 32) {
                const float xv = qwen4::to_f32(x0[j]);
                ag = fmaf(xv, qwen4::to_f32(w_g[j]), ag);
                au = fmaf(xv, qwen4::to_f32(w_u[j]), au);
            }
        }
        ag = qwen4::warp_reduce_sum(ag);
        au = qwen4::warp_reduce_sum(au);
        if (lane == 0) inter[(static_cast<size_t>(t0) * top_k + s0) * inner + row] = qwen4::from_f32<T>(qwen4::silu_f32(ag) * au);
        return;
    }

    if (cnt == 2) {
        const int t0 = __ffs(mask) - 1;
        const int t1 = __ffs(mask & ~(1u << t0)) - 1;
        const int s0 = static_cast<int>(unique_slot[u * MTP_MAX_V + t0]);
        const int s1 = static_cast<int>(unique_slot[u * MTP_MAX_V + t1]);
        const T* x0 = x + static_cast<size_t>(t0) * hidden;
        const T* x1 = x + static_cast<size_t>(t1) * hidden;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        bool vec = false;
        if constexpr (sizeof(T) == 2) {
            if (use_vec8) {
                const int n8 = hidden >> 3;
                const uint4* wg8 = reinterpret_cast<const uint4*>(w_g);
                const uint4* wu8 = reinterpret_cast<const uint4*>(w_u);
                const uint4* x0_8 = reinterpret_cast<const uint4*>(x0);
                const uint4* x1_8 = reinterpret_cast<const uint4*>(x1);
                for (int j = lane; j < n8; j += 32) {
                    const uint4 gv = wg8[j], uv = wu8[j], xv0 = x0_8[j], xv1 = x1_8[j];
                    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
                    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
                    const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 gf = __bfloat1622float2(g2[c]);
                        const float2 uf = __bfloat1622float2(u2[c]);
                        const float2 xf0 = __bfloat1622float2(x2_0[c]);
                        const float2 xf1 = __bfloat1622float2(x2_1[c]);
                        ag0 = fmaf(xf0.x, gf.x, ag0); ag0 = fmaf(xf0.y, gf.y, ag0);
                        au0 = fmaf(xf0.x, uf.x, au0); au0 = fmaf(xf0.y, uf.y, au0);
                        ag1 = fmaf(xf1.x, gf.x, ag1); ag1 = fmaf(xf1.y, gf.y, ag1);
                        au1 = fmaf(xf1.x, uf.x, au1); au1 = fmaf(xf1.y, uf.y, au1);
                    }
                }
                vec = true;
            }
        }
        if (!vec) {
            for (int j = lane; j < hidden; j += 32) {
                const float gv = qwen4::to_f32(w_g[j]), uv = qwen4::to_f32(w_u[j]);
                const float v0 = qwen4::to_f32(x0[j]), v1 = qwen4::to_f32(x1[j]);
                ag0 = fmaf(v0, gv, ag0); au0 = fmaf(v0, uv, au0);
                ag1 = fmaf(v1, gv, ag1); au1 = fmaf(v1, uv, au1);
            }
        }
        ag0 = qwen4::warp_reduce_sum(ag0); au0 = qwen4::warp_reduce_sum(au0);
        ag1 = qwen4::warp_reduce_sum(ag1); au1 = qwen4::warp_reduce_sum(au1);
        if (lane == 0) {
            inter[(static_cast<size_t>(t0) * top_k + s0) * inner + row] = qwen4::from_f32<T>(qwen4::silu_f32(ag0) * au0);
            inter[(static_cast<size_t>(t1) * top_k + s1) * inner + row] = qwen4::from_f32<T>(qwen4::silu_f32(ag1) * au1);
        }
        return;
    }

    float acc_g[MTP_MAX_V], acc_u[MTP_MAX_V];
    #pragma unroll
    for (int t = 0; t < MTP_MAX_V; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    bool vec = false;
    if constexpr (sizeof(T) == 2) {
        if (use_vec8) {
            const int n8 = hidden >> 3;
            const uint4* wg8 = reinterpret_cast<const uint4*>(w_g);
            const uint4* wu8 = reinterpret_cast<const uint4*>(w_u);
            for (int j = lane; j < n8; j += 32) {
                const uint4 gv = wg8[j], uv = wu8[j];
                const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
                const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
                float2 gf[4], uf[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) { gf[c] = __bfloat1622float2(g2[c]); uf[c] = __bfloat1622float2(u2[c]); }
                #pragma unroll
                for (int t = 0; t < MTP_MAX_V; ++t) {
                    if (mask & (1u << t)) {
                        const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * hidden)[j];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float2 xf = __bfloat1622float2(x2[c]);
                            acc_g[t] = fmaf(xf.x, gf[c].x, acc_g[t]); acc_g[t] = fmaf(xf.y, gf[c].y, acc_g[t]);
                            acc_u[t] = fmaf(xf.x, uf[c].x, acc_u[t]); acc_u[t] = fmaf(xf.y, uf[c].y, acc_u[t]);
                        }
                    }
                }
            }
            vec = true;
        }
    }
    if (!vec) {
        for (int j = lane; j < hidden; j += 32) {
            const float gv = qwen4::to_f32(w_g[j]), uv = qwen4::to_f32(w_u[j]);
            #pragma unroll
            for (int t = 0; t < MTP_MAX_V; ++t) {
                if (mask & (1u << t)) {
                    const float xv = qwen4::to_f32(x[static_cast<size_t>(t) * hidden + j]);
                    acc_g[t] = fmaf(xv, gv, acc_g[t]);
                    acc_u[t] = fmaf(xv, uv, acc_u[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MTP_MAX_V; ++t) {
        if (mask & (1u << t)) {
            const float g_sum = qwen4::warp_reduce_sum(acc_g[t]);
            const float u_sum = qwen4::warp_reduce_sum(acc_u[t]);
            if (lane == 0) {
                const int slot = static_cast<int>(unique_slot[u * MTP_MAX_V + t]);
                inter[(static_cast<size_t>(t) * top_k + slot) * inner + row] = qwen4::from_f32<T>(qwen4::silu_f32(g_sum) * u_sum);
            }
        }
    }
}

template <typename T>
__global__ void verify_moe_down_v_kernel(
    const T* __restrict__ inter,
    const T* __restrict__ down,
    const uint32_t* __restrict__ unique_e,
    const uint32_t* __restrict__ unique_mask,
    const uint8_t* __restrict__ unique_slot,
    const int32_t* __restrict__ num_unique,
    T* __restrict__ part_out,
    int hidden,
    int inner,
    int top_k
) {
    const int u = blockIdx.y;
    if (u >= *num_unique) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= hidden) return;

    const uint32_t e = unique_e[u];
    const uint32_t mask = unique_mask[u];
    const int cnt = __popc(mask);

    const T* w_d = down + (static_cast<size_t>(e) * hidden + row) * inner;
    const bool use_vec8 = (sizeof(T) == 2) && ((inner & 7) == 0)
        && qwen4::is_aligned16(w_d) && qwen4::is_aligned16(inter);

    if (cnt == 1) {
        const int t0 = __ffs(mask) - 1;
        const int s0 = static_cast<int>(unique_slot[u * MTP_MAX_V + t0]);
        const T* in0 = inter + (static_cast<size_t>(t0) * top_k + s0) * inner;
        float acc = 0.0f;
        bool vec = false;
        if constexpr (sizeof(T) == 2) {
            if (use_vec8) {
                acc = qwen4::dot_bf16_vec8(in0, w_d, inner >> 3, lane, 32);
                vec = true;
            }
        }
        if (!vec) {
            for (int j = lane; j < inner; j += 32) acc = fmaf(qwen4::to_f32(in0[j]), qwen4::to_f32(w_d[j]), acc);
        }
        acc = qwen4::warp_reduce_sum(acc);
        if (lane == 0) part_out[(static_cast<size_t>(t0) * top_k + s0) * hidden + row] = qwen4::from_f32<T>(acc);
        return;
    }

    if (cnt == 2) {
        const int t0 = __ffs(mask) - 1;
        const int t1 = __ffs(mask & ~(1u << t0)) - 1;
        const int s0 = static_cast<int>(unique_slot[u * MTP_MAX_V + t0]);
        const int s1 = static_cast<int>(unique_slot[u * MTP_MAX_V + t1]);
        const T* in0 = inter + (static_cast<size_t>(t0) * top_k + s0) * inner;
        const T* in1 = inter + (static_cast<size_t>(t1) * top_k + s1) * inner;
        float acc0 = 0.0f, acc1 = 0.0f;
        bool vec = false;
        if constexpr (sizeof(T) == 2) {
            if (use_vec8) {
                const int n8 = inner >> 3;
                const uint4* wd8 = reinterpret_cast<const uint4*>(w_d);
                const uint4* x0_8 = reinterpret_cast<const uint4*>(in0);
                const uint4* x1_8 = reinterpret_cast<const uint4*>(in1);
                for (int j = lane; j < n8; j += 32) {
                    const uint4 dv = wd8[j], xv0 = x0_8[j], xv1 = x1_8[j];
                    const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&dv);
                    const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 df = __bfloat1622float2(d2[c]);
                        const float2 xf0 = __bfloat1622float2(x2_0[c]);
                        const float2 xf1 = __bfloat1622float2(x2_1[c]);
                        acc0 = fmaf(xf0.x, df.x, acc0); acc0 = fmaf(xf0.y, df.y, acc0);
                        acc1 = fmaf(xf1.x, df.x, acc1); acc1 = fmaf(xf1.y, df.y, acc1);
                    }
                }
                vec = true;
            }
        }
        if (!vec) {
            for (int j = lane; j < inner; j += 32) {
                const float dv = qwen4::to_f32(w_d[j]);
                acc0 = fmaf(qwen4::to_f32(in0[j]), dv, acc0);
                acc1 = fmaf(qwen4::to_f32(in1[j]), dv, acc1);
            }
        }
        acc0 = qwen4::warp_reduce_sum(acc0);
        acc1 = qwen4::warp_reduce_sum(acc1);
        if (lane == 0) {
            part_out[(static_cast<size_t>(t0) * top_k + s0) * hidden + row] = qwen4::from_f32<T>(acc0);
            part_out[(static_cast<size_t>(t1) * top_k + s1) * hidden + row] = qwen4::from_f32<T>(acc1);
        }
        return;
    }

    float acc[MTP_MAX_V];
    #pragma unroll
    for (int t = 0; t < MTP_MAX_V; ++t) acc[t] = 0.0f;

    bool vec = false;
    if constexpr (sizeof(T) == 2) {
        if (use_vec8) {
            const int n8 = inner >> 3;
            const uint4* wd8 = reinterpret_cast<const uint4*>(w_d);
            for (int j = lane; j < n8; j += 32) {
                const uint4 dv = wd8[j];
                const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&dv);
                float2 df[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) df[c] = __bfloat1622float2(d2[c]);
                #pragma unroll
                for (int t = 0; t < MTP_MAX_V; ++t) {
                    if (mask & (1u << t)) {
                        const int slot = static_cast<int>(unique_slot[u * MTP_MAX_V + t]);
                        const size_t in_off = (static_cast<size_t>(t) * top_k + slot) * inner;
                        const uint4 xv = reinterpret_cast<const uint4*>(inter + in_off)[j];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float2 xf = __bfloat1622float2(x2[c]);
                            acc[t] = fmaf(xf.x, df[c].x, acc[t]);
                            acc[t] = fmaf(xf.y, df[c].y, acc[t]);
                        }
                    }
                }
            }
            vec = true;
        }
    }
    if (!vec) {
        for (int j = lane; j < inner; j += 32) {
            const float dv = qwen4::to_f32(w_d[j]);
            #pragma unroll
            for (int t = 0; t < MTP_MAX_V; ++t) {
                if (mask & (1u << t)) {
                    const int slot = static_cast<int>(unique_slot[u * MTP_MAX_V + t]);
                    const size_t in_off = (static_cast<size_t>(t) * top_k + slot) * inner;
                    acc[t] = fmaf(qwen4::to_f32(inter[in_off + j]), dv, acc[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MTP_MAX_V; ++t) {
        if (mask & (1u << t)) {
            const float sum = qwen4::warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const int slot = static_cast<int>(unique_slot[u * MTP_MAX_V + t]);
                part_out[(static_cast<size_t>(t) * top_k + slot) * hidden + row] = qwen4::from_f32<T>(sum);
            }
        }
    }
}

template <typename T>
__global__ void verify_moe_reduce_v_kernel(
    const T* __restrict__ part_out,
    const float* __restrict__ top_w,
    const T* __restrict__ shared_out,
    const float* __restrict__ shared_w,
    T* __restrict__ out,
    int hidden,
    int top_k,
    int v_tokens
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= v_tokens || d >= hidden) return;

    float sum = shared_w[t] * qwen4::to_f32(shared_out[static_cast<size_t>(t) * hidden + d]);
    const size_t t_base = static_cast<size_t>(t) * top_k;
    for (int k = 0; k < top_k; ++k) {
        sum = fmaf(top_w[t_base + k], qwen4::to_f32(part_out[(t_base + k) * hidden + d]), sum);
    }
    out[static_cast<size_t>(t) * hidden + d] = qwen4::from_f32<T>(sum);
}

// ---------------------------------------------------------------- 6. Verify Argmax (V rows, 2-stage multi-block)

template <typename T>
__global__ void verify_argmax_v_stage1_kernel(
    const T* __restrict__ logits,
    float* __restrict__ block_vals,
    uint32_t* __restrict__ block_idxs,
    int vocab,
    int v_tokens
) {
    const int b = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= v_tokens) return;
    const T* row = logits + static_cast<size_t>(t) * vocab;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int global_tid = b * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;

    float best_v = -INFINITY;
    uint32_t best_i = UINT_MAX;

    bool vec = false;
    if constexpr (sizeof(T) == 2) {
        if (qwen4::is_aligned16(row)) {
            const int n8 = vocab >> 3;
            const uint4* rv = reinterpret_cast<const uint4*>(row);
            for (int g = global_tid; g < n8; g += stride) {
                const uint4 raw = rv[g];
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const uint32_t base_i = static_cast<uint32_t>(g << 3);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float2 f = __bfloat1622float2(p2[c]);
                    const uint32_t i0 = base_i + static_cast<uint32_t>(2 * c);
                    if (mtp_better_u32(f.x, i0, best_v, best_i)) { best_v = f.x; best_i = i0; }
                    if (mtp_better_u32(f.y, i0 + 1u, best_v, best_i)) { best_v = f.y; best_i = i0 + 1u; }
                }
            }
            if (b == 0) {
                const int tail_start = n8 << 3;
                for (int i = tail_start + tid; i < vocab; i += blockDim.x) {
                    const float v = qwen4::to_f32(row[i]);
                    const uint32_t ui = static_cast<uint32_t>(i);
                    if (mtp_better_u32(v, ui, best_v, best_i)) { best_v = v; best_i = ui; }
                }
            }
            vec = true;
        }
    }
    if (!vec) {
        for (int i = global_tid; i < vocab; i += stride) {
            const float v = qwen4::to_f32(row[i]);
            const uint32_t ui = static_cast<uint32_t>(i);
            if (mtp_better_u32(v, ui, best_v, best_i)) { best_v = v; best_i = ui; }
        }
    }

    mtp_warp_reduce_argmax_u32(best_v, best_i);
    __shared__ float smem_v[8];
    __shared__ uint32_t smem_i[8];
    if (lane == 0) { smem_v[warp] = best_v; smem_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? smem_v[lane] : -INFINITY;
        uint32_t wi = (lane < 8) ? smem_i[lane] : UINT_MAX;
        mtp_warp_reduce_argmax_u32(wv, wi);
        if (lane == 0) {
            const size_t out_slot = static_cast<size_t>(t) * gridDim.x + b;
            block_vals[out_slot] = wv;
            block_idxs[out_slot] = wi;
        }
    }
}

__global__ void verify_argmax_v_stage2_kernel(
    const float* __restrict__ block_vals,
    const uint32_t* __restrict__ block_idxs,
    uint32_t* __restrict__ out_ids,
    int num_blocks,
    int v_tokens
) {
    const int t = blockIdx.x;
    if (t >= v_tokens) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t base = static_cast<size_t>(t) * num_blocks;

    float best_v = (tid < num_blocks) ? block_vals[base + tid] : -INFINITY;
    uint32_t best_i = (tid < num_blocks) ? block_idxs[base + tid] : UINT_MAX;
    mtp_warp_reduce_argmax_u32(best_v, best_i);

    __shared__ float smem_v[2];
    __shared__ uint32_t smem_i[2];
    if (lane == 0) { smem_v[warp] = best_v; smem_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 2) ? smem_v[lane] : -INFINITY;
        uint32_t wi = (lane < 2) ? smem_i[lane] : UINT_MAX;
        mtp_warp_reduce_argmax_u32(wv, wi);
        if (lane == 0) out_ids[t] = (wi == UINT_MAX) ? 0u : wi;
    }
}

template <typename T>
int launch_verify_argmax_v(
    const T* logits, float* block_vals, uint32_t* block_idxs, uint32_t* out_ids,
    int vocab, int v_tokens, cudaStream_t stream
) {
    if (v_tokens <= 0 || vocab <= 0) return static_cast<int>(cudaErrorInvalidValue);
    const int needed = (vocab + 255) / 256;
    const int num_blocks = (needed < MTP_ARGMAX_BLOCKS) ? needed : MTP_ARGMAX_BLOCKS;
    verify_argmax_v_stage1_kernel<T><<<dim3(num_blocks, v_tokens), 256, 0, stream>>>(
        logits, block_vals, block_idxs, vocab, v_tokens
    );
    QWEN4_CUDA_CHECK_LAST();
    verify_argmax_v_stage2_kernel<<<v_tokens, 64, 0, stream>>>(
        block_vals, block_idxs, out_ids, num_blocks, v_tokens
    );
    return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------- 7. Zero-Weight-Read Prefix Commit Rollback

__global__ void commit_gdn_range_kernel(
    unsigned char* dst_active_buf,
    const uint64_t* __restrict__ rec_mem_offsets,
    const float* __restrict__ commit_gdn_steps,
    int num_rec,
    int heads,
    int kd,
    int vd,
    int v_stride_tokens,
    int start_step,
    int end_step
) {
    const int rh = blockIdx.x;
    const int r = rh / heads;
    const int h = rh % heads;
    if (r >= num_rec) return;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int v = blockIdx.y * 16 + tx;

    float* state = reinterpret_cast<float*>(dst_active_buf + rec_mem_offsets[r]);
    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(kd) * static_cast<size_t>(vd);
    const size_t step_stride = static_cast<size_t>(kd + vd + 2);
    const size_t layer_stride = static_cast<size_t>(v_stride_tokens) * heads * step_stride;

    float s_reg[8];
    qwen4::gdn_load_state_16x16(state, h_off, kd, vd, v, ty, s_reg);

    __shared__ float s_k[128];
    __shared__ float s_g;
    __shared__ float s_beta;

    for (int t = start_step; t < end_step; ++t) {
        const float* c_src = commit_gdn_steps + r * layer_stride + (static_cast<size_t>(t) * heads + h) * step_stride;
        if (tid < kd) s_k[tid] = c_src[tid];
        if (tid == 0) {
            s_g = c_src[kd + vd];
            s_beta = c_src[kd + vd + 1];
        }
        __syncthreads();

        qwen4::gdn_rank1_step_16x16<false>(s_reg, nullptr, s_k, c_src + kd, s_g, s_beta, kd, vd, tx, ty, v, nullptr);
        __syncthreads();
    }

    qwen4::gdn_store_state_16x16(state, h_off, kd, vd, v, ty, s_reg);
}

template <typename T, int MaxHist>
__device__ __forceinline__ void shift_conv_history(
    T* __restrict__ conv, const T* __restrict__ src, int keep, int width, int start_step, int n_steps
) {
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        T hist[MaxHist];
        for (int j = 0; j < keep; ++j) hist[j] = conv[static_cast<size_t>(j) * width + c];
        for (int s = 0; s < n_steps; ++s) hist[keep + s] = src[static_cast<size_t>(start_step + s) * width + c];
        for (int j = 0; j < keep; ++j) conv[static_cast<size_t>(j) * width + c] = hist[n_steps + j];
    }
}

template <typename T>
__global__ void commit_aux_range_kernel(
    unsigned char* dst_active_buf,
    const uint64_t* __restrict__ rec_conv_offsets,
    const uint64_t* __restrict__ attn_tail_offsets,
    uint64_t ngram_conv_offset,
    uint64_t last_hidden_offset,
    uint64_t pending_h_offset,
    const T* __restrict__ commit_gdn_qkv,
    const T* __restrict__ commit_ngram_cin,
    const T* __restrict__ commit_attn_sk_cs,
    const T* __restrict__ commit_last_hidden,
    const T* __restrict__ commit_pending_h,
    int num_rec,
    int num_attn,
    int has_ngram,
    int rec_conv_keep,
    int rec_qkv_dim,
    int ngram_keep,
    int wide,
    int hidden,
    int attn_group,
    int attn_tail_stride,
    int v_stride_tokens,
    int base_past_len,
    int start_step,
    int end_step
) {
    const int n_steps = end_step - start_step;
    if (n_steps <= 0) return;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;

    if (b < num_rec) {
        if (rec_conv_keep <= 0) return;
        shift_conv_history<T, 8 + MTP_MAX_V>(
            reinterpret_cast<T*>(dst_active_buf + rec_conv_offsets[b]),
            commit_gdn_qkv + static_cast<size_t>(b) * v_stride_tokens * rec_qkv_dim,
            rec_conv_keep, rec_qkv_dim, start_step, n_steps
        );
        return;
    }

    if (b < num_rec + num_attn) {
        const int a = b - num_rec;
        T* tail = reinterpret_cast<T*>(dst_active_buf + attn_tail_offsets[a]);
        const T* src_layer = commit_attn_sk_cs + static_cast<size_t>(a) * v_stride_tokens * attn_tail_stride;
        for (int s = 0; s < n_steps; ++s) {
            const int t = start_step + s;
            T* dst = tail + static_cast<size_t>((base_past_len + t) % attn_group) * attn_tail_stride;
            const T* src = src_layer + static_cast<size_t>(t) * attn_tail_stride;
            for (int j = tid; j < attn_tail_stride; j += blockDim.x) dst[j] = src[j];
        }
        return;
    }

    if (b == num_rec + num_attn) {
        if (!has_ngram || ngram_keep <= 0) return;
        shift_conv_history<T, 16 + MTP_MAX_V>(
            reinterpret_cast<T*>(dst_active_buf + ngram_conv_offset),
            commit_ngram_cin, ngram_keep, wide, start_step, n_steps
        );
        return;
    }

    if (b == num_rec + num_attn + 1) {
        const int last_t = end_step - 1;
        T* lh_dst = reinterpret_cast<T*>(dst_active_buf + last_hidden_offset);
        const T* lh_src = commit_last_hidden + static_cast<size_t>(last_t) * hidden;
        for (int i = tid; i < hidden; i += blockDim.x) lh_dst[i] = lh_src[i];

        if (pending_h_offset != UINT64_MAX) {
            T* ph_dst = reinterpret_cast<T*>(dst_active_buf + pending_h_offset);
            const T* ph_src = commit_pending_h + static_cast<size_t>(last_t) * wide;
            for (int i = tid; i < wide; i += blockDim.x) ph_dst[i] = ph_src[i];
        }
    }
}

// ---------------------------------------------------------------- Templated Multi-Kernel Launchers

template <typename T>
int launch_verify_gdn_v(
    const T* proj, T* past_inout, const T* conv_w,
    const float* decay_w, const float* dt_bias, const float* norm_w,
    float* state_inout, float* mixed_f32, float* y_f32, T* gated_out,
    T* commit_qkv, float* commit_steps,
    int key_heads, int heads, int kd, int vd, int kernel_size, int v_tokens, float eps, cudaStream_t stream
) {
    const int qkv_dim = 2 * key_heads * kd + heads * vd;
    const int z_dim = heads * vd;
    const int proj_cols = qkv_dim + z_dim + 2 * heads;
    verify_gdn_conv_save_v_kernel<T><<<(qkv_dim + 255) / 256, 256, 0, stream>>>(
        proj, past_inout, conv_w, mixed_f32, commit_qkv, proj_cols, qkv_dim, kernel_size, v_tokens
    );
    QWEN4_CUDA_CHECK_LAST();
    verify_gdn_state_v_kernel<T><<<dim3(heads, (vd + 15) / 16), dim3(16, 16), 0, stream>>>(
        mixed_f32, proj, decay_w, dt_bias, state_inout, y_f32, commit_steps,
        proj_cols, qkv_dim, key_heads, heads, kd, vd, qkv_dim + z_dim, qkv_dim + z_dim + heads, v_tokens
    );
    QWEN4_CUDA_CHECK_LAST();
    verify_gdn_epilogue_v_kernel<T><<<dim3(heads, v_tokens), qwen4::next_pow2_clamped(vd), 0, stream>>>(
        y_f32, proj, norm_w, gated_out, proj_cols, qkv_dim, heads, vd, eps
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_verify_attn_v(
    const MtpVerifyParams* params,
    const T* proj, const T* cos_in, const T* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    T* scratch_q, float* scratch_sq, float* scratch_scores, int* scratch_sel,
    float* scratch_lse, float* scratch_part_out,
    T* k_slab, T* v_slab, float* index_slab, T* tail, T* commit_sk_cs, T* out,
    int heads, int kv_heads, int dim, int search_heads, int search_dim, int rotary,
    int limit, int group, int score_stride, int v_tokens, float eps, cudaStream_t stream
) {
    const int max_groups = limit / group;
    const int proj_cols = heads * 2 * dim + 2 * kv_heads * dim + (search_heads + 1) * search_dim;

    verify_attn_prep_v_kernel<T><<<heads + kv_heads + search_heads + 1, 256, 0, stream>>>(
        params, proj, cos_in, sin_in, q_scale, k_scale, sq_scale, sk_scale,
        scratch_q, scratch_sq, k_slab, v_slab, index_slab, tail, commit_sk_cs,
        heads, kv_heads, dim, search_heads, search_dim, rotary, group, v_tokens, eps
    );
    QWEN4_CUDA_CHECK_LAST();

    verify_attn_indexer_score_v_kernel<<<dim3(MTP_SCORE_BLOCKS, v_tokens), 256, 0, stream>>>(
        params, scratch_sq, index_slab, scratch_scores,
        search_heads, search_dim, group, max_groups, score_stride, v_tokens
    );
    QWEN4_CUDA_CHECK_LAST();

    verify_attn_indexer_topk_v_kernel<<<v_tokens, 256, 0, stream>>>(
        params, scratch_scores, scratch_sel, group, max_groups, score_stride, v_tokens
    );
    QWEN4_CUDA_CHECK_LAST();

    const int split_threads = (heads / kv_heads) * 32;
    const size_t smem_bytes = static_cast<size_t>(2 * qwen4::ATTN_TILE_KV * dim) * sizeof(float);
    verify_attn_sparse_splitk_v_kernel<T><<<dim3(qwen4::ATTN_NUM_SPLITS, kv_heads, v_tokens), split_threads, smem_bytes, stream>>>(
        params, scratch_q, k_slab, v_slab, scratch_sel, scratch_lse, scratch_part_out,
        heads, kv_heads, dim, group, max_groups, v_tokens
    );
    QWEN4_CUDA_CHECK_LAST();

    verify_attn_combine_gate_v_kernel<T><<<dim3(heads, v_tokens), qwen4::next_pow2_clamped(dim), 0, stream>>>(
        scratch_lse, scratch_part_out, proj, out, heads, dim, proj_cols, v_tokens
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_verify_moe_v(
    const T* x, const T* router_sg, const T* gate_up, const T* down, const T* shared_out,
    uint32_t* top_idx, float* top_w, float* shared_w,
    uint32_t* unique_e, uint32_t* unique_mask, uint8_t* unique_slot, int32_t* num_unique,
    T* inter, T* part_out, T* out,
    int hidden, int inner, int num_experts, int top_k, int v_tokens, cudaStream_t stream
) {
    verify_moe_route_group_v_kernel<T><<<1, 256, 0, stream>>>(
        router_sg, top_idx, top_w, shared_w, unique_e, unique_mask, unique_slot, num_unique, num_experts, top_k, v_tokens
    );
    QWEN4_CUDA_CHECK_LAST();

    const int max_u = v_tokens * top_k;
    verify_moe_gate_up_silu_v_kernel<T><<<dim3((inner + 7) / 8, max_u), 256, 0, stream>>>(
        x, gate_up, unique_e, unique_mask, unique_slot, num_unique, inter, hidden, inner, top_k
    );
    QWEN4_CUDA_CHECK_LAST();

    verify_moe_down_v_kernel<T><<<dim3((hidden + 7) / 8, max_u), 256, 0, stream>>>(
        inter, down, unique_e, unique_mask, unique_slot, num_unique, part_out, hidden, inner, top_k
    );
    QWEN4_CUDA_CHECK_LAST();

    verify_moe_reduce_v_kernel<T><<<dim3((hidden + 255) / 256, v_tokens), 256, 0, stream>>>(
        part_out, top_w, shared_out, shared_w, out, hidden, top_k, v_tokens
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_commit_range(
    unsigned char* dst_active_buf,
    const uint64_t* rec_mem_offsets, const uint64_t* rec_conv_offsets, const uint64_t* attn_tail_offsets,
    uint64_t ngram_conv_offset, uint64_t last_hidden_offset, uint64_t pending_h_offset,
    const float* commit_gdn_steps, const T* commit_gdn_qkv, const T* commit_ngram_cin,
    const T* commit_attn_sk_cs, const T* commit_last_hidden, const T* commit_pending_h,
    int num_rec, int num_attn, int has_ngram,
    int heads, int kd, int vd, int rec_conv_keep, int rec_qkv_dim,
    int ngram_keep, int wide, int hidden, int attn_group, int attn_tail_stride,
    int v_stride_tokens, int base_past_len, int start_step, int end_step, cudaStream_t stream
) {
    if (start_step >= end_step) return 0;
    if (num_rec > 0) {
        commit_gdn_range_kernel<<<dim3(num_rec * heads, (vd + 15) / 16), dim3(16, 16), 0, stream>>>(
            dst_active_buf, rec_mem_offsets, commit_gdn_steps,
            num_rec, heads, kd, vd, v_stride_tokens, start_step, end_step
        );
        QWEN4_CUDA_CHECK_LAST();
    }
    commit_aux_range_kernel<T><<<num_rec + num_attn + 2, 256, 0, stream>>>(
        dst_active_buf, rec_conv_offsets, attn_tail_offsets,
        ngram_conv_offset, last_hidden_offset, pending_h_offset,
        commit_gdn_qkv, commit_ngram_cin, commit_attn_sk_cs, commit_last_hidden, commit_pending_h,
        num_rec, num_attn, has_ngram, rec_conv_keep, rec_qkv_dim,
        ngram_keep, wide, hidden, attn_group, attn_tail_stride,
        v_stride_tokens, base_past_len, start_step, end_step
    );
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

int qwen4_cublas_gemm(
    void* handle, int trans_w, const void* x, const void* w, void* y,
    int m, int n, int k, int is_bf16
) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cudaDataType_t dt = is_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    const cublasOperation_t op_a = trans_w ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int lda = trans_w ? k : n;
    return static_cast<int>(cublasGemmEx(
        reinterpret_cast<cublasHandle_t>(handle), op_a, CUBLAS_OP_N,
        n, m, k, &alpha, w, dt, lda, x, dt, k, &beta, y, dt, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
    ));
}

int qwen4_mtp_draft_prep_1tok_f32(
    const void* params, const uint32_t* draft_toks, const float* embed_table, const float* h_in,
    const float* emb_scale, const float* hid_scale, const int32_t* inv_axis, const float* inv_freq,
    void* step_params_out, float* e_norm_out, float* h_norm_out, float* cos_out, float* sin_out,
    int step, int hidden, int hc_count, int rotary, float eps, cudaStream_t stream
) {
    mtp_draft_prep_1tok_kernel<float><<<1, 256, 0, stream>>>(
        reinterpret_cast<const MtpDraftParams*>(params), draft_toks, embed_table, h_in,
        emb_scale, hid_scale, inv_axis, inv_freq,
        reinterpret_cast<qwen4::DecodeStepParams*>(step_params_out), e_norm_out, h_norm_out, cos_out, sin_out,
        step, hidden, hc_count, rotary, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_mtp_draft_prep_1tok_bf16(
    const void* params, const uint32_t* draft_toks, const __nv_bfloat16* embed_table, const __nv_bfloat16* h_in,
    const float* emb_scale, const float* hid_scale, const int32_t* inv_axis, const float* inv_freq,
    void* step_params_out, __nv_bfloat16* e_norm_out, __nv_bfloat16* h_norm_out,
    __nv_bfloat16* cos_out, __nv_bfloat16* sin_out,
    int step, int hidden, int hc_count, int rotary, float eps, cudaStream_t stream
) {
    mtp_draft_prep_1tok_kernel<__nv_bfloat16><<<1, 256, 0, stream>>>(
        reinterpret_cast<const MtpDraftParams*>(params), draft_toks, embed_table, h_in,
        emb_scale, hid_scale, inv_axis, inv_freq,
        reinterpret_cast<qwen4::DecodeStepParams*>(step_params_out), e_norm_out, h_norm_out, cos_out, sin_out,
        step, hidden, hc_count, rotary, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_mtp_catchup_prep_1tok_f32(
    const void* params, const float* embed_table, const float* commit_pending_h,
    const float* emb_scale, const float* hid_scale, const int32_t* inv_axis, const float* inv_freq,
    void* step_params_out, float* e_norm_out, float* h_norm_out, float* cos_out, float* sin_out,
    int hidden, int hc_count, int rotary, float eps, cudaStream_t stream
) {
    mtp_catchup_prep_1tok_kernel<float><<<1, 256, 0, stream>>>(
        reinterpret_cast<const MtpCatchupParams*>(params), embed_table, commit_pending_h,
        emb_scale, hid_scale, inv_axis, inv_freq,
        reinterpret_cast<qwen4::DecodeStepParams*>(step_params_out), e_norm_out, h_norm_out, cos_out, sin_out,
        hidden, hc_count, rotary, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_mtp_catchup_prep_1tok_bf16(
    const void* params, const __nv_bfloat16* embed_table, const __nv_bfloat16* commit_pending_h,
    const float* emb_scale, const float* hid_scale, const int32_t* inv_axis, const float* inv_freq,
    void* step_params_out, __nv_bfloat16* e_norm_out, __nv_bfloat16* h_norm_out,
    __nv_bfloat16* cos_out, __nv_bfloat16* sin_out,
    int hidden, int hc_count, int rotary, float eps, cudaStream_t stream
) {
    mtp_catchup_prep_1tok_kernel<__nv_bfloat16><<<1, 256, 0, stream>>>(
        reinterpret_cast<const MtpCatchupParams*>(params), embed_table, commit_pending_h,
        emb_scale, hid_scale, inv_axis, inv_freq,
        reinterpret_cast<qwen4::DecodeStepParams*>(step_params_out), e_norm_out, h_norm_out, cos_out, sin_out,
        hidden, hc_count, rotary, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_mtp_fuse_add_f32(const float* e_proj, const float* h_proj, float* out, int hidden, int wide, cudaStream_t stream) {
    mtp_fuse_add_kernel<float><<<(wide + 255) / 256, 256, 0, stream>>>(e_proj, h_proj, out, hidden, wide);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_mtp_fuse_add_bf16(const __nv_bfloat16* e_proj, const __nv_bfloat16* h_proj, __nv_bfloat16* out, int hidden, int wide, cudaStream_t stream) {
    mtp_fuse_add_kernel<__nv_bfloat16><<<(wide + 255) / 256, 256, 0, stream>>>(e_proj, h_proj, out, hidden, wide);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_graph_attn_kv_only_1tok_f32(
    const void* params, const float* proj, const float* cos_in, const float* sin_in,
    const float* k_scale, const float* sk_scale,
    float* k_slab, float* v_slab, float* index_slab, float* tail,
    int kv_heads, int dim, int search_dim, int rotary, int group, float eps, cudaStream_t stream
) {
    const int max_d = (dim > search_dim) ? dim : search_dim;
    graph_attn_kv_only_1tok_kernel<float><<<kv_heads + 1, qwen4::next_pow2_clamped(max_d), 0, stream>>>(
        reinterpret_cast<const qwen4::DecodeStepParams*>(params), proj, cos_in, sin_in,
        k_scale, sk_scale, k_slab, v_slab, index_slab, tail,
        kv_heads, dim, search_dim, rotary, group, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_graph_attn_kv_only_1tok_bf16(
    const void* params, const __nv_bfloat16* proj, const __nv_bfloat16* cos_in, const __nv_bfloat16* sin_in,
    const float* k_scale, const float* sk_scale,
    __nv_bfloat16* k_slab, __nv_bfloat16* v_slab, float* index_slab, __nv_bfloat16* tail,
    int kv_heads, int dim, int search_dim, int rotary, int group, float eps, cudaStream_t stream
) {
    const int max_d = (dim > search_dim) ? dim : search_dim;
    graph_attn_kv_only_1tok_kernel<__nv_bfloat16><<<kv_heads + 1, qwen4::next_pow2_clamped(max_d), 0, stream>>>(
        reinterpret_cast<const qwen4::DecodeStepParams*>(params), proj, cos_in, sin_in,
        k_scale, sk_scale, k_slab, v_slab, index_slab, tail,
        kv_heads, dim, search_dim, rotary, group, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_verify_embed_rope_v_f32(
    const void* params, const float* embed_table, const int32_t* inv_axis, const float* inv_freq,
    float* h_out, float* cos_out, float* sin_out,
    int hidden, int hc_count, int rotary, int v_tokens, cudaStream_t stream
) {
    verify_embed_rope_v_kernel<float><<<dim3((hc_count * hidden + 255) / 256, v_tokens), 256, 0, stream>>>(
        reinterpret_cast<const MtpVerifyParams*>(params), embed_table, inv_axis, inv_freq,
        h_out, cos_out, sin_out, hidden, hc_count, rotary, v_tokens
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_verify_embed_rope_v_bf16(
    const void* params, const __nv_bfloat16* embed_table, const int32_t* inv_axis, const float* inv_freq,
    __nv_bfloat16* h_out, __nv_bfloat16* cos_out, __nv_bfloat16* sin_out,
    int hidden, int hc_count, int rotary, int v_tokens, cudaStream_t stream
) {
    verify_embed_rope_v_kernel<__nv_bfloat16><<<dim3((hc_count * hidden + 255) / 256, v_tokens), 256, 0, stream>>>(
        reinterpret_cast<const MtpVerifyParams*>(params), embed_table, inv_axis, inv_freq,
        h_out, cos_out, sin_out, hidden, hc_count, rotary, v_tokens
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_verify_gdn_v_f32(
    const float* proj, float* past_inout, const float* conv_w,
    const float* decay_w, const float* dt_bias, const float* norm_w,
    float* state_inout, float* mixed_f32, float* y_f32, float* gated_out,
    float* commit_qkv, float* commit_steps,
    int key_heads, int heads, int kd, int vd, int kernel_size, int v_tokens, float eps, cudaStream_t stream
) {
    return launch_verify_gdn_v<float>(
        proj, past_inout, conv_w, decay_w, dt_bias, norm_w, state_inout, mixed_f32, y_f32, gated_out,
        commit_qkv, commit_steps, key_heads, heads, kd, vd, kernel_size, v_tokens, eps, stream
    );
}

int qwen4_verify_gdn_v_bf16(
    const __nv_bfloat16* proj, __nv_bfloat16* past_inout, const __nv_bfloat16* conv_w,
    const float* decay_w, const float* dt_bias, const float* norm_w,
    float* state_inout, float* mixed_f32, float* y_f32, __nv_bfloat16* gated_out,
    __nv_bfloat16* commit_qkv, float* commit_steps,
    int key_heads, int heads, int kd, int vd, int kernel_size, int v_tokens, float eps, cudaStream_t stream
) {
    return launch_verify_gdn_v<__nv_bfloat16>(
        proj, past_inout, conv_w, decay_w, dt_bias, norm_w, state_inout, mixed_f32, y_f32, gated_out,
        commit_qkv, commit_steps, key_heads, heads, kd, vd, kernel_size, v_tokens, eps, stream
    );
}

int qwen4_verify_attn_v_f32(
    const void* params,
    const float* proj, const float* cos_in, const float* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    float* scratch_q, float* scratch_sq, float* scratch_scores, int* scratch_sel,
    float* scratch_lse, float* scratch_part_out,
    float* k_slab, float* v_slab, float* index_slab, float* tail, float* commit_sk_cs, float* out,
    int heads, int kv_heads, int dim, int search_heads, int search_dim, int rotary,
    int limit, int group, int score_stride, int v_tokens, float eps, cudaStream_t stream
) {
    return launch_verify_attn_v<float>(
        reinterpret_cast<const MtpVerifyParams*>(params), proj, cos_in, sin_in,
        q_scale, k_scale, sq_scale, sk_scale,
        scratch_q, scratch_sq, scratch_scores, scratch_sel, scratch_lse, scratch_part_out,
        k_slab, v_slab, index_slab, tail, commit_sk_cs, out,
        heads, kv_heads, dim, search_heads, search_dim, rotary, limit, group, score_stride, v_tokens, eps, stream
    );
}

int qwen4_verify_attn_v_bf16(
    const void* params,
    const __nv_bfloat16* proj, const __nv_bfloat16* cos_in, const __nv_bfloat16* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    __nv_bfloat16* scratch_q, float* scratch_sq, float* scratch_scores, int* scratch_sel,
    float* scratch_lse, float* scratch_part_out,
    __nv_bfloat16* k_slab, __nv_bfloat16* v_slab, float* index_slab, __nv_bfloat16* tail, __nv_bfloat16* commit_sk_cs,
    __nv_bfloat16* out,
    int heads, int kv_heads, int dim, int search_heads, int search_dim, int rotary,
    int limit, int group, int score_stride, int v_tokens, float eps, cudaStream_t stream
) {
    return launch_verify_attn_v<__nv_bfloat16>(
        reinterpret_cast<const MtpVerifyParams*>(params), proj, cos_in, sin_in,
        q_scale, k_scale, sq_scale, sk_scale,
        scratch_q, scratch_sq, scratch_scores, scratch_sel, scratch_lse, scratch_part_out,
        k_slab, v_slab, index_slab, tail, commit_sk_cs, out,
        heads, kv_heads, dim, search_heads, search_dim, rotary, limit, group, score_stride, v_tokens, eps, stream
    );
}

int qwen4_verify_silu_mul_v_f32(const float* gate_up, float* out, int inner, int v_tokens, cudaStream_t stream) {
    verify_silu_mul_v_kernel<float><<<dim3((inner + 255) / 256, v_tokens), 256, 0, stream>>>(gate_up, out, inner, v_tokens);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_verify_silu_mul_v_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int inner, int v_tokens, cudaStream_t stream) {
    verify_silu_mul_v_kernel<__nv_bfloat16><<<dim3((inner + 255) / 256, v_tokens), 256, 0, stream>>>(gate_up, out, inner, v_tokens);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_verify_moe_v_f32(
    const float* x, const float* router_sg, const float* gate_up, const float* down, const float* shared_out,
    uint32_t* top_idx, float* top_w, float* shared_w,
    uint32_t* unique_e, uint32_t* unique_mask, uint8_t* unique_slot, int32_t* num_unique,
    float* inter, float* part_out, float* out,
    int hidden, int inner, int num_experts, int top_k, int v_tokens, cudaStream_t stream
) {
    return launch_verify_moe_v<float>(
        x, router_sg, gate_up, down, shared_out, top_idx, top_w, shared_w,
        unique_e, unique_mask, unique_slot, num_unique, inter, part_out, out,
        hidden, inner, num_experts, top_k, v_tokens, stream
    );
}

int qwen4_verify_moe_v_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* router_sg, const __nv_bfloat16* gate_up, const __nv_bfloat16* down,
    const __nv_bfloat16* shared_out,
    uint32_t* top_idx, float* top_w, float* shared_w,
    uint32_t* unique_e, uint32_t* unique_mask, uint8_t* unique_slot, int32_t* num_unique,
    __nv_bfloat16* inter, __nv_bfloat16* part_out, __nv_bfloat16* out,
    int hidden, int inner, int num_experts, int top_k, int v_tokens, cudaStream_t stream
) {
    return launch_verify_moe_v<__nv_bfloat16>(
        x, router_sg, gate_up, down, shared_out, top_idx, top_w, shared_w,
        unique_e, unique_mask, unique_slot, num_unique, inter, part_out, out,
        hidden, inner, num_experts, top_k, v_tokens, stream
    );
}

int qwen4_verify_argmax_v_f32(
    const float* logits, float* block_vals, uint32_t* block_idxs, uint32_t* out_ids,
    int vocab, int v_tokens, cudaStream_t stream
) {
    return launch_verify_argmax_v<float>(logits, block_vals, block_idxs, out_ids, vocab, v_tokens, stream);
}

int qwen4_verify_argmax_v_bf16(
    const __nv_bfloat16* logits, float* block_vals, uint32_t* block_idxs, uint32_t* out_ids,
    int vocab, int v_tokens, cudaStream_t stream
) {
    return launch_verify_argmax_v<__nv_bfloat16>(logits, block_vals, block_idxs, out_ids, vocab, v_tokens, stream);
}

int qwen4_commit_range_f32(
    unsigned char* dst_active_buf,
    const uint64_t* rec_mem_offsets, const uint64_t* rec_conv_offsets, const uint64_t* attn_tail_offsets,
    uint64_t ngram_conv_offset, uint64_t last_hidden_offset, uint64_t pending_h_offset,
    const float* commit_gdn_steps, const float* commit_gdn_qkv, const float* commit_ngram_cin,
    const float* commit_attn_sk_cs, const float* commit_last_hidden, const float* commit_pending_h,
    int num_rec, int num_attn, int has_ngram,
    int heads, int kd, int vd, int rec_conv_keep, int rec_qkv_dim,
    int ngram_keep, int wide, int hidden, int attn_group, int attn_tail_stride,
    int v_stride_tokens, int base_past_len, int start_step, int end_step, cudaStream_t stream
) {
    return launch_commit_range<float>(
        dst_active_buf, rec_mem_offsets, rec_conv_offsets, attn_tail_offsets,
        ngram_conv_offset, last_hidden_offset, pending_h_offset,
        commit_gdn_steps, commit_gdn_qkv, commit_ngram_cin, commit_attn_sk_cs, commit_last_hidden, commit_pending_h,
        num_rec, num_attn, has_ngram, heads, kd, vd, rec_conv_keep, rec_qkv_dim,
        ngram_keep, wide, hidden, attn_group, attn_tail_stride, v_stride_tokens, base_past_len, start_step, end_step, stream
    );
}

int qwen4_commit_range_bf16(
    unsigned char* dst_active_buf,
    const uint64_t* rec_mem_offsets, const uint64_t* rec_conv_offsets, const uint64_t* attn_tail_offsets,
    uint64_t ngram_conv_offset, uint64_t last_hidden_offset, uint64_t pending_h_offset,
    const float* commit_gdn_steps, const __nv_bfloat16* commit_gdn_qkv, const __nv_bfloat16* commit_ngram_cin,
    const __nv_bfloat16* commit_attn_sk_cs, const __nv_bfloat16* commit_last_hidden, const __nv_bfloat16* commit_pending_h,
    int num_rec, int num_attn, int has_ngram,
    int heads, int kd, int vd, int rec_conv_keep, int rec_qkv_dim,
    int ngram_keep, int wide, int hidden, int attn_group, int attn_tail_stride,
    int v_stride_tokens, int base_past_len, int start_step, int end_step, cudaStream_t stream
) {
    return launch_commit_range<__nv_bfloat16>(
        dst_active_buf, rec_mem_offsets, rec_conv_offsets, attn_tail_offsets,
        ngram_conv_offset, last_hidden_offset, pending_h_offset,
        commit_gdn_steps, commit_gdn_qkv, commit_ngram_cin, commit_attn_sk_cs, commit_last_hidden, commit_pending_h,
        num_rec, num_attn, has_ngram, heads, kd, vd, rec_conv_keep, rec_qkv_dim,
        ngram_keep, wide, hidden, attn_group, attn_tail_stride, v_stride_tokens, base_past_len, start_step, end_step, stream
    );
}

}  // extern "C"
