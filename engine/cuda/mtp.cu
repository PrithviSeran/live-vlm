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
    uint32_t last2[2];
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
    const int v0 = blockIdx.y * 32 + tx * 2;

    const int kh = h / (heads / key_heads);
    const int keys_total = key_heads * kd;
    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(kd) * static_cast<size_t>(vd);
    const size_t step_stride = static_cast<size_t>(kd + vd + 2);

    float2 s_reg[8];
    qwen4::gdn_load_state_16x32(state_inout, h_off, kd, vd, v0, ty, s_reg);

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
        if (ty == 0 && v0 < vd) {
            c_dst[kd + v0] = v_raw[v0];
            if (v0 + 1 < vd) c_dst[kd + v0 + 1] = v_raw[v0 + 1];
        }

        qwen4::gdn_rank1_step_16x32<true>(
            s_reg, s_q, s_k, v_raw, s_g, s_beta, kd, vd, tx, ty, v0,
            y_out + (static_cast<size_t>(t) * heads + h) * vd
        );
        __syncthreads();
    }

    qwen4::gdn_store_state_16x32(state_inout, h_off, kd, vd, v0, ty, s_reg);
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
    if ((vd & 3) == 0 && qwen4::is_aligned16(y_row)) {
        const int n4 = vd >> 2;
        const float4* y4 = reinterpret_cast<const float4*>(y_row);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = y4[i];
            sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
        }
    } else {
        for (int j = threadIdx.x; j < vd; j += blockDim.x) {
            const float yv = y_row[j];
            sum_sq = fmaf(yv, yv, sum_sq);
        }
    }
    const float inv = 1.0f / sqrtf(qwen4::block_reduce_sum(sum_sq) / static_cast<float>(vd) + eps);

    bool vec_out = false;
    if constexpr (sizeof(T) == 2) {
        if ((vd & 7) == 0 && qwen4::is_aligned16(y_row) && qwen4::is_aligned16(z_row)
            && qwen4::is_aligned16(out_row) && qwen4::is_aligned16(norm_w)) {
            const int n8 = vd >> 3;
            const float4* y4 = reinterpret_cast<const float4*>(y_row);
            const float4* w4 = reinterpret_cast<const float4*>(norm_w);
            const uint4* z8 = reinterpret_cast<const uint4*>(z_row);
            uint4* o8 = reinterpret_cast<uint4*>(out_row);
            for (int i = threadIdx.x; i < n8; i += blockDim.x) {
                const float4 y0 = y4[2 * i], y1 = y4[2 * i + 1];
                const float4 w0 = w4[2 * i], w1 = w4[2 * i + 1];
                const uint4 zr = z8[i];
                const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&zr);
                const float ya[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
                const float wa[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                uint4 out_r;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_r);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float2 zf = __bfloat1622float2(z2[c]);
                    const float v0 = (ya[2 * c] * inv * wa[2 * c]) * qwen4::sigmoid_f32(zf.x);
                    const float v1 = (ya[2 * c + 1] * inv * wa[2 * c + 1]) * qwen4::sigmoid_f32(zf.y);
                    o2[c] = __float22bfloat162_rn(make_float2(v0, v1));
                }
                o8[i] = out_r;
            }
            vec_out = true;
        }
    }
    if (!vec_out) {
        for (int j = threadIdx.x; j < vd; j += blockDim.x) {
            out_row[j] = qwen4::from_f32<T>(y_row[j] * inv * norm_w[j] * qwen4::sigmoid_f32(qwen4::to_f32(z_row[j])));
        }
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

// Coalesced 1-warp-per-group multi-query indexer scorer: reads each `index_slab[g]` ONCE across all V queries.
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
    const int past_len = params->past_len;
    const int complete_max = (past_len + v_tokens) / group;
    if (complete_max <= max_groups) return;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* s_sq = reinterpret_cast<float*>(smem_raw);
    const int total_sq = v_tokens * search_heads * search_dim;
    const int tid = threadIdx.x;
    if ((total_sq & 3) == 0 && qwen4::is_aligned16(sq)) {
        const int n4 = total_sq >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(sq);
        float4* dst4 = reinterpret_cast<float4*>(s_sq);
        for (int i = tid; i < n4; i += blockDim.x) dst4[i] = src4[i];
    } else {
        for (int i = tid; i < total_sq; i += blockDim.x) s_sq[i] = sq[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int global_warp = blockIdx.x * 8 + warp;
    const int total_warps = gridDim.x * 8;
    const float scale = rsqrtf(static_cast<float>(search_dim));
    const bool vec4 = ((search_dim & 3) == 0) && qwen4::is_aligned16(index_slab);
    const int n4 = search_dim >> 2;

    for (int g = global_warp; g < complete_max; g += total_warps) {
        const float* key = index_slab + static_cast<size_t>(g) * search_dim;

        if (vec4 && n4 <= 32) {
            const float4 kv = (lane < n4) ? reinterpret_cast<const float4*>(key)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int t = 0; t < v_tokens; ++t) {
                const int complete_t = (past_len + t + 1) / group;
                if (complete_t <= max_groups || g >= complete_t) continue;
                float total = 0.0f;
                for (int sh = 0; sh < search_heads; ++sh) {
                    const float4* q4 = reinterpret_cast<const float4*>(
                        s_sq + (static_cast<size_t>(t) * search_heads + sh) * search_dim
                    );
                    float dot = 0.0f;
                    if (lane < n4) {
                        const float4 qv = q4[lane];
                        dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
                    }
                    dot = qwen4::warp_reduce_sum(dot);
                    if (lane == 0 && dot > 0.0f) total += dot;
                }
                if (lane == 0) scores_out[static_cast<size_t>(t) * score_stride + g] = total * scale;
            }
        } else {
            for (int t = 0; t < v_tokens; ++t) {
                const int complete_t = (past_len + t + 1) / group;
                if (complete_t <= max_groups || g >= complete_t) continue;
                const float total = qwen4::attn_indexer_score_group(
                    s_sq + static_cast<size_t>(t) * search_heads * search_dim, key, search_heads, search_dim, lane
                );
                if (lane == 0) scores_out[static_cast<size_t>(t) * score_stride + g] = total * scale;
            }
        }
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

__device__ __forceinline__ uint4 mtp_ldg_evict_first_u4(const uint4* ptr) {
    return __ldcs(ptr);
}

__device__ __forceinline__ void mtp_warp_bitonic_sort_desc(float& val, int& idx, int lane) {
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir_desc = ((lane & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, val, stride);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, stride);
            const bool is_lower = (lane < (lane ^ stride));
            const bool want_better = (is_lower == dir_desc);
            const bool other_better = mtp_better_score(ov, oi, val, idx);
            if ((want_better && other_better) || (!want_better && !other_better && (val != ov || idx != oi))) {
                val = ov;
                idx = oi;
            }
        }
    }
}

// 4-way sorted merge deduplicating `sel_groups[0..v_tokens-1]` (all < complete_min) into
// packed `(group_id << 4) | tok_mask` entries stored in dead `scratch_scores` (`union_buf`).
// Cuts verify KV HBM traffic ~3.7x when `complete_min > max_groups` (ctx > 2048).
__global__ void verify_attn_union_groups_kernel(
    const MtpVerifyParams* __restrict__ params,
    const int* __restrict__ sel_groups,
    uint32_t* __restrict__ union_buf,
    int group,
    int max_groups,
    int v_tokens
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (v_tokens <= 1 || v_tokens > 4 || group < v_tokens || max_groups <= 0) return;
    const int past_len = params->past_len;
    const int complete_min = (past_len + 1) / group;
    if (complete_min <= max_groups) return;

    int ptrs[4] = {0, 0, 0, 0};
    int ends[4] = {0, 0, 0, 0};
    for (int t = 0; t < v_tokens; ++t) {
        int e = max_groups;
        // Exclude `complete_min` if present at the tail (handled in exact boundary tail loop).
        while (e > 0 && sel_groups[t * max_groups + (e - 1)] >= complete_min) {
            --e;
        }
        ends[t] = e;
    }

    uint32_t count = 0u;
    while (true) {
        int min_g = INT_MAX;
        for (int t = 0; t < v_tokens; ++t) {
            if (ptrs[t] < ends[t]) {
                const int g = sel_groups[t * max_groups + ptrs[t]];
                if (g < min_g) min_g = g;
            }
        }
        if (min_g == INT_MAX) break;
        uint32_t mask = 0u;
        for (int t = 0; t < v_tokens; ++t) {
            if (ptrs[t] < ends[t] && sel_groups[t * max_groups + ptrs[t]] == min_g) {
                mask |= (1u << t);
                ++ptrs[t];
            }
        }
        union_buf[1u + count] = (static_cast<uint32_t>(min_g) << 4) | mask;
        ++count;
    }
    union_buf[0] = count;
}

template <typename T>
__global__ void verify_attn_sparse_splitk_v_kernel(
    const MtpVerifyParams* __restrict__ params,
    const T* __restrict__ q,
    const T* __restrict__ k_slab,
    const T* __restrict__ v_slab,
    const int* __restrict__ sel_groups,
    const uint32_t* __restrict__ union_buf,
    float* __restrict__ partial_lse,
    float* __restrict__ partial_out,
    int heads,
    int kv_heads,
    int dim,
    int group,
    int max_groups,
    int v_tokens
) {
    constexpr int TILE_KV = qwen4::attn_tile_kv<T>();
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tz = blockIdx.z;
    if (tz >= v_tokens) return;

    const int past_len = params->past_len;
    const int kv_len_max = past_len + v_tokens;
    const int complete_min = (past_len + 1) / group;
    const int complete_max = kv_len_max / group;
    const bool dense_shared = (complete_max <= max_groups) && (v_tokens <= 4);
    const bool sparse_union = !dense_shared && (v_tokens > 1) && (v_tokens <= 4)
        && (group >= v_tokens) && (max_groups > 0) && (complete_min > max_groups) && (union_buf != nullptr);

    const int share = heads / kv_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh = kvh * share + warp;
    const float scale = rsqrtf(static_cast<float>(dim));
    const bool use_vec8 = (sizeof(T) == 2) && ((dim & 7) == 0)
        && qwen4::is_aligned16(k_slab) && qwen4::is_aligned16(v_slab);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    T* s_k = reinterpret_cast<T*>(smem_raw);
    T* s_v = s_k + static_cast<size_t>(TILE_KV) * dim;

    if (sparse_union) {
        // Shared-KV deduplicated sparse union path: blockIdx.z == 0 reads each unique KV group ONCE
        // for all V <= 4 tokens (~3.7x less KV HBM traffic at ctx > 2048).
        if (tz != 0) return;

        const int num_union = static_cast<int>(union_buf[0]);
        const int union_body = num_union * group;
        const int boundary_start = complete_min * group;
        const int boundary_len = kv_len_max - boundary_start;
        const int total_union = union_body + boundary_len;

        const int per_split = (total_union + qwen4::ATTN_NUM_SPLITS - 1) / qwen4::ATTN_NUM_SPLITS;
        const int start_i = split * per_split;
        const int end_i = (start_i + per_split < total_union) ? (start_i + per_split) : total_union;

        if (start_i >= end_i) {
            for (int t = 0; t < v_tokens; ++t) {
                const size_t sb = (static_cast<size_t>(t) * qwen4::ATTN_NUM_SPLITS + split) * heads + qh;
                if (lane == 0) partial_lse[sb] = -INFINITY;
                for (int d = lane; d < dim; d += 32) partial_out[sb * dim + d] = 0.0f;
            }
            return;
        }

        uint8_t has_cmin_mask = 0u;
        for (int t = 0; t < v_tokens; ++t) {
            const int ct = (past_len + t + 1) / group;
            if (ct > complete_min && sel_groups[t * max_groups + (max_groups - 1)] == complete_min) {
                has_cmin_mask |= static_cast<uint8_t>(1u << t);
            }
        }

        float q_reg[4][8];
        float acc[4][8];
        float m_val[4];
        float l_val[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            m_val[t] = -INFINITY;
            l_val[t] = 0.0f;
            const T* qp = (t < v_tokens) ? (q + (static_cast<size_t>(t) * heads + qh) * dim) : nullptr;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int d = lane + m * 32;
                q_reg[t][m] = (t < v_tokens && d < dim) ? qwen4::to_f32(qp[d]) : 0.0f;
                acc[t][m] = 0.0f;
            }
        }

        __shared__ int s_tok_pos[16];
        __shared__ uint8_t s_tok_mask[16];

        for (int tile_start = start_i; tile_start < end_i; tile_start += TILE_KV) {
            const int tile_cnt = (tile_start + TILE_KV <= end_i) ? TILE_KV : (end_i - tile_start);
            if (threadIdx.x < tile_cnt) {
                const int a_pos = tile_start + threadIdx.x;
                if (a_pos < union_body) {
                    const uint32_t entry = union_buf[1 + (a_pos / group)];
                    s_tok_pos[threadIdx.x] = static_cast<int>(entry >> 4) * group + (a_pos % group);
                    s_tok_mask[threadIdx.x] = static_cast<uint8_t>(entry & 0xfu);
                } else {
                    const int tok = boundary_start + (a_pos - union_body);
                    uint8_t tm = 0u;
                    for (int t = 0; t < v_tokens; ++t) {
                        if (tok <= past_len + t) {
                            const int ct = (past_len + t + 1) / group;
                            if (tok >= ct * group || ((has_cmin_mask & (1u << t)) != 0u)) {
                                tm |= static_cast<uint8_t>(1u << t);
                            }
                        }
                    }
                    s_tok_pos[threadIdx.x] = tok;
                    s_tok_mask[threadIdx.x] = tm;
                }
            }
            __syncthreads();

            if constexpr (sizeof(T) == 2) {
                if (use_vec8) {
                    const int n8 = dim >> 3;
                    const int total_vec = tile_cnt * n8;
                    for (int elem = threadIdx.x; elem < total_vec; elem += blockDim.x) {
                        const int r = elem / n8;
                        const int d8 = elem - r * n8;
                        const size_t kv_base = (static_cast<size_t>(s_tok_pos[r]) * kv_heads + kvh) * dim;
                        reinterpret_cast<uint4*>(s_k + static_cast<size_t>(r) * dim)[d8] =
                            reinterpret_cast<const uint4*>(k_slab + kv_base)[d8];
                        reinterpret_cast<uint4*>(s_v + static_cast<size_t>(r) * dim)[d8] =
                            reinterpret_cast<const uint4*>(v_slab + kv_base)[d8];
                    }
                } else {
                    for (int idx = threadIdx.x; idx < tile_cnt * dim; idx += blockDim.x) {
                        const int r = idx / dim;
                        const int d = idx - r * dim;
                        const size_t kv_off = (static_cast<size_t>(s_tok_pos[r]) * kv_heads + kvh) * dim + d;
                        s_k[idx] = k_slab[kv_off];
                        s_v[idx] = v_slab[kv_off];
                    }
                }
            } else {
                for (int idx = threadIdx.x; idx < tile_cnt * dim; idx += blockDim.x) {
                    const int r = idx / dim;
                    const int d = idx - r * dim;
                    const size_t kv_off = (static_cast<size_t>(s_tok_pos[r]) * kv_heads + kvh) * dim + d;
                    s_k[idx] = k_slab[kv_off];
                    s_v[idx] = v_slab[kv_off];
                }
            }
            __syncthreads();

            for (int r = 0; r < tile_cnt; ++r) {
                const uint8_t tm = s_tok_mask[r];
                if (tm == 0u) continue;
                const T* kr = s_k + static_cast<size_t>(r) * dim;
                const T* vr = s_v + static_cast<size_t>(r) * dim;
                float k_reg[8];
                float v_reg[8];
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int d = lane + m * 32;
                    k_reg[m] = (d < dim) ? qwen4::to_f32(kr[d]) : 0.0f;
                    v_reg[m] = (d < dim) ? qwen4::to_f32(vr[d]) : 0.0f;
                }
                for (int t = 0; t < v_tokens; ++t) {
                    if (!(tm & (1u << t))) continue;
                    float dot = 0.0f;
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        dot = fmaf(q_reg[t][m], k_reg[m], dot);
                    }
                    const float score = qwen4::warp_reduce_sum(dot) * scale;
                    const float m_new = fmaxf(m_val[t], score);
                    const float alpha = (m_val[t] == -INFINITY) ? 0.0f : expf(m_val[t] - m_new);
                    const float p = expf(score - m_new);
                    l_val[t] = fmaf(l_val[t], alpha, p);
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        acc[t][m] = fmaf(acc[t][m], alpha, p * v_reg[m]);
                    }
                    m_val[t] = m_new;
                }
            }
            __syncthreads();
        }

        for (int t = 0; t < v_tokens; ++t) {
            const size_t sb = (static_cast<size_t>(t) * qwen4::ATTN_NUM_SPLITS + split) * heads + qh;
            if (lane == 0) partial_lse[sb] = (l_val[t] > 0.0f) ? (m_val[t] + logf(l_val[t])) : -INFINITY;
            const float inv_l = (l_val[t] > 0.0f) ? (1.0f / l_val[t]) : 0.0f;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int d = lane + m * 32;
                if (d < dim) partial_out[sb * dim + d] = acc[t][m] * inv_l;
            }
        }
        return;
    }

    if (dense_shared) {
        // Shared-KV dense path: blockIdx.z == 0 handles all V <= 4 queries in a single K/V pass!
        if (tz != 0) return;

        const int per_split = (kv_len_max + qwen4::ATTN_NUM_SPLITS - 1) / qwen4::ATTN_NUM_SPLITS;
        const int start_i = split * per_split;
        const int end_i = (start_i + per_split < kv_len_max) ? (start_i + per_split) : kv_len_max;

        if (start_i >= end_i) {
            for (int t = 0; t < v_tokens; ++t) {
                const size_t sb = (static_cast<size_t>(t) * qwen4::ATTN_NUM_SPLITS + split) * heads + qh;
                if (lane == 0) partial_lse[sb] = -INFINITY;
                for (int d = lane; d < dim; d += 32) partial_out[sb * dim + d] = 0.0f;
            }
            return;
        }

        float q_reg[4][8];
        float acc[4][8];
        float m_val[4];
        float l_val[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            m_val[t] = -INFINITY;
            l_val[t] = 0.0f;
            const T* qp = (t < v_tokens) ? (q + (static_cast<size_t>(t) * heads + qh) * dim) : nullptr;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int d = lane + m * 32;
                q_reg[t][m] = (t < v_tokens && d < dim) ? qwen4::to_f32(qp[d]) : 0.0f;
                acc[t][m] = 0.0f;
            }
        }

        for (int tile_start = start_i; tile_start < end_i; tile_start += TILE_KV) {
            const int tile_cnt = (tile_start + TILE_KV <= end_i) ? TILE_KV : (end_i - tile_start);
            if constexpr (sizeof(T) == 2) {
                if (use_vec8) {
                    const int n8 = dim >> 3;
                    const int total_vec = tile_cnt * n8;
                    for (int elem = threadIdx.x; elem < total_vec; elem += blockDim.x) {
                        const int r = elem / n8;
                        const int d8 = elem - r * n8;
                        const int tok = tile_start + r;
                        const size_t kv_base = (static_cast<size_t>(tok) * kv_heads + kvh) * dim;
                        reinterpret_cast<uint4*>(s_k + static_cast<size_t>(r) * dim)[d8] =
                            reinterpret_cast<const uint4*>(k_slab + kv_base)[d8];
                        reinterpret_cast<uint4*>(s_v + static_cast<size_t>(r) * dim)[d8] =
                            reinterpret_cast<const uint4*>(v_slab + kv_base)[d8];
                    }
                } else {
                    for (int idx = threadIdx.x; idx < tile_cnt * dim; idx += blockDim.x) {
                        const int r = idx / dim;
                        const int d = idx - r * dim;
                        const int tok = tile_start + r;
                        const size_t kv_off = (static_cast<size_t>(tok) * kv_heads + kvh) * dim + d;
                        s_k[idx] = k_slab[kv_off];
                        s_v[idx] = v_slab[kv_off];
                    }
                }
            } else {
                for (int idx = threadIdx.x; idx < tile_cnt * dim; idx += blockDim.x) {
                    const int r = idx / dim;
                    const int d = idx - r * dim;
                    const int tok = tile_start + r;
                    const size_t kv_off = (static_cast<size_t>(tok) * kv_heads + kvh) * dim + d;
                    s_k[idx] = k_slab[kv_off];
                    s_v[idx] = v_slab[kv_off];
                }
            }
            __syncthreads();

            for (int r = 0; r < tile_cnt; ++r) {
                const int tok = tile_start + r;
                const T* kr = s_k + static_cast<size_t>(r) * dim;
                const T* vr = s_v + static_cast<size_t>(r) * dim;
                float k_reg[8];
                float v_reg[8];
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int d = lane + m * 32;
                    k_reg[m] = (d < dim) ? qwen4::to_f32(kr[d]) : 0.0f;
                    v_reg[m] = (d < dim) ? qwen4::to_f32(vr[d]) : 0.0f;
                }
                for (int t = 0; t < v_tokens; ++t) {
                    if (tok > past_len + t) continue;
                    float dot = 0.0f;
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        dot = fmaf(q_reg[t][m], k_reg[m], dot);
                    }
                    const float score = qwen4::warp_reduce_sum(dot) * scale;
                    const float m_new = fmaxf(m_val[t], score);
                    const float alpha = (m_val[t] == -INFINITY) ? 0.0f : expf(m_val[t] - m_new);
                    const float p = expf(score - m_new);
                    l_val[t] = fmaf(l_val[t], alpha, p);
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        acc[t][m] = fmaf(acc[t][m], alpha, p * v_reg[m]);
                    }
                    m_val[t] = m_new;
                }
            }
            __syncthreads();
        }

        for (int t = 0; t < v_tokens; ++t) {
            const size_t sb = (static_cast<size_t>(t) * qwen4::ATTN_NUM_SPLITS + split) * heads + qh;
            if (lane == 0) partial_lse[sb] = (l_val[t] > 0.0f) ? (m_val[t] + logf(l_val[t])) : -INFINITY;
            const float inv_l = (l_val[t] > 0.0f) ? (1.0f / l_val[t]) : 0.0f;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int d = lane + m * 32;
                if (d < dim) partial_out[sb * dim + d] = acc[t][m] * inv_l;
            }
        }
        return;
    }

    // Sparse path (or v_tokens > 4): per-token vectorized uint4 + TILE_KV loop.
    const int t = tz;
    const int kv_len = past_len + t + 1;
    const int complete = kv_len / group;
    const int tail_len = kv_len % group;
    const bool is_sparse = complete > max_groups;
    const int attended = is_sparse ? (max_groups * group + tail_len) : kv_len;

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

    const int tail_start = complete * group;
    const int sparse_sel_tokens = max_groups * group;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int tile_start = start_i; tile_start < end_i; tile_start += TILE_KV) {
        const int tile_cnt = (tile_start + TILE_KV <= end_i) ? TILE_KV : (end_i - tile_start);
        if constexpr (sizeof(T) == 2) {
            if (use_vec8) {
                const int n8 = dim >> 3;
                const int total_vec = tile_cnt * n8;
                for (int elem = threadIdx.x; elem < total_vec; elem += blockDim.x) {
                    const int r = elem / n8;
                    const int d8 = elem - r * n8;
                    const int a_pos = tile_start + r;
                    const int tok = !is_sparse
                        ? a_pos
                        : ((a_pos < sparse_sel_tokens) ? (sel_t[a_pos / group] * group + (a_pos % group))
                                                       : (tail_start + (a_pos - sparse_sel_tokens)));
                    const size_t kv_base = (static_cast<size_t>(tok) * kv_heads + kvh) * dim;
                    reinterpret_cast<uint4*>(s_k + static_cast<size_t>(r) * dim)[d8] =
                        reinterpret_cast<const uint4*>(k_slab + kv_base)[d8];
                    reinterpret_cast<uint4*>(s_v + static_cast<size_t>(r) * dim)[d8] =
                        reinterpret_cast<const uint4*>(v_slab + kv_base)[d8];
                }
            } else {
                for (int idx = threadIdx.x; idx < tile_cnt * dim; idx += blockDim.x) {
                    const int r = idx / dim;
                    const int d = idx - r * dim;
                    const int a_pos = tile_start + r;
                    const int tok = !is_sparse
                        ? a_pos
                        : ((a_pos < sparse_sel_tokens) ? (sel_t[a_pos / group] * group + (a_pos % group))
                                                       : (tail_start + (a_pos - sparse_sel_tokens)));
                    const size_t kv_off = (static_cast<size_t>(tok) * kv_heads + kvh) * dim + d;
                    s_k[idx] = k_slab[kv_off];
                    s_v[idx] = v_slab[kv_off];
                }
            }
        } else {
            for (int idx = threadIdx.x; idx < tile_cnt * dim; idx += blockDim.x) {
                const int r = idx / dim;
                const int d = idx - r * dim;
                const int a_pos = tile_start + r;
                const int tok = !is_sparse
                    ? a_pos
                    : ((a_pos < sparse_sel_tokens) ? (sel_t[a_pos / group] * group + (a_pos % group))
                                                   : (tail_start + (a_pos - sparse_sel_tokens)));
                const size_t kv_off = (static_cast<size_t>(tok) * kv_heads + kvh) * dim + d;
                s_k[idx] = k_slab[kv_off];
                s_v[idx] = v_slab[kv_off];
            }
        }
        __syncthreads();

        for (int r = 0; r < tile_cnt; ++r) {
            const T* kr = s_k + static_cast<size_t>(r) * dim;
            const T* vr = s_v + static_cast<size_t>(r) * dim;
            float dot = 0.0f;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int d = lane + m * 32;
                if (d < dim) dot = fmaf(q_reg[m], qwen4::to_f32(kr[d]), dot);
            }
            const float score = qwen4::warp_reduce_sum(dot) * scale;
            const float m_new = fmaxf(m_val, score);
            const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
            const float p = expf(score - m_new);
            l_val = fmaf(l_val, alpha, p);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int d = lane + m * 32;
                if (d < dim) acc[m] = fmaf(acc[m], alpha, p * qwen4::to_f32(vr[d]));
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
    if (t >= v_tokens) return;

    const size_t t_base = static_cast<size_t>(t) * qwen4::ATTN_NUM_SPLITS * heads;
    __shared__ float s_lse[qwen4::ATTN_NUM_SPLITS];
    __shared__ float s_w[qwen4::ATTN_NUM_SPLITS];

    float lmax = -INFINITY;
    for (int s = threadIdx.x; s < qwen4::ATTN_NUM_SPLITS; s += blockDim.x) {
        const float v = partial_lse[t_base + static_cast<size_t>(s) * heads + h];
        s_lse[s] = v;
        lmax = fmaxf(lmax, v);
    }
    const float max_l = qwen4::block_reduce_max(lmax);

    float lsum = 0.0f;
    for (int s = threadIdx.x; s < qwen4::ATTN_NUM_SPLITS; s += blockDim.x) {
        const float v = s_lse[s];
        const float w = (v > -INFINITY && isfinite(max_l)) ? expf(v - max_l) : 0.0f;
        s_w[s] = w;
        lsum += w;
    }
    const float sum_w = qwen4::block_reduce_sum(lsum);
    const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    for (int s = threadIdx.x; s < qwen4::ATTN_NUM_SPLITS; s += blockDim.x) {
        s_w[s] *= inv;
    }
    __syncthreads();

    const int d = threadIdx.x;
    if (d >= dim) return;

    float attn_val = 0.0f;
    for (int s = 0; s < qwen4::ATTN_NUM_SPLITS; ++s) {
        const float w = s_w[s];
        if (w > 0.0f) {
            attn_val = fmaf(w, partial_out[(t_base + static_cast<size_t>(s) * heads + h) * dim + d], attn_val);
        }
    }

    const T* p_row = proj + static_cast<size_t>(t) * proj_cols;
    const float gate = qwen4::sigmoid_f32(qwen4::to_f32(p_row[static_cast<size_t>(h) * 2 * dim + dim + d]));
    out[(static_cast<size_t>(t) * heads + h) * dim + d] = qwen4::from_f32<T>(attn_val * gate);
}

// ---------------------------------------------------------------- 5. Verify (T = V) Deduplicated MoE (routed + shared fused)

template <typename T>
__global__ void verify_moe_route_v_kernel(
    const T* __restrict__ router_sg,
    uint32_t* __restrict__ top_idx,
    float* __restrict__ top_w,
    float* __restrict__ shared_w,
    int num_experts,
    int top_k,
    int v_tokens
) {
    const int t = blockIdx.x;
    if (t >= v_tokens) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int stride = num_experts + 1;
    const T* row = router_sg + static_cast<size_t>(t) * stride;

    __shared__ float smem_v[8];
    __shared__ int smem_i[8];
    __shared__ uint32_t picked_idx[32];
    __shared__ float picked_prob[32];

    float local_max = -INFINITY;
    for (int e = tid; e < num_experts; e += blockDim.x) {
        local_max = fmaxf(local_max, qwen4::to_f32(row[e]));
    }
    const float row_max = qwen4::block_reduce_max(local_max);

    float local_sum = 0.0f;
    if (isfinite(row_max)) {
        for (int e = tid; e < num_experts; e += blockDim.x) {
            local_sum += expf(qwen4::to_f32(row[e]) - row_max);
        }
    }
    const float bsum = qwen4::block_reduce_sum(local_sum);
    const float inv_sum = (isfinite(row_max) && bsum > 0.0f) ? (1.0f / bsum) : 0.0f;

    // Fast warp-bitonic top-K for E <= 256 && top_k <= 8 (1 barrier vs 2*top_k = 16 barriers).
    if (num_experts <= 256 && top_k <= 8) {
        __shared__ float cand_v[64];
        __shared__ int cand_i[64];

        float my_v = -INFINITY;
        int my_i = INT_MAX;
        if (tid < num_experts) {
            my_v = isfinite(row_max) ? (expf(qwen4::to_f32(row[tid]) - row_max) * inv_sum) : 0.0f;
            my_i = tid;
        }
        mtp_warp_bitonic_sort_desc(my_v, my_i, lane);
        if (lane < top_k) {
            cand_v[warp * top_k + lane] = my_v;
            cand_i[warp * top_k + lane] = my_i;
        }
        __syncthreads();

        if (warp == 0) {
            const int total_cand = 8 * top_k;
            float v0 = (lane < total_cand) ? cand_v[lane] : -INFINITY;
            int i0 = (lane < total_cand) ? cand_i[lane] : INT_MAX;
            float v1 = (lane + 32 < total_cand) ? cand_v[lane + 32] : -INFINITY;
            int i1 = (lane + 32 < total_cand) ? cand_i[lane + 32] : INT_MAX;
            for (int k = 0; k < top_k; ++k) {
                const bool use_0 = mtp_better_score(v0, i0, v1, i1);
                float bv = use_0 ? v0 : v1;
                int bi = use_0 ? i0 : i1;
                mtp_warp_reduce_argmax(bv, bi);
                const int winner = __shfl_sync(0xffffffffu, bi, 0);
                if (lane == 0) {
                    int wi = winner;
                    float wv = bv;
                    if (wi < 0 || wi >= num_experts) { wi = 0; wv = 0.0f; }
                    picked_idx[k] = static_cast<uint32_t>(wi);
                    picked_prob[k] = isnan(wv) ? 0.0f : wv;
                }
                if (i0 == winner) { v0 = -INFINITY; i0 = INT_MAX; }
                if (i1 == winner) { v1 = -INFINITY; i1 = INT_MAX; }
            }
            if (lane == 0) {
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
        }
        return;
    }

    const bool single_cached = (num_experts <= 256);
    float cached_p = -INFINITY;
    bool taken = false;
    if (single_cached && tid < num_experts) {
        cached_p = isfinite(row_max) ? (expf(qwen4::to_f32(row[tid]) - row_max) * inv_sum) : 0.0f;
    }

    for (int k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        int best_i = INT_MAX;
        if (single_cached) {
            if (tid < num_experts && !taken) {
                best_v = cached_p;
                best_i = tid;
            }
        } else {
            auto is_taken = [&](int e) {
                for (int p = 0; p < k; ++p) {
                    if (picked_idx[p] == static_cast<uint32_t>(e)) return true;
                }
                return false;
            };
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
        if (single_cached && tid == static_cast<int>(picked_idx[k])) {
            taken = true;
            cached_p = -INFINITY;
        }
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
}

__global__ void verify_moe_group_v_kernel(
    const uint32_t* __restrict__ top_idx,
    const uint32_t* __restrict__ valid_mask_ptr,
    uint32_t* __restrict__ unique_e,
    uint32_t* __restrict__ unique_mask,
    uint8_t* __restrict__ unique_slot,
    int32_t* __restrict__ num_unique,
    int top_k,
    int v_tokens
) {
    const int lane = threadIdx.x;
    const uint32_t all_mask = (v_tokens >= 32) ? 0xffffffffu : ((1u << v_tokens) - 1u);
    const uint32_t vmask = (valid_mask_ptr != nullptr) ? ((*valid_mask_ptr) & all_mask) : all_mask;
    __shared__ uint32_t s_ue[MTP_MAX_V * 32];
    int u_cnt = 0;

    for (int t = 0; t < v_tokens; ++t) {
        if ((vmask & (1u << t)) == 0u) continue;
        for (int k = 0; k < top_k; ++k) {
            const uint32_t e = top_idx[static_cast<size_t>(t) * top_k + k];
            int found = -1;
            for (int base = 0; base < u_cnt; base += 32) {
                const int u_idx = base + lane;
                const unsigned match = __ballot_sync(0xffffffffu, u_idx < u_cnt && s_ue[u_idx] == e);
                if (match != 0u) {
                    found = base + (__ffs(match) - 1);
                    break;
                }
            }
            if (found < 0) {
                found = u_cnt++;
                if (lane == 0) {
                    s_ue[found] = e;
                    unique_e[found] = e;
                    unique_mask[found] = 0u;
                }
                __syncwarp();
            }
            if (lane == 0) {
                unique_mask[found] |= (1u << t);
                unique_slot[found * MTP_MAX_V + t] = static_cast<uint8_t>(k);
            }
        }
    }

    // Append shared expert as sentinel `UINT32_MAX` at slot `top_k` for all active tokens in `vmask`.
    if (lane == 0) {
        unique_e[u_cnt] = UINT32_MAX;
        unique_mask[u_cnt] = vmask;
        for (int t = 0; t < v_tokens; ++t) {
            unique_slot[u_cnt * MTP_MAX_V + t] = static_cast<uint8_t>(top_k);
        }
        *num_unique = u_cnt + 1;
    }
}

template <typename T>
__global__ void verify_moe_gate_up_silu_v_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gate_up,
    const T* __restrict__ shared_gate_up,
    const uint32_t* __restrict__ unique_e,
    const uint32_t* __restrict__ unique_mask,
    const uint8_t* __restrict__ unique_slot,
    const int32_t* __restrict__ num_unique,
    T* __restrict__ inter,
    int hidden,
    int inner,
    int top_k,
    int v_tokens
) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    T* sx = reinterpret_cast<T*>(smem_raw);

    const int tid = threadIdx.x;
    const int total_x = v_tokens * hidden;
    if constexpr (sizeof(T) == 2) {
        if ((total_x & 7) == 0 && qwen4::is_aligned16(x) && qwen4::is_aligned16(sx)) {
            const int n8 = total_x >> 3;
            const uint4* x8 = reinterpret_cast<const uint4*>(x);
            uint4* sx8 = reinterpret_cast<uint4*>(sx);
            for (int j = tid; j < n8; j += blockDim.x) {
                sx8[j] = x8[j];
            }
        } else {
            for (int j = tid; j < total_x; j += blockDim.x) {
                sx[j] = x[j];
            }
        }
    } else {
        for (int j = tid; j < total_x; j += blockDim.x) {
            sx[j] = x[j];
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nu = *num_unique;
    const int row_tiles = (inner + 7) / 8;
    const int total_work = nu * row_tiles;
    const int active_slots = top_k + 1;
    const size_t H = static_cast<size_t>(hidden);
    const size_t I = static_cast<size_t>(inner);

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        const int u = work / row_tiles;
        const int rtile = work - u * row_tiles;
        const int row0 = rtile * 8 + warp * 2;
        const int row1 = row0 + 1;
        if (row0 >= inner) continue;
        const bool has_r1 = (row1 < inner);

        const uint32_t e = unique_e[u];
        const uint32_t mask = unique_mask[u];
        const T* w_base = (e == UINT32_MAX)
            ? shared_gate_up
            : (gate_up + static_cast<size_t>(e) * (2 * I) * H);
        const T* w_g0 = w_base + static_cast<size_t>(row0) * H;
        const T* w_u0 = w_base + static_cast<size_t>(inner + row0) * H;
        const T* w_g1 = has_r1 ? (w_base + static_cast<size_t>(row1) * H) : nullptr;
        const T* w_u1 = has_r1 ? (w_base + static_cast<size_t>(inner + row1) * H) : nullptr;

        const bool use_vec8 = (sizeof(T) == 2) && ((hidden & 7) == 0)
            && qwen4::is_aligned16(sx) && qwen4::is_aligned16(w_g0) && qwen4::is_aligned16(w_u0);

        int toks[MTP_MAX_V];
        int slots[MTP_MAX_V];
        int cnt = 0;
        uint32_t m = mask;
        while (m) {
            const int t = __ffs(m) - 1;
            toks[cnt] = t;
            slots[cnt] = static_cast<int>(unique_slot[u * MTP_MAX_V + t]);
            ++cnt;
            m &= (m - 1u);
        }

        if (cnt == 1) {
            const int t0 = toks[0];
            const int s0 = slots[0];
            const T* x0 = sx + static_cast<size_t>(t0) * H;
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            bool vec = false;
            if constexpr (sizeof(T) == 2) {
                if (use_vec8) {
                    const int n8 = hidden >> 3;
                    const uint4* x8 = reinterpret_cast<const uint4*>(x0);
                    const uint4* wg0_8 = reinterpret_cast<const uint4*>(w_g0);
                    const uint4* wu0_8 = reinterpret_cast<const uint4*>(w_u0);
                    if (has_r1) {
                        const uint4* wg1_8 = reinterpret_cast<const uint4*>(w_g1);
                        const uint4* wu1_8 = reinterpret_cast<const uint4*>(w_u1);
                        #pragma unroll 4
                        for (int j = lane; j < n8; j += 32) {
                            const uint4 xv = x8[j];
                            const uint4 g0v = __ldg(wg0_8 + j), u0v = __ldg(wu0_8 + j);
                            const uint4 g1v = __ldg(wg1_8 + j), u1v = __ldg(wu1_8 + j);
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                            const __nv_bfloat162* g0_2 = reinterpret_cast<const __nv_bfloat162*>(&g0v);
                            const __nv_bfloat162* u0_2 = reinterpret_cast<const __nv_bfloat162*>(&u0v);
                            const __nv_bfloat162* g1_2 = reinterpret_cast<const __nv_bfloat162*>(&g1v);
                            const __nv_bfloat162* u1_2 = reinterpret_cast<const __nv_bfloat162*>(&u1v);
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const float2 xf = __bfloat1622float2(x2[c]);
                                const float2 g0f = __bfloat1622float2(g0_2[c]);
                                const float2 u0f = __bfloat1622float2(u0_2[c]);
                                const float2 g1f = __bfloat1622float2(g1_2[c]);
                                const float2 u1f = __bfloat1622float2(u1_2[c]);
                                ag0 = fmaf(xf.x, g0f.x, ag0); ag0 = fmaf(xf.y, g0f.y, ag0);
                                au0 = fmaf(xf.x, u0f.x, au0); au0 = fmaf(xf.y, u0f.y, au0);
                                ag1 = fmaf(xf.x, g1f.x, ag1); ag1 = fmaf(xf.y, g1f.y, ag1);
                                au1 = fmaf(xf.x, u1f.x, au1); au1 = fmaf(xf.y, u1f.y, au1);
                            }
                        }
                    } else {
                        #pragma unroll 4
                        for (int j = lane; j < n8; j += 32) {
                            const uint4 xv = x8[j];
                            const uint4 g0v = __ldg(wg0_8 + j), u0v = __ldg(wu0_8 + j);
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                            const __nv_bfloat162* g0_2 = reinterpret_cast<const __nv_bfloat162*>(&g0v);
                            const __nv_bfloat162* u0_2 = reinterpret_cast<const __nv_bfloat162*>(&u0v);
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const float2 xf = __bfloat1622float2(x2[c]);
                                const float2 g0f = __bfloat1622float2(g0_2[c]);
                                const float2 u0f = __bfloat1622float2(u0_2[c]);
                                ag0 = fmaf(xf.x, g0f.x, ag0); ag0 = fmaf(xf.y, g0f.y, ag0);
                                au0 = fmaf(xf.x, u0f.x, au0); au0 = fmaf(xf.y, u0f.y, au0);
                            }
                        }
                    }
                    vec = true;
                }
            }
            if (!vec) {
                if (has_r1) {
                    for (int j = lane; j < hidden; j += 32) {
                        const float xv = qwen4::to_f32(x0[j]);
                        ag0 = fmaf(xv, qwen4::to_f32(w_g0[j]), ag0);
                        au0 = fmaf(xv, qwen4::to_f32(w_u0[j]), au0);
                        ag1 = fmaf(xv, qwen4::to_f32(w_g1[j]), ag1);
                        au1 = fmaf(xv, qwen4::to_f32(w_u1[j]), au1);
                    }
                } else {
                    for (int j = lane; j < hidden; j += 32) {
                        const float xv = qwen4::to_f32(x0[j]);
                        ag0 = fmaf(xv, qwen4::to_f32(w_g0[j]), ag0);
                        au0 = fmaf(xv, qwen4::to_f32(w_u0[j]), au0);
                    }
                }
            }
            ag0 = qwen4::warp_reduce_sum(ag0);
            au0 = qwen4::warp_reduce_sum(au0);
            if (lane == 0) {
                inter[(static_cast<size_t>(t0) * active_slots + s0) * I + row0] =
                    qwen4::from_f32<T>(qwen4::silu_f32(ag0) * au0);
            }
            if (has_r1) {
                ag1 = qwen4::warp_reduce_sum(ag1);
                au1 = qwen4::warp_reduce_sum(au1);
                if (lane == 0) {
                    inter[(static_cast<size_t>(t0) * active_slots + s0) * I + row1] =
                        qwen4::from_f32<T>(qwen4::silu_f32(ag1) * au1);
                }
            }
            continue;
        }

        if (cnt == 2) {
            const int t0 = toks[0], t1 = toks[1];
            const int s0 = slots[0], s1 = slots[1];
            const T* x0 = sx + static_cast<size_t>(t0) * H;
            const T* x1 = sx + static_cast<size_t>(t1) * H;
            float ag0_0 = 0.0f, au0_0 = 0.0f, ag0_1 = 0.0f, au0_1 = 0.0f;
            float ag1_0 = 0.0f, au1_0 = 0.0f, ag1_1 = 0.0f, au1_1 = 0.0f;
            bool vec = false;
            if constexpr (sizeof(T) == 2) {
                if (use_vec8) {
                    const int n8 = hidden >> 3;
                    const uint4* x0_8 = reinterpret_cast<const uint4*>(x0);
                    const uint4* x1_8 = reinterpret_cast<const uint4*>(x1);
                    const uint4* wg0_8 = reinterpret_cast<const uint4*>(w_g0);
                    const uint4* wu0_8 = reinterpret_cast<const uint4*>(w_u0);
                    if (has_r1) {
                        const uint4* wg1_8 = reinterpret_cast<const uint4*>(w_g1);
                        const uint4* wu1_8 = reinterpret_cast<const uint4*>(w_u1);
                        #pragma unroll 4
                        for (int j = lane; j < n8; j += 32) {
                            const uint4 xv0 = x0_8[j], xv1 = x1_8[j];
                            const uint4 g0v = __ldg(wg0_8 + j), u0v = __ldg(wu0_8 + j);
                            const uint4 g1v = __ldg(wg1_8 + j), u1v = __ldg(wu1_8 + j);
                            const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                            const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                            const __nv_bfloat162* g0_2 = reinterpret_cast<const __nv_bfloat162*>(&g0v);
                            const __nv_bfloat162* u0_2 = reinterpret_cast<const __nv_bfloat162*>(&u0v);
                            const __nv_bfloat162* g1_2 = reinterpret_cast<const __nv_bfloat162*>(&g1v);
                            const __nv_bfloat162* u1_2 = reinterpret_cast<const __nv_bfloat162*>(&u1v);
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const float2 xf0 = __bfloat1622float2(x2_0[c]);
                                const float2 xf1 = __bfloat1622float2(x2_1[c]);
                                const float2 g0f = __bfloat1622float2(g0_2[c]);
                                const float2 u0f = __bfloat1622float2(u0_2[c]);
                                const float2 g1f = __bfloat1622float2(g1_2[c]);
                                const float2 u1f = __bfloat1622float2(u1_2[c]);
                                ag0_0 = fmaf(xf0.x, g0f.x, ag0_0); ag0_0 = fmaf(xf0.y, g0f.y, ag0_0);
                                au0_0 = fmaf(xf0.x, u0f.x, au0_0); au0_0 = fmaf(xf0.y, u0f.y, au0_0);
                                ag0_1 = fmaf(xf1.x, g0f.x, ag0_1); ag0_1 = fmaf(xf1.y, g0f.y, ag0_1);
                                au0_1 = fmaf(xf1.x, u0f.x, au0_1); au0_1 = fmaf(xf1.y, u0f.y, au0_1);
                                ag1_0 = fmaf(xf0.x, g1f.x, ag1_0); ag1_0 = fmaf(xf0.y, g1f.y, ag1_0);
                                au1_0 = fmaf(xf0.x, u1f.x, au1_0); au1_0 = fmaf(xf0.y, u1f.y, au1_0);
                                ag1_1 = fmaf(xf1.x, g1f.x, ag1_1); ag1_1 = fmaf(xf1.y, g1f.y, ag1_1);
                                au1_1 = fmaf(xf1.x, u1f.x, au1_1); au1_1 = fmaf(xf1.y, u1f.y, au1_1);
                            }
                        }
                    } else {
                        #pragma unroll 4
                        for (int j = lane; j < n8; j += 32) {
                            const uint4 xv0 = x0_8[j], xv1 = x1_8[j];
                            const uint4 g0v = __ldg(wg0_8 + j), u0v = __ldg(wu0_8 + j);
                            const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                            const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                            const __nv_bfloat162* g0_2 = reinterpret_cast<const __nv_bfloat162*>(&g0v);
                            const __nv_bfloat162* u0_2 = reinterpret_cast<const __nv_bfloat162*>(&u0v);
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const float2 xf0 = __bfloat1622float2(x2_0[c]);
                                const float2 xf1 = __bfloat1622float2(x2_1[c]);
                                const float2 g0f = __bfloat1622float2(g0_2[c]);
                                const float2 u0f = __bfloat1622float2(u0_2[c]);
                                ag0_0 = fmaf(xf0.x, g0f.x, ag0_0); ag0_0 = fmaf(xf0.y, g0f.y, ag0_0);
                                au0_0 = fmaf(xf0.x, u0f.x, au0_0); au0_0 = fmaf(xf0.y, u0f.y, au0_0);
                                ag0_1 = fmaf(xf1.x, g0f.x, ag0_1); ag0_1 = fmaf(xf1.y, g0f.y, ag0_1);
                                au0_1 = fmaf(xf1.x, u0f.x, au0_1); au0_1 = fmaf(xf1.y, u0f.y, au0_1);
                            }
                        }
                    }
                    vec = true;
                }
            }
            if (!vec) {
                for (int j = lane; j < hidden; j += 32) {
                    const float v0 = qwen4::to_f32(x0[j]), v1 = qwen4::to_f32(x1[j]);
                    const float g0 = qwen4::to_f32(w_g0[j]), u0 = qwen4::to_f32(w_u0[j]);
                    ag0_0 = fmaf(v0, g0, ag0_0); au0_0 = fmaf(v0, u0, au0_0);
                    ag0_1 = fmaf(v1, g0, ag0_1); au0_1 = fmaf(v1, u0, au0_1);
                    if (has_r1) {
                        const float g1 = qwen4::to_f32(w_g1[j]), u1 = qwen4::to_f32(w_u1[j]);
                        ag1_0 = fmaf(v0, g1, ag1_0); au1_0 = fmaf(v0, u1, au1_0);
                        ag1_1 = fmaf(v1, g1, ag1_1); au1_1 = fmaf(v1, u1, au1_1);
                    }
                }
            }
            ag0_0 = qwen4::warp_reduce_sum(ag0_0); au0_0 = qwen4::warp_reduce_sum(au0_0);
            ag0_1 = qwen4::warp_reduce_sum(ag0_1); au0_1 = qwen4::warp_reduce_sum(au0_1);
            if (lane == 0) {
                inter[(static_cast<size_t>(t0) * active_slots + s0) * I + row0] =
                    qwen4::from_f32<T>(qwen4::silu_f32(ag0_0) * au0_0);
                inter[(static_cast<size_t>(t1) * active_slots + s1) * I + row0] =
                    qwen4::from_f32<T>(qwen4::silu_f32(ag0_1) * au0_1);
            }
            if (has_r1) {
                ag1_0 = qwen4::warp_reduce_sum(ag1_0); au1_0 = qwen4::warp_reduce_sum(au1_0);
                ag1_1 = qwen4::warp_reduce_sum(ag1_1); au1_1 = qwen4::warp_reduce_sum(au1_1);
                if (lane == 0) {
                    inter[(static_cast<size_t>(t0) * active_slots + s0) * I + row1] =
                        qwen4::from_f32<T>(qwen4::silu_f32(ag1_0) * au1_0);
                    inter[(static_cast<size_t>(t1) * active_slots + s1) * I + row1] =
                        qwen4::from_f32<T>(qwen4::silu_f32(ag1_1) * au1_1);
                }
            }
            continue;
        }

        // General cnt >= 3 (including shared expert where cnt == v_tokens).
        float acc_g0[MTP_MAX_V], acc_u0[MTP_MAX_V];
        float acc_g1[MTP_MAX_V], acc_u1[MTP_MAX_V];
        #pragma unroll
        for (int i = 0; i < MTP_MAX_V; ++i) {
            acc_g0[i] = 0.0f; acc_u0[i] = 0.0f;
            acc_g1[i] = 0.0f; acc_u1[i] = 0.0f;
        }

        bool vec = false;
        if constexpr (sizeof(T) == 2) {
            if (use_vec8) {
                const int n8 = hidden >> 3;
                const uint4* wg0_8 = reinterpret_cast<const uint4*>(w_g0);
                const uint4* wu0_8 = reinterpret_cast<const uint4*>(w_u0);
                const uint4* wg1_8 = has_r1 ? reinterpret_cast<const uint4*>(w_g1) : nullptr;
                const uint4* wu1_8 = has_r1 ? reinterpret_cast<const uint4*>(w_u1) : nullptr;
                #pragma unroll 2
                for (int j = lane; j < n8; j += 32) {
                    const uint4 g0v = __ldg(wg0_8 + j), u0v = __ldg(wu0_8 + j);
                    const uint4 g1v = has_r1 ? __ldg(wg1_8 + j) : make_uint4(0, 0, 0, 0);
                    const uint4 u1v = has_r1 ? __ldg(wu1_8 + j) : make_uint4(0, 0, 0, 0);
                    const __nv_bfloat162* g0_2 = reinterpret_cast<const __nv_bfloat162*>(&g0v);
                    const __nv_bfloat162* u0_2 = reinterpret_cast<const __nv_bfloat162*>(&u0v);
                    const __nv_bfloat162* g1_2 = reinterpret_cast<const __nv_bfloat162*>(&g1v);
                    const __nv_bfloat162* u1_2 = reinterpret_cast<const __nv_bfloat162*>(&u1v);
                    for (int i = 0; i < cnt; ++i) {
                        const uint4 xv = reinterpret_cast<const uint4*>(sx + static_cast<size_t>(toks[i]) * H)[j];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        float ag0 = acc_g0[i], au0 = acc_u0[i];
                        float ag1 = acc_g1[i], au1 = acc_u1[i];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float2 xf = __bfloat1622float2(x2[c]);
                            const float2 g0f = __bfloat1622float2(g0_2[c]);
                            const float2 u0f = __bfloat1622float2(u0_2[c]);
                            ag0 = fmaf(xf.x, g0f.x, ag0); ag0 = fmaf(xf.y, g0f.y, ag0);
                            au0 = fmaf(xf.x, u0f.x, au0); au0 = fmaf(xf.y, u0f.y, au0);
                            if (has_r1) {
                                const float2 g1f = __bfloat1622float2(g1_2[c]);
                                const float2 u1f = __bfloat1622float2(u1_2[c]);
                                ag1 = fmaf(xf.x, g1f.x, ag1); ag1 = fmaf(xf.y, g1f.y, ag1);
                                au1 = fmaf(xf.x, u1f.x, au1); au1 = fmaf(xf.y, u1f.y, au1);
                            }
                        }
                        acc_g0[i] = ag0; acc_u0[i] = au0;
                        acc_g1[i] = ag1; acc_u1[i] = au1;
                    }
                }
                vec = true;
            }
        }
        if (!vec) {
            for (int j = lane; j < hidden; j += 32) {
                const float g0 = qwen4::to_f32(w_g0[j]), u0 = qwen4::to_f32(w_u0[j]);
                const float g1 = has_r1 ? qwen4::to_f32(w_g1[j]) : 0.0f;
                const float u1 = has_r1 ? qwen4::to_f32(w_u1[j]) : 0.0f;
                for (int i = 0; i < cnt; ++i) {
                    const float xv = qwen4::to_f32(sx[static_cast<size_t>(toks[i]) * H + j]);
                    acc_g0[i] = fmaf(xv, g0, acc_g0[i]);
                    acc_u0[i] = fmaf(xv, u0, acc_u0[i]);
                    if (has_r1) {
                        acc_g1[i] = fmaf(xv, g1, acc_g1[i]);
                        acc_u1[i] = fmaf(xv, u1, acc_u1[i]);
                    }
                }
            }
        }

        for (int i = 0; i < cnt; ++i) {
            const float g0 = qwen4::warp_reduce_sum(acc_g0[i]);
            const float u0 = qwen4::warp_reduce_sum(acc_u0[i]);
            const size_t base_out = (static_cast<size_t>(toks[i]) * active_slots + slots[i]) * I;
            if (lane == 0) {
                inter[base_out + row0] = qwen4::from_f32<T>(qwen4::silu_f32(g0) * u0);
            }
            if (has_r1) {
                const float g1 = qwen4::warp_reduce_sum(acc_g1[i]);
                const float u1 = qwen4::warp_reduce_sum(acc_u1[i]);
                if (lane == 0) {
                    inter[base_out + row1] = qwen4::from_f32<T>(qwen4::silu_f32(g1) * u1);
                }
            }
        }
    }
}

__host__ __device__ __forceinline__ size_t round_up_16(size_t b) {
    return (b + 15u) & ~static_cast<size_t>(15u);
}

// Zero-spill, high-occupancy BF16 verify gate_up + silu for V <= 4 (MTP K <= 3):
// 1 row/warp (4 rows/block), grid = ((inner+3)/4, max_u), zero SMEM, zero local arrays (STACK:0).
__global__ void verify_moe_gate_up_silu_v4_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_up,
    const __nv_bfloat16* __restrict__ shared_gate_up,
    const uint32_t* __restrict__ unique_e,
    const uint32_t* __restrict__ unique_mask,
    const uint8_t* __restrict__ unique_slot,
    const int32_t* __restrict__ num_unique,
    __nv_bfloat16* __restrict__ inter,
    int hidden,
    int inner,
    int top_k
) {
    const int u = blockIdx.y;
    if (u >= *num_unique) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= inner) return;

    const uint32_t e = unique_e[u];
    const uint32_t mask = unique_mask[u];
    if (mask == 0u) return;
    const size_t H = static_cast<size_t>(hidden);
    const size_t I = static_cast<size_t>(inner);
    const __nv_bfloat16* w_base = (e == UINT32_MAX)
        ? shared_gate_up
        : (gate_up + static_cast<size_t>(e) * (2 * I) * H);
    const uint4* wg8 = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * H);
    const uint4* wu8 = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(inner + row) * H);
    const int n8 = hidden >> 3;
    const int active_slots = top_k + 1;

    // Fast path for cnt == 1 (~85-90% of routed experts at V = 4): minimal registers, zero inner branches!
    if (__popc(mask) == 1) {
        const int t = __ffs(mask) - 1;
        const uint4* xt = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * H);
        float ag = 0.0f, au = 0.0f;
        #pragma unroll 4
        for (int j = lane; j < n8; j += 32) {
            const uint4 xv = __ldg(xt + j);
            const uint4 gv = mtp_ldg_evict_first_u4(wg8 + j);
            const uint4 uv = mtp_ldg_evict_first_u4(wu8 + j);
            const __nv_bfloat162* x2p = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float2 xf = __bfloat1622float2(x2p[c]);
                const float2 gf = __bfloat1622float2(g2[c]);
                const float2 uf = __bfloat1622float2(u2[c]);
                ag = fmaf(xf.x, gf.x, fmaf(xf.y, gf.y, ag));
                au = fmaf(xf.x, uf.x, fmaf(xf.y, uf.y, au));
            }
        }
        ag = qwen4::warp_reduce_sum(ag);
        au = qwen4::warp_reduce_sum(au);
        if (lane == 0) {
            const int st = static_cast<int>(unique_slot[u * MTP_MAX_V + t]);
            inter[(static_cast<size_t>(t * active_slots) + st) * I + row] =
                __float2bfloat16(qwen4::silu_f32(ag) * au);
        }
        return;
    }

    const bool m0 = (mask & 1u) != 0u;
    const bool m1 = (mask & 2u) != 0u;
    const bool m2 = (mask & 4u) != 0u;
    const bool m3 = (mask & 8u) != 0u;

    const uint4* x0 = m0 ? reinterpret_cast<const uint4*>(x) : nullptr;
    const uint4* x1 = m1 ? reinterpret_cast<const uint4*>(x + H) : nullptr;
    const uint4* x2 = m2 ? reinterpret_cast<const uint4*>(x + 2 * H) : nullptr;
    const uint4* x3 = m3 ? reinterpret_cast<const uint4*>(x + 3 * H) : nullptr;

    float ag0 = 0.0f, au0 = 0.0f;
    float ag1 = 0.0f, au1 = 0.0f;
    float ag2 = 0.0f, au2 = 0.0f;
    float ag3 = 0.0f, au3 = 0.0f;

    #pragma unroll 4
    for (int j = lane; j < n8; j += 32) {
        const uint4 gv = mtp_ldg_evict_first_u4(wg8 + j);
        const uint4 uv = mtp_ldg_evict_first_u4(wu8 + j);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        const float2 g0f = __bfloat1622float2(g2[0]), g1f = __bfloat1622float2(g2[1]);
        const float2 g2f = __bfloat1622float2(g2[2]), g3f = __bfloat1622float2(g2[3]);
        const float2 u0f = __bfloat1622float2(u2[0]), u1f = __bfloat1622float2(u2[1]);
        const float2 u2f = __bfloat1622float2(u2[2]), u3f = __bfloat1622float2(u2[3]);

        if (m0) {
            const uint4 xv = __ldg(x0 + j);
            const __nv_bfloat162* x2p = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 f0 = __bfloat1622float2(x2p[0]), f1 = __bfloat1622float2(x2p[1]);
            const float2 f2 = __bfloat1622float2(x2p[2]), f3 = __bfloat1622float2(x2p[3]);
            ag0 = fmaf(f0.x, g0f.x, fmaf(f0.y, g0f.y, fmaf(f1.x, g1f.x, fmaf(f1.y, g1f.y, ag0))));
            ag0 = fmaf(f2.x, g2f.x, fmaf(f2.y, g2f.y, fmaf(f3.x, g3f.x, fmaf(f3.y, g3f.y, ag0))));
            au0 = fmaf(f0.x, u0f.x, fmaf(f0.y, u0f.y, fmaf(f1.x, u1f.x, fmaf(f1.y, u1f.y, au0))));
            au0 = fmaf(f2.x, u2f.x, fmaf(f2.y, u2f.y, fmaf(f3.x, u3f.x, fmaf(f3.y, u3f.y, au0))));
        }
        if (m1) {
            const uint4 xv = __ldg(x1 + j);
            const __nv_bfloat162* x2p = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 f0 = __bfloat1622float2(x2p[0]), f1 = __bfloat1622float2(x2p[1]);
            const float2 f2 = __bfloat1622float2(x2p[2]), f3 = __bfloat1622float2(x2p[3]);
            ag1 = fmaf(f0.x, g0f.x, fmaf(f0.y, g0f.y, fmaf(f1.x, g1f.x, fmaf(f1.y, g1f.y, ag1))));
            ag1 = fmaf(f2.x, g2f.x, fmaf(f2.y, g2f.y, fmaf(f3.x, g3f.x, fmaf(f3.y, g3f.y, ag1))));
            au1 = fmaf(f0.x, u0f.x, fmaf(f0.y, u0f.y, fmaf(f1.x, u1f.x, fmaf(f1.y, u1f.y, au1))));
            au1 = fmaf(f2.x, u2f.x, fmaf(f2.y, u2f.y, fmaf(f3.x, u3f.x, fmaf(f3.y, u3f.y, au1))));
        }
        if (m2) {
            const uint4 xv = __ldg(x2 + j);
            const __nv_bfloat162* x2p = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 f0 = __bfloat1622float2(x2p[0]), f1 = __bfloat1622float2(x2p[1]);
            const float2 f2 = __bfloat1622float2(x2p[2]), f3 = __bfloat1622float2(x2p[3]);
            ag2 = fmaf(f0.x, g0f.x, fmaf(f0.y, g0f.y, fmaf(f1.x, g1f.x, fmaf(f1.y, g1f.y, ag2))));
            ag2 = fmaf(f2.x, g2f.x, fmaf(f2.y, g2f.y, fmaf(f3.x, g3f.x, fmaf(f3.y, g3f.y, ag2))));
            au2 = fmaf(f0.x, u0f.x, fmaf(f0.y, u0f.y, fmaf(f1.x, u1f.x, fmaf(f1.y, u1f.y, au2))));
            au2 = fmaf(f2.x, u2f.x, fmaf(f2.y, u2f.y, fmaf(f3.x, u3f.x, fmaf(f3.y, u3f.y, au2))));
        }
        if (m3) {
            const uint4 xv = __ldg(x3 + j);
            const __nv_bfloat162* x2p = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 f0 = __bfloat1622float2(x2p[0]), f1 = __bfloat1622float2(x2p[1]);
            const float2 f2 = __bfloat1622float2(x2p[2]), f3 = __bfloat1622float2(x2p[3]);
            ag3 = fmaf(f0.x, g0f.x, fmaf(f0.y, g0f.y, fmaf(f1.x, g1f.x, fmaf(f1.y, g1f.y, ag3))));
            ag3 = fmaf(f2.x, g2f.x, fmaf(f2.y, g2f.y, fmaf(f3.x, g3f.x, fmaf(f3.y, g3f.y, ag3))));
            au3 = fmaf(f0.x, u0f.x, fmaf(f0.y, u0f.y, fmaf(f1.x, u1f.x, fmaf(f1.y, u1f.y, au3))));
            au3 = fmaf(f2.x, u2f.x, fmaf(f2.y, u2f.y, fmaf(f3.x, u3f.x, fmaf(f3.y, u3f.y, au3))));
        }
    }
    if (m0) {
        ag0 = qwen4::warp_reduce_sum(ag0);
        au0 = qwen4::warp_reduce_sum(au0);
        if (lane == 0) {
            const int s0 = static_cast<int>(unique_slot[u * MTP_MAX_V + 0]);
            inter[static_cast<size_t>(s0) * I + row] = __float2bfloat16(qwen4::silu_f32(ag0) * au0);
        }
    }
    if (m1) {
        ag1 = qwen4::warp_reduce_sum(ag1);
        au1 = qwen4::warp_reduce_sum(au1);
        if (lane == 0) {
            const int s1 = static_cast<int>(unique_slot[u * MTP_MAX_V + 1]);
            inter[(static_cast<size_t>(active_slots) + s1) * I + row] = __float2bfloat16(qwen4::silu_f32(ag1) * au1);
        }
    }
    if (m2) {
        ag2 = qwen4::warp_reduce_sum(ag2);
        au2 = qwen4::warp_reduce_sum(au2);
        if (lane == 0) {
            const int s2 = static_cast<int>(unique_slot[u * MTP_MAX_V + 2]);
            inter[(static_cast<size_t>(2 * active_slots) + s2) * I + row] = __float2bfloat16(qwen4::silu_f32(ag2) * au2);
        }
    }
    if (m3) {
        ag3 = qwen4::warp_reduce_sum(ag3);
        au3 = qwen4::warp_reduce_sum(au3);
        if (lane == 0) {
            const int s3 = static_cast<int>(unique_slot[u * MTP_MAX_V + 3]);
            inter[(static_cast<size_t>(3 * active_slots) + s3) * I + row] = __float2bfloat16(qwen4::silu_f32(ag3) * au3);
        }
    }
}

// Zero-spill, high-occupancy BF16 verify down + reduce for V <= 4 (MTP K <= 3):
// 2 rows/block x 64 threads/row (1024 blocks = 4096 warps = 31 warps/SM on H200),
// zero dynamic SMEM (inter is 36 KB and stays L2 resident), pure scalar tot0..tot3 (STACK:0).
__global__ void verify_moe_down_reduce_v4_bf16_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const __nv_bfloat16* __restrict__ down,
    const __nv_bfloat16* __restrict__ shared_down,
    const float* __restrict__ top_w,
    const float* __restrict__ shared_w,
    const uint32_t* __restrict__ unique_e,
    const uint32_t* __restrict__ unique_mask,
    const uint8_t* __restrict__ unique_slot,
    const int32_t* __restrict__ num_unique,
    __nv_bfloat16* __restrict__ out,
    int hidden,
    int inner,
    int top_k,
    int v_tokens
) {
    __shared__ uint32_t s_ue[64];
    __shared__ uint32_t s_um[64];
    __shared__ uint8_t s_us[64 * 4];
    __shared__ float s_w[4 * 33];
    __shared__ float s_red[2][2][4];

    const int tid = threadIdx.x;
    const int active_slots = top_k + 1;
    const int nu = *num_unique;

    const int total_w = v_tokens * active_slots;
    for (int idx = tid; idx < total_w; idx += blockDim.x) {
        const int t = idx / active_slots;
        const int slot = idx - t * active_slots;
        s_w[idx] = (slot < top_k) ? top_w[t * top_k + slot] : shared_w[t];
    }
    for (int u = tid; u < nu; u += blockDim.x) {
        s_ue[u] = unique_e[u];
        s_um[u] = unique_mask[u];
        s_us[u * 4 + 0] = unique_slot[u * MTP_MAX_V + 0];
        s_us[u * 4 + 1] = unique_slot[u * MTP_MAX_V + 1];
        s_us[u * 4 + 2] = unique_slot[u * MTP_MAX_V + 2];
        s_us[u * 4 + 3] = unique_slot[u * MTP_MAX_V + 3];
    }
    __syncthreads();

    const int row_in_blk = tid >> 6;
    const int lane64 = tid & 63;
    const int half_w = lane64 >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 2 + row_in_blk;
    const size_t H = static_cast<size_t>(hidden);
    const size_t I = static_cast<size_t>(inner);
    const int n8 = inner >> 3;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

    if (row < hidden) {
        if (n8 == 64 && nu > 0) {
            // Software-pipelined cross-expert prefetch (`u + 1`) + L2::evict_first streaming weight loads.
            const uint32_t e0 = s_ue[0];
            const __nv_bfloat16* w0_row = (e0 == UINT32_MAX)
                ? (shared_down + static_cast<size_t>(row) * I)
                : (down + (static_cast<size_t>(e0) * H + static_cast<size_t>(row)) * I);
            uint4 w_next = mtp_ldg_evict_first_u4(reinterpret_cast<const uint4*>(w0_row) + lane64);

            for (int u = 0; u < nu; ++u) {
                const uint4 wraw = w_next;
                if (u + 1 < nu) {
                    const uint32_t en = s_ue[u + 1];
                    const __nv_bfloat16* wn_row = (en == UINT32_MAX)
                        ? (shared_down + static_cast<size_t>(row) * I)
                        : (down + (static_cast<size_t>(en) * H + static_cast<size_t>(row)) * I);
                    w_next = mtp_ldg_evict_first_u4(reinterpret_cast<const uint4*>(wn_row) + lane64);
                }
                const uint32_t mask = s_um[u];
                if (mask == 0u) continue;
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                const float2 w0f = __bfloat1622float2(w2[0]), w1f = __bfloat1622float2(w2[1]);
                const float2 w2f = __bfloat1622float2(w2[2]), w3f = __bfloat1622float2(w2[3]);

                if (mask & 1u) {
                    const int s0 = static_cast<int>(s_us[u * 4 + 0]);
                    const uint4 ir = __ldg(reinterpret_cast<const uint4*>(inter + static_cast<size_t>(s0) * I) + lane64);
                    const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&ir);
                    const float2 f0 = __bfloat1622float2(i2[0]), f1 = __bfloat1622float2(i2[1]);
                    const float2 f2 = __bfloat1622float2(i2[2]), f3 = __bfloat1622float2(i2[3]);
                    float a = fmaf(f0.x, w0f.x, fmaf(f0.y, w0f.y, fmaf(f1.x, w1f.x, fmaf(f1.y, w1f.y, 0.0f))));
                    a = fmaf(f2.x, w2f.x, fmaf(f2.y, w2f.y, fmaf(f3.x, w3f.x, fmaf(f3.y, w3f.y, a))));
                    tot0 = fmaf(s_w[s0], a, tot0);
                }
                if (mask & 2u) {
                    const int s1 = static_cast<int>(s_us[u * 4 + 1]);
                    const uint4 ir = __ldg(reinterpret_cast<const uint4*>(inter + static_cast<size_t>(active_slots + s1) * I) + lane64);
                    const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&ir);
                    const float2 f0 = __bfloat1622float2(i2[0]), f1 = __bfloat1622float2(i2[1]);
                    const float2 f2 = __bfloat1622float2(i2[2]), f3 = __bfloat1622float2(i2[3]);
                    float a = fmaf(f0.x, w0f.x, fmaf(f0.y, w0f.y, fmaf(f1.x, w1f.x, fmaf(f1.y, w1f.y, 0.0f))));
                    a = fmaf(f2.x, w2f.x, fmaf(f2.y, w2f.y, fmaf(f3.x, w3f.x, fmaf(f3.y, w3f.y, a))));
                    tot1 = fmaf(s_w[active_slots + s1], a, tot1);
                }
                if (mask & 4u) {
                    const int s2 = static_cast<int>(s_us[u * 4 + 2]);
                    const uint4 ir = __ldg(reinterpret_cast<const uint4*>(inter + static_cast<size_t>(2 * active_slots + s2) * I) + lane64);
                    const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&ir);
                    const float2 f0 = __bfloat1622float2(i2[0]), f1 = __bfloat1622float2(i2[1]);
                    const float2 f2 = __bfloat1622float2(i2[2]), f3 = __bfloat1622float2(i2[3]);
                    float a = fmaf(f0.x, w0f.x, fmaf(f0.y, w0f.y, fmaf(f1.x, w1f.x, fmaf(f1.y, w1f.y, 0.0f))));
                    a = fmaf(f2.x, w2f.x, fmaf(f2.y, w2f.y, fmaf(f3.x, w3f.x, fmaf(f3.y, w3f.y, a))));
                    tot2 = fmaf(s_w[2 * active_slots + s2], a, tot2);
                }
                if (mask & 8u) {
                    const int s3 = static_cast<int>(s_us[u * 4 + 3]);
                    const uint4 ir = __ldg(reinterpret_cast<const uint4*>(inter + static_cast<size_t>(3 * active_slots + s3) * I) + lane64);
                    const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&ir);
                    const float2 f0 = __bfloat1622float2(i2[0]), f1 = __bfloat1622float2(i2[1]);
                    const float2 f2 = __bfloat1622float2(i2[2]), f3 = __bfloat1622float2(i2[3]);
                    float a = fmaf(f0.x, w0f.x, fmaf(f0.y, w0f.y, fmaf(f1.x, w1f.x, fmaf(f1.y, w1f.y, 0.0f))));
                    a = fmaf(f2.x, w2f.x, fmaf(f2.y, w2f.y, fmaf(f3.x, w3f.x, fmaf(f3.y, w3f.y, a))));
                    tot3 = fmaf(s_w[3 * active_slots + s3], a, tot3);
                }
            }
        } else {
            for (int u = 0; u < nu; ++u) {
                const uint32_t e = s_ue[u];
                const uint32_t mask = s_um[u];
                const __nv_bfloat16* w_row = (e == UINT32_MAX)
                    ? (shared_down + static_cast<size_t>(row) * I)
                    : (down + (static_cast<size_t>(e) * H + static_cast<size_t>(row)) * I);
                const uint4* wv8 = reinterpret_cast<const uint4*>(w_row);

                const bool m0 = (mask & 1u) != 0u;
                const bool m1 = (mask & 2u) != 0u;
                const bool m2 = (mask & 4u) != 0u;
                const bool m3 = (mask & 8u) != 0u;

                const int s0 = m0 ? static_cast<int>(s_us[u * 4 + 0]) : 0;
                const int s1 = m1 ? static_cast<int>(s_us[u * 4 + 1]) : 0;
                const int s2 = m2 ? static_cast<int>(s_us[u * 4 + 2]) : 0;
                const int s3 = m3 ? static_cast<int>(s_us[u * 4 + 3]) : 0;

                const uint4* iv0 = m0 ? reinterpret_cast<const uint4*>(inter + static_cast<size_t>(s0) * I) : nullptr;
                const uint4* iv1 = m1 ? reinterpret_cast<const uint4*>(inter + static_cast<size_t>(active_slots + s1) * I) : nullptr;
                const uint4* iv2 = m2 ? reinterpret_cast<const uint4*>(inter + static_cast<size_t>(2 * active_slots + s2) * I) : nullptr;
                const uint4* iv3 = m3 ? reinterpret_cast<const uint4*>(inter + static_cast<size_t>(3 * active_slots + s3) * I) : nullptr;

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int i = lane64; i < n8; i += 64) {
                    const uint4 wraw = mtp_ldg_evict_first_u4(wv8 + i);
                    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                    const float2 w0f = __bfloat1622float2(w2[0]), w1f = __bfloat1622float2(w2[1]);
                    const float2 w2f = __bfloat1622float2(w2[2]), w3f = __bfloat1622float2(w2[3]);

                    if (m0) {
                        const uint4 ir = __ldg(iv0 + i);
                        const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&ir);
                        const float2 f0 = __bfloat1622float2(i2[0]), f1 = __bfloat1622float2(i2[1]);
                        const float2 f2 = __bfloat1622float2(i2[2]), f3 = __bfloat1622float2(i2[3]);
                        a0 = fmaf(f0.x, w0f.x, fmaf(f0.y, w0f.y, fmaf(f1.x, w1f.x, fmaf(f1.y, w1f.y, a0))));
                        a0 = fmaf(f2.x, w2f.x, fmaf(f2.y, w2f.y, fmaf(f3.x, w3f.x, fmaf(f3.y, w3f.y, a0))));
                    }
                    if (m1) {
                        const uint4 ir = __ldg(iv1 + i);
                        const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&ir);
                        const float2 f0 = __bfloat1622float2(i2[0]), f1 = __bfloat1622float2(i2[1]);
                        const float2 f2 = __bfloat1622float2(i2[2]), f3 = __bfloat1622float2(i2[3]);
                        a1 = fmaf(f0.x, w0f.x, fmaf(f0.y, w0f.y, fmaf(f1.x, w1f.x, fmaf(f1.y, w1f.y, a1))));
                        a1 = fmaf(f2.x, w2f.x, fmaf(f2.y, w2f.y, fmaf(f3.x, w3f.x, fmaf(f3.y, w3f.y, a1))));
                    }
                    if (m2) {
                        const uint4 ir = __ldg(iv2 + i);
                        const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&ir);
                        const float2 f0 = __bfloat1622float2(i2[0]), f1 = __bfloat1622float2(i2[1]);
                        const float2 f2 = __bfloat1622float2(i2[2]), f3 = __bfloat1622float2(i2[3]);
                        a2 = fmaf(f0.x, w0f.x, fmaf(f0.y, w0f.y, fmaf(f1.x, w1f.x, fmaf(f1.y, w1f.y, a2))));
                        a2 = fmaf(f2.x, w2f.x, fmaf(f2.y, w2f.y, fmaf(f3.x, w3f.x, fmaf(f3.y, w3f.y, a2))));
                    }
                    if (m3) {
                        const uint4 ir = __ldg(iv3 + i);
                        const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&ir);
                        const float2 f0 = __bfloat1622float2(i2[0]), f1 = __bfloat1622float2(i2[1]);
                        const float2 f2 = __bfloat1622float2(i2[2]), f3 = __bfloat1622float2(i2[3]);
                        a3 = fmaf(f0.x, w0f.x, fmaf(f0.y, w0f.y, fmaf(f1.x, w1f.x, fmaf(f1.y, w1f.y, a3))));
                        a3 = fmaf(f2.x, w2f.x, fmaf(f2.y, w2f.y, fmaf(f3.x, w3f.x, fmaf(f3.y, w3f.y, a3))));
                    }
                }
                if (m0) tot0 = fmaf(s_w[s0], a0, tot0);
                if (m1) tot1 = fmaf(s_w[active_slots + s1], a1, tot1);
                if (m2) tot2 = fmaf(s_w[2 * active_slots + s2], a2, tot2);
                if (m3) tot3 = fmaf(s_w[3 * active_slots + s3], a3, tot3);
            }
        }
    }

    tot0 = qwen4::warp_reduce_sum(tot0);
    if (v_tokens > 1) tot1 = qwen4::warp_reduce_sum(tot1);
    if (v_tokens > 2) tot2 = qwen4::warp_reduce_sum(tot2);
    if (v_tokens > 3) tot3 = qwen4::warp_reduce_sum(tot3);

    if (lane == 0) {
        s_red[row_in_blk][half_w][0] = tot0;
        s_red[row_in_blk][half_w][1] = tot1;
        s_red[row_in_blk][half_w][2] = tot2;
        s_red[row_in_blk][half_w][3] = tot3;
    }
    __syncthreads();

    if (row < hidden && lane64 == 0) {
        out[row] = __float2bfloat16(s_red[row_in_blk][0][0] + s_red[row_in_blk][1][0]);
        if (v_tokens > 1) out[H + row] = __float2bfloat16(s_red[row_in_blk][0][1] + s_red[row_in_blk][1][1]);
        if (v_tokens > 2) out[2 * H + row] = __float2bfloat16(s_red[row_in_blk][0][2] + s_red[row_in_blk][1][2]);
        if (v_tokens > 3) out[3 * H + row] = __float2bfloat16(s_red[row_in_blk][0][3] + s_red[row_in_blk][1][3]);
    }
}

// Zero-SMEM, zero-spill (STACK:0) BF16 verify gate_up + silu for B = 5..8:
// Eliminates the 32 KB SMEM + 528-block cap fallback in `verify_moe_gate_up_silu_v_kernel`,
// with fast cnt==1 and cnt==2 paths and pure scalar registers ag0..ag7 / au0..au7 for cnt>=3.
__global__ void verify_moe_gate_up_silu_v8_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_up,
    const __nv_bfloat16* __restrict__ shared_gate_up,
    const uint32_t* __restrict__ unique_e,
    const uint32_t* __restrict__ unique_mask,
    const uint8_t* __restrict__ unique_slot,
    const int32_t* __restrict__ num_unique,
    __nv_bfloat16* __restrict__ inter,
    int hidden,
    int inner,
    int top_k
) {
    const int u = blockIdx.y;
    if (u >= *num_unique) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= inner) return;

    const uint32_t e = unique_e[u];
    const uint32_t mask = unique_mask[u];
    if (mask == 0u) return;

    const size_t H = static_cast<size_t>(hidden);
    const size_t I = static_cast<size_t>(inner);
    const __nv_bfloat16* w_base = (e == UINT32_MAX)
        ? shared_gate_up
        : (gate_up + static_cast<size_t>(e) * (2 * I) * H);
    const uint4* wg8 = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * H);
    const uint4* wu8 = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(inner + row) * H);
    const int n8 = hidden >> 3;
    const int active_slots = top_k + 1;

    const int cnt = __popc(mask);
    if (cnt == 1) {
        const int t0 = __ffs(mask) - 1;
        const uint4* xt0 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t0) * H);
        float ag = 0.0f, au = 0.0f;
        #pragma unroll 4
        for (int j = lane; j < n8; j += 32) {
            const uint4 xv = __ldg(xt0 + j);
            const uint4 gv = mtp_ldg_evict_first_u4(wg8 + j);
            const uint4 uv = mtp_ldg_evict_first_u4(wu8 + j);
            const __nv_bfloat162* x2p = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float2 xf = __bfloat1622float2(x2p[c]);
                const float2 gf = __bfloat1622float2(g2[c]);
                const float2 uf = __bfloat1622float2(u2[c]);
                ag = fmaf(xf.x, gf.x, fmaf(xf.y, gf.y, ag));
                au = fmaf(xf.x, uf.x, fmaf(xf.y, uf.y, au));
            }
        }
        ag = qwen4::warp_reduce_sum(ag);
        au = qwen4::warp_reduce_sum(au);
        if (lane == 0) {
            const int s0 = static_cast<int>(unique_slot[u * MTP_MAX_V + t0]);
            inter[(static_cast<size_t>(t0 * active_slots) + s0) * I + row] =
                __float2bfloat16(qwen4::silu_f32(ag) * au);
        }
        return;
    }

    if (cnt == 2) {
        const int t0 = __ffs(mask) - 1;
        const int t1 = __ffs(mask & (mask - 1u)) - 1;
        const uint4* xt0 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t0) * H);
        const uint4* xt1 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t1) * H);
        float ag0 = 0.0f, au0 = 0.0f;
        float ag1 = 0.0f, au1 = 0.0f;
        #pragma unroll 4
        for (int j = lane; j < n8; j += 32) {
            const uint4 gv = mtp_ldg_evict_first_u4(wg8 + j);
            const uint4 uv = mtp_ldg_evict_first_u4(wu8 + j);
            const uint4 x0v = __ldg(xt0 + j);
            const uint4 x1v = __ldg(xt1 + j);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
            const __nv_bfloat162* x0p = reinterpret_cast<const __nv_bfloat162*>(&x0v);
            const __nv_bfloat162* x1p = reinterpret_cast<const __nv_bfloat162*>(&x1v);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float2 gf = __bfloat1622float2(g2[c]);
                const float2 uf = __bfloat1622float2(u2[c]);
                const float2 f0 = __bfloat1622float2(x0p[c]);
                const float2 f1 = __bfloat1622float2(x1p[c]);
                ag0 = fmaf(f0.x, gf.x, fmaf(f0.y, gf.y, ag0));
                au0 = fmaf(f0.x, uf.x, fmaf(f0.y, uf.y, au0));
                ag1 = fmaf(f1.x, gf.x, fmaf(f1.y, gf.y, ag1));
                au1 = fmaf(f1.x, uf.x, fmaf(f1.y, uf.y, au1));
            }
        }
        ag0 = qwen4::warp_reduce_sum(ag0); au0 = qwen4::warp_reduce_sum(au0);
        ag1 = qwen4::warp_reduce_sum(ag1); au1 = qwen4::warp_reduce_sum(au1);
        if (lane == 0) {
            const int s0 = static_cast<int>(unique_slot[u * MTP_MAX_V + t0]);
            const int s1 = static_cast<int>(unique_slot[u * MTP_MAX_V + t1]);
            inter[(static_cast<size_t>(t0 * active_slots) + s0) * I + row] = __float2bfloat16(qwen4::silu_f32(ag0) * au0);
            inter[(static_cast<size_t>(t1 * active_slots) + s1) * I + row] = __float2bfloat16(qwen4::silu_f32(ag1) * au1);
        }
        return;
    }

    const bool m0 = (mask & 1u) != 0u, m1 = (mask & 2u) != 0u;
    const bool m2 = (mask & 4u) != 0u, m3 = (mask & 8u) != 0u;
    const bool m4 = (mask & 16u) != 0u, m5 = (mask & 32u) != 0u;
    const bool m6 = (mask & 64u) != 0u, m7 = (mask & 128u) != 0u;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
    float ag4 = 0.0f, au4 = 0.0f, ag5 = 0.0f, au5 = 0.0f;
    float ag6 = 0.0f, au6 = 0.0f, ag7 = 0.0f, au7 = 0.0f;

    #define QWEN4_V8_GU_STEP(MFLAG, TIDX, AG, AU)                                              \
        if (MFLAG) {                                                                           \
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (TIDX) * H) + j);        \
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);           \
            const float2 f0 = __bfloat1622float2(xp[0]), f1 = __bfloat1622float2(xp[1]);       \
            const float2 f2 = __bfloat1622float2(xp[2]), f3 = __bfloat1622float2(xp[3]);       \
            AG = fmaf(f0.x, g0f.x, fmaf(f0.y, g0f.y, fmaf(f1.x, g1f.x, fmaf(f1.y, g1f.y, AG)))); \
            AG = fmaf(f2.x, g2f.x, fmaf(f2.y, g2f.y, fmaf(f3.x, g3f.x, fmaf(f3.y, g3f.y, AG)))); \
            AU = fmaf(f0.x, u0f.x, fmaf(f0.y, u0f.y, fmaf(f1.x, u1f.x, fmaf(f1.y, u1f.y, AU)))); \
            AU = fmaf(f2.x, u2f.x, fmaf(f2.y, u2f.y, fmaf(f3.x, u3f.x, fmaf(f3.y, u3f.y, AU)))); \
        }

    #pragma unroll 2
    for (int j = lane; j < n8; j += 32) {
        const uint4 gv = mtp_ldg_evict_first_u4(wg8 + j);
        const uint4 uv = mtp_ldg_evict_first_u4(wu8 + j);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        const float2 g0f = __bfloat1622float2(g2[0]), g1f = __bfloat1622float2(g2[1]);
        const float2 g2f = __bfloat1622float2(g2[2]), g3f = __bfloat1622float2(g2[3]);
        const float2 u0f = __bfloat1622float2(u2[0]), u1f = __bfloat1622float2(u2[1]);
        const float2 u2f = __bfloat1622float2(u2[2]), u3f = __bfloat1622float2(u2[3]);
        QWEN4_V8_GU_STEP(m0, 0, ag0, au0);
        QWEN4_V8_GU_STEP(m1, 1, ag1, au1);
        QWEN4_V8_GU_STEP(m2, 2, ag2, au2);
        QWEN4_V8_GU_STEP(m3, 3, ag3, au3);
        QWEN4_V8_GU_STEP(m4, 4, ag4, au4);
        QWEN4_V8_GU_STEP(m5, 5, ag5, au5);
        QWEN4_V8_GU_STEP(m6, 6, ag6, au6);
        QWEN4_V8_GU_STEP(m7, 7, ag7, au7);
    }
    #undef QWEN4_V8_GU_STEP

    #define QWEN4_V8_GU_STORE(MFLAG, TIDX, AG, AU)                                              \
        if (MFLAG) {                                                                            \
            AG = qwen4::warp_reduce_sum(AG);                                                    \
            AU = qwen4::warp_reduce_sum(AU);                                                    \
            if (lane == 0) {                                                                    \
                const int st = static_cast<int>(unique_slot[u * MTP_MAX_V + (TIDX)]);           \
                inter[(static_cast<size_t>((TIDX) * active_slots) + st) * I + row] =            \
                    __float2bfloat16(qwen4::silu_f32(AG) * AU);                                 \
            }                                                                                   \
        }

    QWEN4_V8_GU_STORE(m0, 0, ag0, au0);
    QWEN4_V8_GU_STORE(m1, 1, ag1, au1);
    QWEN4_V8_GU_STORE(m2, 2, ag2, au2);
    QWEN4_V8_GU_STORE(m3, 3, ag3, au3);
    QWEN4_V8_GU_STORE(m4, 4, ag4, au4);
    QWEN4_V8_GU_STORE(m5, 5, ag5, au5);
    QWEN4_V8_GU_STORE(m6, 6, ag6, au6);
    QWEN4_V8_GU_STORE(m7, 7, ag7, au7);
    #undef QWEN4_V8_GU_STORE
}

// Zero-SMEM, zero-spill (STACK:0) L2-resident Hopper BF16 MoE down-reduce for B = 5..8:
// Pure scalar registers tot0..tot7 (fixes the -16% plan_8 register-spill cliff!),
// L2::evict_first streaming weight loads, and software-pipelined cross-expert prefetch at inner=512 (n8=64).
__global__ void verify_moe_down_reduce_v8_bf16_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const __nv_bfloat16* __restrict__ down,
    const __nv_bfloat16* __restrict__ shared_down,
    const float* __restrict__ top_w,
    const float* __restrict__ shared_w,
    const uint32_t* __restrict__ unique_e,
    const uint32_t* __restrict__ unique_mask,
    const uint8_t* __restrict__ unique_slot,
    const int32_t* __restrict__ num_unique,
    __nv_bfloat16* __restrict__ out,
    int hidden,
    int inner,
    int top_k,
    int v_tokens
) {
    __shared__ uint32_t s_ue[128];
    __shared__ uint32_t s_um[128];
    __shared__ uint8_t s_us[128 * 8];
    __shared__ float s_w[8 * 33];
    __shared__ float s_red[2][2][8];

    const int tid = threadIdx.x;
    const int active_slots = top_k + 1;
    const int nu = *num_unique;

    const int total_w = v_tokens * active_slots;
    for (int idx = tid; idx < total_w; idx += blockDim.x) {
        const int t = idx / active_slots;
        const int slot = idx - t * active_slots;
        s_w[idx] = (slot < top_k) ? top_w[t * top_k + slot] : shared_w[t];
    }
    for (int u = tid; u < nu; u += blockDim.x) {
        s_ue[u] = unique_e[u];
        s_um[u] = unique_mask[u];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            s_us[u * 8 + t] = unique_slot[u * MTP_MAX_V + t];
        }
    }
    __syncthreads();

    const int row_in_blk = tid >> 6;
    const int lane64 = tid & 63;
    const int half_w = lane64 >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 2 + row_in_blk;
    const size_t H = static_cast<size_t>(hidden);
    const size_t I = static_cast<size_t>(inner);
    const int n8 = inner >> 3;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    float tot4 = 0.0f, tot5 = 0.0f, tot6 = 0.0f, tot7 = 0.0f;

    if (row < hidden) {
        if (n8 == 64 && nu > 0) {
            // Fast Qwen4 path (inner=512 -> 1 uint4/thread/expert): 1 temp float `a`, zero local arrays,
            // cross-expert u+1 software-pipelined __ldcs weight prefetch!
            const uint32_t e0 = s_ue[0];
            const __nv_bfloat16* w0_row = (e0 == UINT32_MAX)
                ? (shared_down + static_cast<size_t>(row) * I)
                : (down + (static_cast<size_t>(e0) * H + static_cast<size_t>(row)) * I);
            uint4 w_next = mtp_ldg_evict_first_u4(reinterpret_cast<const uint4*>(w0_row) + lane64);

            #define QWEN4_V8_DN64_STEP(BIT, TIDX, TOT)                                              \
                if (mask & (BIT)) {                                                                 \
                    const int sl = static_cast<int>(s_us[u * 8 + (TIDX)]);                          \
                    const uint4 ir = __ldg(reinterpret_cast<const uint4*>(                          \
                        inter + static_cast<size_t>((TIDX) * active_slots + sl) * I) + lane64);     \
                    const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&ir);        \
                    const float2 f0 = __bfloat1622float2(i2[0]), f1 = __bfloat1622float2(i2[1]);    \
                    const float2 f2 = __bfloat1622float2(i2[2]), f3 = __bfloat1622float2(i2[3]);    \
                    float a = fmaf(f0.x, w0f.x, fmaf(f0.y, w0f.y, fmaf(f1.x, w1f.x, fmaf(f1.y, w1f.y, 0.0f)))); \
                    a = fmaf(f2.x, w2f.x, fmaf(f2.y, w2f.y, fmaf(f3.x, w3f.x, fmaf(f3.y, w3f.y, a))));          \
                    TOT = fmaf(s_w[(TIDX) * active_slots + sl], a, TOT);                            \
                }

            for (int u = 0; u < nu; ++u) {
                const uint4 wraw = w_next;
                if (u + 1 < nu) {
                    const uint32_t en = s_ue[u + 1];
                    const __nv_bfloat16* wn_row = (en == UINT32_MAX)
                        ? (shared_down + static_cast<size_t>(row) * I)
                        : (down + (static_cast<size_t>(en) * H + static_cast<size_t>(row)) * I);
                    w_next = mtp_ldg_evict_first_u4(reinterpret_cast<const uint4*>(wn_row) + lane64);
                }
                const uint32_t mask = s_um[u];
                if (mask == 0u) continue;
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                const float2 w0f = __bfloat1622float2(w2[0]), w1f = __bfloat1622float2(w2[1]);
                const float2 w2f = __bfloat1622float2(w2[2]), w3f = __bfloat1622float2(w2[3]);
                QWEN4_V8_DN64_STEP(1u, 0, tot0);
                QWEN4_V8_DN64_STEP(2u, 1, tot1);
                QWEN4_V8_DN64_STEP(4u, 2, tot2);
                QWEN4_V8_DN64_STEP(8u, 3, tot3);
                QWEN4_V8_DN64_STEP(16u, 4, tot4);
                QWEN4_V8_DN64_STEP(32u, 5, tot5);
                QWEN4_V8_DN64_STEP(64u, 6, tot6);
                QWEN4_V8_DN64_STEP(128u, 7, tot7);
            }
            #undef QWEN4_V8_DN64_STEP
        } else {
            // General n8 != 64 path (still pure scalar registers a0..a7 / tot0..tot7, STACK:0).
            #define QWEN4_V8_DN_ACC(MFLAG, TIDX, SL, ACC)                                           \
                if (MFLAG) {                                                                        \
                    const uint4 ir = __ldg(reinterpret_cast<const uint4*>(                          \
                        inter + static_cast<size_t>((TIDX) * active_slots + (SL)) * I) + i);        \
                    const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&ir);        \
                    const float2 f0 = __bfloat1622float2(i2[0]), f1 = __bfloat1622float2(i2[1]);    \
                    const float2 f2 = __bfloat1622float2(i2[2]), f3 = __bfloat1622float2(i2[3]);    \
                    ACC = fmaf(f0.x, w0f.x, fmaf(f0.y, w0f.y, fmaf(f1.x, w1f.x, fmaf(f1.y, w1f.y, ACC)))); \
                    ACC = fmaf(f2.x, w2f.x, fmaf(f2.y, w2f.y, fmaf(f3.x, w3f.x, fmaf(f3.y, w3f.y, ACC)))); \
                }

            for (int u = 0; u < nu; ++u) {
                const uint32_t e = s_ue[u];
                const uint32_t mask = s_um[u];
                if (mask == 0u) continue;
                const __nv_bfloat16* w_row = (e == UINT32_MAX)
                    ? (shared_down + static_cast<size_t>(row) * I)
                    : (down + (static_cast<size_t>(e) * H + static_cast<size_t>(row)) * I);
                const uint4* wv8 = reinterpret_cast<const uint4*>(w_row);

                const bool m0 = (mask & 1u) != 0u, m1 = (mask & 2u) != 0u;
                const bool m2 = (mask & 4u) != 0u, m3 = (mask & 8u) != 0u;
                const bool m4 = (mask & 16u) != 0u, m5 = (mask & 32u) != 0u;
                const bool m6 = (mask & 64u) != 0u, m7 = (mask & 128u) != 0u;

                const int s0 = m0 ? static_cast<int>(s_us[u * 8 + 0]) : 0;
                const int s1 = m1 ? static_cast<int>(s_us[u * 8 + 1]) : 0;
                const int s2 = m2 ? static_cast<int>(s_us[u * 8 + 2]) : 0;
                const int s3 = m3 ? static_cast<int>(s_us[u * 8 + 3]) : 0;
                const int s4 = m4 ? static_cast<int>(s_us[u * 8 + 4]) : 0;
                const int s5 = m5 ? static_cast<int>(s_us[u * 8 + 5]) : 0;
                const int s6 = m6 ? static_cast<int>(s_us[u * 8 + 6]) : 0;
                const int s7 = m7 ? static_cast<int>(s_us[u * 8 + 7]) : 0;

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                for (int i = lane64; i < n8; i += 64) {
                    const uint4 wraw = mtp_ldg_evict_first_u4(wv8 + i);
                    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                    const float2 w0f = __bfloat1622float2(w2[0]), w1f = __bfloat1622float2(w2[1]);
                    const float2 w2f = __bfloat1622float2(w2[2]), w3f = __bfloat1622float2(w2[3]);
                    QWEN4_V8_DN_ACC(m0, 0, s0, a0);
                    QWEN4_V8_DN_ACC(m1, 1, s1, a1);
                    QWEN4_V8_DN_ACC(m2, 2, s2, a2);
                    QWEN4_V8_DN_ACC(m3, 3, s3, a3);
                    QWEN4_V8_DN_ACC(m4, 4, s4, a4);
                    QWEN4_V8_DN_ACC(m5, 5, s5, a5);
                    QWEN4_V8_DN_ACC(m6, 6, s6, a6);
                    QWEN4_V8_DN_ACC(m7, 7, s7, a7);
                }
                if (m0) tot0 = fmaf(s_w[0 * active_slots + s0], a0, tot0);
                if (m1) tot1 = fmaf(s_w[1 * active_slots + s1], a1, tot1);
                if (m2) tot2 = fmaf(s_w[2 * active_slots + s2], a2, tot2);
                if (m3) tot3 = fmaf(s_w[3 * active_slots + s3], a3, tot3);
                if (m4) tot4 = fmaf(s_w[4 * active_slots + s4], a4, tot4);
                if (m5) tot5 = fmaf(s_w[5 * active_slots + s5], a5, tot5);
                if (m6) tot6 = fmaf(s_w[6 * active_slots + s6], a6, tot6);
                if (m7) tot7 = fmaf(s_w[7 * active_slots + s7], a7, tot7);
            }
            #undef QWEN4_V8_DN_ACC
        }
    }

    tot0 = qwen4::warp_reduce_sum(tot0);
    if (v_tokens > 1) tot1 = qwen4::warp_reduce_sum(tot1);
    if (v_tokens > 2) tot2 = qwen4::warp_reduce_sum(tot2);
    if (v_tokens > 3) tot3 = qwen4::warp_reduce_sum(tot3);
    if (v_tokens > 4) tot4 = qwen4::warp_reduce_sum(tot4);
    if (v_tokens > 5) tot5 = qwen4::warp_reduce_sum(tot5);
    if (v_tokens > 6) tot6 = qwen4::warp_reduce_sum(tot6);
    if (v_tokens > 7) tot7 = qwen4::warp_reduce_sum(tot7);

    if (lane == 0) {
        s_red[row_in_blk][half_w][0] = tot0;
        s_red[row_in_blk][half_w][1] = tot1;
        s_red[row_in_blk][half_w][2] = tot2;
        s_red[row_in_blk][half_w][3] = tot3;
        s_red[row_in_blk][half_w][4] = tot4;
        s_red[row_in_blk][half_w][5] = tot5;
        s_red[row_in_blk][half_w][6] = tot6;
        s_red[row_in_blk][half_w][7] = tot7;
    }
    __syncthreads();

    if (row < hidden && lane64 == 0) {
        out[row] = __float2bfloat16(s_red[row_in_blk][0][0] + s_red[row_in_blk][1][0]);
        if (v_tokens > 1) out[1 * H + row] = __float2bfloat16(s_red[row_in_blk][0][1] + s_red[row_in_blk][1][1]);
        if (v_tokens > 2) out[2 * H + row] = __float2bfloat16(s_red[row_in_blk][0][2] + s_red[row_in_blk][1][2]);
        if (v_tokens > 3) out[3 * H + row] = __float2bfloat16(s_red[row_in_blk][0][3] + s_red[row_in_blk][1][3]);
        if (v_tokens > 4) out[4 * H + row] = __float2bfloat16(s_red[row_in_blk][0][4] + s_red[row_in_blk][1][4]);
        if (v_tokens > 5) out[5 * H + row] = __float2bfloat16(s_red[row_in_blk][0][5] + s_red[row_in_blk][1][5]);
        if (v_tokens > 6) out[6 * H + row] = __float2bfloat16(s_red[row_in_blk][0][6] + s_red[row_in_blk][1][6]);
        if (v_tokens > 7) out[7 * H + row] = __float2bfloat16(s_red[row_in_blk][0][7] + s_red[row_in_blk][1][7]);
    }
}

template <typename T, bool SubWarp8>
__global__ void verify_moe_down_reduce_v_kernel(
    const T* __restrict__ inter,
    const T* __restrict__ down,
    const T* __restrict__ shared_down,
    const float* __restrict__ top_w,
    const float* __restrict__ shared_w,
    const uint32_t* __restrict__ unique_e,
    const uint32_t* __restrict__ unique_mask,
    const uint8_t* __restrict__ unique_slot,
    const int32_t* __restrict__ num_unique,
    T* __restrict__ out,
    int hidden,
    int inner,
    int top_k,
    int v_tokens
) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int active_slots = top_k + 1;
    const int max_u = v_tokens * top_k + 1;
    const size_t total_inter_elems = static_cast<size_t>(v_tokens) * active_slots * inner;
    const size_t off_w = round_up_16(total_inter_elems * sizeof(T));
    const size_t off_ue = off_w + round_up_16(static_cast<size_t>(v_tokens) * active_slots * sizeof(float));
    const size_t off_um = off_ue + round_up_16(static_cast<size_t>(max_u) * sizeof(uint32_t));
    const size_t off_us = off_um + round_up_16(static_cast<size_t>(max_u) * sizeof(uint32_t));

    T* s_inter = reinterpret_cast<T*>(smem_raw);
    float* s_w = reinterpret_cast<float*>(smem_raw + off_w);
    uint32_t* s_ue = reinterpret_cast<uint32_t*>(smem_raw + off_ue);
    uint32_t* s_um = reinterpret_cast<uint32_t*>(smem_raw + off_um);
    uint8_t* s_us = reinterpret_cast<uint8_t*>(smem_raw + off_us);

    const int tid = threadIdx.x;
    const int nu = *num_unique;

    // Stage `inter` into SMEM.
    if constexpr (sizeof(T) == 2) {
        if ((total_inter_elems & 7u) == 0u && qwen4::is_aligned16(inter) && qwen4::is_aligned16(s_inter)) {
            const int n8 = static_cast<int>(total_inter_elems >> 3);
            const uint4* in8 = reinterpret_cast<const uint4*>(inter);
            uint4* s8 = reinterpret_cast<uint4*>(s_inter);
            for (int j = tid; j < n8; j += blockDim.x) {
                s8[j] = in8[j];
            }
        } else {
            for (int j = tid; j < static_cast<int>(total_inter_elems); j += blockDim.x) {
                s_inter[j] = inter[j];
            }
        }
    } else {
        for (int j = tid; j < static_cast<int>(total_inter_elems); j += blockDim.x) {
            s_inter[j] = inter[j];
        }
    }

    // Stage routing weights (routed + shared) and unique expert table into SMEM.
    const int total_w = v_tokens * active_slots;
    for (int idx = tid; idx < total_w; idx += blockDim.x) {
        const int t = idx / active_slots;
        const int slot = idx - t * active_slots;
        s_w[idx] = (slot < top_k) ? top_w[t * top_k + slot] : shared_w[t];
    }
    for (int u = tid; u < nu; u += blockDim.x) {
        s_ue[u] = unique_e[u];
        s_um[u] = unique_mask[u];
    }
    const int total_us = nu * MTP_MAX_V;
    for (int idx = tid; idx < total_us; idx += blockDim.x) {
        s_us[idx] = unique_slot[idx];
    }
    __syncthreads();

    const size_t H = static_cast<size_t>(hidden);
    const size_t I = static_cast<size_t>(inner);
    float total[MTP_MAX_V];
    #pragma unroll
    for (int t = 0; t < MTP_MAX_V; ++t) total[t] = 0.0f;

    if constexpr (SubWarp8 && sizeof(T) == 2) {
        const int sub_warp = tid >> 3;
        const int sub_lane = tid & 7;
        const int row = blockIdx.x * 8 + sub_warp;
        const int n8 = inner >> 3;

        if (row < hidden) {
            for (int u = 0; u < nu; ++u) {
                const uint32_t e = s_ue[u];
                const uint32_t mask = s_um[u];
                const T* w_row = (e == UINT32_MAX)
                    ? (shared_down + static_cast<size_t>(row) * I)
                    : (down + (static_cast<size_t>(e) * H + static_cast<size_t>(row)) * I);
                const uint4* wv8 = reinterpret_cast<const uint4*>(w_row);

                int toks[MTP_MAX_V];
                int slots[MTP_MAX_V];
                int cnt = 0;
                uint32_t m = mask;
                while (m) {
                    const int t = __ffs(m) - 1;
                    toks[cnt] = t;
                    slots[cnt] = static_cast<int>(s_us[u * MTP_MAX_V + t]);
                    ++cnt;
                    m &= (m - 1u);
                }

                if (cnt == 1) {
                    const int t0 = toks[0], slot0 = slots[0];
                    const uint4* iv0 = reinterpret_cast<const uint4*>(s_inter + (static_cast<size_t>(t0) * active_slots + slot0) * I);
                    float acc0 = 0.0f;
                    #pragma unroll 4
                    for (int i = sub_lane; i < n8; i += 8) {
                        const uint4 wraw = __ldg(wv8 + i);
                        const uint4 iraw = iv0[i];
                        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                        const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&iraw);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float2 wf = __bfloat1622float2(w2[c]);
                            const float2 ivf = __bfloat1622float2(i2[c]);
                            acc0 = fmaf(ivf.x, wf.x, acc0);
                            acc0 = fmaf(ivf.y, wf.y, acc0);
                        }
                    }
                    total[t0] = fmaf(s_w[t0 * active_slots + slot0], acc0, total[t0]);
                } else if (cnt == 2) {
                    const int t0 = toks[0], slot0 = slots[0];
                    const int t1 = toks[1], slot1 = slots[1];
                    const uint4* iv0 = reinterpret_cast<const uint4*>(s_inter + (static_cast<size_t>(t0) * active_slots + slot0) * I);
                    const uint4* iv1 = reinterpret_cast<const uint4*>(s_inter + (static_cast<size_t>(t1) * active_slots + slot1) * I);
                    float acc0 = 0.0f, acc1 = 0.0f;
                    #pragma unroll 4
                    for (int i = sub_lane; i < n8; i += 8) {
                        const uint4 wraw = __ldg(wv8 + i);
                        const uint4 iraw0 = iv0[i];
                        const uint4 iraw1 = iv1[i];
                        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                        const __nv_bfloat162* i2_0 = reinterpret_cast<const __nv_bfloat162*>(&iraw0);
                        const __nv_bfloat162* i2_1 = reinterpret_cast<const __nv_bfloat162*>(&iraw1);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float2 wf = __bfloat1622float2(w2[c]);
                            const float2 ivf0 = __bfloat1622float2(i2_0[c]);
                            const float2 ivf1 = __bfloat1622float2(i2_1[c]);
                            acc0 = fmaf(ivf0.x, wf.x, acc0); acc0 = fmaf(ivf0.y, wf.y, acc0);
                            acc1 = fmaf(ivf1.x, wf.x, acc1); acc1 = fmaf(ivf1.y, wf.y, acc1);
                        }
                    }
                    total[t0] = fmaf(s_w[t0 * active_slots + slot0], acc0, total[t0]);
                    total[t1] = fmaf(s_w[t1 * active_slots + slot1], acc1, total[t1]);
                } else {
                    float acc[MTP_MAX_V];
                    #pragma unroll
                    for (int ci = 0; ci < MTP_MAX_V; ++ci) acc[ci] = 0.0f;
                    #pragma unroll 4
                    for (int i = sub_lane; i < n8; i += 8) {
                        const uint4 wraw = __ldg(wv8 + i);
                        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                        float2 wf[4];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) wf[c] = __bfloat1622float2(w2[c]);
                        for (int ci = 0; ci < cnt; ++ci) {
                            const uint4* iv = reinterpret_cast<const uint4*>(
                                s_inter + (static_cast<size_t>(toks[ci]) * active_slots + slots[ci]) * I
                            );
                            const uint4 iraw = iv[i];
                            const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&iraw);
                            float a = acc[ci];
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const float2 ivf = __bfloat1622float2(i2[c]);
                                a = fmaf(ivf.x, wf[c].x, a);
                                a = fmaf(ivf.y, wf[c].y, a);
                            }
                            acc[ci] = a;
                        }
                    }
                    for (int ci = 0; ci < cnt; ++ci) {
                        const int t = toks[ci];
                        total[t] = fmaf(s_w[t * active_slots + slots[ci]], acc[ci], total[t]);
                    }
                }
            }
        }

        for (int t = 0; t < v_tokens; ++t) {
            float val = total[t];
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                val += __shfl_xor_sync(0xffffffffu, val, offset);
            }
            if (row < hidden && sub_lane == 0) {
                out[static_cast<size_t>(t) * H + static_cast<size_t>(row)] = qwen4::from_f32<T>(val);
            }
        }
    } else {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int row = blockIdx.x * 4 + warp;
        if (row >= hidden) return;

        for (int u = 0; u < nu; ++u) {
            const uint32_t e = s_ue[u];
            const uint32_t mask = s_um[u];
            const T* w_row = (e == UINT32_MAX)
                ? (shared_down + static_cast<size_t>(row) * I)
                : (down + (static_cast<size_t>(e) * H + static_cast<size_t>(row)) * I);

            int toks[MTP_MAX_V];
            int slots[MTP_MAX_V];
            int cnt = 0;
            uint32_t m = mask;
            while (m) {
                const int t = __ffs(m) - 1;
                toks[cnt] = t;
                slots[cnt] = static_cast<int>(s_us[u * MTP_MAX_V + t]);
                ++cnt;
                m &= (m - 1u);
            }

            float acc[MTP_MAX_V];
            #pragma unroll
            for (int ci = 0; ci < MTP_MAX_V; ++ci) acc[ci] = 0.0f;

            bool vec = false;
            if constexpr (sizeof(T) == 2) {
                if ((inner & 7) == 0 && qwen4::is_aligned16(s_inter) && qwen4::is_aligned16(w_row)) {
                    const int n8 = inner >> 3;
                    const uint4* wv8 = reinterpret_cast<const uint4*>(w_row);
                    for (int i = lane; i < n8; i += 32) {
                        const uint4 wraw = __ldg(wv8 + i);
                        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                        float2 wf[4];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) wf[c] = __bfloat1622float2(w2[c]);
                        for (int ci = 0; ci < cnt; ++ci) {
                            const uint4* iv = reinterpret_cast<const uint4*>(
                                s_inter + (static_cast<size_t>(toks[ci]) * active_slots + slots[ci]) * I
                            );
                            const uint4 iraw = iv[i];
                            const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&iraw);
                            float a = acc[ci];
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const float2 ivf = __bfloat1622float2(i2[c]);
                                a = fmaf(ivf.x, wf[c].x, a);
                                a = fmaf(ivf.y, wf[c].y, a);
                            }
                            acc[ci] = a;
                        }
                    }
                    vec = true;
                }
            }
            if (!vec) {
                for (int j = lane; j < inner; j += 32) {
                    const float wv = qwen4::to_f32(w_row[j]);
                    for (int ci = 0; ci < cnt; ++ci) {
                        const size_t in_off = (static_cast<size_t>(toks[ci]) * active_slots + slots[ci]) * I;
                        acc[ci] = fmaf(qwen4::to_f32(s_inter[in_off + j]), wv, acc[ci]);
                    }
                }
            }
            for (int ci = 0; ci < cnt; ++ci) {
                const int t = toks[ci];
                total[t] = fmaf(s_w[t * active_slots + slots[ci]], acc[ci], total[t]);
            }
        }

        for (int t = 0; t < v_tokens; ++t) {
            const float val = qwen4::warp_reduce_sum(total[t]);
            if (lane == 0) {
                out[static_cast<size_t>(t) * H + static_cast<size_t>(row)] = qwen4::from_f32<T>(val);
            }
        }
    }
}

// Fallback down + reduce kernels when `inter` + metadata SMEM > 48 KB (e.g., K >= 5 in F32/BF16).
template <typename T>
__global__ void verify_moe_down_v_fallback_kernel(
    const T* __restrict__ inter,
    const T* __restrict__ down,
    const T* __restrict__ shared_down,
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
    const int active_slots = top_k + 1;
    const T* w_d = (e == UINT32_MAX)
        ? (shared_down + static_cast<size_t>(row) * inner)
        : (down + (static_cast<size_t>(e) * hidden + row) * inner);

    float acc[MTP_MAX_V];
    #pragma unroll
    for (int t = 0; t < MTP_MAX_V; ++t) acc[t] = 0.0f;

    for (int j = lane; j < inner; j += 32) {
        const float dv = qwen4::to_f32(w_d[j]);
        #pragma unroll
        for (int t = 0; t < MTP_MAX_V; ++t) {
            if (mask & (1u << t)) {
                const int slot = static_cast<int>(unique_slot[u * MTP_MAX_V + t]);
                const size_t in_off = (static_cast<size_t>(t) * active_slots + slot) * inner;
                acc[t] = fmaf(qwen4::to_f32(inter[in_off + j]), dv, acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MTP_MAX_V; ++t) {
        if (mask & (1u << t)) {
            const float sum = qwen4::warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const int slot = static_cast<int>(unique_slot[u * MTP_MAX_V + t]);
                part_out[(static_cast<size_t>(t) * active_slots + slot) * hidden + row] = qwen4::from_f32<T>(sum);
            }
        }
    }
}

template <typename T>
__global__ void verify_moe_reduce_v_fallback_kernel(
    const T* __restrict__ part_out,
    const float* __restrict__ top_w,
    const float* __restrict__ shared_w,
    T* __restrict__ out,
    int hidden,
    int top_k,
    int v_tokens
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= v_tokens || d >= hidden) return;

    const int active_slots = top_k + 1;
    const size_t slot_base = static_cast<size_t>(t) * active_slots;
    float sum = shared_w[t] * qwen4::to_f32(part_out[(slot_base + top_k) * hidden + d]);
    const size_t w_base = static_cast<size_t>(t) * top_k;
    for (int k = 0; k < top_k; ++k) {
        sum = fmaf(top_w[w_base + k], qwen4::to_f32(part_out[(slot_base + k) * hidden + d]), sum);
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
    const int v0 = blockIdx.y * 32 + tx * 2;

    float* state = reinterpret_cast<float*>(dst_active_buf + rec_mem_offsets[r]);
    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(kd) * static_cast<size_t>(vd);
    const size_t step_stride = static_cast<size_t>(kd + vd + 2);
    const size_t layer_stride = static_cast<size_t>(v_stride_tokens) * heads * step_stride;

    float2 s_reg[8];
    qwen4::gdn_load_state_16x32(state, h_off, kd, vd, v0, ty, s_reg);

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

        qwen4::gdn_rank1_step_16x32<false>(s_reg, nullptr, s_k, c_src + kd, s_g, s_beta, kd, vd, tx, ty, v0, nullptr);
        __syncthreads();
    }

    qwen4::gdn_store_state_16x32(state, h_off, kd, vd, v0, ty, s_reg);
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
    verify_gdn_state_v_kernel<T><<<dim3(heads, (vd + 31) / 32), dim3(16, 16), 0, stream>>>(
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

    const size_t score_smem = static_cast<size_t>(v_tokens) * search_heads * search_dim * sizeof(float);
    verify_attn_indexer_score_v_kernel<<<MTP_SCORE_BLOCKS, 256, score_smem, stream>>>(
        params, scratch_sq, index_slab, scratch_scores,
        search_heads, search_dim, group, max_groups, score_stride, v_tokens
    );
    QWEN4_CUDA_CHECK_LAST();

    verify_attn_indexer_topk_v_kernel<<<v_tokens, 256, 0, stream>>>(
        params, scratch_scores, scratch_sel, group, max_groups, score_stride, v_tokens
    );
    QWEN4_CUDA_CHECK_LAST();

    // Reuse dead `scratch_scores` (v_tokens * score_stride >= 1 + v_tokens * max_groups) for sorted group union.
    uint32_t* union_buf = (v_tokens > 1 && v_tokens <= 4 && group >= v_tokens && max_groups > 0 && score_stride > max_groups)
        ? reinterpret_cast<uint32_t*>(scratch_scores)
        : nullptr;
    if (union_buf != nullptr) {
        verify_attn_union_groups_kernel<<<1, 1, 0, stream>>>(
            params, scratch_sel, union_buf, group, max_groups, v_tokens
        );
        QWEN4_CUDA_CHECK_LAST();
    }

    const int split_threads = (heads / kv_heads) * 32;
    const size_t smem_bytes = static_cast<size_t>(2 * qwen4::attn_tile_kv<T>() * dim) * sizeof(T);
    verify_attn_sparse_splitk_v_kernel<T><<<dim3(qwen4::ATTN_NUM_SPLITS, kv_heads, v_tokens), split_threads, smem_bytes, stream>>>(
        params, scratch_q, k_slab, v_slab, scratch_sel, union_buf, scratch_lse, scratch_part_out,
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
    const T* x, const T* router_sg, const T* gate_up, const T* down,
    const T* shared_gate_up, const T* shared_down,
    const uint32_t* valid_mask_ptr,
    uint32_t* top_idx, float* top_w, float* shared_w,
    uint32_t* unique_e, uint32_t* unique_mask, uint8_t* unique_slot, int32_t* num_unique,
    T* inter, T* part_out, T* out,
    int hidden, int inner, int num_experts, int top_k, int v_tokens, cudaStream_t stream
) {
    verify_moe_route_v_kernel<T><<<v_tokens, 256, 0, stream>>>(
        router_sg, top_idx, top_w, shared_w, num_experts, top_k, v_tokens
    );
    QWEN4_CUDA_CHECK_LAST();

    verify_moe_group_v_kernel<<<1, 32, 0, stream>>>(
        top_idx, valid_mask_ptr, unique_e, unique_mask, unique_slot, num_unique, top_k, v_tokens
    );
    QWEN4_CUDA_CHECK_LAST();

    const int max_u = v_tokens * top_k + 1;
    const int active_slots = top_k + 1;
    if constexpr (sizeof(T) == 2) {
        const bool fast_v4 = (v_tokens <= 4) && (max_u <= 64) && (active_slots <= 33)
            && ((hidden & 7) == 0) && ((inner & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(shared_gate_up) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(inter) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(down) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(shared_down) & 15u) == 0u);
        if (fast_v4) {
            verify_moe_gate_up_silu_v4_bf16_kernel<<<dim3((inner + 3) / 4, max_u), 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<const __nv_bfloat16*>(gate_up),
                reinterpret_cast<const __nv_bfloat16*>(shared_gate_up),
                unique_e, unique_mask, unique_slot, num_unique,
                reinterpret_cast<__nv_bfloat16*>(inter),
                hidden, inner, top_k
            );
            QWEN4_CUDA_CHECK_LAST();

            verify_moe_down_reduce_v4_bf16_kernel<<<(hidden + 1) / 2, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(inter),
                reinterpret_cast<const __nv_bfloat16*>(down),
                reinterpret_cast<const __nv_bfloat16*>(shared_down),
                top_w, shared_w, unique_e, unique_mask, unique_slot, num_unique,
                reinterpret_cast<__nv_bfloat16*>(out),
                hidden, inner, top_k, v_tokens
            );
            return static_cast<int>(cudaGetLastError());
        }
        const bool fast_v8 = (v_tokens > 4) && (v_tokens <= 8) && (max_u <= 128) && (active_slots <= 33)
            && ((hidden & 7) == 0) && ((inner & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(shared_gate_up) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(inter) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(down) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(shared_down) & 15u) == 0u);
        if (fast_v8) {
            verify_moe_gate_up_silu_v8_bf16_kernel<<<dim3((inner + 3) / 4, max_u), 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<const __nv_bfloat16*>(gate_up),
                reinterpret_cast<const __nv_bfloat16*>(shared_gate_up),
                unique_e, unique_mask, unique_slot, num_unique,
                reinterpret_cast<__nv_bfloat16*>(inter),
                hidden, inner, top_k
            );
            QWEN4_CUDA_CHECK_LAST();

            verify_moe_down_reduce_v8_bf16_kernel<<<(hidden + 1) / 2, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(inter),
                reinterpret_cast<const __nv_bfloat16*>(down),
                reinterpret_cast<const __nv_bfloat16*>(shared_down),
                top_w, shared_w, unique_e, unique_mask, unique_slot, num_unique,
                reinterpret_cast<__nv_bfloat16*>(out),
                hidden, inner, top_k, v_tokens
            );
            return static_cast<int>(cudaGetLastError());
        }
    }

    const int row_tiles = (inner + 7) / 8;
    const int total_max_work = max_u * row_tiles;
    const int gu_blocks = (total_max_work < 528) ? total_max_work : 528;
    const size_t gu_smem = static_cast<size_t>(v_tokens) * hidden * sizeof(T);
    if (gu_smem > 48u * 1024u) {
        cudaFuncSetAttribute(
            verify_moe_gate_up_silu_v_kernel<T>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(gu_smem)
        );
    }
    verify_moe_gate_up_silu_v_kernel<T><<<gu_blocks, 128, gu_smem, stream>>>(
        x, gate_up, shared_gate_up, unique_e, unique_mask, unique_slot, num_unique,
        inter, hidden, inner, top_k, v_tokens
    );
    QWEN4_CUDA_CHECK_LAST();

    const size_t dn_smem =
        round_up_16(static_cast<size_t>(v_tokens) * active_slots * inner * sizeof(T))
        + round_up_16(static_cast<size_t>(v_tokens) * active_slots * sizeof(float))
        + round_up_16(static_cast<size_t>(max_u) * sizeof(uint32_t))
        + round_up_16(static_cast<size_t>(max_u) * sizeof(uint32_t))
        + round_up_16(static_cast<size_t>(max_u) * MTP_MAX_V * sizeof(uint8_t));

    if (dn_smem <= 48u * 1024u) {
        const bool use_sub8 = (sizeof(T) == 2) && ((inner & 63) == 0)
            && ((reinterpret_cast<uintptr_t>(down) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(shared_down) & 15u) == 0u);
        if (use_sub8) {
            verify_moe_down_reduce_v_kernel<T, true><<<(hidden + 7) / 8, 64, dn_smem, stream>>>(
                inter, down, shared_down, top_w, shared_w, unique_e, unique_mask, unique_slot, num_unique,
                out, hidden, inner, top_k, v_tokens
            );
        } else {
            verify_moe_down_reduce_v_kernel<T, false><<<(hidden + 3) / 4, 128, dn_smem, stream>>>(
                inter, down, shared_down, top_w, shared_w, unique_e, unique_mask, unique_slot, num_unique,
                out, hidden, inner, top_k, v_tokens
            );
        }
        return static_cast<int>(cudaGetLastError());
    }

    verify_moe_down_v_fallback_kernel<T><<<dim3((hidden + 7) / 8, max_u), 256, 0, stream>>>(
        inter, down, shared_down, unique_e, unique_mask, unique_slot, num_unique, part_out, hidden, inner, top_k
    );
    QWEN4_CUDA_CHECK_LAST();

    verify_moe_reduce_v_fallback_kernel<T><<<dim3((hidden + 255) / 256, v_tokens), 256, 0, stream>>>(
        part_out, top_w, shared_w, out, hidden, top_k, v_tokens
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
        commit_gdn_range_kernel<<<dim3(num_rec * heads, (vd + 31) / 32), dim3(16, 16), 0, stream>>>(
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

__global__ void mtp_draft_to_verify_params_kernel(
    const MtpDraftParams* __restrict__ dp,
    const uint32_t* __restrict__ draft_toks,
    MtpVerifyParams* __restrict__ vp,
    int v_tokens
) {
    const int tid = threadIdx.x;
    if (tid < v_tokens) {
        vp->tokens[tid] = draft_toks[tid];
    } else if (tid < MTP_MAX_V) {
        vp->tokens[tid] = 0u;
    }
    if (tid == 0) {
        vp->base_pos[0] = dp->base_pos[0];
        vp->base_pos[1] = dp->base_pos[1];
        vp->base_pos[2] = dp->base_pos[2];
        vp->past_len = dp->base_past_len;
    }
}

}  // namespace

extern "C" {

int qwen4_mtp_draft_to_verify_params(
    const void* draft_params, const uint32_t* draft_toks, void* verify_params, int v_tokens, cudaStream_t stream
) {
    mtp_draft_to_verify_params_kernel<<<1, 32, 0, stream>>>(
        reinterpret_cast<const MtpDraftParams*>(draft_params),
        draft_toks,
        reinterpret_cast<MtpVerifyParams*>(verify_params),
        v_tokens
    );
    return static_cast<int>(cudaGetLastError());
}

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

int qwen4_verify_moe_v_f32(
    const float* x, const float* router_sg, const float* gate_up, const float* down,
    const float* shared_gate_up, const float* shared_down,
    uint32_t* top_idx, float* top_w, float* shared_w,
    uint32_t* unique_e, uint32_t* unique_mask, uint8_t* unique_slot, int32_t* num_unique,
    float* inter, float* part_out, float* out,
    int hidden, int inner, int num_experts, int top_k, int v_tokens, cudaStream_t stream
) {
    return launch_verify_moe_v<float>(
        x, router_sg, gate_up, down, shared_gate_up, shared_down, nullptr, top_idx, top_w, shared_w,
        unique_e, unique_mask, unique_slot, num_unique, inter, part_out, out,
        hidden, inner, num_experts, top_k, v_tokens, stream
    );
}

int qwen4_verify_moe_v_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* router_sg, const __nv_bfloat16* gate_up, const __nv_bfloat16* down,
    const __nv_bfloat16* shared_gate_up, const __nv_bfloat16* shared_down,
    uint32_t* top_idx, float* top_w, float* shared_w,
    uint32_t* unique_e, uint32_t* unique_mask, uint8_t* unique_slot, int32_t* num_unique,
    __nv_bfloat16* inter, __nv_bfloat16* part_out, __nv_bfloat16* out,
    int hidden, int inner, int num_experts, int top_k, int v_tokens, cudaStream_t stream
) {
    return launch_verify_moe_v<__nv_bfloat16>(
        x, router_sg, gate_up, down, shared_gate_up, shared_down, nullptr, top_idx, top_w, shared_w,
        unique_e, unique_mask, unique_slot, num_unique, inter, part_out, out,
        hidden, inner, num_experts, top_k, v_tokens, stream
    );
}

int qwen4_verify_moe_v_masked_f32(
    const float* x, const float* router_sg, const float* gate_up, const float* down,
    const float* shared_gate_up, const float* shared_down,
    const uint32_t* valid_mask_ptr,
    uint32_t* top_idx, float* top_w, float* shared_w,
    uint32_t* unique_e, uint32_t* unique_mask, uint8_t* unique_slot, int32_t* num_unique,
    float* inter, float* part_out, float* out,
    int hidden, int inner, int num_experts, int top_k, int v_tokens, cudaStream_t stream
) {
    return launch_verify_moe_v<float>(
        x, router_sg, gate_up, down, shared_gate_up, shared_down, valid_mask_ptr, top_idx, top_w, shared_w,
        unique_e, unique_mask, unique_slot, num_unique, inter, part_out, out,
        hidden, inner, num_experts, top_k, v_tokens, stream
    );
}

int qwen4_verify_moe_v_masked_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* router_sg, const __nv_bfloat16* gate_up, const __nv_bfloat16* down,
    const __nv_bfloat16* shared_gate_up, const __nv_bfloat16* shared_down,
    const uint32_t* valid_mask_ptr,
    uint32_t* top_idx, float* top_w, float* shared_w,
    uint32_t* unique_e, uint32_t* unique_mask, uint8_t* unique_slot, int32_t* num_unique,
    __nv_bfloat16* inter, __nv_bfloat16* part_out, __nv_bfloat16* out,
    int hidden, int inner, int num_experts, int top_k, int v_tokens, cudaStream_t stream
) {
    return launch_verify_moe_v<__nv_bfloat16>(
        x, router_sg, gate_up, down, shared_gate_up, shared_down, valid_mask_ptr, top_idx, top_w, shared_w,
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
