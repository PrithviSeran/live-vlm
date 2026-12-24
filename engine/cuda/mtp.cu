#include "common.cuh"

#include <cublas_v2.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>

namespace {

constexpr int MTP_MAX_V = 8;
constexpr int MTP_ATTN_SPLITS = 64;
constexpr int MTP_ATTN_TILE_KV = 4;
constexpr int MTP_SCORE_BLOCKS = 256;

struct DecodeStepParams {
    uint32_t token_id;
    uint32_t pos[3];
    int32_t past_len;
};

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

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

__device__ __forceinline__ uint32_t mtp_float_to_ord_u32(float v) {
    if (isnan(v)) return 0u;
    const float norm = v + 0.0f;
    const uint32_t bits = __float_as_uint(norm);
    const uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ int mtp_block_exclusive_scan_256(int flag, int& total_out) {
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

int mtp_next_pow2_clamped(int n) {
    int t = 32;
    while (t < n && t < 256) t <<= 1;
    return t;
}

// ---------------------------------------------------------------- 1. MTP Draft & Catchup Prep

// Prepares one MTP step (`step` in 0..K-1):
//   - Writes DecodeStepParams for `qwen4_graph_attn_1tok`
//   - Computes `e_norm = rms(embed[tok_id]) * pre_fc_norm_emb_scale` [hidden]
//   - Computes `h_norm = rms(h_in) * pre_fc_norm_hid_scale` [hc_count * hidden] (ONE RMS over all wide!)
//   - Computes `cos_out, sin_out` [rotary] for `base_pos + step`
// Grid = (1), Block = (256).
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
    DecodeStepParams* __restrict__ step_params_out,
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
    const int tid = threadIdx.x;
    const uint32_t tok_id = draft_toks[step];
    const uint32_t p0 = params->base_pos[0] + static_cast<uint32_t>(step);
    const uint32_t p1 = params->base_pos[1] + static_cast<uint32_t>(step);
    const uint32_t p2 = params->base_pos[2] + static_cast<uint32_t>(step);
    if (tid == 0) {
        step_params_out->token_id = tok_id;
        step_params_out->pos[0] = p0;
        step_params_out->pos[1] = p1;
        step_params_out->pos[2] = p2;
        step_params_out->past_len = params->base_past_len + step;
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
        const float v = qwen4::to_f32(h_in[i]);
        sum_h = fmaf(v, v, sum_h);
    }
    sum_h = qwen4::block_reduce_sum(sum_h);

    __shared__ float s_inv_e;
    __shared__ float s_inv_h;
    if (tid == 0) {
        s_inv_e = 1.0f / sqrtf(sum_e / static_cast<float>(hidden) + eps);
        s_inv_h = 1.0f / sqrtf(sum_h / static_cast<float>(wide) + eps);
    }
    __syncthreads();

    const float inv_e = s_inv_e;
    const float inv_h = s_inv_h;
    for (int i = tid; i < hidden; i += blockDim.x) {
        e_norm_out[i] = qwen4::from_f32<T>(qwen4::to_f32(emb_row[i]) * inv_e * emb_scale[i]);
    }
    for (int i = tid; i < wide; i += blockDim.x) {
        h_norm_out[i] = qwen4::from_f32<T>(qwen4::to_f32(h_in[i]) * inv_h * hid_scale[i]);
    }

    const int half = rotary >> 1;
    const uint32_t pos_arr[3] = {p0, p1, p2};
    for (int i = tid; i < half; i += blockDim.x) {
        const float angle = static_cast<float>(pos_arr[inv_axis[i]]) * inv_freq[i];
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

// Same prep for 1-token MTP KV catch-up reading `h_in = commit_pending_h[params->h_src_row]`.
template <typename T>
__global__ void mtp_catchup_prep_1tok_kernel(
    const MtpCatchupParams* __restrict__ params,
    const T* __restrict__ embed_table,
    const T* __restrict__ commit_pending_h,
    const float* __restrict__ emb_scale,
    const float* __restrict__ hid_scale,
    const int32_t* __restrict__ inv_axis,
    const float* __restrict__ inv_freq,
    DecodeStepParams* __restrict__ step_params_out,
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
    const uint32_t tok_id = params->token_id;
    const uint32_t p0 = params->pos[0];
    const uint32_t p1 = params->pos[1];
    const uint32_t p2 = params->pos[2];
    if (tid == 0) {
        step_params_out->token_id = tok_id;
        step_params_out->pos[0] = p0;
        step_params_out->pos[1] = p1;
        step_params_out->pos[2] = p2;
        step_params_out->past_len = params->past_len;
    }

    const int wide = hc_count * hidden;
    const T* emb_row = embed_table + static_cast<size_t>(tok_id) * static_cast<size_t>(hidden);
    const T* h_row = commit_pending_h + static_cast<size_t>(params->h_src_row) * static_cast<size_t>(wide);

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

    __shared__ float s_inv_e;
    __shared__ float s_inv_h;
    if (tid == 0) {
        s_inv_e = 1.0f / sqrtf(sum_e / static_cast<float>(hidden) + eps);
        s_inv_h = 1.0f / sqrtf(sum_h / static_cast<float>(wide) + eps);
    }
    __syncthreads();

    const float inv_e = s_inv_e;
    const float inv_h = s_inv_h;
    for (int i = tid; i < hidden; i += blockDim.x) {
        e_norm_out[i] = qwen4::from_f32<T>(qwen4::to_f32(emb_row[i]) * inv_e * emb_scale[i]);
    }
    for (int i = tid; i < wide; i += blockDim.x) {
        h_norm_out[i] = qwen4::from_f32<T>(qwen4::to_f32(h_row[i]) * inv_h * hid_scale[i]);
    }

    const int half = rotary >> 1;
    const uint32_t pos_arr[3] = {p0, p1, p2};
    for (int i = tid; i < half; i += blockDim.x) {
        const float angle = static_cast<float>(pos_arr[inv_axis[i]]) * inv_freq[i];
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

// Broadcast-add fused MTP input: out[s * hidden + d] = e_proj[d] + h_proj[s * hidden + d].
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
    const uint32_t tok_id = params->tokens[t];
    if (idx < wide) {
        h_out[static_cast<size_t>(t) * wide + idx] =
            embed_table[static_cast<size_t>(tok_id) * hidden + (idx % hidden)];
    }

    if (blockIdx.x == 0) {
        const int half = rotary >> 1;
        const uint32_t pos_arr[3] = {
            params->base_pos[0] + static_cast<uint32_t>(t),
            params->base_pos[1] + static_cast<uint32_t>(t),
            params->base_pos[2] + static_cast<uint32_t>(t),
        };
        T* c_row = cos_out + static_cast<size_t>(t) * rotary;
        T* s_row = sin_out + static_cast<size_t>(t) * rotary;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            const float angle = static_cast<float>(pos_arr[inv_axis[i]]) * inv_freq[i];
            float s, c;
            sincosf(angle, &s, &c);
            const T ct = qwen4::from_f32<T>(c);
            const T st = qwen4::from_f32<T>(s);
            c_row[i] = ct;
            c_row[i + half] = ct;
            s_row[i] = st;
            s_row[i + half] = st;
        }
    }
}

// ---------------------------------------------------------------- 3. Verify (T = V) Gated DeltaNet

// Causal depthwise conv1d + SiLU over V tokens, updating `past` in-place AND saving raw `qkv[0..V]` for rollback.
// Grid = ceil(qkv_dim / 256), Block = 256.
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
    for (int j = 0; j < keep; ++j) {
        hist[j] = past_inout[static_cast<size_t>(j) * qkv_dim + c];
    }
    for (int t = 0; t < v_tokens; ++t) {
        const T x_cur = proj[static_cast<size_t>(t) * proj_cols + c];
        hist[keep + t] = x_cur;
        commit_qkv[static_cast<size_t>(t) * qkv_dim + c] = x_cur;
    }

    float w_reg[9];
    for (int k = 0; k < kernel_size; ++k) {
        w_reg[k] = qwen4::to_f32(conv_w[static_cast<size_t>(k) * qkv_dim + c]);
    }

    for (int t = 0; t < v_tokens; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < kernel_size; ++k) {
            acc = fmaf(qwen4::to_f32(hist[t + k]), w_reg[k], acc);
        }
        mixed_f32[static_cast<size_t>(t) * qkv_dim + c] = silu_f32(acc);
    }

    for (int j = 0; j < keep; ++j) {
        past_inout[static_cast<size_t>(j) * qkv_dim + c] = hist[v_tokens + j];
    }
}

// Register-resident V-token GDN state update: loads S[h] ONCE, loops t = 0..V-1 updating S in registers,
// saves (k_norm[kd], v[vd], g, beta) into `commit_steps` for zero-weight-read rollback, writes S[h] ONCE!
// Grid = (heads, ceil(vd / 16)), Block = (16, 16) = 256. Requires kd <= 128.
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
    const int v_base = blockIdx.y * 16;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int v = v_base + tx;

    const int share = heads / key_heads;
    const int kh = h / share;
    const int keys_total = key_heads * kd;
    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(kd) * static_cast<size_t>(vd);
    const size_t step_stride = static_cast<size_t>(kd + vd + 2);

    // Load S[h] from HBM into registers ONCE.
    float s_reg[8];
    if (v < vd) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = ty + m * 16;
            s_reg[m] = (k < kd) ? state_inout[h_off + static_cast<size_t>(k) * vd + v] : 0.0f;
        }
    }

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_q_sq_warp[8];
    __shared__ float s_k_sq_warp[8];
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;
    __shared__ float s_g;
    __shared__ float s_beta;
    __shared__ float s_red[16][17];
    __shared__ float s_written[16];

    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int t = 0; t < v_tokens; ++t) {
        const float* m_row = mixed_f32 + static_cast<size_t>(t) * qkv_dim;
        const T* p_row = proj + static_cast<size_t>(t) * proj_cols;
        const float* q_raw = m_row + static_cast<size_t>(kh) * kd;
        const float* k_raw = m_row + static_cast<size_t>(keys_total + kh * kd);
        const float* v_raw = m_row + static_cast<size_t>(2 * keys_total + h * vd);

        float q_sq = 0.0f;
        float k_sq = 0.0f;
        if (tid < kd) {
            const float qv = q_raw[tid];
            const float kv = k_raw[tid];
            s_q[tid] = qv;
            s_k[tid] = kv;
            q_sq = qv * qv;
            k_sq = kv * kv;
        }
        q_sq = qwen4::warp_reduce_sum(q_sq);
        k_sq = qwen4::warp_reduce_sum(k_sq);
        if (lane == 0) {
            s_q_sq_warp[warp] = q_sq;
            s_k_sq_warp[warp] = k_sq;
        }
        __syncthreads();

        if (tid == 0) {
            float tq = 0.0f;
            float tk = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                tq += s_q_sq_warp[w];
                tk += s_k_sq_warp[w];
            }
            s_q_inv = rsqrtf(tq + 1e-6f) * rsqrtf(static_cast<float>(kd));
            s_k_inv = rsqrtf(tk + 1e-6f);
            const float a_val = qwen4::to_f32(p_row[a_offset + h]);
            const float b_val = qwen4::to_f32(p_row[b_offset + h]);
            const float rate = softplus_f32(a_val + dt_bias[h]);
            s_g = expf(-rate * decay_w[h]);
            s_beta = sigmoid_f32(b_val);
        }
        __syncthreads();

        if (tid < kd) {
            s_q[tid] *= s_q_inv;
            s_k[tid] *= s_k_inv;
        }
        __syncthreads();

        // Save (k_norm, v, g, beta) for zero-weight-read rollback.
        float* c_dst = commit_steps + (static_cast<size_t>(t) * heads + h) * step_stride;
        if (blockIdx.y == 0) {
            if (tid < kd) c_dst[tid] = s_k[tid];
            if (tid == 0) {
                c_dst[kd + vd] = s_g;
                c_dst[kd + vd + 1] = s_beta;
            }
        }
        if (ty == 0 && v < vd) {
            c_dst[kd + v] = v_raw[v];
        }

        const float g = s_g;
        float pred_part = 0.0f;
        if (v < vd) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int k = ty + m * 16;
                if (k < kd) {
                    const float sk = g * s_reg[m];
                    s_reg[m] = sk;
                    pred_part = fmaf(s_k[k], sk, pred_part);
                }
            }
        }
        s_red[ty][tx] = pred_part;
        __syncthreads();

        if (ty == 0 && v < vd) {
            float pred = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                pred += s_red[r][tx];
            }
            s_written[tx] = s_beta * (v_raw[v] - pred);
        }
        __syncthreads();

        float y_part = 0.0f;
        if (v < vd) {
            const float w = s_written[tx];
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int k = ty + m * 16;
                if (k < kd) {
                    const float sn = fmaf(s_k[k], w, s_reg[m]);
                    s_reg[m] = sn;
                    y_part = fmaf(s_q[k], sn, y_part);
                }
            }
        }
        s_red[ty][tx] = y_part;
        __syncthreads();

        if (ty == 0 && v < vd) {
            float y_val = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                y_val += s_red[r][tx];
            }
            y_out[(static_cast<size_t>(t) * heads + h) * vd + v] = y_val;
        }
        __syncthreads();
    }

    // Write final S[h] back to HBM ONCE.
    if (v < vd) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = ty + m * 16;
            if (k < kd) {
                state_inout[h_off + static_cast<size_t>(k) * vd + v] = s_reg[m];
            }
        }
    }
}

// Batched V-token GDN gated RMSNorm epilogue. Grid = (heads, V), Block = pick_threads(vd).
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
    sum_sq = qwen4::block_reduce_sum(sum_sq);

    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = 1.0f / sqrtf(sum_sq / static_cast<float>(vd) + eps);
    __syncthreads();
    const float inv = s_inv;

    for (int j = threadIdx.x; j < vd; j += blockDim.x) {
        const float yn = y_row[j] * inv * norm_w[j];
        const float gv = sigmoid_f32(qwen4::to_f32(z_row[j]));
        out_row[j] = qwen4::from_f32<T>(yn * gv);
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
    const int half = rotary >> 1;
    const int q_total = heads * 2 * dim;
    const int kv_total = kv_heads * dim;
    const int proj_cols = q_total + 2 * kv_total + (search_heads + 1) * search_dim;
    const int tail_stride = search_dim + 2 * rotary;

    __shared__ float s_buf[256];
    __shared__ float s_inv;

    const int b = blockIdx.x;
    if (b < heads) {
        const int h = b;
        for (int t = 0; t < v_tokens; ++t) {
            const T* p_row = proj + static_cast<size_t>(t) * proj_cols;
            const T* c_row = cos_in + static_cast<size_t>(t) * rotary;
            const T* s_row = sin_in + static_cast<size_t>(t) * rotary;
            const T* q_src = p_row + static_cast<size_t>(h) * 2 * dim;
            T* q_dst = q_out + (static_cast<size_t>(t) * heads + h) * dim;

            float x = (tid < dim) ? qwen4::to_f32(q_src[tid]) : 0.0f;
            float sum = qwen4::block_reduce_sum(x * x);
            if (tid == 0) s_inv = 1.0f / sqrtf(sum / static_cast<float>(dim) + eps);
            __syncthreads();
            if (tid < dim) s_buf[tid] = qwen4::to_f32(qwen4::from_f32<T>(x * s_inv * q_scale[tid]));
            __syncthreads();
            if (tid < dim) {
                float out_v = s_buf[tid];
                if (tid < rotary) {
                    const float partner = (tid < half) ? -s_buf[tid + half] : s_buf[tid - half];
                    out_v = fmaf(s_buf[tid], qwen4::to_f32(c_row[tid]), partner * qwen4::to_f32(s_row[tid]));
                }
                q_dst[tid] = qwen4::from_f32<T>(out_v);
            }
            __syncthreads();
        }
        return;
    }

    if (b < heads + kv_heads) {
        const int h = b - heads;
        for (int t = 0; t < v_tokens; ++t) {
            const T* p_row = proj + static_cast<size_t>(t) * proj_cols;
            const T* c_row = cos_in + static_cast<size_t>(t) * rotary;
            const T* s_row = sin_in + static_cast<size_t>(t) * rotary;
            const T* k_src = p_row + q_total + static_cast<size_t>(h) * dim;
            const T* v_src = p_row + q_total + kv_total + static_cast<size_t>(h) * dim;
            const size_t dst_off = (static_cast<size_t>(past_len + t) * kv_heads + h) * dim;
            T* k_dst = k_slab + dst_off;
            T* v_dst = v_slab + dst_off;

            float x = (tid < dim) ? qwen4::to_f32(k_src[tid]) : 0.0f;
            float sum = qwen4::block_reduce_sum(x * x);
            if (tid == 0) s_inv = 1.0f / sqrtf(sum / static_cast<float>(dim) + eps);
            __syncthreads();
            if (tid < dim) {
                s_buf[tid] = qwen4::to_f32(qwen4::from_f32<T>(x * s_inv * k_scale[tid]));
                v_dst[tid] = v_src[tid];
            }
            __syncthreads();
            if (tid < dim) {
                float out_v = s_buf[tid];
                if (tid < rotary) {
                    const float partner = (tid < half) ? -s_buf[tid + half] : s_buf[tid - half];
                    out_v = fmaf(s_buf[tid], qwen4::to_f32(c_row[tid]), partner * qwen4::to_f32(s_row[tid]));
                }
                k_dst[tid] = qwen4::from_f32<T>(out_v);
            }
            __syncthreads();
        }
        return;
    }

    if (b < heads + kv_heads + search_heads) {
        const int h = b - heads - kv_heads;
        for (int t = 0; t < v_tokens; ++t) {
            const T* p_row = proj + static_cast<size_t>(t) * proj_cols;
            const T* c_row = cos_in + static_cast<size_t>(t) * rotary;
            const T* s_row = sin_in + static_cast<size_t>(t) * rotary;
            const T* sq_src = p_row + q_total + 2 * kv_total + static_cast<size_t>(h) * search_dim;
            float* sq_dst = sq_out + (static_cast<size_t>(t) * search_heads + h) * search_dim;

            float x = (tid < search_dim) ? qwen4::to_f32(sq_src[tid]) : 0.0f;
            float sum = qwen4::block_reduce_sum(x * x);
            if (tid == 0) s_inv = 1.0f / sqrtf(sum / static_cast<float>(search_dim) + eps);
            __syncthreads();
            if (tid < search_dim) s_buf[tid] = qwen4::to_f32(qwen4::from_f32<T>(x * s_inv * sq_scale[tid]));
            __syncthreads();
            if (tid < search_dim) {
                float out_v = s_buf[tid];
                if (tid < rotary) {
                    const float partner = (tid < half) ? -s_buf[tid + half] : s_buf[tid - half];
                    out_v = fmaf(s_buf[tid], qwen4::to_f32(c_row[tid]), partner * qwen4::to_f32(s_row[tid]));
                }
                sq_dst[tid] = qwen4::to_f32(qwen4::from_f32<T>(out_v));
            }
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
            T val;
            if (j < search_dim) {
                val = sk_src[j];
            } else if (j < search_dim + rotary) {
                val = c_row[j - search_dim];
            } else {
                val = s_row[j - search_dim - rotary];
            }
            tail_dst[j] = val;
            commit_dst[j] = val;
        }
        __syncthreads();

        if ((pos_idx + 1) % group == 0) {
            float avg = 0.0f;
            if (tid < search_dim) {
                float acc = 0.0f;
                for (int r = 0; r < group; ++r) {
                    acc += qwen4::to_f32(tail[static_cast<size_t>(r) * tail_stride + tid]);
                }
                avg = acc / static_cast<float>(group);
            }
            float sum = qwen4::block_reduce_sum(avg * avg);
            if (tid == 0) s_inv = 1.0f / sqrtf(sum / static_cast<float>(search_dim) + eps);
            __syncthreads();

            if (tid < search_dim) {
                s_buf[tid] = qwen4::to_f32(qwen4::from_f32<T>(avg * s_inv * sk_scale[tid]));
            }
            __syncthreads();

            if (tid < search_dim) {
                float out_v = s_buf[tid];
                if (tid < rotary) {
                    const float c0 = qwen4::to_f32(tail[search_dim + tid]);
                    const float s0 = qwen4::to_f32(tail[search_dim + rotary + tid]);
                    const float partner = (tid < half) ? -s_buf[tid + half] : s_buf[tid - half];
                    out_v = fmaf(s_buf[tid], c0, partner * s0);
                }
                const int g_idx = pos_idx / group;
                index_slab[static_cast<size_t>(g_idx) * search_dim + tid] = qwen4::to_f32(qwen4::from_f32<T>(out_v));
            }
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
            for (int d = 0; d < search_dim; ++d) {
                dot = fmaf(qh[d], key[d], dot);
            }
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

    const float* sc_t = scores + static_cast<size_t>(t) * score_stride;
    int* out_t = out_indices + static_cast<size_t>(t) * max_groups;
    const int tid = threadIdx.x;

    __shared__ int s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_remaining;
    __shared__ int s_written;
    __shared__ int s_eq_needed;

    if (tid == 0) {
        s_prefix = 0u;
        s_remaining = max_groups;
        s_written = 0;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t prefix_mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        const uint32_t cur_prefix = s_prefix;

        s_hist[tid] = 0;
        __syncthreads();

        for (int g = tid; g < complete; g += blockDim.x) {
            const uint32_t key = mtp_float_to_ord_u32(sc_t[g]);
            if ((key & prefix_mask) == cur_prefix) {
                const uint32_t bucket = (key >> shift) & 0xffu;
                atomicAdd(&s_hist[bucket], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_remaining;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int c = s_hist[b];
                if (rem <= c) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            s_prefix = cur_prefix | (chosen << shift);
            s_remaining = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    if (tid == 0) {
        s_written = 0;
        s_eq_needed = s_remaining;
    }
    __syncthreads();

    // Single-pass ascending index emission matching graph_attn_indexer_topk_1tok_kernel bit-for-bit.
    for (int base = 0; base < complete; base += blockDim.x) {
        const int g = base + tid;
        const bool in_range = (g < complete);
        const uint32_t key = in_range ? mtp_float_to_ord_u32(sc_t[g]) : 0u;
        const int is_gt = (in_range && key > thresh) ? 1 : 0;
        const int is_eq = (in_range && key == thresh) ? 1 : 0;

        int eq_total = 0;
        const int eq_rank = mtp_block_exclusive_scan_256(is_eq, eq_total);
        const int need = s_eq_needed;
        const int take = (is_gt || (is_eq && eq_rank < need)) ? 1 : 0;

        int take_total = 0;
        const int take_rank = mtp_block_exclusive_scan_256(take, take_total);
        const int write_base = s_written;
        if (take) {
            const int dst = write_base + take_rank;
            if (dst < max_groups) out_t[dst] = g;
        }
        __syncthreads();
        if (tid == 0) {
            s_written = write_base + take_total;
            const int eq_taken = (eq_total < need) ? eq_total : need;
            s_eq_needed = need - eq_taken;
        }
        __syncthreads();
    }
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

    const int per_split = (attended + MTP_ATTN_SPLITS - 1) / MTP_ATTN_SPLITS;
    const int start_i = split * per_split;
    const int end_i = (start_i + per_split < attended) ? (start_i + per_split) : attended;

    const size_t split_base = (static_cast<size_t>(t) * MTP_ATTN_SPLITS + split) * heads + qh;
    if (start_i >= end_i) {
        if (lane == 0) partial_lse[split_base] = -INFINITY;
        for (int d = lane; d < dim; d += 32) {
            partial_out[split_base * dim + d] = 0.0f;
        }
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
    float* s_v = smem + MTP_ATTN_TILE_KV * dim;

    const float scale = rsqrtf(static_cast<float>(dim));
    const int tail_start = complete * group;
    const int sparse_sel_tokens = max_groups * group;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int tile_start = start_i; tile_start < end_i; tile_start += MTP_ATTN_TILE_KV) {
        const int tile_cnt = (tile_start + MTP_ATTN_TILE_KV <= end_i) ? MTP_ATTN_TILE_KV : (end_i - tile_start);

        for (int idx = threadIdx.x; idx < tile_cnt * dim; idx += blockDim.x) {
            const int r = idx / dim;
            const int d = idx % dim;
            const int a_pos = tile_start + r;
            int tok;
            if (!is_sparse) {
                tok = a_pos;
            } else if (a_pos < sparse_sel_tokens) {
                tok = sel_t[a_pos / group] * group + (a_pos % group);
            } else {
                tok = tail_start + (a_pos - sparse_sel_tokens);
            }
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
            dot = qwen4::warp_reduce_sum(dot);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;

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

    if (lane == 0) {
        partial_lse[split_base] = (l_val > 0.0f) ? (m_val + logf(l_val)) : -INFINITY;
    }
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
    const int d = threadIdx.x;
    if (d >= dim) return;

    const size_t t_base = static_cast<size_t>(t) * MTP_ATTN_SPLITS * heads;

    float m_max = -INFINITY;
    for (int s = 0; s < MTP_ATTN_SPLITS; ++s) {
        const float lse = partial_lse[t_base + static_cast<size_t>(s) * heads + h];
        if (lse > m_max) m_max = lse;
    }

    float denom = 0.0f;
    float acc = 0.0f;
    if (m_max > -INFINITY) {
        for (int s = 0; s < MTP_ATTN_SPLITS; ++s) {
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
    const float gate = sigmoid_f32(qwen4::to_f32(p_row[static_cast<size_t>(h) * 2 * dim + dim + d]));
    out[(static_cast<size_t>(t) * heads + h) * dim + d] = qwen4::from_f32<T>(attn_val * gate);
}

// ---------------------------------------------------------------- 5. Verify (T = V) Deduplicated MoE

template <typename T>
__global__ void verify_silu_mul_v_kernel(
    const T* __restrict__ gate_up,
    T* __restrict__ out,
    int inner,
    int v_tokens
) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= v_tokens || n >= inner) return;
    const T* row = gate_up + static_cast<size_t>(t) * 2 * inner;
    const float g = qwen4::to_f32(row[n]);
    const float u = qwen4::to_f32(row[inner + n]);
    out[static_cast<size_t>(t) * inner + n] = qwen4::from_f32<T>(silu_f32(g) * u);
}

// Exact FP32 softmax + top-K for all V tokens + deduplication of unique active experts.
// Grid = (1), Block = (256).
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
    __shared__ float s_max;
    __shared__ float s_inv_sum;
    __shared__ uint32_t picked_idx[32];
    __shared__ float picked_prob[32];

    for (int t = 0; t < v_tokens; ++t) {
        const T* row = router_sg + static_cast<size_t>(t) * stride;

        // 1. Max logit across num_experts
        float local_max = -INFINITY;
        for (int e = tid; e < num_experts; e += blockDim.x) {
            const float v = qwen4::to_f32(row[e]);
            if (v > local_max) local_max = v;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
        }
        if (lane == 0) smem_v[warp] = local_max;
        __syncthreads();
        if (tid == 0) {
            float m = -INFINITY;
            for (int w = 0; w < 8; ++w) m = fmaxf(m, smem_v[w]);
            s_max = m;
        }
        __syncthreads();
        const float row_max = s_max;

        // 2. Sum exp(logit - row_max)
        float local_sum = 0.0f;
        for (int e = tid; e < num_experts; e += blockDim.x) {
            const float v = qwen4::to_f32(row[e]);
            local_sum += isfinite(row_max) ? expf(v - row_max) : 0.0f;
        }
        local_sum = qwen4::block_reduce_sum(local_sum);
        if (tid == 0) s_inv_sum = (local_sum > 0.0f) ? (1.0f / local_sum) : 0.0f;
        __syncthreads();
        const float inv_sum = s_inv_sum;

        float cached_p = 0.0f;
        if (num_experts <= 256 && tid < num_experts) {
            const float raw = qwen4::to_f32(row[tid]);
            cached_p = isfinite(row_max) ? (expf(raw - row_max) * inv_sum) : 0.0f;
        }

        for (int k = 0; k < top_k; ++k) {
            float best_v = -INFINITY;
            int best_i = INT_MAX;
            if (num_experts <= 256) {
                if (tid < num_experts) {
                    bool taken = false;
                    for (int p = 0; p < k; ++p) {
                        if (picked_idx[p] == static_cast<uint32_t>(tid)) { taken = true; break; }
                    }
                    if (!taken) { best_v = cached_p; best_i = tid; }
                }
            } else {
                for (int e = tid; e < num_experts; e += blockDim.x) {
                    bool taken = false;
                    for (int p = 0; p < k; ++p) {
                        if (picked_idx[p] == static_cast<uint32_t>(e)) { taken = true; break; }
                    }
                    if (!taken) {
                        const float raw = qwen4::to_f32(row[e]);
                        const float prob = isfinite(row_max) ? (expf(raw - row_max) * inv_sum) : 0.0f;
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
            shared_w[t] = sigmoid_f32(qwen4::to_f32(row[num_experts]));
        }
        __syncthreads();
    }

    // Thread 0 deduplicates active experts across all V tokens (at most V * top_k <= 64 entries).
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

// Deduplicated single-HBM-read gate_up + SiLU kernel for V tokens.
// Zero dynamic SMEM, zero local-memory spills (specialized cnt==1/cnt==2 + compile-time unrolled cnt<=8).
// Grid = (ceil(inner / 8), V * top_k), Block = 256 (8 warps, 1 warp = 1 row).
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
    int top_k,
    int v_tokens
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

    const bool use_vec8 = (sizeof(T) == 2)
        && ((hidden & 7) == 0)
        && (((reinterpret_cast<uintptr_t>(w_g) | reinterpret_cast<uintptr_t>(w_u) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0);

    // Fast path 1: single token (~70% of unique experts) -> pure scalar registers, zero local memory!
    if (cnt == 1) {
        const int t0 = __ffs(mask) - 1;
        const int s0 = static_cast<int>(unique_slot[u * MTP_MAX_V + t0]);
        const T* x0 = x + static_cast<size_t>(t0) * hidden;
        float ag = 0.0f;
        float au = 0.0f;
        if constexpr (sizeof(T) == 2) {
            if (use_vec8) {
                const int n8 = hidden >> 3;
                const uint4* wg8 = reinterpret_cast<const uint4*>(w_g);
                const uint4* wu8 = reinterpret_cast<const uint4*>(w_u);
                const uint4* x8 = reinterpret_cast<const uint4*>(x0);
                for (int j = lane; j < n8; j += 32) {
                    const uint4 gv = wg8[j];
                    const uint4 uv = wu8[j];
                    const uint4 xv = x8[j];
                    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
                    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 xf = __bfloat1622float2(x2[c]);
                        const float2 gf = __bfloat1622float2(g2[c]);
                        const float2 uf = __bfloat1622float2(u2[c]);
                        ag = fmaf(xf.x, gf.x, ag);
                        ag = fmaf(xf.y, gf.y, ag);
                        au = fmaf(xf.x, uf.x, au);
                        au = fmaf(xf.y, uf.y, au);
                    }
                }
            } else {
                for (int j = lane; j < hidden; j += 32) {
                    const float xv = qwen4::to_f32(x0[j]);
                    ag = fmaf(xv, qwen4::to_f32(w_g[j]), ag);
                    au = fmaf(xv, qwen4::to_f32(w_u[j]), au);
                }
            }
        } else {
            for (int j = lane; j < hidden; j += 32) {
                const float xv = qwen4::to_f32(x0[j]);
                ag = fmaf(xv, qwen4::to_f32(w_g[j]), ag);
                au = fmaf(xv, qwen4::to_f32(w_u[j]), au);
            }
        }
        ag = qwen4::warp_reduce_sum(ag);
        au = qwen4::warp_reduce_sum(au);
        if (lane == 0) {
            inter[(static_cast<size_t>(t0) * top_k + s0) * inner + row] = qwen4::from_f32<T>(silu_f32(ag) * au);
        }
        return;
    }

    // Fast path 2: two tokens (~20% of unique experts) -> pure scalar registers, single HBM weight read!
    if (cnt == 2) {
        const int t0 = __ffs(mask) - 1;
        const int t1 = __ffs(mask & ~(1u << t0)) - 1;
        const int s0 = static_cast<int>(unique_slot[u * MTP_MAX_V + t0]);
        const int s1 = static_cast<int>(unique_slot[u * MTP_MAX_V + t1]);
        const T* x0 = x + static_cast<size_t>(t0) * hidden;
        const T* x1 = x + static_cast<size_t>(t1) * hidden;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        if constexpr (sizeof(T) == 2) {
            if (use_vec8) {
                const int n8 = hidden >> 3;
                const uint4* wg8 = reinterpret_cast<const uint4*>(w_g);
                const uint4* wu8 = reinterpret_cast<const uint4*>(w_u);
                const uint4* x0_8 = reinterpret_cast<const uint4*>(x0);
                const uint4* x1_8 = reinterpret_cast<const uint4*>(x1);
                for (int j = lane; j < n8; j += 32) {
                    const uint4 gv = wg8[j];
                    const uint4 uv = wu8[j];
                    const uint4 xv0 = x0_8[j];
                    const uint4 xv1 = x1_8[j];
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
            } else {
                for (int j = lane; j < hidden; j += 32) {
                    const float gv = qwen4::to_f32(w_g[j]);
                    const float uv = qwen4::to_f32(w_u[j]);
                    const float v0 = qwen4::to_f32(x0[j]);
                    const float v1 = qwen4::to_f32(x1[j]);
                    ag0 = fmaf(v0, gv, ag0); au0 = fmaf(v0, uv, au0);
                    ag1 = fmaf(v1, gv, ag1); au1 = fmaf(v1, uv, au1);
                }
            }
        } else {
            for (int j = lane; j < hidden; j += 32) {
                const float gv = qwen4::to_f32(w_g[j]);
                const float uv = qwen4::to_f32(w_u[j]);
                const float v0 = qwen4::to_f32(x0[j]);
                const float v1 = qwen4::to_f32(x1[j]);
                ag0 = fmaf(v0, gv, ag0); au0 = fmaf(v0, uv, au0);
                ag1 = fmaf(v1, gv, ag1); au1 = fmaf(v1, uv, au1);
            }
        }
        ag0 = qwen4::warp_reduce_sum(ag0); au0 = qwen4::warp_reduce_sum(au0);
        ag1 = qwen4::warp_reduce_sum(ag1); au1 = qwen4::warp_reduce_sum(au1);
        if (lane == 0) {
            inter[(static_cast<size_t>(t0) * top_k + s0) * inner + row] = qwen4::from_f32<T>(silu_f32(ag0) * au0);
            inter[(static_cast<size_t>(t1) * top_k + s1) * inner + row] = qwen4::from_f32<T>(silu_f32(ag1) * au1);
        }
        return;
    }

    // General path (3 <= cnt <= MTP_MAX_V): fully unrolled by compile-time bit index `t` -> 100% registers!
    float acc_g[MTP_MAX_V];
    float acc_u[MTP_MAX_V];
    #pragma unroll
    for (int t = 0; t < MTP_MAX_V; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    if constexpr (sizeof(T) == 2) {
        if (use_vec8) {
            const int n8 = hidden >> 3;
            const uint4* wg8 = reinterpret_cast<const uint4*>(w_g);
            const uint4* wu8 = reinterpret_cast<const uint4*>(w_u);
            for (int j = lane; j < n8; j += 32) {
                const uint4 gv = wg8[j];
                const uint4 uv = wu8[j];
                const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
                const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
                float2 gf[4], uf[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    gf[c] = __bfloat1622float2(g2[c]);
                    uf[c] = __bfloat1622float2(u2[c]);
                }
                #pragma unroll
                for (int t = 0; t < MTP_MAX_V; ++t) {
                    if (mask & (1u << t)) {
                        const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * hidden)[j];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float2 xf = __bfloat1622float2(x2[c]);
                            acc_g[t] = fmaf(xf.x, gf[c].x, acc_g[t]);
                            acc_g[t] = fmaf(xf.y, gf[c].y, acc_g[t]);
                            acc_u[t] = fmaf(xf.x, uf[c].x, acc_u[t]);
                            acc_u[t] = fmaf(xf.y, uf[c].y, acc_u[t]);
                        }
                    }
                }
            }
        } else {
            for (int j = lane; j < hidden; j += 32) {
                const float gv = qwen4::to_f32(w_g[j]);
                const float uv = qwen4::to_f32(w_u[j]);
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
    } else {
        for (int j = lane; j < hidden; j += 32) {
            const float gv = qwen4::to_f32(w_g[j]);
            const float uv = qwen4::to_f32(w_u[j]);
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

    (void)v_tokens;
    #pragma unroll
    for (int t = 0; t < MTP_MAX_V; ++t) {
        if (mask & (1u << t)) {
            const float g_sum = qwen4::warp_reduce_sum(acc_g[t]);
            const float u_sum = qwen4::warp_reduce_sum(acc_u[t]);
            if (lane == 0) {
                const int slot = static_cast<int>(unique_slot[u * MTP_MAX_V + t]);
                inter[(static_cast<size_t>(t) * top_k + slot) * inner + row] = qwen4::from_f32<T>(silu_f32(g_sum) * u_sum);
            }
        }
    }
}

// Deduplicated single-HBM-read down_proj kernel for V tokens.
// Zero dynamic SMEM, zero local-memory spills (specialized cnt==1/cnt==2 + compile-time unrolled cnt<=8).
// Grid = (ceil(hidden / 8), V * top_k), Block = 256 (8 warps, 1 warp = 1 row).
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
    int top_k,
    int v_tokens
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
    const bool use_vec8 = (sizeof(T) == 2)
        && ((inner & 7) == 0)
        && (((reinterpret_cast<uintptr_t>(w_d) | reinterpret_cast<uintptr_t>(inter)) & 15u) == 0);

    if (cnt == 1) {
        const int t0 = __ffs(mask) - 1;
        const int s0 = static_cast<int>(unique_slot[u * MTP_MAX_V + t0]);
        const T* in0 = inter + (static_cast<size_t>(t0) * top_k + s0) * inner;
        float acc = 0.0f;
        if constexpr (sizeof(T) == 2) {
            if (use_vec8) {
                const int n8 = inner >> 3;
                const uint4* wd8 = reinterpret_cast<const uint4*>(w_d);
                const uint4* x8 = reinterpret_cast<const uint4*>(in0);
                for (int j = lane; j < n8; j += 32) {
                    const uint4 dv = wd8[j];
                    const uint4 xv = x8[j];
                    const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&dv);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 xf = __bfloat1622float2(x2[c]);
                        const float2 df = __bfloat1622float2(d2[c]);
                        acc = fmaf(xf.x, df.x, acc);
                        acc = fmaf(xf.y, df.y, acc);
                    }
                }
            } else {
                for (int j = lane; j < inner; j += 32) {
                    acc = fmaf(qwen4::to_f32(in0[j]), qwen4::to_f32(w_d[j]), acc);
                }
            }
        } else {
            for (int j = lane; j < inner; j += 32) {
                acc = fmaf(qwen4::to_f32(in0[j]), qwen4::to_f32(w_d[j]), acc);
            }
        }
        acc = qwen4::warp_reduce_sum(acc);
        if (lane == 0) {
            part_out[(static_cast<size_t>(t0) * top_k + s0) * hidden + row] = qwen4::from_f32<T>(acc);
        }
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
        if constexpr (sizeof(T) == 2) {
            if (use_vec8) {
                const int n8 = inner >> 3;
                const uint4* wd8 = reinterpret_cast<const uint4*>(w_d);
                const uint4* x0_8 = reinterpret_cast<const uint4*>(in0);
                const uint4* x1_8 = reinterpret_cast<const uint4*>(in1);
                for (int j = lane; j < n8; j += 32) {
                    const uint4 dv = wd8[j];
                    const uint4 xv0 = x0_8[j];
                    const uint4 xv1 = x1_8[j];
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
            } else {
                for (int j = lane; j < inner; j += 32) {
                    const float dv = qwen4::to_f32(w_d[j]);
                    acc0 = fmaf(qwen4::to_f32(in0[j]), dv, acc0);
                    acc1 = fmaf(qwen4::to_f32(in1[j]), dv, acc1);
                }
            }
        } else {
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
        } else {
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
    } else {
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

    (void)v_tokens;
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
        const float w = top_w[t_base + k];
        const float v = qwen4::to_f32(part_out[(t_base + k) * hidden + d]);
        sum = fmaf(w, v, sum);
    }
    out[static_cast<size_t>(t) * hidden + d] = qwen4::from_f32<T>(sum);
}

// ---------------------------------------------------------------- 6. Verify Argmax (V rows)

template <typename T>
__global__ void verify_argmax_v_kernel(
    const T* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    int vocab,
    int v_tokens
) {
    const int t = blockIdx.x;
    if (t >= v_tokens) return;
    const T* row = logits + static_cast<size_t>(t) * vocab;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float best_v = -INFINITY;
    int best_i = INT_MAX;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = qwen4::to_f32(row[i]);
        if (mtp_better_score(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    mtp_warp_reduce_argmax(best_v, best_i);
    __shared__ float smem_v[8];
    __shared__ int smem_i[8];
    if (lane == 0) { smem_v[warp] = best_v; smem_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? smem_v[lane] : -INFINITY;
        int wi = (lane < 8) ? smem_i[lane] : INT_MAX;
        mtp_warp_reduce_argmax(wv, wi);
        if (lane == 0) out_ids[t] = (wi >= 0 && wi < vocab) ? static_cast<uint32_t>(wi) : 0u;
    }
}

// ---------------------------------------------------------------- 7. Zero-Weight-Read Prefix Commit Rollback

// Replays steps [start_step, end_step) across ALL `num_rec` GDN layers in ONE kernel launch!
// Grid = (num_rec * heads, ceil(vd / 16)), Block = (16, 16) = 256.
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

    const int v_base = blockIdx.y * 16;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int v = v_base + tx;

    float* state = reinterpret_cast<float*>(dst_active_buf + rec_mem_offsets[r]);
    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(kd) * static_cast<size_t>(vd);
    const size_t step_stride = static_cast<size_t>(kd + vd + 2);
    const size_t layer_stride = static_cast<size_t>(v_stride_tokens) * heads * step_stride;

    float s_reg[8];
    if (v < vd) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = ty + m * 16;
            s_reg[m] = (k < kd) ? state[h_off + static_cast<size_t>(k) * vd + v] : 0.0f;
        }
    }

    __shared__ float s_k[128];
    __shared__ float s_g;
    __shared__ float s_beta;
    __shared__ float s_red[16][17];
    __shared__ float s_written[16];

    for (int t = start_step; t < end_step; ++t) {
        const float* c_src = commit_gdn_steps + r * layer_stride + (static_cast<size_t>(t) * heads + h) * step_stride;
        if (tid < kd) s_k[tid] = c_src[tid];
        if (tid == 0) {
            s_g = c_src[kd + vd];
            s_beta = c_src[kd + vd + 1];
        }
        __syncthreads();

        const float g = s_g;
        float pred_part = 0.0f;
        if (v < vd) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int k = ty + m * 16;
                if (k < kd) {
                    const float sk = g * s_reg[m];
                    s_reg[m] = sk;
                    pred_part = fmaf(s_k[k], sk, pred_part);
                }
            }
        }
        s_red[ty][tx] = pred_part;
        __syncthreads();

        if (ty == 0 && v < vd) {
            float pred = 0.0f;
            #pragma unroll
            for (int row = 0; row < 16; ++row) pred += s_red[row][tx];
            s_written[tx] = s_beta * (c_src[kd + v] - pred);
        }
        __syncthreads();

        if (v < vd) {
            const float w = s_written[tx];
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int k = ty + m * 16;
                if (k < kd) s_reg[m] = fmaf(s_k[k], w, s_reg[m]);
            }
        }
        __syncthreads();
    }

    if (v < vd) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = ty + m * 16;
            if (k < kd) state[h_off + static_cast<size_t>(k) * vd + v] = s_reg[m];
        }
    }
}

// Replays conv[0..num_rec], ngram_conv, attn_tail[0..num_attn], last_hidden, and pending_h for [start_step, end_step).
// Grid = (num_rec + num_attn + 2), Block = (256).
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

    // 1. Recurrent conv buffers (blocks 0 .. num_rec - 1)
    if (b < num_rec) {
        if (rec_conv_keep <= 0) return;
        T* conv = reinterpret_cast<T*>(dst_active_buf + rec_conv_offsets[b]);
        const T* src_layer = commit_gdn_qkv + static_cast<size_t>(b) * v_stride_tokens * rec_qkv_dim;
        for (int c = tid; c < rec_qkv_dim; c += blockDim.x) {
            T hist[8 + MTP_MAX_V];
            for (int j = 0; j < rec_conv_keep; ++j) hist[j] = conv[static_cast<size_t>(j) * rec_qkv_dim + c];
            for (int s = 0; s < n_steps; ++s) {
                hist[rec_conv_keep + s] = src_layer[static_cast<size_t>(start_step + s) * rec_qkv_dim + c];
            }
            for (int j = 0; j < rec_conv_keep; ++j) conv[static_cast<size_t>(j) * rec_qkv_dim + c] = hist[n_steps + j];
        }
        return;
    }

    // 2. Attention tail buffers (blocks num_rec .. num_rec + num_attn - 1)
    if (b < num_rec + num_attn) {
        const int a = b - num_rec;
        T* tail = reinterpret_cast<T*>(dst_active_buf + attn_tail_offsets[a]);
        const T* src_layer = commit_attn_sk_cs + static_cast<size_t>(a) * v_stride_tokens * attn_tail_stride;
        for (int s = 0; s < n_steps; ++s) {
            const int t = start_step + s;
            const int slot = (base_past_len + t) % attn_group;
            T* dst = tail + static_cast<size_t>(slot) * attn_tail_stride;
            const T* src = src_layer + static_cast<size_t>(t) * attn_tail_stride;
            for (int j = tid; j < attn_tail_stride; j += blockDim.x) dst[j] = src[j];
        }
        return;
    }

    // 3. Layer-1 Ngram conv buffer (block num_rec + num_attn)
    if (b == num_rec + num_attn) {
        if (!has_ngram || ngram_keep <= 0) return;
        T* nconv = reinterpret_cast<T*>(dst_active_buf + ngram_conv_offset);
        for (int c = tid; c < wide; c += blockDim.x) {
            T hist[16 + MTP_MAX_V];
            for (int j = 0; j < ngram_keep; ++j) hist[j] = nconv[static_cast<size_t>(j) * wide + c];
            for (int s = 0; s < n_steps; ++s) {
                hist[ngram_keep + s] = commit_ngram_cin[static_cast<size_t>(start_step + s) * wide + c];
            }
            for (int j = 0; j < ngram_keep; ++j) nconv[static_cast<size_t>(j) * wide + c] = hist[n_steps + j];
        }
        return;
    }

    // 4. last_hidden & pending_h (block num_rec + num_attn + 1)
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

template <typename T>
int launch_verify_attn_v(
    const MtpVerifyParams* params,
    const T* proj, const T* cos_in, const T* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    T* scratch_q, float* scratch_sq, float* scratch_scores, int* scratch_sel,
    float* scratch_lse, float* scratch_part_out,
    T* k_slab, T* v_slab, float* index_slab, T* tail, T* commit_sk_cs,
    T* out,
    int heads, int kv_heads, int dim, int search_heads, int search_dim, int rotary,
    int limit, int group, int score_stride, int v_tokens, float eps, cudaStream_t stream
) {
    const int max_groups = limit / group;
    const int proj_cols = heads * 2 * dim + 2 * kv_heads * dim + (search_heads + 1) * search_dim;

    const int prep_blocks = heads + kv_heads + search_heads + 1;
    verify_attn_prep_v_kernel<T><<<prep_blocks, 256, 0, stream>>>(
        params, proj, cos_in, sin_in, q_scale, k_scale, sq_scale, sk_scale,
        scratch_q, scratch_sq, k_slab, v_slab, index_slab, tail, commit_sk_cs,
        heads, kv_heads, dim, search_heads, search_dim, rotary, group, v_tokens, eps
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    verify_attn_indexer_score_v_kernel<<<dim3(MTP_SCORE_BLOCKS, v_tokens), 256, 0, stream>>>(
        params, scratch_sq, index_slab, scratch_scores,
        search_heads, search_dim, group, max_groups, score_stride, v_tokens
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    verify_attn_indexer_topk_v_kernel<<<v_tokens, 256, 0, stream>>>(
        params, scratch_scores, scratch_sel, group, max_groups, score_stride, v_tokens
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const int share = heads / kv_heads;
    const int split_threads = share * 32;
    const size_t smem_bytes = static_cast<size_t>(2 * MTP_ATTN_TILE_KV * dim) * sizeof(float);
    verify_attn_sparse_splitk_v_kernel<T><<<dim3(MTP_ATTN_SPLITS, kv_heads, v_tokens), split_threads, smem_bytes, stream>>>(
        params, scratch_q, k_slab, v_slab, scratch_sel, scratch_lse, scratch_part_out,
        heads, kv_heads, dim, group, max_groups, v_tokens
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const int comb_threads = mtp_next_pow2_clamped(dim);
    verify_attn_combine_gate_v_kernel<T><<<dim3(heads, v_tokens), comb_threads, 0, stream>>>(
        scratch_lse, scratch_part_out, proj, out, heads, dim, proj_cols, v_tokens
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_verify_moe_v(
    const T* x, const T* router_sg,
    const T* gate_up, const T* down,
    const T* shared_gu_out, const T* shared_out,
    T* shared_inter,
    uint32_t* top_idx, float* top_w, float* shared_w,
    uint32_t* unique_e, uint32_t* unique_mask, uint8_t* unique_slot, int32_t* num_unique,
    T* inter, T* part_out, T* out,
    int hidden, int inner, int num_experts, int top_k, int v_tokens, cudaStream_t stream
) {
    (void)shared_gu_out;
    (void)shared_inter;
    verify_moe_route_group_v_kernel<T><<<1, 256, 0, stream>>>(
        router_sg, top_idx, top_w, shared_w, unique_e, unique_mask, unique_slot, num_unique,
        num_experts, top_k, v_tokens
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const int max_u = v_tokens * top_k;
    verify_moe_gate_up_silu_v_kernel<T><<<dim3((inner + 7) / 8, max_u), 256, 0, stream>>>(
        x, gate_up, unique_e, unique_mask, unique_slot, num_unique, inter,
        hidden, inner, top_k, v_tokens
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    verify_moe_down_v_kernel<T><<<dim3((hidden + 7) / 8, max_u), 256, 0, stream>>>(
        inter, down, unique_e, unique_mask, unique_slot, num_unique, part_out,
        hidden, inner, top_k, v_tokens
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    verify_moe_reduce_v_kernel<T><<<dim3((hidden + 255) / 256, v_tokens), 256, 0, stream>>>(
        part_out, top_w, shared_out, shared_w, out, hidden, top_k, v_tokens
    );
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

// General M >= 1 row-major GEMM: Y[M, N] = X[M, K] @ W^T (trans_w=1) or X[M, K] @ W (trans_w=0).
int qwen4_cublas_gemm(
    void* handle, int trans_w, const void* x, const void* w, void* y,
    int m, int n, int k, int is_bf16
) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cudaDataType_t dt = is_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    const cublasOperation_t op_a = trans_w ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int lda = trans_w ? k : n;
    cublasStatus_t st = cublasGemmEx(
        reinterpret_cast<cublasHandle_t>(handle),
        op_a, CUBLAS_OP_N,
        n, m, k,
        &alpha,
        w, dt, lda,
        x, dt, k,
        &beta,
        y, dt, n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT
    );
    return static_cast<int>(st);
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
        reinterpret_cast<DecodeStepParams*>(step_params_out), e_norm_out, h_norm_out, cos_out, sin_out,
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
        reinterpret_cast<DecodeStepParams*>(step_params_out), e_norm_out, h_norm_out, cos_out, sin_out,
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
        reinterpret_cast<DecodeStepParams*>(step_params_out), e_norm_out, h_norm_out, cos_out, sin_out,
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
        reinterpret_cast<DecodeStepParams*>(step_params_out), e_norm_out, h_norm_out, cos_out, sin_out,
        hidden, hc_count, rotary, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_mtp_fuse_add_f32(const float* e_proj, const float* h_proj, float* out, int hidden, int wide, cudaStream_t stream) {
    mtp_fuse_add_kernel<float><<<(wide + 255) / 256, 256, 0, stream>>>(e_proj, h_proj, out, hidden, wide);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_mtp_fuse_add_bf16(
    const __nv_bfloat16* e_proj, const __nv_bfloat16* h_proj, __nv_bfloat16* out,
    int hidden, int wide, cudaStream_t stream
) {
    mtp_fuse_add_kernel<__nv_bfloat16><<<(wide + 255) / 256, 256, 0, stream>>>(e_proj, h_proj, out, hidden, wide);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_verify_embed_rope_v_f32(
    const void* params, const float* embed_table, const int32_t* inv_axis, const float* inv_freq,
    float* h_out, float* cos_out, float* sin_out,
    int hidden, int hc_count, int rotary, int v_tokens, cudaStream_t stream
) {
    const int wide = hc_count * hidden;
    verify_embed_rope_v_kernel<float><<<dim3((wide + 255) / 256, v_tokens), 256, 0, stream>>>(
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
    const int wide = hc_count * hidden;
    verify_embed_rope_v_kernel<__nv_bfloat16><<<dim3((wide + 255) / 256, v_tokens), 256, 0, stream>>>(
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
    const int qkv_dim = 2 * key_heads * kd + heads * vd;
    const int z_dim = heads * vd;
    const int proj_cols = qkv_dim + z_dim + 2 * heads;
    verify_gdn_conv_save_v_kernel<float><<<(qkv_dim + 255) / 256, 256, 0, stream>>>(
        proj, past_inout, conv_w, mixed_f32, commit_qkv, proj_cols, qkv_dim, kernel_size, v_tokens
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    verify_gdn_state_v_kernel<float><<<dim3(heads, (vd + 15) / 16), dim3(16, 16), 0, stream>>>(
        mixed_f32, proj, decay_w, dt_bias, state_inout, y_f32, commit_steps,
        proj_cols, qkv_dim, key_heads, heads, kd, vd, qkv_dim + z_dim, qkv_dim + z_dim + heads, v_tokens
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    verify_gdn_epilogue_v_kernel<float><<<dim3(heads, v_tokens), mtp_next_pow2_clamped(vd), 0, stream>>>(
        y_f32, proj, norm_w, gated_out, proj_cols, qkv_dim, heads, vd, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_verify_gdn_v_bf16(
    const __nv_bfloat16* proj, __nv_bfloat16* past_inout, const __nv_bfloat16* conv_w,
    const float* decay_w, const float* dt_bias, const float* norm_w,
    float* state_inout, float* mixed_f32, float* y_f32, __nv_bfloat16* gated_out,
    __nv_bfloat16* commit_qkv, float* commit_steps,
    int key_heads, int heads, int kd, int vd, int kernel_size, int v_tokens, float eps, cudaStream_t stream
) {
    const int qkv_dim = 2 * key_heads * kd + heads * vd;
    const int z_dim = heads * vd;
    const int proj_cols = qkv_dim + z_dim + 2 * heads;
    verify_gdn_conv_save_v_kernel<__nv_bfloat16><<<(qkv_dim + 255) / 256, 256, 0, stream>>>(
        proj, past_inout, conv_w, mixed_f32, commit_qkv, proj_cols, qkv_dim, kernel_size, v_tokens
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    verify_gdn_state_v_kernel<__nv_bfloat16><<<dim3(heads, (vd + 15) / 16), dim3(16, 16), 0, stream>>>(
        mixed_f32, proj, decay_w, dt_bias, state_inout, y_f32, commit_steps,
        proj_cols, qkv_dim, key_heads, heads, kd, vd, qkv_dim + z_dim, qkv_dim + z_dim + heads, v_tokens
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    verify_gdn_epilogue_v_kernel<__nv_bfloat16><<<dim3(heads, v_tokens), mtp_next_pow2_clamped(vd), 0, stream>>>(
        y_f32, proj, norm_w, gated_out, proj_cols, qkv_dim, heads, vd, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_verify_attn_v_f32(
    const void* params,
    const float* proj, const float* cos_in, const float* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    float* scratch_q, float* scratch_sq, float* scratch_scores, int* scratch_sel,
    float* scratch_lse, float* scratch_part_out,
    float* k_slab, float* v_slab, float* index_slab, float* tail, float* commit_sk_cs,
    float* out,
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

int qwen4_verify_silu_mul_v_bf16(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out, int inner, int v_tokens, cudaStream_t stream
) {
    verify_silu_mul_v_kernel<__nv_bfloat16><<<dim3((inner + 255) / 256, v_tokens), 256, 0, stream>>>(gate_up, out, inner, v_tokens);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_verify_moe_v_f32(
    const float* x, const float* router_sg, const float* gate_up, const float* down,
    const float* shared_out,
    uint32_t* top_idx, float* top_w, float* shared_w,
    uint32_t* unique_e, uint32_t* unique_mask, uint8_t* unique_slot, int32_t* num_unique,
    float* inter, float* part_out, float* out,
    int hidden, int inner, int num_experts, int top_k, int v_tokens, cudaStream_t stream
) {
    return launch_verify_moe_v<float>(
        x, router_sg, gate_up, down, nullptr, shared_out, nullptr,
        top_idx, top_w, shared_w, unique_e, unique_mask, unique_slot, num_unique,
        inter, part_out, out, hidden, inner, num_experts, top_k, v_tokens, stream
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
        x, router_sg, gate_up, down, nullptr, shared_out, nullptr,
        top_idx, top_w, shared_w, unique_e, unique_mask, unique_slot, num_unique,
        inter, part_out, out, hidden, inner, num_experts, top_k, v_tokens, stream
    );
}

int qwen4_verify_argmax_v_f32(const float* logits, uint32_t* out_ids, int vocab, int v_tokens, cudaStream_t stream) {
    verify_argmax_v_kernel<float><<<v_tokens, 256, 0, stream>>>(logits, out_ids, vocab, v_tokens);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_verify_argmax_v_bf16(
    const __nv_bfloat16* logits, uint32_t* out_ids, int vocab, int v_tokens, cudaStream_t stream
) {
    verify_argmax_v_kernel<__nv_bfloat16><<<v_tokens, 256, 0, stream>>>(logits, out_ids, vocab, v_tokens);
    return static_cast<int>(cudaGetLastError());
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
    if (start_step >= end_step) return 0;
    if (num_rec > 0) {
        commit_gdn_range_kernel<<<dim3(num_rec * heads, (vd + 15) / 16), dim3(16, 16), 0, stream>>>(
            dst_active_buf, rec_mem_offsets, commit_gdn_steps,
            num_rec, heads, kd, vd, v_stride_tokens, start_step, end_step
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    commit_aux_range_kernel<float><<<num_rec + num_attn + 2, 256, 0, stream>>>(
        dst_active_buf, rec_conv_offsets, attn_tail_offsets,
        ngram_conv_offset, last_hidden_offset, pending_h_offset,
        commit_gdn_qkv, commit_ngram_cin, commit_attn_sk_cs, commit_last_hidden, commit_pending_h,
        num_rec, num_attn, has_ngram, rec_conv_keep, rec_qkv_dim,
        ngram_keep, wide, hidden, attn_group, attn_tail_stride,
        v_stride_tokens, base_past_len, start_step, end_step
    );
    return static_cast<int>(cudaGetLastError());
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
    if (start_step >= end_step) return 0;
    if (num_rec > 0) {
        commit_gdn_range_kernel<<<dim3(num_rec * heads, (vd + 15) / 16), dim3(16, 16), 0, stream>>>(
            dst_active_buf, rec_mem_offsets, commit_gdn_steps,
            num_rec, heads, kd, vd, v_stride_tokens, start_step, end_step
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    commit_aux_range_kernel<__nv_bfloat16><<<num_rec + num_attn + 2, 256, 0, stream>>>(
        dst_active_buf, rec_conv_offsets, attn_tail_offsets,
        ngram_conv_offset, last_hidden_offset, pending_h_offset,
        commit_gdn_qkv, commit_ngram_cin, commit_attn_sk_cs, commit_last_hidden, commit_pending_h,
        num_rec, num_attn, has_ngram, rec_conv_keep, rec_qkv_dim,
        ngram_keep, wide, hidden, attn_group, attn_tail_stride,
        v_stride_tokens, base_past_len, start_step, end_step
    );
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
