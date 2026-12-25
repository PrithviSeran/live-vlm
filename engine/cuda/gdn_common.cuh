#pragma once

#include "common.cuh"

namespace qwen4 {

// Coalesced HBM -> register load of S[h, kd, vd] for a (16, 16) block (kd <= 128).
__device__ __forceinline__ void gdn_load_state_16x16(
    const float* __restrict__ state_in,
    size_t h_off,
    int kd,
    int vd,
    int v,
    int ty,
    float s_reg[8]
) {
    if (v < vd) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = ty + m * 16;
            s_reg[m] = (k < kd) ? state_in[h_off + static_cast<size_t>(k) * vd + v] : 0.0f;
        }
    }
}

// Coalesced register -> HBM store of S[h, kd, vd] for a (16, 16) block (kd <= 128).
__device__ __forceinline__ void gdn_store_state_16x16(
    float* __restrict__ state_out,
    size_t h_off,
    int kd,
    int vd,
    int v,
    int ty,
    const float s_reg[8]
) {
    if (v < vd) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = ty + m * 16;
            if (k < kd) {
                state_out[h_off + static_cast<size_t>(k) * vd + v] = s_reg[m];
            }
        }
    }
}

// L2-normalizes q, k and computes scalar decay g & write gate beta for one token in a (16, 16) block.
// Preserves exact sequential 8-warp sum order for bit-identical FP32 rounding.
template <typename T>
__device__ __forceinline__ void gdn_prep_qk_gb_16x16(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const T* __restrict__ p_row,
    const float* __restrict__ decay_w,
    const float* __restrict__ dt_bias,
    int h,
    int kd,
    int a_offset,
    int b_offset,
    int tid,
    float s_q[128],
    float s_k[128],
    float& s_g,
    float& s_beta
) {
    __shared__ float s_q_sq_warp[8];
    __shared__ float s_k_sq_warp[8];
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;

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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    q_sq = warp_reduce_sum(q_sq);
    k_sq = warp_reduce_sum(k_sq);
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
        const float a_val = to_f32(p_row[a_offset + h]);
        const float b_val = to_f32(p_row[b_offset + h]);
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
}

// Single rank-1 DeltaNet update on register-resident S_reg[8] in a (16, 16) block.
// When `ComputeY` is true, also computes and writes `y_dst[v] = q^T S_new[:, v]`.
template <bool ComputeY>
__device__ __forceinline__ void gdn_rank1_step_16x16(
    float s_reg[8],
    const float s_q[128],
    const float s_k[128],
    const float* __restrict__ v_row,
    float g,
    float beta,
    int kd,
    int vd,
    int tx,
    int ty,
    int v,
    float* __restrict__ y_dst
) {
    __shared__ float s_red[16][17];
    __shared__ float s_written[16];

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
        s_written[tx] = beta * (v_row[v] - pred);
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
                if constexpr (ComputeY) {
                    y_part = fmaf(s_q[k], sn, y_part);
                }
            }
        }
    }
    if constexpr (ComputeY) {
        s_red[ty][tx] = y_part;
        __syncthreads();
        if (ty == 0 && v < vd) {
            float y_val = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                y_val += s_red[r][tx];
            }
            y_dst[v] = y_val;
        }
    }
}

}  // namespace qwen4
