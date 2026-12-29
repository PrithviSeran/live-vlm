#pragma once

#include "common.cuh"

namespace qwen4 {

__device__ __forceinline__ bool is_aligned8(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

// Coalesced 128-byte (16 tx * float2 = 32 vd cols) HBM -> register load of S[h, kd, vd] for a (16, 16) block (kd <= 128).
__device__ __forceinline__ void gdn_load_state_16x32(
    const float* __restrict__ state_in,
    size_t h_off,
    int kd,
    int vd,
    int v0,
    int ty,
    float2 s_reg[8]
) {
    const bool vec2 = ((vd & 1) == 0) && is_aligned8(state_in + h_off);
    if (vec2 && v0 < vd) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = ty + m * 16;
            if (k < kd) {
                s_reg[m] = *reinterpret_cast<const float2*>(state_in + h_off + static_cast<size_t>(k) * vd + v0);
            } else {
                s_reg[m] = make_float2(0.0f, 0.0f);
            }
        }
    } else if (v0 < vd) {
        const bool has_v1 = (v0 + 1 < vd);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = ty + m * 16;
            if (k < kd) {
                const size_t off = h_off + static_cast<size_t>(k) * vd + v0;
                s_reg[m] = make_float2(state_in[off], has_v1 ? state_in[off + 1] : 0.0f);
            } else {
                s_reg[m] = make_float2(0.0f, 0.0f);
            }
        }
    } else {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            s_reg[m] = make_float2(0.0f, 0.0f);
        }
    }
}

// Coalesced 128-byte (16 tx * float2 = 32 vd cols) register -> HBM store of S[h, kd, vd] for a (16, 16) block (kd <= 128).
__device__ __forceinline__ void gdn_store_state_16x32(
    float* __restrict__ state_out,
    size_t h_off,
    int kd,
    int vd,
    int v0,
    int ty,
    const float2 s_reg[8]
) {
    const bool vec2 = ((vd & 1) == 0) && is_aligned8(state_out + h_off);
    if (vec2 && v0 < vd) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = ty + m * 16;
            if (k < kd) {
                *reinterpret_cast<float2*>(state_out + h_off + static_cast<size_t>(k) * vd + v0) = s_reg[m];
            }
        }
    } else if (v0 < vd) {
        const bool has_v1 = (v0 + 1 < vd);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = ty + m * 16;
            if (k < kd) {
                const size_t off = h_off + static_cast<size_t>(k) * vd + v0;
                state_out[off] = s_reg[m].x;
                if (has_v1) state_out[off + 1] = s_reg[m].y;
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

// Single rank-1 DeltaNet update on register-resident float2 S_reg[8] in a (16, 16) block (32 vd cols/block).
// Uses warp-assisted 4-step parallel tree reduction across ty = 0..15 (1 __syncthreads() per reduction).
// When `ComputeY` is true, also computes and writes `y_dst[v0..v0+1] = q^T S_new[:, v0..v0+1]`.
template <bool ComputeY>
__device__ __forceinline__ void gdn_rank1_step_16x32(
    float2 s_reg[8],
    const float s_q[128],
    const float s_k[128],
    const float* __restrict__ v_row,
    float g,
    float beta,
    int kd,
    int vd,
    int tx,
    int ty,
    int v0,
    float* __restrict__ y_dst
) {
    __shared__ float2 s_red[8][17];
    __shared__ float2 s_written[16];
    const int tid = ty * 16 + tx;
    const bool has_v1 = (v0 + 1 < vd);

    float2 pred_part = make_float2(0.0f, 0.0f);
    if (v0 < vd) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = ty + m * 16;
            if (k < kd) {
                const float2 sk = make_float2(g * s_reg[m].x, g * s_reg[m].y);
                s_reg[m] = sk;
                const float kk = s_k[k];
                pred_part.x = fmaf(kk, sk.x, pred_part.x);
                pred_part.y = fmaf(kk, sk.y, pred_part.y);
            }
        }
    }

    // Step 1: fold adjacent ty pairs (2w, 2w+1) inside each warp via xor-16 shuffle.
    pred_part.x += __shfl_xor_sync(0xffffffffu, pred_part.x, 16);
    pred_part.y += __shfl_xor_sync(0xffffffffu, pred_part.y, 16);
    if ((ty & 1) == 0) {
        s_red[ty >> 1][tx] = pred_part;
    }
    __syncthreads();

    // Steps 2-4: parallel tree reduction across the 8 warp sums inside warp 0 (ty == 0 & ty == 1).
    if (tid < 32) {
        const int base_w = ty * 4;
        const float2 a = s_red[base_w][tx];
        const float2 b = s_red[base_w + 1][tx];
        const float2 c = s_red[base_w + 2][tx];
        const float2 d = s_red[base_w + 3][tx];
        float sx = (a.x + b.x) + (c.x + d.x);
        float sy = (a.y + b.y) + (c.y + d.y);
        sx += __shfl_xor_sync(0xffffffffu, sx, 16);
        sy += __shfl_xor_sync(0xffffffffu, sy, 16);
        if (ty == 0 && v0 < vd) {
            const float w0 = beta * (v_row[v0] - sx);
            const float w1 = has_v1 ? (beta * (v_row[v0 + 1] - sy)) : 0.0f;
            s_written[tx] = make_float2(w0, w1);
        }
    }
    __syncthreads();

    float2 y_part = make_float2(0.0f, 0.0f);
    if (v0 < vd) {
        const float2 w = s_written[tx];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = ty + m * 16;
            if (k < kd) {
                const float kk = s_k[k];
                const float2 sn = make_float2(fmaf(kk, w.x, s_reg[m].x), fmaf(kk, w.y, s_reg[m].y));
                s_reg[m] = sn;
                if constexpr (ComputeY) {
                    const float qk = s_q[k];
                    y_part.x = fmaf(qk, sn.x, y_part.x);
                    y_part.y = fmaf(qk, sn.y, y_part.y);
                }
            }
        }
    }

    if constexpr (ComputeY) {
        y_part.x += __shfl_xor_sync(0xffffffffu, y_part.x, 16);
        y_part.y += __shfl_xor_sync(0xffffffffu, y_part.y, 16);
        if ((ty & 1) == 0) {
            s_red[ty >> 1][tx] = y_part;
        }
        __syncthreads();
        if (tid < 32) {
            const int base_w = ty * 4;
            const float2 a = s_red[base_w][tx];
            const float2 b = s_red[base_w + 1][tx];
            const float2 c = s_red[base_w + 2][tx];
            const float2 d = s_red[base_w + 3][tx];
            float sx = (a.x + b.x) + (c.x + d.x);
            float sy = (a.y + b.y) + (c.y + d.y);
            sx += __shfl_xor_sync(0xffffffffu, sx, 16);
            sy += __shfl_xor_sync(0xffffffffu, sy, 16);
            if (ty == 0 && v0 < vd) {
                y_dst[v0] = sx;
                if (has_v1) y_dst[v0 + 1] = sy;
            }
        }
        __syncthreads();
    }
}

}  // namespace qwen4
