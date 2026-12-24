#include "common.cuh"

#include <math.h>
#include <stddef.h>

namespace {

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

// ---------------------------------------------------------------- Decode (T = 1)

// Kernel 1 (T = 1): Causal depthwise conv1d (dilation=1) + SiLU -> mixed_f32[qkv_dim], plus new_past[keep, qkv_dim].
// Handles keep == 0 (kernel == 1) safely when past_in / past_out are nullptr, and is safe when past_in == past_out.
template <typename T>
__global__ void gdn_conv1d_silu_decode_kernel(
    const T* __restrict__ proj,
    const T* past_in,
    const T* __restrict__ conv_w,
    float* __restrict__ mixed_f32,
    T* past_out,
    int qkv_dim,
    int kernel_size
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= qkv_dim) return;

    const int keep = kernel_size - 1;
    const T x_cur = proj[c];
    float acc = qwen4::to_f32(x_cur) * qwen4::to_f32(conv_w[static_cast<size_t>(keep) * qkv_dim + c]);
    T p_reg[8];
    for (int j = 0; j < keep; ++j) {
        const size_t idx = static_cast<size_t>(j) * qkv_dim + c;
        const T p = past_in[idx];
        if (j < 8) p_reg[j] = p;
        acc = fmaf(qwen4::to_f32(p), qwen4::to_f32(conv_w[idx]), acc);
    }
    mixed_f32[c] = silu_f32(acc);

    if (keep > 0 && past_out != nullptr) {
        for (int r = 0; r < keep - 1; ++r) {
            const T next_val = (r + 1 < 8)
                ? p_reg[r + 1]
                : past_in[static_cast<size_t>(r + 1) * qkv_dim + c];
            past_out[static_cast<size_t>(r) * qkv_dim + c] = next_val;
        }
        past_out[static_cast<size_t>(keep - 1) * qkv_dim + c] = x_cur;
    }
}

// Kernel 2 (T = 1): Fused Q/K L2-norm + GQA expand + decay/beta + FP32 rank-1 DeltaNet state update.
// Grid: (heads, ceil(vd / 16)), Block: (16, 16) = 256 threads.
// Requires kd <= 128 (covers tiny kd=16 and Qwen4 kd=128 with <= 8 floats/thread in registers).
// state_in and state_out may alias (in-place safe in P2.5/P2.6) or be distinct (snapshot-safe in P2.4).
template <typename T>
__global__ void gdn_delta_rule_decode_kernel(
    const float* __restrict__ mixed_f32,
    const T* __restrict__ proj,
    const float* __restrict__ decay_w,
    const float* __restrict__ dt_bias,
    const float* state_in,
    float* state_out,
    float* __restrict__ y_out,
    int key_heads,
    int heads,
    int kd,
    int vd,
    int a_offset,
    int b_offset
) {
    const int h = blockIdx.x;
    const int v_base = blockIdx.y * 16;
    const int tx = threadIdx.x;  // 0..15 along vd (coalesced!)
    const int ty = threadIdx.y;  // 0..15 along kd
    const int tid = ty * 16 + tx;
    const int v = v_base + tx;

    const int share = heads / key_heads;
    const int kh = h / share;
    const int keys_total = key_heads * kd;
    const float* q_raw = mixed_f32 + static_cast<size_t>(kh) * kd;
    const float* k_raw = mixed_f32 + static_cast<size_t>(keys_total + kh * kd);
    const float* v_raw = mixed_f32 + static_cast<size_t>(2 * keys_total + h * vd);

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

    // Step 1: Load q/k and compute L2 norms + scalar g, beta in FP32.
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
        const float a_val = qwen4::to_f32(proj[a_offset + h]);
        const float b_val = qwen4::to_f32(proj[b_offset + h]);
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

    // Step 2: Single coalesced HBM read of S[h, kd, v] into registers + partial pred = k^T (g * S).
    const float g = s_g;
    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(kd) * static_cast<size_t>(vd);
    float s_reg[8];
    float pred_part = 0.0f;

    if (v < vd) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = ty + m * 16;
            if (k < kd) {
                const float sk = g * state_in[h_off + static_cast<size_t>(k) * vd + v];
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

    // Step 3: Rank-1 update S_new in registers, single coalesced HBM write of S_out, and partial y = q^T S_new.
    float y_part = 0.0f;
    if (v < vd) {
        const float w = s_written[tx];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = ty + m * 16;
            if (k < kd) {
                const float sn = fmaf(s_k[k], w, s_reg[m]);
                state_out[h_off + static_cast<size_t>(k) * vd + v] = sn;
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
        y_out[static_cast<size_t>(h) * vd + v] = y_val;
    }
}

// Standalone T = 1 delta_rule kernel for `CudaOps::delta_rule` (takes pre-normalized DeltaInput).
// Grid: (heads, ceil(vd / 16)), Block: (16, 16) = 256 threads. Requires kd <= 128.
__global__ void gdn_delta_rule_1tok_only_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v_in,
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const float* state_in,
    float* state_out,
    float* __restrict__ y_out,
    int kd,
    int vd
) {
    const int h = blockIdx.x;
    const int v_base = blockIdx.y * 16;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int v = v_base + tx;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_g;
    __shared__ float s_beta;
    __shared__ float s_red[16][17];
    __shared__ float s_written[16];

    if (tid < kd) {
        s_q[tid] = q[static_cast<size_t>(h) * kd + tid];
        s_k[tid] = k[static_cast<size_t>(h) * kd + tid];
    }
    if (tid == 0) {
        s_g = expf(decay[h]);
        s_beta = beta[h];
    }
    __syncthreads();

    const float g = s_g;
    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(kd) * static_cast<size_t>(vd);
    float s_reg[8];
    float pred_part = 0.0f;
    if (v < vd) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int ki = ty + m * 16;
            if (ki < kd) {
                const float sk = g * state_in[h_off + static_cast<size_t>(ki) * vd + v];
                s_reg[m] = sk;
                pred_part = fmaf(s_k[ki], sk, pred_part);
            }
        }
    }
    s_red[ty][tx] = pred_part;
    __syncthreads();

    if (ty == 0 && v < vd) {
        float pred = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) pred += s_red[r][tx];
        s_written[tx] = s_beta * (v_in[static_cast<size_t>(h) * vd + v] - pred);
    }
    __syncthreads();

    float y_part = 0.0f;
    if (v < vd) {
        const float w = s_written[tx];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int ki = ty + m * 16;
            if (ki < kd) {
                const float sn = fmaf(s_k[ki], w, s_reg[m]);
                state_out[h_off + static_cast<size_t>(ki) * vd + v] = sn;
                y_part = fmaf(s_q[ki], sn, y_part);
            }
        }
    }
    s_red[ty][tx] = y_part;
    __syncthreads();

    if (ty == 0 && v < vd) {
        float y_val = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) y_val += s_red[r][tx];
        y_out[static_cast<size_t>(h) * vd + v] = y_val;
    }
}

// Kernel 3 (Decode T = 1 and Prefill T > 1):
// Fused transpose(y[heads, T, vd] -> [T, heads, vd]) + RMSNorm(eps) * norm_w + * sigmoid(proj[t, z_off + h*vd + d]) -> out[T, heads * vd] in T.
// Grid: (tokens * heads), Block: min(256, pow2 >= vd).
template <typename T>
__global__ void gdn_gated_rmsnorm_kernel(
    const float* __restrict__ y_htv,
    const T* __restrict__ proj,
    const float* __restrict__ norm_w,
    T* __restrict__ out,
    int tokens,
    int heads,
    int vd,
    int proj_cols,
    int z_offset,
    float eps
) {
    const int idx = blockIdx.x;
    const int t = idx / heads;
    const int h = idx - t * heads;
    if (t >= tokens) return;

    const float* y_row = y_htv + (static_cast<size_t>(h) * tokens + t) * vd;
    const T* z_row = proj + static_cast<size_t>(t) * proj_cols + z_offset + static_cast<size_t>(h) * vd;
    T* o_row = out + static_cast<size_t>(t) * (static_cast<size_t>(heads) * vd) + static_cast<size_t>(h) * vd;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < vd; d += blockDim.x) {
        const float v = y_row[d];
        sq = fmaf(v, v, sq);
    }
    sq = qwen4::block_reduce_sum(sq);
    __shared__ float s_inv;
    if (threadIdx.x == 0) {
        s_inv = rsqrtf(sq / static_cast<float>(vd) + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    for (int d = threadIdx.x; d < vd; d += blockDim.x) {
        const float normed = y_row[d] * inv * norm_w[d];
        const float gate = sigmoid_f32(qwen4::to_f32(z_row[d]));
        o_row[d] = qwen4::from_f32<T>(normed * gate);
    }
}

// ---------------------------------------------------------------- Prefill (T > 1)

// Causal depthwise conv1d (dilation=1) + SiLU for T > 1, plus new_past[keep, qkv_dim].
// Grid: (ceil(qkv_dim / 128), ceil(tokens / 16)), Block: 128.
template <typename T>
__global__ void gdn_conv1d_silu_prefill_kernel(
    const T* __restrict__ proj,
    const T* __restrict__ past_in,
    const T* __restrict__ conv_w,
    float* __restrict__ mixed_f32,
    T* __restrict__ past_out,
    int tokens,
    int qkv_dim,
    int proj_cols,
    int kernel_size
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= qkv_dim) return;

    const int keep = kernel_size - 1;
    const int t0 = blockIdx.y * 16;
    const int t1 = (t0 + 16 < tokens) ? (t0 + 16) : tokens;

    // Cache conv weights for this channel in registers (kernel_size is 4 on Qwen4/tiny).
    float w_reg[8];
    if (kernel_size <= 8) {
        for (int j = 0; j < kernel_size; ++j) {
            w_reg[j] = qwen4::to_f32(conv_w[static_cast<size_t>(j) * qkv_dim + c]);
        }
    }

    for (int t = t0; t < t1; ++t) {
        float acc = 0.0f;
        for (int j = 0; j < kernel_size; ++j) {
            const int src = t + j;  // index into concat(past_in[keep], proj_qkv[tokens])
            const float x_val = (src < keep)
                ? qwen4::to_f32(past_in[static_cast<size_t>(src) * qkv_dim + c])
                : qwen4::to_f32(proj[static_cast<size_t>(src - keep) * proj_cols + c]);
            const float w_val = (kernel_size <= 8)
                ? w_reg[j]
                : qwen4::to_f32(conv_w[static_cast<size_t>(j) * qkv_dim + c]);
            acc = fmaf(x_val, w_val, acc);
        }
        mixed_f32[static_cast<size_t>(t) * qkv_dim + c] = silu_f32(acc);
    }

    // Block y == 0 also updates new_past[0..keep, c].
    if (blockIdx.y == 0 && keep > 0 && past_out != nullptr) {
        for (int r = 0; r < keep; ++r) {
            const int src = tokens + r;  // tail of concat(past_in[keep], proj_qkv[tokens])
            const T val = (src < keep)
                ? past_in[static_cast<size_t>(src) * qkv_dim + c]
                : proj[static_cast<size_t>(src - keep) * proj_cols + c];
            past_out[static_cast<size_t>(r) * qkv_dim + c] = val;
        }
    }
}

// Prepares DeltaInput tensors from mixed_f32[T, qkv_dim] + proj[T, proj_cols] in one launch.
// Grid: (tokens, heads), Block: 128.
template <typename T>
__global__ void gdn_prep_qkvd_prefill_kernel(
    const float* __restrict__ mixed_f32,
    const T* __restrict__ proj,
    const float* __restrict__ decay_w,
    const float* __restrict__ dt_bias,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    int tokens,
    int key_heads,
    int heads,
    int kd,
    int vd,
    int qkv_dim,
    int proj_cols,
    int a_offset,
    int b_offset
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int share = heads / key_heads;
    const int kh = h / share;
    const int keys_total = key_heads * kd;

    const float* m_row = mixed_f32 + static_cast<size_t>(t) * qkv_dim;
    const float* q_src = m_row + static_cast<size_t>(kh) * kd;
    const float* k_src = m_row + static_cast<size_t>(keys_total + kh * kd);
    const float* v_src = m_row + static_cast<size_t>(2 * keys_total + h * vd);

    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (int d = threadIdx.x; d < kd; d += blockDim.x) {
        const float qv = q_src[d];
        const float kv = k_src[d];
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    q_sq = qwen4::warp_reduce_sum(q_sq);
    k_sq = qwen4::warp_reduce_sum(k_sq);
    __shared__ float s_q_w[4];
    __shared__ float s_k_w[4];
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;
    if (lane == 0) {
        s_q_w[warp] = q_sq;
        s_k_w[warp] = k_sq;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float tq = 0.0f;
        float tk = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) {
            tq += s_q_w[w];
            tk += s_k_w[w];
        }
        s_q_inv = rsqrtf(tq + 1e-6f) * rsqrtf(static_cast<float>(kd));
        s_k_inv = rsqrtf(tk + 1e-6f);

        const size_t p_off = static_cast<size_t>(t) * proj_cols;
        const float a_val = qwen4::to_f32(proj[p_off + a_offset + h]);
        const float b_val = qwen4::to_f32(proj[p_off + b_offset + h]);
        const size_t ht = static_cast<size_t>(h) * tokens + t;
        decay_out[ht] = -softplus_f32(a_val + dt_bias[h]) * decay_w[h];
        beta_out[ht] = sigmoid_f32(b_val);
    }
    __syncthreads();

    const float qi = s_q_inv;
    const float ki = s_k_inv;
    const size_t ht = static_cast<size_t>(h) * tokens + t;
    float* q_dst = q_out + ht * kd;
    float* k_dst = k_out + ht * kd;
    float* v_dst = v_out + ht * vd;

    for (int d = threadIdx.x; d < kd; d += blockDim.x) {
        q_dst[d] = q_src[d] * qi;
        k_dst[d] = k_src[d] * ki;
    }
    for (int d = threadIdx.x; d < vd; d += blockDim.x) {
        v_dst[d] = v_src[d];
    }
}

// Chunkwise Step 1: Pads & scales q, k, v, decay, beta into [H, B, C, ...] buffers and computes cumsum(decay) & block_decay.
// Grid: (blocks, heads), Block: 128 (coalesced along kd/vd!).
__global__ void gdn_chunk_scale_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    float* __restrict__ q_pad,
    float* __restrict__ k_pad,
    float* __restrict__ q_decayed,
    float* __restrict__ k_decayed,
    float* __restrict__ k_beta,
    float* __restrict__ k_beta_surv,
    float* __restrict__ v_beta,
    float* __restrict__ total_out,
    float* __restrict__ block_decay_out,
    int tokens,
    int blocks,
    int C,
    int kd,
    int vd
) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;

    __shared__ float s_dec[64];
    __shared__ float s_beta[64];
    __shared__ float s_surv[64];
    __shared__ float s_kdec[64];

    const size_t hb = static_cast<size_t>(h) * blocks + b;
    if (tid < C) {
        const int t = b * C + tid;
        const bool valid = (t < tokens);
        s_dec[tid] = valid ? decay[static_cast<size_t>(h) * tokens + t] : 0.0f;
        s_beta[tid] = valid ? beta[static_cast<size_t>(h) * tokens + t] : 0.0f;
    }
    __syncthreads();

    // Exact sequential prefix sum in thread 0 over C <= 64 elements (deterministic IEEE order matching cumsum).
    if (tid == 0) {
        float tot[64];
        float acc = 0.0f;
        for (int j = 0; j < C; ++j) {
            acc += s_dec[j];
            tot[j] = acc;
            total_out[hb * C + j] = acc;
        }
        block_decay_out[hb] = expf(acc);
        for (int j = 0; j < C; ++j) {
            s_surv[j] = expf(tot[j]);
            s_kdec[j] = expf(acc - tot[j]);
        }
    }
    __syncthreads();

    // Coalesced reads/writes along d (kd / vd) across all 128 threads.
    for (int i = 0; i < C; ++i) {
        const int t = b * C + i;
        const bool valid = (t < tokens);
        const size_t hbi = hb * C + i;
        const float surv_i = s_surv[i];
        const float k_dec_i = s_kdec[i];
        const float beta_i = s_beta[i];

        const size_t src_ht = static_cast<size_t>(h) * tokens + (valid ? t : 0);
        const float* q_src = q + src_ht * kd;
        const float* k_src = k + src_ht * kd;
        const float* v_src = v + src_ht * vd;

        float* qp_dst = q_pad + hbi * kd;
        float* kp_dst = k_pad + hbi * kd;
        float* qd_dst = q_decayed + hbi * kd;
        float* kd_dst = k_decayed + hbi * kd;
        float* kb_dst = k_beta + hbi * kd;
        float* kbs_dst = k_beta_surv + hbi * kd;
        float* vb_dst = v_beta + hbi * vd;

        for (int d = tid; d < kd; d += blockDim.x) {
            const float qv = valid ? q_src[d] : 0.0f;
            const float kv = valid ? k_src[d] : 0.0f;
            const float kbv = kv * beta_i;
            qp_dst[d] = qv;
            kp_dst[d] = kv;
            qd_dst[d] = qv * surv_i;
            kd_dst[d] = kv * k_dec_i;
            kb_dst[d] = kbv;
            kbs_dst[d] = kbv * surv_i;
        }
        for (int d = tid; d < vd; d += blockDim.x) {
            const float vv = valid ? v_src[d] : 0.0f;
            vb_dst[d] = vv * beta_i;
        }
    }
}

// Chunkwise Step 2: Applies causal decay mask to raw_within & raw_lower, then solves inv = (I + lower)^{-1} in SMEM.
// Grid: (blocks, heads), Block: 64 (1 thread per column j in 0..C).
__global__ void gdn_chunk_mask_and_inv_kernel(
    const float* __restrict__ raw_lower,
    const float* __restrict__ raw_within,
    const float* __restrict__ total,
    float* __restrict__ inv_out,
    float* __restrict__ within_out,
    int blocks,
    int C
) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int j = threadIdx.x;

    const size_t hb = static_cast<size_t>(h) * blocks + b;
    const size_t mat_off = hb * static_cast<size_t>(C) * static_cast<size_t>(C);
    const float* tot_ptr = total + hb * C;

    __shared__ float s_tot[64];
    __shared__ float s_L[64][65];
    __shared__ float s_X[64][65];

    if (j < C) {
        s_tot[j] = tot_ptr[j];
    }
    __syncthreads();

    // Apply causal masks BEFORE expf (prevents +inf * 0.0 = NaN), initialize s_L and s_X = I.
    if (j < C) {
        const float tj = s_tot[j];
        for (int i = 0; i < C; ++i) {
            const size_t idx = mat_off + static_cast<size_t>(i) * C + j;
            if (i >= j) {
                const float between = expf(fminf(0.0f, s_tot[i] - tj));
                within_out[idx] = raw_within[idx] * between;
                s_L[i][j] = (i > j) ? (raw_lower[idx] * between) : 0.0f;
            } else {
                within_out[idx] = 0.0f;
                s_L[i][j] = 0.0f;
            }
            s_X[i][j] = (i == j) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    // Forward substitution: X[i, j] = -sum_{m=j}^{i-1} L[i, m] * X[m, j] for j < i.
    for (int i = 1; i < C; ++i) {
        if (j < i) {
            float acc = 0.0f;
            for (int m = j; m < i; ++m) {
                acc = fmaf(s_L[i][m], s_X[m][j], acc);
            }
            s_X[i][j] = -acc;
        }
        __syncthreads();
    }

    if (j < C) {
        for (int i = 0; i < C; ++i) {
            inv_out[mat_off + static_cast<size_t>(i) * C + j] = s_X[i][j];
        }
    }
}

// Chunkwise Step 3: On-chip IEEE-FP32 chunk recurrence over all blocks with S[h, kd, v] pinned in registers.
// Grid: (heads, ceil(vd / 8)), Block: (32, 8) = 256 threads (lane = k-slice, warp = v-column).
// Requires kd <= 128 and C <= 64.
__global__ void gdn_chunk_recurrence_kernel(
    const float* __restrict__ new_v,
    const float* __restrict__ reads,
    const float* __restrict__ q_decayed,
    const float* __restrict__ k_decayed,
    const float* __restrict__ within,
    const float* __restrict__ block_decay,
    const float* state_in,
    float* state_out,
    float* __restrict__ y_out,
    int tokens,
    int blocks,
    int C,
    int kd,
    int vd
) {
    const int h = blockIdx.x;
    const int v_base = blockIdx.y * 8;
    const int lane = threadIdx.x;  // 0..31 along kd
    const int warp = threadIdx.y;  // 0..7 along vd
    const int tid = warp * 32 + lane;
    const int v = v_base + warp;
    const int v_cnt = (v_base + 8 <= vd) ? 8 : (vd - v_base);

    __shared__ float s_tile[128][9];
    __shared__ float s_written[8][65];
    __shared__ float s_qdot[8][65];

    // Coalesced load of S[h, 0..kd, v_base..v_base+v_cnt] via SMEM staging.
    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(kd) * static_cast<size_t>(vd);
    const int total_s = kd * v_cnt;
    for (int idx = tid; idx < total_s; idx += 256) {
        const int r = idx / v_cnt;
        const int c = idx - r * v_cnt;
        s_tile[r][c] = state_in[h_off + static_cast<size_t>(r) * vd + (v_base + c)];
    }
    __syncthreads();

    float s_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (v < vd) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int k = lane + m * 32;
            if (k < kd) s_reg[m] = s_tile[k][warp];
        }
    }
    __syncthreads();

    // Sequential recurrence across all chunks b = 0..blocks-1, keeping S in registers!
    for (int b = 0; b < blocks; ++b) {
        const size_t hb = static_cast<size_t>(h) * blocks + b;
        const float* nv_b = new_v + hb * static_cast<size_t>(C) * vd;
        const float* rd_b = reads + hb * static_cast<size_t>(C) * kd;
        const float* qd_b = q_decayed + hb * static_cast<size_t>(C) * kd;
        const float* kd_b = k_decayed + hb * static_cast<size_t>(C) * kd;
        const float* wi_b = within + hb * static_cast<size_t>(C) * C;
        const float bd = block_decay[hb];

        // 1. written[i, v] = new_v[i, v] - dot(reads[i], S[:, v])
        //    qdot[i, v]    = dot(q_decayed[i], S[:, v])
        for (int i = 0; i < C; ++i) {
            float r_acc = 0.0f;
            float q_acc = 0.0f;
            if (v < vd) {
                const float* rd_row = rd_b + static_cast<size_t>(i) * kd;
                const float* qd_row = qd_b + static_cast<size_t>(i) * kd;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int k = lane + m * 32;
                    if (k < kd) {
                        r_acc = fmaf(rd_row[k], s_reg[m], r_acc);
                        q_acc = fmaf(qd_row[k], s_reg[m], q_acc);
                    }
                }
            }
            r_acc = qwen4::warp_reduce_sum(r_acc);
            q_acc = qwen4::warp_reduce_sum(q_acc);
            if (lane == 0 && v < vd) {
                s_written[warp][i] = nv_b[static_cast<size_t>(i) * vd + v] - r_acc;
                s_qdot[warp][i] = q_acc;
            }
        }
        __syncthreads();

        // 2. Update S[:, v] = bd * S[:, v] + sum_i k_decayed[i, :] * written[i, v]
        if (v < vd) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int k = lane + m * 32;
                if (k < kd) {
                    float acc = bd * s_reg[m];
                    for (int i = 0; i < C; ++i) {
                        acc = fmaf(kd_b[static_cast<size_t>(i) * kd + k], s_written[warp][i], acc);
                    }
                    s_reg[m] = acc;
                }
            }

            // 3. y[h, b*C + i, v] = qdot[i, v] + sum_{j=0..i} within[i, j] * written[j, v],
            //    staged in s_qdot[warp][i] for coalesced store along v.
            for (int i = lane; i < C; i += 32) {
                const int t = b * C + i;
                if (t < tokens) {
                    float acc = s_qdot[warp][i];
                    const float* w_row = wi_b + static_cast<size_t>(i) * C;
                    for (int j = 0; j <= i; ++j) {
                        acc = fmaf(w_row[j], s_written[warp][j], acc);
                    }
                    s_qdot[warp][i] = acc;
                }
            }
        }
        __syncthreads();

        const int cur_c = ((b + 1) * C <= tokens) ? C : (tokens - b * C);
        const int total_y = cur_c * v_cnt;
        for (int idx = tid; idx < total_y; idx += 256) {
            const int i = idx / v_cnt;
            const int c = idx - i * v_cnt;
            y_out[(static_cast<size_t>(h) * tokens + (b * C + i)) * vd + (v_base + c)] = s_qdot[c][i];
        }
        __syncthreads();
    }

    // Coalesced store of final S_out via SMEM staging.
    __syncthreads();
    if (v < vd) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int k = lane + m * 32;
            if (k < kd) s_tile[k][warp] = s_reg[m];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < total_s; idx += 256) {
        const int r = idx / v_cnt;
        const int c = idx - r * v_cnt;
        state_out[h_off + static_cast<size_t>(r) * vd + (v_base + c)] = s_tile[r][c];
    }
}

// ---------------------------------------------------------------- Host launchers

template <typename T>
int launch_gdn_decode_step(
    const T* proj,
    const T* past_in,
    const T* conv_w,
    const float* state_in,
    const float* decay_w,
    const float* dt_bias,
    const float* norm_w,
    float* scratch_mixed,
    float* scratch_y,
    T* out,
    float* state_out,
    T* past_out,
    int key_heads,
    int heads,
    int kd,
    int vd,
    int kernel_size,
    float eps,
    cudaStream_t stream
) {
    const int qkv_dim = 2 * key_heads * kd + heads * vd;
    const int z_dim = heads * vd;
    const int proj_cols = qkv_dim + z_dim + 2 * heads;
    const int a_offset = qkv_dim + z_dim;
    const int b_offset = a_offset + heads;

    const int conv_blocks = (qkv_dim + 255) / 256;
    gdn_conv1d_silu_decode_kernel<T><<<conv_blocks, 256, 0, stream>>>(
        proj, past_in, conv_w, scratch_mixed, past_out, qkv_dim, kernel_size
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const dim3 delta_grid(heads, (vd + 15) / 16);
    const dim3 delta_block(16, 16);
    gdn_delta_rule_decode_kernel<T><<<delta_grid, delta_block, 0, stream>>>(
        scratch_mixed, proj, decay_w, dt_bias, state_in, state_out, scratch_y,
        key_heads, heads, kd, vd, a_offset, b_offset
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    int norm_threads = 32;
    if (vd >= 256) norm_threads = 256;
    else if (vd >= 128) norm_threads = 128;
    else if (vd >= 64) norm_threads = 64;

    gdn_gated_rmsnorm_kernel<T><<<heads, norm_threads, 0, stream>>>(
        scratch_y, proj, norm_w, out, 1, heads, vd, proj_cols, qkv_dim, eps
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_gdn_prefill_prep(
    const T* proj,
    const T* past_in,
    const T* conv_w,
    const float* decay_w,
    const float* dt_bias,
    float* scratch_mixed,
    float* q_out,
    float* k_out,
    float* v_out,
    float* decay_out,
    float* beta_out,
    T* past_out,
    int tokens,
    int key_heads,
    int heads,
    int kd,
    int vd,
    int kernel_size,
    cudaStream_t stream
) {
    const int qkv_dim = 2 * key_heads * kd + heads * vd;
    const int z_dim = heads * vd;
    const int proj_cols = qkv_dim + z_dim + 2 * heads;
    const int a_offset = qkv_dim + z_dim;
    const int b_offset = a_offset + heads;

    const dim3 conv_grid((qkv_dim + 127) / 128, (tokens + 15) / 16);
    gdn_conv1d_silu_prefill_kernel<T><<<conv_grid, 128, 0, stream>>>(
        proj, past_in, conv_w, scratch_mixed, past_out, tokens, qkv_dim, proj_cols, kernel_size
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const dim3 prep_grid(tokens, heads);
    gdn_prep_qkvd_prefill_kernel<T><<<prep_grid, 128, 0, stream>>>(
        scratch_mixed, proj, decay_w, dt_bias, q_out, k_out, v_out, decay_out, beta_out,
        tokens, key_heads, heads, kd, vd, qkv_dim, proj_cols, a_offset, b_offset
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_gdn_gated_rmsnorm(
    const float* y_htv,
    const T* proj,
    const float* norm_w,
    T* out,
    int tokens,
    int heads,
    int vd,
    int proj_cols,
    int z_offset,
    float eps,
    cudaStream_t stream
) {
    int norm_threads = 32;
    if (vd >= 256) norm_threads = 256;
    else if (vd >= 128) norm_threads = 128;
    else if (vd >= 64) norm_threads = 64;

    gdn_gated_rmsnorm_kernel<T><<<tokens * heads, norm_threads, 0, stream>>>(
        y_htv, proj, norm_w, out, tokens, heads, vd, proj_cols, z_offset, eps
    );
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

int qwen4_gdn_decode_step_f32(
    const float* proj, const float* past_in, const float* conv_w,
    const float* state_in, const float* decay_w, const float* dt_bias, const float* norm_w,
    float* scratch_mixed, float* scratch_y,
    float* out, float* state_out, float* past_out,
    int key_heads, int heads, int kd, int vd, int kernel_size, float eps, cudaStream_t stream
) {
    return launch_gdn_decode_step<float>(
        proj, past_in, conv_w, state_in, decay_w, dt_bias, norm_w,
        scratch_mixed, scratch_y, out, state_out, past_out,
        key_heads, heads, kd, vd, kernel_size, eps, stream
    );
}

int qwen4_gdn_decode_step_bf16(
    const __nv_bfloat16* proj, const __nv_bfloat16* past_in, const __nv_bfloat16* conv_w,
    const float* state_in, const float* decay_w, const float* dt_bias, const float* norm_w,
    float* scratch_mixed, float* scratch_y,
    __nv_bfloat16* out, float* state_out, __nv_bfloat16* past_out,
    int key_heads, int heads, int kd, int vd, int kernel_size, float eps, cudaStream_t stream
) {
    return launch_gdn_decode_step<__nv_bfloat16>(
        proj, past_in, conv_w, state_in, decay_w, dt_bias, norm_w,
        scratch_mixed, scratch_y, out, state_out, past_out,
        key_heads, heads, kd, vd, kernel_size, eps, stream
    );
}

int qwen4_gdn_delta_rule_1tok_f32(
    const float* q, const float* k, const float* v, const float* decay, const float* beta,
    const float* state_in, float* state_out, float* y_out,
    int heads, int kd, int vd, cudaStream_t stream
) {
    const dim3 grid(heads, (vd + 15) / 16);
    const dim3 block(16, 16);
    gdn_delta_rule_1tok_only_kernel<<<grid, block, 0, stream>>>(
        q, k, v, decay, beta, state_in, state_out, y_out, kd, vd
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_gdn_prefill_prep_f32(
    const float* proj, const float* past_in, const float* conv_w,
    const float* decay_w, const float* dt_bias, float* scratch_mixed,
    float* q_out, float* k_out, float* v_out, float* decay_out, float* beta_out, float* past_out,
    int tokens, int key_heads, int heads, int kd, int vd, int kernel_size, cudaStream_t stream
) {
    return launch_gdn_prefill_prep<float>(
        proj, past_in, conv_w, decay_w, dt_bias, scratch_mixed,
        q_out, k_out, v_out, decay_out, beta_out, past_out,
        tokens, key_heads, heads, kd, vd, kernel_size, stream
    );
}

int qwen4_gdn_prefill_prep_bf16(
    const __nv_bfloat16* proj, const __nv_bfloat16* past_in, const __nv_bfloat16* conv_w,
    const float* decay_w, const float* dt_bias, float* scratch_mixed,
    float* q_out, float* k_out, float* v_out, float* decay_out, float* beta_out, __nv_bfloat16* past_out,
    int tokens, int key_heads, int heads, int kd, int vd, int kernel_size, cudaStream_t stream
) {
    return launch_gdn_prefill_prep<__nv_bfloat16>(
        proj, past_in, conv_w, decay_w, dt_bias, scratch_mixed,
        q_out, k_out, v_out, decay_out, beta_out, past_out,
        tokens, key_heads, heads, kd, vd, kernel_size, stream
    );
}

int qwen4_gdn_gated_rmsnorm_f32(
    const float* y_htv, const float* proj, const float* norm_w, float* out,
    int tokens, int heads, int vd, int proj_cols, int z_offset, float eps, cudaStream_t stream
) {
    return launch_gdn_gated_rmsnorm<float>(
        y_htv, proj, norm_w, out, tokens, heads, vd, proj_cols, z_offset, eps, stream
    );
}

int qwen4_gdn_gated_rmsnorm_bf16(
    const float* y_htv, const __nv_bfloat16* proj, const float* norm_w, __nv_bfloat16* out,
    int tokens, int heads, int vd, int proj_cols, int z_offset, float eps, cudaStream_t stream
) {
    return launch_gdn_gated_rmsnorm<__nv_bfloat16>(
        y_htv, proj, norm_w, out, tokens, heads, vd, proj_cols, z_offset, eps, stream
    );
}

int qwen4_gdn_chunk_scale_f32(
    const float* q, const float* k, const float* v, const float* decay, const float* beta,
    float* q_pad, float* k_pad, float* q_decayed, float* k_decayed,
    float* k_beta, float* k_beta_surv, float* v_beta,
    float* total_out, float* block_decay_out,
    int heads, int tokens, int blocks, int chunk_size, int kd, int vd, cudaStream_t stream
) {
    const dim3 grid(blocks, heads);
    gdn_chunk_scale_kernel<<<grid, 128, 0, stream>>>(
        q, k, v, decay, beta, q_pad, k_pad, q_decayed, k_decayed,
        k_beta, k_beta_surv, v_beta, total_out, block_decay_out,
        tokens, blocks, chunk_size, kd, vd
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_gdn_chunk_mask_and_inv_f32(
    const float* raw_lower, const float* raw_within, const float* total,
    float* inv_out, float* within_out,
    int heads, int blocks, int chunk_size, cudaStream_t stream
) {
    const dim3 grid(blocks, heads);
    gdn_chunk_mask_and_inv_kernel<<<grid, 64, 0, stream>>>(
        raw_lower, raw_within, total, inv_out, within_out, blocks, chunk_size
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_gdn_chunk_recurrence_f32(
    const float* new_v, const float* reads, const float* q_decayed, const float* k_decayed,
    const float* within, const float* block_decay, const float* state_in,
    float* state_out, float* y_out,
    int heads, int tokens, int blocks, int chunk_size, int kd, int vd, cudaStream_t stream
) {
    const dim3 grid(heads, (vd + 7) / 8);
    const dim3 block(32, 8);
    gdn_chunk_recurrence_kernel<<<grid, block, 0, stream>>>(
        new_v, reads, q_decayed, k_decayed, within, block_decay, state_in, state_out, y_out,
        tokens, blocks, chunk_size, kd, vd
    );
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
