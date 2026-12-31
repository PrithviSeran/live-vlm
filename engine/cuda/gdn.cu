#include "gdn_common.cuh"

#include <cublas_v2.h>
#include <math.h>
#include <stddef.h>

namespace {

// ---------------------------------------------------------------- Decode (T = 1)

// Kernel 1 (T = 1): Vectorized BF16 `uint4` causal depthwise conv1d + SiLU -> mixed_f32[qkv_dim], plus new_past[keep, qkv_dim].
__global__ void gdn_conv1d_silu_decode_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* past_in,
    const __nv_bfloat16* __restrict__ conv_w,
    float* __restrict__ mixed_f32,
    __nv_bfloat16* past_out,
    int qkv_dim,
    int kernel_size
) {
    const int n8 = qkv_dim >> 3;
    const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c8 >= n8) return;

    const int keep = kernel_size - 1;
    const uint4* proj8 = reinterpret_cast<const uint4*>(proj);
    const uint4* past_in8 = reinterpret_cast<const uint4*>(past_in);
    const uint4* conv8 = reinterpret_cast<const uint4*>(conv_w);
    uint4* past_out8 = reinterpret_cast<uint4*>(past_out);
    float4* mixed4 = reinterpret_cast<float4*>(mixed_f32);

    const uint4 x_cur = proj8[c8];
    const uint4 w_last = conv8[static_cast<size_t>(keep) * n8 + c8];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_cur);
    const __nv_bfloat162* wl2 = reinterpret_cast<const __nv_bfloat162*>(&w_last);

    float acc[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 xf = __bfloat1622float2(x2[i]);
        const float2 wf = __bfloat1622float2(wl2[i]);
        acc[2 * i] = xf.x * wf.x;
        acc[2 * i + 1] = xf.y * wf.y;
    }

    uint4 p_reg[8];
    for (int j = 0; j < keep; ++j) {
        const size_t idx8 = static_cast<size_t>(j) * n8 + c8;
        const uint4 pr = past_in8[idx8];
        const uint4 wr = conv8[idx8];
        p_reg[j] = pr;
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pr);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 pf = __bfloat1622float2(p2[i]);
            const float2 wf = __bfloat1622float2(w2[i]);
            acc[2 * i] = fmaf(pf.x, wf.x, acc[2 * i]);
            acc[2 * i + 1] = fmaf(pf.y, wf.y, acc[2 * i + 1]);
        }
    }

    mixed4[2 * c8] = make_float4(
        qwen4::silu_f32(acc[0]), qwen4::silu_f32(acc[1]),
        qwen4::silu_f32(acc[2]), qwen4::silu_f32(acc[3])
    );
    mixed4[2 * c8 + 1] = make_float4(
        qwen4::silu_f32(acc[4]), qwen4::silu_f32(acc[5]),
        qwen4::silu_f32(acc[6]), qwen4::silu_f32(acc[7])
    );

    if (keep > 0 && past_out8 != nullptr) {
        for (int r = 0; r < keep - 1; ++r) {
            past_out8[static_cast<size_t>(r) * n8 + c8] = p_reg[r + 1];
        }
        past_out8[static_cast<size_t>(keep - 1) * n8 + c8] = x_cur;
    }
}

// Kernel 1 (T = 1, scalar fallback): Causal depthwise conv1d (dilation=1) + SiLU -> mixed_f32[qkv_dim], plus new_past[keep, qkv_dim].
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
    mixed_f32[c] = qwen4::silu_f32(acc);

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
// Grid: (heads, ceil(vd / 32)), Block: (16, 16) = 256 threads (16 tx * float2 = 128 B coalesced).
// Requires kd <= 128 (covers tiny kd=16 and Qwen4 kd=128 with <= 8 float2s/thread in registers).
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
    const int v_base = blockIdx.y * 32;
    const int tx = threadIdx.x;  // 0..15 along vd (float2 -> 128 B coalesced!)
    const int ty = threadIdx.y;  // 0..15 along kd
    const int tid = ty * 16 + tx;
    const int v0 = v_base + tx * 2;

    const int share = heads / key_heads;
    const int kh = h / share;
    const int keys_total = key_heads * kd;
    const float* q_raw = mixed_f32 + static_cast<size_t>(kh) * kd;
    const float* k_raw = mixed_f32 + static_cast<size_t>(keys_total + kh * kd);
    const float* v_raw = mixed_f32 + static_cast<size_t>(2 * keys_total + h * vd);

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_g;
    __shared__ float s_beta;

    qwen4::gdn_prep_qk_gb_16x16(q_raw, k_raw, proj, decay_w, dt_bias, h, kd, a_offset, b_offset, tid, s_q, s_k, s_g, s_beta);

    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(kd) * static_cast<size_t>(vd);
    float2 s_reg[8];
    qwen4::gdn_load_state_16x32(state_in, h_off, kd, vd, v0, ty, s_reg);
    qwen4::gdn_rank1_step_16x32<true>(s_reg, s_q, s_k, v_raw, s_g, s_beta, kd, vd, tx, ty, v0, y_out + static_cast<size_t>(h) * vd);
    qwen4::gdn_store_state_16x32(state_out, h_off, kd, vd, v0, ty, s_reg);
}

// Standalone T = 1 delta_rule kernel for `CudaOps::delta_rule` (takes pre-normalized DeltaInput).
// Grid: (heads, ceil(vd / 32)), Block: (16, 16) = 256 threads. Requires kd <= 128.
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
    const int v_base = blockIdx.y * 32;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int v0 = v_base + tx * 2;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_g;
    __shared__ float s_beta;

    if (tid < kd) {
        s_q[tid] = q[static_cast<size_t>(h) * kd + tid];
        s_k[tid] = k[static_cast<size_t>(h) * kd + tid];
    }
    if (tid == 0) {
        s_g = expf(decay[h]);
        s_beta = beta[h];
    }
    __syncthreads();

    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(kd) * static_cast<size_t>(vd);
    float2 s_reg[8];
    qwen4::gdn_load_state_16x32(state_in, h_off, kd, vd, v0, ty, s_reg);
    qwen4::gdn_rank1_step_16x32<true>(
        s_reg, s_q, s_k, v_in + static_cast<size_t>(h) * vd, s_g, s_beta, kd, vd, tx, ty, v0, y_out + static_cast<size_t>(h) * vd
    );
    qwen4::gdn_store_state_16x32(state_out, h_off, kd, vd, v0, ty, s_reg);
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
    const bool vec_y = ((vd & 3) == 0) && qwen4::is_aligned16(y_row);
    if (vec_y) {
        const int n4 = vd >> 2;
        const float4* y4 = reinterpret_cast<const float4*>(y_row);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = y4[i];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    } else {
        for (int d = threadIdx.x; d < vd; d += blockDim.x) {
            const float v = y_row[d];
            sq = fmaf(v, v, sq);
        }
    }
    sq = qwen4::block_reduce_sum(sq);
    __shared__ float s_inv;
    if (threadIdx.x == 0) {
        s_inv = rsqrtf(sq / static_cast<float>(vd) + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    bool vec_out = false;
    if constexpr (sizeof(T) == 2) {
        if ((vd & 7) == 0 && qwen4::is_aligned16(y_row) && qwen4::is_aligned16(z_row)
            && qwen4::is_aligned16(o_row) && qwen4::is_aligned16(norm_w)) {
            const int n8 = vd >> 3;
            const float4* y4 = reinterpret_cast<const float4*>(y_row);
            const float4* w4 = reinterpret_cast<const float4*>(norm_w);
            const uint4* z8 = reinterpret_cast<const uint4*>(z_row);
            uint4* o8 = reinterpret_cast<uint4*>(o_row);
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
        for (int d = threadIdx.x; d < vd; d += blockDim.x) {
            const float normed = y_row[d] * inv * norm_w[d];
            const float gate = qwen4::sigmoid_f32(qwen4::to_f32(z_row[d]));
            o_row[d] = qwen4::from_f32<T>(normed * gate);
        }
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
        mixed_f32[static_cast<size_t>(t) * qkv_dim + c] = qwen4::silu_f32(acc);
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
        decay_out[ht] = -qwen4::softplus_f32(a_val + dt_bias[h]) * decay_w[h];
        beta_out[ht] = qwen4::sigmoid_f32(b_val);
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

// Chunkwise Step 2 (C == 64 fast path): 3-step 16x16 block inversion in SMEM (5 barriers vs 63).
// Exact algebraic block lower-triangular inverse: [[A,0],[B,C]]^{-1} = [[A^{-1},0],[-C^{-1}*B*A^{-1},C^{-1}]].
// Grid: (blocks, heads), Block: 256 threads (100% strict IEEE FP32).
__global__ void gdn_chunk_mask_and_inv_64_kernel(
    const float* __restrict__ raw_lower,
    const float* __restrict__ raw_within,
    const float* __restrict__ total,
    float* __restrict__ inv_out,
    float* __restrict__ within_out,
    int blocks
) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t hb = static_cast<size_t>(h) * blocks + b;
    const size_t mat_off = hb * 4096u;
    const float* tot_ptr = total + hb * 64u;

    __shared__ float s_tot[64];
    __shared__ float s_L[64][65];
    __shared__ float s_X[64][65];
    __shared__ float s_T[32][33];

    if (tid < 64) {
        s_tot[tid] = tot_ptr[tid];
    }
    __syncthreads();

    // Step 0: Causal mask + initialize s_L and s_X = I across all 256 threads (coalesced).
    for (int idx = tid; idx < 4096; idx += 256) {
        const int i = idx >> 6;
        const int j = idx & 63;
        if (i >= j) {
            const float between = expf(fminf(0.0f, s_tot[i] - s_tot[j]));
            within_out[mat_off + idx] = raw_within[mat_off + idx] * between;
            s_L[i][j] = (i > j) ? (raw_lower[mat_off + idx] * between) : 0.0f;
        } else {
            within_out[mat_off + idx] = 0.0f;
            s_L[i][j] = 0.0f;
        }
        s_X[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // Step 1: Invert all 4 diagonal 16x16 blocks D_w = (I + L_{ww})^{-1} in parallel (warp-local, 0 block barriers!).
    if (warp < 4 && lane < 16) {
        const int base = warp * 16;
        const int j = lane;
        for (int i = 1; i < 16; ++i) {
            if (j < i) {
                float acc = 0.0f;
                for (int m = j; m < i; ++m) {
                    acc = fmaf(s_L[base + i][base + m], s_X[base + m][base + j], acc);
                }
                s_X[base + i][base + j] = -acc;
            }
            __syncwarp(0x0000ffffu);
        }
    }
    __syncthreads();

    // Step 2: Merge into two 32x32 inverses: X10 = -D1 * (L10 * D0) and X32 = -D3 * (L32 * D2).
    {
        const int r = tid >> 4;  // 0..15
        const int c = tid & 15;  // 0..15
        float t10 = 0.0f;
        float t32 = 0.0f;
        for (int k = c; k < 16; ++k) {
            t10 = fmaf(s_L[16 + r][k], s_X[k][c], t10);
            t32 = fmaf(s_L[48 + r][32 + k], s_X[32 + k][32 + c], t32);
        }
        s_T[r][c] = t10;
        s_T[16 + r][c] = t32;
    }
    __syncthreads();
    {
        const int r = tid >> 4;
        const int c = tid & 15;
        float x10 = 0.0f;
        float x32 = 0.0f;
        for (int k = 0; k <= r; ++k) {
            x10 = fmaf(s_X[16 + r][16 + k], s_T[k][c], x10);
            x32 = fmaf(s_X[48 + r][48 + k], s_T[16 + k][c], x32);
        }
        s_X[16 + r][c] = -x10;
        s_X[48 + r][32 + c] = -x32;
    }
    __syncthreads();

    // Step 3: Merge into full 64x64 inverse: X_bl = -C^{-1} * (L_bl * A^{-1}).
    for (int idx = tid; idx < 1024; idx += 256) {
        const int r = idx >> 5;  // 0..31
        const int c = idx & 31;  // 0..31
        float acc = 0.0f;
        for (int k = c; k < 32; ++k) {
            acc = fmaf(s_L[32 + r][k], s_X[k][c], acc);
        }
        s_T[r][c] = acc;
    }
    __syncthreads();
    for (int idx = tid; idx < 1024; idx += 256) {
        const int r = idx >> 5;
        const int c = idx & 31;
        float acc = 0.0f;
        for (int k = 0; k <= r; ++k) {
            acc = fmaf(s_X[32 + r][32 + k], s_T[k][c], acc);
        }
        s_X[32 + r][c] = -acc;
    }
    __syncthreads();

    for (int idx = tid; idx < 4096; idx += 256) {
        const int i = idx >> 6;
        const int j = idx & 63;
        inv_out[mat_off + idx] = s_X[i][j];
    }
}

// Chunkwise Step 2 (general C < 64): Applies causal decay mask to raw_within & raw_lower, then solves inv = (I + lower)^{-1} in SMEM.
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

// Chunkwise Step 3: Tiled on-chip IEEE-FP32 chunk recurrence (`vd_tile = 32`, 4x less redundant HBM reads of
// `reads`, `q_decayed`, `k_decayed`, and `within` vs `vd_tile = 8`, with SMEM-staged 16-row tiles and S pinned in regs).
// Grid: (heads, ceil(vd / 32)), Block: (32, 8) = 256 threads (lane = k-slice, warp = 4 v-columns).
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
    const int v_base = blockIdx.y * 32;
    const int lane = threadIdx.x;  // 0..31 along kd
    const int warp = threadIdx.y;  // 0..7 -> 4 v-columns per warp
    const int tid = warp * 32 + lane;
    const int v_cnt = (v_base + 32 <= vd) ? 32 : (vd - v_base);

    __shared__ float s_written[32][65];
    __shared__ float s_qdot[32][65];
    __shared__ union {
        float tile[128][33];
        struct {
            float a[16][128];
            float b[16][128];
        } ab;
        float wi[64][65];
    } u;

    // Coalesced load of S[h, 0..kd, v_base..v_base+v_cnt] via SMEM staging.
    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(kd) * static_cast<size_t>(vd);
    const int total_s = kd * v_cnt;
    for (int idx = tid; idx < total_s; idx += 256) {
        const int r = idx / v_cnt;
        const int c = idx - r * v_cnt;
        u.tile[r][c] = state_in[h_off + static_cast<size_t>(r) * vd + (v_base + c)];
    }
    __syncthreads();

    float s_reg[4][4];
    #pragma unroll
    for (int vc = 0; vc < 4; ++vc) {
        const int col = warp * 4 + vc;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int k = lane + m * 32;
            s_reg[vc][m] = (col < v_cnt && k < kd) ? u.tile[k][col] : 0.0f;
        }
    }
    __syncthreads();

    // Sequential recurrence across all chunks b = 0..blocks-1, keeping S[kd, 32] in registers!
    for (int b = 0; b < blocks; ++b) {
        const size_t hb = static_cast<size_t>(h) * blocks + b;
        const float* nv_b = new_v + hb * static_cast<size_t>(C) * vd;
        const float* rd_b = reads + hb * static_cast<size_t>(C) * kd;
        const float* qd_b = q_decayed + hb * static_cast<size_t>(C) * kd;
        const float* kd_b = k_decayed + hb * static_cast<size_t>(C) * kd;
        const float* wi_b = within + hb * static_cast<size_t>(C) * C;
        const float bd = block_decay[hb];

        // 1. Stage 16-row tiles of `reads` & `q_decayed` into SMEM so all 32 v-columns reuse them once!
        for (int i0 = 0; i0 < C; i0 += 16) {
            const int tile_c = (C - i0 < 16) ? (C - i0) : 16;
            const int total_ck = tile_c * kd;
            for (int idx = tid; idx < total_ck; idx += 256) {
                const int r = idx / kd;
                const int k = idx - r * kd;
                u.ab.a[r][k] = rd_b[static_cast<size_t>(i0 + r) * kd + k];
                u.ab.b[r][k] = qd_b[static_cast<size_t>(i0 + r) * kd + k];
            }
            __syncthreads();

            for (int r = 0; r < tile_c; ++r) {
                const int i = i0 + r;
                float r_val[4], q_val[4];
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int k = lane + m * 32;
                    r_val[m] = (k < kd) ? u.ab.a[r][k] : 0.0f;
                    q_val[m] = (k < kd) ? u.ab.b[r][k] : 0.0f;
                }
                #pragma unroll
                for (int vc = 0; vc < 4; ++vc) {
                    const int col = warp * 4 + vc;
                    float r_acc = 0.0f;
                    float q_acc = 0.0f;
                    if (col < v_cnt) {
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            r_acc = fmaf(r_val[m], s_reg[vc][m], r_acc);
                            q_acc = fmaf(q_val[m], s_reg[vc][m], q_acc);
                        }
                    }
                    r_acc = qwen4::warp_reduce_sum(r_acc);
                    q_acc = qwen4::warp_reduce_sum(q_acc);
                    if (lane == 0 && col < v_cnt) {
                        s_written[col][i] = nv_b[static_cast<size_t>(i) * vd + (v_base + col)] - r_acc;
                        s_qdot[col][i] = q_acc;
                    }
                }
            }
            __syncthreads();
        }

        // 2. Update S[:, v] = bd * S[:, v] + sum_i k_decayed[i, :] * written[i, v] via 16-row SMEM-staged `k_decayed`.
        #pragma unroll
        for (int vc = 0; vc < 4; ++vc) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                s_reg[vc][m] *= bd;
            }
        }
        for (int i0 = 0; i0 < C; i0 += 16) {
            const int tile_c = (C - i0 < 16) ? (C - i0) : 16;
            const int total_ck = tile_c * kd;
            for (int idx = tid; idx < total_ck; idx += 256) {
                const int r = idx / kd;
                const int k = idx - r * kd;
                u.ab.a[r][k] = kd_b[static_cast<size_t>(i0 + r) * kd + k];
            }
            __syncthreads();

            for (int r = 0; r < tile_c; ++r) {
                const int i = i0 + r;
                float k_val[4];
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int k = lane + m * 32;
                    k_val[m] = (k < kd) ? u.ab.a[r][k] : 0.0f;
                }
                #pragma unroll
                for (int vc = 0; vc < 4; ++vc) {
                    const int col = warp * 4 + vc;
                    if (col < v_cnt) {
                        const float wr = s_written[col][i];
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            s_reg[vc][m] = fmaf(k_val[m], wr, s_reg[vc][m]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        // 3. Stage `within[C, C]` into SMEM once and compute y[h, b*C + i, v] for all 32 v-columns.
        const int total_cc = C * C;
        for (int idx = tid; idx < total_cc; idx += 256) {
            const int i = idx / C;
            const int j = idx - i * C;
            u.wi[i][j] = wi_b[idx];
        }
        __syncthreads();

        for (int i = lane; i < C; i += 32) {
            const int t = b * C + i;
            if (t < tokens) {
                #pragma unroll
                for (int vc = 0; vc < 4; ++vc) {
                    const int col = warp * 4 + vc;
                    if (col < v_cnt) {
                        float acc = s_qdot[col][i];
                        for (int j = 0; j <= i; ++j) {
                            acc = fmaf(u.wi[i][j], s_written[col][j], acc);
                        }
                        s_qdot[col][i] = acc;
                    }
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
    #pragma unroll
    for (int vc = 0; vc < 4; ++vc) {
        const int col = warp * 4 + vc;
        if (col < v_cnt) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int k = lane + m * 32;
                if (k < kd) u.tile[k][col] = s_reg[vc][m];
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < total_s; idx += 256) {
        const int r = idx / v_cnt;
        const int c = idx - r * v_cnt;
        state_out[h_off + static_cast<size_t>(r) * vd + (v_base + c)] = u.tile[r][c];
    }
}

// ---------------------------------------------------------------- Host launchers

template <typename T>
int launch_gdn_gated_rmsnorm(
    const float* y_htv, const T* proj, const float* norm_w, T* out,
    int tokens, int heads, int vd, int proj_cols, int z_offset, float eps, cudaStream_t stream
) {
    gdn_gated_rmsnorm_kernel<T><<<tokens * heads, qwen4::pick_threads(vd), 0, stream>>>(
        y_htv, proj, norm_w, out, tokens, heads, vd, proj_cols, z_offset, eps
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_gdn_decode_step(
    const T* proj, const T* past_in, const T* conv_w,
    const float* state_in, const float* decay_w, const float* dt_bias, const float* norm_w,
    float* scratch_mixed, float* scratch_y, T* out, float* state_out, T* past_out,
    int key_heads, int heads, int kd, int vd, int kernel_size, float eps, cudaStream_t stream
) {
    const int qkv_dim = 2 * key_heads * kd + heads * vd;
    const int z_dim = heads * vd;
    const int proj_cols = qkv_dim + z_dim + 2 * heads;
    const int a_offset = qkv_dim + z_dim;
    const int b_offset = a_offset + heads;

    bool vec_conv = false;
    if constexpr (sizeof(T) == 2) {
        const int keep = kernel_size - 1;
        if (keep <= 8 && (qkv_dim & 7) == 0
            && ((reinterpret_cast<uintptr_t>(proj) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(conv_w) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(scratch_mixed) & 15u) == 0u)
            && (keep == 0 || (((reinterpret_cast<uintptr_t>(past_in) & 15u) == 0u)
                              && (past_out == nullptr || ((reinterpret_cast<uintptr_t>(past_out) & 15u) == 0u))))) {
            const int n8 = qkv_dim >> 3;
            gdn_conv1d_silu_decode_bf16_vec8_kernel<<<(n8 + 127) / 128, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(proj),
                reinterpret_cast<const __nv_bfloat16*>(past_in),
                reinterpret_cast<const __nv_bfloat16*>(conv_w),
                scratch_mixed,
                reinterpret_cast<__nv_bfloat16*>(past_out),
                qkv_dim,
                kernel_size
            );
            vec_conv = true;
        }
    }
    if (!vec_conv) {
        gdn_conv1d_silu_decode_kernel<T><<<(qkv_dim + 255) / 256, 256, 0, stream>>>(
            proj, past_in, conv_w, scratch_mixed, past_out, qkv_dim, kernel_size
        );
    }
    QWEN4_CUDA_CHECK_LAST();

    gdn_delta_rule_decode_kernel<T><<<dim3(heads, (vd + 31) / 32), dim3(16, 16), 0, stream>>>(
        scratch_mixed, proj, decay_w, dt_bias, state_in, state_out, scratch_y,
        key_heads, heads, kd, vd, a_offset, b_offset
    );
    QWEN4_CUDA_CHECK_LAST();

    return launch_gdn_gated_rmsnorm<T>(scratch_y, proj, norm_w, out, 1, heads, vd, proj_cols, qkv_dim, eps, stream);
}

template <typename T>
int launch_gdn_prefill_prep(
    const T* proj, const T* past_in, const T* conv_w,
    const float* decay_w, const float* dt_bias, float* scratch_mixed,
    float* q_out, float* k_out, float* v_out, float* decay_out, float* beta_out, T* past_out,
    int tokens, int key_heads, int heads, int kd, int vd, int kernel_size, cudaStream_t stream
) {
    const int qkv_dim = 2 * key_heads * kd + heads * vd;
    const int z_dim = heads * vd;
    const int proj_cols = qkv_dim + z_dim + 2 * heads;
    const int a_offset = qkv_dim + z_dim;
    const int b_offset = a_offset + heads;

    gdn_conv1d_silu_prefill_kernel<T><<<dim3((qkv_dim + 127) / 128, (tokens + 15) / 16), 128, 0, stream>>>(
        proj, past_in, conv_w, scratch_mixed, past_out, tokens, qkv_dim, proj_cols, kernel_size
    );
    QWEN4_CUDA_CHECK_LAST();

    gdn_prep_qkvd_prefill_kernel<T><<<dim3(tokens, heads), 128, 0, stream>>>(
        scratch_mixed, proj, decay_w, dt_bias, q_out, k_out, v_out, decay_out, beta_out,
        tokens, key_heads, heads, kd, vd, qkv_dim, proj_cols, a_offset, b_offset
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
    const dim3 grid(heads, (vd + 31) / 32);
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
    if (chunk_size == 64) {
        gdn_chunk_mask_and_inv_64_kernel<<<grid, 256, 0, stream>>>(
            raw_lower, raw_within, total, inv_out, within_out, blocks
        );
    } else {
        gdn_chunk_mask_and_inv_kernel<<<grid, 64, 0, stream>>>(
            raw_lower, raw_within, total, inv_out, within_out, blocks, chunk_size
        );
    }
    return static_cast<int>(cudaGetLastError());
}

int qwen4_gdn_chunk_recurrence_f32(
    const float* new_v, const float* reads, const float* q_decayed, const float* k_decayed,
    const float* within, const float* block_decay, const float* state_in,
    float* state_out, float* y_out,
    int heads, int tokens, int blocks, int chunk_size, int kd, int vd, cudaStream_t stream
) {
    const dim3 grid(heads, (vd + 31) / 32);
    const dim3 block(32, 8);
    gdn_chunk_recurrence_kernel<<<grid, block, 0, stream>>>(
        new_v, reads, q_decayed, k_decayed, within, block_decay, state_in, state_out, y_out,
        tokens, blocks, chunk_size, kd, vd
    );
    return static_cast<int>(cudaGetLastError());
}

// Strict IEEE-FP32 strided batched row-major SGEMM for zero-alloc static GDN prefill scratch:
//   trans_b == 0: C[b, M, N] = A[b, M, K] @ B[b, K, N]
//   trans_b != 0: C[b, M, N] = A[b, M, K] @ B[b, N, K]^T
int qwen4_cublas_sgemm_strided_batched(
    void* handle, int trans_b,
    const float* a, const float* b, float* c,
    int m, int n, int k, int batch_count
) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasOperation_t op_a = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int lda = trans_b ? k : n;
    const long long stride_a = static_cast<long long>(n) * static_cast<long long>(k);
    const long long stride_b = static_cast<long long>(m) * static_cast<long long>(k);
    const long long stride_c = static_cast<long long>(m) * static_cast<long long>(n);
    return static_cast<int>(cublasSgemmStridedBatched(
        reinterpret_cast<cublasHandle_t>(handle),
        op_a, CUBLAS_OP_N,
        n, m, k,
        &alpha,
        b, lda, stride_a,
        a, k, stride_b,
        &beta,
        c, n, stride_c,
        batch_count
    ));
}

}  // extern "C"
