#include "common.cuh"

#include <math.h>
#include <stddef.h>

namespace {

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// Fuses Layer-1 Ngram gating + 3 grouped RmsNorms (`key_norm`, `query_norm`, `conv_norm`) in one pass:
//   key   = key_norm(k_raw)                     [T, streams, hidden]
//   query = query_norm(x)                       [T, streams, hidden]
//   match = sum(key * query) / sqrt(hidden)     [T, streams]
//   str   = sqrt(max(|match|, 1e-6)) * sign(match)
//   gated = val * sigmoid(str)                  [T, streams, hidden]
//   cin   = conv_norm(gated)                    [T, streams, hidden]
// Grid = dim3(tokens, streams), Block = pick_threads(hidden) (<= 256).
template <typename T>
__global__ void ngram_gate_conv_norm_kernel(
    const T* __restrict__ x,
    const T* __restrict__ k_raw,
    const T* __restrict__ val,
    const float* __restrict__ key_scale,
    const float* __restrict__ query_scale,
    const float* __restrict__ conv_scale,
    T* __restrict__ gated_out,
    T* __restrict__ conv_in_out,
    int hidden,
    int streams,
    float eps
) {
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const size_t H = static_cast<size_t>(hidden);
    const size_t S = static_cast<size_t>(streams);
    const size_t stream_off = static_cast<size_t>(s) * H;
    const size_t base = static_cast<size_t>(t) * S * H + stream_off;

    const T* x_ptr = x + base;
    const T* k_ptr = k_raw + base;
    const T* v_ptr = val + static_cast<size_t>(t) * H;
    const float* ks = key_scale + stream_off;
    const float* qs = query_scale + stream_off;
    const float* cs = conv_scale + stream_off;
    T* g_out = gated_out + base;
    T* c_out = conv_in_out + base;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float smem_a[8];
    __shared__ float smem_b[8];
    __shared__ float s_inv_k;
    __shared__ float s_inv_q;
    __shared__ float s_gate;
    __shared__ float s_inv_c;

    // Pass 1: RMS denominators for k_raw and x simultaneously.
    float sum_k2 = 0.0f;
    float sum_x2 = 0.0f;
    for (size_t j = tid; j < H; j += blockDim.x) {
        const float kv = qwen4::to_f32(k_ptr[j]);
        const float xv = qwen4::to_f32(x_ptr[j]);
        sum_k2 = fmaf(kv, kv, sum_k2);
        sum_x2 = fmaf(xv, xv, sum_x2);
    }
    sum_k2 = qwen4::warp_reduce_sum(sum_k2);
    sum_x2 = qwen4::warp_reduce_sum(sum_x2);
    if (lane == 0) {
        smem_a[warp] = sum_k2;
        smem_b[warp] = sum_x2;
    }
    __syncthreads();

    float tk = (tid < nwarps) ? smem_a[tid] : 0.0f;
    float tx = (tid < nwarps) ? smem_b[tid] : 0.0f;
    if (warp == 0) {
        tk = qwen4::warp_reduce_sum(tk);
        tx = qwen4::warp_reduce_sum(tx);
    }
    if (tid == 0) {
        s_inv_k = 1.0f / sqrtf(tk / static_cast<float>(hidden) + eps);
        s_inv_q = 1.0f / sqrtf(tx / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    const float inv_k = s_inv_k;
    const float inv_q = s_inv_q;

    // Pass 2: dot(key_norm, query_norm) AND val^2 (since gated = val * gate, rms(val * gate) = |gate| * rms(val),
    // but computing exact sum(gated^2) after quantization matches model.rs:455 bit-for-bit!).
    float dot = 0.0f;
    for (size_t j = tid; j < H; j += blockDim.x) {
        const float kn = qwen4::to_f32(qwen4::from_f32<T>(qwen4::to_f32(k_ptr[j]) * inv_k * ks[j]));
        const float qn = qwen4::to_f32(qwen4::from_f32<T>(qwen4::to_f32(x_ptr[j]) * inv_q * qs[j]));
        dot = fmaf(kn, qn, dot);
    }
    dot = qwen4::warp_reduce_sum(dot);
    if (lane == 0) smem_a[warp] = dot;
    __syncthreads();

    float total_dot = (tid < nwarps) ? smem_a[tid] : 0.0f;
    if (warp == 0) total_dot = qwen4::warp_reduce_sum(total_dot);
    if (tid == 0) {
        const float m = total_dot / sqrtf(static_cast<float>(hidden));
        const float sgn = (m > 0.0f) ? 1.0f : ((m < 0.0f) ? -1.0f : 0.0f);
        const float strength = sqrtf(fmaxf(fabsf(m), 1e-6f)) * sgn;
        s_gate = 1.0f / (1.0f + expf(-strength));
    }
    __syncthreads();
    const float gate = s_gate;

    // Pass 3: compute gated = val * gate, write gated_out, and compute sum_sq for conv_norm.
    float sum_g2 = 0.0f;
    for (size_t j = tid; j < H; j += blockDim.x) {
        const T g_val = qwen4::from_f32<T>(qwen4::to_f32(v_ptr[j]) * gate);
        g_out[j] = g_val;
        const float gf = qwen4::to_f32(g_val);
        sum_g2 = fmaf(gf, gf, sum_g2);
    }
    sum_g2 = qwen4::warp_reduce_sum(sum_g2);
    if (lane == 0) smem_b[warp] = sum_g2;
    __syncthreads();

    float tg = (tid < nwarps) ? smem_b[tid] : 0.0f;
    if (warp == 0) tg = qwen4::warp_reduce_sum(tg);
    if (tid == 0) s_inv_c = 1.0f / sqrtf(tg / static_cast<float>(hidden) + eps);
    __syncthreads();
    const float inv_c = s_inv_c;

    // Pass 4: write conv_in_out = conv_norm(gated).
    for (size_t j = tid; j < H; j += blockDim.x) {
        c_out[j] = qwen4::from_f32<T>(qwen4::to_f32(g_out[j]) * inv_c * cs[j]);
    }
}

// Causal dilated depthwise conv1d + silu + residual add (`gated + silu(near)`) + exact `new_past` output.
// Works for arbitrary T >= 1, kernel_size >= 1, dilation >= 1 (keep = (kernel_size - 1) * dilation).
// Grid = dim3(ceil(wide / 256)), Block = 256. Each thread owns one channel `c` across `tokens` and `keep`.
template <typename T>
__global__ void ngram_dilated_conv_silu_add_kernel(
    const T* __restrict__ conv_in,
    const T* __restrict__ past_in,
    const T* __restrict__ weight,
    const T* __restrict__ gated,
    T* __restrict__ out,
    T* __restrict__ past_out,
    int tokens,
    int wide,
    int kernel_size,
    int dilation
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= wide) return;

    const size_t W = static_cast<size_t>(wide);
    const size_t C = static_cast<size_t>(c);
    const int keep = (kernel_size - 1) * dilation;

    auto read_joined = [&](int r) -> float {
        if (r < keep) {
            return qwen4::to_f32(past_in[static_cast<size_t>(r) * W + C]);
        }
        return qwen4::to_f32(conv_in[static_cast<size_t>(r - keep) * W + C]);
    };

    for (int t = 0; t < tokens; ++t) {
        float acc = 0.0f;
        for (int j = 0; j < kernel_size; ++j) {
            const float w = qwen4::to_f32(weight[static_cast<size_t>(j) * W + C]);
            acc = fmaf(read_joined(t + j * dilation), w, acc);
        }
        const size_t idx = static_cast<size_t>(t) * W + C;
        out[idx] = qwen4::from_f32<T>(qwen4::to_f32(gated[idx]) + silu_f32(acc));
    }

    for (int r = 0; r < keep; ++r) {
        const int src_r = tokens + r;
        const T val = (src_r < keep)
            ? past_in[static_cast<size_t>(src_r) * W + C]
            : conv_in[static_cast<size_t>(src_r - keep) * W + C];
        past_out[static_cast<size_t>(r) * W + C] = val;
    }
}

template <typename T>
int launch_ngram(
    const T* x,
    const T* k_raw,
    const T* val,
    const float* key_scale,
    const float* query_scale,
    const float* conv_scale,
    const T* past_in,
    const T* conv_w,
    T* scratch_gated,
    T* scratch_conv_in,
    T* out,
    T* past_out,
    int tokens,
    int hidden,
    int streams,
    int kernel_size,
    int dilation,
    float eps,
    cudaStream_t stream
) {
    if (tokens <= 0 || hidden <= 0 || streams <= 0) return static_cast<int>(cudaSuccess);
    int threads = 32;
    if (hidden >= 256) threads = 256;
    else if (hidden >= 128) threads = 128;
    else if (hidden >= 64) threads = 64;

    const dim3 gate_grid(tokens, streams);
    ngram_gate_conv_norm_kernel<T><<<gate_grid, threads, 0, stream>>>(
        x, k_raw, val, key_scale, query_scale, conv_scale, scratch_gated, scratch_conv_in, hidden, streams, eps
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const int wide = streams * hidden;
    const int conv_blocks = (wide + 255) / 256;
    ngram_dilated_conv_silu_add_kernel<T><<<conv_blocks, 256, 0, stream>>>(
        scratch_conv_in, past_in, conv_w, scratch_gated, out, past_out, tokens, wide, kernel_size, dilation
    );
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

int qwen4_ngram_f32(
    const float* x, const float* k_raw, const float* val,
    const float* key_scale, const float* query_scale, const float* conv_scale,
    const float* past_in, const float* conv_w,
    float* scratch_gated, float* scratch_conv_in, float* out, float* past_out,
    int tokens, int hidden, int streams, int kernel_size, int dilation, float eps, cudaStream_t stream
) {
    return launch_ngram<float>(
        x, k_raw, val, key_scale, query_scale, conv_scale, past_in, conv_w,
        scratch_gated, scratch_conv_in, out, past_out,
        tokens, hidden, streams, kernel_size, dilation, eps, stream
    );
}

int qwen4_ngram_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* k_raw, const __nv_bfloat16* val,
    const float* key_scale, const float* query_scale, const float* conv_scale,
    const __nv_bfloat16* past_in, const __nv_bfloat16* conv_w,
    __nv_bfloat16* scratch_gated, __nv_bfloat16* scratch_conv_in, __nv_bfloat16* out, __nv_bfloat16* past_out,
    int tokens, int hidden, int streams, int kernel_size, int dilation, float eps, cudaStream_t stream
) {
    return launch_ngram<__nv_bfloat16>(
        x, k_raw, val, key_scale, query_scale, conv_scale, past_in, conv_w,
        scratch_gated, scratch_conv_in, out, past_out,
        tokens, hidden, streams, kernel_size, dilation, eps, stream
    );
}

}  // extern "C"
