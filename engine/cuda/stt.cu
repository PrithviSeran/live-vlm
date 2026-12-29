#include "common.cuh"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

template <typename T>
__global__ void stt_embed_sum_kernel(
    const T* __restrict__ text_emb,
    const T* __restrict__ audio_emb,
    const uint32_t* __restrict__ codes,
    T* __restrict__ out,
    uint32_t text_tok,
    int n_q,
    int audio_vocab,
    int d_model
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= d_model) return;
    float acc = qwen4::to_f32(text_emb[static_cast<size_t>(text_tok) * static_cast<size_t>(d_model) + d]);
    for (int q = 0; q < n_q; ++q) {
        const uint32_t code = codes[q];
        if (code < static_cast<uint32_t>(audio_vocab)) {
            const size_t row = static_cast<size_t>(q) * static_cast<size_t>(audio_vocab) + static_cast<size_t>(code);
            acc += qwen4::to_f32(audio_emb[row * static_cast<size_t>(d_model) + d]);
        }
    }
    out[d] = qwen4::from_f32<T>(acc);
}

template <typename T>
__global__ void stt_qkv_rope_ring_kernel(
    const T* __restrict__ qkv,
    const float* __restrict__ inv_freq,
    T* __restrict__ q_out,
    T* __restrict__ k_cache,
    T* __restrict__ v_cache,
    uint32_t pos,
    int slot,
    int heads,
    int context,
    int head_dim
) {
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const int half = head_dim >> 1;
    if (h >= heads || i >= half) return;

    const float angle = static_cast<float>(pos) * inv_freq[i];
    float s, c;
    sincosf(angle, &s, &c);

    const size_t d_model = static_cast<size_t>(heads) * static_cast<size_t>(head_dim);
    const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim) + static_cast<size_t>(2 * i);

    const float q0 = qwen4::to_f32(qkv[h_off]);
    const float q1 = qwen4::to_f32(qkv[h_off + 1]);
    q_out[h_off] = qwen4::from_f32<T>(q0 * c - q1 * s);
    q_out[h_off + 1] = qwen4::from_f32<T>(q0 * s + q1 * c);

    const float k0 = qwen4::to_f32(qkv[d_model + h_off]);
    const float k1 = qwen4::to_f32(qkv[d_model + h_off + 1]);
    const size_t kv_off =
        (static_cast<size_t>(h) * static_cast<size_t>(context) + static_cast<size_t>(slot)) *
            static_cast<size_t>(head_dim) +
        static_cast<size_t>(2 * i);
    k_cache[kv_off] = qwen4::from_f32<T>(k0 * c - k1 * s);
    k_cache[kv_off + 1] = qwen4::from_f32<T>(k0 * s + k1 * c);

    v_cache[kv_off] = qkv[2 * d_model + h_off];
    v_cache[kv_off + 1] = qkv[2 * d_model + h_off + 1];
}

template <typename T>
__global__ void stt_silu_mul_kernel(
    const T* __restrict__ gate_up,
    T* __restrict__ out,
    int hidden
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const float g = qwen4::to_f32(gate_up[i]);
    const float u = qwen4::to_f32(gate_up[hidden + i]);
    out[i] = qwen4::from_f32<T>(qwen4::silu_f32(g) * u);
}

// Ranks valid non-NaN floats above NaN (including -INFINITY), inactive lanes (0xffffffffu) last,
// and breaks ties by lowest index.
__device__ __forceinline__ bool stt_is_better_argmax(
    float cand_v,
    uint32_t cand_i,
    float cur_v,
    uint32_t cur_i
) {
    if (cand_i == 0xffffffffu) return false;
    if (cur_i == 0xffffffffu) return true;
    const bool cand_nan = isnan(cand_v);
    const bool cur_nan = isnan(cur_v);
    if (cand_nan != cur_nan) return !cand_nan;
    if (cand_nan) return cand_i < cur_i;
    return cand_v > cur_v || (cand_v == cur_v && cand_i < cur_i);
}

template <typename T>
__global__ void stt_pack_out_kernel(
    const T* __restrict__ logits,
    const T* __restrict__ extra2,
    float* __restrict__ out_pair,
    int vocab,
    int extra_dim
) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];

    float best_v = -INFINITY;
    uint32_t best_i = 0xffffffffu;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = qwen4::to_f32(logits[i]);
        const uint32_t idx = static_cast<uint32_t>(i);
        if (stt_is_better_argmax(v, idx, best_v, best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float ov = s_val[threadIdx.x + stride];
            const uint32_t oi = s_idx[threadIdx.x + stride];
            if (stt_is_better_argmax(ov, oi, s_val[threadIdx.x], s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = ov;
                s_idx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const uint32_t winner = (s_idx[0] == 0xffffffffu) ? 0u : s_idx[0];
        out_pair[0] = __uint_as_float(winner);

        float max_e = -INFINITY;
        for (int j = 0; j < extra_dim; ++j) {
            const float v = qwen4::to_f32(extra2[j]);
            if (!isnan(v)) {
                max_e = fmaxf(max_e, v);
            }
        }
        float sum_e = 0.0f;
        float e0 = 0.0f;
        if (isfinite(max_e)) {
            for (int j = 0; j < extra_dim; ++j) {
                const float v = qwen4::to_f32(extra2[j]);
                const float ex = isnan(v) ? 0.0f : expf(v - max_e);
                if (j == 0) e0 = ex;
                sum_e += ex;
            }
        }
        out_pair[1] = (isfinite(max_e) && sum_e > 0.0f) ? (e0 / sum_e) : 0.0f;
    }
}

template <typename T>
int launch_embed_sum(
    const T* text_emb, const T* audio_emb, const uint32_t* codes, T* out,
    uint32_t text_tok, int n_q, int audio_vocab, int d_model, cudaStream_t stream
) {
    const int threads = 256;
    const int blocks = (d_model + threads - 1) / threads;
    stt_embed_sum_kernel<T><<<blocks, threads, 0, stream>>>(
        text_emb, audio_emb, codes, out, text_tok, n_q, audio_vocab, d_model
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_qkv_rope_ring(
    const T* qkv, const float* inv_freq, T* q_out, T* k_cache, T* v_cache,
    uint32_t pos, int slot, int heads, int context, int head_dim, cudaStream_t stream
) {
    const int threads = head_dim >> 1;
    stt_qkv_rope_ring_kernel<T><<<heads, threads, 0, stream>>>(
        qkv, inv_freq, q_out, k_cache, v_cache, pos, slot, heads, context, head_dim
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_silu_mul(const T* gate_up, T* out, int hidden, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = (hidden + threads - 1) / threads;
    stt_silu_mul_kernel<T><<<blocks, threads, 0, stream>>>(gate_up, out, hidden);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_pack_out(const T* logits, const T* extra2, float* out_pair, int vocab, int extra_dim, cudaStream_t stream) {
    stt_pack_out_kernel<T><<<1, 256, 0, stream>>>(logits, extra2, out_pair, vocab, extra_dim);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

int stt_embed_sum_f32(
    const float* text_emb, const float* audio_emb, const uint32_t* codes, float* out,
    uint32_t text_tok, int n_q, int audio_vocab, int d_model, cudaStream_t stream
) {
    return launch_embed_sum<float>(text_emb, audio_emb, codes, out, text_tok, n_q, audio_vocab, d_model, stream);
}

int stt_embed_sum_bf16(
    const __nv_bfloat16* text_emb, const __nv_bfloat16* audio_emb, const uint32_t* codes, __nv_bfloat16* out,
    uint32_t text_tok, int n_q, int audio_vocab, int d_model, cudaStream_t stream
) {
    return launch_embed_sum<__nv_bfloat16>(text_emb, audio_emb, codes, out, text_tok, n_q, audio_vocab, d_model, stream);
}

int stt_qkv_rope_ring_f32(
    const float* qkv, const float* inv_freq, float* q_out, float* k_cache, float* v_cache,
    uint32_t pos, int slot, int heads, int context, int head_dim, cudaStream_t stream
) {
    return launch_qkv_rope_ring<float>(qkv, inv_freq, q_out, k_cache, v_cache, pos, slot, heads, context, head_dim, stream);
}

int stt_qkv_rope_ring_bf16(
    const __nv_bfloat16* qkv, const float* inv_freq, __nv_bfloat16* q_out, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    uint32_t pos, int slot, int heads, int context, int head_dim, cudaStream_t stream
) {
    return launch_qkv_rope_ring<__nv_bfloat16>(qkv, inv_freq, q_out, k_cache, v_cache, pos, slot, heads, context, head_dim, stream);
}

int stt_silu_mul_f32(const float* gate_up, float* out, int hidden, cudaStream_t stream) {
    return launch_silu_mul<float>(gate_up, out, hidden, stream);
}

int stt_silu_mul_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int hidden, cudaStream_t stream) {
    return launch_silu_mul<__nv_bfloat16>(gate_up, out, hidden, stream);
}

int stt_pack_out_f32(const float* logits, const float* extra2, float* out_pair, int vocab, int extra_dim, cudaStream_t stream) {
    return launch_pack_out<float>(logits, extra2, out_pair, vocab, extra_dim, stream);
}

int stt_pack_out_bf16(const __nv_bfloat16* logits, const __nv_bfloat16* extra2, float* out_pair, int vocab, int extra_dim, cudaStream_t stream) {
    return launch_pack_out<__nv_bfloat16>(logits, extra2, out_pair, vocab, extra_dim, stream);
}

}  // extern "C"
