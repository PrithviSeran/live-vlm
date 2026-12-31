// Multi-slot parallel batched decode kernels (`B = 2, 4, 8`) for Qwen4-35B-A3B BF16 / tiny F32.
//
// Reuses `gdn_common.cuh` and `attn_common.cuh` inline helpers directly for 0-ULP bit-exact parity
// with solo `B = 1` execution, while processing independent user slots in parallel via `blockIdx.z`
// / `blockIdx.y` and skipping inactive padded lanes via `params->valid_mask`.
//
// See `Parallel Multi-User H200 Inference design.md` (Section 3.3–3.5).

#include "attn_common.cuh"
#include "gdn_common.cuh"

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int BATCH_MAX_B = 8;
constexpr int BATCH_SCORE_BLOCKS = 64;

struct BatchDecodeParams {
    uint32_t valid_mask;                  // bit b == 1 iff lane b is an active real slot
    uint32_t tokens[BATCH_MAX_B];         // unread token_id[b]
    uint32_t pos[BATCH_MAX_B][3];         // 3D mRoPE [t, h, w] per lane
    int32_t  past_lens[BATCH_MAX_B];      // cs.kv_len before this step
    uint32_t last2[BATCH_MAX_B][2];       // state.last[2] per lane for GPU Ngram hash
    uint64_t active_buf_ptrs[BATCH_MAX_B];// slot[b].active_buf (dummy_active_buf if inactive)
    uint64_t k_slab_ptrs[BATCH_MAX_B];    // slot[b].k_slab (dummy_kv_slab if inactive)
    uint64_t v_slab_ptrs[BATCH_MAX_B];    // slot[b].v_slab (dummy_kv_slab if inactive)
    uint64_t idx_slab_ptrs[BATCH_MAX_B];  // slot[b].index_slab (dummy_idx_slab if inactive)
    uint64_t catchup_h_ptrs[BATCH_MAX_B]; // slot[b].mtp_catchup_ring[ring_idx] (0 if full/inactive)
};

// ---------------------------------------------------------------- Helper 1: Embed + 3D mRoPE (B lanes)

template <typename T>
__global__ void batch_embed_rope_kernel(
    const BatchDecodeParams* __restrict__ params,
    const T* __restrict__ embed_table,
    const int32_t* __restrict__ inv_axis,
    const float* __restrict__ inv_freq,
    T* __restrict__ h_out,
    T* __restrict__ cos_out,
    T* __restrict__ sin_out,
    int hidden,
    int hc_count,
    int rotary,
    int batch_b
) {
    const int b = blockIdx.y;
    if (b >= batch_b) return;
    const int wide = hc_count * hidden;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = (params->valid_mask & (1u << b)) != 0u;
    if (idx < wide) {
        const int d = idx % hidden;
        const size_t dst = static_cast<size_t>(b) * wide + idx;
        h_out[dst] = valid
            ? embed_table[static_cast<size_t>(params->tokens[b]) * hidden + d]
            : qwen4::from_f32<T>(0.0f);
    }
    if (blockIdx.x == 0) {
        qwen4::compute_mrope_cos_sin<T>(
            params->pos[b], inv_axis, inv_freq,
            cos_out + static_cast<size_t>(b) * rotary,
            sin_out + static_cast<size_t>(b) * rotary,
            rotary
        );
    }
}

// ---------------------------------------------------------------- Helper 2: Multi-Slot GPU Ngram Gather

__device__ __forceinline__ int64_t batch_wrap_mul_i64(uint32_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}

template <typename T>
__global__ void batch_ngram_gather_gpu_kernel(
    const BatchDecodeParams* __restrict__ params,
    const uint64_t* __restrict__ shard_ptrs,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ sizes,
    const int64_t* __restrict__ offsets,
    T* __restrict__ out,
    int batch_b,
    int num_heads,
    int per_ngram,
    size_t part_rows,
    int width,
    uint32_t eos
) {
    const int b = blockIdx.y;
    const int h = blockIdx.x;
    if (b >= batch_b || h >= num_heads) return;
    const size_t dst_base = (static_cast<size_t>(b) * num_heads + h) * width;
    if (!(params->valid_mask & (1u << b))) {
        for (int d = threadIdx.x; d < width; d += blockDim.x) {
            out[dst_base + d] = qwen4::from_f32<T>(0.0f);
        }
        return;
    }
    const uint32_t cur = params->tokens[b];
    const uint32_t one = params->last2[b][1];
    const uint32_t two = (one == eos) ? eos : params->last2[b][0];
    const int n = h / per_ngram; // 0 => bigram, 1 => trigram
    int64_t mix = batch_wrap_mul_i64(cur, multipliers[0]) ^ batch_wrap_mul_i64(one, multipliers[1]);
    if (n >= 1) {
        mix ^= batch_wrap_mul_i64(two, multipliers[2]);
    }
    const int64_t sz = sizes[h];
    int64_t rem = mix % sz;
    if (rem < 0) rem += sz;
    const size_t row = static_cast<size_t>(rem + offsets[h]);
    const T* src = reinterpret_cast<const T*>(static_cast<uintptr_t>(shard_ptrs[row / part_rows]))
        + (row % part_rows) * static_cast<size_t>(width);
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        out[dst_base + d] = src[d];
    }
}

// ---------------------------------------------------------------- Helper 3: Scatter `pending_h` & `last_hidden`

template <typename T>
__global__ void batch_scatter_last_states_kernel(
    const BatchDecodeParams* __restrict__ params,
    const T* __restrict__ final_h_wide,
    const T* __restrict__ final_last_hidden,
    uint64_t pending_h_offset,
    uint64_t last_hidden_offset,
    int wide,
    int hidden,
    int has_mtp,
    int batch_b
) {
    const int b = blockIdx.y;
    if (b >= batch_b || !(params->valid_mask & (1u << b))) return;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t act = params->active_buf_ptrs[b];

    if (has_mtp && idx < wide) {
        T* pend_dst = reinterpret_cast<T*>(act + pending_h_offset);
        const uint64_t ring_ptr = params->catchup_h_ptrs[b];
        if (ring_ptr != 0u) {
            // Save PREVIOUS `pending_h` into this slot's 64-entry MTP catch-up ring BEFORE overwriting.
            reinterpret_cast<T*>(ring_ptr)[idx] = pend_dst[idx];
        }
        pend_dst[idx] = final_h_wide[static_cast<size_t>(b) * wide + idx];
    }
    if (idx < hidden) {
        reinterpret_cast<T*>(act + last_hidden_offset)[idx] = final_last_hidden[static_cast<size_t>(b) * hidden + idx];
    }
}

// ---------------------------------------------------------------- Stateful Kernel 3: Multi-Slot Layer-1 Ngram Conv

template <typename T>
__global__ void batch_ngram_conv_silu_add_kernel(
    const BatchDecodeParams* __restrict__ params,
    const T* __restrict__ conv_in,
    const T* __restrict__ gated,
    const T* __restrict__ conv_w,
    T* __restrict__ out,
    uint64_t ngram_conv_offset,
    int wide,
    int kernel_size,
    int dilation,
    int batch_b
) {
    const int b = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_b || c >= wide) return;
    if (!(params->valid_mask & (1u << b))) {
        out[static_cast<size_t>(b) * wide + c] = qwen4::from_f32<T>(0.0f);
        return;
    }

    const int keep = (kernel_size - 1) * dilation;
    T* past = reinterpret_cast<T*>(params->active_buf_ptrs[b] + ngram_conv_offset);

    T p_reg[16];
    for (int i = 0; i < keep; ++i) {
        p_reg[i] = past[static_cast<size_t>(i) * wide + c];
    }
    const T cur = conv_in[static_cast<size_t>(b) * wide + c];
    float acc = 0.0f;
    for (int k = 0; k < kernel_size - 1; ++k) {
        acc = fmaf(qwen4::to_f32(p_reg[k * dilation]), qwen4::to_f32(conv_w[static_cast<size_t>(k) * wide + c]), acc);
    }
    acc = fmaf(qwen4::to_f32(cur), qwen4::to_f32(conv_w[static_cast<size_t>(kernel_size - 1) * wide + c]), acc);

    // Shift history in-place safely from registers.
    for (int i = 0; i < keep - 1; ++i) {
        past[static_cast<size_t>(i) * wide + c] = p_reg[i + 1];
    }
    if (keep > 0) {
        past[static_cast<size_t>(keep - 1) * wide + c] = cur;
    }

    const float near = qwen4::silu_f32(acc);
    const float g = qwen4::to_f32(gated[static_cast<size_t>(b) * wide + c]);
    out[static_cast<size_t>(b) * wide + c] = qwen4::from_f32<T>(g + near);
}

// ---------------------------------------------------------------- Stateful Kernel 1: Multi-Slot Gated DeltaNet

// Vectorized BF16 `uint4` (8-element) multi-slot causal depthwise conv1d + SiLU.
__global__ void batch_gdn_conv1d_silu_bf16_vec8_kernel(
    const BatchDecodeParams* __restrict__ params,
    const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* __restrict__ conv_w,
    float* __restrict__ mixed_f32,
    uint64_t rec_conv_offset,
    int proj_cols,
    int qkv_dim,
    int kernel_size,
    int batch_b
) {
    const int b = blockIdx.y;
    const int n8 = qkv_dim >> 3;
    const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_b || c8 >= n8 || !(params->valid_mask & (1u << b))) return;

    const int keep = kernel_size - 1;
    const uint4* proj8 = reinterpret_cast<const uint4*>(proj + static_cast<size_t>(b) * proj_cols);
    const uint4* conv8 = reinterpret_cast<const uint4*>(conv_w);
    uint4* past8 = reinterpret_cast<uint4*>(params->active_buf_ptrs[b] + rec_conv_offset);
    float4* mixed4 = reinterpret_cast<float4*>(mixed_f32 + static_cast<size_t>(b) * qkv_dim);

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
    for (int k = 0; k < keep; ++k) {
        const size_t idx8 = static_cast<size_t>(k) * n8 + c8;
        const uint4 pr = past8[idx8];
        const uint4 wr = conv8[idx8];
        p_reg[k] = pr;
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

    for (int k = 0; k < keep - 1; ++k) {
        past8[static_cast<size_t>(k) * n8 + c8] = p_reg[k + 1];
    }
    if (keep > 0) {
        past8[static_cast<size_t>(keep - 1) * n8 + c8] = x_cur;
    }

    mixed4[2 * c8] = make_float4(
        qwen4::silu_f32(acc[0]), qwen4::silu_f32(acc[1]),
        qwen4::silu_f32(acc[2]), qwen4::silu_f32(acc[3])
    );
    mixed4[2 * c8 + 1] = make_float4(
        qwen4::silu_f32(acc[4]), qwen4::silu_f32(acc[5]),
        qwen4::silu_f32(acc[6]), qwen4::silu_f32(acc[7])
    );
}

template <typename T>
__global__ void batch_gdn_conv1d_silu_kernel(
    const BatchDecodeParams* __restrict__ params,
    const T* __restrict__ proj,
    const T* __restrict__ conv_w,
    float* __restrict__ mixed_f32,
    uint64_t rec_conv_offset,
    int proj_cols,
    int qkv_dim,
    int kernel_size,
    int batch_b
) {
    const int b = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_b || c >= qkv_dim || !(params->valid_mask & (1u << b))) return;

    const int keep = kernel_size - 1;
    T* past = reinterpret_cast<T*>(params->active_buf_ptrs[b] + rec_conv_offset);
    T p_reg[8];
    for (int k = 0; k < keep; ++k) {
        p_reg[k] = past[static_cast<size_t>(k) * qkv_dim + c];
    }
    const T cur = proj[static_cast<size_t>(b) * proj_cols + c];
    float acc = 0.0f;
    for (int k = 0; k < keep; ++k) {
        acc = fmaf(qwen4::to_f32(p_reg[k]), qwen4::to_f32(conv_w[static_cast<size_t>(k) * qkv_dim + c]), acc);
    }
    acc = fmaf(qwen4::to_f32(cur), qwen4::to_f32(conv_w[static_cast<size_t>(keep) * qkv_dim + c]), acc);

    for (int k = 0; k < keep - 1; ++k) {
        past[static_cast<size_t>(k) * qkv_dim + c] = p_reg[k + 1];
    }
    if (keep > 0) {
        past[static_cast<size_t>(keep - 1) * qkv_dim + c] = cur;
    }
    mixed_f32[static_cast<size_t>(b) * qkv_dim + c] = qwen4::silu_f32(acc);
}

template <typename T>
__global__ void batch_gdn_delta_rule_kernel(
    const BatchDecodeParams* __restrict__ params,
    const float* __restrict__ mixed_f32,
    const T* __restrict__ proj,
    const float* __restrict__ decay_w,
    const float* __restrict__ dt_bias,
    float* __restrict__ y_out,
    uint64_t rec_mem_offset,
    int proj_cols,
    int key_heads,
    int heads,
    int kd,
    int vd,
    int batch_b
) {
    const int b = blockIdx.z;
    if (b >= batch_b || !(params->valid_mask & (1u << b))) return;
    const int h = blockIdx.x;
    const int v_tile = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int v0 = v_tile * 32 + tx * 2;

    const int share = heads / key_heads;
    const int kh = h / share;
    const int keys_dim = key_heads * kd;
    const int qkv_dim = 2 * keys_dim + heads * vd;
    const int a_offset = qkv_dim + heads * vd;
    const int b_offset = a_offset + heads;

    const float* mix_b = mixed_f32 + static_cast<size_t>(b) * qkv_dim;
    const T* proj_b = proj + static_cast<size_t>(b) * proj_cols;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_g;
    __shared__ float s_beta;

    qwen4::gdn_prep_qk_gb_16x16<T>(
        mix_b + kh * kd,
        mix_b + keys_dim + kh * kd,
        proj_b,
        decay_w,
        dt_bias,
        h,
        kd,
        a_offset,
        b_offset,
        tid,
        s_q,
        s_k,
        s_g,
        s_beta
    );

    float* state = reinterpret_cast<float*>(params->active_buf_ptrs[b] + rec_mem_offset);
    const size_t h_off = static_cast<size_t>(h) * kd * vd;
    float2 s_reg[8];
    qwen4::gdn_load_state_16x32(state, h_off, kd, vd, v0, ty, s_reg);
    qwen4::gdn_rank1_step_16x32<true>(
        s_reg,
        s_q,
        s_k,
        mix_b + 2 * keys_dim + h * vd,
        s_g,
        s_beta,
        kd,
        vd,
        tx,
        ty,
        v0,
        y_out + (static_cast<size_t>(b) * heads + h) * vd
    );
    qwen4::gdn_store_state_16x32(state, h_off, kd, vd, v0, ty, s_reg);
}

template <typename T>
__global__ void batch_gdn_epilogue_kernel(
    const BatchDecodeParams* __restrict__ params,
    const float* __restrict__ y_f32,
    const T* __restrict__ proj,
    const float* __restrict__ norm_w,
    T* __restrict__ out,
    int proj_cols,
    int z_offset,
    int heads,
    int vd,
    float eps,
    int batch_b
) {
    const int b = blockIdx.y;
    const int h = blockIdx.x;
    if (b >= batch_b || h >= heads) return;
    T* dst = out + (static_cast<size_t>(b) * heads + h) * vd;
    if (!(params->valid_mask & (1u << b))) {
        for (int d = threadIdx.x; d < vd; d += blockDim.x) {
            dst[d] = qwen4::from_f32<T>(0.0f);
        }
        return;
    }
    const float* y_row = y_f32 + (static_cast<size_t>(b) * heads + h) * vd;
    const T* z_row = proj + static_cast<size_t>(b) * proj_cols + z_offset + static_cast<size_t>(h) * vd;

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
        const float val = y_row[d] * inv * norm_w[d] * qwen4::sigmoid_f32(qwen4::to_f32(z_row[d]));
        dst[d] = qwen4::from_f32<T>(val);
    }
}

// ---------------------------------------------------------------- Stateful Kernel 2: Multi-Slot Sparse Attention

template <typename T>
__global__ void batch_attn_prep_kernel(
    const BatchDecodeParams* __restrict__ params,
    const T* __restrict__ proj,
    const T* __restrict__ cos_in,
    const T* __restrict__ sin_in,
    const float* __restrict__ q_scale,
    const float* __restrict__ k_scale,
    const float* __restrict__ sq_scale,
    const float* __restrict__ sk_scale,
    T* __restrict__ q_out,
    float* __restrict__ sq_out,
    uint64_t kv_layer_byte_off,
    uint64_t idx_layer_byte_off,
    uint64_t tail_offset,
    int heads,
    int kv_heads,
    int dim,
    int search_heads,
    int search_dim,
    int rotary,
    int group,
    int proj_cols,
    float eps,
    int batch_b
) {
    const int b = blockIdx.y;
    const int unit = blockIdx.x;
    if (b >= batch_b || !(params->valid_mask & (1u << b))) return;

    const int past_len = params->past_lens[b];
    const T* proj_b = proj + static_cast<size_t>(b) * proj_cols;
    const T* cos_b = cos_in + static_cast<size_t>(b) * rotary;
    const T* sin_b = sin_in + static_cast<size_t>(b) * rotary;
    T* k_slab = reinterpret_cast<T*>(params->k_slab_ptrs[b] + kv_layer_byte_off);
    T* v_slab = reinterpret_cast<T*>(params->v_slab_ptrs[b] + kv_layer_byte_off);
    float* idx_slab = reinterpret_cast<float*>(params->idx_slab_ptrs[b] + idx_layer_byte_off);
    T* tail = reinterpret_cast<T*>(params->active_buf_ptrs[b] + tail_offset);

    const int k_off = heads * 2 * dim;
    const int v_off = k_off + kv_heads * dim;
    const int sq_off = v_off + kv_heads * dim;
    const int sk_off = sq_off + search_heads * search_dim;

    __shared__ float s_vec[256];

    if (unit < heads) {
        qwen4::rmsnorm_partial_rope_from_src<T, T>(
            s_vec, proj_b + static_cast<size_t>(unit) * (2 * dim), q_scale, cos_b, sin_b,
            q_out + (static_cast<size_t>(b) * heads + unit) * dim, dim, rotary, eps
        );
    } else if (unit < heads + kv_heads) {
        const int kh = unit - heads;
        const size_t kv_idx = (static_cast<size_t>(past_len) * kv_heads + kh) * dim;
        qwen4::rmsnorm_partial_rope_from_src<T, T>(
            s_vec, proj_b + k_off + static_cast<size_t>(kh) * dim, k_scale, cos_b, sin_b,
            k_slab + kv_idx, dim, rotary, eps
        );
        const T* v_src = proj_b + v_off + static_cast<size_t>(kh) * dim;
        T* v_dst = v_slab + kv_idx;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            v_dst[d] = v_src[d];
        }
    } else if (unit < heads + kv_heads + search_heads) {
        const int sh = unit - heads - kv_heads;
        qwen4::rmsnorm_partial_rope_from_src<float, T>(
            s_vec, proj_b + sq_off + static_cast<size_t>(sh) * search_dim, sq_scale, cos_b, sin_b,
            sq_out + (static_cast<size_t>(b) * search_heads + sh) * search_dim, search_dim, rotary, eps
        );
    } else {
        const int tail_len = past_len % group;
        const int tail_stride = search_dim + 2 * rotary;
        const T* sk_src = proj_b + sk_off;
        if (tail_len + 1 < group) {
            T* dst = tail + static_cast<size_t>(tail_len) * tail_stride;
            for (int c = threadIdx.x; c < tail_stride; c += blockDim.x) {
                if (c < search_dim) dst[c] = sk_src[c];
                else if (c < search_dim + rotary) dst[c] = cos_b[c - search_dim];
                else dst[c] = sin_b[c - search_dim - rotary];
            }
        } else {
            const float inv_g = 1.0f / static_cast<float>(group);
            float sq = 0.0f;
            for (int d = threadIdx.x; d < search_dim; d += blockDim.x) {
                float sum = qwen4::to_f32(sk_src[d]);
                for (int r = 0; r < group - 1; ++r) {
                    sum += qwen4::to_f32(tail[static_cast<size_t>(r) * tail_stride + d]);
                }
                const float mean = sum * inv_g;
                s_vec[d] = mean;
                sq = fmaf(mean, mean, sq);
            }
            const T* cos0 = (group == 1) ? cos_b : (tail + search_dim);
            const T* sin0 = (group == 1) ? sin_b : (tail + search_dim + rotary);
            const int g_idx = past_len / group;
            qwen4::rmsnorm_partial_rope_smem<float, T>(
                s_vec, sq, sk_scale, cos0, sin0,
                idx_slab + static_cast<size_t>(g_idx) * search_dim,
                search_dim, rotary, eps
            );
        }
    }
}

__global__ void batch_attn_indexer_score_kernel(
    const BatchDecodeParams* __restrict__ params,
    const float* __restrict__ sq_all,
    float* __restrict__ scores_all,
    uint64_t idx_layer_byte_off,
    int score_stride,
    int search_heads,
    int search_dim,
    int group,
    int max_groups,
    float inv_sqrt_sd,
    int batch_b
) {
    const int b = blockIdx.y;
    if (b >= batch_b || !(params->valid_mask & (1u << b))) return;
    const int complete = (params->past_lens[b] + 1) / group;
    if (complete <= max_groups) return; // Mixed dense/sparse: dense lanes exit immediately!

    extern __shared__ __align__(16) float s_sq[];
    const float* sq_b = sq_all + static_cast<size_t>(b) * search_heads * search_dim;
    const int total_sq = search_heads * search_dim;
    for (int i = threadIdx.x; i < total_sq; i += blockDim.x) {
        s_sq[i] = sq_b[i];
    }
    __syncthreads();

    const float* idx_slab = reinterpret_cast<const float*>(params->idx_slab_ptrs[b] + idx_layer_byte_off);
    float* scores_b = scores_all + static_cast<size_t>(b) * score_stride;

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;

    for (int g = global_warp; g < complete; g += total_warps) {
        const float sc = qwen4::attn_indexer_score_group(
            s_sq, idx_slab + static_cast<size_t>(g) * search_dim, search_heads, search_dim, lane
        );
        if (lane == 0) {
            scores_b[g] = sc * inv_sqrt_sd;
        }
    }
}

__global__ void batch_attn_indexer_topk_kernel(
    const BatchDecodeParams* __restrict__ params,
    const float* __restrict__ scores_all,
    int* __restrict__ sel_all,
    int score_stride,
    int group,
    int max_groups,
    int batch_b
) {
    const int b = blockIdx.x;
    if (b >= batch_b || !(params->valid_mask & (1u << b))) return;
    const int complete = (params->past_lens[b] + 1) / group;
    if (complete <= max_groups) return;
    qwen4::radix_topk_block_256(
        scores_all + static_cast<size_t>(b) * score_stride,
        sel_all + static_cast<size_t>(b) * max_groups,
        complete,
        max_groups
    );
}

template <typename T, int NumSplits>
__global__ void batch_attn_sparse_splitk_kernel(
    const BatchDecodeParams* __restrict__ params,
    const T* __restrict__ q_all,
    const int* __restrict__ sel_all,
    float* __restrict__ partial_lse_all,
    float* __restrict__ partial_out_all,
    uint64_t kv_layer_byte_off,
    int heads,
    int kv_heads,
    int dim,
    int group,
    int max_groups,
    float scale,
    int batch_b
) {
    const int b = blockIdx.z;
    if (b >= batch_b || !(params->valid_mask & (1u << b))) return;
    const int total_tokens = params->past_lens[b] + 1;
    const T* k_slab = reinterpret_cast<const T*>(params->k_slab_ptrs[b] + kv_layer_byte_off);
    const T* v_slab = reinterpret_cast<const T*>(params->v_slab_ptrs[b] + kv_layer_byte_off);
    qwen4::attn_sparse_decode_splitk_body<T, NumSplits>(
        q_all + static_cast<size_t>(b) * heads * dim,
        k_slab,
        v_slab,
        sel_all + static_cast<size_t>(b) * max_groups,
        partial_lse_all + static_cast<size_t>(b) * NumSplits * heads,
        partial_out_all + static_cast<size_t>(b) * NumSplits * heads * dim,
        total_tokens,
        heads,
        kv_heads,
        dim,
        group,
        max_groups,
        scale
    );
}

template <typename T, int NumSplits>
__global__ void batch_attn_combine_gate_kernel(
    const BatchDecodeParams* __restrict__ params,
    const float* __restrict__ partial_lse_all,
    const float* __restrict__ partial_out_all,
    const T* __restrict__ proj_all,
    T* __restrict__ out_all,
    int heads,
    int dim,
    int proj_cols,
    int batch_b
) {
    const int b = blockIdx.y;
    const int qh = blockIdx.x;
    if (b >= batch_b || qh >= heads) return;
    T* dst = out_all + (static_cast<size_t>(b) * heads + qh) * dim;
    if (!(params->valid_mask & (1u << b))) {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            dst[d] = qwen4::from_f32<T>(0.0f);
        }
        return;
    }
    qwen4::attn_decode_combine_gate_block<T, NumSplits>(
        partial_lse_all + static_cast<size_t>(b) * NumSplits * heads,
        partial_out_all + static_cast<size_t>(b) * NumSplits * heads * dim,
        proj_all + static_cast<size_t>(b) * proj_cols,
        out_all + static_cast<size_t>(b) * heads * dim,
        heads,
        dim
    );
}

template <typename T>
int launch_batch_gdn(
    const BatchDecodeParams* params,
    const T* proj, const T* conv_w, const float* decay_w, const float* dt_bias, const float* norm_w,
    float* scratch_mixed, float* scratch_y, T* out,
    uint64_t rec_mem_offset, uint64_t rec_conv_offset,
    int key_heads, int heads, int kd, int vd, int kernel_size, float eps, int batch_b, cudaStream_t stream
) {
    const int qkv_dim = 2 * key_heads * kd + heads * vd;
    const int z_offset = qkv_dim;
    const int proj_cols = qkv_dim + heads * vd + 2 * heads;

    bool vec_conv = false;
    if constexpr (sizeof(T) == 2) {
        const int keep = kernel_size - 1;
        if (keep <= 8 && (qkv_dim & 7) == 0 && (proj_cols & 7) == 0 && (rec_conv_offset & 15u) == 0u
            && ((reinterpret_cast<uintptr_t>(proj) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(conv_w) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(scratch_mixed) & 15u) == 0u)) {
            const int n8 = qkv_dim >> 3;
            batch_gdn_conv1d_silu_bf16_vec8_kernel<<<dim3((n8 + 127) / 128, batch_b), 128, 0, stream>>>(
                params,
                reinterpret_cast<const __nv_bfloat16*>(proj),
                reinterpret_cast<const __nv_bfloat16*>(conv_w),
                scratch_mixed,
                rec_conv_offset,
                proj_cols,
                qkv_dim,
                kernel_size,
                batch_b
            );
            vec_conv = true;
        }
    }
    if (!vec_conv) {
        batch_gdn_conv1d_silu_kernel<T><<<dim3((qkv_dim + 255) / 256, batch_b), 256, 0, stream>>>(
            params, proj, conv_w, scratch_mixed, rec_conv_offset, proj_cols, qkv_dim, kernel_size, batch_b
        );
    }
    QWEN4_CUDA_CHECK_LAST();

    batch_gdn_delta_rule_kernel<T><<<dim3(heads, (vd + 31) / 32, batch_b), dim3(16, 16), 0, stream>>>(
        params, scratch_mixed, proj, decay_w, dt_bias, scratch_y, rec_mem_offset,
        proj_cols, key_heads, heads, kd, vd, batch_b
    );
    QWEN4_CUDA_CHECK_LAST();

    batch_gdn_epilogue_kernel<T><<<dim3(heads, batch_b), qwen4::next_pow2_clamped(vd), 0, stream>>>(
        params, scratch_y, proj, norm_w, out, proj_cols, z_offset, heads, vd, eps, batch_b
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_batch_attn(
    const BatchDecodeParams* params,
    const T* proj, const T* cos_in, const T* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    T* scratch_q, float* scratch_sq, float* scratch_scores, int* scratch_sel,
    float* scratch_lse, float* scratch_part_out, T* out,
    uint64_t kv_layer_byte_off, uint64_t idx_layer_byte_off, uint64_t tail_offset,
    int score_stride, int heads, int kv_heads, int dim, int search_heads, int search_dim,
    int rotary, int limit, int group, float eps, int batch_b, cudaStream_t stream
) {
    const int proj_cols = heads * 2 * dim + 2 * kv_heads * dim + (search_heads + 1) * search_dim;
    const int max_groups = limit / group;

    batch_attn_prep_kernel<T><<<dim3(heads + kv_heads + search_heads + 1, batch_b), 256, 0, stream>>>(
        params, proj, cos_in, sin_in, q_scale, k_scale, sq_scale, sk_scale, scratch_q, scratch_sq,
        kv_layer_byte_off, idx_layer_byte_off, tail_offset,
        heads, kv_heads, dim, search_heads, search_dim, rotary, group, proj_cols, eps, batch_b
    );
    QWEN4_CUDA_CHECK_LAST();

    const size_t score_smem = static_cast<size_t>(search_heads) * search_dim * sizeof(float);
    const float inv_sqrt_sd = rsqrtf(static_cast<float>(search_dim));
    batch_attn_indexer_score_kernel<<<dim3(BATCH_SCORE_BLOCKS, batch_b), 256, score_smem, stream>>>(
        params, scratch_sq, scratch_scores, idx_layer_byte_off, score_stride,
        search_heads, search_dim, group, max_groups, inv_sqrt_sd, batch_b
    );
    QWEN4_CUDA_CHECK_LAST();

    batch_attn_indexer_topk_kernel<<<batch_b, 256, 0, stream>>>(
        params, scratch_scores, scratch_sel, score_stride, group, max_groups, batch_b
    );
    QWEN4_CUDA_CHECK_LAST();

    const float scale = rsqrtf(static_cast<float>(dim));
    const int share = heads / kv_heads;
    if (batch_b >= 4) {
        constexpr int SPLITS = 16;
        batch_attn_sparse_splitk_kernel<T, SPLITS><<<dim3(SPLITS, kv_heads, batch_b), share * 32, 0, stream>>>(
            params, scratch_q, scratch_sel, scratch_lse, scratch_part_out, kv_layer_byte_off,
            heads, kv_heads, dim, group, max_groups, scale, batch_b
        );
        QWEN4_CUDA_CHECK_LAST();

        batch_attn_combine_gate_kernel<T, SPLITS><<<dim3(heads, batch_b), qwen4::next_pow2_clamped(dim), 0, stream>>>(
            params, scratch_lse, scratch_part_out, proj, out, heads, dim, proj_cols, batch_b
        );
    } else {
        constexpr int SPLITS = qwen4::ATTN_NUM_SPLITS;
        batch_attn_sparse_splitk_kernel<T, SPLITS><<<dim3(SPLITS, kv_heads, batch_b), share * 32, 0, stream>>>(
            params, scratch_q, scratch_sel, scratch_lse, scratch_part_out, kv_layer_byte_off,
            heads, kv_heads, dim, group, max_groups, scale, batch_b
        );
        QWEN4_CUDA_CHECK_LAST();

        batch_attn_combine_gate_kernel<T, SPLITS><<<dim3(heads, batch_b), qwen4::next_pow2_clamped(dim), 0, stream>>>(
            params, scratch_lse, scratch_part_out, proj, out, heads, dim, proj_cols, batch_b
        );
    }
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

int qwen4_batch_embed_rope_f32(
    const void* params, const float* embed_table, const int32_t* inv_axis, const float* inv_freq,
    float* h_out, float* cos_out, float* sin_out,
    int hidden, int hc_count, int rotary, int batch_b, cudaStream_t stream
) {
    batch_embed_rope_kernel<float><<<dim3((hc_count * hidden + 255) / 256, batch_b), 256, 0, stream>>>(
        reinterpret_cast<const BatchDecodeParams*>(params), embed_table, inv_axis, inv_freq,
        h_out, cos_out, sin_out, hidden, hc_count, rotary, batch_b
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_batch_embed_rope_bf16(
    const void* params, const __nv_bfloat16* embed_table, const int32_t* inv_axis, const float* inv_freq,
    __nv_bfloat16* h_out, __nv_bfloat16* cos_out, __nv_bfloat16* sin_out,
    int hidden, int hc_count, int rotary, int batch_b, cudaStream_t stream
) {
    batch_embed_rope_kernel<__nv_bfloat16><<<dim3((hc_count * hidden + 255) / 256, batch_b), 256, 0, stream>>>(
        reinterpret_cast<const BatchDecodeParams*>(params), embed_table, inv_axis, inv_freq,
        h_out, cos_out, sin_out, hidden, hc_count, rotary, batch_b
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_batch_ngram_gather_gpu_f32(
    const void* params, const uint64_t* shard_ptrs, const int64_t* multipliers,
    const int64_t* sizes, const int64_t* offsets, float* out,
    int batch_b, int num_heads, int per_ngram, size_t part_rows, int width, uint32_t eos, cudaStream_t stream
) {
    batch_ngram_gather_gpu_kernel<float><<<dim3(num_heads, batch_b), 128, 0, stream>>>(
        reinterpret_cast<const BatchDecodeParams*>(params), shard_ptrs, multipliers, sizes, offsets, out,
        batch_b, num_heads, per_ngram, part_rows, width, eos
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_batch_ngram_gather_gpu_bf16(
    const void* params, const uint64_t* shard_ptrs, const int64_t* multipliers,
    const int64_t* sizes, const int64_t* offsets, __nv_bfloat16* out,
    int batch_b, int num_heads, int per_ngram, size_t part_rows, int width, uint32_t eos, cudaStream_t stream
) {
    batch_ngram_gather_gpu_kernel<__nv_bfloat16><<<dim3(num_heads, batch_b), 128, 0, stream>>>(
        reinterpret_cast<const BatchDecodeParams*>(params), shard_ptrs, multipliers, sizes, offsets, out,
        batch_b, num_heads, per_ngram, part_rows, width, eos
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_batch_ngram_conv_f32(
    const void* params, const float* conv_in, const float* gated, const float* conv_w, float* out,
    uint64_t ngram_conv_offset, int wide, int kernel_size, int dilation, int batch_b, cudaStream_t stream
) {
    batch_ngram_conv_silu_add_kernel<float><<<dim3((wide + 255) / 256, batch_b), 256, 0, stream>>>(
        reinterpret_cast<const BatchDecodeParams*>(params), conv_in, gated, conv_w, out,
        ngram_conv_offset, wide, kernel_size, dilation, batch_b
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_batch_ngram_conv_bf16(
    const void* params, const __nv_bfloat16* conv_in, const __nv_bfloat16* gated,
    const __nv_bfloat16* conv_w, __nv_bfloat16* out,
    uint64_t ngram_conv_offset, int wide, int kernel_size, int dilation, int batch_b, cudaStream_t stream
) {
    batch_ngram_conv_silu_add_kernel<__nv_bfloat16><<<dim3((wide + 255) / 256, batch_b), 256, 0, stream>>>(
        reinterpret_cast<const BatchDecodeParams*>(params), conv_in, gated, conv_w, out,
        ngram_conv_offset, wide, kernel_size, dilation, batch_b
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_batch_gdn_decode_f32(
    const void* params, const float* proj, const float* conv_w, const float* decay_w,
    const float* dt_bias, const float* norm_w, float* scratch_mixed, float* scratch_y, float* out,
    uint64_t rec_mem_offset, uint64_t rec_conv_offset,
    int key_heads, int heads, int kd, int vd, int kernel_size, float eps, int batch_b, cudaStream_t stream
) {
    return launch_batch_gdn<float>(
        reinterpret_cast<const BatchDecodeParams*>(params), proj, conv_w, decay_w, dt_bias, norm_w,
        scratch_mixed, scratch_y, out, rec_mem_offset, rec_conv_offset,
        key_heads, heads, kd, vd, kernel_size, eps, batch_b, stream
    );
}

int qwen4_batch_gdn_decode_bf16(
    const void* params, const __nv_bfloat16* proj, const __nv_bfloat16* conv_w, const float* decay_w,
    const float* dt_bias, const float* norm_w, float* scratch_mixed, float* scratch_y, __nv_bfloat16* out,
    uint64_t rec_mem_offset, uint64_t rec_conv_offset,
    int key_heads, int heads, int kd, int vd, int kernel_size, float eps, int batch_b, cudaStream_t stream
) {
    return launch_batch_gdn<__nv_bfloat16>(
        reinterpret_cast<const BatchDecodeParams*>(params), proj, conv_w, decay_w, dt_bias, norm_w,
        scratch_mixed, scratch_y, out, rec_mem_offset, rec_conv_offset,
        key_heads, heads, kd, vd, kernel_size, eps, batch_b, stream
    );
}

int qwen4_batch_attn_decode_f32(
    const void* params, const float* proj, const float* cos_in, const float* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    float* scratch_q, float* scratch_sq, float* scratch_scores, int* scratch_sel,
    float* scratch_lse, float* scratch_part_out, float* out,
    uint64_t kv_layer_byte_off, uint64_t idx_layer_byte_off, uint64_t tail_offset,
    int score_stride, int heads, int kv_heads, int dim, int search_heads, int search_dim,
    int rotary, int limit, int group, float eps, int batch_b, cudaStream_t stream
) {
    return launch_batch_attn<float>(
        reinterpret_cast<const BatchDecodeParams*>(params), proj, cos_in, sin_in,
        q_scale, k_scale, sq_scale, sk_scale, scratch_q, scratch_sq, scratch_scores, scratch_sel,
        scratch_lse, scratch_part_out, out, kv_layer_byte_off, idx_layer_byte_off, tail_offset,
        score_stride, heads, kv_heads, dim, search_heads, search_dim, rotary, limit, group, eps, batch_b, stream
    );
}

int qwen4_batch_attn_decode_bf16(
    const void* params, const __nv_bfloat16* proj, const __nv_bfloat16* cos_in, const __nv_bfloat16* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    __nv_bfloat16* scratch_q, float* scratch_sq, float* scratch_scores, int* scratch_sel,
    float* scratch_lse, float* scratch_part_out, __nv_bfloat16* out,
    uint64_t kv_layer_byte_off, uint64_t idx_layer_byte_off, uint64_t tail_offset,
    int score_stride, int heads, int kv_heads, int dim, int search_heads, int search_dim,
    int rotary, int limit, int group, float eps, int batch_b, cudaStream_t stream
) {
    return launch_batch_attn<__nv_bfloat16>(
        reinterpret_cast<const BatchDecodeParams*>(params), proj, cos_in, sin_in,
        q_scale, k_scale, sq_scale, sk_scale, scratch_q, scratch_sq, scratch_scores, scratch_sel,
        scratch_lse, scratch_part_out, out, kv_layer_byte_off, idx_layer_byte_off, tail_offset,
        score_stride, heads, kv_heads, dim, search_heads, search_dim, rotary, limit, group, eps, batch_b, stream
    );
}

int qwen4_batch_scatter_last_states_f32(
    const void* params, const float* final_h_wide, const float* final_last_hidden,
    uint64_t pending_h_offset, uint64_t last_hidden_offset,
    int wide, int hidden, int has_mtp, int batch_b, cudaStream_t stream
) {
    const int n = (wide > hidden) ? wide : hidden;
    batch_scatter_last_states_kernel<float><<<dim3((n + 255) / 256, batch_b), 256, 0, stream>>>(
        reinterpret_cast<const BatchDecodeParams*>(params), final_h_wide, final_last_hidden,
        pending_h_offset, last_hidden_offset, wide, hidden, has_mtp, batch_b
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_batch_scatter_last_states_bf16(
    const void* params, const __nv_bfloat16* final_h_wide, const __nv_bfloat16* final_last_hidden,
    uint64_t pending_h_offset, uint64_t last_hidden_offset,
    int wide, int hidden, int has_mtp, int batch_b, cudaStream_t stream
) {
    const int n = (wide > hidden) ? wide : hidden;
    batch_scatter_last_states_kernel<__nv_bfloat16><<<dim3((n + 255) / 256, batch_b), 256, 0, stream>>>(
        reinterpret_cast<const BatchDecodeParams*>(params), final_h_wide, final_last_hidden,
        pending_h_offset, last_hidden_offset, wide, hidden, has_mtp, batch_b
    );
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
