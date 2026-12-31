#include "common.cuh"

#include <math.h>
#include <mma.h>
#include <stddef.h>

namespace {

// Single-read / single-write register-cached vectorized BF16 LayerNorm for 16B-aligned rows
// with `cols % 8 == 0` and `cols <= 4096` (covers Qwen4 ViT `cols = 1152` in 1 uint4/thread).
// Keeps exact 2-pass mean-centered FP32 variance in registers (Group A exact math).
__global__ void layernorm_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ scale,
    const float* __restrict__ shift,
    __nv_bfloat16* __restrict__ out,
    int cols,
    float eps
) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    const size_t n = static_cast<size_t>(cols);
    const size_t n8 = n >> 3;
    const uint4* row_x8 = reinterpret_cast<const uint4*>(x + row * n);
    uint4* row_out8 = reinterpret_cast<uint4*>(out + row * n);
    const float4* scale4 = reinterpret_cast<const float4*>(scale);
    const float4* shift4 = reinterpret_cast<const float4*>(shift);

    float vals[8];
    const bool active = static_cast<size_t>(threadIdx.x) < n8;
    float sum = 0.0f;
    if (active) {
        const uint4 raw = row_x8[threadIdx.x];
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(p2[k]);
            vals[2 * k] = f.x;
            vals[2 * k + 1] = f.y;
            sum += f.x + f.y;
        }
    }
    const float mean = qwen4::block_reduce_sum(sum) / static_cast<float>(cols);

    float sum_sq = 0.0f;
    if (active) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float d = vals[k] - mean;
            vals[k] = d;
            sum_sq = fmaf(d, d, sum_sq);
        }
    }
    const float inv = 1.0f / sqrtf(qwen4::block_reduce_sum(sum_sq) / static_cast<float>(cols) + eps);

    if (active) {
        const float4 s0 = scale4[2 * threadIdx.x];
        const float4 s1 = scale4[2 * threadIdx.x + 1];
        const float4 b0 = shift4[2 * threadIdx.x];
        const float4 b1 = shift4[2 * threadIdx.x + 1];
        uint4 out_raw;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        o2[0] = __float22bfloat162_rn(make_float2(fmaf(vals[0] * inv, s0.x, b0.x), fmaf(vals[1] * inv, s0.y, b0.y)));
        o2[1] = __float22bfloat162_rn(make_float2(fmaf(vals[2] * inv, s0.z, b0.z), fmaf(vals[3] * inv, s0.w, b0.w)));
        o2[2] = __float22bfloat162_rn(make_float2(fmaf(vals[4] * inv, s1.x, b1.x), fmaf(vals[5] * inv, s1.y, b1.y)));
        o2[3] = __float22bfloat162_rn(make_float2(fmaf(vals[6] * inv, s1.z, b1.z), fmaf(vals[7] * inv, s1.w, b1.w)));
        row_out8[threadIdx.x] = out_raw;
    }
}

template <typename T>
__global__ void layernorm_kernel(
    const T* __restrict__ x,
    const float* __restrict__ scale,
    const float* __restrict__ shift,
    T* __restrict__ out,
    int cols,
    float eps
) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    const size_t n = static_cast<size_t>(cols);
    const T* row_x = x + row * n;
    T* row_out = out + row * n;

    // Pass 1: exact FP32 mean.
    float sum = 0.0f;
    for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
        sum += qwen4::to_f32(row_x[j]);
    }
    const float mean = qwen4::block_reduce_sum(sum) / static_cast<float>(cols);

    // Pass 2: exact FP32 variance around mean (avoids catastrophic cancellation).
    float sum_sq = 0.0f;
    for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
        const float d = qwen4::to_f32(row_x[j]) - mean;
        sum_sq += d * d;
    }
    const float inv = 1.0f / sqrtf(qwen4::block_reduce_sum(sum_sq) / static_cast<float>(cols) + eps);

    // Pass 3: affine output.
    for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
        const float v = (qwen4::to_f32(row_x[j]) - mean) * inv * scale[j] + shift[j];
        row_out[j] = qwen4::from_f32<T>(v);
    }
}

template <typename T>
__global__ void vit_qkv_rope_split_kernel(
    const T* __restrict__ qkv,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    T* __restrict__ q_out,
    T* __restrict__ k_out,
    T* __restrict__ v_out,
    int n_tokens,
    int heads,
    int dim
) {
    const int blk = blockIdx.x;
    const int h = blk / n_tokens;
    const int t = blk % n_tokens;
    const size_t half = static_cast<size_t>(dim >> 1);
    const size_t d = static_cast<size_t>(dim);
    const size_t H = static_cast<size_t>(heads);
    const size_t N = static_cast<size_t>(n_tokens);

    const size_t q_in = ((static_cast<size_t>(t) * 3 + 0) * H + h) * d;
    const size_t k_in = ((static_cast<size_t>(t) * 3 + 1) * H + h) * d;
    const size_t v_in = ((static_cast<size_t>(t) * 3 + 2) * H + h) * d;
    const size_t out_base = (static_cast<size_t>(h) * N + t) * d;
    const size_t cs_base = static_cast<size_t>(t) * d;

    for (size_t j = threadIdx.x; j < half; j += blockDim.x) {
        const float c0 = cos_tab[cs_base + j];
        const float s0 = sin_tab[cs_base + j];
        const float c1 = cos_tab[cs_base + j + half];
        const float s1 = sin_tab[cs_base + j + half];

        const float q0 = qwen4::to_f32(qkv[q_in + j]);
        const float q1 = qwen4::to_f32(qkv[q_in + j + half]);
        q_out[out_base + j] = qwen4::from_f32<T>(q0 * c0 - q1 * s0);
        q_out[out_base + j + half] = qwen4::from_f32<T>(q1 * c1 + q0 * s1);

        const float k0 = qwen4::to_f32(qkv[k_in + j]);
        const float k1 = qwen4::to_f32(qkv[k_in + j + half]);
        k_out[out_base + j] = qwen4::from_f32<T>(k0 * c0 - k1 * s0);
        k_out[out_base + j + half] = qwen4::from_f32<T>(k1 * c1 + k0 * s1);

        v_out[out_base + j] = qkv[v_in + j];
        v_out[out_base + j + half] = qkv[v_in + j + half];
    }
}

template <typename T>
__global__ void softmax_scale_inplace_kernel(
    T* __restrict__ data,
    int cols,
    float scale
) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    const size_t n = static_cast<size_t>(cols);
    T* row_ptr = data + row * n;

    // Pass 1: row max (strictly -INFINITY init so all-negative rows work).
    float local_max = -INFINITY;
    for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
        const float v = qwen4::to_f32(row_ptr[j]) * scale;
        local_max = fmaxf(local_max, v);
    }
    const float row_max = qwen4::block_reduce_max(local_max);

    if (!isfinite(row_max) && row_max < 0.0f) {
        for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
            row_ptr[j] = qwen4::from_f32<T>(0.0f);
        }
        return;
    }

    // Pass 2: exp sum.
    float local_sum = 0.0f;
    for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
        const float v = qwen4::to_f32(row_ptr[j]) * scale;
        local_sum += expf(v - row_max);
    }
    const float row_sum = qwen4::block_reduce_sum(local_sum);
    const float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

    // Pass 3: normalize and write back.
    for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
        const float v = qwen4::to_f32(row_ptr[j]) * scale;
        row_ptr[j] = qwen4::from_f32<T>(expf(v - row_max) * inv_sum);
    }
}

// Fast single-read / single-write register-cached BF16 softmax for 16B-aligned rows with cols <= 4096 (cols % 8 == 0).
// Each of the 512 threads loads at most one 128-bit uint4 (8 BF16s), keeping all values and expf() in registers.
__global__ void softmax_scale_inplace_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ data,
    int cols,
    float scale
) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    const size_t n = static_cast<size_t>(cols);
    const size_t n8 = n >> 3;
    uint4* row_vec = reinterpret_cast<uint4*>(data + row * n);

    float vals[8];
    const bool active = static_cast<size_t>(threadIdx.x) < n8;
    float local_max = -INFINITY;
    if (active) {
        const uint4 raw = row_vec[threadIdx.x];
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(p2[k]);
            vals[2 * k] = f.x * scale;
            vals[2 * k + 1] = f.y * scale;
            local_max = fmaxf(local_max, fmaxf(vals[2 * k], vals[2 * k + 1]));
        }
    }
    const float row_max = qwen4::block_reduce_max(local_max);

    if (!isfinite(row_max) && row_max < 0.0f) {
        if (active) {
            row_vec[threadIdx.x] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    float local_sum = 0.0f;
    if (active) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            vals[k] = expf(vals[k] - row_max);
            local_sum += vals[k];
        }
    }
    const float row_sum = qwen4::block_reduce_sum(local_sum);
    const float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

    if (active) {
        uint4 out_raw;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            o2[k] = __float22bfloat162_rn(make_float2(vals[2 * k] * inv_sum, vals[2 * k + 1] * inv_sum));
        }
        row_vec[threadIdx.x] = out_raw;
    }
}

template <typename T>
__global__ void vit_heads_to_tokens_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int heads,
    int n_tokens,
    int dim
) {
    const int blk = blockIdx.x;
    const int h = blk / n_tokens;
    const int t = blk % n_tokens;
    const size_t d = static_cast<size_t>(dim);
    const size_t H = static_cast<size_t>(heads);
    const size_t N = static_cast<size_t>(n_tokens);

    const size_t in_base = (static_cast<size_t>(h) * N + t) * d;
    const size_t out_base = (static_cast<size_t>(t) * H + h) * d;
    for (size_t j = threadIdx.x; j < d; j += blockDim.x) {
        dst[out_base + j] = src[in_base + j];
    }
}

// Stage P2.7G (G3a): Direct GPU u8 RGB patchify -> [n_patches, 3 * frames * p * p] in model dtype.
// Matches Vision::cut bit-for-bit: (raw / 255.0f - 0.5f) * 2.0f, repeating the still image across `frames`.
template <typename T>
__global__ void vit_patchify_u8_kernel(
    const uint8_t* __restrict__ rgb,
    const uint32_t* __restrict__ coords,
    T* __restrict__ out,
    int n_patches,
    int img_width,
    int p,
    int frames
) {
    const int patch = blockIdx.x;
    if (patch >= n_patches) return;

    const int pp = p * p;
    const int fpp = frames * pp;
    const int patch_elems = 3 * fpp;
    const size_t r = static_cast<size_t>(coords[static_cast<size_t>(patch) * 2]);
    const size_t c = static_cast<size_t>(coords[static_cast<size_t>(patch) * 2 + 1]);
    const size_t y0 = r * static_cast<size_t>(p);
    const size_t x0 = c * static_cast<size_t>(p);
    const size_t W = static_cast<size_t>(img_width);
    T* dst = out + static_cast<size_t>(patch) * static_cast<size_t>(patch_elems);

    for (int idx = threadIdx.x; idx < patch_elems; idx += blockDim.x) {
        const int ch = idx / fpp;
        const int rem = idx - ch * fpp;
        const int pix = rem % pp;
        const int py = pix / p;
        const int px = pix - py * p;
        const uint8_t raw = rgb[((y0 + static_cast<size_t>(py)) * W + (x0 + static_cast<size_t>(px))) * 3 + static_cast<size_t>(ch)];
        const float val = (static_cast<float>(raw) / 255.0f - 0.5f) * 2.0f;
        dst[idx] = qwen4::from_f32<T>(val);
    }
}

// Stage P2.7G (G3b): Non-causal tiled BF16 WMMA ViT FlashAttention (BQ=32, BKV=32, 4 warps = 128 threads).
// Input q, k, v: [heads, n_tokens, dim] BF16 (dim <= 128, padded in SMEM to dim_pad = ceil(dim/16)*16).
// Output out: [n_tokens, heads * dim] BF16 (fuses vit_heads_to_tokens directly in the epilogue!).
// Dynamic SMEM: 256 * dim_pad + 6528 bytes (26.4 KB for Qwen4 dim=72/dim_pad=80; 38.4 KB max at dim=128).
__device__ __forceinline__ void vit_load_tile_bf16(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src_head,
    int row_start,
    int row_count,
    int dim,
    int dim_pad,
    bool vec8,
    int tid
) {
    if (vec8) {
        const int dim8 = dim >> 3;
        const int dim_pad8 = dim_pad >> 3;
        const int total8 = 32 * dim_pad8;
        for (int idx = tid; idx < total8; idx += 128) {
            const int r = idx / dim_pad8;
            const int c8 = idx - r * dim_pad8;
            if (r < row_count && c8 < dim8) {
                reinterpret_cast<uint4*>(dst + r * dim_pad)[c8] =
                    reinterpret_cast<const uint4*>(src_head + static_cast<size_t>(row_start + r) * dim)[c8];
            } else {
                reinterpret_cast<uint4*>(dst + r * dim_pad)[c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        const int total = 32 * dim_pad;
        for (int idx = tid; idx < total; idx += 128) {
            const int r = idx / dim_pad;
            const int d = idx - r * dim_pad;
            dst[idx] = (r < row_count && d < dim)
                ? src_head[static_cast<size_t>(row_start + r) * dim + d]
                : __float2bfloat16(0.0f);
        }
    }
}

__global__ void vit_flash_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int heads,
    int n_tokens,
    int dim,
    int dim_pad,
    float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    const int q_start = blockIdx.x * 32;
    const int h = blockIdx.y;
    if (q_start >= n_tokens || h >= heads) return;

    const int q_count = (n_tokens - q_start < 32) ? (n_tokens - q_start) : 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t head_stride = static_cast<size_t>(n_tokens) * static_cast<size_t>(dim);
    const __nv_bfloat16* q_head = q + static_cast<size_t>(h) * head_stride;
    const __nv_bfloat16* k_head = k + static_cast<size_t>(h) * head_stride;
    const __nv_bfloat16* v_head = v + static_cast<size_t>(h) * head_stride;

    const bool q_vec8 = ((dim & 7) == 0) && qwen4::is_aligned16(q_head);
    const bool k_vec8 = ((dim & 7) == 0) && qwen4::is_aligned16(k_head);
    const bool v_vec8 = ((dim & 7) == 0) && qwen4::is_aligned16(v_head);

    extern __shared__ unsigned char smem_raw[];
    __nv_bfloat16* s_q = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* s_kv = s_q + static_cast<size_t>(32) * dim_pad;
    float* s_o = reinterpret_cast<float*>(s_kv + static_cast<size_t>(32) * dim_pad);
    float* s_s = s_o + static_cast<size_t>(32) * dim_pad;
    __nv_bfloat16* s_p = reinterpret_cast<__nv_bfloat16*>(s_s + 32 * 32);
    float* s_m = reinterpret_cast<float*>(s_p + 32 * 32);
    float* s_l = s_m + 32;
    float* s_alpha = s_l + 32;

    vit_load_tile_bf16(s_q, q_head, q_start, q_count, dim, dim_pad, q_vec8, tid);
    const int total_o = 32 * dim_pad;
    for (int idx = tid; idx < total_o; idx += 128) {
        s_o[idx] = 0.0f;
    }
    if (tid < 32) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    __syncthreads();

    const int qm = (warp >> 1) * 16;   // 0 for warps 0,1; 16 for warps 2,3
    const int kn = (warp & 1) * 16;    // 0 for warps 0,2; 16 for warps 1,3

    for (int kv0 = 0; kv0 < n_tokens; kv0 += 32) {
        const int kv_count = (n_tokens - kv0 < 32) ? (n_tokens - kv0) : 32;

        // 1. Load K tile [kv_count, dim] into s_kv (padded to [32, dim_pad]).
        vit_load_tile_bf16(s_kv, k_head, kv0, kv_count, dim, dim_pad, k_vec8, tid);
        __syncthreads();

        // 2. Compute S[32, 32] = Q[32, dim_pad] @ K[32, dim_pad]^T (1 disjoint 16x16 quadrant per warp).
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
        for (int d0 = 0; d0 < dim_pad; d0 += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fk;
            wmma::load_matrix_sync(fq, s_q + qm * dim_pad + d0, dim_pad);
            wmma::load_matrix_sync(fk, s_kv + kn * dim_pad + d0, dim_pad);
            wmma::mma_sync(s_frag, fq, fk, s_frag);
        }
        wmma::store_matrix_sync(s_s + qm * 32 + kn, s_frag, 32, wmma::mem_row_major);
        __syncthreads();

        // 3. Simultaneously: (a) warp 0 (32 threads = 32 rows) computes online softmax s_s -> s_p/s_alpha,
        //    (b) all 128 threads load V tile into s_kv (disjoint SMEM).
        if (tid < 32) {
            const int r = tid;
            float row_s[32];
            float tile_max = -INFINITY;
            #pragma unroll
            for (int c = 0; c < 32; ++c) {
                if (r < q_count && c < kv_count) {
                    const float val = s_s[r * 32 + c] * scale;
                    row_s[c] = val;
                    tile_max = fmaxf(tile_max, val);
                } else {
                    row_s[c] = -INFINITY;
                }
            }
            const float old_m = s_m[r];
            const float new_m = fmaxf(old_m, tile_max);
            const float alpha = (old_m == -INFINITY) ? 0.0f : expf(old_m - new_m);
            float tile_l = 0.0f;
            #pragma unroll
            for (int c = 0; c < 32; ++c) {
                const float p = (row_s[c] == -INFINITY) ? 0.0f : expf(row_s[c] - new_m);
                s_p[r * 32 + c] = qwen4::from_f32<__nv_bfloat16>(p);
                tile_l += p;
            }
            s_m[r] = new_m;
            s_l[r] = s_l[r] * alpha + tile_l;
            s_alpha[r] = alpha;
        }
        vit_load_tile_bf16(s_kv, v_head, kv0, kv_count, dim, dim_pad, v_vec8, tid);
        __syncthreads();

        // 4. Accumulate O = alpha * O + P @ V. Warps own disjoint (qm, d0) sub-blocks of s_o and private s_s + warp*256.
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fp0;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fp1;
        wmma::load_matrix_sync(fp0, s_p + qm * 32, 32);
        wmma::load_matrix_sync(fp1, s_p + qm * 32 + 16, 32);
        float* wpv = s_s + warp * 256;
        for (int d0 = kn; d0 < dim_pad; d0 += 32) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fv0;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fv1;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv_frag;
            wmma::fill_fragment(pv_frag, 0.0f);
            wmma::load_matrix_sync(fv0, s_kv + d0, dim_pad);
            wmma::mma_sync(pv_frag, fp0, fv0, pv_frag);
            wmma::load_matrix_sync(fv1, s_kv + 16 * dim_pad + d0, dim_pad);
            wmma::mma_sync(pv_frag, fp1, fv1, pv_frag);
            wmma::store_matrix_sync(wpv, pv_frag, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                const int r = idx >> 4;
                const int c = idx & 15;
                float& dst_o = s_o[(qm + r) * dim_pad + d0 + c];
                dst_o = fmaf(dst_o, s_alpha[qm + r], wpv[idx]);
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // 5. Fused epilogue: normalize and write directly in [n_tokens, heads * dim] layout.
    const int out_elems = q_count * dim;
    for (int idx = tid; idx < out_elems; idx += 128) {
        const int r = idx / dim;
        const int d = idx - r * dim;
        const int t = q_start + r;
        const float l_val = s_l[r];
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        out[(static_cast<size_t>(t) * heads + h) * dim + d] = qwen4::from_f32<__nv_bfloat16>(s_o[r * dim_pad + d] * inv_l);
    }
#endif
}

template <typename T>
int launch_layernorm(const T* x, const float* scale, const float* shift, T* out, int rows, int cols, float eps, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return static_cast<int>(cudaSuccess);
    layernorm_kernel<T><<<rows, qwen4::pick_threads(cols), 0, stream>>>(x, scale, shift, out, cols, eps);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_vit_qkv_rope_split(
    const T* qkv, const float* cos_tab, const float* sin_tab, T* q_out, T* k_out, T* v_out,
    int n_tokens, int heads, int dim, cudaStream_t stream
) {
    if (n_tokens <= 0 || heads <= 0 || dim <= 0) return static_cast<int>(cudaSuccess);
    vit_qkv_rope_split_kernel<T><<<heads * n_tokens, qwen4::pick_threads(dim >> 1), 0, stream>>>(qkv, cos_tab, sin_tab, q_out, k_out, v_out, n_tokens, heads, dim);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_softmax_scale_inplace(T* data, int rows, int cols, float scale, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return static_cast<int>(cudaSuccess);
    softmax_scale_inplace_kernel<T><<<rows, qwen4::pick_threads(cols), 0, stream>>>(data, cols, scale);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_vit_heads_to_tokens(const T* src, T* dst, int heads, int n_tokens, int dim, cudaStream_t stream) {
    if (heads <= 0 || n_tokens <= 0 || dim <= 0) return static_cast<int>(cudaSuccess);
    vit_heads_to_tokens_kernel<T><<<heads * n_tokens, qwen4::pick_threads(dim), 0, stream>>>(src, dst, heads, n_tokens, dim);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_vit_patchify_u8(
    const uint8_t* rgb, const uint32_t* coords, T* out,
    int n_patches, int img_width, int p, int frames, cudaStream_t stream
) {
    if (n_patches <= 0) return static_cast<int>(cudaSuccess);
    if (img_width <= 0 || p <= 0 || frames <= 0) return static_cast<int>(cudaErrorInvalidValue);
    const int patch_elems = 3 * frames * p * p;
    vit_patchify_u8_kernel<T><<<n_patches, qwen4::pick_threads(patch_elems), 0, stream>>>(
        rgb, coords, out, n_patches, img_width, p, frames
    );
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

int qwen4_layernorm_f32(const float* x, const float* scale, const float* shift, float* out, int rows, int cols, float eps, cudaStream_t stream) {
    return launch_layernorm<float>(x, scale, shift, out, rows, cols, eps, stream);
}

int qwen4_layernorm_bf16(const __nv_bfloat16* x, const float* scale, const float* shift, __nv_bfloat16* out, int rows, int cols, float eps, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return static_cast<int>(cudaSuccess);
    if ((cols & 7) == 0 && cols <= 4096
        && qwen4::is_aligned16(x) && qwen4::is_aligned16(out)
        && qwen4::is_aligned16(scale) && qwen4::is_aligned16(shift)) {
        const int threads = qwen4::next_pow2_clamped(cols >> 3, 512);
        layernorm_bf16_vec8_kernel<<<rows, threads, 0, stream>>>(x, scale, shift, out, cols, eps);
        return static_cast<int>(cudaGetLastError());
    }
    return launch_layernorm<__nv_bfloat16>(x, scale, shift, out, rows, cols, eps, stream);
}

int qwen4_vit_qkv_rope_split_f32(const float* qkv, const float* cos_tab, const float* sin_tab, float* q_out, float* k_out, float* v_out, int n_tokens, int heads, int dim, cudaStream_t stream) {
    return launch_vit_qkv_rope_split<float>(qkv, cos_tab, sin_tab, q_out, k_out, v_out, n_tokens, heads, dim, stream);
}

int qwen4_vit_qkv_rope_split_bf16(const __nv_bfloat16* qkv, const float* cos_tab, const float* sin_tab, __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out, int n_tokens, int heads, int dim, cudaStream_t stream) {
    return launch_vit_qkv_rope_split<__nv_bfloat16>(qkv, cos_tab, sin_tab, q_out, k_out, v_out, n_tokens, heads, dim, stream);
}

int qwen4_softmax_scale_inplace_f32(float* data, int rows, int cols, float scale, cudaStream_t stream) {
    return launch_softmax_scale_inplace<float>(data, rows, cols, scale, stream);
}

int qwen4_softmax_scale_inplace_bf16(__nv_bfloat16* data, int rows, int cols, float scale, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return static_cast<int>(cudaSuccess);
    if ((cols & 7) == 0 && cols <= 4096 && (reinterpret_cast<uintptr_t>(data) & 15u) == 0) {
        const int threads = qwen4::next_pow2_clamped(cols >> 3, 512);
        softmax_scale_inplace_bf16_vec8_kernel<<<rows, threads, 0, stream>>>(data, cols, scale);
        return static_cast<int>(cudaGetLastError());
    }
    return launch_softmax_scale_inplace<__nv_bfloat16>(data, rows, cols, scale, stream);
}

int qwen4_vit_heads_to_tokens_f32(const float* src, float* dst, int heads, int n_tokens, int dim, cudaStream_t stream) {
    return launch_vit_heads_to_tokens<float>(src, dst, heads, n_tokens, dim, stream);
}

int qwen4_vit_heads_to_tokens_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int heads, int n_tokens, int dim, cudaStream_t stream) {
    return launch_vit_heads_to_tokens<__nv_bfloat16>(src, dst, heads, n_tokens, dim, stream);
}

int qwen4_vit_patchify_u8_f32(
    const uint8_t* rgb, const uint32_t* coords, float* out,
    int n_patches, int img_width, int p, int frames, cudaStream_t stream
) {
    return launch_vit_patchify_u8<float>(rgb, coords, out, n_patches, img_width, p, frames, stream);
}

int qwen4_vit_patchify_u8_bf16(
    const uint8_t* rgb, const uint32_t* coords, __nv_bfloat16* out,
    int n_patches, int img_width, int p, int frames, cudaStream_t stream
) {
    return launch_vit_patchify_u8<__nv_bfloat16>(rgb, coords, out, n_patches, img_width, p, frames, stream);
}

int qwen4_vit_flash_attn_bf16(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* out,
    int heads, int n_tokens, int dim, float scale, cudaStream_t stream
) {
    if (heads <= 0 || n_tokens <= 0) return static_cast<int>(cudaSuccess);
    if (dim <= 0 || dim > 128) return static_cast<int>(cudaErrorInvalidValue);
    if (!qwen4::device_supports_bf16_wmma()) return static_cast<int>(cudaErrorNotSupported);
    const int dim_pad = (dim + 15) & ~15;
    const size_t smem = static_cast<size_t>(256) * static_cast<size_t>(dim_pad) + 6528u;
    const dim3 grid((n_tokens + 31) / 32, heads);
    vit_flash_attn_bf16_kernel<<<grid, 128, smem, stream>>>(
        q, k, v, out, heads, n_tokens, dim, dim_pad, scale
    );
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
