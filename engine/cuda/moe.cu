#include "common.cuh"

#include <limits.h>
#include <math.h>
#include <stddef.h>

namespace {

constexpr int MOE_MAX_TOPK = 32;
constexpr int MOE_BM = 16;
constexpr int MOE_BK = 256;
static_assert(MOE_BK <= 256 && (MOE_BK % 8) == 0, "MOE_BK must be <= 256 and a multiple of 8 for warp uint4 loads");

__device__ __forceinline__ bool better_score(float va, int ia, float vb, int ib) {
    // Sanitize NaN -> -INFINITY and canonicalize -0.0f -> +0.0f to match ops.rs:214 without INT_MAX OOB.
    const float a = isnan(va) ? -INFINITY : (va + 0.0f);
    const float b = isnan(vb) ? -INFINITY : (vb + 0.0f);
    return (a > b) || (a == b && ia < ib);
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, val, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, offset);
        if (better_score(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ float warp_reduce_max_moe(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// ---------------------------------------------------------------- router softmax + deterministic top-k

template <typename T>
__global__ void moe_router_topk_kernel(
    const T* __restrict__ input,
    uint32_t* __restrict__ top_idx,
    float* __restrict__ top_w,
    float* __restrict__ shared_w,
    int num_experts,
    int top_k,
    int stride_in,
    int is_logits
) {
    const int t = blockIdx.x;
    const T* row = input + static_cast<size_t>(t) * static_cast<size_t>(stride_in);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float smem_v[8];
    __shared__ int smem_i[8];
    __shared__ float s_scalar;
    __shared__ uint32_t picked_idx[MOE_MAX_TOPK];
    __shared__ float picked_prob[MOE_MAX_TOPK];

    float row_max = 0.0f;
    float inv_sum = 1.0f;

    if (is_logits) {
        float lmax = -INFINITY;
        for (int e = tid; e < num_experts; e += blockDim.x) {
            lmax = fmaxf(lmax, qwen4::to_f32(row[e]));
        }
        lmax = warp_reduce_max_moe(lmax);
        if (lane == 0) smem_v[warp] = lmax;
        __syncthreads();

        float bmax = (tid < 8) ? smem_v[tid] : -INFINITY;
        if (warp == 0) bmax = warp_reduce_max_moe(bmax);
        if (tid == 0) s_scalar = bmax;
        __syncthreads();
        row_max = s_scalar;

        float lsum = 0.0f;
        if (isfinite(row_max)) {
            for (int e = tid; e < num_experts; e += blockDim.x) {
                lsum += expf(qwen4::to_f32(row[e]) - row_max);
            }
        }
        lsum = qwen4::warp_reduce_sum(lsum);
        if (lane == 0) smem_v[warp] = lsum;
        __syncthreads();

        float bsum = (tid < 8) ? smem_v[tid] : 0.0f;
        if (warp == 0) bsum = qwen4::warp_reduce_sum(bsum);
        if (tid == 0) s_scalar = (isfinite(row_max) && bsum > 0.0f) ? (1.0f / bsum) : 0.0f;
        __syncthreads();
        inv_sum = s_scalar;
    }

    // Fast path cache when E <= 256 (true for both tiny E=8 and Qwen4 E=256): each thread holds at most 1 expert.
    const bool single_cached = (num_experts <= 256);
    float cached_p = -INFINITY;
    if (single_cached && tid < num_experts) {
        const float raw = qwen4::to_f32(row[tid]);
        cached_p = is_logits ? (isfinite(row_max) ? (expf(raw - row_max) * inv_sum) : 0.0f) : raw;
    }

    for (int k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        int best_i = INT_MAX;

        if (single_cached) {
            if (tid < num_experts) {
                bool taken = false;
                for (int p = 0; p < k; ++p) {
                    if (picked_idx[p] == static_cast<uint32_t>(tid)) {
                        taken = true;
                        break;
                    }
                }
                if (!taken) {
                    best_v = cached_p;
                    best_i = tid;
                }
            }
        } else {
            for (int e = tid; e < num_experts; e += blockDim.x) {
                bool taken = false;
                for (int p = 0; p < k; ++p) {
                    if (picked_idx[p] == static_cast<uint32_t>(e)) {
                        taken = true;
                        break;
                    }
                }
                if (!taken) {
                    const float raw = qwen4::to_f32(row[e]);
                    const float prob = is_logits ? (isfinite(row_max) ? (expf(raw - row_max) * inv_sum) : 0.0f) : raw;
                    if (better_score(prob, e, best_v, best_i)) {
                        best_v = prob;
                        best_i = e;
                    }
                }
            }
        }

        warp_reduce_argmax(best_v, best_i);
        if (lane == 0) {
            smem_v[warp] = best_v;
            smem_i[warp] = best_i;
        }
        __syncthreads();

        if (warp == 0) {
            float wv = (lane < 8) ? smem_v[lane] : -INFINITY;
            int wi = (lane < 8) ? smem_i[lane] : INT_MAX;
            warp_reduce_argmax(wv, wi);
            if (lane == 0) {
                if (wi < 0 || wi >= num_experts) {
                    wi = 0;
                    wv = 0.0f;
                }
                picked_idx[k] = static_cast<uint32_t>(wi);
                picked_prob[k] = isnan(wv) ? 0.0f : wv;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            wsum += picked_prob[k];
        }
        const float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(top_k);
        for (int k = 0; k < top_k; ++k) {
            top_idx[base + k] = picked_idx[k];
            top_w[base + k] = picked_prob[k] * inv;
        }
        if (shared_w != nullptr) {
            const float sg = qwen4::to_f32(row[num_experts]);
            shared_w[t] = 1.0f / (1.0f + expf(-sg));
        }
    }
}

// ---------------------------------------------------------------- decode (T = 1) fused GEMV kernels

__device__ __forceinline__ float dot_bf16_vec8(const uint4* __restrict__ a, const uint4* __restrict__ b, int n8, int lane) {
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 av = a[i];
        const uint4 bv = b[i];
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 af = __bfloat1622float2(a2[k]);
            const float2 bf = __bfloat1622float2(b2[k]);
            acc = fmaf(af.x, bf.x, acc);
            acc = fmaf(af.y, bf.y, acc);
        }
    }
    return acc;
}

template <typename T>
__global__ void moe_decode_gate_up_silu_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gate_up,
    const T* __restrict__ shared_gate_up,
    const uint32_t* __restrict__ top_idx,
    T* __restrict__ inter,
    int hidden,
    int inner,
    int top_k
) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    T* sx = reinterpret_cast<T*>(smem_raw);

    // Cooperatively load x[0..hidden] into SMEM once per block.
    for (int j = threadIdx.x; j < hidden; j += blockDim.x) {
        sx[j] = x[j];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int k_slot = blockIdx.y;

    if (row >= inner) {
        return;
    }

    const size_t H = static_cast<size_t>(hidden);
    const size_t I = static_cast<size_t>(inner);
    const T* w_base = (k_slot < top_k)
        ? (gate_up + static_cast<size_t>(top_idx[k_slot]) * (2 * I) * H)
        : shared_gate_up;
    const T* w_gate = w_base + static_cast<size_t>(row) * H;
    const T* w_up = w_base + static_cast<size_t>(row + inner) * H;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if constexpr (sizeof(T) == 2) {
        if ((hidden & 7) == 0 &&
            (reinterpret_cast<uintptr_t>(sx) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(w_gate) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(w_up) & 15u) == 0) {
            const int n8 = hidden >> 3;
            const uint4* xv = reinterpret_cast<const uint4*>(sx);
            const uint4* gv = reinterpret_cast<const uint4*>(w_gate);
            const uint4* uv = reinterpret_cast<const uint4*>(w_up);
            for (int i = lane; i < n8; i += 32) {
                const uint4 xraw = xv[i];
                const uint4 graw = gv[i];
                const uint4 uraw = uv[i];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
                const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uraw);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float2 xf = __bfloat1622float2(x2[c]);
                    const float2 gf = __bfloat1622float2(g2[c]);
                    const float2 uf = __bfloat1622float2(u2[c]);
                    acc_g = fmaf(xf.x, gf.x, acc_g);
                    acc_g = fmaf(xf.y, gf.y, acc_g);
                    acc_u = fmaf(xf.x, uf.x, acc_u);
                    acc_u = fmaf(xf.y, uf.y, acc_u);
                }
            }
        } else {
            for (int j = lane; j < hidden; j += 32) {
                const float xv = qwen4::to_f32(sx[j]);
                acc_g = fmaf(xv, qwen4::to_f32(w_gate[j]), acc_g);
                acc_u = fmaf(xv, qwen4::to_f32(w_up[j]), acc_u);
            }
        }
    } else {
        for (int j = lane; j < hidden; j += 32) {
            const float xv = qwen4::to_f32(sx[j]);
            acc_g = fmaf(xv, qwen4::to_f32(w_gate[j]), acc_g);
            acc_u = fmaf(xv, qwen4::to_f32(w_up[j]), acc_u);
        }
    }

    acc_g = qwen4::warp_reduce_sum(acc_g);
    acc_u = qwen4::warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter[static_cast<size_t>(k_slot) * I + static_cast<size_t>(row)] = qwen4::from_f32<T>(silu_f32(acc_g) * acc_u);
    }
}

template <typename T>
__global__ void moe_decode_down_reduce_kernel(
    const T* __restrict__ inter,
    const T* __restrict__ down,
    const T* __restrict__ shared_down,
    const uint32_t* __restrict__ top_idx,
    const float* __restrict__ top_w,
    const float* __restrict__ shared_w,
    T* __restrict__ out,
    int hidden,
    int inner,
    int top_k,
    int active
) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    T* s_inter = reinterpret_cast<T*>(smem_raw);

    const int total_inter = active * inner;
    for (int j = threadIdx.x; j < total_inter; j += blockDim.x) {
        s_inter[j] = inter[j];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= hidden) {
        return;
    }

    const size_t H = static_cast<size_t>(hidden);
    const size_t I = static_cast<size_t>(inner);
    float total = 0.0f;

    for (int k_slot = 0; k_slot < active; ++k_slot) {
        const T* w_row = (k_slot < top_k)
            ? (down + (static_cast<size_t>(top_idx[k_slot]) * H + static_cast<size_t>(row)) * I)
            : (shared_down + static_cast<size_t>(row) * I);
        const float w = (k_slot < top_k) ? top_w[k_slot] : shared_w[0];
        const T* iv = s_inter + static_cast<size_t>(k_slot) * I;

        float acc = 0.0f;
        if constexpr (sizeof(T) == 2) {
            if ((inner & 7) == 0 &&
                (reinterpret_cast<uintptr_t>(iv) & 15u) == 0 &&
                (reinterpret_cast<uintptr_t>(w_row) & 15u) == 0) {
                acc = dot_bf16_vec8(reinterpret_cast<const uint4*>(iv), reinterpret_cast<const uint4*>(w_row), inner >> 3, lane);
            } else {
                for (int j = lane; j < inner; j += 32) {
                    acc = fmaf(qwen4::to_f32(iv[j]), qwen4::to_f32(w_row[j]), acc);
                }
            }
        } else {
            for (int j = lane; j < inner; j += 32) {
                acc = fmaf(qwen4::to_f32(iv[j]), qwen4::to_f32(w_row[j]), acc);
            }
        }
        acc = qwen4::warp_reduce_sum(acc);
        total = fmaf(w, acc, total);
    }

    if (lane == 0) {
        out[row] = qwen4::from_f32<T>(total);
    }
}

// ---------------------------------------------------------------- prefill (T > 1) deterministic tile-grouped MoE

__global__ void moe_prefill_histogram_kernel(
    const uint32_t* __restrict__ top_idx,
    int* __restrict__ counts,
    int total_assigns
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_assigns) {
        atomicAdd(&counts[top_idx[idx]], 1);
    }
}

__global__ void moe_prefill_build_tiles_kernel(
    const int* __restrict__ counts,
    int* __restrict__ cursors,
    int* __restrict__ tile_expert,
    int* __restrict__ tile_start,
    int* __restrict__ tile_count,
    int* __restrict__ d_num_tiles,
    int num_experts
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int offset = 0;
    int tiles = 0;
    for (int e = 0; e < num_experts; ++e) {
        cursors[e] = offset;
        const int c = counts[e];
        for (int off = 0; off < c; off += MOE_BM) {
            const int cnt = (c - off < MOE_BM) ? (c - off) : MOE_BM;
            tile_expert[tiles] = e;
            tile_start[tiles] = offset + off;
            tile_count[tiles] = cnt;
            ++tiles;
        }
        offset += c;
    }
    *d_num_tiles = tiles;
}

__global__ void moe_prefill_scatter_kernel(
    const uint32_t* __restrict__ top_idx,
    int* __restrict__ cursors,
    int* __restrict__ sorted_tokens,
    int* __restrict__ token_slot,
    int total_assigns,
    int top_k
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_assigns) {
        const int t = idx / top_k;
        const uint32_t e = top_idx[idx];
        const int slot = atomicAdd(&cursors[e], 1);
        sorted_tokens[slot] = t;
        token_slot[idx] = slot;
    }
}

template <typename T>
__global__ void moe_prefill_gate_up_silu_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gate_up,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_count,
    const int* __restrict__ d_num_tiles,
    const int* __restrict__ sorted_tokens,
    T* __restrict__ inter,
    int hidden,
    int inner
) {
    const int tile = blockIdx.x;
    if (tile >= *d_num_tiles) return;

    const int e = tile_expert[tile];
    const int start = tile_start[tile];
    const int count = tile_count[tile];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.y * 4 + warp;

    __shared__ int s_tok[MOE_BM];
    __shared__ __align__(16) T sx[MOE_BM * MOE_BK];

    if (tid < count) {
        s_tok[tid] = sorted_tokens[start + tid];
    }
    __syncthreads();

    float acc_g[MOE_BM];
    float acc_u[MOE_BM];
    #pragma unroll
    for (int m = 0; m < MOE_BM; ++m) {
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    const size_t H = static_cast<size_t>(hidden);
    const size_t I = static_cast<size_t>(inner);
    const T* w_base = gate_up + static_cast<size_t>(e) * (2 * I) * H;
    const T* w_gate = (row < inner) ? (w_base + static_cast<size_t>(row) * H) : nullptr;
    const T* w_up = (row < inner) ? (w_base + static_cast<size_t>(row + inner) * H) : nullptr;

    for (int k0 = 0; k0 < hidden; k0 += MOE_BK) {
        const int k_len = (hidden - k0 < MOE_BK) ? (hidden - k0) : MOE_BK;
        // All 128 threads cooperatively load X tile [count, k_len] into SMEM.
        const int total_load = count * k_len;
        for (int idx = tid; idx < total_load; idx += blockDim.x) {
            const int m = idx / k_len;
            const int j = idx % k_len;
            sx[m * MOE_BK + j] = x[static_cast<size_t>(s_tok[m]) * H + static_cast<size_t>(k0 + j)];
        }
        __syncthreads();

        if (row < inner) {
            if constexpr (sizeof(T) == 2) {
                if ((k_len & 7) == 0 &&
                    (reinterpret_cast<uintptr_t>(w_gate + k0) & 15u) == 0 &&
                    (reinterpret_cast<uintptr_t>(w_up + k0) & 15u) == 0) {
                    const int j8 = lane;
                    if (j8 < (k_len >> 3)) {
                        const uint4 graw = reinterpret_cast<const uint4*>(w_gate + k0)[j8];
                        const uint4 uraw = reinterpret_cast<const uint4*>(w_up + k0)[j8];
                        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
                        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uraw);
                        float gf[8], uf[8];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float2 g_pair = __bfloat1622float2(g2[c]);
                            const float2 u_pair = __bfloat1622float2(u2[c]);
                            gf[2 * c] = g_pair.x;
                            gf[2 * c + 1] = g_pair.y;
                            uf[2 * c] = u_pair.x;
                            uf[2 * c + 1] = u_pair.y;
                        }
                        for (int m = 0; m < count; ++m) {
                            const uint4 xraw = reinterpret_cast<const uint4*>(sx + m * MOE_BK)[j8];
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                            float ag = acc_g[m];
                            float au = acc_u[m];
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const float2 xf = __bfloat1622float2(x2[c]);
                                ag = fmaf(xf.x, gf[2 * c], ag);
                                ag = fmaf(xf.y, gf[2 * c + 1], ag);
                                au = fmaf(xf.x, uf[2 * c], au);
                                au = fmaf(xf.y, uf[2 * c + 1], au);
                            }
                            acc_g[m] = ag;
                            acc_u[m] = au;
                        }
                    }
                } else {
                    for (int j = lane; j < k_len; j += 32) {
                        const float gv = qwen4::to_f32(w_gate[k0 + j]);
                        const float uv = qwen4::to_f32(w_up[k0 + j]);
                        for (int m = 0; m < count; ++m) {
                            const float xv = qwen4::to_f32(sx[m * MOE_BK + j]);
                            acc_g[m] = fmaf(xv, gv, acc_g[m]);
                            acc_u[m] = fmaf(xv, uv, acc_u[m]);
                        }
                    }
                }
            } else {
                for (int j = lane; j < k_len; j += 32) {
                    const float gv = qwen4::to_f32(w_gate[k0 + j]);
                    const float uv = qwen4::to_f32(w_up[k0 + j]);
                    for (int m = 0; m < count; ++m) {
                        const float xv = qwen4::to_f32(sx[m * MOE_BK + j]);
                        acc_g[m] = fmaf(xv, gv, acc_g[m]);
                        acc_u[m] = fmaf(xv, uv, acc_u[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < inner) {
        for (int m = 0; m < count; ++m) {
            const float g = qwen4::warp_reduce_sum(acc_g[m]);
            const float u = qwen4::warp_reduce_sum(acc_u[m]);
            if (lane == 0) {
                inter[static_cast<size_t>(start + m) * I + static_cast<size_t>(row)] = qwen4::from_f32<T>(silu_f32(g) * u);
            }
        }
    }
}

template <typename T>
__global__ void moe_prefill_down_kernel(
    const T* __restrict__ inter,
    const T* __restrict__ down,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_count,
    const int* __restrict__ d_num_tiles,
    T* __restrict__ down_out,
    int hidden,
    int inner
) {
    const int tile = blockIdx.x;
    if (tile >= *d_num_tiles) return;

    const int e = tile_expert[tile];
    const int start = tile_start[tile];
    const int count = tile_count[tile];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.y * 4 + warp;

    __shared__ __align__(16) T s_inter[MOE_BM * MOE_BK];

    float acc[MOE_BM];
    #pragma unroll
    for (int m = 0; m < MOE_BM; ++m) {
        acc[m] = 0.0f;
    }

    const size_t H = static_cast<size_t>(hidden);
    const size_t I = static_cast<size_t>(inner);
    const T* w_row = (row < hidden) ? (down + (static_cast<size_t>(e) * H + static_cast<size_t>(row)) * I) : nullptr;

    for (int k0 = 0; k0 < inner; k0 += MOE_BK) {
        const int k_len = (inner - k0 < MOE_BK) ? (inner - k0) : MOE_BK;
        const int total_load = count * k_len;
        for (int idx = tid; idx < total_load; idx += blockDim.x) {
            const int m = idx / k_len;
            const int j = idx % k_len;
            s_inter[m * MOE_BK + j] = inter[static_cast<size_t>(start + m) * I + static_cast<size_t>(k0 + j)];
        }
        __syncthreads();

        if (row < hidden) {
            if constexpr (sizeof(T) == 2) {
                if ((k_len & 7) == 0 && (reinterpret_cast<uintptr_t>(w_row + k0) & 15u) == 0) {
                    const int j8 = lane;
                    if (j8 < (k_len >> 3)) {
                        const uint4 wraw = reinterpret_cast<const uint4*>(w_row + k0)[j8];
                        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                        float wf[8];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float2 wp = __bfloat1622float2(w2[c]);
                            wf[2 * c] = wp.x;
                            wf[2 * c + 1] = wp.y;
                        }
                        for (int m = 0; m < count; ++m) {
                            const uint4 iraw = reinterpret_cast<const uint4*>(s_inter + m * MOE_BK)[j8];
                            const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&iraw);
                            float a = acc[m];
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const float2 iv = __bfloat1622float2(i2[c]);
                                a = fmaf(iv.x, wf[2 * c], a);
                                a = fmaf(iv.y, wf[2 * c + 1], a);
                            }
                            acc[m] = a;
                        }
                    }
                } else {
                    for (int j = lane; j < k_len; j += 32) {
                        const float wv = qwen4::to_f32(w_row[k0 + j]);
                        for (int m = 0; m < count; ++m) {
                            acc[m] = fmaf(qwen4::to_f32(s_inter[m * MOE_BK + j]), wv, acc[m]);
                        }
                    }
                }
            } else {
                for (int j = lane; j < k_len; j += 32) {
                    const float wv = qwen4::to_f32(w_row[k0 + j]);
                    for (int m = 0; m < count; ++m) {
                        acc[m] = fmaf(qwen4::to_f32(s_inter[m * MOE_BK + j]), wv, acc[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < hidden) {
        for (int m = 0; m < count; ++m) {
            const float v = qwen4::warp_reduce_sum(acc[m]);
            if (lane == 0) {
                down_out[static_cast<size_t>(start + m) * H + static_cast<size_t>(row)] = qwen4::from_f32<T>(v);
            }
        }
    }
}

template <typename T>
__global__ void moe_prefill_reduce_kernel(
    const T* __restrict__ down_out,
    const int* __restrict__ token_slot,
    const float* __restrict__ top_w,
    T* __restrict__ out,
    int hidden,
    int top_k
) {
    const int t = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= hidden) return;

    const size_t H = static_cast<size_t>(hidden);
    const size_t base = static_cast<size_t>(t) * static_cast<size_t>(top_k);
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int slot = token_slot[base + k];
        sum = fmaf(top_w[base + k], qwen4::to_f32(down_out[static_cast<size_t>(slot) * H + static_cast<size_t>(d)]), sum);
    }
    out[static_cast<size_t>(t) * H + static_cast<size_t>(d)] = qwen4::from_f32<T>(sum);
}

// ---------------------------------------------------------------- launch wrappers

template <typename T, typename RouterT>
int launch_moe_decode(
    const T* x,
    const RouterT* router_in,
    const T* gate_up,
    const T* down,
    const T* shared_gate_up,
    const T* shared_down,
    T* out,
    uint32_t* top_idx,
    float* top_w,
    float* shared_w,
    T* inter,
    int hidden,
    int inner,
    int num_experts,
    int top_k,
    int is_logits,
    cudaStream_t stream
) {
    const bool fuse_shared = (shared_gate_up != nullptr && shared_down != nullptr && shared_w != nullptr);
    const int stride_in = fuse_shared ? (num_experts + 1) : num_experts;
    moe_router_topk_kernel<RouterT><<<1, 256, 0, stream>>>(
        router_in, top_idx, top_w, fuse_shared ? shared_w : nullptr, num_experts, top_k, stride_in, is_logits
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const int active = fuse_shared ? (top_k + 1) : top_k;
    const dim3 gu_grid((inner + 3) / 4, active);
    const size_t gu_smem = static_cast<size_t>(hidden) * sizeof(T);
    moe_decode_gate_up_silu_kernel<T><<<gu_grid, 128, gu_smem, stream>>>(
        x, gate_up, fuse_shared ? shared_gate_up : nullptr, top_idx, inter, hidden, inner, top_k
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const int dn_grid = (hidden + 3) / 4;
    const size_t dn_smem = static_cast<size_t>(active) * static_cast<size_t>(inner) * sizeof(T);
    moe_decode_down_reduce_kernel<T><<<dn_grid, 128, dn_smem, stream>>>(
        inter, down, fuse_shared ? shared_down : nullptr, top_idx, top_w, fuse_shared ? shared_w : nullptr, out, hidden, inner, top_k, active
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_moe_prefill(
    const T* x,
    const float* probs,
    const T* gate_up,
    const T* down,
    T* out,
    uint32_t* top_idx,
    float* top_w,
    int* counts,
    int* cursors,
    int* tile_expert,
    int* tile_start,
    int* tile_count,
    int* d_num_tiles,
    int* sorted_tokens,
    int* token_slot,
    T* inter,
    T* down_out,
    int tokens,
    int hidden,
    int inner,
    int num_experts,
    int top_k,
    int max_tiles,
    cudaStream_t stream
) {
    if (tokens <= 0) return static_cast<int>(cudaSuccess);

    moe_router_topk_kernel<float><<<tokens, 256, 0, stream>>>(
        probs, top_idx, top_w, nullptr, num_experts, top_k, num_experts, 0
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    err = cudaMemsetAsync(counts, 0, static_cast<size_t>(num_experts) * sizeof(int), stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    const int total_assigns = tokens * top_k;
    const int assign_blocks = (total_assigns + 255) / 256;
    moe_prefill_histogram_kernel<<<assign_blocks, 256, 0, stream>>>(top_idx, counts, total_assigns);
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    moe_prefill_build_tiles_kernel<<<1, 1, 0, stream>>>(
        counts, cursors, tile_expert, tile_start, tile_count, d_num_tiles, num_experts
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    moe_prefill_scatter_kernel<<<assign_blocks, 256, 0, stream>>>(
        top_idx, cursors, sorted_tokens, token_slot, total_assigns, top_k
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const dim3 gu_grid(max_tiles, (inner + 3) / 4);
    moe_prefill_gate_up_silu_kernel<T><<<gu_grid, 128, 0, stream>>>(
        x, gate_up, tile_expert, tile_start, tile_count, d_num_tiles, sorted_tokens, inter, hidden, inner
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const dim3 dn_grid(max_tiles, (hidden + 3) / 4);
    moe_prefill_down_kernel<T><<<dn_grid, 128, 0, stream>>>(
        inter, down, tile_expert, tile_start, tile_count, d_num_tiles, down_out, hidden, inner
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const dim3 red_grid(tokens, (hidden + 255) / 256);
    moe_prefill_reduce_kernel<T><<<red_grid, 256, 0, stream>>>(
        down_out, token_slot, top_w, out, hidden, top_k
    );
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

// Decode from precomputed FP32 probs (used by Ops::experts for T=1).
int qwen4_moe_decode_probs_f32(
    const float* x, const float* probs, const float* gate_up, const float* down,
    float* out, uint32_t* top_idx, float* top_w, float* inter,
    int hidden, int inner, int num_experts, int top_k, cudaStream_t stream
) {
    return launch_moe_decode<float, float>(
        x, probs, gate_up, down, nullptr, nullptr, out, top_idx, top_w, nullptr, inter,
        hidden, inner, num_experts, top_k, 0, stream
    );
}

int qwen4_moe_decode_probs_bf16(
    const __nv_bfloat16* x, const float* probs, const __nv_bfloat16* gate_up, const __nv_bfloat16* down,
    __nv_bfloat16* out, uint32_t* top_idx, float* top_w, __nv_bfloat16* inter,
    int hidden, int inner, int num_experts, int top_k, cudaStream_t stream
) {
    return launch_moe_decode<__nv_bfloat16, float>(
        x, probs, gate_up, down, nullptr, nullptr, out, top_idx, top_w, nullptr, inter,
        hidden, inner, num_experts, top_k, 0, stream
    );
}

// Decode from raw [E + 1] logits with fused shared expert (used by Moe::forward for T=1).
int qwen4_moe_decode_fused_f32(
    const float* x, const float* router_sg_logits, const float* gate_up, const float* down,
    const float* shared_gate_up, const float* shared_down,
    float* out, uint32_t* top_idx, float* top_w, float* shared_w, float* inter,
    int hidden, int inner, int num_experts, int top_k, cudaStream_t stream
) {
    return launch_moe_decode<float, float>(
        x, router_sg_logits, gate_up, down, shared_gate_up, shared_down, out, top_idx, top_w, shared_w, inter,
        hidden, inner, num_experts, top_k, 1, stream
    );
}

int qwen4_moe_decode_fused_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* router_sg_logits, const __nv_bfloat16* gate_up, const __nv_bfloat16* down,
    const __nv_bfloat16* shared_gate_up, const __nv_bfloat16* shared_down,
    __nv_bfloat16* out, uint32_t* top_idx, float* top_w, float* shared_w, __nv_bfloat16* inter,
    int hidden, int inner, int num_experts, int top_k, cudaStream_t stream
) {
    return launch_moe_decode<__nv_bfloat16, __nv_bfloat16>(
        x, router_sg_logits, gate_up, down, shared_gate_up, shared_down, out, top_idx, top_w, shared_w, inter,
        hidden, inner, num_experts, top_k, 1, stream
    );
}

// Prefill (T > 1) from FP32 probs (used by Ops::experts).
int qwen4_moe_prefill_f32(
    const float* x, const float* probs, const float* gate_up, const float* down, float* out,
    uint32_t* top_idx, float* top_w, int* counts, int* cursors,
    int* tile_expert, int* tile_start, int* tile_count, int* d_num_tiles,
    int* sorted_tokens, int* token_slot, float* inter, float* down_out,
    int tokens, int hidden, int inner, int num_experts, int top_k, int max_tiles, cudaStream_t stream
) {
    return launch_moe_prefill<float>(
        x, probs, gate_up, down, out, top_idx, top_w, counts, cursors,
        tile_expert, tile_start, tile_count, d_num_tiles, sorted_tokens, token_slot, inter, down_out,
        tokens, hidden, inner, num_experts, top_k, max_tiles, stream
    );
}

int qwen4_moe_prefill_bf16(
    const __nv_bfloat16* x, const float* probs, const __nv_bfloat16* gate_up, const __nv_bfloat16* down, __nv_bfloat16* out,
    uint32_t* top_idx, float* top_w, int* counts, int* cursors,
    int* tile_expert, int* tile_start, int* tile_count, int* d_num_tiles,
    int* sorted_tokens, int* token_slot, __nv_bfloat16* inter, __nv_bfloat16* down_out,
    int tokens, int hidden, int inner, int num_experts, int top_k, int max_tiles, cudaStream_t stream
) {
    return launch_moe_prefill<__nv_bfloat16>(
        x, probs, gate_up, down, out, top_idx, top_w, counts, cursors,
        tile_expert, tile_start, tile_count, d_num_tiles, sorted_tokens, token_slot, inter, down_out,
        tokens, hidden, inner, num_experts, top_k, max_tiles, stream
    );
}

}  // extern "C"
