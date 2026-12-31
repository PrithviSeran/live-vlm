#include "common.cuh"

#include <limits.h>
#include <math.h>
#include <mma.h>
#include <stddef.h>

namespace {

constexpr int MOE_MAX_TOPK = 32;
constexpr int MOE_BM = 16;
constexpr int MOE_BM_WMMA = 32;
constexpr int MOE_BK = 256;
static_assert(MOE_BK <= 256 && (MOE_BK % 8) == 0, "MOE_BK must be <= 256 and a multiple of 8 for warp uint4 loads");

__device__ __forceinline__ uint4 moe_ldg_evict_first_u4(const uint4* ptr) {
    return __ldcs(ptr);
}

__device__ __forceinline__ bool better_score(float va, int ia, float vb, int ib) {
    // Sanitize NaN -> -INFINITY to match ops.rs:214 without INT_MAX OOB.
    const float a = isnan(va) ? -INFINITY : va;
    const float b = isnan(vb) ? -INFINITY : vb;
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

// 5-stage warp bitonic sort descending by `better_score` (zero barriers, exact tie-breaking).
__device__ __forceinline__ void warp_bitonic_sort_desc(float& val, int& idx, int lane) {
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir_desc = ((lane & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, val, stride);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, stride);
            const bool is_lower = (lane < (lane ^ stride));
            const bool want_better = (is_lower == dir_desc);
            const bool other_better = better_score(ov, oi, val, idx);
            if ((want_better && other_better) || (!want_better && !other_better && (val != ov || idx != oi))) {
                val = ov;
                idx = oi;
            }
        }
    }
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
    __shared__ uint32_t picked_idx[MOE_MAX_TOPK];
    __shared__ float picked_prob[MOE_MAX_TOPK];

    float row_max = 0.0f;
    float inv_sum = 1.0f;

    if (is_logits) {
        float lmax = -INFINITY;
        for (int e = tid; e < num_experts; e += blockDim.x) {
            lmax = fmaxf(lmax, qwen4::to_f32(row[e]));
        }
        row_max = qwen4::block_reduce_max(lmax);

        float lsum = 0.0f;
        if (isfinite(row_max)) {
            for (int e = tid; e < num_experts; e += blockDim.x) {
                lsum += expf(qwen4::to_f32(row[e]) - row_max);
            }
        }
        const float bsum = qwen4::block_reduce_sum(lsum);
        inv_sum = (isfinite(row_max) && bsum > 0.0f) ? (1.0f / bsum) : 0.0f;
    }

    // Fast warp-bitonic path for E <= 256 && top_k <= 8 (Qwen4 E=256, K=8; tiny E=8, K=3):
    // 1 single __syncthreads() instead of 2*top_k = 16 barriers, bit-exact deterministic tie-breaking.
    if (num_experts <= 256 && top_k <= 8) {
        __shared__ float cand_v[64];
        __shared__ int cand_i[64];

        float my_v = -INFINITY;
        int my_i = INT_MAX;
        if (tid < num_experts) {
            const float raw = qwen4::to_f32(row[tid]);
            my_v = is_logits ? (isfinite(row_max) ? (expf(raw - row_max) * inv_sum) : 0.0f) : raw;
            my_i = tid;
        }
        warp_bitonic_sort_desc(my_v, my_i, lane);
        if (lane < top_k) {
            cand_v[warp * top_k + lane] = my_v;
            cand_i[warp * top_k + lane] = my_i;
        }
        __syncthreads();

        if (warp == 0) {
            const int total_cand = 8 * top_k;
            float v0 = (lane < total_cand) ? cand_v[lane] : -INFINITY;
            int i0 = (lane < total_cand) ? cand_i[lane] : INT_MAX;
            float v1 = (lane + 32 < total_cand) ? cand_v[lane + 32] : -INFINITY;
            int i1 = (lane + 32 < total_cand) ? cand_i[lane + 32] : INT_MAX;

            for (int k = 0; k < top_k; ++k) {
                const bool use_0 = better_score(v0, i0, v1, i1);
                float bv = use_0 ? v0 : v1;
                int bi = use_0 ? i0 : i1;
                warp_reduce_argmax(bv, bi);
                if (lane == 0) {
                    int wi = bi;
                    float wv = bv;
                    if (wi < 0 || wi >= num_experts) {
                        wi = 0;
                        wv = 0.0f;
                    }
                    picked_idx[k] = static_cast<uint32_t>(wi);
                    picked_prob[k] = isnan(wv) ? 0.0f : wv;
                }
                if (i0 == bi) { v0 = -INFINITY; i0 = INT_MAX; }
                if (i1 == bi) { v1 = -INFINITY; i1 = INT_MAX; }
            }
            if (lane == 0) {
                float wsum = 0.0f;
                for (int k = 0; k < top_k; ++k) wsum += picked_prob[k];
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
        return;
    }

    // General fallback for num_experts > 256 or top_k > 8.
    const bool single_cached = (num_experts <= 256);
    float cached_p = -INFINITY;
    bool taken = false;
    if (single_cached && tid < num_experts) {
        const float raw = qwen4::to_f32(row[tid]);
        cached_p = is_logits ? (isfinite(row_max) ? (expf(raw - row_max) * inv_sum) : 0.0f) : raw;
    }

    for (int k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        int best_i = INT_MAX;

        if (single_cached) {
            if (tid < num_experts && !taken) {
                best_v = cached_p;
                best_i = tid;
            }
        } else {
            auto is_taken = [&](int e) {
                for (int p = 0; p < k; ++p) {
                    if (picked_idx[p] == static_cast<uint32_t>(e)) return true;
                }
                return false;
            };
            for (int e = tid; e < num_experts; e += blockDim.x) {
                if (!is_taken(e)) {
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
        if (single_cached && tid == static_cast<int>(picked_idx[k])) {
            taken = true;
            cached_p = -INFINITY;
        }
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
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int k_slot = blockIdx.y;
    if (row >= inner) return;

    const size_t H = static_cast<size_t>(hidden);
    const size_t I = static_cast<size_t>(inner);
    const T* w_base = (k_slot < top_k)
        ? (gate_up + static_cast<size_t>(top_idx[k_slot]) * (2 * I) * H)
        : shared_gate_up;
    const T* w_gate = w_base + static_cast<size_t>(row) * H;
    const T* w_up = w_base + static_cast<size_t>(row + inner) * H;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    bool vec = false;
    if constexpr (sizeof(T) == 2) {
        if ((hidden & 7) == 0 && qwen4::is_aligned16(x) && qwen4::is_aligned16(w_gate) && qwen4::is_aligned16(w_up)) {
            const int n8 = hidden >> 3;
            const uint4* xv = reinterpret_cast<const uint4*>(x);
            const uint4* gv = reinterpret_cast<const uint4*>(w_gate);
            const uint4* uv = reinterpret_cast<const uint4*>(w_up);
            #pragma unroll 4
            for (int i = lane; i < n8; i += 32) {
                const uint4 xraw = __ldg(xv + i);
                const uint4 graw = moe_ldg_evict_first_u4(gv + i);
                const uint4 uraw = moe_ldg_evict_first_u4(uv + i);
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
            vec = true;
        }
    }
    if (!vec) {
        for (int j = lane; j < hidden; j += 32) {
            const float xv = qwen4::to_f32(x[j]);
            acc_g = fmaf(xv, qwen4::to_f32(w_gate[j]), acc_g);
            acc_u = fmaf(xv, qwen4::to_f32(w_up[j]), acc_u);
        }
    }

    acc_g = qwen4::warp_reduce_sum(acc_g);
    acc_u = qwen4::warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter[static_cast<size_t>(k_slot) * I + static_cast<size_t>(row)] =
            qwen4::from_f32<T>(qwen4::silu_f32(acc_g) * acc_u);
    }
}

template <typename T, bool Fast64>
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
    __shared__ uint32_t s_top_idx[MOE_MAX_TOPK];
    __shared__ float s_top_w[MOE_MAX_TOPK + 1];

    const int tid = threadIdx.x;
    if (tid < top_k) {
        s_top_idx[tid] = top_idx[tid];
        s_top_w[tid] = top_w[tid];
    }
    if (tid == 0 && active > top_k) {
        s_top_w[top_k] = shared_w[0];
    }
    __syncthreads();

    const size_t H = static_cast<size_t>(hidden);
    const size_t I = static_cast<size_t>(inner);

    if constexpr (Fast64 && sizeof(T) == 2) {
        // High-occupancy Hopper/Ada path: 2 rows/block x 64 threads/row (1024 blocks = 4096 warps = 31 warps/SM on H200).
        // Zero dynamic SMEM (inter is only ~9 KB and stays L1/L2 resident). For inner=512 (n8=64), 1 uint4 load/thread/expert.
        __shared__ float s_red[2][2];
        const int row_in_blk = tid >> 6;
        const int lane64 = tid & 63;
        const int half_w = lane64 >> 5;
        const int lane = tid & 31;
        const int row = blockIdx.x * 2 + row_in_blk;
        const int n8 = inner >> 3;
        float total = 0.0f;

        if (row < hidden) {
            if (n8 == 64 && active > 0) {
                // Software-pipelined cross-expert prefetch (`k_slot + 1`) + L2::evict_first streaming weight loads.
                const T* w_row0 = (0 < top_k)
                    ? (down + (static_cast<size_t>(s_top_idx[0]) * H + static_cast<size_t>(row)) * I)
                    : (shared_down + static_cast<size_t>(row) * I);
                uint4 w_next = moe_ldg_evict_first_u4(reinterpret_cast<const uint4*>(w_row0) + lane64);
                uint4 i_next = __ldg(reinterpret_cast<const uint4*>(inter) + lane64);

                for (int k_slot = 0; k_slot < active; ++k_slot) {
                    const uint4 wv = w_next;
                    const uint4 iv = i_next;
                    if (k_slot + 1 < active) {
                        const int kn = k_slot + 1;
                        const T* wn_row = (kn < top_k)
                            ? (down + (static_cast<size_t>(s_top_idx[kn]) * H + static_cast<size_t>(row)) * I)
                            : (shared_down + static_cast<size_t>(row) * I);
                        w_next = moe_ldg_evict_first_u4(reinterpret_cast<const uint4*>(wn_row) + lane64);
                        i_next = __ldg(reinterpret_cast<const uint4*>(inter + static_cast<size_t>(kn) * I) + lane64);
                    }
                    const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&iv);
                    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
                    float acc = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 fi = __bfloat1622float2(i2[c]);
                        const float2 fw = __bfloat1622float2(w2[c]);
                        acc = fmaf(fi.x, fw.x, acc);
                        acc = fmaf(fi.y, fw.y, acc);
                    }
                    total = fmaf(s_top_w[k_slot], acc, total);
                }
            } else {
                for (int k_slot = 0; k_slot < active; ++k_slot) {
                    const T* w_row = (k_slot < top_k)
                        ? (down + (static_cast<size_t>(s_top_idx[k_slot]) * H + static_cast<size_t>(row)) * I)
                        : (shared_down + static_cast<size_t>(row) * I);
                    const float w = s_top_w[k_slot];
                    const uint4* iv8 = reinterpret_cast<const uint4*>(inter + static_cast<size_t>(k_slot) * I);
                    const uint4* wv8 = reinterpret_cast<const uint4*>(w_row);

                    float acc = 0.0f;
                    for (int i = lane64; i < n8; i += 64) {
                        const uint4 iv = __ldg(iv8 + i);
                        const uint4 wv = moe_ldg_evict_first_u4(wv8 + i);
                        const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&iv);
                        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float2 fi = __bfloat1622float2(i2[c]);
                            const float2 fw = __bfloat1622float2(w2[c]);
                            acc = fmaf(fi.x, fw.x, acc);
                            acc = fmaf(fi.y, fw.y, acc);
                        }
                    }
                    total = fmaf(w, acc, total);
                }
            }
        }

        total = qwen4::warp_reduce_sum(total);
        if (lane == 0) {
            s_red[row_in_blk][half_w] = total;
        }
        __syncthreads();
        if (row < hidden && lane64 == 0) {
            out[row] = qwen4::from_f32<T>(s_red[row_in_blk][0] + s_red[row_in_blk][1]);
        }
    } else {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int row = blockIdx.x * 4 + warp;
        if (row >= hidden) return;

        float total = 0.0f;
        for (int k_slot = 0; k_slot < active; ++k_slot) {
            const T* w_row = (k_slot < top_k)
                ? (down + (static_cast<size_t>(s_top_idx[k_slot]) * H + static_cast<size_t>(row)) * I)
                : (shared_down + static_cast<size_t>(row) * I);
            const float w = s_top_w[k_slot];
            const T* iv = inter + static_cast<size_t>(k_slot) * I;

            float acc = 0.0f;
            bool vec = false;
            if constexpr (sizeof(T) == 2) {
                if ((inner & 7) == 0 && qwen4::is_aligned16(iv) && qwen4::is_aligned16(w_row)) {
                    acc = qwen4::dot_bf16_vec8(iv, w_row, inner >> 3, lane, 32);
                    vec = true;
                }
            }
            if (!vec) {
                for (int j = lane; j < inner; j += 32) {
                    acc = fmaf(qwen4::to_f32(iv[j]), qwen4::to_f32(w_row[j]), acc);
                }
            }
            total = fmaf(w, acc, total);
        }

        total = qwen4::warp_reduce_sum(total);
        if (lane == 0) {
            out[row] = qwen4::from_f32<T>(total);
        }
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

// Warp-parallel tile builder for E <= 256 (eliminates serial <<<1, 1>>> bottleneck), with fallback for E > 256.
__global__ void moe_prefill_build_tiles_kernel(
    const int* __restrict__ counts,
    int* __restrict__ cursors,
    int* __restrict__ tile_expert,
    int* __restrict__ tile_start,
    int* __restrict__ tile_count,
    int* __restrict__ d_num_tiles,
    int num_experts,
    int tile_bm
) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;
    if (num_experts <= 256 && blockDim.x == 256) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int c = (tid < num_experts) ? counts[tid] : 0;
        const int nt = (c + tile_bm - 1) / tile_bm;

        int c_scan = c;
        int t_scan = nt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int cn = __shfl_up_sync(0xffffffffu, c_scan, off);
            const int tn = __shfl_up_sync(0xffffffffu, t_scan, off);
            if (lane >= off) {
                c_scan += cn;
                t_scan += tn;
            }
        }
        __shared__ int s_c_warp[8];
        __shared__ int s_t_warp[8];
        if (lane == 31) {
            s_c_warp[warp] = c_scan;
            s_t_warp[warp] = t_scan;
        }
        __syncthreads();

        int c_base = 0;
        int t_base = 0;
        int total_tiles = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                c_base += s_c_warp[w];
                t_base += s_t_warp[w];
            }
            total_tiles += s_t_warp[w];
        }
        const int offset = c_base + c_scan - c;
        const int tile_off = t_base + t_scan - nt;

        if (tid < num_experts) {
            cursors[tid] = offset;
            for (int k = 0; k < nt; ++k) {
                const int off = k * tile_bm;
                const int cnt = (c - off < tile_bm) ? (c - off) : tile_bm;
                tile_expert[tile_off + k] = tid;
                tile_start[tile_off + k] = offset + off;
                tile_count[tile_off + k] = cnt;
            }
        }
        if (tid == 0) {
            *d_num_tiles = total_tiles;
        }
        return;
    }

    if (tid != 0) return;
    int offset = 0;
    int tiles = 0;
    for (int e = 0; e < num_experts; ++e) {
        cursors[e] = offset;
        const int c = counts[e];
        for (int off = 0; off < c; off += tile_bm) {
            const int cnt = (c - off < tile_bm) ? (c - off) : tile_bm;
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
            bool vec = false;
            if constexpr (sizeof(T) == 2) {
                if ((k_len & 7) == 0 && qwen4::is_aligned16(w_gate + k0) && qwen4::is_aligned16(w_up + k0)) {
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
                    vec = true;
                }
            }
            if (!vec) {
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
                inter[static_cast<size_t>(start + m) * I + static_cast<size_t>(row)] = qwen4::from_f32<T>(qwen4::silu_f32(g) * u);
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
            bool vec = false;
            if constexpr (sizeof(T) == 2) {
                if ((k_len & 7) == 0 && qwen4::is_aligned16(w_row + k0)) {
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
                    vec = true;
                }
            }
            if (!vec) {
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

// Stage P2.8: High-bandwidth BF16 WMMA Tensor-Core MoE prefill kernels (MOE_BM_WMMA = 32, BN = 64, BK = 32,
// SMEM-staged coalesced uint4/__ldcs weight tiles, strict FP32 accumulation, deterministic zero-atomic tile schedule).
// Doubles M-tile reuse vs BM=16 (halves expert weight HBM reloads at avg ~32 tok/expert) and eliminates uncoalesced
// direct-global WMMA weight loads. Requires (hidden & 15) == 0, (inner & 15) == 0, and 16B alignment.
__global__ void moe_prefill_gate_up_silu_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_up,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_count,
    const int* __restrict__ d_num_tiles,
    const int* __restrict__ sorted_tokens,
    __nv_bfloat16* __restrict__ inter,
    int hidden,
    int inner
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    const int tile = blockIdx.x;
    if (tile >= *d_num_tiles) return;

    const int e = tile_expert[tile];
    const int start = tile_start[tile];
    const int count = tile_count[tile];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bn0 = blockIdx.y * 64;
    const int n0 = bn0 + warp * 16;

    __shared__ int s_tok[MOE_BM_WMMA];
    __shared__ __align__(16) __nv_bfloat16 s_x[MOE_BM_WMMA * 32];
    __shared__ __align__(16) __nv_bfloat16 s_wg[64 * 32];
    __shared__ __align__(16) __nv_bfloat16 s_wu[64 * 32];
    __shared__ __align__(16) float s_g[4 * 256];
    __shared__ __align__(16) float s_u[4 * 256];

    if (tid < count) {
        s_tok[tid] = sorted_tokens[start + tid];
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_g0, acc_u0;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_g1, acc_u1;
    if (n0 < inner) {
        wmma::fill_fragment(acc_g0, 0.0f);
        wmma::fill_fragment(acc_u0, 0.0f);
        if (count > 16) {
            wmma::fill_fragment(acc_g1, 0.0f);
            wmma::fill_fragment(acc_u1, 0.0f);
        }
    }

    const size_t H = static_cast<size_t>(hidden);
    const size_t I = static_cast<size_t>(inner);
    const __nv_bfloat16* w_base = gate_up + static_cast<size_t>(e) * (2 * I) * H;
    const __nv_bfloat16* wg_blk = w_base + static_cast<size_t>(bn0) * H;
    const __nv_bfloat16* wu_blk = w_base + static_cast<size_t>(bn0 + inner) * H;

    const int load_r = tid >> 2;  // 0..31
    const int load_j8 = tid & 3;  // 0..3 (8 BF16s each = 32 BF16s)

    for (int k0 = 0; k0 < hidden; k0 += 32) {
        const int k_len = (hidden - k0 < 32) ? (hidden - k0) : 32;
        const bool k_valid = (load_j8 << 3) < k_len;

        // 1. Coalesced 128-bit load of X tile [32, 32] into SMEM.
        if (load_r < count && k_valid) {
            reinterpret_cast<uint4*>(s_x + load_r * 32)[load_j8] =
                __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(s_tok[load_r]) * H + k0) + load_j8);
        } else {
            reinterpret_cast<uint4*>(s_x + load_r * 32)[load_j8] = make_uint4(0u, 0u, 0u, 0u);
        }

        // 2. Coalesced 128-bit streaming loads of gate & up weight tiles [64, 32] into SMEM.
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = load_r + pass * 32;
            const int gn = bn0 + r;
            if (gn < inner && k_valid) {
                reinterpret_cast<uint4*>(s_wg + r * 32)[load_j8] =
                    moe_ldg_evict_first_u4(reinterpret_cast<const uint4*>(wg_blk + static_cast<size_t>(r) * H + k0) + load_j8);
                reinterpret_cast<uint4*>(s_wu + r * 32)[load_j8] =
                    moe_ldg_evict_first_u4(reinterpret_cast<const uint4*>(wu_blk + static_cast<size_t>(r) * H + k0) + load_j8);
            } else {
                reinterpret_cast<uint4*>(s_wg + r * 32)[load_j8] = make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint4*>(s_wu + r * 32)[load_j8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (n0 < inner) {
            const __nv_bfloat16* wg_smem = s_wg + warp * 16 * 32;
            const __nv_bfloat16* wu_smem = s_wu + warp * 16 * 32;
            for (int kk = 0; kk < k_len; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_a0;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_bg;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_bu;
                wmma::load_matrix_sync(frag_a0, s_x + kk, 32);
                wmma::load_matrix_sync(frag_bg, wg_smem + kk, 32);
                wmma::load_matrix_sync(frag_bu, wu_smem + kk, 32);
                wmma::mma_sync(acc_g0, frag_a0, frag_bg, acc_g0);
                wmma::mma_sync(acc_u0, frag_a0, frag_bu, acc_u0);
                if (count > 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_a1;
                    wmma::load_matrix_sync(frag_a1, s_x + 16 * 32 + kk, 32);
                    wmma::mma_sync(acc_g1, frag_a1, frag_bg, acc_g1);
                    wmma::mma_sync(acc_u1, frag_a1, frag_bu, acc_u1);
                }
            }
        }
        __syncthreads();
    }

    if (n0 < inner) {
        float* wg = s_g + warp * 256;
        float* wu = s_u + warp * 256;
        const int c0 = (count < 16) ? count : 16;
        wmma::store_matrix_sync(wg, acc_g0, 16, wmma::mem_row_major);
        wmma::store_matrix_sync(wu, acc_u0, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < c0 * 16; idx += 32) {
            const int m = idx >> 4;
            const int col = idx & 15;
            inter[static_cast<size_t>(start + m) * I + static_cast<size_t>(n0 + col)] =
                qwen4::from_f32<__nv_bfloat16>(qwen4::silu_f32(wg[idx]) * wu[idx]);
        }
        if (count > 16) {
            __syncwarp();
            const int c1 = count - 16;
            wmma::store_matrix_sync(wg, acc_g1, 16, wmma::mem_row_major);
            wmma::store_matrix_sync(wu, acc_u1, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < c1 * 16; idx += 32) {
                const int m = idx >> 4;
                const int col = idx & 15;
                inter[static_cast<size_t>(start + 16 + m) * I + static_cast<size_t>(n0 + col)] =
                    qwen4::from_f32<__nv_bfloat16>(qwen4::silu_f32(wg[idx]) * wu[idx]);
            }
        }
    }
#endif
}

__global__ void moe_prefill_down_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const __nv_bfloat16* __restrict__ down,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_count,
    const int* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ down_out,
    int hidden,
    int inner
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    const int tile = blockIdx.x;
    if (tile >= *d_num_tiles) return;

    const int e = tile_expert[tile];
    const int start = tile_start[tile];
    const int count = tile_count[tile];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bn0 = blockIdx.y * 64;
    const int n0 = bn0 + warp * 16;

    __shared__ __align__(16) __nv_bfloat16 s_inter[MOE_BM_WMMA * 32];
    __shared__ __align__(16) __nv_bfloat16 s_wd[64 * 32];
    __shared__ __align__(16) float s_out[4 * 256];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    if (n0 < hidden) {
        wmma::fill_fragment(acc0, 0.0f);
        if (count > 16) {
            wmma::fill_fragment(acc1, 0.0f);
        }
    }

    const size_t H = static_cast<size_t>(hidden);
    const size_t I = static_cast<size_t>(inner);
    const __nv_bfloat16* wd_blk = down + (static_cast<size_t>(e) * H + static_cast<size_t>(bn0)) * I;

    const int load_r = tid >> 2;  // 0..31
    const int load_j8 = tid & 3;  // 0..3

    for (int k0 = 0; k0 < inner; k0 += 32) {
        const int k_len = (inner - k0 < 32) ? (inner - k0) : 32;
        const bool k_valid = (load_j8 << 3) < k_len;

        if (load_r < count && k_valid) {
            reinterpret_cast<uint4*>(s_inter + load_r * 32)[load_j8] =
                __ldg(reinterpret_cast<const uint4*>(inter + static_cast<size_t>(start + load_r) * I + k0) + load_j8);
        } else {
            reinterpret_cast<uint4*>(s_inter + load_r * 32)[load_j8] = make_uint4(0u, 0u, 0u, 0u);
        }

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = load_r + pass * 32;
            const int gn = bn0 + r;
            if (gn < hidden && k_valid) {
                reinterpret_cast<uint4*>(s_wd + r * 32)[load_j8] =
                    moe_ldg_evict_first_u4(reinterpret_cast<const uint4*>(wd_blk + static_cast<size_t>(r) * I + k0) + load_j8);
            } else {
                reinterpret_cast<uint4*>(s_wd + r * 32)[load_j8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (n0 < hidden) {
            const __nv_bfloat16* wd_smem = s_wd + warp * 16 * 32;
            for (int kk = 0; kk < k_len; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_a0;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_b;
                wmma::load_matrix_sync(frag_a0, s_inter + kk, 32);
                wmma::load_matrix_sync(frag_b, wd_smem + kk, 32);
                wmma::mma_sync(acc0, frag_a0, frag_b, acc0);
                if (count > 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_a1;
                    wmma::load_matrix_sync(frag_a1, s_inter + 16 * 32 + kk, 32);
                    wmma::mma_sync(acc1, frag_a1, frag_b, acc1);
                }
            }
        }
        __syncthreads();
    }

    if (n0 < hidden) {
        float* wo = s_out + warp * 256;
        const int c0 = (count < 16) ? count : 16;
        wmma::store_matrix_sync(wo, acc0, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < c0 * 16; idx += 32) {
            const int m = idx >> 4;
            const int col = idx & 15;
            down_out[static_cast<size_t>(start + m) * H + static_cast<size_t>(n0 + col)] =
                qwen4::from_f32<__nv_bfloat16>(wo[idx]);
        }
        if (count > 16) {
            __syncwarp();
            const int c1 = count - 16;
            wmma::store_matrix_sync(wo, acc1, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < c1 * 16; idx += 32) {
                const int m = idx >> 4;
                const int col = idx & 15;
                down_out[static_cast<size_t>(start + 16 + m) * H + static_cast<size_t>(n0 + col)] =
                    qwen4::from_f32<__nv_bfloat16>(wo[idx]);
            }
        }
    }
#endif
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
    QWEN4_CUDA_CHECK_LAST();

    const int active = fuse_shared ? (top_k + 1) : top_k;
    const dim3 gu_grid((inner + 3) / 4, active);
    moe_decode_gate_up_silu_kernel<T><<<gu_grid, 128, 0, stream>>>(
        x, gate_up, fuse_shared ? shared_gate_up : nullptr, top_idx, inter, hidden, inner, top_k
    );
    QWEN4_CUDA_CHECK_LAST();

    const bool use_fast64 = (sizeof(T) == 2) && ((inner & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(inter) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(down) & 15u) == 0u)
        && (!fuse_shared || ((reinterpret_cast<uintptr_t>(shared_down) & 15u) == 0u));
    if (use_fast64) {
        const int dn_grid = (hidden + 1) / 2;
        moe_decode_down_reduce_kernel<T, true><<<dn_grid, 128, 0, stream>>>(
            inter, down, fuse_shared ? shared_down : nullptr, top_idx, top_w, fuse_shared ? shared_w : nullptr,
            out, hidden, inner, top_k, active
        );
    } else {
        const int dn_grid = (hidden + 3) / 4;
        moe_decode_down_reduce_kernel<T, false><<<dn_grid, 128, 0, stream>>>(
            inter, down, fuse_shared ? shared_down : nullptr, top_idx, top_w, fuse_shared ? shared_w : nullptr,
            out, hidden, inner, top_k, active
        );
    }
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
    QWEN4_CUDA_CHECK_LAST();

    const cudaError_t err = cudaMemsetAsync(counts, 0, static_cast<size_t>(num_experts) * sizeof(int), stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    const int total_assigns = tokens * top_k;
    const int assign_blocks = (total_assigns + 255) / 256;
    moe_prefill_histogram_kernel<<<assign_blocks, 256, 0, stream>>>(top_idx, counts, total_assigns);
    QWEN4_CUDA_CHECK_LAST();

    bool aligned_wmma = false;
    if constexpr (sizeof(T) == 2) {
        aligned_wmma = qwen4::device_supports_bf16_wmma()
            && ((hidden & 15) == 0) && ((inner & 15) == 0)
            && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(down) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(inter) & 15u) == 0u);
    }
    const int tile_bm = aligned_wmma ? MOE_BM_WMMA : MOE_BM;

    moe_prefill_build_tiles_kernel<<<1, 256, 0, stream>>>(
        counts, cursors, tile_expert, tile_start, tile_count, d_num_tiles, num_experts, tile_bm
    );
    QWEN4_CUDA_CHECK_LAST();

    moe_prefill_scatter_kernel<<<assign_blocks, 256, 0, stream>>>(
        top_idx, cursors, sorted_tokens, token_slot, total_assigns, top_k
    );
    QWEN4_CUDA_CHECK_LAST();

    bool ran_wmma = false;
    if constexpr (sizeof(T) == 2) {
        if (aligned_wmma) {
            const int wmma_tiles = total_assigns / MOE_BM_WMMA + num_experts;
            const int launch_tiles = (wmma_tiles < max_tiles) ? wmma_tiles : max_tiles;
            const dim3 gu_grid(launch_tiles, (inner + 63) / 64);
            moe_prefill_gate_up_silu_wmma_bf16_kernel<<<gu_grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<const __nv_bfloat16*>(gate_up),
                tile_expert, tile_start, tile_count, d_num_tiles, sorted_tokens,
                reinterpret_cast<__nv_bfloat16*>(inter), hidden, inner
            );
            QWEN4_CUDA_CHECK_LAST();

            const dim3 dn_grid(launch_tiles, (hidden + 63) / 64);
            moe_prefill_down_wmma_bf16_kernel<<<dn_grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(inter),
                reinterpret_cast<const __nv_bfloat16*>(down),
                tile_expert, tile_start, tile_count, d_num_tiles,
                reinterpret_cast<__nv_bfloat16*>(down_out), hidden, inner
            );
            QWEN4_CUDA_CHECK_LAST();
            ran_wmma = true;
        }
    }
    if (!ran_wmma) {
        const dim3 gu_grid(max_tiles, (inner + 3) / 4);
        moe_prefill_gate_up_silu_kernel<T><<<gu_grid, 128, 0, stream>>>(
            x, gate_up, tile_expert, tile_start, tile_count, d_num_tiles, sorted_tokens, inter, hidden, inner
        );
        QWEN4_CUDA_CHECK_LAST();

        const dim3 dn_grid(max_tiles, (hidden + 3) / 4);
        moe_prefill_down_kernel<T><<<dn_grid, 128, 0, stream>>>(
            inter, down, tile_expert, tile_start, tile_count, d_num_tiles, down_out, hidden, inner
        );
        QWEN4_CUDA_CHECK_LAST();
    }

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
