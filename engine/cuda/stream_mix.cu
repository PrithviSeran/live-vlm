#include "common.cuh"

#include <limits.h>
#include <math.h>
#include <stddef.h>

namespace {

__device__ __forceinline__ bool better_argmax(float va, uint32_t ia, float vb, uint32_t ib) {
    if (ia == UINT_MAX) return false;
    if (ib == UINT_MAX) return true;
    const bool na = isnan(va);
    const bool nb = isnan(vb);
    if (na != nb) return !na;
    if (na) return ia < ib;
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void warp_reduce_argmax_u32(float& val, uint32_t& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, val, offset);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, idx, offset);
        if (better_argmax(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ bool block_reduce_argmax_u32(float& val, uint32_t& idx) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    warp_reduce_argmax_u32(val, idx);
    __shared__ float smem_v[32];
    __shared__ uint32_t smem_i[32];
    if (lane == 0) {
        smem_v[warp] = val;
        smem_i[warp] = idx;
    }
    __syncthreads();
    if (warp == 0) {
        val = (lane < nwarps) ? smem_v[lane] : -INFINITY;
        idx = (lane < nwarps) ? smem_i[lane] : UINT_MAX;
        warp_reduce_argmax_u32(val, idx);
        return lane == 0;
    }
    return false;
}

// ---------------------------------------------------------------- StreamMix HC-Norm & Fused add_back + HC-Norm (T >= 1)

// Vectorized grouped RMSNorm for x[tokens, streams, hidden] -> normed[tokens, streams, hidden].
template <typename T>
__global__ void stream_mix_hc_norm_kernel(
    const T* __restrict__ x,
    const float* __restrict__ scale,
    T* __restrict__ out,
    int hidden,
    int streams,
    float eps
) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const size_t H = static_cast<size_t>(hidden);
    const size_t base = (static_cast<size_t>(t) * static_cast<size_t>(streams) + static_cast<size_t>(s)) * H;
    const T* sx = x + base;
    const float* sc = scale + static_cast<size_t>(s) * H;
    T* so = out + base;
    const int tid = threadIdx.x;

    float sum_sq = 0.0f;
    bool vec = false;
    if constexpr (sizeof(T) == 2) {
        if ((hidden & 7) == 0 && qwen4::is_aligned16(sx)) {
            const int n8 = hidden >> 3;
            const uint4* xv = reinterpret_cast<const uint4*>(sx);
            for (int i = tid; i < n8; i += blockDim.x) {
                const uint4 raw = xv[i];
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float2 f = __bfloat1622float2(p2[c]);
                    sum_sq = fmaf(f.x, f.x, sum_sq);
                    sum_sq = fmaf(f.y, f.y, sum_sq);
                }
            }
            vec = true;
        }
    }
    if (!vec) {
        for (int j = tid; j < hidden; j += blockDim.x) {
            const float v = qwen4::to_f32(sx[j]);
            sum_sq = fmaf(v, v, sum_sq);
        }
    }

    const float total = qwen4::block_reduce_sum(sum_sq);
    const float inv = 1.0f / sqrtf(total / static_cast<float>(hidden) + eps);

    bool vec_out = false;
    if constexpr (sizeof(T) == 2) {
        if ((hidden & 7) == 0 && qwen4::is_aligned16(sx) && qwen4::is_aligned16(so) && qwen4::is_aligned16(sc)) {
            const int n8 = hidden >> 3;
            const uint4* xv = reinterpret_cast<const uint4*>(sx);
            uint4* ov = reinterpret_cast<uint4*>(so);
            const float4* sv = reinterpret_cast<const float4*>(sc);
            for (int i = tid; i < n8; i += blockDim.x) {
                const uint4 raw = xv[i];
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float4 s0 = sv[2 * i];
                const float4 s1 = sv[2 * i + 1];
                const float sc_arr[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
                uint4 out_raw;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float2 f = __bfloat1622float2(p2[c]);
                    o2[c] = __float22bfloat162_rn(make_float2(f.x * inv * sc_arr[2 * c], f.y * inv * sc_arr[2 * c + 1]));
                }
                ov[i] = out_raw;
            }
            vec_out = true;
        }
    }
    if (!vec_out) {
        for (int j = tid; j < hidden; j += blockDim.x) {
            so[j] = qwen4::from_f32<T>(qwen4::to_f32(sx[j]) * inv * sc[j]);
        }
    }
}

// Fused add_back + grouped RMSNorm (supports T = 1 and T = V).
// Computes h_new = streams_in + out_in * back_in (written to h_out), and normed_out = rmsnorm(h_new) * norm_scale.
template <typename T>
__global__ void add_back_hc_norm_kernel(
    const T* streams_in,
    const T* __restrict__ out_in,
    const T* __restrict__ back_in,
    const float* __restrict__ norm_scale,
    T* h_out,
    T* __restrict__ normed_out,
    int hidden,
    int streams,
    float eps
) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t H = static_cast<size_t>(hidden);
    const size_t stream_off = (static_cast<size_t>(t) * static_cast<size_t>(streams) + static_cast<size_t>(s)) * H;
    const T* h_in = streams_in + stream_off;
    const T* o_in = out_in + static_cast<size_t>(t) * H;
    const float b = qwen4::to_f32(back_in[static_cast<size_t>(t) * static_cast<size_t>(streams) + static_cast<size_t>(s)]);
    const float* sc = norm_scale + static_cast<size_t>(s) * H;
    T* h_o = h_out + stream_off;
    T* n_o = normed_out + stream_off;

    float sum_sq = 0.0f;
    bool vec = false;
    if constexpr (sizeof(T) == 2) {
        if ((hidden & 7) == 0
            && qwen4::is_aligned16(h_in) && qwen4::is_aligned16(o_in)
            && qwen4::is_aligned16(h_o) && qwen4::is_aligned16(n_o) && qwen4::is_aligned16(sc)) {
            const int n8 = hidden >> 3;
            const uint4* hi8 = reinterpret_cast<const uint4*>(h_in);
            const uint4* oi8 = reinterpret_cast<const uint4*>(o_in);
            uint4* ho8 = reinterpret_cast<uint4*>(h_o);
            uint4* no8 = reinterpret_cast<uint4*>(n_o);
            const float4* sv = reinterpret_cast<const float4*>(sc);

            if (n8 <= blockDim.x) {
                // Single-pass register fast path (exact fit for Qwen4 BF16: hidden=2048, n8=256, blockDim.x=256).
                uint4 h_new_raw = make_uint4(0, 0, 0, 0);
                if (tid < n8) {
                    const uint4 hraw = hi8[tid];
                    const uint4 oraw = oi8[tid];
                    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hraw);
                    const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&oraw);
                    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&h_new_raw);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 hf = __bfloat1622float2(h2[c]);
                        const float2 of = __bfloat1622float2(o2[c]);
                        const __nv_bfloat162 q = __float22bfloat162_rn(make_float2(fmaf(of.x, b, hf.x), fmaf(of.y, b, hf.y)));
                        out2[c] = q;
                        const float2 qf = __bfloat1622float2(q);
                        sum_sq = fmaf(qf.x, qf.x, sum_sq);
                        sum_sq = fmaf(qf.y, qf.y, sum_sq);
                    }
                    ho8[tid] = h_new_raw;
                }
                const float total = qwen4::block_reduce_sum(sum_sq);
                const float inv = 1.0f / sqrtf(total / static_cast<float>(hidden) + eps);
                if (tid < n8) {
                    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&h_new_raw);
                    const float4 s0 = sv[2 * tid];
                    const float4 s1 = sv[2 * tid + 1];
                    const float sc_arr[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
                    uint4 norm_raw;
                    __nv_bfloat162* n2 = reinterpret_cast<__nv_bfloat162*>(&norm_raw);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 f = __bfloat1622float2(p2[c]);
                        n2[c] = __float22bfloat162_rn(make_float2(f.x * inv * sc_arr[2 * c], f.y * inv * sc_arr[2 * c + 1]));
                    }
                    no8[tid] = norm_raw;
                }
            } else {
                for (int i = tid; i < n8; i += blockDim.x) {
                    const uint4 hraw = hi8[i];
                    const uint4 oraw = oi8[i];
                    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hraw);
                    const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&oraw);
                    uint4 h_new_raw;
                    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&h_new_raw);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 hf = __bfloat1622float2(h2[c]);
                        const float2 of = __bfloat1622float2(o2[c]);
                        const __nv_bfloat162 q = __float22bfloat162_rn(make_float2(fmaf(of.x, b, hf.x), fmaf(of.y, b, hf.y)));
                        out2[c] = q;
                        const float2 qf = __bfloat1622float2(q);
                        sum_sq = fmaf(qf.x, qf.x, sum_sq);
                        sum_sq = fmaf(qf.y, qf.y, sum_sq);
                    }
                    ho8[i] = h_new_raw;
                }
                const float total = qwen4::block_reduce_sum(sum_sq);
                const float inv = 1.0f / sqrtf(total / static_cast<float>(hidden) + eps);
                for (int i = tid; i < n8; i += blockDim.x) {
                    const uint4 raw = ho8[i];
                    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float4 s0 = sv[2 * i];
                    const float4 s1 = sv[2 * i + 1];
                    const float sc_arr[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
                    uint4 norm_raw;
                    __nv_bfloat162* n2 = reinterpret_cast<__nv_bfloat162*>(&norm_raw);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 f = __bfloat1622float2(p2[c]);
                        n2[c] = __float22bfloat162_rn(make_float2(f.x * inv * sc_arr[2 * c], f.y * inv * sc_arr[2 * c + 1]));
                    }
                    no8[i] = norm_raw;
                }
            }
            vec = true;
        }
    }
    if (!vec) {
        for (int j = tid; j < hidden; j += blockDim.x) {
            const T hv = qwen4::from_f32<T>(fmaf(qwen4::to_f32(o_in[j]), b, qwen4::to_f32(h_in[j])));
            h_o[j] = hv;
            const float hf = qwen4::to_f32(hv);
            sum_sq = fmaf(hf, hf, sum_sq);
        }
        const float total = qwen4::block_reduce_sum(sum_sq);
        const float inv = 1.0f / sqrtf(total / static_cast<float>(hidden) + eps);
        for (int j = tid; j < hidden; j += blockDim.x) {
            n_o[j] = qwen4::from_f32<T>(qwen4::to_f32(h_o[j]) * inv * sc[j]);
        }
    }
}

// ---------------------------------------------------------------- StreamMix decode (T = 1)

// Step 2 (T = 1): Fused down_and_back GEMV: 2 output rows per block (256 threads), staging normed[wide] in SMEM when <= 32 KB.
template <typename T, bool UseSmem>
__global__ void stream_mix_down_back_1tok_kernel(
    const T* __restrict__ normed,
    const T* __restrict__ down_and_back,
    T* __restrict__ low_out,
    T* __restrict__ back_out,
    int wide,
    int db_rows,
    int lowrank,
    int streams
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;

    const T* src_normed = normed;
    if constexpr (UseSmem) {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        T* s_normed = reinterpret_cast<T*>(smem_raw);
        if constexpr (sizeof(T) == 2) {
            if ((wide & 7) == 0 && qwen4::is_aligned16(normed) && qwen4::is_aligned16(s_normed)) {
                const int n8 = wide >> 3;
                const uint4* n8_in = reinterpret_cast<const uint4*>(normed);
                uint4* n8_s = reinterpret_cast<uint4*>(s_normed);
                for (int i = tid; i < n8; i += blockDim.x) {
                    n8_s[i] = n8_in[i];
                }
            } else {
                for (int j = tid; j < wide; j += blockDim.x) s_normed[j] = normed[j];
            }
        } else {
            for (int j = tid; j < wide; j += blockDim.x) s_normed[j] = normed[j];
        }
        __syncthreads();
        src_normed = s_normed;
    }

    const int row0 = blockIdx.x * 2;
    const int row1 = row0 + 1;
    if (row0 >= db_rows) return;
    const bool has_r1 = (row1 < db_rows);

    const size_t W = static_cast<size_t>(wide);
    const T* w_row0 = down_and_back + static_cast<size_t>(row0) * W;
    const T* w_row1 = has_r1 ? (down_and_back + static_cast<size_t>(row1) * W) : nullptr;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    bool vec = false;
    if constexpr (sizeof(T) == 2) {
        if ((wide & 7) == 0 && qwen4::is_aligned16(src_normed) && qwen4::is_aligned16(w_row0)) {
            const int n8 = wide >> 3;
            const uint4* nv = reinterpret_cast<const uint4*>(src_normed);
            const uint4* w0v = reinterpret_cast<const uint4*>(w_row0);
            if (has_r1) {
                const uint4* w1v = reinterpret_cast<const uint4*>(w_row1);
                #pragma unroll 4
                for (int i = tid; i < n8; i += blockDim.x) {
                    const uint4 nr = nv[i];
                    const uint4 w0r = __ldg(w0v + i);
                    const uint4 w1r = __ldg(w1v + i);
                    const __nv_bfloat162* n2 = reinterpret_cast<const __nv_bfloat162*>(&nr);
                    const __nv_bfloat162* w0_2 = reinterpret_cast<const __nv_bfloat162*>(&w0r);
                    const __nv_bfloat162* w1_2 = reinterpret_cast<const __nv_bfloat162*>(&w1r);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 nf = __bfloat1622float2(n2[c]);
                        const float2 w0f = __bfloat1622float2(w0_2[c]);
                        const float2 w1f = __bfloat1622float2(w1_2[c]);
                        acc0 = fmaf(nf.x, w0f.x, acc0); acc0 = fmaf(nf.y, w0f.y, acc0);
                        acc1 = fmaf(nf.x, w1f.x, acc1); acc1 = fmaf(nf.y, w1f.y, acc1);
                    }
                }
            } else {
                #pragma unroll 4
                for (int i = tid; i < n8; i += blockDim.x) {
                    const uint4 nr = nv[i];
                    const uint4 w0r = __ldg(w0v + i);
                    const __nv_bfloat162* n2 = reinterpret_cast<const __nv_bfloat162*>(&nr);
                    const __nv_bfloat162* w0_2 = reinterpret_cast<const __nv_bfloat162*>(&w0r);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 nf = __bfloat1622float2(n2[c]);
                        const float2 w0f = __bfloat1622float2(w0_2[c]);
                        acc0 = fmaf(nf.x, w0f.x, acc0); acc0 = fmaf(nf.y, w0f.y, acc0);
                    }
                }
            }
            vec = true;
        }
    }
    if (!vec) {
        if (has_r1) {
            for (int j = tid; j < wide; j += blockDim.x) {
                const float nv = qwen4::to_f32(src_normed[j]);
                acc0 = fmaf(nv, qwen4::to_f32(w_row0[j]), acc0);
                acc1 = fmaf(nv, qwen4::to_f32(w_row1[j]), acc1);
            }
        } else {
            for (int j = tid; j < wide; j += blockDim.x) {
                acc0 = fmaf(qwen4::to_f32(src_normed[j]), qwen4::to_f32(w_row0[j]), acc0);
            }
        }
    }

    acc0 = qwen4::warp_reduce_sum(acc0);
    if (has_r1) acc1 = qwen4::warp_reduce_sum(acc1);

    __shared__ float smem0[32];
    __shared__ float smem1[32];
    if (lane == 0) {
        smem0[warp] = acc0;
        if (has_r1) smem1[warp] = acc1;
    }
    __syncthreads();

    if (warp == 0) {
        float t0 = (lane < nwarps) ? smem0[lane] : 0.0f;
        t0 = qwen4::warp_reduce_sum(t0);
        if (lane == 0) {
            const float scaled = t0 / static_cast<float>(streams);
            if (row0 < lowrank) {
                low_out[row0] = qwen4::from_f32<T>(qwen4::silu_f32(scaled));
            } else if (back_out != nullptr) {
                back_out[row0 - lowrank] = qwen4::from_f32<T>(qwen4::sigmoid_f32(scaled) * 2.0f);
            }
        }
        if (has_r1) {
            float t1 = (lane < nwarps) ? smem1[lane] : 0.0f;
            t1 = qwen4::warp_reduce_sum(t1);
            if (lane == 0) {
                const float scaled = t1 / static_cast<float>(streams);
                if (row1 < lowrank) {
                    low_out[row1] = qwen4::from_f32<T>(qwen4::silu_f32(scaled));
                } else if (back_out != nullptr) {
                    back_out[row1 - lowrank] = qwen4::from_f32<T>(qwen4::sigmoid_f32(scaled) * 2.0f);
                }
            }
        }
    }
}

// Step 3 (T = 1): Fused up GEMV + sigmoid * normed + mean across streams -> mixed[hidden].
template <typename T, bool Fast4x8>
__global__ void stream_mix_up_mean_1tok_kernel(
    const T* __restrict__ low,
    const T* __restrict__ up,
    const T* __restrict__ normed,
    T* __restrict__ mixed_out,
    int hidden,
    int lowrank,
    int streams
) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    T* s_low = reinterpret_cast<T*>(smem_raw);
    if constexpr (sizeof(T) == 2) {
        if ((lowrank & 7) == 0 && qwen4::is_aligned16(low) && qwen4::is_aligned16(s_low)) {
            const int n8 = lowrank >> 3;
            const uint4* l8 = reinterpret_cast<const uint4*>(low);
            uint4* s8 = reinterpret_cast<uint4*>(s_low);
            for (int j = threadIdx.x; j < n8; j += blockDim.x) s8[j] = l8[j];
        } else {
            for (int j = threadIdx.x; j < lowrank; j += blockDim.x) s_low[j] = low[j];
        }
    } else {
        for (int j = threadIdx.x; j < lowrank; j += blockDim.x) s_low[j] = low[j];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t H = static_cast<size_t>(hidden);
    const size_t L = static_cast<size_t>(lowrank);

    if constexpr (Fast4x8 && sizeof(T) == 2) {
        // 4 streams x 8 lanes inside 1 warp; 2 output rows per warp (8 rows/block with 128 threads).
        const int d0 = blockIdx.x * 8 + warp * 2;
        const int d1 = d0 + 1;
        if (d0 >= hidden) return;
        const bool has_d1 = (d1 < hidden);

        const int s = lane >> 3;
        const int sl = lane & 7;
        const int n8 = lowrank >> 3;
        const size_t idx0 = static_cast<size_t>(s) * H + static_cast<size_t>(d0);
        const uint4* lv8 = reinterpret_cast<const uint4*>(s_low);
        const uint4* w0v8 = reinterpret_cast<const uint4*>(up + idx0 * L);

        float dot0 = 0.0f;
        float dot1 = 0.0f;
        if (has_d1) {
            const size_t idx1 = idx0 + 1;
            const uint4* w1v8 = reinterpret_cast<const uint4*>(up + idx1 * L);
            #pragma unroll 4
            for (int i = sl; i < n8; i += 8) {
                const uint4 lr = lv8[i];
                const uint4 w0r = __ldg(w0v8 + i);
                const uint4 w1r = __ldg(w1v8 + i);
                const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lr);
                const __nv_bfloat162* w0_2 = reinterpret_cast<const __nv_bfloat162*>(&w0r);
                const __nv_bfloat162* w1_2 = reinterpret_cast<const __nv_bfloat162*>(&w1r);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float2 lf = __bfloat1622float2(l2[c]);
                    const float2 w0f = __bfloat1622float2(w0_2[c]);
                    const float2 w1f = __bfloat1622float2(w1_2[c]);
                    dot0 = fmaf(lf.x, w0f.x, dot0); dot0 = fmaf(lf.y, w0f.y, dot0);
                    dot1 = fmaf(lf.x, w1f.x, dot1); dot1 = fmaf(lf.y, w1f.y, dot1);
                }
            }
        } else {
            #pragma unroll 4
            for (int i = sl; i < n8; i += 8) {
                const uint4 lr = lv8[i];
                const uint4 w0r = __ldg(w0v8 + i);
                const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lr);
                const __nv_bfloat162* w0_2 = reinterpret_cast<const __nv_bfloat162*>(&w0r);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float2 lf = __bfloat1622float2(l2[c]);
                    const float2 w0f = __bfloat1622float2(w0_2[c]);
                    dot0 = fmaf(lf.x, w0f.x, dot0); dot0 = fmaf(lf.y, w0f.y, dot0);
                }
            }
        }

        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            dot0 += __shfl_xor_sync(0xffffffffu, dot0, offset);
            if (has_d1) dot1 += __shfl_xor_sync(0xffffffffu, dot1, offset);
        }

        float term0 = (sl == 0) ? (qwen4::sigmoid_f32(dot0) * qwen4::to_f32(normed[idx0])) : 0.0f;
        term0 += __shfl_xor_sync(0xffffffffu, term0, 8);
        term0 += __shfl_xor_sync(0xffffffffu, term0, 16);
        if (lane == 0) {
            mixed_out[d0] = qwen4::from_f32<T>(term0 * 0.25f);
        }
        if (has_d1) {
            float term1 = (sl == 0) ? (qwen4::sigmoid_f32(dot1) * qwen4::to_f32(normed[idx0 + 1])) : 0.0f;
            term1 += __shfl_xor_sync(0xffffffffu, term1, 8);
            term1 += __shfl_xor_sync(0xffffffffu, term1, 16);
            if (lane == 0) {
                mixed_out[d1] = qwen4::from_f32<T>(term1 * 0.25f);
            }
        }
    } else {
        const int d = blockIdx.x * 4 + warp;
        if (d >= hidden) return;

        float sum_streams = 0.0f;
        for (int s = 0; s < streams; ++s) {
            const size_t idx = static_cast<size_t>(s) * H + static_cast<size_t>(d);
            const T* w_row = up + idx * L;
            float dot = 0.0f;
            bool vec = false;
            if constexpr (sizeof(T) == 2) {
                if ((lowrank & 7) == 0 && qwen4::is_aligned16(s_low) && qwen4::is_aligned16(w_row)) {
                    dot = qwen4::dot_bf16_vec8(s_low, w_row, lowrank >> 3, lane, 32);
                    vec = true;
                }
            }
            if (!vec) {
                for (int j = lane; j < lowrank; j += 32) {
                    dot = fmaf(qwen4::to_f32(s_low[j]), qwen4::to_f32(w_row[j]), dot);
                }
            }
            dot = qwen4::warp_reduce_sum(dot);
            if (lane == 0) {
                sum_streams = fmaf(qwen4::sigmoid_f32(dot), qwen4::to_f32(normed[idx]), sum_streams);
            }
        }

        if (lane == 0) {
            mixed_out[d] = qwen4::from_f32<T>(sum_streams / static_cast<float>(streams));
        }
    }
}

// ---------------------------------------------------------------- StreamMix verify (T = 1..8, weight-reused)

constexpr int SM_VERIFY_MAX_V = 8;

template <typename T>
__global__ void stream_mix_down_back_v_kernel(
    const T* __restrict__ normed,
    const T* __restrict__ down_and_back,
    T* __restrict__ low_out,
    T* __restrict__ back_out,
    int tokens,
    int wide,
    int lowrank,
    int streams
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    const size_t W = static_cast<size_t>(wide);
    const T* w_row = down_and_back + static_cast<size_t>(row) * W;

    float acc[SM_VERIFY_MAX_V];
    #pragma unroll
    for (int t = 0; t < SM_VERIFY_MAX_V; ++t) acc[t] = 0.0f;

    bool vec = false;
    if constexpr (sizeof(T) == 2) {
        if ((wide & 7) == 0 && qwen4::is_aligned16(normed) && qwen4::is_aligned16(w_row)) {
            const int n8 = wide >> 3;
            const uint4* wv8 = reinterpret_cast<const uint4*>(w_row);
            #pragma unroll 4
            for (int i = tid; i < n8; i += blockDim.x) {
                const uint4 wr = __ldg(wv8 + i);
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
                float2 wf[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) wf[c] = __bfloat1622float2(w2[c]);
                for (int t = 0; t < tokens; ++t) {
                    const uint4 nr = reinterpret_cast<const uint4*>(normed + static_cast<size_t>(t) * W)[i];
                    const __nv_bfloat162* n2 = reinterpret_cast<const __nv_bfloat162*>(&nr);
                    float a = acc[t];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 nf = __bfloat1622float2(n2[c]);
                        a = fmaf(nf.x, wf[c].x, a);
                        a = fmaf(nf.y, wf[c].y, a);
                    }
                    acc[t] = a;
                }
            }
            vec = true;
        }
    }
    if (!vec) {
        for (int j = tid; j < wide; j += blockDim.x) {
            const float wv = qwen4::to_f32(w_row[j]);
            for (int t = 0; t < tokens; ++t) {
                acc[t] = fmaf(qwen4::to_f32(normed[static_cast<size_t>(t) * W + static_cast<size_t>(j)]), wv, acc[t]);
            }
        }
    }

    __shared__ float smem[SM_VERIFY_MAX_V][8];
    for (int t = 0; t < tokens; ++t) {
        const float v = qwen4::warp_reduce_sum(acc[t]);
        if (lane == 0) smem[t][warp] = v;
    }
    __syncthreads();

    if (warp == 0) {
        const float inv_s = 1.0f / static_cast<float>(streams);
        for (int t = 0; t < tokens; ++t) {
            float total = (lane < nwarps) ? smem[t][lane] : 0.0f;
            total = qwen4::warp_reduce_sum(total);
            if (lane == 0) {
                const float scaled = total * inv_s;
                if (row < lowrank) {
                    low_out[static_cast<size_t>(t) * static_cast<size_t>(lowrank) + static_cast<size_t>(row)] =
                        qwen4::from_f32<T>(qwen4::silu_f32(scaled));
                } else if (back_out != nullptr) {
                    back_out[static_cast<size_t>(t) * static_cast<size_t>(streams) + static_cast<size_t>(row - lowrank)] =
                        qwen4::from_f32<T>(qwen4::sigmoid_f32(scaled) * 2.0f);
                }
            }
        }
    }
}

template <typename T, bool Fast4x8>
__global__ void stream_mix_up_mean_v_kernel(
    const T* __restrict__ low,
    const T* __restrict__ up,
    const T* __restrict__ normed,
    T* __restrict__ mixed_out,
    int tokens,
    int hidden,
    int lowrank,
    int streams
) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    T* s_low = reinterpret_cast<T*>(smem_raw);
    const int total_low = tokens * lowrank;
    if constexpr (sizeof(T) == 2) {
        if ((total_low & 7) == 0 && qwen4::is_aligned16(low) && qwen4::is_aligned16(s_low)) {
            const int n8 = total_low >> 3;
            const uint4* l8 = reinterpret_cast<const uint4*>(low);
            uint4* s8 = reinterpret_cast<uint4*>(s_low);
            for (int j = threadIdx.x; j < n8; j += blockDim.x) s8[j] = l8[j];
        } else {
            for (int j = threadIdx.x; j < total_low; j += blockDim.x) s_low[j] = low[j];
        }
    } else {
        for (int j = threadIdx.x; j < total_low; j += blockDim.x) s_low[j] = low[j];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 4 + warp;
    if (d >= hidden) return;

    const size_t H = static_cast<size_t>(hidden);
    const size_t L = static_cast<size_t>(lowrank);

    if constexpr (Fast4x8 && sizeof(T) == 2) {
        const int s = lane >> 3;
        const int sl = lane & 7;
        const int n8 = lowrank >> 3;
        const uint4* wv8 = reinterpret_cast<const uint4*>(up + (static_cast<size_t>(s) * H + static_cast<size_t>(d)) * L);
        const uint4* sl8 = reinterpret_cast<const uint4*>(s_low);

        float dot[SM_VERIFY_MAX_V];
        #pragma unroll
        for (int t = 0; t < SM_VERIFY_MAX_V; ++t) dot[t] = 0.0f;

        #pragma unroll 4
        for (int i = sl; i < n8; i += 8) {
            const uint4 wr = __ldg(wv8 + i);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
            float2 wf[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) wf[c] = __bfloat1622float2(w2[c]);
            for (int t = 0; t < tokens; ++t) {
                const uint4 lr = sl8[t * n8 + i];
                const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lr);
                float a = dot[t];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float2 lf = __bfloat1622float2(l2[c]);
                    a = fmaf(lf.x, wf[c].x, a);
                    a = fmaf(lf.y, wf[c].y, a);
                }
                dot[t] = a;
            }
        }

        for (int t = 0; t < tokens; ++t) {
            float dt = dot[t];
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                dt += __shfl_xor_sync(0xffffffffu, dt, offset);
            }
            const size_t n_idx = (static_cast<size_t>(t) * 4u + static_cast<size_t>(s)) * H + static_cast<size_t>(d);
            float term = (sl == 0) ? (qwen4::sigmoid_f32(dt) * qwen4::to_f32(normed[n_idx])) : 0.0f;
            term += __shfl_xor_sync(0xffffffffu, term, 8);
            term += __shfl_xor_sync(0xffffffffu, term, 16);
            if (lane == 0) {
                mixed_out[static_cast<size_t>(t) * H + static_cast<size_t>(d)] = qwen4::from_f32<T>(term * 0.25f);
            }
        }
    } else {
        float sum_streams[SM_VERIFY_MAX_V];
        #pragma unroll
        for (int t = 0; t < SM_VERIFY_MAX_V; ++t) sum_streams[t] = 0.0f;

        for (int s = 0; s < streams; ++s) {
            const T* w_row = up + (static_cast<size_t>(s) * H + static_cast<size_t>(d)) * L;
            float dot[SM_VERIFY_MAX_V];
            #pragma unroll
            for (int t = 0; t < SM_VERIFY_MAX_V; ++t) dot[t] = 0.0f;

            bool vec = false;
            if constexpr (sizeof(T) == 2) {
                if ((lowrank & 7) == 0 && qwen4::is_aligned16(s_low) && qwen4::is_aligned16(w_row)) {
                    const int n8 = lowrank >> 3;
                    const uint4* wv8 = reinterpret_cast<const uint4*>(w_row);
                    const uint4* sl8 = reinterpret_cast<const uint4*>(s_low);
                    for (int i = lane; i < n8; i += 32) {
                        const uint4 wr = __ldg(wv8 + i);
                        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
                        float2 wf[4];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) wf[c] = __bfloat1622float2(w2[c]);
                        for (int t = 0; t < tokens; ++t) {
                            const uint4 lr = sl8[t * n8 + i];
                            const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lr);
                            float a = dot[t];
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const float2 lf = __bfloat1622float2(l2[c]);
                                a = fmaf(lf.x, wf[c].x, a);
                                a = fmaf(lf.y, wf[c].y, a);
                            }
                            dot[t] = a;
                        }
                    }
                    vec = true;
                }
            }
            if (!vec) {
                for (int j = lane; j < lowrank; j += 32) {
                    const float wv = qwen4::to_f32(w_row[j]);
                    for (int t = 0; t < tokens; ++t) {
                        dot[t] = fmaf(qwen4::to_f32(s_low[static_cast<size_t>(t) * L + static_cast<size_t>(j)]), wv, dot[t]);
                    }
                }
            }
            for (int t = 0; t < tokens; ++t) {
                const float dt = qwen4::warp_reduce_sum(dot[t]);
                if (lane == 0) {
                    const size_t n_idx = (static_cast<size_t>(t) * static_cast<size_t>(streams) + static_cast<size_t>(s)) * H + static_cast<size_t>(d);
                    sum_streams[t] = fmaf(qwen4::sigmoid_f32(dt), qwen4::to_f32(normed[n_idx]), sum_streams[t]);
                }
            }
        }
        if (lane == 0) {
            const float inv_s = 1.0f / static_cast<float>(streams);
            for (int t = 0; t < tokens; ++t) {
                mixed_out[static_cast<size_t>(t) * H + static_cast<size_t>(d)] = qwen4::from_f32<T>(sum_streams[t] * inv_s);
            }
        }
    }
}

// ---------------------------------------------------------------- StreamMix prefill (T > 1) epilogues

template <typename T>
__global__ void stream_mix_split_act_kernel(
    const T* __restrict__ db,
    T* __restrict__ low_out,
    T* __restrict__ back_out,
    int tokens,
    int lowrank,
    int streams
) {
    const int t = blockIdx.x;
    if (t >= tokens) return;
    const int cols = lowrank + (back_out != nullptr ? streams : 0);
    const T* row = db + static_cast<size_t>(t) * static_cast<size_t>(cols);
    const float inv_s = 1.0f / static_cast<float>(streams);

    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        const float scaled = qwen4::to_f32(row[j]) * inv_s;
        if (j < lowrank) {
            low_out[static_cast<size_t>(t) * static_cast<size_t>(lowrank) + static_cast<size_t>(j)] =
                qwen4::from_f32<T>(qwen4::silu_f32(scaled));
        } else {
            back_out[static_cast<size_t>(t) * static_cast<size_t>(streams) + static_cast<size_t>(j - lowrank)] =
                qwen4::from_f32<T>(qwen4::sigmoid_f32(scaled) * 2.0f);
        }
    }
}

template <typename T>
__global__ void stream_mix_sigmoid_mean_kernel(
    const T* __restrict__ up_out,
    const T* __restrict__ normed,
    T* __restrict__ mixed_out,
    int hidden,
    int streams
) {
    const int t = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= hidden) return;

    const size_t H = static_cast<size_t>(hidden);
    const size_t base = static_cast<size_t>(t) * static_cast<size_t>(streams) * H + static_cast<size_t>(d);
    float sum = 0.0f;
    for (int s = 0; s < streams; ++s) {
        const size_t idx = base + static_cast<size_t>(s) * H;
        sum = fmaf(qwen4::sigmoid_f32(qwen4::to_f32(up_out[idx])), qwen4::to_f32(normed[idx]), sum);
    }
    mixed_out[static_cast<size_t>(t) * H + static_cast<size_t>(d)] =
        qwen4::from_f32<T>(sum / static_cast<float>(streams));
}

// ---------------------------------------------------------------- add_back (all T >= 1)

template <typename T>
__global__ void add_back_kernel(
    const T* streams_in,
    const T* __restrict__ out_in,
    const T* __restrict__ back_in,
    T* dst,
    int hidden,
    int streams
) {
    const int t = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= hidden) return;

    const size_t H = static_cast<size_t>(hidden);
    const size_t S = static_cast<size_t>(streams);
    const float o = qwen4::to_f32(out_in[static_cast<size_t>(t) * H + static_cast<size_t>(d)]);
    const T* b_row = back_in + static_cast<size_t>(t) * S;
    const size_t base = static_cast<size_t>(t) * S * H + static_cast<size_t>(d);

    for (int s = 0; s < streams; ++s) {
        const size_t idx = base + static_cast<size_t>(s) * H;
        const float b = qwen4::to_f32(b_row[s]);
        dst[idx] = qwen4::from_f32<T>(fmaf(o, b, qwen4::to_f32(streams_in[idx])));
    }
}

// ---------------------------------------------------------------- deterministic 2-stage GPU argmax

template <typename T>
__global__ void argmax_stage1_kernel(
    const T* __restrict__ data,
    float* __restrict__ block_vals,
    uint32_t* __restrict__ block_idxs,
    size_t n
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    float best_v = -INFINITY;
    uint32_t best_i = UINT_MAX;
    for (size_t i = tid; i < n; i += stride) {
        const float v = qwen4::to_f32(data[i]);
        const uint32_t idx = static_cast<uint32_t>(i);
        if (better_argmax(v, idx, best_v, best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    if (block_reduce_argmax_u32(best_v, best_i)) {
        block_vals[blockIdx.x] = best_v;
        block_idxs[blockIdx.x] = best_i;
    }
}

__global__ void argmax_stage2_kernel(
    const float* __restrict__ block_vals,
    const uint32_t* __restrict__ block_idxs,
    uint32_t* __restrict__ out_idx,
    int num_blocks
) {
    const int tid = threadIdx.x;
    float best_v = (tid < num_blocks) ? block_vals[tid] : -INFINITY;
    uint32_t best_i = (tid < num_blocks) ? block_idxs[tid] : UINT_MAX;
    if (block_reduce_argmax_u32(best_v, best_i)) {
        out_idx[0] = (best_i == UINT_MAX) ? 0u : best_i;
    }
}

// ---------------------------------------------------------------- launch helpers

template <typename T>
int launch_stream_mix_decode_impl(
    const T* x, const float* norm_scale, const T* down_and_back, const T* up,
    T* scratch_normed, T* scratch_low, T* mixed_out, T* back_out,
    int hidden, int lowrank, int streams, float eps, bool skip_norm, cudaStream_t stream
) {
    const int wide = streams * hidden;
    if (!skip_norm) {
        stream_mix_hc_norm_kernel<T><<<dim3(streams, 1), qwen4::pick_threads(hidden), 0, stream>>>(
            x, norm_scale, scratch_normed, hidden, streams, eps
        );
        QWEN4_CUDA_CHECK_LAST();
    }

    const int db_rows = lowrank + (back_out != nullptr ? streams : 0);
    const int db_blocks = (db_rows + 1) / 2;
    const size_t db_smem = static_cast<size_t>(wide) * sizeof(T);
    if (db_smem <= 32u * 1024u) {
        stream_mix_down_back_1tok_kernel<T, true><<<db_blocks, 256, db_smem, stream>>>(
            scratch_normed, down_and_back, scratch_low, back_out, wide, db_rows, lowrank, streams
        );
    } else {
        stream_mix_down_back_1tok_kernel<T, false><<<db_blocks, 256, 0, stream>>>(
            scratch_normed, down_and_back, scratch_low, back_out, wide, db_rows, lowrank, streams
        );
    }
    QWEN4_CUDA_CHECK_LAST();

    const size_t up_smem = static_cast<size_t>(lowrank) * sizeof(T);
    const bool fast4x8 = (sizeof(T) == 2) && (streams == 4) && ((lowrank & 63) == 0)
        && ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u);
    if (fast4x8) {
        stream_mix_up_mean_1tok_kernel<T, true><<<(hidden + 7) / 8, 128, up_smem, stream>>>(
            scratch_low, up, scratch_normed, mixed_out, hidden, lowrank, streams
        );
    } else {
        stream_mix_up_mean_1tok_kernel<T, false><<<(hidden + 3) / 4, 128, up_smem, stream>>>(
            scratch_low, up, scratch_normed, mixed_out, hidden, lowrank, streams
        );
    }
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_stream_mix_verify_v(
    const T* x, const float* norm_scale, const T* down_and_back, const T* up,
    T* scratch_normed, T* scratch_low, T* mixed_out, T* back_out,
    int tokens, int hidden, int lowrank, int streams, float eps, int skip_norm, cudaStream_t stream
) {
    if (tokens <= 0 || tokens > SM_VERIFY_MAX_V) return static_cast<int>(cudaErrorInvalidValue);
    if (tokens == 1) {
        return launch_stream_mix_decode_impl<T>(
            x, norm_scale, down_and_back, up, scratch_normed, scratch_low, mixed_out, back_out,
            hidden, lowrank, streams, eps, skip_norm != 0, stream
        );
    }

    const int wide = streams * hidden;
    if (!skip_norm) {
        stream_mix_hc_norm_kernel<T><<<dim3(streams, tokens), qwen4::pick_threads(hidden), 0, stream>>>(
            x, norm_scale, scratch_normed, hidden, streams, eps
        );
        QWEN4_CUDA_CHECK_LAST();
    }

    const int db_rows = lowrank + (back_out != nullptr ? streams : 0);
    stream_mix_down_back_v_kernel<T><<<db_rows, 256, 0, stream>>>(
        scratch_normed, down_and_back, scratch_low, back_out, tokens, wide, lowrank, streams
    );
    QWEN4_CUDA_CHECK_LAST();

    const size_t up_smem = static_cast<size_t>(tokens) * static_cast<size_t>(lowrank) * sizeof(T);
    if (up_smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
    const bool fast4x8 = (sizeof(T) == 2) && (streams == 4) && ((lowrank & 63) == 0)
        && ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u);
    if (fast4x8) {
        stream_mix_up_mean_v_kernel<T, true><<<(hidden + 3) / 4, 128, up_smem, stream>>>(
            scratch_low, up, scratch_normed, mixed_out, tokens, hidden, lowrank, streams
        );
    } else {
        stream_mix_up_mean_v_kernel<T, false><<<(hidden + 3) / 4, 128, up_smem, stream>>>(
            scratch_low, up, scratch_normed, mixed_out, tokens, hidden, lowrank, streams
        );
    }
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_add_back_hc_norm(
    const T* streams_in, const T* out_in, const T* back_in, const float* norm_scale,
    T* h_out, T* normed_out, int tokens, int hidden, int streams, float eps, cudaStream_t stream
) {
    if (tokens <= 0 || hidden <= 0) return static_cast<int>(cudaSuccess);
    add_back_hc_norm_kernel<T><<<dim3(streams, tokens), qwen4::pick_threads(hidden), 0, stream>>>(
        streams_in, out_in, back_in, norm_scale, h_out, normed_out, hidden, streams, eps
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_stream_mix_split_act(const T* db, T* low_out, T* back_out, int tokens, int lowrank, int streams, cudaStream_t stream) {
    if (tokens <= 0) return static_cast<int>(cudaSuccess);
    stream_mix_split_act_kernel<T><<<tokens, 256, 0, stream>>>(db, low_out, back_out, tokens, lowrank, streams);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_stream_mix_sigmoid_mean(const T* up_out, const T* normed, T* mixed_out, int tokens, int hidden, int streams, cudaStream_t stream) {
    if (tokens <= 0 || hidden <= 0) return static_cast<int>(cudaSuccess);
    stream_mix_sigmoid_mean_kernel<T><<<dim3(tokens, (hidden + 255) / 256), 256, 0, stream>>>(up_out, normed, mixed_out, hidden, streams);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_add_back(const T* streams_in, const T* out_in, const T* back_in, T* dst, int tokens, int hidden, int streams, cudaStream_t stream) {
    if (tokens <= 0 || hidden <= 0) return static_cast<int>(cudaSuccess);
    add_back_kernel<T><<<dim3(tokens, (hidden + 255) / 256), 256, 0, stream>>>(streams_in, out_in, back_in, dst, hidden, streams);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_argmax(const T* data, float* block_vals, uint32_t* block_idxs, uint32_t* out_idx, size_t n, cudaStream_t stream) {
    if (n == 0) return static_cast<int>(cudaErrorInvalidValue);
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads < 256 ? (n + threads - 1) / threads : 256);
    argmax_stage1_kernel<T><<<blocks, threads, 0, stream>>>(data, block_vals, block_idxs, n);
    QWEN4_CUDA_CHECK_LAST();
    argmax_stage2_kernel<<<1, 256, 0, stream>>>(block_vals, block_idxs, out_idx, blocks);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

int qwen4_stream_mix_decode_f32(
    const float* x, const float* norm_scale, const float* down_and_back, const float* up,
    float* scratch_normed, float* scratch_low, float* mixed_out, float* back_out,
    int hidden, int lowrank, int streams, float eps, cudaStream_t stream
) {
    return launch_stream_mix_decode_impl<float>(x, norm_scale, down_and_back, up, scratch_normed, scratch_low, mixed_out, back_out, hidden, lowrank, streams, eps, false, stream);
}

int qwen4_stream_mix_decode_bf16(
    const __nv_bfloat16* x, const float* norm_scale, const __nv_bfloat16* down_and_back, const __nv_bfloat16* up,
    __nv_bfloat16* scratch_normed, __nv_bfloat16* scratch_low, __nv_bfloat16* mixed_out, __nv_bfloat16* back_out,
    int hidden, int lowrank, int streams, float eps, cudaStream_t stream
) {
    return launch_stream_mix_decode_impl<__nv_bfloat16>(x, norm_scale, down_and_back, up, scratch_normed, scratch_low, mixed_out, back_out, hidden, lowrank, streams, eps, false, stream);
}

int qwen4_stream_mix_decode_prenormed_f32(
    const float* down_and_back, const float* up,
    float* normed_in, float* scratch_low, float* mixed_out, float* back_out,
    int hidden, int lowrank, int streams, cudaStream_t stream
) {
    return launch_stream_mix_decode_impl<float>(nullptr, nullptr, down_and_back, up, normed_in, scratch_low, mixed_out, back_out, hidden, lowrank, streams, 0.0f, true, stream);
}

int qwen4_stream_mix_decode_prenormed_bf16(
    const __nv_bfloat16* down_and_back, const __nv_bfloat16* up,
    __nv_bfloat16* normed_in, __nv_bfloat16* scratch_low, __nv_bfloat16* mixed_out, __nv_bfloat16* back_out,
    int hidden, int lowrank, int streams, cudaStream_t stream
) {
    return launch_stream_mix_decode_impl<__nv_bfloat16>(nullptr, nullptr, down_and_back, up, normed_in, scratch_low, mixed_out, back_out, hidden, lowrank, streams, 0.0f, true, stream);
}

int qwen4_stream_mix_verify_v_f32(
    const float* x, const float* norm_scale, const float* down_and_back, const float* up,
    float* scratch_normed, float* scratch_low, float* mixed_out, float* back_out,
    int tokens, int hidden, int lowrank, int streams, float eps, int skip_norm, cudaStream_t stream
) {
    return launch_stream_mix_verify_v<float>(
        x, norm_scale, down_and_back, up, scratch_normed, scratch_low, mixed_out, back_out,
        tokens, hidden, lowrank, streams, eps, skip_norm, stream
    );
}

int qwen4_stream_mix_verify_v_bf16(
    const __nv_bfloat16* x, const float* norm_scale, const __nv_bfloat16* down_and_back, const __nv_bfloat16* up,
    __nv_bfloat16* scratch_normed, __nv_bfloat16* scratch_low, __nv_bfloat16* mixed_out, __nv_bfloat16* back_out,
    int tokens, int hidden, int lowrank, int streams, float eps, int skip_norm, cudaStream_t stream
) {
    return launch_stream_mix_verify_v<__nv_bfloat16>(
        x, norm_scale, down_and_back, up, scratch_normed, scratch_low, mixed_out, back_out,
        tokens, hidden, lowrank, streams, eps, skip_norm, stream
    );
}

int qwen4_add_back_hc_norm_f32(
    const float* streams_in, const float* out_in, const float* back_in, const float* norm_scale,
    float* h_out, float* normed_out, int tokens, int hidden, int streams, float eps, cudaStream_t stream
) {
    return launch_add_back_hc_norm<float>(streams_in, out_in, back_in, norm_scale, h_out, normed_out, tokens, hidden, streams, eps, stream);
}

int qwen4_add_back_hc_norm_bf16(
    const __nv_bfloat16* streams_in, const __nv_bfloat16* out_in, const __nv_bfloat16* back_in, const float* norm_scale,
    __nv_bfloat16* h_out, __nv_bfloat16* normed_out, int tokens, int hidden, int streams, float eps, cudaStream_t stream
) {
    return launch_add_back_hc_norm<__nv_bfloat16>(streams_in, out_in, back_in, norm_scale, h_out, normed_out, tokens, hidden, streams, eps, stream);
}

int qwen4_stream_mix_split_act_f32(const float* db, float* low_out, float* back_out, int tokens, int lowrank, int streams, cudaStream_t stream) {
    return launch_stream_mix_split_act<float>(db, low_out, back_out, tokens, lowrank, streams, stream);
}

int qwen4_stream_mix_split_act_bf16(const __nv_bfloat16* db, __nv_bfloat16* low_out, __nv_bfloat16* back_out, int tokens, int lowrank, int streams, cudaStream_t stream) {
    return launch_stream_mix_split_act<__nv_bfloat16>(db, low_out, back_out, tokens, lowrank, streams, stream);
}

int qwen4_stream_mix_sigmoid_mean_f32(const float* up_out, const float* normed, float* mixed_out, int tokens, int hidden, int streams, cudaStream_t stream) {
    return launch_stream_mix_sigmoid_mean<float>(up_out, normed, mixed_out, tokens, hidden, streams, stream);
}

int qwen4_stream_mix_sigmoid_mean_bf16(const __nv_bfloat16* up_out, const __nv_bfloat16* normed, __nv_bfloat16* mixed_out, int tokens, int hidden, int streams, cudaStream_t stream) {
    return launch_stream_mix_sigmoid_mean<__nv_bfloat16>(up_out, normed, mixed_out, tokens, hidden, streams, stream);
}

int qwen4_add_back_f32(const float* streams_in, const float* out_in, const float* back_in, float* dst, int tokens, int hidden, int streams, cudaStream_t stream) {
    return launch_add_back<float>(streams_in, out_in, back_in, dst, tokens, hidden, streams, stream);
}

int qwen4_add_back_bf16(const __nv_bfloat16* streams_in, const __nv_bfloat16* out_in, const __nv_bfloat16* back_in, __nv_bfloat16* dst, int tokens, int hidden, int streams, cudaStream_t stream) {
    return launch_add_back<__nv_bfloat16>(streams_in, out_in, back_in, dst, tokens, hidden, streams, stream);
}

int qwen4_argmax_f32(const float* data, float* block_vals, uint32_t* block_idxs, uint32_t* out_idx, size_t n, cudaStream_t stream) {
    return launch_argmax<float>(data, block_vals, block_idxs, out_idx, n, stream);
}

int qwen4_argmax_bf16(const __nv_bfloat16* data, float* block_vals, uint32_t* block_idxs, uint32_t* out_idx, size_t n, cudaStream_t stream) {
    return launch_argmax<__nv_bfloat16>(data, block_vals, block_idxs, out_idx, n, stream);
}

}  // extern "C"
