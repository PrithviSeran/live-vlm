#include "common.cuh"

#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int GEMV_MAX_M = 8;

// Streaming L1/L2 evict-first 128-bit weight load (`LDG.E.EF.128` on Hopper) to avoid
// polluting L2 with single-use weight matrices while keeping activations L1/L2-resident.
__device__ __forceinline__ uint4 ldg_evict_first_u4(const uint4* ptr) {
    return __ldcs(ptr);
}

// High-occupancy Split-K multi-warp BF16 GEMV for M = 1, N <= 2048 (`out_w`, `router_sg`).
// Each block computes 1 output row with `WarpsPerRow` warps splitting `K`, strictly deterministic
// FP32 accumulation (zero atomics, zero dynamic SMEM, STACK:0).
template <int WarpsPerRow>
__global__ void gemv_bf16_m1_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k
) {
    const int row = blockIdx.x;
    if (row >= n) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n8 = k >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    const uint4* w8 = reinterpret_cast<const uint4*>(w) + static_cast<size_t>(row) * static_cast<size_t>(n8);

    float acc = 0.0f;
    #pragma unroll 4
    for (int i = tid; i < n8; i += WarpsPerRow * 32) {
        const uint4 xr = __ldg(x8 + i);
        const uint4 wr = ldg_evict_first_u4(w8 + i);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float2 xf = __bfloat1622float2(x2[c]);
            const float2 wf = __bfloat1622float2(w2[c]);
            acc = fmaf(xf.x, wf.x, acc);
            acc = fmaf(xf.y, wf.y, acc);
        }
    }

    acc = qwen4::warp_reduce_sum(acc);
    __shared__ float s_red[WarpsPerRow];
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int wp = 0; wp < WarpsPerRow; ++wp) {
            total += s_red[wp];
        }
        y[row] = __float2bfloat16(total);
    }
}

// High-bandwidth Hopper/Ada BF16 multi-row warp GEMV for native [N, K] row-major weights:
//   y[M, N] = x[M, K] @ w[N, K]^T
// Strict IEEE FP32 accumulation (fmaf), BF16 output rounding, zero atomics.
template <int MConst, int WarpsPerBlock, int RowsPerWarp, bool UseSmem>
__global__ void gemv_bf16_nk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k
) {
    constexpr int MAX_M = (MConst > 0) ? MConst : GEMV_MAX_M;
    const int mt = (MConst > 0) ? MConst : m;
    const int n8 = k >> 3;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* sx8 = reinterpret_cast<const uint4*>(x);
    if constexpr (UseSmem) {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        uint4* s8 = reinterpret_cast<uint4*>(smem_raw);
        const int total8 = mt * n8;
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        for (int i = tid; i < total8; i += blockDim.x) {
            s8[i] = x8[i];
        }
        __syncthreads();
        sx8 = s8;
    }

    const size_t N = static_cast<size_t>(n);
    const size_t K8 = static_cast<size_t>(n8);
    const uint4* w8 = reinterpret_cast<const uint4*>(w);

    if constexpr (RowsPerWarp == 2) {
        const int row0 = (blockIdx.x * WarpsPerBlock + warp) * 2;
        const int row1 = row0 + 1;
        if (row0 >= n) return;
        const bool has_r1 = (row1 < n);
        const uint4* w0 = w8 + static_cast<size_t>(row0) * K8;
        const uint4* w1 = has_r1 ? (w8 + static_cast<size_t>(row1) * K8) : nullptr;

        if constexpr (MConst == 1) {
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            if (has_r1) {
                #pragma unroll 4
                for (int i = lane; i < n8; i += 32) {
                    const uint4 xr = sx8[i];
                    const uint4 w0r = ldg_evict_first_u4(w0 + i);
                    const uint4 w1r = ldg_evict_first_u4(w1 + i);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
                    const __nv_bfloat162* w0_2 = reinterpret_cast<const __nv_bfloat162*>(&w0r);
                    const __nv_bfloat162* w1_2 = reinterpret_cast<const __nv_bfloat162*>(&w1r);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 xf = __bfloat1622float2(x2[c]);
                        const float2 w0f = __bfloat1622float2(w0_2[c]);
                        const float2 w1f = __bfloat1622float2(w1_2[c]);
                        acc0 = fmaf(xf.x, w0f.x, acc0); acc0 = fmaf(xf.y, w0f.y, acc0);
                        acc1 = fmaf(xf.x, w1f.x, acc1); acc1 = fmaf(xf.y, w1f.y, acc1);
                    }
                }
            } else {
                #pragma unroll 4
                for (int i = lane; i < n8; i += 32) {
                    const uint4 xr = sx8[i];
                    const uint4 w0r = ldg_evict_first_u4(w0 + i);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
                    const __nv_bfloat162* w0_2 = reinterpret_cast<const __nv_bfloat162*>(&w0r);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 xf = __bfloat1622float2(x2[c]);
                        const float2 w0f = __bfloat1622float2(w0_2[c]);
                        acc0 = fmaf(xf.x, w0f.x, acc0); acc0 = fmaf(xf.y, w0f.y, acc0);
                    }
                }
            }
            acc0 = qwen4::warp_reduce_sum(acc0);
            if (lane == 0) y[row0] = __float2bfloat16(acc0);
            if (has_r1) {
                acc1 = qwen4::warp_reduce_sum(acc1);
                if (lane == 0) y[row1] = __float2bfloat16(acc1);
            }
        } else {
            float acc0[MAX_M];
            float acc1[MAX_M];
            #pragma unroll
            for (int t = 0; t < MAX_M; ++t) {
                acc0[t] = 0.0f;
                acc1[t] = 0.0f;
            }

            if (has_r1) {
                #pragma unroll 2
                for (int i = lane; i < n8; i += 32) {
                    const uint4 w0r = ldg_evict_first_u4(w0 + i);
                    const uint4 w1r = ldg_evict_first_u4(w1 + i);
                    const __nv_bfloat162* w0_2 = reinterpret_cast<const __nv_bfloat162*>(&w0r);
                    const __nv_bfloat162* w1_2 = reinterpret_cast<const __nv_bfloat162*>(&w1r);
                    float2 w0f[4], w1f[4];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        w0f[c] = __bfloat1622float2(w0_2[c]);
                        w1f[c] = __bfloat1622float2(w1_2[c]);
                    }
                    #pragma unroll
                    for (int t = 0; t < mt; ++t) {
                        const uint4 xr = sx8[static_cast<size_t>(t) * K8 + i];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
                        float a0 = acc0[t];
                        float a1 = acc1[t];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float2 xf = __bfloat1622float2(x2[c]);
                            a0 = fmaf(xf.x, w0f[c].x, a0); a0 = fmaf(xf.y, w0f[c].y, a0);
                            a1 = fmaf(xf.x, w1f[c].x, a1); a1 = fmaf(xf.y, w1f[c].y, a1);
                        }
                        acc0[t] = a0;
                        acc1[t] = a1;
                    }
                }
            } else {
                #pragma unroll 2
                for (int i = lane; i < n8; i += 32) {
                    const uint4 w0r = ldg_evict_first_u4(w0 + i);
                    const __nv_bfloat162* w0_2 = reinterpret_cast<const __nv_bfloat162*>(&w0r);
                    float2 w0f[4];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) w0f[c] = __bfloat1622float2(w0_2[c]);
                    #pragma unroll
                    for (int t = 0; t < mt; ++t) {
                        const uint4 xr = sx8[static_cast<size_t>(t) * K8 + i];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
                        float a0 = acc0[t];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float2 xf = __bfloat1622float2(x2[c]);
                            a0 = fmaf(xf.x, w0f[c].x, a0); a0 = fmaf(xf.y, w0f[c].y, a0);
                        }
                        acc0[t] = a0;
                    }
                }
            }

            #pragma unroll
            for (int t = 0; t < mt; ++t) {
                const float s0 = qwen4::warp_reduce_sum(acc0[t]);
                if (lane == 0) y[static_cast<size_t>(t) * N + static_cast<size_t>(row0)] = __float2bfloat16(s0);
                if (has_r1) {
                    const float s1 = qwen4::warp_reduce_sum(acc1[t]);
                    if (lane == 0) y[static_cast<size_t>(t) * N + static_cast<size_t>(row1)] = __float2bfloat16(s1);
                }
            }
        }
    } else {
        const int row = blockIdx.x * WarpsPerBlock + warp;
        if (row >= n) return;
        const uint4* w0 = w8 + static_cast<size_t>(row) * K8;

        if constexpr (MConst == 1) {
            float acc0 = 0.0f;
            #pragma unroll 4
            for (int i = lane; i < n8; i += 32) {
                const uint4 xr = sx8[i];
                const uint4 w0r = ldg_evict_first_u4(w0 + i);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
                const __nv_bfloat162* w0_2 = reinterpret_cast<const __nv_bfloat162*>(&w0r);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float2 xf = __bfloat1622float2(x2[c]);
                    const float2 w0f = __bfloat1622float2(w0_2[c]);
                    acc0 = fmaf(xf.x, w0f.x, acc0); acc0 = fmaf(xf.y, w0f.y, acc0);
                }
            }
            acc0 = qwen4::warp_reduce_sum(acc0);
            if (lane == 0) y[row] = __float2bfloat16(acc0);
        } else {
            float acc0[MAX_M];
            #pragma unroll
            for (int t = 0; t < MAX_M; ++t) acc0[t] = 0.0f;

            #pragma unroll 4
            for (int i = lane; i < n8; i += 32) {
                const uint4 w0r = ldg_evict_first_u4(w0 + i);
                const __nv_bfloat162* w0_2 = reinterpret_cast<const __nv_bfloat162*>(&w0r);
                float2 w0f[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) w0f[c] = __bfloat1622float2(w0_2[c]);
                #pragma unroll
                for (int t = 0; t < mt; ++t) {
                    const uint4 xr = sx8[static_cast<size_t>(t) * K8 + i];
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
                    float a0 = acc0[t];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 xf = __bfloat1622float2(x2[c]);
                        a0 = fmaf(xf.x, w0f[c].x, a0); a0 = fmaf(xf.y, w0f[c].y, a0);
                    }
                    acc0[t] = a0;
                }
            }
            #pragma unroll
            for (int t = 0; t < mt; ++t) {
                const float s0 = qwen4::warp_reduce_sum(acc0[t]);
                if (lane == 0) y[static_cast<size_t>(t) * N + static_cast<size_t>(row)] = __float2bfloat16(s0);
            }
        }
    }
}

// Scalar fallback for arbitrary unaligned or non-multiple-of-8 K / M > 8.
__global__ void gemv_bf16_nk_scalar_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int t = blockIdx.y;
    if (row >= n || t >= m) return;

    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * static_cast<size_t>(k);
    const __nv_bfloat16* wr = w + static_cast<size_t>(row) * static_cast<size_t>(k);
    float acc = 0.0f;
    for (int j = lane; j < k; j += 32) {
        acc = fmaf(__bfloat162float(xr[j]), __bfloat162float(wr[j]), acc);
    }
    acc = qwen4::warp_reduce_sum(acc);
    if (lane == 0) {
        y[static_cast<size_t>(t) * static_cast<size_t>(n) + static_cast<size_t>(row)] = __float2bfloat16(acc);
    }
}

template <int MConst>
void dispatch_gemv_bf16_shape(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    size_t x_smem,
    bool use_smem,
    cudaStream_t stream
) {
    if constexpr (MConst == 1) {
        // M = 1: zero SMEM copy (x is <= 8 KB and L1/L2 resident).
        // Use Split-K multi-warp for N <= 2048 (`router_sg`, `out_w`) to saturate all 132 H200 SMs.
        if (n <= 512 && k >= 1024) {
            gemv_bf16_m1_splitk_kernel<8><<<n, 256, 0, stream>>>(x, w, y, n, k);
        } else if (n <= 2048 && k >= 2048) {
            gemv_bf16_m1_splitk_kernel<4><<<n, 128, 0, stream>>>(x, w, y, n, k);
        } else if (n >= 1024) {
            const int blocks = (n + 3) / 4;
            gemv_bf16_nk_kernel<1, 4, 1, false><<<blocks, 128, 0, stream>>>(x, w, y, m, n, k);
        } else {
            gemv_bf16_nk_kernel<1, 1, 1, false><<<n, 32, 0, stream>>>(x, w, y, m, n, k);
        }
    } else {
        if (n >= 1024) {
            const int blocks = (n + 7) / 8;
            if (use_smem) {
                gemv_bf16_nk_kernel<MConst, 4, 2, true><<<blocks, 128, x_smem, stream>>>(x, w, y, m, n, k);
            } else {
                gemv_bf16_nk_kernel<MConst, 4, 2, false><<<blocks, 128, 0, stream>>>(x, w, y, m, n, k);
            }
        } else {
            const int blocks = (n + 1) / 2;
            if (use_smem) {
                gemv_bf16_nk_kernel<MConst, 2, 1, true><<<blocks, 64, x_smem, stream>>>(x, w, y, m, n, k);
            } else {
                gemv_bf16_nk_kernel<MConst, 2, 1, false><<<blocks, 64, 0, stream>>>(x, w, y, m, n, k);
            }
        }
    }
}

}  // namespace

extern "C" {

int qwen4_gemv_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    cudaStream_t stream
) {
    if (m <= 0 || n <= 0 || k <= 0) return static_cast<int>(cudaSuccess);

    const bool aligned = ((k & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
    if (!aligned || m > GEMV_MAX_M) {
        gemv_bf16_nk_scalar_kernel<<<dim3((n + 3) / 4, m), 128, 0, stream>>>(x, w, y, m, n, k);
        return static_cast<int>(cudaGetLastError());
    }

    const size_t x_smem = static_cast<size_t>(m) * static_cast<size_t>(k) * sizeof(__nv_bfloat16);
    const bool use_smem = (x_smem <= 48u * 1024u);
    switch (m) {
        case 1: dispatch_gemv_bf16_shape<1>(x, w, y, m, n, k, x_smem, use_smem, stream); break;
        case 2: dispatch_gemv_bf16_shape<2>(x, w, y, m, n, k, x_smem, use_smem, stream); break;
        case 3: dispatch_gemv_bf16_shape<3>(x, w, y, m, n, k, x_smem, use_smem, stream); break;
        case 4: dispatch_gemv_bf16_shape<4>(x, w, y, m, n, k, x_smem, use_smem, stream); break;
        case 5: dispatch_gemv_bf16_shape<5>(x, w, y, m, n, k, x_smem, use_smem, stream); break;
        case 6: dispatch_gemv_bf16_shape<6>(x, w, y, m, n, k, x_smem, use_smem, stream); break;
        case 7: dispatch_gemv_bf16_shape<7>(x, w, y, m, n, k, x_smem, use_smem, stream); break;
        case 8: dispatch_gemv_bf16_shape<8>(x, w, y, m, n, k, x_smem, use_smem, stream); break;
        default: dispatch_gemv_bf16_shape<0>(x, w, y, m, n, k, x_smem, use_smem, stream); break;
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
