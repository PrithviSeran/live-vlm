#include "common.cuh"

#include <limits.h>
#include <math.h>
#include <stddef.h>

namespace {

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ bool better_argmax(float va, uint32_t ia, float vb, uint32_t ib) {
    if (ia == UINT_MAX) return false;
    if (ib == UINT_MAX) return true;
    const bool na = isnan(va);
    const bool nb = isnan(vb);
    if (na != nb) return !na;
    if (na) return ia < ib;
    const float a = va + 0.0f;
    const float b = vb + 0.0f;
    return (a > b) || (a == b && ia < ib);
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

// ---------------------------------------------------------------- StreamMix decode (T = 1)

// Step 1 (T = 1): Vectorized grouped RMSNorm for x[1, streams * hidden] -> normed[streams * hidden].
// 1 block per stream (4 blocks), 256 threads/block. Uses uint4 when BF16 and aligned.
template <typename T>
__global__ void stream_mix_hc_norm_1tok_kernel(
    const T* __restrict__ x,
    const float* __restrict__ scale,
    T* __restrict__ out,
    int hidden,
    float eps
) {
    const int s = blockIdx.x;
    const size_t base = static_cast<size_t>(s) * static_cast<size_t>(hidden);
    const T* sx = x + base;
    const float* sc = scale + base;
    T* so = out + base;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    float sum_sq = 0.0f;
    if constexpr (sizeof(T) == 2) {
        if ((hidden & 7) == 0 && (reinterpret_cast<uintptr_t>(sx) & 15u) == 0) {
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
        } else {
            for (int j = tid; j < hidden; j += blockDim.x) {
                const float v = qwen4::to_f32(sx[j]);
                sum_sq = fmaf(v, v, sum_sq);
            }
        }
    } else {
        for (int j = tid; j < hidden; j += blockDim.x) {
            const float v = qwen4::to_f32(sx[j]);
            sum_sq = fmaf(v, v, sum_sq);
        }
    }

    sum_sq = qwen4::warp_reduce_sum(sum_sq);
    __shared__ float smem[8];
    __shared__ float s_inv;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    float total = (tid < nwarps) ? smem[tid] : 0.0f;
    if (warp == 0) total = qwen4::warp_reduce_sum(total);
    if (tid == 0) s_inv = 1.0f / sqrtf(total / static_cast<float>(hidden) + eps);
    __syncthreads();
    const float inv = s_inv;

    if constexpr (sizeof(T) == 2) {
        if ((hidden & 7) == 0 &&
            (reinterpret_cast<uintptr_t>(sx) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(so) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(sc) & 15u) == 0) {
            const int n8 = hidden >> 3;
            const uint4* xv = reinterpret_cast<const uint4*>(sx);
            const float4* sv = reinterpret_cast<const float4*>(sc);
            uint4* ov = reinterpret_cast<uint4*>(so);
            for (int i = tid; i < n8; i += blockDim.x) {
                const uint4 raw = xv[i];
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float4 s0 = sv[2 * i];
                const float4 s1 = sv[2 * i + 1];
                const float sv8[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
                uint4 out_raw;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float2 f = __bfloat1622float2(p2[c]);
                    o2[c] = __float22bfloat162_rn(make_float2(f.x * inv * sv8[2 * c], f.y * inv * sv8[2 * c + 1]));
                }
                ov[i] = out_raw;
            }
        } else {
            for (int j = tid; j < hidden; j += blockDim.x) {
                so[j] = qwen4::from_f32<T>(qwen4::to_f32(sx[j]) * inv * sc[j]);
            }
        }
    } else {
        for (int j = tid; j < hidden; j += blockDim.x) {
            so[j] = qwen4::from_f32<T>(qwen4::to_f32(sx[j]) * inv * sc[j]);
        }
    }
}

// Step 2 (T = 1): Fused down_and_back GEMV: 1 block (128 threads = 4 warps) per output row (`lowrank + has_back * streams`).
// Rows 0..lowrank -> low[r] = silu(dot / streams) (written in T);
// Rows lowrank..lowrank+streams -> back[s] = sigmoid(dot / streams) * 2.0f (written in T).
template <typename T>
__global__ void stream_mix_down_back_1tok_kernel(
    const T* __restrict__ normed,
    const T* __restrict__ down_and_back,
    T* __restrict__ low_out,
    T* __restrict__ back_out,
    int wide,
    int lowrank,
    int streams
) {
    const int row = blockIdx.x;
    const T* w_row = down_and_back + static_cast<size_t>(row) * static_cast<size_t>(wide);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float acc = 0.0f;
    if constexpr (sizeof(T) == 2) {
        if ((wide & 7) == 0 &&
            (reinterpret_cast<uintptr_t>(normed) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(w_row) & 15u) == 0) {
            const int n8 = wide >> 3;
            const uint4* nv = reinterpret_cast<const uint4*>(normed);
            const uint4* wv = reinterpret_cast<const uint4*>(w_row);
            for (int i = tid; i < n8; i += blockDim.x) {
                const uint4 nr = nv[i];
                const uint4 wr = wv[i];
                const __nv_bfloat162* n2 = reinterpret_cast<const __nv_bfloat162*>(&nr);
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float2 nf = __bfloat1622float2(n2[c]);
                    const float2 wf = __bfloat1622float2(w2[c]);
                    acc = fmaf(nf.x, wf.x, acc);
                    acc = fmaf(nf.y, wf.y, acc);
                }
            }
        } else {
            for (int j = tid; j < wide; j += blockDim.x) {
                acc = fmaf(qwen4::to_f32(normed[j]), qwen4::to_f32(w_row[j]), acc);
            }
        }
    } else {
        for (int j = tid; j < wide; j += blockDim.x) {
            acc = fmaf(qwen4::to_f32(normed[j]), qwen4::to_f32(w_row[j]), acc);
        }
    }

    acc = qwen4::warp_reduce_sum(acc);
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        float total = (lane < 8) ? smem[lane] : 0.0f;
        total = qwen4::warp_reduce_sum(total);
        if (lane == 0) {
            const float scaled = total / static_cast<float>(streams);
            if (row < lowrank) {
                low_out[row] = qwen4::from_f32<T>(silu_f32(scaled));
            } else if (back_out != nullptr) {
                back_out[row - lowrank] = qwen4::from_f32<T>(sigmoid_f32(scaled) * 2.0f);
            }
        }
    }
}

// Step 3 (T = 1): Fused up GEMV + sigmoid * normed + mean across streams -> mixed[hidden].
// Grid = ceil(hidden / 4), Block = 128 (4 warps; 1 warp per output dim d).
// Loads low[0..lowrank] into dynamic SMEM once per block.
template <typename T>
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
    for (int j = threadIdx.x; j < lowrank; j += blockDim.x) {
        s_low[j] = low[j];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 4 + warp;
    if (d >= hidden) return;

    const size_t H = static_cast<size_t>(hidden);
    const size_t L = static_cast<size_t>(lowrank);
    float sum_streams = 0.0f;

    for (int s = 0; s < streams; ++s) {
        const size_t idx = static_cast<size_t>(s) * H + static_cast<size_t>(d);
        const T* w_row = up + idx * L;
        float dot = 0.0f;

        if constexpr (sizeof(T) == 2) {
            if ((lowrank & 7) == 0 &&
                (reinterpret_cast<uintptr_t>(s_low) & 15u) == 0 &&
                (reinterpret_cast<uintptr_t>(w_row) & 15u) == 0) {
                const int n8 = lowrank >> 3;
                const uint4* lv = reinterpret_cast<const uint4*>(s_low);
                const uint4* wv = reinterpret_cast<const uint4*>(w_row);
                for (int i = lane; i < n8; i += 32) {
                    const uint4 lr = lv[i];
                    const uint4 wr = wv[i];
                    const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lr);
                    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float2 lf = __bfloat1622float2(l2[c]);
                        const float2 wf = __bfloat1622float2(w2[c]);
                        dot = fmaf(lf.x, wf.x, dot);
                        dot = fmaf(lf.y, wf.y, dot);
                    }
                }
            } else {
                for (int j = lane; j < lowrank; j += 32) {
                    dot = fmaf(qwen4::to_f32(s_low[j]), qwen4::to_f32(w_row[j]), dot);
                }
            }
        } else {
            for (int j = lane; j < lowrank; j += 32) {
                dot = fmaf(qwen4::to_f32(s_low[j]), qwen4::to_f32(w_row[j]), dot);
            }
        }

        dot = qwen4::warp_reduce_sum(dot);
        if (lane == 0) {
            sum_streams = fmaf(sigmoid_f32(dot), qwen4::to_f32(normed[idx]), sum_streams);
        }
    }

    if (lane == 0) {
        mixed_out[d] = qwen4::from_f32<T>(sum_streams / static_cast<float>(streams));
    }
}

// ---------------------------------------------------------------- StreamMix prefill (T > 1) epilogues

// Splits db[T, lowrank + has_back * streams] into low[T, lowrank] = silu(db / streams)
// and optional back[T, streams] = sigmoid(db / streams) * 2.0f.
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
                qwen4::from_f32<T>(silu_f32(scaled));
        } else {
            back_out[static_cast<size_t>(t) * static_cast<size_t>(streams) + static_cast<size_t>(j - lowrank)] =
                qwen4::from_f32<T>(sigmoid_f32(scaled) * 2.0f);
        }
    }
}

// Fuses sigmoid(up_out) * normed -> reshape(T, streams, hidden) -> mean(1).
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
        sum = fmaf(sigmoid_f32(qwen4::to_f32(up_out[idx])), qwen4::to_f32(normed[idx]), sum);
    }
    mixed_out[static_cast<size_t>(t) * H + static_cast<size_t>(d)] =
        qwen4::from_f32<T>(sum / static_cast<float>(streams));
}

// ---------------------------------------------------------------- add_back (all T >= 1)

template <typename T>
__global__ void add_back_kernel(
    const T* __restrict__ streams_in,
    const T* __restrict__ out_in,
    const T* __restrict__ back_in,
    T* __restrict__ dst,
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
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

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

    warp_reduce_argmax_u32(best_v, best_i);
    __shared__ float smem_v[8];
    __shared__ uint32_t smem_i[8];
    if (lane == 0) {
        smem_v[warp] = best_v;
        smem_i[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < 8) ? smem_v[lane] : -INFINITY;
        uint32_t wi = (lane < 8) ? smem_i[lane] : UINT_MAX;
        warp_reduce_argmax_u32(wv, wi);
        if (lane == 0) {
            block_vals[blockIdx.x] = wv;
            block_idxs[blockIdx.x] = wi;
        }
    }
}

__global__ void argmax_stage2_kernel(
    const float* __restrict__ block_vals,
    const uint32_t* __restrict__ block_idxs,
    uint32_t* __restrict__ out_idx,
    int num_blocks
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float best_v = (tid < num_blocks) ? block_vals[tid] : -INFINITY;
    uint32_t best_i = (tid < num_blocks) ? block_idxs[tid] : UINT_MAX;

    warp_reduce_argmax_u32(best_v, best_i);
    __shared__ float smem_v[8];
    __shared__ uint32_t smem_i[8];
    if (lane == 0) {
        smem_v[warp] = best_v;
        smem_i[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < 8) ? smem_v[lane] : -INFINITY;
        uint32_t wi = (lane < 8) ? smem_i[lane] : UINT_MAX;
        warp_reduce_argmax_u32(wv, wi);
        if (lane == 0) {
            out_idx[0] = (wi == UINT_MAX) ? 0u : wi;
        }
    }
}

// ---------------------------------------------------------------- launch helpers

template <typename T>
int launch_stream_mix_decode(
    const T* x,
    const float* norm_scale,
    const T* down_and_back,
    const T* up,
    T* scratch_normed,
    T* scratch_low,
    T* mixed_out,
    T* back_out,
    int hidden,
    int lowrank,
    int streams,
    float eps,
    cudaStream_t stream
) {
    const int wide = streams * hidden;
    int norm_threads = 32;
    if (hidden >= 256) norm_threads = 256;
    else if (hidden >= 128) norm_threads = 128;
    else if (hidden >= 64) norm_threads = 64;

    stream_mix_hc_norm_1tok_kernel<T><<<streams, norm_threads, 0, stream>>>(
        x, norm_scale, scratch_normed, hidden, eps
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const int db_rows = lowrank + (back_out != nullptr ? streams : 0);
    stream_mix_down_back_1tok_kernel<T><<<db_rows, 256, 0, stream>>>(
        scratch_normed, down_and_back, scratch_low, back_out, wide, lowrank, streams
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const int up_blocks = (hidden + 3) / 4;
    const size_t up_smem = static_cast<size_t>(lowrank) * sizeof(T);
    stream_mix_up_mean_1tok_kernel<T><<<up_blocks, 128, up_smem, stream>>>(
        scratch_low, up, scratch_normed, mixed_out, hidden, lowrank, streams
    );
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_argmax(
    const T* data,
    float* block_vals,
    uint32_t* block_idxs,
    uint32_t* out_idx,
    size_t n,
    cudaStream_t stream
) {
    if (n == 0) return static_cast<int>(cudaErrorInvalidValue);
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads < 256 ? (n + threads - 1) / threads : 256);
    argmax_stage1_kernel<T><<<blocks, threads, 0, stream>>>(data, block_vals, block_idxs, n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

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
    return launch_stream_mix_decode<float>(
        x, norm_scale, down_and_back, up, scratch_normed, scratch_low, mixed_out, back_out,
        hidden, lowrank, streams, eps, stream
    );
}

int qwen4_stream_mix_decode_bf16(
    const __nv_bfloat16* x, const float* norm_scale, const __nv_bfloat16* down_and_back, const __nv_bfloat16* up,
    __nv_bfloat16* scratch_normed, __nv_bfloat16* scratch_low, __nv_bfloat16* mixed_out, __nv_bfloat16* back_out,
    int hidden, int lowrank, int streams, float eps, cudaStream_t stream
) {
    return launch_stream_mix_decode<__nv_bfloat16>(
        x, norm_scale, down_and_back, up, scratch_normed, scratch_low, mixed_out, back_out,
        hidden, lowrank, streams, eps, stream
    );
}

int qwen4_stream_mix_split_act_f32(
    const float* db, float* low_out, float* back_out, int tokens, int lowrank, int streams, cudaStream_t stream
) {
    if (tokens <= 0) return static_cast<int>(cudaSuccess);
    stream_mix_split_act_kernel<float><<<tokens, 256, 0, stream>>>(db, low_out, back_out, tokens, lowrank, streams);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_stream_mix_split_act_bf16(
    const __nv_bfloat16* db, __nv_bfloat16* low_out, __nv_bfloat16* back_out, int tokens, int lowrank, int streams, cudaStream_t stream
) {
    if (tokens <= 0) return static_cast<int>(cudaSuccess);
    stream_mix_split_act_kernel<__nv_bfloat16><<<tokens, 256, 0, stream>>>(db, low_out, back_out, tokens, lowrank, streams);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_stream_mix_sigmoid_mean_f32(
    const float* up_out, const float* normed, float* mixed_out, int tokens, int hidden, int streams, cudaStream_t stream
) {
    if (tokens <= 0 || hidden <= 0) return static_cast<int>(cudaSuccess);
    const dim3 grid(tokens, (hidden + 255) / 256);
    stream_mix_sigmoid_mean_kernel<float><<<grid, 256, 0, stream>>>(up_out, normed, mixed_out, hidden, streams);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_stream_mix_sigmoid_mean_bf16(
    const __nv_bfloat16* up_out, const __nv_bfloat16* normed, __nv_bfloat16* mixed_out, int tokens, int hidden, int streams, cudaStream_t stream
) {
    if (tokens <= 0 || hidden <= 0) return static_cast<int>(cudaSuccess);
    const dim3 grid(tokens, (hidden + 255) / 256);
    stream_mix_sigmoid_mean_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(up_out, normed, mixed_out, hidden, streams);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_add_back_f32(
    const float* streams_in, const float* out_in, const float* back_in, float* dst,
    int tokens, int hidden, int streams, cudaStream_t stream
) {
    if (tokens <= 0 || hidden <= 0) return static_cast<int>(cudaSuccess);
    const dim3 grid(tokens, (hidden + 255) / 256);
    add_back_kernel<float><<<grid, 256, 0, stream>>>(streams_in, out_in, back_in, dst, hidden, streams);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_add_back_bf16(
    const __nv_bfloat16* streams_in, const __nv_bfloat16* out_in, const __nv_bfloat16* back_in, __nv_bfloat16* dst,
    int tokens, int hidden, int streams, cudaStream_t stream
) {
    if (tokens <= 0 || hidden <= 0) return static_cast<int>(cudaSuccess);
    const dim3 grid(tokens, (hidden + 255) / 256);
    add_back_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(streams_in, out_in, back_in, dst, hidden, streams);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_argmax_f32(
    const float* data, float* block_vals, uint32_t* block_idxs, uint32_t* out_idx, size_t n, cudaStream_t stream
) {
    return launch_argmax<float>(data, block_vals, block_idxs, out_idx, n, stream);
}

int qwen4_argmax_bf16(
    const __nv_bfloat16* data, float* block_vals, uint32_t* block_idxs, uint32_t* out_idx, size_t n, cudaStream_t stream
) {
    return launch_argmax<__nv_bfloat16>(data, block_vals, block_idxs, out_idx, n, stream);
}

}  // extern "C"
