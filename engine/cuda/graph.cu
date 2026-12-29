#include "attn_common.cuh"

#include <cublas_v2.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>

namespace {

constexpr int GRAPH_SCORE_BLOCKS = 256;

// ---------------------------------------------------------------- Embed / Replicate + 3D mRoPE (T = 1)

template <typename T>
__global__ void graph_embed_rope_1tok_kernel(
    const qwen4::DecodeStepParams* __restrict__ params,
    const T* __restrict__ embed_table,
    const T* __restrict__ x_in,
    const int32_t* __restrict__ inv_axis,
    const float* __restrict__ inv_freq,
    T* __restrict__ h_out,
    T* __restrict__ cos_out,
    T* __restrict__ sin_out,
    int hidden,
    int hc_count,
    int rotary,
    int from_table
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int wide = hc_count * hidden;
    if (idx < wide) {
        const int d = idx % hidden;
        h_out[idx] = from_table ? embed_table[static_cast<size_t>(params->token_id) * hidden + d] : x_in[d];
    }
    if (blockIdx.x == 0) {
        qwen4::compute_mrope_cos_sin<T>(params->pos, inv_axis, inv_freq, cos_out, sin_out, rotary);
    }
}

template <typename T>
__global__ void graph_add_inplace_kernel(T* __restrict__ dst, const T* __restrict__ add, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = qwen4::from_f32<T>(qwen4::to_f32(dst[i]) + qwen4::to_f32(add[i]));
    }
}

// ---------------------------------------------------------------- Static-Grid T = 1 Sparse Attention (reads past_len from GPU)

template <typename T>
__global__ void graph_attn_prep_1tok_kernel(
    const qwen4::DecodeStepParams* __restrict__ params,
    const T* __restrict__ proj,
    const T* __restrict__ cos_in,
    const T* __restrict__ sin_in,
    const float* __restrict__ q_scale,
    const float* __restrict__ k_scale,
    const float* __restrict__ sq_scale,
    const float* __restrict__ sk_scale,
    T* __restrict__ q_out,
    float* __restrict__ sq_out,
    T* __restrict__ k_slab,
    T* __restrict__ v_slab,
    float* __restrict__ index_slab,
    T* __restrict__ tail,
    int heads,
    int kv_heads,
    int dim,
    int search_heads,
    int search_dim,
    int rotary,
    int group,
    float eps
) {
    const int b = blockIdx.x;
    const int past_len = params->past_len;
    const int k_off = heads * 2 * dim;
    const int v_off = k_off + kv_heads * dim;
    const int sq_off = v_off + kv_heads * dim;
    const int sk_off = sq_off + search_heads * search_dim;

    __shared__ float s_vec[256];

    if (b < heads) {
        qwen4::rmsnorm_partial_rope_from_src<T, T>(
            s_vec, proj + static_cast<size_t>(b) * (2 * dim), q_scale, cos_in, sin_in,
            q_out + static_cast<size_t>(b) * dim, dim, rotary, eps
        );
    } else if (b < heads + kv_heads) {
        const int kh = b - heads;
        const size_t kv_idx = (static_cast<size_t>(past_len) * kv_heads + kh) * dim;
        qwen4::rmsnorm_partial_rope_from_src<T, T>(
            s_vec, proj + k_off + static_cast<size_t>(kh) * dim, k_scale, cos_in, sin_in,
            k_slab + kv_idx, dim, rotary, eps
        );
        const T* v_src = proj + v_off + static_cast<size_t>(kh) * dim;
        T* v_dst = v_slab + kv_idx;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            v_dst[d] = v_src[d];
        }
    } else if (b < heads + kv_heads + search_heads) {
        const int sh = b - heads - kv_heads;
        qwen4::rmsnorm_partial_rope_from_src<float, T>(
            s_vec, proj + sq_off + static_cast<size_t>(sh) * search_dim, sq_scale, cos_in, sin_in,
            sq_out + static_cast<size_t>(sh) * search_dim, search_dim, rotary, eps
        );
    } else {
        const int tail_len = past_len % group;
        const int tail_stride = search_dim + 2 * rotary;
        const T* sk_src = proj + sk_off;

        if (tail_len + 1 < group) {
            T* dst = tail + static_cast<size_t>(tail_len) * tail_stride;
            for (int c = threadIdx.x; c < tail_stride; c += blockDim.x) {
                if (c < search_dim) dst[c] = sk_src[c];
                else if (c < search_dim + rotary) dst[c] = cos_in[c - search_dim];
                else dst[c] = sin_in[c - search_dim - rotary];
            }
        } else {
            const float inv_g = 1.0f / static_cast<float>(group);
            float sq = 0.0f;
            for (int d = threadIdx.x; d < search_dim; d += blockDim.x) {
                float sum = qwen4::to_f32(sk_src[d]);
                for (int m = 0; m < tail_len; ++m) {
                    sum += qwen4::to_f32(tail[static_cast<size_t>(m) * tail_stride + d]);
                }
                const float mean_v = sum * inv_g;
                s_vec[d] = mean_v;
                sq = fmaf(mean_v, mean_v, sq);
            }
            const T* cos0 = (tail_len > 0) ? (tail + search_dim) : cos_in;
            const T* sin0 = (tail_len > 0) ? (tail + search_dim + rotary) : sin_in;
            qwen4::rmsnorm_partial_rope_smem<float, T>(
                s_vec, sq, sk_scale, cos0, sin0,
                index_slab + static_cast<size_t>(past_len / group) * search_dim, search_dim, rotary, eps
            );
        }
    }
}

__global__ void graph_attn_indexer_score_1tok_kernel(
    const qwen4::DecodeStepParams* __restrict__ params,
    const float* __restrict__ sq,
    const float* __restrict__ index_slab,
    float* __restrict__ scores_out,
    int search_heads,
    int search_dim,
    int group,
    int max_groups
) {
    const int complete = (params->past_len + 1) / group;
    if (complete <= max_groups) return;

    extern __shared__ float s_sq[];
    const int sq_elems = search_heads * search_dim;
    for (int i = threadIdx.x; i < sq_elems; i += blockDim.x) {
        s_sq[i] = sq[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * 8;
    const float inv_sqrt_sd = rsqrtf(static_cast<float>(search_dim));

    for (int g = blockIdx.x * 8 + warp; g < complete; g += stride) {
        const float total_score = qwen4::attn_indexer_score_group(
            s_sq, index_slab + static_cast<size_t>(g) * search_dim, search_heads, search_dim, lane
        );
        if (lane == 0) {
            scores_out[g] = total_score * inv_sqrt_sd;
        }
    }
}

__global__ void graph_attn_indexer_topk_1tok_kernel(
    const qwen4::DecodeStepParams* __restrict__ params,
    const float* __restrict__ scores,
    int* __restrict__ selected_groups,
    int group,
    int max_groups
) {
    const int complete = (params->past_len + 1) / group;
    if (complete <= max_groups) return;
    qwen4::radix_topk_block_256(scores, selected_groups, complete, max_groups);
}

template <typename T>
__global__ void graph_attn_sparse_decode_splitk_1tok_kernel(
    const qwen4::DecodeStepParams* __restrict__ params,
    const T* __restrict__ q,
    const T* __restrict__ k_slab,
    const T* __restrict__ v_slab,
    const int* __restrict__ selected_groups,
    float* __restrict__ partial_lse,
    float* __restrict__ partial_out,
    int heads,
    int kv_heads,
    int dim,
    int group,
    int max_groups,
    float scale
) {
    qwen4::attn_sparse_decode_splitk_body<T>(
        q, k_slab, v_slab, selected_groups, partial_lse, partial_out,
        params->past_len + 1, heads, kv_heads, dim, group, max_groups, scale
    );
}

template <typename T>
__global__ void graph_attn_decode_combine_gate_1tok_kernel(
    const float* __restrict__ partial_lse,
    const float* __restrict__ partial_out,
    const T* __restrict__ proj,
    T* __restrict__ out,
    int heads,
    int dim
) {
    qwen4::attn_decode_combine_gate_block<T>(partial_lse, partial_out, proj, out, heads, dim);
}

template <typename T>
int launch_graph_attn_1tok(
    const qwen4::DecodeStepParams* params,
    const T* proj, const T* cos_in, const T* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    T* scratch_q, float* scratch_sq, float* scratch_scores, int* scratch_sel,
    float* scratch_lse, float* scratch_part_out,
    T* k_slab, T* v_slab, float* index_slab, T* tail,
    T* out,
    int heads, int kv_heads, int dim, int search_heads, int search_dim, int rotary,
    int limit, int group, float eps, cudaStream_t stream
) {
    const int max_d = (dim > search_dim) ? dim : search_dim;
    graph_attn_prep_1tok_kernel<T><<<heads + kv_heads + search_heads + 1, qwen4::next_pow2_clamped(max_d), 0, stream>>>(
        params, proj, cos_in, sin_in, q_scale, k_scale, sq_scale, sk_scale,
        scratch_q, scratch_sq, k_slab, v_slab, index_slab, tail,
        heads, kv_heads, dim, search_heads, search_dim, rotary, group, eps
    );
    QWEN4_CUDA_CHECK_LAST();

    const int max_groups = limit / group;
    const size_t score_smem = static_cast<size_t>(search_heads) * search_dim * sizeof(float);
    graph_attn_indexer_score_1tok_kernel<<<GRAPH_SCORE_BLOCKS, 256, score_smem, stream>>>(
        params, scratch_sq, index_slab, scratch_scores, search_heads, search_dim, group, max_groups
    );
    QWEN4_CUDA_CHECK_LAST();

    graph_attn_indexer_topk_1tok_kernel<<<1, 256, 0, stream>>>(params, scratch_scores, scratch_sel, group, max_groups);
    QWEN4_CUDA_CHECK_LAST();

    const float scale = rsqrtf(static_cast<float>(dim));
    const int share = heads / kv_heads;
    graph_attn_sparse_decode_splitk_1tok_kernel<T><<<dim3(qwen4::ATTN_NUM_SPLITS, kv_heads), share * 32, 0, stream>>>(
        params, scratch_q, k_slab, v_slab, scratch_sel, scratch_lse, scratch_part_out,
        heads, kv_heads, dim, group, max_groups, scale
    );
    QWEN4_CUDA_CHECK_LAST();

    graph_attn_decode_combine_gate_1tok_kernel<T><<<heads, qwen4::next_pow2_clamped(dim), 0, stream>>>(
        scratch_lse, scratch_part_out, proj, out, heads, dim
    );
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

// ---------------------------------------------------------------- cuBLAS & CUDA Graph C wrappers

int qwen4_cublas_create(void** out_handle, void* workspace, size_t ws_bytes, cudaStream_t stream) {
    cublasHandle_t h = nullptr;
    cublasStatus_t st = cublasCreate(&h);
    if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
    st = cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    if (st != CUBLAS_STATUS_SUCCESS) { cublasDestroy(h); return static_cast<int>(st); }
    st = cublasSetStream(h, stream);
    if (st != CUBLAS_STATUS_SUCCESS) { cublasDestroy(h); return static_cast<int>(st); }
    if (workspace != nullptr && ws_bytes > 0) {
        st = cublasSetWorkspace(h, workspace, ws_bytes);
        if (st != CUBLAS_STATUS_SUCCESS) { cublasDestroy(h); return static_cast<int>(st); }
    }
    *out_handle = reinterpret_cast<void*>(h);
    return 0;
}

int qwen4_cublas_destroy(void* handle) {
    if (handle == nullptr) return 0;
    return static_cast<int>(cublasDestroy(reinterpret_cast<cublasHandle_t>(handle)));
}

int qwen4_cublas_set_stream(void* handle, cudaStream_t stream) {
    return static_cast<int>(cublasSetStream(reinterpret_cast<cublasHandle_t>(handle), stream));
}

int qwen4_cuda_malloc_host(void** ptr, size_t bytes) {
    return static_cast<int>(cudaMallocHost(ptr, bytes));
}

int qwen4_cuda_free_host(void* ptr) {
    if (ptr == nullptr) return 0;
    return static_cast<int>(cudaFreeHost(ptr));
}

int qwen4_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return 0;
    return static_cast<int>(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
}

int qwen4_cuda_memcpy_d2h_sync(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return 0;
    cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaStreamSynchronize(stream));
}

int qwen4_cuda_stream_create_nonblocking(void** out_stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out_stream = reinterpret_cast<void*>(s);
    return 0;
}

int qwen4_cuda_stream_sync(cudaStream_t stream) {
    return static_cast<int>(cudaStreamSynchronize(stream));
}

int qwen4_cuda_stream_destroy(cudaStream_t stream) {
    if (stream == nullptr) return 0;
    return static_cast<int>(cudaStreamDestroy(stream));
}

int qwen4_cuda_event_create_notiming(void** out_event) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out_event = reinterpret_cast<void*>(ev);
    return 0;
}

int qwen4_cuda_event_sync(void* event) {
    if (event == nullptr) return 0;
    return static_cast<int>(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(event)));
}

int qwen4_cuda_memset_async(void* dst, int value, size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return 0;
    return static_cast<int>(cudaMemsetAsync(dst, value, bytes, stream));
}

int qwen4_graph_begin_capture(cudaStream_t stream) {
    return static_cast<int>(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
}

int qwen4_graph_end_capture_and_instantiate(cudaStream_t stream, void** out_exec) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
    err = cudaGraphInstantiate(&exec, graph, 0);
#else
    err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out_exec = reinterpret_cast<void*>(exec);
    return 0;
}

void qwen4_graph_abort_capture(cudaStream_t stream) {
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
        cudaGraphDestroy(graph);
    }
}

int qwen4_graph_launch(void* exec, cudaStream_t stream) {
    return static_cast<int>(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec), stream));
}

int qwen4_graph_destroy(void* exec) {
    if (exec == nullptr) return 0;
    return static_cast<int>(cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec)));
}

// ---------------------------------------------------------------- Graph kernel entry points

int qwen4_graph_embed_rope_1tok_f32(
    const void* params, const float* embed_table, const float* x_in,
    const int32_t* inv_axis, const float* inv_freq,
    float* h_out, float* cos_out, float* sin_out,
    int hidden, int hc_count, int rotary, int from_table, cudaStream_t stream
) {
    graph_embed_rope_1tok_kernel<float><<<(hc_count * hidden + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const qwen4::DecodeStepParams*>(params), embed_table, x_in, inv_axis, inv_freq,
        h_out, cos_out, sin_out, hidden, hc_count, rotary, from_table
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_graph_embed_rope_1tok_bf16(
    const void* params, const __nv_bfloat16* embed_table, const __nv_bfloat16* x_in,
    const int32_t* inv_axis, const float* inv_freq,
    __nv_bfloat16* h_out, __nv_bfloat16* cos_out, __nv_bfloat16* sin_out,
    int hidden, int hc_count, int rotary, int from_table, cudaStream_t stream
) {
    graph_embed_rope_1tok_kernel<__nv_bfloat16><<<(hc_count * hidden + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const qwen4::DecodeStepParams*>(params), embed_table, x_in, inv_axis, inv_freq,
        h_out, cos_out, sin_out, hidden, hc_count, rotary, from_table
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen4_graph_add_inplace_f32(float* dst, const float* add, int n, cudaStream_t stream) {
    graph_add_inplace_kernel<float><<<(n + 255) / 256, 256, 0, stream>>>(dst, add, n);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_graph_add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* add, int n, cudaStream_t stream) {
    graph_add_inplace_kernel<__nv_bfloat16><<<(n + 255) / 256, 256, 0, stream>>>(dst, add, n);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_graph_attn_1tok_f32(
    const void* params,
    const float* proj, const float* cos_in, const float* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    float* scratch_q, float* scratch_sq, float* scratch_scores, int* scratch_sel,
    float* scratch_lse, float* scratch_part_out,
    float* k_slab, float* v_slab, float* index_slab, float* tail, float* out,
    int heads, int kv_heads, int dim, int search_heads, int search_dim, int rotary,
    int limit, int group, float eps, cudaStream_t stream
) {
    return launch_graph_attn_1tok<float>(
        reinterpret_cast<const qwen4::DecodeStepParams*>(params), proj, cos_in, sin_in,
        q_scale, k_scale, sq_scale, sk_scale,
        scratch_q, scratch_sq, scratch_scores, scratch_sel, scratch_lse, scratch_part_out,
        k_slab, v_slab, index_slab, tail, out,
        heads, kv_heads, dim, search_heads, search_dim, rotary, limit, group, eps, stream
    );
}

int qwen4_graph_attn_1tok_bf16(
    const void* params,
    const __nv_bfloat16* proj, const __nv_bfloat16* cos_in, const __nv_bfloat16* sin_in,
    const float* q_scale, const float* k_scale, const float* sq_scale, const float* sk_scale,
    __nv_bfloat16* scratch_q, float* scratch_sq, float* scratch_scores, int* scratch_sel,
    float* scratch_lse, float* scratch_part_out,
    __nv_bfloat16* k_slab, __nv_bfloat16* v_slab, float* index_slab, __nv_bfloat16* tail, __nv_bfloat16* out,
    int heads, int kv_heads, int dim, int search_heads, int search_dim, int rotary,
    int limit, int group, float eps, cudaStream_t stream
) {
    return launch_graph_attn_1tok<__nv_bfloat16>(
        reinterpret_cast<const qwen4::DecodeStepParams*>(params), proj, cos_in, sin_in,
        q_scale, k_scale, sq_scale, sk_scale,
        scratch_q, scratch_sq, scratch_scores, scratch_sel, scratch_lse, scratch_part_out,
        k_slab, v_slab, index_slab, tail, out,
        heads, kv_heads, dim, search_heads, search_dim, rotary, limit, group, eps, stream
    );
}

}  // extern "C"
