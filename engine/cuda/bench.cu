#include "common.cuh"

#include <stddef.h>
#include <string.h>

namespace {

__global__ void l2_flush_kernel(uint4* __restrict__ buf, size_t n_vec, uint32_t stamp) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4 val = make_uint4(stamp, stamp ^ 0x55555555u, stamp ^ 0xaaaaaaaau, ~stamp);
    for (size_t i = idx; i < n_vec; i += stride) {
        buf[i] = val;
    }
}

}  // namespace

extern "C" {

int qwen4_cuda_event_create(void** out_event) {
    cudaEvent_t ev = nullptr;
    const cudaError_t err = cudaEventCreate(&ev);
    if (err == cudaSuccess) {
        *out_event = static_cast<void*>(ev);
    }
    return static_cast<int>(err);
}

int qwen4_cuda_event_destroy(void* event) {
    if (!event) {
        return static_cast<int>(cudaSuccess);
    }
    return static_cast<int>(cudaEventDestroy(static_cast<cudaEvent_t>(event)));
}

int qwen4_cuda_event_record(void* event, cudaStream_t stream) {
    return static_cast<int>(cudaEventRecord(static_cast<cudaEvent_t>(event), stream));
}

int qwen4_cuda_event_sync_elapsed_ms(void* start, void* stop, float* out_ms) {
    const cudaError_t s_err = cudaEventSynchronize(static_cast<cudaEvent_t>(stop));
    if (s_err != cudaSuccess) {
        return static_cast<int>(s_err);
    }
    return static_cast<int>(
        cudaEventElapsedTime(out_ms, static_cast<cudaEvent_t>(start), static_cast<cudaEvent_t>(stop))
    );
}

int qwen4_cuda_l2_flush(void* scratch, size_t bytes, uint32_t stamp, cudaStream_t stream) {
    const size_t n_vec = bytes / sizeof(uint4);
    if (n_vec == 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int threads = 256;
    const int blocks = static_cast<int>((n_vec + threads - 1) / threads < 4096 ? (n_vec + threads - 1) / threads : 4096);
    l2_flush_kernel<<<blocks, threads, 0, stream>>>(static_cast<uint4*>(scratch), n_vec, stamp);
    return static_cast<int>(cudaGetLastError());
}

int qwen4_cuda_device_info(
    int device_id,
    char* name_buf,
    int name_cap,
    int* sm_count,
    int* cc_major,
    int* cc_minor,
    double* peak_bw_gb_s
) {
    cudaDeviceProp prop{};
    cudaError_t err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    if (name_buf && name_cap > 0) {
        strncpy(name_buf, prop.name, static_cast<size_t>(name_cap - 1));
        name_buf[name_cap - 1] = '\0';
    }
    if (sm_count) *sm_count = prop.multiProcessorCount;
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;

    int mem_clock_khz = 0;
    int bus_width_bits = 0;
    err = cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, device_id);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    err = cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, device_id);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    if (peak_bw_gb_s) {
        // DDR memory transfers 2x per clock; convert kHz * bytes -> GB/s.
        *peak_bw_gb_s = 2.0 * static_cast<double>(mem_clock_khz) * 1e3 * (static_cast<double>(bus_width_bits) / 8.0) / 1e9;
    }
    return static_cast<int>(cudaSuccess);
}

int qwen4_cuda_mem_get_info(size_t* free_bytes, size_t* total_bytes) {
    return static_cast<int>(cudaMemGetInfo(free_bytes, total_bytes));
}

}  // extern "C"
