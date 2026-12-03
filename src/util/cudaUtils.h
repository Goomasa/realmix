#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <type_traits>
#include <vector>

namespace rmx {

inline uint32_t get_max_blocksize(void* kernel) {
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, kernel);
    return attr.maxThreadsPerBlock;
}

inline uint32_t get_blocksize(const uint32_t tmp_blocksize, void* kernel) {
    uint32_t max_blocksize = (get_max_blocksize(kernel) / 32) * 32;
    return std::min((tmp_blocksize / 32) * 32, max_blocksize);
}

inline uint32_t get_blocksize(const uint32_t tmp_blocksize,
                              const std::vector<void*>& kernels) {
    uint32_t blocksize = (tmp_blocksize / 32) * 32;
    for (void* kernel : kernels) {
        uint32_t max_blocksize = (get_max_blocksize(kernel) / 32) * 32;
        blocksize = std::min(blocksize, max_blocksize);
    }
    return blocksize;
}

inline uint32_t get_gridsize(const uint32_t thread_num,
                             const uint32_t blocksize) {
    return (thread_num + blocksize - 1) / blocksize;
}

inline void cuda_check(cudaError_t error, const char* expr, const char* file,
                       const uint32_t line) {
    if (error == cudaSuccess) {
        return;
    }

    std::string msg = std::string("CUDA error: ") + cudaGetErrorName(error) +
                      "\n" + cudaGetErrorString(error) + "\n" +
                      "Expression: " + expr + "\n" + "Location: " + file +
                      ", line " + std::to_string(line);

    std::cout << msg << std::endl;
    exit(1);
}

#define CUDA_CHECK(expr) cuda_check((expr), #expr, __FILE__, __LINE__)

struct ProfilerEvent {
    cudaEvent_t start, stop;

    ProfilerEvent() {
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
    }

    ~ProfilerEvent() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    inline void record_start() { cudaEventRecord(start); }

    inline void record_sync_stop() {
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
    }

    inline void display_elapsed_time(
        const std::string& description = "") const {
        float elapsed;
        cudaEventElapsedTime(&elapsed, start, stop);
        std::cout << description << elapsed << "ms" << std::endl;
    }
};

template <typename... Args>
inline void launch_kernel(
    const ProfilerEvent& event,
    std::type_identity_t<void (*)(std::decay_t<Args>...)> kernel,
    const std::string& description, uint32_t gridsize, uint32_t blocksize,
    Args&&... args) {
    void* args_ptr[] = {(void*)&args...};

    cudaEventRecord(event.start);
    CUDA_CHECK(cudaLaunchKernel(kernel, dim3(gridsize), dim3(blocksize),
                                args_ptr, 0, 0));
    cudaEventRecord(event.stop);
    CUDA_CHECK(cudaEventSynchronize(event.stop));

    event.display_elapsed_time(description);
}

template <typename... Args>
inline void launch_kernel(const ProfilerEvent& event, void* kernel,
                          const std::string& description, uint32_t gridsize,
                          uint32_t blocksize, Args&&... args) {
    void* args_ptr[] = {(void*)&args...};

    cudaEventRecord(event.start);
    CUDA_CHECK(cudaLaunchKernel(kernel, dim3(gridsize), dim3(blocksize),
                                args_ptr, 0, 0));
    cudaEventRecord(event.stop);
    CUDA_CHECK(cudaEventSynchronize(event.stop));

    event.display_elapsed_time(description);
}

template <typename... Args>
inline void launch_kernel(void* kernel, uint32_t gridsize, uint32_t blocksize,
                          Args&&... args) {
    void* args_ptr[] = {(void*)&args...};
    CUDA_CHECK(cudaLaunchKernel(kernel, dim3(gridsize), dim3(blocksize),
                                args_ptr, 0, 0));
    CUDA_CHECK(cudaDeviceSynchronize());
}

template <typename... Args>
inline void launch_kernel_nosync(void* kernel, uint32_t gridsize,
                                 uint32_t blocksize, Args&&... args) {
    void* args_ptr[] = {(void*)&args...};
    CUDA_CHECK(cudaLaunchKernel(kernel, dim3(gridsize), dim3(blocksize),
                                args_ptr, 0, 0));
}

template <typename T>
inline void cuda_malloc(T** dev_ptr, size_t size) {
    CUDA_CHECK(cudaMalloc((void**)dev_ptr, size));
}

inline void cuda_memcpy(void* dst, const void* src, size_t size,
                        cudaMemcpyKind kind) {
    CUDA_CHECK(cudaMemcpy(dst, src, size, kind));
}

inline void cuda_memset(void* dev_ptr, int value, size_t size) {
    CUDA_CHECK(cudaMemset(dev_ptr, value, size));
}

inline void cuda_free(void* dev_ptr) { CUDA_CHECK(cudaFree(dev_ptr)); }
}  // namespace rmx