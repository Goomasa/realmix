#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace rmx {

struct Random {
    uint32_t x;

    Random() : x(0) {}

    __host__ __device__ Random(const uint32_t seed) { x = seed ^ 123456789; }

    __host__ __device__ float gen() {
        uint32_t x_ = this->x;
        x_ = x_ ^ (x_ << 13);
        x_ = x_ ^ (x_ >> 7);
        x_ = x_ ^ (x_ << 17);
        this->x = x_;
        return (float)x_ / (float)UINT32_MAX;
    }

    __host__ __device__ uint32_t gen_uint() {
        uint32_t x_ = this->x;
        x_ = x_ ^ (x_ << 13);
        x_ = x_ ^ (x_ >> 7);
        x_ = x_ ^ (x_ << 17);
        this->x = x_;
        return x_;
    }
};
}  // namespace rmx