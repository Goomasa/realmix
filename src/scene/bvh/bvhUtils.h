// Portions of this file are derived from NexusBVH.
// https://github.com/pattimont/NexusBVH
// Copyright (c) 2025 Patrick Attimont.
//
// The derived portions are licensed under the Apache License, Version 2.0.
// Modified for use in realmix.
//
// See licenses/NexusBVH-LICENSE.txt for the full license text.

#pragma once

#include <cuda_runtime.h>

#include <cuda/atomic>

#include "scene/aabb.h"

namespace rmx {

constexpr uint32_t FULL_MASK = 0xffffffff;
constexpr uint32_t WARP_SIZE = 32;

__device__ inline void atomic_min(float* ptr, const float value) {
    unsigned int curr = atomicAdd((unsigned int*)ptr, 0);
    while (value < __int_as_float(curr)) {
        unsigned int prev = curr;
        curr = atomicCAS((unsigned int*)ptr, curr, __float_as_int(value));
        if (curr == prev) {
            break;
        }
    }
}

__device__ inline void atomic_max(float* ptr, const float value) {
    unsigned int curr = atomicAdd((unsigned int*)ptr, 0);
    while (value > __int_as_float(curr)) {
        unsigned int prev = curr;
        curr = atomicCAS((unsigned int*)ptr, curr, __float_as_int(value));
        if (curr == prev) {
            break;
        }
    }
}

__device__ inline void atomic_grow(AABB* bbox, const AABB& other) {
    atomic_min(&bbox->bmin.x, other.bmin.x);
    atomic_min(&bbox->bmin.y, other.bmin.y);
    atomic_min(&bbox->bmin.z, other.bmin.z);

    atomic_max(&bbox->bmax.x, other.bmax.x);
    atomic_max(&bbox->bmax.y, other.bmax.y);
    atomic_max(&bbox->bmax.z, other.bmax.z);
}

__device__ inline Vec3 shfl_sync(const uint32_t mask, const Vec3& value,
                                 const uint32_t shift) {
    float x = __shfl_sync(mask, value.x, shift);
    float y = __shfl_sync(mask, value.y, shift);
    float z = __shfl_sync(mask, value.z, shift);
    return Vec3(x, y, z);
}

__device__ inline Vec3 shfl_down_sync(const uint32_t mask, const Vec3& value,
                                      const uint32_t shift) {
    float x = __shfl_down_sync(mask, value.x, shift);
    float y = __shfl_down_sync(mask, value.y, shift);
    float z = __shfl_down_sync(mask, value.z, shift);
    return Vec3(x, y, z);
}

__device__ inline AABB shfl_sync(const uint32_t mask, const AABB& bbox,
                                 const uint32_t shift) {
    Point3 bmin = shfl_sync(mask, bbox.bmin, shift);
    Point3 bmax = shfl_sync(mask, bbox.bmax, shift);
    return AABB(bmin, bmax);
}

__device__ inline AABB shfl_down_sync(const uint32_t mask, const AABB& bbox,
                                      const uint32_t shift) {
    Point3 bmin = shfl_down_sync(mask, bbox.bmin, shift);
    Point3 bmax = shfl_down_sync(mask, bbox.bmax, shift);
    return AABB(bmin, bmax);
}

__device__ inline float warp_reduce_sum(const uint32_t mask, const float x) {
    float sum = x;
    sum += __shfl_down_sync(mask, sum, 16);
    sum += __shfl_down_sync(mask, sum, 8);
    sum += __shfl_down_sync(mask, sum, 4);
    sum += __shfl_down_sync(mask, sum, 2);
    sum += __shfl_down_sync(mask, sum, 1);
    return sum;
}

__device__ inline AABB warp_reduce_grow(const uint32_t mask, const AABB& bbox) {
    AABB sum = bbox;
    sum.grow(shfl_down_sync(mask, sum, 16));
    sum.grow(shfl_down_sync(mask, sum, 8));
    sum.grow(shfl_down_sync(mask, sum, 4));
    sum.grow(shfl_down_sync(mask, sum, 2));
    sum.grow(shfl_down_sync(mask, sum, 1));
    return sum;
}

__device__ inline AABB block_reduce_grow(const AABB& bbox) {
    __shared__ AABB shared[WARP_SIZE];  // blocksize <= 1024
    uint32_t lane_id = threadIdx.x & (WARP_SIZE - 1);
    uint32_t warp_id = threadIdx.x / WARP_SIZE;

    AABB sum = warp_reduce_grow(FULL_MASK, bbox);
    if (lane_id == 0) {
        shared[warp_id] = sum;
    }

    __syncthreads();

    if (threadIdx.x < blockDim.x / WARP_SIZE) {
        sum = shared[lane_id];
    } else {
        sum = AABB();
    }

    if (warp_id == 0) {
        sum = warp_reduce_grow(FULL_MASK, sum);
    }

    return sum;
}

template <typename T>
using WorkSlot =
    cuda::atomic_ref<T, cuda::thread_scope_device>;  // T=uint32_t or uint64_t

template <typename T>
__device__ __forceinline__ T load_work_item(T* address) {
    WorkSlot<T> slot(*address);
    return slot.load(cuda::memory_order_acquire);
}

template <typename T>
__device__ __forceinline__ void publish_work_item(T* address, T value) {
    WorkSlot<T> slot(*address);
    slot.store(value, cuda::memory_order_release);
}

__device__ __forceinline__ Vec3 sub_round_up(const Vec3& v1, const Vec3& v2) {
    return Vec3(__fsub_ru(v1.x, v2.x), __fsub_ru(v1.y, v2.y),
                __fsub_ru(v1.z, v2.z));
}
}  // namespace rmx