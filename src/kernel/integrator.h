#pragma once
#include <cuda_runtime.h>

#include "scene/scene.h"

namespace rmx {

constexpr uint32_t DEPTH = 7;
constexpr uint32_t MAX_DEPTH = 15;

__host__ __device__ inline float roullete_prob(const uint32_t depth) {
    if (depth < DEPTH) {
        return 1.f;
    } else if (depth > MAX_DEPTH) {
        return 0.f;
    } else {
        return 0.8f;
    }
}

__host__ Color cpu_integrate(const HostScene& scene, const Ray& ray,
                             Random* rnd);

__device__ Color megakernel_integrate(DeviceScene* scene, const Ray& ray,
                                      Random* rnd);

__device__ Color bvh_test_integrate(DeviceScene* scene, const Ray& ray,
                                    Random* rnd);
}  // namespace rmx