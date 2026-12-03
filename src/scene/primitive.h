#pragma once

#include <cuda_runtime.h>

#include "material/materials.h"
#include "triangle.h"

namespace rmx {

struct Primitive {
    Triangle shape;
    uint32_t bxdf_idx;
    Color emission;
    uint32_t id;

    __host__ __device__ Primitive() {}

    __host__ __device__ Primitive(const Triangle& shape,
                                  const uint32_t bxdf_idx,
                                  const Color& emission, const uint32_t id)
        : shape(shape), bxdf_idx(bxdf_idx), emission(emission), id(id) {}

    __host__ __device__ Primitive(const Triangle& shape, const uint32_t id)
        : shape(shape), id(id) {}

    __host__ __device__ inline void hit(const Ray& ray,
                                        HitRecord* record) const {
        if (id != ray.prev_id && shape.hit(ray, record)) {
            record->id = id;
        }
    }

    __host__ __device__ __forceinline__ bool is_light() const {
        return emission.max() > EPS;
    }
};
}  // namespace rmx