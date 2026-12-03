#pragma once

#include <cuda_runtime.h>

#include "util/random.h"
#include "util/utils.h"

namespace rmx {

__host__ __device__ inline Vec3 sample_cos_hemisphere(const Vec3& normal,
                                                      Random* rnd) {
    Vec3 w = normal, u, v;
    if (fabs(w.x) > EPS) {
        u = normalize(cross(Vec3(0, 1, 0), w));
    } else {
        u = normalize(cross(Vec3(1, 0, 0), w));
    }
    v = cross(w, u);

    float phi = 2.f * PI * rnd->gen();
    float sin_theta2 = rnd->gen();
    float sin_theta = sqrt(sin_theta2);

    return normalize(u * sin_theta * cos(phi) + v * sin_theta * sin(phi) +
                     w * sqrt(1.f - sin_theta2));
}

struct Lambertian {
    Color color;

    Lambertian(const Color& color) : color(color) {}

    __host__ __device__ __forceinline__ Color eval() const {
        return color * PI_INV;
    }

    __host__ __device__ inline Vec3 sample(const Vec3& normal,
                                           Random* rnd) const {
        return sample_cos_hemisphere(normal, rnd);
    }

    __host__ __device__ inline float sampling_pdf(const Vec3& dir_next,
                                                  const Vec3& normal) const {
        return fabs(dot(dir_next, normal)) * PI_INV;
    }
};
}  // namespace rmx
