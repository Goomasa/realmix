#pragma once

#include <cuda_runtime.h>

#include "diffuse.h"
#include "util/random.h"
#include "util/utils.h"

namespace rmx {

__host__ __device__ inline Vec3 reflection_vec(const Vec3& dir_prev,
                                               const Vec3& normal) {
    return normalize(normal * 2.f * dot(normal, dir_prev) - dir_prev);
}

__host__ __device__ inline Vec3 refraction_vec(const Vec3& dir_prev,
                                               const Vec3& normal,
                                               const float ior_prev,
                                               const float ior_next) {
    float r = ior_prev / ior_next, d = dot(dir_prev, normal);
    return normalize(-r * (dir_prev - d * normal) -
                     normal * sqrt(1.f - r * r * (1.f - d * d)));
}

__host__ __device__ inline bool check_refraction(const Vec3& dir_prev,
                                                 const Vec3& normal,
                                                 const float ior_prev,
                                                 const float ior_next) {
    float r = ior_prev / ior_next;
    float d = dot(dir_prev, normal);
    return 1.f - r * r * (1.f - d * d) >= 0.f;
}

__host__ __device__ inline float reflection_prob(const Vec3& dir_prev,
                                                 const Vec3& normal,
                                                 const float ior_prev,
                                                 const float ior_next) {
    Vec3 refraction_dir = refraction_vec(dir_prev, normal, ior_prev, ior_next);

    float a = ior_prev - ior_next, b = ior_prev + ior_next;
    float f0 = (a * a) / (b * b);
    float d = ior_prev > ior_next ? fabs(dot(refraction_dir, normal))
                                  : fabs(dot(dir_prev, normal));
    return f0 + (1.f - f0) * pow(1.f - d, 5);
}

__host__ __device__ inline float schlick_fresnel(const Vec3& dir_prev,
                                                 const Vec3& dir_next,
                                                 const Vec3& normal,
                                                 const float ior_prev,
                                                 const float ior_next) {
    float a = ior_prev - ior_next, b = ior_prev + ior_next;
    float f0 = (a * a) / (b * b);
    float d = ior_prev > ior_next ? fabs(dot(dir_next, normal))
                                  : fabs(dot(dir_prev, normal));
    return f0 + (1.f - f0) * pow(1.f - d, 5);
}

__host__ __device__ inline Color schlick_fresnel(const Color& f0, const Vec3& w,
                                                 const Vec3& normal) {
    return f0 + (Color(1.f) - f0) * pow(1.f - fabs(dot(w, normal)), 5);
}

struct Mirror {
    Color color;
    Mirror(const Color& color) : color(color) {}

    __host__ __device__ inline Color eval(const Vec3& wi, const Vec3& wo,
                                          const Vec3& normal,
                                          const Vec3& geometry_normal) const {
        return check_light_leak(wi, wo, normal, geometry_normal) &&
                       check_block_surface(wi, wo, geometry_normal)
                   ? color / fabs(dot(wi, normal))
                   : 0.f;
    }

    __host__ __device__ inline Vec3 sample(const Vec3& dir_prev,
                                           const Vec3& normal) const {
        return reflection_vec(dir_prev, normal);
    }

    __host__ __device__ __forceinline__ float sampling_pdf() const {
        return 1.f;
    }
};

struct Glass {
    Color color;
    float ior;

    Glass(const Color& color, const float ior) : color(color), ior(ior) {}

    __host__ __device__ Color eval(const Vec3& wi, const Vec3& wo,
                                   const Vec3& normal,
                                   const Vec3& geometry_normal,
                                   const bool into) const {
        float ior_i, ior_o;
        if (into) {
            ior_i = ior, ior_o = 1.f;
        } else {
            ior_i = 1.f, ior_o = ior;
        }

        float reflectance = schlick_fresnel(wo, wi, normal, ior_o, ior_i);
        float ratio = ior_o / ior_i;

        if (dot(wi, normal) < 0.f) {
            // refract
            if (check_light_leak(wi, wo, normal, geometry_normal) &&
                !check_block_surface(wi, wo, geometry_normal)) {
                return ratio * ratio * color * (1.f - reflectance) /
                       fabs(dot(wi, normal));
            } else {
                return 0.f;
            }
        } else {
            bool refractable = check_refraction(wo, normal, ior_o, ior_i);
            reflectance = refractable ? reflectance : 1.f;

            if (check_light_leak(wi, wo, normal, geometry_normal) &&
                check_block_surface(wi, wo, geometry_normal)) {
                return color * reflectance / fabs(dot(wi, normal));
            } else {
                return 0.f;
            }
        }
    }

    __host__ __device__ Vec3 sample(const Vec3& dir_prev, const Vec3& normal,
                                    const bool into, Random* rnd) const {
        float ior_prev, ior_next;
        if (into) {
            ior_prev = 1.f, ior_next = ior;
        } else {
            ior_prev = ior, ior_next = 1.f;
        }

        if (!check_refraction(dir_prev, normal, ior_prev, ior_next)) {
            return reflection_vec(dir_prev, normal);
        }

        float refl_prob = reflection_prob(dir_prev, normal, ior_prev, ior_next);
        if (rnd->gen() < refl_prob) {
            return reflection_vec(dir_prev, normal);
        } else {
            return refraction_vec(dir_prev, normal, ior_prev, ior_next);
        }
    }

    __host__ __device__ float sampling_pdf(const Vec3& dir_prev,
                                           const Vec3& dir_next,
                                           const Vec3& normal,
                                           const bool into) const {
        float ior_prev, ior_next;
        if (into) {
            ior_prev = 1.f, ior_next = ior;
        } else {
            ior_prev = ior, ior_next = 1.f;
        }

        if (dot(dir_next, normal) < 0.f) {
            return 1.f - reflection_prob(dir_prev, normal, ior_prev, ior_next);
        } else {
            if (!check_refraction(dir_prev, normal, ior_prev, ior_next)) {
                return 1.f;
            } else {
                return reflection_prob(dir_prev, normal, ior_prev, ior_next);
            }
        }
    }
};
}  // namespace rmx
