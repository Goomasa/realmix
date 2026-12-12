#pragma once

#include "specular.h"

namespace rmx {

__host__ __device__ inline float ggx_lambda(const Vec3& w, const Vec3& n,
                                            const float alpha) {
    float tan_theta2 = 1.f / pow(dot(w, n), 2) - 1.f;
    return (-1 + sqrt(1 + alpha * alpha * tan_theta2)) * 0.5f;
}

__host__ __device__ inline float ggx_g1(const Vec3& w, const Vec3& n,
                                        const float alpha) {
    return 1.f / (1 + ggx_lambda(w, n, alpha));
}

__host__ __device__ inline float ggx_g2(const Vec3& wi, const Vec3& wo,
                                        const Vec3& n, const float alpha) {
    return 1.f / (1 + ggx_lambda(wi, n, alpha) + ggx_lambda(wo, n, alpha));
}

__host__ __device__ inline float ggx_d(const Vec3& wm, const Vec3& n,
                                       const float alpha) {
    float cos_theta2 = pow(dot(wm, n), 2);
    float tan_theta2 = 1.f / cos_theta2 - 1;
    float tmp1 = PI * pow(alpha * cos_theta2, 2);
    float tmp2 = 1 + tan_theta2 / (alpha * alpha);
    return 1.f / (tmp1 * tmp2 * tmp2);
}

__host__ __device__ inline Vec3 sample_vndf(const Vec3& dir_prev,
                                            const Vec3& normal,
                                            const float alpha,
                                            const bool is_refract,
                                            Random* rnd) {
    Vec3 w = normal;
    Vec3 u = fabs(w.x) > EPS ? normalize(cross(Vec3(0, 1, 0), w))
                             : normalize(cross(Vec3(1, 0, 0), w));
    Vec3 v = cross(w, u);

    Vec3 ve = Vec3(dot(u, dir_prev), dot(v, dir_prev), dot(normal, dir_prev));
    Vec3 vh = normalize(Vec3(alpha * ve.x, alpha * ve.y, ve.z));

    float phi = 2.f * PI * rnd->gen();
    float z = fma((1.f - rnd->gen()), (1.f + vh.z), -vh.z);
    float sin_theta = sqrt(clamp01(1.f - z * z));
    float x = sin_theta * cos(phi);
    float y = sin_theta * sin(phi);
    Vec3 c = Vec3(x, y, z);
    Vec3 h = c + vh;

    Vec3 wm_tmp = Vec3(alpha * h.x, alpha * h.y, h.z);
    Vec3 wm = normalize(u * wm_tmp.x + v * wm_tmp.y + w * wm_tmp.z);

    if (is_refract || dot(reflection_vec(dir_prev, wm), normal) > 0.f) {
        return wm;
    } else {
        return INVALID_VEC;
    }
}

__host__ __device__ inline float ggx_vndf(const Vec3& dir_prev, const Vec3& wm,
                                          const Vec3& normal,
                                          const float alpha) {
    return ggx_g1(dir_prev, normal, alpha) * fabs(dot(dir_prev, wm)) *
           ggx_d(wm, normal, alpha) / fmax(fabs(dot(dir_prev, normal)), EPS);
}

struct MicroBrdf {
    Color color;
    float alpha;

    MicroBrdf(const Color& color, const float roughness)
        : color(color), alpha(clamp(roughness * roughness, 0.001f, 1.f)) {}

    __host__ __device__ Color eval(const Vec3& wi, const Vec3& wo,
                                   const Vec3& normal,
                                   const Vec3& geometry_normal) const;

    __host__ __device__ Vec3 sample(const Vec3& dir_prev, const Vec3& normal,
                                    Random* rnd) const;

    __host__ __device__ float sampling_pdf(const Vec3& dir_prev,
                                           const Vec3& dir_next,
                                           const Vec3& normal) const;
};

struct MicroBtdf {
    Color color;
    float alpha;
    float ior;

    MicroBtdf(const Color& color, const float roughness, const float ior)
        : color(color),
          alpha(clamp(roughness * roughness, 0.001f, 1.f)),
          ior(ior) {}

    __host__ __device__ Color eval(const Vec3& wi, const Vec3& wo,
                                   const Vec3& normal,
                                   const Vec3& geometry_normal,
                                   const bool into) const;

    __host__ __device__ Vec3 sample(const Vec3& dir_prev, const Vec3& normal,
                                    const bool into, Random* rnd) const;

    __host__ __device__ float sampling_pdf(const Vec3& dir_prev,
                                           const Vec3& dir_next,
                                           const Vec3& normal,
                                           const bool into) const;

   private:
    __host__ __device__ inline float ggx_j(const Vec3& dir_prev,
                                           const Vec3& dir_next, const Vec3& wm,
                                           const float ior_prev,
                                           const float ior_next) const {
        float r = ior_next / ior_prev;
        float denom = pow(dot(dir_next, wm) * r + dot(dir_prev, wm), 2);
        return fabs(dot(dir_next, wm)) * r * r / denom;
    }

    __host__ __device__ inline Vec3 get_half_vec(const Vec3& dir_prev,
                                                 const Vec3& dir_next,
                                                 const float ior_prev,
                                                 const float ior_next) const {
        float r = ior_next / ior_prev;
        return -1.f * normalize(dir_prev + r * dir_next);
    }
};
}  // namespace rmx