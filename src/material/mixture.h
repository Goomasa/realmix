#pragma once

#include "diffuse.h"
#include "ggx.h"

namespace rmx {

struct MixtureBrdf {
    Color color;
    float metallic;
    float specular;
    float alpha;

    MixtureBrdf(const Color& color, const float metallic, const float specular,
                const float roughness)
        : color(color),
          metallic(clamp01(metallic)),
          specular(clamp01(specular)),
          alpha(clamp(roughness * roughness, 0.001f, 1.f)) {
        diffuse_prob = (1.f - metallic) / (2.f - metallic);
    }

    __host__ __device__ Color eval(const Vec3& wi, const Vec3& wo,
                                   const Vec3& normal,
                                   const Vec3& geometry_normal) const {
        Vec3 wm = normalize(wi + wo);
        float denom = fmax(4 * fabs(dot(wo, normal) * dot(wi, normal)), EPS);
        Color fresnel = schlick_fresnel(fs0(color), wi, wm);

        Color f_ggx = fresnel * ggx_g2(wi, wo, normal, alpha) *
                      ggx_d(wm, normal, alpha) / denom;
        Color f_diff = color * PI_INV;

        if (check_light_leak(wi, wo, normal, geometry_normal) &&
            check_block_surface(wi, wo, geometry_normal)) {
            return (1.f - metallic) * f_diff + f_ggx;
        } else {
            return 0.f;
        }
    }

    __host__ __device__ Vec3 sample(const Vec3& dir_prev, const Vec3& normal,
                                    Random* rnd) const {
        if (sample_diffuse(rnd)) {
            return sample_cos_hemisphere(normal, rnd);
        } else {
            Vec3 wm = sample_vndf(dir_prev, normal, alpha, false, rnd);
            return wm == INVALID_VEC ? INVALID_VEC
                                     : reflection_vec(dir_prev, wm);
        }
    }

    __host__ __device__ float sampling_pdf(const Vec3& dir_prev,
                                           const Vec3& dir_next,
                                           const Vec3& normal) const {
        Vec3 wm = normalize(dir_next + dir_prev);
        float pdf_ggx = ggx_g1(dir_prev, normal, alpha) *
                        ggx_d(wm, normal, alpha) * 0.25f /
                        fabs(dot(dir_prev, normal));
        float pdf_diff = fabs(dot(dir_next, normal)) * PI_INV;

        return diffuse_prob * pdf_diff + (1.f - diffuse_prob) * pdf_ggx;
    }

   private:
    float diffuse_prob;

    __host__ __device__ __forceinline__ bool sample_diffuse(Random* rnd) const {
        return rnd->gen() < diffuse_prob;
    }

    __host__ __device__ inline Color fs0(const Color& color) const {
        float t = 0.08f * specular;
        return metallic * color + (1.f - metallic) * Vec3(t);
    }
};
}  // namespace rmx