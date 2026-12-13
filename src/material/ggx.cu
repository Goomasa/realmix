#include "ggx.h"

namespace rmx {

__host__ __device__ Color MicroBrdf::eval(const Color& color, const Vec3& wi,
                                          const Vec3& wo, const Vec3& normal,
                                          const Vec3& geometry_normal) const {
    Vec3 wm = normalize(wi + wo);
    float denom = float_max(4.f * fabs(dot(wo, normal) * dot(wi, normal)), EPS);
    Color fresnel = schlick_fresnel(color, wi, wm);

    if (check_light_leak(wi, wo, normal, geometry_normal) &&
        check_block_surface(wi, wo, geometry_normal)) {
        return fresnel * ggx_g2(wi, wo, normal, alpha) *
               ggx_d(wm, normal, alpha) / denom;
    } else {
        return 0.f;
    }
}

__host__ __device__ Vec3 MicroBrdf::sample(const Vec3& dir_prev,
                                           const Vec3& normal,
                                           Random* rnd) const {
    Vec3 wm = sample_vndf(dir_prev, normal, alpha, false, rnd);
    return wm == INVALID_VEC ? INVALID_VEC : reflection_vec(dir_prev, wm);
}

__host__ __device__ float MicroBrdf::sampling_pdf(const Vec3& dir_prev,
                                                  const Vec3& dir_next,
                                                  const Vec3& normal) const {
    Vec3 wm = normalize(dir_next + dir_prev);
    return ggx_g1(dir_prev, normal, alpha) * ggx_d(wm, normal, alpha) * 0.25f /
           fabs(dot(dir_prev, normal));
}

__host__ __device__ Color MicroBtdf::eval(const Color& color, const Vec3& wi,
                                          const Vec3& wo, const Vec3& normal,
                                          const Vec3& geometry_normal,
                                          const bool into) const {
    float ior_i, ior_o;
    if (into) {
        ior_i = ior, ior_o = 1.f;
    } else {
        ior_i = 1.f, ior_o = ior;
    }

    float ratio = ior_o / ior_i;

    if (dot(normal, wi) < 0.f) {
        // refract
        Vec3 wm = get_half_vec(wo, wi, ior_o, ior_i);
        float reflectance = schlick_fresnel(wo, wi, wm, ior_o, ior_i);

        float c = fabs(dot(wi, wm) * dot(wo, wm)) /
                  fabs(dot(wi, normal) * dot(wo, normal));
        float denom = float_max(pow(dot(wi, wm) + ratio * dot(wo, wm), 2), EPS);

        if (check_light_leak(wi, wo, normal, geometry_normal) &&
            !check_block_surface(wi, wo, geometry_normal)) {
            return color * c * (1.f - reflectance) *
                   ggx_g2(wi, wo, normal, alpha) * ggx_d(wm, normal, alpha) *
                   ratio * ratio / denom;
        } else {
            return 0.f;
        }
    } else {
        // reflect
        Vec3 wm = normalize(wi + wo);
        float reflectance = schlick_fresnel(wo, wi, wm, ior_o, ior_i);

        bool is_refract = check_refraction(wo, wm, ior_o, ior_i);
        reflectance = is_refract ? reflectance : 1.f;
        float denom =
            float_max(4 * fabs(dot(wo, normal) * dot(wi, normal)), EPS);

        if (check_light_leak(wi, wo, normal, geometry_normal) &&
            check_block_surface(wi, wo, geometry_normal)) {
            return color * reflectance * ggx_g2(wi, wo, normal, alpha) *
                   ggx_d(wm, normal, alpha) / denom;
        } else {
            return 0.f;
        }
    }
}

__host__ __device__ Vec3 MicroBtdf::sample(const Vec3& dir_prev,
                                           const Vec3& normal, const bool into,
                                           Random* rnd) const {
    float ior_prev, ior_next;
    if (into) {
        ior_prev = 1.f, ior_next = ior;
    } else {
        ior_prev = ior, ior_next = 1.f;
    }

    Vec3 wm = sample_vndf(dir_prev, normal, alpha, true, rnd);
    float refl_prob = reflection_prob(dir_prev, wm, ior_prev, ior_next);
    refl_prob =
        check_refraction(dir_prev, wm, ior_prev, ior_next) ? refl_prob : 1.f;

    if (rnd->gen() < refl_prob) {
        Vec3 reflection_dir = reflection_vec(dir_prev, wm);
        return dot(reflection_dir, normal) < 0.f ? INVALID_VEC : reflection_dir;
    } else {
        return refraction_vec(dir_prev, wm, ior_prev, ior_next);
    }
}

__host__ __device__ float MicroBtdf::sampling_pdf(const Vec3& dir_prev,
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
        // refract
        Vec3 wm = get_half_vec(dir_prev, dir_next, ior_prev, ior_next);

        return (1.f - reflection_prob(dir_prev, wm, ior_prev, ior_next)) *
               ggx_vndf(dir_prev, wm, normal, alpha) *
               ggx_j(dir_prev, dir_next, wm, ior_prev, ior_next);
    } else {
        // reflect
        Vec3 wm = normalize(dir_next + dir_prev);

        if (!check_refraction(dir_prev, wm, ior_prev, ior_next)) {
            return ggx_g1(dir_prev, normal, alpha) * ggx_d(wm, normal, alpha) *
                   0.25f / fabs(dot(dir_prev, normal));
        } else {
            return reflection_prob(dir_prev, wm, ior_prev, ior_next) *
                   ggx_g1(dir_prev, normal, alpha) * ggx_d(wm, normal, alpha) *
                   0.25f / fabs(dot(dir_prev, normal));
        }
    }
}
}  // namespace rmx