#include "ggx.h"

namespace rmx {

__host__ __device__ Color MicroBrdf::eval(const Vec3& wi, const Vec3& wo,
                                          const Vec3& normal) const {
    Vec3 wm = normalize(wi + wo);
    float denom = fmax(4 * fabs(dot(wo, normal) * dot(wi, normal)), EPS);
    Color fresnel = schlick_fresnel(color, wi, wm);

    return fresnel * ggx_g2(wi, wo, normal, alpha) * ggx_d(wm, normal, alpha) /
           denom;
}

__host__ __device__ Vec3 MicroBrdf::sample(const Vec3& dir_prev,
                                           const Vec3& normal,
                                           Random* rnd) const {
    Vec3 wm = sample_vndf(dir_prev, normal, alpha, false, rnd);
    return reflection_vec(dir_prev, wm);
}

__host__ __device__ float MicroBrdf::sampling_pdf(const Vec3& dir_prev,
                                                  const Vec3& dir_next,
                                                  const Vec3& normal) const {
    Vec3 wm = normalize(dir_next + dir_prev);
    return ggx_g1(dir_prev, normal, alpha) * ggx_d(wm, normal, alpha) * 0.25f /
           fabs(dot(dir_prev, normal));
}
}  // namespace rmx