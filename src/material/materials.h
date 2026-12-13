#pragma once

#include <cuda_runtime.h>

#include "diffuse.h"
#include "ggx.h"
#include "mixture.h"
#include "specular.h"

namespace rmx {

constexpr uint32_t MATERIAL_NUM = 6;

enum class BxdfType : uint32_t {
    LAMBERTIAN = 0,
    MIRROR = 1,
    GLASS = 2,
    MICROBRDF = 3,
    MICROBTDF = 4,
    MIXTURE = 5
};

union BxdfData {
    Lambertian lambert;
    Mirror mirror;
    Glass glass;
    MicroBrdf ggx_brdf;
    MicroBtdf ggx_btdf;
    MixtureBrdf mixture;

    BxdfData(const Lambertian& lambert) : lambert(lambert) {}
    BxdfData(const Mirror& mirror) : mirror(mirror) {}
    BxdfData(const Glass& glass) : glass(glass) {}
    BxdfData(const MicroBrdf& ggx) : ggx_brdf(ggx) {}
    BxdfData(const MicroBtdf& ggx) : ggx_btdf(ggx) {}
    BxdfData(const MixtureBrdf& mixture) : mixture(mixture) {}
};

struct Bxdf {
    BxdfType type;
    BxdfData data;
    uint64_t hashed_id;

    Color base_color;
    cudaTextureObject_t color_tex;

    Bxdf(const BxdfType type, const BxdfData& data, const uint64_t id,
         const Color& color, const cudaTextureObject_t tex = 0)
        : type(type),
          data(data),
          hashed_id(id),
          base_color(color),
          color_tex(tex) {}

    void cleanup() {
        cudaDestroyTextureObject(color_tex);
        color_tex = 0;
    }

    template <typename T = int>
    __device__ Color eval(const Vec3& wi, const Vec3& wo, const Vec3& normal,
                          const Vec3& geometry_normal, const Vec2& texcoord,
                          const bool into) const {
        Color color = sample_color(texcoord);

        switch (type) {
            case BxdfType::MIRROR: {
                return data.mirror.eval(color, wi, wo, normal, geometry_normal);
            } break;
            case BxdfType::GLASS: {
                return data.glass.eval(color, wi, wo, normal, geometry_normal,
                                       into);
            } break;
            case BxdfType::MICROBRDF: {
                return data.ggx_brdf.eval(color, wi, wo, normal,
                                          geometry_normal);
            } break;
            case BxdfType::MICROBTDF: {
                return data.ggx_btdf.eval(color, wi, wo, normal,
                                          geometry_normal, into);
            } break;
            case BxdfType::MIXTURE: {
                return data.mixture.eval(color, wi, wo, normal,
                                         geometry_normal);
            } break;
            default: {
                // lambertian
                return data.lambert.eval(color, wi, wo, normal,
                                         geometry_normal);
            } break;
        }
    }

    template <>
    __device__ Color eval<Lambertian>(const Vec3& wi, const Vec3& wo,
                                      const Vec3& normal,
                                      const Vec3& geometry_normal,
                                      const Vec2& texcoord,
                                      const bool into) const {
        Color color = sample_color(texcoord);
        return data.lambert.eval(color, wi, wo, normal, geometry_normal);
    }

    template <>
    __device__ Color eval<Mirror>(const Vec3& wi, const Vec3& wo,
                                  const Vec3& normal,
                                  const Vec3& geometry_normal,
                                  const Vec2& texcoord, const bool into) const {
        Color color = sample_color(texcoord);
        return data.mirror.eval(color, wi, wo, normal, geometry_normal);
    }

    template <>
    __device__ Color eval<Glass>(const Vec3& wi, const Vec3& wo,
                                 const Vec3& normal,
                                 const Vec3& geometry_normal,
                                 const Vec2& texcoord, const bool into) const {
        Color color = sample_color(texcoord);
        return data.glass.eval(color, wi, wo, normal, geometry_normal, into);
    }

    template <>
    __device__ Color eval<MicroBrdf>(const Vec3& wi, const Vec3& wo,
                                     const Vec3& normal,
                                     const Vec3& geometry_normal,
                                     const Vec2& texcoord,
                                     const bool into) const {
        Color color = sample_color(texcoord);
        return data.ggx_brdf.eval(color, wi, wo, normal, geometry_normal);
    }

    template <>
    __device__ Color eval<MicroBtdf>(const Vec3& wi, const Vec3& wo,
                                     const Vec3& normal,
                                     const Vec3& geometry_normal,
                                     const Vec2& texcoord,
                                     const bool into) const {
        Color color = sample_color(texcoord);
        return data.ggx_btdf.eval(color, wi, wo, normal, geometry_normal, into);
    }

    template <>
    __device__ Color eval<MixtureBrdf>(const Vec3& wi, const Vec3& wo,
                                       const Vec3& normal,
                                       const Vec3& geometry_normal,
                                       const Vec2& texcoord,
                                       const bool into) const {
        Color color = sample_color(texcoord);
        return data.mixture.eval(color, wi, wo, normal, geometry_normal);
    }

    template <typename T = int>
    __host__ __device__ Vec3 sample(const Vec3& dir_prev, const Vec3& normal,
                                    const bool into, Random* rnd) const {
        switch (type) {
            case BxdfType::MIRROR: {
                return data.mirror.sample(dir_prev, normal);
            } break;
            case BxdfType::GLASS: {
                return data.glass.sample(dir_prev, normal, into, rnd);
            } break;
            case BxdfType::MICROBRDF: {
                return data.ggx_brdf.sample(dir_prev, normal, rnd);
            } break;
            case BxdfType::MICROBTDF: {
                return data.ggx_btdf.sample(dir_prev, normal, into, rnd);
            } break;
            case BxdfType::MIXTURE: {
                return data.mixture.sample(dir_prev, normal, rnd);
            } break;
            default: {
                return data.lambert.sample(normal, rnd);
            } break;
        }
    }

    template <>
    __host__ __device__ Vec3 sample<Lambertian>(const Vec3& dir_prev,
                                                const Vec3& normal,
                                                const bool into,
                                                Random* rnd) const {
        return data.lambert.sample(normal, rnd);
    }

    template <>
    __host__ __device__ Vec3 sample<Mirror>(const Vec3& dir_prev,
                                            const Vec3& normal, const bool into,
                                            Random* rnd) const {
        return data.mirror.sample(dir_prev, normal);
    }

    template <>
    __host__ __device__ Vec3 sample<Glass>(const Vec3& dir_prev,
                                           const Vec3& normal, const bool into,
                                           Random* rnd) const {
        return data.glass.sample(dir_prev, normal, into, rnd);
    }

    template <>
    __host__ __device__ Vec3 sample<MicroBrdf>(const Vec3& dir_prev,
                                               const Vec3& normal,
                                               const bool into,
                                               Random* rnd) const {
        return data.ggx_brdf.sample(dir_prev, normal, rnd);
    }

    template <>
    __host__ __device__ Vec3 sample<MicroBtdf>(const Vec3& dir_prev,
                                               const Vec3& normal,
                                               const bool into,
                                               Random* rnd) const {
        return data.ggx_btdf.sample(dir_prev, normal, into, rnd);
    }

    template <>
    __host__ __device__ Vec3 sample<MixtureBrdf>(const Vec3& dir_prev,
                                                 const Vec3& normal,
                                                 const bool into,
                                                 Random* rnd) const {
        return data.mixture.sample(dir_prev, normal, rnd);
    }

    template <typename T = int>
    __host__ __device__ float sampling_pdf(const Vec3& dir_prev,
                                           const Vec3& dir_next,
                                           const Vec3& normal,
                                           const bool into) const {
        switch (type) {
            case BxdfType::MIRROR: {
                return data.mirror.sampling_pdf();
            } break;
            case BxdfType::GLASS: {
                return data.glass.sampling_pdf(dir_prev, dir_next, normal,
                                               into);
            } break;
            case BxdfType::MICROBRDF: {
                return data.ggx_brdf.sampling_pdf(dir_prev, dir_next, normal);
            } break;
            case BxdfType::MICROBTDF: {
                return data.ggx_btdf.sampling_pdf(dir_prev, dir_next, normal,
                                                  into);
            } break;
            case BxdfType::MIXTURE: {
                return data.mixture.sampling_pdf(dir_prev, dir_next, normal);
            } break;
            default: {
                return data.lambert.sampling_pdf(dir_next, normal);
            } break;
        }
    }

    template <>
    __host__ __device__ float sampling_pdf<Lambertian>(const Vec3& dir_prev,
                                                       const Vec3& dir_next,
                                                       const Vec3& normal,
                                                       const bool into) const {
        return data.lambert.sampling_pdf(dir_next, normal);
    }

    template <>
    __host__ __device__ float sampling_pdf<Mirror>(const Vec3& dir_prev,
                                                   const Vec3& dir_next,
                                                   const Vec3& normal,
                                                   const bool into) const {
        return data.mirror.sampling_pdf();
    }

    template <>
    __host__ __device__ float sampling_pdf<Glass>(const Vec3& dir_prev,
                                                  const Vec3& dir_next,
                                                  const Vec3& normal,
                                                  const bool into) const {
        return data.glass.sampling_pdf(dir_prev, dir_next, normal, into);
    }

    template <>
    __host__ __device__ float sampling_pdf<MicroBrdf>(const Vec3& dir_prev,
                                                      const Vec3& dir_next,
                                                      const Vec3& normal,
                                                      const bool into) const {
        return data.ggx_brdf.sampling_pdf(dir_prev, dir_next, normal);
    }

    template <>
    __host__ __device__ float sampling_pdf<MicroBtdf>(const Vec3& dir_prev,
                                                      const Vec3& dir_next,
                                                      const Vec3& normal,
                                                      const bool into) const {
        return data.ggx_btdf.sampling_pdf(dir_prev, dir_next, normal, into);
    }

    template <>
    __host__ __device__ float sampling_pdf<MixtureBrdf>(const Vec3& dir_prev,
                                                        const Vec3& dir_next,
                                                        const Vec3& normal,
                                                        const bool into) const {
        return data.mixture.sampling_pdf(dir_prev, dir_next, normal);
    }

    __host__ __device__ __forceinline__ bool has_delta() const {
        return type == BxdfType::MIRROR || type == BxdfType::GLASS;
    }

   private:
    __device__ __forceinline__ Color sample_color(const Vec2& texcoord) const {
        if (color_tex > 0) {
            float4 tex_color = tex2D<float4>(color_tex, texcoord.x, texcoord.y);
            return Color(base_color.x * tex_color.x, base_color.y * tex_color.y,
                         base_color.z * tex_color.z);
        } else {
            return base_color;
        }
    }
};
}  // namespace rmx