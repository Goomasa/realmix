#pragma once

#include <cuda_runtime.h>

#include "material/diffuse.h"
#include "material/specular.h"

namespace rmx {

enum class BxdfType { LAMBERTIAN, MIRROR, Glass };

union BxdfData {
    Lambertian lambert;
    Mirror mirror;
    Glass glass;

    BxdfData(const Lambertian& lambert) : lambert(lambert) {}
    BxdfData(const Mirror& mirror) : mirror(mirror) {}
    BxdfData(const Glass& glass) : glass(glass) {}
};

struct Bxdf {
    BxdfType type;
    BxdfData data;
    uint64_t hashed_id;

    Bxdf(const BxdfType type, const BxdfData& data, const uint64_t id = 0)
        : type(type), data(data), hashed_id(id) {}

    __host__ __device__ Color eval(const Vec3& wi, const Vec3& wo,
                                   const Vec3& normal, const bool into) const {
        switch (type) {
            case BxdfType::MIRROR: {
                return data.mirror.eval(wi, normal);
            } break;
            case BxdfType::Glass: {
                return data.glass.eval(wi, wo, normal, into);
            } break;
            default: {
                // lambertian
                return data.lambert.eval();
            } break;
        }
    }

    __host__ __device__ Vec3 sample(const Vec3& dir_prev, const Vec3& normal,
                                    const bool into, Random* rnd) const {
        switch (type) {
            case BxdfType::MIRROR: {
                return data.mirror.sample(dir_prev, normal);
            } break;
            case BxdfType::Glass: {
                return data.glass.sample(dir_prev, normal, into, rnd);
            } break;
            default: {
                return data.lambert.sample(normal, rnd);
            } break;
        }
    }

    __host__ __device__ float sampling_pdf(const Vec3& dir_prev,
                                           const Vec3& dir_next,
                                           const Vec3& normal,
                                           const bool into) const {
        switch (type) {
            case BxdfType::MIRROR: {
                return data.mirror.sampling_pdf();
            } break;
            case BxdfType::Glass: {
                return data.glass.sampling_pdf(dir_prev, dir_next, normal,
                                               into);
            } break;
            default: {
                return data.lambert.sampling_pdf(dir_next, normal);
            } break;
        }
    }

    __host__ __device__ inline bool has_delta() const {
        if (type == BxdfType::MIRROR || type == BxdfType::Glass) {
            return true;
        } else {
            return false;
        }
    }
};
}  // namespace rmx