#pragma once

#include <cuda_runtime.h>

#include "renderer/ray.h"
#include "util/utils.h"

namespace rmx {

struct AABB {
    Point3 bmin, bmax;

    __host__ __device__ AABB() : bmin(INF), bmax(-INF) {}

    __host__ __device__ AABB(const Point3& bmin, const Point3& bmax)
        : bmin(bmin), bmax(bmax) {}

    __host__ __device__ AABB(const Point3& p, const Point3& q,
                             const Point3& r) {
        bmin = vmin(p, vmin(q, r));
        bmax = vmax(p, vmax(q, r));
    }

    __host__ __device__ AABB operator+(const AABB& other) const {
        return AABB(vmin(bmin, other.bmin), vmax(bmax, other.bmax));
    }

    __host__ __device__ inline void grow(const AABB& other) {
        bmin = vmin(bmin, other.bmin);
        bmax = vmax(bmax, other.bmax);
    }

    __host__ __device__ __forceinline__ Point3 get_center() const {
        return (bmin + bmax) * 0.5f;
    }

    __host__ __device__ __forceinline__ float get_area() const {
        Vec3 diff = bmax - bmin;
        return (diff.x * diff.y + diff.y * diff.z + diff.z * diff.x) * 2;
    }

    __host__ __device__ inline AABB fix() const {
        Point3 bmin_ = bmin, bmax_ = bmax;
        for (uint8_t i = 0; i < 3; i++) {
            if (bmin[i] == bmax[i]) {
                bmin_.set(bmin[i] - 0.01, i);
                bmax_.set(bmax[i] + 0.01, i);
            }
        }

        return AABB(bmin_, bmax_);
    }

    __host__ __device__ bool hit(const Ray& ray,
                                 const HitRecord* record) const {
        float tmin = 0.f, tmax = INF;
        for (uint8_t a = 0; a < 3; a++) {
            float d_inv = 1.f / ray.dir[a];
            float t0 = (bmin[a] - ray.org[a]) * d_inv;
            float t1 = (bmax[a] - ray.org[a]) * d_inv;

            if (d_inv < 0.f) {
                swap_float(t0, t1);
            }

            tmin = t0 > tmin ? t0 : tmin;
            tmax = t1 < tmax ? t1 : tmax;
            if (tmax < tmin || record->distance < tmin) {
                return false;
            }
        }

        return true;
    }
};
};  // namespace rmx