#pragma once

#include <cuda_runtime.h>

#include "util/cudaUtils.h"
#include "util/utils.h"

namespace rmx {

struct Ray {
    Point3 org;
    Vec3 dir;
    uint32_t prev_id;

    __host__ __device__ Ray(const Point3& org, const Vec3& dir,
                            const uint32_t prev_id = INVALID_IDX)
        : org(org), dir(dir), prev_id(prev_id) {}
};

struct RaySOA {
    Point3SOA orgs;
    Vec3SOA dirs;
    uint32_t* prev_ids;

    RaySOA() : prev_ids(nullptr) {}

    RaySOA(const uint32_t num) {
        orgs = Point3SOA(num);
        dirs = Vec3SOA(num);
        cuda_malloc<uint32_t>(&prev_ids, sizeof(uint32_t) * num);
    }

    void cleanup() {
        orgs.cleanup();
        dirs.cleanup();
        cuda_free(prev_ids);
    }

    __host__ __device__ Ray operator[](const uint32_t i) const {
        return Ray(orgs[i], dirs[i], prev_ids[i]);
    }

    __host__ __device__ void set(const Ray& ray, const uint32_t i) {
        orgs.set(ray.org, i);
        dirs.set(ray.dir, i);
        prev_ids[i] = ray.prev_id;
    }
};

struct HitRecord {
    float distance;
    uint32_t id;

    __host__ __device__ HitRecord(const float d = INF)
        : distance(d), id(INVALID_IDX) {}

    __host__ __device__ inline void reset(const float d = INF) {
        distance = d;
        id = INVALID_IDX;
    }
};

struct HitpointInfo {
    Point3 hitpoint;
    Vec3 normal;
    Vec3 geometry_normal;
    Vec2 texcoord;

    __host__ __device__ HitpointInfo(const Point3& pos, const Vec3& normal,
                                     const Vec3& geom_normal,
                                     const Vec2& texcoord)
        : hitpoint(pos),
          normal(normal),
          geometry_normal(geom_normal),
          texcoord(texcoord) {}
};
}  // namespace rmx
