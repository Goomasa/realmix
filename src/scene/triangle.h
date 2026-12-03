#pragma once

#include <cuda_runtime.h>

#include "aabb.h"
#include "renderer/ray.h"
#include "util/random.h"

namespace rmx {

struct Triangle {
    Point3 p, q, r;
    Vec3 normal;
    float area;

    __host__ __device__ Triangle() {}

    __host__ __device__ Triangle(const Vec3& p, const Vec3& q, const Vec3& r)
        : p(p), q(q), r(r) {
        normal = normalize(cross(q - p, r - p));
        area = cross(q - p, r - p).len() * 0.5;
    }

    __host__ __device__ bool hit(const Ray& ray, HitRecord* record) const {
        float dn = dot(ray.dir, normal);
        if (fabs(dn) < EPS) {
            return false;
        }

        float t = dot(normal, p - ray.org) / dn;
        if (t < 0. || t > record->distance) {
            return false;
        }

        Point3 pos = ray.org + t * ray.dir;
        Vec3 p_pos = pos - p;
        Vec3 pq = q - p, pr = r - p;

        float u = dot(cross(pr, p_pos), normal) / dot(cross(pr, pq), normal);
        float v = dot(cross(pq, p_pos), normal) / dot(cross(pq, pr), normal);
        if (u + v > 1.f || u < 0.f || v < 0.f) {
            return false;
        }

        record->distance = t;
        return true;
    }

    __host__ __device__ __forceinline__ float pdf_sample_surface_area() const {
        return 1.f / area;
    }

    __host__ __device__ Point3 sample_surface(Random* rnd, float* pdf) const {
        float r1 = rnd->gen();
        float r2 = rnd->gen();
        if (r1 + r2 > 1.f) {
            r1 = 1.f - r1;
            r2 = 1.f - r2;
        }

        *pdf *= 1.f / area;
        return p + (q - p) * r1 + (r - p) * r2;
    }

    __host__ __device__ __forceinline__ HitpointInfo
    get_hitpoint_info(const HitRecord& record, const Ray& ray) const {
        Point3 pos = ray.org + ray.dir * record.distance;
        return HitpointInfo(pos, normal);
    }

    __host__ __device__ __forceinline__ HitpointInfo
    get_hitpoint_info(const float distance, const Ray& ray) const {
        Point3 pos = ray.org + ray.dir * distance;
        return HitpointInfo(pos, normal);
    }

    __host__ __device__ __forceinline__ Vec3 get_normal() const {
        return normal;
    }

    __host__ __device__ inline AABB get_bbox() const {
        return AABB(p, q, r).fix();
    }

    __host__ __device__ __forceinline__ Point3 get_center() const {
        return (p + q + r) / 3.f;
    }
};

}  // namespace rmx