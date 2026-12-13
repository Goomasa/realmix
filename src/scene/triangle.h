#pragma once

#include <cuda_runtime.h>

#include "aabb.h"
#include "renderer/ray.h"
#include "util/random.h"

namespace rmx {

struct Vertex {
    Point3 pos;
    Vec3 normal;
    Vec2 texcoord;

    __host__ __device__ Vertex()
        : pos(Point3()), normal(Vec3(1, 0, 0)), texcoord(Vec2(0.5f)) {}

    __host__ __device__ Vertex(const Point3& pos, const Vec3& normal,
                               const Vec2& texcoord = Vec2(0.5f))
        : pos(pos), normal(normal), texcoord(texcoord) {}
};

struct Triangle {
    Vertex p, q, r;
    Vec3 geometry_normal;
    float area;

    __host__ __device__ Triangle() {}

    __host__ __device__ Triangle(const Point3& pos_p, const Point3& pos_q,
                                 const Point3& pos_r) {
        geometry_normal = normalize(cross(pos_q - pos_p, pos_r - pos_p));

        p = Vertex(pos_p, geometry_normal);
        q = Vertex(pos_q, geometry_normal);
        r = Vertex(pos_r, geometry_normal);

        area = cross(pos_q - pos_p, pos_r - pos_p).len() * 0.5f;
    }

    __host__ __device__ Triangle(const Vertex& p, const Vertex& q,
                                 const Vertex& r)
        : p(p), q(q), r(r) {
        geometry_normal = normalize(cross(q.pos - p.pos, r.pos - p.pos));
        area = cross(q.pos - p.pos, r.pos - p.pos).len() * 0.5f;
    }

    __host__ __device__ bool hit(const Ray& ray, HitRecord* record) const {
        float dn = dot(ray.dir, geometry_normal);
        if (!(fabs(dn) >= EPS)) {
            return false;
        }

        float t = dot(geometry_normal, p.pos - ray.org) / dn;
        if (t < 0.f || t > record->distance) {
            return false;
        }

        Point3 hitpoint = ray.org + t * ray.dir;
        Vec3 p_pos = hitpoint - p.pos;
        Vec3 pq = q.pos - p.pos, pr = r.pos - p.pos;

        float u = dot(cross(pr, p_pos), geometry_normal) /
                  dot(cross(pr, pq), geometry_normal);
        float v = dot(cross(pq, p_pos), geometry_normal) /
                  dot(cross(pq, pr), geometry_normal);
        if (u + v > 1.f || u < 0.f || v < 0.f) {
            return false;
        }

        record->distance = t;
        return true;
    }

    __host__ __device__ __forceinline__ float pdf_sample_surface_area() const {
        return 1.f / area;
    }

    __host__ __device__ inline Point3 sample_surface(Random* rnd,
                                                     float* pdf) const {
        float r1 = rnd->gen();
        float r2 = rnd->gen();
        if (r1 + r2 > 1.f) {
            r1 = 1.f - r1;
            r2 = 1.f - r2;
        }

        *pdf *= 1.f / area;
        return p.pos + (q.pos - p.pos) * r1 + (r.pos - p.pos) * r2;
    }

    __host__ __device__ __forceinline__ Vec3
    get_normal(const Point3& pos) const {
        Vec2 uv = get_geometry_uv(pos);
        return normalize((1.f - uv.x - uv.y) * p.normal + uv.x * q.normal +
                         uv.y * r.normal);
    }

    __host__ __device__ __forceinline__ HitpointInfo
    get_hitpoint_info(const HitRecord& record, const Ray& ray) const {
        Point3 pos = ray.org + ray.dir * record.distance;
        Vec2 uv = get_geometry_uv(pos);
        Vec3 normal = normalize((1.f - uv.x - uv.y) * p.normal +
                                uv.x * q.normal + uv.y * r.normal);
        Vec2 texcoord = (1.f - uv.x - uv.y) * p.texcoord + uv.x * q.texcoord +
                        uv.y * r.texcoord;

        return HitpointInfo(pos, normal, geometry_normal, texcoord);
    }

    __host__ __device__ __forceinline__ HitpointInfo
    get_hitpoint_info(const float distance, const Ray& ray) const {
        Point3 pos = ray.org + ray.dir * distance;
        Vec2 uv = get_geometry_uv(pos);
        Vec3 normal = normalize((1.f - uv.x - uv.y) * p.normal +
                                uv.x * q.normal + uv.y * r.normal);
        Vec2 texcoord = (1.f - uv.x - uv.y) * p.texcoord + uv.x * q.texcoord +
                        uv.y * r.texcoord;

        return HitpointInfo(pos, normal, geometry_normal, texcoord);
    }

    __host__ __device__ inline AABB get_bbox() const {
        return AABB(p.pos, q.pos, r.pos).fix();
    }

    __host__ __device__ __forceinline__ Point3 get_center() const {
        return (p.pos + q.pos + r.pos) / 3.f;
    }

   private:
    __host__ __device__ inline Vec2 get_geometry_uv(const Point3& pos) const {
        Vec3 p_pos = pos - p.pos;
        Vec3 pq = q.pos - p.pos, pr = r.pos - p.pos;

        float u = dot(cross(pr, p_pos), geometry_normal) /
                  dot(cross(pr, pq), geometry_normal);
        float v = dot(cross(pq, p_pos), geometry_normal) /
                  dot(cross(pq, pr), geometry_normal);

        return Vec2(u, v);
    }
};

}  // namespace rmx