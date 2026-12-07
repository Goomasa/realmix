#pragma once

#include <cuda_runtime.h>
#include <stdio.h>

#include <cmath>
#include <cstdint>

#include "cudaUtils.h"

namespace rmx {

constexpr float PI = 3.1415927f;
constexpr float PI_INV = 1.0f / PI;
constexpr float INF = 1e30f;
constexpr float EPS = 1e-6f;
constexpr uint32_t INVALID_IDX = UINT32_MAX;

__host__ __device__ __forceinline__ float float_min(const float f1,
                                                    const float f2) {
    return f1 < f2 ? f1 : f2;
}

__host__ __device__ __forceinline__ float float_max(const float f1,
                                                    const float f2) {
    return f1 > f2 ? f1 : f2;
}

struct Vec2 {
    float x, y;

    __host__ __device__ Vec2() : x(0), y(0) {}

    __host__ __device__ Vec2(const float c) : x(c), y(c) {}

    __host__ __device__ Vec2(const float x, const float y) : x(x), y(y) {}

    __host__ __device__ inline Vec2 operator+(const Vec2& v) const {
        return Vec2(x + v.x, y + v.y);
    }

    __host__ __device__ inline Vec2 operator-(const Vec2& v) const {
        return Vec2(x - v.x, y - v.y);
    }

    __host__ __device__ inline Vec2 operator*(const float d) const {
        return Vec2(x * d, y * d);
    }

    __host__ __device__ inline Vec2 operator/(const float d) const {
        return Vec2(x / d, y / d);
    }

    __host__ __device__ inline Vec2 operator*(const Vec2& v) const {
        return Vec2(x * v.x, y * v.y);
    }

    __host__ __device__ inline Vec2 operator/(const Vec2& v) const {
        return Vec2(x / v.x, y / v.y);
    }

    __host__ __device__ inline float operator[](const uint8_t i) const {
        return (&x)[i];
    }
};

__host__ __device__ inline Vec2 operator*(const float d, const Vec2& v) {
    return v * d;
}

struct Vec3 {
    float x, y, z;

    __host__ __device__ Vec3() : x(0), y(0), z(0) {}

    __host__ __device__ Vec3(const float c) : x(c), y(c), z(c) {}

    __host__ __device__ Vec3(const float x, const float y, const float z)
        : x(x), y(y), z(z) {}

    __host__ __device__ inline Vec3 operator+(const Vec3& v) const {
        return Vec3(x + v.x, y + v.y, z + v.z);
    }

    __host__ __device__ inline Vec3 operator-(const Vec3& v) const {
        return Vec3(x - v.x, y - v.y, z - v.z);
    }

    __host__ __device__ inline Vec3 operator*(const float d) const {
        return Vec3(x * d, y * d, z * d);
    }

    __host__ __device__ inline Vec3 operator/(const float d) const {
        return Vec3(x / d, y / d, z / d);
    }

    __host__ __device__ inline Vec3 operator*(const Vec3& v) const {
        return Vec3(x * v.x, y * v.y, z * v.z);
    }

    __host__ __device__ inline Vec3 operator/(const Vec3& v) const {
        return Vec3(x / v.x, y / v.y, z / v.z);
    }

    __host__ __device__ inline float operator[](const uint8_t i) const {
        // i=0,1,2
        return (&x)[i];
    }

    __host__ __device__ inline float len2() const {
        return x * x + y * y + z * z;
    }

    __host__ __device__ inline float len() const {
        return std::sqrt(this->len2());
    }

    __host__ __device__ inline void display() const {
        printf("%f, %f, %f\n", x, y, z);
    }

    __host__ __device__ inline float max() const {
        return float_max(x, float_max(y, z));
    }

    __host__ __device__ inline float min() const {
        return float_min(x, float_min(y, z));
    }

    __host__ __device__ inline bool is_nan() const {
        return x != x || y != y || z != z;
    }

    __host__ __device__ inline bool is_lezero() const {
        return x <= 0 && y <= 0 && z <= 0;
    }

    __host__ __device__ inline float sum() const { return x + y + z; }

    __host__ __device__ inline void set(const float d, const uint8_t i) {
        (&x)[i] = d;
    }
};

__host__ __device__ inline Vec3 operator*(const float d, const Vec3& v) {
    return v * d;
}

__host__ __device__ inline bool operator==(const Vec3& v1, const Vec3& v2) {
    return v1.x == v2.x && v1.y == v2.y && v1.z == v2.z;
}

__host__ __device__ inline Vec3 normalize(const Vec3& v) {
    return v / (v.len());
}

__host__ __device__ inline float dot(const Vec3& v1, const Vec3& v2) {
    return v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;
}

__host__ __device__ inline Vec3 cross(const Vec3& v1, const Vec3& v2) {
    return Vec3(v1.y * v2.z - v1.z * v2.y, v1.z * v2.x - v1.x * v2.z,
                v1.x * v2.y - v1.y * v2.x);
}

__host__ __device__ inline Vec3 vmin(const Vec3& v1, const Vec3& v2) {
    return Vec3(float_min(v1.x, v2.x), float_min(v1.y, v2.y),
                float_min(v1.z, v2.z));
}

__host__ __device__ inline Vec3 vmax(const Vec3& v1, const Vec3& v2) {
    return Vec3(float_max(v1.x, v2.x), float_max(v1.y, v2.y),
                float_max(v1.z, v2.z));
}

using Point3 = Vec3;
using Color = Vec3;

#define INVALID_VEC Vec3(-1.f * INF)

__host__ __device__ inline bool is_valid_color(const Color v) {
    if (v.is_nan() || v == INVALID_VEC) {
        return false;
    }
    if (v.x < 0 || v.y < 0 || v.z < 0) {
        return false;
    }

    return true;
}

__host__ __device__ inline float clamp01(const float x) {
    return float_min(1, float_max(x, 0));
}

__host__ __device__ inline float clamp(const float x, const float min_,
                                       const float max_) {
    return float_min(max_, float_max(x, min_));
}

__host__ __device__ inline void swap_float(float& f0, float& f1) {
    float tmp = f0;
    f0 = f1;
    f1 = tmp;
}

struct Vec3SOA {
    float *xs, *ys, *zs;

    Vec3SOA() : xs(nullptr), ys(nullptr), zs(nullptr) {}

    Vec3SOA(const uint32_t num) {
        cuda_malloc<float>(&xs, sizeof(float) * num);
        cuda_malloc<float>(&ys, sizeof(float) * num);
        cuda_malloc<float>(&zs, sizeof(float) * num);
    }

    void cleanup() {
        cuda_free(xs);
        cuda_free(ys);
        cuda_free(zs);
    }

    __host__ __device__ Vec3 operator[](const uint32_t i) const {
        return Vec3(xs[i], ys[i], zs[i]);
    }

    __host__ __device__ void set(const Vec3& v, const uint32_t i) {
        xs[i] = v.x;
        ys[i] = v.y;
        zs[i] = v.z;
    }
};

using Point3SOA = Vec3SOA;
using ColorSOA = Vec3SOA;

}  // namespace rmx