#pragma once

#include <cuda_runtime.h>

#include "ray.h"
#include "util/random.h"
#include "util/utils.h"

namespace rmx {

constexpr float W_SCALE_COEFF = 0.05f;

struct Camera {
    // pinhole camera
    uint32_t resolution_w, resolution_h;
    Vec3 sensor_dir;
    Point3 sensor_center, sensor_corner;
    float sensor_width, sensor_height;

    float pixel_width, pixel_height;
    Vec3 sensor_u, sensor_v;

    Point3 hole_pos;
    float sensitivity;

    Camera() {}

    Camera(const uint32_t reso_w, const uint32_t reso_h, const Vec3& up,
           const Point3& sensor_center, const float sensor_w,
           const Vec3& sensor_dir_, const float sensor_to_hole,
           const float w_scale)
        : resolution_w(reso_w),
          resolution_h(reso_h),
          sensor_dir(normalize(sensor_dir_)),
          sensor_center(sensor_center),
          sensor_width(sensor_w) {
        sensor_height =
            sensor_width * ((float)resolution_h / (float)resolution_w);
        hole_pos = sensor_center + sensor_to_hole * sensor_dir;

        pixel_width = sensor_width / (float)resolution_w;
        pixel_height = sensor_height / (float)resolution_h;

        sensor_u = normalize(cross(sensor_dir, up));
        sensor_v = normalize(cross(sensor_dir, sensor_u));
        sensor_corner = sensor_center - sensor_u * sensor_width * 0.5f -
                        sensor_v * sensor_height * 0.5f;

        sensitivity = w_scale * W_SCALE_COEFF *
                      (sensor_center - hole_pos).len2() /
                      (pixel_width * pixel_width);
    }

    __host__ __device__ inline float get_coefficient(
        const Point3& pixel_pos) const {
        float pixel_area = pixel_width * pixel_height;
        float g_term =
            pow(dot(sensor_dir, normalize(hole_pos - pixel_pos)), 2) /
            (hole_pos - pixel_pos).len2();

        return sensitivity * g_term * pixel_area;
    }

    __host__ __device__ inline Point3 get_pixel_pos(
        const uint32_t px_u, const uint32_t px_v, const uint32_t spx_u,
        const uint32_t spx_v, const uint32_t superpx_num, Random* rnd) const {
        float du = pixel_width *
                   (px_u + ((float)spx_u + rnd->gen()) / (float)superpx_num);
        float dv = pixel_height *
                   (px_v + ((float)spx_v + rnd->gen()) / (float)superpx_num);
        return sensor_corner + sensor_u * du + sensor_v * dv;
    }

    __host__ __device__ __forceinline__ Ray
    get_first_ray(const Point3& pixel_pos) const {
        return Ray(hole_pos, normalize(hole_pos - pixel_pos));
    }
};
}  // namespace rmx