#pragma once

#include <optional>
#include <string>
#include <vector>

#include "cudaUtils.h"
#include "utils.h"

namespace rmx {

constexpr float GAMMAV = 1.f / 2.2f;

inline uint8_t gamma_(const float x) {
    float color = pow(clamp01(x), GAMMAV) * 255 + 0.5f;
    return static_cast<uint8_t>(color);
}

void save_bmp(const std::string& filename, Color* buffer, const uint32_t width,
              const uint32_t height);

struct ImageBuffer {
    Color *host_buffer, *device_buffer;
    uint32_t pixel_num;

    ImageBuffer(const uint32_t pixel_num) : pixel_num(pixel_num) {
        host_buffer = (Color*)malloc(sizeof(Color) * pixel_num);
        cuda_malloc<Color>(&device_buffer, sizeof(Color) * pixel_num);
        cuda_memset(device_buffer, 0, sizeof(Color) * pixel_num);
    }

    ~ImageBuffer() {
        free(host_buffer);
        cuda_free(device_buffer);
    }

    void write_bmp(const std::string& filename, const uint32_t width,
                   const uint32_t height) const {
        cuda_memcpy(host_buffer, device_buffer, sizeof(Color) * pixel_num,
                    cudaMemcpyDeviceToHost);
        save_bmp(filename, host_buffer, width, height);
    }
};

std::optional<std::vector<uint8_t>> load_image(const std::string& filename,
                                               uint32_t* width,
                                               uint32_t* height);

std::optional<std::vector<uint8_t>> load_image(const uint8_t* buffer,
                                               const size_t size,
                                               uint32_t* width,
                                               uint32_t* height);
}  // namespace rmx
