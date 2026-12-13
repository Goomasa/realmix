#include "image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <iostream>
#include <vector>

#include "stb/stb_image_write.h"

namespace rmx {

void save_bmp(const std::string& filename, Color* buffer, const uint32_t width,
              const uint32_t height) {
    std::vector<uint8_t> final_buffer(width * height * 3);
    for (uint32_t i = 0; i < width * height; i++) {
        final_buffer[3 * i] = gamma_(buffer[i].x);
        final_buffer[3 * i + 1] = gamma_(buffer[i].y);
        final_buffer[3 * i + 2] = gamma_(buffer[i].z);
    }

    stbi_write_bmp(filename.c_str(), width, height, sizeof(uint8_t) * 3,
                   final_buffer.data());
    std::cout << "saved: " << filename << std::endl;
}
}  // namespace rmx