#include "image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_TGA
#define STBI_NO_PSD
#define STBI_NO_GIF
#define STBI_NO_PIC
#define STBI_NO_PNM

#include <filesystem>
#include <iostream>

#include "stb/stb_image.h"
#include "stb/stb_image_write.h"

namespace rmx {

constexpr uint32_t RESOLUTION_MAX = 16384;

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

std::optional<std::vector<uint8_t>> load_image(const std::string& filename,
                                               uint32_t* width,
                                               uint32_t* height) {
    std::filesystem::path project_dir = ".";
    std::filesystem::path tmp_path = filename;
    std::string filepath = tmp_path.filename().string();
    for (const auto& entry :
         std::filesystem::recursive_directory_iterator(project_dir)) {
        if (entry.is_regular_file() && entry.path().filename() == filename) {
            filepath = entry.path().string();
        }
    }

    int channels, w, h;
    if (stbi_is_hdr(filepath.c_str())) {
        return std::nullopt;
    }

    // png, jpeg
    unsigned char* rgb_data = stbi_load(filepath.c_str(), &w, &h, &channels, 3);
    if (!rgb_data || w > RESOLUTION_MAX || h > RESOLUTION_MAX || w < 0 ||
        h < 0) {
        return std::nullopt;
    }

    *width = w, *height = h;
    std::vector<uint8_t> rgba_data(w * h * 4);
    for (uint32_t i = 0; i < w * h; i++) {
        rgba_data[4 * i] = static_cast<uint8_t>(rgb_data[3 * i]);
        rgba_data[4 * i + 1] = static_cast<uint8_t>(rgb_data[3 * i + 1]);
        rgba_data[4 * i + 2] = static_cast<uint8_t>(rgb_data[3 * i + 2]);
        rgba_data[4 * i + 3] = UINT8_MAX;
    }

    std::cout << "loaded: " << filepath << std::endl;
    return rgba_data;
}

std::optional<std::vector<uint8_t>> load_image(const uint8_t* buffer,
                                               const size_t size,
                                               uint32_t* width,
                                               uint32_t* height) {
    int channels, w, h;
    unsigned char* rgb_data =
        stbi_load_from_memory(buffer, size, &w, &h, &channels, 3);
    if (!rgb_data || w > RESOLUTION_MAX || h > RESOLUTION_MAX || w < 0 ||
        h < 0) {
        return std::nullopt;
    }

    *width = w, *height = h;
    std::vector<uint8_t> rgba_data(w * h * 4);
    for (uint32_t i = 0; i < w * h; i++) {
        rgba_data[4 * i] = static_cast<uint8_t>(rgb_data[3 * i]);
        rgba_data[4 * i + 1] = static_cast<uint8_t>(rgb_data[3 * i + 1]);
        rgba_data[4 * i + 2] = static_cast<uint8_t>(rgb_data[3 * i + 2]);
        rgba_data[4 * i + 3] = UINT8_MAX;
    }

    return rgba_data;
}
}  // namespace rmx