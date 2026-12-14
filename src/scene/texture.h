#pragma once

#include <vector>

#include "util/cudaUtils.h"
#include "util/image.h"

namespace rmx {

struct Texture {
    cudaArray_t array;
    cudaTextureObject_t object;

    Texture() : array(nullptr), object(0) {}

    void create(const std::string& filename, const bool srgb) {
        uint32_t width, height;
        std::optional<std::vector<uint8_t>> pixels =
            load_image(filename, &width, &height);

        if (!pixels.has_value()) {
            return;
        }

        create_from_pixels(pixels.value().data(), width, height, srgb,
                           cudaAddressModeWrap, cudaAddressModeWrap);
    }

    void create(const uint8_t* buffer, const size_t size, const bool srgb,
                const cudaTextureAddressMode sampler_u,
                const cudaTextureAddressMode sampler_v) {
        uint32_t width, height;
        std::optional<std::vector<uint8_t>> pixels =
            load_image(buffer, size, &width, &height);

        if (!pixels.has_value()) {
            return;
        }

        create_from_pixels(pixels.value().data(), width, height, srgb,
                           sampler_u, sampler_v);
    }

   private:
    void create_from_pixels(const uint8_t* pixels, const uint32_t width,
                            const uint32_t height, const bool srgb,
                            const cudaTextureAddressMode sampler_u,
                            const cudaTextureAddressMode sampler_v) {
        cudaChannelFormatDesc channel_desc = cudaCreateChannelDesc<uchar4>();

        CUDA_CHECK(cudaMallocArray(&array, &channel_desc, width, height));

        CUDA_CHECK(cudaMemcpy2DToArray(
            array, 0, 0, pixels, width * sizeof(uchar4), width * sizeof(uchar4),
            height, cudaMemcpyHostToDevice));

        cudaResourceDesc res_desc{};
        res_desc.resType = cudaResourceTypeArray;
        res_desc.res.array.array = array;

        cudaTextureDesc tex_desc{};
        tex_desc.addressMode[0] = sampler_u;
        tex_desc.addressMode[1] = sampler_v;
        tex_desc.filterMode = cudaFilterModeLinear;
        tex_desc.readMode = cudaReadModeNormalizedFloat;
        tex_desc.normalizedCoords = 1;
        tex_desc.sRGB = srgb;

        CUDA_CHECK(
            cudaCreateTextureObject(&object, &res_desc, &tex_desc, nullptr));
    }
};
};  // namespace rmx