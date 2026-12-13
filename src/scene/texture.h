#pragma once

#include <vector>

#include "util/cudaUtils.h"

namespace rmx {

struct Texture {
    cudaArray_t array;
    cudaTextureObject_t object;

    Texture() : array(nullptr), object(0) {}

    void create(const uint8_t* pixels, const uint32_t width,
                const uint32_t height, const bool srgb,
                const cudaTextureAddressMode mode) {
        cudaChannelFormatDesc channel_desc = cudaCreateChannelDesc<uchar4>();

        CUDA_CHECK(cudaMallocArray(&array, &channel_desc, width, height));

        CUDA_CHECK(cudaMemcpy2DToArray(
            array, 0, 0, pixels, width * sizeof(uchar4), width * sizeof(uchar4),
            height, cudaMemcpyHostToDevice));

        cudaResourceDesc res_desc{};
        res_desc.resType = cudaResourceTypeArray;
        res_desc.res.array.array = array;

        cudaTextureDesc tex_desc{};
        tex_desc.addressMode[0] = mode;
        tex_desc.addressMode[1] = mode;
        tex_desc.filterMode = cudaFilterModeLinear;
        tex_desc.readMode = cudaReadModeNormalizedFloat;
        tex_desc.normalizedCoords = 1;
        tex_desc.sRGB = srgb;

        CUDA_CHECK(
            cudaCreateTextureObject(&object, &res_desc, &tex_desc, nullptr));
    }
};

struct Textures {
    std::vector<cudaArray_t> arrays;
    std::vector<cudaTextureObject_t> objects;

    inline void push(const Texture& texture) {
        arrays.emplace_back(texture.array);
        objects.emplace_back(texture.object);
    }

    void cleanup() {
        for (auto& array : arrays) {
            CUDA_CHECK(cudaFreeArray(array));
            array = nullptr;
        }

        for (auto& object : objects) {
            CUDA_CHECK(cudaDestroyTextureObject(object));
            object = 0;
        }
    }
};
};  // namespace rmx