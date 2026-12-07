#pragma once

#include <cstdint>
#include <string>

#include "tinygltf/tiny_gltf_v3.h"

namespace rmx {

int32_t find_attrib_accessor(const tg3_primitive& tg_prim,
                             const std::string& semantic);

const uint8_t* accessor_data(const tg3_model& tg_model,
                             const tg3_accessor& tg_accessor);

uint32_t read_tg_index(const uint8_t* data, uint64_t index, uint32_t stride,
                       int32_t component_type);
}  // namespace rmx