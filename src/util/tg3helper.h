#pragma once

#include <cstdint>
#include <string>

#include "material/materials.h"
#include "scene/texture.h"
#include "tinygltf/tiny_gltf_v3.h"
#include "util/utils.h"

namespace rmx {

int32_t find_attrib_accessor(const tg3_primitive& tg_prim,
                             const std::string& semantic);

const uint8_t* accessor_data(const tg3_model& tg_model,
                             const tg3_accessor& tg_accessor);

uint32_t read_tg_index(const uint8_t* data, uint64_t index, uint32_t stride,
                       int32_t component_type);

bool load_gltf_data(const tg3_model& tg_model, const tg3_primitive& tg_prim,
                    tg3_accessor* accessor, const uint8_t*& data,
                    uint32_t* stride, const std::string& semantic,
                    const int32_t accessor_type);

Mat4 get_transform_mat(const tg3_model& tg_model, const uint32_t node_idx);

Mat4 get_normal_transform_mat(const Mat4& m);

Bxdf load_gltf_material(const tg3_model& tg_model, const tg3_primitive& tg_prim,
                        Color* emission, Texture& texture, const uint64_t id);

void load_gltf_normal_map(const tg3_model& tg_model,
                          const tg3_primitive& tg_prim, Texture& normal_map);
}  // namespace rmx