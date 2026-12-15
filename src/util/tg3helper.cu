#include "tg3helper.h"

namespace rmx {

int32_t find_attrib_accessor(const tg3_primitive& tg_prim,
                             const std::string& semantic) {
    for (uint32_t i = 0; i < tg_prim.attributes_count; i++) {
        const tg3_str_int_pair& tg_attrib = tg_prim.attributes[i];

        if (tg_attrib.key.len == semantic.size() &&
            std::memcmp(tg_attrib.key.data, semantic.data(), semantic.size()) ==
                0) {
            return tg_attrib.value;
        }
    }
    return TG3_INDEX_NONE;
}

const uint8_t* accessor_data(const tg3_model& tg_model,
                             const tg3_accessor& tg_accessor) {
    if (tg_accessor.buffer_view == TG3_INDEX_NONE) {
        return nullptr;
    }

    const tg3_buffer_view& view =
        tg_model.buffer_views[tg_accessor.buffer_view];
    const tg3_buffer& buffer = tg_model.buffers[view.buffer];

    return buffer.data.data + view.byte_offset + tg_accessor.byte_offset;
}

uint32_t read_tg_index(const uint8_t* data, uint64_t index, uint32_t stride,
                       int32_t component_type) {
    const uint8_t* p = data + index * stride;

    switch (component_type) {
        case TG3_COMPONENT_TYPE_UNSIGNED_BYTE:
            return *p;

        case TG3_COMPONENT_TYPE_UNSIGNED_SHORT: {
            uint16_t value;
            std::memcpy(&value, p, sizeof(value));
            return value;
        }

        case TG3_COMPONENT_TYPE_UNSIGNED_INT: {
            uint32_t value;
            std::memcpy(&value, p, sizeof(value));
            return value;
        }

        default:
            return UINT32_MAX;
    }
}

bool load_gltf_data(const tg3_model& tg_model, const tg3_primitive& tg_prim,
                    tg3_accessor* accessor, const uint8_t*& data,
                    uint32_t* stride, const std::string& semantic,
                    const int32_t accessor_type) {
    int32_t accessor_idx = find_attrib_accessor(tg_prim, semantic);
    if (accessor_idx == TG3_INDEX_NONE) {
        return false;
    }

    *accessor = tg_model.accessors[accessor_idx];
    if (accessor->component_type != TG3_COMPONENT_TYPE_FLOAT ||
        accessor->type != accessor_type) {
        return false;
    }

    data = accessor_data(tg_model, *accessor);
    if (!data) {
        return false;
    }

    const tg3_buffer_view& tg_position_view =
        tg_model.buffer_views[accessor->buffer_view];
    *stride = tg_position_view.byte_stride != 0 ? tg_position_view.byte_stride
                                                : *stride;
    return true;
}

Mat4 get_node_transform_mat(const tg3_node& node) {
    Mat4 m = Mat4();
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            m.e[row][col] = node.matrix[col * 4 + row];
        }
    }

    if (m != Mat4()) {
        return m;
    }

    Mat4 tm, sm, rm;

    tm = translation_mat(node.translation[0], node.translation[1],
                         node.translation[2]);

    rm = rotation_mat(node.rotation[0], node.rotation[1], node.rotation[2],
                      node.rotation[3]);

    sm = scale_mat(node.scale[0], node.scale[1], node.scale[2]);

    return tm * rm * sm;
}

Mat4 get_transform_mat(const tg3_model& tg_model, const uint32_t node_idx) {
    Mat4 m = get_node_transform_mat(tg_model.nodes[node_idx]);

    for (uint32_t i = 0; i < tg_model.nodes_count; i++) {
        tg3_node parent = tg_model.nodes[i];
        if (parent.children_count <= 0) {
            continue;
        }

        for (uint32_t j = 0; j < parent.children_count; j++) {
            if (parent.children[j] == node_idx) {
                m = get_transform_mat(tg_model, i) * m;
            }
        }
    }

    return m;
}

Mat4 get_normal_transform_mat(const Mat4& m) {
    float a = m.e[0][0], b = m.e[0][1], c = m.e[0][2];
    float d = m.e[1][0], e = m.e[1][1], f = m.e[1][2];

    float g = m.e[2][0], h = m.e[2][1], i = m.e[2][2];

    float det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);

    if (fabs(det) < EPS) {
        return m;
    }

    float inv_det = 1.f / det;
    Mat4 inv = Mat4();

    inv.e[0][0] = (e * i - f * h) * inv_det;
    inv.e[0][1] = (c * h - b * i) * inv_det;
    inv.e[0][2] = (b * f - c * e) * inv_det;

    inv.e[1][0] = (f * g - d * i) * inv_det;
    inv.e[1][1] = (a * i - c * g) * inv_det;
    inv.e[1][2] = (c * d - a * f) * inv_det;

    inv.e[2][0] = (d * h - e * g) * inv_det;
    inv.e[2][1] = (b * g - a * h) * inv_det;
    inv.e[2][2] = (a * e - b * d) * inv_det;

    return inv.transpose();
}

/* --- gltf texture --- */

inline void get_texoord_sampler(const tg3_model& tg_model,
                                const tg3_texture& tg_texture,
                                cudaTextureAddressMode& sampler_u,
                                cudaTextureAddressMode& sampler_v) {
    int32_t sampler_idx = tg_texture.sampler;
    if (sampler_idx == TG3_INDEX_NONE ||
        sampler_idx >= tg_model.samplers_count) {
        sampler_u = cudaAddressModeWrap;
        sampler_v = cudaAddressModeWrap;
        return;
    }

    const tg3_sampler tg_sampler = tg_model.samplers[sampler_idx];

    auto to_sampler = [](int32_t key) -> cudaTextureAddressMode {
        if (key == 33648) {
            return cudaAddressModeMirror;
        } else if (key == 33071) {
            return cudaAddressModeClamp;
        } else {
            return cudaAddressModeWrap;
        }
    };

    sampler_u = to_sampler(tg_sampler.wrap_s);
    sampler_v = to_sampler(tg_sampler.wrap_t);
}

bool get_image_buffer(const tg3_buffer_view& tex_buffer_view,
                      const tg3_buffer& tg_buffer, const uint8_t*& buffer,
                      size_t& size) {
    const size_t offset = static_cast<size_t>(tex_buffer_view.byte_offset);
    const size_t length = static_cast<size_t>(tex_buffer_view.byte_length);

    if (offset > tg_buffer.data.count) {
        return false;
    }

    if (length > tg_buffer.data.count - offset) {
        return false;
    }

    buffer = reinterpret_cast<const uint8_t*>(tg_buffer.data.data) + offset;
    size = length;

    return true;
}

void load_gltf_texture(const tg3_model& tg_model, const int32_t tex_idx,
                       Texture& texture, const bool srgb) {
    if (tex_idx < 0 || tex_idx > tg_model.textures_count) {
        return;
    }

    const tg3_texture& tg_texture = tg_model.textures[tex_idx];
    if (tg_texture.source < 0 || tg_texture.source >= tg_model.images_count) {
        return;
    }

    const tg3_image& tg_image = tg_model.images[tg_texture.source];
    cudaTextureAddressMode sampler_u, sampler_v;
    get_texoord_sampler(tg_model, tg_texture, sampler_u, sampler_v);

    int32_t tex_buffer_view_idx = tg_image.buffer_view;
    if (tex_buffer_view_idx == TG3_INDEX_NONE) {
        return;
    }

    const tg3_buffer_view& tg_tex_buffer_view =
        tg_model.buffer_views[tex_buffer_view_idx];
    const tg3_buffer& tg_tex_buffer =
        tg_model.buffers[tg_tex_buffer_view.buffer];
    const uint8_t* buffer = nullptr;
    size_t size = 0;

    if (!get_image_buffer(tg_tex_buffer_view, tg_tex_buffer, buffer, size)) {
        return;
    }

    texture.create(buffer, size, srgb, sampler_u, sampler_v);
}

void load_gltf_normal_map(const tg3_model& tg_model,
                          const tg3_primitive& tg_prim, Texture& normal_map) {
    if (tg_prim.material < 0 || tg_prim.material >= tg_model.materials_count) {
        return;
    }

    const tg3_material& tg_material = tg_model.materials[tg_prim.material];
    load_gltf_texture(tg_model, tg_material.normal_texture.index, normal_map,
                      false);
}

/* --- gltf material --- */

inline float get_gltf_specular(const tg3_material& tg_mat) {
    const std::string KHR_EXT_NAME = "KHR_materials_specular";
    const std::string EXT_OBJECT_KEY1 = "specularFactor";
    const std::string EXT_OBJECT_KEY2 = "specularColorFactor";

    for (uint32_t i = 0; i < tg_mat.ext.extensions_count; i++) {
        if (tg_mat.ext.extensions[i].name.data == KHR_EXT_NAME) {
            const tg3_extension tg_ext = tg_mat.ext.extensions[i];

            for (uint32_t j = 0; j < tg_ext.value.object_count; j++) {
                const tg3_value& tg_value = tg_ext.value.object_data[j].value;

                if (tg_ext.value.object_data[j].key.data == EXT_OBJECT_KEY1) {
                    return tg_value.type == TG3_VALUE_INT
                               ? (float)tg_value.int_val
                               : (float)tg_value.real_val;
                } else if (tg_ext.value.object_data[j].key.data ==
                               EXT_OBJECT_KEY2 &&
                           tg_value.type == TG3_VALUE_ARRAY) {
                    return tg_value.array_count > 0
                               ? (float)tg_value.array_data[0].real_val
                               : 0.5f;
                }
            }
        }
    }

    return 0.5f;
}

inline bool is_transparent(const tg3_material& tg_mat, float* ior) {
    const std::string KHR_EXT_NAME = "KHR_materials_ior";
    const std::string EXT_OBJECT_KEY = "ior";

    *ior = 0.f;

    for (uint32_t i = 0; i < tg_mat.ext.extensions_count; i++) {
        if (tg_mat.ext.extensions[i].name.data == KHR_EXT_NAME) {
            const tg3_extension tg_ext = tg_mat.ext.extensions[i];

            for (uint32_t j = 0; j < tg_ext.value.object_count; j++) {
                if (tg_ext.value.object_data[j].key.data == EXT_OBJECT_KEY) {
                    *ior = (float)tg_ext.value.object_data[j].value.real_val;
                    break;
                }
            }
        }
    }

    return *ior > 1.f;
}

Color get_gltf_emission(const tg3_material& tg_material) {
    float strength = 1.f;
    const std::string KHR_EXT_NAME = "KHR_materials_emissive_strength";
    const std::string EXT_OBJECT_KEY = "emissiveStrength";

    for (uint32_t i = 0; i < tg_material.ext.extensions_count; i++) {
        if (tg_material.ext.extensions[i].name.data == KHR_EXT_NAME) {
            const tg3_extension tg_ext = tg_material.ext.extensions[i];

            for (uint32_t j = 0; j < tg_ext.value.object_count; j++) {
                if (tg_ext.value.object_data[j].key.data == EXT_OBJECT_KEY) {
                    const tg3_value& tg_value =
                        tg_ext.value.object_data[j].value;
                    strength = tg_value.type == 2 ? (float)tg_value.int_val
                                                  : (float)tg_value.real_val;
                    break;
                }
            }
        }
    }

    return Color(tg_material.emissive_factor[0], tg_material.emissive_factor[1],
                 tg_material.emissive_factor[2]) *
           strength;
}

Bxdf load_gltf_material(const tg3_model& tg_model, const tg3_primitive& tg_prim,
                        Color* emission, Texture& texture, const uint64_t id) {
    if (tg_prim.material < 0 || tg_prim.material >= tg_model.materials_count) {
        Lambertian lambert = Lambertian();
        return Bxdf(BxdfType::LAMBERTIAN, BxdfData(lambert), id, Color(1.f));
    }

    const tg3_material& tg_material = tg_model.materials[tg_prim.material];

    *emission = get_gltf_emission(tg_material);

    const tg3_pbr_metallic_roughness& tg_pbr_info =
        tg_material.pbr_metallic_roughness;

    Color base_color = Color(tg_pbr_info.base_color_factor[0],
                             tg_pbr_info.base_color_factor[1],
                             tg_pbr_info.base_color_factor[2]);
    float roughness = tg_pbr_info.roughness_factor;
    float metallic = tg_pbr_info.metallic_factor;
    float ior;

    load_gltf_texture(tg_model, tg_pbr_info.base_color_texture.index, texture,
                      true);

    if (is_transparent(tg_material, &ior)) {
        if (roughness == 0.f) {
            Glass glass(ior);
            return Bxdf(BxdfType::GLASS, glass, id, base_color, texture.object);
        } else {
            MicroBtdf ggx(roughness, ior);
            return Bxdf(BxdfType::MICROBTDF, ggx, id, base_color,
                        texture.object);
        }
    } else {
        if (metallic == 1.f && roughness == 0.f) {
            Mirror mirror = Mirror();
            return Bxdf(BxdfType::MIRROR, mirror, id, base_color,
                        texture.object);
        } else if (metallic == 0.f && roughness == 1.f) {
            Lambertian lambert = Lambertian();
            return Bxdf(BxdfType::LAMBERTIAN, lambert, id, base_color,
                        texture.object);
        } else if (metallic == 1.f) {
            MicroBrdf ggx(roughness);
            return Bxdf(BxdfType::MICROBRDF, ggx, id, base_color,
                        texture.object);
        } else {
            float specular = get_gltf_specular(tg_material);
            MixtureBrdf mixture(metallic, specular, roughness);
            return Bxdf(BxdfType::MIXTURE, mixture, id, base_color,
                        texture.object);
        }
    }
}
}  // namespace rmx