#include "scene.h"
#include "util/tg3helper.h"

#define TINYOBJLOADER_DISABLE_FAST_FLOAT
#define TINYOBJLOADER_IMPLEMENTATION
#include <functional>

#include "tinyobjloader/tiny_obj_loader.h"

namespace rmx {

inline Color load_mtl_emission(const tinyobj::material_t& obj_mtl) {
    return Vec3(obj_mtl.emission[0], obj_mtl.emission[1], obj_mtl.emission[2]);
}

Bxdf load_mtl(const tinyobj::material_t& obj_mtl, Color* emission,
              const uint64_t id) {
    Color kd(obj_mtl.diffuse[0], obj_mtl.diffuse[1], obj_mtl.diffuse[2]);
    Color ke(obj_mtl.emission[0], obj_mtl.emission[1], obj_mtl.emission[2]);

    if (ke.max() > EPS) {
        Lambertian lambert = Lambertian();
        *emission = ke;
        return Bxdf(BxdfType::LAMBERTIAN, BxdfData(lambert), id, Color(1.f));
    }

    switch (obj_mtl.illum) {
        case 3: {
            Mirror mirror = Mirror();
            return Bxdf(BxdfType::MIRROR, BxdfData(mirror), id, kd);
        } break;
        case 5: {
            float ior = obj_mtl.ior;
            Glass glass(ior);
            return Bxdf(BxdfType::GLASS, BxdfData(glass), id, kd);
        } break;
        case 7: {
            float roughness = obj_mtl.roughness;
            MicroBrdf ggx(roughness);
            return Bxdf(BxdfType::MICROBRDF, BxdfData(ggx), id, kd);
        } break;
        case 9: {
            float roughness = obj_mtl.roughness;
            float ior = obj_mtl.ior;
            MicroBtdf ggx(roughness, ior);
            return Bxdf(BxdfType::MICROBTDF, BxdfData(ggx), id, kd);
        } break;
        case 11: {
            float metallic = obj_mtl.metallic;
            float roughness = obj_mtl.roughness;
            MixtureBrdf mixture(metallic, 0.5f, roughness);
            return Bxdf(BxdfType::MIXTURE, BxdfData(mixture), id, kd);
        } break;
        default: {
            Lambertian lambert = Lambertian();
            return Bxdf(BxdfType::LAMBERTIAN, BxdfData(lambert), id, kd);
        } break;
    }
}

void HostScene::load_obj(const std::string& filepath,
                         const std::string& dirpath, const float scale,
                         const Vec3& translation) {
    tinyobj::ObjReaderConfig config;
    config.mtl_search_path = dirpath;
    config.triangulate = true;

    tinyobj::ObjReader reader;
    if (!reader.ParseFromFile(filepath, config)) {
        std::cout << "failed to read " << filepath << std::endl;
        std::exit(1);
    }

    if (!reader.Warning().empty()) {
        // std::cout << reader.Warning() << std::endl;
    }

    const auto& obj_attrib = reader.GetAttrib();
    const auto& obj_shapes = reader.GetShapes();
    const auto& obj_materials = reader.GetMaterials();

    for (const tinyobj::shape_t& obj_shape : obj_shapes) {
        uint32_t offset = 0;

        for (uint32_t f = 0; f < obj_shape.mesh.num_face_vertices.size(); f++) {
            Vertex vertices[3];

            for (uint8_t v = 0; v < 3; v++) {
                const auto idx = obj_shape.mesh.indices[offset + v];

                const float vx = obj_attrib.vertices[3 * idx.vertex_index + 0];
                const float vy = obj_attrib.vertices[3 * idx.vertex_index + 1];
                const float vz = obj_attrib.vertices[3 * idx.vertex_index + 2];

                const float nx = obj_attrib.normals[3 * idx.normal_index + 0];
                const float ny = obj_attrib.normals[3 * idx.normal_index + 1];
                const float nz = obj_attrib.normals[3 * idx.normal_index + 2];

                if (idx.texcoord_index != -1) {
                    const float tu =
                        obj_attrib.texcoords[2 * idx.texcoord_index + 0];
                    const float tv =
                        obj_attrib.texcoords[2 * idx.texcoord_index + 1];

                    vertices[v] =
                        Vertex(Point3(vx, vy, vz) * scale + translation,
                               Vec3(nx, ny, nz), Vec2(tu, tv));
                } else {
                    vertices[v] =
                        Vertex(Point3(vx, vy, vz) * scale + translation,
                               Vec3(nx, ny, nz));
                }
            }

            offset += 3;

            if (vertices[0].pos == vertices[1].pos ||
                vertices[1].pos == vertices[2].pos ||
                vertices[2].pos == vertices[0].pos) {
                continue;
            }

            Triangle shape = Triangle(vertices[0], vertices[1], vertices[2]);
            Primitive prim = Primitive(shape, primitives.size());

            int32_t mtl_idx = obj_shape.mesh.material_ids[f];
            uint64_t hashed_id =
                std::hash<std::string>()(filepath + std::to_string(mtl_idx));
            int32_t corresponding_bxdf = search_bxdf(hashed_id);

            if (corresponding_bxdf != -1) {
                prim.bxdf_idx = corresponding_bxdf;
                Color emission =
                    mtl_idx < 0 ? Color()
                                : load_mtl_emission(obj_materials[mtl_idx]);
                if (emission.max() > EPS) {
                    prim.emission = emission;
                }
            } else {
                if (mtl_idx < 0) {
                    Lambertian lambert = Lambertian();
                    Bxdf bxdf = Bxdf(BxdfType::LAMBERTIAN, BxdfData(lambert),
                                     hashed_id, Color(1.f));
                    prim.bxdf_idx = bxdfs.size();
                    bxdfs.emplace_back(std::move(bxdf));
                } else {
                    Color emission = Color();
                    Bxdf bxdf =
                        load_mtl(obj_materials[mtl_idx], &emission, hashed_id);
                    prim.bxdf_idx = bxdfs.size();
                    prim.emission = emission;
                    bxdfs.emplace_back(std::move(bxdf));
                }
            }

            primitives.emplace_back(std::move(prim));
        }
    }
    std::cout << "loaded: " << filepath << std::endl;
}

/* --- gltf --- */

inline void calc_tangent(const Vertex& v0, const Vertex& v1, const Vertex& v2,
                         Vec3* tangent, Vec3* bitangent) {
    Vec3 dp1 = v1.pos - v0.pos, dp2 = v2.pos - v0.pos;
    double duv1_u = v1.texcoord.x - v0.texcoord.x,
           duv2_u = v2.texcoord.x - v0.texcoord.x;
    double duv1_v = v1.texcoord.y - v0.texcoord.y,
           duv2_v = v2.texcoord.y - v0.texcoord.y;

    *tangent = normalize(dp1 * duv2_v - dp2 * duv1_v);
    *bitangent = normalize(dp2 * duv1_u - dp1 * duv2_u);
}

void HostScene::load_gltf(const std::string& filepath, const float scale,
                          const Vec3& translation) {
    tg3_parse_options tg_options;
    tg3_error_stack tg_errors;
    tg3_model tg_model{};

    tg3_parse_options_init(&tg_options);
    tg3_error_stack_init(&tg_errors);

    tg_options.images_as_is = 0;

    auto tg_result = tg3_parse_file(
        &tg_model, &tg_errors, filepath.c_str(),
        static_cast<uint32_t>(std::strlen(filepath.c_str())), &tg_options);

    if (tg_result != TG3_OK) {
        for (uint32_t i = 0; i < tg_errors.count; ++i) {
            std::cerr << (tg_errors.entries[i].message
                              ? tg_errors.entries[i].message
                              : "unknown error")
                      << std::endl;
        }
    } else {
        std::cout << "meshes: " << tg_model.meshes_count << std::endl;
        std::cout << "nodes: " << tg_model.nodes_count << std::endl;
    }

    uint32_t tg_primitive_id = 0;

    for (uint32_t node_idx = 0; node_idx < tg_model.nodes_count; node_idx++) {
        const tg3_node& tg_node = tg_model.nodes[node_idx];
        if (tg_node.mesh == TG3_INDEX_NONE) {
            continue;
        }

        const tg3_mesh& tg_mesh = tg_model.meshes[tg_node.mesh];

        for (uint32_t prim_idx = 0; prim_idx < tg_mesh.primitives_count;
             prim_idx++) {
            tg_primitive_id++;

            const tg3_primitive& tg_prim = tg_mesh.primitives[prim_idx];
            const int32_t mode = tg_prim.mode == TG3_INDEX_NONE
                                     ? TG3_MODE_TRIANGLES
                                     : tg_prim.mode;
            if (mode != TG3_MODE_TRIANGLES) {
                std::cerr << "unsupported mode: " << filepath << std::endl;
                continue;
            }

            tg3_accessor tg_positions;
            const uint8_t* tg_position_data;
            uint32_t tg_position_stride = sizeof(float) * 3;
            if (!load_gltf_data(tg_model, tg_prim, &tg_positions,
                                tg_position_data, &tg_position_stride,
                                "POSITION", TG3_TYPE_VEC3)) {
                continue;
            }

            tg3_accessor tg_normals;
            const uint8_t* tg_normal_data;
            uint32_t tg_normal_stride = sizeof(float) * 3;
            if (!load_gltf_data(tg_model, tg_prim, &tg_normals, tg_normal_data,
                                &tg_normal_stride, "NORMAL", TG3_TYPE_VEC3)) {
                continue;
            }

            tg3_accessor tg_tangents;
            const uint8_t* tg_tangent_data;
            uint32_t tg_tangent_stride = sizeof(float) * 4;
            bool has_tangent =
                load_gltf_data(tg_model, tg_prim, &tg_tangents, tg_tangent_data,
                               &tg_tangent_stride, "TANGENT", TG3_TYPE_VEC4);

            tg3_accessor tg_texcoords;
            const uint8_t* tg_texcoord_data;
            uint32_t tg_texcoord_stride = sizeof(float) * 2;
            bool has_texcoord_0 = load_gltf_data(
                tg_model, tg_prim, &tg_texcoords, tg_texcoord_data,
                &tg_texcoord_stride, "TEXCOORD_0", TG3_TYPE_VEC2);

            Mat4 transform_mat = get_transform_mat(tg_model, node_idx);
            Mat4 normal_transform_mat = get_normal_transform_mat(transform_mat);
            std::vector<Vertex> triangle_verts;

            // no indices
            if (tg_prim.indices == TG3_INDEX_NONE) {
                for (uint32_t i = 0; i + 2 < tg_positions.count; i += 3) {
                    float tmp_position[3], tmp_normal[3], tmp_tangent[4],
                        tmp_texcoord[2];

                    for (uint32_t j = 0; j < 3; j++) {
                        std::memcpy(
                            &tmp_position,
                            tg_position_data + (i + j) * tg_position_stride,
                            sizeof(float) * 3);

                        std::memcpy(&tmp_normal,
                                    tg_normal_data + (i + j) * tg_normal_stride,
                                    sizeof(float) * 3);

                        if (has_tangent) {
                            std::memcpy(
                                &tmp_tangent,
                                tg_tangent_data + (i + j) * tg_tangent_stride,
                                sizeof(float) * 4);
                        }

                        if (has_texcoord_0) {
                            std::memcpy(
                                &tmp_texcoord,
                                tg_texcoord_data + (i + j) * tg_texcoord_stride,
                                sizeof(float) * 2);
                        }

                        Vec3 pos(tmp_position[0], tmp_position[1],
                                 tmp_position[2]);
                        Vec3 normal(tmp_normal[0], tmp_normal[1],
                                    tmp_normal[2]);

                        Vec3 tangent =
                            has_tangent ? Vec3(tmp_tangent[0], tmp_tangent[1],
                                               tmp_tangent[2])
                                        : Vec3(0, 1, 0);

                        Vec2 texcoord = has_texcoord_0 ? Vec2(tmp_texcoord[0],
                                                              tmp_texcoord[1])
                                                       : Vec2(0.5f);

                        pos =
                            transform(pos, transform_mat) * scale + translation;
                        normal =
                            normalize(transform(normal, normal_transform_mat));
                        tangent =
                            normalize(transform(tangent, normal_transform_mat));
                        Vec3 bitangent =
                            has_tangent ? normalize(tmp_tangent[3] *
                                                    cross(normal, tangent))
                                        : normalize(cross(normal, tangent));

                        triangle_verts.emplace_back(
                            Vertex(pos, normal, tangent, bitangent, texcoord));
                    }
                }
            } else {
                const tg3_accessor& tg_indices =
                    tg_model.accessors[tg_prim.indices];
                if (tg_indices.type != TG3_TYPE_SCALAR) {
                    continue;
                }

                const uint8_t* tg_index_data =
                    accessor_data(tg_model, tg_indices);
                if (!tg_index_data) {
                    continue;
                }

                const tg3_buffer_view& tg_index_view =
                    tg_model.buffer_views[tg_indices.buffer_view];
                const uint32_t tg_index_size =
                    tg_indices.component_type ==
                            TG3_COMPONENT_TYPE_UNSIGNED_BYTE
                        ? 1
                    : tg_indices.component_type ==
                            TG3_COMPONENT_TYPE_UNSIGNED_SHORT
                        ? 2
                    : tg_indices.component_type ==
                            TG3_COMPONENT_TYPE_UNSIGNED_INT
                        ? 4
                        : 0;
                if (tg_index_size == 0) {
                    continue;
                }

                const uint32_t tg_index_stride = tg_index_view.byte_stride != 0
                                                     ? tg_index_view.byte_stride
                                                     : tg_index_size;

                for (uint32_t i = 0; i + 2 < tg_indices.count; i += 3) {
                    float tmp_position[3], tmp_normal[3], tmp_tangent[4],
                        tmp_texcoord[2];
                    const uint32_t vertex_indices[3] = {
                        read_tg_index(tg_index_data, i, tg_index_stride,
                                      tg_indices.component_type),
                        read_tg_index(tg_index_data, i + 1, tg_index_stride,
                                      tg_indices.component_type),
                        read_tg_index(tg_index_data, i + 2, tg_index_stride,
                                      tg_indices.component_type),
                    };

                    for (uint32_t j = 0; j < 3; j++) {
                        if (vertex_indices[j] >= tg_positions.count ||
                            vertex_indices[j] >= tg_normals.count) {
                            break;
                        }

                        std::memcpy(&tmp_position,
                                    tg_position_data +
                                        vertex_indices[j] * tg_position_stride,
                                    sizeof(float) * 3);

                        std::memcpy(&tmp_normal,
                                    tg_normal_data +
                                        vertex_indices[j] * tg_normal_stride,
                                    sizeof(float) * 3);

                        if (has_tangent) {
                            std::memcpy(&tmp_tangent,
                                        tg_tangent_data + vertex_indices[j] *
                                                              tg_tangent_stride,
                                        sizeof(float) * 4);
                        }

                        if (has_texcoord_0) {
                            std::memcpy(
                                &tmp_texcoord,
                                tg_texcoord_data +
                                    vertex_indices[j] * tg_texcoord_stride,
                                sizeof(float) * 2);
                        }

                        Vec3 pos(tmp_position[0], tmp_position[1],
                                 tmp_position[2]);
                        Vec3 normal(tmp_normal[0], tmp_normal[1],
                                    tmp_normal[2]);

                        Vec3 tangent =
                            has_tangent ? Vec3(tmp_tangent[0], tmp_tangent[1],
                                               tmp_tangent[2])
                                        : Vec3(0, 1, 0);

                        Vec2 texcoord = has_texcoord_0 ? Vec2(tmp_texcoord[0],
                                                              tmp_texcoord[1])
                                                       : Vec2(0.5f);

                        pos =
                            transform(pos, transform_mat) * scale + translation;
                        normal =
                            normalize(transform(normal, normal_transform_mat));
                        tangent =
                            normalize(transform(tangent, normal_transform_mat));
                        Vec3 bitangent =
                            has_tangent ? normalize(tmp_tangent[3] *
                                                    cross(normal, tangent))
                                        : normalize(cross(normal, tangent));

                        triangle_verts.emplace_back(
                            Vertex(pos, normal, tangent, bitangent, texcoord));
                    }
                }
            }

            uint64_t hashed_id = std::hash<std::string>()(
                filepath + std::to_string(tg_primitive_id));
            Color emission = Color();
            Texture color_texture = Texture();
            Bxdf bxdf = load_gltf_material(tg_model, tg_prim, &emission,
                                           color_texture, hashed_id);

            Texture normal_map = Texture();
            load_gltf_normal_map(tg_model, tg_prim, normal_map);

            for (uint32_t tidx = 0; tidx < triangle_verts.size() / 3; tidx++) {
                if (!has_tangent) {
                    Vec3 tangent, bitangent;
                    calc_tangent(
                        triangle_verts[tidx * 3], triangle_verts[tidx * 3 + 1],
                        triangle_verts[tidx * 3 + 2], &tangent, &bitangent);

                    for (uint8_t vi = 0; vi < 3; vi++) {
                        triangle_verts[tidx * 3 + vi].tangent = tangent;
                        triangle_verts[tidx * 3 + vi].bitangent = bitangent;
                    }
                }

                bool is_nan_tangent = false;
                for (uint8_t vi = 0; vi < 3; vi++) {
                    if (triangle_verts[tidx * 3 + vi].tangent.is_nan() ||
                        triangle_verts[tidx * 3 + vi].bitangent.is_nan()) {
                        is_nan_tangent = true;
                        break;
                    }
                }

                Triangle triangle(triangle_verts[tidx * 3],
                                  triangle_verts[tidx * 3 + 1],
                                  triangle_verts[tidx * 3 + 2],
                                  is_nan_tangent ? 0 : normal_map.object);
                if (triangle.area <= 0.f) {
                    continue;
                }

                Primitive prim(triangle, bxdfs.size(), emission,
                               primitives.size());
                primitives.emplace_back(std::move(prim));
            }

            bxdfs.emplace_back(std::move(bxdf));

            if (color_texture.array) {
                textures.emplace_back(color_texture.array);
            }

            if (normal_map.array) {
                textures.emplace_back(normal_map.array);
            }
        }
    }

    tg3_model_free(&tg_model);
    tg3_error_stack_free(&tg_errors);

    std::cout << "loaded: " << filepath << std::endl;
}
}  // namespace rmx