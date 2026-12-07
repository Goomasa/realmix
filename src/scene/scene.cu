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

Bxdf load_mtl(const tinyobj::material_t& obj_mtl, Color* emission) {
    Color kd(obj_mtl.diffuse[0], obj_mtl.diffuse[1], obj_mtl.diffuse[2]);
    Color ke(obj_mtl.emission[0], obj_mtl.emission[1], obj_mtl.emission[2]);

    if (ke.max() > EPS) {
        BxdfData data(Lambertian(Color(1.)));
        *emission = ke;
        return Bxdf(BxdfType::LAMBERTIAN, data);
    }

    switch (obj_mtl.illum) {
        case 3: {
            Mirror mirror(kd);
            return Bxdf(BxdfType::MIRROR, BxdfData(mirror));
        } break;
        case 5: {
            float ior = obj_mtl.ior;
            Glass glass(kd, ior);
            return Bxdf(BxdfType::GLASS, BxdfData(glass));
        } break;
        case 7: {
            float roughness = obj_mtl.roughness;
            MicroBrdf ggx(kd, roughness);
            return Bxdf(BxdfType::MICROBRDF, BxdfData(ggx));
        } break;
        case 9: {
            float roughness = obj_mtl.roughness;
            float ior = obj_mtl.ior;
            MicroBtdf ggx(kd, roughness, ior);
            return Bxdf(BxdfType::MICROBTDF, BxdfData(ggx));
        } break;
        case 11: {
            float metallic = obj_mtl.metallic;
            float roughness = obj_mtl.roughness;
            MixtureBrdf mixture(kd, metallic, 0.5f, roughness);
            return Bxdf(BxdfType::MIXTURE, BxdfData(mixture));
        } break;
        default: {
            Lambertian lambert(kd);
            return Bxdf(BxdfType::LAMBERTIAN, BxdfData(lambert));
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
                    Lambertian lambert(Color(1.));
                    Bxdf bxdf = Bxdf(BxdfType::LAMBERTIAN, BxdfData(lambert),
                                     hashed_id);
                    prim.bxdf_idx = bxdfs.size();
                    bxdfs.emplace_back(std::move(bxdf));
                } else {
                    Color emission = Color();
                    Bxdf bxdf = load_mtl(obj_materials[mtl_idx], &emission);
                    bxdf.hashed_id = hashed_id;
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

void HostScene::load_gltf(const std::string& filepath,
                          const std::string& dirpath, const float scale,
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

    tg3_model_free(&tg_model);
    tg3_error_stack_free(&tg_errors);

    std::cout << "loaded: " << filepath << std::endl;
}
}  // namespace rmx