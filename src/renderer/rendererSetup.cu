#include <filesystem>

#include "renderer.h"

namespace rmx {

void Renderer::set_renderer(ObjectNode& node) {
    ObjectNode renderer_node = node.search_key<ObjectNode>("renderer");
    uint32_t supersamples =
        (uint32_t)renderer_node.search_key_safe<float>("supersamples", 2);
    uint32_t samples_per_spx = (uint32_t)renderer_node.search_key_safe<float>(
        "samples-per-superpixel", 2);

    config = RenderConfig(supersamples, samples_per_spx);

    blocksize =
        (uint32_t)renderer_node.search_key_safe<float>("block-size", 128);

    std::string mode_str =
        renderer_node.search_key_safe<std::string>("mode", "cpu-test");

    if (mode_str == "cpu") {
        mode = RenderMode::CPU;
    } else if (mode_str == "mega" || mode_str == "megakernel") {
        mode = RenderMode::MEGAKERNEL;
    } else if (mode_str == "wave" || mode_str == "wavefront") {
        mode = RenderMode::WAVEFRONT;
    } else {
        mode = RenderMode::CPU_TEST;
    }

    std::string bvh_type_str =
        renderer_node.search_key_safe<std::string>("bvh", "hploc");

    if (bvh_type_str == "lbvh") {
        bvh_type = BVHType::LBVH;
    } else if (bvh_type_str == "fused") {
        bvh_type = BVHType::FUSED;
    } else {
        bvh_type = BVHType::HPLOC;
    }

    display_mode(mode);
}

void Renderer::set_camera(ObjectNode& node) {
    ObjectNode camera_node = node.search_key<ObjectNode>("camera");

    uint32_t reso_w =
        (uint32_t)camera_node.search_key_safe<float>("resolution-w", 400);
    uint32_t reso_h =
        (uint32_t)camera_node.search_key_safe<float>("resolution-h", 400);
    Vec3 up = vector_to_vec3(
        camera_node.search_key_safe<std::vector<float>>("up", {0, 1, 0}));
    Point3 sensor_center =
        vector_to_vec3(camera_node.search_key_safe<std::vector<float>>(
            "sensor-center", {0, 0, 0}));
    float sensor_to_hole =
        camera_node.search_key_safe<float>("sensor-to-hole", 30);
    Vec3 sensor_dir =
        vector_to_vec3(camera_node.search_key_safe<std::vector<float>>(
            "sensor-dir", {0, 0, -1}));
    float sensor_w = camera_node.search_key_safe<float>("sensor-width", 30);
    float w_scale = camera_node.search_key_safe<float>("w-scale", 500);

    camera = Camera(reso_w, reso_h, up, sensor_center, sensor_w, sensor_dir,
                    sensor_to_hole, w_scale);
}

void Renderer::set_scene(ObjectNode& node) {
    ObjectNode scene_node = node.search_key<ObjectNode>("scene");
    Color background =
        vector_to_vec3(scene_node.search_key_safe<std::vector<float>>(
            "background", {0, 0, 0}));

    host_scene = HostScene(background);

    ObjectNode model_node = scene_node.search_key<ObjectNode>("models");
    std::string models_dir =
        model_node.search_key_safe<std::string>("path", "models/test-box/");
    float scale = model_node.search_key_safe<float>("scale", 1);
    Vec3 tr = vector_to_vec3(model_node.search_key_safe<std::vector<float>>(
        "translation", {0, 0, 0}));

    std::filesystem::path p(models_dir);

    try {
        for (const auto& entry :
             std::filesystem::recursive_directory_iterator(p)) {
            if (entry.is_regular_file()) {
                if (entry.path().extension() == ".obj") {
                    host_scene.load_obj(entry.path().string<char>(), models_dir,
                                        scale, tr);
                } else if (entry.path().extension() == ".gltf" ||
                           entry.path().extension() == ".glb") {
                    host_scene.load_gltf(entry.path().string<char>(),
                                         models_dir, scale, tr);
                }
            }
        }
    } catch (const std::filesystem::filesystem_error err) {
        std::cerr << "filesystem error: " << err.what() << std::endl;
        return;
    }

    host_scene.primitives.shrink_to_fit();
    host_scene.bxdfs.shrink_to_fit();

    std::cout << "size of primitives: " << host_scene.primitives.size()
              << std::endl;
    std::cout << "size of bxdfs: " << host_scene.bxdfs.size() << std::endl;
}
}  // namespace rmx