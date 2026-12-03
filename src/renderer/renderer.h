#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <string>

#include "camera.h"
#include "scene/scene.h"
#include "setting/parser.h"

namespace rmx {

struct RenderConfig {
    uint32_t supersamples, samples_per_spx;
    uint32_t batch_size;
    float total_inv;

    RenderConfig()
        : supersamples(2), samples_per_spx(2), batch_size(1), total_inv(0.25) {}

    RenderConfig(const uint32_t ss, const uint32_t sps, const uint32_t bs)
        : supersamples(ss), samples_per_spx(sps), batch_size(bs) {
        total_inv =
            1.f / (float)(supersamples * supersamples * samples_per_spx);
    }
};

struct Renderer {
    HostScene host_scene;
    DeviceScene device_scene;
    Camera camera;
    RenderConfig config;
    uint32_t blocksize;
    RenderMode mode;
    BVHType bvh_type;

    Renderer(const std::string& filename = "settings/test-setting.json") {
        ObjectNode node = load_json(filename);
        set_renderer(node);
        set_camera(node);
        set_scene(node);

        host_scene.setup(mode);

        if (mode == RenderMode::WAVEFRONT || mode == RenderMode::MEGAKERNEL ||
            mode == RenderMode::BVH_TEST) {
            device_scene = DeviceScene(host_scene);
            device_scene.setup(bvh_type);
        }

        std::chrono::system_clock::time_point start, stop;
        start = std::chrono::system_clock::now();

        switch (mode) {
            case RenderMode::CPU: {
                cpu_render();
            } break;
            case RenderMode::WAVEFRONT: {
                gpu_render();
            } break;
            case RenderMode::MEGAKERNEL: {
                gpu_megakernel_render();
            } break;
            case RenderMode::BVH_TEST: {
                gpu_bvh_test();
            } break;
            default: {
                cpu_test_render();
            } break;
        }

        stop = std::chrono::system_clock::now();
        double elapsed =
            std::chrono::duration_cast<std::chrono::milliseconds>(stop - start)
                .count();
        std::cout << elapsed / 1000 << " s" << std::endl;
    }

    ~Renderer() { device_scene.cleanup(); }

    void set_scene(ObjectNode& node);
    void set_camera(ObjectNode& node);
    void set_renderer(ObjectNode& node);

    void cpu_test_render() const;
    void cpu_render() const;

    void gpu_megakernel_render();
    void gpu_render();
    void gpu_bvh_test();
};
}  // namespace rmx