#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include "renderer/camera.h"
#include "renderer/renderer.h"
#include "scene/scene.h"
#include "workqueue.h"

namespace rmx {

struct WavefrontState {
    PathStates path_states;
    RandomStates rnd_states;
    WorkQueue intersection_queue;
    MaterialQueue material_queue;
    WorkQueue emissive_queue;
    ShadowrayQueue shadowray_queue;

    DeviceScene scene;
    Camera camera;
    RenderConfig config;

    WavefrontState(const Renderer* renderer) {
        camera = renderer->camera;
        config = renderer->config;
        scene = renderer->device_scene;

        uint32_t pixel_num = camera.resolution_w * camera.resolution_h;
        path_states = PathStates(pixel_num);
        shadowray_queue = ShadowrayQueue(pixel_num);
        rnd_states = RandomStates(pixel_num);
        intersection_queue = WorkQueue(pixel_num);
        material_queue = MaterialQueue(pixel_num);
        emissive_queue = WorkQueue(pixel_num);
    }

    void cleanup() {
        path_states.cleanup();
        shadowray_queue.cleanup();
        rnd_states.cleanup();
        intersection_queue.cleanup();
        material_queue.cleanup();
        emissive_queue.cleanup();
    }
};

__global__ void generate_kernel(WavefrontState wf_state, const uint32_t spx_u,
                                const uint32_t spx_v);

__global__ void intersection_kernel(WavefrontState wf_state, Color* buffer);

template <typename T>
__global__ void material_kernel(WavefrontState wf_state, const uint32_t depth);

__global__ void emissive_kernel(WavefrontState wf_state, Color* buffer,
                                const uint32_t depth);

__global__ void shadowray_kernel(WavefrontState wf_state, Color* buffer);
}  // namespace rmx