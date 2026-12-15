#include "integrator/integrator.h"
#include "integrator/wavefront.h"
#include "renderer.h"
#include "util/image.h"

namespace rmx {

__global__ void render_normal(Color* buffer, Camera camera, DeviceScene scene) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    uint32_t resolution_w = camera.resolution_w;
    uint32_t resolution_h = camera.resolution_h;

    if (tid >= resolution_w * resolution_h) {
        return;
    }

    Random rnd(tid);
    uint32_t px_v = resolution_h - tid / resolution_w - 1;
    uint32_t px_u =
        resolution_w - (tid - (tid / resolution_w) * resolution_w) - 1;

    Color accumlated = Color();
    HitRecord record = HitRecord();

    for (uint32_t sv = 0; sv < 4; sv++) {
        for (uint32_t su = 0; su < 4; su++) {
            record.reset();
            Point3 pixel_pos =
                camera.get_pixel_pos(px_u, px_v, su, sv, 4, &rnd);
            Ray ray = camera.get_first_ray(pixel_pos);

            if (scene.closest_hit(ray, &record)) {
                HitpointInfo info =
                    scene.primitives[record.id].shape.get_hitpoint_info(record,
                                                                        ray);
                accumlated = accumlated + info.normal * 0.5f + Color(0.5f);
            } else {
                accumlated = accumlated + Color(1.f);
            }
        }

        if (tid == 0) {
            printf("%d\n", sv);
        }
    }

    buffer[tid] = accumlated / 16.f;
}

void Renderer::gpu_test_render() {
    blocksize = get_blocksize(blocksize, (void*)render_normal);
    uint32_t pixel_num = camera.resolution_w * camera.resolution_h;
    ImageBuffer buffer = ImageBuffer(pixel_num);
    uint32_t gridsize = get_gridsize(pixel_num, blocksize);
    std::cout << "gridsize: " << gridsize << " , blocksize: " << blocksize
              << std::endl;

    launch_kernel((void*)render_normal, gridsize, blocksize,
                  buffer.device_buffer, camera, device_scene);

    buffer.write_bmp("test.bmp", camera.resolution_w, camera.resolution_h);
}

__global__ void render_megakernel(Color* buffer, Camera camera,
                                  DeviceScene scene, RenderConfig config) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    uint32_t resolution_w = camera.resolution_w;
    uint32_t resolution_h = camera.resolution_h;

    if (tid >= resolution_w * resolution_h) {
        return;
    }

    uint32_t supersamples = config.supersamples;
    uint32_t samples_per_spx = config.samples_per_spx;
    float total_inv =
        1.f / (float)(samples_per_spx * supersamples * supersamples);

    Random rnd(tid);
    uint32_t px_v = resolution_h - tid / resolution_w - 1;
    uint32_t px_u =
        resolution_w - (tid - (tid / resolution_w) * resolution_w) - 1;

    Color accumlated = Color();
    for (uint32_t sv = 0; sv < supersamples; sv++) {
        for (uint32_t su = 0; su < supersamples; su++) {
            for (uint32_t spp = 0; spp < samples_per_spx; spp++) {
                Point3 pixel_pos = camera.get_pixel_pos(px_u, px_v, su, sv,
                                                        supersamples, &rnd);
                Ray ray = camera.get_first_ray(pixel_pos);
                Color value = megakernel_integrate(&scene, ray, &rnd);

                if (is_valid_color(value)) {
                    accumlated =
                        accumlated + value * camera.get_coefficient(pixel_pos);
                }
            }
        }

        if (tid == 0) {
            printf("%d\n", sv);
        }
    }

    buffer[tid] = accumlated * total_inv;
}

void Renderer::gpu_megakernel_render() {
    blocksize = get_blocksize(blocksize, (void*)render_megakernel);
    uint32_t pixel_num = camera.resolution_w * camera.resolution_h;
    ImageBuffer buffer = ImageBuffer(pixel_num);
    uint32_t gridsize = get_gridsize(pixel_num, blocksize);
    std::cout << "gridsize: " << gridsize << " , blocksize: " << blocksize
              << std::endl;

    launch_kernel((void*)render_megakernel, gridsize, blocksize,
                  buffer.device_buffer, camera, device_scene, config);

    buffer.write_bmp("render.bmp", camera.resolution_w, camera.resolution_h);
}

void Renderer::gpu_render() {
    bool has_bxdf[MATERIAL_NUM] = {false, false, false, false, false, false};
    host_scene.check_has_bxdf(has_bxdf);

    std::vector<void*> kernels = {
        (void*)generate_kernel, (void*)intersection_kernel,
        (void*)material_kernel<MicroBtdf>, (void*)emissive_kernel,
        (void*)shadowray_kernel};
    blocksize = get_blocksize(blocksize, kernels);

    uint32_t pixel_num = camera.resolution_w * camera.resolution_h;
    ImageBuffer buffer = ImageBuffer(pixel_num);
    uint32_t gridsize = get_gridsize(pixel_num, blocksize);
    std::cout << "gridsize: " << gridsize << " , blocksize: " << blocksize
              << std::endl;

    WavefrontState wf_state(this);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaGraph_t graph;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));

    for (uint32_t depth = 0; depth < MAX_DEPTH; depth++) {
        // intersection kernel
        intersection_kernel<<<gridsize, blocksize, 0, stream>>>(
            wf_state, buffer.device_buffer);

        // emissive geometry kernel
        emissive_kernel<<<gridsize, blocksize, 0, stream>>>(
            wf_state, buffer.device_buffer, depth);

        // material kernel
        if (has_bxdf[static_cast<uint32_t>(BxdfType::LAMBERTIAN)]) {
            material_kernel<Lambertian>
                <<<gridsize, blocksize, 0, stream>>>(wf_state, depth);
        }

        if (has_bxdf[static_cast<uint32_t>(BxdfType::MIRROR)]) {
            material_kernel<Mirror>
                <<<gridsize, blocksize, 0, stream>>>(wf_state, depth);
        }

        if (has_bxdf[static_cast<uint32_t>(BxdfType::GLASS)]) {
            material_kernel<Glass>
                <<<gridsize, blocksize, 0, stream>>>(wf_state, depth);
        }

        if (has_bxdf[static_cast<uint32_t>(BxdfType::MICROBRDF)]) {
            material_kernel<MicroBrdf>
                <<<gridsize, blocksize, 0, stream>>>(wf_state, depth);
        }

        if (has_bxdf[static_cast<uint32_t>(BxdfType::MICROBTDF)]) {
            material_kernel<MicroBtdf>
                <<<gridsize, blocksize, 0, stream>>>(wf_state, depth);
        }

        if (has_bxdf[static_cast<uint32_t>(BxdfType::MIXTURE)]) {
            material_kernel<MixtureBrdf>
                <<<gridsize, blocksize, 0, stream>>>(wf_state, depth);
        }

        // shadow ray kernel
        shadowray_kernel<<<gridsize, blocksize, 0, stream>>>(
            wf_state, buffer.device_buffer);
    }

    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));

    cudaGraphExec_t graph_exec;
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));

    for (uint32_t sv = 0; sv < config.supersamples; sv++) {
        for (uint32_t su = 0; su < config.supersamples; su++) {
            for (uint32_t spp = 0; spp < config.samples_per_spx; spp++) {
                // generation kernel
                generate_kernel<<<gridsize, blocksize, 0, stream>>>(wf_state,
                                                                    su, sv);

                cudaGraphLaunch(graph_exec, stream);
            }
        }
        printf("%d\n", sv);
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaStreamDestroy(stream));

    buffer.write_bmp("render.bmp", camera.resolution_w, camera.resolution_h);
    wf_state.cleanup();
}
}  // namespace rmx