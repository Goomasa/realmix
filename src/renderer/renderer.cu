#include "kernel/integrator.h"
#include "kernel/wavefront.h"
#include "renderer.h"
#include "util/image.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace rmx {

void Renderer::cpu_test_render() const {
    uint32_t resolution_w = camera.resolution_w;
    uint32_t resolution_h = camera.resolution_h;
    std::vector<Color> image(resolution_w * resolution_h);
    uint32_t pixel_num = resolution_w * resolution_h;

    HitRecord record = HitRecord();

#ifdef _OPENMP
    omp_set_num_threads(8);
#endif

#pragma omp parallel for schedule(dynamic, 1)
    for (int v = 0; v < resolution_h; v++) {
        for (uint32_t u = 0; u < resolution_w; u++) {
            Color accumlated = Color();
            uint32_t idx = pixel_num - resolution_w * v - u - 1;
            Random rnd = Random(u * v + u + v);

            for (uint32_t sv = 0; sv < config.supersamples; sv++) {
                for (uint32_t su = 0; su < config.supersamples; su++) {
                    record.reset();
                    Point3 pixel_pos = camera.get_pixel_pos(
                        u, v, su, sv, config.supersamples, &rnd);
                    Ray ray = camera.get_first_ray(pixel_pos);

                    if (host_scene.intersect(ray, &record)) {
                        HitpointInfo info =
                            host_scene.primitives[record.id]
                                .shape.get_hitpoint_info(record, ray);
                        accumlated =
                            accumlated + info.normal * 0.5f + Color(0.5f);
                    } else {
                        accumlated = accumlated + Color(1.f);
                    }
                }
            }

            image[idx] = accumlated / (float)pow(config.supersamples, 2);
        }

        if (v % 10 == 0) {
            std::cout << v << std::endl;
        }
    }

    save_bmp("test.bmp", image.data(), resolution_w, resolution_h);
}

void Renderer::cpu_render() const {
    uint32_t resolution_w = camera.resolution_w;
    uint32_t resolution_h = camera.resolution_h;
    uint32_t pixel_num = resolution_w * resolution_h;
    std::vector<Color> image(pixel_num);

    uint32_t supersamples = config.supersamples;
    uint32_t samples_per_spx = config.samples_per_spx;
    float total_inv =
        1.f / (float)(samples_per_spx * supersamples * supersamples);

#ifdef _OPENMP
    omp_set_num_threads(8);
#endif

#pragma omp parallel for schedule(dynamic, 1)
    for (int v = 0; v < resolution_h; v++) {
        for (uint32_t u = 0; u < resolution_w; u++) {
            Color accumlated = Color();
            uint32_t idx = pixel_num - resolution_w * v - u - 1;
            Random rnd = Random(u * v + u + v);

            for (uint32_t sv = 0; sv < supersamples; sv++) {
                for (uint32_t su = 0; su < supersamples; su++) {
                    for (uint32_t spp = 0; spp < samples_per_spx; spp++) {
                        Point3 pixel_pos = camera.get_pixel_pos(
                            u, v, su, sv, supersamples, &rnd);
                        Ray ray = camera.get_first_ray(pixel_pos);

                        Color value = cpu_integrate(host_scene, ray, &rnd);
                        if (is_valid_color(value)) {
                            accumlated = accumlated + value;
                        }
                    }
                }
            }

            image[idx] = accumlated * total_inv;
        }
        if (v % 10 == 0) {
            std::cout << v << std::endl;
        }
    }

    save_bmp("render-cpu.bmp", image.data(), resolution_w, resolution_h);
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
    std::vector<void*> kernels = {
        (void*)generate_kernel, (void*)intersection_kernel,
        (void*)material_kernel, (void*)emissive_kernel,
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
        intersection_kernel<<<gridsize, blocksize, 0, stream>>>(wf_state);

        // emissive geometry kernel
        emissive_kernel<<<gridsize, blocksize, 0, stream>>>(
            wf_state, buffer.device_buffer, depth);

        // material kernel
        material_kernel<<<gridsize, blocksize, 0, stream>>>(wf_state, depth);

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

__global__ void render_bvh_test(Color* buffer, Camera camera, DeviceScene scene,
                                RenderConfig config) {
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
                Color value = bvh_test_integrate(&scene, ray, &rnd);

                if (is_valid_color(value)) {
                    accumlated =
                        accumlated + value * camera.get_coefficient(pixel_pos);
                }
            }
        }
    }

    buffer[tid] = accumlated * total_inv;
}

void Renderer::gpu_bvh_test() {
    blocksize = get_blocksize(blocksize, (void*)render_bvh_test);
    uint32_t pixel_num = camera.resolution_w * camera.resolution_h;
    ImageBuffer buffer = ImageBuffer(pixel_num);
    uint32_t gridsize = get_gridsize(pixel_num, blocksize);
    std::cout << "gridsize: " << gridsize << " , blocksize: " << blocksize
              << std::endl;
    std::cout << "resolution: " << camera.resolution_w << " * "
              << camera.resolution_h << std::endl;
    std::cout << "samples per pixel: "
              << config.supersamples * config.supersamples *
                     config.samples_per_spx
              << std::endl;

    ProfilerEvent event;
    launch_kernel(event, (void*)render_bvh_test, "rendering time: ", gridsize,
                  blocksize, buffer.device_buffer, camera, device_scene,
                  config);

    buffer.write_bmp("render.bmp", camera.resolution_w, camera.resolution_h);
}
}  // namespace rmx