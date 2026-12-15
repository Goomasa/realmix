#pragma once

#include <cuda_runtime.h>

#include "renderer/ray.h"
#include "util/cudaUtils.h"

namespace rmx {

struct WorkQueue {
    uint32_t* state_ids;
    uint32_t* valid_count;

    WorkQueue() : state_ids(nullptr), valid_count(nullptr) {}

    WorkQueue(const uint32_t num) {
        cuda_malloc<uint32_t>(&state_ids, sizeof(uint32_t) * num);
        cuda_malloc<uint32_t>(&valid_count, sizeof(uint32_t));
        cuda_memset(valid_count, 0, sizeof(uint32_t));
    }

    void cleanup() {
        cuda_free(state_ids);
        cuda_free(valid_count);
    }

    __device__ __forceinline__ void enqueue(const uint32_t state_idx) {
        uint32_t idx = atomicAdd(valid_count, 1);
        state_ids[idx] = state_idx;
    }

    __device__ __forceinline__ void reset(const uint32_t v = 0) {
        *valid_count = v;
    }
};

struct MaterialQueue {
    WorkQueue lambert_queue;
    WorkQueue mirror_queue;
    WorkQueue glass_queue;
    WorkQueue ggx_brdf_queue;
    WorkQueue ggx_btdf_queue;
    WorkQueue mixture_queue;

    MaterialQueue() {
        lambert_queue = WorkQueue();
        mirror_queue = WorkQueue();
        glass_queue = WorkQueue();
        ggx_brdf_queue = WorkQueue();
        ggx_btdf_queue = WorkQueue();
        mixture_queue = WorkQueue();
    }

    MaterialQueue(const uint32_t num) {
        lambert_queue = WorkQueue(num);
        mirror_queue = WorkQueue(num);
        glass_queue = WorkQueue(num);
        ggx_brdf_queue = WorkQueue(num);
        ggx_btdf_queue = WorkQueue(num);
        mixture_queue = WorkQueue(num);
    }

    void cleanup() {
        lambert_queue.cleanup();
        mirror_queue.cleanup();
        glass_queue.cleanup();
        ggx_brdf_queue.cleanup();
        ggx_btdf_queue.cleanup();
        mixture_queue.cleanup();
    }

    __device__ __forceinline__ void enqueue(const Bxdf* bxdf,
                                            const uint32_t state_idx) {
        switch (bxdf->type) {
            case BxdfType::LAMBERTIAN: {
                lambert_queue.enqueue(state_idx);
            } break;
            case BxdfType::MIRROR: {
                mirror_queue.enqueue(state_idx);
            } break;
            case BxdfType::GLASS: {
                glass_queue.enqueue(state_idx);
            } break;
            case BxdfType::MICROBRDF: {
                ggx_brdf_queue.enqueue(state_idx);
            } break;
            case BxdfType::MICROBTDF: {
                ggx_btdf_queue.enqueue(state_idx);
            } break;
            default: {
                mixture_queue.enqueue(state_idx);
            } break;
        }
    }

    __device__ __forceinline__ void reset(const uint32_t v) {
        lambert_queue.reset(v);
        mirror_queue.reset(v);
        glass_queue.reset(v);
        ggx_brdf_queue.reset(v);
        ggx_btdf_queue.reset(v);
        mixture_queue.reset(v);
    }

    template <typename T>
    __device__ __forceinline__ uint32_t get_valid_count() const {
        return 0;
    }

    template <>
    __device__ __forceinline__ uint32_t get_valid_count<Lambertian>() const {
        return *lambert_queue.valid_count;
    }

    template <>
    __device__ __forceinline__ uint32_t get_valid_count<Mirror>() const {
        return *mirror_queue.valid_count;
    }

    template <>
    __device__ __forceinline__ uint32_t get_valid_count<Glass>() const {
        return *glass_queue.valid_count;
    }

    template <>
    __device__ __forceinline__ uint32_t get_valid_count<MicroBrdf>() const {
        return *ggx_brdf_queue.valid_count;
    }

    template <>
    __device__ __forceinline__ uint32_t get_valid_count<MicroBtdf>() const {
        return *ggx_btdf_queue.valid_count;
    }

    template <>
    __device__ __forceinline__ uint32_t get_valid_count<MixtureBrdf>() const {
        return *mixture_queue.valid_count;
    }

    template <typename T>
    __device__ __forceinline__ uint32_t
    get_state_idx(const uint32_t tid) const {
        return 0;
    }

    template <>
    __device__ __forceinline__ uint32_t
    get_state_idx<Lambertian>(const uint32_t tid) const {
        return lambert_queue.state_ids[tid];
    }

    template <>
    __device__ __forceinline__ uint32_t
    get_state_idx<Mirror>(const uint32_t tid) const {
        return mirror_queue.state_ids[tid];
    }

    template <>
    __device__ __forceinline__ uint32_t
    get_state_idx<Glass>(const uint32_t tid) const {
        return glass_queue.state_ids[tid];
    }

    template <>
    __device__ __forceinline__ uint32_t
    get_state_idx<MicroBrdf>(const uint32_t tid) const {
        return ggx_brdf_queue.state_ids[tid];
    }

    template <>
    __device__ __forceinline__ uint32_t
    get_state_idx<MicroBtdf>(const uint32_t tid) const {
        return ggx_btdf_queue.state_ids[tid];
    }

    template <>
    __device__ __forceinline__ uint32_t
    get_state_idx<MixtureBrdf>(const uint32_t tid) const {
        return mixture_queue.state_ids[tid];
    }
};

struct WorkCounter {
    uint32_t* count;

    WorkCounter() { cuda_malloc<uint32_t>(&count, sizeof(uint32_t)); }

    void cleanup() { cuda_free(count); }

    __device__ __forceinline__ uint32_t atomic_add() {
        return atomicAdd(count, 1);
    }

    __device__ __forceinline__ void reset(const uint32_t v = 0) { *count = v; }
};

struct RandomStates {
    Random* rnds;

    RandomStates() : rnds(nullptr) {}

    RandomStates(const uint32_t num) {
        cuda_malloc<Random>(&rnds, sizeof(Random) * num);

        std::vector<Random> host_states(num);
        for (uint32_t i = 0; i < num; i++) {
            host_states[i] = Random(i);
        }

        cuda_memcpy(rnds, host_states.data(), sizeof(Random) * num,
                    cudaMemcpyHostToDevice);
    }

    void cleanup() { cuda_free(rnds); }
};

struct PathState {
    Ray now_ray;
    Color throughput;
    float prev_pdf_bxdf;
    float distance;
    uint32_t prim_idx;

    __device__ PathState(const Ray& ray, const Color& thr,
                         const float prev_pdf_bxdf, const float dist,
                         const uint32_t prim_idx)
        : now_ray(ray),
          throughput(thr),
          prev_pdf_bxdf(prev_pdf_bxdf),
          distance(dist),
          prim_idx(prim_idx) {}
};

struct PathStates {
    RaySOA rays;
    ColorSOA throughputs;
    float* prev_pdfs_bxdf;
    float* distances;
    uint32_t* prim_ids;

    PathStates() : distances(nullptr), prim_ids(nullptr) {}

    PathStates(const uint32_t num) {
        rays = RaySOA(num);
        throughputs = ColorSOA(num);
        cuda_malloc<float>(&prev_pdfs_bxdf, sizeof(float) * num);
        cuda_malloc<float>(&distances, sizeof(float) * num);
        cuda_malloc<uint32_t>(&prim_ids, sizeof(uint32_t) * num);
    }

    void cleanup() {
        rays.cleanup();
        throughputs.cleanup();
        cuda_free(prev_pdfs_bxdf);
        cuda_free(distances);
        cuda_free(prim_ids);
    }

    __device__ PathState operator[](const uint32_t i) const {
        return PathState(rays[i], throughputs[i], prev_pdfs_bxdf[i],
                         distances[i], prim_ids[i]);
    }

    __device__ void set(const Ray& ray, const Color& thr, const uint32_t i) {
        // in generation kernel
        rays.set(ray, i);
        throughputs.set(thr, i);
    }

    __device__ void set(const float dist, const uint32_t prim_idx,
                        const uint32_t i) {
        // in intersection kernel
        distances[i] = dist;
        prim_ids[i] = prim_idx;
    }

    __device__ void set(const Ray& new_ray, const Color& new_thr,
                        const float pdf_bxdf, const uint32_t i) {
        // in material kernel
        rays.set(new_ray, i);
        throughputs.set(new_thr, i);
        prev_pdfs_bxdf[i] = pdf_bxdf;
    }
};

struct NeeState {
    Ray shadow_ray;
    Color value;
    float to_light_len;
    uint32_t light_idx;
    uint32_t pixel_idx;

    __device__ NeeState(const Ray& ray, const Color& val, const float len,
                        const uint32_t light_idx, const uint32_t pixel_idx)
        : shadow_ray(ray),
          value(val),
          to_light_len(len),
          light_idx(light_idx),
          pixel_idx(pixel_idx) {}
};

struct ShadowrayQueue {
    RaySOA shadow_rays;
    ColorSOA values;
    float* to_light_lens;
    uint32_t* light_ids;
    uint32_t* pixel_ids;
    uint32_t* counter;

    ShadowrayQueue()
        : light_ids(nullptr),
          to_light_lens(nullptr),
          pixel_ids(nullptr),
          counter(nullptr) {}

    ShadowrayQueue(const uint32_t pixel_num) {
        shadow_rays = RaySOA(pixel_num);
        values = ColorSOA(pixel_num);
        cuda_malloc<float>(&to_light_lens, sizeof(float) * pixel_num);
        cuda_malloc<uint32_t>(&light_ids, sizeof(uint32_t) * pixel_num);
        cuda_malloc<uint32_t>(&pixel_ids, sizeof(uint32_t) * pixel_num);
        cuda_malloc<uint32_t>(&counter, sizeof(uint32_t));
    }

    void cleanup() {
        shadow_rays.cleanup();
        values.cleanup();
        cuda_free(to_light_lens);
        cuda_free(light_ids);
        cuda_free(pixel_ids);
        cuda_free(counter);
    }

    __device__ NeeState operator[](const uint32_t i) const {
        return NeeState(shadow_rays[i], values[i], to_light_lens[i],
                        light_ids[i], pixel_ids[i]);
    }

    __device__ void set(const Ray& ray, const Color& val, const float len,
                        const uint32_t light_idx, const uint32_t pixel_idx) {
        uint32_t i = atomicAdd(counter, 1);
        shadow_rays.set(ray, i);
        values.set(val, i);
        to_light_lens[i] = len;
        light_ids[i] = light_idx;
        pixel_ids[i] = pixel_idx;
    }

    __device__ void reset_counter(const uint32_t v = 0) { *counter = v; }
};
}  // namespace rmx