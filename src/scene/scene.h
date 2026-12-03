#pragma once

#include <cuda_runtime.h>

#include <string>
#include <vector>

#include "bvh/bvh.h"
#include "bvh/cwbvh.h"
#include "bvh/intersection.h"
#include "material/materials.h"
#include "primitive.h"
#include "util/cudaUtils.h"

namespace rmx {

enum class RenderMode { CPU_TEST, CPU, MEGAKERNEL, WAVEFRONT, BVH_TEST };

inline void display_mode(const RenderMode& mode) {
    switch (mode) {
        case RenderMode::CPU: {
            std::cout << "mode: cpu" << std::endl;
        } break;
        case RenderMode::CPU_TEST: {
            std::cout << "mode: cpu-test" << std::endl;
        } break;
        case RenderMode::WAVEFRONT: {
            std::cout << "mode: wavefront" << std::endl;
        } break;
        case RenderMode::BVH_TEST: {
            std::cout << "mode: bvh performance" << std::endl;
        } break;
        default: {
            std::cout << "mode: megakernel" << std::endl;
        } break;
    }
}

struct HostScene {
    std::vector<Primitive> primitives;
    std::vector<Bxdf> bxdfs;
    std::vector<uint32_t> lights;
    Color background;
    HostBVH2 bvh2;

    HostScene() : background(Color()) {}

    HostScene(const Color& background) : background(background) {}

    void setup(const RenderMode& mode = RenderMode::CPU) {
        if (mode == RenderMode::CPU || mode == RenderMode::CPU_TEST) {
            bvh2.cpu_builder(primitives);
            bvh2.eval(primitives);
        }

        for (const Primitive& prim : primitives) {
            if (prim.is_light()) {
                lights.emplace_back(prim.id);
            }
        }

        std::cout << "size of lights: " << lights.size() << std::endl;
    }

    void load_obj(const std::string& filepath, const std::string& dirpath,
                  const float scale, const Vec3& translation);

    bool test_intersect(const Ray& ray, HitRecord* record) const {
        for (const Primitive& prim : primitives) {
            prim.hit(ray, record);
        }
        return record->id != INVALID_IDX;
    }

    bool intersect(const Ray& ray, HitRecord* record) const {
        if (primitives.size() == 0) {
            return false;
        }

        return intersect(ray, record, 0);
    }

    bool intersect(const Ray& ray, HitRecord* record,
                   const uint32_t idx) const {
        if (bvh2.nodes[idx].left == INVALID_IDX) {
            primitives[bvh2.nodes[idx].right].hit(ray, record);
        } else if (bvh2.nodes[idx].bbox.hit(ray, record)) {
            intersect(ray, record, bvh2.nodes[idx].left);
            intersect(ray, record, bvh2.nodes[idx].right);
        }

        return record->id != INVALID_IDX;
    }

    uint32_t sample_light_idx(Random* rnd, float* pdf) const {
        if (lights.size() == 0) {
            return INVALID_IDX;
        }

        *pdf *= 1.f / (float)lights.size();
        return lights[rnd->gen_uint() % lights.size()];
    }

    inline float pdf_sample_light_uniform() const {
        return lights.size() == 0 ? 0.f : 1.f / (float)lights.size();
    }

   private:
    inline uint32_t search_bxdf(const uint64_t id) const {
        for (uint32_t i = 0; i < bxdfs.size(); i++) {
            if (bxdfs[i].hashed_id == id) {
                return i;
            }
        }
        return INVALID_IDX;
    }
};

struct DeviceScene {
    Primitive* primitives;
    Bxdf* bxdfs;
    uint32_t* lights;
    uint32_t prim_num;
    uint32_t light_num;
    Color background;

    BVH2 bvh2;
    CWBVH cwbvh;

    DeviceScene() {
        primitives = nullptr;
        bxdfs = nullptr;
        lights = nullptr;
    }

    DeviceScene(const HostScene& host_scene) {
        prim_num = host_scene.primitives.size();
        light_num = host_scene.lights.size();
        background = host_scene.background;

        cuda_malloc<Primitive>(&primitives, sizeof(Primitive) * prim_num);
        cuda_memcpy(primitives, host_scene.primitives.data(),
                    sizeof(Primitive) * prim_num, cudaMemcpyHostToDevice);

        uint32_t bxdf_num = host_scene.bxdfs.size();
        cuda_malloc<Bxdf>(&bxdfs, sizeof(Bxdf) * bxdf_num);
        cuda_memcpy(bxdfs, host_scene.bxdfs.data(), sizeof(Bxdf) * bxdf_num,
                    cudaMemcpyHostToDevice);
        cuda_malloc<uint32_t>(&lights, sizeof(uint32_t) * light_num);
        cuda_memcpy(lights, host_scene.lights.data(),
                    sizeof(uint32_t) * light_num, cudaMemcpyHostToDevice);
    }

    void cleanup() {
        cuda_free(primitives);
        cuda_free(bxdfs);
        cuda_free(lights);
        bvh2.cleanup();
        cwbvh.cleanup();
    }

    void setup(const BVHType& bvh_type = BVHType::HPLOC) {
        bvh2 = BVH2();
        cwbvh = CWBVH();

        if (prim_num <= 1) {
            return;
        }

        if (bvh_type == BVHType::FUSED) {
            setup_bottomup_collapse();
        } else {
            setup_topdown_collapse(bvh_type);
        }
    }

    void setup_topdown_collapse(const BVHType& bvh_type);

    void setup_bottomup_collapse();

    void setup_bvh2();

    __device__ inline bool closest_hit(const Ray& ray,
                                       HitRecord* record) const {
        if (prim_num == 0) {
            return false;
        } else if (prim_num == 1) {
            primitives[0].hit(ray, record);
            return record->id != INVALID_IDX;
        }

        return closest_hit_cwbvh(primitives, cwbvh, ray, record);
    }

    __device__ inline bool any_hit(const Ray& ray, HitRecord* record,
                                   const uint32_t light_idx) const {
        if (prim_num == 0) {
            return false;
        } else if (prim_num == 1) {
            primitives[0].hit(ray, record);
            return record->id != INVALID_IDX && record->id != light_idx;
        }

        return any_hit_cwbvh(primitives, cwbvh, ray, record, light_idx);
    }

    __device__ inline bool closest_hit_bvh2(const Ray& ray, HitRecord* record) {
        if (prim_num == 0) {
            return false;
        } else if (prim_num == 1) {
            primitives[0].hit(ray, record);
            return record->id != INVALID_IDX;
        }

        BVH2::Node node;
        uint32_t stack[STACK_SIZE];
        uint32_t size = 0;
        stack[0] = bvh2.root_idx;
        size++;

        while (size > 0 && size <= STACK_SIZE) {
            size--;
            uint32_t idx = stack[size];
            node = bvh2.nodes[idx];

            if (node.is_leaf()) {
                primitives[node.right].hit(ray, record);
            } else if (node.bbox.hit(ray, record)) {
                stack[size] = node.left;
                stack[size + 1] = node.right;
                size += 2;
            }
        }

        return record->id != INVALID_IDX;
    }

    __device__ inline bool any_hit_bvh2(const Ray& ray, HitRecord* record,
                                        const uint32_t light_idx) {
        if (prim_num == 0) {
            return false;
        } else if (prim_num == 1) {
            primitives[0].hit(ray, record);
            return record->id != INVALID_IDX && record->id != light_idx;
        }

        BVH2::Node node;
        uint32_t stack[STACK_SIZE];
        uint32_t size = 0;
        stack[0] = bvh2.root_idx;
        size++;

        while (size > 0 && size <= STACK_SIZE) {
            size--;
            uint32_t idx = stack[size];
            node = bvh2.nodes[idx];

            if (node.is_leaf()) {
                if (node.right == light_idx) {
                    continue;
                }

                primitives[node.right].hit(ray, record);
                if (record->id != INVALID_IDX) {
                    return true;
                }
            } else if (node.bbox.hit(ray, record)) {
                stack[size] = node.left;
                stack[size + 1] = node.right;
                size += 2;
            }
        }

        return false;
    }

    __device__ inline uint32_t sample_light_idx(Random* rnd, float* pdf) const {
        if (light_num == 0) {
            return INVALID_IDX;
        }

        *pdf *= 1.f / (float)light_num;
        return lights[rnd->gen_uint() % light_num];
    }

    __device__ __forceinline__ float pdf_sample_light_uniform() const {
        return light_num == 0 ? 0.f : 1.f / (float)light_num;
    }
};
}  // namespace rmx