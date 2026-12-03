#pragma once

#include "cwbvh.h"

namespace rmx {

constexpr uint32_t STACK_SIZE = 64;

using StackEntry = uint64_t;

__device__ __forceinline__ StackEntry make_node_group(const uint32_t base,
                                                      const uint8_t imask,
                                                      const uint8_t hits) {
    // <-- node base idx (32bit) --> <-- imask (8bit) -->
    // <-- padding (16bit, 0) --> <-- hits (8bit) -->
    // 9 ~ 24bit = 0
    return ((uint64_t)(base) << 32) | ((uint64_t)(imask) << 24) |
           (uint64_t)(hits);
}

__device__ __forceinline__ StackEntry make_prim_group(const uint32_t base,
                                                      const uint8_t hits) {
    // <-- primitive base idx (32bit) --> <-- padding (24bit, 1) -->
    // <-- hits (8bit) -->
    // 9 ~ 32bit = 1
    return ((uint64_t)(base) << 32) | ((uint64_t)(0xffffff) << 8) |
           ((uint64_t)(hits));
}

__device__ __forceinline__ bool is_node_group(const StackEntry& entry) {
    return ((entry >> 9) & 1) == 0;
}

__device__ __forceinline__ bool is_empty_group(const StackEntry& entry) {
    // check if hits = 0
    return (uint8_t)entry == 0;
}

__device__ inline uint32_t pop_node(StackEntry& entry, const uint32_t oct) {
    uint32_t base = (uint32_t)(entry >> 32);
    uint32_t hits = (uint32_t)(entry) & 0xff;
    uint32_t imask = (uint32_t)(entry >> 24) & 0xff;
    uint32_t priority = 31 - __clz(hits);
    uint32_t slot = priority ^ ((WIDE_SIZE - 1) ^ oct);
    uint32_t offset = __popc(imask & ((1u << slot) - 1u));

    hits &= ~(1u << priority);
    entry = make_node_group(base, (uint8_t)imask, (uint8_t)hits);

    return base + offset;
}

__device__ inline uint32_t pop_primitive(StackEntry& entry) {
    uint32_t base = (uint32_t)(entry >> 32);
    uint8_t hits = (uint8_t)(entry);
    uint32_t slot = __ffs(hits) - 1;

    hits &= hits - 1;
    entry = make_prim_group(base, hits);

    return base + slot;
}

__device__ inline bool hit_quantized_bbox(const Ray& ray, HitRecord* record,
                                          const CWBVH::Node& node,
                                          const uint8_t idx) {
    float tmin = 0.f, tmax = INF;
    for (uint8_t a = 0; a < 3; a++) {
        float d_inv = 1.f / ray.dir[a];
        float o_dash = (node.org[a] - ray.org[a]) * d_inv;
        float d_dash = decode_exp(node.exp[a]) * d_inv;

        float t0 = std::fma((float)node.qbbox[idx][a], d_dash, o_dash);
        float t1 = std::fma((float)node.qbbox[idx][a + 3], d_dash, o_dash);

        if (d_inv < 0.f) {
            swap_float(t0, t1);
        }

        tmin = t0 > tmin ? t0 : tmin;
        tmax = t1 < tmax ? t1 : tmax;
        if (tmax < tmin || record->distance < tmin) {
            return false;
        }
    }

    return true;
}

__device__ inline void intersect_children(const Ray& ray, HitRecord* record,
                                          const CWBVH::Node& node,
                                          StackEntry& group,
                                          StackEntry& prim_group,
                                          const uint32_t oct) {
    uint8_t node_his = 0, prim_hits = 0;
    for (uint8_t i = 0; i < WIDE_SIZE; i++) {
        uint8_t meta = node.meta_data[i];
        if (meta == 0 || !hit_quantized_bbox(ray, record, node, i)) {
            // invalid child
            continue;
        }

        if ((meta >> 1) & 1) {
            // leaf
            prim_hits = prim_hits | (1 << (meta >> 2));
        } else {
            // internal node
            node_his = node_his | (1 << (i ^ ((WIDE_SIZE - 1) ^ oct)));
        }
    }

    group = make_node_group(node.inner_child_base, node.imask, node_his);
    prim_group = make_prim_group(node.prim_base, prim_hits);
}

__device__ inline bool closest_hit_cwbvh(const Primitive* prims,
                                         const CWBVH& cwbvh, const Ray& ray,
                                         HitRecord* record) {
    StackEntry stack[STACK_SIZE];
    uint32_t size = 0;
    StackEntry group;
    StackEntry prim_group;

    uint32_t oct = (ray.dir.x < 0.f ? 1 : 0) | (ray.dir.y < 0.f ? 2 : 0) |
                   (ray.dir.z < 0.f ? 4 : 0);

    intersect_children(ray, record, cwbvh.nodes[0], group, prim_group, oct);

    while (size < STACK_SIZE) {
        while (!is_empty_group(prim_group)) {
            uint32_t prim_idx = pop_primitive(prim_group);
            prims[prim_idx].hit(ray, record);
        }

        if (is_empty_group(group)) {
            if (size <= 0) {
                break;
            }
            size--;
            group = stack[size];
        }

        if (is_node_group(group)) {
            CWBVH::Node node = cwbvh.nodes[pop_node(group, oct)];

            if (!is_empty_group(group)) {
                stack[size] = group;
                size++;
            }

            intersect_children(ray, record, node, group, prim_group, oct);
        } else {
            prim_group = group;
            group = 0;
        }
    }

    return record->id != INVALID_IDX;
}

__device__ inline bool any_hit_cwbvh(const Primitive* prims, const CWBVH& cwbvh,
                                     const Ray& ray, HitRecord* record,
                                     const uint32_t light_idx) {
    StackEntry stack[STACK_SIZE];
    uint32_t size = 0;
    StackEntry group;
    StackEntry prim_group;
    uint32_t oct = (ray.dir.x < 0.f ? 1 : 0) | (ray.dir.y < 0.f ? 2 : 0) |
                   (ray.dir.z < 0.f ? 4 : 0);

    intersect_children(ray, record, cwbvh.nodes[0], group, prim_group, oct);

    while (size < STACK_SIZE) {
        while (!is_empty_group(prim_group)) {
            uint32_t prim_idx = pop_primitive(prim_group);
            if (prim_idx == light_idx) {
                continue;
            }

            prims[prim_idx].hit(ray, record);
            if (record->id != INVALID_IDX) {
                return true;
            }
        }

        if (is_empty_group(group)) {
            if (size <= 0) {
                break;
            }
            size--;
            group = stack[size];
        }

        if (is_node_group(group)) {
            CWBVH::Node node = cwbvh.nodes[pop_node(group, oct)];

            if (!is_empty_group(group)) {
                stack[size] = group;
                size++;
            }

            intersect_children(ray, record, node, group, prim_group, oct);
        } else {
            prim_group = group;
            group = 0;
        }
    }

    return false;
}
}  // namespace rmx