#include <algorithm>

#include "bvh.h"
#include "bvhUtils.h"

namespace rmx {

inline AABB scene_bbox(const std::vector<const Primitive*>& prims) {
    AABB bbox = AABB();
    for (const Primitive* prim : prims) {
        bbox = bbox + prim->shape.get_bbox();
    }
    return bbox;
}

inline void sort_primitives(std::vector<const Primitive*>* prims,
                            const uint8_t axis) {
    std::sort(prims->begin(), prims->end(),
              [axis](const Primitive* a, const Primitive* b) {
                  return a->shape.get_center()[axis] <
                         b->shape.get_center()[axis];
              });
}

void HostBVH2::cpu_builder(const std::vector<Primitive>& prims) {
    if (prims.size() == 0) {
        return;
    }

    std::vector<std::vector<const Primitive*>> prims_tree = {{}};
    for (const Primitive& prim : prims) {
        prims_tree[0].emplace_back(&prim);
    }
    nodes.emplace_back(HostBVH2::Node(scene_bbox(prims_tree[0]), 0, 0));

    for (uint32_t idx = 0; idx < prims.size() * 2 - 1; idx++) {
        std::vector<const Primitive*>* prims_in_bbox = &prims_tree[idx];
        uint32_t size = prims_in_bbox->size();

        if (size == 1) {
            nodes[idx].left = INVALID_IDX;
            nodes[idx].right = prims_in_bbox->at(0)->id;
            continue;
        }

        uint32_t partition = 1;
        uint8_t best_axis = 0;
        float min_cost = INF;
        std::vector<float> left_areas(size - 1);

        for (uint8_t a = 0; a < 3; a++) {
            sort_primitives(prims_in_bbox, a);

            AABB left_bbox = AABB(), right_bbox = AABB();
            for (uint32_t i = 0; i < size - 1; i++) {
                left_bbox = left_bbox + prims_in_bbox->at(i)->shape.get_bbox();
                left_areas[i] = left_bbox.get_area();
            }

            for (uint32_t i = size - 1; i >= 1; i--) {
                right_bbox =
                    right_bbox + prims_in_bbox->at(i)->shape.get_bbox();
                float cost =
                    left_areas[i - 1] * i + right_bbox.get_area() * (size - i);
                if (cost < min_cost) {
                    min_cost = cost;
                    partition = i;
                    best_axis = a;
                }
            }
        }

        sort_primitives(prims_in_bbox, best_axis);

        std::vector<const Primitive*> left_prims(
            prims_in_bbox->begin(), prims_in_bbox->begin() + partition);
        std::vector<const Primitive*> right_prims(
            prims_in_bbox->begin() + partition, prims_in_bbox->end());
        prims_in_bbox->clear();
        prims_in_bbox->shrink_to_fit();

        nodes[idx].left = nodes.size();
        nodes.emplace_back(HostBVH2::Node(scene_bbox(left_prims), 0, 0));
        nodes[idx].right = nodes.size();
        nodes.emplace_back(HostBVH2::Node(scene_bbox(right_prims), 0, 0));

        prims_tree.emplace_back(std::move(left_prims));
        prims_tree.emplace_back(std::move(right_prims));
    }
}

/*
__global__ void sah_build_kernel(BVH2BuildState state, const Primitive* prims) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    uint32_t prim_num = state.prim_num;
    bool lane_active = tid < prim_num;
    if (tid == 0) {
        publish_work_item<uint32_t>(&state.parent_ids[0], 0);
        state.nodes[0] = BVH2::Node(*state.scene_bbox, 0, prim_num - 1);
        *state.cluster_counter = 1;  // use as node counter
        *state.root_idx = 0;
    }

    while (lane_active) {
        // state.parent_ids[tid] = BVH2 node idx
        uint32_t node_idx = load_work_item<uint32_t>(&state.parent_ids[tid]);
        if (node_idx == INVALID_IDX) {
            continue;
        }

        BVH2::Node* node = &state.nodes[node_idx];
        if (node->left == node->right) {
            // leaf
            node->left = INVALID_IDX;
            lane_active = false;
            break;
        }

        AABB left_areas[128];
        AABB left_bbox = AABB(), right_bbox = AABB();
        const uint32_t step = (node->right - node->left) / 128 + 1;
        const uint32_t start = node->left, end = node->right;
        uint32_t partition = start;
        float min_cost = INF;

        BVH2::Node left_node(AABB(), start, INVALID_IDX);
        BVH2::Node right_node(AABB(), INVALID_IDX, end);

        for (uint32_t i = start; i < end; i++) {
            left_bbox.grow(prims[i].shape.get_bbox());
            if ((i - start) % step == 0) {
                left_areas[(i - start) / step] = left_bbox;
            }
        }

        for (int32_t i = end - 1; i >= (int32_t)start; i--) {
            right_bbox.grow(prims[i + 1].shape.get_bbox());
            if ((i - start) % step != 0) {
                continue;
            }

            float cost =
                left_areas[(i - start) / step].get_area() * (i - start + 1) +
                right_bbox.get_area() * (end - i);
            if (cost < min_cost) {
                min_cost = cost;
                partition = i;
                left_node.bbox = left_areas[(i - start) / step];
                right_node.bbox = right_bbox;
            }
        }

        left_node.right = partition;
        right_node.left = partition + 1;

        uint32_t left_idx = atomicAdd(state.cluster_counter, 2);
        uint32_t right_idx = left_idx + 1;
        node->left = left_idx;
        node->right = right_idx;

        state.nodes[left_idx] = left_node;
        state.nodes[right_idx] = right_node;

        publish_work_item<uint32_t>(&state.parent_ids[tid], left_idx);
        publish_work_item<uint32_t>(&state.parent_ids[right_idx / 2],
                                    right_idx);
    }
}
*/
}  // namespace rmx