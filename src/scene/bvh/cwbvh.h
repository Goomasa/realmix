#pragma once

#include <bit>

#include "bvh.h"

namespace rmx {

// compressed wide bvh
struct CWBVH {
    struct Node {
        // [[qlo.x, qlo.y, qlo.z, qhi.x, qhi.y, qhi.z], ...]
        uint8_t qbbox[WIDE_SIZE][6];
        // (relative idx)(leaf -> 1)(invalid -> 0)
        uint8_t meta_data[WIDE_SIZE];
        uint32_t prim_base;
        uint32_t inner_child_base;
        uint8_t imask;
        uint8_t exp[3];  // IEEE 754
        Point3 org;
    };

    Node* nodes;
    uint32_t node_num;

    CWBVH() : nodes(nullptr) {}

    CWBVH(const Node* state_nodes, const uint32_t* state_node_num) {
        cudaMemcpy(&node_num, state_node_num, sizeof(uint32_t),
                   cudaMemcpyDeviceToHost);

        cuda_malloc<Node>(&nodes, sizeof(Node) * node_num);
        cuda_memcpy(nodes, state_nodes, sizeof(Node) * node_num,
                    cudaMemcpyDeviceToDevice);
    }

    void cleanup() { cuda_free(nodes); }

    void eval(const AABB* device_scene_bbox) const {
        AABB scene_bbox = AABB();
        cuda_memcpy(&scene_bbox, device_scene_bbox, sizeof(AABB),
                    cudaMemcpyDeviceToHost);

        std::vector<Node> host_nodes(node_num);
        cuda_memcpy(host_nodes.data(), nodes, sizeof(Node) * node_num,
                    cudaMemcpyDeviceToHost);

        float sah = 0.f;
        uint32_t internal_node_num = 0;
        float root_area_inv = 1.f / scene_bbox.get_area();

        for (const Node& node : host_nodes) {
            for (uint8_t i = 0; i < WIDE_SIZE; i++) {
                if (node.meta_data[i] == 0) {
                    continue;
                }

                AABB bbox;
                for (uint8_t a = 0; a < 3; a++) {
                    float scale =
                        std::bit_cast<float>((uint32_t)node.exp[a] << 23);
                    bbox.bmin.set(node.org[a] + scale * (float)node.qbbox[i][a],
                                  a);
                    bbox.bmax.set(
                        node.org[a] + scale * (float)node.qbbox[i][a + 3], a);
                }

                sah += bbox.get_area() * root_area_inv;
                internal_node_num++;
            }
        }

        float occupancy =
            (float)internal_node_num / (float)(node_num * WIDE_SIZE);
        std::cout << "Node occupancy: " << occupancy << std::endl;
        std::cout << "SAH of CWBVH: " << sah << std::endl;
    }
};

__device__ inline uint8_t encode_exp(const float width) {
    float x = float_max(__fdiv_ru(width, 255.f), 0x1p-126f);
    uint32_t bits = __float_as_uint(x);
    uint32_t exp = (bits >> 23) & 0xff;
    uint32_t man = bits & 0x007fffff;

    return (uint8_t)(exp + (man != 0));
}

__device__ __forceinline__ float decode_exp(const uint8_t exp) {
    return __uint_as_float((uint32_t)exp << 23);
}

__device__ __forceinline__ uint8_t quantize_bmin(const float bmin,
                                                 const float p,
                                                 const float inv_scale) {
    return (uint8_t)__float2int_rd(__fmul_rd(__fsub_rd(bmin, p), inv_scale));
}

__device__ __forceinline__ uint8_t quantize_bmax(const float bmax,
                                                 const float p,
                                                 const float inv_scale) {
    return (uint8_t)__float2int_ru(__fmul_ru(__fsub_ru(bmax, p), inv_scale));
}

struct CompressState {
    CWBVH::Node* nodes;
    uint32_t* prim_ids;   // reassigned primitive indices
    uint32_t* inner_ids;  // reassigned inner node indices
    uint32_t* leaf_counter;
    uint32_t* inner_counter;

    CompressState(const uint32_t prim_num) {
        uint32_t node_num = wide_node_num(prim_num);

        cuda_malloc<CWBVH::Node>(&nodes, sizeof(CWBVH::Node) * node_num);
        cuda_malloc<uint32_t>(&prim_ids, sizeof(uint32_t) * prim_num);
        cuda_malloc<uint32_t>(&inner_ids, sizeof(uint32_t) * node_num);
        cuda_malloc<uint32_t>(&leaf_counter, sizeof(uint32_t));
        cuda_malloc<uint32_t>(&inner_counter, sizeof(uint32_t));

        uint32_t tmpv = 1;
        cuda_memset(leaf_counter, 0, sizeof(uint32_t));
        cuda_memcpy(inner_counter, &tmpv, sizeof(uint32_t),
                    cudaMemcpyHostToDevice);
        cuda_memset(inner_ids, 0, sizeof(uint32_t) * node_num);
    }

    void cleanup() {
        cuda_free(nodes);
        cuda_free(prim_ids);
        cuda_free(inner_ids);
        cuda_free(leaf_counter);
        cuda_free(inner_counter);
    }
};

using WorkPair = uint64_t;

__device__ __forceinline__ uint32_t get_bvh2_idx(const WorkPair& pair) {
    return static_cast<uint32_t>(pair >> 32);
}

__device__ __forceinline__ uint32_t get_cwnode_idx(const WorkPair& pair) {
    return static_cast<uint32_t>(pair);
}

__host__ __device__ __forceinline__ WorkPair
pack_work_pair(const uint32_t bvh2_idx, const uint32_t cwbvh_idx) {
    return static_cast<WorkPair>(cwbvh_idx) |
           (static_cast<WorkPair>(bvh2_idx) << 32);
}

struct HplocCollapseState {
    WorkPair* work_pairs;
    uint32_t* thread_counter;
    uint32_t* block_counter;

    HplocCollapseState(const BVH2BuildState& bvh2_state) {
        uint32_t prim_num = bvh2_state.prim_num;
        uint32_t node_num = wide_node_num(prim_num);
        uint32_t bvh2_root_idx;
        cuda_memcpy(&bvh2_root_idx, bvh2_state.root_idx, sizeof(uint32_t),
                    cudaMemcpyDeviceToHost);

        cuda_malloc<WorkPair>(&work_pairs, sizeof(WorkPair) * prim_num);
        cuda_malloc<uint32_t>(&thread_counter, sizeof(uint32_t));
        cuda_malloc<uint32_t>(&block_counter, sizeof(uint32_t));

        uint32_t tmpv = 1;
        std::vector<WorkPair> tmp_pairs(prim_num, UINT64_MAX);
        tmp_pairs[0] = pack_work_pair(bvh2_root_idx, 0);

        cuda_memcpy(work_pairs, tmp_pairs.data(), sizeof(WorkPair) * prim_num,
                    cudaMemcpyHostToDevice);
        cuda_memcpy(thread_counter, &tmpv, sizeof(uint32_t),
                    cudaMemcpyHostToDevice);
        cuda_memset(block_counter, 0, sizeof(uint32_t));
    }

    void cleanup() {
        cuda_free(work_pairs);
        cuda_free(thread_counter);
        cuda_free(block_counter);
    }
};
}  // namespace rmx