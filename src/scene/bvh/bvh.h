#pragma once

#include "scene/aabb.h"
#include "scene/primitive.h"

namespace rmx {

enum class BVHType { LBVH, HPLOC, FUSED };

constexpr uint32_t CI = 2;
constexpr uint32_t CT = 3;
constexpr uint8_t WIDE_SIZE = 8;
constexpr uint32_t BUILD_BVH_BLOCKSIZE = 128;

struct HostBVH2 {
    struct Node {
        AABB bbox;
        uint32_t left, right;  // left = INVALID_IDX -> leaf

        Node(const AABB& bbox, const uint32_t left, const uint32_t right)
            : bbox(bbox), left(left), right(right) {}
    };

    std::vector<Node> nodes;

    void cpu_builder(const std::vector<Primitive>& prims);

    void eval(const std::vector<Primitive>& prims) const {
        float sah = 0.f;
        float root_area_inv =
            nodes.size() == 0 ? 1.f : 1.f / nodes[0].bbox.get_area();

        for (const Node& node : nodes) {
            if (node.left == INVALID_IDX) {
                sah += prims[node.right].shape.get_bbox().get_area() * CI *
                       root_area_inv;
            } else {
                sah += node.bbox.get_area() * CT * root_area_inv;
            }
        }

        std::cout << "SAH of CPU BVH2: " << sah << std::endl;
    }
};

struct BVH2 {
    struct Node {
        AABB bbox;
        uint32_t left, right;  // left = INVALID_IDX -> leaf

        __host__ __device__ Node()
            : bbox(AABB()), left(INVALID_IDX), right(0) {}

        __host__ __device__ Node(const AABB& bbox, const uint32_t left,
                                 const uint32_t right)
            : bbox(bbox), left(left), right(right) {}

        __host__ __device__ __forceinline__ bool is_leaf() const {
            return left == INVALID_IDX;
        }
    };

    uint32_t root_idx;
    uint32_t node_num;
    Node* nodes;

    BVH2() : nodes(nullptr) {}

    BVH2(const Node* state_nodes, const uint32_t* state_root_idx,
         const uint32_t prim_num) {
        node_num = 2 * prim_num - 1;
        cuda_malloc<Node>(&nodes, sizeof(Node) * node_num);
        cuda_memcpy(nodes, state_nodes, sizeof(Node) * node_num,
                    cudaMemcpyDeviceToDevice);

        cuda_memcpy(&root_idx, state_root_idx, sizeof(uint32_t),
                    cudaMemcpyDeviceToHost);
    }

    void cleanup() { cuda_free(nodes); }
};

struct BVH2BuildState {
    AABB* scene_bbox;
    BVH2::Node* nodes;
    uint32_t* cluster_ids;
    uint32_t* parent_ids;
    uint32_t* cluster_counter;
    uint32_t* root_idx;
    float* sah;
    uint32_t prim_num;

    BVH2BuildState(const uint32_t prim_num_) {
        prim_num = prim_num_;
        uint32_t node_num = 2 * prim_num - 1;
        AABB empty = AABB();

        cuda_malloc<AABB>(&scene_bbox, sizeof(AABB));
        cuda_malloc<BVH2::Node>(&nodes, sizeof(BVH2::Node) * node_num);
        cuda_malloc<uint32_t>(&cluster_ids, sizeof(uint32_t) * prim_num);
        cuda_malloc<uint32_t>(&parent_ids, sizeof(uint32_t) * prim_num);
        cuda_malloc<uint32_t>(&cluster_counter, sizeof(uint32_t));
        cuda_malloc<float>(&sah, sizeof(float));
        cuda_malloc<uint32_t>(&root_idx, sizeof(uint32_t));

        std::vector<BVH2::Node> host_nodes(node_num, BVH2::Node());
        cuda_memcpy(nodes, host_nodes.data(), sizeof(BVH2::Node) * node_num,
                    cudaMemcpyHostToDevice);

        cuda_memcpy(scene_bbox, &empty, sizeof(AABB), cudaMemcpyHostToDevice);
        cuda_memset(parent_ids, -1, sizeof(uint32_t) * prim_num);
        cuda_memcpy(cluster_counter, &prim_num, sizeof(uint32_t),
                    cudaMemcpyHostToDevice);
        cuda_memset(sah, 0, sizeof(float));
        cuda_memset(root_idx, 0, sizeof(uint32_t));
    }

    void cleanup() {
        cuda_free(scene_bbox);
        cuda_free(nodes);
        cuda_free(cluster_ids);
        cuda_free(parent_ids);
        cuda_free(cluster_counter);
        cuda_free(sah);
        cuda_free(root_idx);
    }

    void display_sah() const {
        float host_sah;
        cuda_memcpy(&host_sah, sah, sizeof(float), cudaMemcpyDeviceToHost);
        printf("SAH of BVH2: %f\n", host_sah);
    }
};

__global__ void eval_bvh2_kernel(BVH2BuildState state, const Primitive* prims);

inline uint32_t wide_node_num(const uint32_t prim_num) {
    uint32_t k = static_cast<uint32_t>(WIDE_SIZE);
    uint64_t s = prim_num * k / (2 * k - 2);
    return static_cast<uint32_t>(s);
}

struct WideBVH {
    struct Node {
        AABB bbox;
        // INVALID_IDX -> empty slot, least bit is set -> leaf
        uint32_t child_ids[WIDE_SIZE];
        // for compressed wide bvh
        uint32_t prim_base;
        uint32_t inner_child_base;
        uint8_t valid_num;
        uint8_t leaf_num;

        __host__ __device__ __forceinline__ void valid_child_num(
            uint8_t* inner_num, uint8_t* leaf_num) const {
            for (uint8_t i = 0; i < valid_num; i++) {
                if (child_ids[i] & 1) {
                    *leaf_num += 1;
                }
            }
            *inner_num = valid_num - *leaf_num;
        }

        __host__ __device__ void display(const uint32_t idx) const {
            printf("%d ->", idx);
            for (uint8_t i = 0; i < WIDE_SIZE; i++) {
                if (child_ids[i] == INVALID_IDX) {
                    printf(" -1");
                } else if (child_ids[i] & 1) {
                    printf(" %d(l)", child_ids[i] >> 1);
                } else {
                    printf(" %d", child_ids[i] >> 1);
                }
            }
            printf("\n");
        }
    };

    Node* nodes;
    uint32_t node_num;

    WideBVH() : nodes(nullptr) {}

    WideBVH(const Node* state_nodes, const uint32_t* state_node_num) {
        cuda_memcpy(&node_num, state_node_num, sizeof(uint32_t),
                    cudaMemcpyDeviceToHost);

        cuda_malloc<Node>(&nodes, sizeof(Node) * node_num);
        cuda_memcpy(nodes, state_nodes, sizeof(Node) * node_num,
                    cudaMemcpyDeviceToDevice);
    }

    void cleanup() { cuda_free(nodes); }

    void display() const {
        Node* host_nodes = (Node*)malloc(sizeof(Node) * node_num);
        cuda_memcpy(host_nodes, nodes, sizeof(Node) * node_num,
                    cudaMemcpyDeviceToHost);
        for (uint32_t i = 0; i < node_num; i++) {
            host_nodes[i].display(i);
        }

        free(host_nodes);
    }
};

struct Cluster {
    AABB bbox;
    uint32_t refs[WIDE_SIZE / 2];
    uint8_t refs_num;
};

struct SharedRefs {
    uint32_t refs[WIDE_SIZE / 2];
};

struct FusedCollapseState {
    AABB* scene_bbox;
    WideBVH::Node* nodes;
    uint32_t* node_counter;
    AABB* leaf_bounds;
    Cluster* clusters;
    uint32_t* cluster_ids;
    uint32_t* parent_ids;
    uint32_t* cluster_counter;
    uint32_t prim_num;
    uint32_t bvh2_last_idx;

    FusedCollapseState(const uint32_t prim_num_) {
        prim_num = prim_num_;
        uint32_t bvh2_node_num = 2 * prim_num - 1;
        bvh2_last_idx = bvh2_node_num - 1;
        uint32_t node_num = wide_node_num(prim_num);
        AABB empty = AABB();

        cuda_malloc<AABB>(&scene_bbox, sizeof(AABB));
        cuda_malloc<WideBVH::Node>(&nodes, sizeof(WideBVH::Node) * node_num);
        cuda_malloc<uint32_t>(&node_counter, sizeof(uint32_t));

        cuda_malloc<Cluster>(&clusters, sizeof(Cluster) * (prim_num - 1));
        cuda_malloc<AABB>(&leaf_bounds, sizeof(AABB) * prim_num);

        cuda_malloc<uint32_t>(&cluster_ids, sizeof(uint32_t) * prim_num);
        cuda_malloc<uint32_t>(&parent_ids, sizeof(uint32_t) * prim_num);
        cuda_malloc<uint32_t>(&cluster_counter, sizeof(uint32_t));

        cuda_memcpy(scene_bbox, &empty, sizeof(AABB), cudaMemcpyHostToDevice);
        cuda_memset(node_counter, 0, sizeof(uint32_t));
        cuda_memset(parent_ids, -1, sizeof(uint32_t) * prim_num);
        cuda_memcpy(cluster_counter, &prim_num, sizeof(uint32_t),
                    cudaMemcpyHostToDevice);
    }

    void cleanup() {
        cuda_free(scene_bbox);
        cuda_free(nodes);
        cuda_free(node_counter);
        cuda_free(clusters);
        cuda_free(cluster_ids);
        cuda_free(parent_ids);
        cuda_free(cluster_counter);
        cuda_free(leaf_bounds);
    }
};
}  // namespace rmx