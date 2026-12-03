#include <bit>

#include "bvh.h"
#include "cwbvh.h"

namespace rmx {

__global__ void eval_bvh2_kernel(BVH2BuildState state, const Primitive* prims) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    uint32_t thread_num = gridDim.x * blockDim.x;

    float root_area_inv = 1.f / state.scene_bbox->get_area();

    for (uint32_t i = tid; i < state.prim_num * 2 - 1; i += thread_num) {
        BVH2::Node node = state.nodes[i];
        if (node.left == INVALID_IDX) {
            atomicAdd(state.sah, prims[node.right].shape.get_bbox().get_area() *
                                     CI * root_area_inv);
        } else {
            atomicAdd(state.sah, node.bbox.get_area() * CT * root_area_inv);
        }
    }
}

void CWBVH::eval(const AABB* device_scene_bbox) const {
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
                float scale = std::bit_cast<float>((uint32_t)node.exp[a] << 23);
                bbox.bmin.set(node.org[a] + scale * (float)node.qbbox[i][a], a);
                bbox.bmax.set(node.org[a] + scale * (float)node.qbbox[i][a + 3],
                              a);
            }

            sah += bbox.get_area() * root_area_inv;
            internal_node_num++;
        }
    }

    float occupancy = (float)internal_node_num / (float)(node_num * WIDE_SIZE);
    std::cout << "Node occupancy: " << occupancy << std::endl;
    std::cout << "SAH of CWBVH: " << sah << std::endl;
}
}  // namespace rmx