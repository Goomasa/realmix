#include "bvhUtils.h"
#include "linearBuilder.h"

namespace rmx {

__global__ void lbvh_build_kernel(BVH2BuildState state,
                                  const uint64_t* morton_codes) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    uint32_t prim_num = state.prim_num;
    if (tid >= prim_num) {
        return;
    }

    uint32_t left = tid;
    uint32_t right = tid;
    uint32_t node_idx = state.cluster_ids[tid];

    while (true) {
        uint32_t split = find_parent(left, right, prim_num, morton_codes);
        uint32_t parent_idx = prim_num + split;
        BVH2::Node& parent = state.nodes[parent_idx];
        bool from_left = split == right;

        if (from_left) {
            parent.left = node_idx;
        } else {
            parent.right = node_idx;
        }

        WorkSlot<uint32_t> arrival(state.parent_ids[split]);
        uint32_t other_end = arrival.exchange(from_left ? left : right,
                                              cuda::memory_order_acq_rel);

        if (other_end == INVALID_IDX) {
            return;
        }

        if (from_left) {
            right = other_end;
        } else {
            left = other_end;
        }

        parent.bbox =
            state.nodes[parent.left].bbox + state.nodes[parent.right].bbox;
        node_idx = parent_idx;

        if (left == 0 && right == prim_num - 1) {
            *state.root_idx = node_idx;
            return;
        }
    }
}
}  // namespace rmx