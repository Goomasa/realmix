// Portions of this file are derived from NexusBVH.
// https://github.com/pattimont/NexusBVH
//
// Licensed under the Apache License, Version 2.0.
// Modified for use in realmix.
//
// See LICENSES/NexusBVH-LICENSE.txt for the full license text.

#include "bvhUtils.h"
#include "fusedBuilder.h"
#include "hplocBuilder.h"
#include "linearBuilder.h"

namespace rmx {

__device__ __forceinline__ float merging_penalty(const uint32_t cluster_refn,
                                                 const uint32_t neighbor_refn) {
    return cluster_refn == neighbor_refn ? 1.f : 1.3f;
}

__device__ inline uint32_t load_indices(FusedCollapseState state,
                                        const uint32_t start,
                                        const uint32_t end,
                                        uint32_t& cluster_idx,
                                        const uint32_t offset) {
    uint32_t lane_id = threadIdx.x & (WARP_SIZE - 1);
    uint32_t index = lane_id - offset;
    bool valid_lane_id = index < float_min(end - start, MERGING_THRESHOLD);

    if (valid_lane_id) {
        cluster_idx = state.cluster_ids[start + index];
    }

    uint32_t valid_cluster_num = __popc(
        __ballot_sync(FULL_MASK, valid_lane_id && cluster_idx != INVALID_IDX));
    return valid_cluster_num;
}

__device__ inline void store_indices(FusedCollapseState state,
                                     const uint32_t prev_prim_num,
                                     const uint32_t cluster_idx,
                                     const uint32_t l_start) {
    uint32_t lane_id = threadIdx.x & (WARP_SIZE - 1);
    if (lane_id < prev_prim_num) {
        state.cluster_ids[l_start + lane_id] = cluster_idx;
    }
    __threadfence();
}

__device__ inline void union_refs(Cluster& cluster, const Cluster& left,
                                  const Cluster& right) {
    cluster.refs_num = left.refs_num + right.refs_num;

    for (uint8_t i = 0; i < left.refs_num; i++) {
        cluster.refs[i] = left.refs[i];
    }

    for (uint8_t j = 0; j < right.refs_num; j++) {
        cluster.refs[j + left.refs_num] = right.refs[j];
    }
}

__device__ uint32_t merge_clusters(FusedCollapseState state,
                                   SharedRefs* warp_refs, uint32_t& refs_slot,
                                   uint32_t& refs_dirty,
                                   const uint32_t prim_num,
                                   const uint32_t nearest_neighbor,
                                   uint32_t& cluster_idx, AABB& cluster_bbox,
                                   uint32_t& cluster_refn) {
    uint32_t lane_id = threadIdx.x & (WARP_SIZE - 1);
    bool lane_active = lane_id < prim_num;

    uint32_t nearest_neighbor_nn =
        __shfl_sync(FULL_MASK, nearest_neighbor, nearest_neighbor);
    bool mutual_neighbor = lane_active && lane_id == nearest_neighbor_nn;
    bool merge = mutual_neighbor && lane_id < nearest_neighbor;

    uint32_t merge_mask = __ballot_sync(FULL_MASK, merge);
    uint32_t merge_num = __popc(merge_mask);

    uint32_t base_idx;
    if (lane_id == 0) {
        base_idx = atomicAdd(state.cluster_counter, merge_num);
    }
    base_idx = __shfl_sync(FULL_MASK, base_idx, 0);

    uint32_t relative_idx = __popc(merge_mask & ((1u << lane_id) - 1u));

    AABB neighbor_bbox = shfl_sync(FULL_MASK, cluster_bbox, nearest_neighbor);
    uint32_t neighbor_refs_slot =
        __shfl_sync(FULL_MASK, refs_slot, nearest_neighbor);
    uint32_t neighbor_refn =
        __shfl_sync(FULL_MASK, cluster_refn, nearest_neighbor);

    if (merge) {
        SharedRefs& left = warp_refs[refs_slot];
        const SharedRefs& right = warp_refs[neighbor_refs_slot];
        const uint8_t left_refn = cluster_refn;
        const uint8_t refs_num = left_refn + neighbor_refn;

        cluster_idx = base_idx + relative_idx;
        cluster_bbox.grow(neighbor_bbox);

        if (refs_num > COLLAPSE_THRESHOLD ||
            cluster_idx == state.bvh2_last_idx) {
            uint32_t node_idx = atomicAdd(state.node_counter, 1);

            WideBVH::Node& node = state.nodes[node_idx];
            node.bbox = cluster_bbox;
            node.valid_num = refs_num;
            uint8_t leaf_num = 0;

            for (uint8_t i = 0; i < refs_num; i++) {
                uint32_t child_idx =
                    i < left_refn ? left.refs[i] : right.refs[i - left_refn];
                node.child_ids[i] = child_idx;
                if (child_idx & 1) {
                    leaf_num += 1;
                }
            }
            node.leaf_num = leaf_num;

            left.refs[0] = node_idx << 1;
            cluster_refn = 1;
        } else {
            for (uint8_t i = 1; i < COLLAPSE_THRESHOLD; i++) {
                if (i >= left_refn && i < refs_num) {
                    left.refs[i] = right.refs[i - left_refn];
                }
            }
            cluster_refn = refs_num;
        }

        refs_dirty = 1;
    }

    __syncwarp(FULL_MASK);

    uint32_t valid_mask = __ballot_sync(FULL_MASK, merge || !mutual_neighbor);
    int32_t shift = __fns(valid_mask, 0, lane_id + 1);
    cluster_idx = __shfl_sync(FULL_MASK, cluster_idx, shift);
    if (shift == -1) {
        cluster_idx = INVALID_IDX;
    }

    cluster_bbox = shfl_sync(FULL_MASK, cluster_bbox, shift);
    cluster_refn = __shfl_sync(FULL_MASK, cluster_refn, shift);
    refs_slot = __shfl_sync(FULL_MASK, refs_slot, shift);
    refs_dirty = __shfl_sync(FULL_MASK, refs_dirty, shift);
    return prim_num - merge_num;
}

__device__ inline uint32_t find_nearest_neighbor(const uint32_t prim_num,
                                                 const AABB& cluster_bbox,
                                                 const uint32_t cluster_refn) {
    uint32_t lane_id = threadIdx.x & (WARP_SIZE - 1);
    float min_area = INF;
    uint32_t min_idx = INVALID_IDX;

    for (uint32_t r = 1; r <= SEARCH_RADIUS; ++r) {
        uint32_t right = lane_id + r;
        AABB right_bbox = shfl_sync(FULL_MASK, cluster_bbox, right);
        uint32_t right_refn = __shfl_sync(FULL_MASK, cluster_refn, right);

        float right_area = INF;
        if (right < prim_num) {
            right_bbox.grow(cluster_bbox);
            right_area = right_bbox.get_area() *
                         merging_penalty(cluster_refn, right_refn);
        }

        if (right_area < min_area) {
            min_area = right_area;
            min_idx = right;
        }

        float left_area = __shfl_up_sync(FULL_MASK, right_area, r);
        if (lane_id >= r && left_area < min_area) {
            min_area = left_area;
            min_idx = lane_id - r;
        }
    }

    return min_idx;
}

__device__ void ploc_merge(FusedCollapseState state, SharedRefs* warp_refs,
                           const uint32_t merge_lane_id, const uint32_t left,
                           const uint32_t right, const uint32_t split,
                           const bool is_final) {
    uint32_t l_start = __shfl_sync(FULL_MASK, left, merge_lane_id);
    uint32_t l_end = __shfl_sync(FULL_MASK, split, merge_lane_id);
    uint32_t r_start = l_end;
    uint32_t r_end = __shfl_sync(FULL_MASK, right, merge_lane_id) + 1;

    uint32_t lane_id = threadIdx.x & (WARP_SIZE - 1);
    uint32_t cluster_idx = INVALID_IDX;

    uint32_t num_left = load_indices(state, l_start, l_end, cluster_idx, 0);
    uint32_t num_right =
        load_indices(state, r_start, r_end, cluster_idx, num_left);
    uint32_t prim_num = num_left + num_right;

    AABB cluster_bbox;
    uint32_t cluster_refn;
    uint32_t threshold =
        __shfl_sync(FULL_MASK, is_final, merge_lane_id) ? 1 : MERGING_THRESHOLD;
    uint32_t refs_slot = lane_id;
    uint32_t refs_dirty = 0;

    if (prim_num > threshold) {
        if (lane_id < prim_num) {
            SharedRefs& dst = warp_refs[lane_id];

            if (cluster_idx < state.prim_num) {
                cluster_bbox = state.leaf_bounds[cluster_idx];
                cluster_refn = 1;
                dst.refs[0] = (cluster_idx << 1) | 1;
            } else {
                const Cluster& src =
                    state.clusters[cluster_idx - state.prim_num];
                cluster_bbox = src.bbox;
                cluster_refn = (uint32_t)src.refs_num;

                for (uint8_t i = 0; i < cluster_refn; ++i) {
                    dst.refs[i] = src.refs[i];
                }
            }
        }
        __syncwarp(FULL_MASK);
    }

    while (prim_num > threshold) {
        uint32_t nearest_neighbor =
            find_nearest_neighbor(prim_num, cluster_bbox, cluster_refn);
        prim_num = merge_clusters(state, warp_refs, refs_slot, refs_dirty,
                                  prim_num, nearest_neighbor, cluster_idx,
                                  cluster_bbox, cluster_refn);
    }

    if (lane_id < prim_num && refs_dirty == 1) {
        const SharedRefs& src = warp_refs[refs_slot];
        Cluster& dst = state.clusters[cluster_idx - state.prim_num];

        dst.bbox = cluster_bbox;
        dst.refs_num = (uint8_t)cluster_refn;

        for (uint8_t i = 0; i < COLLAPSE_THRESHOLD; ++i) {
            if (i < cluster_refn) {
                dst.refs[i] = src.refs[i];
            }
        }
    }
    __syncwarp(FULL_MASK);

    store_indices(state, num_left + num_right, cluster_idx, l_start);
}

__global__ void fused_collapsing_kernel(FusedCollapseState state,
                                        const uint64_t* morton_codes) {
    __shared__ SharedRefs shared_refs[BUILD_BVH_BLOCKSIZE];

    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    uint32_t warp_id = threadIdx.x / WARP_SIZE;
    SharedRefs* warp_refs = shared_refs + warp_id * WARP_SIZE;

    uint32_t prim_num = state.prim_num;
    uint32_t left = tid;
    uint32_t right = tid;
    uint32_t split = 0;
    bool lane_active = tid < prim_num;

    while (__ballot_sync(FULL_MASK, lane_active)) {
        if (lane_active) {
            uint32_t prev_idx;
            uint32_t parent_idx =
                find_parent(left, right, prim_num, morton_codes);

            if (parent_idx == right) {
                prev_idx = atomicExch(&state.parent_ids[right], left);

                if (prev_idx != INVALID_IDX) {
                    split = right + 1;
                    right = prev_idx;
                }
            } else {
                prev_idx = atomicExch(&state.parent_ids[left - 1], right);

                if (prev_idx != INVALID_IDX) {
                    split = left;
                    left = prev_idx;
                }
            }

            if (prev_idx == INVALID_IDX) {
                lane_active = false;
            }
        }

        uint32_t size = right - left + 1;
        bool is_final = lane_active && size == prim_num;
        uint32_t warp_mask = __ballot_sync(
            FULL_MASK, lane_active && (size > MERGING_THRESHOLD) || is_final);

        while (warp_mask) {
            uint32_t merge_lane_id = __ffs(warp_mask) - 1;
            ploc_merge(state, warp_refs, merge_lane_id, left, right, split,
                       is_final);
            warp_mask = warp_mask & (warp_mask - 1);
        }
    }
}

__global__ void index_assign_kernel(FusedCollapseState fused_state,
                                    CompressState compress_state) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    uint32_t thread_num = blockDim.x * gridDim.x;

    for (uint32_t i = tid; i < *fused_state.node_counter; i += thread_num) {
        WideBVH::Node& node = fused_state.nodes[i];
        uint8_t leaf_num = node.leaf_num;
        uint8_t inner_node_num = node.valid_num - leaf_num;
        // node.valid_child_num(&inner_node_num, &leaf_num);

        uint32_t inner_base_idx =
            atomicAdd(compress_state.inner_counter, (uint32_t)inner_node_num);
        uint32_t leaf_base_idx =
            atomicAdd(compress_state.leaf_counter, (uint32_t)leaf_num);

        node.prim_base = leaf_base_idx;
        node.inner_child_base = inner_base_idx;

        for (uint8_t c = 0; c < WIDE_SIZE; c++) {
            if (c >= node.valid_num) {
                break;
            }

            uint32_t child_idx = node.child_ids[c];

            if (child_idx & 1) {
                compress_state.prim_ids[child_idx >> 1] = leaf_base_idx;
                leaf_base_idx++;
            } else {
                compress_state.inner_ids[child_idx >> 1] = inner_base_idx;
                inner_base_idx++;
            }
        }
    }
}

__global__ void compress_bvh_kernel(FusedCollapseState fused_state,
                                    CompressState compress_state) {
    constexpr uint32_t slot_mask = (1u << WIDE_SIZE) - 1u;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t lane_id = threadIdx.x % WARP_SIZE;
    uint32_t slot = lane_id % WIDE_SIZE;
    uint32_t group_base = lane_id - slot;
    uint32_t group_mask = slot_mask << group_base;

    uint32_t node_count = *fused_state.node_counter;
    uint32_t node_stride = gridDim.x * blockDim.x / WIDE_SIZE;

    for (uint32_t node_id = tid / WIDE_SIZE; node_id < node_count;
         node_id += node_stride) {
        const WideBVH::Node& wide_node = fused_state.nodes[node_id];
        CWBVH::Node& cw_node =
            compress_state.nodes[compress_state.inner_ids[node_id]];

        bool valid = slot < wide_node.valid_num;
        uint32_t child_id = valid ? wide_node.child_ids[slot] : 1u;
        bool is_inner = valid && ((child_id & 1u) == 0);
        uint32_t inner_mask =
            (__ballot_sync(group_mask, is_inner) >> group_base) & slot_mask;

        AABB bbox = wide_node.bbox;
        Vec3 diff = sub_round_up(bbox.bmax, bbox.bmin);
        uint8_t ex = encode_exp(diff[0]);
        uint8_t ey = encode_exp(diff[1]);
        uint8_t ez = encode_exp(diff[2]);

        if (slot == 0) {
            cw_node.org = bbox.bmin;
            cw_node.exp[0] = ex;
            cw_node.exp[1] = ey;
            cw_node.exp[2] = ez;
            cw_node.prim_base = wide_node.prim_base;
            cw_node.inner_child_base = wide_node.inner_child_base;
            cw_node.imask = static_cast<uint8_t>(inner_mask);
        }

        if (!valid) {
            cw_node.meta_data[slot] = 0;
            continue;
        }

        uint32_t preceding_slots = (1u << slot) - 1u;
        uint32_t inner_offset = __popc(inner_mask & preceding_slots);
        uint32_t leaf_offset = slot - inner_offset;
        cw_node.meta_data[slot] = static_cast<uint8_t>(
            is_inner ? ((inner_offset << 2) | 1u) : ((leaf_offset << 2) | 3u));

        uint32_t child_idx = child_id >> 1;
        AABB child_bbox = is_inner ? fused_state.nodes[child_idx].bbox
                                   : fused_state.leaf_bounds[child_idx];

        float inv_scale[3] = {
            decode_exp(254 - ex),
            decode_exp(254 - ey),
            decode_exp(254 - ez),
        };

        for (uint32_t a = 0; a < 3; a++) {
            cw_node.qbbox[slot][a] =
                quantize_bmin(child_bbox.bmin[a], bbox.bmin[a], inv_scale[a]);
            cw_node.qbbox[slot][a + 3] =
                quantize_bmax(child_bbox.bmax[a], bbox.bmin[a], inv_scale[a]);
        }
    }
}
}  // namespace rmx