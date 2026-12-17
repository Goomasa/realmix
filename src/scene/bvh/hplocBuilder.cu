// Portions of this file are derived from NexusBVH.
// https://github.com/pattimont/NexusBVH
// Copyright (c) 2025 Patrick Attimont.
//
// The derived portions are licensed under the Apache License, Version 2.0.
// Modified for use in realmix.
//
// See licenses/NexusBVH-LICENSE.txt for the full license text.

#include "hplocBuilder.h"
#include "linearBuilder.h"

namespace rmx {

__device__ inline uint32_t load_indices(BVH2BuildState state,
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

__device__ inline void store_indices(BVH2BuildState state,
                                     const uint32_t prev_prim_num,
                                     const uint32_t cluster_idx,
                                     const uint32_t l_start) {
    uint32_t lane_id = threadIdx.x & (WARP_SIZE - 1);
    if (lane_id < prev_prim_num) {
        state.cluster_ids[l_start + lane_id] = cluster_idx;
    }
    __threadfence();
}

__device__ uint32_t merge_clusters(BVH2BuildState state,
                                   const uint32_t prim_num,
                                   const uint32_t nearest_neighbor,
                                   uint32_t& cluster_idx, AABB& cluster_bbox) {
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
    uint32_t neighbor_cluster_idx =
        __shfl_sync(FULL_MASK, cluster_idx, nearest_neighbor);
    AABB neighbor_bbox = shfl_sync(FULL_MASK, cluster_bbox, nearest_neighbor);

    if (merge) {
        cluster_bbox.grow(neighbor_bbox);
        BVH2::Node node(cluster_bbox, cluster_idx, neighbor_cluster_idx);
        cluster_idx = base_idx + relative_idx;
        state.nodes[cluster_idx] = node;
    }

    uint32_t valid_mask = __ballot_sync(FULL_MASK, merge || !mutual_neighbor);
    int32_t shift = __fns(valid_mask, 0, lane_id + 1);
    cluster_idx = __shfl_sync(FULL_MASK, cluster_idx, shift);
    if (shift == -1) {
        cluster_idx = INVALID_IDX;
    }

    cluster_bbox = shfl_sync(FULL_MASK, cluster_bbox, shift);
    return prim_num - merge_num;
}

__device__ inline uint32_t find_nearest_neighbor(const uint32_t prim_num,
                                                 const AABB& cluster_bbox) {
    uint32_t lane_id = threadIdx.x & (WARP_SIZE - 1);
    float min_area = INF;
    uint32_t min_idx = INVALID_IDX;

    for (uint32_t r = 1; r <= SEARCH_RADIUS; ++r) {
        uint32_t right = lane_id + r;
        AABB right_bbox = shfl_sync(FULL_MASK, cluster_bbox, right);

        float right_area = INF;
        if (right < prim_num) {
            right_bbox.grow(cluster_bbox);
            right_area = right_bbox.get_area();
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

__device__ void ploc_merge(BVH2BuildState state, const uint32_t merge_lane_id,
                           const uint32_t left, const uint32_t right,
                           const uint32_t split, const bool is_final) {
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
    if (lane_id < prim_num) {
        cluster_bbox = state.nodes[cluster_idx].bbox;
    }

    uint32_t threshold =
        __shfl_sync(FULL_MASK, is_final, merge_lane_id) ? 1 : MERGING_THRESHOLD;

    while (prim_num > threshold) {
        uint32_t nearest_neighbor =
            find_nearest_neighbor(prim_num, cluster_bbox);
        prim_num = merge_clusters(state, prim_num, nearest_neighbor,
                                  cluster_idx, cluster_bbox);
    }

    store_indices(state, num_left + num_right, cluster_idx, l_start);
}

__global__ void hploc_build_kernel(BVH2BuildState state,
                                   const uint64_t* morton_codes) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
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
            ploc_merge(state, merge_lane_id, left, right, split, is_final);
            warp_mask = warp_mask & (warp_mask - 1);
        }
    }

    if (tid == 0) {
        *state.root_idx = 2 * prim_num - 2;
    }
}

__global__ void hploc_collapse_kernel(BVH2BuildState bvh2_state,
                                      HplocCollapseState collapse_state,
                                      CompressState compress_state) {
    __shared__ uint32_t logical_block_idx;
    if (threadIdx.x == 0) {
        logical_block_idx = atomicAdd(collapse_state.block_counter, 1);
    }

    __syncthreads();

    uint32_t tid = blockDim.x * logical_block_idx + threadIdx.x;
    bool lane_active = tid < bvh2_state.prim_num;

    while (lane_active) {
        WorkPair work_pair = load_work_item(&collapse_state.work_pairs[tid]);
        if (work_pair == UINT64_MAX) {
            continue;
        }

        uint32_t bvh2_idx = get_bvh2_idx(work_pair);
        uint32_t cwbvh_idx = get_cwnode_idx(work_pair);

        BVH2::Node bvh2_node = bvh2_state.nodes[bvh2_idx];
        if (bvh2_node.is_leaf()) {
            lane_active = false;
            break;
        }

        CWBVH::Node cw_node;

        uint32_t frontier[WIDE_SIZE];
        frontier[0] = bvh2_node.left;
        frontier[1] = bvh2_node.right;
        uint8_t count = 2;

        while (count < WIDE_SIZE) {
            int selected = -1;
            float largest_area = -1.f;

            for (uint8_t i = 0; i < count; i++) {
                const BVH2::Node& candidate = bvh2_state.nodes[frontier[i]];
                if (candidate.is_leaf()) {
                    continue;
                }

                float area = candidate.bbox.get_area();
                if (area > largest_area) {
                    largest_area = area;
                    selected = (int)i;
                }
            }

            if (selected < 0) {
                break;
            }

            uint32_t opened_node_idx = frontier[selected];
            frontier[selected] = bvh2_state.nodes[opened_node_idx].left;
            frontier[count] = bvh2_state.nodes[opened_node_idx].right;
            count += 1;
        }

        uint8_t inner_node_count = 0;
        for (uint8_t i = 0; i < count; i++) {
            if (!bvh2_state.nodes[frontier[i]].is_leaf()) {
                inner_node_count++;
            }
        }

        uint32_t inner_child_idx =
            atomicAdd(compress_state.inner_counter, (uint32_t)inner_node_count);
        uint32_t prim_idx = atomicAdd(compress_state.leaf_counter,
                                      (uint32_t)(count - inner_node_count));
        uint32_t thread_base_idx =
            atomicAdd(collapse_state.thread_counter, count - 1);

        cw_node.prim_base = prim_idx;
        cw_node.inner_child_base = inner_child_idx;

        AABB bbox = bvh2_node.bbox;
        cw_node.org = bbox.bmin;
        cw_node.imask = 0;

        Vec3 diff = sub_round_up(bbox.bmax, bbox.bmin);
        float inv_scale[3];

        for (uint8_t a = 0; a < 3; a++) {
            uint8_t exp = encode_exp(diff[a]);
            cw_node.exp[a] = exp;
            inv_scale[a] = decode_exp(254 - exp);
        }

        for (uint8_t i = 0; i < WIDE_SIZE; i++) {
            if (i >= count) {
                cw_node.meta_data[i] = 0;
                continue;
            }

            if (i == 0) {
                publish_work_item(&collapse_state.work_pairs[tid],
                                  pack_work_pair(frontier[0], inner_child_idx));
            } else {
                publish_work_item(
                    &collapse_state.work_pairs[thread_base_idx + i - 1],
                    pack_work_pair(frontier[i], inner_child_idx));
            }

            AABB child_bbox = bvh2_state.nodes[frontier[i]].bbox;

            if (bvh2_state.nodes[frontier[i]].is_leaf()) {
                compress_state.prim_ids[bvh2_state.nodes[frontier[i]].right] =
                    prim_idx;

                cw_node.meta_data[i] =
                    (uint8_t)((prim_idx - cw_node.prim_base) << 2) | 3;

                prim_idx++;
            } else {
                cw_node.imask = cw_node.imask | (1u << i);
                cw_node.meta_data[i] =
                    (uint8_t)((inner_child_idx - cw_node.inner_child_base)
                              << 2) |
                    1;

                inner_child_idx++;
            }

            for (uint8_t a = 0; a < 3; a++) {
                cw_node.qbbox[i][a] = quantize_bmin(
                    child_bbox.bmin[a], cw_node.org[a], inv_scale[a]);

                cw_node.qbbox[i][a + 3] = quantize_bmax(
                    child_bbox.bmax[a], cw_node.org[a], inv_scale[a]);
            }
        }

        compress_state.nodes[cwbvh_idx] = cw_node;
    }
}

__global__ void reorder_prims_kernel(CompressState compress_state,
                                     const uint32_t prim_num,
                                     const Primitive* prims, Primitive* sorted,
                                     uint32_t* lights, uint32_t light_num) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    uint32_t thread_num = gridDim.x * blockDim.x;

    for (uint32_t i = tid; i < prim_num; i += thread_num) {
        uint32_t new_idx = compress_state.prim_ids[i];
        sorted[new_idx] = prims[i];
        sorted[new_idx].id = new_idx;

        if (i < light_num) {
            lights[i] = compress_state.prim_ids[lights[i]];
        }
    }
}
}  // namespace rmx