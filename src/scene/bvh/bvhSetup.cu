// Portions of this file are derived from NexusBVH.
// https://github.com/pattimont/NexusBVH
// Copyright (c) 2025 Patrick Attimont.
//
// The derived portions are licensed under the Apache License, Version 2.0.
// Modified for use in realmix.
//
// See licenses/NexusBVH-LICENSE.txt for the full license text.

#include <cub/device/device_radix_sort.cuh>

#include "bvhSetup.h"
#include "bvhUtils.h"
#include "morton.h"

namespace rmx {

__global__ void calc_bbox_kernel(BVH2BuildState state, Primitive* prims) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    uint32_t thread_num = gridDim.x * blockDim.x;

    AABB bbox = AABB();
    for (uint32_t i = tid; i < state.prim_num; i += thread_num) {
        BVH2::Node node(prims[i].shape.get_bbox(), INVALID_IDX, i);
        state.nodes[i] = node;
        state.cluster_ids[i] = i;

        bbox.grow(node.bbox);
    }

    bbox = block_reduce_grow(bbox);

    if (threadIdx.x == 0) {
        atomic_grow(state.scene_bbox, bbox);
    }
}

__global__ void calc_bbox_kernel(FusedCollapseState state, Primitive* prims) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    uint32_t thread_num = gridDim.x * blockDim.x;

    AABB bbox = AABB();
    Cluster cluster;

    for (uint32_t i = tid; i < state.prim_num; i += thread_num) {
        AABB prim_bbox = prims[i].shape.get_bbox();
        state.leaf_bounds[i] = prim_bbox;
        state.cluster_ids[i] = i;

        bbox.grow(prim_bbox);
    }

    bbox = block_reduce_grow(bbox);

    if (threadIdx.x == 0) {
        atomic_grow(state.scene_bbox, bbox);
    }
}

__global__ void calc_morton_kernel(BVH2BuildState state, uint64_t* morton_codes,
                                   Primitive* prims) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    uint32_t thread_num = gridDim.x * blockDim.x;

    for (uint32_t i = tid; i < state.prim_num; i += thread_num) {
        AABB bbox = prims[i].shape.get_bbox();
        AABB scene_bbox = *state.scene_bbox;
        Point3 center = bbox.get_center();

        morton_codes[i] = get_mortoncode((center - scene_bbox.bmin) /
                                         (scene_bbox.bmax - scene_bbox.bmin));
    }
}

__global__ void calc_morton_kernel(FusedCollapseState state,
                                   uint64_t* morton_codes) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    uint32_t thread_num = gridDim.x * blockDim.x;

    for (uint32_t i = tid; i < state.prim_num; i += thread_num) {
        AABB* scene_bbox = state.scene_bbox;
        Point3 center = state.leaf_bounds[i].get_center();

        morton_codes[i] = get_mortoncode((center - scene_bbox->bmin) /
                                         (scene_bbox->bmax - scene_bbox->bmin));
    }
}

void radix_sort(BVH2BuildState& state, uint64_t*& morton_codes) {
    size_t tmp_storage_bytes = 0;
    void* tmp_storage = nullptr;

    uint64_t* morton_sorted;
    uint32_t* cluster_ids_sorted;
    cuda_malloc<uint64_t>(&morton_sorted, sizeof(uint64_t) * state.prim_num);
    cuda_malloc<uint32_t>(&cluster_ids_sorted,
                          sizeof(uint32_t) * state.prim_num);

    cub::DoubleBuffer<uint64_t> keys_buffer(morton_codes, morton_sorted);
    cub::DoubleBuffer<uint32_t> values_buffer(state.cluster_ids,
                                              cluster_ids_sorted);

    constexpr uint32_t start_bit = 0, end_bit = 63;

    cub::DeviceRadixSort::SortPairs(tmp_storage, tmp_storage_bytes, keys_buffer,
                                    values_buffer, state.prim_num, start_bit,
                                    end_bit);
    cudaMalloc(&tmp_storage, sizeof(uint8_t) * tmp_storage_bytes);

    ProfilerEvent event = ProfilerEvent();
    event.record_start();
    cub::DeviceRadixSort::SortPairs(tmp_storage, tmp_storage_bytes, keys_buffer,
                                    values_buffer, state.prim_num, start_bit,
                                    end_bit);
    event.record_sync_stop();
    event.display_elapsed_time("radix sort: ");

    morton_codes = keys_buffer.Current();
    state.cluster_ids = values_buffer.Current();

    cuda_free(tmp_storage);
    cuda_free(keys_buffer.Alternate());
    cuda_free(values_buffer.Alternate());
}

void radix_sort(FusedCollapseState& state, uint64_t*& morton_codes) {
    size_t tmp_storage_bytes = 0;
    void* tmp_storage = nullptr;

    uint64_t* morton_sorted;
    uint32_t* cluster_ids_sorted;
    cuda_malloc<uint64_t>(&morton_sorted, sizeof(uint64_t) * state.prim_num);
    cuda_malloc<uint32_t>(&cluster_ids_sorted,
                          sizeof(uint32_t) * state.prim_num);

    cub::DoubleBuffer<uint64_t> keys_buffer(morton_codes, morton_sorted);
    cub::DoubleBuffer<uint32_t> values_buffer(state.cluster_ids,
                                              cluster_ids_sorted);

    constexpr uint32_t start_bit = 0, end_bit = 63;

    cub::DeviceRadixSort::SortPairs(tmp_storage, tmp_storage_bytes, keys_buffer,
                                    values_buffer, state.prim_num, start_bit,
                                    end_bit);
    cudaMalloc(&tmp_storage, sizeof(uint8_t) * tmp_storage_bytes);

    ProfilerEvent event = ProfilerEvent();
    event.record_start();
    cub::DeviceRadixSort::SortPairs(tmp_storage, tmp_storage_bytes, keys_buffer,
                                    values_buffer, state.prim_num, start_bit,
                                    end_bit);
    event.record_sync_stop();
    event.display_elapsed_time("radix sort: ");

    morton_codes = keys_buffer.Current();
    state.cluster_ids = values_buffer.Current();

    cuda_free(tmp_storage);
    cuda_free(keys_buffer.Alternate());
    cuda_free(values_buffer.Alternate());
}

/*
__global__ void update_indices_kernel(FusedCollapseState state,
                                      Primitive* prims, uint32_t* lights,
                                      uint32_t* light_count) {
    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    uint32_t thread_num = gridDim.x * blockDim.x;
    Cluster cluster;

    for (uint32_t i = tid; i < state.prim_num; i += thread_num) {
        prims[i].id = i;
        if (prims[i].is_light()) {
            lights[atomicAdd(light_count, 1)] = i;
        }

        cluster.refs[0] = i;
        cluster.refs_num = 1;
        state.clusters[i] = cluster;
        state.cluster_ids[i] = i;
    }
}
*/
}  // namespace rmx