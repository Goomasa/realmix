#pragma once

#include "bvh.h"
#include "bvhUtils.h"
#include "cwbvh.h"

namespace rmx {

constexpr uint32_t SEARCH_RADIUS = 8;
constexpr uint32_t MERGING_THRESHOLD = 16;

__global__ void hploc_build_kernel(BVH2BuildState state,
                                   const uint64_t* morton_codes);

__global__ void hploc_collapse_kernel(BVH2BuildState bvh2_state,
                                      HplocCollapseState collapse_state,
                                      CompressState compress_state);

__global__ void reorder_prims_kernel(CompressState compress_state,
                                     const uint32_t prim_num,
                                     const Primitive* prims, Primitive* sorted,
                                     uint32_t* lights, uint32_t light_num);
}  // namespace rmx