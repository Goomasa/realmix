#pragma once

#include <cuda_runtime.h>

#include "bvh.h"
#include "scene/primitive.h"

namespace rmx {

__global__ void calc_bbox_kernel(BVH2BuildState state, Primitive* prims);

__global__ void calc_bbox_kernel(FusedCollapseState state, Primitive* prims);

__global__ void calc_morton_kernel(BVH2BuildState state, uint64_t* morton_codes,
                                   Primitive* prims);

__global__ void calc_morton_kernel(FusedCollapseState state,
                                   uint64_t* morton_codes);

void radix_sort(BVH2BuildState& state, uint64_t*& morton_codes);

void radix_sort(FusedCollapseState& state, uint64_t*& morton_codes);
}  // namespace rmx