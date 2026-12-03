#pragma once

#include "bvh.h"
#include "cwbvh.h"

namespace rmx {

constexpr uint32_t COLLAPSE_THRESHOLD = WIDE_SIZE / 2;

__global__ void fused_collapsing_kernel(FusedCollapseState state,
                                        const uint64_t* morton_codes);

__global__ void index_assign_kernel(FusedCollapseState fused_state,
                                    CompressState compress_state);

__global__ void compress_bvh_kernel(FusedCollapseState fused_state,
                                    CompressState compress_state);
}  // namespace rmx