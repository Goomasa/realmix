// Portions of this file are derived from NexusBVH.
// https://github.com/pattimont/NexusBVH
// Copyright (c) 2025 Patrick Attimont.
//
// The derived portions are licensed under the Apache License, Version 2.0.
// Modified for use in realmix.
//
// See licenses/NexusBVH-LICENSE.txt for the full license text.

#pragma once

#include "bvh.h"

namespace rmx {

__device__ __forceinline__ uint64_t delta(const uint32_t a, const uint32_t b,
                                          const uint64_t* morton_codes) {
    uint64_t d = morton_codes[a] ^ morton_codes[b];
    if (d == 0) {
        return a ^ b;
    }

    return d;
}

__device__ inline uint32_t find_parent(const uint32_t left,
                                       const uint32_t right,
                                       const uint32_t prim_num,
                                       const uint64_t* morton_codes) {
    if (left == 0 ||
        (right != prim_num - 1 && delta(right, right + 1, morton_codes) <
                                      delta(left - 1, left, morton_codes))) {
        return right;
    } else {
        return left - 1;
    }
}

__global__ void lbvh_build_kernel(BVH2BuildState state,
                                  const uint64_t* morton_codes);
}  // namespace rmx