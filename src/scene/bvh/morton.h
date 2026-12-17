// Portions of this file are derived from NexusBVH.
// https://github.com/pattimont/NexusBVH
// Copyright (c) 2025 Patrick Attimont.
//
// The derived portions are licensed under the Apache License, Version 2.0.
// Modified for use in realmix.
//
// See licenses/NexusBVH-LICENSE.txt for the full license text.

#pragma once

#include <cuda_runtime.h>

#include "util/utils.h"

namespace rmx {

__device__ __forceinline__ uint64_t interleave_bits64(uint64_t x) {
    x = (x | (x << 32)) & 0x1f00000000ffff;
    x = (x | (x << 16)) & 0x1f0000ff0000ff;
    x = (x | (x << 8)) & 0x100f00f00f00f00f;
    x = (x | (x << 4)) & 0x10c30c30c30c30c3;
    x = (x | (x << 2)) & 0x1249249249249249;

    return x;
}

__device__ __forceinline__ uint64_t morton_64bits(uint32_t x, uint32_t y,
                                                  uint32_t z) {
    return interleave_bits64(x) | interleave_bits64(y) << 1 |
           interleave_bits64(z) << 2;
}

__device__ __forceinline__ uint64_t get_mortoncode(const Vec3& p) {
    uint32_t x = p.x * 0x1fffff;
    uint32_t y = p.y * 0x1fffff;
    uint32_t z = p.z * 0x1fffff;

    return morton_64bits(x, y, z);
}
}  // namespace rmx