#include "bvh/bvhSetup.h"
#include "bvh/fusedBuilder.h"
#include "bvh/hplocBuilder.h"
#include "bvh/linearBuilder.h"
#include "scene.h"

namespace rmx {

void DeviceScene::setup_topdown_collapse(const BVHType& bvh_type) {
    uint32_t blocksize = BUILD_BVH_BLOCKSIZE;
    uint32_t gridsize = get_gridsize(prim_num, blocksize);

    BVH2BuildState bvh2_state = BVH2BuildState(prim_num);
    uint64_t* morton_codes;
    cuda_malloc<uint64_t>(&morton_codes, sizeof(uint64_t) * prim_num);

    ProfilerEvent event = ProfilerEvent();
    launch_kernel(event, calc_bbox_kernel, "scene bbox: ", gridsize, blocksize,
                  bvh2_state, primitives);

    launch_kernel(event, calc_morton_kernel, "morton code: ", gridsize,
                  blocksize, bvh2_state, morton_codes, primitives);

    radix_sort(bvh2_state, morton_codes);

    if (bvh_type == BVHType::LBVH) {
        launch_kernel(event, (void*)lbvh_build_kernel,
                      "Linear BVH2: ", gridsize, blocksize, bvh2_state,
                      morton_codes);
    } else {
        launch_kernel(event, (void*)hploc_build_kernel,
                      "HPLOC BVH2: ", gridsize, blocksize, bvh2_state,
                      morton_codes);
    }

    HplocCollapseState collpase_state(bvh2_state);
    CompressState compress_state(prim_num);
    launch_kernel(event, hploc_collapse_kernel, "Topdown collapse: ", gridsize,
                  blocksize, bvh2_state, collpase_state, compress_state);

    Primitive* sorted;
    cuda_malloc<Primitive>(&sorted, sizeof(Primitive) * prim_num);
    launch_kernel(event, (void*)reorder_prims_kernel,
                  "Reorder prims: ", gridsize, blocksize, compress_state,
                  prim_num, primitives, sorted, lights, light_num);
    cuda_free(primitives);
    primitives = std::move(sorted);

    cwbvh = CWBVH(compress_state.nodes, compress_state.inner_counter);
    cwbvh.eval(bvh2_state.scene_bbox);

    collpase_state.cleanup();
    compress_state.cleanup();
    bvh2_state.cleanup();
    cuda_free(morton_codes);
}

void DeviceScene::setup_bottomup_collapse() {
    uint32_t blocksize = BUILD_BVH_BLOCKSIZE;
    uint32_t gridsize = get_gridsize(prim_num, blocksize);

    FusedCollapseState fused_state = FusedCollapseState(prim_num);
    uint64_t* morton_codes;
    cuda_malloc<uint64_t>(&morton_codes, sizeof(uint64_t) * prim_num);

    ProfilerEvent event = ProfilerEvent();
    launch_kernel(event, calc_bbox_kernel, "scene bbox: ", gridsize, blocksize,
                  fused_state, primitives);

    launch_kernel(event, calc_morton_kernel, "morton code: ", gridsize,
                  blocksize, fused_state, morton_codes);

    radix_sort(fused_state, morton_codes);

    launch_kernel(event, (void*)fused_collapsing_kernel,
                  "Fused collapse: ", gridsize, blocksize, fused_state,
                  morton_codes);

    CompressState compress_state(prim_num);

    launch_kernel(event, index_assign_kernel, "Index assign: ", gridsize,
                  blocksize, fused_state, compress_state);

    uint32_t comp_gridsize = get_gridsize(WIDE_SIZE * prim_num, blocksize);
    launch_kernel(event, compress_bvh_kernel, "Compress: ", comp_gridsize,
                  blocksize, fused_state, compress_state);

    Primitive* sorted;
    cuda_malloc<Primitive>(&sorted, sizeof(Primitive) * prim_num);
    gridsize = get_gridsize(prim_num, blocksize);
    launch_kernel(event, (void*)reorder_prims_kernel,
                  "Reorder prims: ", gridsize, blocksize, compress_state,
                  prim_num, primitives, sorted, lights, light_num);
    cuda_free(primitives);
    primitives = std::move(sorted);

    cwbvh = CWBVH(compress_state.nodes, fused_state.node_counter);
    cwbvh.eval(fused_state.scene_bbox);

    cuda_free(morton_codes);
    fused_state.cleanup();
    compress_state.cleanup();
}

void DeviceScene::setup_bvh2() {
    std::vector<void*> kernels = {(void*)eval_bvh2_kernel,
                                  (void*)hploc_build_kernel};

    uint32_t blocksize = get_blocksize(1024, kernels);
    uint32_t gridsize = get_gridsize(prim_num, blocksize);

    BVH2BuildState bvh2_state = BVH2BuildState(prim_num);
    uint64_t* morton_codes;
    cuda_malloc<uint64_t>(&morton_codes, sizeof(uint64_t) * prim_num);

    ProfilerEvent event = ProfilerEvent();
    launch_kernel(event, calc_bbox_kernel, "scene bbox: ", gridsize, blocksize,
                  bvh2_state, primitives);

    launch_kernel(event, calc_morton_kernel, "morton code: ", gridsize,
                  blocksize, bvh2_state, morton_codes, primitives);

    radix_sort(bvh2_state, morton_codes);

    launch_kernel(event, (void*)hploc_build_kernel, "HPLOC BVH2: ", gridsize,
                  blocksize, bvh2_state, morton_codes);

    launch_kernel((void*)eval_bvh2_kernel, gridsize, blocksize, bvh2_state,
                  primitives);
    bvh2_state.display_sah();

    bvh2 = BVH2(bvh2_state.nodes, bvh2_state.root_idx, prim_num);

    bvh2_state.cleanup();
    cuda_free(morton_codes);
}
}  // namespace rmx