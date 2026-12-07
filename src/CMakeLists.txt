set(exe_file
    main.cu
    util/image.cpp
    util/tg3helper.cpp
    setting/lexer.cpp
    setting/parser.cpp
    scene/scene.cu
    scene/bvhBuilder.cu
    scene/bvh/cpuBuilder.cu
    scene/bvh/bvhSetup.cu
    scene/bvh/linearBuilder.cu
    scene/bvh/hplocBuilder.cu
    scene/bvh/fusedBuilder.cu
    renderer/rendererSetup.cu
    renderer/renderer.cu
    kernel/integrator.cu
    kernel/wavefront.cu
    material/ggx.cu
)

find_package(OpenMP)

add_executable(rmx ${exe_file})

if(OpenMP_FOUND)
    message("found OpenMP")
else()
    message("not found OpenMP")
endif()

target_include_directories(rmx PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/externals
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

target_link_libraries(rmx PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(rmx PRIVATE tinygltf_v3)

set_target_properties(rmx PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

if(MSVC)
    target_compile_options(rmx PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp>
    )
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(rmx PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>
    )
endif()