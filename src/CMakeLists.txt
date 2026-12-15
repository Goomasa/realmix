set(exe_file
    main.cu
    util/image.cu
    util/tg3helper.cu
    setting/lexer.cpp
    setting/parser.cpp
    scene/scene.cu
    scene/bvhBuilder.cu
    scene/bvh/bvhSetup.cu
    scene/bvh/linearBuilder.cu
    scene/bvh/hplocBuilder.cu
    scene/bvh/fusedBuilder.cu
    renderer/rendererSetup.cu
    renderer/renderer.cu
    integrator/integrator.cu
    integrator/wavefront.cu
    material/ggx.cu
)

add_executable(rmx ${exe_file})

target_include_directories(rmx PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/externals
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

target_link_libraries(rmx PRIVATE tinygltf_v3)

set_target_properties(rmx PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

if(MSVC)
    target_compile_options(rmx PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
    )
endif()