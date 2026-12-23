
set(BaSpaCho_sources
    CoalescedBlockMatrix.cpp
    ComputationModel.cpp
    ComputationModelFit.cpp
    EliminationTree.cpp
    FactorTimeEstimate.cpp
    MergeOptimizer.cpp
    MatOpsFast.cpp
    MatOpsRef.cpp
    SelectedInverse.cpp
    Solver.cpp
    SparseStructure.cpp
    Utils.cpp)

if(BASPACHO_USE_CUBLAS)
    # separate recent and legacy cuda archs (which need atomicAdd's workaround)
    set(BASPACHO_LEGACY_CUDA_ARCHITECTURES "")
    set(BASPACHO_RECENT_CUDA_ARCHITECTURES "")
    foreach(ARCH IN LISTS BASPACHO_CUDA_ARCHITECTURES)
        if(ARCH LESS 60)
            list(APPEND BASPACHO_LEGACY_CUDA_ARCHITECTURES "${ARCH}")
        else()
            list(APPEND BASPACHO_RECENT_CUDA_ARCHITECTURES "${ARCH}")
        endif()
    endforeach()

    list(APPEND BaSpaCho_sources CublasError.cpp)
    if(BASPACHO_RECENT_CUDA_ARCHITECTURES)
        list(APPEND BaSpaCho_sources MatOpsCuda.cu)
    endif()
endif()

if(BASPACHO_USE_ROCM)
    # the sources of the CUDA backend, compiled with HIP (see CudaDefs.h)
    list(APPEND BaSpaCho_sources RocmError.cpp MatOpsCuda.cu RocmDense.cpp)
    set_source_files_properties(MatOpsCuda.cu RocmDense.cpp PROPERTIES LANGUAGE HIP)
endif()

if(BASPACHO_USE_METAL)
    # Metal backend uses Objective-C++ (.mm files)
    # We compile these as CXX with explicit -x objective-c++ flag
    # instead of using enable_language(OBJCXX), which would affect
    # the entire project and break embedding in projects with .m files.
    set(BASPACHO_METAL_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/MetalDefs.mm
        ${CMAKE_CURRENT_SOURCE_DIR}/MatOpsMetal.mm)

    # Set .mm files to be treated as CXX with Objective-C++ mode
    set_source_files_properties(${BASPACHO_METAL_SOURCES}
        PROPERTIES
        LANGUAGE CXX
        COMPILE_FLAGS "-x objective-c++ -std=c++17")

    list(APPEND BaSpaCho_sources
         MetalDefs.mm
         MatOpsMetal.mm)
endif()

add_library(${BASPACHO_LIBRARY}  ${BaSpaCho_sources})
set_property(TARGET ${BASPACHO_LIBRARY} PROPERTY POSITION_INDEPENDENT_CODE ON)

target_link_libraries(${BASPACHO_LIBRARY}
                      dispenso
                      ${BLAS_LIBRARIES})

if(BASPACHO_USE_CUBLAS)
    # if compiling for legacy, create a target for Cuda code with enabled workaround
    if(BASPACHO_LEGACY_CUDA_ARCHITECTURES)
        add_library(BaSpaCho_legacy_cuda_archs OBJECT MatOpsCuda.cu)
        set_target_properties(BaSpaCho_legacy_cuda_archs PROPERTIES CUDA_ARCHITECTURES "${BASPACHO_LEGACY_CUDA_ARCHITECTURES}")
        target_compile_options(BaSpaCho_legacy_cuda_archs PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${BASPACHO_CXX_FLAGS}>)
        target_compile_options(BaSpaCho_legacy_cuda_archs PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CUDA_NVCC_FLAGS}>)
        target_compile_definitions(BaSpaCho_legacy_cuda_archs PRIVATE CUDA_DOUBLE_ATOMIC_ADD_WORKAROUND)
        target_link_libraries(${BASPACHO_LIBRARY} BaSpaCho_legacy_cuda_archs)
    endif()

    target_link_libraries(${BASPACHO_LIBRARY}
                          CUDA::cudart
                          CUDA::cublas
                          CUDA::cusolver)
    if(BASPACHO_RECENT_CUDA_ARCHITECTURES)
        set_target_properties(${BASPACHO_LIBRARY} PROPERTIES CUDA_ARCHITECTURES "${BASPACHO_RECENT_CUDA_ARCHITECTURES}")
    endif()
    target_compile_options(${BASPACHO_LIBRARY} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CUDA_NVCC_FLAGS}>)
endif()

if(BASPACHO_USE_ROCM)
    target_link_libraries(${BASPACHO_LIBRARY}
                          hip::host
                          roc::hipblas
                          roc::hipsolver)
    target_compile_options(${BASPACHO_LIBRARY} PRIVATE $<$<COMPILE_LANGUAGE:HIP>:${BASPACHO_HIP_FLAGS}>)
    set(BASPACHO_ROCM_LIBS hip::amdhip64 roc::hipblas roc::hipsolver)
    if(hipblaslt_FOUND)
        target_link_libraries(${BASPACHO_LIBRARY} roc::hipblaslt)
        list(APPEND BASPACHO_ROCM_LIBS roc::hipblaslt)
    endif()
    if(UNIX)
        # The ROCm compiler has the directory of the ROCm libraries among its own link
        # directories, and cmake gives no rpath to such "system" directories: what links to
        # BaSpaCho would only run where the ROCm libraries are in the path of the loader.
        foreach(BASPACHO_ROCM_LIB ${BASPACHO_ROCM_LIBS})
            target_link_options(${BASPACHO_LIBRARY} INTERFACE
                                "-Wl,-rpath,$<TARGET_FILE_DIR:${BASPACHO_ROCM_LIB}>")
        endforeach()
    endif()
endif()

if(BASPACHO_USE_METAL)
    # Compile Metal shaders to metallib
    set(METAL_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/MetalKernels.metal")
    set(METAL_SHADER_AIR "${CMAKE_CURRENT_BINARY_DIR}/MetalKernels.air")
    set(METAL_SHADER_LIB "${CMAKE_CURRENT_BINARY_DIR}/MetalKernels.metallib")

    add_custom_command(
        OUTPUT "${METAL_SHADER_AIR}"
        COMMAND xcrun -sdk macosx metal -c "${METAL_SHADER_SOURCE}" -o "${METAL_SHADER_AIR}" -std=macos-metal2.4 -fno-fast-math
        DEPENDS "${METAL_SHADER_SOURCE}"
        COMMENT "Compiling Metal shaders to AIR"
    )

    add_custom_command(
        OUTPUT "${METAL_SHADER_LIB}"
        COMMAND xcrun -sdk macosx metallib "${METAL_SHADER_AIR}" -o "${METAL_SHADER_LIB}"
        DEPENDS "${METAL_SHADER_AIR}"
        COMMENT "Linking Metal shader library"
    )

    # the metallib is embedded in the library (loaded with newLibraryWithData), so that binaries
    # don't depend on the build directory
    set(METAL_SHADER_LIB_CPP "${CMAKE_CURRENT_BINARY_DIR}/MetalKernelsLib.cpp")
    add_custom_command(
        OUTPUT "${METAL_SHADER_LIB_CPP}"
        COMMAND ${CMAKE_COMMAND} -DINPUT=${METAL_SHADER_LIB} -DOUTPUT=${METAL_SHADER_LIB_CPP}
                -DSYMBOL=baspacho_metallib -P ${PROJECT_SOURCE_DIR}/cmake/EmbedFile.cmake
        DEPENDS "${METAL_SHADER_LIB}" ${PROJECT_SOURCE_DIR}/cmake/EmbedFile.cmake
        COMMENT "Embedding Metal shader library"
    )
    target_sources(${BASPACHO_LIBRARY} PRIVATE "${METAL_SHADER_LIB_CPP}")

    # Link Metal frameworks
    target_link_libraries(${BASPACHO_LIBRARY}
                          ${METAL_FRAMEWORK}
                          ${MPS_FRAMEWORK}
                          ${FOUNDATION_FRAMEWORK})

    # Add ARC flag to the Metal source files
    # Note: -x objective-c++ and -std=c++17 are already set above
    set_source_files_properties(${BASPACHO_METAL_SOURCES}
        PROPERTIES COMPILE_FLAGS "-x objective-c++ -std=c++17 -fobjc-arc")

endif()

target_compile_options(${BASPACHO_LIBRARY} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${BASPACHO_CXX_FLAGS}>)
                     
if(HAVE_SUITESPARSE_AMD)
    target_link_libraries(${BASPACHO_LIBRARY}
                          ${SUITESPARSE_AMD_LIBRARIES})
endif()

if(NOT BUILD_SHARED_LIBS)
    bundle_static_library(${BASPACHO_LIBRARY} BaSpaCho)
endif()
