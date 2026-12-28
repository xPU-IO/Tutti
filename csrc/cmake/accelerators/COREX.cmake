# tutti/cmake/accelerators/COREX.cmake -- Iluvatar CoreX profile
#
# Included by the root CMakeLists.txt when TUTTI_ACCELERATOR=COREX.
#
# Environment (verified 2026-12-02, see knowledge base
# 50-Archive/20261202-tutti-corex-port/01-umd-kmd-version-mismatch):
#   SDK headers/compiler : /usr/local/corex-4.4.5.1  (clang 18.1.8, CUDA 10.2)
#   Default UMD (5.1.0)  : /usr/local/corex/lib64  (libcuda, self_id 467d8adc)
#   Matching libcudart   : /usr/local/corex-5.1.0-old/lib64
#                          (self_id 467d8adc; the default 5.1.0 install is
#                           driver-only and ships no libcudart)
#
# Run-time environment:
#   LD_LIBRARY_PATH=/usr/local/corex/lib64:/usr/local/corex-5.1.0-old/lib64
#
# Do NOT pair the 4.4.5.1 libcudart with the 5.1.0 libcuda: it segfaults in
# the contract tests.  The 4.4.5 UMD remains only as a rollback path.
#
# Device sources (.cu) are compiled by the CXX compiler with `-x ivcore`
# (CoreX clang).  See the .cu source-property block in csrc/CMakeLists.txt.

set(TUTTI_BUILD_HARDWARE_STACK ON CACHE BOOL
    "Build hardware stack (accel/device_manager/backends/io_engine)")

set(TUTTI_COREX_SDK "/usr/local/corex-4.4.5.1" CACHE PATH
    "CoreX SDK root (headers + clang)")
set(TUTTI_COREX_UMD "/usr/local/corex" CACHE PATH
    "Default CoreX 5.1.0 UMD root (libcuda)")
set(TUTTI_COREX_LIBCUDART_DIR "/usr/local/corex-5.1.0-old" CACHE PATH
    "CoreX 5.1.0 runtime root providing the matching libcudart")
set(TUTTI_COREX_LINK_UMD "/usr/local/corex" CACHE PATH
    "CoreX libcuda used for link-time symbol resolution")

# --- CUDA target properties have no meaning under CoreX -------------------
# Several test/example targets set CUDA_SEPARABLE_COMPILATION,
# CUDA_RESOLVE_DEVICE_SYMBOLS and LINKER_LANGUAGE CUDA.  The CoreX profile
# compiles .cu as C++ with `-x ivcore` and never enables the CMake CUDA
# language, so those properties produce either an empty CUDA_ARCHITECTURES
# error or a silent no-op "CUDA executable" link rule (the binary is never
# produced).  Strip them once every target in the tree exists.
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.19)
    function(_tutti_corex_strip_cuda_properties target)
        get_target_property(_type ${target} TYPE)
        if(NOT _type MATCHES "^(EXECUTABLE|STATIC_LIBRARY|SHARED_LIBRARY|MODULE_LIBRARY|OBJECT_LIBRARY)$")
            return()
        endif()
        foreach(_prop CUDA_SEPARABLE_COMPILATION CUDA_RESOLVE_DEVICE_SYMBOLS)
            set_target_properties(${target} PROPERTIES ${_prop} OFF)
        endforeach()
        get_target_property(_linker ${target} LINKER_LANGUAGE)
        if(_linker STREQUAL "CUDA")
            set_target_properties(${target} PROPERTIES LINKER_LANGUAGE CXX)
        endif()
    endfunction()

    function(_tutti_corex_strip_cuda_tree dir)
        get_property(_targets DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
        foreach(_t IN LISTS _targets)
            _tutti_corex_strip_cuda_properties(${_t})
        endforeach()
        get_property(_subdirs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
        foreach(_d IN LISTS _subdirs)
            _tutti_corex_strip_cuda_tree("${_d}")
        endforeach()
    endfunction()

    cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}"
        CALL _tutti_corex_strip_cuda_tree "${CMAKE_SOURCE_DIR}")
endif()

function(tutti_configure_cuda_like target_name)
    target_compile_definitions(${target_name} INTERFACE
        TUTTI_USE_COREX=1
        TUTTI_COMPILED_ACCELERATOR_PROFILE=\"COREX\"
        TUTTI_DEFAULT_ACCEL_ID=0
    )

    target_include_directories(${target_name} INTERFACE
        "${TUTTI_COREX_SDK}/include"
        "${TUTTI_SOURCE_DIR}/include"
    )

    target_link_directories(${target_name} INTERFACE
        "${TUTTI_COREX_LIBCUDART_DIR}/lib64"
        "${TUTTI_COREX_LINK_UMD}/lib64"
    )

    target_link_libraries(${target_name} INTERFACE
        cudart
        cuda
    )

    set(TUTTI_ACCEL_RUNTIME_LIBS "cudart" CACHE INTERNAL "CoreX runtime lib")
    set(TUTTI_ACCEL_DRIVER_LIBS  "cuda"   CACHE INTERNAL "CoreX driver lib")

    message(STATUS "Tutti: COREX profile")
    message(STATUS "Tutti:   SDK      = ${TUTTI_COREX_SDK}")
    message(STATUS "Tutti:   libcuda  = ${TUTTI_COREX_LINK_UMD}/lib64 (5.1.0)")
    message(STATUS "Tutti:   libcudart= ${TUTTI_COREX_LIBCUDART_DIR}/lib64 (5.1.0)")
endfunction()
