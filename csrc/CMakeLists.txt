# csrc/CMakeLists.txt -- Tutti target graph
#
# The active graph is organized around public API/SPI contracts, accelerator
# profiles, target resolvers, payloads, and DataPath packages. The older
# L0-L6 directories remain behind TUTTI_BUILD_HARDWARE_STACK as migration
# references; they do not define the target architecture.
#
# Target baseline: Linux 5.15 and CUDA 12.6+ for the CUDA profile.

# This target graph is not a standalone CMake entry.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    message(FATAL_ERROR
        "Configure Tutti from the repository root: "
        "cmake -S <repository-root> -B <build-dir>")
endif()

# Stable paths for every child CMake file.  This file is entered only through
# the repository-root CMakeLists.txt and intentionally does not call project().
get_filename_component(TUTTI_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}" ABSOLUTE)
get_filename_component(TUTTI_REPOSITORY_ROOT "${TUTTI_SOURCE_DIR}/.." ABSOLUTE)

# ---------------------------------------------------------------------------
# Global settings (inherited from parent if included as subdirectory)
# ---------------------------------------------------------------------------

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# CoreX: compile .cu sources as C++ with `-x ivcore`
# ---------------------------------------------------------------------------
# CoreX's clang has no CMake CUDA language support (its nvcc is a version
# stub).  Treat .cu as a C++ extension and pass the ivcore language + the
# corrected resource dir per source.  See csrc/cmake/accelerators/COREX.cmake.
if(TUTTI_ACCELERATOR STREQUAL "COREX")
    if(NOT DEFINED TUTTI_COREX_SDK)
        set(TUTTI_COREX_SDK "/usr/local/corex-4.4.5.1")
    endif()
    set(CMAKE_CXX_SOURCE_FILE_EXTENSIONS
        "${CMAKE_CXX_SOURCE_FILE_EXTENSIONS};cu")
    file(GLOB_RECURSE _tutti_cu_sources CONFIGURE_DEPENDS
        "${TUTTI_SOURCE_DIR}/*.cu")
    # 2026-12-13: llc's Greedy Register Allocator crashes on submit_one_kernel
    # at -O1/-O2, so that single translation unit stays at -O0. Every other
    # .cu keeps the normal optimization level; the -O0 atomicrmw bug
    # (PCSWAP SRF -> XID 22) is fixed in source by calling the NVVM atom
    # intrinsics directly (corex_atomic.h / submit_one.cuh /
    # nvme_async_primitives.cuh).
    set(_tutti_corex_cu_options
        "-std=c++17;-x;ivcore;-Xclang;-fno-cuda-host-device-constexpr")
    set(_tutti_corex_cu_options_opt0 "${_tutti_corex_cu_options};-O0")
    # 5.1.0 toolchain: the SDK root is a merged tree (ixdriver headers +
    # local/corex nvvm/libdevice). clang cannot infer the CUDA install from
    # the resource dir alone, so allow an explicit --cuda-path.
    if(TUTTI_COREX_CUDA_PATH)
        list(APPEND _tutti_corex_cu_options
            "--cuda-path=${TUTTI_COREX_CUDA_PATH}")
        list(APPEND _tutti_corex_cu_options_opt0
            "--cuda-path=${TUTTI_COREX_CUDA_PATH}")
    endif()
    if(TUTTI_COREX_CLANG_RESOURCE_DIR AND
       EXISTS "${TUTTI_COREX_CLANG_RESOURCE_DIR}")
        list(INSERT _tutti_corex_cu_options 1
            "-resource-dir=${TUTTI_COREX_CLANG_RESOURCE_DIR}")
        list(INSERT _tutti_corex_cu_options_opt0 1
            "-resource-dir=${TUTTI_COREX_CLANG_RESOURCE_DIR}")
    endif()
    # One place applies the ivcore options; both the csrc/ glob above and
    # tutti_mark_cu_sources() call it so the two paths cannot drift.
    function(_tutti_corex_apply_cu_options)
        foreach(_tutti_cu IN LISTS ARGN)
            if(_tutti_cu MATCHES "/io/submit_one\\.cu$")
                set(_tutti_cu_opts "${_tutti_corex_cu_options_opt0}")
            else()
                set(_tutti_cu_opts "${_tutti_corex_cu_options}")
            endif()
            set_source_files_properties(${_tutti_cu} PROPERTIES
                LANGUAGE CXX
                COMPILE_OPTIONS "${_tutti_cu_opts}")
        endforeach()
    endfunction()
    _tutti_corex_apply_cu_options(${_tutti_cu_sources})
endif()

# Mark this directory's .cu files as C++ sources.  Source properties are
# directory-scoped, so every CMakeLists that owns .cu files must call this
# (the compiler launcher adds `-x ivcore` for .cu).
function(tutti_mark_cu_sources)
    if(TUTTI_ACCELERATOR STREQUAL "COREX")
        file(GLOB_RECURSE _tutti_cu_here CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/*.cu")
        # Source properties are directory-scoped, so subdirectories must
        # repeat the ivcore language + C++17 options set for csrc/.
        _tutti_corex_apply_cu_options(${_tutti_cu_here})
    endif()
endfunction()

# CUDA architecture (default to Ada/Hopper, override with -DCMAKE_CUDA_ARCHITECTURES)
if(TUTTI_ACCELERATOR STREQUAL "CUDA")
    set(CMAKE_CUDA_STANDARD 17)
endif()

# ---------------------------------------------------------------------------
# Compiler flags
# ---------------------------------------------------------------------------

# C++ flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra")

# glibc < 2.34 keeps dlopen/dlclose in libdl; local_nvme resolves its backend
# with dlopen, so make the platform dl library visible to every target.
link_libraries(${CMAKE_DL_LIBS})
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -DDEBUG")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O2")

# CUDA flags
if(TUTTI_ACCELERATOR STREQUAL "CUDA")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo --expt-relaxed-constexpr --expt-extended-lambda -rdc=true")
    set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -G -DDEBUG")
    set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O2")

    # Generate code for specified architectures
    foreach(arch ${CMAKE_CUDA_ARCHITECTURES})
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_${arch},code=sm_${arch}")
    endforeach()
endif()

# ---------------------------------------------------------------------------
# Default hardware build features
# ---------------------------------------------------------------------------
# The supported preset enables the local-NVMe stack, sample extension, kernel
# module, and all tests together. These cache switches remain for internal
# component development, not as separate user-facing build modes.

option(TUTTI_FEATURE_LOCAL_NVME "Include local-NVMe DataPath and dependencies" ON)
option(TUTTI_FEATURE_MEMFS_SAMPLE "Include memfs sample extension" ON)
# Default follows the profile. The snvme kernel module drives a GPU P2P
# backend, so a HOST configure has nothing to build here -- yet the default was
# ON, and the validation below turns that into a hard configuration failure.
# A user who genuinely wants it on a non-HOST profile can still ask; the
# validation remains the guard for that request.
if(TUTTI_ACCELERATOR STREQUAL "HOST")
    set(_tutti_kernel_module_default OFF)
else()
    set(_tutti_kernel_module_default ON)
endif()
option(TUTTI_BUILD_KERNEL_MODULE
    "Configure snvme kernel-module build/load targets"
    ${_tutti_kernel_module_default})
unset(_tutti_kernel_module_default)

# System packages are preferred. If a required package is unavailable, use an
# already-populated repository vcpkg tree as a local fallback; no toolchain
# flag or alternate preset is required.
set(TUTTI_VCPKG_FALLBACK_PREFIX
    "${TUTTI_REPOSITORY_ROOT}/third_pkgs/vcpkg/installed/x64-linux")
macro(tutti_enable_vcpkg_fallback)
    if(EXISTS "${TUTTI_VCPKG_FALLBACK_PREFIX}")
        list(PREPEND CMAKE_PREFIX_PATH "${TUTTI_VCPKG_FALLBACK_PREFIX}")
        message(STATUS "Tutti: using repository vcpkg package fallback")
    endif()
endmacro()

find_package(yaml-cpp QUIET)
if(NOT yaml-cpp_FOUND)
    tutti_enable_vcpkg_fallback()
    find_package(yaml-cpp REQUIRED)
endif()
if(TARGET yaml-cpp::yaml-cpp)
    set(TUTTI_YAML_CPP_TARGET yaml-cpp::yaml-cpp)
elseif(TARGET yaml-cpp)
    set(TUTTI_YAML_CPP_TARGET yaml-cpp)
else()
    set(TUTTI_YAML_CPP_TARGET ${YAML_CPP_LIBRARIES})
endif()
message(STATUS "Tutti: yaml-cpp target: ${TUTTI_YAML_CPP_TARGET}")

# ---------------------------------------------------------------------------
# CCCL headers (cuda/atomic, cuda/std/...) — CUDA 13.0+ keeps them under
# targets/<arch>/include/cccl/, which is NOT part of CUDAToolkit_INCLUDE_DIRS.
# Add them globally BEFORE any hardware target is defined (config/ alone
# defines tutti_runtime, whose sources include cuda_like.h) so every later
# target resolves <cuda/atomic> regardless of whether CUDA lives at the
# standard /usr/local/cuda or a vendored location.
# ---------------------------------------------------------------------------
if(TUTTI_ACCELERATOR STREQUAL "CUDA")
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        foreach(_tutti_inc_dir ${CUDAToolkit_INCLUDE_DIRS})
            get_filename_component(_tutti_cuda_root "${_tutti_inc_dir}/.." ABSOLUTE)
            file(GLOB _tutti_cccl_dirs "${_tutti_cuda_root}/targets/*/include/cccl")
            if(_tutti_cccl_dirs)
                include_directories(${_tutti_cccl_dirs})
                message(STATUS "Tutti: CCCL include: ${_tutti_cccl_dirs}")
            endif()
        endforeach()
    endif()
endif()

add_subdirectory(resource)
add_subdirectory(config)

# ---------------------------------------------------------------------------
# Include directories
# ---------------------------------------------------------------------------
# The global include_directories for the project root (tutti/) was previously
# unconditional, which polluted Phase 0 contract targets (tutti_cuda_like,
# tutti_api, tutti_spi, tutti_types) and their consumers with the full tutti/
# tree.  It has been moved inside the TUTTI_BUILD_HARDWARE_STACK guard below
# so that only hardware-stack targets receive it.  Each hardware-stack layer
# and test already declares its own target_include_directories with
# $<BUILD_INTERFACE:${TUTTI_SOURCE_DIR}>, so the global directive is a
# safety net for any edge case not yet audited.

# ---------------------------------------------------------------------------
# Accelerator profile module
# ---------------------------------------------------------------------------

include("${TUTTI_SOURCE_DIR}/cmake/accelerators/${TUTTI_ACCELERATOR}.cmake")

# CCCL include-directories were already added globally before add_subdirectory(config);
# see the block above. Nothing to do here.

if(TUTTI_BUILD_KERNEL_MODULE)
    if(TUTTI_ACCELERATOR STREQUAL "HOST")
        message(FATAL_ERROR
            "TUTTI_BUILD_KERNEL_MODULE requires a GPU P2P backend; "
            "use the CUDA, MUSA, or MACA accelerator profile")
    elseif(NOT TUTTI_BUILD_HARDWARE_STACK)
        message(FATAL_ERROR
            "TUTTI_BUILD_KERNEL_MODULE requires TUTTI_BUILD_HARDWARE_STACK=ON")
    elseif(NOT TUTTI_FEATURE_LOCAL_NVME)
        message(FATAL_ERROR
            "TUTTI_BUILD_KERNEL_MODULE requires TUTTI_FEATURE_LOCAL_NVME=ON")
    endif()
endif()

# ---------------------------------------------------------------------------
# tutti_cuda_like -- profile interface library
# ---------------------------------------------------------------------------

add_library(tutti_cuda_like INTERFACE)
tutti_configure_cuda_like(tutti_cuda_like)

# ---------------------------------------------------------------------------
# tutti_api -- public usage-requirements target
#
# Consumers link only tutti_api to obtain: public headers (tutti/include plus
# the generated config public-header view), profile definition
# (TUTTI_USE_<PROFILE>), and CUDA-like vendor requirements. No source files;
# no direct CUDA links — all inherited via tutti_cuda_like.
# ---------------------------------------------------------------------------

add_library(tutti_api INTERFACE)
target_include_directories(tutti_api INTERFACE
    $<BUILD_INTERFACE:${TUTTI_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${TUTTI_CONFIG_PUBLIC_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(tutti_api INTERFACE tutti_cuda_like)

# ---------------------------------------------------------------------------
# tutti_spi -- in-repo SPI usage-requirements target
#
# Consumers link only tutti_spi to obtain: the public include root
# (tutti/include, which now also hosts <tutti/spi/...>), and -- transitively
# via tutti_api -> tutti_cuda_like -- the TUTTI_USE_<PROFILE> macro. No source
# files; no direct CUDA links; no repeated profile definition. Not gated by
# TUTTI_BUILD_HARDWARE_STACK: the SPI headers are hardware-free source-level
# contracts available in every profile, like tutti_api. After the SPI-header
# migration the build-tree and install-tree layouts match (single include
# root), so tutti_spi and tutti_api share the same include interface; tutti_spi
# is retained as the explicit "I consume the in-repo SPI" declaration point
# and as a named member of the tutti_targets export set.
# ---------------------------------------------------------------------------

add_library(tutti_spi INTERFACE)
target_include_directories(tutti_spi INTERFACE
    $<BUILD_INTERFACE:${TUTTI_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(tutti_spi INTERFACE tutti_api)

# ---------------------------------------------------------------------------
# Private package targets (new architecture)
#
# These are hardware-free header-only targets that provide the payload
# contract and the file resolver.  They do NOT propagate to
# tutti_api / tutti_spi / install public headers.
# ---------------------------------------------------------------------------

add_subdirectory(payloads/ext4_local_nvme)
add_subdirectory(resolvers/local_file)
add_subdirectory(resolvers)
add_subdirectory(data_paths)

# Storage object layer: object lifecycle, space accounting, validity and crash
# recovery. Sits above the resolvers (which it uses to reach media) and below
# the KV index. Private implementation; the SPI is
# <tutti/spi/storage_object_store.h>.
add_subdirectory(storage_objects)

# SAMPLE-ONLY: community extension sample (doc/extending_tutti.md).
# The subdirectory is added inside BUILD_TESTING (below) because its
# contract test uses add_test(), which requires include(CTest) first.
# Gated by TUTTI_FEATURE_MEMFS_SAMPLE.

# ---------------------------------------------------------------------------
# Layer 0: Abstraction (header-only, no target)
# ---------------------------------------------------------------------------

# abstraction/ provides macros (TUTTI_DEVICE, TUTTI_LAUNCH_KERNEL, etc.)
# No library target needed - headers included directly

# ---------------------------------------------------------------------------
# Layer 0: Types (header-only, interface library)
# ---------------------------------------------------------------------------

add_library(tutti_types INTERFACE)
target_include_directories(tutti_types INTERFACE
    "${TUTTI_SOURCE_DIR}"
)
target_link_libraries(tutti_types INTERFACE tutti_cuda_like)

# ---------------------------------------------------------------------------
# Hardware stack (only when TUTTI_BUILD_HARDWARE_STACK is ON)
# ---------------------------------------------------------------------------

if(TUTTI_BUILD_HARDWARE_STACK)
    # Make tutti/ headers available to all hardware-stack targets.
    # Phase 0 contract targets (built in all profiles) do NOT receive this.
    include_directories("${TUTTI_SOURCE_DIR}")

    # The CUDA profile requires CUDAToolkit (including its minimum version)
    # in cmake/accelerators/CUDA.cmake. MUSA/MACA profiles supply their own
    # SDK through their profile modules.
    find_package(Threads REQUIRED)

    if(TUTTI_FEATURE_LOCAL_NVME)
        find_package(gRPC CONFIG QUIET)
        if(NOT gRPC_FOUND)
            tutti_enable_vcpkg_fallback()
            find_package(gRPC CONFIG REQUIRED)
        endif()
        message(STATUS "Tutti: gRPC found -- nvmeservice (daemon NVMe) enabled")
    endif()

    if(TUTTI_ACCELERATOR STREQUAL "CUDA")
        message(STATUS "Tutti: Using CUDA ${CUDAToolkit_VERSION}")
        message(STATUS "Tutti: Target architectures: ${CMAKE_CUDA_ARCHITECTURES}")

        # CCCL include-directories were already added globally right after
        # the accelerator module include (see above); nothing to do here.
    elseif(TUTTI_ACCELERATOR STREQUAL "MUSA" OR TUTTI_ACCELERATOR STREQUAL "MACA")
        message(STATUS "Tutti: Using ${TUTTI_ACCELERATOR} profile "
                       "(SDK paths configured via cmake/accelerators/${TUTTI_ACCELERATOR}.cmake)")
    elseif(TUTTI_ACCELERATOR STREQUAL "COREX")
        message(STATUS "Tutti: Using COREX profile "
                       "(SDK ${TUTTI_COREX_SDK}; .cu compiled with -x ivcore)")
    endif()

    # ---------------------------------------------------------------------------
    # Local-NVMe-specific layers (gated by TUTTI_FEATURE_LOCAL_NVME)
    #
    # When OFF: libnvm, nvmeservice and LocalNvmeDataPath (and all their
    # sources/dependencies) exit configure/build entirely.
    # ---------------------------------------------------------------------------

    if(TUTTI_FEATURE_LOCAL_NVME)
        add_subdirectory(device_manager)   # libnvm + nvmeservice

        if(TUTTI_BUILD_KERNEL_MODULE)
            include("${TUTTI_SOURCE_DIR}/cmake/SNVMeModule.cmake")
        endif()

        # LocalNvmeDataPath package — needs libnvm + payload + resolver,
        # all already defined upstream.
        add_subdirectory(data_paths/local_nvme)

        # StripedDataPath package (Round 15 S5): single-kernel fused
        # multi-device submission. Needs tutti_local_nvme_datapath (shared
        # device primitives) + the striped payload/resolver already defined
        # above (lines ~170-171).
        add_subdirectory(data_paths/striped_local_nvme)

        # Preset assembly only exists for the local-NVMe runtime stack.
        add_subdirectory(presets)

        tutti_enable_data_path_factory_local_nvme()
        tutti_enable_nvme_resource_grpc()

        # Public TuttiRuntime + YAML NVMe hardware example. Keep this
        # outside BUILD_TESTING so applications can build the example without
        # enabling the test suite.
        add_subdirectory(
            "${TUTTI_REPOSITORY_ROOT}/examples/tutti_runtime"
            "${CMAKE_CURRENT_BINARY_DIR}/examples_tutti_runtime"
        )

    else()
        message(STATUS "Tutti: TUTTI_FEATURE_LOCAL_NVME=OFF -- skipping device_manager, data_paths/local_nvme")
    endif()
endif()

# ---------------------------------------------------------------------------
# Tests
#
# The default hardware build includes the full test suite. The root
# CMakeLists.txt owns include(CTest) so CTest discovers this subdirectory.
# ---------------------------------------------------------------------------

# Hardware tests cover real FIEMAP mounts and local-NVMe GPU+snvme paths.
# The default hardware build registers them with CTest labels
# "hardware;resolver" and "hardware;local_nvme".
#
# The default FOLLOWS the profile rather than being unconditionally ON. Several
# of these tests need the hardware stack (CUDA sources, striped targets), so
# enabling them under a HOST configure broke CMake generation outright: a HOST
# build could not be configured without also passing
# -DTUTTI_BUILD_HARDWARE_TESTS=OFF, which is a poor thing to require of anyone
# who just asked for the host profile.
#
# Not written as option(...) with a computed default because option() is a no-op
# once the cache holds a value: a user who passed -DTUTTI_BUILD_HARDWARE_TESTS
# explicitly keeps that choice, which is what should happen -- the profile
# supplies a default, it does not overrule an explicit request.
if(NOT DEFINED TUTTI_BUILD_HARDWARE_TESTS)
    set(TUTTI_BUILD_HARDWARE_TESTS "${TUTTI_BUILD_HARDWARE_STACK}" CACHE BOOL
        "Register hardware-dependent tests (default follows TUTTI_BUILD_HARDWARE_STACK)")
endif()

# If they were asked for anyway without the stack to support them, say so here.
# The alternative is a generation failure deep inside a hardware subdirectory
# that names a missing CUDA source rather than the actual mismatch.
if(TUTTI_BUILD_HARDWARE_TESTS AND NOT TUTTI_BUILD_HARDWARE_STACK)
    message(FATAL_ERROR
        "TUTTI_BUILD_HARDWARE_TESTS=ON requires TUTTI_BUILD_HARDWARE_STACK=ON. "
        "The tests for the hardware stack (FIEMAP mounts, local-NVMe GPU+snvme "
        "paths) cannot be built without it. Drop the option to follow the "
        "profile default, or build with TUTTI_ACCELERATOR=CUDA.")
endif()

if(BUILD_TESTING)
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/config"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_config"
    )
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/storage_runtime/assembly"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_tutti_runtime"
    )

    # SAMPLE-ONLY: community extension sample (doc/extending_tutti.md).
    # Must live inside this block: add_test() only registers in directories
    # processed after include(CTest) has enabled testing.
    # Gated by TUTTI_FEATURE_MEMFS_SAMPLE.
    if(TUTTI_FEATURE_MEMFS_SAMPLE)
        add_subdirectory(payloads/memfs)
    endif()

    # ---- Hardware-free contract tests (all profiles) ----

    # Contract test (runs in all profiles: CUDA and HOST)
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/api/cuda_like"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_cuda_like"
    )
    message(STATUS "Tutti: added tests/cuda_like (contract test)")

    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/api/accelerator_device_guard"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_accelerator_device_guard"
    )
    message(STATUS "Tutti: added accelerator device guard contract test")

    # Public API usage test (runs in all profiles: CUDA and HOST)
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/api/public_api"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_public_api"
    )
    message(STATUS "Tutti: added tests/public_api (public API usage test)")

    # SPI usage-requirements consumer test (runs in all profiles: CUDA and HOST)
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/api/spi_consumer"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_spi_consumer"
    )
    message(STATUS "Tutti: added tests/spi_consumer (SPI usage-requirements test)")

    # Runtime and DataPath SPI contracts are hardware-free and must remain
    # runnable under the HOST profile. Their fake components prove Runtime
    # routing does not require CUDA, libnvm, or a local-NVMe deployment.
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/data_paths/contract"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_data_path_contract"
    )
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/storage_runtime/contract"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_storage_runtime_contract"
    )
    # Storage-object-layer SPI: on-media layout constants plus the semantic
    # invariants callers depend on (partial reserve acceptance, under-report-
    # only cross-rank residency, fail-closed open).
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/storage_objects/store_contract"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_storage_object_store_contract"
    )
    # On-media digests. Frozen format: CRC-32C pinned to the standard vectors,
    # object_identity pinned to captured literals.
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/storage_objects/digest"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_object_digest_contract"
    )
    # Storage object layer implementation: header codec, checkpoint containers,
    # residency bitmap, space allocator. Adversarial -- corrupts headers, tears
    # checkpoint writes, desynchronises bitmaps, recycles space under records.
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/storage_objects/contract"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_storage_objects_contract"
    )
    # Placement policies and physical media layer. Verifies materialisation
    # allocates real blocks (FIEMAP cannot map holes) and that O_DIRECT
    # alignment is enforced rather than worked around.
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/storage_objects/media"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_storage_objects_media_contract"
    )
    # Whole layer as one object: reserve -> commit -> restart -> recover, plus
    # crash-before-commit and torn-header scenarios.
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/storage_objects/e2e"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_storage_object_store_e2e"
    )
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/storage_objects/segment_files"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_storage_object_store_segment_files"
    )
    message(STATUS "Tutti: added tests/data_path_contract and tests/storage_runtime/contract")

    # Additional hardware-free contract tests (status, memory_types,
    # io_types, storage_target_resolver, payload).
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/api/status"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_status_contract"
    )
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/api/memory_types"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_memory_types_contract"
    )
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/api/io_types"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_io_types_contract"
    )
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/resolvers/contract"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_storage_target_resolver_contract"
    )
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/payloads/contract"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_payload_contract"
    )
    message(STATUS "Tutti: added hardware-free contract tests (status, memory_types, io_types, storage_target_resolver, payload)")

    # UAPI contract test (hardware-free; verifies shared tutti_snvme.h layout,
    # ABI version, capability bits, and static_assert locks).
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/device_manager/uapi"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_uapi_contract"
    )
    message(STATUS "Tutti: added tests/uapi_contract (hardware-free UAPI contract test)")

    # Phase 3 header-hygiene consumer test (hardware-free).
    # Links ONLY tutti_api; uses __has_include to assert that local-NVMe
    # private headers (libnvm, nvmeservice, snvme kernel, CUDA kernel) are
    # NOT reachable from the public include path.
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/api/header_hygiene"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_header_hygiene"
    )
    message(STATUS "Tutti: added tests/header_hygiene (Phase 3 header-hygiene consumer test)")

    # MockDataPath kit contract test (hardware-free; proves the kit itself
    # satisfies the DataPath SPI as a reference implementation).
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/data_paths/mock"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_mock_data_path_kit_contract"
    )
    message(STATUS "Tutti: added tests/mock_data_path_kit_contract (MockDataPath kit self-contract test)")

    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/resource/contract"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_resource"
    )
    message(STATUS "Tutti: added tests/resource (hardware-free Resource contract)")

    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/resolvers/factory"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_resolvers"
    )
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/data_paths/factory"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_datapaths"
    )
    message(STATUS "Tutti: added resolver and DataPath factory tests")

    # Round 17 S1: MountManager host-side unit tests (hardware-free).
    # Tests config parsing, /proc scanning, mount/unmount lifecycle
    # with tmpfs, and force-exit flag.  No real NVMe devices needed.
    add_subdirectory(
        "${TUTTI_REPOSITORY_ROOT}/tests/device_manager/mount_manager"
        "${CMAKE_CURRENT_BINARY_DIR}/tests_mount_manager_contract"
    )
    message(STATUS "Tutti: added tests/mount_manager_contract (host;mount_manager)")

    # ---- Hardware tests (gated by TUTTI_BUILD_HARDWARE_TESTS) ----

    if(TUTTI_BUILD_HARDWARE_TESTS)
        # Resolver test: creates real files on NVMe mount, calls FIEMAP.
        # Links tutti_local_file_resolver (always built, hardware-free header-only).
        # Needs TUTTI_BUILD_HARDWARE_TESTS=ON; labelled "hardware;resolver".
        add_subdirectory(
            "${TUTTI_REPOSITORY_ROOT}/tests/resolvers/local_file"
            "${CMAKE_CURRENT_BINARY_DIR}/tests_resolver_contract"
        )
        message(STATUS "Tutti: added tests/resolver_contract (hardware;resolver)")

        # Local-NVMe DataPath tests: link tutti_local_nvme_datapath which is
        # only defined when TUTTI_FEATURE_LOCAL_NVME=ON.  When OFF, these
        # tests are not registered (they don't exist, not fail).
        if(TUTTI_FEATURE_LOCAL_NVME)
            # Local-NVMe DataPath test: needs GPU + snvme + libnvm.
            # Labelled "hardware;local_nvme".
            add_subdirectory(
                "${TUTTI_REPOSITORY_ROOT}/tests/data_paths/local_nvme"
                "${CMAKE_CURRENT_BINARY_DIR}/tests_local_nvme_datapath_contract"
            )
            message(STATUS "Tutti: added tests/local_nvme_datapath_contract (hardware;local_nvme)")

            # Public-Runtime → resolver → local-NVMe E2E acceptance gate.
            # Labelled "hardware;local_nvme;runtime_e2e".
            add_subdirectory(
                "${TUTTI_REPOSITORY_ROOT}/tests/storage_runtime/local_nvme"
                "${CMAKE_CURRENT_BINARY_DIR}/tests_storage_runtime_local_nvme_contract"
            )
            message(STATUS "Tutti: added tests/storage_runtime_local_nvme_contract (hardware;local_nvme;runtime_e2e)")

            # StripedDataPath test: needs 2 GPU-attached NVMe devices + libnvm.
            # Labelled "hardware;striped;runtime_e2e".
            add_subdirectory(
                "${TUTTI_REPOSITORY_ROOT}/tests/data_paths/multi_nvme"
                "${CMAKE_CURRENT_BINARY_DIR}/tests_striped_local_nvme_contract"
            )
            message(STATUS "Tutti: added tests/striped_local_nvme_contract (hardware;striped;runtime_e2e)")

            # md RAID0 over the NVMe namespaces: GPU member-direct IO checked
            # byte-for-byte against the kernel md/ext4 path.
            add_subdirectory(
                "${TUTTI_REPOSITORY_ROOT}/tests/storage_runtime/raid0"
                "${CMAKE_CURRENT_BINARY_DIR}/tests_raid0_local_nvme_contract"
            )

            # chrdev <-> controller identity through the preset (two daemons).
            add_subdirectory(
                "${TUTTI_REPOSITORY_ROOT}/tests/device_manager/snvme_identity"
                "${CMAKE_CURRENT_BINARY_DIR}/tests_snvme_identity_contract"
            )

            add_subdirectory(
                "${TUTTI_REPOSITORY_ROOT}/tests/data_paths/async_completion"
                "${CMAKE_CURRENT_BINARY_DIR}/tests_async_completion_contract"
            )

            # Round 19 S1: batch open performance microbenchmark.
            # Not a ctest (perf number, not pass/fail); manually invoked.
            add_subdirectory(
                "${TUTTI_REPOSITORY_ROOT}/tests/data_paths/perf/batch_open"
                "${CMAKE_CURRENT_BINARY_DIR}/tests_batch_open_perf"
            )

            # Round 20 S2: layerwise KV-cache overlap example (moved to root examples/).
            # HY3-shaped 3-stream pipeline: read(L+1) || compute(L) || write(L-1).
            # Uses ONLY public StorageRuntime API + preset factory.
            add_subdirectory(
                "${TUTTI_REPOSITORY_ROOT}/examples/layerwise_kv_overlap"
                "${CMAKE_CURRENT_BINARY_DIR}/examples_layerwise_kv_overlap"
            )

            # Single-drive small-IO bandwidth probe (32 KiB goal: match the
            # fio libaio baseline from one GPU kernel). Manual workload.
            add_subdirectory(
                "${TUTTI_REPOSITORY_ROOT}/examples/nvme_bw_probe"
                "${CMAKE_CURRENT_BINARY_DIR}/examples_nvme_bw_probe"
            )

            # Round 19 S3b: registration throughput microbenchmark.
            # Not a ctest (perf number, not pass/fail); manually invoked.
            add_subdirectory(
                "${TUTTI_REPOSITORY_ROOT}/tests/data_paths/perf/register"
                "${CMAKE_CURRENT_BINARY_DIR}/tests_register_perf"
            )

        else()
            message(STATUS "Tutti: TUTTI_FEATURE_LOCAL_NVME=OFF -- skipping local_nvme hardware tests")
        endif()
    endif()

endif()

# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------

# Install cuda_like profile headers
install(DIRECTORY "${TUTTI_SOURCE_DIR}/include/tutti/" DESTINATION include/tutti
        FILES_MATCHING PATTERN "*.h")

# Install tutti_cuda_like into the existing export set
install(TARGETS tutti_cuda_like
    EXPORT tutti_targets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

# Install tutti_api into the existing export set
install(TARGETS tutti_api
    EXPORT tutti_targets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

# Install tutti_spi into the existing export set
install(TARGETS tutti_spi
    EXPORT tutti_targets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

# Layer-specific headers installed by their own CMakeLists.txt
