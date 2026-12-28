# Tutti has one canonical CMake entry: the repository root.
cmake_minimum_required(VERSION 3.18)

set(TUTTI_ACCELERATOR "CUDA" CACHE STRING
    "Tutti accelerator profile: CUDA|HOST|MUSA|MACA|COREX")
set_property(CACHE TUTTI_ACCELERATOR PROPERTY STRINGS CUDA HOST MUSA MACA COREX)
string(TOUPPER "${TUTTI_ACCELERATOR}" TUTTI_ACCELERATOR)
if(NOT TUTTI_ACCELERATOR MATCHES "^(CUDA|HOST|MUSA|MACA|COREX)$")
    message(FATAL_ERROR
        "TUTTI_ACCELERATOR='${TUTTI_ACCELERATOR}' is not supported. "
        "Supported values: CUDA, HOST, MUSA, MACA, COREX "
        "(MUSA/MACA are framework stubs; see doc/gpu-porting-guide.md)")
endif()

# CMake initializes this value while enabling CUDA in project(), so the
# project default must be established first.  Explicit -D values still win.
if(TUTTI_ACCELERATOR STREQUAL "CUDA" AND
   NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 90 CACHE STRING
        "CUDA architectures for Tutti")
endif()

# On hosts without nvcc on PATH or a standard /usr/local/cuda install, the
# CUDA toolkit may be vendored under third_pkgs/nvidia/cuda-toolkit (the whole
# third_pkgs/ tree is gitignored).  Prefer the standard location (CMake finds
# it natively); only fall back to the vendored toolkit when nvcc is otherwise
# undiscoverable, so the build works out-of-the-box without per-developer
# PATH/CUDAToolkit_ROOT setup.  Explicit -DCMAKE_CUDA_COMPILER still wins.
if(NOT TUTTI_ACCELERATOR STREQUAL "HOST" AND
   NOT TUTTI_ACCELERATOR STREQUAL "COREX" AND
   NOT CMAKE_CUDA_COMPILER)
    find_program(_tutti_nvcc nvcc)
    if(NOT _tutti_nvcc)
        set(_tutti_vendored_cuda
            "${CMAKE_CURRENT_SOURCE_DIR}/third_pkgs/nvidia/cuda-toolkit")
        if(EXISTS "${_tutti_vendored_cuda}/bin/nvcc")
            set(CMAKE_CUDA_COMPILER "${_tutti_vendored_cuda}/bin/nvcc"
                CACHE FILEPATH "CUDA compiler" FORCE)
            set(CUDAToolkit_ROOT "${_tutti_vendored_cuda}"
                CACHE PATH "CUDA toolkit root" FORCE)
        endif()
    endif()
endif()

# Version has one source of truth: the repository-root VERSION file, shared by
# this project() call and the three Python distributions.  project() needs the
# literal at configure time, so it must be read before the call below.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" TUTTI_VERSION)
string(STRIP "${TUTTI_VERSION}" TUTTI_VERSION)
if(NOT TUTTI_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
    message(FATAL_ERROR
        "VERSION must be a major.minor.patch triplet, got '${TUTTI_VERSION}'")
endif()

if(TUTTI_ACCELERATOR STREQUAL "COREX")
    # CoreX uses its clang as the single host+device compiler; .cu files are
    # compiled with `-x ivcore` (see csrc/CMakeLists.txt source properties).
    # The SDK root is a cache entry so a container or a different pinned SDK
    # version can point at its own install without editing this file.
    set(TUTTI_COREX_TOOLCHAIN_ROOT "/usr/local/corex-4.4.5.1" CACHE PATH
        "CoreX SDK root providing clang (must match the pinned runtime)")
    if(NOT CMAKE_C_COMPILER)
        set(CMAKE_C_COMPILER "${TUTTI_COREX_TOOLCHAIN_ROOT}/bin/clang"
            CACHE FILEPATH "CoreX C compiler")
    endif()
    if(NOT CMAKE_CXX_COMPILER)
        set(CMAKE_CXX_COMPILER "${TUTTI_COREX_TOOLCHAIN_ROOT}/bin/clang++"
            CACHE FILEPATH "CoreX C++ compiler")
    endif()
    # The resource dir is explicit because some SDK installs put the CUDA
    # wrapper headers under lib64/clang/<major> while clang advertises
    # lib/clang/<major>.  The major differs by SDK line (18 for 4.4.5.x, 22
    # for 5.1.0), so pick the newest <major> actually installed instead of
    # hardcoding one.  An empty/nonexistent path is skipped so clang can fall
    # back to its own resource dir.
    set(TUTTI_COREX_CLANG_RESOURCE_DIR "" CACHE PATH
        "CoreX clang resource dir (default: newest under <toolchain>/lib64/clang)")
    if(NOT TUTTI_COREX_CLANG_RESOURCE_DIR)
        file(GLOB _tutti_corex_res_dirs
            "${TUTTI_COREX_TOOLCHAIN_ROOT}/lib64/clang/*"
            "${TUTTI_COREX_TOOLCHAIN_ROOT}/lib/clang/*")
        if(_tutti_corex_res_dirs)
            list(SORT _tutti_corex_res_dirs COMPARE NATURAL ORDER DESCENDING)
            list(GET _tutti_corex_res_dirs 0 TUTTI_COREX_CLANG_RESOURCE_DIR)
        endif()
        unset(_tutti_corex_res_dirs)
    endif()
    if(EXISTS "${TUTTI_COREX_CLANG_RESOURCE_DIR}")
        set(CMAKE_C_FLAGS
            "${CMAKE_C_FLAGS} -resource-dir=${TUTTI_COREX_CLANG_RESOURCE_DIR}")
        set(CMAKE_CXX_FLAGS
            "${CMAKE_CXX_FLAGS} -resource-dir=${TUTTI_COREX_CLANG_RESOURCE_DIR}")
    endif()
endif()

if(TUTTI_ACCELERATOR STREQUAL "HOST" OR TUTTI_ACCELERATOR STREQUAL "COREX")
    project(Tutti VERSION ${TUTTI_VERSION} LANGUAGES C CXX)
else()
    # CUDA is currently also the compiler integration used by the MUSA/MACA
    # framework stubs.  Their profile modules provide vendor-specific SDKs.
    project(Tutti VERSION ${TUTTI_VERSION} LANGUAGES C CXX CUDA)
endif()

# CTest must be enabled at the repository root so `ctest --test-dir <build>`
# discovers tests registered by the tutti subdirectory.
option(BUILD_TESTING "Build Tutti tests" ON)
if(BUILD_TESTING)
    include(CTest)
endif()

# The root owns project()/language initialization.  The target graph is kept
# in csrc/CMakeLists.txt as a regular subdirectory (not a standalone entry).

# CoreX: make `.cu` a C++ source extension globally.  The per-file compiler
# launcher (see -DCMAKE_CXX_COMPILER_LAUNCHER) adds `-x ivcore` only for .cu.
if(TUTTI_ACCELERATOR STREQUAL "COREX")
    set(CMAKE_CXX_SOURCE_FILE_EXTENSIONS
        "${CMAKE_CXX_SOURCE_FILE_EXTENSIONS};cu")
endif()

# GCC 8 keeps std::filesystem in a separate libstdc++fs; GCC 9+ folds it into
# libstdc++.  Detect and expose so filesystem-using targets link it explicitly.
set(TUTTI_FILESYSTEM_LIBS "")
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.0)
    set(TUTTI_FILESYSTEM_LIBS stdc++fs)
endif()

add_subdirectory(csrc)
