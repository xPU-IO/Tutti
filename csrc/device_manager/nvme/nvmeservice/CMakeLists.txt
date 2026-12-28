tutti_mark_cu_sources()
# csrc/device_manager/nvme/nvmeservice/CMakeLists.txt
# NVMeService: Cross-process daemon providing Level-1 queue arbitration
#
# Layer 2 component: gRPC server + client library

cmake_minimum_required(VERSION 3.18)

# =============================================================================
# Dependencies
# =============================================================================

find_package(gRPC CONFIG REQUIRED)
if(NOT TARGET protobuf::protoc)
    # Prefer the package's own config (vcpkg/custom prefixes) so protobuf
    # matches gRPC; fall back to module mode for distro packages (Ubuntu
    # libprotobuf-dev) that ship no protobuf-config.cmake.
    find_package(Protobuf CONFIG QUIET)
    if(NOT Protobuf_FOUND)
        find_package(Protobuf QUIET)
    endif()
    if(NOT Protobuf_FOUND)
        tutti_enable_vcpkg_fallback()
        find_package(Protobuf CONFIG QUIET)
        if(NOT Protobuf_FOUND)
            find_package(Protobuf REQUIRED)
        endif()
    endif()
endif()

# Determine protoc executable
if(TARGET protobuf::protoc)
    set(PROTOC_EXECUTABLE "$<TARGET_FILE:protobuf::protoc>")
elseif(Protobuf_PROTOC_EXECUTABLE)
    set(PROTOC_EXECUTABLE "${Protobuf_PROTOC_EXECUTABLE}")
else()
    message(FATAL_ERROR "protoc not found for nvmeservice")
endif()

# gRPC C++ plugin
set(GRPC_CPP_PLUGIN_LOCATION "$<TARGET_FILE:gRPC::grpc_cpp_plugin>")

# =============================================================================
# Protobuf/gRPC Code Generation
# =============================================================================

set(NVMESERVICE_PROTO "${CMAKE_CURRENT_SOURCE_DIR}/src/nvmeservice.proto")
set(PROTO_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")

file(MAKE_DIRECTORY "${PROTO_OUT_DIR}")

add_custom_command(
    OUTPUT
        "${PROTO_OUT_DIR}/nvmeservice.pb.cc"
        "${PROTO_OUT_DIR}/nvmeservice.pb.h"
        "${PROTO_OUT_DIR}/nvmeservice.grpc.pb.cc"
        "${PROTO_OUT_DIR}/nvmeservice.grpc.pb.h"
    COMMAND "${PROTOC_EXECUTABLE}"
        --cpp_out "${PROTO_OUT_DIR}"
        --grpc_out "${PROTO_OUT_DIR}"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/src"
        --plugin=protoc-gen-grpc="${GRPC_CPP_PLUGIN_LOCATION}"
        "${NVMESERVICE_PROTO}"
    DEPENDS "${NVMESERVICE_PROTO}"
    COMMENT "Generating protobuf/gRPC code for nvmeservice"
)

set(NVMESERVICE_PROTO_SRCS
    "${PROTO_OUT_DIR}/nvmeservice.pb.cc"
    "${PROTO_OUT_DIR}/nvmeservice.grpc.pb.cc"
)

set(NVMESERVICE_PROTO_HDRS
    "${PROTO_OUT_DIR}/nvmeservice.pb.h"
    "${PROTO_OUT_DIR}/nvmeservice.grpc.pb.h"
)

# =============================================================================
# Source Collection
# =============================================================================

file(GLOB NVMESERVICE_SOURCES
    src/*.cpp
    src/*.cu
)

# =============================================================================
# Library Target
# =============================================================================

add_library(nvmeservice SHARED
    ${NVMESERVICE_SOURCES}
    ${NVMESERVICE_PROTO_SRCS}
)

set_target_properties(nvmeservice PROPERTIES
    OUTPUT_NAME "nvmeservice"
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)

# =============================================================================
# Include Directories
# =============================================================================

target_include_directories(nvmeservice
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
        $<BUILD_INTERFACE:${PROTO_OUT_DIR}>
        $<INSTALL_INTERFACE:include/nvmeservice>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${TUTTI_REPOSITORY_ROOT}   # csrc/common/md_raid0.h
)

# =============================================================================
# Dependencies
# =============================================================================

target_link_libraries(nvmeservice
    PUBLIC
        gRPC::grpc++
        protobuf::libprotobuf
    PRIVATE
        libnvm
        Threads::Threads
        ${TUTTI_YAML_CPP_TARGET}
        ${TUTTI_FILESYSTEM_LIBS}
)

# =============================================================================
# Installation
# =============================================================================

install(TARGETS nvmeservice
    EXPORT tutti_targets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

install(FILES
    src/nvmeservice_client.h
    src/nvmeservice_server.h
    src/nvmeservice_config.h
    src/nvmeservice_state.h
    ${NVMESERVICE_PROTO_HDRS}
    DESTINATION include/nvmeservice
)

# =============================================================================
# Examples Subdirectory
# =============================================================================

add_subdirectory(examples)

if(BUILD_TESTING)
    add_executable(nvmeservice_phase3_contract_test
        "${TUTTI_REPOSITORY_ROOT}/tests/device_manager/nvmeservice/nvmeservice_phase3_contract_test.cpp"
    )
    target_link_libraries(nvmeservice_phase3_contract_test PRIVATE
        nvmeservice
        libnvm
        gRPC::grpc++
        protobuf::libprotobuf
        Threads::Threads
    )
    set_target_properties(nvmeservice_phase3_contract_test PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        BUILD_RPATH "$ORIGIN"
    )
    add_test(NAME nvmeservice_phase3_contract
             COMMAND nvmeservice_phase3_contract_test)
    set_tests_properties(nvmeservice_phase3_contract PROPERTIES
        LABELS "contract;nvmeservice;phase3;module_device_manager"
        TIMEOUT 60)
endif()
