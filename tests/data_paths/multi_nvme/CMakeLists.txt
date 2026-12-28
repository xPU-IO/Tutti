# tests/data_paths/multi_nvme/CMakeLists.txt
#
# E2E striped StorageRuntime hardware contract test.
# Requires 2 or 4 NVMe devices + CUDA + snvme module + tutti_daemon.
# Test numbering starts at 82 (Round 15 S3's tests, not conflicting).

cmake_minimum_required(VERSION 3.18)

# Source properties are directory-scoped: .cu files must be marked as C++
# here too, otherwise CMake drops them from the target and the link fails
# with missing launch_dma_visible_fill/pattern symbols under COREX.
tutti_mark_cu_sources()

add_executable(tutti_striped_local_nvme_contract_test
    striped_local_nvme_contract_test.cpp
    fill_helper.cu
)

target_link_libraries(tutti_striped_local_nvme_contract_test PRIVATE
    tutti_striped_local_nvme_datapath
    tutti_local_file_resolver
    tutti_local_file_payload
    tutti_spi
    libnvm
    Threads::Threads
)

set_target_properties(tutti_striped_local_nvme_contract_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION ON
    LINKER_LANGUAGE CUDA
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

target_compile_options(tutti_striped_local_nvme_contract_test PRIVATE -Wall -Wextra)

add_test(NAME tutti_striped_local_nvme_contract_test
         COMMAND tutti_striped_local_nvme_contract_test)

set_tests_properties(tutti_striped_local_nvme_contract_test PROPERTIES
    LABELS "hardware;striped;runtime_e2e"
    SKIP_RETURN_CODE 77
)

message(STATUS "Configured tutti_striped_local_nvme_contract_test (hardware;striped;runtime_e2e)")

set_property(TEST tutti_striped_local_nvme_contract_test APPEND PROPERTY LABELS module_data_paths)
