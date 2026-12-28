// csrc/data_paths/local_nvme/io/submit_one.cu
//
// Host launcher for the one-thread-per-entry NVMe IO kernel.
// Ported from main's nvme_batch_xfer_kernel.cu launch shape. The launcher
// accepts the full per-operation entry batch and spans as many CUDA blocks
// as required.

#include "csrc/data_paths/local_nvme/io/submit_one.cuh"

#include <tutti/cuda_like.h>

#include <cstdio>
#include <cstdlib>

namespace tutti::data_paths::local_nvme {

cudaError_t launch_submit_one(
    const DeviceSubmitEntry* d_entries,
    EntryCompletionStatus*   d_status,
    std::uint32_t            count,
    std::uint32_t            cq_poll_budget,
    std::uint32_t            inject_flag,
    void*                    stream,
    std::uint32_t            pool_workers,
    unsigned int*            d_task_counter)
{
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    // CoreX-only knob: TUTTI_SUBMIT_TPB caps threads per block. CoreX has no
    // ITS, so lanes of one block that share a queue pair can deadlock on
    // per-lane queue waits; TUTTI_SUBMIT_TPB=1 gives every lane its own block
    // and removes that intra-warp dependency (queue-liveness discriminating
    // experiment). Other accelerators keep the one-warp block exactly as
    // before.
    std::uint32_t tpb_cap = kSubmitBlockThreads;
#if defined(TUTTI_USE_COREX)
    if (const char* tpb_env = std::getenv("TUTTI_SUBMIT_TPB")) {
        char* endp = nullptr;
        const long v = std::strtol(tpb_env, &endp, 10);
        if (endp != tpb_env && v >= 1) {
            tpb_cap = static_cast<std::uint32_t>(v);
        }
    }
#endif

    if (pool_workers == 0 || d_task_counter == nullptr) {
        // Legacy model: one thread per entry.
        const std::uint32_t tpb = tpb_cap ? tpb_cap : kSubmitBlockThreads;
        const std::uint32_t blocks = count == 0 ? 1 : 1 + (count - 1) / tpb;
#if defined(TUTTI_USE_COREX)
        static bool logged_launch_shape_legacy = false;
        if (!logged_launch_shape_legacy) {
            logged_launch_shape_legacy = true;
            std::fprintf(stderr,
                         "[tutti] SUBMIT_KERNEL legacy count=%u tpb=%u "
                         "blocks=%u tpb_cap=%u\n",
                         count, tpb, blocks, tpb_cap);
        }
#endif
        submit_one_kernel<<<blocks, tpb, 0, s>>>(
            d_entries, d_status, count, cq_poll_budget, inject_flag);
        return cudaGetLastError();
    }

    // Worker-pool model: exactly pool_workers worker threads; the task
    // cursor is reset on the same stream so a previous batch's cursor
    // cannot leak into this one.
    cudaError_t me = cudaMemsetAsync(d_task_counter, 0,
                                     sizeof(unsigned int), s);
    if (me != cudaSuccess) {
        return me;
    }
    const std::uint32_t tpb = pool_workers < tpb_cap
        ? (pool_workers ? pool_workers : 1u) : tpb_cap;
    const std::uint32_t blocks = 1 + (pool_workers - 1) / tpb;
#if defined(TUTTI_USE_COREX)
    static bool logged_launch_shape = false;
    if (!logged_launch_shape) {
        logged_launch_shape = true;
        std::fprintf(stderr,
                     "[tutti] SUBMIT_KERNEL pool_workers=%u tpb=%u blocks=%u "
                     "tpb_cap=%u\n",
                     pool_workers, tpb, blocks, tpb_cap);
    }
#endif
    submit_one_kernel_pool<<<blocks, tpb, 0, s>>>(
        d_entries, d_status, count, cq_poll_budget, inject_flag,
        d_task_counter, pool_workers);
    return cudaGetLastError();
}

// Fill kernel: writes val to the first n bytes of buf.
TUTTI_GLOBAL
void fill_pattern_kernel(unsigned char* buf, unsigned char val, std::uint64_t n)
{
    std::uint64_t tid = TUTTI_THREAD_IDX_X + (std::uint64_t)TUTTI_BLOCK_IDX_X * TUTTI_BLOCK_DIM_X;
    if (tid < n) buf[tid] = val;
}

void launch_fill_pattern(void* buf, unsigned char val, std::uint64_t n,
                          void* stream)
{
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    std::uint32_t threads = 256;  // fill kernel, not IO
    std::uint32_t blocks = (std::uint32_t)((n + threads - 1) / threads);
    fill_pattern_kernel<<<blocks, threads, 0, s>>>(
        (unsigned char*)buf, val, n);
}

} // namespace tutti::data_paths::local_nvme
