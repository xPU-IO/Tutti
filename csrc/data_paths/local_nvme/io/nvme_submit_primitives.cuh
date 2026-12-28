#pragma once

// csrc/data_paths/local_nvme/io/nvme_submit_primitives.cuh
//
// Shared NVMe submission primitives.
//
// Extracted from submit_one.cuh (Round 15 Session 5) so that both the
// single-device kernel (submit_one.cuh's submit_one_kernel) and the
// striped multi-device kernel (striped_local_nvme's fused_submit_kernel)
// can reuse the same resolve_lba + queue acquire + SQE issue + CQ bounded
// poll code without duplication.
//
// Layout:
//   - Host-visible section (no __CUDACC__ guard): EntryCompletionStatus.
//     Plain include-able from .cpp translation units.
//   - Device-only section (__CUDACC__ guard): QueueAcquireHelper,
//     resolve_lba, submit_read_one, submit_write_one.  Pulls in libnvm
//     device headers; must NOT be included from plain .cpp files.
//
// No behavioral change to LocalNvmeDataPath — every function below is
// byte-for-byte identical to what used to live directly in submit_one.cuh.

#include <cstdint>

#include "csrc/data_paths/local_nvme/io/tutti_gpu_primitives.cuh"

namespace tutti::data_paths::local_nvme {

// -------------------------------------------------------------------------
// EntryCompletionStatus -- per-entry completion status written by the
// device kernel and read back by the host after the stream event signals.
//
//   result: 0 = success, 1 = resolve_lba failure,
//           2 = CQ timeout, 3 = NVMe CQ error status (non-zero SCT/SC),
//           4 = a queue wait expired (see dbg_site),
//           UINT32_MAX = pending / kernel did not execute this entry
//   nvme_status_dword3: raw CQE dword[3] for error diagnostics (0 if ok)
//   dbg_*: bounded-wait diagnostics (all zero on success). Written on every
//          path because the status array is not pre-cleared.
// -------------------------------------------------------------------------
constexpr std::uint32_t kEntryCompletionPending = UINT32_MAX;

struct EntryCompletionStatus {
    std::uint32_t result = kEntryCompletionPending;
    std::uint32_t nvme_status_dword3 = 0;
    std::uint32_t dbg_site = 0;   // NVM_WAIT_* that expired
    std::uint32_t dbg_qidx = 0;   // queue pair index
    std::uint32_t dbg_a = 0;      // ticket / cid / pos
    std::uint32_t dbg_b = 0;      // expected id / slot value
    std::uint32_t dbg_c = 0;      // observed value
    std::uint32_t dbg_d = 0;      // SQ head
    std::uint32_t dbg_e = 0;      // SQ tail
    std::uint32_t dbg_f = 0;      // CQ head / in_ticket
    std::uint32_t dbg_g = 0;      // command id being waited for
    std::uint32_t dbg_h = 0;      // head_mark at blocking CQ head slot
    std::uint32_t dbg_i = 0;      // cq->head_lock
    std::uint32_t dbg_j = 0;      // cq->tail (claims issued)
    std::uint32_t dbg_k = 0;      // ring scan: occurrences of this cid
    std::uint32_t dbg_l = 0;      // ring scan: first slot holding it
    std::uint32_t dbg_m = 0;      // ring scan: phase there
    std::uint32_t dbg_n = 0;      // ring scan: occurrences of the head cid
};

// Block size of every NVMe submit kernel: one warp. Not configurable -- the
// number of IO threads is set by the worker count, and a block of one warp
// wastes no lanes. On a device whose SMs are all held by a full-device GEMM,
// 8 one-warp blocks and 1 block of 256 threads cost that GEMM the same
// (any resident IO block forces it into a second wave).
constexpr std::uint32_t kSubmitBlockThreads = 32;

} // namespace tutti::data_paths::local_nvme

// =========================================================================
// Device-only code below — compiled only by nvcc.
// =========================================================================
#if defined(__CUDACC__)

#include "csrc/data_paths/local_nvme/io/device_target.h"

// libnvm device headers — same include ordering as main's
// queue_acquire_helper.cuh.
#include <ctrl.h>
#include <queue.h>
#include <nvm_parallel_queue.h>
#include <nvm_cmd.h>

#include <cstdio>

namespace tutti::data_paths::local_nvme {

// -------------------------------------------------------------------------
// QueueAcquireHelper — ported from main.
// -------------------------------------------------------------------------

class QueueAcquireHelper {
public:
    // Global thread index modulo the queue count. (main used
    // blockDim * 32 + threadIdx, which ignores blockIdx: every block's
    // thread t landed on the same queue.)
    TUTTI_DEVICE TUTTI_FORCEINLINE
    static std::uint32_t acquire_queue(std::uint32_t num_queues) {
        return (TUTTI_BLOCK_IDX_X * TUTTI_BLOCK_DIM_X + TUTTI_THREAD_IDX_X) % num_queues;
    }

    TUTTI_DEVICE TUTTI_FORCEINLINE
    static void release_queue(std::uint32_t /*queue_idx*/) {}

    TUTTI_DEVICE TUTTI_FORCEINLINE
    static bool issue_nvme_cmd(QueuePair* qp,
                               std::uint64_t  prp1,
                               std::uint64_t  prp2,
                               std::uint64_t  n_blocks,
                               std::uint64_t  starting_lba,
                               std::uint8_t   opcode,
                               std::uint16_t* cid_out,
                               NvmWaitDiag*   diag)
    {
        nvm_cmd_t cmd;
        nvm_cmd_clear(&cmd);           // zero-init entire 64-byte SQE
        std::uint16_t cid = 0;
        if (!get_cid(&qp->sq, &cid)) {  // bounded: leaked cids
            if (diag) diag->site = NVM_WAIT_CID;
            return false;
        }
        *cid_out = cid;
        nvm_cmd_header  (&cmd, cid, opcode, qp->nvmNamespace);
        nvm_cmd_data_ptr(&cmd, prp1, prp2);
        nvm_cmd_rw_blks (&cmd, starting_lba, n_blocks);
        return sq_enqueue(&qp->sq, &cmd, diag) == NVM_WAIT_OK;
    }

    // Snapshot of the CQ ring and retired-ring state for one cid. Used both
    // when a poll recovers from the retired ring (site 9) and when it times
    // out (site NVM_WAIT_CQ_POLL), so a late-owner stall is attributable
    // from the host log alone.
    TUTTI_DEVICE TUTTI_FORCEINLINE
    static void fill_cq_diag(QueuePair* qp, uint16_t cid, NvmWaitDiag* diag) {
        if (!diag) return;
        diag->c = qp->cq.head.load(cuda::memory_order_relaxed);
        diag->d = qp->sq.head.load(cuda::memory_order_relaxed);
        diag->e = qp->sq.tail.load(cuda::memory_order_relaxed);
        diag->f = qp->cq.tail.load(cuda::memory_order_relaxed);
        diag->g = cid;
        diag->j = qp->cq.orphan_retired;
        diag->h = qp->cq.retired_head;
        diag->i = 0;
        for (std::uint32_t r = 0; r < NVM_RETIRED_RING; ++r) {
            if (qp->cq.retired &&
                qp->cq.retired[r * 3u] == (std::uint32_t)cid) {
                diag->i++;
            }
        }
        const std::uint32_t nslots = qp->cq.qs_minus_1 + 1u;
        const volatile nvm_cpl_t* hv = (const volatile nvm_cpl_t*)qp->cq.vaddr;
        std::uint32_t hits = 0, first_loc = 0xffffffffu;
        std::uint32_t first_phase = 0xffffffffu;
        for (std::uint32_t s2 = 0; s2 < nslots; ++s2) {
            const std::uint32_t cpl2 = hv[s2].dword[3];
            if ((cpl2 & 0xffffu) == (std::uint32_t)cid) {
                if (hits == 0u) {
                    first_loc = s2;
                    first_phase = (cpl2 >> 16) & 1u;
                }
                hits++;
            }
        }
        diag->k = hits;
        diag->l = first_loc;
        diag->m = first_phase;
        const std::uint32_t hnow =
            qp->cq.head.load(cuda::memory_order_relaxed);
        diag->b = qp->cq.head_mark[hnow & qp->cq.qs_minus_1]
                      .val.load(cuda::memory_order_relaxed);
        diag->n = hv[hnow & qp->cq.qs_minus_1].dword[3];
    }

    // Bounded poll: returns the real CQ slot on completion (whether or not
    // the CQE reports an NVMe error), or NVM_CQ_TIMEOUT on budget exhaustion
    // or an expired queue wait (diag->site says which).
    // timing (optional): timing[0] = CQE observed, timing[1] = slot reclaimed.
    __device__ __forceinline__
    static uint32_t poll_bounded(QueuePair* qp, uint16_t cid,
                                  uint32_t cq_poll_budget,
                                  uint32_t* out_status_dword3,
                                  unsigned long long* timing = nullptr,
                                  NvmWaitDiag* diag = nullptr)
    {
        // A stale match (slot already reclaimed while we scanned) is retried
        // rather than claimed. This is not expected in normal operation; the
        // retry is bounded so a corrupt ring still fails instead of hanging.
        const unsigned long long poll_start = nvm_wait_clock();
        for (int attempt = 0; attempt < 4; ++attempt) {
            uint32_t abs_idx = 0xffffffffu;
            uint32_t retired_status = 0;
            uint32_t loc = cq_poll_bounded(&qp->cq, cid, cq_poll_budget,
                                           &abs_idx, &retired_status);
            if (timing) timing[0] = TUTTI_GLOBALTIMER_NS();
            if (loc != NVM_CQ_TIMEOUT && abs_idx == 0xfffffffeu) {
                // Completion was retired as an orphan before we polled it.
                // The CQE is still final; recover the result from the ring.
                *out_status_dword3 = retired_status;
                if (diag) {
                    // site 9 = success recovered from the retired ring. Kept
                    // distinct from NVM_WAIT_* (1..8) so a silent multi-second
                    // stall can be attributed instead of looking like a plain
                    // success. a = poll wait in milliseconds.
                    diag->site = 9u;
                    diag->a = (std::uint32_t)((nvm_wait_clock() - poll_start) /
                                              ((std::uint64_t)1600000u));
                    fill_cq_diag(qp, cid, diag);
                }
                put_cid(&qp->sq, cid);
                if (timing) timing[1] = TUTTI_GLOBALTIMER_NS();
                return 0u;
            }
            if (loc == NVM_CQ_TIMEOUT) {
                if (timing) timing[1] = timing[0];
                if (diag) {
                    diag->site = NVM_WAIT_CQ_POLL;
                    diag->a = cid;
                    fill_cq_diag(qp, cid, diag);
                }
                return NVM_CQ_TIMEOUT;
            }
            const volatile nvm_cpl_t* cpl = (const volatile nvm_cpl_t*)qp->cq.vaddr;
            uint32_t cpl_entry = cpl[loc].dword[3];
            *out_status_dword3 = cpl_entry;
            if (diag) diag->g = cid;
            std::uint32_t rc = cq_dequeue(&qp->cq, loc, &qp->sq, diag, abs_idx);
            if (rc == NVM_WAIT_OK) {
                put_cid(&qp->sq, cid);
                if (timing) timing[1] = TUTTI_GLOBALTIMER_NS();
                return loc;
            }
            if (rc != NVM_WAIT_STALE) {
                if (timing) timing[1] = TUTTI_GLOBALTIMER_NS();
                return NVM_CQ_TIMEOUT;
            }
            // stale: look for the real completion again
        }
        if (timing) timing[1] = timing[0];
        return NVM_CQ_TIMEOUT;
    }
};

// -------------------------------------------------------------------------
// resolve_lba — maps (logical_off_bytes, nbytes) onto (starting_lba, n_blocks)
// by walking DeviceTargetHandle::extents.  Rejects requests that span
// multiple extents.
// -------------------------------------------------------------------------

TUTTI_DEVICE TUTTI_FORCEINLINE
bool try_lba_extent(const DeviceLbaExtent& ext,
                    std::uint64_t          ext_start,
                    std::uint64_t          want_blk_first,
                    std::uint64_t          want_blk_last,
                    std::uint64_t          want_blk_count,
                    std::uint64_t*         starting_lba_out,
                    std::uint64_t*         n_blocks_out)
{
    const std::uint64_t ext_end = ext_start + ext.length_blocks;
    if (want_blk_first >= ext_start && want_blk_last <= ext_end) {
        const std::uint64_t off_in_ext = want_blk_first - ext_start;
        *starting_lba_out = ext.start_lba + off_in_ext;
        *n_blocks_out     = want_blk_count;
        return true;
    }
    return false;
}

TUTTI_DEVICE TUTTI_FORCEINLINE
bool resolve_lba(const DeviceTargetHandle* h,
                 std::uint64_t             logical_off,
                 std::uint64_t             nbytes,
                 std::uint64_t*            starting_lba_out,
                 std::uint64_t*            n_blocks_out,
                 std::uint32_t             inject_flag = 0)
{
    if (inject_flag & 0x1u) return false;

    if (h == nullptr || h->num_extents == 0) return false;
    if (nbytes == 0)                         return false;

    const std::uint32_t bs     = h->nvme_block_size;
    const std::uint32_t bs_log = h->nvme_block_size_log;

    if ((logical_off & (bs - 1)) != 0) return false;
    if ((nbytes      & (bs - 1)) != 0) return false;

    if (logical_off + nbytes > h->logical_size_bytes) return false;

    const std::uint64_t disk_off       = logical_off + (std::uint64_t)h->header_bytes;
    const std::uint64_t want_blk_first = disk_off >> bs_log;
    const std::uint64_t want_blk_count = nbytes   >> bs_log;
    const std::uint64_t want_blk_last  = want_blk_first + want_blk_count;

    std::uint64_t cursor = 0;

    const std::uint32_t n_inline = h->num_extents < kDeviceTargetInlineExtents
                                 ? h->num_extents
                                 : kDeviceTargetInlineExtents;
    for (std::uint32_t i = 0; i < n_inline; ++i) {
        if (try_lba_extent(h->extents[i], cursor, want_blk_first, want_blk_last,
                           want_blk_count, starting_lba_out, n_blocks_out))
            return true;
        cursor += h->extents[i].length_blocks;
    }

    if (h->num_extents > kDeviceTargetInlineExtents &&
        h->extents_overflow != nullptr) {
        const std::uint32_t n_overflow = h->num_extents - kDeviceTargetInlineExtents;
        for (std::uint32_t j = 0; j < n_overflow; ++j) {
            if (try_lba_extent(h->extents_overflow[j], cursor, want_blk_first,
                               want_blk_last, want_blk_count,
                               starting_lba_out, n_blocks_out))
                return true;
            cursor += h->extents_overflow[j].length_blocks;
        }
    }

    return false;
}

// -------------------------------------------------------------------------
// submit_read_one / submit_write_one — resolve_lba + acquire queue +
// issue SQE + bounded CQ poll.  Writes EntryCompletionStatus.
// -------------------------------------------------------------------------

// The arena's status array is not pre-cleared, so every path writes the
// whole record (including the dbg_* wait diagnostics).
TUTTI_DEVICE TUTTI_FORCEINLINE
void set_entry_status(EntryCompletionStatus* s,
                      std::uint32_t result,
                      std::uint32_t raw_cq_status,
                      const NvmWaitDiag* diag = nullptr) {
    if (!s) return;
    s->result = result;
    s->nvme_status_dword3 = raw_cq_status;
    s->dbg_site = diag ? diag->site : 0u;
    s->dbg_qidx = diag ? diag->qidx : 0u;
    s->dbg_a = diag ? diag->a : 0u;
    s->dbg_b = diag ? diag->b : 0u;
    s->dbg_c = diag ? diag->c : 0u;
    s->dbg_d = diag ? diag->d : 0u;
    s->dbg_e = diag ? diag->e : 0u;
    s->dbg_f = diag ? diag->f : 0u;
    s->dbg_g = diag ? diag->g : 0u;
    s->dbg_h = diag ? diag->h : 0u;
    s->dbg_i = diag ? diag->i : 0u;
    s->dbg_j = diag ? diag->j : 0u;
    s->dbg_k = diag ? diag->k : 0u;
    s->dbg_l = diag ? diag->l : 0u;
    s->dbg_m = diag ? diag->m : 0u;
    s->dbg_n = diag ? diag->n : 0u;
}

TUTTI_DEVICE TUTTI_FORCEINLINE
void submit_one_impl(const DeviceTargetHandle* h,
                     std::uint64_t              prp1,
                     std::uint64_t              prp2,
                     std::uint64_t              logical_off,
                     std::uint64_t              nbytes,
                     std::uint8_t               direction,
                     EntryCompletionStatus*     status,
                     std::uint32_t              cq_poll_budget,
                     std::uint32_t              inject_flag,
                     unsigned long long*        timing = nullptr)
{
    // Optional per-entry IO timing (TUTTI_IO_TIMING): timing[0] entry,
    // timing[1] command published, then poll_bounded fills [2] CQE observed
    // and [3] completion slot reclaimed.
    if (timing) timing[0] = TUTTI_GLOBALTIMER_NS();

#if defined(TUTTI_USE_COREX)
    // CoreX-only test seam (TUTTI_IO_TIMING=1, bit31 of inject_flag): record
    // per-entry stage timings into the dbg_* fields so the host can decompose
    // the submit kernel cost (resolve / issue / poll). Off in production.
    const bool rec_timing = (inject_flag & 0x80000000u) != 0u;
    const unsigned long long rec_t0 = rec_timing ? nvm_wait_clock() : 0ull;
#endif

    std::uint64_t starting_lba = 0;
    std::uint64_t n_blocks     = 0;
    if (!resolve_lba(h, logical_off, nbytes, &starting_lba, &n_blocks, inject_flag)) {
        set_entry_status(status, 1, 0);
        return;
    }
#if defined(TUTTI_USE_COREX)
    const unsigned long long rec_t1 = rec_timing ? nvm_wait_clock() : 0ull;
#endif

    const std::uint32_t qidx = QueueAcquireHelper::acquire_queue(h->num_d_qps);
    QueuePair* qp = &h->d_qps[qidx];
    NvmWaitDiag diag;
    diag.qidx = qidx;
    std::uint16_t cid = 0;
    const unsigned long long issue_start = nvm_wait_clock();
    if (!QueueAcquireHelper::issue_nvme_cmd(
            qp, prp1, prp2, n_blocks, starting_lba,
            direction, &cid, &diag)) {
        set_entry_status(status, 4, 0, &diag);  // queue wait expired
        return;
    }
    const unsigned long long issue_end = nvm_wait_clock();
#if defined(TUTTI_USE_COREX)
    const unsigned long long rec_t2 = issue_end;
#endif
    // Head as the poller first sees it. If the CQ head has already moved past
    // this entry's slot before the poll starts, the completion was retired
    // between SQE publication and polling (late-owner path).
    const std::uint32_t head_at_poll =
        qp->cq.head.load(cuda::memory_order_relaxed);
    if (timing) timing[1] = TUTTI_GLOBALTIMER_NS();

    std::uint32_t status_dword3 = 0;
    uint32_t loc = QueueAcquireHelper::poll_bounded(
        qp, cid, cq_poll_budget, &status_dword3,
        timing ? timing + 2 : nullptr, &diag);
    if (diag.site == 9u) {
        // Recovered from the retired ring: keep the late-owner timeline.
        diag.b = (std::uint32_t)((issue_end - issue_start) /
                                 ((std::uint64_t)1600000u));
        diag.n = head_at_poll;
    }
    if (loc == NVM_CQ_TIMEOUT) {
        const std::uint32_t result =
            (diag.site == NVM_WAIT_CQ_POLL) ? 2u : 4u;
        set_entry_status(status, result, 0, &diag);
        return;
    }
    if ((status_dword3 >> 17) != 0) {
        set_entry_status(status, 3, status_dword3);
        return;
    }
    if (inject_flag & 0x2u) {
        set_entry_status(status, 3, status_dword3 | (1u << 17));
        return;
    }
    set_entry_status(status, 0, status_dword3, diag.site ? &diag : nullptr);
#if defined(TUTTI_USE_COREX)
    if (rec_timing && status) {
        // Stage decomposition in microseconds (clock64 measured at 1.6 GHz):
        // a = resolve_lba, b = issue (get_cid + SQE + doorbell),
        // c = poll, d = total. dbg_* is free on the success path.
        const unsigned long long rec_t4 = nvm_wait_clock();
        status->dbg_a = (std::uint32_t)((rec_t1 - rec_t0) / 1600ull);
        status->dbg_b = (std::uint32_t)((rec_t2 - rec_t1) / 1600ull);
        status->dbg_c = (std::uint32_t)((rec_t4 - rec_t2) / 1600ull);
        status->dbg_d = (std::uint32_t)((rec_t4 - rec_t0) / 1600ull);
    }
#endif
}

// Public entry points: one implementation, two opcodes.
TUTTI_DEVICE TUTTI_FORCEINLINE
void submit_read_one(const DeviceTargetHandle* h,
                     std::uint64_t              prp1,
                     std::uint64_t              prp2,
                     std::uint64_t              logical_off,
                     std::uint64_t              nbytes,
                     EntryCompletionStatus*     status,
                     std::uint32_t              cq_poll_budget,
                     std::uint32_t              inject_flag,
                     unsigned long long*        timing = nullptr)
{
    submit_one_impl(h, prp1, prp2, logical_off, nbytes,
                    (std::uint8_t)NVM_IO_READ, status,
                    cq_poll_budget, inject_flag, timing);
}

TUTTI_DEVICE TUTTI_FORCEINLINE
void submit_write_one(const DeviceTargetHandle* h,
                      std::uint64_t              prp1,
                      std::uint64_t              prp2,
                      std::uint64_t              logical_off,
                      std::uint64_t              nbytes,
                      EntryCompletionStatus*     status,
                      std::uint32_t              cq_poll_budget,
                      std::uint32_t              inject_flag,
                      unsigned long long*        timing = nullptr)
{
    submit_one_impl(h, prp1, prp2, logical_off, nbytes,
                    (std::uint8_t)NVM_IO_WRITE, status,
                    cq_poll_budget, inject_flag, timing);
}

} // namespace tutti::data_paths::local_nvme

#endif // __CUDACC__
