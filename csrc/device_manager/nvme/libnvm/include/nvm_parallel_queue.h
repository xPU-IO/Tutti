#ifndef __NVM_PARALLEL_QUEUE_H_
#define __NVM_PARALLEL_QUEUE_H_

#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif


//#ifndef __CUDACC__
//#define __device__
//#define __host__
//#define __forceinline__ inline
//#endif

#include "host_util.h"
#include "nvm_types.h"
#include "nvm_util.h"
#include <cassert>
#include <cstdint>
#if defined(TUTTI_USE_COREX)
#include <tutti/gpu_vendor/corex_atomic.h>
#else
#include <cuda/atomic>
#endif
#define LOCKED   1
#define UNLOCKED 0

// ---------------------------------------------------------------------------
// Bounded waits (2026-12-10)
// ---------------------------------------------------------------------------
// Every wait in this GPU submission path used to be unbounded. A single lost
// CQE, a stale SQ ticket or a leaked CID then parked the fused submit kernel
// forever: the host saw cudaEventQuery() == cudaErrorNotReady for minutes, the
// GPU sat at ~50% spinning, and no further I/O reached the device (P4 direct
// read stall). The waits below expire after a per-thread clock budget and
// report a diagnostic instead of spinning forever. Normal (unjammed) runs
// never observe a difference beyond one clock read per wait.
enum : std::uint32_t {
    NVM_WAIT_OK = 0u,
    NVM_WAIT_SQ_TICKET = 1u,     // SQ slot ticket never caught up
    NVM_WAIT_SQ_TAIL = 2u,       // SQ tail could not advance (ring full)
    NVM_WAIT_CQ_POS_LOCK = 3u,   // CQ slot lock held elsewhere
    NVM_WAIT_CQ_HEAD_MARK = 4u,  // CQ head could not reclaim this slot
    NVM_WAIT_CQ_HEAD_ADVANCE = 5u,
    NVM_WAIT_CID = 6u,           // all 65536 command ids locked
    NVM_WAIT_CQ_POLL = 7u,       // bounded CQ poll never saw the completion
    NVM_WAIT_STALE = 8u,         // matched slot was already reclaimed
};

// Deadlines are a CoreX adaptation: CoreX has no ITS and __nanosleep is a
// no-op, so a per-lane wait that never expires parks the whole warp (see the
// P4 direct stall). On every other accelerator the original unbounded wait
// semantics are kept verbatim so their run logic is untouched.
//
// clock64() ticks. Measured on MR-V100 with a spin kernel (2026-12-10):
// 1e9 ticks = 0.625 s and 5e9 ticks = 3.126 s, i.e. 1.6 GHz -- the Clock-Mem
// value ixsmi reports. (An earlier note claimed ~800 MHz; that was wrong and
// made a budget-expiry stall look like an unexplained 3 s stall.)
// Long enough that a slow P2P read tail (measured p99 tens of ms, worst
// ~46 ms) is never mistaken for a lost completion.
#if defined(TUTTI_USE_COREX)
constexpr unsigned long long NVM_WAIT_BUDGET_TICKS = 5000000000ull;
constexpr unsigned long long NVM_CQ_POLL_BUDGET_TICKS = 5000000000ull;
// Orphan-completion grace: a written, phase-valid CQE that nobody has
// claimed for this long is retired by the head sweeper. Without this, one
// abandoned completion freezes the queue forever (measured: head frozen,
// head_mark=0, owner never claims even with a 60 s poll budget).
// Kept short (0.4e9 ticks = 0.25 s at the measured 1.6 GHz) because a
// premature retirement is harmless: the completion is published to the
// retired ring and its owner recovers the result from there (the poll loop
// consults that ring every 1024 iterations).
constexpr unsigned long long NVM_ORPHAN_GRACE_TICKS = 400000000ull;
#else
constexpr unsigned long long NVM_WAIT_BUDGET_TICKS = ~0ull;
constexpr unsigned long long NVM_CQ_POLL_BUDGET_TICKS = ~0ull;
#endif


struct NvmWaitDiag {
    std::uint32_t site = 0;  // NVM_WAIT_* that expired (0 = none)
    std::uint32_t qidx = 0;  // queue pair index
    std::uint32_t a = 0;     // ticket / cid / pos
    std::uint32_t b = 0;     // expected id / slot value
    std::uint32_t c = 0;     // observed value
    std::uint32_t d = 0;     // SQ head
    std::uint32_t e = 0;     // SQ tail
    std::uint32_t f = 0;     // CQ head / in_ticket
    std::uint32_t g = 0;     // command id this thread is waiting for
    std::uint32_t h = 0;     // head_mark at the blocking CQ head slot
    std::uint32_t i = 0;     // cq->head_lock (1 = a sweeper is mid-sweep)
    std::uint32_t j = 0;     // cq->tail (claims issued)
    std::uint32_t k = 0;     // ring scan: occurrences of this waiter's cid
    std::uint32_t l = 0;     // ring scan: first slot holding that cid
    std::uint32_t m = 0;     // ring scan: phase at that slot
    std::uint32_t n = 0;     // ring scan: occurrences of the head slot's cid

#if defined(TUTTI_USE_COREX)
    // -O0 codegen: an implicit/defaulted ctor is emitted as an out-of-line
    // call, and an un-inlined __device__ call lowers to PCSWAP SRF, which the
    // Iluvatar GPU rejects with XID 22. Force it inline so the zero-init
    // becomes plain stores inside the caller.  CoreX-only: other toolchains
    // keep the aggregate type that libnvm declares.
    __host__ __device__ __forceinline__ NvmWaitDiag() {}
#endif
};

__forceinline__ __device__ unsigned long long nvm_wait_clock() {
#if defined(__CUDA_ARCH__)
    return clock64();
#else
    return 0ull;
#endif
}

/*
 * Ring the queue doorbell.  Fence scope differs per vendor; `system_fence`
 * keeps each call site's original semantics:
 *   - MUSA/MACA: system-scope fence for the SQ, no fence for the CQ.
 *   - CoreX: no membar.sys and no inline PTX; a volatile store emits kop=1
 *     (L2 bypass), so a device-scope fence is enough for the controller to
 *     observe the SQE/CQ writes before the doorbell.
 *   - CUDA: relaxed MMIO store (the scope is encoded in the instruction).
 */
__forceinline__ __device__ void nvm_doorbell_store(volatile uint32_t* db,
                                                   uint32_t value,
                                                   bool system_fence) {
#if defined(TUTTI_USE_MACA)
    if (system_fence) __threadfence_system();
    *db = value;
#elif defined(TUTTI_USE_COREX)
    (void)system_fence;
    __threadfence();
    *db = value;
#else
    (void)system_fence;
    asm volatile ("st.mmio.relaxed.sys.global.u32 [%0], %1;" :: "l"(db),"r"(value) : "memory");
#endif
}

__forceinline__ __device__ uint64_t get_id(uint64_t x, uint64_t y) {
    //return (x >> y);
    return (x >> y) * 2;  // (x/2^y) *2
}



#if defined(TUTTI_USE_COREX)
// -O0 codegen: an un-inlined __device__ call lowers to PCSWAP SRF (XID 22).
__forceinline__ __device__
#else
inline __device__
#endif
bool get_cid(nvm_queue_t* sq, uint16_t* out_id) {
    // Bounded: a leaked CID makes every probe fail; report instead of spinning.
    const unsigned long long start = nvm_wait_clock();
    std::uint32_t probes = 0;
    for (;;) {
        std::uint16_t id = (std::uint16_t)(sq->cid_ticket.fetch_add(1, cuda::memory_order_relaxed) & 65535u);
        uint64_t old = sq->cid[id].val.fetch_or(LOCKED, cuda::memory_order_acquire);
        if (old != LOCKED) {
            *out_id = id;
            return true;
        }
        if (((++probes) & 0x3fffu) == 0u &&
            nvm_wait_clock() - start > NVM_WAIT_BUDGET_TICKS) {
            return false;
        }
    }
}

__forceinline__ __device__
void put_cid(nvm_queue_t* sq, uint16_t id) {
    sq->cid[id].val.store(UNLOCKED, cuda::memory_order_release);
}

__forceinline__ __device__
uint32_t move_tail(nvm_queue_t* q, uint32_t cur_tail) {
    uint32_t count = 0;




    bool pass = true;
    while (pass ) {
        //uint32_t count_copy = count;
        pass = (((cur_tail+count+1) & q->qs_minus_1) != (q->head.load(cuda::memory_order_relaxed) & q->qs_minus_1 ));
        if (pass) {
            pass = ((q->tail_mark[(cur_tail+count)&q->qs_minus_1].val.exchange(UNLOCKED, cuda::memory_order_relaxed)) == LOCKED);
            if (pass)
                count++;
        }

    }

    q->head_lock.fetch_add(1, cuda::memory_order_acq_rel);
    return (count);
}

__forceinline__ __device__
uint32_t move_head_cq(nvm_queue_t* q, uint32_t cur_head, nvm_queue_t* sq) {
    uint32_t count = 0;
    (void) sq;

    // A CQ slot is retired only when it carries a claim for THIS absolute
    // index and a completion written in this lap. The claim value is the
    // absolute index (0 = unclaimed) rather than a single LOCKED bit: a
    // plain bit survives the ring wrap, so a stale claim left in lap N-1
    // could retire the same ring position in lap N before its owner claimed,
    // leaving the owner's completion behind the head (observed as
    // IO_POLL_TIMEOUT cid<head and, later, an unclaimed head slot). Tagging
    // the claim makes a cross-lap mark unrecognizable and therefore inert.
    for (;;) {
        uint32_t abs = cur_head + count;
        uint32_t loc = abs & q->qs_minus_1;
        // Exact claim tags are consumed; a written but unclaimed completion is
        // retired only after a grace period (orphan reclamation). The grace
        // keeps the normal owner from losing a completion it is about to
        // claim, while still guaranteeing forward progress if the owner never
        // comes back.
        uint32_t signalled =
            q->head_mark[loc].val.load(cuda::memory_order_relaxed);
        uint32_t cpl = ((volatile nvm_cpl_t*)q->vaddr)[loc].dword[3];
        bool phase = (cpl & 0x00010000u) != 0u;
        bool expected = ((~(abs >> q->qs_log2)) & 1u) != 0u;
        if (signalled == abs + 1u) {
            if (q->head_mark[loc].val.exchange(UNLOCKED, cuda::memory_order_relaxed)
                    != abs + 1u) {
                break;  // raced with another writer; leave it claimed
            }
            if (phase != expected) {
                // Claimed but not written for this lap: put the claim back.
                q->head_mark[loc].val.store(abs + 1u, cuda::memory_order_relaxed);
                break;
            }
            count++;
            continue;
        }
        // Unclaimed (or a stale cross-lap tag): only a written completion may
        // eventually be reclaimed; an unwritten slot always stops the sweep.
        if (phase != expected) {
            break;
        }
#if defined(TUTTI_USE_COREX)
        {
            const uint32_t now = (uint32_t)nvm_wait_clock();
            // orphan_since == 0 means "grace timer not running". It must be
            // checked in addition to orphan_abs: both fields start at 0, so
            // for the very first completion of a queue (abs == 0, the usual
            // first slot of lap 0) the abs comparison alone is false, the
            // timer was never armed, and `now - 0 > grace` retired the
            // completion immediately. Measured on MR-V100: every queue's
            // first completion was retired as an orphan, its owner then had
            // to burn the full 5e9-tick poll budget (3.125 s at 1.6 GHz)
            // before recovering the result from the retired ring.
            if (q->orphan_abs != abs || q->orphan_since == 0) {
                q->orphan_abs = abs;
                q->orphan_since = (now != 0u) ? now : 1u;  // 0 = not armed
                break;
            }
            if ((uint32_t)(now - q->orphan_since) > (uint32_t)NVM_ORPHAN_GRACE_TICKS) {
                // Arbitrate the slot with a concurrent owner claim through the
                // tag word itself (no extra lock handoff): the sweeper CASes
                // any non-claim value to a lap-scoped RETIRED token, the owner
                // CASes any non-token value to abs+1. Exactly one wins, so a
                // claim can never end up behind the head. A lap-scoped token is
                // overwritten by the next lap's owner, so it never accumulates.
                const uint32_t claim = abs + 1u;
                const uint32_t retired_mark = claim | 0x80000000u;
                bool retired_ok = false;
                bool consumed = false;
                for (;;) {
                    uint32_t expected_tag =
                        q->head_mark[loc].val.load(cuda::memory_order_acquire);
                    if (expected_tag == claim) {
                        consumed = (q->head_mark[loc].val.exchange(
                                        UNLOCKED, cuda::memory_order_acq_rel) == claim);
                        break;
                    }
                    if (expected_tag == retired_mark) {
                        retired_ok = true;
                        break;
                    }
                    if (q->head_mark[loc].val.compare_exchange_strong(
                            expected_tag, retired_mark,
                            cuda::memory_order_acq_rel)) {
                        retired_ok = true;
                        break;
                    }
                }
                if (retired_ok) {
                    // Retire the orphan. Its command id is intentionally not
                    // freed (its owner may still race a put_cid); leaking one
                    // id per orphan is preferable to a wedged controller queue.
                    // Publish the completion into the retired ring first so a
                    // late owner can still recover its result.
                    if (q->retired) {
                        const uint32_t rh = (q->retired_head % NVM_RETIRED_RING) * 3u;
                        // Payload before the cid tag (see cq_recover_retired).
                        q->retired[rh + 1] = cpl;
                        q->retired[rh + 2] =
                            ((volatile nvm_cpl_t*)q->vaddr)[loc].dword[2];
                        __threadfence();
                        q->retired[rh + 0] = cpl & 0xffffu;
                        __threadfence();
                        q->retired_head = q->retired_head + 1u;
                    }
                    q->orphan_abs = 0;
                    q->orphan_since = 0;
                    q->orphan_retired = q->orphan_retired + 1u;
                    count++;
                    continue;
                }
                if (consumed) {
                    q->orphan_abs = 0;
                    q->orphan_since = 0;
                    count++;
                    continue;
                }
                break;
            }
        }
        break;
#else
        break;
#endif
    }
    if (count) {
        uint32_t loc_ = (cur_head + (count -1)) & q->qs_minus_1;
        uint32_t cpl_entry = ((volatile nvm_cpl_t*)q->vaddr)[loc_].dword[2];
        // SQHD is a 16-bit field but must be interpreted modulo the SQ size.
        // An unmasked value (garbage from a stale slot) used to make the walk
        // below never reach it -> infinite loop holding cq->head_lock, which
        // froze the whole CQ head. Masking plus the iteration guard makes the
        // walk terminate unconditionally.
        uint32_t new_sq_head =  (cpl_entry & 0x0000ffffu) & sq->qs_minus_1;
        uint32_t sq_move_count = 0;
        uint32_t cur_sq_head = sq->head.load(cuda::memory_order_relaxed);
        uint32_t loc = cur_sq_head & sq->qs_minus_1;
        // printf("+++new_sq_head: %llu\tcur_sq_head: %llu\tloc: %llu\tcpl_entry: %llx\n", (unsigned long long) new_sq_head, (unsigned long long) cur_sq_head, (unsigned long long) loc, (unsigned long long) cpl_entry);

        if (loc != new_sq_head) {
            while (loc != new_sq_head && sq_move_count < sq->qs) {
                sq->tickets[loc].val.fetch_add(1, cuda::memory_order_relaxed);
                loc = (loc + 1) & sq->qs_minus_1;
                sq_move_count++;
            }
            // Only advance when the whole walk reached the reported SQ head.
            // A truncated walk means the SQHD was not usable; leave the SQ
            // head alone instead of skipping a full ring of tickets.
            if (loc == new_sq_head && sq_move_count) {
                sq->head.fetch_add(sq_move_count, cuda::memory_order_acq_rel);
            }
        }
    }
    return (count);

}

__forceinline__ __device__
void clean_cids(nvm_queue_t* cq, nvm_queue_t* sq, uint32_t count) {
    for (size_t i  = 0; i < count; i++) {
        put_cid(sq, cq->clean_cid[i]);
    }
}

__forceinline__ __device__
uint32_t move_head_sq(nvm_queue_t* q, uint32_t cur_head) {
    uint32_t count = 0;
//    uint32_t cur_head = q->head.load(cuda::memory_order_acquire);

    bool pass = true;
    //uint32_t old_head;
    while (pass) {
//        count++;

        uint64_t loc = (cur_head + count)&q->qs_minus_1;
        pass = (q->head_mark[loc].val.exchange(UNLOCKED, cuda::memory_order_relaxed)) == LOCKED;
        if (pass) {
            //uint32_t old_cur_head = cur_head;
            //cur_head = q->head.fetch_add(1, cuda::memory_order_acq_rel);
            q->tickets[loc].val.fetch_add(1, cuda::memory_order_relaxed);

            //cur_head++;
            count++;


        }


    }
//    if (count)
//	q->head.fetch_add(count, cuda::memory_order_release);
    /* for (uint32_t i = 0; i < count; i++) */
    /*     q->tickets[(cur_head + i) & q->qs_minus_1].val.fetch_add(1, cuda::memory_order_release); */
    return (count);

}

typedef ulonglong4 copy_type;

__forceinline__ __device__
std::uint32_t sq_enqueue(nvm_queue_t* sq, nvm_cmd_t* cmd, NvmWaitDiag* diag = nullptr) {

    //uint32_t mask = __activemask();
    //uint32_t active_count = __popc(mask);
    //uint32_t leader = __ffs(mask) - 1;
    //uint32_t lane = lane_id();
    uint32_t ticket;
    ticket = sq->in_ticket.fetch_add(1, cuda::memory_order_relaxed);
    /* if (lane == leader) { */
    /*     ticket = sq->in_ticket.fetch_add(active_count, cuda::memory_order_acquire); */
    /* } */

    /* ticket = __shfl_sync(mask, ticket, leader); */
    /* ticket += __popc(mask & ((1 << lane) - 1)); */

    uint32_t pos = ticket & (sq->qs_minus_1);
    uint64_t id = get_id(ticket, sq->qs_log2);

    //uint64_t k = 0;
    const unsigned long long wait_start = nvm_wait_clock();
    unsigned int ns = 8;
    while ((sq->tickets[pos].val.load(cuda::memory_order_relaxed) != id) ) {
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
        __nanosleep(ns);
        if (ns < 256) {
            ns *= 2;
        }
#endif
        if (nvm_wait_clock() - wait_start > NVM_WAIT_BUDGET_TICKS) {
            if (diag) {
                diag->site = NVM_WAIT_SQ_TICKET;
                diag->a = ticket;
                diag->b = (std::uint32_t)id;
                diag->c = sq->tickets[pos].val.load(cuda::memory_order_relaxed);
                diag->d = sq->head.load(cuda::memory_order_relaxed);
                diag->e = sq->tail.load(cuda::memory_order_relaxed);
                diag->f = sq->in_ticket.load(cuda::memory_order_relaxed);
            }
            return NVM_WAIT_SQ_TICKET;
        }
    }

    // Acquire re-check: the first loop's relaxed load already matched; this
    // publishes the SQE writes. Bounded for the same reason as above.
    ns = 8;
    while ((sq->tickets[pos].val.load(cuda::memory_order_acquire) != id) ) {
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
        __nanosleep(ns);
        if (ns < 256) {
            ns *= 2;
        }
#endif
        if (nvm_wait_clock() - wait_start > NVM_WAIT_BUDGET_TICKS) {
            if (diag) {
                diag->site = NVM_WAIT_SQ_TICKET;
                diag->a = ticket;
                diag->b = (std::uint32_t)id;
                diag->c = sq->tickets[pos].val.load(cuda::memory_order_acquire);
                diag->d = sq->head.load(cuda::memory_order_relaxed);
                diag->e = sq->tail.load(cuda::memory_order_relaxed);
                diag->f = sq->in_ticket.load(cuda::memory_order_relaxed);
            }
            return NVM_WAIT_SQ_TICKET;
        }
    }

//    ulonglong4* queue_loc = ((ulonglong4*)(((nvm_cmd_t*)(sq->vaddr)) + pos));
//    ulonglong4* cmd_ = ((ulonglong4*)(cmd->dword));
//#pragma unroll
//    for (uint32_t i = 0; i < 64/sizeof(ulonglong4); i++) {
//        queue_loc[i] = cmd_[i];
//    }


/*     while (((pos+1) & sq->qs_minus_1) == (sq->head.load(cuda::memory_order_acquire) & (sq->qs_minus_1))) { */
/* #if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__)) */
/*         __nanosleep(100); */
/* #endif */
/*     } */

    copy_type* queue_loc = ((copy_type*)(((nvm_cmd_t*)(sq->vaddr)) + pos));
    copy_type* cmd_ = ((copy_type*)(cmd->dword));

    //printf("+++tid: %llu\tcid: %llu\tsq_loc: %llx\tpos: %llu\n", (unsigned long long) (threadIdx.x+blockIdx.x*blockDim.x), (unsigned long long) (cmd->dword[0] >> 16), (unsigned long long) queue_loc, (unsigned long long) pos);

    //printf("sq->loc: %p\n", queue_loc);
    //queue_loc[0] =   *((ulonglong4*) (cmd->dword+0));
    //queue_loc[1] =   *((ulonglong4*) (cmd->dword+8));
    //queue_loc->dword[0] = cmd->dword[0];
    //queue_loc->dword[1] = cmd->dword[1];
    //queue_loc->dword[6] = cmd->dword[6];
    //queue_loc->dword[7] = cmd->dword[7];

    //*((ulonglong4*) (queue_loc->dword+8)) =   *((ulonglong4*) (cmd->dword+8));
    //queue_loc->dword[8] = cmd->dword[8];
    //queue_loc->dword[9] = cmd->dword[9];
    //queue_loc->dword[10] = cmd->dword[10];
    //queue_loc->dword[11] = cmd->dword[11];
    //queue_loc->dword[12] = cmd->dword[12];

#pragma unroll
    for (uint32_t i = 0; i < 64/sizeof(copy_type); i++) {
        queue_loc[i] = cmd_[i];
    }
#if defined(TUTTI_USE_COREX)
    // The SQ doorbell is rung by whichever thread next sweeps the tail, so a
    // fence executed by that sweeper cannot order THIS thread's SQE stores.
    // Flush the SQE to device scope before publishing the reservation, or the
    // controller can fetch a stale SQE from the previous ring lap (observed:
    // orphan head CQE carrying the cid used one full lap earlier, while the
    // real command never completed). BaM CoreX does the same in the producer
    // (BAM_SQ_RESV_FENCE, default on).
    __threadfence();
#endif
    // printf("queue_loc is %lx\n", queue_loc);
    // for(k=0;k<16;k++ )
    // {
    //     printf ("sq %u\n",k);
    //     for(j=0;j<16;j++)
    //     {
    //         printf("dowrd %u is %u\t",j,((nvm_cmd_t*)sq->vaddr)[k].dword[j]);
    //         if(j>0 && j%8==0)
    //             printf ("\n");

    //     }
    //     printf ("\n");
    // }


    //uint32_t new_tail = pos;
    /*
    bool proceed = false;
    do {

        uint32_t cur_head = sq->head.load(cuda::memory_order_acquire) & (sq->qs_minus_1);

        uint32_t check = (cur_head - 1)  & (sq->qs_minus_1);
        //uint32_t cur_head_mod = cur_head & (sq->qs_minus_1);
        //uint32_t size = (cur_head > new_tail) ? (sq->qs - cur_head + new_tail) : (new_tail - cur_head);
        proceed = check != pos;
        printf("here pos: %llu\n", (unsigned long long) pos);
    } while(!proceed);
    */
    //sq->tickets[pos].val.store(id + 1, cuda::memory_order_release);
    sq->tail_mark[pos].val.store(LOCKED, cuda::memory_order_release);
    /*     while (((pos+1) & sq->qs_minus_1) == (sq->head.load(cuda::memory_order_acquire) & (sq->qs_minus_1))) { */
/* #if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__)) */
/*         __nanosleep(100); */
/* #endif */
/*     } */
    bool cont = true;
    const unsigned long long tail_start = nvm_wait_clock();
    ns = 8;
    cont = sq->tail_mark[pos].val.load(cuda::memory_order_relaxed) == LOCKED;
    while(cont) {
        bool new_cont = sq->tail_lock.load(cuda::memory_order_relaxed) == LOCKED;
        if (!new_cont) {
            new_cont = sq->tail_lock.fetch_or(LOCKED, cuda::memory_order_acquire) == LOCKED;
            if(!new_cont) {
                uint32_t cur_tail = sq->tail.load(cuda::memory_order_relaxed);

                uint32_t tail_move_count = move_tail(sq, cur_tail);
                // printf("tail_move_count is %u,cur_tail is %u\n",tail_move_count,cur_tail);
                if (tail_move_count) {
                    uint32_t new_tail = cur_tail + tail_move_count;
                    uint32_t new_db = (new_tail) & (sq->qs_minus_1);
                    nvm_doorbell_store(sq->db, new_db, true);
                    //sq->tail_copy.store(new_tail, cuda::memory_order_release);
//	            printf("wrote SQ_db: %llu\tcur_tail: %llu\tmove_count: %llu\tsq_tail: %llu\tsq_head: %llu\n", (unsigned long long) new_db, (unsigned long long) cur_tail, (unsigned long long) tail_move_count, (unsigned long long) (new_tail),  (unsigned long long)(sq->head.load(cuda::memory_order_acquire)));
                    sq->tail.store(new_tail, cuda::memory_order_release);
                    //cont = false;
                }
                sq->tail_lock.store(UNLOCKED, cuda::memory_order_release);
            }
        }
        cont = sq->tail_mark[pos].val.load(cuda::memory_order_relaxed) == LOCKED;
        if (cont) {
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
            __nanosleep(ns);
            if (ns < 256) {
                ns *= 2;
            }
#endif
            if (nvm_wait_clock() - tail_start > NVM_WAIT_BUDGET_TICKS) {
                if (diag) {
                    diag->site = NVM_WAIT_SQ_TAIL;
                    diag->a = pos;
                    diag->b = sq->tail_mark[pos].val.load(cuda::memory_order_relaxed);
                    diag->c = sq->tail.load(cuda::memory_order_relaxed);
                    diag->d = sq->head.load(cuda::memory_order_relaxed);
                    diag->e = sq->tickets[pos].val.load(cuda::memory_order_relaxed);
                }
                // The SQE is in the ring and marked; a later move_tail may
                // still publish it. Report now instead of parking the kernel.
                return NVM_WAIT_SQ_TAIL;
            }
        }

    }



    sq->tickets[pos].val.fetch_add(1, cuda::memory_order_acq_rel);
    return NVM_WAIT_OK;

}

__forceinline__ __device__
void sq_dequeue(nvm_queue_t* sq, uint16_t pos) {

    sq->head_mark[pos].val.store(LOCKED, cuda::memory_order_relaxed);
    bool cont = true;
    unsigned int ns = 8;
    cont = sq->head_mark[pos].val.load(cuda::memory_order_relaxed) == LOCKED;
    while (cont) {
            bool new_cont = sq->head_lock.exchange(LOCKED, cuda::memory_order_acquire) == LOCKED;
            if (!new_cont){
                uint32_t cur_head = sq->head.load(cuda::memory_order_relaxed);;

                uint32_t head_move_count = move_head_sq(sq, cur_head);
                //(void) head_move_count;
                if (head_move_count) {
                    sq->head.store(cur_head + head_move_count, cuda::memory_order_relaxed);
                    //for (uint16_t i = 0; i < head_move_count; i++)
                    //   sq->tickets[(cur_head+i) & sq->qs_minus_1].val.fetch_add(1, cuda::memory_order_release);
                    //cont = false;
  //              printf("sq cur_head: %llu\thead_move_count: %llu\tnew_head: %llu\n", (unsigned long long) cur_head, (unsigned long long) head_move_count, (unsigned long long) (cur_head+head_move_count));

                }

                /* if (head_move_count) { */
                /*     uint32_t new_head = cur_head + head_move_count; */
                /*     //printf("sq new_head: %llu\n", (unsigned long long) new_head); */
                /*     sq->head.store(new_head, cuda::memory_order_release); */
                /* } */
                sq->head_lock.store(UNLOCKED, cuda::memory_order_release);
            }
            cont = sq->head_mark[pos].val.load(cuda::memory_order_relaxed) == LOCKED;
            if (cont) {
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
                __nanosleep(ns);
                if (ns < 256) {
                    ns *= 2;
                }
#endif

            }
    }



}

__forceinline__ __device__
uint32_t cq_poll(nvm_queue_t* cq, uint16_t search_cid, uint32_t* loc_ = NULL, uint32_t* cq_head = NULL) {
    // uint64_t j = 0,k=0;
    unsigned int ns = 8;
    //uint64_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    //printf("---tid: %llu\tcid: %llu\tcq_start: %llx\n", (unsigned long long) (threadIdx.x+blockIdx.x*blockDim.x), (unsigned long long) (search_cid), (uint64_t) cq->vaddr);

    while (true) {
        uint32_t head = cq->head.load(cuda::memory_order_relaxed);
        for (size_t i = 0; i < cq->qs_minus_1; i++) {
            uint32_t cur_head = head + i;
            bool search_phase = ((~(cur_head >> cq->qs_log2)) & 0x01);
            uint32_t loc = cur_head & (cq->qs_minus_1);
            uint32_t cpl_entry = ((nvm_cpl_t*)cq->vaddr)[loc].dword[3];
            // for(k=0;k<16;k++ )
            // {
            //     printf("dowrd0 is %u\t dowrd1 is %u\t dowrd2 is %u\t dowrd3 is %u\t",((nvm_cpl_t*)cq->vaddr)[k].dword[0],((nvm_cpl_t*)cq->vaddr)[k].dword[1],((nvm_cpl_t*)cq->vaddr)[k].dword[2],((nvm_cpl_t*)cq->vaddr)[k].dword[3]);
            //     printf ("\n");
            // }
            uint32_t cid = (cpl_entry & 0x0000ffff);
            bool phase = (cpl_entry & 0x00010000) >> 16;
//             if (j % 10000000 == 0)

                // printf("qs_log2: %llu\thead: %llu\tcur_head: %llu\tsearch_cid: %llu\tsearch_phase: %llu\tcq->loc: %p\tcq->qs: %llu\ti: %llu\tj: %llu\tcid: %llu\tphase:%llu\tmark: %llu\tcpl_entry is %llu\n",
                //         (unsigned long long) cq->qs_log2,
                //         (unsigned long long)head, (unsigned long long) cur_head, (unsigned long long) search_cid, (unsigned long long) search_phase, ((volatile nvm_cpl_t*)cq->vaddr)+loc,
                //         (unsigned long long) cq->qs, (unsigned long long) i, (unsigned long long) j, (unsigned long long) cid, (unsigned long long) phase,
                //         (unsigned long long) cq->head_mark[loc].val.load(cuda::memory_order_acquire),cpl_entry);

//            if ((cid == search_cid) && (phase == search_phase) && (cq->head_mark[loc].load(cuda::memory_order_acquire) == UNLOCKED)){
            // fail reason see 4.2.3.1 in NVM Express Base Specification
            if ((cid == search_cid) && (phase == search_phase)){

                 if ((cpl_entry >> 17) != 0) {
                    printf("NVM Error: %llx\tcid: %llu\n", (unsigned long long) (cpl_entry >> 17), (unsigned long long) search_cid);
                    assert(false);
                 }

                // *cq_head = head;
                // *loc_ = cur_head;
                return loc;
            }
            if (phase != search_phase)
                break;
            //__nanosleep(1000);
        }
        // j++;
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
         __nanosleep(ns);
         if (ns < 256) {
             ns *= 2;
         }
#endif
#if defined(TUTTI_USE_MACA)
        __threadfence_system();
#endif
    }
}

/*
 * Bounded CQ poll: like cq_poll but returns NVM_CQ_TIMEOUT when the
 * poll budget (max_polls iterations) is exhausted without finding the
 * completion. This prevents the GPU kernel from spinning forever on a
 * dead controller / lost completion.
 *
 * Returns the CQ slot index on success, or NVM_CQ_TIMEOUT on timeout.
 * The caller must check for NVM_CQ_TIMEOUT and record a per-entry
 * failure instead of assuming success.
 */
#define NVM_CQ_TIMEOUT 0xFFFFFFFFu

// Recover a completion that the head sweeper retired as an orphan before its
// owner got to poll it. Returns true and the raw CQE dword3 on a hit.
__forceinline__ __device__
bool cq_recover_retired(nvm_queue_t* cq, uint16_t search_cid, uint32_t* status) {
#if defined(TUTTI_USE_COREX)
    if (!cq->retired) return false;
    const uint32_t n = cq->retired_head;
    const uint32_t start = (n > NVM_RETIRED_RING) ? (n - NVM_RETIRED_RING) : 0u;
    for (uint32_t i = start; i != n; ++i) {
        const uint32_t rh = (i % NVM_RETIRED_RING) * 3u;
        if (cq->retired[rh] == search_cid) {
            // The writer publishes the cid after the payload; order this load
            // after the tag load so the status read cannot be the slot's
            // previous occupant.
            __threadfence();
            if (status) *status = cq->retired[rh + 1u];
            return true;
        }
    }
#else
    (void)cq; (void)search_cid; (void)status;
#endif
    return false;
}

__forceinline__ __device__
uint32_t cq_poll_bounded(nvm_queue_t* cq, uint16_t search_cid,
                          uint32_t max_polls, uint32_t* abs_out = nullptr,
                          uint32_t* retired_status = nullptr)
{
    unsigned int ns = 8;
    uint32_t polls = 0;
    // Deadlines: the clock is authoritative; max_polls is only a hard cap so
    // a platform without clock64() still terminates. (10M iterations is tens
    // of ms on CoreX because __nanosleep is a no-op.)
    const unsigned long long start = nvm_wait_clock();
    // Caller budget is authoritative on every platform (the contract test
    // uses budget=1 to force a timeout). CoreX additionally caps the wall
    // clock so a pathological ring cannot park the lane even if the caller
    // passed a huge iteration budget.
    const uint32_t hard_cap = max_polls;

    while (polls < hard_cap) {
        uint32_t head = cq->head.load(cuda::memory_order_acquire);
        for (size_t i = 0; i < cq->qs_minus_1; i++) {
            uint32_t cur_head = head + i;
            bool search_phase = ((~(cur_head >> cq->qs_log2)) & 0x01);
            uint32_t loc = cur_head & (cq->qs_minus_1);
            uint32_t cpl_entry = ((volatile nvm_cpl_t*)cq->vaddr)[loc].dword[3];
            uint32_t cid = (cpl_entry & 0x0000ffff);
            bool phase = (cpl_entry & 0x00010000) >> 16;
            if ((cid == search_cid) && (phase == search_phase)){
                // The scan is based on the head sampled at the top of this
                // iteration. If the head has advanced past cur_head since
                // then, that slot is already reclaimed (its cid was freed and
                // reused), so this match is stale. Re-scan from the new head
                // instead of claiming a slot behind it.
                uint32_t head_now = cq->head.load(cuda::memory_order_acquire);
                if ((std::int32_t)(cur_head - head_now) < 0) {
                    break;
                }
                if (abs_out) *abs_out = cur_head;
                return loc;
            }
            if (phase != search_phase)
                break;
        }
        ++polls;
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
         __nanosleep(ns);
         if (ns < 256) {
             ns *= 2;
         }
#endif
#if defined(TUTTI_USE_MACA)
        __threadfence_system();
#endif
        if ((polls & 0x3ffu) == 0u) {
            // Consult the retired ring while still polling. A completion can
            // be retired by the head sweeper before its owner claims it (the
            // owner may be delayed by intra-warp lockstep: one slow lane
            // serializes the others). Waiting for the full poll budget before
            // looking at the ring turned that into a silent 3.125 s stall;
            // checking here bounds recovery to ~1024 poll iterations.
            if (cq_recover_retired(cq, search_cid, retired_status)) {
                if (abs_out) *abs_out = 0xfffffffeu;
                return 0u;
            }
            if (nvm_wait_clock() - start > NVM_CQ_POLL_BUDGET_TICKS) {
                break;
            }
        }
    }
    if (cq_recover_retired(cq, search_cid, retired_status)) {
        if (abs_out) *abs_out = 0xfffffffeu;
        return 0u;  // recovered from the retired ring; no slot to claim
    }
#if defined(TUTTI_USE_COREX)
    // The head may advance independently (another thread holds head_lock) and
    // retire our completion as an orphan just after our poll budget expired.
    // Give the sweeper two grace periods so that completion is recovered
    // instead of failing the request.
    {
        const unsigned long long rstart = nvm_wait_clock();
        while (nvm_wait_clock() - rstart < 2ull * NVM_ORPHAN_GRACE_TICKS) {
            if (cq_recover_retired(cq, search_cid, retired_status)) {
                if (abs_out) *abs_out = 0xfffffffeu;
                return 0u;
            }
        }
    }
#endif
    return NVM_CQ_TIMEOUT;
}

__forceinline__ __device__
std::uint32_t cq_dequeue(nvm_queue_t* cq, uint16_t pos, nvm_queue_t* sq,
                         NvmWaitDiag* diag = nullptr,
                         std::uint32_t claim_abs = 0xffffffffu) {
    cq->tail.fetch_add(1, cuda::memory_order_acq_rel);

    const unsigned long long start = nvm_wait_clock();
    unsigned int ns = 8;
    while ((cq->pos_locks[pos].val.load(cuda::memory_order_relaxed) != 0) ) {
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
        __nanosleep(ns);
        if (ns < 256) {
            ns *= 2;
        }
#endif
        if (nvm_wait_clock() - start > NVM_WAIT_BUDGET_TICKS) {
            if (diag) {
                diag->site = NVM_WAIT_CQ_POS_LOCK;
                diag->a = pos;
                diag->b = cq->pos_locks[pos].val.load(cuda::memory_order_relaxed);
                diag->c = cq->head.load(cuda::memory_order_relaxed);
                diag->d = cq->tail.load(cuda::memory_order_relaxed);
            }
            return NVM_WAIT_CQ_POS_LOCK;
        }
    }

    ns = 8;
    while ((cq->pos_locks[pos].val.fetch_or(1, cuda::memory_order_acquire) != 0) ) {
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
        __nanosleep(ns);
        if (ns < 256) {
            ns *= 2;
        }
#endif
        if (nvm_wait_clock() - start > NVM_WAIT_BUDGET_TICKS) {
            if (diag) {
                diag->site = NVM_WAIT_CQ_POS_LOCK;
                diag->a = pos;
                diag->b = cq->pos_locks[pos].val.load(cuda::memory_order_relaxed);
                diag->c = cq->head.load(cuda::memory_order_relaxed);
                diag->d = cq->tail.load(cuda::memory_order_relaxed);
            }
            return NVM_WAIT_CQ_POS_LOCK;
        }
    }

    // Claim tag: the absolute index this claim is for (+1 so 0 stays "none").
    // The sweep only retires a slot whose tag equals the absolute index it is
    // retiring, so a claim can never leak across the ring wrap.
    const uint32_t my_mark =
        (claim_abs == 0xffffffffu) ? LOCKED : (claim_abs + 1u);

    // Arbitrate the slot with the orphan sweeper through the tag word itself,
    // without adding another lock handoff (the pool kernel runs 32 lanes in one
    // warp and a cross-lane lock handoff can park the warp on CoreX):
    //   owner:   CAS any non-token value -> claim_abs+1
    //   sweeper: CAS any non-claim value -> (claim_abs+1) | 0x80000000
    // Exactly one side wins. If the sweeper won, a later claim sees the RETIRED
    // token -> STALE -> re-poll -> the result is recovered from the retired
    // ring. The token is lap-scoped: the next lap's owner CASes over it.
    if (claim_abs != 0xffffffffu) {
        const uint32_t claim = claim_abs + 1u;
        const uint32_t retired_mark = claim | 0x80000000u;
        for (;;) {
            const uint32_t head_now = cq->head.load(cuda::memory_order_acquire);
            if ((std::int32_t)(claim_abs - head_now) < 0) {
                cq->pos_locks[pos].val.store(0, cuda::memory_order_release);
                if (diag) diag->site = 0u;
                return NVM_WAIT_STALE;
            }
            uint32_t expected =
                cq->head_mark[pos].val.load(cuda::memory_order_acquire);
            if (expected == retired_mark) {
                cq->pos_locks[pos].val.store(0, cuda::memory_order_release);
                if (diag) diag->site = 0u;
                return NVM_WAIT_STALE;
            }
            if (expected == claim) break;  // already claimed (retry path)
            if (cq->head_mark[pos].val.compare_exchange_strong(
                    expected, claim, cuda::memory_order_acq_rel)) {
                break;
            }
        }
    } else {
        // Legacy caller without a generation tag (kept for compatibility).
        cq->head_mark[pos].val.store(LOCKED, cuda::memory_order_release);
    }

    bool cont = true;
    ns = 8;
    cont = cq->head_mark[pos].val.load(cuda::memory_order_relaxed) == my_mark;
    while (cont) {
            bool new_cont = cq->head_lock.fetch_or(LOCKED, cuda::memory_order_acquire) == LOCKED;
            if (!new_cont) {
                uint32_t cur_head = cq->head.load(cuda::memory_order_relaxed);;
                uint32_t head_move_count = move_head_cq(cq, cur_head, sq);

                if (head_move_count) {
                    uint32_t new_head = cur_head + head_move_count;

                    uint32_t new_db = (new_head) & (cq->qs_minus_1);
                    nvm_doorbell_store(cq->db, new_db, false);
                    cq->head.store(new_head, cuda::memory_order_release);
                }
                cq->head_lock.store(UNLOCKED, cuda::memory_order_release);
            }
            cont = cq->head_mark[pos].val.load(cuda::memory_order_relaxed) == my_mark;
            if (cont) {
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
                __nanosleep(ns);
                if (ns < 256) {
                    ns *= 2;
                }
#endif
                if (nvm_wait_clock() - start > NVM_WAIT_BUDGET_TICKS) {
                    if (diag) {
                        diag->site = NVM_WAIT_CQ_HEAD_MARK;
                        diag->a = pos;
                        diag->b = cq->head_mark[pos].val.load(cuda::memory_order_relaxed);
                        // Sample the head once and report the raw CQE plus the
                        // claim/lock state at that exact position. Head slot:
                        //   h==0, phase ok     -> completion written but not claimed
                        //   h==1, i==0/1      -> claimed; sweep starved or held
                        const uint32_t head_now =
                            cq->head.load(cuda::memory_order_acquire);
                        const uint32_t hloc = head_now & cq->qs_minus_1;
                        const volatile nvm_cpl_t* hv =
                            (const volatile nvm_cpl_t*)cq->vaddr;
                        diag->c = head_now;
                        diag->d = hv[hloc].dword[3];
                        diag->e = hv[hloc].dword[2];
                        diag->f = (~(head_now >> cq->qs_log2)) & 1u;
                        diag->h = cq->head_mark[hloc].val.load(cuda::memory_order_relaxed);
                        diag->i = cq->head_lock.load(cuda::memory_order_relaxed);
                        diag->j = cq->tail.load(cuda::memory_order_relaxed);
                        // Ring scan (timeout path only). Answers two questions
                        // at once:
                        //   k>0  : this command's completion marker exists in
                        //          the ring (then a phase/lap mismatch is why
                        //          the poll missed it);
                        //   k==0 : the controller never wrote it (never
                        //          executed / lost) -- or it was overwritten;
                        //   n>1  : the head slot's cid appears more than once
                        //          => the same command was completed twice
                        //          (double submission / CID reuse).
                        // 0xffffffff means "not measured" (cid 0 is the empty
                        // slot pattern and would be meaningless).
                        const std::uint32_t nslots = cq->qs_minus_1 + 1u;
                        const std::uint32_t my_cid = diag->g;
                        const std::uint32_t head_cid = diag->d & 0xffffu;
                        std::uint32_t hits = 0, first_loc = 0xffffffffu;
                        std::uint32_t first_phase = 0xffffffffu, head_hits = 0;
                        for (std::uint32_t s = 0; s < nslots; ++s) {
                            const std::uint32_t cpl = hv[s].dword[3];
                            const std::uint32_t c = cpl & 0xffffu;
                            if (my_cid != 0u && c == my_cid) {
                                if (hits == 0u) {
                                    first_loc = s;
                                    first_phase = (cpl >> 16) & 1u;
                                }
                                hits++;
                            }
                            if (head_cid != 0u && c == head_cid) head_hits++;
                        }
                        diag->k = (my_cid == 0u) ? 0xffffffffu : hits;
                        diag->l = first_loc;
                        diag->m = first_phase;
                        diag->n = (head_cid == 0u) ? 0xffffffffu : head_hits;
                    }
                    cq->pos_locks[pos].val.store(0, cuda::memory_order_release);
                    return NVM_WAIT_CQ_HEAD_MARK;
                }
            }
    }

    // Wait until the CQ head has moved past position 0. With the packed
    // completion scheme a head of zero means no slot has been reclaimed yet,
    // so the caller's ring bookkeeping is not consistent. Bounded.
    ns = 8;
    while (cq->head.load(cuda::memory_order_relaxed) == 0) {
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
        __nanosleep(ns);
        if (ns < 256) {
            ns *= 2;
        }
#endif
        if (nvm_wait_clock() - start > NVM_WAIT_BUDGET_TICKS) {
            if (diag) {
                diag->site = NVM_WAIT_CQ_HEAD_ADVANCE;
                diag->a = pos;
                diag->c = cq->head.load(cuda::memory_order_relaxed);
                diag->d = cq->head_lock.load(cuda::memory_order_relaxed);
            }
            cq->pos_locks[pos].val.store(0, cuda::memory_order_release);
            return NVM_WAIT_CQ_HEAD_ADVANCE;
        }
    }

    cq->pos_locks[pos].val.store(0, cuda::memory_order_release);
    return NVM_WAIT_OK;
}

//#ifndef __CUDACC__
//#undef __device__
//#undef __host__
//#undef __forceinline__
//#endif

#endif // __NVM_PARALLEL_QUEUE_H_
