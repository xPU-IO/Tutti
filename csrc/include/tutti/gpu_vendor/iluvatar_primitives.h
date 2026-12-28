#pragma once

// tutti/gpu_vendor/iluvatar_primitives.h -- CoreX kernel primitives
//
// CoreX ivcore11 accepts the CUDA keywords directly (__device__, __global__,
// threadIdx, blockIdx, atomicAdd, __syncthreads, __shfl_sync, ...), so this
// macro layer is a passthrough with two documented semantic gaps:
//
//   TUTTI_THREADFENCE_SYSTEM
//     The system-scope intrinsic cannot be selected by CoreX llc
//     (%llvm.nvvm.membar.sys).  It maps to the device-scope __threadfence().
//     The NVMe doorbell path pairs it with a volatile (kop=1) store; Gate 0
//     verifies that the controller actually observes SQE + doorbell.
//
//   TUTTI_GLOBALTIMER_NS()
//     The CUDA %globaltimer PTX does not exist on ivcore11; fall back to
//     clock64() (per-SM, only used by optional TUTTI_IO_TIMING).
//
// Warp notes (measured on MR-V100, warpSize=64):
//   - __ballot_sync/__activemask return 32-bit masks and only represent the
//     low 32 lanes; the data path does not use ballot (archive 05).
//   - __shfl_sync segments by width and ignores the mask argument; width=32
//     sub-group semantics are correct.
//
// Evidence: 50-Archive/20261202-tutti-corex-port/04-semantic-litmus
// (probe matrix, SASS, and the CUDA-expectation negative run).

// ---------------------------------------------------------------------------
// Function attributes / built-in variables -- accepted by ivcore as-is
// ---------------------------------------------------------------------------
#define TUTTI_DEVICE              __device__
#define TUTTI_HOST                __host__
#define TUTTI_GLOBAL              __global__
#define TUTTI_FORCEINLINE         __forceinline__
#define TUTTI_SHARED              __shared__
#define TUTTI_THREAD_IDX_X        threadIdx.x
#define TUTTI_BLOCK_IDX_X         blockIdx.x
#define TUTTI_BLOCK_DIM_X         blockDim.x

// ---------------------------------------------------------------------------
// Fences -- system scope is unavailable (see header comment)
// ---------------------------------------------------------------------------
#define TUTTI_THREADFENCE_SYSTEM  __threadfence()
#define TUTTI_THREADFENCE         __threadfence()
#define TUTTI_SYNC_THREADS        __syncthreads()

// ---------------------------------------------------------------------------
// Atomics -- device scope, accepted by ivcore as-is
// ---------------------------------------------------------------------------
#include <tutti/gpu_vendor/corex_atomic_intrinsics.h>

// 2026-12-13: generic atomics at -O0 lower to PCSWAP SRF (XID 22);
// the NVVM intrinsics emit native ATOM.* at -O0 as well.
#define TUTTI_ATOMIC_ADD(ptr,v)   tutti_atomic_add((ptr),(v))
#define TUTTI_ATOMIC_CAS(ptr,exp,des) tutti_atomic_cas((ptr),(exp),(des))
#define TUTTI_ATOMIC_EXCH(ptr,v)  tutti_atomic_xchg((ptr),(v))
#define TUTTI_ATOMIC_SUB(ptr,v)   tutti_atomic_sub((ptr),(v))

// ---------------------------------------------------------------------------
// Warp intrinsics -- low-32-lane semantics only (see header comment)
// ---------------------------------------------------------------------------
#define TUTTI_SHFL_SYNC(mask,val,src,lane) __shfl_sync((mask),(val),(src),(lane))
#define TUTTI_BALLOT_SYNC(mask,pred)       __ballot_sync((mask),(pred))

// ---------------------------------------------------------------------------
// Misc
// ---------------------------------------------------------------------------
#define TUTTI_NANOSLEEP(ns)       __nanosleep((ns))
#define TUTTI_CLOCK              clock()
#define TUTTI_CLOCK64            clock64()

__device__ __forceinline__ unsigned long long tutti_corex_globaltimer_ns_() {
#if defined(__CUDA_ARCH__)
    return clock64();
#else
    return 0ull;
#endif
}
#define TUTTI_GLOBALTIMER_NS()   tutti_corex_globaltimer_ns_()
