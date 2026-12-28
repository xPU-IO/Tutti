#pragma once

// tutti/gpu_vendor/iluvatar.h -- Iluvatar CoreX profile (ivcore11)
//
// CoreX's SDK is CUDA-source compatible (`clang++ -x ivcore`, CUDA 10.2 API
// level), so this header does not rename any entry point.  It exists to hold
// the three platform workarounds in one place, mirroring the role of
// musa.h / maca.h for their vendors:
//
//   1. libcu++ <cuda/atomic> hard-errors on ivcore11 ("CUDA atomics are only
//      supported for sm_60 and up"), so Tutti uses its own shim
//      <tutti/gpu_vendor/corex_atomic.h>.
//   2. __threadfence_system() crashes the LLVM backend:
//        LLVM ERROR: Cannot select: intrinsic %llvm.nvvm.membar.sys
//      The replacement is a device-scope fence.  Tutti's NVMe doorbell path
//      additionally uses a volatile (kop=1) store; Gate 0 verifies the
//      resulting GPU -> NVMe visibility.
//   3. __nanosleep() is not declared by the ivcore headers.  A no-op only
//      changes backoff pacing, not correctness.
//
// Evidence: 50-Archive/20261202-tutti-corex-port/04-semantic-litmus
// (16 litmus probes + SASS of volatile/fence stores).

#include <cuda.h>
#include <cuda_runtime.h>
#include <tutti/gpu_vendor/corex_atomic.h>

__device__ __forceinline__ void tutti_corex_threadfence_system() {
#if defined(__CUDA_ARCH__)
    __threadfence();
#endif
}
#define __threadfence_system() tutti_corex_threadfence_system()

#ifndef __nanosleep
#define __nanosleep(ns) ((void)(ns))
#endif
