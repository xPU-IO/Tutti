#pragma once

// tutti/gpu_vendor/corex_atomic.h
//
// Minimal cuda::atomic replacement for the Iluvatar CoreX profile.
//
// Why this file exists:
//   1. CoreX 4.4.5.1 ships libcu++'s <cuda/atomic>, whose
//      cuda/std/detail/__atomic hard-errors on ivcore11:
//        "CUDA atomics are only supported for sm_60 and up."
//   2. The same <cuda/std> headers redefine __host__/__device__ and conflict
//      with CoreX's crt/host_defines.h.
//   3. Tutti's libnvm queue code only needs a small subset:
//        load / store / fetch_add / fetch_or / exchange, uint32_t (and a
//        host-only uint64_t counter).
//
// Semantics:
//   - The value is volatile, so CoreX emits kop=1 (L2 bypass) stores/loads.
//     This is required because relaxed atomics compiled through the normal
//     path can live in per-SM L1 and are not visible to peer SMs / NVMe.
//   - acquire/release/acq_rel add a device-scope __threadfence().  The
//     system-scope fence is not emitted here: CoreX's LLVM cannot select
//     %llvm.nvvm.membar.sys (see archive issue 03).  The NVMe doorbell path
//     uses a volatile store plus __threadfence() and is verified separately
//     by Gate 0.
//
// This is intentionally not a general-purpose libcu++ replacement.

#include <cstdint>
#include <cuda_runtime.h>

#include <tutti/gpu_vendor/corex_atomic_intrinsics.h>

namespace cuda {

enum memory_order {
    memory_order_relaxed = 0,
    memory_order_consume = 1,
    memory_order_acquire = 2,
    memory_order_release = 3,
    memory_order_acq_rel = 4,
    memory_order_seq_cst = 5
};

enum thread_scope {
    thread_scope_thread = 0,
    thread_scope_block = 1,
    thread_scope_device = 2,
    thread_scope_system = 3
};

__host__ __device__ __forceinline__ void corex_atomic_fence() {
#if defined(__CUDA_ARCH__)
    __threadfence();
#endif
}

template <typename T, thread_scope Scope>
class atomic {
    volatile T value_;

    __host__ __device__ __forceinline__ static bool needs_fence(memory_order o) {
        return o != memory_order_relaxed;
    }

public:
    __host__ __device__ __forceinline__ atomic() : value_(T(0)) {}
    __host__ __device__ __forceinline__ atomic(T v) : value_(v) {}

    __host__ __device__ __forceinline__ T load(memory_order o = memory_order_seq_cst) const {
        T v = value_;
        if (needs_fence(o)) corex_atomic_fence();
        return v;
    }

    __host__ __device__ __forceinline__ void store(T v, memory_order o = memory_order_seq_cst) {
        if (needs_fence(o)) corex_atomic_fence();
        value_ = v;
    }

    __host__ __device__ __forceinline__ T exchange(T v, memory_order o = memory_order_seq_cst) {
#if defined(__CUDA_ARCH__)
        // 2026-12-13: generic atomics at -O0 lower to PCSWAP SRF (XID 22);
        // the __device__ overloads emit ATOM.* at -O0.
        T old = tutti_atomic_xchg(const_cast<T*>(&value_), v);
#else
        T old = value_; value_ = v;
#endif
        if (needs_fence(o)) corex_atomic_fence();
        return old;
    }

    __host__ __device__ __forceinline__ T fetch_add(T v, memory_order o = memory_order_seq_cst) {
#if defined(__CUDA_ARCH__)
        T old = tutti_atomic_add(const_cast<T*>(&value_), v);
#else
        T old = value_; value_ = T(old + v);
#endif
        if (needs_fence(o)) corex_atomic_fence();
        return old;
    }

    __host__ __device__ __forceinline__ T fetch_or(T v, memory_order o = memory_order_seq_cst) {
#if defined(__CUDA_ARCH__)
        T old = tutti_atomic_or(const_cast<T*>(&value_), v);
#else
        T old = value_; value_ = T(old | v);
#endif
        if (needs_fence(o)) corex_atomic_fence();
        return old;
    }

    // Same contract as libcu++ cuda::atomic: on success `expected` is left
    // untouched; on failure it receives the observed value.
    __host__ __device__ __forceinline__ bool compare_exchange_strong(
        T& expected, T desired, memory_order o = memory_order_seq_cst) {
#if defined(__CUDA_ARCH__)
        T old = tutti_atomic_cas(const_cast<T*>(&value_), expected, desired);
#else
        T old = value_;
        if (old == expected) value_ = desired;
#endif
        if (needs_fence(o)) corex_atomic_fence();
        if (old == expected) return true;
        expected = old;
        return false;
    }

    __host__ __device__ __forceinline__ bool compare_exchange_weak(
        T& expected, T desired, memory_order o = memory_order_seq_cst) {
        return compare_exchange_strong(expected, desired, o);
    }

    __host__ __device__ __forceinline__ operator T() const { return value_; }
    __host__ __device__ __forceinline__ T operator=(T v) { value_ = v; return v; }

    __host__ __device__ __forceinline__ T operator++() {
        return fetch_add(T(1), memory_order_seq_cst) + T(1);
    }
    __host__ __device__ __forceinline__ T operator++(int) {
        return fetch_add(T(1), memory_order_seq_cst);
    }
    __host__ __device__ __forceinline__ T operator--() {
        return fetch_add(T(-1), memory_order_seq_cst) - T(1);
    }
    __host__ __device__ __forceinline__ T operator--(int) {
        return fetch_add(T(-1), memory_order_seq_cst);
    }
};

} // namespace cuda
