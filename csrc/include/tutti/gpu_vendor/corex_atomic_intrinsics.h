#pragma once

// corex_atomic_intrinsics.h -- direct NVVM atomic intrinsics for ivcore.
//
// Why this exists (2026-12-13, archive S12 minimal-repro):
//   On BI-V150S (cc 7.1) the ivcore backend lowers generic `atomicrmw`
//   at -O0 to a software CAS retry sequence containing
//   `PCSWAP SRF[32:33] SRF[6:7] PC+8`, which the GPU rejects with
//   "XID 22 Receive wa illegal instruction". At -O1 llc crashes in the
//   Greedy Register Allocator on submit_one_kernel, so raising the whole
//   file to -O1 is not an option. Calling the NVVM atom intrinsics from a
//   __device__ __forceinline__ wrapper emits native `ATOM.*` at -O0.
//
// These overloads are device-only; the host half of a .cu never calls them.
//
// CoreX-profile-only header: it is included from iluvatar.h / iluvatar_primitives.h
// / corex_atomic.h, all of which are reachable only when TUTTI_USE_COREX is
// defined.  Guarding the body keeps CUDA/MUSA/MACA builds (where neither the
// __nvvm_atom_* intrinsics nor the __device__ overloads exist) untouched if
// the header is ever included from a shared translation unit.

#include <cstdint>

#if defined(TUTTI_USE_COREX)

#if defined(__CUDA_ARCH__)
#define TUTTI_ATOM_BODY 1
#endif

__device__ __forceinline__ std::uint32_t
tutti_atomic_add(std::uint32_t* p, std::uint32_t v)
{
#if defined(TUTTI_ATOM_BODY)
    return static_cast<std::uint32_t>(
        __nvvm_atom_add_gen_i(reinterpret_cast<volatile int*>(p),
                              static_cast<int>(v)));
#else
    std::uint32_t o = *p; *p = o + v; return o;
#endif
}

__device__ __forceinline__ std::uint32_t
tutti_atomic_sub(std::uint32_t* p, std::uint32_t v)
{
#if defined(TUTTI_ATOM_BODY)
    return static_cast<std::uint32_t>(
        __nvvm_atom_sub_gen_i(reinterpret_cast<volatile int*>(p),
                              static_cast<int>(v)));
#else
    std::uint32_t o = *p; *p = o - v; return o;
#endif
}

__device__ __forceinline__ std::uint32_t
tutti_atomic_or(std::uint32_t* p, std::uint32_t v)
{
#if defined(TUTTI_ATOM_BODY)
    return static_cast<std::uint32_t>(
        __nvvm_atom_or_gen_i(reinterpret_cast<volatile int*>(p),
                             static_cast<int>(v)));
#else
    std::uint32_t o = *p; *p = o | v; return o;
#endif
}

__device__ __forceinline__ std::uint32_t
tutti_atomic_xchg(std::uint32_t* p, std::uint32_t v)
{
#if defined(TUTTI_ATOM_BODY)
    return static_cast<std::uint32_t>(
        __nvvm_atom_xchg_gen_i(reinterpret_cast<volatile int*>(p),
                               static_cast<int>(v)));
#else
    std::uint32_t o = *p; *p = v; return o;
#endif
}

__device__ __forceinline__ std::uint32_t
tutti_atomic_cas(std::uint32_t* p, std::uint32_t cmp, std::uint32_t v)
{
#if defined(TUTTI_ATOM_BODY)
    return static_cast<std::uint32_t>(
        __nvvm_atom_cas_gen_i(reinterpret_cast<volatile int*>(p),
                              static_cast<int>(cmp), static_cast<int>(v)));
#else
    std::uint32_t o = *p; if (o == cmp) *p = v; return o;
#endif
}

__device__ __forceinline__ std::uint64_t
tutti_atomic_add(std::uint64_t* p, std::uint64_t v)
{
#if defined(TUTTI_ATOM_BODY)
    return static_cast<std::uint64_t>(
        __nvvm_atom_add_gen_ll(reinterpret_cast<volatile long long*>(p),
                               static_cast<long long>(v)));
#else
    std::uint64_t o = *p; *p = o + v; return o;
#endif
}

__device__ __forceinline__ std::uint64_t
tutti_atomic_or(std::uint64_t* p, std::uint64_t v)
{
#if defined(TUTTI_ATOM_BODY)
    return static_cast<std::uint64_t>(
        __nvvm_atom_or_gen_ll(reinterpret_cast<volatile long long*>(p),
                              static_cast<long long>(v)));
#else
    std::uint64_t o = *p; *p = o | v; return o;
#endif
}

__device__ __forceinline__ std::uint64_t
tutti_atomic_xchg(std::uint64_t* p, std::uint64_t v)
{
#if defined(TUTTI_ATOM_BODY)
    return static_cast<std::uint64_t>(
        __nvvm_atom_xchg_gen_ll(reinterpret_cast<volatile long long*>(p),
                                static_cast<long long>(v)));
#else
    std::uint64_t o = *p; *p = v; return o;
#endif
}

__device__ __forceinline__ std::uint64_t
tutti_atomic_cas(std::uint64_t* p, std::uint64_t cmp, std::uint64_t v)
{
#if defined(TUTTI_ATOM_BODY)
    return static_cast<std::uint64_t>(
        __nvvm_atom_cas_gen_ll(reinterpret_cast<volatile long long*>(p),
                               static_cast<long long>(cmp),
                               static_cast<long long>(v)));
#else
    std::uint64_t o = *p; if (o == cmp) *p = v; return o;
#endif
}

#endif // TUTTI_USE_COREX
