#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#ifdef QWEN_METAL
#include "metal/runtime.h"
#else
#include <hip/hip_runtime.h>

#define HIP_CHECK(expr) do { \
    hipError_t _err = (expr); \
    if (_err != hipSuccess) { \
        fprintf(stderr, "[HIP ERROR] %s:%d: %s (%d)\n", __FILE__, __LINE__, hipGetErrorString(_err), (int)_err); \
        exit(1); \
    } \
} while (0)

// =============================================================================
// RDNA 3.5 (gfx1151) Native LLVM Ext-Vector Types & Intrinsics
// Avoid HIP uint4 in SW-pipelined loops to prevent SROA -> LDS spill bug!
// =============================================================================
typedef uint32_t u32x4   __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2   __attribute__((ext_vector_type(2)));
typedef int32_t  v2i32   __attribute__((ext_vector_type(2)));
typedef int32_t  v4i32   __attribute__((ext_vector_type(4)));
typedef int32_t  v8i32   __attribute__((ext_vector_type(8)));
typedef __bf16   bf16x16 __attribute__((ext_vector_type(16)));
typedef __bf16   bf16x8  __attribute__((ext_vector_type(8)));
typedef float    f8      __attribute__((ext_vector_type(8)));
typedef float    f4      __attribute__((ext_vector_type(4)));

typedef uint32_t u32_u1 __attribute__((aligned(1)));
typedef uint16_t u16_u1 __attribute__((aligned(1)));

#define LDS_BARRIER() asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")
#define SCHED_BARRIER() __builtin_amdgcn_sched_barrier(0)

static __device__ __forceinline__ u32x4 ld_g_u32x4(const void* p) {
    return *reinterpret_cast<const u32x4*>(__builtin_assume_aligned(p, 16));
}

static __device__ __forceinline__ u32x4 ld_nt_u32x4(const void* p) {
    return __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(__builtin_assume_aligned(p, 16)));
}

static __device__ __forceinline__ void st_g_u32x4(void* p, u32x4 v) {
    *reinterpret_cast<u32x4*>(__builtin_assume_aligned(p, 16)) = v;
}

static __device__ __forceinline__ void st_nt_u32x4(void* p, u32x4 v) {
    __builtin_nontemporal_store(v, reinterpret_cast<u32x4*>(__builtin_assume_aligned(p, 16)));
}

static __device__ __forceinline__ u32x2 ld_g_u32x2(const void* p) {
    return *reinterpret_cast<const u32x2*>(__builtin_assume_aligned(p, 8));
}

static __device__ __forceinline__ void st_g_u32x2(void* p, u32x2 v) {
    *reinterpret_cast<u32x2*>(__builtin_assume_aligned(p, 8)) = v;
}

static __device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    return __uint_as_float(u);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(r >> 16);
}

static __device__ __forceinline__ uint32_t f32x2_to_bf16x2_rne(float a, float b) {
    uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
    uint32_t ra = ua + 0x7FFFu + ((ua >> 16) & 1u);
    uint32_t rb = ub + 0x7FFFu + ((ub >> 16) & 1u);
    return __builtin_amdgcn_perm(rb, ra, 0x07060302u);
}

static __device__ __forceinline__ float fast_sigmoid_f32(float x) {
    return 1.0f / (1.0f + __builtin_amdgcn_exp2f(-x * 1.44269504088896340736f));
}

static __device__ __forceinline__ float fast_silu_f32(float x) {
    return x * fast_sigmoid_f32(x);
}

static __device__ __forceinline__ float fast_gelu_tanh_f32(float x) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const float k = 0.7978845608028654f;
    float u = k * (x + 0.044715f * x * x * x);
    // tanh(u) = 2*sigmoid(2u) - 1
    float t = 2.0f * fast_sigmoid_f32(2.0f * u) - 1.0f;
    return 0.5f * x * (1.0f + t);
}

static __device__ __forceinline__ float swap16_f32(float x) {
    return __int_as_float(__builtin_amdgcn_permlanex16(
        __float_as_int(x), __float_as_int(x), 0x76543210, 0xfedcba98, false, false));
}

static __device__ __forceinline__ uint32_t swap16_u32(uint32_t x) {
    return (uint32_t)__builtin_amdgcn_permlanex16(
        (int)x, (int)x, 0x76543210, 0xfedcba98, false, false);
}

static __device__ __forceinline__ float wave32_reduce_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

static __device__ __forceinline__ float wave32_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

static __device__ __forceinline__ int8_t quantize_i8_rne(float x) {
    float q = rintf(x);
    q = fminf(127.0f, fmaxf(-127.0f, q));
    return (int8_t)(int)q;
}

#endif

// Host BF16 conversion helpers
static inline float host_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t host_f32_to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(r >> 16);
}

#ifndef QWEN_METAL
struct GpuTimer {
    hipEvent_t s, e;
    GpuTimer() { HIP_CHECK(hipEventCreate(&s)); HIP_CHECK(hipEventCreate(&e)); }
    ~GpuTimer() { hipEventDestroy(s); hipEventDestroy(e); }
    void start(hipStream_t st = 0) { HIP_CHECK(hipEventRecord(s, st)); }
    float stop_ms(hipStream_t st = 0) {
        HIP_CHECK(hipEventRecord(e, st));
        HIP_CHECK(hipEventSynchronize(e));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, s, e));
        return ms;
    }
};
#endif
