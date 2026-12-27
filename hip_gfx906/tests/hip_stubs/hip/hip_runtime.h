#ifndef DORY_GFX906_HOST_HIP_RUNTIME_STUB_H
#define DORY_GFX906_HOST_HIP_RUNTIME_STUB_H
// Minimal host-only HIP stub for static C++20 -Wall -Wextra -Werror syntax checking
// of src/*.hip on hosts without /opt/rocm. Never included in ROCm hipcc builds.

#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif

struct dim3 {
  unsigned int x, y, z;
  constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
      : x(vx), y(vy), z(vz) {}
};
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };

static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

extern dim3 threadIdx;
extern dim3 blockIdx;
extern dim3 blockDim;
extern dim3 gridDim;

typedef int hipError_t;
typedef void* hipStream_t;
constexpr hipError_t hipSuccess = 0;
constexpr hipError_t hipErrorInvalidValue = 1;

static inline hipError_t hipGetLastError() { return hipSuccess; }
static inline void __syncthreads() {}
static inline void __builtin_amdgcn_wave_barrier() {}
static inline int __ffs(int x) { return __builtin_ffs(x); }
static inline int __popcll(uint64_t x) { return __builtin_popcountll(x); }
static inline uint64_t __ballot(bool p) { return p ? 1ull : 0ull; }
template <typename T> static inline T __shfl_xor(T v, int, int = 64) { return v; }
template <typename T> static inline T __shfl_up(T v, unsigned int, int = 64) { return v; }
template <typename T> static inline T __shfl_down(T v, unsigned int, int = 64) { return v; }
static inline float atomicAdd(float* addr, float val) { float o = *addr; *addr = o + val; return o; }
static inline uint32_t atomicOr(uint32_t* addr, uint32_t val) { uint32_t o = *addr; *addr = o | val; return o; }
static inline int32_t __float_as_int(float f) { int32_t i; std::memcpy(&i, &f, 4); return i; }
static inline float __int_as_float(int32_t i) { float f; std::memcpy(&f, &i, 4); return f; }
static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
template <typename T> static inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> static inline T max(T a, T b) { return a > b ? a : b; }

#define hipLaunchKernelGGL(kernelName, numBlocks, numThreads, memPerBlock, streamId, ...) \
  do {                                                                                    \
    (void)(numBlocks); (void)(numThreads); (void)(memPerBlock); (void)(streamId);         \
    if (false) { kernelName(__VA_ARGS__); }                                               \
  } while (0)

#endif
