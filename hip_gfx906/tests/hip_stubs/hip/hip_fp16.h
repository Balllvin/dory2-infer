#ifndef DORY_GFX906_HOST_HIP_FP16_STUB_H
#define DORY_GFX906_HOST_HIP_FP16_STUB_H

#include <cstdint>
#include "hip_runtime.h"

struct __half { uint16_t raw; };
struct __half2 { __half x, y; };

static inline float __half2float(__half h) { return static_cast<float>(h.raw); }
static inline __half __float2half_rn(float f) { return {static_cast<uint16_t>(f)}; }
static inline __half __low2half(__half2 h) { return h.x; }
static inline __half __high2half(__half2 h) { return h.y; }
static inline __half2 __halves2half2(__half a, __half b) { return {a, b}; }
static inline __half2 __float22half2_rn(float2 f) { return {__float2half_rn(f.x), __float2half_rn(f.y)}; }
static inline float2 __half22float2(__half2 h) { return {__half2float(h.x), __half2float(h.y)}; }
static inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) {
  return {__float2half_rn(__half2float(a.x) * __half2float(b.x) + __half2float(c.x)),
          __float2half_rn(__half2float(a.y) * __half2float(b.y) + __half2float(c.y))};
}

#endif
