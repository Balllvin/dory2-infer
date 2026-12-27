#ifndef DORY2_QUANT_MSL_H
#define DORY2_QUANT_MSL_H

// Standalone pure MSL 4.0 shared quant/math/reduction header for dory2-mac-infer.
// Matches include/dory2_quant.h byte-for-byte. Zero external dependencies.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define D2_HAS_NAX 1
#else
#define D2_HAS_NAX 0
#endif

#if defined(DORY2_HAS_SYSTEM_SCOPE_FENCE) && DORY2_HAS_SYSTEM_SCOPE_FENCE
#pragma METAL internals : enable
#endif

using namespace metal;

#if defined(DORY2_HAS_SYSTEM_SCOPE_FENCE) && DORY2_HAS_SYSTEM_SCOPE_FENCE
constexpr constant thread_scope d2_k_sys_scope = static_cast<thread_scope>(3);
static inline void d2_sys_fence_seq_cst() {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, d2_k_sys_scope);
}
#else
static inline void d2_sys_fence_seq_cst() {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}
#endif

// Dtype IDs matching include/dory2_quant.h
constant uint D2_DTYPE_F32     = 0u;
constant uint D2_DTYPE_F16     = 1u;
constant uint D2_DTYPE_Q4_0    = 2u;
constant uint D2_DTYPE_Q4_1    = 3u;
constant uint D2_DTYPE_Q8_0    = 8u;
constant uint D2_DTYPE_Q8_1    = 9u;
constant uint D2_DTYPE_Q4_K    = 12u;
constant uint D2_DTYPE_Q5_K    = 13u;
constant uint D2_DTYPE_Q6_K    = 14u;
constant uint D2_DTYPE_BF16    = 30u;
constant uint D2_DTYPE_NVFP4   = 32u;
constant uint D2_DTYPE_KV_FP16 = 33u;
constant uint D2_DTYPE_KV_Q8_0 = 34u;
constant uint D2_DTYPE_KV_Q4_0 = 35u;
constant uint D2_DTYPE_MXFP8   = 36u;

// KV quant mode matching dory2_kv_quant_t
constant uint D2_KV_FP16  = 0u;
constant uint D2_KV_Q8_0  = 1u;
constant uint D2_KV_Q4_0  = 2u;
constant uint D2_KV_NVFP4 = 3u;

// Exact block structs (alignment-safe sizes matching GGML / include/dory2_quant.h)
struct d2_block_q4_0 {
    half    d;
    uint8_t qs[16];
};
static_assert(sizeof(d2_block_q4_0) == 18, "d2_block_q4_0 must be 18 bytes");

struct d2_block_q4_1 {
    half    d;
    half    m;
    uint8_t qs[16];
};
static_assert(sizeof(d2_block_q4_1) == 20, "d2_block_q4_1 must be 20 bytes");

struct d2_block_q8_0 {
    half   d;
    int8_t qs[32];
};
static_assert(sizeof(d2_block_q8_0) == 34, "d2_block_q8_0 must be 34 bytes");

struct d2_block_q4_K {
    half    d;
    half    dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(d2_block_q4_K) == 144, "d2_block_q4_K must be 144 bytes");

struct d2_block_q5_K {
    half    d;
    half    dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(d2_block_q5_K) == 176, "d2_block_q5_K must be 176 bytes");

struct d2_block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    half    d;
};
static_assert(sizeof(d2_block_q6_K) == 210, "d2_block_q6_K must be 210 bytes");

// Optional single-buffer packed NVFP4 layouts (4-byte aligned)
struct d2_block_nvfp4_64 {
    uint8_t scales[4]; // 4 E4M3FN scales (1 per 16 elements)
    float   ws2;       // FP32 block/tensor global scale
    uint8_t qs[32];    // 64 E2M1 codes (low nibble = even col, high = odd)
};
static_assert(sizeof(d2_block_nvfp4_64) == 40, "d2_block_nvfp4_64 must be 40 bytes");

struct d2_block_nvfp4_256 {
    uint8_t scales[16]; // 16 E4M3FN scales (1 per 16 elements)
    float   ws2;        // FP32 block/tensor global scale
    uint8_t qs[128];    // 256 E2M1 codes (low nibble = even col, high = odd)
};
static_assert(sizeof(d2_block_nvfp4_256) == 148, "d2_block_nvfp4_256 must be 148 bytes");

// Math primitives
static inline float d2_fast_exp(float x)   { return fast::exp2(x * 1.4426950408889634f); }
static inline float d2_sigmoid(float x)    { return 1.0f / (1.0f + d2_fast_exp(-x)); }
static inline float d2_silu(float x)       { return x * d2_sigmoid(x); }
static inline float d2_relu2(float x)      { float r = max(0.0f, x); return r * r; }
static inline float d2_softplus(float x)   { return (x > 20.0f) ? x : log(1.0f + exp(x)); }
static inline float d2_bf16_to_f32(uint16_t b) { return as_type<float>(uint(b) << 16u); }

// Alignment-safe loaders:
//   Q4_0 (18B), Q8_0 (34B), Q6_K (210B): 2-byte aligned ONLY.
//   Q4_1 (20B): 4-byte aligned ONLY (qs at +4 is uint32_t safe, NEVER uint2/uint4).
static inline half d2_load_half_2b(device const uint8_t* p) {
    return as_type<half>(*((device const uint16_t*)p));
}

static inline uint32_t d2_load_u32_2b(device const uint8_t* p) {
    const uint16_t lo = *((device const uint16_t*)p);
    const uint16_t hi = *((device const uint16_t*)(p + 2u));
    return (uint32_t)lo | ((uint32_t)hi << 16u);
}

static inline uint4 d2_load_u32x4_2b(device const uint8_t* p) {
    device const packed_ushort4* u = (device const packed_ushort4*)p;
    const ushort4 a = ushort4(u[0]);
    const ushort4 b = ushort4(u[1]);
    return uint4(
        (uint)a.x | ((uint)a.y << 16u),
        (uint)a.z | ((uint)a.w << 16u),
        (uint)b.x | ((uint)b.y << 16u),
        (uint)b.z | ((uint)b.w << 16u));
}

static inline uint64_t d2_row_bytes(uint dtype, uint K) {
    if (dtype == D2_DTYPE_Q4_0)  return (uint64_t)(K >> 5) * 18ul;
    if (dtype == D2_DTYPE_Q4_1)  return (uint64_t)(K >> 5) * 20ul;
    if (dtype == D2_DTYPE_Q8_0)  return (uint64_t)(K >> 5) * 34ul;
    if (dtype == D2_DTYPE_Q4_K)  return (uint64_t)(K >> 8) * 144ul;
    if (dtype == D2_DTYPE_Q5_K)  return (uint64_t)(K >> 8) * 176ul;
    if (dtype == D2_DTYPE_Q6_K)  return (uint64_t)(K >> 8) * 210ul;
    if (dtype == D2_DTYPE_NVFP4) return (uint64_t)(K >> 1); // split-buffer packed E2M1 bytes
    if (dtype == D2_DTYPE_MXFP8) return (uint64_t)K;        // split-buffer E4M3FN bytes
    if (dtype == D2_DTYPE_F16 || dtype == D2_DTYPE_BF16) return (uint64_t)K * 2ul;
    return (uint64_t)K * 4ul;
}

// ---------------------------------------------------------------------------
// NVFP4 (E2M1 + FP8 E4M3FN per 16 elems + FP32 ws2) & MXFP8 (E4M3FN + E8M0/32)
// 1 KiB constant pair LUT: entry b = half2(2 * E2M1(b & 15), 2 * E2M1(b >> 4)).
// Paired with d2_e4m3_to_half_scaled(s) == 2^-8 * E4M3(s), multiplying by
// (128.0f * ws2) yields exact E2M1 * E4M3 * ws2 for all 254 finite E4M3 values
// (including subnormal 0x01: 2^-9 * 2^-8 = 2^-17, exact in FP16 subnormals).
// ---------------------------------------------------------------------------
constant half2 d2_nvfp4_pair_x2[256] = {
    half2(0.0h, 0.0h),   half2(1.0h, 0.0h),   half2(2.0h, 0.0h),   half2(3.0h, 0.0h),   half2(4.0h, 0.0h),   half2(6.0h, 0.0h),   half2(8.0h, 0.0h),   half2(12.0h, 0.0h),
    half2(-0.0h, 0.0h),  half2(-1.0h, 0.0h),  half2(-2.0h, 0.0h),  half2(-3.0h, 0.0h),  half2(-4.0h, 0.0h),  half2(-6.0h, 0.0h),  half2(-8.0h, 0.0h),  half2(-12.0h, 0.0h),
    half2(0.0h, 1.0h),   half2(1.0h, 1.0h),   half2(2.0h, 1.0h),   half2(3.0h, 1.0h),   half2(4.0h, 1.0h),   half2(6.0h, 1.0h),   half2(8.0h, 1.0h),   half2(12.0h, 1.0h),
    half2(-0.0h, 1.0h),  half2(-1.0h, 1.0h),  half2(-2.0h, 1.0h),  half2(-3.0h, 1.0h),  half2(-4.0h, 1.0h),  half2(-6.0h, 1.0h),  half2(-8.0h, 1.0h),  half2(-12.0h, 1.0h),
    half2(0.0h, 2.0h),   half2(1.0h, 2.0h),   half2(2.0h, 2.0h),   half2(3.0h, 2.0h),   half2(4.0h, 2.0h),   half2(6.0h, 2.0h),   half2(8.0h, 2.0h),   half2(12.0h, 2.0h),
    half2(-0.0h, 2.0h),  half2(-1.0h, 2.0h),  half2(-2.0h, 2.0h),  half2(-3.0h, 2.0h),  half2(-4.0h, 2.0h),  half2(-6.0h, 2.0h),  half2(-8.0h, 2.0h),  half2(-12.0h, 2.0h),
    half2(0.0h, 3.0h),   half2(1.0h, 3.0h),   half2(2.0h, 3.0h),   half2(3.0h, 3.0h),   half2(4.0h, 3.0h),   half2(6.0h, 3.0h),   half2(8.0h, 3.0h),   half2(12.0h, 3.0h),
    half2(-0.0h, 3.0h),  half2(-1.0h, 3.0h),  half2(-2.0h, 3.0h),  half2(-3.0h, 3.0h),  half2(-4.0h, 3.0h),  half2(-6.0h, 3.0h),  half2(-8.0h, 3.0h),  half2(-12.0h, 3.0h),
    half2(0.0h, 4.0h),   half2(1.0h, 4.0h),   half2(2.0h, 4.0h),   half2(3.0h, 4.0h),   half2(4.0h, 4.0h),   half2(6.0h, 4.0h),   half2(8.0h, 4.0h),   half2(12.0h, 4.0h),
    half2(-0.0h, 4.0h),  half2(-1.0h, 4.0h),  half2(-2.0h, 4.0h),  half2(-3.0h, 4.0h),  half2(-4.0h, 4.0h),  half2(-6.0h, 4.0h),  half2(-8.0h, 4.0h),  half2(-12.0h, 4.0h),
    half2(0.0h, 6.0h),   half2(1.0h, 6.0h),   half2(2.0h, 6.0h),   half2(3.0h, 6.0h),   half2(4.0h, 6.0h),   half2(6.0h, 6.0h),   half2(8.0h, 6.0h),   half2(12.0h, 6.0h),
    half2(-0.0h, 6.0h),  half2(-1.0h, 6.0h),  half2(-2.0h, 6.0h),  half2(-3.0h, 6.0h),  half2(-4.0h, 6.0h),  half2(-6.0h, 6.0h),  half2(-8.0h, 6.0h),  half2(-12.0h, 6.0h),
    half2(0.0h, 8.0h),   half2(1.0h, 8.0h),   half2(2.0h, 8.0h),   half2(3.0h, 8.0h),   half2(4.0h, 8.0h),   half2(6.0h, 8.0h),   half2(8.0h, 8.0h),   half2(12.0h, 8.0h),
    half2(-0.0h, 8.0h),  half2(-1.0h, 8.0h),  half2(-2.0h, 8.0h),  half2(-3.0h, 8.0h),  half2(-4.0h, 8.0h),  half2(-6.0h, 8.0h),  half2(-8.0h, 8.0h),  half2(-12.0h, 8.0h),
    half2(0.0h, 12.0h),  half2(1.0h, 12.0h),  half2(2.0h, 12.0h),  half2(3.0h, 12.0h),  half2(4.0h, 12.0h),  half2(6.0h, 12.0h),  half2(8.0h, 12.0h),  half2(12.0h, 12.0h),
    half2(-0.0h, 12.0h), half2(-1.0h, 12.0h), half2(-2.0h, 12.0h), half2(-3.0h, 12.0h), half2(-4.0h, 12.0h), half2(-6.0h, 12.0h), half2(-8.0h, 12.0h), half2(-12.0h, 12.0h),
    half2(0.0h, -0.0h),  half2(1.0h, -0.0h),  half2(2.0h, -0.0h),  half2(3.0h, -0.0h),  half2(4.0h, -0.0h),  half2(6.0h, -0.0h),  half2(8.0h, -0.0h),  half2(12.0h, -0.0h),
    half2(-0.0h, -0.0h), half2(-1.0h, -0.0h), half2(-2.0h, -0.0h), half2(-3.0h, -0.0h), half2(-4.0h, -0.0h), half2(-6.0h, -0.0h), half2(-8.0h, -0.0h), half2(-12.0h, -0.0h),
    half2(0.0h, -1.0h),  half2(1.0h, -1.0h),  half2(2.0h, -1.0h),  half2(3.0h, -1.0h),  half2(4.0h, -1.0h),  half2(6.0h, -1.0h),  half2(8.0h, -1.0h),  half2(12.0h, -1.0h),
    half2(-0.0h, -1.0h), half2(-1.0h, -1.0h), half2(-2.0h, -1.0h), half2(-3.0h, -1.0h), half2(-4.0h, -1.0h), half2(-6.0h, -1.0h), half2(-8.0h, -1.0h), half2(-12.0h, -1.0h),
    half2(0.0h, -2.0h),  half2(1.0h, -2.0h),  half2(2.0h, -2.0h),  half2(3.0h, -2.0h),  half2(4.0h, -2.0h),  half2(6.0h, -2.0h),  half2(8.0h, -2.0h),  half2(12.0h, -2.0h),
    half2(-0.0h, -2.0h), half2(-1.0h, -2.0h), half2(-2.0h, -2.0h), half2(-3.0h, -2.0h), half2(-4.0h, -2.0h), half2(-6.0h, -2.0h), half2(-8.0h, -2.0h), half2(-12.0h, -2.0h),
    half2(0.0h, -3.0h),  half2(1.0h, -3.0h),  half2(2.0h, -3.0h),  half2(3.0h, -3.0h),  half2(4.0h, -3.0h),  half2(6.0h, -3.0h),  half2(8.0h, -3.0h),  half2(12.0h, -3.0h),
    half2(-0.0h, -3.0h), half2(-1.0h, -3.0h), half2(-2.0h, -3.0h), half2(-3.0h, -3.0h), half2(-4.0h, -3.0h), half2(-6.0h, -3.0h), half2(-8.0h, -3.0h), half2(-12.0h, -3.0h),
    half2(0.0h, -4.0h),  half2(1.0h, -4.0h),  half2(2.0h, -4.0h),  half2(3.0h, -4.0h),  half2(4.0h, -4.0h),  half2(6.0h, -4.0h),  half2(8.0h, -4.0h),  half2(12.0h, -4.0h),
    half2(-0.0h, -4.0h), half2(-1.0h, -4.0h), half2(-2.0h, -4.0h), half2(-3.0h, -4.0h), half2(-4.0h, -4.0h), half2(-6.0h, -4.0h), half2(-8.0h, -4.0h), half2(-12.0h, -4.0h),
    half2(0.0h, -6.0h),  half2(1.0h, -6.0h),  half2(2.0h, -6.0h),  half2(3.0h, -6.0h),  half2(4.0h, -6.0h),  half2(6.0h, -6.0h),  half2(8.0h, -6.0h),  half2(12.0h, -6.0h),
    half2(-0.0h, -6.0h), half2(-1.0h, -6.0h), half2(-2.0h, -6.0h), half2(-3.0h, -6.0h), half2(-4.0h, -6.0h), half2(-6.0h, -6.0h), half2(-8.0h, -6.0h), half2(-12.0h, -6.0h),
    half2(0.0h, -8.0h),  half2(1.0h, -8.0h),  half2(2.0h, -8.0h),  half2(3.0h, -8.0h),  half2(4.0h, -8.0h),  half2(6.0h, -8.0h),  half2(8.0h, -8.0h),  half2(12.0h, -8.0h),
    half2(-0.0h, -8.0h), half2(-1.0h, -8.0h), half2(-2.0h, -8.0h), half2(-3.0h, -8.0h), half2(-4.0h, -8.0h), half2(-6.0h, -8.0h), half2(-8.0h, -8.0h), half2(-12.0h, -8.0h),
    half2(0.0h, -12.0h), half2(1.0h, -12.0h), half2(2.0h, -12.0h), half2(3.0h, -12.0h), half2(4.0h, -12.0h), half2(6.0h, -12.0h), half2(8.0h, -12.0h), half2(12.0h, -12.0h),
    half2(-0.0h, -12.0h),half2(-1.0h, -12.0h),half2(-2.0h, -12.0h),half2(-3.0h, -12.0h),half2(-4.0h, -12.0h),half2(-6.0h, -12.0h),half2(-8.0h, -12.0h),half2(-12.0h, -12.0h)
};

static inline half d2_e4m3_to_half_scaled(uint8_t b) {
    const half h = as_type<half>(ushort(((uint(b) & 0x7Fu) << 7) | ((uint(b) & 0x80u) << 8)));
    return ((b & 0x7Fu) == 0x7Fu) ? as_type<half>(ushort(0x7E00u)) : h;
}

static inline float d2_e4m3_to_f32_scaled(uint8_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return as_type<float>(0x7FC00000u);
    return (float)as_type<half>(ushort(((uint(b) & 0x7Fu) << 7) | ((uint(b) & 0x80u) << 8)));
}

static inline float d2_e4m3_to_f32(uint8_t b) {
    return d2_e4m3_to_f32_scaled(b) * 256.0f;
}

static inline half4 d2_e4m3_word_to_half4_scaled(uint32_t word) {
    return half4(
        d2_e4m3_to_half_scaled(uint8_t(word & 0xFFu)),
        d2_e4m3_to_half_scaled(uint8_t((word >> 8) & 0xFFu)),
        d2_e4m3_to_half_scaled(uint8_t((word >> 16) & 0xFFu)),
        d2_e4m3_to_half_scaled(uint8_t((word >> 24) & 0xFFu)));
}

static inline float4 d2_e4m3_word_to_f32x4_scaled(uint32_t word) {
    return float4(
        d2_e4m3_to_f32_scaled(uint8_t(word & 0xFFu)),
        d2_e4m3_to_f32_scaled(uint8_t((word >> 8) & 0xFFu)),
        d2_e4m3_to_f32_scaled(uint8_t((word >> 16) & 0xFFu)),
        d2_e4m3_to_f32_scaled(uint8_t((word >> 24) & 0xFFu)));
}

static inline float d2_mxfp8_scale(uint e) {
    return as_type<float>(min(e + 8u, 255u) << 23); // 2^(e - 127) * 2^8 = 2^(e - 119)
}

static inline half4 d2_nvfp4_byte2_to_half4(uint8_t b0, uint8_t b1) {
    return half4(d2_nvfp4_pair_x2[b0], d2_nvfp4_pair_x2[b1]);
}

static inline float4 d2_nvfp4_byte2_to_f32x4(uint8_t b0, uint8_t b1) {
    return float4(float2(d2_nvfp4_pair_x2[b0]), float2(d2_nvfp4_pair_x2[b1]));
}

// Fast-math-safe FP8 E4M3FN encoder + E2M1 nibble encoder (matches qwen4-mac/kv_nvfp4.h bit-for-bit)
static inline uint8_t d2_nvfp4_encode_scale(float amax) {
    if ((as_type<uint>(amax) & 0x7FFFFFFFu) >= 0x7F800000u) return 0x7Fu;
    const float val = clamp(amax * (1.0f / 6.0f), 1.0f / 512.0f, 448.0f);
    if (val < (1.0f / 64.0f)) {
        return uint8_t(clamp(uint(rint(val * 512.0f)), 1u, 8u));
    }
    const uint u = as_type<uint>(val);
    uint exp = ((u >> 23) & 0xFFu) - 120u;
    const uint mant = u & 0x7FFFFFu;
    const uint lsb = (mant >> 20) & 1u;
    const uint rounded = mant + 0x7FFFFu + lsb;
    exp += (rounded >> 23);
    const uint m3 = (rounded >> 20) & 0x7u;
    return uint8_t(min((exp << 3) | m3, 0x7Eu));
}

static inline uint d2_nvfp4_encode_nibble(float x, float s) {
    const float ax = fabs(x);
    const uint code = uint(ax > 0.25f * s) + uint(ax >= 0.75f * s) +
                      uint(ax > 1.25f * s) + uint(ax >= 1.75f * s) +
                      uint(ax > 2.50f * s) + uint(ax >= 3.50f * s) +
                      uint(ax > 5.00f * s);
    const uint sign = (as_type<uint>(x) >> 31) & 1u;
    return code | (sign << 3);
}

static inline float d2_nvfp4_group_amax(float x) {
    uint mag = as_type<uint>(x) & 0x7FFFFFFFu;
    mag = max(mag, simd_shuffle_xor(mag, 1u));
    mag = max(mag, simd_shuffle_xor(mag, 2u));
    mag = max(mag, simd_shuffle_xor(mag, 4u));
    mag = max(mag, simd_shuffle_xor(mag, 8u));
    return as_type<float>(mag);
}

// Trailing-barrier TG reductions (apple-metal-scar-tissue: mandatory trailing barrier!)
static inline float d2_tg_sum_f32(
    float val, uint tiisg, uint sgitg, uint n_sg, threadgroup float* scratch)
{
    val = simd_sum(val);
    if (tiisg == 0u) scratch[sgitg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        const float t = simd_sum((tiisg < n_sg) ? scratch[tiisg] : 0.0f);
        if (tiisg == 0u) scratch[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float res = scratch[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

static inline float d2_tg_max_f32(
    float val, uint tiisg, uint sgitg, uint n_sg, threadgroup float* scratch)
{
    val = simd_max(val);
    if (tiisg == 0u) scratch[sgitg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        const float t = simd_max((tiisg < n_sg) ? scratch[tiisg] : -INFINITY);
        if (tiisg == 0u) scratch[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float res = scratch[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

// Zero-barrier simdgroup FWHT-128 (32 lanes x float4 = 128 dims)
// Used only when online KV rotation is requested (use_kv_rot != 0).
// Offline-folded R_K/R_V NoPE packs pass use_kv_rot = 0.
static inline float4 d2_fwht128_simd(float4 v, uint lane) {
    {
        float a = v.x + v.y, b = v.x - v.y;
        float c = v.z + v.w, d = v.z - v.w;
        v = float4(a, b, c, d);
    }
    {
        float a = v.x + v.z, b = v.y + v.w;
        float c = v.x - v.z, d = v.y - v.w;
        v = float4(a, b, c, d);
    }
    #pragma unroll
    for (uint m = 1u; m < 32u; m <<= 1u) {
        float4 p = simd_shuffle_xor(v, m);
        v = ((lane & m) == 0u) ? (v + p) : (p - v);
    }
    return v * 0.08838834764831845f; // 1 / sqrt(128)
}

// K-quant scale/min extraction (exact GGML formula)
static inline float2 d2_k4_dm_hdr_f2(uint4 hdr, int is) {
    const half2 ddm = as_type<half2>(hdr.x);
    const uchar4 w0 = as_type<uchar4>(hdr.y);
    const uchar4 w1 = as_type<uchar4>(hdr.z);
    const uchar4 w2 = as_type<uchar4>(hdr.w);
    uint8_t sc, mn;
    if (is < 4) {
        sc = w0[is] & 63u;
        mn = w1[is] & 63u;
    } else {
        const int k = is - 4;
        sc = (w2[k] & 0x0Fu) | ((w0[k] >> 6) << 4);
        mn = (w2[k] >> 4)    | ((w1[k] >> 6) << 4);
    }
    return float2((float)ddm.x * (float)sc, (float)ddm.y * (float)mn);
}

static inline half2 d2_k4_dm_hdr_h2(uint4 hdr, int is) {
    const half2 ddm = as_type<half2>(hdr.x);
    const uchar4 w0 = as_type<uchar4>(hdr.y);
    const uchar4 w1 = as_type<uchar4>(hdr.z);
    const uchar4 w2 = as_type<uchar4>(hdr.w);
    uint8_t sc, mn;
    if (is < 4) {
        sc = w0[is] & 63u;
        mn = w1[is] & 63u;
    } else {
        const int k = is - 4;
        sc = (w2[k] & 0x0Fu) | ((w0[k] >> 6) << 4);
        mn = (w2[k] >> 4)    | ((w1[k] >> 6) << 4);
    }
    return half2(ddm.x * half(sc), ddm.y * half(mn));
}

// Inline block dequantizers -> threadgroup half (for NAX matmul2d, FP16 ALU fast path)
static inline void d2_dequant_q4_0_32(device const uint8_t* bp, threadgroup half* dst32) {
    const half d = d2_load_half_2b(bp);
    const uint4 qv = d2_load_u32x4_2b(bp + 2u);
    const uchar4 b0 = as_type<uchar4>(qv.x), b1 = as_type<uchar4>(qv.y);
    const uchar4 b2 = as_type<uchar4>(qv.z), b3 = as_type<uchar4>(qv.w);
    threadgroup half4* d4 = (threadgroup half4*)dst32;
    d4[0] = (half4(b0 & 0x0Fu) - 8.0h) * d;
    d4[1] = (half4(b1 & 0x0Fu) - 8.0h) * d;
    d4[2] = (half4(b2 & 0x0Fu) - 8.0h) * d;
    d4[3] = (half4(b3 & 0x0Fu) - 8.0h) * d;
    d4[4] = (half4(b0 >> 4)    - 8.0h) * d;
    d4[5] = (half4(b1 >> 4)    - 8.0h) * d;
    d4[6] = (half4(b2 >> 4)    - 8.0h) * d;
    d4[7] = (half4(b3 >> 4)    - 8.0h) * d;
}

// Q4_1 (20B, 4-byte aligned: d@0, m@2, qs@4 safe for uint32_t, NOT uint2/uint4)
static inline void d2_dequant_q4_1_32(device const uint8_t* bp, threadgroup half* dst32) {
    const half d = d2_load_half_2b(bp);
    const half m = d2_load_half_2b(bp + 2u);
    device const uint32_t* q32 = (device const uint32_t*)(bp + 4u);
    threadgroup half4* d4 = (threadgroup half4*)dst32;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uchar4 b = as_type<uchar4>(q32[j]);
        d4[j]     = fma(half4(b & 0x0Fu), d, m);
        d4[4 + j] = fma(half4(b >> 4),    d, m);
    }
}

static inline void d2_dequant_q8_0_32(device const uint8_t* bp, threadgroup half* dst32) {
    const half sc = d2_load_half_2b(bp);
    device const packed_ushort4* u = (device const packed_ushort4*)(bp + 2u);
    threadgroup half4* dst4 = (threadgroup half4*)dst32;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const ushort4 v = ushort4(u[i]);
        dst4[2 * i + 0] = half4(as_type<char4>(v.xy)) * sc;
        dst4[2 * i + 1] = half4(as_type<char4>(v.zw)) * sc;
    }
}

static inline void d2_dequant_q4_K_32(
    device const d2_block_q4_K* xb, int pair, int hq,
    threadgroup half4* dst_lo4, threadgroup half4* dst_hi4)
{
    device const uint8_t* bp = (device const uint8_t*)xb;
    const uint4 hdr = *((device const uint4*)bp);
    const float2 dm0 = d2_k4_dm_hdr_f2(hdr, 2 * pair);
    const float2 dm1 = d2_k4_dm_hdr_f2(hdr, 2 * pair + 1);
    const half d0 = (half)dm0.x, m0 = (half)(-dm0.y);
    const half d1 = (half)dm1.x, m1 = (half)(-dm1.y);
    const uint4 qv = *((device const uint4*)(bp + 16 + pair * 32 + hq * 16));
    const uchar4 b0 = as_type<uchar4>(qv.x), b1 = as_type<uchar4>(qv.y);
    const uchar4 b2 = as_type<uchar4>(qv.z), b3 = as_type<uchar4>(qv.w);
    dst_lo4[0] = fma(half4(b0 & 0x0Fu), d0, m0);
    dst_lo4[1] = fma(half4(b1 & 0x0Fu), d0, m0);
    dst_lo4[2] = fma(half4(b2 & 0x0Fu), d0, m0);
    dst_lo4[3] = fma(half4(b3 & 0x0Fu), d0, m0);
    dst_hi4[0] = fma(half4(b0 >> 4),    d1, m1);
    dst_hi4[1] = fma(half4(b1 >> 4),    d1, m1);
    dst_hi4[2] = fma(half4(b2 >> 4),    d1, m1);
    dst_hi4[3] = fma(half4(b3 >> 4),    d1, m1);
}

static inline void d2_dequant_q5_K_32(
    device const d2_block_q5_K* xb, int pair, int hq,
    threadgroup half4* dst_lo4, threadgroup half4* dst_hi4)
{
    device const uint8_t* bp = (device const uint8_t*)xb;
    const uint4 hdr = *((device const uint4*)bp);
    const float2 dm0 = d2_k4_dm_hdr_f2(hdr, 2 * pair);
    const float2 dm1 = d2_k4_dm_hdr_f2(hdr, 2 * pair + 1);
    const half d0 = (half)dm0.x, m0 = (half)(-dm0.y);
    const half d1 = (half)dm1.x, m1 = (half)(-dm1.y);
    const uint4 qhv = *((device const uint4*)(bp + 16 + hq * 16));
    const uint4 qv  = *((device const uint4*)(bp + 48 + pair * 32 + hq * 16));
    const uint sh0 = (uint)(2 * pair);
    const uint sh1 = sh0 + 1u;
    const uchar4 b0 = as_type<uchar4>(qv.x), h0 = as_type<uchar4>(qhv.x);
    const uchar4 b1 = as_type<uchar4>(qv.y), h1 = as_type<uchar4>(qhv.y);
    const uchar4 b2 = as_type<uchar4>(qv.z), h2 = as_type<uchar4>(qhv.z);
    const uchar4 b3 = as_type<uchar4>(qv.w), h3 = as_type<uchar4>(qhv.w);
    dst_lo4[0] = fma(half4((b0 & 0x0Fu) | (((h0 >> sh0) & 1u) << 4)), d0, m0);
    dst_lo4[1] = fma(half4((b1 & 0x0Fu) | (((h1 >> sh0) & 1u) << 4)), d0, m0);
    dst_lo4[2] = fma(half4((b2 & 0x0Fu) | (((h2 >> sh0) & 1u) << 4)), d0, m0);
    dst_lo4[3] = fma(half4((b3 & 0x0Fu) | (((h3 >> sh0) & 1u) << 4)), d0, m0);
    dst_hi4[0] = fma(half4((b0 >> 4)    | (((h0 >> sh1) & 1u) << 4)), d1, m1);
    dst_hi4[1] = fma(half4((b1 >> 4)    | (((h1 >> sh1) & 1u) << 4)), d1, m1);
    dst_hi4[2] = fma(half4((b2 >> 4)    | (((h2 >> sh1) & 1u) << 4)), d1, m1);
    dst_hi4[3] = fma(half4((b3 >> 4)    | (((h3 >> sh1) & 1u) << 4)), d1, m1);
}

static inline void d2_dequant_q6_K_32(
    device const d2_block_q6_K* xb, int chunk, threadgroup half* dst32)
{
    device const uint8_t* bp = (device const uint8_t*)xb;
    const int n = chunk >> 2;
    const int sub = chunk & 3;
    const uint sh_l = (sub >> 1) ? 4u : 0u;
    const uint sh_h = (uint)(sub * 2);
    device const packed_ushort4* ql = (device const packed_ushort4*)(bp + n * 64 + (sub & 1) * 32);
    device const packed_ushort4* qh = (device const packed_ushort4*)(bp + 128 + n * 32);
    const float d   = (float)d2_load_half_2b(bp + 208);
    const float sc0 = d * (float)xb->scales[n * 8 + sub * 2 + 0];
    const float sc1 = d * (float)xb->scales[n * 8 + sub * 2 + 1];
    const half sc0_h = (half)sc0, mn0_h = (half)(-32.0f * sc0);
    const half sc1_h = (half)sc1, mn1_h = (half)(-32.0f * sc1);
    threadgroup half4* dst4 = (threadgroup half4*)dst32;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const ushort4 l4 = ushort4(ql[g]);
        const ushort4 h4 = ushort4(qh[g]);
        const uchar4 lb0 = as_type<uchar4>(l4.xy), lb1 = as_type<uchar4>(l4.zw);
        const uchar4 hb0 = as_type<uchar4>(h4.xy), hb1 = as_type<uchar4>(h4.zw);
        const half sc = (g < 2) ? sc0_h : sc1_h;
        const half mn = (g < 2) ? mn0_h : mn1_h;
        const uchar4 q0 = ((lb0 >> sh_l) & 0x0Fu) | (((hb0 >> sh_h) & 0x03u) << 4);
        const uchar4 q1 = ((lb1 >> sh_l) & 0x0Fu) | (((hb1 >> sh_h) & 0x03u) << 4);
        dst4[2 * g + 0] = fma(half4(q0), sc, mn);
        dst4[2 * g + 1] = fma(half4(q1), sc, mn);
    }
}

// Split-buffer W4A16_NVFP4: 32 elems (16 packed bytes + 2 E4M3FN scales) -> threadgroup half[32]
// Matches nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4 safetensors byte layout directly.
static inline void d2_dequant_nvfp4_32(
    device const uint8_t* qp16, device const uint8_t* sp2, float ws2, threadgroup half* dst32)
{
    const half sc0 = (half)(d2_e4m3_to_f32_scaled(sp2[0]) * (128.0f * ws2));
    const half sc1 = (half)(d2_e4m3_to_f32_scaled(sp2[1]) * (128.0f * ws2));
    const uint4 qv = d2_load_u32x4_2b(qp16);
    const uchar4 b0 = as_type<uchar4>(qv.x), b1 = as_type<uchar4>(qv.y);
    const uchar4 b2 = as_type<uchar4>(qv.z), b3 = as_type<uchar4>(qv.w);
    threadgroup half4* d4 = (threadgroup half4*)dst32;
    d4[0] = d2_nvfp4_byte2_to_half4(b0.x, b0.y) * sc0;
    d4[1] = d2_nvfp4_byte2_to_half4(b0.z, b0.w) * sc0;
    d4[2] = d2_nvfp4_byte2_to_half4(b1.x, b1.y) * sc0;
    d4[3] = d2_nvfp4_byte2_to_half4(b1.z, b1.w) * sc0;
    d4[4] = d2_nvfp4_byte2_to_half4(b2.x, b2.y) * sc1;
    d4[5] = d2_nvfp4_byte2_to_half4(b2.z, b2.w) * sc1;
    d4[6] = d2_nvfp4_byte2_to_half4(b3.x, b3.y) * sc1;
    d4[7] = d2_nvfp4_byte2_to_half4(b3.z, b3.w) * sc1;
}

// Split-buffer MXFP8: 32 E4M3FN bytes + 1 E8M0 exponent -> threadgroup half[32]
static inline void d2_dequant_mxfp8_32(
    device const uint8_t* qp32, uint8_t e8m0, threadgroup half* dst32)
{
    const float sc = d2_mxfp8_scale((uint)e8m0);
    const uint4 q0 = d2_load_u32x4_2b(qp32);
    const uint4 q1 = d2_load_u32x4_2b(qp32 + 16u);
    threadgroup half4* d4 = (threadgroup half4*)dst32;
    d4[0] = half4(d2_e4m3_word_to_f32x4_scaled(q0.x) * sc);
    d4[1] = half4(d2_e4m3_word_to_f32x4_scaled(q0.y) * sc);
    d4[2] = half4(d2_e4m3_word_to_f32x4_scaled(q0.z) * sc);
    d4[3] = half4(d2_e4m3_word_to_f32x4_scaled(q0.w) * sc);
    d4[4] = half4(d2_e4m3_word_to_f32x4_scaled(q1.x) * sc);
    d4[5] = half4(d2_e4m3_word_to_f32x4_scaled(q1.y) * sc);
    d4[6] = half4(d2_e4m3_word_to_f32x4_scaled(q1.z) * sc);
    d4[7] = half4(d2_e4m3_word_to_f32x4_scaled(q1.w) * sc);
}

#endif // DORY2_QUANT_MSL_H
