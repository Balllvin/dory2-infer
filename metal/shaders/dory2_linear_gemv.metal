// Dory 2.0 Optimized Bandwidth-Bound GEMV (M=1, multi-M M=2..16),
// 2-Stage LM Head Argmax, GPU Greedy Verify & Exact Histogram Batch Sampler.
//   - Zero-branch specialized PSOs: Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K, BF16, F16,
//     split-buffer W4A16_NVFP4 (safetensors U8 + F8_E4M3 + F32 ws2), split-buffer MXFP8.
//   - 2 rows/SG, 4 rows/SG, and persistent 256-TG x 8-SG kernels reusing X in registers.
//   - Full FP32 dot/accumulate (safe for relu2!).
//   - Alignment-safe loads: 2B for Q4_0 (18B), Q8_0 (34B), Q6_K (210B); 4B for Q4_1 (20B).
// Pure MSL 4.0 — zero external dependencies.

#include "dory2_quant.h"

struct D2GemvArgs {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t dtype;
    uint32_t relu2_out;
    uint32_t out_f16;
    float    ws2;      // NVFP4 global FP32 weight_scale_2 (shared ws2 supported!)
    uint32_t _pad1;
};

struct D2ArgmaxArgs {
    uint32_t M;
    uint32_t V;
    uint32_t K;
    uint32_t dtype;
    uint32_t n_blocks;
    float    ws2;      // NVFP4 global FP32 weight_scale_2
    uint32_t _pad1;
    uint32_t _pad2;
};

struct D2SampleCfg {
    float    inv_temp;
    float    top_p;
    float    min_p;
    uint32_t top_k;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t _pad0;
    uint32_t _pad1;
};

struct D2SampleArgs {
    uint32_t M;
    uint32_t V;
    uint32_t _pad0;
    uint32_t _pad1;
};

static inline void d2_write_elem(device void* Y_raw, uint64_t idx, float s, uint32_t relu2_out, uint32_t out_f16) {
    if (relu2_out) s = d2_relu2(s);
    if (out_f16) ((device half*)Y_raw)[idx]  = (half)s;
    else         ((device float*)Y_raw)[idx] = s;
}

static inline float d2_dot_q4_0_blk(device const uint8_t* bp, device const half4* x4) {
    const float d = (float)d2_load_half_2b(bp);
    const uint4 qv = d2_load_u32x4_2b(bp + 2u);
    const uchar4 b0 = as_type<uchar4>(qv.x), b1 = as_type<uchar4>(qv.y);
    const uchar4 b2 = as_type<uchar4>(qv.z), b3 = as_type<uchar4>(qv.w);
    const float4 xl0 = float4(x4[0]), xl1 = float4(x4[1]), xl2 = float4(x4[2]), xl3 = float4(x4[3]);
    const float4 xh0 = float4(x4[4]), xh1 = float4(x4[5]), xh2 = float4(x4[6]), xh3 = float4(x4[7]);
    const float4 sx = ((xl0 + xl1) + (xl2 + xl3)) + ((xh0 + xh1) + (xh2 + xh3));
    float s = (dot(float4(b0 & 0x0Fu), xl0) + dot(float4(b1 & 0x0Fu), xl1))
            + (dot(float4(b2 & 0x0Fu), xl2) + dot(float4(b3 & 0x0Fu), xl3))
            + (dot(float4(b0 >> 4),    xh0) + dot(float4(b1 >> 4),    xh1))
            + (dot(float4(b2 >> 4),    xh2) + dot(float4(b3 >> 4),    xh3));
    return d * fma(-8.0f, (sx.x + sx.y) + (sx.z + sx.w), s);
}

// Q4_1 (20B, 4B aligned: qs at +4 is uint32_t safe, NOT uint2/uint4)
static inline float d2_dot_q4_1_blk(device const uint8_t* bp, device const half4* x4) {
    const float d = (float)d2_load_half_2b(bp);
    const float m = (float)d2_load_half_2b(bp + 2u);
    device const uint32_t* q32 = (device const uint32_t*)(bp + 4u);
    const uchar4 b0 = as_type<uchar4>(q32[0]), b1 = as_type<uchar4>(q32[1]);
    const uchar4 b2 = as_type<uchar4>(q32[2]), b3 = as_type<uchar4>(q32[3]);
    const float4 xl0 = float4(x4[0]), xl1 = float4(x4[1]), xl2 = float4(x4[2]), xl3 = float4(x4[3]);
    const float4 xh0 = float4(x4[4]), xh1 = float4(x4[5]), xh2 = float4(x4[6]), xh3 = float4(x4[7]);
    const float4 sx = ((xl0 + xl1) + (xl2 + xl3)) + ((xh0 + xh1) + (xh2 + xh3));
    float s = (dot(float4(b0 & 0x0Fu), xl0) + dot(float4(b1 & 0x0Fu), xl1))
            + (dot(float4(b2 & 0x0Fu), xl2) + dot(float4(b3 & 0x0Fu), xl3))
            + (dot(float4(b0 >> 4),    xh0) + dot(float4(b1 >> 4),    xh1))
            + (dot(float4(b2 >> 4),    xh2) + dot(float4(b3 >> 4),    xh3));
    return fma(d, s, m * ((sx.x + sx.y) + (sx.z + sx.w)));
}

static inline float d2_dot_q8_0_blk(device const uint8_t* bp, device const half4* x4) {
    const float d = (float)d2_load_half_2b(bp);
    device const packed_ushort4* u = (device const packed_ushort4*)(bp + 2u);
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const ushort4 v = ushort4(u[j]);
        s += dot(float4(as_type<char4>(v.xy)), float4(x4[2 * j + 0]));
        s += dot(float4(as_type<char4>(v.zw)), float4(x4[2 * j + 1]));
    }
    return d * s;
}

static inline float d2_dot_nvfp4_32(device const uint8_t* qp16, device const uint8_t* sp2, device const half4* x4) {
    const float sc0 = d2_e4m3_to_f32_scaled(sp2[0]);
    const float sc1 = d2_e4m3_to_f32_scaled(sp2[1]);
    const uint4 qv = d2_load_u32x4_2b(qp16);
    const uchar4 b0 = as_type<uchar4>(qv.x), b1 = as_type<uchar4>(qv.y);
    const uchar4 b2 = as_type<uchar4>(qv.z), b3 = as_type<uchar4>(qv.w);
    const float s0 = (dot(d2_nvfp4_byte2_to_f32x4(b0.x, b0.y), float4(x4[0]))
                    + dot(d2_nvfp4_byte2_to_f32x4(b0.z, b0.w), float4(x4[1])))
                   + (dot(d2_nvfp4_byte2_to_f32x4(b1.x, b1.y), float4(x4[2]))
                    + dot(d2_nvfp4_byte2_to_f32x4(b1.z, b1.w), float4(x4[3])));
    const float s1 = (dot(d2_nvfp4_byte2_to_f32x4(b2.x, b2.y), float4(x4[4]))
                    + dot(d2_nvfp4_byte2_to_f32x4(b2.z, b2.w), float4(x4[5])))
                   + (dot(d2_nvfp4_byte2_to_f32x4(b3.x, b3.y), float4(x4[6]))
                    + dot(d2_nvfp4_byte2_to_f32x4(b3.z, b3.w), float4(x4[7])));
    return fma(sc0, s0, sc1 * s1); // caller multiplies once by (128.0f * ws2)
}

static inline float d2_dot_mxfp8_32(device const uint8_t* qp32, uint8_t e8m0, device const half4* x4) {
    const float sc = d2_mxfp8_scale((uint)e8m0);
    const uint4 q0 = d2_load_u32x4_2b(qp32);
    const uint4 q1 = d2_load_u32x4_2b(qp32 + 16u);
    const float s = (dot(d2_e4m3_word_to_f32x4_scaled(q0.x), float4(x4[0]))
                   + dot(d2_e4m3_word_to_f32x4_scaled(q0.y), float4(x4[1])))
                  + (dot(d2_e4m3_word_to_f32x4_scaled(q0.z), float4(x4[2]))
                   + dot(d2_e4m3_word_to_f32x4_scaled(q0.w), float4(x4[3])))
                  + (dot(d2_e4m3_word_to_f32x4_scaled(q1.x), float4(x4[4]))
                   + dot(d2_e4m3_word_to_f32x4_scaled(q1.y), float4(x4[5])))
                  + (dot(d2_e4m3_word_to_f32x4_scaled(q1.z), float4(x4[6]))
                   + dot(d2_e4m3_word_to_f32x4_scaled(q1.w), float4(x4[7])));
    return sc * s;
}

static inline float d2_dot_q45_K_lane(
    device const uint8_t* bp, device const half* x_blk, uint pair, uint hq, uint sh0, uint sh1, bool is_q5)
{
    const uint qoff = is_q5 ? 48u : 16u;
    const uint4 hdr = *((device const uint4*)bp);
    const float2 dm0 = d2_k4_dm_hdr_f2(hdr, (int)(2u * pair));
    const float2 dm1 = d2_k4_dm_hdr_f2(hdr, (int)(2u * pair + 1u));
    const uint4 qv = *((device const uint4*)(bp + qoff + pair * 32u + hq * 16u));
    const uchar4 b0 = as_type<uchar4>(qv.x), b1 = as_type<uchar4>(qv.y);
    const uchar4 b2 = as_type<uchar4>(qv.z), b3 = as_type<uchar4>(qv.w);
    const uint k_lo = pair * 64u + hq * 16u;
    device const half4* xlo = (device const half4*)(x_blk + k_lo);
    device const half4* xhi = (device const half4*)(x_blk + k_lo + 32u);
    const float4 xl0 = float4(xlo[0]), xl1 = float4(xlo[1]), xl2 = float4(xlo[2]), xl3 = float4(xlo[3]);
    const float4 xh0 = float4(xhi[0]), xh1 = float4(xhi[1]), xh2 = float4(xhi[2]), xh3 = float4(xhi[3]);
    float dl, dh;
    if (!is_q5) {
        dl = (dot(float4(b0 & 0x0Fu), xl0) + dot(float4(b1 & 0x0Fu), xl1))
           + (dot(float4(b2 & 0x0Fu), xl2) + dot(float4(b3 & 0x0Fu), xl3));
        dh = (dot(float4(b0 >> 4),    xh0) + dot(float4(b1 >> 4),    xh1))
           + (dot(float4(b2 >> 4),    xh2) + dot(float4(b3 >> 4),    xh3));
    } else {
        const uint4 qhv = *((device const uint4*)(bp + 16u + hq * 16u));
        const uchar4 h0 = as_type<uchar4>(qhv.x), h1 = as_type<uchar4>(qhv.y);
        const uchar4 h2 = as_type<uchar4>(qhv.z), h3 = as_type<uchar4>(qhv.w);
        dl = (dot(float4((b0 & 0x0Fu) | (((h0 >> sh0) & 1u) << 4)), xl0) + dot(float4((b1 & 0x0Fu) | (((h1 >> sh0) & 1u) << 4)), xl1))
           + (dot(float4((b2 & 0x0Fu) | (((h2 >> sh0) & 1u) << 4)), xl2) + dot(float4((b3 & 0x0Fu) | (((h3 >> sh0) & 1u) << 4)), xl3));
        dh = (dot(float4((b0 >> 4)    | (((h0 >> sh1) & 1u) << 4)), xh0) + dot(float4((b1 >> 4)    | (((h1 >> sh1) & 1u) << 4)), xh1))
           + (dot(float4((b2 >> 4)    | (((h2 >> sh1) & 1u) << 4)), xh2) + dot(float4((b3 >> 4)    | (((h3 >> sh1) & 1u) << 4)), xh3));
    }
    const float4 sxl = (xl0 + xl1) + (xl2 + xl3);
    const float4 sxh = (xh0 + xh1) + (xh2 + xh3);
    return fma(dm0.x, dl, fma(-dm0.y, (sxl.x + sxl.y) + (sxl.z + sxl.w),
           fma(dm1.x, dh, -dm1.y * ((sxh.x + sxh.y) + (sxh.z + sxh.w)))));
}

static inline float d2_dot_q6_K_lane(
    device const uint8_t* bp, device const half* x_blk, uint chunk, uint ql_off, uint qh_off, uint sc_off, uint sh_l, uint sh_h)
{
    const float d = (float)d2_load_half_2b(bp + 208u);
    device const int8_t* scp = (device const int8_t*)(bp + 192u + sc_off);
    const float dl0 = d * (float)scp[0], dl1 = d * (float)scp[1];
    const uint4 lv0 = d2_load_u32x4_2b(bp + ql_off),       hv0 = d2_load_u32x4_2b(bp + qh_off);
    const uint4 lv1 = d2_load_u32x4_2b(bp + ql_off + 16u), hv1 = d2_load_u32x4_2b(bp + qh_off + 16u);
    device const half4* xp = (device const half4*)(x_blk + chunk * 32u);
    float s0 = 0.0f, s1 = 0.0f; float4 sx0 = float4(0.0f), sx1 = float4(0.0f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uchar4 q0 = ((as_type<uchar4>(lv0[j]) >> sh_l) & 0x0Fu) | (((as_type<uchar4>(hv0[j]) >> sh_h) & 0x03u) << 4);
        const uchar4 q1 = ((as_type<uchar4>(lv1[j]) >> sh_l) & 0x0Fu) | (((as_type<uchar4>(hv1[j]) >> sh_h) & 0x03u) << 4);
        const float4 x0 = float4(xp[j]), x1 = float4(xp[4 + j]);
        sx0 += x0; sx1 += x1; s0 += dot(float4(q0), x0); s1 += dot(float4(q1), x1);
    }
    return fma(dl0, fma(-32.0f, (sx0.x + sx0.y) + (sx0.z + sx0.w), s0),
               dl1 * fma(-32.0f, (sx1.x + sx1.y) + (sx1.z + sx1.w), s1));
}

// Generic single-row dot helper (note: NVFP4/MXFP8 use dedicated split-buffer entry points)
static inline float d2_dot_row_f16(
    device const uint8_t* row, device const half* x, uint32_t K, uint32_t dtype, uint lane)
{
    float acc = 0.0f;
    if (dtype == D2_DTYPE_Q4_0) {
        const uint nb = K >> 5;
        for (uint bi = lane; bi < nb; bi += 32u) acc += d2_dot_q4_0_blk(row + (uint64_t)bi * 18ul, (device const half4*)(x + bi * 32u));
    } else if (dtype == D2_DTYPE_Q4_1) {
        const uint nb = K >> 5;
        for (uint bi = lane; bi < nb; bi += 32u) acc += d2_dot_q4_1_blk(row + (uint64_t)bi * 20ul, (device const half4*)(x + bi * 32u));
    } else if (dtype == D2_DTYPE_Q8_0) {
        const uint nb = K >> 5;
        for (uint bi = lane; bi < nb; bi += 32u) acc += d2_dot_q8_0_blk(row + (uint64_t)bi * 34ul, (device const half4*)(x + bi * 32u));
    } else if (dtype == D2_DTYPE_Q4_K || dtype == D2_DTYPE_Q5_K) {
        const uint nb = K >> 8;
        const bool is_q5 = (dtype == D2_DTYPE_Q5_K);
        const uint bsz = is_q5 ? 176u : 144u;
        const uint blk_off = lane >> 3, sub = lane & 7u, pair = sub >> 1, hq = sub & 1u;
        const uint sh0 = 2u * pair, sh1 = sh0 + 1u;
        for (uint bi = blk_off; bi < nb; bi += 4u) {
            acc += d2_dot_q45_K_lane(row + (uint64_t)bi * bsz, x + bi * 256u, pair, hq, sh0, sh1, is_q5);
        }
    } else if (dtype == D2_DTYPE_Q6_K) {
        const uint nb = K >> 8;
        const uint blk_off = lane >> 3, chunk = lane & 7u, nn = chunk >> 2, sub = chunk & 3u;
        const uint sh_l = (sub >> 1) ? 4u : 0u, sh_h = sub * 2u;
        const uint ql_off = nn * 64u + (sub & 1u) * 32u, qh_off = 128u + nn * 32u, sc_off = nn * 8u + sub * 2u;
        for (uint bi = blk_off; bi < nb; bi += 4u) {
            acc += d2_dot_q6_K_lane(row + (uint64_t)bi * 210ul, x + bi * 256u, chunk, ql_off, qh_off, sc_off, sh_l, sh_h);
        }
    } else if (dtype == D2_DTYPE_BF16) {
        const uint k4 = K >> 2;
        device const bfloat4* w4 = (device const bfloat4*)row; device const half4* x4 = (device const half4*)x;
        for (uint i = lane; i < k4; i += 32u) acc += dot(float4(w4[i]), float4(x4[i]));
    } else if (dtype == D2_DTYPE_F16) {
        const uint k4 = K >> 2;
        device const half4* w4 = (device const half4*)row; device const half4* x4 = (device const half4*)x;
        for (uint i = lane; i < k4; i += 32u) acc += dot(float4(w4[i]), float4(x4[i]));
    } else {
        const uint k4 = K >> 2;
        device const float4* w4 = (device const float4*)row; device const half4* x4 = (device const half4*)x;
        for (uint i = lane; i < k4; i += 32u) acc += dot(w4[i], float4(x4[i]));
    }
    return simd_sum(acc);
}

// ---------------------------------------------------------------------------
// 1. M=1 Zero-Branch Specialized GEMV (2 rows/SG, 4 rows/SG, persistent)
// ---------------------------------------------------------------------------
kernel void d2_gemv_q4_0_m1(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tgid * 4u + sgitg) * 2u;
    if (n0 >= args.N) return;
    const bool has_r1 = (n0 + 1u < args.N);
    const uint nb = args.K >> 5;
    const uint64_t rb = (uint64_t)nb * 18ul;
    device const uint8_t* r0 = W + (uint64_t)n0 * rb;
    device const uint8_t* r1 = has_r1 ? (r0 + rb) : r0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint bi = lane; bi < nb; bi += 32u) {
        device const half4* x4 = (device const half4*)(X + bi * 32u);
        device const uint8_t* bp0 = r0 + (uint64_t)bi * 18ul;
        const half d0 = d2_load_half_2b(bp0);
        const half m0 = -8.0h * d0;
        const uint4 q0 = d2_load_u32x4_2b(bp0 + 2u);
        half d1 = 0.0h, m1 = 0.0h; uint4 q1 = uint4(0u);
        if (has_r1) {
            device const uint8_t* bp1 = r1 + (uint64_t)bi * 18ul;
            d1 = d2_load_half_2b(bp1);
            m1 = -8.0h * d1;
            q1 = d2_load_u32x4_2b(bp1 + 2u);
        }
        half s0l = 0.0h, s1l = 0.0h, s0h = 0.0h, s1h = 0.0h;
        // Phase 1: low 16 weights in FP16 ALU (exact w = fma(q, d, -8*d), safe for relu2!)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const half4 xl = x4[j];
            s0l += dot(fma(half4(as_type<uchar4>(q0[j]) & 0x0Fu), d0, m0), xl);
            if (has_r1) s1l += dot(fma(half4(as_type<uchar4>(q1[j]) & 0x0Fu), d1, m1), xl);
        }
        // Phase 2: high 16 weights
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const half4 xh = x4[4 + j];
            s0h += dot(fma(half4(as_type<uchar4>(q0[j]) >> 4), d0, m0), xh);
            if (has_r1) s1h += dot(fma(half4(as_type<uchar4>(q1[j]) >> 4), d1, m1), xh);
        }
        acc0 += (float)s0l + (float)s0h;
        if (has_r1) acc1 += (float)s1l + (float)s1h;
    }
    const float o0 = simd_sum(acc0);
    const float o1 = has_r1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        d2_write_elem(Y_raw, n0, o0, args.relu2_out, args.out_f16);
        if (has_r1) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
    }
}

kernel void d2_gemv_q4_0_m1_r4(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tgid * 4u + sgitg) * 4u;
    if (n0 >= args.N) return;
    const uint nb = args.K >> 5;
    const uint64_t rb = (uint64_t)nb * 18ul;
    device const uint8_t* r0 = W + (uint64_t)n0 * rb;
    device const uint8_t* r1 = W + (uint64_t)min(n0 + 1u, args.N - 1u) * rb;
    device const uint8_t* r2 = W + (uint64_t)min(n0 + 2u, args.N - 1u) * rb;
    device const uint8_t* r3 = W + (uint64_t)min(n0 + 3u, args.N - 1u) * rb;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint bi = lane; bi < nb; bi += 32u) {
        device const half4* x4 = (device const half4*)(X + bi * 32u);
        const uint64_t bo = (uint64_t)bi * 18ul;
        const half d0 = d2_load_half_2b(r0 + bo), d1 = d2_load_half_2b(r1 + bo);
        const half d2 = d2_load_half_2b(r2 + bo), d3 = d2_load_half_2b(r3 + bo);
        const half m0 = -8.0h * d0, m1 = -8.0h * d1, m2 = -8.0h * d2, m3 = -8.0h * d3;
        const uint4 q0 = d2_load_u32x4_2b(r0 + bo + 2u), q1 = d2_load_u32x4_2b(r1 + bo + 2u);
        const uint4 q2 = d2_load_u32x4_2b(r2 + bo + 2u), q3 = d2_load_u32x4_2b(r3 + bo + 2u);
        half s0l = 0.0h, s1l = 0.0h, s2l = 0.0h, s3l = 0.0h;
        half s0h = 0.0h, s1h = 0.0h, s2h = 0.0h, s3h = 0.0h;
        // FP16 ALU phased lo/hi dot: eliminates float4(uchar4), float4(half4), and sx;
        // keeps live registers minimal and stays exact-safe for relu2 activations!
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const half4 xl = x4[j];
            s0l += dot(fma(half4(as_type<uchar4>(q0[j]) & 0x0Fu), d0, m0), xl);
            s1l += dot(fma(half4(as_type<uchar4>(q1[j]) & 0x0Fu), d1, m1), xl);
            s2l += dot(fma(half4(as_type<uchar4>(q2[j]) & 0x0Fu), d2, m2), xl);
            s3l += dot(fma(half4(as_type<uchar4>(q3[j]) & 0x0Fu), d3, m3), xl);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const half4 xh = x4[4 + j];
            s0h += dot(fma(half4(as_type<uchar4>(q0[j]) >> 4), d0, m0), xh);
            s1h += dot(fma(half4(as_type<uchar4>(q1[j]) >> 4), d1, m1), xh);
            s2h += dot(fma(half4(as_type<uchar4>(q2[j]) >> 4), d2, m2), xh);
            s3h += dot(fma(half4(as_type<uchar4>(q3[j]) >> 4), d3, m3), xh);
        }
        acc0 += (float)s0l + (float)s0h;
        acc1 += (float)s1l + (float)s1h;
        acc2 += (float)s2l + (float)s2h;
        acc3 += (float)s3l + (float)s3h;
    }
    const float o0 = simd_sum(acc0), o1 = simd_sum(acc1), o2 = simd_sum(acc2), o3 = simd_sum(acc3);
    if (lane == 0u) {
        d2_write_elem(Y_raw, n0 + 0u, o0, args.relu2_out, args.out_f16);
        if (n0 + 1u < args.N) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
        if (n0 + 2u < args.N) d2_write_elem(Y_raw, n0 + 2u, o2, args.relu2_out, args.out_f16);
        if (n0 + 3u < args.N) d2_write_elem(Y_raw, n0 + 3u, o3, args.relu2_out, args.out_f16);
    }
}

kernel void d2_gemv_q4_1_m1(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tgid * 4u + sgitg) * 2u;
    if (n0 >= args.N) return;
    const bool has_r1 = (n0 + 1u < args.N);
    const uint nb = args.K >> 5;
    const uint64_t rb = (uint64_t)nb * 20ul;
    device const uint8_t* r0 = W + (uint64_t)n0 * rb;
    device const uint8_t* r1 = has_r1 ? (r0 + rb) : r0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint bi = lane; bi < nb; bi += 32u) {
        device const half4* x4 = (device const half4*)(X + bi * 32u);
        acc0 += d2_dot_q4_1_blk(r0 + (uint64_t)bi * 20ul, x4);
        if (has_r1) acc1 += d2_dot_q4_1_blk(r1 + (uint64_t)bi * 20ul, x4);
    }
    const float o0 = simd_sum(acc0);
    const float o1 = has_r1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        d2_write_elem(Y_raw, n0, o0, args.relu2_out, args.out_f16);
        if (has_r1) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
    }
}

kernel void d2_gemv_q8_0_m1(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tgid * 4u + sgitg) * 2u;
    if (n0 >= args.N) return;
    const bool has_r1 = (n0 + 1u < args.N);
    const uint nb = args.K >> 5;
    const uint64_t rb = (uint64_t)nb * 34ul;
    device const uint8_t* r0 = W + (uint64_t)n0 * rb;
    device const uint8_t* r1 = has_r1 ? (r0 + rb) : r0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint bi = lane; bi < nb; bi += 32u) {
        device const half4* x4 = (device const half4*)(X + bi * 32u);
        acc0 += d2_dot_q8_0_blk(r0 + (uint64_t)bi * 34ul, x4);
        if (has_r1) acc1 += d2_dot_q8_0_blk(r1 + (uint64_t)bi * 34ul, x4);
    }
    const float o0 = simd_sum(acc0);
    const float o1 = has_r1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        d2_write_elem(Y_raw, n0, o0, args.relu2_out, args.out_f16);
        if (has_r1) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
    }
}

kernel void d2_gemv_q8_0_m1_r4(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tgid * 4u + sgitg) * 4u;
    if (n0 >= args.N) return;
    const uint nb = args.K >> 5;
    const uint64_t rb = (uint64_t)nb * 34ul;
    device const uint8_t* rows[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int r = 0; r < 4; ++r) rows[r] = W + (uint64_t)min(n0 + (uint)r, args.N - 1u) * rb;
    for (uint bi = lane; bi < nb; bi += 32u) {
        device const half4* x4 = (device const half4*)(X + bi * 32u);
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[r] += d2_dot_q8_0_blk(rows[r] + (uint64_t)bi * 34ul, x4);
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float o = simd_sum(acc[r]);
        if (lane == 0u && n0 + (uint)r < args.N) d2_write_elem(Y_raw, n0 + (uint)r, o, args.relu2_out, args.out_f16);
    }
}

kernel void d2_gemv_q4_K_m1(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tgid * 4u + sgitg) * 2u;
    if (n0 >= args.N) return;
    const bool has_r1 = (n0 + 1u < args.N);
    const uint nb = args.K >> 8;
    const uint64_t rb = (uint64_t)nb * 144ul;
    const uint blk_off = lane >> 3, sub = lane & 7u, pair = sub >> 1, hq = sub & 1u;
    device const uint8_t* r0 = W + (uint64_t)n0 * rb;
    device const uint8_t* r1 = has_r1 ? (r0 + rb) : r0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint bi = blk_off; bi < nb; bi += 4u) {
        device const half* xb = X + bi * 256u;
        acc0 += d2_dot_q45_K_lane(r0 + (uint64_t)bi * 144ul, xb, pair, hq, 0u, 0u, false);
        if (has_r1) acc1 += d2_dot_q45_K_lane(r1 + (uint64_t)bi * 144ul, xb, pair, hq, 0u, 0u, false);
    }
    const float o0 = simd_sum(acc0);
    const float o1 = has_r1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        d2_write_elem(Y_raw, n0, o0, args.relu2_out, args.out_f16);
        if (has_r1) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
    }
}

kernel void d2_gemv_q5_K_m1(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tgid * 4u + sgitg) * 2u;
    if (n0 >= args.N) return;
    const bool has_r1 = (n0 + 1u < args.N);
    const uint nb = args.K >> 8;
    const uint64_t rb = (uint64_t)nb * 176ul;
    const uint blk_off = lane >> 3, sub = lane & 7u, pair = sub >> 1, hq = sub & 1u;
    const uint sh0 = 2u * pair, sh1 = sh0 + 1u;
    device const uint8_t* r0 = W + (uint64_t)n0 * rb;
    device const uint8_t* r1 = has_r1 ? (r0 + rb) : r0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint bi = blk_off; bi < nb; bi += 4u) {
        device const half* xb = X + bi * 256u;
        acc0 += d2_dot_q45_K_lane(r0 + (uint64_t)bi * 176ul, xb, pair, hq, sh0, sh1, true);
        if (has_r1) acc1 += d2_dot_q45_K_lane(r1 + (uint64_t)bi * 176ul, xb, pair, hq, sh0, sh1, true);
    }
    const float o0 = simd_sum(acc0);
    const float o1 = has_r1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        d2_write_elem(Y_raw, n0, o0, args.relu2_out, args.out_f16);
        if (has_r1) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
    }
}

kernel void d2_gemv_q6_K_m1(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tgid * 4u + sgitg) * 2u;
    if (n0 >= args.N) return;
    const bool has_r1 = (n0 + 1u < args.N);
    const uint nb = args.K >> 8;
    const uint64_t rb = (uint64_t)nb * 210ul;
    const uint blk_off = lane >> 3, chunk = lane & 7u, nn = chunk >> 2, sub = chunk & 3u;
    const uint sh_l = (sub >> 1) ? 4u : 0u, sh_h = sub * 2u;
    const uint ql_off = nn * 64u + (sub & 1u) * 32u, qh_off = 128u + nn * 32u, sc_off = nn * 8u + sub * 2u;
    device const uint8_t* r0 = W + (uint64_t)n0 * rb;
    device const uint8_t* r1 = has_r1 ? (r0 + rb) : r0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint bi = blk_off; bi < nb; bi += 4u) {
        device const half* xb = X + bi * 256u;
        acc0 += d2_dot_q6_K_lane(r0 + (uint64_t)bi * 210ul, xb, chunk, ql_off, qh_off, sc_off, sh_l, sh_h);
        if (has_r1) acc1 += d2_dot_q6_K_lane(r1 + (uint64_t)bi * 210ul, xb, chunk, ql_off, qh_off, sc_off, sh_l, sh_h);
    }
    const float o0 = simd_sum(acc0);
    const float o1 = has_r1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        d2_write_elem(Y_raw, n0, o0, args.relu2_out, args.out_f16);
        if (has_r1) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
    }
}

kernel void d2_gemv_bf16_m1(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tgid * 4u + sgitg) * 2u;
    if (n0 >= args.N) return;
    const bool has_r1 = (n0 + 1u < args.N);
    const uint k4 = args.K >> 2;
    device const bfloat4* r0 = (device const bfloat4*)W + (uint64_t)n0 * k4;
    device const bfloat4* r1 = has_r1 ? (r0 + k4) : r0;
    device const half4*   x4 = (device const half4*)X;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        const float4 xf = float4(x4[i]);
        acc0 += dot(float4(r0[i]), xf);
        if (has_r1) acc1 += dot(float4(r1[i]), xf);
    }
    const float o0 = simd_sum(acc0);
    const float o1 = has_r1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        d2_write_elem(Y_raw, n0, o0, args.relu2_out, args.out_f16);
        if (has_r1) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
    }
}

kernel void d2_gemv_bf16_m1_r4(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tgid * 4u + sgitg) * 4u;
    if (n0 >= args.N) return;
    const uint k4 = args.K >> 2;
    device const bfloat4* rows[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int r = 0; r < 4; ++r) rows[r] = (device const bfloat4*)W + (uint64_t)min(n0 + (uint)r, args.N - 1u) * k4;
    device const half4* x4 = (device const half4*)X;
    for (uint i = lane; i < k4; i += 32u) {
        const float4 xf = float4(x4[i]);
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[r] += dot(float4(rows[r][i]), xf);
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float o = simd_sum(acc[r]);
        if (lane == 0u && n0 + (uint)r < args.N) d2_write_elem(Y_raw, n0 + (uint)r, o, args.relu2_out, args.out_f16);
    }
}

kernel void d2_gemv_f16_m1(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tgid * 4u + sgitg) * 2u;
    if (n0 >= args.N) return;
    const bool has_r1 = (n0 + 1u < args.N);
    const uint k4 = args.K >> 2;
    device const half4* r0 = (device const half4*)W + (uint64_t)n0 * k4;
    device const half4* r1 = has_r1 ? (r0 + k4) : r0;
    device const half4* x4 = (device const half4*)X;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        const float4 xf = float4(x4[i]);
        acc0 += dot(float4(r0[i]), xf);
        if (has_r1) acc1 += dot(float4(r1[i]), xf);
    }
    const float o0 = simd_sum(acc0);
    const float o1 = has_r1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        d2_write_elem(Y_raw, n0, o0, args.relu2_out, args.out_f16);
        if (has_r1) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
    }
}

// Split-buffer W4A16_NVFP4 M=1 GEMV (W_packed U8 [N,K/2], W_scale F8_E4M3 [N,K/16], args.ws2 F32)
kernel void d2_gemv_nvfp4_m1(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    device const uint8_t* W_scale [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tgid * 4u + sgitg) * 2u;
    if (n0 >= args.N) return;
    const bool has_r1 = (n0 + 1u < args.N);
    const uint nb = args.K >> 5;
    const uint64_t rb = (uint64_t)nb * 16ul;
    const uint64_t sb = (uint64_t)nb * 2ul;
    device const uint8_t* r0 = W + (uint64_t)n0 * rb;
    device const uint8_t* r1 = has_r1 ? (r0 + rb) : r0;
    device const uint8_t* s0 = W_scale + (uint64_t)n0 * sb;
    device const uint8_t* s1 = has_r1 ? (s0 + sb) : s0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint bi = lane; bi < nb; bi += 32u) {
        device const half4* x4 = (device const half4*)(X + bi * 32u);
        acc0 += d2_dot_nvfp4_32(r0 + (uint64_t)bi * 16ul, s0 + (uint64_t)bi * 2ul, x4);
        if (has_r1) acc1 += d2_dot_nvfp4_32(r1 + (uint64_t)bi * 16ul, s1 + (uint64_t)bi * 2ul, x4);
    }
    const float g = 128.0f * args.ws2;
    const float o0 = simd_sum(acc0) * g;
    const float o1 = has_r1 ? (simd_sum(acc1) * g) : 0.0f;
    if (lane == 0u) {
        d2_write_elem(Y_raw, n0, o0, args.relu2_out, args.out_f16);
        if (has_r1) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
    }
}

// Split-buffer MXFP8 M=1 GEMV (W_e4m3 [N,K], W_scale U8 E8M0 [N,K/32])
kernel void d2_gemv_mxfp8_m1(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    device const uint8_t* W_scale [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tgid * 4u + sgitg) * 2u;
    if (n0 >= args.N) return;
    const bool has_r1 = (n0 + 1u < args.N);
    const uint nb = args.K >> 5;
    const uint64_t rb = (uint64_t)nb * 32ul;
    device const uint8_t* r0 = W + (uint64_t)n0 * rb;
    device const uint8_t* r1 = has_r1 ? (r0 + rb) : r0;
    device const uint8_t* s0 = W_scale + (uint64_t)n0 * nb;
    device const uint8_t* s1 = has_r1 ? (s0 + nb) : s0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint bi = lane; bi < nb; bi += 32u) {
        device const half4* x4 = (device const half4*)(X + bi * 32u);
        acc0 += d2_dot_mxfp8_32(r0 + (uint64_t)bi * 32ul, s0[bi], x4);
        if (has_r1) acc1 += d2_dot_mxfp8_32(r1 + (uint64_t)bi * 32ul, s1[bi], x4);
    }
    const float o0 = simd_sum(acc0);
    const float o1 = has_r1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        d2_write_elem(Y_raw, n0, o0, args.relu2_out, args.out_f16);
        if (has_r1) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
    }
}

kernel void d2_gemv_m1(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]])
{
    const uint n = tgid * 4u + sgitg;
    if (n >= args.N) return;
    const uint64_t rb = d2_row_bytes(args.dtype, args.K);
    float s = d2_dot_row_f16(W + (uint64_t)n * rb, X, args.K, args.dtype, tiisg);
    if (tiisg == 0u) d2_write_elem(Y_raw, n, s, args.relu2_out, args.out_f16);
}

kernel void d2_gemv_smalln_m1(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= args.N) return;
    const uint64_t rb = d2_row_bytes(args.dtype, args.K);
    float s = d2_dot_row_f16(W + (uint64_t)tgid * rb, X, args.K, args.dtype, lane);
    if (lane == 0u) d2_write_elem(Y_raw, tgid, s, args.relu2_out, args.out_f16);
}

// Zero-branch small-N M=1 GEMV (1 SG/row for a_proj N=96, b_proj N=288, q_proj N=512)
kernel void d2_gemv_q4_0_smalln_m1(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= args.N) return;
    const uint nb = args.K >> 5;
    device const uint8_t* row = W + (uint64_t)tgid * (uint64_t)nb * 18ul;
    float acc = 0.0f;
    for (uint bi = lane; bi < nb; bi += 32u) {
        device const half4* x4 = (device const half4*)(X + bi * 32u);
        device const uint8_t* bp = row + (uint64_t)bi * 18ul;
        const half d = d2_load_half_2b(bp);
        const half m = -8.0h * d;
        const uint4 qv = d2_load_u32x4_2b(bp + 2u);
        half sl = 0.0h, sh = 0.0h;
        #pragma unroll
        for (int j = 0; j < 4; ++j) sl += dot(fma(half4(as_type<uchar4>(qv[j]) & 0x0Fu), d, m), x4[j]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) sh += dot(fma(half4(as_type<uchar4>(qv[j]) >> 4), d, m), x4[4 + j]);
        acc += (float)sl + (float)sh;
    }
    const float o = simd_sum(acc);
    if (lane == 0u) d2_write_elem(Y_raw, tgid, o, args.relu2_out, args.out_f16);
}

kernel void d2_gemv_q8_0_smalln_m1(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= args.N) return;
    const uint nb = args.K >> 5;
    device const uint8_t* row = W + (uint64_t)tgid * (uint64_t)nb * 34ul;
    float acc = 0.0f;
    for (uint bi = lane; bi < nb; bi += 32u) {
        acc += d2_dot_q8_0_blk(row + (uint64_t)bi * 34ul, (device const half4*)(X + bi * 32u));
    }
    const float o = simd_sum(acc);
    if (lane == 0u) d2_write_elem(Y_raw, tgid, o, args.relu2_out, args.out_f16);
}

kernel void d2_gemv_bf16_smalln_m1(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= args.N) return;
    const uint k4 = args.K >> 2;
    device const bfloat4* r = (device const bfloat4*)W + (uint64_t)tgid * k4;
    device const half4* x4 = (device const half4*)X;
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) acc += dot(float4(r[i]), float4(x4[i]));
    const float o = simd_sum(acc);
    if (lane == 0u) d2_write_elem(Y_raw, tgid, o, args.relu2_out, args.out_f16);
}

// ---------------------------------------------------------------------------
// 1b. Fused M=1 Decode Launch-Elimination Kernels (zero weight repacking!):
//     - d2_loop_ad_up_add_{q4_0,q8_0,bf16}_m1: fuses mul_gate + ad_up (K=256)
//       + add_f16 into 1 launch (eliminates 220 launches/tok & 75% idle lanes!).
//     - d2_gdp_proj6_q4_0_m1: fuses z+v+k+q+b+a into 1 launch/layer (265 fewer!).
//     - d2_attn_qkv_q4_0_m1: fuses attn_q+k+v into 1 launch/layer (30 fewer!).
// ---------------------------------------------------------------------------
struct D2GdpProj6Args {
    uint32_t K;
    uint32_t Nz, Nv, Nk, Nq, Nb, Na;
    uint32_t _pad;
};

struct D2AttnQkvArgs {
    uint32_t K;
    uint32_t Nq, Nk, Nv;
};

static inline void d2_q4_0_r4_direct(
    device const uint8_t* W, device const half* X, device float* Y,
    uint n0, uint N, uint nb, uint lane)
{
    const uint64_t rb = (uint64_t)nb * 18ul;
    device const uint8_t* r0 = W + (uint64_t)n0 * rb;
    device const uint8_t* r1 = W + (uint64_t)min(n0 + 1u, N - 1u) * rb;
    device const uint8_t* r2 = W + (uint64_t)min(n0 + 2u, N - 1u) * rb;
    device const uint8_t* r3 = W + (uint64_t)min(n0 + 3u, N - 1u) * rb;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint bi = lane; bi < nb; bi += 32u) {
        device const half4* x4 = (device const half4*)(X + bi * 32u);
        const uint64_t bo = (uint64_t)bi * 18ul;
        const half d0 = d2_load_half_2b(r0 + bo), d1 = d2_load_half_2b(r1 + bo);
        const half d2 = d2_load_half_2b(r2 + bo), d3 = d2_load_half_2b(r3 + bo);
        const half m0 = -8.0h * d0, m1 = -8.0h * d1, m2 = -8.0h * d2, m3 = -8.0h * d3;
        const uint4 q0 = d2_load_u32x4_2b(r0 + bo + 2u), q1 = d2_load_u32x4_2b(r1 + bo + 2u);
        const uint4 q2 = d2_load_u32x4_2b(r2 + bo + 2u), q3 = d2_load_u32x4_2b(r3 + bo + 2u);
        half s0l = 0.0h, s1l = 0.0h, s2l = 0.0h, s3l = 0.0h;
        half s0h = 0.0h, s1h = 0.0h, s2h = 0.0h, s3h = 0.0h;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const half4 xl = x4[j];
            s0l += dot(fma(half4(as_type<uchar4>(q0[j]) & 0x0Fu), d0, m0), xl);
            s1l += dot(fma(half4(as_type<uchar4>(q1[j]) & 0x0Fu), d1, m1), xl);
            s2l += dot(fma(half4(as_type<uchar4>(q2[j]) & 0x0Fu), d2, m2), xl);
            s3l += dot(fma(half4(as_type<uchar4>(q3[j]) & 0x0Fu), d3, m3), xl);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const half4 xh = x4[4 + j];
            s0h += dot(fma(half4(as_type<uchar4>(q0[j]) >> 4), d0, m0), xh);
            s1h += dot(fma(half4(as_type<uchar4>(q1[j]) >> 4), d1, m1), xh);
            s2h += dot(fma(half4(as_type<uchar4>(q2[j]) >> 4), d2, m2), xh);
            s3h += dot(fma(half4(as_type<uchar4>(q3[j]) >> 4), d3, m3), xh);
        }
        acc0 += (float)s0l + (float)s0h;
        acc1 += (float)s1l + (float)s1h;
        acc2 += (float)s2l + (float)s2h;
        acc3 += (float)s3l + (float)s3h;
    }
    const float o0 = simd_sum(acc0), o1 = simd_sum(acc1), o2 = simd_sum(acc2), o3 = simd_sum(acc3);
    if (lane == 0u) {
        Y[n0 + 0u] = o0;
        if (n0 + 1u < N) Y[n0 + 1u] = o1;
        if (n0 + 2u < N) Y[n0 + 2u] = o2;
        if (n0 + 3u < N) Y[n0 + 3u] = o3;
    }
}

// 6-way fused GDP input projections (z, v, k, q, b, a) in Q4_0 for M=1 (K <= 4096).
// Zero TG memory / zero barriers: 6 KiB X is L1-resident across all 4 SGs!
// Grid: (sum(ceil(Ni/16)), 1, 1) -> (920, 1, 1) for Dory 2.0. TG: (128, 1, 1).
kernel void d2_gdp_proj6_q4_0_m1(
    device const uint8_t* Wz [[buffer(0)]],  device const uint8_t* Wv [[buffer(1)]],
    device const uint8_t* Wk [[buffer(2)]],  device const uint8_t* Wq [[buffer(3)]],
    device const uint8_t* Wb [[buffer(4)]],  device const uint8_t* Wa [[buffer(5)]],
    device const half*    X  [[buffer(6)]],
    device float*         Yz [[buffer(7)]],  device float*         Yv [[buffer(8)]],
    device float*         Yk [[buffer(9)]],  device float*         Yq [[buffer(10)]],
    device float*         Yb [[buffer(11)]], device float*         Ya [[buffer(12)]],
    constant D2GdpProj6Args& a [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint gz = (a.Nz + 15u) >> 4, gv = (a.Nv + 15u) >> 4, gk = (a.Nk + 15u) >> 4;
    const uint gq = (a.Nq + 15u) >> 4, gb = (a.Nb + 15u) >> 4;
    device const uint8_t* W = Wa; device float* Y = Ya; uint N = a.Na; uint local_tg = tgid;
    if (tgid < gz)                          { W = Wz; Y = Yz; N = a.Nz; local_tg = tgid; }
    else if (tgid < gz + gv)                { W = Wv; Y = Yv; N = a.Nv; local_tg = tgid - gz; }
    else if (tgid < gz + gv + gk)           { W = Wk; Y = Yk; N = a.Nk; local_tg = tgid - gz - gv; }
    else if (tgid < gz + gv + gk + gq)      { W = Wq; Y = Yq; N = a.Nq; local_tg = tgid - gz - gv - gk; }
    else if (tgid < gz + gv + gk + gq + gb) { W = Wb; Y = Yb; N = a.Nb; local_tg = tgid - gz - gv - gk - gq; }
    else                                    { local_tg = tgid - gz - gv - gk - gq - gb; }

    const uint n0 = (local_tg * 4u + sgitg) * 4u;
    if (n0 < N) d2_q4_0_r4_direct(W, X, Y, n0, N, a.K >> 5, lane);
}

// 3-way fused Attention QKV projections in Q4_0 for M=1 (K <= 4096).
// Zero TG memory / zero barriers: 6 KiB X is L1-resident across all 4 SGs!
// Grid: (ceil(Nq/16)+ceil(Nk/16)+ceil(Nv/16), 1, 1) -> (320, 1, 1). TG: (128, 1, 1).
kernel void d2_attn_qkv_q4_0_m1(
    device const uint8_t* Wq [[buffer(0)]], device const uint8_t* Wk [[buffer(1)]],
    device const uint8_t* Wv [[buffer(2)]], device const half*    X  [[buffer(3)]],
    device float*         Yq [[buffer(4)]], device float*         Yk [[buffer(5)]],
    device float*         Yv [[buffer(6)]], constant D2AttnQkvArgs& a [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint gq = (a.Nq + 15u) >> 4, gk = (a.Nk + 15u) >> 4;
    device const uint8_t* W = Wv; device float* Y = Yv; uint N = a.Nv; uint local_tg = tgid;
    if (tgid < gq)           { W = Wq; Y = Yq; N = a.Nq; local_tg = tgid; }
    else if (tgid < gq + gk) { W = Wk; Y = Yk; N = a.Nk; local_tg = tgid - gq; }
    else                     { local_tg = tgid - gq - gk; }

    const uint n0 = (local_tg * 4u + sgitg) * 4u;
    if (n0 < N) d2_q4_0_r4_direct(W, X, Y, n0, N, a.K >> 5, lane);
}

// Fused loop adapter gate + ad_up (K=256) + residual add -> float y & half y_f16 (M=1).
// 4 rows/SG (8 lanes/row = 8 blocks of 32 weights = 256 -> 100% lane utilization vs 25%!).
// Grid: (ceil(N/16), 1, 1) -> (192, 1, 1) for N=3072. TG: (128, 1, 1).
kernel void d2_loop_ad_up_add_q4_0_m1(
    device const uint8_t* W    [[buffer(0)]],
    device const float*   x_r  [[buffer(1)]],
    device const float*   gate [[buffer(2)]],
    device float*         y    [[buffer(3)]],
    device half*          y_h  [[buffer(4)]],
    constant D2GemvArgs&  args [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (args.K != 256u) return;
    threadgroup half x_tg[256]; // 512 B
    const uint tid = sgitg * 32u + lane;
    x_tg[tid]        = (half)(x_r[tid]        * gate[tid]);
    x_tg[tid + 128u] = (half)(x_r[tid + 128u] * gate[tid + 128u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r_in_sg = lane >> 3;      // 0..3
    const uint bi      = lane & 7u;      // 0..7 (exact 8 Q4_0 blocks for K=256!)
    const uint n = (tgid * 4u + sgitg) * 4u + r_in_sg;
    if (n < args.N) {
        device const uint8_t* bp = W + (uint64_t)n * (8ul * 18ul) + (uint64_t)bi * 18ul;
        const half d = d2_load_half_2b(bp);
        const half m = -8.0h * d;
        const uint4 qv = d2_load_u32x4_2b(bp + 2u);
        threadgroup const half4* x4 = (threadgroup const half4*)(x_tg + bi * 32u);
        half sl = 0.0h, sh = 0.0h;
        #pragma unroll
        for (int j = 0; j < 4; ++j) sl += dot(fma(half4(as_type<uchar4>(qv[j]) & 0x0Fu), d, m), x4[j]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) sh += dot(fma(half4(as_type<uchar4>(qv[j]) >> 4), d, m), x4[4 + j]);
        float val = (float)sl + (float)sh;
        val += simd_shuffle_xor(val, 1u);
        val += simd_shuffle_xor(val, 2u);
        val += simd_shuffle_xor(val, 4u);
        if (bi == 0u) {
            const float out = y[n] + val;
            y[n] = out;
            y_h[n] = (half)out;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void d2_loop_ad_up_add_q8_0_m1(
    device const uint8_t* W    [[buffer(0)]],
    device const float*   x_r  [[buffer(1)]],
    device const float*   gate [[buffer(2)]],
    device float*         y    [[buffer(3)]],
    device half*          y_h  [[buffer(4)]],
    constant D2GemvArgs&  args [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (args.K != 256u) return;
    threadgroup half x_tg[256];
    const uint tid = sgitg * 32u + lane;
    x_tg[tid]        = (half)(x_r[tid]        * gate[tid]);
    x_tg[tid + 128u] = (half)(x_r[tid + 128u] * gate[tid + 128u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r_in_sg = lane >> 3, bi = lane & 7u;
    const uint n = (tgid * 4u + sgitg) * 4u + r_in_sg;
    if (n < args.N) {
        device const uint8_t* bp = W + (uint64_t)n * (8ul * 34ul) + (uint64_t)bi * 34ul;
        const float d = (float)d2_load_half_2b(bp);
        device const packed_ushort4* u = (device const packed_ushort4*)(bp + 2u);
        threadgroup const half4* x4 = (threadgroup const half4*)(x_tg + bi * 32u);
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const ushort4 v = ushort4(u[j]);
            s += dot(float4(as_type<char4>(v.xy)), float4(x4[2 * j + 0]));
            s += dot(float4(as_type<char4>(v.zw)), float4(x4[2 * j + 1]));
        }
        float val = d * s;
        val += simd_shuffle_xor(val, 1u);
        val += simd_shuffle_xor(val, 2u);
        val += simd_shuffle_xor(val, 4u);
        if (bi == 0u) {
            const float out = y[n] + val;
            y[n] = out;
            y_h[n] = (half)out;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void d2_loop_ad_up_add_bf16_m1(
    device const uint8_t* W    [[buffer(0)]],
    device const float*   x_r  [[buffer(1)]],
    device const float*   gate [[buffer(2)]],
    device float*         y    [[buffer(3)]],
    device half*          y_h  [[buffer(4)]],
    constant D2GemvArgs&  args [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (args.K != 256u) return;
    threadgroup half x_tg[256];
    const uint tid = sgitg * 32u + lane;
    x_tg[tid]        = (half)(x_r[tid]        * gate[tid]);
    x_tg[tid + 128u] = (half)(x_r[tid + 128u] * gate[tid + 128u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r_in_sg = lane >> 3, bi = lane & 7u;
    const uint n = (tgid * 4u + sgitg) * 4u + r_in_sg;
    if (n < args.N) {
        device const bfloat4* w4 = (device const bfloat4*)W + (uint64_t)n * 64ul + (uint64_t)bi * 8ul;
        threadgroup const half4* x4 = (threadgroup const half4*)(x_tg + bi * 32u);
        float val = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) val += dot(float4(w4[j]), float4(x4[j]));
        val += simd_shuffle_xor(val, 1u);
        val += simd_shuffle_xor(val, 2u);
        val += simd_shuffle_xor(val, 4u);
        if (bi == 0u) {
            const float out = y[n] + val;
            y[n] = out;
            y_h[n] = (half)out;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Persistent 256-TG x 8-SG (2 rows/SG) M=1 GEMV (Q4_0, Q4_K, Q6_K, BF16, NVFP4, MXFP8)
kernel void d2_gemv_q4_0_m1_persist(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint n_sg [[simdgroups_per_threadgroup]],
    uint n_tg [[threadgroups_per_grid]])
{
    const uint nb = args.K >> 5;
    const uint64_t rb = (uint64_t)nb * 18ul;
    const uint step = n_tg * n_sg * 2u;
    for (uint n0 = (tgid * n_sg + sgitg) * 2u; n0 < args.N; n0 += step) {
        const bool has_r1 = (n0 + 1u < args.N);
        device const uint8_t* r0 = W + (uint64_t)n0 * rb;
        device const uint8_t* r1 = has_r1 ? (r0 + rb) : r0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint bi = lane; bi < nb; bi += 32u) {
            device const half4* x4 = (device const half4*)(X + bi * 32u);
            device const uint8_t* bp0 = r0 + (uint64_t)bi * 18ul;
            const half d0 = d2_load_half_2b(bp0);
            const half m0 = -8.0h * d0;
            const uint4 q0 = d2_load_u32x4_2b(bp0 + 2u);
            half d1 = 0.0h, m1 = 0.0h; uint4 q1 = uint4(0u);
            if (has_r1) {
                device const uint8_t* bp1 = r1 + (uint64_t)bi * 18ul;
                d1 = d2_load_half_2b(bp1);
                m1 = -8.0h * d1;
                q1 = d2_load_u32x4_2b(bp1 + 2u);
            }
            half s0l = 0.0h, s1l = 0.0h, s0h = 0.0h, s1h = 0.0h;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const half4 xl = x4[j];
                s0l += dot(fma(half4(as_type<uchar4>(q0[j]) & 0x0Fu), d0, m0), xl);
                if (has_r1) s1l += dot(fma(half4(as_type<uchar4>(q1[j]) & 0x0Fu), d1, m1), xl);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const half4 xh = x4[4 + j];
                s0h += dot(fma(half4(as_type<uchar4>(q0[j]) >> 4), d0, m0), xh);
                if (has_r1) s1h += dot(fma(half4(as_type<uchar4>(q1[j]) >> 4), d1, m1), xh);
            }
            acc0 += (float)s0l + (float)s0h;
            if (has_r1) acc1 += (float)s1l + (float)s1h;
        }
        const float o0 = simd_sum(acc0);
        const float o1 = has_r1 ? simd_sum(acc1) : 0.0f;
        if (lane == 0u) {
            d2_write_elem(Y_raw, n0, o0, args.relu2_out, args.out_f16);
            if (has_r1) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
        }
    }
}

kernel void d2_gemv_bf16_m1_persist(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint n_sg [[simdgroups_per_threadgroup]],
    uint n_tg [[threadgroups_per_grid]])
{
    const uint k4 = args.K >> 2;
    const uint step = n_tg * n_sg * 2u;
    device const half4* x4 = (device const half4*)X;
    for (uint n0 = (tgid * n_sg + sgitg) * 2u; n0 < args.N; n0 += step) {
        const bool has_r1 = (n0 + 1u < args.N);
        device const bfloat4* r0 = (device const bfloat4*)W + (uint64_t)n0 * k4;
        device const bfloat4* r1 = has_r1 ? (r0 + k4) : r0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint i = lane; i < k4; i += 32u) {
            const float4 xf = float4(x4[i]);
            acc0 += dot(float4(r0[i]), xf);
            if (has_r1) acc1 += dot(float4(r1[i]), xf);
        }
        const float o0 = simd_sum(acc0);
        const float o1 = has_r1 ? simd_sum(acc1) : 0.0f;
        if (lane == 0u) {
            d2_write_elem(Y_raw, n0, o0, args.relu2_out, args.out_f16);
            if (has_r1) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
        }
    }
}

kernel void d2_gemv_q4_K_m1_persist(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint n_sg [[simdgroups_per_threadgroup]],
    uint n_tg [[threadgroups_per_grid]])
{
    const uint nb = args.K >> 8;
    const uint64_t rb = (uint64_t)nb * 144ul;
    const uint step = n_tg * n_sg * 2u;
    const uint blk_off = lane >> 3, sub = lane & 7u, pair = sub >> 1, hq = sub & 1u;
    for (uint n0 = (tgid * n_sg + sgitg) * 2u; n0 < args.N; n0 += step) {
        const bool has_r1 = (n0 + 1u < args.N);
        device const uint8_t* r0 = W + (uint64_t)n0 * rb;
        device const uint8_t* r1 = has_r1 ? (r0 + rb) : r0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint bi = blk_off; bi < nb; bi += 4u) {
            device const half* xb = X + bi * 256u;
            acc0 += d2_dot_q45_K_lane(r0 + (uint64_t)bi * 144ul, xb, pair, hq, 0u, 0u, false);
            if (has_r1) acc1 += d2_dot_q45_K_lane(r1 + (uint64_t)bi * 144ul, xb, pair, hq, 0u, 0u, false);
        }
        const float o0 = simd_sum(acc0);
        const float o1 = has_r1 ? simd_sum(acc1) : 0.0f;
        if (lane == 0u) {
            d2_write_elem(Y_raw, n0, o0, args.relu2_out, args.out_f16);
            if (has_r1) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
        }
    }
}

kernel void d2_gemv_q6_K_m1_persist(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint n_sg [[simdgroups_per_threadgroup]],
    uint n_tg [[threadgroups_per_grid]])
{
    const uint nb = args.K >> 8;
    const uint64_t rb = (uint64_t)nb * 210ul;
    const uint step = n_tg * n_sg * 2u;
    const uint blk_off = lane >> 3, chunk = lane & 7u, nn = chunk >> 2, sub = chunk & 3u;
    const uint sh_l = (sub >> 1) ? 4u : 0u, sh_h = sub * 2u;
    const uint ql_off = nn * 64u + (sub & 1u) * 32u, qh_off = 128u + nn * 32u, sc_off = nn * 8u + sub * 2u;
    for (uint n0 = (tgid * n_sg + sgitg) * 2u; n0 < args.N; n0 += step) {
        const bool has_r1 = (n0 + 1u < args.N);
        device const uint8_t* r0 = W + (uint64_t)n0 * rb;
        device const uint8_t* r1 = has_r1 ? (r0 + rb) : r0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint bi = blk_off; bi < nb; bi += 4u) {
            device const half* xb = X + bi * 256u;
            acc0 += d2_dot_q6_K_lane(r0 + (uint64_t)bi * 210ul, xb, chunk, ql_off, qh_off, sc_off, sh_l, sh_h);
            if (has_r1) acc1 += d2_dot_q6_K_lane(r1 + (uint64_t)bi * 210ul, xb, chunk, ql_off, qh_off, sc_off, sh_l, sh_h);
        }
        const float o0 = simd_sum(acc0);
        const float o1 = has_r1 ? simd_sum(acc1) : 0.0f;
        if (lane == 0u) {
            d2_write_elem(Y_raw, n0, o0, args.relu2_out, args.out_f16);
            if (has_r1) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
        }
    }
}

kernel void d2_gemv_nvfp4_m1_persist(
    device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
    device void* Y_raw [[buffer(2)]], constant D2GemvArgs& args [[buffer(3)]],
    device const uint8_t* W_scale [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint n_sg [[simdgroups_per_threadgroup]],
    uint n_tg [[threadgroups_per_grid]])
{
    const uint nb = args.K >> 5;
    const uint64_t rb = (uint64_t)nb * 16ul;
    const uint64_t sb = (uint64_t)nb * 2ul;
    const uint step = n_tg * n_sg * 2u;
    const float g = 128.0f * args.ws2;
    for (uint n0 = (tgid * n_sg + sgitg) * 2u; n0 < args.N; n0 += step) {
        const bool has_r1 = (n0 + 1u < args.N);
        device const uint8_t* r0 = W + (uint64_t)n0 * rb;
        device const uint8_t* r1 = has_r1 ? (r0 + rb) : r0;
        device const uint8_t* s0 = W_scale + (uint64_t)n0 * sb;
        device const uint8_t* s1 = has_r1 ? (s0 + sb) : s0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint bi = lane; bi < nb; bi += 32u) {
            device const half4* x4 = (device const half4*)(X + bi * 32u);
            acc0 += d2_dot_nvfp4_32(r0 + (uint64_t)bi * 16ul, s0 + (uint64_t)bi * 2ul, x4);
            if (has_r1) acc1 += d2_dot_nvfp4_32(r1 + (uint64_t)bi * 16ul, s1 + (uint64_t)bi * 2ul, x4);
        }
        const float o0 = simd_sum(acc0) * g;
        const float o1 = has_r1 ? (simd_sum(acc1) * g) : 0.0f;
        if (lane == 0u) {
            d2_write_elem(Y_raw, n0, o0, args.relu2_out, args.out_f16);
            if (has_r1) d2_write_elem(Y_raw, n0 + 1u, o1, args.relu2_out, args.out_f16);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Weight-Reusing Multi-M GEMV (M=2..4 primary; M=5..16 fallback to Split-K NAX)
//    Inverted unpack-once-across-M + branch-free M==BM fast path (4x less ALU,
//    zero register spills for M=4 speculative verify!).
// ---------------------------------------------------------------------------
template <int QKIND, int BM, bool FULL_M>
static inline void d2_gemv_spec_multi_body(
    device const uint8_t* W, device const uint8_t* W_scale, device const half* X,
    device void* Y_raw, constant D2GemvArgs& args, uint n, uint lane)
{
    const uint K = args.K, M = args.M;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    if constexpr (QKIND == 1) { // Q4_0: unpack ONCE to half4 w[8] + m-outer coalesced half4 dot (14.5 TF FP16 pipe!), FP32 block accum
        const uint nb = K >> 5;
        device const uint8_t* row = W + (uint64_t)n * (uint64_t)nb * 18ul;
        for (uint bi = lane; bi < nb; bi += 32u) {
            device const uint8_t* bp = row + (uint64_t)bi * 18ul;
            const half d = d2_load_half_2b(bp);
            const uint4 qv = d2_load_u32x4_2b(bp + 2u);
            const uchar4 a0 = as_type<uchar4>(qv.x), a1 = as_type<uchar4>(qv.y);
            const uchar4 a2 = as_type<uchar4>(qv.z), a3 = as_type<uchar4>(qv.w);
            const half4 wl0 = (half4(a0 & 0x0Fu) - 8.0h) * d, wl1 = (half4(a1 & 0x0Fu) - 8.0h) * d;
            const half4 wl2 = (half4(a2 & 0x0Fu) - 8.0h) * d, wl3 = (half4(a3 & 0x0Fu) - 8.0h) * d;
            const half4 wh0 = (half4(a0 >> 4)    - 8.0h) * d, wh1 = (half4(a1 >> 4)    - 8.0h) * d;
            const half4 wh2 = (half4(a2 >> 4)    - 8.0h) * d, wh3 = (half4(a3 >> 4)    - 8.0h) * d;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (FULL_M || (uint)m < M) {
                    device const half4* xm = (device const half4*)(X + (uint64_t)m * K + bi * 32u);
                    const half s = (dot(wl0, xm[0]) + dot(wl1, xm[1]))
                                 + (dot(wl2, xm[2]) + dot(wl3, xm[3]))
                                 + (dot(wh0, xm[4]) + dot(wh1, xm[5]))
                                 + (dot(wh2, xm[6]) + dot(wh3, xm[7]));
                    acc[m] += (float)s;
                }
            }
        }
    } else if constexpr (QKIND == 2) { // Q8_0: unpack ONCE to half4 w[8] + m-outer coalesced half4 dot, FP32 block accum
        const uint nb = K >> 5;
        device const uint8_t* row = W + (uint64_t)n * (uint64_t)nb * 34ul;
        for (uint bi = lane; bi < nb; bi += 32u) {
            device const uint8_t* bp = row + (uint64_t)bi * 34ul;
            const half d = d2_load_half_2b(bp);
            device const packed_ushort4* u = (device const packed_ushort4*)(bp + 2u);
            const ushort4 u0 = ushort4(u[0]), u1 = ushort4(u[1]), u2 = ushort4(u[2]), u3 = ushort4(u[3]);
            const half4 w0 = half4(as_type<char4>(u0.xy)) * d, w1 = half4(as_type<char4>(u0.zw)) * d;
            const half4 w2 = half4(as_type<char4>(u1.xy)) * d, w3 = half4(as_type<char4>(u1.zw)) * d;
            const half4 w4 = half4(as_type<char4>(u2.xy)) * d, w5 = half4(as_type<char4>(u2.zw)) * d;
            const half4 w6 = half4(as_type<char4>(u3.xy)) * d, w7 = half4(as_type<char4>(u3.zw)) * d;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (FULL_M || (uint)m < M) {
                    device const half4* xm = (device const half4*)(X + (uint64_t)m * K + bi * 32u);
                    const half s = (dot(w0, xm[0]) + dot(w1, xm[1]))
                                 + (dot(w2, xm[2]) + dot(w3, xm[3]))
                                 + (dot(w4, xm[4]) + dot(w5, xm[5]))
                                 + (dot(w6, xm[6]) + dot(w7, xm[7]));
                    acc[m] += (float)s;
                }
            }
        }
    } else if constexpr (QKIND == 3) { // BF16
        const uint k4 = K >> 2;
        device const bfloat4* w4 = (device const bfloat4*)W + (uint64_t)n * k4;
        for (uint i = lane; i < k4; i += 32u) {
            const float4 wf = float4(w4[i]);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (FULL_M || (uint)m < M) acc[m] += dot(wf, float4(((device const half4*)(X + (uint64_t)m * K))[i]));
            }
        }
    } else if constexpr (QKIND == 4 || QKIND == 5) { // Q4_K / Q5_K: header + unpack ONCE across BM tokens
        const uint nb = K >> 8;
        constexpr bool is_q5 = (QKIND == 5);
        constexpr uint bsz = is_q5 ? 176u : 144u;
        constexpr uint qoff = is_q5 ? 48u : 16u;
        const uint blk_off = lane >> 3, sub = lane & 7u, pair = sub >> 1, hq = sub & 1u;
        const uint sh0 = 2u * pair, sh1 = sh0 + 1u;
        const uint k_lo = pair * 64u + hq * 16u;
        device const uint8_t* row = W + (uint64_t)n * (uint64_t)nb * bsz;
        for (uint bi = blk_off; bi < nb; bi += 4u) {
            device const uint8_t* bp = row + (uint64_t)bi * bsz;
            const uint4 hdr = *((device const uint4*)bp);
            const float2 dm0 = d2_k4_dm_hdr_f2(hdr, (int)(2u * pair));
            const float2 dm1 = d2_k4_dm_hdr_f2(hdr, (int)(2u * pair + 1u));
            const uint4 qv = *((device const uint4*)(bp + qoff + pair * 32u + hq * 16u));
            const uint4 qhv = is_q5 ? *((device const uint4*)(bp + 16u + hq * 16u)) : uint4(0u);
            float dl[BM], dh[BM], sxl[BM], sxh[BM];
            #pragma unroll
            for (int m = 0; m < BM; ++m) { dl[m] = 0.0f; dh[m] = 0.0f; sxl[m] = 0.0f; sxh[m] = 0.0f; }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uchar4 b = as_type<uchar4>(qv[j]);
                float4 wl, wh;
                if constexpr (!is_q5) {
                    wl = float4(b & 0x0Fu);
                    wh = float4(b >> 4);
                } else {
                    const uchar4 hb = as_type<uchar4>(qhv[j]);
                    wl = float4((b & 0x0Fu) | (((hb >> sh0) & 1u) << 4));
                    wh = float4((b >> 4)    | (((hb >> sh1) & 1u) << 4));
                }
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (FULL_M || (uint)m < M) {
                        device const half4* xm = (device const half4*)(X + (uint64_t)m * K + bi * 256u + k_lo);
                        const float4 xl = float4(xm[j]);
                        const float4 xh = float4(xm[8 + j]);
                        dl[m] += dot(wl, xl); dh[m] += dot(wh, xh);
                        sxl[m] += (xl.x + xl.y) + (xl.z + xl.w);
                        sxh[m] += (xh.x + xh.y) + (xh.z + xh.w);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (FULL_M || (uint)m < M) {
                    acc[m] += fma(dm0.x, dl[m], fma(-dm0.y, sxl[m], fma(dm1.x, dh[m], -dm1.y * sxh[m])));
                }
            }
        }
    } else if constexpr (QKIND == 6) { // Q6_K: unpack ONCE across BM tokens
        const uint nb = K >> 8;
        const uint blk_off = lane >> 3, chunk = lane & 7u, nn = chunk >> 2, sub = chunk & 3u;
        const uint sh_l = (sub >> 1) ? 4u : 0u, sh_h = sub * 2u;
        const uint ql_off = nn * 64u + (sub & 1u) * 32u, qh_off = 128u + nn * 32u, sc_off = nn * 8u + sub * 2u;
        device const uint8_t* row = W + (uint64_t)n * (uint64_t)nb * 210ul;
        for (uint bi = blk_off; bi < nb; bi += 4u) {
            device const uint8_t* bp = row + (uint64_t)bi * 210ul;
            const float d = (float)d2_load_half_2b(bp + 208u);
            device const int8_t* scp = (device const int8_t*)(bp + 192u + sc_off);
            const float dl0 = d * (float)scp[0], dl1 = d * (float)scp[1];
            const uint4 lv0 = d2_load_u32x4_2b(bp + ql_off),       hv0 = d2_load_u32x4_2b(bp + qh_off);
            const uint4 lv1 = d2_load_u32x4_2b(bp + ql_off + 16u), hv1 = d2_load_u32x4_2b(bp + qh_off + 16u);
            float s0[BM], s1[BM], sx0[BM], sx1[BM];
            #pragma unroll
            for (int m = 0; m < BM; ++m) { s0[m] = 0.0f; s1[m] = 0.0f; sx0[m] = 0.0f; sx1[m] = 0.0f; }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 w0 = float4(((as_type<uchar4>(lv0[j]) >> sh_l) & 0x0Fu) | (((as_type<uchar4>(hv0[j]) >> sh_h) & 0x03u) << 4));
                const float4 w1 = float4(((as_type<uchar4>(lv1[j]) >> sh_l) & 0x0Fu) | (((as_type<uchar4>(hv1[j]) >> sh_h) & 0x03u) << 4));
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (FULL_M || (uint)m < M) {
                        device const half4* xm = (device const half4*)(X + (uint64_t)m * K + bi * 256u + chunk * 32u);
                        const float4 x0 = float4(xm[j]), x1 = float4(xm[4 + j]);
                        s0[m] += dot(w0, x0); s1[m] += dot(w1, x1);
                        sx0[m] += (x0.x + x0.y) + (x0.z + x0.w);
                        sx1[m] += (x1.x + x1.y) + (x1.z + x1.w);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (FULL_M || (uint)m < M) {
                    acc[m] += fma(dl0, fma(-32.0f, sx0[m], s0[m]), dl1 * fma(-32.0f, sx1[m], s1[m]));
                }
            }
        }
    } else if constexpr (QKIND == 7) { // Q4_1: unpack ONCE across BM tokens
        const uint nb = K >> 5;
        device const uint8_t* row = W + (uint64_t)n * (uint64_t)nb * 20ul;
        for (uint bi = lane; bi < nb; bi += 32u) {
            device const uint8_t* bp = row + (uint64_t)bi * 20ul;
            const float d = (float)d2_load_half_2b(bp);
            const float mn = (float)d2_load_half_2b(bp + 2u);
            device const uint32_t* q32 = (device const uint32_t*)(bp + 4u);
            float s[BM], sx[BM];
            #pragma unroll
            for (int m = 0; m < BM; ++m) { s[m] = 0.0f; sx[m] = 0.0f; }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uchar4 b = as_type<uchar4>(q32[j]);
                const float4 wl = float4(b & 0x0Fu), wh = float4(b >> 4);
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (FULL_M || (uint)m < M) {
                        device const half4* xm = (device const half4*)(X + (uint64_t)m * K + bi * 32u);
                        const float4 xl = float4(xm[j]), xh = float4(xm[4 + j]);
                        s[m] += dot(wl, xl) + dot(wh, xh);
                        const float4 xs = xl + xh;
                        sx[m] += (xs.x + xs.y) + (xs.z + xs.w);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (FULL_M || (uint)m < M) acc[m] += fma(d, s[m], mn * sx[m]);
            }
        }
    } else if constexpr (QKIND == 8) { // F16
        const uint k4 = K >> 2;
        device const half4* w4 = (device const half4*)W + (uint64_t)n * k4;
        for (uint i = lane; i < k4; i += 32u) {
            const float4 wf = float4(w4[i]);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (FULL_M || (uint)m < M) acc[m] += dot(wf, float4(((device const half4*)(X + (uint64_t)m * K))[i]));
            }
        }
    } else if constexpr (QKIND == 9) { // split NVFP4: LUT decode ONCE across BM tokens
        const uint nb = K >> 5;
        device const uint8_t* row = W + (uint64_t)n * (uint64_t)nb * 16ul;
        device const uint8_t* srow = W_scale + (uint64_t)n * (uint64_t)nb * 2ul;
        for (uint bi = lane; bi < nb; bi += 32u) {
            device const uint8_t* qp = row + (uint64_t)bi * 16ul;
            device const uint8_t* sp = srow + (uint64_t)bi * 2ul;
            const float sc0 = d2_e4m3_to_f32_scaled(sp[0]);
            const float sc1 = d2_e4m3_to_f32_scaled(sp[1]);
            const uint4 qv = d2_load_u32x4_2b(qp);
            float s0[BM], s1[BM];
            #pragma unroll
            for (int m = 0; m < BM; ++m) { s0[m] = 0.0f; s1[m] = 0.0f; }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uchar4 b0 = as_type<uchar4>(qv[j]);
                const float4 w0a = d2_nvfp4_byte2_to_f32x4(b0.x, b0.y);
                const float4 w0b = d2_nvfp4_byte2_to_f32x4(b0.z, b0.w);
                const uchar4 b1 = as_type<uchar4>(qv[2 + j]);
                const float4 w1a = d2_nvfp4_byte2_to_f32x4(b1.x, b1.y);
                const float4 w1b = d2_nvfp4_byte2_to_f32x4(b1.z, b1.w);
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (FULL_M || (uint)m < M) {
                        device const half4* xm = (device const half4*)(X + (uint64_t)m * K + bi * 32u);
                        s0[m] += dot(w0a, float4(xm[2 * j + 0])) + dot(w0b, float4(xm[2 * j + 1]));
                        s1[m] += dot(w1a, float4(xm[4 + 2 * j + 0])) + dot(w1b, float4(xm[4 + 2 * j + 1]));
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (FULL_M || (uint)m < M) acc[m] += fma(sc0, s0[m], sc1 * s1[m]);
            }
        }
        const float g = 128.0f * args.ws2;
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] *= g;
    } else { // split MXFP8: E4M3 decode ONCE across BM tokens
        const uint nb = K >> 5;
        device const uint8_t* row = W + (uint64_t)n * (uint64_t)nb * 32ul;
        device const uint8_t* srow = W_scale + (uint64_t)n * nb;
        for (uint bi = lane; bi < nb; bi += 32u) {
            device const uint8_t* qp = row + (uint64_t)bi * 32ul;
            const float sc = d2_mxfp8_scale((uint)srow[bi]);
            const uint4 q0 = d2_load_u32x4_2b(qp);
            const uint4 q1 = d2_load_u32x4_2b(qp + 16u);
            float s[BM];
            #pragma unroll
            for (int m = 0; m < BM; ++m) s[m] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 w0 = d2_e4m3_word_to_f32x4_scaled(q0[j]);
                const float4 w1 = d2_e4m3_word_to_f32x4_scaled(q1[j]);
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (FULL_M || (uint)m < M) {
                        device const half4* xm = (device const half4*)(X + (uint64_t)m * K + bi * 32u);
                        s[m] += dot(w0, float4(xm[j])) + dot(w1, float4(xm[4 + j]));
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (FULL_M || (uint)m < M) acc[m] = fma(sc, s[m], acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (FULL_M || (uint)m < M) {
            const float s = simd_sum(acc[m]);
            if (lane == 0u) d2_write_elem(Y_raw, (uint64_t)m * args.N + n, s, args.relu2_out, args.out_f16);
        }
    }
}

template <int QKIND, int BM>
static inline void d2_gemv_spec_multi_impl(
    device const uint8_t* W, device const uint8_t* W_scale, device const half* X,
    device void* Y_raw, constant D2GemvArgs& args, uint tgid, uint sgitg, uint lane)
{
    const uint n = tgid * 4u + sgitg;
    if (n >= args.N) return;
    if (args.M >= (uint)BM) d2_gemv_spec_multi_body<QKIND, BM, true>(W, W_scale, X, Y_raw, args, n, lane);
    else                    d2_gemv_spec_multi_body<QKIND, BM, false>(W, W_scale, X, Y_raw, args, n, lane);
}

#define DEF_GM(NAME, QK, BM) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]], \
                 device void* Y [[buffer(2)]], constant D2GemvArgs& a [[buffer(3)]], \
                 uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    d2_gemv_spec_multi_impl<QK, BM>(W, nullptr, X, Y, a, tgid, sg, lane); \
}

#define DEF_GM_SC(NAME, QK, BM) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]], \
                 device void* Y [[buffer(2)]], constant D2GemvArgs& a [[buffer(3)]], \
                 device const uint8_t* W_scale [[buffer(4)]], \
                 uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    d2_gemv_spec_multi_impl<QK, BM>(W, W_scale, X, Y, a, tgid, sg, lane); \
}

DEF_GM(d2_gemv_q4_0_m4,  1, 4)
DEF_GM(d2_gemv_q4_0_m8,  1, 8)
DEF_GM(d2_gemv_q4_0_m16, 1, 16)
DEF_GM(d2_gemv_q8_0_m4,  2, 4)
DEF_GM(d2_gemv_q8_0_m8,  2, 8)
DEF_GM(d2_gemv_q8_0_m16, 2, 16)
DEF_GM(d2_gemv_bf16_m4,  3, 4)
DEF_GM(d2_gemv_bf16_m8,  3, 8)
DEF_GM(d2_gemv_bf16_m16, 3, 16)
DEF_GM(d2_gemv_q4_K_m4,  4, 4)
DEF_GM(d2_gemv_q4_K_m8,  4, 8)
DEF_GM(d2_gemv_q4_K_m16, 4, 16)
DEF_GM(d2_gemv_q6_K_m4,  6, 4)
DEF_GM(d2_gemv_q6_K_m8,  6, 8)
DEF_GM(d2_gemv_q6_K_m16, 6, 16)
DEF_GM_SC(d2_gemv_nvfp4_m4,  9, 4)
DEF_GM_SC(d2_gemv_nvfp4_m8,  9, 8)
DEF_GM_SC(d2_gemv_nvfp4_m16, 9, 16)
DEF_GM_SC(d2_gemv_mxfp8_m4, 10, 4)
DEF_GM_SC(d2_gemv_mxfp8_m8, 10, 8)
DEF_GM_SC(d2_gemv_mxfp8_m16,10, 16)

template <int BM>
static inline void d2_gemv_multi_generic(
    device const uint8_t* W, device const half* X, device void* Y_raw,
    constant D2GemvArgs& args, uint tgid, uint sgitg, uint tiisg)
{
    if (args.dtype == D2_DTYPE_Q4_0)      d2_gemv_spec_multi_impl<1, BM>(W, nullptr, X, Y_raw, args, tgid, sgitg, tiisg);
    else if (args.dtype == D2_DTYPE_Q8_0) d2_gemv_spec_multi_impl<2, BM>(W, nullptr, X, Y_raw, args, tgid, sgitg, tiisg);
    else if (args.dtype == D2_DTYPE_BF16) d2_gemv_spec_multi_impl<3, BM>(W, nullptr, X, Y_raw, args, tgid, sgitg, tiisg);
    else if (args.dtype == D2_DTYPE_Q4_K) d2_gemv_spec_multi_impl<4, BM>(W, nullptr, X, Y_raw, args, tgid, sgitg, tiisg);
    else if (args.dtype == D2_DTYPE_Q5_K) d2_gemv_spec_multi_impl<5, BM>(W, nullptr, X, Y_raw, args, tgid, sgitg, tiisg);
    else if (args.dtype == D2_DTYPE_Q6_K) d2_gemv_spec_multi_impl<6, BM>(W, nullptr, X, Y_raw, args, tgid, sgitg, tiisg);
    else if (args.dtype == D2_DTYPE_Q4_1) d2_gemv_spec_multi_impl<7, BM>(W, nullptr, X, Y_raw, args, tgid, sgitg, tiisg);
    else if (args.dtype == D2_DTYPE_F16)  d2_gemv_spec_multi_impl<8, BM>(W, nullptr, X, Y_raw, args, tgid, sgitg, tiisg);
    else {
        const uint n = tgid * 4u + sgitg;
        if (n >= args.N) return;
        const uint64_t rb = d2_row_bytes(args.dtype, args.K);
        device const uint8_t* row = W + (uint64_t)n * rb;
        for (uint m = 0u; m < args.M && m < (uint)BM; ++m) {
            const float s = d2_dot_row_f16(row, X + (uint64_t)m * args.K, args.K, args.dtype, tiisg);
            if (tiisg == 0u) d2_write_elem(Y_raw, (uint64_t)m * args.N + n, s, args.relu2_out, args.out_f16);
        }
    }
}

kernel void d2_gemv_m4(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
                       device void* Y [[buffer(2)]], constant D2GemvArgs& a [[buffer(3)]],
                       uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) { d2_gemv_multi_generic<4>(W, X, Y, a, tgid, sg, lane); }
kernel void d2_gemv_m8(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
                       device void* Y [[buffer(2)]], constant D2GemvArgs& a [[buffer(3)]],
                       uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) { d2_gemv_multi_generic<8>(W, X, Y, a, tgid, sg, lane); }
kernel void d2_gemv_m16(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]],
                        device void* Y [[buffer(2)]], constant D2GemvArgs& a [[buffer(3)]],
                        uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) { d2_gemv_multi_generic<16>(W, X, Y, a, tgid, sg, lane); }

// ---------------------------------------------------------------------------
// 3. 2-Stage LM Head Argmax (deterministic tie-breaking: highest value, lowest idx)
// ---------------------------------------------------------------------------
template <int QKIND>
static inline void d2_lm_argmax_s1_impl(
    device const uint8_t* W, device const half* X, device float* blk_val, device int32_t* blk_idx,
    constant D2ArgmaxArgs& args, threadgroup float* sv, threadgroup int32_t* si,
    uint2 tgid, uint sgitg, uint tiisg, uint n_sg)
{
    const uint blk = tgid.x, m = tgid.y;
    if (m >= args.M || blk >= args.n_blocks) return;
    const uint64_t rb = (QKIND == 1) ? ((uint64_t)(args.K >> 5) * 18ul)
                      : (QKIND == 2) ? ((uint64_t)(args.K >> 5) * 34ul)
                      : (QKIND == 3) ? ((uint64_t)args.K * 2ul)
                                     : d2_row_bytes(args.dtype, args.K);
    device const half* xm = X + (uint64_t)m * args.K;
    float best_v = -INFINITY; int32_t best_i = 0;
    for (uint v = blk * n_sg + sgitg; v < args.V; v += args.n_blocks * n_sg) {
        device const uint8_t* row = W + (uint64_t)v * rb;
        float val = 0.0f;
        if constexpr (QKIND == 1) {
            const uint nb = args.K >> 5;
            for (uint bi = tiisg; bi < nb; bi += 32u) val += d2_dot_q4_0_blk(row + (uint64_t)bi * 18ul, (device const half4*)(xm + bi * 32u));
            val = simd_sum(val);
        } else if constexpr (QKIND == 2) {
            const uint nb = args.K >> 5;
            for (uint bi = tiisg; bi < nb; bi += 32u) val += d2_dot_q8_0_blk(row + (uint64_t)bi * 34ul, (device const half4*)(xm + bi * 32u));
            val = simd_sum(val);
        } else if constexpr (QKIND == 3) {
            const uint k4 = args.K >> 2;
            device const bfloat4* w4 = (device const bfloat4*)row; device const half4* x4 = (device const half4*)xm;
            for (uint i = tiisg; i < k4; i += 32u) val += dot(float4(w4[i]), float4(x4[i]));
            val = simd_sum(val);
        } else {
            val = d2_dot_row_f16(row, xm, args.K, args.dtype, tiisg);
        }
        if (val > best_v || (val == best_v && (int32_t)v < best_i)) { best_v = val; best_i = (int32_t)v; }
    }
    if (tiisg == 0u) { sv[sgitg] = best_v; si[sgitg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u && tiisg == 0u) {
        float bv = sv[0]; int32_t bi = si[0];
        for (uint s = 1u; s < n_sg; ++s) if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) { bv = sv[s]; bi = si[s]; }
        blk_val[(uint64_t)m * args.n_blocks + blk] = bv;
        blk_idx[(uint64_t)m * args.n_blocks + blk] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#define DEF_LM_S1(NAME, QK) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]], \
                 device float* bv [[buffer(2)]], device int32_t* bi [[buffer(3)]], \
                 constant D2ArgmaxArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
                 uint nsg [[simdgroups_per_threadgroup]]) { \
    threadgroup float sv[32]; threadgroup int32_t si[32]; \
    d2_lm_argmax_s1_impl<QK>(W, X, bv, bi, a, sv, si, tg, sg, lane, nsg); \
}

DEF_LM_S1(d2_lm_argmax_s1,      0)
DEF_LM_S1(d2_lm_argmax_q4_0_s1, 1)
DEF_LM_S1(d2_lm_argmax_q8_0_s1, 2)
DEF_LM_S1(d2_lm_argmax_bf16_s1, 3)

template <int QKIND>
static inline void d2_lm_argmax_s1_r2_impl(
    device const uint8_t* W, device const uint8_t* W_scale, device const half* X,
    device float* blk_val, device int32_t* blk_idx, constant D2ArgmaxArgs& args,
    threadgroup float* sv, threadgroup int32_t* si,
    uint2 tgid, uint sgitg, uint tiisg, uint n_sg)
{
    const uint blk = tgid.x, m = tgid.y;
    if (m >= args.M || blk >= args.n_blocks) return;
    uint64_t rb;
    if constexpr (QKIND == 1)      rb = (uint64_t)(args.K >> 5) * 18ul;
    else if constexpr (QKIND == 2) rb = (uint64_t)(args.K >> 5) * 34ul;
    else if constexpr (QKIND == 4) rb = (uint64_t)(args.K >> 8) * 144ul;
    else if constexpr (QKIND == 6) rb = (uint64_t)(args.K >> 8) * 210ul;
    else if constexpr (QKIND == 9) rb = (uint64_t)(args.K >> 1);
    else if constexpr (QKIND == 10) rb = (uint64_t)args.K;
    else                           rb = (uint64_t)args.K * 2ul;
    device const half* xm = X + (uint64_t)m * args.K;
    float best_v = -INFINITY; int32_t best_i = 0;
    const uint step = args.n_blocks * n_sg * 2u;
    const float nv_g = 128.0f * args.ws2;

    for (uint v0 = (blk * n_sg + sgitg) * 2u; v0 < args.V; v0 += step) {
        const bool has_r1 = (v0 + 1u < args.V);
        device const uint8_t* r0 = W + (uint64_t)v0 * rb;
        device const uint8_t* r1 = has_r1 ? (r0 + rb) : r0;
        float acc0 = 0.0f, acc1 = 0.0f;
        if constexpr (QKIND == 1) {
            const uint nb = args.K >> 5;
            for (uint bi = tiisg; bi < nb; bi += 32u) {
                device const half4* x4 = (device const half4*)(xm + bi * 32u);
                device const uint8_t* bp0 = r0 + (uint64_t)bi * 18ul;
                const half d0 = d2_load_half_2b(bp0);
                const half m0 = -8.0h * d0;
                const uint4 q0 = d2_load_u32x4_2b(bp0 + 2u);
                half d1 = 0.0h, m1 = 0.0h; uint4 q1 = uint4(0u);
                if (has_r1) {
                    device const uint8_t* bp1 = r1 + (uint64_t)bi * 18ul;
                    d1 = d2_load_half_2b(bp1);
                    m1 = -8.0h * d1;
                    q1 = d2_load_u32x4_2b(bp1 + 2u);
                }
                half s0l = 0.0h, s1l = 0.0h, s0h = 0.0h, s1h = 0.0h;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const half4 xl = x4[j];
                    s0l += dot(fma(half4(as_type<uchar4>(q0[j]) & 0x0Fu), d0, m0), xl);
                    if (has_r1) s1l += dot(fma(half4(as_type<uchar4>(q1[j]) & 0x0Fu), d1, m1), xl);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const half4 xh = x4[4 + j];
                    s0h += dot(fma(half4(as_type<uchar4>(q0[j]) >> 4), d0, m0), xh);
                    if (has_r1) s1h += dot(fma(half4(as_type<uchar4>(q1[j]) >> 4), d1, m1), xh);
                }
                acc0 += (float)s0l + (float)s0h;
                if (has_r1) acc1 += (float)s1l + (float)s1h;
            }
        } else if constexpr (QKIND == 2) {
            const uint nb = args.K >> 5;
            for (uint bi = tiisg; bi < nb; bi += 32u) {
                device const half4* x4 = (device const half4*)(xm + bi * 32u);
                acc0 += d2_dot_q8_0_blk(r0 + (uint64_t)bi * 34ul, x4);
                if (has_r1) acc1 += d2_dot_q8_0_blk(r1 + (uint64_t)bi * 34ul, x4);
            }
        } else if constexpr (QKIND == 4) {
            const uint nb = args.K >> 8;
            const uint blk_off = tiisg >> 3, sub = tiisg & 7u, pair = sub >> 1, hq = sub & 1u;
            for (uint bi = blk_off; bi < nb; bi += 4u) {
                device const half* xb = xm + bi * 256u;
                acc0 += d2_dot_q45_K_lane(r0 + (uint64_t)bi * 144ul, xb, pair, hq, 0u, 0u, false);
                if (has_r1) acc1 += d2_dot_q45_K_lane(r1 + (uint64_t)bi * 144ul, xb, pair, hq, 0u, 0u, false);
            }
        } else if constexpr (QKIND == 6) {
            const uint nb = args.K >> 8;
            const uint blk_off = tiisg >> 3, chunk = tiisg & 7u, nn = chunk >> 2, sub = chunk & 3u;
            const uint sh_l = (sub >> 1) ? 4u : 0u, sh_h = sub * 2u;
            const uint ql_off = nn * 64u + (sub & 1u) * 32u, qh_off = 128u + nn * 32u, sc_off = nn * 8u + sub * 2u;
            for (uint bi = blk_off; bi < nb; bi += 4u) {
                device const half* xb = xm + bi * 256u;
                acc0 += d2_dot_q6_K_lane(r0 + (uint64_t)bi * 210ul, xb, chunk, ql_off, qh_off, sc_off, sh_l, sh_h);
                if (has_r1) acc1 += d2_dot_q6_K_lane(r1 + (uint64_t)bi * 210ul, xb, chunk, ql_off, qh_off, sc_off, sh_l, sh_h);
            }
        } else if constexpr (QKIND == 9) {
            const uint nb = args.K >> 5;
            const uint64_t sb = (uint64_t)nb * 2ul;
            device const uint8_t* s0 = W_scale + (uint64_t)v0 * sb;
            device const uint8_t* s1 = has_r1 ? (s0 + sb) : s0;
            for (uint bi = tiisg; bi < nb; bi += 32u) {
                device const half4* x4 = (device const half4*)(xm + bi * 32u);
                acc0 += d2_dot_nvfp4_32(r0 + (uint64_t)bi * 16ul, s0 + (uint64_t)bi * 2ul, x4);
                if (has_r1) acc1 += d2_dot_nvfp4_32(r1 + (uint64_t)bi * 16ul, s1 + (uint64_t)bi * 2ul, x4);
            }
            acc0 *= nv_g;
            acc1 *= nv_g;
        } else if constexpr (QKIND == 10) {
            const uint nb = args.K >> 5;
            device const uint8_t* s0 = W_scale + (uint64_t)v0 * nb;
            device const uint8_t* s1 = has_r1 ? (s0 + nb) : s0;
            for (uint bi = tiisg; bi < nb; bi += 32u) {
                device const half4* x4 = (device const half4*)(xm + bi * 32u);
                acc0 += d2_dot_mxfp8_32(r0 + (uint64_t)bi * 32ul, s0[bi], x4);
                if (has_r1) acc1 += d2_dot_mxfp8_32(r1 + (uint64_t)bi * 32ul, s1[bi], x4);
            }
        } else {
            const uint k4 = args.K >> 2;
            device const bfloat4* w0 = (device const bfloat4*)r0;
            device const bfloat4* w1 = (device const bfloat4*)r1;
            device const half4*   x4 = (device const half4*)xm;
            for (uint i = tiisg; i < k4; i += 32u) {
                const float4 xf = float4(x4[i]);
                acc0 += dot(float4(w0[i]), xf);
                if (has_r1) acc1 += dot(float4(w1[i]), xf);
            }
        }
        const float o0 = simd_sum(acc0);
        if (o0 > best_v || (o0 == best_v && (int32_t)v0 < best_i)) { best_v = o0; best_i = (int32_t)v0; }
        if (has_r1) {
            const float o1 = simd_sum(acc1);
            if (o1 > best_v || (o1 == best_v && (int32_t)(v0 + 1u) < best_i)) { best_v = o1; best_i = (int32_t)(v0 + 1u); }
        }
    }
    const float sm = simd_max(best_v);
    const int32_t wi = simd_min((best_v == sm) ? best_i : INT_MAX);
    if (tiisg == 0u) { sv[sgitg] = sm; si[sgitg] = wi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u && tiisg == 0u) {
        float bv = sv[0]; int32_t bi = si[0];
        for (uint s = 1u; s < n_sg; ++s) if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) { bv = sv[s]; bi = si[s]; }
        blk_val[(uint64_t)m * args.n_blocks + blk] = bv;
        blk_idx[(uint64_t)m * args.n_blocks + blk] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#define DEF_LM_R2(NAME, QK) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]], \
                 device float* bv [[buffer(2)]], device int32_t* bi [[buffer(3)]], \
                 constant D2ArgmaxArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
                 uint nsg [[simdgroups_per_threadgroup]]) { \
    threadgroup float sv[32]; threadgroup int32_t si[32]; \
    d2_lm_argmax_s1_r2_impl<QK>(W, nullptr, X, bv, bi, a, sv, si, tg, sg, lane, nsg); \
}

#define DEF_LM_R2_SC(NAME, QK) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]], \
                 device float* bv [[buffer(2)]], device int32_t* bi [[buffer(3)]], \
                 constant D2ArgmaxArgs& a [[buffer(4)]], device const uint8_t* W_scale [[buffer(5)]], \
                 uint2 tg [[threadgroup_position_in_grid]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
                 uint nsg [[simdgroups_per_threadgroup]]) { \
    threadgroup float sv[32]; threadgroup int32_t si[32]; \
    d2_lm_argmax_s1_r2_impl<QK>(W, W_scale, X, bv, bi, a, sv, si, tg, sg, lane, nsg); \
}

DEF_LM_R2(d2_lm_argmax_q4_0_s1_r2, 1)
DEF_LM_R2(d2_lm_argmax_q8_0_s1_r2, 2)
DEF_LM_R2(d2_lm_argmax_bf16_s1_r2, 3)
DEF_LM_R2(d2_lm_argmax_q4_K_s1_r2, 4)
DEF_LM_R2(d2_lm_argmax_q6_K_s1_r2, 6)
DEF_LM_R2_SC(d2_lm_argmax_nvfp4_s1_r2, 9)
DEF_LM_R2_SC(d2_lm_argmax_mxfp8_s1_r2, 10)

// Weight-reusing M=2..4 LM Head Argmax Stage 1 (zero 2 MiB logits DRAM write!)
// Outputs [M, n_blocks] into blk_val/blk_idx for existing d2_lm_argmax_s2.
// Grid: (n_blocks, 1, 1), TG: (256, 1, 1) [8 SGs].
template <int QKIND>
static inline void d2_lm_argmax_m4_s1_impl(
    device const uint8_t* W, device const uint8_t* W_scale, device const half* X,
    device float* blk_val, device int32_t* blk_idx, constant D2ArgmaxArgs& args,
    threadgroup float* sv, threadgroup int32_t* si,
    uint blk, uint sgitg, uint tiisg, uint n_sg)
{
    if (blk >= args.n_blocks) return;
    const uint K = args.K, M = min(4u, args.M);
    uint64_t rb;
    if constexpr (QKIND == 1)       rb = (uint64_t)(K >> 5) * 18ul;
    else if constexpr (QKIND == 2)  rb = (uint64_t)(K >> 5) * 34ul;
    else if constexpr (QKIND == 4)  rb = (uint64_t)(K >> 8) * 144ul;
    else if constexpr (QKIND == 6)  rb = (uint64_t)(K >> 8) * 210ul;
    else if constexpr (QKIND == 9)  rb = (uint64_t)(K >> 1);
    else if constexpr (QKIND == 10) rb = (uint64_t)K;
    else                            rb = (uint64_t)K * 2ul;

    float best_v[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    int32_t best_i[4] = { 0, 0, 0, 0 };
    const uint step = args.n_blocks * n_sg;
    const float nv_g = 128.0f * args.ws2;

    for (uint v = blk * n_sg + sgitg; v < args.V; v += step) {
        device const uint8_t* row = W + (uint64_t)v * rb;
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if constexpr (QKIND == 1) {
            const uint nb = K >> 5;
            for (uint bi = tiisg; bi < nb; bi += 32u) {
                device const uint8_t* bp = row + (uint64_t)bi * 18ul;
                const half d = d2_load_half_2b(bp);
                const uint4 qv = d2_load_u32x4_2b(bp + 2u);
                const uchar4 a0 = as_type<uchar4>(qv.x), a1 = as_type<uchar4>(qv.y);
                const uchar4 a2 = as_type<uchar4>(qv.z), a3 = as_type<uchar4>(qv.w);
                const half4 wl0 = (half4(a0 & 0x0Fu) - 8.0h) * d, wl1 = (half4(a1 & 0x0Fu) - 8.0h) * d;
                const half4 wl2 = (half4(a2 & 0x0Fu) - 8.0h) * d, wl3 = (half4(a3 & 0x0Fu) - 8.0h) * d;
                const half4 wh0 = (half4(a0 >> 4)    - 8.0h) * d, wh1 = (half4(a1 >> 4)    - 8.0h) * d;
                const half4 wh2 = (half4(a2 >> 4)    - 8.0h) * d, wh3 = (half4(a3 >> 4)    - 8.0h) * d;
                #pragma unroll
                for (int m = 0; m < 4; ++m) if ((uint)m < M) {
                    device const half4* xm = (device const half4*)(X + (uint64_t)m * K + bi * 32u);
                    const half s = (dot(wl0, xm[0]) + dot(wl1, xm[1]))
                                 + (dot(wl2, xm[2]) + dot(wl3, xm[3]))
                                 + (dot(wh0, xm[4]) + dot(wh1, xm[5]))
                                 + (dot(wh2, xm[6]) + dot(wh3, xm[7]));
                    acc[m] += (float)s;
                }
            }
        } else if constexpr (QKIND == 2) {
            const uint nb = K >> 5;
            for (uint bi = tiisg; bi < nb; bi += 32u) {
                device const uint8_t* bp = row + (uint64_t)bi * 34ul;
                const half d = d2_load_half_2b(bp);
                device const packed_ushort4* u = (device const packed_ushort4*)(bp + 2u);
                const ushort4 u0 = ushort4(u[0]), u1 = ushort4(u[1]), u2 = ushort4(u[2]), u3 = ushort4(u[3]);
                const half4 w0 = half4(as_type<char4>(u0.xy)) * d, w1 = half4(as_type<char4>(u0.zw)) * d;
                const half4 w2 = half4(as_type<char4>(u1.xy)) * d, w3 = half4(as_type<char4>(u1.zw)) * d;
                const half4 w4 = half4(as_type<char4>(u2.xy)) * d, w5 = half4(as_type<char4>(u2.zw)) * d;
                const half4 w6 = half4(as_type<char4>(u3.xy)) * d, w7 = half4(as_type<char4>(u3.zw)) * d;
                #pragma unroll
                for (int m = 0; m < 4; ++m) if ((uint)m < M) {
                    device const half4* xm = (device const half4*)(X + (uint64_t)m * K + bi * 32u);
                    const half s = (dot(w0, xm[0]) + dot(w1, xm[1]))
                                 + (dot(w2, xm[2]) + dot(w3, xm[3]))
                                 + (dot(w4, xm[4]) + dot(w5, xm[5]))
                                 + (dot(w6, xm[6]) + dot(w7, xm[7]));
                    acc[m] += (float)s;
                }
            }
        } else if constexpr (QKIND == 4) {
            const uint nb = K >> 8;
            const uint blk_off = tiisg >> 3, sub = tiisg & 7u, pair = sub >> 1, hq = sub & 1u;
            const uint k_lo = pair * 64u + hq * 16u;
            for (uint bi = blk_off; bi < nb; bi += 4u) {
                device const uint8_t* bp = row + (uint64_t)bi * 144ul;
                const uint4 hdr = *((device const uint4*)bp);
                const float2 dm0 = d2_k4_dm_hdr_f2(hdr, (int)(2u * pair));
                const float2 dm1 = d2_k4_dm_hdr_f2(hdr, (int)(2u * pair + 1u));
                const uint4 qv = *((device const uint4*)(bp + 16u + pair * 32u + hq * 16u));
                float dl[4] = {0.0f}, dh[4] = {0.0f}, sxl[4] = {0.0f}, sxh[4] = {0.0f};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uchar4 b = as_type<uchar4>(qv[j]);
                    const float4 wl = float4(b & 0x0Fu), wh = float4(b >> 4);
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) if ((uint)m < M) {
                        device const half4* xm = (device const half4*)(X + (uint64_t)m * K + bi * 256u + k_lo);
                        const float4 xl = float4(xm[j]), xh = float4(xm[8 + j]);
                        dl[m] += dot(wl, xl); dh[m] += dot(wh, xh);
                        sxl[m] += (xl.x + xl.y) + (xl.z + xl.w); sxh[m] += (xh.x + xh.y) + (xh.z + xh.w);
                    }
                }
                #pragma unroll
                for (int m = 0; m < 4; ++m) if ((uint)m < M) acc[m] += fma(dm0.x, dl[m], fma(-dm0.y, sxl[m], fma(dm1.x, dh[m], -dm1.y * sxh[m])));
            }
        } else if constexpr (QKIND == 6) {
            const uint nb = K >> 8;
            const uint blk_off = tiisg >> 3, chunk = tiisg & 7u, nn = chunk >> 2, sub = chunk & 3u;
            const uint sh_l = (sub >> 1) ? 4u : 0u, sh_h = sub * 2u;
            const uint ql_off = nn * 64u + (sub & 1u) * 32u, qh_off = 128u + nn * 32u, sc_off = nn * 8u + sub * 2u;
            for (uint bi = blk_off; bi < nb; bi += 4u) {
                device const uint8_t* bp = row + (uint64_t)bi * 210ul;
                const float d = (float)d2_load_half_2b(bp + 208u);
                device const int8_t* scp = (device const int8_t*)(bp + 192u + sc_off);
                const float dl0 = d * (float)scp[0], dl1 = d * (float)scp[1];
                const uint4 lv0 = d2_load_u32x4_2b(bp + ql_off),       hv0 = d2_load_u32x4_2b(bp + qh_off);
                const uint4 lv1 = d2_load_u32x4_2b(bp + ql_off + 16u), hv1 = d2_load_u32x4_2b(bp + qh_off + 16u);
                float s0[4] = {0.0f}, s1[4] = {0.0f}, sx0[4] = {0.0f}, sx1[4] = {0.0f};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 w0 = float4(((as_type<uchar4>(lv0[j]) >> sh_l) & 0x0Fu) | (((as_type<uchar4>(hv0[j]) >> sh_h) & 0x03u) << 4));
                    const float4 w1 = float4(((as_type<uchar4>(lv1[j]) >> sh_l) & 0x0Fu) | (((as_type<uchar4>(hv1[j]) >> sh_h) & 0x03u) << 4));
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) if ((uint)m < M) {
                        device const half4* xm = (device const half4*)(X + (uint64_t)m * K + bi * 256u + chunk * 32u);
                        const float4 x0 = float4(xm[j]), x1 = float4(xm[4 + j]);
                        s0[m] += dot(w0, x0); s1[m] += dot(w1, x1);
                        sx0[m] += (x0.x + x0.y) + (x0.z + x0.w); sx1[m] += (x1.x + x1.y) + (x1.z + x1.w);
                    }
                }
                #pragma unroll
                for (int m = 0; m < 4; ++m) if ((uint)m < M) acc[m] += fma(dl0, fma(-32.0f, sx0[m], s0[m]), dl1 * fma(-32.0f, sx1[m], s1[m]));
            }
        } else if constexpr (QKIND == 9) {
            const uint nb = K >> 5;
            device const uint8_t* srow = W_scale + (uint64_t)v * (uint64_t)nb * 2ul;
            for (uint bi = tiisg; bi < nb; bi += 32u) {
                const float sc0 = d2_e4m3_to_f32_scaled(srow[bi * 2u + 0u]);
                const float sc1 = d2_e4m3_to_f32_scaled(srow[bi * 2u + 1u]);
                const uint4 qv = d2_load_u32x4_2b(row + (uint64_t)bi * 16ul);
                float s0[4] = {0.0f}, s1[4] = {0.0f};
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uchar4 b0 = as_type<uchar4>(qv[j]), b1 = as_type<uchar4>(qv[2 + j]);
                    const float4 w0a = d2_nvfp4_byte2_to_f32x4(b0.x, b0.y), w0b = d2_nvfp4_byte2_to_f32x4(b0.z, b0.w);
                    const float4 w1a = d2_nvfp4_byte2_to_f32x4(b1.x, b1.y), w1b = d2_nvfp4_byte2_to_f32x4(b1.z, b1.w);
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) if ((uint)m < M) {
                        device const half4* xm = (device const half4*)(X + (uint64_t)m * K + bi * 32u);
                        s0[m] += dot(w0a, float4(xm[2 * j + 0])) + dot(w0b, float4(xm[2 * j + 1]));
                        s1[m] += dot(w1a, float4(xm[4 + 2 * j + 0])) + dot(w1b, float4(xm[4 + 2 * j + 1]));
                    }
                }
                #pragma unroll
                for (int m = 0; m < 4; ++m) if ((uint)m < M) acc[m] += fma(sc0, s0[m], sc1 * s1[m]);
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) acc[m] *= nv_g;
        } else if constexpr (QKIND == 10) {
            const uint nb = K >> 5;
            device const uint8_t* srow = W_scale + (uint64_t)v * nb;
            for (uint bi = tiisg; bi < nb; bi += 32u) {
                const float sc = d2_mxfp8_scale((uint)srow[bi]);
                const uint4 q0 = d2_load_u32x4_2b(row + (uint64_t)bi * 32ul);
                const uint4 q1 = d2_load_u32x4_2b(row + (uint64_t)bi * 32ul + 16u);
                float s[4] = {0.0f};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 w0 = d2_e4m3_word_to_f32x4_scaled(q0[j]), w1 = d2_e4m3_word_to_f32x4_scaled(q1[j]);
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) if ((uint)m < M) {
                        device const half4* xm = (device const half4*)(X + (uint64_t)m * K + bi * 32u);
                        s[m] += dot(w0, float4(xm[j])) + dot(w1, float4(xm[4 + j]));
                    }
                }
                #pragma unroll
                for (int m = 0; m < 4; ++m) if ((uint)m < M) acc[m] = fma(sc, s[m], acc[m]);
            }
        } else {
            const uint k4 = K >> 2;
            device const bfloat4* w4 = (device const bfloat4*)row;
            for (uint i = tiisg; i < k4; i += 32u) {
                const float4 wf = float4(w4[i]);
                #pragma unroll
                for (int m = 0; m < 4; ++m) if ((uint)m < M) acc[m] += dot(wf, float4(((device const half4*)(X + (uint64_t)m * K))[i]));
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) if ((uint)m < M) {
            const float o = simd_sum(acc[m]);
            if (o > best_v[m] || (o == best_v[m] && (int32_t)v < best_i[m])) { best_v[m] = o; best_i[m] = (int32_t)v; }
        }
    }

    for (uint m = 0u; m < M; ++m) {
        const float sm = simd_max(best_v[m]);
        const int32_t wi = simd_min((best_v[m] == sm) ? best_i[m] : INT_MAX);
        if (tiisg == 0u) { sv[sgitg] = sm; si[sgitg] = wi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u && tiisg == 0u) {
            float bv = sv[0]; int32_t bi = si[0];
            for (uint s = 1u; s < n_sg; ++s) if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) { bv = sv[s]; bi = si[s]; }
            blk_val[(uint64_t)m * args.n_blocks + blk] = bv;
            blk_idx[(uint64_t)m * args.n_blocks + blk] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define DEF_LM_M4(NAME, QK) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]], \
                 device float* bv [[buffer(2)]], device int32_t* bi [[buffer(3)]], \
                 constant D2ArgmaxArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
                 uint nsg [[simdgroups_per_threadgroup]]) { \
    threadgroup float sv[32]; threadgroup int32_t si[32]; \
    d2_lm_argmax_m4_s1_impl<QK>(W, nullptr, X, bv, bi, a, sv, si, tg, sg, lane, nsg); \
}

#define DEF_LM_M4_SC(NAME, QK) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]], \
                 device float* bv [[buffer(2)]], device int32_t* bi [[buffer(3)]], \
                 constant D2ArgmaxArgs& a [[buffer(4)]], device const uint8_t* W_scale [[buffer(5)]], \
                 uint tg [[threadgroup_position_in_grid]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
                 uint nsg [[simdgroups_per_threadgroup]]) { \
    threadgroup float sv[32]; threadgroup int32_t si[32]; \
    d2_lm_argmax_m4_s1_impl<QK>(W, W_scale, X, bv, bi, a, sv, si, tg, sg, lane, nsg); \
}

DEF_LM_M4(d2_lm_argmax_q4_0_m4_s1, 1)
DEF_LM_M4(d2_lm_argmax_q8_0_m4_s1, 2)
DEF_LM_M4(d2_lm_argmax_bf16_m4_s1, 3)
DEF_LM_M4(d2_lm_argmax_q4_K_m4_s1, 4)
DEF_LM_M4(d2_lm_argmax_q6_K_m4_s1, 6)
DEF_LM_M4_SC(d2_lm_argmax_nvfp4_m4_s1, 9)
DEF_LM_M4_SC(d2_lm_argmax_mxfp8_m4_s1, 10)

kernel void d2_lm_argmax_s2(
    device const float* blk_val [[buffer(0)]], device const int32_t* blk_idx [[buffer(1)]],
    device int32_t* out_tok [[buffer(2)]], constant D2ArgmaxArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]], uint n_sg [[simdgroups_per_threadgroup]])
{
    if (tgid >= args.M) return;
    device const float* bv = blk_val + (uint64_t)tgid * args.n_blocks;
    device const int32_t* bi = blk_idx + (uint64_t)tgid * args.n_blocks;
    const uint tid = sgitg * 32u + tiisg;
    float best_v = -INFINITY; int32_t best_i = 0;
    for (uint i = tid; i < args.n_blocks; i += n_sg * 32u) {
        if (bv[i] > best_v || (bv[i] == best_v && bi[i] < best_i)) { best_v = bv[i]; best_i = bi[i]; }
    }
    threadgroup float sv[32]; threadgroup int32_t si[32];
    const float sg_max = simd_max(best_v);
    const int32_t win_i = simd_min((best_v == sg_max) ? best_i : INT_MAX);
    if (tiisg == 0u) { sv[sgitg] = sg_max; si[sgitg] = win_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u && tiisg == 0u) {
        float fv = sv[0]; int32_t fi = si[0];
        for (uint s = 1u; s < n_sg; ++s) if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) { fv = sv[s]; fi = si[s]; }
        out_tok[tgid] = fi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void d2_logits_argmax_rows(
    device const float* logits [[buffer(0)]],
    device int32_t*     out_tok [[buffer(1)]],
    constant D2ArgmaxArgs& args [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]], uint n_sg [[simdgroups_per_threadgroup]])
{
    if (tgid >= args.M) return;
    device const float* row = logits + (uint64_t)tgid * args.V;
    const uint tid = sgitg * 32u + tiisg;
    const uint stride = n_sg * 32u;
    float best_v = -INFINITY; int32_t best_i = 0;
    for (uint v = tid; v < args.V; v += stride) {
        const float x = row[v];
        if (x > best_v || (x == best_v && (int32_t)v < best_i)) { best_v = x; best_i = (int32_t)v; }
    }
    threadgroup float sv[32]; threadgroup int32_t si[32];
    const float sm = simd_max(best_v);
    const int32_t wi = simd_min((best_v == sm) ? best_i : INT_MAX);
    if (tiisg == 0u) { sv[sgitg] = sm; si[sgitg] = wi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u && tiisg == 0u) {
        float fv = sv[0]; int32_t fi = si[0];
        for (uint s = 1u; s < n_sg; ++s) {
            if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) { fv = sv[s]; fi = si[s]; }
        }
        out_tok[tgid] = fi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---------------------------------------------------------------------------
// 4. Exact-Histogram Batched GPU Sampler (top-p / top-k / min-p / temp Gumbel-max)
// ---------------------------------------------------------------------------
static inline float d2_rng_u01(uint32_t s0, uint32_t s1, uint32_t idx) {
    uint32_t x = s0 ^ (idx * 0x9E3779B9u) ^ (s1 * 0x85EBCA6Bu);
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return clamp((float)(x >> 8) * (1.0f / 16777216.0f), 1.0e-7f, 0.9999999f);
}

kernel void d2_sample_batch_f32(
    device const float*       logits   [[buffer(0)]],
    device const D2SampleCfg* cfgs     [[buffer(1)]],
    device int32_t*           out_tok  [[buffer(2)]],
    device float*             out_prob [[buffer(3)]],
    constant D2SampleArgs&    args     [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]])
{
    if (tgid >= args.M || args.V == 0u) return;
    const D2SampleCfg sc = cfgs[tgid];
    device const float* row = logits + (uint64_t)tgid * args.V;
    const uint tid = sgitg * 32u + tiisg;
    const uint stride = n_sg * 32u;

    threadgroup float sv[32];
    threadgroup int32_t si[32];
    threadgroup atomic_uint h_mass[1024];
    threadgroup atomic_uint h_cnt[1024];
    threadgroup float tg_max;
    threadgroup uint  tg_cut;

    float bv = -INFINITY; int32_t bi = 0;
    for (uint v = tid; v < args.V; v += stride) {
        const float x = row[v];
        if (isfinite(x) && (x > bv || (x == bv && (int32_t)v < bi))) { bv = x; bi = (int32_t)v; }
    }
    const float sm = simd_max(bv);
    const int32_t wi = simd_min((bv == sm) ? bi : INT_MAX);
    if (tiisg == 0u) { sv[sgitg] = sm; si[sgitg] = wi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u && tiisg == 0u) {
        float fv = sv[0]; int32_t fi = si[0];
        for (uint s = 1u; s < n_sg; ++s) {
            if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) { fv = sv[s]; fi = si[s]; }
        }
        tg_max = fv;
        si[0] = fi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sc.inv_temp <= 0.0f) {
        if (tid == 0u) { out_tok[tgid] = si[0]; out_prob[tgid] = 1.0f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }

    const float mx = tg_max;
    const float inv_t = sc.inv_temp;
    const float min_u = (sc.min_p > 0.0f) ? log(sc.min_p) : -1.0e30f;
    const bool no_top_p = (sc.top_p <= 0.0f || sc.top_p >= 0.999999f);

    if (no_top_p && sc.top_k == 0u) {
        float sum_e = 0.0f, best_g = -INFINITY; int32_t best_i = si[0];
        for (uint v = tid; v < args.V; v += stride) {
            const float u = (row[v] - mx) * inv_t;
            if (!isfinite(u) || u < min_u) continue;
            sum_e += exp(u);
            const float u01 = d2_rng_u01(sc.seed_lo, sc.seed_hi, v);
            const float g = u - log(-log(u01));
            if (g > best_g || (g == best_g && (int32_t)v < best_i)) { best_g = g; best_i = (int32_t)v; }
        }
        const float ss = d2_tg_sum_f32(sum_e, tiisg, sgitg, n_sg, sv);
        const float gm = simd_max(best_g);
        const int32_t gi = simd_min((best_g == gm) ? best_i : INT_MAX);
        if (tiisg == 0u) { sv[sgitg] = gm; si[sgitg] = gi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u && tiisg == 0u) {
            float fg = sv[0]; int32_t fi = si[0];
            for (uint s = 1u; s < n_sg; ++s) {
                if (sv[s] > fg || (sv[s] == fg && si[s] < fi)) { fg = sv[s]; fi = si[s]; }
            }
            out_tok[tgid] = fi;
            const float chosen_e = isfinite(row[fi]) ? exp((row[fi] - mx) * inv_t) : 0.0f;
            out_prob[tgid] = (ss > 0.0f) ? (chosen_e / ss) : 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }

    for (uint b = tid; b < 1024u; b += stride) {
        atomic_store_explicit(&h_mass[b], 0u, memory_order_relaxed);
        atomic_store_explicit(&h_cnt[b],  0u, memory_order_relaxed);
    }
    float local_z = 0.0f;
    for (uint v = tid; v < args.V; v += stride) {
        const float u = (row[v] - mx) * inv_t;
        if (!isfinite(u) || u < min_u) continue;
        local_z += exp(u);
    }
    const float Z = d2_tg_sum_f32(local_z, tiisg, sgitg, n_sg, sv);
    const float inv_z = (Z > 0.0f) ? (1.0f / Z) : 0.0f;

    constexpr uint kMassScale = 16777216u;
    for (uint v = tid; v < args.V; v += stride) {
        const float u = (row[v] - mx) * inv_t;
        if (!isfinite(u) || u < min_u) continue;
        const float p = exp(u) * inv_z;
        const uint bin = (uint)clamp((-u) * 64.0f, 0.0f, 1023.0f);
        const uint pm = (uint)(p * (float)kMassScale + 0.5f);
        atomic_fetch_add_explicit(&h_mass[bin], pm, memory_order_relaxed);
        atomic_fetch_add_explicit(&h_cnt[bin],  1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint target_m = no_top_p ? kMassScale : (uint)(clamp(sc.top_p, 0.0f, 1.0f) * (float)kMassScale + 0.5f);
        if (!no_top_p && target_m == 0u) target_m = 1u;
        uint cum_m = 0u, cum_c = 0u;
        uint cut_p = 1023u, cut_k = 1023u;
        bool got_p = no_top_p, got_k = (sc.top_k == 0u);
        for (uint b = 0u; b < 1024u; ++b) {
            cum_m += atomic_load_explicit(&h_mass[b], memory_order_relaxed);
            cum_c += atomic_load_explicit(&h_cnt[b],  memory_order_relaxed);
            if (!got_p && cum_m >= target_m) { cut_p = b; got_p = true; }
            if (!got_k && cum_c >= sc.top_k) { cut_k = b; got_k = true; }
            if (got_p && got_k) break;
        }
        tg_cut = min(cut_p, cut_k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cut = tg_cut;
    float best_g = -INFINITY; int32_t best_i = si[0];
    float kept_z = 0.0f;
    for (uint v = tid; v < args.V; v += stride) {
        const float u = (row[v] - mx) * inv_t;
        if (!isfinite(u) || u < min_u) continue;
        const uint bin = (uint)clamp((-u) * 64.0f, 0.0f, 1023.0f);
        if (bin > cut) continue;
        kept_z += exp(u);
        const float u01 = d2_rng_u01(sc.seed_lo, sc.seed_hi, v);
        const float g = u - log(-log(u01));
        if (g > best_g || (g == best_g && (int32_t)v < best_i)) { best_g = g; best_i = (int32_t)v; }
    }
    const float kz = d2_tg_sum_f32(kept_z, tiisg, sgitg, n_sg, sv);
    const float gm = simd_max(best_g);
    const int32_t gi = simd_min((best_g == gm) ? best_i : INT_MAX);
    if (tiisg == 0u) { sv[sgitg] = gm; si[sgitg] = gi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u && tiisg == 0u) {
        float fg = sv[0]; int32_t fi = si[0];
        for (uint s = 1u; s < n_sg; ++s) {
            if (sv[s] > fg || (sv[s] == fg && si[s] < fi)) { fg = sv[s]; fi = si[s]; }
        }
        out_tok[tgid] = fi;
        const float ce = isfinite(row[fi]) ? exp((row[fi] - mx) * inv_t) : 0.0f;
        out_prob[tgid] = (kz > 0.0f) ? (ce / kz) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
