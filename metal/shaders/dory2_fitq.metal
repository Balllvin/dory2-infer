// Dory 2.0 FITQ 2.0 Metal 4 Kernels (zero-LUT, input_major [K/16, N/16, W])
//   - Covers all 15 unified fq codes (fq0p5..fq6), plain8 (incl. lm_head + fused argmax),
//     int8row (embed_tokens), and FP32 block-128 sign_in/out_signs + Sylvester FWHT.
//   - Cooperative zero-LUT wrapping-uint32 hash decoders (K0/K1, V16_LIN/V16_TERN/U4_V8/Q2/Q3/Q4)
//     with simd_shuffle zero-redundancy loads for fq4/fq4p5/fq5/fq5p5/fq6 and SWAR 4-lane fine.
//   - FP16-ALU A16 GEMV (M=1, M=2..16), M=1 fused rot_out=128 GEMV (with optional MLP chain),
//     M=1 fused GDP 4-proj / GQA 3-proj / L5 2-proj with fused rot_out=128,
//     fused MLP bridge (fwht_out -> relu2 -> fwht_in), batched multi-M fwht_out4,
//     2-stage plain8 LM-head argmax (GEMV + NAX m32), Split-K A16 NAX (m8/m16/m32, BN=32),
//     and NAX matmul2d prefill (BM=32/64/128, BN=64, BK=64, <= 16 KiB TG, direct cT.store).
//   - Supports A16 (half*), F32 (float*), and normative Block-128 dynamic INT8 (A8) with
//     exact factored-centre epilogue and signed-i8 lowering (q ^ 0x80, centre - 128).
// Pure MSL 4.0 -- zero external dependencies.

#include "dory2_quant.h"

#if D2_HAS_NAX
using namespace mpp::tensor_ops;
#endif

// Code IDs matching include/dory2_fitq.h (dory2_fitq_code_t)
constant uint D2_FITQ_NONE    = 0u;
constant uint D2_FITQ_FQ0P5   = 1u;
constant uint D2_FITQ_FQ0P75  = 2u;
constant uint D2_FITQ_FQ1     = 3u;
constant uint D2_FITQ_FQ1P25  = 4u;
constant uint D2_FITQ_FQ1P5   = 5u;
constant uint D2_FITQ_FQ1P75  = 6u;
constant uint D2_FITQ_FQ2     = 7u;
constant uint D2_FITQ_FQ2P5   = 8u;
constant uint D2_FITQ_FQ3     = 9u;
constant uint D2_FITQ_FQ3P5   = 10u;
constant uint D2_FITQ_FQ4     = 11u;
constant uint D2_FITQ_FQ4P5   = 12u;
constant uint D2_FITQ_FQ5     = 13u;
constant uint D2_FITQ_FQ5P5   = 14u;
constant uint D2_FITQ_FQ6     = 15u;
constant uint D2_FITQ_PLAIN8  = 16u;
constant uint D2_FITQ_INT8ROW = 17u;

// Frozen FITQ 2.0 32-bit hash constants (FORMAT.md §2)
constant uint32_t D2_FITQ_K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
constant uint32_t D2_FITQ_K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

// Exact ABI structs matching include/dory2_fitq.h
struct D2FitqFwhtArgs {
    uint32_t M;             // tokens
    uint32_t dim;           // K (dir=0) or N (dir=1), multiple of block_size
    uint32_t block_size;    // rot_in or rot_out (pow2 <= 128; 1 = identity)
    uint32_t dir;           // 0 = input (sign_in -> FWHT), 1 = output (FWHT -> out_signs)
    uint32_t in_is_f16;     // 1 = half*, 0 = float*
    uint32_t out_mode;      // 0 = half* (A16), 1 = float*, 2 = int8_t* A8 + scale + sum_a
    uint32_t relu2_out;     // dir=1 only: apply max(v, 0)^2 after out_signs
    uint32_t a8_block_size; // dir=0, out_mode=2: block size (default 128, pow2 >= 16)
};
static_assert(sizeof(D2FitqFwhtArgs) == 32, "D2FitqFwhtArgs must be 32 bytes");

struct D2FitqFwhtOut4Args {
    uint32_t M;
    uint32_t N0;
    uint32_t N1;
    uint32_t N2;
    uint32_t N3;
    uint32_t block_size;    // 128
    uint32_t out_mode;      // 0 = half*, 1 = float*
    uint32_t _pad0;
};
static_assert(sizeof(D2FitqFwhtOut4Args) == 32, "D2FitqFwhtOut4Args must be 32 bytes");

struct D2FitqEmbedArgs {
    uint32_t n_tokens;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t _pad0;
};
static_assert(sizeof(D2FitqEmbedArgs) == 16, "D2FitqEmbedArgs must be 16 bytes");

struct D2FitqGemvArgs {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t code;
    float    unit;          // stored FP32 unit (1.0f plain8)
    float    centre;        // code centre (128.0f plain8)
    uint32_t act_mode;      // 0 = half* (A16), 1 = float*, 2 = int8_t* block-A8
    uint32_t a8_block_size; // default 128
    uint32_t relu2_out;     // only when rot_out == 1 (or in _m1_rot128)
    uint32_t out_f16;       // 1 = half*, 0 = float*
    uint32_t n_blocks;      // lm_argmax_s1 blocks (256); 0 for GEMV
    uint32_t _pad0;         // rot128 flags: bit0 = chain relu2 -> next_in_signs -> fwht_in
};
static_assert(sizeof(D2FitqGemvArgs) == 48, "D2FitqGemvArgs must be 48 bytes");

struct D2FitqProj4Args {
    uint32_t K;
    uint32_t code;
    uint32_t act_mode;      // 0 = half* (A16), 1 = float*, 2 = int8_t* block-A8
    uint32_t a8_block_size; // default 128
    uint32_t N0;
    uint32_t N1;
    uint32_t N2;
    uint32_t N3;
    float    unit0;
    float    unit1;
    float    unit2;
    float    unit3;
    float    centre;
    uint32_t out_f16;
    uint32_t flags;
    uint32_t _pad0;
};
static_assert(sizeof(D2FitqProj4Args) == 64, "D2FitqProj4Args must be 64 bytes");

struct D2FitqGemmArgs {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t code;
    float    unit;
    float    centre;
    uint32_t act_mode;      // 0 = half* (A16), 1 = float*, 2 = int8_t* block-A8
    uint32_t a8_block_size;
    uint32_t relu2_out;
    uint32_t out_f16;
    uint32_t flags;         // bit0: signed_i8_lower (q ^ 0x80, centre - 128)
    uint32_t _pad0;
};
static_assert(sizeof(D2FitqGemmArgs) == 48, "D2FitqGemmArgs must be 48 bytes");

struct D2FitqNormFwhtArgs {
    uint32_t M;
    uint32_t dim;           // 3072
    uint32_t group_size;    // 384 (GDP group norm) or 256 (loop adapter K)
    uint32_t out_mode;      // 0 = half* (A16), 1 = float*, 2 = int8_t* A8 + scale + sum_a
    float    eps;           // 1e-5f
    float    scale;         // 1.0f
    uint32_t write_y_f16;   // 1 = also write unrotated half* y_f16 (for BF16 b_proj/a_proj)
    uint32_t a8_block_size; // default 128
};
static_assert(sizeof(D2FitqNormFwhtArgs) == 32, "D2FitqNormFwhtArgs must be 32 bytes");

static inline void d2_fitq_write_elem(device void* Y_raw, uint64_t idx, float v, uint32_t relu2_out, uint32_t out_f16) {
    if (relu2_out) v = d2_relu2(v);
    if (out_f16) ((device half*)Y_raw)[idx]  = (half)v;
    else         ((device float*)Y_raw)[idx] = v;
}

static inline uint d2_fitq_tile_words(uint code) {
    switch (code) {
        case D2_FITQ_FQ0P5:  return 4u;
        case D2_FITQ_FQ0P75: return 6u;
        case D2_FITQ_FQ1:    return 8u;
        case D2_FITQ_FQ1P25: return 10u;
        case D2_FITQ_FQ1P5:  return 12u;
        case D2_FITQ_FQ1P75: return 14u;
        case D2_FITQ_FQ2:    return 16u;
        case D2_FITQ_FQ2P5:  return 20u;
        case D2_FITQ_FQ3:    return 24u;
        case D2_FITQ_FQ3P5:  return 28u;
        case D2_FITQ_FQ4:    return 32u;
        case D2_FITQ_FQ4P5:  return 36u;
        case D2_FITQ_FQ5:    return 40u;
        case D2_FITQ_FQ5P5:  return 44u;
        case D2_FITQ_FQ6:    return 48u;
        default:             return 0u;
    }
}

// ---------------------------------------------------------------------------
// 1. int8row Embedding Lookup (embed_tokens: q U8 [V, D], scales F16 [V])
//    Grid: (n_tokens, 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void d2_fitq_embed_int8row(
    device const uint8_t*   q_u8       [[buffer(0)]],
    device const half*      scales_f16 [[buffer(1)]],
    device const int32_t*   toks       [[buffer(2)]],
    device float*           out_f32    [[buffer(3)]],
    constant D2FitqEmbedArgs& a        [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint tgsz  [[threads_per_threadgroup]])
{
    if (tgid >= a.n_tokens) return;
    int32_t tok = toks[tgid];
    if (tok < 0 || (uint32_t)tok >= a.vocab_size) tok = 0;
    const uint32_t D = a.hidden_size;
    const float sc = (float)scales_f16[(uint32_t)tok];
    device const uint8_t* src = q_u8 + (uint64_t)(uint32_t)tok * D;
    device float*         dst = out_f32 + (uint64_t)tgid * D;
    if ((D & 3u) == 0u) {
        const uint D4 = D >> 2;
        device const uchar4* s4 = (device const uchar4*)src;
        device float4*       d4 = (device float4*)dst;
        for (uint i = tiitg; i < D4; i += tgsz) {
            d4[i] = (float4(s4[i]) - 128.0f) * sc;
        }
    } else {
        for (uint i = tiitg; i < D; i += tgsz) {
            dst[i] = ((float)src[i] - 128.0f) * sc;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. FP32 Block-b Sign Flip + Normalized Sylvester FWHT + Optional Block-A8 Quant
//    dir=0: sign_in -> FWHT -> out_mode (0: half*, 1: float*, 2: int8_t* A8 + scale + sum_a)
//    dir=1: FWHT -> out_signs -> optional relu2 -> out_mode (0: half*, 1: float*)
//    Supports in-place (dst == src) when dir==1 && in_is_f16==0 && out_mode==1.
//    Grid: (dim / eff_blk, M, 1), TG: (32, 1, 1) [1 SG per block]
// ---------------------------------------------------------------------------
static inline float4 d2_fitq_apply_signs4(float4 v, device const uint32_t* signs, uint idx0) {
    const uint32_t sw = signs[idx0 >> 5] >> (idx0 & 31u);
    v.x = (sw & 1u) ? -v.x : v.x;
    v.y = (sw & 2u) ? -v.y : v.y;
    v.z = (sw & 4u) ? -v.z : v.z;
    v.w = (sw & 8u) ? -v.w : v.w;
    return v;
}

static inline float4 d2_fitq_fwht_f4(float4 v, uint lane, uint b) {
    if (b <= 1u) return v;
    if (b >= 2u) {
        v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    }
    if (b >= 4u) {
        v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
    }
    for (uint m = 1u; (m << 2) < b; m <<= 1u) {
        const float4 p = simd_shuffle_xor(v, m);
        v = ((lane & m) == 0u) ? (v + p) : (p - v);
    }
    const float sc = (b == 128u) ? 0.08838834764831845f : metal::rsqrt((float)b);
    return v * sc;
}

static inline void d2_fitq_store_act128(
    float4 v, uint m, uint col_base, uint col, uint dim,
    uint out_mode, uint a8_bs, uint lane,
    device void* dst, device float* dst_scale, device float* dst_sum_a)
{
    const uint64_t off4 = ((uint64_t)m * dim + col) >> 2;
    if (out_mode == 0u) {
        ((device half4*)dst)[off4] = half4(v);
    } else if (out_mode == 1u) {
        ((device float4*)dst)[off4] = v;
    } else {
        float amax = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
        if (a8_bs >= 128u) {
            amax = max(simd_max(amax), 1e-8f);
            const float s_inv = 127.0f / amax;
            const float4 qf = clamp(rint(v * s_inv), float4(-127.0f), float4(127.0f));
            ((device char4*)dst)[off4] = char4(int4(qf));
            const float sa = simd_sum((qf.x + qf.y) + (qf.z + qf.w));
            if (lane == 0u) {
                const uint64_t ob = (uint64_t)m * (dim / a8_bs) + (col_base / a8_bs);
                dst_scale[ob] = amax / 127.0f;
                dst_sum_a[ob] = sa;
            }
        } else {
            const uint sub_l = a8_bs >> 2;
            for (uint s = 1u; s < sub_l; s <<= 1u) amax = max(amax, simd_shuffle_xor(amax, s));
            amax = max(amax, 1e-8f);
            const float s_inv = 127.0f / amax;
            const float4 qf = clamp(rint(v * s_inv), float4(-127.0f), float4(127.0f));
            ((device char4*)dst)[off4] = char4(int4(qf));
            float sa = (qf.x + qf.y) + (qf.z + qf.w);
            for (uint s = 1u; s < sub_l; s <<= 1u) sa += simd_shuffle_xor(sa, s);
            if ((lane & (sub_l - 1u)) == 0u) {
                const uint64_t ob = (uint64_t)m * (dim / a8_bs) + (col / a8_bs);
                dst_scale[ob] = amax / 127.0f;
                dst_sum_a[ob] = sa;
            }
        }
    }
}

kernel void d2_fitq_fwht(
    device const void*     src       [[buffer(0)]],
    device const uint32_t* signs     [[buffer(1)]],
    device void*           dst       [[buffer(2)]],
    device float*          dst_scale [[buffer(3)]],
    device float*          dst_sum_a [[buffer(4)]],
    constant D2FitqFwhtArgs& a       [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint blk = tgid.x;
    const uint m   = tgid.y;
    if (m >= a.M) return;

    const uint a8_bs = (a.a8_block_size >= 16u) ? a.a8_block_size : 128u;
    const uint eff_blk = (a.block_size > 1u) ? a.block_size : a8_bs;
    const uint col_base = blk * eff_blk;
    if (col_base >= a.dim) return;
    const uint64_t row_off = (uint64_t)m * a.dim;

    if (eff_blk == 128u) {
        const uint col = col_base + lane * 4u;
        const uint64_t off4 = (row_off + col) >> 2;
        float4 v = (a.in_is_f16 != 0u)
                 ? float4(((device const half4*)src)[off4])
                 : ((device const float4*)src)[off4];

        if (a.dir == 0u) {
            if (a.block_size > 1u) {
                v = d2_fitq_apply_signs4(v, signs, col);
                v = d2_fitq_fwht_f4(v, lane, a.block_size);
            }
            d2_fitq_store_act128(v, m, col_base, col, a.dim, a.out_mode, a8_bs, lane, dst, dst_scale, dst_sum_a);
        } else {
            if (a.block_size > 1u) {
                v = d2_fitq_fwht_f4(v, lane, a.block_size);
                v = d2_fitq_apply_signs4(v, signs, col);
            }
            if (a.relu2_out != 0u) {
                v = float4(d2_relu2(v.x), d2_relu2(v.y), d2_relu2(v.z), d2_relu2(v.w));
            }
            if (a.out_mode == 0u) ((device half4*)dst)[off4]  = half4(v);
            else                  ((device float4*)dst)[off4] = v;
        }
        return;
    }

    // General path for eff_blk in {16, 32, 64} (or any pow2 <= 64)
    const uint elems_per_lane = (eff_blk == 64u) ? 2u : 1u;
    const bool active = (lane * elems_per_lane < eff_blk);
    float2 v2 = float2(0.0f);
    const uint col = col_base + lane * elems_per_lane;
    if (active) {
        if (elems_per_lane == 2u) {
            const uint64_t off2 = (row_off + col) >> 1;
            v2 = (a.in_is_f16 != 0u) ? float2(((device const half2*)src)[off2]) : ((device const float2*)src)[off2];
        } else {
            const uint64_t off1 = row_off + col;
            v2.x = (a.in_is_f16 != 0u) ? (float)((device const half*)src)[off1] : ((device const float*)src)[off1];
        }
    }

    if (a.dir == 0u) {
        if (a.block_size > 1u && active) {
            if ((signs[col >> 5] >> (col & 31u)) & 1u) v2.x = -v2.x;
            if (elems_per_lane == 2u && ((signs[(col + 1u) >> 5] >> ((col + 1u) & 31u)) & 1u)) v2.y = -v2.y;
        }
        if (a.block_size > 1u) {
            if (elems_per_lane == 2u) {
                v2 = float2(v2.x + v2.y, v2.x - v2.y);
                for (uint m_sh = 1u; (m_sh << 1) < a.block_size; m_sh <<= 1u) {
                    const float2 p = simd_shuffle_xor(v2, m_sh);
                    v2 = ((lane & m_sh) == 0u) ? (v2 + p) : (p - v2);
                }
            } else {
                for (uint m_sh = 1u; m_sh < a.block_size; m_sh <<= 1u) {
                    const float p = simd_shuffle_xor(v2.x, m_sh);
                    v2.x = ((lane & m_sh) == 0u) ? (v2.x + p) : (p - v2.x);
                }
            }
            v2 *= metal::rsqrt((float)a.block_size);
        }
        if (a.out_mode == 0u) {
            if (active) {
                if (elems_per_lane == 2u) ((device half2*)dst)[(row_off + col) >> 1] = half2(v2);
                else                      ((device half*)dst)[row_off + col] = (half)v2.x;
            }
        } else if (a.out_mode == 1u) {
            if (active) {
                if (elems_per_lane == 2u) ((device float2*)dst)[(row_off + col) >> 1] = v2;
                else                      ((device float*)dst)[row_off + col] = v2.x;
            }
        } else {
            const uint sub_l = max(1u, min(eff_blk, a8_bs) / elems_per_lane);
            float amax = active ? ((elems_per_lane == 2u) ? max(fabs(v2.x), fabs(v2.y)) : fabs(v2.x)) : 0.0f;
            for (uint s = 1u; s < sub_l; s <<= 1u) amax = max(amax, simd_shuffle_xor(amax, s));
            amax = max(amax, 1e-8f);
            const float s_inv = 127.0f / amax;
            const float2 qf = clamp(rint(v2 * s_inv), float2(-127.0f), float2(127.0f));
            if (active) {
                if (elems_per_lane == 2u) ((device char2*)dst)[(row_off + col) >> 1] = char2(int2(qf));
                else                      ((device int8_t*)dst)[row_off + col] = (int8_t)(int)qf.x;
            }
            float sa = active ? ((elems_per_lane == 2u) ? (qf.x + qf.y) : qf.x) : 0.0f;
            for (uint s = 1u; s < sub_l; s <<= 1u) sa += simd_shuffle_xor(sa, s);
            if (active && (lane & (sub_l - 1u)) == 0u) {
                const uint64_t ob = (uint64_t)m * (a.dim / a8_bs) + (col / a8_bs);
                dst_scale[ob] = amax / 127.0f;
                dst_sum_a[ob] = sa;
            }
        }
    } else {
        if (a.block_size > 1u) {
            if (elems_per_lane == 2u) {
                v2 = float2(v2.x + v2.y, v2.x - v2.y);
                for (uint m_sh = 1u; (m_sh << 1) < a.block_size; m_sh <<= 1u) {
                    const float2 p = simd_shuffle_xor(v2, m_sh);
                    v2 = ((lane & m_sh) == 0u) ? (v2 + p) : (p - v2);
                }
            } else {
                for (uint m_sh = 1u; m_sh < a.block_size; m_sh <<= 1u) {
                    const float p = simd_shuffle_xor(v2.x, m_sh);
                    v2.x = ((lane & m_sh) == 0u) ? (v2.x + p) : (p - v2.x);
                }
            }
            v2 *= metal::rsqrt((float)a.block_size);
            if (active) {
                if ((signs[col >> 5] >> (col & 31u)) & 1u) v2.x = -v2.x;
                if (elems_per_lane == 2u && ((signs[(col + 1u) >> 5] >> ((col + 1u) & 31u)) & 1u)) v2.y = -v2.y;
            }
        }
        if (a.relu2_out != 0u) v2 = float2(d2_relu2(v2.x), d2_relu2(v2.y));
        if (active) {
            if (a.out_mode == 0u) {
                if (elems_per_lane == 2u) ((device half2*)dst)[(row_off + col) >> 1] = half2(v2);
                else                      ((device half*)dst)[row_off + col] = (half)v2.x;
            } else {
                if (elems_per_lane == 2u) ((device float2*)dst)[(row_off + col) >> 1] = v2;
                else                      ((device float*)dst)[row_off + col] = v2.x;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2b. Fused MLP Bridge: FWHT-128(dir=1) -> out_signs -> relu2 -> in_signs -> FWHT-128(dir=0)
//     Eliminates s_mlp_h_f16 DRAM round-trip + separate fwht_in dispatch across all M!
//     Grid: (I / 128, M, 1), TG: (32, 1, 1)
// ---------------------------------------------------------------------------
kernel void d2_fitq_fwht_out_relu2_fwht_in(
    device const float*    src_f32   [[buffer(0)]],
    device const uint32_t* out_signs [[buffer(1)]],
    device const uint32_t* in_signs  [[buffer(2)]],
    device void*           dst       [[buffer(3)]],
    device float*          dst_scale [[buffer(4)]],
    device float*          dst_sum_a [[buffer(5)]],
    constant D2FitqFwhtArgs& a       [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint blk = tgid.x;
    const uint m   = tgid.y;
    if (m >= a.M) return;
    const uint col_base = blk * 128u;
    if (col_base >= a.dim) return;
    const uint col = col_base + lane * 4u;
    const uint64_t off4 = ((uint64_t)m * a.dim + col) >> 2;
    const uint a8_bs = (a.a8_block_size >= 16u) ? a.a8_block_size : 128u;

    float4 v = ((device const float4*)src_f32)[off4];
    v = d2_fitq_fwht_f4(v, lane, 128u);
    v = d2_fitq_apply_signs4(v, out_signs, col);
    v = float4(d2_relu2(v.x), d2_relu2(v.y), d2_relu2(v.z), d2_relu2(v.w));
    v = d2_fitq_apply_signs4(v, in_signs, col);
    v = d2_fitq_fwht_f4(v, lane, 128u);
    d2_fitq_store_act128(v, m, col_base, col, a.dim, a.out_mode, a8_bs, lane, dst, dst_scale, dst_sum_a);
}

// ---------------------------------------------------------------------------
// 2c. Batched Multi-M Output FWHT-128 for up to 4 projections (GDP z/v/k/q or GQA q/k/v)
//     Set N3=0 for GQA 3-proj (N2=N3=0 for 2-proj). In-place safe when out_mode == 1.
//     Grid: ((N0 + N1 + N2 + N3) / 128, M, 1), TG: (32, 1, 1)
// ---------------------------------------------------------------------------
kernel void d2_fitq_fwht_out4(
    device const float*    src0 [[buffer(0)]],
    device const float*    src1 [[buffer(1)]],
    device const float*    src2 [[buffer(2)]],
    device const float*    src3 [[buffer(3)]],
    device const uint32_t* os0  [[buffer(4)]],
    device const uint32_t* os1  [[buffer(5)]],
    device const uint32_t* os2  [[buffer(6)]],
    device const uint32_t* os3  [[buffer(7)]],
    device void*           dst0 [[buffer(8)]],
    device void*           dst1 [[buffer(9)]],
    device void*           dst2 [[buffer(10)]],
    device void*           dst3 [[buffer(11)]],
    constant D2FitqFwhtOut4Args& a [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y;
    if (m >= a.M) return;
    const uint b0 = a.N0 >> 7;
    const uint b1 = a.N1 >> 7;
    const uint b2 = a.N2 >> 7;
    const uint b3 = a.N3 >> 7;
    const uint gx = tgid.x;

    device const float* src;
    device const uint32_t* os;
    device void* dst;
    uint dim, blk;
    if (gx < b0) {
        src = src0; os = os0; dst = dst0; dim = a.N0; blk = gx;
    } else if (gx < b0 + b1) {
        src = src1; os = os1; dst = dst1; dim = a.N1; blk = gx - b0;
    } else if (gx < b0 + b1 + b2) {
        src = src2; os = os2; dst = dst2; dim = a.N2; blk = gx - b0 - b1;
    } else if (gx < b0 + b1 + b2 + b3) {
        src = src3; os = os3; dst = dst3; dim = a.N3; blk = gx - b0 - b1 - b2;
    } else {
        return;
    }

    const uint col = blk * 128u + lane * 4u;
    const uint64_t off4 = ((uint64_t)m * dim + col) >> 2;
    float4 v = ((device const float4*)src)[off4];
    v = d2_fitq_fwht_f4(v, lane, 128u);
    v = d2_fitq_apply_signs4(v, os, col);
    if (a.out_mode == 0u) ((device half4*)dst)[off4]  = half4(v);
    else                  ((device float4*)dst)[off4] = v;
}

// ---------------------------------------------------------------------------
// 2d. Fused Input FWHT-128 Bridges (eliminates 180/192 remaining fwht_in launches!)
//     - d2_fitq_gdp_group_rmsnorm_fwht_in: Gated Group RMSNorm (G=384) -> sign_in -> FWHT-128
//     - d2_fitq_rmsnorm_fwht_in: RMSNorm (D=3072) -> optional y_f16 + sign_in -> FWHT-128
//     - d2_fitq_loop_ad_up_add_bf16_fwht_in_m1: M=1 BF16 rank-256 adapter up + add -> sign_in -> FWHT-128
// ---------------------------------------------------------------------------
kernel void d2_fitq_gdp_group_rmsnorm_fwht_in(
    device const float*         o_in      [[buffer(0)]],
    device const float*         z_in      [[buffer(1)]],
    device const float*         w         [[buffer(2)]],
    device const uint32_t*      in_signs  [[buffer(3)]],
    device void*                dst       [[buffer(4)]],
    device float*               dst_scale [[buffer(5)]],
    device float*               dst_sum_a [[buffer(6)]],
    constant D2FitqNormFwhtArgs& a        [[buffer(7)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  sgitg [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint tok = tgid.x;
    const uint grp = tgid.y;
    const uint G = a.group_size; // 384 = 3 * 128
    if (tok >= a.M || grp * G >= a.dim || sgitg >= 3u) return;
    threadgroup float scratch[32];
    const uint col_base = grp * G + sgitg * 128u;
    const uint col = col_base + lane * 4u;
    const uint64_t off4 = ((uint64_t)tok * a.dim + col) >> 2;
    const uint a8_bs = (a.a8_block_size >= 16u) ? a.a8_block_size : 128u;

    const float4 o4 = ((device const float4*)o_in)[off4];
    const float4 z4 = ((device const float4*)z_in)[off4];
    float4 y = o4 * float4(d2_silu(z4.x), d2_silu(z4.y), d2_silu(z4.z), d2_silu(z4.w));
    const float ss = dot(y, y);
    const float inv = metal::rsqrt(d2_tg_sum_f32(ss, lane, sgitg, 3u, scratch) / (float)G + a.eps);
    y = y * inv * ((device const float4*)w)[col >> 2];
    y = d2_fitq_apply_signs4(y, in_signs, col);
    y = d2_fitq_fwht_f4(y, lane, 128u);
    d2_fitq_store_act128(y, tok, col_base, col, a.dim, a.out_mode, a8_bs, lane, dst, dst_scale, dst_sum_a);
}

kernel void d2_fitq_rmsnorm_fwht_in(
    device const float*         x_f32     [[buffer(0)]],
    device const float*         w         [[buffer(1)]],
    device const uint32_t*      in_signs  [[buffer(2)]],
    device half*                y_f16     [[buffer(3)]],
    device void*                dst       [[buffer(4)]],
    device float*               dst_scale [[buffer(5)]],
    device float*               dst_sum_a [[buffer(6)]],
    constant D2FitqNormFwhtArgs& a        [[buffer(7)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]])
{
    const uint tok = tgid;
    if (tok >= a.M) return;
    threadgroup float scratch[32];
    const uint D = a.dim;
    const uint n_blk = D >> 7;
    const uint a8_bs = (a.a8_block_size >= 16u) ? a.a8_block_size : 128u;
    const uint64_t row_off = (uint64_t)tok * D;
    float ss = 0.0f;

    if (n_blk <= n_sg * 4u) {
        float4 v_reg[4];
        uint nb = 0u;
        for (uint blk = sgitg; blk < n_blk; blk += n_sg) {
            const uint col = blk * 128u + lane * 4u;
            const float4 v = ((device const float4*)x_f32)[(row_off + col) >> 2];
            v_reg[nb++] = v;
            ss += dot(v, v);
        }
        const float inv = metal::rsqrt(d2_tg_sum_f32(ss, lane, sgitg, n_sg, scratch) / (float)D + a.eps) * a.scale;
        uint k = 0u;
        for (uint blk = sgitg; blk < n_blk; blk += n_sg) {
            const uint col_base = blk * 128u;
            const uint col = col_base + lane * 4u;
            const uint64_t off4 = (row_off + col) >> 2;
            float4 y = v_reg[k++] * inv * ((device const float4*)w)[col >> 2];
            if (a.write_y_f16 != 0u) ((device half4*)y_f16)[off4] = half4(y);
            y = d2_fitq_apply_signs4(y, in_signs, col);
            y = d2_fitq_fwht_f4(y, lane, 128u);
            d2_fitq_store_act128(y, tok, col_base, col, D, a.out_mode, a8_bs, lane, dst, dst_scale, dst_sum_a);
        }
    } else {
        for (uint blk = sgitg; blk < n_blk; blk += n_sg) {
            const uint col = blk * 128u + lane * 4u;
            const float4 v = ((device const float4*)x_f32)[(row_off + col) >> 2];
            ss += dot(v, v);
        }
        const float inv = metal::rsqrt(d2_tg_sum_f32(ss, lane, sgitg, n_sg, scratch) / (float)D + a.eps) * a.scale;
        for (uint blk = sgitg; blk < n_blk; blk += n_sg) {
            const uint col_base = blk * 128u;
            const uint col = col_base + lane * 4u;
            const uint64_t off4 = (row_off + col) >> 2;
            float4 y = ((device const float4*)x_f32)[off4] * inv * ((device const float4*)w)[col >> 2];
            if (a.write_y_f16 != 0u) ((device half4*)y_f16)[off4] = half4(y);
            y = d2_fitq_apply_signs4(y, in_signs, col);
            y = d2_fitq_fwht_f4(y, lane, 128u);
            d2_fitq_store_act128(y, tok, col_base, col, D, a.out_mode, a8_bs, lane, dst, dst_scale, dst_sum_a);
        }
    }
}

kernel void d2_fitq_loop_ad_up_add_bf16_fwht_in_m1(
    device const uint8_t*       W_bf16    [[buffer(0)]],
    device const float*         x_r       [[buffer(1)]],
    device const float*         gate      [[buffer(2)]],
    device float*               y_f32     [[buffer(3)]],
    device half*                y_f16     [[buffer(4)]],
    device const uint32_t*      in_signs  [[buffer(5)]],
    device void*                dst       [[buffer(6)]],
    device float*               dst_scale [[buffer(7)]],
    device float*               dst_sum_a [[buffer(8)]],
    constant D2FitqNormFwhtArgs& a        [[buffer(9)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (a.group_size != 256u) return;
    const uint blk128 = tgid;
    const uint col_base = blk128 * 128u;
    if (col_base >= a.dim) return;

    threadgroup half  x_tg[256];
    threadgroup float sy[128];
    const uint tid = sgitg * 32u + lane;
    x_tg[tid] = (half)(x_r[tid] * gate[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r_in_sg = lane >> 3;
    const uint bi = lane & 7u;
    threadgroup const half4* x4 = (threadgroup const half4*)(x_tg + bi * 32u);

    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        const uint rr = sgitg * 16u + p * 4u + r_in_sg;
        const uint n = col_base + rr;
        device const ushort4* wb4 = (device const ushort4*)((device const uint16_t*)W_bf16 + (uint64_t)n * 256ul + (uint64_t)bi * 32ul);
        float val = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const ushort4 u = wb4[j];
            const float4 wv = float4(
                d2_bf16_to_f32(u.x), d2_bf16_to_f32(u.y),
                d2_bf16_to_f32(u.z), d2_bf16_to_f32(u.w));
            val += dot(wv, float4(x4[j]));
        }
        val += simd_shuffle_xor(val, 1u);
        val += simd_shuffle_xor(val, 2u);
        val += simd_shuffle_xor(val, 4u);
        if (bi == 0u) {
            const float out = y_f32[n] + val;
            y_f32[n] = out;
            if (a.write_y_f16 != 0u) y_f16[n] = (half)out;
            sy[rr] = out;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        const uint a8_bs = (a.a8_block_size >= 16u) ? a.a8_block_size : 128u;
        const uint col = col_base + lane * 4u;
        float4 v = ((threadgroup float4*)sy)[lane];
        v = d2_fitq_apply_signs4(v, in_signs, col);
        v = d2_fitq_fwht_f4(v, lane, 128u);
        d2_fitq_store_act128(v, 0u, col_base, col, a.dim, a.out_mode, a8_bs, lane, dst, dst_scale, dst_sum_a);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---------------------------------------------------------------------------
// 3. Zero-LUT Wrapping-uint32 FITQ 2.0 Tile Row Decoders (16 weights = 4x u32)
//    SWAR 4-byte packing: byte e of qw[c4] holds unsigned q[r, 4*c4 + e] in [0..240].
//    Cooperative 16-lane simd_shuffle eliminates redundant coarse/fine loads for
//    fq4, fq4p5, fq5, fq5p5, fq6 (and fq2p5/fq3p5).
// ---------------------------------------------------------------------------
// Zero-multiply nibble-sum SWAR: for every byte b = 16*hi + lo, b - 15*hi == hi + lo (no carry!)
static inline uint32_t d2_fitq_q2_word(uint32_t X) {
    return (X & 0x0F0F0F0Fu) + ((X >> 4) & 0x0F0F0F0Fu);
}

static inline uint32_t d2_fitq_q3_word(uint32_t s, uint ph) {
    const uint32_t A = s * D2_FITQ_K0[ph];
    const uint32_t B = s * D2_FITQ_K1[ph];
    return ((A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
}

static inline uint32_t d2_fitq_q4_word(uint32_t s, uint ph) {
    const uint32_t A = s * D2_FITQ_K0[ph];
    const uint32_t B = s * D2_FITQ_K1[ph];
    return ((A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu))
         + ((B & 0x0F0F0F0Fu) + ((B >> 4) & 0x0F0F0F0Fu));
}

static inline uint32_t d2_fitq_mul3_swar(uint32_t q) { return q + (q << 1); }
static inline uint32_t d2_fitq_mul7_swar(uint32_t f) { return (f << 3) - f; }

// Generic MSB-first circular window extractor (exact for all B == 32*W_c tiles)
static inline uint32_t d2_fitq_extract_state_gen(
    device const uint32_t* wc, uint nw, uint t, uint kS_c, uint L)
{
    const uint B = nw * 32u;
    const uint pos_raw = (t + 1u) * kS_c;
    const uint s0 = (pos_raw >= L) ? (pos_raw - L) : (B + pos_raw - L);
    const uint j = s0 >> 5;
    const uint off = s0 & 31u;
    const uint j1 = (j + 1u == nw) ? 0u : (j + 1u);
    const uint64_t comb = ((uint64_t)wc[j] << 32) | (uint64_t)wc[j1];
    const uint64_t mask = (L == 32u) ? 0xFFFFFFFFull : ((1ull << L) - 1ull);
    return (uint32_t)((comb >> (64u - off - L)) & mask);
}

// Cooperative 16-lane extractor for kS_c=10, L=32 (fq2p5, fq4p5: W_c=20, B=640)
// 1.25 coalesced loads/lane + simd_shuffle + pure 32-bit shifts (down from 8 loads/lane!).
static inline uint4 d2_fitq_states_k10_l32_coop(device const uint32_t* tile, uint r, uint lane) {
    const uint32_t c0 = tile[r];
    const uint32_t c1 = tile[16u + (r & 3u)];
    const uint base = lane & 16u;
    const uint j0   = (r == 0u) ? 19u : ((40u * r - 22u) >> 5);
    const uint off0 = (r == 0u) ? 10u : ((40u * r - 22u) & 31u);
    const uint j1   = (j0 + 1u == 20u) ? 0u : (j0 + 1u);
    const uint j2   = (j1 + 1u == 20u) ? 0u : (j1 + 1u);

    const uint32_t w0_lo = simd_shuffle(c0, base | (j0 & 15u));
    const uint32_t w0_hi = simd_shuffle(c1, base | (j0 & 3u));
    const uint32_t w0    = (j0 < 16u) ? w0_lo : w0_hi;

    const uint32_t w1_lo = simd_shuffle(c0, base | (j1 & 15u));
    const uint32_t w1_hi = simd_shuffle(c1, base | (j1 & 3u));
    const uint32_t w1    = (j1 < 16u) ? w1_lo : w1_hi;

    const uint32_t w2_lo = simd_shuffle(c0, base | (j2 & 15u));
    const uint32_t w2_hi = simd_shuffle(c1, base | (j2 & 3u));
    const uint32_t w2    = (j2 < 16u) ? w2_lo : w2_hi;

    const uint32_t hi32 = (off0 == 0u) ? w0 : ((w0 << off0) | (w1 >> (32u - off0)));
    const uint32_t lo32 = (off0 == 0u) ? w1 : ((w1 << off0) | (w2 >> (32u - off0)));
    return uint4(
        hi32,
        (hi32 << 10) | (lo32 >> 22),
        (hi32 << 20) | (lo32 >> 12),
        (hi32 << 30) | (lo32 >> 2));
}

// Cooperative 16-lane extractor for kS_c=6, L=24 (fq3p5, fq5p5: W_c=12, B=384)
// 0.75 coalesced loads/lane + simd_shuffle + pure 32-bit shifts (down from 8 loads + 4x 64b shifts!).
static inline uint4 d2_fitq_states_k6_l24_coop(device const uint32_t* tile, uint r, uint lane) {
    const uint32_t wc_lane = tile[(r < 12u) ? r : 0u];
    const uint base   = lane & 16u;
    const uint s_base = ((r * 4u - 3u) & 63u) * 6u;
    const uint j0     = s_base >> 5;
    const uint off0   = s_base & 31u;
    const uint j1     = (j0 + 1u == 12u) ? 0u : (j0 + 1u);
    const uint j2     = (j1 + 1u == 12u) ? 0u : (j1 + 1u);

    const uint32_t w0 = simd_shuffle(wc_lane, base | j0);
    const uint32_t w1 = simd_shuffle(wc_lane, base | j1);
    const uint32_t w2 = simd_shuffle(wc_lane, base | j2);

    const uint32_t hi32 = (off0 == 0u) ? w0 : ((w0 << off0) | (w1 >> (32u - off0)));
    const uint32_t lo32 = (off0 == 0u) ? w1 : ((w1 << off0) | (w2 >> (32u - off0)));
    return uint4(
        hi32 >> 8,
        (hi32 >> 2) & 0xFFFFFFu,
        ((hi32 << 4) | (lo32 >> 28)) & 0xFFFFFFu,
        ((hi32 << 10) | (lo32 >> 22)) & 0xFFFFFFu);
}

// Fast 16-lane cooperative decoder (uses 1-cycle simd_shuffle across lanes (lane & 16) + 0..15)
// Caller MUST ensure lanes (lane & 16) + 0..15 execute uniformly (all 16 rows of the same tile).
template <uint CODE>
static inline uint4 d2_fitq_decode_row16_spec(
    device const uint32_t* tile, uint r, uint lane)
{
    if constexpr (CODE == D2_FITQ_FQ4) {
        // W=32: W_c=16 (kS_c=8, L=32), W_f=16 (f_bits=2), Q3, sc=1, delta=4
        const uint32_t w_cur  = tile[r];
        const uint32_t w_prev = simd_shuffle(w_cur, (lane & 16u) | ((r - 1u) & 15u));
        const uint32_t fw     = tile[16u + r];
        const uint32_t s0 = (w_prev << 8)  | (w_cur >> 24);
        const uint32_t s1 = (w_prev << 16) | (w_cur >> 16);
        const uint32_t s2 = (w_prev << 24) | (w_cur >> 8);
        const uint32_t s3 = w_cur;
        return uint4(
            d2_fitq_q3_word(s0, 0u) + ((fw & 0x03030303u) << 2),
            d2_fitq_q3_word(s1, 1u) + (((fw >> 2) & 0x03030303u) << 2),
            d2_fitq_q3_word(s2, 2u) + (((fw >> 4) & 0x03030303u) << 2),
            d2_fitq_q3_word(s3, 3u) + (((fw >> 6) & 0x03030303u) << 2));
    } else if constexpr (CODE == D2_FITQ_FQ4P5) {
        // W=36: W_c=20 (kS_c=10, L=32), W_f=16 (f_bits=2), Q3, sc=1, delta=4
        const uint4 st = d2_fitq_states_k10_l32_coop(tile, r, lane);
        const uint32_t fw = tile[20u + r];
        return uint4(
            d2_fitq_q3_word(st.x, 0u) + ((fw & 0x03030303u) << 2),
            d2_fitq_q3_word(st.y, 1u) + (((fw >> 2) & 0x03030303u) << 2),
            d2_fitq_q3_word(st.z, 2u) + (((fw >> 4) & 0x03030303u) << 2),
            d2_fitq_q3_word(st.w, 3u) + (((fw >> 6) & 0x03030303u) << 2));
    } else if constexpr (CODE == D2_FITQ_FQ5) {
        // W=40: W_c=16 (kS_c=8, L=32), W_f=24 (f_bits=3), Q3, sc=4, delta=7
        const uint32_t w_cur  = tile[r];
        const uint32_t w_prev = simd_shuffle(w_cur, (lane & 16u) | ((r - 1u) & 15u));
        const uint g = r >> 1;
        const bool is_odd = ((r & 1u) != 0u);
        const uint32_t a0 = tile[16u + 3u * g + (is_odd ? 2u : 0u)];
        const uint32_t a1 = is_odd ? 0u : tile[16u + 3u * g + 1u];
        const uint32_t peer0 = simd_shuffle_xor(a0, 1u);
        const uint32_t peer1 = simd_shuffle_xor(a1, 1u);
        uint32_t f0, f1, f2, f3;
        if (!is_odd) {
            f0 = a0 & 0x07070707u;
            f1 = (a0 >> 3) & 0x07070707u;
            f2 = a1 & 0x07070707u;
            f3 = (a1 >> 3) & 0x07070707u;
        } else {
            f0 = a0 & 0x07070707u;
            f1 = (a0 >> 3) & 0x07070707u;
            f2 = ((peer0 >> 6) & 0x03030303u) | ((peer1 >> 4) & 0x04040404u);
            f3 = ((peer1 >> 7) & 0x01010101u) | ((a0 >> 5) & 0x06060606u);
        }
        const uint32_t s0 = (w_prev << 8)  | (w_cur >> 24);
        const uint32_t s1 = (w_prev << 16) | (w_cur >> 16);
        const uint32_t s2 = (w_prev << 24) | (w_cur >> 8);
        const uint32_t s3 = w_cur;
        return uint4(
            (d2_fitq_q3_word(s0, 0u) << 2) + d2_fitq_mul7_swar(f0),
            (d2_fitq_q3_word(s1, 1u) << 2) + d2_fitq_mul7_swar(f1),
            (d2_fitq_q3_word(s2, 2u) << 2) + d2_fitq_mul7_swar(f2),
            (d2_fitq_q3_word(s3, 3u) << 2) + d2_fitq_mul7_swar(f3));
    } else if constexpr (CODE == D2_FITQ_FQ5P5) {
        // W=44: W_c=12 (kS_c=6, L=24), W_f=32 (f_bits=4), Q3, sc=3, delta=4
        const uint4 st = d2_fitq_states_k6_l24_coop(tile, r, lane);
        const uint2 fw = ((device const uint2*)(tile + 12u))[r];
        return uint4(
            d2_fitq_mul3_swar(d2_fitq_q3_word(st.x, 0u)) + ((fw.x & 0x0F0F0F0Fu) << 2),
            d2_fitq_mul3_swar(d2_fitq_q3_word(st.y, 1u)) + (((fw.x >> 4) & 0x0F0F0F0Fu) << 2),
            d2_fitq_mul3_swar(d2_fitq_q3_word(st.z, 2u)) + ((fw.y & 0x0F0F0F0Fu) << 2),
            d2_fitq_mul3_swar(d2_fitq_q3_word(st.w, 3u)) + (((fw.y >> 4) & 0x0F0F0F0Fu) << 2));
    } else if constexpr (CODE == D2_FITQ_FQ6) {
        // W=48: W_c=16 (kS_c=8, L=32), W_f=32 (f_bits=4), Q4, sc=3, delta=4
        const uint32_t w_cur  = tile[r];
        const uint32_t w_prev = simd_shuffle(w_cur, (lane & 16u) | ((r - 1u) & 15u));
        const uint2 fw        = ((device const uint2*)(tile + 16u))[r];
        const uint32_t s0 = (w_prev << 8)  | (w_cur >> 24);
        const uint32_t s1 = (w_prev << 16) | (w_cur >> 16);
        const uint32_t s2 = (w_prev << 24) | (w_cur >> 8);
        const uint32_t s3 = w_cur;
        return uint4(
            d2_fitq_mul3_swar(d2_fitq_q4_word(s0, 0u)) + ((fw.x & 0x0F0F0F0Fu) << 2),
            d2_fitq_mul3_swar(d2_fitq_q4_word(s1, 1u)) + (((fw.x >> 4) & 0x0F0F0F0Fu) << 2),
            d2_fitq_mul3_swar(d2_fitq_q4_word(s2, 2u)) + ((fw.y & 0x0F0F0F0Fu) << 2),
            d2_fitq_mul3_swar(d2_fitq_q4_word(s3, 3u)) + (((fw.y >> 4) & 0x0F0F0F0Fu) << 2));
    } else {
        return uint4(0u);
    }
}

// Generic all-15-code tile row decoder (fq0p5..fq6, bit-exact with FORMAT.md §2)
static inline uint4 d2_fitq_decode_row16_any(
    device const uint32_t* tile, uint code, uint r, uint lane)
{
    if (code == D2_FITQ_FQ4)   return d2_fitq_decode_row16_spec<D2_FITQ_FQ4>(tile, r, lane);
    if (code == D2_FITQ_FQ4P5) return d2_fitq_decode_row16_spec<D2_FITQ_FQ4P5>(tile, r, lane);
    if (code == D2_FITQ_FQ5)   return d2_fitq_decode_row16_spec<D2_FITQ_FQ5>(tile, r, lane);
    if (code == D2_FITQ_FQ5P5) return d2_fitq_decode_row16_spec<D2_FITQ_FQ5P5>(tile, r, lane);
    if (code == D2_FITQ_FQ6)   return d2_fitq_decode_row16_spec<D2_FITQ_FQ6>(tile, r, lane);

    if (code == D2_FITQ_FQ0P5) {
        const uint32_t s = d2_fitq_extract_state_gen(tile, 4u, r, 8u, 32u);
        const uint32_t A = s * D2_FITQ_K0[r & 3u];
        return uint4(A & 0x03030303u, (A >> 2) & 0x03030303u, (A >> 4) & 0x03030303u, (A >> 6) & 0x03030303u);
    }
    if (code == D2_FITQ_FQ0P75) {
        const uint32_t s = d2_fitq_extract_state_gen(tile, 6u, r, 12u, 32u);
        const uint32_t A = s * D2_FITQ_K0[r & 3u];
        const uint32_t S = A - ((A >> 1) & 0x55555555u);
        return uint4(S & 0x03030303u, (S >> 2) & 0x03030303u, (S >> 4) & 0x03030303u, (S >> 6) & 0x03030303u);
    }
    if (code == D2_FITQ_FQ1) {
        const uint t0 = r << 1;
        const uint32_t A0 = d2_fitq_extract_state_gen(tile, 8u, t0 + 0u, 8u, 32u) * D2_FITQ_K0[t0 & 3u];
        const uint32_t A1 = d2_fitq_extract_state_gen(tile, 8u, t0 + 1u, 8u, 32u) * D2_FITQ_K0[(t0 + 1u) & 3u];
        return uint4(A0 & 0x0F0F0F0Fu, (A0 >> 4) & 0x0F0F0F0Fu, A1 & 0x0F0F0F0Fu, (A1 >> 4) & 0x0F0F0F0Fu);
    }
    if (code == D2_FITQ_FQ1P25 || code == D2_FITQ_FQ1P5) {
        const uint nw = (code == D2_FITQ_FQ1P25) ? 10u : 12u;
        const uint ks = (code == D2_FITQ_FQ1P25) ? 10u : 12u;
        const uint t0 = r << 1;
        const uint32_t s0 = d2_fitq_extract_state_gen(tile, nw, t0 + 0u, ks, 32u);
        const uint32_t s1 = d2_fitq_extract_state_gen(tile, nw, t0 + 1u, ks, 32u);
        const uint ph0 = t0 & 3u, ph1 = (t0 + 1u) & 3u;
        return uint4(
            d2_fitq_q2_word(s0 * D2_FITQ_K0[ph0]), d2_fitq_q2_word(s0 * D2_FITQ_K1[ph0]),
            d2_fitq_q2_word(s1 * D2_FITQ_K0[ph1]), d2_fitq_q2_word(s1 * D2_FITQ_K1[ph1]));
    }
    if (code == D2_FITQ_FQ1P75) {
        const uint t0 = r << 2;
        return uint4(
            d2_fitq_q2_word(d2_fitq_extract_state_gen(tile, 14u, t0 + 0u, 7u, 32u) * D2_FITQ_K0[0]),
            d2_fitq_q2_word(d2_fitq_extract_state_gen(tile, 14u, t0 + 1u, 7u, 32u) * D2_FITQ_K0[1]),
            d2_fitq_q2_word(d2_fitq_extract_state_gen(tile, 14u, t0 + 2u, 7u, 32u) * D2_FITQ_K0[2]),
            d2_fitq_q2_word(d2_fitq_extract_state_gen(tile, 14u, t0 + 3u, 7u, 32u) * D2_FITQ_K0[3]));
    }
    if (code == D2_FITQ_FQ2) {
        const uint32_t w_cur  = tile[r];
        const uint32_t w_prev = simd_shuffle(w_cur, (lane & 16u) | ((r - 1u) & 15u));
        return uint4(
            d2_fitq_q3_word((w_prev << 8)  | (w_cur >> 24), 0u),
            d2_fitq_q3_word((w_prev << 16) | (w_cur >> 16), 1u),
            d2_fitq_q3_word((w_prev << 24) | (w_cur >> 8),  2u),
            d2_fitq_q3_word(w_cur, 3u));
    }
    if (code == D2_FITQ_FQ2P5) {
        const uint4 st = d2_fitq_states_k10_l32_coop(tile, r, lane);
        return uint4(
            d2_fitq_q3_word(st.x, 0u), d2_fitq_q3_word(st.y, 1u),
            d2_fitq_q3_word(st.z, 2u), d2_fitq_q3_word(st.w, 3u));
    }
    if (code == D2_FITQ_FQ3) {
        const uint32_t w_cur  = tile[r];
        const uint32_t w_prev = simd_shuffle(w_cur, (lane & 16u) | ((r - 1u) & 15u));
        const uint32_t fw = tile[16u + (r >> 1)] >> ((r & 1u) * 4u);
        return uint4(
            d2_fitq_q2_word(((w_prev << 8)  | (w_cur >> 24)) * D2_FITQ_K0[0]) + ((fw & 0x01010101u) << 3),
            d2_fitq_q2_word(((w_prev << 16) | (w_cur >> 16)) * D2_FITQ_K0[1]) + (((fw >> 1) & 0x01010101u) << 3),
            d2_fitq_q2_word(((w_prev << 24) | (w_cur >> 8))  * D2_FITQ_K0[2]) + (((fw >> 2) & 0x01010101u) << 3),
            d2_fitq_q2_word(w_cur * D2_FITQ_K0[3])                            + (((fw >> 3) & 0x01010101u) << 3));
    }
    if (code == D2_FITQ_FQ3P5) {
        const uint4 st = d2_fitq_states_k6_l24_coop(tile, r, lane);
        const uint32_t fw = tile[12u + r];
        return uint4(
            d2_fitq_q2_word(st.x * D2_FITQ_K0[0]) + ((fw & 0x03030303u) << 2),
            d2_fitq_q2_word(st.y * D2_FITQ_K0[1]) + (((fw >> 2) & 0x03030303u) << 2),
            d2_fitq_q2_word(st.z * D2_FITQ_K0[2]) + (((fw >> 4) & 0x03030303u) << 2),
            d2_fitq_q2_word(st.w * D2_FITQ_K0[3]) + (((fw >> 6) & 0x03030303u) << 2));
    }
    return uint4(0u);
}

// Integer 16-element dot product: sum_{i=0..15} (unsigned byte q[i]) * (signed byte a[i])
static inline int32_t d2_fitq_idot16_u8_s8(uint4 qw, device const char4* a4) {
    const int4 q0 = int4(as_type<uchar4>(qw.x)), q1 = int4(as_type<uchar4>(qw.y));
    const int4 q2 = int4(as_type<uchar4>(qw.z)), q3 = int4(as_type<uchar4>(qw.w));
    const int4 p = q0 * int4(a4[0]) + q1 * int4(a4[1]) + q2 * int4(a4[2]) + q3 * int4(a4[3]);
    return (p.x + p.y) + (p.z + p.w);
}

// Phased FP16-ALU dot product for A16 (half*): exact 2^-7 scaling (0 mantissa bits lost),
// 4x fewer live regs than float4 dot + sx, 2x FP16 ALU rate, safe for relu2!
// Caller multiplies final accumulated sum by 128.0f.
static inline float d2_fitq_fdot16_u8_h4_s128(uint4 qw, device const half4* x4, half m_hc) {
    const half inv128 = 0.0078125h;
    const half sl = dot(fma(half4(as_type<uchar4>(qw.x)), inv128, m_hc), x4[0])
                  + dot(fma(half4(as_type<uchar4>(qw.y)), inv128, m_hc), x4[1]);
    const half sh = dot(fma(half4(as_type<uchar4>(qw.z)), inv128, m_hc), x4[2])
                  + dot(fma(half4(as_type<uchar4>(qw.w)), inv128, m_hc), x4[3]);
    return (float)sl + (float)sh;
}

static inline float d2_fitq_fdot16_u8_f4(uint4 qw, device const float4* x4, float centre) {
    const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
    const float s = (dot(float4(as_type<uchar4>(qw.x)), x0) + dot(float4(as_type<uchar4>(qw.y)), x1))
                  + (dot(float4(as_type<uchar4>(qw.z)), x2) + dot(float4(as_type<uchar4>(qw.w)), x3));
    const float4 sx = (x0 + x1) + (x2 + x3);
    return fma(-centre, (sx.x + sx.y) + (sx.z + sx.w), s);
}

// ---------------------------------------------------------------------------
// 4. M=1 GEMV (Grid: (N/16, 1, 1), TG: (128, 1, 1))
//    - Packed codes: 4 SGs split K/16 by 8; FP16-ALU A16 + cooperative tile decode.
//    - plain8 (row-major U8 [N, K]): 4 SGs x 4 rows/SG with coalesced uint4 + FP16-ALU.
// ---------------------------------------------------------------------------
static inline void d2_fitq_gemv_plain8_m1_impl(
    device const uint8_t* W, device const float* s_row,
    device const void* X, device const float* x_scale, device const float* x_sum_a,
    device void* Y_raw, constant D2FitqGemvArgs& a,
    uint tgid, uint sgitg, uint lane)
{
    const uint n0 = tgid * 16u + sgitg * 4u;
    if (n0 >= a.N) return;
    const uint K = a.K;
    const uint k16 = K >> 4;
    const uint a8_bs = (a.a8_block_size >= 16u) ? a.a8_block_size : 128u;
    const uint n_a8 = K / a8_bs;

    device const uint4* r0 = (device const uint4*)(W + (uint64_t)(n0 + 0u) * K);
    device const uint4* r1 = (device const uint4*)(W + (uint64_t)min(n0 + 1u, a.N - 1u) * K);
    device const uint4* r2 = (device const uint4*)(W + (uint64_t)min(n0 + 2u, a.N - 1u) * K);
    device const uint4* r3 = (device const uint4*)(W + (uint64_t)min(n0 + 3u, a.N - 1u) * K);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float c_sum = 0.0f;
    if (a.act_mode == 0u) {
        const half inv128 = 0.0078125h;
        const half m_hc = -(half)a.centre * inv128;
        for (uint i = lane; i < k16; i += 32u) {
            device const half4* x4 = (device const half4*)((device const half*)X + i * 16u);
            const uint4 q0 = r0[i], q1 = r1[i], q2 = r2[i], q3 = r3[i];
            const half4 x0 = x4[0], x1 = x4[1];
            half s0l = dot(fma(half4(as_type<uchar4>(q0.x)), inv128, m_hc), x0)
                     + dot(fma(half4(as_type<uchar4>(q0.y)), inv128, m_hc), x1);
            half s1l = dot(fma(half4(as_type<uchar4>(q1.x)), inv128, m_hc), x0)
                     + dot(fma(half4(as_type<uchar4>(q1.y)), inv128, m_hc), x1);
            half s2l = dot(fma(half4(as_type<uchar4>(q2.x)), inv128, m_hc), x0)
                     + dot(fma(half4(as_type<uchar4>(q2.y)), inv128, m_hc), x1);
            half s3l = dot(fma(half4(as_type<uchar4>(q3.x)), inv128, m_hc), x0)
                     + dot(fma(half4(as_type<uchar4>(q3.y)), inv128, m_hc), x1);
            const half4 x2 = x4[2], x3 = x4[3];
            half s0h = dot(fma(half4(as_type<uchar4>(q0.z)), inv128, m_hc), x2)
                     + dot(fma(half4(as_type<uchar4>(q0.w)), inv128, m_hc), x3);
            half s1h = dot(fma(half4(as_type<uchar4>(q1.z)), inv128, m_hc), x2)
                     + dot(fma(half4(as_type<uchar4>(q1.w)), inv128, m_hc), x3);
            half s2h = dot(fma(half4(as_type<uchar4>(q2.z)), inv128, m_hc), x2)
                     + dot(fma(half4(as_type<uchar4>(q2.w)), inv128, m_hc), x3);
            half s3h = dot(fma(half4(as_type<uchar4>(q3.z)), inv128, m_hc), x2)
                     + dot(fma(half4(as_type<uchar4>(q3.w)), inv128, m_hc), x3);
            acc0 += (float)s0l + (float)s0h;
            acc1 += (float)s1l + (float)s1h;
            acc2 += (float)s2l + (float)s2h;
            acc3 += (float)s3l + (float)s3h;
        }
    } else if (a.act_mode == 1u) {
        for (uint i = lane; i < k16; i += 32u) {
            device const float4* x4 = (device const float4*)((device const float*)X + i * 16u);
            const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
            const float4 sx = (x0 + x1) + (x2 + x3);
            const float mc = -a.centre * ((sx.x + sx.y) + (sx.z + sx.w));
            const uint4 q0 = r0[i], q1 = r1[i], q2 = r2[i], q3 = r3[i];
            acc0 += (dot(float4(as_type<uchar4>(q0.x)), x0) + dot(float4(as_type<uchar4>(q0.y)), x1))
                  + (dot(float4(as_type<uchar4>(q0.z)), x2) + dot(float4(as_type<uchar4>(q0.w)), x3)) + mc;
            acc1 += (dot(float4(as_type<uchar4>(q1.x)), x0) + dot(float4(as_type<uchar4>(q1.y)), x1))
                  + (dot(float4(as_type<uchar4>(q1.z)), x2) + dot(float4(as_type<uchar4>(q1.w)), x3)) + mc;
            acc2 += (dot(float4(as_type<uchar4>(q2.x)), x0) + dot(float4(as_type<uchar4>(q2.y)), x1))
                  + (dot(float4(as_type<uchar4>(q2.z)), x2) + dot(float4(as_type<uchar4>(q2.w)), x3)) + mc;
            acc3 += (dot(float4(as_type<uchar4>(q3.x)), x0) + dot(float4(as_type<uchar4>(q3.y)), x1))
                  + (dot(float4(as_type<uchar4>(q3.z)), x2) + dot(float4(as_type<uchar4>(q3.w)), x3)) + mc;
        }
    } else {
        for (uint i = lane; i < k16; i += 32u) {
            const float sc = x_scale[(i * 16u) / a8_bs];
            device const char4* a4 = (device const char4*)((device const int8_t*)X + i * 16u);
            acc0 = fma(sc, (float)d2_fitq_idot16_u8_s8(r0[i], a4), acc0);
            acc1 = fma(sc, (float)d2_fitq_idot16_u8_s8(r1[i], a4), acc1);
            acc2 = fma(sc, (float)d2_fitq_idot16_u8_s8(r2[i], a4), acc2);
            acc3 = fma(sc, (float)d2_fitq_idot16_u8_s8(r3[i], a4), acc3);
        }
        float cs = 0.0f;
        for (uint b = lane; b < n_a8; b += 32u) cs = fma(x_scale[b], x_sum_a[b], cs);
        c_sum = simd_sum(cs);
    }

    const float u = (a.act_mode == 0u) ? (a.unit * 128.0f) : a.unit;
    const float o0 = simd_sum(acc0) - a.centre * c_sum;
    const float o1 = simd_sum(acc1) - a.centre * c_sum;
    const float o2 = simd_sum(acc2) - a.centre * c_sum;
    const float o3 = simd_sum(acc3) - a.centre * c_sum;
    if (lane == 0u) {
        d2_fitq_write_elem(Y_raw, n0 + 0u, s_row[n0 + 0u] * u * o0, a.relu2_out, a.out_f16);
        if (n0 + 1u < a.N) d2_fitq_write_elem(Y_raw, n0 + 1u, s_row[n0 + 1u] * u * o1, a.relu2_out, a.out_f16);
        if (n0 + 2u < a.N) d2_fitq_write_elem(Y_raw, n0 + 2u, s_row[n0 + 2u] * u * o2, a.relu2_out, a.out_f16);
        if (n0 + 3u < a.N) d2_fitq_write_elem(Y_raw, n0 + 3u, s_row[n0 + 3u] * u * o3, a.relu2_out, a.out_f16);
    }
}

template <uint CODE>
static inline void d2_fitq_gemv_m1_impl(
    device const uint8_t* W_raw, device const float* s_row,
    device const void* X, device const float* x_scale, device const float* x_sum_a,
    device void* Y_raw, constant D2FitqGemvArgs& a,
    threadgroup float s_red[4][16],
    uint tgid, uint sgitg, uint lane)
{
    if constexpr (CODE == D2_FITQ_PLAIN8) {
        d2_fitq_gemv_plain8_m1_impl(W_raw, s_row, X, x_scale, x_sum_a, Y_raw, a, tgid, sgitg, lane);
        return;
    }
    if constexpr (CODE == 0u) {
        if (a.code == D2_FITQ_PLAIN8) {
            d2_fitq_gemv_plain8_m1_impl(W_raw, s_row, X, x_scale, x_sum_a, Y_raw, a, tgid, sgitg, lane);
            return;
        }
    }

    const uint nt = tgid;
    const uint n_nt = a.N >> 4;
    if (nt >= n_nt) return;
    const uint n_kt = a.K >> 4;
    const uint W_words = (CODE == 0u) ? d2_fitq_tile_words(a.code) : d2_fitq_tile_words(CODE);
    const uint r = lane & 15u;
    const uint kh = lane >> 4;
    const uint a8_bs = (a.a8_block_size >= 16u) ? a.a8_block_size : 128u;
    const uint n_a8 = a.K / a8_bs;
    device const uint32_t* streams = (device const uint32_t*)W_raw;
    const half m_hc = -(half)a.centre * 0.0078125h;

    float acc = 0.0f;
    if (a.act_mode == 0u) {
        device const half* Xh = (device const half*)X;
        for (uint kt = sgitg * 2u + kh; kt < n_kt; kt += 8u) {
            device const uint32_t* tile = streams + ((uint64_t)kt * n_nt + nt) * W_words;
            const uint4 qw = (CODE == 0u)
                           ? d2_fitq_decode_row16_any(tile, a.code, r, lane)
                           : d2_fitq_decode_row16_spec<CODE>(tile, r, lane);
            acc += d2_fitq_fdot16_u8_h4_s128(qw, (device const half4*)(Xh + kt * 16u), m_hc);
        }
    } else if (a.act_mode == 1u) {
        device const float* Xf = (device const float*)X;
        for (uint kt = sgitg * 2u + kh; kt < n_kt; kt += 8u) {
            device const uint32_t* tile = streams + ((uint64_t)kt * n_nt + nt) * W_words;
            const uint4 qw = (CODE == 0u)
                           ? d2_fitq_decode_row16_any(tile, a.code, r, lane)
                           : d2_fitq_decode_row16_spec<CODE>(tile, r, lane);
            acc += d2_fitq_fdot16_u8_f4(qw, (device const float4*)(Xf + kt * 16u), a.centre);
        }
    } else {
        device const int8_t* Xi = (device const int8_t*)X;
        for (uint kt = sgitg * 2u + kh; kt < n_kt; kt += 8u) {
            device const uint32_t* tile = streams + ((uint64_t)kt * n_nt + nt) * W_words;
            const uint4 qw = (CODE == 0u)
                           ? d2_fitq_decode_row16_any(tile, a.code, r, lane)
                           : d2_fitq_decode_row16_spec<CODE>(tile, r, lane);
            const float sc = x_scale[(kt * 16u) / a8_bs];
            acc = fma(sc, (float)d2_fitq_idot16_u8_s8(qw, (device const char4*)(Xi + kt * 16u)), acc);
        }
    }

    acc += simd_shuffle_xor(acc, 16u);
    if (kh == 0u) s_red[sgitg][r] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        float c_sum = 0.0f;
        if (a.act_mode == 2u) {
            float cs = 0.0f;
            for (uint b = lane; b < n_a8; b += 32u) cs = fma(x_scale[b], x_sum_a[b], cs);
            c_sum = simd_sum(cs);
        }
        if (kh == 0u) {
            const float tot = (s_red[0][r] + s_red[1][r]) + (s_red[2][r] + s_red[3][r]);
            const uint n = nt * 16u + r;
            const float u = (a.act_mode == 0u) ? (a.unit * 128.0f) : a.unit;
            const float yv = s_row[n] * u * (tot - a.centre * c_sum);
            d2_fitq_write_elem(Y_raw, n, yv, a.relu2_out, a.out_f16);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#define DEF_FITQ_GEMV_M1(NAME, CODE_VAL) \
kernel void NAME( \
    device const uint8_t* W [[buffer(0)]], device const float* s_row [[buffer(1)]], \
    device const void* X [[buffer(2)]], device const float* x_scale [[buffer(3)]], \
    device const float* x_sum_a [[buffer(4)]], device void* Y [[buffer(5)]], \
    constant D2FitqGemvArgs& a [[buffer(6)]], \
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float s_red[4][16]; \
    d2_fitq_gemv_m1_impl<CODE_VAL>(W, s_row, X, x_scale, x_sum_a, Y, a, s_red, tgid, sgitg, lane); \
}

DEF_FITQ_GEMV_M1(d2_fitq_gemv_m1,        0u)
DEF_FITQ_GEMV_M1(d2_fitq_gemv_fq4_m1,    D2_FITQ_FQ4)
DEF_FITQ_GEMV_M1(d2_fitq_gemv_fq4p5_m1,  D2_FITQ_FQ4P5)
DEF_FITQ_GEMV_M1(d2_fitq_gemv_fq5_m1,    D2_FITQ_FQ5)
DEF_FITQ_GEMV_M1(d2_fitq_gemv_fq5p5_m1,  D2_FITQ_FQ5P5)
DEF_FITQ_GEMV_M1(d2_fitq_gemv_fq6_m1,    D2_FITQ_FQ6)
DEF_FITQ_GEMV_M1(d2_fitq_gemv_plain8_m1, D2_FITQ_PLAIN8)

// ---------------------------------------------------------------------------
// 4b. M=1 Fused rot_out=128 GEMV (Grid: (N/128, 1, 1), TG: (256, 1, 1))
//     8 SGs process 8 contiguous input_major N-tiles (1 N-tile/SG = 128 rows):
//       - 1,024..1,536 B contiguous DRAM bursts per kt, 8x X L1 reuse, minimal regs
//       - Zero K-reduction TG barriers (2 K-tiles/SG reduced via simd_shuffle_xor)
//       - 512 B TG sy[128] -> SG 0 runs FWHT-128 -> out_signs -> optional relu2
//       - _pad0 bit 0 (chain_fwht_in): also chains relu2 -> next_in_signs -> FWHT-128
//         and writes directly in act_mode (s_fitq_x for mlp_down)!
// ---------------------------------------------------------------------------
template <uint CODE>
static inline void d2_fitq_gemv_m1_rot128_body(
    device const uint8_t* W_raw, device const float* s_row,
    device const void* X, device const float* x_scale, device const float* x_sum_a,
    device const uint32_t* out_signs, device void* Y_raw,
    device const uint32_t* next_in_signs, device float* next_scale, device float* next_sum_a,
    uint N, uint K, uint code_dyn, float unit, float centre,
    uint act_mode, uint a8_bs, uint relu2_out, uint out_f16, uint rot_flags,
    threadgroup float sy[128], uint blk128, uint sgitg, uint lane)
{
    const uint n_blk = N >> 7;
    if (blk128 >= n_blk) return;
    const uint n_a8 = K / a8_bs;
    const float u = (act_mode == 0u) ? (unit * 128.0f) : unit;
    const half m_hc = -(half)centre * 0.0078125h;
    const bool is_plain8 = (CODE == D2_FITQ_PLAIN8) || (CODE == 0u && code_dyn == D2_FITQ_PLAIN8);

    float c_sum = 0.0f;
    if (act_mode == 2u) {
        float cs = 0.0f;
        for (uint b = lane; b < n_a8; b += 32u) cs = fma(x_scale[b], x_sum_a[b], cs);
        c_sum = simd_sum(cs);
    }

    if (is_plain8) {
        const uint k16 = K >> 4;
        const uint n_sg0 = blk128 * 128u + sgitg * 16u;
        for (uint rr = 0u; rr < 16u; rr += 4u) {
            const uint n0 = n_sg0 + rr;
            device const uint4* r0 = (device const uint4*)(W_raw + (uint64_t)(n0 + 0u) * K);
            device const uint4* r1 = (device const uint4*)(W_raw + (uint64_t)(n0 + 1u) * K);
            device const uint4* r2 = (device const uint4*)(W_raw + (uint64_t)(n0 + 2u) * K);
            device const uint4* r3 = (device const uint4*)(W_raw + (uint64_t)(n0 + 3u) * K);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            if (act_mode == 0u) {
                const half inv128 = 0.0078125h;
                for (uint i = lane; i < k16; i += 32u) {
                    device const half4* x4 = (device const half4*)((device const half*)X + i * 16u);
                    const uint4 q0 = r0[i], q1 = r1[i], q2 = r2[i], q3 = r3[i];
                    const half4 x0 = x4[0], x1 = x4[1];
                    half s0l = dot(fma(half4(as_type<uchar4>(q0.x)), inv128, m_hc), x0)
                             + dot(fma(half4(as_type<uchar4>(q0.y)), inv128, m_hc), x1);
                    half s1l = dot(fma(half4(as_type<uchar4>(q1.x)), inv128, m_hc), x0)
                             + dot(fma(half4(as_type<uchar4>(q1.y)), inv128, m_hc), x1);
                    half s2l = dot(fma(half4(as_type<uchar4>(q2.x)), inv128, m_hc), x0)
                             + dot(fma(half4(as_type<uchar4>(q2.y)), inv128, m_hc), x1);
                    half s3l = dot(fma(half4(as_type<uchar4>(q3.x)), inv128, m_hc), x0)
                             + dot(fma(half4(as_type<uchar4>(q3.y)), inv128, m_hc), x1);
                    const half4 x2 = x4[2], x3 = x4[3];
                    half s0h = dot(fma(half4(as_type<uchar4>(q0.z)), inv128, m_hc), x2)
                             + dot(fma(half4(as_type<uchar4>(q0.w)), inv128, m_hc), x3);
                    half s1h = dot(fma(half4(as_type<uchar4>(q1.z)), inv128, m_hc), x2)
                             + dot(fma(half4(as_type<uchar4>(q1.w)), inv128, m_hc), x3);
                    half s2h = dot(fma(half4(as_type<uchar4>(q2.z)), inv128, m_hc), x2)
                             + dot(fma(half4(as_type<uchar4>(q2.w)), inv128, m_hc), x3);
                    half s3h = dot(fma(half4(as_type<uchar4>(q3.z)), inv128, m_hc), x2)
                             + dot(fma(half4(as_type<uchar4>(q3.w)), inv128, m_hc), x3);
                    acc0 += (float)s0l + (float)s0h;
                    acc1 += (float)s1l + (float)s1h;
                    acc2 += (float)s2l + (float)s2h;
                    acc3 += (float)s3l + (float)s3h;
                }
            } else if (act_mode == 1u) {
                for (uint i = lane; i < k16; i += 32u) {
                    device const float4* x4 = (device const float4*)((device const float*)X + i * 16u);
                    const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
                    const float4 sx = (x0 + x1) + (x2 + x3);
                    const float mc = -centre * ((sx.x + sx.y) + (sx.z + sx.w));
                    const uint4 q0 = r0[i], q1 = r1[i], q2 = r2[i], q3 = r3[i];
                    acc0 += (dot(float4(as_type<uchar4>(q0.x)), x0) + dot(float4(as_type<uchar4>(q0.y)), x1))
                          + (dot(float4(as_type<uchar4>(q0.z)), x2) + dot(float4(as_type<uchar4>(q0.w)), x3)) + mc;
                    acc1 += (dot(float4(as_type<uchar4>(q1.x)), x0) + dot(float4(as_type<uchar4>(q1.y)), x1))
                          + (dot(float4(as_type<uchar4>(q1.z)), x2) + dot(float4(as_type<uchar4>(q1.w)), x3)) + mc;
                    acc2 += (dot(float4(as_type<uchar4>(q2.x)), x0) + dot(float4(as_type<uchar4>(q2.y)), x1))
                          + (dot(float4(as_type<uchar4>(q2.z)), x2) + dot(float4(as_type<uchar4>(q2.w)), x3)) + mc;
                    acc3 += (dot(float4(as_type<uchar4>(q3.x)), x0) + dot(float4(as_type<uchar4>(q3.y)), x1))
                          + (dot(float4(as_type<uchar4>(q3.z)), x2) + dot(float4(as_type<uchar4>(q3.w)), x3)) + mc;
                }
            } else {
                for (uint i = lane; i < k16; i += 32u) {
                    const float sc = x_scale[(i * 16u) / a8_bs];
                    device const char4* a4 = (device const char4*)((device const int8_t*)X + i * 16u);
                    acc0 = fma(sc, (float)d2_fitq_idot16_u8_s8(r0[i], a4), acc0);
                    acc1 = fma(sc, (float)d2_fitq_idot16_u8_s8(r1[i], a4), acc1);
                    acc2 = fma(sc, (float)d2_fitq_idot16_u8_s8(r2[i], a4), acc2);
                    acc3 = fma(sc, (float)d2_fitq_idot16_u8_s8(r3[i], a4), acc3);
                }
            }
            const float o0 = simd_sum(acc0) - centre * c_sum;
            const float o1 = simd_sum(acc1) - centre * c_sum;
            const float o2 = simd_sum(acc2) - centre * c_sum;
            const float o3 = simd_sum(acc3) - centre * c_sum;
            if (lane == 0u) {
                sy[sgitg * 16u + rr + 0u] = s_row[n0 + 0u] * u * o0;
                sy[sgitg * 16u + rr + 1u] = s_row[n0 + 1u] * u * o1;
                sy[sgitg * 16u + rr + 2u] = s_row[n0 + 2u] * u * o2;
                sy[sgitg * 16u + rr + 3u] = s_row[n0 + 3u] * u * o3;
            }
        }
    } else {
        const uint nt = blk128 * 8u + sgitg;
        const uint n_nt = N >> 4;
        const uint n_kt = K >> 4;
        const uint W_words = (CODE == 0u) ? d2_fitq_tile_words(code_dyn) : d2_fitq_tile_words(CODE);
        const uint r = lane & 15u;
        const uint kh = lane >> 4;
        device const uint32_t* streams = (device const uint32_t*)W_raw;
        float acc = 0.0f;

        if (act_mode == 0u) {
            device const half* Xh = (device const half*)X;
            for (uint kt = kh; kt < n_kt; kt += 2u) {
                device const uint32_t* tile = streams + ((uint64_t)kt * n_nt + nt) * W_words;
                const uint4 qw = (CODE == 0u)
                               ? d2_fitq_decode_row16_any(tile, code_dyn, r, lane)
                               : d2_fitq_decode_row16_spec<CODE>(tile, r, lane);
                acc += d2_fitq_fdot16_u8_h4_s128(qw, (device const half4*)(Xh + kt * 16u), m_hc);
            }
        } else if (act_mode == 1u) {
            device const float* Xf = (device const float*)X;
            for (uint kt = kh; kt < n_kt; kt += 2u) {
                device const uint32_t* tile = streams + ((uint64_t)kt * n_nt + nt) * W_words;
                const uint4 qw = (CODE == 0u)
                               ? d2_fitq_decode_row16_any(tile, code_dyn, r, lane)
                               : d2_fitq_decode_row16_spec<CODE>(tile, r, lane);
                acc += d2_fitq_fdot16_u8_f4(qw, (device const float4*)(Xf + kt * 16u), centre);
            }
        } else {
            device const int8_t* Xi = (device const int8_t*)X;
            for (uint kt = kh; kt < n_kt; kt += 2u) {
                device const uint32_t* tile = streams + ((uint64_t)kt * n_nt + nt) * W_words;
                const uint4 qw = (CODE == 0u)
                               ? d2_fitq_decode_row16_any(tile, code_dyn, r, lane)
                               : d2_fitq_decode_row16_spec<CODE>(tile, r, lane);
                const float sc = x_scale[(kt * 16u) / a8_bs];
                acc = fma(sc, (float)d2_fitq_idot16_u8_s8(qw, (device const char4*)(Xi + kt * 16u)), acc);
            }
        }

        acc += simd_shuffle_xor(acc, 16u);
        if (kh == 0u) {
            const uint n = nt * 16u + r;
            sy[sgitg * 16u + r] = s_row[n] * u * (acc - centre * c_sum);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        const uint col_base = blk128 * 128u;
        const uint col = col_base + lane * 4u;
        float4 v = ((threadgroup float4*)sy)[lane];
        v = d2_fitq_fwht_f4(v, lane, 128u);
        v = d2_fitq_apply_signs4(v, out_signs, col);
        if ((rot_flags & 1u) != 0u) {
            v = float4(d2_relu2(v.x), d2_relu2(v.y), d2_relu2(v.z), d2_relu2(v.w));
            v = d2_fitq_apply_signs4(v, next_in_signs, col);
            v = d2_fitq_fwht_f4(v, lane, 128u);
            d2_fitq_store_act128(v, 0u, col_base, col, N, act_mode, a8_bs, lane, Y_raw, next_scale, next_sum_a);
        } else {
            if (relu2_out != 0u) {
                v = float4(d2_relu2(v.x), d2_relu2(v.y), d2_relu2(v.z), d2_relu2(v.w));
            }
            if (out_f16 != 0u) ((device half4*)Y_raw)[col >> 2]  = half4(v);
            else               ((device float4*)Y_raw)[col >> 2] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#define DEF_FITQ_GEMV_M1_ROT128(NAME, CODE_VAL) \
kernel void NAME( \
    device const uint8_t*  W [[buffer(0)]], device const float* s_row [[buffer(1)]], \
    device const void*     X [[buffer(2)]], device const float* x_scale [[buffer(3)]], \
    device const float*    x_sum_a [[buffer(4)]], device void* Y [[buffer(5)]], \
    constant D2FitqGemvArgs& a [[buffer(6)]], device const uint32_t* out_signs [[buffer(7)]], \
    device const uint32_t* next_in_signs [[buffer(8)]], device float* next_scale [[buffer(9)]], \
    device float*          next_sum_a [[buffer(10)]], \
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float sy[128]; \
    const uint a8_bs = (a.a8_block_size >= 16u) ? a.a8_block_size : 128u; \
    d2_fitq_gemv_m1_rot128_body<CODE_VAL>( \
        W, s_row, X, x_scale, x_sum_a, out_signs, Y, next_in_signs, next_scale, next_sum_a, \
        a.N, a.K, a.code, a.unit, a.centre, a.act_mode, a8_bs, a.relu2_out, a.out_f16, a._pad0, \
        sy, tgid, sgitg, lane); \
}

DEF_FITQ_GEMV_M1_ROT128(d2_fitq_gemv_m1_rot128,        0u)
DEF_FITQ_GEMV_M1_ROT128(d2_fitq_gemv_fq4_m1_rot128,    D2_FITQ_FQ4)
DEF_FITQ_GEMV_M1_ROT128(d2_fitq_gemv_fq4p5_m1_rot128,  D2_FITQ_FQ4P5)
DEF_FITQ_GEMV_M1_ROT128(d2_fitq_gemv_fq5_m1_rot128,    D2_FITQ_FQ5)
DEF_FITQ_GEMV_M1_ROT128(d2_fitq_gemv_fq5p5_m1_rot128,  D2_FITQ_FQ5P5)
DEF_FITQ_GEMV_M1_ROT128(d2_fitq_gemv_fq6_m1_rot128,    D2_FITQ_FQ6)
DEF_FITQ_GEMV_M1_ROT128(d2_fitq_gemv_plain8_m1_rot128, D2_FITQ_PLAIN8)

// ---------------------------------------------------------------------------
// 4c. M=1 Fused 4-Projection (GDP z/v/k/q = 112 TGs, GQA q/k/v = 40 TGs, L5 q/v = 32 TGs)
//     with Fused rot_out=128 in ONE launch!
//     Grid: ((N0 + N1 + N2 + N3) / 128, 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
template <uint CODE>
static inline void d2_fitq_proj4_m1_rot128_impl(
    device const uint8_t* W0, device const float* s0, device const uint32_t* os0, device void* Y0,
    device const uint8_t* W1, device const float* s1, device const uint32_t* os1, device void* Y1,
    device const uint8_t* W2, device const float* s2, device const uint32_t* os2, device void* Y2,
    device const uint8_t* W3, device const float* s3, device const uint32_t* os3, device void* Y3,
    device const void* X, device const float* x_scale, device const float* x_sum_a,
    constant D2FitqProj4Args& a, threadgroup float sy[128],
    uint tgid, uint sgitg, uint lane)
{
    const uint b0 = a.N0 >> 7;
    const uint b1 = a.N1 >> 7;
    const uint b2 = a.N2 >> 7;
    const uint b3 = a.N3 >> 7;

    device const uint8_t*  W_sel;
    device const float*    s_sel;
    device const uint32_t* os_sel;
    device void*           Y_sel;
    uint  N_sel, blk;
    float u_sel;

    if (tgid < b0) {
        W_sel = W0; s_sel = s0; os_sel = os0; Y_sel = Y0; N_sel = a.N0; u_sel = a.unit0; blk = tgid;
    } else if (tgid < b0 + b1) {
        W_sel = W1; s_sel = s1; os_sel = os1; Y_sel = Y1; N_sel = a.N1; u_sel = a.unit1; blk = tgid - b0;
    } else if (tgid < b0 + b1 + b2) {
        W_sel = W2; s_sel = s2; os_sel = os2; Y_sel = Y2; N_sel = a.N2; u_sel = a.unit2; blk = tgid - b0 - b1;
    } else if (tgid < b0 + b1 + b2 + b3) {
        W_sel = W3; s_sel = s3; os_sel = os3; Y_sel = Y3; N_sel = a.N3; u_sel = a.unit3; blk = tgid - b0 - b1 - b2;
    } else {
        return;
    }

    const uint a8_bs = (a.a8_block_size >= 16u) ? a.a8_block_size : 128u;
    d2_fitq_gemv_m1_rot128_body<CODE>(
        W_sel, s_sel, X, x_scale, x_sum_a, os_sel, Y_sel, os_sel, (device float*)Y_sel, (device float*)Y_sel,
        N_sel, a.K, a.code, u_sel, a.centre, a.act_mode, a8_bs, 0u, a.out_f16, 0u,
        sy, blk, sgitg, lane);
}

#define DEF_FITQ_PROJ4_M1_ROT128(NAME, CODE_VAL) \
kernel void NAME( \
    device const uint8_t*  W0 [[buffer(0)]],  device const float* s0 [[buffer(1)]], \
    device const uint32_t* os0 [[buffer(2)]], device void* Y0 [[buffer(3)]], \
    device const uint8_t*  W1 [[buffer(4)]],  device const float* s1 [[buffer(5)]], \
    device const uint32_t* os1 [[buffer(6)]], device void* Y1 [[buffer(7)]], \
    device const uint8_t*  W2 [[buffer(8)]],  device const float* s2 [[buffer(9)]], \
    device const uint32_t* os2 [[buffer(10)]], device void* Y2 [[buffer(11)]], \
    device const uint8_t*  W3 [[buffer(12)]], device const float* s3 [[buffer(13)]], \
    device const uint32_t* os3 [[buffer(14)]], device void* Y3 [[buffer(15)]], \
    device const void*     X [[buffer(16)]], device const float* x_scale [[buffer(17)]], \
    device const float*    x_sum_a [[buffer(18)]], constant D2FitqProj4Args& a [[buffer(19)]], \
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float sy[128]; \
    d2_fitq_proj4_m1_rot128_impl<CODE_VAL>( \
        W0, s0, os0, Y0, W1, s1, os1, Y1, W2, s2, os2, Y2, W3, s3, os3, Y3, \
        X, x_scale, x_sum_a, a, sy, tgid, sgitg, lane); \
}

DEF_FITQ_PROJ4_M1_ROT128(d2_fitq_proj4_m1_rot128,       0u)
DEF_FITQ_PROJ4_M1_ROT128(d2_fitq_proj4_fq4_m1_rot128,   D2_FITQ_FQ4)
DEF_FITQ_PROJ4_M1_ROT128(d2_fitq_proj4_fq4p5_m1_rot128, D2_FITQ_FQ4P5)
DEF_FITQ_PROJ4_M1_ROT128(d2_fitq_proj4_fq5_m1_rot128,   D2_FITQ_FQ5)
DEF_FITQ_PROJ4_M1_ROT128(d2_fitq_proj4_fq5p5_m1_rot128, D2_FITQ_FQ5P5)
DEF_FITQ_PROJ4_M1_ROT128(d2_fitq_proj4_fq6_m1_rot128,   D2_FITQ_FQ6)

// ---------------------------------------------------------------------------
// 5. Weight-Reusing Multi-M GEMV (M = 1..16 per call, Grid: (N/16, 1, 1), TG: (128, 1, 1))
//    Decodes each FITQ tile ONCE and reuses across all M tokens with FP16-ALU A16!
// ---------------------------------------------------------------------------
static inline void d2_fitq_gemv_plain8_multi_impl(
    device const uint8_t* W, device const float* s_row,
    device const void* X, device const float* x_scale, device const float* x_sum_a,
    device void* Y_raw, constant D2FitqGemvArgs& a,
    uint tgid, uint sgitg, uint lane)
{
    const uint n0 = tgid * 16u + sgitg * 4u;
    if (n0 >= a.N) return;
    const uint M = min(16u, a.M);
    const uint K = a.K, k16 = K >> 4;
    const uint a8_bs = (a.a8_block_size >= 16u) ? a.a8_block_size : 128u;
    const uint n_a8 = K / a8_bs;
    const float u = (a.act_mode == 0u) ? (a.unit * 128.0f) : a.unit;

    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint n = n0 + rr;
        if (n >= a.N) break;
        device const uint4* rp = (device const uint4*)(W + (uint64_t)n * K);
        float acc[16];
        for (uint m = 0u; m < M; ++m) acc[m] = 0.0f;

        if (a.act_mode == 0u) {
            const half inv128 = 0.0078125h;
            const half m_hc = -(half)a.centre * inv128;
            for (uint i = lane; i < k16; i += 32u) {
                const uint4 qw = rp[i];
                const half4 w0 = fma(half4(as_type<uchar4>(qw.x)), inv128, m_hc);
                const half4 w1 = fma(half4(as_type<uchar4>(qw.y)), inv128, m_hc);
                const half4 w2 = fma(half4(as_type<uchar4>(qw.z)), inv128, m_hc);
                const half4 w3 = fma(half4(as_type<uchar4>(qw.w)), inv128, m_hc);
                for (uint m = 0u; m < M; ++m) {
                    device const half4* x4 = (device const half4*)((device const half*)X + (uint64_t)m * K + i * 16u);
                    const half sl = dot(w0, x4[0]) + dot(w1, x4[1]);
                    const half sh = dot(w2, x4[2]) + dot(w3, x4[3]);
                    acc[m] += (float)sl + (float)sh;
                }
            }
        } else if (a.act_mode == 1u) {
            for (uint i = lane; i < k16; i += 32u) {
                const uint4 qw = rp[i];
                const float4 w0 = float4(as_type<uchar4>(qw.x)) - a.centre;
                const float4 w1 = float4(as_type<uchar4>(qw.y)) - a.centre;
                const float4 w2 = float4(as_type<uchar4>(qw.z)) - a.centre;
                const float4 w3 = float4(as_type<uchar4>(qw.w)) - a.centre;
                for (uint m = 0u; m < M; ++m) {
                    device const float4* x4 = (device const float4*)((device const float*)X + (uint64_t)m * K + i * 16u);
                    acc[m] += (dot(w0, x4[0]) + dot(w1, x4[1])) + (dot(w2, x4[2]) + dot(w3, x4[3]));
                }
            }
        } else {
            for (uint i = lane; i < k16; i += 32u) {
                const uint4 qw = rp[i];
                const uint b = (i * 16u) / a8_bs;
                for (uint m = 0u; m < M; ++m) {
                    const float sc = x_scale[(uint64_t)m * n_a8 + b];
                    device const char4* a4 = (device const char4*)((device const int8_t*)X + (uint64_t)m * K + i * 16u);
                    acc[m] = fma(sc, (float)d2_fitq_idot16_u8_s8(qw, a4), acc[m]);
                }
            }
        }

        const float sr = s_row[n] * u;
        for (uint m = 0u; m < M; ++m) {
            float c_sum = 0.0f;
            if (a.act_mode == 2u) {
                float cs = 0.0f;
                for (uint b = lane; b < n_a8; b += 32u) cs = fma(x_scale[(uint64_t)m * n_a8 + b], x_sum_a[(uint64_t)m * n_a8 + b], cs);
                c_sum = simd_sum(cs);
            }
            const float tot = simd_sum(acc[m]) - a.centre * c_sum;
            if (lane == 0u) d2_fitq_write_elem(Y_raw, (uint64_t)m * a.N + n, sr * tot, a.relu2_out, a.out_f16);
        }
    }
}

template <uint CODE, uint BM_CAP>
static inline void d2_fitq_gemv_multi_body(
    device const uint8_t* W_raw, device const float* s_row,
    device const void* X, device const float* x_scale, device const float* x_sum_a,
    device void* Y_raw, constant D2FitqGemvArgs& a,
    threadgroup float* s_red,
    uint tgid, uint sgitg, uint lane)
{
    const uint nt = tgid;
    const uint n_nt = a.N >> 4;
    if (nt >= n_nt) return;
    const uint M = min(BM_CAP, a.M);
    const uint K = a.K;
    const uint n_kt = K >> 4;
    const uint W_words = (CODE == 0u) ? d2_fitq_tile_words(a.code) : d2_fitq_tile_words(CODE);
    const uint r = lane & 15u;
    const uint kh = lane >> 4;
    const uint a8_bs = (a.a8_block_size >= 16u) ? a.a8_block_size : 128u;
    const uint n_a8 = K / a8_bs;
    device const uint32_t* streams = (device const uint32_t*)W_raw;

    float acc[BM_CAP];
    #pragma unroll
    for (uint m = 0u; m < BM_CAP; ++m) acc[m] = 0.0f;

    if (a.act_mode == 0u) {
        const half inv128 = 0.0078125h;
        const half m_hc = -(half)a.centre * inv128;
        device const half* Xh = (device const half*)X;
        for (uint kt = sgitg * 2u + kh; kt < n_kt; kt += 8u) {
            device const uint32_t* tile = streams + ((uint64_t)kt * n_nt + nt) * W_words;
            const uint4 qw = (CODE == 0u)
                           ? d2_fitq_decode_row16_any(tile, a.code, r, lane)
                           : d2_fitq_decode_row16_spec<CODE>(tile, r, lane);
            const half4 w0 = fma(half4(as_type<uchar4>(qw.x)), inv128, m_hc);
            const half4 w1 = fma(half4(as_type<uchar4>(qw.y)), inv128, m_hc);
            const half4 w2 = fma(half4(as_type<uchar4>(qw.z)), inv128, m_hc);
            const half4 w3 = fma(half4(as_type<uchar4>(qw.w)), inv128, m_hc);
            for (uint m = 0u; m < M; ++m) {
                device const half4* x4 = (device const half4*)(Xh + (uint64_t)m * K + kt * 16u);
                const half sl = dot(w0, x4[0]) + dot(w1, x4[1]);
                const half sh = dot(w2, x4[2]) + dot(w3, x4[3]);
                acc[m] += (float)sl + (float)sh;
            }
        }
    } else if (a.act_mode == 1u) {
        device const float* Xf = (device const float*)X;
        for (uint kt = sgitg * 2u + kh; kt < n_kt; kt += 8u) {
            device const uint32_t* tile = streams + ((uint64_t)kt * n_nt + nt) * W_words;
            const uint4 qw = (CODE == 0u)
                           ? d2_fitq_decode_row16_any(tile, a.code, r, lane)
                           : d2_fitq_decode_row16_spec<CODE>(tile, r, lane);
            const float4 w0 = float4(as_type<uchar4>(qw.x)) - a.centre;
            const float4 w1 = float4(as_type<uchar4>(qw.y)) - a.centre;
            const float4 w2 = float4(as_type<uchar4>(qw.z)) - a.centre;
            const float4 w3 = float4(as_type<uchar4>(qw.w)) - a.centre;
            for (uint m = 0u; m < M; ++m) {
                device const float4* x4 = (device const float4*)(Xf + (uint64_t)m * K + kt * 16u);
                acc[m] += (dot(w0, x4[0]) + dot(w1, x4[1])) + (dot(w2, x4[2]) + dot(w3, x4[3]));
            }
        }
    } else {
        device const int8_t* Xi = (device const int8_t*)X;
        for (uint kt = sgitg * 2u + kh; kt < n_kt; kt += 8u) {
            device const uint32_t* tile = streams + ((uint64_t)kt * n_nt + nt) * W_words;
            const uint4 qw = (CODE == 0u)
                           ? d2_fitq_decode_row16_any(tile, a.code, r, lane)
                           : d2_fitq_decode_row16_spec<CODE>(tile, r, lane);
            const uint b = (kt * 16u) / a8_bs;
            for (uint m = 0u; m < M; ++m) {
                const float sc = x_scale[(uint64_t)m * n_a8 + b];
                device const char4* a4 = (device const char4*)(Xi + (uint64_t)m * K + kt * 16u);
                acc[m] = fma(sc, (float)d2_fitq_idot16_u8_s8(qw, a4), acc[m]);
            }
        }
    }

    for (uint m = 0u; m < M; ++m) {
        const float v = acc[m] + simd_shuffle_xor(acc[m], 16u);
        if (kh == 0u) s_red[(sgitg * 16u + m) * 16u + r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        const uint n = nt * 16u + r;
        const float u = (a.act_mode == 0u) ? (a.unit * 128.0f) : a.unit;
        const float sr = s_row[n] * u;
        for (uint m = 0u; m < M; ++m) {
            float c_sum = 0.0f;
            if (a.act_mode == 2u) {
                float cs = 0.0f;
                for (uint b = lane; b < n_a8; b += 32u) cs = fma(x_scale[(uint64_t)m * n_a8 + b], x_sum_a[(uint64_t)m * n_a8 + b], cs);
                c_sum = simd_sum(cs);
            }
            if (kh == 0u) {
                const float tot = (s_red[(0u * 16u + m) * 16u + r] + s_red[(1u * 16u + m) * 16u + r])
                                + (s_red[(2u * 16u + m) * 16u + r] + s_red[(3u * 16u + m) * 16u + r]);
                d2_fitq_write_elem(Y_raw, (uint64_t)m * a.N + n, sr * (tot - a.centre * c_sum), a.relu2_out, a.out_f16);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint CODE>
static inline void d2_fitq_gemv_multi_impl(
    device const uint8_t* W_raw, device const float* s_row,
    device const void* X, device const float* x_scale, device const float* x_sum_a,
    device void* Y_raw, constant D2FitqGemvArgs& a,
    threadgroup float* s_red,
    uint tgid, uint sgitg, uint lane)
{
    if constexpr (CODE == D2_FITQ_PLAIN8) {
        d2_fitq_gemv_plain8_multi_impl(W_raw, s_row, X, x_scale, x_sum_a, Y_raw, a, tgid, sgitg, lane);
        return;
    }
    if constexpr (CODE == 0u) {
        if (a.code == D2_FITQ_PLAIN8) {
            d2_fitq_gemv_plain8_multi_impl(W_raw, s_row, X, x_scale, x_sum_a, Y_raw, a, tgid, sgitg, lane);
            return;
        }
    }
    if (a.M <= 4u) d2_fitq_gemv_multi_body<CODE, 4u>(W_raw, s_row, X, x_scale, x_sum_a, Y_raw, a, s_red, tgid, sgitg, lane);
    else           d2_fitq_gemv_multi_body<CODE, 16u>(W_raw, s_row, X, x_scale, x_sum_a, Y_raw, a, s_red, tgid, sgitg, lane);
}

#define DEF_FITQ_GEMV_MULTI(NAME, CODE_VAL) \
kernel void NAME( \
    device const uint8_t* W [[buffer(0)]], device const float* s_row [[buffer(1)]], \
    device const void* X [[buffer(2)]], device const float* x_scale [[buffer(3)]], \
    device const float* x_sum_a [[buffer(4)]], device void* Y [[buffer(5)]], \
    constant D2FitqGemvArgs& a [[buffer(6)]], \
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float s_red[4 * 16 * 16]; \
    d2_fitq_gemv_multi_impl<CODE_VAL>(W, s_row, X, x_scale, x_sum_a, Y, a, s_red, tgid, sgitg, lane); \
}

DEF_FITQ_GEMV_MULTI(d2_fitq_gemv_multi,        0u)
DEF_FITQ_GEMV_MULTI(d2_fitq_gemv_fq4_multi,    D2_FITQ_FQ4)
DEF_FITQ_GEMV_MULTI(d2_fitq_gemv_fq4p5_multi,  D2_FITQ_FQ4P5)
DEF_FITQ_GEMV_MULTI(d2_fitq_gemv_fq5_multi,    D2_FITQ_FQ5)
DEF_FITQ_GEMV_MULTI(d2_fitq_gemv_fq5p5_multi,  D2_FITQ_FQ5P5)
DEF_FITQ_GEMV_MULTI(d2_fitq_gemv_fq6_multi,    D2_FITQ_FQ6)
DEF_FITQ_GEMV_MULTI(d2_fitq_gemv_plain8_multi, D2_FITQ_PLAIN8)

// ---------------------------------------------------------------------------
// 6. 2-Stage plain8 LM-Head Argmax Stage 1 (HEAD.in.lm_head rotated X)
//    Feeds directly into existing d2_lm_argmax_s2.
//    Deterministic tie-breaking: highest value, lowest token index.
//    Grid: (256, M, 1) for s1; (256, 1, 1) for m4_s1. TG: (256, 1, 1) [8 SGs].
// ---------------------------------------------------------------------------
kernel void d2_fitq_lm_argmax_plain8_s1(
    device const uint8_t* q_u8    [[buffer(0)]],
    device const float*   s_row   [[buffer(1)]],
    device const void*    x_rot   [[buffer(2)]],
    device const float*   x_scale [[buffer(3)]],
    device const float*   x_sum_a [[buffer(4)]],
    device float*         blk_val [[buffer(5)]],
    device int32_t*       blk_idx [[buffer(6)]],
    constant D2FitqGemvArgs& a    [[buffer(7)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  sgitg [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  n_sg  [[simdgroups_per_threadgroup]])
{
    threadgroup float sv[32];
    threadgroup int32_t si[32];
    const uint blk = tgid.x, m = tgid.y;
    if (m >= a.M || blk >= a.n_blocks) return;

    const uint V = a.N, K = a.K, k16 = K >> 4;
    const uint a8_bs = (a.a8_block_size >= 16u) ? a.a8_block_size : 128u;
    const uint n_a8 = K / a8_bs;
    const uint step = a.n_blocks * n_sg * 2u;
    const float u = (a.act_mode == 0u) ? (a.unit * 128.0f) : a.unit;

    float c_sum = 0.0f;
    if (a.act_mode == 2u) {
        float cs = 0.0f;
        for (uint b = lane; b < n_a8; b += 32u) cs = fma(x_scale[(uint64_t)m * n_a8 + b], x_sum_a[(uint64_t)m * n_a8 + b], cs);
        c_sum = simd_sum(cs);
    }

    float best_v = -INFINITY;
    int32_t best_i = 0;

    for (uint v0 = (blk * n_sg + sgitg) * 2u; v0 < V; v0 += step) {
        const bool has_r1 = (v0 + 1u < V);
        device const uint4* r0 = (device const uint4*)(q_u8 + (uint64_t)v0 * K);
        device const uint4* r1 = has_r1 ? (device const uint4*)(q_u8 + (uint64_t)(v0 + 1u) * K) : r0;
        float acc0 = 0.0f, acc1 = 0.0f;

        if (a.act_mode == 0u) {
            const half inv128 = 0.0078125h;
            const half m_hc = -(half)a.centre * inv128;
            device const half* xm = (device const half*)x_rot + (uint64_t)m * K;
            for (uint i = lane; i < k16; i += 32u) {
                device const half4* x4 = (device const half4*)(xm + i * 16u);
                const uint4 q0 = r0[i];
                const uint4 q1 = has_r1 ? r1[i] : uint4(0u);
                const half4 x0 = x4[0], x1 = x4[1];
                const half s0l = dot(fma(half4(as_type<uchar4>(q0.x)), inv128, m_hc), x0)
                               + dot(fma(half4(as_type<uchar4>(q0.y)), inv128, m_hc), x1);
                const half s1l = has_r1 ? (dot(fma(half4(as_type<uchar4>(q1.x)), inv128, m_hc), x0)
                                         + dot(fma(half4(as_type<uchar4>(q1.y)), inv128, m_hc), x1)) : 0.0h;
                const half4 x2 = x4[2], x3 = x4[3];
                const half s0h = dot(fma(half4(as_type<uchar4>(q0.z)), inv128, m_hc), x2)
                               + dot(fma(half4(as_type<uchar4>(q0.w)), inv128, m_hc), x3);
                const half s1h = has_r1 ? (dot(fma(half4(as_type<uchar4>(q1.z)), inv128, m_hc), x2)
                                         + dot(fma(half4(as_type<uchar4>(q1.w)), inv128, m_hc), x3)) : 0.0h;
                acc0 += (float)s0l + (float)s0h;
                if (has_r1) acc1 += (float)s1l + (float)s1h;
            }
        } else if (a.act_mode == 1u) {
            device const float* xm = (device const float*)x_rot + (uint64_t)m * K;
            for (uint i = lane; i < k16; i += 32u) {
                device const float4* x4 = (device const float4*)(xm + i * 16u);
                const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
                const float4 sx = (x0 + x1) + (x2 + x3);
                const float mc = -a.centre * ((sx.x + sx.y) + (sx.z + sx.w));
                const uint4 q0 = r0[i];
                acc0 += (dot(float4(as_type<uchar4>(q0.x)), x0) + dot(float4(as_type<uchar4>(q0.y)), x1))
                      + (dot(float4(as_type<uchar4>(q0.z)), x2) + dot(float4(as_type<uchar4>(q0.w)), x3)) + mc;
                if (has_r1) {
                    const uint4 q1 = r1[i];
                    acc1 += (dot(float4(as_type<uchar4>(q1.x)), x0) + dot(float4(as_type<uchar4>(q1.y)), x1))
                          + (dot(float4(as_type<uchar4>(q1.z)), x2) + dot(float4(as_type<uchar4>(q1.w)), x3)) + mc;
                }
            }
        } else {
            device const int8_t* xm = (device const int8_t*)x_rot + (uint64_t)m * K;
            for (uint i = lane; i < k16; i += 32u) {
                const float sc = x_scale[(uint64_t)m * n_a8 + (i * 16u) / a8_bs];
                device const char4* a4 = (device const char4*)(xm + i * 16u);
                acc0 = fma(sc, (float)d2_fitq_idot16_u8_s8(r0[i], a4), acc0);
                if (has_r1) acc1 = fma(sc, (float)d2_fitq_idot16_u8_s8(r1[i], a4), acc1);
            }
        }

        const float o0 = s_row[v0] * u * (simd_sum(acc0) - a.centre * c_sum);
        if (o0 > best_v || (o0 == best_v && (int32_t)v0 < best_i)) { best_v = o0; best_i = (int32_t)v0; }
        if (has_r1) {
            const float o1 = s_row[v0 + 1u] * u * (simd_sum(acc1) - a.centre * c_sum);
            if (o1 > best_v || (o1 == best_v && (int32_t)(v0 + 1u) < best_i)) { best_v = o1; best_i = (int32_t)(v0 + 1u); }
        }
    }

    if (lane == 0u) { sv[sgitg] = best_v; si[sgitg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u && lane == 0u) {
        float bv = sv[0]; int32_t bi = si[0];
        for (uint s = 1u; s < n_sg; ++s) {
            if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) { bv = sv[s]; bi = si[s]; }
        }
        blk_val[(uint64_t)m * a.n_blocks + blk] = bv;
        blk_idx[(uint64_t)m * a.n_blocks + blk] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void d2_fitq_lm_argmax_plain8_m4_s1(
    device const uint8_t* q_u8    [[buffer(0)]],
    device const float*   s_row   [[buffer(1)]],
    device const void*    x_rot   [[buffer(2)]],
    device const float*   x_scale [[buffer(3)]],
    device const float*   x_sum_a [[buffer(4)]],
    device float*         blk_val [[buffer(5)]],
    device int32_t*       blk_idx [[buffer(6)]],
    constant D2FitqGemvArgs& a    [[buffer(7)]],
    uint blk   [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]])
{
    threadgroup float sv[4][32];
    threadgroup int32_t si[4][32];
    if (blk >= a.n_blocks) return;

    const uint M = min(4u, a.M);
    const uint V = a.N, K = a.K, k16 = K >> 4;
    const uint a8_bs = (a.a8_block_size >= 16u) ? a.a8_block_size : 128u;
    const uint n_a8 = K / a8_bs;
    const uint step = a.n_blocks * n_sg;
    const float u = (a.act_mode == 0u) ? (a.unit * 128.0f) : a.unit;

    float c_sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (a.act_mode == 2u) {
        for (uint m = 0u; m < M; ++m) {
            float cs = 0.0f;
            for (uint b = lane; b < n_a8; b += 32u) cs = fma(x_scale[(uint64_t)m * n_a8 + b], x_sum_a[(uint64_t)m * n_a8 + b], cs);
            c_sum[m] = simd_sum(cs);
        }
    }

    float best_v[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    int32_t best_i[4] = { 0, 0, 0, 0 };

    for (uint v = blk * n_sg + sgitg; v < V; v += step) {
        device const uint4* rp = (device const uint4*)(q_u8 + (uint64_t)v * K);
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        if (a.act_mode == 0u) {
            const half inv128 = 0.0078125h;
            const half m_hc = -(half)a.centre * inv128;
            for (uint i = lane; i < k16; i += 32u) {
                const uint4 qw = rp[i];
                const half4 w0 = fma(half4(as_type<uchar4>(qw.x)), inv128, m_hc);
                const half4 w1 = fma(half4(as_type<uchar4>(qw.y)), inv128, m_hc);
                const half4 w2 = fma(half4(as_type<uchar4>(qw.z)), inv128, m_hc);
                const half4 w3 = fma(half4(as_type<uchar4>(qw.w)), inv128, m_hc);
                for (uint m = 0u; m < M; ++m) {
                    device const half4* x4 = (device const half4*)((device const half*)x_rot + (uint64_t)m * K + i * 16u);
                    const half sl = dot(w0, x4[0]) + dot(w1, x4[1]);
                    const half sh = dot(w2, x4[2]) + dot(w3, x4[3]);
                    acc[m] += (float)sl + (float)sh;
                }
            }
        } else if (a.act_mode == 1u) {
            for (uint i = lane; i < k16; i += 32u) {
                const uint4 qw = rp[i];
                const float4 w0 = float4(as_type<uchar4>(qw.x)) - a.centre;
                const float4 w1 = float4(as_type<uchar4>(qw.y)) - a.centre;
                const float4 w2 = float4(as_type<uchar4>(qw.z)) - a.centre;
                const float4 w3 = float4(as_type<uchar4>(qw.w)) - a.centre;
                for (uint m = 0u; m < M; ++m) {
                    device const float4* x4 = (device const float4*)((device const float*)x_rot + (uint64_t)m * K + i * 16u);
                    acc[m] += (dot(w0, x4[0]) + dot(w1, x4[1])) + (dot(w2, x4[2]) + dot(w3, x4[3]));
                }
            }
        } else {
            for (uint i = lane; i < k16; i += 32u) {
                const uint4 qw = rp[i];
                const uint b = (i * 16u) / a8_bs;
                for (uint m = 0u; m < M; ++m) {
                    const float sc = x_scale[(uint64_t)m * n_a8 + b];
                    device const char4* a4 = (device const char4*)((device const int8_t*)x_rot + (uint64_t)m * K + i * 16u);
                    acc[m] = fma(sc, (float)d2_fitq_idot16_u8_s8(qw, a4), acc[m]);
                }
            }
        }

        const float sr = s_row[v] * u;
        for (uint m = 0u; m < M; ++m) {
            const float o = sr * (simd_sum(acc[m]) - a.centre * c_sum[m]);
            if (o > best_v[m] || (o == best_v[m] && (int32_t)v < best_i[m])) { best_v[m] = o; best_i[m] = (int32_t)v; }
        }
    }

    if (lane == 0u) {
        for (uint m = 0u; m < M; ++m) { sv[m][sgitg] = best_v[m]; si[m][sgitg] = best_i[m]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u && lane < M) {
        const uint m = lane;
        float bv = sv[m][0]; int32_t bi = si[m][0];
        for (uint s = 1u; s < n_sg; ++s) {
            if (sv[m][s] > bv || (sv[m][s] == bv && si[m][s] < bi)) { bv = sv[m][s]; bi = si[m][s]; }
        }
        blk_val[(uint64_t)m * a.n_blocks + blk] = bv;
        blk_idx[(uint64_t)m * a.n_blocks + blk] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---------------------------------------------------------------------------
// 7. NAX matmul2d Kernels (<= 16 KiB TG):
//    - Prefill BM=32/64/128, BN=64, BK=64: direct register-scaled cT.store epilogue!
//    - Split-K A16 NAX for B=4..32 (BMD=8/16/32, BN=32, BK=64, zero K-loop TG barrier!)
//    - Multi-M A16 NAX plain8 LM-head Argmax Stage 1 (BM=32, BN=64, BK=64)
// ---------------------------------------------------------------------------
#if D2_HAS_NAX

static inline void d2_fitq_store_w16_h4(
    threadgroup half4* dst4, uint4 qw, half hc, bool signed_i8_lower)
{
    if (signed_i8_lower) {
        const half hc_s8 = hc - 128.0h;
        dst4[0] = half4(as_type<char4>(qw.x ^ 0x80808080u)) - hc_s8;
        dst4[1] = half4(as_type<char4>(qw.y ^ 0x80808080u)) - hc_s8;
        dst4[2] = half4(as_type<char4>(qw.z ^ 0x80808080u)) - hc_s8;
        dst4[3] = half4(as_type<char4>(qw.w ^ 0x80808080u)) - hc_s8;
    } else {
        dst4[0] = half4(as_type<uchar4>(qw.x)) - hc;
        dst4[1] = half4(as_type<uchar4>(qw.y)) - hc;
        dst4[2] = half4(as_type<uchar4>(qw.z)) - hc;
        dst4[3] = half4(as_type<uchar4>(qw.w)) - hc;
    }
}

template <uint CODE>
static inline void d2_fitq_nax_load_w64x64(
    threadgroup half* sW, device const uint8_t* W_raw,
    uint code_dyn, int n0, int N, int K, int k0, half hc, bool signed_i8_lower,
    ushort tiitg)
{
    constexpr int BK = 64;
    const bool is_plain8 = (CODE == D2_FITQ_PLAIN8) || (CODE == 0u && code_dyn == D2_FITQ_PLAIN8);
    if (is_plain8) {
        const int row = (int)tiitg >> 1;
        const int hq  = (int)tiitg & 1;
        const int gn  = n0 + row;
        threadgroup half4* dst4 = (threadgroup half4*)(sW + row * BK + hq * 32);
        if (gn >= N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst4[i] = half4(0.0h);
            return;
        }
        const uint k_col = (uint)(k0 + hq * 32);
        device const uint8_t* rp = W_raw + (uint64_t)gn * (uint64_t)K + (uint64_t)k_col;
        if (k_col < (uint)K) d2_fitq_store_w16_h4(dst4 + 0, *((device const uint4*)rp), hc, signed_i8_lower);
        else { dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h); }
        if (k_col + 16u < (uint)K) d2_fitq_store_w16_h4(dst4 + 4, *((device const uint4*)(rp + 16u)), hc, signed_i8_lower);
        else { dst4[4] = half4(0.0h); dst4[5] = half4(0.0h); dst4[6] = half4(0.0h); dst4[7] = half4(0.0h); }
        return;
    }

    // Packed input_major [K/16, N/16, W]: 4 SGs = 4 N-tiles, each SG decodes 2 K-tiles x 16 rows per pass!
    const uint sgitg = (uint)tiitg >> 5;
    const uint lane  = (uint)tiitg & 31u;
    const uint r     = lane & 15u;
    const uint kh    = lane >> 4;
    const uint nt    = ((uint)n0 >> 4) + sgitg;
    const uint n_nt  = (uint)N >> 4;
    const uint kt0   = (uint)k0 >> 4;
    const uint W_words = (CODE == 0u) ? d2_fitq_tile_words(code_dyn) : d2_fitq_tile_words(CODE);
    device const uint32_t* streams = (device const uint32_t*)W_raw;
    const uint row_in_tile = sgitg * 16u + r;

    if (nt >= n_nt) {
        threadgroup half4* d0 = (threadgroup half4*)(sW + row_in_tile * BK + kh * 16u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) { d0[i] = half4(0.0h); d0[8 + i] = half4(0.0h); }
        return;
    }

    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint kt_loc = pass * 2u + kh;
        const uint kt = kt0 + kt_loc;
        threadgroup half4* dst4 = (threadgroup half4*)(sW + row_in_tile * BK + kt_loc * 16u);
        if (kt >= ((uint)K >> 4)) {
            dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
            dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
            continue;
        }
        device const uint32_t* tile = streams + ((uint64_t)kt * n_nt + nt) * W_words;
        const uint4 qw = (CODE == 0u)
                       ? d2_fitq_decode_row16_any(tile, code_dyn, r, lane)
                       : d2_fitq_decode_row16_spec<CODE>(tile, r, lane);
        d2_fitq_store_w16_h4(dst4, qw, hc, signed_i8_lower);
    }
}

template <int BM>
static inline void d2_fitq_nax_load_x(
    threadgroup half* sX, device const void* X, device const float* x_scale,
    int m0, int tm, int K, int k0, uint act_mode, uint a8_bs, ushort tiitg)
{
    constexpr int BK = 64;
    const int n_a8 = K / (int)a8_bs;
    const int tot4 = (BM * BK) >> 2;
    threadgroup half4* sX4 = (threadgroup half4*)sX;
    for (int idx = (int)tiitg; idx < tot4; idx += 128) {
        const int r = idx >> 4;
        const int c4 = idx & 15;
        if (r >= tm || (k0 + c4 * 4) >= K) {
            sX4[idx] = half4(0.0h);
            continue;
        }
        const uint64_t gx4 = ((uint64_t)(m0 + r) * (uint64_t)K + (uint64_t)k0) >> 2;
        if (act_mode == 1u) {
            sX4[idx] = half4(((device const float4*)X)[gx4 + (uint)c4]);
        } else {
            const uint b = (uint)(k0 + c4 * 4) / a8_bs;
            const float sc = x_scale[(uint64_t)(m0 + r) * (uint64_t)n_a8 + b];
            const char4 av = ((device const char4*)X)[gx4 + (uint)c4];
            sX4[idx] = half4(float4(av) * sc);
        }
    }
}

template <int BM, uint CODE>
static inline void d2_fitq_gemm_nax_impl(
    device const uint8_t* W_raw, device const float* s_row,
    device const void* X, device const float* x_scale, device const float* x_sum_a,
    device void* Y_raw, constant D2FitqGemmArgs& a,
    device const uint32_t* out_signs,
    threadgroup half* shmem, uint2 tgpig, ushort tiitg)
{
    (void)x_sum_a;
    (void)out_signs;
    constexpr int BN = 64, BK = 64;
    const int M = (int)a.M, N = (int)a.N, K = (int)a.K;
    const int n0 = (int)tgpig.x * BN, m0 = (int)tgpig.y * BM;
    if (m0 >= M || n0 >= N) return;
    const int tm = min(BM, M - m0), tn = min(BN, N - n0);
    const bool full_m = (m0 + BM <= M);
    const bool full_n = (n0 + BN <= N);
    const half hc = (half)a.centre;
    const bool signed_i8 = ((a.flags & 1u) != 0u);
    const uint a8_bs = (a.a8_block_size >= 16u) ? a.a8_block_size : 128u;

    threadgroup half* sa0 = shmem;            // 8 KiB
    threadgroup half* sa1 = shmem + BN * BK;  // 8 KiB (sa1 for DB in A16, or sX in F32/A8)
    auto tA0 = tensor(sa0, dextents<int32_t, 2>(BK, BN), array<int, 2>({1, BK}));
    auto tA1 = tensor(sa1, dextents<int32_t, 2>(BK, BN), array<int, 2>({1, BK}));

    matmul2d<matmul2d_descriptor(
        BM, BN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    if (a.act_mode == 0u && ((K & 63) == 0)) {
        // A16 (half*): 16 KiB double-buffered sW, direct X tensor, direct register-scaled cT.store!
        auto tB_init = tensor((device half*)X, dextents<int32_t, 2>(BK, BM), array<int, 2>({1, K}));
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tB_init), decltype(tA0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

        d2_fitq_nax_load_w64x64<CODE>(sa0, W_raw, a.code, n0, N, K, 0, hc, signed_i8, tiitg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int cur = 0;
        if (full_m) {
            for (int k0 = 0; k0 < K; k0 += BK) {
                auto tBv = tensor((device half*)X + (uint64_t)m0 * K + k0,
                                  dextents<int32_t, 2>(BK, BM), array<int, 2>({1, K}));
                if (cur == 0) mm.run(tBv, tA0, cT);
                else          mm.run(tBv, tA1, cT);
                const int kn = k0 + BK;
                if (kn < K) {
                    d2_fitq_nax_load_w64x64<CODE>(cur == 0 ? sa1 : sa0, W_raw, a.code, n0, N, K, kn, hc, signed_i8, tiitg);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    cur ^= 1;
                }
            }
        } else {
            for (int k0 = 0; k0 < K; k0 += BK) {
                auto tBv = tensor((device half*)X + (uint64_t)m0 * K + k0,
                                  dextents<int32_t, 2>(BK, tm), array<int, 2>({1, K}));
                if (cur == 0) mm.run(tBv, tA0, cT);
                else          mm.run(tBv, tA1, cT);
                const int kn = k0 + BK;
                if (kn < K) {
                    d2_fitq_nax_load_w64x64<CODE>(cur == 0 ? sa1 : sa0, W_raw, a.code, n0, N, K, kn, hc, signed_i8, tiitg);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    cur ^= 1;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage s_row[n0..n0+63] * unit (256 B) and scale cT directly in registers!
        threadgroup float* s_sr = (threadgroup float*)shmem;
        if (tiitg < 64) s_sr[tiitg] = (n0 + (int)tiitg < N) ? (s_row[n0 + (int)tiitg] * a.unit) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (a.out_f16 != 0u) {
            auto cH = mm.template get_destination_cooperative_tensor<decltype(tB_init), decltype(tA0), half>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    const uint col = (uint)cT.get_multidimensional_index(i)[0];
                    float v = cT[i] * s_sr[col];
                    if (a.relu2_out != 0u) v = d2_relu2(v);
                    cH[i] = (half)v;
                }
            }
            if (full_m && full_n) {
                auto tD = tensor((device half*)Y_raw + (uint64_t)m0 * N + n0,
                                 dextents<int32_t, 2>(BN, BM), array<int, 2>({1, N}));
                cH.store(tD);
            } else {
                auto tD = tensor((device half*)Y_raw + (uint64_t)m0 * N + n0,
                                 dextents<int32_t, 2>(tn, tm), array<int, 2>({1, N}));
                cH.store(tD);
            }
        } else {
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    const uint col = (uint)cT.get_multidimensional_index(i)[0];
                    float v = cT[i] * s_sr[col];
                    if (a.relu2_out != 0u) v = d2_relu2(v);
                    cT[i] = v;
                }
            }
            if (full_m && full_n) {
                auto tD = tensor((device float*)Y_raw + (uint64_t)m0 * N + n0,
                                 dextents<int32_t, 2>(BN, BM), array<int, 2>({1, N}));
                cT.store(tD);
            } else {
                auto tD = tensor((device float*)Y_raw + (uint64_t)m0 * N + n0,
                                 dextents<int32_t, 2>(tn, tm), array<int, 2>({1, N}));
                cT.store(tD);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if constexpr (BM <= 64) {
        // F32 (act_mode==1), Block-A8 (act_mode==2), or non-64-multiple K A16: 8 KiB sW + 4/8 KiB sX <= 16 KiB
        auto tBs = tensor(sa1, dextents<int32_t, 2>(BK, BM), array<int, 2>({1, BK}));
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tBs), decltype(tA0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

        for (int k0 = 0; k0 < K; k0 += BK) {
            d2_fitq_nax_load_w64x64<CODE>(sa0, W_raw, a.code, n0, N, K, k0, hc, signed_i8, tiitg);
            if (a.act_mode == 0u) {
                const int tot4 = (BM * BK) >> 2;
                threadgroup half4* sX4 = (threadgroup half4*)sa1;
                for (int idx = (int)tiitg; idx < tot4; idx += 128) {
                    const int r = idx >> 4, c4 = idx & 15;
                    if (r >= tm || (k0 + c4 * 4) >= K) sX4[idx] = half4(0.0h);
                    else sX4[idx] = ((device const half4*)X)[(((uint64_t)(m0 + r) * (uint64_t)K + (uint64_t)k0) >> 2) + (uint)c4];
                }
            } else {
                d2_fitq_nax_load_x<BM>(sa1, X, x_scale, m0, tm, K, k0, a.act_mode, a8_bs, tiitg);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(tBs, tA0, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* s_sr = (threadgroup float*)shmem;
        if (tiitg < 64) s_sr[tiitg] = (n0 + (int)tiitg < N) ? (s_row[n0 + (int)tiitg] * a.unit) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (a.out_f16 != 0u) {
            auto cH = mm.template get_destination_cooperative_tensor<decltype(tBs), decltype(tA0), half>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    const uint col = (uint)cT.get_multidimensional_index(i)[0];
                    float v = cT[i] * s_sr[col];
                    if (a.relu2_out != 0u) v = d2_relu2(v);
                    cH[i] = (half)v;
                }
            }
            if (full_m && full_n) {
                auto tD = tensor((device half*)Y_raw + (uint64_t)m0 * N + n0,
                                 dextents<int32_t, 2>(BN, BM), array<int, 2>({1, N}));
                cH.store(tD);
            } else {
                auto tD = tensor((device half*)Y_raw + (uint64_t)m0 * N + n0,
                                 dextents<int32_t, 2>(tn, tm), array<int, 2>({1, N}));
                cH.store(tD);
            }
        } else {
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    const uint col = (uint)cT.get_multidimensional_index(i)[0];
                    float v = cT[i] * s_sr[col];
                    if (a.relu2_out != 0u) v = d2_relu2(v);
                    cT[i] = v;
                }
            }
            if (full_m && full_n) {
                auto tD = tensor((device float*)Y_raw + (uint64_t)m0 * N + n0,
                                 dextents<int32_t, 2>(BN, BM), array<int, 2>({1, N}));
                cT.store(tD);
            } else {
                auto tD = tensor((device float*)Y_raw + (uint64_t)m0 * N + n0,
                                 dextents<int32_t, 2>(tn, tm), array<int, 2>({1, N}));
                cT.store(tD);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define DEF_FITQ_NAX(NAME, BM, CODE_VAL) \
kernel void NAME( \
    device const uint8_t* W [[buffer(0)]], device const float* s_row [[buffer(1)]], \
    device const void* X [[buffer(2)]], device const float* x_scale [[buffer(3)]], \
    device const float* x_sum_a [[buffer(4)]], device void* Y [[buffer(5)]], \
    constant D2FitqGemmArgs& a [[buffer(6)]], device const uint32_t* out_signs [[buffer(7)]], \
    threadgroup half* sh [[threadgroup(0)]], \
    uint2 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]) { \
    d2_fitq_gemm_nax_impl<BM, CODE_VAL>(W, s_row, X, x_scale, x_sum_a, Y, a, out_signs, sh, tgpig, tiitg); \
}

DEF_FITQ_NAX(d2_fitq_gemm_nax_m32,         32,  0u)
DEF_FITQ_NAX(d2_fitq_gemm_nax_m64,         64,  0u)
DEF_FITQ_NAX(d2_fitq_gemm_nax_m128,        128, 0u)
DEF_FITQ_NAX(d2_fitq_gemm_nax_fq4_m32,     32,  D2_FITQ_FQ4)
DEF_FITQ_NAX(d2_fitq_gemm_nax_fq4_m64,     64,  D2_FITQ_FQ4)
DEF_FITQ_NAX(d2_fitq_gemm_nax_fq4_m128,    128, D2_FITQ_FQ4)
DEF_FITQ_NAX(d2_fitq_gemm_nax_fq4p5_m32,   32,  D2_FITQ_FQ4P5)
DEF_FITQ_NAX(d2_fitq_gemm_nax_fq4p5_m64,   64,  D2_FITQ_FQ4P5)
DEF_FITQ_NAX(d2_fitq_gemm_nax_fq4p5_m128,  128, D2_FITQ_FQ4P5)
DEF_FITQ_NAX(d2_fitq_gemm_nax_fq5_m32,     32,  D2_FITQ_FQ5)
DEF_FITQ_NAX(d2_fitq_gemm_nax_fq5_m64,     64,  D2_FITQ_FQ5)
DEF_FITQ_NAX(d2_fitq_gemm_nax_fq5_m128,    128, D2_FITQ_FQ5)
DEF_FITQ_NAX(d2_fitq_gemm_nax_fq5p5_m32,   32,  D2_FITQ_FQ5P5)
DEF_FITQ_NAX(d2_fitq_gemm_nax_fq5p5_m64,   64,  D2_FITQ_FQ5P5)
DEF_FITQ_NAX(d2_fitq_gemm_nax_fq5p5_m128,  128, D2_FITQ_FQ5P5)
DEF_FITQ_NAX(d2_fitq_gemm_nax_fq6_m32,     32,  D2_FITQ_FQ6)
DEF_FITQ_NAX(d2_fitq_gemm_nax_fq6_m64,     64,  D2_FITQ_FQ6)
DEF_FITQ_NAX(d2_fitq_gemm_nax_fq6_m128,    128, D2_FITQ_FQ6)
DEF_FITQ_NAX(d2_fitq_gemm_nax_plain8_m32,  32,  D2_FITQ_PLAIN8)
DEF_FITQ_NAX(d2_fitq_gemm_nax_plain8_m64,  64,  D2_FITQ_PLAIN8)
DEF_FITQ_NAX(d2_fitq_gemm_nax_plain8_m128, 128, D2_FITQ_PLAIN8)

// ---------------------------------------------------------------------------
// 7b. Split-K 1-SG/tile A16 NAX for M=4..32 (BN=32, BK=64, NSG=4, 16 KiB TG)
//     Zero cross-SG TG barriers inside K-loop (simdgroup_barrier only!).
//     Requires act_mode == 0 (A16), K % 256 == 0, N % 32 == 0.
//     Grid: (N / 32, 1, 1), TG: (128, 1, 1), threadgroup(0) = 16384 B.
// ---------------------------------------------------------------------------
template <uint CODE>
static inline void d2_fitq_nax_sk_load_w32x64(
    threadgroup half* sa, device const uint8_t* W_raw,
    uint code_dyn, int n0, int N, int K, uint k0, half hc, bool signed_i8_lower,
    uint lane)
{
    constexpr int BK = 64;
    const bool is_plain8 = (CODE == D2_FITQ_PLAIN8) || (CODE == 0u && code_dyn == D2_FITQ_PLAIN8);
    if (is_plain8) {
        const int gn = n0 + (int)lane;
        threadgroup half4* dst4 = (threadgroup half4*)(sa + (int)lane * BK);
        if (gn >= N) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) dst4[i] = half4(0.0h);
            return;
        }
        device const uint4* rp = (device const uint4*)(W_raw + (uint64_t)gn * (uint64_t)K + (uint64_t)k0);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            d2_fitq_store_w16_h4(dst4 + p * 4, rp[p], hc, signed_i8_lower);
        }
        return;
    }

    const uint r = lane & 15u;
    const uint kh = lane >> 4;
    const uint nt0 = (uint)n0 >> 4;
    const uint n_nt = (uint)N >> 4;
    const uint kt0 = k0 >> 4;
    const uint W_words = (CODE == 0u) ? d2_fitq_tile_words(code_dyn) : d2_fitq_tile_words(CODE);
    device const uint32_t* streams = (device const uint32_t*)W_raw;

    #pragma unroll
    for (uint nt_loc = 0u; nt_loc < 2u; ++nt_loc) {
        const uint nt = nt0 + nt_loc;
        const uint row_in_tile = nt_loc * 16u + r;
        #pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint kt_loc = pass * 2u + kh;
            const uint kt = kt0 + kt_loc;
            threadgroup half4* dst4 = (threadgroup half4*)(sa + row_in_tile * BK + kt_loc * 16u);
            device const uint32_t* tile = streams + ((uint64_t)kt * n_nt + nt) * W_words;
            const uint4 qw = (CODE == 0u)
                           ? d2_fitq_decode_row16_any(tile, code_dyn, r, lane)
                           : d2_fitq_decode_row16_spec<CODE>(tile, r, lane);
            d2_fitq_store_w16_h4(dst4, qw, hc, signed_i8_lower);
        }
    }
}

template <int BMD, uint CODE>
static inline void d2_fitq_nax_sk_impl(
    device const uint8_t* W_raw, device const float* s_row,
    device const void* X, device const float* x_scale, device const float* x_sum_a,
    device void* Y_raw, constant D2FitqGemmArgs& a,
    device const uint32_t* out_signs,
    threadgroup half* shmem, uint tgid, uint sgitg, uint lane)
{
    (void)x_scale;
    (void)x_sum_a;
    (void)out_signs;
    constexpr int BN = 32, BK = 64, NSG = 4;
    const int M = (int)a.M, N = (int)a.N, K = (int)a.K;
    const int n0 = (int)tgid * BN;
    if (n0 >= N || M <= 0) return;
    const int tn = min(BN, N - n0);
    const int tm = min(BMD, M);
    const bool full_m = (M >= BMD);
    const half hc = (half)a.centre;
    const bool signed_i8 = ((a.flags & 1u) != 0u);

    threadgroup half* sa = shmem + (int)sgitg * BN * BK; // 4 KiB per SG -> 16 KiB total
    auto tA = tensor(sa, dextents<int32_t, 2>(BK, BN), array<int, 2>({1, BK}));
    matmul2d<matmul2d_descriptor(
        BMD, BN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;
    auto tBi = tensor((device half*)X, dextents<int32_t, 2>(BK, tm), array<int, 2>({1, K}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tBi), decltype(tA), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint nb = (uint)K >> 8;
    const uint pair = sgitg;
    device half* Xh = (device half*)X;

    for (uint blk = 0u; blk < nb; ++blk) {
        const uint k0 = blk * 256u + pair * 64u;
        d2_fitq_nax_sk_load_w32x64<CODE>(sa, W_raw, a.code, n0, N, K, k0, hc, signed_i8, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (full_m) {
            auto tBv = tensor(Xh + k0, dextents<int32_t, 2>(BK, BMD), array<int, 2>({1, K}));
            mm.run(tBv, tA, cT);
        } else {
            auto tBv = tensor(Xh + k0, dextents<int32_t, 2>(BK, tm), array<int, 2>({1, K}));
            mm.run(tBv, tA, cT);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red = (threadgroup float*)shmem; // 4 * BMD * 32 * 4B <= 16 KiB for BMD <= 32
    auto tR = tensor(red + (int)sgitg * BMD * BN, dextents<int32_t, 2>(BN, BMD), array<int, 2>({1, BN}));
    cT.store(tR);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float u = a.unit;
    const int tid = (int)sgitg * 32 + (int)lane;
    for (int idx = tid; idx < BMD * BN; idx += NSG * 32) {
        const int r = idx / BN;
        const int c = idx % BN;
        if (r < tm && c < tn) {
            float sum = (red[0 * BMD * BN + idx] + red[1 * BMD * BN + idx])
                      + (red[2 * BMD * BN + idx] + red[3 * BMD * BN + idx]);
            sum *= s_row[n0 + c] * u;
            d2_fitq_write_elem(Y_raw, (uint64_t)r * (uint64_t)N + (uint64_t)(n0 + c), sum, a.relu2_out, a.out_f16);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#define DEF_FITQ_NAX_SK(NAME, BMD, CODE_VAL) \
kernel void NAME( \
    device const uint8_t* W [[buffer(0)]], device const float* s_row [[buffer(1)]], \
    device const void* X [[buffer(2)]], device const float* x_scale [[buffer(3)]], \
    device const float* x_sum_a [[buffer(4)]], device void* Y [[buffer(5)]], \
    constant D2FitqGemmArgs& a [[buffer(6)]], device const uint32_t* out_signs [[buffer(7)]], \
    threadgroup half* sh [[threadgroup(0)]], \
    uint tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    d2_fitq_nax_sk_impl<BMD, CODE_VAL>(W, s_row, X, x_scale, x_sum_a, Y, a, out_signs, sh, tgid, sgitg, lane); \
}

DEF_FITQ_NAX_SK(d2_fitq_nax_sk_m8,         8,  0u)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_m16,        16, 0u)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_m32,        32, 0u)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_fq4_m8,     8,  D2_FITQ_FQ4)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_fq4_m16,    16, D2_FITQ_FQ4)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_fq4_m32,    32, D2_FITQ_FQ4)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_fq4p5_m8,   8,  D2_FITQ_FQ4P5)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_fq4p5_m16,  16, D2_FITQ_FQ4P5)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_fq4p5_m32,  32, D2_FITQ_FQ4P5)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_fq5_m8,     8,  D2_FITQ_FQ5)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_fq5_m16,    16, D2_FITQ_FQ5)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_fq5_m32,    32, D2_FITQ_FQ5)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_fq5p5_m8,   8,  D2_FITQ_FQ5P5)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_fq5p5_m16,  16, D2_FITQ_FQ5P5)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_fq5p5_m32,  32, D2_FITQ_FQ5P5)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_fq6_m8,     8,  D2_FITQ_FQ6)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_fq6_m16,    16, D2_FITQ_FQ6)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_fq6_m32,    32, D2_FITQ_FQ6)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_plain8_m8,  8,  D2_FITQ_PLAIN8)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_plain8_m16, 16, D2_FITQ_PLAIN8)
DEF_FITQ_NAX_SK(d2_fitq_nax_sk_plain8_m32, 32, D2_FITQ_PLAIN8)

// ---------------------------------------------------------------------------
// 7c. Multi-M A16 NAX plain8 LM-Head Argmax Stage 1 (B=5..32, reads 402 MB lm_head ONCE!)
//     Feeds directly into d2_lm_argmax_s2. Deterministic tie-breaking (highest val, lowest idx).
//     Grid: (n_blocks, (M + 31) / 32, 1), TG: (128, 1, 1), threadgroup(0) = 16384 B.
// ---------------------------------------------------------------------------
kernel void d2_fitq_nax_lm_argmax_plain8_m32_s1(
    device const uint8_t* q_u8    [[buffer(0)]],
    device const float*   s_row   [[buffer(1)]],
    device const void*    x_rot   [[buffer(2)]],
    device const float*   x_scale [[buffer(3)]],
    device const float*   x_sum_a [[buffer(4)]],
    device float*         blk_val [[buffer(5)]],
    device int32_t*       blk_idx [[buffer(6)]],
    constant D2FitqGemvArgs& a    [[buffer(7)]],
    threadgroup half*     shmem   [[threadgroup(0)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]])
{
    (void)x_scale;
    (void)x_sum_a;
    constexpr int BM = 32, BN = 64, BK = 64;
    const int M = (int)a.M, N = (int)a.N, K = (int)a.K;
    const int m0 = (int)tgpig.y * BM;
    if (m0 >= M || tgpig.x >= a.n_blocks) return;
    const int tm = min(BM, M - m0);
    const half hc = (half)a.centre;
    const float u = a.unit;

    threadgroup half*  sa0 = shmem;            // 8 KiB
    threadgroup half*  sa1 = shmem + BN * BK;  // 8 KiB (double-buffered during K-loop!)
    threadgroup float* red = (threadgroup float*)shmem; // 32 * 64 * 4B = 8 KiB epilogue
    auto tA0 = tensor(sa0, dextents<int32_t, 2>(BK, BN), array<int, 2>({1, BK}));
    auto tA1 = tensor(sa1, dextents<int32_t, 2>(BK, BN), array<int, 2>({1, BK}));
    matmul2d<matmul2d_descriptor(
        BM, BN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    constexpr int LPR = 128 / BM; // 4 lanes per row
    const int r  = (int)tiitg / LPR;
    const int lp = (int)tiitg % LPR;
    float   best_v = -INFINITY;
    int32_t best_i = 0;

    device half* Xm = (device half*)x_rot + (uint64_t)m0 * (uint64_t)K;
    const int n_stride = (int)a.n_blocks * BN;

    for (int n0 = (int)tgpig.x * BN; n0 < N; n0 += n_stride) {
        const int tn = min(BN, N - n0);
        auto tBi = tensor(Xm, dextents<int32_t, 2>(BK, tm), array<int, 2>({1, K}));
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tBi), decltype(tA0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

        d2_fitq_nax_load_w64x64<D2_FITQ_PLAIN8>(sa0, q_u8, D2_FITQ_PLAIN8, n0, N, K, 0, hc, false, tiitg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int cur = 0;
        for (int k0 = 0; k0 < K; k0 += BK) {
            auto tBv = tensor(Xm + k0, dextents<int32_t, 2>(BK, tm), array<int, 2>({1, K}));
            if (cur == 0) mm.run(tBv, tA0, cT);
            else          mm.run(tBv, tA1, cT);
            const int kn = k0 + BK;
            if (kn < K) {
                d2_fitq_nax_load_w64x64<D2_FITQ_PLAIN8>(cur == 0 ? sa1 : sa0, q_u8, D2_FITQ_PLAIN8, n0, N, K, kn, hc, false, tiitg);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                cur ^= 1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tR = tensor(red, dextents<int32_t, 2>(BN, BM), array<int, 2>({1, BN}));
        cT.store(tR);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r < tm) {
            for (int c = lp; c < tn; c += LPR) {
                const float v = red[r * BN + c] * s_row[n0 + c] * u;
                const int32_t idx = n0 + c;
                if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint m = LPR >> 1; m > 0u; m >>= 1u) {
        const float   pv = simd_shuffle_xor(best_v, m);
        const int32_t pi = simd_shuffle_xor(best_i, m);
        if (pv > best_v || (pv == best_v && pi < best_i)) { best_v = pv; best_i = pi; }
    }
    if (lp == 0 && r < tm) {
        blk_val[(uint64_t)(m0 + r) * a.n_blocks + tgpig.x] = best_v;
        blk_idx[(uint64_t)(m0 + r) * a.n_blocks + tgpig.x] = best_i;
    }
}

#endif // D2_HAS_NAX
