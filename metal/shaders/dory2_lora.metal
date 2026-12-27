// Dory 2.0 Runtime LoRA Adapter & Loop Rank-256 Adapter Kernels
// Computes Y[m, :] += scale * mask[m] * ((X[m, :] @ A^T) * gate) @ B^T (or B_T)
// cleanly over quantized base weights without mutating base weights.
//   - Supports BF16, F16, F32, Q8_0 (2B-safe packed_ushort4) adapter matrices
//   - Supports arbitrary rank (including LoRA r=4..64 and loop adapter r=256)
//   - Small-M (M <= 8) register-tiled + Tiled simdgroup_matrix (M > 8)
//   - Ordering note: for MLP up_proj + relu2, run base up_proj with relu2_out=0,
//     apply d2_lora_add_b*, then run d2_relu2_f32_to_f16.
// Pure MSL 4.0 — zero external dependencies.

#include "dory2_quant.h"

struct D2LoraArgs {
    uint32_t M;             // n_tokens
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t rank;
    float    scale;
    uint32_t use_mask;      // 1 = multiply by lora_mask[m] (One-Pass [V|D])
    uint32_t use_gate;      // 1 = multiply hidden[m, r] by adapter_gate[r] (loop adapter)
    uint32_t x_is_f16;      // 1 = X is half*, 0 = X is float*
    uint32_t out_is_f16;    // 1 = Y is half*, 0 = Y is float*
    uint32_t b_transposed;  // 0 = B is [out_dim, rank], 1 = B is [rank, out_dim]
    uint32_t _pad0;
    uint32_t _pad1;
};

static inline float d2_lora_load_x(device const void* X, uint64_t idx, uint32_t x_is_f16) {
    return x_is_f16 ? (float)((device const half*)X)[idx] : ((device const float*)X)[idx];
}

static inline float4 d2_lora_load_x4(device const void* X, uint64_t idx, uint32_t x_is_f16) {
    return x_is_f16 ? float4(((device const half4*)X)[idx >> 2]) : ((device const float4*)X)[idx >> 2];
}

template <int ATYPE> // 0=F32, 1=F16, 2=BF16, 3=Q8_0
static inline float d2_lora_dot_row(
    device const uint8_t* w_row, device const void* x_row, uint32_t K, uint32_t x_is_f16, uint lane)
{
    float acc = 0.0f;
    if constexpr (ATYPE == 3) { // Q8_0 (34B, 2B-safe)
        const uint nb = K >> 5;
        for (uint bi = lane; bi < nb; bi += 32u) {
            device const uint8_t* bp = w_row + (uint64_t)bi * 34ul;
            const float d = (float)d2_load_half_2b(bp);
            device const packed_ushort4* u = (device const packed_ushort4*)(bp + 2u);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const ushort4 v = ushort4(u[j]);
                const float4 x0 = d2_lora_load_x4(x_row, (uint64_t)(bi * 32u + j * 8), x_is_f16);
                const float4 x1 = d2_lora_load_x4(x_row, (uint64_t)(bi * 32u + j * 8 + 4), x_is_f16);
                s += dot(float4(as_type<char4>(v.xy)), x0);
                s += dot(float4(as_type<char4>(v.zw)), x1);
            }
            acc = fma(d, s, acc);
        }
    } else {
        const uint k4 = K >> 2;
        for (uint i = lane; i < k4; i += 32u) {
            const float4 xv = d2_lora_load_x4(x_row, (uint64_t)(i * 4u), x_is_f16);
            float4 wv;
            if constexpr (ATYPE == 0)      wv = ((device const float4*)w_row)[i];
            else if constexpr (ATYPE == 1) wv = float4(((device const half4*)w_row)[i]);
            else                           wv = float4(((device const bfloat4*)w_row)[i]);
            acc += dot(wv, xv);
        }
        for (uint i = (k4 << 2) + lane; i < K; i += 32u) {
            const float xv = d2_lora_load_x(x_row, (uint64_t)i, x_is_f16);
            float wv;
            if constexpr (ATYPE == 0)      wv = ((device const float*)w_row)[i];
            else if constexpr (ATYPE == 1) wv = (float)((device const half*)w_row)[i];
            else                           wv = (float)((device const bfloat*)w_row)[i];
            acc = fma(wv, xv, acc);
        }
    }
    return acc;
}

template <int ATYPE>
static inline uint64_t d2_lora_row_bytes(uint32_t K) {
    if constexpr (ATYPE == 3) return (uint64_t)(K >> 5) * 34ul;
    if constexpr (ATYPE == 0) return (uint64_t)K * 4ul;
    return (uint64_t)K * 2ul;
}

// ---------------------------------------------------------------------------
// Step A (Small-M, M <= 8 per TG): mid[m, r] = scale * mask[m] * gate[r] * dot(A[r], X[m])
// Grid: (ceil(rank / 2), ceil(M / 8), 1), TG: (128, 1, 1) (4 simdgroups)
// ---------------------------------------------------------------------------
template <int ATYPE>
static inline void d2_lora_proj_a_small_impl(
    device const uint8_t* A, device const void* X,
    device const float* lora_mask, device const float* adapter_gate,
    device float* mid, constant D2LoraArgs& args,
    uint2 tgid, uint sg, uint lane)
{
    const uint r0 = tgid.x * 2u;
    const uint m0 = tgid.y * 8u;
    if (r0 >= args.rank || m0 >= args.M) return;
    const bool has_r1 = (r0 + 1u < args.rank);
    const uint mc = min(8u, args.M - m0);
    const uint64_t rb = d2_lora_row_bytes<ATYPE>(args.in_dim);
    device const uint8_t* a0 = A + (uint64_t)r0 * rb;
    device const uint8_t* a1 = has_r1 ? (a0 + rb) : a0;
    const uint64_t x_row_bytes = (uint64_t)args.in_dim * (args.x_is_f16 ? 2ul : 4ul);

    const float g0 = args.use_gate ? adapter_gate[r0] : 1.0f;
    const float g1 = (args.use_gate && has_r1) ? adapter_gate[r0 + 1u] : 1.0f;

    // 4 simdgroups split the K rows? Better: each SG handles m in {sg, sg+4} so 0 TG barriers!
    for (uint lm = sg; lm < mc; lm += 4u) {
        const uint m = m0 + lm;
        const float mk = args.use_mask ? lora_mask[m] : 1.0f;
        if (mk == 0.0f) {
            if (lane == 0u) {
                mid[(uint64_t)m * args.rank + r0] = 0.0f;
                if (has_r1) mid[(uint64_t)m * args.rank + r0 + 1u] = 0.0f;
            }
            continue;
        }
        device const uint8_t* xptr = (device const uint8_t*)X + (uint64_t)m * x_row_bytes;
        const float s0 = simd_sum(d2_lora_dot_row<ATYPE>(a0, xptr, args.in_dim, args.x_is_f16, lane));
        const float s1 = has_r1 ? simd_sum(d2_lora_dot_row<ATYPE>(a1, xptr, args.in_dim, args.x_is_f16, lane)) : 0.0f;
        if (lane == 0u) {
            mid[(uint64_t)m * args.rank + r0] = s0 * args.scale * mk * g0;
            if (has_r1) mid[(uint64_t)m * args.rank + r0 + 1u] = s1 * args.scale * mk * g1;
        }
    }
}

#define DEF_LORA_A_SMALL(NAME, AT) \
kernel void NAME(device const uint8_t* A [[buffer(0)]], device const void* X [[buffer(1)]], \
                 device const float* mask [[buffer(2)]], device const float* gate [[buffer(3)]], \
                 device float* mid [[buffer(4)]], constant D2LoraArgs& args [[buffer(5)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    d2_lora_proj_a_small_impl<AT>(A, X, mask, gate, mid, args, tgid, sg, lane); \
}

DEF_LORA_A_SMALL(d2_lora_proj_a_small_f32,  0)
DEF_LORA_A_SMALL(d2_lora_proj_a_small_f16,  1)
DEF_LORA_A_SMALL(d2_lora_proj_a_small_bf16, 2)
DEF_LORA_A_SMALL(d2_lora_proj_a_small_q8_0, 3)

// ---------------------------------------------------------------------------
// Step B (Small-M, M <= 8 per TG): Y[m, o] += dot(B[o, :], mid[m, :])
// Reads B[o, :] once across up to 8 tokens; handles arbitrary rank via chunking!
// Grid: (ceil(out_dim / 4), ceil(M / 8), 1), TG: (128, 1, 1) (1 SG per output row)
// ---------------------------------------------------------------------------
template <int ATYPE>
static inline void d2_lora_add_b_small_impl(
    device const uint8_t* B, device const float* mid,
    device const float* lora_mask, device void* Y,
    constant D2LoraArgs& args, uint2 tgid, uint sg, uint lane)
{
    const uint o = tgid.x * 4u + sg;
    const uint m0 = tgid.y * 8u;
    if (o >= args.out_dim || m0 >= args.M) return;
    const uint mc = min(8u, args.M - m0);
    const uint64_t rb = d2_lora_row_bytes<ATYPE>(args.rank);
    device const uint8_t* brow = B + (uint64_t)o * rb;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (ATYPE == 3) { // Q8_0 (34B, 2B-safe)
        const uint nb = args.rank >> 5;
        for (uint bi = lane; bi < nb; bi += 32u) {
            device const uint8_t* bp = brow + (uint64_t)bi * 34ul;
            const float d = (float)d2_load_half_2b(bp);
            device const packed_ushort4* u = (device const packed_ushort4*)(bp + 2u);
            float4 w[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const ushort4 v = ushort4(u[j]);
                w[2 * j + 0] = float4(as_type<char4>(v.xy));
                w[2 * j + 1] = float4(as_type<char4>(v.zw));
            }
            #pragma unroll
            for (uint lm = 0u; lm < 8u; ++lm) {
                if (lm < mc && (!args.use_mask || lora_mask[m0 + lm] != 0.0f)) {
                    device const float4* mp = (device const float4*)(mid + (uint64_t)(m0 + lm) * args.rank + bi * 32u);
                    float s = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) s += dot(w[j], mp[j]);
                    acc[lm] = fma(d, s, acc[lm]);
                }
            }
        }
    } else {
        const uint r4 = args.rank >> 2;
        for (uint i = lane; i < r4; i += 32u) {
            float4 wv;
            if constexpr (ATYPE == 0)      wv = ((device const float4*)brow)[i];
            else if constexpr (ATYPE == 1) wv = float4(((device const half4*)brow)[i]);
            else                           wv = float4(((device const bfloat4*)brow)[i]);
            #pragma unroll
            for (uint lm = 0u; lm < 8u; ++lm) {
                if (lm < mc && (!args.use_mask || lora_mask[m0 + lm] != 0.0f)) {
                    const float4 mv = ((device const float4*)(mid + (uint64_t)(m0 + lm) * args.rank))[i];
                    acc[lm] += dot(wv, mv);
                }
            }
        }
        for (uint r = (r4 << 2) + lane; r < args.rank; r += 32u) {
            float wv;
            if constexpr (ATYPE == 0)      wv = ((device const float*)brow)[r];
            else if constexpr (ATYPE == 1) wv = (float)((device const half*)brow)[r];
            else                           wv = (float)((device const bfloat*)brow)[r];
            #pragma unroll
            for (uint lm = 0u; lm < 8u; ++lm) {
                if (lm < mc && (!args.use_mask || lora_mask[m0 + lm] != 0.0f)) {
                    acc[lm] = fma(wv, mid[(uint64_t)(m0 + lm) * args.rank + r], acc[lm]);
                }
            }
        }
    }
    #pragma unroll
    for (uint lm = 0u; lm < 8u; ++lm) {
        if (lm < mc && (!args.use_mask || lora_mask[m0 + lm] != 0.0f)) {
            const float tot = simd_sum(acc[lm]);
            if (lane == 0u) {
                const uint64_t yidx = (uint64_t)(m0 + lm) * args.out_dim + o;
                if (args.out_is_f16) ((device half*)Y)[yidx]  = (half)((float)((device half*)Y)[yidx] + tot);
                else                 ((device float*)Y)[yidx] += tot;
            }
        }
    }
}

#define DEF_LORA_B_SMALL(NAME, AT) \
kernel void NAME(device const uint8_t* B [[buffer(0)]], device const float* mid [[buffer(1)]], \
                 device const float* mask [[buffer(2)]], device void* Y [[buffer(3)]], \
                 constant D2LoraArgs& args [[buffer(4)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    d2_lora_add_b_small_impl<AT>(B, mid, mask, Y, args, tgid, sg, lane); \
}

DEF_LORA_B_SMALL(d2_lora_add_b_small_f32,  0)
DEF_LORA_B_SMALL(d2_lora_add_b_small_f16,  1)
DEF_LORA_B_SMALL(d2_lora_add_b_small_bf16, 2)
DEF_LORA_B_SMALL(d2_lora_add_b_small_q8_0, 3)

// Coalesced transposed-B small-M kernel: B_T is [rank, out_dim]
// 4 SGs split rank across 32 contiguous output columns per TG.
// Grid: (ceil(out_dim / 32), ceil(M / 8), 1), TG: (128, 1, 1)
template <int ATYPE>
static inline void d2_lora_add_bt_small_impl(
    device const uint8_t* B_T, device const float* mid,
    device const float* lora_mask, device void* Y,
    constant D2LoraArgs& args, threadgroup float (&tg_red)[4][8][32],
    uint2 tgid, uint sg, uint lane)
{
    const uint o0 = tgid.x * 32u;
    const uint m0 = tgid.y * 8u;
    const uint o  = o0 + lane;
    if (o0 >= args.out_dim || m0 >= args.M) return;
    const uint mc = min(8u, args.M - m0);
    const bool valid_o = (o < args.out_dim);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_o) {
        for (uint r = sg; r < args.rank; r += 4u) {
            const uint64_t bi = (uint64_t)r * args.out_dim + o;
            float bv;
            if constexpr (ATYPE == 0)      bv = ((device const float*)B_T)[bi];
            else if constexpr (ATYPE == 1) bv = (float)((device const half*)B_T)[bi];
            else                           bv = (float)((device const bfloat*)B_T)[bi];
            #pragma unroll
            for (uint lm = 0u; lm < 8u; ++lm) {
                if (lm < mc && (!args.use_mask || lora_mask[m0 + lm] != 0.0f)) {
                    acc[lm] = fma(mid[(uint64_t)(m0 + lm) * args.rank + r], bv, acc[lm]);
                }
            }
        }
    }
    #pragma unroll
    for (uint lm = 0u; lm < 8u; ++lm) tg_red[sg][lm][lane] = acc[lm];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && valid_o) {
        #pragma unroll
        for (uint lm = 0u; lm < 8u; ++lm) {
            if (lm < mc && (!args.use_mask || lora_mask[m0 + lm] != 0.0f)) {
                const float tot = (tg_red[0][lm][lane] + tg_red[1][lm][lane])
                                + (tg_red[2][lm][lane] + tg_red[3][lm][lane]);
                const uint64_t yidx = (uint64_t)(m0 + lm) * args.out_dim + o;
                if (args.out_is_f16) ((device half*)Y)[yidx]  = (half)((float)((device half*)Y)[yidx] + tot);
                else                 ((device float*)Y)[yidx] += tot;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#define DEF_LORA_BT_SMALL(NAME, AT) \
kernel void NAME(device const uint8_t* B_T [[buffer(0)]], device const float* mid [[buffer(1)]], \
                 device const float* mask [[buffer(2)]], device void* Y [[buffer(3)]], \
                 constant D2LoraArgs& args [[buffer(4)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float tg_red[4][8][32]; \
    d2_lora_add_bt_small_impl<AT>(B_T, mid, mask, Y, args, tg_red, tgid, sg, lane); \
}

DEF_LORA_BT_SMALL(d2_lora_add_bt_small_f32,  0)
DEF_LORA_BT_SMALL(d2_lora_add_bt_small_f16,  1)
DEF_LORA_BT_SMALL(d2_lora_add_bt_small_bf16, 2)

// ---------------------------------------------------------------------------
// Multi-M Tiled simdgroup_matrix LoRA (M > 8, arbitrary rank, <= 16 KiB TG!)
// Tile: BM=32, BN=32, BK=32 (x: 32*36*4=4608B, w: 32*36*4=4608B, total 9216B <= 16 KiB)
// 4 simdgroups (2x2), each owns 16x16 output fragment (4x 8x8 FP32 MMAs).
// ---------------------------------------------------------------------------
template <typename T>
__attribute__((always_inline)) static inline void d2_sg_mma_f32(
    thread float2& c, float2 a, float2 b)
{
    simdgroup_matrix<float, 8, 8> A, B, C, D;
    reinterpret_cast<thread float2&>(A.thread_elements()) = a;
    reinterpret_cast<thread float2&>(B.thread_elements()) = b;
    reinterpret_cast<thread float2&>(C.thread_elements()) = c;
    simdgroup_multiply_accumulate(D, A, B, C);
    c = reinterpret_cast<thread float2&>(D.thread_elements());
}

static inline float d2_lora_load_w_elem(device const uint8_t* W, uint64_t row, uint64_t col, uint32_t stride, int atype) {
    if (atype == 0)      return ((device const float*)W)[row * stride + col];
    else if (atype == 1) return (float)((device const half*)W)[row * stride + col];
    else                 return (float)((device const bfloat*)W)[row * stride + col];
}

template <int ATYPE, bool IS_ADD_B>
static inline void d2_lora_tiled_32_impl(
    device const uint8_t* W, device const void* X,
    device const float* lora_mask, device const float* adapter_gate,
    device void* Y, constant D2LoraArgs& args,
    threadgroup float* sx, threadgroup float* sw,
    uint2 tgid, uint sg, uint lane)
{
    constexpr uint BM = 32u, BN = 32u, BK = 32u, KS = 36u, NS = 36u;
    const uint M = args.M;
    const uint N = IS_ADD_B ? args.out_dim : args.rank;
    const uint K = IS_ADD_B ? args.rank    : args.in_dim;
    const uint m0 = tgid.y * BM;
    const uint n0 = tgid.x * BN;
    if (m0 >= M || n0 >= N) return;

    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) | ((lane >> 1) & 3u);
    const uint fn = ((qid & 2u) << 1) | ((lane & 1u) << 1);
    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;
    const uint tid = sg * 32u + lane;

    float2 acc[2][2] = {
        { float2(0.0f), float2(0.0f) },
        { float2(0.0f), float2(0.0f) }
    };

    const bool use_f16_x = (!IS_ADD_B && args.x_is_f16 != 0u);
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            const uint r = idx / BK;
            const uint c = idx % BK;
            const uint gm = m0 + r;
            const uint gk = k0 + c;
            float xv = 0.0f;
            if (gm < M && gk < K) {
                xv = d2_lora_load_x(X, (uint64_t)gm * K + gk, use_f16_x ? 1u : 0u);
            }
            sx[r * KS + c] = xv;
        }
        for (uint idx = tid; idx < BN * BK; idx += 128u) {
            const uint r = idx / BK;
            const uint c = idx % BK;
            const uint gn = n0 + r;
            const uint gk = k0 + c;
            float wv = 0.0f;
            if (gn < N && gk < K) {
                if (IS_ADD_B && args.b_transposed != 0u) {
                    wv = d2_lora_load_w_elem(W, gk, gn, N, ATYPE);
                } else {
                    wv = d2_lora_load_w_elem(W, gn, gk, K, ATYPE);
                }
            }
            sw[c * NS + r] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            float2 a0 = *reinterpret_cast<threadgroup const float2*>(sx + (sg_m * 16u + 0u + fm) * KS + kk + fn);
            float2 a1 = *reinterpret_cast<threadgroup const float2*>(sx + (sg_m * 16u + 8u + fm) * KS + kk + fn);
            float2 b0 = *reinterpret_cast<threadgroup const float2*>(sw + (kk + fm) * NS + sg_n * 16u + 0u + fn);
            float2 b1 = *reinterpret_cast<threadgroup const float2*>(sw + (kk + fm) * NS + sg_n * 16u + 8u + fn);
            d2_sg_mma_f32<float>(acc[0][0], a0, b0);
            d2_sg_mma_f32<float>(acc[0][1], a0, b1);
            d2_sg_mma_f32<float>(acc[1][0], a1, b0);
            d2_sg_mma_f32<float>(acc[1][1], a1, b1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store / accumulate directly from lane elements (zero extra TG store barrier!)
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        const uint gm = m0 + sg_m * 16u + mi * 8u + fm;
        if (gm >= M) continue;
        const float mk = args.use_mask ? lora_mask[gm] : 1.0f;
        if (IS_ADD_B && mk == 0.0f) continue;
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint gn0 = n0 + sg_n * 16u + ni * 8u + fn;
            #pragma unroll
            for (uint e = 0u; e < 2u; ++e) {
                const uint gn = gn0 + e;
                if (gn >= N) continue;
                const uint64_t yidx = (uint64_t)gm * N + gn;
                if constexpr (IS_ADD_B) {
                    const float delta = acc[mi][ni][e];
                    if (args.out_is_f16) ((device half*)Y)[yidx] = (half)((float)((device half*)Y)[yidx] + delta);
                    else                 ((device float*)Y)[yidx] += delta;
                } else {
                    const float g = args.use_gate ? adapter_gate[gn] : 1.0f;
                    ((device float*)Y)[yidx] = acc[mi][ni][e] * args.scale * mk * g;
                }
            }
        }
    }
}

#define DEF_LORA_TILED(NAME, AT, ADDB) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const void* X [[buffer(1)]], \
                 device const float* mask [[buffer(2)]], device const float* gate [[buffer(3)]], \
                 device void* Y [[buffer(4)]], constant D2LoraArgs& args [[buffer(5)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float sx[32u * 36u]; \
    threadgroup float sw[32u * 36u]; \
    d2_lora_tiled_32_impl<AT, ADDB>(W, X, mask, gate, Y, args, sx, sw, tgid, sg, lane); \
}

DEF_LORA_TILED(d2_lora_proj_a_tiled_f32,  0, false)
DEF_LORA_TILED(d2_lora_proj_a_tiled_f16,  1, false)
DEF_LORA_TILED(d2_lora_proj_a_tiled_bf16, 2, false)
DEF_LORA_TILED(d2_lora_add_b_tiled_f32,   0, true)
DEF_LORA_TILED(d2_lora_add_b_tiled_f16,   1, true)
DEF_LORA_TILED(d2_lora_add_b_tiled_bf16,  2, true)
