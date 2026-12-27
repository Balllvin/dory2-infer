// Dory 2.0 Compute-Bound Prefill GEMM & Split-K Multi-M — Metal 4 NAX matmul2d
//   - Zero-branch templates: Q4_0, Q8_0, BF16, Q4_K, Q5_K, Q6_K, Q4_1, F16,
//     split-buffer W4A16_NVFP4 (U8 + F8_E4M3 + args.ws2), split-buffer MXFP8.
//   - TG memory <= 16 KiB: BOTH 8 KiB single-buffered (_sb) AND 16 KiB double-buffered (_db)
//     for M5 Pro A-B-A occupancy tuning (BM=32/64/128, BN=64, BK=64).
//   - Direct FP16 epilogue (_out_f16) and fused ReLU^2 -> FP16 epilogue (_relu2_f16).
//   - Split-K 1-SG/tile NAX (BN=32, BK=64, NSG=4, static 16 KiB TG) for M=2..32.
//   - Direct multi-M LM-head argmax Stage 1 (zero full-vocab DRAM write!).
// Pure MSL 4.0 — zero external dependencies.

#include "dory2_quant.h"

#if D2_HAS_NAX
using namespace mpp::tensor_ops;
#endif

struct D2GemmArgs {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t dtype;
    uint32_t relu2_out;
    uint32_t out_f16;
    float    ws2;      // NVFP4 global FP32 weight_scale_2
    uint32_t _pad1;
};

struct D2ArgmaxArgs {
    uint32_t M;
    uint32_t V;
    uint32_t K;
    uint32_t dtype;
    uint32_t n_blocks;
    float    ws2;
    uint32_t _pad1;
    uint32_t _pad2;
};

#if D2_HAS_NAX

// QKIND mapping: 0=dynamic, 1=Q4_0, 2=Q8_0, 3=BF16, 4=Q4_K, 5=Q5_K, 6=Q6_K,
//                7=Q4_1, 8=F16, 9=split NVFP4, 10=split MXFP8
static inline uint64_t d2_nax_row_bytes(int qkind, uint32_t dtype, int K) {
    if (qkind == 1)  return (uint64_t)(K >> 5) * 18ul;
    if (qkind == 2)  return (uint64_t)(K >> 5) * 34ul;
    if (qkind == 3)  return (uint64_t)K * 2ul;
    if (qkind == 4)  return (uint64_t)(K >> 8) * 144ul;
    if (qkind == 5)  return (uint64_t)(K >> 8) * 176ul;
    if (qkind == 6)  return (uint64_t)(K >> 8) * 210ul;
    if (qkind == 7)  return (uint64_t)(K >> 5) * 20ul;
    if (qkind == 8)  return (uint64_t)K * 2ul;
    if (qkind == 9)  return (uint64_t)(K >> 1);
    if (qkind == 10) return (uint64_t)K;
    return d2_row_bytes(dtype, (uint32_t)K);
}

template <int QKIND>
static inline void d2_nax_load_tile_t(
    threadgroup half* sa, device const uint8_t* W, device const uint8_t* W_scale,
    uint64_t rb, uint32_t dtype, float ws2, int n0, int N, int K, int k0, ushort tiitg)
{
    constexpr int BK = 64;
    const int row = (int)tiitg >> 1;
    const int hq  = (int)tiitg & 1;
    const int gn  = n0 + row;
    threadgroup half* dst = sa + row * BK + hq * 32;
    if (gn >= N) {
        threadgroup half4* dz = (threadgroup half4*)dst;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dz[i] = half4(0.0h);
        return;
    }
    device const uint8_t* rptr = W + (uint64_t)gn * rb;
    if constexpr (QKIND == 1) {
        d2_dequant_q4_0_32(rptr + (uint64_t)(((uint)k0 >> 5) + (uint)hq) * 18ul, dst);
    } else if constexpr (QKIND == 2) {
        d2_dequant_q8_0_32(rptr + (uint64_t)(((uint)k0 >> 5) + (uint)hq) * 34ul, dst);
    } else if constexpr (QKIND == 3) {
        device const bfloat4* src = (device const bfloat4*)((device const bfloat*)rptr + k0 + hq * 32);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int i = 0; i < 8; ++i) d4[i] = half4(float4(src[i]));
    } else if constexpr (QKIND == 4) {
        threadgroup half4* d0 = (threadgroup half4*)(sa + row * BK + hq * 16);
        d2_dequant_q4_K_32((device const d2_block_q4_K*)rptr + ((uint)k0 >> 8), ((int)((uint)k0 >> 6)) & 3, hq, d0, d0 + 8);
    } else if constexpr (QKIND == 5) {
        threadgroup half4* d0 = (threadgroup half4*)(sa + row * BK + hq * 16);
        d2_dequant_q5_K_32((device const d2_block_q5_K*)rptr + ((uint)k0 >> 8), ((int)((uint)k0 >> 6)) & 3, hq, d0, d0 + 8);
    } else if constexpr (QKIND == 6) {
        d2_dequant_q6_K_32((device const d2_block_q6_K*)rptr + ((uint)k0 >> 8), (((int)((uint)k0 >> 6)) & 3) * 2 + hq, dst);
    } else if constexpr (QKIND == 7) {
        d2_dequant_q4_1_32(rptr + (uint64_t)(((uint)k0 >> 5) + (uint)hq) * 20ul, dst);
    } else if constexpr (QKIND == 8) {
        device const half4* src = (device const half4*)((device const half*)rptr + k0 + hq * 32);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int i = 0; i < 8; ++i) d4[i] = src[i];
    } else if constexpr (QKIND == 9) { // split NVFP4
        const uint k32 = ((uint)k0 >> 5) + (uint)hq;
        device const uint8_t* sptr = W_scale + (uint64_t)gn * (uint64_t)((uint)K >> 4);
        d2_dequant_nvfp4_32(rptr + (uint64_t)k32 * 16ul, sptr + (uint64_t)k32 * 2ul, ws2, dst);
    } else if constexpr (QKIND == 10) { // split MXFP8
        const uint k32 = ((uint)k0 >> 5) + (uint)hq;
        device const uint8_t* sptr = W_scale + (uint64_t)gn * (uint64_t)((uint)K >> 5);
        d2_dequant_mxfp8_32(rptr + (uint64_t)k32 * 32ul, sptr[k32], dst);
    } else {
        if (dtype == D2_DTYPE_Q4_0)      d2_dequant_q4_0_32(rptr + (uint64_t)(((uint)k0 >> 5) + (uint)hq) * 18ul, dst);
        else if (dtype == D2_DTYPE_Q4_1) d2_dequant_q4_1_32(rptr + (uint64_t)(((uint)k0 >> 5) + (uint)hq) * 20ul, dst);
        else if (dtype == D2_DTYPE_Q8_0) d2_dequant_q8_0_32(rptr + (uint64_t)(((uint)k0 >> 5) + (uint)hq) * 34ul, dst);
        else if (dtype == D2_DTYPE_Q4_K) {
            threadgroup half4* d0 = (threadgroup half4*)(sa + row * BK + hq * 16);
            d2_dequant_q4_K_32((device const d2_block_q4_K*)rptr + ((uint)k0 >> 8), ((int)((uint)k0 >> 6)) & 3, hq, d0, d0 + 8);
        } else if (dtype == D2_DTYPE_Q5_K) {
            threadgroup half4* d0 = (threadgroup half4*)(sa + row * BK + hq * 16);
            d2_dequant_q5_K_32((device const d2_block_q5_K*)rptr + ((uint)k0 >> 8), ((int)((uint)k0 >> 6)) & 3, hq, d0, d0 + 8);
        } else if (dtype == D2_DTYPE_Q6_K) {
            d2_dequant_q6_K_32((device const d2_block_q6_K*)rptr + ((uint)k0 >> 8), (((int)((uint)k0 >> 6)) & 3) * 2 + hq, dst);
        } else if (dtype == D2_DTYPE_F16) {
            device const half4* src = (device const half4*)((device const half*)rptr + k0 + hq * 32);
            threadgroup half4* d4 = (threadgroup half4*)dst;
            #pragma unroll
            for (int i = 0; i < 8; ++i) d4[i] = src[i];
        } else if (dtype == D2_DTYPE_BF16) {
            device const bfloat4* src = (device const bfloat4*)((device const bfloat*)rptr + k0 + hq * 32);
            threadgroup half4* d4 = (threadgroup half4*)dst;
            #pragma unroll
            for (int i = 0; i < 8; ++i) d4[i] = half4(float4(src[i]));
        } else {
            device const float4* src = (device const float4*)((device const float*)rptr + k0 + hq * 32);
            threadgroup half4* d4 = (threadgroup half4*)dst;
            #pragma unroll
            for (int i = 0; i < 8; ++i) d4[i] = half4(src[i]);
        }
    }
}

template <int BM, int QKIND, bool DOUBLE_BUF, bool RELU2, bool OUT_F16>
static inline void d2_nax_gemm_impl(
    device const uint8_t* W, device const uint8_t* W_scale, device const half* X,
    device void* Y_raw, constant D2GemmArgs& args, threadgroup half* shmem,
    uint2 tgpig, ushort tiitg)
{
    constexpr int BN = 64, BK = 64;
    const int M = (int)args.M, N = (int)args.N, K = (int)args.K;
    const int n0 = (int)tgpig.x * BN, m0 = (int)tgpig.y * BM;
    if (m0 >= M || n0 >= N) return;
    const int tm = min(BM, M - m0), tn = min(BN, N - n0);
    const uint64_t rb = d2_nax_row_bytes(QKIND, args.dtype, K);

    threadgroup half* sa0 = shmem;
    threadgroup half* sa1 = DOUBLE_BUF ? (shmem + BN * BK) : shmem;
    auto tA0 = tensor(sa0, dextents<int32_t, 2>(BK, BN), array<int, 2>({1, BK}));
    auto tA1 = tensor(sa1, dextents<int32_t, 2>(BK, BN), array<int, 2>({1, BK}));
    auto tB_init = tensor((device half*)(X + (uint64_t)m0 * K), dextents<int32_t, 2>(BK, BM), array<int, 2>({1, K}));
    matmul2d<matmul2d_descriptor(
        BM, BN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB_init), decltype(tA0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const bool full_m = (m0 + BM <= M);
    const bool full_n = (n0 + BN <= N);

    if constexpr (DOUBLE_BUF) {
        d2_nax_load_tile_t<QKIND>(sa0, W, W_scale, rb, args.dtype, args.ws2, n0, N, K, 0, tiitg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int cur = 0;
        if (full_m) {
            for (int k0 = 0; k0 < K; k0 += BK) {
                auto tBv = tensor((device half*)(X + (uint64_t)m0 * K + k0),
                                  dextents<int32_t, 2>(BK, BM), array<int, 2>({1, K}));
                if (cur == 0) mm.run(tBv, tA0, cT);
                else          mm.run(tBv, tA1, cT);
                const int kn = k0 + BK;
                if (kn < K) {
                    d2_nax_load_tile_t<QKIND>(cur == 0 ? sa1 : sa0, W, W_scale, rb, args.dtype, args.ws2, n0, N, K, kn, tiitg);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    cur ^= 1;
                }
            }
        } else {
            for (int k0 = 0; k0 < K; k0 += BK) {
                auto tBv = tensor((device half*)(X + (uint64_t)m0 * K + k0),
                                  dextents<int32_t, 2>(BK, tm), array<int, 2>({1, K}));
                if (cur == 0) mm.run(tBv, tA0, cT);
                else          mm.run(tBv, tA1, cT);
                const int kn = k0 + BK;
                if (kn < K) {
                    d2_nax_load_tile_t<QKIND>(cur == 0 ? sa1 : sa0, W, W_scale, rb, args.dtype, args.ws2, n0, N, K, kn, tiitg);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    cur ^= 1;
                }
            }
        }
    } else if (full_m) {
        for (int k0 = 0; k0 < K; k0 += BK) {
            d2_nax_load_tile_t<QKIND>(sa0, W, W_scale, rb, args.dtype, args.ws2, n0, N, K, k0, tiitg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tBv = tensor((device half*)(X + (uint64_t)m0 * K + k0),
                              dextents<int32_t, 2>(BK, BM), array<int, 2>({1, K}));
            mm.run(tBv, tA0, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += BK) {
            d2_nax_load_tile_t<QKIND>(sa0, W, W_scale, rb, args.dtype, args.ws2, n0, N, K, k0, tiitg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tBv = tensor((device half*)(X + (uint64_t)m0 * K + k0),
                              dextents<int32_t, 2>(BK, tm), array<int, 2>({1, K}));
            mm.run(tBv, tA0, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if constexpr (RELU2) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = d2_relu2(cT[i]);
    }
    if constexpr (OUT_F16) {
        auto cH = mm.template get_destination_cooperative_tensor<decltype(tB_init), decltype(tA0), half>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cH[i] = (half)cT[i];
        if (full_m && full_n) {
            auto tD = tensor((device half*)Y_raw + (uint64_t)m0 * N + n0, dextents<int32_t, 2>(BN, BM), array<int, 2>({1, N}));
            cH.store(tD);
        } else {
            auto tD = tensor((device half*)Y_raw + (uint64_t)m0 * N + n0, dextents<int32_t, 2>(tn, tm), array<int, 2>({1, N}));
            cH.store(tD);
        }
    } else if (full_m && full_n) {
        auto tD = tensor((device float*)Y_raw + (uint64_t)m0 * N + n0, dextents<int32_t, 2>(BN, BM), array<int, 2>({1, N}));
        cT.store(tD);
    } else {
        auto tD = tensor((device float*)Y_raw + (uint64_t)m0 * N + n0, dextents<int32_t, 2>(tn, tm), array<int, 2>({1, N}));
        cT.store(tD);
    }
}

// Single-buffered 16 KiB TG staging BOTH sW[64*64] (8 KiB) AND sX[64*64] (8 KiB)
// Matches hw_ceiling.metal ceil_nax_gemm_f16_tg16 (26.33 TF on M5 Pro!).
// Dynamic threadgroup(0) size = 16384 B; Grid: (ceil(N/64), ceil(M/64), 1), TG: (128,1,1).
template <int QKIND, bool RELU2, bool OUT_F16>
static inline void d2_nax_gemm_tg16_impl(
    device const uint8_t* W, device const uint8_t* W_scale, device const half* X,
    device void* Y_raw, constant D2GemmArgs& args, threadgroup half* shmem,
    uint2 tgpig, ushort tiitg)
{
    constexpr int BM = 64, BN = 64, BK = 64;
    const int M = (int)args.M, N = (int)args.N, K = (int)args.K;
    const int n0 = (int)tgpig.x * BN, m0 = (int)tgpig.y * BM;
    if (m0 >= M || n0 >= N) return;
    const int tm = min(BM, M - m0), tn = min(BN, N - n0);
    const bool full_m = (m0 + BM <= M), full_n = (n0 + BN <= N);
    const uint64_t rb = d2_nax_row_bytes(QKIND, args.dtype, K);

    threadgroup half* sW = shmem;            // 8 KiB
    threadgroup half* sX = shmem + BN * BK;  // 8 KiB -> 16 KiB total
    auto tA = tensor(sW, dextents<int32_t, 2>(BK, BN));
    auto tB = tensor(sX, dextents<int32_t, 2>(BK, BM));
    matmul2d<matmul2d_descriptor(
        BM, BN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    // 128 threads load 64*64 halfs = 512 uint4 (4 uint4/thread) for sX
    for (int k0 = 0; k0 < K; k0 += BK) {
        d2_nax_load_tile_t<QKIND>(sW, W, W_scale, rb, args.dtype, args.ws2, n0, N, K, k0, tiitg);
        if (full_m) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const uint idx = (uint)tiitg + s * 128u;
                const uint r = idx >> 3;
                const uint c = (idx & 7u) * 8u;
                *((threadgroup uint4*)(sX + r * 64u + c)) =
                    *((device const uint4*)(X + (uint64_t)(m0 + (int)r) * K + k0 + (int)c));
            }
        } else {
            for (uint idx = tiitg; idx < 512u; idx += 128u) {
                const uint r = idx >> 3;
                const uint c = (idx & 7u) * 8u;
                if ((int)r < tm) {
                    *((threadgroup uint4*)(sX + r * 64u + c)) =
                        *((device const uint4*)(X + (uint64_t)(m0 + (int)r) * K + k0 + (int)c));
                } else {
                    *((threadgroup uint4*)(sX + r * 64u + c)) = uint4(0u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tB, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (RELU2) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = d2_relu2(cT[i]);
    }
    if constexpr (OUT_F16) {
        auto cH = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), half>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cH[i] = (half)cT[i];
        if (full_m && full_n) {
            auto tD = tensor((device half*)Y_raw + (uint64_t)m0 * N + n0, dextents<int32_t, 2>(BN, BM), array<int, 2>({1, N}));
            cH.store(tD);
        } else {
            auto tD = tensor((device half*)Y_raw + (uint64_t)m0 * N + n0, dextents<int32_t, 2>(tn, tm), array<int, 2>({1, N}));
            cH.store(tD);
        }
    } else if (full_m && full_n) {
        auto tD = tensor((device float*)Y_raw + (uint64_t)m0 * N + n0, dextents<int32_t, 2>(BN, BM), array<int, 2>({1, N}));
        cT.store(tD);
    } else {
        auto tD = tensor((device float*)Y_raw + (uint64_t)m0 * N + n0, dextents<int32_t, 2>(tn, tm), array<int, 2>({1, N}));
        cT.store(tD);
    }
}

#define DEF_NAX_TG16(NAME, QK, R2, F16O) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]], \
                 device void* Y [[buffer(2)]], constant D2GemmArgs& a [[buffer(3)]], \
                 threadgroup half* sa [[threadgroup(0)]], \
                 uint2 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]) { \
    d2_nax_gemm_tg16_impl<QK, R2, F16O>(W, nullptr, X, Y, a, sa, tgpig, tiitg); \
}

#define DEF_NAX_TG16_SC(NAME, QK, R2, F16O) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]], \
                 device void* Y [[buffer(2)]], constant D2GemmArgs& a [[buffer(3)]], \
                 device const uint8_t* W_scale [[buffer(4)]], \
                 threadgroup half* sa [[threadgroup(0)]], \
                 uint2 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]) { \
    d2_nax_gemm_tg16_impl<QK, R2, F16O>(W, W_scale, X, Y, a, sa, tgpig, tiitg); \
}

#define DEF_NAX(NAME, BM, QK, DB, R2, F16O) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]], \
                 device void* Y [[buffer(2)]], constant D2GemmArgs& a [[buffer(3)]], \
                 threadgroup half* sa [[threadgroup(0)]], \
                 uint2 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]) { \
    d2_nax_gemm_impl<BM, QK, DB, R2, F16O>(W, nullptr, X, Y, a, sa, tgpig, tiitg); \
}

#define DEF_NAX_SC(NAME, BM, QK, DB, R2, F16O) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]], \
                 device void* Y [[buffer(2)]], constant D2GemmArgs& a [[buffer(3)]], \
                 device const uint8_t* W_scale [[buffer(4)]], \
                 threadgroup half* sa [[threadgroup(0)]], \
                 uint2 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]) { \
    d2_nax_gemm_impl<BM, QK, DB, R2, F16O>(W, W_scale, X, Y, a, sa, tgpig, tiitg); \
}

// Generic dynamic dtype NAX
DEF_NAX(d2_nax_m32_f16x,           32, 0, true,  false, false)
DEF_NAX(d2_nax_m64_f16x,           64, 0, true,  false, false)
DEF_NAX(d2_nax_m32_relu2_f16out,   32, 0, true,  true,  true)
DEF_NAX(d2_nax_m64_relu2_f16out,   64, 0, true,  true,  true)

// Q4_0 / Q8_0 / BF16 (sb=8 KiB & db=16 KiB, BM=32/64/128)
DEF_NAX(d2_nax_q4_0_m32_sb,           32, 1, false, false, false)
DEF_NAX(d2_nax_q4_0_m32_db,           32, 1, true,  false, false)
DEF_NAX(d2_nax_q4_0_m32_relu2_f16_sb, 32, 1, false, true,  true)
DEF_NAX(d2_nax_q4_0_m32_relu2_f16,    32, 1, true,  true,  true)
DEF_NAX(d2_nax_q4_0_m64_sb,           64, 1, false, false, false)
DEF_NAX(d2_nax_q4_0_m64_db,           64, 1, true,  false, false)
DEF_NAX(d2_nax_q4_0_m64_relu2_f16_sb, 64, 1, false, true,  true)
DEF_NAX(d2_nax_q4_0_m64_relu2_f16,    64, 1, true,  true,  true)
DEF_NAX(d2_nax_q4_0_m128_sb,         128, 1, false, false, false)
DEF_NAX(d2_nax_q4_0_m128_db,         128, 1, true,  false, false)

DEF_NAX(d2_nax_q8_0_m32_sb,           32, 2, false, false, false)
DEF_NAX(d2_nax_q8_0_m32_db,           32, 2, true,  false, false)
DEF_NAX(d2_nax_q8_0_m32_relu2_f16_sb, 32, 2, false, true,  true)
DEF_NAX(d2_nax_q8_0_m32_relu2_f16,    32, 2, true,  true,  true)
DEF_NAX(d2_nax_q8_0_m64_sb,           64, 2, false, false, false)
DEF_NAX(d2_nax_q8_0_m64_db,           64, 2, true,  false, false)
DEF_NAX(d2_nax_q8_0_m64_relu2_f16_sb, 64, 2, false, true,  true)
DEF_NAX(d2_nax_q8_0_m64_relu2_f16,    64, 2, true,  true,  true)
DEF_NAX(d2_nax_q8_0_m128_sb,         128, 2, false, false, false)
DEF_NAX(d2_nax_q8_0_m128_db,         128, 2, true,  false, false)

DEF_NAX(d2_nax_bf16_m32_sb,           32, 3, false, false, false)
DEF_NAX(d2_nax_bf16_m32_db,           32, 3, true,  false, false)
DEF_NAX(d2_nax_bf16_m32_relu2_f16_sb, 32, 3, false, true,  true)
DEF_NAX(d2_nax_bf16_m32_relu2_f16,    32, 3, true,  true,  true)
DEF_NAX(d2_nax_bf16_m64_sb,           64, 3, false, false, false)
DEF_NAX(d2_nax_bf16_m64_db,           64, 3, true,  false, false)
DEF_NAX(d2_nax_bf16_m64_relu2_f16_sb, 64, 3, false, true,  true)
DEF_NAX(d2_nax_bf16_m64_relu2_f16,    64, 3, true,  true,  true)
DEF_NAX(d2_nax_bf16_m128_sb,         128, 3, false, false, false)
DEF_NAX(d2_nax_bf16_m128_db,         128, 3, true,  false, false)

// Q4_K / Q5_K / Q6_K / Q4_1 / F16
DEF_NAX(d2_nax_q4_K_m32_sb,           32, 4, false, false, false)
DEF_NAX(d2_nax_q4_K_m64_sb,           64, 4, false, false, false)
DEF_NAX(d2_nax_q4_K_m64_db,           64, 4, true,  false, false)
DEF_NAX(d2_nax_q4_K_m64_relu2_f16_sb, 64, 4, false, true,  true)
DEF_NAX(d2_nax_q4_K_m128_sb,         128, 4, false, false, false)

DEF_NAX(d2_nax_q5_K_m64_sb,           64, 5, false, false, false)
DEF_NAX(d2_nax_q5_K_m64_db,           64, 5, true,  false, false)

DEF_NAX(d2_nax_q6_K_m32_sb,           32, 6, false, false, false)
DEF_NAX(d2_nax_q6_K_m64_sb,           64, 6, false, false, false)
DEF_NAX(d2_nax_q6_K_m64_db,           64, 6, true,  false, false)
DEF_NAX(d2_nax_q6_K_m64_relu2_f16_sb, 64, 6, false, true,  true)
DEF_NAX(d2_nax_q6_K_m128_sb,         128, 6, false, false, false)

DEF_NAX(d2_nax_q4_1_m64_sb,           64, 7, false, false, false)
DEF_NAX(d2_nax_f16_m64_sb,            64, 8, false, false, false)

// Split-buffer W4A16_NVFP4 & MXFP8 (W_scale at buffer(4))
DEF_NAX_SC(d2_nax_nvfp4_m32_sb,           32,  9, false, false, false)
DEF_NAX_SC(d2_nax_nvfp4_m64_sb,           64,  9, false, false, false)
DEF_NAX_SC(d2_nax_nvfp4_m64_db,           64,  9, true,  false, false)
DEF_NAX_SC(d2_nax_nvfp4_m64_relu2_f16_sb, 64,  9, false, true,  true)
DEF_NAX_SC(d2_nax_nvfp4_m128_sb,         128,  9, false, false, false)

DEF_NAX_SC(d2_nax_mxfp8_m32_sb,           32, 10, false, false, false)
DEF_NAX_SC(d2_nax_mxfp8_m64_sb,           64, 10, false, false, false)
DEF_NAX_SC(d2_nax_mxfp8_m64_db,           64, 10, true,  false, false)
DEF_NAX_SC(d2_nax_mxfp8_m64_relu2_f16_sb, 64, 10, false, true,  true)
DEF_NAX_SC(d2_nax_mxfp8_m128_sb,         128, 10, false, false, false)

// Direct FP16 epilogue (no relu2) for residual/projection paths
DEF_NAX(d2_nax_q4_0_m64_out_f16_sb,     64, 1, false, false, true)
DEF_NAX(d2_nax_q8_0_m64_out_f16_sb,     64, 2, false, false, true)
DEF_NAX(d2_nax_bf16_m64_out_f16_sb,     64, 3, false, false, true)
DEF_NAX(d2_nax_q4_K_m64_out_f16_sb,     64, 4, false, false, true)
DEF_NAX(d2_nax_q6_K_m64_out_f16_sb,     64, 6, false, false, true)
DEF_NAX_SC(d2_nax_nvfp4_m64_out_f16_sb, 64, 9, false, false, true)
DEF_NAX_SC(d2_nax_mxfp8_m64_out_f16_sb, 64, 10, false, false, true)

// BM=128 (8 KiB sW only, 2x weight dequant reuse!) fused relu2/out_f16 epilogues
DEF_NAX(d2_nax_q4_0_m128_relu2_f16_sb,     128, 1, false, true,  true)
DEF_NAX(d2_nax_q4_0_m128_out_f16_sb,       128, 1, false, false, true)
DEF_NAX(d2_nax_q8_0_m128_relu2_f16_sb,     128, 2, false, true,  true)
DEF_NAX(d2_nax_q8_0_m128_out_f16_sb,       128, 2, false, false, true)
DEF_NAX(d2_nax_bf16_m128_relu2_f16_sb,     128, 3, false, true,  true)
DEF_NAX(d2_nax_bf16_m128_out_f16_sb,       128, 3, false, false, true)
DEF_NAX(d2_nax_q4_K_m128_relu2_f16_sb,     128, 4, false, true,  true)
DEF_NAX(d2_nax_q6_K_m128_relu2_f16_sb,     128, 6, false, true,  true)
DEF_NAX_SC(d2_nax_nvfp4_m128_relu2_f16_sb, 128, 9, false, true,  true)
DEF_NAX_SC(d2_nax_mxfp8_m128_relu2_f16_sb, 128, 10, false, true, true)

// Single-buffered 16 KiB TG (sW[64*64] + sX[64*64], static extents -> matches 26.33 TF ceiling!)
DEF_NAX_TG16(d2_nax_q4_0_m64_tg16,              1, false, false)
DEF_NAX_TG16(d2_nax_q4_0_m64_relu2_f16_tg16,    1, true,  true)
DEF_NAX_TG16(d2_nax_q4_0_m64_out_f16_tg16,      1, false, true)
DEF_NAX_TG16(d2_nax_q8_0_m64_tg16,              2, false, false)
DEF_NAX_TG16(d2_nax_q8_0_m64_relu2_f16_tg16,    2, true,  true)
DEF_NAX_TG16(d2_nax_q8_0_m64_out_f16_tg16,      2, false, true)
DEF_NAX_TG16(d2_nax_bf16_m64_tg16,              3, false, false)
DEF_NAX_TG16(d2_nax_bf16_m64_relu2_f16_tg16,    3, true,  true)
DEF_NAX_TG16(d2_nax_bf16_m64_out_f16_tg16,      3, false, true)
DEF_NAX_TG16(d2_nax_q4_K_m64_tg16,              4, false, false)
DEF_NAX_TG16(d2_nax_q4_K_m64_relu2_f16_tg16,    4, true,  true)
DEF_NAX_TG16(d2_nax_q6_K_m64_tg16,              6, false, false)
DEF_NAX_TG16(d2_nax_q6_K_m64_relu2_f16_tg16,    6, true,  true)
DEF_NAX_TG16_SC(d2_nax_nvfp4_m64_tg16,          9, false, false)
DEF_NAX_TG16_SC(d2_nax_nvfp4_m64_relu2_f16_tg16,9, true,  true)
DEF_NAX_TG16_SC(d2_nax_nvfp4_m64_out_f16_tg16,  9, false, true)
DEF_NAX_TG16_SC(d2_nax_mxfp8_m64_tg16,          10, false, false)
DEF_NAX_TG16_SC(d2_nax_mxfp8_m64_relu2_f16_tg16,10, true,  true)
DEF_NAX_TG16_SC(d2_nax_mxfp8_m64_out_f16_tg16,  10, false, true)

// ---------------------------------------------------------------------------
// Split-K 1-SG/tile NAX matmul2d for M=2..32 (BN=32, BK=64, NSG=4, static 16 KiB TG)
// Requires K % 256 == 0. Grid: (ceil(N/32), 1, 1), TG: (128, 1, 1).
// ---------------------------------------------------------------------------
template <int QKIND, int BMD, bool RELU2, bool OUT_F16>
static inline void d2_nax_sk_impl(
    device const uint8_t* W, device const uint8_t* W_scale, device const half* X,
    device void* Y_raw, constant D2GemmArgs& args, threadgroup half* shmem,
    uint tgid, uint sgitg, uint tiisg)
{
    constexpr int BN = 32, BK = 64, NSG = 4;
    const int M = (int)args.M, N = (int)args.N, K = (int)args.K;
    const int n0 = (int)tgid * BN;
    if (n0 >= N || M <= 0) return;
    const int tn = min(BN, N - n0);
    const int tm = min(BMD, M);
    const uint64_t rb = d2_nax_row_bytes(QKIND, args.dtype, K);

    threadgroup half* sa = shmem + (int)sgitg * BN * BK;
    auto tA = tensor(sa, dextents<int32_t, 2>(BK, BN), array<int, 2>({1, BK}));
    matmul2d<matmul2d_descriptor(
        BMD, BN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;
    auto tBi = tensor((device half*)X, dextents<int32_t, 2>(BK, tm), array<int, 2>({1, K}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tBi), decltype(tA), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint nb = (uint)K >> 8;
    const int pair = (int)sgitg;
    const int r0 = (int)tiisg >> 1, hq = (int)tiisg & 1, r1 = r0 + 16;

    const bool full_m = (M >= BMD);
    for (uint blk = 0u; blk < nb; ++blk) {
        const uint k0 = blk * 256u + (uint)pair * 64u + (uint)hq * 32u;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int row = (s == 0) ? r0 : r1;
            const int gn = n0 + row;
            threadgroup half* dst = sa + row * BK + hq * 32;
            if (gn < N) {
                device const uint8_t* rptr = W + (uint64_t)gn * rb;
                if constexpr (QKIND == 1) {
                    d2_dequant_q4_0_32(rptr + (uint64_t)(k0 >> 5) * 18ul, dst);
                } else if constexpr (QKIND == 2) {
                    d2_dequant_q8_0_32(rptr + (uint64_t)(k0 >> 5) * 34ul, dst);
                } else if constexpr (QKIND == 3) {
                    device const bfloat4* src = (device const bfloat4*)((device const bfloat*)rptr + k0);
                    threadgroup half4* d4 = (threadgroup half4*)dst;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) d4[i] = half4(float4(src[i]));
                } else if constexpr (QKIND == 4) {
                    threadgroup half4* d0 = (threadgroup half4*)(sa + row * BK + hq * 16);
                    d2_dequant_q4_K_32((device const d2_block_q4_K*)rptr + blk, pair, hq, d0, d0 + 8);
                } else if constexpr (QKIND == 5) {
                    threadgroup half4* d0 = (threadgroup half4*)(sa + row * BK + hq * 16);
                    d2_dequant_q5_K_32((device const d2_block_q5_K*)rptr + blk, pair, hq, d0, d0 + 8);
                } else if constexpr (QKIND == 6) {
                    d2_dequant_q6_K_32((device const d2_block_q6_K*)rptr + blk, pair * 2 + hq, dst);
                } else if constexpr (QKIND == 7) {
                    d2_dequant_q4_1_32(rptr + (uint64_t)(k0 >> 5) * 20ul, dst);
                } else if constexpr (QKIND == 8) {
                    device const half4* src = (device const half4*)((device const half*)rptr + k0);
                    threadgroup half4* d4 = (threadgroup half4*)dst;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) d4[i] = src[i];
                } else if constexpr (QKIND == 9) {
                    const uint k32 = k0 >> 5;
                    device const uint8_t* sptr = W_scale + (uint64_t)gn * (uint64_t)((uint)K >> 4);
                    d2_dequant_nvfp4_32(rptr + (uint64_t)k32 * 16ul, sptr + (uint64_t)k32 * 2ul, args.ws2, dst);
                } else {
                    const uint k32 = k0 >> 5;
                    device const uint8_t* sptr = W_scale + (uint64_t)gn * (uint64_t)((uint)K >> 5);
                    d2_dequant_mxfp8_32(rptr + (uint64_t)k32 * 32ul, sptr[k32], dst);
                }
            } else {
                threadgroup half4* dz = (threadgroup half4*)dst;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dz[i] = half4(0.0h);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (full_m) {
            auto tBv = tensor((device half*)(X + (int)blk * 256 + pair * 64),
                              dextents<int32_t, 2>(BK, BMD), array<int, 2>({1, K}));
            mm.run(tBv, tA, cT);
        } else {
            auto tBv = tensor((device half*)(X + (int)blk * 256 + pair * 64),
                              dextents<int32_t, 2>(BK, tm), array<int, 2>({1, K}));
            mm.run(tBv, tA, cT);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red = (threadgroup float*)shmem; // 4 * BMD * 32 * 4B <= 16 KiB for BMD <= 32
    auto tR = tensor(red + (int)sgitg * BMD * BN, dextents<int32_t, 2>(BN, BMD), array<int, 2>({1, BN}));
    cT.store(tR);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tid = (int)sgitg * 32 + (int)tiisg;
    for (int idx = tid; idx < BMD * BN; idx += NSG * 32) {
        const int r = idx / BN, c = idx % BN;
        if (r < tm && c < tn) {
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < NSG; ++s) sum += red[s * BMD * BN + idx];
            if constexpr (RELU2) sum = d2_relu2(sum);
            if constexpr (OUT_F16) ((device half*)Y_raw)[(uint64_t)r * N + n0 + c]  = (half)sum;
            else                   ((device float*)Y_raw)[(uint64_t)r * N + n0 + c] = sum;
        }
    }
}

#define DEF_NAX_SK(NAME, QK, BMD, R2, F16O) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]], \
                 device void* Y [[buffer(2)]], constant D2GemmArgs& a [[buffer(3)]], \
                 uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup half sh[4 * 32 * 64]; \
    d2_nax_sk_impl<QK, BMD, R2, F16O>(W, nullptr, X, Y, a, sh, tgid, sg, lane); \
}

#define DEF_NAX_SK_SC(NAME, QK, BMD, R2, F16O) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]], \
                 device void* Y [[buffer(2)]], constant D2GemmArgs& a [[buffer(3)]], \
                 device const uint8_t* W_scale [[buffer(4)]], \
                 uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup half sh[4 * 32 * 64]; \
    d2_nax_sk_impl<QK, BMD, R2, F16O>(W, W_scale, X, Y, a, sh, tgid, sg, lane); \
}

DEF_NAX_SK(d2_nax_sk_q4_0_m8,           1,  8, false, false)
DEF_NAX_SK(d2_nax_sk_q4_0_m8_relu2_f16, 1,  8, true,  true)
DEF_NAX_SK(d2_nax_sk_q4_0_m16,          1, 16, false, false)
DEF_NAX_SK(d2_nax_sk_q4_0_m16_relu2_f16,1, 16, true,  true)
DEF_NAX_SK(d2_nax_sk_q4_0_m32,          1, 32, false, false)
DEF_NAX_SK(d2_nax_sk_q4_0_m32_relu2_f16,1, 32, true,  true)

DEF_NAX_SK(d2_nax_sk_q8_0_m8,           2,  8, false, false)
DEF_NAX_SK(d2_nax_sk_q8_0_m8_relu2_f16, 2,  8, true,  true)
DEF_NAX_SK(d2_nax_sk_q8_0_m16,          2, 16, false, false)
DEF_NAX_SK(d2_nax_sk_q8_0_m16_relu2_f16,2, 16, true,  true)
DEF_NAX_SK(d2_nax_sk_q8_0_m32,          2, 32, false, false)
DEF_NAX_SK(d2_nax_sk_q8_0_m32_relu2_f16,2, 32, true,  true)

DEF_NAX_SK(d2_nax_sk_bf16_m8,           3,  8, false, false)
DEF_NAX_SK(d2_nax_sk_bf16_m8_relu2_f16, 3,  8, true,  true)
DEF_NAX_SK(d2_nax_sk_bf16_m16,          3, 16, false, false)
DEF_NAX_SK(d2_nax_sk_bf16_m16_relu2_f16,3, 16, true,  true)
DEF_NAX_SK(d2_nax_sk_bf16_m32,          3, 32, false, false)
DEF_NAX_SK(d2_nax_sk_bf16_m32_relu2_f16,3, 32, true,  true)

DEF_NAX_SK(d2_nax_sk_q4_K_m8,           4,  8, false, false)
DEF_NAX_SK(d2_nax_sk_q4_K_m8_relu2_f16, 4,  8, true,  true)
DEF_NAX_SK(d2_nax_sk_q4_K_m16,          4, 16, false, false)
DEF_NAX_SK(d2_nax_sk_q4_K_m16_relu2_f16,4, 16, true,  true)
DEF_NAX_SK(d2_nax_sk_q4_K_m32,          4, 32, false, false)
DEF_NAX_SK(d2_nax_sk_q4_K_m32_relu2_f16,4, 32, true,  true)

DEF_NAX_SK(d2_nax_sk_q6_K_m8,           6,  8, false, false)
DEF_NAX_SK(d2_nax_sk_q6_K_m8_relu2_f16, 6,  8, true,  true)
DEF_NAX_SK(d2_nax_sk_q6_K_m16,          6, 16, false, false)
DEF_NAX_SK(d2_nax_sk_q6_K_m16_relu2_f16,6, 16, true,  true)
DEF_NAX_SK(d2_nax_sk_q6_K_m32,          6, 32, false, false)
DEF_NAX_SK(d2_nax_sk_q6_K_m32_relu2_f16,6, 32, true,  true)

DEF_NAX_SK_SC(d2_nax_sk_nvfp4_m8,           9,  8, false, false)
DEF_NAX_SK_SC(d2_nax_sk_nvfp4_m8_relu2_f16, 9,  8, true,  true)
DEF_NAX_SK_SC(d2_nax_sk_nvfp4_m16,          9, 16, false, false)
DEF_NAX_SK_SC(d2_nax_sk_nvfp4_m16_relu2_f16,9, 16, true,  true)
DEF_NAX_SK_SC(d2_nax_sk_nvfp4_m32,          9, 32, false, false)
DEF_NAX_SK_SC(d2_nax_sk_nvfp4_m32_relu2_f16,9, 32, true,  true)

DEF_NAX_SK_SC(d2_nax_sk_mxfp8_m8,           10,  8, false, false)
DEF_NAX_SK_SC(d2_nax_sk_mxfp8_m8_relu2_f16, 10,  8, true,  true)
DEF_NAX_SK_SC(d2_nax_sk_mxfp8_m16,          10, 16, false, false)
DEF_NAX_SK_SC(d2_nax_sk_mxfp8_m16_relu2_f16,10, 16, true,  true)
DEF_NAX_SK_SC(d2_nax_sk_mxfp8_m32,          10, 32, false, false)
DEF_NAX_SK_SC(d2_nax_sk_mxfp8_m32_relu2_f16,10, 32, true,  true)

// Note: M=2..8 uses BMD=8 (_m8) safely with tm=min(8, M); M=4 also has optimized d2_gemv_*_m4.
// BMD=4 is intentionally omitted because Metal 4 matmul2d requires M >= 8 on Apple GPUs.

// ---------------------------------------------------------------------------
// Direct Multi-M NAX LM Head + Argmax Stage 1 (zero full-vocab DRAM write!)
// Grid: (n_blocks, ceil(M / BM), 1), TG: (128, 1, 1), TG mem: 16 KiB (reused for red[BM*64]).
// ---------------------------------------------------------------------------
template <int BM, int QKIND>
static inline void d2_nax_lm_argmax_s1_impl(
    device const uint8_t* W, device const uint8_t* W_scale, device const half* X,
    device float* blk_val, device int32_t* blk_idx, constant D2ArgmaxArgs& args,
    threadgroup half* shmem, uint2 tgpig, ushort tiitg)
{
    constexpr int BN = 64, BK = 64;
    const int M = (int)args.M, N = (int)args.V, K = (int)args.K;
    const int m0 = (int)tgpig.y * BM;
    if (m0 >= M) return;
    const int tm = min(BM, M - m0);
    const uint64_t rb = d2_nax_row_bytes(QKIND, args.dtype, K);

    threadgroup half*  sa0 = shmem;
    threadgroup float* red = (threadgroup float*)shmem; // BM*64*4B <= 16 KiB for BM <= 64
    auto tA0 = tensor(sa0, dextents<int32_t, 2>(BK, BN), array<int, 2>({1, BK}));
    matmul2d<matmul2d_descriptor(
        BM, BN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    constexpr int LPR = 128 / BM; // 8 for BM=16, 4 for BM=32
    const int r = (int)tiitg / LPR;
    const int lp = (int)tiitg % LPR;
    float   best_v = -INFINITY;
    int32_t best_i = 0;

    const int n_stride = (int)args.n_blocks * BN;
    for (int n0 = (int)tgpig.x * BN; n0 < N; n0 += n_stride) {
        const int tn = min(BN, N - n0);
        auto tBi = tensor((device half*)(X + (uint64_t)m0 * K), dextents<int32_t, 2>(BK, tm), array<int, 2>({1, K}));
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tBi), decltype(tA0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

        for (int k0 = 0; k0 < K; k0 += BK) {
            d2_nax_load_tile_t<QKIND>(sa0, W, W_scale, rb, args.dtype, args.ws2, n0, N, K, k0, tiitg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tBv = tensor((device half*)(X + (uint64_t)m0 * K + k0), dextents<int32_t, 2>(BK, tm), array<int, 2>({1, K}));
            mm.run(tBv, tA0, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto tR = tensor(red, dextents<int32_t, 2>(BN, BM), array<int, 2>({1, BN}));
        cT.store(tR);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r < tm) {
            for (int c = lp; c < tn; c += LPR) {
                const float v = red[r * BN + c];
                const int32_t idx = n0 + c;
                if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reduce across LPR consecutive lanes sharing row r
    #pragma unroll
    for (uint m = LPR >> 1; m > 0u; m >>= 1u) {
        const float pv = simd_shuffle_xor(best_v, m);
        const int32_t pi = simd_shuffle_xor(best_i, m);
        if (pv > best_v || (pv == best_v && pi < best_i)) { best_v = pv; best_i = pi; }
    }
    if (lp == 0 && r < tm) {
        blk_val[(uint64_t)(m0 + r) * args.n_blocks + tgpig.x] = best_v;
        blk_idx[(uint64_t)(m0 + r) * args.n_blocks + tgpig.x] = best_i;
    }
}

#define DEF_NAX_LM(NAME, BM, QK) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]], \
                 device float* bv [[buffer(2)]], device int32_t* bi [[buffer(3)]], \
                 constant D2ArgmaxArgs& a [[buffer(4)]], threadgroup half* sh [[threadgroup(0)]], \
                 uint2 tg [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]) { \
    d2_nax_lm_argmax_s1_impl<BM, QK>(W, nullptr, X, bv, bi, a, sh, tg, tiitg); \
}

#define DEF_NAX_LM_SC(NAME, BM, QK) \
kernel void NAME(device const uint8_t* W [[buffer(0)]], device const half* X [[buffer(1)]], \
                 device float* bv [[buffer(2)]], device int32_t* bi [[buffer(3)]], \
                 constant D2ArgmaxArgs& a [[buffer(4)]], device const uint8_t* W_scale [[buffer(5)]], \
                 threadgroup half* sh [[threadgroup(0)]], \
                 uint2 tg [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]) { \
    d2_nax_lm_argmax_s1_impl<BM, QK>(W, W_scale, X, bv, bi, a, sh, tg, tiitg); \
}

DEF_NAX_LM(d2_nax_lm_q4_0_m32_s1, 32, 1)
DEF_NAX_LM(d2_nax_lm_q8_0_m32_s1, 32, 2)
DEF_NAX_LM(d2_nax_lm_bf16_m32_s1, 32, 3)
DEF_NAX_LM(d2_nax_lm_q4_K_m32_s1, 32, 4)
DEF_NAX_LM(d2_nax_lm_q6_K_m32_s1, 32, 6)
DEF_NAX_LM_SC(d2_nax_lm_nvfp4_m32_s1, 32, 9)
DEF_NAX_LM_SC(d2_nax_lm_mxfp8_m32_s1, 32, 10)

#endif // D2_HAS_NAX
