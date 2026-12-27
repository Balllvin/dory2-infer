// AMD Radeon Pro VII (gfx906 / Vega 20, wavefront64) Zero-Point-Folded W4A8
// Wide-GEMV (`*_breit_gfx906`, M=1..8) and XOR-Swizzled Tiled GEMM (M>=16).
//
// Architecture Highlights:
//   - Formats:
//       * Primary W4A8 g=128 (4.25 bpw): planar uint32 nibbles [0..15] + FP32 scale / 128
//       * Secondary Q4_0 g=32 (4.50 bpw): planar uint32 nibbles [0..15] + FP16 scale / 32
//   - Zero-Point-Folded INT8 Dot4 (52.4 TOPS `v_dot4_i32_i8`):
//       Unsigned nibbles u_k in [0, 15] fit directly in signed int8 [0, 15] subset [-128, 127].
//       With SGPR constant `mask_0f = 0x0F0F0F0Fu`:
//         w_lo = w_u32 & mask_0f;          // k0..k3 in [0, 15]
//         w_hi = (w_u32 >> 4) & mask_0f;   // k4..k7 in [0, 15]
//       ZERO `-8` subtraction inside the K loop! Exact group epilogue:
//         out_f32[m] = fmaf(d_w * d_a[m], float(acc_i32[m]) - 8.0f * a_sum_i32[m], out_f32[m]);
//   - Wide-GEMV `*_breit_gfx906` (M=1..8):
//       Stages quantized activations + a_sum_i32 + d_a for all M tokens once in LDS,
//       reads planar uint4 weights once (`__builtin_nontemporal_load` on B=1),
//       unpacks once into VGPRs, and loops across all M tokens.
//   - Tiled GEMM (M>=16):
//       4 wavefront64s (256 threads, 2x2 wave grid), packed 4-bit B in LDS,
//       zero-padding 16-byte XOR swizzling `(c ^ (r & 7)) * 16 B` (NEVER +16 B padding):
//         * Prefill tile: BM=128, BN=128, BK=32 (13.0 KiB LDS)
//         * Verify  tile: BM=64,  BN=128, BK=64 (17.0 KiB LDS -> 3 WGs/CU = 12 waves/CU)
//
// Precision-strict: compiled with -fno-fast-math, ZERO rocBLAS / Tensile dependencies.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "dory_gfx906_abi.h"

namespace dory_gfx906 {

namespace {

constexpr uint32_t kMask0F       = DORY2_W4A8_MASK_0F;  // 0x0F0F0F0Fu (SGPR constant)
constexpr int      kWaveSize     = DORY_GFX906_WAVEFRONT_SIZE;

__device__ __forceinline__ int32_t gfx906_sdot4(int32_t a, int32_t b, int32_t acc) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
  return __builtin_amdgcn_sdot4(a, b, acc, false);
#else
  int32_t s = acc;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int8_t ai = static_cast<int8_t>((a >> (8 * i)) & 0xFF);
    const int8_t bi = static_cast<int8_t>((b >> (8 * i)) & 0xFF);
    s += static_cast<int32_t>(ai) * static_cast<int32_t>(bi);
  }
  return s;
#endif
}

template <bool NON_TEMPORAL>
__device__ __forceinline__ uint4 load_uint4_planar(const uint4* ptr) {
  if constexpr (NON_TEMPORAL) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ptr);
    uint4 out;
    out.x = __builtin_nontemporal_load(p32 + 0);
    out.y = __builtin_nontemporal_load(p32 + 1);
    out.z = __builtin_nontemporal_load(p32 + 2);
    out.w = __builtin_nontemporal_load(p32 + 3);
    return out;
#else
    return *ptr;
#endif
  } else {
    return *ptr;
  }
}

template <bool IS_Q4_0>
__device__ __forceinline__ float load_w_scale(const void* scales, size_t idx) {
  if constexpr (IS_Q4_0) {
    return __half2float(static_cast<const __half*>(scales)[idx]);
  } else {
    return static_cast<const float*>(scales)[idx];
  }
}

__device__ __forceinline__ float wave64_max_f32(float v) {
  v = fmaxf(v, __shfl_xor(v, 32, 64));
  v = fmaxf(v, __shfl_xor(v, 16, 64));
  v = fmaxf(v, __shfl_xor(v, 8, 64));
  v = fmaxf(v, __shfl_xor(v, 4, 64));
  v = fmaxf(v, __shfl_xor(v, 2, 64));
  v = fmaxf(v, __shfl_xor(v, 1, 64));
  return v;
}

__device__ __forceinline__ int32_t subwave16_sum_i32(int32_t v) {
  v += __shfl_xor(v, 8, 16);
  v += __shfl_xor(v, 4, 16);
  v += __shfl_xor(v, 2, 16);
  v += __shfl_xor(v, 1, 16);
  return v;
}

__device__ __forceinline__ int32_t subwave4_sum_i32(int32_t v) {
  v += __shfl_xor(v, 2, 4);
  v += __shfl_xor(v, 1, 4);
  return v;
}

__device__ __forceinline__ float subwave4_sum_f32(float v) {
  v += __shfl_xor(v, 2, 4);
  v += __shfl_xor(v, 1, 4);
  return v;
}

// Zero-padding 16-byte XOR-swizzled LDS chunk index for an 8-chunk (128 B = 32-bank) stride.
__device__ __forceinline__ uint32_t xor_swizzle_chunk_idx(uint32_t row, uint32_t chunk_col) {
  const uint32_t r8 = row & 7u;
  return (row * 8u) + (chunk_col ^ r8);
}

// Zero-padding 16-byte XOR-swizzled LDS byte offset `(c ^ (r & 7)) * 16 B` within a row of `chunks_per_row`.
__device__ __forceinline__ uint32_t xor_swizzle_byte_addr(
    uint32_t row, uint32_t chunk_col, uint32_t chunks_per_row) {
  // Pack into 128-byte (8-chunk) bank-aligned virtual rows so every 8 consecutive chunks
  // span all 32 LDS banks with ZERO padding bytes.
  const uint32_t linear_chunk = row * chunks_per_row + chunk_col;
  const uint32_t vr = linear_chunk >> 3;
  const uint32_t vc = linear_chunk & 7u;
  return ((vr << 3) + (vc ^ (vr & 7u))) << 4;
}

}  // namespace

// ============================================================================
// Activation Quantizer: FP16 -> Symmetric INT8 + Per-Group Scale + Exact a_sum_i32
//   Grid: (num_groups, M), Block: 64 threads (1 wavefront64 per (m, group))
// ============================================================================
template <int GROUP_SIZE>
__global__ void __launch_bounds__(64, 8) w4a8_quantize_act_gfx906_kernel(
    const __half* __restrict__ x_f16,
    int8_t* __restrict__       a_i8,
    float* __restrict__        d_a_f32,
    int32_t* __restrict__      a_sum_i32,
    int32_t                    k_in) {
  const int g    = static_cast<int>(blockIdx.x);
  const int m    = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int k0   = g * GROUP_SIZE;

  constexpr int kElemsPerLane = (GROUP_SIZE + 63) / 64;
  float vals[kElemsPerLane];
  float local_max = 0.0f;

  #pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    const int idx = lane + i * 64;
    if (idx < GROUP_SIZE && (k0 + idx) < k_in) {
      const float v = __half2float(x_f16[static_cast<size_t>(m) * k_in + k0 + idx]);
      vals[i] = v;
      local_max = fmaxf(local_max, fabsf(v));
    } else {
      vals[i] = 0.0f;
    }
  }

  const float max_abs = wave64_max_f32(local_max);
  const float scale   = (max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f;
  const float inv_s   = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;

  int32_t local_sum = 0;
  #pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    const int idx = lane + i * 64;
    if (idx < GROUP_SIZE && (k0 + idx) < k_in) {
      int q = static_cast<int>(rintf(vals[i] * inv_s));
      q = (q > 127) ? 127 : ((q < -127) ? -127 : q);
      a_i8[static_cast<size_t>(m) * k_in + k0 + idx] = static_cast<int8_t>(q);
      local_sum += q;
    }
  }

  // Exact full-wavefront64 integer reduction for zero-point folding.
  int32_t sum = local_sum;
  sum += __shfl_xor(sum, 32, 64);
  sum += __shfl_xor(sum, 16, 64);
  sum += __shfl_xor(sum, 8, 64);
  sum += __shfl_xor(sum, 4, 64);
  sum += __shfl_xor(sum, 2, 64);
  sum += __shfl_xor(sum, 1, 64);

  if (lane == 0) {
    const int num_groups = k_in / GROUP_SIZE;
    d_a_f32[static_cast<size_t>(m) * num_groups + g]   = scale;
    a_sum_i32[static_cast<size_t>(m) * num_groups + g] = sum;
  }
}

// ============================================================================
// Wide-GEMV `w4a8_breit_gfx906_kernel<M_BATCH, IS_Q4_0>` (M = 1..8)
//   - 4 wavefront64s (256 threads) per WG; each WG computes 64 output rows N.
//   - Within each wave: 16 output rows x 4 K-lanes = 64 lanes.
//     Each K-lane reads 1 x 16-byte planar `uint4` (32 4-bit weights = 1 Q4_0 group,
//     or 1/4 of a g=128 group), using `__builtin_nontemporal_load` when M_BATCH == 1.
//   - Stages the quantized activation block + d_a + a_sum_i32 for all M columns
//     ONCE in LDS per 128-K tile, unpacks weights ONCE into VGPRs (`w_lo`, `w_hi`),
//     and loops across all M columns with zero `-8` inside the K loop!
// ============================================================================
template <int M_BATCH, bool IS_Q4_0>
__global__ void __launch_bounds__(256, 4) w4a8_breit_gfx906_kernel(
    const int8_t* __restrict__   a_i8,
    const float* __restrict__    d_a_f32,
    const int32_t* __restrict__  a_sum_i32,
    const uint32_t* __restrict__ w_q4,
    const void* __restrict__     w_scales,
    __half* __restrict__         out_f16,
    int32_t                      n_out,
    int32_t                      k_in) {
  constexpr int kGroupSize    = IS_Q4_0 ? DORY2_W4A8_Q4_0_GROUP : DORY2_W4A8_G128_GROUP;
  constexpr int kTileK        = 128;                        // 4 K-lanes x 32 weights/lane
  constexpr int kGroupsPerBlk = kTileK / kGroupSize;        // 1 (g=128) or 4 (Q4_0 g=32)
  constexpr int kRowsPerWG    = 64;                         // 4 waves x 16 rows/wave
  constexpr bool kNonTemporal = (M_BATCH == 1);

  const int tid    = static_cast<int>(threadIdx.x);
  const int wid    = tid >> 6;          // 0..3
  const int lane   = tid & 63;          // 0..63
  const int n_sub  = lane >> 2;         // 0..15 (16 output rows per wave)
  const int k_lane = lane & 3;          // 0..3  (4 K-lanes x 32 weights = 128)
  const int n_row  = static_cast<int>(blockIdx.x) * kRowsPerWG + wid * 16 + n_sub;

  // Stage quantized activation block for ALL M_BATCH columns once in LDS.
  // 8 x 128 B = 1,024 B + scales/sums <= 1.25 KiB LDS.
  __shared__ int32_t s_a_i32[M_BATCH][kTileK / 4];          // 32 int32 quads per M
  __shared__ float   s_da[M_BATCH][kGroupsPerBlk];
  __shared__ float   s_asum8[M_BATCH][kGroupsPerBlk];

  float out_f32[M_BATCH];
  #pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    out_f32[m] = 0.0f;
  }

  const uint32_t mask_0f = kMask0F;  // SGPR constant 0x0F0F0F0F
  const int k_u32_stride = k_in >> 3;
  const int num_groups   = k_in / kGroupSize;

  for (int k_base = 0; k_base < k_in; k_base += kTileK) {
    // 1. Cooperative LDS stage of quantized activation quads for all M_BATCH tokens.
    constexpr int kTotalQuads = M_BATCH * (kTileK / 4);
    for (int idx = tid; idx < kTotalQuads; idx += 256) {
      const int m = idx >> 5;
      const int q = idx & 31;
      const int32_t* a_row_i32 = reinterpret_cast<const int32_t*>(a_i8 + static_cast<size_t>(m) * k_in + k_base);
      s_a_i32[m][q] = a_row_i32[q];
    }
    const int g_base = k_base / kGroupSize;
    if (tid < M_BATCH * kGroupsPerBlk) {
      const int m  = tid / kGroupsPerBlk;
      const int gr = tid % kGroupsPerBlk;
      const size_t g_idx = static_cast<size_t>(m) * num_groups + g_base + gr;
      s_da[m][gr]    = d_a_f32[g_idx];
      s_asum8[m][gr] = 8.0f * static_cast<float>(a_sum_i32[g_idx]);
    }
    __syncthreads();

    if (n_row < n_out) {
      // 2. Load 16 bytes (32 packed 4-bit weights = 4 uint32 words) ONCE via planar uint4.
      const uint4* w_ptr = reinterpret_cast<const uint4*>(
          w_q4 + static_cast<size_t>(n_row) * k_u32_stride + (k_base >> 3) + k_lane * 4);
      const uint4 w4 = load_uint4_planar<kNonTemporal>(w_ptr);

      // 3. Unpack ONCE into VGPRs — ZERO `-8` subtraction inside the K loop!
      const int32_t w_lo0 = static_cast<int32_t>(w4.x & mask_0f);
      const int32_t w_hi0 = static_cast<int32_t>((w4.x >> 4) & mask_0f);
      const int32_t w_lo1 = static_cast<int32_t>(w4.y & mask_0f);
      const int32_t w_hi1 = static_cast<int32_t>((w4.y >> 4) & mask_0f);
      const int32_t w_lo2 = static_cast<int32_t>(w4.z & mask_0f);
      const int32_t w_hi2 = static_cast<int32_t>((w4.z >> 4) & mask_0f);
      const int32_t w_lo3 = static_cast<int32_t>(w4.w & mask_0f);
      const int32_t w_hi3 = static_cast<int32_t>((w4.w >> 4) & mask_0f);

      const int q_base = k_lane * 8;
      if constexpr (IS_Q4_0) {
        // Each k_lane owns 1 complete Q4_0 (g=32) group!
        const float d_w = load_w_scale<true>(
            w_scales, static_cast<size_t>(n_row) * num_groups + g_base + k_lane);
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          int32_t acc = 0;
          acc = gfx906_sdot4(s_a_i32[m][q_base + 0], w_lo0, acc);
          acc = gfx906_sdot4(s_a_i32[m][q_base + 1], w_hi0, acc);
          acc = gfx906_sdot4(s_a_i32[m][q_base + 2], w_lo1, acc);
          acc = gfx906_sdot4(s_a_i32[m][q_base + 3], w_hi1, acc);
          acc = gfx906_sdot4(s_a_i32[m][q_base + 4], w_lo2, acc);
          acc = gfx906_sdot4(s_a_i32[m][q_base + 5], w_hi2, acc);
          acc = gfx906_sdot4(s_a_i32[m][q_base + 6], w_lo3, acc);
          acc = gfx906_sdot4(s_a_i32[m][q_base + 7], w_hi3, acc);
          out_f32[m] = fmaf(d_w * s_da[m][k_lane],
                            static_cast<float>(acc) - s_asum8[m][k_lane],
                            out_f32[m]);
        }
      } else {
        // All 4 k_lanes cooperate on 1 W4A8 (g=128) group -> reduce int32 across 4 lanes first.
        const float d_w = load_w_scale<false>(
            w_scales, static_cast<size_t>(n_row) * num_groups + g_base);
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          int32_t acc = 0;
          acc = gfx906_sdot4(s_a_i32[m][q_base + 0], w_lo0, acc);
          acc = gfx906_sdot4(s_a_i32[m][q_base + 1], w_hi0, acc);
          acc = gfx906_sdot4(s_a_i32[m][q_base + 2], w_lo1, acc);
          acc = gfx906_sdot4(s_a_i32[m][q_base + 3], w_hi1, acc);
          acc = gfx906_sdot4(s_a_i32[m][q_base + 4], w_lo2, acc);
          acc = gfx906_sdot4(s_a_i32[m][q_base + 5], w_hi2, acc);
          acc = gfx906_sdot4(s_a_i32[m][q_base + 6], w_lo3, acc);
          acc = gfx906_sdot4(s_a_i32[m][q_base + 7], w_hi3, acc);
          const int32_t g_acc = subwave4_sum_i32(acc);
          if (k_lane == 0) {
            out_f32[m] = fmaf(d_w * s_da[m][0],
                              static_cast<float>(g_acc) - s_asum8[m][0],
                              out_f32[m]);
          }
        }
      }
    }
    __syncthreads();
  }

  // Finalize across the 4 k_lanes (needed for Q4_0; lane 0 already holds total for g=128).
  if (n_row < n_out) {
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
      float total = out_f32[m];
      if constexpr (IS_Q4_0) {
        total = subwave4_sum_f32(total);
      }
      if (k_lane == 0) {
        out_f16[static_cast<size_t>(m) * n_out + n_row] = __float2half_rn(total);
      }
    }
  }
}

// ============================================================================
// Tiled W4A8 GEMM (`M >= 16`): 4 Wavefront64s (256 threads, 2x2 wave grid)
//   - Packed 4-bit B in LDS (never expanded in LDS!).
//   - Zero-padding 16-byte XOR swizzling `(c ^ (r & 7)) * 16 B` (NEVER +16 B!).
//   - Prefill config: BM=128, BN=128, BK=32 -> 13.0 KiB LDS (2 WGs/CU)
//   - Verify  config: BM=64,  BN=128, BK=64 -> 17.0 KiB LDS (3 WGs/CU = 12 waves/CU)
//   - Zero-point fold applied at each quantization group boundary (`g=128` or `g=32`).
// ============================================================================
template <int BM, int BN, int BK, int MIN_WGS_PER_CU, bool IS_Q4_0>
__global__ void __launch_bounds__(256, MIN_WGS_PER_CU) w4a8_tiled_gemm_gfx906_kernel(
    const int8_t* __restrict__   a_i8,
    const float* __restrict__    d_a_f32,
    const int32_t* __restrict__  a_sum_i32,
    const uint32_t* __restrict__ w_q4,
    const void* __restrict__     w_scales,
    __half* __restrict__         out_f16,
    int32_t                      m_tokens,
    int32_t                      n_out,
    int32_t                      k_in) {
  constexpr int kGroupSize    = IS_Q4_0 ? DORY2_W4A8_Q4_0_GROUP : DORY2_W4A8_G128_GROUP;
  constexpr int kAChunksPerRow = BK / 16;             // 2 (BK=32) or 4 (BK=64)
  constexpr int kBChunksPerRow = (BK / 2) / 16;       // 1 (BK=32) or 2 (BK=64)
  constexpr int kATileBytes   = BM * BK;              // 4096 B (both configs)
  constexpr int kBTileBytes   = BN * (BK / 2);        // 2048 B (prefill) or 4096 B (verify)
  constexpr int kWaveM        = BM / 2;               // 64 (prefill) or 32 (verify)
  constexpr int kWaveN        = BN / 2;               // 64
  // 2x2 wave grid; within each 64-lane wave: 8 M-lanes x 8 N-lanes = 64 lanes.
  constexpr int kTM           = kWaveM / 8;           // 8 (prefill) or 4 (verify)
  constexpr int kTN           = kWaveN / 8;           // 8

  static_assert(BM == 128 || BM == 64, "BM must be 128 (prefill) or 64 (verify)");
  static_assert(BN == 128, "BN must be 128");
  static_assert(BK == 32 || BK == 64, "BK must be 32 (prefill) or 64 (verify)");
  static_assert((2 * kATileBytes + 2 * kBTileBytes + 1024) ==
                    ((BM == 128) ? DORY2_W4A8_PREFILL_LDS_BYTES : DORY2_W4A8_VERIFY_LDS_BYTES),
                "Exact LDS budget must match 13.0 KiB (prefill) or 17.0 KiB (verify)");

  // Exact double-buffered XOR-swizzled LDS layout (zero +16 B row padding!):
  //   Prefill: 2*4 KiB + 2*2 KiB + 1 KiB = 13.0 KiB
  //   Verify : 2*4 KiB + 2*4 KiB + 1 KiB = 17.0 KiB
  alignas(16) __shared__ uint8_t s_a_buf[2][kATileBytes];
  alignas(16) __shared__ uint8_t s_b_buf[2][kBTileBytes];
  __shared__ float   s_da_meta[128];                  // 512 B
  __shared__ float   s_dw_meta[128];                  // 512 B

  const int tid    = static_cast<int>(threadIdx.x);
  const int wid    = tid >> 6;                        // 0..3 (2x2 wave grid)
  const int lane   = tid & 63;
  const int wave_m = wid >> 1;                        // 0..1
  const int wave_n = wid & 1;                         // 0..1
  const int lm     = lane >> 3;                       // 0..7
  const int ln     = lane & 7;                        // 0..7

  const int bm0    = static_cast<int>(blockIdx.y) * BM;
  const int bn0    = static_cast<int>(blockIdx.x) * BN;
  const int tm0    = wave_m * kWaveM + lm * kTM;
  const int tn0    = wave_n * kWaveN + ln * kTN;

  float   out_f32[kTM][kTN];
  int32_t grp_i32[kTM][kTN];
  #pragma unroll
  for (int i = 0; i < kTM; ++i) {
    #pragma unroll
    for (int j = 0; j < kTN; ++j) {
      out_f32[i][j] = 0.0f;
      grp_i32[i][j] = 0;
    }
  }

  const uint32_t mask_0f = kMask0F;
  const int num_groups   = k_in / kGroupSize;
  const int k_u32_stride = k_in >> 3;

  auto load_tile_to_lds = [&](int buf_idx, int k_base) {
    // Load A [BM, BK] as 16-byte uint4 chunks into zero-padding XOR-swizzled LDS.
    constexpr int kTotalAChunks = kATileBytes / 16;
    for (int idx = tid; idx < kTotalAChunks; idx += 256) {
      const int r = idx / kAChunksPerRow;
      const int c = idx % kAChunksPerRow;
      const int gm = bm0 + r;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gm < m_tokens) {
        v = *reinterpret_cast<const uint4*>(
            a_i8 + static_cast<size_t>(gm) * k_in + k_base + c * 16);
      }
      const uint32_t swz_off = xor_swizzle_byte_addr(
          static_cast<uint32_t>(r), static_cast<uint32_t>(c), kAChunksPerRow);
      *reinterpret_cast<uint4*>(s_a_buf[buf_idx] + swz_off) = v;
    }

    // Load packed 4-bit B [BN, BK/2] as 16-byte uint4 chunks into zero-padding XOR-swizzled LDS.
    constexpr int kTotalBChunks = kBTileBytes / 16;
    for (int idx = tid; idx < kTotalBChunks; idx += 256) {
      const int r = idx / kBChunksPerRow;
      const int c = idx % kBChunksPerRow;
      const int gn = bn0 + r;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gn < n_out) {
        v = *reinterpret_cast<const uint4*>(
            w_q4 + static_cast<size_t>(gn) * k_u32_stride + (k_base >> 3) + c * 4);
      }
      const uint32_t swz_off = xor_swizzle_byte_addr(
          static_cast<uint32_t>(r), static_cast<uint32_t>(c), kBChunksPerRow);
      *reinterpret_cast<uint4*>(s_b_buf[buf_idx] + swz_off) = v;
    }
  };

  // Prefetch tile 0 into LDS buffer 0.
  int cur_buf = 0;
  load_tile_to_lds(0, 0);
  __syncthreads();

  const int num_k_tiles = k_in / BK;
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int k_base = kt * BK;
    const int next_buf = cur_buf ^ 1;
    if (kt + 1 < num_k_tiles) {
      load_tile_to_lds(next_buf, k_base + BK);
    }

    // Process BK in steps of 32 (matching both Q4_0 g=32 and g=128 sub-steps).
    constexpr int kSubSteps = BK / 32;
    #pragma unroll
    for (int sub = 0; sub < kSubSteps; ++sub) {
      const int k_sub = k_base + sub * 32;

      // Read packed 4-bit B chunks (1 uint4 = 32 weights per N row) and unpack ONCE!
      int32_t b_lo[kTN][4];
      int32_t b_hi[kTN][4];
      #pragma unroll
      for (int j = 0; j < kTN; ++j) {
        const uint32_t swz_b = xor_swizzle_byte_addr(
            static_cast<uint32_t>(tn0 + j), static_cast<uint32_t>(sub), kBChunksPerRow);
        const uint4 w4 = *reinterpret_cast<const uint4*>(s_b_buf[cur_buf] + swz_b);
        b_lo[j][0] = static_cast<int32_t>(w4.x & mask_0f);
        b_hi[j][0] = static_cast<int32_t>((w4.x >> 4) & mask_0f);
        b_lo[j][1] = static_cast<int32_t>(w4.y & mask_0f);
        b_hi[j][1] = static_cast<int32_t>((w4.y >> 4) & mask_0f);
        b_lo[j][2] = static_cast<int32_t>(w4.z & mask_0f);
        b_hi[j][2] = static_cast<int32_t>((w4.z >> 4) & mask_0f);
        b_lo[j][3] = static_cast<int32_t>(w4.w & mask_0f);
        b_hi[j][3] = static_cast<int32_t>((w4.w >> 4) & mask_0f);
      }

      // Compute kTM x kTN outer-product tile via native `v_dot4_i32_i8` (ZERO `-8` in K loop!).
      #pragma unroll
      for (int i = 0; i < kTM; ++i) {
        const uint32_t swz_a0 = xor_swizzle_byte_addr(
            static_cast<uint32_t>(tm0 + i), static_cast<uint32_t>(sub * 2 + 0), kAChunksPerRow);
        const uint32_t swz_a1 = xor_swizzle_byte_addr(
            static_cast<uint32_t>(tm0 + i), static_cast<uint32_t>(sub * 2 + 1), kAChunksPerRow);
        const uint4 a0 = *reinterpret_cast<const uint4*>(s_a_buf[cur_buf] + swz_a0);
        const uint4 a1 = *reinterpret_cast<const uint4*>(s_a_buf[cur_buf] + swz_a1);

        const int32_t aq0 = static_cast<int32_t>(a0.x);
        const int32_t aq1 = static_cast<int32_t>(a0.y);
        const int32_t aq2 = static_cast<int32_t>(a0.z);
        const int32_t aq3 = static_cast<int32_t>(a0.w);
        const int32_t aq4 = static_cast<int32_t>(a1.x);
        const int32_t aq5 = static_cast<int32_t>(a1.y);
        const int32_t aq6 = static_cast<int32_t>(a1.z);
        const int32_t aq7 = static_cast<int32_t>(a1.w);

        #pragma unroll
        for (int j = 0; j < kTN; ++j) {
          int32_t acc = grp_i32[i][j];
          acc = gfx906_sdot4(aq0, b_lo[j][0], acc);
          acc = gfx906_sdot4(aq1, b_hi[j][0], acc);
          acc = gfx906_sdot4(aq2, b_lo[j][1], acc);
          acc = gfx906_sdot4(aq3, b_hi[j][1], acc);
          acc = gfx906_sdot4(aq4, b_lo[j][2], acc);
          acc = gfx906_sdot4(aq5, b_hi[j][2], acc);
          acc = gfx906_sdot4(aq6, b_lo[j][3], acc);
          acc = gfx906_sdot4(aq7, b_hi[j][3], acc);
          grp_i32[i][j] = acc;
        }
      }

      // Flush zero-point-folded epilogue at exact quantization group boundary.
      const bool end_of_group = (((k_sub + 32) & (kGroupSize - 1)) == 0);
      if (end_of_group) {
        const int g_idx = k_sub / kGroupSize;
        if (tid < BM) {
          const int gm = bm0 + tid;
          s_da_meta[tid] = (gm < m_tokens) ? d_a_f32[static_cast<size_t>(gm) * num_groups + g_idx] : 0.0f;
        }
        if (tid >= 128 && (tid - 128) < BN) {
          const int r = tid - 128;
          const int gn = bn0 + r;
          s_dw_meta[r] = (gn < n_out) ? load_w_scale<IS_Q4_0>(w_scales, static_cast<size_t>(gn) * num_groups + g_idx) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < kTM; ++i) {
          const int gm = bm0 + tm0 + i;
          const float da = s_da_meta[tm0 + i];
          const float a_sum_f = (gm < m_tokens)
                                    ? static_cast<float>(a_sum_i32[static_cast<size_t>(gm) * num_groups + g_idx])
                                    : 0.0f;
          const float zp_term = 8.0f * a_sum_f;
          #pragma unroll
          for (int j = 0; j < kTN; ++j) {
            const float dw = s_dw_meta[tn0 + j];
            out_f32[i][j] = fmaf(dw * da, static_cast<float>(grp_i32[i][j]) - zp_term, out_f32[i][j]);
            grp_i32[i][j] = 0;
          }
        }
        __syncthreads();
      }
    }

    cur_buf = next_buf;
    __syncthreads();
  }

  // Write FP16 output tile.
  #pragma unroll
  for (int i = 0; i < kTM; ++i) {
    const int gm = bm0 + tm0 + i;
    if (gm < m_tokens) {
      #pragma unroll
      for (int j = 0; j < kTN; ++j) {
        const int gn = bn0 + tn0 + j;
        if (gn < n_out) {
          out_f16[static_cast<size_t>(gm) * n_out + gn] = __float2half_rn(out_f32[i][j]);
        }
      }
    }
  }
}

}  // namespace dory_gfx906

// ============================================================================
// C ABI Entry Points
// ============================================================================
extern "C" {

int32_t dory_gfx906_w4a8_quantize_act(
    const void* x_f16,
    int8_t*     a_i8,
    float*      d_a_f32,
    int32_t*    a_sum_i32,
    int32_t     m_tokens,
    int32_t     k_in,
    int32_t     group_size,
    void*       hip_stream) {
  if (!x_f16 || !a_i8 || !d_a_f32 || !a_sum_i32 || m_tokens <= 0 || k_in <= 0) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  if ((group_size != DORY2_W4A8_G128_GROUP && group_size != DORY2_W4A8_Q4_0_GROUP) ||
      (k_in % group_size) != 0) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }

  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const dim3 grid(static_cast<unsigned int>(k_in / group_size), static_cast<unsigned int>(m_tokens), 1u);
  const dim3 block(64u, 1u, 1u);
  if (group_size == DORY2_W4A8_Q4_0_GROUP) {
    hipLaunchKernelGGL(
        (dory_gfx906::w4a8_quantize_act_gfx906_kernel<DORY2_W4A8_Q4_0_GROUP>),
        grid, block, 0, stream,
        static_cast<const __half*>(x_f16), a_i8, d_a_f32, a_sum_i32, k_in);
  } else {
    hipLaunchKernelGGL(
        (dory_gfx906::w4a8_quantize_act_gfx906_kernel<DORY2_W4A8_G128_GROUP>),
        grid, block, 0, stream,
        static_cast<const __half*>(x_f16), a_i8, d_a_f32, a_sum_i32, k_in);
  }
  return static_cast<int32_t>(hipGetLastError());
}

int32_t dory_gfx906_w4a8_breit_gemv(
    const int8_t*   a_i8,
    const float*    d_a_f32,
    const int32_t*  a_sum_i32,
    const uint32_t* w_q4,
    const void*     w_scales,
    void*           out_f16,
    int32_t         m_tokens,
    int32_t         n_out,
    int32_t         k_in,
    int32_t         w4a8_fmt,
    void*           hip_stream) {
  if (!a_i8 || !d_a_f32 || !a_sum_i32 || !w_q4 || !w_scales || !out_f16) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  if (m_tokens < 1 || m_tokens > DORY2_W4A8_BREIT_MAX_M || n_out <= 0 || k_in <= 0 || (k_in & 127) != 0) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }

  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const dim3 grid(static_cast<unsigned int>((n_out + 63) / 64), 1u, 1u);
  const dim3 block(256u, 1u, 1u);
  const bool is_q4_0 = (w4a8_fmt == static_cast<int32_t>(DORY2_W4A8_FMT_Q4_0));

  auto launch = [&]<int M>() {
    if (is_q4_0) {
      hipLaunchKernelGGL(
          (dory_gfx906::w4a8_breit_gfx906_kernel<M, true>),
          grid, block, 0, stream,
          a_i8, d_a_f32, a_sum_i32, w_q4, w_scales, static_cast<__half*>(out_f16), n_out, k_in);
    } else {
      hipLaunchKernelGGL(
          (dory_gfx906::w4a8_breit_gfx906_kernel<M, false>),
          grid, block, 0, stream,
          a_i8, d_a_f32, a_sum_i32, w_q4, w_scales, static_cast<__half*>(out_f16), n_out, k_in);
    }
  };

  switch (m_tokens) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    case 4: launch.template operator()<4>(); break;
    case 5: launch.template operator()<5>(); break;
    case 6: launch.template operator()<6>(); break;
    case 7: launch.template operator()<7>(); break;
    default: launch.template operator()<8>(); break;
  }
  return static_cast<int32_t>(hipGetLastError());
}

int32_t dory_gfx906_w4a8_tiled_gemm(
    const int8_t*   a_i8,
    const float*    d_a_f32,
    const int32_t*  a_sum_i32,
    const uint32_t* w_q4,
    const void*     w_scales,
    void*           out_f16,
    int32_t         m_tokens,
    int32_t         n_out,
    int32_t         k_in,
    int32_t         w4a8_fmt,
    void*           hip_stream) {
  if (!a_i8 || !d_a_f32 || !a_sum_i32 || !w_q4 || !w_scales || !out_f16) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  if (m_tokens <= 0 || n_out <= 0 || k_in <= 0 || (k_in & 127) != 0) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }

  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const bool is_q4_0 = (w4a8_fmt == static_cast<int32_t>(DORY2_W4A8_FMT_Q4_0));
  const dim3 block(256u, 1u, 1u);

  if (m_tokens <= 64) {
    // Verify tile: BM=64, BN=128, BK=64 (17.0 KiB LDS, 3 WGs/CU = 12 waves/CU)
    const dim3 grid(static_cast<unsigned int>((n_out + 127) / 128),
                    static_cast<unsigned int>((m_tokens + 63) / 64), 1u);
    if (is_q4_0) {
      hipLaunchKernelGGL(
          (dory_gfx906::w4a8_tiled_gemm_gfx906_kernel<64, 128, 64, 3, true>),
          grid, block, 0, stream,
          a_i8, d_a_f32, a_sum_i32, w_q4, w_scales, static_cast<__half*>(out_f16),
          m_tokens, n_out, k_in);
    } else {
      hipLaunchKernelGGL(
          (dory_gfx906::w4a8_tiled_gemm_gfx906_kernel<64, 128, 64, 3, false>),
          grid, block, 0, stream,
          a_i8, d_a_f32, a_sum_i32, w_q4, w_scales, static_cast<__half*>(out_f16),
          m_tokens, n_out, k_in);
    }
  } else {
    // Prefill tile: BM=128, BN=128, BK=32 (13.0 KiB LDS)
    const dim3 grid(static_cast<unsigned int>((n_out + 127) / 128),
                    static_cast<unsigned int>((m_tokens + 127) / 128), 1u);
    if (is_q4_0) {
      hipLaunchKernelGGL(
          (dory_gfx906::w4a8_tiled_gemm_gfx906_kernel<128, 128, 32, 2, true>),
          grid, block, 0, stream,
          a_i8, d_a_f32, a_sum_i32, w_q4, w_scales, static_cast<__half*>(out_f16),
          m_tokens, n_out, k_in);
    } else {
      hipLaunchKernelGGL(
          (dory_gfx906::w4a8_tiled_gemm_gfx906_kernel<128, 128, 32, 2, false>),
          grid, block, 0, stream,
          a_i8, d_a_f32, a_sum_i32, w_q4, w_scales, static_cast<__half*>(out_f16),
          m_tokens, n_out, k_in);
    }
  }
  return static_cast<int32_t>(hipGetLastError());
}

int32_t dory_gfx906_w4a8_linear_f16(
    const void*     x_f16,
    const uint32_t* w_q4,
    const void*     w_scales,
    void*           out_f16,
    int8_t*         ws_a_i8,
    float*          ws_d_a_f32,
    int32_t*        ws_a_sum_i32,
    int32_t         m_tokens,
    int32_t         n_out,
    int32_t         k_in,
    int32_t         w4a8_fmt,
    void*           hip_stream) {
  const int32_t group_size = (w4a8_fmt == static_cast<int32_t>(DORY2_W4A8_FMT_Q4_0))
                                 ? DORY2_W4A8_Q4_0_GROUP
                                 : DORY2_W4A8_G128_GROUP;
  int32_t err = dory_gfx906_w4a8_quantize_act(
      x_f16, ws_a_i8, ws_d_a_f32, ws_a_sum_i32, m_tokens, k_in, group_size, hip_stream);
  if (err != 0) return err;
  if (m_tokens <= DORY2_W4A8_BREIT_MAX_M) {
    return dory_gfx906_w4a8_breit_gemv(
        ws_a_i8, ws_d_a_f32, ws_a_sum_i32, w_q4, w_scales, out_f16,
        m_tokens, n_out, k_in, w4a8_fmt, hip_stream);
  }
  return dory_gfx906_w4a8_tiled_gemm(
      ws_a_i8, ws_d_a_f32, ws_a_sum_i32, w_q4, w_scales, out_f16,
      m_tokens, n_out, k_in, w4a8_fmt, hip_stream);
}

}  // extern "C"
