// AMD Radeon Pro VII (gfx906 / Vega 20, wavefront64) Predictor-Free, 100% Exact
// ReLU^2 Zero-Skipping down_proj (SpUn) + W4A8 dot4 / FP16 dot2 Kernels.
//
// Architecture Highlights:
//   - Stage 1 (Wavefront-64 64-bit __ballot Union Mask + Prefix Scan + Compaction):
//       Uses 64-bit uint64_t union bitmask words (`d_ff / 64` = 192 words for d_ff=12288)
//       with zero atomic contention (each wavefront64 owns its word exclusively),
//       `__popcll` + wavefront-64 `__shfl_up` exclusive scan, and coalesced compaction
//       into `active_k[0..k_act-1]` + either FP16 `a_packed_f16` OR symmetric INT8
//       `a_packed_i8` + `a_scales_f32[B]`. Zero host synchronization (`num_active` stays on GPU).
//   - Stage 2A (FP16 SpUn via `v_dot2_f32_f16` — 26.2 TFLOPS on gfx906):
//       Indirect-gather 128-bit `uint4` vectorized weight loads pairing consecutive active
//       K-rows into `__half2` operands for `__builtin_amdgcn_fdot2` (`v_dot2_f32_f16`).
//   - Stage 2B (W4A8 SpUn via `v_dot4_i32_i8` — 52.4 TOPS on gfx906):
//       4-bit symmetric offset-8 nibble weights x 8-bit symmetric activations packed across
//       4 active K-rows into `int32_t` operands for `__builtin_amdgcn_sdot4` (`v_dot4_i32_i8`),
//       with single-multiply FP32 epilogue dequantization (`acc_i32 * a_scale[b] * w_scale[n]`).
//
// Precision-strict unit: compiled with -fno-fast-math, ZERO rocBLAS / hipBLAS dependencies.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "dory_gfx906_abi.h"

namespace dory_gfx906 {

namespace {

constexpr int kWaveSize      = 64;
constexpr int kStage1Threads = 512;                     // 8 wavefront64s
constexpr int kStage1Waves   = kStage1Threads / kWaveSize;
constexpr int kStage2Threads = 256;                     // 4 wavefront64s
constexpr int kStage2Waves   = kStage2Threads / kWaveSize;
constexpr int kStage2NTile   = 64;                      // 64 cols = 128 B cache line in FP16
constexpr int kStage2VecF16  = 8;                       // 8 FP16s = 16 B = 128-bit uint4 load
constexpr int kMaxDynamicDff = 262144;                  // (262144/64)*(8+4) = 48 KiB <= 64 KiB LDS

#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
using Half2Vec = _Float16 __attribute__((ext_vector_type(2)));
#endif

// gfx906 native v_dot2_f32_f16 (26.2 TFLOPS): acc += a.x*b.x + a.y*b.y in FP32.
__device__ __forceinline__ float dory_gfx906_dot2_f32_f16(__half2 a, __half2 b, float acc) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
  Half2Vec va, vb;
  va[0] = static_cast<_Float16>(__low2half(a));
  va[1] = static_cast<_Float16>(__high2half(a));
  vb[0] = static_cast<_Float16>(__low2half(b));
  vb[1] = static_cast<_Float16>(__high2half(b));
  return __builtin_amdgcn_fdot2(va, vb, acc, false);
#else
  const float2 fa = __half22float2(a);
  const float2 fb = __half22float2(b);
  return fmaf(fa.y, fb.y, fmaf(fa.x, fb.x, acc));
#endif
}

// gfx906 native v_dot4_i32_i8 (52.4 TOPS): acc += sum_{i=0..3} int8(a[i]) * int8(b[i]).
__device__ __forceinline__ int32_t dory_gfx906_dot4_i32_i8(int32_t a_i8x4, int32_t b_i8x4, int32_t acc) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
  return __builtin_amdgcn_sdot4(a_i8x4, b_i8x4, acc, false);
#else
  int32_t s = acc;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int8_t ai = static_cast<int8_t>((a_i8x4 >> (8 * i)) & 0xFF);
    const int8_t bi = static_cast<int8_t>((b_i8x4 >> (8 * i)) & 0xFF);
    s += static_cast<int32_t>(ai) * static_cast<int32_t>(bi);
  }
  return s;
#endif
}

__device__ __forceinline__ int32_t pack_i8x4(int8_t v0, int8_t v1, int8_t v2, int8_t v3) {
  const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(v0));
  const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(v1)) << 8;
  const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(v2)) << 16;
  const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(v3)) << 24;
  return static_cast<int32_t>(b0 | b1 | b2 | b3);
}

__device__ __forceinline__ uint4 load_half8(const __half* ptr) {
  return *reinterpret_cast<const uint4*>(ptr);
}

__device__ __forceinline__ float wave64_max(float v) {
  v = fmaxf(v, __shfl_xor(v, 32, 64));
  v = fmaxf(v, __shfl_xor(v, 16, 64));
  v = fmaxf(v, __shfl_xor(v, 8, 64));
  v = fmaxf(v, __shfl_xor(v, 4, 64));
  v = fmaxf(v, __shfl_xor(v, 2, 64));
  v = fmaxf(v, __shfl_xor(v, 1, 64));
  return v;
}

}  // namespace

// ============================================================================
// Stage 1A: Wavefront-64 Exact ReLU^2 + 64-bit __ballot Union Mask + FP16 Pack
// ============================================================================
__global__ void __launch_bounds__(kStage1Threads, 1) relu2_union_mask_pack_f16_gfx906_kernel(
    const __half* __restrict__ z,
    __half* __restrict__       a_packed,
    int32_t* __restrict__      active_k,
    int32_t* __restrict__      num_active,
    int32_t                    batch,
    int32_t                    d_ff) {
  extern __shared__ uint64_t s_dyn64[];
  const int num_words = d_ff >> 6;  // 64 channels per wavefront64 word
  uint64_t* s_mask    = s_dyn64;
  uint32_t* s_offset  = reinterpret_cast<uint32_t*>(s_dyn64 + num_words);

  __shared__ uint32_t s_wave_sums[kStage1Waves];
  __shared__ uint32_t s_total;

  const int tid  = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wid  = tid >> 6;

  // Pass 1: Wavefront-64 64-bit union __ballot across all batch rows in [0, batch).
  // Each word w is exclusively owned by 1 wavefront -> zero atomicOr contention!
  for (int w = wid; w < num_words; w += kStage1Waves) {
    const int k = (w << 6) + lane;
    bool any_pos = false;
    for (int b = 0; b < batch; ++b) {
      if (__half2float(z[static_cast<size_t>(b) * d_ff + k]) > 0.0f) {
        any_pos = true;
      }
    }
    const uint64_t word_mask = __ballot(any_pos);
    if (lane == 0) {
      s_mask[w] = word_mask;
    }
  }
  if (tid == 0) {
    s_total = 0u;
  }
  __syncthreads();

  // Pass 2: Exclusive prefix sum of __popcll(s_mask[w]) across all 64-bit words.
  for (int w_base = 0; w_base < num_words; w_base += kStage1Threads) {
    const int w = w_base + tid;
    const uint32_t cnt = (w < num_words) ? static_cast<uint32_t>(__popcll(s_mask[w])) : 0u;
    uint32_t x = cnt;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
      const uint32_t up = __shfl_up(x, off, 64);
      if (lane >= off) x += up;
    }
    if (lane == 63) {
      s_wave_sums[wid] = x;
    }
    __syncthreads();

    if (wid == 0 && lane < kStage1Waves) {
      uint32_t ws = s_wave_sums[lane];
      #pragma unroll
      for (int off = 1; off < kStage1Waves; off <<= 1) {
        const uint32_t up = __shfl_up(ws, off, kStage1Waves);
        if (lane >= off) ws += up;
      }
      s_wave_sums[lane] = ws;
    }
    __syncthreads();

    const uint32_t wave_excl = (wid > 0) ? s_wave_sums[wid - 1] : 0u;
    const uint32_t base      = s_total;
    if (w < num_words) {
      s_offset[w] = base + wave_excl + (x - cnt);
    }
    __syncthreads();

    if (tid == 0) {
      s_total = base + s_wave_sums[kStage1Waves - 1];
    }
    __syncthreads();
  }

  const int k_act = static_cast<int>(s_total);
  if (tid == 0) {
    num_active[0] = k_act;
  }
  if (k_act == 0) {
    return;
  }

  // Pass 3: Coalesced compaction of active_k[0..k_act-1] and a_packed[B, k_act].
  const uint64_t lane_low_mask = (lane == 0) ? 0ull : ((1ull << lane) - 1ull);
  for (int w = wid; w < num_words; w += kStage1Waves) {
    const uint64_t mask = s_mask[w];
    if (mask == 0ull) continue;
    const uint32_t base_pos = s_offset[w];
    if (((mask >> lane) & 1ull) != 0ull) {
      const int dst = static_cast<int>(base_pos + static_cast<uint32_t>(__popcll(mask & lane_low_mask)));
      const int k   = (w << 6) + lane;
      active_k[dst] = k;
      for (int b = 0; b < batch; ++b) {
        const float zf = __half2float(z[static_cast<size_t>(b) * d_ff + k]);
        const float af = (zf > 0.0f) ? (zf * zf) : 0.0f;
        a_packed[static_cast<size_t>(b) * k_act + dst] = __float2half_rn(af);
      }
    }
  }
}

// ============================================================================
// Stage 1B: Wavefront-64 Exact ReLU^2 + 64-bit __ballot + Symmetric INT8 Pack
//   Produces active_k[0..k_act-1], a_packed_i8[B, k_act], and a_scales_f32[B]
//   directly on device for the 52.4 TOPS v_dot4_i32_i8 Stage 2B kernel.
// ============================================================================
__global__ void __launch_bounds__(kStage1Threads, 1) relu2_union_mask_pack_a8_gfx906_kernel(
    const __half* __restrict__ z,
    int8_t* __restrict__       a_packed_i8,
    float* __restrict__        a_scales_f32,
    int32_t* __restrict__      active_k,
    int32_t* __restrict__      num_active,
    int32_t                    batch,
    int32_t                    d_ff) {
  extern __shared__ uint64_t s_dyn64[];
  const int num_words = d_ff >> 6;
  uint64_t* s_mask    = s_dyn64;
  uint32_t* s_offset  = reinterpret_cast<uint32_t*>(s_dyn64 + num_words);

  __shared__ uint32_t s_wave_sums[kStage1Waves];
  __shared__ uint32_t s_total;
  __shared__ float    s_row_max[DORY2_RELU2_SP_MAX_BATCH][kStage1Waves];
  __shared__ float    s_inv_scale[DORY2_RELU2_SP_MAX_BATCH];

  const int tid  = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int wid  = tid >> 6;

  float local_max[DORY2_RELU2_SP_MAX_BATCH];
  for (int b = 0; b < batch; ++b) {
    local_max[b] = 0.0f;
  }

  // Pass 1: 64-bit __ballot union mask + fused per-row ReLU^2 maxabs tracking.
  for (int w = wid; w < num_words; w += kStage1Waves) {
    const int k = (w << 6) + lane;
    bool any_pos = false;
    for (int b = 0; b < batch; ++b) {
      const float zf = __half2float(z[static_cast<size_t>(b) * d_ff + k]);
      if (zf > 0.0f) {
        any_pos = true;
        local_max[b] = fmaxf(local_max[b], zf * zf);
      }
    }
    const uint64_t word_mask = __ballot(any_pos);
    if (lane == 0) {
      s_mask[w] = word_mask;
    }
  }

  for (int b = 0; b < batch; ++b) {
    const float wmax = wave64_max(local_max[b]);
    if (lane == 0) s_row_max[b][wid] = wmax;
  }
  if (tid == 0) {
    s_total = 0u;
  }
  __syncthreads();

  if (tid < batch) {
    float rmax = 0.0f;
    #pragma unroll
    for (int w = 0; w < kStage1Waves; ++w) {
      rmax = fmaxf(rmax, s_row_max[tid][w]);
    }
    const float scale = (rmax > 0.0f) ? (rmax / 127.0f) : 1.0f;
    a_scales_f32[tid] = scale;
    s_inv_scale[tid]  = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
  }

  // Pass 2: Exclusive prefix sum of __popcll(s_mask[w]).
  for (int w_base = 0; w_base < num_words; w_base += kStage1Threads) {
    const int w = w_base + tid;
    const uint32_t cnt = (w < num_words) ? static_cast<uint32_t>(__popcll(s_mask[w])) : 0u;
    uint32_t x = cnt;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
      const uint32_t up = __shfl_up(x, off, 64);
      if (lane >= off) x += up;
    }
    if (lane == 63) {
      s_wave_sums[wid] = x;
    }
    __syncthreads();

    if (wid == 0 && lane < kStage1Waves) {
      uint32_t ws = s_wave_sums[lane];
      #pragma unroll
      for (int off = 1; off < kStage1Waves; off <<= 1) {
        const uint32_t up = __shfl_up(ws, off, kStage1Waves);
        if (lane >= off) ws += up;
      }
      s_wave_sums[lane] = ws;
    }
    __syncthreads();

    const uint32_t wave_excl = (wid > 0) ? s_wave_sums[wid - 1] : 0u;
    const uint32_t base      = s_total;
    if (w < num_words) {
      s_offset[w] = base + wave_excl + (x - cnt);
    }
    __syncthreads();

    if (tid == 0) {
      s_total = base + s_wave_sums[kStage1Waves - 1];
    }
    __syncthreads();
  }

  const int k_act = static_cast<int>(s_total);
  if (tid == 0) {
    num_active[0] = k_act;
  }
  if (k_act == 0) {
    return;
  }

  // Pass 3: Coalesced compaction + symmetric INT8 quantization (ReLU^2 >= 0 -> [0..127]).
  const uint64_t lane_low_mask = (lane == 0) ? 0ull : ((1ull << lane) - 1ull);
  for (int w = wid; w < num_words; w += kStage1Waves) {
    const uint64_t mask = s_mask[w];
    if (mask == 0ull) continue;
    const uint32_t base_pos = s_offset[w];
    if (((mask >> lane) & 1ull) != 0ull) {
      const int dst = static_cast<int>(base_pos + static_cast<uint32_t>(__popcll(mask & lane_low_mask)));
      const int k   = (w << 6) + lane;
      active_k[dst] = k;
      for (int b = 0; b < batch; ++b) {
        const float zf = __half2float(z[static_cast<size_t>(b) * d_ff + k]);
        const float af = (zf > 0.0f) ? (zf * zf) : 0.0f;
        const int qi   = min(127, max(-127, static_cast<int>(rintf(af * s_inv_scale[b]))));
        a_packed_i8[static_cast<size_t>(b) * k_act + dst] = static_cast<int8_t>(qi);
      }
    }
  }
}

// ============================================================================
// Stage 2A: Wavefront-64 Indirect-Gather Sparse Union down_proj (v_dot2_f32_f16)
//   - Pairs consecutive active K-rows (t0, t1) into __half2 operands for
//     gfx906 26.2 TFLOPS v_dot2_f32_f16 instruction (__builtin_amdgcn_fdot2).
//   - 256 threads = 4 wavefront64s; each wave maps 8 N-lanes (8 FP16s = 128-bit load)
//     x 8 K-lanes = 64 lanes.
// ============================================================================
template <int B_SUB, int B_GROUPS, int LOG2_TILE_K>
__global__ void __launch_bounds__(kStage2Threads, 2) sp_union_down_proj_f16_dot2_gfx906_kernel(
    const __half* __restrict__  a_packed,
    const int32_t* __restrict__ active_k,
    const int32_t* __restrict__ num_active,
    const __half* __restrict__  w_down,
    __half* __restrict__        out,
    int32_t                     batch,
    int32_t                     d_model) {
  constexpr int kBCap          = B_SUB * B_GROUPS;
  constexpr int kThreadsN      = kStage2NTile / kStage2VecF16;     // 8 N-lanes
  constexpr int kRowsPerWave   = kWaveSize / kThreadsN;            // 8 K-lanes per wave
  constexpr int kWavesPerGroup = kStage2Waves / B_GROUPS;          // 4, 4, 2, 1
  constexpr int kGroupRowsK    = kWavesPerGroup * kRowsPerWave;    // 32, 32, 16, 8
  constexpr int kTileK         = 1 << LOG2_TILE_K;                 // 128, 128, 64, 32
  constexpr int kPairsPerLane  = (kTileK / 2) / kGroupRowsK;       // 2, 2, 2, 2

  static_assert(kStage2Waves % B_GROUPS == 0, "kStage2Waves must be divisible by B_GROUPS");
  static_assert((kTileK % (2 * kGroupRowsK)) == 0, "kTileK must be divisible by 2 * kGroupRowsK");

  const int tid    = static_cast<int>(threadIdx.x);
  const int lane   = tid & 63;
  const int wid    = tid >> 6;
  const int n_base = static_cast<int>(blockIdx.x) * kStage2NTile;

  const int k_act = num_active[0];
  if (k_act <= 0) {
    if (tid < kStage2NTile) {
      const int n_col = n_base + tid;
      if (n_col < d_model) {
        const __half zero_h = __float2half_rn(0.0f);
        for (int b = 0; b < batch; ++b) {
          out[static_cast<size_t>(b) * d_model + n_col] = zero_h;
        }
      }
    }
    return;
  }

  __shared__ int32_t s_k[kTileK];
  __shared__ __half  s_a[kBCap][kTileK];
  __shared__ float   s_red[kStage2Waves][kStage2NTile];

  const int b_group   = wid / kWavesPerGroup;
  const int w_in_grp  = wid % kWavesPerGroup;
  const int b_base    = b_group * B_SUB;
  const int lane_n    = lane & (kThreadsN - 1);  // 0..7
  const int lane_k    = lane >> 3;               // 0..7
  const int pair_lane = w_in_grp * kRowsPerWave + lane_k;  // 0..kGroupRowsK-1
  const int n_col     = n_base + lane_n * kStage2VecF16;
  const bool n_valid  = (n_col < d_model);

  float acc[B_SUB][kStage2VecF16];
  #pragma unroll
  for (int bs = 0; bs < B_SUB; ++bs) {
    #pragma unroll
    for (int j = 0; j < kStage2VecF16; ++j) {
      acc[bs][j] = 0.0f;
    }
  }

  for (int k_base = 0; k_base < k_act; k_base += kTileK) {
    const int rem = k_act - k_base;
    const int tile_len = (rem < kTileK) ? rem : kTileK;

    if (tid < kTileK) {
      s_k[tid] = (tid < tile_len) ? active_k[k_base + tid] : -1;
    }
    constexpr int kATileElems = kBCap * kTileK;
    const __half zero_h = __float2half_rn(0.0f);
    #pragma unroll
    for (int idx = tid; idx < kATileElems; idx += kStage2Threads) {
      const int b = idx >> LOG2_TILE_K;
      const int t = idx & (kTileK - 1);
      s_a[b][t] = (b < batch && t < tile_len)
                      ? a_packed[static_cast<size_t>(b) * k_act + (k_base + t)]
                      : zero_h;
    }
    __syncthreads();

    if (n_valid && b_base < batch) {
      #pragma unroll
      for (int u = 0; u < kPairsPerLane; ++u) {
        const int t0 = (pair_lane + u * kGroupRowsK) * 2;
        const int t1 = t0 + 1;
        if (t0 < tile_len) {
          const int r0 = s_k[t0];
          const uint4 w0_raw = load_half8(w_down + static_cast<size_t>(r0) * d_model + n_col);
          const __half* w0_h = reinterpret_cast<const __half*>(&w0_raw);

          if (t1 < tile_len) {
            const int r1 = s_k[t1];
            const uint4 w1_raw = load_half8(w_down + static_cast<size_t>(r1) * d_model + n_col);
            const __half* w1_h = reinterpret_cast<const __half*>(&w1_raw);

            // Pack (w[r0, n+j], w[r1, n+j]) and (a[b, t0], a[b, t1]) -> native v_dot2_f32_f16!
            __half2 w_pair[kStage2VecF16];
            #pragma unroll
            for (int j = 0; j < kStage2VecF16; ++j) {
              w_pair[j] = __halves2half2(w0_h[j], w1_h[j]);
            }
            #pragma unroll
            for (int bs = 0; bs < B_SUB; ++bs) {
              const __half2 a_pair = __halves2half2(s_a[b_base + bs][t0], s_a[b_base + bs][t1]);
              #pragma unroll
              for (int j = 0; j < kStage2VecF16; ++j) {
                acc[bs][j] = dory_gfx906_dot2_f32_f16(a_pair, w_pair[j], acc[bs][j]);
              }
            }
          } else {
            // Odd final active row tail
            #pragma unroll
            for (int bs = 0; bs < B_SUB; ++bs) {
              const float av = __half2float(s_a[b_base + bs][t0]);
              #pragma unroll
              for (int j = 0; j < kStage2VecF16; ++j) {
                acc[bs][j] = fmaf(av, __half2float(w0_h[j]), acc[bs][j]);
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }

  // Wavefront-64 intra-wave reduction across the 8 K-lanes sharing lane_n (offsets 32, 16, 8).
  #pragma unroll
  for (int bs = 0; bs < B_SUB; ++bs) {
    #pragma unroll
    for (int j = 0; j < kStage2VecF16; ++j) {
      acc[bs][j] += __shfl_down(acc[bs][j], 32, 64);
      acc[bs][j] += __shfl_down(acc[bs][j], 16, 64);
      acc[bs][j] += __shfl_down(acc[bs][j], 8, 64);
    }
  }

  // Inter-wavefront reduction within each B_GROUP.
  #pragma unroll
  for (int bs = 0; bs < B_SUB; ++bs) {
    if (lane < kThreadsN) {
      #pragma unroll
      for (int j = 0; j < kStage2VecF16; ++j) {
        s_red[wid][lane * kStage2VecF16 + j] = acc[bs][j];
      }
    }
    __syncthreads();

    if (tid < B_GROUPS * kStage2NTile) {
      const int g   = tid >> 6;
      const int col = tid & (kStage2NTile - 1);
      const int b   = g * B_SUB + bs;
      if (b < batch) {
        const int out_n = n_base + col;
        if (out_n < d_model) {
          float sum = 0.0f;
          const int w0 = g * kWavesPerGroup;
          #pragma unroll
          for (int w = 0; w < kWavesPerGroup; ++w) {
            sum += s_red[w0 + w][col];
          }
          out[static_cast<size_t>(b) * d_model + out_n] = __float2half_rn(sum);
        }
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// Stage 2B: Wavefront-64 Indirect-Gather W4A8 Sparse Union down_proj (v_dot4_i32_i8)
//   - Unpacks 4-bit symmetric offset-8 nibble weights (`w_down_q4[k, n/2]`) across
//     quads of 4 active K-rows (t0, t1, t2, t3) and executes native gfx906
//     `v_dot4_i32_i8` (52.4 TOPS) in pure int32 accumulation.
//   - Single-multiply FP32 dequantize in epilogue: `float(acc_i32) * a_scale[b] * w_scale[n]`.
//   - 4x lower weight HBM2 bandwidth than FP16 -> pairs with Radeon Pro VII
//     1,024 GB/s HBM2 + ReLU^2 sparsity for extreme decode throughput.
// ============================================================================
template <int B_SUB, int B_GROUPS, int LOG2_TILE_K>
__global__ void __launch_bounds__(kStage2Threads, 2) sp_union_down_proj_w4a8_dot4_gfx906_kernel(
    const int8_t* __restrict__  a_packed_i8,
    const float* __restrict__   a_scales_f32,
    const int32_t* __restrict__ active_k,
    const int32_t* __restrict__ num_active,
    const uint8_t* __restrict__ w_down_q4,
    const float* __restrict__   w_scales_f32,
    __half* __restrict__        out,
    int32_t                     batch,
    int32_t                     d_model) {
  constexpr int kBCap          = B_SUB * B_GROUPS;
  constexpr int kThreadsN      = 16;                               // 16 N-lanes x 4 cols = 64 cols (N_TILE=64)
  constexpr int kColsPerLane   = kStage2NTile / kThreadsN;         // 4 cols = 2 packed uint8 bytes
  constexpr int kQuadsPerWave  = kWaveSize / kThreadsN;            // 4 K-quad lanes per wave
  constexpr int kWavesPerGroup = kStage2Waves / B_GROUPS;          // 4, 4, 2, 1
  constexpr int kGroupQuadsK   = kWavesPerGroup * kQuadsPerWave;   // 16, 16, 8, 4
  constexpr int kTileK         = 1 << LOG2_TILE_K;                 // 128, 128, 64, 32
  constexpr int kQuadsPerLane  = (kTileK / 4) / kGroupQuadsK;      // 2, 2, 2, 2

  static_assert(kStage2Waves % B_GROUPS == 0, "kStage2Waves must be divisible by B_GROUPS");
  static_assert((kTileK % (4 * kGroupQuadsK)) == 0, "kTileK must be divisible by 4 * kGroupQuadsK");

  const int tid    = static_cast<int>(threadIdx.x);
  const int lane   = tid & 63;
  const int wid    = tid >> 6;
  const int n_base = static_cast<int>(blockIdx.x) * kStage2NTile;

  const int k_act = num_active[0];
  if (k_act <= 0) {
    if (tid < kStage2NTile) {
      const int n_col = n_base + tid;
      if (n_col < d_model) {
        const __half zero_h = __float2half_rn(0.0f);
        for (int b = 0; b < batch; ++b) {
          out[static_cast<size_t>(b) * d_model + n_col] = zero_h;
        }
      }
    }
    return;
  }

  __shared__ int32_t s_k[kTileK];
  __shared__ int8_t  s_a[kBCap][kTileK];
  __shared__ int32_t s_red[kStage2Waves][kStage2NTile];

  const int b_group   = wid / kWavesPerGroup;
  const int w_in_grp  = wid % kWavesPerGroup;
  const int b_base    = b_group * B_SUB;
  const int lane_n    = lane & (kThreadsN - 1);          // 0..15
  const int lane_k    = lane >> 4;                       // 0..3
  const int quad_lane = w_in_grp * kQuadsPerWave + lane_k;
  const int n_col     = n_base + lane_n * kColsPerLane;  // aligned to 4 cols -> 2 bytes
  const bool n_valid  = (n_col < d_model);
  const int row_bytes = d_model >> 1;
  const int byte_col  = n_col >> 1;

  int32_t acc[B_SUB][kColsPerLane];
  #pragma unroll
  for (int bs = 0; bs < B_SUB; ++bs) {
    #pragma unroll
    for (int j = 0; j < kColsPerLane; ++j) {
      acc[bs][j] = 0;
    }
  }

  for (int k_base = 0; k_base < k_act; k_base += kTileK) {
    const int rem      = k_act - k_base;
    const int tile_len = (rem < kTileK) ? rem : kTileK;

    if (tid < kTileK) {
      s_k[tid] = (tid < tile_len) ? active_k[k_base + tid] : -1;
    }
    constexpr int kATileElems = kBCap * kTileK;
    #pragma unroll
    for (int idx = tid; idx < kATileElems; idx += kStage2Threads) {
      const int b = idx >> LOG2_TILE_K;
      const int t = idx & (kTileK - 1);
      s_a[b][t] = (b < batch && t < tile_len)
                      ? a_packed_i8[static_cast<size_t>(b) * k_act + (k_base + t)]
                      : static_cast<int8_t>(0);
    }
    __syncthreads();

    if (n_valid && b_base < batch) {
      #pragma unroll
      for (int u = 0; u < kQuadsPerLane; ++u) {
        const int t0 = (quad_lane + u * kGroupQuadsK) * 4;
        if (t0 < tile_len) {
          // Load 4 rows x 4 cols (2 bytes per row) of offset-8 packed INT4 nibbles.
          int8_t wq[4][4];
          #pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int tr = t0 + r;
            if (tr < tile_len) {
              const int row_k = s_k[tr];
              const uint16_t packed2 = *reinterpret_cast<const uint16_t*>(
                  w_down_q4 + static_cast<size_t>(row_k) * row_bytes + byte_col);
              wq[r][0] = static_cast<int8_t>((packed2 & 0x0Fu) - 8);
              wq[r][1] = static_cast<int8_t>(((packed2 >> 4) & 0x0Fu) - 8);
              wq[r][2] = static_cast<int8_t>(((packed2 >> 8) & 0x0Fu) - 8);
              wq[r][3] = static_cast<int8_t>(((packed2 >> 12) & 0x0Fu) - 8);
            } else {
              wq[r][0] = 0;
              wq[r][1] = 0;
              wq[r][2] = 0;
              wq[r][3] = 0;
            }
          }

          int32_t w_pack4[kColsPerLane];
          #pragma unroll
          for (int j = 0; j < kColsPerLane; ++j) {
            w_pack4[j] = pack_i8x4(wq[0][j], wq[1][j], wq[2][j], wq[3][j]);
          }

          #pragma unroll
          for (int bs = 0; bs < B_SUB; ++bs) {
            const int32_t a_pack4 = pack_i8x4(
                s_a[b_base + bs][t0 + 0],
                s_a[b_base + bs][t0 + 1],
                s_a[b_base + bs][t0 + 2],
                s_a[b_base + bs][t0 + 3]);
            #pragma unroll
            for (int j = 0; j < kColsPerLane; ++j) {
              acc[bs][j] = dory_gfx906_dot4_i32_i8(a_pack4, w_pack4[j], acc[bs][j]);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  // Wavefront-64 intra-wave reduction across the 4 K-quad lanes sharing lane_n (offsets 32, 16).
  #pragma unroll
  for (int bs = 0; bs < B_SUB; ++bs) {
    #pragma unroll
    for (int j = 0; j < kColsPerLane; ++j) {
      acc[bs][j] += __shfl_down(acc[bs][j], 32, 64);
      acc[bs][j] += __shfl_down(acc[bs][j], 16, 64);
    }
  }

  // Inter-wavefront reduction + single-multiply FP32 dequantize -> FP16 store.
  #pragma unroll
  for (int bs = 0; bs < B_SUB; ++bs) {
    if (lane < kThreadsN) {
      #pragma unroll
      for (int j = 0; j < kColsPerLane; ++j) {
        s_red[wid][lane * kColsPerLane + j] = acc[bs][j];
      }
    }
    __syncthreads();

    if (tid < B_GROUPS * kStage2NTile) {
      const int g   = tid >> 6;
      const int col = tid & (kStage2NTile - 1);
      const int b   = g * B_SUB + bs;
      if (b < batch) {
        const int out_n = n_base + col;
        if (out_n < d_model) {
          int32_t sum_i32 = 0;
          const int w0 = g * kWavesPerGroup;
          #pragma unroll
          for (int w = 0; w < kWavesPerGroup; ++w) {
            sum_i32 += s_red[w0 + w][col];
          }
          const float dequant = static_cast<float>(sum_i32) * a_scales_f32[b] * w_scales_f32[out_n];
          out[static_cast<size_t>(b) * d_model + out_n] = __float2half_rn(dequant);
        }
      }
    }
    __syncthreads();
  }
}

}  // namespace dory_gfx906

// ============================================================================
// C ABI Entry Points (matching hip_gfx906/include/dory_gfx906_abi.h)
// ============================================================================
extern "C" {

int32_t dory_gfx906_relu2_union_pack_f16(
    const void* z_f16,
    void*       a_packed_f16,
    void*       active_k,
    void*       num_active,
    int32_t     batch,
    int32_t     d_ff,
    void*       hip_stream) {
  if (!z_f16 || !a_packed_f16 || !active_k || !num_active) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  if (batch < 1 || batch > DORY2_RELU2_SP_MAX_BATCH) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  if (d_ff <= 0 || (d_ff & 63) != 0 || d_ff > dory_gfx906::kMaxDynamicDff) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }

  const size_t num_words = static_cast<size_t>(d_ff >> 6);
  const size_t lds_bytes = num_words * (sizeof(uint64_t) + sizeof(uint32_t));
  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  hipLaunchKernelGGL(
      dory_gfx906::relu2_union_mask_pack_f16_gfx906_kernel,
      dim3(1, 1, 1), dim3(dory_gfx906::kStage1Threads, 1, 1), lds_bytes, stream,
      static_cast<const __half*>(z_f16),
      static_cast<__half*>(a_packed_f16),
      static_cast<int32_t*>(active_k),
      static_cast<int32_t*>(num_active),
      batch, d_ff);
  return static_cast<int32_t>(hipGetLastError());
}

int32_t dory_gfx906_relu2_union_pack_a8(
    const void* z_f16,
    void*       a_packed_i8,
    void*       a_scales_f32,
    void*       active_k,
    void*       num_active,
    int32_t     batch,
    int32_t     d_ff,
    void*       hip_stream) {
  if (!z_f16 || !a_packed_i8 || !a_scales_f32 || !active_k || !num_active) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  if (batch < 1 || batch > DORY2_RELU2_SP_MAX_BATCH) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  if (d_ff <= 0 || (d_ff & 63) != 0 || d_ff > dory_gfx906::kMaxDynamicDff) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }

  const size_t num_words = static_cast<size_t>(d_ff >> 6);
  const size_t lds_bytes = num_words * (sizeof(uint64_t) + sizeof(uint32_t));
  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  hipLaunchKernelGGL(
      dory_gfx906::relu2_union_mask_pack_a8_gfx906_kernel,
      dim3(1, 1, 1), dim3(dory_gfx906::kStage1Threads, 1, 1), lds_bytes, stream,
      static_cast<const __half*>(z_f16),
      static_cast<int8_t*>(a_packed_i8),
      static_cast<float*>(a_scales_f32),
      static_cast<int32_t*>(active_k),
      static_cast<int32_t*>(num_active),
      batch, d_ff);
  return static_cast<int32_t>(hipGetLastError());
}

int32_t dory_gfx906_sp_union_down_proj_f16_dot2(
    const void* a_packed_f16,
    const void* active_k,
    const void* num_active,
    const void* w_down_f16,
    void*       out_f16,
    int32_t     batch,
    int32_t     d_ff,
    int32_t     d_model,
    void*       hip_stream) {
  if (!a_packed_f16 || !active_k || !num_active || !w_down_f16 || !out_f16) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  if (batch < 1 || batch > DORY2_RELU2_SP_MAX_BATCH) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  if (d_ff <= 0 || (d_ff & 63) != 0 || d_model <= 0 || (d_model & 7) != 0) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }

  const dim3 grid(static_cast<unsigned int>((d_model + dory_gfx906::kStage2NTile - 1) / dory_gfx906::kStage2NTile), 1u, 1u);
  const dim3 block(dory_gfx906::kStage2Threads, 1u, 1u);
  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);

  const __half*  ap = static_cast<const __half*>(a_packed_f16);
  const int32_t* ak = static_cast<const int32_t*>(active_k);
  const int32_t* na = static_cast<const int32_t*>(num_active);
  const __half*  wd = static_cast<const __half*>(w_down_f16);
  __half*        oy = static_cast<__half*>(out_f16);

  if (batch == 1) {
    hipLaunchKernelGGL((dory_gfx906::sp_union_down_proj_f16_dot2_gfx906_kernel<1, 1, 7>),
                       grid, block, 0, stream, ap, ak, na, wd, oy, batch, d_model);
  } else if (batch <= 4) {
    hipLaunchKernelGGL((dory_gfx906::sp_union_down_proj_f16_dot2_gfx906_kernel<4, 1, 7>),
                       grid, block, 0, stream, ap, ak, na, wd, oy, batch, d_model);
  } else if (batch <= 8) {
    hipLaunchKernelGGL((dory_gfx906::sp_union_down_proj_f16_dot2_gfx906_kernel<4, 2, 6>),
                       grid, block, 0, stream, ap, ak, na, wd, oy, batch, d_model);
  } else {
    hipLaunchKernelGGL((dory_gfx906::sp_union_down_proj_f16_dot2_gfx906_kernel<4, 4, 5>),
                       grid, block, 0, stream, ap, ak, na, wd, oy, batch, d_model);
  }
  return static_cast<int32_t>(hipGetLastError());
}

int32_t dory_gfx906_sp_union_down_proj_w4a8_dot4(
    const void* a_packed_i8,
    const void* a_scales_f32,
    const void* active_k,
    const void* num_active,
    const void* w_down_q4,
    const void* w_scales_f32,
    void*       out_f16,
    int32_t     batch,
    int32_t     d_ff,
    int32_t     d_model,
    void*       hip_stream) {
  if (!a_packed_i8 || !a_scales_f32 || !active_k || !num_active ||
      !w_down_q4 || !w_scales_f32 || !out_f16) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  if (batch < 1 || batch > DORY2_RELU2_SP_MAX_BATCH) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  if (d_ff <= 0 || (d_ff & 63) != 0 || d_model <= 0 || (d_model & 3) != 0) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }

  const dim3 grid(static_cast<unsigned int>((d_model + dory_gfx906::kStage2NTile - 1) / dory_gfx906::kStage2NTile), 1u, 1u);
  const dim3 block(dory_gfx906::kStage2Threads, 1u, 1u);
  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);

  const int8_t*  ap = static_cast<const int8_t*>(a_packed_i8);
  const float*   as = static_cast<const float*>(a_scales_f32);
  const int32_t* ak = static_cast<const int32_t*>(active_k);
  const int32_t* na = static_cast<const int32_t*>(num_active);
  const uint8_t* wq = static_cast<const uint8_t*>(w_down_q4);
  const float*   ws = static_cast<const float*>(w_scales_f32);
  __half*        oy = static_cast<__half*>(out_f16);

  if (batch == 1) {
    hipLaunchKernelGGL((dory_gfx906::sp_union_down_proj_w4a8_dot4_gfx906_kernel<1, 1, 7>),
                       grid, block, 0, stream, ap, as, ak, na, wq, ws, oy, batch, d_model);
  } else if (batch <= 4) {
    hipLaunchKernelGGL((dory_gfx906::sp_union_down_proj_w4a8_dot4_gfx906_kernel<4, 1, 7>),
                       grid, block, 0, stream, ap, as, ak, na, wq, ws, oy, batch, d_model);
  } else if (batch <= 8) {
    hipLaunchKernelGGL((dory_gfx906::sp_union_down_proj_w4a8_dot4_gfx906_kernel<4, 2, 6>),
                       grid, block, 0, stream, ap, as, ak, na, wq, ws, oy, batch, d_model);
  } else {
    hipLaunchKernelGGL((dory_gfx906::sp_union_down_proj_w4a8_dot4_gfx906_kernel<4, 4, 5>),
                       grid, block, 0, stream, ap, as, ak, na, wq, ws, oy, batch, d_model);
  }
  return static_cast<int32_t>(hipGetLastError());
}

int32_t dory_gfx906_relu2_sparse_down_f16(
    const void* z_f16,
    const void* w_down_f16,
    void*       out_f16,
    void*       a_packed_f16,
    void*       active_k,
    void*       num_active,
    int32_t     batch,
    int32_t     d_ff,
    int32_t     d_model,
    void*       hip_stream) {
  int32_t err = dory_gfx906_relu2_union_pack_f16(
      z_f16, a_packed_f16, active_k, num_active, batch, d_ff, hip_stream);
  if (err != 0) return err;
  return dory_gfx906_sp_union_down_proj_f16_dot2(
      a_packed_f16, active_k, num_active, w_down_f16, out_f16, batch, d_ff, d_model, hip_stream);
}

int32_t dory_gfx906_relu2_sparse_down_w4a8_dot4(
    const void* z_f16,
    const void* w_down_q4,
    const void* w_scales_f32,
    void*       out_f16,
    void*       a_packed_i8,
    void*       a_scales_f32,
    void*       active_k,
    void*       num_active,
    int32_t     batch,
    int32_t     d_ff,
    int32_t     d_model,
    void*       hip_stream) {
  int32_t err = dory_gfx906_relu2_union_pack_a8(
      z_f16, a_packed_i8, a_scales_f32, active_k, num_active, batch, d_ff, hip_stream);
  if (err != 0) return err;
  return dory_gfx906_sp_union_down_proj_w4a8_dot4(
      a_packed_i8, a_scales_f32, active_k, num_active, w_down_q4, w_scales_f32,
      out_f16, batch, d_ff, d_model, hip_stream);
}

}  // extern "C"
