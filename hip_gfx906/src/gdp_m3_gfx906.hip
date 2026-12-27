// AMD Radeon Pro VII (gfx906 / Vega 20, wavefront64) Gated DeltaProduct (M=3 Householder)
// Register-Resident Decode/Verify + Single-Wave64 TreeWY (N<=16) + Fused m=256 Count-Sketch.
//
// Key gfx906 architectural properties:
//   - Wavefront64 (64 lanes == D_k = 64): 1 GDP value head == EXACTLY 1 wavefront64!
//     Zero inter-warp barrier required within a head.
//   - Exact 7-instruction `wave64_sum_to_sgpr` using `__builtin_amdgcn_update_dpp(0, ...)`
//     with `bank_mask=0xf` on `row_shr:2`, `row_bcast:15` (`row_mask=0xa`),
//     `row_bcast:31` (`row_mask=0x8`), and `__builtin_amdgcn_readlane(x, 63)`.
//   - 4-to-8 interleaved independent rows (`v0..v7`) eliminate VALU->DPP->readlane
//     `s_nop` stalls (`52-56 VGPRs`, `4 waves/SIMD = 16 waves/CU`, 0 spills).
//   - Single-wave64 `M=3 TreeWY (N <= 16)`:
//       1 single-wave64 WG per V-head (96 WGs/layer), ZERO `s_barrier`!
//       ONLY `T` (`stride-49` FP32 padded = 9.19 KiB at N=16; `stride-37` at N=12) +
//       `V` (6.00 KiB) in LDS (15.19 KiB -> 4 WGs/CU = 60.75 KiB <= 64 KB LDS).
//       `K` (96 KiB) stays L2-resident!
//   - Precision-strict: compiled with -fno-fast-math; ZERO rocBLAS / Tensile dependencies.
//   - Count-Sketch epilogue uses `dory2_gdp_sketch_mix32_key()` matching
//     `cuda_l4/include/dory_l4_abi.h` bit-for-bit.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "dory_gfx906_abi.h"

namespace dory_gfx906 {

namespace {

constexpr float kGdpSoftplusThresh = 20.0f;
constexpr float kGdpALogMax        = 20.0f;
constexpr float kGdpLogGMin        = -1.0e4f;
constexpr float kGdpL2Eps          = 1.0e-6f;
constexpr float kGdpRmsEps         = 1.0e-5f;
constexpr float kGdpQkScale        = 0.125f;  // 1 / sqrt(64)

__device__ __forceinline__ float d_silu(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
  return (x > kGdpSoftplusThresh) ? x : log1pf(expf(x));
}

template <int DPP_CTRL, int ROW_MASK, int BANK_MASK>
__device__ __forceinline__ float dpp_f32(float src) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
  const int bits = __builtin_amdgcn_update_dpp(
      0, __float_as_int(src), DPP_CTRL, ROW_MASK, BANK_MASK, true);
  return __int_as_float(bits);
#else
  return src;
#endif
}

template <int LANE_ID>
__device__ __forceinline__ float readlane_f32(float src) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
  return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(src), LANE_ID));
#else
  return src;
#endif
}

// ============================================================================
// Exact 7-instruction `wave64_sum_to_sgpr` for gfx906 (Vega 20):
//   1. row_shr:1  (0x111, row_mask=0xf, bank_mask=0xf)
//   2. row_shr:2  (0x112, row_mask=0xf, bank_mask=0xf)  <-- bank_mask=0xf required!
//   3. row_shr:4  (0x114, row_mask=0xf, bank_mask=0xf)
//   4. row_shr:8  (0x118, row_mask=0xf, bank_mask=0xf)
//   5. row_bcast:15 (0x142, row_mask=0xa, bank_mask=0xf)
//   6. row_bcast:31 (0x143, row_mask=0x8, bank_mask=0xf)
//   7. __builtin_amdgcn_readlane(x, 63) -> SGPR uniform result
// ============================================================================
__device__ __forceinline__ float wave64_sum_to_sgpr(float x) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
  x += dpp_f32<0x111, 0xf, 0xf>(x);  // row_shr:1
  x += dpp_f32<0x112, 0xf, 0xf>(x);  // row_shr:2 (bank_mask=0xf!)
  x += dpp_f32<0x114, 0xf, 0xf>(x);  // row_shr:4
  x += dpp_f32<0x118, 0xf, 0xf>(x);  // row_shr:8
  x += dpp_f32<0x142, 0xa, 0xf>(x);  // row_bcast:15 (row_mask=0xa)
  x += dpp_f32<0x143, 0x8, 0xf>(x);  // row_bcast:31 (row_mask=0x8)
  return readlane_f32<63>(x);        // lane 63 -> SGPR
#else
  x += __shfl_xor(x, 32, 64);
  x += __shfl_xor(x, 16, 64);
  x += __shfl_xor(x, 8, 64);
  x += __shfl_xor(x, 4, 64);
  x += __shfl_xor(x, 2, 64);
  x += __shfl_xor(x, 1, 64);
  return x;
#endif
}

// 4-row interleaved `wave64_sum_to_sgpr_x4` (hides VALU->DPP->readlane hazard).
__device__ __forceinline__ void wave64_sum_to_sgpr_x4(
    float (&v)[4], float (&out_sgpr)[4]) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
  #pragma unroll
  for (int i = 0; i < 4; ++i) v[i] += dpp_f32<0x111, 0xf, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 4; ++i) v[i] += dpp_f32<0x112, 0xf, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 4; ++i) v[i] += dpp_f32<0x114, 0xf, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 4; ++i) v[i] += dpp_f32<0x118, 0xf, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 4; ++i) v[i] += dpp_f32<0x142, 0xa, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 4; ++i) v[i] += dpp_f32<0x143, 0x8, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 4; ++i) out_sgpr[i] = readlane_f32<63>(v[i]);
#else
  #pragma unroll
  for (int i = 0; i < 4; ++i) out_sgpr[i] = wave64_sum_to_sgpr(v[i]);
#endif
}

// 8-row interleaved `wave64_sum_to_sgpr_x8` (zero `s_nop` stalls across all 7 stages).
__device__ __forceinline__ void wave64_sum_to_sgpr_x8(
    float (&v)[8], float (&out_sgpr)[8]) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] += dpp_f32<0x111, 0xf, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] += dpp_f32<0x112, 0xf, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] += dpp_f32<0x114, 0xf, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] += dpp_f32<0x118, 0xf, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] += dpp_f32<0x142, 0xa, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] += dpp_f32<0x143, 0x8, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 8; ++i) out_sgpr[i] = readlane_f32<63>(v[i]);
#else
  #pragma unroll
  for (int i = 0; i < 8; ++i) out_sgpr[i] = wave64_sum_to_sgpr(v[i]);
#endif
}

// Unified FP16 (native gfx906) / BF16 (software RNE) scalar load/store helpers.
template <bool IO_BF16>
__device__ __forceinline__ float load_io_scalar(const void* base, size_t idx) {
  if constexpr (IO_BF16) {
    return dory_gfx906_bf16_bits_to_f32(static_cast<const uint16_t*>(base)[idx]);
  } else {
    return __half2float(static_cast<const __half*>(base)[idx]);
  }
}

template <bool IO_BF16>
__device__ __forceinline__ void store_io_scalar(void* base, size_t idx, float val) {
  if constexpr (IO_BF16) {
    static_cast<uint16_t*>(base)[idx] = dory_gfx906_f32_to_bf16_bits_rne(val);
  } else {
    static_cast<__half*>(base)[idx] = __float2half_rn(val);
  }
}

template <bool STATE_FP16_IO>
__device__ __forceinline__ float load_state_elem(const void* base, size_t idx) {
  if constexpr (STATE_FP16_IO) {
    return __half2float(static_cast<const __half*>(base)[idx]);
  } else {
    return static_cast<const float*>(base)[idx];
  }
}

template <bool STATE_FP16_IO>
__device__ __forceinline__ void store_state_elem(void* base, size_t idx, float val) {
  if constexpr (STATE_FP16_IO) {
    static_cast<__half*>(base)[idx] = __float2half_rn(val);
  } else {
    static_cast<float*>(base)[idx] = val;
  }
}

template <bool IO_BF16>
__device__ __forceinline__ float load_conv_tap(
    const void* __restrict__ conv_state,
    const void* __restrict__ qkv_batch,
    size_t c_rd,
    int tok_minus_offset,
    int ch) {
  if (tok_minus_offset < 0) {
    return load_io_scalar<IO_BF16>(
        conv_state,
        c_rd + static_cast<size_t>(3 + tok_minus_offset) * DORY2_GDP_CONV_DIM + static_cast<size_t>(ch));
  }
  return load_io_scalar<IO_BF16>(
      qkv_batch,
      static_cast<size_t>(tok_minus_offset) * DORY2_GDP_CONV_DIM + static_cast<size_t>(ch));
}

}  // namespace

// ============================================================================
// gdp_m3_decode_verify_gfx906_impl<L_TOK, STATE_FP16_IO, BETA_SCALE2, IO_BF16, ENABLE_SKETCH>
//   - 1-lane-per-K-col layout (`lane = 0..63 == K`):
//       Each lane holds full column `S[0..31]` in 32 FP32 VGPRs -> 52-56 VGPRs total,
//       4 waves/SIMD = 16 waves/CU, 0 spills!
//   - 8-row interleaved `wave64_sum_to_sgpr_x8` eliminates VALU->DPP->readlane stalls.
//   - 4 heads/workgroup = 256 threads (4 wavefront64s), grid = (24, bucket_batch).
//   - Exact conv_dim = 11,264 [v(9216), k(1536), q(512)] + bit-exact Count-Sketch (m=256).
// ============================================================================
template <int L_TOK, bool STATE_FP16_IO, bool BETA_SCALE2, bool IO_BF16, bool ENABLE_SKETCH>
__device__ __forceinline__ void gdp_m3_decode_verify_gfx906_impl(
    const HostStepMeta* __restrict__ meta,
    const void* __restrict__ qkv_raw,
    const void* __restrict__ z_raw,
    const void* __restrict__ b_raw,
    const void* __restrict__ a_raw,
    const void* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    void* __restrict__ conv_state,
    void* __restrict__ ssm_state,
    void* __restrict__ out_y,
    float* __restrict__ sketch_out,
    float g_lo,
    float g_hi,
    int32_t max_loops) {
  const int b = static_cast<int>(blockIdx.y);
  if (b >= meta->active_batch) {
    return;
  }
  if (meta->active_mask && meta->active_mask[b] == 0) {
    return;
  }

  // Wavefront-64 geometry: 1 head == 1 wavefront64, lane == K column [0..63].
  const int head_in_wg = static_cast<int>(threadIdx.x >> 6);  // 0..3
  const int lane       = static_cast<int>(threadIdx.x & 63);  // 0..63 (K col)
  const int hv         = static_cast<int>(blockIdx.x) * 4 + head_in_wg;  // 0..95

  __shared__ float    s_k[DORY2_GDP_M_HH][DORY2_GDP_DK];          // 768 B
  __shared__ float    s_q[DORY2_GDP_DK];                          // 256 B
  __shared__ float    s_v[4][DORY2_GDP_M_HH][DORY2_GDP_DV];       // 1536 B
  __shared__ float    s_o[4][DORY2_GDP_DV];                       // 512 B
  __shared__ uint32_t s_meta_off[4];
  __shared__ float    s_a_neg[4];
  __shared__ float    s_dt_b[4];
  __shared__ float    s_sketch[DORY2_GDP_SKETCH_DIM];             // 1024 B
  __shared__ uint8_t  s_head_elig[4];

  if (threadIdx.x == 0) {
    const uint32_t slot_id = static_cast<uint32_t>(meta->slot_ids ? meta->slot_ids[b] : b);
    const uint32_t rd_loop = static_cast<uint32_t>(meta->gdp_rd_loop ? meta->gdp_rd_loop[b] : 0);
    const uint32_t wr_loop = static_cast<uint32_t>(meta->gdp_wr_loop ? meta->gdp_wr_loop[b] : 0);
    const uint32_t rd_sl = slot_id * static_cast<uint32_t>(max_loops) + rd_loop;
    const uint32_t wr_sl = slot_id * static_cast<uint32_t>(max_loops) + wr_loop;
    s_meta_off[0] = rd_sl;
    s_meta_off[1] = wr_sl;
    s_meta_off[2] = rd_sl * 3u * static_cast<uint32_t>(DORY2_GDP_CONV_DIM);
    s_meta_off[3] = wr_sl * 3u * static_cast<uint32_t>(DORY2_GDP_CONV_DIM);
  }
  if (lane == 0) {
    s_a_neg[head_in_wg] = -expf(fminf(A_log[hv], kGdpALogMax));
    s_dt_b[head_in_wg]  = dt_bias[hv];
  }
  __syncthreads();

  // 32 FP32 VGPRs/lane: lane k holds S[0..31][k] (100% coalesced 256-B/128-B row loads).
  float S[DORY2_GDP_DV];
  const size_t ssm_head_elems = static_cast<size_t>(DORY2_GDP_DV) * DORY2_GDP_DK;
  {
    const size_t ssm_rd_base =
        (static_cast<size_t>(s_meta_off[0]) * static_cast<size_t>(DORY2_GDP_HV) + static_cast<size_t>(hv)) *
        ssm_head_elems;
    #pragma unroll
    for (int r = 0; r < DORY2_GDP_DV; ++r) {
      S[r] = load_state_elem<STATE_FP16_IO>(
          ssm_state, ssm_rd_base + static_cast<size_t>(r) * DORY2_GDP_DK + static_cast<size_t>(lane));
    }
  }

  const uint16_t* qkv_batch =
      static_cast<const uint16_t*>(qkv_raw) +
      static_cast<size_t>(b) * static_cast<size_t>(L_TOK) * static_cast<size_t>(DORY2_GDP_CONV_DIM);

  #pragma unroll 1
  for (int tok = 0; tok < L_TOK; ++tok) {
    const uint32_t tok_flat = static_cast<uint32_t>(b * L_TOK + tok);
    const size_t c_rd = static_cast<size_t>(s_meta_off[2]);

    // 1. 4-tap depthwise SiLU conv for K (3x64) + Q (64).
    {
      const int hk  = static_cast<int>(blockIdx.x) / 3;
      const int idx = static_cast<int>(threadIdx.x);
      const int ch = (idx < 192)
                         ? (DORY2_GDP_K_OFFSET + (idx >> 6) * DORY2_GDP_KEY_TOTAL + hk * DORY2_GDP_DK + (idx & 63))
                         : (DORY2_GDP_Q_OFFSET + hk * DORY2_GDP_DK + (idx & 63));
      const float x0 = load_conv_tap<IO_BF16>(conv_state, qkv_batch, c_rd, tok - 3, ch);
      const float x1 = load_conv_tap<IO_BF16>(conv_state, qkv_batch, c_rd, tok - 2, ch);
      const float x2 = load_conv_tap<IO_BF16>(conv_state, qkv_batch, c_rd, tok - 1, ch);
      const float x3 = load_conv_tap<IO_BF16>(conv_state, qkv_batch, c_rd, tok,     ch);

      const size_t cw_base = static_cast<size_t>(ch) * 4u;
      const float acc = x0 * load_io_scalar<IO_BF16>(conv_w, cw_base + 0u) +
                        x1 * load_io_scalar<IO_BF16>(conv_w, cw_base + 1u) +
                        x2 * load_io_scalar<IO_BF16>(conv_w, cw_base + 2u) +
                        x3 * load_io_scalar<IO_BF16>(conv_w, cw_base + 3u);
      const float val = d_silu(acc);

      if (idx < 192) {
        s_k[idx >> 6][idx & 63] = val;
      } else {
        s_q[idx & 63] = val;
      }
    }

    // 2. 4-tap depthwise SiLU conv for V (3x32 = 96 elems per head).
    {
      #pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int elem = lane + pass * 64;
        if (elem < 96) {
          const int s_idx = elem >> 5;
          const int v_idx = elem & 31;
          const int ch = DORY2_GDP_V_OFFSET + s_idx * DORY2_GDP_VAL_TOTAL + hv * DORY2_GDP_DV + v_idx;
          const float x0 = load_conv_tap<IO_BF16>(conv_state, qkv_batch, c_rd, tok - 3, ch);
          const float x1 = load_conv_tap<IO_BF16>(conv_state, qkv_batch, c_rd, tok - 2, ch);
          const float x2 = load_conv_tap<IO_BF16>(conv_state, qkv_batch, c_rd, tok - 1, ch);
          const float x3 = load_conv_tap<IO_BF16>(conv_state, qkv_batch, c_rd, tok,     ch);
          const size_t cw_base = static_cast<size_t>(ch) * 4u;
          const float acc = x0 * load_io_scalar<IO_BF16>(conv_w, cw_base + 0u) +
                            x1 * load_io_scalar<IO_BF16>(conv_w, cw_base + 1u) +
                            x2 * load_io_scalar<IO_BF16>(conv_w, cw_base + 2u) +
                            x3 * load_io_scalar<IO_BF16>(conv_w, cw_base + 3u);
          s_v[head_in_wg][s_idx][v_idx] = d_silu(acc);
        }
      }
    }
    __syncthreads();

    // 3. Wavefront-64 L2-normalization of K[0..2] and Q via exact 7-instruction DPP sum!
    {
      float* vec = (head_in_wg < 3) ? s_k[head_in_wg] : s_q;
      const float x   = vec[lane];
      const float ss  = wave64_sum_to_sgpr(x * x);
      const float inv = rsqrtf(ss + kGdpL2Eps) * ((head_in_wg == 3) ? kGdpQkScale : 1.0f);
      vec[lane] = x * inv;
    }
    __syncthreads();

    // 4. Decay alpha applied ONCE per token before M=3 Householder rank-1 updates.
    const float a_val = load_io_scalar<IO_BF16>(a_raw, static_cast<size_t>(tok_flat) * DORY2_GDP_HV + hv);
    const float alpha = expf(fmaxf(kGdpLogGMin, s_a_neg[head_in_wg] * d_softplus(a_val + s_dt_b[head_in_wg])));
    if constexpr (ENABLE_SKETCH) {
      if (lane == 0 && tok == L_TOK - 1) {
        s_head_elig[head_in_wg] = (alpha >= g_lo && alpha <= g_hi) ? 1u : 0u;
      }
    }
    #pragma unroll
    for (int r = 0; r < DORY2_GDP_DV; ++r) {
      S[r] *= alpha;
    }

    // 5. M=3 Householder rank-1 updates with 8-row interleaved `wave64_sum_to_sgpr_x8`
    //    (zero VALU->DPP->readlane s_nop stalls!).
    #pragma unroll 1
    for (int m = 0; m < DORY2_GDP_M_HH; ++m) {
      const float b_val = load_io_scalar<IO_BF16>(
          b_raw, static_cast<size_t>(tok_flat) * DORY2_GDP_B_PROJ_DIM + m * DORY2_GDP_HV + hv);
      const float beta = BETA_SCALE2 ? (2.0f * d_sigmoid(b_val)) : d_sigmoid(b_val);
      const float k_lane_val = s_k[m][lane];

      #pragma unroll
      for (int rb = 0; rb < DORY2_GDP_DV; rb += 8) {
        float prods[8];
        float preds[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          prods[j] = S[rb + j] * k_lane_val;
        }
        wave64_sum_to_sgpr_x8(prods, preds);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float delta = (s_v[head_in_wg][m][rb + j] - preds[j]) * beta;
          S[rb + j] = fmaf(delta, k_lane_val, S[rb + j]);
        }
      }
    }

    // 6. Query readout o = S @ q (8-row interleaved DPP) fused with SiLU(z) gate.
    {
      const float q_lane_val = s_q[lane];
      const size_t z_base = static_cast<size_t>(tok_flat) * DORY2_GDP_VAL_TOTAL + hv * DORY2_GDP_DV;
      #pragma unroll
      for (int rb = 0; rb < DORY2_GDP_DV; rb += 8) {
        float prods[8];
        float o_sgpr[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          prods[j] = S[rb + j] * q_lane_val;
        }
        wave64_sum_to_sgpr_x8(prods, o_sgpr);
        if (lane < 8) {
          const int v_idx = rb + lane;
          const float z_val = load_io_scalar<IO_BF16>(z_raw, z_base + static_cast<size_t>(v_idx));
          // Uniform SGPR array indexed by lane (small unrolled select or lane==j)
          float o_val = o_sgpr[0];
          if (lane == 1) o_val = o_sgpr[1];
          else if (lane == 2) o_val = o_sgpr[2];
          else if (lane == 3) o_val = o_sgpr[3];
          else if (lane == 4) o_val = o_sgpr[4];
          else if (lane == 5) o_val = o_sgpr[5];
          else if (lane == 6) o_val = o_sgpr[6];
          else if (lane == 7) o_val = o_sgpr[7];
          s_o[head_in_wg][v_idx] = o_val * d_silu(z_val);
        }
      }
    }

    __builtin_amdgcn_wave_barrier();

    if (lane < DORY2_GDP_DV) {
      reinterpret_cast<__half*>(out_y)[static_cast<size_t>(tok_flat) * DORY2_GDP_VAL_TOTAL + hv * DORY2_GDP_DV + lane] =
          __float2half_rn(s_o[head_in_wg][lane]);
    }

    if constexpr (L_TOK > 1) {
      __syncthreads();
    }
  }

  // Commit final 3 V conv_state taps race-free.
  {
    const size_t c_rd = static_cast<size_t>(s_meta_off[2]);
    const size_t c_wr = static_cast<size_t>(s_meta_off[3]);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int elem = lane + pass * 64;
      if (elem < 96) {
        const int s_idx = elem >> 5;
        const int v_idx = elem & 31;
        const int ch = DORY2_GDP_V_OFFSET + s_idx * DORY2_GDP_VAL_TOTAL + hv * DORY2_GDP_DV + v_idx;
        const float n0 = load_conv_tap<IO_BF16>(conv_state, qkv_batch, c_rd, L_TOK - 3, ch);
        const float n1 = load_conv_tap<IO_BF16>(conv_state, qkv_batch, c_rd, L_TOK - 2, ch);
        const float n2 = load_conv_tap<IO_BF16>(conv_state, qkv_batch, c_rd, L_TOK - 1, ch);
        store_io_scalar<IO_BF16>(conv_state, c_wr + 0u * DORY2_GDP_CONV_DIM + ch, n0);
        store_io_scalar<IO_BF16>(conv_state, c_wr + 1u * DORY2_GDP_CONV_DIM + ch, n1);
        store_io_scalar<IO_BF16>(conv_state, c_wr + 2u * DORY2_GDP_CONV_DIM + ch, n2);
      }
    }
  }

  // Write updated recurrent state back to wr_loop slot (100% coalesced).
  {
    const size_t ssm_wr_base =
        (static_cast<size_t>(s_meta_off[1]) * static_cast<size_t>(DORY2_GDP_HV) + static_cast<size_t>(hv)) *
        ssm_head_elems;
    #pragma unroll
    for (int r = 0; r < DORY2_GDP_DV; ++r) {
      store_state_elem<STATE_FP16_IO>(
          ssm_state, ssm_wr_base + static_cast<size_t>(r) * DORY2_GDP_DK + static_cast<size_t>(lane), S[r]);
    }
  }

  // Optional Axis-1 Fused Count-Sketch (m=256 FP32) epilogue directly from register-resident S[32].
  // Uses dory2_gdp_sketch_mix32_key() matching cuda_l4/include/dory_l4_abi.h bit-for-bit!
  if constexpr (ENABLE_SKETCH) {
    const uint32_t ep_tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t ep_bx  = static_cast<uint32_t>(blockIdx.x);
    const uint32_t ep_by  = static_cast<uint32_t>(blockIdx.y);

    s_sketch[ep_tid] = 0.0f;
    __syncthreads();
    const uint32_t any_elig =
        static_cast<uint32_t>(s_head_elig[0] | s_head_elig[1] | s_head_elig[2] | s_head_elig[3]);
    if (any_elig != 0u) {
      const uint32_t ep_h = ep_tid >> 6;
      if (s_head_elig[ep_h] != 0u) {
        const uint32_t ep_col = ep_tid & 63u;
        const uint32_t ep_hv  = ep_bx * 4u + ep_h;
        const uint32_t base_hc = (ep_hv << 11) | ep_col;
        #pragma unroll
        for (uint32_t r = 0; r < DORY2_GDP_DV; ++r) {
          const uint32_t h = dory2_gdp_sketch_mix32_key(base_hc | (r << 6));
          const float signed_val = __uint_as_float(__float_as_uint(S[r]) ^ (h & 0x80000000u));
          atomicAdd(&s_sketch[h & 255u], signed_val);
        }
      }
      __syncthreads();
      const float acc = s_sketch[ep_tid];
      if (acc != 0.0f) {
        atomicAdd(sketch_out + static_cast<size_t>(ep_by) * DORY2_GDP_SKETCH_DIM + ep_tid, acc);
      }
    }
  } else {
    (void)s_sketch;
    (void)s_head_elig;
    (void)sketch_out;
    (void)g_lo;
    (void)g_hi;
  }
}

template <int L_TOK, bool STATE_FP16_IO, bool BETA_SCALE2, bool IO_BF16, bool ENABLE_SKETCH>
__global__ void __launch_bounds__(256, 4) gdp_m3_decode_verify_gfx906_kernel(
    const HostStepMeta* __restrict__ meta,
    const void* __restrict__ qkv_raw,
    const void* __restrict__ z_raw,
    const void* __restrict__ b_raw,
    const void* __restrict__ a_raw,
    const void* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    void* __restrict__ conv_state,
    void* __restrict__ ssm_state,
    void* __restrict__ out_y,
    float* __restrict__ sketch_out,
    float g_lo,
    float g_hi,
    int32_t max_loops) {
  gdp_m3_decode_verify_gfx906_impl<L_TOK, STATE_FP16_IO, BETA_SCALE2, IO_BF16, ENABLE_SKETCH>(
      meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias,
      conv_state, ssm_state, out_y, sketch_out, g_lo, g_hi, max_loops);
}

// ============================================================================
// Single-Wave64 `M=3 TreeWY (N <= 16)` Speculative Tree Verification Kernel
//   - Grid: (H_v = 96, batch), Block: 64 threads (1 single-wave64 WG per V-head!)
//   - ZERO `s_barrier` (`__syncthreads()`) anywhere in the kernel!
//   - LDS contains ONLY:
//       * `s_T[3*MAX_N][T_STRIDE]`: stride-49 at N=16 (9.19 KiB), stride-37 at N=12 (5.20 KiB)
//       * `s_V[3*MAX_N][32]`:       6.00 KiB at N=16
//       Total at N=16 = 15.19 KiB -> 4 WGs/CU = 60.75 KiB <= 64 KB LDS!
//   - `K` (96 KiB) stays L2-resident (never staged in LDS!).
//   - Mathematically exact for arbitrary branching trees `parent[t] < t` AND
//     sequential chains, with bit-exact `m=256` Count-Sketch epilogue.
// ============================================================================
template <int MAX_N, int T_STRIDE, bool ENABLE_SKETCH>
__global__ void __launch_bounds__(64, 4) gdp_m3_treewy_gfx906_kernel(
    const Dory2GdpTreeDescriptor* __restrict__ d_tree,
    const float* __restrict__                  k_l2,
    const float* __restrict__                  q_l2,
    const float* __restrict__                  v_in,
    const float* __restrict__                  alpha_in,
    const float* __restrict__                  beta_in,
    const float* __restrict__                  z_gate,
    float* __restrict__                        ssm_state,
    float* __restrict__                        out_y,
    float* __restrict__                        sketch_out,
    float                                      g_lo,
    float                                      g_hi) {
  constexpr int kMaxSteps = MAX_N * DORY2_GDP_M_HH;  // 48 (N=16) or 36 (N=12)
  static_assert((MAX_N == 16 && T_STRIDE == 49) || (MAX_N == 12 && T_STRIDE == 37),
                "TreeWY T stride must be 49 (N=16) or 37 (N=12)");

  // ONLY T + V in LDS (15.19 KiB at N=16 -> 4 WGs/CU = 60.75 KiB <= 64 KB LDS).
  __shared__ float s_T[kMaxSteps][T_STRIDE];
  __shared__ float s_V[kMaxSteps][DORY2_GDP_DV];

  const int hv   = static_cast<int>(blockIdx.x);   // 0..95
  const int b    = static_cast<int>(blockIdx.y);   // 0..B-1
  const int hk   = hv / DORY2_GDP_G_PER_K;         // 0..7
  const int lane = static_cast<int>(threadIdx.x);  // 0..63 (K column)

  const Dory2GdpTreeDescriptor tree = d_tree[b];
  const int N = (tree.num_tokens <= MAX_N) ? tree.num_tokens : MAX_N;
  if (N <= 0) return;
  const int num_steps = N * DORY2_GDP_M_HH;
  const int commit_tok = (tree.commit_token >= 0 && tree.commit_token < N) ? tree.commit_token : (N - 1);

  // Precompute ancestor bitmasks and cumulative log-decay along each tree path.
  uint16_t anc_mask[MAX_N];
  float    log_gamma[MAX_N];
  float    tok_alpha[MAX_N];
  const size_t alpha_base = (static_cast<size_t>(b) * DORY2_GDP_HV + hv) * MAX_N;
  for (int t = 0; t < N; ++t) {
    const float a = alpha_in[alpha_base + t];
    tok_alpha[t] = a;
    const float la = logf(fmaxf(a, 1.0e-30f));
    const int p = tree.parent[t];
    if (p < 0 || p >= t) {
      anc_mask[t]  = static_cast<uint16_t>(1u << t);
      log_gamma[t] = la;
    } else {
      anc_mask[t]  = static_cast<uint16_t>(anc_mask[p] | (1u << t));
      log_gamma[t] = log_gamma[p] + la;
    }
  }

  // Load initial recurrent state S_init[32][64] into 32 VGPRs/lane (lane == K col).
  float S[DORY2_GDP_DV];
  const size_t ssm_base =
      (static_cast<size_t>(b) * DORY2_GDP_HV + hv) * (DORY2_GDP_DV * DORY2_GDP_DK);
  #pragma unroll
  for (int r = 0; r < DORY2_GDP_DV; ++r) {
    S[r] = ssm_state[ssm_base + static_cast<size_t>(r) * DORY2_GDP_DK + lane];
  }

  const size_t k_head_base = (static_cast<size_t>(b) * DORY2_GDP_HK + hk) * (kMaxSteps * DORY2_GDP_DK);
  const size_t q_head_base = (static_cast<size_t>(b) * DORY2_GDP_HK + hk) * (MAX_N * DORY2_GDP_DK);
  const size_t v_head_base = (static_cast<size_t>(b) * DORY2_GDP_HV + hv) * (kMaxSteps * DORY2_GDP_DV);
  const size_t beta_base   = (static_cast<size_t>(b) * DORY2_GDP_HV + hv) * kMaxSteps;

  // Stage 1: Compute RHS B[i, v] = beta_i * (v_i - Gamma_{t(i)} * (S_init @ k_i)) into s_V[i][0..31].
  // Uses 8-row interleaved `wave64_sum_to_sgpr_x8` on register-resident S and L2-resident K!
  for (int i = 0; i < num_steps; ++i) {
    const int ti = i / DORY2_GDP_M_HH;
    const float ki = k_l2[k_head_base + static_cast<size_t>(i) * DORY2_GDP_DK + lane];
    const float bi = beta_in[beta_base + i];
    const float gi = expf(log_gamma[ti]);

    #pragma unroll
    for (int rb = 0; rb < DORY2_GDP_DV; rb += 8) {
      float prods[8];
      float sk[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        prods[j] = S[rb + j] * ki;
      }
      wave64_sum_to_sgpr_x8(prods, sk);
      if (lane < 8) {
        const int v_idx = rb + lane;
        const float v_orig = v_in[v_head_base + static_cast<size_t>(i) * DORY2_GDP_DV + v_idx];
        float sk_v = sk[0];
        if (lane == 1) sk_v = sk[1];
        else if (lane == 2) sk_v = sk[2];
        else if (lane == 3) sk_v = sk[3];
        else if (lane == 4) sk_v = sk[4];
        else if (lane == 5) sk_v = sk[5];
        else if (lane == 6) sk_v = sk[6];
        else if (lane == 7) sk_v = sk[7];
        s_V[i][v_idx] = bi * (v_orig - gi * sk_v);
      }
    }
  }
  __builtin_amdgcn_wave_barrier();

  // Stage 2: Build exact unit lower-triangular TreeWY inverse `T = (I + A)^{-1}` in `s_T`.
  //   A_{i, j} = beta_i * exp(log_gamma[t(i)] - log_gamma[t(j)]) * (k_j . k_i)  for j < i (ancestor)
  //   Row i of T: T_{i, i} = 1; T_{i, c} = -sum_{c <= r < i} A_{i, r} * T_{r, c}
  for (int i = 0; i < num_steps; ++i) {
    const int ti = i / DORY2_GDP_M_HH;
    const uint16_t mask_ti = anc_mask[ti];
    const float ki = k_l2[k_head_base + static_cast<size_t>(i) * DORY2_GDP_DK + lane];
    const float bi = beta_in[beta_base + i];

    // Zero row i of s_T and set diagonal T[i][i] = 1.0f.
    if (lane < num_steps) {
      s_T[i][lane] = (lane == i) ? 1.0f : 0.0f;
    }
    __builtin_amdgcn_wave_barrier();

    // Compute strict-ancestor couplings A[i, r] and update T[i, c] in parallel across lanes c < i.
    for (int r = 0; r < i; ++r) {
      const int tr = r / DORY2_GDP_M_HH;
      if (((mask_ti >> tr) & 1u) == 0u) continue;
      const float kr = k_l2[k_head_base + static_cast<size_t>(r) * DORY2_GDP_DK + lane];
      const float dot_kr_ki = wave64_sum_to_sgpr(kr * ki);
      const float gamma_ir = (ti == tr) ? 1.0f : expf(log_gamma[ti] - log_gamma[tr]);
      const float a_ir = bi * gamma_ir * dot_kr_ki;
      if (lane <= r) {
        s_T[i][lane] = fmaf(-a_ir, s_T[r][lane], s_T[i][lane]);
      }
    }
    __builtin_amdgcn_wave_barrier();
  }

  // Stage 3: Solve U = T * B in-place in `s_V` (reverse order i = num_steps-1 .. 0 so B[j] stays live!).
  // Each lane 0..31 owns one V-dimension v_idx -> 32 active lanes, zero extra LDS!
  for (int i = num_steps - 1; i >= 0; --i) {
    if (lane < DORY2_GDP_DV) {
      float acc = s_V[i][lane];  // T[i][i] == 1
      for (int j = 0; j < i; ++j) {
        const float tij = s_T[i][j];
        if (tij != 0.0f) {
          acc = fmaf(tij, s_V[j][lane], acc);
        }
      }
      s_V[i][lane] = acc;
    }
    __builtin_amdgcn_wave_barrier();
  }

  // Stage 4: Compute outputs o_t = Gamma_t * (S_init @ q_t) + sum_{j <= 3t+2, j anc t} gamma_{t,j} * (k_j . q_t) * U_j.
  const size_t y_base = (static_cast<size_t>(b) * DORY2_GDP_HV + hv) * (MAX_N * DORY2_GDP_DV);
  for (int t = 0; t < N; ++t) {
    const float qt = q_l2[q_head_base + static_cast<size_t>(t) * DORY2_GDP_DK + lane];
    const float gt = expf(log_gamma[t]);
    const uint16_t mask_t = anc_mask[t];

    // Base contribution from S_init @ q_t (computed via 8-row interleaved DPP, stored in local temp via s_T[0]).
    #pragma unroll
    for (int rb = 0; rb < DORY2_GDP_DV; rb += 8) {
      float prods[8];
      float sq[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        prods[j] = S[rb + j] * qt;
      }
      wave64_sum_to_sgpr_x8(prods, sq);
      if (lane < 8) {
        float sq_v = sq[0];
        if (lane == 1) sq_v = sq[1];
        else if (lane == 2) sq_v = sq[2];
        else if (lane == 3) sq_v = sq[3];
        else if (lane == 4) sq_v = sq[4];
        else if (lane == 5) sq_v = sq[5];
        else if (lane == 6) sq_v = sq[6];
        else if (lane == 7) sq_v = sq[7];
        // Reuse s_T[0][0..31] as scratch accumulator now that T solve is complete!
        s_T[0][rb + lane] = gt * sq_v;
      }
    }
    __builtin_amdgcn_wave_barrier();

    const int max_j = (t + 1) * DORY2_GDP_M_HH;
    for (int j = 0; j < max_j; ++j) {
      const int tj = j / DORY2_GDP_M_HH;
      if (((mask_t >> tj) & 1u) == 0u) continue;
      const float kj = k_l2[k_head_base + static_cast<size_t>(j) * DORY2_GDP_DK + lane];
      const float dot_kj_qt = wave64_sum_to_sgpr(kj * qt);
      const float gamma_tj = (t == tj) ? 1.0f : expf(log_gamma[t] - log_gamma[tj]);
      const float coeff = gamma_tj * dot_kj_qt;
      if (lane < DORY2_GDP_DV) {
        s_T[0][lane] = fmaf(coeff, s_V[j][lane], s_T[0][lane]);
      }
    }
    __builtin_amdgcn_wave_barrier();

    if (lane < DORY2_GDP_DV) {
      float y_val = s_T[0][lane];
      if (z_gate != nullptr) {
        const float z_val = z_gate[y_base + static_cast<size_t>(t) * DORY2_GDP_DV + lane];
        y_val *= d_silu(z_val);
      }
      out_y[y_base + static_cast<size_t>(t) * DORY2_GDP_DV + lane] = y_val;
    }
    __builtin_amdgcn_wave_barrier();
  }

  // Stage 5: Commit final recurrent state along accepted path ending at `commit_tok`.
  {
    const float g_commit = expf(log_gamma[commit_tok]);
    const uint16_t mask_c = anc_mask[commit_tok];
    #pragma unroll
    for (int r = 0; r < DORY2_GDP_DV; ++r) {
      S[r] *= g_commit;
    }
    const int max_j = (commit_tok + 1) * DORY2_GDP_M_HH;
    for (int j = 0; j < max_j; ++j) {
      const int tj = j / DORY2_GDP_M_HH;
      if (((mask_c >> tj) & 1u) == 0u) continue;
      const float kj = k_l2[k_head_base + static_cast<size_t>(j) * DORY2_GDP_DK + lane];
      const float gamma_cj = (commit_tok == tj) ? 1.0f : expf(log_gamma[commit_tok] - log_gamma[tj]);
      const float kj_scaled = gamma_cj * kj;
      #pragma unroll
      for (int r = 0; r < DORY2_GDP_DV; ++r) {
        S[r] = fmaf(s_V[j][r], kj_scaled, S[r]);
      }
    }
    #pragma unroll
    for (int r = 0; r < DORY2_GDP_DV; ++r) {
      ssm_state[ssm_base + static_cast<size_t>(r) * DORY2_GDP_DK + lane] = S[r];
    }
  }

  // Stage 6: Optional Axis-1 bit-exact Count-Sketch (m=256) epilogue (cross-ABI with cuda_l4).
  if constexpr (ENABLE_SKETCH) {
    const float a_commit = tok_alpha[commit_tok];
    if (a_commit >= g_lo && a_commit <= g_hi) {
      const uint32_t base_hc = (static_cast<uint32_t>(hv) << 11) | static_cast<uint32_t>(lane);
      float* dst_sketch = sketch_out + static_cast<size_t>(b) * DORY2_GDP_SKETCH_DIM;
      #pragma unroll
      for (uint32_t r = 0; r < DORY2_GDP_DV; ++r) {
        const uint32_t h = dory2_gdp_sketch_mix32_key(base_hc | (r << 6));
        const float signed_val = __uint_as_float(__float_as_uint(S[r]) ^ (h & 0x80000000u));
        atomicAdd(dst_sketch + (h & 255u), signed_val);
      }
    }
  } else {
    (void)sketch_out;
    (void)g_lo;
    (void)g_hi;
  }
}

// ============================================================================
// gdp_group_rmsnorm_384_and_kq_shift_gfx906_kernel:
//   Exact Dory 2.0 gated group RMSNorm (group_size = 384 = 12 value heads x 32 dims)
//   + race-free K/Q conv_state shift (1 WG per (hk, b)).
// ============================================================================
template <bool IO_BF16>
__global__ void __launch_bounds__(256, 4) gdp_group_rmsnorm_384_and_kq_shift_gfx906_kernel(
    const HostStepMeta* __restrict__ meta,
    const void* __restrict__ qkv_raw,
    const void* __restrict__ norm_w,
    void* __restrict__ conv_state,
    void* __restrict__ out_y,
    int32_t l_tok,
    int32_t max_loops) {
  const int hk  = static_cast<int>(blockIdx.x);
  const int b   = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (b >= meta->active_batch) return;
  if (meta->active_mask && meta->active_mask[b] == 0) return;

  __shared__ float s_wave[4];
  const int lane = tid & 63;
  const int wid  = tid >> 6;

  const int g_base = hk * DORY2_GDP_GROUP_NORM_SZ;
  for (int tok = 0; tok < l_tok; ++tok) {
    const size_t row_off = (static_cast<size_t>(b) * l_tok + tok) * DORY2_GDP_VAL_TOTAL + g_base;
    const __half* y_in_f16 = static_cast<const __half*>(out_y);
    const float v0 = __half2float(y_in_f16[row_off + tid]);
    float ss = v0 * v0;
    float v1 = 0.0f;
    if (tid + 256 < DORY2_GDP_GROUP_NORM_SZ) {
      v1 = __half2float(y_in_f16[row_off + tid + 256]);
      ss = fmaf(v1, v1, ss);
    }
    ss = wave64_sum_to_sgpr(ss);
    if (lane == 0) s_wave[wid] = ss;
    __syncthreads();
    if (tid == 0) {
      const float total = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
      s_wave[0] = rsqrtf(total * (1.0f / static_cast<float>(DORY2_GDP_GROUP_NORM_SZ)) + kGdpRmsEps);
    }
    __syncthreads();
    const float inv_rms = s_wave[0];
    store_io_scalar<IO_BF16>(out_y, row_off + tid, v0 * inv_rms * load_io_scalar<IO_BF16>(norm_w, g_base + tid));
    if (tid + 256 < DORY2_GDP_GROUP_NORM_SZ) {
      store_io_scalar<IO_BF16>(
          out_y, row_off + tid + 256, v1 * inv_rms * load_io_scalar<IO_BF16>(norm_w, g_base + tid + 256));
    }
    if (tok + 1 < l_tok) __syncthreads();
  }

  const int slot_id = meta->slot_ids ? meta->slot_ids[b] : b;
  const int rd_loop = meta->gdp_rd_loop ? meta->gdp_rd_loop[b] : 0;
  const int wr_loop = meta->gdp_wr_loop ? meta->gdp_wr_loop[b] : 0;
  const size_t c_rd = (static_cast<size_t>(slot_id) * static_cast<size_t>(max_loops) + static_cast<size_t>(rd_loop)) *
                      3u * static_cast<size_t>(DORY2_GDP_CONV_DIM);
  const size_t c_wr = (static_cast<size_t>(slot_id) * static_cast<size_t>(max_loops) + static_cast<size_t>(wr_loop)) *
                      3u * static_cast<size_t>(DORY2_GDP_CONV_DIM);
  const uint16_t* qkv_batch =
      static_cast<const uint16_t*>(qkv_raw) +
      static_cast<size_t>(b) * static_cast<size_t>(l_tok) * static_cast<size_t>(DORY2_GDP_CONV_DIM);

  const int ch = (tid < 192)
                     ? (DORY2_GDP_K_OFFSET + (tid >> 6) * DORY2_GDP_KEY_TOTAL + hk * DORY2_GDP_DK + (tid & 63))
                     : (DORY2_GDP_Q_OFFSET + hk * DORY2_GDP_DK + (tid & 63));
  const float n0 = load_conv_tap<IO_BF16>(conv_state, qkv_batch, c_rd, l_tok - 3, ch);
  const float n1 = load_conv_tap<IO_BF16>(conv_state, qkv_batch, c_rd, l_tok - 2, ch);
  const float n2 = load_conv_tap<IO_BF16>(conv_state, qkv_batch, c_rd, l_tok - 1, ch);
  store_io_scalar<IO_BF16>(conv_state, c_wr + 0u * DORY2_GDP_CONV_DIM + ch, n0);
  store_io_scalar<IO_BF16>(conv_state, c_wr + 1u * DORY2_GDP_CONV_DIM + ch, n1);
  store_io_scalar<IO_BF16>(conv_state, c_wr + 2u * DORY2_GDP_CONV_DIM + ch, n2);
}

// ============================================================================
// compact_active_slots_gfx906_kernel: Wavefront-64 64-bit __ballot + __popcll
//   CHASE active-token compaction for bucket_batch <= 256.
// ============================================================================
__global__ void __launch_bounds__(256, 4) compact_active_slots_gfx906_kernel(
    const int32_t* __restrict__ active_mask,
    uint32_t* __restrict__ compact_indices,
    int32_t* __restrict__ compact_count,
    int32_t bucket_batch) {
  __shared__ int32_t wave_totals[4];
  __shared__ int32_t wave_offsets[4];

  const int tid     = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane    = tid & 63;

  const bool is_active = (tid < bucket_batch) && (active_mask[tid] != 0);
  const uint64_t ballot = __ballot(is_active);
  const uint64_t low_mask = (lane == 0) ? 0ull : ((1ull << lane) - 1ull);
  const int lane_rank = static_cast<int>(__popcll(ballot & low_mask));

  if (lane == 0) {
    wave_totals[wave_id] = static_cast<int>(__popcll(ballot));
  }
  __syncthreads();

  if (tid == 0) {
    int sum = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      wave_offsets[w] = sum;
      sum += wave_totals[w];
    }
    compact_count[0] = sum;
  }
  __syncthreads();

  if (is_active) {
    compact_indices[wave_offsets[wave_id] + lane_rank] = static_cast<uint32_t>(tid);
  }
}

}  // namespace dory_gfx906

// ============================================================================
// C ABI Entry Points (matching hip_gfx906/include/dory_gfx906_abi.h)
// ============================================================================
extern "C" {

int32_t dory_gfx906_gdp_m3_decode_verify_sketch(
    const HostStepMeta* d_meta,
    const void*         qkv_raw,
    const void*         z_raw,
    const void*         b_raw,
    const void*         a_raw,
    const void*         conv_w,
    const float*        A_log,
    const float*        dt_bias,
    const void*         norm_w,
    void*               conv_state,
    void*               ssm_state,
    void*               out_y,
    float*              sketch_out,
    float               g_lo,
    float               g_hi,
    int32_t             bucket_batch,
    int32_t             l_tok,
    int32_t             max_loops,
    int32_t             state_fp16_io,
    int32_t             beta_scale2,
    int32_t             io_bf16,
    void*               hip_stream) {
  if (!d_meta || !qkv_raw || !z_raw || !b_raw || !a_raw || !conv_w ||
      !A_log || !dt_bias || !norm_w || !conv_state || !ssm_state || !out_y) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  if (bucket_batch <= 0 || max_loops < 1 || max_loops > DORY2_MAX_LOOPS) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }

  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  dim3 grid(DORY2_GDP_HV / 4, static_cast<unsigned int>(bucket_batch), 1);
  dim3 block(256, 1, 1);

  const bool enable_sketch = (sketch_out != nullptr);
  const bool fp16_state    = (state_fp16_io != 0);
  const bool scale2        = (beta_scale2 != 0);
  const bool bf16_io       = (io_bf16 != 0);

  auto dispatch_cfg = [&]<int L, bool BF16, bool SKETCH>() {
    if (!fp16_state && !scale2) {
      hipLaunchKernelGGL(
          (dory_gfx906::gdp_m3_decode_verify_gfx906_kernel<L, false, false, BF16, SKETCH>),
          grid, block, 0, stream,
          d_meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias,
          conv_state, ssm_state, out_y, sketch_out, g_lo, g_hi, max_loops);
    } else if (fp16_state && !scale2) {
      hipLaunchKernelGGL(
          (dory_gfx906::gdp_m3_decode_verify_gfx906_kernel<L, true, false, BF16, SKETCH>),
          grid, block, 0, stream,
          d_meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias,
          conv_state, ssm_state, out_y, sketch_out, g_lo, g_hi, max_loops);
    } else if (!fp16_state && scale2) {
      hipLaunchKernelGGL(
          (dory_gfx906::gdp_m3_decode_verify_gfx906_kernel<L, false, true, BF16, SKETCH>),
          grid, block, 0, stream,
          d_meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias,
          conv_state, ssm_state, out_y, sketch_out, g_lo, g_hi, max_loops);
    } else {
      hipLaunchKernelGGL(
          (dory_gfx906::gdp_m3_decode_verify_gfx906_kernel<L, true, true, BF16, SKETCH>),
          grid, block, 0, stream,
          d_meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias,
          conv_state, ssm_state, out_y, sketch_out, g_lo, g_hi, max_loops);
    }
  };

  auto dispatch_l = [&]<int L>() {
    if (bf16_io) {
      if (enable_sketch) dispatch_cfg.template operator()<L, true, true>();
      else               dispatch_cfg.template operator()<L, true, false>();
    } else {
      if (enable_sketch) dispatch_cfg.template operator()<L, false, true>();
      else               dispatch_cfg.template operator()<L, false, false>();
    }
  };

  int32_t eff_l = 1;
  if (l_tok <= 1) {
    eff_l = 1;
    dispatch_l.template operator()<1>();
  } else if (l_tok == 2) {
    eff_l = 2;
    dispatch_l.template operator()<2>();
  } else if (l_tok == 4) {
    eff_l = 4;
    dispatch_l.template operator()<4>();
  } else {
    eff_l = 8;
    dispatch_l.template operator()<8>();
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return static_cast<int32_t>(err);

  dim3 grid_norm(DORY2_GDP_HK, static_cast<unsigned int>(bucket_batch), 1);
  if (bf16_io) {
    hipLaunchKernelGGL(
        (dory_gfx906::gdp_group_rmsnorm_384_and_kq_shift_gfx906_kernel<true>),
        grid_norm, block, 0, stream,
        d_meta, qkv_raw, norm_w, conv_state, out_y, eff_l, max_loops);
  } else {
    hipLaunchKernelGGL(
        (dory_gfx906::gdp_group_rmsnorm_384_and_kq_shift_gfx906_kernel<false>),
        grid_norm, block, 0, stream,
        d_meta, qkv_raw, norm_w, conv_state, out_y, eff_l, max_loops);
  }
  return static_cast<int32_t>(hipGetLastError());
}

int32_t dory_gfx906_gdp_m3_treewy(
    const Dory2GdpTreeDescriptor* d_tree,
    const float*                  k_l2,
    const float*                  q_l2,
    const float*                  v_in,
    const float*                  alpha_in,
    const float*                  beta_in,
    const float*                  z_gate,
    float*                        ssm_state,
    float*                        out_y,
    float*                        sketch_out,
    float                         g_lo,
    float                         g_hi,
    int32_t                       batch,
    int32_t                       max_n,
    void*                         hip_stream) {
  if (!d_tree || !k_l2 || !q_l2 || !v_in || !alpha_in || !beta_in || !ssm_state || !out_y || batch <= 0) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  if (max_n != 12 && max_n != 16) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }

  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const dim3 grid(DORY2_GDP_HV, static_cast<unsigned int>(batch), 1u);
  const dim3 block(64u, 1u, 1u);  // Single-wave64 WG per V-head (96 WGs/layer, zero s_barrier)
  const bool enable_sketch = (sketch_out != nullptr);

  if (max_n == 12) {
    if (enable_sketch) {
      hipLaunchKernelGGL(
          (dory_gfx906::gdp_m3_treewy_gfx906_kernel<12, DORY2_GDP_TREE_T_STRIDE_12, true>),
          grid, block, 0, stream,
          d_tree, k_l2, q_l2, v_in, alpha_in, beta_in, z_gate, ssm_state, out_y, sketch_out, g_lo, g_hi);
    } else {
      hipLaunchKernelGGL(
          (dory_gfx906::gdp_m3_treewy_gfx906_kernel<12, DORY2_GDP_TREE_T_STRIDE_12, false>),
          grid, block, 0, stream,
          d_tree, k_l2, q_l2, v_in, alpha_in, beta_in, z_gate, ssm_state, out_y, sketch_out, g_lo, g_hi);
    }
  } else {
    if (enable_sketch) {
      hipLaunchKernelGGL(
          (dory_gfx906::gdp_m3_treewy_gfx906_kernel<16, DORY2_GDP_TREE_T_STRIDE_16, true>),
          grid, block, 0, stream,
          d_tree, k_l2, q_l2, v_in, alpha_in, beta_in, z_gate, ssm_state, out_y, sketch_out, g_lo, g_hi);
    } else {
      hipLaunchKernelGGL(
          (dory_gfx906::gdp_m3_treewy_gfx906_kernel<16, DORY2_GDP_TREE_T_STRIDE_16, false>),
          grid, block, 0, stream,
          d_tree, k_l2, q_l2, v_in, alpha_in, beta_in, z_gate, ssm_state, out_y, sketch_out, g_lo, g_hi);
    }
  }
  return static_cast<int32_t>(hipGetLastError());
}

int32_t dory_gfx906_compact_active_slots(
    const int32_t* active_mask,
    uint32_t*      compact_indices,
    int32_t*       compact_count,
    int32_t        bucket_batch,
    void*          hip_stream) {
  if (!active_mask || !compact_indices || !compact_count || bucket_batch <= 0 || bucket_batch > 256) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  hipLaunchKernelGGL(
      dory_gfx906::compact_active_slots_gfx906_kernel,
      dim3(1, 1, 1), dim3(256, 1, 1), 0, stream,
      active_mask, compact_indices, compact_count, bucket_batch);
  return static_cast<int32_t>(hipGetLastError());
}

}  // extern "C"
