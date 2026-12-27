// AMD Radeon Pro VII (gfx906 / Vega 20, wavefront64) Four-Zone NoPE
// FlashAttention-2, FlashDecoding & Co-located 24-Head SVD-512 Q8_0 Latent Attention.
//
// Model Geometry (Dory 2.0 4B):
//   - H_q = 24, H_kv = 8 (3:1 GQA), D = 128, NoPE (zero RoPE), no QK-norm
//   - scale = 1 / sqrt(128) = 0.08838834764831845f
//
// Architectural Highlights:
//   1. Four-Zone NoPE KV inside deterministic FP32 online-softmax (m, l, O):
//        - Zone 1: S = 32 exact BF16 attention sinks
//        - Zone 2: Canonical shared prefix P (exact BF16)
//        - Zone 3: Compressed private history (Q4_0_Rot / Q8_0 / SVD-512 Q8_0)
//                  via `__builtin_nontemporal_load`
//        - Zone 4: W_ver = 64 exact BF16 tail
//   2. XOR-Swizzled LDS Tiles `(c ^ (r & 7)) * 16 B` (zero +16 B padding):
//        - Narrow verify tile: Br=16, Bc=32 (3:1 GQA, 20 KiB -> 3 WGs/CU)
//        - 32K-48K prefill tile: Br=32, Bc=32 (v_dot4_i32_i8 INT8 QK^T + FP16 PV,
//          30.25 KiB -> 2 WGs/CU)
//   3. 60-CU Wave Scheduler (`dory2_gfx906_flash_split_k`):
//        - B=1 -> split_k=15 (120 WGs = 100% CU utilization)
//        - B=8 -> split_k=2; B=16/32/45 -> split_k=1 (B=45 -> 360 WGs = 6.0 exact waves)
//        - Deterministic fixed-order Stage-2 LSE combine (ZERO atomics!)
//   4. Wavefront64 Q8_0 half-wave dot product:
//        - 1 half-wave (32 lanes) = 1 KV token (32 x 4 int8 = 128)
//        - 3 DPP steps (quad_perm 0x0B1, quad_perm 0x04E, row_shr:4 0x114) +
//          2 `ds_swizzle_b32` butterflies (0x201F XOR 8, 0x401F XOR 16), zero __syncthreads()!
//   5. Co-located 24-head SVD-512 Q8_0 latent attention:
//        - 4 waves x 6 Q heads/wave = 24 Q heads in 1 WG (256 threads)
//        - Bc=16 double-buffered (12.75 KiB Q_lat + 17.00 KiB C_tile = 29.75 KiB <= 64 KB LDS,
//          2 WGs/CU = 59.50 KiB), `v_dot4_i32_i8` Q_lat @ c_t^T, split_k=15 at B=1.
//
// Precision-strict: compiled with -fno-fast-math, ZERO rocBLAS / Tensile dependencies.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "dory_gfx906_abi.h"

namespace dory_gfx906 {

namespace {

constexpr float kNoPeAttnScale = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr float kNegInf        = -3.402823466e+38f;
constexpr int   kHeadDim       = DORY2_GQA_HEAD_DIM;    // 128
constexpr int   kGroupSizeGqa  = DORY2_GQA_GROUP_SIZE;  // 3
constexpr int   kNumQHeads     = DORY2_GQA_N_HEADS;     // 24
constexpr int   kNumKvHeads    = DORY2_GQA_N_KV_HEADS;  // 8
constexpr int   kSvdRank       = DORY2_NOPE_SVD_RANK;   // 512
constexpr int   kSvdGroups     = DORY2_NOPE_SVD_Q8_GROUPS; // 16
constexpr int   kSvdBc         = 16;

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

__device__ __forceinline__ uint32_t nt_load_u32(const uint32_t* ptr) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
  return __builtin_nontemporal_load(ptr);
#else
  return *ptr;
#endif
}

__device__ __forceinline__ uint16_t nt_load_u16(const uint16_t* ptr) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
  return __builtin_nontemporal_load(ptr);
#else
  return *ptr;
#endif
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

template <int XOR_MASK>
__device__ __forceinline__ float ds_swizzle_xor_f32(float src) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
  // ds_swizzle_b32 bit-mode: offset = (XOR_MASK << 10) | 0x1F (32-lane half-wave XOR).
  constexpr int kOffset = (XOR_MASK << 10) | 0x1F;
  return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(src), kOffset));
#else
  return __shfl_xor(src, XOR_MASK, 32);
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
// Wavefront64 Half-Wave (32-lane) Dot Product Reduction:
//   3 DPP steps + 2 `ds_swizzle_b32` butterflies, ZERO `__syncthreads()`!
//   - Half-wave 0 (lanes 0..31)  -> complete sum in lane 31 (read via readlane(31))
//   - Half-wave 1 (lanes 32..63) -> complete sum in lane 63 (read via readlane(63))
// ============================================================================
__device__ __forceinline__ float halfwave32_sum_dpp_swizzle(float v) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
  v += dpp_f32<0x0B1, 0xf, 0xf>(v);   // DPP 1: quad_perm [1,0,3,2] (XOR 1)
  v += dpp_f32<0x04E, 0xf, 0xf>(v);   // DPP 2: quad_perm [2,3,0,1] (XOR 2)
  v += dpp_f32<0x114, 0xf, 0xf>(v);   // DPP 3: row_shr:4 (stride 4)
  v += ds_swizzle_xor_f32<8>(v);      // ds_swizzle_b32 butterfly 1: XOR 8  (0x201F)
  v += ds_swizzle_xor_f32<16>(v);     // ds_swizzle_b32 butterfly 2: XOR 16 (0x401F)
  return v;
#else
  v += __shfl_xor(v, 16, 32);
  v += __shfl_xor(v, 8, 32);
  v += __shfl_xor(v, 4, 32);
  v += __shfl_xor(v, 2, 32);
  v += __shfl_xor(v, 1, 32);
  return v;
#endif
}

// Full 64-lane wavefront reduction to SGPR (exact 7-instruction DPP).
__device__ __forceinline__ float wave64_sum_to_sgpr(float x) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
  x += dpp_f32<0x111, 0xf, 0xf>(x);
  x += dpp_f32<0x112, 0xf, 0xf>(x);
  x += dpp_f32<0x114, 0xf, 0xf>(x);
  x += dpp_f32<0x118, 0xf, 0xf>(x);
  x += dpp_f32<0x142, 0xa, 0xf>(x);
  x += dpp_f32<0x143, 0x8, 0xf>(x);
  return readlane_f32<63>(x);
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

// Interleaved 6-head wavefront64 sum to SGPR (for 6 Q heads/wave in SVD-512).
__device__ __forceinline__ void wave64_sum_to_sgpr_x6(
    float (&v)[6], float (&out_sgpr)[6]) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
  #pragma unroll
  for (int i = 0; i < 6; ++i) v[i] += dpp_f32<0x111, 0xf, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 6; ++i) v[i] += dpp_f32<0x112, 0xf, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 6; ++i) v[i] += dpp_f32<0x114, 0xf, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 6; ++i) v[i] += dpp_f32<0x118, 0xf, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 6; ++i) v[i] += dpp_f32<0x142, 0xa, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 6; ++i) v[i] += dpp_f32<0x143, 0x8, 0xf>(v[i]);
  #pragma unroll
  for (int i = 0; i < 6; ++i) out_sgpr[i] = readlane_f32<63>(v[i]);
#else
  #pragma unroll
  for (int i = 0; i < 6; ++i) out_sgpr[i] = wave64_sum_to_sgpr(v[i]);
#endif
}

// Zero-padding 16-byte XOR-swizzled LDS offset `(c ^ (r & 7)) * 16 B`.
__device__ __forceinline__ uint32_t xor_swizzle_row128_f16(uint32_t r, uint32_t chunk_c) {
  const uint32_t stripe = chunk_c >> 3;
  const uint32_t c_in   = chunk_c & 7u;
  return (((r * 2u + stripe) * 8u) + (c_in ^ ((r * 2u + stripe) & 7u))) << 4;
}

__device__ __forceinline__ uint32_t xor_swizzle_row128_i8(uint32_t r, uint32_t chunk_c) {
  return ((r * 8u) + (chunk_c ^ (r & 7u))) << 4;
}

__device__ __forceinline__ void online_softmax_update4(
    float score,
    float v0, float v1, float v2, float v3,
    float& m_acc, float& l_acc,
    float (&o_acc)[4]) {
  const float m_new = fmaxf(m_acc, score);
  const float exp_old = (m_acc > kNegInf * 0.5f) ? expf(m_acc - m_new) : 0.0f;
  const float exp_cur = expf(score - m_new);
  l_acc = fmaf(l_acc, exp_old, exp_cur);
  o_acc[0] = fmaf(o_acc[0], exp_old, exp_cur * v0);
  o_acc[1] = fmaf(o_acc[1], exp_old, exp_cur * v1);
  o_acc[2] = fmaf(o_acc[2], exp_old, exp_cur * v2);
  o_acc[3] = fmaf(o_acc[3], exp_old, exp_cur * v3);
  m_acc = m_new;
}

}  // namespace

// ============================================================================
// Stage 1: Four-Zone NoPE FlashDecoding Split-K Kernel
// ============================================================================
__global__ void __launch_bounds__(64, 4) flash_nope_fourzone_decode_stage1_gfx906_kernel(
    const __half* __restrict__              q_f16,
    const Dory2FourZoneKvDesc* __restrict__ d_kv_descs,
    float* __restrict__                     ws_o_part,
    float* __restrict__                     ws_m_part,
    float* __restrict__                     ws_l_part,
    int32_t                                 split_k) {
  const int h_kv    = static_cast<int>(blockIdx.x);   // 0..7
  const int sp      = static_cast<int>(blockIdx.y);   // 0..split_k-1
  const int b       = static_cast<int>(blockIdx.z);   // 0..B-1
  const int lane    = static_cast<int>(threadIdx.x);  // 0..63
  const int hw_id   = lane >> 5;                      // 0 or 1
  const int hw_lane = lane & 31;                      // 0..31 -> 4 dims/lane = 128

  const Dory2FourZoneKvDesc kv = d_kv_descs[b];
  const int total_len = kv.sink_len + kv.prefix_len + kv.zone3_len + kv.tail_len;
  const int chunk_len = (total_len + split_k - 1) / split_k;
  const int t_start   = sp * chunk_len;
  const int t_end     = min(total_len, t_start + chunk_len);

  float q_f32[kGroupSizeGqa][4];
  int32_t q_i8x4[kGroupSizeGqa];
  float q_grp_scale[kGroupSizeGqa];

  #pragma unroll
  for (int g = 0; g < kGroupSizeGqa; ++g) {
    const int hq = h_kv * kGroupSizeGqa + g;
    const size_t q_off = (static_cast<size_t>(b) * kNumQHeads + hq) * kHeadDim + hw_lane * 4;
    float qmax = 0.0f;
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
      const float qv = __half2float(q_f16[q_off + d]);
      q_f32[g][d] = qv;
      qmax = fmaxf(qmax, fabsf(qv));
    }
    qmax = fmaxf(qmax, __shfl_xor(qmax, 4, 8));
    qmax = fmaxf(qmax, __shfl_xor(qmax, 2, 8));
    qmax = fmaxf(qmax, __shfl_xor(qmax, 1, 8));
    const float sc = (qmax > 0.0f) ? (qmax / 127.0f) : 1.0f;
    const float isc = (qmax > 0.0f) ? (127.0f / qmax) : 0.0f;
    q_grp_scale[g] = sc;
    uint32_t pack = 0u;
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
      int qi = static_cast<int>(rintf(q_f32[g][d] * isc));
      qi = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
      pack |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * d));
    }
    q_i8x4[g] = static_cast<int32_t>(pack);
  }

  float m_acc[kGroupSizeGqa];
  float l_acc[kGroupSizeGqa];
  float o_acc[kGroupSizeGqa][4];
  #pragma unroll
  for (int g = 0; g < kGroupSizeGqa; ++g) {
    m_acc[g] = kNegInf;
    l_acc[g] = 0.0f;
    #pragma unroll
    for (int d = 0; d < 4; ++d) o_acc[g][d] = 0.0f;
  }

  const int z1_end = kv.sink_len;
  const int z2_end = z1_end + kv.prefix_len;
  const int z3_end = z2_end + kv.zone3_len;

  auto load_kv_token = [&](int t, float (&kf)[4], float (&vf)[4], int32_t& ki8, float& ksc, bool& is_q8) {
    is_q8 = false;
    ki8 = 0;
    ksc = 1.0f;
    if (t < z1_end) {
      const size_t off = (static_cast<size_t>(h_kv) * kv.sink_len + t) * kHeadDim + hw_lane * 4;
      #pragma unroll
      for (int d = 0; d < 4; ++d) {
        kf[d] = dory_gfx906_bf16_bits_to_f32(kv.sink_k_bf16[off + d]);
        vf[d] = dory_gfx906_bf16_bits_to_f32(kv.sink_v_bf16[off + d]);
      }
    } else if (t < z2_end) {
      const int tp = t - z1_end;
      const size_t off = (static_cast<size_t>(h_kv) * kv.prefix_len + tp) * kHeadDim + hw_lane * 4;
      #pragma unroll
      for (int d = 0; d < 4; ++d) {
        kf[d] = dory_gfx906_bf16_bits_to_f32(kv.prefix_k_bf16[off + d]);
        vf[d] = dory_gfx906_bf16_bits_to_f32(kv.prefix_v_bf16[off + d]);
      }
    } else if (t < z3_end) {
      const int tz = t - z2_end;
      const int grp = hw_lane >> 3;
      const size_t sc_off = (static_cast<size_t>(h_kv) * kv.zone3_len + tz) * 4 + grp;
      const float ks = dory_gfx906_f16_bits_to_f32(nt_load_u16(kv.zone3_k_scales + sc_off));
      const float vs = dory_gfx906_f16_bits_to_f32(nt_load_u16(kv.zone3_v_scales + sc_off));

      if (kv.zone3_fmt == static_cast<int32_t>(DORY2_ZONE3_KV_Q8_0)) {
        is_q8 = true;
        ksc = ks;
        const size_t q_off = (static_cast<size_t>(h_kv) * kv.zone3_len + tz) * (kHeadDim / 4) + hw_lane;
        ki8 = static_cast<int32_t>(nt_load_u32(static_cast<const uint32_t*>(kv.zone3_k) + q_off));
        const uint32_t vi8 = nt_load_u32(static_cast<const uint32_t*>(kv.zone3_v) + q_off);
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
          vf[d] = static_cast<float>(static_cast<int8_t>((vi8 >> (8 * d)) & 0xFF)) * vs;
        }
      } else {
        const size_t q4_off = (static_cast<size_t>(h_kv) * kv.zone3_len + tz) * (kHeadDim / 4) + hw_lane;
        const uint16_t kp = nt_load_u16(static_cast<const uint16_t*>(kv.zone3_k) + q4_off);
        const uint16_t vp = nt_load_u16(static_cast<const uint16_t*>(kv.zone3_v) + q4_off);
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
          kf[d] = (static_cast<float>((kp >> (4 * d)) & 0x0Fu) - 8.0f) * ks;
          vf[d] = (static_cast<float>((vp >> (4 * d)) & 0x0Fu) - 8.0f) * vs;
        }
      }
    } else {
      const int tt = t - z3_end;
      const size_t off = (static_cast<size_t>(h_kv) * kv.tail_len + tt) * kHeadDim + hw_lane * 4;
      #pragma unroll
      for (int d = 0; d < 4; ++d) {
        kf[d] = dory_gfx906_bf16_bits_to_f32(kv.tail_k_bf16[off + d]);
        vf[d] = dory_gfx906_bf16_bits_to_f32(kv.tail_v_bf16[off + d]);
      }
    }
  };

  for (int t_pair = t_start; t_pair < t_end; t_pair += 2) {
    const int my_t = t_pair + hw_id;
    const bool valid = (my_t < t_end);
    float kf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float vf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int32_t ki8 = 0;
    float ksc = 1.0f;
    bool is_q8 = false;
    if (valid) {
      load_kv_token(my_t, kf, vf, ki8, ksc, is_q8);
    }

    #pragma unroll
    for (int g = 0; g < kGroupSizeGqa; ++g) {
      float partial_dot = 0.0f;
      if (valid) {
        if (is_q8) {
          const int32_t d4 = gfx906_sdot4(q_i8x4[g], ki8, 0);
          partial_dot = static_cast<float>(d4) * q_grp_scale[g] * ksc;
        } else {
          partial_dot = q_f32[g][0] * kf[0] + q_f32[g][1] * kf[1] +
                        q_f32[g][2] * kf[2] + q_f32[g][3] * kf[3];
        }
      }
      const float hw_sum = halfwave32_sum_dpp_swizzle(partial_dot);
      const float score = ((hw_id == 0) ? readlane_f32<31>(hw_sum) : readlane_f32<63>(hw_sum)) * kNoPeAttnScale;
      if (valid) {
        online_softmax_update4(score, vf[0], vf[1], vf[2], vf[3], m_acc[g], l_acc[g], o_acc[g]);
      }
    }
  }

  __shared__ float s_hw_m[kGroupSizeGqa][2];
  __shared__ float s_hw_l[kGroupSizeGqa][2];
  __shared__ float s_hw_o[kGroupSizeGqa][kHeadDim];

  #pragma unroll
  for (int g = 0; g < kGroupSizeGqa; ++g) {
    if (hw_lane == 0) {
      s_hw_m[g][hw_id] = m_acc[g];
      s_hw_l[g][hw_id] = l_acc[g];
    }
    if (hw_id == 1) {
      s_hw_o[g][hw_lane * 4 + 0] = o_acc[g][0];
      s_hw_o[g][hw_lane * 4 + 1] = o_acc[g][1];
      s_hw_o[g][hw_lane * 4 + 2] = o_acc[g][2];
      s_hw_o[g][hw_lane * 4 + 3] = o_acc[g][3];
    }
  }
  __builtin_amdgcn_wave_barrier();

  if (hw_id == 0) {
    #pragma unroll
    for (int g = 0; g < kGroupSizeGqa; ++g) {
      const float m0 = s_hw_m[g][0];
      const float l0 = s_hw_l[g][0];
      const float m1 = s_hw_m[g][1];
      const float l1 = s_hw_l[g][1];
      const float m_both = fmaxf(m0, m1);
      const float w0 = (l0 > 0.0f) ? expf(m0 - m_both) : 0.0f;
      const float w1 = (l1 > 0.0f) ? expf(m1 - m_both) : 0.0f;
      const float l_both = w0 * l0 + w1 * l1;

      const int hq = h_kv * kGroupSizeGqa + g;
      const size_t part_idx = (static_cast<size_t>(b) * kNumQHeads + hq) * split_k + sp;
      if (hw_lane == 0) {
        ws_m_part[part_idx] = (l_both > 0.0f) ? m_both : kNegInf;
        ws_l_part[part_idx] = l_both;
      }
      const size_t o_off = part_idx * kHeadDim + hw_lane * 4;
      #pragma unroll
      for (int d = 0; d < 4; ++d) {
        ws_o_part[o_off + d] = w0 * o_acc[g][d] + w1 * s_hw_o[g][hw_lane * 4 + d];
      }
    }
  }
}

// ============================================================================
// Stage 2: Deterministic Fixed-Order LSE Combine Kernel (ZERO Atomics!)
// ============================================================================
template <int OUT_DIM, bool OUT_IS_FP32>
__global__ void __launch_bounds__(64, 8) flash_nope_lse_combine_stage2_gfx906_kernel(
    const float* __restrict__ ws_o_part,
    const float* __restrict__ ws_m_part,
    const float* __restrict__ ws_l_part,
    void* __restrict__        out_ptr,
    int32_t                   split_k) {
  const int hq   = static_cast<int>(blockIdx.x);
  const int b    = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  constexpr int kDimsPerLane = OUT_DIM / 64;

  const size_t base_part = (static_cast<size_t>(b) * kNumQHeads + hq) * split_k;

  float m_global = kNegInf;
  for (int s = 0; s < split_k; ++s) {
    const float ls = ws_l_part[base_part + s];
    if (ls > 0.0f) {
      m_global = fmaxf(m_global, ws_m_part[base_part + s]);
    }
  }

  float l_global = 0.0f;
  float o_sum[kDimsPerLane];
  #pragma unroll
  for (int i = 0; i < kDimsPerLane; ++i) o_sum[i] = 0.0f;

  for (int s = 0; s < split_k; ++s) {
    const float ls = ws_l_part[base_part + s];
    if (ls <= 0.0f) continue;
    const float scale = expf(ws_m_part[base_part + s] - m_global);
    l_global = fmaf(scale, ls, l_global);
    const size_t o_base = (base_part + s) * OUT_DIM + lane * kDimsPerLane;
    #pragma unroll
    for (int i = 0; i < kDimsPerLane; ++i) {
      o_sum[i] = fmaf(scale, ws_o_part[o_base + i], o_sum[i]);
    }
  }

  const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
  const size_t out_base = (static_cast<size_t>(b) * kNumQHeads + hq) * OUT_DIM + lane * kDimsPerLane;
  #pragma unroll
  for (int i = 0; i < kDimsPerLane; ++i) {
    const float val = o_sum[i] * inv_l;
    if constexpr (OUT_IS_FP32) {
      static_cast<float*>(out_ptr)[out_base + i] = val;
    } else {
      static_cast<__half*>(out_ptr)[out_base + i] = __float2half_rn(val);
    }
  }
}

// ============================================================================
// FlashAttention-2 Prefill / Verify Tiles with XOR-Swizzled LDS
// ============================================================================
template <int BR, int BC, int MIN_WGS_PER_CU, bool PREFILL_I8_QK>
__global__ void __launch_bounds__(256, MIN_WGS_PER_CU) flash_nope_tiled_attn_gfx906_kernel(
    const __half* __restrict__ q_f16,
    const void* __restrict__   k_raw,
    const __half* __restrict__ v_f16,
    const float* __restrict__  k_scales_f32,
    __half* __restrict__       out_f16,
    int32_t                    q_len,
    int32_t                    kv_len,
    int32_t                    causal) {
  const int q_blk = static_cast<int>(blockIdx.x);
  const int hq    = static_cast<int>(blockIdx.y);
  const int b     = static_cast<int>(blockIdx.z);
  const int h_kv  = hq / kGroupSizeGqa;
  const int tid   = static_cast<int>(threadIdx.x);
  const int wid   = tid >> 6;
  const int lane  = tid & 63;
  const int q0    = q_blk * BR;

  alignas(16) __shared__ uint8_t s_q[BR * (PREFILL_I8_QK ? kHeadDim : (kHeadDim * 2))];
  alignas(16) __shared__ uint8_t s_k[BC * (PREFILL_I8_QK ? kHeadDim : (kHeadDim * 2))];
  alignas(16) __shared__ uint8_t s_v[BC * kHeadDim * 2];
  __shared__ float s_q_scale[BR];
  __shared__ float s_k_scale[BC];

  if constexpr (PREFILL_I8_QK) {
    for (int r = wid; r < BR; r += 4) {
      const int qr = q0 + r;
      const size_t q_off = ((static_cast<size_t>(b) * kNumQHeads + hq) * q_len + qr) * kHeadDim;
      float v0 = 0.0f, v1 = 0.0f;
      if (qr < q_len) {
        v0 = __half2float(q_f16[q_off + lane * 2 + 0]);
        v1 = __half2float(q_f16[q_off + lane * 2 + 1]);
      }
      float qmax = fmaxf(fabsf(v0), fabsf(v1));
      qmax = fmaxf(qmax, __shfl_xor(qmax, 32, 64));
      qmax = fmaxf(qmax, __shfl_xor(qmax, 16, 64));
      qmax = fmaxf(qmax, __shfl_xor(qmax, 8, 64));
      qmax = fmaxf(qmax, __shfl_xor(qmax, 4, 64));
      qmax = fmaxf(qmax, __shfl_xor(qmax, 2, 64));
      qmax = fmaxf(qmax, __shfl_xor(qmax, 1, 64));
      const float sc = (qmax > 0.0f) ? (qmax / 127.0f) : 1.0f;
      const float isc = (qmax > 0.0f) ? (127.0f / qmax) : 0.0f;
      if (lane == 0) s_q_scale[r] = sc;
      const int8_t i0 = static_cast<int8_t>(min(127, max(-127, static_cast<int>(rintf(v0 * isc)))));
      const int8_t i1 = static_cast<int8_t>(min(127, max(-127, static_cast<int>(rintf(v1 * isc)))));
      const uint32_t c_chunk = static_cast<uint32_t>(lane * 2) >> 4;
      const uint32_t sub = static_cast<uint32_t>(lane * 2) & 15u;
      const uint32_t swz = xor_swizzle_row128_i8(static_cast<uint32_t>(r), c_chunk) + sub;
      s_q[swz + 0] = static_cast<uint8_t>(i0);
      s_q[swz + 1] = static_cast<uint8_t>(i1);
    }
  } else {
    constexpr int kQChunks = BR * 16;
    for (int idx = tid; idx < kQChunks; idx += 256) {
      const int r = idx >> 4;
      const int c = idx & 15;
      const int qr = q0 + r;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (qr < q_len) {
        const size_t q_off = ((static_cast<size_t>(b) * kNumQHeads + hq) * q_len + qr) * kHeadDim + c * 8;
        v = *reinterpret_cast<const uint4*>(q_f16 + q_off);
      }
      const uint32_t swz = xor_swizzle_row128_f16(static_cast<uint32_t>(r), static_cast<uint32_t>(c));
      *reinterpret_cast<uint4*>(s_q + swz) = v;
    }
  }
  __syncthreads();

  constexpr int kRowsPerWave = BR / 4;
  float m_acc[kRowsPerWave];
  float l_acc[kRowsPerWave];
  float o_acc[kRowsPerWave][2];
  #pragma unroll
  for (int r = 0; r < kRowsPerWave; ++r) {
    m_acc[r] = kNegInf;
    l_acc[r] = 0.0f;
    o_acc[r][0] = 0.0f;
    o_acc[r][1] = 0.0f;
  }

  const int max_kv_pos = causal ? min(kv_len, q0 + BR + (kv_len - q_len)) : kv_len;

  for (int kv0 = 0; kv0 < max_kv_pos; kv0 += BC) {
    if constexpr (PREFILL_I8_QK) {
      constexpr int kKChunks = BC * 8;
      const int8_t* k_i8 = static_cast<const int8_t*>(k_raw);
      for (int idx = tid; idx < kKChunks; idx += 256) {
        const int r = idx >> 3;
        const int c = idx & 7;
        const int kr = kv0 + r;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (kr < kv_len) {
          const size_t k_off = ((static_cast<size_t>(b) * kNumKvHeads + h_kv) * kv_len + kr) * kHeadDim + c * 16;
          v = *reinterpret_cast<const uint4*>(k_i8 + k_off);
        }
        const uint32_t swz = xor_swizzle_row128_i8(static_cast<uint32_t>(r), static_cast<uint32_t>(c));
        *reinterpret_cast<uint4*>(s_k + swz) = v;
      }
      if (tid < BC) {
        const int kr = kv0 + tid;
        s_k_scale[tid] = (kr < kv_len && k_scales_f32)
                             ? k_scales_f32[(static_cast<size_t>(b) * kNumKvHeads + h_kv) * kv_len + kr]
                             : 1.0f;
      }
    } else {
      constexpr int kKChunks = BC * 16;
      const __half* k_h = static_cast<const __half*>(k_raw);
      for (int idx = tid; idx < kKChunks; idx += 256) {
        const int r = idx >> 4;
        const int c = idx & 15;
        const int kr = kv0 + r;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (kr < kv_len) {
          const size_t k_off = ((static_cast<size_t>(b) * kNumKvHeads + h_kv) * kv_len + kr) * kHeadDim + c * 8;
          v = *reinterpret_cast<const uint4*>(k_h + k_off);
        }
        const uint32_t swz = xor_swizzle_row128_f16(static_cast<uint32_t>(r), static_cast<uint32_t>(c));
        *reinterpret_cast<uint4*>(s_k + swz) = v;
      }
    }

    constexpr int kVChunks = BC * 16;
    for (int idx = tid; idx < kVChunks; idx += 256) {
      const int r = idx >> 4;
      const int c = idx & 15;
      const int vr = kv0 + r;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (vr < kv_len) {
        const size_t v_off = ((static_cast<size_t>(b) * kNumKvHeads + h_kv) * kv_len + vr) * kHeadDim + c * 8;
        v = *reinterpret_cast<const uint4*>(v_f16 + v_off);
      }
      const uint32_t swz = xor_swizzle_row128_f16(static_cast<uint32_t>(r), static_cast<uint32_t>(c));
      *reinterpret_cast<uint4*>(s_v + swz) = v;
    }
    __syncthreads();

    const int bc_lim = min(BC, kv_len - kv0);
    for (int c = 0; c < bc_lim; ++c) {
      const int kv_pos = kv0 + c;
      const uint32_t v_chunk = static_cast<uint32_t>(lane * 2) >> 3;
      const uint32_t v_sub   = static_cast<uint32_t>(lane * 2) & 7u;
      const uint32_t v_swz   = xor_swizzle_row128_f16(static_cast<uint32_t>(c), v_chunk) + v_sub * 2u;
      const __half2 vh2 = *reinterpret_cast<const __half2*>(s_v + v_swz);
      const float2 vf2 = __half22float2(vh2);

      #pragma unroll
      for (int rw = 0; rw < kRowsPerWave; ++rw) {
        const int r = wid * kRowsPerWave + rw;
        const int qr = q0 + r;
        if (qr >= q_len) continue;
        if (causal && kv_pos > (qr + (kv_len - q_len))) continue;

        float dot_lane = 0.0f;
        if constexpr (PREFILL_I8_QK) {
          if (lane < 32) {
            const uint32_t ch = static_cast<uint32_t>(lane * 4) >> 4;
            const uint32_t sb = static_cast<uint32_t>(lane * 4) & 15u;
            const int32_t q4 = *reinterpret_cast<const int32_t*>(
                s_q + xor_swizzle_row128_i8(static_cast<uint32_t>(r), ch) + sb);
            const int32_t k4 = *reinterpret_cast<const int32_t*>(
                s_k + xor_swizzle_row128_i8(static_cast<uint32_t>(c), ch) + sb);
            dot_lane = static_cast<float>(gfx906_sdot4(q4, k4, 0)) * s_q_scale[r] * s_k_scale[c];
          }
        } else {
          const uint32_t qk_chunk = static_cast<uint32_t>(lane * 2) >> 3;
          const uint32_t qk_sub   = static_cast<uint32_t>(lane * 2) & 7u;
          const __half2 qh2 = *reinterpret_cast<const __half2*>(
              s_q + xor_swizzle_row128_f16(static_cast<uint32_t>(r), qk_chunk) + qk_sub * 2u);
          const __half2 kh2 = *reinterpret_cast<const __half2*>(
              s_k + xor_swizzle_row128_f16(static_cast<uint32_t>(c), qk_chunk) + qk_sub * 2u);
          const float2 qf2 = __half22float2(qh2);
          const float2 kf2 = __half22float2(kh2);
          dot_lane = qf2.x * kf2.x + qf2.y * kf2.y;
        }

        const float score = wave64_sum_to_sgpr(dot_lane) * kNoPeAttnScale;
        const float m_new = fmaxf(m_acc[rw], score);
        const float exp_old = (m_acc[rw] > kNegInf * 0.5f) ? expf(m_acc[rw] - m_new) : 0.0f;
        const float exp_cur = expf(score - m_new);
        l_acc[rw] = fmaf(l_acc[rw], exp_old, exp_cur);
        o_acc[rw][0] = fmaf(o_acc[rw][0], exp_old, exp_cur * vf2.x);
        o_acc[rw][1] = fmaf(o_acc[rw][1], exp_old, exp_cur * vf2.y);
        m_acc[rw] = m_new;
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int rw = 0; rw < kRowsPerWave; ++rw) {
    const int qr = q0 + wid * kRowsPerWave + rw;
    if (qr < q_len) {
      const float inv_l = (l_acc[rw] > 0.0f) ? (1.0f / l_acc[rw]) : 0.0f;
      const size_t o_off = ((static_cast<size_t>(b) * kNumQHeads + hq) * q_len + qr) * kHeadDim + lane * 2;
      out_f16[o_off + 0] = __float2half_rn(o_acc[rw][0] * inv_l);
      out_f16[o_off + 1] = __float2half_rn(o_acc[rw][1] * inv_l);
    }
  }
}

// ============================================================================
// Co-located 24-Head SVD-512 Q8_0 Latent Attention Stage-1 Kernel
//   - 1 WG = 4 waves x 6 Q heads/wave = ALL 24 Q heads sharing 1 latent KV stream!
//   - Bc = 16 double-buffered in LDS = 29.75 KiB <= 64 KB LDS (2 WGs/CU = 59.50 KiB)
//   - `v_dot4_i32_i8` Q_lat @ c_t^T, 6-head interleaved DPP sum, split_k = 15 at B = 1.
// ============================================================================
__global__ void __launch_bounds__(256, 2) flash_svd512_colocated24_stage1_gfx906_kernel(
    const int8_t* __restrict__   q_lat_i8,
    const uint16_t* __restrict__ q_lat_scales,
    const int8_t* __restrict__   c_lat_i8,
    const uint16_t* __restrict__ c_lat_scales,
    const int32_t* __restrict__  kv_lens,
    float* __restrict__          ws_o_part,
    float* __restrict__          ws_m_part,
    float* __restrict__          ws_l_part,
    int32_t                      max_kv_len,
    int32_t                      split_k) {
  constexpr int kHeadsPerWave = 6;
  static_assert(4 * kHeadsPerWave == kNumQHeads, "4 waves x 6 Q heads = 24 Q heads");
  static_assert(DORY2_NOPE_SVD_LDS_BYTES == 30464u, "Exact 29.75 KiB double-buffered LDS");

  alignas(16) __shared__ int8_t   s_q_i8[kNumQHeads][kSvdRank];           // 12,288 B
  __shared__ uint16_t             s_q_sc[kNumQHeads][kSvdGroups];         //    768 B -> 12.75 KiB
  alignas(16) __shared__ int8_t   s_c_i8[2][kSvdBc][kSvdRank];            // 16,384 B
  __shared__ uint16_t             s_c_sc[2][kSvdBc][kSvdGroups];          //  1,024 B -> 17.00 KiB

  const int sp   = static_cast<int>(blockIdx.x);   // 0..split_k-1 (15 at B=1)
  const int b    = static_cast<int>(blockIdx.y);   // 0..B-1
  const int tid  = static_cast<int>(threadIdx.x);  // 0..255
  const int wid  = tid >> 6;                       // 0..3
  const int lane = tid & 63;                       // 0..63 (each lane owns 8 dims of R=512)

  const int kv_len    = kv_lens[b];
  const int chunk_len = (kv_len + split_k - 1) / split_k;
  const int t_start   = sp * chunk_len;
  const int t_end     = min(kv_len, t_start + chunk_len);

  constexpr int kQTotalU4 = (kNumQHeads * kSvdRank) / 16;
  const int8_t* q_b_i8 = q_lat_i8 + static_cast<size_t>(b) * kNumQHeads * kSvdRank;
  const uint16_t* q_b_sc = q_lat_scales + static_cast<size_t>(b) * kNumQHeads * kSvdGroups;
  for (int idx = tid; idx < kQTotalU4; idx += 256) {
    const int h = idx >> 5;
    const int c = idx & 31;
    *reinterpret_cast<uint4*>(&s_q_i8[h][c * 16]) =
        *reinterpret_cast<const uint4*>(q_b_i8 + static_cast<size_t>(h) * kSvdRank + c * 16);
  }
  for (int idx = tid; idx < kNumQHeads * kSvdGroups; idx += 256) {
    s_q_sc[idx >> 4][idx & 15] = q_b_sc[idx];
  }

  const int8_t* c_b_i8 = c_lat_i8 + static_cast<size_t>(b) * max_kv_len * kSvdRank;
  const uint16_t* c_b_sc = c_lat_scales + static_cast<size_t>(b) * max_kv_len * kSvdGroups;

  auto stage_c_tile = [&](int buf, int t0) {
    constexpr int kCTotalU4 = (kSvdBc * kSvdRank) / 16;
    for (int idx = tid; idx < kCTotalU4; idx += 256) {
      const int row = idx >> 5;
      const int col = idx & 31;
      const int tok = t0 + row;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (tok < t_end) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(
            c_b_i8 + static_cast<size_t>(tok) * kSvdRank + col * 16);
        v.x = nt_load_u32(p + 0);
        v.y = nt_load_u32(p + 1);
        v.z = nt_load_u32(p + 2);
        v.w = nt_load_u32(p + 3);
      }
      *reinterpret_cast<uint4*>(&s_c_i8[buf][row][col * 16]) = v;
    }
    if (tid < kSvdBc * kSvdGroups) {
      const int row = tid >> 4;
      const int grp = tid & 15;
      const int tok = t0 + row;
      s_c_sc[buf][row][grp] = (tok < t_end)
                                  ? nt_load_u16(c_b_sc + static_cast<size_t>(tok) * kSvdGroups + grp)
                                  : 0u;
    }
  };

  // Preload 6 Q_lat heads owned by this wave (8 int8 dims = 2 int32 quads/lane + 1 FP16 scale).
  int cur_buf = 0;
  if (t_start < t_end) {
    stage_c_tile(0, t_start);
  }
  __syncthreads();

  const int grp_lane = lane >> 2;  // 0..15 (4 lanes x 8 dims = 32 dims == 1 Q8_0 group)
  int32_t q0_reg[kHeadsPerWave];
  int32_t q1_reg[kHeadsPerWave];
  float   qsc_reg[kHeadsPerWave];
  float   m_acc[kHeadsPerWave];
  float   l_acc[kHeadsPerWave];
  float   o_acc[kHeadsPerWave][8];

  #pragma unroll
  for (int hi = 0; hi < kHeadsPerWave; ++hi) {
    const int hq = wid * kHeadsPerWave + hi;
    const int32_t* qp = reinterpret_cast<const int32_t*>(&s_q_i8[hq][lane * 8]);
    q0_reg[hi]  = qp[0];
    q1_reg[hi]  = qp[1];
    qsc_reg[hi] = dory_gfx906_f16_bits_to_f32(s_q_sc[hq][grp_lane]);
    m_acc[hi]   = kNegInf;
    l_acc[hi]   = 0.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) o_acc[hi][d] = 0.0f;
  }

  for (int t0 = t_start; t0 < t_end; t0 += kSvdBc) {
    const int next_buf = cur_buf ^ 1;
    if (t0 + kSvdBc < t_end) {
      stage_c_tile(next_buf, t0 + kSvdBc);
    }

    const int bc_lim = min(kSvdBc, t_end - t0);
    for (int tc = 0; tc < bc_lim; ++tc) {
      const int32_t* cp = reinterpret_cast<const int32_t*>(&s_c_i8[cur_buf][tc][lane * 8]);
      const int32_t c0 = cp[0];
      const int32_t c1 = cp[1];
      const float c_sc = dory_gfx906_f16_bits_to_f32(s_c_sc[cur_buf][tc][grp_lane]);

      float cf[8];
      #pragma unroll
      for (int d = 0; d < 4; ++d) {
        cf[d]     = static_cast<float>(static_cast<int8_t>((c0 >> (8 * d)) & 0xFF)) * c_sc;
        cf[d + 4] = static_cast<float>(static_cast<int8_t>((c1 >> (8 * d)) & 0xFF)) * c_sc;
      }

      float dots[kHeadsPerWave];
      float scores[kHeadsPerWave];
      #pragma unroll
      for (int hi = 0; hi < kHeadsPerWave; ++hi) {
        int32_t d_i32 = gfx906_sdot4(q0_reg[hi], c0, 0);
        d_i32 = gfx906_sdot4(q1_reg[hi], c1, d_i32);
        dots[hi] = static_cast<float>(d_i32) * qsc_reg[hi] * c_sc;
      }
      wave64_sum_to_sgpr_x6(dots, scores);

      #pragma unroll
      for (int hi = 0; hi < kHeadsPerWave; ++hi) {
        const float sc = scores[hi] * kNoPeAttnScale;
        const float m_new = fmaxf(m_acc[hi], sc);
        const float exp_old = (m_acc[hi] > kNegInf * 0.5f) ? expf(m_acc[hi] - m_new) : 0.0f;
        const float exp_cur = expf(sc - m_new);
        l_acc[hi] = fmaf(l_acc[hi], exp_old, exp_cur);
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
          o_acc[hi][d] = fmaf(o_acc[hi][d], exp_old, exp_cur * cf[d]);
        }
        m_acc[hi] = m_new;
      }
    }

    cur_buf = next_buf;
    __syncthreads();
  }

  #pragma unroll
  for (int hi = 0; hi < kHeadsPerWave; ++hi) {
    const int hq = wid * kHeadsPerWave + hi;
    const size_t part_idx = (static_cast<size_t>(b) * kNumQHeads + hq) * split_k + sp;
    if (lane == 0) {
      ws_m_part[part_idx] = (l_acc[hi] > 0.0f) ? m_acc[hi] : kNegInf;
      ws_l_part[part_idx] = l_acc[hi];
    }
    const size_t o_base = part_idx * kSvdRank + lane * 8;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
      ws_o_part[o_base + d] = o_acc[hi][d];
    }
  }
}

}  // namespace dory_gfx906

// ============================================================================
// C ABI Entry Points
// ============================================================================
extern "C" {

int32_t dory_gfx906_flash_nope_decode(
    const void*                q_f16,
    const Dory2FourZoneKvDesc* d_kv_descs,
    float*                     ws_o_part,
    float*                     ws_m_part,
    float*                     ws_l_part,
    void*                      out_f16,
    int32_t                    batch,
    int32_t                    max_kv_len,
    int32_t                    forced_split_k,
    void*                      hip_stream) {
  if (!q_f16 || !d_kv_descs || !ws_o_part || !ws_m_part || !ws_l_part || !out_f16 ||
      batch <= 0 || max_kv_len <= 0) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  const int32_t split_k = (forced_split_k > 0)
                              ? forced_split_k
                              : dory2_gfx906_flash_split_k(batch, max_kv_len);
  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);

  const dim3 grid1(DORY2_GQA_N_KV_HEADS, static_cast<unsigned int>(split_k), static_cast<unsigned int>(batch));
  const dim3 block(64u, 1u, 1u);
  hipLaunchKernelGGL(
      dory_gfx906::flash_nope_fourzone_decode_stage1_gfx906_kernel,
      grid1, block, 0, stream,
      static_cast<const __half*>(q_f16), d_kv_descs, ws_o_part, ws_m_part, ws_l_part, split_k);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return static_cast<int32_t>(err);

  const dim3 grid2(DORY2_GQA_N_HEADS, static_cast<unsigned int>(batch), 1u);
  hipLaunchKernelGGL(
      (dory_gfx906::flash_nope_lse_combine_stage2_gfx906_kernel<DORY2_GQA_HEAD_DIM, false>),
      grid2, block, 0, stream,
      ws_o_part, ws_m_part, ws_l_part, out_f16, split_k);
  return static_cast<int32_t>(hipGetLastError());
}

int32_t dory_gfx906_flash_nope_prefill_verify(
    const void*  q_f16,
    const void*  k_f16,
    const void*  v_f16,
    const float* k_scales_f32,
    void*        out_f16,
    int32_t      batch,
    int32_t      q_len,
    int32_t      kv_len,
    int32_t      causal,
    int32_t      prefill_i8,
    void*        hip_stream) {
  if (!q_f16 || !k_f16 || !v_f16 || !out_f16 || batch <= 0 || q_len <= 0 || kv_len <= 0) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const dim3 block(256u, 1u, 1u);

  if (prefill_i8 != 0) {
    const dim3 grid(static_cast<unsigned int>((q_len + 31) / 32), DORY2_GQA_N_HEADS, static_cast<unsigned int>(batch));
    hipLaunchKernelGGL(
        (dory_gfx906::flash_nope_tiled_attn_gfx906_kernel<32, 32, 2, true>),
        grid, block, 0, stream,
        static_cast<const __half*>(q_f16), k_f16, static_cast<const __half*>(v_f16),
        k_scales_f32, static_cast<__half*>(out_f16), q_len, kv_len, causal);
  } else {
    const dim3 grid(static_cast<unsigned int>((q_len + 15) / 16), DORY2_GQA_N_HEADS, static_cast<unsigned int>(batch));
    hipLaunchKernelGGL(
        (dory_gfx906::flash_nope_tiled_attn_gfx906_kernel<16, 32, 3, false>),
        grid, block, 0, stream,
        static_cast<const __half*>(q_f16), k_f16, static_cast<const __half*>(v_f16),
        k_scales_f32, static_cast<__half*>(out_f16), q_len, kv_len, causal);
  }
  return static_cast<int32_t>(hipGetLastError());
}

int32_t dory_gfx906_flash_svd512_decode(
    const int8_t*   q_lat_i8,
    const uint16_t* q_lat_scales,
    const int8_t*   c_lat_i8,
    const uint16_t* c_lat_scales,
    const int32_t*  kv_lens,
    float*          ws_o_part,
    float*          ws_m_part,
    float*          ws_l_part,
    float*          out_lat_f32,
    int32_t         batch,
    int32_t         max_kv_len,
    int32_t         forced_split_k,
    void*           hip_stream) {
  if (!q_lat_i8 || !q_lat_scales || !c_lat_i8 || !c_lat_scales || !kv_lens ||
      !ws_o_part || !ws_m_part || !ws_l_part || !out_lat_f32 || batch <= 0 || max_kv_len <= 0) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  const int32_t split_k = (forced_split_k > 0)
                              ? forced_split_k
                              : dory2_gfx906_flash_split_k(batch, max_kv_len);
  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);

  const dim3 grid1(static_cast<unsigned int>(split_k), static_cast<unsigned int>(batch), 1u);
  const dim3 block1(256u, 1u, 1u);
  hipLaunchKernelGGL(
      dory_gfx906::flash_svd512_colocated24_stage1_gfx906_kernel,
      grid1, block1, 0, stream,
      q_lat_i8, q_lat_scales, c_lat_i8, c_lat_scales, kv_lens,
      ws_o_part, ws_m_part, ws_l_part, max_kv_len, split_k);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return static_cast<int32_t>(err);

  const dim3 grid2(DORY2_GQA_N_HEADS, static_cast<unsigned int>(batch), 1u);
  const dim3 block2(64u, 1u, 1u);
  hipLaunchKernelGGL(
      (dory_gfx906::flash_nope_lse_combine_stage2_gfx906_kernel<DORY2_NOPE_SVD_RANK, true>),
      grid2, block2, 0, stream,
      ws_o_part, ws_m_part, ws_l_part, out_lat_f32, split_k);
  return static_cast<int32_t>(hipGetLastError());
}

}  // extern "C"
