// SM89 (NVIDIA L4) Gated DeltaProduct (M=3 Householder) Kernels
// Compiled WITHOUT --use_fast_math for exact FP32 recurrence stability.

#include "dory_l4_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace dory_l4 {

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

__device__ __forceinline__ float halfwarp_sum16(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 8, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 4, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 2, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 1, 16);
  return v;
}

__device__ __forceinline__ float warp_sum32(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ void load_state_row4(
    const void* base, size_t elem_offset, bool bf16_io, float (&dst)[4]) {
  if (bf16_io) {
    const uint2 packed = *reinterpret_cast<const uint2*>(
        static_cast<const __nv_bfloat16*>(base) + elem_offset);
    const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&packed.x);
    const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&packed.y);
    const float2 f0 = __bfloat1622float2(p0);
    const float2 f1 = __bfloat1622float2(p1);
    dst[0] = f0.x;
    dst[1] = f0.y;
    dst[2] = f1.x;
    dst[3] = f1.y;
  } else {
    const float4 v = *reinterpret_cast<const float4*>(
        static_cast<const float*>(base) + elem_offset);
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  }
}

__device__ __forceinline__ void store_state_row4(
    void* base, size_t elem_offset, bool bf16_io, const float (&src)[4]) {
  if (bf16_io) {
    const __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(src[0], src[1]));
    const __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(src[2], src[3]));
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&p0);
    packed.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(base) + elem_offset) = packed;
  } else {
    *reinterpret_cast<float4*>(static_cast<float*>(base) + elem_offset) =
        make_float4(src[0], src[1], src[2], src[3]);
  }
}

}  // namespace

// ============================================================================
// gdp_m3_decode_verify_kernel<L_TOK, STATE_BF16_IO, BETA_SCALE2>
//   - __launch_bounds__(256, 4) -> <= 64 regs/thr, 0 bytes local spill
//   - 2 warps/head x 4 heads/CTA = 256 threads
//   - 32 FP32 state registers/thread (8 V-rows x 4 contiguous K-cols)
//   - Coalesced float4 (FP32) / uint2 (BF16) state row I/O along K=64
//   - Exact conv_dim = 11,264 [v(9216), k(1536), q(512)] layout
//   - Fused 4-tap depthwise SiLU conv + L2-norm + M=3 Householder + head-scoped
//     bar.sync RMSNorm(dv=32) + SiLU(z) gate
// ============================================================================
__device__ __forceinline__ float load_conv_tap(
    const __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ qkv_batch,
    size_t c_rd,
    int tok_minus_offset,
    int ch) {
  if (tok_minus_offset < 0) {
    return __bfloat162float(
        conv_state[c_rd + static_cast<size_t>(3 + tok_minus_offset) * DORY2_GDP_CONV_DIM + ch]);
  }
  return __bfloat162float(
      qkv_batch[static_cast<size_t>(tok_minus_offset) * DORY2_GDP_CONV_DIM + ch]);
}

template <int L_TOK, bool STATE_BF16_IO, bool BETA_SCALE2, bool ENABLE_SKETCH>
__device__ __forceinline__ void gdp_m3_decode_verify_impl(
    const HostStepMeta* __restrict__ meta,
    const __nv_bfloat16* __restrict__ qkv_raw,
    const __nv_bfloat16* __restrict__ z_raw,
    const __nv_bfloat16* __restrict__ b_raw,
    const __nv_bfloat16* __restrict__ a_raw,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ conv_state,
    void* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out_y,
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

  const int head_in_cta = static_cast<int>(threadIdx.x >> 6);  // 0..3
  const int tid_h       = static_cast<int>(threadIdx.x & 63);  // 0..63 (2 warps/head)
  const int row_g       = tid_h >> 4;                          // 0..3 (4 groups of 16 lanes)
  const int lane_k      = tid_h & 15;                          // 0..15 (4 K-cols/lane -> 64)

  const int hv = static_cast<int>(blockIdx.x) * 4 + head_in_cta;  // 0..95

  // Compact SMEM footprint (<= 4.2 KiB/CTA -> full 4 CTAs/SM occupancy on SM75 & SM89).
  __shared__ float    s_k[DORY2_GDP_M_HH][DORY2_GDP_DK];          // 3 x 64 = 768 B
  __shared__ float    s_q[DORY2_GDP_DK];                          // 64     = 256 B
  __shared__ float    s_v[4][DORY2_GDP_M_HH][DORY2_GDP_DV];       // 4x3x32 = 1536 B
  __shared__ float    s_o[4][DORY2_GDP_DV];                       // 4x32   = 512 B
  __shared__ uint32_t s_meta_off[4];  // [0]=rd_sl, [1]=wr_sl, [2]=conv_rd, [3]=conv_wr
  __shared__ float    s_a_neg[4];
  __shared__ float    s_dt_b[4];
  __shared__ float    s_sketch[DORY2_GDP_SKETCH_DIM];             // 256    = 1024 B (dead-stripped if !ENABLE_SKETCH)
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
  if (tid_h == 0) {
    s_a_neg[head_in_cta] = -expf(fminf(A_log[hv], kGdpALogMax));
    s_dt_b[head_in_cta]  = dt_bias[hv];
  }
  __syncthreads();

  // 32 FP32 state registers per thread: 8 rows of V x 4 contiguous K columns.
  float S[8][4];

  const size_t ssm_head_elems = static_cast<size_t>(DORY2_GDP_DV) * DORY2_GDP_DK;
  {
    const size_t ssm_rd_base =
        (static_cast<size_t>(s_meta_off[0]) * static_cast<size_t>(DORY2_GDP_HV) + static_cast<size_t>(hv)) *
        ssm_head_elems;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int v_idx = row_g * 8 + r;
      const size_t off = ssm_rd_base + static_cast<size_t>(v_idx) * DORY2_GDP_DK + static_cast<size_t>(lane_k * 4);
      load_state_row4(ssm_state, off, STATE_BF16_IO, S[r]);
    }
  }

  const __nv_bfloat16* qkv_batch =
      qkv_raw + static_cast<size_t>(b) * static_cast<size_t>(L_TOK) * static_cast<size_t>(DORY2_GDP_CONV_DIM);

  #pragma unroll 1
  for (int tok = 0; tok < L_TOK; ++tok) {
    const uint32_t tok_flat = static_cast<uint32_t>(b * L_TOK + tok);
    const size_t c_rd = static_cast<size_t>(s_meta_off[2]);

    // 1. Race-free 4-tap depthwise SiLU conv for K (3x64) + Q (64) by CTA threads 0..255.
    {
      const int hk  = static_cast<int>(blockIdx.x) / 3;  // 4 heads/CTA, 12 heads/key-group -> uniform across CTA
      const int idx = static_cast<int>(threadIdx.x);
      const int ch = (idx < 192)
                         ? (DORY2_GDP_K_OFFSET + (idx >> 6) * DORY2_GDP_KEY_TOTAL + hk * DORY2_GDP_DK + (idx & 63))
                         : (DORY2_GDP_Q_OFFSET + hk * DORY2_GDP_DK + (idx & 63));
      const float x0 = load_conv_tap(conv_state, qkv_batch, c_rd, tok - 3, ch);
      const float x1 = load_conv_tap(conv_state, qkv_batch, c_rd, tok - 2, ch);
      const float x2 = load_conv_tap(conv_state, qkv_batch, c_rd, tok - 1, ch);
      const float x3 = load_conv_tap(conv_state, qkv_batch, c_rd, tok,     ch);

      const __nv_bfloat16* cw = conv_w + static_cast<size_t>(ch) * 4u;
      const float acc = x0 * __bfloat162float(cw[0]) + x1 * __bfloat162float(cw[1]) +
                        x2 * __bfloat162float(cw[2]) + x3 * __bfloat162float(cw[3]);
      const float val = d_silu(acc);

      if (idx < 192) {
        s_k[idx >> 6][idx & 63] = val;
      } else {
        s_q[idx & 63] = val;
      }
    }

    // 2. Race-free 4-tap depthwise SiLU conv for V (3x32 per head) by each head's 64 threads.
    {
      #pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int elem = tid_h + pass * 64;
        if (elem < 96) {
          const int s_idx = elem >> 5;
          const int v_idx = elem & 31;
          const int ch = DORY2_GDP_V_OFFSET + s_idx * DORY2_GDP_VAL_TOTAL + hv * DORY2_GDP_DV + v_idx;
          const float x0 = load_conv_tap(conv_state, qkv_batch, c_rd, tok - 3, ch);
          const float x1 = load_conv_tap(conv_state, qkv_batch, c_rd, tok - 2, ch);
          const float x2 = load_conv_tap(conv_state, qkv_batch, c_rd, tok - 1, ch);
          const float x3 = load_conv_tap(conv_state, qkv_batch, c_rd, tok,     ch);
          const __nv_bfloat16* cw = conv_w + static_cast<size_t>(ch) * 4u;
          const float acc = x0 * __bfloat162float(cw[0]) + x1 * __bfloat162float(cw[1]) +
                            x2 * __bfloat162float(cw[2]) + x3 * __bfloat162float(cw[3]);
          s_v[head_in_cta][s_idx][v_idx] = d_silu(acc);
        }
      }
    }

    __syncthreads();

    // 3. L2-normalize K[0..2] and Q (with 1/sqrt(64) scale on Q) using 4 warps.
    if (threadIdx.x < 128) {
      const int vec_id = static_cast<int>(threadIdx.x >> 5);
      const int lane   = static_cast<int>(threadIdx.x & 31);
      float* vec = (vec_id < 3) ? s_k[vec_id] : s_q;
      const float a = vec[lane];
      const float b_val = vec[lane + 32];
      const float ss = warp_sum32(a * a + b_val * b_val);
      const float inv = rsqrtf(ss + kGdpL2Eps) * ((vec_id == 3) ? kGdpQkScale : 1.0f);
      vec[lane]      = a * inv;
      vec[lane + 32] = b_val * inv;
    }

    __syncthreads();

    // 4. Decay alpha applied ONCE per token before M=3 Householder updates.
    const float a_val = __bfloat162float(a_raw[static_cast<size_t>(tok_flat) * DORY2_GDP_HV + hv]);
    const float alpha = expf(fmaxf(kGdpLogGMin, s_a_neg[head_in_cta] * d_softplus(a_val + s_dt_b[head_in_cta])));
    if constexpr (ENABLE_SKETCH) {
      if (tid_h == 0 && tok == L_TOK - 1) {
        s_head_elig[head_in_cta] = (alpha >= g_lo && alpha <= g_hi) ? 1u : 0u;
      }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      S[r][0] *= alpha;
      S[r][1] *= alpha;
      S[r][2] *= alpha;
      S[r][3] *= alpha;
    }

    // 5. M=3 Householder rank-1 updates streamed from SMEM.
    #pragma unroll 1
    for (int m = 0; m < DORY2_GDP_M_HH; ++m) {
      const float b_val = __bfloat162float(
          b_raw[static_cast<size_t>(tok_flat) * DORY2_GDP_B_PROJ_DIM + m * DORY2_GDP_HV + hv]);
      const float beta  = BETA_SCALE2 ? (2.0f * d_sigmoid(b_val)) : d_sigmoid(b_val);

      const float k0 = s_k[m][lane_k * 4 + 0];
      const float k1 = s_k[m][lane_k * 4 + 1];
      const float k2 = s_k[m][lane_k * 4 + 2];
      const float k3 = s_k[m][lane_k * 4 + 3];

      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float dot = S[r][0] * k0 + S[r][1] * k1 + S[r][2] * k2 + S[r][3] * k3;
        const float pred = halfwarp_sum16(dot);
        const float delta = (s_v[head_in_cta][m][row_g * 8 + r] - pred) * beta;
        S[r][0] = fmaf(delta, k0, S[r][0]);
        S[r][1] = fmaf(delta, k1, S[r][1]);
        S[r][2] = fmaf(delta, k2, S[r][2]);
        S[r][3] = fmaf(delta, k3, S[r][3]);
      }
    }

    // 6. Query readout o = S @ q, fused with SiLU(z) gate -> written to out_y for exact group-384 RMSNorm.
    {
      const float q0 = s_q[lane_k * 4 + 0];
      const float q1 = s_q[lane_k * 4 + 1];
      const float q2 = s_q[lane_k * 4 + 2];
      const float q3 = s_q[lane_k * 4 + 3];
      const __nv_bfloat16* z_h = z_raw + static_cast<size_t>(tok_flat) * DORY2_GDP_VAL_TOTAL + hv * DORY2_GDP_DV;

      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float dot = S[r][0] * q0 + S[r][1] * q1 + S[r][2] * q2 + S[r][3] * q3;
        const float o_val = halfwarp_sum16(dot);
        if (lane_k == 0) {
          const int v_idx = row_g * 8 + r;
          s_o[head_in_cta][v_idx] = o_val * d_silu(__bfloat162float(z_h[v_idx]));
        }
      }
    }

    // 7. Head-scoped named PTX barrier (compile-time barrier IDs 1..4, 64 threads/head).
    if (head_in_cta == 0)      asm volatile("bar.sync 1, 64;");
    else if (head_in_cta == 1) asm volatile("bar.sync 2, 64;");
    else if (head_in_cta == 2) asm volatile("bar.sync 3, 64;");
    else                       asm volatile("bar.sync 4, 64;");

    // 8. Store gated output y = o * silu(z) in FP16 (10-bit mantissa) for single-rounding BF16 group-384 RMSNorm.
    if (tid_h < DORY2_GDP_DV) {
      reinterpret_cast<__half*>(out_y)[static_cast<size_t>(tok_flat) * DORY2_GDP_VAL_TOTAL + hv * DORY2_GDP_DV + tid_h] =
          __float2half(s_o[head_in_cta][tid_h]);
    }

    if constexpr (L_TOK > 1) {
      __syncthreads();
    }
  }

  // Commit final 3 V conv_state taps race-free (each CTA exclusively owns its 4 hv heads).
  {
    const size_t c_rd = static_cast<size_t>(s_meta_off[2]);
    const size_t c_wr = static_cast<size_t>(s_meta_off[3]);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int elem = tid_h + pass * 64;
      if (elem < 96) {
        const int s_idx = elem >> 5;
        const int v_idx = elem & 31;
        const int ch = DORY2_GDP_V_OFFSET + s_idx * DORY2_GDP_VAL_TOTAL + hv * DORY2_GDP_DV + v_idx;
        const float n0 = load_conv_tap(conv_state, qkv_batch, c_rd, L_TOK - 3, ch);
        const float n1 = load_conv_tap(conv_state, qkv_batch, c_rd, L_TOK - 2, ch);
        const float n2 = load_conv_tap(conv_state, qkv_batch, c_rd, L_TOK - 1, ch);
        conv_state[c_wr + 0u * DORY2_GDP_CONV_DIM + ch] = __float2bfloat16(n0);
        conv_state[c_wr + 1u * DORY2_GDP_CONV_DIM + ch] = __float2bfloat16(n1);
        conv_state[c_wr + 2u * DORY2_GDP_CONV_DIM + ch] = __float2bfloat16(n2);
      }
    }
  }

  // Write updated recurrent state back to wr_loop slot.
  {
    const size_t ssm_wr_base =
        (static_cast<size_t>(s_meta_off[1]) * static_cast<size_t>(DORY2_GDP_HV) + static_cast<size_t>(hv)) *
        ssm_head_elems;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int v_idx = row_g * 8 + r;
      const size_t off = ssm_wr_base + static_cast<size_t>(v_idx) * DORY2_GDP_DK + static_cast<size_t>(lane_k * 4);
      store_state_row4(ssm_state, off, STATE_BF16_IO, S[r]);
    }
  }

  // 9. Optional Axis-1 Fused Count-Sketch (m=256 FP32) epilogue directly from register-resident S_t.
  //    Compiled out completely when ENABLE_SKETCH == false (zero overhead / zero global traffic).
  //    Re-reads hardware %tid.x / %ctaid.{x,y} after __syncthreads() so ptxas never hoists epilogue
  //    address/hash values across the L_TOK recurrence loop (keeps <= 64 regs, 0 B spill on sm_75 & sm_89).
  if constexpr (ENABLE_SKETCH) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    uint32_t ep_tid, ep_bx, ep_by;
    asm volatile("mov.u32 %0, %%tid.x;"   : "=r"(ep_tid));
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(ep_bx));
    asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(ep_by));
#else
    const uint32_t ep_tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t ep_bx  = static_cast<uint32_t>(blockIdx.x);
    const uint32_t ep_by  = static_cast<uint32_t>(blockIdx.y);
#endif

    s_sketch[ep_tid] = 0.0f;
    __syncthreads();
    const uint32_t any_elig =
        static_cast<uint32_t>(s_head_elig[0] | s_head_elig[1] | s_head_elig[2] | s_head_elig[3]);
    if (any_elig != 0u) {
      const uint32_t ep_h = ep_tid >> 6;
      if (s_head_elig[ep_h] != 0u) {
        const uint32_t ep_th = ep_tid & 63u;
        const uint32_t ep_hv = ep_bx * 4u + ep_h;
        const uint32_t ep_rg = ep_th >> 4;
        const uint32_t ep_lk = ep_th & 15u;
        const uint32_t base_hc = (ep_hv << 11) | (ep_lk << 2);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          const uint32_t row_key = base_hc | ((ep_rg * 8u + static_cast<uint32_t>(r)) << 6);
          #pragma unroll
          for (int c = 0; c < 4; ++c) {
            const uint32_t h = dory2_gdp_sketch_mix32_key(row_key | static_cast<uint32_t>(c));
            const float signed_val = __uint_as_float(__float_as_uint(S[r][c]) ^ (h & 0x80000000u));
            atomicAdd(&s_sketch[h & 255u], signed_val);
          }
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

template <int L_TOK, bool STATE_BF16_IO, bool BETA_SCALE2>
__global__ void __launch_bounds__(256, 4) gdp_m3_decode_verify_kernel(
    const HostStepMeta* __restrict__ meta,
    const __nv_bfloat16* __restrict__ qkv_raw,
    const __nv_bfloat16* __restrict__ z_raw,
    const __nv_bfloat16* __restrict__ b_raw,
    const __nv_bfloat16* __restrict__ a_raw,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ conv_state,
    void* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out_y,
    int32_t max_loops) {
  gdp_m3_decode_verify_impl<L_TOK, STATE_BF16_IO, BETA_SCALE2, false>(
      meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias,
      conv_state, ssm_state, out_y, nullptr, DORY2_GDP_SKETCH_G_LO, DORY2_GDP_SKETCH_G_HI, max_loops);
}

template <int L_TOK, bool STATE_BF16_IO, bool BETA_SCALE2>
__global__ void __launch_bounds__(256, 4) gdp_m3_decode_verify_sketch_kernel(
    const HostStepMeta* __restrict__ meta,
    const __nv_bfloat16* __restrict__ qkv_raw,
    const __nv_bfloat16* __restrict__ z_raw,
    const __nv_bfloat16* __restrict__ b_raw,
    const __nv_bfloat16* __restrict__ a_raw,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ conv_state,
    void* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out_y,
    float* __restrict__ sketch_out,
    float g_lo,
    float g_hi,
    int32_t max_loops) {
  gdp_m3_decode_verify_impl<L_TOK, STATE_BF16_IO, BETA_SCALE2, true>(
      meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias,
      conv_state, ssm_state, out_y, sketch_out, g_lo, g_hi, max_loops);
}

// ============================================================================
// gdp_group_rmsnorm_384_and_kq_shift_kernel:
//   Exact Dory 2.0 gated group RMSNorm (group_size = 384 = 12 value heads x 32 dims)
//   + race-free K/Q conv_state shift (1 CTA per (hk, b)).
//   Grid: (8, bucket_batch), Block: 256 threads.
// ============================================================================
__global__ void __launch_bounds__(256, 4) gdp_group_rmsnorm_384_and_kq_shift_kernel(
    const HostStepMeta* __restrict__ meta,
    const __nv_bfloat16* __restrict__ qkv_raw,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ out_y,
    int32_t l_tok,
    int32_t max_loops) {
  const int hk  = static_cast<int>(blockIdx.x);   // 0..7
  const int b   = static_cast<int>(blockIdx.y);   // 0..B-1
  const int tid = static_cast<int>(threadIdx.x);  // 0..255
  if (b >= meta->active_batch) return;
  if (meta->active_mask && meta->active_mask[b] == 0) return;

  __shared__ float s_warp[8];
  const int lane = tid & 31;
  const int wid  = tid >> 5;

  // 1. Exact group_size=384 RMSNorm over channels [hk*384 .. (hk+1)*384) for each token.
  const int g_base = hk * DORY2_GDP_GROUP_NORM_SZ;
  for (int tok = 0; tok < l_tok; ++tok) {
    const size_t row_off = (static_cast<size_t>(b) * l_tok + tok) * DORY2_GDP_VAL_TOTAL + g_base;
    const __half* y_in_f16 = reinterpret_cast<const __half*>(out_y);
    const float v0 = __half2float(y_in_f16[row_off + tid]);
    float ss = v0 * v0;
    float v1 = 0.0f;
    if (tid + 256 < DORY2_GDP_GROUP_NORM_SZ) {
      v1 = __half2float(y_in_f16[row_off + tid + 256]);
      ss = fmaf(v1, v1, ss);
    }
    ss = warp_sum32(ss);
    if (lane == 0) s_warp[wid] = ss;
    __syncthreads();
    if (wid == 0) {
      float t = (lane < 8) ? s_warp[lane] : 0.0f;
      t = warp_sum32(t);
      if (lane == 0) s_warp[0] = rsqrtf(t * (1.0f / static_cast<float>(DORY2_GDP_GROUP_NORM_SZ)) + kGdpRmsEps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];
    out_y[row_off + tid] = __float2bfloat16(v0 * inv_rms * __bfloat162float(norm_w[g_base + tid]));
    if (tid + 256 < DORY2_GDP_GROUP_NORM_SZ) {
      out_y[row_off + tid + 256] =
          __float2bfloat16(v1 * inv_rms * __bfloat162float(norm_w[g_base + tid + 256]));
    }
    if (tok + 1 < l_tok) __syncthreads();
  }

  // 2. Race-free K (192) + Q (64) = 256 channel conv_state shift for key group hk.
  const int slot_id = meta->slot_ids ? meta->slot_ids[b] : b;
  const int rd_loop = meta->gdp_rd_loop ? meta->gdp_rd_loop[b] : 0;
  const int wr_loop = meta->gdp_wr_loop ? meta->gdp_wr_loop[b] : 0;
  const size_t c_rd = (static_cast<size_t>(slot_id) * static_cast<size_t>(max_loops) + static_cast<size_t>(rd_loop)) *
                      3u * static_cast<size_t>(DORY2_GDP_CONV_DIM);
  const size_t c_wr = (static_cast<size_t>(slot_id) * static_cast<size_t>(max_loops) + static_cast<size_t>(wr_loop)) *
                      3u * static_cast<size_t>(DORY2_GDP_CONV_DIM);
  const __nv_bfloat16* qkv_batch =
      qkv_raw + static_cast<size_t>(b) * static_cast<size_t>(l_tok) * static_cast<size_t>(DORY2_GDP_CONV_DIM);

  const int ch = (tid < 192)
                     ? (DORY2_GDP_K_OFFSET + (tid >> 6) * DORY2_GDP_KEY_TOTAL + hk * DORY2_GDP_DK + (tid & 63))
                     : (DORY2_GDP_Q_OFFSET + hk * DORY2_GDP_DK + (tid & 63));
  const float n0 = load_conv_tap(conv_state, qkv_batch, c_rd, l_tok - 3, ch);
  const float n1 = load_conv_tap(conv_state, qkv_batch, c_rd, l_tok - 2, ch);
  const float n2 = load_conv_tap(conv_state, qkv_batch, c_rd, l_tok - 1, ch);
  conv_state[c_wr + 0u * DORY2_GDP_CONV_DIM + ch] = __float2bfloat16(n0);
  conv_state[c_wr + 1u * DORY2_GDP_CONV_DIM + ch] = __float2bfloat16(n1);
  conv_state[c_wr + 2u * DORY2_GDP_CONV_DIM + ch] = __float2bfloat16(n2);
}

// ============================================================================
// compact_active_slots_kernel: CHASE active-token compaction (< 3 us on SM89)
// ============================================================================
__global__ void __launch_bounds__(256, 4) compact_active_slots_kernel(
    const int32_t* __restrict__ active_mask,
    uint32_t* __restrict__ compact_indices,
    int32_t* __restrict__ compact_count,
    int32_t bucket_batch) {
  __shared__ int32_t warp_totals[8];
  __shared__ int32_t warp_offsets[8];

  const int tid     = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane    = tid & 31;

  const bool is_active = (tid < bucket_batch) && (active_mask[tid] != 0);
  const uint32_t ballot = __ballot_sync(0xffffffffu, is_active);
  const int lane_rank = __popc(ballot & ((1u << lane) - 1u));

  if (lane == 0) {
    warp_totals[warp_id] = __popc(ballot);
  }
  __syncthreads();

  if (warp_id == 0 && lane < 8) {
    int32_t total = warp_totals[lane];
    int32_t sum = 0;
    for (int i = 0; i < lane; ++i) {
      sum += warp_totals[i];
    }
    warp_offsets[lane] = sum;
    if (lane == 7) {
      compact_count[0] = sum + total;
    }
  }
  __syncthreads();

  if (is_active) {
    compact_indices[warp_offsets[warp_id] + lane_rank] = static_cast<uint32_t>(tid);
  }
}

// ============================================================================
// gdp_m3_chunked_wy_prefill_kernel:
//   C=16 tokens -> 3C=48 virtual sub-tokens with single step log-decay on m=0,
//   SMEM-resident (I + A)^-1 lower-unitriangular forward substitution.
// ============================================================================
__global__ void __launch_bounds__(128, 4) gdp_m3_chunked_wy_prefill_kernel(
    const float* __restrict__ v_conv,
    const float* __restrict__ k_conv,
    const float* __restrict__ q_conv,
    const float* __restrict__ beta_in,
    const float* __restrict__ log_g,
    float* __restrict__ ssm_state,
    float* __restrict__ out_o,
    int32_t seq_len) {
  constexpr int kC    = 16;
  constexpr int kCSub = 48;

  const int hv = static_cast<int>(blockIdx.x);
  const int b  = static_cast<int>(blockIdx.y);
  const int hk = hv / DORY2_GDP_G_PER_K;
  const int tid = static_cast<int>(threadIdx.x);

  __shared__ float s_L[kCSub][kCSub];
  __shared__ float s_U[kCSub][DORY2_GDP_DV];
  __shared__ float s_W[kCSub][DORY2_GDP_DK];
  __shared__ float s_G[kCSub];
  __shared__ float s_beta[kCSub];
  __shared__ float s_S[DORY2_GDP_DV][DORY2_GDP_DK];

  float* s_head = ssm_state + (static_cast<size_t>(b) * DORY2_GDP_HV + hv) * (DORY2_GDP_DV * DORY2_GDP_DK);

  for (int idx = tid; idx < DORY2_GDP_DV * DORY2_GDP_DK; idx += 128) {
    s_S[idx >> 6][idx & 63] = s_head[idx];
  }
  __syncthreads();

  const int num_chunks = (seq_len + kC - 1) / kC;
  for (int ch = 0; ch < num_chunks; ++ch) {
    const int t0 = ch * kC;
    const int t_valid = min(kC, seq_len - t0);
    const int sub_valid = t_valid * DORY2_GDP_M_HH;

    if (tid == 0) {
      float acc = 0.0f;
      for (int s = 0; s < kCSub; ++s) {
        const int tok = s / 3;
        const int m   = s % 3;
        if (tok < t_valid) {
          const int t_abs = t0 + tok;
          if (m == 0) {
            acc += log_g[(static_cast<size_t>(b) * seq_len + t_abs) * DORY2_GDP_HV + hv];
          }
          s_beta[s] = beta_in[((static_cast<size_t>(b) * seq_len + t_abs) * 3 + m) * DORY2_GDP_HV + hv];
        } else {
          s_beta[s] = 0.0f;
        }
        s_G[s] = acc;
      }
    }
    __syncthreads();

    for (int idx = tid; idx < kCSub * DORY2_GDP_DV; idx += 128) {
      const int s = idx >> 5;
      const int v = idx & 31;
      if (s < sub_valid) {
        const int tok = t0 + (s / 3);
        const int m   = s % 3;
        const size_t v_off = (((static_cast<size_t>(b) * seq_len + tok) * 3 + m) * DORY2_GDP_HV + hv) * DORY2_GDP_DV + v;
        s_U[s][v] = s_beta[s] * v_conv[v_off];
      } else {
        s_U[s][v] = 0.0f;
      }
    }
    for (int idx = tid; idx < kCSub * DORY2_GDP_DK; idx += 128) {
      const int s = idx >> 6;
      const int k = idx & 63;
      if (s < sub_valid) {
        const int tok = t0 + (s / 3);
        const int m   = s % 3;
        const size_t k_off = (((static_cast<size_t>(b) * seq_len + tok) * 3 + m) * DORY2_GDP_HK + hk) * DORY2_GDP_DK + k;
        s_W[s][k] = s_beta[s] * expf(s_G[s]) * k_conv[k_off];
      } else {
        s_W[s][k] = 0.0f;
      }
    }
    __syncthreads();

    for (int idx = tid; idx < kCSub * kCSub; idx += 128) {
      const int i = idx / kCSub;
      const int j = idx % kCSub;
      if (i == j) {
        s_L[i][j] = 1.0f;
      } else if (i > j && i < sub_valid) {
        const int ti = t0 + (i / 3), mi = i % 3;
        const int tj = t0 + (j / 3), mj = j % 3;
        const float* ki = k_conv + ((((static_cast<size_t>(b) * seq_len + ti) * 3 + mi) * DORY2_GDP_HK + hk) * DORY2_GDP_DK);
        const float* kj = k_conv + ((((static_cast<size_t>(b) * seq_len + tj) * 3 + mj) * DORY2_GDP_HK + hk) * DORY2_GDP_DK);
        float dot = 0.0f;
        for (int d = 0; d < DORY2_GDP_DK; ++d) {
          dot = fmaf(ki[d], kj[d], dot);
        }
        s_L[i][j] = s_beta[i] * expf(s_G[i] - s_G[j]) * dot;
      } else {
        s_L[i][j] = 0.0f;
      }
    }
    __syncthreads();

    for (int i = 1; i < sub_valid; ++i) {
      if (tid < DORY2_GDP_DV) {
        float acc = s_U[i][tid];
        for (int j = 0; j < i; ++j) {
          acc = fmaf(-s_L[i][j], s_U[j][tid], acc);
        }
        s_U[i][tid] = acc;
      } else if (tid < DORY2_GDP_DV + DORY2_GDP_DK) {
        const int k = tid - DORY2_GDP_DV;
        float acc = s_W[i][k];
        for (int j = 0; j < i; ++j) {
          acc = fmaf(-s_L[i][j], s_W[j][k], acc);
        }
        s_W[i][k] = acc;
      }
      __syncthreads();
    }

    for (int idx = tid; idx < sub_valid * DORY2_GDP_DV; idx += 128) {
      const int s = idx >> 5;
      const int v = idx & 31;
      float ws = 0.0f;
      for (int k = 0; k < DORY2_GDP_DK; ++k) {
        ws = fmaf(s_W[s][k], s_S[v][k], ws);
      }
      s_U[s][v] -= ws;
    }
    __syncthreads();

    for (int idx = tid; idx < t_valid * DORY2_GDP_DV; idx += 128) {
      const int tok = idx >> 5;
      const int v   = idx & 31;
      const int end_s = tok * 3 + 2;
      const int t_abs = t0 + tok;
      const float* q_ptr = q_conv + ((static_cast<size_t>(b) * seq_len + t_abs) * DORY2_GDP_HK + hk) * DORY2_GDP_DK;

      const float g_tok = s_G[end_s];
      float inter = 0.0f;
      for (int k = 0; k < DORY2_GDP_DK; ++k) {
        inter = fmaf(q_ptr[k], s_S[v][k], inter);
      }
      inter *= expf(g_tok);

      float intra = 0.0f;
      for (int j = 0; j <= end_s; ++j) {
        const int tj = t0 + (j / 3), mj = j % 3;
        const float* kj = k_conv + ((((static_cast<size_t>(b) * seq_len + tj) * 3 + mj) * DORY2_GDP_HK + hk) * DORY2_GDP_DK);
        float qk = 0.0f;
        for (int k = 0; k < DORY2_GDP_DK; ++k) {
          qk = fmaf(q_ptr[k], kj[k], qk);
        }
        intra = fmaf(expf(g_tok - s_G[j]) * qk, s_U[j][v], intra);
      }
      out_o[((static_cast<size_t>(b) * seq_len + t_abs) * DORY2_GDP_HV + hv) * DORY2_GDP_DV + v] = inter + intra;
    }
    __syncthreads();

    const float g_end = s_G[sub_valid - 1];
    const float decay_end = expf(g_end);
    for (int idx = tid; idx < DORY2_GDP_DV * DORY2_GDP_DK; idx += 128) {
      const int v = idx >> 6;
      const int k = idx & 63;
      float acc = decay_end * s_S[v][k];
      for (int s = 0; s < sub_valid; ++s) {
        const int ts = t0 + (s / 3), ms = s % 3;
        const size_t k_off = (((static_cast<size_t>(b) * seq_len + ts) * 3 + ms) * DORY2_GDP_HK + hk) * DORY2_GDP_DK + k;
        const float k_dec = k_conv[k_off] * expf(g_end - s_G[s]);
        acc = fmaf(s_U[s][v], k_dec, acc);
      }
      s_S[v][k] = acc;
    }
    __syncthreads();
  }

  for (int idx = tid; idx < DORY2_GDP_DV * DORY2_GDP_DK; idx += 128) {
    s_head[idx] = s_S[idx >> 6][idx & 63];
  }
}

cudaError_t launch_gdp_m3_decode_verify_sketch(
    const HostStepMeta* d_meta,
    const __nv_bfloat16* qkv_raw,
    const __nv_bfloat16* z_raw,
    const __nv_bfloat16* b_raw,
    const __nv_bfloat16* a_raw,
    const __nv_bfloat16* conv_w,
    const float* A_log,
    const float* dt_bias,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* conv_state,
    void* ssm_state,
    __nv_bfloat16* out_y,
    float* sketch_out,
    float g_lo,
    float g_hi,
    int32_t bucket_batch,
    int32_t l_tok,
    int32_t max_loops,
    bool state_bf16_io,
    bool beta_scale2,
    cudaStream_t stream) {
  dim3 grid(DORY2_GDP_HV / 4, static_cast<unsigned int>(bucket_batch), 1);
  dim3 block(256, 1, 1);

  const bool enable_sketch = (sketch_out != nullptr);

  auto dispatch_l = [&]<int L>() {
    if (enable_sketch) {
      if (!state_bf16_io && !beta_scale2) {
        gdp_m3_decode_verify_sketch_kernel<L, false, false><<<grid, block, 0, stream>>>(
            d_meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias,
            conv_state, ssm_state, out_y, sketch_out, g_lo, g_hi, max_loops);
      } else if (state_bf16_io && !beta_scale2) {
        gdp_m3_decode_verify_sketch_kernel<L, true, false><<<grid, block, 0, stream>>>(
            d_meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias,
            conv_state, ssm_state, out_y, sketch_out, g_lo, g_hi, max_loops);
      } else if (!state_bf16_io && beta_scale2) {
        gdp_m3_decode_verify_sketch_kernel<L, false, true><<<grid, block, 0, stream>>>(
            d_meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias,
            conv_state, ssm_state, out_y, sketch_out, g_lo, g_hi, max_loops);
      } else {
        gdp_m3_decode_verify_sketch_kernel<L, true, true><<<grid, block, 0, stream>>>(
            d_meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias,
            conv_state, ssm_state, out_y, sketch_out, g_lo, g_hi, max_loops);
      }
    } else {
      if (!state_bf16_io && !beta_scale2) {
        gdp_m3_decode_verify_kernel<L, false, false><<<grid, block, 0, stream>>>(
            d_meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias,
            conv_state, ssm_state, out_y, max_loops);
      } else if (state_bf16_io && !beta_scale2) {
        gdp_m3_decode_verify_kernel<L, true, false><<<grid, block, 0, stream>>>(
            d_meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias,
            conv_state, ssm_state, out_y, max_loops);
      } else if (!state_bf16_io && beta_scale2) {
        gdp_m3_decode_verify_kernel<L, false, true><<<grid, block, 0, stream>>>(
            d_meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias,
            conv_state, ssm_state, out_y, max_loops);
      } else {
        gdp_m3_decode_verify_kernel<L, true, true><<<grid, block, 0, stream>>>(
            d_meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias,
            conv_state, ssm_state, out_y, max_loops);
      }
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
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  dim3 grid_norm(DORY2_GDP_HK, static_cast<unsigned int>(bucket_batch), 1);
  gdp_group_rmsnorm_384_and_kq_shift_kernel<<<grid_norm, block, 0, stream>>>(
      d_meta, qkv_raw, norm_w, conv_state, out_y, eff_l, max_loops);
  return cudaGetLastError();
}

cudaError_t launch_gdp_m3_decode_verify(
    const HostStepMeta* d_meta,
    const __nv_bfloat16* qkv_raw,
    const __nv_bfloat16* z_raw,
    const __nv_bfloat16* b_raw,
    const __nv_bfloat16* a_raw,
    const __nv_bfloat16* conv_w,
    const float* A_log,
    const float* dt_bias,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* conv_state,
    void* ssm_state,
    __nv_bfloat16* out_y,
    int32_t bucket_batch,
    int32_t l_tok,
    int32_t max_loops,
    bool state_bf16_io,
    bool beta_scale2,
    cudaStream_t stream) {
  return launch_gdp_m3_decode_verify_sketch(
      d_meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias, norm_w,
      conv_state, ssm_state, out_y, nullptr, DORY2_GDP_SKETCH_G_LO, DORY2_GDP_SKETCH_G_HI,
      bucket_batch, l_tok, max_loops, state_bf16_io, beta_scale2, stream);
}

cudaError_t launch_compact_active_slots(
    const int32_t* active_mask,
    uint32_t* compact_indices,
    int32_t* compact_count,
    int32_t bucket_batch,
    cudaStream_t stream) {
  compact_active_slots_kernel<<<1, 256, 0, stream>>>(
      active_mask, compact_indices, compact_count, bucket_batch);
  return cudaGetLastError();
}

cudaError_t launch_gdp_m3_chunked_wy_prefill(
    const float* v_conv,
    const float* k_conv,
    const float* q_conv,
    const float* beta_in,
    const float* log_g,
    float* ssm_state,
    float* out_o,
    int32_t batch,
    int32_t seq_len,
    cudaStream_t stream) {
  dim3 grid(DORY2_GDP_HV, static_cast<unsigned int>(batch), 1);
  dim3 block(128, 1, 1);
  gdp_m3_chunked_wy_prefill_kernel<<<grid, block, 0, stream>>>(
      v_conv, k_conv, q_conv, beta_in, log_g, ssm_state, out_o, seq_len);
  return cudaGetLastError();
}

}  // namespace dory_l4
