// SM89 (NVIDIA L4) / SM75 (T4/T2000) 5.58 MiB L2-Pinned 10/4 FiLM+Gate LUT Builder,
// Vectorized & Tiled Fused RMSNorm + FiLM + LoRA-Down (GATE_POST_B=false),
// and Vectorized & Tiled LoRA-Up + Seam Epilogue.

#include "dory_l4_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace dory_l4 {

static_assert(DORY2_HIDDEN_SIZE == 3072, "cond_film_lora kernels assume DORY2_HIDDEN_SIZE == 3072");
static_assert(DORY2_ADAPTER_RANK == 256, "cond_film_lora kernels assume DORY2_ADAPTER_RANK == 256");

namespace {

constexpr int kCondSmallMThreshold = 8;

__device__ __forceinline__ float warp_sum32(float v) {
  v += __shfl_down_sync(0xffffffffu, v, 16);
  v += __shfl_down_sync(0xffffffffu, v, 8);
  v += __shfl_down_sync(0xffffffffu, v, 4);
  v += __shfl_down_sync(0xffffffffu, v, 2);
  v += __shfl_down_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ float block_sum256(float v) {
  __shared__ float smem[8];
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int wid  = static_cast<int>(threadIdx.x >> 5);
  v = warp_sum32(v);
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float x = (lane < 8) ? smem[lane] : 0.0f;
    x = warp_sum32(x);
    if (lane == 0) smem[0] = x;
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ float2 bf16x2_to_float2(uint32_t raw) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
}

__device__ __forceinline__ uint32_t float2_to_bf16x2(float a, float b) {
  const __nv_bfloat162 p = __float22bfloat162_rn(make_float2(a, b));
  return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ int resolve_lut_idx(const HostStepMeta* meta, int b) {
  if (!meta) return 0;
  return meta->slot_lut_indices ? meta->slot_lut_indices[b] : meta->lut_idx_core;
}

}  // namespace

__global__ void __launch_bounds__(256, 4) build_cond_film_lut_kernel(
    const __nv_bfloat16* __restrict__ cond_vecs,
    const __nv_bfloat16* __restrict__ gamma_w,
    const __nv_bfloat16* __restrict__ gamma_b,
    const __nv_bfloat16* __restrict__ beta_w,
    const __nv_bfloat16* __restrict__ beta_b,
    const __nv_bfloat16* __restrict__ gate_w,
    const __nv_bfloat16* __restrict__ gate_b,
    const __nv_bfloat16* __restrict__ agate_w,
    const __nv_bfloat16* __restrict__ agate_b,
    __nv_bfloat16* __restrict__ film_lut_out,
    __nv_bfloat16* __restrict__ gate_lut_out,
    int32_t n_lut) {
  const int layer = static_cast<int>(blockIdx.x);
  const int lut_i = static_cast<int>(blockIdx.y);
  const int tid   = static_cast<int>(threadIdx.x);

  __shared__ float s_c[DORY2_COND_DIM];
  s_c[tid] = __bfloat162float(cond_vecs[lut_i * DORY2_COND_DIM + tid]);
  __syncthreads();

  const size_t lut_base  = (static_cast<size_t>(layer) * n_lut + lut_i) * 3u * DORY2_HIDDEN_SIZE;
  const size_t w_layer_h = static_cast<size_t>(layer) * DORY2_HIDDEN_SIZE * DORY2_COND_DIM;
  const size_t b_layer_h = static_cast<size_t>(layer) * DORY2_HIDDEN_SIZE;

  for (int h = tid; h < DORY2_HIDDEN_SIZE; h += 256) {
    const size_t row_off = w_layer_h + static_cast<size_t>(h) * DORY2_COND_DIM;
    float g_acc = __bfloat162float(gamma_b[b_layer_h + h]);
    float b_acc = __bfloat162float(beta_b[b_layer_h + h]);
    float t_acc = __bfloat162float(gate_b[b_layer_h + h]);

    #pragma unroll 4
    for (int c = 0; c < DORY2_COND_DIM; ++c) {
      const float cv = s_c[c];
      g_acc = fmaf(__bfloat162float(gamma_w[row_off + c]), cv, g_acc);
      b_acc = fmaf(__bfloat162float(beta_w[row_off + c]), cv, b_acc);
      t_acc = fmaf(__bfloat162float(gate_w[row_off + c]), cv, t_acc);
    }
    film_lut_out[lut_base + 0u * DORY2_HIDDEN_SIZE + h] = __float2bfloat16_rn(g_acc + 1.0f);
    film_lut_out[lut_base + 1u * DORY2_HIDDEN_SIZE + h] = __float2bfloat16_rn(b_acc);
    film_lut_out[lut_base + 2u * DORY2_HIDDEN_SIZE + h] = __float2bfloat16_rn(t_acc + 1.0f);
  }

  {
    const size_t row_off = (static_cast<size_t>(layer) * DORY2_ADAPTER_RANK + tid) * DORY2_COND_DIM;
    float ag_acc = __bfloat162float(agate_b[static_cast<size_t>(layer) * DORY2_ADAPTER_RANK + tid]);
    #pragma unroll 4
    for (int c = 0; c < DORY2_COND_DIM; ++c) {
      ag_acc = fmaf(__bfloat162float(agate_w[row_off + c]), s_c[c], ag_acc);
    }
    gate_lut_out[(static_cast<size_t>(layer) * n_lut + lut_i) * DORY2_ADAPTER_RANK + tid] =
        __float2bfloat16_rn(ag_acc);
  }
}

// ============================================================================
// Small-M Fused RMSNorm + FiLM + LoRA-Down (m_tokens <= 8):
//   - Grid: (32, m_tokens) -> 32 CTAs/token x 8 warps/CTA = 256 ranks (1 warp/rank)
//   - 100% coalesced uint4 (8 BF16/load) global reads
//   - Bank-conflict-free 12 KiB FP32 s_y[12][8][32] shared cache
//   - 1 warp cooperatively dots D=3072 in 12 uint4 iterations + __shfl_down_sync
// ============================================================================
template <bool GATE_POST_B>
__global__ void __launch_bounds__(256, 4) rmsnorm_film_lora_down_kernel(
    const HostStepMeta* __restrict__ meta,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ rms_w,
    const __nv_bfloat16* __restrict__ film_lut,
    const __nv_bfloat16* __restrict__ gate_lut,
    const __nv_bfloat16* __restrict__ down_proj_w,
    __nv_bfloat16* __restrict__ y_film_out,
    __nv_bfloat16* __restrict__ h_rank_out,
    float rms_eps) {
  const int r_tile = static_cast<int>(blockIdx.x);
  const int m      = static_cast<int>(blockIdx.y);
  const int tid    = static_cast<int>(threadIdx.x);

  const int seq_tokens = (meta && meta->seq_tokens > 0) ? meta->seq_tokens : 1;
  const int b = m / seq_tokens;
  if (meta && b >= meta->active_batch) {
    return;
  }
  const int lut_idx = resolve_lut_idx(meta, b);

  // [it=0..11][k=0..7][lane=0..31] -> 12 KiB FP32, 0 bank conflicts on read & write
  __shared__ float s_y[12][8][32];

  const uint4* x_vec = reinterpret_cast<const uint4*>(
      x_in + static_cast<size_t>(m) * DORY2_HIDDEN_SIZE);

  float ss = 0.0f;
  for (int v = tid; v < DORY2_HIDDEN_SIZE / 8; v += 256) {
    const int it   = v >> 5;
    const int lane = v & 31;
    const uint4 xv = x_vec[v];
    const float2 f0 = bf16x2_to_float2(xv.x);
    const float2 f1 = bf16x2_to_float2(xv.y);
    const float2 f2 = bf16x2_to_float2(xv.z);
    const float2 f3 = bf16x2_to_float2(xv.w);
    s_y[it][0][lane] = f0.x; ss = fmaf(f0.x, f0.x, ss);
    s_y[it][1][lane] = f0.y; ss = fmaf(f0.y, f0.y, ss);
    s_y[it][2][lane] = f1.x; ss = fmaf(f1.x, f1.x, ss);
    s_y[it][3][lane] = f1.y; ss = fmaf(f1.y, f1.y, ss);
    s_y[it][4][lane] = f2.x; ss = fmaf(f2.x, f2.x, ss);
    s_y[it][5][lane] = f2.y; ss = fmaf(f2.y, f2.y, ss);
    s_y[it][6][lane] = f3.x; ss = fmaf(f3.x, f3.x, ss);
    s_y[it][7][lane] = f3.y; ss = fmaf(f3.y, f3.y, ss);
  }
  const float inv_rms = rsqrtf(block_sum256(ss) * (1.0f / static_cast<float>(DORY2_HIDDEN_SIZE)) + rms_eps);

  const uint4* rms_vec = reinterpret_cast<const uint4*>(rms_w);
  const uint4* sc_vec  = reinterpret_cast<const uint4*>(
      film_lut + (static_cast<size_t>(lut_idx) * 3u + 0u) * DORY2_HIDDEN_SIZE);
  const uint4* sh_vec  = reinterpret_cast<const uint4*>(
      film_lut + (static_cast<size_t>(lut_idx) * 3u + 1u) * DORY2_HIDDEN_SIZE);
  uint4* y_vec = reinterpret_cast<uint4*>(
      y_film_out + static_cast<size_t>(m) * DORY2_HIDDEN_SIZE);

  for (int v = tid; v < DORY2_HIDDEN_SIZE / 8; v += 256) {
    const int it   = v >> 5;
    const int lane = v & 31;
    const uint4 r_u = rms_vec[v];
    const uint4 c_u = sc_vec[v];
    const uint4 h_u = sh_vec[v];
    const uint32_t r_arr[4] = {r_u.x, r_u.y, r_u.z, r_u.w};
    const uint32_t c_arr[4] = {c_u.x, c_u.y, c_u.z, c_u.w};
    const uint32_t h_arr[4] = {h_u.x, h_u.y, h_u.z, h_u.w};
    uint32_t y_arr[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 rf = bf16x2_to_float2(r_arr[p]);
      const float2 cf = bf16x2_to_float2(c_arr[p]);
      const float2 hf = bf16x2_to_float2(h_arr[p]);
      const float y0 = fmaf(s_y[it][p * 2 + 0][lane] * inv_rms * rf.x, cf.x, hf.x);
      const float y1 = fmaf(s_y[it][p * 2 + 1][lane] * inv_rms * rf.y, cf.y, hf.y);
      s_y[it][p * 2 + 0][lane] = y0;
      s_y[it][p * 2 + 1][lane] = y1;
      y_arr[p] = float2_to_bf16x2(y0, y1);
    }
    if (r_tile == 0) {
      y_vec[v] = make_uint4(y_arr[0], y_arr[1], y_arr[2], y_arr[3]);
    }
  }
  __syncthreads();

  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int r    = r_tile * 8 + wid;
  const uint4* w_vec = reinterpret_cast<const uint4*>(
      down_proj_w + static_cast<size_t>(r) * DORY2_HIDDEN_SIZE);

  float acc = 0.0f;
  #pragma unroll 4
  for (int it = 0; it < 12; ++it) {
    const uint4 wu = w_vec[it * 32 + lane];
    const float2 w0 = bf16x2_to_float2(wu.x);
    const float2 w1 = bf16x2_to_float2(wu.y);
    const float2 w2 = bf16x2_to_float2(wu.z);
    const float2 w3 = bf16x2_to_float2(wu.w);
    acc = fmaf(w0.x, s_y[it][0][lane], acc);
    acc = fmaf(w0.y, s_y[it][1][lane], acc);
    acc = fmaf(w1.x, s_y[it][2][lane], acc);
    acc = fmaf(w1.y, s_y[it][3][lane], acc);
    acc = fmaf(w2.x, s_y[it][4][lane], acc);
    acc = fmaf(w2.y, s_y[it][5][lane], acc);
    acc = fmaf(w3.x, s_y[it][6][lane], acc);
    acc = fmaf(w3.y, s_y[it][7][lane], acc);
  }
  acc = warp_sum32(acc);
  if (lane == 0) {
    if constexpr (!GATE_POST_B) {
      const float ag = __bfloat162float(gate_lut[static_cast<size_t>(lut_idx) * DORY2_ADAPTER_RANK + r]);
      acc *= ag;
    }
    h_rank_out[static_cast<size_t>(m) * DORY2_ADAPTER_RANK + r] = __float2bfloat16(acc);
  }
}

// ============================================================================
// Large-M Single-Kernel Fused RMSNorm + FiLM + Tiled LoRA-Down (m_tokens > 8)
//   - BM=32, BN=16, BK=32, Block=64 (8x8 threads, 4x2 FP32 acc/thread)
//   - Exact FP32 y_film feeds directly into tiled GEMM (ZERO double-BF16 rounding)
//   - blockIdx.x == 0 writes y_film_out via coalesced uint4 stores
//   - Grid: (R/16=16, ceil(M/32)) -> reuses down_proj_w across 32 tokens/CTA
//   - 0 bank conflicts on s_A[32][33] and s_B[32][17], 0 B register spill
// ============================================================================
template <bool GATE_POST_B>
__global__ void __launch_bounds__(64, 8) rmsnorm_film_lora_down_tiled_kernel(
    const HostStepMeta* __restrict__ meta,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ rms_w,
    const __nv_bfloat16* __restrict__ film_lut,
    const __nv_bfloat16* __restrict__ gate_lut,
    const __nv_bfloat16* __restrict__ down_proj_w,
    __nv_bfloat16* __restrict__ y_film_out,
    __nv_bfloat16* __restrict__ h_rank_out,
    int32_t m_tokens,
    float rms_eps) {
  const int r_tile = static_cast<int>(blockIdx.x);
  const int r_base = r_tile * 16;
  const int m_base = static_cast<int>(blockIdx.y) * 32;
  const int tid    = static_cast<int>(threadIdx.x);

  const int seq_tokens = (meta && meta->seq_tokens > 0) ? meta->seq_tokens : 1;
  int max_m = m_tokens;
  if (meta) {
    const int active_m = meta->active_batch * seq_tokens;
    if (active_m < max_m) max_m = active_m;
  }
  if (m_base >= max_m) {
    return;
  }

  __shared__ float s_inv_rms[32];
  __shared__ int32_t s_lut[32];
  __shared__ float s_A[32][33];
  __shared__ float s_B[32][17];

  // Prelude: 2 warps cooperatively compute inv_rms and lut_idx for <=32 tokens
  {
    const int wid  = tid >> 5;   // 0..1
    const int lane = tid & 31;   // 0..31
    for (int m_loc = wid; m_loc < 32; m_loc += 2) {
      const int m_glb = m_base + m_loc;
      if (m_glb < max_m) {
        const uint4* x_vec = reinterpret_cast<const uint4*>(
            x_in + static_cast<size_t>(m_glb) * DORY2_HIDDEN_SIZE);
        float ss = 0.0f;
        #pragma unroll 4
        for (int it = 0; it < 12; ++it) {
          const uint4 xv = x_vec[it * 32 + lane];
          const float2 f0 = bf16x2_to_float2(xv.x);
          const float2 f1 = bf16x2_to_float2(xv.y);
          const float2 f2 = bf16x2_to_float2(xv.z);
          const float2 f3 = bf16x2_to_float2(xv.w);
          ss = fmaf(f0.x, f0.x, ss);
          ss = fmaf(f0.y, f0.y, ss);
          ss = fmaf(f1.x, f1.x, ss);
          ss = fmaf(f1.y, f1.y, ss);
          ss = fmaf(f2.x, f2.x, ss);
          ss = fmaf(f2.y, f2.y, ss);
          ss = fmaf(f3.x, f3.x, ss);
          ss = fmaf(f3.y, f3.y, ss);
        }
        ss = warp_sum32(ss);
        if (lane == 0) {
          s_inv_rms[m_loc] = rsqrtf(ss * (1.0f / static_cast<float>(DORY2_HIDDEN_SIZE)) + rms_eps);
          s_lut[m_loc] = resolve_lut_idx(meta, m_glb / seq_tokens);
        }
      } else if (lane == 0) {
        s_inv_rms[m_loc] = 0.0f;
        s_lut[m_loc] = 0;
      }
    }
  }
  __syncthreads();

  const int ld_row = tid >> 2;  // 0..15
  const int ld_kg  = tid & 3;   // 0..3 -> 8 BF16s per group
  const int k0     = ld_kg * 8;

  const int tm = tid >> 3;      // 0..7
  const int tn = tid & 7;       // 0..7

  float acc00 = 0.0f, acc01 = 0.0f;
  float acc10 = 0.0f, acc11 = 0.0f;
  float acc20 = 0.0f, acc21 = 0.0f;
  float acc30 = 0.0f, acc31 = 0.0f;

  const int r_glb = r_base + ld_row;
  const __nv_bfloat16* w_row_base = down_proj_w + static_cast<size_t>(r_glb) * DORY2_HIDDEN_SIZE;

  for (int k_base = 0; k_base < DORY2_HIDDEN_SIZE; k_base += 32) {
    const uint4 r_u = *reinterpret_cast<const uint4*>(rms_w + k_base + k0);
    const uint32_t ra[4] = {r_u.x, r_u.y, r_u.z, r_u.w};

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int m_loc = ld_row + p * 16;
      const int m_glb = m_base + m_loc;
      if (m_glb < max_m) {
        const float inv_r = s_inv_rms[m_loc];
        const int lut_i   = s_lut[m_loc];
        const uint4 x_u = *reinterpret_cast<const uint4*>(
            x_in + static_cast<size_t>(m_glb) * DORY2_HIDDEN_SIZE + k_base + k0);
        const uint4 c_u = *reinterpret_cast<const uint4*>(
            film_lut + (static_cast<size_t>(lut_i) * 3u + 0u) * DORY2_HIDDEN_SIZE + k_base + k0);
        const uint4 h_u = *reinterpret_cast<const uint4*>(
            film_lut + (static_cast<size_t>(lut_i) * 3u + 1u) * DORY2_HIDDEN_SIZE + k_base + k0);
        const uint32_t xa[4] = {x_u.x, x_u.y, x_u.z, x_u.w};
        const uint32_t ca[4] = {c_u.x, c_u.y, c_u.z, c_u.w};
        const uint32_t ha[4] = {h_u.x, h_u.y, h_u.z, h_u.w};
        uint32_t ya[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 xf = bf16x2_to_float2(xa[q]);
          const float2 rf = bf16x2_to_float2(ra[q]);
          const float2 cf = bf16x2_to_float2(ca[q]);
          const float2 hf = bf16x2_to_float2(ha[q]);
          const float y0 = fmaf(xf.x * inv_r * rf.x, cf.x, hf.x);
          const float y1 = fmaf(xf.y * inv_r * rf.y, cf.y, hf.y);
          s_A[k0 + q * 2 + 0][m_loc] = y0;
          s_A[k0 + q * 2 + 1][m_loc] = y1;
          ya[q] = float2_to_bf16x2(y0, y1);
        }
        if (r_tile == 0) {
          *reinterpret_cast<uint4*>(
              y_film_out + static_cast<size_t>(m_glb) * DORY2_HIDDEN_SIZE + k_base + k0) =
              make_uint4(ya[0], ya[1], ya[2], ya[3]);
        }
      } else {
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
          s_A[k0 + q][m_loc] = 0.0f;
        }
      }
    }

    {
      const uint4 b_u = *reinterpret_cast<const uint4*>(w_row_base + k_base + k0);
      const float2 f0 = bf16x2_to_float2(b_u.x);
      const float2 f1 = bf16x2_to_float2(b_u.y);
      const float2 f2 = bf16x2_to_float2(b_u.z);
      const float2 f3 = bf16x2_to_float2(b_u.w);
      s_B[k0 + 0][ld_row] = f0.x; s_B[k0 + 1][ld_row] = f0.y;
      s_B[k0 + 2][ld_row] = f1.x; s_B[k0 + 3][ld_row] = f1.y;
      s_B[k0 + 4][ld_row] = f2.x; s_B[k0 + 5][ld_row] = f2.y;
      s_B[k0 + 6][ld_row] = f3.x; s_B[k0 + 7][ld_row] = f3.y;
    }

    __syncthreads();

    #pragma unroll 8
    for (int k = 0; k < 32; ++k) {
      const float a0 = s_A[k][tm];
      const float a1 = s_A[k][tm + 8];
      const float a2 = s_A[k][tm + 16];
      const float a3 = s_A[k][tm + 24];
      const float b0 = s_B[k][tn];
      const float b1 = s_B[k][tn + 8];
      acc00 = fmaf(a0, b0, acc00); acc01 = fmaf(a0, b1, acc01);
      acc10 = fmaf(a1, b0, acc10); acc11 = fmaf(a1, b1, acc11);
      acc20 = fmaf(a2, b0, acc20); acc21 = fmaf(a2, b1, acc21);
      acc30 = fmaf(a3, b0, acc30); acc31 = fmaf(a3, b1, acc31);
    }

    __syncthreads();
  }

  const int r0 = r_base + tn;
  const int r1 = r_base + tn + 8;
  float out_vals[4][2] = {{acc00, acc01}, {acc10, acc11}, {acc20, acc21}, {acc30, acc31}};

  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int m_loc = tm + i * 8;
    const int m_glb = m_base + m_loc;
    if (m_glb < max_m) {
      float v0 = out_vals[i][0];
      float v1 = out_vals[i][1];
      if constexpr (!GATE_POST_B) {
        const size_t g_off = static_cast<size_t>(s_lut[m_loc]) * DORY2_ADAPTER_RANK;
        v0 *= __bfloat162float(gate_lut[g_off + r0]);
        v1 *= __bfloat162float(gate_lut[g_off + r1]);
      }
      h_rank_out[static_cast<size_t>(m_glb) * DORY2_ADAPTER_RANK + r0] = __float2bfloat16(v0);
      h_rank_out[static_cast<size_t>(m_glb) * DORY2_ADAPTER_RANK + r1] = __float2bfloat16(v1);
    }
  }
}

// ============================================================================
// LoRA-Up + Residual Gate + Optional Seam Epilogue:
//   1. No-LoRA vectorized uint4 path
//   2. Small-M (m_tokens <= 8): Grid (32, m_tokens), 1 warp = 1 uint4 over R=256
//   3. Large-M (m_tokens > 8): Tiled BM=32, BN=16, BK=32 GEMM + fused epilogue
// ============================================================================
template <bool APPLY_SEAM>
__global__ void __launch_bounds__(256, 4) lora_up_nolora_epilogue_kernel(
    const HostStepMeta* __restrict__ meta,
    const __nv_bfloat16* __restrict__ x_res,
    const __nv_bfloat16* __restrict__ mixer_out,
    const __nv_bfloat16* __restrict__ film_lut,
    const __nv_bfloat16* __restrict__ prev_state,
    const __nv_bfloat16* __restrict__ beta_state,
    const __nv_bfloat16* __restrict__ seam_lut,
    __nv_bfloat16* __restrict__ out_state) {
  const int m   = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  const int seq_tokens = (meta && meta->seq_tokens > 0) ? meta->seq_tokens : 1;
  const int b = m / seq_tokens;
  if (meta && b >= meta->active_batch) {
    return;
  }
  const int lut_idx = resolve_lut_idx(meta, b);

  const size_t row_off = static_cast<size_t>(m) * DORY2_HIDDEN_SIZE;
  const uint4* x_vec   = reinterpret_cast<const uint4*>(x_res + row_off);
  const uint4* mix_vec = reinterpret_cast<const uint4*>(mixer_out + row_off);
  const uint4* g_vec   = reinterpret_cast<const uint4*>(
      film_lut + (static_cast<size_t>(lut_idx) * 3u + 2u) * DORY2_HIDDEN_SIZE);
  const uint4* p_vec = APPLY_SEAM ? reinterpret_cast<const uint4*>(prev_state + row_off) : nullptr;
  const uint4* b_vec = APPLY_SEAM ? reinterpret_cast<const uint4*>(beta_state + row_off) : nullptr;
  const uint4* e_vec = APPLY_SEAM
                           ? reinterpret_cast<const uint4*>(
                                 seam_lut + (static_cast<size_t>(lut_idx) * 4u + 3u) * DORY2_HIDDEN_SIZE)
                           : nullptr;
  uint4* out_vec = reinterpret_cast<uint4*>(out_state + row_off);

  for (int v = tid; v < DORY2_HIDDEN_SIZE / 8; v += 256) {
    const uint4 xu = x_vec[v];
    const uint4 mu = mix_vec[v];
    const uint4 gu = g_vec[v];
    const uint32_t xa[4] = {xu.x, xu.y, xu.z, xu.w};
    const uint32_t ma[4] = {mu.x, mu.y, mu.z, mu.w};
    const uint32_t ga[4] = {gu.x, gu.y, gu.z, gu.w};
    uint32_t oa[4];
    if constexpr (APPLY_SEAM) {
      const uint4 pu = p_vec[v];
      const uint4 bu = b_vec[v];
      const uint4 eu = e_vec[v];
      const uint32_t pa[4] = {pu.x, pu.y, pu.z, pu.w};
      const uint32_t ba[4] = {bu.x, bu.y, bu.z, bu.w};
      const uint32_t ea[4] = {eu.x, eu.y, eu.z, eu.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 xf = bf16x2_to_float2(xa[p]);
        const float2 mf = bf16x2_to_float2(ma[p]);
        const float2 gf = bf16x2_to_float2(ga[p]);
        const float2 pf = bf16x2_to_float2(pa[p]);
        const float2 bf = bf16x2_to_float2(ba[p]);
        const float2 ef = bf16x2_to_float2(ea[p]);
        const float xr0 = fmaf(mf.x, gf.x, xf.x);
        const float xr1 = fmaf(mf.y, gf.y, xf.y);
        const float sn0 = fmaf(ef.x * bf.x, xr0 - pf.x, pf.x);
        const float sn1 = fmaf(ef.y * bf.y, xr1 - pf.y, pf.y);
        oa[p] = float2_to_bf16x2(sn0, sn1);
      }
    } else {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 xf = bf16x2_to_float2(xa[p]);
        const float2 mf = bf16x2_to_float2(ma[p]);
        const float2 gf = bf16x2_to_float2(ga[p]);
        oa[p] = float2_to_bf16x2(fmaf(mf.x, gf.x, xf.x), fmaf(mf.y, gf.y, xf.y));
      }
    }
    out_vec[v] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
  }
}

template <bool APPLY_SEAM>
__global__ void __launch_bounds__(256, 4) lora_up_add_seam_epilogue_kernel(
    const HostStepMeta* __restrict__ meta,
    const __nv_bfloat16* __restrict__ x_res,
    const __nv_bfloat16* __restrict__ mixer_out,
    const __nv_bfloat16* __restrict__ h_rank,
    const __nv_bfloat16* __restrict__ up_proj_w,
    const __nv_bfloat16* __restrict__ film_lut,
    const __nv_bfloat16* __restrict__ prev_state,
    const __nv_bfloat16* __restrict__ beta_state,
    const __nv_bfloat16* __restrict__ seam_lut,
    __nv_bfloat16* __restrict__ out_state) {
  const int h_tile = static_cast<int>(blockIdx.x);
  const int m      = static_cast<int>(blockIdx.y);
  const int tid    = static_cast<int>(threadIdx.x);

  const int seq_tokens = (meta && meta->seq_tokens > 0) ? meta->seq_tokens : 1;
  const int b = m / seq_tokens;
  if (meta && b >= meta->active_batch) {
    return;
  }
  const int lut_idx = resolve_lut_idx(meta, b);

  // [k=0..7][lane=0..31] -> 1 KiB FP32, 0 bank conflicts on read & write
  __shared__ float s_rank[8][32];
  if (tid < 32) {
    const uint4 hr = reinterpret_cast<const uint4*>(
        h_rank + static_cast<size_t>(m) * DORY2_ADAPTER_RANK)[tid];
    const float2 f0 = bf16x2_to_float2(hr.x);
    const float2 f1 = bf16x2_to_float2(hr.y);
    const float2 f2 = bf16x2_to_float2(hr.z);
    const float2 f3 = bf16x2_to_float2(hr.w);
    s_rank[0][tid] = f0.x; s_rank[1][tid] = f0.y;
    s_rank[2][tid] = f1.x; s_rank[3][tid] = f1.y;
    s_rank[4][tid] = f2.x; s_rank[5][tid] = f2.y;
    s_rank[6][tid] = f3.x; s_rank[7][tid] = f3.y;
  }
  __syncthreads();

  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int h_base = h_tile * 96;  // 32 CTAs * 96 = 3072

  const size_t row_off = static_cast<size_t>(m) * DORY2_HIDDEN_SIZE;
  const __nv_bfloat16* gate_ptr =
      film_lut + (static_cast<size_t>(lut_idx) * 3u + 2u) * DORY2_HIDDEN_SIZE;
  const __nv_bfloat16* exit_g_ptr =
      APPLY_SEAM ? (seam_lut + (static_cast<size_t>(lut_idx) * 4u + 3u) * DORY2_HIDDEN_SIZE) : nullptr;

  // Pre-load lane 8 rank values into registers (reused across all 12 rows)
  const float r0 = s_rank[0][lane];
  const float r1 = s_rank[1][lane];
  const float r2 = s_rank[2][lane];
  const float r3 = s_rank[3][lane];
  const float r4 = s_rank[4][lane];
  const float r5 = s_rank[5][lane];
  const float r6 = s_rank[6][lane];
  const float r7 = s_rank[7][lane];

  #pragma unroll 4
  for (int i = 0; i < 12; ++i) {
    const int h = h_base + i * 8 + wid;
    const uint4 wu = reinterpret_cast<const uint4*>(
        up_proj_w + static_cast<size_t>(h) * DORY2_ADAPTER_RANK)[lane];
    const float2 w0 = bf16x2_to_float2(wu.x);
    const float2 w1 = bf16x2_to_float2(wu.y);
    const float2 w2 = bf16x2_to_float2(wu.z);
    const float2 w3 = bf16x2_to_float2(wu.w);

    float dot = fmaf(w0.x, r0, w0.y * r1);
    dot = fmaf(w1.x, r2, dot);
    dot = fmaf(w1.y, r3, dot);
    dot = fmaf(w2.x, r4, dot);
    dot = fmaf(w2.y, r5, dot);
    dot = fmaf(w3.x, r6, dot);
    dot = fmaf(w3.y, r7, dot);
    const float lora_delta = warp_sum32(dot);

    if (lane == 0) {
      const float xr = fmaf(__bfloat162float(mixer_out[row_off + h]) + lora_delta,
                            __bfloat162float(gate_ptr[h]),
                            __bfloat162float(x_res[row_off + h]));
      if constexpr (APPLY_SEAM) {
        const float s_prev = __bfloat162float(prev_state[row_off + h]);
        const float beta_v = __bfloat162float(beta_state[row_off + h]);
        const float exit_g = __bfloat162float(exit_g_ptr[h]);
        const float s_next = fmaf(exit_g * beta_v, xr - s_prev, s_prev);
        out_state[row_off + h] = __float2bfloat16(s_next);
      } else {
        out_state[row_off + h] = __float2bfloat16(xr);
      }
    }
  }
}

template <bool APPLY_SEAM>
__global__ void __launch_bounds__(64, 8) lora_up_add_seam_tiled_kernel(
    const HostStepMeta* __restrict__ meta,
    const __nv_bfloat16* __restrict__ x_res,
    const __nv_bfloat16* __restrict__ mixer_out,
    const __nv_bfloat16* __restrict__ h_rank,
    const __nv_bfloat16* __restrict__ up_proj_w,
    const __nv_bfloat16* __restrict__ film_lut,
    const __nv_bfloat16* __restrict__ prev_state,
    const __nv_bfloat16* __restrict__ beta_state,
    const __nv_bfloat16* __restrict__ seam_lut,
    __nv_bfloat16* __restrict__ out_state,
    int32_t m_tokens) {
  const int h_base = static_cast<int>(blockIdx.x) * 16;
  const int m_base = static_cast<int>(blockIdx.y) * 32;
  const int tid    = static_cast<int>(threadIdx.x);

  const int seq_tokens = (meta && meta->seq_tokens > 0) ? meta->seq_tokens : 1;
  int max_m = m_tokens;
  if (meta) {
    const int active_m = meta->active_batch * seq_tokens;
    if (active_m < max_m) max_m = active_m;
  }
  if (m_base >= max_m) {
    return;
  }

  __shared__ float s_A[32][33];
  __shared__ float s_B[32][17];

  const int ld_row = tid >> 2;  // 0..15
  const int ld_kg  = tid & 3;   // 0..3
  const int k0     = ld_kg * 8;

  const int tm = tid >> 3;      // 0..7
  const int tn = tid & 7;       // 0..7

  float acc00 = 0.0f, acc01 = 0.0f;
  float acc10 = 0.0f, acc11 = 0.0f;
  float acc20 = 0.0f, acc21 = 0.0f;
  float acc30 = 0.0f, acc31 = 0.0f;

  const __nv_bfloat16* u_row_base =
      up_proj_w + static_cast<size_t>(h_base + ld_row) * DORY2_ADAPTER_RANK;

  for (int k_base = 0; k_base < DORY2_ADAPTER_RANK; k_base += 32) {
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int m_loc = ld_row + p * 16;
      const int m_glb = m_base + m_loc;
      uint4 a_u = make_uint4(0u, 0u, 0u, 0u);
      if (m_glb < max_m) {
        a_u = *reinterpret_cast<const uint4*>(
            h_rank + static_cast<size_t>(m_glb) * DORY2_ADAPTER_RANK + k_base + k0);
      }
      const float2 f0 = bf16x2_to_float2(a_u.x);
      const float2 f1 = bf16x2_to_float2(a_u.y);
      const float2 f2 = bf16x2_to_float2(a_u.z);
      const float2 f3 = bf16x2_to_float2(a_u.w);
      s_A[k0 + 0][m_loc] = f0.x; s_A[k0 + 1][m_loc] = f0.y;
      s_A[k0 + 2][m_loc] = f1.x; s_A[k0 + 3][m_loc] = f1.y;
      s_A[k0 + 4][m_loc] = f2.x; s_A[k0 + 5][m_loc] = f2.y;
      s_A[k0 + 6][m_loc] = f3.x; s_A[k0 + 7][m_loc] = f3.y;
    }

    {
      const uint4 b_u = *reinterpret_cast<const uint4*>(u_row_base + k_base + k0);
      const float2 f0 = bf16x2_to_float2(b_u.x);
      const float2 f1 = bf16x2_to_float2(b_u.y);
      const float2 f2 = bf16x2_to_float2(b_u.z);
      const float2 f3 = bf16x2_to_float2(b_u.w);
      s_B[k0 + 0][ld_row] = f0.x; s_B[k0 + 1][ld_row] = f0.y;
      s_B[k0 + 2][ld_row] = f1.x; s_B[k0 + 3][ld_row] = f1.y;
      s_B[k0 + 4][ld_row] = f2.x; s_B[k0 + 5][ld_row] = f2.y;
      s_B[k0 + 6][ld_row] = f3.x; s_B[k0 + 7][ld_row] = f3.y;
    }

    __syncthreads();

    #pragma unroll 8
    for (int k = 0; k < 32; ++k) {
      const float a0 = s_A[k][tm];
      const float a1 = s_A[k][tm + 8];
      const float a2 = s_A[k][tm + 16];
      const float a3 = s_A[k][tm + 24];
      const float b0 = s_B[k][tn];
      const float b1 = s_B[k][tn + 8];
      acc00 = fmaf(a0, b0, acc00); acc01 = fmaf(a0, b1, acc01);
      acc10 = fmaf(a1, b0, acc10); acc11 = fmaf(a1, b1, acc11);
      acc20 = fmaf(a2, b0, acc20); acc21 = fmaf(a2, b1, acc21);
      acc30 = fmaf(a3, b0, acc30); acc31 = fmaf(a3, b1, acc31);
    }

    __syncthreads();
  }

  const int h0 = h_base + tn;
  const int h1 = h_base + tn + 8;
  float out_vals[4][2] = {{acc00, acc01}, {acc10, acc11}, {acc20, acc21}, {acc30, acc31}};

  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int m_glb = m_base + tm + i * 8;
    if (m_glb < max_m) {
      const int b = m_glb / seq_tokens;
      const int lut_idx = resolve_lut_idx(meta, b);
      const size_t row_off = static_cast<size_t>(m_glb) * DORY2_HIDDEN_SIZE;
      const __nv_bfloat16* gate_ptr =
          film_lut + (static_cast<size_t>(lut_idx) * 3u + 2u) * DORY2_HIDDEN_SIZE;
      const __nv_bfloat16* exit_g_ptr =
          APPLY_SEAM ? (seam_lut + (static_cast<size_t>(lut_idx) * 4u + 3u) * DORY2_HIDDEN_SIZE) : nullptr;

      const int hs[2] = {h0, h1};
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int h = hs[j];
        const float xr = fmaf(__bfloat162float(mixer_out[row_off + h]) + out_vals[i][j],
                              __bfloat162float(gate_ptr[h]),
                              __bfloat162float(x_res[row_off + h]));
        if constexpr (APPLY_SEAM) {
          const float s_prev = __bfloat162float(prev_state[row_off + h]);
          const float beta_v = __bfloat162float(beta_state[row_off + h]);
          const float exit_g = __bfloat162float(exit_g_ptr[h]);
          out_state[row_off + h] = __float2bfloat16(fmaf(exit_g * beta_v, xr - s_prev, s_prev));
        } else {
          out_state[row_off + h] = __float2bfloat16(xr);
        }
      }
    }
  }
}

cudaError_t init_cond_film_lut_slab(CondFilmLutSlab* slab, cudaStream_t stream) {
  if (!slab) return cudaErrorInvalidValue;
  cudaError_t err = cudaMalloc(&slab->base_ptr, CondFilmLutSlab::kTotalBytes);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(slab->base_ptr, 0, CondFilmLutSlab::kTotalBytes, stream);
  if (err != cudaSuccess) return err;

  __nv_bfloat16* p = static_cast<__nv_bfloat16*>(slab->base_ptr);
  slab->film_lut_R = p; p += CondFilmLutSlab::kFilmRElems;
  slab->film_lut_O = p; p += CondFilmLutSlab::kFilmOElems;
  slab->gate_lut_R = p; p += CondFilmLutSlab::kGateRElems;
  slab->gate_lut_O = p; p += CondFilmLutSlab::kGateOElems;
  slab->seam_lut   = p;
  return cudaSuccess;
}

cudaError_t pin_cond_luts_in_l2(const CondFilmLutSlab& slab, cudaStream_t stream) {
  if (!slab.base_ptr) return cudaErrorInvalidValue;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return cudaSuccess;
  int max_persist = 0;
  cudaError_t attr_err = cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
  if (attr_err != cudaSuccess || max_persist <= 0) {
    // Turing (sm_75, e.g. T4/T2000) does not support persisting L2 cache windows; clean no-op.
    return cudaSuccess;
  }
  const size_t req_persist = (static_cast<size_t>(max_persist) < 8u * 1024u * 1024u)
                                 ? static_cast<size_t>(max_persist)
                                 : (8u * 1024u * 1024u);
  cudaError_t lim_err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, req_persist);
  if (lim_err != cudaSuccess && lim_err != cudaErrorNotSupported) {
    return lim_err;
  }
  cudaStreamAttrValue attr{};
  attr.accessPolicyWindow.base_ptr  = slab.base_ptr;
  attr.accessPolicyWindow.num_bytes =
      (CondFilmLutSlab::kTotalBytes <= req_persist) ? CondFilmLutSlab::kTotalBytes : req_persist;
  attr.accessPolicyWindow.hitRatio  = 1.0f;
  attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
  attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
  cudaError_t set_err = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
  if (set_err == cudaErrorNotSupported) return cudaSuccess;
  return set_err;
}

cudaError_t destroy_cond_film_lut_slab(CondFilmLutSlab* slab) {
  if (!slab) return cudaErrorInvalidValue;
  cudaError_t err = cudaSuccess;
  if (slab->base_ptr) {
    err = cudaFree(slab->base_ptr);
  }
  *slab = CondFilmLutSlab{};
  return err;
}

cudaError_t launch_build_cond_luts(
    const __nv_bfloat16* cond_vecs_core,
    const __nv_bfloat16* cond_vecs_coda,
    const __nv_bfloat16* gamma_w_core,
    const __nv_bfloat16* gamma_b_core,
    const __nv_bfloat16* beta_w_core,
    const __nv_bfloat16* beta_b_core,
    const __nv_bfloat16* gate_w_core,
    const __nv_bfloat16* gate_b_core,
    const __nv_bfloat16* agate_w_core,
    const __nv_bfloat16* agate_b_core,
    CondFilmLutSlab slab,
    cudaStream_t stream) {
  (void)cond_vecs_coda;
  dim3 grid(DORY2_CORE_N, DORY2_CORE_LUT_ENTRIES, 1);
  dim3 block(256, 1, 1);
  build_cond_film_lut_kernel<<<grid, block, 0, stream>>>(
      cond_vecs_core, gamma_w_core, gamma_b_core, beta_w_core, beta_b_core,
      gate_w_core, gate_b_core, agate_w_core, agate_b_core,
      slab.film_lut_R, slab.gate_lut_R, DORY2_CORE_LUT_ENTRIES);
  return cudaGetLastError();
}

cudaError_t launch_build_cond_luts_range(
    const __nv_bfloat16* cond_vecs,
    const __nv_bfloat16* gamma_w,
    const __nv_bfloat16* gamma_b,
    const __nv_bfloat16* beta_w,
    const __nv_bfloat16* beta_b,
    const __nv_bfloat16* gate_w,
    const __nv_bfloat16* gate_b,
    const __nv_bfloat16* agate_w,
    const __nv_bfloat16* agate_b,
    __nv_bfloat16* film_lut_out,
    __nv_bfloat16* gate_lut_out,
    int32_t n_layers,
    int32_t n_lut,
    cudaStream_t stream) {
  if (n_layers <= 0 || n_lut <= 0) return cudaErrorInvalidValue;
  dim3 grid(static_cast<unsigned int>(n_layers), static_cast<unsigned int>(n_lut), 1);
  dim3 block(256, 1, 1);
  build_cond_film_lut_kernel<<<grid, block, 0, stream>>>(
      cond_vecs, gamma_w, gamma_b, beta_w, beta_b,
      gate_w, gate_b, agate_w, agate_b,
      film_lut_out, gate_lut_out, n_lut);
  return cudaGetLastError();
}

cudaError_t launch_rmsnorm_film_lora_down(
    const HostStepMeta* d_meta,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* rms_w,
    const __nv_bfloat16* film_lut,
    const __nv_bfloat16* gate_lut,
    const __nv_bfloat16* down_proj_w,
    __nv_bfloat16* y_film_out,
    __nv_bfloat16* h_rank_out,
    int32_t m_tokens,
    float rms_eps,
    bool gate_post_b,
    cudaStream_t stream) {
  if (m_tokens <= 0) return cudaSuccess;

  if (m_tokens <= kCondSmallMThreshold) {
    dim3 grid(DORY2_ADAPTER_RANK / 8, static_cast<unsigned int>(m_tokens), 1);
    dim3 block(256, 1, 1);
    if (!gate_post_b) {
      rmsnorm_film_lora_down_kernel<false><<<grid, block, 0, stream>>>(
          d_meta, x_in, rms_w, film_lut, gate_lut, down_proj_w, y_film_out, h_rank_out, rms_eps);
    } else {
      rmsnorm_film_lora_down_kernel<true><<<grid, block, 0, stream>>>(
          d_meta, x_in, rms_w, film_lut, gate_lut, down_proj_w, y_film_out, h_rank_out, rms_eps);
    }
    return cudaGetLastError();
  }

  dim3 grid_tiled(DORY2_ADAPTER_RANK / 16, static_cast<unsigned int>((m_tokens + 31) / 32), 1);
  dim3 block_tiled(64, 1, 1);
  if (!gate_post_b) {
    rmsnorm_film_lora_down_tiled_kernel<false><<<grid_tiled, block_tiled, 0, stream>>>(
        d_meta, x_in, rms_w, film_lut, gate_lut, down_proj_w, y_film_out, h_rank_out, m_tokens, rms_eps);
  } else {
    rmsnorm_film_lora_down_tiled_kernel<true><<<grid_tiled, block_tiled, 0, stream>>>(
        d_meta, x_in, rms_w, film_lut, gate_lut, down_proj_w, y_film_out, h_rank_out, m_tokens, rms_eps);
  }
  return cudaGetLastError();
}

cudaError_t launch_lora_up_add_seam_epilogue(
    const HostStepMeta* d_meta,
    const __nv_bfloat16* x_res,
    const __nv_bfloat16* mixer_out,
    const __nv_bfloat16* h_rank,
    const __nv_bfloat16* up_proj_w,
    const __nv_bfloat16* film_lut,
    const __nv_bfloat16* prev_state,
    const __nv_bfloat16* beta_state,
    const __nv_bfloat16* seam_lut,
    __nv_bfloat16* out_state,
    int32_t m_tokens,
    bool apply_seam,
    cudaStream_t stream) {
  if (m_tokens <= 0) return cudaSuccess;

  if (h_rank == nullptr || up_proj_w == nullptr) {
    dim3 grid(static_cast<unsigned int>(m_tokens), 1, 1);
    dim3 block(256, 1, 1);
    if (apply_seam) {
      lora_up_nolora_epilogue_kernel<true><<<grid, block, 0, stream>>>(
          d_meta, x_res, mixer_out, film_lut, prev_state, beta_state, seam_lut, out_state);
    } else {
      lora_up_nolora_epilogue_kernel<false><<<grid, block, 0, stream>>>(
          d_meta, x_res, mixer_out, film_lut, prev_state, beta_state, seam_lut, out_state);
    }
    return cudaGetLastError();
  }

  if (m_tokens <= kCondSmallMThreshold) {
    dim3 grid(DORY2_HIDDEN_SIZE / 96, static_cast<unsigned int>(m_tokens), 1);
    dim3 block(256, 1, 1);
    if (apply_seam) {
      lora_up_add_seam_epilogue_kernel<true><<<grid, block, 0, stream>>>(
          d_meta, x_res, mixer_out, h_rank, up_proj_w, film_lut, prev_state, beta_state, seam_lut, out_state);
    } else {
      lora_up_add_seam_epilogue_kernel<false><<<grid, block, 0, stream>>>(
          d_meta, x_res, mixer_out, h_rank, up_proj_w, film_lut, prev_state, beta_state, seam_lut, out_state);
    }
    return cudaGetLastError();
  }

  dim3 grid_tiled(DORY2_HIDDEN_SIZE / 16, static_cast<unsigned int>((m_tokens + 31) / 32), 1);
  dim3 block_tiled(64, 1, 1);
  if (apply_seam) {
    lora_up_add_seam_tiled_kernel<true><<<grid_tiled, block_tiled, 0, stream>>>(
        d_meta, x_res, mixer_out, h_rank, up_proj_w, film_lut, prev_state, beta_state, seam_lut, out_state, m_tokens);
  } else {
    lora_up_add_seam_tiled_kernel<false><<<grid_tiled, block_tiled, 0, stream>>>(
        d_meta, x_res, mixer_out, h_rank, up_proj_w, film_lut, prev_state, beta_state, seam_lut, out_state, m_tokens);
  }
  return cudaGetLastError();
}

}  // namespace dory_l4
