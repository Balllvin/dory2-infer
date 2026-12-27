// SM89 (NVIDIA L4) & SM75 (T4/Quadro T2000) M=3 Householder TreeWY Speculative
// Tree Verification & Ancestor-Only State Reconstruction Kernels.
// Compiled WITHOUT --use_fast_math for exact FP32 numerical stability (< 1e-5).

#include "dory_l4_kernels.cuh"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace dory_l4 {

namespace {

constexpr int kTreeMaxNodes = DORY2_TREEWY_MAX_NODES;                  // 16
constexpr int kTreeMaxVLen  = DORY2_GDP_M_HH * kTreeMaxNodes;          // 48
constexpr int kTreeLPairs   = (kTreeMaxVLen * (kTreeMaxVLen - 1)) / 2; // 1128

__device__ __forceinline__ void halfwarp_sum16_x4(float& a0, float& a1, float& a2, float& a3) {
  #pragma unroll
  for (int off = 8; off >= 1; off >>= 1) {
    a0 += __shfl_xor_sync(0xffffffffu, a0, off, 16);
    a1 += __shfl_xor_sync(0xffffffffu, a1, off, 16);
    a2 += __shfl_xor_sync(0xffffffffu, a2, off, 16);
    a3 += __shfl_xor_sync(0xffffffffu, a3, off, 16);
  }
}

__device__ __forceinline__ float warp_sum32(float v) {
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ void warp_sum32_x3(float& d0, float& d1, float& d2) {
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    d0 += __shfl_xor_sync(0xffffffffu, d0, off);
    d1 += __shfl_xor_sync(0xffffffffu, d1, off);
    d2 += __shfl_xor_sync(0xffffffffu, d2, off);
  }
}

// ============================================================================
// m3_treewy_verify_f32_kernel
//   - 1 CTA per (b, hv), 128 threads = 4 warps (8 half-warps of 16 threads)
//   - S0[V=32, K=64] stays 100% register-resident: 4 V-rows x float4 K = 16 regs/thr
//   - Total SMEM = 25,344 B (24.75 KiB -> 2 CTAs/SM on SM75 64 KiB, 4 CTAs/SM on SM89 100 KiB)
//   - Strictly lower-triangular packed Gram matrix L = diag(beta) * G_tree unioned
//     with q[16][64] (L is dead before Phase 4 query readout)
//   - Interleaved 4-way half-warp reductions for S0@K and S0@Q, 3-way interleaved
//     warp reductions for G_tree and Q_tree, and node-unrolled zero-barrier
//     forward substitution in SMEM
//   - Exact match to M3TreeWYVerifier in python/eagle3_packloop.py
// ============================================================================
struct alignas(16) TreeWyVerifySmem {
  float    k[kTreeMaxVLen][DORY2_GDP_DK];          // 12,288 B (16B aligned)
  float    v_tilde[kTreeMaxVLen][DORY2_GDP_DV];    //  6,144 B (stride 32 -> 0 bank conflicts)
  union alignas(16) {
    float  L[kTreeLPairs];                         //  4,512 B (strictly lower-tri packed)
    float  q[kTreeMaxNodes][DORY2_GDP_DK];         //  4,096 B (16B aligned)
  } lq;                                            //  4,512 B
  float    decay[kTreeMaxNodes][kTreeMaxNodes];    //  1,024 B (exp(cum_g[u]-cum_g[w]) or 0)
  union {
    struct {
      float beta[kTreeMaxVLen];                    //    192 B (dead before Phase 4)
      float cum_log_g[kTreeMaxNodes];              //     64 B (dead before Phase 4)
    } pre;
    float  tmp_v[4][DORY2_GDP_DV];                 //    512 B (used only in Phase 4)
  } phase;                                         //    512 B
  float    qk[4][kTreeMaxVLen];                    //    768 B (used only in Phase 4)
  float    exp_cum_g[kTreeMaxNodes];               //     64 B
  uint16_t anc_node[kTreeMaxNodes];                //     32 B
};

__global__ void __launch_bounds__(128, 4) m3_treewy_verify_f32_kernel(
    const float* __restrict__ s0,          // [B, HV=96, V=32, K=64]
    const int32_t* __restrict__ parent,    // [N]
    const float* __restrict__ q,           // [B, N, H=8, K=64]
    const float* __restrict__ k,           // [B, N, 3, H=8, K=64]
    const float* __restrict__ v,           // [B, N, 3, HV=96, V=32]
    const float* __restrict__ beta,        // [B, N, 3, HV=96]
    const float* __restrict__ log_g,       // [B, N, HV=96]
    float* __restrict__ out,               // [B, N, HV=96, V=32]
    float* __restrict__ v_tilde_out,       // [B, 3*N, HV=96, V=32] (optional, may be null)
    int32_t num_nodes) {
  __shared__ TreeWyVerifySmem smem;

  const int hv      = static_cast<int>(blockIdx.x);
  const int b       = static_cast<int>(blockIdx.y);
  const int hk      = hv / DORY2_GDP_G_PER_K;
  const int tid     = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;                      // 0..3
  const int lane    = tid & 31;                      // 0..31
  const int v_group = (warp_id << 1) | (lane >> 4);  // 0..7 -> 4 V-rows each
  const int k_chunk = lane & 15;                     // 0..15 -> float4 along K=64
  const int vlen    = DORY2_GDP_M_HH * num_nodes;

  const size_t b_node_base = static_cast<size_t>(b) * static_cast<size_t>(num_nodes);
  const size_t b_vlen_base = static_cast<size_t>(b) * static_cast<size_t>(vlen);

  // --------------------------------------------------------------------------
  // Phase 1: Derive tree ancestor bitmasks & cumulative log-decays in SMEM,
  //          preload k, beta, v into SMEM, and load S0[32, 64] into registers.
  // --------------------------------------------------------------------------
  if (tid == 0) {
    for (int u = 0; u < num_nodes; ++u) {
      const int p = parent[u];
      const uint16_t p_mask = (p >= 0) ? smem.anc_node[p] : static_cast<uint16_t>(0u);
      smem.anc_node[u] = static_cast<uint16_t>(p_mask | static_cast<uint16_t>(1u << u));

      const float g_u = log_g[(b_node_base + static_cast<size_t>(u)) * DORY2_GDP_HV + hv];
      const float cg_u = (p >= 0) ? (smem.phase.pre.cum_log_g[p] + g_u) : g_u;
      smem.phase.pre.cum_log_g[u] = cg_u;
      smem.exp_cum_g[u] = expf(cg_u);
    }
  }

  if (tid < vlen) {
    smem.phase.pre.beta[tid] = beta[(b_vlen_base + static_cast<size_t>(tid)) * DORY2_GDP_HV + hv];
  }

  // Coalesced load of k[b, 0..vlen-1, hk, 0..63] into smem.k (2 rows per iter across 128 thr)
  {
    const int k_row_off = tid >> 6;  // 0 or 1
    const int k_col     = tid & 63;  // 0..63
    for (int i = k_row_off; i < vlen; i += 2) {
      const size_t k_off =
          ((b_vlen_base + static_cast<size_t>(i)) * DORY2_GDP_HK + static_cast<size_t>(hk)) *
              DORY2_GDP_DK +
          static_cast<size_t>(k_col);
      smem.k[i][k_col] = k[k_off];
    }
  }

  // Coalesced load of v[b, 0..vlen-1, hv, 0..31] into smem.v_tilde (4 rows per iter across 4 warps)
  for (int i = warp_id; i < vlen; i += 4) {
    const size_t v_off =
        ((b_vlen_base + static_cast<size_t>(i)) * DORY2_GDP_HV + static_cast<size_t>(hv)) *
            DORY2_GDP_DV +
        static_cast<size_t>(lane);
    smem.v_tilde[i][lane] = v[v_off];
  }

  // Load root recurrent state S0[b, hv, 32, 64] into 16 FP32 registers per thread
  const float* s0_head =
      s0 + (static_cast<size_t>(b) * DORY2_GDP_HV + static_cast<size_t>(hv)) *
               (DORY2_GDP_DV * DORY2_GDP_DK);
  float s0_reg[4][4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int v_idx = v_group * 4 + r;
    const float4 s4 = *reinterpret_cast<const float4*>(
        s0_head + static_cast<size_t>(v_idx) * DORY2_GDP_DK + static_cast<size_t>(k_chunk) * 4u);
    s0_reg[r][0] = s4.x;
    s0_reg[r][1] = s4.y;
    s0_reg[r][2] = s4.z;
    s0_reg[r][3] = s4.w;
  }

  __syncthreads();

  // --------------------------------------------------------------------------
  // Phase 2a: Precompute node-pair ancestor decay matrix exp(cum_g[u]-cum_g[w])
  //           (<= 256 entries, 0 for non-ancestors, exact 1.0 on diagonal).
  // --------------------------------------------------------------------------
  const int n_sq = num_nodes * num_nodes;
  for (int idx = tid; idx < n_sq; idx += 128) {
    const int u = idx / num_nodes;
    const int w = idx - u * num_nodes;
    if (((smem.anc_node[u] >> w) & 1u) != 0u) {
      smem.decay[u][w] =
          (w == u) ? 1.0f : expf(smem.phase.pre.cum_log_g[u] - smem.phase.pre.cum_log_g[w]);
    } else {
      smem.decay[u][w] = 0.0f;
    }
  }

  __syncthreads();

  // --------------------------------------------------------------------------
  // Phase 2b: Build strictly lower-triangular ancestor-masked Gram matrix
  //           L[i][j] = beta[i] * exp(cum_g[u]-cum_g[w]) * dot(k[i], k[j])
  //           4 warps in parallel (row-striped across i), ki loaded once per row,
  //           3-way interleaved warp_sum32 across ancestor substeps m=0,1,2.
  // --------------------------------------------------------------------------
  for (int i = 1 + warp_id; i < vlen; i += 4) {
    const int u = i / DORY2_GDP_M_HH;
    const int row_base = (i * (i - 1)) >> 1;
    const float beta_i = smem.phase.pre.beta[i];
    const float2 ki = *reinterpret_cast<const float2*>(&smem.k[i][lane * 2]);
    uint32_t m_bits = static_cast<uint32_t>(smem.anc_node[u]);
    while (m_bits != 0u) {
      const int w = __ffs(static_cast<int>(m_bits)) - 1;
      m_bits &= (m_bits - 1u);
      const float scale_uw = beta_i * smem.decay[u][w];
      if (w < u) {
        const int j0 = DORY2_GDP_M_HH * w;
        const float2 k0 = *reinterpret_cast<const float2*>(&smem.k[j0 + 0][lane * 2]);
        const float2 k1 = *reinterpret_cast<const float2*>(&smem.k[j0 + 1][lane * 2]);
        const float2 k2 = *reinterpret_cast<const float2*>(&smem.k[j0 + 2][lane * 2]);
        float d0 = fmaf(ki.x, k0.x, ki.y * k0.y);
        float d1 = fmaf(ki.x, k1.x, ki.y * k1.y);
        float d2 = fmaf(ki.x, k2.x, ki.y * k2.y);
        warp_sum32_x3(d0, d1, d2);
        if (lane == 0) {
          smem.lq.L[row_base + j0 + 0] = scale_uw * d0;
          smem.lq.L[row_base + j0 + 1] = scale_uw * d1;
          smem.lq.L[row_base + j0 + 2] = scale_uw * d2;
        }
      } else {
        for (int j = DORY2_GDP_M_HH * u; j < i; ++j) {
          const float2 kj = *reinterpret_cast<const float2*>(&smem.k[j][lane * 2]);
          float dot = warp_sum32(fmaf(ki.x, kj.x, ki.y * kj.y));
          if (lane == 0) {
            smem.lq.L[row_base + j] = scale_uw * dot;
          }
        }
      }
    }
  }

  // --------------------------------------------------------------------------
  // Phase 2c: Compute RHS R[i][v] = beta[i] * (v[i][v] - exp(cum_g[u]) * (S0 @ k[i])[v])
  //           directly from register-resident S0 with 4-way interleaved halfwarp_sum16.
  // --------------------------------------------------------------------------
  for (int i = 0; i < vlen; ++i) {
    const float4 k4 = *reinterpret_cast<const float4*>(&smem.k[i][k_chunk * 4]);
    const float beta_i = smem.phase.pre.beta[i];
    const float eg_i = smem.exp_cum_g[i / DORY2_GDP_M_HH];

    float a0 = fmaf(s0_reg[0][0], k4.x, fmaf(s0_reg[0][1], k4.y, fmaf(s0_reg[0][2], k4.z, s0_reg[0][3] * k4.w)));
    float a1 = fmaf(s0_reg[1][0], k4.x, fmaf(s0_reg[1][1], k4.y, fmaf(s0_reg[1][2], k4.z, s0_reg[1][3] * k4.w)));
    float a2 = fmaf(s0_reg[2][0], k4.x, fmaf(s0_reg[2][1], k4.y, fmaf(s0_reg[2][2], k4.z, s0_reg[2][3] * k4.w)));
    float a3 = fmaf(s0_reg[3][0], k4.x, fmaf(s0_reg[3][1], k4.y, fmaf(s0_reg[3][2], k4.z, s0_reg[3][3] * k4.w)));
    halfwarp_sum16_x4(a0, a1, a2, a3);

    if (k_chunk == 0) {
      const int v_base = v_group * 4;
      smem.v_tilde[i][v_base + 0] = beta_i * (smem.v_tilde[i][v_base + 0] - eg_i * a0);
      smem.v_tilde[i][v_base + 1] = beta_i * (smem.v_tilde[i][v_base + 1] - eg_i * a1);
      smem.v_tilde[i][v_base + 2] = beta_i * (smem.v_tilde[i][v_base + 2] - eg_i * a2);
      smem.v_tilde[i][v_base + 3] = beta_i * (smem.v_tilde[i][v_base + 3] - eg_i * a3);
    }
  }

  __syncthreads();

  // --------------------------------------------------------------------------
  // Phase 3: Node-unrolled unit lower-triangular forward substitution
  //          (I + L) V_tilde = R in SMEM with ZERO cross-row barriers.
  //          Warp 0 owns all 32 V-columns; reuses ancestor v_tilde loads 3x
  //          across m=0,1,2 of each node u, and streams V_tilde to global mem.
  // --------------------------------------------------------------------------
  if (warp_id == 0) {
    for (int u = 0; u < num_nodes; ++u) {
      const int i0 = DORY2_GDP_M_HH * u;
      const int i1 = i0 + 1;
      const int i2 = i0 + 2;
      const int rb0 = (i0 * (i0 - 1)) >> 1;
      const int rb1 = (i1 * (i1 - 1)) >> 1;
      const int rb2 = (i2 * (i2 - 1)) >> 1;

      float acc0 = smem.v_tilde[i0][lane];
      float acc1 = smem.v_tilde[i1][lane];
      float acc2 = smem.v_tilde[i2][lane];

      uint32_t m_bits = static_cast<uint32_t>(smem.anc_node[u]) & ~(1u << u);
      while (m_bits != 0u) {
        const int w = __ffs(static_cast<int>(m_bits)) - 1;
        m_bits &= (m_bits - 1u);
        const int j0 = DORY2_GDP_M_HH * w;
        const float vt0 = smem.v_tilde[j0 + 0][lane];
        const float vt1 = smem.v_tilde[j0 + 1][lane];
        const float vt2 = smem.v_tilde[j0 + 2][lane];

        acc0 = fmaf(-smem.lq.L[rb0 + j0 + 0], vt0, acc0);
        acc0 = fmaf(-smem.lq.L[rb0 + j0 + 1], vt1, acc0);
        acc0 = fmaf(-smem.lq.L[rb0 + j0 + 2], vt2, acc0);

        acc1 = fmaf(-smem.lq.L[rb1 + j0 + 0], vt0, acc1);
        acc1 = fmaf(-smem.lq.L[rb1 + j0 + 1], vt1, acc1);
        acc1 = fmaf(-smem.lq.L[rb1 + j0 + 2], vt2, acc1);

        acc2 = fmaf(-smem.lq.L[rb2 + j0 + 0], vt0, acc2);
        acc2 = fmaf(-smem.lq.L[rb2 + j0 + 1], vt1, acc2);
        acc2 = fmaf(-smem.lq.L[rb2 + j0 + 2], vt2, acc2);
      }

      // Intra-node 3x3 lower-triangular solve strictly in registers
      acc1 = fmaf(-smem.lq.L[rb1 + i0], acc0, acc1);
      acc2 = fmaf(-smem.lq.L[rb2 + i0], acc0, acc2);
      acc2 = fmaf(-smem.lq.L[rb2 + i1], acc1, acc2);

      smem.v_tilde[i0][lane] = acc0;
      smem.v_tilde[i1][lane] = acc1;
      smem.v_tilde[i2][lane] = acc2;

      if (v_tilde_out != nullptr) {
        const size_t base0 =
            ((b_vlen_base + static_cast<size_t>(i0)) * DORY2_GDP_HV + static_cast<size_t>(hv)) *
                DORY2_GDP_DV +
            static_cast<size_t>(lane);
        const size_t step_stride = static_cast<size_t>(DORY2_GDP_HV * DORY2_GDP_DV);
        v_tilde_out[base0] = acc0;
        v_tilde_out[base0 + step_stride] = acc1;
        v_tilde_out[base0 + 2u * step_stride] = acc2;
      }
    }
  }

  __syncthreads();

  // --------------------------------------------------------------------------
  // Phase 4: Parallel query readout for ALL N tree nodes (smem.lq.L &
  //          smem.phase.pre are dead, reused for smem.lq.q & smem.phase.tmp_v).
  //          Processes 4 nodes per iteration across all 4 warps with 3-way
  //          interleaved warp_sum32.
  // --------------------------------------------------------------------------
  {
    const int q_row_off = tid >> 6;  // 0 or 1
    const int q_col     = tid & 63;  // 0..63
    for (int u = q_row_off; u < num_nodes; u += 2) {
      const size_t q_off =
          ((b_node_base + static_cast<size_t>(u)) * DORY2_GDP_HK + static_cast<size_t>(hk)) *
              DORY2_GDP_DK +
          static_cast<size_t>(q_col);
      smem.lq.q[u][q_col] = q[q_off];
    }
  }

  __syncthreads();

  for (int u_base = 0; u_base < num_nodes; u_base += 4) {
    // 4a: Register-resident S0 @ q[u_base + s] for s = 0..3
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int u = u_base + s;
      if (u < num_nodes) {
        const float4 q4 = *reinterpret_cast<const float4*>(&smem.lq.q[u][k_chunk * 4]);
        const float eg_u = smem.exp_cum_g[u];
        float a0 = fmaf(s0_reg[0][0], q4.x, fmaf(s0_reg[0][1], q4.y, fmaf(s0_reg[0][2], q4.z, s0_reg[0][3] * q4.w)));
        float a1 = fmaf(s0_reg[1][0], q4.x, fmaf(s0_reg[1][1], q4.y, fmaf(s0_reg[1][2], q4.z, s0_reg[1][3] * q4.w)));
        float a2 = fmaf(s0_reg[2][0], q4.x, fmaf(s0_reg[2][1], q4.y, fmaf(s0_reg[2][2], q4.z, s0_reg[2][3] * q4.w)));
        float a3 = fmaf(s0_reg[3][0], q4.x, fmaf(s0_reg[3][1], q4.y, fmaf(s0_reg[3][2], q4.z, s0_reg[3][3] * q4.w)));
        halfwarp_sum16_x4(a0, a1, a2, a3);
        if (k_chunk == 0) {
          const int v_base = v_group * 4;
          smem.phase.tmp_v[s][v_base + 0] = eg_u * a0;
          smem.phase.tmp_v[s][v_base + 1] = eg_u * a1;
          smem.phase.tmp_v[s][v_base + 2] = eg_u * a2;
          smem.phase.tmp_v[s][v_base + 3] = eg_u * a3;
        }
      }
    }

    __syncthreads();

    // 4b & 4c: Warp w finishes node u_base + w (all 4 warps in parallel!)
    const int my_u = u_base + warp_id;
    if (my_u < num_nodes) {
      const float2 q2 = *reinterpret_cast<const float2*>(&smem.lq.q[my_u][lane * 2]);
      uint32_t m_bits = static_cast<uint32_t>(smem.anc_node[my_u]);
      while (m_bits != 0u) {
        const int w = __ffs(static_cast<int>(m_bits)) - 1;
        m_bits &= (m_bits - 1u);
        const float dec = smem.decay[my_u][w];
        const int j0 = DORY2_GDP_M_HH * w;
        const float2 k0 = *reinterpret_cast<const float2*>(&smem.k[j0 + 0][lane * 2]);
        const float2 k1 = *reinterpret_cast<const float2*>(&smem.k[j0 + 1][lane * 2]);
        const float2 k2 = *reinterpret_cast<const float2*>(&smem.k[j0 + 2][lane * 2]);
        float d0 = fmaf(q2.x, k0.x, q2.y * k0.y);
        float d1 = fmaf(q2.x, k1.x, q2.y * k1.y);
        float d2 = fmaf(q2.x, k2.x, q2.y * k2.y);
        warp_sum32_x3(d0, d1, d2);
        if (lane == 0) {
          smem.qk[warp_id][j0 + 0] = dec * d0;
          smem.qk[warp_id][j0 + 1] = dec * d1;
          smem.qk[warp_id][j0 + 2] = dec * d2;
        }
      }
      __syncwarp();

      float out_v = smem.phase.tmp_v[warp_id][lane];
      m_bits = static_cast<uint32_t>(smem.anc_node[my_u]);
      while (m_bits != 0u) {
        const int w = __ffs(static_cast<int>(m_bits)) - 1;
        m_bits &= (m_bits - 1u);
        const int j0 = DORY2_GDP_M_HH * w;
        out_v = fmaf(smem.qk[warp_id][j0 + 0], smem.v_tilde[j0 + 0][lane], out_v);
        out_v = fmaf(smem.qk[warp_id][j0 + 1], smem.v_tilde[j0 + 1][lane], out_v);
        out_v = fmaf(smem.qk[warp_id][j0 + 2], smem.v_tilde[j0 + 2][lane], out_v);
      }

      const size_t out_off =
          ((b_node_base + static_cast<size_t>(my_u)) * DORY2_GDP_HV + static_cast<size_t>(hv)) *
              DORY2_GDP_DV +
          static_cast<size_t>(lane);
      out[out_off] = out_v;
    }

    __syncthreads();
  }
}

// ============================================================================
// m3_treewy_reconstruct_state_f32_kernel
//   - 1 CTA per (b, hv), 256 threads (16 k-chunks x 16 v-pairs -> 2 float4/thr)
//   - Reconstructs exact S_a = exp(Gamma_a) * S0 + sum_{i <=_tree a} exp(Gamma_a - Gamma_i)
//     * v_tilde_i * k_i^T exclusively along accepted node a's ancestor path in O(depth).
//   - Safe for in-place update (s_out == s0) and handles accepted_node == -1 (copy S0).
// ============================================================================
struct alignas(16) TreeWyReconSmem {
  float   k_anc[kTreeMaxVLen][DORY2_GDP_DK];  // 12,288 B
  float   v_anc[kTreeMaxVLen][DORY2_GDP_DV];  //  6,144 B
  float   cum_g[kTreeMaxNodes];               //     64 B
  float   ratio[kTreeMaxNodes];               //     64 B
  int32_t rev[kTreeMaxNodes];                 //     64 B
  int32_t path[kTreeMaxNodes];                //     64 B
  float   exp_gamma_a;                        //      4 B
  int32_t depth;                              //      4 B
};

__global__ void __launch_bounds__(256, 2) m3_treewy_reconstruct_state_f32_kernel(
    const float* __restrict__ s0,               // [B, HV=96, V=32, K=64]
    const float* __restrict__ v_tilde,          // [B, 3*N, HV=96, V=32]
    const float* __restrict__ k,                // [B, N, 3, H=8, K=64]
    const float* __restrict__ log_g,            // [B, N, HV=96]
    const int32_t* __restrict__ parent,         // [N]
    const int32_t* __restrict__ accepted_nodes, // [B]
    float* __restrict__ s_out,                  // [B, HV=96, V=32, K=64]
    int32_t num_nodes) {
  __shared__ TreeWyReconSmem smem;

  const int hv      = static_cast<int>(blockIdx.x);
  const int b       = static_cast<int>(blockIdx.y);
  const int hk      = hv / DORY2_GDP_G_PER_K;
  const int tid     = static_cast<int>(threadIdx.x);
  const int k_chunk = tid & 15;   // 0..15 -> float4 along K=64
  const int v_pair  = tid >> 4;   // 0..15 -> v0 = v_pair, v1 = v_pair + 16
  const int v0      = v_pair;
  const int v1      = v_pair + 16;

  const size_t head_stride = static_cast<size_t>(DORY2_GDP_DV * DORY2_GDP_DK);
  const size_t bhv_idx = static_cast<size_t>(b) * DORY2_GDP_HV + static_cast<size_t>(hv);
  const float* s0_head = s0 + bhv_idx * head_stride;
  float* sout_head     = s_out + bhv_idx * head_stride;

  const int acc_node = accepted_nodes[b];
  if (acc_node < 0 || acc_node >= num_nodes) {
    if (sout_head != s0_head) {
      const float4 s0_0 = *reinterpret_cast<const float4*>(
          s0_head + static_cast<size_t>(v0) * DORY2_GDP_DK + static_cast<size_t>(k_chunk) * 4u);
      const float4 s0_1 = *reinterpret_cast<const float4*>(
          s0_head + static_cast<size_t>(v1) * DORY2_GDP_DK + static_cast<size_t>(k_chunk) * 4u);
      *reinterpret_cast<float4*>(
          sout_head + static_cast<size_t>(v0) * DORY2_GDP_DK + static_cast<size_t>(k_chunk) * 4u) =
          s0_0;
      *reinterpret_cast<float4*>(
          sout_head + static_cast<size_t>(v1) * DORY2_GDP_DK + static_cast<size_t>(k_chunk) * 4u) =
          s0_1;
    }
    return;
  }

  const size_t b_node_base = static_cast<size_t>(b) * static_cast<size_t>(num_nodes);
  const size_t b_vlen_base =
      static_cast<size_t>(b) * static_cast<size_t>(DORY2_GDP_M_HH * num_nodes);

  // Thread 0 extracts the exact root-to-accepted_node ancestor path in O(depth).
  if (tid == 0) {
    int depth = 0;
    int cur = acc_node;
    while (cur >= 0 && cur < num_nodes && depth < kTreeMaxNodes) {
      smem.rev[depth++] = cur;
      cur = parent[cur];
    }
    float g_acc = 0.0f;
    for (int p = 0; p < depth; ++p) {
      const int u = smem.rev[depth - 1 - p];
      smem.path[p] = u;
      g_acc += log_g[(b_node_base + static_cast<size_t>(u)) * DORY2_GDP_HV + hv];
      smem.cum_g[p] = g_acc;
    }
    const float gamma_a = (depth > 0) ? smem.cum_g[depth - 1] : 0.0f;
    smem.exp_gamma_a = expf(gamma_a);
    for (int p = 0; p < depth; ++p) {
      smem.ratio[p] = (p == depth - 1) ? 1.0f : expf(gamma_a - smem.cum_g[p]);
    }
    smem.depth = depth;
  }

  __syncthreads();

  const int depth = smem.depth;
  const int anc_vlen = DORY2_GDP_M_HH * depth;

  // Coalesced load of ancestor v_tilde[3*depth, 32] (pre-scaled by ratio[p]) and k[3*depth, 64]
  for (int idx = tid; idx < anc_vlen * DORY2_GDP_DV; idx += 256) {
    const int s = idx >> 5;
    const int v_i = idx & 31;
    const int p = s / DORY2_GDP_M_HH;
    const int m = s - p * DORY2_GDP_M_HH;
    const int u = smem.path[p];
    const int vidx = DORY2_GDP_M_HH * u + m;
    const size_t vt_off =
        ((b_vlen_base + static_cast<size_t>(vidx)) * DORY2_GDP_HV + static_cast<size_t>(hv)) *
            DORY2_GDP_DV +
        static_cast<size_t>(v_i);
    smem.v_anc[s][v_i] = smem.ratio[p] * v_tilde[vt_off];
  }

  for (int idx = tid; idx < anc_vlen * DORY2_GDP_DK; idx += 256) {
    const int s = idx >> 6;
    const int d_i = idx & 63;
    const int p = s / DORY2_GDP_M_HH;
    const int m = s - p * DORY2_GDP_M_HH;
    const int u = smem.path[p];
    const int vidx = DORY2_GDP_M_HH * u + m;
    const size_t k_off =
        ((b_vlen_base + static_cast<size_t>(vidx)) * DORY2_GDP_HK + static_cast<size_t>(hk)) *
            DORY2_GDP_DK +
        static_cast<size_t>(d_i);
    smem.k_anc[s][d_i] = k[k_off];
  }

  __syncthreads();

  float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
  float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;

  for (int s = 0; s < anc_vlen; ++s) {
    const float vv0 = smem.v_anc[s][v0];
    const float vv1 = smem.v_anc[s][v1];
    const float4 k4 = *reinterpret_cast<const float4*>(&smem.k_anc[s][k_chunk * 4]);
    acc0_0 = fmaf(vv0, k4.x, acc0_0);
    acc0_1 = fmaf(vv0, k4.y, acc0_1);
    acc0_2 = fmaf(vv0, k4.z, acc0_2);
    acc0_3 = fmaf(vv0, k4.w, acc0_3);
    acc1_0 = fmaf(vv1, k4.x, acc1_0);
    acc1_1 = fmaf(vv1, k4.y, acc1_1);
    acc1_2 = fmaf(vv1, k4.z, acc1_2);
    acc1_3 = fmaf(vv1, k4.w, acc1_3);
  }

  const float exp_ga = smem.exp_gamma_a;
  const float4 s0_0 = *reinterpret_cast<const float4*>(
      s0_head + static_cast<size_t>(v0) * DORY2_GDP_DK + static_cast<size_t>(k_chunk) * 4u);
  const float4 s0_1 = *reinterpret_cast<const float4*>(
      s0_head + static_cast<size_t>(v1) * DORY2_GDP_DK + static_cast<size_t>(k_chunk) * 4u);

  *reinterpret_cast<float4*>(
      sout_head + static_cast<size_t>(v0) * DORY2_GDP_DK + static_cast<size_t>(k_chunk) * 4u) =
      make_float4(
          fmaf(exp_ga, s0_0.x, acc0_0),
          fmaf(exp_ga, s0_0.y, acc0_1),
          fmaf(exp_ga, s0_0.z, acc0_2),
          fmaf(exp_ga, s0_0.w, acc0_3));
  *reinterpret_cast<float4*>(
      sout_head + static_cast<size_t>(v1) * DORY2_GDP_DK + static_cast<size_t>(k_chunk) * 4u) =
      make_float4(
          fmaf(exp_ga, s0_1.x, acc1_0),
          fmaf(exp_ga, s0_1.y, acc1_1),
          fmaf(exp_ga, s0_1.z, acc1_2),
          fmaf(exp_ga, s0_1.w, acc1_3));
}

}  // namespace

cudaError_t launch_m3_treewy_verify_f32(
    const float* s0,
    const int32_t* parent,
    const float* q,
    const float* k,
    const float* v,
    const float* beta,
    const float* log_g,
    float* out,
    float* v_tilde,
    int32_t batch,
    int32_t num_nodes,
    cudaStream_t stream) {
  if (batch <= 0 || num_nodes <= 0 || num_nodes > kTreeMaxNodes) {
    return cudaErrorInvalidValue;
  }
  if (!s0 || !parent || !q || !k || !v || !beta || !log_g || !out) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(DORY2_GDP_HV, static_cast<unsigned int>(batch), 1);
  dim3 block(128, 1, 1);
  m3_treewy_verify_f32_kernel<<<grid, block, 0, stream>>>(
      s0, parent, q, k, v, beta, log_g, out, v_tilde, num_nodes);
  return cudaGetLastError();
}

cudaError_t launch_m3_treewy_reconstruct_state_f32(
    const float* s0,
    const float* v_tilde,
    const float* k,
    const float* log_g,
    const int32_t* parent,
    const int32_t* accepted_nodes,
    float* s_out,
    int32_t batch,
    int32_t num_nodes,
    cudaStream_t stream) {
  if (batch <= 0 || num_nodes <= 0 || num_nodes > kTreeMaxNodes) {
    return cudaErrorInvalidValue;
  }
  if (!s0 || !v_tilde || !k || !log_g || !parent || !accepted_nodes || !s_out) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(DORY2_GDP_HV, static_cast<unsigned int>(batch), 1);
  dim3 block(256, 1, 1);
  m3_treewy_reconstruct_state_f32_kernel<<<grid, block, 0, stream>>>(
      s0, v_tilde, k, log_g, parent, accepted_nodes, s_out, num_nodes);
  return cudaGetLastError();
}

}  // namespace dory_l4
