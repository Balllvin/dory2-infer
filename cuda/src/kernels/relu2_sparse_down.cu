// Predictor-free, 100% exact ReLU^2 zero-skipping down_proj CUDA kernels (SpUn):
//   Stage 1: relu2_union_mask_pack_f16_kernel
//     - Exact a = max(0, z)^2 in FP16 with shared-memory union bitmask across B in [1..16]
//       via warp __ballot_sync + atomicOr, exclusive prefix scan, and coalesced compaction
//       into active_k[0..K_act-1] and a_packed[B, K_act] with device scalar num_active[0].
//   Stage 2: sp_union_down_proj_f16_kernel
//     - Zero-CPU-sync indirect-gather coalesced GEMV/GEMM reading num_active[0] on device,
//       loading contiguous W_down[active_k[p], :] ([d_ff, d_model] row-major) with 128-bit
//       uint4 vectorized loads across ALL B in [1..16] (via intra-CTA warp-group B splitting
//       for B in [5..16], keeping 1:8 LDS:FFMA ratio and <= 32 FP32 accumulators/thread).
//
// Precision-strict unit: compiled without --use_fast_math on both sm_75 and sm_89.

#include "dory_l4_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace dory_l4 {

namespace {

constexpr int kStage1Threads = 1024;
constexpr int kStage1Warps   = kStage1Threads / 32;  // 32 warps
constexpr int kStage2Threads = 256;
constexpr int kStage2Warps   = kStage2Threads / 32;  // 8 warps
constexpr int kStage2NTile   = 64;                   // 64 halfs = 128 B cache line per row
constexpr int kStage2Vec     = 8;                    // 8 halfs = 16 B = 128-bit uint4 load
constexpr int kMaxDynamicDff = 192000;               // 2 * (192000 / 32) * 4 B = 48,000 B <= 48 KiB

__device__ __forceinline__ uint4 load_half8(const __half* ptr) {
  return *reinterpret_cast<const uint4*>(ptr);
}

__device__ __forceinline__ void unpack_half8(const uint4& r, float out[8]) {
  const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
  const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
  const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&r.z));
  const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&r.w));
  out[0] = p0.x; out[1] = p0.y;
  out[2] = p1.x; out[3] = p1.y;
  out[4] = p2.x; out[5] = p2.y;
  out[6] = p3.x; out[7] = p3.y;
}

}  // namespace

// ============================================================================
// Stage 1: Exact ReLU^2 + Union Bitmask + Prefix-Sum Compaction
// ============================================================================
__global__ void __launch_bounds__(kStage1Threads, 1) relu2_union_mask_pack_f16_kernel(
    const __half* __restrict__ z,
    __half* __restrict__       a_packed,
    int32_t* __restrict__      active_k,
    int32_t* __restrict__      num_active,
    int32_t                    batch,
    int32_t                    d_ff) {
  extern __shared__ uint32_t s_dyn[];
  const int num_words = d_ff >> 5;
  uint32_t* s_mask   = s_dyn;
  uint32_t* s_offset = s_dyn + num_words;

  __shared__ uint32_t s_warp_sums[kStage1Warps];
  __shared__ uint32_t s_total;

  const int tid  = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid  = tid >> 5;

  for (int w = tid; w < num_words; w += kStage1Threads) {
    s_mask[w] = 0u;
  }
  __syncthreads();

  // Pass 1: Build exact union bitmask across all batch rows in [0, batch).
  for (int w = wid; w < num_words; w += kStage1Warps) {
    const int k = (w << 5) + lane;
    bool any_pos = false;
    for (int b = 0; b < batch; ++b) {
      if (__half2float(z[static_cast<size_t>(b) * d_ff + k]) > 0.0f) {
        any_pos = true;
      }
    }
    const uint32_t word_mask = __ballot_sync(0xffffffffu, any_pos);
    if (lane == 0 && word_mask != 0u) {
      atomicOr(&s_mask[w], word_mask);
    }
  }
  __syncthreads();

  // Pass 2: Exclusive prefix sum of __popc(s_mask[w]) over all words.
  if (tid == 0) {
    s_total = 0u;
  }
  __syncthreads();

  for (int w_base = 0; w_base < num_words; w_base += kStage1Threads) {
    const int w = w_base + tid;
    const uint32_t cnt = (w < num_words) ? static_cast<uint32_t>(__popc(s_mask[w])) : 0u;
    uint32_t x = cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xffffffffu, x, off);
      if (lane >= off) x += up;
    }
    if (lane == 31) {
      s_warp_sums[wid] = x;
    }
    __syncthreads();

    if (wid == 0) {
      uint32_t ws = s_warp_sums[lane];
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, ws, off);
        if (lane >= off) ws += up;
      }
      s_warp_sums[lane] = ws;
    }
    __syncthreads();

    const uint32_t warp_excl = (wid > 0) ? s_warp_sums[wid - 1] : 0u;
    const uint32_t base      = s_total;
    if (w < num_words) {
      s_offset[w] = base + warp_excl + (x - cnt);
    }
    __syncthreads();

    if (tid == 0) {
      s_total = base + s_warp_sums[kStage1Warps - 1];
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
  const uint32_t lane_low_mask = (1u << lane) - 1u;
  for (int w = wid; w < num_words; w += kStage1Warps) {
    const uint32_t mask = s_mask[w];
    if (mask == 0u) continue;
    const uint32_t base_pos = s_offset[w];
    if (((mask >> lane) & 1u) != 0u) {
      const int dst = static_cast<int>(base_pos + static_cast<uint32_t>(__popc(mask & lane_low_mask)));
      const int k   = (w << 5) + lane;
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
// Stage 2: Indirect-Gather Coalesced 128-bit uint4 Sparse Union down_proj
// ============================================================================
// Instantiations (all use 128-bit uint4 loads, N_TILE=64 = 128B cache line, 0 B spill):
//   B=1      : B_SUB=1, B_GROUPS=1, LOG2_TILE_K=7 (TILE_K=128, 8 warps/group, 32 K-rows/step)
//   B=2..4   : B_SUB=4, B_GROUPS=1, LOG2_TILE_K=7 (TILE_K=128, 8 warps/group, 32 K-rows/step)
//   B=5..8   : B_SUB=4, B_GROUPS=2, LOG2_TILE_K=6 (TILE_K=64,  4 warps/group, 16 K-rows/step)
//   B=9..16  : B_SUB=4, B_GROUPS=4, LOG2_TILE_K=5 (TILE_K=32,  2 warps/group,  8 K-rows/step)
// All B_GROUPS share the exact same 8 KiB W_down tile in the SM's 64 KiB L1 cache (1x DRAM read)
// while keeping a 1:8 LDS:FFMA ratio and <= 32 FP32 accumulators per thread.
template <int B_SUB, int B_GROUPS, int LOG2_TILE_K>
__global__ void __launch_bounds__(kStage2Threads, 2) sp_union_down_proj_f16_kernel(
    const __half* __restrict__  a_packed,
    const int32_t* __restrict__ active_k,
    const int32_t* __restrict__ num_active,
    const __half* __restrict__  w_down,
    __half* __restrict__        out,
    int32_t                     batch,
    int32_t                     d_model) {
  constexpr int kBCap          = B_SUB * B_GROUPS;
  constexpr int kThreadsN      = kStage2NTile / kStage2Vec;          // 8
  constexpr int kRowsPerWarp   = 32 / kThreadsN;                     // 4
  constexpr int kWarpsPerGroup = kStage2Warps / B_GROUPS;            // 8, 8, 4, 2
  constexpr int kGroupRowsK    = kWarpsPerGroup * kRowsPerWarp;      // 32, 32, 16, 8
  constexpr int kTileK         = 1 << LOG2_TILE_K;                   // 128, 128, 64, 64
  constexpr int kUnrollK       = kTileK / kGroupRowsK;               // 4, 4, 4, 8
  constexpr int kATileElems    = kBCap * kTileK;

  static_assert(kStage2Warps % B_GROUPS == 0, "kStage2Warps must be divisible by B_GROUPS");
  static_assert(kTileK % kGroupRowsK == 0, "kTileK must be divisible by kGroupRowsK");

  const int tid    = static_cast<int>(threadIdx.x);
  const int lane   = tid & 31;
  const int wid    = tid >> 5;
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
  __shared__ float   s_a[kBCap][kTileK];
  __shared__ float   s_red[kStage2Warps][kStage2NTile];

  const int b_group   = wid / kWarpsPerGroup;
  const int w_in_grp  = wid % kWarpsPerGroup;
  const int b_base    = b_group * B_SUB;
  const int lane_n    = lane & (kThreadsN - 1);
  const int lane_k    = lane >> 3;
  const int row_lane  = w_in_grp * kRowsPerWarp + lane_k;
  const int n_col     = n_base + lane_n * kStage2Vec;
  const bool n_valid  = (n_col < d_model);

  float acc[B_SUB][kStage2Vec];
  #pragma unroll
  for (int bs = 0; bs < B_SUB; ++bs) {
    #pragma unroll
    for (int j = 0; j < kStage2Vec; ++j) {
      acc[bs][j] = 0.0f;
    }
  }

  int k_base = 0;
  for (; k_base + kTileK <= k_act; k_base += kTileK) {
    if (tid < kTileK) {
      s_k[tid] = active_k[k_base + tid];
    }
    #pragma unroll
    for (int idx = tid; idx < kATileElems; idx += kStage2Threads) {
      const int b = idx >> LOG2_TILE_K;
      const int t = idx & (kTileK - 1);
      s_a[b][t] = (b < batch)
          ? __half2float(a_packed[static_cast<size_t>(b) * k_act + (k_base + t)])
          : 0.0f;
    }
    __syncthreads();

    if (n_valid && b_base < batch) {
      const int r0 = s_k[row_lane];
      uint4 w_cur = load_half8(w_down + static_cast<size_t>(r0) * d_model + n_col);

      #pragma unroll
      for (int u = 0; u < kUnrollK; ++u) {
        uint4 w_nxt{};
        if (u + 1 < kUnrollK) {
          const int r_nxt = s_k[row_lane + (u + 1) * kGroupRowsK];
          w_nxt = load_half8(w_down + static_cast<size_t>(r_nxt) * d_model + n_col);
        }

        float wf[kStage2Vec];
        unpack_half8(w_cur, wf);
        const int t = row_lane + u * kGroupRowsK;

        #pragma unroll
        for (int bs = 0; bs < B_SUB; ++bs) {
          const float av = s_a[b_base + bs][t];
          #pragma unroll
          for (int j = 0; j < kStage2Vec; ++j) {
            acc[bs][j] = fmaf(av, wf[j], acc[bs][j]);
          }
        }

        if (u + 1 < kUnrollK) {
          w_cur = w_nxt;
        }
      }
    }
    __syncthreads();
  }

  // Tail tile (1 <= rem < kTileK)
  if (k_base < k_act) {
    const int rem = k_act - k_base;
    if (tid < rem) {
      s_k[tid] = active_k[k_base + tid];
    }
    #pragma unroll
    for (int idx = tid; idx < kATileElems; idx += kStage2Threads) {
      const int b = idx >> LOG2_TILE_K;
      const int t = idx & (kTileK - 1);
      s_a[b][t] = (b < batch && t < rem)
          ? __half2float(a_packed[static_cast<size_t>(b) * k_act + (k_base + t)])
          : 0.0f;
    }
    __syncthreads();

    if (n_valid && b_base < batch) {
      #pragma unroll
      for (int u = 0; u < kUnrollK; ++u) {
        const int t = row_lane + u * kGroupRowsK;
        if (t < rem) {
          const int r = s_k[t];
          const uint4 w_raw = load_half8(w_down + static_cast<size_t>(r) * d_model + n_col);
          float wf[kStage2Vec];
          unpack_half8(w_raw, wf);
          #pragma unroll
          for (int bs = 0; bs < B_SUB; ++bs) {
            const float av = s_a[b_base + bs][t];
            #pragma unroll
            for (int j = 0; j < kStage2Vec; ++j) {
              acc[bs][j] = fmaf(av, wf[j], acc[bs][j]);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  // Intra-warp reduction across the 4 K-lanes sharing lane_n.
  #pragma unroll
  for (int bs = 0; bs < B_SUB; ++bs) {
    #pragma unroll
    for (int j = 0; j < kStage2Vec; ++j) {
      acc[bs][j] += __shfl_down_sync(0xffffffffu, acc[bs][j], 16);
      acc[bs][j] += __shfl_down_sync(0xffffffffu, acc[bs][j], 8);
    }
  }

  // Inter-warp reduction within each B_GROUP: all B_GROUPS reduce in parallel!
  #pragma unroll
  for (int bs = 0; bs < B_SUB; ++bs) {
    if (lane < kThreadsN) {
      #pragma unroll
      for (int j = 0; j < kStage2Vec; ++j) {
        s_red[wid][lane * kStage2Vec + j] = acc[bs][j];
      }
    }
    __syncthreads();

    // Thread tid handles group g = tid / 64 (0..B_GROUPS-1) and col = tid % 64 (0..63).
    if (tid < B_GROUPS * kStage2NTile) {
      const int g   = tid >> 6;
      const int col = tid & (kStage2NTile - 1);
      const int b   = g * B_SUB + bs;
      if (b < batch) {
        const int out_n = n_base + col;
        if (out_n < d_model) {
          float sum = 0.0f;
          const int w0 = g * kWarpsPerGroup;
          #pragma unroll
          for (int w = 0; w < kWarpsPerGroup; ++w) {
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
// C++ Launchers
// ============================================================================
cudaError_t launch_relu2_union_pack_f16(
    const __half* z_f16,
    __half*       a_packed_f16,
    int32_t*      active_k,
    int32_t*      num_active,
    int32_t       batch,
    int32_t       d_ff,
    cudaStream_t  stream) {
  if (!z_f16 || !a_packed_f16 || !active_k || !num_active) {
    return cudaErrorInvalidValue;
  }
  if (batch < 1 || batch > DORY2_RELU2_SP_MAX_BATCH) {
    return cudaErrorInvalidValue;
  }
  if (d_ff <= 0 || (d_ff & 31) != 0 || d_ff > kMaxDynamicDff) {
    return cudaErrorInvalidValue;
  }

  const size_t num_words = static_cast<size_t>(d_ff >> 5);
  const size_t smem_bytes = 2u * num_words * sizeof(uint32_t);
  relu2_union_mask_pack_f16_kernel<<<1, kStage1Threads, smem_bytes, stream>>>(
      z_f16, a_packed_f16, active_k, num_active, batch, d_ff);
  return cudaGetLastError();
}

cudaError_t launch_sp_union_down_proj_f16(
    const __half*  a_packed_f16,
    const int32_t* active_k,
    const int32_t* num_active,
    const __half*  w_down_f16,
    __half*        out_f16,
    int32_t        batch,
    int32_t        d_ff,
    int32_t        d_model,
    cudaStream_t   stream) {
  if (!a_packed_f16 || !active_k || !num_active || !w_down_f16 || !out_f16) {
    return cudaErrorInvalidValue;
  }
  if (batch < 1 || batch > DORY2_RELU2_SP_MAX_BATCH) {
    return cudaErrorInvalidValue;
  }
  if (d_ff <= 0 || (d_ff & 31) != 0 || d_model <= 0 || (d_model & 7) != 0) {
    return cudaErrorInvalidValue;
  }

  const dim3 grid(static_cast<unsigned int>((d_model + kStage2NTile - 1) / kStage2NTile), 1u, 1u);
  const dim3 block(kStage2Threads, 1u, 1u);

  if (batch == 1) {
    sp_union_down_proj_f16_kernel<1, 1, 7><<<grid, block, 0, stream>>>(
        a_packed_f16, active_k, num_active, w_down_f16, out_f16, batch, d_model);
  } else if (batch <= 4) {
    sp_union_down_proj_f16_kernel<4, 1, 7><<<grid, block, 0, stream>>>(
        a_packed_f16, active_k, num_active, w_down_f16, out_f16, batch, d_model);
  } else if (batch <= 8) {
    sp_union_down_proj_f16_kernel<4, 2, 6><<<grid, block, 0, stream>>>(
        a_packed_f16, active_k, num_active, w_down_f16, out_f16, batch, d_model);
  } else {
    sp_union_down_proj_f16_kernel<4, 4, 5><<<grid, block, 0, stream>>>(
        a_packed_f16, active_k, num_active, w_down_f16, out_f16, batch, d_model);
  }
  return cudaGetLastError();
}

cudaError_t launch_relu2_sparse_down_f16(
    const __half* z_f16,
    const __half* w_down_f16,
    __half*       out_f16,
    __half*       a_packed_f16,
    int32_t*      active_k,
    int32_t*      num_active,
    int32_t       batch,
    int32_t       d_ff,
    int32_t       d_model,
    cudaStream_t  stream) {
  cudaError_t err = launch_relu2_union_pack_f16(
      z_f16, a_packed_f16, active_k, num_active, batch, d_ff, stream);
  if (err != cudaSuccess) return err;
  return launch_sp_union_down_proj_f16(
      a_packed_f16, active_k, num_active, w_down_f16, out_f16, batch, d_ff, d_model, stream);
}

}  // namespace dory_l4
