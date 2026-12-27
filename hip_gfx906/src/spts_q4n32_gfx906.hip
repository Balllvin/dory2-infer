// AMD Radeon Pro VII (gfx906 / Vega 20, wavefront64) SpTS Q4_N32 Transposed
// ReLU^2 MLP down_proj Engine (`[K=12288, N=3072]`) with Exact 3-Regime Dispatcher.
//
// Weight Formats (unrotated transposed [K=12288, N=3072]):
//   - Q4_N32 (primary): 1,536 B packed nibbles + 192 B (96 x FP16 g=32 scales along N)
//                       = 1,728 B/row = 21.23 MB/layer.
//                       K_slab = 2048 rows -> 3.375 MiB weights (~3.60 MiB w/ CSR) < 4 MiB L2!
//   - INT8 (optional):  3,072 B int8 + 4 B per-row FP32 scale = 3,076 B/row.
//                       K_slab = 1024 rows -> 3.004 MiB < 4 MiB L2!
//
// Exact 3-Regime Dispatcher (`dory2_gfx906_spts_select_regime(M)`):
//   - Regime A (B=1..4):   Sp-Union (fused up_proj ReLU^2 __ballot + atomicOr into
//                          384-word 1.5 KiB LDS bitmask; reads Q4_N32 rows only for active k).
//   - Transition (M=8..16, 5..31): Dense W4A8 (`dory_gfx906_w4a8_linear_f16`).
//   - Regime B (M>=32):    K-Slab L2-resident register-stationary single-wave64 SpTS:
//                          * Fused up_proj ReLU^2 4-byte packed CSR `(t_local:5b, x_fp16:16b)`
//                            bucketed by `(K_slab, M_slab=32, k)`.
//                          * Single-wave64 WG (`BN=256 x M_slab=32`), static `y_acc[32][2]`
//                            (`__half2` -> 64 VGPRs/lane, total ~92 VGPRs -> 8 waves/CU = 480 slots).
//                          * SGPR-uniform 32-way `switch (t_local)` dispatch straight to static
//                            `y_acc[t_local]` with FP32 flush per K_slab!
//
// Precision-strict: compiled with -fno-fast-math, ZERO rocBLAS / Tensile dependencies.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "dory_gfx906_abi.h"

namespace dory_gfx906 {

namespace {

constexpr int kWaveSize          = DORY_GFX906_WAVEFRONT_SIZE;  // 64
constexpr int kSptsBN            = DORY2_SPTS_BN;               // 256
constexpr int kSptsMSlab         = DORY2_SPTS_M_SLAB;           // 32
constexpr int kUnionMaskWords32  = DORY2_SPTS_UNION_MASK_WORDS; // 384 words = 1.5 KiB LDS

__device__ __forceinline__ uint32_t readfirstlane_u32(uint32_t v) {
#if defined(__gfx906__) || defined(__AMDGCN_WAVEFRONT_SIZE)
  return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(v)));
#else
  return v;
#endif
}

// Unpack 4 consecutive Q4_N32 unsigned nibbles [0..15] -> 2 x __half2 (w01, w23) scaled by d_w.
__device__ __forceinline__ void unpack_q4n32_4cols(
    uint16_t packed2, __half scale_h, __half2& w01, __half2& w23) {
  const float s = __half2float(scale_h);
  const float f0 = (static_cast<float>(packed2 & 0x0Fu) - 8.0f) * s;
  const float f1 = (static_cast<float>((packed2 >> 4) & 0x0Fu) - 8.0f) * s;
  const float f2 = (static_cast<float>((packed2 >> 8) & 0x0Fu) - 8.0f) * s;
  const float f3 = (static_cast<float>((packed2 >> 12) & 0x0Fu) - 8.0f) * s;
  w01 = __float22half2_rn(make_float2(f0, f1));
  w23 = __float22half2_rn(make_float2(f2, f3));
}

// Unpack 4 consecutive INT8 weights -> 2 x __half2 (w01, w23) scaled by row_scale.
__device__ __forceinline__ void unpack_int8_4cols(
    int32_t packed4, float row_scale, __half2& w01, __half2& w23) {
  const float f0 = static_cast<float>(static_cast<int8_t>(packed4 & 0xFF)) * row_scale;
  const float f1 = static_cast<float>(static_cast<int8_t>((packed4 >> 8) & 0xFF)) * row_scale;
  const float f2 = static_cast<float>(static_cast<int8_t>((packed4 >> 16) & 0xFF)) * row_scale;
  const float f3 = static_cast<float>(static_cast<int8_t>((packed4 >> 24) & 0xFF)) * row_scale;
  w01 = __float22half2_rn(make_float2(f0, f1));
  w23 = __float22half2_rn(make_float2(f2, f3));
}

// Static 32-way SGPR-uniform switch dispatch straight to static `y_acc[t_local][0..1]`.
// Zero dynamic VGPR indexing (prevents scratch spills and keeps ~92 VGPRs -> 8 waves/CU).
#define DORY_SPTS_ACCUM_CASE(T)                                               \
  case (T):                                                                   \
    y_acc[(T)][0] = __hfma2(x_h2, w01, y_acc[(T)][0]);                        \
    y_acc[(T)][1] = __hfma2(x_h2, w23, y_acc[(T)][1]);                        \
    break

__device__ __forceinline__ void spts_dispatch_32way(
    uint32_t t_local_sgpr,
    __half2 x_h2,
    __half2 w01,
    __half2 w23,
    __half2 (&y_acc)[kSptsMSlab][2]) {
  switch (t_local_sgpr) {
    DORY_SPTS_ACCUM_CASE(0);  DORY_SPTS_ACCUM_CASE(1);
    DORY_SPTS_ACCUM_CASE(2);  DORY_SPTS_ACCUM_CASE(3);
    DORY_SPTS_ACCUM_CASE(4);  DORY_SPTS_ACCUM_CASE(5);
    DORY_SPTS_ACCUM_CASE(6);  DORY_SPTS_ACCUM_CASE(7);
    DORY_SPTS_ACCUM_CASE(8);  DORY_SPTS_ACCUM_CASE(9);
    DORY_SPTS_ACCUM_CASE(10); DORY_SPTS_ACCUM_CASE(11);
    DORY_SPTS_ACCUM_CASE(12); DORY_SPTS_ACCUM_CASE(13);
    DORY_SPTS_ACCUM_CASE(14); DORY_SPTS_ACCUM_CASE(15);
    DORY_SPTS_ACCUM_CASE(16); DORY_SPTS_ACCUM_CASE(17);
    DORY_SPTS_ACCUM_CASE(18); DORY_SPTS_ACCUM_CASE(19);
    DORY_SPTS_ACCUM_CASE(20); DORY_SPTS_ACCUM_CASE(21);
    DORY_SPTS_ACCUM_CASE(22); DORY_SPTS_ACCUM_CASE(23);
    DORY_SPTS_ACCUM_CASE(24); DORY_SPTS_ACCUM_CASE(25);
    DORY_SPTS_ACCUM_CASE(26); DORY_SPTS_ACCUM_CASE(27);
    DORY_SPTS_ACCUM_CASE(28); DORY_SPTS_ACCUM_CASE(29);
    DORY_SPTS_ACCUM_CASE(30); DORY_SPTS_ACCUM_CASE(31);
    default: break;
  }
}

#undef DORY_SPTS_ACCUM_CASE

}  // namespace

// ============================================================================
// Regime A (B = 1..4): Fused ReLU^2 __ballot + atomicOr 384-word (1.5 KiB) LDS Mask
//   + Q4_N32 Row-Skipping down_proj.
//   Grid: (ceil(N / 256), 1), Block: 256 threads (4 wavefront64s).
//   Each lane handles 4 contiguous N-cols inside a single g=32 scale group.
// ============================================================================
template <int BATCH_CAP>
__global__ void __launch_bounds__(256, 4) spts_q4n32_sp_union_regime_a_gfx906_kernel(
    const __half* __restrict__  z_f16,
    const uint8_t* __restrict__ w_q4n32_rows,
    __half* __restrict__        out_f16,
    int32_t                     batch,
    int32_t                     k_in,
    int32_t                     n_out) {
  // Exact 384-word (1.5 KiB) LDS union mask for d_ff = 12,288.
  __shared__ uint32_t s_union_mask[kUnionMaskWords32];
  __shared__ float    s_red[4][BATCH_CAP][kSptsBN];

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 6;   // 0..3
  const int lane = tid & 63;   // 0..63
  const int n0   = static_cast<int>(blockIdx.x) * kSptsBN;
  const int n_col = n0 + lane * 4;
  const int num_words32 = (k_in + 31) >> 5;

  // 1. Clear 384-word (1.5 KiB) LDS mask.
  for (int w = tid; w < num_words32; w += 256) {
    s_union_mask[w] = 0u;
  }
  __syncthreads();

  // 2. Fused up_proj ReLU^2 64-bit __ballot + atomicOr into 384-word 1.5 KiB LDS mask.
  const int num_words64 = (k_in + 63) >> 6;
  for (int w64 = wid; w64 < num_words64; w64 += 4) {
    const int k = (w64 << 6) + lane;
    bool any_pos = false;
    if (k < k_in) {
      for (int b = 0; b < batch; ++b) {
        if (__half2float(z_f16[static_cast<size_t>(b) * k_in + k]) > 0.0f) {
          any_pos = true;
        }
      }
    }
    const uint64_t b64 = __ballot(any_pos);
    if (lane == 0) {
      const uint32_t lo = static_cast<uint32_t>(b64 & 0xFFFFFFFFull);
      const uint32_t hi = static_cast<uint32_t>(b64 >> 32);
      if (lo != 0u) atomicOr(&s_union_mask[w64 * 2 + 0], lo);
      if (hi != 0u && (w64 * 2 + 1) < num_words32) atomicOr(&s_union_mask[w64 * 2 + 1], hi);
    }
  }
  __syncthreads();

  // 3. Stream ONLY union-active Q4_N32 rows across 4 waves (striped over 384 words).
  float acc[BATCH_CAP][4];
  #pragma unroll
  for (int b = 0; b < BATCH_CAP; ++b) {
    acc[b][0] = 0.0f;
    acc[b][1] = 0.0f;
    acc[b][2] = 0.0f;
    acc[b][3] = 0.0f;
  }

  const int row_bytes    = (n_out >> 1) + (n_out >> 5) * 2;
  const int packed_bytes = (n_out >> 1);
  const int byte_col     = n_col >> 1;
  const int scale_grp    = n_col >> 5;
  const bool n_valid     = (n_col < n_out);

  if (n_valid) {
    for (int w = wid; w < num_words32; w += 4) {
      uint32_t mask = s_union_mask[w];
      while (mask != 0u) {
        const int bit = __ffs(static_cast<int>(mask)) - 1;
        mask &= (mask - 1u);
        const int k = (w << 5) + bit;
        if (k >= k_in) break;

        const uint8_t* row_ptr = w_q4n32_rows + static_cast<size_t>(k) * row_bytes;
        const uint16_t packed2 = *reinterpret_cast<const uint16_t*>(row_ptr + byte_col);
        const __half   d_h     = *reinterpret_cast<const __half*>(row_ptr + packed_bytes + scale_grp * 2);
        const float    d_w     = __half2float(d_h);

        const float w0 = (static_cast<float>(packed2 & 0x0Fu) - 8.0f) * d_w;
        const float w1 = (static_cast<float>((packed2 >> 4) & 0x0Fu) - 8.0f) * d_w;
        const float w2 = (static_cast<float>((packed2 >> 8) & 0x0Fu) - 8.0f) * d_w;
        const float w3 = (static_cast<float>((packed2 >> 12) & 0x0Fu) - 8.0f) * d_w;

        #pragma unroll
        for (int b = 0; b < BATCH_CAP; ++b) {
          if (b < batch) {
            const float zf = __half2float(z_f16[static_cast<size_t>(b) * k_in + k]);
            if (zf > 0.0f) {
              const float a = zf * zf;
              acc[b][0] = fmaf(a, w0, acc[b][0]);
              acc[b][1] = fmaf(a, w1, acc[b][1]);
              acc[b][2] = fmaf(a, w2, acc[b][2]);
              acc[b][3] = fmaf(a, w3, acc[b][3]);
            }
          }
        }
      }
    }
  }

  // 4. Reduce across the 4 waves in LDS and store FP16 output.
  if (n_valid) {
    #pragma unroll
    for (int b = 0; b < BATCH_CAP; ++b) {
      s_red[wid][b][lane * 4 + 0] = acc[b][0];
      s_red[wid][b][lane * 4 + 1] = acc[b][1];
      s_red[wid][b][lane * 4 + 2] = acc[b][2];
      s_red[wid][b][lane * 4 + 3] = acc[b][3];
    }
  }
  __syncthreads();

  const int out_n = n0 + tid;
  if (out_n < n_out) {
    for (int b = 0; b < batch; ++b) {
      const float sum = s_red[0][b][tid] + s_red[1][b][tid] + s_red[2][b][tid] + s_red[3][b][tid];
      out_f16[static_cast<size_t>(b) * n_out + out_n] = __float2half_rn(sum);
    }
  }
}

// ============================================================================
// Regime B Stage 1: Fused up_proj ReLU^2 -> 4-Byte Packed CSR Emitter
//   Emits `(t_local:5b, x_fp16:16b)` bucketed by `(m_slab, k)` where M_slab = 32.
//   Grid: (num_m_slabs), Block: 256 threads (4 wavefront64s).
//   Each K-row `k` in `[0..K-1]` gets contiguous CSR slice
//   `[csr_row_ptr[m_slab*(K+1) + k], csr_row_ptr[m_slab*(K+1) + k + 1])`.
// ============================================================================
__global__ void __launch_bounds__(256, 2) spts_emit_csr_count_gfx906_kernel(
    const __half* __restrict__ z_f16,
    int32_t* __restrict__      row_counts,
    int32_t                    m_tokens,
    int32_t                    k_in) {
  const int m_slab = static_cast<int>(blockIdx.y);
  const int m_base = m_slab * kSptsMSlab;
  const int m_len  = min(kSptsMSlab, m_tokens - m_base);
  const int k      = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (k >= k_in) return;

  int32_t cnt = 0;
  for (int t = 0; t < m_len; ++t) {
    const float zf = __half2float(z_f16[static_cast<size_t>(m_base + t) * k_in + k]);
    if (zf > 0.0f) {
      ++cnt;
    }
  }
  row_counts[static_cast<size_t>(m_slab) * (k_in + 1) + k] = cnt;
}

__global__ void __launch_bounds__(256, 1) spts_emit_csr_scan_gfx906_kernel(
    int32_t* __restrict__ csr_row_ptr,
    int32_t               k_in,
    int32_t               num_m_slabs) {
  const int m_slab = static_cast<int>(blockIdx.x);
  if (m_slab >= num_m_slabs || threadIdx.x != 0) return;

  int32_t* ptr = csr_row_ptr + static_cast<size_t>(m_slab) * (k_in + 1);
  int32_t running = m_slab * k_in * kSptsMSlab;  // Worst-case slab-disjoint base or packed offset
  for (int k = 0; k < k_in; ++k) {
    const int32_t c = ptr[k];
    ptr[k] = running;
    running += c;
  }
  ptr[k_in] = running;
}

__global__ void __launch_bounds__(256, 2) spts_emit_csr_pack_gfx906_kernel(
    const __half* __restrict__      z_f16,
    const int32_t* __restrict__     csr_row_ptr,
    Dory2SptsCsrEntry* __restrict__ csr_entries,
    int32_t                         m_tokens,
    int32_t                         k_in) {
  const int m_slab = static_cast<int>(blockIdx.y);
  const int m_base = m_slab * kSptsMSlab;
  const int m_len  = min(kSptsMSlab, m_tokens - m_base);
  const int k      = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (k >= k_in) return;

  int32_t dst = csr_row_ptr[static_cast<size_t>(m_slab) * (k_in + 1) + k];
  for (int t = 0; t < m_len; ++t) {
    const float zf = __half2float(z_f16[static_cast<size_t>(m_base + t) * k_in + k]);
    if (zf > 0.0f) {
      const __half ah = __float2half_rn(zf * zf);
      const uint16_t a_bits = *reinterpret_cast<const uint16_t*>(&ah);
      csr_entries[dst++] = dory2_spts_csr_pack(static_cast<uint32_t>(t), a_bits);
    }
  }
}

// ============================================================================
// Regime B Stage 2: K-Slab L2-Resident Register-Stationary Single-Wave64 SpTS
//   - Single-wave64 WG (`blockDim = 64`), `BN = 256 x M_slab = 32`
//   - Static `y_acc[32][2]` (`__half2`, 64 VGPRs/lane, total ~92 VGPRs -> 8 waves/CU = 480 slots)
//   - SGPR-uniform 32-way switch dispatch straight to static `y_acc[t_local]`
//   - Launched one K_slab at a time (`K_slab=2048` Q4_N32 = 3.60 MiB < 4 MiB L2;
//     `K_slab=1024` INT8 = 3.00 MiB < 4 MiB L2) with FP32 flush per K_slab!
// ============================================================================
template <bool IS_INT8_ROWS>
__global__ void __launch_bounds__(64, 8) spts_kslab_wave64_gfx906_kernel(
    const Dory2SptsCsrEntry* __restrict__ csr_entries,
    const int32_t* __restrict__           csr_row_ptr,
    const uint8_t* __restrict__           w_rows,
    float* __restrict__                   out_f32_acc,
    __half* __restrict__                  out_f16,
    int32_t                               m_tokens,
    int32_t                               k_in,
    int32_t                               n_out,
    int32_t                               k_slab_start,
    int32_t                               k_slab_end,
    int32_t                               is_first_slab,
    int32_t                               is_last_slab) {
  const int lane   = static_cast<int>(threadIdx.x);   // 0..63
  const int n_tile = static_cast<int>(blockIdx.x);
  const int m_slab = static_cast<int>(blockIdx.y);

  const int n_col  = n_tile * kSptsBN + lane * 4;     // 64 lanes x 4 cols = BN = 256
  const int m_base = m_slab * kSptsMSlab;
  const int m_len  = min(kSptsMSlab, m_tokens - m_base);
  if (n_col >= n_out || m_len <= 0) return;

  // Static 64-VGPR register-stationary accumulator tile: 32 tokens x 2 half2 (= 4 N-cols/lane).
  __half2 y_acc[kSptsMSlab][2];
  const __half2 zero_h2 = __float22half2_rn(make_float2(0.0f, 0.0f));
  #pragma unroll
  for (int t = 0; t < kSptsMSlab; ++t) {
    y_acc[t][0] = zero_h2;
    y_acc[t][1] = zero_h2;
  }

  const int32_t* slab_row_ptr = csr_row_ptr + static_cast<size_t>(m_slab) * (k_in + 1);
  const size_t row_bytes = IS_INT8_ROWS
                               ? static_cast<size_t>(n_out + 4)
                               : static_cast<size_t>((n_out >> 1) + (n_out >> 5) * 2);
  const size_t packed_bytes = static_cast<size_t>(n_out >> 1);
  const size_t scale_grp    = static_cast<size_t>(n_col >> 5);

  // Stream active K-rows inside this L2-resident K-slab.
  for (int k = k_slab_start; k < k_slab_end; ++k) {
    const int32_t e_beg = static_cast<int32_t>(readfirstlane_u32(static_cast<uint32_t>(slab_row_ptr[k])));
    const int32_t e_end = static_cast<int32_t>(readfirstlane_u32(static_cast<uint32_t>(slab_row_ptr[k + 1])));
    if (e_beg >= e_end) continue;

    // Load 4 N-columns of row k ONCE from L2 into 2 __half2 VGPRs.
    const uint8_t* row_ptr = w_rows + static_cast<size_t>(k) * row_bytes;
    __half2 w01, w23;
    if constexpr (IS_INT8_ROWS) {
      const int32_t w4_i8 = *reinterpret_cast<const int32_t*>(row_ptr + n_col);
      const float   row_s = *reinterpret_cast<const float*>(row_ptr + n_out);
      unpack_int8_4cols(w4_i8, row_s, w01, w23);
    } else {
      const uint16_t packed2 = *reinterpret_cast<const uint16_t*>(row_ptr + (n_col >> 1));
      const __half   scale_h = *reinterpret_cast<const __half*>(row_ptr + packed_bytes + scale_grp * 2);
      unpack_q4n32_4cols(packed2, scale_h, w01, w23);
    }

    // Reuse loaded weight row across every active token in M_slab=32 via SGPR-uniform 32-way switch!
    for (int32_t e = e_beg; e < e_end; ++e) {
      const uint32_t entry = readfirstlane_u32(csr_entries[e]);
      const uint32_t t_loc = dory2_spts_csr_t_local(entry);
      const uint16_t x_bits = dory2_spts_csr_x_f16_bits(entry);
      const __half x_h = *reinterpret_cast<const __half*>(&x_bits);
      const __half2 x_h2 = __halves2half2(x_h, x_h);
      spts_dispatch_32way(t_loc, x_h2, w01, w23, y_acc);
    }
  }

  // FP32 flush per K_slab (prevents FP16 drift across K=12,288).
  for (int t = 0; t < m_len; ++t) {
    const float2 f01 = __half22float2(y_acc[t][0]);
    const float2 f23 = __half22float2(y_acc[t][1]);
    const size_t base = static_cast<size_t>(m_base + t) * n_out + n_col;

    float v0 = f01.x;
    float v1 = f01.y;
    float v2 = f23.x;
    float v3 = f23.y;
    if (!is_first_slab) {
      v0 += out_f32_acc[base + 0];
      v1 += out_f32_acc[base + 1];
      v2 += out_f32_acc[base + 2];
      v3 += out_f32_acc[base + 3];
    }
    out_f32_acc[base + 0] = v0;
    out_f32_acc[base + 1] = v1;
    out_f32_acc[base + 2] = v2;
    out_f32_acc[base + 3] = v3;

    if (is_last_slab && out_f16 != nullptr) {
      out_f16[base + 0] = __float2half_rn(v0);
      out_f16[base + 1] = __float2half_rn(v1);
      out_f16[base + 2] = __float2half_rn(v2);
      out_f16[base + 3] = __float2half_rn(v3);
    }
  }
}

}  // namespace dory_gfx906

// ============================================================================
// C ABI Entry Points
// ============================================================================
extern "C" {

int32_t dory_gfx906_spts_emit_csr_relu2(
    const void*        z_f16,
    Dory2SptsCsrEntry* csr_entries,
    int32_t*           csr_row_ptr,
    int32_t            m_tokens,
    int32_t            k_in,
    void*              hip_stream) {
  if (!z_f16 || !csr_entries || !csr_row_ptr || m_tokens <= 0 || k_in <= 0) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const int32_t num_m_slabs = (m_tokens + DORY2_SPTS_M_SLAB - 1) / DORY2_SPTS_M_SLAB;
  const dim3 grid_k(static_cast<unsigned int>((k_in + 255) / 256), static_cast<unsigned int>(num_m_slabs), 1u);
  const dim3 block(256u, 1u, 1u);

  hipLaunchKernelGGL(
      dory_gfx906::spts_emit_csr_count_gfx906_kernel,
      grid_k, block, 0, stream,
      static_cast<const __half*>(z_f16), csr_row_ptr, m_tokens, k_in);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return static_cast<int32_t>(err);

  hipLaunchKernelGGL(
      dory_gfx906::spts_emit_csr_scan_gfx906_kernel,
      dim3(static_cast<unsigned int>(num_m_slabs), 1u, 1u), block, 0, stream,
      csr_row_ptr, k_in, num_m_slabs);
  err = hipGetLastError();
  if (err != hipSuccess) return static_cast<int32_t>(err);

  hipLaunchKernelGGL(
      dory_gfx906::spts_emit_csr_pack_gfx906_kernel,
      grid_k, block, 0, stream,
      static_cast<const __half*>(z_f16), csr_row_ptr, csr_entries, m_tokens, k_in);
  return static_cast<int32_t>(hipGetLastError());
}

int32_t dory_gfx906_spts_q4n32_sp_union_regime_a(
    const void*    z_f16,
    const uint8_t* w_q4n32_rows,
    void*          out_f16,
    int32_t        batch,
    int32_t        k_in,
    int32_t        n_out,
    void*          hip_stream) {
  if (!z_f16 || !w_q4n32_rows || !out_f16 || batch < 1 || batch > 4 ||
      k_in <= 0 || k_in > DORY2_INTERMEDIATE_SIZE || n_out <= 0 || (n_out & 31) != 0) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const dim3 grid(static_cast<unsigned int>((n_out + DORY2_SPTS_BN - 1) / DORY2_SPTS_BN), 1u, 1u);
  const dim3 block(256u, 1u, 1u);
  if (batch == 1) {
    hipLaunchKernelGGL(
        (dory_gfx906::spts_q4n32_sp_union_regime_a_gfx906_kernel<1>),
        grid, block, 0, stream,
        static_cast<const __half*>(z_f16), w_q4n32_rows, static_cast<__half*>(out_f16),
        batch, k_in, n_out);
  } else {
    hipLaunchKernelGGL(
        (dory_gfx906::spts_q4n32_sp_union_regime_a_gfx906_kernel<4>),
        grid, block, 0, stream,
        static_cast<const __half*>(z_f16), w_q4n32_rows, static_cast<__half*>(out_f16),
        batch, k_in, n_out);
  }
  return static_cast<int32_t>(hipGetLastError());
}

int32_t dory_gfx906_spts_q4n32_kslab_regime_b(
    const Dory2SptsCsrEntry* csr_entries,
    const int32_t*           csr_row_ptr,
    const uint8_t*           w_q4n32_rows,
    float*                   out_f32_acc,
    void*                    out_f16,
    int32_t                  m_tokens,
    int32_t                  k_in,
    int32_t                  n_out,
    void*                    hip_stream) {
  if (!csr_entries || !csr_row_ptr || !w_q4n32_rows || !out_f32_acc ||
      m_tokens <= 0 || k_in <= 0 || n_out <= 0 || (n_out & 31) != 0) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const int32_t num_m_slabs = (m_tokens + DORY2_SPTS_M_SLAB - 1) / DORY2_SPTS_M_SLAB;
  const dim3 grid(static_cast<unsigned int>((n_out + DORY2_SPTS_BN - 1) / DORY2_SPTS_BN),
                  static_cast<unsigned int>(num_m_slabs), 1u);
  const dim3 block(64u, 1u, 1u);

  for (int32_t ks = 0; ks < k_in; ks += DORY2_SPTS_Q4N32_K_SLAB) {
    const int32_t ke = (ks + DORY2_SPTS_Q4N32_K_SLAB < k_in) ? (ks + DORY2_SPTS_Q4N32_K_SLAB) : k_in;
    const int32_t is_first = (ks == 0) ? 1 : 0;
    const int32_t is_last  = (ke == k_in) ? 1 : 0;
    hipLaunchKernelGGL(
        (dory_gfx906::spts_kslab_wave64_gfx906_kernel<false>),
        grid, block, 0, stream,
        csr_entries, csr_row_ptr, w_q4n32_rows, out_f32_acc, static_cast<__half*>(out_f16),
        m_tokens, k_in, n_out, ks, ke, is_first, is_last);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int32_t>(err);
  }
  return static_cast<int32_t>(hipSuccess);
}

int32_t dory_gfx906_spts_int8_kslab_regime_b(
    const Dory2SptsCsrEntry* csr_entries,
    const int32_t*           csr_row_ptr,
    const uint8_t*           w_int8_rows,
    float*                   out_f32_acc,
    void*                    out_f16,
    int32_t                  m_tokens,
    int32_t                  k_in,
    int32_t                  n_out,
    void*                    hip_stream) {
  if (!csr_entries || !csr_row_ptr || !w_int8_rows || !out_f32_acc ||
      m_tokens <= 0 || k_in <= 0 || n_out <= 0 || (n_out & 3) != 0) {
    return static_cast<int32_t>(hipErrorInvalidValue);
  }
  hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const int32_t num_m_slabs = (m_tokens + DORY2_SPTS_M_SLAB - 1) / DORY2_SPTS_M_SLAB;
  const dim3 grid(static_cast<unsigned int>((n_out + DORY2_SPTS_BN - 1) / DORY2_SPTS_BN),
                  static_cast<unsigned int>(num_m_slabs), 1u);
  const dim3 block(64u, 1u, 1u);

  for (int32_t ks = 0; ks < k_in; ks += DORY2_SPTS_INT8_K_SLAB) {
    const int32_t ke = (ks + DORY2_SPTS_INT8_K_SLAB < k_in) ? (ks + DORY2_SPTS_INT8_K_SLAB) : k_in;
    const int32_t is_first = (ks == 0) ? 1 : 0;
    const int32_t is_last  = (ke == k_in) ? 1 : 0;
    hipLaunchKernelGGL(
        (dory_gfx906::spts_kslab_wave64_gfx906_kernel<true>),
        grid, block, 0, stream,
        csr_entries, csr_row_ptr, w_int8_rows, out_f32_acc, static_cast<__half*>(out_f16),
        m_tokens, k_in, n_out, ks, ke, is_first, is_last);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return static_cast<int32_t>(err);
  }
  return static_cast<int32_t>(hipSuccess);
}

}  // extern "C"
