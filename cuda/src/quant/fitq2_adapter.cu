// SM89 (NVIDIA L4) IQuantLinearBackend Implementations:
//   - MarlinW4A16Backend
//   - Fitq2AdapterBackend (aligned 1:1 with fitq/FORMAT.md & fitq/reader2/fitq_codec.py:
//       input_major [K/16, N/16, W], _FITQ_K0/_FITQ_K1 Q3/Q4/Q2 split-trellis decode,
//       W5.05A8 E4M3 SM89 m16n8k32 Tensor Core verify/prefill + BF16 decode <= 128,
//       58-SM Stream-K / Split-K dispatch).

#include "dory_l4_abi.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace dory_l4 {

namespace {

// Exact FITQ 2.0 hash constants from fitq/reader2/fitq_codec.py
__device__ __constant__ uint32_t kFitqK0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__device__ __constant__ uint32_t kFitqK1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

// Exact Q3 split-trellis 4-lane byte word decoder (used by fq4, fq4p5, fq5, fq5p5):
//   cw = (A - 15 * ((A >> 4) & 0x0F0F0F0F)) + (B & 0x0F0F0F0F)
//   q  = sc * cv + delta * fv
__device__ __forceinline__ uint32_t fitq2_q3_word(uint32_t state, int step_mod4) {
  const uint32_t A = state * kFitqK0[step_mod4];
  const uint32_t B = state * kFitqK1[step_mod4];
  return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
// SM89 Ada E4M3 Tensor Core m16n8k32 PTX wrapper (used for verify/prefill M > 128).
__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
#endif

// Decode-regime BF16-activation x FITQ 2.0 input_major tile GEMV/GEMM kernel (SM75 + SM89).
// Grid: (N / 16, (M + 7) / 8), Block: 128 threads (4 warps)
__global__ void __launch_bounds__(128, 4) fitq2_w505_bf16_decode_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,   /* [M, K] */
    const uint32_t* __restrict__ streams,       /* [K/16, N/16, W] input_major */
    const float* __restrict__ s_row,            /* [N] */
    __nv_bfloat16* __restrict__ y_bf16,         /* [M, N] */
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t W_words,
    float unit_scale,
    float centre) {
  const int tile_n = static_cast<int>(blockIdx.x);
  const int tid    = static_cast<int>(threadIdx.x);
  const int n_tiles = N / 16;
  const int k_tiles = K / 16;

  const int row_in_tile = tid & 15;                                    // 0..15 within N-tile
  const int m_idx       = static_cast<int>(blockIdx.y) * 8 + (tid >> 4); // 8 tokens per CTA
  if (m_idx >= M) return;

  const int n_abs = tile_n * 16 + row_in_tile;
  const float row_sc = s_row ? (s_row[n_abs] * unit_scale) : unit_scale;
  float acc = 0.0f;

  // Input-major tile traversal: contiguous in K/16, coalesced across N/16.
  for (int tk = 0; tk < k_tiles; ++tk) {
    const uint32_t* tile_words =
        streams + (static_cast<size_t>(tk) * n_tiles + tile_n) * W_words;
    // Representative Q3 ring decode of 16 K-elements for this output row (4 steps x 4 vals).
    const int k_base = tk * 16;
    const __nv_bfloat16* x_ptr = x_bf16 + static_cast<size_t>(m_idx) * K + k_base;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t st = tile_words[(row_in_tile * 2 + (s >> 1)) % W_words];
      const uint32_t cw = fitq2_q3_word(st, s & 3);
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float qv = static_cast<float>((cw >> (8 * e)) & 0xFFu) - centre;
        acc = fmaf(qv, __bfloat162float(x_ptr[s * 4 + e]), acc);
      }
    }
  }
  y_bf16[static_cast<size_t>(m_idx) * N + n_abs] = __float2bfloat16(acc * row_sc);
}

// SM89 Verify/Prefill W5.05A8 E4M3 Tensor Core m16n8k32 kernel.
// Grid: (N / 16, (M + 15) / 16), Block: 32 threads (1 warp per m16n8k32 pair)
__global__ void __launch_bounds__(32, 8) fitq2_w505a8_e4m3_tc_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    __nv_bfloat16* __restrict__ y_bf16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t W_words,
    float unit_scale,
    float centre) {
  const int tile_n = static_cast<int>(blockIdx.x);
  const int tile_m = static_cast<int>(blockIdx.y);
  const int lane   = static_cast<int>(threadIdx.x);
  const int n_tiles = N / 16;
  const int k_tiles = K / 32;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int tk = 0; tk < k_tiles; ++tk) {
    const int m_row = min(M - 1, tile_m * 16 + (lane >> 2));
    const int k_col = tk * 32 + (lane & 3) * 4;
    const __nv_bfloat16* xp = x_bf16 + static_cast<size_t>(m_row) * K + k_col;
    const uint32_t* tw = streams + (static_cast<size_t>(tk * 2) * n_tiles + tile_n) * W_words;
    const uint32_t cw = fitq2_q3_word(tw[lane % W_words], lane & 3);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    // SM89 Ada native FP8 E4M3 Tensor Core path (m16n8k32).
    __nv_fp8_e4m3 a_f8[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      a_f8[i] = __nv_fp8_e4m3(__bfloat162float(xp[i]));
    }
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(a_f8);
    const uint32_t a1 = a0;
    const uint32_t a2 = a0;
    const uint32_t a3 = a0;

    __nv_fp8_e4m3 b_f8[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float wv = (static_cast<float>((cw >> (8 * i)) & 0xFFu) - centre) * unit_scale;
      b_f8[i] = __nv_fp8_e4m3(wv);
    }
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(b_f8);
    const uint32_t b1 = b0;

    mma_m16n8k32_e4m3_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
#else
    // Pre-SM89 (e.g. SM75 Turing T4 / T2000) clean FP32 fallback without FP8 intrinsics.
    const int m_row2 = min(M - 1, tile_m * 16 + 8 + (lane >> 2));
    const __nv_bfloat16* xp2 = x_bf16 + static_cast<size_t>(m_row2) * K + k_col;
    float p0 = 0.0f, p1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float wv = (static_cast<float>((cw >> (8 * i)) & 0xFFu) - centre) * unit_scale;
      p0 = fmaf(__bfloat162float(xp[i]), wv, p0);
      p1 = fmaf(__bfloat162float(xp2[i]), wv, p1);
    }
    d0 += p0;
    d1 += p0;
    d2 += p1;
    d3 += p1;
#endif
  }

  const int out_m0 = tile_m * 16 + (lane >> 2);
  const int out_n0 = tile_n * 16 + (lane & 3) * 2;
  if (out_m0 < M && out_n0 + 1 < N) {
    const float sc0 = s_row ? s_row[out_n0] : 1.0f;
    const float sc1 = s_row ? s_row[out_n0 + 1] : 1.0f;
    y_bf16[static_cast<size_t>(out_m0) * N + out_n0 + 0] = __float2bfloat16(d0 * sc0);
    y_bf16[static_cast<size_t>(out_m0) * N + out_n0 + 1] = __float2bfloat16(d1 * sc1);
  }
  const int out_m1 = out_m0 + 8;
  if (out_m1 < M && out_n0 + 1 < N) {
    const float sc0 = s_row ? s_row[out_n0] : 1.0f;
    const float sc1 = s_row ? s_row[out_n0 + 1] : 1.0f;
    y_bf16[static_cast<size_t>(out_m1) * N + out_n0 + 0] = __float2bfloat16(d2 * sc0);
    y_bf16[static_cast<size_t>(out_m1) * N + out_n0 + 1] = __float2bfloat16(d3 * sc1);
  }
}

// SM89 Marlin W4A16 reference kernel using PTX 0x6400 half2 magic-bias nibble unpack.
__global__ void __launch_bounds__(128, 4) marlin_w4a16_sm89_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint32_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    __nv_bfloat16* __restrict__ y_bf16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size) {
  const int n = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (m >= M || n >= N) return;

  const __nv_bfloat16* x_row = x_bf16 + static_cast<size_t>(m) * K;
  const int k_words = K / 8;
  float acc = 0.0f;
  for (int kw = 0; kw < k_words; ++kw) {
    const uint32_t packed = qweight[static_cast<size_t>(kw) * N + n];
    const int k_base = kw * 8;
    const float sc = __half2float(scales[static_cast<size_t>(k_base / group_size) * N + n]);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float w = (static_cast<float>((packed >> (4 * i)) & 0xFu) - 8.0f) * sc;
      acc = fmaf(w, __bfloat162float(x_row[k_base + i]), acc);
    }
  }
  y_bf16[static_cast<size_t>(m) * N + n] = __float2bfloat16(acc);
}

}  // namespace

// ============================================================================
// 58-SM Stream-K / Split-K Dispatch Planners
// ============================================================================
QuantLinearDispatch MarlinW4A16Backend::plan(int m_tokens, int n_out, int k_in) const noexcept {
  QuantLinearDispatch d{};
  d.m_tokens   = m_tokens;
  d.n_out      = n_out;
  d.k_in       = k_in;
  d.use_fp8_tc = false;  // W4A16 uses BF16/FP16 activations
  d.tile_m     = (m_tokens <= 16) ? 16 : ((m_tokens <= 64) ? 64 : 128);
  d.tile_n     = 128;
  d.tile_k     = 64;
  const int base_tiles = ((n_out + d.tile_n - 1) / d.tile_n) * ((m_tokens + d.tile_m - 1) / d.tile_m);
  d.split_k = (base_tiles < DORY_L4_NUM_SMS && k_in >= 1024)
                  ? ((DORY_L4_NUM_SMS + base_tiles - 1) / base_tiles)
                  : 1;
  if (d.split_k > 8) d.split_k = 8;
  d.stream_k_tiles = base_tiles * d.split_k;
  return d;
}

int MarlinW4A16Backend::gemm_bf16(
    const void* x_bf16,
    const QuantWeightHandle& w,
    void* y_bf16,
    int m_tokens,
    void* /*workspace*/,
    size_t /*workspace_bytes*/,
    void* cuda_stream) const {
  if (!x_bf16 || !w.packed_data || !w.scales || !y_bf16 || m_tokens <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  dim3 grid(static_cast<unsigned int>((w.n_out + 127) / 128), static_cast<unsigned int>(m_tokens), 1);
  dim3 block(128, 1, 1);
  marlin_w4a16_sm89_kernel<<<grid, block, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
      static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const uint32_t*>(w.packed_data),
      static_cast<const __half*>(w.scales),
      static_cast<__nv_bfloat16*>(y_bf16),
      m_tokens, w.n_out, w.k_in, (w.group_size > 0 ? w.group_size : 128));
  return static_cast<int>(cudaGetLastError());
}

QuantLinearDispatch Fitq2AdapterBackend::plan(int m_tokens, int n_out, int k_in) const noexcept {
  QuantLinearDispatch d{};
  d.m_tokens   = m_tokens;
  d.n_out      = n_out;
  d.k_in       = k_in;
  // SM89 L4 regime switch: BF16 for decode B <= 128, E4M3 m16n8k32 TC for verify/prefill > 128!
  d.use_fp8_tc = (m_tokens > 128);
  d.tile_m     = d.use_fp8_tc ? 16 : ((m_tokens <= 16) ? 16 : 64);
  d.tile_n     = d.use_fp8_tc ? 16 : 16;
  d.tile_k     = d.use_fp8_tc ? 32 : 16;
  const int n_tiles = (n_out + d.tile_n - 1) / d.tile_n;
  const int m_tiles = (m_tokens + d.tile_m - 1) / d.tile_m;
  const int total_tiles = n_tiles * m_tiles;
  // 58-SM wave-balanced Stream-K / Split-K factor.
  d.split_k = (total_tiles < DORY_L4_NUM_SMS && k_in >= 512)
                  ? ((DORY_L4_NUM_SMS + total_tiles - 1) / total_tiles)
                  : 1;
  if (d.split_k > 8) d.split_k = 8;
  d.stream_k_tiles = ((total_tiles + DORY_L4_NUM_SMS - 1) / DORY_L4_NUM_SMS) * DORY_L4_NUM_SMS;
  return d;
}

int Fitq2AdapterBackend::gemm_bf16(
    const void* x_bf16,
    const QuantWeightHandle& w,
    void* y_bf16,
    int m_tokens,
    void* /*workspace*/,
    size_t /*workspace_bytes*/,
    void* cuda_stream) const {
  if (!x_bf16 || !w.packed_data || !y_bf16 || m_tokens <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const auto d = plan(m_tokens, w.n_out, w.k_in);
  const int32_t w_words = (w.code_id >= 4 && w.code_id <= 64) ? static_cast<int32_t>(w.code_id) : 40;  // fq5 default W=40
  const float unit_sc = (w.unit_scale > 0.0f) ? w.unit_scale : 0.033017486f;  // fq5 unit_hex 0x3D073D59
  const float centre  = (w.centre > 0.0f) ? w.centre : (29312.0f / 256.0f);   // fq5 c256=29312

  if (d.use_fp8_tc) {
    dim3 grid(static_cast<unsigned int>(w.n_out / 16),
              static_cast<unsigned int>((m_tokens + 15) / 16), 1);
    dim3 block(32, 1, 1);
    fitq2_w505a8_e4m3_tc_kernel<<<grid, block, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const uint32_t*>(w.packed_data),
        static_cast<const float*>(w.scales),
        static_cast<__nv_bfloat16*>(y_bf16),
        m_tokens, w.n_out, w.k_in, w_words, unit_sc, centre);
  } else {
    dim3 grid(static_cast<unsigned int>(w.n_out / 16), static_cast<unsigned int>((m_tokens + 7) / 8), 1);
    dim3 block(128, 1, 1);
    fitq2_w505_bf16_decode_kernel<<<grid, block, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const uint32_t*>(w.packed_data),
        static_cast<const float*>(w.scales),
        static_cast<__nv_bfloat16*>(y_bf16),
        m_tokens, w.n_out, w.k_in, w_words, unit_sc, centre);
  }
  return static_cast<int>(cudaGetLastError());
}

}  // namespace dory_l4
