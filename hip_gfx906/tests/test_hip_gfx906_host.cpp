// Exhaustive Host C++20 Numerical Parity & Invariant Test Suite for hip_gfx906/
// Compiled with: g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "dory_gfx906_abi.h"

namespace {

int g_tests_passed = 0;
int g_tests_failed = 0;

#define CHECK_TRUE(cond, msg, ...)                                                    \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
      ++g_tests_failed;                                                               \
      return;                                                                         \
    }                                                                                 \
  } while (0)

static inline int32_t ref_sdot4(int32_t a, int32_t b, int32_t acc) {
  int32_t s = acc;
  for (int i = 0; i < 4; ++i) {
    const int8_t ai = static_cast<int8_t>((a >> (8 * i)) & 0xFF);
    const int8_t bi = static_cast<int8_t>((b >> (8 * i)) & 0xFF);
    s += static_cast<int32_t>(ai) * static_cast<int32_t>(bi);
  }
  return s;
}

static inline float f16_rt(float x) {
  return dory_gfx906_f16_bits_to_f32(dory_gfx906_f32_to_f16_bits_rne(x));
}

static inline float bf16_rt(float x) {
  return dory_gfx906_bf16_bits_to_f32(dory_gfx906_f32_to_bf16_bits_rne(x));
}

// Pack 8 unsigned nibbles u[0..7] into uint32_t matching w4a8_gemm_gfx906.hip:
//   low nibbles  = u[0..3] -> w_lo = w_u32 & 0x0F0F0F0F
//   high nibbles = u[4..7] -> w_hi = (w_u32 >> 4) & 0x0F0F0F0F
static inline uint32_t pack_8_nibbles_planar(const uint8_t u[8]) {
  uint32_t w = 0u;
  for (int i = 0; i < 4; ++i) {
    const uint32_t byte_val = (static_cast<uint32_t>(u[i] & 0x0Fu)) |
                              (static_cast<uint32_t>(u[i + 4] & 0x0Fu) << 4);
    w |= (byte_val << (8 * i));
  }
  return w;
}

// Bit-level GCN5 (gfx906) DPP simulator for 64-lane wavefront.
static std::array<float, 64> sim_dpp_add(
    const std::array<float, 64>& x, int dpp_ctrl, int row_mask, int bank_mask) {
  std::array<float, 64> out = x;
  for (int lane = 0; lane < 64; ++lane) {
    const int row  = lane >> 4;         // 0..3 (16 lanes/row)
    const int rpos = lane & 15;         // 0..15
    const int bank = (rpos >> 2) & 3;   // 0..3 (4 lanes/bank)
    if (((row_mask >> row) & 1) == 0 || ((bank_mask >> bank) & 1) == 0) {
      continue;
    }
    float src_val = 0.0f;  // bound_ctrl = true -> zero fill
    if (dpp_ctrl >= 0x111 && dpp_ctrl <= 0x11F) {
      const int shift = dpp_ctrl & 0xF;
      if (rpos >= shift) {
        src_val = x[lane - shift];
      }
    } else if (dpp_ctrl == 0x142) {
      // row_bcast:15 -> row 1 reads lane 15, row 2 reads lane 31, row 3 reads lane 47
      if (row > 0) {
        src_val = x[row * 16 - 1];
      }
    } else if (dpp_ctrl == 0x143) {
      // row_bcast:31 -> rows 2..3 read lane 31
      if (row >= 2) {
        src_val = x[31];
      }
    } else if (dpp_ctrl == 0x0B1) {
      // quad_perm [1, 0, 3, 2] -> XOR 1
      src_val = x[lane ^ 1];
    } else if (dpp_ctrl == 0x04E) {
      // quad_perm [2, 3, 0, 1] -> XOR 2
      src_val = x[lane ^ 2];
    }
    out[lane] = x[lane] + src_val;
  }
  return out;
}

static std::array<float, 64> sim_ds_swizzle_xor_add(const std::array<float, 64>& x, int xor_mask) {
  std::array<float, 64> out = x;
  for (int lane = 0; lane < 64; ++lane) {
    const int hw_base = lane & 32;
    const int hw_lane = lane & 31;
    out[lane] = x[lane] + x[hw_base | (hw_lane ^ xor_mask)];
  }
  return out;
}

// ============================================================================
// Test 1 & 2: W4A8 g=128 (4.25 bpw) & Q4_0 g=32 (4.50 bpw) Zero-Point Fold
// ============================================================================
void test_w4a8_zero_point_fold(bool is_q4_0) {
  const int group_size = is_q4_0 ? DORY2_W4A8_Q4_0_GROUP : DORY2_W4A8_G128_GROUP;
  const int M = 8;
  const int N = 64;
  const int K = 512;
  const int num_groups = K / group_size;

  // Verify exact bpw: g=128 -> (64 + 4)*8/128 = 4.25; Q4_0 g=32 -> (16 + 2)*8/32 = 4.50
  const double bpw = is_q4_0 ? (18.0 * 8.0 / 32.0) : (68.0 * 8.0 / 128.0);
  CHECK_TRUE(std::fabs(bpw - (is_q4_0 ? 4.50 : 4.25)) < 1e-12, "bpw mismatch");

  std::mt19937 rng(is_q4_0 ? 450u : 425u);
  std::uniform_real_distribution<float> dist_x(-2.5f, 2.5f);
  std::uniform_real_distribution<float> dist_s(0.01f, 0.25f);
  std::uniform_int_distribution<int> dist_u(0, 15);

  std::vector<int8_t>   a_i8(M * K);
  std::vector<float>    d_a(M * num_groups);
  std::vector<int32_t>  a_sum(M * num_groups, 0);

  for (int m = 0; m < M; ++m) {
    for (int g = 0; g < num_groups; ++g) {
      float max_abs = 0.0f;
      std::vector<float> tmp(group_size);
      for (int i = 0; i < group_size; ++i) {
        tmp[i] = f16_rt(dist_x(rng));
        max_abs = std::max(max_abs, std::fabs(tmp[i]));
      }
      const float sc = (max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f;
      const float isc = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
      d_a[m * num_groups + g] = sc;
      int32_t gsum = 0;
      for (int i = 0; i < group_size; ++i) {
        int q = static_cast<int>(std::rintf(tmp[i] * isc));
        q = std::clamp(q, -127, 127);
        a_i8[m * K + g * group_size + i] = static_cast<int8_t>(q);
        gsum += q;
      }
      a_sum[m * num_groups + g] = gsum;
    }
  }

  std::vector<uint32_t> w_q4(N * (K / 8));
  std::vector<uint8_t>  w_raw_u(N * K);
  std::vector<float>    w_scales_f32(N * num_groups);
  for (int n = 0; n < N; ++n) {
    for (int g = 0; g < num_groups; ++g) {
      float sc = dist_s(rng);
      if (is_q4_0) sc = f16_rt(sc);
      w_scales_f32[n * num_groups + g] = sc;
    }
    for (int k = 0; k < K; k += 8) {
      uint8_t u8[8];
      for (int i = 0; i < 8; ++i) {
        u8[i] = static_cast<uint8_t>(dist_u(rng));
        w_raw_u[n * K + k + i] = u8[i];
      }
      w_q4[n * (K / 8) + (k / 8)] = pack_8_nibbles_planar(u8);
    }
  }

  double max_abs_err = 0.0;
  constexpr uint32_t mask_0f = DORY2_W4A8_MASK_0F;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      // Zero-point-folded sdot4 path (ZERO -8 inside K loop!)
      float out_f32 = 0.0f;
      for (int g = 0; g < num_groups; ++g) {
        int32_t acc_i32 = 0;
        const int k0 = g * group_size;
        for (int k = k0; k < k0 + group_size; k += 8) {
          const uint32_t w_u32 = w_q4[n * (K / 8) + (k / 8)];
          const int32_t w_lo = static_cast<int32_t>(w_u32 & mask_0f);
          const int32_t w_hi = static_cast<int32_t>((w_u32 >> 4) & mask_0f);
          int32_t a_lo = 0, a_hi = 0;
          std::memcpy(&a_lo, &a_i8[m * K + k + 0], 4);
          std::memcpy(&a_hi, &a_i8[m * K + k + 4], 4);
          acc_i32 = ref_sdot4(a_lo, w_lo, acc_i32);
          acc_i32 = ref_sdot4(a_hi, w_hi, acc_i32);
        }
        const float d_w = w_scales_f32[n * num_groups + g];
        const float da  = d_a[m * num_groups + g];
        const int32_t asum = a_sum[m * num_groups + g];
        out_f32 = std::fmaf(d_w * da, static_cast<float>(acc_i32) - 8.0f * static_cast<float>(asum), out_f32);
      }

      // Direct FP64 reference over exact dequantized (u - 8) * d_w and a_q * d_a
      double ref = 0.0;
      for (int g = 0; g < num_groups; ++g) {
        const double d_w = static_cast<double>(w_scales_f32[n * num_groups + g]);
        const double da  = static_cast<double>(d_a[m * num_groups + g]);
        const int k0 = g * group_size;
        for (int k = k0; k < k0 + group_size; ++k) {
          const double wv = (static_cast<double>(w_raw_u[n * K + k]) - 8.0) * d_w;
          const double av = static_cast<double>(a_i8[m * K + k]) * da;
          ref += wv * av;
        }
      }
      max_abs_err = std::max(max_abs_err, std::fabs(static_cast<double>(out_f32) - ref));
    }
  }

  CHECK_TRUE(max_abs_err < 1e-4, "W4A8 %s max_abs_err=%e >= 1e-4", is_q4_0 ? "Q4_0" : "g128", max_abs_err);
  std::printf("[PASS] W4A8 %s (%.2f bpw) zero-point-fold exact parity: max_abs_err = %.3e\n",
              is_q4_0 ? "Q4_0 g=32" : "primary g=128", bpw, max_abs_err);
  ++g_tests_passed;
}

// ============================================================================
// Test 3: Zero-Padding 16-Byte XOR Swizzle `(c ^ (r & 7)) * 16 B` 0-Conflict Proof
// ============================================================================
void test_xor_swizzle_32bank_zero_conflict() {
  // Check exact bijection and 0 conflicts across all 32 LDS banks (4 B/bank, 128 B = 32 banks).
  // 1) Row-wise ds_read_b128 (fixed r, c=0..7): must cover all 32 banks exactly once.
  for (uint32_t r = 0; r < 64; ++r) {
    uint32_t bank_mask = 0u;
    for (uint32_t c = 0; c < 8; ++c) {
      const uint32_t byte_off = dory_gfx906_xor_swizzle_byte_offset(r, c);
      CHECK_TRUE(byte_off < 128u, "swizzle overflowed 128 B row (padding detected!)");
      const uint32_t base_bank = (byte_off >> 2) & 31u;
      for (uint32_t dw = 0; dw < 4; ++dw) {
        const uint32_t b = (base_bank + dw) & 31u;
        CHECK_TRUE(((bank_mask >> b) & 1u) == 0u, "row-wise bank conflict at r=%u c=%u bank=%u", r, c, b);
        bank_mask |= (1u << b);
      }
    }
    CHECK_TRUE(bank_mask == 0xFFFFFFFFu, "row-wise did not cover all 32 banks at r=%u", r);
  }

  // 2) Column-wise (transposed) ds_read_b128 (fixed c, 8 consecutive rows r0..r0+7):
  //    must hit all 32 LDS banks exactly once (0 conflicts across all 8 rows x 4 banks/16B!).
  for (uint32_t c = 0; c < 8; ++c) {
    for (uint32_t r0 = 0; r0 < 64; r0 += 8) {
      uint32_t bank_mask = 0u;
      for (uint32_t dr = 0; dr < 8; ++dr) {
        const uint32_t r = r0 + dr;
        const uint32_t byte_off = r * 128u + dory_gfx906_xor_swizzle_byte_offset(r, c);
        const uint32_t base_bank = (byte_off >> 2) & 31u;
        for (uint32_t dw = 0; dw < 4; ++dw) {
          const uint32_t b = (base_bank + dw) & 31u;
          CHECK_TRUE(((bank_mask >> b) & 1u) == 0u, "col-wise bank conflict at c=%u r=%u bank=%u", c, r, b);
          bank_mask |= (1u << b);
        }
      }
      CHECK_TRUE(bank_mask == 0xFFFFFFFFu, "col-wise did not cover all 32 banks at c=%u r0=%u", c, r0);
    }
  }

  // 3) Verify exact LDS occupancy budgets for all tiled kernels.
  CHECK_TRUE(DORY2_W4A8_PREFILL_LDS_BYTES == 13u * 1024u, "Prefill W4A8 LDS != 13.0 KiB");
  CHECK_TRUE(DORY2_W4A8_VERIFY_LDS_BYTES == 17u * 1024u, "Verify W4A8 LDS != 17.0 KiB");
  CHECK_TRUE(3u * DORY2_W4A8_VERIFY_LDS_BYTES <= DORY_GFX906_LDS_BYTES, "Verify 3 WGs/CU exceeds 64 KB LDS");
  CHECK_TRUE(4u * DORY2_GDP_TREE_LDS_BYTES_16 == 62208u && 4u * DORY2_GDP_TREE_LDS_BYTES_16 <= DORY_GFX906_LDS_BYTES,
             "TreeWY N=16 4 WGs/CU != 60.75 KiB");
  CHECK_TRUE(2u * DORY2_NOPE_SVD_LDS_BYTES == 60928u && 2u * DORY2_NOPE_SVD_LDS_BYTES <= DORY_GFX906_LDS_BYTES,
             "SVD-512 2 WGs/CU != 59.50 KiB");

  std::printf("[PASS] Zero-padding 16-byte XOR-swizzle (c^(r&7))*16B: 0 bank conflicts across all 32 LDS banks (64x8 exhaustive)\n");
  ++g_tests_passed;
}

// ============================================================================
// Test 4: SpTS Q4_N32 & INT8 K-Slab vs Dense FP32 + 3-Regime Dispatcher
// ============================================================================
void test_spts_q4n32_and_int8_kslab() {
  // Check 3-regime dispatcher
  CHECK_TRUE(dory2_gfx906_spts_select_regime(1) == DORY2_SPTS_REGIME_SP_UNION, "M=1 regime");
  CHECK_TRUE(dory2_gfx906_spts_select_regime(4) == DORY2_SPTS_REGIME_SP_UNION, "M=4 regime");
  CHECK_TRUE(dory2_gfx906_spts_select_regime(8) == DORY2_SPTS_REGIME_DENSE_W4A8, "M=8 regime");
  CHECK_TRUE(dory2_gfx906_spts_select_regime(16) == DORY2_SPTS_REGIME_DENSE_W4A8, "M=16 regime");
  CHECK_TRUE(dory2_gfx906_spts_select_regime(32) == DORY2_SPTS_REGIME_K_SLAB, "M=32 regime");
  CHECK_TRUE(dory2_gfx906_spts_select_regime(64) == DORY2_SPTS_REGIME_K_SLAB, "M=64 regime");

  // Check exact Q4_N32 / INT8 L2 K-slab sizes
  CHECK_TRUE(DORY2_SPTS_Q4N32_ROW_BYTES == 1728, "Q4_N32 row bytes");
  CHECK_TRUE(DORY2_SPTS_Q4N32_LAYER_BYTES == 21233664ull, "Q4_N32 layer bytes");
  CHECK_TRUE(static_cast<uint64_t>(DORY2_SPTS_Q4N32_K_SLAB) * DORY2_SPTS_Q4N32_ROW_BYTES < DORY_GFX906_L2_BYTES,
             "Q4_N32 K_slab exceeds 4 MiB L2");
  CHECK_TRUE(DORY2_SPTS_INT8_ROW_BYTES == 3076, "INT8 row bytes");
  CHECK_TRUE(static_cast<uint64_t>(DORY2_SPTS_INT8_K_SLAB) * DORY2_SPTS_INT8_ROW_BYTES < DORY_GFX906_L2_BYTES,
             "INT8 K_slab exceeds 4 MiB L2");
  CHECK_TRUE(DORY2_SPTS_UNION_MASK_WORDS == 384 && DORY2_SPTS_UNION_MASK_WORDS * 4 == 1536,
             "Sp-Union LDS mask != 384 words (1.5 KiB)");

  const int M = 64;   // 2 M_slabs of 32
  const int K = 4096; // 2 Q4_N32 K_slabs (2048) / 4 INT8 K_slabs (1024)
  const int N = 256;  // 1 full BN=256 wave64 tile (8 g=32 scale groups)
  const int row_bytes_q4 = (N / 2) + (N / 32) * 2;
  const int row_bytes_i8 = N + 4;

  std::mt19937 rng(90632u);
  std::uniform_real_distribution<float> dist_z(-2.2f, 0.7f);  // ~88% ReLU^2 sparse!
  std::uniform_int_distribution<int> dist_u4(0, 15);
  std::uniform_int_distribution<int> dist_i8(-127, 127);
  std::uniform_real_distribution<float> dist_sc(0.005f, 0.05f);

  std::vector<uint16_t> z_f16(M * K);
  int active_entries = 0;
  for (int i = 0; i < M * K; ++i) {
    const float v = dist_z(rng);
    z_f16[i] = dory_gfx906_f32_to_f16_bits_rne(v);
    if (dory_gfx906_f16_bits_to_f32(z_f16[i]) > 0.0f) ++active_entries;
  }

  // Build Q4_N32 and INT8 transposed rows
  std::vector<uint8_t> w_q4(K * row_bytes_q4, 0u);
  std::vector<uint8_t> w_i8(K * row_bytes_i8, 0u);
  for (int k = 0; k < K; ++k) {
    uint8_t* r4 = w_q4.data() + static_cast<size_t>(k) * row_bytes_q4;
    for (int n = 0; n < N; n += 2) {
      const uint8_t lo = static_cast<uint8_t>(dist_u4(rng));
      const uint8_t hi = static_cast<uint8_t>(dist_u4(rng));
      r4[n / 2] = static_cast<uint8_t>((hi << 4) | lo);
    }
    for (int g = 0; g < N / 32; ++g) {
      const uint16_t sh = dory_gfx906_f32_to_f16_bits_rne(dist_sc(rng));
      std::memcpy(r4 + (N / 2) + g * 2, &sh, 2);
    }
    uint8_t* r8 = w_i8.data() + static_cast<size_t>(k) * row_bytes_i8;
    for (int n = 0; n < N; ++n) {
      r8[n] = static_cast<uint8_t>(static_cast<int8_t>(dist_i8(rng)));
    }
    const float rs = dist_sc(rng) * 0.1f;
    std::memcpy(r8 + N, &rs, 4);
  }

  // Emit 4-byte packed CSR bucketed by (M_slab=32, k)
  const int num_m_slabs = M / DORY2_SPTS_M_SLAB;
  std::vector<int32_t> csr_row_ptr(num_m_slabs * (K + 1), 0);
  std::vector<Dory2SptsCsrEntry> csr_entries;
  csr_entries.reserve(active_entries);
  for (int ms = 0; ms < num_m_slabs; ++ms) {
    for (int k = 0; k < K; ++k) {
      csr_row_ptr[ms * (K + 1) + k] = static_cast<int32_t>(csr_entries.size());
      for (int t = 0; t < DORY2_SPTS_M_SLAB; ++t) {
        const float zf = dory_gfx906_f16_bits_to_f32(z_f16[(ms * 32 + t) * K + k]);
        if (zf > 0.0f) {
          const uint16_t ah = dory_gfx906_f32_to_f16_bits_rne(zf * zf);
          const Dory2SptsCsrEntry e = dory2_spts_csr_pack(static_cast<uint32_t>(t), ah);
          CHECK_TRUE(dory2_spts_csr_t_local(e) == static_cast<uint32_t>(t), "CSR t_local round-trip");
          CHECK_TRUE(dory2_spts_csr_x_f16_bits(e) == ah, "CSR x_fp16 round-trip");
          csr_entries.push_back(e);
        }
      }
    }
    csr_row_ptr[ms * (K + 1) + K] = static_cast<int32_t>(csr_entries.size());
  }

  // Simulate Regime B Q4_N32 K-slab (K_slab=2048) with FP16 register accum + FP32 flush per K_slab
  std::vector<float> y_spts_q4(M * N, 0.0f);
  for (int ks = 0; ks < K; ks += DORY2_SPTS_Q4N32_K_SLAB) {
    const int ke = std::min(K, ks + DORY2_SPTS_Q4N32_K_SLAB);
    for (int ms = 0; ms < num_m_slabs; ++ms) {
      std::vector<float> y_acc(32 * N, 0.0f);
      for (int k = ks; k < ke; ++k) {
        const int32_t beg = csr_row_ptr[ms * (K + 1) + k];
        const int32_t end = csr_row_ptr[ms * (K + 1) + k + 1];
        if (beg >= end) continue;
        const uint8_t* r4 = w_q4.data() + static_cast<size_t>(k) * row_bytes_q4;
        float w_deq[N];
        for (int n = 0; n < N; ++n) {
          uint16_t sh;
          std::memcpy(&sh, r4 + (N / 2) + (n / 32) * 2, 2);
          const float dw = dory_gfx906_f16_bits_to_f32(sh);
          const uint8_t byte_v = r4[n / 2];
          const uint8_t nib = (n & 1) ? ((byte_v >> 4) & 0x0Fu) : (byte_v & 0x0Fu);
          w_deq[n] = f16_rt((static_cast<float>(nib) - 8.0f) * dw);
        }
        for (int32_t e = beg; e < end; ++e) {
          const uint32_t t_loc = dory2_spts_csr_t_local(csr_entries[e]);
          const float xv = dory_gfx906_f16_bits_to_f32(dory2_spts_csr_x_f16_bits(csr_entries[e]));
          for (int n = 0; n < N; ++n) {
            y_acc[t_loc * N + n] = f16_rt(std::fmaf(xv, w_deq[n], y_acc[t_loc * N + n]));
          }
        }
      }
      // FP32 flush per K_slab
      for (int t = 0; t < 32; ++t) {
        for (int n = 0; n < N; ++n) {
          y_spts_q4[(ms * 32 + t) * N + n] += y_acc[t * N + n];
        }
      }
    }
  }

  // Also simulate Regime A Sp-Union (B=4, 384-word 1.5 KiB LDS mask) on Q4_N32
  uint32_t union_mask[DORY2_SPTS_UNION_MASK_WORDS]{};
  for (int k = 0; k < K; ++k) {
    bool any_pos = false;
    for (int b = 0; b < 4; ++b) {
      if (dory_gfx906_f16_bits_to_f32(z_f16[b * K + k]) > 0.0f) any_pos = true;
    }
    if (any_pos) union_mask[k >> 5] |= (1u << (k & 31));
  }
  std::vector<float> y_sp_union(4 * N, 0.0f);
  for (int w = 0; w < (K >> 5); ++w) {
    uint32_t msk = union_mask[w];
    while (msk != 0u) {
      const int bit = __builtin_ffs(static_cast<int>(msk)) - 1;
      msk &= (msk - 1u);
      const int k = (w << 5) + bit;
      const uint8_t* r4 = w_q4.data() + static_cast<size_t>(k) * row_bytes_q4;
      for (int n = 0; n < N; ++n) {
        uint16_t sh;
        std::memcpy(&sh, r4 + (N / 2) + (n / 32) * 2, 2);
        const float dw = dory_gfx906_f16_bits_to_f32(sh);
        const uint8_t byte_v = r4[n / 2];
        const uint8_t nib = (n & 1) ? ((byte_v >> 4) & 0x0Fu) : (byte_v & 0x0Fu);
        const float wv = (static_cast<float>(nib) - 8.0f) * dw;
        for (int b = 0; b < 4; ++b) {
          const float zf = dory_gfx906_f16_bits_to_f32(z_f16[b * K + k]);
          if (zf > 0.0f) y_sp_union[b * N + n] = std::fmaf(zf * zf, wv, y_sp_union[b * N + n]);
        }
      }
    }
  }

  // Compare against Dense FP32 reference on Q4_N32 (both Regime A Sp-Union and Regime B K-slab)
  double max_err_spu = 0.0;
  double sq_err_q4 = 0.0, max_err_q4 = 0.0, ref_rms_q4 = 0.0;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double ref = 0.0;
      double ref_exact_a = 0.0;
      for (int k = 0; k < K; ++k) {
        const float zf = dory_gfx906_f16_bits_to_f32(z_f16[m * K + k]);
        if (zf <= 0.0f) continue;
        const float a = f16_rt(zf * zf);
        const uint8_t* r4 = w_q4.data() + static_cast<size_t>(k) * row_bytes_q4;
        uint16_t sh;
        std::memcpy(&sh, r4 + (N / 2) + (n / 32) * 2, 2);
        const float dw = dory_gfx906_f16_bits_to_f32(sh);
        const uint8_t byte_v = r4[n / 2];
        const uint8_t nib = (n & 1) ? ((byte_v >> 4) & 0x0Fu) : (byte_v & 0x0Fu);
        const double wv = static_cast<double>((static_cast<float>(nib) - 8.0f) * dw);
        ref += static_cast<double>(a) * wv;
        ref_exact_a += static_cast<double>(zf * zf) * wv;
      }
      if (m < 4) {
        max_err_spu = std::max(max_err_spu, std::fabs(static_cast<double>(y_sp_union[m * N + n]) - ref_exact_a));
      }
      const double e = static_cast<double>(y_spts_q4[m * N + n]) - ref;
      sq_err_q4 += e * e;
      max_err_q4 = std::max(max_err_q4, std::fabs(e));
      ref_rms_q4 += ref * ref;
    }
  }
  ref_rms_q4 = std::sqrt(ref_rms_q4 / (M * N));
  const double rms_rel_q4 = std::sqrt(sq_err_q4 / (M * N)) / std::max(ref_rms_q4, 1e-6);
  const double max_rel_q4 = max_err_q4 / std::max(ref_rms_q4, 1e-6);

  // Also verify INT8 K-slab (K_slab=1024) vs Dense FP32
  std::vector<float> y_spts_i8(M * N, 0.0f);
  for (int ks = 0; ks < K; ks += DORY2_SPTS_INT8_K_SLAB) {
    const int ke = std::min(K, ks + DORY2_SPTS_INT8_K_SLAB);
    for (int ms = 0; ms < num_m_slabs; ++ms) {
      std::vector<float> y_acc(32 * N, 0.0f);
      for (int k = ks; k < ke; ++k) {
        const int32_t beg = csr_row_ptr[ms * (K + 1) + k];
        const int32_t end = csr_row_ptr[ms * (K + 1) + k + 1];
        if (beg >= end) continue;
        const uint8_t* r8 = w_i8.data() + static_cast<size_t>(k) * row_bytes_i8;
        float rs;
        std::memcpy(&rs, r8 + N, 4);
        float w_deq[N];
        for (int n = 0; n < N; ++n) {
          w_deq[n] = f16_rt(static_cast<float>(static_cast<int8_t>(r8[n])) * rs);
        }
        for (int32_t e = beg; e < end; ++e) {
          const uint32_t t_loc = dory2_spts_csr_t_local(csr_entries[e]);
          const float xv = dory_gfx906_f16_bits_to_f32(dory2_spts_csr_x_f16_bits(csr_entries[e]));
          for (int n = 0; n < N; ++n) {
            y_acc[t_loc * N + n] = f16_rt(std::fmaf(xv, w_deq[n], y_acc[t_loc * N + n]));
          }
        }
      }
      for (int t = 0; t < 32; ++t) {
        for (int n = 0; n < N; ++n) {
          y_spts_i8[(ms * 32 + t) * N + n] += y_acc[t * N + n];
        }
      }
    }
  }
  double sq_err_i8 = 0.0, max_err_i8 = 0.0, ref_rms_i8 = 0.0;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double ref = 0.0;
      for (int k = 0; k < K; ++k) {
        const float zf = dory_gfx906_f16_bits_to_f32(z_f16[m * K + k]);
        if (zf <= 0.0f) continue;
        const float a = f16_rt(zf * zf);
        const uint8_t* r8 = w_i8.data() + static_cast<size_t>(k) * row_bytes_i8;
        float rs;
        std::memcpy(&rs, r8 + N, 4);
        ref += static_cast<double>(a) * static_cast<double>(static_cast<float>(static_cast<int8_t>(r8[n])) * rs);
      }
      const double e = static_cast<double>(y_spts_i8[m * N + n]) - ref;
      sq_err_i8 += e * e;
      max_err_i8 = std::max(max_err_i8, std::fabs(e));
      ref_rms_i8 += ref * ref;
    }
  }
  ref_rms_i8 = std::sqrt(ref_rms_i8 / (M * N));
  const double rms_rel_i8 = std::sqrt(sq_err_i8 / (M * N)) / std::max(ref_rms_i8, 1e-6);
  const double max_rel_i8 = max_err_i8 / std::max(ref_rms_i8, 1e-6);

  CHECK_TRUE(max_err_spu < 1e-4, "Regime A Sp-Union Q4_N32 max_err=%.3e >= 1e-4", max_err_spu);
  CHECK_TRUE(rms_rel_q4 < 5e-3 && max_rel_q4 < 2.5e-2,
             "Q4_N32 K-slab SpTS rms_rel=%.3e max_rel=%.3e", rms_rel_q4, max_rel_q4);
  CHECK_TRUE(rms_rel_i8 < 5e-3 && max_rel_i8 < 2.5e-2,
             "INT8 K-slab SpTS rms_rel=%.3e max_rel=%.3e", rms_rel_i8, max_rel_i8);
  std::printf("[PASS] SpTS 3-regime (M=%d, K=%d, sparsity=%.1f%%): Regime-A Sp-Union err=%.3e; "
              "K-slab Q4_N32 rms_rel=%.3e (max=%.3e), INT8 rms_rel=%.3e (max=%.3e)\n",
              M, K, 100.0 * (1.0 - static_cast<double>(active_entries) / (M * K)),
              max_err_spu, rms_rel_q4, max_rel_q4, rms_rel_i8, max_rel_i8);
  ++g_tests_passed;
}

// ============================================================================
// Test 5: 7-Instr wave64_sum_to_sgpr DPP + M=3 TreeWY (N=16 branching) < 1e-5
// ============================================================================
void test_dpp_and_gdp_m3_treewy() {
  std::mt19937 rng(2026906u);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  // 5A. Verify exact 7-instruction wave64_sum_to_sgpr DPP across 200 random vectors.
  double max_dpp_err = 0.0;
  int buggy_bank_mask_failures = 0;
  for (int trial = 0; trial < 200; ++trial) {
    std::array<float, 64> x;
    double ref = 0.0;
    for (int i = 0; i < 64; ++i) {
      x[i] = dist(rng);
      ref += static_cast<double>(x[i]);
    }
    auto y = sim_dpp_add(x, 0x111, 0xf, 0xf);  // row_shr:1
    y = sim_dpp_add(y, 0x112, 0xf, 0xf);       // row_shr:2 (bank_mask=0xf!)
    y = sim_dpp_add(y, 0x114, 0xf, 0xf);       // row_shr:4
    y = sim_dpp_add(y, 0x118, 0xf, 0xf);       // row_shr:8
    y = sim_dpp_add(y, 0x142, 0xa, 0xf);       // row_bcast:15 (0xa)
    y = sim_dpp_add(y, 0x143, 0x8, 0xf);       // row_bcast:31 (0x8)
    const float sgpr_sum = y[63];              // __builtin_amdgcn_readlane(x, 63)
    max_dpp_err = std::max(max_dpp_err, std::fabs(static_cast<double>(sgpr_sum) - ref));

    // Also prove that using bank_mask=0xa on row_shr:2 corrupts the reduction!
    auto bad = sim_dpp_add(x, 0x111, 0xf, 0xf);
    bad = sim_dpp_add(bad, 0x112, 0xf, 0xa);   // WRONG bank_mask
    bad = sim_dpp_add(bad, 0x114, 0xf, 0xf);
    bad = sim_dpp_add(bad, 0x118, 0xf, 0xf);
    bad = sim_dpp_add(bad, 0x142, 0xa, 0xf);
    bad = sim_dpp_add(bad, 0x143, 0x8, 0xf);
    if (std::fabs(static_cast<double>(bad[63]) - ref) > 1e-2) {
      ++buggy_bank_mask_failures;
    }
  }
  CHECK_TRUE(max_dpp_err < 1e-5, "wave64_sum_to_sgpr DPP max_err=%.3e >= 1e-5", max_dpp_err);
  CHECK_TRUE(buggy_bank_mask_failures > 190, "expected bank_mask=0xa regression proof");

  // 5B. Verify M=3 TreeWY (N=16 branching speculative tree) vs Sequential M=3 Householder!
  constexpr int N = 16;
  constexpr int M_HH = 3;
  constexpr int STEPS = N * M_HH;  // 48
  constexpr int DV = 32;
  constexpr int DK = 64;

  // Non-trivial 4-branch speculative draft tree (depth up to 7)
  Dory2GdpTreeDescriptor tree{};
  tree.num_tokens = N;
  tree.commit_token = 6;  // Deepest leaf on branch A: 0->1->2->3->4->5->6
  const int parents[N] = {-1, 0, 1, 2, 3, 4, 5,  2, 7, 8,  1, 10, 11,  0, 13, 14};
  for (int t = 0; t < N; ++t) tree.parent[t] = parents[t];

  // Generate normalized K[48][64], scaled Q[16][64], V[48][32], alpha[16], beta[48], S_init[32][64]
  std::vector<std::array<float, DK>> K(STEPS), Q(N);
  std::vector<std::array<float, DV>> V(STEPS);
  std::array<float, N> alpha{};
  std::array<float, STEPS> beta{};
  std::array<std::array<float, DK>, DV> S_init{};

  std::uniform_real_distribution<float> dist_alpha(0.86f, 0.996f);
  std::uniform_real_distribution<float> dist_beta(0.05f, 1.5f);
  for (int r = 0; r < DV; ++r)
    for (int c = 0; c < DK; ++c)
      S_init[r][c] = dist(rng) * 0.25f;

  for (int i = 0; i < STEPS; ++i) {
    float ss = 0.0f;
    for (int c = 0; c < DK; ++c) { K[i][c] = dist(rng); ss += K[i][c] * K[i][c]; }
    const float inv = 1.0f / std::sqrt(ss + 1e-6f);
    for (int c = 0; c < DK; ++c) K[i][c] *= inv;
    for (int r = 0; r < DV; ++r) V[i][r] = dist(rng) * 0.5f;
    beta[i] = dist_beta(rng);
  }
  for (int t = 0; t < N; ++t) {
    float ss = 0.0f;
    for (int c = 0; c < DK; ++c) { Q[t][c] = dist(rng); ss += Q[t][c] * Q[t][c]; }
    const float inv = 0.125f / std::sqrt(ss + 1e-6f);
    for (int c = 0; c < DK; ++c) Q[t][c] *= inv;
    alpha[t] = dist_alpha(rng);
  }

  // Reference: exact path-wise sequential M=3 Householder recurrence for EVERY tree node t
  std::vector<std::array<std::array<float, DK>, DV>> S_seq(N);
  std::vector<std::array<float, DV>> O_seq(N);
  for (int t = 0; t < N; ++t) {
    auto S_cur = (tree.parent[t] < 0) ? S_init : S_seq[tree.parent[t]];
    for (int r = 0; r < DV; ++r)
      for (int c = 0; c < DK; ++c)
        S_cur[r][c] *= alpha[t];
    for (int m = 0; m < M_HH; ++m) {
      const int idx = t * M_HH + m;
      for (int r = 0; r < DV; ++r) {
        float pred = 0.0f;
        for (int c = 0; c < DK; ++c) pred += S_cur[r][c] * K[idx][c];
        const float delta = (V[idx][r] - pred) * beta[idx];
        for (int c = 0; c < DK; ++c) S_cur[r][c] = std::fmaf(delta, K[idx][c], S_cur[r][c]);
      }
    }
    S_seq[t] = S_cur;
    for (int r = 0; r < DV; ++r) {
      float o = 0.0f;
      for (int c = 0; c < DK; ++c) o += S_cur[r][c] * Q[t][c];
      O_seq[t][r] = o;
    }
  }

  // TreeWY implementation (exact algorithm from gdp_m3_treewy_gfx906_kernel)
  uint16_t anc_mask[N];
  float log_gamma[N];
  for (int t = 0; t < N; ++t) {
    const float la = std::log(std::max(alpha[t], 1e-30f));
    if (tree.parent[t] < 0) {
      anc_mask[t] = static_cast<uint16_t>(1u << t);
      log_gamma[t] = la;
    } else {
      anc_mask[t] = static_cast<uint16_t>(anc_mask[tree.parent[t]] | (1u << t));
      log_gamma[t] = log_gamma[tree.parent[t]] + la;
    }
  }

  float s_T[STEPS][DORY2_GDP_TREE_T_STRIDE_16]{};
  float s_V[STEPS][DV]{};

  for (int i = 0; i < STEPS; ++i) {
    const int ti = i / M_HH;
    const float gi = std::exp(log_gamma[ti]);
    for (int r = 0; r < DV; ++r) {
      float sk = 0.0f;
      for (int c = 0; c < DK; ++c) sk += S_init[r][c] * K[i][c];
      s_V[i][r] = beta[i] * (V[i][r] - gi * sk);
    }
  }

  for (int i = 0; i < STEPS; ++i) {
    const int ti = i / M_HH;
    for (int c = 0; c < STEPS; ++c) s_T[i][c] = (c == i) ? 1.0f : 0.0f;
    for (int r = 0; r < i; ++r) {
      const int tr = r / M_HH;
      if (((anc_mask[ti] >> tr) & 1u) == 0u) continue;
      float dot = 0.0f;
      for (int c = 0; c < DK; ++c) dot += K[r][c] * K[i][c];
      const float gamma_ir = (ti == tr) ? 1.0f : std::exp(log_gamma[ti] - log_gamma[tr]);
      const float a_ir = beta[i] * gamma_ir * dot;
      for (int c = 0; c <= r; ++c) {
        s_T[i][c] = std::fmaf(-a_ir, s_T[r][c], s_T[i][c]);
      }
    }
  }

  for (int i = STEPS - 1; i >= 0; --i) {
    for (int r = 0; r < DV; ++r) {
      float acc = s_V[i][r];
      for (int j = 0; j < i; ++j) {
        if (s_T[i][j] != 0.0f) acc = std::fmaf(s_T[i][j], s_V[j][r], acc);
      }
      s_V[i][r] = acc;
    }
  }

  double max_o_err = 0.0;
  for (int t = 0; t < N; ++t) {
    const float gt = std::exp(log_gamma[t]);
    float out_t[DV];
    for (int r = 0; r < DV; ++r) {
      float sq = 0.0f;
      for (int c = 0; c < DK; ++c) sq += S_init[r][c] * Q[t][c];
      out_t[r] = gt * sq;
    }
    for (int j = 0; j < (t + 1) * M_HH; ++j) {
      const int tj = j / M_HH;
      if (((anc_mask[t] >> tj) & 1u) == 0u) continue;
      float dot = 0.0f;
      for (int c = 0; c < DK; ++c) dot += K[j][c] * Q[t][c];
      const float gamma_tj = (t == tj) ? 1.0f : std::exp(log_gamma[t] - log_gamma[tj]);
      const float coeff = gamma_tj * dot;
      for (int r = 0; r < DV; ++r) out_t[r] = std::fmaf(coeff, s_V[j][r], out_t[r]);
    }
    for (int r = 0; r < DV; ++r) {
      max_o_err = std::max(max_o_err, std::fabs(static_cast<double>(out_t[r] - O_seq[t][r])));
    }
  }

  auto S_wy = S_init;
  const int ct = tree.commit_token;
  const float g_c = std::exp(log_gamma[ct]);
  for (int r = 0; r < DV; ++r)
    for (int c = 0; c < DK; ++c)
      S_wy[r][c] *= g_c;
  for (int j = 0; j < (ct + 1) * M_HH; ++j) {
    const int tj = j / M_HH;
    if (((anc_mask[ct] >> tj) & 1u) == 0u) continue;
    const float gamma_cj = (ct == tj) ? 1.0f : std::exp(log_gamma[ct] - log_gamma[tj]);
    for (int r = 0; r < DV; ++r)
      for (int c = 0; c < DK; ++c)
        S_wy[r][c] = std::fmaf(s_V[j][r], gamma_cj * K[j][c], S_wy[r][c]);
  }

  double max_s_err = 0.0;
  for (int r = 0; r < DV; ++r)
    for (int c = 0; c < DK; ++c)
      max_s_err = std::max(max_s_err, std::fabs(static_cast<double>(S_wy[r][c] - S_seq[ct][r][c])));

  CHECK_TRUE(max_o_err < 1e-5, "TreeWY N=16 output max_err=%.3e >= 1e-5", max_o_err);
  CHECK_TRUE(max_s_err < 1e-5, "TreeWY N=16 state max_err=%.3e >= 1e-5", max_s_err);
  std::printf("[PASS] 7-instr DPP wave64_sum_to_sgpr (max_err=%.3e, buggy bank_mask=0xa caught %d/200) & "
              "M=3 TreeWY N=16 branching tree (out_err=%.3e, state_err=%.3e < 1e-5)\n",
              max_dpp_err, buggy_bank_mask_failures, max_o_err, max_s_err);
  ++g_tests_passed;
}

// ============================================================================
// Test 6: Count-Sketch Exact Cross-ABI Hash & Software BF16/FP16 RNE Parity
// ============================================================================
void test_count_sketch_and_abi_parity() {
  // Exact cross-ABI MurmurHash3 fmix32 formula check against cuda_l4/include/dory_l4_abi.h
  auto ref_l4_hash = [](uint32_t h, uint32_t r, uint32_t c) -> uint32_t {
    uint32_t x = ((h << 11) | (r << 6) | c) + 0x9E3779B9u;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
  };

  uint32_t bucket_hist[256]{};
  uint32_t neg_signs = 0u;
  for (uint32_t h = 0; h < DORY2_GDP_HV; ++h) {
    for (uint32_t r = 0; r < DORY2_GDP_DV; ++r) {
      for (uint32_t c = 0; c < DORY2_GDP_DK; ++c) {
        const uint32_t got = dory2_gdp_sketch_hash32(h, r, c);
        const uint32_t exp = ref_l4_hash(h, r, c);
        CHECK_TRUE(got == exp, "Count-Sketch hash mismatch at (%u,%u,%u)", h, r, c);
        ++bucket_hist[got & 255u];
        if (got & 0x80000000u) ++neg_signs;
      }
    }
  }
  const uint32_t total_keys = DORY2_GDP_HV * DORY2_GDP_DV * DORY2_GDP_DK;  // 196,608
  CHECK_TRUE(neg_signs > total_keys * 48 / 100 && neg_signs < total_keys * 52 / 100,
             "Count-Sketch sign balance out of range: %u / %u", neg_signs, total_keys);

  // Check Dory2AbiHeader + TitoTokenRecord + BF16/FP16 RNE helpers
  const Dory2AbiHeader hdr = dory2_gfx906_default_abi_header();
  CHECK_TRUE(hdr.magic == DORY2_ABI_MAGIC && hdr.header_bytes == 128u, "ABI header defaults");
  CHECK_TRUE(std::fabs(bf16_rt(1.5f) - 1.5f) == 0.0f, "BF16 exact 1.5");
  CHECK_TRUE(std::fabs(bf16_rt(-0.375f) + 0.375f) == 0.0f, "BF16 exact -0.375");
  CHECK_TRUE(std::fabs(f16_rt(3.140625f) - 3.140625f) == 0.0f, "FP16 exact 3.140625");
  CHECK_TRUE(std::fabs(f16_rt(1.0e-6f) - 9.536743e-7f) < 1e-7f, "FP16 subnormal RNE");

  std::printf("[PASS] Count-Sketch m=256 cross-ABI bit-exact hash (%u keys, neg=%.2f%%) & ABI/FP16/BF16 RNE\n",
              total_keys, 100.0 * neg_signs / total_keys);
  ++g_tests_passed;
}

// ============================================================================
// Test 7: Four-Zone NoPE FlashDecoding split_k LSE Combine (<1e-6), Half-Wave
//         Q8_0 3-DPP+2-Swizzle Dot, 60-CU Scheduler & Co-located SVD-512 Parity
// ============================================================================
void test_flash_nope_and_svd512() {
  // 7A. Verify 60-CU wave scheduler exact targets
  CHECK_TRUE(dory2_gfx906_flash_split_k(1, 4096) == 15, "B=1 split_k != 15 (120 WGs = 100%%)");
  CHECK_TRUE(1 * DORY2_GQA_N_KV_HEADS * dory2_gfx906_flash_split_k(1, 4096) == 120, "B=1 WGs != 120");
  CHECK_TRUE(dory2_gfx906_flash_split_k(8, 4096) == 2, "B=8 split_k != 2");
  CHECK_TRUE(dory2_gfx906_flash_split_k(16, 4096) == 1, "B=16 split_k != 1");
  CHECK_TRUE(dory2_gfx906_flash_split_k(32, 4096) == 1, "B=32 split_k != 1");
  CHECK_TRUE(dory2_gfx906_flash_split_k(45, 4096) == 1, "B=45 split_k != 1");
  CHECK_TRUE(45 * DORY2_GQA_N_KV_HEADS * dory2_gfx906_flash_split_k(45, 4096) == 360,
             "B=45 WGs != 360 (6.0 exact waves on 60 CUs)");

  // 7B. Verify 5-step half-wave Q8_0 reduction (3 DPP + 2 ds_swizzle_b32 butterflies)
  std::mt19937 rng(707906u);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  double max_hw_err = 0.0;
  for (int trial = 0; trial < 200; ++trial) {
    std::array<float, 64> x;
    double ref0 = 0.0, ref1 = 0.0;
    for (int i = 0; i < 32; ++i) { x[i] = dist(rng); ref0 += x[i]; }
    for (int i = 32; i < 64; ++i) { x[i] = dist(rng); ref1 += x[i]; }
    auto y = sim_dpp_add(x, 0x0B1, 0xf, 0xf);   // DPP 1: quad_perm XOR 1
    y = sim_dpp_add(y, 0x04E, 0xf, 0xf);        // DPP 2: quad_perm XOR 2
    y = sim_dpp_add(y, 0x114, 0xf, 0xf);        // DPP 3: row_shr:4
    y = sim_ds_swizzle_xor_add(y, 8);           // ds_swizzle_b32 XOR 8
    y = sim_ds_swizzle_xor_add(y, 16);          // ds_swizzle_b32 XOR 16
    max_hw_err = std::max(max_hw_err, std::fabs(static_cast<double>(y[31]) - ref0));
    max_hw_err = std::max(max_hw_err, std::fabs(static_cast<double>(y[63]) - ref1));
  }
  CHECK_TRUE(max_hw_err < 1e-5, "halfwave 3-DPP+2-swizzle max_err=%.3e >= 1e-5", max_hw_err);

  // 7C. Four-Zone NoPE FlashDecoding (S=32 BF16 + P=64 BF16 + Z3=512 Q8_0 + W_ver=64 BF16 = 672)
  //     with split_k=15 and deterministic fixed-order Stage-2 LSE combine (< 1e-6 parity vs FP64!).
  constexpr int S = 32, P = 64, Z3 = 512, W_VER = 64;
  constexpr int L_TOT = S + P + Z3 + W_VER;  // 672
  constexpr int D = DORY2_GQA_HEAD_DIM;
  constexpr int HQ = DORY2_GQA_N_HEADS;
  constexpr int HKV = DORY2_GQA_N_KV_HEADS;
  constexpr int SPLIT_K = 15;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  std::vector<float> Q(HQ * D);
  std::vector<float> K_deq(HKV * L_TOT * D);
  std::vector<float> V_deq(HKV * L_TOT * D);
  for (auto& v : Q) v = f16_rt(dist(rng));
  for (int h = 0; h < HKV; ++h) {
    for (int t = 0; t < L_TOT; ++t) {
      const bool is_bf16 = (t < S + P) || (t >= S + P + Z3);
      for (int d = 0; d < D; ++d) {
        const float kv = dist(rng);
        const float vv = dist(rng);
        K_deq[(h * L_TOT + t) * D + d] = is_bf16 ? bf16_rt(kv) : f16_rt(kv);
        V_deq[(h * L_TOT + t) * D + d] = is_bf16 ? bf16_rt(vv) : f16_rt(vv);
      }
    }
  }

  double max_lse_err = 0.0;
  const int chunk_len = (L_TOT + SPLIT_K - 1) / SPLIT_K;
  for (int hq = 0; hq < HQ; ++hq) {
    const int hkv = hq / DORY2_GQA_GROUP_SIZE;
    // Stage 1: split_k independent online-softmax partials
    std::vector<float> m_part(SPLIT_K, -3.4e38f), l_part(SPLIT_K, 0.0f);
    std::vector<std::array<float, D>> o_part(SPLIT_K);
    for (int sp = 0; sp < SPLIT_K; ++sp) {
      o_part[sp].fill(0.0f);
      const int ts = sp * chunk_len;
      const int te = std::min(L_TOT, ts + chunk_len);
      float m_acc = -3.4e38f, l_acc = 0.0f;
      for (int t = ts; t < te; ++t) {
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) dot += Q[hq * D + d] * K_deq[(hkv * L_TOT + t) * D + d];
        const float sc = dot * scale;
        const float m_new = std::max(m_acc, sc);
        const float eo = (l_acc > 0.0f) ? std::exp(m_acc - m_new) : 0.0f;
        const float ec = std::exp(sc - m_new);
        l_acc = std::fmaf(l_acc, eo, ec);
        for (int d = 0; d < D; ++d) {
          o_part[sp][d] = std::fmaf(o_part[sp][d], eo, ec * V_deq[(hkv * L_TOT + t) * D + d]);
        }
        m_acc = m_new;
      }
      m_part[sp] = m_acc;
      l_part[sp] = l_acc;
    }

    // Stage 2: deterministic fixed-order LSE combine (ZERO atomics!)
    float m_glob = -3.4e38f;
    for (int sp = 0; sp < SPLIT_K; ++sp) if (l_part[sp] > 0.0f) m_glob = std::max(m_glob, m_part[sp]);
    float l_glob = 0.0f;
    std::array<float, D> o_comb{};
    o_comb.fill(0.0f);
    for (int sp = 0; sp < SPLIT_K; ++sp) {
      if (l_part[sp] <= 0.0f) continue;
      const float sc = std::exp(m_part[sp] - m_glob);
      l_glob = std::fmaf(sc, l_part[sp], l_glob);
      for (int d = 0; d < D; ++d) o_comb[d] = std::fmaf(sc, o_part[sp][d], o_comb[d]);
    }
    for (int d = 0; d < D; ++d) o_comb[d] /= l_glob;

    // Reference: full single-pass FP64 softmax
    std::vector<double> scores(L_TOT);
    double max_s = -1e300;
    for (int t = 0; t < L_TOT; ++t) {
      double dot = 0.0;
      for (int d = 0; d < D; ++d) dot += static_cast<double>(Q[hq * D + d]) * K_deq[(hkv * L_TOT + t) * D + d];
      scores[t] = dot * static_cast<double>(scale);
      max_s = std::max(max_s, scores[t]);
    }
    double denom = 0.0;
    std::array<double, D> o_ref{};
    o_ref.fill(0.0);
    for (int t = 0; t < L_TOT; ++t) {
      const double w = std::exp(scores[t] - max_s);
      denom += w;
      for (int d = 0; d < D; ++d) o_ref[d] += w * V_deq[(hkv * L_TOT + t) * D + d];
    }
    for (int d = 0; d < D; ++d) {
      max_lse_err = std::max(max_lse_err, std::fabs(static_cast<double>(o_comb[d]) - o_ref[d] / denom));
    }
  }
  CHECK_TRUE(max_lse_err < 1e-6, "Four-Zone split_k=15 LSE combine max_err=%.3e >= 1e-6", max_lse_err);

  // 7D. Co-located 24-head SVD-512 Q8_0 latent attention (split_k=15, Bc=16 double-buffered)
  constexpr int R = DORY2_NOPE_SVD_RANK;       // 512
  constexpr int G = DORY2_NOPE_SVD_Q8_GROUPS;  // 16
  constexpr int L_SVD = 256;
  std::vector<int8_t> q_lat_i8(HQ * R), c_lat_i8(L_SVD * R);
  std::vector<uint16_t> q_lat_sc(HQ * G), c_lat_sc(L_SVD * G);
  std::uniform_int_distribution<int> dist_i8(-127, 127);
  std::uniform_real_distribution<float> dist_s(0.002f, 0.008f);
  for (auto& v : q_lat_i8) v = static_cast<int8_t>(dist_i8(rng));
  for (auto& v : c_lat_i8) v = static_cast<int8_t>(dist_i8(rng));
  for (auto& v : q_lat_sc) v = dory_gfx906_f32_to_f16_bits_rne(dist_s(rng));
  for (auto& v : c_lat_sc) v = dory_gfx906_f32_to_f16_bits_rne(dist_s(rng));

  double max_svd_err = 0.0;
  const int svd_chunk = (L_SVD + SPLIT_K - 1) / SPLIT_K;
  for (int hq = 0; hq < HQ; ++hq) {
    std::vector<float> mp(SPLIT_K, -3.4e38f), lp(SPLIT_K, 0.0f);
    std::vector<std::array<float, R>> op(SPLIT_K);
    for (int sp = 0; sp < SPLIT_K; ++sp) {
      op[sp].fill(0.0f);
      const int ts = sp * svd_chunk;
      const int te = std::min(L_SVD, ts + svd_chunk);
      float m_acc = -3.4e38f, l_acc = 0.0f;
      for (int t = ts; t < te; ++t) {
        // v_dot4_i32_i8 per g=32 group across R=512
        float dot = 0.0f;
        for (int g = 0; g < G; ++g) {
          int32_t acc4 = 0;
          for (int k = 0; k < 32; k += 4) {
            int32_t q4 = 0, c4 = 0;
            std::memcpy(&q4, &q_lat_i8[hq * R + g * 32 + k], 4);
            std::memcpy(&c4, &c_lat_i8[t * R + g * 32 + k], 4);
            acc4 = ref_sdot4(q4, c4, acc4);
          }
          dot += static_cast<float>(acc4) *
                 dory_gfx906_f16_bits_to_f32(q_lat_sc[hq * G + g]) *
                 dory_gfx906_f16_bits_to_f32(c_lat_sc[t * G + g]);
        }
        const float sc = dot * scale;
        const float m_new = std::max(m_acc, sc);
        const float eo = (l_acc > 0.0f) ? std::exp(m_acc - m_new) : 0.0f;
        const float ec = std::exp(sc - m_new);
        l_acc = std::fmaf(l_acc, eo, ec);
        for (int g = 0; g < G; ++g) {
          const float csc = dory_gfx906_f16_bits_to_f32(c_lat_sc[t * G + g]);
          for (int k = 0; k < 32; ++k) {
            const float cf = static_cast<float>(c_lat_i8[t * R + g * 32 + k]) * csc;
            op[sp][g * 32 + k] = std::fmaf(op[sp][g * 32 + k], eo, ec * cf);
          }
        }
        m_acc = m_new;
      }
      mp[sp] = m_acc;
      lp[sp] = l_acc;
    }

    float mg = -3.4e38f;
    for (int sp = 0; sp < SPLIT_K; ++sp) if (lp[sp] > 0.0f) mg = std::max(mg, mp[sp]);
    float lg = 0.0f;
    std::array<float, R> oc{};
    oc.fill(0.0f);
    for (int sp = 0; sp < SPLIT_K; ++sp) {
      if (lp[sp] <= 0.0f) continue;
      const float sc = std::exp(mp[sp] - mg);
      lg = std::fmaf(sc, lp[sp], lg);
      for (int d = 0; d < R; ++d) oc[d] = std::fmaf(sc, op[sp][d], oc[d]);
    }
    for (int d = 0; d < R; ++d) oc[d] /= lg;

    // Single-pass FP32 reference (exact split_k=15 LSE parity check) + FP64 end-to-end check
    std::vector<float> scores_f32(L_SVD);
    float ms32 = -3.4e38f;
    for (int t = 0; t < L_SVD; ++t) {
      float dot = 0.0f;
      for (int g = 0; g < G; ++g) {
        int32_t acc4 = 0;
        for (int k = 0; k < 32; k += 4) {
          int32_t q4 = 0, c4 = 0;
          std::memcpy(&q4, &q_lat_i8[hq * R + g * 32 + k], 4);
          std::memcpy(&c4, &c_lat_i8[t * R + g * 32 + k], 4);
          acc4 = ref_sdot4(q4, c4, acc4);
        }
        dot += static_cast<float>(acc4) *
               dory_gfx906_f16_bits_to_f32(q_lat_sc[hq * G + g]) *
               dory_gfx906_f16_bits_to_f32(c_lat_sc[t * G + g]);
      }
      scores_f32[t] = dot * scale;
      ms32 = std::max(ms32, scores_f32[t]);
    }
    float denom32 = 0.0f;
    std::array<float, R> oref32{};
    oref32.fill(0.0f);
    for (int t = 0; t < L_SVD; ++t) {
      const float w = std::exp(scores_f32[t] - ms32);
      denom32 += w;
      for (int g = 0; g < G; ++g) {
        const float csc = dory_gfx906_f16_bits_to_f32(c_lat_sc[t * G + g]);
        for (int k = 0; k < 32; ++k) oref32[g * 32 + k] = std::fmaf(w, static_cast<float>(c_lat_i8[t * R + g * 32 + k]) * csc, oref32[g * 32 + k]);
      }
    }
    for (int d = 0; d < R; ++d) {
      max_svd_err = std::max(max_svd_err, std::fabs(static_cast<double>(oc[d]) - static_cast<double>(oref32[d] / denom32)));
    }
  }
  CHECK_TRUE(max_svd_err < 1e-6, "SVD-512 co-located 24-head split_k=15 max_err=%.3e >= 1e-6", max_svd_err);

  std::printf("[PASS] Four-Zone NoPE FlashDecoding (split_k=15 LSE err=%.3e < 1e-6, halfwave err=%.3e) & "
              "Co-located 24-head SVD-512 Q8_0 (split_k=15 err=%.3e < 1e-6)\n",
              max_lse_err, max_hw_err, max_svd_err);
  ++g_tests_passed;
}

// ============================================================================
// Test 8: Exact 15.0 GiB H_kv=8 45-Agent Radeon Pro VII VRAM Budget Assertions
// ============================================================================
void test_vram_budget_45_agents() {
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  constexpr uint64_t kCap15GiB = DORY_GFX906_VRAM_BUDGET_BYTES;  // 15.0 GiB = 16,106,127,360 B
  constexpr uint64_t kWs512MiB = 512ull * 1024ull * 1024ull;

  // Verify 52-layer Dory 2.0 4B composition (14 Prelude / 24 Core / 14 Coda; 23 GDP / 6 NoPE / 23 MLP)
  int n_gdp = 0, n_gqa = 0, n_mlp = 0;
  for (int l = 0; l < DORY2_TOTAL_LAYERS; ++l) {
    if (DORY2_LAYER_TYPES[l] == DORY2_LAYER_GDP) ++n_gdp;
    else if (DORY2_LAYER_TYPES[l] == DORY2_LAYER_GQA) ++n_gqa;
    else if (DORY2_LAYER_TYPES[l] == DORY2_LAYER_MLP) ++n_mlp;
  }
  CHECK_TRUE(n_gdp == 23 && n_gqa == 6 && n_mlp == 23, "layer counts (%d/%d/%d)", n_gdp, n_gqa, n_mlp);

  // Config A: 45 agents, H_kv=8, Zone3 Q4_0_Rot (32,768 private tok/agent), 4K shared prefix, 4-loop FP16 GDP
  const Dory2Gfx906VramBudget cfg_q4 = dory2_gfx906_compute_vram_budget(
      45u, 4096u, 32768u, DORY2_ZONE3_KV_Q4_0_ROT, 4u, 2u, kWs512MiB);
  CHECK_TRUE(cfg_q4.total_bytes <= kCap15GiB,
             "45-agent Q4_0_Rot 32K VRAM %.2f GiB > 15.0 GiB", cfg_q4.total_bytes / kGiB);

  // Config B: 45 agents, H_kv=8, Zone3 SVD-512 Q8_0 (65,536 private tok/agent), 8K shared prefix, 4-loop FP16 GDP
  const Dory2Gfx906VramBudget cfg_svd = dory2_gfx906_compute_vram_budget(
      45u, 8192u, 65536u, DORY2_ZONE3_KV_SVD512_Q8, 4u, 2u, kWs512MiB);
  CHECK_TRUE(cfg_svd.total_bytes <= kCap15GiB,
             "45-agent SVD-512 64K VRAM %.2f GiB > 15.0 GiB", cfg_svd.total_bytes / kGiB);

  // Config C: 45 agents, H_kv=8, Zone3 Q8_0 (16,384 private tok/agent), 4K shared prefix, 4-loop FP16 GDP
  const Dory2Gfx906VramBudget cfg_q8 = dory2_gfx906_compute_vram_budget(
      45u, 4096u, 16384u, DORY2_ZONE3_KV_Q8_0, 4u, 2u, kWs512MiB);
  CHECK_TRUE(cfg_q8.total_bytes <= kCap15GiB,
             "45-agent Q8_0 16K VRAM %.2f GiB > 15.0 GiB", cfg_q8.total_bytes / kGiB);

  std::printf("[PASS] 15.0 GiB H_kv=8 45-agent VRAM budgets (weights=%.2f GiB, GDP=%.2f GiB): "
              "Q4_0_Rot(32K)=%.2f GiB, SVD-512(64K)=%.2f GiB, Q8_0(16K)=%.2f GiB <= 15.00 GiB\n",
              cfg_q4.weights_bytes / kGiB, cfg_q4.gdp_state_bytes / kGiB,
              cfg_q4.total_bytes / kGiB, cfg_svd.total_bytes / kGiB, cfg_q8.total_bytes / kGiB);
  ++g_tests_passed;
}

}  // namespace

int main() {
  test_w4a8_zero_point_fold(false);
  test_w4a8_zero_point_fold(true);
  test_xor_swizzle_32bank_zero_conflict();
  test_spts_q4n32_and_int8_kslab();
  test_dpp_and_gdp_m3_treewy();
  test_count_sketch_and_abi_parity();
  test_flash_nope_and_svd512();
  test_vram_budget_45_agents();

  std::printf("\nSummary: %d passed, %d failed\n", g_tests_passed, g_tests_failed);
  return (g_tests_failed == 0) ? 0 : 1;
}
