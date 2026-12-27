#ifndef DORY_GFX906_ABI_H
#define DORY_GFX906_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
#endif

// ============================================================================
// Dory 2.0 4B GFX906 (AMD Radeon Pro VII / Vega 20) Frozen Binary ABI
// ============================================================================
// Hardware target: AMD Radeon Pro VII (GCN 5.1 / Vega 20, gfx906)
//   - 60 CUs, wavefront64, 64 KB LDS/CU, 4 MB L2 cache
//   - 16 GB ECC HBM2 @ 1,024 GB/s (3.41x NVIDIA L4 GDDR6 bandwidth)
//   - 13.1 TFLOPS FP32, 26.2 TFLOPS packed FP16 (v_dot2_f32_f16),
//     52.4 TOPS INT8 (v_dot4_i32_i8)
//   - NO MFMA, NO native BF16 ALU, NO native FP8 ALU
//   - ZERO rocBLAS / Tensile / hipBLAS / MIOpen / PyTorch / MLX / ggml.
// ============================================================================

#define DORY2_ABI_MAGIC           0x444F5232u /* "DOR2" */
#define DORY2_ABI_VERSION         1u
#define DORY2_ABI_HEADER_BYTES    128u

#define DORY2_VOCAB_SIZE          131072
#define DORY2_HIDDEN_SIZE         3072
#define DORY2_INTERMEDIATE_SIZE   12288
#define DORY2_RELU2_SP_MAX_BATCH  16
#define DORY2_TOTAL_LAYERS        52
#define DORY2_PRELUDE_N           14
#define DORY2_CORE_N              24
#define DORY2_CODA_N              14
#define DORY2_N_GDP               23
#define DORY2_N_GQA               6
#define DORY2_N_MLP               23
#define DORY2_MAX_LOOPS           4

// GQA (NoPE, no QK-norm, scale = 1/sqrt(128))
#define DORY2_GQA_N_HEADS         24
#define DORY2_GQA_N_KV_HEADS      8
#define DORY2_GQA_HEAD_DIM        128
#define DORY2_GQA_GROUP_SIZE      3
#define DORY2_KV_PAGE_SIZE        16

// Four-Zone NoPE Attention + Co-located SVD-512 Latent KV constants
#define DORY2_NOPE_SINKS_S              32
#define DORY2_NOPE_TAIL_W_VER           64
#define DORY2_NOPE_SVD_RANK             512
#define DORY2_NOPE_SVD_Q8_GROUPS        (DORY2_NOPE_SVD_RANK / 32)          /* 16 */
#define DORY2_NOPE_SVD_Q8_TOKEN_BYTES   (DORY2_NOPE_SVD_RANK + DORY2_NOPE_SVD_Q8_GROUPS * 2) /* 544 B */
#define DORY2_NOPE_Q4_0_ROT_KV_BYTES    (2 * DORY2_GQA_N_KV_HEADS * (DORY2_GQA_HEAD_DIM / 2 + (DORY2_GQA_HEAD_DIM / 32) * 2)) /* 1152 B/tok/layer */
#define DORY2_NOPE_Q8_0_KV_BYTES        (2 * DORY2_GQA_N_KV_HEADS * (DORY2_GQA_HEAD_DIM + (DORY2_GQA_HEAD_DIM / 32) * 2))     /* 2176 B/tok/layer */
#define DORY2_NOPE_BF16_KV_BYTES        (2 * DORY2_GQA_N_KV_HEADS * DORY2_GQA_HEAD_DIM * 2)                                   /* 4096 B/tok/layer */
#define DORY2_NOPE_SVD_LDS_BYTES        ((24u * DORY2_NOPE_SVD_Q8_TOKEN_BYTES) + (2u * 16u * DORY2_NOPE_SVD_Q8_TOKEN_BYTES))  /* 30464 B = 29.75 KiB */

// W4A8 Zero-Point-Folded Quantization & LDS Tile Constants
#define DORY2_W4A8_G128_GROUP           128
#define DORY2_W4A8_Q4_0_GROUP           32
#define DORY2_W4A8_MASK_0F              0x0F0F0F0Fu
#define DORY2_W4A8_BREIT_MAX_M          8
#define DORY2_W4A8_PREFILL_BM           128
#define DORY2_W4A8_PREFILL_BN           128
#define DORY2_W4A8_PREFILL_BK           32
#define DORY2_W4A8_PREFILL_LDS_BYTES    (13u * 1024u)                       /* 13.0 KiB */
#define DORY2_W4A8_VERIFY_BM            64
#define DORY2_W4A8_VERIFY_BN            128
#define DORY2_W4A8_VERIFY_BK            64
#define DORY2_W4A8_VERIFY_LDS_BYTES     (17u * 1024u)                       /* 17.0 KiB -> 3 WGs/CU = 12 waves/CU */

// SpTS Q4_N32 Transposed [K=12288, N=3072] & K-Slab Constants
#define DORY2_SPTS_Q4N32_GROUP_N        32
#define DORY2_SPTS_Q4N32_SCALES_PER_ROW (DORY2_HIDDEN_SIZE / DORY2_SPTS_Q4N32_GROUP_N) /* 96 */
#define DORY2_SPTS_Q4N32_PACKED_BYTES   (DORY2_HIDDEN_SIZE / 2)                        /* 1536 B */
#define DORY2_SPTS_Q4N32_SCALE_BYTES    (DORY2_SPTS_Q4N32_SCALES_PER_ROW * 2)          /* 192 B */
#define DORY2_SPTS_Q4N32_ROW_BYTES      (DORY2_SPTS_Q4N32_PACKED_BYTES + DORY2_SPTS_Q4N32_SCALE_BYTES) /* 1728 B/row */
#define DORY2_SPTS_Q4N32_LAYER_BYTES    ((uint64_t)DORY2_INTERMEDIATE_SIZE * DORY2_SPTS_Q4N32_ROW_BYTES) /* 21,233,664 B */
#define DORY2_SPTS_Q4N32_K_SLAB         2048                                           /* 3.375 MiB weights + CSR ~3.60 MiB < 4 MiB L2 */
#define DORY2_SPTS_INT8_ROW_BYTES       (DORY2_HIDDEN_SIZE + 4)                        /* 3076 B/row */
#define DORY2_SPTS_INT8_K_SLAB          1024                                           /* 3.004 MiB < 4 MiB L2 */
#define DORY2_SPTS_M_SLAB               32
#define DORY2_SPTS_BN                   256
#define DORY2_SPTS_UNION_MASK_WORDS     (DORY2_INTERMEDIATE_SIZE / 32)                 /* 384 words = 1.5 KiB LDS */

// Gated DeltaProduct (GDP, M=3 Householder, conv_k=4, 12:1 GVA)
// Exact conv_dim=11,264 layout: [v(9216), k(1536), q(512)]
#define DORY2_GDP_HV              96
#define DORY2_GDP_DV              32
#define DORY2_GDP_HK              8
#define DORY2_GDP_DK              64
#define DORY2_GDP_G_PER_K         12
#define DORY2_GDP_M_HH            3
#define DORY2_GDP_CONV_K          4
#define DORY2_GDP_VAL_TOTAL       (DORY2_GDP_HV * DORY2_GDP_DV)       /* 3072 */
#define DORY2_GDP_KEY_TOTAL       (DORY2_GDP_HK * DORY2_GDP_DK)       /* 512  */
#define DORY2_GDP_V_OFFSET        0                                   /* 0..9215 */
#define DORY2_GDP_K_OFFSET        (DORY2_GDP_M_HH * DORY2_GDP_VAL_TOTAL) /* 9216..10751 */
#define DORY2_GDP_Q_OFFSET        (DORY2_GDP_K_OFFSET + DORY2_GDP_M_HH * DORY2_GDP_KEY_TOTAL) /* 10752..11263 */
#define DORY2_GDP_CONV_DIM        (DORY2_GDP_Q_OFFSET + DORY2_GDP_KEY_TOTAL) /* 11264 */
#define DORY2_GDP_B_PROJ_DIM      (DORY2_GDP_M_HH * DORY2_GDP_HV)     /* 288  */
#define DORY2_GDP_GROUP_NORM_SZ   384
#define DORY2_GDP_SKETCH_DIM      256
#define DORY2_GDP_SKETCH_G_LO     0.99f
#define DORY2_GDP_SKETCH_G_HI     0.997f

// GDP M=3 Single-Wave64 TreeWY (N <= 16) LDS constants
#define DORY2_GDP_TREE_MAX_N            16
#define DORY2_GDP_TREE_MAX_STEPS        (DORY2_GDP_TREE_MAX_N * DORY2_GDP_M_HH)        /* 48 */
#define DORY2_GDP_TREE_T_STRIDE_16      49                                             /* 48*49*4 = 9408 B = 9.19 KiB */
#define DORY2_GDP_TREE_T_STRIDE_12      37                                             /* 36*37*4 = 5328 B = 5.20 KiB */
#define DORY2_GDP_TREE_V_LDS_BYTES      (DORY2_GDP_TREE_MAX_STEPS * DORY2_GDP_DV * 4u) /* 6144 B = 6.00 KiB */
#define DORY2_GDP_TREE_LDS_BYTES_16     (DORY2_GDP_TREE_MAX_STEPS * DORY2_GDP_TREE_T_STRIDE_16 * 4u + DORY2_GDP_TREE_V_LDS_BYTES) /* 15552 B = 15.19 KiB */
#define DORY2_GDP_TREE_K_L2_BYTES       (DORY2_GDP_HK * DORY2_GDP_TREE_MAX_STEPS * DORY2_GDP_DK * 4u) /* 98304 B = 96 KiB */

// LoopConditioning (38 layers = 24 Core + 14 Coda)
#define DORY2_COND_DIM            256
#define DORY2_ADAPTER_RANK        256
#define DORY2_CORE_LUT_ENTRIES    10 /* valid (i, k) pairs: k in 1..4, 0 <= i < k */
#define DORY2_CODA_LUT_ENTRIES    4  /* valid (1.0, k/4) pairs: k in 1..4 */

// Radeon Pro VII (gfx906 / Vega 20) hardware parameters
#define DORY_GFX906_NUM_CUS             60
#define DORY_GFX906_WAVEFRONT_SIZE      64
#define DORY_GFX906_LDS_BANKS           32
#define DORY_GFX906_LDS_BYTES           (64u * 1024u)
#define DORY_GFX906_L2_BYTES            (4u * 1024u * 1024u)
#define DORY_GFX906_HBM2_BYTES          (16ull * 1024ull * 1024ull * 1024ull)
#define DORY_GFX906_VRAM_BUDGET_BYTES   (15ull * 1024ull * 1024ull * 1024ull)
#define DORY_GFX906_HBM2_BANDWIDTH_GBS  1024u
#define DORY_GFX906_HAS_MFMA            0
#define DORY_GFX906_HAS_NATIVE_BF16     0
#define DORY_GFX906_HAS_NATIVE_FP8      0
#define DORY_GFX906_HAS_DOT2_F32_F16    1 /* v_dot2_f32_f16 (26.2 TFLOPS) */
#define DORY_GFX906_HAS_DOT4_I32_I8     1 /* v_dot4_i32_i8  (52.4 TOPS)   */
#define DORY_GFX906_SPLIT_V_CHUNKS      64
#define DORY_GFX906_SPLIT_V_WIDTH       2048 /* 64 * 2048 = 131072 = DORY2_VOCAB_SIZE */

typedef enum Dory2LayerKind {
  DORY2_LAYER_GDP = 0,
  DORY2_LAYER_GQA = 1,
  DORY2_LAYER_MLP = 2
} Dory2LayerKind;

typedef enum Dory2KvMode {
  DORY2_KV_PER_LOOP  = 0,
  DORY2_KV_LAST_LOOP = 1
} Dory2KvMode;

typedef enum Dory2RouterTiePolicy {
  DORY2_TIE_DEEPER  = 0,
  DORY2_TIE_SHALLOW = 1
} Dory2RouterTiePolicy;

typedef enum Dory2PrngAlgo {
  DORY2_PRNG_PHILOX_4X32_10 = 1
} Dory2PrngAlgo;

typedef enum Dory2ExitReason {
  DORY2_EXIT_NORMAL     = 0,
  DORY2_EXIT_EOS        = 1,
  DORY2_EXIT_MAX_TOKENS = 2,
  DORY2_EXIT_EARLY_EXIT = 3,
  DORY2_EXIT_ABORT      = 4
} Dory2ExitReason;

typedef enum Dory2TitoFlags {
  DORY2_TITO_FLAG_NONE            = 0u,
  DORY2_TITO_FLAG_DRAFT_ACCEPTED  = (1u << 0),
  DORY2_TITO_FLAG_DRY_APPLIED     = (1u << 1),
  DORY2_TITO_FLAG_FORCED_EOS      = (1u << 2),
  DORY2_TITO_FLAG_RING_COMMITTED  = (1u << 3)
} Dory2TitoFlags;

typedef enum Dory2Gfx906QuantBackendId {
  DORY2_GFX906_QUANT_FP16_DOT2     = 0, /* Native packed FP16 v_dot2_f32_f16 (26.2 TFLOPS) */
  DORY2_GFX906_QUANT_W4A8_DOT4     = 1, /* Symmetric W4A8 g=128 (4.25 bpw) / Q4_0 g=32 (4.50 bpw) */
  DORY2_GFX906_QUANT_FITQ2_W505A8  = 2  /* FITQ 2.0 W5.05A8 input_major + FWHT via v_dot4_i32_i8 */
} Dory2Gfx906QuantBackendId;

typedef enum Dory2W4A8Format {
  DORY2_W4A8_FMT_G128 = 0, /* Primary 4.25 bpw: planar uint32 nibbles + FP32 scale per 128 */
  DORY2_W4A8_FMT_Q4_0 = 1  /* Secondary 4.50 bpw: planar uint32 nibbles + FP16 scale per 32 */
} Dory2W4A8Format;

typedef enum Dory2SptsRegime {
  DORY2_SPTS_REGIME_SP_UNION   = 0, /* Regime A (B=1..4): fused ReLU^2 __ballot + atomicOr 384-word mask */
  DORY2_SPTS_REGIME_DENSE_W4A8 = 1, /* Transition (M=5..31, esp. 8..16): Dense W4A8 */
  DORY2_SPTS_REGIME_K_SLAB     = 2  /* Regime B (M>=32): K-Slab L2-resident single-wave64 SpTS */
} Dory2SptsRegime;

typedef enum Dory2Zone3KvFormat {
  DORY2_ZONE3_KV_Q4_0_ROT   = 0, /* Hadamard-rotated Q4_0 (4.50 bpw, non-temporal) */
  DORY2_ZONE3_KV_Q8_0       = 1, /* Q8_0 (8.50 bpw, half-wave dot, non-temporal) */
  DORY2_ZONE3_KV_SVD512_Q8  = 2  /* Co-located 24-head SVD-512 Q8_0 latent (544 B/tok/layer) */
} Dory2Zone3KvFormat;

typedef enum Dory2GraphFamily {
  DORY2_GRAPH_INPUT_G_I  = 0,
  DORY2_GRAPH_CORE_G_R   = 1,
  DORY2_GRAPH_OUTPUT_G_C = 2
} Dory2GraphFamily;

// Exact Dory 2.0 4B 52-layer map (synced 1:1 with cuda_l4/include/dory_l4_abi.h):
static const uint8_t DORY2_LAYER_TYPES[DORY2_TOTAL_LAYERS] = {
  /* 00..13 Prelude */
  DORY2_LAYER_GDP, DORY2_LAYER_MLP, DORY2_LAYER_GDP, DORY2_LAYER_MLP,
  DORY2_LAYER_GDP, DORY2_LAYER_GQA, DORY2_LAYER_MLP, DORY2_LAYER_GDP,
  DORY2_LAYER_MLP, DORY2_LAYER_GDP, DORY2_LAYER_MLP, DORY2_LAYER_GDP,
  DORY2_LAYER_GQA, DORY2_LAYER_MLP,
  /* 14..37 Core */
  DORY2_LAYER_GDP, DORY2_LAYER_MLP, DORY2_LAYER_GDP, DORY2_LAYER_MLP,
  DORY2_LAYER_GDP, DORY2_LAYER_GQA, DORY2_LAYER_MLP, DORY2_LAYER_GDP,
  DORY2_LAYER_MLP, DORY2_LAYER_GDP, DORY2_LAYER_MLP, DORY2_LAYER_GDP,
  DORY2_LAYER_GQA, DORY2_LAYER_MLP, DORY2_LAYER_GDP, DORY2_LAYER_MLP,
  DORY2_LAYER_GDP, DORY2_LAYER_MLP, DORY2_LAYER_GDP, DORY2_LAYER_GQA,
  DORY2_LAYER_MLP, DORY2_LAYER_GDP, DORY2_LAYER_MLP, DORY2_LAYER_GDP,
  /* 38..51 Coda */
  DORY2_LAYER_MLP, DORY2_LAYER_GDP, DORY2_LAYER_MLP, DORY2_LAYER_GDP,
  DORY2_LAYER_GQA, DORY2_LAYER_MLP, DORY2_LAYER_GDP, DORY2_LAYER_MLP,
  DORY2_LAYER_GDP, DORY2_LAYER_MLP, DORY2_LAYER_GDP, DORY2_LAYER_MLP,
  DORY2_LAYER_GDP, DORY2_LAYER_MLP
};

// Frozen 128-byte little-endian checkpoint / runtime contract header
// (binary-identical to cuda_l4/include/dory_l4_abi.h).
typedef struct Dory2AbiHeader {
  uint32_t magic;                  /* [0..3]   0x444F5232 ("DOR2") */
  uint16_t abi_version;            /* [4..5]   1 */
  uint16_t header_bytes;           /* [6..7]   128 */
  uint8_t  contract_sha256[32];    /* [8..39]  SHA-256 of canonical model/runtime contract */
  uint8_t  fwht_basis_sha256[32];  /* [40..71] SHA-256 of FITQ 2.0 FWHT sign basis */
  uint16_t max_loops;              /* [72..73] 4 */
  uint16_t window_W;               /* [74..75] 1024 (default sliding/chunk window) */
  uint16_t sinks_S;                /* [76..77] 32 (attention sink tokens) */
  uint8_t  kv_mode;                /* [78]     Dory2KvMode */
  uint8_t  router_tie_policy;      /* [79]     Dory2RouterTiePolicy */
  float    router_thresholds[3];   /* [80..91] Loop depth promotion thresholds (k=1->2,2->3,3->4) */
  uint8_t  prng_algo;              /* [92]     1 = Philox-4x32-10 */
  uint8_t  gdp_shared_1loop;       /* [93]     0 = per_loop (default), 1 = 1-loop shared GDP */
  uint8_t  beta_scale2;            /* [94]     0 = sigmoid(b) (default), 1 = 2*sigmoid(b) */
  uint8_t  gate_post_b;            /* [95]     0 = y + up(down(y)*ag) (default) */
  float    dry_defaults[3];        /* [96..107] [multiplier, base, allowed_length] */
  uint32_t dry_penalty_last_n;     /* [108..111] DRY lookback window */
  uint32_t quant_backend_id;       /* [112..115] Dory2Gfx906QuantBackendId */
  uint32_t vocab_size;             /* [116..119] 131072 */
  uint32_t hidden_size;            /* [120..123] 3072 */
  uint32_t flags;                  /* [124..127] Reserved feature flags */
} Dory2AbiHeader;

// Exact 16-byte aligned TITO (Token-In, Token-Out) serving record
// (binary-identical to cuda_l4/include/dory_l4_abi.h for cross-device Pro VII <-> L4 parity).
#ifdef __cplusplus
struct alignas(16) TitoTokenRecord {
#else
typedef struct __attribute__((aligned(16))) TitoTokenRecord {
#endif
  int32_t  token_id;          /* [0..3]   Sampled vocabulary token ID */
  float    behavior_logprob;  /* [4..7]   Exact FP32 behavior policy log-probability */
  float    entropy;           /* [8..11]  Exact FP32 Shannon entropy H(p) in nats */
  uint8_t  exec_depth;        /* [12]     Executed Core loop depth k in [1..4] */
  uint8_t  exit_reason;       /* [13]     Dory2ExitReason */
  uint16_t flags;             /* [14..15] Dory2TitoFlags bitmask */
#ifdef __cplusplus
};
#else
} TitoTokenRecord;
#endif

// 4-byte packed SpTS CSR entry: bits [15:0]=x_fp16, bits [20:16]=t_local (0..31).
typedef uint32_t Dory2SptsCsrEntry;

// Branching speculative draft tree descriptor for GDP M=3 TreeWY (N <= 16).
typedef struct Dory2GdpTreeDescriptor {
  int32_t num_tokens;                      /* N in [1..16] */
  int32_t commit_token;                    /* Leaf token index whose final state is committed (-1 = last) */
  int32_t parent[DORY2_GDP_TREE_MAX_N];    /* parent[t] < t (-1 for root at t=0) */
} Dory2GdpTreeDescriptor;

// Four-Zone NoPE Attention sequence descriptor (one per batch slot).
typedef struct Dory2FourZoneKvDesc {
  const uint16_t* sink_k_bf16;       /* [H_kv, S=32, 128] BF16 */
  const uint16_t* sink_v_bf16;       /* [H_kv, S=32, 128] BF16 */
  const uint16_t* prefix_k_bf16;     /* [H_kv, P, 128] shared canonical prefix BF16 */
  const uint16_t* prefix_v_bf16;     /* [H_kv, P, 128] shared canonical prefix BF16 */
  const void*     zone3_k;           /* Private compressed K (Q4_0_Rot / Q8_0 / SVD-512 Q8_0) */
  const void*     zone3_v;           /* Private compressed V (nullptr for SVD-512 shared latent) */
  const uint16_t* zone3_k_scales;    /* FP16 group scales for Q4_0_Rot / Q8_0 / SVD-512 */
  const uint16_t* zone3_v_scales;    /* FP16 group scales for V (nullptr for SVD-512) */
  const uint16_t* tail_k_bf16;       /* [H_kv, W_ver<=64, 128] exact BF16 verification tail */
  const uint16_t* tail_v_bf16;       /* [H_kv, W_ver<=64, 128] exact BF16 verification tail */
  int32_t         sink_len;          /* S <= 32 */
  int32_t         prefix_len;        /* Canonical shared prefix P */
  int32_t         zone3_len;         /* Compressed private history length */
  int32_t         tail_len;          /* Exact tail W_ver <= 64 */
  int32_t         zone3_fmt;         /* Dory2Zone3KvFormat */
} Dory2FourZoneKvDesc;

// Exact VRAM budget breakdown for Dory 2.0 4B on Radeon Pro VII (16 GiB HBM2, 15.0 GiB cap).
typedef struct Dory2Gfx906VramBudget {
  uint64_t weights_bytes;
  uint64_t gdp_state_bytes;
  uint64_t kv_sinks_tail_bytes;
  uint64_t kv_shared_prefix_bytes;
  uint64_t kv_zone3_private_bytes;
  uint64_t workspace_bytes;
  uint64_t total_bytes;
} Dory2Gfx906VramBudget;

#ifdef __cplusplus
static_assert(sizeof(Dory2AbiHeader) == 128, "Dory2AbiHeader MUST be exactly 128 bytes");
static_assert(offsetof(Dory2AbiHeader, contract_sha256) == 8, "contract_sha256 offset mismatch");
static_assert(offsetof(Dory2AbiHeader, fwht_basis_sha256) == 40, "fwht_basis_sha256 offset mismatch");
static_assert(offsetof(Dory2AbiHeader, max_loops) == 72, "max_loops offset mismatch");
static_assert(offsetof(Dory2AbiHeader, router_thresholds) == 80, "router_thresholds offset mismatch");
static_assert(offsetof(Dory2AbiHeader, dry_defaults) == 96, "dry_defaults offset mismatch");
static_assert(offsetof(Dory2AbiHeader, dry_penalty_last_n) == 108, "dry_penalty_last_n offset mismatch");
static_assert(sizeof(TitoTokenRecord) == 16, "TitoTokenRecord MUST be exactly 16 bytes");
static_assert(alignof(TitoTokenRecord) == 16, "TitoTokenRecord MUST be 16-byte aligned");
static_assert(sizeof(Dory2SptsCsrEntry) == 4, "Dory2SptsCsrEntry MUST be exactly 4 bytes");
static_assert(DORY2_SPTS_Q4N32_ROW_BYTES == 1728, "Q4_N32 row MUST be 1728 B");
static_assert(DORY2_SPTS_INT8_ROW_BYTES == 3076, "INT8 row MUST be 3076 B");
static_assert(DORY2_GDP_TREE_LDS_BYTES_16 == 15552u, "TreeWY N=16 LDS MUST be 15.19 KiB");
static_assert(DORY2_NOPE_SVD_LDS_BYTES == 30464u, "SVD-512 double-buffered LDS MUST be 29.75 KiB");
#else
_Static_assert(sizeof(Dory2AbiHeader) == 128, "Dory2AbiHeader MUST be exactly 128 bytes");
_Static_assert(sizeof(TitoTokenRecord) == 16, "TitoTokenRecord MUST be exactly 16 bytes");
_Static_assert(sizeof(Dory2SptsCsrEntry) == 4, "Dory2SptsCsrEntry MUST be exactly 4 bytes");
#endif

// Fixed-address device-mirrored step metadata patched via async hipMemcpyAsync
// into bucketed HIP Graphs (G_I, G_R, G_C). Layout matches HostStepMeta in dory_l4_abi.h.
typedef struct HostStepMeta {
  uint64_t step_id;
  uint64_t rng_seed;
  int32_t  active_batch;       /* Actual active sequences in this bucket */
  int32_t  bucket_batch;       /* Graph bucket capacity (e.g. 16, 32, 64, 128, 256) */
  int32_t  seq_tokens;         /* L_tok: 1 for decode, >1 for speculative verify/prefill */
  int32_t  loop_idx;           /* Current Core loop pass i in [0..3] */
  int32_t  target_k;           /* Uniform bucket target loop count k in [1..4] (or 0 if per-slot) */
  int32_t  lut_idx_core;       /* Core FiLM LUT index in [0..9] */
  int32_t  lut_idx_coda;       /* Coda FiLM LUT index in [0..3] */
  int32_t  kv_mode;            /* Dory2KvMode */
  int32_t  gdp_shared_1loop;   /* 1 if 1-loop shared GDP state mode is enabled */
  int32_t  graph_family;       /* Dory2GraphFamily */
  int32_t  split_kv_chunks;    /* FlashDecoding Stage-2 split-KV partition count */
  int32_t  max_kv_len;         /* Max KV sequence length in batch */
  int32_t  shared_prefix_len;  /* Shared prompt prefix length in tokens */
  int32_t  kv_page_stride;     /* Max pages per sequence in kv_page_table */

  /* Stable device pointers (allocated once at init, contents updated asynchronously) */
  const int32_t* slot_ids;            /* [bucket_batch] physical slot index */
  const int32_t* gdp_rd_loop;         /* [bucket_batch] min(loop_idx, last_written_loop[slot]) */
  const int32_t* gdp_wr_loop;         /* [bucket_batch] loop_idx (or 0 if gdp_shared_1loop) */
  const int32_t* slot_lut_indices;    /* [bucket_batch] per-slot LUT index [0..9] or [0..3] */
  const int32_t* kv_seq_lens;         /* [bucket_batch] total logical KV length per slot */
  const int32_t* kv_page_table;       /* [bucket_batch * kv_page_stride] physical KV page IDs */
  const int32_t* shared_prefix_pages; /* [ceil(shared_prefix_len / 16)] shared prompt pages */
  const int32_t* active_mask;         /* [bucket_batch] 1=active, 0=inactive/padded */
  uint32_t*      compact_indices;     /* [bucket_batch] CHASE compacted active slot indices */
  int32_t*       compact_count;       /* [1] device count of active slots */
} HostStepMeta;

// ============================================================================
// Deterministic MurmurHash3 32-bit finalizer (fmix32) for Axis-1 GDP Count-Sketch (m=256).
// BIT-FOR-BIT IDENTICAL to cuda_l4/include/dory_l4_abi.h!
// Domain-separated key: ((head << 11) | (row << 6) | col) + 0x9E3779B9u.
// Bucket = h & 255u; Sign = (h & 0x80000000u) ? -1.0f : +1.0f.
// ============================================================================
#if defined(__HIPCC__) || defined(__CUDACC__)
#define DORY2_GFX906_HD_INLINE __host__ __device__ __forceinline__
#else
#define DORY2_GFX906_HD_INLINE static inline
#endif

DORY2_GFX906_HD_INLINE uint32_t dory2_gdp_sketch_mix32_key(uint32_t key) {
  uint32_t h = key + 0x9E3779B9u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return h;
}

DORY2_GFX906_HD_INLINE uint32_t dory2_gdp_sketch_hash32(uint32_t head, uint32_t row, uint32_t col) {
  const uint32_t key = (head << 11) | (row << 6) | col;
  return dory2_gdp_sketch_mix32_key(key);
}

// ============================================================================
// Zero-Padding 16-Byte LDS XOR-Swizzle (c ^ (r & 7)) * 16 B
// Eliminates all 32-bank LDS conflicts on gfx906 without +16 B row padding.
// ============================================================================
DORY2_GFX906_HD_INLINE uint32_t dory_gfx906_xor_swizzle_col(uint32_t r, uint32_t c) {
  return c ^ (r & 7u);
}

DORY2_GFX906_HD_INLINE uint32_t dory_gfx906_xor_swizzle_byte_offset(uint32_t r, uint32_t c) {
  return (c ^ (r & 7u)) << 4;
}

// ============================================================================
// SpTS 4-Byte Packed CSR Entry & Exact 3-Regime Dispatcher
// ============================================================================
DORY2_GFX906_HD_INLINE Dory2SptsCsrEntry dory2_spts_csr_pack(uint32_t t_local, uint16_t x_fp16_bits) {
  return ((t_local & 31u) << 16) | (uint32_t)(x_fp16_bits);
}

DORY2_GFX906_HD_INLINE uint32_t dory2_spts_csr_t_local(Dory2SptsCsrEntry e) {
  return (e >> 16) & 31u;
}

DORY2_GFX906_HD_INLINE uint16_t dory2_spts_csr_x_f16_bits(Dory2SptsCsrEntry e) {
  return (uint16_t)(e & 0xFFFFu);
}

DORY2_GFX906_HD_INLINE int32_t dory2_gfx906_spts_select_regime(int32_t m_tokens) {
  if (m_tokens <= 4) {
    return (int32_t)DORY2_SPTS_REGIME_SP_UNION;
  }
  if (m_tokens < 32) {
    return (int32_t)DORY2_SPTS_REGIME_DENSE_W4A8;
  }
  return (int32_t)DORY2_SPTS_REGIME_K_SLAB;
}

// ============================================================================
// 60-CU Wave Scheduler for NoPE FlashDecoding (H_kv = 8)
//   B=1      -> split_k=15 (120 WGs = 2.0 exact waves = 100% CU utilization)
//   B=2..4   -> split_k=ceil/floor to keep ~120 WGs
//   B=5..8   -> split_k=2  (B=8 -> 128 WGs)
//   B>=16    -> split_k=1  (B=16 -> 128, B=32 -> 256, B=45 -> 360 = 6.0 waves)
// ============================================================================
DORY2_GFX906_HD_INLINE int32_t dory2_gfx906_flash_split_k(int32_t batch, int32_t kv_len) {
  if (batch <= 0 || kv_len <= 0) {
    return 1;
  }
  int32_t sk = 1;
  if (batch == 1) {
    sk = 15;
  } else if (batch == 2) {
    sk = 8;
  } else if (batch == 3) {
    sk = 5;
  } else if (batch == 4) {
    sk = 4;
  } else if (batch <= 8) {
    sk = 2;
  } else {
    sk = 1;
  }
  const int32_t max_useful = (kv_len + 31) / 32;
  if (max_useful < sk) {
    sk = (max_useful > 0) ? max_useful : 1;
  }
  return sk;
}

// ============================================================================
// Exact Software BF16 <-> FP32 & IEEE-754 FP16 <-> FP32 Conversion Helpers
// ============================================================================
DORY2_GFX906_HD_INLINE float dory_gfx906_bf16_bits_to_f32(uint16_t bits) {
  union {
    uint32_t u;
    float    f;
  } cvt;
  cvt.u = ((uint32_t)bits) << 16;
  return cvt.f;
}

DORY2_GFX906_HD_INLINE uint16_t dory_gfx906_f32_to_bf16_bits_rne(float val) {
  union {
    uint32_t u;
    float    f;
  } cvt;
  cvt.f = val;
  if ((cvt.u & 0x7FFFFFFFu) > 0x7F800000u) {
    return (uint16_t)((cvt.u >> 16) | 0x0040u);
  }
  uint32_t lsb = (cvt.u >> 16) & 1u;
  uint32_t rounding_bias = 0x7FFFu + lsb;
  return (uint16_t)((cvt.u + rounding_bias) >> 16);
}

DORY2_GFX906_HD_INLINE float dory_gfx906_f16_bits_to_f32(uint16_t h) {
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  const uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
  const uint32_t mant = (uint32_t)(h & 0x03FFu);
  union {
    uint32_t u;
    float    f;
  } cvt;
  if (exp == 0u) {
    if (mant == 0u) {
      cvt.u = sign;
      return cvt.f;
    }
    uint32_t m = mant;
    int32_t e = -14;
    while ((m & 0x0400u) == 0u) {
      m <<= 1;
      --e;
    }
    m &= 0x03FFu;
    cvt.u = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
    return cvt.f;
  }
  if (exp == 31u) {
    cvt.u = sign | 0x7F800000u | (mant << 13);
    return cvt.f;
  }
  cvt.u = sign | ((exp + 112u) << 23) | (mant << 13);
  return cvt.f;
}

DORY2_GFX906_HD_INLINE uint16_t dory_gfx906_f32_to_f16_bits_rne(float val) {
  union {
    uint32_t u;
    float    f;
  } cvt;
  cvt.f = val;
  const uint32_t sign = (cvt.u >> 16) & 0x8000u;
  const uint32_t abs_u = cvt.u & 0x7FFFFFFFu;
  if (abs_u >= 0x7F800000u) {
    const uint32_t nan_payload = (abs_u > 0x7F800000u) ? (0x0200u | ((abs_u >> 13) & 0x03FFu)) : 0u;
    return (uint16_t)(sign | 0x7C00u | nan_payload);
  }
  if (abs_u > 0x477FEFFFu) {
    return (uint16_t)(sign | 0x7C00u);
  }
  if (abs_u < 0x38800000u) {
    const uint32_t shift = 126u - (abs_u >> 23);
    if (shift > 24u) {
      return (uint16_t)sign;
    }
    const uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
    const uint32_t round_bit = 1u << (shift - 1u);
    const uint32_t sticky = mant & (round_bit - 1u);
    uint32_t sub = mant >> shift;
    if ((mant & round_bit) && (sticky != 0u || (sub & 1u))) {
      ++sub;
    }
    return (uint16_t)(sign | sub);
  }
  const uint32_t exp_mant = abs_u - 0x38000000u;
  const uint32_t lsb = (exp_mant >> 13) & 1u;
  const uint32_t rounded = exp_mant + 0x0FFFu + lsb;
  return (uint16_t)(sign | (rounded >> 13));
}

// ============================================================================
// Exact 15.0 GiB Radeon Pro VII VRAM Budget Calculator (H_kv = 8, 45 Agents)
// ============================================================================
DORY2_GFX906_HD_INLINE Dory2Gfx906VramBudget dory2_gfx906_compute_vram_budget(
    uint32_t num_agents,
    uint32_t shared_prefix_tokens,
    uint32_t private_zone3_tokens,
    int32_t  zone3_fmt,
    uint32_t gdp_loops,
    uint32_t gdp_state_elem_bytes,
    uint64_t workspace_bytes) {
  Dory2Gfx906VramBudget b;
  /* Static Dory 2.0 4B weights:
   *  - 23 MLP up_proj W4A8 g=128 (4.25 bpw) + down_proj Q4_N32 (1728 B/row)
   *  - 23 GDP (qkvz/out W4A8 g=128 + conv/a/b/norm FP16/FP32)
   *  - 6 GQA NoPE (Q/K/V/O W4A8 g=128)
   *  - 38 LoopConditioning adapters (rank=256, cond=256)
   *  - Tied embed / lm_head (131072 x 3072 W4A8 g=128 + FP16 lm_head or Q4_0) */
  const uint64_t mlp_up_layer   = ((uint64_t)DORY2_HIDDEN_SIZE * DORY2_INTERMEDIATE_SIZE * 17ull) / 32ull;
  const uint64_t mlp_down_layer = DORY2_SPTS_Q4N32_LAYER_BYTES;
  const uint64_t gdp_lin_layer  = ((uint64_t)(DORY2_GDP_CONV_DIM + 2 * DORY2_HIDDEN_SIZE) * DORY2_HIDDEN_SIZE * 17ull) / 32ull;
  const uint64_t gdp_aux_layer  = ((uint64_t)(DORY2_GDP_B_PROJ_DIM + DORY2_GDP_HV) * DORY2_HIDDEN_SIZE * 2ull) +
                                  ((uint64_t)DORY2_GDP_CONV_DIM * 4ull * 2ull) + ((uint64_t)DORY2_HIDDEN_SIZE * 2ull);
  const uint64_t gqa_lin_layer  = ((uint64_t)(2 * DORY2_GQA_N_HEADS + 2 * DORY2_GQA_N_KV_HEADS) *
                                   DORY2_GQA_HEAD_DIM * DORY2_HIDDEN_SIZE * 17ull) / 32ull;
  const uint64_t loop_cond_all  = 38ull * ((uint64_t)(2 * DORY2_HIDDEN_SIZE * DORY2_ADAPTER_RANK) * 17ull / 32ull +
                                           (uint64_t)DORY2_COND_DIM * DORY2_HIDDEN_SIZE * 2ull);
  const uint64_t embed_lm_head  = 2ull * (((uint64_t)DORY2_VOCAB_SIZE * DORY2_HIDDEN_SIZE * 17ull) / 32ull);

  b.weights_bytes =
      (uint64_t)DORY2_N_MLP * (mlp_up_layer + mlp_down_layer) +
      (uint64_t)DORY2_N_GDP * (gdp_lin_layer + gdp_aux_layer) +
      (uint64_t)DORY2_N_GQA * gqa_lin_layer +
      loop_cond_all + embed_lm_head;

  const uint64_t gdp_ssm_per_layer  = (uint64_t)DORY2_GDP_HV * DORY2_GDP_DV * DORY2_GDP_DK * (uint64_t)gdp_state_elem_bytes;
  const uint64_t gdp_conv_per_layer = 3ull * (uint64_t)DORY2_GDP_CONV_DIM * 2ull;
  b.gdp_state_bytes = (uint64_t)num_agents * (uint64_t)DORY2_N_GDP * (uint64_t)gdp_loops *
                      (gdp_ssm_per_layer + gdp_conv_per_layer);

  b.kv_sinks_tail_bytes = (uint64_t)num_agents * (uint64_t)DORY2_N_GQA *
                          (uint64_t)(DORY2_NOPE_SINKS_S + DORY2_NOPE_TAIL_W_VER) *
                          (uint64_t)DORY2_NOPE_BF16_KV_BYTES;

  b.kv_shared_prefix_bytes = (uint64_t)DORY2_N_GQA * (uint64_t)shared_prefix_tokens *
                             (uint64_t)DORY2_NOPE_BF16_KV_BYTES;

  uint64_t z3_bytes_per_tok_layer = (uint64_t)DORY2_NOPE_Q4_0_ROT_KV_BYTES;
  if (zone3_fmt == (int32_t)DORY2_ZONE3_KV_Q8_0) {
    z3_bytes_per_tok_layer = (uint64_t)DORY2_NOPE_Q8_0_KV_BYTES;
  } else if (zone3_fmt == (int32_t)DORY2_ZONE3_KV_SVD512_Q8) {
    z3_bytes_per_tok_layer = (uint64_t)DORY2_NOPE_SVD_Q8_TOKEN_BYTES;
  }
  b.kv_zone3_private_bytes = (uint64_t)num_agents * (uint64_t)DORY2_N_GQA *
                             (uint64_t)private_zone3_tokens * z3_bytes_per_tok_layer;

  b.workspace_bytes = workspace_bytes;
  b.total_bytes = b.weights_bytes + b.gdp_state_bytes + b.kv_sinks_tail_bytes +
                  b.kv_shared_prefix_bytes + b.kv_zone3_private_bytes + b.workspace_bytes;
  return b;
}

#undef DORY2_GFX906_HD_INLINE

static inline Dory2AbiHeader dory2_gfx906_default_abi_header(void) {
  Dory2AbiHeader h;
  size_t i;
  for (i = 0; i < sizeof(h); ++i) {
    ((uint8_t*)&h)[i] = 0;
  }
  h.magic = DORY2_ABI_MAGIC;
  h.abi_version = DORY2_ABI_VERSION;
  h.header_bytes = DORY2_ABI_HEADER_BYTES;
  h.max_loops = DORY2_MAX_LOOPS;
  h.window_W = 1024u;
  h.sinks_S = 32u;
  h.kv_mode = DORY2_KV_PER_LOOP;
  h.router_tie_policy = DORY2_TIE_DEEPER;
  h.router_thresholds[0] = 0.25f;
  h.router_thresholds[1] = 0.50f;
  h.router_thresholds[2] = 0.75f;
  h.prng_algo = DORY2_PRNG_PHILOX_4X32_10;
  h.gdp_shared_1loop = 0u;
  h.beta_scale2 = 0u;
  h.gate_post_b = 0u;
  h.dry_defaults[0] = 0.8f;  /* dry_multiplier */
  h.dry_defaults[1] = 1.75f; /* dry_base */
  h.dry_defaults[2] = 2.0f;  /* dry_allowed_length */
  h.dry_penalty_last_n = 256u;
  h.quant_backend_id = DORY2_GFX906_QUANT_W4A8_DOT4;
  h.vocab_size = DORY2_VOCAB_SIZE;
  h.hidden_size = DORY2_HIDDEN_SIZE;
  h.flags = 0u;
  return h;
}

#ifdef __cplusplus
namespace dory_gfx906 {

// Deterministic Core FiLM LUT index for valid (loop_idx, k) pairs: 0..9
constexpr inline int core_lut_index(int loop_idx, int k) noexcept {
  if (k < 1 || k > DORY2_MAX_LOOPS || loop_idx < 0 || loop_idx >= k) {
    return -1;
  }
  return (k * (k - 1)) / 2 + loop_idx;
}

// Deterministic Coda FiLM LUT index for valid (1.0, k/4) pairs: 0..3
constexpr inline int coda_lut_index(int k) noexcept {
  if (k < 1 || k > DORY2_MAX_LOOPS) {
    return -1;
  }
  return k - 1;
}

// gfx906 (60 CUs, wavefront64, zero-rocBLAS) tile dispatch descriptor.
struct QuantLinearDispatch {
  int  m_tokens;
  int  n_out;
  int  k_in;
  bool use_dot4_i8;    /* true: v_dot4_i32_i8 (52.4 TOPS), false: v_dot2_f32_f16 (26.2 TFLOPS) */
  int  split_k;        /* Split-K factor tuned for 60 CUs */
  int  waves_per_wg;   /* Wavefront-64 count per workgroup (typically 4 = 256 threads) */
  int  tile_m;
  int  tile_n;
  int  tile_k;
};

struct QuantWeightHandle {
  const void* packed_data;  /* W4A8 nibble-packed weights, FITQ2 streams, or FP16 weights */
  const void* scales;       /* Per-group FP32 (g=128) or FP16 (g=32) scales */
  const void* meta;         /* Optional zero-points / FWHT sign masks */
  int         n_out;
  int         k_in;
  int         group_size;   /* Quantization group size (128 primary, 32 Q4_0) */
  uint32_t    code_id;      /* Backend quantization code ID */
  float       unit_scale;   /* FITQ2 unit scalar */
  float       centre;       /* FITQ2 codebook centre */
};

// Pluggable C++20 zero-rocBLAS linear backend interface for Radeon Pro VII.
class IQuantLinearBackend {
 public:
  virtual ~IQuantLinearBackend() = default;
  virtual Dory2Gfx906QuantBackendId id() const noexcept = 0;
  virtual const char* name() const noexcept = 0;
  virtual QuantLinearDispatch plan(int m_tokens, int n_out, int k_in) const noexcept = 0;
  virtual int gemm_f16(
      const void* x_f16,
      const QuantWeightHandle& w,
      void* y_f16,
      int m_tokens,
      void* workspace,
      size_t workspace_bytes,
      void* hip_stream) const = 0;
};

}  // namespace dory_gfx906
#endif  // __cplusplus

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// 1. Zero-Point-Folded W4A8 GEMV (Breit M=1..8) & Tiled GEMM (M>=16) C ABI
// ============================================================================
int32_t dory_gfx906_w4a8_quantize_act(
    const void* x_f16,          /* [M, K] FP16 */
    int8_t*     a_i8,           /* [M, K] symmetric INT8 */
    float*      d_a_f32,        /* [M, K/G] FP32 per-group activation scales */
    int32_t*    a_sum_i32,      /* [M, K/G] exact int32 group sums for zero-point fold */
    int32_t     m_tokens,
    int32_t     k_in,
    int32_t     group_size,     /* 128 (W4A8 primary) or 32 (Q4_0) */
    void*       hip_stream);

int32_t dory_gfx906_w4a8_breit_gemv(
    const int8_t*   a_i8,       /* [M, K] INT8 */
    const float*    d_a_f32,    /* [M, K/G] FP32 */
    const int32_t*  a_sum_i32,  /* [M, K/G] int32 */
    const uint32_t* w_q4,       /* [N, K/8] planar unsigned nibbles [0..15] */
    const void*     w_scales,   /* [N, K/G] FP32 (g=128) or uint16_t FP16 (g=32) */
    void*           out_f16,    /* [M, N] FP16 output */
    int32_t         m_tokens,   /* 1..8 */
    int32_t         n_out,
    int32_t         k_in,
    int32_t         w4a8_fmt,   /* Dory2W4A8Format */
    void*           hip_stream);

int32_t dory_gfx906_w4a8_tiled_gemm(
    const int8_t*   a_i8,       /* [M, K] INT8 */
    const float*    d_a_f32,    /* [M, K/G] FP32 */
    const int32_t*  a_sum_i32,  /* [M, K/G] int32 */
    const uint32_t* w_q4,       /* [N, K/8] planar unsigned nibbles [0..15] */
    const void*     w_scales,   /* [N, K/G] FP32 (g=128) or uint16_t FP16 (g=32) */
    void*           out_f16,    /* [M, N] FP16 output */
    int32_t         m_tokens,   /* >= 16 */
    int32_t         n_out,
    int32_t         k_in,
    int32_t         w4a8_fmt,   /* Dory2W4A8Format */
    void*           hip_stream);

int32_t dory_gfx906_w4a8_linear_f16(
    const void*     x_f16,
    const uint32_t* w_q4,
    const void*     w_scales,
    void*           out_f16,
    int8_t*         ws_a_i8,
    float*          ws_d_a_f32,
    int32_t*        ws_a_sum_i32,
    int32_t         m_tokens,
    int32_t         n_out,
    int32_t         k_in,
    int32_t         w4a8_fmt,
    void*           hip_stream);

// ============================================================================
// 2. SpTS Q4_N32 Transposed [K=12288, N=3072] + 3-Regime Dispatcher C ABI
// ============================================================================
int32_t dory_gfx906_spts_emit_csr_relu2(
    const void*        z_f16,          /* [M, K] FP16 up_proj pre-activation */
    Dory2SptsCsrEntry* csr_entries,    /* Packed 4-byte (t_local:5b, x_fp16:16b) */
    int32_t*           csr_row_ptr,    /* [num_m_slabs * (K + 1)] per-slab CSR row offsets */
    int32_t            m_tokens,
    int32_t            k_in,
    void*              hip_stream);

int32_t dory_gfx906_spts_q4n32_sp_union_regime_a(
    const void*    z_f16,             /* [B, K] FP16 (B=1..4) */
    const uint8_t* w_q4n32_rows,      /* [K, 1728] transposed Q4_N32 rows */
    void*          out_f16,           /* [B, N] FP16 */
    int32_t        batch,             /* 1..4 */
    int32_t        k_in,
    int32_t        n_out,
    void*          hip_stream);

int32_t dory_gfx906_spts_q4n32_kslab_regime_b(
    const Dory2SptsCsrEntry* csr_entries,
    const int32_t*           csr_row_ptr,
    const uint8_t*           w_q4n32_rows,  /* [K, 1728] transposed Q4_N32 rows */
    float*                   out_f32_acc,   /* [M, N] FP32 K-slab flush accumulator */
    void*                    out_f16,       /* [M, N] FP16 final output (optional if nullptr) */
    int32_t                  m_tokens,      /* >= 32 */
    int32_t                  k_in,
    int32_t                  n_out,
    void*                    hip_stream);

int32_t dory_gfx906_spts_int8_kslab_regime_b(
    const Dory2SptsCsrEntry* csr_entries,
    const int32_t*           csr_row_ptr,
    const uint8_t*           w_int8_rows,   /* [K, 3076] int8[3072] + fp32 scale */
    float*                   out_f32_acc,   /* [M, N] FP32 K-slab flush accumulator */
    void*                    out_f16,       /* [M, N] FP16 final output (optional if nullptr) */
    int32_t                  m_tokens,      /* >= 32 */
    int32_t                  k_in,
    int32_t                  n_out,
    void*                    hip_stream);

// ============================================================================
// 3. GDP M=3 Wavefront-64 Decode/Verify + TreeWY (N<=16) + Count-Sketch C ABI
// ============================================================================
int32_t dory_gfx906_gdp_m3_decode_verify_sketch(
    const HostStepMeta* d_meta,
    const void*         qkv_raw,      /* [B_bucket, L_tok, 11264] FP16 or BF16 */
    const void*         z_raw,        /* [B_bucket, L_tok, 3072]  FP16 or BF16 */
    const void*         b_raw,        /* [B_bucket, L_tok, 288]   FP16 or BF16 */
    const void*         a_raw,        /* [B_bucket, L_tok, 96]    FP16 or BF16 */
    const void*         conv_w,       /* [11264, 4]               FP16 or BF16 */
    const float*        A_log,        /* [96]  FP32 */
    const float*        dt_bias,      /* [96]  FP32 */
    const void*         norm_w,       /* [3072] FP16 or BF16 */
    void*               conv_state,   /* [max_slots, max_loops, 3, 11264] FP16 or BF16 */
    void*               ssm_state,    /* [max_slots, max_loops, 96, 32, 64] FP32 or FP16 */
    void*               out_y,        /* [B_bucket, L_tok, 3072]  FP16 or BF16 */
    float*              sketch_out,   /* [B_bucket, 256] FP32 (nullptr disables epilogue) */
    float               g_lo,
    float               g_hi,
    int32_t             bucket_batch,
    int32_t             l_tok,
    int32_t             max_loops,
    int32_t             state_fp16_io,
    int32_t             beta_scale2,
    int32_t             io_bf16,
    void*               hip_stream);

int32_t dory_gfx906_gdp_m3_treewy(
    const Dory2GdpTreeDescriptor* d_tree,   /* [B] tree descriptors (N <= 16) */
    const float*                  k_l2,     /* [B, H_k=8, 3*N, 64] L2-resident normalized K */
    const float*                  q_l2,     /* [B, H_k=8, N, 64]   L2-resident scaled Q */
    const float*                  v_in,     /* [B, H_v=96, 3*N, 32] FP32 V */
    const float*                  alpha_in, /* [B, H_v=96, N]       FP32 decay alpha_t */
    const float*                  beta_in,  /* [B, H_v=96, 3*N]     FP32 beta_{t,m} */
    const float*                  z_gate,   /* [B, H_v=96, N, 32]   FP32 pre-SiLU gate (optional) */
    float*                        ssm_state,/* [B, H_v=96, 32, 64]  FP32 in/out state */
    float*                        out_y,    /* [B, H_v=96, N, 32]   FP32 output */
    float*                        sketch_out,/* [B, 256] FP32 Count-Sketch (optional) */
    float                         g_lo,
    float                         g_hi,
    int32_t                       batch,
    int32_t                       max_n,    /* 12 or 16 */
    void*                         hip_stream);

int32_t dory_gfx906_compact_active_slots(
    const int32_t* active_mask,
    uint32_t*      compact_indices,
    int32_t*       compact_count,
    int32_t        bucket_batch,
    void*          hip_stream);

// ============================================================================
// 4. Four-Zone NoPE FlashAttention-2 / FlashDecoding & Co-located SVD-512 C ABI
// ============================================================================
int32_t dory_gfx906_flash_nope_decode(
    const void*                q_f16,        /* [B, H_q=24, D=128] FP16 */
    const Dory2FourZoneKvDesc* d_kv_descs,   /* [B] Four-Zone KV descriptors */
    float*                     ws_o_part,    /* [B, H_q, split_k, D] FP32 partials */
    float*                     ws_m_part,    /* [B, H_q, split_k] FP32 partial max */
    float*                     ws_l_part,    /* [B, H_q, split_k] FP32 partial sumexp */
    void*                      out_f16,      /* [B, H_q=24, D=128] FP16 */
    int32_t                    batch,
    int32_t                    max_kv_len,
    int32_t                    forced_split_k, /* <= 0 uses 60-CU wave scheduler */
    void*                      hip_stream);

int32_t dory_gfx906_flash_nope_prefill_verify(
    const void* q_f16,          /* [B, H_q=24, L_q, D=128] FP16 */
    const void* k_f16,          /* [B, H_kv=8, L_kv, D=128] FP16 (or INT8 when prefill_i8!=0) */
    const void* v_f16,          /* [B, H_kv=8, L_kv, D=128] FP16 */
    const float* k_scales_f32,  /* [B, H_kv=8, L_kv] optional INT8 prefill K scales */
    void*       out_f16,        /* [B, H_q=24, L_q, D=128] FP16 */
    int32_t     batch,
    int32_t     q_len,
    int32_t     kv_len,
    int32_t     causal,
    int32_t     prefill_i8,     /* 0: Br=16,Bc=32 verify; 1: Br=32,Bc=32 INT8 QK^T + FP16 PV */
    void*       hip_stream);

int32_t dory_gfx906_flash_svd512_decode(
    const int8_t*   q_lat_i8,      /* [B, 24, 512] absorbed Q_lat in Q8_0 */
    const uint16_t* q_lat_scales,  /* [B, 24, 16] FP16 group scales (g=32) */
    const int8_t*   c_lat_i8,      /* [B, L_kv, 512] compressed latent KV in Q8_0 */
    const uint16_t* c_lat_scales,  /* [B, L_kv, 16] FP16 group scales (g=32) */
    const int32_t*  kv_lens,       /* [B] sequence lengths */
    float*          ws_o_part,     /* [B, 24, split_k, 512] FP32 partials */
    float*          ws_m_part,     /* [B, 24, split_k] FP32 partial max */
    float*          ws_l_part,     /* [B, 24, split_k] FP32 partial sumexp */
    float*          out_lat_f32,   /* [B, 24, 512] FP32 combined latent output */
    int32_t         batch,
    int32_t         max_kv_len,
    int32_t         forced_split_k,
    void*           hip_stream);

// ============================================================================
// 5. Legacy / Core Exact ReLU^2 Zero-Skipping down_proj (SpUn) C ABI
// ============================================================================
int32_t dory_gfx906_relu2_union_pack_f16(
    const void* z_f16,
    void*       a_packed_f16,
    void*       active_k,
    void*       num_active,
    int32_t     batch,
    int32_t     d_ff,
    void*       hip_stream);

int32_t dory_gfx906_relu2_union_pack_a8(
    const void* z_f16,
    void*       a_packed_i8,
    void*       a_scales_f32,
    void*       active_k,
    void*       num_active,
    int32_t     batch,
    int32_t     d_ff,
    void*       hip_stream);

int32_t dory_gfx906_sp_union_down_proj_f16_dot2(
    const void* a_packed_f16,
    const void* active_k,
    const void* num_active,
    const void* w_down_f16,
    void*       out_f16,
    int32_t     batch,
    int32_t     d_ff,
    int32_t     d_model,
    void*       hip_stream);

int32_t dory_gfx906_sp_union_down_proj_w4a8_dot4(
    const void* a_packed_i8,
    const void* a_scales_f32,
    const void* active_k,
    const void* num_active,
    const void* w_down_q4,      /* [d_ff, d_model/2] packed uint8 (lo=even n, hi=odd n, offset-8 signed) */
    const void* w_scales_f32,   /* [d_model] per-column FP32 dequant scales */
    void*       out_f16,        /* [batch, d_model] FP16 output */
    int32_t     batch,
    int32_t     d_ff,
    int32_t     d_model,
    void*       hip_stream);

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
    void*       hip_stream);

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
    void*       hip_stream);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // DORY_GFX906_ABI_H
