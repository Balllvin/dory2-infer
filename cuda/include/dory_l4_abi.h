#ifndef DORY_L4_ABI_H
#define DORY_L4_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
#endif

// ============================================================================
// Dory 2.0 4B SM89 (NVIDIA L4) Frozen Binary ABI & Architecture Constants
// ============================================================================
// Hardware target: NVIDIA L4 (Ada Lovelace SM89)
//   - 58 SMs, 24 GB GDDR6 (~300 GB/s), 48 MB L2 cache, 72 W TDP
//   - Zero cuBLAS / cuDNN / PyTorch / MLX / ggml in runtime kernels.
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
#define DORY2_TREEWY_MAX_NODES    16

// ContextEMADory2Router (Router v2) canonical constants
#define DORY2_ROUTER_V2_RANK         64
#define DORY2_ROUTER_V2_MAX_CLASSES  4
#define DORY2_ROUTER_V2_HARD_PIN_CTX 32768
#define DORY2_ROUTER_V2_TAIL_WINDOW  32

// LoopConditioning (38 layers = 24 Core + 14 Coda)
#define DORY2_COND_DIM            256
#define DORY2_ADAPTER_RANK        256
#define DORY2_CORE_LUT_ENTRIES    10 /* valid (i, k) pairs: k in 1..4, 0 <= i < k */
#define DORY2_CODA_LUT_ENTRIES    4  /* valid (1.0, k/4) pairs: k in 1..4 */

// SM89 L4 hardware parameters
#define DORY_L4_NUM_SMS           58
#define DORY_L4_L2_BYTES          (48u * 1024u * 1024u)
#define DORY_L4_SPLIT_V_CHUNKS    64
#define DORY_L4_SPLIT_V_WIDTH     2048 /* 64 * 2048 = 131072 = DORY2_VOCAB_SIZE */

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

typedef enum Dory2QuantBackendId {
  DORY2_QUANT_BF16_REF     = 0,
  DORY2_QUANT_MARLIN_W4A16 = 1,
  DORY2_QUANT_FITQ2_W505A8 = 2
} Dory2QuantBackendId;

typedef enum Dory2GraphFamily {
  DORY2_GRAPH_INPUT_G_I  = 0,
  DORY2_GRAPH_CORE_G_R   = 1,
  DORY2_GRAPH_OUTPUT_G_C = 2
} Dory2GraphFamily;

// Exact Dory 2.0 4B 52-layer map (synced 1:1 with specs/dory2_bf16/config.json):
//   Prelude [0..13]:  6 GDP [0,2,4,7,9,11], 6 MLP [1,3,6,8,10,13], 2 GQA [5,12]
//   Core    [14..37]: 11 GDP [14,16,18,21,23,25,28,30,32,35,37], 10 MLP [15,17,20,22,24,27,29,31,34,36], 3 GQA [19,26,33]
//   Coda    [38..51]: 6 GDP [39,41,44,46,48,50], 7 MLP [38,40,43,45,47,49,51], 1 GQA [42]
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

// Frozen 128-byte little-endian checkpoint / runtime contract header.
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
  uint32_t quant_backend_id;       /* [112..115] Dory2QuantBackendId */
  uint32_t vocab_size;             /* [116..119] 131072 */
  uint32_t hidden_size;            /* [120..123] 3072 */
  uint32_t flags;                  /* [124..127] Reserved feature flags */
} Dory2AbiHeader;

// Exact 16-byte aligned TITO (Token-In, Token-Out) serving record.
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
#else
_Static_assert(sizeof(Dory2AbiHeader) == 128, "Dory2AbiHeader MUST be exactly 128 bytes");
_Static_assert(sizeof(TitoTokenRecord) == 16, "TitoTokenRecord MUST be exactly 16 bytes");
#endif

// Fixed-address device-mirrored step metadata patched via async DMA
// into bucketed CUDA Graphs (G_I, G_R, G_C) with zero cudaGraphExecUpdate.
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


// Deterministic MurmurHash3 32-bit finalizer (fmix32) for Axis-1 GDP Count-Sketch (m=256).
// Domain-separated key: ((head << 11) | (row << 6) | col) + 0x9E3779B9u.
// Bucket = h & 255u; Sign = (h & 0x80000000u) ? -1.0f : +1.0f.
#ifdef __CUDACC__
#define DORY2_HD_INLINE __host__ __device__ __forceinline__
#else
#define DORY2_HD_INLINE static inline
#endif

DORY2_HD_INLINE uint32_t dory2_gdp_sketch_mix32_key(uint32_t key) {
  uint32_t h = key + 0x9E3779B9u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return h;
}

DORY2_HD_INLINE uint32_t dory2_gdp_sketch_hash32(uint32_t head, uint32_t row, uint32_t col) {
  const uint32_t key = (head << 11) | (row << 6) | col;
  return dory2_gdp_sketch_mix32_key(key);
}

#undef DORY2_HD_INLINE

static inline Dory2AbiHeader dory2_default_abi_header(void) {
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
  h.quant_backend_id = DORY2_QUANT_FITQ2_W505A8;
  h.vocab_size = DORY2_VOCAB_SIZE;
  h.hidden_size = DORY2_HIDDEN_SIZE;
  h.flags = 0u;
  return h;
}

#ifdef __cplusplus
namespace dory_l4 {

// Deterministic Core FiLM LUT index for valid (loop_idx, k) pairs:
//   k=1: (0,1)->0
//   k=2: (0,2)->1, (1,2)->2
//   k=3: (0,3)->3, (1,3)->4, (2,3)->5
//   k=4: (0,4)->6, (1,4)->7, (2,4)->8, (3,4)->9
constexpr inline int core_lut_index(int loop_idx, int k) noexcept {
  if (k < 1 || k > DORY2_MAX_LOOPS || loop_idx < 0 || loop_idx >= k) {
    return -1;
  }
  return (k * (k - 1)) / 2 + loop_idx;
}

// Deterministic Coda FiLM LUT index for valid (1.0, k/4) pairs: k in 1..4 -> 0..3
constexpr inline int coda_lut_index(int k) noexcept {
  if (k < 1 || k > DORY2_MAX_LOOPS) {
    return -1;
  }
  return k - 1;
}

// SM89 L4 Stream-K / Split-K tile dispatch descriptor for 58 SMs.
struct QuantLinearDispatch {
  int m_tokens;
  int n_out;
  int k_in;
  bool use_fp8_tc;     /* true: SM89 m16n8k32 E4M3 Tensor Core (verify/prefill), false: BF16 decode */
  int split_k;         /* Split-K factor tuned for 58 SMs */
  int stream_k_tiles;  /* Stream-K wave-balanced tile count */
  int tile_m;
  int tile_n;
  int tile_k;
};

struct QuantWeightHandle {
  const void* packed_data;  /* Marlin u32 tiles or FITQ2 input_major streams [K/16, N/16, W] */
  const void* scales;       /* Marlin FP16 group scales or FITQ2 s_row F32 [N] */
  const void* meta;         /* Zero-points / out_signs / in_signs */
  int n_out;
  int k_in;
  int group_size;           /* Marlin group size (e.g. 128) or FITQ2 a8_block_size (128) */
  uint32_t code_id;         /* FITQ2 code enum (fq4, fq5, etc.) or Marlin bit-width */
  float unit_scale;         /* FITQ2 unit scalar (from unit_hex) */
  float centre;             /* FITQ2 codebook centre (c256 / 256.0f) */
};

// Pluggable C++20 linear backend interface (zero cuBLAS dependency).
class IQuantLinearBackend {
 public:
  virtual ~IQuantLinearBackend() = default;
  virtual Dory2QuantBackendId id() const noexcept = 0;
  virtual const char* name() const noexcept = 0;
  virtual QuantLinearDispatch plan(int m_tokens, int n_out, int k_in) const noexcept = 0;
  virtual int gemm_bf16(
      const void* x_bf16,
      const QuantWeightHandle& w,
      void* y_bf16,
      int m_tokens,
      void* workspace,
      size_t workspace_bytes,
      void* cuda_stream) const = 0;
};

// Concrete SM89 W4A16 Marlin backend.
class MarlinW4A16Backend final : public IQuantLinearBackend {
 public:
  Dory2QuantBackendId id() const noexcept override { return DORY2_QUANT_MARLIN_W4A16; }
  const char* name() const noexcept override { return "marlin_w4a16_sm89"; }
  QuantLinearDispatch plan(int m_tokens, int n_out, int k_in) const noexcept override;
  int gemm_bf16(
      const void* x_bf16,
      const QuantWeightHandle& w,
      void* y_bf16,
      int m_tokens,
      void* workspace,
      size_t workspace_bytes,
      void* cuda_stream) const override;
};

// Concrete SM89 FITQ 2.0 (W5.05A8 / fq4..fq6 input_major + FWHT) adapter backend.
class Fitq2AdapterBackend final : public IQuantLinearBackend {
 public:
  Dory2QuantBackendId id() const noexcept override { return DORY2_QUANT_FITQ2_W505A8; }
  const char* name() const noexcept override { return "fitq2_w505a8_sm89"; }
  QuantLinearDispatch plan(int m_tokens, int n_out, int k_in) const noexcept override;
  int gemm_bf16(
      const void* x_bf16,
      const QuantWeightHandle& w,
      void* y_bf16,
      int m_tokens,
      void* workspace,
      size_t workspace_bytes,
      void* cuda_stream) const override;
};

}  // namespace dory_l4
#endif  // __cplusplus

#ifdef __cplusplus
extern "C" {
#endif

// Exact ReLU^2 zero-skipping down_proj (SpUn) C ABI (FP16 inputs/weights, FP32 accumulation).
// Zero host synchronization between Stage 1 and Stage 2 (`num_active` stays on device).
int32_t dory_l4_relu2_union_pack_f16(
    const void* z_f16,
    void*       a_packed_f16,
    void*       active_k,
    void*       num_active,
    int32_t     batch,
    int32_t     d_ff,
    void*       stream);

int32_t dory_l4_sp_union_down_proj_f16(
    const void* a_packed_f16,
    const void* active_k,
    const void* num_active,
    const void* w_down_f16,
    void*       out_f16,
    int32_t     batch,
    int32_t     d_ff,
    int32_t     d_model,
    void*       stream);

int32_t dory_l4_relu2_sparse_down_f16(
    const void* z_f16,
    const void* w_down_f16,
    void*       out_f16,
    void*       a_packed_f16,
    void*       active_k,
    void*       num_active,
    int32_t     batch,
    int32_t     d_ff,
    int32_t     d_model,
    void*       stream);

// M=3 Householder TreeWY speculative tree verification & state reconstruction (FP32).
int32_t dory_l4_m3_treewy_verify_f32(
    const void* s0_f32,          /* [B, 96, 32, 64] FP32 root recurrent state */
    const void* parent_i32,      /* [N] int32 DFS-ordered parents (-1 <= parent[u] < u, N <= 16) */
    const void* q_f32,           /* [B, N, 8, 64] FP32 L2-normed & scaled queries */
    const void* k_f32,           /* [B, N, 3, 8, 64] FP32 L2-normed keys */
    const void* v_f32,           /* [B, N, 3, 96, 32] FP32 values */
    const void* beta_f32,        /* [B, N, 3, 96] FP32 Householder gates (post-sigmoid) */
    const void* log_g_f32,       /* [B, N, 96] FP32 per-node scalar log-decay */
    void*       out_f32,         /* [B, N, 96, 32] FP32 output for every tree node */
    void*       v_tilde_f32,     /* [B, 3*N, 96, 32] FP32 pseudo-values (optional, may be NULL) */
    int32_t     batch,
    int32_t     num_nodes,
    void*       stream);

int32_t dory_l4_m3_treewy_reconstruct_state_f32(
    const void* s0_f32,             /* [B, 96, 32, 64] FP32 root recurrent state */
    const void* v_tilde_f32,        /* [B, 3*N, 96, 32] FP32 pseudo-values from verify */
    const void* k_f32,              /* [B, N, 3, 8, 64] FP32 L2-normed keys */
    const void* log_g_f32,          /* [B, N, 96] FP32 per-node scalar log-decay */
    const void* parent_i32,         /* [N] int32 DFS-ordered parents */
    const void* accepted_nodes_i32, /* [B] int32 accepted node index per batch (-1 = reject all) */
    void*       s_out_f32,          /* [B, 96, 32, 64] FP32 reconstructed state (may alias s0_f32) */
    int32_t     batch,
    int32_t     num_nodes,
    void*       stream);

// ContextEMADory2Router (Router v2) native GPU turn-level depth router (FP16 weights, zero CPU sync).
// Algebraically folded weights (`W_cur = (W0 + W2)*norm_w`, `W_ema = (W1 - W2)*norm_w`) fit in
// ~813 KB FP16 (100% L2-resident on sm_75 & sm_89). O(1) hard-pin fast path when
// `prompt_len >= hard_pin_ctx_tokens` or `is_compaction_turn != 0`.
int32_t dory_l4_router_v2_decide_f16(
    const void* h13_f16,              /* [P, D] FP16 Prelude Layer-13 hidden states on GPU */
    const void* w_proj_f16,           /* [2*(R+C), D] FP16 folded RMSNorm+down+skip weights */
    const void* proj_b_f32,           /* [R+C] FP32 [down_b; skip_b] */
    const void* bn_w_f32,             /* [R] FP32 bottleneck LayerNorm weight */
    const void* bn_b_f32,             /* [R] FP32 bottleneck LayerNorm bias */
    const void* gate_w_f16,           /* [R, R] FP16 gate_proj weight */
    const void* gate_b_f32,           /* [R] FP32 gate_proj bias */
    const void* out_w_f16,            /* [C, R] FP16 out_proj weight */
    const void* depth_values_f32,     /* [C] FP32 depth values (e.g. {2,4}, {1,2,4}, {1,2,3,4}) */
    void*       workspace_f32,        /* [P, 2*(R+C)] FP32 scratch (unused on O(1) hard pin) */
    void*       out_score_f32,        /* [1] FP32 device output: turn difficulty score s_turn */
    void*       out_routed_k_i32,     /* [1] int32 device output: routed K in {1, 2, 4} */
    int32_t     prompt_len,           /* P >= 1 */
    int32_t     d_model,              /* D = 3072 (multiple of 64) */
    int32_t     d_mid,                /* R = 64 (1 <= R <= 64) */
    int32_t     n_classes,            /* C in {2, 3, 4} */
    float       alpha_ema,            /* Causal EMA smoothing factor (default 0.15f) */
    float       rms_eps,              /* RMSNorm & LayerNorm epsilon (default 1e-5f) */
    float       router_tau,           /* Softmax temperature (default 1.0f) */
    float       tail_weight,          /* Tail weight (default 0.65f) */
    int32_t     tail_window,          /* Tail window length (default 32) */
    float       tau_12,               /* K=1 vs K=2 threshold (default 1.75f) */
    float       tau_24,               /* K=2 vs K=4 threshold (default 2.65f) */
    int32_t     hard_pin_ctx_tokens,  /* Hard pin K=4 when prompt_len >= this (default 32768) */
    int32_t     is_compaction_turn,   /* Hard pin K=4 when non-zero */
    void*       stream);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // DORY_L4_ABI_H
