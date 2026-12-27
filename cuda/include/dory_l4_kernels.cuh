#ifndef DORY_L4_KERNELS_CUH
#define DORY_L4_KERNELS_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "dory_l4_abi.h"

namespace dory_l4 {

// ============================================================================
// Shared L2-Pinned Conditioning LUT Descriptor (5.58 MiB total BF16)
// ============================================================================
struct CondFilmLutSlab {
  // Contiguous device allocation of exactly 5,853,184 bytes (5.582 MiB):
  //   film_lut_R : [24][10][3][3072] bf16 = 4,423,680 B
  //   film_lut_O : [14][ 4][3][3072] bf16 = 1,032,192 B
  //   gate_lut_R : [24][10][256]     bf16 =   122,880 B
  //   gate_lut_O : [14][ 4][256]     bf16 =    28,672 B
  //   seam_lut   : [10][ 4][3072]    bf16 =   245,760 B
  static constexpr size_t kFilmRElems = static_cast<size_t>(DORY2_CORE_N) * DORY2_CORE_LUT_ENTRIES * 3 * DORY2_HIDDEN_SIZE;
  static constexpr size_t kFilmOElems = static_cast<size_t>(DORY2_CODA_N) * DORY2_CODA_LUT_ENTRIES * 3 * DORY2_HIDDEN_SIZE;
  static constexpr size_t kGateRElems = static_cast<size_t>(DORY2_CORE_N) * DORY2_CORE_LUT_ENTRIES * DORY2_ADAPTER_RANK;
  static constexpr size_t kGateOElems = static_cast<size_t>(DORY2_CODA_N) * DORY2_CODA_LUT_ENTRIES * DORY2_ADAPTER_RANK;
  static constexpr size_t kSeamElems  = static_cast<size_t>(DORY2_CORE_LUT_ENTRIES) * 4 * DORY2_HIDDEN_SIZE;
  static constexpr size_t kTotalBytes =
      (kFilmRElems + kFilmOElems + kGateRElems + kGateOElems + kSeamElems) * sizeof(__nv_bfloat16);

  void*          base_ptr   = nullptr;
  __nv_bfloat16* film_lut_R = nullptr;
  __nv_bfloat16* film_lut_O = nullptr;
  __nv_bfloat16* gate_lut_R = nullptr;
  __nv_bfloat16* gate_lut_O = nullptr;
  __nv_bfloat16* seam_lut   = nullptr;
};

static_assert(CondFilmLutSlab::kTotalBytes == 5853184u, "LUT slab must be exact 5.58 MiB (5,853,184 B)");

// ============================================================================
// SoA Paged Q8_0 Keys + Q4_0 Values KV Cache Descriptor (PAGE_SIZE = 16)
// ============================================================================
struct PagedKvQ84Pool {
  // SoA layout per physical page (128B/64B/16B aligned for cp.async):
  //   k_q8     : [num_pages, n_kv_heads(8), PAGE_SIZE(16), head_dim(128)] int8  (128B/tok-head)
  //   k_scale  : [num_pages, n_kv_heads(8), PAGE_SIZE(16), 4]            half  (1 group/32 elems, 128B/page-head)
  //   v_q4     : [num_pages, n_kv_heads(8), PAGE_SIZE(16), head_dim/2(64)] uint8 (64B/tok-head)
  //   v_scale  : [num_pages, n_kv_heads(8), PAGE_SIZE(16), 4]            half  (1 group/32 elems, 128B/page-head)
  int8_t*  k_q8    = nullptr;
  __half*  k_scale = nullptr;
  uint8_t* v_q4    = nullptr;
  __half*  v_scale = nullptr;
  int32_t  num_pages = 0;

  // Transient BF16 scratch for kv_mode == DORY2_KV_LAST_LOOP when L_tok > 1 (RAW guard).
  __nv_bfloat16* transient_k_bf16 = nullptr;
  __nv_bfloat16* transient_v_bf16 = nullptr;
  int32_t        transient_max_tokens = 0;
};

// ============================================================================
// GDP M=3 SM89 Launch Wrappers (gdp_m3_sm89.cu)
// ============================================================================
cudaError_t launch_gdp_m3_decode_verify(
    const HostStepMeta* d_meta,
    const __nv_bfloat16* qkv_raw,      /* [B_bucket, L_tok, 11264] in [v, k, q] order */
    const __nv_bfloat16* z_raw,        /* [B_bucket, L_tok, 3072] */
    const __nv_bfloat16* b_raw,        /* [B_bucket, L_tok, 288] */
    const __nv_bfloat16* a_raw,        /* [B_bucket, L_tok, 96] */
    const __nv_bfloat16* conv_w,       /* [11264, 4] */
    const float*         A_log,        /* [96] */
    const float*         dt_bias,      /* [96] */
    const __nv_bfloat16* norm_w,       /* [3072] */
    __nv_bfloat16*       conv_state,   /* [max_slots, max_loops, 3, 11264] */
    void*                ssm_state,    /* [max_slots, max_loops, 96, 32, 64] FP32 or BF16 */
    __nv_bfloat16*       out_y,        /* [B_bucket, L_tok, 3072] */
    int32_t              bucket_batch,
    int32_t              l_tok,
    int32_t              max_loops,
    bool                 state_bf16_io,
    bool                 beta_scale2,
    cudaStream_t         stream);

cudaError_t launch_gdp_m3_decode_verify_sketch(
    const HostStepMeta*  d_meta,
    const __nv_bfloat16* qkv_raw,      /* [B_bucket, L_tok, 11264] in [v, k, q] order */
    const __nv_bfloat16* z_raw,        /* [B_bucket, L_tok, 3072] */
    const __nv_bfloat16* b_raw,        /* [B_bucket, L_tok, 288] */
    const __nv_bfloat16* a_raw,        /* [B_bucket, L_tok, 96] */
    const __nv_bfloat16* conv_w,       /* [11264, 4] */
    const float*         A_log,        /* [96] */
    const float*         dt_bias,      /* [96] */
    const __nv_bfloat16* norm_w,       /* [3072] */
    __nv_bfloat16*       conv_state,   /* [max_slots, max_loops, 3, 11264] */
    void*                ssm_state,    /* [max_slots, max_loops, 96, 32, 64] FP32 or BF16 */
    __nv_bfloat16*       out_y,        /* [B_bucket, L_tok, 3072] */
    float*               sketch_out,   /* [B_bucket, 256] FP32 Count-Sketch accumulator (nullable) */
    float                g_lo,         /* Lower bound of medium-horizon retention g (default 0.99f) */
    float                g_hi,         /* Upper bound of medium-horizon retention g (default 0.997f) */
    int32_t              bucket_batch,
    int32_t              l_tok,
    int32_t              max_loops,
    bool                 state_bf16_io,
    bool                 beta_scale2,
    cudaStream_t         stream);

cudaError_t launch_compact_active_slots(
    const int32_t* active_mask,
    uint32_t*      compact_indices,
    int32_t*       compact_count,
    int32_t        bucket_batch,
    cudaStream_t   stream);

cudaError_t launch_gdp_m3_chunked_wy_prefill(
    const float*   v_conv,   /* [B, T, 3, 96, 32] */
    const float*   k_conv,   /* [B, T, 3, 8, 64] (L2-normed) */
    const float*   q_conv,   /* [B, T, 8, 64]    (L2-normed * 1/sqrt(64)) */
    const float*   beta_in,  /* [B, T, 3, 96] */
    const float*   log_g,    /* [B, T, 96] (applied ONLY on m=0 sub-token) */
    float*         ssm_state,/* [B, 96, 32, 64] in/out */
    float*         out_o,    /* [B, T, 96, 32] */
    int32_t        batch,
    int32_t        seq_len,
    cudaStream_t   stream);

// ============================================================================
// Conditioning FiLM + LoRA + Seam Launch Wrappers (cond_film_lora.cu)
// ============================================================================
cudaError_t init_cond_film_lut_slab(CondFilmLutSlab* slab, cudaStream_t stream);
cudaError_t pin_cond_luts_in_l2(const CondFilmLutSlab& slab, cudaStream_t stream);
cudaError_t destroy_cond_film_lut_slab(CondFilmLutSlab* slab);

cudaError_t launch_build_cond_luts(
    const __nv_bfloat16* cond_vecs_core, /* [10, 256] */
    const __nv_bfloat16* cond_vecs_coda, /* [4, 256] */
    const __nv_bfloat16* gamma_w_core,   /* [24, 3072, 256] */
    const __nv_bfloat16* gamma_b_core,   /* [24, 3072] */
    const __nv_bfloat16* beta_w_core,    /* [24, 3072, 256] */
    const __nv_bfloat16* beta_b_core,    /* [24, 3072] */
    const __nv_bfloat16* gate_w_core,    /* [24, 3072, 256] */
    const __nv_bfloat16* gate_b_core,    /* [24, 3072] */
    const __nv_bfloat16* agate_w_core,   /* [24, 256, 256] */
    const __nv_bfloat16* agate_b_core,   /* [24, 256] */
    CondFilmLutSlab      slab,
    cudaStream_t         stream);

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
    __nv_bfloat16*       film_lut_out,
    __nv_bfloat16*       gate_lut_out,
    int32_t              n_layers,
    int32_t              n_lut,
    cudaStream_t         stream);

cudaError_t launch_rmsnorm_film_lora_down(
    const HostStepMeta*  d_meta,
    const __nv_bfloat16* x_in,         /* [M, 3072] */
    const __nv_bfloat16* rms_w,        /* [3072] */
    const __nv_bfloat16* film_lut,     /* [N_LUT, 3, 3072] for this layer */
    const __nv_bfloat16* gate_lut,     /* [N_LUT, 256] for this layer */
    const __nv_bfloat16* down_proj_w,  /* [256, 3072] */
    __nv_bfloat16*       y_film_out,   /* [M, 3072] */
    __nv_bfloat16*       h_rank_out,   /* [M, 256] = down_proj(y_film) * ag */
    int32_t              m_tokens,
    float                rms_eps,
    bool                 gate_post_b,
    cudaStream_t         stream);

cudaError_t launch_lora_up_add_seam_epilogue(
    const HostStepMeta*  d_meta,
    const __nv_bfloat16* x_res,        /* [M, 3072] residual input */
    const __nv_bfloat16* mixer_out,    /* [M, 3072] mixer output */
    const __nv_bfloat16* h_rank,       /* [M, 256] */
    const __nv_bfloat16* up_proj_w,    /* [3072, 256] */
    const __nv_bfloat16* film_lut,     /* [N_LUT, 3, 3072] (slice 2 = gate+1) */
    const __nv_bfloat16* prev_state,   /* [M, 3072] s_{i-1} */
    const __nv_bfloat16* beta_state,   /* [M, 3072] */
    const __nv_bfloat16* seam_lut,     /* [10, 4, 3072] (slice 3 = exit_g) */
    __nv_bfloat16*       out_state,    /* [M, 3072] */
    int32_t              m_tokens,
    bool                 apply_seam,
    cudaStream_t         stream);

// ============================================================================
// NoPE FA2 Q8_0/Q4_0 Paged KV Launch Wrappers (nope_fa2_q84.cu)
// ============================================================================
cudaError_t launch_kv_quantize_write_q84(
    const HostStepMeta*  d_meta,
    const __nv_bfloat16* k_in,         /* [B, L_tok, 8, 128] */
    const __nv_bfloat16* v_in,         /* [B, L_tok, 8, 128] */
    PagedKvQ84Pool       pool,
    int32_t              bucket_batch,
    int32_t              l_tok,
    bool                 commit_to_paged,
    cudaStream_t         stream);

cudaError_t launch_nope_fa2_q84_decode(
    const HostStepMeta*  d_meta,
    const __nv_bfloat16* q_in,         /* [B, 24, 128] */
    PagedKvQ84Pool       pool,
    float*               split_o,      /* [B, 24, max_splits, 128] */
    float*               split_m,      /* [B, 24, max_splits] */
    float*               split_l,      /* [B, 24, max_splits] */
    __nv_bfloat16*       out_o,        /* [B, 24, 128] */
    int32_t              bucket_batch,
    int32_t              max_splits,
    bool                 has_shared_prefix,
    cudaStream_t         stream);

// ============================================================================
// TITO Split-V Sampler + Zero-Copy DLPack Ring Slab (tito_dlpack.cu)
// ============================================================================
struct SplitVPartial {
  float   max_l;
  float   sum_exp;
  float   sum_l_exp;
  float   best_gumbel;
  int32_t best_tok;
  int32_t pad;
};

cudaError_t launch_tito_split_v_sample(
    const HostStepMeta*  d_meta,
    const __nv_bfloat16* logits_bf16,   /* [B, 131072] */
    SplitVPartial*       partials,      /* [B, 64] */
    TitoTokenRecord*     ring_slab,     /* [ring_capacity, B_max] */
    int32_t              ring_write_idx,
    int32_t              bucket_batch,
    const uint8_t*       exec_depths,   /* [B] */
    cudaStream_t         stream);

// ============================================================================
// Exact ReLU^2 Zero-Skipping Union down_proj (relu2_sparse_down.cu)
// ============================================================================
cudaError_t launch_relu2_union_pack_f16(
    const __half* z_f16,         /* [B, d_ff] FP16 pre-activations */
    __half*       a_packed_f16,  /* [B, d_ff] scratch; writes [B, K_act] */
    int32_t*      active_k,      /* [d_ff] int32; writes active_k[0..K_act-1] */
    int32_t*      num_active,    /* [1] int32 device scalar K_act */
    int32_t       batch,
    int32_t       d_ff,
    cudaStream_t  stream);

cudaError_t launch_sp_union_down_proj_f16(
    const __half*  a_packed_f16, /* [B, K_act] FP16 packed ReLU^2 activations */
    const int32_t* active_k,     /* [K_act] int32 active neuron indices */
    const int32_t* num_active,   /* [1] int32 device scalar K_act */
    const __half*  w_down_f16,   /* [d_ff, d_model] FP16 transposed down_proj weights */
    __half*        out_f16,      /* [B, d_model] FP16 output */
    int32_t        batch,
    int32_t        d_ff,
    int32_t        d_model,
    cudaStream_t   stream);

cudaError_t launch_relu2_sparse_down_f16(
    const __half* z_f16,         /* [B, d_ff] FP16 pre-activations */
    const __half* w_down_f16,    /* [d_ff, d_model] FP16 transposed down_proj weights */
    __half*       out_f16,       /* [B, d_model] FP16 output */
    __half*       a_packed_f16,  /* [B, d_ff] FP16 scratch */
    int32_t*      active_k,      /* [d_ff] int32 scratch */
    int32_t*      num_active,    /* [1] int32 device scalar scratch */
    int32_t       batch,
    int32_t       d_ff,
    int32_t       d_model,
    cudaStream_t  stream);

// ============================================================================
// M=3 Householder TreeWY Speculative Tree Verification (m3_treewy_sm89.cu)
// ============================================================================
cudaError_t launch_m3_treewy_verify_f32(
    const float*   s0,           /* [B, 96, 32, 64] FP32 root recurrent state */
    const int32_t* parent,       /* [N] int32 DFS-ordered parent indices (N <= 16) */
    const float*   q,            /* [B, N, 8, 64] FP32 L2-normed & scaled queries */
    const float*   k,            /* [B, N, 3, 8, 64] FP32 L2-normed keys */
    const float*   v,            /* [B, N, 3, 96, 32] FP32 values */
    const float*   beta,         /* [B, N, 3, 96] FP32 Householder gates (post-sigmoid) */
    const float*   log_g,        /* [B, N, 96] FP32 per-node scalar log-decay */
    float*         out,          /* [B, N, 96, 32] FP32 outputs for all N tree nodes */
    float*         v_tilde,      /* [B, 3*N, 96, 32] FP32 pseudo-values (optional, may be null) */
    int32_t        batch,
    int32_t        num_nodes,
    cudaStream_t   stream);

cudaError_t launch_m3_treewy_reconstruct_state_f32(
    const float*   s0,             /* [B, 96, 32, 64] FP32 root recurrent state */
    const float*   v_tilde,        /* [B, 3*N, 96, 32] FP32 pseudo-values from verify */
    const float*   k,              /* [B, N, 3, 8, 64] FP32 L2-normed keys */
    const float*   log_g,          /* [B, N, 96] FP32 per-node scalar log-decay */
    const int32_t* parent,         /* [N] int32 DFS-ordered parent indices */
    const int32_t* accepted_nodes, /* [B] int32 accepted node index per batch (-1 = reject all) */
    float*         s_out,          /* [B, 96, 32, 64] FP32 output state (may alias s0) */
    int32_t        batch,
    int32_t        num_nodes,
    cudaStream_t   stream);

// ============================================================================
// ContextEMADory2Router (Router v2) Native GPU Turn Router (router_v2_sm89.cu)
// ============================================================================
cudaError_t launch_router_v2_decide_f16(
    const __half* h13_f16,
    const __half* w_proj_f16,
    const float*  proj_b_f32,
    const float*  bn_w_f32,
    const float*  bn_b_f32,
    const __half* gate_w_f16,
    const float*  gate_b_f32,
    const __half* out_w_f16,
    const float*  depth_values_f32,
    float*        workspace_f32,
    float*        out_score_f32,
    int32_t*      out_routed_k_i32,
    int32_t       prompt_len,
    int32_t       d_model,
    int32_t       d_mid,
    int32_t       n_classes,
    float         alpha_ema,
    float         rms_eps,
    float         router_tau,
    float         tail_weight,
    int32_t       tail_window,
    float         tau_12,
    float         tau_24,
    int32_t       hard_pin_ctx_tokens,
    int32_t       is_compaction_turn,
    cudaStream_t  stream);

}  // namespace dory_l4

#endif  // DORY_L4_KERNELS_CUH
