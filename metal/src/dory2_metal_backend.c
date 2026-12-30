#define _DARWIN_C_SOURCE 1

#include "dory2_metal_backend.h"
#include "dory2_config.h"
#include "dory2_fitq.h"
#include "dory2_kvrot.h"
#include "dory2_lora.h"
#include "dory2_router.h"
#include "dory2_safetensors.h"

#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* --------------------------------------------------------------------------
 * Pure-C11 + Metal 4 Backend for NVIDIA-Nemotron-Labs-Dory2.0-4B (M5 Pro)
 * Loads .d2pk, .gguf (exact GGUF name mapping + zero-copy wrap), OR
 * single/sharded .safetensors (BF16/F16/F32, W4A16_NVFP4, MXFP8).
 * Applies optional runtime --lora-adapter without mutating base weights.
 * Supports per_loop, last_loop, and asym_loop (Q8_0 prelude/coda/L1 +
 * BF16 N_sink=32 sinks + rotated Q4_0 L2..4) plus FP32 GDP state.
 * -------------------------------------------------------------------------- */

typedef struct d2_wview_lora {
    bool               present;
    dory2_metal_buf_t *a;
    dory2_metal_buf_t *b;
    uint32_t           rank;
    dory2_dtype_t      dt_a;
    dory2_dtype_t      dt_b;
    float              scale;
} d2_wview_lora_t;

typedef struct d2_wview {
    dory2_metal_buf_t *buf;
    size_t             off;
    dory2_metal_buf_t *scale_buf; /* NVFP4 F8_E4M3 / MXFP8 U8 scales */
    size_t             scale_off;
    float              ws2;       /* NVFP4 global tensor scale */
    dory2_dtype_t      dtype;
    uint64_t           n_bytes;
    uint64_t           rows;
    uint64_t           cols;
    bool               present;
    uint8_t            lora_mask; /* bit i set iff lora[i].present */
    d2_wview_lora_t    lora[DORY2_MAX_LORA_ADAPTERS];
    /* FITQ 2.0 per-tensor view (packed / plain8 / int8row) */
    bool               is_fitq;
    dory2_fitq_kind_t  fitq_kind;
    dory2_fitq_code_t  fitq_code;
    float              fitq_unit;
    float              fitq_centre;
    uint32_t           fitq_rot_in;
    uint32_t           fitq_rot_out;
    dory2_metal_buf_t *fitq_srow_buf;
    size_t             fitq_srow_off;
    dory2_metal_buf_t *fitq_sin_buf;
    size_t             fitq_sin_off;
    dory2_metal_buf_t *fitq_sout_buf;
    size_t             fitq_sout_off;
} d2_wview_t;

typedef struct d2_fitq_x_cache {
    bool               valid;
    dory2_metal_buf_t *src_buf;
    size_t             src_off;
    dory2_metal_buf_t *sin_buf;
    size_t             sin_off;
    dory2_metal_buf_t *dst_buf;
    dory2_metal_buf_t *dst_scale;
    dory2_metal_buf_t *dst_suma;
    uint32_t           M, K, rot_in, act_mode, a8_bs;
} d2_fitq_x_cache_t;

typedef struct d2_sh_fill_args { uint32_t n_elems; float val_f32; int32_t val_i32; uint32_t _pad; } d2_sh_fill_args_t;
typedef struct d2_sh_embed_args { uint32_t n_tokens, hidden_size, vocab_size, dtype; } d2_sh_embed_args_t;
typedef struct d2_sh_norm_args { uint32_t n_rows, dim; float eps, scale; } d2_sh_norm_args_t;
typedef struct d2_sh_act_args { uint32_t n_elems; float scale; uint32_t _p0, _p1; } d2_sh_act_args_t;
typedef struct d2_sh_kv_store_args {
    uint32_t n_tokens, n_q_heads, n_kv_heads, head_dim, kv_quant, kv_slot, kv_n_slots, block_tokens;
    uint32_t write_kv, use_rope, has_q_norm, has_k_norm, use_kv_rot, has_rot_signs;
    float    rms_eps, rope_theta;
    uint32_t use_stash, n_sink, sink_is_f16, tail_pos_offset;
} d2_sh_kv_store_args_t;
typedef struct d2_sh_gn_args { uint32_t n_tokens, value_dim, group_size; float eps; } d2_sh_gn_args_t;
typedef struct d2_sh_seam_args { uint32_t n_tokens, hidden_size, t_gt_0; float eps; } d2_sh_seam_args_t;
typedef struct d2_sh_gemv_args { uint32_t M, N, K, dtype, relu2_out, out_f16; float ws2; uint32_t _p1; } d2_sh_gemv_args_t;
typedef struct d2_sh_lora_args {
    uint32_t M, in_dim, out_dim, rank;
    float    scale;
    uint32_t use_mask, use_gate, x_is_f16, out_is_f16, b_transposed, _pad0, _pad1;
} d2_sh_lora_args_t;
typedef struct d2_sh_argmax_args { uint32_t M, V, K, dtype, n_blocks; float ws2; uint32_t _p1, _p2; } d2_sh_argmax_args_t;
typedef struct d2_sh_sample_cfg { float inv_temp, top_p, min_p; uint32_t top_k, seed_lo, seed_hi, _p0, _p1; } d2_sh_sample_cfg_t;
typedef struct d2_sh_sample_args { uint32_t M, V, _p0, _p1; } d2_sh_sample_args_t;
typedef struct d2_sh_fa_args {
    uint32_t n_q_tokens, n_q_heads, n_kv_heads, head_dim, kv_quant, kv_slot, kv_n_slots, block_tokens;
    uint32_t n_splits, use_tree_mask, tree_pos0, use_kv_rot, has_rot_signs;
    float    scale;
    uint32_t n_sink, sink_is_f16;
} d2_sh_fa_args_t;
typedef struct d2_sh_gdp_ckpt_args { uint32_t n_elems, src_off, dst_off, _p; } d2_sh_gdp_ckpt_args_t;
typedef struct d2_sh_gdp_batch_args {
    uint32_t seq_tok_len, n_seqs, conv_dim, v_dim, k_dim, q_dim;
    uint32_t gdp_layer_slot, gdp_n_slots, update_state;
    uint32_t num_v_heads, num_k_heads, num_householder, state_is_bf16;
    float    l2norm_eps, qk_scale, softplus_thresh;
    uint32_t snap_off, snap_count, conv_state_len, chain_offset;
} d2_sh_gdp_batch_args_t;
typedef struct d2_sh_gdp_wy_args {
    uint32_t seq_tok_len, tok_off, slab_toks, conv_dim, v_dim, k_dim;
    uint32_t gdp_layer_slot, gdp_n_slots, slot_id, update_state;
    uint32_t num_v_heads, num_k_heads, num_householder, state_is_bf16;
    float    l2norm_eps, qk_scale, softplus_thresh;
    uint32_t _pad0;
} d2_sh_gdp_wy_args_t;
#define D2_GDP_WY_BYTES 14204928u
typedef struct d2_sh_gdp_proj6_args {
    uint32_t K, Nz, Nv, Nk, Nq, Nb, Na, _pad;
} d2_sh_gdp_proj6_args_t;
typedef struct d2_sh_attn_qkv_args {
    uint32_t K, Nq, Nk, Nv;
} d2_sh_attn_qkv_args_t;

typedef struct d2_layer_cond_bufs {
    dory2_metal_buf_t *scale;
    dory2_metal_buf_t *shift;
    dory2_metal_buf_t *adapter_gate;
    dory2_metal_buf_t *gate;
} d2_layer_cond_bufs_t;

typedef struct d2_layer_weights {
    uint8_t    kind;
    dory2_metal_buf_t *norm_f32;
    d2_wview_t z_proj, v_proj, k_proj, q_proj, b_proj, a_proj, out_proj;
    dory2_metal_buf_t *conv_w_f32, *a_log_f32, *dt_bias_f32, *gdp_norm_f32;
    d2_wview_t attn_q, attn_k, attn_v, attn_o;
    d2_wview_t mlp_up, mlp_down;
    d2_wview_t ad_down, ad_up;
    d2_layer_cond_bufs_t cond;
} d2_layer_weights_t;

typedef struct d2_backed_buf {
    dory2_metal_buf_t *mtl;
    void              *base_ptr;
    size_t             page_len;
    size_t             payload_off; /* page-aligned start of payload for PROT_NONE offload */
    int                fd;
} d2_backed_buf_t;

#define D2_PREFIX_SNAP_MAX 16u

typedef struct d2_prefix_snap {
    bool             valid;
    bool             in_l2;
    dory2_hash128_t  key;
    uint32_t         len;
    uint32_t         loops;
    int32_t          lora_id;
    dory2_kv_mode_t  kv_mode;
    dory2_kv_quant_t kv_quant;
    uint64_t         lru_tick;
    size_t           ssm_bytes;
    size_t           conv_bytes;
    size_t           sink_bytes;
    uint8_t         *ssm_data;
    uint8_t         *conv_data;
    uint8_t         *k_sink_data;
    uint8_t         *v_sink_data;
    dory2_token_t   *tokens;
} d2_prefix_snap_t;

typedef struct d2_sf_entry {
    dory2_hash128_t key;
    uint32_t        min_prio;
    uint32_t        leader_slot;
    uint32_t        snap_len;
    bool            active;
    pthread_cond_t  cv;
} d2_sf_entry_t;

typedef enum d2_prof_cat {
    D2_PROF_EMBED = 0,
    D2_PROF_NORM,
    D2_PROF_GDP_PROJ,
    D2_PROF_GDP_REC,
    D2_PROF_FA_KV,
    D2_PROF_MLP_UP,
    D2_PROF_MLP_DOWN,
    D2_PROF_LOOP_SEAM,
    D2_PROF_LM_HEAD,
    D2_PROF_FITQ_FWHT_IN,
    D2_PROF_FITQ_MM,
    D2_PROF_FITQ_FWHT_OUT,
    D2_PROF_N
} d2_prof_cat_t;

struct dory2_mac_backend {
    dory2_mac_cfg_t       cfg;
    dory2_geom_t          geom;
    dory2_metal_ctx_t    *metal;
    dory2_tokenizer_t    *tok;
    dory2_metrics_t      *metrics;
    dory2_kv_pool_t      *kv_pool;
    dory2_kv_rot_t        kv_rot;
    bool                  kv_rot_offline;
    dory2_asym_kv_meta_t  asym_meta;
    dory2_lora_adapter_t *loras[DORY2_MAX_LORA_ADAPTERS];
    char                  lora_names[DORY2_MAX_LORA_ADAPTERS][DORY2_LORA_NAME_MAX];
    uint64_t              lora_hashes[DORY2_MAX_LORA_ADAPTERS];
    uint32_t              n_loras;
    int32_t               default_lora_id; /* -1 = base model, else index of "default" adapter */
    dory2_router_t       *router;
    dory2_sdl_probe_t    *sdl_probe;
    dory2_token_t         sdl_think_close_id;
    dory2_ngram_ctx_t    *ngram;
    dory2_spec_metrics_t  spec_metrics;
    dory2_spec_ctrl_t     spec_ctrl;
    float                *spec_v_logits;
    float                *spec_draft_logits;
    size_t                spec_v_logits_cap;
    size_t                spec_draft_logits_cap;
    pthread_mutex_t       mu;
    bool                  offloaded;
    bool                  prefer_nax_db;
    bool                  prefer_nax_tg16;
    bool                  prefer_nax_m128;
    bool                  prefer_m4_sk;
    bool                  prefer_persist;
    bool                  prefer_lm_m4;
    bool                  prefer_fa_nax;
    bool                  prefer_ngram_hybrid;
    bool                  prefer_gdp_wy;
    bool                  prefer_fused_m1;
    bool                  prefer_adaptive_gamma;
    uint32_t              gdp_rec_mode; /* 0=legacy, 1=1r, 2=2r (default) */
    bool                  profile_ops;
    bool                  warned_loopcd;
    dory2_metal_buf_t    *s_loopcd_early;
    float                *loopcd_h_early;
    float                *loopcd_h_final;
    size_t                loopcd_buf_cap;

    /* Scheduler */
    pthread_mutex_t       sched_mu;
    pthread_cond_t        sched_cv;
    pthread_t             sched_thread;
    bool                  sched_running;
    bool                  sched_stop;
    struct d2_sched_req  *pend_head;
    struct d2_sched_req  *pend_tail;
    struct d2_batch_slot *live_slots;
    uint32_t              n_live_slots;
    uint64_t              singleflight_hits;
    d2_sf_entry_t         sf_table[32];
    d2_prefix_snap_t      prefix_snaps[D2_PREFIX_SNAP_MAX];
    uint64_t              snap_lru_clock;
    uint64_t              snap_ram_used;
    uint64_t              snap_ram_budget;

    /* Loaded backing files */
    dory2_pack_file_t    *pf;
    dory2_gguf_file_t    *gf;
    dory2_st_file_t      *sf;
    dory2_fitq_file_t    *ff;
    d2_backed_buf_t       shard_bufs[DORY2_FITQ_MAX_SHARDS];
    uint32_t              n_shard_bufs;
    uint32_t              fitq_gemv_act_mode; /* 0=f16 (A16), 1=f32, 2=i8 (A8) */
    uint32_t              fitq_gemm_act_mode; /* 0=f16 (A16), 1=f32, 2=i8 (A8) */
    uint32_t              fitq_nax_min_m;     /* DORY2_FITQ_NAX_MIN_M (default 4) */
    uint32_t              fitq_rot128_min_n;  /* DORY2_FITQ_ROT128_MIN_N (default 9216) */
    bool                  fitq_use_m128;      /* DORY2_FITQ_M128 (default false) */
    bool                  fitq_use_fused;     /* DORY2_FITQ_FUSED (default true) */
    d2_fitq_x_cache_t     fitq_xc;
    dory2_metal_cmd_t   **prof_cmd_p;
    dory2_metal_enc_t   **prof_enc_p;
    d2_prof_cat_t        *prof_cat_p;
    double               *prof_ms_p;
    uint32_t              prof_fwht_calls;
    uint32_t              prof_fwht_hits;
    dory2_metal_buf_t   **owned_bufs;
    size_t                n_owned_bufs, cap_owned_bufs;
    uint64_t              model_compat_hash;

    /* Model weights */
    d2_wview_t            embed_tokens;
    d2_wview_t            lm_head;
    dory2_metal_buf_t    *norm_f_f32;
    dory2_metal_buf_t    *seam_entry_norm_f32;
    dory2_metal_buf_t    *seam_entry_scale;
    dory2_metal_buf_t    *seam_entry_shift;
    dory2_metal_buf_t    *seam_input_mix;
    dory2_metal_buf_t    *seam_exit_gate;
    dory2_metal_buf_t    *state_base_alpha;
    d2_wview_t            state_proj;
    dory2_metal_buf_t    *state_proj_bias;
    d2_layer_weights_t    layers[DORY2_MAX_LAYERS];

    /* Runtime device pools */
    uint32_t              max_ctx;
    uint32_t              n_phys_blocks;
    uint32_t              kv_n_slots;
    uint32_t              q8_kv_n_slots;
    uint32_t              q4_kv_n_slots;
    uint32_t              draft_kv_n_slots;
    uint32_t              max_slots;
    uint32_t              bt_stride;
    uint32_t              gdp_n_slots;
    uint32_t              draft_gdp_n_slots;
    uint64_t              weight_bytes;
    dory2_metal_buf_t    *k_data, *k_scales, *v_data, *v_scales;
    dory2_metal_buf_t    *k_q8_data, *k_q8_scales, *v_q8_data, *v_q8_scales;
    dory2_metal_buf_t    *k_sink_bf16, *v_sink_bf16;
    dory2_metal_buf_t    *draft_k_data, *draft_k_scales, *draft_v_data, *draft_v_scales;
    dory2_metal_buf_t    *gdp_ssm, *gdp_conv;
    uint32_t              gdp_snap_cap;
    dory2_metal_buf_t    *gdp_ssm_snap, *gdp_conv_snap;
    dory2_metal_buf_t    *draft_gdp_ssm, *draft_gdp_conv;
    dory2_metal_buf_t    *draft_gdp_ssm_snap, *draft_gdp_conv_snap;
    dory2_metal_buf_t    *rot_signs_buf;
    dory2_metal_buf_t    *all_ones_mask;
    dory2_metal_buf_t    *dummy_buf;

    /* Scratch buffers (max_m for prefill chunks, max_logits_m <= max_m for batch decode,
     * lm_chunk_m <= 64 caps s_logits at <= 32 MiB while trunk runs full batch in 1 weight read). */
    uint32_t              max_m;
    uint32_t              max_logits_m;
    uint32_t              lm_chunk_m;
    uint32_t             *host_bt_arr;
    int32_t              *host_pos_arr;
    uint32_t             *host_kvl_arr;
    uint32_t             *host_loop_row_arr;
    dory2_metal_buf_t    *s_toks, *s_pos, *s_bt_off, *s_kv_len, *s_block_table, *s_slot_ids, *s_loop_row_ids;
    dory2_metal_buf_t    *s_h_in, *s_state, *s_loop_in, *s_x, *s_y, *s_y_f16;
    dory2_metal_buf_t    *s_ad_r, *s_ad_r_f16, *s_ad_out, *s_sp_out, *s_lora_mid;
    dory2_metal_buf_t    *s_mlp_h, *s_mlp_h_f16;
    dory2_metal_buf_t    *s_q, *s_k, *s_v, *s_q_f16, *s_attn_o, *s_attn_o_f16, *s_attn_sm;
    dory2_metal_buf_t    *s_gdp_z, *s_gdp_v, *s_gdp_k, *s_gdp_q, *s_gdp_b, *s_gdp_a;
    dory2_metal_buf_t    *s_gdp_conv_out, *s_gdp_o, *s_gdp_o_f16, *s_gdp_wy;
    dory2_metal_buf_t    *s_logits, *s_lm_val, *s_lm_idx, *s_lm_tok, *s_samp_cfg, *s_samp_prob;
    dory2_metal_buf_t    *s_anc_masks, *s_kv_stash;
    dory2_metal_buf_t    *s_fitq_x, *s_fitq_xscale, *s_fitq_xsuma;
    dory2_metal_buf_t    *s_fitq_xscale2, *s_fitq_xsuma2;

    /* Compiled pipelines */
    dory2_metal_pipe_t *p_fill_f32, *p_embed, *p_rmsnorm_f16, *p_adaln, *p_res_rmsnorm_adaln;
    dory2_metal_pipe_t *p_mul_gate_f16, *p_gated_res_add, *p_seam, *p_state_upd_bias;
    dory2_metal_pipe_t *p_adaln_idx, *p_res_rmsnorm_adaln_idx, *p_mul_gate_f16_idx, *p_gated_res_add_idx, *p_seam_idx, *p_state_upd_bias_idx;
    dory2_metal_pipe_t *p_add_f32, *p_add_f16, *p_relu2_f16, *p_cast_f16, *p_gn_silu;
    dory2_metal_pipe_t *p_kv_store, *p_kv_store_asym, *p_fa_dec, *p_fa_dec_gqa3, *p_fa_dec_gqa3_sink, *p_fa_prefill_gqa3, *p_fa_prefill_gqa3_nax_f16, *p_fa_red, *p_fa_red_f16;
    dory2_metal_pipe_t *p_gemv_m1, *p_gemv_smalln_m1, *p_gemv_q4_smalln_m1, *p_gemv_q8_smalln_m1, *p_gemv_bf16_smalln_m1;
    dory2_metal_pipe_t *p_loop_ad_up_q4_m1, *p_loop_ad_up_q8_m1, *p_loop_ad_up_bf16_m1;
    dory2_metal_pipe_t *p_gdp_proj6_q4_m1, *p_attn_qkv_q4_m1;
    dory2_metal_pipe_t *p_gemv_q4_m1, *p_gemv_q4_m1_r4, *p_gemv_q8_m1, *p_gemv_q8_m1_r4, *p_gemv_bf16_m1, *p_gemv_bf16_m1_r4;
    dory2_metal_pipe_t *p_gemv_q4k_m1, *p_gemv_q6k_m1, *p_gemv_nvfp4_m1, *p_gemv_mxfp8_m1;
    dory2_metal_pipe_t *p_gemv_m4, *p_gemv_m8, *p_gemv_m16;
    dory2_metal_pipe_t *p_gemv_q4_m4, *p_gemv_q4_m8, *p_gemv_q4_m16;
    dory2_metal_pipe_t *p_gemv_q8_m4, *p_gemv_q8_m8, *p_gemv_q8_m16;
    dory2_metal_pipe_t *p_gemv_bf16_m4, *p_gemv_bf16_m8, *p_gemv_bf16_m16;
    dory2_metal_pipe_t *p_gemv_q4k_m4, *p_gemv_q4k_m8, *p_gemv_q6k_m4, *p_gemv_q6k_m8;
    dory2_metal_pipe_t *p_gemv_nvfp4_m4, *p_gemv_nvfp4_m8, *p_gemv_mxfp8_m4, *p_gemv_mxfp8_m8;
    dory2_metal_pipe_t *p_gemv_bf16_m1_pers, *p_gemv_q4_m1_pers, *p_gemv_q4k_m1_pers, *p_gemv_q6k_m1_pers, *p_gemv_nvfp4_m1_pers;
    dory2_metal_pipe_t *p_nax_m32, *p_nax_m64, *p_nax_m32_relu2, *p_nax_m64_relu2;
    dory2_metal_pipe_t *p_nax_q4_m32, *p_nax_q4_m32_r2, *p_nax_q8_m32, *p_nax_q8_m32_r2, *p_nax_bf16_m32, *p_nax_bf16_m32_r2;
    dory2_metal_pipe_t *p_nax_q4_m32_sb, *p_nax_q4_m32_sb_r2, *p_nax_q8_m32_sb, *p_nax_q8_m32_sb_r2, *p_nax_bf16_m32_sb, *p_nax_bf16_m32_sb_r2;
    dory2_metal_pipe_t *p_nax_q4_m64, *p_nax_q4_m64_r2, *p_nax_q8_m64, *p_nax_q8_m64_r2, *p_nax_bf16_m64, *p_nax_bf16_m64_r2;
    dory2_metal_pipe_t *p_nax_q4_m64_sb, *p_nax_q4_m64_sb_r2, *p_nax_q8_m64_sb, *p_nax_q8_m64_sb_r2, *p_nax_bf16_m64_sb, *p_nax_bf16_m64_sb_r2;
    dory2_metal_pipe_t *p_nax_q4_m64_tg16, *p_nax_q4_m64_tg16_r2, *p_nax_q8_m64_tg16, *p_nax_q8_m64_tg16_r2, *p_nax_bf16_m64_tg16, *p_nax_bf16_m64_tg16_r2;
    dory2_metal_pipe_t *p_nax_q4k_m64_tg16, *p_nax_q4k_m64_tg16_r2, *p_nax_q6k_m64_tg16, *p_nax_q6k_m64_tg16_r2;
    dory2_metal_pipe_t *p_nax_nvfp4_m64_tg16, *p_nax_nvfp4_m64_tg16_r2, *p_nax_mxfp8_m64_tg16, *p_nax_mxfp8_m64_tg16_r2;
    dory2_metal_pipe_t *p_nax_q4_m128_sb, *p_nax_q4_m128_sb_r2, *p_nax_q8_m128_sb, *p_nax_q8_m128_sb_r2, *p_nax_bf16_m128_sb, *p_nax_bf16_m128_sb_r2;
    dory2_metal_pipe_t *p_nax_q4k_m128_sb, *p_nax_q4k_m128_sb_r2, *p_nax_q6k_m128_sb, *p_nax_q6k_m128_sb_r2;
    dory2_metal_pipe_t *p_nax_nvfp4_m128_sb, *p_nax_nvfp4_m128_sb_r2, *p_nax_mxfp8_m128_sb, *p_nax_mxfp8_m128_sb_r2;
    dory2_metal_pipe_t *p_nax_q4k_m64, *p_nax_q4k_m64_r2, *p_nax_q6k_m64, *p_nax_q6k_m64_r2;
    dory2_metal_pipe_t *p_nax_nvfp4_m64, *p_nax_nvfp4_m64_r2, *p_nax_mxfp8_m64, *p_nax_mxfp8_m64_r2;
    dory2_metal_pipe_t *p_nax_q4k_m32_sb, *p_nax_q6k_m32_sb, *p_nax_nvfp4_m32_sb, *p_nax_mxfp8_m32_sb;
    dory2_metal_pipe_t *p_nax_sk_q4_m8, *p_nax_sk_q4_m8_r2, *p_nax_sk_q4_m16, *p_nax_sk_q4_m16_r2;
    dory2_metal_pipe_t *p_nax_sk_q8_m8, *p_nax_sk_q8_m8_r2, *p_nax_sk_q8_m16, *p_nax_sk_q8_m16_r2;
    dory2_metal_pipe_t *p_nax_sk_bf16_m8, *p_nax_sk_bf16_m8_r2, *p_nax_sk_bf16_m16, *p_nax_sk_bf16_m16_r2;
    dory2_metal_pipe_t *p_nax_sk_q4_m32, *p_nax_sk_q4_m32_r2, *p_nax_sk_q8_m32, *p_nax_sk_q8_m32_r2, *p_nax_sk_bf16_m32, *p_nax_sk_bf16_m32_r2;
    dory2_metal_pipe_t *p_nax_sk_q4k_m8, *p_nax_sk_q4k_m8_r2, *p_nax_sk_q4k_m16, *p_nax_sk_q4k_m16_r2, *p_nax_sk_q4k_m32, *p_nax_sk_q4k_m32_r2;
    dory2_metal_pipe_t *p_nax_sk_q6k_m8, *p_nax_sk_q6k_m8_r2, *p_nax_sk_q6k_m16, *p_nax_sk_q6k_m16_r2, *p_nax_sk_q6k_m32, *p_nax_sk_q6k_m32_r2;
    dory2_metal_pipe_t *p_nax_sk_nvfp4_m8, *p_nax_sk_nvfp4_m8_r2, *p_nax_sk_nvfp4_m16, *p_nax_sk_nvfp4_m16_r2, *p_nax_sk_nvfp4_m32, *p_nax_sk_nvfp4_m32_r2;
    dory2_metal_pipe_t *p_nax_sk_mxfp8_m8, *p_nax_sk_mxfp8_m8_r2, *p_nax_sk_mxfp8_m16, *p_nax_sk_mxfp8_m16_r2, *p_nax_sk_mxfp8_m32, *p_nax_sk_mxfp8_m32_r2;
    dory2_metal_pipe_t *p_lm_s1, *p_lm_q4_s1, *p_lm_q8_s1, *p_lm_bf16_s1, *p_lm_q4k_s1, *p_lm_q6k_s1, *p_lm_nvfp4_s1, *p_lm_mxfp8_s1;
    dory2_metal_pipe_t *p_lm_q4_m4_s1, *p_lm_q8_m4_s1, *p_lm_bf16_m4_s1, *p_lm_q4k_m4_s1, *p_lm_q6k_m4_s1, *p_lm_nvfp4_m4_s1, *p_lm_mxfp8_m4_s1;
    dory2_metal_pipe_t *p_lm_s2, *p_logits_argmax, *p_sample_batch;
    dory2_metal_pipe_t *p_gdp_conv_bat, *p_gdp_rec_bat, *p_gdp_rec_bat_2r, *p_gdp_rec_bat_1r, *p_gdp_copy, *p_gdp_wy_prep, *p_gdp_wy_scan;
    dory2_metal_pipe_t *p_lora_a_bf16, *p_lora_a_f16, *p_lora_a_f32, *p_lora_a_q8;
    dory2_metal_pipe_t *p_lora_b_bf16, *p_lora_b_f16, *p_lora_b_f32, *p_lora_b_q8;
    dory2_metal_pipe_t *p_lora_a_tiled_bf16, *p_lora_a_tiled_f16, *p_lora_a_tiled_f32;
    dory2_metal_pipe_t *p_lora_b_tiled_bf16, *p_lora_b_tiled_f16, *p_lora_b_tiled_f32;
    dory2_metal_pipe_t *p_fitq_embed, *p_fitq_fwht, *p_fitq_fwht_mlp_bridge, *p_fitq_fwht_out4;
    dory2_metal_pipe_t *p_fitq_gn_silu_fwht, *p_fitq_rmsnorm_fwht, *p_fitq_loop_ad_up_bf16_fwht_m1;
    dory2_metal_pipe_t *p_fitq_gemv_m1, *p_fitq_gemv_multi;
    dory2_metal_pipe_t *p_fitq_gemv_code_m1[DORY2_FITQ_CODE_COUNT];
    dory2_metal_pipe_t *p_fitq_gemv_code_multi[DORY2_FITQ_CODE_COUNT];
    dory2_metal_pipe_t *p_fitq_gemv_m1_rot128;
    dory2_metal_pipe_t *p_fitq_gemv_code_m1_rot128[DORY2_FITQ_CODE_COUNT];
    dory2_metal_pipe_t *p_fitq_proj4_m1_rot128;
    dory2_metal_pipe_t *p_fitq_proj4_code_m1_rot128[DORY2_FITQ_CODE_COUNT];
    dory2_metal_pipe_t *p_fitq_lm_plain8_s1, *p_fitq_lm_plain8_m4_s1, *p_fitq_nax_lm_plain8_m32_s1;
    dory2_metal_pipe_t *p_fitq_gemm_m32, *p_fitq_gemm_m64, *p_fitq_gemm_m128;
    dory2_metal_pipe_t *p_fitq_gemm_code_m32[DORY2_FITQ_CODE_COUNT];
    dory2_metal_pipe_t *p_fitq_gemm_code_m64[DORY2_FITQ_CODE_COUNT];
    dory2_metal_pipe_t *p_fitq_gemm_code_m128[DORY2_FITQ_CODE_COUNT];
    dory2_metal_pipe_t *p_fitq_nax_sk_m8, *p_fitq_nax_sk_m16, *p_fitq_nax_sk_m32;
    dory2_metal_pipe_t *p_fitq_nax_sk_code_m8[DORY2_FITQ_CODE_COUNT];
    dory2_metal_pipe_t *p_fitq_nax_sk_code_m16[DORY2_FITQ_CODE_COUNT];
    dory2_metal_pipe_t *p_fitq_nax_sk_code_m32[DORY2_FITQ_CODE_COUNT];
    bool                warned_asym_fallback;
    bool                warned_lora_missing;
    bool                warned_sb_fallback;
};

/* ---------- Pure-C helpers ---------- */

void dory2_mac_cfg_default(dory2_mac_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    strncpy(cfg->model_id, "NVIDIA-Nemotron-Labs-Dory2.0-4B", sizeof(cfg->model_id) - 1u);
    cfg->lora_scale         = 1.0f;
    cfg->loops              = DORY2_CFG_DEFAULT_LOOPS;
    cfg->draft_loops        = 1u;
    cfg->num_spec_tokens    = 3u;
    cfg->kv_mode            = DORY2_KV_PER_LOOP;
    cfg->kv_quant           = DORY2_KV_FP16;
    cfg->asym_sink_tokens   = DORY2_CFG_ASYM_N_SINK;
    cfg->kv_rot             = false;
    cfg->kv_rot_seed        = UINT64_C(0xD0212026);
    cfg->spec_method        = DORY2_SPEC_NONE;
    cfg->max_ctx            = 0u;
    cfg->max_slots          = 1u;
    cfg->max_prefill_m      = 512u;
    cfg->fast_lane_m        = 16u;
    cfg->gemv_mode          = 0u;
    cfg->block_tokens       = DORY2_DEFAULT_BLOCK_TOKENS;
    cfg->mem_budget_bytes   = 0u;
    cfg->swap_trim_ratio    = 0.90f;
    cfg->power_mode         = DORY2_POWER_AUTO;
    cfg->enable_singleflight = true;
    cfg->canary_check       = false;
    cfg->gdp_state_bf16     = false;
    cfg->sdl_mode           = DORY2_SDL_OFF;
    cfg->sdl_think_close_id = -1;
}

void dory2_mac_init_default_geom(dory2_geom_t *g) {
    if (!g) return;
    memset(g, 0, sizeof(*g));
    g->vocab_size              = DORY2_CFG_VOCAB_SIZE;
    g->hidden_size             = DORY2_CFG_HIDDEN_SIZE;
    g->intermediate_size       = DORY2_CFG_INTERMEDIATE_SIZE;
    g->n_layers                = DORY2_CFG_NUM_LAYERS;
    g->n_input_layers          = DORY2_CFG_N_INPUT_LAYERS;
    g->n_recurrent_layers      = DORY2_CFG_N_RECURRENT_LAYERS;
    g->n_output_layers         = DORY2_CFG_N_OUTPUT_LAYERS;
    g->max_loops               = DORY2_CFG_LOOP_COND_MAX_LOOPS;
    g->default_loops           = DORY2_CFG_DEFAULT_LOOPS;
    g->n_attn_heads            = DORY2_CFG_NUM_ATTN_HEADS;
    g->n_kv_heads              = DORY2_CFG_NUM_KV_HEADS;
    g->head_dim                = DORY2_CFG_HEAD_DIM;
    g->rope_theta              = 0.0f; /* NoPE */
    g->max_position_embeddings = DORY2_CFG_MAX_POSITION_EMBEDDINGS;
    g->linear_num_k_heads      = DORY2_CFG_GDP_NUM_KEY_HEADS;
    g->linear_num_v_heads      = DORY2_CFG_GDP_NUM_VALUE_HEADS;
    g->linear_k_head_dim       = DORY2_CFG_GDP_KEY_HEAD_DIM;
    g->linear_v_head_dim       = DORY2_CFG_GDP_VALUE_HEAD_DIM;
    g->linear_conv_kernel      = DORY2_CFG_GDP_CONV_KERNEL;
    g->linear_num_householder  = DORY2_CFG_GDP_NUM_HOUSEHOLDER;
    g->loop_cond_hidden        = DORY2_CFG_LOOP_COND_HIDDEN;
    g->loop_adapter_rank       = DORY2_CFG_LOOP_ADAPTER_RANK;
    g->loop_input_mixing       = true;
    g->tie_word_embeddings     = false;
    g->gdp_state_per_loop      = true;
    g->rms_norm_eps            = DORY2_CFG_RMS_NORM_EPS;
    g->bos_token_id            = DORY2_TOK_BOS;
    g->eos_token_ids[0]        = DORY2_TOK_IM_END;
    g->eos_token_ids[1]        = DORY2_TOK_EOS_ALT;
    g->n_eos_ids               = 2u;
    g->pad_token_id            = DORY2_TOK_IM_END;
    for (uint32_t i = 0u; i < DORY2_CFG_NUM_LAYERS; ++i) g->layer_types[i] = DORY2_ARCH_LAYER_TYPES[i];
    (void)dory2_geom_finalize(g);
}

uint32_t dory2_mac_loop_row_idx(uint32_t k, uint32_t t) {
    if (k < 1u) k = 1u;
    if (k > DORY2_CFG_LOOP_COND_MAX_LOOPS) k = DORY2_CFG_LOOP_COND_MAX_LOOPS;
    if (t > k) t = k;
    uint32_t off = 0u;
    for (uint32_t kk = 1u; kk < k; ++kk) off += (kk + 1u);
    return off + t;
}

void dory2_mac_sinusoidal_emb(float val, uint32_t dim, float base, float *out) {
    uint32_t half = dim / 2u;
    float log_b = logf(base);
    for (uint32_t i = 0u; i < half; ++i) {
        float freq = expf(-log_b * (float)i / (float)half);
        float arg = val * freq * base;
        out[i]        = cosf(arg);
        out[half + i] = sinf(arg);
    }
}

/* Exact HF -> GGUF tensor name mapping verified against NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf */
static bool hf_to_gguf_name(const char *hf, char *out, size_t cap) {
    if (!hf || !out || cap == 0u) return false;
    if (strcmp(hf, "model.embed_tokens.weight") == 0)                { snprintf(out, cap, "token_embd.weight"); return true; }
    if (strcmp(hf, "lm_head.weight") == 0)                           { snprintf(out, cap, "output.weight"); return true; }
    if (strcmp(hf, "model.norm_f.weight") == 0)                      { snprintf(out, cap, "output_norm.weight"); return true; }
    if (strcmp(hf, "model.loop_conditioner.mlp.0.weight") == 0)      { snprintf(out, cap, "loop_cond_up.weight"); return true; }
    if (strcmp(hf, "model.loop_conditioner.mlp.0.bias") == 0)        { snprintf(out, cap, "loop_cond_up.bias"); return true; }
    if (strcmp(hf, "model.loop_conditioner.mlp.2.weight") == 0)      { snprintf(out, cap, "loop_cond_down.weight"); return true; }
    if (strcmp(hf, "model.loop_conditioner.mlp.2.bias") == 0)        { snprintf(out, cap, "loop_cond_down.bias"); return true; }
    if (strcmp(hf, "model.loop_seam.entry_norm.weight") == 0)        { snprintf(out, cap, "loop_entry_norm.weight"); return true; }
    if (strcmp(hf, "model.loop_seam.entry_gamma.weight") == 0)       { snprintf(out, cap, "loop_entry_gamma.weight"); return true; }
    if (strcmp(hf, "model.loop_seam.entry_gamma.bias") == 0)         { snprintf(out, cap, "loop_entry_gamma.bias"); return true; }
    if (strcmp(hf, "model.loop_seam.entry_beta.weight") == 0)        { snprintf(out, cap, "loop_entry_beta.weight"); return true; }
    if (strcmp(hf, "model.loop_seam.entry_beta.bias") == 0)          { snprintf(out, cap, "loop_entry_beta.bias"); return true; }
    if (strcmp(hf, "model.loop_seam.input_mix.weight") == 0)         { snprintf(out, cap, "loop_input_mix.weight"); return true; }
    if (strcmp(hf, "model.loop_seam.input_mix.bias") == 0)           { snprintf(out, cap, "loop_input_mix.bias"); return true; }
    if (strcmp(hf, "model.loop_seam.exit_gate.weight") == 0)         { snprintf(out, cap, "loop_exit_gate.weight"); return true; }
    if (strcmp(hf, "model.loop_seam.exit_gate.bias") == 0)           { snprintf(out, cap, "loop_exit_gate.bias"); return true; }
    if (strcmp(hf, "model.state_update.base_alpha_raw") == 0)        { snprintf(out, cap, "state_alpha.weight"); return true; }
    if (strcmp(hf, "model.state_update.proj.weight") == 0)           { snprintf(out, cap, "state_update.weight"); return true; }
    if (strcmp(hf, "model.state_update.proj.bias") == 0)             { snprintf(out, cap, "state_update.bias"); return true; }

    unsigned li = 0u;
    int off = 0;
    if (sscanf(hf, "model.layers.%u.%n", &li, &off) == 1 && off > 0) {
        const char *sub = hf + off;
        if (strcmp(sub, "norm.weight") == 0)                          { snprintf(out, cap, "blk.%u.attn_norm.weight", li); return true; }
        if (strcmp(sub, "mixer.up_proj.weight") == 0)                 { snprintf(out, cap, "blk.%u.ffn_up.weight", li); return true; }
        if (strcmp(sub, "mixer.down_proj.weight") == 0)               { snprintf(out, cap, "blk.%u.ffn_down.weight", li); return true; }
        if (strcmp(sub, "mixer.q_proj.weight") == 0)                  { snprintf(out, cap, "blk.%u.attn_q.weight", li); return true; }
        if (strcmp(sub, "mixer.k_proj.weight") == 0)                  { snprintf(out, cap, "blk.%u.attn_k.weight", li); return true; }
        if (strcmp(sub, "mixer.v_proj.weight") == 0)                  { snprintf(out, cap, "blk.%u.attn_v.weight", li); return true; }
        if (strcmp(sub, "mixer.o_proj.weight") == 0)                  { snprintf(out, cap, "blk.%u.attn_output.weight", li); return true; }
        if (strcmp(sub, "mixer.z_proj.weight") == 0)                  { snprintf(out, cap, "blk.%u.attn_gate.weight", li); return true; }
        if (strcmp(sub, "mixer.b_proj.weight") == 0)                  { snprintf(out, cap, "blk.%u.ssm_beta.weight", li); return true; }
        if (strcmp(sub, "mixer.a_proj.weight") == 0)                  { snprintf(out, cap, "blk.%u.ssm_alpha.weight", li); return true; }
        if (strcmp(sub, "mixer.out_proj.weight") == 0)                { snprintf(out, cap, "blk.%u.ssm_out.weight", li); return true; }
        if (strcmp(sub, "mixer.conv1d.weight") == 0)                  { snprintf(out, cap, "blk.%u.ssm_conv1d.weight", li); return true; }
        if (strcmp(sub, "mixer.A_log") == 0)                          { snprintf(out, cap, "blk.%u.ssm_a", li); return true; }
        if (strcmp(sub, "mixer.dt_bias") == 0)                        { snprintf(out, cap, "blk.%u.ssm_dt.bias", li); return true; }
        if (strcmp(sub, "mixer.norm.weight") == 0)                    { snprintf(out, cap, "blk.%u.ssm_norm.weight", li); return true; }
        if (strcmp(sub, "loop_conditioning.gamma_head.weight") == 0)  { snprintf(out, cap, "blk.%u.loop_gamma.weight", li); return true; }
        if (strcmp(sub, "loop_conditioning.gamma_head.bias") == 0)    { snprintf(out, cap, "blk.%u.loop_gamma.bias", li); return true; }
        if (strcmp(sub, "loop_conditioning.beta_head.weight") == 0)   { snprintf(out, cap, "blk.%u.loop_beta.weight", li); return true; }
        if (strcmp(sub, "loop_conditioning.beta_head.bias") == 0)     { snprintf(out, cap, "blk.%u.loop_beta.bias", li); return true; }
        if (strcmp(sub, "loop_conditioning.gate_head.weight") == 0)   { snprintf(out, cap, "blk.%u.loop_gate.weight", li); return true; }
        if (strcmp(sub, "loop_conditioning.gate_head.bias") == 0)     { snprintf(out, cap, "blk.%u.loop_gate.bias", li); return true; }
        if (strcmp(sub, "loop_conditioning.adapter_gate.weight") == 0){ snprintf(out, cap, "blk.%u.loop_adapter_gate.weight", li); return true; }
        if (strcmp(sub, "loop_conditioning.adapter_gate.bias") == 0)  { snprintf(out, cap, "blk.%u.loop_adapter_gate.bias", li); return true; }
        if (strcmp(sub, "loop_conditioning.down_proj.weight") == 0)   { snprintf(out, cap, "blk.%u.loop_adapter_down.weight", li); return true; }
        if (strcmp(sub, "loop_conditioning.up_proj.weight") == 0)     { snprintf(out, cap, "blk.%u.loop_adapter_up.weight", li); return true; }
    }
    return false;
}

static dory2_status_t track_buf(dory2_mac_backend_t *b, size_t bytes, dory2_metal_buf_t **out) {
    dory2_status_t st = dory2_metal_buf_alloc(b->metal, bytes ? bytes : 256u, DORY2_MEM_SHARED, out);
    if (st != DORY2_OK) return st;
    if (b->n_owned_bufs == b->cap_owned_bufs) {
        size_t nc = b->cap_owned_bufs ? b->cap_owned_bufs * 2u : 256u;
        dory2_metal_buf_t **nb = (dory2_metal_buf_t **)realloc(b->owned_bufs, nc * sizeof(*nb));
        if (!nb) return DORY2_ERR_NOMEM;
        b->owned_bufs = nb;
        b->cap_owned_bufs = nc;
    }
    b->owned_bufs[b->n_owned_bufs++] = *out;
    return DORY2_OK;
}

static dory2_status_t read_file_all(const char *path, char **out, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return DORY2_ERR_IO;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz <= 0 || sz > 64 * 1024 * 1024) { fclose(fp); return DORY2_ERR_FORMAT; }
    fseek(fp, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return DORY2_ERR_NOMEM; }
    size_t nr = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    buf[nr] = '\0';
    *out = buf;
    if (out_len) *out_len = nr;
    return DORY2_OK;
}

static bool find_raw_tensor(dory2_mac_backend_t *b, const char *name,
                            const void **out_ptr, dory2_dtype_t *out_dt,
                            uint64_t *out_bytes, uint32_t *out_shard, uint64_t *out_off,
                            uint64_t out_shape[4]) {
    if (b->pf) {
        const dory2_pack_tensor_entry_t *t = dory2_pack_find(b->pf, name);
        if (!t) return false;
        *out_ptr = dory2_pack_tensor_data(b->pf, t);
        *out_dt = (dory2_dtype_t)t->dtype;
        *out_bytes = t->n_bytes;
        *out_shard = 0u;
        *out_off = t->data_offset;
        for (int i = 0; i < 4; ++i) out_shape[i] = t->dims[i];
        return true;
    }
    if (b->ff) {
        const dory2_fitq_tensor_t *t = dory2_fitq_find(b->ff, name);
        if (!t || t->kind != DORY2_FITQ_KIND_EXACT || !t->p_data.present) return false;
        *out_ptr = dory2_fitq_part_ptr(b->ff, &t->p_data);
        *out_dt = t->exact_dtype;
        *out_bytes = t->p_data.n_bytes;
        *out_shard = t->p_data.shard_idx;
        *out_off = t->p_data.file_offset;
        for (int i = 0; i < 4; ++i) out_shape[i] = t->shape[i];
        return true;
    }
    if (b->sf) {
        const dory2_st_tensor_t *t = dory2_st_find(b->sf, name);
        if (!t) return false;
        *out_ptr = dory2_st_data(b->sf, t);
        *out_dt = t->dtype;
        *out_bytes = t->n_bytes;
        *out_shard = t->shard_idx;
        *out_off = t->file_offset;
        for (int i = 0; i < 4; ++i) out_shape[i] = t->shape[i];
        return true;
    }
    if (b->gf) {
        const dory2_gguf_tensor_t *t = dory2_gguf_find_tensor(b->gf, name);
        if (!t) {
            char gname[192];
            if (hf_to_gguf_name(name, gname, sizeof(gname))) {
                t = dory2_gguf_find_tensor(b->gf, gname);
            }
        }
        if (!t) return false;
        *out_ptr = t->data;
        *out_dt = t->dtype;
        *out_bytes = (uint64_t)t->n_bytes;
        *out_shard = 0u;
        *out_off = (uint64_t)((const uint8_t *)t->data - dory2_gguf_base(b->gf));
        for (int i = 0; i < 4; ++i) out_shape[i] = t->ne[i];
        return true;
    }
    return false;
}

static dory2_status_t chk_st(dory2_status_t cur, dory2_status_t next);

static dory2_status_t bind_fitq_part_buf(dory2_mac_backend_t *b, const dory2_fitq_part_t *p,
                                         dory2_metal_buf_t **out_buf, size_t *out_off) {
    if (!p || !p->present) { *out_buf = NULL; *out_off = 0u; return DORY2_OK; }
    b->weight_bytes += p->n_bytes;
    if (p->shard_idx < b->n_shard_bufs && b->shard_bufs[p->shard_idx].mtl && (p->file_offset & 3u) == 0u) {
        *out_buf = b->shard_bufs[p->shard_idx].mtl;
        *out_off = (size_t)p->file_offset;
        return DORY2_OK;
    }
    dory2_status_t st = track_buf(b, (size_t)p->n_bytes, out_buf);
    if (st != DORY2_OK) return st;
    *out_off = 0u;
    return dory2_metal_buf_write(*out_buf, 0u, dory2_fitq_part_ptr(b->ff, p), (size_t)p->n_bytes);
}

static dory2_status_t bind_wview(dory2_mac_backend_t *b, const char *name, d2_wview_t *wv, bool required) {
    memset(wv, 0, sizeof(*wv));
    wv->ws2 = 1.0f;
    if (b->ff) {
        const dory2_fitq_tensor_t *ft = dory2_fitq_find(b->ff, name);
        if (!ft) {
            if (required) {
                fprintf(stderr, "[dory2_mac] missing required FITQ tensor: %s\n", name);
                return DORY2_ERR_NOT_FOUND;
            }
            return DORY2_OK;
        }
        if (ft->kind != DORY2_FITQ_KIND_EXACT) {
            dory2_status_t st = DORY2_OK;
            wv->is_fitq = true;
            wv->fitq_kind = ft->kind;
            wv->fitq_code = ft->code;
            wv->fitq_unit = (ft->kind == DORY2_FITQ_KIND_PACKED) ? ft->unit : 1.0f;
            wv->fitq_centre = dory2_fitq_code_info(ft->code)->centre;
            wv->fitq_rot_in = ft->rot_in;
            wv->fitq_rot_out = ft->rot_out;
            wv->rows = ft->shape[0];
            wv->cols = ft->shape[1];
            wv->present = true;
            if (ft->kind == DORY2_FITQ_KIND_PACKED) {
                wv->n_bytes = ft->p_streams.n_bytes;
                st = chk_st(st, bind_fitq_part_buf(b, &ft->p_streams, &wv->buf, &wv->off));
                st = chk_st(st, bind_fitq_part_buf(b, &ft->p_s_row, &wv->fitq_srow_buf, &wv->fitq_srow_off));
                if (ft->p_out_signs.present) {
                    st = chk_st(st, bind_fitq_part_buf(b, &ft->p_out_signs, &wv->fitq_sout_buf, &wv->fitq_sout_off));
                }
            } else if (ft->kind == DORY2_FITQ_KIND_PLAIN8) {
                wv->n_bytes = ft->p_u8.n_bytes;
                st = chk_st(st, bind_fitq_part_buf(b, &ft->p_u8, &wv->buf, &wv->off));
                st = chk_st(st, bind_fitq_part_buf(b, &ft->p_s_row, &wv->fitq_srow_buf, &wv->fitq_srow_off));
                if (ft->p_out_signs.present) {
                    st = chk_st(st, bind_fitq_part_buf(b, &ft->p_out_signs, &wv->fitq_sout_buf, &wv->fitq_sout_off));
                }
            } else if (ft->kind == DORY2_FITQ_KIND_INT8ROW) {
                wv->n_bytes = ft->p_u8.n_bytes;
                st = chk_st(st, bind_fitq_part_buf(b, &ft->p_u8, &wv->buf, &wv->off));
                st = chk_st(st, bind_fitq_part_buf(b, &ft->p_scale, &wv->fitq_srow_buf, &wv->fitq_srow_off));
            } else {
                return DORY2_ERR_UNSUPPORTED;
            }
            if (st != DORY2_OK) return st;
            if (ft->rot_in > 1u && ft->sign_in_idx >= 0) {
                const dory2_fitq_part_t *sp = &b->ff->tensors[ft->sign_in_idx].p_bits;
                if (sp->shard_idx < b->n_shard_bufs && b->shard_bufs[sp->shard_idx].mtl && (sp->file_offset & 3u) == 0u) {
                    wv->fitq_sin_buf = b->shard_bufs[sp->shard_idx].mtl;
                    wv->fitq_sin_off = (size_t)sp->file_offset;
                } else {
                    st = track_buf(b, (size_t)sp->n_bytes, &wv->fitq_sin_buf);
                    if (st != DORY2_OK) return st;
                    wv->fitq_sin_off = 0u;
                    st = dory2_metal_buf_write(wv->fitq_sin_buf, 0u, dory2_fitq_part_ptr(b->ff, sp), (size_t)sp->n_bytes);
                    if (st != DORY2_OK) return st;
                }
            }
            goto attach_lora;
        }
    }
    const void *ptr = NULL;
    dory2_dtype_t dt = DORY2_TYPE_F32;
    uint64_t nb = 0u, off = 0u, sh[4] = {0};
    uint32_t sidx = 0u;
    if (!find_raw_tensor(b, name, &ptr, &dt, &nb, &sidx, &off, sh)) {
        if (required) {
            fprintf(stderr, "[dory2_mac] missing required tensor: %s\n", name);
            return DORY2_ERR_NOT_FOUND;
        }
        return DORY2_OK;
    }
    /* Detect safetensors NVFP4 / MXFP8 companion scales */
    if (b->sf && (dt == DORY2_TYPE_I8 || dt == DORY2_TYPE_F8_E4M3)) {
        char sc_name[192], ws2_name[192];
        size_t nl = strlen(name);
        if (nl > 7u && strcmp(name + nl - 7u, ".weight") == 0) {
            snprintf(sc_name, sizeof(sc_name), "%.*s.weight_scale", (int)(nl - 7u), name);
            snprintf(ws2_name, sizeof(ws2_name), "%.*s.weight_scale_2", (int)(nl - 7u), name);
            const void *sptr = NULL, *w2ptr = NULL;
            dory2_dtype_t sdt = DORY2_TYPE_F32, w2dt = DORY2_TYPE_F32;
            uint64_t snb = 0u, soff = 0u, ssh[4] = {0}, w2nb = 0u, w2off = 0u, w2sh[4] = {0};
            uint32_t ssidx = 0u, w2sidx = 0u;
            if (find_raw_tensor(b, sc_name, &sptr, &sdt, &snb, &ssidx, &soff, ssh)) {
                if (dt == DORY2_TYPE_I8 && sdt == DORY2_TYPE_F8_E4M3) {
                    dt = DORY2_TYPE_NVFP4;
                    if (find_raw_tensor(b, ws2_name, &w2ptr, &w2dt, &w2nb, &w2sidx, &w2off, w2sh) && w2nb >= 4u) {
                        memcpy(&wv->ws2, w2ptr, 4u);
                    }
                } else if (dt == DORY2_TYPE_F8_E4M3 && sdt == DORY2_TYPE_I8) {
                    dt = DORY2_TYPE_MXFP8;
                }
                if (ssidx < b->n_shard_bufs && b->shard_bufs[ssidx].mtl && (soff & 3u) == 0u) {
                    wv->scale_buf = b->shard_bufs[ssidx].mtl;
                    wv->scale_off = (size_t)soff;
                } else {
                    dory2_status_t st = track_buf(b, (size_t)snb, &wv->scale_buf);
                    if (st != DORY2_OK) return st;
                    wv->scale_off = 0u;
                    (void)dory2_metal_buf_write(wv->scale_buf, 0u, sptr, (size_t)snb);
                }
                b->weight_bytes += snb;
            }
        }
    }

    wv->dtype = dt;
    wv->n_bytes = nb;
    wv->rows = sh[0];
    wv->cols = sh[1];
    wv->present = true;
    b->weight_bytes += nb;

    if (sidx < b->n_shard_bufs && b->shard_bufs[sidx].mtl && (off & 3u) == 0u) {
        wv->buf = b->shard_bufs[sidx].mtl;
        wv->off = (size_t)off;
    } else {
        dory2_status_t st = track_buf(b, (size_t)nb, &wv->buf);
        if (st != DORY2_OK) return st;
        wv->off = 0u;
        st = dory2_metal_buf_write(wv->buf, 0u, ptr, (size_t)nb);
        if (st != DORY2_OK) return st;
    }

    /* Attach optional runtime LoRA deltas (only allocates Metal buffers for weights present in each adapter!) */
attach_lora:
    for (uint32_t ai = 0u; ai < b->n_loras; ++ai) {
        const dory2_lora_entry_t *le = dory2_lora_find(b->loras[ai], name);
        if (le) {
            d2_wview_lora_t *wl = &wv->lora[ai];
            dory2_status_t st = track_buf(b, le->bytes_a, &wl->a);
            if (st == DORY2_OK) st = dory2_metal_buf_write(wl->a, 0u, le->data_a, le->bytes_a);
            if (st == DORY2_OK) st = track_buf(b, le->bytes_b, &wl->b);
            if (st == DORY2_OK) st = dory2_metal_buf_write(wl->b, 0u, le->data_b, le->bytes_b);
            if (st != DORY2_OK) return st;
            wl->present = true;
            wl->rank = le->rank;
            wl->dt_a = le->dtype_a;
            wl->dt_b = le->dtype_b;
            wl->scale = le->scale;
            wv->lora_mask |= (uint8_t)(1u << ai);
            b->weight_bytes += (uint64_t)le->bytes_a + (uint64_t)le->bytes_b;
        }
    }
    return DORY2_OK;
}

static bool load_tensor_f32_host(dory2_mac_backend_t *b, const char *name, float *dst, size_t expected_elems) {
    const void *ptr = NULL;
    dory2_dtype_t dt = DORY2_TYPE_F32;
    uint64_t nb = 0u, off = 0u, sh[4] = {0};
    uint32_t sidx = 0u;
    if (!find_raw_tensor(b, name, &ptr, &dt, &nb, &sidx, &off, sh)) return false;
    if (dt == DORY2_TYPE_F32) {
        if (nb < expected_elems * 4u) return false;
        memcpy(dst, ptr, expected_elems * 4u);
        return true;
    }
    if (dt == DORY2_TYPE_BF16) {
        const uint16_t *p = (const uint16_t *)ptr;
        for (size_t i = 0u; i < expected_elems; ++i) dst[i] = dory2_bf16_to_f32(p[i]);
        return true;
    }
    if (dt == DORY2_TYPE_F16) {
        const uint16_t *p = (const uint16_t *)ptr;
        for (size_t i = 0u; i < expected_elems; ++i) dst[i] = dory2_f16_to_f32(p[i]);
        return true;
    }
    return false;
}

static dory2_status_t load_tensor_f32_gpu(dory2_mac_backend_t *b, const char *name,
                                          size_t elems, dory2_metal_buf_t **out_buf) {
    float *tmp = (float *)malloc(elems * sizeof(float));
    if (!tmp) return DORY2_ERR_NOMEM;
    if (!load_tensor_f32_host(b, name, tmp, elems)) {
        free(tmp);
        fprintf(stderr, "[dory2_mac] missing/bad fp32-convertible tensor: %s\n", name);
        return DORY2_ERR_NOT_FOUND;
    }
    dory2_status_t st = track_buf(b, elems * sizeof(float), out_buf);
    if (st == DORY2_OK) st = dory2_metal_buf_write(*out_buf, 0u, tmp, elems * sizeof(float));
    free(tmp);
    return st;
}

static void linear_f32_cpu(const float *w, const float *bias, const float *x,
                           uint32_t out_d, uint32_t in_d, float *y) {
    for (uint32_t o = 0u; o < out_d; ++o) {
        const float *wr = w + (size_t)o * in_d;
        float acc = bias ? bias[o] : 0.0f;
        for (uint32_t i = 0u; i < in_d; ++i) acc += wr[i] * x[i];
        y[o] = acc;
    }
}

static dory2_status_t precompute_loop_conditioning(dory2_mac_backend_t *b) {
    const uint32_t C = b->geom.loop_cond_hidden;
    const uint32_t H = b->geom.hidden_size;
    const uint32_t R = b->geom.loop_adapter_rank;
    const uint32_t ROWS = DORY2_CFG_LOOP_TABLE_ROWS_MAX4;

    float *m0_w = (float *)malloc((size_t)C * 2u * C * 4u);
    float *m0_b = (float *)malloc((size_t)C * 4u);
    float *m2_w = (float *)malloc((size_t)C * C * 4u);
    float *m2_b = (float *)malloc((size_t)C * 4u);
    float *w_hc = (float *)malloc((size_t)H * C * 4u);
    float *b_hc = (float *)malloc((size_t)H * 4u);
    float *w_rc = (float *)malloc((size_t)R * C * 4u);
    float *b_rc = (float *)malloc((size_t)R * 4u);
    float *c_tab = (float *)malloc((size_t)ROWS * C * 4u);
    float *tmp_h = (float *)malloc((size_t)ROWS * H * 4u);
    float *tmp_r = (float *)malloc((size_t)ROWS * R * 4u);
    dory2_status_t st = DORY2_ERR_NOMEM;
    if (!m0_w || !m0_b || !m2_w || !m2_b || !w_hc || !b_hc || !w_rc || !b_rc || !c_tab || !tmp_h || !tmp_r) goto cleanup;

    if (!load_tensor_f32_host(b, "model.loop_conditioner.mlp.0.weight", m0_w, (size_t)C * 2u * C) ||
        !load_tensor_f32_host(b, "model.loop_conditioner.mlp.0.bias",   m0_b, C) ||
        !load_tensor_f32_host(b, "model.loop_conditioner.mlp.2.weight", m2_w, (size_t)C * C) ||
        !load_tensor_f32_host(b, "model.loop_conditioner.mlp.2.bias",   m2_b, C)) {
        st = DORY2_ERR_NOT_FOUND; goto cleanup;
    }
    for (uint32_t k = 1u; k <= DORY2_CFG_LOOP_COND_MAX_LOOPS; ++k) {
        for (uint32_t t = 0u; t <= k; ++t) {
            uint32_t row = dory2_mac_loop_row_idx(k, t);
            float progress = (t < k) ? ((float)(t + 1u) / (float)k) : 1.0f;
            float budget   = (float)k / (float)DORY2_CFG_LOOP_COND_MAX_LOOPS;
            float sin_in[512], h0[256];
            dory2_mac_sinusoidal_emb(progress, C, DORY2_CFG_LOOP_SIN_BASE, sin_in);
            dory2_mac_sinusoidal_emb(budget,   C, DORY2_CFG_LOOP_SIN_BASE, sin_in + C);
            linear_f32_cpu(m0_w, m0_b, sin_in, C, 2u * C, h0);
            for (uint32_t i = 0u; i < C; ++i) h0[i] = h0[i] / (1.0f + expf(-h0[i]));
            linear_f32_cpu(m2_w, m2_b, h0, C, C, c_tab + (size_t)row * C);
        }
    }

    st = load_tensor_f32_gpu(b, "model.loop_seam.entry_norm.weight", H, &b->seam_entry_norm_f32);
    if (st != DORY2_OK) goto cleanup;
    const char *seam_names[4] = {
        "model.loop_seam.entry_gamma", "model.loop_seam.entry_beta",
        "model.loop_seam.input_mix",   "model.loop_seam.exit_gate"
    };
    dory2_metal_buf_t **seam_dst[4] = {
        &b->seam_entry_scale, &b->seam_entry_shift, &b->seam_input_mix, &b->seam_exit_gate
    };
    for (int s = 0; s < 4; ++s) {
        char wn[160], bn[160];
        snprintf(wn, sizeof(wn), "%s.weight", seam_names[s]);
        snprintf(bn, sizeof(bn), "%s.bias",   seam_names[s]);
        if (!load_tensor_f32_host(b, wn, w_hc, (size_t)H * C) || !load_tensor_f32_host(b, bn, b_hc, H)) {
            st = DORY2_ERR_NOT_FOUND; goto cleanup;
        }
        for (uint32_t k = 1u; k <= DORY2_CFG_LOOP_COND_MAX_LOOPS; ++k) {
            for (uint32_t t = 0u; t <= k; ++t) {
                uint32_t row = dory2_mac_loop_row_idx(k, t);
                float *dst = tmp_h + (size_t)row * H;
                linear_f32_cpu(w_hc, b_hc, c_tab + (size_t)row * C, H, C, dst);
                if (s == 0) { for (uint32_t i = 0u; i < H; ++i) dst[i] += 1.0f; }
                if (s == 3 && t == 0u) { for (uint32_t i = 0u; i < H; ++i) dst[i] += 1.0f; }
            }
        }
        st = track_buf(b, (size_t)ROWS * H * 4u, seam_dst[s]);
        if (st == DORY2_OK) st = dory2_metal_buf_write(*seam_dst[s], 0u, tmp_h, (size_t)ROWS * H * 4u);
        if (st != DORY2_OK) goto cleanup;
    }

    for (uint32_t li = b->geom.n_input_layers; li < b->geom.n_layers; ++li) {
        d2_layer_weights_t *lw = &b->layers[li];
        const char *hnames[3] = { "gamma_head", "beta_head", "gate_head" };
        dory2_metal_buf_t **hdst[3] = { &lw->cond.scale, &lw->cond.shift, &lw->cond.gate };
        for (int h = 0; h < 3; ++h) {
            char wn[160], bn[160];
            snprintf(wn, sizeof(wn), "model.layers.%u.loop_conditioning.%s.weight", li, hnames[h]);
            snprintf(bn, sizeof(bn), "model.layers.%u.loop_conditioning.%s.bias",   li, hnames[h]);
            if (!load_tensor_f32_host(b, wn, w_hc, (size_t)H * C) || !load_tensor_f32_host(b, bn, b_hc, H)) {
                st = DORY2_ERR_NOT_FOUND; goto cleanup;
            }
            for (uint32_t r = 0u; r < ROWS; ++r) {
                float *dst = tmp_h + (size_t)r * H;
                linear_f32_cpu(w_hc, b_hc, c_tab + (size_t)r * C, H, C, dst);
                if (h == 0 || h == 2) { for (uint32_t i = 0u; i < H; ++i) dst[i] += 1.0f; }
            }
            st = track_buf(b, (size_t)ROWS * H * 4u, hdst[h]);
            if (st == DORY2_OK) st = dory2_metal_buf_write(*hdst[h], 0u, tmp_h, (size_t)ROWS * H * 4u);
            if (st != DORY2_OK) goto cleanup;
        }
        char wn[160], bn[160];
        snprintf(wn, sizeof(wn), "model.layers.%u.loop_conditioning.adapter_gate.weight", li);
        snprintf(bn, sizeof(bn), "model.layers.%u.loop_conditioning.adapter_gate.bias",   li);
        if (!load_tensor_f32_host(b, wn, w_rc, (size_t)R * C) || !load_tensor_f32_host(b, bn, b_rc, R)) {
            st = DORY2_ERR_NOT_FOUND; goto cleanup;
        }
        for (uint32_t r = 0u; r < ROWS; ++r) {
            linear_f32_cpu(w_rc, b_rc, c_tab + (size_t)r * C, R, C, tmp_r + (size_t)r * R);
        }
        st = track_buf(b, (size_t)ROWS * R * 4u, &lw->cond.adapter_gate);
        if (st == DORY2_OK) st = dory2_metal_buf_write(lw->cond.adapter_gate, 0u, tmp_r, (size_t)ROWS * R * 4u);
        if (st != DORY2_OK) goto cleanup;
    }

cleanup:
    free(m0_w); free(m0_b); free(m2_w); free(m2_b); free(w_hc); free(b_hc);
    free(w_rc); free(b_rc); free(c_tab); free(tmp_h); free(tmp_r);
    return st;
}

static dory2_status_t chk_st(dory2_status_t cur, dory2_status_t next) {
    return (cur != DORY2_OK) ? cur : next;
}

static dory2_status_t compile_all_pipelines(dory2_mac_backend_t *b) {
    dory2_metal_compile_opts_t opts = { NULL, false, true };
    const char *req_libs[5] = { "norm", "gemv", "nax", "fa", "gdp" };
    const char *req_files[5] = {
        "dory2_norm_rope_kv.metal", "dory2_linear_gemv.metal", "dory2_linear_nax.metal",
        "dory2_flash_attn.metal", "dory2_gdp.metal"
    };
    for (int i = 0; i < 5; ++i) {
        char path[1280];
        snprintf(path, sizeof(path), "%s/%s", b->cfg.shaders_dir, req_files[i]);
        dory2_status_t st = dory2_metal_compile_library_file(b->metal, req_libs[i], path, b->cfg.shaders_dir, &opts);
        if (st != DORY2_OK) return st;
    }
    /* Optional new shader libraries (compiled when present in shaders/) */
    char lp[1280];
    snprintf(lp, sizeof(lp), "%s/dory2_lora.metal", b->cfg.shaders_dir);
    if (access(lp, R_OK) == 0) (void)dory2_metal_compile_library_file(b->metal, "lora", lp, b->cfg.shaders_dir, &opts);
    snprintf(lp, sizeof(lp), "%s/dory2_spec.metal", b->cfg.shaders_dir);
    if (access(lp, R_OK) == 0) (void)dory2_metal_compile_library_file(b->metal, "spec", lp, b->cfg.shaders_dir, &opts);
    snprintf(lp, sizeof(lp), "%s/dory2_fitq.metal", b->cfg.shaders_dir);
    if (access(lp, R_OK) == 0) {
        dory2_status_t fst = dory2_metal_compile_library_file(b->metal, "fitq", lp, b->cfg.shaders_dir, &opts);
        if (b->ff && fst != DORY2_OK) return fst;
    } else if (b->ff) {
        fprintf(stderr, "[dory2_mac] ERROR: FITQ 2.0 model requires %s\n", lp);
        return DORY2_ERR_NOT_FOUND;
    }

    dory2_status_t st = DORY2_OK;
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_fill_f32", 256u, &b->p_fill_f32));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_embed_lookup", 256u, &b->p_embed));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_rmsnorm_f16", 256u, &b->p_rmsnorm_f16));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_rmsnorm_adaln_f32_f16", 256u, &b->p_adaln));
    (void)dory2_metal_get_pipeline(b->metal, "norm", "d2_res_rmsnorm_adaln_f32_f16", 256u, &b->p_res_rmsnorm_adaln);
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_mul_gate_f32_to_f16", 256u, &b->p_mul_gate_f16));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_gated_res_add", 256u, &b->p_gated_res_add));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_loop_seam_entry", 256u, &b->p_seam));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_loop_state_update_bias", 256u, &b->p_state_upd_bias));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_rmsnorm_adaln_f32_f16_idx", 256u, &b->p_adaln_idx));
    (void)dory2_metal_get_pipeline(b->metal, "norm", "d2_res_rmsnorm_adaln_f32_f16_idx", 256u, &b->p_res_rmsnorm_adaln_idx);
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_mul_gate_f32_to_f16_idx", 256u, &b->p_mul_gate_f16_idx));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_gated_res_add_idx", 256u, &b->p_gated_res_add_idx));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_loop_seam_entry_idx", 256u, &b->p_seam_idx));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_loop_state_update_bias_idx", 256u, &b->p_state_upd_bias_idx));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_add_scaled_f32", 256u, &b->p_add_f32));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_add_f32_to_f16", 256u, &b->p_add_f16));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_relu2_f32_to_f16", 256u, &b->p_relu2_f16));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_cast_f32_to_f16", 256u, &b->p_cast_f16));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_gdp_group_rmsnorm_silu_gate", 128u, &b->p_gn_silu));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "norm", "d2_kv_store", 32u, &b->p_kv_store));
    (void)dory2_metal_get_pipeline(b->metal, "norm", "d2_kv_store_asym", 32u, &b->p_kv_store_asym);

    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "fa", "d2_fa_decode_split", 32u, &b->p_fa_dec));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "fa", "d2_fa_decode_gqa3",  32u, &b->p_fa_dec_gqa3));
    (void)dory2_metal_get_pipeline(b->metal, "fa", "d2_fa_decode_gqa3_sink", 32u, &b->p_fa_dec_gqa3_sink);
    (void)dory2_metal_get_pipeline(b->metal, "fa", "d2_fa_prefill_gqa3", 256u, &b->p_fa_prefill_gqa3);
    (void)dory2_metal_get_pipeline(b->metal, "fa", "d2_fa_prefill_gqa3_nax_f16", 128u, &b->p_fa_prefill_gqa3_nax_f16);
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "fa", "d2_fa_split_reduce", 32u, &b->p_fa_red));
    (void)dory2_metal_get_pipeline(b->metal, "fa", "d2_fa_split_reduce_f16", 32u, &b->p_fa_red_f16);

    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_m1", 128u, &b->p_gemv_m1));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_smalln_m1", 32u, &b->p_gemv_smalln_m1));
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q4_0_smalln_m1", 32u, &b->p_gemv_q4_smalln_m1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q8_0_smalln_m1", 32u, &b->p_gemv_q8_smalln_m1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_bf16_smalln_m1", 32u, &b->p_gemv_bf16_smalln_m1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_loop_ad_up_add_q4_0_m1", 128u, &b->p_loop_ad_up_q4_m1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_loop_ad_up_add_q8_0_m1", 128u, &b->p_loop_ad_up_q8_m1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_loop_ad_up_add_bf16_m1", 128u, &b->p_loop_ad_up_bf16_m1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gdp_proj6_q4_0_m1", 128u, &b->p_gdp_proj6_q4_m1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_attn_qkv_q4_0_m1", 128u, &b->p_attn_qkv_q4_m1);
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q4_0_m1", 128u, &b->p_gemv_q4_m1));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q4_0_m1_r4", 128u, &b->p_gemv_q4_m1_r4));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q8_0_m1", 128u, &b->p_gemv_q8_m1));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q8_0_m1_r4", 128u, &b->p_gemv_q8_m1_r4));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_bf16_m1", 128u, &b->p_gemv_bf16_m1));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_bf16_m1_r4", 128u, &b->p_gemv_bf16_m1_r4));
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q4_K_m1", 128u, &b->p_gemv_q4k_m1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q6_K_m1", 128u, &b->p_gemv_q6k_m1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_nvfp4_m1", 128u, &b->p_gemv_nvfp4_m1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_mxfp8_m1", 128u, &b->p_gemv_mxfp8_m1);
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_m4", 128u, &b->p_gemv_m4));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_m8", 128u, &b->p_gemv_m8));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_m16", 128u, &b->p_gemv_m16));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q4_0_m4", 128u, &b->p_gemv_q4_m4));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q4_0_m8", 128u, &b->p_gemv_q4_m8));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q4_0_m16", 128u, &b->p_gemv_q4_m16));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q8_0_m4", 128u, &b->p_gemv_q8_m4));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q8_0_m8", 128u, &b->p_gemv_q8_m8));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q8_0_m16", 128u, &b->p_gemv_q8_m16));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_bf16_m4", 128u, &b->p_gemv_bf16_m4));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_bf16_m8", 128u, &b->p_gemv_bf16_m8));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_bf16_m16", 128u, &b->p_gemv_bf16_m16));
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q4_K_m4", 128u, &b->p_gemv_q4k_m4);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q4_K_m8", 128u, &b->p_gemv_q4k_m8);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q6_K_m4", 128u, &b->p_gemv_q6k_m4);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q6_K_m8", 128u, &b->p_gemv_q6k_m8);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_nvfp4_m4", 128u, &b->p_gemv_nvfp4_m4);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_nvfp4_m8", 128u, &b->p_gemv_nvfp4_m8);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_mxfp8_m4", 128u, &b->p_gemv_mxfp8_m4);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_mxfp8_m8", 128u, &b->p_gemv_mxfp8_m8);
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_s1", 256u, &b->p_lm_s1));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_q4_0_s1_r2", 256u, &b->p_lm_q4_s1));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_q8_0_s1_r2", 256u, &b->p_lm_q8_s1));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_bf16_s1_r2", 256u, &b->p_lm_bf16_s1));
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_q4_K_s1_r2", 256u, &b->p_lm_q4k_s1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_q6_K_s1_r2", 256u, &b->p_lm_q6k_s1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_nvfp4_s1_r2", 256u, &b->p_lm_nvfp4_s1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_mxfp8_s1_r2", 256u, &b->p_lm_mxfp8_s1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_q4_0_m4_s1", 256u, &b->p_lm_q4_m4_s1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_q8_0_m4_s1", 256u, &b->p_lm_q8_m4_s1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_bf16_m4_s1", 256u, &b->p_lm_bf16_m4_s1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_q4_K_m4_s1", 256u, &b->p_lm_q4k_m4_s1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_q6_K_m4_s1", 256u, &b->p_lm_q6k_m4_s1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_nvfp4_m4_s1", 256u, &b->p_lm_nvfp4_m4_s1);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_mxfp8_m4_s1", 256u, &b->p_lm_mxfp8_m4_s1);
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_lm_argmax_s2", 256u, &b->p_lm_s2));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_bf16_m1_persist", 256u, &b->p_gemv_bf16_m1_pers));
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q4_0_m1_persist", 256u, &b->p_gemv_q4_m1_pers);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q4_K_m1_persist", 256u, &b->p_gemv_q4k_m1_pers);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_q6_K_m1_persist", 256u, &b->p_gemv_q6k_m1_pers);
    (void)dory2_metal_get_pipeline(b->metal, "gemv", "d2_gemv_nvfp4_m1_persist", 256u, &b->p_gemv_nvfp4_m1_pers);
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_logits_argmax_rows", 256u, &b->p_logits_argmax));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gemv", "d2_sample_batch_f32", 256u, &b->p_sample_batch));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gdp", "d2_gdp_conv1d_silu_batched", 256u, &b->p_gdp_conv_bat));
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gdp", "d2_gdp_recurrent_batched", 128u, &b->p_gdp_rec_bat));
    (void)dory2_metal_get_pipeline(b->metal, "gdp", "d2_gdp_recurrent_batched_2r", 32u, &b->p_gdp_rec_bat_2r);
    (void)dory2_metal_get_pipeline(b->metal, "gdp", "d2_gdp_recurrent_batched_1r", 32u, &b->p_gdp_rec_bat_1r);
    st = chk_st(st, dory2_metal_get_pipeline(b->metal, "gdp", "d2_gdp_copy_u32", 256u, &b->p_gdp_copy));
    if (dory2_metal_caps(b->metal)->has_nax_tensor_ops) {
        (void)dory2_metal_get_pipeline(b->metal, "gdp", "d2_gdp_wy_prep_f32", 128u, &b->p_gdp_wy_prep);
        (void)dory2_metal_get_pipeline(b->metal, "gdp", "d2_gdp_wy_scan_nax", 128u, &b->p_gdp_wy_scan);
    }

    if (dory2_metal_caps(b->metal)->has_nax_tensor_ops) {
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_m32_f16x", 128u, &b->p_nax_m32);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_m64_f16x", 128u, &b->p_nax_m64);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_m32_relu2_f16out", 128u, &b->p_nax_m32_relu2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_m64_relu2_f16out", 128u, &b->p_nax_m64_relu2);
        /* Single-buffered 8 KiB variants (per hw_ceiling_m5pro.json: 26.33 TF sb vs 17.32 TF db) */
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_0_m32_sb", 128u, &b->p_nax_q4_m32_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_0_m32_relu2_f16_sb", 128u, &b->p_nax_q4_m32_sb_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q8_0_m32_sb", 128u, &b->p_nax_q8_m32_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q8_0_m32_relu2_f16_sb", 128u, &b->p_nax_q8_m32_sb_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_bf16_m32_sb", 128u, &b->p_nax_bf16_m32_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_bf16_m32_relu2_f16_sb", 128u, &b->p_nax_bf16_m32_sb_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_0_m64_sb", 128u, &b->p_nax_q4_m64_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_0_m64_relu2_f16_sb", 128u, &b->p_nax_q4_m64_sb_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q8_0_m64_sb", 128u, &b->p_nax_q8_m64_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q8_0_m64_relu2_f16_sb", 128u, &b->p_nax_q8_m64_sb_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_bf16_m64_sb", 128u, &b->p_nax_bf16_m64_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_bf16_m64_relu2_f16_sb", 128u, &b->p_nax_bf16_m64_sb_r2);
        /* 16 KiB double-buffered variants (opt-in via DORY2_NAX_DB=1 or fallback) */
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_0_m32_db", 128u, &b->p_nax_q4_m32);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_0_m32_relu2_f16", 128u, &b->p_nax_q4_m32_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q8_0_m32_db", 128u, &b->p_nax_q8_m32);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q8_0_m32_relu2_f16", 128u, &b->p_nax_q8_m32_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_bf16_m32_db", 128u, &b->p_nax_bf16_m32);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_bf16_m32_relu2_f16", 128u, &b->p_nax_bf16_m32_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_0_m64_db", 128u, &b->p_nax_q4_m64);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_0_m64_relu2_f16", 128u, &b->p_nax_q4_m64_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q8_0_m64_db", 128u, &b->p_nax_q8_m64);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q8_0_m64_relu2_f16", 128u, &b->p_nax_q8_m64_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_bf16_m64_db", 128u, &b->p_nax_bf16_m64);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_bf16_m64_relu2_f16", 128u, &b->p_nax_bf16_m64_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_K_m32_sb", 128u, &b->p_nax_q4k_m32_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_K_m64_sb", 128u, &b->p_nax_q4k_m64);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_K_m64_relu2_f16_sb", 128u, &b->p_nax_q4k_m64_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q6_K_m32_sb", 128u, &b->p_nax_q6k_m32_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q6_K_m64_sb", 128u, &b->p_nax_q6k_m64);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q6_K_m64_relu2_f16_sb", 128u, &b->p_nax_q6k_m64_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_nvfp4_m32_sb", 128u, &b->p_nax_nvfp4_m32_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_nvfp4_m64_sb", 128u, &b->p_nax_nvfp4_m64);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_nvfp4_m64_relu2_f16_sb", 128u, &b->p_nax_nvfp4_m64_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_mxfp8_m32_sb", 128u, &b->p_nax_mxfp8_m32_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_mxfp8_m64_sb", 128u, &b->p_nax_mxfp8_m64);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_mxfp8_m64_relu2_f16_sb", 128u, &b->p_nax_mxfp8_m64_r2);
        /* Split-K NAX */
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q4_0_m8", 128u, &b->p_nax_sk_q4_m8);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q4_0_m8_relu2_f16", 128u, &b->p_nax_sk_q4_m8_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q4_0_m16", 128u, &b->p_nax_sk_q4_m16);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q4_0_m16_relu2_f16", 128u, &b->p_nax_sk_q4_m16_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q8_0_m8", 128u, &b->p_nax_sk_q8_m8);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q8_0_m8_relu2_f16", 128u, &b->p_nax_sk_q8_m8_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q8_0_m16", 128u, &b->p_nax_sk_q8_m16);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q8_0_m16_relu2_f16", 128u, &b->p_nax_sk_q8_m16_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_bf16_m8", 128u, &b->p_nax_sk_bf16_m8);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_bf16_m8_relu2_f16", 128u, &b->p_nax_sk_bf16_m8_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_bf16_m16", 128u, &b->p_nax_sk_bf16_m16);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_bf16_m16_relu2_f16", 128u, &b->p_nax_sk_bf16_m16_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q4_0_m32", 128u, &b->p_nax_sk_q4_m32);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q4_0_m32_relu2_f16", 128u, &b->p_nax_sk_q4_m32_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q8_0_m32", 128u, &b->p_nax_sk_q8_m32);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q8_0_m32_relu2_f16", 128u, &b->p_nax_sk_q8_m32_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_bf16_m32", 128u, &b->p_nax_sk_bf16_m32);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_bf16_m32_relu2_f16", 128u, &b->p_nax_sk_bf16_m32_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q4_K_m8", 128u, &b->p_nax_sk_q4k_m8);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q4_K_m8_relu2_f16", 128u, &b->p_nax_sk_q4k_m8_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q4_K_m16", 128u, &b->p_nax_sk_q4k_m16);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q4_K_m16_relu2_f16", 128u, &b->p_nax_sk_q4k_m16_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q4_K_m32", 128u, &b->p_nax_sk_q4k_m32);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q4_K_m32_relu2_f16", 128u, &b->p_nax_sk_q4k_m32_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q6_K_m8", 128u, &b->p_nax_sk_q6k_m8);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q6_K_m8_relu2_f16", 128u, &b->p_nax_sk_q6k_m8_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q6_K_m16", 128u, &b->p_nax_sk_q6k_m16);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q6_K_m16_relu2_f16", 128u, &b->p_nax_sk_q6k_m16_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q6_K_m32", 128u, &b->p_nax_sk_q6k_m32);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_q6_K_m32_relu2_f16", 128u, &b->p_nax_sk_q6k_m32_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_nvfp4_m8", 128u, &b->p_nax_sk_nvfp4_m8);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_nvfp4_m8_relu2_f16", 128u, &b->p_nax_sk_nvfp4_m8_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_nvfp4_m16", 128u, &b->p_nax_sk_nvfp4_m16);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_nvfp4_m16_relu2_f16", 128u, &b->p_nax_sk_nvfp4_m16_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_nvfp4_m32", 128u, &b->p_nax_sk_nvfp4_m32);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_nvfp4_m32_relu2_f16", 128u, &b->p_nax_sk_nvfp4_m32_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_mxfp8_m8", 128u, &b->p_nax_sk_mxfp8_m8);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_mxfp8_m8_relu2_f16", 128u, &b->p_nax_sk_mxfp8_m8_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_mxfp8_m16", 128u, &b->p_nax_sk_mxfp8_m16);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_mxfp8_m16_relu2_f16", 128u, &b->p_nax_sk_mxfp8_m16_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_mxfp8_m32", 128u, &b->p_nax_sk_mxfp8_m32);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_sk_mxfp8_m32_relu2_f16", 128u, &b->p_nax_sk_mxfp8_m32_r2);
        /* Wave 2 tg16 (16 KiB static extents) and BM=128 (8 KiB) prefill variants */
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_0_m64_tg16", 128u, &b->p_nax_q4_m64_tg16);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_0_m64_relu2_f16_tg16", 128u, &b->p_nax_q4_m64_tg16_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q8_0_m64_tg16", 128u, &b->p_nax_q8_m64_tg16);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q8_0_m64_relu2_f16_tg16", 128u, &b->p_nax_q8_m64_tg16_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_bf16_m64_tg16", 128u, &b->p_nax_bf16_m64_tg16);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_bf16_m64_relu2_f16_tg16", 128u, &b->p_nax_bf16_m64_tg16_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_K_m64_tg16", 128u, &b->p_nax_q4k_m64_tg16);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_K_m64_relu2_f16_tg16", 128u, &b->p_nax_q4k_m64_tg16_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q6_K_m64_tg16", 128u, &b->p_nax_q6k_m64_tg16);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q6_K_m64_relu2_f16_tg16", 128u, &b->p_nax_q6k_m64_tg16_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_nvfp4_m64_tg16", 128u, &b->p_nax_nvfp4_m64_tg16);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_nvfp4_m64_relu2_f16_tg16", 128u, &b->p_nax_nvfp4_m64_tg16_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_mxfp8_m64_tg16", 128u, &b->p_nax_mxfp8_m64_tg16);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_mxfp8_m64_relu2_f16_tg16", 128u, &b->p_nax_mxfp8_m64_tg16_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_0_m128_sb", 128u, &b->p_nax_q4_m128_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_0_m128_relu2_f16_sb", 128u, &b->p_nax_q4_m128_sb_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q8_0_m128_sb", 128u, &b->p_nax_q8_m128_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q8_0_m128_relu2_f16_sb", 128u, &b->p_nax_q8_m128_sb_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_bf16_m128_sb", 128u, &b->p_nax_bf16_m128_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_bf16_m128_relu2_f16_sb", 128u, &b->p_nax_bf16_m128_sb_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_K_m128_sb", 128u, &b->p_nax_q4k_m128_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q4_K_m128_relu2_f16_sb", 128u, &b->p_nax_q4k_m128_sb_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q6_K_m128_sb", 128u, &b->p_nax_q6k_m128_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_q6_K_m128_relu2_f16_sb", 128u, &b->p_nax_q6k_m128_sb_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_nvfp4_m128_sb", 128u, &b->p_nax_nvfp4_m128_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_nvfp4_m128_relu2_f16_sb", 128u, &b->p_nax_nvfp4_m128_sb_r2);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_mxfp8_m128_sb", 128u, &b->p_nax_mxfp8_m128_sb);
        (void)dory2_metal_get_pipeline(b->metal, "nax", "d2_nax_mxfp8_m128_relu2_f16_sb", 128u, &b->p_nax_mxfp8_m128_sb_r2);
        if (!b->p_nax_q4_m64_sb_r2 && !b->warned_sb_fallback) {
            fprintf(stderr, "[dory2_mac] WARN: single-buffered NAX m64_relu2_f16_sb missing; falling back\n");
            b->warned_sb_fallback = true;
        }
    }

    (void)dory2_metal_get_pipeline(b->metal, "lora", "d2_lora_proj_a_small_bf16", 128u, &b->p_lora_a_bf16);
    (void)dory2_metal_get_pipeline(b->metal, "lora", "d2_lora_proj_a_small_f16", 128u, &b->p_lora_a_f16);
    (void)dory2_metal_get_pipeline(b->metal, "lora", "d2_lora_proj_a_small_f32", 128u, &b->p_lora_a_f32);
    (void)dory2_metal_get_pipeline(b->metal, "lora", "d2_lora_proj_a_small_q8_0", 128u, &b->p_lora_a_q8);
    (void)dory2_metal_get_pipeline(b->metal, "lora", "d2_lora_add_b_small_bf16", 128u, &b->p_lora_b_bf16);
    (void)dory2_metal_get_pipeline(b->metal, "lora", "d2_lora_add_b_small_f16", 128u, &b->p_lora_b_f16);
    (void)dory2_metal_get_pipeline(b->metal, "lora", "d2_lora_add_b_small_f32", 128u, &b->p_lora_b_f32);
    (void)dory2_metal_get_pipeline(b->metal, "lora", "d2_lora_add_b_small_q8_0", 128u, &b->p_lora_b_q8);
    (void)dory2_metal_get_pipeline(b->metal, "lora", "d2_lora_proj_a_tiled_bf16", 128u, &b->p_lora_a_tiled_bf16);
    (void)dory2_metal_get_pipeline(b->metal, "lora", "d2_lora_proj_a_tiled_f16", 128u, &b->p_lora_a_tiled_f16);
    (void)dory2_metal_get_pipeline(b->metal, "lora", "d2_lora_proj_a_tiled_f32", 128u, &b->p_lora_a_tiled_f32);
    (void)dory2_metal_get_pipeline(b->metal, "lora", "d2_lora_add_b_tiled_bf16", 128u, &b->p_lora_b_tiled_bf16);
    (void)dory2_metal_get_pipeline(b->metal, "lora", "d2_lora_add_b_tiled_f16", 128u, &b->p_lora_b_tiled_f16);
    (void)dory2_metal_get_pipeline(b->metal, "lora", "d2_lora_add_b_tiled_f32", 128u, &b->p_lora_b_tiled_f32);

    if (b->ff) {
        st = chk_st(st, dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_embed_int8row", 256u, &b->p_fitq_embed));
        st = chk_st(st, dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_fwht", 32u, &b->p_fitq_fwht));
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_fwht_out_relu2_fwht_in", 32u, &b->p_fitq_fwht_mlp_bridge);
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_fwht_out4", 32u, &b->p_fitq_fwht_out4);
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_gdp_group_rmsnorm_fwht_in", 96u, &b->p_fitq_gn_silu_fwht);
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_rmsnorm_fwht_in", 256u, &b->p_fitq_rmsnorm_fwht);
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_loop_ad_up_add_bf16_fwht_in_m1", 256u, &b->p_fitq_loop_ad_up_bf16_fwht_m1);
        st = chk_st(st, dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_gemv_m1", 128u, &b->p_fitq_gemv_m1));
        st = chk_st(st, dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_gemv_multi", 128u, &b->p_fitq_gemv_multi));
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_gemv_m1_rot128", 256u, &b->p_fitq_gemv_m1_rot128);
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_proj4_m1_rot128", 256u, &b->p_fitq_proj4_m1_rot128);
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_lm_argmax_plain8_s1", 256u, &b->p_fitq_lm_plain8_s1);
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_lm_argmax_plain8_m4_s1", 256u, &b->p_fitq_lm_plain8_m4_s1);
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_nax_lm_argmax_plain8_m32_s1", 128u, &b->p_fitq_nax_lm_plain8_m32_s1);
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_gemm_nax_m32", 128u, &b->p_fitq_gemm_m32);
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_gemm_nax_m64", 128u, &b->p_fitq_gemm_m64);
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_gemm_nax_m128", 128u, &b->p_fitq_gemm_m128);
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_nax_sk_m8", 128u, &b->p_fitq_nax_sk_m8);
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_nax_sk_m16", 128u, &b->p_fitq_nax_sk_m16);
        (void)dory2_metal_get_pipeline(b->metal, "fitq", "d2_fitq_nax_sk_m32", 128u, &b->p_fitq_nax_sk_m32);
        const dory2_fitq_code_t hot_codes[6] = {
            DORY2_FITQ_CODE_FQ4, DORY2_FITQ_CODE_FQ4P5, DORY2_FITQ_CODE_FQ5,
            DORY2_FITQ_CODE_FQ5P5, DORY2_FITQ_CODE_FQ6, DORY2_FITQ_CODE_PLAIN8
        };
        for (int ci = 0; ci < 6; ++ci) {
            dory2_fitq_code_t c = hot_codes[ci];
            const char *cn = dory2_fitq_code_info(c)->name;
            char fn[96];
            snprintf(fn, sizeof(fn), "d2_fitq_gemv_%s_m1", cn);
            (void)dory2_metal_get_pipeline(b->metal, "fitq", fn, 128u, &b->p_fitq_gemv_code_m1[c]);
            snprintf(fn, sizeof(fn), "d2_fitq_gemv_%s_multi", cn);
            (void)dory2_metal_get_pipeline(b->metal, "fitq", fn, 128u, &b->p_fitq_gemv_code_multi[c]);
            snprintf(fn, sizeof(fn), "d2_fitq_gemv_%s_m1_rot128", cn);
            (void)dory2_metal_get_pipeline(b->metal, "fitq", fn, 256u, &b->p_fitq_gemv_code_m1_rot128[c]);
            if (c != DORY2_FITQ_CODE_PLAIN8) {
                snprintf(fn, sizeof(fn), "d2_fitq_proj4_%s_m1_rot128", cn);
                (void)dory2_metal_get_pipeline(b->metal, "fitq", fn, 256u, &b->p_fitq_proj4_code_m1_rot128[c]);
            }
            snprintf(fn, sizeof(fn), "d2_fitq_gemm_nax_%s_m32", cn);
            (void)dory2_metal_get_pipeline(b->metal, "fitq", fn, 128u, &b->p_fitq_gemm_code_m32[c]);
            snprintf(fn, sizeof(fn), "d2_fitq_gemm_nax_%s_m64", cn);
            (void)dory2_metal_get_pipeline(b->metal, "fitq", fn, 128u, &b->p_fitq_gemm_code_m64[c]);
            snprintf(fn, sizeof(fn), "d2_fitq_gemm_nax_%s_m128", cn);
            (void)dory2_metal_get_pipeline(b->metal, "fitq", fn, 128u, &b->p_fitq_gemm_code_m128[c]);
            snprintf(fn, sizeof(fn), "d2_fitq_nax_sk_%s_m8", cn);
            (void)dory2_metal_get_pipeline(b->metal, "fitq", fn, 128u, &b->p_fitq_nax_sk_code_m8[c]);
            snprintf(fn, sizeof(fn), "d2_fitq_nax_sk_%s_m16", cn);
            (void)dory2_metal_get_pipeline(b->metal, "fitq", fn, 128u, &b->p_fitq_nax_sk_code_m16[c]);
            snprintf(fn, sizeof(fn), "d2_fitq_nax_sk_%s_m32", cn);
            (void)dory2_metal_get_pipeline(b->metal, "fitq", fn, 128u, &b->p_fitq_nax_sk_code_m32[c]);
        }
    }
    return st;
}

static inline bool wview_has_lora(const d2_wview_t *w, int32_t lora_id) {
    return lora_id >= 0 && (uint32_t)lora_id < DORY2_MAX_LORA_ADAPTERS &&
           ((w->lora_mask & (uint8_t)(1u << (uint32_t)lora_id)) != 0u);
}

static dory2_status_t resolve_req_lora_id(const dory2_mac_backend_t *b, const dory2_gen_request_t *req, int32_t *out_id) {
    int32_t lid = req->lora_explicit ? req->lora_id : b->default_lora_id;
    if (lid < -1 || lid >= (int32_t)b->n_loras) return DORY2_ERR_INVALID_ARG;
    *out_id = lid;
    return DORY2_OK;
}

static uint64_t lora_ns_hash(const dory2_mac_backend_t *b, int32_t lora_id) {
    if (lora_id >= 0 && (uint32_t)lora_id < b->n_loras) return b->lora_hashes[lora_id];
    return 0u;
}

static uint64_t slot_ns_hash(const dory2_mac_backend_t *b, int32_t lora_id, uint32_t loops) {
    return lora_ns_hash(b, lora_id) ^ ((uint64_t)loops * UINT64_C(0x9E3779B97F4A7C15));
}

static void enc_lora_delta_off(dory2_mac_backend_t *b, dory2_metal_enc_t *enc,
                               const d2_wview_t *w, int32_t lora_id, dory2_metal_buf_t *x_f16, size_t x_off,
                               dory2_metal_buf_t *y, uint32_t M, uint32_t N, uint32_t K, bool out_f16) {
    if (!wview_has_lora(w, lora_id) || !b->s_lora_mid) return;
    const d2_wview_lora_t *wl = &w->lora[lora_id];
    const bool use_tiled_a = (M > 8u) && (wl->dt_a != DORY2_TYPE_Q8_0);
    const bool use_tiled_b = (M > 8u) && (wl->dt_b != DORY2_TYPE_Q8_0);
    dory2_metal_pipe_t *pa_tiled = (wl->dt_a == DORY2_TYPE_F32) ? b->p_lora_a_tiled_f32
                                 : (wl->dt_a == DORY2_TYPE_F16) ? b->p_lora_a_tiled_f16
                                 : (wl->dt_a == DORY2_TYPE_BF16) ? b->p_lora_a_tiled_bf16
                                 : NULL;
    dory2_metal_pipe_t *pb_tiled = (wl->dt_b == DORY2_TYPE_F32) ? b->p_lora_b_tiled_f32
                                 : (wl->dt_b == DORY2_TYPE_F16) ? b->p_lora_b_tiled_f16
                                 : (wl->dt_b == DORY2_TYPE_BF16) ? b->p_lora_b_tiled_bf16
                                 : NULL;
    dory2_metal_pipe_t *pa = (use_tiled_a && pa_tiled) ? pa_tiled
                           : (wl->dt_a == DORY2_TYPE_F32)  ? b->p_lora_a_f32
                           : (wl->dt_a == DORY2_TYPE_F16)  ? b->p_lora_a_f16
                           : (wl->dt_a == DORY2_TYPE_Q8_0) ? b->p_lora_a_q8
                           : b->p_lora_a_bf16;
    dory2_metal_pipe_t *pb = (use_tiled_b && pb_tiled) ? pb_tiled
                           : (wl->dt_b == DORY2_TYPE_F32)  ? b->p_lora_b_f32
                           : (wl->dt_b == DORY2_TYPE_F16)  ? b->p_lora_b_f16
                           : (wl->dt_b == DORY2_TYPE_Q8_0) ? b->p_lora_b_q8
                           : b->p_lora_b_bf16;
    if (!pa || !pb) {
        if (!b->warned_lora_missing) {
            fprintf(stderr, "[dory2_mac] WARN: dory2_lora.metal kernels unavailable; skipping LoRA delta\n");
            b->warned_lora_missing = true;
        }
        return;
    }
    const bool a_is_tiled = (use_tiled_a && pa == pa_tiled);
    const bool b_is_tiled = (use_tiled_b && pb == pb_tiled);
    /* Match shaders/dory2_lora.metal D2LoraArgs and buffer bindings exactly */
    d2_sh_lora_args_t aa = {
        M, K, wl->rank, wl->rank,
        wl->scale, 0u, 0u, 1u, 0u, 0u, 0u, 0u
    };
    dory2_metal_enc_set_pipe(enc, pa);
    dory2_metal_enc_set_buf(enc, 0, wl->a, 0);
    dory2_metal_enc_set_buf(enc, 1, x_f16, x_off);
    dory2_metal_enc_set_buf(enc, 2, b->dummy_buf, 0);
    dory2_metal_enc_set_buf(enc, 3, b->dummy_buf, 0);
    dory2_metal_enc_set_buf(enc, 4, b->s_lora_mid, 0);
    dory2_metal_enc_set_bytes(enc, 5, &aa, sizeof(aa));
    if (a_is_tiled) {
        dory2_metal_enc_dispatch(enc, dory2_d3((wl->rank + 31u) / 32u, (M + 31u) / 32u, 1u), dory2_d3(128u, 1u, 1u));
    } else {
        dory2_metal_enc_dispatch(enc, dory2_d3((wl->rank + 1u) / 2u, (M + 7u) / 8u, 1u), dory2_d3(128u, 1u, 1u));
    }

    d2_sh_lora_args_t ab = {
        M, K, N, wl->rank,
        wl->scale, 0u, 0u, 0u, out_f16 ? 1u : 0u, 0u, 0u, 0u
    };
    dory2_metal_enc_set_pipe(enc, pb);
    dory2_metal_enc_set_buf(enc, 0, wl->b, 0);
    dory2_metal_enc_set_buf(enc, 1, b->s_lora_mid, 0);
    dory2_metal_enc_set_buf(enc, 2, b->dummy_buf, 0);
    if (b_is_tiled) {
        /* DEF_LORA_TILED binds gate at buffer(3), Y at buffer(4), args at buffer(5) */
        dory2_metal_enc_set_buf(enc, 3, b->dummy_buf, 0);
        dory2_metal_enc_set_buf(enc, 4, y, 0);
        dory2_metal_enc_set_bytes(enc, 5, &ab, sizeof(ab));
        dory2_metal_enc_dispatch(enc, dory2_d3((N + 31u) / 32u, (M + 31u) / 32u, 1u), dory2_d3(128u, 1u, 1u));
    } else {
        dory2_metal_enc_set_buf(enc, 3, y, 0);
        dory2_metal_enc_set_bytes(enc, 4, &ab, sizeof(ab));
        dory2_metal_enc_dispatch(enc, dory2_d3((N + 3u) / 4u, (M + 7u) / 8u, 1u), dory2_d3(128u, 1u, 1u));
    }
}

static dory2_metal_enc_t *prof_switch_fitq(dory2_mac_backend_t *b, dory2_metal_enc_t *enc, d2_prof_cat_t next_cat);

static uint32_t fitq_eff_a8_bs(const dory2_mac_backend_t *b, uint32_t K) {
    uint32_t bs = (b->ff && b->ff->a8_block_size > 0u) ? b->ff->a8_block_size : 128u;
    if (bs > K) bs = K;
    while (bs > 16u && (K % bs) != 0u) bs >>= 1;
    return bs;
}

static dory2_metal_buf_t *enc_fitq_prepare_x(
    dory2_mac_backend_t *b, dory2_metal_enc_t *enc,
    const d2_wview_t *w, dory2_metal_buf_t *x_f16, size_t x_off,
    uint32_t M, uint32_t K, uint32_t act_mode, uint32_t a8_bs,
    size_t *out_x_off, dory2_metal_buf_t **out_scale, dory2_metal_buf_t **out_suma)
{
    if (out_scale) *out_scale = b->s_fitq_xscale;
    if (out_suma)  *out_suma  = b->s_fitq_xsuma;
    if (w->fitq_rot_in <= 1u && act_mode == 0u) {
        *out_x_off = x_off;
        return x_f16;
    }
    if (b->fitq_xc.valid &&
        b->fitq_xc.src_buf == x_f16 && b->fitq_xc.src_off == x_off &&
        b->fitq_xc.sin_buf == w->fitq_sin_buf && b->fitq_xc.sin_off == w->fitq_sin_off &&
        b->fitq_xc.M == M && b->fitq_xc.K == K && b->fitq_xc.rot_in == w->fitq_rot_in &&
        b->fitq_xc.act_mode == act_mode && b->fitq_xc.a8_bs == a8_bs) {
        if (__builtin_expect(b->profile_ops, 0)) { b->prof_fwht_calls++; b->prof_fwht_hits++; }
        *out_x_off = 0u;
        if (out_scale) *out_scale = b->fitq_xc.dst_scale ? b->fitq_xc.dst_scale : b->s_fitq_xscale;
        if (out_suma)  *out_suma  = b->fitq_xc.dst_suma  ? b->fitq_xc.dst_suma  : b->s_fitq_xsuma;
        return b->fitq_xc.dst_buf ? b->fitq_xc.dst_buf : b->s_fitq_x;
    }
    d2_prof_cat_t saved_cat = (b->profile_ops && b->prof_cat_p) ? *b->prof_cat_p : D2_PROF_EMBED;
    if (__builtin_expect(b->profile_ops, 0)) {
        b->prof_fwht_calls++;
        enc = prof_switch_fitq(b, enc, D2_PROF_FITQ_FWHT_IN);
    }
    uint32_t eff_blk = (w->fitq_rot_in > 1u) ? w->fitq_rot_in : a8_bs;
    D2FitqFwhtArgs fa = { M, K, w->fitq_rot_in, 0u, 1u, act_mode, 0u, a8_bs };
    dory2_metal_enc_set_pipe(enc, b->p_fitq_fwht);
    dory2_metal_enc_set_buf(enc, 0, x_f16, x_off);
    dory2_metal_enc_set_buf(enc, 1, w->fitq_sin_buf ? w->fitq_sin_buf : b->dummy_buf, w->fitq_sin_off);
    dory2_metal_enc_set_buf(enc, 2, b->s_fitq_x, 0);
    dory2_metal_enc_set_buf(enc, 3, b->s_fitq_xscale, 0);
    dory2_metal_enc_set_buf(enc, 4, b->s_fitq_xsuma, 0);
    dory2_metal_enc_set_bytes(enc, 5, &fa, sizeof(fa));
    dory2_metal_enc_dispatch(enc, dory2_d3(K / eff_blk, M, 1u), dory2_d3(32u, 1u, 1u));
    if (__builtin_expect(b->profile_ops, 0)) (void)prof_switch_fitq(b, enc, saved_cat);

    b->fitq_xc.valid = true;
    b->fitq_xc.src_buf = x_f16;
    b->fitq_xc.src_off = x_off;
    b->fitq_xc.sin_buf = w->fitq_sin_buf;
    b->fitq_xc.sin_off = w->fitq_sin_off;
    b->fitq_xc.dst_buf = b->s_fitq_x;
    b->fitq_xc.dst_scale = b->s_fitq_xscale;
    b->fitq_xc.dst_suma = b->s_fitq_xsuma;
    b->fitq_xc.M = M;
    b->fitq_xc.K = K;
    b->fitq_xc.rot_in = w->fitq_rot_in;
    b->fitq_xc.act_mode = act_mode;
    b->fitq_xc.a8_bs = a8_bs;
    *out_x_off = 0u;
    return b->s_fitq_x;
}

static dory2_metal_pipe_t *fitq_pick_sk_pipe(const dory2_mac_backend_t *b, const d2_wview_t *w,
                                             uint32_t M, uint32_t N, uint32_t K) {
    if (M < b->fitq_nax_min_m || M > 32u || b->fitq_gemm_act_mode != 0u) return NULL;
    if ((K % 256u) != 0u || (N % 32u) != 0u) return NULL;
    dory2_fitq_code_t c = w->fitq_code;
    if (M <= 8u)  return b->p_fitq_nax_sk_code_m8[c]  ? b->p_fitq_nax_sk_code_m8[c]  : b->p_fitq_nax_sk_m8;
    if (M <= 16u) return b->p_fitq_nax_sk_code_m16[c] ? b->p_fitq_nax_sk_code_m16[c] : b->p_fitq_nax_sk_m16;
    return b->p_fitq_nax_sk_code_m32[c] ? b->p_fitq_nax_sk_code_m32[c] : b->p_fitq_nax_sk_m32;
}

static bool fitq_will_use_nax(const dory2_mac_backend_t *b, const d2_wview_t *w,
                              uint32_t M, uint32_t N, uint32_t K) {
    if (fitq_pick_sk_pipe(b, w, M, N, K) != NULL) return true;
    return (M >= 16u && (N % 16u) == 0u && (K % 64u) == 0u &&
            (b->p_fitq_gemm_code_m128[w->fitq_code] || b->p_fitq_gemm_code_m64[w->fitq_code] ||
             b->p_fitq_gemm_code_m32[w->fitq_code] || b->p_fitq_gemm_m128 ||
             b->p_fitq_gemm_m64 || b->p_fitq_gemm_m32));
}

static void enc_fitq_linear_ex(
    dory2_mac_backend_t *b, dory2_metal_enc_t *enc,
    const d2_wview_t *w, int32_t lora_id, dory2_metal_buf_t *x_f16, size_t x_off,
    dory2_metal_buf_t *y, uint32_t M, uint32_t N, uint32_t K,
    bool relu2_out, bool out_f16, bool skip_out_rot, const d2_wview_t *chain_mlp_down)
{
    bool w_lora = wview_has_lora(w, lora_id);
    bool defer_relu2 = (w_lora && relu2_out);
    bool post_r2 = defer_relu2 ? false : relu2_out;
    bool post_f16 = defer_relu2 ? false : out_f16;
    dory2_metal_buf_t *post_y = defer_relu2 ? b->s_mlp_h : y;
    bool need_out_rot = (w->fitq_rot_out > 1u) && !skip_out_rot;
    bool can_chain_mlp = (chain_mlp_down != NULL && b->fitq_use_fused && !w_lora &&
                          !wview_has_lora(chain_mlp_down, lora_id) && w->fitq_rot_out == 128u &&
                          w->fitq_sout_buf != NULL && chain_mlp_down->is_fitq &&
                          chain_mlp_down->fitq_rot_in == 128u && (N % 128u) == 0u &&
                          post_r2 && post_f16 && !skip_out_rot);
    uint32_t down_act_mode = 0u, down_a8_bs = 128u;
    if (can_chain_mlp) {
        bool down_nax = fitq_will_use_nax(b, chain_mlp_down, M, (uint32_t)chain_mlp_down->rows, N);
        down_act_mode = down_nax ? b->fitq_gemm_act_mode : b->fitq_gemv_act_mode;
        down_a8_bs = fitq_eff_a8_bs(b, N);
        if (down_a8_bs > 128u) down_a8_bs = 128u;
    }

    /* When rot_out > 1, matmul writes unrotated FP32 (into s_mlp_h if post_f16, else post_y),
     * then dir=1 FWHT + out_signs writes final output (fusing relu2 + f16 for mlp_up). */
    bool mm_r2  = (w->fitq_rot_out > 1u) ? false : post_r2;
    bool mm_f16 = (w->fitq_rot_out > 1u) ? false : post_f16;
    dory2_metal_buf_t *mm_y = ((w->fitq_rot_out > 1u) && post_f16) ? b->s_mlp_h : post_y;

    dory2_metal_pipe_t *psk = fitq_pick_sk_pipe(b, w, M, N, K);
    bool can_std_nax = (M >= 16u && (N % 16u) == 0u && (K % 64u) == 0u &&
                        (b->p_fitq_gemm_code_m128[w->fitq_code] || b->p_fitq_gemm_code_m64[w->fitq_code] ||
                         b->p_fitq_gemm_code_m32[w->fitq_code] || b->p_fitq_gemm_m128 ||
                         b->p_fitq_gemm_m64 || b->p_fitq_gemm_m32));
    bool use_nax = (psk != NULL) || can_std_nax;
    uint32_t act_mode = (psk != NULL) ? 0u : (use_nax ? b->fitq_gemm_act_mode : b->fitq_gemv_act_mode);
    if (w->fitq_rot_in <= 1u && act_mode == 2u) act_mode = 0u; /* FORMAT.md §4: unrotated -> A16 */
    uint32_t a8_bs = fitq_eff_a8_bs(b, K);
    if (w->fitq_rot_in > 1u && a8_bs > w->fitq_rot_in) a8_bs = w->fitq_rot_in;

    size_t rx_off = 0u;
    dory2_metal_buf_t *rx_scale = NULL, *rx_suma = NULL;
    d2_prof_cat_t saved_cat = (b->profile_ops && b->prof_cat_p) ? *b->prof_cat_p : D2_PROF_EMBED;
    dory2_metal_buf_t *rx_buf = enc_fitq_prepare_x(b, enc, w, x_f16, x_off, M, K, act_mode, a8_bs,
                                                   &rx_off, &rx_scale, &rx_suma);
    if (__builtin_expect(b->profile_ops && b->prof_enc_p, 0)) enc = *b->prof_enc_p;
    if (__builtin_expect(b->profile_ops && saved_cat != D2_PROF_LM_HEAD, 0)) {
        enc = prof_switch_fitq(b, enc, D2_PROF_FITQ_MM);
    }

    if (psk != NULL) {
        D2FitqGemmArgs ga = {
            M, N, K, (uint32_t)w->fitq_code, w->fitq_unit, w->fitq_centre,
            0u, a8_bs, mm_r2 ? 1u : 0u, mm_f16 ? 1u : 0u, 0u, 0u
        };
        dory2_metal_enc_set_pipe(enc, psk);
        dory2_metal_enc_set_buf(enc, 0, w->buf, w->off);
        dory2_metal_enc_set_buf(enc, 1, w->fitq_srow_buf, w->fitq_srow_off);
        dory2_metal_enc_set_buf(enc, 2, rx_buf, rx_off);
        dory2_metal_enc_set_buf(enc, 3, rx_scale, 0);
        dory2_metal_enc_set_buf(enc, 4, rx_suma, 0);
        dory2_metal_enc_set_buf(enc, 5, mm_y, 0);
        dory2_metal_enc_set_bytes(enc, 6, &ga, sizeof(ga));
        dory2_metal_enc_set_buf(enc, 7, w->fitq_sout_buf ? w->fitq_sout_buf : b->dummy_buf, w->fitq_sout_off);
        dory2_metal_enc_set_tg_mem(enc, 0, 16384u);
        dory2_metal_enc_dispatch(enc, dory2_d3(N / 32u, 1u, 1u), dory2_d3(128u, 1u, 1u));
        goto fitq_out_rot;
    }

    if (can_std_nax) {
        uint32_t bm = (M >= 48u) ? 64u : 32u;
        dory2_metal_pipe_t *p = NULL;
        if (b->fitq_use_m128 && M >= 128u && act_mode == 0u && (K & 63u) == 0u) {
            p = b->p_fitq_gemm_code_m128[w->fitq_code] ? b->p_fitq_gemm_code_m128[w->fitq_code] : b->p_fitq_gemm_m128;
            if (p) bm = 128u;
        }
        if (!p) {
            p = (bm == 64u)
                ? (b->p_fitq_gemm_code_m64[w->fitq_code] ? b->p_fitq_gemm_code_m64[w->fitq_code] : b->p_fitq_gemm_m64)
                : (b->p_fitq_gemm_code_m32[w->fitq_code] ? b->p_fitq_gemm_code_m32[w->fitq_code] : b->p_fitq_gemm_m32);
        }
        if (!p) {
            bm = (bm == 64u) ? 32u : 64u;
            p = (bm == 64u)
                ? (b->p_fitq_gemm_code_m64[w->fitq_code] ? b->p_fitq_gemm_code_m64[w->fitq_code] : b->p_fitq_gemm_m64)
                : (b->p_fitq_gemm_code_m32[w->fitq_code] ? b->p_fitq_gemm_code_m32[w->fitq_code] : b->p_fitq_gemm_m32);
        }
        if (p) {
            uint32_t flags = 0u;
            if (act_mode == 2u && w->fitq_code >= DORY2_FITQ_CODE_FQ5) flags |= 1u; /* signed-i8 q^0x80 */
            D2FitqGemmArgs ga = {
                M, N, K, (uint32_t)w->fitq_code, w->fitq_unit, w->fitq_centre,
                act_mode, a8_bs, mm_r2 ? 1u : 0u, mm_f16 ? 1u : 0u, flags, 0u
            };
            dory2_metal_enc_set_pipe(enc, p);
            dory2_metal_enc_set_buf(enc, 0, w->buf, w->off);
            dory2_metal_enc_set_buf(enc, 1, w->fitq_srow_buf, w->fitq_srow_off);
            dory2_metal_enc_set_buf(enc, 2, rx_buf, rx_off);
            dory2_metal_enc_set_buf(enc, 3, rx_scale, 0);
            dory2_metal_enc_set_buf(enc, 4, rx_suma, 0);
            dory2_metal_enc_set_buf(enc, 5, mm_y, 0);
            dory2_metal_enc_set_bytes(enc, 6, &ga, sizeof(ga));
            dory2_metal_enc_set_buf(enc, 7, w->fitq_sout_buf ? w->fitq_sout_buf : b->dummy_buf, w->fitq_sout_off);
            dory2_metal_enc_set_tg_mem(enc, 0, 16384u);
            dory2_metal_enc_dispatch(enc, dory2_d3((N + 63u) / 64u, (M + bm - 1u) / bm, 1u), dory2_d3(128u, 1u, 1u));
            goto fitq_out_rot;
        }
    }

    if (M == 1u && b->fitq_use_fused && need_out_rot && w->fitq_rot_out == 128u &&
        w->fitq_sout_buf != NULL && (N % 128u) == 0u && !w_lora) {
        dory2_metal_pipe_t *pr = b->p_fitq_gemv_code_m1_rot128[w->fitq_code]
                               ? b->p_fitq_gemv_code_m1_rot128[w->fitq_code]
                               : b->p_fitq_gemv_m1_rot128;
        bool chain_now = (can_chain_mlp && act_mode == down_act_mode && a8_bs == down_a8_bs);
        if (pr && (chain_now || N >= b->fitq_rot128_min_n)) {
            /* Write chained MLP output into s_mlp_h (disjoint from rx_buf=s_fitq_x) to avoid aliasing! */
            dory2_metal_buf_t *rot_dst = chain_now ? b->s_mlp_h : post_y;
            D2FitqGemvArgs ga = {
                1u, N, K, (uint32_t)w->fitq_code, w->fitq_unit, w->fitq_centre,
                act_mode, a8_bs, post_r2 ? 1u : 0u, post_f16 ? 1u : 0u, 0u, chain_now ? 1u : 0u
            };
            dory2_metal_enc_set_pipe(enc, pr);
            dory2_metal_enc_set_buf(enc, 0, w->buf, w->off);
            dory2_metal_enc_set_buf(enc, 1, w->fitq_srow_buf, w->fitq_srow_off);
            dory2_metal_enc_set_buf(enc, 2, rx_buf, rx_off);
            dory2_metal_enc_set_buf(enc, 3, rx_scale, 0);
            dory2_metal_enc_set_buf(enc, 4, rx_suma, 0);
            dory2_metal_enc_set_buf(enc, 5, rot_dst, 0);
            dory2_metal_enc_set_bytes(enc, 6, &ga, sizeof(ga));
            dory2_metal_enc_set_buf(enc, 7, w->fitq_sout_buf, w->fitq_sout_off);
            dory2_metal_enc_set_buf(enc, 8, (chain_now && chain_mlp_down->fitq_sin_buf) ? chain_mlp_down->fitq_sin_buf : b->dummy_buf,
                                    chain_now ? chain_mlp_down->fitq_sin_off : 0u);
            dory2_metal_enc_set_buf(enc, 9, chain_now ? b->s_fitq_xscale2 : b->dummy_buf, 0);
            dory2_metal_enc_set_buf(enc, 10, chain_now ? b->s_fitq_xsuma2 : b->dummy_buf, 0);
            dory2_metal_enc_dispatch(enc, dory2_d3(N / 128u, 1u, 1u), dory2_d3(256u, 1u, 1u));
            if (chain_now) {
                b->fitq_xc.valid = true;
                b->fitq_xc.src_buf = y; /* b->s_mlp_h_f16 logical input to mlp_down */
                b->fitq_xc.src_off = 0u;
                b->fitq_xc.sin_buf = chain_mlp_down->fitq_sin_buf;
                b->fitq_xc.sin_off = chain_mlp_down->fitq_sin_off;
                b->fitq_xc.dst_buf = b->s_mlp_h;
                b->fitq_xc.dst_scale = b->s_fitq_xscale2;
                b->fitq_xc.dst_suma = b->s_fitq_xsuma2;
                b->fitq_xc.M = 1u;
                b->fitq_xc.K = N;
                b->fitq_xc.rot_in = 128u;
                b->fitq_xc.act_mode = down_act_mode;
                b->fitq_xc.a8_bs = down_a8_bs;
            }
            if (__builtin_expect(b->profile_ops, 0)) enc = prof_switch_fitq(b, enc, saved_cat);
            return;
        }
    }

    {
        size_t x_elem_b = (act_mode == 2u) ? 1u : ((act_mode == 1u) ? 4u : 2u);
        uint32_t n_a8_blk = K / a8_bs;
        uint32_t rem = M, moff = 0u;
        while (rem > 0u) {
            uint32_t tm = (rem == 1u) ? 1u : ((rem > 16u) ? 16u : rem);
            dory2_metal_pipe_t *p = (tm == 1u)
                ? (b->p_fitq_gemv_code_m1[w->fitq_code] ? b->p_fitq_gemv_code_m1[w->fitq_code] : b->p_fitq_gemv_m1)
                : (b->p_fitq_gemv_code_multi[w->fitq_code] ? b->p_fitq_gemv_code_multi[w->fitq_code] : b->p_fitq_gemv_multi);
            D2FitqGemvArgs ga = {
                tm, N, K, (uint32_t)w->fitq_code, w->fitq_unit, w->fitq_centre,
                act_mode, a8_bs, mm_r2 ? 1u : 0u, mm_f16 ? 1u : 0u, 0u, 0u
            };
            dory2_metal_enc_set_pipe(enc, p);
            dory2_metal_enc_set_buf(enc, 0, w->buf, w->off);
            dory2_metal_enc_set_buf(enc, 1, w->fitq_srow_buf, w->fitq_srow_off);
            dory2_metal_enc_set_buf(enc, 2, rx_buf, rx_off + (size_t)moff * K * x_elem_b);
            dory2_metal_enc_set_buf(enc, 3, rx_scale, (size_t)moff * n_a8_blk * 4u);
            dory2_metal_enc_set_buf(enc, 4, rx_suma, (size_t)moff * n_a8_blk * 4u);
            dory2_metal_enc_set_buf(enc, 5, mm_y, (size_t)moff * N * (mm_f16 ? 2u : 4u));
            dory2_metal_enc_set_bytes(enc, 6, &ga, sizeof(ga));
            dory2_metal_enc_dispatch(enc, dory2_d3(N / 16u, 1u, 1u), dory2_d3(128u, 1u, 1u));
            moff += tm;
            rem -= tm;
        }
    }

fitq_out_rot:
    if (need_out_rot && can_chain_mlp && b->p_fitq_fwht_mlp_bridge) {
        if (__builtin_expect(b->profile_ops, 0)) enc = prof_switch_fitq(b, enc, D2_PROF_FITQ_FWHT_OUT);
        D2FitqFwhtArgs ba = { M, N, 128u, 0u, 0u, down_act_mode, 1u, down_a8_bs };
        dory2_metal_enc_set_pipe(enc, b->p_fitq_fwht_mlp_bridge);
        dory2_metal_enc_set_buf(enc, 0, mm_y, 0);
        dory2_metal_enc_set_buf(enc, 1, w->fitq_sout_buf, w->fitq_sout_off);
        dory2_metal_enc_set_buf(enc, 2, chain_mlp_down->fitq_sin_buf ? chain_mlp_down->fitq_sin_buf : b->dummy_buf,
                                chain_mlp_down->fitq_sin_off);
        dory2_metal_enc_set_buf(enc, 3, b->s_fitq_x, 0);
        dory2_metal_enc_set_buf(enc, 4, b->s_fitq_xscale, 0);
        dory2_metal_enc_set_buf(enc, 5, b->s_fitq_xsuma, 0);
        dory2_metal_enc_set_bytes(enc, 6, &ba, sizeof(ba));
        dory2_metal_enc_dispatch(enc, dory2_d3(N / 128u, M, 1u), dory2_d3(32u, 1u, 1u));
        b->fitq_xc.valid = true;
        b->fitq_xc.src_buf = y; /* b->s_mlp_h_f16 logical input to mlp_down */
        b->fitq_xc.src_off = 0u;
        b->fitq_xc.sin_buf = chain_mlp_down->fitq_sin_buf;
        b->fitq_xc.sin_off = chain_mlp_down->fitq_sin_off;
        b->fitq_xc.dst_buf = b->s_fitq_x;
        b->fitq_xc.dst_scale = b->s_fitq_xscale;
        b->fitq_xc.dst_suma = b->s_fitq_xsuma;
        b->fitq_xc.M = M;
        b->fitq_xc.K = N;
        b->fitq_xc.rot_in = 128u;
        b->fitq_xc.act_mode = down_act_mode;
        b->fitq_xc.a8_bs = down_a8_bs;
    } else if (need_out_rot) {
        if (__builtin_expect(b->profile_ops, 0)) enc = prof_switch_fitq(b, enc, D2_PROF_FITQ_FWHT_OUT);
        D2FitqFwhtArgs ofa = {
            M, N, w->fitq_rot_out, 1u, 0u, post_f16 ? 0u : 1u, post_r2 ? 1u : 0u, 128u
        };
        dory2_metal_enc_set_pipe(enc, b->p_fitq_fwht);
        dory2_metal_enc_set_buf(enc, 0, mm_y, 0);
        dory2_metal_enc_set_buf(enc, 1, w->fitq_sout_buf ? w->fitq_sout_buf : b->dummy_buf, w->fitq_sout_off);
        dory2_metal_enc_set_buf(enc, 2, post_y, 0);
        dory2_metal_enc_set_buf(enc, 3, b->dummy_buf, 0);
        dory2_metal_enc_set_buf(enc, 4, b->dummy_buf, 0);
        dory2_metal_enc_set_bytes(enc, 5, &ofa, sizeof(ofa));
        dory2_metal_enc_dispatch(enc, dory2_d3(N / w->fitq_rot_out, M, 1u), dory2_d3(32u, 1u, 1u));
    }
    if (__builtin_expect(b->profile_ops, 0)) enc = prof_switch_fitq(b, enc, saved_cat);

    if (w_lora) {
        enc_lora_delta_off(b, enc, w, lora_id, x_f16, x_off, post_y, M, N, K, post_f16);
        if (defer_relu2) {
            d2_sh_act_args_t ra = { M * N, 1.0f, 0u, 0u };
            dory2_metal_enc_set_pipe(enc, b->p_relu2_f16);
            dory2_metal_enc_set_buf(enc, 0, post_y, 0);
            dory2_metal_enc_set_buf(enc, 1, y, 0);
            dory2_metal_enc_set_bytes(enc, 2, &ra, sizeof(ra));
            dory2_metal_enc_dispatch(enc, dory2_d3((M * N + 255u) / 256u, 1u, 1u), dory2_d3(256u, 1u, 1u));
        }
    }
}

static void enc_fitq_linear_off(
    dory2_mac_backend_t *b, dory2_metal_enc_t *enc,
    const d2_wview_t *w, int32_t lora_id, dory2_metal_buf_t *x_f16, size_t x_off,
    dory2_metal_buf_t *y, uint32_t M, uint32_t N, uint32_t K,
    bool relu2_out, bool out_f16)
{
    enc_fitq_linear_ex(b, enc, w, lora_id, x_f16, x_off, y, M, N, K, relu2_out, out_f16, false, NULL);
}

static bool enc_fitq_proj4_m1(
    dory2_mac_backend_t *b, dory2_metal_enc_t *enc, int32_t lora_id,
    dory2_metal_buf_t *x_f16, uint32_t K,
    const d2_wview_t *w0, dory2_metal_buf_t *y0, uint32_t N0,
    const d2_wview_t *w1, dory2_metal_buf_t *y1, uint32_t N1,
    const d2_wview_t *w2, dory2_metal_buf_t *y2, uint32_t N2,
    const d2_wview_t *w3, dory2_metal_buf_t *y3, uint32_t N3)
{
    if (!b->fitq_use_fused || !w0 || !w1) return false;
    const d2_wview_t *ws[4] = { w0, w1, w2, w3 };
    const uint32_t    ns[4] = { N0, N1, N2, N3 };
    dory2_fitq_code_t code = w0->fitq_code;
    if (!w0->is_fitq || w0->fitq_kind != DORY2_FITQ_KIND_PACKED) return false;
    dory2_metal_pipe_t *p = b->p_fitq_proj4_code_m1_rot128[code]
                          ? b->p_fitq_proj4_code_m1_rot128[code]
                          : b->p_fitq_proj4_m1_rot128;
    if (!p) return false;
    uint32_t tot_n = 0u;
    for (int i = 0; i < 4; ++i) {
        if (!ws[i]) {
            if (ns[i] != 0u) return false;
            continue;
        }
        if (!ws[i]->is_fitq || ws[i]->fitq_kind != DORY2_FITQ_KIND_PACKED || wview_has_lora(ws[i], lora_id) ||
            ws[i]->fitq_code != code || ws[i]->fitq_rot_in != w0->fitq_rot_in ||
            ws[i]->fitq_sin_buf != w0->fitq_sin_buf || ws[i]->fitq_sin_off != w0->fitq_sin_off ||
            ws[i]->fitq_rot_out != 128u || !ws[i]->fitq_sout_buf || (ns[i] % 128u) != 0u) {
            return false;
        }
        tot_n += ns[i];
    }
    if (tot_n == 0u) return false;

    uint32_t act_mode = b->fitq_gemv_act_mode;
    if (w0->fitq_rot_in <= 1u && act_mode == 2u) act_mode = 0u;
    uint32_t a8_bs = fitq_eff_a8_bs(b, K);
    if (w0->fitq_rot_in > 1u && a8_bs > w0->fitq_rot_in) a8_bs = w0->fitq_rot_in;
    size_t rx_off = 0u;
    dory2_metal_buf_t *rx_scale = NULL, *rx_suma = NULL;
    d2_prof_cat_t saved_cat = (b->profile_ops && b->prof_cat_p) ? *b->prof_cat_p : D2_PROF_EMBED;
    dory2_metal_buf_t *rx_buf = enc_fitq_prepare_x(b, enc, w0, x_f16, 0u, 1u, K, act_mode, a8_bs,
                                                   &rx_off, &rx_scale, &rx_suma);
    if (__builtin_expect(b->profile_ops && b->prof_enc_p, 0)) enc = *b->prof_enc_p;
    if (__builtin_expect(b->profile_ops, 0)) enc = prof_switch_fitq(b, enc, D2_PROF_FITQ_MM);

    D2FitqProj4Args pa = {
        K, (uint32_t)code, act_mode, a8_bs, N0, N1, N2, N3,
        w0->fitq_unit, w1->fitq_unit, w2 ? w2->fitq_unit : 0.0f, w3 ? w3->fitq_unit : 0.0f,
        w0->fitq_centre, 0u, 0u, 0u
    };
    dory2_metal_enc_set_pipe(enc, p);
    dory2_metal_enc_set_buf(enc, 0,  w0->buf, w0->off);
    dory2_metal_enc_set_buf(enc, 1,  w0->fitq_srow_buf, w0->fitq_srow_off);
    dory2_metal_enc_set_buf(enc, 2,  w0->fitq_sout_buf, w0->fitq_sout_off);
    dory2_metal_enc_set_buf(enc, 3,  y0, 0);
    dory2_metal_enc_set_buf(enc, 4,  w1->buf, w1->off);
    dory2_metal_enc_set_buf(enc, 5,  w1->fitq_srow_buf, w1->fitq_srow_off);
    dory2_metal_enc_set_buf(enc, 6,  w1->fitq_sout_buf, w1->fitq_sout_off);
    dory2_metal_enc_set_buf(enc, 7,  y1, 0);
    dory2_metal_enc_set_buf(enc, 8,  w2 ? w2->buf : b->dummy_buf, w2 ? w2->off : 0u);
    dory2_metal_enc_set_buf(enc, 9,  w2 ? w2->fitq_srow_buf : b->dummy_buf, w2 ? w2->fitq_srow_off : 0u);
    dory2_metal_enc_set_buf(enc, 10, w2 ? w2->fitq_sout_buf : b->dummy_buf, w2 ? w2->fitq_sout_off : 0u);
    dory2_metal_enc_set_buf(enc, 11, y2 ? y2 : b->dummy_buf, 0);
    dory2_metal_enc_set_buf(enc, 12, w3 ? w3->buf : b->dummy_buf, w3 ? w3->off : 0u);
    dory2_metal_enc_set_buf(enc, 13, w3 ? w3->fitq_srow_buf : b->dummy_buf, w3 ? w3->fitq_srow_off : 0u);
    dory2_metal_enc_set_buf(enc, 14, w3 ? w3->fitq_sout_buf : b->dummy_buf, w3 ? w3->fitq_sout_off : 0u);
    dory2_metal_enc_set_buf(enc, 15, y3 ? y3 : b->dummy_buf, 0);
    dory2_metal_enc_set_buf(enc, 16, rx_buf, rx_off);
    dory2_metal_enc_set_buf(enc, 17, rx_scale, 0);
    dory2_metal_enc_set_buf(enc, 18, rx_suma, 0);
    dory2_metal_enc_set_bytes(enc, 19, &pa, sizeof(pa));
    dory2_metal_enc_dispatch(enc, dory2_d3(tot_n / 128u, 1u, 1u), dory2_d3(256u, 1u, 1u));
    if (__builtin_expect(b->profile_ops, 0)) (void)prof_switch_fitq(b, enc, saved_cat);
    return true;
}

static void enc_fitq_fwht_out4(
    dory2_mac_backend_t *b, dory2_metal_enc_t *enc, uint32_t M,
    const d2_wview_t *w0, dory2_metal_buf_t *y0, uint32_t N0,
    const d2_wview_t *w1, dory2_metal_buf_t *y1, uint32_t N1,
    const d2_wview_t *w2, dory2_metal_buf_t *y2, uint32_t N2,
    const d2_wview_t *w3, dory2_metal_buf_t *y3, uint32_t N3)
{
    d2_prof_cat_t saved_cat = (b->profile_ops && b->prof_cat_p) ? *b->prof_cat_p : D2_PROF_EMBED;
    if (__builtin_expect(b->profile_ops, 0)) enc = prof_switch_fitq(b, enc, D2_PROF_FITQ_FWHT_OUT);
    D2FitqFwhtOut4Args oa = { M, N0, N1, N2, N3, 128u, 1u, 0u };
    dory2_metal_enc_set_pipe(enc, b->p_fitq_fwht_out4);
    dory2_metal_enc_set_buf(enc, 0,  y0, 0);
    dory2_metal_enc_set_buf(enc, 1,  y1, 0);
    dory2_metal_enc_set_buf(enc, 2,  y2 ? y2 : b->dummy_buf, 0);
    dory2_metal_enc_set_buf(enc, 3,  y3 ? y3 : b->dummy_buf, 0);
    dory2_metal_enc_set_buf(enc, 4,  w0->fitq_sout_buf, w0->fitq_sout_off);
    dory2_metal_enc_set_buf(enc, 5,  w1->fitq_sout_buf, w1->fitq_sout_off);
    dory2_metal_enc_set_buf(enc, 6,  (w2 && w2->fitq_sout_buf) ? w2->fitq_sout_buf : b->dummy_buf, w2 ? w2->fitq_sout_off : 0u);
    dory2_metal_enc_set_buf(enc, 7,  (w3 && w3->fitq_sout_buf) ? w3->fitq_sout_buf : b->dummy_buf, w3 ? w3->fitq_sout_off : 0u);
    dory2_metal_enc_set_buf(enc, 8,  y0, 0);
    dory2_metal_enc_set_buf(enc, 9,  y1, 0);
    dory2_metal_enc_set_buf(enc, 10, y2 ? y2 : b->dummy_buf, 0);
    dory2_metal_enc_set_buf(enc, 11, y3 ? y3 : b->dummy_buf, 0);
    dory2_metal_enc_set_bytes(enc, 12, &oa, sizeof(oa));
    dory2_metal_enc_dispatch(enc, dory2_d3((N0 + N1 + N2 + N3) / 128u, M, 1u), dory2_d3(32u, 1u, 1u));
    if (__builtin_expect(b->profile_ops, 0)) (void)prof_switch_fitq(b, enc, saved_cat);
}

/* Linear dispatch supporting FITQ 2.0, Q4_K, Q6_K, Q8_0, Q4_0, BF16, W4A16_NVFP4, MXFP8 + runtime LoRA */
static void enc_linear_off(dory2_mac_backend_t *b, dory2_metal_enc_t *enc,
                           const d2_wview_t *w, int32_t lora_id, dory2_metal_buf_t *x_f16, size_t x_off,
                           dory2_metal_buf_t *y, uint32_t M, uint32_t N, uint32_t K,
                           bool relu2_out, bool out_f16) {
    if (w->is_fitq) {
        enc_fitq_linear_off(b, enc, w, lora_id, x_f16, x_off, y, M, N, K, relu2_out, out_f16);
        return;
    }
    bool w_lora = wview_has_lora(w, lora_id);
    bool defer_relu2 = (w_lora && relu2_out);
    bool base_r2 = defer_relu2 ? false : relu2_out;
    bool base_f16 = defer_relu2 ? false : out_f16;
    dory2_metal_buf_t *base_y = defer_relu2 ? b->s_mlp_h : y;
    bool has_scale = (w->dtype == DORY2_TYPE_NVFP4 || w->dtype == DORY2_TYPE_MXFP8);

    if (M >= 17u && M <= 32u && (N % 32u) == 0u && (K % 256u) == 0u &&
        ((base_r2 && base_f16) || (!base_r2 && !base_f16))) {
        dory2_metal_pipe_t *psk32 = NULL;
        if (w->dtype == DORY2_TYPE_Q4_0)       psk32 = base_r2 ? b->p_nax_sk_q4_m32_r2    : b->p_nax_sk_q4_m32;
        else if (w->dtype == DORY2_TYPE_Q8_0)  psk32 = base_r2 ? b->p_nax_sk_q8_m32_r2    : b->p_nax_sk_q8_m32;
        else if (w->dtype == DORY2_TYPE_BF16)  psk32 = base_r2 ? b->p_nax_sk_bf16_m32_r2  : b->p_nax_sk_bf16_m32;
        else if (w->dtype == DORY2_TYPE_Q4_K)  psk32 = base_r2 ? b->p_nax_sk_q4k_m32_r2   : b->p_nax_sk_q4k_m32;
        else if (w->dtype == DORY2_TYPE_Q6_K)  psk32 = base_r2 ? b->p_nax_sk_q6k_m32_r2   : b->p_nax_sk_q6k_m32;
        else if (w->dtype == DORY2_TYPE_NVFP4) psk32 = base_r2 ? b->p_nax_sk_nvfp4_m32_r2 : b->p_nax_sk_nvfp4_m32;
        else if (w->dtype == DORY2_TYPE_MXFP8) psk32 = base_r2 ? b->p_nax_sk_mxfp8_m32_r2 : b->p_nax_sk_mxfp8_m32;
        if (psk32) {
            d2_sh_gemv_args_t a = { M, N, K, (uint32_t)w->dtype, base_r2 ? 1u : 0u, base_f16 ? 1u : 0u, w->ws2, 0u };
            dory2_metal_enc_set_pipe(enc, psk32);
            dory2_metal_enc_set_buf(enc, 0, w->buf, w->off);
            dory2_metal_enc_set_buf(enc, 1, x_f16, x_off);
            dory2_metal_enc_set_buf(enc, 2, base_y, 0);
            dory2_metal_enc_set_bytes(enc, 3, &a, sizeof(a));
            if (has_scale && w->scale_buf) dory2_metal_enc_set_buf(enc, 4, w->scale_buf, w->scale_off);
            dory2_metal_enc_dispatch(enc, dory2_d3(N / 32u, 1u, 1u), dory2_d3(128u, 1u, 1u));
            goto post_lora;
        }
    }

    if (M >= 17u && b->p_nax_m32 && b->p_nax_m64 && (K % 64u) == 0u && (N % 32u) == 0u) {
        uint32_t bm = (b->prefer_nax_m128 && M >= 128u) ? 128u : ((M >= 48u) ? 64u : 32u);
        size_t tg_mem = 16384u;
        dory2_metal_pipe_t *p = NULL;
        if (bm == 128u && ((base_r2 && base_f16) || (!base_r2 && !base_f16))) {
            if (w->dtype == DORY2_TYPE_Q4_0)       p = base_r2 ? b->p_nax_q4_m128_sb_r2    : b->p_nax_q4_m128_sb;
            else if (w->dtype == DORY2_TYPE_Q8_0)  p = base_r2 ? b->p_nax_q8_m128_sb_r2    : b->p_nax_q8_m128_sb;
            else if (w->dtype == DORY2_TYPE_BF16)  p = base_r2 ? b->p_nax_bf16_m128_sb_r2  : b->p_nax_bf16_m128_sb;
            else if (w->dtype == DORY2_TYPE_Q4_K && (K % 256u) == 0u) p = base_r2 ? b->p_nax_q4k_m128_sb_r2 : b->p_nax_q4k_m128_sb;
            else if (w->dtype == DORY2_TYPE_Q6_K && (K % 256u) == 0u) p = base_r2 ? b->p_nax_q6k_m128_sb_r2 : b->p_nax_q6k_m128_sb;
            else if (w->dtype == DORY2_TYPE_NVFP4) p = base_r2 ? b->p_nax_nvfp4_m128_sb_r2 : b->p_nax_nvfp4_m128_sb;
            else if (w->dtype == DORY2_TYPE_MXFP8) p = base_r2 ? b->p_nax_mxfp8_m128_sb_r2 : b->p_nax_mxfp8_m128_sb;
            if (p) tg_mem = 8192u;
            else bm = 64u;
        }
        if (bm == 64u && ((base_r2 && base_f16) || (!base_r2 && !base_f16))) {
            if (b->prefer_nax_tg16) {
                if (w->dtype == DORY2_TYPE_Q4_0)       p = base_r2 ? b->p_nax_q4_m64_tg16_r2    : b->p_nax_q4_m64_tg16;
                else if (w->dtype == DORY2_TYPE_Q8_0)  p = base_r2 ? b->p_nax_q8_m64_tg16_r2    : b->p_nax_q8_m64_tg16;
                else if (w->dtype == DORY2_TYPE_BF16)  p = base_r2 ? b->p_nax_bf16_m64_tg16_r2  : b->p_nax_bf16_m64_tg16;
                else if (w->dtype == DORY2_TYPE_Q4_K && (K % 256u) == 0u) p = base_r2 ? b->p_nax_q4k_m64_tg16_r2 : b->p_nax_q4k_m64_tg16;
                else if (w->dtype == DORY2_TYPE_Q6_K && (K % 256u) == 0u) p = base_r2 ? b->p_nax_q6k_m64_tg16_r2 : b->p_nax_q6k_m64_tg16;
                else if (w->dtype == DORY2_TYPE_NVFP4) p = base_r2 ? b->p_nax_nvfp4_m64_tg16_r2 : b->p_nax_nvfp4_m64_tg16;
                else if (w->dtype == DORY2_TYPE_MXFP8) p = base_r2 ? b->p_nax_mxfp8_m64_tg16_r2 : b->p_nax_mxfp8_m64_tg16;
                if (p) tg_mem = 16384u;
            }
            if (!p && w->dtype == DORY2_TYPE_Q4_0) {
                p = (!b->prefer_nax_db && (base_r2 ? b->p_nax_q4_m64_sb_r2 : b->p_nax_q4_m64_sb))
                  ? (base_r2 ? b->p_nax_q4_m64_sb_r2 : b->p_nax_q4_m64_sb)
                  : (base_r2 ? b->p_nax_q4_m64_r2 : b->p_nax_q4_m64);
                if (p == b->p_nax_q4_m64_sb || p == b->p_nax_q4_m64_sb_r2) tg_mem = 8192u;
            } else if (w->dtype == DORY2_TYPE_Q8_0) {
                p = (!b->prefer_nax_db && (base_r2 ? b->p_nax_q8_m64_sb_r2 : b->p_nax_q8_m64_sb))
                  ? (base_r2 ? b->p_nax_q8_m64_sb_r2 : b->p_nax_q8_m64_sb)
                  : (base_r2 ? b->p_nax_q8_m64_r2 : b->p_nax_q8_m64);
                if (p == b->p_nax_q8_m64_sb || p == b->p_nax_q8_m64_sb_r2) tg_mem = 8192u;
            } else if (w->dtype == DORY2_TYPE_BF16) {
                p = (!b->prefer_nax_db && (base_r2 ? b->p_nax_bf16_m64_sb_r2 : b->p_nax_bf16_m64_sb))
                  ? (base_r2 ? b->p_nax_bf16_m64_sb_r2 : b->p_nax_bf16_m64_sb)
                  : (base_r2 ? b->p_nax_bf16_m64_r2 : b->p_nax_bf16_m64);
                if (p == b->p_nax_bf16_m64_sb || p == b->p_nax_bf16_m64_sb_r2) tg_mem = 8192u;
            } else if (w->dtype == DORY2_TYPE_Q4_K && (K % 256u) == 0u) {
                p = base_r2 ? b->p_nax_q4k_m64_r2 : b->p_nax_q4k_m64;
                if (p) tg_mem = 8192u;
            } else if (w->dtype == DORY2_TYPE_Q6_K && (K % 256u) == 0u) {
                p = base_r2 ? b->p_nax_q6k_m64_r2 : b->p_nax_q6k_m64;
                if (p) tg_mem = 8192u;
            } else if (w->dtype == DORY2_TYPE_NVFP4) {
                p = base_r2 ? b->p_nax_nvfp4_m64_r2 : b->p_nax_nvfp4_m64;
                if (p) tg_mem = 8192u;
            } else if (w->dtype == DORY2_TYPE_MXFP8) {
                p = base_r2 ? b->p_nax_mxfp8_m64_r2 : b->p_nax_mxfp8_m64;
                if (p) tg_mem = 8192u;
            }
        } else if (bm == 32u && ((base_r2 && base_f16) || (!base_r2 && !base_f16))) {
            if (w->dtype == DORY2_TYPE_Q4_0) {
                p = (!b->prefer_nax_db && (base_r2 ? b->p_nax_q4_m32_sb_r2 : b->p_nax_q4_m32_sb))
                  ? (base_r2 ? b->p_nax_q4_m32_sb_r2 : b->p_nax_q4_m32_sb)
                  : (base_r2 ? b->p_nax_q4_m32_r2 : b->p_nax_q4_m32);
                if (p == b->p_nax_q4_m32_sb || p == b->p_nax_q4_m32_sb_r2) tg_mem = 8192u;
            } else if (w->dtype == DORY2_TYPE_Q8_0) {
                p = (!b->prefer_nax_db && (base_r2 ? b->p_nax_q8_m32_sb_r2 : b->p_nax_q8_m32_sb))
                  ? (base_r2 ? b->p_nax_q8_m32_sb_r2 : b->p_nax_q8_m32_sb)
                  : (base_r2 ? b->p_nax_q8_m32_r2 : b->p_nax_q8_m32);
                if (p == b->p_nax_q8_m32_sb || p == b->p_nax_q8_m32_sb_r2) tg_mem = 8192u;
            } else if (w->dtype == DORY2_TYPE_BF16) {
                p = (!b->prefer_nax_db && (base_r2 ? b->p_nax_bf16_m32_sb_r2 : b->p_nax_bf16_m32_sb))
                  ? (base_r2 ? b->p_nax_bf16_m32_sb_r2 : b->p_nax_bf16_m32_sb)
                  : (base_r2 ? b->p_nax_bf16_m32_r2 : b->p_nax_bf16_m32);
                if (p == b->p_nax_bf16_m32_sb || p == b->p_nax_bf16_m32_sb_r2) tg_mem = 8192u;
            } else if (w->dtype == DORY2_TYPE_Q4_K && !base_r2 && (K % 256u) == 0u) {
                p = b->p_nax_q4k_m32_sb; if (p) tg_mem = 8192u;
            } else if (w->dtype == DORY2_TYPE_Q6_K && !base_r2 && (K % 256u) == 0u) {
                p = b->p_nax_q6k_m32_sb; if (p) tg_mem = 8192u;
            } else if (w->dtype == DORY2_TYPE_NVFP4 && !base_r2) {
                p = b->p_nax_nvfp4_m32_sb; if (p) tg_mem = 8192u;
            } else if (w->dtype == DORY2_TYPE_MXFP8 && !base_r2) {
                p = b->p_nax_mxfp8_m32_sb; if (p) tg_mem = 8192u;
            }
        }
        if (!p && !has_scale) {
            p = base_r2 ? ((bm == 64u) ? b->p_nax_m64_relu2 : b->p_nax_m32_relu2)
                        : ((bm == 64u) ? b->p_nax_m64 : b->p_nax_m32);
        }
        if (p) {
            d2_sh_gemv_args_t a = { M, N, K, (uint32_t)w->dtype, base_r2 ? 1u : 0u, base_f16 ? 1u : 0u, w->ws2, 0u };
            dory2_metal_enc_set_pipe(enc, p);
            dory2_metal_enc_set_buf(enc, 0, w->buf, w->off);
            dory2_metal_enc_set_buf(enc, 1, x_f16, x_off);
            dory2_metal_enc_set_buf(enc, 2, base_y, 0);
            dory2_metal_enc_set_bytes(enc, 3, &a, sizeof(a));
            if (has_scale && w->scale_buf) dory2_metal_enc_set_buf(enc, 4, w->scale_buf, w->scale_off);
            dory2_metal_enc_set_tg_mem(enc, 0, tg_mem);
            dory2_metal_enc_dispatch(enc, dory2_d3((N + 63u) / 64u, (M + bm - 1u) / bm, 1u), dory2_d3(128u, 1u, 1u));
            goto post_lora;
        }
    }

    {
        uint32_t rem = M, moff = 0u;
        while (rem > 0u) {
            uint32_t tm = (rem == 1u) ? 1u : (rem <= 4u ? rem : (rem <= 8u ? rem : (rem <= 16u ? rem : 16u)));
            uint32_t rows_per_tg = 4u, tg_threads = 128u;
            dory2_metal_pipe_t *p = NULL;
            if (((tm >= 5u) || (b->prefer_m4_sk && tm >= 2u)) && (K % 256u) == 0u && (N % 32u) == 0u &&
                !base_r2 && !base_f16) {
                dory2_metal_pipe_t *psk = NULL;
                if (tm <= 8u) {
                    if (w->dtype == DORY2_TYPE_Q4_0)       psk = b->p_nax_sk_q4_m8;
                    else if (w->dtype == DORY2_TYPE_Q8_0)  psk = b->p_nax_sk_q8_m8;
                    else if (w->dtype == DORY2_TYPE_BF16)  psk = b->p_nax_sk_bf16_m8;
                    else if (w->dtype == DORY2_TYPE_Q4_K)  psk = b->p_nax_sk_q4k_m8;
                    else if (w->dtype == DORY2_TYPE_Q6_K)  psk = b->p_nax_sk_q6k_m8;
                    else if (w->dtype == DORY2_TYPE_NVFP4) psk = b->p_nax_sk_nvfp4_m8;
                    else if (w->dtype == DORY2_TYPE_MXFP8) psk = b->p_nax_sk_mxfp8_m8;
                } else {
                    if (w->dtype == DORY2_TYPE_Q4_0)       psk = b->p_nax_sk_q4_m16;
                    else if (w->dtype == DORY2_TYPE_Q8_0)  psk = b->p_nax_sk_q8_m16;
                    else if (w->dtype == DORY2_TYPE_BF16)  psk = b->p_nax_sk_bf16_m16;
                    else if (w->dtype == DORY2_TYPE_Q4_K)  psk = b->p_nax_sk_q4k_m16;
                    else if (w->dtype == DORY2_TYPE_Q6_K)  psk = b->p_nax_sk_q6k_m16;
                    else if (w->dtype == DORY2_TYPE_NVFP4) psk = b->p_nax_sk_nvfp4_m16;
                    else if (w->dtype == DORY2_TYPE_MXFP8) psk = b->p_nax_sk_mxfp8_m16;
                }
                if (psk) {
                    d2_sh_gemv_args_t a = { tm, N, K, (uint32_t)w->dtype, 0u, 0u, w->ws2, 0u };
                    dory2_metal_enc_set_pipe(enc, psk);
                    dory2_metal_enc_set_buf(enc, 0, w->buf, w->off);
                    dory2_metal_enc_set_buf(enc, 1, x_f16, x_off + (size_t)moff * K * 2u);
                    dory2_metal_enc_set_buf(enc, 2, base_y, (size_t)moff * N * 4u);
                    dory2_metal_enc_set_bytes(enc, 3, &a, sizeof(a));
                    if (has_scale && w->scale_buf) dory2_metal_enc_set_buf(enc, 4, w->scale_buf, w->scale_off);
                    dory2_metal_enc_dispatch(enc, dory2_d3(N / 32u, 1u, 1u), dory2_d3(128u, 1u, 1u));
                    moff += tm; rem -= tm; continue;
                }
            }
            if (((tm >= 5u) || (b->prefer_m4_sk && tm >= 2u)) && (K % 256u) == 0u && (N % 32u) == 0u && base_r2 && base_f16) {
                dory2_metal_pipe_t *psk = NULL;
                if (tm <= 8u) {
                    if (w->dtype == DORY2_TYPE_Q4_0)       psk = b->p_nax_sk_q4_m8_r2;
                    else if (w->dtype == DORY2_TYPE_Q8_0)  psk = b->p_nax_sk_q8_m8_r2;
                    else if (w->dtype == DORY2_TYPE_BF16)  psk = b->p_nax_sk_bf16_m8_r2;
                    else if (w->dtype == DORY2_TYPE_Q4_K)  psk = b->p_nax_sk_q4k_m8_r2;
                    else if (w->dtype == DORY2_TYPE_Q6_K)  psk = b->p_nax_sk_q6k_m8_r2;
                    else if (w->dtype == DORY2_TYPE_NVFP4) psk = b->p_nax_sk_nvfp4_m8_r2;
                    else if (w->dtype == DORY2_TYPE_MXFP8) psk = b->p_nax_sk_mxfp8_m8_r2;
                } else {
                    if (w->dtype == DORY2_TYPE_Q4_0)       psk = b->p_nax_sk_q4_m16_r2;
                    else if (w->dtype == DORY2_TYPE_Q8_0)  psk = b->p_nax_sk_q8_m16_r2;
                    else if (w->dtype == DORY2_TYPE_BF16)  psk = b->p_nax_sk_bf16_m16_r2;
                    else if (w->dtype == DORY2_TYPE_Q4_K)  psk = b->p_nax_sk_q4k_m16_r2;
                    else if (w->dtype == DORY2_TYPE_Q6_K)  psk = b->p_nax_sk_q6k_m16_r2;
                    else if (w->dtype == DORY2_TYPE_NVFP4) psk = b->p_nax_sk_nvfp4_m16_r2;
                    else if (w->dtype == DORY2_TYPE_MXFP8) psk = b->p_nax_sk_mxfp8_m16_r2;
                }
                if (psk) {
                    d2_sh_gemv_args_t a = { tm, N, K, (uint32_t)w->dtype, 1u, 1u, w->ws2, 0u };
                    dory2_metal_enc_set_pipe(enc, psk);
                    dory2_metal_enc_set_buf(enc, 0, w->buf, w->off);
                    dory2_metal_enc_set_buf(enc, 1, x_f16, x_off + (size_t)moff * K * 2u);
                    dory2_metal_enc_set_buf(enc, 2, base_y, (size_t)moff * N * 2u);
                    dory2_metal_enc_set_bytes(enc, 3, &a, sizeof(a));
                    if (has_scale && w->scale_buf) dory2_metal_enc_set_buf(enc, 4, w->scale_buf, w->scale_off);
                    dory2_metal_enc_dispatch(enc, dory2_d3(N / 32u, 1u, 1u), dory2_d3(128u, 1u, 1u));
                    moff += tm; rem -= tm; continue;
                }
            }
            if (tm == 1u) {
                bool force_r2 = (b->cfg.gemv_mode == 2u);
                if (b->prefer_persist && b->cfg.gemv_mode == 0u && N >= 12288u) {
                    dory2_metal_pipe_t *pp = (w->dtype == DORY2_TYPE_Q4_0) ? b->p_gemv_q4_m1_pers
                                           : (w->dtype == DORY2_TYPE_Q4_K) ? b->p_gemv_q4k_m1_pers
                                           : (w->dtype == DORY2_TYPE_Q6_K) ? b->p_gemv_q6k_m1_pers
                                           : (w->dtype == DORY2_TYPE_NVFP4) ? b->p_gemv_nvfp4_m1_pers
                                           : (w->dtype == DORY2_TYPE_BF16) ? b->p_gemv_bf16_m1_pers : NULL;
                    if (pp) {
                        d2_sh_gemv_args_t a = { tm, N, K, (uint32_t)w->dtype, base_r2 ? 1u : 0u, base_f16 ? 1u : 0u, w->ws2, 0u };
                        dory2_metal_enc_set_pipe(enc, pp);
                        dory2_metal_enc_set_buf(enc, 0, w->buf, w->off);
                        dory2_metal_enc_set_buf(enc, 1, x_f16, x_off + (size_t)moff * K * 2u);
                        dory2_metal_enc_set_buf(enc, 2, base_y, (size_t)moff * N * (base_f16 ? 2u : 4u));
                        dory2_metal_enc_set_bytes(enc, 3, &a, sizeof(a));
                        if (has_scale && w->scale_buf) dory2_metal_enc_set_buf(enc, 4, w->scale_buf, w->scale_off);
                        dory2_metal_enc_dispatch(enc, dory2_d3(256u, 1u, 1u), dory2_d3(256u, 1u, 1u));
                        moff += tm; rem -= tm; continue;
                    }
                }
                if (N <= 512u && !has_scale && b->p_gemv_smalln_m1) {
                    p = (w->dtype == DORY2_TYPE_Q4_0 && b->p_gemv_q4_smalln_m1) ? b->p_gemv_q4_smalln_m1
                      : (w->dtype == DORY2_TYPE_Q8_0 && b->p_gemv_q8_smalln_m1) ? b->p_gemv_q8_smalln_m1
                      : (w->dtype == DORY2_TYPE_BF16 && b->p_gemv_bf16_smalln_m1) ? b->p_gemv_bf16_smalln_m1
                      : b->p_gemv_smalln_m1;
                    rows_per_tg = 1u; tg_threads = 32u;
                } else if (w->dtype == DORY2_TYPE_Q4_0 && b->p_gemv_q4_m1) {
                    p = (!force_r2 && b->p_gemv_q4_m1_r4) ? b->p_gemv_q4_m1_r4 : b->p_gemv_q4_m1;
                    rows_per_tg = force_r2 ? 8u : 16u;
                } else if (w->dtype == DORY2_TYPE_Q8_0 && b->p_gemv_q8_m1) {
                    p = (!force_r2 && b->p_gemv_q8_m1_r4) ? b->p_gemv_q8_m1_r4 : b->p_gemv_q8_m1;
                    rows_per_tg = force_r2 ? 8u : 16u;
                } else if (w->dtype == DORY2_TYPE_BF16 && b->p_gemv_bf16_m1) {
                    if (b->cfg.gemv_mode == 0u && b->p_gemv_bf16_m1_pers && N >= 12288u) {
                        d2_sh_gemv_args_t a = { tm, N, K, (uint32_t)w->dtype, base_r2 ? 1u : 0u, base_f16 ? 1u : 0u, w->ws2, 0u };
                        dory2_metal_enc_set_pipe(enc, b->p_gemv_bf16_m1_pers);
                        dory2_metal_enc_set_buf(enc, 0, w->buf, w->off);
                        dory2_metal_enc_set_buf(enc, 1, x_f16, x_off + (size_t)moff * K * 2u);
                        dory2_metal_enc_set_buf(enc, 2, base_y, (size_t)moff * N * (base_f16 ? 2u : 4u));
                        dory2_metal_enc_set_bytes(enc, 3, &a, sizeof(a));
                        dory2_metal_enc_dispatch(enc, dory2_d3(256u, 1u, 1u), dory2_d3(256u, 1u, 1u));
                        moff += tm; rem -= tm; continue;
                    }
                    p = (!force_r2 && b->p_gemv_bf16_m1_r4) ? b->p_gemv_bf16_m1_r4 : b->p_gemv_bf16_m1;
                    rows_per_tg = force_r2 ? 8u : 16u;
                } else if (w->dtype == DORY2_TYPE_Q4_K && b->p_gemv_q4k_m1) { p = b->p_gemv_q4k_m1; rows_per_tg = 8u; }
                else if (w->dtype == DORY2_TYPE_Q6_K && b->p_gemv_q6k_m1)   { p = b->p_gemv_q6k_m1; rows_per_tg = 8u; }
                else if (w->dtype == DORY2_TYPE_NVFP4 && b->p_gemv_nvfp4_m1){ p = b->p_gemv_nvfp4_m1; rows_per_tg = 8u; }
                else if (w->dtype == DORY2_TYPE_MXFP8 && b->p_gemv_mxfp8_m1){ p = b->p_gemv_mxfp8_m1; rows_per_tg = 8u; }
                else p = b->p_gemv_m1;
            } else if (tm <= 4u) {
                if (w->dtype == DORY2_TYPE_Q4_0 && b->p_gemv_q4_m4) p = b->p_gemv_q4_m4;
                else if (w->dtype == DORY2_TYPE_Q8_0 && b->p_gemv_q8_m4) p = b->p_gemv_q8_m4;
                else if (w->dtype == DORY2_TYPE_BF16 && b->p_gemv_bf16_m4) p = b->p_gemv_bf16_m4;
                else if (w->dtype == DORY2_TYPE_Q4_K && b->p_gemv_q4k_m4) p = b->p_gemv_q4k_m4;
                else if (w->dtype == DORY2_TYPE_Q6_K && b->p_gemv_q6k_m4) p = b->p_gemv_q6k_m4;
                else if (w->dtype == DORY2_TYPE_NVFP4 && b->p_gemv_nvfp4_m4) p = b->p_gemv_nvfp4_m4;
                else if (w->dtype == DORY2_TYPE_MXFP8 && b->p_gemv_mxfp8_m4) p = b->p_gemv_mxfp8_m4;
                else p = b->p_gemv_m4;
            } else if (tm <= 8u) {
                if (w->dtype == DORY2_TYPE_Q4_0 && b->p_gemv_q4_m8) p = b->p_gemv_q4_m8;
                else if (w->dtype == DORY2_TYPE_Q8_0 && b->p_gemv_q8_m8) p = b->p_gemv_q8_m8;
                else if (w->dtype == DORY2_TYPE_BF16 && b->p_gemv_bf16_m8) p = b->p_gemv_bf16_m8;
                else if (w->dtype == DORY2_TYPE_Q4_K && b->p_gemv_q4k_m8) p = b->p_gemv_q4k_m8;
                else if (w->dtype == DORY2_TYPE_Q6_K && b->p_gemv_q6k_m8) p = b->p_gemv_q6k_m8;
                else if (w->dtype == DORY2_TYPE_NVFP4 && b->p_gemv_nvfp4_m8) p = b->p_gemv_nvfp4_m8;
                else if (w->dtype == DORY2_TYPE_MXFP8 && b->p_gemv_mxfp8_m8) p = b->p_gemv_mxfp8_m8;
                else p = b->p_gemv_m8;
            } else {
                if (w->dtype == DORY2_TYPE_Q4_0 && b->p_gemv_q4_m16) p = b->p_gemv_q4_m16;
                else if (w->dtype == DORY2_TYPE_Q8_0 && b->p_gemv_q8_m16) p = b->p_gemv_q8_m16;
                else if (w->dtype == DORY2_TYPE_BF16 && b->p_gemv_bf16_m16) p = b->p_gemv_bf16_m16;
                else p = b->p_gemv_m16;
            }
            d2_sh_gemv_args_t a = { tm, N, K, (uint32_t)w->dtype, base_r2 ? 1u : 0u, base_f16 ? 1u : 0u, w->ws2, 0u };
            dory2_metal_enc_set_pipe(enc, p);
            dory2_metal_enc_set_buf(enc, 0, w->buf, w->off);
            dory2_metal_enc_set_buf(enc, 1, x_f16, x_off + (size_t)moff * K * 2u);
            dory2_metal_enc_set_buf(enc, 2, base_y, (size_t)moff * N * (base_f16 ? 2u : 4u));
            dory2_metal_enc_set_bytes(enc, 3, &a, sizeof(a));
            if (has_scale && w->scale_buf) dory2_metal_enc_set_buf(enc, 4, w->scale_buf, w->scale_off);
            dory2_metal_enc_dispatch(enc, dory2_d3((N + rows_per_tg - 1u) / rows_per_tg, 1u, 1u), dory2_d3(tg_threads, 1u, 1u));
            moff += tm; rem -= tm;
        }
    }

post_lora:
    if (w_lora) {
        enc_lora_delta_off(b, enc, w, lora_id, x_f16, x_off, base_y, M, N, K, base_f16);
        if (defer_relu2) {
            d2_sh_act_args_t ra = { M * N, 1.0f, 0u, 0u };
            dory2_metal_enc_set_pipe(enc, b->p_relu2_f16);
            dory2_metal_enc_set_buf(enc, 0, base_y, 0);
            dory2_metal_enc_set_buf(enc, 1, y, 0);
            dory2_metal_enc_set_bytes(enc, 2, &ra, sizeof(ra));
            dory2_metal_enc_dispatch(enc, dory2_d3((M * N + 255u) / 256u, 1u, 1u), dory2_d3(256u, 1u, 1u));
        }
    }
}

static void enc_linear(dory2_mac_backend_t *b, dory2_metal_enc_t *enc,
                       const d2_wview_t *w, int32_t lora_id, dory2_metal_buf_t *x_f16,
                       dory2_metal_buf_t *y, uint32_t M, uint32_t N, uint32_t K,
                       bool relu2_out, bool out_f16) {
    enc_linear_off(b, enc, w, lora_id, x_f16, 0u, y, M, N, K, relu2_out, out_f16);
}

static size_t gdp_ssm_layer_bytes(const dory2_mac_backend_t *b) {
    return (size_t)DORY2_CFG_GDP_SSM_STATE_ELEMS * (b->cfg.gdp_state_bf16 ? 2u : 4u);
}
static size_t gdp_conv_layer_bytes(void) {
    return (size_t)DORY2_CFG_GDP_CONV_STATE_ELEMS * 4u;
}
static double active_params_for_loops(uint32_t loops) {
    return 3.618e9 + (double)(loops > 0u ? (loops - 1u) : 0u) * 1.479e9;
}

static int32_t map_gdp_slot(const dory2_geom_t *g, uint32_t li, uint32_t loop_idx, uint32_t loops) {
    if (li < g->n_input_layers) {
        int32_t idx = 0;
        for (uint32_t i = 0u; i < li; ++i) if (g->layer_types[i] == DORY2_LAYER_LINEAR_ATTN) ++idx;
        return idx;
    }
    uint32_t rec_start = g->n_input_layers, rec_end = rec_start + g->n_recurrent_layers;
    if (li < rec_end) {
        int32_t local = 0;
        for (uint32_t i = rec_start; i < li; ++i) if (g->layer_types[i] == DORY2_LAYER_LINEAR_ATTN) ++local;
        return (int32_t)g->n_linear_input + (int32_t)loop_idx * (int32_t)g->n_linear_recurrent + local;
    }
    int32_t local = 0;
    for (uint32_t i = rec_end; i < li; ++i) if (g->layer_types[i] == DORY2_LAYER_LINEAR_ATTN) ++local;
    return (int32_t)(g->n_linear_input + loops * g->n_linear_recurrent) + local;
}

static void refresh_host_metrics(dory2_mac_backend_t *b) {
    dory2_metal_sys_env_t env;
    dory2_metal_query_sys_env(&env);
    uint32_t pmode = (uint32_t)b->cfg.power_mode;
    if (b->cfg.power_mode == DORY2_POWER_AUTO && dory2_metal_query_low_power_mode()) pmode = (uint32_t)DORY2_POWER_LOW;
    dory2_metrics_set_host_env(b->metrics, env.rss_bytes, env.phys_footprint_bytes,
                               env.swap_used_bytes, pmode, env.thermal_state);
    dory2_metrics_set_env(b->metrics, dory2_metal_driver_alloc_bytes(b->metal),
                          dory2_metal_caps(b->metal)->physical_mem_bytes,
                          b->max_ctx, b->cfg.loops, (uint32_t)b->cfg.kv_mode, (uint32_t)b->cfg.kv_quant);
    if (b->kv_pool) {
        dory2_kv_stats_t ks;
        dory2_kv_pool_get_stats(b->kv_pool, &ks);
        dory2_metrics_set_cache_raw(b->metrics, ks.l1_block_hits, ks.l2_block_promotions,
                                    ks.l3_block_promotions, b->singleflight_hits,
                                    ks.l2_used_bytes, ks.l3_used_bytes);
    }
}

static int32_t map_asym_tier_slot(const dory2_geom_t *g, uint32_t li, uint32_t loop_idx,
                                  uint32_t loops, bool *out_is_q4) {
    uint32_t rec_start = g->n_input_layers, rec_end = rec_start + g->n_recurrent_layers;
    if (li < rec_start) {
        int32_t idx = 0;
        for (uint32_t i = 0u; i < li; ++i) if (g->layer_types[i] == DORY2_LAYER_FULL_ATTN) ++idx;
        if (out_is_q4) *out_is_q4 = false;
        return idx;
    }
    if (li < rec_end) {
        int32_t local = 0;
        for (uint32_t i = rec_start; i < li; ++i) if (g->layer_types[i] == DORY2_LAYER_FULL_ATTN) ++local;
        if (loop_idx == 0u || loops <= 1u) {
            if (out_is_q4) *out_is_q4 = false;
            return (int32_t)g->n_full_input + local;
        }
        if (out_is_q4) *out_is_q4 = true;
        return (int32_t)(loop_idx - 1u) * (int32_t)g->n_full_recurrent + local;
    }
    int32_t local = 0;
    for (uint32_t i = rec_end; i < li; ++i) if (g->layer_types[i] == DORY2_LAYER_FULL_ATTN) ++local;
    if (out_is_q4) *out_is_q4 = false;
    return (int32_t)(g->n_full_input + g->n_full_recurrent) + local;
}

static dory2_status_t prof_switch(dory2_mac_backend_t *b, dory2_metal_cmd_t **cmd,
                                  dory2_metal_enc_t **enc, d2_prof_cat_t *cur_cat,
                                  d2_prof_cat_t next_cat, double prof_ms[D2_PROF_N]) {
    if (__builtin_expect(!b->profile_ops, 1)) return DORY2_OK;
    if (*cur_cat == next_cat) return DORY2_OK;
    dory2_metal_enc_end(*enc);
    dory2_status_t st = dory2_metal_cmd_commit(*cmd, true);
    double gms = dory2_metal_cmd_gpu_time_ms(*cmd);
    if (gms > 0.0) prof_ms[*cur_cat] += gms;
    dory2_metal_cmd_release(*cmd);
    *cmd = NULL; *enc = NULL;
    if (st != DORY2_OK) return st;
    st = dory2_metal_cmd_begin(b->metal, cmd);
    if (st != DORY2_OK) return st;
    st = dory2_metal_cmd_begin_compute(*cmd, false, enc);
    *cur_cat = next_cat;
    return st;
}

static dory2_metal_enc_t *prof_switch_fitq(dory2_mac_backend_t *b, dory2_metal_enc_t *enc, d2_prof_cat_t next_cat) {
    if (__builtin_expect(!b->profile_ops || !b->prof_cmd_p || !b->prof_enc_p || !b->prof_cat_p || !b->prof_ms_p, 1)) {
        return enc;
    }
    if (prof_switch(b, b->prof_cmd_p, b->prof_enc_p, b->prof_cat_p, next_cat, b->prof_ms_p) == DORY2_OK) {
        return *b->prof_enc_p;
    }
    return enc;
}

/* ---------- Forward step execution (supports M up to max_prefill_m!) ---------- */

typedef enum d2_fwd_phase {
    D2_PHASE_FULL               = 0,
    D2_PHASE_PRELUDE_ONLY       = 1,
    D2_PHASE_CORE_CODA_FROM_H13 = 2
} d2_fwd_phase_t;

typedef struct d2_dyn_route_hook {
    uint32_t                 prompt_len;
    bool                     is_compaction_turn;
    dory2_router_turn_meta_t turn_meta;
    bool                     allow_direct_k2;
    bool                     loop_draft_available;
    dory2_router_score_out_t score;
    dory2_router_decision_t  decision;
    bool                     routed;
} d2_dyn_route_hook_t;

static dory2_router_turn_meta_t req_to_router_turn_meta(const dory2_gen_request_t *req) {
    dory2_router_turn_meta_t tm;
    memset(&tm, 0, sizeof(tm));
    if (!req) return tm;
    tm.is_post_tool_error  = req->router_is_post_tool_error;
    tm.is_retry_after_fail = req->router_is_retry_after_fail;
    tm.has_traceback       = req->router_has_traceback;
    tm.turn_idx            = req->router_turn_idx;
    tm.turn_start_idx      = req->router_turn_start_idx;
    tm.prompt_len          = (uint32_t)req->prompt_len;
    tm.stratum             = (dory2_router_stratum_t)req->router_stratum;
    return tm;
}

static dory2_status_t run_forward_exec_core(dory2_mac_backend_t *b, const dory2_token_t *toks,
                                            const int32_t *pos_in, const uint32_t *slot_ids_in,
                                            const uint32_t *kvl_in, const uint32_t *seq_loops_opt,
                                            uint32_t n_seqs, uint32_t seq_tok_len,
                                            uint32_t loops, int32_t lora_id, bool is_draft_cache, bool need_all_logits,
                                            uint32_t snap_off, uint32_t snap_count,
                                            float *out_logits_opt, dory2_token_t *out_argmax_opt,
                                            const d2_sh_sample_cfg_t *samp_cfgs_opt, float *out_probs_opt,
                                            double *out_gpu_ms,
                                            d2_fwd_phase_t phase, const float *h13_override_opt,
                                            d2_dyn_route_hook_t *dyn_hook_opt) {
    const uint32_t M = n_seqs * seq_tok_len;
    if (M == 0u || M > b->max_m) return DORY2_ERR_INVALID_ARG;
    const uint32_t H = b->geom.hidden_size;
    const uint32_t I = b->geom.intermediate_size;
    const uint32_t V = b->geom.vocab_size;
    const uint32_t n_rec_start = b->geom.n_input_layers;
    const uint32_t n_rec_end   = n_rec_start + b->geom.n_recurrent_layers;
    const uint32_t cache_loops = is_draft_cache ? b->cfg.draft_loops : b->cfg.loops;

    bool has_mixed_loops = false;
    uint32_t row_stride = (uint32_t)dory2_align_up((size_t)M, 64u);
    if (seq_loops_opt != NULL) {
        for (uint32_t s = 0u; s < n_seqs; ++s) {
            if (seq_loops_opt[s] < 1u || seq_loops_opt[s] > cache_loops) return DORY2_ERR_INVALID_ARG;
            if (s > 0u && seq_loops_opt[s] > seq_loops_opt[s - 1u]) return DORY2_ERR_INVALID_ARG; /* must be descending */
        }
        loops = seq_loops_opt[0];
        has_mixed_loops = (n_seqs > 1u && seq_loops_opt[0] != seq_loops_opt[n_seqs - 1u]);
        if (has_mixed_loops) {
            if (!b->host_loop_row_arr || !b->s_loop_row_ids) return DORY2_ERR_INTERNAL;
            for (uint32_t t = 0u; t < loops; ++t) {
                uint32_t *dst = b->host_loop_row_arr + (size_t)t * row_stride;
                for (uint32_t s = 0u; s < n_seqs && seq_loops_opt[s] > t; ++s) {
                    uint32_t r = dory2_mac_loop_row_idx(seq_loops_opt[s], t);
                    for (uint32_t tk = 0u; tk < seq_tok_len; ++tk) dst[s * seq_tok_len + tk] = r;
                }
            }
            {
                uint32_t *dst = b->host_loop_row_arr + (size_t)loops * row_stride;
                for (uint32_t s = 0u; s < n_seqs; ++s) {
                    uint32_t r = dory2_mac_loop_row_idx(seq_loops_opt[s], seq_loops_opt[s]);
                    for (uint32_t tk = 0u; tk < seq_tok_len; ++tk) dst[s * seq_tok_len + tk] = r;
                }
            }
            (void)dory2_metal_buf_write(b->s_loop_row_ids, 0u, b->host_loop_row_arr,
                                        (size_t)(loops + 1u) * row_stride * sizeof(uint32_t));
        }
    }

    dory2_kv_pool_t *kp = b->kv_pool;
    uint32_t max_kvl = 0u;
    for (uint32_t s = 0u; s < n_seqs; ++s) {
        uint32_t sid = slot_ids_in[s];
        uint32_t n_blks = 0u;
        const uint32_t *blks = dory2_kv_pool_slot_blocks(kp, sid, &n_blks);
        if (blks && n_blks > 0u) {
            (void)dory2_metal_buf_write(b->s_block_table, (size_t)sid * b->bt_stride * 4u, blks, n_blks * sizeof(uint32_t));
        }
        for (uint32_t t = 0u; t < seq_tok_len; ++t) {
            uint32_t idx = s * seq_tok_len + t;
            b->host_bt_arr[idx] = sid * b->bt_stride;
            if (kvl_in[idx] > max_kvl) max_kvl = kvl_in[idx];
        }
    }
    (void)dory2_metal_buf_write(b->s_toks, 0u, toks, M * sizeof(dory2_token_t));
    (void)dory2_metal_buf_write(b->s_pos, 0u, pos_in, M * sizeof(int32_t));
    (void)dory2_metal_buf_write(b->s_bt_off, 0u, b->host_bt_arr, M * sizeof(uint32_t));
    (void)dory2_metal_buf_write(b->s_kv_len, 0u, kvl_in, M * sizeof(uint32_t));
    (void)dory2_metal_buf_write(b->s_slot_ids, 0u, slot_ids_in, n_seqs * sizeof(uint32_t));
    if (phase == D2_PHASE_CORE_CODA_FROM_H13) {
        if (!h13_override_opt) return DORY2_ERR_INVALID_ARG;
        (void)dory2_metal_buf_write(b->s_h_in, 0u, h13_override_opt, (size_t)M * H * sizeof(float));
    }

    dory2_metal_buf_t *ssm_pool  = is_draft_cache ? b->draft_gdp_ssm  : b->gdp_ssm;
    dory2_metal_buf_t *conv_pool = is_draft_cache ? b->draft_gdp_conv : b->gdp_conv;
    uint32_t kv_nslots = is_draft_cache ? b->draft_kv_n_slots : b->kv_n_slots;
    uint32_t gdp_nslots = is_draft_cache ? b->draft_gdp_n_slots : b->gdp_n_slots;
    dory2_metal_buf_t *ssm_snap_buf  = (snap_count && (is_draft_cache ? b->draft_gdp_ssm_snap  : b->gdp_ssm_snap))  ? (is_draft_cache ? b->draft_gdp_ssm_snap  : b->gdp_ssm_snap)  : b->dummy_buf;
    dory2_metal_buf_t *conv_snap_buf = (snap_count && (is_draft_cache ? b->draft_gdp_conv_snap : b->gdp_conv_snap)) ? (is_draft_cache ? b->draft_gdp_conv_snap : b->gdp_conv_snap) : b->dummy_buf;
    if (snap_count && (ssm_snap_buf == b->dummy_buf || conv_snap_buf == b->dummy_buf)) snap_count = 0u;

    bool last_per_seq = (!need_all_logits && n_seqs > 1u && seq_tok_len > 1u);
    uint32_t lm_rows = need_all_logits ? M : (last_per_seq ? n_seqs : 1u);
    if (lm_rows > b->max_logits_m) return DORY2_ERR_CAPACITY;
    if (b->cfg.canary_check && out_logits_opt) {
        for (size_t i = 0u; i < (size_t)lm_rows * V; ++i) out_logits_opt[i] = -999.0f;
    }

    dory2_metal_cmd_t *cmd = NULL;
    dory2_metal_enc_t *enc = NULL;
    double prof_ms[D2_PROF_N];
    memset(prof_ms, 0, sizeof(prof_ms));
    double prof_wall0 = b->profile_ops ? dory2_now_ms() : 0.0;
    d2_prof_cat_t prof_cat = D2_PROF_EMBED;
    dory2_status_t st = dory2_metal_cmd_begin(b->metal, &cmd);
    if (st != DORY2_OK) return st;
    st = dory2_metal_cmd_begin_compute(cmd, false, &enc);
    if (st != DORY2_OK) { dory2_metal_cmd_release(cmd); return st; }
    if (b->profile_ops) {
        b->prof_cmd_p = &cmd; b->prof_enc_p = &enc; b->prof_cat_p = &prof_cat; b->prof_ms_p = prof_ms;
        b->prof_fwht_calls = 0u; b->prof_fwht_hits = 0u;
    }

    if (b->cfg.canary_check) {
        d2_sh_fill_args_t fa = { lm_rows * V, -999.0f, 0, 0u };
        dory2_metal_enc_set_pipe(enc, b->p_fill_f32);
        dory2_metal_enc_set_buf(enc, 0, b->s_logits, 0);
        dory2_metal_enc_set_bytes(enc, 1, &fa, sizeof(fa));
        dory2_metal_enc_dispatch(enc, dory2_d3((lm_rows * V + 255u) / 256u, 1u, 1u), dory2_d3(256u, 1u, 1u));
    }

    b->fitq_xc.valid = false;
    if (phase != D2_PHASE_CORE_CODA_FROM_H13) {
        if (b->embed_tokens.is_fitq && b->embed_tokens.fitq_kind == DORY2_FITQ_KIND_INT8ROW) {
            D2FitqEmbedArgs ea = { M, H, V, 0u };
            dory2_metal_enc_set_pipe(enc, b->p_fitq_embed);
            dory2_metal_enc_set_buf(enc, 0, b->embed_tokens.buf, b->embed_tokens.off);
            dory2_metal_enc_set_buf(enc, 1, b->embed_tokens.fitq_srow_buf, b->embed_tokens.fitq_srow_off);
            dory2_metal_enc_set_buf(enc, 2, b->s_toks, 0);
            dory2_metal_enc_set_buf(enc, 3, b->s_h_in, 0);
            dory2_metal_enc_set_bytes(enc, 4, &ea, sizeof(ea));
            dory2_metal_enc_dispatch(enc, dory2_d3(M, 1u, 1u), dory2_d3(256u, 1u, 1u));
        } else {
            d2_sh_embed_args_t ea = { M, H, V, (uint32_t)b->embed_tokens.dtype };
            dory2_metal_enc_set_pipe(enc, b->p_embed);
            dory2_metal_enc_set_buf(enc, 0, b->embed_tokens.buf, b->embed_tokens.off);
            dory2_metal_enc_set_buf(enc, 1, b->s_toks, 0);
            dory2_metal_enc_set_buf(enc, 2, b->s_h_in, 0);
            dory2_metal_enc_set_bytes(enc, 3, &ea, sizeof(ea));
            dory2_metal_enc_dispatch(enc, dory2_d3(M, 1u, 1u), dory2_d3(256u, 1u, 1u));
        }
    }

    bool _pending_cond_res = false;
    const d2_layer_weights_t *_prev_cond_lw = NULL;
    size_t _prev_cond_hoff = 0u;

    #define FLUSH_COND_RES(RES_BUF, CUR_M, USE_IDX, ROW_OFF) do { \
        if (_pending_cond_res && _prev_cond_lw) { \
            const uint32_t _fm = (CUR_M); \
            d2_sh_norm_args_t _fga = { _fm, H, 0.0f, 1.0f }; \
            dory2_metal_enc_set_pipe(enc, (USE_IDX) ? b->p_gated_res_add_idx : b->p_gated_res_add); \
            dory2_metal_enc_set_buf(enc, 0, (RES_BUF), 0); \
            dory2_metal_enc_set_buf(enc, 1, b->s_y, 0); \
            dory2_metal_enc_set_buf(enc, 2, _prev_cond_lw->cond.gate, (USE_IDX) ? 0u : _prev_cond_hoff); \
            dory2_metal_enc_set_bytes(enc, 3, &_fga, sizeof(_fga)); \
            if (USE_IDX) dory2_metal_enc_set_buf(enc, 4, b->s_loop_row_ids, (ROW_OFF)); \
            dory2_metal_enc_dispatch(enc, dory2_d3((H + 15u) / 16u, (_fm + 15u) / 16u, 1u), dory2_d3(16u, 16u, 1u)); \
            _pending_cond_res = false; \
        } \
    } while (0)

    #define RUN_LAYER(LI, LOOP_IDX, RES_BUF, IS_COND, CUR_M, CUR_NSEQS, CUR_MAX_KVL, UNIF_ROW, USE_IDX, ROW_OFF) do { \
        b->fitq_xc.valid = false; \
        const uint32_t _M = (CUR_M); \
        const uint32_t _n_seqs = (CUR_NSEQS); \
        const uint32_t _max_kvl = (CUR_MAX_KVL); \
        const bool _use_idx = (USE_IDX); \
        const size_t _row_off = (ROW_OFF); \
        const d2_layer_weights_t *_lw = &b->layers[(LI)]; \
        uint32_t _row = (UNIF_ROW); \
        size_t _hoff = (size_t)_row * H * 4u; \
        size_t _roff = (size_t)_row * b->geom.loop_adapter_rank * 4u; \
        dory2_metal_buf_t *_y_base = b->s_y; \
        if (b->profile_ops) { (void)prof_switch(b, &cmd, &enc, &prof_cat, D2_PROF_NORM, prof_ms); } \
        const d2_wview_t *_w_first = (_lw->kind == DORY2_LAYER_MLP) ? &_lw->mlp_up \
                                   : ((_lw->kind == DORY2_LAYER_FULL_ATTN) ? &_lw->attn_q : &_lw->z_proj); \
        uint32_t _first_n = (_lw->kind == DORY2_LAYER_MLP) ? I \
                          : ((_lw->kind == DORY2_LAYER_FULL_ATTN) ? DORY2_CFG_ATTN_Q_SIZE : 3072u); \
        bool _need_yf16 = (_lw->kind == DORY2_LAYER_MLP) ? wview_has_lora(&_lw->mlp_up, lora_id) \
                        : ((_lw->kind == DORY2_LAYER_FULL_ATTN) \
                           ? (!_lw->attn_k.is_fitq || wview_has_lora(&_lw->attn_q, lora_id) || wview_has_lora(&_lw->attn_k, lora_id) || wview_has_lora(&_lw->attn_v, lora_id)) \
                           : true); \
        bool _can_entry_fwht = (b->fitq_use_fused && _w_first->is_fitq && _w_first->fitq_rot_in == 128u && \
                                _w_first->fitq_sin_buf != NULL && (H % 128u) == 0u); \
        uint32_t _entry_am = (_M == 1u) ? b->fitq_gemv_act_mode \
                           : (fitq_will_use_nax(b, _w_first, _M, _first_n, H) ? b->fitq_gemm_act_mode : b->fitq_gemv_act_mode); \
        uint32_t _entry_bs = fitq_eff_a8_bs(b, H); \
        if (_entry_bs > 128u) _entry_bs = 128u; \
        if (IS_COND) { \
            d2_sh_norm_args_t _na = { _M, H, b->geom.rms_norm_eps, 1.0f }; \
            dory2_metal_pipe_t *_p_res_ada = _use_idx ? b->p_res_rmsnorm_adaln_idx : b->p_res_rmsnorm_adaln; \
            if (_pending_cond_res && _prev_cond_lw && b->prefer_fused_m1 && _p_res_ada) { \
                /* Fused residual add + RMSNorm + AdaLN; write y_f32 to s_sp_out to avoid aliasing s_y. */ \
                _y_base = b->s_sp_out; \
                dory2_metal_enc_set_pipe(enc, _p_res_ada); \
                dory2_metal_enc_set_buf(enc, 0, (RES_BUF), 0); \
                dory2_metal_enc_set_buf(enc, 1, b->s_y, 0); \
                dory2_metal_enc_set_buf(enc, 2, _prev_cond_lw->cond.gate, _use_idx ? 0u : _prev_cond_hoff); \
                dory2_metal_enc_set_buf(enc, 3, _lw->norm_f32, 0); \
                dory2_metal_enc_set_buf(enc, 4, _lw->cond.scale, _use_idx ? 0u : _hoff); \
                dory2_metal_enc_set_buf(enc, 5, _lw->cond.shift, _use_idx ? 0u : _hoff); \
                dory2_metal_enc_set_buf(enc, 6, _y_base, 0); \
                dory2_metal_enc_set_buf(enc, 7, b->s_y_f16, 0); \
                dory2_metal_enc_set_bytes(enc, 8, &_na, sizeof(_na)); \
                if (_use_idx) dory2_metal_enc_set_buf(enc, 9, b->s_loop_row_ids, _row_off); \
                dory2_metal_enc_dispatch(enc, dory2_d3(_M, 1u, 1u), dory2_d3(256u, 1u, 1u)); \
                _pending_cond_res = false; \
            } else { \
                dory2_metal_enc_set_pipe(enc, _use_idx ? b->p_adaln_idx : b->p_adaln); \
                dory2_metal_enc_set_buf(enc, 0, (RES_BUF), 0); \
                dory2_metal_enc_set_buf(enc, 1, _lw->norm_f32, 0); \
                dory2_metal_enc_set_buf(enc, 2, _lw->cond.scale, _use_idx ? 0u : _hoff); \
                dory2_metal_enc_set_buf(enc, 3, _lw->cond.shift, _use_idx ? 0u : _hoff); \
                dory2_metal_enc_set_buf(enc, 4, _y_base, 0); \
                dory2_metal_enc_set_buf(enc, 5, b->s_y_f16, 0); \
                dory2_metal_enc_set_bytes(enc, 6, &_na, sizeof(_na)); \
                if (_use_idx) dory2_metal_enc_set_buf(enc, 7, b->s_loop_row_ids, _row_off); \
                dory2_metal_enc_dispatch(enc, dory2_d3(_M, 1u, 1u), dory2_d3(256u, 1u, 1u)); \
            } \
            if (b->profile_ops) { (void)prof_switch(b, &cmd, &enc, &prof_cat, D2_PROF_LOOP_SEAM, prof_ms); } \
            enc_linear(b, enc, &_lw->ad_down, lora_id, b->s_y_f16, b->s_ad_r, _M, b->geom.loop_adapter_rank, H, false, false); \
            if (!_use_idx && b->prefer_fused_m1 && _M == 1u && b->geom.loop_adapter_rank == 256u && \
                !wview_has_lora(&_lw->ad_up, lora_id) && !wview_has_lora(&_lw->ad_down, lora_id) && \
                _lw->ad_up.dtype == DORY2_TYPE_BF16 && _can_entry_fwht && b->p_fitq_loop_ad_up_bf16_fwht_m1) { \
                D2FitqNormFwhtArgs _nfa = { 1u, H, 256u, _entry_am, 0.0f, 1.0f, _need_yf16 ? 1u : 0u, _entry_bs }; \
                dory2_metal_enc_set_pipe(enc, b->p_fitq_loop_ad_up_bf16_fwht_m1); \
                dory2_metal_enc_set_buf(enc, 0, _lw->ad_up.buf, _lw->ad_up.off); \
                dory2_metal_enc_set_buf(enc, 1, b->s_ad_r, 0); \
                dory2_metal_enc_set_buf(enc, 2, _lw->cond.adapter_gate, _roff); \
                dory2_metal_enc_set_buf(enc, 3, _y_base, 0); \
                dory2_metal_enc_set_buf(enc, 4, b->s_y_f16, 0); \
                dory2_metal_enc_set_buf(enc, 5, _w_first->fitq_sin_buf, _w_first->fitq_sin_off); \
                dory2_metal_enc_set_buf(enc, 6, b->s_fitq_x, 0); \
                dory2_metal_enc_set_buf(enc, 7, b->s_fitq_xscale, 0); \
                dory2_metal_enc_set_buf(enc, 8, b->s_fitq_xsuma, 0); \
                dory2_metal_enc_set_bytes(enc, 9, &_nfa, sizeof(_nfa)); \
                dory2_metal_enc_dispatch(enc, dory2_d3(H / 128u, 1u, 1u), dory2_d3(256u, 1u, 1u)); \
                b->fitq_xc.valid = true; \
                b->fitq_xc.src_buf = b->s_y_f16; b->fitq_xc.src_off = 0u; \
                b->fitq_xc.sin_buf = _w_first->fitq_sin_buf; b->fitq_xc.sin_off = _w_first->fitq_sin_off; \
                b->fitq_xc.dst_buf = b->s_fitq_x; b->fitq_xc.dst_scale = b->s_fitq_xscale; b->fitq_xc.dst_suma = b->s_fitq_xsuma; \
                b->fitq_xc.M = 1u; b->fitq_xc.K = H; b->fitq_xc.rot_in = 128u; \
                b->fitq_xc.act_mode = _entry_am; b->fitq_xc.a8_bs = _entry_bs; \
            } else { \
                dory2_metal_pipe_t *_pad = (!_use_idx && b->prefer_fused_m1 && _M == 1u && b->geom.loop_adapter_rank == 256u && \
                                            !wview_has_lora(&_lw->ad_up, lora_id) && !wview_has_lora(&_lw->ad_down, lora_id)) \
                                         ? ((_lw->ad_up.dtype == DORY2_TYPE_Q4_0) ? b->p_loop_ad_up_q4_m1 \
                                          : ((_lw->ad_up.dtype == DORY2_TYPE_Q8_0) ? b->p_loop_ad_up_q8_m1 \
                                          : ((_lw->ad_up.dtype == DORY2_TYPE_BF16) ? b->p_loop_ad_up_bf16_m1 : NULL))) \
                                         : NULL; \
                if (_pad) { \
                    d2_sh_gemv_args_t _aup = { 1u, H, 256u, (uint32_t)_lw->ad_up.dtype, 0u, 0u, _lw->ad_up.ws2, 0u }; \
                    dory2_metal_enc_set_pipe(enc, _pad); \
                    dory2_metal_enc_set_buf(enc, 0, _lw->ad_up.buf, _lw->ad_up.off); \
                    dory2_metal_enc_set_buf(enc, 1, b->s_ad_r, 0); \
                    dory2_metal_enc_set_buf(enc, 2, _lw->cond.adapter_gate, _roff); \
                    dory2_metal_enc_set_buf(enc, 3, _y_base, 0); \
                    dory2_metal_enc_set_buf(enc, 4, b->s_y_f16, 0); \
                    dory2_metal_enc_set_bytes(enc, 5, &_aup, sizeof(_aup)); \
                    dory2_metal_enc_dispatch(enc, dory2_d3((H + 15u) / 16u, 1u, 1u), dory2_d3(128u, 1u, 1u)); \
                } else { \
                    d2_sh_norm_args_t _ga = { _M, b->geom.loop_adapter_rank, 0.0f, 1.0f }; \
                    dory2_metal_enc_set_pipe(enc, _use_idx ? b->p_mul_gate_f16_idx : b->p_mul_gate_f16); \
                    dory2_metal_enc_set_buf(enc, 0, b->s_ad_r, 0); \
                    dory2_metal_enc_set_buf(enc, 1, _lw->cond.adapter_gate, _use_idx ? 0u : _roff); \
                    dory2_metal_enc_set_buf(enc, 2, b->s_ad_r_f16, 0); \
                    dory2_metal_enc_set_bytes(enc, 3, &_ga, sizeof(_ga)); \
                    if (_use_idx) dory2_metal_enc_set_buf(enc, 4, b->s_loop_row_ids, _row_off); \
                    dory2_metal_enc_dispatch(enc, dory2_d3((b->geom.loop_adapter_rank + 15u) / 16u, (_M + 15u) / 16u, 1u), dory2_d3(16u, 16u, 1u)); \
                    enc_linear(b, enc, &_lw->ad_up, lora_id, b->s_ad_r_f16, b->s_ad_out, _M, H, b->geom.loop_adapter_rank, false, false); \
                    d2_sh_act_args_t _aa = { _M * H, 1.0f, 0u, 0u }; \
                    dory2_metal_enc_set_pipe(enc, b->p_add_f16); \
                    dory2_metal_enc_set_buf(enc, 0, _y_base, 0); \
                    dory2_metal_enc_set_buf(enc, 1, b->s_ad_out, 0); \
                    dory2_metal_enc_set_buf(enc, 2, b->s_y_f16, 0); \
                    dory2_metal_enc_set_bytes(enc, 3, &_aa, sizeof(_aa)); \
                    dory2_metal_enc_dispatch(enc, dory2_d3((_M * H + 255u) / 256u, 1u, 1u), dory2_d3(256u, 1u, 1u)); \
                } \
                b->fitq_xc.valid = false; \
            } \
        } else if (_can_entry_fwht && b->p_fitq_rmsnorm_fwht) { \
            D2FitqNormFwhtArgs _nfa = { _M, H, 0u, _entry_am, b->geom.rms_norm_eps, 1.0f, _need_yf16 ? 1u : 0u, _entry_bs }; \
            dory2_metal_enc_set_pipe(enc, b->p_fitq_rmsnorm_fwht); \
            dory2_metal_enc_set_buf(enc, 0, (RES_BUF), 0); \
            dory2_metal_enc_set_buf(enc, 1, _lw->norm_f32, 0); \
            dory2_metal_enc_set_buf(enc, 2, _w_first->fitq_sin_buf, _w_first->fitq_sin_off); \
            dory2_metal_enc_set_buf(enc, 3, b->s_y_f16, 0); \
            dory2_metal_enc_set_buf(enc, 4, b->s_fitq_x, 0); \
            dory2_metal_enc_set_buf(enc, 5, b->s_fitq_xscale, 0); \
            dory2_metal_enc_set_buf(enc, 6, b->s_fitq_xsuma, 0); \
            dory2_metal_enc_set_bytes(enc, 7, &_nfa, sizeof(_nfa)); \
            dory2_metal_enc_dispatch(enc, dory2_d3(_M, 1u, 1u), dory2_d3(256u, 1u, 1u)); \
            b->fitq_xc.valid = true; \
            b->fitq_xc.src_buf = b->s_y_f16; b->fitq_xc.src_off = 0u; \
            b->fitq_xc.sin_buf = _w_first->fitq_sin_buf; b->fitq_xc.sin_off = _w_first->fitq_sin_off; \
            b->fitq_xc.dst_buf = b->s_fitq_x; b->fitq_xc.dst_scale = b->s_fitq_xscale; b->fitq_xc.dst_suma = b->s_fitq_xsuma; \
            b->fitq_xc.M = _M; b->fitq_xc.K = H; b->fitq_xc.rot_in = 128u; \
            b->fitq_xc.act_mode = _entry_am; b->fitq_xc.a8_bs = _entry_bs; \
        } else { \
            d2_sh_norm_args_t _na = { _M, H, b->geom.rms_norm_eps, 1.0f }; \
            dory2_metal_enc_set_pipe(enc, b->p_rmsnorm_f16); \
            dory2_metal_enc_set_buf(enc, 0, (RES_BUF), 0); \
            dory2_metal_enc_set_buf(enc, 1, _lw->norm_f32, 0); \
            dory2_metal_enc_set_buf(enc, 2, b->s_y_f16, 0); \
            dory2_metal_enc_set_bytes(enc, 3, &_na, sizeof(_na)); \
            dory2_metal_enc_dispatch(enc, dory2_d3(_M, 1u, 1u), dory2_d3(256u, 1u, 1u)); \
        } \
        if (_lw->kind == DORY2_LAYER_MLP) { \
            if (b->profile_ops) { (void)prof_switch(b, &cmd, &enc, &prof_cat, D2_PROF_MLP_UP, prof_ms); } \
            if (_lw->mlp_up.is_fitq && _lw->mlp_down.is_fitq && b->fitq_use_fused && \
                !wview_has_lora(&_lw->mlp_up, lora_id) && !wview_has_lora(&_lw->mlp_down, lora_id) && \
                _lw->mlp_up.fitq_rot_out == 128u && _lw->mlp_down.fitq_rot_in == 128u && (I % 128u) == 0u) { \
                enc_fitq_linear_ex(b, enc, &_lw->mlp_up, lora_id, b->s_y_f16, 0u, b->s_mlp_h_f16, _M, I, H, true, true, false, &_lw->mlp_down); \
                if (!b->fitq_xc.valid || b->fitq_xc.src_buf != b->s_mlp_h_f16) b->fitq_xc.valid = false; \
            } else { \
                enc_linear(b, enc, &_lw->mlp_up, lora_id, b->s_y_f16, b->s_mlp_h_f16, _M, I, H, true, true); \
                b->fitq_xc.valid = false; \
            } \
            if (b->profile_ops) { (void)prof_switch(b, &cmd, &enc, &prof_cat, D2_PROF_MLP_DOWN, prof_ms); } \
            enc_linear(b, enc, &_lw->mlp_down, lora_id, b->s_mlp_h_f16, b->s_y, _M, H, I, false, false); \
            b->fitq_xc.valid = false; \
        } else if (_lw->kind == DORY2_LAYER_FULL_ATTN) { \
            if (b->profile_ops) { (void)prof_switch(b, &cmd, &enc, &prof_cat, D2_PROF_FA_KV, prof_ms); } \
            dory2_kv_map_t _km = dory2_kv_map_layer_loop(&b->geom, (LI), (LOOP_IDX), cache_loops, b->cfg.kv_mode); \
            dory2_kv_quant_t _kvq = dory2_kv_quant_for_layer_loop(&b->geom, (LI), (LOOP_IDX), b->cfg.kv_mode, b->cfg.kv_quant); \
            bool _tier_is_q4 = false; \
            int32_t _tier_slot = (!is_draft_cache && b->cfg.kv_mode == DORY2_KV_ASYM_LOOP) \
                               ? map_asym_tier_slot(&b->geom, (LI), (LOOP_IDX), cache_loops, &_tier_is_q4) : _km.kv_slot; \
            uint32_t _eff_kv_nslots = (!is_draft_cache && b->cfg.kv_mode == DORY2_KV_ASYM_LOOP) \
                                    ? (_tier_is_q4 ? b->q4_kv_n_slots : b->q8_kv_n_slots) : kv_nslots; \
            bool _is_asym_q4 = (!is_draft_cache && b->cfg.kv_mode == DORY2_KV_ASYM_LOOP && _tier_is_q4 && b->p_kv_store_asym && b->p_fa_dec_gqa3_sink); \
            bool _is_asym_q8 = (!is_draft_cache && b->cfg.kv_mode == DORY2_KV_ASYM_LOOP && !_tier_is_q4 && b->k_q8_data); \
            dory2_metal_buf_t *_kd = is_draft_cache ? b->draft_k_data : (_is_asym_q8 ? b->k_q8_data : b->k_data); \
            dory2_metal_buf_t *_ks = is_draft_cache ? b->draft_k_scales : (_is_asym_q8 ? b->k_q8_scales : b->k_scales); \
            dory2_metal_buf_t *_vd = is_draft_cache ? b->draft_v_data : (_is_asym_q8 ? b->v_q8_data : b->v_data); \
            dory2_metal_buf_t *_vs = is_draft_cache ? b->draft_v_scales : (_is_asym_q8 ? b->v_q8_scales : b->v_scales); \
            if (!is_draft_cache && b->cfg.kv_mode == DORY2_KV_ASYM_LOOP && _tier_is_q4 && !_is_asym_q4 && !b->warned_asym_fallback) { \
                fprintf(stderr, "[dory2_mac] WARN: asym_loop sink kernels absent; falling back to single-tier KV\n"); \
                b->warned_asym_fallback = true; \
            } \
            uint32_t _use_rot = (b->cfg.kv_rot && !b->kv_rot_offline) ? 1u : 0u; \
            uint32_t _n_sink = _is_asym_q4 ? b->cfg.asym_sink_tokens : 0u; \
            size_t _sink_slab = (size_t)b->q4_kv_n_slots * b->cfg.asym_sink_tokens * b->geom.n_kv_heads * b->geom.head_dim * 2u; \
            if (b->prefer_fused_m1 && _M == 1u && H <= 4096u && b->p_attn_qkv_q4_m1 && \
                _lw->attn_q.dtype == DORY2_TYPE_Q4_0 && _lw->attn_k.dtype == DORY2_TYPE_Q4_0 && _lw->attn_v.dtype == DORY2_TYPE_Q4_0 && \
                !wview_has_lora(&_lw->attn_q, lora_id) && !wview_has_lora(&_lw->attn_k, lora_id) && !wview_has_lora(&_lw->attn_v, lora_id)) { \
                d2_sh_attn_qkv_args_t _qkv = { H, DORY2_CFG_ATTN_Q_SIZE, DORY2_CFG_ATTN_KV_SIZE, DORY2_CFG_ATTN_KV_SIZE }; \
                uint32_t _tgs = (DORY2_CFG_ATTN_Q_SIZE + 15u) / 16u + 2u * ((DORY2_CFG_ATTN_KV_SIZE + 15u) / 16u); \
                dory2_metal_enc_set_pipe(enc, b->p_attn_qkv_q4_m1); \
                dory2_metal_enc_set_buf(enc, 0, _lw->attn_q.buf, _lw->attn_q.off); \
                dory2_metal_enc_set_buf(enc, 1, _lw->attn_k.buf, _lw->attn_k.off); \
                dory2_metal_enc_set_buf(enc, 2, _lw->attn_v.buf, _lw->attn_v.off); \
                dory2_metal_enc_set_buf(enc, 3, b->s_y_f16, 0); \
                dory2_metal_enc_set_buf(enc, 4, b->s_q, 0); \
                dory2_metal_enc_set_buf(enc, 5, b->s_k, 0); \
                dory2_metal_enc_set_buf(enc, 6, b->s_v, 0); \
                dory2_metal_enc_set_bytes(enc, 7, &_qkv, sizeof(_qkv)); \
                dory2_metal_enc_dispatch(enc, dory2_d3(_tgs, 1u, 1u), dory2_d3(128u, 1u, 1u)); \
            } else if (_M == 1u && enc_fitq_proj4_m1(b, enc, lora_id, b->s_y_f16, H, \
                           &_lw->attn_q, b->s_q, DORY2_CFG_ATTN_Q_SIZE, \
                           &_lw->attn_k, b->s_k, DORY2_CFG_ATTN_KV_SIZE, \
                           &_lw->attn_v, b->s_v, DORY2_CFG_ATTN_KV_SIZE, NULL, NULL, 0u)) { \
                /* Fused FITQ 3-proj + rot_out=128 in 1 dispatch */ \
            } else if (_M == 1u && enc_fitq_proj4_m1(b, enc, lora_id, b->s_y_f16, H, \
                           &_lw->attn_q, b->s_q, DORY2_CFG_ATTN_Q_SIZE, \
                           &_lw->attn_v, b->s_v, DORY2_CFG_ATTN_KV_SIZE, NULL, NULL, 0u, NULL, NULL, 0u)) { \
                enc_linear(b, enc, &_lw->attn_k, lora_id, b->s_y_f16, b->s_k, _M, DORY2_CFG_ATTN_KV_SIZE, H, false, false); \
            } else if (_M > 1u && b->fitq_use_fused && b->p_fitq_fwht_out4 && \
                       _lw->attn_q.is_fitq && _lw->attn_k.is_fitq && _lw->attn_v.is_fitq && \
                       !wview_has_lora(&_lw->attn_q, lora_id) && !wview_has_lora(&_lw->attn_k, lora_id) && !wview_has_lora(&_lw->attn_v, lora_id) && \
                       _lw->attn_q.fitq_rot_out == 128u && _lw->attn_k.fitq_rot_out == 128u && _lw->attn_v.fitq_rot_out == 128u && \
                       _lw->attn_q.fitq_sout_buf && _lw->attn_k.fitq_sout_buf && _lw->attn_v.fitq_sout_buf) { \
                enc_fitq_linear_ex(b, enc, &_lw->attn_q, lora_id, b->s_y_f16, 0u, b->s_q, _M, DORY2_CFG_ATTN_Q_SIZE, H, false, false, true, NULL); \
                enc_fitq_linear_ex(b, enc, &_lw->attn_k, lora_id, b->s_y_f16, 0u, b->s_k, _M, DORY2_CFG_ATTN_KV_SIZE, H, false, false, true, NULL); \
                enc_fitq_linear_ex(b, enc, &_lw->attn_v, lora_id, b->s_y_f16, 0u, b->s_v, _M, DORY2_CFG_ATTN_KV_SIZE, H, false, false, true, NULL); \
                enc_fitq_fwht_out4(b, enc, _M, &_lw->attn_q, b->s_q, DORY2_CFG_ATTN_Q_SIZE, \
                                   &_lw->attn_k, b->s_k, DORY2_CFG_ATTN_KV_SIZE, \
                                   &_lw->attn_v, b->s_v, DORY2_CFG_ATTN_KV_SIZE, NULL, NULL, 0u); \
            } else if (_M > 1u && b->fitq_use_fused && b->p_fitq_fwht_out4 && \
                       _lw->attn_q.is_fitq && !_lw->attn_k.is_fitq && _lw->attn_v.is_fitq && \
                       !wview_has_lora(&_lw->attn_q, lora_id) && !wview_has_lora(&_lw->attn_v, lora_id) && \
                       _lw->attn_q.fitq_rot_out == 128u && _lw->attn_v.fitq_rot_out == 128u && \
                       _lw->attn_q.fitq_sout_buf && _lw->attn_v.fitq_sout_buf) { \
                enc_fitq_linear_ex(b, enc, &_lw->attn_q, lora_id, b->s_y_f16, 0u, b->s_q, _M, DORY2_CFG_ATTN_Q_SIZE, H, false, false, true, NULL); \
                enc_fitq_linear_ex(b, enc, &_lw->attn_v, lora_id, b->s_y_f16, 0u, b->s_v, _M, DORY2_CFG_ATTN_KV_SIZE, H, false, false, true, NULL); \
                enc_fitq_fwht_out4(b, enc, _M, &_lw->attn_q, b->s_q, DORY2_CFG_ATTN_Q_SIZE, \
                                   &_lw->attn_v, b->s_v, DORY2_CFG_ATTN_KV_SIZE, NULL, NULL, 0u, NULL, NULL, 0u); \
                enc_linear(b, enc, &_lw->attn_k, lora_id, b->s_y_f16, b->s_k, _M, DORY2_CFG_ATTN_KV_SIZE, H, false, false); \
            } else { \
                enc_linear(b, enc, &_lw->attn_q, lora_id, b->s_y_f16, b->s_q, _M, DORY2_CFG_ATTN_Q_SIZE, H, false, false); \
                enc_linear(b, enc, &_lw->attn_k, lora_id, b->s_y_f16, b->s_k, _M, DORY2_CFG_ATTN_KV_SIZE, H, false, false); \
                enc_linear(b, enc, &_lw->attn_v, lora_id, b->s_y_f16, b->s_v, _M, DORY2_CFG_ATTN_KV_SIZE, H, false, false); \
            } \
            if (_is_asym_q4 && _n_seqs > 1u) { \
                for (uint32_t _si = 0u; _si < _n_seqs; ++_si) { \
                    uint32_t _base = _si * seq_tok_len; \
                    size_t _so = (size_t)slot_ids_in[_si] * _sink_slab; \
                    d2_sh_kv_store_args_t _ksa = { \
                        seq_tok_len, b->geom.n_attn_heads, b->geom.n_kv_heads, b->geom.head_dim, (uint32_t)_kvq, \
                        (uint32_t)_tier_slot, _eff_kv_nslots, b->cfg.block_tokens, 1u, \
                        0u, 0u, 0u, _use_rot, (_use_rot && b->kv_rot.signs) ? 1u : 0u, \
                        b->geom.rms_norm_eps, 0.0f, 0u, _n_sink, 0u, 0u \
                    }; \
                    dory2_metal_enc_set_pipe(enc, b->p_kv_store_asym); \
                    dory2_metal_enc_set_buf(enc, 0, b->s_q, (size_t)_base * DORY2_CFG_ATTN_Q_SIZE * 4u); \
                    dory2_metal_enc_set_buf(enc, 1, b->s_k, (size_t)_base * DORY2_CFG_ATTN_KV_SIZE * 4u); \
                    dory2_metal_enc_set_buf(enc, 2, b->s_v, (size_t)_base * DORY2_CFG_ATTN_KV_SIZE * 4u); \
                    dory2_metal_enc_set_buf(enc, 3, b->dummy_buf, 0); \
                    dory2_metal_enc_set_buf(enc, 4, b->dummy_buf, 0); \
                    dory2_metal_enc_set_buf(enc, 5, b->rot_signs_buf, 0); \
                    dory2_metal_enc_set_buf(enc, 6, b->s_pos, (size_t)_base * 4u); \
                    dory2_metal_enc_set_buf(enc, 7, b->s_bt_off, (size_t)_base * 4u); \
                    dory2_metal_enc_set_buf(enc, 8, b->s_block_table, 0); \
                    dory2_metal_enc_set_buf(enc, 9, b->all_ones_mask, 0); \
                    dory2_metal_enc_set_buf(enc, 10, b->s_kv_stash, (size_t)_base * 2u * DORY2_CFG_ATTN_KV_SIZE * 4u); \
                    dory2_metal_enc_set_buf(enc, 11, b->s_q_f16, (size_t)_base * DORY2_CFG_ATTN_Q_SIZE * 2u); \
                    dory2_metal_enc_set_buf(enc, 12, _kd, 0); \
                    dory2_metal_enc_set_buf(enc, 13, _ks, 0); \
                    dory2_metal_enc_set_buf(enc, 14, _vd, 0); \
                    dory2_metal_enc_set_buf(enc, 15, _vs, 0); \
                    dory2_metal_enc_set_bytes(enc, 16, &_ksa, sizeof(_ksa)); \
                    dory2_metal_enc_set_buf(enc, 17, b->k_sink_bf16, _so); \
                    dory2_metal_enc_set_buf(enc, 18, b->v_sink_bf16, _so); \
                    dory2_metal_enc_dispatch(enc, dory2_d3(seq_tok_len, b->geom.n_attn_heads + 2u * b->geom.n_kv_heads, 1u), dory2_d3(32u, 1u, 1u)); \
                    d2_sh_fa_args_t _faa = { \
                        seq_tok_len, b->geom.n_attn_heads, b->geom.n_kv_heads, b->geom.head_dim, (uint32_t)_kvq, \
                        (uint32_t)_tier_slot, _eff_kv_nslots, b->cfg.block_tokens, 1u, 0u, 0u, \
                        _use_rot, (_use_rot && b->kv_rot.signs) ? 1u : 0u, \
                        DORY2_CFG_ATTN_SCALE, _n_sink, 0u \
                    }; \
                    dory2_metal_enc_set_pipe(enc, b->p_fa_dec_gqa3_sink); \
                    dory2_metal_enc_set_buf(enc, 0, b->s_q_f16, (size_t)_base * DORY2_CFG_ATTN_Q_SIZE * 2u); \
                    dory2_metal_enc_set_buf(enc, 1, _kd, 0); \
                    dory2_metal_enc_set_buf(enc, 2, _ks, 0); \
                    dory2_metal_enc_set_buf(enc, 3, _vd, 0); \
                    dory2_metal_enc_set_buf(enc, 4, _vs, 0); \
                    dory2_metal_enc_set_buf(enc, 5, b->s_block_table, 0); \
                    dory2_metal_enc_set_buf(enc, 6, b->s_pos, (size_t)_base * 4u); \
                    dory2_metal_enc_set_buf(enc, 7, b->s_bt_off, (size_t)_base * 4u); \
                    dory2_metal_enc_set_buf(enc, 8, b->s_kv_len, (size_t)_base * 4u); \
                    dory2_metal_enc_set_buf(enc, 9, b->s_anc_masks, 0); \
                    dory2_metal_enc_set_buf(enc, 10, b->rot_signs_buf, 0); \
                    dory2_metal_enc_set_buf(enc, 11, b->s_attn_o, (size_t)_base * DORY2_CFG_ATTN_Q_SIZE * 4u); \
                    dory2_metal_enc_set_buf(enc, 12, b->s_attn_sm, 0); \
                    dory2_metal_enc_set_bytes(enc, 13, &_faa, sizeof(_faa)); \
                    dory2_metal_enc_set_buf(enc, 14, b->k_sink_bf16, _so); \
                    dory2_metal_enc_set_buf(enc, 15, b->v_sink_bf16, _so); \
                    dory2_metal_enc_dispatch(enc, dory2_d3(b->geom.n_kv_heads, seq_tok_len, 1u), dory2_d3(32u, 1u, 1u)); \
                } \
                d2_sh_act_args_t _ca = { _M * H, 1.0f, 0u, 0u }; \
                dory2_metal_enc_set_pipe(enc, b->p_cast_f16); \
                dory2_metal_enc_set_buf(enc, 0, b->s_attn_o, 0); \
                dory2_metal_enc_set_buf(enc, 1, b->s_attn_o_f16, 0); \
                dory2_metal_enc_set_bytes(enc, 2, &_ca, sizeof(_ca)); \
                dory2_metal_enc_dispatch(enc, dory2_d3((_M * H + 255u) / 256u, 1u, 1u), dory2_d3(256u, 1u, 1u)); \
            } else { \
                size_t _sink_off = _is_asym_q4 ? ((size_t)slot_ids_in[0] * _sink_slab) : 0u; \
                d2_sh_kv_store_args_t _ksa = { \
                    _M, b->geom.n_attn_heads, b->geom.n_kv_heads, b->geom.head_dim, (uint32_t)_kvq, \
                    (uint32_t)_tier_slot, _eff_kv_nslots, b->cfg.block_tokens, 1u, \
                    0u, 0u, 0u, _use_rot, (_use_rot && b->kv_rot.signs) ? 1u : 0u, \
                    b->geom.rms_norm_eps, 0.0f, 0u, _n_sink, 0u, 0u \
                }; \
                dory2_metal_enc_set_pipe(enc, _is_asym_q4 ? b->p_kv_store_asym : b->p_kv_store); \
                dory2_metal_enc_set_buf(enc, 0, b->s_q, 0); \
                dory2_metal_enc_set_buf(enc, 1, b->s_k, 0); \
                dory2_metal_enc_set_buf(enc, 2, b->s_v, 0); \
                dory2_metal_enc_set_buf(enc, 3, b->dummy_buf, 0); \
                dory2_metal_enc_set_buf(enc, 4, b->dummy_buf, 0); \
                dory2_metal_enc_set_buf(enc, 5, b->rot_signs_buf, 0); \
                dory2_metal_enc_set_buf(enc, 6, b->s_pos, 0); \
                dory2_metal_enc_set_buf(enc, 7, b->s_bt_off, 0); \
                dory2_metal_enc_set_buf(enc, 8, b->s_block_table, 0); \
                dory2_metal_enc_set_buf(enc, 9, b->all_ones_mask, 0); \
                dory2_metal_enc_set_buf(enc, 10, b->s_kv_stash, 0); \
                dory2_metal_enc_set_buf(enc, 11, b->s_q_f16, 0); \
                dory2_metal_enc_set_buf(enc, 12, _kd, 0); \
                dory2_metal_enc_set_buf(enc, 13, _ks, 0); \
                dory2_metal_enc_set_buf(enc, 14, _vd, 0); \
                dory2_metal_enc_set_buf(enc, 15, _vs, 0); \
                dory2_metal_enc_set_bytes(enc, 16, &_ksa, sizeof(_ksa)); \
                if (_is_asym_q4) { \
                    dory2_metal_enc_set_buf(enc, 17, b->k_sink_bf16, _sink_off); \
                    dory2_metal_enc_set_buf(enc, 18, b->v_sink_bf16, _sink_off); \
                } \
                dory2_metal_enc_dispatch(enc, dory2_d3(_M, b->geom.n_attn_heads + 2u * b->geom.n_kv_heads, 1u), dory2_d3(32u, 1u, 1u)); \
                bool _use_prefill_fa = (!is_draft_cache && _n_seqs == 1u && _M >= 16u && (b->p_fa_prefill_gqa3_nax_f16 || b->p_fa_prefill_gqa3)); \
                if (_use_prefill_fa) { \
                    bool _fa_nax_f16 = (b->prefer_fa_nax && b->p_fa_prefill_gqa3_nax_f16 != NULL); \
                    d2_sh_fa_args_t _faa = { \
                        _M, b->geom.n_attn_heads, b->geom.n_kv_heads, b->geom.head_dim, (uint32_t)_kvq, \
                        (uint32_t)_tier_slot, _eff_kv_nslots, b->cfg.block_tokens, 1u, 0u, 0u, \
                        _use_rot, (_use_rot && b->kv_rot.signs) ? 1u : 0u, \
                        DORY2_CFG_ATTN_SCALE, _n_sink, 0u \
                    }; \
                    dory2_metal_enc_set_pipe(enc, _fa_nax_f16 ? b->p_fa_prefill_gqa3_nax_f16 : b->p_fa_prefill_gqa3); \
                    dory2_metal_enc_set_buf(enc, 0, b->s_q_f16, 0); \
                    dory2_metal_enc_set_buf(enc, 1, _kd, 0); \
                    dory2_metal_enc_set_buf(enc, 2, _ks, 0); \
                    dory2_metal_enc_set_buf(enc, 3, _vd, 0); \
                    dory2_metal_enc_set_buf(enc, 4, _vs, 0); \
                    dory2_metal_enc_set_buf(enc, 5, b->s_block_table, 0); \
                    dory2_metal_enc_set_buf(enc, 6, b->s_pos, 0); \
                    dory2_metal_enc_set_buf(enc, 7, b->s_bt_off, 0); \
                    dory2_metal_enc_set_buf(enc, 8, b->s_kv_len, 0); \
                    dory2_metal_enc_set_buf(enc, 9, b->s_anc_masks, 0); \
                    dory2_metal_enc_set_buf(enc, 10, b->rot_signs_buf, 0); \
                    dory2_metal_enc_set_buf(enc, 11, _fa_nax_f16 ? b->s_attn_o_f16 : b->s_attn_o, 0); \
                    dory2_metal_enc_set_bytes(enc, 13, &_faa, sizeof(_faa)); \
                    dory2_metal_enc_set_buf(enc, 14, _is_asym_q4 ? b->k_sink_bf16 : b->dummy_buf, _sink_off); \
                    dory2_metal_enc_set_buf(enc, 15, _is_asym_q4 ? b->v_sink_bf16 : b->dummy_buf, _sink_off); \
                    dory2_metal_enc_dispatch(enc, dory2_d3(b->geom.n_kv_heads, (_M + 15u) / 16u, 1u), dory2_d3(_fa_nax_f16 ? 128u : 256u, 1u, 1u)); \
                    if (!_fa_nax_f16) { \
                        d2_sh_act_args_t _ca = { _M * H, 1.0f, 0u, 0u }; \
                        dory2_metal_enc_set_pipe(enc, b->p_cast_f16); \
                        dory2_metal_enc_set_buf(enc, 0, b->s_attn_o, 0); \
                        dory2_metal_enc_set_buf(enc, 1, b->s_attn_o_f16, 0); \
                        dory2_metal_enc_set_bytes(enc, 2, &_ca, sizeof(_ca)); \
                        dory2_metal_enc_dispatch(enc, dory2_d3((_M * H + 255u) / 256u, 1u, 1u), dory2_d3(256u, 1u, 1u)); \
                    } \
                } else { \
                    uint32_t _max_sp = (b->max_m * 8u) / _M; \
                    if (_max_sp > 32u) _max_sp = 32u; \
                    if (_max_sp < 1u) _max_sp = 1u; \
                    uint32_t _nsp = (_M == 1u) ? ((_max_kvl >= 2048u) ? 32u : ((_max_kvl >= 512u) ? 16u : ((_max_kvl >= 128u) ? 8u : 1u))) \
                                               : ((_max_kvl >= 3072u) ? 8u : ((_max_kvl >= 1024u) ? ((_M <= 8u) ? 8u : 4u) : ((_max_kvl >= 256u && _M <= 8u) ? 4u : 1u))); \
                    if (_nsp > _max_sp) _nsp = _max_sp; \
                    d2_sh_fa_args_t _faa = { \
                        _M, b->geom.n_attn_heads, b->geom.n_kv_heads, b->geom.head_dim, (uint32_t)_kvq, \
                        (uint32_t)_tier_slot, _eff_kv_nslots, b->cfg.block_tokens, _nsp, 0u, 0u, \
                        _use_rot, (_use_rot && b->kv_rot.signs) ? 1u : 0u, \
                        DORY2_CFG_ATTN_SCALE, _n_sink, 0u \
                    }; \
                    bool _use_gqa3 = (b->p_fa_dec_gqa3 && b->geom.n_attn_heads == b->geom.n_kv_heads * 3u && b->geom.head_dim == 128u); \
                    dory2_metal_pipe_t *_fap = _is_asym_q4 ? b->p_fa_dec_gqa3_sink : (_use_gqa3 ? b->p_fa_dec_gqa3 : b->p_fa_dec); \
                    dory2_metal_enc_set_pipe(enc, _fap); \
                    dory2_metal_enc_set_buf(enc, 0, b->s_q_f16, 0); \
                    dory2_metal_enc_set_buf(enc, 1, _kd, 0); \
                    dory2_metal_enc_set_buf(enc, 2, _ks, 0); \
                    dory2_metal_enc_set_buf(enc, 3, _vd, 0); \
                    dory2_metal_enc_set_buf(enc, 4, _vs, 0); \
                    dory2_metal_enc_set_buf(enc, 5, b->s_block_table, 0); \
                    dory2_metal_enc_set_buf(enc, 6, b->s_pos, 0); \
                    dory2_metal_enc_set_buf(enc, 7, b->s_bt_off, 0); \
                    dory2_metal_enc_set_buf(enc, 8, b->s_kv_len, 0); \
                    dory2_metal_enc_set_buf(enc, 9, b->s_anc_masks, 0); \
                    dory2_metal_enc_set_buf(enc, 10, b->rot_signs_buf, 0); \
                    dory2_metal_enc_set_buf(enc, 11, b->s_attn_o, 0); \
                    dory2_metal_enc_set_buf(enc, 12, b->s_attn_sm, 0); \
                    dory2_metal_enc_set_bytes(enc, 13, &_faa, sizeof(_faa)); \
                    if (_is_asym_q4) { \
                        dory2_metal_enc_set_buf(enc, 14, b->k_sink_bf16, _sink_off); \
                        dory2_metal_enc_set_buf(enc, 15, b->v_sink_bf16, _sink_off); \
                    } \
                    dory2_metal_enc_dispatch(enc, dory2_d3((_use_gqa3 || _is_asym_q4) ? b->geom.n_kv_heads : b->geom.n_attn_heads, _M, _nsp), dory2_d3(32u, 1u, 1u)); \
                    if (_nsp > 1u && b->p_fa_red_f16) { \
                        dory2_metal_enc_set_pipe(enc, b->p_fa_red_f16); \
                        dory2_metal_enc_set_buf(enc, 0, b->s_attn_o, 0); \
                        dory2_metal_enc_set_buf(enc, 1, b->s_attn_sm, 0); \
                        dory2_metal_enc_set_buf(enc, 2, b->rot_signs_buf, 0); \
                        dory2_metal_enc_set_buf(enc, 3, b->s_attn_o_f16, 0); \
                        dory2_metal_enc_set_bytes(enc, 4, &_faa, sizeof(_faa)); \
                        dory2_metal_enc_dispatch(enc, dory2_d3(b->geom.n_attn_heads, _M, 1u), dory2_d3(32u, 1u, 1u)); \
                    } else { \
                        if (_nsp > 1u) { \
                            dory2_metal_enc_set_pipe(enc, b->p_fa_red); \
                            dory2_metal_enc_set_buf(enc, 0, b->s_attn_o, 0); \
                            dory2_metal_enc_set_buf(enc, 1, b->s_attn_sm, 0); \
                            dory2_metal_enc_set_buf(enc, 2, b->rot_signs_buf, 0); \
                            dory2_metal_enc_set_buf(enc, 3, b->s_q, 0); \
                            dory2_metal_enc_set_bytes(enc, 4, &_faa, sizeof(_faa)); \
                            dory2_metal_enc_dispatch(enc, dory2_d3(b->geom.n_attn_heads, _M, 1u), dory2_d3(32u, 1u, 1u)); \
                        } \
                        d2_sh_act_args_t _ca = { _M * H, 1.0f, 0u, 0u }; \
                        dory2_metal_enc_set_pipe(enc, b->p_cast_f16); \
                        dory2_metal_enc_set_buf(enc, 0, (_nsp > 1u) ? b->s_q : b->s_attn_o, 0); \
                        dory2_metal_enc_set_buf(enc, 1, b->s_attn_o_f16, 0); \
                        dory2_metal_enc_set_bytes(enc, 2, &_ca, sizeof(_ca)); \
                        dory2_metal_enc_dispatch(enc, dory2_d3((_M * H + 255u) / 256u, 1u, 1u), dory2_d3(256u, 1u, 1u)); \
                    } \
                } \
            } \
            b->fitq_xc.valid = false; \
            enc_linear(b, enc, &_lw->attn_o, lora_id, b->s_attn_o_f16, b->s_y, _M, H, H, false, false); \
        } else { \
            if (b->profile_ops) { (void)prof_switch(b, &cmd, &enc, &prof_cat, D2_PROF_GDP_PROJ, prof_ms); } \
            int32_t _gs = map_gdp_slot(&b->geom, (LI), (LOOP_IDX), cache_loops); \
            if (b->prefer_fused_m1 && _M == 1u && H <= 4096u && b->p_gdp_proj6_q4_m1 && \
                _lw->z_proj.dtype == DORY2_TYPE_Q4_0 && _lw->v_proj.dtype == DORY2_TYPE_Q4_0 && \
                _lw->k_proj.dtype == DORY2_TYPE_Q4_0 && _lw->q_proj.dtype == DORY2_TYPE_Q4_0 && \
                _lw->b_proj.dtype == DORY2_TYPE_Q4_0 && _lw->a_proj.dtype == DORY2_TYPE_Q4_0 && \
                !wview_has_lora(&_lw->z_proj, lora_id) && !wview_has_lora(&_lw->v_proj, lora_id) && !wview_has_lora(&_lw->k_proj, lora_id) && \
                !wview_has_lora(&_lw->q_proj, lora_id) && !wview_has_lora(&_lw->b_proj, lora_id) && !wview_has_lora(&_lw->a_proj, lora_id)) { \
                d2_sh_gdp_proj6_args_t _p6 = { H, 3072u, 9216u, 1536u, 512u, 288u, 96u, 0u }; \
                uint32_t _tgs = (3072u + 15u)/16u + (9216u + 15u)/16u + (1536u + 15u)/16u + \
                                (512u + 15u)/16u + (288u + 15u)/16u + (96u + 15u)/16u; \
                dory2_metal_enc_set_pipe(enc, b->p_gdp_proj6_q4_m1); \
                dory2_metal_enc_set_buf(enc, 0, _lw->z_proj.buf, _lw->z_proj.off); \
                dory2_metal_enc_set_buf(enc, 1, _lw->v_proj.buf, _lw->v_proj.off); \
                dory2_metal_enc_set_buf(enc, 2, _lw->k_proj.buf, _lw->k_proj.off); \
                dory2_metal_enc_set_buf(enc, 3, _lw->q_proj.buf, _lw->q_proj.off); \
                dory2_metal_enc_set_buf(enc, 4, _lw->b_proj.buf, _lw->b_proj.off); \
                dory2_metal_enc_set_buf(enc, 5, _lw->a_proj.buf, _lw->a_proj.off); \
                dory2_metal_enc_set_buf(enc, 6, b->s_y_f16, 0); \
                dory2_metal_enc_set_buf(enc, 7, b->s_gdp_z, 0); \
                dory2_metal_enc_set_buf(enc, 8, b->s_gdp_v, 0); \
                dory2_metal_enc_set_buf(enc, 9, b->s_gdp_k, 0); \
                dory2_metal_enc_set_buf(enc, 10, b->s_gdp_q, 0); \
                dory2_metal_enc_set_buf(enc, 11, b->s_gdp_b, 0); \
                dory2_metal_enc_set_buf(enc, 12, b->s_gdp_a, 0); \
                dory2_metal_enc_set_bytes(enc, 13, &_p6, sizeof(_p6)); \
                dory2_metal_enc_dispatch(enc, dory2_d3(_tgs, 1u, 1u), dory2_d3(128u, 1u, 1u)); \
            } else if (_M == 1u && enc_fitq_proj4_m1(b, enc, lora_id, b->s_y_f16, H, \
                           &_lw->z_proj, b->s_gdp_z, 3072u, &_lw->v_proj, b->s_gdp_v, 9216u, \
                           &_lw->k_proj, b->s_gdp_k, 1536u, &_lw->q_proj, b->s_gdp_q,  512u)) { \
                enc_linear(b, enc, &_lw->b_proj, lora_id, b->s_y_f16, b->s_gdp_b, _M,  288u, H, false, false); \
                enc_linear(b, enc, &_lw->a_proj, lora_id, b->s_y_f16, b->s_gdp_a, _M,   96u, H, false, false); \
            } else if (_M > 1u && b->fitq_use_fused && b->p_fitq_fwht_out4 && \
                       _lw->z_proj.is_fitq && _lw->v_proj.is_fitq && _lw->k_proj.is_fitq && _lw->q_proj.is_fitq && \
                       !wview_has_lora(&_lw->z_proj, lora_id) && !wview_has_lora(&_lw->v_proj, lora_id) && !wview_has_lora(&_lw->k_proj, lora_id) && !wview_has_lora(&_lw->q_proj, lora_id) && \
                       _lw->z_proj.fitq_rot_out == 128u && _lw->v_proj.fitq_rot_out == 128u && \
                       _lw->k_proj.fitq_rot_out == 128u && _lw->q_proj.fitq_rot_out == 128u && \
                       _lw->z_proj.fitq_sout_buf && _lw->v_proj.fitq_sout_buf && \
                       _lw->k_proj.fitq_sout_buf && _lw->q_proj.fitq_sout_buf) { \
                enc_fitq_linear_ex(b, enc, &_lw->z_proj, lora_id, b->s_y_f16, 0u, b->s_gdp_z, _M, 3072u, H, false, false, true, NULL); \
                enc_fitq_linear_ex(b, enc, &_lw->v_proj, lora_id, b->s_y_f16, 0u, b->s_gdp_v, _M, 9216u, H, false, false, true, NULL); \
                enc_fitq_linear_ex(b, enc, &_lw->k_proj, lora_id, b->s_y_f16, 0u, b->s_gdp_k, _M, 1536u, H, false, false, true, NULL); \
                enc_fitq_linear_ex(b, enc, &_lw->q_proj, lora_id, b->s_y_f16, 0u, b->s_gdp_q, _M,  512u, H, false, false, true, NULL); \
                enc_fitq_fwht_out4(b, enc, _M, &_lw->z_proj, b->s_gdp_z, 3072u, &_lw->v_proj, b->s_gdp_v, 9216u, \
                                   &_lw->k_proj, b->s_gdp_k, 1536u, &_lw->q_proj, b->s_gdp_q,  512u); \
                enc_linear(b, enc, &_lw->b_proj, lora_id, b->s_y_f16, b->s_gdp_b, _M,  288u, H, false, false); \
                enc_linear(b, enc, &_lw->a_proj, lora_id, b->s_y_f16, b->s_gdp_a, _M,   96u, H, false, false); \
            } else { \
                enc_linear(b, enc, &_lw->z_proj, lora_id, b->s_y_f16, b->s_gdp_z, _M, 3072u, H, false, false); \
                enc_linear(b, enc, &_lw->v_proj, lora_id, b->s_y_f16, b->s_gdp_v, _M, 9216u, H, false, false); \
                enc_linear(b, enc, &_lw->k_proj, lora_id, b->s_y_f16, b->s_gdp_k, _M, 1536u, H, false, false); \
                enc_linear(b, enc, &_lw->q_proj, lora_id, b->s_y_f16, b->s_gdp_q, _M,  512u, H, false, false); \
                enc_linear(b, enc, &_lw->b_proj, lora_id, b->s_y_f16, b->s_gdp_b, _M,  288u, H, false, false); \
                enc_linear(b, enc, &_lw->a_proj, lora_id, b->s_y_f16, b->s_gdp_a, _M,   96u, H, false, false); \
            } \
            if (b->profile_ops) { (void)prof_switch(b, &cmd, &enc, &prof_cat, D2_PROF_GDP_REC, prof_ms); } \
            d2_sh_gdp_batch_args_t _gba = { seq_tok_len, _n_seqs, DORY2_CFG_GDP_CONV_DIM, 9216u, 1536u, 512u, \
                                            (uint32_t)_gs, gdp_nslots, 1u, \
                                            DORY2_CFG_GDP_NUM_VALUE_HEADS, DORY2_CFG_GDP_NUM_KEY_HEADS, \
                                            DORY2_CFG_GDP_NUM_HOUSEHOLDER, b->cfg.gdp_state_bf16 ? 1u : 0u, \
                                            DORY2_CFG_GDP_L2NORM_EPS, DORY2_CFG_GDP_QK_SCALE, \
                                            DORY2_CFG_GDP_SOFTPLUS_THRESHOLD, \
                                            snap_off, snap_count, DORY2_CFG_GDP_CONV_STATE_LEN, 0u }; \
            dory2_metal_enc_set_pipe(enc, b->p_gdp_conv_bat); \
            dory2_metal_enc_set_buf(enc, 0, b->s_gdp_v, 0); \
            dory2_metal_enc_set_buf(enc, 1, b->s_gdp_k, 0); \
            dory2_metal_enc_set_buf(enc, 2, b->s_gdp_q, 0); \
            dory2_metal_enc_set_buf(enc, 3, _lw->conv_w_f32, 0); \
            dory2_metal_enc_set_buf(enc, 4, conv_pool, 0); \
            dory2_metal_enc_set_buf(enc, 5, b->s_gdp_conv_out, 0); \
            dory2_metal_enc_set_buf(enc, 6, b->s_slot_ids, 0); \
            dory2_metal_enc_set_buf(enc, 7, b->all_ones_mask, 0); \
            dory2_metal_enc_set_bytes(enc, 8, &_gba, sizeof(_gba)); \
            dory2_metal_enc_set_buf(enc, 9, conv_snap_buf, 0); \
            dory2_metal_enc_dispatch(enc, dory2_d3((DORY2_CFG_GDP_CONV_DIM + 255u) / 256u, _n_seqs, 1u), dory2_d3(256u, 1u, 1u)); \
            if (b->prefer_gdp_wy && b->p_gdp_wy_prep && b->p_gdp_wy_scan && b->s_gdp_wy && \
                _n_seqs == 1u && seq_tok_len >= 64u && snap_count == 0u && !b->cfg.gdp_state_bf16) { \
                /* Chunked parallel M=3 WY/UT prefill (13.55 MiB SLC-resident workspace). \
                 * NOTE: update_state=1u on EVERY slab so S[32,64] carries across tok_off slabs! */ \
                for (uint32_t _toff = 0u; _toff < seq_tok_len; _toff += 128u) { \
                    uint32_t _stoks = (seq_tok_len - _toff > 128u) ? 128u : (seq_tok_len - _toff); \
                    d2_sh_gdp_wy_args_t _wa = { \
                        seq_tok_len, _toff, _stoks, DORY2_CFG_GDP_CONV_DIM, 9216u, 1536u, \
                        (uint32_t)_gs, gdp_nslots, slot_ids_in[0], 1u, \
                        DORY2_CFG_GDP_NUM_VALUE_HEADS, DORY2_CFG_GDP_NUM_KEY_HEADS, \
                        DORY2_CFG_GDP_NUM_HOUSEHOLDER, 0u, \
                        DORY2_CFG_GDP_L2NORM_EPS, DORY2_CFG_GDP_QK_SCALE, \
                        DORY2_CFG_GDP_SOFTPLUS_THRESHOLD, 0u \
                    }; \
                    dory2_metal_enc_set_pipe(enc, b->p_gdp_wy_prep); \
                    dory2_metal_enc_set_buf(enc, 0, b->s_gdp_conv_out, 0); \
                    dory2_metal_enc_set_buf(enc, 1, b->s_gdp_b, 0); \
                    dory2_metal_enc_set_buf(enc, 2, b->s_gdp_a, 0); \
                    dory2_metal_enc_set_buf(enc, 3, _lw->a_log_f32, 0); \
                    dory2_metal_enc_set_buf(enc, 4, _lw->dt_bias_f32, 0); \
                    dory2_metal_enc_set_buf(enc, 5, b->s_gdp_wy, 0); \
                    dory2_metal_enc_set_bytes(enc, 6, &_wa, sizeof(_wa)); \
                    dory2_metal_enc_dispatch(enc, dory2_d3(DORY2_CFG_GDP_NUM_VALUE_HEADS, (_stoks + 15u) / 16u, 1u), dory2_d3(128u, 1u, 1u)); \
                    dory2_metal_enc_set_pipe(enc, b->p_gdp_wy_scan); \
                    dory2_metal_enc_set_buf(enc, 0, b->s_gdp_conv_out, 0); \
                    dory2_metal_enc_set_buf(enc, 1, b->s_gdp_wy, 0); \
                    dory2_metal_enc_set_buf(enc, 2, ssm_pool, 0); \
                    dory2_metal_enc_set_buf(enc, 3, b->s_gdp_o, 0); \
                    dory2_metal_enc_set_bytes(enc, 4, &_wa, sizeof(_wa)); \
                    dory2_metal_enc_dispatch(enc, dory2_d3(DORY2_CFG_GDP_NUM_VALUE_HEADS, 1u, 1u), dory2_d3(128u, 1u, 1u)); \
                } \
            } else { \
                dory2_metal_pipe_t *_grp = (b->gdp_rec_mode == 2u && b->p_gdp_rec_bat_2r) ? b->p_gdp_rec_bat_2r \
                                         : ((b->gdp_rec_mode == 1u && b->p_gdp_rec_bat_1r) ? b->p_gdp_rec_bat_1r : b->p_gdp_rec_bat); \
                uint32_t _g_x = (_grp == b->p_gdp_rec_bat_2r) ? (DORY2_CFG_GDP_NUM_VALUE_HEADS * 2u) \
                              : ((_grp == b->p_gdp_rec_bat_1r) ? (DORY2_CFG_GDP_NUM_VALUE_HEADS * 4u) : DORY2_CFG_GDP_NUM_VALUE_HEADS); \
                uint32_t _tg_x = (_grp == b->p_gdp_rec_bat) ? 128u : 32u; \
                dory2_metal_enc_set_pipe(enc, _grp); \
                dory2_metal_enc_set_buf(enc, 0, b->s_gdp_conv_out, 0); \
                dory2_metal_enc_set_buf(enc, 1, b->s_gdp_b, 0); \
                dory2_metal_enc_set_buf(enc, 2, b->s_gdp_a, 0); \
                dory2_metal_enc_set_buf(enc, 3, _lw->a_log_f32, 0); \
                dory2_metal_enc_set_buf(enc, 4, _lw->dt_bias_f32, 0); \
                dory2_metal_enc_set_buf(enc, 5, ssm_pool, 0); \
                dory2_metal_enc_set_buf(enc, 6, b->s_gdp_o, 0); \
                dory2_metal_enc_set_buf(enc, 7, b->s_slot_ids, 0); \
                dory2_metal_enc_set_buf(enc, 8, b->all_ones_mask, 0); \
                dory2_metal_enc_set_bytes(enc, 9, &_gba, sizeof(_gba)); \
                dory2_metal_enc_set_buf(enc, 10, ssm_snap_buf, 0); \
                dory2_metal_enc_dispatch(enc, dory2_d3(_g_x, _n_seqs, 1u), dory2_d3(_tg_x, 1u, 1u)); \
            } \
            if (b->fitq_use_fused && b->p_fitq_gn_silu_fwht && \
                _lw->out_proj.is_fitq && _lw->out_proj.fitq_rot_in == 128u && \
                _lw->out_proj.fitq_sin_buf != NULL && !wview_has_lora(&_lw->out_proj, lora_id)) { \
                uint32_t _out_am = (_M == 1u) ? b->fitq_gemv_act_mode \
                                 : (fitq_will_use_nax(b, &_lw->out_proj, _M, H, H) ? b->fitq_gemm_act_mode : b->fitq_gemv_act_mode); \
                uint32_t _out_bs = fitq_eff_a8_bs(b, H); \
                if (_out_bs > 128u) _out_bs = 128u; \
                D2FitqNormFwhtArgs _gnfa = { _M, DORY2_CFG_GDP_VALUE_DIM, DORY2_CFG_GDP_GROUP_NORM_SIZE, _out_am, b->geom.rms_norm_eps, 1.0f, 0u, _out_bs }; \
                dory2_metal_enc_set_pipe(enc, b->p_fitq_gn_silu_fwht); \
                dory2_metal_enc_set_buf(enc, 0, b->s_gdp_o, 0); \
                dory2_metal_enc_set_buf(enc, 1, b->s_gdp_z, 0); \
                dory2_metal_enc_set_buf(enc, 2, _lw->gdp_norm_f32, 0); \
                dory2_metal_enc_set_buf(enc, 3, _lw->out_proj.fitq_sin_buf, _lw->out_proj.fitq_sin_off); \
                dory2_metal_enc_set_buf(enc, 4, b->s_fitq_x, 0); \
                dory2_metal_enc_set_buf(enc, 5, b->s_fitq_xscale, 0); \
                dory2_metal_enc_set_buf(enc, 6, b->s_fitq_xsuma, 0); \
                dory2_metal_enc_set_bytes(enc, 7, &_gnfa, sizeof(_gnfa)); \
                dory2_metal_enc_dispatch(enc, dory2_d3(_M, DORY2_CFG_GDP_VALUE_DIM / 384u, 1u), dory2_d3(96u, 1u, 1u)); \
                b->fitq_xc.valid = true; \
                b->fitq_xc.src_buf = b->s_gdp_o_f16; b->fitq_xc.src_off = 0u; \
                b->fitq_xc.sin_buf = _lw->out_proj.fitq_sin_buf; b->fitq_xc.sin_off = _lw->out_proj.fitq_sin_off; \
                b->fitq_xc.dst_buf = b->s_fitq_x; b->fitq_xc.dst_scale = b->s_fitq_xscale; b->fitq_xc.dst_suma = b->s_fitq_xsuma; \
                b->fitq_xc.M = _M; b->fitq_xc.K = H; b->fitq_xc.rot_in = 128u; \
                b->fitq_xc.act_mode = _out_am; b->fitq_xc.a8_bs = _out_bs; \
            } else { \
                d2_sh_gn_args_t _gna = { _M, DORY2_CFG_GDP_VALUE_DIM, DORY2_CFG_GDP_GROUP_NORM_SIZE, b->geom.rms_norm_eps }; \
                dory2_metal_enc_set_pipe(enc, b->p_gn_silu); \
                dory2_metal_enc_set_buf(enc, 0, b->s_gdp_o, 0); \
                dory2_metal_enc_set_buf(enc, 1, b->s_gdp_z, 0); \
                dory2_metal_enc_set_buf(enc, 2, _lw->gdp_norm_f32, 0); \
                dory2_metal_enc_set_buf(enc, 3, b->s_gdp_o_f16, 0); \
                dory2_metal_enc_set_bytes(enc, 4, &_gna, sizeof(_gna)); \
                dory2_metal_enc_dispatch(enc, dory2_d3(_M, DORY2_CFG_GDP_NUM_KEY_HEADS, 1u), dory2_d3(128u, 1u, 1u)); \
                b->fitq_xc.valid = false; \
            } \
            enc_linear(b, enc, &_lw->out_proj, lora_id, b->s_gdp_o_f16, b->s_y, _M, H, H, false, false); \
            b->fitq_xc.valid = false; \
        } \
        if (IS_COND) { \
            dory2_metal_pipe_t *_p_res_next = _use_idx ? b->p_res_rmsnorm_adaln_idx : b->p_res_rmsnorm_adaln; \
            if (b->prefer_fused_m1 && _p_res_next) { \
                _pending_cond_res = true; \
                _prev_cond_lw = _lw; \
                _prev_cond_hoff = _hoff; \
            } else { \
                d2_sh_norm_args_t _ga = { _M, H, 0.0f, 1.0f }; \
                dory2_metal_enc_set_pipe(enc, _use_idx ? b->p_gated_res_add_idx : b->p_gated_res_add); \
                dory2_metal_enc_set_buf(enc, 0, (RES_BUF), 0); \
                dory2_metal_enc_set_buf(enc, 1, b->s_y, 0); \
                dory2_metal_enc_set_buf(enc, 2, _lw->cond.gate, _use_idx ? 0u : _hoff); \
                dory2_metal_enc_set_bytes(enc, 3, &_ga, sizeof(_ga)); \
                if (_use_idx) dory2_metal_enc_set_buf(enc, 4, b->s_loop_row_ids, _row_off); \
                dory2_metal_enc_dispatch(enc, dory2_d3((H + 15u) / 16u, (_M + 15u) / 16u, 1u), dory2_d3(16u, 16u, 1u)); \
            } \
            b->fitq_xc.valid = false; \
        } else { \
            d2_sh_act_args_t _aa = { _M * H, 1.0f, 0u, 0u }; \
            dory2_metal_enc_set_pipe(enc, b->p_add_f32); \
            dory2_metal_enc_set_buf(enc, 0, (RES_BUF), 0); \
            dory2_metal_enc_set_buf(enc, 1, b->s_y, 0); \
            dory2_metal_enc_set_bytes(enc, 2, &_aa, sizeof(_aa)); \
            dory2_metal_enc_dispatch(enc, dory2_d3((_M * H + 255u) / 256u, 1u, 1u), dory2_d3(256u, 1u, 1u)); \
        } \
    } while (0)

    if (phase != D2_PHASE_CORE_CODA_FROM_H13) {
        for (uint32_t li = 0u; li < n_rec_start; ++li) RUN_LAYER(li, 0u, b->s_h_in, false, M, n_seqs, max_kvl, 0u, false, 0u);
        if (phase == D2_PHASE_PRELUDE_ONLY) {
            goto end_forward;
        }
        /* Native Zero-Copy Dynamic Turn-Level Router right at Prelude Layer 13 -> Core Layer 14 seam! */
        if (__builtin_expect(dyn_hook_opt != NULL && b->router != NULL, 0)) {
            dory2_metal_enc_end(enc);
            st = dory2_metal_cmd_commit(cmd, true);
            dory2_metal_cmd_release(cmd);
            if (st != DORY2_OK) {
                if (b->profile_ops) { b->prof_cmd_p = NULL; b->prof_enc_p = NULL; b->prof_cat_p = NULL; b->prof_ms_p = NULL; }
                return st;
            }
            double t_rt0 = dory2_now_ms();
            const float *h13_ptr = (const float *)dory2_metal_buf_ptr(b->s_h_in);
            st = dory2_router_score_ex(b->router, h13_ptr, M, &dyn_hook_opt->turn_meta, &dyn_hook_opt->score);
            if (st != DORY2_OK) return st;
            st = dory2_router_decide_ex(b->router, &dyn_hook_opt->score,
                                        dyn_hook_opt->prompt_len,
                                        dyn_hook_opt->is_compaction_turn,
                                        &dyn_hook_opt->turn_meta,
                                        dyn_hook_opt->allow_direct_k2,
                                        dyn_hook_opt->loop_draft_available,
                                        b->cfg.loops,
                                        &dyn_hook_opt->decision);
            if (st != DORY2_OK) return st;
            dyn_hook_opt->decision.router_ms = dory2_now_ms() - t_rt0;
            dyn_hook_opt->routed = true;
            loops = dyn_hook_opt->decision.k_turn;
            st = dory2_metal_cmd_begin(b->metal, &cmd);
            if (st != DORY2_OK) return st;
            st = dory2_metal_cmd_begin_compute(cmd, false, &enc);
            if (st != DORY2_OK) { dory2_metal_cmd_release(cmd); return st; }
        }
    }
    {
        d2_sh_gdp_ckpt_args_t ca = { M * H, 0u, 0u, 0u };
        dory2_metal_enc_set_pipe(enc, b->p_gdp_copy);
        dory2_metal_enc_set_buf(enc, 0, b->s_h_in, 0);
        dory2_metal_enc_set_buf(enc, 1, b->s_state, 0);
        dory2_metal_enc_set_bytes(enc, 2, &ca, sizeof(ca));
        dory2_metal_enc_dispatch(enc, dory2_d3((M * H + 255u) / 256u, 1u, 1u), dory2_d3(256u, 1u, 1u));
    }

    uint32_t loopcd_m = M;
    for (uint32_t t = 0u; t < loops; ++t) {
        if (b->profile_ops) (void)prof_switch(b, &cmd, &enc, &prof_cat, D2_PROF_LOOP_SEAM, prof_ms);
        uint32_t n_seqs_t = n_seqs;
        if (has_mixed_loops) {
            n_seqs_t = 0u;
            while (n_seqs_t < n_seqs && seq_loops_opt[n_seqs_t] > t) n_seqs_t++;
            if (n_seqs_t == 0u) break;
        }
        uint32_t M_t = n_seqs_t * seq_tok_len;
        if (t == 1u) loopcd_m = M_t;
        uint32_t max_kvl_t = max_kvl;
        if (n_seqs_t < n_seqs) {
            max_kvl_t = 0u;
            for (uint32_t idx = 0u; idx < M_t; ++idx) {
                if (kvl_in[idx] > max_kvl_t) max_kvl_t = kvl_in[idx];
            }
        }
        bool t_idx = has_mixed_loops && (seq_loops_opt[0] != seq_loops_opt[n_seqs_t - 1u]);
        uint32_t row = dory2_mac_loop_row_idx(has_mixed_loops ? seq_loops_opt[0] : loops, t);
        size_t soff = (size_t)row * H * 4u;
        size_t t_row_off = (size_t)t * row_stride * sizeof(uint32_t);
        d2_sh_seam_args_t sa = { M_t, H, (t > 0u) ? 1u : 0u, b->geom.rms_norm_eps };
        bool seam_idx = (t > 0u && t_idx);
        dory2_metal_enc_set_pipe(enc, seam_idx ? b->p_seam_idx : b->p_seam);
        dory2_metal_enc_set_buf(enc, 0, b->s_state, 0);
        dory2_metal_enc_set_buf(enc, 1, b->s_h_in, 0);
        dory2_metal_enc_set_buf(enc, 2, b->seam_entry_norm_f32, 0);
        dory2_metal_enc_set_buf(enc, 3, b->seam_entry_scale, seam_idx ? 0u : soff);
        dory2_metal_enc_set_buf(enc, 4, b->seam_entry_shift, seam_idx ? 0u : soff);
        dory2_metal_enc_set_buf(enc, 5, b->seam_input_mix, seam_idx ? 0u : soff);
        dory2_metal_enc_set_buf(enc, 6, b->s_loop_in, 0);
        dory2_metal_enc_set_buf(enc, 7, b->s_x, 0);
        dory2_metal_enc_set_bytes(enc, 8, &sa, sizeof(sa));
        if (seam_idx) dory2_metal_enc_set_buf(enc, 9, b->s_loop_row_ids, t_row_off);
        dory2_metal_enc_dispatch(enc, dory2_d3(M_t, 1u, 1u), dory2_d3(256u, 1u, 1u));

        for (uint32_t li = n_rec_start; li < n_rec_end; ++li) RUN_LAYER(li, t, b->s_x, true, M_t, n_seqs_t, max_kvl_t, row, t_idx, t_row_off);
        FLUSH_COND_RES(b->s_x, M_t, t_idx, t_row_off);

        if (b->profile_ops) (void)prof_switch(b, &cmd, &enc, &prof_cat, D2_PROF_LOOP_SEAM, prof_ms);
        d2_sh_act_args_t ca = { M_t * H, 1.0f, 0u, 0u };
        dory2_metal_enc_set_pipe(enc, b->p_cast_f16);
        dory2_metal_enc_set_buf(enc, 0, b->s_loop_in, 0);
        dory2_metal_enc_set_buf(enc, 1, b->s_y_f16, 0);
        dory2_metal_enc_set_bytes(enc, 2, &ca, sizeof(ca));
        dory2_metal_enc_dispatch(enc, dory2_d3((M_t * H + 255u) / 256u, 1u, 1u), dory2_d3(256u, 1u, 1u));
        b->fitq_xc.valid = false;
        enc_linear(b, enc, &b->state_proj, lora_id, b->s_y_f16, b->s_sp_out, M_t, H, H, false, false);
        d2_sh_norm_args_t ua = { M_t, H, 0.0f, 1.0f };
        dory2_metal_enc_set_pipe(enc, t_idx ? b->p_state_upd_bias_idx : b->p_state_upd_bias);
        dory2_metal_enc_set_buf(enc, 0, b->s_state, 0);
        dory2_metal_enc_set_buf(enc, 1, b->s_x, 0);
        dory2_metal_enc_set_buf(enc, 2, b->s_sp_out, 0);
        dory2_metal_enc_set_buf(enc, 3, b->state_proj_bias, 0);
        dory2_metal_enc_set_buf(enc, 4, b->state_base_alpha, 0);
        dory2_metal_enc_set_buf(enc, 5, b->seam_exit_gate, t_idx ? 0u : soff);
        dory2_metal_enc_set_buf(enc, 6, b->all_ones_mask, 0);
        dory2_metal_enc_set_bytes(enc, 7, &ua, sizeof(ua));
        if (t_idx) dory2_metal_enc_set_buf(enc, 8, b->s_loop_row_ids, t_row_off);
        dory2_metal_enc_dispatch(enc, dory2_d3((H + 15u) / 16u, (M_t + 15u) / 16u, 1u), dory2_d3(16u, 16u, 1u));
        if (b->cfg.loopcd_enabled && loops > 1u && t == 0u && b->s_loopcd_early) {
            d2_sh_gdp_ckpt_args_t lca = { M_t * H, 0u, 0u, 0u };
            dory2_metal_enc_set_pipe(enc, b->p_gdp_copy);
            dory2_metal_enc_set_buf(enc, 0, b->s_state, 0);
            dory2_metal_enc_set_buf(enc, 1, b->s_loopcd_early, 0);
            dory2_metal_enc_set_bytes(enc, 2, &lca, sizeof(lca));
            dory2_metal_enc_dispatch(enc, dory2_d3((M_t * H + 255u) / 256u, 1u, 1u), dory2_d3(256u, 1u, 1u));
        }
    }

    if (b->cfg.loopcd_enabled && loops > 1u && b->s_loopcd_early && loopcd_m > 0u) {
        dory2_metal_enc_end(enc);
        st = dory2_metal_cmd_commit(cmd, true);
        dory2_metal_cmd_release(cmd);
        if (st != DORY2_OK) return st;
        size_t nh = (size_t)loopcd_m * H;
        if (nh > b->loopcd_buf_cap) {
            float *e = (float *)realloc(b->loopcd_h_early, nh * 4u);
            float *f = (float *)realloc(b->loopcd_h_final, nh * 4u);
            if (!e || !f) { free(e); free(f); b->loopcd_h_early = b->loopcd_h_final = NULL; b->loopcd_buf_cap = 0u; return DORY2_ERR_NOMEM; }
            b->loopcd_h_early = e; b->loopcd_h_final = f; b->loopcd_buf_cap = nh;
        }
        (void)dory2_metal_buf_read(b->loopcd_h_early, b->s_loopcd_early, 0u, nh * 4u);
        (void)dory2_metal_buf_read(b->loopcd_h_final, b->s_state, 0u, nh * 4u);
        dory2_loopcd_cfg_t lc = { true, DORY2_LOOPCD_HIDDEN, b->cfg.loopcd_omega, 1u, loops };
        (void)dory2_loopcd_apply_f32(&lc, b->loopcd_h_early, b->loopcd_h_final, (uint32_t)nh, b->loopcd_h_final);
        (void)dory2_metal_buf_write(b->s_state, 0u, b->loopcd_h_final, nh * 4u);
        st = dory2_metal_cmd_begin(b->metal, &cmd);
        if (st != DORY2_OK) return st;
        st = dory2_metal_cmd_begin_compute(cmd, false, &enc);
        if (st != DORY2_OK) { dory2_metal_cmd_release(cmd); return st; }
    }

    {
        bool coda_idx = has_mixed_loops;
        uint32_t coda_row = dory2_mac_loop_row_idx(loops, loops);
        size_t coda_row_off = (size_t)loops * row_stride * sizeof(uint32_t);
        for (uint32_t li = n_rec_end; li < b->geom.n_layers; ++li) {
            RUN_LAYER(li, loops, b->s_state, true, M, n_seqs, max_kvl, coda_row, coda_idx, coda_row_off);
        }
        FLUSH_COND_RES(b->s_state, M, coda_idx, coda_row_off);
    }
    #undef RUN_LAYER
    #undef FLUSH_COND_RES

    if (b->profile_ops) (void)prof_switch(b, &cmd, &enc, &prof_cat, D2_PROF_LM_HEAD, prof_ms);
    if (!out_logits_opt && !out_argmax_opt) {
        goto end_forward;
    }
    b->fitq_xc.valid = false;
    if (last_per_seq) {
        for (uint32_t s = 0u; s < n_seqs; ++s) {
            size_t off_s = (size_t)((s + 1u) * seq_tok_len - 1u) * H * 4u;
            d2_sh_norm_args_t na = { 1u, H, b->geom.rms_norm_eps, 1.0f };
            dory2_metal_enc_set_pipe(enc, b->p_rmsnorm_f16);
            dory2_metal_enc_set_buf(enc, 0, b->s_state, off_s);
            dory2_metal_enc_set_buf(enc, 1, b->norm_f_f32, 0);
            dory2_metal_enc_set_buf(enc, 2, b->s_y_f16, (size_t)s * H * 2u);
            dory2_metal_enc_set_bytes(enc, 3, &na, sizeof(na));
            dory2_metal_enc_dispatch(enc, dory2_d3(1u, 1u, 1u), dory2_d3(256u, 1u, 1u));
        }
    } else if (b->fitq_use_fused && b->p_fitq_rmsnorm_fwht && b->lm_head.is_fitq &&
               b->lm_head.fitq_rot_in == 128u && b->lm_head.fitq_sin_buf != NULL &&
               !wview_has_lora(&b->lm_head, lora_id) && lm_rows <= b->lm_chunk_m) {
        size_t lm_src_off = need_all_logits ? 0u : (size_t)(M - 1u) * H * 4u;
        uint32_t lm_am = b->fitq_gemv_act_mode;
        if (out_argmax_opt && !out_logits_opt && !samp_cfgs_opt && b->lm_head.fitq_kind == DORY2_FITQ_KIND_PLAIN8) {
            if (lm_rows == 1u || (b->prefer_lm_m4 && lm_rows <= 4u)) lm_am = b->fitq_gemv_act_mode;
            else if (lm_rows >= 5u && b->p_fitq_nax_lm_plain8_m32_s1 && b->fitq_gemm_act_mode == 0u && (H & 63u) == 0u) lm_am = 0u;
            else lm_am = fitq_will_use_nax(b, &b->lm_head, lm_rows, V, H) ? b->fitq_gemm_act_mode : b->fitq_gemv_act_mode;
        } else {
            lm_am = fitq_will_use_nax(b, &b->lm_head, lm_rows, V, H) ? b->fitq_gemm_act_mode : b->fitq_gemv_act_mode;
        }
        uint32_t lm_bs = fitq_eff_a8_bs(b, H);
        if (lm_bs > 128u) lm_bs = 128u;
        D2FitqNormFwhtArgs nfa = { lm_rows, H, 0u, lm_am, b->geom.rms_norm_eps, 1.0f, 0u, lm_bs };
        dory2_metal_enc_set_pipe(enc, b->p_fitq_rmsnorm_fwht);
        dory2_metal_enc_set_buf(enc, 0, b->s_state, lm_src_off);
        dory2_metal_enc_set_buf(enc, 1, b->norm_f_f32, 0);
        dory2_metal_enc_set_buf(enc, 2, b->lm_head.fitq_sin_buf, b->lm_head.fitq_sin_off);
        dory2_metal_enc_set_buf(enc, 3, b->s_y_f16, 0);
        dory2_metal_enc_set_buf(enc, 4, b->s_fitq_x, 0);
        dory2_metal_enc_set_buf(enc, 5, b->s_fitq_xscale, 0);
        dory2_metal_enc_set_buf(enc, 6, b->s_fitq_xsuma, 0);
        dory2_metal_enc_set_bytes(enc, 7, &nfa, sizeof(nfa));
        dory2_metal_enc_dispatch(enc, dory2_d3(lm_rows, 1u, 1u), dory2_d3(256u, 1u, 1u));
        b->fitq_xc.valid = true;
        b->fitq_xc.src_buf = b->s_y_f16; b->fitq_xc.src_off = 0u;
        b->fitq_xc.sin_buf = b->lm_head.fitq_sin_buf; b->fitq_xc.sin_off = b->lm_head.fitq_sin_off;
        b->fitq_xc.dst_buf = b->s_fitq_x; b->fitq_xc.dst_scale = b->s_fitq_xscale; b->fitq_xc.dst_suma = b->s_fitq_xsuma;
        b->fitq_xc.M = lm_rows; b->fitq_xc.K = H; b->fitq_xc.rot_in = 128u;
        b->fitq_xc.act_mode = lm_am; b->fitq_xc.a8_bs = lm_bs;
    } else {
        size_t lm_src_off = need_all_logits ? 0u : (size_t)(M - 1u) * H * 4u;
        d2_sh_norm_args_t na = { lm_rows, H, b->geom.rms_norm_eps, 1.0f };
        dory2_metal_enc_set_pipe(enc, b->p_rmsnorm_f16);
        dory2_metal_enc_set_buf(enc, 0, b->s_state, lm_src_off);
        dory2_metal_enc_set_buf(enc, 1, b->norm_f_f32, 0);
        dory2_metal_enc_set_buf(enc, 2, b->s_y_f16, 0);
        dory2_metal_enc_set_bytes(enc, 3, &na, sizeof(na));
        dory2_metal_enc_dispatch(enc, dory2_d3(lm_rows, 1u, 1u), dory2_d3(256u, 1u, 1u));
    }
    if (out_argmax_opt && !out_logits_opt && !samp_cfgs_opt && lm_rows == 1u && !wview_has_lora(&b->lm_head, lora_id) &&
        b->lm_head.is_fitq && b->lm_head.fitq_kind == DORY2_FITQ_KIND_PLAIN8 && b->p_fitq_lm_plain8_s1) {
        uint32_t lm_am = b->fitq_gemv_act_mode;
        if (b->lm_head.fitq_rot_in <= 1u && lm_am == 2u) lm_am = 0u;
        uint32_t lm_bs = fitq_eff_a8_bs(b, H);
        size_t rx_off = 0u;
        dory2_metal_buf_t *rx_sc = NULL, *rx_sa = NULL;
        dory2_metal_buf_t *rx = enc_fitq_prepare_x(b, enc, &b->lm_head, b->s_y_f16, 0u, 1u, H, lm_am, lm_bs,
                                                   &rx_off, &rx_sc, &rx_sa);
        if (__builtin_expect(b->profile_ops && b->prof_enc_p, 0)) enc = *b->prof_enc_p;
        D2FitqGemvArgs fa = { 1u, V, H, (uint32_t)DORY2_FITQ_CODE_PLAIN8, 1.0f, 128.0f, lm_am, lm_bs, 0u, 0u, 256u, 0u };
        dory2_metal_enc_set_pipe(enc, b->p_fitq_lm_plain8_s1);
        dory2_metal_enc_set_buf(enc, 0, b->lm_head.buf, b->lm_head.off);
        dory2_metal_enc_set_buf(enc, 1, b->lm_head.fitq_srow_buf, b->lm_head.fitq_srow_off);
        dory2_metal_enc_set_buf(enc, 2, rx, rx_off);
        dory2_metal_enc_set_buf(enc, 3, rx_sc, 0);
        dory2_metal_enc_set_buf(enc, 4, rx_sa, 0);
        dory2_metal_enc_set_buf(enc, 5, b->s_lm_val, 0);
        dory2_metal_enc_set_buf(enc, 6, b->s_lm_idx, 0);
        dory2_metal_enc_set_bytes(enc, 7, &fa, sizeof(fa));
        dory2_metal_enc_dispatch(enc, dory2_d3(256u, 1u, 1u), dory2_d3(256u, 1u, 1u));
        d2_sh_argmax_args_t aa = { 1u, V, H, 0u, 256u, 1.0f, 0u, 0u };
        dory2_metal_enc_set_pipe(enc, b->p_lm_s2);
        dory2_metal_enc_set_buf(enc, 0, b->s_lm_val, 0);
        dory2_metal_enc_set_buf(enc, 1, b->s_lm_idx, 0);
        dory2_metal_enc_set_buf(enc, 2, b->s_lm_tok, 0);
        dory2_metal_enc_set_bytes(enc, 3, &aa, sizeof(aa));
        dory2_metal_enc_dispatch(enc, dory2_d3(1u, 1u, 1u), dory2_d3(256u, 1u, 1u));
    } else if (out_argmax_opt && !out_logits_opt && !samp_cfgs_opt && b->prefer_lm_m4 &&
               lm_rows >= 2u && lm_rows <= 4u && !wview_has_lora(&b->lm_head, lora_id) &&
               b->lm_head.is_fitq && b->lm_head.fitq_kind == DORY2_FITQ_KIND_PLAIN8 && b->p_fitq_lm_plain8_m4_s1) {
        uint32_t lm_am = b->fitq_gemv_act_mode;
        if (b->lm_head.fitq_rot_in <= 1u && lm_am == 2u) lm_am = 0u;
        uint32_t lm_bs = fitq_eff_a8_bs(b, H);
        size_t rx_off = 0u;
        dory2_metal_buf_t *rx_sc = NULL, *rx_sa = NULL;
        dory2_metal_buf_t *rx = enc_fitq_prepare_x(b, enc, &b->lm_head, b->s_y_f16, 0u, lm_rows, H, lm_am, lm_bs,
                                                   &rx_off, &rx_sc, &rx_sa);
        if (__builtin_expect(b->profile_ops && b->prof_enc_p, 0)) enc = *b->prof_enc_p;
        D2FitqGemvArgs fa = { lm_rows, V, H, (uint32_t)DORY2_FITQ_CODE_PLAIN8, 1.0f, 128.0f, lm_am, lm_bs, 0u, 0u, 256u, 0u };
        dory2_metal_enc_set_pipe(enc, b->p_fitq_lm_plain8_m4_s1);
        dory2_metal_enc_set_buf(enc, 0, b->lm_head.buf, b->lm_head.off);
        dory2_metal_enc_set_buf(enc, 1, b->lm_head.fitq_srow_buf, b->lm_head.fitq_srow_off);
        dory2_metal_enc_set_buf(enc, 2, rx, rx_off);
        dory2_metal_enc_set_buf(enc, 3, rx_sc, 0);
        dory2_metal_enc_set_buf(enc, 4, rx_sa, 0);
        dory2_metal_enc_set_buf(enc, 5, b->s_lm_val, 0);
        dory2_metal_enc_set_buf(enc, 6, b->s_lm_idx, 0);
        dory2_metal_enc_set_bytes(enc, 7, &fa, sizeof(fa));
        dory2_metal_enc_dispatch(enc, dory2_d3(256u, 1u, 1u), dory2_d3(256u, 1u, 1u));
        d2_sh_argmax_args_t aa = { lm_rows, V, H, 0u, 256u, 1.0f, 0u, 0u };
        dory2_metal_enc_set_pipe(enc, b->p_lm_s2);
        dory2_metal_enc_set_buf(enc, 0, b->s_lm_val, 0);
        dory2_metal_enc_set_buf(enc, 1, b->s_lm_idx, 0);
        dory2_metal_enc_set_buf(enc, 2, b->s_lm_tok, 0);
        dory2_metal_enc_set_bytes(enc, 3, &aa, sizeof(aa));
        dory2_metal_enc_dispatch(enc, dory2_d3(lm_rows, 1u, 1u), dory2_d3(256u, 1u, 1u));
    } else if (out_argmax_opt && !out_logits_opt && !samp_cfgs_opt &&
               lm_rows >= 5u && !wview_has_lora(&b->lm_head, lora_id) &&
               b->lm_head.is_fitq && b->lm_head.fitq_kind == DORY2_FITQ_KIND_PLAIN8 &&
               b->p_fitq_nax_lm_plain8_m32_s1 && b->fitq_gemm_act_mode == 0u && (H & 63u) == 0u) {
        uint32_t lm_bs = fitq_eff_a8_bs(b, H);
        for (uint32_t ro = 0u; ro < lm_rows; ro += b->lm_chunk_m) {
            uint32_t rn = (lm_rows - ro > b->lm_chunk_m) ? b->lm_chunk_m : (lm_rows - ro);
            size_t rx_off = 0u;
            dory2_metal_buf_t *rx_sc = NULL, *rx_sa = NULL;
            dory2_metal_buf_t *rx = enc_fitq_prepare_x(b, enc, &b->lm_head, b->s_y_f16, (size_t)ro * H * 2u,
                                                       rn, H, 0u, lm_bs, &rx_off, &rx_sc, &rx_sa);
            if (__builtin_expect(b->profile_ops && b->prof_enc_p, 0)) enc = *b->prof_enc_p;
            D2FitqGemvArgs fa = { rn, V, H, (uint32_t)DORY2_FITQ_CODE_PLAIN8, 1.0f, 128.0f, 0u, lm_bs, 0u, 0u, 256u, 0u };
            dory2_metal_enc_set_pipe(enc, b->p_fitq_nax_lm_plain8_m32_s1);
            dory2_metal_enc_set_buf(enc, 0, b->lm_head.buf, b->lm_head.off);
            dory2_metal_enc_set_buf(enc, 1, b->lm_head.fitq_srow_buf, b->lm_head.fitq_srow_off);
            dory2_metal_enc_set_buf(enc, 2, rx, rx_off);
            dory2_metal_enc_set_buf(enc, 3, rx_sc, 0);
            dory2_metal_enc_set_buf(enc, 4, rx_sa, 0);
            dory2_metal_enc_set_buf(enc, 5, b->s_lm_val, 0);
            dory2_metal_enc_set_buf(enc, 6, b->s_lm_idx, 0);
            dory2_metal_enc_set_bytes(enc, 7, &fa, sizeof(fa));
            dory2_metal_enc_set_tg_mem(enc, 0, 16384u);
            dory2_metal_enc_dispatch(enc, dory2_d3(256u, (rn + 31u) / 32u, 1u), dory2_d3(128u, 1u, 1u));
            d2_sh_argmax_args_t aa = { rn, V, H, 0u, 256u, 1.0f, 0u, 0u };
            dory2_metal_enc_set_pipe(enc, b->p_lm_s2);
            dory2_metal_enc_set_buf(enc, 0, b->s_lm_val, 0);
            dory2_metal_enc_set_buf(enc, 1, b->s_lm_idx, 0);
            dory2_metal_enc_set_buf(enc, 2, b->s_lm_tok, (size_t)ro * sizeof(dory2_token_t));
            dory2_metal_enc_set_bytes(enc, 3, &aa, sizeof(aa));
            dory2_metal_enc_dispatch(enc, dory2_d3(rn, 1u, 1u), dory2_d3(256u, 1u, 1u));
        }
    } else if (out_argmax_opt && !out_logits_opt && !samp_cfgs_opt && lm_rows == 1u && !wview_has_lora(&b->lm_head, lora_id) && !b->lm_head.is_fitq) {
        bool lm_has_sc = (b->lm_head.dtype == DORY2_TYPE_NVFP4 || b->lm_head.dtype == DORY2_TYPE_MXFP8);
        d2_sh_argmax_args_t aa = { 1u, V, H, (uint32_t)b->lm_head.dtype, 256u, b->lm_head.ws2, 0u, 0u };
        dory2_metal_pipe_t *_plm = (b->lm_head.dtype == DORY2_TYPE_Q4_0)  ? b->p_lm_q4_s1
                                 : ((b->lm_head.dtype == DORY2_TYPE_Q8_0) ? b->p_lm_q8_s1
                                 : ((b->lm_head.dtype == DORY2_TYPE_BF16) ? b->p_lm_bf16_s1
                                 : ((b->lm_head.dtype == DORY2_TYPE_Q4_K && b->p_lm_q4k_s1) ? b->p_lm_q4k_s1
                                 : ((b->lm_head.dtype == DORY2_TYPE_Q6_K && b->p_lm_q6k_s1) ? b->p_lm_q6k_s1
                                 : ((b->lm_head.dtype == DORY2_TYPE_NVFP4 && b->p_lm_nvfp4_s1) ? b->p_lm_nvfp4_s1
                                 : ((b->lm_head.dtype == DORY2_TYPE_MXFP8 && b->p_lm_mxfp8_s1) ? b->p_lm_mxfp8_s1
                                 : (lm_has_sc ? NULL : b->p_lm_s1)))))));
        if (_plm) {
            dory2_metal_enc_set_pipe(enc, _plm);
            dory2_metal_enc_set_buf(enc, 0, b->lm_head.buf, b->lm_head.off);
            dory2_metal_enc_set_buf(enc, 1, b->s_y_f16, 0);
            dory2_metal_enc_set_buf(enc, 2, b->s_lm_val, 0);
            dory2_metal_enc_set_buf(enc, 3, b->s_lm_idx, 0);
            dory2_metal_enc_set_bytes(enc, 4, &aa, sizeof(aa));
            if (lm_has_sc && b->lm_head.scale_buf) {
                dory2_metal_enc_set_buf(enc, 5, b->lm_head.scale_buf, b->lm_head.scale_off);
            }
            dory2_metal_enc_dispatch(enc, dory2_d3(256u, 1u, 1u), dory2_d3(256u, 1u, 1u));
            dory2_metal_enc_set_pipe(enc, b->p_lm_s2);
            dory2_metal_enc_set_buf(enc, 0, b->s_lm_val, 0);
            dory2_metal_enc_set_buf(enc, 1, b->s_lm_idx, 0);
            dory2_metal_enc_set_buf(enc, 2, b->s_lm_tok, 0);
            dory2_metal_enc_set_bytes(enc, 3, &aa, sizeof(aa));
            dory2_metal_enc_dispatch(enc, dory2_d3(1u, 1u, 1u), dory2_d3(256u, 1u, 1u));
        } else {
            enc_linear(b, enc, &b->lm_head, lora_id, b->s_y_f16, b->s_logits, lm_rows, V, H, false, false);
            dory2_metal_enc_set_pipe(enc, b->p_logits_argmax);
            dory2_metal_enc_set_buf(enc, 0, b->s_logits, 0);
            dory2_metal_enc_set_buf(enc, 1, b->s_lm_tok, 0);
            dory2_metal_enc_set_bytes(enc, 2, &aa, sizeof(aa));
            dory2_metal_enc_dispatch(enc, dory2_d3(lm_rows, 1u, 1u), dory2_d3(256u, 1u, 1u));
        }
    } else if (out_argmax_opt && !out_logits_opt && !samp_cfgs_opt && b->prefer_lm_m4 && lm_rows >= 2u && lm_rows <= 4u && !wview_has_lora(&b->lm_head, lora_id) && !b->lm_head.is_fitq) {
        bool lm_has_sc = (b->lm_head.dtype == DORY2_TYPE_NVFP4 || b->lm_head.dtype == DORY2_TYPE_MXFP8);
        d2_sh_argmax_args_t aa = { lm_rows, V, H, (uint32_t)b->lm_head.dtype, 256u, b->lm_head.ws2, 0u, 0u };
        dory2_metal_pipe_t *_plm4 = (b->lm_head.dtype == DORY2_TYPE_Q4_0)  ? b->p_lm_q4_m4_s1
                                  : ((b->lm_head.dtype == DORY2_TYPE_Q8_0) ? b->p_lm_q8_m4_s1
                                  : ((b->lm_head.dtype == DORY2_TYPE_BF16) ? b->p_lm_bf16_m4_s1
                                  : ((b->lm_head.dtype == DORY2_TYPE_Q4_K) ? b->p_lm_q4k_m4_s1
                                  : ((b->lm_head.dtype == DORY2_TYPE_Q6_K) ? b->p_lm_q6k_m4_s1
                                  : ((b->lm_head.dtype == DORY2_TYPE_NVFP4) ? b->p_lm_nvfp4_m4_s1
                                  : ((b->lm_head.dtype == DORY2_TYPE_MXFP8) ? b->p_lm_mxfp8_m4_s1 : NULL))))));
        if (_plm4) {
            dory2_metal_enc_set_pipe(enc, _plm4);
            dory2_metal_enc_set_buf(enc, 0, b->lm_head.buf, b->lm_head.off);
            dory2_metal_enc_set_buf(enc, 1, b->s_y_f16, 0);
            dory2_metal_enc_set_buf(enc, 2, b->s_lm_val, 0);
            dory2_metal_enc_set_buf(enc, 3, b->s_lm_idx, 0);
            dory2_metal_enc_set_bytes(enc, 4, &aa, sizeof(aa));
            if (lm_has_sc && b->lm_head.scale_buf) {
                dory2_metal_enc_set_buf(enc, 5, b->lm_head.scale_buf, b->lm_head.scale_off);
            }
            dory2_metal_enc_dispatch(enc, dory2_d3(256u, 1u, 1u), dory2_d3(256u, 1u, 1u));
            dory2_metal_enc_set_pipe(enc, b->p_lm_s2);
            dory2_metal_enc_set_buf(enc, 0, b->s_lm_val, 0);
            dory2_metal_enc_set_buf(enc, 1, b->s_lm_idx, 0);
            dory2_metal_enc_set_buf(enc, 2, b->s_lm_tok, 0);
            dory2_metal_enc_set_bytes(enc, 3, &aa, sizeof(aa));
            dory2_metal_enc_dispatch(enc, dory2_d3(lm_rows, 1u, 1u), dory2_d3(256u, 1u, 1u));
        } else {
            enc_linear(b, enc, &b->lm_head, lora_id, b->s_y_f16, b->s_logits, lm_rows, V, H, false, false);
            dory2_metal_enc_set_pipe(enc, b->p_logits_argmax);
            dory2_metal_enc_set_buf(enc, 0, b->s_logits, 0);
            dory2_metal_enc_set_buf(enc, 1, b->s_lm_tok, 0);
            dory2_metal_enc_set_bytes(enc, 2, &aa, sizeof(aa));
            dory2_metal_enc_dispatch(enc, dory2_d3(lm_rows, 1u, 1u), dory2_d3(256u, 1u, 1u));
        }
    } else if (out_argmax_opt && !out_logits_opt && samp_cfgs_opt && b->p_sample_batch) {
        (void)dory2_metal_buf_write(b->s_samp_cfg, 0u, samp_cfgs_opt, (size_t)lm_rows * sizeof(d2_sh_sample_cfg_t));
        for (uint32_t ro = 0u; ro < lm_rows; ro += b->lm_chunk_m) {
            uint32_t rn = (lm_rows - ro > b->lm_chunk_m) ? b->lm_chunk_m : (lm_rows - ro);
            enc_linear_off(b, enc, &b->lm_head, lora_id, b->s_y_f16, (size_t)ro * H * 2u, b->s_logits, rn, V, H, false, false);
            d2_sh_sample_args_t sa = { rn, V, 0u, 0u };
            dory2_metal_enc_set_pipe(enc, b->p_sample_batch);
            dory2_metal_enc_set_buf(enc, 0, b->s_logits, 0);
            dory2_metal_enc_set_buf(enc, 1, b->s_samp_cfg, (size_t)ro * sizeof(d2_sh_sample_cfg_t));
            dory2_metal_enc_set_buf(enc, 2, b->s_lm_tok, (size_t)ro * sizeof(dory2_token_t));
            dory2_metal_enc_set_buf(enc, 3, b->s_samp_prob, (size_t)ro * sizeof(float));
            dory2_metal_enc_set_bytes(enc, 4, &sa, sizeof(sa));
            dory2_metal_enc_dispatch(enc, dory2_d3(rn, 1u, 1u), dory2_d3(256u, 1u, 1u));
        }
    } else if (out_argmax_opt && !out_logits_opt) {
        for (uint32_t ro = 0u; ro < lm_rows; ro += b->lm_chunk_m) {
            uint32_t rn = (lm_rows - ro > b->lm_chunk_m) ? b->lm_chunk_m : (lm_rows - ro);
            enc_linear_off(b, enc, &b->lm_head, lora_id, b->s_y_f16, (size_t)ro * H * 2u, b->s_logits, rn, V, H, false, false);
            d2_sh_argmax_args_t aa = { rn, V, H, (uint32_t)b->lm_head.dtype, 256u, b->lm_head.ws2, 0u, 0u };
            dory2_metal_enc_set_pipe(enc, b->p_logits_argmax);
            dory2_metal_enc_set_buf(enc, 0, b->s_logits, 0);
            dory2_metal_enc_set_buf(enc, 1, b->s_lm_tok, (size_t)ro * sizeof(dory2_token_t));
            dory2_metal_enc_set_bytes(enc, 2, &aa, sizeof(aa));
            dory2_metal_enc_dispatch(enc, dory2_d3(rn, 1u, 1u), dory2_d3(256u, 1u, 1u));
        }
    } else {
        if (lm_rows > b->lm_chunk_m) {
            b->prof_cmd_p = NULL; b->prof_enc_p = NULL; b->prof_cat_p = NULL; b->prof_ms_p = NULL;
            dory2_metal_enc_end(enc);
            dory2_metal_cmd_release(cmd);
            return DORY2_ERR_CAPACITY;
        }
        enc_linear(b, enc, &b->lm_head, lora_id, b->s_y_f16, b->s_logits, lm_rows, V, H, false, false);
    }

end_forward:
    if (b->profile_ops) {
        b->prof_cmd_p = NULL; b->prof_enc_p = NULL; b->prof_cat_p = NULL; b->prof_ms_p = NULL;
    }
    dory2_metal_enc_end(enc);
    st = dory2_metal_cmd_commit(cmd, true);
    double gpu_ms = dory2_metal_cmd_gpu_time_ms(cmd);
    if (b->profile_ops && gpu_ms > 0.0) {
        prof_ms[prof_cat] += gpu_ms;
        double sum_g = 0.0;
        for (int ci = 0; ci < D2_PROF_N; ++ci) sum_g += prof_ms[ci];
        double wall_ms = dory2_now_ms() - prof_wall0;
        gpu_ms = sum_g;
        if (b->ff) {
            fprintf(stderr,
                "[dory2_prof] M=%u B=%u K=%u kvl=%u wall=%.3fms gpu=%.3fms host=%.3fms | "
                "embed=%.2f norm=%.2f gdp_p=%.2f gdp_r=%.2f fa=%.2f mlp_u=%.2f mlp_d=%.2f loop=%.2f lm=%.2f | "
                "fwht_in=%.2f fitq_mm=%.2f fwht_out=%.2f fwht_hits=%u/%u\n",
                M, n_seqs, loops, max_kvl, wall_ms, sum_g, wall_ms - sum_g,
                prof_ms[D2_PROF_EMBED], prof_ms[D2_PROF_NORM], prof_ms[D2_PROF_GDP_PROJ],
                prof_ms[D2_PROF_GDP_REC], prof_ms[D2_PROF_FA_KV], prof_ms[D2_PROF_MLP_UP],
                prof_ms[D2_PROF_MLP_DOWN], prof_ms[D2_PROF_LOOP_SEAM], prof_ms[D2_PROF_LM_HEAD],
                prof_ms[D2_PROF_FITQ_FWHT_IN], prof_ms[D2_PROF_FITQ_MM], prof_ms[D2_PROF_FITQ_FWHT_OUT],
                b->prof_fwht_hits, b->prof_fwht_calls);
        } else {
            fprintf(stderr,
                "[dory2_prof] M=%u B=%u K=%u kvl=%u wall=%.3fms gpu=%.3fms host=%.3fms | "
                "embed=%.2f norm=%.2f gdp_p=%.2f gdp_r=%.2f fa=%.2f mlp_u=%.2f mlp_d=%.2f loop=%.2f lm=%.2f\n",
                M, n_seqs, loops, max_kvl, wall_ms, sum_g, wall_ms - sum_g,
                prof_ms[D2_PROF_EMBED], prof_ms[D2_PROF_NORM], prof_ms[D2_PROF_GDP_PROJ],
                prof_ms[D2_PROF_GDP_REC], prof_ms[D2_PROF_FA_KV], prof_ms[D2_PROF_MLP_UP],
                prof_ms[D2_PROF_MLP_DOWN], prof_ms[D2_PROF_LOOP_SEAM], prof_ms[D2_PROF_LM_HEAD]);
        }
    }
    if (out_gpu_ms) *out_gpu_ms = gpu_ms;
    dory2_metal_cmd_release(cmd);
    if (st != DORY2_OK) return st;

    /* Honest G5 GPU telemetry */
    if (gpu_ms > 0.0) {
        double flops = 0.0;
        uint64_t rw = b->weight_bytes;
        if (seq_loops_opt != NULL) {
            for (uint32_t s = 0u; s < n_seqs; ++s) {
                flops += 2.0 * active_params_for_loops(seq_loops_opt[s]) * (double)seq_tok_len;
                rw += (uint64_t)seq_tok_len * dory2_kv_bytes_per_token(&b->geom, seq_loops_opt[s], b->cfg.kv_mode, b->cfg.kv_quant);
            }
        } else {
            flops = 2.0 * active_params_for_loops(loops) * (double)M;
            rw += (uint64_t)M * dory2_kv_bytes_per_token(&b->geom, loops, b->cfg.kv_mode, b->cfg.kv_quant);
        }
        dory2_metrics_record_gpu_step(b->metrics, gpu_ms * 1e-3, rw, flops);
    }

    if (out_argmax_opt && !out_logits_opt) {
        st = dory2_metal_buf_read(out_argmax_opt, b->s_lm_tok, 0u, (size_t)lm_rows * sizeof(dory2_token_t));
        if (st == DORY2_OK && out_probs_opt && samp_cfgs_opt) {
            st = dory2_metal_buf_read(out_probs_opt, b->s_samp_prob, 0u, (size_t)lm_rows * sizeof(float));
        }
    } else if (out_logits_opt) {
        st = dory2_metal_buf_read(out_logits_opt, b->s_logits, 0u, (size_t)lm_rows * V * sizeof(float));
        if (st == DORY2_OK && b->cfg.canary_check) {
            size_t n_out = (size_t)lm_rows * V, unwritten = 0u, nonfinite = 0u;
            for (size_t i = 0u; i < n_out; ++i) {
                if (out_logits_opt[i] == -999.0f) unwritten++;
                if (!isfinite(out_logits_opt[i])) nonfinite++;
            }
            if (unwritten > 0u || nonfinite > 0u) {
                fprintf(stderr, "[dory2_mac] CANARY FAIL: unwritten=%zu nonfinite=%zu\n", unwritten, nonfinite);
                return DORY2_ERR_BACKEND;
            }
        }
    }
    return st;
}

static dory2_status_t run_forward_exec_ex(dory2_mac_backend_t *b, const dory2_token_t *toks,
                                          const int32_t *pos_in, const uint32_t *slot_ids_in,
                                          const uint32_t *kvl_in, uint32_t n_seqs, uint32_t seq_tok_len,
                                          uint32_t loops, int32_t lora_id, bool is_draft_cache, bool need_all_logits,
                                          uint32_t snap_off, uint32_t snap_count,
                                          float *out_logits_opt, dory2_token_t *out_argmax_opt,
                                          const d2_sh_sample_cfg_t *samp_cfgs_opt, float *out_probs_opt,
                                          double *out_gpu_ms,
                                          d2_fwd_phase_t phase, const float *h13_override_opt,
                                          d2_dyn_route_hook_t *dyn_hook_opt) {
    return run_forward_exec_core(b, toks, pos_in, slot_ids_in, kvl_in, NULL, n_seqs, seq_tok_len,
                                 loops, lora_id, is_draft_cache, need_all_logits, snap_off, snap_count,
                                 out_logits_opt, out_argmax_opt, samp_cfgs_opt, out_probs_opt,
                                 out_gpu_ms, phase, h13_override_opt, dyn_hook_opt);
}

static dory2_status_t run_forward_exec_mixed(dory2_mac_backend_t *b, const dory2_token_t *toks,
                                             const int32_t *pos_in, const uint32_t *slot_ids_in,
                                             const uint32_t *kvl_in, const uint32_t *seq_loops_desc,
                                             uint32_t n_seqs, uint32_t seq_tok_len,
                                             int32_t lora_id, bool is_draft_cache, bool need_all_logits,
                                             uint32_t snap_off, uint32_t snap_count,
                                             float *out_logits_opt, dory2_token_t *out_argmax_opt,
                                             const d2_sh_sample_cfg_t *samp_cfgs_opt, float *out_probs_opt,
                                             double *out_gpu_ms) {
    uint32_t max_l = (seq_loops_desc && n_seqs > 0u) ? seq_loops_desc[0] : b->cfg.loops;
    return run_forward_exec_core(b, toks, pos_in, slot_ids_in, kvl_in, seq_loops_desc, n_seqs, seq_tok_len,
                                 max_l, lora_id, is_draft_cache, need_all_logits, snap_off, snap_count,
                                 out_logits_opt, out_argmax_opt, samp_cfgs_opt, out_probs_opt,
                                 out_gpu_ms, D2_PHASE_FULL, NULL, NULL);
}

static dory2_status_t run_forward_exec(dory2_mac_backend_t *b, const dory2_token_t *toks,
                                       const int32_t *pos_in, const uint32_t *slot_ids_in,
                                       const uint32_t *kvl_in, uint32_t n_seqs, uint32_t seq_tok_len,
                                       uint32_t loops, int32_t lora_id, bool is_draft_cache, bool need_all_logits,
                                       uint32_t snap_off, uint32_t snap_count,
                                       float *out_logits_opt, dory2_token_t *out_argmax_opt,
                                       const d2_sh_sample_cfg_t *samp_cfgs_opt, float *out_probs_opt,
                                       double *out_gpu_ms) {
    return run_forward_exec_core(b, toks, pos_in, slot_ids_in, kvl_in, NULL, n_seqs, seq_tok_len,
                                 loops, lora_id, is_draft_cache, need_all_logits, snap_off, snap_count,
                                 out_logits_opt, out_argmax_opt, samp_cfgs_opt, out_probs_opt,
                                 out_gpu_ms, D2_PHASE_FULL, NULL, NULL);
}

static dory2_status_t run_forward_chunk_snap(dory2_mac_backend_t *b, const dory2_token_t *toks,
                                             uint32_t M, int32_t pos0, uint32_t loops, int32_t lora_id,
                                             bool is_draft_cache, bool need_all_logits,
                                             uint32_t snap_off, uint32_t snap_count,
                                             float *out_logits_opt, dory2_token_t *out_argmax_opt,
                                             double *out_gpu_ms) {
    uint32_t sid = 0u;
    for (uint32_t i = 0u; i < M; ++i) {
        b->host_pos_arr[i] = pos0 + (int32_t)i;
        b->host_kvl_arr[i] = (uint32_t)(pos0 + (int32_t)M);
    }
    return run_forward_exec(b, toks, b->host_pos_arr, &sid, b->host_kvl_arr, 1u, M, loops, lora_id,
                            is_draft_cache, need_all_logits, snap_off, snap_count,
                            out_logits_opt, out_argmax_opt, NULL, NULL, out_gpu_ms);
}

static dory2_status_t run_forward_chunk(dory2_mac_backend_t *b, const dory2_token_t *toks,
                                        uint32_t M, int32_t pos0, uint32_t loops, int32_t lora_id,
                                        bool is_draft_cache, bool need_all_logits,
                                        float *out_logits_opt, dory2_token_t *out_argmax_opt,
                                        double *out_gpu_ms) {
    return run_forward_chunk_snap(b, toks, M, pos0, loops, lora_id, is_draft_cache, need_all_logits,
                                  0u, 0u, out_logits_opt, out_argmax_opt, out_gpu_ms);
}

static void reset_gdp_slot(dory2_mac_backend_t *b, uint32_t slot_id) {
    if (!b || b->offloaded) return;
    size_t ssm_sz  = (size_t)b->gdp_n_slots * gdp_ssm_layer_bytes(b);
    size_t conv_sz = (size_t)b->gdp_n_slots * gdp_conv_layer_bytes();
    if (b->gdp_ssm)  memset((uint8_t *)dory2_metal_buf_ptr(b->gdp_ssm)  + (size_t)slot_id * ssm_sz,  0, ssm_sz);
    if (b->gdp_conv) memset((uint8_t *)dory2_metal_buf_ptr(b->gdp_conv) + (size_t)slot_id * conv_sz, 0, conv_sz);
}

/* Deep-Anchor State Transfer for Post-</think> SDL De-Escalation (caller holds b->mu, GPU idle):
 *   - target_loops == 2 (hybrid_k2 / Mode C Deep-Anchor K=2): copies Pass 3 -> Pass 1 on Core
 *     GDP (ssm + conv) and Attention KV slots so (0, 3) -> (0, 1) preserves the Pass-3 anchor.
 *   - target_loops == 1 (hybrid_k1 / Mode B a=4 + 3-tok grace): copies Pass 3 -> Pass 0 on Core
 *     GDP (ssm + conv) and Attention KV slots so slot 0 preserves the Pass-3 anchor.
 *   - In DORY2_KV_LAST_LOOP, Attention KV has a single recurrent slot that already holds Pass 3. */
static void sdl_transfer_deep_anchor(dory2_mac_backend_t *b, uint32_t slot_id, int32_t lora_id, uint32_t target_loops) {
    if (!b || b->offloaded || b->cfg.loops < 4u) return;
    if (target_loops != 1u && target_loops != 2u) return;
    const uint32_t src_loop = 3u;
    const uint32_t dst_loop = (target_loops == 2u) ? 1u : 0u;

    /* 1. Core GDP SSM + conv state transfer (always per-loop across all KV modes) */
    const uint32_t g_in  = b->geom.n_linear_input;
    const uint32_t g_rec = b->geom.n_linear_recurrent;
    if (g_rec > 0u && g_in + (src_loop + 1u) * g_rec <= b->gdp_n_slots) {
        const size_t ssm_lb   = gdp_ssm_layer_bytes(b);
        const size_t conv_lb  = gdp_conv_layer_bytes();
        const size_t ssm_slot = (size_t)slot_id * b->gdp_n_slots * ssm_lb;
        const size_t cv_slot  = (size_t)slot_id * b->gdp_n_slots * conv_lb;
        const size_t src_g    = (size_t)(g_in + src_loop * g_rec);
        const size_t dst_g    = (size_t)(g_in + dst_loop * g_rec);
        if (b->gdp_ssm) {
            uint8_t *base = (uint8_t *)dory2_metal_buf_ptr(b->gdp_ssm) + ssm_slot;
            memcpy(base + dst_g * ssm_lb, base + src_g * ssm_lb, (size_t)g_rec * ssm_lb);
        }
        if (b->gdp_conv) {
            uint8_t *base = (uint8_t *)dory2_metal_buf_ptr(b->gdp_conv) + cv_slot;
            memcpy(base + dst_g * conv_lb, base + src_g * conv_lb, (size_t)g_rec * conv_lb);
        }
    }

    /* 2. Attention KV transfer (LAST_LOOP already holds Pass 3 in its single recurrent slot!) */
    const uint32_t a_in  = b->geom.n_full_input;
    const uint32_t a_rec = b->geom.n_full_recurrent;
    if (b->cfg.kv_mode == DORY2_KV_PER_LOOP && a_rec > 0u && a_in + (src_loop + 1u) * a_rec <= b->kv_n_slots) {
        const uint32_t bt = b->cfg.block_tokens;
        const uint32_t nk = b->geom.n_kv_heads;
        const size_t d_bph = (b->cfg.kv_quant == DORY2_KV_FP16) ? 256u
                           : ((b->cfg.kv_quant == DORY2_KV_Q8_0) ? 128u : 64u);
        const size_t s_bph = (b->cfg.kv_quant == DORY2_KV_FP16) ? 0u : 8u;
        const size_t slot_heads = (size_t)bt * nk;
        const size_t blk_heads  = (size_t)b->kv_n_slots * slot_heads;
        const size_t src_kv = (size_t)(a_in + src_loop * a_rec);
        const size_t dst_kv = (size_t)(a_in + dst_loop * a_rec);
        uint8_t *kd = b->k_data ? (uint8_t *)dory2_metal_buf_ptr(b->k_data) : NULL;
        uint8_t *vd = b->v_data ? (uint8_t *)dory2_metal_buf_ptr(b->v_data) : NULL;
        uint8_t *ks = (s_bph && b->k_scales) ? (uint8_t *)dory2_metal_buf_ptr(b->k_scales) : NULL;
        uint8_t *vs = (s_bph && b->v_scales) ? (uint8_t *)dory2_metal_buf_ptr(b->v_scales) : NULL;

        uint32_t n_blks = 0u;
        const uint32_t *blks = dory2_kv_pool_slot_blocks(b->kv_pool, slot_id, &n_blks);
        if (blks && kd && vd) {
            for (uint32_t bi = 0u; bi < n_blks; ++bi) {
                uint32_t pblk = blks[bi];
                if (dory2_kv_pool_block_refcount(b->kv_pool, pblk) > 1u) {
                    uint32_t sb = 0u, db = 0u;
                    if (dory2_kv_pool_cow_ensure_unique(b->kv_pool, slot_id, (dory2_pos_t)(bi * bt), 1u, &sb, &db) == DORY2_OK &&
                        sb != db) {
                        memcpy(kd + (size_t)db * blk_heads * d_bph, kd + (size_t)sb * blk_heads * d_bph, blk_heads * d_bph);
                        memcpy(vd + (size_t)db * blk_heads * d_bph, vd + (size_t)sb * blk_heads * d_bph, blk_heads * d_bph);
                        if (ks && vs) {
                            memcpy(ks + (size_t)db * blk_heads * s_bph, ks + (size_t)sb * blk_heads * s_bph, blk_heads * s_bph);
                            memcpy(vs + (size_t)db * blk_heads * s_bph, vs + (size_t)sb * blk_heads * s_bph, blk_heads * s_bph);
                        }
                    }
                    blks = dory2_kv_pool_slot_blocks(b->kv_pool, slot_id, &n_blks);
                    if (!blks || bi >= n_blks) break;
                    pblk = blks[bi];
                }
                const size_t base_h = (size_t)pblk * blk_heads;
                const size_t src_h  = base_h + src_kv * slot_heads;
                const size_t dst_h  = base_h + dst_kv * slot_heads;
                const size_t copy_h = (size_t)a_rec * slot_heads;
                memcpy(kd + dst_h * d_bph, kd + src_h * d_bph, copy_h * d_bph);
                memcpy(vd + dst_h * d_bph, vd + src_h * d_bph, copy_h * d_bph);
                if (ks && vs) {
                    memcpy(ks + dst_h * s_bph, ks + src_h * s_bph, copy_h * s_bph);
                    memcpy(vs + dst_h * s_bph, vs + src_h * s_bph, copy_h * s_bph);
                }
            }
        }
    } else if (b->cfg.kv_mode == DORY2_KV_ASYM_LOOP && target_loops == 2u && a_rec > 0u &&
               3u * a_rec <= b->q4_kv_n_slots) {
        /* Copy Q4_0 tier loop 3 (2*a_rec) -> loop 1 (0*a_rec) in paged tail + BF16 sink slab */
        const uint32_t bt = b->cfg.block_tokens;
        const uint32_t nk = b->geom.n_kv_heads;
        const size_t d_bph = 64u, s_bph = 8u;
        const size_t slot_heads = (size_t)bt * nk;
        const size_t blk_heads  = (size_t)b->q4_kv_n_slots * slot_heads;
        uint8_t *kd = b->k_data ? (uint8_t *)dory2_metal_buf_ptr(b->k_data) : NULL;
        uint8_t *vd = b->v_data ? (uint8_t *)dory2_metal_buf_ptr(b->v_data) : NULL;
        uint8_t *ks = b->k_scales ? (uint8_t *)dory2_metal_buf_ptr(b->k_scales) : NULL;
        uint8_t *vs = b->v_scales ? (uint8_t *)dory2_metal_buf_ptr(b->v_scales) : NULL;
        uint32_t n_blks = 0u;
        const uint32_t *blks = dory2_kv_pool_slot_blocks(b->kv_pool, slot_id, &n_blks);
        if (blks && kd && vd && ks && vs) {
            for (uint32_t bi = 0u; bi < n_blks; ++bi) {
                uint32_t pblk = blks[bi];
                if (dory2_kv_pool_block_refcount(b->kv_pool, pblk) > 1u) {
                    uint32_t sb = 0u, db = 0u;
                    if (dory2_kv_pool_cow_ensure_unique(b->kv_pool, slot_id, (dory2_pos_t)(bi * bt), 1u, &sb, &db) == DORY2_OK &&
                        sb != db) {
                        memcpy(kd + (size_t)db * blk_heads * d_bph, kd + (size_t)sb * blk_heads * d_bph, blk_heads * d_bph);
                        memcpy(vd + (size_t)db * blk_heads * d_bph, vd + (size_t)sb * blk_heads * d_bph, blk_heads * d_bph);
                        memcpy(ks + (size_t)db * blk_heads * s_bph, ks + (size_t)sb * blk_heads * s_bph, blk_heads * s_bph);
                        memcpy(vs + (size_t)db * blk_heads * s_bph, vs + (size_t)sb * blk_heads * s_bph, blk_heads * s_bph);
                    }
                    blks = dory2_kv_pool_slot_blocks(b->kv_pool, slot_id, &n_blks);
                    if (!blks || bi >= n_blks) break;
                    pblk = blks[bi];
                }
                const size_t base_h = (size_t)pblk * blk_heads;
                const size_t src_h  = base_h + (size_t)(2u * a_rec) * slot_heads;
                const size_t dst_h  = base_h;
                const size_t copy_h = (size_t)a_rec * slot_heads;
                memcpy(kd + dst_h * d_bph, kd + src_h * d_bph, copy_h * d_bph);
                memcpy(vd + dst_h * d_bph, vd + src_h * d_bph, copy_h * d_bph);
                memcpy(ks + dst_h * s_bph, ks + src_h * s_bph, copy_h * s_bph);
                memcpy(vs + dst_h * s_bph, vs + src_h * s_bph, copy_h * s_bph);
            }
        }
        if (b->k_sink_bf16 && b->v_sink_bf16 && b->cfg.asym_sink_tokens > 0u) {
            const size_t per_slot_sink = (size_t)b->cfg.asym_sink_tokens * nk * b->geom.head_dim * 2u;
            const size_t sink_slab = (size_t)b->q4_kv_n_slots * per_slot_sink;
            uint8_t *ksb = (uint8_t *)dory2_metal_buf_ptr(b->k_sink_bf16) + (size_t)slot_id * sink_slab;
            uint8_t *vsb = (uint8_t *)dory2_metal_buf_ptr(b->v_sink_bf16) + (size_t)slot_id * sink_slab;
            memcpy(ksb, ksb + (size_t)(2u * a_rec) * per_slot_sink, (size_t)a_rec * per_slot_sink);
            memcpy(vsb, vsb + (size_t)(2u * a_rec) * per_slot_sink, (size_t)a_rec * per_slot_sink);
        }
    }

    /* Isolate post-</think> deep-anchored KV radix namespace from pure-uniform K=2/K=1 caches */
    dory2_kv_pool_set_slot_namespace(b->kv_pool, slot_id,
                                     slot_ns_hash(b, lora_id, target_loops) ^ UINT64_C(0x5D1A4C0200000001));
}

static dory2_hash128_t prefix_snap_key(const dory2_mac_backend_t *b, const dory2_token_t *toks,
                                       uint32_t len, uint32_t loops, int32_t lora_id) {
    uint64_t seed = b->model_compat_hash
                  ^ lora_ns_hash(b, lora_id)
                  ^ ((uint64_t)loops * UINT64_C(0x9E3779B97F4A7C15))
                  ^ ((uint64_t)b->cfg.kv_mode << 40)
                  ^ ((uint64_t)b->cfg.kv_quant << 48)
                  ^ ((uint64_t)b->cfg.asym_sink_tokens << 16);
    return dory2_hash128_bytes(toks, (size_t)len * sizeof(dory2_token_t), seed);
}

static void prefix_snap_free_raw(dory2_mac_backend_t *b, d2_prefix_snap_t *s) {
    size_t bytes = s->ssm_bytes + s->conv_bytes + s->sink_bytes * 2u;
    free(s->ssm_data); free(s->conv_data); free(s->k_sink_data); free(s->v_sink_data);
    s->ssm_data = s->conv_data = s->k_sink_data = s->v_sink_data = NULL;
    if (!s->in_l2 && b->snap_ram_used >= bytes) b->snap_ram_used -= bytes;
    else if (!s->in_l2) b->snap_ram_used = 0u;
}

static void prefix_snap_invalidate(dory2_mac_backend_t *b, d2_prefix_snap_t *s) {
    if (!s->valid) return;
    prefix_snap_free_raw(b, s);
    free(s->tokens);
    memset(s, 0, sizeof(*s));
}

static void prefix_snaps_clear_all(dory2_mac_backend_t *b) {
    for (uint32_t i = 0u; i < D2_PREFIX_SNAP_MAX; ++i) prefix_snap_invalidate(b, &b->prefix_snaps[i]);
    b->snap_ram_used = 0u;
}

static void prefix_snap_evict_one_hot(dory2_mac_backend_t *b) {
    int victim = -1;
    uint64_t best_tick = UINT64_MAX;
    for (uint32_t i = 0u; i < D2_PREFIX_SNAP_MAX; ++i) {
        d2_prefix_snap_t *s = &b->prefix_snaps[i];
        if (s->valid && !s->in_l2 && s->lru_tick < best_tick) { best_tick = s->lru_tick; victim = (int)i; }
    }
    if (victim < 0) return;
    d2_prefix_snap_t *s = &b->prefix_snaps[victim];
    if (b->cfg.l2_cache_bytes > 0u && b->kv_pool) {
        size_t total = s->ssm_bytes + s->conv_bytes + s->sink_bytes * 2u;
        uint8_t *pack = (uint8_t *)malloc(total);
        if (pack) {
            size_t off = 0u;
            memcpy(pack + off, s->ssm_data, s->ssm_bytes); off += s->ssm_bytes;
            memcpy(pack + off, s->conv_data, s->conv_bytes); off += s->conv_bytes;
            if (s->sink_bytes > 0u) {
                memcpy(pack + off, s->k_sink_data, s->sink_bytes); off += s->sink_bytes;
                memcpy(pack + off, s->v_sink_data, s->sink_bytes);
            }
            if (dory2_kv_l2_put(b->kv_pool, s->key, pack, total) == DORY2_OK) {
                prefix_snap_free_raw(b, s);
                s->in_l2 = true;
                free(pack);
                return;
            }
            free(pack);
        }
    }
    prefix_snap_invalidate(b, s);
}

/* Caller must hold b->mu and !b->offloaded */
static void prefix_snap_save(dory2_mac_backend_t *b, uint32_t slot_id,
                             const dory2_token_t *toks, uint32_t len, uint32_t loops, int32_t lora_id) {
    if (!b || b->offloaded || len < 128u || (len % b->cfg.block_tokens) != 0u || !b->gdp_ssm || !b->gdp_conv) return;
    dory2_hash128_t key = prefix_snap_key(b, toks, len, loops, lora_id);
    for (uint32_t i = 0u; i < D2_PREFIX_SNAP_MAX; ++i) {
        d2_prefix_snap_t *s = &b->prefix_snaps[i];
        if (s->valid && s->len == len && s->loops == loops && s->lora_id == lora_id && s->key.lo == key.lo && s->key.hi == key.hi) {
            s->lru_tick = ++b->snap_lru_clock;
            return;
        }
    }
    size_t ssm_sz  = (size_t)b->gdp_n_slots * gdp_ssm_layer_bytes(b);
    size_t conv_sz = (size_t)b->gdp_n_slots * gdp_conv_layer_bytes();
    size_t sink_sz = (b->cfg.kv_mode == DORY2_KV_ASYM_LOOP && b->k_sink_bf16 && b->v_sink_bf16)
                   ? ((size_t)b->q4_kv_n_slots * b->cfg.asym_sink_tokens * b->geom.n_kv_heads * b->geom.head_dim * 2u) : 0u;
    size_t need = ssm_sz + conv_sz + sink_sz * 2u;
    if (b->snap_ram_budget == 0u || need > b->snap_ram_budget) return;
    while (b->snap_ram_used + need > b->snap_ram_budget) {
        uint64_t before = b->snap_ram_used;
        prefix_snap_evict_one_hot(b);
        if (b->snap_ram_used == before) return;
    }
    int dst = -1;
    uint64_t old_t = UINT64_MAX;
    for (uint32_t i = 0u; i < D2_PREFIX_SNAP_MAX; ++i) {
        if (!b->prefix_snaps[i].valid) { dst = (int)i; break; }
        if (b->prefix_snaps[i].lru_tick < old_t) { old_t = b->prefix_snaps[i].lru_tick; dst = (int)i; }
    }
    if (dst < 0) return;
    d2_prefix_snap_t *s = &b->prefix_snaps[dst];
    prefix_snap_invalidate(b, s);

    s->ssm_data = (uint8_t *)malloc(ssm_sz);
    s->conv_data = (uint8_t *)malloc(conv_sz);
    s->tokens = (dory2_token_t *)malloc((size_t)len * sizeof(dory2_token_t));
    if (sink_sz > 0u) {
        s->k_sink_data = (uint8_t *)malloc(sink_sz);
        s->v_sink_data = (uint8_t *)malloc(sink_sz);
    }
    if (!s->ssm_data || !s->conv_data || !s->tokens || (sink_sz > 0u && (!s->k_sink_data || !s->v_sink_data))) {
        prefix_snap_invalidate(b, s);
        return;
    }
    memcpy(s->ssm_data,  (const uint8_t *)dory2_metal_buf_ptr(b->gdp_ssm)  + (size_t)slot_id * ssm_sz,  ssm_sz);
    memcpy(s->conv_data, (const uint8_t *)dory2_metal_buf_ptr(b->gdp_conv) + (size_t)slot_id * conv_sz, conv_sz);
    if (sink_sz > 0u) {
        memcpy(s->k_sink_data, (const uint8_t *)dory2_metal_buf_ptr(b->k_sink_bf16) + (size_t)slot_id * sink_sz, sink_sz);
        memcpy(s->v_sink_data, (const uint8_t *)dory2_metal_buf_ptr(b->v_sink_bf16) + (size_t)slot_id * sink_sz, sink_sz);
    }
    memcpy(s->tokens, toks, (size_t)len * sizeof(dory2_token_t));
    s->valid = true; s->in_l2 = false;
    s->key = key; s->len = len; s->loops = loops; s->lora_id = lora_id;
    s->kv_mode = b->cfg.kv_mode; s->kv_quant = b->cfg.kv_quant;
    s->ssm_bytes = ssm_sz; s->conv_bytes = conv_sz; s->sink_bytes = sink_sz;
    s->lru_tick = ++b->snap_lru_clock;
    b->snap_ram_used += need;
}

/* Returns exact restored prefix length (0 on miss). Caller must hold b->mu and !b->offloaded. */
static uint32_t prefix_snap_restore(dory2_mac_backend_t *b, uint32_t slot_id,
                                    const dory2_token_t *toks, uint32_t prompt_len, uint32_t loops, int32_t lora_id) {
    if (!b || b->offloaded || prompt_len < 129u || !b->gdp_ssm || !b->gdp_conv) return 0u;
    int best = -1;
    uint32_t best_len = 0u;
    for (uint32_t i = 0u; i < D2_PREFIX_SNAP_MAX; ++i) {
        d2_prefix_snap_t *s = &b->prefix_snaps[i];
        if (!s->valid || s->loops != loops || s->lora_id != lora_id || s->kv_mode != b->cfg.kv_mode || s->kv_quant != b->cfg.kv_quant) continue;
        if (s->len >= prompt_len || s->len <= best_len) continue;
        if (memcmp(s->tokens, toks, (size_t)s->len * sizeof(dory2_token_t)) == 0) {
            best = (int)i;
            best_len = s->len;
        }
    }
    if (best < 0) return 0u;
    d2_prefix_snap_t *s = &b->prefix_snaps[best];
    dory2_kv_match_t m;
    if (dory2_kv_pool_match_prefix(b->kv_pool, slot_id, toks, s->len, &m) != DORY2_OK || m.matched_tokens != s->len) {
        dory2_kv_pool_release_slot(b->kv_pool, slot_id);
        prefix_snap_invalidate(b, s);
        return 0u;
    }
    uint8_t *ssm_dst  = (uint8_t *)dory2_metal_buf_ptr(b->gdp_ssm)  + (size_t)slot_id * s->ssm_bytes;
    uint8_t *conv_dst = (uint8_t *)dory2_metal_buf_ptr(b->gdp_conv) + (size_t)slot_id * s->conv_bytes;
    if (s->in_l2) {
        size_t total = s->ssm_bytes + s->conv_bytes + s->sink_bytes * 2u, out_len = 0u;
        uint8_t *pack = (uint8_t *)malloc(total);
        if (!pack || dory2_kv_l2_get(b->kv_pool, s->key, pack, total, &out_len) != DORY2_OK || out_len != total) {
            free(pack);
            dory2_kv_pool_release_slot(b->kv_pool, slot_id);
            prefix_snap_invalidate(b, s);
            return 0u;
        }
        size_t off = 0u;
        memcpy(ssm_dst,  pack + off, s->ssm_bytes);  off += s->ssm_bytes;
        memcpy(conv_dst, pack + off, s->conv_bytes); off += s->conv_bytes;
        if (s->sink_bytes > 0u) {
            memcpy((uint8_t *)dory2_metal_buf_ptr(b->k_sink_bf16) + (size_t)slot_id * s->sink_bytes, pack + off, s->sink_bytes); off += s->sink_bytes;
            memcpy((uint8_t *)dory2_metal_buf_ptr(b->v_sink_bf16) + (size_t)slot_id * s->sink_bytes, pack + off, s->sink_bytes);
        }
        free(pack);
    } else {
        memcpy(ssm_dst,  s->ssm_data,  s->ssm_bytes);
        memcpy(conv_dst, s->conv_data, s->conv_bytes);
        if (s->sink_bytes > 0u) {
            memcpy((uint8_t *)dory2_metal_buf_ptr(b->k_sink_bf16) + (size_t)slot_id * s->sink_bytes, s->k_sink_data, s->sink_bytes);
            memcpy((uint8_t *)dory2_metal_buf_ptr(b->v_sink_bf16) + (size_t)slot_id * s->sink_bytes, s->v_sink_data, s->sink_bytes);
        }
    }
    s->lru_tick = ++b->snap_lru_clock;
    return best_len;
}

static void reset_gdp_draft_slot0(dory2_mac_backend_t *b) {
    if (b->draft_gdp_ssm)  memset(dory2_metal_buf_ptr(b->draft_gdp_ssm),  0, dory2_metal_buf_size(b->draft_gdp_ssm));
    if (b->draft_gdp_conv) memset(dory2_metal_buf_ptr(b->draft_gdp_conv), 0, dory2_metal_buf_size(b->draft_gdp_conv));
}

/* ---------- Weight + Pool bind/release helpers (shared by init and offload/onload!) ---------- */

static void free_owned_gpu_bufs(dory2_mac_backend_t *b) {
    if (b->metal) {
        for (size_t i = 0u; i < b->n_owned_bufs; ++i) {
            dory2_metal_buf_free(b->metal, b->owned_bufs[i]);
            b->owned_bufs[i] = NULL;
        }
        b->n_owned_bufs = 0u;
        for (uint32_t i = 0u; i < b->n_shard_bufs; ++i) {
            if (b->shard_bufs[i].mtl) {
                dory2_metal_buf_free(b->metal, b->shard_bufs[i].mtl);
                b->shard_bufs[i].mtl = NULL;
            }
        }
    }
    b->k_data = b->k_scales = b->v_data = b->v_scales = NULL;
    b->k_q8_data = b->k_q8_scales = b->v_q8_data = b->v_q8_scales = NULL;
    b->k_sink_bf16 = b->v_sink_bf16 = NULL;
    b->draft_k_data = b->draft_k_scales = b->draft_v_data = b->draft_v_scales = NULL;
    b->gdp_ssm = b->gdp_conv = b->gdp_ssm_snap = b->gdp_conv_snap = b->s_gdp_wy = NULL;
    b->draft_gdp_ssm = b->draft_gdp_conv = b->draft_gdp_ssm_snap = b->draft_gdp_conv_snap = NULL;
    b->rot_signs_buf = b->all_ones_mask = b->dummy_buf = NULL;
    b->s_loop_row_ids = NULL;
    b->s_lora_mid = NULL;
    b->s_fitq_x = b->s_fitq_xscale = b->s_fitq_xsuma = NULL;
    b->s_fitq_xscale2 = b->s_fitq_xsuma2 = NULL;
}

static dory2_status_t wrap_shards_nocopy(dory2_mac_backend_t *b) {
    b->n_shard_bufs = 0u;
    if (b->ff) {
        for (uint32_t i = 0u; i < b->ff->n_shards; ++i) {
            dory2_metal_advise_file_read(b->ff->shards[i].fd, 0u, (uint64_t)b->ff->shards[i].file_size);
            size_t pg_len = dory2_align_up(b->ff->shards[i].file_size, DORY2_METAL_PAGE_BYTES);
            dory2_metal_buf_t *wb = NULL;
            dory2_status_t wr = dory2_metal_buf_wrap_nocopy(b->metal, b->ff->shards[i].base, pg_len, true, &wb);
            if (wr != DORY2_OK) fprintf(stderr, "[dory2_mac] WARN: FITQ shard %u nocopy wrap failed: %s\n", i, dory2_status_str(wr));
            b->shard_bufs[i].mtl = wb;
            b->shard_bufs[i].base_ptr = b->ff->shards[i].base;
            b->shard_bufs[i].page_len = pg_len;
            b->shard_bufs[i].payload_off = dory2_align_up((size_t)b->ff->shards[i].data_offset, DORY2_METAL_PAGE_BYTES);
            b->shard_bufs[i].fd = b->ff->shards[i].fd;
        }
        b->n_shard_bufs = b->ff->n_shards;
    } else if (b->sf) {
        for (uint32_t i = 0u; i < b->sf->n_shards; ++i) {
            dory2_metal_advise_file_read(b->sf->shards[i].fd, 0u, (uint64_t)b->sf->shards[i].file_size);
            size_t pg_len = dory2_align_up(b->sf->shards[i].file_size, DORY2_METAL_PAGE_BYTES);
            dory2_metal_buf_t *wb = NULL;
            dory2_status_t wr = dory2_metal_buf_wrap_nocopy(b->metal, b->sf->shards[i].base, pg_len, true, &wb);
            if (wr != DORY2_OK) fprintf(stderr, "[dory2_mac] WARN: safetensors shard %u nocopy wrap failed: %s\n", i, dory2_status_str(wr));
            b->shard_bufs[i].mtl = wb;
            b->shard_bufs[i].base_ptr = b->sf->shards[i].base;
            b->shard_bufs[i].page_len = pg_len;
            b->shard_bufs[i].payload_off = dory2_align_up((size_t)b->sf->shards[i].data_start, DORY2_METAL_PAGE_BYTES);
            b->shard_bufs[i].fd = b->sf->shards[i].fd;
        }
        b->n_shard_bufs = b->sf->n_shards;
    } else if (b->pf) {
        dory2_metal_advise_file_read(b->pf->fd, 0u, (uint64_t)b->pf->file_size);
        size_t pg_len = dory2_align_up(b->pf->file_size, DORY2_METAL_PAGE_BYTES);
        dory2_metal_buf_t *wb = NULL;
        dory2_status_t wr = dory2_metal_buf_wrap_nocopy(b->metal, (void *)b->pf->base, pg_len, true, &wb);
        if (wr != DORY2_OK) fprintf(stderr, "[dory2_mac] WARN: d2pk nocopy wrap failed: %s\n", dory2_status_str(wr));
        b->shard_bufs[0].mtl = wb;
        b->shard_bufs[0].base_ptr = (void *)b->pf->base;
        b->shard_bufs[0].page_len = pg_len;
        b->shard_bufs[0].payload_off = dory2_align_up((size_t)b->pf->header.data_offset, DORY2_METAL_PAGE_BYTES);
        b->shard_bufs[0].fd = b->pf->fd;
        b->n_shard_bufs = 1u;
    } else if (b->gf) {
        uint64_t fsz = dory2_gguf_file_size(b->gf);
        int gfd = dory2_gguf_fd(b->gf);
        dory2_metal_advise_file_read(gfd, 0u, fsz);
        size_t pg_len = dory2_align_up((size_t)fsz, DORY2_METAL_PAGE_BYTES);
        dory2_metal_buf_t *wb = NULL;
        dory2_status_t wr = dory2_metal_buf_wrap_nocopy(b->metal, (void *)dory2_gguf_base(b->gf), pg_len, true, &wb);
        if (wr != DORY2_OK) fprintf(stderr, "[dory2_mac] WARN: gguf nocopy wrap failed: %s\n", dory2_status_str(wr));
        b->shard_bufs[0].mtl = wb;
        b->shard_bufs[0].base_ptr = (void *)dory2_gguf_base(b->gf);
        b->shard_bufs[0].page_len = pg_len;
        b->shard_bufs[0].payload_off = DORY2_METAL_PAGE_BYTES; /* keep GGUF header mapped */
        b->shard_bufs[0].fd = gfd;
        b->n_shard_bufs = 1u;
    }
    return DORY2_OK;
}

static dory2_status_t bind_model_and_alloc_pools(dory2_mac_backend_t *b, bool is_onload) {
    b->weight_bytes = 0u;
    dory2_status_t st = DORY2_OK;
    st = chk_st(st, bind_wview(b, "model.embed_tokens.weight", &b->embed_tokens, true));
    st = chk_st(st, bind_wview(b, "lm_head.weight", &b->lm_head, true));
    st = chk_st(st, load_tensor_f32_gpu(b, "model.norm_f.weight", b->geom.hidden_size, &b->norm_f_f32));
    st = chk_st(st, load_tensor_f32_gpu(b, "model.state_update.base_alpha_raw", b->geom.hidden_size, &b->state_base_alpha));
    st = chk_st(st, bind_wview(b, "model.state_update.proj.weight", &b->state_proj, true));
    st = chk_st(st, load_tensor_f32_gpu(b, "model.state_update.proj.bias", b->geom.hidden_size, &b->state_proj_bias));
    if (st != DORY2_OK) return st;

    for (uint32_t li = 0u; li < b->geom.n_layers; ++li) {
        d2_layer_weights_t *lw = &b->layers[li];
        lw->kind = b->geom.layer_types[li];
        char nm[160];
        snprintf(nm, sizeof(nm), "model.layers.%u.norm.weight", li);
        st = chk_st(st, load_tensor_f32_gpu(b, nm, b->geom.hidden_size, &lw->norm_f32));
        if (lw->kind == DORY2_LAYER_MLP) {
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.up_proj.weight", li);   st = chk_st(st, bind_wview(b, nm, &lw->mlp_up, true));
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.down_proj.weight", li); st = chk_st(st, bind_wview(b, nm, &lw->mlp_down, true));
        } else if (lw->kind == DORY2_LAYER_FULL_ATTN) {
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.q_proj.weight", li); st = chk_st(st, bind_wview(b, nm, &lw->attn_q, true));
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.k_proj.weight", li); st = chk_st(st, bind_wview(b, nm, &lw->attn_k, true));
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.v_proj.weight", li); st = chk_st(st, bind_wview(b, nm, &lw->attn_v, true));
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.o_proj.weight", li); st = chk_st(st, bind_wview(b, nm, &lw->attn_o, true));
        } else {
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.z_proj.weight", li);   st = chk_st(st, bind_wview(b, nm, &lw->z_proj, true));
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.v_proj.weight", li);   st = chk_st(st, bind_wview(b, nm, &lw->v_proj, true));
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.k_proj.weight", li);   st = chk_st(st, bind_wview(b, nm, &lw->k_proj, true));
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.q_proj.weight", li);   st = chk_st(st, bind_wview(b, nm, &lw->q_proj, true));
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.b_proj.weight", li);   st = chk_st(st, bind_wview(b, nm, &lw->b_proj, true));
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.a_proj.weight", li);   st = chk_st(st, bind_wview(b, nm, &lw->a_proj, true));
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.out_proj.weight", li); st = chk_st(st, bind_wview(b, nm, &lw->out_proj, true));
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.conv1d.weight", li);   st = chk_st(st, load_tensor_f32_gpu(b, nm, (size_t)DORY2_CFG_GDP_CONV_DIM * DORY2_CFG_GDP_CONV_KERNEL, &lw->conv_w_f32));
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.A_log", li);           st = chk_st(st, load_tensor_f32_gpu(b, nm, DORY2_CFG_GDP_NUM_VALUE_HEADS, &lw->a_log_f32));
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.dt_bias", li);         st = chk_st(st, load_tensor_f32_gpu(b, nm, DORY2_CFG_GDP_NUM_VALUE_HEADS, &lw->dt_bias_f32));
            snprintf(nm, sizeof(nm), "model.layers.%u.mixer.norm.weight", li);     st = chk_st(st, load_tensor_f32_gpu(b, nm, DORY2_CFG_GDP_VALUE_DIM, &lw->gdp_norm_f32));
        }
        if (li >= b->geom.n_input_layers) {
            snprintf(nm, sizeof(nm), "model.layers.%u.loop_conditioning.down_proj.weight", li); st = chk_st(st, bind_wview(b, nm, &lw->ad_down, true));
            snprintf(nm, sizeof(nm), "model.layers.%u.loop_conditioning.up_proj.weight", li);   st = chk_st(st, bind_wview(b, nm, &lw->ad_up, true));
        }
        if (st != DORY2_OK) return st;
    }

    st = precompute_loop_conditioning(b);
    if (st != DORY2_OK) return st;

    if (b->cfg.kv_rot && !b->kv_rot_offline && b->kv_rot.signs) {
        st = track_buf(b, b->geom.head_dim * 4u, &b->rot_signs_buf);
        if (st == DORY2_OK) st = dory2_metal_buf_write(b->rot_signs_buf, 0u, b->kv_rot.signs, b->geom.head_dim * 4u);
    } else {
        st = track_buf(b, 512u, &b->rot_signs_buf);
    }
    if (st != DORY2_OK) return st;

    if (!is_onload) {
        dory2_metal_sys_env_t env;
        dory2_metal_query_sys_env(&env);
        const dory2_metal_caps_t *mcaps = dory2_metal_caps(b->metal);
        uint64_t avail_mem = (b->cfg.mem_budget_bytes > 0u) ? b->cfg.mem_budget_bytes
                           : (env.free_ram_bytes + env.inactive_ram_bytes);
        if (b->cfg.mem_budget_bytes == 0u && mcaps && mcaps->recommended_working_set > 0u) {
            uint64_t ws_cap = (mcaps->recommended_working_set * 78ULL) / 100ULL;
            if (avail_mem > ws_cap) avail_mem = ws_cap;
        }
        uint64_t scratch_est = ((uint64_t)b->max_m * 1024ULL * 1024ULL) + (2ULL * 1024ULL * 1024ULL * 1024ULL);
        uint64_t fixed_ov = b->weight_bytes + b->cfg.l2_cache_bytes + scratch_est;
        uint32_t dloops = (b->cfg.spec_method == DORY2_SPEC_LOOP_DRAFT) ? b->cfg.draft_loops : 0u;
        if (b->cfg.max_ctx > 0u) {
            b->max_ctx = b->cfg.max_ctx;
        } else {
            b->max_ctx = dory2_compute_physical_context_limit_ex(
                &b->geom, avail_mem, fixed_ov, b->cfg.loops, dloops,
                b->cfg.kv_mode, b->cfg.kv_quant, b->cfg.gdp_state_bf16,
                b->cfg.asym_sink_tokens, b->max_slots, b->cfg.block_tokens);
        }
        if (b->max_ctx == 0u) {
            fprintf(stderr, "[dory2_mac] ERROR: insufficient free unified RAM for model + KV budget\n");
            return DORY2_ERR_NOMEM;
        }
        if (b->max_ctx > b->geom.max_position_embeddings) b->max_ctx = b->geom.max_position_embeddings;

        /* Match actual FP32 or BF16 GDP allocation byte-for-byte. */
        uint64_t gdp_all = (uint64_t)b->max_slots * (uint64_t)dory2_gdp_active_slots(&b->geom, b->cfg.loops) *
                           (uint64_t)(gdp_ssm_layer_bytes(b) + gdp_conv_layer_bytes());
        if (b->cfg.mem_budget_bytes > 0u) {
            if (avail_mem <= fixed_ov + gdp_all) {
                fprintf(stderr, "[dory2_mac] ERROR: max_slots=%u exceeds --ram-budget (budget=%.1f MiB fixed=%.1f MiB gdp=%.1f MiB)\n",
                        b->max_slots, (double)avail_mem / (1024.0 * 1024.0),
                        (double)fixed_ov / (1024.0 * 1024.0), (double)gdp_all / (1024.0 * 1024.0));
                return DORY2_ERR_NOMEM;
            }
        }
        uint64_t tot_kv_toks = (uint64_t)b->max_slots * b->max_ctx;
        if (b->max_slots > 1u) {
            uint64_t bpt = dory2_kv_bytes_per_token(&b->geom, b->cfg.loops, b->cfg.kv_mode, b->cfg.kv_quant);
            if (bpt > 0u && avail_mem > fixed_ov + gdp_all) {
                uint64_t max_toks_fit = (avail_mem - fixed_ov - gdp_all) / bpt;
                if (tot_kv_toks > max_toks_fit) tot_kv_toks = max_toks_fit;
            }
        }
        b->n_phys_blocks = (uint32_t)((tot_kv_toks + b->cfg.block_tokens - 1u) / b->cfg.block_tokens);
        if (b->n_phys_blocks == 0u) return DORY2_ERR_NOMEM;
        b->kv_n_slots = dory2_kv_active_slots(&b->geom, b->cfg.loops, b->cfg.kv_mode);
        b->q8_kv_n_slots = b->geom.n_full_input + b->geom.n_full_output + b->geom.n_full_recurrent;
        b->q4_kv_n_slots = (b->cfg.loops > 1u) ? (b->geom.n_full_recurrent * (b->cfg.loops - 1u)) : 0u;
        b->gdp_n_slots = dory2_gdp_active_slots(&b->geom, b->cfg.loops);

        dory2_kv_pool_cfg_t kpc;
        memset(&kpc, 0, sizeof(kpc));
        kpc.max_slots = b->max_slots;
        kpc.block_tokens = b->cfg.block_tokens;
        kpc.n_phys_blocks = b->n_phys_blocks;
        kpc.loops = b->cfg.loops;
        kpc.kv_mode = b->cfg.kv_mode;
        kpc.kv_quant = b->cfg.kv_quant;
        kpc.asym_sink_tokens = b->cfg.asym_sink_tokens;
        kpc.model_compat_hash = b->model_compat_hash;
        kpc.l2_ram_budget_bytes = b->cfg.l2_cache_bytes;
        kpc.l3_disk_dir = b->cfg.l3_disk_dir[0] ? b->cfg.l3_disk_dir : NULL;
        kpc.l3_disk_budget_bytes = b->cfg.l3_disk_bytes;
        kpc.l3_async_write = (kpc.l3_disk_dir != NULL);
        st = dory2_kv_pool_init(&b->kv_pool, &kpc);
        if (st != DORY2_OK) return st;
        b->bt_stride = dory2_kv_pool_max_blocks_per_slot(b->kv_pool);
    }

    dory2_kv_quant_t prim_q = (b->cfg.kv_mode == DORY2_KV_ASYM_LOOP) ? DORY2_KV_Q4_0 : b->cfg.kv_quant;
    size_t d_bytes = dory2_kv_soa_data_bytes(b->geom.head_dim, prim_q);
    size_t s_bytes = dory2_kv_soa_scale_bytes(b->geom.head_dim, prim_q);
    if (b->cfg.kv_mode == DORY2_KV_ASYM_LOOP) {
        /* Exact split-tier allocation: Q8_0 only for prelude+coda+L1, Q4_0 + BF16 sinks only for L2..K! */
        size_t q8_heads = (size_t)b->n_phys_blocks * b->q8_kv_n_slots * b->cfg.block_tokens * b->geom.n_kv_heads;
        size_t q4_heads = (size_t)b->n_phys_blocks * b->q4_kv_n_slots * b->cfg.block_tokens * b->geom.n_kv_heads;
        size_t q8d = dory2_kv_soa_data_bytes(b->geom.head_dim, DORY2_KV_Q8_0);
        size_t q8s = dory2_kv_soa_scale_bytes(b->geom.head_dim, DORY2_KV_Q8_0);
        st = chk_st(st, track_buf(b, q8_heads * q8d, &b->k_q8_data));
        st = chk_st(st, track_buf(b, q8_heads * q8d, &b->v_q8_data));
        st = chk_st(st, track_buf(b, q8_heads * q8s, &b->k_q8_scales));
        st = chk_st(st, track_buf(b, q8_heads * q8s, &b->v_q8_scales));
        st = chk_st(st, track_buf(b, q4_heads ? (q4_heads * d_bytes) : 256u, &b->k_data));
        st = chk_st(st, track_buf(b, q4_heads ? (q4_heads * d_bytes) : 256u, &b->v_data));
        st = chk_st(st, track_buf(b, (q4_heads && s_bytes) ? (q4_heads * s_bytes) : 256u, &b->k_scales));
        st = chk_st(st, track_buf(b, (q4_heads && s_bytes) ? (q4_heads * s_bytes) : 256u, &b->v_scales));
        size_t sink_elems = (size_t)b->max_slots * b->q4_kv_n_slots * b->cfg.asym_sink_tokens * b->geom.n_kv_heads * b->geom.head_dim;
        st = chk_st(st, track_buf(b, sink_elems ? (sink_elems * 2u) : 256u, &b->k_sink_bf16));
        st = chk_st(st, track_buf(b, sink_elems ? (sink_elems * 2u) : 256u, &b->v_sink_bf16));
    } else {
        size_t n_heads_tot = (size_t)b->n_phys_blocks * b->kv_n_slots * b->cfg.block_tokens * b->geom.n_kv_heads;
        st = chk_st(st, track_buf(b, n_heads_tot * d_bytes, &b->k_data));
        st = chk_st(st, track_buf(b, n_heads_tot * d_bytes, &b->v_data));
        st = chk_st(st, track_buf(b, s_bytes ? (n_heads_tot * s_bytes) : 256u, &b->k_scales));
        st = chk_st(st, track_buf(b, s_bytes ? (n_heads_tot * s_bytes) : 256u, &b->v_scales));
    }
    st = chk_st(st, track_buf(b, (size_t)b->max_slots * b->gdp_n_slots * gdp_ssm_layer_bytes(b), &b->gdp_ssm));
    st = chk_st(st, track_buf(b, (size_t)b->max_slots * b->gdp_n_slots * gdp_conv_layer_bytes(), &b->gdp_conv));

    if (b->cfg.spec_method == DORY2_SPEC_LOOP_DRAFT || b->cfg.spec_method == DORY2_SPEC_NGRAM) {
        b->gdp_snap_cap = b->cfg.num_spec_tokens ? b->cfg.num_spec_tokens : 1u;
        if (b->gdp_snap_cap > 16u) b->gdp_snap_cap = 16u;
        st = chk_st(st, track_buf(b, (size_t)b->gdp_snap_cap * b->gdp_n_slots * gdp_ssm_layer_bytes(b), &b->gdp_ssm_snap));
        st = chk_st(st, track_buf(b, (size_t)b->gdp_snap_cap * b->gdp_n_slots * gdp_conv_layer_bytes(), &b->gdp_conv_snap));
    }
    if (b->cfg.spec_method == DORY2_SPEC_LOOP_DRAFT) {
        b->draft_kv_n_slots = dory2_kv_active_slots(&b->geom, b->cfg.draft_loops, b->cfg.kv_mode);
        b->draft_gdp_n_slots = dory2_gdp_active_slots(&b->geom, b->cfg.draft_loops);
        size_t dn_heads = (size_t)b->n_phys_blocks * b->draft_kv_n_slots * b->cfg.block_tokens * b->geom.n_kv_heads;
        st = chk_st(st, track_buf(b, dn_heads * d_bytes, &b->draft_k_data));
        st = chk_st(st, track_buf(b, dn_heads * d_bytes, &b->draft_v_data));
        st = chk_st(st, track_buf(b, s_bytes ? (dn_heads * s_bytes) : 256u, &b->draft_k_scales));
        st = chk_st(st, track_buf(b, s_bytes ? (dn_heads * s_bytes) : 256u, &b->draft_v_scales));
        st = chk_st(st, track_buf(b, (size_t)b->draft_gdp_n_slots * gdp_ssm_layer_bytes(b), &b->draft_gdp_ssm));
        st = chk_st(st, track_buf(b, (size_t)b->draft_gdp_n_slots * gdp_conv_layer_bytes(), &b->draft_gdp_conv));
        /* +1 slot so di==0 can fold a 1-token pending draft catch-up (M=2, snap[0]=pending, snap[1]=cur). */
        st = chk_st(st, track_buf(b, (size_t)(b->gdp_snap_cap + 1u) * b->draft_gdp_n_slots * gdp_ssm_layer_bytes(b), &b->draft_gdp_ssm_snap));
        st = chk_st(st, track_buf(b, (size_t)(b->gdp_snap_cap + 1u) * b->draft_gdp_n_slots * gdp_conv_layer_bytes(), &b->draft_gdp_conv_snap));
    }

    const uint32_t M = b->max_m, LM = b->max_logits_m, LC = b->lm_chunk_m;
    const uint32_t H = b->geom.hidden_size, I = b->geom.intermediate_size, V = b->geom.vocab_size;
    st = chk_st(st, track_buf(b, 256u, &b->dummy_buf));
    st = chk_st(st, track_buf(b, M * 4u, &b->all_ones_mask));
    st = chk_st(st, track_buf(b, M * 4u, &b->s_toks));
    st = chk_st(st, track_buf(b, M * 4u, &b->s_pos));
    st = chk_st(st, track_buf(b, M * 4u, &b->s_bt_off));
    st = chk_st(st, track_buf(b, M * 4u, &b->s_kv_len));
    st = chk_st(st, track_buf(b, (size_t)b->max_slots * b->bt_stride * 4u, &b->s_block_table));
    st = chk_st(st, track_buf(b, (size_t)M * 4u, &b->s_slot_ids));
    st = chk_st(st, track_buf(b, (size_t)(DORY2_CFG_LOOP_COND_MAX_LOOPS + 1u) * dory2_align_up((size_t)M, 64u) * 4u, &b->s_loop_row_ids));
    st = chk_st(st, track_buf(b, (size_t)M * H * 4u, &b->s_h_in));
    st = chk_st(st, track_buf(b, (size_t)M * H * 4u, &b->s_state));
    if (b->cfg.loopcd_enabled) st = chk_st(st, track_buf(b, (size_t)M * H * 4u, &b->s_loopcd_early));
    st = chk_st(st, track_buf(b, (size_t)M * H * 4u, &b->s_loop_in));
    st = chk_st(st, track_buf(b, (size_t)M * H * 4u, &b->s_x));
    st = chk_st(st, track_buf(b, (size_t)M * H * 4u, &b->s_y));
    st = chk_st(st, track_buf(b, (size_t)M * H * 2u, &b->s_y_f16));
    st = chk_st(st, track_buf(b, (size_t)M * b->geom.loop_adapter_rank * 4u, &b->s_ad_r));
    st = chk_st(st, track_buf(b, (size_t)M * b->geom.loop_adapter_rank * 2u, &b->s_ad_r_f16));
    st = chk_st(st, track_buf(b, (size_t)M * H * 4u, &b->s_ad_out));
    st = chk_st(st, track_buf(b, (size_t)M * H * 4u, &b->s_sp_out));
    if (b->n_loras > 0u) {
        uint32_t mr = 0u;
        for (uint32_t i = 0u; i < b->n_loras; ++i) {
            uint32_t r = dory2_lora_max_rank(b->loras[i]);
            if (r > mr) mr = r;
        }
        st = chk_st(st, track_buf(b, (size_t)M * (mr ? mr : 64u) * 4u, &b->s_lora_mid));
    }
    st = chk_st(st, track_buf(b, (size_t)M * I * 4u, &b->s_mlp_h));
    st = chk_st(st, track_buf(b, (size_t)M * I * 2u, &b->s_mlp_h_f16));
    st = chk_st(st, track_buf(b, (size_t)M * DORY2_CFG_ATTN_Q_SIZE * 4u, &b->s_q));
    st = chk_st(st, track_buf(b, (size_t)M * DORY2_CFG_ATTN_KV_SIZE * 4u, &b->s_k));
    st = chk_st(st, track_buf(b, (size_t)M * DORY2_CFG_ATTN_KV_SIZE * 4u, &b->s_v));
    st = chk_st(st, track_buf(b, (size_t)M * DORY2_CFG_ATTN_Q_SIZE * 2u, &b->s_q_f16));
    st = chk_st(st, track_buf(b, (size_t)M * DORY2_CFG_ATTN_Q_SIZE * 8u * 4u, &b->s_attn_o));
    st = chk_st(st, track_buf(b, (size_t)M * DORY2_CFG_ATTN_Q_SIZE * 2u, &b->s_attn_o_f16));
    st = chk_st(st, track_buf(b, (size_t)M * b->geom.n_attn_heads * 8u * 2u * 4u, &b->s_attn_sm));
    st = chk_st(st, track_buf(b, (size_t)M * 3072u * 4u, &b->s_gdp_z));
    st = chk_st(st, track_buf(b, (size_t)M * 9216u * 4u, &b->s_gdp_v));
    st = chk_st(st, track_buf(b, (size_t)M * 1536u * 4u, &b->s_gdp_k));
    st = chk_st(st, track_buf(b, (size_t)M *  512u * 4u, &b->s_gdp_q));
    st = chk_st(st, track_buf(b, (size_t)M *  288u * 4u, &b->s_gdp_b));
    st = chk_st(st, track_buf(b, (size_t)M *   96u * 4u, &b->s_gdp_a));
    st = chk_st(st, track_buf(b, (size_t)M * DORY2_CFG_GDP_CONV_DIM * 4u, &b->s_gdp_conv_out));
    st = chk_st(st, track_buf(b, (size_t)M * DORY2_CFG_GDP_VALUE_DIM * 4u, &b->s_gdp_o));
    st = chk_st(st, track_buf(b, (size_t)M * DORY2_CFG_GDP_VALUE_DIM * 2u, &b->s_gdp_o_f16));
    if (b->prefer_gdp_wy && dory2_metal_caps(b->metal)->has_nax_tensor_ops && !b->cfg.gdp_state_bf16) {
        st = chk_st(st, track_buf(b, D2_GDP_WY_BYTES, &b->s_gdp_wy));
    }
    st = chk_st(st, track_buf(b, (size_t)LC * V * 4u, &b->s_logits));
    st = chk_st(st, track_buf(b, (size_t)LC * 256u * 4u, &b->s_lm_val));
    st = chk_st(st, track_buf(b, (size_t)LC * 256u * 4u, &b->s_lm_idx));
    st = chk_st(st, track_buf(b, (size_t)LM * 4u, &b->s_lm_tok));
    st = chk_st(st, track_buf(b, (size_t)LM * sizeof(d2_sh_sample_cfg_t), &b->s_samp_cfg));
    st = chk_st(st, track_buf(b, (size_t)LM * 4u, &b->s_samp_prob));
    st = chk_st(st, track_buf(b, (size_t)M * 8u, &b->s_anc_masks));
    st = chk_st(st, track_buf(b, (size_t)M * 2u * DORY2_CFG_ATTN_KV_SIZE * 4u, &b->s_kv_stash));
    if (b->ff) {
        uint32_t max_k = (I > H) ? I : H;
        st = chk_st(st, track_buf(b, (size_t)M * max_k * 4u, &b->s_fitq_x));
        st = chk_st(st, track_buf(b, (size_t)M * (max_k / 16u) * 4u, &b->s_fitq_xscale));
        st = chk_st(st, track_buf(b, (size_t)M * (max_k / 16u) * 4u, &b->s_fitq_xsuma));
        st = chk_st(st, track_buf(b, (size_t)M * (max_k / 16u) * 4u, &b->s_fitq_xscale2));
        st = chk_st(st, track_buf(b, (size_t)M * (max_k / 16u) * 4u, &b->s_fitq_xsuma2));
    }
    if (st != DORY2_OK) return st;

    uint32_t *ones = (uint32_t *)dory2_metal_buf_ptr(b->all_ones_mask);
    for (uint32_t i = 0u; i < M; ++i) ones[i] = 1u;
    return DORY2_OK;
}

/* ---------- Continuous-batching scheduler (priority P0..P3 + singleflight + non-blocking prefill) ---------- */

typedef struct d2_sched_req {
    const dory2_gen_request_t *req;
    dory2_token_cb_t           cb;
    void                      *cb_ctx;
    dory2_gen_stats_t         *out_stats;
    dory2_status_t             status;
    bool                       done;
    uint32_t                   priority;
    uint64_t                   enqueue_tick;
    pthread_mutex_t            done_mu;
    pthread_cond_t             done_cv;
    struct d2_sched_req       *next;
} d2_sched_req_t;

typedef struct d2_batch_slot {
    bool                 active;
    uint32_t             slot_id;
    uint32_t             loops;
    int32_t              lora_id;
    bool                 needs_route;
    bool                 router_used;
    float                router_score;
    uint32_t             router_pin_reason;
    double               router_ms;
    uint32_t             priority;
    int32_t              pos;
    uint32_t             prompt_len;
    uint32_t             cached_tokens;
    uint32_t             n_gen;
    uint32_t             prefill_done;
    uint32_t             snap_target;
    bool                 prefilling;
    bool                 waiting_sf;
    int                  sf_idx;
    double               t_pf0;
    double               t_dec0;
    dory2_hash128_t      sf_key;
    bool                 sf_leader;
    dory2_token_t        cur;
    float                cur_prob;
    dory2_rng_t          rng;
    dory2_sampling_cfg_t sc;
    dory2_token_t       *hist;
    d2_sched_req_t      *sr;
    dory2_sdl_slot_state_t sdl;
    uint32_t             sdl_pending_transfer;
} d2_batch_slot_t;

static void sched_finish_req(d2_sched_req_t *sr, dory2_status_t st) {
    pthread_mutex_lock(&sr->done_mu);
    sr->status = st;
    sr->done = true;
    pthread_cond_signal(&sr->done_cv);
    pthread_mutex_unlock(&sr->done_mu);
}

static uint32_t adaptive_prefill_chunk(const dory2_mac_backend_t *b) {
    dory2_metal_sys_env_t env;
    dory2_metal_query_sys_env(&env);
    uint32_t ch = b->max_m;
    if (b->cfg.power_mode == DORY2_POWER_LOW || env.thermal_state >= 2 ||
        (b->cfg.power_mode == DORY2_POWER_AUTO && dory2_metal_query_low_power_mode())) {
        if (ch > 128u) ch = 128u;
    }
    if (env.swap_total_bytes > 0u) {
        double sr = (double)env.swap_used_bytes / (double)env.swap_total_bytes;
        if (sr >= b->cfg.swap_trim_ratio && env.free_ram_bytes < (1024ULL * 1024ULL * 1024ULL)) {
            (void)dory2_kv_pool_pressure_trim(b->kv_pool, 256ULL * 1024ULL * 1024ULL);
        }
    }
    return ch ? ch : 64u;
}

static d2_sched_req_t *pop_best_pending(dory2_mac_backend_t *b, uint64_t tick) {
    d2_sched_req_t *best = NULL, *best_prev = NULL;
    d2_sched_req_t *prev = NULL, *cur = b->pend_head;
    double best_score = 1e18;
    while (cur) {
        /* Priority aging: every 16 scheduling ticks boosts effective priority by 1 tier (prevents P3 starvation) */
        double age = (double)(tick - cur->enqueue_tick) * (1.0 / 16.0);
        double score = (double)cur->priority - age;
        if (score < best_score) { best_score = score; best = cur; best_prev = prev; }
        prev = cur; cur = cur->next;
    }
    if (best) {
        if (best_prev) best_prev->next = best->next;
        else b->pend_head = best->next;
        if (b->pend_tail == best) b->pend_tail = best_prev;
        best->next = NULL;
    }
    return best;
}

static void sf_release_and_wake(dory2_mac_backend_t *b, d2_batch_slot_t *slots, uint32_t S,
                                d2_batch_slot_t *leader, bool saved_ok) {
    if (!leader->sf_leader || leader->sf_idx < 0 || leader->sf_idx >= 32) return;
    int idx = leader->sf_idx;
    uint32_t slen = b->sf_table[idx].snap_len;
    b->sf_table[idx].active = false;
    leader->sf_leader = false;
    leader->sf_idx = -1;
    for (uint32_t j = 0u; j < S; ++j) {
        d2_batch_slot_t *fw = &slots[j];
        if (!fw->active || !fw->waiting_sf || fw->sf_idx != idx) continue;
        fw->waiting_sf = false;
        fw->sf_idx = -1;
        fw->prefilling = true;
        if (saved_ok && !b->offloaded) {
            dory2_kv_pool_set_slot_namespace(b->kv_pool, fw->slot_id, slot_ns_hash(b, fw->lora_id, fw->loops));
            uint32_t restored = prefix_snap_restore(b, fw->slot_id, fw->sr->req->prompt_toks, fw->prompt_len, fw->loops, fw->lora_id);
            if (restored >= slen && restored < fw->prompt_len) {
                if (dory2_kv_pool_alloc_range(b->kv_pool, fw->slot_id, (dory2_pos_t)restored, fw->prompt_len - restored) == DORY2_OK) {
                    fw->cached_tokens = restored;
                    fw->prefill_done = restored;
                    b->singleflight_hits++;
                    continue;
                }
                dory2_kv_pool_release_slot(b->kv_pool, fw->slot_id);
            }
        }
        reset_gdp_slot(b, fw->slot_id);
        (void)dory2_kv_pool_alloc_range(b->kv_pool, fw->slot_id, 0, fw->prompt_len);
    }
}

static void *sched_worker_main(void *arg) {
    dory2_mac_backend_t *b = (dory2_mac_backend_t *)arg;
    const uint32_t V = b->geom.vocab_size;
    const uint32_t S = b->max_slots;
    const uint32_t LM = b->max_logits_m;
    d2_batch_slot_t *slots = (d2_batch_slot_t *)calloc(S, sizeof(*slots));
    float *logits_row = (float *)malloc((size_t)V * sizeof(float));
    float *scratch_p = (float *)malloc((size_t)V * sizeof(float));
    uint32_t *grp_idx = (uint32_t *)malloc((size_t)LM * sizeof(*grp_idx));
    uint32_t *grp_sids = (uint32_t *)malloc((size_t)LM * sizeof(*grp_sids));
    uint32_t *grp_kvl = (uint32_t *)malloc((size_t)LM * sizeof(*grp_kvl));
    uint32_t *grp_loops_arr = (uint32_t *)malloc((size_t)LM * sizeof(*grp_loops_arr));
    dory2_token_t *grp_toks = (dory2_token_t *)malloc((size_t)LM * sizeof(*grp_toks));
    int32_t *grp_pos = (int32_t *)malloc((size_t)LM * sizeof(*grp_pos));
    dory2_token_t *pf_toks = (dory2_token_t *)malloc((size_t)b->max_m * sizeof(*pf_toks));
    int32_t *pf_pos = (int32_t *)malloc((size_t)b->max_m * sizeof(*pf_pos));
    uint32_t *pf_kvl = (uint32_t *)malloc((size_t)b->max_m * sizeof(*pf_kvl));
    dory2_token_t *nxt = (dory2_token_t *)malloc((size_t)LM * sizeof(*nxt));
    d2_sh_sample_cfg_t *scfg = (d2_sh_sample_cfg_t *)malloc((size_t)LM * sizeof(*scfg));
    float *probs = (float *)malloc((size_t)LM * sizeof(*probs));
    if (!slots || !logits_row || !scratch_p || !grp_idx || !grp_sids || !grp_kvl || !grp_loops_arr ||
        !grp_toks || !grp_pos || !pf_toks || !pf_pos || !pf_kvl || !nxt || !scfg || !probs) {
        free(slots); free(logits_row); free(scratch_p);
        free(grp_idx); free(grp_sids); free(grp_kvl); free(grp_loops_arr);
        free(grp_toks); free(grp_pos); free(pf_toks); free(pf_pos); free(pf_kvl);
        free(nxt); free(scfg); free(probs);
        return NULL;
    }
    b->live_slots = slots;
    b->n_live_slots = S;
    uint32_t n_active = 0u;
    uint32_t rr_cursor = 0u;
    uint64_t tick = 0u;

    for (;;) {
        tick++;
        /* 1. Fill free slots with highest-priority pending request (anti-starvation aged) */
        for (;;) {
            uint32_t free_sid = UINT32_MAX;
            for (uint32_t i = 0u; i < S; ++i) {
                if (!slots[i].active) { free_sid = i; break; }
            }
            pthread_mutex_lock(&b->sched_mu);
            while (n_active == 0u && !b->pend_head && !b->sched_stop) {
                pthread_cond_wait(&b->sched_cv, &b->sched_mu);
            }
            if (b->sched_stop && !b->pend_head && n_active == 0u) {
                pthread_mutex_unlock(&b->sched_mu);
                b->live_slots = NULL;
                free(slots); free(logits_row); free(scratch_p);
                free(grp_idx); free(grp_sids); free(grp_kvl); free(grp_loops_arr);
                free(grp_toks); free(grp_pos); free(pf_toks); free(pf_pos); free(pf_kvl);
                free(nxt); free(scfg); free(probs);
                return NULL;
            }
            d2_sched_req_t *sr = (free_sid != UINT32_MAX) ? pop_best_pending(b, tick) : NULL;
            pthread_mutex_unlock(&b->sched_mu);
            if (!sr) break;

            memset(sr->out_stats, 0, sizeof(*sr->out_stats));
            if (!sr->req || !sr->req->prompt_toks || sr->req->prompt_len == 0u || sr->req->prompt_len >= b->max_ctx) {
                sched_finish_req(sr, DORY2_ERR_CAPACITY);
                continue;
            }
            d2_batch_slot_t *sl = &slots[free_sid];
            memset(sl, 0, sizeof(*sl));
            sl->slot_id = free_sid;
            if (resolve_req_lora_id(b, sr->req, &sl->lora_id) != DORY2_OK) {
                sched_finish_req(sr, DORY2_ERR_INVALID_ARG);
                continue;
            }
            bool slot_want_dyn = (b->router != NULL) &&
                                 (sr->req->dynamic_loops || (b->cfg.dynamic_loops && sr->req->loops_override == 0u));
            if (slot_want_dyn) {
                dory2_router_pin_reason_t pin = DORY2_PIN_NONE;
                if (dory2_router_is_hard_pinned(b->router, (uint32_t)sr->req->prompt_len, sr->req->is_compaction_turn, &pin)) {
                    dory2_router_decision_t dec;
                    (void)dory2_router_decide(b->router, NULL, (uint32_t)sr->req->prompt_len,
                                              sr->req->is_compaction_turn, true, false, b->cfg.loops, &dec);
                    sl->loops = dec.k_turn;
                    sl->needs_route = false;
                    sl->router_used = true;
                    sl->router_score = dec.s_prompt;
                    sl->router_pin_reason = (uint32_t)dec.pin_reason;
                } else {
                    sl->loops = b->cfg.loops;
                    sl->needs_route = true;
                    sl->router_used = true;
                }
            } else {
                sl->loops = sr->req->loops_override ? sr->req->loops_override : b->cfg.loops;
                if (sl->loops < 1u || sl->loops > b->cfg.loops) {
                    sched_finish_req(sr, DORY2_ERR_INVALID_ARG);
                    continue;
                }
            }
            sl->priority = sr->priority;
            sl->sc = sr->req->sampling;
            sl->sc.think_budget = 0u;
            dory2_rng_seed(&sl->rng, sl->sc.seed ? sl->sc.seed : (UINT64_C(0x13579BDF) + (uint64_t)free_sid * 2654435761u));
            sl->hist = (dory2_token_t *)malloc((size_t)b->max_ctx * sizeof(dory2_token_t));
            sl->sr = sr;
            sl->prompt_len = (uint32_t)sr->req->prompt_len;
            sl->sf_idx = -1;
            dory2_sdl_slot_init(&sl->sdl, b->cfg.sdl_mode, b->sdl_think_close_id);
            sl->sdl_pending_transfer = 0u;
            sl->prefilling = true;
            sl->t_pf0 = dory2_now_ms();
            if (!sl->hist) { sched_finish_req(sr, DORY2_ERR_NOMEM); continue; }
            dory2_metrics_req_enter(b->metrics, sl->priority);

            uint32_t snap_len = (sl->prompt_len >= 1024u)
                              ? ((sl->prompt_len - 32u) & ~(b->cfg.block_tokens - 1u))
                              : ((sl->prompt_len >= 129u)
                                ? ((sl->prompt_len - 1u) & ~(b->cfg.block_tokens - 1u)) : 0u);
            bool allow_cache = (!sr->req->no_cache_prompt && snap_len >= 128u && !sl->needs_route);
            dory2_status_t st = DORY2_OK;
            pthread_mutex_lock(&b->mu);
            if (b->offloaded) {
                st = DORY2_ERR_OFFLOADED;
            } else {
                dory2_kv_pool_set_slot_namespace(b->kv_pool, free_sid, slot_ns_hash(b, sl->lora_id, sl->loops));
                uint32_t restored = allow_cache
                                  ? prefix_snap_restore(b, free_sid, sr->req->prompt_toks, sl->prompt_len, sl->loops, sl->lora_id)
                                  : 0u;
                if (restored > 0u) {
                    sl->cached_tokens = restored;
                    sl->prefill_done = restored;
                    if (allow_cache && snap_len > restored) sl->snap_target = snap_len;
                    st = dory2_kv_pool_alloc_range(b->kv_pool, free_sid, (dory2_pos_t)restored, sl->prompt_len - restored);
                } else {
                    bool joined_sf = false;
                    if (allow_cache && b->cfg.enable_singleflight) {
                        dory2_hash128_t skey = prefix_snap_key(b, sr->req->prompt_toks, snap_len, sl->loops, sl->lora_id);
                        int sf_hit = -1, sf_free = -1;
                        for (int k = 0; k < 32; ++k) {
                            if (b->sf_table[k].active && b->sf_table[k].key.lo == skey.lo && b->sf_table[k].key.hi == skey.hi) {
                                sf_hit = k; break;
                            }
                            if (!b->sf_table[k].active && sf_free < 0) sf_free = k;
                        }
                        if (sf_hit >= 0) {
                            sl->waiting_sf = true;
                            sl->prefilling = false;
                            sl->sf_idx = sf_hit;
                            sl->sf_key = skey;
                            if (sl->priority < b->sf_table[sf_hit].min_prio) {
                                b->sf_table[sf_hit].min_prio = sl->priority;
                                uint32_t lsid = b->sf_table[sf_hit].leader_slot;
                                if (lsid < S && slots[lsid].active && slots[lsid].sf_leader && sl->priority < slots[lsid].priority) {
                                    slots[lsid].priority = sl->priority; /* priority inheritance */
                                }
                            }
                            joined_sf = true;
                        } else if (sf_free >= 0) {
                            b->sf_table[sf_free].active = true;
                            b->sf_table[sf_free].key = skey;
                            b->sf_table[sf_free].min_prio = sl->priority;
                            b->sf_table[sf_free].leader_slot = free_sid;
                            b->sf_table[sf_free].snap_len = snap_len;
                            sl->sf_leader = true;
                            sl->sf_idx = sf_free;
                            sl->sf_key = skey;
                            sl->snap_target = snap_len;
                        }
                    } else if (allow_cache) {
                        sl->snap_target = snap_len;
                    }
                    if (!joined_sf) {
                        dory2_kv_pool_release_slot(b->kv_pool, free_sid);
                        reset_gdp_slot(b, free_sid);
                        st = dory2_kv_pool_alloc_range(b->kv_pool, free_sid, 0, sl->prompt_len);
                        if (st != DORY2_OK) {
                            dory2_kv_pool_release_slot(b->kv_pool, free_sid);
                            if (sl->sf_leader) sf_release_and_wake(b, slots, S, sl, false);
                        }
                    }
                }
            }
            pthread_mutex_unlock(&b->mu);
            if (st != DORY2_OK) {
                dory2_metrics_req_exit(b->metrics);
                free(sl->hist); sl->hist = NULL;
                sched_finish_req(sr, st);
                continue;
            }
            sl->active = true;
            n_active++;
        }

        /* 2. Coalesce equal-chunk prefills across queued slots (n_pf * ch <= max_m)
         * so C=64..512 bursts share weight reads (~18x fewer reads for 28-tok prompts). */
        uint32_t pf_sid = UINT32_MAX, best_pf_prio = 99u;
        for (uint32_t i = 0u; i < S; ++i) {
            if (slots[i].active && slots[i].prefilling && !slots[i].waiting_sf && slots[i].priority < best_pf_prio) {
                best_pf_prio = slots[i].priority;
                pf_sid = i;
            }
        }
        if (pf_sid != UINT32_MAX) {
            d2_batch_slot_t *sl = &slots[pf_sid];
            if (sl->sr->req->cancel_flag && *sl->sr->req->cancel_flag) {
                sl->sr->out_stats->finish_reason = "cancelled";
                dory2_metrics_record_cancel(b->metrics);
                dory2_metrics_req_exit(b->metrics);
                pthread_mutex_lock(&b->mu);
                if (sl->sf_leader) sf_release_and_wake(b, slots, S, sl, false);
                dory2_kv_pool_release_slot(b->kv_pool, sl->slot_id);
                pthread_mutex_unlock(&b->mu);
                free(sl->hist); sl->hist = NULL;
                sl->active = false; n_active--;
                sched_finish_req(sl->sr, DORY2_OK);
                continue;
            }
            if (sl->needs_route && b->router) {
                /* Dynamic turn-level routing for this slot (zero-copy single-chunk or exact O(1) multi-chunk) */
                uint32_t max_ch = adaptive_prefill_chunk(b);
                bool pf_greedy = (sl->sc.temperature <= 0.0f);
                d2_sh_sample_cfg_t sc1;
                if (!pf_greedy) {
                    sc1.inv_temp = (sl->sc.temperature > 0.0f) ? (1.0f / sl->sc.temperature) : 0.0f;
                    sc1.top_p    = (sl->sc.top_p > 0.0f && sl->sc.top_p <= 1.0f) ? sl->sc.top_p : 1.0f;
                    sc1.min_p    = (sl->sc.min_p > 0.0f) ? sl->sc.min_p : 0.0f;
                    sc1.top_k    = sl->sc.top_k;
                    sc1.seed_lo  = dory2_rng_u32(&sl->rng);
                    sc1.seed_hi  = dory2_rng_u32(&sl->rng);
                    sc1._p0 = sc1._p1 = 0u;
                }
                dory2_status_t st = DORY2_OK;
                pthread_mutex_lock(&b->mu);
                if (b->offloaded) {
                    st = DORY2_ERR_OFFLOADED;
                } else if (sl->prompt_len <= max_ch) {
                    uint32_t ch = sl->prompt_len;
                    for (uint32_t k = 0u; k < ch; ++k) { pf_pos[k] = (int32_t)k; pf_kvl[k] = ch; }
                    d2_dyn_route_hook_t hook;
                    memset(&hook, 0, sizeof(hook));
                    hook.prompt_len = sl->prompt_len;
                    hook.is_compaction_turn = sl->sr->req->is_compaction_turn;
                    hook.turn_meta = req_to_router_turn_meta(sl->sr->req);
                    hook.allow_direct_k2 = true;
                    hook.loop_draft_available = false;
                    st = run_forward_exec_ex(b, sl->sr->req->prompt_toks, pf_pos, &sl->slot_id, pf_kvl,
                                             1u, ch, b->cfg.loops, sl->lora_id, false, false, 0u, 0u,
                                             NULL, nxt, pf_greedy ? NULL : &sc1, pf_greedy ? NULL : probs, NULL,
                                             D2_PHASE_FULL, NULL, &hook);
                    if (st == DORY2_OK) {
                        sl->loops = hook.decision.k_turn;
                        sl->router_score = hook.decision.s_prompt;
                        sl->router_pin_reason = (uint32_t)hook.decision.pin_reason;
                        sl->router_ms = hook.decision.router_ms;
                        sl->needs_route = false;
                        dory2_kv_pool_set_slot_namespace(b->kv_pool, sl->slot_id, slot_ns_hash(b, sl->lora_id, sl->loops));
                        (void)dory2_kv_pool_commit_tokens(b->kv_pool, sl->slot_id, sl->sr->req->prompt_toks, 0, ch);
                    }
                } else {
                    const uint32_t H = b->geom.hidden_size;
                    float *h13_all = (float *)malloc((size_t)sl->prompt_len * H * sizeof(float));
                    if (!h13_all) {
                        st = DORY2_ERR_NOMEM;
                    } else {
                        dory2_router_turn_meta_t tmeta = req_to_router_turn_meta(sl->sr->req);
                        uint32_t t_start = (tmeta.turn_start_idx < sl->prompt_len) ? tmeta.turn_start_idx : (sl->prompt_len - 1u);
                        dory2_router_stream_t rstream;
                        dory2_router_stream_init_ex(&rstream, b->router, t_start);
                        uint32_t exact_win = dory2_router_exact_window(b->router);
                        uint32_t route_start = (sl->prompt_len > exact_win) ? (sl->prompt_len - exact_win) : 0u;
                        double rt_ms_acc = 0.0;
                        uint32_t done = 0u;
                        while (done < sl->prompt_len && st == DORY2_OK) {
                            uint32_t ch = (sl->prompt_len - done > max_ch) ? max_ch : (sl->prompt_len - done);
                            for (uint32_t k = 0u; k < ch; ++k) { pf_pos[k] = (int32_t)(done + k); pf_kvl[k] = done + ch; }
                            st = run_forward_exec_ex(b, sl->sr->req->prompt_toks + done, pf_pos, &sl->slot_id, pf_kvl,
                                                     1u, ch, b->cfg.loops, sl->lora_id, false, false, 0u, 0u,
                                                     NULL, NULL, NULL, NULL, NULL,
                                                     D2_PHASE_PRELUDE_ONLY, NULL, NULL);
                            if (st == DORY2_OK) {
                                const float *h13_ptr = (const float *)dory2_metal_buf_ptr(b->s_h_in);
                                memcpy(h13_all + (size_t)done * H, h13_ptr, (size_t)ch * H * sizeof(float));
                                if (done + ch > route_start) {
                                    uint32_t local_off = (route_start > done) ? (route_start - done) : 0u;
                                    double t_r0 = dory2_now_ms();
                                    st = dory2_router_stream_feed(b->router, &rstream,
                                                                  h13_ptr + (size_t)local_off * H,
                                                                  ch - local_off, NULL, NULL);
                                    rt_ms_acc += dory2_now_ms() - t_r0;
                                }
                            }
                            done += ch;
                        }
                        if (st == DORY2_OK) {
                            dory2_router_score_out_t rscore;
                            dory2_router_decision_t rdec;
                            double t_r0 = dory2_now_ms();
                            st = dory2_router_stream_finish_ex(b->router, &rstream, &tmeta, &rscore);
                            if (st == DORY2_OK) {
                                st = dory2_router_decide_ex(b->router, &rscore, sl->prompt_len,
                                                            sl->sr->req->is_compaction_turn, &tmeta,
                                                            true, false, b->cfg.loops, &rdec);
                            }
                            rt_ms_acc += dory2_now_ms() - t_r0;
                            if (st == DORY2_OK) {
                                sl->loops = rdec.k_turn;
                                sl->router_score = rdec.s_prompt;
                                sl->router_pin_reason = (uint32_t)rdec.pin_reason;
                                sl->router_ms = rt_ms_acc;
                                sl->needs_route = false;
                                dory2_kv_pool_set_slot_namespace(b->kv_pool, sl->slot_id, slot_ns_hash(b, sl->lora_id, sl->loops));
                            }
                        }
                        done = 0u;
                        while (done < sl->prompt_len && st == DORY2_OK) {
                            uint32_t ch = (sl->prompt_len - done > max_ch) ? max_ch : (sl->prompt_len - done);
                            bool is_last = (done + ch == sl->prompt_len);
                            for (uint32_t k = 0u; k < ch; ++k) { pf_pos[k] = (int32_t)(done + k); pf_kvl[k] = done + ch; }
                            st = run_forward_exec_ex(b, sl->sr->req->prompt_toks + done, pf_pos, &sl->slot_id, pf_kvl,
                                                     1u, ch, sl->loops, sl->lora_id, false, false, 0u, 0u,
                                                     NULL, is_last ? nxt : NULL,
                                                     (is_last && !pf_greedy) ? &sc1 : NULL,
                                                     (is_last && !pf_greedy) ? probs : NULL, NULL,
                                                     D2_PHASE_CORE_CODA_FROM_H13, h13_all + (size_t)done * H, NULL);
                            if (st == DORY2_OK) {
                                (void)dory2_kv_pool_commit_tokens(b->kv_pool, sl->slot_id,
                                                                  sl->sr->req->prompt_toks + done, (int32_t)done, ch);
                            }
                            done += ch;
                        }
                        free(h13_all);
                    }
                }
                if (st != DORY2_OK) dory2_kv_pool_release_slot(b->kv_pool, sl->slot_id);
                pthread_mutex_unlock(&b->mu);
                if (st != DORY2_OK) {
                    dory2_metrics_req_exit(b->metrics);
                    free(sl->hist); sl->hist = NULL;
                    sl->active = false; n_active--;
                    sched_finish_req(sl->sr, st);
                    continue;
                }
                double t_now = dory2_now_ms();
                double pf_s = (t_now - sl->t_pf0) * 1e-3;
                sl->prefill_done = sl->prompt_len;
                sl->sr->out_stats->prompt_tokens = sl->prompt_len;
                sl->sr->out_stats->cached_tokens = sl->cached_tokens;
                sl->sr->out_stats->prefill_s = pf_s;
                sl->sr->out_stats->finish_reason = "length";
                sl->sr->out_stats->routed_loops = sl->loops;
                sl->sr->out_stats->router_score = sl->router_score;
                sl->sr->out_stats->router_used = sl->router_used;
                sl->sr->out_stats->router_pin_reason = sl->router_pin_reason;
                sl->sr->out_stats->router_ms = sl->router_ms;
                dory2_metrics_record_prefill(b->metrics, (uint64_t)sl->prompt_len, 0u, pf_s);
                sl->cur = nxt[0];
                sl->cur_prob = pf_greedy ? 1.0f : probs[0];
                sl->pos = (int32_t)sl->prompt_len;
                sl->t_dec0 = t_now;
                sl->prefilling = false;
                continue;
            }
            uint32_t max_ch = adaptive_prefill_chunk(b);
            uint32_t rem = sl->prompt_len - sl->prefill_done;
            uint32_t ch = (rem > max_ch) ? max_ch : rem;
            if (sl->snap_target > sl->prefill_done && sl->prefill_done + ch > sl->snap_target) {
                ch = sl->snap_target - sl->prefill_done; /* land exactly on snapshot boundary */
            }
            bool last = (sl->prefill_done + ch == sl->prompt_len);
            uint32_t pf_cap = (ch > 0u) ? (b->max_m / ch) : 1u;
            if (pf_cap > LM) pf_cap = LM;
            if (pf_cap < 1u) pf_cap = 1u;
            uint32_t n_pf = 0u;
            bool pf_greedy = (sl->sc.temperature <= 0.0f);
            grp_idx[n_pf] = pf_sid;
            grp_sids[n_pf] = sl->slot_id;
            grp_loops_arr[n_pf] = sl->loops;
            n_pf++;
            for (uint32_t j = 0u; j < S && n_pf < pf_cap; ++j) {
                if (j == pf_sid) continue;
                d2_batch_slot_t *sj = &slots[j];
                if (!sj->active || !sj->prefilling || sj->waiting_sf || sj->needs_route) continue;
                if (sj->sr->req->cancel_flag && *sj->sr->req->cancel_flag) continue;
                if (sj->lora_id != sl->lora_id) continue;
                uint32_t rem_j = sj->prompt_len - sj->prefill_done;
                if (rem_j < ch) continue;
                if ((rem_j == ch) != last) continue;
                if (sj->snap_target > sj->prefill_done && sj->prefill_done + ch > sj->snap_target) continue;
                if (sj->sc.temperature > 0.0f) pf_greedy = false;
                grp_idx[n_pf] = j;
                grp_sids[n_pf] = sj->slot_id;
                grp_loops_arr[n_pf] = sj->loops;
                n_pf++;
            }
            /* Stable insertion-sort descending by loops for zero-copy prefix-descending single-sweep prefill. */
            for (uint32_t pi = 1u; pi < n_pf; ++pi) {
                uint32_t ki = grp_idx[pi], ks = grp_sids[pi], kl = grp_loops_arr[pi];
                uint32_t pj = pi;
                while (pj > 0u && grp_loops_arr[pj - 1u] < kl) {
                    grp_idx[pj] = grp_idx[pj - 1u];
                    grp_sids[pj] = grp_sids[pj - 1u];
                    grp_loops_arr[pj] = grp_loops_arr[pj - 1u];
                    pj--;
                }
                grp_idx[pj] = ki; grp_sids[pj] = ks; grp_loops_arr[pj] = kl;
            }
            for (uint32_t pi = 0u; pi < n_pf; ++pi) {
                d2_batch_slot_t *sj = &slots[grp_idx[pi]];
                size_t dst0 = (size_t)pi * ch;
                memcpy(pf_toks + dst0, sj->sr->req->prompt_toks + sj->prefill_done, (size_t)ch * sizeof(dory2_token_t));
                for (uint32_t k = 0u; k < ch; ++k) {
                    pf_pos[dst0 + k] = (int32_t)(sj->prefill_done + k);
                    pf_kvl[dst0 + k] = sj->prefill_done + ch;
                }
                if (last && !pf_greedy) {
                    scfg[pi].inv_temp = (sj->sc.temperature > 0.0f) ? (1.0f / sj->sc.temperature) : 0.0f;
                    scfg[pi].top_p    = (sj->sc.top_p > 0.0f && sj->sc.top_p <= 1.0f) ? sj->sc.top_p : 1.0f;
                    scfg[pi].min_p    = (sj->sc.min_p > 0.0f) ? sj->sc.min_p : 0.0f;
                    scfg[pi].top_k    = sj->sc.top_k;
                    scfg[pi].seed_lo  = dory2_rng_u32(&sj->rng);
                    scfg[pi].seed_hi  = dory2_rng_u32(&sj->rng);
                    scfg[pi]._p0 = scfg[pi]._p1 = 0u;
                }
            }
            pthread_mutex_lock(&b->mu);
            dory2_status_t st = b->offloaded ? DORY2_ERR_OFFLOADED : DORY2_OK;
            if (st == DORY2_OK) {
                st = run_forward_exec_mixed(b, pf_toks, pf_pos, grp_sids, pf_kvl, grp_loops_arr,
                                            n_pf, ch, sl->lora_id, false, false, 0u, 0u,
                                            NULL, last ? nxt : NULL,
                                            (last && !pf_greedy) ? scfg : NULL,
                                            (last && !pf_greedy) ? probs : NULL, NULL);
            }
            if (st == DORY2_OK) {
                for (uint32_t pi = 0u; pi < n_pf; ++pi) {
                    d2_batch_slot_t *sj = &slots[grp_idx[pi]];
                    (void)dory2_kv_pool_commit_tokens(b->kv_pool, sj->slot_id,
                                                      sj->sr->req->prompt_toks + sj->prefill_done,
                                                      (int32_t)sj->prefill_done, ch);
                    if (sj->snap_target > 0u && sj->prefill_done + ch == sj->snap_target) {
                        prefix_snap_save(b, sj->slot_id, sj->sr->req->prompt_toks, sj->snap_target, sj->loops, sj->lora_id);
                        sj->snap_target = 0u;
                        if (sj->sf_leader) sf_release_and_wake(b, slots, S, sj, true);
                    }
                }
            } else {
                for (uint32_t pi = 0u; pi < n_pf; ++pi) {
                    d2_batch_slot_t *sj = &slots[grp_idx[pi]];
                    if (sj->sf_leader) sf_release_and_wake(b, slots, S, sj, false);
                    dory2_kv_pool_release_slot(b->kv_pool, sj->slot_id);
                }
            }
            pthread_mutex_unlock(&b->mu);

            if (st != DORY2_OK) {
                for (uint32_t pi = 0u; pi < n_pf; ++pi) {
                    d2_batch_slot_t *sj = &slots[grp_idx[pi]];
                    dory2_metrics_req_exit(b->metrics);
                    free(sj->hist); sj->hist = NULL;
                    sj->active = false; n_active--;
                    sched_finish_req(sj->sr, st);
                }
                continue;
            }
            double t_now = dory2_now_ms();
            for (uint32_t pi = 0u; pi < n_pf; ++pi) {
                d2_batch_slot_t *sj = &slots[grp_idx[pi]];
                sj->prefill_done += ch;
                if (last) {
                    double pf_s = (t_now - sj->t_pf0) * 1e-3;
                    sj->sr->out_stats->prompt_tokens = sj->prompt_len;
                    sj->sr->out_stats->cached_tokens = sj->cached_tokens;
                    sj->sr->out_stats->prefill_s = pf_s;
                    sj->sr->out_stats->finish_reason = "length";
                    sj->sr->out_stats->routed_loops = sj->loops;
                    sj->sr->out_stats->router_score = sj->router_score;
                    sj->sr->out_stats->router_used = sj->router_used;
                    sj->sr->out_stats->router_pin_reason = sj->router_pin_reason;
                    sj->sr->out_stats->router_ms = sj->router_ms;
                    dory2_metrics_record_prefill(b->metrics, (uint64_t)(sj->prompt_len - sj->cached_tokens),
                                                 (uint64_t)sj->cached_tokens, pf_s);
                    sj->cur = nxt[pi];
                    sj->cur_prob = pf_greedy ? 1.0f : probs[pi];
                    sj->pos = (int32_t)sj->prompt_len;
                    sj->t_dec0 = t_now;
                    sj->prefilling = false;
                }
            }
        }

        /* 3. Emit current tokens & build priority-ordered single-sweep mixed-depth decode batch grouped by lora_id (fair RR + P0 fast-lane) */
        uint32_t n_act = 0u;
        bool has_grp_lora = false;
        int32_t grp_lora = -1;
        bool all_greedy = true;

        /* Real P0 fast-lane pinning: only clamp to fast_lane_m when P0 competes with P2/P3 slots,
         * so high-concurrency sweeps (C=64..512+) decode in a single trunk weight read across mixed K in {1,2,4}. */
        bool has_p0_dec = false, has_p3_dec = false;
        for (uint32_t i = 0u; i < S; ++i) {
            if (slots[i].active && !slots[i].prefilling && !slots[i].waiting_sf) {
                if (slots[i].priority == 0u) has_p0_dec = true;
                else if (slots[i].priority >= 2u) has_p3_dec = true;
            }
        }
        bool fast_lane_p0_only = (has_p0_dec && has_p3_dec && ((tick & 1u) == 1u));
        uint32_t cap_m = (fast_lane_p0_only && b->cfg.fast_lane_m > 0u && b->cfg.fast_lane_m < LM)
                       ? b->cfg.fast_lane_m : LM;

        /* Pick P0 slots first, then P1..P3, scanning round-robin from rr_cursor to prevent starvation
         * when multiple LoRA adapters or cap_m splits compete. */
        uint32_t start_rr = rr_cursor % S;
        uint32_t next_rr = start_rr;
        bool found_skipped = false;
        uint32_t first_skipped = start_rr;
        for (uint32_t pr = 0u; pr < DORY2_MAX_PRIORITY_TIER; ++pr) {
            if (fast_lane_p0_only && pr >= 2u) continue;
            for (uint32_t off = 0u; off < S; ++off) {
                uint32_t i = (start_rr + off) % S;
                d2_batch_slot_t *sl = &slots[i];
                if (!sl->active || sl->prefilling || sl->waiting_sf || sl->priority != pr) continue;
                d2_sched_req_t *sr = sl->sr;
                bool finish = false;
                if ((uint32_t)sl->pos >= b->max_ctx || (sr->req->max_tokens_opt != 0u && sl->n_gen >= sr->req->max_tokens_opt)) {
                    finish = true;
                } else if (sr->req->cancel_flag && *sr->req->cancel_flag) {
                    sr->out_stats->finish_reason = "cancelled";
                    dory2_metrics_record_cancel(b->metrics);
                    finish = true;
                } else {
                    if (has_grp_lora && sl->lora_id != grp_lora) {
                        if (!found_skipped) { first_skipped = i; found_skipped = true; }
                        continue;
                    }
                    if (n_act >= cap_m) {
                        if (!found_skipped) { first_skipped = i; found_skipped = true; }
                        continue;
                    }
                    sl->hist[sl->n_gen++] = sl->cur;
                    uint32_t sdl_drop = dory2_sdl_slot_on_token(&sl->sdl, sl->cur, &sl->loops);
                    if (sdl_drop > 0u) sl->sdl_pending_transfer = sdl_drop;
                    bool is_eos = dory2_geom_is_eos(&b->geom, sl->cur);
                    size_t lp = 0u, lr = 0u;
                    bool is_loop = dory2_detect_repetition_loop(sl->hist, sl->n_gen, &lp, &lr);
                    dory2_gen_token_ev_t ev = { sl->cur, (sl->cur_prob > 0.0f) ? logf(sl->cur_prob) : 0.0f, is_eos, is_loop };
                    if (sr->cb && !sr->cb(sr->cb_ctx, &ev)) { sr->out_stats->finish_reason = "cancelled"; finish = true; }
                    else if (is_eos) { sr->out_stats->finish_reason = "stop"; finish = true; }
                    else if (is_loop) { sr->out_stats->finish_reason = "loop_stop"; dory2_metrics_record_loop_stop(b->metrics); finish = true; }
                    else if (sr->req->max_tokens_opt != 0u && sl->n_gen >= sr->req->max_tokens_opt) finish = true;
                }
                if (finish) {
                    sr->out_stats->completion_tokens = sl->n_gen;
                    sr->out_stats->decode_s = (dory2_now_ms() - sl->t_dec0) * 1e-3;
                    dory2_sdl_slot_fill_stats(&sl->sdl, sr->out_stats);
                    dory2_metrics_req_exit(b->metrics);
                    pthread_mutex_lock(&b->mu);
                    dory2_kv_pool_release_slot(b->kv_pool, sl->slot_id);
                    pthread_mutex_unlock(&b->mu);
                    free(sl->hist); sl->hist = NULL;
                    sl->active = false; n_active--;
                    sched_finish_req(sr, DORY2_OK);
                    continue;
                }
                if (!has_grp_lora) { has_grp_lora = true; grp_lora = sl->lora_id; }
                if (sl->lora_id == grp_lora && n_act < cap_m) {
                    grp_idx[n_act] = i;
                    grp_toks[n_act] = sl->cur;
                    grp_pos[n_act] = sl->pos;
                    grp_sids[n_act] = sl->slot_id;
                    grp_kvl[n_act] = (uint32_t)(sl->pos + 1);
                    grp_loops_arr[n_act] = sl->loops;
                    if (sl->sc.temperature > 0.0f) all_greedy = false;
                    n_act++;
                    next_rr = (i + 1u) % S;
                } else if (!found_skipped) {
                    first_skipped = i;
                    found_skipped = true;
                }
            }
        }
        rr_cursor = found_skipped ? first_skipped : next_rr;
        if (n_act == 0u) continue;

        /* Stable insertion-sort descending by loops so Core loop t runs on contiguous prefix [0..M_t). */
        for (uint32_t gi = 1u; gi < n_act; ++gi) {
            uint32_t ki = grp_idx[gi], ks = grp_sids[gi], kk = grp_kvl[gi], kl = grp_loops_arr[gi];
            dory2_token_t kt = grp_toks[gi];
            int32_t kp = grp_pos[gi];
            uint32_t gj = gi;
            while (gj > 0u && grp_loops_arr[gj - 1u] < kl) {
                grp_idx[gj] = grp_idx[gj - 1u];
                grp_toks[gj] = grp_toks[gj - 1u];
                grp_pos[gj] = grp_pos[gj - 1u];
                grp_sids[gj] = grp_sids[gj - 1u];
                grp_kvl[gj] = grp_kvl[gj - 1u];
                grp_loops_arr[gj] = grp_loops_arr[gj - 1u];
                gj--;
            }
            grp_idx[gj] = ki; grp_toks[gj] = kt; grp_pos[gj] = kp;
            grp_sids[gj] = ks; grp_kvl[gj] = kk; grp_loops_arr[gj] = kl;
        }

        double t_step0 = dory2_now_ms();
        pthread_mutex_lock(&b->mu);
        dory2_status_t st = b->offloaded ? DORY2_ERR_OFFLOADED : DORY2_OK;
        for (uint32_t g = 0u; st == DORY2_OK && g < n_act; ++g) {
            d2_batch_slot_t *sl = &slots[grp_idx[g]];
            if (sl->sdl_pending_transfer > 0u) {
                sdl_transfer_deep_anchor(b, sl->slot_id, sl->lora_id, sl->sdl_pending_transfer);
                sl->sdl_pending_transfer = 0u;
            }
            st = dory2_kv_pool_alloc_range(b->kv_pool, grp_sids[g], grp_pos[g], 1u);
        }
        if (st == DORY2_OK) {
            if (all_greedy) {
                st = run_forward_exec_mixed(b, grp_toks, grp_pos, grp_sids, grp_kvl, grp_loops_arr, n_act, 1u,
                                            grp_lora, false, true, 0u, 0u, NULL, nxt, NULL, NULL, NULL);
            } else {
                for (uint32_t g = 0u; g < n_act; ++g) {
                    d2_batch_slot_t *sl = &slots[grp_idx[g]];
                    scfg[g].inv_temp = (sl->sc.temperature > 0.0f) ? (1.0f / sl->sc.temperature) : 0.0f;
                    scfg[g].top_p    = (sl->sc.top_p > 0.0f && sl->sc.top_p <= 1.0f) ? sl->sc.top_p : 1.0f;
                    scfg[g].min_p    = (sl->sc.min_p > 0.0f) ? sl->sc.min_p : 0.0f;
                    scfg[g].top_k    = sl->sc.top_k;
                    scfg[g].seed_lo  = dory2_rng_u32(&sl->rng);
                    scfg[g].seed_hi  = dory2_rng_u32(&sl->rng);
                    scfg[g]._p0 = scfg[g]._p1 = 0u;
                }
                st = run_forward_exec_mixed(b, grp_toks, grp_pos, grp_sids, grp_kvl, grp_loops_arr, n_act, 1u,
                                            grp_lora, false, true, 0u, 0u, NULL, nxt, scfg, probs, NULL);
                if (st == DORY2_OK) {
                    for (uint32_t g = 0u; g < n_act; ++g) slots[grp_idx[g]].cur_prob = probs[g];
                }
            }
        }
        if (st == DORY2_OK) {
            for (uint32_t g = 0u; g < n_act; ++g) {
                d2_batch_slot_t *sl = &slots[grp_idx[g]];
                (void)dory2_kv_pool_commit_tokens(b->kv_pool, sl->slot_id, &sl->hist[sl->n_gen - 1u], sl->pos, 1u);
                sl->pos++;
                sl->cur = nxt[g];
                if (all_greedy) sl->cur_prob = 1.0f;
                dory2_metrics_record_decode_prio(b->metrics, sl->priority, 1u);
            }
            dory2_metrics_record_decode(b->metrics, n_act, (dory2_now_ms() - t_step0) * 1e-3);
            refresh_host_metrics(b);
        } else {
            for (uint32_t g = 0u; g < n_act; ++g) {
                d2_batch_slot_t *sl = &slots[grp_idx[g]];
                d2_sched_req_t *sr = sl->sr;
                dory2_metrics_req_exit(b->metrics);
                dory2_kv_pool_release_slot(b->kv_pool, sl->slot_id);
                free(sl->hist); sl->hist = NULL;
                sl->active = false; n_active--;
                sched_finish_req(sr, st);
            }
        }
        pthread_mutex_unlock(&b->mu);
    }
}

/* ---------- Public lifecycle & API ---------- */

dory2_status_t dory2_mac_backend_init(dory2_mac_backend_t **out, const dory2_mac_cfg_t *cfg) {
    if (!out || !cfg) return DORY2_ERR_INVALID_ARG;
    *out = NULL;
    if (cfg->spec_method == DORY2_SPEC_SOLOSPEC || cfg->spec_method == DORY2_SPEC_DFLASH ||
        cfg->spec_method == DORY2_SPEC_MTP || cfg->spec_method == DORY2_SPEC_EAGLE ||
        cfg->spec_method == DORY2_SPEC_FLOODGATES || cfg->spec_method == DORY2_SPEC_LOOPMAX) {
        if (!cfg->drafter_path[0]) {
            fprintf(stderr, "[dory2_mac] --spec %s requires --drafter <path>\n",
                    dory2_spec_method_name(cfg->spec_method));
            return DORY2_ERR_NOT_FOUND;
        }
    }

    dory2_mac_backend_t *b = (dory2_mac_backend_t *)calloc(1u, sizeof(*b));
    if (!b) return DORY2_ERR_NOMEM;
    b->cfg = *cfg;
    b->default_lora_id = -1;
    if (b->cfg.dynamic_loops) {
        b->cfg.loops = DORY2_CFG_DEFAULT_LOOPS; /* Always allocate full K=4 KV/GDP state for dynamic routing */
        if (!b->cfg.router_path[0]) {
            fprintf(stderr, "[dory2_mac] ERROR: dynamic_loops requires --router <path.d2rt>\n");
            free(b);
            return DORY2_ERR_INVALID_ARG;
        }
    }
    if (b->cfg.loops == 0u || b->cfg.loops > DORY2_CFG_LOOP_COND_MAX_LOOPS) b->cfg.loops = DORY2_CFG_DEFAULT_LOOPS;
    if (b->cfg.block_tokens == 0u) b->cfg.block_tokens = DORY2_DEFAULT_BLOCK_TOKENS;
    if (b->cfg.max_slots == 0u) b->cfg.max_slots = 1u;
    if (b->cfg.max_slots > DORY2_MAX_SLOTS) b->cfg.max_slots = DORY2_MAX_SLOTS;
    if (b->cfg.max_prefill_m == 0u) b->cfg.max_prefill_m = 512u;
    if (b->cfg.max_prefill_m > 2048u) b->cfg.max_prefill_m = 2048u;
    if (b->cfg.asym_sink_tokens == 0u) b->cfg.asym_sink_tokens = DORY2_CFG_ASYM_N_SINK;
    if (b->cfg.lora_scale <= 0.0f) b->cfg.lora_scale = 1.0f;
    if (b->cfg.swap_trim_ratio <= 0.0f) b->cfg.swap_trim_ratio = 0.90f;
    b->max_slots = b->cfg.max_slots;
    b->max_m = b->cfg.max_prefill_m;
    b->max_logits_m = (b->max_slots > 16u) ? b->max_slots : 16u;
    if (b->max_logits_m > b->max_m) b->max_logits_m = b->max_m;
    b->lm_chunk_m = (b->max_logits_m > 64u) ? 64u : b->max_logits_m;
    const char *db_env = getenv("DORY2_NAX_DB");
    b->prefer_nax_db = !(db_env && db_env[0] == '0');
    const char *t16_env = getenv("DORY2_NAX_TG16");
    b->prefer_nax_tg16 = (t16_env && t16_env[0] == '1');
    const char *m128_env = getenv("DORY2_NAX_M128");
    b->prefer_nax_m128 = (m128_env && m128_env[0] == '1');
    const char *m4sk_env = getenv("DORY2_M4_SK");
    b->prefer_m4_sk = (m4sk_env && m4sk_env[0] == '1');
    const char *pers_env = getenv("DORY2_PERSIST");
    b->prefer_persist = (pers_env && pers_env[0] == '1');
    const char *lm4_env = getenv("DORY2_LM_M4");
    b->prefer_lm_m4 = !(lm4_env && lm4_env[0] == '0');
    const char *fanax_env = getenv("DORY2_FA_NAX");
    b->prefer_fa_nax = !(fanax_env && fanax_env[0] == '0');
    const char *nh_env = getenv("DORY2_NGRAM_HYBRID");
    b->prefer_ngram_hybrid = (nh_env && nh_env[0] == '1');
    const char *wy_env = getenv("DORY2_GDP_WY");
    b->prefer_gdp_wy = (wy_env && wy_env[0] == '1');
    const char *fm1_env = getenv("DORY2_FUSED_M1");
    b->prefer_fused_m1 = !(fm1_env && fm1_env[0] == '0');
    const char *ag_env = getenv("DORY2_ADAPTIVE_GAMMA");
    b->prefer_adaptive_gamma = !(ag_env && ag_env[0] == '0');
    const char *gr_env = getenv("DORY2_GDP_REC");
    b->gdp_rec_mode = (gr_env && gr_env[0] == '0') ? 0u : ((gr_env && gr_env[0] == '2') ? 2u : 1u);
    const char *po_env = getenv("DORY2_PROFILE_OPS");
    b->profile_ops = (po_env && po_env[0] == '1');
    const char *fa_env = getenv("DORY2_FITQ_ACT");
    if (fa_env && strcmp(fa_env, "a8") == 0) {
        b->fitq_gemv_act_mode = 2u; b->fitq_gemm_act_mode = 2u;
    } else if (fa_env && strcmp(fa_env, "f32") == 0) {
        b->fitq_gemv_act_mode = 1u; b->fitq_gemm_act_mode = 1u;
    } else {
        b->fitq_gemv_act_mode = 0u; b->fitq_gemm_act_mode = 0u;
    }
    const char *fgv_env = getenv("DORY2_FITQ_GEMV_ACT");
    if (fgv_env) b->fitq_gemv_act_mode = (strcmp(fgv_env, "a8") == 0) ? 2u : ((strcmp(fgv_env, "f32") == 0) ? 1u : 0u);
    const char *fgm_env = getenv("DORY2_FITQ_GEMM_ACT");
    if (fgm_env) b->fitq_gemm_act_mode = (strcmp(fgm_env, "a8") == 0) ? 2u : ((strcmp(fgm_env, "f32") == 0) ? 1u : 0u);
    const char *fnm_env = getenv("DORY2_FITQ_NAX_MIN_M");
    b->fitq_nax_min_m = (fnm_env && atoi(fnm_env) > 0) ? (uint32_t)atoi(fnm_env) : 4u;
    const char *frn_env = getenv("DORY2_FITQ_ROT128_MIN_N");
    b->fitq_rot128_min_n = (frn_env && atoi(frn_env) >= 0) ? (uint32_t)atoi(frn_env) : 9216u;
    const char *fm128_env = getenv("DORY2_FITQ_M128");
    b->fitq_use_m128 = (fm128_env && fm128_env[0] == '1');
    const char *ffus_env = getenv("DORY2_FITQ_FUSED");
    b->fitq_use_fused = !(ffus_env && ffus_env[0] == '0');
    if (b->cfg.loopcd_enabled && !b->warned_loopcd) {
        fprintf(stderr, "[dory2_mac] WARN: --loopcd enabled (omega=%.3f); alters output distribution\n", b->cfg.loopcd_omega);
        b->warned_loopcd = true;
    }

    b->host_bt_arr  = (uint32_t *)malloc((size_t)b->max_m * sizeof(uint32_t));
    b->host_pos_arr = (int32_t *)malloc((size_t)b->max_m * sizeof(int32_t));
    b->host_kvl_arr = (uint32_t *)malloc((size_t)b->max_m * sizeof(uint32_t));
    b->host_loop_row_arr = (uint32_t *)malloc((size_t)(DORY2_CFG_LOOP_COND_MAX_LOOPS + 1u) * dory2_align_up((size_t)b->max_m, 64u) * sizeof(uint32_t));
    dory2_status_t st = DORY2_ERR_NOMEM;
    if (!b->host_bt_arr || !b->host_pos_arr || !b->host_kvl_arr || !b->host_loop_row_arr) goto fail;

    dory2_mac_init_default_geom(&b->geom);
    pthread_mutex_init(&b->mu, NULL);
    dory2_spec_metrics_reset(&b->spec_metrics, b->cfg.spec_method);
    float be = (b->cfg.loops >= 4u) ? 0.45f : 0.71f;
    dory2_spec_ctrl_init(&b->spec_ctrl, 0.0f, be, 4u, 16u);
    if (b->cfg.spec_method == DORY2_SPEC_NGRAM ||
        (b->cfg.spec_method == DORY2_SPEC_LOOP_DRAFT && b->prefer_ngram_hybrid)) {
        uint32_t min_o = (b->cfg.spec_method == DORY2_SPEC_LOOP_DRAFT) ? 4u : 2u;
        dory2_ngram_cfg_t nc = { 8u, min_o, b->cfg.num_spec_tokens ? b->cfg.num_spec_tokens : 8u, 32768u, 65536u };
        st = dory2_ngram_create(&b->ngram, &nc);
        if (st != DORY2_OK) goto fail;
    }

    st = dory2_metrics_init(&b->metrics);
    if (st != DORY2_OK) goto fail;
    st = dory2_metal_init(&b->metal, b->cfg.mem_budget_bytes);
    if (st != DORY2_OK) goto fail;

    /* Open model (FITQ 2.0, .d2pk, .gguf, or safetensors) */
    struct stat sb;
    if (stat(b->cfg.model_path, &sb) != 0) { st = DORY2_ERR_IO; goto fail; }
    char model_dir[1024];
    strncpy(model_dir, b->cfg.model_path, sizeof(model_dir) - 1u);
    model_dir[sizeof(model_dir) - 1u] = '\0';
    if (dory2_fitq_detect(b->cfg.model_path)) {
        st = dory2_fitq_open(&b->ff, b->cfg.model_path);
        if (st == DORY2_OK) {
            strncpy(model_dir, b->ff->folder, sizeof(model_dir) - 1u);
            model_dir[sizeof(model_dir) - 1u] = '\0';
        }
    } else if (S_ISREG(sb.st_mode)) {
        uint8_t magic[4] = {0};
        FILE *fp = fopen(b->cfg.model_path, "rb");
        if (fp) { (void)fread(magic, 1u, 4u, fp); fclose(fp); }
        if (memcmp(magic, "D2PK", 4u) == 0) st = dory2_pack_open(&b->pf, b->cfg.model_path);
        else if (memcmp(magic, "GGUF", 4u) == 0) st = dory2_gguf_open(&b->gf, b->cfg.model_path);
        else st = dory2_st_open(&b->sf, b->cfg.model_path);
        char *sl = strrchr(model_dir, '/');
        if (sl) *sl = '\0';
    } else {
        st = dory2_st_open(&b->sf, b->cfg.model_path);
    }
    if (st != DORY2_OK) goto fail;

    {
        if (b->cfg.n_lora_adapters > DORY2_MAX_LORA_ADAPTERS) {
            fprintf(stderr, "[dory2_mac] too many lora adapters: %u (max %u)\n",
                    b->cfg.n_lora_adapters, DORY2_MAX_LORA_ADAPTERS);
            st = DORY2_ERR_INVALID_ARG;
            goto fail;
        }
        dory2_lora_spec_t specs[DORY2_MAX_LORA_ADAPTERS];
        uint32_t n_specs = b->cfg.n_lora_adapters;
        for (uint32_t i = 0u; i < n_specs; ++i) specs[i] = b->cfg.lora_adapters[i];
        if (b->cfg.lora_path[0]) {
            bool has_def = false;
            for (uint32_t i = 0u; i < n_specs; ++i) {
                if (strcmp(specs[i].name, "default") == 0) { has_def = true; break; }
            }
            if (!has_def) {
                if (n_specs >= DORY2_MAX_LORA_ADAPTERS) {
                    fprintf(stderr, "[dory2_mac] too many lora adapters (max %u)\n", DORY2_MAX_LORA_ADAPTERS);
                    st = DORY2_ERR_INVALID_ARG;
                    goto fail;
                }
                memset(&specs[n_specs], 0, sizeof(specs[n_specs]));
                strcpy(specs[n_specs].name, "default");
                strncpy(specs[n_specs].path, b->cfg.lora_path, sizeof(specs[n_specs].path) - 1u);
                specs[n_specs].scale = b->cfg.lora_scale;
                n_specs++;
            }
        }
        for (uint32_t i = 0u; i < n_specs; ++i) {
            if (!dory2_lora_valid_name(specs[i].name) || !specs[i].path[0]) {
                fprintf(stderr, "[dory2_mac] invalid lora adapter spec name='%s'\n", specs[i].name);
                st = DORY2_ERR_INVALID_ARG;
                goto fail;
            }
            for (uint32_t j = 0u; j < i; ++j) {
                if (strcmp(b->lora_names[j], specs[i].name) == 0) {
                    fprintf(stderr, "[dory2_mac] duplicate lora adapter name '%s'\n", specs[i].name);
                    st = DORY2_ERR_INVALID_ARG;
                    goto fail;
                }
            }
            float eff_scale = (specs[i].scale > 0.0f) ? specs[i].scale : b->cfg.lora_scale;
            st = dory2_lora_open(&b->loras[i], specs[i].path, eff_scale);
            if (st != DORY2_OK) {
                fprintf(stderr, "[dory2_mac] failed to open --lora-adapter %s=%s: %s\n",
                        specs[i].name, specs[i].path, dory2_status_str(st));
                goto fail;
            }
            strncpy(b->lora_names[i], specs[i].name, sizeof(b->lora_names[i]) - 1u);
            b->lora_hashes[i] = dory2_hash128_bytes(specs[i].path, strlen(specs[i].path), UINT64_C(0x108A0001) + i).lo
                              ^ dory2_hash128_bytes(specs[i].name, strlen(specs[i].name), UINT64_C(0x108A5555)).lo;
            if (b->lora_hashes[i] == 0u) b->lora_hashes[i] = UINT64_C(0x108A0001) + i;
            if (strcmp(specs[i].name, "default") == 0) b->default_lora_id = (int32_t)i;
            b->n_loras = i + 1u;
            fprintf(stderr, "[dory2_mac] loaded runtime LoRA adapter[%u] '%s': %u modules, max_rank=%u (base weights untouched)\n",
                    i, b->lora_names[i], dory2_lora_count(b->loras[i]), dory2_lora_max_rank(b->loras[i]));
        }
    }

    if (b->cfg.router_path[0]) {
        st = dory2_router_open(&b->router, b->cfg.router_path);
        if (st != DORY2_OK) {
            fprintf(stderr, "[dory2_mac] failed to open --router %s: %s\n", b->cfg.router_path, dory2_status_str(st));
            goto fail;
        }
        const dory2_d2rt_header_t *rh = dory2_router_header(b->router);
        if (!rh || rh->d_model != b->geom.hidden_size) {
            fprintf(stderr, "[dory2_mac] router d_model=%u != model hidden_size=%u\n",
                    rh ? rh->d_model : 0u, b->geom.hidden_size);
            st = DORY2_ERR_FORMAT;
            goto fail;
        }
        if (b->cfg.router_tau_12 > 0.0f || b->cfg.router_tau_24 > 0.0f) {
            float t12 = (b->cfg.router_tau_12 > 0.0f) ? b->cfg.router_tau_12 : dory2_router_tau_12(b->router);
            float t24 = (b->cfg.router_tau_24 > 0.0f) ? b->cfg.router_tau_24 : dory2_router_tau_24(b->router);
            st = dory2_router_set_thresholds(b->router, t12, t24);
            if (st != DORY2_OK) {
                fprintf(stderr, "[dory2_mac] invalid router thresholds tau_12=%.4f tau_24=%.4f\n",
                        (double)t12, (double)t24);
                goto fail;
            }
        }
        const dory2_d2rt_v3_header_t *vh = dory2_router_v3_header(b->router);
        if (vh) {
            fprintf(stderr,
                    "[dory2_mac] loaded Router v3 CORN (.d2rt): d=%u r=%u b=%u meta=%u dtype=%u "
                    "hc=(%.3f,%.3f) mt=(%.3f,%.3f) gn=(%.3f,%.3f) hard_pin=%u\n",
                    vh->d_model, vh->rank, vh->bottleneck_dim, vh->meta_dim, vh->dtype,
                    (double)vh->t1_hard_code, (double)vh->t4_hard_code,
                    (double)vh->t1_multi_turn, (double)vh->t4_multi_turn,
                    (double)vh->t1_general, (double)vh->t4_general,
                    vh->hard_pin_ctx_tokens);
        } else {
            fprintf(stderr, "[dory2_mac] loaded Router v2 (.d2rt): d=%u r=%u C=%u dtype=%u tau=(%.3f, %.3f) hard_pin=%u exact_win=%u\n",
                    rh->d_model, rh->bottleneck_dim, rh->n_classes, rh->dtype,
                    (double)dory2_router_tau_12(b->router), (double)dory2_router_tau_24(b->router),
                    rh->hard_pin_ctx_tokens, dory2_router_exact_window(b->router));
        }
    }

    b->model_compat_hash = dory2_hash128_bytes(b->cfg.model_path, strlen(b->cfg.model_path), UINT64_C(0xD0220001)).lo;

    if (b->cfg.sdl_probe_path[0]) {
        st = dory2_sdl_probe_load(&b->sdl_probe, b->cfg.sdl_probe_path);
        if (st != DORY2_OK) {
            fprintf(stderr, "[dory2_mac] failed to open --sdl-probe %s: %s\n",
                    b->cfg.sdl_probe_path, dory2_status_str(st));
            goto fail;
        }
        const dory2_d2sp_header_t *sh = dory2_sdl_probe_header(b->sdl_probe);
        if (!sh || sh->hidden_size != b->geom.hidden_size) {
            fprintf(stderr, "[dory2_mac] sdl-probe hidden_size=%u != model hidden_size=%u\n",
                    sh ? sh->hidden_size : 0u, b->geom.hidden_size);
            st = DORY2_ERR_FORMAT;
            goto fail;
        }
        fprintf(stderr, "[dory2_mac] loaded SDL probe (.d2sp v%u): H=%u R=%u M=%u dtype=%s tau=(%.3f,%.3f) alpha=%.4f cert=%d\n",
                (unsigned)sh->version, sh->hidden_size, sh->rank, sh->mlp_hidden,
                (sh->dtype_code == DORY2_SDL_PROBE_DTYPE_FP32) ? "fp32" : "fp16",
                (double)sh->tau_1, (double)sh->tau_2, (double)sh->alpha,
                dory2_sdl_probe_is_certified(b->sdl_probe) ? 1 : 0);
    }

    /* Tokenizer init */
    if (b->pf) {
        const void *tj = NULL, *ct = NULL;
        size_t tj_sz = 0u, ct_sz = 0u;
        (void)dory2_pack_get_meta(b->pf, D2PK_META_TOKENIZER_JSON, &tj, &tj_sz);
        (void)dory2_pack_get_meta(b->pf, D2PK_META_CHAT_TEMPLATE, &ct, &ct_sz);
        if (tj && tj_sz > 0u) {
            st = dory2_tokenizer_init_from_json(&b->tok, (const char *)tj, tj_sz, ct ? (const char *)ct : NULL,
                                                b->geom.bos_token_id, DORY2_TOK_IM_END, b->geom.pad_token_id);
        }
    } else if (b->gf) {
        st = dory2_tokenizer_init_from_gguf(&b->tok, b->gf);
    } else {
        char tp[1280], cp[1280];
        snprintf(tp, sizeof(tp), "%s/tokenizer.json", model_dir);
        snprintf(cp, sizeof(cp), "%s/chat_template.jinja", model_dir);
        char *tj = NULL, *ct = NULL; size_t tj_sz = 0u, ct_sz = 0u;
        if (read_file_all(tp, &tj, &tj_sz) == DORY2_OK) {
            (void)read_file_all(cp, &ct, &ct_sz);
            st = dory2_tokenizer_init_from_json(&b->tok, tj, tj_sz, ct,
                                                b->geom.bos_token_id, DORY2_TOK_IM_END, b->geom.pad_token_id);
            free(tj); free(ct);
        } else {
            st = DORY2_ERR_IO;
        }
    }
    if (st != DORY2_OK) goto fail;

    /* Resolve </think> token ID for per-token SDL post-</think> de-escalation */
    b->sdl_think_close_id = (dory2_token_t)DORY2_TOK_THINK_END;
    if (b->cfg.sdl_think_close_id >= 0) {
        b->sdl_think_close_id = (dory2_token_t)b->cfg.sdl_think_close_id;
    } else if (b->tok) {
        dory2_token_t tids[4];
        size_t ntid = 0u;
        if (dory2_tokenizer_encode(b->tok, "</think>", 8u, false, tids, 4u, &ntid) == DORY2_OK && ntid == 1u) {
            b->sdl_think_close_id = tids[0];
        }
    }

    /* Auto-load .d2pk KV rotation / offline folding / asym sink / k-bias metadata */
    const void *tlv_rot_signs = NULL;
    if (b->pf) {
        const void *kr = NULL; size_t krsz = 0u;
        if (dory2_pack_get_meta(b->pf, D2PK_META_KV_ROT_PARAMS, &kr, &krsz) == DORY2_OK && krsz >= 16u) {
            const uint8_t *kp = (const uint8_t *)kr;
            uint32_t en = 0u, hd = 0u; uint64_t seed = 0u;
            memcpy(&en, kp + 0, 4u); memcpy(&hd, kp + 4, 4u); memcpy(&seed, kp + 8, 8u);
            if (en != 0u && hd == b->geom.head_dim) {
                b->cfg.kv_rot = true; b->cfg.kv_rot_seed = seed;
                if (krsz >= 16u + (size_t)hd * 4u) tlv_rot_signs = kp + 16u;
            }
        }
        if (dory2_pack_get_meta(b->pf, D2PK_META_KV_ROT_OFFLINE, &kr, &krsz) == DORY2_OK && krsz > 0u) {
            b->kv_rot_offline = true;
            b->cfg.kv_rot = false;
            fprintf(stderr, "[dory2_mac] offline-folded R_K/R_V detected; online FWHT disabled\n");
        }
        if (dory2_pack_get_meta(b->pf, D2PK_META_ASYM_KV_SINK, &kr, &krsz) == DORY2_OK && krsz >= sizeof(b->asym_meta)) {
            memcpy(&b->asym_meta, kr, sizeof(b->asym_meta));
            if (b->asym_meta.enabled && b->asym_meta.n_sink > 0u) b->cfg.asym_sink_tokens = b->asym_meta.n_sink;
        }
        if (dory2_pack_get_meta(b->pf, D2PK_META_K_BIAS_META, &kr, &krsz) == DORY2_OK && krsz > 0u) {
            fprintf(stderr, "[dory2_mac] loaded D2PK_META_K_BIAS_META (%zu B)\n", krsz);
        }
    }
    if (b->ff && b->ff->kv_rot_offline) {
        b->kv_rot_offline = true;
        b->cfg.kv_rot = false;
        fprintf(stderr, "[dory2_mac] FITQ 2.0 offline-folded R_K/R_V detected; online FWHT disabled\n");
    }
    for (uint32_t i = 0u; i < b->n_loras; ++i) {
        char lerr[512];
        st = dory2_lora_validate_offline_nope(b->loras[i], &b->geom, b->kv_rot_offline, lerr, sizeof(lerr));
        if (st != DORY2_OK) {
            fprintf(stderr, "[dory2_mac] ERROR (adapter '%s'): %s\n", b->lora_names[i], lerr);
            goto fail;
        }
    }
    if (b->cfg.kv_rot && !b->kv_rot_offline) {
        st = dory2_kv_rot_init(&b->kv_rot, b->geom.head_dim, b->cfg.kv_rot_seed, true);
        if (st != DORY2_OK) goto fail;
        if (tlv_rot_signs && b->kv_rot.signs) memcpy(b->kv_rot.signs, tlv_rot_signs, (size_t)b->geom.head_dim * 4u);
    }

    st = compile_all_pipelines(b);
    if (st != DORY2_OK) goto fail;
    st = wrap_shards_nocopy(b);
    if (st != DORY2_OK) goto fail;
    st = bind_model_and_alloc_pools(b, false);
    if (st != DORY2_OK) goto fail;

    /* Warm Metal PSOs & mmap page tables outside request timing (eliminates cold first-call pt=5 spike) */
    {
        dory2_token_t wt = b->geom.bos_token_id ? b->geom.bos_token_id : 1;
        dory2_token_t wd = 0;
        if (dory2_kv_pool_alloc_range(b->kv_pool, 0u, 0, 1u) == DORY2_OK) {
            bool saved_prof = b->profile_ops;
            b->profile_ops = false;
            (void)run_forward_chunk(b, &wt, 1u, 0, b->cfg.loops, b->default_lora_id, false, false, NULL, &wd, NULL);
            b->profile_ops = saved_prof;
            dory2_kv_pool_release_slot(b->kv_pool, 0u);
            reset_gdp_slot(b, 0u);
            dory2_metrics_reset(b->metrics);
        }
    }

    b->snap_ram_budget = (b->cfg.l2_cache_bytes / 2u > 256ULL * 1024ULL * 1024ULL)
                       ? (b->cfg.l2_cache_bytes / 2u) : (256ULL * 1024ULL * 1024ULL);
    if (b->snap_ram_budget > 1024ULL * 1024ULL * 1024ULL) b->snap_ram_budget = 1024ULL * 1024ULL * 1024ULL;
    refresh_host_metrics(b);
    fprintf(stderr, "[dory2_mac] Ready: %s | loops=%u sdl=%s(think_end=%d) kv=%s/%s(sink=%u) rot=%d(off=%d) loras=%u spec=%s max_ctx=%u max_slots=%u max_prefill_m=%u weights=%.2f MiB\n",
            dory2_metal_caps(b->metal)->device_name, b->cfg.loops,
            dory2_sdl_mode_name(b->cfg.sdl_mode), (int)b->sdl_think_close_id,
            (b->cfg.kv_mode == DORY2_KV_LAST_LOOP) ? "last_loop" : (b->cfg.kv_mode == DORY2_KV_ASYM_LOOP ? "asym_loop" : "per_loop"),
            (b->cfg.kv_quant == DORY2_KV_Q4_0) ? "q4_0" : (b->cfg.kv_quant == DORY2_KV_Q8_0 ? "q8_0" : (b->cfg.kv_quant == DORY2_KV_NVFP4 ? "nvfp4" : "fp16")),
            b->cfg.asym_sink_tokens, b->cfg.kv_rot ? 1 : 0, b->kv_rot_offline ? 1 : 0,
            b->n_loras, dory2_spec_method_name(b->cfg.spec_method),
            b->max_ctx, b->max_slots, b->max_m, (double)b->weight_bytes / (1024.0 * 1024.0));

    pthread_mutex_init(&b->sched_mu, NULL);
    pthread_cond_init(&b->sched_cv, NULL);
    for (int i = 0; i < 32; ++i) pthread_cond_init(&b->sf_table[i].cv, NULL);
    if (b->max_slots > 1u && b->cfg.spec_method == DORY2_SPEC_NONE) {
        if (pthread_create(&b->sched_thread, NULL, sched_worker_main, b) == 0) b->sched_running = true;
    }
    *out = b;
    return DORY2_OK;

fail:
    dory2_mac_backend_destroy(b);
    return st;
}

void dory2_mac_backend_destroy(dory2_mac_backend_t *b) {
    if (!b) return;
    if (b->sched_running) {
        pthread_mutex_lock(&b->sched_mu);
        b->sched_stop = true;
        pthread_cond_broadcast(&b->sched_cv);
        pthread_mutex_unlock(&b->sched_mu);
        pthread_join(b->sched_thread, NULL);
        b->sched_running = false;
        for (int i = 0; i < 32; ++i) pthread_cond_destroy(&b->sf_table[i].cv);
        pthread_cond_destroy(&b->sched_cv);
        pthread_mutex_destroy(&b->sched_mu);
    }
    if (b->kv_pool) dory2_kv_l3_flush(b->kv_pool);
    prefix_snaps_clear_all(b);
    free_owned_gpu_bufs(b);
    if (b->metal) dory2_metal_destroy(b->metal);
    free(b->owned_bufs);
    free(b->host_bt_arr);
    free(b->host_pos_arr);
    free(b->host_kvl_arr);
    free(b->host_loop_row_arr);
    if (b->ngram) dory2_ngram_destroy(b->ngram);
    free(b->spec_v_logits);
    free(b->spec_draft_logits);
    free(b->loopcd_h_early);
    free(b->loopcd_h_final);
    for (uint32_t i = 0u; i < b->n_loras; ++i) {
        if (b->loras[i]) { dory2_lora_close(b->loras[i]); b->loras[i] = NULL; }
    }
    if (b->router) dory2_router_close(b->router);
    if (b->sdl_probe) dory2_sdl_probe_free(b->sdl_probe);
    if (b->kv_pool) dory2_kv_pool_destroy(b->kv_pool);
    dory2_kv_rot_free(&b->kv_rot);
    if (b->tok) dory2_tokenizer_destroy(b->tok);
    if (b->metrics) dory2_metrics_destroy(b->metrics);
    if (b->pf) dory2_pack_close(b->pf);
    if (b->gf) dory2_gguf_close(b->gf);
    if (b->sf) dory2_st_close(b->sf);
    if (b->ff) dory2_fitq_close(b->ff);
    pthread_mutex_destroy(&b->mu);
    free(b);
}

dory2_status_t dory2_mac_forward_logits(dory2_mac_backend_t *b, const dory2_token_t *toks,
                                        size_t n_toks, uint32_t loops, bool reset_state,
                                        float *out_last_logits) {
    if (!b || !toks || n_toks == 0u || !out_last_logits) return DORY2_ERR_INVALID_ARG;
    if (loops == 0u) loops = b->cfg.loops;
    pthread_mutex_lock(&b->mu);
    if (b->offloaded) { pthread_mutex_unlock(&b->mu); return DORY2_ERR_OFFLOADED; }
    if (reset_state) {
        dory2_kv_pool_set_slot_namespace(b->kv_pool, 0u, slot_ns_hash(b, b->default_lora_id, loops));
        dory2_kv_pool_release_slot(b->kv_pool, 0u);
        reset_gdp_slot(b, 0u);
    }
    int32_t pos = dory2_kv_pool_slot_len(b->kv_pool, 0u);
    dory2_status_t st = dory2_kv_pool_alloc_range(b->kv_pool, 0u, pos, (uint32_t)n_toks);
    if (st != DORY2_OK) { pthread_mutex_unlock(&b->mu); return st; }

    size_t done = 0u;
    while (done < n_toks) {
        uint32_t ch = (uint32_t)((n_toks - done > b->max_m) ? b->max_m : (n_toks - done));
        bool last = (done + ch == n_toks);
        st = run_forward_chunk(b, toks + done, ch, pos + (int32_t)done, loops, b->default_lora_id,
                               false, false, last ? out_last_logits : NULL, NULL, NULL);
        if (st != DORY2_OK) { pthread_mutex_unlock(&b->mu); return st; }
        (void)dory2_kv_pool_commit_tokens(b->kv_pool, 0u, toks + done, pos + (int32_t)done, ch);
        done += ch;
    }
    pthread_mutex_unlock(&b->mu);
    return DORY2_OK;
}

static dory2_status_t op_generate(void *ctx, const dory2_gen_request_t *req,
                                  dory2_token_cb_t on_token, void *cb_ctx,
                                  dory2_gen_stats_t *out_stats) {
    dory2_mac_backend_t *b = (dory2_mac_backend_t *)ctx;
    if (!b || !req || !req->prompt_toks || req->prompt_len == 0u || !out_stats) return DORY2_ERR_INVALID_ARG;
    memset(out_stats, 0, sizeof(*out_stats));
    uint32_t loops = req->loops_override ? req->loops_override : b->cfg.loops;
    bool want_dyn = (b->router != NULL) &&
                    (req->dynamic_loops || (b->cfg.dynamic_loops && req->loops_override == 0u));
    if (!want_dyn && (loops < 1u || loops > b->cfg.loops)) return DORY2_ERR_INVALID_ARG;
    if (req->prompt_len >= b->max_ctx) return DORY2_ERR_CAPACITY;
    int32_t lora_id = -1;
    if (resolve_req_lora_id(b, req, &lora_id) != DORY2_OK) return DORY2_ERR_INVALID_ARG;

    if (b->sched_running && b->cfg.spec_method == DORY2_SPEC_NONE) {
        d2_sched_req_t sr;
        memset(&sr, 0, sizeof(sr));
        sr.req = req; sr.cb = on_token; sr.cb_ctx = cb_ctx; sr.out_stats = out_stats;
        sr.priority = (req->priority < DORY2_MAX_PRIORITY_TIER) ? req->priority : (DORY2_MAX_PRIORITY_TIER - 1u);
        sr.enqueue_tick = dory2_now_ns() / 1000000u;
        pthread_mutex_init(&sr.done_mu, NULL);
        pthread_cond_init(&sr.done_cv, NULL);
        pthread_mutex_lock(&b->sched_mu);
        if (b->pend_tail) b->pend_tail->next = &sr;
        else b->pend_head = &sr;
        b->pend_tail = &sr;
        pthread_cond_signal(&b->sched_cv);
        pthread_mutex_unlock(&b->sched_mu);
        pthread_mutex_lock(&sr.done_mu);
        while (!sr.done) pthread_cond_wait(&sr.done_cv, &sr.done_mu);
        pthread_mutex_unlock(&sr.done_mu);
        pthread_cond_destroy(&sr.done_cv);
        pthread_mutex_destroy(&sr.done_mu);
        return sr.status;
    }

    pthread_mutex_lock(&b->mu);
    if (b->offloaded) { pthread_mutex_unlock(&b->mu); return DORY2_ERR_OFFLOADED; }

    uint32_t V = b->geom.vocab_size;
    float *logits = (float *)malloc((size_t)V * sizeof(float));
    float *scratch_p = (float *)malloc((size_t)V * sizeof(float));
    float *scratch_q = (b->cfg.spec_method == DORY2_SPEC_LOOP_DRAFT) ? (float *)malloc((size_t)V * sizeof(float)) : NULL;
    dory2_token_t *hist = (dory2_token_t *)malloc((size_t)b->max_ctx * sizeof(dory2_token_t));
    if (!logits || !scratch_p || (b->cfg.spec_method == DORY2_SPEC_LOOP_DRAFT && !scratch_q) || !hist) {
        free(logits); free(scratch_p); free(scratch_q); free(hist);
        pthread_mutex_unlock(&b->mu);
        return DORY2_ERR_NOMEM;
    }
    dory2_metrics_req_enter(b->metrics, req->priority);
    dory2_router_decision_t dyn_dec;
    memset(&dyn_dec, 0, sizeof(dyn_dec));
    bool loop_draft_avail = (b->cfg.spec_method == DORY2_SPEC_LOOP_DRAFT && b->draft_k_data != NULL);
    bool slot_use_loop_draft = (loop_draft_avail && b->cfg.draft_loops < loops);
    bool dyn_hard_pinned = false;
    if (want_dyn) {
        dory2_router_pin_reason_t pin = DORY2_PIN_NONE;
        if (dory2_router_is_hard_pinned(b->router, (uint32_t)req->prompt_len, req->is_compaction_turn, &pin)) {
            (void)dory2_router_decide(b->router, NULL, (uint32_t)req->prompt_len,
                                      req->is_compaction_turn, true, loop_draft_avail, b->cfg.loops, &dyn_dec);
            loops = dyn_dec.k_turn;
            slot_use_loop_draft = dyn_dec.use_loop_draft;
            dyn_hard_pinned = true;
        }
    }

    uint32_t snap_len = (req->prompt_len >= 1024u)
                      ? (((uint32_t)req->prompt_len - 32u) & ~(b->cfg.block_tokens - 1u))
                      : ((req->prompt_len >= 129u)
                        ? (((uint32_t)req->prompt_len - 1u) & ~(b->cfg.block_tokens - 1u)) : 0u);
    bool allow_cache = (!req->no_cache_prompt && snap_len >= 128u && b->cfg.spec_method == DORY2_SPEC_NONE &&
                        (!want_dyn || dyn_hard_pinned));
    dory2_kv_pool_set_slot_namespace(b->kv_pool, 0u, slot_ns_hash(b, lora_id, loops));
    uint32_t restored = allow_cache
                      ? prefix_snap_restore(b, 0u, req->prompt_toks, (uint32_t)req->prompt_len, loops, lora_id)
                      : 0u;
    dory2_status_t st = DORY2_OK;
    if (restored > 0u) {
        st = dory2_kv_pool_alloc_range(b->kv_pool, 0u, (dory2_pos_t)restored, (uint32_t)req->prompt_len - restored);
    } else {
        dory2_kv_pool_release_slot(b->kv_pool, 0u);
        reset_gdp_slot(b, 0u);
        if (loop_draft_avail) reset_gdp_draft_slot0(b);
        st = dory2_kv_pool_alloc_range(b->kv_pool, 0u, 0, (uint32_t)req->prompt_len);
    }
    if (b->ngram) {
        dory2_ngram_slot_reset(b->ngram, 0u);
        (void)dory2_ngram_ingest(b->ngram, 0u, req->prompt_toks, req->prompt_len, true);
    }
    if (st != DORY2_OK) goto out;

    double t_pf0 = dory2_now_ms();
    if (want_dyn && !dyn_hard_pinned) {
        uint32_t max_ch = adaptive_prefill_chunk(b);
        uint32_t sid0 = 0u;
        if (req->prompt_len <= max_ch) {
            /* Zero-copy unified memory fast path: Prelude Layer 13 -> Router v2 (< 200 us) -> Core Layer 14! */
            uint32_t ch = (uint32_t)req->prompt_len;
            for (uint32_t k = 0u; k < ch; ++k) { b->host_pos_arr[k] = (int32_t)k; b->host_kvl_arr[k] = ch; }
            d2_dyn_route_hook_t hook;
            memset(&hook, 0, sizeof(hook));
            hook.prompt_len = ch;
            hook.is_compaction_turn = req->is_compaction_turn;
            hook.allow_direct_k2 = true;
            hook.loop_draft_available = loop_draft_avail;
            st = run_forward_exec_ex(b, req->prompt_toks, b->host_pos_arr, &sid0, b->host_kvl_arr,
                                     1u, ch, b->cfg.loops, lora_id, false, false, 0u, 0u,
                                     logits, NULL, NULL, NULL, NULL,
                                     D2_PHASE_FULL, NULL, &hook);
            if (st != DORY2_OK) goto out;
            dyn_dec = hook.decision;
            loops = dyn_dec.k_turn;
            slot_use_loop_draft = dyn_dec.use_loop_draft;
            dory2_kv_pool_set_slot_namespace(b->kv_pool, 0u, slot_ns_hash(b, lora_id, loops));
            (void)dory2_kv_pool_commit_tokens(b->kv_pool, 0u, req->prompt_toks, 0, ch);
            if (slot_use_loop_draft) {
                st = run_forward_chunk(b, req->prompt_toks, ch, 0, dyn_dec.draft_loops, lora_id,
                                       true, false, NULL, NULL, NULL);
                if (st != DORY2_OK) goto out;
            }
        } else {
            /* Multi-chunk dynamic prompt (max_ch < P < 32768): Pass 1 Prelude + O(1) tail router -> Pass 2 Core+Coda! */
            const uint32_t H = b->geom.hidden_size;
            float *h13_all = (float *)malloc(req->prompt_len * H * sizeof(float));
            if (!h13_all) { st = DORY2_ERR_NOMEM; goto out; }
            dory2_router_stream_t rstream;
            dory2_router_stream_init(&rstream, b->router);
            uint32_t exact_win = dory2_router_exact_window(b->router);
            uint32_t route_start = (req->prompt_len > exact_win) ? ((uint32_t)req->prompt_len - exact_win) : 0u;
            double rt_ms_acc = 0.0;
            size_t done = 0u;
            while (done < req->prompt_len) {
                if (req->cancel_flag && *req->cancel_flag) {
                    free(h13_all);
                    out_stats->finish_reason = "cancelled";
                    dory2_metrics_record_cancel(b->metrics);
                    goto out;
                }
                uint32_t ch = (uint32_t)((req->prompt_len - done > max_ch) ? max_ch : (req->prompt_len - done));
                for (uint32_t k = 0u; k < ch; ++k) { b->host_pos_arr[k] = (int32_t)(done + k); b->host_kvl_arr[k] = (uint32_t)(done + ch); }
                st = run_forward_exec_ex(b, req->prompt_toks + done, b->host_pos_arr, &sid0, b->host_kvl_arr,
                                         1u, ch, b->cfg.loops, lora_id, false, false, 0u, 0u,
                                         NULL, NULL, NULL, NULL, NULL,
                                         D2_PHASE_PRELUDE_ONLY, NULL, NULL);
                if (st != DORY2_OK) { free(h13_all); goto out; }
                const float *h13_ptr = (const float *)dory2_metal_buf_ptr(b->s_h_in);
                memcpy(h13_all + done * H, h13_ptr, (size_t)ch * H * sizeof(float));
                if (done + ch > route_start) {
                    uint32_t local_off = (route_start > done) ? (uint32_t)(route_start - done) : 0u;
                    double t_r0 = dory2_now_ms();
                    st = dory2_router_stream_feed(b->router, &rstream,
                                                  h13_ptr + (size_t)local_off * H,
                                                  ch - local_off, NULL, NULL);
                    rt_ms_acc += dory2_now_ms() - t_r0;
                    if (st != DORY2_OK) { free(h13_all); goto out; }
                }
                done += ch;
            }
            dory2_router_score_out_t rscore;
            double t_rf0 = dory2_now_ms();
            st = dory2_router_stream_finish(b->router, &rstream, &rscore);
            if (st == DORY2_OK) {
                st = dory2_router_decide(b->router, &rscore, (uint32_t)req->prompt_len,
                                         req->is_compaction_turn, true, loop_draft_avail, b->cfg.loops, &dyn_dec);
            }
            rt_ms_acc += dory2_now_ms() - t_rf0;
            if (st != DORY2_OK) { free(h13_all); goto out; }
            dyn_dec.router_ms = rt_ms_acc;
            loops = dyn_dec.k_turn;
            slot_use_loop_draft = dyn_dec.use_loop_draft;
            dory2_kv_pool_set_slot_namespace(b->kv_pool, 0u, slot_ns_hash(b, lora_id, loops));

            done = 0u;
            while (done < req->prompt_len) {
                if (req->cancel_flag && *req->cancel_flag) {
                    free(h13_all);
                    out_stats->finish_reason = "cancelled";
                    dory2_metrics_record_cancel(b->metrics);
                    goto out;
                }
                uint32_t ch = (uint32_t)((req->prompt_len - done > max_ch) ? max_ch : (req->prompt_len - done));
                bool last = (done + ch == req->prompt_len);
                for (uint32_t k = 0u; k < ch; ++k) { b->host_pos_arr[k] = (int32_t)(done + k); b->host_kvl_arr[k] = (uint32_t)(done + ch); }
                st = run_forward_exec_ex(b, req->prompt_toks + done, b->host_pos_arr, &sid0, b->host_kvl_arr,
                                         1u, ch, loops, lora_id, false, false, 0u, 0u,
                                         last ? logits : NULL, NULL, NULL, NULL, NULL,
                                         D2_PHASE_CORE_CODA_FROM_H13, h13_all + done * H, NULL);
                if (st != DORY2_OK) { free(h13_all); goto out; }
                if (slot_use_loop_draft) {
                    st = run_forward_chunk(b, req->prompt_toks + done, ch, (int32_t)done, dyn_dec.draft_loops, lora_id,
                                           true, false, NULL, NULL, NULL);
                    if (st != DORY2_OK) { free(h13_all); goto out; }
                }
                (void)dory2_kv_pool_commit_tokens(b->kv_pool, 0u, req->prompt_toks + done, (int32_t)done, ch);
                done += ch;
            }
            free(h13_all);
        }
    } else {
        size_t done = restored;
        while (done < req->prompt_len) {
            if (req->cancel_flag && *req->cancel_flag) {
                out_stats->finish_reason = "cancelled";
                dory2_metrics_record_cancel(b->metrics);
                goto out;
            }
            uint32_t max_ch = adaptive_prefill_chunk(b);
            uint32_t ch = (uint32_t)((req->prompt_len - done > max_ch) ? max_ch : (req->prompt_len - done));
            if (allow_cache && snap_len > restored && snap_len > done && done + ch > snap_len) {
                ch = (uint32_t)(snap_len - done);
            }
            bool last = (done + ch == req->prompt_len);
            st = run_forward_chunk(b, req->prompt_toks + done, ch, (int32_t)done, loops, lora_id,
                                   false, false, last ? logits : NULL, NULL, NULL);
            if (st != DORY2_OK) goto out;
            if (slot_use_loop_draft) {
                st = run_forward_chunk(b, req->prompt_toks + done, ch, (int32_t)done, b->cfg.draft_loops, lora_id,
                                       true, false, NULL, NULL, NULL);
                if (st != DORY2_OK) goto out;
            }
            (void)dory2_kv_pool_commit_tokens(b->kv_pool, 0u, req->prompt_toks + done, (int32_t)done, ch);
            if (allow_cache && snap_len > restored && done + ch == snap_len) {
                prefix_snap_save(b, 0u, req->prompt_toks, snap_len, loops, lora_id);
            }
            done += ch;
        }
    }
    double pf_s = (dory2_now_ms() - t_pf0) * 1e-3;
    out_stats->prompt_tokens = (uint32_t)req->prompt_len;
    out_stats->cached_tokens = restored;
    out_stats->prefill_s = pf_s;
    out_stats->routed_loops = loops;
    out_stats->router_score = want_dyn ? dyn_dec.s_prompt : 0.0f;
    out_stats->router_used = want_dyn;
    out_stats->router_pin_reason = (uint32_t)dyn_dec.pin_reason;
    out_stats->router_ms = dyn_dec.router_ms;
    dory2_metrics_record_prefill(b->metrics, (uint64_t)(req->prompt_len - restored), (uint64_t)restored, pf_s);

    dory2_rng_t rng;
    dory2_rng_seed(&rng, req->sampling.seed ? req->sampling.seed : UINT64_C(0x13579BDF));
    dory2_sampling_cfg_t sc = req->sampling;
    sc.think_budget = 0u; /* permanent physics-only natural thinking rule */

    double t_dec0 = dory2_now_ms();
    int32_t pos = (int32_t)req->prompt_len;
    const int32_t p_base = (int32_t)req->prompt_len;
    int32_t draft_synced_pos = p_base;
    uint32_t n_gen = 0u;
    out_stats->finish_reason = "length";
    dory2_sdl_slot_state_t sdl_st;
    dory2_sdl_slot_init(&sdl_st, b->cfg.sdl_mode, b->sdl_think_close_id);

    bool greedy = (sc.temperature <= 0.0f);
    float first_prob = 0.0f;
    dory2_token_t cur = dory2_sample_logits(logits, V, &sc, &rng, &first_prob, scratch_p);

    while ((uint32_t)pos < b->max_ctx && n_gen < b->max_ctx &&
           (req->max_tokens_opt == 0u || n_gen < req->max_tokens_opt)) {
        if (req->cancel_flag && *req->cancel_flag) {
            out_stats->finish_reason = "cancelled";
            dory2_metrics_record_cancel(b->metrics);
            break;
        }
        hist[n_gen++] = cur;
        uint32_t sdl_drop = dory2_sdl_slot_on_token(&sdl_st, cur, &loops);
        if (b->ngram) (void)dory2_ngram_ingest(b->ngram, 0u, &cur, 1u, false);
        bool is_eos = dory2_geom_is_eos(&b->geom, cur);
        size_t lp = 0u, lr = 0u;
        bool is_loop = dory2_detect_repetition_loop(hist, n_gen, &lp, &lr);
        dory2_gen_token_ev_t ev = { cur, (first_prob > 0.0f) ? logf(first_prob) : 0.0f, is_eos, is_loop };
        if (on_token && !on_token(cb_ctx, &ev)) { out_stats->finish_reason = "cancelled"; break; }
        if (is_eos) { out_stats->finish_reason = "stop"; break; }
        if (is_loop) { out_stats->finish_reason = "loop_stop"; dory2_metrics_record_loop_stop(b->metrics); break; }
        if (sdl_drop > 0u) {
            sdl_transfer_deep_anchor(b, 0u, lora_id, sdl_drop);
            slot_use_loop_draft = false; /* Direct K=2 / K=1 decode post-</think> */
        }

        /* Speculative loop_draft / ngram path (reuses persistent v_logits buffer!) */
        if (slot_use_loop_draft ||
            (b->cfg.spec_method == DORY2_SPEC_NGRAM && b->ngram != NULL)) {
            bool is_ngram_only = (!slot_use_loop_draft && b->cfg.spec_method == DORY2_SPEC_NGRAM);
            bool is_ngram = is_ngram_only;
            if (!dory2_spec_ctrl_should_draft(&b->spec_ctrl)) {
                b->spec_metrics.rounds_skipped++;
            } else if ((uint32_t)pos + b->cfg.num_spec_tokens + 2u < b->max_ctx &&
                       n_gen + b->cfg.num_spec_tokens + 1u <= b->max_ctx) {
                uint32_t g_cap = (want_dyn && dyn_dec.spec_gamma > 0u) ? dyn_dec.spec_gamma : b->cfg.num_spec_tokens;
                if (g_cap > b->gdp_snap_cap) g_cap = b->gdp_snap_cap;
                if (g_cap > b->max_logits_m - 1u) g_cap = b->max_logits_m - 1u;
                dory2_token_t draft_toks[16];
                float draft_probs[16];
                uint32_t g = 0u;
                uint32_t draft_snap_base = 0u;
                double td0 = dory2_now_ms();
                if (b->ngram && (is_ngram_only || b->prefer_ngram_hybrid)) {
                    g = dory2_ngram_draft(b->ngram, 0u, hist, n_gen, draft_toks, g_cap);
                    if (g > 0u) {
                        is_ngram = true;
                        for (uint32_t di = 0u; di < g; ++di) draft_probs[di] = 1.0f;
                    }
                }
                if (g == 0u && !is_ngram_only) {
                    is_ngram = false;
                    g = (b->prefer_adaptive_gamma && g_cap > 1u)
                      ? dory2_spec_ctrl_pick_gamma(&b->spec_ctrl, 0u, g_cap, 0.0, 0.0, 0.0)
                      : g_cap;
                    if (g == 0u) g = 1u;
                    if (g > g_cap) g = g_cap;
                    if (!greedy) {
                        size_t need_df = (size_t)g * V;
                        if (need_df > b->spec_draft_logits_cap) {
                            float *nd = (float *)realloc(b->spec_draft_logits, need_df * sizeof(float));
                            if (!nd) { st = DORY2_ERR_NOMEM; goto out; }
                            b->spec_draft_logits = nd;
                            b->spec_draft_logits_cap = need_df;
                        }
                    }
                    st = dory2_kv_pool_alloc_range(b->kv_pool, 0u, pos, g + 1u);
                    if (st != DORY2_OK) goto out;
                    /* Lazy K=1 catch-up for hybrid ngram gaps > 1; fold a 1-token gap into di==0 (M=2). */
                    while (pos - draft_synced_pos > 1) {
                        uint32_t lag = (uint32_t)(pos - 1 - draft_synced_pos);
                        if (lag > b->max_m) lag = b->max_m;
                        st = run_forward_chunk(b, hist + (size_t)(draft_synced_pos - p_base), lag,
                                               draft_synced_pos, b->cfg.draft_loops, lora_id, true, false, NULL, NULL, NULL);
                        if (st != DORY2_OK) goto out;
                        draft_synced_pos += (int32_t)lag;
                    }
                    dory2_token_t dcur = cur;
                    for (uint32_t di = 0u; di < g; ++di) {
                        dory2_token_t nxt = 0;
                        if (di == 0u && draft_synced_pos == pos - 1) {
                            dory2_token_t pair2[2] = { hist[(size_t)(pos - 1 - p_base)], cur };
                            draft_snap_base = 1u;
                            if (greedy) {
                                st = run_forward_chunk_snap(b, pair2, 2u, pos - 1, b->cfg.draft_loops, lora_id,
                                                            true, false, 0u, 2u, NULL, &nxt, NULL);
                                draft_probs[di] = 1.0f;
                            } else {
                                float *drow = b->spec_draft_logits;
                                st = run_forward_chunk_snap(b, pair2, 2u, pos - 1, b->cfg.draft_loops, lora_id,
                                                            true, false, 0u, 2u, drow, NULL, NULL);
                                if (st == DORY2_OK) nxt = dory2_sample_logits(drow, V, &sc, &rng, &draft_probs[di], scratch_p);
                            }
                        } else {
                            uint32_t s_off = draft_snap_base + di;
                            if (greedy) {
                                st = run_forward_chunk_snap(b, &dcur, 1u, pos + (int32_t)di, b->cfg.draft_loops, lora_id,
                                                            true, false, s_off, 1u, NULL, &nxt, NULL);
                                draft_probs[di] = 1.0f;
                            } else {
                                float *drow = b->spec_draft_logits + (size_t)di * V;
                                st = run_forward_chunk_snap(b, &dcur, 1u, pos + (int32_t)di, b->cfg.draft_loops, lora_id,
                                                            true, false, s_off, 1u, drow, NULL, NULL);
                                if (st == DORY2_OK) nxt = dory2_sample_logits(drow, V, &sc, &rng, &draft_probs[di], scratch_p);
                            }
                        }
                        if (st != DORY2_OK) goto out;
                        draft_synced_pos = pos + (int32_t)di + 1;
                        draft_toks[di] = nxt;
                        dcur = nxt;
                    }
                }
                double draft_s = (dory2_now_ms() - td0) * 1e-3;
                if (g > 0u) {
                    if (is_ngram) {
                        st = dory2_kv_pool_alloc_range(b->kv_pool, 0u, pos, g + 1u);
                        if (st != DORY2_OK) goto out;
                    }
                    size_t need_vf = (size_t)(g + 1u) * V;
                    if (need_vf > b->spec_v_logits_cap) {
                        float *nv = (float *)realloc(b->spec_v_logits, need_vf * sizeof(float));
                        if (!nv) { st = DORY2_ERR_NOMEM; goto out; }
                        b->spec_v_logits = nv;
                        b->spec_v_logits_cap = need_vf;
                    }
                    double tv0 = dory2_now_ms();
                    dory2_token_t vbuf[17];
                    vbuf[0] = cur;
                    memcpy(vbuf + 1u, draft_toks, g * sizeof(dory2_token_t));
                    st = run_forward_chunk_snap(b, vbuf, g + 1u, pos, loops, lora_id, false, true, 0u, g, b->spec_v_logits, NULL, NULL);
                    double verify_s = (dory2_now_ms() - tv0) * 1e-3;
                    if (st != DORY2_OK) goto out;

                    dory2_spec_verify_out_t vo;
                    if (greedy) {
                        st = dory2_spec_verify_greedy(b->spec_v_logits, V, draft_toks, g, &vo);
                    } else if (!is_ngram && b->spec_draft_logits && scratch_q) {
                        st = dory2_spec_verify_sampled_from_logits(b->spec_v_logits, b->spec_draft_logits, draft_toks,
                                                                   V, g, &sc, &rng, &vo, scratch_p, scratch_q);
                    } else {
                        /* Deterministic one-hot proposer (ngram): exact with q_cand=NULL */
                        st = dory2_spec_verify_sampled_sparse(b->spec_v_logits, draft_toks, draft_probs, NULL, NULL, 0u,
                                                              V, g, &sc, &rng, &vo, scratch_p);
                    }
                    if (st != DORY2_OK) goto out;

                    double tr0 = dory2_now_ms();
                    double rb_s = 0.0;
                    if (vo.n_accepted < g) {
                        const size_t t_ssm_sz  = (size_t)b->gdp_n_slots * gdp_ssm_layer_bytes(b);
                        const size_t t_conv_sz = (size_t)b->gdp_n_slots * gdp_conv_layer_bytes();
                        const size_t a = (size_t)vo.n_accepted;
                        dory2_metal_copy_desc_t cds[4];
                        size_t nc = 0u;
                        cds[nc++] = (dory2_metal_copy_desc_t){ b->gdp_ssm_snap, a * t_ssm_sz, b->gdp_ssm, 0u, t_ssm_sz };
                        cds[nc++] = (dory2_metal_copy_desc_t){ b->gdp_conv_snap, a * t_conv_sz, b->gdp_conv, 0u, t_conv_sz };
                        if (!is_ngram) {
                            const size_t d_ssm_sz  = (size_t)b->draft_gdp_n_slots * gdp_ssm_layer_bytes(b);
                            const size_t d_conv_sz = (size_t)b->draft_gdp_n_slots * gdp_conv_layer_bytes();
                            const size_t da = a + (size_t)draft_snap_base;
                            cds[nc++] = (dory2_metal_copy_desc_t){ b->draft_gdp_ssm_snap, da * d_ssm_sz, b->draft_gdp_ssm, 0u, d_ssm_sz };
                            cds[nc++] = (dory2_metal_copy_desc_t){ b->draft_gdp_conv_snap, da * d_conv_sz, b->draft_gdp_conv, 0u, d_conv_sz };
                            draft_synced_pos = pos + (int32_t)vo.n_accepted + 1;
                        }
                        dory2_metal_cmd_t *rcmd = NULL;
                        st = dory2_metal_cmd_begin(b->metal, &rcmd);
                        if (st == DORY2_OK) st = dory2_metal_cmd_copy_batch(rcmd, cds, nc);
                        if (st == DORY2_OK) st = dory2_metal_cmd_commit(rcmd, true);
                        if (rcmd) dory2_metal_cmd_release(rcmd);
                        if (st != DORY2_OK) goto out;
                        rb_s = (dory2_now_ms() - tr0) * 1e-3;
                    }
                    (void)dory2_kv_pool_commit_tokens(b->kv_pool, 0u, vbuf, pos, vo.n_accepted + 1u);
                    dory2_kv_pool_truncate(b->kv_pool, 0u, pos + (int32_t)vo.n_accepted + 1);

                    b->spec_metrics.rounds++;
                    b->spec_metrics.tokens_drafted += g;
                    b->spec_metrics.tokens_accepted += vo.n_accepted;
                    b->spec_metrics.draft_s += draft_s;
                    b->spec_metrics.verify_s += verify_s;
                    b->spec_metrics.rollback_s += rb_s;
                    if (!is_ngram || is_ngram_only) {
                        dory2_spec_ctrl_record_round_ex(&b->spec_ctrl, 0u, g, vo.n_accepted, draft_s, verify_s);
                    }

                    pos += (int32_t)(vo.n_accepted + 1u);
                    for (uint32_t ai = 0u; ai < vo.n_accepted; ++ai) {
                        dory2_token_t at = vo.emitted[ai];
                        hist[n_gen++] = at;
                        uint32_t a_drop = dory2_sdl_slot_on_token(&sdl_st, at, &loops);
                        if (a_drop > 0u) {
                            sdl_transfer_deep_anchor(b, 0u, lora_id, a_drop);
                            slot_use_loop_draft = false;
                        }
                        if (b->ngram) (void)dory2_ngram_ingest(b->ngram, 0u, &at, 1u, false);
                        bool aeos = dory2_geom_is_eos(&b->geom, at);
                        bool aloop = dory2_detect_repetition_loop(hist, n_gen, &lp, &lr);
                        dory2_gen_token_ev_t aev = { at, 0.0f, aeos, aloop };
                        if (on_token && !on_token(cb_ctx, &aev)) { out_stats->finish_reason = "cancelled"; goto done_gen; }
                        if (aeos) { out_stats->finish_reason = "stop"; goto done_gen; }
                        if (aloop) { out_stats->finish_reason = "loop_stop"; dory2_metrics_record_loop_stop(b->metrics); goto done_gen; }
                    }
                    cur = vo.emitted[vo.n_accepted];
                    continue;
                }
            }
        }

        /* Standard 1-token AR decode */
        st = dory2_kv_pool_alloc_range(b->kv_pool, 0u, pos, 1u);
        if (st != DORY2_OK) goto out;
        if (greedy) {
            st = run_forward_chunk(b, &cur, 1u, pos, loops, lora_id, false, false, NULL, &cur, NULL);
            first_prob = 1.0f;
        } else {
            st = run_forward_chunk(b, &cur, 1u, pos, loops, lora_id, false, false, logits, NULL, NULL);
            if (st == DORY2_OK) cur = dory2_sample_logits(logits, V, &sc, &rng, &first_prob, scratch_p);
        }
        if (st != DORY2_OK) goto out;
        if (slot_use_loop_draft) {
            while (draft_synced_pos <= pos) {
                uint32_t lag = (uint32_t)(pos + 1 - draft_synced_pos);
                if (lag > b->max_m) lag = b->max_m;
                st = run_forward_chunk(b, hist + (size_t)(draft_synced_pos - p_base), lag,
                                       draft_synced_pos, b->cfg.draft_loops, lora_id, true, false, NULL, NULL, NULL);
                if (st != DORY2_OK) goto out;
                draft_synced_pos += (int32_t)lag;
            }
        }
        (void)dory2_kv_pool_commit_tokens(b->kv_pool, 0u, &hist[n_gen - 1u], pos, 1u);
        pos++;
    }

done_gen:;
    double dec_s = (dory2_now_ms() - t_dec0) * 1e-3;
    out_stats->completion_tokens = n_gen;
    out_stats->decode_s = dec_s;
    dory2_sdl_slot_fill_stats(&sdl_st, out_stats);
    dory2_metrics_record_decode(b->metrics, n_gen, dec_s);
    dory2_metrics_record_decode_prio(b->metrics, req->priority, n_gen);
    if (b->cfg.spec_method != DORY2_SPEC_NONE) {
        dory2_metrics_set_spec_raw(b->metrics, (uint32_t)b->cfg.spec_method,
                                   b->spec_metrics.tokens_drafted, b->spec_metrics.tokens_accepted,
                                   b->spec_metrics.draft_s, b->spec_metrics.verify_s, b->spec_metrics.rounds);
    }

out:
    if (b->cfg.spec_method != DORY2_SPEC_NONE) {
        dory2_metrics_set_spec_raw(b->metrics, (uint32_t)b->cfg.spec_method,
                                   b->spec_metrics.tokens_drafted, b->spec_metrics.tokens_accepted,
                                   b->spec_metrics.draft_s, b->spec_metrics.verify_s, b->spec_metrics.rounds);
    }
    dory2_metrics_req_exit(b->metrics);
    refresh_host_metrics(b);
    free(logits);
    free(scratch_p);
    free(scratch_q);
    free(hist);
    pthread_mutex_unlock(&b->mu);
    return st;
}

dory2_status_t dory2_mac_backend_offload(dory2_mac_backend_t *b) {
    if (!b) return DORY2_ERR_INVALID_ARG;
    pthread_mutex_lock(&b->mu);
    if (b->offloaded) { pthread_mutex_unlock(&b->mu); return DORY2_OK; }
    b->offloaded = true;
    prefix_snaps_clear_all(b);
    if (b->kv_pool) {
        dory2_kv_l3_flush(b->kv_pool);
        (void)dory2_kv_pool_pressure_trim(b->kv_pool, UINT64_MAX);
        for (uint32_t s = 0u; s < b->max_slots; ++s) dory2_kv_pool_release_slot(b->kv_pool, s);
    }
    free_owned_gpu_bufs(b);
    for (uint32_t i = 0u; i < b->n_shard_bufs; ++i) {
        if (b->shard_bufs[i].base_ptr && b->shard_bufs[i].page_len > b->shard_bufs[i].payload_off) {
            uint8_t *pay = (uint8_t *)b->shard_bufs[i].base_ptr + b->shard_bufs[i].payload_off;
            size_t plen = b->shard_bufs[i].page_len - b->shard_bufs[i].payload_off;
            dory2_metal_offload_region(pay, plen);
        }
    }
    (void)dory2_metal_residency_kick_release(b->metal);
    refresh_host_metrics(b);
    pthread_mutex_unlock(&b->mu);
    return DORY2_OK;
}

dory2_status_t dory2_mac_backend_onload(dory2_mac_backend_t *b) {
    if (!b) return DORY2_ERR_INVALID_ARG;
    pthread_mutex_lock(&b->mu);
    if (!b->offloaded) { pthread_mutex_unlock(&b->mu); return DORY2_OK; }
    for (uint32_t i = 0u; i < b->n_shard_bufs; ++i) {
        if (b->shard_bufs[i].base_ptr && b->shard_bufs[i].page_len > b->shard_bufs[i].payload_off) {
            uint8_t *pay = (uint8_t *)b->shard_bufs[i].base_ptr + b->shard_bufs[i].payload_off;
            size_t plen = b->shard_bufs[i].page_len - b->shard_bufs[i].payload_off;
            dory2_metal_onload_region(b->shard_bufs[i].fd, b->shard_bufs[i].payload_off, pay, plen, false);
        }
    }
    dory2_status_t st = wrap_shards_nocopy(b);
    if (st == DORY2_OK) st = bind_model_and_alloc_pools(b, true);
    if (st == DORY2_OK) b->offloaded = false;
    refresh_host_metrics(b);
    pthread_mutex_unlock(&b->mu);
    return st;
}

bool dory2_mac_backend_is_offloaded(const dory2_mac_backend_t *b) {
    return b ? b->offloaded : true;
}

void dory2_mac_backend_kv_stats(const dory2_mac_backend_t *b, dory2_kv_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (b && b->kv_pool) dory2_kv_pool_get_stats(b->kv_pool, out);
}

uint32_t dory2_mac_backend_snapshot_slots(const dory2_mac_backend_t *b, dory2_slot_info_t *out, uint32_t cap) {
    if (!b || !out || cap == 0u) return 0u;
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < b->max_slots && n < cap; ++i) {
        dory2_slot_info_t *si = &out[n++];
        memset(si, 0, sizeof(*si));
        si->slot_id = i;
        if (b->live_slots && i < b->n_live_slots) {
            const d2_batch_slot_t *sl = &b->live_slots[i];
            si->active = sl->active;
            si->priority = sl->priority;
            si->state = sl->active ? (sl->prefilling ? 1u : 2u) : 0u;
            si->loops = sl->loops;
            si->prompt_tokens = sl->prompt_len;
            si->cached_tokens = sl->cached_tokens;
            si->decoded_tokens = sl->n_gen;
            si->kv_len = (uint32_t)(sl->pos > 0 ? sl->pos : 0);
        }
    }
    return n;
}

static const dory2_tokenizer_t *op_get_tok(void *ctx) { return ((dory2_mac_backend_t *)ctx)->tok; }
static const dory2_geom_t *op_get_geom(void *ctx) { return &((dory2_mac_backend_t *)ctx)->geom; }
static dory2_metrics_t *op_get_metrics(void *ctx) {
    dory2_mac_backend_t *b = (dory2_mac_backend_t *)ctx;
    if (b) refresh_host_metrics(b);
    return b ? b->metrics : NULL;
}
static dory2_status_t op_health(void *ctx) {
    dory2_mac_backend_t *b = (dory2_mac_backend_t *)ctx;
    return (b && !b->offloaded) ? DORY2_OK : DORY2_ERR_OFFLOADED;
}
static dory2_status_t op_offload(void *ctx) { return dory2_mac_backend_offload((dory2_mac_backend_t *)ctx); }
static dory2_status_t op_onload(void *ctx) { return dory2_mac_backend_onload((dory2_mac_backend_t *)ctx); }
static void op_reset_metrics(void *ctx) {
    dory2_mac_backend_t *b = (dory2_mac_backend_t *)ctx;
    if (!b) return;
    if (b->metrics) dory2_metrics_reset(b->metrics);
    if (b->kv_pool) dory2_kv_pool_reset_stats(b->kv_pool);
    b->singleflight_hits = 0u;
    dory2_spec_metrics_reset(&b->spec_metrics, b->cfg.spec_method);
    refresh_host_metrics(b);
}
static uint32_t op_get_slots(void *ctx, dory2_slot_info_t *out, uint32_t cap) {
    return dory2_mac_backend_snapshot_slots((const dory2_mac_backend_t *)ctx, out, cap);
}
static uint32_t op_get_lora_count(void *ctx) {
    const dory2_mac_backend_t *b = (const dory2_mac_backend_t *)ctx;
    return b ? b->n_loras : 0u;
}
static const char *op_get_lora_name(void *ctx, uint32_t idx) {
    const dory2_mac_backend_t *b = (const dory2_mac_backend_t *)ctx;
    return (b && idx < b->n_loras) ? b->lora_names[idx] : NULL;
}

void dory2_mac_backend_ops(dory2_mac_backend_t *b, dory2_backend_ops_t *out_ops) {
    if (!out_ops) return;
    memset(out_ops, 0, sizeof(*out_ops));
    out_ops->generate       = op_generate;
    out_ops->get_tokenizer  = op_get_tok;
    out_ops->get_geom       = op_get_geom;
    out_ops->get_metrics    = op_get_metrics;
    out_ops->health         = op_health;
    out_ops->offload        = op_offload;
    out_ops->onload         = op_onload;
    out_ops->reset_metrics  = op_reset_metrics;
    out_ops->get_slots      = op_get_slots;
    out_ops->get_lora_count = op_get_lora_count;
    out_ops->get_lora_name  = op_get_lora_name;
    out_ops->generate_batch = (dory2_status_t (*)(void *, const dory2_gen_request_t *, size_t, dory2_token_cb_t *, void **, dory2_gen_stats_t *))dory2_mac_generate_batch;
    out_ops->concurrent_generate = (b && b->sched_running && b->cfg.spec_method == DORY2_SPEC_NONE);
}

const dory2_spec_metrics_t *dory2_mac_backend_spec_metrics(const dory2_mac_backend_t *b) {
    return b ? &b->spec_metrics : NULL;
}
uint32_t dory2_mac_backend_max_slots(const dory2_mac_backend_t *b) { return b ? b->max_slots : 0u; }
uint32_t dory2_mac_backend_max_ctx(const dory2_mac_backend_t *b)   { return b ? b->max_ctx : 0u; }

dory2_status_t dory2_mac_generate_batch(dory2_mac_backend_t *b, const dory2_gen_request_t *reqs,
                                        size_t n_reqs, dory2_token_cb_t *cbs, void **cb_ctxs,
                                        dory2_gen_stats_t *out_stats) {
    if (!b || !reqs || n_reqs == 0u || !out_stats) return DORY2_ERR_INVALID_ARG;
    if (n_reqs == 1u) return op_generate(b, &reqs[0], cbs ? cbs[0] : NULL, cb_ctxs ? cb_ctxs[0] : NULL, &out_stats[0]);
    if (n_reqs > b->max_slots) return DORY2_ERR_CAPACITY;

    pthread_mutex_lock(&b->mu);
    if (b->offloaded) { pthread_mutex_unlock(&b->mu); return DORY2_ERR_OFFLOADED; }

    const uint32_t V = b->geom.vocab_size;
    const uint32_t LM = b->max_logits_m;
    const size_t B = n_reqs;
    d2_batch_slot_t *slots = (d2_batch_slot_t *)calloc(B, sizeof(*slots));
    float *logits_row = (float *)malloc((size_t)V * sizeof(float));
    float *scratch_p = (float *)malloc((size_t)V * sizeof(float));
    uint32_t *grp_idx = (uint32_t *)malloc((size_t)LM * sizeof(*grp_idx));
    uint32_t *grp_sids = (uint32_t *)malloc((size_t)LM * sizeof(*grp_sids));
    uint32_t *grp_kvl = (uint32_t *)malloc((size_t)LM * sizeof(*grp_kvl));
    uint32_t *grp_loops_arr = (uint32_t *)malloc((size_t)LM * sizeof(*grp_loops_arr));
    dory2_token_t *grp_toks = (dory2_token_t *)malloc((size_t)LM * sizeof(*grp_toks));
    int32_t *grp_pos = (int32_t *)malloc((size_t)LM * sizeof(*grp_pos));
    dory2_token_t *nxt = (dory2_token_t *)malloc((size_t)LM * sizeof(*nxt));
    d2_sh_sample_cfg_t *scfg = (d2_sh_sample_cfg_t *)malloc((size_t)LM * sizeof(*scfg));
    float *probs = (float *)malloc((size_t)LM * sizeof(*probs));
    dory2_status_t st = DORY2_OK;
    if (!slots || !logits_row || !scratch_p || !grp_idx || !grp_sids || !grp_kvl || !grp_loops_arr ||
        !grp_toks || !grp_pos || !nxt || !scfg || !probs) { st = DORY2_ERR_NOMEM; goto cleanup; }

    for (size_t i = 0u; i < B; ++i) {
        memset(&out_stats[i], 0, sizeof(out_stats[i]));
        if (!reqs[i].prompt_toks || reqs[i].prompt_len == 0u || reqs[i].prompt_len >= b->max_ctx) {
            st = DORY2_ERR_INVALID_ARG; goto cleanup;
        }
        d2_batch_slot_t *sl = &slots[i];
        sl->slot_id = (uint32_t)i;
        st = resolve_req_lora_id(b, &reqs[i], &sl->lora_id);
        if (st != DORY2_OK) goto cleanup;
        d2_sched_req_t *sr = (d2_sched_req_t *)calloc(1u, sizeof(*sr));
        if (!sr) { st = DORY2_ERR_NOMEM; goto cleanup; }
        sr->req = &reqs[i]; sr->cb = cbs ? cbs[i] : NULL; sr->cb_ctx = cb_ctxs ? cb_ctxs[i] : NULL; sr->out_stats = &out_stats[i];
        sl->sr = sr;
        bool b_want_dyn = (b->router != NULL) &&
                          (reqs[i].dynamic_loops || (b->cfg.dynamic_loops && reqs[i].loops_override == 0u));
        sl->loops = reqs[i].loops_override ? reqs[i].loops_override : b->cfg.loops;
        if (!b_want_dyn && (sl->loops < 1u || sl->loops > b->cfg.loops)) { st = DORY2_ERR_INVALID_ARG; goto cleanup; }
        sl->priority = reqs[i].priority;
        sl->sc = reqs[i].sampling;
        sl->sc.think_budget = 0u;
        dory2_rng_seed(&sl->rng, sl->sc.seed ? sl->sc.seed : (UINT64_C(0x13579BDF) + i * 2654435761u));
        sl->hist = (dory2_token_t *)malloc((size_t)b->max_ctx * sizeof(dory2_token_t));
        if (!sl->hist) { st = DORY2_ERR_NOMEM; goto cleanup; }

        dory2_kv_pool_set_slot_namespace(b->kv_pool, sl->slot_id, slot_ns_hash(b, sl->lora_id, sl->loops));
        dory2_kv_pool_release_slot(b->kv_pool, sl->slot_id);
        reset_gdp_slot(b, sl->slot_id);
        st = dory2_kv_pool_alloc_range(b->kv_pool, sl->slot_id, 0, (uint32_t)reqs[i].prompt_len);
        if (st != DORY2_OK) goto cleanup;

        double t_pf0 = dory2_now_ms();
        bool b_hard_pinned = false;
        if (b_want_dyn) {
            dory2_router_pin_reason_t pin = DORY2_PIN_NONE;
            if (dory2_router_is_hard_pinned(b->router, (uint32_t)reqs[i].prompt_len, reqs[i].is_compaction_turn, &pin)) {
                dory2_router_decision_t dec;
                (void)dory2_router_decide(b->router, NULL, (uint32_t)reqs[i].prompt_len,
                                          reqs[i].is_compaction_turn, true, false, b->cfg.loops, &dec);
                sl->loops = dec.k_turn;
                sl->router_used = true;
                sl->router_score = dec.s_prompt;
                sl->router_pin_reason = (uint32_t)dec.pin_reason;
                b_hard_pinned = true;
            }
        }
        if (b_want_dyn && !b_hard_pinned && reqs[i].prompt_len <= b->max_m) {
            uint32_t ch = (uint32_t)reqs[i].prompt_len;
            for (uint32_t k = 0u; k < ch; ++k) { b->host_pos_arr[k] = (int32_t)k; b->host_kvl_arr[k] = ch; }
            d2_dyn_route_hook_t hook;
            memset(&hook, 0, sizeof(hook));
            hook.prompt_len = ch;
            hook.is_compaction_turn = reqs[i].is_compaction_turn;
            hook.turn_meta = req_to_router_turn_meta(&reqs[i]);
            hook.allow_direct_k2 = true;
            hook.loop_draft_available = false;
            st = run_forward_exec_ex(b, reqs[i].prompt_toks, b->host_pos_arr, &sl->slot_id, b->host_kvl_arr,
                                     1u, ch, b->cfg.loops, sl->lora_id, false, false, 0u, 0u, logits_row, NULL, NULL, NULL, NULL,
                                     D2_PHASE_FULL, NULL, &hook);
            if (st != DORY2_OK) goto cleanup;
            sl->loops = hook.decision.k_turn;
            sl->router_used = true;
            sl->router_score = hook.decision.s_prompt;
            sl->router_pin_reason = (uint32_t)hook.decision.pin_reason;
            sl->router_ms = hook.decision.router_ms;
            dory2_kv_pool_set_slot_namespace(b->kv_pool, sl->slot_id, slot_ns_hash(b, sl->lora_id, sl->loops));
            (void)dory2_kv_pool_commit_tokens(b->kv_pool, sl->slot_id, reqs[i].prompt_toks, 0, ch);
        } else if (b_want_dyn && !b_hard_pinned) {
            /* Multi-chunk dynamic prompt (max_m < P < hard_pin): Pass 1 Prelude + streaming router -> Pass 2 Core+Coda. */
            const uint32_t H = b->geom.hidden_size;
            float *h13_all = (float *)malloc(reqs[i].prompt_len * H * sizeof(float));
            if (!h13_all) { st = DORY2_ERR_NOMEM; goto cleanup; }
            dory2_router_turn_meta_t tmeta = req_to_router_turn_meta(&reqs[i]);
            uint32_t t_start = (tmeta.turn_start_idx < (uint32_t)reqs[i].prompt_len)
                             ? tmeta.turn_start_idx : ((uint32_t)reqs[i].prompt_len - 1u);
            dory2_router_stream_t rstream;
            dory2_router_stream_init_ex(&rstream, b->router, t_start);
            uint32_t exact_win = dory2_router_exact_window(b->router);
            uint32_t route_start = (reqs[i].prompt_len > exact_win) ? ((uint32_t)reqs[i].prompt_len - exact_win) : 0u;
            double rt_ms_acc = 0.0;
            size_t done = 0u;
            while (done < reqs[i].prompt_len && st == DORY2_OK) {
                uint32_t ch = (uint32_t)((reqs[i].prompt_len - done > b->max_m) ? b->max_m : (reqs[i].prompt_len - done));
                for (uint32_t k = 0u; k < ch; ++k) { b->host_pos_arr[k] = (int32_t)(done + k); b->host_kvl_arr[k] = (uint32_t)(done + ch); }
                st = run_forward_exec_ex(b, reqs[i].prompt_toks + done, b->host_pos_arr, &sl->slot_id, b->host_kvl_arr,
                                         1u, ch, b->cfg.loops, sl->lora_id, false, false, 0u, 0u, NULL, NULL, NULL, NULL, NULL,
                                         D2_PHASE_PRELUDE_ONLY, NULL, NULL);
                if (st == DORY2_OK) {
                    const float *h13_ptr = (const float *)dory2_metal_buf_ptr(b->s_h_in);
                    memcpy(h13_all + done * H, h13_ptr, (size_t)ch * H * sizeof(float));
                    if (done + ch > route_start) {
                        uint32_t local_off = (route_start > done) ? (uint32_t)(route_start - done) : 0u;
                        double t_r0 = dory2_now_ms();
                        st = dory2_router_stream_feed(b->router, &rstream,
                                                      h13_ptr + (size_t)local_off * H,
                                                      ch - local_off, NULL, NULL);
                        rt_ms_acc += dory2_now_ms() - t_r0;
                    }
                }
                done += ch;
            }
            if (st == DORY2_OK) {
                dory2_router_score_out_t rscore;
                dory2_router_decision_t rdec;
                double t_rf0 = dory2_now_ms();
                st = dory2_router_stream_finish_ex(b->router, &rstream, &tmeta, &rscore);
                if (st == DORY2_OK) {
                    st = dory2_router_decide_ex(b->router, &rscore, (uint32_t)reqs[i].prompt_len,
                                                reqs[i].is_compaction_turn, &tmeta,
                                                true, false, b->cfg.loops, &rdec);
                }
                rt_ms_acc += dory2_now_ms() - t_rf0;
                if (st == DORY2_OK) {
                    sl->loops = rdec.k_turn;
                    sl->router_used = true;
                    sl->router_score = rdec.s_prompt;
                    sl->router_pin_reason = (uint32_t)rdec.pin_reason;
                    sl->router_ms = rt_ms_acc;
                    dory2_kv_pool_set_slot_namespace(b->kv_pool, sl->slot_id, slot_ns_hash(b, sl->lora_id, sl->loops));
                }
            }
            done = 0u;
            while (done < reqs[i].prompt_len && st == DORY2_OK) {
                uint32_t ch = (uint32_t)((reqs[i].prompt_len - done > b->max_m) ? b->max_m : (reqs[i].prompt_len - done));
                bool last = (done + ch == reqs[i].prompt_len);
                for (uint32_t k = 0u; k < ch; ++k) { b->host_pos_arr[k] = (int32_t)(done + k); b->host_kvl_arr[k] = (uint32_t)(done + ch); }
                st = run_forward_exec_ex(b, reqs[i].prompt_toks + done, b->host_pos_arr, &sl->slot_id, b->host_kvl_arr,
                                         1u, ch, sl->loops, sl->lora_id, false, false, 0u, 0u,
                                         last ? logits_row : NULL, NULL, NULL, NULL, NULL,
                                         D2_PHASE_CORE_CODA_FROM_H13, h13_all + done * H, NULL);
                if (st == DORY2_OK) {
                    (void)dory2_kv_pool_commit_tokens(b->kv_pool, sl->slot_id, reqs[i].prompt_toks + done, (int32_t)done, ch);
                }
                done += ch;
            }
            free(h13_all);
            if (st != DORY2_OK) goto cleanup;
        } else {
            size_t done = 0u;
            while (done < reqs[i].prompt_len) {
                uint32_t ch = (uint32_t)((reqs[i].prompt_len - done > b->max_m) ? b->max_m : (reqs[i].prompt_len - done));
                bool last = (done + ch == reqs[i].prompt_len);
                for (uint32_t k = 0u; k < ch; ++k) { b->host_pos_arr[k] = (int32_t)(done + k); b->host_kvl_arr[k] = (uint32_t)(done + ch); }
                st = run_forward_exec(b, reqs[i].prompt_toks + done, b->host_pos_arr, &sl->slot_id, b->host_kvl_arr,
                                      1u, ch, sl->loops, sl->lora_id, false, false, 0u, 0u, last ? logits_row : NULL, NULL, NULL, NULL, NULL);
                if (st != DORY2_OK) goto cleanup;
                (void)dory2_kv_pool_commit_tokens(b->kv_pool, sl->slot_id, reqs[i].prompt_toks + done, (int32_t)done, ch);
                done += ch;
            }
        }
        double pf_s = (dory2_now_ms() - t_pf0) * 1e-3;
        sl->sr->out_stats->prompt_tokens = (uint32_t)reqs[i].prompt_len;
        sl->sr->out_stats->prefill_s = pf_s;
        sl->sr->out_stats->finish_reason = "length";
        sl->sr->out_stats->routed_loops = sl->loops;
        sl->sr->out_stats->router_score = sl->router_score;
        sl->sr->out_stats->router_used = sl->router_used;
        sl->sr->out_stats->router_pin_reason = sl->router_pin_reason;
        sl->sr->out_stats->router_ms = sl->router_ms;
        dory2_metrics_record_prefill(b->metrics, (uint64_t)reqs[i].prompt_len, 0u, pf_s);
        sl->cur = dory2_sample_logits(logits_row, V, &sl->sc, &sl->rng, &sl->cur_prob, scratch_p);
        sl->pos = (int32_t)reqs[i].prompt_len;
        sl->t_dec0 = dory2_now_ms();
        sl->active = true;
        dory2_sdl_slot_init(&sl->sdl, b->cfg.sdl_mode, b->sdl_think_close_id);
        sl->sdl_pending_transfer = 0u;
    }

    size_t rr_cursor = 0u;
    for (;;) {
        uint32_t n_act = 0u;
        bool has_grp_lora = false;
        int32_t grp_lora = -1;
        bool all_greedy = true;
        size_t start_rr = rr_cursor % B;
        size_t next_rr = start_rr;
        bool found_skipped = false;
        size_t first_skipped = start_rr;

        for (size_t off = 0u; off < B; ++off) {
            size_t i = (start_rr + off) % B;
            d2_batch_slot_t *sl = &slots[i];
            if (!sl->active) continue;
            if ((uint32_t)sl->pos >= b->max_ctx || (sl->sr->req->max_tokens_opt != 0u && sl->n_gen >= sl->sr->req->max_tokens_opt)) {
                sl->active = false;
                sl->sr->out_stats->completion_tokens = sl->n_gen;
                sl->sr->out_stats->decode_s = (dory2_now_ms() - sl->t_dec0) * 1e-3;
                dory2_kv_pool_release_slot(b->kv_pool, sl->slot_id);
                if (sl->sr->req->on_done) sl->sr->req->on_done(sl->sr->req->on_done_ctx, DORY2_OK, sl->sr->out_stats);
                continue;
            }
            if (sl->sr->req->cancel_flag && *sl->sr->req->cancel_flag) {
                sl->sr->out_stats->finish_reason = "cancelled";
                sl->active = false;
                sl->sr->out_stats->completion_tokens = sl->n_gen;
                sl->sr->out_stats->decode_s = (dory2_now_ms() - sl->t_dec0) * 1e-3;
                dory2_kv_pool_release_slot(b->kv_pool, sl->slot_id);
                if (sl->sr->req->on_done) sl->sr->req->on_done(sl->sr->req->on_done_ctx, DORY2_OK, sl->sr->out_stats);
                continue;
            }
            if (has_grp_lora && sl->lora_id != grp_lora) {
                if (!found_skipped) { first_skipped = i; found_skipped = true; }
                continue;
            }
            if (n_act >= LM) {
                if (!found_skipped) { first_skipped = i; found_skipped = true; }
                continue;
            }
            sl->hist[sl->n_gen++] = sl->cur;
            uint32_t sdl_drop = dory2_sdl_slot_on_token(&sl->sdl, sl->cur, &sl->loops);
            if (sdl_drop > 0u) sl->sdl_pending_transfer = sdl_drop;
            bool is_eos = dory2_geom_is_eos(&b->geom, sl->cur);
            size_t lp = 0u, lr = 0u;
            bool is_loop = dory2_detect_repetition_loop(sl->hist, sl->n_gen, &lp, &lr);
            dory2_gen_token_ev_t ev = { sl->cur, (sl->cur_prob > 0.0f) ? logf(sl->cur_prob) : 0.0f, is_eos, is_loop };
            if (sl->sr->cb && !sl->sr->cb(sl->sr->cb_ctx, &ev)) { sl->sr->out_stats->finish_reason = "cancelled"; sl->active = false; }
            else if (is_eos) { sl->sr->out_stats->finish_reason = "stop"; sl->active = false; }
            else if (is_loop) { sl->sr->out_stats->finish_reason = "loop_stop"; dory2_metrics_record_loop_stop(b->metrics); sl->active = false; }
            else if (sl->sr->req->max_tokens_opt != 0u && sl->n_gen >= sl->sr->req->max_tokens_opt) sl->active = false;
            if (!sl->active) {
                sl->sr->out_stats->completion_tokens = sl->n_gen;
                sl->sr->out_stats->decode_s = (dory2_now_ms() - sl->t_dec0) * 1e-3;
                dory2_sdl_slot_fill_stats(&sl->sdl, sl->sr->out_stats);
                dory2_kv_pool_release_slot(b->kv_pool, sl->slot_id);
                if (sl->sr->req->on_done) sl->sr->req->on_done(sl->sr->req->on_done_ctx, DORY2_OK, sl->sr->out_stats);
                continue;
            }
            if (!has_grp_lora) { has_grp_lora = true; grp_lora = sl->lora_id; }
            if (sl->lora_id == grp_lora && n_act < LM) {
                if (sl->sdl_pending_transfer > 0u) {
                    sdl_transfer_deep_anchor(b, sl->slot_id, sl->lora_id, sl->sdl_pending_transfer);
                    sl->sdl_pending_transfer = 0u;
                }
                st = dory2_kv_pool_alloc_range(b->kv_pool, sl->slot_id, sl->pos, 1u);
                if (st != DORY2_OK) goto cleanup;
                grp_idx[n_act] = (uint32_t)i; grp_toks[n_act] = sl->cur; grp_pos[n_act] = sl->pos;
                grp_sids[n_act] = sl->slot_id; grp_kvl[n_act] = (uint32_t)(sl->pos + 1);
                grp_loops_arr[n_act] = sl->loops;
                if (sl->sc.temperature > 0.0f) all_greedy = false;
                n_act++;
                next_rr = (i + 1u) % B;
            } else if (!found_skipped) {
                first_skipped = i;
                found_skipped = true;
            }
        }
        rr_cursor = found_skipped ? first_skipped : next_rr;
        if (n_act == 0u) break;

        /* Stable insertion-sort descending by loops so Core loop t runs on contiguous prefix [0..M_t). */
        for (uint32_t gi = 1u; gi < n_act; ++gi) {
            uint32_t ki = grp_idx[gi], ks = grp_sids[gi], kk = grp_kvl[gi], kl = grp_loops_arr[gi];
            dory2_token_t kt = grp_toks[gi];
            int32_t kp = grp_pos[gi];
            uint32_t gj = gi;
            while (gj > 0u && grp_loops_arr[gj - 1u] < kl) {
                grp_idx[gj] = grp_idx[gj - 1u];
                grp_toks[gj] = grp_toks[gj - 1u];
                grp_pos[gj] = grp_pos[gj - 1u];
                grp_sids[gj] = grp_sids[gj - 1u];
                grp_kvl[gj] = grp_kvl[gj - 1u];
                grp_loops_arr[gj] = grp_loops_arr[gj - 1u];
                gj--;
            }
            grp_idx[gj] = ki; grp_toks[gj] = kt; grp_pos[gj] = kp;
            grp_sids[gj] = ks; grp_kvl[gj] = kk; grp_loops_arr[gj] = kl;
        }

        double t_bstep0 = dory2_now_ms();
        if (all_greedy) {
            st = run_forward_exec_mixed(b, grp_toks, grp_pos, grp_sids, grp_kvl, grp_loops_arr, n_act, 1u,
                                        grp_lora, false, true, 0u, 0u, NULL, nxt, NULL, NULL, NULL);
        } else {
            for (uint32_t g = 0u; g < n_act; ++g) {
                d2_batch_slot_t *sl = &slots[grp_idx[g]];
                scfg[g].inv_temp = (sl->sc.temperature > 0.0f) ? (1.0f / sl->sc.temperature) : 0.0f;
                scfg[g].top_p    = (sl->sc.top_p > 0.0f && sl->sc.top_p <= 1.0f) ? sl->sc.top_p : 1.0f;
                scfg[g].min_p    = (sl->sc.min_p > 0.0f) ? sl->sc.min_p : 0.0f;
                scfg[g].top_k    = sl->sc.top_k;
                scfg[g].seed_lo  = dory2_rng_u32(&sl->rng);
                scfg[g].seed_hi  = dory2_rng_u32(&sl->rng);
                scfg[g]._p0 = scfg[g]._p1 = 0u;
            }
            st = run_forward_exec_mixed(b, grp_toks, grp_pos, grp_sids, grp_kvl, grp_loops_arr, n_act, 1u,
                                        grp_lora, false, true, 0u, 0u, NULL, nxt, scfg, probs, NULL);
            if (st == DORY2_OK) for (uint32_t g = 0u; g < n_act; ++g) slots[grp_idx[g]].cur_prob = probs[g];
        }
        if (st != DORY2_OK) goto cleanup;
        for (uint32_t g = 0u; g < n_act; ++g) {
            d2_batch_slot_t *sl = &slots[grp_idx[g]];
            (void)dory2_kv_pool_commit_tokens(b->kv_pool, sl->slot_id, &sl->hist[sl->n_gen - 1u], sl->pos, 1u);
            sl->pos++; sl->cur = nxt[g];
            if (all_greedy) sl->cur_prob = 1.0f;
        }
        dory2_metrics_record_decode(b->metrics, n_act, (dory2_now_ms() - t_bstep0) * 1e-3);
    }

cleanup:
    if (slots) {
        for (size_t i = 0u; i < B; ++i) {
            dory2_kv_pool_release_slot(b->kv_pool, (uint32_t)i);
            free(slots[i].hist);
            free(slots[i].sr);
        }
        free(slots);
    }
    free(logits_row); free(scratch_p);
    free(grp_idx); free(grp_sids); free(grp_kvl); free(grp_loops_arr);
    free(grp_toks); free(grp_pos); free(nxt); free(scfg); free(probs);
    pthread_mutex_unlock(&b->mu);
    return st;
}
