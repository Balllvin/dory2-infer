#ifndef DORY2_SPEC_H
#define DORY2_SPEC_H

#include "dory2_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Speculative decoding contracts (isolated metrics & state per engine)
 * Supports native loop_draft, Ngram/suffix, Floodgates/LoopMax, LoopCD,
 * and BrainSpa external drafter plugin hooks (SoloSpec / DFlash2 / MTP / EAGLE).
 * -------------------------------------------------------------------------- */

#define DORY2_SPEC_MAX_TREE_NODES       64u /* uint64_t ancestor masks */
#define DORY2_SPEC_DEFAULT_PATIENCE     4u
#define DORY2_SPEC_MAX_NGRAM_ORDER      16u
#define DORY2_SPEC_DEFAULT_NGRAM_ORDER  8u
#define DORY2_SPEC_MAX_CANDS_STACK      256u
#define DORY2_SPEC_LOOPCACHE_MAX_LAYERS 64u

typedef enum dory2_spec_method {
    DORY2_SPEC_NONE       = 0,
    DORY2_SPEC_LOOP_DRAFT = 1, /* Draft at draft_loops (< loops), verify at loops */
    DORY2_SPEC_SOLOSPEC   = 2, /* SoloSpec LoRA (+ optional LiteTree reranker) */
    DORY2_SPEC_DFLASH     = 3, /* DFlash block drafter */
    DORY2_SPEC_MTP        = 4, /* Multi-Token Prediction head */
    DORY2_SPEC_EAGLE      = 5, /* EAGLE-style draft head */
    DORY2_SPEC_NGRAM      = 6, /* Pure-C suffix / n-gram drafter */
    DORY2_SPEC_FLOODGATES = 7, /* Looped spec-dec Floodgates (adapter-gated) */
    DORY2_SPEC_LOOPMAX    = 8  /* Looped spec-dec LoopMax */
} dory2_spec_method_t;

const char *dory2_spec_method_name(dory2_spec_method_t m);

typedef enum dory2_loopcd_mode {
    DORY2_LOOPCD_OFF    = 0,
    DORY2_LOOPCD_LOGITS = 1, /* z' = z_R + omega * (z_R - z_1) */
    DORY2_LOOPCD_HIDDEN = 2  /* h' = h_R + omega * (h_R - h_1) */
} dory2_loopcd_mode_t;

typedef struct dory2_loopcd_cfg {
    bool                enabled;     /* MUST default false */
    dory2_loopcd_mode_t mode;
    float               omega;       /* contrast weight (default 0.0f) */
    uint32_t            early_loop;  /* default 1 */
    uint32_t            final_loop;  /* 0 = active target loops K */
} dory2_loopcd_cfg_t;

typedef struct dory2_loopcache_cfg {
    bool     enabled;                   /* default false */
    uint64_t per_loop_layer_mask;       /* bit i = retain independent per-loop KV at layer i */
    uint32_t cycle_planes;              /* cyclic plane count for non-masked layers (1..K) */
    bool     exact_verify;              /* default true (lossless) */
    bool     allow_lossy_shared_verify; /* default false (APPROXIMATE if true) */
} dory2_loopcache_cfg_t;

typedef struct dory2_floodgates_cfg {
    bool        enabled;
    uint32_t    block_size;     /* parallel mask suffix size (e.g. 8) */
    uint32_t    draft_loops;    /* default 1 */
    float       conf_threshold; /* confidence-filtered verify gate */
    const char *adapter_path;   /* NULL -> DORY2_ERR_NOT_FOUND */
} dory2_floodgates_cfg_t;

typedef struct dory2_spec_cfg {
    dory2_spec_method_t method;
    uint32_t            draft_loops;      /* loop_draft default: 1 */
    uint32_t            num_spec_tokens;  /* default: 3 (verify batch = K+1) */
    float               p_min;            /* confidence early-stop; 0.0f disables */
    uint32_t            min_patience;     /* EMA backoff patience rounds (default >= 4) */
    uint32_t            reprobe_interval; /* steps before re-probing after skip (default 16) */
    const char         *drafter_path;     /* NULL for none/loop_draft/ngram */
    bool                tree_enabled;
    uint32_t            max_tree_nodes;   /* <= 64 */
} dory2_spec_cfg_t;

/* Strictly per-engine isolated metrics (never merge across methods) */
typedef struct dory2_spec_metrics {
    dory2_spec_method_t method;
    uint64_t            rounds;
    uint64_t            rounds_skipped;
    uint64_t            tokens_drafted;
    uint64_t            tokens_accepted;
    uint64_t            early_stops;
    double              draft_s;
    double              verify_s;
    double              rollback_s;
} dory2_spec_metrics_t;

void   dory2_spec_metrics_reset(dory2_spec_metrics_t *m, dory2_spec_method_t method);
double dory2_spec_metrics_accept_rate(const dory2_spec_metrics_t *m);
double dory2_spec_metrics_avg_draft_len(const dory2_spec_metrics_t *m);

/* Per-slot generation & widened conv rollback state for loop_draft / DFlash2 / SoloSpec */
typedef struct dory2_spec_slot_state {
    dory2_pos_t   kv_len;
    dory2_pos_t   kv_start;          /* >= kv_len excludes stale pre-resume KV */
    uint64_t      kv_gen;            /* monotonic generation counter */
    uint32_t      conv_window_width; /* 3 + gamma */
    uint32_t      accepted_offset;   /* slice start for chain_slot seed */
    dory2_token_t anchor_tok;
    bool          anchor_valid;
    float         p_min;             /* per-slot override; < 0 inherits default */
    float         ema_accept;
    float         ema_mat;           /* EMA of (accepted + 1) */
    uint32_t      rounds_obs;
    uint32_t      low_rounds;
    uint32_t      skip_remaining;
    bool          ema_init;
} dory2_spec_slot_state_t;

/* Concurrency-aware EMA-MAT controller (scar-tissue safe!) */
typedef struct dory2_spec_ctrl {
    float                   default_p_min;
    float                   ema_alpha;
    float                   breakeven_accept;    /* fallback when draft_s/verify_s unmeasured */
    uint32_t                patience;            /* clamped >= 4 */
    uint32_t                reprobe_interval;
    uint32_t                ridge_computed_rows; /* 0 = disabled/auto; skip when C*(gamma+1) > ridge */
    float                   ema_draft_s;
    float                   ema_verify_s;
    dory2_spec_slot_state_t slots[DORY2_MAX_SLOTS];
    uint64_t                kv_gen_seq;
} dory2_spec_ctrl_t;

void dory2_spec_ctrl_init(dory2_spec_ctrl_t *c, float p_min, float breakeven, uint32_t patience, uint32_t reprobe_interval);
void dory2_spec_ctrl_set_p_min(dory2_spec_ctrl_t *c, float new_p_min); /* no-op if |diff| <= 1e-6f */
bool dory2_spec_ctrl_should_draft(dory2_spec_ctrl_t *c);
void dory2_spec_ctrl_record_round(dory2_spec_ctrl_t *c, uint32_t drafted, uint32_t accepted);

void dory2_spec_ctrl_slot_reset(dory2_spec_ctrl_t *c, dory2_slot_id_t slot);
void dory2_spec_ctrl_set_slot_p_min(dory2_spec_ctrl_t *c, dory2_slot_id_t slot, float new_p_min);
void dory2_spec_ctrl_set_slot_kv_state(dory2_spec_ctrl_t *c, dory2_slot_id_t slot,
                                       dory2_pos_t kv_len, dory2_pos_t kv_start, uint32_t conv_window_width);
bool dory2_spec_ctrl_should_draft_ex(dory2_spec_ctrl_t *c, dory2_slot_id_t slot,
                                     uint32_t active_batch, uint32_t n_draft, uint32_t prio_cap);
void dory2_spec_ctrl_record_round_ex(dory2_spec_ctrl_t *c, dory2_slot_id_t slot,
                                     uint32_t drafted, uint32_t accepted,
                                     double draft_s, double verify_s);
/* Pick optimal draft length g* in [1..g_cap] from EMA accept rate & measured step costs.
 * If t_m1_s / v_slope_s / t_rb_s <= 0, falls back to ema_verify_s / defaults inside ctrl. */
uint32_t dory2_spec_ctrl_pick_gamma(const dory2_spec_ctrl_t *c, dory2_slot_id_t slot,
                                    uint32_t g_cap, double t_m1_s, double v_slope_s, double t_rb_s);

/* Ngram / suffix drafter (pure C11, zero GPU VRAM) */
typedef struct dory2_ngram_cfg {
    uint32_t max_order;            /* default 8, <= 16 */
    uint32_t min_order;            /* default 2 */
    uint32_t max_draft_tokens;     /* cap per round */
    uint32_t max_history_per_slot; /* default 32768 tokens */
    uint32_t max_shared_tokens;    /* 0 disables cross-request mining */
} dory2_ngram_cfg_t;

typedef struct dory2_ngram_ctx dory2_ngram_ctx_t;

dory2_status_t dory2_ngram_create(dory2_ngram_ctx_t **out, const dory2_ngram_cfg_t *cfg);
void           dory2_ngram_destroy(dory2_ngram_ctx_t *ng);
void           dory2_ngram_slot_reset(dory2_ngram_ctx_t *ng, dory2_slot_id_t slot);
dory2_status_t dory2_ngram_ingest(dory2_ngram_ctx_t *ng, dory2_slot_id_t slot,
                                  const dory2_token_t *toks, size_t n_toks, bool add_shared);
uint32_t       dory2_ngram_draft(const dory2_ngram_ctx_t *ng, dory2_slot_id_t slot,
                                 const dory2_token_t *recent, size_t n_recent,
                                 dory2_token_t *out_toks, uint32_t max_draft);

/* LoopCD pure-C helpers (OFF by default) */
dory2_loopcd_cfg_t dory2_loopcd_default(void);
dory2_status_t     dory2_loopcd_apply_f32(const dory2_loopcd_cfg_t *cfg,
                                          const float *early_vec, const float *final_vec,
                                          uint32_t n, float *out_vec);

/* External drafter plugin ABI (SoloSpec / DFlash2 / Floodgates / MTP / EAGLE) */
typedef struct dory2_drafter_meta {
    dory2_spec_method_t method;
    uint32_t n_layers;
    uint32_t n_embd;
    uint32_t block_size;
    uint32_t top_k;
    uint32_t lora_rank;
    int32_t  mask_token_id;
    uint64_t target_tap_mask;
    uint64_t weight_bytes;
    bool     has_litetree;
    bool     is_approximate;
} dory2_drafter_meta_t;

typedef struct dory2_spec_drafter_ops {
    const char *name;
    dory2_status_t (*load)(void **out_ctx, const dory2_spec_cfg_t *cfg,
                           const dory2_geom_t *geom, dory2_drafter_meta_t *out_meta);
    void           (*destroy)(void *ctx);
    void           (*slot_reset)(void *ctx, dory2_slot_id_t slot);
    dory2_status_t (*draft)(void *ctx, dory2_slot_id_t slot,
                            const dory2_token_t *anchor_tok, uint32_t max_draft,
                            dory2_token_t *out_toks, float *out_probs,
                            uint64_t *out_anc_masks, uint32_t *out_n_draft);
} dory2_spec_drafter_ops_t;

dory2_status_t dory2_spec_drafter_register(dory2_spec_method_t method, const dory2_spec_drafter_ops_t *ops);
dory2_status_t dory2_spec_drafter_probe(const dory2_spec_cfg_t *cfg, const dory2_geom_t *geom,
                                        dory2_drafter_meta_t *out_meta, char *err_buf, size_t err_cap);

/* Lossless speculative verification (target logits vs draft tokens/probs) */
typedef struct dory2_spec_verify_out {
    uint32_t      n_accepted;      /* 0..n_draft */
    dory2_token_t emitted[DORY2_SPEC_MAX_TREE_NODES + 1u];
    uint32_t      n_emitted;       /* n_accepted + 1 (always includes bonus/correction) */
} dory2_spec_verify_out_t;

dory2_status_t dory2_spec_verify_greedy(
    const float             *target_logits, /* [(n_draft + 1) * vocab] */
    uint32_t                 vocab_size,
    const dory2_token_t     *draft_toks,    /* [n_draft] */
    uint32_t                 n_draft,
    dory2_spec_verify_out_t *out);

dory2_status_t dory2_spec_verify_sampled(
    const float                *target_logits, /* [(n_draft + 1) * vocab] */
    const float                *draft_probs,   /* [n_draft] q(x_i | prefix) */
    uint32_t                    vocab_size,
    const dory2_token_t        *draft_toks,    /* [n_draft] */
    uint32_t                    n_draft,
    const dory2_sampling_cfg_t *sampling,
    dory2_rng_t                *rng,
    dory2_spec_verify_out_t    *out,
    float                      *scratch_p      /* [vocab_size] */);

/* Sparse zero-allocation rejection verification for filtered sampling */
dory2_status_t dory2_spec_verify_sampled_sparse(
    const float                *target_logits, /* [(n_draft + 1) * vocab] */
    const dory2_token_t        *draft_toks,    /* [n_draft] */
    const float                *draft_probs,   /* [n_draft] q(x_i) */
    const dory2_token_t        *q_cand_ids,    /* optional [n_draft * q_stride] */
    const float                *q_cand_probs,  /* optional [n_draft * q_stride] */
    uint32_t                    q_stride,
    uint32_t                    vocab_size,
    uint32_t                    n_draft,
    const dory2_sampling_cfg_t *sampling,
    dory2_rng_t                *rng,
    dory2_spec_verify_out_t    *out,
    float                      *optional_scratch_p); /* only used when unfiltered */

/* Exact lossless verification from full [n_draft * vocab] draft logits */
dory2_status_t dory2_spec_verify_sampled_from_logits(
    const float                *target_logits, /* [(n_draft + 1) * vocab] */
    const float                *draft_logits,  /* [n_draft * vocab] */
    const dory2_token_t        *draft_toks,    /* [n_draft] */
    uint32_t                    vocab_size,
    uint32_t                    n_draft,
    const dory2_sampling_cfg_t *sampling,
    dory2_rng_t                *rng,
    dory2_spec_verify_out_t    *out,
    float                      *scratch_p,     /* [vocab_size] */
    float                      *scratch_q);    /* [vocab_size] */

/* uint64_t tree ancestor bitmask helpers (tot <= 64) */
static inline bool dory2_tree_is_ancestor(const uint64_t *anc_masks, uint32_t q_idx, uint32_t k_idx) {
    if (!anc_masks || q_idx >= DORY2_SPEC_MAX_TREE_NODES || k_idx >= DORY2_SPEC_MAX_TREE_NODES) {
        return false;
    }
    return ((anc_masks[q_idx] >> k_idx) & UINT64_C(1)) != 0u;
}

static inline uint64_t dory2_tree_linear_mask(uint32_t q_idx) {
    if (q_idx >= DORY2_SPEC_MAX_TREE_NODES) return UINT64_C(0);
    if (q_idx == 63u) return UINT64_MAX;
    return (UINT64_C(1) << (q_idx + 1u)) - UINT64_C(1);
}

#ifdef __cplusplus
}
#endif

#endif /* DORY2_SPEC_H */
