#ifndef DORY2_ROUTER_H
#define DORY2_ROUTER_H

#include "dory2_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Pure-C11 Turn-Level Dynamic Loop Router (D2RT v1 EMA & D2RT v3 CORN)
 *
 * Loads binary `.d2rt` files:
 *   - version == 1: ContextEMADory2Router (causal EMA + gated bottleneck MLP)
 *   - version == 3: CORNMultiScaleRouterV3 (RMSNorm -> projection -> associative
 *     4-query streaming attention pooling [2 global + 2 current-turn] + last_1 +
 *     last_4_mean + Chan-Welford std + 6-dim turn metadata -> LayerNorm ->
 *     SwiGLU MLP + linear skip -> 2 CORN heads -> monotonic Beta calibrators ->
 *     2-stratum Mondrian dominance-safe 2D decision cascade)
 *
 * Enforces Hard Architectural K=4 Pins (prompt_len >= 32768, compaction turns),
 * deterministic K>=2 safety floor on post-tool-error / retry turns, and
 * Composite Turn-Level Dispatch Policy (zero GDP state fracture).
 * -------------------------------------------------------------------------- */

#define DORY2_ROUTER_MAGIC          "D2RT"
#define DORY2_ROUTER_VERSION        1u
#define DORY2_ROUTER_VERSION_V1     1u
#define DORY2_ROUTER_VERSION_V3     3u
#define DORY2_ROUTER_MAX_CLASSES    4u
#define DORY2_ROUTER_MAX_BOTTLENECK 256u
#define DORY2_ROUTER_MAX_RANK       256u
#define DORY2_ROUTER_MAX_META_DIM   16u
#define DORY2_ROUTER_MAX_TAIL_WIN   256u

#define DORY2_ROUTER_DTYPE_F32      0u
#define DORY2_ROUTER_DTYPE_F16      1u
#define DORY2_ROUTER_DTYPE_Q8       2u

#define DORY2_ROUTER_DEFAULT_TAU_12       1.75f
#define DORY2_ROUTER_DEFAULT_TAU_24       2.65f
#define DORY2_ROUTER_DEFAULT_TAIL_WINDOW  32u
#define DORY2_ROUTER_DEFAULT_TAIL_WEIGHT  0.65f
#define DORY2_ROUTER_DEFAULT_HARD_PIN_CTX 32768u

/* D2RT v1 header (80 bytes, exact wire layout) */
typedef struct dory2_d2rt_header {
    char     magic[4];            /* "D2RT" */
    uint32_t version;             /* 1 (or summary version 3 when loaded from v3) */
    uint32_t d_model;             /* 2560 or 3072 */
    uint32_t bottleneck_dim;      /* 64 or 128 */
    uint32_t n_classes;           /* 2, 3, or 4 */
    uint32_t dtype;               /* DORY2_ROUTER_DTYPE_F32, _F16, or _Q8 */
    float    ema_alpha;           /* 0.15f (v1) */
    float    rms_norm_eps;        /* 1e-5f */
    float    layer_norm_eps;      /* 1e-5f */
    float    tau_12;              /* 1.75f (v1) or t1_general (v3 summary) */
    float    tau_24;              /* 2.65f (v1) or t4_general (v3 summary) */
    uint32_t tail_window;         /* 32 (v1) */
    float    tail_weight;         /* 0.65f (v1) */
    uint32_t hard_pin_ctx_tokens; /* 32768 */
    uint32_t allowed_depths[DORY2_ROUTER_MAX_CLASSES]; /* ascending, 0-padded */
    uint32_t flags;               /* reserved (0) */
    uint32_t crc32c;              /* Castagnoli CRC32C of payload bytes (0 = skip) */
} dory2_d2rt_header_t;

_Static_assert(sizeof(dory2_d2rt_header_t) == 80u, "dory2_d2rt_header_t must be 80 bytes");

/* D2RT v3 header (128 bytes, exact wire layout matching D2RT_V3_HEADER_FMT) */
typedef struct dory2_d2rt_v3_header {
    char     magic[4];            /* "D2RT" */
    uint32_t version;             /* 3 */
    uint32_t d_model;             /* 2560 or 3072 */
    uint32_t rank;                /* 64 or 128 */
    uint32_t bottleneck_dim;      /* 64 or 128 */
    uint32_t n_queries;           /* 4 (2 global + 2 current-turn) */
    uint32_t meta_dim;            /* 6 */
    uint32_t dtype;               /* DORY2_ROUTER_DTYPE_F32 or _F16 */
    uint32_t hard_pin_ctx_tokens; /* 32768 */
    float    rms_norm_eps;        /* 1e-5f */
    float    beta1_a;
    float    beta1_b;
    float    beta1_c;
    float    beta2_a;
    float    beta2_b;
    float    beta2_c;
    float    t1_hard_code;
    float    t4_hard_code;
    float    t1_multi_turn;
    float    t4_multi_turn;
    float    t1_general;
    float    t4_general;
    uint32_t flags;
    uint32_t reserved[8];
    uint32_t crc32c;              /* Castagnoli CRC32C of payload bytes (0 = skip) */
} dory2_d2rt_v3_header_t;

_Static_assert(sizeof(dory2_d2rt_v3_header_t) == 128u, "dory2_d2rt_v3_header_t must be 128 bytes");

typedef enum dory2_router_stratum {
    DORY2_STRATUM_GENERAL             = 0,
    DORY2_STRATUM_HARD_CODE           = 1,
    DORY2_STRATUM_MULTI_TURN_TERMINAL = 2
} dory2_router_stratum_t;

typedef struct dory2_router_turn_meta {
    bool                   is_post_tool_error;
    bool                   is_retry_after_fail;
    bool                   has_traceback;
    uint32_t               turn_idx;
    uint32_t               turn_start_idx; /* token offset where current turn starts */
    uint32_t               prompt_len;     /* total prompt tokens (0 = use streamed count) */
    dory2_router_stratum_t stratum;
} dory2_router_turn_meta_t;

typedef struct dory2_router dory2_router_t;

typedef struct dory2_router_score_out {
    float s_prompt;           /* v1: tail/EMA blended expected_k; v3: Beta-calibrated expected_k */
    float tail_expected_k;    /* v1: linearly weighted mean over tail_window; v3: raw expected_k */
    float seq_ema_expected_k; /* v1: causal EMA over full prompt expected_k; v3: s_prompt */
    float mean_expected_k;    /* v1: unweighted mean expected_k; v3: s_prompt */
    float last_logits[DORY2_ROUTER_MAX_CLASSES]; /* v1: [C]; v3: [logit_1, logit_2, 0, 0] */
    float last_probs[DORY2_ROUTER_MAX_CLASSES];  /* v1: [C]; v3: [p_k1, p_k2, p_k4, 0] (calibrated) */
    float last_expected_k;
    /* CORN v3 head outputs (0 for v1) */
    float raw_p1;
    float raw_p2;
    float cal_p1;
    float cal_p2;
    float cal_p4;
} dory2_router_score_out_t;

/* Compact stack-allocated streaming state for multi-chunk prefill (v1 EMA or v3 CORN). */
typedef struct dory2_router_stream {
    /* v1 EMA state */
    float    ema_down[DORY2_ROUTER_MAX_BOTTLENECK];
    float    ema_skip[DORY2_ROUTER_MAX_CLASSES];
    float    ema_exp_k;
    double   sum_exp_k;
    float    tail_ring[DORY2_ROUTER_MAX_TAIL_WIN];
    uint32_t tail_cap;
    uint32_t tail_pos;
    uint32_t total_tokens;
    bool     ema_initialized;
    float    last_logits[DORY2_ROUTER_MAX_CLASSES];
    float    last_probs[DORY2_ROUTER_MAX_CLASSES];
    float    last_expected_k;

    /* v3 CORN associative streaming attention + Chan-Welford state */
    bool     is_v3;
    uint32_t v3_rank;
    uint32_t v3_turn_start_idx;
    bool     v3_g_has[2];
    float    v3_g_m[2];
    float    v3_g_l[2];
    float    v3_g_num[2][DORY2_ROUTER_MAX_RANK];
    bool     v3_t_has[2];
    float    v3_t_m[2];
    float    v3_t_l[2];
    float    v3_t_num[2][DORY2_ROUTER_MAX_RANK];
    uint64_t v3_count;
    double   v3_mean[DORY2_ROUTER_MAX_RANK];
    double   v3_m2[DORY2_ROUTER_MAX_RANK];
    float    v3_last4[4][DORY2_ROUTER_MAX_RANK];
    uint32_t v3_last4_pos;
    uint32_t v3_last4_count;
} dory2_router_stream_t;

typedef enum dory2_router_pin_reason {
    DORY2_PIN_NONE                       = 0,
    DORY2_PIN_LONG_CONTEXT_32K           = 1,
    DORY2_PIN_COMPACTION_TURN            = 2,
    DORY2_PIN_EXPLICIT_LOOPS             = 3,
    DORY2_PIN_SAFETY_FLOOR_TOOL_ERROR_K2 = 4
} dory2_router_pin_reason_t;

typedef struct dory2_router_decision {
    uint32_t                  k_turn;         /* Active turn loops: 1, 2, or 4 */
    bool                      use_loop_draft; /* True -> lossless loop_draft K=4; False -> direct decode */
    uint32_t                  draft_loops;    /* 1 when use_loop_draft else 0 */
    uint32_t                  spec_gamma;     /* 4 when use_loop_draft else 0 */
    float                     s_prompt;       /* Prompt router score */
    dory2_router_pin_reason_t pin_reason;     /* Hard pin / safety floor reason, if applied */
    double                    router_ms;      /* Router compute latency in ms */
} dory2_router_decision_t;

/* Load & validate a .d2rt file (v1 or v3; strict magic/version/dims/size/CRC32C validation). */
dory2_status_t dory2_router_open(dory2_router_t **out, const char *path);
void           dory2_router_close(dory2_router_t *r);

uint32_t                      dory2_router_version(const dory2_router_t *r);
const dory2_d2rt_header_t    *dory2_router_header(const dory2_router_t *r);
const dory2_d2rt_v3_header_t *dory2_router_v3_header(const dory2_router_t *r);
dory2_status_t                dory2_router_set_thresholds(dory2_router_t *r, float tau_12, float tau_24);
float                         dory2_router_tau_12(const dory2_router_t *r);
float                         dory2_router_tau_24(const dory2_router_t *r);
uint32_t                      dory2_router_exact_window(const dory2_router_t *r);

/* Streaming chunked scoring (bit-identical to single-chunk scoring). */
void dory2_router_stream_init(dory2_router_stream_t *st, const dory2_router_t *r);
void dory2_router_stream_init_ex(dory2_router_stream_t *st, const dory2_router_t *r, uint32_t turn_start_idx);

dory2_status_t dory2_router_stream_feed(
    const dory2_router_t  *r,
    dory2_router_stream_t *st,
    const float           *h_13_chunk,         /* [chunk_len, d_model] FP32 */
    uint32_t               chunk_len,
    float                 *out_per_tok_exp_k,  /* optional [chunk_len] (v1 only) */
    float                 *out_per_tok_logits  /* optional [chunk_len * n_classes] (v1 only) */);

dory2_status_t dory2_router_stream_finish(
    const dory2_router_t        *r,
    const dory2_router_stream_t *st,
    dory2_router_score_out_t    *out);

dory2_status_t dory2_router_stream_finish_ex(
    const dory2_router_t           *r,
    const dory2_router_stream_t    *st,
    const dory2_router_turn_meta_t *turn_meta, /* optional; NULL -> zeros */
    dory2_router_score_out_t       *out);

/* Full single-call scoring over h_13[0..seq_len-1]. */
dory2_status_t dory2_router_score(
    const dory2_router_t     *r,
    const float              *h_13,               /* [seq_len, d_model] FP32 */
    uint32_t                  seq_len,
    dory2_router_score_out_t *out,
    float                    *out_per_tok_exp_k,  /* optional [seq_len] */
    float                    *out_per_tok_logits  /* optional [seq_len * n_classes] */);

dory2_status_t dory2_router_score_ex(
    const dory2_router_t           *r,
    const float                    *h_13,         /* [seq_len, d_model] FP32 */
    uint32_t                        seq_len,
    const dory2_router_turn_meta_t *turn_meta,    /* optional; NULL -> zeros */
    dory2_router_score_out_t       *out);

/* Apply calibrated thresholds + Hard Architectural K=4 Pins + Composite Dispatch Policy. */
dory2_status_t dory2_router_decide(
    const dory2_router_t           *r,
    const dory2_router_score_out_t *score, /* may be NULL when hard-pinned upfront */
    uint32_t                        prompt_len,
    bool                            is_compaction_turn,
    bool                            allow_direct_k2,
    bool                            loop_draft_available,
    uint32_t                        max_loops,
    dory2_router_decision_t        *out);

dory2_status_t dory2_router_decide_ex(
    const dory2_router_t           *r,
    const dory2_router_score_out_t *score, /* may be NULL when hard-pinned upfront */
    uint32_t                        prompt_len,
    bool                            is_compaction_turn,
    const dory2_router_turn_meta_t *turn_meta, /* optional; NULL -> general stratum, no error flags */
    bool                            allow_direct_k2,
    bool                            loop_draft_available,
    uint32_t                        max_loops,
    dory2_router_decision_t        *out);

/* Convenience check: returns true if turn is hard-pinned to K=4 before Prelude even runs. */
bool dory2_router_is_hard_pinned(
    const dory2_router_t      *r,
    uint32_t                   prompt_len,
    bool                       is_compaction_turn,
    dory2_router_pin_reason_t *out_reason);

/* Case-insensitive compaction-brief marker detector on prompt text. */
bool dory2_router_detect_compaction_text(const char *text, size_t len);

/* Turn metadata & Mondrian stratum inference from OpenAI JSON request or raw text. */
void dory2_router_infer_turn_meta_from_json(
    const char               *json_body,
    size_t                    json_len,
    bool                      has_tools,
    uint32_t                  prompt_len,
    dory2_router_turn_meta_t *out);

void dory2_router_infer_turn_meta_from_text(
    const char               *text,
    size_t                    text_len,
    uint32_t                  prompt_len,
    dory2_router_turn_meta_t *out);

bool        dory2_router_parse_stratum(const char *s, dory2_router_stratum_t *out);
const char *dory2_router_stratum_str(dory2_router_stratum_t s);

/* Human-readable pin reason string. */
const char *dory2_router_pin_reason_str(dory2_router_pin_reason_t reason);

#ifdef __cplusplus
}
#endif

#endif /* DORY2_ROUTER_H */
