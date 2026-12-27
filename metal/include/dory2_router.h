#ifndef DORY2_ROUTER_H
#define DORY2_ROUTER_H

#include "dory2_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Pure-C11 ContextEMADory2Router (Router v2) & Composite Turn-Level Looper
 *
 * Loads binary `.d2rt` exported from PyTorch `ContextEMADory2Router`,
 * runs the exact causal EMA scan + gated low-rank bottleneck MLP over frozen
 * Prelude Layer-13 hidden states `h_13[0..P-1]` in `< 1 ms` per prompt,
 * enforces Hard Architectural K=4 Pins (prompt_len >= 32768, compaction turns),
 * and implements the Composite Turn-Level Dispatch Policy (zero GDP fracture).
 * -------------------------------------------------------------------------- */

#define DORY2_ROUTER_MAGIC          "D2RT"
#define DORY2_ROUTER_VERSION        1u
#define DORY2_ROUTER_MAX_CLASSES    4u
#define DORY2_ROUTER_MAX_BOTTLENECK 256u
#define DORY2_ROUTER_MAX_TAIL_WIN   256u

#define DORY2_ROUTER_DTYPE_F32      0u
#define DORY2_ROUTER_DTYPE_F16      1u
#define DORY2_ROUTER_DTYPE_Q8       2u

#define DORY2_ROUTER_DEFAULT_TAU_12       1.75f
#define DORY2_ROUTER_DEFAULT_TAU_24       2.65f
#define DORY2_ROUTER_DEFAULT_TAIL_WINDOW  32u
#define DORY2_ROUTER_DEFAULT_TAIL_WEIGHT  0.65f
#define DORY2_ROUTER_DEFAULT_HARD_PIN_CTX 32768u

typedef struct dory2_d2rt_header {
    char     magic[4];            /* "D2RT" */
    uint32_t version;             /* 1 */
    uint32_t d_model;             /* 3072 */
    uint32_t bottleneck_dim;      /* 64 */
    uint32_t n_classes;           /* 2, 3, or 4 */
    uint32_t dtype;               /* DORY2_ROUTER_DTYPE_F32 or _F16 */
    float    ema_alpha;           /* 0.15f */
    float    rms_norm_eps;        /* 1e-5f */
    float    layer_norm_eps;      /* 1e-5f */
    float    tau_12;              /* 1.75f */
    float    tau_24;              /* 2.65f */
    uint32_t tail_window;         /* 32 */
    float    tail_weight;         /* 0.65f */
    uint32_t hard_pin_ctx_tokens; /* 32768 */
    uint32_t allowed_depths[DORY2_ROUTER_MAX_CLASSES]; /* ascending, 0-padded */
    uint32_t flags;               /* reserved (0) */
    uint32_t crc32c;              /* Castagnoli CRC32C of payload bytes (0 = skip) */
} dory2_d2rt_header_t;

_Static_assert(sizeof(dory2_d2rt_header_t) == 80u, "dory2_d2rt_header_t must be 80 bytes");

typedef struct dory2_router dory2_router_t;

typedef struct dory2_router_score_out {
    float s_prompt;           /* tail_weight * tail_expected_k + (1 - tail_weight) * seq_ema_expected_k */
    float tail_expected_k;    /* linearly weighted mean over last tail_window tokens (0.5..1.5) */
    float seq_ema_expected_k; /* causal EMA over full prompt expected_k */
    float mean_expected_k;    /* unweighted mean expected_k */
    float last_logits[DORY2_ROUTER_MAX_CLASSES];
    float last_probs[DORY2_ROUTER_MAX_CLASSES];
    float last_expected_k;
} dory2_router_score_out_t;

/* Compact O(R + C + tail_window) streaming state (~2 KB) for multi-chunk prefill. */
typedef struct dory2_router_stream {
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
} dory2_router_stream_t;

typedef enum dory2_router_pin_reason {
    DORY2_PIN_NONE             = 0,
    DORY2_PIN_LONG_CONTEXT_32K = 1,
    DORY2_PIN_COMPACTION_TURN  = 2,
    DORY2_PIN_EXPLICIT_LOOPS   = 3
} dory2_router_pin_reason_t;

typedef struct dory2_router_decision {
    uint32_t                  k_turn;         /* Active turn loops: 1, 2, or 4 */
    bool                      use_loop_draft; /* True -> lossless loop_draft K=4; False -> direct decode */
    uint32_t                  draft_loops;    /* 1 when use_loop_draft else 0 */
    uint32_t                  spec_gamma;     /* 4 when use_loop_draft else 0 */
    float                     s_prompt;       /* Prompt router score */
    dory2_router_pin_reason_t pin_reason;     /* Hard pin reason, if applied */
    double                    router_ms;      /* Router compute latency in ms */
} dory2_router_decision_t;

/* Load & validate a .d2rt file (strict magic/version/dims/size/CRC32C validation). */
dory2_status_t dory2_router_open(dory2_router_t **out, const char *path);
void           dory2_router_close(dory2_router_t *r);

const dory2_d2rt_header_t *dory2_router_header(const dory2_router_t *r);
dory2_status_t             dory2_router_set_thresholds(dory2_router_t *r, float tau_12, float tau_24);
float                      dory2_router_tau_12(const dory2_router_t *r);
float                      dory2_router_tau_24(const dory2_router_t *r);
uint32_t                   dory2_router_exact_window(const dory2_router_t *r);

/* Streaming chunked scoring (bit-identical to single-chunk dory2_router_score). */
void dory2_router_stream_init(dory2_router_stream_t *st, const dory2_router_t *r);

dory2_status_t dory2_router_stream_feed(
    const dory2_router_t  *r,
    dory2_router_stream_t *st,
    const float           *h_13_chunk,         /* [chunk_len, d_model] FP32 */
    uint32_t               chunk_len,
    float                 *out_per_tok_exp_k,  /* optional [chunk_len] */
    float                 *out_per_tok_logits  /* optional [chunk_len * n_classes] */);

dory2_status_t dory2_router_stream_finish(
    const dory2_router_t        *r,
    const dory2_router_stream_t *st,
    dory2_router_score_out_t    *out);

/* Full single-call scoring over h_13[0..seq_len-1] (calls stream_init/feed/finish). */
dory2_status_t dory2_router_score(
    const dory2_router_t     *r,
    const float              *h_13,               /* [seq_len, d_model] FP32 */
    uint32_t                  seq_len,
    dory2_router_score_out_t *out,
    float                    *out_per_tok_exp_k,  /* optional [seq_len] */
    float                    *out_per_tok_logits  /* optional [seq_len * n_classes] */);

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

/* Convenience check: returns true if turn is hard-pinned to K=4 before Prelude even runs. */
bool dory2_router_is_hard_pinned(
    const dory2_router_t *r,
    uint32_t              prompt_len,
    bool                  is_compaction_turn,
    dory2_router_pin_reason_t *out_reason);

/* Case-insensitive compaction-brief marker detector on prompt text. */
bool dory2_router_detect_compaction_text(const char *text, size_t len);

/* Human-readable pin reason string. */
const char *dory2_router_pin_reason_str(dory2_router_pin_reason_t reason);

#ifdef __cplusplus
}
#endif

#endif /* DORY2_ROUTER_H */
