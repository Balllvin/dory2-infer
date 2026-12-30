#ifndef DORY2_COMMON_H
#define DORY2_COMMON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * dory2-infer shared pure-C11 core API (CUDA SM 7.5 + Metal 4)
 * ZERO external deps (no MLX, ggml, llama.cpp, PyTorch, ONNX, Python).
 * -------------------------------------------------------------------------- */

#define DORY2_ENGINE_VERSION_MAJOR 0
#define DORY2_ENGINE_VERSION_MINOR 1
#define DORY2_ENGINE_VERSION_PATCH 0

#define DORY2_ALIGNMENT_BYTES      256u  /* Metal offset & CUDA coalesced alignment */
#define DORY2_MAX_LAYERS           64u
#define DORY2_MAX_SLOTS            1024u
#define DORY2_MAX_EOS_IDS          4u
#define DORY2_MAX_PRIORITY_TIER    4u
#define DORY2_DEFAULT_BLOCK_TOKENS 16u
#define DORY2_MAX_LORA_ADAPTERS    8u
#define DORY2_LORA_NAME_MAX        64u

static inline size_t dory2_align_up(size_t val, size_t align) {
    return (val + align - 1u) & ~(align - 1u);
}

static inline uint64_t dory2_align_up_u64(uint64_t val, uint64_t align) {
    return (val + align - 1u) & ~(align - 1u);
}

/* --------------------------------------------------------------------------
 * Status codes
 * -------------------------------------------------------------------------- */

typedef enum dory2_status {
    DORY2_OK              = 0,
    DORY2_ERR_INVALID_ARG = -1,
    DORY2_ERR_NOMEM       = -2,
    DORY2_ERR_IO          = -3,
    DORY2_ERR_FORMAT      = -4,
    DORY2_ERR_UNSUPPORTED = -5,
    DORY2_ERR_NOT_FOUND   = -6,
    DORY2_ERR_CAPACITY    = -7,
    DORY2_ERR_BACKEND     = -8,
    DORY2_ERR_TIMEOUT     = -9,
    DORY2_ERR_CHECKSUM    = -10,
    DORY2_ERR_CANCELLED   = -11,
    DORY2_ERR_OFFLOADED   = -12,
    DORY2_ERR_PREEMPTED   = -13,
    DORY2_ERR_BUDGET      = -14,
    DORY2_ERR_INTERNAL    = -15
} dory2_status_t;

const char *dory2_status_str(dory2_status_t err);

/* --------------------------------------------------------------------------
 * Strong IDs, hashes, CRC32C, SHA-256, monotonic clock
 * -------------------------------------------------------------------------- */

typedef int32_t  dory2_token_t;
typedef int32_t  dory2_pos_t;
typedef uint32_t dory2_slot_id_t;
typedef uint32_t dory2_block_id_t;
typedef uint64_t dory2_req_id_t;

#define DORY2_INVALID_SLOT  ((dory2_slot_id_t)UINT32_MAX)
#define DORY2_INVALID_BLOCK ((dory2_block_id_t)UINT32_MAX)

typedef struct dory2_hash128 {
    uint64_t lo;
    uint64_t hi;
} dory2_hash128_t;

typedef struct dory2_sha256 {
    uint8_t bytes[32];
} dory2_sha256_t;

static inline bool dory2_hash128_eq(dory2_hash128_t a, dory2_hash128_t b) {
    return a.lo == b.lo && a.hi == b.hi;
}

static inline bool dory2_hash128_is_zero(dory2_hash128_t a) {
    return (a.lo | a.hi) == 0u;
}

static inline bool dory2_sha256_eq(dory2_sha256_t a, dory2_sha256_t b) {
    uint8_t d = 0u;
    for (size_t i = 0u; i < 32u; ++i) d |= (uint8_t)(a.bytes[i] ^ b.bytes[i]);
    return d == 0u;
}

dory2_hash128_t dory2_hash128_bytes(const void *data, size_t len, uint64_t seed);
dory2_hash128_t dory2_hash128_tokens(const dory2_token_t *toks, size_t n_toks, uint64_t seed);
dory2_hash128_t dory2_hash128_chain(dory2_hash128_t prev, const void *data, size_t len);

void     dory2_sha256_compute(const void *data, size_t len, dory2_sha256_t *out);
void     dory2_sha256_hex(const dory2_sha256_t *h, char out_hex[65]);
uint32_t dory2_crc32c(uint32_t init, const void *data, size_t len);

uint64_t dory2_now_ns(void);
double   dory2_now_ms(void);

/* --------------------------------------------------------------------------
 * Model geometry (populated from include/dory2_config.h, config.json, GGUF, or D2PK)
 * Keeps common/ free of hard-coded architecture constants.
 * -------------------------------------------------------------------------- */

typedef enum dory2_layer_kind {
    DORY2_LAYER_LINEAR_ATTN = 0, /* Gated DeltaProduct (GDP) */
    DORY2_LAYER_FULL_ATTN   = 1, /* GQA full causal attention */
    DORY2_LAYER_MLP         = 2  /* Non-gated ReLU^2 MLP (or configurable) */
} dory2_layer_kind_t;

typedef enum dory2_kv_mode {
    DORY2_KV_PER_LOOP  = 0,
    DORY2_KV_LAST_LOOP = 1,
    DORY2_KV_ASYM_LOOP = 2
} dory2_kv_mode_t;

typedef enum dory2_kv_quant {
    DORY2_KV_FP16  = 0,
    DORY2_KV_Q8_0  = 1,
    DORY2_KV_Q4_0  = 2,
    DORY2_KV_NVFP4 = 3
} dory2_kv_quant_t;

typedef enum dory2_priority {
    DORY2_PRIO_P0 = 0,
    DORY2_PRIO_P1 = 1,
    DORY2_PRIO_P2 = 2,
    DORY2_PRIO_P3 = 3
} dory2_priority_t;

typedef enum dory2_power_mode {
    DORY2_POWER_AUTO = 0,
    DORY2_POWER_HIGH = 1,
    DORY2_POWER_LOW  = 2
} dory2_power_mode_t;

typedef struct dory2_geom {
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t n_layers;
    uint32_t n_input_layers;
    uint32_t n_recurrent_layers;
    uint32_t n_output_layers;
    uint32_t max_loops;
    uint32_t default_loops;

    /* Full attention */
    uint32_t n_attn_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    float    rope_theta;
    uint32_t max_position_embeddings;

    /* Linear attention (Gated DeltaProduct) */
    uint32_t linear_num_k_heads;
    uint32_t linear_num_v_heads;
    uint32_t linear_k_head_dim;
    uint32_t linear_v_head_dim;
    uint32_t linear_conv_kernel;
    uint32_t linear_num_householder;

    /* Loop conditioning & adapter */
    uint32_t loop_cond_hidden;
    uint32_t loop_adapter_rank;
    bool     loop_input_mixing;
    bool     tie_word_embeddings;
    bool     gdp_state_per_loop; /* false if GDP state updated in-place across loops */
    float    rms_norm_eps;

    /* Special token IDs */
    dory2_token_t bos_token_id;
    dory2_token_t eos_token_ids[DORY2_MAX_EOS_IDS];
    uint32_t      n_eos_ids;
    dory2_token_t pad_token_id;

    /* Per-layer kind table */
    uint8_t layer_types[DORY2_MAX_LAYERS];

    /* Derived layer counts (computed by dory2_geom_finalize) */
    uint32_t n_full_input;
    uint32_t n_full_recurrent;
    uint32_t n_full_output;
    uint32_t n_linear_input;
    uint32_t n_linear_recurrent;
    uint32_t n_linear_output;
    uint32_t n_mlp_input;
    uint32_t n_mlp_recurrent;
    uint32_t n_mlp_output;
} dory2_geom_t;

dory2_status_t dory2_geom_finalize(dory2_geom_t *g);
bool           dory2_geom_is_eos(const dory2_geom_t *g, dory2_token_t tok);

/* --------------------------------------------------------------------------
 * Physics-only context limit computation (NO artificial clamps!)
 * Computes maximum context tokens per slot that fit inside free_mem_bytes.
 * Returns 0 if fixed_overhead_bytes + state exceeds free_mem_bytes.
 * -------------------------------------------------------------------------- */

uint32_t dory2_compute_physical_context_limit(
    const dory2_geom_t *g,
    uint64_t            free_mem_bytes,
    uint64_t            fixed_overhead_bytes,
    uint32_t            loops,
    dory2_kv_mode_t     kv_mode,
    dory2_kv_quant_t    kv_quant,
    uint32_t            max_slots,
    uint32_t            block_tokens);

uint32_t dory2_compute_physical_context_limit_ex(
    const dory2_geom_t *g,
    uint64_t            free_mem_bytes,
    uint64_t            fixed_overhead_bytes,
    uint32_t            loops,
    uint32_t            draft_loops,
    dory2_kv_mode_t     kv_mode,
    dory2_kv_quant_t    kv_quant,
    bool                gdp_state_bf16,
    uint32_t            asym_sink_tokens,
    uint32_t            max_slots,
    uint32_t            block_tokens);

/* --------------------------------------------------------------------------
 * Repetition-loop detector (stops genuine loops; NO arbitrary token caps!)
 * -------------------------------------------------------------------------- */

bool dory2_detect_repetition_loop(
    const dory2_token_t *toks,
    size_t               n_toks,
    size_t              *out_period,
    size_t              *out_repeats);

/* --------------------------------------------------------------------------
 * Sampling & RNG (Natural Thinking enabled by default, think_budget=0 = none)
 * -------------------------------------------------------------------------- */

typedef struct dory2_rng {
    uint64_t state;
} dory2_rng_t;

void     dory2_rng_seed(dory2_rng_t *rng, uint64_t seed);
uint32_t dory2_rng_u32(dory2_rng_t *rng);
float    dory2_rng_f32_01(dory2_rng_t *rng); /* [0, 1) */

typedef struct dory2_sampling_cfg {
    float    temperature;      /* 0.0 = greedy; default 1.0 */
    uint32_t top_k;            /* 0 = disabled */
    float    top_p;            /* 1.0 = disabled; default 0.95 */
    float    min_p;            /* 0.0 = disabled */
    float    repeat_penalty;   /* default 1.0 (disabled per policy) */
    float    trunc_penalty;    /* default 0.0 (disabled per policy) */
    uint64_t seed;
    bool     enable_thinking;  /* default true */
    uint32_t think_budget;     /* MUST remain 0 (unlimited Natural Thinking) */
} dory2_sampling_cfg_t;

dory2_sampling_cfg_t dory2_sampling_default(void);

dory2_token_t dory2_sample_logits(
    const float                *logits,
    uint32_t                    vocab_size,
    const dory2_sampling_cfg_t *cfg,
    dory2_rng_t                *rng,
    float                      *out_chosen_prob,
    float                      *scratch_probs /* optional [vocab_size] */);

/* --------------------------------------------------------------------------
 * Tokenizer (pure-C GPT-2/Pixtral byte-BPE loaded from GGUF or JSON/D2PK)
 * -------------------------------------------------------------------------- */

typedef struct dory2_tokenizer dory2_tokenizer_t;

dory2_status_t dory2_tokenizer_init_from_json(
    dory2_tokenizer_t **out_tok,
    const char         *tokenizer_json,
    size_t              tokenizer_json_len,
    const char         *chat_template_jinja,
    dory2_token_t       bos_id,
    dory2_token_t       eos_id,
    dory2_token_t       pad_id);

dory2_status_t dory2_tokenizer_init_from_arrays(
    dory2_tokenizer_t  **out_tok,
    const char *const   *pieces,
    const uint32_t      *lens,
    const int32_t       *types,
    uint32_t             n_vocab,
    const char *const   *merges,
    uint32_t             n_merges,
    const char          *chat_template,
    dory2_token_t        bos_id,
    dory2_token_t        eos_id,
    dory2_token_t        pad_id);

void dory2_tokenizer_destroy(dory2_tokenizer_t *tok);

uint32_t    dory2_tokenizer_vocab_size(const dory2_tokenizer_t *tok);
const char *dory2_tokenizer_chat_template(const dory2_tokenizer_t *tok);
bool        dory2_tokenizer_is_special(const dory2_tokenizer_t *tok, dory2_token_t id);

dory2_status_t dory2_tokenizer_encode(
    const dory2_tokenizer_t *tok,
    const char              *utf8,
    size_t                   utf8_len,
    bool                     parse_special,
    dory2_token_t           *out_ids,
    size_t                   out_cap,
    size_t                  *out_len);

dory2_status_t dory2_tokenizer_decode(
    const dory2_tokenizer_t *tok,
    const dory2_token_t     *ids,
    size_t                   n_ids,
    bool                     skip_special,
    char                    *out_utf8,
    size_t                   out_cap,
    size_t                  *out_len);

/* --------------------------------------------------------------------------
 * Model profile descriptor & modular tool-call format switch
 * -------------------------------------------------------------------------- */

typedef enum dory2_tool_format {
    DORY2_TOOL_FMT_AUTO         = 0,
    DORY2_TOOL_FMT_DORY2_XML    = 1,
    DORY2_TOOL_FMT_MISTRAL_JSON = 2,
    DORY2_TOOL_FMT_OPENAI_JSON  = 3
} dory2_tool_format_t;

typedef struct dory2_model_profile {
    const char         *family;
    dory2_tool_format_t tool_format;
    bool                trailing_nl_after_im_end;
    bool                supports_loop_count;
    bool                supports_medium_effort;
    uint32_t            default_loops;
} dory2_model_profile_t;

const char                  *dory2_tool_format_name(dory2_tool_format_t fmt);
bool                         dory2_parse_tool_format(const char *s, dory2_tool_format_t *out);
const dory2_model_profile_t *dory2_model_profile_resolve(const char *model_id);
dory2_tool_format_t          dory2_resolve_tool_format(dory2_tool_format_t requested, const char *model_id);

/* --------------------------------------------------------------------------
 * Chat template rendering & <think>...</think> / tool-call parser
 * -------------------------------------------------------------------------- */

typedef struct dory2_parsed_tool_call {
    char   name[128];
    char   args_json[16384];
    char   id[64];
    char  *args_json_dyn;  /* heap-allocated when full args exceed inline args_json; NULL otherwise */
    size_t args_json_len;  /* byte length of full arguments JSON */
} dory2_parsed_tool_call_t;

static inline const char *dory2_parsed_tool_call_args(const dory2_parsed_tool_call_t *tc) {
    if (!tc) return "";
    return tc->args_json_dyn ? tc->args_json_dyn : tc->args_json;
}

void dory2_parsed_tool_calls_free(dory2_parsed_tool_call_t *calls, size_t n_calls);

dory2_status_t dory2_chat_render_request_json_ex(
    const char          *req_json,
    size_t               req_len,
    bool                 enable_thinking,
    dory2_tool_format_t  tool_fmt,
    char                *out_prompt,
    size_t               out_cap,
    size_t              *out_len);

dory2_status_t dory2_chat_render_request_json(
    const char *req_json,
    size_t      req_len,
    bool        enable_thinking,
    char       *out_prompt,
    size_t      out_cap,
    size_t     *out_len);

size_t dory2_chat_parse_output_ex(
    const char               *raw_utf8,
    size_t                    raw_len,
    dory2_tool_format_t       tool_fmt,
    const char               *req_json,
    size_t                    req_len,
    char                     *out_reasoning,
    size_t                    reasoning_cap,
    char                     *out_content,
    size_t                    content_cap,
    dory2_parsed_tool_call_t *out_calls,
    size_t                    calls_cap);

size_t dory2_chat_parse_output(
    const char               *raw_utf8,
    size_t                    raw_len,
    char                     *out_reasoning,
    size_t                    reasoning_cap,
    char                     *out_content,
    size_t                    content_cap,
    dory2_parsed_tool_call_t *out_calls,
    size_t                    calls_cap);

/* --------------------------------------------------------------------------
 * Minimal pure-C JSON scanner helpers (used by server & tokenizer loader)
 * -------------------------------------------------------------------------- */

const char *dory2_json_skip_ws(const char *p, const char *end);
bool        dory2_json_parse_string(const char **pp, const char *end, char *out, size_t cap, size_t *out_len);
bool        dory2_json_skip_value(const char **pp, const char *end);
bool        dory2_json_parse_i64(const char **pp, const char *end, int64_t *out);
bool        dory2_json_parse_f64(const char **pp, const char *end, double *out);
bool        dory2_json_parse_bool(const char **pp, const char *end, bool *out);
size_t      dory2_json_escape(const char *src, size_t len, char *dst, size_t cap);

/* --------------------------------------------------------------------------
 * Streaming UTF-8 boundary holdback (prevents \ufffd on split BPE tokens)
 * -------------------------------------------------------------------------- */

typedef struct dory2_utf8_stream {
    uint8_t pend[4];
    size_t  pend_len;
} dory2_utf8_stream_t;

size_t dory2_utf8_stream_feed(
    dory2_utf8_stream_t *st,
    const char          *in,
    size_t               in_len,
    char                *out,
    size_t               out_cap);

size_t dory2_utf8_stream_flush(
    dory2_utf8_stream_t *st,
    char                *out,
    size_t               out_cap);

/* --------------------------------------------------------------------------
 * Metrics (lock-free-friendly snapshot; honest separate prefill/decode/traj)
 * -------------------------------------------------------------------------- */

typedef struct dory2_metrics_snapshot {
    uint64_t requests_total;
    uint64_t requests_active;
    uint64_t requests_cancelled;
    uint64_t loop_stops;

    uint64_t prefill_cold_tokens;
    uint64_t prefill_cached_tokens;
    double   prefill_s;
    double   prefill_tok_s;       /* cold_tokens / prefill_s */

    uint64_t decode_tokens;
    double   decode_s;
    double   decode_tok_s;        /* decode_tokens / decode_s */
    double   trajectory_tok_s;    /* decode_tokens / (prefill_s + decode_s) */

    double   effective_reuse_pct; /* clamped [0, 100] */
    double   achieved_dram_gb_s;
    double   achieved_tflops;
    double   gpu_busy_pct;

    uint64_t vram_alloc_bytes;
    uint64_t vram_total_bytes;
    uint64_t host_rss_bytes;
    uint64_t phys_footprint_bytes;
    uint64_t swap_used_bytes;
    uint32_t max_physical_ctx;
    uint32_t active_loops;
    uint32_t kv_mode;
    uint32_t kv_quant;
    uint32_t power_mode;
    int32_t  thermal_state;
    uint64_t singleflight_hits;
    uint64_t l1_block_hits;
    uint64_t l2_block_promotions;
    uint64_t l3_block_promotions;
    uint64_t l2_used_bytes;
    uint64_t l3_used_bytes;
    uint64_t prio_tokens[DORY2_MAX_PRIORITY_TIER];
    uint64_t prio_reqs[DORY2_MAX_PRIORITY_TIER];

    /* Per-spec-engine summary (matches active engine) */
    uint32_t spec_method;
    uint64_t spec_drafted;
    uint64_t spec_accepted;
    double   spec_accept_rate;
    double   spec_avg_draft_len;
    double   spec_draft_s;
    double   spec_verify_s;
} dory2_metrics_snapshot_t;

typedef struct dory2_metrics dory2_metrics_t;

dory2_status_t dory2_metrics_init(dory2_metrics_t **out_m);
void           dory2_metrics_destroy(dory2_metrics_t *m);
void           dory2_metrics_reset(dory2_metrics_t *m);
void           dory2_metrics_req_enter(dory2_metrics_t *m, uint32_t prio);
void           dory2_metrics_req_exit(dory2_metrics_t *m);
void           dory2_metrics_record_prefill(dory2_metrics_t *m, uint64_t cold_toks, uint64_t cached_toks, double dt_s);
void           dory2_metrics_record_decode(dory2_metrics_t *m, uint64_t n_toks, double dt_s);
void           dory2_metrics_record_decode_prio(dory2_metrics_t *m, uint32_t prio, uint64_t n_toks);
void           dory2_metrics_record_gpu_step(dory2_metrics_t *m, double gpu_s, uint64_t bytes_rw, double flops);
void           dory2_metrics_record_loop_stop(dory2_metrics_t *m);
void           dory2_metrics_record_cancel(dory2_metrics_t *m);
void           dory2_metrics_set_cache_raw(dory2_metrics_t *m, uint64_t l1_hits, uint64_t l2_prom, uint64_t l3_prom, uint64_t sf_hits, uint64_t l2_bytes, uint64_t l3_bytes);
void           dory2_metrics_set_spec_raw(dory2_metrics_t *m, uint32_t method, uint64_t drafted, uint64_t accepted, double draft_s, double verify_s, uint64_t rounds);
void           dory2_metrics_set_env(dory2_metrics_t *m, uint64_t vram_alloc, uint64_t vram_total, uint32_t max_ctx, uint32_t loops, uint32_t kv_mode, uint32_t kv_quant);
void           dory2_metrics_set_host_env(dory2_metrics_t *m, uint64_t rss, uint64_t phys_fp, uint64_t swap_used, uint32_t power_mode, int32_t thermal_state);
void           dory2_metrics_snapshot(const dory2_metrics_t *m, dory2_metrics_snapshot_t *out);
size_t         dory2_metrics_format_prometheus(const dory2_metrics_snapshot_t *s, char *buf, size_t cap);
size_t         dory2_metrics_format_json(const dory2_metrics_snapshot_t *s, char *buf, size_t cap);

/* --------------------------------------------------------------------------
 * OpenAI-compatible HTTP/1.1 + SSE server (epoll on Linux, kqueue on macOS)
 * Backends implement dory2_backend_ops_t and reuse common/dory2_server.c.
 * -------------------------------------------------------------------------- */

struct dory2_gen_stats;

typedef struct dory2_gen_request {
    const dory2_token_t        *prompt_toks;
    size_t                      prompt_len;
    dory2_sampling_cfg_t        sampling;
    uint32_t                    loops_override;   /* 0 = server default */
    uint32_t                    max_tokens_opt;   /* 0 = physics/EOS/loop only */
    const volatile int         *cancel_flag;      /* non-zero = abort immediately */
    bool                        return_logprobs;
    uint32_t                    top_logprobs;
    const char                 *prefix_key;
    uint32_t                    priority;         /* DORY2_PRIO_P0..P3 */
    bool                        no_cache_prompt;
    double                      reported_tool_time_s;
    bool                        dynamic_loops;      /* true -> auto/dynamic turn-level routing */
    bool                        is_compaction_turn; /* true -> hard architectural K=4 pin */
    bool                        router_is_post_tool_error;
    bool                        router_is_retry_after_fail;
    bool                        router_has_traceback;
    uint32_t                    router_turn_idx;
    uint32_t                    router_turn_start_idx;
    uint32_t                    router_stratum;     /* dory2_router_stratum_t (0=general, 1=hard_code, 2=multi_turn_terminal) */
    int32_t                     lora_id;            /* -1 = base, 0..n-1 = active adapter (when lora_explicit) */
    bool                        lora_explicit;      /* false = use backend default adapter (or base if none) */
    void                      (*on_done)(void *ctx, dory2_status_t st, const struct dory2_gen_stats *stats);
    void                       *on_done_ctx;
} dory2_gen_request_t;

typedef struct dory2_slot_info {
    uint32_t slot_id;
    bool     active;
    uint32_t priority;
    uint32_t state;           /* 0=idle, 1=prefill, 2=decode, 3=wait_sf */
    uint32_t loops;
    uint32_t prompt_tokens;
    uint32_t cached_tokens;
    uint32_t decoded_tokens;
    uint32_t kv_len;
    char     prefix_key[128];
} dory2_slot_info_t;

typedef struct dory2_gen_token_ev {
    dory2_token_t token;
    float         logprob;
    bool          is_eos;
    bool          is_loop_stop;
} dory2_gen_token_ev_t;

typedef bool (*dory2_token_cb_t)(void *user_ctx, const dory2_gen_token_ev_t *ev);

typedef struct dory2_gen_stats {
    uint32_t prompt_tokens;
    uint32_t cached_tokens;
    uint32_t completion_tokens;
    double   prefill_s;
    double   decode_s;
    const char *finish_reason; /* "stop", "length", "loop_stop", "cancelled" */
    uint32_t routed_loops;      /* Active loops executed for this turn (1, 2, or 4) */
    float    router_score;      /* Router v2 prompt score s_prompt */
    bool     router_used;       /* True when dynamic router ran for this turn */
    uint32_t router_pin_reason; /* dory2_router_pin_reason_t */
    double   router_ms;         /* Router evaluation latency in ms */
    uint32_t sdl_mode;          /* dory2_sdl_mode_t (0=off, 1=hybrid_k2, 2=hybrid_k1) */
    uint32_t sdl_deescalations; /* Mid-generation SDL de-escalations (0 or 1) */
    uint32_t sdl_think_tokens;  /* Tokens generated up to & including </think> */
    uint32_t sdl_answer_tokens; /* Tokens generated strictly after </think> */
    uint64_t sdl_sum_k;         /* Sum of active K executed across generated tokens */
} dory2_gen_stats_t;

typedef struct dory2_backend_ops {
    dory2_status_t (*generate)(
        void                       *backend_ctx,
        const dory2_gen_request_t  *req,
        dory2_token_cb_t            on_token,
        void                       *cb_ctx,
        dory2_gen_stats_t          *out_stats);
    const dory2_tokenizer_t *(*get_tokenizer)(void *backend_ctx);
    const dory2_geom_t      *(*get_geom)(void *backend_ctx);
    dory2_metrics_t         *(*get_metrics)(void *backend_ctx);
    dory2_status_t           (*health)(void *backend_ctx);
    dory2_status_t           (*offload)(void *backend_ctx);
    dory2_status_t           (*onload)(void *backend_ctx);
    void                     (*reset_metrics)(void *backend_ctx);
    uint32_t                 (*get_slots)(void *backend_ctx, dory2_slot_info_t *out, uint32_t cap);
    /* Optional multi-LoRA discovery (NULL = no resident adapters). */
    uint32_t                 (*get_lora_count)(void *backend_ctx);
    const char              *(*get_lora_name)(void *backend_ctx, uint32_t idx);
    /* Optional multi-slot continuous-batching entry point (NULL falls back to serialized generate). */
    dory2_status_t           (*generate_batch)(
        void                       *backend_ctx,
        const dory2_gen_request_t  *reqs,
        size_t                      n_reqs,
        dory2_token_cb_t           *cbs,
        void                      **cb_ctxs,
        dory2_gen_stats_t          *out_stats);
    /* True if generate() is thread-safe and runs internal slot-level continuous batching (skips gen_mu & wave barrier). */
    bool concurrent_generate;
} dory2_backend_ops_t;

typedef struct dory2_server_config {
    char     host[128];       /* default "127.0.0.1" */
    uint16_t port;            /* default 18220 */
    uint32_t max_connections; /* default 64 */
    size_t   max_body_bytes;  /* default 64 MiB */
    char     model_id[128];   /* reported in /v1/models & responses */
    bool     default_thinking;/* default true */
    uint32_t            max_batch;       /* default 32 when generate_batch != NULL */
    uint32_t            batch_window_ms; /* coalescing wait (default 40 ms) */
    dory2_tool_format_t tool_format;     /* default DORY2_TOOL_FMT_AUTO */
} dory2_server_config_t;

typedef struct dory2_server dory2_server_t;

dory2_status_t dory2_server_init(
    dory2_server_t             **out_srv,
    const dory2_backend_ops_t   *ops,
    void                        *backend_ctx,
    const dory2_server_config_t *cfg);
dory2_status_t dory2_server_run(dory2_server_t *srv);
void           dory2_server_stop(dory2_server_t *srv);
void           dory2_server_destroy(dory2_server_t *srv);

#ifdef __cplusplus
}
#endif

#endif /* DORY2_COMMON_H */
