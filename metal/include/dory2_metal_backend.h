#ifndef DORY2_METAL_BACKEND_H
#define DORY2_METAL_BACKEND_H

#include "dory2_common.h"
#include "dory2_kv.h"
#include "dory2_lora.h"
#include "dory2_model_pack.h"
#include "dory2_quant.h"
#include "dory2_spec.h"
#include "dory2_sdl_probe.h"
#include "dory2_metal.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct dory2_lora_spec {
    char  name[DORY2_LORA_NAME_MAX]; /* e.g. "code", "chat", or "default" */
    char  path[1024];
    float scale;                     /* <= 0 inherits global lora_scale */
} dory2_lora_spec_t;

typedef struct dory2_mac_cfg {
    char                 model_path[1024];
    char                 shaders_dir[1024];
    char                 drafter_path[1024];
    char                 lora_path[1024];  /* legacy bare path => registers as "default" */
    float                lora_scale;       /* default 1.0 */
    dory2_lora_spec_t    lora_adapters[DORY2_MAX_LORA_ADAPTERS];
    uint32_t             n_lora_adapters;
    char                 model_id[128];
    uint32_t             loops;            /* 1, 2, 4 (default 4) */
    uint32_t             draft_loops;      /* loop_draft draft loops (default 1) */
    uint32_t             num_spec_tokens;  /* default 3 */
    dory2_kv_mode_t      kv_mode;          /* per_loop | last_loop | asym_loop */
    dory2_kv_quant_t     kv_quant;         /* fp16 | q8_0 | q4_0 | nvfp4 */
    uint32_t             asym_sink_tokens; /* default 32 BF16 sinks for asym_loop */
    bool                 kv_rot;           /* FWHT-128 KV rotation */
    uint64_t             kv_rot_seed;
    dory2_spec_method_t  spec_method;
    uint32_t             max_ctx;          /* 0 = auto physics limit */
    uint32_t             max_slots;        /* 1..1024 (default 1 for CLI, raise for batching) */
    uint32_t             max_prefill_m;    /* default 512 (NAX prefill chunk) */
    uint32_t             fast_lane_m;      /* default 16 (P0 fast-lane decode cap) */
    uint32_t             gemv_mode;        /* 0 = auto, 2 = 2 row/SG, 4 = 4 row/SG */
    uint32_t             block_tokens;     /* default 16 */
    uint64_t             mem_budget_bytes; /* 0 = auto from free unified RAM */
    uint64_t             l2_cache_bytes;   /* L2 LZ4 RAM prefix cache budget */
    char                 l3_disk_dir[1024];/* NULL/empty disables L3 SSD cache */
    uint64_t             l3_disk_bytes;    /* L3 SSD budget */
    float                swap_trim_ratio;  /* dynamic swap pressure threshold (default 0.90) */
    dory2_power_mode_t   power_mode;       /* auto | high | low */
    bool                 enable_singleflight; /* default true */
    bool                 canary_check;     /* fill scratch with -999.0f and verify */
    bool                 gdp_state_bf16;   /* false = FP32 default */
    bool                 loopcd_enabled;   /* OFF by default (distribution-shift opt-in) */
    float                loopcd_omega;     /* contrast weight when enabled */
    char                 router_path[1024];/* Path to .d2rt ContextEMADory2Router binary */
    bool                 dynamic_loops;    /* True when --loops dynamic */
    float                router_tau_12;       /* <= 0 = use .d2rt header default */
    float                router_tau_24;       /* <= 0 = use .d2rt header default */
    dory2_sdl_mode_t     sdl_mode;            /* off | hybrid_k2 | hybrid_k1 */
    char                 sdl_probe_path[1024];/* Optional .d2sp dual-tap trigger probe */
    int32_t              sdl_think_close_id;  /* < 0 = auto-detect </think> from tokenizer */
} dory2_mac_cfg_t;

typedef struct dory2_mac_backend dory2_mac_backend_t;

/* Pure-C CPU helpers (unit-testable with zero GPU touch!) */
void dory2_mac_cfg_default(dory2_mac_cfg_t *cfg);
void dory2_mac_init_default_geom(dory2_geom_t *g);
uint32_t dory2_mac_loop_row_idx(uint32_t k, uint32_t t);
void dory2_mac_sinusoidal_emb(float val, uint32_t dim, float base, float *out);

dory2_status_t dory2_mac_backend_init(dory2_mac_backend_t **out, const dory2_mac_cfg_t *cfg);
void           dory2_mac_backend_destroy(dory2_mac_backend_t *b);
void           dory2_mac_backend_ops(dory2_mac_backend_t *b, dory2_backend_ops_t *out_ops);
const dory2_spec_metrics_t *dory2_mac_backend_spec_metrics(const dory2_mac_backend_t *b);
uint32_t       dory2_mac_backend_max_slots(const dory2_mac_backend_t *b);
uint32_t       dory2_mac_backend_max_ctx(const dory2_mac_backend_t *b);
bool           dory2_mac_backend_is_offloaded(const dory2_mac_backend_t *b);
dory2_status_t dory2_mac_backend_offload(dory2_mac_backend_t *b);
dory2_status_t dory2_mac_backend_onload(dory2_mac_backend_t *b);
void           dory2_mac_backend_kv_stats(const dory2_mac_backend_t *b, dory2_kv_stats_t *out);
uint32_t       dory2_mac_backend_snapshot_slots(const dory2_mac_backend_t *b, dory2_slot_info_t *out, uint32_t cap);

/* Direct parity / token-logits entry point (used by G3 parity tests) */
dory2_status_t dory2_mac_forward_logits(
    dory2_mac_backend_t *b,
    const dory2_token_t *toks,
    size_t               n_toks,
    uint32_t             loops,
    bool                 reset_state,
    float               *out_last_logits /* [vocab_size] */);

/* Multi-slot continuous-batching entry point (groups active slots by lora_id for single-sweep mixed-depth decode) */
dory2_status_t dory2_mac_generate_batch(
    dory2_mac_backend_t       *b,
    const dory2_gen_request_t *reqs,
    size_t                     n_reqs,
    dory2_token_cb_t          *cbs,
    void                     **cb_ctxs,
    dory2_gen_stats_t         *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* DORY2_METAL_BACKEND_H */
