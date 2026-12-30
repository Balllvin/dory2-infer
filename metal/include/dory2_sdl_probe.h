#ifndef DORY2_SDL_PROBE_H
#define DORY2_SDL_PROBE_H

#include "dory2_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Pure-C11 SDL Dual-Tap Trigger Probe Loader & Evaluator (.d2sp v1)
 *
 * Loads zero-pickle binary `.d2sp` v1 files exported by `train_sdl_probe.py`
 * (`Rank32DualTapTriggerProbe`, dual Castagnoli CRC32C header + payload):
 *   - Fixed 64-byte naturally aligned little-endian header
 *     (`<4sHHIIIIIIffffIIII`), dual CRC32C (bytes [0..60) + full payload)
 *   - Supports dtype_code 0 (FP32) and 1 (FP16 -> strict IEEE FP32 on load)
 *   - Strict fail-closed validation on bad magic/version/dtype/dims/NaN/CRC32C
 *   - Strict IEEE FP32 evaluation (`-ffp-contract=off`):
 *       RMSNorm(h_13) -> R^r, RMSNorm(h_37^(1)) -> R^r, concat 10 scalars ->
 *       Linear(2r+10 -> m) -> SiLU -> Linear(m -> 2) -> Sigmoid -> (p_gt1, p_eq4)
 * -------------------------------------------------------------------------- */

#define DORY2_SDL_PROBE_MAGIC          "D2SP"
#define DORY2_SDL_PROBE_VERSION        1u
#define DORY2_SDL_PROBE_DTYPE_FP32     0u
#define DORY2_SDL_PROBE_DTYPE_FP16     1u
#define DORY2_SDL_PROBE_NUM_SCALARS    10u
#define DORY2_SDL_PROBE_FLAG_CERTIFIED 1u

#define DORY2_SDL_PROBE_MAX_HIDDEN     32768u
#define DORY2_SDL_PROBE_MAX_RANK       256u
#define DORY2_SDL_PROBE_MAX_MLP_HIDDEN 512u

/* Exact 64-byte little-endian `.d2sp` v1 wire header (`<4sHHIIIIIIffffIIII`) */
typedef struct dory2_d2sp_header {
    char     magic[4];       /* "D2SP" */
    uint16_t version;        /* 1 */
    uint16_t dtype_code;     /* 0 = FP32, 1 = FP16 */
    uint32_t hidden_size;    /* e.g. 3072 */
    uint32_t rank;           /* e.g. 32 */
    uint32_t mlp_hidden;     /* e.g. 32 */
    uint32_t num_scalars;    /* 10 */
    uint32_t payload_bytes;  /* exact weight payload byte length */
    uint32_t crc32c_payload; /* Castagnoli CRC32C of payload bytes */
    float    eps;            /* RMSNorm epsilon (e.g. 1e-5f) */
    float    tau_1;          /* CompCRC threshold tau_1 */
    float    tau_2;          /* CompCRC threshold tau_2 */
    float    alpha;          /* CompCRC risk level alpha */
    uint32_t flags;          /* bit 0 = certified */
    uint32_t reserved_0;     /* 0 */
    uint32_t reserved_1;     /* 0 */
    uint32_t crc32c_header;  /* Castagnoli CRC32C of header bytes [0..60) */
} dory2_d2sp_header_t;

_Static_assert(sizeof(dory2_d2sp_header_t) == 64u, "dory2_d2sp_header_t must be 64 bytes");

typedef struct dory2_sdl_probe dory2_sdl_probe_t;

/* Load & fail-closed validate a `.d2sp` v1 file from disk or memory buffer. */
dory2_status_t dory2_sdl_probe_load(dory2_sdl_probe_t **out, const char *path);
dory2_status_t dory2_sdl_probe_load_mem(dory2_sdl_probe_t **out, const void *buf, size_t len);
void           dory2_sdl_probe_free(dory2_sdl_probe_t *p);

/* Accessors for validated header and CompCRC calibration metadata. */
const dory2_d2sp_header_t *dory2_sdl_probe_header(const dory2_sdl_probe_t *p);
bool                       dory2_sdl_probe_is_certified(const dory2_sdl_probe_t *p);
float                      dory2_sdl_probe_tau_1(const dory2_sdl_probe_t *p);
float                      dory2_sdl_probe_tau_2(const dory2_sdl_probe_t *p);
float                      dory2_sdl_probe_alpha(const dory2_sdl_probe_t *p);

/* Strict IEEE FP32 single-token dual-tap probe evaluation (zero heap allocation).
 * Computes (p_gt1, p_eq4) in [0, 1] matching PyTorch Rank32DualTapTriggerProbe.forward. */
dory2_status_t dory2_sdl_probe_eval(
    const dory2_sdl_probe_t *p,
    const float             *h_l13,        /* [hidden_size] FP32 */
    const float             *h_l37,        /* [hidden_size] FP32 */
    const float              scalars[DORY2_SDL_PROBE_NUM_SCALARS],
    float                   *out_p_gt1,
    float                   *out_p_eq4);

/* Strict IEEE FP32 batched dual-tap probe evaluation over n_tokens contiguous rows. */
dory2_status_t dory2_sdl_probe_eval_batch(
    const dory2_sdl_probe_t *p,
    const float             *h_l13,        /* [n_tokens, hidden_size] FP32 */
    const float             *h_l37,        /* [n_tokens, hidden_size] FP32 */
    const float             *scalars,      /* [n_tokens, 10] FP32 */
    uint32_t                 n_tokens,
    float                   *out_p_gt1,    /* [n_tokens] */
    float                   *out_p_eq4     /* [n_tokens] */);

/* --------------------------------------------------------------------------
 * Per-Token Super Dynamic Looping (SDL) Post-</think> De-Escalation Controller
 *   - DORY2_SDL_OFF:       disabled
 *   - DORY2_SDL_HYBRID_K2: Mode C Deep-Anchor K=2 — immediately drops K=4 -> K=2
 *                          upon emitting </think> (anchor copy (0,3) -> (0,1))
 *   - DORY2_SDL_HYBRID_K1: Mode B a=4 + 3-token conv1d grace — runs 3 tokens at
 *                          K=4 after </think>, then drops K=4 -> K=1 (anchor 3 -> 0)
 * -------------------------------------------------------------------------- */

typedef enum dory2_sdl_mode {
    DORY2_SDL_OFF       = 0,
    DORY2_SDL_HYBRID_K2 = 1,
    DORY2_SDL_HYBRID_K1 = 2
} dory2_sdl_mode_t;

#define DORY2_SDL_HYBRID_K1_GRACE_TOKENS 3u

bool        dory2_sdl_parse_mode(const char *s, dory2_sdl_mode_t *out);
const char *dory2_sdl_mode_name(dory2_sdl_mode_t mode);

typedef struct dory2_sdl_slot_state {
    dory2_sdl_mode_t mode;
    dory2_token_t    think_close_id;
    uint32_t         grace_tokens;
    bool             think_closed;
    uint32_t         grace_rem;
    bool             deescalated;
    uint32_t         deescalations;
    uint32_t         think_tokens;
    uint32_t         answer_tokens;
    uint64_t         sum_k;
} dory2_sdl_slot_state_t;

void     dory2_sdl_slot_init(dory2_sdl_slot_state_t *st, dory2_sdl_mode_t mode, dory2_token_t think_close_id);
uint32_t dory2_sdl_slot_on_token(dory2_sdl_slot_state_t *st, dory2_token_t tok, uint32_t *cur_loops);
void     dory2_sdl_slot_fill_stats(const dory2_sdl_slot_state_t *st, dory2_gen_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* DORY2_SDL_PROBE_H */
