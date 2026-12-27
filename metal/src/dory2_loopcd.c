#include "dory2_spec.h"

#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

/* --------------------------------------------------------------------------
 * Optional decode-time LoopCD (contrastive decoding across loop depths)
 * NOT lossless speculative decoding: shifts the output distribution!
 * OFF by default; logs a single warning if explicitly enabled.
 *   LoopCD-Logits: z' = z_R + omega * (z_R - z_1)
 *   LoopCD-Hidden: h' = h_R + omega * (h_R - h_1)
 * -------------------------------------------------------------------------- */

static _Atomic bool g_loopcd_warned = false;

dory2_loopcd_cfg_t dory2_loopcd_default(void) {
    dory2_loopcd_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.enabled = false;
    cfg.mode = DORY2_LOOPCD_OFF;
    cfg.omega = 0.0f;
    cfg.early_loop = 1u;
    cfg.final_loop = 0u; /* 0 = active target loops K */
    return cfg;
}

dory2_status_t dory2_loopcd_apply_f32(
    const dory2_loopcd_cfg_t *cfg,
    const float              *early_vec,
    const float              *final_vec,
    uint32_t                  n,
    float                    *out_vec)
{
    if (!cfg || !final_vec || !out_vec || n == 0u) return DORY2_ERR_INVALID_ARG;
    if (!cfg->enabled || cfg->mode == DORY2_LOOPCD_OFF || cfg->omega == 0.0f) {
        if (out_vec != final_vec) memmove(out_vec, final_vec, (size_t)n * sizeof(float));
        return DORY2_OK;
    }
    if (!early_vec || !isfinite(cfg->omega)) return DORY2_ERR_INVALID_ARG;
    if (cfg->mode != DORY2_LOOPCD_LOGITS && cfg->mode != DORY2_LOOPCD_HIDDEN) {
        return DORY2_ERR_INVALID_ARG;
    }
    bool expected = false;
    if (atomic_compare_exchange_strong(&g_loopcd_warned, &expected, true)) {
        fprintf(stderr,
                "[loopcd] WARNING: LoopCD (%s, omega=%.3f, early=%u) alters the output distribution "
                "and is NOT lossless speculative decoding; keep unguided z_R for parity/RL logs.\n",
                (cfg->mode == DORY2_LOOPCD_LOGITS) ? "logits" : "hidden",
                (double)cfg->omega,
                cfg->early_loop);
    }
    const float w = cfg->omega;
    for (uint32_t i = 0u; i < n; ++i) {
        float f = final_vec[i];
        float e = early_vec[i];
        out_vec[i] = f + w * (f - e);
    }
    return DORY2_OK;
}
