#include "dory2_spec.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --------------------------------------------------------------------------
 * Method naming & isolated per-engine metrics
 * -------------------------------------------------------------------------- */

const char *dory2_spec_method_name(dory2_spec_method_t m) {
    switch (m) {
        case DORY2_SPEC_NONE:       return "none";
        case DORY2_SPEC_LOOP_DRAFT: return "loop_draft";
        case DORY2_SPEC_SOLOSPEC:   return "solospec";
        case DORY2_SPEC_DFLASH:     return "dflash";
        case DORY2_SPEC_MTP:        return "mtp";
        case DORY2_SPEC_EAGLE:      return "eagle";
        case DORY2_SPEC_NGRAM:      return "ngram";
        case DORY2_SPEC_FLOODGATES: return "floodgates";
        case DORY2_SPEC_LOOPMAX:    return "loopmax";
        default:                    return "unknown";
    }
}

void dory2_spec_metrics_reset(dory2_spec_metrics_t *m, dory2_spec_method_t method) {
    if (!m) return;
    memset(m, 0, sizeof(*m));
    m->method = method;
}

double dory2_spec_metrics_accept_rate(const dory2_spec_metrics_t *m) {
    if (!m || m->tokens_drafted == 0u) return 0.0;
    return (double)m->tokens_accepted / (double)m->tokens_drafted;
}

double dory2_spec_metrics_avg_draft_len(const dory2_spec_metrics_t *m) {
    if (!m || m->rounds == 0u) return 0.0;
    return (double)m->tokens_drafted / (double)m->rounds;
}

/* --------------------------------------------------------------------------
 * Concurrency-aware EMA-MAT controller & per-slot generation tracking
 * -------------------------------------------------------------------------- */

static void slot_reset_internal(dory2_spec_ctrl_t *c, dory2_slot_id_t slot, bool keep_p_min) {
    dory2_spec_slot_state_t *s = &c->slots[slot];
    float saved_p = s->p_min;
    memset(s, 0, sizeof(*s));
    s->p_min = keep_p_min ? saved_p : -1.0f;
    s->kv_gen = ++c->kv_gen_seq;
}

void dory2_spec_ctrl_init(
    dory2_spec_ctrl_t *c,
    float              p_min,
    float              breakeven,
    uint32_t           patience,
    uint32_t           reprobe_interval)
{
    if (!c) return;
    memset(c, 0, sizeof(*c));
    c->default_p_min = (p_min >= 0.0f && p_min <= 1.0f) ? p_min : 0.0f;
    c->ema_alpha = 0.25f;
    c->breakeven_accept = (breakeven >= 0.0f && breakeven <= 1.0f) ? breakeven : 0.0f;
    c->patience = (patience < DORY2_SPEC_DEFAULT_PATIENCE) ? DORY2_SPEC_DEFAULT_PATIENCE : patience;
    c->reprobe_interval = (reprobe_interval == 0u) ? 16u : reprobe_interval;
    c->ridge_computed_rows = 0u;
    c->kv_gen_seq = 1u;
    for (uint32_t i = 0u; i < DORY2_MAX_SLOTS; ++i) {
        c->slots[i].p_min = -1.0f;
        c->slots[i].kv_gen = c->kv_gen_seq;
    }
}

void dory2_spec_ctrl_slot_reset(dory2_spec_ctrl_t *c, dory2_slot_id_t slot) {
    if (!c || slot >= DORY2_MAX_SLOTS) return;
    slot_reset_internal(c, slot, true);
}

void dory2_spec_ctrl_set_p_min(dory2_spec_ctrl_t *c, float new_p_min) {
    if (!c) return;
    float clamped = (new_p_min < 0.0f) ? 0.0f : ((new_p_min > 1.0f) ? 1.0f : new_p_min);
    /* Strict no-op prevents redundant per-step calls from clearing EMA auto-skip. */
    if (fabsf(clamped - c->default_p_min) <= 1.0e-6f) return;
    c->default_p_min = clamped;
    c->slots[0].low_rounds = 0u;
    c->slots[0].skip_remaining = 0u;
}

void dory2_spec_ctrl_set_slot_p_min(dory2_spec_ctrl_t *c, dory2_slot_id_t slot, float new_p_min) {
    if (!c || slot >= DORY2_MAX_SLOTS) return;
    float clamped = (new_p_min < 0.0f) ? -1.0f : ((new_p_min > 1.0f) ? 1.0f : new_p_min);
    dory2_spec_slot_state_t *s = &c->slots[slot];
    if (fabsf(clamped - s->p_min) <= 1.0e-6f) return;
    s->p_min = clamped;
    s->low_rounds = 0u;
    s->skip_remaining = 0u;
}

void dory2_spec_ctrl_set_slot_kv_state(
    dory2_spec_ctrl_t *c,
    dory2_slot_id_t    slot,
    dory2_pos_t        kv_len,
    dory2_pos_t        kv_start,
    uint32_t           conv_window_width)
{
    if (!c || slot >= DORY2_MAX_SLOTS) return;
    dory2_spec_slot_state_t *s = &c->slots[slot];
    if (kv_len <= 0) {
        s->kv_len = 0;
        s->kv_start = 0;
        s->conv_window_width = conv_window_width;
        s->accepted_offset = 0u;
        s->kv_gen = ++c->kv_gen_seq;
        return;
    }
    dory2_pos_t cs = (kv_start < 0) ? 0 : kv_start;
    if (cs > kv_len) cs = kv_len;
    s->kv_len = kv_len;
    s->kv_start = cs;
    if (conv_window_width > 0u) s->conv_window_width = conv_window_width;
}

bool dory2_spec_ctrl_should_draft_ex(
    dory2_spec_ctrl_t *c,
    dory2_slot_id_t    slot,
    uint32_t           active_batch,
    uint32_t           n_draft,
    uint32_t           prio_cap)
{
    if (!c || slot >= DORY2_MAX_SLOTS || prio_cap == 0u || n_draft == 0u) return false;
    if (c->ridge_computed_rows > 0u) {
        uint64_t batch = (active_batch > 0u) ? (uint64_t)active_batch : 1u;
        uint64_t rows = batch * (uint64_t)(n_draft + 1u);
        if (rows > (uint64_t)c->ridge_computed_rows) return false;
    }
    dory2_spec_slot_state_t *s = &c->slots[slot];
    if (s->skip_remaining > 0u) {
        --s->skip_remaining;
        return false;
    }
    return true;
}

bool dory2_spec_ctrl_should_draft(dory2_spec_ctrl_t *c) {
    if (!c) return false;
    return dory2_spec_ctrl_should_draft_ex(c, 0u, 1u, 1u, 1u);
}

void dory2_spec_ctrl_record_round_ex(
    dory2_spec_ctrl_t *c,
    dory2_slot_id_t    slot,
    uint32_t           drafted,
    uint32_t           accepted,
    double             draft_s,
    double             verify_s)
{
    if (!c || slot >= DORY2_MAX_SLOTS) return;
    if (drafted > 0u && draft_s > 0.0 && isfinite(draft_s)) {
        float per_tok_d = (float)(draft_s / (double)drafted);
        c->ema_draft_s = (c->ema_draft_s <= 0.0f)
            ? per_tok_d
            : (c->ema_alpha * per_tok_d + (1.0f - c->ema_alpha) * c->ema_draft_s);
    }
    if (verify_s > 0.0 && isfinite(verify_s)) {
        float vs = (float)verify_s;
        c->ema_verify_s = (c->ema_verify_s <= 0.0f)
            ? vs
            : (c->ema_alpha * vs + (1.0f - c->ema_alpha) * c->ema_verify_s);
    }
    if (drafted == 0u) return;

    uint32_t acc = (accepted > drafted) ? drafted : accepted;
    float rate = (float)acc / (float)drafted;
    float mat = (float)(acc + 1u);
    dory2_spec_slot_state_t *s = &c->slots[slot];
    if (!s->ema_init) {
        s->ema_accept = rate;
        s->ema_mat = mat;
        s->ema_init = true;
    } else {
        s->ema_accept = c->ema_alpha * rate + (1.0f - c->ema_alpha) * s->ema_accept;
        s->ema_mat = c->ema_alpha * mat + (1.0f - c->ema_alpha) * s->ema_mat;
    }
    s->rounds_obs++;
    s->accepted_offset = acc;

    /* Live draft-length-aware breakeven: E[a]/gamma >= per_tok_draft_s / verify_s. */
    float be = c->breakeven_accept;
    if (c->ema_draft_s > 0.0f && c->ema_verify_s > 0.0f) {
        be = c->ema_draft_s / c->ema_verify_s;
        if (be < 0.01f) be = 0.01f;
        if (be > 0.99f) be = 0.99f;
    }
    uint32_t pat = (c->patience < DORY2_SPEC_DEFAULT_PATIENCE)
        ? DORY2_SPEC_DEFAULT_PATIENCE
        : c->patience;
    if (be > 0.0f && s->ema_accept < be) {
        if (++s->low_rounds >= pat) {
            s->skip_remaining = (c->reprobe_interval > 0u) ? c->reprobe_interval : 16u;
            s->low_rounds = 0u;
        }
    } else {
        s->low_rounds = 0u;
    }
}

void dory2_spec_ctrl_record_round(dory2_spec_ctrl_t *c, uint32_t drafted, uint32_t accepted) {
    dory2_spec_ctrl_record_round_ex(c, 0u, drafted, accepted, 0.0, 0.0);
}

static double geom_expected_acc(double alpha, uint32_t g) {
    double sum = 0.0, p = alpha;
    for (uint32_t i = 0u; i < g; ++i) {
        sum += p;
        p *= alpha;
    }
    return sum;
}

uint32_t dory2_spec_ctrl_pick_gamma(
    const dory2_spec_ctrl_t *c,
    dory2_slot_id_t          slot,
    uint32_t                 g_cap,
    double                   t_m1_s,
    double                   v_slope_s,
    double                   t_rb_s)
{
    if (!c || slot >= DORY2_MAX_SLOTS || g_cap == 0u) return 0u;
    if (g_cap == 1u) return 1u;
    const dory2_spec_slot_state_t *s = &c->slots[slot];
    if (!s->ema_init || s->rounds_obs < 2u) {
        return (g_cap > 3u) ? 3u : g_cap;
    }

    double rate = (double)s->ema_accept;
    if (rate < 0.0) rate = 0.0;
    if (rate > 1.0) rate = 1.0;

    /* Recover effective draft length g_ref from ema_mat - 1 = E[acc] and ema_accept = E[acc]/g_ref. */
    uint32_t g_ref = (g_cap > 3u) ? 3u : g_cap;
    if (rate > 0.05 && s->ema_mat >= 1.0f) {
        double est = ((double)s->ema_mat - 1.0) / rate;
        if (isfinite(est) && est >= 0.5) {
            uint32_t gi = (uint32_t)(est + 0.5);
            if (gi < 1u) gi = 1u;
            if (gi > g_cap) gi = g_cap;
            g_ref = gi;
        }
    }

    double alpha = 0.05;
    if (rate >= 0.995) {
        alpha = 0.985;
    } else if (rate > 0.005) {
        double lo = 0.05, hi = 0.99;
        for (int it = 0; it < 12; ++it) {
            double mid = 0.5 * (lo + hi);
            double f = geom_expected_acc(mid, g_ref) / (double)g_ref;
            if (f < rate) lo = mid;
            else hi = mid;
        }
        alpha = 0.5 * (lo + hi);
    }

    double t_m1 = (t_m1_s > 0.0 && isfinite(t_m1_s))
        ? t_m1_s
        : ((c->ema_verify_s > 0.0f && isfinite(c->ema_verify_s)) ? (double)c->ema_verify_s * 0.80 : 0.0215);
    double t_d = (c->ema_draft_s > 0.0f && isfinite(c->ema_draft_s))
        ? (double)c->ema_draft_s
        : (0.45 * t_m1);
    double v_slope = (v_slope_s >= 0.0 && isfinite(v_slope_s)) ? v_slope_s : (0.075 * t_m1);
    double t_rb = (t_rb_s >= 0.0 && isfinite(t_rb_s)) ? t_rb_s : 0.0003;

    uint32_t best_g = 1u;
    double best_tps = -1.0;
    for (uint32_t g = 1u; g <= g_cap; ++g) {
        double emitted = 1.0 + geom_expected_acc(alpha, g);
        double dt = (double)g * t_d + t_m1 + (double)g * v_slope + t_rb;
        double tps = (dt > 0.0) ? (emitted / dt) : 0.0;
        if (tps > best_tps) {
            best_tps = tps;
            best_g = g;
        }
    }
    return best_g;
}

/* --------------------------------------------------------------------------
 * Pure-C bounded N-gram / suffix drafter (zero GPU VRAM)
 * -------------------------------------------------------------------------- */

typedef struct ngram_ring {
    dory2_token_t *toks;        /* [cap] */
    uint32_t       cap;
    uint64_t       total;       /* total tokens appended since reset */
    uint32_t      *ht_pos;      /* [ht_cap] newest (end_idx + 1), 0 = empty */
    uint32_t      *ht_prev_pos; /* [ht_cap] previous (end_idx + 1) so tip repeats keep continuation */
    uint64_t      *ht_hash;     /* [ht_cap] */
    uint32_t      *ht_order;    /* [ht_cap] */
    uint32_t       ht_cap;      /* power of 2 */
} ngram_ring_t;

struct dory2_ngram_ctx {
    dory2_ngram_cfg_t cfg;
    ngram_ring_t      slots[DORY2_MAX_SLOTS];
    ngram_ring_t      shared;
    pthread_mutex_t   shared_mu;
};

static uint32_t next_pow2_u32(uint32_t x) {
    if (x <= 16u) return 16u;
    uint32_t p = 16u;
    while (p < x && p <= (UINT32_MAX >> 1)) p <<= 1;
    return p;
}

static uint64_t hash_span_u64(const dory2_token_t *toks, uint32_t len) {
    uint64_t h = UINT64_C(0xCBF29CE484222325) ^ ((uint64_t)len * UINT64_C(0x9E3779B97F4A7C15));
    for (uint32_t i = 0u; i < len; ++i) {
        uint64_t v = (uint64_t)(uint32_t)toks[i];
        h ^= v + UINT64_C(0x9E3779B97F4A7C15) + (h << 6) + (h >> 2);
        h *= UINT64_C(0x100000001B3);
    }
    h ^= h >> 30;
    h *= UINT64_C(0xBF58476D1CE4E5B9);
    h ^= h >> 27;
    return h;
}

static void ring_free(ngram_ring_t *r) {
    free(r->toks);
    free(r->ht_pos);
    free(r->ht_prev_pos);
    free(r->ht_hash);
    free(r->ht_order);
    memset(r, 0, sizeof(*r));
}

static void ring_clear(ngram_ring_t *r) {
    if (!r) return;
    r->total = 0u;
    if (r->ht_pos && r->ht_cap > 0u) {
        memset(r->ht_pos, 0, (size_t)r->ht_cap * sizeof(uint32_t));
    }
    if (r->ht_prev_pos && r->ht_cap > 0u) {
        memset(r->ht_prev_pos, 0, (size_t)r->ht_cap * sizeof(uint32_t));
    }
}

static dory2_status_t ring_ensure(ngram_ring_t *r, uint32_t hist_cap) {
    if (r->toks) return DORY2_OK;
    if (hist_cap == 0u) return DORY2_ERR_INVALID_ARG;
    uint32_t ht_cap = next_pow2_u32((hist_cap > (UINT32_MAX / 2u)) ? hist_cap : (hist_cap * 2u));
    if (ht_cap > (1u << 22)) ht_cap = (1u << 22);
    r->toks = (dory2_token_t *)calloc(hist_cap, sizeof(dory2_token_t));
    r->ht_pos = (uint32_t *)calloc(ht_cap, sizeof(uint32_t));
    r->ht_prev_pos = (uint32_t *)calloc(ht_cap, sizeof(uint32_t));
    r->ht_hash = (uint64_t *)calloc(ht_cap, sizeof(uint64_t));
    r->ht_order = (uint32_t *)calloc(ht_cap, sizeof(uint32_t));
    if (!r->toks || !r->ht_pos || !r->ht_prev_pos || !r->ht_hash || !r->ht_order) {
        ring_free(r);
        return DORY2_ERR_NOMEM;
    }
    r->cap = hist_cap;
    r->ht_cap = ht_cap;
    r->total = 0u;
    return DORY2_OK;
}

static void ring_ht_insert(ngram_ring_t *r, uint64_t h, uint32_t order, uint32_t end_abs_plus1) {
    if (!r->ht_pos || r->ht_cap == 0u) return;
    uint32_t mask = r->ht_cap - 1u;
    uint32_t idx = (uint32_t)h & mask;
    /* Bounded 4-probe replace-oldest policy keeps lookup O(1) with zero resizing. */
    uint32_t victim = idx;
    uint32_t min_pos = UINT32_MAX;
    bool same_key = false;
    for (uint32_t p = 0u; p < 4u; ++p) {
        uint32_t slot = (idx + p) & mask;
        if (r->ht_pos[slot] == 0u) {
            victim = slot;
            break;
        }
        if (r->ht_hash[slot] == h && r->ht_order[slot] == order) {
            victim = slot;
            same_key = true;
            break;
        }
        if (r->ht_pos[slot] < min_pos) {
            min_pos = r->ht_pos[slot];
            victim = slot;
        }
    }
    if (same_key) {
        if (r->ht_pos[victim] != end_abs_plus1) {
            r->ht_prev_pos[victim] = r->ht_pos[victim];
        }
    } else {
        r->ht_prev_pos[victim] = 0u;
    }
    r->ht_hash[victim] = h;
    r->ht_order[victim] = order;
    r->ht_pos[victim] = end_abs_plus1;
}

static void ring_ingest(ngram_ring_t *r, const dory2_ngram_cfg_t *cfg, const dory2_token_t *toks, size_t n_toks) {
    for (size_t i = 0u; i < n_toks; ++i) {
        uint32_t write_idx = (uint32_t)(r->total % (uint64_t)r->cap);
        r->toks[write_idx] = toks[i];
        r->total++;
        uint32_t valid_len = (r->total < (uint64_t)r->cap) ? (uint32_t)r->total : r->cap;
        uint32_t end_plus1 = (uint32_t)((r->total > (uint64_t)UINT32_MAX) ? UINT32_MAX : r->total);
        uint32_t max_o = (cfg->max_order < valid_len) ? cfg->max_order : valid_len;
        dory2_token_t span[DORY2_SPEC_MAX_NGRAM_ORDER];
        for (uint32_t o = cfg->min_order; o <= max_o; ++o) {
            for (uint32_t j = 0u; j < o; ++j) {
                uint64_t abs_p = r->total - (uint64_t)o + (uint64_t)j;
                span[j] = r->toks[(uint32_t)(abs_p % (uint64_t)r->cap)];
            }
            ring_ht_insert(r, hash_span_u64(span, o), o, end_plus1);
        }
    }
}

static uint32_t ring_lookup(
    const ngram_ring_t  *r,
    uint32_t             min_order,
    uint32_t             max_order,
    const dory2_token_t *recent,
    size_t               n_recent,
    dory2_token_t       *out_toks,
    uint32_t             max_draft)
{
    if (!r->toks || !r->ht_pos || r->total == 0u || max_draft == 0u) return 0u;
    if (r->total > (uint64_t)UINT32_MAX) return 0u;
    uint32_t total = (uint32_t)r->total;
    uint32_t lo_abs = (total > r->cap) ? (total - r->cap) : 0u;
    uint32_t mask = r->ht_cap - 1u;
    uint32_t hi_o = (max_order < n_recent) ? max_order : (uint32_t)n_recent;

    for (uint32_t o = hi_o; o >= min_order; --o) {
        const dory2_token_t *needle = recent + (n_recent - o);
        uint64_t h = hash_span_u64(needle, o);
        uint32_t idx = (uint32_t)h & mask;
        for (uint32_t p = 0u; p < 4u; ++p) {
            uint32_t slot = (idx + p) & mask;
            uint32_t end_plus1 = r->ht_pos[slot];
            if (end_plus1 == 0u) break;
            if (r->ht_hash[slot] != h || r->ht_order[slot] != o) continue;
            uint32_t cands[2] = { r->ht_pos[slot], r->ht_prev_pos[slot] };
            for (int ci = 0; ci < 2; ++ci) {
                uint32_t ep1 = cands[ci];
                if (ep1 == 0u || ep1 >= total) continue; /* Need >= 1 continuation token after match. */
                if (ep1 < o || (ep1 - o) < lo_abs) continue;
                uint32_t start_abs = ep1 - o;
                bool match = true;
                for (uint32_t j = 0u; j < o; ++j) {
                    if (r->toks[(start_abs + j) % r->cap] != needle[j]) {
                        match = false;
                        break;
                    }
                }
                if (!match) continue;
                uint32_t avail = total - ep1;
                uint32_t emit = (avail < max_draft) ? avail : max_draft;
                for (uint32_t k = 0u; k < emit; ++k) {
                    out_toks[k] = r->toks[(ep1 + k) % r->cap];
                }
                return emit;
            }
        }
        if (o == 0u) break;
    }
    return 0u;
}

dory2_status_t dory2_ngram_create(dory2_ngram_ctx_t **out, const dory2_ngram_cfg_t *cfg) {
    if (!out) return DORY2_ERR_INVALID_ARG;
    *out = NULL;
    dory2_ngram_ctx_t *ng = (dory2_ngram_ctx_t *)calloc(1u, sizeof(*ng));
    if (!ng) return DORY2_ERR_NOMEM;
    dory2_ngram_cfg_t c;
    if (cfg) {
        c = *cfg;
    } else {
        memset(&c, 0, sizeof(c));
    }
    if (c.max_order == 0u) c.max_order = DORY2_SPEC_DEFAULT_NGRAM_ORDER;
    if (c.max_order > DORY2_SPEC_MAX_NGRAM_ORDER) c.max_order = DORY2_SPEC_MAX_NGRAM_ORDER;
    if (c.min_order == 0u) c.min_order = 2u;
    if (c.min_order > c.max_order) c.min_order = c.max_order;
    if (c.max_draft_tokens == 0u) c.max_draft_tokens = 4u;
    if (c.max_draft_tokens > DORY2_SPEC_MAX_TREE_NODES) c.max_draft_tokens = DORY2_SPEC_MAX_TREE_NODES;
    if (c.max_history_per_slot == 0u) c.max_history_per_slot = 32768u;
    if (c.max_history_per_slot > 262144u) c.max_history_per_slot = 262144u;
    if (c.max_shared_tokens > 262144u) c.max_shared_tokens = 262144u;
    ng->cfg = c;
    pthread_mutex_init(&ng->shared_mu, NULL);
    *out = ng;
    return DORY2_OK;
}

void dory2_ngram_destroy(dory2_ngram_ctx_t *ng) {
    if (!ng) return;
    for (uint32_t s = 0u; s < DORY2_MAX_SLOTS; ++s) ring_free(&ng->slots[s]);
    ring_free(&ng->shared);
    pthread_mutex_destroy(&ng->shared_mu);
    free(ng);
}

void dory2_ngram_slot_reset(dory2_ngram_ctx_t *ng, dory2_slot_id_t slot) {
    if (!ng || slot >= DORY2_MAX_SLOTS) return;
    ring_clear(&ng->slots[slot]);
}

dory2_status_t dory2_ngram_ingest(
    dory2_ngram_ctx_t   *ng,
    dory2_slot_id_t      slot,
    const dory2_token_t *toks,
    size_t               n_toks,
    bool                 add_shared)
{
    if (!ng || slot >= DORY2_MAX_SLOTS || (!toks && n_toks > 0u)) return DORY2_ERR_INVALID_ARG;
    if (n_toks == 0u) return DORY2_OK;
    dory2_status_t st = ring_ensure(&ng->slots[slot], ng->cfg.max_history_per_slot);
    if (st != DORY2_OK) return st;
    ring_ingest(&ng->slots[slot], &ng->cfg, toks, n_toks);
    if (add_shared && ng->cfg.max_shared_tokens > 0u) {
        pthread_mutex_lock(&ng->shared_mu);
        st = ring_ensure(&ng->shared, ng->cfg.max_shared_tokens);
        if (st == DORY2_OK) ring_ingest(&ng->shared, &ng->cfg, toks, n_toks);
        pthread_mutex_unlock(&ng->shared_mu);
        if (st != DORY2_OK) return st;
    }
    return DORY2_OK;
}

uint32_t dory2_ngram_draft(
    const dory2_ngram_ctx_t *ng,
    dory2_slot_id_t          slot,
    const dory2_token_t     *recent,
    size_t                   n_recent,
    dory2_token_t           *out_toks,
    uint32_t                 max_draft)
{
    if (!ng || slot >= DORY2_MAX_SLOTS || !recent || !out_toks || max_draft == 0u) return 0u;
    if (n_recent < ng->cfg.min_order) return 0u;
    uint32_t cap = (max_draft < ng->cfg.max_draft_tokens) ? max_draft : ng->cfg.max_draft_tokens;
    uint32_t got = ring_lookup(&ng->slots[slot], ng->cfg.min_order, ng->cfg.max_order,
                               recent, n_recent, out_toks, cap);
    if (got > 0u) return got;
    if (ng->cfg.max_shared_tokens > 0u) {
        pthread_mutex_t *mu = (pthread_mutex_t *)&ng->shared_mu;
        pthread_mutex_lock(mu);
        if (ng->shared.toks) {
            got = ring_lookup(&ng->shared, ng->cfg.min_order, ng->cfg.max_order,
                              recent, n_recent, out_toks, cap);
        }
        pthread_mutex_unlock(mu);
    }
    return got;
}

/* --------------------------------------------------------------------------
 * External drafter plugin registry (SoloSpec / DFlash2 / Floodgates / MTP / EAGLE)
 * -------------------------------------------------------------------------- */

#define DORY2_MAX_SPEC_METHODS 16u

static pthread_mutex_t          g_drafter_mu = PTHREAD_MUTEX_INITIALIZER;
static const dory2_spec_drafter_ops_t *g_drafters[DORY2_MAX_SPEC_METHODS];

dory2_status_t dory2_spec_drafter_register(dory2_spec_method_t method, const dory2_spec_drafter_ops_t *ops) {
    if ((uint32_t)method >= DORY2_MAX_SPEC_METHODS) return DORY2_ERR_INVALID_ARG;
    if (ops && (!ops->name || !ops->load || !ops->destroy || !ops->draft)) return DORY2_ERR_INVALID_ARG;
    pthread_mutex_lock(&g_drafter_mu);
    g_drafters[(uint32_t)method] = ops;
    pthread_mutex_unlock(&g_drafter_mu);
    return DORY2_OK;
}

static void write_err(char *buf, size_t cap, const char *msg) {
    if (!buf || cap == 0u || !msg) return;
    snprintf(buf, cap, "%s", msg);
}

dory2_status_t dory2_spec_drafter_probe(
    const dory2_spec_cfg_t *cfg,
    const dory2_geom_t     *geom,
    dory2_drafter_meta_t   *out_meta,
    char                   *err_buf,
    size_t                  err_cap)
{
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!cfg) {
        write_err(err_buf, err_cap, "spec config is NULL");
        return DORY2_ERR_INVALID_ARG;
    }
    if (out_meta) memset(out_meta, 0, sizeof(*out_meta));
    dory2_spec_method_t m = cfg->method;
    if (m == DORY2_SPEC_NONE || m == DORY2_SPEC_LOOP_DRAFT || m == DORY2_SPEC_NGRAM) {
        if (out_meta) {
            out_meta->method = m;
            out_meta->block_size = cfg->num_spec_tokens;
            out_meta->is_approximate = false;
        }
        return DORY2_OK;
    }
    if ((uint32_t)m >= DORY2_MAX_SPEC_METHODS) {
        write_err(err_buf, err_cap, "unknown speculative decoding method");
        return DORY2_ERR_INVALID_ARG;
    }
    if (!cfg->drafter_path || cfg->drafter_path[0] == '\0') {
        if (err_buf && err_cap > 0u) {
            snprintf(
                err_buf, err_cap,
                "NVIDIA ships no external Dory 2.0 drafter for --spec %s; "
                "pass --drafter-path <file> or use --spec none / loop_draft / ngram",
                dory2_spec_method_name(m));
        }
        return DORY2_ERR_NOT_FOUND;
    }

    pthread_mutex_lock(&g_drafter_mu);
    const dory2_spec_drafter_ops_t *ops = g_drafters[(uint32_t)m];
    pthread_mutex_unlock(&g_drafter_mu);
    if (!ops) {
        if (err_buf && err_cap > 0u) {
            snprintf(
                err_buf, err_cap,
                "no drafter loader registered for --spec %s (path=%s); "
                "NVIDIA ships no Dory 2.0 checkpoint for this drafter",
                dory2_spec_method_name(m), cfg->drafter_path);
        }
        return DORY2_ERR_NOT_FOUND;
    }

    void *tmp_ctx = NULL;
    dory2_drafter_meta_t local_meta;
    memset(&local_meta, 0, sizeof(local_meta));
    dory2_status_t st = ops->load(&tmp_ctx, cfg, geom, &local_meta);
    if (st != DORY2_OK) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "failed to load %s drafter from %s: %s",
                     ops->name, cfg->drafter_path, dory2_status_str(st));
        }
        return st;
    }
    if (out_meta) *out_meta = local_meta;
    if (tmp_ctx) ops->destroy(tmp_ctx);
    return DORY2_OK;
}

/* --------------------------------------------------------------------------
 * Lossless greedy & sparse/exact filtered rejection sampling
 * -------------------------------------------------------------------------- */

static uint32_t argmax_f32(const float *x, uint32_t n) {
    uint32_t best = 0u;
    float bv = -INFINITY;
    for (uint32_t i = 0u; i < n; ++i) {
        float v = x[i];
        if (isfinite(v) && v > bv) {
            bv = v;
            best = i;
        }
    }
    return best;
}

dory2_status_t dory2_spec_verify_greedy(
    const float             *target_logits,
    uint32_t                 vocab_size,
    const dory2_token_t     *draft_toks,
    uint32_t                 n_draft,
    dory2_spec_verify_out_t *out)
{
    if (!target_logits || vocab_size == 0u || !out || n_draft > DORY2_SPEC_MAX_TREE_NODES) {
        return DORY2_ERR_INVALID_ARG;
    }
    if (n_draft > 0u && !draft_toks) return DORY2_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    for (uint32_t i = 0u; i < n_draft; ++i) {
        dory2_token_t t_tok = (dory2_token_t)argmax_f32(target_logits + (size_t)i * vocab_size, vocab_size);
        out->emitted[out->n_emitted++] = t_tok;
        if (t_tok == draft_toks[i]) {
            ++out->n_accepted;
        } else {
            return DORY2_OK;
        }
    }
    out->emitted[out->n_emitted++] = (dory2_token_t)argmax_f32(target_logits + (size_t)n_draft * vocab_size, vocab_size);
    return DORY2_OK;
}

typedef struct cand_id_val {
    dory2_token_t id;
    float         val;
} cand_id_val_t;

static int cmp_cand_desc(const void *a, const void *b) {
    const cand_id_val_t *pa = (const cand_id_val_t *)a;
    const cand_id_val_t *pb = (const cand_id_val_t *)b;
    if (pb->val > pa->val) return 1;
    if (pb->val < pa->val) return -1;
    return (pa->id < pb->id) ? -1 : ((pa->id > pb->id) ? 1 : 0);
}

static float lookup_q_prob(
    dory2_token_t        tok,
    dory2_token_t        draft_tok,
    float                draft_prob,
    const dory2_token_t *q_ids,
    const float         *q_probs,
    uint32_t             q_stride)
{
    if (q_ids && q_probs && q_stride > 0u) {
        for (uint32_t k = 0u; k < q_stride; ++k) {
            if (q_ids[k] == tok) return (q_probs[k] > 0.0f) ? q_probs[k] : 0.0f;
        }
        return 0.0f;
    }
    return (tok == draft_tok && draft_prob > 0.0f) ? draft_prob : 0.0f;
}

/* Attempts zero-alloc exact sparse filtering on stack (<= 256 kept tokens).
 * Returns true if the stack result is mathematically exact for (top_k, top_p, min_p). */
static bool try_sparse_filtered_row(
    const float                *logits,
    uint32_t                    vocab_size,
    const dory2_sampling_cfg_t *s,
    dory2_token_t              *out_ids,
    float                      *out_probs,
    uint32_t                   *out_kept)
{
    const uint32_t top_k = s->top_k;
    const bool has_topk = (top_k > 0u && top_k < vocab_size);
    const bool has_topp = (s->top_p > 0.0f && s->top_p < 1.0f);
    const bool has_minp = (s->min_p > 0.0f);
    if (!has_topk && !has_topp && !has_minp) return false;
    if (has_topk && top_k > DORY2_SPEC_MAX_CANDS_STACK) return false;

    const uint32_t kcap = has_topk ? top_k : DORY2_SPEC_MAX_CANDS_STACK;
    float cvals[DORY2_SPEC_MAX_CANDS_STACK];
    uint32_t filled = 0u;
    float max_v = -INFINITY;

    for (uint32_t i = 0u; i < vocab_size; ++i) {
        float v = logits[i];
        if (!isfinite(v)) continue;
        if (v > max_v) max_v = v;
        if (filled == kcap && v <= cvals[filled - 1u]) continue;
        uint32_t pos = filled;
        if (filled < kcap) ++filled;
        else pos = kcap - 1u;
        while (pos > 0u && v > cvals[pos - 1u]) {
            out_ids[pos] = out_ids[pos - 1u];
            cvals[pos] = cvals[pos - 1u];
            --pos;
        }
        out_ids[pos] = (dory2_token_t)i;
        cvals[pos] = v;
    }
    if (filled == 0u || !isfinite(max_v)) {
        out_ids[0] = 0;
        out_probs[0] = 1.0f;
        *out_kept = 1u;
        return true;
    }

    const double inv_t = 1.0 / (double)s->temperature;
    double wbuf[DORY2_SPEC_MAX_CANDS_STACK];
    double stack_sum = 0.0;
    for (uint32_t i = 0u; i < filled; ++i) {
        double w = exp(((double)cvals[i] - (double)max_v) * inv_t);
        wbuf[i] = w;
        stack_sum += w;
    }

    /* When top_k is disabled (or > filled), check whether top-256 already captures the
     * full exact min_p / top_p support relative to the true full-vocab denominator. */
    double denom = stack_sum;
    if (!has_topk && filled == DORY2_SPEC_MAX_CANDS_STACK && vocab_size > DORY2_SPEC_MAX_CANDS_STACK) {
        double full_sum = 0.0;
        for (uint32_t i = 0u; i < vocab_size; ++i) {
            float v = logits[i];
            if (isfinite(v)) full_sum += exp(((double)v - (double)max_v) * inv_t);
        }
        denom = full_sum;
        double min_w_kept = wbuf[filled - 1u];
        bool minp_closed = has_minp && (min_w_kept < (double)s->min_p * wbuf[0]);
        bool topp_closed = has_topp && (stack_sum >= (double)s->top_p * full_sum);
        if (has_minp && !minp_closed) return false;
        if (!has_minp && has_topp && !topp_closed) return false;
    }

    uint32_t n_valid = filled;
    double filtered_sum = 0.0;
    if (has_minp) {
        double thr = (double)s->min_p * wbuf[0];
        for (uint32_t i = 0u; i < filled; ++i) {
            if (wbuf[i] < thr) {
                n_valid = i;
                break;
            }
            filtered_sum += wbuf[i];
        }
        if (n_valid == 0u) n_valid = 1u;
    } else {
        filtered_sum = stack_sum;
    }

    uint32_t kept = n_valid;
    double kept_sum = 0.0;
    if (has_topp) {
        double top_p_lim = (double)s->top_p;
        /* Match dory2_sample_logits: top_p compares against normalized mass of post-min_p support. */
        double norm_base = (has_topk || has_minp) ? filtered_sum : denom;
        double cum = 0.0;
        for (uint32_t i = 0u; i < n_valid; ++i) {
            kept_sum += wbuf[i];
            cum += (norm_base > 0.0) ? (wbuf[i] / norm_base) : 0.0;
            if (cum >= top_p_lim) {
                kept = i + 1u;
                break;
            }
        }
    } else {
        kept_sum = filtered_sum;
    }
    if (kept == 0u || kept_sum <= 0.0 || !isfinite(kept_sum)) {
        out_probs[0] = 1.0f;
        *out_kept = 1u;
        return true;
    }
    double inv_kept = 1.0 / kept_sum;
    for (uint32_t i = 0u; i < kept; ++i) out_probs[i] = (float)(wbuf[i] * inv_kept);
    *out_kept = kept;
    return true;
}

static dory2_status_t compute_full_filtered_probs(
    const float                *logits,
    uint32_t                    vocab_size,
    const dory2_sampling_cfg_t *s,
    float                      *out_p)
{
    float max_v = -INFINITY;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        if (isfinite(logits[i]) && logits[i] > max_v) max_v = logits[i];
    }
    if (!isfinite(max_v)) {
        memset(out_p, 0, (size_t)vocab_size * sizeof(float));
        out_p[0] = 1.0f;
        return DORY2_OK;
    }
    const double inv_t = 1.0 / (double)s->temperature;
    double sum = 0.0;
    float max_p = 0.0f;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        float v = isfinite(logits[i]) ? (float)exp(((double)logits[i] - (double)max_v) * inv_t) : 0.0f;
        out_p[i] = v;
        sum += (double)v;
    }
    float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        out_p[i] *= inv_sum;
        if (out_p[i] > max_p) max_p = out_p[i];
    }
    if (s->min_p > 0.0f) {
        float thr = s->min_p * max_p;
        double s2 = 0.0;
        for (uint32_t i = 0u; i < vocab_size; ++i) {
            if (out_p[i] < thr) out_p[i] = 0.0f;
            else s2 += (double)out_p[i];
        }
        if (s2 > 0.0) {
            float is2 = (float)(1.0 / s2);
            for (uint32_t i = 0u; i < vocab_size; ++i) out_p[i] *= is2;
        }
    }
    bool has_topk = (s->top_k > 0u && s->top_k < vocab_size);
    bool has_topp = (s->top_p > 0.0f && s->top_p < 1.0f);
    if (has_topk || has_topp) {
        size_t n_nz = 0u;
        for (uint32_t i = 0u; i < vocab_size; ++i) if (out_p[i] > 0.0f) ++n_nz;
        cand_id_val_t *cands = (cand_id_val_t *)malloc((n_nz ? n_nz : 1u) * sizeof(cand_id_val_t));
        if (!cands) return DORY2_ERR_NOMEM;
        size_t pos = 0u;
        for (uint32_t i = 0u; i < vocab_size; ++i) {
            if (out_p[i] > 0.0f) {
                cands[pos].id = (dory2_token_t)i;
                cands[pos].val = out_p[i];
                ++pos;
            }
        }
        qsort(cands, pos, sizeof(cand_id_val_t), cmp_cand_desc);
        size_t cut = pos;
        if (has_topk && s->top_k < cut) cut = s->top_k;
        if (has_topp) {
            double cum = 0.0;
            for (size_t i = 0u; i < cut; ++i) {
                cum += (double)cands[i].val;
                if (cum >= (double)s->top_p) {
                    cut = i + 1u;
                    break;
                }
            }
        }
        if (cut == 0u && pos > 0u) cut = 1u;
        memset(out_p, 0, (size_t)vocab_size * sizeof(float));
        double kept = 0.0;
        for (size_t i = 0u; i < cut; ++i) kept += (double)cands[i].val;
        float inv_k = (kept > 0.0) ? (float)(1.0 / kept) : 0.0f;
        for (size_t i = 0u; i < cut; ++i) out_p[(uint32_t)cands[i].id] = cands[i].val * inv_k;
        free(cands);
    }
    return DORY2_OK;
}

dory2_status_t dory2_spec_verify_sampled_sparse(
    const float                *target_logits,
    const dory2_token_t        *draft_toks,
    const float                *draft_probs,
    const dory2_token_t        *q_cand_ids,
    const float                *q_cand_probs,
    uint32_t                    q_stride,
    uint32_t                    vocab_size,
    uint32_t                    n_draft,
    const dory2_sampling_cfg_t *sampling,
    dory2_rng_t                *rng,
    dory2_spec_verify_out_t    *out,
    float                      *optional_scratch_p)
{
    if (!target_logits || vocab_size == 0u || !out || !sampling || n_draft > DORY2_SPEC_MAX_TREE_NODES) {
        return DORY2_ERR_INVALID_ARG;
    }
    if (sampling->temperature <= 1.0e-6f) {
        return dory2_spec_verify_greedy(target_logits, vocab_size, draft_toks, n_draft, out);
    }
    if (n_draft > 0u && (!draft_toks || !draft_probs)) return DORY2_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));

    float *full_p = optional_scratch_p;
    bool own_full = false;

    for (uint32_t i = 0u; i < n_draft; ++i) {
        dory2_token_t dt = draft_toks[i];
        if (dt < 0 || (uint32_t)dt >= vocab_size) {
            if (own_full) free(full_p);
            return DORY2_ERR_INVALID_ARG;
        }
        const float *row = target_logits + (size_t)i * vocab_size;
        const dory2_token_t *qi_ids = (q_cand_ids && q_stride > 0u) ? (q_cand_ids + (size_t)i * q_stride) : NULL;
        const float *qi_p = (q_cand_probs && q_stride > 0u) ? (q_cand_probs + (size_t)i * q_stride) : NULL;
        float q_d = lookup_q_prob(dt, dt, draft_probs[i], qi_ids, qi_p, q_stride);

        dory2_token_t s_ids[DORY2_SPEC_MAX_CANDS_STACK];
        float s_p[DORY2_SPEC_MAX_CANDS_STACK];
        uint32_t n_kept = 0u;
        if (try_sparse_filtered_row(row, vocab_size, sampling, s_ids, s_p, &n_kept)) {
            float p_d = 0.0f;
            for (uint32_t j = 0u; j < n_kept; ++j) {
                if (s_ids[j] == dt) { p_d = s_p[j]; break; }
            }
            float acc_p = (q_d > 0.0f) ? (p_d / q_d) : ((p_d > 0.0f) ? 1.0f : 0.0f);
            if (acc_p > 1.0f) acc_p = 1.0f;
            if (dory2_rng_f32_01(rng) < acc_p) {
                out->emitted[out->n_emitted++] = dt;
                ++out->n_accepted;
                continue;
            }
            double rsum = 0.0;
            for (uint32_t j = 0u; j < n_kept; ++j) {
                float q_j = lookup_q_prob(s_ids[j], dt, draft_probs[i], qi_ids, qi_p, q_stride);
                float diff = s_p[j] - q_j;
                s_p[j] = (diff > 0.0f) ? diff : 0.0f;
                rsum += (double)s_p[j];
            }
            dory2_token_t corr = s_ids[0];
            if (rsum > 0.0 && isfinite(rsum)) {
                double u = (double)dory2_rng_f32_01(rng) * rsum, acc = 0.0;
                corr = s_ids[n_kept - 1u];
                for (uint32_t j = 0u; j < n_kept; ++j) {
                    acc += (double)s_p[j];
                    if (u < acc) { corr = s_ids[j]; break; }
                }
            } else {
                corr = (dory2_token_t)argmax_f32(row, vocab_size);
            }
            out->emitted[out->n_emitted++] = corr;
            if (own_full) free(full_p);
            return DORY2_OK;
        }

        if (!full_p) {
            full_p = (float *)malloc((size_t)vocab_size * sizeof(float));
            if (!full_p) return DORY2_ERR_NOMEM;
            own_full = true;
        }
        dory2_status_t st = compute_full_filtered_probs(row, vocab_size, sampling, full_p);
        if (st != DORY2_OK) { if (own_full) free(full_p); return st; }

        float p_d = full_p[(uint32_t)dt];
        float acc_p = (q_d > 0.0f) ? (p_d / q_d) : ((p_d > 0.0f) ? 1.0f : 0.0f);
        if (acc_p > 1.0f) acc_p = 1.0f;
        if (dory2_rng_f32_01(rng) < acc_p) {
            out->emitted[out->n_emitted++] = dt;
            ++out->n_accepted;
            continue;
        }
        if (qi_ids && qi_p && q_stride > 0u) {
            for (uint32_t k = 0u; k < q_stride; ++k) {
                dory2_token_t cid = qi_ids[k];
                if (cid >= 0 && (uint32_t)cid < vocab_size) {
                    float qv = (qi_p[k] > 0.0f) ? qi_p[k] : 0.0f;
                    float diff = full_p[(uint32_t)cid] - qv;
                    full_p[(uint32_t)cid] = (diff > 0.0f) ? diff : 0.0f;
                }
            }
        } else {
            float diff = full_p[(uint32_t)dt] - ((q_d > 0.0f) ? q_d : 0.0f);
            full_p[(uint32_t)dt] = (diff > 0.0f) ? diff : 0.0f;
        }
        double rsum = 0.0;
        for (uint32_t v = 0u; v < vocab_size; ++v) rsum += (double)full_p[v];
        dory2_token_t corr = 0;
        if (rsum > 0.0 && isfinite(rsum)) {
            double u = (double)dory2_rng_f32_01(rng) * rsum, acc = 0.0;
            corr = (dory2_token_t)(vocab_size - 1u);
            for (uint32_t v = 0u; v < vocab_size; ++v) {
                if (full_p[v] <= 0.0f) continue;
                acc += (double)full_p[v];
                corr = (dory2_token_t)v;
                if (u < acc) break;
            }
        } else {
            corr = (dory2_token_t)argmax_f32(row, vocab_size);
        }
        out->emitted[out->n_emitted++] = corr;
        if (own_full) free(full_p);
        return DORY2_OK;
    }

    const float *bonus_row = target_logits + (size_t)n_draft * vocab_size;
    dory2_token_t b_ids[DORY2_SPEC_MAX_CANDS_STACK];
    float b_p[DORY2_SPEC_MAX_CANDS_STACK];
    uint32_t b_kept = 0u;
    if (try_sparse_filtered_row(bonus_row, vocab_size, sampling, b_ids, b_p, &b_kept)) {
        double u = (double)dory2_rng_f32_01(rng), acc = 0.0;
        dory2_token_t tok = b_ids[b_kept - 1u];
        for (uint32_t j = 0u; j < b_kept; ++j) {
            acc += (double)b_p[j];
            if (u < acc) { tok = b_ids[j]; break; }
        }
        out->emitted[out->n_emitted++] = tok;
    } else {
        out->emitted[out->n_emitted++] = dory2_sample_logits(bonus_row, vocab_size, sampling, rng, NULL, full_p);
    }
    if (own_full) free(full_p);
    return DORY2_OK;
}

dory2_status_t dory2_spec_verify_sampled(
    const float                *target_logits,
    const float                *draft_probs,
    uint32_t                    vocab_size,
    const dory2_token_t        *draft_toks,
    uint32_t                    n_draft,
    const dory2_sampling_cfg_t *sampling,
    dory2_rng_t                *rng,
    dory2_spec_verify_out_t    *out,
    float                      *scratch_p)
{
    return dory2_spec_verify_sampled_sparse(
        target_logits, draft_toks, draft_probs, NULL, NULL, 0u,
        vocab_size, n_draft, sampling, rng, out, scratch_p);
}

dory2_status_t dory2_spec_verify_sampled_from_logits(
    const float                *target_logits,
    const float                *draft_logits,
    const dory2_token_t        *draft_toks,
    uint32_t                    vocab_size,
    uint32_t                    n_draft,
    const dory2_sampling_cfg_t *sampling,
    dory2_rng_t                *rng,
    dory2_spec_verify_out_t    *out,
    float                      *scratch_p,
    float                      *scratch_q)
{
    if (!target_logits || vocab_size == 0u || !out || !sampling || n_draft > DORY2_SPEC_MAX_TREE_NODES) {
        return DORY2_ERR_INVALID_ARG;
    }
    if (sampling->temperature <= 1.0e-6f) {
        return dory2_spec_verify_greedy(target_logits, vocab_size, draft_toks, n_draft, out);
    }
    if (n_draft > 0u && (!draft_logits || !draft_toks)) return DORY2_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));

    float *full_p = scratch_p;
    float *full_q = scratch_q;
    bool own_p = false, own_q = false;

    for (uint32_t i = 0u; i < n_draft; ++i) {
        dory2_token_t dt = draft_toks[i];
        if (dt < 0 || (uint32_t)dt >= vocab_size) {
            if (own_p) free(full_p);
            if (own_q) free(full_q);
            return DORY2_ERR_INVALID_ARG;
        }
        const float *t_row = target_logits + (size_t)i * vocab_size;
        const float *q_row = draft_logits + (size_t)i * vocab_size;

        dory2_token_t t_ids[DORY2_SPEC_MAX_CANDS_STACK];
        float t_p[DORY2_SPEC_MAX_CANDS_STACK];
        dory2_token_t q_ids[DORY2_SPEC_MAX_CANDS_STACK];
        float q_p[DORY2_SPEC_MAX_CANDS_STACK];
        uint32_t t_kept = 0u, q_kept = 0u;
        bool t_sparse = try_sparse_filtered_row(t_row, vocab_size, sampling, t_ids, t_p, &t_kept);
        bool q_sparse = try_sparse_filtered_row(q_row, vocab_size, sampling, q_ids, q_p, &q_kept);

        if (t_sparse && q_sparse) {
            float p_d = 0.0f, q_d = 0.0f;
            for (uint32_t j = 0u; j < t_kept; ++j) if (t_ids[j] == dt) { p_d = t_p[j]; break; }
            for (uint32_t j = 0u; j < q_kept; ++j) if (q_ids[j] == dt) { q_d = q_p[j]; break; }
            float acc_p = (q_d > 0.0f) ? (p_d / q_d) : ((p_d > 0.0f) ? 1.0f : 0.0f);
            if (acc_p > 1.0f) acc_p = 1.0f;
            if (dory2_rng_f32_01(rng) < acc_p) {
                out->emitted[out->n_emitted++] = dt;
                ++out->n_accepted;
                continue;
            }
            double rsum = 0.0;
            for (uint32_t j = 0u; j < t_kept; ++j) {
                float q_v = lookup_q_prob(t_ids[j], dt, 0.0f, q_ids, q_p, q_kept);
                float diff = t_p[j] - q_v;
                t_p[j] = (diff > 0.0f) ? diff : 0.0f;
                rsum += (double)t_p[j];
            }
            dory2_token_t corr = t_ids[0];
            if (rsum > 0.0 && isfinite(rsum)) {
                double u = (double)dory2_rng_f32_01(rng) * rsum, acc = 0.0;
                corr = t_ids[t_kept - 1u];
                for (uint32_t j = 0u; j < t_kept; ++j) {
                    acc += (double)t_p[j];
                    if (u < acc) { corr = t_ids[j]; break; }
                }
            } else {
                corr = (dory2_token_t)argmax_f32(t_row, vocab_size);
            }
            out->emitted[out->n_emitted++] = corr;
            if (own_p) free(full_p);
            if (own_q) free(full_q);
            return DORY2_OK;
        }

        if (!full_p) {
            full_p = (float *)malloc((size_t)vocab_size * sizeof(float));
            if (!full_p) { if (own_q) free(full_q); return DORY2_ERR_NOMEM; }
            own_p = true;
        }
        if (!full_q) {
            full_q = (float *)malloc((size_t)vocab_size * sizeof(float));
            if (!full_q) { if (own_p) free(full_p); return DORY2_ERR_NOMEM; }
            own_q = true;
        }
        dory2_status_t st = compute_full_filtered_probs(t_row, vocab_size, sampling, full_p);
        if (st == DORY2_OK) st = compute_full_filtered_probs(q_row, vocab_size, sampling, full_q);
        if (st != DORY2_OK) {
            if (own_p) free(full_p);
            if (own_q) free(full_q);
            return st;
        }
        float p_d = full_p[(uint32_t)dt];
        float q_d = full_q[(uint32_t)dt];
        float acc_p = (q_d > 0.0f) ? (p_d / q_d) : ((p_d > 0.0f) ? 1.0f : 0.0f);
        if (acc_p > 1.0f) acc_p = 1.0f;
        if (dory2_rng_f32_01(rng) < acc_p) {
            out->emitted[out->n_emitted++] = dt;
            ++out->n_accepted;
            continue;
        }
        double rsum = 0.0;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            float diff = full_p[v] - full_q[v];
            full_p[v] = (diff > 0.0f) ? diff : 0.0f;
            rsum += (double)full_p[v];
        }
        dory2_token_t corr = 0;
        if (rsum > 0.0 && isfinite(rsum)) {
            double u = (double)dory2_rng_f32_01(rng) * rsum, acc = 0.0;
            corr = (dory2_token_t)(vocab_size - 1u);
            for (uint32_t v = 0u; v < vocab_size; ++v) {
                if (full_p[v] <= 0.0f) continue;
                acc += (double)full_p[v];
                corr = (dory2_token_t)v;
                if (u < acc) break;
            }
        } else {
            corr = (dory2_token_t)argmax_f32(t_row, vocab_size);
        }
        out->emitted[out->n_emitted++] = corr;
        if (own_p) free(full_p);
        if (own_q) free(full_q);
        return DORY2_OK;
    }

    const float *bonus_row = target_logits + (size_t)n_draft * vocab_size;
    dory2_token_t b_ids[DORY2_SPEC_MAX_CANDS_STACK];
    float b_p[DORY2_SPEC_MAX_CANDS_STACK];
    uint32_t b_kept = 0u;
    if (try_sparse_filtered_row(bonus_row, vocab_size, sampling, b_ids, b_p, &b_kept)) {
        double u = (double)dory2_rng_f32_01(rng), acc = 0.0;
        dory2_token_t tok = b_ids[b_kept - 1u];
        for (uint32_t j = 0u; j < b_kept; ++j) {
            acc += (double)b_p[j];
            if (u < acc) { tok = b_ids[j]; break; }
        }
        out->emitted[out->n_emitted++] = tok;
    } else {
        out->emitted[out->n_emitted++] = dory2_sample_logits(bonus_row, vocab_size, sampling, rng, NULL, full_p);
    }
    if (own_p) free(full_p);
    if (own_q) free(full_q);
    return DORY2_OK;
}
