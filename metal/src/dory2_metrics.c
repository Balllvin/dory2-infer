#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#else
#define _GNU_SOURCE 1
#endif

#include "dory2_common.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct dory2_metrics {
    pthread_mutex_t mu;
    uint64_t gen_epoch;
    uint64_t requests_total, requests_active, requests_cancelled, loop_stops;
    uint64_t prefill_cold_tokens, prefill_cached_tokens, decode_tokens;
    double   prefill_s, decode_s, gpu_s, flops;
    uint64_t bytes_rw;
    uint64_t vram_alloc_bytes, vram_total_bytes;
    uint64_t host_rss_bytes, phys_footprint_bytes, swap_used_bytes;
    uint32_t max_physical_ctx, active_loops, kv_mode, kv_quant;
    uint32_t power_mode;
    int32_t  thermal_state;
    uint64_t singleflight_hits;
    uint64_t l1_block_hits, l2_block_promotions, l3_block_promotions;
    uint64_t l2_used_bytes, l3_used_bytes;
    uint64_t prio_tokens[DORY2_MAX_PRIORITY_TIER];
    uint64_t prio_reqs[DORY2_MAX_PRIORITY_TIER];
    uint32_t spec_method;
    uint64_t spec_drafted, spec_accepted, spec_rounds;
    double   spec_draft_s, spec_verify_s;
};

dory2_status_t dory2_metrics_init(dory2_metrics_t **out_m) {
    if (!out_m) return DORY2_ERR_INVALID_ARG;
    dory2_metrics_t *m = (dory2_metrics_t *)calloc(1u, sizeof(*m));
    if (!m) return DORY2_ERR_NOMEM;
    pthread_mutex_init(&m->mu, NULL);
    *out_m = m;
    return DORY2_OK;
}

void dory2_metrics_destroy(dory2_metrics_t *m) {
    if (!m) return;
    pthread_mutex_destroy(&m->mu);
    free(m);
}

void dory2_metrics_reset(dory2_metrics_t *m) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    m->gen_epoch++;
    m->requests_total = m->requests_cancelled = m->loop_stops = 0u;
    m->prefill_cold_tokens = m->prefill_cached_tokens = m->decode_tokens = 0u;
    m->prefill_s = m->decode_s = m->gpu_s = m->flops = 0.0;
    m->bytes_rw = 0u;
    m->singleflight_hits = 0u;
    m->l1_block_hits = m->l2_block_promotions = m->l3_block_promotions = 0u;
    memset(m->prio_tokens, 0, sizeof(m->prio_tokens));
    memset(m->prio_reqs, 0, sizeof(m->prio_reqs));
    m->spec_drafted = m->spec_accepted = m->spec_rounds = 0u;
    m->spec_draft_s = m->spec_verify_s = 0.0;
    pthread_mutex_unlock(&m->mu);
}

void dory2_metrics_req_enter(dory2_metrics_t *m, uint32_t prio) {
    if (!m) return;
    if (prio >= DORY2_MAX_PRIORITY_TIER) prio = DORY2_MAX_PRIORITY_TIER - 1u;
    pthread_mutex_lock(&m->mu);
    ++m->requests_active;
    ++m->prio_reqs[prio];
    pthread_mutex_unlock(&m->mu);
}

void dory2_metrics_req_exit(dory2_metrics_t *m) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    if (m->requests_active > 0u) --m->requests_active;
    pthread_mutex_unlock(&m->mu);
}

void dory2_metrics_record_prefill(dory2_metrics_t *m, uint64_t cold, uint64_t cached, double dt_s) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    m->prefill_cold_tokens += cold;
    m->prefill_cached_tokens += cached;
    if (dt_s > 0.0) m->prefill_s += dt_s;
    ++m->requests_total;
    pthread_mutex_unlock(&m->mu);
}

void dory2_metrics_record_decode(dory2_metrics_t *m, uint64_t n_toks, double dt_s) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    m->decode_tokens += n_toks;
    if (dt_s > 0.0) m->decode_s += dt_s;
    pthread_mutex_unlock(&m->mu);
}

void dory2_metrics_record_decode_prio(dory2_metrics_t *m, uint32_t prio, uint64_t n_toks) {
    if (!m) return;
    if (prio >= DORY2_MAX_PRIORITY_TIER) prio = DORY2_MAX_PRIORITY_TIER - 1u;
    pthread_mutex_lock(&m->mu);
    m->prio_tokens[prio] += n_toks;
    pthread_mutex_unlock(&m->mu);
}

void dory2_metrics_record_gpu_step(dory2_metrics_t *m, double gpu_s, uint64_t bytes_rw, double flops) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    if (gpu_s > 0.0) m->gpu_s += gpu_s;
    m->bytes_rw += bytes_rw;
    m->flops += flops;
    pthread_mutex_unlock(&m->mu);
}

void dory2_metrics_record_loop_stop(dory2_metrics_t *m) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    ++m->loop_stops;
    pthread_mutex_unlock(&m->mu);
}

void dory2_metrics_record_cancel(dory2_metrics_t *m) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    ++m->requests_cancelled;
    pthread_mutex_unlock(&m->mu);
}

void dory2_metrics_set_cache_raw(dory2_metrics_t *m, uint64_t l1_hits, uint64_t l2_prom, uint64_t l3_prom,
                                 uint64_t sf_hits, uint64_t l2_bytes, uint64_t l3_bytes) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    m->l1_block_hits = l1_hits;
    m->l2_block_promotions = l2_prom;
    m->l3_block_promotions = l3_prom;
    m->singleflight_hits = sf_hits;
    m->l2_used_bytes = l2_bytes;
    m->l3_used_bytes = l3_bytes;
    pthread_mutex_unlock(&m->mu);
}

void dory2_metrics_set_spec_raw(dory2_metrics_t *m, uint32_t method, uint64_t drafted, uint64_t accepted,
                                double ds, double vs, uint64_t rounds) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    m->spec_method = method;
    m->spec_drafted = drafted;
    m->spec_accepted = accepted;
    m->spec_draft_s = ds;
    m->spec_verify_s = vs;
    m->spec_rounds = rounds;
    pthread_mutex_unlock(&m->mu);
}

void dory2_metrics_set_env(dory2_metrics_t *m, uint64_t va, uint64_t vt, uint32_t mc,
                           uint32_t loops, uint32_t kvm, uint32_t kvq) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    m->vram_alloc_bytes = va;
    m->vram_total_bytes = vt;
    m->max_physical_ctx = mc;
    m->active_loops = loops;
    m->kv_mode = kvm;
    m->kv_quant = kvq;
    pthread_mutex_unlock(&m->mu);
}

void dory2_metrics_set_host_env(dory2_metrics_t *m, uint64_t rss, uint64_t phys_fp,
                                uint64_t swap_used, uint32_t power_mode, int32_t thermal_state) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    m->host_rss_bytes = rss;
    m->phys_footprint_bytes = phys_fp;
    m->swap_used_bytes = swap_used;
    m->power_mode = power_mode;
    m->thermal_state = thermal_state;
    pthread_mutex_unlock(&m->mu);
}

void dory2_metrics_snapshot(const dory2_metrics_t *m, dory2_metrics_snapshot_t *s) {
    if (!m || !s) return;
    memset(s, 0, sizeof(*s));
    dory2_metrics_t *mm = (dory2_metrics_t *)m;
    pthread_mutex_lock(&mm->mu);
    s->requests_total = mm->requests_total;
    s->requests_active = mm->requests_active;
    s->requests_cancelled = mm->requests_cancelled;
    s->loop_stops = mm->loop_stops;
    s->prefill_cold_tokens = mm->prefill_cold_tokens;
    s->prefill_cached_tokens = mm->prefill_cached_tokens;
    s->prefill_s = mm->prefill_s;
    s->decode_tokens = mm->decode_tokens;
    s->decode_s = mm->decode_s;
    s->vram_alloc_bytes = mm->vram_alloc_bytes;
    s->vram_total_bytes = mm->vram_total_bytes;
    s->host_rss_bytes = mm->host_rss_bytes;
    s->phys_footprint_bytes = mm->phys_footprint_bytes;
    s->swap_used_bytes = mm->swap_used_bytes;
    s->max_physical_ctx = mm->max_physical_ctx;
    s->active_loops = mm->active_loops;
    s->kv_mode = mm->kv_mode;
    s->kv_quant = mm->kv_quant;
    s->power_mode = mm->power_mode;
    s->thermal_state = mm->thermal_state;
    s->singleflight_hits = mm->singleflight_hits;
    s->l1_block_hits = mm->l1_block_hits;
    s->l2_block_promotions = mm->l2_block_promotions;
    s->l3_block_promotions = mm->l3_block_promotions;
    s->l2_used_bytes = mm->l2_used_bytes;
    s->l3_used_bytes = mm->l3_used_bytes;
    memcpy(s->prio_tokens, mm->prio_tokens, sizeof(s->prio_tokens));
    memcpy(s->prio_reqs, mm->prio_reqs, sizeof(s->prio_reqs));
    s->spec_method = mm->spec_method;
    s->spec_drafted = mm->spec_drafted;
    s->spec_accepted = mm->spec_accepted;
    s->spec_draft_s = mm->spec_draft_s;
    s->spec_verify_s = mm->spec_verify_s;

    double wall = mm->prefill_s + mm->decode_s;
    /* Causality guards: prevent post-reset or rounding artifacts from yielding impossible numbers */
    s->prefill_tok_s = (mm->prefill_s > 1e-9) ? ((double)mm->prefill_cold_tokens / mm->prefill_s) : 0.0;
    s->decode_tok_s  = (mm->decode_s  > 1e-9) ? ((double)mm->decode_tokens / mm->decode_s) : 0.0;
    s->trajectory_tok_s = (wall > 1e-9) ? ((double)mm->decode_tokens / wall) : 0.0;
    uint64_t tot_p = mm->prefill_cold_tokens + mm->prefill_cached_tokens;
    if (tot_p > 0u) {
        double pct = 100.0 * (double)mm->prefill_cached_tokens / (double)tot_p;
        s->effective_reuse_pct = (pct < 0.0) ? 0.0 : (pct > 100.0 ? 100.0 : pct);
    }
    if (mm->gpu_s > 1e-9) {
        s->achieved_dram_gb_s = ((double)mm->bytes_rw * 1e-9) / mm->gpu_s;
        s->achieved_tflops    = (mm->flops * 1e-12) / mm->gpu_s;
    }
    if (wall > 1e-9) {
        double bp = 100.0 * mm->gpu_s / wall;
        s->gpu_busy_pct = (bp < 0.0) ? 0.0 : (bp > 100.0 ? 100.0 : bp);
    }
    if (mm->spec_drafted > 0u) s->spec_accept_rate = (double)mm->spec_accepted / (double)mm->spec_drafted;
    if (mm->spec_rounds  > 0u) s->spec_avg_draft_len = (double)mm->spec_drafted / (double)mm->spec_rounds;
    pthread_mutex_unlock(&mm->mu);
}

size_t dory2_metrics_format_prometheus(const dory2_metrics_snapshot_t *s, char *buf, size_t cap) {
    if (!s || !buf || cap == 0u) return 0u;
    int n = snprintf(buf, cap,
        "dory2_requests_total %llu\n"
        "dory2_requests_active %llu\n"
        "dory2_requests_cancelled %llu\n"
        "dory2_loop_stops_total %llu\n"
        "dory2_prefill_cold_tokens %llu\n"
        "dory2_prefill_cached_tokens %llu\n"
        "dory2_prefill_tok_s %.2f\n"
        "dory2_decode_tokens %llu\n"
        "dory2_decode_tok_s %.2f\n"
        "dory2_trajectory_tok_s %.2f\n"
        "dory2_effective_reuse_pct %.2f\n"
        "dory2_achieved_dram_gb_s %.2f\n"
        "dory2_achieved_tflops %.3f\n"
        "dory2_gpu_busy_pct %.2f\n"
        "dory2_vram_alloc_bytes %llu\n"
        "dory2_host_rss_bytes %llu\n"
        "dory2_phys_footprint_bytes %llu\n"
        "dory2_swap_used_bytes %llu\n"
        "dory2_max_physical_ctx %u\n"
        "dory2_active_loops %u\n"
        "dory2_kv_mode %u\n"
        "dory2_kv_quant %u\n"
        "dory2_power_mode %u\n"
        "dory2_thermal_state %d\n"
        "dory2_singleflight_hits %llu\n"
        "dory2_l1_block_hits %llu\n"
        "dory2_l2_block_promotions %llu\n"
        "dory2_l3_block_promotions %llu\n"
        "dory2_l2_used_bytes %llu\n"
        "dory2_l3_used_bytes %llu\n"
        "dory2_spec_method %u\n"
        "dory2_spec_accept_rate %.4f\n"
        "dory2_spec_avg_draft_len %.2f\n",
        (unsigned long long)s->requests_total, (unsigned long long)s->requests_active,
        (unsigned long long)s->requests_cancelled, (unsigned long long)s->loop_stops,
        (unsigned long long)s->prefill_cold_tokens, (unsigned long long)s->prefill_cached_tokens,
        s->prefill_tok_s, (unsigned long long)s->decode_tokens, s->decode_tok_s,
        s->trajectory_tok_s, s->effective_reuse_pct,
        s->achieved_dram_gb_s, s->achieved_tflops, s->gpu_busy_pct,
        (unsigned long long)s->vram_alloc_bytes, (unsigned long long)s->host_rss_bytes,
        (unsigned long long)s->phys_footprint_bytes, (unsigned long long)s->swap_used_bytes,
        s->max_physical_ctx, s->active_loops, s->kv_mode, s->kv_quant,
        s->power_mode, s->thermal_state,
        (unsigned long long)s->singleflight_hits, (unsigned long long)s->l1_block_hits,
        (unsigned long long)s->l2_block_promotions, (unsigned long long)s->l3_block_promotions,
        (unsigned long long)s->l2_used_bytes, (unsigned long long)s->l3_used_bytes,
        s->spec_method, s->spec_accept_rate, s->spec_avg_draft_len);
    return (n > 0) ? ((size_t)n < cap ? (size_t)n : cap - 1u) : 0u;
}

size_t dory2_metrics_format_json(const dory2_metrics_snapshot_t *s, char *buf, size_t cap) {
    if (!s || !buf || cap == 0u) return 0u;
    int n = snprintf(buf, cap,
        "{\"requests_total\":%llu,\"requests_active\":%llu,\"requests_cancelled\":%llu,\"loop_stops\":%llu,"
        "\"prefill_cold_tokens\":%llu,\"prefill_cached_tokens\":%llu,\"prefill_tok_s\":%.2f,"
        "\"decode_tokens\":%llu,\"decode_tok_s\":%.2f,\"trajectory_tok_s\":%.2f,"
        "\"effective_reuse_pct\":%.2f,\"achieved_dram_gb_s\":%.2f,\"achieved_tflops\":%.3f,"
        "\"gpu_busy_pct\":%.2f,\"gpu_alloc_bytes\":%llu,\"vram_alloc_bytes\":%llu,\"vram_total_bytes\":%llu,"
        "\"rss_bytes\":%llu,\"phys_footprint_bytes\":%llu,\"swap_used_bytes\":%llu,"
        "\"max_physical_ctx\":%u,\"active_loops\":%u,\"kv_mode\":%u,\"kv_quant\":%u,"
        "\"power_mode\":%u,\"thermal_state\":%d,"
        "\"singleflight_hits\":%llu,\"l1_block_hits\":%llu,\"l2_block_promotions\":%llu,"
        "\"l3_block_promotions\":%llu,\"l2_used_bytes\":%llu,\"l3_used_bytes\":%llu,"
        "\"prio_tokens\":[%llu,%llu,%llu,%llu],\"prio_reqs\":[%llu,%llu,%llu,%llu],"
        "\"spec_method\":%u,\"spec_drafted\":%llu,\"spec_accepted\":%llu,"
        "\"spec_accept_rate\":%.4f,\"spec_avg_draft_len\":%.2f,"
        "\"spec_draft_s\":%.4f,\"spec_verify_s\":%.4f}",
        (unsigned long long)s->requests_total, (unsigned long long)s->requests_active,
        (unsigned long long)s->requests_cancelled, (unsigned long long)s->loop_stops,
        (unsigned long long)s->prefill_cold_tokens, (unsigned long long)s->prefill_cached_tokens,
        s->prefill_tok_s, (unsigned long long)s->decode_tokens, s->decode_tok_s, s->trajectory_tok_s,
        s->effective_reuse_pct, s->achieved_dram_gb_s, s->achieved_tflops, s->gpu_busy_pct,
        (unsigned long long)s->vram_alloc_bytes, (unsigned long long)s->vram_alloc_bytes,
        (unsigned long long)s->vram_total_bytes, (unsigned long long)s->host_rss_bytes,
        (unsigned long long)s->phys_footprint_bytes, (unsigned long long)s->swap_used_bytes,
        s->max_physical_ctx, s->active_loops, s->kv_mode, s->kv_quant,
        s->power_mode, s->thermal_state,
        (unsigned long long)s->singleflight_hits, (unsigned long long)s->l1_block_hits,
        (unsigned long long)s->l2_block_promotions, (unsigned long long)s->l3_block_promotions,
        (unsigned long long)s->l2_used_bytes, (unsigned long long)s->l3_used_bytes,
        (unsigned long long)s->prio_tokens[0], (unsigned long long)s->prio_tokens[1],
        (unsigned long long)s->prio_tokens[2], (unsigned long long)s->prio_tokens[3],
        (unsigned long long)s->prio_reqs[0], (unsigned long long)s->prio_reqs[1],
        (unsigned long long)s->prio_reqs[2], (unsigned long long)s->prio_reqs[3],
        s->spec_method, (unsigned long long)s->spec_drafted, (unsigned long long)s->spec_accepted,
        s->spec_accept_rate, s->spec_avg_draft_len, s->spec_draft_s, s->spec_verify_s);
    return (n > 0) ? ((size_t)n < cap ? (size_t)n : cap - 1u) : 0u;
}
