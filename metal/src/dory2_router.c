#pragma STDC FP_CONTRACT OFF

#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#ifndef DORY2_ROUTER_NO_ACCELERATE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif
#else
#define _GNU_SOURCE 1
#endif

#include "dory2_router.h"

#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define D2_ROUTER_NEON 1
#else
#define D2_ROUTER_NEON 0
#endif

/* 64-token tile fits in Apple Silicon L1/L2 cache and covers the v1 eval window
 * in one AMX GEMM call while streaming v3 projections in bounded L2 scratch. */
#define D2_ROUTER_TILE_TOKENS 64u

struct dory2_router {
    uint32_t               version; /* DORY2_ROUTER_VERSION_V1 or DORY2_ROUTER_VERSION_V3 */
    dory2_d2rt_header_t    hdr;     /* Exact v1 header, or summary header for v3 callers */
    dory2_d2rt_v3_header_t v3_hdr;  /* Exact 128-byte v3 header (valid when version == 3) */

    /* v1 thresholds & exact EMA window */
    float                  tau_12;
    float                  tau_24;
    uint32_t               exact_window;
    uint32_t               f_rows;       /* v1: 2 * (R + C) */
    uint32_t               f_pad;        /* v1: f_rows rounded up to 16; v3: rank rounded up to 16 */
    float                  depth_values[DORY2_ROUTER_MAX_CLASSES];

    /* v1 pre-folded, RMSNorm-fused, AMX-transposed FP32 weights */
    float                 *w_fused_t;     /* [D, f_pad] row-major */
    float                 *down_b;        /* [R] */
    float                 *bn_w;          /* [R] */
    float                 *bn_b;          /* [R] */
    float                 *gate_w_t;      /* [R, R] */
    float                 *gate_b;        /* [R] */
    float                 *out_w_t;       /* [R, C] */
    float                 *skip_b;        /* [C] */
    float                 *load_bias;     /* [C] */

    /* v3 CORN Multi-Scale weights (FP32, RMSNorm fused into proj) */
    uint32_t               v3_feat_dim;   /* 7 * rank + meta_dim */
    bool                   v3_thresh_override;
    float                  v3_override_t1;
    float                  v3_override_t4;
    float                 *v3_proj_fused_t; /* [D, f_pad] where f_pad = align16(rank) */
    float                 *v3_proj_b;       /* [R] */
    float                 *v3_q_global;     /* [2, R] */
    float                 *v3_q_turn;       /* [2, R] */
    float                 *v3_feat_norm_w;  /* [F] */
    float                 *v3_feat_norm_b;  /* [F] */
    float                 *v3_mlp_up_w;     /* [2*B, F] row-major */
    float                 *v3_mlp_up_b;     /* [2*B] */
    float                 *v3_mlp_out_w;    /* [2, B] row-major */
    float                 *v3_skip_w;       /* [2, F] row-major */
    float                 *v3_skip_b;       /* [2] */

    /* Reusable lock-free scratch buffer (~140 KB total — zero page faults) */
    float                 *scratch_pool;
    size_t                 scratch_floats;
    atomic_flag            scratch_busy;
};

static inline float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | (0xFFu << 23) | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static bool unpack_tensor_f32(const uint8_t **pp, const uint8_t *end,
                              uint32_t dtype, size_t n_elems, float *dst) {
    size_t elem_sz = (dtype == DORY2_ROUTER_DTYPE_F32) ? 4u : 2u;
    if (n_elems > (size_t)(end - *pp) / elem_sz) return false;
    const uint8_t *p = *pp;
    if (dtype == DORY2_ROUTER_DTYPE_F32) {
        memcpy(dst, p, n_elems * 4u);
        for (size_t i = 0u; i < n_elems; ++i) {
            if (!isfinite(dst[i])) return false;
        }
    } else {
        for (size_t i = 0u; i < n_elems; ++i) {
            uint16_t h = 0u;
            memcpy(&h, p + i * 2u, 2u);
            float v = f16_bits_to_f32(h);
            if (!isfinite(v)) return false;
            dst[i] = v;
        }
    }
    *pp = p + n_elems * elem_sz;
    return true;
}

static bool unpack_q8_rowwise_f32(const uint8_t **pp, const uint8_t *end,
                                  size_t rows, size_t cols, float *dst) {
    size_t q_bytes = rows * cols;
    size_t s_bytes = rows * 4u;
    if (q_bytes + s_bytes > (size_t)(end - *pp)) return false;
    const int8_t *q = (const int8_t *)(*pp);
    const uint8_t *sp = (*pp) + q_bytes;
    for (size_t r = 0u; r < rows; ++r) {
        float sc = 0.0f;
        memcpy(&sc, sp + r * 4u, 4u);
        if (!isfinite(sc) || sc < 0.0f) return false;
        const int8_t *qr = q + r * cols;
        float *dr = dst + r * cols;
        for (size_t c = 0u; c < cols; ++c) dr[c] = (float)qr[c] * sc;
    }
    *pp = sp + s_bytes;
    return true;
}

static bool validate_v1_header(const dory2_d2rt_header_t *h, uint64_t file_size, uint64_t *out_payload_bytes) {
    if (!h) return false;
    if (memcmp(h->magic, DORY2_ROUTER_MAGIC, 4u) != 0) return false;
    if (h->version != DORY2_ROUTER_VERSION_V1) return false;
    if (h->d_model == 0u || h->d_model > 32768u) return false;
    if (h->bottleneck_dim == 0u || h->bottleneck_dim > DORY2_ROUTER_MAX_BOTTLENECK) return false;
    if (h->n_classes < 2u || h->n_classes > DORY2_ROUTER_MAX_CLASSES) return false;
    if (h->dtype != DORY2_ROUTER_DTYPE_F32 &&
        h->dtype != DORY2_ROUTER_DTYPE_F16 &&
        h->dtype != DORY2_ROUTER_DTYPE_Q8) return false;
    if (!isfinite(h->ema_alpha) || h->ema_alpha <= 0.0f || h->ema_alpha > 1.0f) return false;
    if (!isfinite(h->rms_norm_eps) || h->rms_norm_eps <= 0.0f) return false;
    if (!isfinite(h->layer_norm_eps) || h->layer_norm_eps <= 0.0f) return false;
    if (!isfinite(h->tau_12) || !isfinite(h->tau_24) || h->tau_12 >= h->tau_24) return false;
    if (h->tail_window == 0u || h->tail_window > DORY2_ROUTER_MAX_TAIL_WIN) return false;
    if (!isfinite(h->tail_weight) || h->tail_weight < 0.0f || h->tail_weight > 1.0f) return false;
    for (uint32_t c = 0u; c < h->n_classes; ++c) {
        if (h->allowed_depths[c] == 0u || h->allowed_depths[c] > 8u) return false;
        if (c > 0u && h->allowed_depths[c] <= h->allowed_depths[c - 1u]) return false;
    }

    uint64_t D = (uint64_t)h->d_model;
    uint64_t R = (uint64_t)h->bottleneck_dim;
    uint64_t C = (uint64_t)h->n_classes;
    uint64_t pay_bytes = 0u;
    if (h->dtype == DORY2_ROUTER_DTYPE_Q8) {
        uint64_t small_elems = D + R + R + R + R * R + R + C * R + C + C;
        uint64_t q8_bytes = (3ULL * D * R + R * 4ULL) + (3ULL * D * C + C * 4ULL);
        pay_bytes = small_elems * 2ULL + q8_bytes;
    } else {
        uint64_t n_elems = D
                         + 3ULL * D * R + R
                         + R + R
                         + R * R + R
                         + C * R
                         + 3ULL * D * C + C
                         + C;
        uint64_t elem_sz = (h->dtype == DORY2_ROUTER_DTYPE_F32) ? 4ULL : 2ULL;
        pay_bytes = n_elems * elem_sz;
    }
    if (pay_bytes + sizeof(dory2_d2rt_header_t) != file_size) return false;
    if (out_payload_bytes) *out_payload_bytes = pay_bytes;
    return true;
}

static bool validate_v3_header(const dory2_d2rt_v3_header_t *h, uint64_t file_size, uint64_t *out_payload_bytes) {
    if (!h) return false;
    if (memcmp(h->magic, DORY2_ROUTER_MAGIC, 4u) != 0) return false;
    if (h->version != DORY2_ROUTER_VERSION_V3) return false;
    if (h->d_model == 0u || h->d_model > 32768u) return false;
    if (h->rank == 0u || h->rank > DORY2_ROUTER_MAX_RANK) return false;
    if (h->bottleneck_dim == 0u || h->bottleneck_dim > DORY2_ROUTER_MAX_BOTTLENECK) return false;
    if (h->n_queries != 4u) return false;
    if (h->meta_dim > DORY2_ROUTER_MAX_META_DIM) return false;
    if (h->dtype != DORY2_ROUTER_DTYPE_F32 && h->dtype != DORY2_ROUTER_DTYPE_F16) return false;
    if (!isfinite(h->rms_norm_eps) || h->rms_norm_eps <= 0.0f) return false;
    if (!isfinite(h->beta1_a) || h->beta1_a < 0.0f ||
        !isfinite(h->beta1_b) || h->beta1_b < 0.0f || !isfinite(h->beta1_c)) return false;
    if (!isfinite(h->beta2_a) || h->beta2_a < 0.0f ||
        !isfinite(h->beta2_b) || h->beta2_b < 0.0f || !isfinite(h->beta2_c)) return false;
    const float ths[6] = {
        h->t1_hard_code, h->t4_hard_code,
        h->t1_multi_turn, h->t4_multi_turn,
        h->t1_general, h->t4_general
    };
    for (int i = 0; i < 6; ++i) {
        if (!isfinite(ths[i]) || ths[i] < 0.0f || ths[i] > 1.0f) return false;
    }

    uint64_t D = (uint64_t)h->d_model;
    uint64_t R = (uint64_t)h->rank;
    uint64_t B = (uint64_t)h->bottleneck_dim;
    uint64_t M = (uint64_t)h->meta_dim;
    uint64_t F = 7ULL * R + M;
    uint64_t n_elems = D
                     + R * D + R
                     + 2ULL * R + 2ULL * R
                     + F + F
                     + 2ULL * B * F + 2ULL * B
                     + 2ULL * B
                     + 2ULL * F + 2ULL;
    uint64_t elem_sz = (h->dtype == DORY2_ROUTER_DTYPE_F32) ? 4ULL : 2ULL;
    uint64_t pay_bytes = n_elems * elem_sz;
    if (pay_bytes + sizeof(dory2_d2rt_v3_header_t) != file_size) return false;
    if (out_payload_bytes) *out_payload_bytes = pay_bytes;
    return true;
}

static uint32_t compute_exact_window(float alpha, uint32_t tail_window) {
    if (alpha >= 1.0f) return tail_window;
    double decay = 1.0 - (double)alpha;
    if (decay <= 1e-9) return tail_window;
    double warmup = ceil(-10.4 / log(decay));
    if (warmup < 0.0) warmup = 0.0;
    if (warmup > 4096.0) warmup = 4096.0;
    return tail_window + (uint32_t)warmup;
}

static dory2_status_t open_v1_mapped(dory2_router_t **out, const uint8_t *mapped, size_t fsz) {
    if (fsz < sizeof(dory2_d2rt_header_t)) return DORY2_ERR_FORMAT;
    dory2_d2rt_header_t hdr;
    memcpy(&hdr, mapped, sizeof(hdr));
    uint64_t pay_bytes = 0u;
    if (!validate_v1_header(&hdr, (uint64_t)fsz, &pay_bytes)) return DORY2_ERR_FORMAT;

    const uint8_t *pay = mapped + sizeof(hdr);
    const uint8_t *end = pay + pay_bytes;
    if (hdr.crc32c != 0u) {
        uint32_t got = dory2_crc32c(0u, pay, (size_t)pay_bytes);
        if (got != hdr.crc32c) return DORY2_ERR_CHECKSUM;
    }

    dory2_router_t *r = (dory2_router_t *)calloc(1u, sizeof(*r));
    if (!r) return DORY2_ERR_NOMEM;
    r->version = DORY2_ROUTER_VERSION_V1;
    r->hdr = hdr;
    r->tau_12 = hdr.tau_12;
    r->tau_24 = hdr.tau_24;
    r->exact_window = compute_exact_window(hdr.ema_alpha, hdr.tail_window);
    for (uint32_t c = 0u; c < hdr.n_classes; ++c) {
        r->depth_values[c] = (float)hdr.allowed_depths[c];
    }

    const size_t D = (size_t)hdr.d_model;
    const size_t R = (size_t)hdr.bottleneck_dim;
    const size_t C = (size_t)hdr.n_classes;
    const size_t F_rows = 2u * (R + C);
    const size_t F_pad  = (F_rows + 15u) & ~15u;
    r->f_rows = (uint32_t)F_rows;
    r->f_pad  = (uint32_t)F_pad;

    r->w_fused_t = (float *)calloc(D * F_pad, sizeof(float));
    r->down_b    = (float *)malloc(R * sizeof(float));
    r->bn_w      = (float *)malloc(R * sizeof(float));
    r->bn_b      = (float *)malloc(R * sizeof(float));
    r->gate_w_t  = (float *)malloc(R * R * sizeof(float));
    r->gate_b    = (float *)malloc(R * sizeof(float));
    r->out_w_t   = (float *)malloc(R * C * sizeof(float));
    r->skip_b    = (float *)malloc(C * sizeof(float));
    r->load_bias = (float *)malloc(C * sizeof(float));

    float *tmp_norm = (float *)malloc(D * sizeof(float));
    float *tmp_down = (float *)malloc(R * 3u * D * sizeof(float));
    float *tmp_gate = (float *)malloc(R * R * sizeof(float));
    float *tmp_out  = (float *)malloc(C * R * sizeof(float));
    float *tmp_skip = (float *)malloc(C * 3u * D * sizeof(float));
    if (!r->w_fused_t || !r->down_b || !r->bn_w || !r->bn_b ||
        !r->gate_w_t || !r->gate_b || !r->out_w_t || !r->skip_b || !r->load_bias ||
        !tmp_norm || !tmp_down || !tmp_gate || !tmp_out || !tmp_skip) {
        free(tmp_norm); free(tmp_down); free(tmp_gate); free(tmp_out); free(tmp_skip);
        dory2_router_close(r);
        return DORY2_ERR_NOMEM;
    }

    const uint8_t *p = pay;
    uint32_t small_dt = (hdr.dtype == DORY2_ROUTER_DTYPE_Q8) ? DORY2_ROUTER_DTYPE_F16 : hdr.dtype;
    bool ok = true;
    ok = ok && unpack_tensor_f32(&p, end, small_dt, D, tmp_norm);
    if (hdr.dtype == DORY2_ROUTER_DTYPE_Q8) {
        ok = ok && unpack_q8_rowwise_f32(&p, end, R, 3u * D, tmp_down);
    } else {
        ok = ok && unpack_tensor_f32(&p, end, hdr.dtype, R * 3u * D, tmp_down);
    }
    ok = ok && unpack_tensor_f32(&p, end, small_dt, R,     r->down_b);
    ok = ok && unpack_tensor_f32(&p, end, small_dt, R,     r->bn_w);
    ok = ok && unpack_tensor_f32(&p, end, small_dt, R,     r->bn_b);
    ok = ok && unpack_tensor_f32(&p, end, small_dt, R * R, tmp_gate);
    ok = ok && unpack_tensor_f32(&p, end, small_dt, R,     r->gate_b);
    ok = ok && unpack_tensor_f32(&p, end, small_dt, C * R, tmp_out);
    if (hdr.dtype == DORY2_ROUTER_DTYPE_Q8) {
        ok = ok && unpack_q8_rowwise_f32(&p, end, C, 3u * D, tmp_skip);
    } else {
        ok = ok && unpack_tensor_f32(&p, end, hdr.dtype, C * 3u * D, tmp_skip);
    }
    ok = ok && unpack_tensor_f32(&p, end, small_dt, C,     r->skip_b);
    ok = ok && unpack_tensor_f32(&p, end, small_dt, C,     r->load_bias);
    ok = ok && (p == end);

    if (!ok) {
        free(tmp_norm); free(tmp_down); free(tmp_gate); free(tmp_out); free(tmp_skip);
        dory2_router_close(r);
        return DORY2_ERR_FORMAT;
    }

    for (size_t j = 0u; j < R; ++j) {
        const float *w0 = tmp_down + j * 3u * D;
        const float *w1 = w0 + D;
        const float *w2 = w1 + D;
        for (size_t d = 0u; d < D; ++d) {
            float nw = tmp_norm[d];
            r->w_fused_t[d * F_pad + j]       = (w0[d] + w2[d]) * nw;
            r->w_fused_t[d * F_pad + (R + j)] = (w1[d] - w2[d]) * nw;
        }
    }
    for (size_t c = 0u; c < C; ++c) {
        const float *s0 = tmp_skip + c * 3u * D;
        const float *s1 = s0 + D;
        const float *s2 = s1 + D;
        for (size_t d = 0u; d < D; ++d) {
            float nw = tmp_norm[d];
            r->w_fused_t[d * F_pad + (2u * R + c)]     = (s0[d] + s2[d]) * nw;
            r->w_fused_t[d * F_pad + (2u * R + C + c)] = (s1[d] - s2[d]) * nw;
        }
    }
    for (size_t j = 0u; j < R; ++j) {
        for (size_t k = 0u; k < R; ++k) r->gate_w_t[k * R + j] = tmp_gate[j * R + k];
    }
    for (size_t c = 0u; c < C; ++c) {
        for (size_t k = 0u; k < R; ++k) r->out_w_t[k * C + c] = tmp_out[c * R + k];
    }

    free(tmp_norm);
    free(tmp_down);
    free(tmp_gate);
    free(tmp_out);
    free(tmp_skip);

    const size_t tcap = D2_ROUTER_TILE_TOKENS;
    r->scratch_floats = D + tcap * (1u + F_pad + 4u * R + 2u * C);
    r->scratch_pool = (float *)calloc(r->scratch_floats, sizeof(float));
    atomic_flag_clear(&r->scratch_busy);
    if (!r->scratch_pool) {
        dory2_router_close(r);
        return DORY2_ERR_NOMEM;
    }

    *out = r;
    return DORY2_OK;
}

static dory2_status_t open_v3_mapped(dory2_router_t **out, const uint8_t *mapped, size_t fsz) {
    if (fsz < sizeof(dory2_d2rt_v3_header_t)) return DORY2_ERR_FORMAT;
    dory2_d2rt_v3_header_t vh;
    memcpy(&vh, mapped, sizeof(vh));
    uint64_t pay_bytes = 0u;
    if (!validate_v3_header(&vh, (uint64_t)fsz, &pay_bytes)) return DORY2_ERR_FORMAT;

    const uint8_t *pay = mapped + sizeof(vh);
    const uint8_t *end = pay + pay_bytes;
    if (vh.crc32c != 0u) {
        uint32_t got = dory2_crc32c(0u, pay, (size_t)pay_bytes);
        if (got != vh.crc32c) return DORY2_ERR_CHECKSUM;
    }

    dory2_router_t *r = (dory2_router_t *)calloc(1u, sizeof(*r));
    if (!r) return DORY2_ERR_NOMEM;
    r->version = DORY2_ROUTER_VERSION_V3;
    r->v3_hdr = vh;

    /* Populate summary dory2_d2rt_header_t so existing backend callers inspecting d_model/hard_pin work unchanged. */
    memcpy(r->hdr.magic, vh.magic, 4u);
    r->hdr.version             = DORY2_ROUTER_VERSION_V3;
    r->hdr.d_model             = vh.d_model;
    r->hdr.bottleneck_dim      = vh.bottleneck_dim;
    r->hdr.n_classes           = 3u;
    r->hdr.dtype               = vh.dtype;
    r->hdr.ema_alpha           = 0.0f;
    r->hdr.rms_norm_eps        = vh.rms_norm_eps;
    r->hdr.layer_norm_eps      = 1e-5f;
    r->hdr.tau_12              = vh.t1_general;
    r->hdr.tau_24              = vh.t4_general;
    r->hdr.tail_window         = 4u;
    r->hdr.tail_weight         = 1.0f;
    r->hdr.hard_pin_ctx_tokens = vh.hard_pin_ctx_tokens;
    r->hdr.allowed_depths[0]   = 1u;
    r->hdr.allowed_depths[1]   = 2u;
    r->hdr.allowed_depths[2]   = 4u;
    r->hdr.allowed_depths[3]   = 0u;
    r->hdr.flags               = vh.flags;
    r->hdr.crc32c              = vh.crc32c;

    r->tau_12 = vh.t1_general;
    r->tau_24 = vh.t4_general;
    /* v3 attends globally across the entire prompt (zero exponential forgetting) */
    r->exact_window = UINT32_MAX;
    r->depth_values[0] = 1.0f;
    r->depth_values[1] = 2.0f;
    r->depth_values[2] = 4.0f;

    const size_t D = (size_t)vh.d_model;
    const size_t R = (size_t)vh.rank;
    const size_t B = (size_t)vh.bottleneck_dim;
    const size_t M = (size_t)vh.meta_dim;
    const size_t F = 7u * R + M;
    const size_t R_pad = (R + 15u) & ~15u;
    r->v3_feat_dim = (uint32_t)F;
    r->f_rows = (uint32_t)R;
    r->f_pad  = (uint32_t)R_pad;

    r->v3_proj_fused_t = (float *)calloc(D * R_pad, sizeof(float));
    r->v3_proj_b       = (float *)malloc(R * sizeof(float));
    r->v3_q_global     = (float *)malloc(2u * R * sizeof(float));
    r->v3_q_turn       = (float *)malloc(2u * R * sizeof(float));
    r->v3_feat_norm_w  = (float *)malloc(F * sizeof(float));
    r->v3_feat_norm_b  = (float *)malloc(F * sizeof(float));
    r->v3_mlp_up_w     = (float *)malloc(2u * B * F * sizeof(float));
    r->v3_mlp_up_b     = (float *)malloc(2u * B * sizeof(float));
    r->v3_mlp_out_w    = (float *)malloc(2u * B * sizeof(float));
    r->v3_skip_w       = (float *)malloc(2u * F * sizeof(float));
    r->v3_skip_b       = (float *)malloc(2u * sizeof(float));

    float *tmp_norm = (float *)malloc(D * sizeof(float));
    float *tmp_proj = (float *)malloc(R * D * sizeof(float));
    if (!r->v3_proj_fused_t || !r->v3_proj_b || !r->v3_q_global || !r->v3_q_turn ||
        !r->v3_feat_norm_w || !r->v3_feat_norm_b || !r->v3_mlp_up_w || !r->v3_mlp_up_b ||
        !r->v3_mlp_out_w || !r->v3_skip_w || !r->v3_skip_b || !tmp_norm || !tmp_proj) {
        free(tmp_norm);
        free(tmp_proj);
        dory2_router_close(r);
        return DORY2_ERR_NOMEM;
    }

    const uint8_t *p = pay;
    bool ok = true;
    ok = ok && unpack_tensor_f32(&p, end, vh.dtype, D,           tmp_norm);
    ok = ok && unpack_tensor_f32(&p, end, vh.dtype, R * D,       tmp_proj);
    ok = ok && unpack_tensor_f32(&p, end, vh.dtype, R,           r->v3_proj_b);
    ok = ok && unpack_tensor_f32(&p, end, vh.dtype, 2u * R,      r->v3_q_global);
    ok = ok && unpack_tensor_f32(&p, end, vh.dtype, 2u * R,      r->v3_q_turn);
    ok = ok && unpack_tensor_f32(&p, end, vh.dtype, F,           r->v3_feat_norm_w);
    ok = ok && unpack_tensor_f32(&p, end, vh.dtype, F,           r->v3_feat_norm_b);
    ok = ok && unpack_tensor_f32(&p, end, vh.dtype, 2u * B * F,  r->v3_mlp_up_w);
    ok = ok && unpack_tensor_f32(&p, end, vh.dtype, 2u * B,      r->v3_mlp_up_b);
    ok = ok && unpack_tensor_f32(&p, end, vh.dtype, 2u * B,      r->v3_mlp_out_w);
    ok = ok && unpack_tensor_f32(&p, end, vh.dtype, 2u * F,      r->v3_skip_w);
    ok = ok && unpack_tensor_f32(&p, end, vh.dtype, 2u,          r->v3_skip_b);
    ok = ok && (p == end);

    if (!ok) {
        free(tmp_norm);
        free(tmp_proj);
        dory2_router_close(r);
        return DORY2_ERR_FORMAT;
    }

    /* Fuse RMSNorm weight into transposed projection matrix [D, R_pad]:
     *   v3_proj_fused_t[d * R_pad + j] = proj.weight[j, d] * norm_weight[d] */
    for (size_t j = 0u; j < R; ++j) {
        const float *pj = tmp_proj + j * D;
        for (size_t d = 0u; d < D; ++d) {
            r->v3_proj_fused_t[d * R_pad + j] = pj[d] * tmp_norm[d];
        }
    }
    free(tmp_norm);
    free(tmp_proj);

    /* Scratch pool for tiled projection: inv_rms[tcap] + y_proj[tcap * R_pad] + z_buf[tcap * R] */
    const size_t tcap = D2_ROUTER_TILE_TOKENS;
    r->scratch_floats = tcap * (1u + R_pad + R);
    r->scratch_pool = (float *)calloc(r->scratch_floats, sizeof(float));
    atomic_flag_clear(&r->scratch_busy);
    if (!r->scratch_pool) {
        dory2_router_close(r);
        return DORY2_ERR_NOMEM;
    }

    *out = r;
    return DORY2_OK;
}

dory2_status_t dory2_router_open(dory2_router_t **out, const char *path) {
    if (!out || !path || !path[0]) return DORY2_ERR_INVALID_ARG;
    *out = NULL;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return DORY2_ERR_IO;
    struct stat sb;
    if (fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode)) {
        close(fd);
        return DORY2_ERR_IO;
    }
    if (sb.st_size < 8) {
        close(fd);
        return DORY2_ERR_FORMAT;
    }
    size_t fsz = (size_t)sb.st_size;
    void *mapped = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return DORY2_ERR_IO;

    const uint8_t *raw = (const uint8_t *)mapped;
    if (memcmp(raw, DORY2_ROUTER_MAGIC, 4u) != 0) {
        munmap(mapped, fsz);
        return DORY2_ERR_FORMAT;
    }
    uint32_t ver = 0u;
    memcpy(&ver, raw + 4u, 4u);

    dory2_status_t rc = DORY2_ERR_FORMAT;
    if (ver == DORY2_ROUTER_VERSION_V1) {
        rc = open_v1_mapped(out, raw, fsz);
    } else if (ver == DORY2_ROUTER_VERSION_V3) {
        rc = open_v3_mapped(out, raw, fsz);
    }
    munmap(mapped, fsz);
    return rc;
}

void dory2_router_close(dory2_router_t *r) {
    if (!r) return;
    free(r->scratch_pool);
    free(r->w_fused_t);
    free(r->down_b);
    free(r->bn_w);
    free(r->bn_b);
    free(r->gate_w_t);
    free(r->gate_b);
    free(r->out_w_t);
    free(r->skip_b);
    free(r->load_bias);
    free(r->v3_proj_fused_t);
    free(r->v3_proj_b);
    free(r->v3_q_global);
    free(r->v3_q_turn);
    free(r->v3_feat_norm_w);
    free(r->v3_feat_norm_b);
    free(r->v3_mlp_up_w);
    free(r->v3_mlp_up_b);
    free(r->v3_mlp_out_w);
    free(r->v3_skip_w);
    free(r->v3_skip_b);
    free(r);
}

uint32_t dory2_router_version(const dory2_router_t *r) {
    return r ? r->version : 0u;
}

const dory2_d2rt_header_t *dory2_router_header(const dory2_router_t *r) {
    return r ? &r->hdr : NULL;
}

const dory2_d2rt_v3_header_t *dory2_router_v3_header(const dory2_router_t *r) {
    return (r && r->version == DORY2_ROUTER_VERSION_V3) ? &r->v3_hdr : NULL;
}

dory2_status_t dory2_router_set_thresholds(dory2_router_t *r, float tau_12, float tau_24) {
    if (!r) return DORY2_ERR_INVALID_ARG;
    if (!isfinite(tau_12) || !isfinite(tau_24)) return DORY2_ERR_INVALID_ARG;
    if (r->version == DORY2_ROUTER_VERSION_V3) {
        /* For CORN v3, thresholds are probabilities (t_1, t_4) in [0, 1] with dominance-safe t_4 <= t_1. */
        if (tau_12 < 0.0f || tau_12 > 1.0f || tau_24 < 0.0f || tau_24 > 1.0f || tau_24 > tau_12) {
            return DORY2_ERR_INVALID_ARG;
        }
        r->v3_thresh_override = true;
        r->v3_override_t1 = tau_12;
        r->v3_override_t4 = tau_24;
        r->tau_12 = tau_12;
        r->tau_24 = tau_24;
        return DORY2_OK;
    }
    if (tau_12 >= tau_24) return DORY2_ERR_INVALID_ARG;
    r->tau_12 = tau_12;
    r->tau_24 = tau_24;
    return DORY2_OK;
}

float dory2_router_tau_12(const dory2_router_t *r) {
    return r ? r->tau_12 : DORY2_ROUTER_DEFAULT_TAU_12;
}

float dory2_router_tau_24(const dory2_router_t *r) {
    return r ? r->tau_24 : DORY2_ROUTER_DEFAULT_TAU_24;
}

uint32_t dory2_router_exact_window(const dory2_router_t *r) {
    return r ? r->exact_window : 146u;
}

void dory2_router_stream_init_ex(dory2_router_stream_t *st, const dory2_router_t *r, uint32_t turn_start_idx) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    if (r && r->version == DORY2_ROUTER_VERSION_V3) {
        st->is_v3 = true;
        st->v3_rank = r->v3_hdr.rank;
        st->v3_turn_start_idx = turn_start_idx;
        for (int q = 0; q < 2; ++q) {
            st->v3_g_m[q] = -1e30f;
            st->v3_t_m[q] = -1e30f;
        }
    } else {
        uint32_t tw = (r && r->hdr.tail_window > 0u) ? r->hdr.tail_window : DORY2_ROUTER_DEFAULT_TAIL_WINDOW;
        if (tw > DORY2_ROUTER_MAX_TAIL_WIN) tw = DORY2_ROUTER_MAX_TAIL_WIN;
        st->tail_cap = tw;
    }
}

void dory2_router_stream_init(dory2_router_stream_t *st, const dory2_router_t *r) {
    dory2_router_stream_init_ex(st, r, 0u);
}

static void compute_inv_rms_rows(const float *src, float *out_inv_rms,
                                 uint32_t n_rows, uint32_t D, float eps) {
    const float inv_d = 1.0f / (float)D;
    for (uint32_t t = 0u; t < n_rows; ++t) {
        const float *x = src + (size_t)t * D;
        float sum_sq = 0.0f;
#if D2_ROUTER_NEON
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);
        float32x4_t acc3 = vdupq_n_f32(0.0f);
        uint32_t d = 0u;
        for (; d + 16u <= D; d += 16u) {
            float32x4_t v0 = vld1q_f32(x + d);
            float32x4_t v1 = vld1q_f32(x + d + 4u);
            float32x4_t v2 = vld1q_f32(x + d + 8u);
            float32x4_t v3 = vld1q_f32(x + d + 12u);
            acc0 = vaddq_f32(acc0, vmulq_f32(v0, v0));
            acc1 = vaddq_f32(acc1, vmulq_f32(v1, v1));
            acc2 = vaddq_f32(acc2, vmulq_f32(v2, v2));
            acc3 = vaddq_f32(acc3, vmulq_f32(v3, v3));
        }
        sum_sq = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
        for (; d < D; ++d) sum_sq += x[d] * x[d];
#else
        for (uint32_t d = 0u; d < D; ++d) sum_sq += x[d] * x[d];
#endif
        out_inv_rms[t] = 1.0f / sqrtf(sum_sq * inv_d + eps);
    }
}

static void matmul_nn_f32(const float *A, const float *B, float *C_out,
                          uint32_t M, uint32_t N, uint32_t K) {
#if defined(__APPLE__) && !defined(DORY2_ROUTER_NO_ACCELERATE)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)M, (int)N, (int)K,
                1.0f, A, (int)K, B, (int)N, 0.0f, C_out, (int)N);
#else
    for (uint32_t m = 0u; m < M; ++m) {
        const float *a = A + (size_t)m * K;
        float *c = C_out + (size_t)m * N;
        memset(c, 0, (size_t)N * sizeof(float));
        for (uint32_t k = 0u; k < K; ++k) {
            float av = a[k];
            const float *bk = B + (size_t)k * N;
            for (uint32_t n = 0u; n < N; ++n) c[n] += av * bk[n];
        }
    }
#endif
}

/* --------------------------------------------------------------------------
 * D2RT v3 (CORN Multi-Scale) Streaming Feed & Finish
 * -------------------------------------------------------------------------- */

static void v3_update_lse_2q(
    const float *queries,      /* [2, R] */
    const float *z_rows,       /* [n_rows, R] */
    uint32_t     n_rows,
    uint32_t     R,
    float        scale,
    bool         has_any[2],
    float        m_cur[2],
    float        l_cur[2],
    float        num_cur[2][DORY2_ROUTER_MAX_RANK])
{
    if (n_rows == 0u) return;
    float scores[2][D2_ROUTER_TILE_TOKENS];
    for (int q = 0; q < 2; ++q) {
        const float *qq = queries + (size_t)q * R;
        float m_blk = -1e30f;
        for (uint32_t t = 0u; t < n_rows; ++t) {
            const float *zt = z_rows + (size_t)t * R;
            float dot = 0.0f;
            for (uint32_t j = 0u; j < R; ++j) dot += qq[j] * zt[j];
            float sc = dot * scale;
            scores[q][t] = sc;
            if (sc > m_blk) m_blk = sc;
        }
        float m_new = has_any[q] ? ((m_cur[q] > m_blk) ? m_cur[q] : m_blk) : m_blk;
        float exp_old = has_any[q] ? expf(m_cur[q] - m_new) : 0.0f;
        float l_acc = has_any[q] ? (l_cur[q] * exp_old) : 0.0f;
        if (has_any[q]) {
            for (uint32_t j = 0u; j < R; ++j) num_cur[q][j] *= exp_old;
        } else {
            memset(num_cur[q], 0, (size_t)R * sizeof(float));
        }
        for (uint32_t t = 0u; t < n_rows; ++t) {
            float w = expf(scores[q][t] - m_new);
            l_acc += w;
            const float *zt = z_rows + (size_t)t * R;
            for (uint32_t j = 0u; j < R; ++j) num_cur[q][j] += w * zt[j];
        }
        has_any[q] = true;
        m_cur[q] = m_new;
        l_cur[q] = l_acc;
    }
}

static dory2_status_t v3_stream_feed(
    const dory2_router_t  *r,
    dory2_router_stream_t *st,
    const float           *h_13_chunk,
    uint32_t               chunk_len)
{
    const uint32_t D = r->v3_hdr.d_model;
    const uint32_t R = r->v3_hdr.rank;
    const uint32_t R_pad = r->f_pad;
    const float scale = 1.0f / sqrtf((float)R);

    const uint32_t tile_cap = (chunk_len < D2_ROUTER_TILE_TOKENS) ? chunk_len : D2_ROUTER_TILE_TOKENS;
    const size_t n_irms  = (size_t)tile_cap;
    const size_t n_yproj = (size_t)tile_cap * R_pad;
    const size_t n_z     = (size_t)tile_cap * R;
    const size_t need_floats = n_irms + n_yproj + n_z;

    dory2_router_t *rmut = (dory2_router_t *)r;
    bool used_pool = false;
    float *scratch = NULL;
    if (rmut->scratch_pool && need_floats <= rmut->scratch_floats &&
        !atomic_flag_test_and_set_explicit(&rmut->scratch_busy, memory_order_acquire)) {
        scratch = rmut->scratch_pool;
        used_pool = true;
    } else {
        scratch = (float *)malloc(need_floats * sizeof(float));
        if (!scratch) return DORY2_ERR_NOMEM;
    }

    float *inv_rms = scratch;
    float *y_proj  = inv_rms + n_irms;
    float *z_buf   = y_proj  + n_yproj;

    double c_mean[DORY2_ROUTER_MAX_RANK];
    double c_m2[DORY2_ROUTER_MAX_RANK];

    uint32_t offset = 0u;
    while (offset < chunk_len) {
        uint32_t tn = chunk_len - offset;
        if (tn > tile_cap) tn = tile_cap;
        const float *h_tile = h_13_chunk + (size_t)offset * D;

        /* 1. Fused RMSNorm + linear projection to [tn, R] */
        compute_inv_rms_rows(h_tile, inv_rms, tn, D, r->v3_hdr.rms_norm_eps);
        matmul_nn_f32(h_tile, r->v3_proj_fused_t, y_proj, tn, R_pad, D);

        for (uint32_t t = 0u; t < tn; ++t) {
            float ir = inv_rms[t];
            const float *yp = y_proj + (size_t)t * R_pad;
            float *zt = z_buf + (size_t)t * R;
            for (uint32_t j = 0u; j < R; ++j) {
                zt[j] = yp[j] * ir + r->v3_proj_b[j];
            }
        }

        /* 2. Associative streaming 2-query global attention */
        v3_update_lse_2q(r->v3_q_global, z_buf, tn, R, scale,
                         st->v3_g_has, st->v3_g_m, st->v3_g_l, st->v3_g_num);

        /* 3. Associative streaming 2-query current-turn attention (pos >= v3_turn_start_idx) */
        uint32_t tile_start = st->total_tokens;
        uint32_t tile_end   = tile_start + tn;
        if (tile_end > st->v3_turn_start_idx) {
            uint32_t local_off = (st->v3_turn_start_idx > tile_start) ? (st->v3_turn_start_idx - tile_start) : 0u;
            uint32_t local_n   = tn - local_off;
            v3_update_lse_2q(r->v3_q_turn, z_buf + (size_t)local_off * R, local_n, R, scale,
                             st->v3_t_has, st->v3_t_m, st->v3_t_l, st->v3_t_num);
        }

        /* 4. Chan-Welford streaming mean & M2 (double precision for 32K stability) */
        const double inv_tn = 1.0 / (double)tn;
        for (uint32_t j = 0u; j < R; ++j) {
            double s = 0.0;
            for (uint32_t t = 0u; t < tn; ++t) s += (double)z_buf[(size_t)t * R + j];
            double mu = s * inv_tn;
            double m2 = 0.0;
            for (uint32_t t = 0u; t < tn; ++t) {
                double d = (double)z_buf[(size_t)t * R + j] - mu;
                m2 += d * d;
            }
            c_mean[j] = mu;
            c_m2[j] = m2;
        }
        if (st->v3_count == 0u) {
            st->v3_count = (uint64_t)tn;
            memcpy(st->v3_mean, c_mean, (size_t)R * sizeof(double));
            memcpy(st->v3_m2, c_m2, (size_t)R * sizeof(double));
        } else {
            uint64_t old_n = st->v3_count;
            uint64_t tot = old_n + (uint64_t)tn;
            double frac = (double)tn / (double)tot;
            double prod = ((double)old_n * (double)tn) / (double)tot;
            for (uint32_t j = 0u; j < R; ++j) {
                double delta = c_mean[j] - st->v3_mean[j];
                st->v3_mean[j] += delta * frac;
                st->v3_m2[j] += c_m2[j] + delta * delta * prod;
            }
            st->v3_count = tot;
        }

        /* 5. Track last 4 projected rows */
        uint32_t push_start = (tn > 4u) ? (tn - 4u) : 0u;
        for (uint32_t t = push_start; t < tn; ++t) {
            memcpy(st->v3_last4[st->v3_last4_pos], z_buf + (size_t)t * R, (size_t)R * sizeof(float));
            st->v3_last4_pos = (st->v3_last4_pos + 1u) & 3u;
            if (st->v3_last4_count < 4u) st->v3_last4_count++;
        }

        st->total_tokens += tn;
        offset += tn;
    }

    if (used_pool) {
        atomic_flag_clear_explicit(&rmut->scratch_busy, memory_order_release);
    } else {
        free(scratch);
    }
    return DORY2_OK;
}

static inline float beta_calibrate_f32(float p_raw, float a, float b, float c) {
    double p = (double)p_raw;
    if (p < 1e-6) p = 1e-6;
    if (p > 1.0 - 1e-6) p = 1.0 - 1e-6;
    double z = (double)a * log(p) - (double)b * log(1.0 - p) + (double)c;
    if (z < -40.0) z = -40.0;
    if (z > 40.0) z = 40.0;
    return (float)(1.0 / (1.0 + exp(-z)));
}

static dory2_status_t v3_stream_finish(
    const dory2_router_t           *r,
    const dory2_router_stream_t    *st,
    const dory2_router_turn_meta_t *turn_meta,
    dory2_router_score_out_t       *out)
{
    if (!r || !st || !out || st->v3_count == 0u || st->v3_last4_count == 0u) return DORY2_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));

    const uint32_t R = r->v3_hdr.rank;
    const uint32_t B = r->v3_hdr.bottleneck_dim;
    const uint32_t M = r->v3_hdr.meta_dim;
    const uint32_t F = r->v3_feat_dim;

    float pooled[7u * DORY2_ROUTER_MAX_RANK + DORY2_ROUTER_MAX_META_DIM];
    float x_norm[7u * DORY2_ROUTER_MAX_RANK + DORY2_ROUTER_MAX_META_DIM];
    float h_bot[DORY2_ROUTER_MAX_BOTTLENECK];

    /* Last-1 token */
    uint32_t last_slot = (st->v3_last4_pos + 3u) & 3u;
    const float *last_1 = st->v3_last4[last_slot];

    /* 1. Assemble 7*R hidden features: [q_g[0], q_g[1], q_t[0], q_t[1], last_1, last_4_mean, std_z] */
    for (int q = 0; q < 2; ++q) {
        float denom = (st->v3_g_l[q] > 1e-12f) ? st->v3_g_l[q] : 1e-12f;
        float inv_l = 1.0f / denom;
        float *dst = pooled + (size_t)q * R;
        for (uint32_t j = 0u; j < R; ++j) dst[j] = st->v3_g_num[q][j] * inv_l;
    }
    for (int q = 0; q < 2; ++q) {
        float *dst = pooled + (size_t)(2 + q) * R;
        if (st->v3_t_has[q] && st->v3_t_l[q] > 0.0f) {
            float denom = (st->v3_t_l[q] > 1e-12f) ? st->v3_t_l[q] : 1e-12f;
            float inv_l = 1.0f / denom;
            for (uint32_t j = 0u; j < R; ++j) dst[j] = st->v3_t_num[q][j] * inv_l;
        } else {
            /* Exact match to t_start = min(turn_start, len - 1) when turn_start >= len */
            memcpy(dst, last_1, (size_t)R * sizeof(float));
        }
    }
    memcpy(pooled + 4u * R, last_1, (size_t)R * sizeof(float));

    float inv_l4 = 1.0f / (float)st->v3_last4_count;
    float *l4_dst = pooled + 5u * R;
    for (uint32_t j = 0u; j < R; ++j) {
        float s = 0.0f;
        for (uint32_t k = 0u; k < st->v3_last4_count; ++k) {
            /* Order-independent sum of stored last_4 rows */
            uint32_t slot = (st->v3_last4_count < 4u) ? k : ((st->v3_last4_pos + k) & 3u);
            s += st->v3_last4[slot][j];
        }
        l4_dst[j] = s * inv_l4;
    }

    float *std_dst = pooled + 6u * R;
    double inv_cnt = 1.0 / (double)st->v3_count;
    for (uint32_t j = 0u; j < R; ++j) {
        float var = (float)(st->v3_m2[j] * inv_cnt);
        if (var < 1e-8f) var = 1e-8f;
        std_dst[j] = sqrtf(var);
    }

    /* 2. Append 6-dim turn metadata (matching TurnMetadata.to_tensor() bit-for-bit) */
    if (M > 0u) {
        float *meta = pooled + 7u * R;
        memset(meta, 0, (size_t)M * sizeof(float));
        if (turn_meta) {
            uint32_t plen = (turn_meta->prompt_len > 0u) ? turn_meta->prompt_len : (uint32_t)st->v3_count;
            if (plen == 0u) plen = 1u;
            uint32_t hpin = (r->v3_hdr.hard_pin_ctx_tokens > 0u)
                          ? r->v3_hdr.hard_pin_ctx_tokens
                          : DORY2_ROUTER_DEFAULT_HARD_PIN_CTX;
            if (M >= 1u) meta[0] = turn_meta->is_post_tool_error ? 1.0f : 0.0f;
            if (M >= 2u) meta[1] = turn_meta->is_retry_after_fail ? 1.0f : 0.0f;
            if (M >= 3u) meta[2] = turn_meta->has_traceback ? 1.0f : 0.0f;
            if (M >= 4u) meta[3] = fminf(1.0f, log1pf((float)turn_meta->turn_idx) / log1pf(16.0f));
            if (M >= 5u) meta[4] = fminf(1.0f, log1pf((float)plen) / log1pf(32768.0f));
            if (M >= 6u) meta[5] = fminf(1.0f, (float)plen / (float)hpin);
        }
    }

    /* 3. LayerNorm(F, eps=1e-5) */
    double mean_d = 0.0;
    for (uint32_t i = 0u; i < F; ++i) mean_d += (double)pooled[i];
    float mean = (float)(mean_d / (double)F);
    double var_d = 0.0;
    for (uint32_t i = 0u; i < F; ++i) {
        double d = (double)pooled[i] - (double)mean;
        var_d += d * d;
    }
    float inv_std = 1.0f / sqrtf((float)(var_d / (double)F) + 1e-5f);
    for (uint32_t i = 0u; i < F; ++i) {
        x_norm[i] = (pooled[i] - mean) * inv_std * r->v3_feat_norm_w[i] + r->v3_feat_norm_b[i];
    }

    /* 4. SwiGLU bottleneck MLP: val = up[0..B-1], gate = up[B..2B-1], h_bot = val * silu(gate) */
    for (uint32_t b = 0u; b < B; ++b) {
        const float *wv = r->v3_mlp_up_w + (size_t)b * F;
        const float *wg = r->v3_mlp_up_w + (size_t)(B + b) * F;
        float sv = r->v3_mlp_up_b[b];
        float sg = r->v3_mlp_up_b[B + b];
        for (uint32_t i = 0u; i < F; ++i) {
            float xv = x_norm[i];
            sv += wv[i] * xv;
            sg += wg[i] * xv;
        }
        float silu_g = sg / (1.0f + expf(-sg));
        h_bot[b] = sv * silu_g;
    }

    /* 5. Direct linear skip + MLP output -> 2 CORN logits */
    float logits[2];
    for (uint32_t c = 0u; c < 2u; ++c) {
        const float *ws = r->v3_skip_w + (size_t)c * F;
        const float *wo = r->v3_mlp_out_w + (size_t)c * B;
        float s = r->v3_skip_b[c];
        for (uint32_t i = 0u; i < F; ++i) s += ws[i] * x_norm[i];
        for (uint32_t b = 0u; b < B; ++b) s += wo[b] * h_bot[b];
        logits[c] = s;
    }

    float raw_p1 = 1.0f / (1.0f + expf(-logits[0]));
    float raw_p2 = 1.0f / (1.0f + expf(-logits[1]));
    float cal_p1 = beta_calibrate_f32(raw_p1, r->v3_hdr.beta1_a, r->v3_hdr.beta1_b, r->v3_hdr.beta1_c);
    float cal_p2 = beta_calibrate_f32(raw_p2, r->v3_hdr.beta2_a, r->v3_hdr.beta2_b, r->v3_hdr.beta2_c);
    float cal_p4 = cal_p1 * cal_p2;

    float pk1 = 1.0f - cal_p1;
    if (pk1 < 1e-7f) pk1 = 1e-7f;
    if (pk1 > 1.0f) pk1 = 1.0f;
    float pk2 = cal_p1 * (1.0f - cal_p2);
    if (pk2 < 1e-7f) pk2 = 1e-7f;
    if (pk2 > 1.0f) pk2 = 1.0f;
    float pk4 = cal_p4;
    if (pk4 < 1e-7f) pk4 = 1e-7f;
    if (pk4 > 1.0f) pk4 = 1.0f;
    float cal_exp_k = pk1 * 1.0f + pk2 * 2.0f + pk4 * 4.0f;

    float rk1 = fmaxf(1e-7f, 1.0f - raw_p1);
    float rk2 = fmaxf(1e-7f, raw_p1 * (1.0f - raw_p2));
    float rk4 = fmaxf(1e-7f, raw_p1 * raw_p2);
    float raw_exp_k = rk1 * 1.0f + rk2 * 2.0f + rk4 * 4.0f;

    out->s_prompt           = cal_exp_k;
    out->tail_expected_k    = raw_exp_k;
    out->seq_ema_expected_k = cal_exp_k;
    out->mean_expected_k    = cal_exp_k;
    out->last_expected_k    = cal_exp_k;
    out->last_logits[0]     = logits[0];
    out->last_logits[1]     = logits[1];
    out->last_probs[0]      = pk1;
    out->last_probs[1]      = pk2;
    out->last_probs[2]      = pk4;
    out->raw_p1             = raw_p1;
    out->raw_p2             = raw_p2;
    out->cal_p1             = cal_p1;
    out->cal_p2             = cal_p2;
    out->cal_p4             = cal_p4;
    return DORY2_OK;
}

/* --------------------------------------------------------------------------
 * Unified Stream Feed & Finish (v1 EMA + v3 CORN)
 * -------------------------------------------------------------------------- */

dory2_status_t dory2_router_stream_feed(
    const dory2_router_t  *r,
    dory2_router_stream_t *st,
    const float           *h_13_chunk,
    uint32_t               chunk_len,
    float                 *out_per_tok_exp_k,
    float                 *out_per_tok_logits)
{
    if (!r || !st || !h_13_chunk || chunk_len == 0u) return DORY2_ERR_INVALID_ARG;
    if (r->version == DORY2_ROUTER_VERSION_V3) {
        return v3_stream_feed(r, st, h_13_chunk, chunk_len);
    }

    const uint32_t D = r->hdr.d_model;
    const uint32_t R = r->hdr.bottleneck_dim;
    const uint32_t C = r->hdr.n_classes;
    const uint32_t F_pad = r->f_pad;
    const float alpha = r->hdr.ema_alpha;
    const float beta  = 1.0f - alpha;
    const float ln_eps = r->hdr.layer_norm_eps;
    const float inv_r = 1.0f / (float)R;

    const uint32_t tile_cap = (chunk_len < D2_ROUTER_TILE_TOKENS) ? chunk_len : D2_ROUTER_TILE_TOKENS;
    const size_t n_irms   = (size_t)tile_cap;
    const size_t n_yproj  = (size_t)tile_cap * F_pad;
    const size_t n_z      = (size_t)tile_cap * R;
    const size_t n_g      = (size_t)tile_cap * R;
    const size_t n_ez     = (size_t)tile_cap * R;
    const size_t n_eg     = (size_t)tile_cap * R;
    const size_t n_skip_e = (size_t)tile_cap * C;
    const size_t n_out    = (size_t)tile_cap * C;
    const size_t need_floats = n_irms + n_yproj + n_z + n_g + n_ez + n_eg + n_skip_e + n_out;

    dory2_router_t *rmut = (dory2_router_t *)r;
    bool used_pool = false;
    float *scratch = NULL;
    if (rmut->scratch_pool && need_floats <= rmut->scratch_floats &&
        !atomic_flag_test_and_set_explicit(&rmut->scratch_busy, memory_order_acquire)) {
        scratch = rmut->scratch_pool;
        used_pool = true;
    } else {
        scratch = (float *)malloc(need_floats * sizeof(float));
        if (!scratch) return DORY2_ERR_NOMEM;
    }

    float *inv_rms  = scratch;
    float *y_proj   = inv_rms  + n_irms;
    float *z_buf    = y_proj   + n_yproj;
    float *g_buf    = z_buf    + n_z;
    float *ez_buf   = g_buf    + n_g;
    float *eg_buf   = ez_buf   + n_ez;
    float *skip_buf = eg_buf   + n_eg;
    float *out_buf  = skip_buf + n_skip_e;

    uint32_t offset = 0u;
    while (offset < chunk_len) {
        uint32_t tn = chunk_len - offset;
        if (tn > tile_cap) tn = tile_cap;
        const float *h_tile = h_13_chunk + (size_t)offset * D;

        compute_inv_rms_rows(h_tile, inv_rms, tn, D, r->hdr.rms_norm_eps);
        matmul_nn_f32(h_tile, r->w_fused_t, y_proj, tn, F_pad, D);

        for (uint32_t t = 0u; t < tn; ++t) {
            const float ir    = inv_rms[t];
            const float *row  = y_proj + (size_t)t * F_pad;
            const float *y_da = row;
            const float *y_db = row + R;
            const float *y_sa = row + 2u * R;
            const float *y_sb = row + 2u * R + C;
            float *zt = z_buf + (size_t)t * R;
            float *sk = skip_buf + (size_t)t * C;

            if (!st->ema_initialized && st->total_tokens + t == 0u) {
                for (uint32_t j = 0u; j < R; ++j) st->ema_down[j] = y_db[j] * ir;
                for (uint32_t c = 0u; c < C; ++c) st->ema_skip[c] = y_sb[c] * ir;
            } else {
#if D2_ROUTER_NEON
                float32x4_t vai = vdupq_n_f32(alpha * ir);
                float32x4_t vb  = vdupq_n_f32(beta);
                uint32_t j = 0u;
                for (; j + 4u <= R; j += 4u) {
                    float32x4_t e = vaddq_f32(vmulq_f32(vld1q_f32(st->ema_down + j), vb),
                                              vmulq_f32(vld1q_f32(y_db + j), vai));
                    vst1q_f32(st->ema_down + j, e);
                }
                for (; j < R; ++j) st->ema_down[j] = beta * st->ema_down[j] + (alpha * ir) * y_db[j];
#else
                for (uint32_t j = 0u; j < R; ++j) st->ema_down[j] = beta * st->ema_down[j] + (alpha * ir) * y_db[j];
#endif
                for (uint32_t c = 0u; c < C; ++c) {
                    st->ema_skip[c] = beta * st->ema_skip[c] + (alpha * ir) * y_sb[c];
                }
            }

            for (uint32_t c = 0u; c < C; ++c) {
                sk[c] = y_sa[c] * ir + st->ema_skip[c] + r->skip_b[c];
            }

            float mean = 0.0f;
            for (uint32_t j = 0u; j < R; ++j) {
                float v = y_da[j] * ir + st->ema_down[j] + r->down_b[j];
                zt[j] = v;
                mean += v;
            }
            mean *= inv_r;

            float var = 0.0f;
            for (uint32_t j = 0u; j < R; ++j) {
                float diff = zt[j] - mean;
                var += diff * diff;
            }
            float inv_std = 1.0f / sqrtf(var * inv_r + ln_eps);
            for (uint32_t j = 0u; j < R; ++j) {
                zt[j] = (zt[j] - mean) * inv_std * r->bn_w[j] + r->bn_b[j];
            }
        }

        matmul_nn_f32(z_buf, r->gate_w_t, g_buf, tn, R, R);

        const uint32_t n_tr = tn * R;
        for (uint32_t t = 0u; t < tn; ++t) {
            const float *zt = z_buf + (size_t)t * R;
            const float *gt = g_buf + (size_t)t * R;
            float *ezt = ez_buf + (size_t)t * R;
            float *egt = eg_buf + (size_t)t * R;
            for (uint32_t j = 0u; j < R; ++j) {
                ezt[j] = -zt[j];
                egt[j] = -(gt[j] + r->gate_b[j]);
            }
        }
#if defined(__APPLE__) && !defined(DORY2_ROUTER_NO_ACCELERATE)
        int n_tr_i = (int)n_tr;
        vvexpf(ez_buf, ez_buf, &n_tr_i);
        vvexpf(eg_buf, eg_buf, &n_tr_i);
#else
        for (uint32_t k = 0u; k < n_tr; ++k) {
            ez_buf[k] = expf(ez_buf[k]);
            eg_buf[k] = expf(eg_buf[k]);
        }
#endif
        for (uint32_t k = 0u; k < n_tr; ++k) {
            z_buf[k] = z_buf[k] / ((1.0f + ez_buf[k]) * (1.0f + eg_buf[k]));
        }

        matmul_nn_f32(z_buf, r->out_w_t, out_buf, tn, C, R);

        for (uint32_t t = 0u; t < tn; ++t) {
            const float *sk = skip_buf + (size_t)t * C;
            const float *ob = out_buf  + (size_t)t * C;
            float logits[DORY2_ROUTER_MAX_CLASSES];
            float max_l = -1e30f;
            for (uint32_t c = 0u; c < C; ++c) {
                float l = sk[c] + ob[c];
                logits[c] = l;
                if (l > max_l) max_l = l;
            }
            float probs[DORY2_ROUTER_MAX_CLASSES];
            float sum_e = 0.0f;
            for (uint32_t c = 0u; c < C; ++c) {
                probs[c] = expf(logits[c] - max_l);
                sum_e += probs[c];
            }
            float inv_se = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / (float)C);
            float exp_k = 0.0f;
            for (uint32_t c = 0u; c < C; ++c) {
                probs[c] *= inv_se;
                exp_k += probs[c] * r->depth_values[c];
            }

            if (st->total_tokens == 0u) {
                st->ema_exp_k = exp_k;
            } else {
                st->ema_exp_k = beta * st->ema_exp_k + alpha * exp_k;
            }
            st->sum_exp_k += (double)exp_k;
            if (st->tail_cap > 0u) {
                st->tail_ring[st->tail_pos] = exp_k;
                st->tail_pos = (st->tail_pos + 1u) % st->tail_cap;
            }
            for (uint32_t c = 0u; c < C; ++c) {
                st->last_logits[c] = logits[c];
                st->last_probs[c]  = probs[c];
            }
            st->last_expected_k = exp_k;
            st->total_tokens++;
            st->ema_initialized = true;

            uint32_t gidx = offset + t;
            if (out_per_tok_exp_k) out_per_tok_exp_k[gidx] = exp_k;
            if (out_per_tok_logits) {
                memcpy(out_per_tok_logits + (size_t)gidx * C, logits, C * sizeof(float));
            }
        }

        offset += tn;
    }

    if (used_pool) {
        atomic_flag_clear_explicit(&rmut->scratch_busy, memory_order_release);
    } else {
        free(scratch);
    }
    return DORY2_OK;
}

dory2_status_t dory2_router_stream_finish_ex(
    const dory2_router_t           *r,
    const dory2_router_stream_t    *st,
    const dory2_router_turn_meta_t *turn_meta,
    dory2_router_score_out_t       *out)
{
    if (!r || !st || !out || st->total_tokens == 0u) return DORY2_ERR_INVALID_ARG;
    if (r->version == DORY2_ROUTER_VERSION_V3) {
        return v3_stream_finish(r, st, turn_meta, out);
    }

    memset(out, 0, sizeof(*out));
    uint32_t P = st->total_tokens;
    uint32_t tail_n = (P < st->tail_cap) ? P : st->tail_cap;
    float tail_exp_k = st->last_expected_k;
    if (tail_n > 1u) {
        uint32_t start = (P < st->tail_cap) ? 0u : st->tail_pos;
        double w_sum = 0.0;
        double val_sum = 0.0;
        double inv_span = 1.0 / (double)(tail_n - 1u);
        for (uint32_t i = 0u; i < tail_n; ++i) {
            double w = 0.5 + (double)i * inv_span;
            float v = st->tail_ring[(start + i) % st->tail_cap];
            val_sum += w * (double)v;
            w_sum += w;
        }
        tail_exp_k = (float)(val_sum / w_sum);
    }

    float tw = r->hdr.tail_weight;
    out->tail_expected_k    = tail_exp_k;
    out->seq_ema_expected_k = st->ema_exp_k;
    out->mean_expected_k    = (float)(st->sum_exp_k / (double)P);
    out->s_prompt           = tw * tail_exp_k + (1.0f - tw) * st->ema_exp_k;
    out->last_expected_k    = st->last_expected_k;
    for (uint32_t c = 0u; c < r->hdr.n_classes; ++c) {
        out->last_logits[c] = st->last_logits[c];
        out->last_probs[c]  = st->last_probs[c];
    }
    return DORY2_OK;
}

dory2_status_t dory2_router_stream_finish(
    const dory2_router_t        *r,
    const dory2_router_stream_t *st,
    dory2_router_score_out_t    *out)
{
    return dory2_router_stream_finish_ex(r, st, NULL, out);
}

static void warm_ema_prefix_vec(const float *h_in, uint32_t n_toks, uint32_t D,
                                float alpha, float eps, float *out_ema_unscaled) {
    const float beta = 1.0f - alpha;
    const float inv_d = 1.0f / (float)D;
    for (uint32_t t = 0u; t < n_toks; ++t) {
        const float *x = h_in + (size_t)t * D;
        float sum_sq = 0.0f;
#if D2_ROUTER_NEON
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        uint32_t d = 0u;
        for (; d + 16u <= D; d += 16u) {
            float32x4_t v0 = vld1q_f32(x + d),       v1 = vld1q_f32(x + d + 4u);
            float32x4_t v2 = vld1q_f32(x + d + 8u),  v3 = vld1q_f32(x + d + 12u);
            a0 = vaddq_f32(a0, vmulq_f32(v0, v0)); a1 = vaddq_f32(a1, vmulq_f32(v1, v1));
            a2 = vaddq_f32(a2, vmulq_f32(v2, v2)); a3 = vaddq_f32(a3, vmulq_f32(v3, v3));
        }
        sum_sq = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        for (; d < D; ++d) sum_sq += x[d] * x[d];
        float ir = 1.0f / sqrtf(sum_sq * inv_d + eps);
        if (t == 0u) {
            float32x4_t vr = vdupq_n_f32(ir);
            d = 0u;
            for (; d + 16u <= D; d += 16u) {
                vst1q_f32(out_ema_unscaled + d,       vmulq_f32(vld1q_f32(x + d),       vr));
                vst1q_f32(out_ema_unscaled + d + 4u,  vmulq_f32(vld1q_f32(x + d + 4u),  vr));
                vst1q_f32(out_ema_unscaled + d + 8u,  vmulq_f32(vld1q_f32(x + d + 8u),  vr));
                vst1q_f32(out_ema_unscaled + d + 12u, vmulq_f32(vld1q_f32(x + d + 12u), vr));
            }
            for (; d < D; ++d) out_ema_unscaled[d] = x[d] * ir;
        } else {
            float32x4_t vb = vdupq_n_f32(beta);
            float32x4_t va = vdupq_n_f32(alpha * ir);
            d = 0u;
            for (; d + 16u <= D; d += 16u) {
                vst1q_f32(out_ema_unscaled + d,       vaddq_f32(vmulq_f32(vld1q_f32(out_ema_unscaled + d),       vb), vmulq_f32(vld1q_f32(x + d),       va)));
                vst1q_f32(out_ema_unscaled + d + 4u,  vaddq_f32(vmulq_f32(vld1q_f32(out_ema_unscaled + d + 4u),  vb), vmulq_f32(vld1q_f32(x + d + 4u),  va)));
                vst1q_f32(out_ema_unscaled + d + 8u,  vaddq_f32(vmulq_f32(vld1q_f32(out_ema_unscaled + d + 8u),  vb), vmulq_f32(vld1q_f32(x + d + 8u),  va)));
                vst1q_f32(out_ema_unscaled + d + 12u, vaddq_f32(vmulq_f32(vld1q_f32(out_ema_unscaled + d + 12u), vb), vmulq_f32(vld1q_f32(x + d + 12u), va)));
            }
            for (; d < D; ++d) out_ema_unscaled[d] = beta * out_ema_unscaled[d] + (alpha * ir) * x[d];
        }
#else
        for (uint32_t d = 0u; d < D; ++d) sum_sq += x[d] * x[d];
        float ir = 1.0f / sqrtf(sum_sq * inv_d + eps);
        if (t == 0u) {
            for (uint32_t d = 0u; d < D; ++d) out_ema_unscaled[d] = x[d] * ir;
        } else {
            for (uint32_t d = 0u; d < D; ++d) out_ema_unscaled[d] = beta * out_ema_unscaled[d] + (alpha * ir) * x[d];
        }
#endif
    }
}

dory2_status_t dory2_router_score_ex(
    const dory2_router_t           *r,
    const float                    *h_13,
    uint32_t                        seq_len,
    const dory2_router_turn_meta_t *turn_meta,
    dory2_router_score_out_t       *out)
{
    if (!r || !h_13 || seq_len == 0u || !out) return DORY2_ERR_INVALID_ARG;
    if (r->version == DORY2_ROUTER_VERSION_V3) {
        uint32_t t_start = turn_meta ? turn_meta->turn_start_idx : 0u;
        if (t_start >= seq_len) t_start = seq_len - 1u;
        dory2_router_stream_t st;
        dory2_router_stream_init_ex(&st, r, t_start);
        dory2_status_t rc = v3_stream_feed(r, &st, h_13, seq_len);
        if (rc != DORY2_OK) return rc;
        return v3_stream_finish(r, &st, turn_meta, out);
    }
    return dory2_router_score(r, h_13, seq_len, out, NULL, NULL);
}

dory2_status_t dory2_router_score(
    const dory2_router_t     *r,
    const float              *h_13,
    uint32_t                  seq_len,
    dory2_router_score_out_t *out,
    float                    *out_per_tok_exp_k,
    float                    *out_per_tok_logits)
{
    if (!r || !h_13 || seq_len == 0u || !out) return DORY2_ERR_INVALID_ARG;
    if (r->version == DORY2_ROUTER_VERSION_V3) {
        return dory2_router_score_ex(r, h_13, seq_len, NULL, out);
    }

    dory2_router_stream_t st;
    dory2_router_stream_init(&st, r);

    const float *src = h_13;
    uint32_t eval_len = seq_len;
    const uint32_t eval_tail = r->hdr.tail_window + 20u;
    if (!out_per_tok_exp_k && !out_per_tok_logits && seq_len > eval_tail) {
        const uint32_t D = r->hdr.d_model;
        const uint32_t R = r->hdr.bottleneck_dim;
        const uint32_t C = r->hdr.n_classes;
        const uint32_t F_pad = r->f_pad;
        uint32_t eval_start = seq_len - eval_tail;
        uint32_t vec_warm = (r->exact_window > eval_tail) ? (r->exact_window - eval_tail) : 48u;
        if (vec_warm < 48u) vec_warm = 48u;
        uint32_t warm_start = (eval_start > vec_warm) ? (eval_start - vec_warm) : 0u;
        uint32_t n_warm = eval_start - warm_start;

        float *ema_vec = NULL;
        float y_init[2u * (DORY2_ROUTER_MAX_BOTTLENECK + DORY2_ROUTER_MAX_CLASSES) + 16u];
        dory2_router_t *rmut = (dory2_router_t *)r;
        bool used_pool = false;
        if (rmut->scratch_pool && rmut->scratch_floats >= D &&
            !atomic_flag_test_and_set_explicit(&rmut->scratch_busy, memory_order_acquire)) {
            ema_vec = rmut->scratch_pool;
            used_pool = true;
        } else {
            ema_vec = (float *)malloc((size_t)D * sizeof(float));
            if (!ema_vec) return DORY2_ERR_NOMEM;
        }
        warm_ema_prefix_vec(h_13 + (size_t)warm_start * D, n_warm, D, r->hdr.ema_alpha, r->hdr.rms_norm_eps, ema_vec);
        matmul_nn_f32(ema_vec, r->w_fused_t, y_init, 1u, F_pad, D);
        if (used_pool) {
            atomic_flag_clear_explicit(&rmut->scratch_busy, memory_order_release);
        } else {
            free(ema_vec);
        }
        memcpy(st.ema_down, y_init + R, R * sizeof(float));
        memcpy(st.ema_skip, y_init + 2u * R + C, C * sizeof(float));
        st.ema_initialized = true;
        src = h_13 + (size_t)eval_start * D;
        eval_len = eval_tail;
    }

    dory2_status_t rc = dory2_router_stream_feed(r, &st, src, eval_len, out_per_tok_exp_k, out_per_tok_logits);
    if (rc != DORY2_OK) return rc;
    return dory2_router_stream_finish(r, &st, out);
}

/* --------------------------------------------------------------------------
 * Hard Architectural K=4 Pins & Composite Turn-Level Decision Policy
 * -------------------------------------------------------------------------- */

bool dory2_router_is_hard_pinned(
    const dory2_router_t      *r,
    uint32_t                   prompt_len,
    bool                       is_compaction_turn,
    dory2_router_pin_reason_t *out_reason)
{
    uint32_t ctx_pin = r ? r->hdr.hard_pin_ctx_tokens : DORY2_ROUTER_DEFAULT_HARD_PIN_CTX;
    if (is_compaction_turn) {
        if (out_reason) *out_reason = DORY2_PIN_COMPACTION_TURN;
        return true;
    }
    if (ctx_pin > 0u && prompt_len >= ctx_pin) {
        if (out_reason) *out_reason = DORY2_PIN_LONG_CONTEXT_32K;
        return true;
    }
    if (out_reason) *out_reason = DORY2_PIN_NONE;
    return false;
}

static uint32_t snap_to_allowed_depth(const dory2_router_t *r, uint32_t raw_k, uint32_t max_loops) {
    uint32_t chosen = 0u;
    if (r) {
        for (uint32_t c = 0u; c < r->hdr.n_classes; ++c) {
            uint32_t d = r->hdr.allowed_depths[c];
            if (d <= max_loops && d >= raw_k) { chosen = d; break; }
        }
        if (chosen == 0u) {
            for (uint32_t c = r->hdr.n_classes; c > 0u; --c) {
                uint32_t d = r->hdr.allowed_depths[c - 1u];
                if (d <= max_loops) { chosen = d; break; }
            }
        }
    }
    if (chosen == 0u) chosen = (raw_k <= max_loops) ? raw_k : max_loops;
    if (chosen == 0u) chosen = 1u;
    return chosen;
}

static void resolve_v3_thresholds(const dory2_router_t *r, dory2_router_stratum_t stratum,
                                  float *out_t1, float *out_t4) {
    if (r->v3_thresh_override) {
        *out_t1 = r->v3_override_t1;
        *out_t4 = r->v3_override_t4;
        return;
    }
    switch (stratum) {
        case DORY2_STRATUM_HARD_CODE:
            *out_t1 = r->v3_hdr.t1_hard_code;
            *out_t4 = r->v3_hdr.t4_hard_code;
            break;
        case DORY2_STRATUM_MULTI_TURN_TERMINAL:
            *out_t1 = r->v3_hdr.t1_multi_turn;
            *out_t4 = r->v3_hdr.t4_multi_turn;
            break;
        case DORY2_STRATUM_GENERAL:
        default:
            *out_t1 = r->v3_hdr.t1_general;
            *out_t4 = r->v3_hdr.t4_general;
            break;
    }
}

dory2_status_t dory2_router_decide_ex(
    const dory2_router_t           *r,
    const dory2_router_score_out_t *score,
    uint32_t                        prompt_len,
    bool                            is_compaction_turn,
    const dory2_router_turn_meta_t *turn_meta,
    bool                            allow_direct_k2,
    bool                            loop_draft_available,
    uint32_t                        max_loops,
    dory2_router_decision_t        *out)
{
    if (!r || !out) return DORY2_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    if (max_loops == 0u) max_loops = 4u;

    uint32_t k4_pin = (max_loops >= 4u) ? 4u : max_loops;
    dory2_router_pin_reason_t pin = DORY2_PIN_NONE;
    uint32_t k_turn = k4_pin;

    if (dory2_router_is_hard_pinned(r, prompt_len, is_compaction_turn, &pin)) {
        k_turn = k4_pin;
        out->s_prompt = score ? score->s_prompt : (float)k4_pin;
        out->pin_reason = pin;
    } else if (r->version == DORY2_ROUTER_VERSION_V3) {
        if (!score) return DORY2_ERR_INVALID_ARG;
        out->s_prompt = score->s_prompt;
        out->pin_reason = DORY2_PIN_NONE;

        dory2_router_stratum_t st = turn_meta ? turn_meta->stratum : DORY2_STRATUM_GENERAL;
        float t1 = 0.45f, t4 = 0.30f;
        resolve_v3_thresholds(r, st, &t1, &t4);

        bool err_floor = turn_meta && (turn_meta->is_post_tool_error || turn_meta->is_retry_after_fail);
        uint32_t raw_k = 1u;
        /* Dominance-safe 2D decision cascade: check p_1 * p_2 >= t_4 FIRST! */
        if (score->cal_p4 >= t4) {
            raw_k = 4u;
        } else if (score->cal_p1 >= t1) {
            raw_k = 2u;
        } else if (err_floor) {
            raw_k = 2u;
            out->pin_reason = DORY2_PIN_SAFETY_FLOOR_TOOL_ERROR_K2;
        } else {
            raw_k = 1u;
        }
        k_turn = snap_to_allowed_depth(r, raw_k, max_loops);
    } else {
        if (!score) return DORY2_ERR_INVALID_ARG;
        float s = score->s_prompt;
        out->s_prompt = s;
        out->pin_reason = DORY2_PIN_NONE;
        uint32_t raw_k = (s < r->tau_12) ? 1u : ((s < r->tau_24) ? 2u : 4u);
        k_turn = snap_to_allowed_depth(r, raw_k, max_loops);
    }

    /* Composite Turn-Level Dispatch Policy (zero GDP state fracture) */
    if (k_turn == 1u) {
        out->k_turn = 1u;
        out->use_loop_draft = false;
        out->draft_loops = 0u;
        out->spec_gamma = 0u;
    } else if (k_turn == 2u) {
        if (allow_direct_k2) {
            out->k_turn = 2u;
            out->use_loop_draft = false;
            out->draft_loops = 0u;
            out->spec_gamma = 0u;
        } else {
            out->k_turn = k4_pin;
            out->use_loop_draft = loop_draft_available && (k4_pin > 1u);
            out->draft_loops = out->use_loop_draft ? 1u : 0u;
            out->spec_gamma = out->use_loop_draft ? 4u : 0u;
        }
    } else {
        out->k_turn = k_turn;
        out->use_loop_draft = loop_draft_available && (k_turn > 1u);
        out->draft_loops = out->use_loop_draft ? 1u : 0u;
        out->spec_gamma = out->use_loop_draft ? 4u : 0u;
    }

    return DORY2_OK;
}

dory2_status_t dory2_router_decide(
    const dory2_router_t           *r,
    const dory2_router_score_out_t *score,
    uint32_t                        prompt_len,
    bool                            is_compaction_turn,
    bool                            allow_direct_k2,
    bool                            loop_draft_available,
    uint32_t                        max_loops,
    dory2_router_decision_t        *out)
{
    return dory2_router_decide_ex(r, score, prompt_len, is_compaction_turn, NULL,
                                  allow_direct_k2, loop_draft_available, max_loops, out);
}

/* --------------------------------------------------------------------------
 * Text & OpenAI JSON Turn-Metadata / Stratum Inference
 * -------------------------------------------------------------------------- */

static bool contains_ci(const char *hay, size_t hlen, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0u || nlen > hlen) return false;
    for (size_t i = 0u; i + nlen <= hlen; ++i) {
        size_t j = 0u;
        while (j < nlen && tolower((unsigned char)hay[i + j]) == tolower((unsigned char)needle[j])) {
            ++j;
        }
        if (j == nlen) return true;
    }
    return false;
}

static bool is_hws(char c) {
    return c == ' ' || c == '\t';
}

/* Matches horizontal-whitespace-only non-zero exit/return code patterns (never matches exit code: 0). */
static bool detect_nonzero_exit_code(const char *s, size_t len) {
    static const char *const k_prefixes[] = {
        "exit", "return", "returncode", "exited"
    };
    for (size_t i = 0u; i < len; ++i) {
        int matched = -1;
        for (int p = 0; p < 4; ++p) {
            size_t pl = strlen(k_prefixes[p]);
            if (i + pl <= len) {
                size_t k = 0u;
                while (k < pl && tolower((unsigned char)s[i + k]) == k_prefixes[p][k]) ++k;
                if (k == pl) { matched = p; break; }
            }
        }
        if (matched < 0) continue;
        size_t pos = i + strlen(k_prefixes[matched]);
        if (matched == 0) { /* "exit" [hws]* ("code"|"status") */
            while (pos < len && is_hws(s[pos])) ++pos;
            if (pos + 4u <= len &&
                tolower((unsigned char)s[pos]) == 'c' && tolower((unsigned char)s[pos + 1u]) == 'o' &&
                tolower((unsigned char)s[pos + 2u]) == 'd' && tolower((unsigned char)s[pos + 3u]) == 'e') {
                pos += 4u;
            } else if (pos + 6u <= len &&
                tolower((unsigned char)s[pos]) == 's' && tolower((unsigned char)s[pos + 1u]) == 't' &&
                tolower((unsigned char)s[pos + 2u]) == 'a' && tolower((unsigned char)s[pos + 3u]) == 't' &&
                tolower((unsigned char)s[pos + 4u]) == 'u' && tolower((unsigned char)s[pos + 5u]) == 's') {
                pos += 6u;
            } else {
                continue;
            }
        } else if (matched == 1) { /* "return" [hws]* "code" */
            if (pos + 4u <= len &&
                tolower((unsigned char)s[pos]) == 'c' && tolower((unsigned char)s[pos + 1u]) == 'o' &&
                tolower((unsigned char)s[pos + 2u]) == 'd' && tolower((unsigned char)s[pos + 3u]) == 'e') {
                pos += 4u;
            } else {
                while (pos < len && is_hws(s[pos])) ++pos;
                if (pos + 4u <= len &&
                    tolower((unsigned char)s[pos]) == 'c' && tolower((unsigned char)s[pos + 1u]) == 'o' &&
                    tolower((unsigned char)s[pos + 2u]) == 'd' && tolower((unsigned char)s[pos + 3u]) == 'e') {
                    pos += 4u;
                } else {
                    continue;
                }
            }
        } else if (matched == 3) { /* "exited" [hws]+ "with" ([hws]+ "code")? */
            if (pos >= len || !is_hws(s[pos])) continue;
            while (pos < len && is_hws(s[pos])) ++pos;
            if (pos + 4u > len ||
                tolower((unsigned char)s[pos]) != 'w' || tolower((unsigned char)s[pos + 1u]) != 'i' ||
                tolower((unsigned char)s[pos + 2u]) != 't' || tolower((unsigned char)s[pos + 3u]) != 'h') {
                continue;
            }
            pos += 4u;
            size_t save = pos;
            if (pos < len && is_hws(s[pos])) {
                while (pos < len && is_hws(s[pos])) ++pos;
                if (pos + 4u <= len &&
                    tolower((unsigned char)s[pos]) == 'c' && tolower((unsigned char)s[pos + 1u]) == 'o' &&
                    tolower((unsigned char)s[pos + 2u]) == 'd' && tolower((unsigned char)s[pos + 3u]) == 'e') {
                    pos += 4u;
                } else {
                    pos = save;
                }
            }
        }
        /* Optional [hws]* [:|=]? [hws]* -?[1-9][0-9]* on the SAME line */
        while (pos < len && is_hws(s[pos])) ++pos;
        if (pos < len && (s[pos] == ':' || s[pos] == '=')) ++pos;
        while (pos < len && is_hws(s[pos])) ++pos;
        if (pos < len && s[pos] == '-') ++pos;
        if (pos < len && s[pos] >= '1' && s[pos] <= '9') return true;
    }
    return false;
}

/* Matches `stderr[ \t]*:[ \t]*<non-ws-on-same-line>` (empty `stderr:\n` does NOT match). */
static bool detect_nonempty_stderr(const char *s, size_t len) {
    for (size_t i = 0u; i + 7u <= len; ++i) {
        if (tolower((unsigned char)s[i]) == 's' &&
            tolower((unsigned char)s[i + 1u]) == 't' &&
            tolower((unsigned char)s[i + 2u]) == 'd' &&
            tolower((unsigned char)s[i + 3u]) == 'e' &&
            tolower((unsigned char)s[i + 4u]) == 'r' &&
            tolower((unsigned char)s[i + 5u]) == 'r') {
            size_t pos = i + 6u;
            while (pos < len && is_hws(s[pos])) ++pos;
            if (pos < len && s[pos] == ':') {
                ++pos;
                while (pos < len && is_hws(s[pos])) ++pos;
                if (pos < len && s[pos] != '\n' && s[pos] != '\r' && !isspace((unsigned char)s[pos])) {
                    return true;
                }
            }
        }
    }
    return false;
}

static bool detect_traceback_text(const char *s, size_t len) {
    static const char *const k_tb[] = {
        "traceback (most recent call last)",
        "assertionerror",
        "syntaxerror",
        "typeerror:",
        "valueerror:",
        "keyerror:",
        "attributeerror:",
        "filenotfounderror",
        "importerror:",
        "modulenotfounderror",
        "errno ",
        "exception:"
    };
    for (size_t i = 0u; i < sizeof(k_tb) / sizeof(k_tb[0]); ++i) {
        if (contains_ci(s, len, k_tb[i])) return true;
    }
    return false;
}

static bool detect_tool_error_keywords(const char *s, size_t len, bool is_tool_role) {
    if (detect_nonzero_exit_code(s, len) || detect_nonempty_stderr(s, len)) return true;
    if (is_tool_role) {
        static const char *const k_tool_kw[] = {
            "command failed",
            "command not found",
            "permission denied",
            "no such file or directory",
            "error:",
            "failed (",
            "failed:",
            "tool_error"
        };
        for (size_t i = 0u; i < sizeof(k_tool_kw) / sizeof(k_tool_kw[0]); ++i) {
            if (contains_ci(s, len, k_tool_kw[i])) return true;
        }
    } else {
        if (contains_ci(s, len, "command failed") || contains_ci(s, len, "tool_error")) return true;
    }
    return false;
}

static bool detect_retry_keywords(const char *s, size_t len) {
    static const char *const k_retry[] = {
        "try again",
        "fix the error",
        "previous attempt failed",
        "tests failed",
        "still failing"
    };
    for (size_t i = 0u; i < sizeof(k_retry) / sizeof(k_retry[0]); ++i) {
        if (contains_ci(s, len, k_retry[i])) return true;
    }
    return false;
}

static bool detect_code_cues(const char *s, size_t len) {
    static const char *const k_code[] = {
        "def ",
        "class ",
        "import ",
        "```python",
        "python",
        "pytest",
        "function",
        "algorithm",
        "task_func"
    };
    for (size_t i = 0u; i < sizeof(k_code) / sizeof(k_code[0]); ++i) {
        if (contains_ci(s, len, k_code[i])) return true;
    }
    return false;
}

void dory2_router_infer_turn_meta_from_text(
    const char               *text,
    size_t                    text_len,
    uint32_t                  prompt_len,
    dory2_router_turn_meta_t *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->prompt_len = prompt_len;
    if (!text || text_len == 0u) return;

    bool has_tb = detect_traceback_text(text, text_len);
    bool is_err = detect_tool_error_keywords(text, text_len, false);
    bool is_ret = detect_retry_keywords(text, text_len);

    out->has_traceback = has_tb;
    out->is_post_tool_error = is_err;
    out->is_retry_after_fail = is_ret;
    out->stratum = detect_code_cues(text, text_len) ? DORY2_STRATUM_HARD_CODE : DORY2_STRATUM_GENERAL;
}

/* Parse a JSON string or array-of-text-parts into a freshly allocated buffer (bounded at 32 KB). */
static char *parse_msg_content_alloc(const char **pp, const char *end, size_t *out_len) {
    *out_len = 0u;
    const char *p = dory2_json_skip_ws(*pp, end);
    if (p >= end) return NULL;
    const size_t cap = 32768u;
    if (*p == '"') {
        char *buf = (char *)malloc(cap);
        if (!buf) { (void)dory2_json_skip_value(pp, end); return NULL; }
        size_t n = 0u;
        if (!dory2_json_parse_string(&p, end, buf, cap, &n)) {
            free(buf);
            (void)dory2_json_skip_value(pp, end);
            return NULL;
        }
        *pp = p;
        *out_len = n;
        return buf;
    }
    if (*p == '[') {
        char *buf = (char *)calloc(1u, cap);
        if (!buf) { (void)dory2_json_skip_value(pp, end); return NULL; }
        size_t pos = 0u;
        ++p;
        for (;;) {
            p = dory2_json_skip_ws(p, end);
            if (p >= end) break;
            if (*p == ']') { ++p; break; }
            if (*p == '{') {
                ++p;
                for (;;) {
                    p = dory2_json_skip_ws(p, end);
                    if (p >= end) break;
                    if (*p == '}') { ++p; break; }
                    char k[64];
                    if (!dory2_json_parse_string(&p, end, k, sizeof(k), NULL)) break;
                    p = dory2_json_skip_ws(p, end);
                    if (p >= end || *p != ':') break;
                    ++p; p = dory2_json_skip_ws(p, end);
                    if (strcmp(k, "text") == 0 && p < end && *p == '"') {
                        char *part = (char *)malloc(8192u);
                        size_t pn = 0u;
                        if (part && dory2_json_parse_string(&p, end, part, 8192u, &pn)) {
                            if (pos > 0u && pos + 1u < cap) buf[pos++] = '\n';
                            size_t cp = (pn < cap - 1u - pos) ? pn : (cap - 1u - pos);
                            if (cp > 0u) { memcpy(buf + pos, part, cp); pos += cp; buf[pos] = '\0'; }
                        } else {
                            (void)dory2_json_skip_value(&p, end);
                        }
                        free(part);
                    } else if (!dory2_json_skip_value(&p, end)) {
                        break;
                    }
                    p = dory2_json_skip_ws(p, end);
                    if (p < end && *p == ',') ++p;
                }
            } else if (!dory2_json_skip_value(&p, end)) {
                break;
            }
            p = dory2_json_skip_ws(p, end);
            if (p < end && *p == ',') ++p;
        }
        *pp = p;
        *out_len = pos;
        return buf;
    }
    (void)dory2_json_skip_value(pp, end);
    return NULL;
}

void dory2_router_infer_turn_meta_from_json(
    const char               *json_body,
    size_t                    json_len,
    bool                      has_tools,
    uint32_t                  prompt_len,
    dory2_router_turn_meta_t *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->prompt_len = prompt_len;
    if (!json_body || json_len == 0u) return;

    const char *end = json_body + json_len;
    const char *p = dory2_json_skip_ws(json_body, end);
    if (p >= end || *p != '{') return;
    ++p;

    uint32_t assistant_turns = 0u;
    uint32_t tool_msgs = 0u;
    bool saw_tool_calls = false;

    /* Rolling buffer of last 2 non-system messages */
    char  *rec_text[2] = { NULL, NULL };
    size_t rec_len[2]  = { 0u, 0u };
    char   last_role[32] = "";

    for (;;) {
        p = dory2_json_skip_ws(p, end);
        if (p >= end || *p == '}') break;
        char k[64];
        if (!dory2_json_parse_string(&p, end, k, sizeof(k), NULL)) break;
        p = dory2_json_skip_ws(p, end);
        if (p >= end || *p != ':') break;
        ++p; p = dory2_json_skip_ws(p, end);

        if ((strcmp(k, "messages") == 0 || strcmp(k, "input") == 0) && p < end && *p == '[') {
            ++p;
            for (;;) {
                p = dory2_json_skip_ws(p, end);
                if (p >= end) break;
                if (*p == ']') { ++p; break; }
                if (*p == '{') {
                    ++p;
                    char role[32] = "";
                    char *content = NULL;
                    size_t clen = 0u;
                    for (;;) {
                        p = dory2_json_skip_ws(p, end);
                        if (p >= end) break;
                        if (*p == '}') { ++p; break; }
                        char mk[64];
                        if (!dory2_json_parse_string(&p, end, mk, sizeof(mk), NULL)) break;
                        p = dory2_json_skip_ws(p, end);
                        if (p >= end || *p != ':') break;
                        ++p; p = dory2_json_skip_ws(p, end);
                        if (strcmp(mk, "role") == 0 && p < end && *p == '"') {
                            (void)dory2_json_parse_string(&p, end, role, sizeof(role), NULL);
                        } else if ((strcmp(mk, "content") == 0 || strcmp(mk, "output") == 0) && !content) {
                            content = parse_msg_content_alloc(&p, end, &clen);
                        } else if (strcmp(mk, "tool_calls") == 0) {
                            saw_tool_calls = true;
                            if (!dory2_json_skip_value(&p, end)) break;
                        } else if (!dory2_json_skip_value(&p, end)) {
                            break;
                        }
                        p = dory2_json_skip_ws(p, end);
                        if (p < end && *p == ',') ++p;
                    }
                    if (strcmp(role, "assistant") == 0) assistant_turns++;
                    if (strcmp(role, "tool") == 0) tool_msgs++;
                    if (role[0]) {
                        memcpy(last_role, role, sizeof(last_role));
                    }
                    if (strcmp(role, "system") != 0 && strcmp(role, "developer") != 0) {
                        free(rec_text[0]);
                        rec_text[0] = rec_text[1];
                        rec_len[0]  = rec_len[1];
                        rec_text[1] = content;
                        rec_len[1]  = clen;
                    } else {
                        free(content);
                    }
                } else if (!dory2_json_skip_value(&p, end)) {
                    break;
                }
                p = dory2_json_skip_ws(p, end);
                if (p < end && *p == ',') ++p;
            }
        } else if (strcmp(k, "input") == 0 && p < end && *p == '"') {
            char *content = parse_msg_content_alloc(&p, end, &rec_len[1]);
            free(rec_text[1]);
            rec_text[1] = content;
            memcpy(last_role, "user", 5u);
        } else if (!dory2_json_skip_value(&p, end)) {
            break;
        }
        p = dory2_json_skip_ws(p, end);
        if (p < end && *p == ',') ++p;
    }

    size_t comb_len = rec_len[0] + rec_len[1] + 2u;
    char *comb = (char *)malloc(comb_len);
    size_t cl = 0u;
    if (comb) {
        if (rec_text[0] && rec_len[0] > 0u) {
            memcpy(comb + cl, rec_text[0], rec_len[0]);
            cl += rec_len[0];
            comb[cl++] = '\n';
        }
        if (rec_text[1] && rec_len[1] > 0u) {
            memcpy(comb + cl, rec_text[1], rec_len[1]);
            cl += rec_len[1];
        }
        comb[cl] = '\0';
    }

    bool has_tb = comb ? detect_traceback_text(comb, cl) : false;
    bool is_err = false;
    if (comb) {
        if (tool_msgs > 0u) {
            is_err = has_tb || detect_tool_error_keywords(comb, cl, true);
        } else if (strcmp(last_role, "user") == 0) {
            is_err = detect_tool_error_keywords(comb, cl, false);
        }
    }
    bool is_retry = (assistant_turns >= 1u && (is_err || has_tb)) ||
                    (comb && detect_retry_keywords(comb, cl));

    out->turn_idx = assistant_turns;
    out->has_traceback = has_tb;
    out->is_post_tool_error = is_err;
    out->is_retry_after_fail = is_retry;

    if (has_tools || tool_msgs > 0u || saw_tool_calls || assistant_turns >= 1u) {
        out->stratum = DORY2_STRATUM_MULTI_TURN_TERMINAL;
    } else if (rec_text[1] && detect_code_cues(rec_text[1], rec_len[1])) {
        out->stratum = DORY2_STRATUM_HARD_CODE;
    } else {
        out->stratum = DORY2_STRATUM_GENERAL;
    }

    free(comb);
    free(rec_text[0]);
    free(rec_text[1]);
}

bool dory2_router_parse_stratum(const char *s, dory2_router_stratum_t *out) {
    if (!s || !out) return false;
    if (strcmp(s, "general") == 0) { *out = DORY2_STRATUM_GENERAL; return true; }
    if (strcmp(s, "hard_code") == 0) { *out = DORY2_STRATUM_HARD_CODE; return true; }
    if (strcmp(s, "multi_turn_terminal") == 0) { *out = DORY2_STRATUM_MULTI_TURN_TERMINAL; return true; }
    return false;
}

const char *dory2_router_stratum_str(dory2_router_stratum_t s) {
    switch (s) {
        case DORY2_STRATUM_GENERAL:             return "general";
        case DORY2_STRATUM_HARD_CODE:           return "hard_code";
        case DORY2_STRATUM_MULTI_TURN_TERMINAL: return "multi_turn_terminal";
        default:                                return "general";
    }
}

bool dory2_router_detect_compaction_text(const char *text, size_t len) {
    if (!text || len == 0u) return false;
    static const char *const k_markers[] = {
        "<compaction_brief>",
        "[compaction_brief]",
        "compaction brief",
        "eocc_compaction",
        "eocc_brief",
        "sssm_compaction",
        "compact the conversation",
        "conversation compaction"
    };
    for (size_t i = 0u; i < sizeof(k_markers) / sizeof(k_markers[0]); ++i) {
        if (contains_ci(text, len, k_markers[i])) return true;
    }
    return false;
}

const char *dory2_router_pin_reason_str(dory2_router_pin_reason_t reason) {
    switch (reason) {
        case DORY2_PIN_NONE:                       return "none";
        case DORY2_PIN_LONG_CONTEXT_32K:           return "hard_pin_long_context_32k_k4";
        case DORY2_PIN_COMPACTION_TURN:            return "hard_pin_compaction_k4";
        case DORY2_PIN_EXPLICIT_LOOPS:             return "explicit_loops";
        case DORY2_PIN_SAFETY_FLOOR_TOOL_ERROR_K2: return "safety_floor_tool_error_or_retry_k2";
        default:                                   return "unknown";
    }
}
