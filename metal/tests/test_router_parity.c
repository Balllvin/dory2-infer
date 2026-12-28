/*
 * Pure-C11 unit, numerical parity, hard-pin, composite-dispatch, malformed-file,
 * and microsecond latency benchmark test for ContextEMADory2Router (.d2rt).
 * Zero GPU touch, zero external runtime dependencies!
 *
 * Runs a full self-contained synthetic 3072-dim router parity suite out of the box
 * for both D2RT v1 (ContextEMADory2Router) and D2RT v3 (CORN Multi-Scale).
 * If DORY2_MODEL_DIR contains exported router_v2_*.d2rt / router_v3_corn_*.d2rt and
 * matching parity fixtures, also validates parity against those real checkpoints.
 */
#define _DARWIN_C_SOURCE 1

#include "dory2_router.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

typedef struct d2rf3_header {
    char     magic[4];
    uint32_t version;
    uint32_t d_model;
    uint32_t rank;
    uint32_t bottleneck_dim;
    uint32_t meta_dim;
    uint32_t n_cases;
} d2rf3_header_t;

typedef struct d2rf3_case_hdr {
    char     name[32];
    uint32_t seq_len;
    uint32_t prompt_len;
    uint32_t turn_start_idx;
    uint32_t turn_idx;
    uint32_t stratum;
    uint32_t is_post_tool_error;
    uint32_t is_retry_after_fail;
    uint32_t has_traceback;
    uint32_t is_compaction_turn;
    uint32_t expected_k;
    float    logit_0;
    float    logit_1;
    float    raw_p1;
    float    raw_p2;
    float    cal_p1;
    float    cal_p2;
    float    cal_p4;
    float    cal_exp_k;
} d2rf3_case_hdr_t;

_Static_assert(sizeof(d2rf3_case_hdr_t) == 104u, "d2rf3_case_hdr_t must be 104 bytes");

typedef struct d2rf_header {
    char     magic[4];
    uint32_t version;
    uint32_t d_model;
    uint32_t n_classes;
    uint32_t n_cases;
} d2rf_header_t;

typedef struct d2rf_case_hdr {
    char     name[32];
    uint32_t seq_len;
    float    s_prompt;
    float    tail_exp_k;
    float    seq_ema_k;
    float    mean_exp_k;
} d2rf_case_hdr_t;

static bool file_exists(const char *path) {
    struct stat sb;
    return stat(path, &sb) == 0 && S_ISREG(sb.st_mode);
}

static size_t file_size_bytes(const char *path) {
    struct stat sb;
    CHECK(stat(path, &sb) == 0);
    return (size_t)sb.st_size;
}

static uint32_t test_crc32c(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0x82F63B78u) : (crc >> 1);
        }
    }
    return ~crc;
}

static uint16_t f32_to_f16_bits(float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_m = (mant + (1u << (shift - 1u))) >> shift;
        return (uint16_t)(sign | half_m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t half_m = (mant + 0x1000u) >> 13;
    if (half_m == 0x400u) {
        half_m = 0u;
        exp += 1;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (half_m & 0x3FFu));
}

typedef struct synth_router_weights {
    uint32_t D;
    uint32_t R;
    uint32_t C;
    uint32_t allowed[4];
    float    ema_alpha;
    float   *norm_w;     /* [D] */
    float   *down_w;     /* [R, 3*D] */
    float   *down_b;     /* [R] */
    float   *bn_w;       /* [R] */
    float   *bn_b;       /* [R] */
    float   *gate_w;     /* [R, R] */
    float   *gate_b;     /* [R] */
    float   *out_w;      /* [C, R] */
    float   *skip_w;     /* [C, 3*D] */
    float   *skip_b;     /* [C] */
    float   *load_bias;  /* [C] */
} synth_router_weights_t;

static float prng_f32(uint64_t *state) {
    *state = (*state * UINT64_C(6364136223846793005)) + UINT64_C(1442695040888963407);
    int32_t s = (int32_t)((*state >> 33) & 0xFFFFu) - 32768;
    return (float)s / 32768.0f;
}

static void synth_weights_init(synth_router_weights_t *w, uint32_t D, uint32_t R, uint32_t C,
                               const uint32_t allowed[4], uint64_t seed) {
    memset(w, 0, sizeof(*w));
    w->D = D; w->R = R; w->C = C;
    for (uint32_t i = 0u; i < 4u; ++i) w->allowed[i] = allowed[i];
    w->ema_alpha = 0.15f;
    uint64_t st = seed;

    w->norm_w    = (float *)malloc((size_t)D * sizeof(float));
    w->down_w    = (float *)malloc((size_t)R * 3u * D * sizeof(float));
    w->down_b    = (float *)malloc((size_t)R * sizeof(float));
    w->bn_w      = (float *)malloc((size_t)R * sizeof(float));
    w->bn_b      = (float *)malloc((size_t)R * sizeof(float));
    w->gate_w    = (float *)malloc((size_t)R * R * sizeof(float));
    w->gate_b    = (float *)malloc((size_t)R * sizeof(float));
    w->out_w     = (float *)malloc((size_t)C * R * sizeof(float));
    w->skip_w    = (float *)malloc((size_t)C * 3u * D * sizeof(float));
    w->skip_b    = (float *)malloc((size_t)C * sizeof(float));
    w->load_bias = (float *)calloc((size_t)C, sizeof(float));
    CHECK(w->norm_w && w->down_w && w->down_b && w->bn_w && w->bn_b &&
          w->gate_w && w->gate_b && w->out_w && w->skip_w && w->skip_b && w->load_bias);

    for (uint32_t i = 0u; i < D; ++i) w->norm_w[i] = 1.0f + 0.15f * prng_f32(&st);
    for (size_t i = 0u; i < (size_t)R * 3u * D; ++i) w->down_w[i] = 0.02f * prng_f32(&st);
    for (uint32_t i = 0u; i < R; ++i) {
        w->down_b[i] = 0.02f * prng_f32(&st);
        w->bn_w[i]   = 1.0f + 0.10f * prng_f32(&st);
        w->bn_b[i]   = 0.05f * prng_f32(&st);
        w->gate_b[i] = 0.05f * prng_f32(&st);
    }
    for (size_t i = 0u; i < (size_t)R * R; ++i) w->gate_w[i] = 0.10f * prng_f32(&st);
    for (size_t i = 0u; i < (size_t)C * R; ++i) w->out_w[i] = 0.15f * prng_f32(&st);
    for (size_t i = 0u; i < (size_t)C * 3u * D; ++i) w->skip_w[i] = 0.015f * prng_f32(&st);
    for (uint32_t i = 0u; i < C; ++i) w->skip_b[i] = 0.30f * prng_f32(&st);
}

static void synth_weights_free(synth_router_weights_t *w) {
    free(w->norm_w); free(w->down_w); free(w->down_b);
    free(w->bn_w); free(w->bn_b); free(w->gate_w); free(w->gate_b);
    free(w->out_w); free(w->skip_w); free(w->skip_b); free(w->load_bias);
    memset(w, 0, sizeof(*w));
}

static void append_f16(uint8_t **buf, size_t *len, size_t *cap, const float *src, size_t n) {
    size_t need = *len + n * sizeof(uint16_t);
    if (need > *cap) {
        *cap = need * 2u;
        *buf = (uint8_t *)realloc(*buf, *cap);
        CHECK(*buf != NULL);
    }
    uint16_t *dst = (uint16_t *)(*buf + *len);
    for (size_t i = 0u; i < n; ++i) dst[i] = f32_to_f16_bits(src[i]);
    *len = need;
}

static void append_q8_rowwise(uint8_t **buf, size_t *len, size_t *cap,
                              const float *src, uint32_t rows, uint32_t cols) {
    size_t q_bytes = (size_t)rows * cols;
    size_t s_bytes = (size_t)rows * sizeof(float);
    size_t need = *len + q_bytes + s_bytes;
    if (need > *cap) {
        *cap = need * 2u;
        *buf = (uint8_t *)realloc(*buf, *cap);
        CHECK(*buf != NULL);
    }
    int8_t *qdst = (int8_t *)(*buf + *len);
    float  *sdst = (float *)(*buf + *len + q_bytes);
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *row = src + (size_t)r * cols;
        float amax = 0.0f;
        for (uint32_t c = 0u; c < cols; ++c) {
            float a = fabsf(row[c]);
            if (a > amax) amax = a;
        }
        float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        sdst[r] = scale;
        float inv = 1.0f / scale;
        for (uint32_t c = 0u; c < cols; ++c) {
            float qf = roundf(row[c] * inv);
            if (qf > 127.0f) qf = 127.0f;
            if (qf < -127.0f) qf = -127.0f;
            qdst[(size_t)r * cols + c] = (int8_t)qf;
        }
    }
    *len = need;
}

static void write_synth_d2rt(const synth_router_weights_t *w, uint32_t dtype, const char *path) {
    uint8_t *payload = NULL;
    size_t plen = 0u, pcap = 0u;
    const uint32_t D = w->D, R = w->R, C = w->C;

    append_f16(&payload, &plen, &pcap, w->norm_w, D);
    if (dtype == DORY2_ROUTER_DTYPE_Q8) {
        append_q8_rowwise(&payload, &plen, &pcap, w->down_w, R, 3u * D);
    } else {
        append_f16(&payload, &plen, &pcap, w->down_w, (size_t)R * 3u * D);
    }
    append_f16(&payload, &plen, &pcap, w->down_b, R);
    append_f16(&payload, &plen, &pcap, w->bn_w, R);
    append_f16(&payload, &plen, &pcap, w->bn_b, R);
    append_f16(&payload, &plen, &pcap, w->gate_w, (size_t)R * R);
    append_f16(&payload, &plen, &pcap, w->gate_b, R);
    append_f16(&payload, &plen, &pcap, w->out_w, (size_t)C * R);
    if (dtype == DORY2_ROUTER_DTYPE_Q8) {
        append_q8_rowwise(&payload, &plen, &pcap, w->skip_w, C, 3u * D);
    } else {
        append_f16(&payload, &plen, &pcap, w->skip_w, (size_t)C * 3u * D);
    }
    append_f16(&payload, &plen, &pcap, w->skip_b, C);
    append_f16(&payload, &plen, &pcap, w->load_bias, C);

    dory2_d2rt_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, DORY2_ROUTER_MAGIC, 4u);
    hdr.version = DORY2_ROUTER_VERSION;
    hdr.d_model = D;
    hdr.bottleneck_dim = R;
    hdr.n_classes = C;
    hdr.dtype = dtype;
    hdr.ema_alpha = w->ema_alpha;
    hdr.rms_norm_eps = 1e-5f;
    hdr.layer_norm_eps = 1e-5f;
    hdr.tau_12 = DORY2_ROUTER_DEFAULT_TAU_12;
    hdr.tau_24 = DORY2_ROUTER_DEFAULT_TAU_24;
    hdr.tail_window = DORY2_ROUTER_DEFAULT_TAIL_WINDOW;
    hdr.tail_weight = DORY2_ROUTER_DEFAULT_TAIL_WEIGHT;
    hdr.hard_pin_ctx_tokens = DORY2_ROUTER_DEFAULT_HARD_PIN_CTX;
    for (uint32_t i = 0u; i < 4u; ++i) hdr.allowed_depths[i] = w->allowed[i];
    hdr.flags = 0u;
    hdr.crc32c = test_crc32c(payload, plen);

    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL);
    CHECK(fwrite(&hdr, sizeof(hdr), 1u, fp) == 1u);
    CHECK(fwrite(payload, 1u, plen, fp) == plen);
    fclose(fp);
    free(payload);
}

static void ref_score_fp32(const synth_router_weights_t *w, const float *h_in, uint32_t P,
                           float *out_logits, float *out_exp_k,
                           float *out_s_prompt, float *out_tail_k,
                           float *out_seq_ema_k, float *out_mean_k) {
    const uint32_t D = w->D, R = w->R, C = w->C;
    const float alpha = w->ema_alpha;
    const float beta = 1.0f - alpha;

    float *h_norm = (float *)malloc((size_t)D * sizeof(float));
    float *h_ema  = (float *)malloc((size_t)D * sizeof(float));
    float *feat   = (float *)malloc((size_t)3u * D * sizeof(float));
    float *down   = (float *)malloc((size_t)R * sizeof(float));
    float *z      = (float *)malloc((size_t)R * sizeof(float));
    float *h_bot  = (float *)malloc((size_t)R * sizeof(float));
    CHECK(h_norm && h_ema && feat && down && z && h_bot);

    double sum_k = 0.0;
    float seq_ema = 0.0f;

    for (uint32_t t = 0u; t < P; ++t) {
        const float *x = h_in + (size_t)t * D;
        double ss = 0.0;
        for (uint32_t d = 0u; d < D; ++d) ss += (double)x[d] * (double)x[d];
        float inv_rms = 1.0f / sqrtf((float)(ss / (double)D) + 1e-5f);
        for (uint32_t d = 0u; d < D; ++d) {
            h_norm[d] = x[d] * inv_rms * w->norm_w[d];
            h_ema[d]  = (t == 0u) ? h_norm[d] : (beta * h_ema[d] + alpha * h_norm[d]);
            feat[d]          = h_norm[d];
            feat[D + d]      = h_ema[d];
            feat[2u * D + d] = h_norm[d] - h_ema[d];
        }
        for (uint32_t r = 0u; r < R; ++r) {
            const float *wr = w->down_w + (size_t)r * 3u * D;
            double acc = (double)w->down_b[r];
            for (uint32_t j = 0u; j < 3u * D; ++j) acc += (double)wr[j] * (double)feat[j];
            down[r] = (float)acc;
        }
        double mean = 0.0;
        for (uint32_t r = 0u; r < R; ++r) mean += (double)down[r];
        mean /= (double)R;
        double var = 0.0;
        for (uint32_t r = 0u; r < R; ++r) {
            double dv = (double)down[r] - mean;
            var += dv * dv;
        }
        float inv_std = 1.0f / sqrtf((float)(var / (double)R) + 1e-5f);
        for (uint32_t r = 0u; r < R; ++r) {
            z[r] = ((down[r] - (float)mean) * inv_std) * w->bn_w[r] + w->bn_b[r];
        }
        for (uint32_t r = 0u; r < R; ++r) {
            const float *gr = w->gate_w + (size_t)r * R;
            double g = (double)w->gate_b[r];
            for (uint32_t j = 0u; j < R; ++j) g += (double)gr[j] * (double)z[j];
            float silu_z = z[r] / (1.0f + expf(-z[r]));
            float sig_g  = 1.0f / (1.0f + expf(-(float)g));
            h_bot[r] = silu_z * sig_g;
        }
        float max_l = -1e30f;
        float logits[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t c = 0u; c < C; ++c) {
            const float *sw = w->skip_w + (size_t)c * 3u * D;
            const float *ow = w->out_w + (size_t)c * R;
            double acc = (double)w->skip_b[c];
            for (uint32_t j = 0u; j < 3u * D; ++j) acc += (double)sw[j] * (double)feat[j];
            for (uint32_t r = 0u; r < R; ++r) acc += (double)ow[r] * (double)h_bot[r];
            logits[c] = (float)acc;
            out_logits[(size_t)t * C + c] = logits[c];
            if (logits[c] > max_l) max_l = logits[c];
        }
        float denom = 0.0f;
        float probs[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t c = 0u; c < C; ++c) {
            probs[c] = expf(logits[c] - max_l);
            denom += probs[c];
        }
        float ek = 0.0f;
        for (uint32_t c = 0u; c < C; ++c) ek += (probs[c] / denom) * (float)w->allowed[c];
        out_exp_k[t] = ek;
        sum_k += (double)ek;
        seq_ema = (t == 0u) ? ek : (beta * seq_ema + alpha * ek);
    }

    uint32_t tail_n = (P < DORY2_ROUTER_DEFAULT_TAIL_WINDOW) ? P : DORY2_ROUTER_DEFAULT_TAIL_WINDOW;
    float tail_k = 0.0f;
    if (tail_n == 1u) {
        tail_k = out_exp_k[P - 1u];
    } else {
        double wsum = 0.0, vsum = 0.0;
        for (uint32_t i = 0u; i < tail_n; ++i) {
            double wt = 0.5 + ((double)i / (double)(tail_n - 1u));
            wsum += wt;
            vsum += wt * (double)out_exp_k[P - tail_n + i];
        }
        tail_k = (float)(vsum / wsum);
    }
    *out_tail_k = tail_k;
    *out_seq_ema_k = seq_ema;
    *out_mean_k = (float)(sum_k / (double)P);
    *out_s_prompt = DORY2_ROUTER_DEFAULT_TAIL_WEIGHT * tail_k +
                    (1.0f - DORY2_ROUTER_DEFAULT_TAIL_WEIGHT) * seq_ema;

    free(h_norm); free(h_ema); free(feat); free(down); free(z); free(h_bot);
}

static void write_synth_d2rf(const synth_router_weights_t *w, const char *path, uint64_t seed) {
    const uint32_t lens[4] = { 1u, 17u, 64u, 256u };
    const char *names[4]   = { "synth_len1", "synth_len17", "synth_len64", "synth_len256" };

    d2rf_header_t fh;
    memcpy(fh.magic, "D2RF", 4u);
    fh.version   = 1u;
    fh.d_model   = w->D;
    fh.n_classes = w->C;
    fh.n_cases   = 4u;

    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL);
    CHECK(fwrite(&fh, sizeof(fh), 1u, fp) == 1u);

    uint64_t st = seed;
    for (uint32_t ci = 0u; ci < 4u; ++ci) {
        uint32_t P = lens[ci];
        float *h_in   = (float *)malloc((size_t)P * w->D * sizeof(float));
        float *logits = (float *)malloc((size_t)P * w->C * sizeof(float));
        float *exp_k  = (float *)malloc((size_t)P * sizeof(float));
        CHECK(h_in && logits && exp_k);
        for (size_t i = 0u; i < (size_t)P * w->D; ++i) h_in[i] = 0.9f * prng_f32(&st);

        d2rf_case_hdr_t ch;
        memset(&ch, 0, sizeof(ch));
        snprintf(ch.name, sizeof(ch.name), "%s", names[ci]);
        ch.seq_len = P;
        ref_score_fp32(w, h_in, P, logits, exp_k,
                       &ch.s_prompt, &ch.tail_exp_k, &ch.seq_ema_k, &ch.mean_exp_k);

        CHECK(fwrite(&ch, sizeof(ch), 1u, fp) == 1u);
        CHECK(fwrite(h_in, sizeof(float), (size_t)P * w->D, fp) == (size_t)P * w->D);
        CHECK(fwrite(logits, sizeof(float), (size_t)P * w->C, fp) == (size_t)P * w->C);
        CHECK(fwrite(exp_k, sizeof(float), (size_t)P, fp) == (size_t)P);

        free(h_in); free(logits); free(exp_k);
    }
    fclose(fp);
}

static void check_fixture_parity(const char *d2rt_path, const char *d2rf_path,
                                 const char *label, float max_sprompt_tol, float max_logit_tol) {
    dory2_router_t *r = NULL;
    CHECK(dory2_router_open(&r, d2rt_path) == DORY2_OK);
    CHECK(r != NULL);
    const dory2_d2rt_header_t *rh = dory2_router_header(r);
    CHECK(rh != NULL);

    FILE *fp = fopen(d2rf_path, "rb");
    CHECK(fp != NULL);
    d2rf_header_t fh;
    CHECK(fread(&fh, sizeof(fh), 1u, fp) == 1u);
    CHECK(memcmp(fh.magic, "D2RF", 4u) == 0);
    CHECK(fh.version == 1u);
    CHECK(fh.d_model == rh->d_model);
    CHECK(fh.n_classes == rh->n_classes);

    float worst_s_err = 0.0f;
    float worst_fast_s_err = 0.0f;
    float worst_k_err = 0.0f;
    float worst_l_err = 0.0f;
    float worst_chunk_err = 0.0f;

    for (uint32_t ci = 0u; ci < fh.n_cases; ++ci) {
        d2rf_case_hdr_t ch;
        CHECK(fread(&ch, sizeof(ch), 1u, fp) == 1u);
        uint32_t P = ch.seq_len;
        uint32_t D = fh.d_model;
        uint32_t C = fh.n_classes;

        float *h_in = (float *)malloc((size_t)P * D * sizeof(float));
        float *ref_logits = (float *)malloc((size_t)P * C * sizeof(float));
        float *ref_exp_k = (float *)malloc((size_t)P * sizeof(float));
        float *got_logits = (float *)malloc((size_t)P * C * sizeof(float));
        float *got_exp_k = (float *)malloc((size_t)P * sizeof(float));
        CHECK(h_in && ref_logits && ref_exp_k && got_logits && got_exp_k);

        CHECK(fread(h_in, sizeof(float), (size_t)P * D, fp) == (size_t)P * D);
        CHECK(fread(ref_logits, sizeof(float), (size_t)P * C, fp) == (size_t)P * C);
        CHECK(fread(ref_exp_k, sizeof(float), (size_t)P, fp) == (size_t)P);

        /* 1. Full per-token parity check */
        dory2_router_score_out_t full_out;
        CHECK(dory2_router_score(r, h_in, P, &full_out, got_exp_k, got_logits) == DORY2_OK);
        float s_err = fabsf(full_out.s_prompt - ch.s_prompt);
        if (s_err > worst_s_err) worst_s_err = s_err;
        for (uint32_t i = 0u; i < P; ++i) {
            float ke = fabsf(got_exp_k[i] - ref_exp_k[i]);
            if (ke > worst_k_err) worst_k_err = ke;
        }
        for (uint32_t i = 0u; i < P * C; ++i) {
            float le = fabsf(got_logits[i] - ref_logits[i]);
            if (le > worst_l_err) worst_l_err = le;
        }

        /* 2. O(1) exact exponential-tail fast path (no per-token dumps) */
        dory2_router_score_out_t fast_out;
        CHECK(dory2_router_score(r, h_in, P, &fast_out, NULL, NULL) == DORY2_OK);
        float fs_err = fabsf(fast_out.s_prompt - ch.s_prompt);
        if (fs_err > worst_fast_s_err) worst_fast_s_err = fs_err;

        /* 3. Multi-chunk streaming equivalence (odd chunk sizes 7, 13, 29, 53) */
        dory2_router_stream_t st;
        dory2_router_stream_init(&st, r);
        uint32_t pos = 0u;
        const uint32_t steps[4] = { 7u, 13u, 29u, 53u };
        uint32_t si = 0u;
        while (pos < P) {
            uint32_t step = steps[si++ & 3u];
            if (step > P - pos) step = P - pos;
            CHECK(dory2_router_stream_feed(r, &st, h_in + (size_t)pos * D, step, NULL, NULL) == DORY2_OK);
            pos += step;
        }
        dory2_router_score_out_t stream_out;
        CHECK(dory2_router_stream_finish(r, &st, &stream_out) == DORY2_OK);
        float ce = fabsf(stream_out.s_prompt - full_out.s_prompt);
        if (ce > worst_chunk_err) worst_chunk_err = ce;

        printf("  [%s] case=%-30s P=%3u ref_s=%.6f c_full=%.6f c_fast=%.6f err=%.2e\n",
               label, ch.name, P, (double)ch.s_prompt, (double)full_out.s_prompt,
               (double)fast_out.s_prompt, (double)fs_err);

        CHECK(s_err < max_sprompt_tol);
        CHECK(fs_err < max_sprompt_tol);
        CHECK(ce < 1e-5f);

        free(h_in);
        free(ref_logits);
        free(ref_exp_k);
        free(got_logits);
        free(got_exp_k);
    }
    fclose(fp);

    CHECK(worst_l_err < max_logit_tol);
    printf("PASS [%s]: max_s_err=%.2e max_fast_s_err=%.2e max_exp_k_err=%.2e max_logit_err=%.2e max_stream_diff=%.2e\n",
           label, (double)worst_s_err, (double)worst_fast_s_err, (double)worst_k_err,
           (double)worst_l_err, (double)worst_chunk_err);

    dory2_router_close(r);
}

static void test_malformed_files(const char *valid_path) {
    dory2_router_t *r = NULL;
    CHECK(dory2_router_open(&r, "/tmp/does_not_exist_dory2_router.d2rt") == DORY2_ERR_IO);
    CHECK(r == NULL);

    FILE *fp = fopen(valid_path, "rb");
    CHECK(fp != NULL);
    size_t fsz = file_size_bytes(valid_path);
    uint8_t *buf = (uint8_t *)malloc(fsz + 8u);
    CHECK(buf != NULL);
    CHECK(fread(buf, 1u, fsz, fp) == fsz);
    fclose(fp);

    const char *tmp = "/tmp/dory2_bad_router_test.d2rt";

    /* 1. Truncated header (< 80 bytes) */
    fp = fopen(tmp, "wb"); CHECK(fp != NULL);
    CHECK(fwrite(buf, 1u, 32u, fp) == 32u);
    fclose(fp);
    CHECK(dory2_router_open(&r, tmp) == DORY2_ERR_FORMAT);

    /* 2. Bad magic */
    buf[0] = 'X';
    fp = fopen(tmp, "wb"); CHECK(fp != NULL);
    CHECK(fwrite(buf, 1u, fsz, fp) == fsz);
    fclose(fp);
    CHECK(dory2_router_open(&r, tmp) == DORY2_ERR_FORMAT);
    buf[0] = 'D';

    /* 3. Bad version */
    uint32_t bad_ver = 99u;
    memcpy(buf + 4u, &bad_ver, 4u);
    fp = fopen(tmp, "wb"); CHECK(fp != NULL);
    CHECK(fwrite(buf, 1u, fsz, fp) == fsz);
    fclose(fp);
    CHECK(dory2_router_open(&r, tmp) == DORY2_ERR_FORMAT);
    uint32_t good_ver = 1u;
    memcpy(buf + 4u, &good_ver, 4u);

    /* 4. Extra trailing byte (size mismatch) */
    buf[fsz] = 0xAAu;
    fp = fopen(tmp, "wb"); CHECK(fp != NULL);
    CHECK(fwrite(buf, 1u, fsz + 1u, fp) == fsz + 1u);
    fclose(fp);
    CHECK(dory2_router_open(&r, tmp) == DORY2_ERR_FORMAT);

    /* 5. Flipped payload byte -> CRC32C checksum rejection */
    buf[128u] ^= 0xFFu;
    fp = fopen(tmp, "wb"); CHECK(fp != NULL);
    CHECK(fwrite(buf, 1u, fsz, fp) == fsz);
    fclose(fp);
    CHECK(dory2_router_open(&r, tmp) == DORY2_ERR_CHECKSUM);

    unlink(tmp);
    free(buf);
    printf("PASS: malformed .d2rt rejection (missing, truncated, bad magic, bad version, bad size, bad CRC32C)\n");
}

static void test_pins_and_composite_dispatch(const char *r3_path, const char *rf2_path) {
    dory2_router_t *r3 = NULL, *rf2 = NULL;
    CHECK(dory2_router_open(&r3, r3_path) == DORY2_OK);
    CHECK(dory2_router_open(&rf2, rf2_path) == DORY2_OK);

    dory2_router_decision_t dec;
    float t12 = dory2_router_tau_12(r3), t24 = dory2_router_tau_24(r3);
    dory2_router_score_out_t low_s;  memset(&low_s, 0, sizeof(low_s));  low_s.s_prompt = t12 - 0.5f;
    dory2_router_score_out_t mid_s;  memset(&mid_s, 0, sizeof(mid_s));  mid_s.s_prompt = 0.5f * (t12 + t24);
    dory2_router_score_out_t high_s; memset(&high_s, 0, sizeof(high_s)); high_s.s_prompt = t24 + 0.5f;
    dory2_router_score_out_t f2_low; memset(&f2_low, 0, sizeof(f2_low)); f2_low.s_prompt = 1.15f;
    dory2_router_score_out_t ov_mid; memset(&ov_mid, 0, sizeof(ov_mid)); ov_mid.s_prompt = 2.15f;

    /* 1. Hard Pin: prompt_len >= 32768 -> ALWAYS K=4 + loop_draft gamma=4 */
    CHECK(dory2_router_decide(r3, NULL, 32768u, false, true, true, 4u, &dec) == DORY2_OK);
    CHECK(dec.k_turn == 4u && dec.pin_reason == DORY2_PIN_LONG_CONTEXT_32K);
    CHECK(dec.use_loop_draft == true && dec.draft_loops == 1u && dec.spec_gamma == 4u);

    CHECK(dory2_router_decide(r3, &low_s, 65536u, false, true, true, 4u, &dec) == DORY2_OK);
    CHECK(dec.k_turn == 4u && dec.pin_reason == DORY2_PIN_LONG_CONTEXT_32K);

    /* 2. Hard Pin: is_compaction_turn = true -> ALWAYS K=4 */
    CHECK(dory2_router_decide(r3, NULL, 16u, true, true, true, 4u, &dec) == DORY2_OK);
    CHECK(dec.k_turn == 4u && dec.pin_reason == DORY2_PIN_COMPACTION_TURN);
    CHECK(dec.use_loop_draft == true && dec.draft_loops == 1u && dec.spec_gamma == 4u);

    /* 3. Compaction prompt text markers */
    CHECK(dory2_router_detect_compaction_text("Please emit <compaction_brief> now", 34u) == true);
    CHECK(dory2_router_detect_compaction_text("Run EOCC_COMPACTION summary", 27u) == true);
    CHECK(dory2_router_detect_compaction_text("Write a Compaction Brief of state", 33u) == true);
    CHECK(dory2_router_detect_compaction_text("Fix the off-by-one bug in parser.c", 34u) == false);

    /* 4. Composite Turn-Level Dispatch Policy on 3-way router */
    CHECK(dory2_router_decide(r3, &low_s, 128u, false, true, true, 4u, &dec) == DORY2_OK);
    CHECK(dec.k_turn == 1u && dec.pin_reason == DORY2_PIN_NONE);
    CHECK(dec.use_loop_draft == false && dec.draft_loops == 0u && dec.spec_gamma == 0u);

    CHECK(dory2_router_decide(r3, &mid_s, 128u, false, true, true, 4u, &dec) == DORY2_OK);
    CHECK(dec.k_turn == 2u && dec.use_loop_draft == false && dec.draft_loops == 0u);

    CHECK(dory2_router_decide(r3, &mid_s, 128u, false, false, true, 4u, &dec) == DORY2_OK);
    CHECK(dec.k_turn == 4u && dec.use_loop_draft == true && dec.draft_loops == 1u && dec.spec_gamma == 4u);

    CHECK(dory2_router_decide(r3, &high_s, 128u, false, true, true, 4u, &dec) == DORY2_OK);
    CHECK(dec.k_turn == 4u && dec.use_loop_draft == true && dec.draft_loops == 1u && dec.spec_gamma == 4u);

    /* 5. Floor2 router NEVER drops to K=1 even with low score */
    CHECK(dory2_router_decide(rf2, &f2_low, 128u, false, true, true, 4u, &dec) == DORY2_OK);
    CHECK(dec.k_turn == 2u);

    /* 6. Threshold override validation */
    CHECK(dory2_router_set_thresholds(r3, 2.5f, 2.5f) == DORY2_ERR_INVALID_ARG);
    CHECK(dory2_router_set_thresholds(r3, 3.0f, 2.0f) == DORY2_ERR_INVALID_ARG);
    CHECK(dory2_router_set_thresholds(r3, 1.5f, 2.2f) == DORY2_OK);
    CHECK(dory2_router_decide(r3, &ov_mid, 128u, false, true, true, 4u, &dec) == DORY2_OK);
    CHECK(dec.k_turn == 2u);
    CHECK(dory2_router_set_thresholds(r3, 1.5f, 2.0f) == DORY2_OK);
    CHECK(dory2_router_decide(r3, &ov_mid, 128u, false, true, true, 4u, &dec) == DORY2_OK);
    CHECK(dec.k_turn == 4u);

    dory2_router_close(r3);
    dory2_router_close(rf2);
    printf("PASS: hard K=4 pins (32K+, compaction), compaction markers, composite dispatch policy, floor2 guard, thresholds\n");
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static void bench_router_latency(const char *r3_path) {
    dory2_router_t *r = NULL;
    CHECK(dory2_router_open(&r, r3_path) == DORY2_OK);
    const uint32_t D = dory2_router_header(r)->d_model;
    const uint32_t max_p = 4096u;
    float *h = (float *)malloc((size_t)max_p * D * sizeof(float));
    CHECK(h != NULL);
    for (size_t i = 0u; i < (size_t)max_p * D; ++i) {
        h[i] = (float)((int)(i * 2654435761u >> 24) - 128) * 0.01f;
    }

    const uint32_t lens[3] = { 64u, 512u, 4096u };
    const int n_warm = 10;
    const int n_iters = 50;
    double samples[50];
    dory2_router_score_out_t out;

    for (int li = 0; li < 3; ++li) {
        uint32_t P = lens[li];
        for (int w = 0; w < n_warm; ++w) {
            CHECK(dory2_router_score(r, h, P, &out, NULL, NULL) == DORY2_OK);
        }
        for (int it = 0; it < n_iters; ++it) {
            uint64_t t0 = dory2_now_ns();
            CHECK(dory2_router_score(r, h, P, &out, NULL, NULL) == DORY2_OK);
            uint64_t t1 = dory2_now_ns();
            samples[it] = (double)(t1 - t0) * 1e-3; /* microseconds */
        }
        qsort(samples, (size_t)n_iters, sizeof(double), cmp_double);
        double p50_us = samples[n_iters / 2];
        double min_us = samples[0];
        printf("BENCH [router_v2_3way FP16] P=%4u: median=%.1f us (%.4f ms) min=%.1f us (s_prompt=%.4f)\n",
               P, p50_us, p50_us * 1e-3, min_us, (double)out.s_prompt);
        CHECK(p50_us < 1000.0);
    }

    /* O(1) instant hard-pin fast path at P=32768 (0 MACs!) */
    dory2_router_decision_t dec;
    uint64_t tp0 = dory2_now_ns();
    for (int it = 0; it < 10000; ++it) {
        CHECK(dory2_router_decide(r, NULL, 32768u, false, true, true, 4u, &dec) == DORY2_OK);
    }
    double pin_ns = (double)(dory2_now_ns() - tp0) / 10000.0;
    printf("BENCH [hard_pin P=32768 O(1)]: %.1f ns (0.000 ms, k_turn=%u)\n", pin_ns, dec.k_turn);
    CHECK(pin_ns < 1000.0);

    free(h);
    dory2_router_close(r);
    printf("PASS: router latency < 1000 us across P=64, P=512, P=4096 + O(1) hard pin\n");
}

/* ---------- Self-contained synthetic D2RT v3 (CORN Multi-Scale) test suite ---------- */

static float f16_bits_to_f32_test(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &u, sizeof(out));
    return out;
}

typedef struct synth_v3_weights {
    uint32_t D, R, B, M, F;
    dory2_d2rt_v3_header_t hdr;
    float *norm_w, *proj_w, *proj_b, *q_global, *q_turn;
    float *feat_norm_w, *feat_norm_b;
    float *mlp_up_w, *mlp_up_b, *mlp_out_w;
    float *skip_w, *skip_b;
} synth_v3_weights_t;

static void synth_v3_init(synth_v3_weights_t *w, uint32_t D, uint32_t R, uint32_t B, uint32_t M, uint64_t seed) {
    memset(w, 0, sizeof(*w));
    w->D = D; w->R = R; w->B = B; w->M = M; w->F = 7u * R + M;
    memcpy(w->hdr.magic, "D2RT", 4u);
    w->hdr.version = DORY2_ROUTER_VERSION_V3;
    w->hdr.d_model = D;
    w->hdr.rank = R;
    w->hdr.bottleneck_dim = B;
    w->hdr.n_queries = 4u;
    w->hdr.meta_dim = M;
    w->hdr.hard_pin_ctx_tokens = 32768u;
    w->hdr.rms_norm_eps = 1e-5f;
    w->hdr.beta1_a = 1.05f; w->hdr.beta1_b = 0.98f; w->hdr.beta1_c = 0.04f;
    w->hdr.beta2_a = 0.95f; w->hdr.beta2_b = 1.02f; w->hdr.beta2_c = -0.03f;
    w->hdr.t1_hard_code  = 0.45f; w->hdr.t4_hard_code  = 0.35f;
    w->hdr.t1_multi_turn = 0.40f; w->hdr.t4_multi_turn = 0.30f;
    w->hdr.t1_general    = 0.55f; w->hdr.t4_general    = 0.45f;

    uint64_t st = seed;
    size_t F = w->F;
    w->norm_w      = (float *)malloc((size_t)D * sizeof(float));
    w->proj_w      = (float *)malloc((size_t)R * D * sizeof(float));
    w->proj_b      = (float *)malloc((size_t)R * sizeof(float));
    w->q_global    = (float *)malloc((size_t)2u * R * sizeof(float));
    w->q_turn      = (float *)malloc((size_t)2u * R * sizeof(float));
    w->feat_norm_w = (float *)malloc(F * sizeof(float));
    w->feat_norm_b = (float *)malloc(F * sizeof(float));
    w->mlp_up_w    = (float *)malloc((size_t)2u * B * F * sizeof(float));
    w->mlp_up_b    = (float *)malloc((size_t)2u * B * sizeof(float));
    w->mlp_out_w   = (float *)malloc((size_t)2u * B * sizeof(float));
    w->skip_w      = (float *)malloc((size_t)2u * F * sizeof(float));
    w->skip_b      = (float *)malloc(2u * sizeof(float));
    CHECK(w->norm_w && w->proj_w && w->proj_b && w->q_global && w->q_turn &&
          w->feat_norm_w && w->feat_norm_b && w->mlp_up_w && w->mlp_up_b &&
          w->mlp_out_w && w->skip_w && w->skip_b);

    for (size_t i = 0u; i < (size_t)D; ++i) w->norm_w[i] = 1.0f + 0.12f * prng_f32(&st);
    for (size_t i = 0u; i < (size_t)R * D; ++i) w->proj_w[i] = 0.02f * prng_f32(&st);
    for (size_t i = 0u; i < (size_t)R; ++i) w->proj_b[i] = 0.01f * prng_f32(&st);
    for (size_t i = 0u; i < (size_t)2u * R; ++i) {
        w->q_global[i] = 0.15f * prng_f32(&st);
        w->q_turn[i]   = 0.15f * prng_f32(&st);
    }
    for (size_t i = 0u; i < F; ++i) {
        w->feat_norm_w[i] = 1.0f + 0.1f * prng_f32(&st);
        w->feat_norm_b[i] = 0.02f * prng_f32(&st);
    }
    for (size_t i = 0u; i < (size_t)2u * B * F; ++i) w->mlp_up_w[i] = 0.04f * prng_f32(&st);
    for (size_t i = 0u; i < (size_t)2u * B; ++i) {
        w->mlp_up_b[i]  = 0.01f * prng_f32(&st);
        w->mlp_out_w[i] = 0.05f * prng_f32(&st);
    }
    for (size_t i = 0u; i < (size_t)2u * F; ++i) w->skip_w[i] = 0.03f * prng_f32(&st);
    w->skip_b[0] = -0.1f;
    w->skip_b[1] = -0.25f;
}

static void synth_v3_free(synth_v3_weights_t *w) {
    free(w->norm_w); free(w->proj_w); free(w->proj_b);
    free(w->q_global); free(w->q_turn);
    free(w->feat_norm_w); free(w->feat_norm_b);
    free(w->mlp_up_w); free(w->mlp_up_b); free(w->mlp_out_w);
    free(w->skip_w); free(w->skip_b);
}

static void append_v3_tensor(uint8_t **cur, uint32_t dtype, const float *src, size_t n) {
    if (dtype == DORY2_ROUTER_DTYPE_F32) {
        memcpy(*cur, src, n * sizeof(float));
        *cur += n * sizeof(float);
    } else {
        uint16_t *dst = (uint16_t *)(*cur);
        for (size_t i = 0u; i < n; ++i) dst[i] = f32_to_f16_bits(src[i]);
        *cur += n * sizeof(uint16_t);
    }
}

static void quantize_f16_inplace(float *buf, size_t n) {
    for (size_t i = 0u; i < n; ++i) buf[i] = f16_bits_to_f32_test(f32_to_f16_bits(buf[i]));
}

static void write_synth_d2rt_v3(const synth_v3_weights_t *w, uint32_t dtype, const char *path) {
    size_t elem_sz = (dtype == DORY2_ROUTER_DTYPE_F32) ? 4u : 2u;
    size_t D = w->D, R = w->R, B = w->B, F = w->F;
    size_t total_elems = D + R * D + R + 2u * R + 2u * R + F + F + 2u * B * F + 2u * B + 2u * B + 2u * F + 2u;
    size_t pay_bytes = total_elems * elem_sz;
    uint8_t *pay = (uint8_t *)malloc(pay_bytes);
    CHECK(pay != NULL);
    uint8_t *cur = pay;
    append_v3_tensor(&cur, dtype, w->norm_w, D);
    append_v3_tensor(&cur, dtype, w->proj_w, R * D);
    append_v3_tensor(&cur, dtype, w->proj_b, R);
    append_v3_tensor(&cur, dtype, w->q_global, 2u * R);
    append_v3_tensor(&cur, dtype, w->q_turn, 2u * R);
    append_v3_tensor(&cur, dtype, w->feat_norm_w, F);
    append_v3_tensor(&cur, dtype, w->feat_norm_b, F);
    append_v3_tensor(&cur, dtype, w->mlp_up_w, 2u * B * F);
    append_v3_tensor(&cur, dtype, w->mlp_up_b, 2u * B);
    append_v3_tensor(&cur, dtype, w->mlp_out_w, 2u * B);
    append_v3_tensor(&cur, dtype, w->skip_w, 2u * F);
    append_v3_tensor(&cur, dtype, w->skip_b, 2u);
    CHECK((size_t)(cur - pay) == pay_bytes);

    dory2_d2rt_v3_header_t hdr = w->hdr;
    hdr.dtype = dtype;
    hdr.crc32c = test_crc32c(pay, pay_bytes);

    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL);
    CHECK(fwrite(&hdr, sizeof(hdr), 1u, fp) == 1u);
    CHECK(fwrite(pay, 1u, pay_bytes, fp) == pay_bytes);
    fclose(fp);
    free(pay);
}

static double ref_beta_cal_d(double p_raw, float a, float b, float c) {
    double p = p_raw;
    if (p < 1e-6) p = 1e-6;
    if (p > 1.0 - 1e-6) p = 1.0 - 1e-6;
    double z = (double)a * log(p) - (double)b * log(1.0 - p) + (double)c;
    if (z < -40.0) z = -40.0;
    if (z > 40.0) z = 40.0;
    return 1.0 / (1.0 + exp(-z));
}

static void ref_v3_eval(const synth_v3_weights_t *w, const float *h_in, uint32_t P,
                        const d2rf3_case_hdr_t *ch, d2rf3_case_hdr_t *out) {
    uint32_t D = w->D, R = w->R, B = w->B, M = w->M, F = w->F;
    double *z = (double *)calloc((size_t)P * R, sizeof(double));
    double *pooled = (double *)calloc(F, sizeof(double));
    double *x_norm = (double *)calloc(F, sizeof(double));
    double *h_bot = (double *)calloc(B, sizeof(double));
    CHECK(z && pooled && x_norm && h_bot);

    for (uint32_t t = 0u; t < P; ++t) {
        const float *ht = h_in + (size_t)t * D;
        double ss = 0.0;
        for (uint32_t d = 0u; d < D; ++d) ss += (double)ht[d] * (double)ht[d];
        double ir = 1.0 / sqrt(ss / (double)D + (double)w->hdr.rms_norm_eps);
        for (uint32_t r = 0u; r < R; ++r) {
            const float *pr = w->proj_w + (size_t)r * D;
            double acc = 0.0;
            for (uint32_t d = 0u; d < D; ++d) acc += (double)ht[d] * (double)w->norm_w[d] * (double)pr[d];
            z[(size_t)t * R + r] = acc * ir + (double)w->proj_b[r];
        }
    }

    double scale = 1.0 / sqrt((double)R);
    uint32_t ts = (ch->turn_start_idx < P) ? ch->turn_start_idx : (P - 1u);
    for (int q = 0; q < 2; ++q) {
        const float *qv = w->q_global + (size_t)q * R;
        double m = -1e300, l = 0.0;
        for (uint32_t t = 0u; t < P; ++t) {
            double sc = 0.0;
            for (uint32_t r = 0u; r < R; ++r) sc += z[(size_t)t * R + r] * (double)qv[r];
            sc *= scale;
            if (sc > m) m = sc;
        }
        for (uint32_t t = 0u; t < P; ++t) {
            double sc = 0.0;
            for (uint32_t r = 0u; r < R; ++r) sc += z[(size_t)t * R + r] * (double)qv[r];
            double wt = exp(sc * scale - m);
            l += wt;
            for (uint32_t r = 0u; r < R; ++r) pooled[(size_t)q * R + r] += wt * z[(size_t)t * R + r];
        }
        for (uint32_t r = 0u; r < R; ++r) pooled[(size_t)q * R + r] /= l;
    }
    for (int q = 0; q < 2; ++q) {
        const float *qv = w->q_turn + (size_t)q * R;
        double m = -1e300, l = 0.0;
        for (uint32_t t = ts; t < P; ++t) {
            double sc = 0.0;
            for (uint32_t r = 0u; r < R; ++r) sc += z[(size_t)t * R + r] * (double)qv[r];
            sc *= scale;
            if (sc > m) m = sc;
        }
        for (uint32_t t = ts; t < P; ++t) {
            double sc = 0.0;
            for (uint32_t r = 0u; r < R; ++r) sc += z[(size_t)t * R + r] * (double)qv[r];
            double wt = exp(sc * scale - m);
            l += wt;
            for (uint32_t r = 0u; r < R; ++r) pooled[(size_t)(2 + q) * R + r] += wt * z[(size_t)t * R + r];
        }
        for (uint32_t r = 0u; r < R; ++r) pooled[(size_t)(2 + q) * R + r] /= l;
    }
    for (uint32_t r = 0u; r < R; ++r) pooled[4u * R + r] = z[(size_t)(P - 1u) * R + r];
    uint32_t l4_start = (P > 4u) ? (P - 4u) : 0u;
    uint32_t l4_cnt = P - l4_start;
    for (uint32_t r = 0u; r < R; ++r) {
        double s = 0.0;
        for (uint32_t t = l4_start; t < P; ++t) s += z[(size_t)t * R + r];
        pooled[5u * R + r] = s / (double)l4_cnt;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        double mu = 0.0;
        for (uint32_t t = 0u; t < P; ++t) mu += z[(size_t)t * R + r];
        mu /= (double)P;
        double var = 0.0;
        for (uint32_t t = 0u; t < P; ++t) {
            double d = z[(size_t)t * R + r] - mu;
            var += d * d;
        }
        var /= (double)P;
        if (var < 1e-8) var = 1e-8;
        pooled[6u * R + r] = sqrt(var);
    }
    if (M >= 6u) {
        double plen = (double)((ch->prompt_len > 0u) ? ch->prompt_len : P);
        double hpin = (double)w->hdr.hard_pin_ctx_tokens;
        pooled[7u * R + 0u] = ch->is_post_tool_error ? 1.0 : 0.0;
        pooled[7u * R + 1u] = ch->is_retry_after_fail ? 1.0 : 0.0;
        pooled[7u * R + 2u] = ch->has_traceback ? 1.0 : 0.0;
        pooled[7u * R + 3u] = fmin(1.0, log1p((double)ch->turn_idx) / log1p(16.0));
        pooled[7u * R + 4u] = fmin(1.0, log1p(plen) / log1p(32768.0));
        pooled[7u * R + 5u] = fmin(1.0, plen / hpin);
    }
    double mu = 0.0;
    for (uint32_t i = 0u; i < F; ++i) mu += pooled[i];
    mu /= (double)F;
    double var = 0.0;
    for (uint32_t i = 0u; i < F; ++i) { double d = pooled[i] - mu; var += d * d; }
    double inv_std = 1.0 / sqrt(var / (double)F + 1e-5);
    for (uint32_t i = 0u; i < F; ++i) {
        x_norm[i] = (pooled[i] - mu) * inv_std * (double)w->feat_norm_w[i] + (double)w->feat_norm_b[i];
    }
    for (uint32_t b = 0u; b < B; ++b) {
        double sv = (double)w->mlp_up_b[b];
        double sg = (double)w->mlp_up_b[B + b];
        for (uint32_t i = 0u; i < F; ++i) {
            sv += (double)w->mlp_up_w[(size_t)b * F + i] * x_norm[i];
            sg += (double)w->mlp_up_w[(size_t)(B + b) * F + i] * x_norm[i];
        }
        h_bot[b] = sv * (sg / (1.0 + exp(-sg)));
    }
    double logits[2];
    for (uint32_t c = 0u; c < 2u; ++c) {
        double s = (double)w->skip_b[c];
        for (uint32_t i = 0u; i < F; ++i) s += (double)w->skip_w[(size_t)c * F + i] * x_norm[i];
        for (uint32_t b = 0u; b < B; ++b) s += (double)w->mlp_out_w[(size_t)c * B + b] * h_bot[b];
        logits[c] = s;
    }
    double raw_p1 = 1.0 / (1.0 + exp(-logits[0]));
    double raw_p2 = 1.0 / (1.0 + exp(-logits[1]));
    double cal_p1 = ref_beta_cal_d(raw_p1, w->hdr.beta1_a, w->hdr.beta1_b, w->hdr.beta1_c);
    double cal_p2 = ref_beta_cal_d(raw_p2, w->hdr.beta2_a, w->hdr.beta2_b, w->hdr.beta2_c);
    double cal_p4 = cal_p1 * cal_p2;
    double pk1 = fmax(1e-7, fmin(1.0, 1.0 - cal_p1));
    double pk2 = fmax(1e-7, fmin(1.0, cal_p1 * (1.0 - cal_p2)));
    double pk4 = fmax(1e-7, fmin(1.0, cal_p4));
    double exp_k = pk1 * 1.0 + pk2 * 2.0 + pk4 * 4.0;

    *out = *ch;
    out->logit_0 = (float)logits[0];
    out->logit_1 = (float)logits[1];
    out->raw_p1  = (float)raw_p1;
    out->raw_p2  = (float)raw_p2;
    out->cal_p1  = (float)cal_p1;
    out->cal_p2  = (float)cal_p2;
    out->cal_p4  = (float)cal_p4;
    out->cal_exp_k = (float)exp_k;

    float t1 = w->hdr.t1_general, t4 = w->hdr.t4_general;
    if (ch->stratum == DORY2_STRATUM_HARD_CODE) { t1 = w->hdr.t1_hard_code; t4 = w->hdr.t4_hard_code; }
    else if (ch->stratum == DORY2_STRATUM_MULTI_TURN_TERMINAL) { t1 = w->hdr.t1_multi_turn; t4 = w->hdr.t4_multi_turn; }
    if (ch->prompt_len >= w->hdr.hard_pin_ctx_tokens || ch->is_compaction_turn) {
        out->expected_k = 4u;
    } else if (cal_p4 >= (double)t4) {
        out->expected_k = 4u;
    } else if (cal_p1 >= (double)t1 || ch->is_post_tool_error || ch->is_retry_after_fail || ch->has_traceback) {
        out->expected_k = 2u;
    } else {
        out->expected_k = 1u;
    }

    free(z); free(pooled); free(x_norm); free(h_bot);
}

static void write_synth_d2rf3(const synth_v3_weights_t *w, const char *path, uint64_t seed) {
    d2rf3_case_hdr_t cases[5];
    memset(cases, 0, sizeof(cases));
    snprintf(cases[0].name, sizeof(cases[0].name), "short_len1");
    cases[0].seq_len = 1u; cases[0].prompt_len = 1u;
    snprintf(cases[1].name, sizeof(cases[1].name), "hard_code_len64");
    cases[1].seq_len = 64u; cases[1].prompt_len = 64u; cases[1].stratum = DORY2_STRATUM_HARD_CODE;
    snprintf(cases[2].name, sizeof(cases[2].name), "multi_turn_tool_err_floor");
    cases[2].seq_len = 48u; cases[2].prompt_len = 48u; cases[2].turn_start_idx = 20u; cases[2].turn_idx = 2u;
    cases[2].stratum = DORY2_STRATUM_MULTI_TURN_TERMINAL;
    cases[2].is_post_tool_error = 1u; cases[2].is_retry_after_fail = 1u; cases[2].has_traceback = 1u;
    snprintf(cases[3].name, sizeof(cases[3].name), "prime_chunk_len131");
    cases[3].seq_len = 131u; cases[3].prompt_len = 131u; cases[3].turn_start_idx = 67u; cases[3].turn_idx = 1u;
    snprintf(cases[4].name, sizeof(cases[4].name), "long_ctx_32k_hard_pin_k4");
    cases[4].seq_len = 17u; cases[4].prompt_len = 32768u; cases[4].turn_start_idx = 5u;

    d2rf3_header_t fh;
    memset(&fh, 0, sizeof(fh));
    memcpy(fh.magic, "D2R3", 4u);
    fh.version = 1u; fh.d_model = w->D; fh.rank = w->R;
    fh.bottleneck_dim = w->B; fh.meta_dim = w->M; fh.n_cases = 5u;

    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL);
    CHECK(fwrite(&fh, sizeof(fh), 1u, fp) == 1u);

    uint64_t st = seed;
    for (uint32_t ci = 0u; ci < 5u; ++ci) {
        uint32_t P = cases[ci].seq_len;
        float *h_in = (float *)malloc((size_t)P * w->D * sizeof(float));
        CHECK(h_in != NULL);
        for (size_t i = 0u; i < (size_t)P * w->D; ++i) h_in[i] = 0.5f * prng_f32(&st);
        d2rf3_case_hdr_t out;
        ref_v3_eval(w, h_in, P, &cases[ci], &out);
        CHECK(fwrite(&out, sizeof(out), 1u, fp) == 1u);
        CHECK(fwrite(h_in, sizeof(float), (size_t)P * w->D, fp) == (size_t)P * w->D);
        free(h_in);
    }
    fclose(fp);
}

static void check_v3_fixture_parity(const char *d2rt_path, const char *d2rf3_path,
                                    const char *label, float max_logit_tol, float max_prob_tol) {
    dory2_router_t *r = NULL;
    CHECK(dory2_router_open(&r, d2rt_path) == DORY2_OK);
    CHECK(r != NULL);
    CHECK(dory2_router_version(r) == DORY2_ROUTER_VERSION_V3);
    const dory2_d2rt_v3_header_t *vh = dory2_router_v3_header(r);
    CHECK(vh != NULL);
    CHECK(dory2_router_exact_window(r) == UINT32_MAX);

    FILE *fp = fopen(d2rf3_path, "rb");
    CHECK(fp != NULL);
    d2rf3_header_t fh;
    CHECK(fread(&fh, sizeof(fh), 1u, fp) == 1u);
    CHECK(memcmp(fh.magic, "D2R3", 4u) == 0);
    CHECK(fh.version == 1u);
    CHECK(fh.d_model == vh->d_model);
    CHECK(fh.rank == vh->rank);
    CHECK(fh.bottleneck_dim == vh->bottleneck_dim);
    CHECK(fh.meta_dim == vh->meta_dim);

    float worst_l_err = 0.0f;
    float worst_p_err = 0.0f;
    float worst_k_err = 0.0f;
    float worst_stream_err = 0.0f;
    uint32_t k_matches = 0u;

    for (uint32_t ci = 0u; ci < fh.n_cases; ++ci) {
        d2rf3_case_hdr_t ch;
        CHECK(fread(&ch, sizeof(ch), 1u, fp) == 1u);
        uint32_t P = ch.seq_len;
        uint32_t D = fh.d_model;
        float *h_in = (float *)malloc((size_t)P * D * sizeof(float));
        CHECK(h_in != NULL);
        CHECK(fread(h_in, sizeof(float), (size_t)P * D, fp) == (size_t)P * D);

        dory2_router_turn_meta_t tm;
        memset(&tm, 0, sizeof(tm));
        tm.is_post_tool_error  = (ch.is_post_tool_error != 0u);
        tm.is_retry_after_fail = (ch.is_retry_after_fail != 0u);
        tm.has_traceback       = (ch.has_traceback != 0u);
        tm.turn_idx            = ch.turn_idx;
        tm.turn_start_idx      = ch.turn_start_idx;
        tm.prompt_len          = ch.prompt_len;
        tm.stratum             = (dory2_router_stratum_t)ch.stratum;

        /* 1. Full single-shot CORN v3 score */
        dory2_router_score_out_t out;
        CHECK(dory2_router_score_ex(r, h_in, P, &tm, &out) == DORY2_OK);

        float el0 = fabsf(out.last_logits[0] - ch.logit_0);
        float el1 = fabsf(out.last_logits[1] - ch.logit_1);
        float le = (el0 > el1) ? el0 : el1;
        if (le > worst_l_err) worst_l_err = le;

        float pe = fabsf(out.raw_p1 - ch.raw_p1);
        float t;
        t = fabsf(out.raw_p2 - ch.raw_p2); if (t > pe) pe = t;
        t = fabsf(out.cal_p1 - ch.cal_p1); if (t > pe) pe = t;
        t = fabsf(out.cal_p2 - ch.cal_p2); if (t > pe) pe = t;
        t = fabsf(out.cal_p4 - ch.cal_p4); if (t > pe) pe = t;
        if (pe > worst_p_err) worst_p_err = pe;

        float ke = fabsf(out.s_prompt - ch.cal_exp_k);
        if (ke > worst_k_err) worst_k_err = ke;

        /* 2. Multi-chunk associative streaming equivalence (odd chunk sizes 7, 13, 29, 53) */
        dory2_router_stream_t st;
        uint32_t ts = (tm.turn_start_idx < P) ? tm.turn_start_idx : (P - 1u);
        dory2_router_stream_init_ex(&st, r, ts);
        uint32_t pos = 0u;
        const uint32_t steps[4] = { 7u, 13u, 29u, 53u };
        uint32_t si = 0u;
        while (pos < P) {
            uint32_t step = steps[si++ & 3u];
            if (step > P - pos) step = P - pos;
            CHECK(dory2_router_stream_feed(r, &st, h_in + (size_t)pos * D, step, NULL, NULL) == DORY2_OK);
            pos += step;
        }
        dory2_router_score_out_t sout;
        CHECK(dory2_router_stream_finish_ex(r, &st, &tm, &sout) == DORY2_OK);
        float se = fabsf(sout.last_logits[0] - out.last_logits[0]);
        t = fabsf(sout.last_logits[1] - out.last_logits[1]); if (t > se) se = t;
        if (se > worst_stream_err) worst_stream_err = se;

        /* 3. Dominance-safe 2D cascade decision parity */
        dory2_router_decision_t dec;
        CHECK(dory2_router_decide_ex(r, &out, ch.prompt_len, ch.is_compaction_turn != 0u,
                                     &tm, true, true, 4u, &dec) == DORY2_OK);
        if (dec.k_turn == ch.expected_k) k_matches++;

        if (strcmp(ch.name, "multi_turn_tool_err_floor") == 0) {
            CHECK(dec.k_turn >= 2u);
            if (dec.k_turn == 2u && out.cal_p1 < vh->t1_multi_turn) {
                CHECK(dec.pin_reason == DORY2_PIN_SAFETY_FLOOR_TOOL_ERROR_K2);
            }
        }
        if (strcmp(ch.name, "long_ctx_32k_hard_pin_k4") == 0) {
            CHECK(dec.k_turn == 4u && dec.pin_reason == DORY2_PIN_LONG_CONTEXT_32K);
        }

        printf("  [%s] case=%-26s P=%3u plen=%5u l_err=%.2e p_err=%.2e st_err=%.2e K=%u (ref=%u pin=%s)\n",
               label, ch.name, P, ch.prompt_len, (double)le, (double)pe, (double)se,
               dec.k_turn, ch.expected_k, dory2_router_pin_reason_str(dec.pin_reason));

        CHECK(le < max_logit_tol);
        CHECK(pe < max_prob_tol);
        CHECK(ke < max_prob_tol * 4.0f);
        CHECK(se < 1e-5f);
        CHECK(dec.k_turn == ch.expected_k);

        free(h_in);
    }
    fclose(fp);

    CHECK(k_matches == fh.n_cases);
    printf("PASS [%s]: %u/%u (100.0%%) K match | max_logit_err=%.2e max_prob_err=%.2e max_exp_k_err=%.2e max_stream_diff=%.2e\n",
           label, k_matches, fh.n_cases, (double)worst_l_err, (double)worst_p_err,
           (double)worst_k_err, (double)worst_stream_err);

    /* Validate v3 threshold override rules (t_4 <= t_1 allowed, t_4 > t_1 rejected) */
    CHECK(dory2_router_set_thresholds(r, 0.30f, 0.50f) == DORY2_ERR_INVALID_ARG);
    CHECK(dory2_router_set_thresholds(r, 0.50f, 0.30f) == DORY2_OK);
    CHECK(dory2_router_set_thresholds(r, 0.45f, 0.45f) == DORY2_OK);

    dory2_router_close(r);
}

static void test_malformed_v3_files(const char *valid_v3_path) {
    FILE *fp = fopen(valid_v3_path, "rb");
    CHECK(fp != NULL);
    size_t fsz = file_size_bytes(valid_v3_path);
    uint8_t *buf = (uint8_t *)malloc(fsz + 8u);
    CHECK(buf != NULL);
    CHECK(fread(buf, 1u, fsz, fp) == fsz);
    fclose(fp);

    const char *tmp = "/tmp/dory2_bad_router_v3_test.d2rt";
    dory2_router_t *r = NULL;

    /* 1. Truncated header (< 128 bytes) */
    fp = fopen(tmp, "wb"); CHECK(fp != NULL);
    CHECK(fwrite(buf, 1u, 100u, fp) == 100u);
    fclose(fp);
    CHECK(dory2_router_open(&r, tmp) == DORY2_ERR_FORMAT);

    /* 2. Bad n_queries (!= 4) at byte offset 20 */
    uint32_t bad_q = 2u, good_q = 4u;
    memcpy(buf + 20u, &bad_q, 4u);
    fp = fopen(tmp, "wb"); CHECK(fp != NULL);
    CHECK(fwrite(buf, 1u, fsz, fp) == fsz);
    fclose(fp);
    CHECK(dory2_router_open(&r, tmp) == DORY2_ERR_FORMAT);
    memcpy(buf + 20u, &good_q, 4u);

    /* 3. Extra trailing byte -> size mismatch */
    buf[fsz] = 0x55u;
    fp = fopen(tmp, "wb"); CHECK(fp != NULL);
    CHECK(fwrite(buf, 1u, fsz + 1u, fp) == fsz + 1u);
    fclose(fp);
    CHECK(dory2_router_open(&r, tmp) == DORY2_ERR_FORMAT);

    /* 4. Flipped payload byte -> CRC32C rejection */
    buf[200u] ^= 0xFFu;
    fp = fopen(tmp, "wb"); CHECK(fp != NULL);
    CHECK(fwrite(buf, 1u, fsz, fp) == fsz);
    fclose(fp);
    CHECK(dory2_router_open(&r, tmp) == DORY2_ERR_CHECKSUM);

    unlink(tmp);
    free(buf);
    printf("PASS: malformed D2RT v3 rejection (truncated <128B, bad n_queries, bad size, bad CRC32C)\n");
}

static void test_turn_meta_inference(void) {
    dory2_router_turn_meta_t tm;

    const char *j_code = "{\"messages\":[{\"role\":\"user\",\"content\":\"Write a Python function def task_func(df): using pandas.\"}]}";
    dory2_router_infer_turn_meta_from_json(j_code, strlen(j_code), false, 42u, &tm);
    CHECK(tm.turn_idx == 0u && !tm.is_post_tool_error && !tm.is_retry_after_fail && !tm.has_traceback);
    CHECK(tm.stratum == DORY2_STRATUM_HARD_CODE);

    const char *j_err =
        "{\"messages\":["
        "{\"role\":\"system\",\"content\":\"You are a terminal agent.\"},"
        "{\"role\":\"user\",\"content\":\"Fix failing tests.\"},"
        "{\"role\":\"assistant\",\"content\":\"Running pytest.\"},"
        "{\"role\":\"tool\",\"content\":\"Command finished with exit code: 1\\nTraceback (most recent call last):\\nAssertionError: expected 4\"}"
        "]}";
    dory2_router_infer_turn_meta_from_json(j_err, strlen(j_err), true, 128u, &tm);
    CHECK(tm.turn_idx == 1u && tm.is_post_tool_error && tm.is_retry_after_fail && tm.has_traceback);
    CHECK(tm.stratum == DORY2_STRATUM_MULTI_TURN_TERMINAL);

    const char *j_ok =
        "{\"messages\":["
        "{\"role\":\"system\",\"content\":\"You are a terminal agent.\"},"
        "{\"role\":\"user\",\"content\":\"List files.\"},"
        "{\"role\":\"assistant\",\"content\":\"Running ls.\"},"
        "{\"role\":\"tool\",\"content\":\"exit code: 0\\nstderr:\\n\\nREADME.md\\nsrc/\"}"
        "]}";
    dory2_router_infer_turn_meta_from_json(j_ok, strlen(j_ok), true, 96u, &tm);
    CHECK(tm.turn_idx == 1u && !tm.is_post_tool_error && !tm.is_retry_after_fail && !tm.has_traceback);
    CHECK(tm.stratum == DORY2_STRATUM_MULTI_TURN_TERMINAL);

    const char *j_stderr =
        "{\"messages\":["
        "{\"role\":\"user\",\"content\":\"Run build.\"},"
        "{\"role\":\"assistant\",\"content\":\"Running make.\"},"
        "{\"role\":\"tool\",\"content\":\"exit code: 0\\nstderr: ld: symbol not found\"}"
        "]}";
    dory2_router_infer_turn_meta_from_json(j_stderr, strlen(j_stderr), true, 96u, &tm);
    CHECK(tm.turn_idx == 1u && tm.is_post_tool_error && tm.is_retry_after_fail);

    const char *j_neg =
        "{\"messages\":["
        "{\"role\":\"user\",\"content\":\"Run job.\"},"
        "{\"role\":\"assistant\",\"content\":\"Running.\"},"
        "{\"role\":\"tool\",\"content\":\"returncode=-9 (SIGKILL)\"}"
        "]}";
    dory2_router_infer_turn_meta_from_json(j_neg, strlen(j_neg), true, 96u, &tm);
    CHECK(tm.is_post_tool_error && tm.is_retry_after_fail);

    const char *j_gen = "{\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France?\"}]}";
    dory2_router_infer_turn_meta_from_json(j_gen, strlen(j_gen), false, 16u, &tm);
    CHECK(tm.turn_idx == 0u && !tm.is_post_tool_error && !tm.is_retry_after_fail && !tm.has_traceback);
    CHECK(tm.stratum == DORY2_STRATUM_GENERAL);

    printf("PASS: turn metadata inference (code, tool-error+tb, clean exit0+empty-stderr, same-line stderr, neg exit, general)\n");
}

static void bench_v3_router_latency(const char *v3_path) {
    dory2_router_t *r = NULL;
    CHECK(dory2_router_open(&r, v3_path) == DORY2_OK);
    const uint32_t D = dory2_router_v3_header(r)->d_model;
    const uint32_t max_p = 4096u;
    float *h = (float *)malloc((size_t)max_p * D * sizeof(float));
    CHECK(h != NULL);
    for (size_t i = 0u; i < (size_t)max_p * D; ++i) {
        h[i] = (float)((int)(i * 2654435761u >> 24) - 128) * 0.01f;
    }

    const uint32_t lens[3] = { 64u, 512u, 4096u };
    const int n_warm = 5;
    const int n_iters = 20;
    double samples[20];
    dory2_router_score_out_t out;
    dory2_router_turn_meta_t tm;
    memset(&tm, 0, sizeof(tm));
    tm.stratum = DORY2_STRATUM_HARD_CODE;

    for (int li = 0; li < 3; ++li) {
        uint32_t P = lens[li];
        tm.prompt_len = P;
        for (int w = 0; w < n_warm; ++w) {
            CHECK(dory2_router_score_ex(r, h, P, &tm, &out) == DORY2_OK);
        }
        for (int it = 0; it < n_iters; ++it) {
            uint64_t t0 = dory2_now_ns();
            CHECK(dory2_router_score_ex(r, h, P, &tm, &out) == DORY2_OK);
            uint64_t t1 = dory2_now_ns();
            samples[it] = (double)(t1 - t0) * 1e-3;
        }
        qsort(samples, (size_t)n_iters, sizeof(double), cmp_double);
        double p50_us = samples[n_iters / 2];
        printf("BENCH [router_v3_corn FP16] P=%4u: median=%.1f us (%.3f ms) min=%.1f us (cal_p1=%.4f cal_p4=%.4f)\n",
               P, p50_us, p50_us * 1e-3, samples[0], (double)out.cal_p1, (double)out.cal_p4);
    }

    free(h);
    dory2_router_close(r);
}

int main(void) {
    /* 1. Self-contained synthetic 3072-dim router parity suite (runs anywhere, no weights needed) */
    const char *syn_3w_f16 = "/tmp/dory2_synth_3way_f16.d2rt";
    const char *syn_3w_q8  = "/tmp/dory2_synth_3way_q8.d2rt";
    const char *syn_f2_f16 = "/tmp/dory2_synth_floor2_f16.d2rt";
    const char *syn_3w_ref = "/tmp/dory2_synth_3way_ref.d2rf";
    const char *syn_f2_ref = "/tmp/dory2_synth_floor2_ref.d2rf";

    const uint32_t k_3way[4]   = { 1u, 2u, 4u, 0u };
    const uint32_t k_floor2[4] = { 2u, 4u, 0u, 0u };
    synth_router_weights_t w3, wf2;
    synth_weights_init(&w3,  3072u, 64u, 3u, k_3way,   UINT64_C(0xD0220001));
    synth_weights_init(&wf2, 3072u, 64u, 2u, k_floor2, UINT64_C(0xD0220002));

    write_synth_d2rt(&w3,  DORY2_ROUTER_DTYPE_F16, syn_3w_f16);
    write_synth_d2rt(&w3,  DORY2_ROUTER_DTYPE_Q8,  syn_3w_q8);
    write_synth_d2rt(&wf2, DORY2_ROUTER_DTYPE_F16, syn_f2_f16);
    write_synth_d2rf(&w3,  syn_3w_ref, UINT64_C(0xD0221001));
    write_synth_d2rf(&wf2, syn_f2_ref, UINT64_C(0xD0221002));

    size_t sz_3way = file_size_bytes(syn_3w_f16);
    size_t sz_f2   = file_size_bytes(syn_f2_f16);
    size_t sz_q8   = file_size_bytes(syn_3w_q8);
    printf("Synthetic .d2rt sizes:\n");
    printf("  synth_3way_f16.d2rt   (FP16): %zu bytes (%.1f KB / %.2f MiB)\n",
           sz_3way, (double)sz_3way / 1024.0, (double)sz_3way / (1024.0 * 1024.0));
    printf("  synth_floor2_f16.d2rt (FP16): %zu bytes (%.1f KB / %.2f MiB)\n",
           sz_f2, (double)sz_f2 / 1024.0, (double)sz_f2 / (1024.0 * 1024.0));
    printf("  synth_3way_q8.d2rt    (Q8):   %zu bytes (%.1f KB / %.2f MiB)\n",
           sz_q8, (double)sz_q8 / 1024.0, (double)sz_q8 / (1024.0 * 1024.0));
    CHECK(sz_3way <= 1300u * 1024u);
    CHECK(sz_f2   <= 1300u * 1024u);
    CHECK(sz_q8   <=  650u * 1024u);

    check_fixture_parity(syn_3w_f16, syn_3w_ref, "synth_3way_FP16", 5e-4f, 5e-3f);
    check_fixture_parity(syn_f2_f16, syn_f2_ref, "synth_floor2_FP16", 5e-4f, 5e-3f);
    check_fixture_parity(syn_3w_q8,  syn_3w_ref, "synth_3way_Q8", 1e-2f, 2e-1f);

    test_malformed_files(syn_3w_f16);
    test_pins_and_composite_dispatch(syn_3w_f16, syn_f2_f16);
    bench_router_latency(syn_3w_f16);

    unlink(syn_3w_f16);
    unlink(syn_3w_q8);
    unlink(syn_f2_f16);
    unlink(syn_3w_ref);
    unlink(syn_f2_ref);
    synth_weights_free(&w3);
    synth_weights_free(&wf2);

    /* 1b. Self-contained synthetic 3072-dim D2RT v3 (CORN Multi-Scale) parity suite */
    const char *syn_v3_f32 = "/tmp/dory2_synth_v3_corn_f32.d2rt";
    const char *syn_v3_f16 = "/tmp/dory2_synth_v3_corn_f16.d2rt";
    const char *syn_v3_r32 = "/tmp/dory2_synth_v3_corn_f32.d2rf3";
    const char *syn_v3_r16 = "/tmp/dory2_synth_v3_corn_f16.d2rf3";
    synth_v3_weights_t wv3;
    synth_v3_init(&wv3, 3072u, 64u, 64u, 6u, UINT64_C(0xD0230001));
    write_synth_d2rt_v3(&wv3, DORY2_ROUTER_DTYPE_F32, syn_v3_f32);
    write_synth_d2rf3(&wv3, syn_v3_r32, UINT64_C(0xD0231001));
    quantize_f16_inplace(wv3.norm_w, wv3.D);
    quantize_f16_inplace(wv3.proj_w, (size_t)wv3.R * wv3.D);
    quantize_f16_inplace(wv3.proj_b, wv3.R);
    quantize_f16_inplace(wv3.q_global, (size_t)2u * wv3.R);
    quantize_f16_inplace(wv3.q_turn, (size_t)2u * wv3.R);
    quantize_f16_inplace(wv3.feat_norm_w, wv3.F);
    quantize_f16_inplace(wv3.feat_norm_b, wv3.F);
    quantize_f16_inplace(wv3.mlp_up_w, (size_t)2u * wv3.B * wv3.F);
    quantize_f16_inplace(wv3.mlp_up_b, (size_t)2u * wv3.B);
    quantize_f16_inplace(wv3.mlp_out_w, (size_t)2u * wv3.B);
    quantize_f16_inplace(wv3.skip_w, (size_t)2u * wv3.F);
    quantize_f16_inplace(wv3.skip_b, 2u);
    write_synth_d2rt_v3(&wv3, DORY2_ROUTER_DTYPE_F16, syn_v3_f16);
    write_synth_d2rf3(&wv3, syn_v3_r16, UINT64_C(0xD0231001));

    check_v3_fixture_parity(syn_v3_f32, syn_v3_r32, "synth_v3_CORN_FP32", 1e-4f, 1e-4f);
    check_v3_fixture_parity(syn_v3_f16, syn_v3_r16, "synth_v3_CORN_FP16", 1e-4f, 1e-4f);
    test_malformed_v3_files(syn_v3_f16);
    test_turn_meta_inference();
    bench_v3_router_latency(syn_v3_f16);

    unlink(syn_v3_f32);
    unlink(syn_v3_f16);
    unlink(syn_v3_r32);
    unlink(syn_v3_r16);
    synth_v3_free(&wv3);

    /* 2. Optional real-checkpoint parity when DORY2_MODEL_DIR contains exported .d2rt/.d2rf */
    const char *model_dir = getenv("DORY2_MODEL_DIR");
    if (model_dir && model_dir[0]) {
        char p3w[1024], p3q[1024], pf2[1024], f3w[1024], ff2[1024];
        snprintf(p3w, sizeof(p3w), "%s/router_v2_3way.d2rt", model_dir);
        snprintf(p3q, sizeof(p3q), "%s/router_v2_3way_q8.d2rt", model_dir);
        snprintf(pf2, sizeof(pf2), "%s/router_v2_floor2.d2rt", model_dir);
        snprintf(f3w, sizeof(f3w), "%s/router_v2_3way_parity.d2rf", model_dir);
        snprintf(ff2, sizeof(ff2), "%s/router_v2_floor2_parity.d2rf", model_dir);
        if (file_exists(p3w) && file_exists(f3w)) {
            check_fixture_parity(p3w, f3w, "real_3way_FP16", 5e-4f, 5e-3f);
        }
        if (file_exists(pf2) && file_exists(ff2)) {
            check_fixture_parity(pf2, ff2, "real_floor2_FP16", 5e-4f, 5e-3f);
        }
        if (file_exists(p3q) && file_exists(f3w)) {
            check_fixture_parity(p3q, f3w, "real_3way_Q8", 1e-2f, 2e-1f);
        }
        char pv3f32[1024], pv3f16[1024], fv3f32[1024], fv3f16[1024];
        snprintf(pv3f32, sizeof(pv3f32), "%s/router_v3_corn_fp32.d2rt", model_dir);
        snprintf(pv3f16, sizeof(pv3f16), "%s/router_v3_corn_fp16.d2rt", model_dir);
        snprintf(fv3f32, sizeof(fv3f32), "%s/router_v3_corn_fp32_parity.d2rf3", model_dir);
        snprintf(fv3f16, sizeof(fv3f16), "%s/router_v3_corn_fp16_parity.d2rf3", model_dir);
        if (file_exists(pv3f32) && file_exists(fv3f32)) {
            check_v3_fixture_parity(pv3f32, fv3f32, "real_v3_CORN_FP32", 1e-4f, 1e-4f);
        }
        if (file_exists(pv3f16) && file_exists(fv3f16)) {
            check_v3_fixture_parity(pv3f16, fv3f16, "real_v3_CORN_FP16", 1e-4f, 1e-4f);
        }
    }

    printf("ALL test_router_parity PASSED\n");
    return 0;
}
