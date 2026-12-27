/*
 * Pure-C11 unit, numerical parity, hard-pin, composite-dispatch, malformed-file,
 * and microsecond latency benchmark test for ContextEMADory2Router (.d2rt).
 * Zero GPU touch, zero external runtime dependencies!
 *
 * Runs a full self-contained synthetic 3072-dim router parity suite out of the box.
 * If DORY2_MODEL_DIR contains exported router_v2_*.d2rt and *_parity.d2rf files,
 * also validates parity against those real checkpoints.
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
    }

    printf("ALL test_router_parity PASSED\n");
    return 0;
}
