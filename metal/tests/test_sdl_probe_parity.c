/*
 * Pure-C11 Unit, Tamper-Rejection, Parity & Latency Test for `.d2sp` v1 SDL Trigger Probe.
 *
 * 1. Always runs self-contained CPU-only tests (FP32 & FP16 round-trip vs strict double
 *    reference, dual CRC32C 1-bit tamper rejection in header + payload, malformed header
 *    rejection, and H=3072/R=32/M=32 microsecond/token latency benchmark).
 * 2. When given a fixture directory via argv[1] (exported by `train_sdl_probe.py`), verifies
 *    exact cross-language parity against PyTorch `Rank32DualTapTriggerProbe.forward` for both
 *    FP32 (< 1e-5) and FP16 (< 2e-3), plus tamper rejection on the Python-exported `.d2sp` files.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dory2_common.h"
#include "dory2_sdl_probe.h"

#define CHK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

static float det_rand_f32(uint64_t *rng) {
    uint64_t x = *rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng = x;
    uint32_t u = (uint32_t)((x * UINT64_C(2685821657736338717)) >> 40);
    return ((float)u / (float)(1u << 24)) * 2.0f - 1.0f;
}

static uint16_t f32_to_f16_bits(float v) {
    uint32_t bits = 0u;
    memcpy(&bits, &v, 4u);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_m = (mant + (1u << (shift - 1u))) >> shift;
        return (uint16_t)(sign | half_m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t round_m = mant + 0x00001000u;
    if (round_m & 0x00800000u) {
        round_m = 0u;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (round_m >> 13));
}

static uint8_t *build_synthetic_d2sp(
    uint32_t H, uint32_t R, uint32_t M, uint16_t dtype_code, uint64_t seed,
    float **out_f32_weights, size_t *out_total_bytes)
{
    const uint32_t S = DORY2_SDL_PROBE_NUM_SCALARS;
    const uint32_t in_dim = 2u * R + S;
    const size_t n_elems = (size_t)H + (size_t)R * H
                         + (size_t)H + (size_t)R * H
                         + (size_t)M * in_dim + (size_t)M
                         + 2u * (size_t)M + 2u;
    const size_t elem_sz = (dtype_code == DORY2_SDL_PROBE_DTYPE_FP32) ? 4u : 2u;
    const size_t pay_bytes = n_elems * elem_sz;
    const size_t total = sizeof(dory2_d2sp_header_t) + pay_bytes;

    float *wf = (float *)malloc(n_elems * sizeof(float));
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!wf || !buf) { free(wf); free(buf); return NULL; }

    uint64_t rng = seed;
    for (size_t i = 0u; i < n_elems; ++i) {
        wf[i] = det_rand_f32(&rng) * 0.15f;
    }
    /* Set norm weights near 1.0 like real trained RMSNorm weights */
    for (uint32_t i = 0u; i < H; ++i) {
        wf[i] = 1.0f + 0.1f * det_rand_f32(&rng);
        wf[H + (size_t)R * H + i] = 1.0f + 0.1f * det_rand_f32(&rng);
    }

    uint8_t *pay = buf + sizeof(dory2_d2sp_header_t);
    if (dtype_code == DORY2_SDL_PROBE_DTYPE_FP32) {
        memcpy(pay, wf, pay_bytes);
    } else {
        for (size_t i = 0u; i < n_elems; ++i) {
            uint16_t h16 = f32_to_f16_bits(wf[i]);
            memcpy(pay + i * 2u, &h16, 2u);
        }
    }

    dory2_d2sp_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, DORY2_SDL_PROBE_MAGIC, 4u);
    hdr.version        = DORY2_SDL_PROBE_VERSION;
    hdr.dtype_code     = dtype_code;
    hdr.hidden_size    = H;
    hdr.rank           = R;
    hdr.mlp_hidden     = M;
    hdr.num_scalars    = S;
    hdr.payload_bytes  = (uint32_t)pay_bytes;
    hdr.crc32c_payload = dory2_crc32c(0u, pay, pay_bytes);
    hdr.eps            = 1e-5f;
    hdr.tau_1          = 0.35f;
    hdr.tau_2          = 0.65f;
    hdr.alpha          = 0.015f;
    hdr.flags          = DORY2_SDL_PROBE_FLAG_CERTIFIED;
    hdr.reserved_0     = 0u;
    hdr.reserved_1     = 0u;
    hdr.crc32c_header  = dory2_crc32c(0u, &hdr, sizeof(hdr) - 4u);
    memcpy(buf, &hdr, sizeof(hdr));

    if (out_f32_weights) *out_f32_weights = wf;
    else free(wf);
    if (out_total_bytes) *out_total_bytes = total;
    return buf;
}

static void ref_eval_f64(
    const float *wf, uint32_t H, uint32_t R, uint32_t M, float eps,
    const float *h13, const float *h37, const float scalars[10],
    double *out_p_gt1, double *out_p_eq4)
{
    const uint32_t in_dim = 2u * R + 10u;
    const float *norm13 = wf;
    const float *proj13 = norm13 + H;
    const float *norm37 = proj13 + (size_t)R * H;
    const float *proj37 = norm37 + H;
    const float *mlp0_w = proj37 + (size_t)R * H;
    const float *mlp0_b = mlp0_w + (size_t)M * in_dim;
    const float *mlp2_w = mlp0_b + M;
    const float *mlp2_b = mlp2_w + 2u * M;

    double ss13 = 0.0, ss37 = 0.0;
    for (uint32_t j = 0u; j < H; ++j) {
        ss13 += (double)h13[j] * (double)h13[j];
        ss37 += (double)h37[j] * (double)h37[j];
    }
    double rstd13 = 1.0 / sqrt(ss13 / (double)H + (double)eps);
    double rstd37 = 1.0 / sqrt(ss37 / (double)H + (double)eps);

    double feat[2u * DORY2_SDL_PROBE_MAX_RANK + 10u];
    for (uint32_t r = 0u; r < R; ++r) {
        double a13 = 0.0, a37 = 0.0;
        for (uint32_t j = 0u; j < H; ++j) {
            a13 += (double)proj13[(size_t)r * H + j] * ((double)h13[j] * rstd13 * (double)norm13[j]);
            a37 += (double)proj37[(size_t)r * H + j] * ((double)h37[j] * rstd37 * (double)norm37[j]);
        }
        feat[r] = a13;
        feat[R + r] = a37;
    }
    for (uint32_t s = 0u; s < 10u; ++s) feat[2u * R + s] = (double)scalars[s];

    double hid[DORY2_SDL_PROBE_MAX_MLP_HIDDEN];
    for (uint32_t m = 0u; m < M; ++m) {
        double z = (double)mlp0_b[m];
        for (uint32_t k = 0u; k < in_dim; ++k) z += (double)mlp0_w[(size_t)m * in_dim + k] * feat[k];
        hid[m] = z / (1.0 + exp(-z));
    }
    double z0 = (double)mlp2_b[0], z1 = (double)mlp2_b[1];
    for (uint32_t m = 0u; m < M; ++m) {
        z0 += (double)mlp2_w[m] * hid[m];
        z1 += (double)mlp2_w[M + m] * hid[m];
    }
    *out_p_gt1 = 1.0 / (1.0 + exp(-z0));
    *out_p_eq4 = 1.0 / (1.0 + exp(-z1));
}

static int test_self_contained_and_tamper(void) {
    const uint32_t H = 3072u, R = 32u, M = 32u;
    float *wf = NULL;
    size_t sz_f32 = 0u, sz_f16 = 0u;
    uint8_t *buf_f32 = build_synthetic_d2sp(H, R, M, DORY2_SDL_PROBE_DTYPE_FP32, 0x123456789ABCDEFULL, &wf, &sz_f32);
    uint8_t *buf_f16 = build_synthetic_d2sp(H, R, M, DORY2_SDL_PROBE_DTYPE_FP16, 0x123456789ABCDEFULL, NULL, &sz_f16);
    CHK(buf_f32 != NULL && buf_f16 != NULL && wf != NULL);

    dory2_sdl_probe_t *p32 = NULL, *p16 = NULL;
    CHK(dory2_sdl_probe_load_mem(&p32, buf_f32, sz_f32) == DORY2_OK);
    CHK(dory2_sdl_probe_load_mem(&p16, buf_f16, sz_f16) == DORY2_OK);
    CHK(dory2_sdl_probe_is_certified(p32));
    CHK(fabsf(dory2_sdl_probe_tau_1(p32) - 0.35f) < 1e-7f);
    CHK(fabsf(dory2_sdl_probe_tau_2(p32) - 0.65f) < 1e-7f);
    CHK(fabsf(dory2_sdl_probe_alpha(p32) - 0.015f) < 1e-7f);

    /* Parity over 32 random dual-tap samples */
    float *h13 = (float *)malloc((size_t)H * sizeof(float));
    float *h37 = (float *)malloc((size_t)H * sizeof(float));
    CHK(h13 != NULL && h37 != NULL);
    uint64_t rng = 0xDEADBEEFCAFEBABEULL;
    double max_err_f32 = 0.0, max_err_f16 = 0.0;
    for (int t = 0; t < 32; ++t) {
        for (uint32_t j = 0u; j < H; ++j) {
            h13[j] = det_rand_f32(&rng) * 2.5f;
            h37[j] = det_rand_f32(&rng) * 2.5f;
        }
        float sc[10];
        for (int s = 0; s < 10; ++s) sc[s] = det_rand_f32(&rng);

        double r_gt1 = 0.0, r_eq4 = 0.0;
        ref_eval_f64(wf, H, R, M, 1e-5f, h13, h37, sc, &r_gt1, &r_eq4);

        float c32_gt1 = 0.0f, c32_eq4 = 0.0f;
        float c16_gt1 = 0.0f, c16_eq4 = 0.0f;
        CHK(dory2_sdl_probe_eval(p32, h13, h37, sc, &c32_gt1, &c32_eq4) == DORY2_OK);
        CHK(dory2_sdl_probe_eval(p16, h13, h37, sc, &c16_gt1, &c16_eq4) == DORY2_OK);

        double e32 = fmax(fabs((double)c32_gt1 - r_gt1), fabs((double)c32_eq4 - r_eq4));
        double e16 = fmax(fabs((double)c16_gt1 - r_gt1), fabs((double)c16_eq4 - r_eq4));
        if (e32 > max_err_f32) max_err_f32 = e32;
        if (e16 > max_err_f16) max_err_f16 = e16;
    }
    CHK(max_err_f32 < 1e-5);
    CHK(max_err_f16 < 2e-3);
    printf("PASS: synthetic .d2sp v1 H=3072 R=32 M=32 parity: fp32_max_err=%.2e fp16_max_err=%.2e\n",
           max_err_f32, max_err_f16);

    /* Fail-closed tamper rejection tests */
    dory2_sdl_probe_t *bad = NULL;
    /* 1. Header 1-bit flip (tau_1 byte) */
    buf_f32[37] ^= 0x01u;
    CHK(dory2_sdl_probe_load_mem(&bad, buf_f32, sz_f32) == DORY2_ERR_CHECKSUM && bad == NULL);
    buf_f32[37] ^= 0x01u;
    /* 2. Header CRC byte flip */
    buf_f32[62] ^= 0x80u;
    CHK(dory2_sdl_probe_load_mem(&bad, buf_f32, sz_f32) == DORY2_ERR_CHECKSUM && bad == NULL);
    buf_f32[62] ^= 0x80u;
    /* 3. Payload 1-bit flip (middle of proj_h13) */
    buf_f32[sizeof(dory2_d2sp_header_t) + 4096u] ^= 0x04u;
    CHK(dory2_sdl_probe_load_mem(&bad, buf_f32, sz_f32) == DORY2_ERR_CHECKSUM && bad == NULL);
    buf_f32[sizeof(dory2_d2sp_header_t) + 4096u] ^= 0x04u;
    /* 4. Bad magic */
    buf_f32[0] = 'X';
    CHK(dory2_sdl_probe_load_mem(&bad, buf_f32, sz_f32) == DORY2_ERR_FORMAT && bad == NULL);
    buf_f32[0] = 'D';
    /* 5. Truncated payload */
    CHK(dory2_sdl_probe_load_mem(&bad, buf_f32, sz_f32 - 4u) == DORY2_ERR_FORMAT && bad == NULL);
    /* 6. Truncated header */
    CHK(dory2_sdl_probe_load_mem(&bad, buf_f32, 32u) == DORY2_ERR_FORMAT && bad == NULL);
    /* 7. Missing file */
    CHK(dory2_sdl_probe_load(&bad, "/nonexistent/dory2_missing_probe.d2sp") == DORY2_ERR_NOT_FOUND && bad == NULL);
    printf("PASS: .d2sp v1 fail-closed rejection (header 1-bit, CRC byte, payload 1-bit, magic, trunc, missing)\n");

    /* CPU latency benchmark at full Dory 2.0 width (H=3072, R=32, M=32) */
    float sc_bench[10] = { 0.8f, 0.2f, 0.6f, 0.4f, 0.15f, 0.3f, 0.05f, 0.0f, 1.0f, 0.0f };
    float pg = 0.0f, pe = 0.0f;
    for (int w = 0; w < 64; ++w) {
        CHK(dory2_sdl_probe_eval(p32, h13, h37, sc_bench, &pg, &pe) == DORY2_OK);
    }
    const int ITERS = 2000;
    uint64_t t0 = dory2_now_ns();
    double sink = 0.0;
    for (int it = 0; it < ITERS; ++it) {
        CHK(dory2_sdl_probe_eval(p32, h13, h37, sc_bench, &pg, &pe) == DORY2_OK);
        sink += (double)pg + (double)pe;
    }
    uint64_t dt_ns = dory2_now_ns() - t0;
    double us_per_tok = (double)dt_ns / (1000.0 * (double)ITERS);
    printf("BENCH [dory2_sdl_probe_eval H=3072 R=32 M=32]: %.2f us/tok (%.4f ms/tok, iters=%d, sink=%.2f)\n",
           us_per_tok, us_per_tok * 1e-3, ITERS, sink);

    free(h13);
    free(h37);
    free(wf);
    free(buf_f32);
    free(buf_f16);
    dory2_sdl_probe_free(p32);
    dory2_sdl_probe_free(p16);
    return 0;
}

static int read_exact_file(const char *path, void *dst, size_t expected_bytes) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    size_t got = fread(dst, 1u, expected_bytes, fp);
    fclose(fp);
    return (got == expected_bytes) ? 0 : -1;
}

static int test_pytorch_fixture_dir(const char *dir) {
    char p_f32[1024], p_f16[1024], p_in[1024], p_ref[1024];
    snprintf(p_f32, sizeof(p_f32), "%s/probe_fp32.d2sp", dir);
    snprintf(p_f16, sizeof(p_f16), "%s/probe_fp16.d2sp", dir);
    snprintf(p_in,  sizeof(p_in),  "%s/inputs.bin", dir);
    snprintf(p_ref, sizeof(p_ref), "%s/ref_outputs.bin", dir);

    dory2_sdl_probe_t *p32 = NULL, *p16 = NULL;
    CHK(dory2_sdl_probe_load(&p32, p_f32) == DORY2_OK);
    CHK(dory2_sdl_probe_load(&p16, p_f16) == DORY2_OK);
    const dory2_d2sp_header_t *h32 = dory2_sdl_probe_header(p32);
    const dory2_d2sp_header_t *h16 = dory2_sdl_probe_header(p16);
    CHK(h32 && h16);
    CHK(h32->dtype_code == DORY2_SDL_PROBE_DTYPE_FP32);
    CHK(h16->dtype_code == DORY2_SDL_PROBE_DTYPE_FP16);
    CHK(h32->hidden_size == h16->hidden_size && h32->rank == h16->rank && h32->mlp_hidden == h16->mlp_hidden);

    /* inputs.bin layout: uint32 N, uint32 H, float h13[N*H], float h37[N*H], float scalars[N*10] */
    FILE *fi = fopen(p_in, "rb");
    CHK(fi != NULL);
    uint32_t meta[2] = { 0u, 0u };
    CHK(fread(meta, sizeof(uint32_t), 2u, fi) == 2u);
    uint32_t N = meta[0], H = meta[1];
    CHK(N > 0u && H == h32->hidden_size);

    float *h13 = (float *)malloc((size_t)N * H * sizeof(float));
    float *h37 = (float *)malloc((size_t)N * H * sizeof(float));
    float *sc  = (float *)malloc((size_t)N * 10u * sizeof(float));
    float *ref = (float *)malloc((size_t)N * 4u * sizeof(float)); /* [N, (f32_gt1, f32_eq4, f16_gt1, f16_eq4)] */
    CHK(h13 && h37 && sc && ref);

    CHK(fread(h13, sizeof(float), (size_t)N * H, fi) == (size_t)N * H);
    CHK(fread(h37, sizeof(float), (size_t)N * H, fi) == (size_t)N * H);
    CHK(fread(sc,  sizeof(float), (size_t)N * 10u, fi) == (size_t)N * 10u);
    fclose(fi);
    CHK(read_exact_file(p_ref, ref, (size_t)N * 4u * sizeof(float)) == 0);

    float *c32_gt1 = (float *)malloc((size_t)N * sizeof(float));
    float *c32_eq4 = (float *)malloc((size_t)N * sizeof(float));
    float *c16_gt1 = (float *)malloc((size_t)N * sizeof(float));
    float *c16_eq4 = (float *)malloc((size_t)N * sizeof(float));
    CHK(c32_gt1 && c32_eq4 && c16_gt1 && c16_eq4);

    CHK(dory2_sdl_probe_eval_batch(p32, h13, h37, sc, N, c32_gt1, c32_eq4) == DORY2_OK);
    CHK(dory2_sdl_probe_eval_batch(p16, h13, h37, sc, N, c16_gt1, c16_eq4) == DORY2_OK);

    double max_f32_vs_pt32 = 0.0;
    double max_f16_vs_pt16 = 0.0;
    double max_f16_vs_pt32 = 0.0;
    for (uint32_t i = 0u; i < N; ++i) {
        double pt32_gt1 = ref[i * 4u + 0u];
        double pt32_eq4 = ref[i * 4u + 1u];
        double pt16_gt1 = ref[i * 4u + 2u];
        double pt16_eq4 = ref[i * 4u + 3u];
        double e32 = fmax(fabs((double)c32_gt1[i] - pt32_gt1), fabs((double)c32_eq4[i] - pt32_eq4));
        double e16_exact = fmax(fabs((double)c16_gt1[i] - pt16_gt1), fabs((double)c16_eq4[i] - pt16_eq4));
        double e16_vs_32 = fmax(fabs((double)c16_gt1[i] - pt32_gt1), fabs((double)c16_eq4[i] - pt32_eq4));
        if (e32 > max_f32_vs_pt32) max_f32_vs_pt32 = e32;
        if (e16_exact > max_f16_vs_pt16) max_f16_vs_pt16 = e16_exact;
        if (e16_vs_32 > max_f16_vs_pt32) max_f16_vs_pt32 = e16_vs_32;
    }

    printf("PASS: PyTorch Rank32DualTapTriggerProbe parity (N=%u H=%u R=%u M=%u):\n"
           "      C11-FP32 vs PyTorch-FP32 max_abs_err = %.3e (gate < 1e-5)\n"
           "      C11-FP16 vs PyTorch-FP16 max_abs_err = %.3e (gate < 1e-5)\n"
           "      C11-FP16 vs PyTorch-FP32 max_abs_err = %.3e (gate < 2e-3)\n",
           N, H, h32->rank, h32->mlp_hidden, max_f32_vs_pt32, max_f16_vs_pt16, max_f16_vs_pt32);
    CHK(max_f32_vs_pt32 < 1e-5);
    CHK(max_f16_vs_pt16 < 1e-5);
    CHK(max_f16_vs_pt32 < 2e-3);

    /* Tamper check on actual Python-exported .d2sp files (header + payload 1-bit flips) */
    FILE *fp = fopen(p_f32, "rb");
    CHK(fp != NULL);
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    CHK(fsz > (long)sizeof(dory2_d2sp_header_t));
    uint8_t *raw = (uint8_t *)malloc((size_t)fsz);
    CHK(raw != NULL);
    CHK(fread(raw, 1u, (size_t)fsz, fp) == (size_t)fsz);
    fclose(fp);

    dory2_sdl_probe_t *tampered = NULL;
    raw[10] ^= 0x01u; /* flip 1 bit in header */
    CHK(dory2_sdl_probe_load_mem(&tampered, raw, (size_t)fsz) == DORY2_ERR_CHECKSUM && tampered == NULL);
    raw[10] ^= 0x01u;
    raw[sizeof(dory2_d2sp_header_t) + 123u] ^= 0x02u; /* flip 1 bit in payload */
    CHK(dory2_sdl_probe_load_mem(&tampered, raw, (size_t)fsz) == DORY2_ERR_CHECKSUM && tampered == NULL);
    printf("PASS: Python-exported .d2sp tamper rejection (header & payload 1-bit flip -> DORY2_ERR_CHECKSUM)\n");

    free(raw);
    free(h13); free(h37); free(sc); free(ref);
    free(c32_gt1); free(c32_eq4); free(c16_gt1); free(c16_eq4);
    dory2_sdl_probe_free(p32);
    dory2_sdl_probe_free(p16);
    return 0;
}

static int test_sdl_post_think_controller(void) {
    dory2_sdl_mode_t m = DORY2_SDL_OFF;
    CHK(dory2_sdl_parse_mode("off", &m) && m == DORY2_SDL_OFF);
    CHK(dory2_sdl_parse_mode("hybrid_k2", &m) && m == DORY2_SDL_HYBRID_K2);
    CHK(dory2_sdl_parse_mode("hybrid_k1", &m) && m == DORY2_SDL_HYBRID_K1);
    CHK(!dory2_sdl_parse_mode("bogus", &m));
    CHK(strcmp(dory2_sdl_mode_name(DORY2_SDL_OFF), "off") == 0);
    CHK(strcmp(dory2_sdl_mode_name(DORY2_SDL_HYBRID_K2), "hybrid_k2") == 0);
    CHK(strcmp(dory2_sdl_mode_name(DORY2_SDL_HYBRID_K1), "hybrid_k1") == 0);

    const dory2_token_t THINK_END = 13;

    /* 1. hybrid_k2: 4 thinking tokens + </think> -> immediate 4->2 drop, 5 answer tokens @ K=2 (never re-escalates) */
    {
        dory2_sdl_slot_state_t st;
        dory2_sdl_slot_init(&st, DORY2_SDL_HYBRID_K2, THINK_END);
        uint32_t k = 4u;
        const dory2_token_t toks[10] = { 100, 101, 102, 103, THINK_END, 200, 201, 202, 203, 204 };
        uint32_t drops = 0u;
        for (int i = 0; i < 10; ++i) {
            uint32_t d = dory2_sdl_slot_on_token(&st, toks[i], &k);
            if (i < 4) { CHK(d == 0u && k == 4u); }
            else if (i == 4) { CHK(d == 2u && k == 2u); drops++; }
            else { CHK(d == 0u && k == 2u); }
        }
        CHK(drops == 1u);
        dory2_gen_stats_t gs;
        memset(&gs, 0, sizeof(gs));
        gs.completion_tokens = 10u;
        dory2_sdl_slot_fill_stats(&st, &gs);
        CHK(gs.sdl_mode == DORY2_SDL_HYBRID_K2);
        CHK(gs.sdl_deescalations == 1u);
        CHK(gs.sdl_think_tokens == 5u);
        CHK(gs.sdl_answer_tokens == 5u);
        /* 5 tokens generated @ K=4 + 5 tokens generated @ K=2 = 30 -> mean_k = 3.0 */
        CHK(gs.sdl_sum_k == 30u);
    }

    /* 2. hybrid_k1: 3 thinking + </think> + 3 grace answer tokens @ K=4 -> 4->1 drop, 4 answer tokens @ K=1 */
    {
        dory2_sdl_slot_state_t st;
        dory2_sdl_slot_init(&st, DORY2_SDL_HYBRID_K1, THINK_END);
        uint32_t k = 4u;
        const dory2_token_t toks[11] = { 10, 11, 12, THINK_END, 20, 21, 22, 23, 24, 25, 26 };
        for (int i = 0; i < 11; ++i) {
            uint32_t d = dory2_sdl_slot_on_token(&st, toks[i], &k);
            if (i < 6) { CHK(d == 0u && k == 4u); }
            else if (i == 6) { CHK(d == 1u && k == 1u); } /* 3rd post-</think> token completes 3-tok conv1d grace! */
            else { CHK(d == 0u && k == 1u); }
        }
        dory2_gen_stats_t gs;
        memset(&gs, 0, sizeof(gs));
        gs.completion_tokens = 11u;
        dory2_sdl_slot_fill_stats(&st, &gs);
        CHK(gs.sdl_mode == DORY2_SDL_HYBRID_K1);
        CHK(gs.sdl_deescalations == 1u);
        CHK(gs.sdl_think_tokens == 4u);
        CHK(gs.sdl_answer_tokens == 7u);
        /* 7 tokens generated @ K=4 (4 think + 3 grace) + 4 tokens generated @ K=1 = 32 */
        CHK(gs.sdl_sum_k == 32u);
    }

    /* 3. Non-K=4 slot (e.g. routed K=2) never triggers de-escalation under hybrid_k2 or hybrid_k1 */
    {
        dory2_sdl_slot_state_t st;
        dory2_sdl_slot_init(&st, DORY2_SDL_HYBRID_K1, THINK_END);
        uint32_t k = 2u;
        const dory2_token_t toks[6] = { 10, THINK_END, 20, 21, 22, 23 };
        for (int i = 0; i < 6; ++i) {
            CHK(dory2_sdl_slot_on_token(&st, toks[i], &k) == 0u && k == 2u);
        }
        CHK(st.deescalations == 0u && st.sum_k == 12u);
    }

    printf("PASS: SDL post-</think> controller (mode parse, hybrid_k2 4->2, hybrid_k1 3-tok grace 4->1, mean_k)\n");
    return 0;
}

int main(int argc, char **argv) {
    if (test_self_contained_and_tamper() != 0) return 1;
    if (test_sdl_post_think_controller() != 0) return 1;
    if (argc >= 2 && argv[1] && argv[1][0]) {
        if (test_pytorch_fixture_dir(argv[1]) != 0) return 1;
    }
    printf("ALL test_sdl_probe_parity PASSED\n");
    return 0;
}
