/*
 * Pure-C11 + Metal 4 Parity & Startup Guard Test for Dory 2.0 LoRA Runtime.
 *   1. Startup guard tests (dory2_lora_validate_offline_nope):
 *      - Refuses unrotated NoPE attention LoRA (L5/12/19/26/33/42 q/k/v/o_proj) when kv_rot_offline=true.
 *      - Accepts "nope_rotated": true NoPE attention LoRA when kv_rot_offline=true.
 *      - Accepts GDP/MLP-only LoRA without "nope_rotated" when kv_rot_offline=true.
 *      - Accepts unrotated NoPE attention LoRA when kv_rot_offline=false.
 *   2. Real Metal 4 GPU parity for d2_lora_proj_a_tiled_* + d2_lora_add_b_tiled_* vs
 *      d2_lora_*_small_* AND exact CPU FP32 reference across M = 16, 64, 128 (+ non-aligned M=17),
 *      dtypes F32 / F16 / BF16, and out_is_f16 = 0 / 1.
 */
#define _DARWIN_C_SOURCE 1

#include "dory2_common.h"
#include "dory2_config.h"
#include "dory2_lora.h"
#include "dory2_metal.h"
#include "dory2_quant.h"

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

typedef struct d2_sh_lora_args {
    uint32_t M, in_dim, out_dim, rank;
    float    scale;
    uint32_t use_mask, use_gate, x_is_f16, out_is_f16, b_transposed, _p0, _p1;
} d2_sh_lora_args_t;

static void write_synth_lora_dir(const char *dir, const char *mod_stem, bool include_nope_rotated, bool nope_rotated_val) {
    CHECK(mkdir(dir, 0755) == 0);
    /* Write adapter_config.json */
    char cfg_path[512];
    snprintf(cfg_path, sizeof(cfg_path), "%s/adapter_config.json", dir);
    FILE *cf = fopen(cfg_path, "wb");
    CHECK(cf != NULL);
    if (include_nope_rotated) {
        fprintf(cf,
            "{\"r\":4,\"lora_alpha\":8,\"nope_rotated\":%s,"
            "\"nope_rotations_sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\","
            "\"base_weights_sha256\":\"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"}\n",
            nope_rotated_val ? "true" : "false");
    } else {
        fprintf(cf, "{\"r\":4,\"lora_alpha\":8}\n");
    }
    fclose(cf);

    /* Write minimal valid adapter_model.safetensors with 1 LoRA (A=[4,8], B=[8,4] in F32) */
    char st_path[512];
    snprintf(st_path, sizeof(st_path), "%s/adapter_model.safetensors", dir);
    char hdr[1024];
    int hl = snprintf(hdr, sizeof(hdr),
        "{\"base_model.model.%s.lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[4,8],\"data_offsets\":[0,128]},"
        "\"base_model.model.%s.lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[8,4],\"data_offsets\":[128,256]}}",
        mod_stem, mod_stem);
    CHECK(hl > 0 && (size_t)hl < sizeof(hdr));
    uint64_t hlen = (uint64_t)hl;
    uint8_t le[8];
    for (int i = 0; i < 8; ++i) le[i] = (uint8_t)((hlen >> (i * 8)) & 0xFFu);
    float payload[64];
    for (int i = 0; i < 64; ++i) payload[i] = 0.01f * (float)(i + 1);
    FILE *sf = fopen(st_path, "wb");
    CHECK(sf != NULL);
    CHECK(fwrite(le, 1u, 8u, sf) == 8u);
    CHECK(fwrite(hdr, 1u, (size_t)hl, sf) == (size_t)hl);
    CHECK(fwrite(payload, 1u, sizeof(payload), sf) == sizeof(payload));
    fclose(sf);
}

static void rm_lora_dir(const char *dir) {
    char p1[512], p2[512];
    snprintf(p1, sizeof(p1), "%s/adapter_config.json", dir);
    snprintf(p2, sizeof(p2), "%s/adapter_model.safetensors", dir);
    unlink(p1);
    unlink(p2);
    rmdir(dir);
}

static void test_startup_guard(void) {
    dory2_geom_t g;
    memset(&g, 0, sizeof(g));
    g.n_layers = DORY2_CFG_NUM_LAYERS;
    g.n_input_layers = DORY2_CFG_N_INPUT_LAYERS;
    g.n_recurrent_layers = DORY2_CFG_N_RECURRENT_LAYERS;
    g.n_output_layers = DORY2_CFG_N_OUTPUT_LAYERS;
    for (uint32_t i = 0u; i < 52u; ++i) g.layer_types[i] = DORY2_ARCH_LAYER_TYPES[i];
    CHECK(dory2_geom_finalize(&g) == DORY2_OK);

    char base_tmp[] = "/tmp/dory2_lora_guard_XXXXXX";
    CHECK(mkdtemp(base_tmp) != NULL);

    char d_unrot[512], d_rot[512], d_gdp[512], d_false[512];
    snprintf(d_unrot, sizeof(d_unrot), "%s/unrot_attn", base_tmp);
    snprintf(d_rot,   sizeof(d_rot),   "%s/rot_attn",   base_tmp);
    snprintf(d_gdp,   sizeof(d_gdp),   "%s/gdp_only",   base_tmp);
    snprintf(d_false, sizeof(d_false), "%s/false_attn", base_tmp);

    write_synth_lora_dir(d_unrot, "model.layers.5.mixer.q_proj", false, false);
    write_synth_lora_dir(d_rot,   "model.layers.12.mixer.o_proj", true, true);
    write_synth_lora_dir(d_gdp,   "model.layers.0.mixer.out_proj", false, false);
    write_synth_lora_dir(d_false, "model.layers.42.mixer.v_proj", true, false);

    dory2_lora_adapter_t *la = NULL;
    char err[512];

    /* 1. Unrotated NoPE attn LoRA MUST be refused when kv_rot_offline == true */
    CHECK(dory2_lora_open(&la, d_unrot, 1.0f) == DORY2_OK);
    CHECK(!dory2_lora_is_nope_rotated(la));
    CHECK(dory2_lora_has_nope_attn_modules(la, &g, NULL, 0u));
    CHECK(dory2_lora_validate_offline_nope(la, &g, true, err, sizeof(err)) == DORY2_ERR_UNSUPPORTED);
    CHECK(strstr(err, "layers.5.mixer.q_proj") != NULL);
    /* Same adapter allowed on unrotated base (kv_rot_offline == false) */
    CHECK(dory2_lora_validate_offline_nope(la, &g, false, err, sizeof(err)) == DORY2_OK);
    dory2_lora_close(la);

    /* 2. Explicitly "nope_rotated": false NoPE attn LoRA MUST be refused when kv_rot_offline == true */
    CHECK(dory2_lora_open(&la, d_false, 1.0f) == DORY2_OK);
    CHECK(!dory2_lora_is_nope_rotated(la));
    CHECK(dory2_lora_validate_offline_nope(la, &g, true, err, sizeof(err)) == DORY2_ERR_UNSUPPORTED);
    CHECK(strstr(err, "layers.42.mixer.v_proj") != NULL);
    dory2_lora_close(la);

    /* 3. "nope_rotated": true NoPE attn LoRA MUST be accepted when kv_rot_offline == true */
    CHECK(dory2_lora_open(&la, d_rot, 1.0f) == DORY2_OK);
    CHECK(dory2_lora_is_nope_rotated(la));
    CHECK(dory2_lora_nope_rotations_sha256(la) != NULL && strlen(dory2_lora_nope_rotations_sha256(la)) == 64u);
    CHECK(dory2_lora_base_weights_sha256(la) != NULL && strlen(dory2_lora_base_weights_sha256(la)) == 64u);
    CHECK(dory2_lora_validate_offline_nope(la, &g, true, err, sizeof(err)) == DORY2_OK);
    dory2_lora_close(la);

    /* 4. GDP/MLP-only LoRA (no NoPE attn modules) MUST be accepted even without "nope_rotated" */
    CHECK(dory2_lora_open(&la, d_gdp, 1.0f) == DORY2_OK);
    CHECK(!dory2_lora_is_nope_rotated(la));
    CHECK(!dory2_lora_has_nope_attn_modules(la, &g, NULL, 0u));
    CHECK(dory2_lora_validate_offline_nope(la, &g, true, err, sizeof(err)) == DORY2_OK);
    dory2_lora_close(la);

    rm_lora_dir(d_unrot);
    rm_lora_dir(d_rot);
    rm_lora_dir(d_gdp);
    rm_lora_dir(d_false);
    rmdir(base_tmp);
    printf("PASS: LoRA offline NoPE startup safety guard (reject unrotated attn, accept nope_rotated=true & GDP/MLP-only)\n");
}

static void run_metal_lora_case(
    dory2_metal_ctx_t *mt,
    uint32_t M, uint32_t N, uint32_t K, uint32_t rank,
    dory2_dtype_t dt, bool out_f16, float scale)
{
    const char *suf = (dt == DORY2_TYPE_F32) ? "f32" : (dt == DORY2_TYPE_F16 ? "f16" : "bf16");
    char fn_as[64], fn_bs[64], fn_at[64], fn_bt[64];
    snprintf(fn_as, sizeof(fn_as), "d2_lora_proj_a_small_%s", suf);
    snprintf(fn_bs, sizeof(fn_bs), "d2_lora_add_b_small_%s", suf);
    snprintf(fn_at, sizeof(fn_at), "d2_lora_proj_a_tiled_%s", suf);
    snprintf(fn_bt, sizeof(fn_bt), "d2_lora_add_b_tiled_%s", suf);

    dory2_metal_pipe_t *p_as = NULL, *p_bs = NULL, *p_at = NULL, *p_bt = NULL;
    CHECK(dory2_metal_get_pipeline(mt, "lora", fn_as, 128u, &p_as) == DORY2_OK);
    CHECK(dory2_metal_get_pipeline(mt, "lora", fn_bs, 128u, &p_bs) == DORY2_OK);
    CHECK(dory2_metal_get_pipeline(mt, "lora", fn_at, 128u, &p_at) == DORY2_OK);
    CHECK(dory2_metal_get_pipeline(mt, "lora", fn_bt, 128u, &p_bt) == DORY2_OK);

    /* Deterministic synthetic inputs */
    uint16_t *x_f16 = (uint16_t *)malloc((size_t)M * K * sizeof(uint16_t));
    float    *x_f32 = (float *)malloc((size_t)M * K * sizeof(float));
    float    *a_f32 = (float *)malloc((size_t)rank * K * sizeof(float));
    float    *b_f32 = (float *)malloc((size_t)N * rank * sizeof(float));
    float    *y_init = (float *)malloc((size_t)M * N * sizeof(float));
    float    *y_ref  = (float *)malloc((size_t)M * N * sizeof(float));
    CHECK(x_f16 && x_f32 && a_f32 && b_f32 && y_init && y_ref);

    for (size_t i = 0u; i < (size_t)M * K; ++i) {
        float v = sinf((float)i * 0.037f) * 0.5f;
        x_f16[i] = dory2_f32_to_f16(v);
        x_f32[i] = dory2_f16_to_f32(x_f16[i]);
    }
    size_t elem_sz = (dt == DORY2_TYPE_F32) ? 4u : 2u;
    void *a_raw = malloc((size_t)rank * K * elem_sz);
    void *b_raw = malloc((size_t)N * rank * elem_sz);
    CHECK(a_raw && b_raw);

    for (size_t i = 0u; i < (size_t)rank * K; ++i) {
        float v = cosf((float)i * 0.053f) * 0.25f;
        if (dt == DORY2_TYPE_F32) { ((float *)a_raw)[i] = v; a_f32[i] = v; }
        else if (dt == DORY2_TYPE_F16) { uint16_t h = dory2_f32_to_f16(v); ((uint16_t *)a_raw)[i] = h; a_f32[i] = dory2_f16_to_f32(h); }
        else { uint16_t h = dory2_f32_to_bf16(v); ((uint16_t *)a_raw)[i] = h; a_f32[i] = dory2_bf16_to_f32(h); }
    }
    for (size_t i = 0u; i < (size_t)N * rank; ++i) {
        float v = sinf((float)i * 0.071f + 0.3f) * 0.25f;
        if (dt == DORY2_TYPE_F32) { ((float *)b_raw)[i] = v; b_f32[i] = v; }
        else if (dt == DORY2_TYPE_F16) { uint16_t h = dory2_f32_to_f16(v); ((uint16_t *)b_raw)[i] = h; b_f32[i] = dory2_f16_to_f32(h); }
        else { uint16_t h = dory2_f32_to_bf16(v); ((uint16_t *)b_raw)[i] = h; b_f32[i] = dory2_bf16_to_f32(h); }
    }
    for (size_t i = 0u; i < (size_t)M * N; ++i) {
        float v = cosf((float)i * 0.019f) * 0.25f;
        y_init[i] = out_f16 ? dory2_f16_to_f32(dory2_f32_to_f16(v)) : v;
    }

    /* CPU FP32 reference: Y_ref = Y_init + (scale * (X @ A^T)) @ B^T */
    float *mid_ref = (float *)calloc((size_t)M * rank, sizeof(float));
    CHECK(mid_ref != NULL);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t r = 0u; r < rank; ++r) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; ++k) acc += (double)x_f32[(size_t)m * K + k] * (double)a_f32[(size_t)r * K + k];
            mid_ref[(size_t)m * rank + r] = (float)(acc * (double)scale);
        }
        for (uint32_t o = 0u; o < N; ++o) {
            double acc = 0.0;
            for (uint32_t r = 0u; r < rank; ++r) acc += (double)mid_ref[(size_t)m * rank + r] * (double)b_f32[(size_t)o * rank + r];
            float yv = y_init[(size_t)m * N + o] + (float)acc;
            y_ref[(size_t)m * N + o] = out_f16 ? dory2_f16_to_f32(dory2_f32_to_f16(yv)) : yv;
        }
    }

    /* Allocate Metal buffers */
    size_t y_bytes = (size_t)M * N * (out_f16 ? 2u : 4u);
    dory2_metal_buf_t *bx = NULL, *ba = NULL, *bb = NULL, *bmid = NULL, *by_s = NULL, *by_t = NULL, *bdummy = NULL;
    CHECK(dory2_metal_buf_alloc(mt, (size_t)M * K * 2u, DORY2_MEM_SHARED, &bx) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(mt, (size_t)rank * K * elem_sz, DORY2_MEM_SHARED, &ba) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(mt, (size_t)N * rank * elem_sz, DORY2_MEM_SHARED, &bb) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(mt, (size_t)M * rank * 4u, DORY2_MEM_SHARED, &bmid) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(mt, y_bytes, DORY2_MEM_SHARED, &by_s) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(mt, y_bytes, DORY2_MEM_SHARED, &by_t) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(mt, 256u, DORY2_MEM_SHARED, &bdummy) == DORY2_OK);

    CHECK(dory2_metal_buf_write(bx, 0u, x_f16, (size_t)M * K * 2u) == DORY2_OK);
    CHECK(dory2_metal_buf_write(ba, 0u, a_raw, (size_t)rank * K * elem_sz) == DORY2_OK);
    CHECK(dory2_metal_buf_write(bb, 0u, b_raw, (size_t)N * rank * elem_sz) == DORY2_OK);
    if (out_f16) {
        uint16_t *yi16 = (uint16_t *)malloc((size_t)M * N * 2u);
        CHECK(yi16 != NULL);
        for (size_t i = 0u; i < (size_t)M * N; ++i) yi16[i] = dory2_f32_to_f16(y_init[i]);
        CHECK(dory2_metal_buf_write(by_s, 0u, yi16, y_bytes) == DORY2_OK);
        CHECK(dory2_metal_buf_write(by_t, 0u, yi16, y_bytes) == DORY2_OK);
        free(yi16);
    } else {
        CHECK(dory2_metal_buf_write(by_s, 0u, y_init, y_bytes) == DORY2_OK);
        CHECK(dory2_metal_buf_write(by_t, 0u, y_init, y_bytes) == DORY2_OK);
    }

    d2_sh_lora_args_t aa = { M, K, rank, rank, scale, 0u, 0u, 1u, 0u, 0u, 0u, 0u };
    d2_sh_lora_args_t ab = { M, K, N, rank, scale, 0u, 0u, 0u, out_f16 ? 1u : 0u, 0u, 0u, 0u };

    /* Dispatch _small_ path */
    dory2_metal_cmd_t *cmd = NULL;
    dory2_metal_enc_t *enc = NULL;
    CHECK(dory2_metal_cmd_begin(mt, &cmd) == DORY2_OK);
    CHECK(dory2_metal_cmd_begin_compute(cmd, false, &enc) == DORY2_OK);
    dory2_metal_enc_set_pipe(enc, p_as);
    dory2_metal_enc_set_buf(enc, 0, ba, 0);
    dory2_metal_enc_set_buf(enc, 1, bx, 0);
    dory2_metal_enc_set_buf(enc, 2, bdummy, 0);
    dory2_metal_enc_set_buf(enc, 3, bdummy, 0);
    dory2_metal_enc_set_buf(enc, 4, bmid, 0);
    dory2_metal_enc_set_bytes(enc, 5, &aa, sizeof(aa));
    dory2_metal_enc_dispatch(enc, dory2_d3((rank + 1u) / 2u, (M + 7u) / 8u, 1u), dory2_d3(128u, 1u, 1u));
    dory2_metal_enc_set_pipe(enc, p_bs);
    dory2_metal_enc_set_buf(enc, 0, bb, 0);
    dory2_metal_enc_set_buf(enc, 1, bmid, 0);
    dory2_metal_enc_set_buf(enc, 2, bdummy, 0);
    dory2_metal_enc_set_buf(enc, 3, by_s, 0);
    dory2_metal_enc_set_bytes(enc, 4, &ab, sizeof(ab));
    dory2_metal_enc_dispatch(enc, dory2_d3((N + 3u) / 4u, (M + 7u) / 8u, 1u), dory2_d3(128u, 1u, 1u));
    dory2_metal_enc_end(enc);
    CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
    CHECK(dory2_metal_cmd_error_status(cmd) == DORY2_OK);
    dory2_metal_cmd_release(cmd);

    /* Dispatch _tiled_ path */
    CHECK(dory2_metal_cmd_begin(mt, &cmd) == DORY2_OK);
    CHECK(dory2_metal_cmd_begin_compute(cmd, false, &enc) == DORY2_OK);
    dory2_metal_enc_set_pipe(enc, p_at);
    dory2_metal_enc_set_buf(enc, 0, ba, 0);
    dory2_metal_enc_set_buf(enc, 1, bx, 0);
    dory2_metal_enc_set_buf(enc, 2, bdummy, 0);
    dory2_metal_enc_set_buf(enc, 3, bdummy, 0);
    dory2_metal_enc_set_buf(enc, 4, bmid, 0);
    dory2_metal_enc_set_bytes(enc, 5, &aa, sizeof(aa));
    dory2_metal_enc_dispatch(enc, dory2_d3((rank + 31u) / 32u, (M + 31u) / 32u, 1u), dory2_d3(128u, 1u, 1u));
    dory2_metal_enc_set_pipe(enc, p_bt);
    dory2_metal_enc_set_buf(enc, 0, bb, 0);
    dory2_metal_enc_set_buf(enc, 1, bmid, 0);
    dory2_metal_enc_set_buf(enc, 2, bdummy, 0);
    dory2_metal_enc_set_buf(enc, 3, bdummy, 0);
    dory2_metal_enc_set_buf(enc, 4, by_t, 0);
    dory2_metal_enc_set_bytes(enc, 5, &ab, sizeof(ab));
    dory2_metal_enc_dispatch(enc, dory2_d3((N + 31u) / 32u, (M + 31u) / 32u, 1u), dory2_d3(128u, 1u, 1u));
    dory2_metal_enc_end(enc);
    CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
    CHECK(dory2_metal_cmd_error_status(cmd) == DORY2_OK);
    dory2_metal_cmd_release(cmd);

    /* Compare _tiled_ vs _small_ and vs CPU FP32 reference */
    float max_diff_small = 0.0f, max_diff_cpu = 0.0f;
    if (out_f16) {
        const uint16_t *ys = (const uint16_t *)dory2_metal_buf_ptr(by_s);
        const uint16_t *yt = (const uint16_t *)dory2_metal_buf_ptr(by_t);
        for (size_t i = 0u; i < (size_t)M * N; ++i) {
            float vs = dory2_f16_to_f32(ys[i]);
            float vt = dory2_f16_to_f32(yt[i]);
            float d1 = fabsf(vt - vs);
            float d2 = fabsf(vt - y_ref[i]);
            if (d1 > max_diff_small) max_diff_small = d1;
            if (d2 > max_diff_cpu) max_diff_cpu = d2;
        }
    } else {
        const float *ys = (const float *)dory2_metal_buf_ptr(by_s);
        const float *yt = (const float *)dory2_metal_buf_ptr(by_t);
        for (size_t i = 0u; i < (size_t)M * N; ++i) {
            float d1 = fabsf(yt[i] - ys[i]);
            float d2 = fabsf(yt[i] - y_ref[i]);
            if (d1 > max_diff_small) max_diff_small = d1;
            if (d2 > max_diff_cpu) max_diff_cpu = d2;
        }
    }
    const float tol = out_f16 ? 1.0e-3f : 1.0e-4f;
    if (!(max_diff_small < tol && max_diff_cpu < tol)) {
        fprintf(stderr, "FAIL Metal LoRA tiled M=%u N=%u K=%u r=%u dt=%s out_f16=%d: max_vs_small=%.6f max_vs_cpu=%.6f (tol=%.6f)\n",
                M, N, K, rank, suf, out_f16 ? 1 : 0, max_diff_small, max_diff_cpu, tol);
        exit(1);
    }
    printf("PASS: Metal LoRA _tiled_ vs _small_/CPU (M=%-3u N=%-4u K=%-4u r=%-2u %-4s out_f16=%d): max_vs_small=%.2e max_vs_cpu=%.2e\n",
           M, N, K, rank, suf, out_f16 ? 1 : 0, max_diff_small, max_diff_cpu);

    dory2_metal_buf_free(mt, bx); dory2_metal_buf_free(mt, ba); dory2_metal_buf_free(mt, bb);
    dory2_metal_buf_free(mt, bmid); dory2_metal_buf_free(mt, by_s); dory2_metal_buf_free(mt, by_t); dory2_metal_buf_free(mt, bdummy);
    free(x_f16); free(x_f32); free(a_f32); free(b_f32); free(y_init); free(y_ref); free(mid_ref); free(a_raw); free(b_raw);
}

int main(void) {
    test_startup_guard();

    dory2_metal_ctx_t *mt = NULL;
    CHECK(dory2_metal_init(&mt, 0u) == DORY2_OK);
    dory2_metal_compile_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.fast_math = true;
    opts.use_metal4_lang = true;
    CHECK(dory2_metal_compile_library_file(mt, "lora", "shaders/dory2_lora.metal", "shaders", &opts) == DORY2_OK);

    const uint32_t ms[4] = { 16u, 64u, 128u, 17u };
    const dory2_dtype_t dts[3] = { DORY2_TYPE_BF16, DORY2_TYPE_F16, DORY2_TYPE_F32 };
    for (int mi = 0; mi < 4; ++mi) {
        uint32_t M = ms[mi];
        uint32_t N = (M == 17u) ? 77u : 128u;
        uint32_t K = (M == 17u) ? 96u : 256u;
        uint32_t r = (M == 17u) ? 12u : 16u;
        for (int di = 0; di < 3; ++di) {
            run_metal_lora_case(mt, M, N, K, r, dts[di], false, 0.25f);
            run_metal_lora_case(mt, M, N, K, r, dts[di], true,  0.25f);
        }
    }

    dory2_metal_destroy(mt);
    printf("ALL test_lora_metal_parity PASSED\n");
    return 0;
}
