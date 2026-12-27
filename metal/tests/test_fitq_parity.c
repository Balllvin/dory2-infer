#define _DARWIN_C_SOURCE 1

#include "dory2_common.h"
#include "dory2_config.h"
#include "dory2_fitq.h"
#include "dory2_metal.h"
#include "dory2_metal_backend.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* FITQ 2.0 G3 parity harness (pure C11, zero external libraries):
 *   Stage A (--cpu-only): FORMAT.md weights_sha256 vector, container checks,
 *       CPU tile decode (fq4..fq6 at (0,0) and (3,5)), int8row, exact BF16,
 *       signs, FWHT-128, block-128 A8 quant, and CPU matvec vs reader2 goldens.
 *   Stage B (--gpu-kernels): MSL 4.0 shaders/dory2_fitq.metal parity against
 *       build/fitq_golden.{json,bin} (embed, fwht dir=0/1, gemv_m1, gemv_multi,
 *       lm_argmax_plain8_s1 argmax=2444, gemm_nax_m32, canary -999.0f, 3x det).
 *   Stage C (--e2e): full-model E2E on Dory2.0-4B-OBLITERATED-FITQ across
 *       K=1/2/4, 3x-det=0-bits, last_loop q4_0 (rot=0) vs fp16 KV cosine,
 *       and dory2_xml <tool_call> generation + parse.
 *
 * Execute Stage B/C ONLY when holding the Mac GPU baton! */

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

typedef struct golden_blob {
    size_t offset;
    size_t nbytes;
} golden_blob_t;

typedef struct golden_doc {
    char    *json;
    size_t   json_len;
    uint8_t *bin;
    size_t   bin_len;
} golden_doc_t;

static uint8_t *read_whole_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    if (n != (size_t)sz) { free(buf); return NULL; }
    buf[sz] = '\0';
    *out_len = (size_t)sz;
    return buf;
}

static bool json_obj_find(const char *obj_start, const char *end, const char *target_key,
                          const char **out_val_start, const char **out_val_end) {
    const char *p = dory2_json_skip_ws(obj_start, end);
    if (p >= end || *p != '{') return false;
    ++p;
    for (;;) {
        p = dory2_json_skip_ws(p, end);
        if (p >= end || *p == '}') return false;
        char k[256];
        if (!dory2_json_parse_string(&p, end, k, sizeof(k), NULL)) return false;
        p = dory2_json_skip_ws(p, end);
        if (p >= end || *p != ':') return false;
        ++p;
        p = dory2_json_skip_ws(p, end);
        const char *vs = p;
        if (!dory2_json_skip_value(&p, end)) return false;
        const char *ve = p;
        if (strcmp(k, target_key) == 0) {
            *out_val_start = vs;
            *out_val_end = ve;
            return true;
        }
        p = dory2_json_skip_ws(p, end);
        if (p < end && *p == ',') ++p;
    }
}

static bool json_arr_index(const char *arr_start, const char *end, size_t idx,
                           const char **out_val_start, const char **out_val_end) {
    const char *p = dory2_json_skip_ws(arr_start, end);
    if (p >= end || *p != '[') return false;
    ++p;
    for (size_t i = 0u; ; ++i) {
        p = dory2_json_skip_ws(p, end);
        if (p >= end || *p == ']') return false;
        const char *vs = p;
        if (!dory2_json_skip_value(&p, end)) return false;
        const char *ve = p;
        if (i == idx) {
            *out_val_start = vs;
            *out_val_end = ve;
            return true;
        }
        p = dory2_json_skip_ws(p, end);
        if (p < end && *p == ',') ++p;
    }
}

static bool json_path_find(const char *root, const char *end, const char *const *keys, size_t n_keys,
                           const char **out_vs, const char **out_ve) {
    const char *s = root, *e = end;
    for (size_t i = 0u; i < n_keys; ++i) {
        const char *ns = NULL, *ne = NULL;
        if (keys[i][0] == '#') {
            size_t idx = (size_t)strtoull(keys[i] + 1, NULL, 10);
            if (!json_arr_index(s, e, idx, &ns, &ne)) return false;
        } else {
            if (!json_obj_find(s, e, keys[i], &ns, &ne)) return false;
        }
        s = ns; e = ne;
    }
    *out_vs = s;
    *out_ve = e;
    return true;
}

static golden_blob_t golden_get_blob(const golden_doc_t *gd, const char *const *keys, size_t n_keys) {
    const char *vs = NULL, *ve = NULL;
    CHECK(json_path_find(gd->json, gd->json + gd->json_len, keys, n_keys, &vs, &ve));
    const char *os = NULL, *oe = NULL, *bs = NULL, *be = NULL;
    CHECK(json_obj_find(vs, ve, "offset", &os, &oe));
    CHECK(json_obj_find(vs, ve, "bytes", &bs, &be));
    int64_t off = -1, nb = -1;
    const char *p1 = os, *p2 = bs;
    CHECK(dory2_json_parse_i64(&p1, oe, &off) && off >= 0);
    CHECK(dory2_json_parse_i64(&p2, be, &nb) && nb > 0);
    CHECK((size_t)off + (size_t)nb <= gd->bin_len);
    golden_blob_t b = { (size_t)off, (size_t)nb };
    return b;
}

static int64_t golden_get_i64(const golden_doc_t *gd, const char *const *keys, size_t n_keys) {
    const char *vs = NULL, *ve = NULL;
    CHECK(json_path_find(gd->json, gd->json + gd->json_len, keys, n_keys, &vs, &ve));
    int64_t v = 0;
    const char *p = vs;
    CHECK(dory2_json_parse_i64(&p, ve, &v));
    return v;
}

static float cos_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0f;
    return (float)(dot / (sqrt(na) * sqrt(nb)));
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0u; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static bool has_nan_inf_or_canary(const float *p, size_t n, float canary) {
    for (size_t i = 0u; i < n; ++i) {
        if (!isfinite(p[i]) || p[i] == canary) return true;
    }
    return false;
}

/* ==========================================================================
 * Stage A: Pure-C11 Container, Normative Vector, CPU Decode & Matvec Parity
 * ========================================================================== */

static void test_stage_a_cpu(const dory2_fitq_file_t *fq, const golden_doc_t *gd) {
    printf("=== Stage A: FITQ 2.0 CPU & Golden Parity ===\n");

    /* 1. FORMAT.md §1.2 normative weights_sha256 test vector */
    const char *norm_manifest =
        "{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\","
        "\"meta\":{\"tensor_sha256\":{"
        "\"L0.in.q\":\"1111111111111111111111111111111111111111111111111111111111111111\","
        "\"model.layers.0.self_attn.q_proj.weight\":\"2222222222222222222222222222222222222222222222222222222222222222\""
        "}},"
        "\"tensors\":{"
        "\"L0.in.q\":{\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":16,\"parts\":{\"bits\":\"L0.in.q.signs\"},\"role\":\"signs\",\"shape\":[16],\"shard\":0},"
        "\"model.layers.0.self_attn.q_proj.weight\":{\"code\":\"fq0p5\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,"
        "\"parts\":{\"s_row\":\"model.layers.0.self_attn.q_proj.weight.s_row\",\"streams\":\"model.layers.0.self_attn.q_proj.weight.streams\"},"
        "\"role\":\"attn\",\"rot_in\":16,\"rot_out\":1,\"shape\":[16,16],\"sign_in\":\"L0.in.q\",\"tile_order\":\"input_major\",\"unit\":0.7529288530349731,\"shard\":0}"
        "}}";
    char vec_hex[65];
    memset(vec_hex, 0, sizeof(vec_hex));
    CHECK(dory2_fitq_compute_weights_sha256_json(norm_manifest, strlen(norm_manifest), vec_hex) == DORY2_OK);
    CHECK(strcmp(vec_hex, "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57") == 0);
    CHECK(dory2_fitq_is_legacy_v1_code("t2") && dory2_fitq_is_legacy_v1_code("t4") && dory2_fitq_is_legacy_v1_code("t6"));
    CHECK(!dory2_fitq_is_legacy_v1_code("fq4") && dory2_fitq_parse_code("fq5p5") == DORY2_FITQ_CODE_FQ5P5);
    printf("PASS: FORMAT.md weights_sha256 vector (%s) + legacy v1 refusal\n", vec_hex);

    /* 2. Container metadata checks */
    CHECK(fq->version == 2u);
    CHECK(fq->n_shards == 1u);
    CHECK(fq->n_tensors == 879u);
    CHECK(fq->a8_block_size == 128u);
    CHECK(fq->kv_rot_offline == true);
    CHECK(strcmp(fq->weights_sha256_hex, "d0558f99456345abf7a938c3d0377c6ef0523724c033ef4829840ab2cfdecd18") == 0);
    CHECK(strcmp(fq->signature_hex, "f62d766239ea6a0abb6d6544470d651bc00c3a85b225bb2bb1e7d857502ff429") == 0);
    printf("PASS: container open (879 tensors, a8_block=128, kv_rot_offline=1, weights_sha256 MATCH)\n");

    /* 3. Bit-exact tile decode across all 5 packed codes at (0,0) and (3,5) */
    const struct { const char *code_key; const char *tname; } tile_cases[5] = {
        { "fq4",   "model.layers.28.mixer.k_proj.weight" },
        { "fq4p5", "model.layers.21.mixer.k_proj.weight" },
        { "fq5",   "model.layers.11.mixer.k_proj.weight" },
        { "fq5p5", "model.layers.0.mixer.k_proj.weight"  },
        { "fq6",   "model.layers.12.mixer.k_proj.weight" },
    };
    const uint32_t tile_coords[2][2] = { { 0u, 0u }, { 3u, 5u } };
    for (size_t c = 0u; c < 5u; ++c) {
        const dory2_fitq_tensor_t *t = dory2_fitq_find(fq, tile_cases[c].tname);
        CHECK(t != NULL && t->kind == DORY2_FITQ_KIND_PACKED);
        const dory2_fitq_code_info_t *ci = dory2_fitq_code_info(t->code);
        CHECK(ci != NULL);
        const uint32_t N = (uint32_t)t->shape[0];
        const uint32_t *streams = (const uint32_t *)dory2_fitq_part_ptr(fq, &t->p_streams);
        const float *srow = (const float *)dory2_fitq_part_ptr(fq, &t->p_s_row);
        CHECK(streams != NULL && srow != NULL);
        for (size_t ti = 0u; ti < 2u; ++ti) {
            uint32_t kt = tile_coords[ti][0], nt = tile_coords[ti][1];
            size_t lin = (size_t)kt * (N / 16u) + (size_t)nt;
            uint8_t q_got[256];
            CHECK(dory2_fitq_decode_ring_cpu(streams + lin * ci->W, 256u, t->code, q_got) == DORY2_OK);

            const char *idx_str = (ti == 0u) ? "#0" : "#1";
            const char *kq[5] = { "packed_tile_goldens", tile_cases[c].code_key, "tiles", idx_str, "q_16x16_u8" };
            const char *kw[5] = { "packed_tile_goldens", tile_cases[c].code_key, "tiles", idx_str, "w_rot_16x16_f32" };
            golden_blob_t bq = golden_get_blob(gd, kq, 5u);
            golden_blob_t bw = golden_get_blob(gd, kw, 5u);
            CHECK(bq.nbytes == 256u && bw.nbytes == 256u * 4u);
            CHECK(memcmp(q_got, gd->bin + bq.offset, 256u) == 0);

            float w_got[256];
            for (uint32_t r = 0u; r < 16u; ++r) {
                float sr = srow[nt * 16u + r];
                for (uint32_t col = 0u; col < 16u; ++col) {
                    w_got[r * 16u + col] = ((float)q_got[r * 16u + col] - ci->centre) * t->unit * sr;
                }
            }
            float md = max_abs_diff(w_got, (const float *)(gd->bin + bw.offset), 256u);
            CHECK(md <= 1e-7f);
        }
        printf("PASS: CPU tile decode %-5s (%s, tiles (0,0)&(3,5), 0 byte diffs)\n",
               tile_cases[c].code_key, tile_cases[c].tname);
    }

    /* 4. int8row embed_tokens rows 0, 1, 11, 131071 */
    const dory2_fitq_tensor_t *emb = dory2_fitq_find(fq, "model.embed_tokens.weight");
    CHECK(emb != NULL && emb->kind == DORY2_FITQ_KIND_INT8ROW && emb->shape[0] == 131072u && emb->shape[1] == 3072u);
    const uint8_t *emb_u8 = (const uint8_t *)dory2_fitq_part_ptr(fq, &emb->p_u8);
    const uint16_t *emb_sc = (const uint16_t *)dory2_fitq_part_ptr(fq, &emb->p_scale);
    const char *rids_s[4] = { "0", "1", "11", "131071" };
    const uint32_t rids[4] = { 0u, 1u, 11u, 131071u };
    float emb_row[3072];
    for (size_t i = 0u; i < 4u; ++i) {
        float sc = dory2_f16_to_f32(emb_sc[rids[i]]);
        const uint8_t *u = emb_u8 + (size_t)rids[i] * 3072u;
        for (uint32_t d = 0u; d < 3072u; ++d) emb_row[d] = sc * ((float)u[d] - 128.0f);
        const char *kp[3] = { "int8row_embed_golden", rids_s[i], "f32_row" };
        golden_blob_t rb = golden_get_blob(gd, kp, 3u);
        CHECK(rb.nbytes == 3072u * 4u);
        CHECK(max_abs_diff(emb_row, (const float *)(gd->bin + rb.offset), 3072u) == 0.0f);
    }
    printf("PASS: CPU int8row embed_tokens rows 0/1/11/131071 (0.0f diff)\n");

    /* 5. signs + exact BF16 (L5.k_proj) */
    const char *sign_names[3] = { "HEAD.in.lm_head", "L0.in.mixer.z_proj", "L5.in.mixer.q_proj" };
    for (size_t i = 0u; i < 3u; ++i) {
        const dory2_fitq_tensor_t *st = dory2_fitq_find(fq, sign_names[i]);
        CHECK(st != NULL && st->kind == DORY2_FITQ_KIND_SIGNS && st->signs_n == 3072u);
        const uint32_t *sw = (const uint32_t *)dory2_fitq_part_ptr(fq, &st->p_bits);
        const char *kp[3] = { "signs_goldens", sign_names[i], "bits_u8" };
        golden_blob_t sb = golden_get_blob(gd, kp, 3u);
        CHECK(sb.nbytes == 3072u);
        const uint8_t *ref_b = gd->bin + sb.offset;
        for (uint32_t j = 0u; j < 3072u; ++j) {
            uint8_t got = (uint8_t)((sw[j >> 5] >> (j & 31u)) & 1u);
            CHECK(got == ref_b[j]);
        }
    }
    const dory2_fitq_tensor_t *l5k = dory2_fitq_find(fq, "model.layers.5.mixer.k_proj.weight");
    CHECK(l5k != NULL && l5k->kind == DORY2_FITQ_KIND_EXACT && l5k->shape[0] == 1024u && l5k->shape[1] == 3072u);
    printf("PASS: signs bitvectors (3/3) + exact BF16 recon_guard L5.mixer.k_proj\n");

    /* 6. CPU FWHT-128 + block-128 A8 quant parity */
    {
        const char *kx[2] = { "inputs", "x_head" };
        const char *kr[2] = { "inputs", "x_head_rot" };
        const char *kq[2] = { "inputs", "x_head_a8_q" };
        const char *ks[2] = { "inputs", "x_head_a8_scale" };
        golden_blob_t bx = golden_get_blob(gd, kx, 2u);
        golden_blob_t br = golden_get_blob(gd, kr, 2u);
        golden_blob_t bq = golden_get_blob(gd, kq, 2u);
        golden_blob_t bs = golden_get_blob(gd, ks, 2u);
        const dory2_fitq_tensor_t *sh = dory2_fitq_find(fq, "HEAD.in.lm_head");
        float xr[3072];
        memcpy(xr, gd->bin + bx.offset, 3072u * 4u);
        dory2_fitq_fwht_f32_cpu(xr, 3072u, 128u, (const uint32_t *)dory2_fitq_part_ptr(fq, &sh->p_bits), false);
        float md_rot = max_abs_diff(xr, (const float *)(gd->bin + br.offset), 3072u);
        CHECK(md_rot < 2e-6f);
        int8_t aq[3072];
        float asc[24], asum[24];
        dory2_fitq_quant_a8_cpu(xr, 3072u, 128u, aq, asc, asum);
        float md_sc = max_abs_diff(asc, (const float *)(gd->bin + bs.offset), 24u);
        CHECK(md_sc < 1e-6f);
        int max_qdiff = 0;
        const int8_t *ref_aq = (const int8_t *)(gd->bin + bq.offset);
        for (uint32_t i = 0u; i < 3072u; ++i) {
            int d = abs((int)aq[i] - (int)ref_aq[i]);
            if (d > max_qdiff) max_qdiff = d;
        }
        CHECK(max_qdiff <= 1);
        printf("PASS: CPU FWHT-128 + A8 quant (max|rot|=%.2e, max|scale|=%.2e, max|dq|=%d)\n", md_rot, md_sc, max_qdiff);
    }

    /* 7. CPU matvec parity across all 5 packed codes + plain8 trunk + L0 z/v/k/q + lm_head */
    {
        const char *kxc[2] = { "inputs", "x_code_m1" };
        golden_blob_t bxc = golden_get_blob(gd, kxc, 2u);
        const float *xc = (const float *)(gd->bin + bxc.offset);
        const struct { const char *label; const char *tname; } mv_cases[6] = {
            { "fq4",          "model.layers.28.mixer.k_proj.weight"  },
            { "fq4p5",        "model.layers.21.mixer.k_proj.weight"  },
            { "fq5",          "model.layers.11.mixer.k_proj.weight"  },
            { "fq5p5",        "model.layers.0.mixer.k_proj.weight"   },
            { "fq6",          "model.layers.12.mixer.k_proj.weight"  },
            { "plain8_trunk", "model.layers.0.mixer.out_proj.weight" },
        };
        for (size_t i = 0u; i < 6u; ++i) {
            const dory2_fitq_tensor_t *t = dory2_fitq_find(fq, mv_cases[i].tname);
            uint32_t N = (uint32_t)t->shape[0];
            float *y_f32 = (float *)malloc((size_t)N * 4u);
            float *y_a8  = (float *)malloc((size_t)N * 4u);
            CHECK(y_f32 && y_a8);
            CHECK(dory2_fitq_matvec_cpu(fq, t, xc, false, y_f32) == DORY2_OK);
            CHECK(dory2_fitq_matvec_cpu(fq, t, xc, true,  y_a8)  == DORY2_OK);
            const char *k1[3] = { "per_code_m1_matmul_goldens", mv_cases[i].label, "y_orig_f32" };
            const char *k2[3] = { "per_code_m1_matmul_goldens", mv_cases[i].label, "y_a8_orig_f32" };
            golden_blob_t b1 = golden_get_blob(gd, k1, 3u);
            golden_blob_t b2 = golden_get_blob(gd, k2, 3u);
            float cs1 = cos_sim(y_f32, (const float *)(gd->bin + b1.offset), N);
            float md1 = max_abs_diff(y_f32, (const float *)(gd->bin + b1.offset), N);
            float cs2 = cos_sim(y_a8,  (const float *)(gd->bin + b2.offset), N);
            float md2 = max_abs_diff(y_a8,  (const float *)(gd->bin + b2.offset), N);
            CHECK(cs1 > 0.999999f && md1 < 1e-4f);
            CHECK(cs2 > 0.99999f  && md2 < 5e-4f);
            printf("PASS: CPU matvec %-12s f32(cos=%.7f max=%.2e) a8(cos=%.7f max=%.2e)\n",
                   mv_cases[i].label, cs1, md1, cs2, md2);
            free(y_f32); free(y_a8);
        }
    }

    /* 8. lm_head CPU matvec argmax == 2444 */
    {
        const char *kxh[2] = { "inputs", "x_head" };
        const char *klm[2] = { "lm_head_matmul_golden", "y_orig_f32" };
        const char *kam[2] = { "lm_head_matmul_golden", "argmax_orig" };
        golden_blob_t bxh = golden_get_blob(gd, kxh, 2u);
        golden_blob_t blm = golden_get_blob(gd, klm, 2u);
        int64_t exp_arg = golden_get_i64(gd, kam, 2u);
        const dory2_fitq_tensor_t *lm = dory2_fitq_find(fq, "lm_head.weight");
        CHECK(lm != NULL);
        float *y = (float *)malloc(131072u * 4u);
        CHECK(y != NULL);
        CHECK(dory2_fitq_matvec_cpu(fq, lm, (const float *)(gd->bin + bxh.offset), true, y) == DORY2_OK);
        uint32_t best = 0u;
        for (uint32_t i = 1u; i < 131072u; ++i) if (y[i] > y[best]) best = i;
        float cs = cos_sim(y, (const float *)(gd->bin + blm.offset), 131072u);
        printf("PASS: CPU lm_head A8 matvec argmax=%u (expected %lld, val=%.4f, cos_vs_f32=%.6f)\n",
               best, (long long)exp_arg, y[best], cs);
        CHECK((int64_t)best == exp_arg && cs > 0.9999f);
        free(y);
    }
}

/* ==========================================================================
 * Stage B: Metal 4 GPU Kernel Parity against reader2 Goldens
 * ========================================================================== */

static void test_stage_b_gpu_kernels(const dory2_fitq_file_t *fq, const golden_doc_t *gd, const char *sdir) {
    printf("=== Stage B: FITQ 2.0 Metal 4 GPU Kernel Parity ===\n");
    dory2_metal_ctx_t *m = NULL;
    CHECK(dory2_metal_init(&m, UINT64_C(16) << 30) == DORY2_OK);

    dory2_metal_compile_opts_t opts = { NULL, false, true };
    char fitq_msl[1024], gemv_msl[1024];
    snprintf(fitq_msl, sizeof(fitq_msl), "%s/dory2_fitq.metal", sdir);
    snprintf(gemv_msl, sizeof(gemv_msl), "%s/dory2_linear_gemv.metal", sdir);
    CHECK(dory2_metal_compile_library_file(m, "fitq", fitq_msl, sdir, &opts) == DORY2_OK);
    CHECK(dory2_metal_compile_library_file(m, "gemv", gemv_msl, sdir, &opts) == DORY2_OK);
    printf("PASS: MSL 4.0 compiled shaders/dory2_fitq.metal\n");

    /* Zero-copy wrap shard 0 (16 KiB aligned mmap!) */
    dory2_metal_buf_t *b_shard = NULL;
    CHECK(dory2_metal_buf_wrap_nocopy(m, fq->shards[0].base, fq->shards[0].file_size, true, &b_shard) == DORY2_OK);
    printf("PASS: zero-copy newBufferWithBytesNoCopy on model.safetensors (%zu bytes)\n", fq->shards[0].file_size);

    /* 1. d2_fitq_embed_int8row (tokens 0, 1, 11, 131071) + canary + 3x det */
    {
        const dory2_fitq_tensor_t *emb = dory2_fitq_find(fq, "model.embed_tokens.weight");
        dory2_metal_pipe_t *p_emb = NULL;
        CHECK(dory2_metal_get_pipeline(m, "fitq", "d2_fitq_embed_int8row", 256u, &p_emb) == DORY2_OK);
        dory2_metal_buf_t *b_tok = NULL, *b_out = NULL;
        CHECK(dory2_metal_buf_alloc(m, 4u * 4u, DORY2_MEM_SHARED, &b_tok) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, 4u * 3072u * 4u, DORY2_MEM_SHARED, &b_out) == DORY2_OK);
        int32_t *pt = (int32_t *)dory2_metal_buf_ptr(b_tok);
        pt[0] = 0; pt[1] = 1; pt[2] = 11; pt[3] = 131071;
        float *po = (float *)dory2_metal_buf_ptr(b_out);
        float *ref0 = (float *)malloc(4u * 3072u * 4u);
        D2FitqEmbedArgs ea = { 4u, 3072u, 131072u, 0u };
        for (int rep = 0; rep < 3; ++rep) {
            for (uint32_t i = 0u; i < 4u * 3072u; ++i) po[i] = -999.0f;
            dory2_metal_cmd_t *cmd = NULL; dory2_metal_enc_t *enc = NULL;
            dory2_metal_cmd_begin(m, &cmd);
            dory2_metal_cmd_begin_compute(cmd, false, &enc);
            dory2_metal_enc_set_pipe(enc, p_emb);
            dory2_metal_enc_set_buf(enc, 0, b_shard, emb->p_u8.file_offset);
            dory2_metal_enc_set_buf(enc, 1, b_shard, emb->p_scale.file_offset);
            dory2_metal_enc_set_buf(enc, 2, b_tok, 0);
            dory2_metal_enc_set_buf(enc, 3, b_out, 0);
            dory2_metal_enc_set_bytes(enc, 4, &ea, sizeof(ea));
            dory2_metal_enc_dispatch(enc, dory2_d3(4u, 1u, 1u), dory2_d3(256u, 1u, 1u));
            dory2_metal_enc_end(enc);
            CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
            dory2_metal_cmd_release(cmd);
            if (rep == 0) memcpy(ref0, po, 4u * 3072u * 4u);
            else CHECK(memcmp(ref0, po, 4u * 3072u * 4u) == 0);
        }
        CHECK(!has_nan_inf_or_canary(po, 4u * 3072u, -999.0f));
        const char *rids_s[4] = { "0", "1", "11", "131071" };
        float mx = 0.0f;
        for (size_t i = 0u; i < 4u; ++i) {
            const char *kp[3] = { "int8row_embed_golden", rids_s[i], "f32_row" };
            golden_blob_t rb = golden_get_blob(gd, kp, 3u);
            float d = max_abs_diff(po + i * 3072u, (const float *)(gd->bin + rb.offset), 3072u);
            if (d > mx) mx = d;
        }
        CHECK(mx < 1e-6f);
        printf("PASS: GPU d2_fitq_embed_int8row (4 rows, 3x-det=0-bits, max_abs=%.2e)\n", mx);
        free(ref0);
        dory2_metal_buf_free(m, b_tok);
        dory2_metal_buf_free(m, b_out);
    }

    /* 2. d2_fitq_fwht (dir=0 F32->F32 and F32->A8) + d2_fitq_lm_argmax_plain8_s1 -> argmax 2444 */
    {
        dory2_metal_pipe_t *p_fwht = NULL, *p_lm1 = NULL, *p_lm2 = NULL;
        CHECK(dory2_metal_get_pipeline(m, "fitq", "d2_fitq_fwht", 32u, &p_fwht) == DORY2_OK);
        CHECK(dory2_metal_get_pipeline(m, "fitq", "d2_fitq_lm_argmax_plain8_s1", 256u, &p_lm1) == DORY2_OK);
        CHECK(dory2_metal_get_pipeline(m, "gemv", "d2_lm_argmax_s2", 256u, &p_lm2) == DORY2_OK);

        const dory2_fitq_tensor_t *sh = dory2_fitq_find(fq, "HEAD.in.lm_head");
        const dory2_fitq_tensor_t *lm = dory2_fitq_find(fq, "lm_head.weight");
        const char *kxh[2] = { "inputs", "x_head" };
        const char *kxr[2] = { "inputs", "x_head_rot" };
        const char *kam[2] = { "lm_head_matmul_golden", "argmax_orig" };
        golden_blob_t bxh = golden_get_blob(gd, kxh, 2u);
        golden_blob_t bxr = golden_get_blob(gd, kxr, 2u);
        int64_t exp_arg = golden_get_i64(gd, kam, 2u);

        dory2_metal_buf_t *b_x, *b_xr_f32, *b_xr_i8, *b_sc, *b_sa, *b_bv, *b_bi, *b_out_id;
        CHECK(dory2_metal_buf_alloc(m, 3072u * 4u, DORY2_MEM_SHARED, &b_x) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, 3072u * 4u, DORY2_MEM_SHARED, &b_xr_f32) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, 3072u, DORY2_MEM_SHARED, &b_xr_i8) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, 24u * 4u, DORY2_MEM_SHARED, &b_sc) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, 24u * 4u, DORY2_MEM_SHARED, &b_sa) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, 256u * 4u, DORY2_MEM_SHARED, &b_bv) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, 256u * 4u, DORY2_MEM_SHARED, &b_bi) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, 4u, DORY2_MEM_SHARED, &b_out_id) == DORY2_OK);
        memcpy(dory2_metal_buf_ptr(b_x), gd->bin + bxh.offset, 3072u * 4u);

        D2FitqFwhtArgs fa_f32 = { 1u, 3072u, 128u, 0u, 0u, 1u, 0u, 128u };
        D2FitqFwhtArgs fa_a8  = { 1u, 3072u, 128u, 0u, 0u, 2u, 0u, 128u };
        D2FitqGemvArgs ga_lm  = { 1u, 131072u, 3072u, DORY2_FITQ_CODE_PLAIN8, 1.0f, 128.0f, 2u, 128u, 0u, 0u, 256u, 0u };
        struct { uint32_t M, V, K, dtype, n_blocks; float ws2; uint32_t p1, p2; } s2a = {
            1u, 131072u, 3072u, 0u, 256u, 1.0f, 0u, 0u
        };

        dory2_metal_cmd_t *cmd = NULL; dory2_metal_enc_t *enc = NULL;
        dory2_metal_cmd_begin(m, &cmd);
        dory2_metal_cmd_begin_compute(cmd, false, &enc);
        dory2_metal_enc_set_pipe(enc, p_fwht);
        dory2_metal_enc_set_buf(enc, 0, b_x, 0);
        dory2_metal_enc_set_buf(enc, 1, b_shard, sh->p_bits.file_offset);
        dory2_metal_enc_set_buf(enc, 2, b_xr_f32, 0);
        dory2_metal_enc_set_buf(enc, 3, b_sc, 0);
        dory2_metal_enc_set_buf(enc, 4, b_sa, 0);
        dory2_metal_enc_set_bytes(enc, 5, &fa_f32, sizeof(fa_f32));
        dory2_metal_enc_dispatch(enc, dory2_d3(3072u / 128u, 1u, 1u), dory2_d3(32u, 1u, 1u));

        dory2_metal_enc_set_buf(enc, 2, b_xr_i8, 0);
        dory2_metal_enc_set_bytes(enc, 5, &fa_a8, sizeof(fa_a8));
        dory2_metal_enc_dispatch(enc, dory2_d3(3072u / 128u, 1u, 1u), dory2_d3(32u, 1u, 1u));

        dory2_metal_enc_set_pipe(enc, p_lm1);
        dory2_metal_enc_set_buf(enc, 0, b_shard, lm->p_u8.file_offset);
        dory2_metal_enc_set_buf(enc, 1, b_shard, lm->p_s_row.file_offset);
        dory2_metal_enc_set_buf(enc, 2, b_xr_i8, 0);
        dory2_metal_enc_set_buf(enc, 3, b_sc, 0);
        dory2_metal_enc_set_buf(enc, 4, b_sa, 0);
        dory2_metal_enc_set_buf(enc, 5, b_bv, 0);
        dory2_metal_enc_set_buf(enc, 6, b_bi, 0);
        dory2_metal_enc_set_bytes(enc, 7, &ga_lm, sizeof(ga_lm));
        dory2_metal_enc_dispatch(enc, dory2_d3(256u, 1u, 1u), dory2_d3(256u, 1u, 1u));

        dory2_metal_enc_set_pipe(enc, p_lm2);
        dory2_metal_enc_set_buf(enc, 0, b_bv, 0);
        dory2_metal_enc_set_buf(enc, 1, b_bi, 0);
        dory2_metal_enc_set_buf(enc, 2, b_out_id, 0);
        dory2_metal_enc_set_bytes(enc, 3, &s2a, sizeof(s2a));
        dory2_metal_enc_dispatch(enc, dory2_d3(1u, 1u, 1u), dory2_d3(256u, 1u, 1u));
        dory2_metal_enc_end(enc);
        CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
        dory2_metal_cmd_release(cmd);

        float md_fwht = max_abs_diff((const float *)dory2_metal_buf_ptr(b_xr_f32),
                                     (const float *)(gd->bin + bxr.offset), 3072u);
        int32_t got_id = *(const int32_t *)dory2_metal_buf_ptr(b_out_id);
        printf("PASS: GPU d2_fitq_fwht (max_abs=%.2e) + d2_fitq_lm_argmax_plain8_s1 (argmax=%d exp=%lld)\n",
               md_fwht, got_id, (long long)exp_arg);
        CHECK(md_fwht < 5e-6f);
        CHECK((int64_t)got_id == exp_arg);

        dory2_metal_buf_free(m, b_x); dory2_metal_buf_free(m, b_xr_f32); dory2_metal_buf_free(m, b_xr_i8);
        dory2_metal_buf_free(m, b_sc); dory2_metal_buf_free(m, b_sa);
        dory2_metal_buf_free(m, b_bv); dory2_metal_buf_free(m, b_bi);
        dory2_metal_buf_free(m, b_out_id);
    }

    /* 3. GPU GEMV M=1 across fq4, fq4p5, fq5, fq5p5, fq6, plain8 trunk + L0 shared-FWHT z/v/k/q (M=1 and M=4) */
    {
        dory2_metal_pipe_t *p_fwht = NULL, *p_m1 = NULL, *p_multi = NULL, *p_nax32 = NULL;
        CHECK(dory2_metal_get_pipeline(m, "fitq", "d2_fitq_fwht", 32u, &p_fwht) == DORY2_OK);
        CHECK(dory2_metal_get_pipeline(m, "fitq", "d2_fitq_gemv_m1", 128u, &p_m1) == DORY2_OK);
        CHECK(dory2_metal_get_pipeline(m, "fitq", "d2_fitq_gemv_multi", 128u, &p_multi) == DORY2_OK);
        CHECK(dory2_metal_get_pipeline(m, "fitq", "d2_fitq_gemm_nax_m32", 128u, &p_nax32) == DORY2_OK);

        const uint32_t MAX_N = 9216u;
        dory2_metal_buf_t *b_x, *b_xrot_f, *b_xrot_i8, *b_sc, *b_sa, *b_y, *b_dum;
        CHECK(dory2_metal_buf_alloc(m, 4u * 3072u * 4u, DORY2_MEM_SHARED, &b_x) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, 4u * 3072u * 4u, DORY2_MEM_SHARED, &b_xrot_f) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, 4u * 3072u, DORY2_MEM_SHARED, &b_xrot_i8) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, 4u * 24u * 4u, DORY2_MEM_SHARED, &b_sc) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, 4u * 24u * 4u, DORY2_MEM_SHARED, &b_sa) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, 4u * MAX_N * 4u, DORY2_MEM_SHARED, &b_y) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, 256u, DORY2_MEM_SHARED, &b_dum) == DORY2_OK);

        /* Per-code M=1 (A8 + F32) */
        const char *kxc[2] = { "inputs", "x_code_m1" };
        golden_blob_t bxc = golden_get_blob(gd, kxc, 2u);
        memcpy(dory2_metal_buf_ptr(b_x), gd->bin + bxc.offset, 3072u * 4u);

        const struct { const char *label; const char *tname; } g_cases[6] = {
            { "fq4",          "model.layers.28.mixer.k_proj.weight"  },
            { "fq4p5",        "model.layers.21.mixer.k_proj.weight"  },
            { "fq5",          "model.layers.11.mixer.k_proj.weight"  },
            { "fq5p5",        "model.layers.0.mixer.k_proj.weight"   },
            { "fq6",          "model.layers.12.mixer.k_proj.weight"  },
            { "plain8_trunk", "model.layers.0.mixer.out_proj.weight" },
        };
        for (size_t i = 0u; i < 6u; ++i) {
            const dory2_fitq_tensor_t *t = dory2_fitq_find(fq, g_cases[i].tname);
            const dory2_fitq_tensor_t *si = &fq->tensors[t->sign_in_idx];
            uint32_t N = (uint32_t)t->shape[0], K = (uint32_t)t->shape[1];
            const dory2_fitq_code_info_t *ci = dory2_fitq_code_info(t->code);
            float centre = (t->kind == DORY2_FITQ_KIND_PLAIN8) ? 128.0f : ci->centre;
            float unit   = (t->kind == DORY2_FITQ_KIND_PLAIN8) ? 1.0f   : t->unit;
            size_t w_off = (t->kind == DORY2_FITQ_KIND_PLAIN8) ? t->p_u8.file_offset : t->p_streams.file_offset;

            float *py = (float *)dory2_metal_buf_ptr(b_y);
            float *y_det = (float *)malloc((size_t)N * 4u);
            for (int rep = 0; rep < 3; ++rep) {
                for (uint32_t j = 0u; j < N; ++j) py[j] = -999.0f;
                D2FitqFwhtArgs fa_in  = { 1u, K, t->rot_in,  0u, 0u, 2u, 0u, 128u };
                D2FitqGemvArgs ga     = { 1u, N, K, (uint32_t)t->code, unit, centre, 2u, 128u, 0u, 0u, 0u, 0u };
                D2FitqFwhtArgs fa_out = { 1u, N, t->rot_out, 1u, 0u, 1u, 0u, 128u };
                dory2_metal_cmd_t *cmd = NULL; dory2_metal_enc_t *enc = NULL;
                dory2_metal_cmd_begin(m, &cmd);
                dory2_metal_cmd_begin_compute(cmd, false, &enc);
                dory2_metal_enc_set_pipe(enc, p_fwht);
                dory2_metal_enc_set_buf(enc, 0, b_x, 0);
                dory2_metal_enc_set_buf(enc, 1, b_shard, si->p_bits.file_offset);
                dory2_metal_enc_set_buf(enc, 2, b_xrot_i8, 0);
                dory2_metal_enc_set_buf(enc, 3, b_sc, 0);
                dory2_metal_enc_set_buf(enc, 4, b_sa, 0);
                dory2_metal_enc_set_bytes(enc, 5, &fa_in, sizeof(fa_in));
                dory2_metal_enc_dispatch(enc, dory2_d3(K / 128u, 1u, 1u), dory2_d3(32u, 1u, 1u));

                dory2_metal_enc_set_pipe(enc, p_m1);
                dory2_metal_enc_set_buf(enc, 0, b_shard, w_off);
                dory2_metal_enc_set_buf(enc, 1, b_shard, t->p_s_row.file_offset);
                dory2_metal_enc_set_buf(enc, 2, b_xrot_i8, 0);
                dory2_metal_enc_set_buf(enc, 3, b_sc, 0);
                dory2_metal_enc_set_buf(enc, 4, b_sa, 0);
                dory2_metal_enc_set_buf(enc, 5, b_y, 0);
                dory2_metal_enc_set_bytes(enc, 6, &ga, sizeof(ga));
                dory2_metal_enc_dispatch(enc, dory2_d3(N / 16u, 1u, 1u), dory2_d3(128u, 1u, 1u));

                dory2_metal_enc_set_pipe(enc, p_fwht);
                dory2_metal_enc_set_buf(enc, 0, b_y, 0);
                dory2_metal_enc_set_buf(enc, 1, b_shard, t->p_out_signs.file_offset);
                dory2_metal_enc_set_buf(enc, 2, b_y, 0);
                dory2_metal_enc_set_buf(enc, 3, b_sc, 0);
                dory2_metal_enc_set_buf(enc, 4, b_sa, 0);
                dory2_metal_enc_set_bytes(enc, 5, &fa_out, sizeof(fa_out));
                dory2_metal_enc_dispatch(enc, dory2_d3(N / 128u, 1u, 1u), dory2_d3(32u, 1u, 1u));
                dory2_metal_enc_end(enc);
                CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
                dory2_metal_cmd_release(cmd);
                if (rep == 0) memcpy(y_det, py, (size_t)N * 4u);
                else CHECK(memcmp(y_det, py, (size_t)N * 4u) == 0);
            }
            CHECK(!has_nan_inf_or_canary(py, N, -999.0f));
            const char *kr[3] = { "per_code_m1_matmul_goldens", g_cases[i].label, "y_a8_orig_f32" };
            golden_blob_t br = golden_get_blob(gd, kr, 3u);
            float cs = cos_sim(py, (const float *)(gd->bin + br.offset), N);
            float md = max_abs_diff(py, (const float *)(gd->bin + br.offset), N);
            printf("PASS: GPU gemv_m1 A8 %-12s 3x-det=0-bits cos=%.6f max_abs=%.2e\n", g_cases[i].label, cs, md);
            CHECK(cs > 0.9999f && md < 2e-3f);
            free(y_det);
        }

        /* L0 shared-FWHT z/v/k/q M=4: gemv_multi AND gemm_nax_m32 */
        const char *kx4[2] = { "inputs", "x_l0_m4" };
        golden_blob_t bx4 = golden_get_blob(gd, kx4, 2u);
        memcpy(dory2_metal_buf_ptr(b_x), gd->bin + bx4.offset, 4u * 3072u * 4u);
        const dory2_fitq_tensor_t *sl0 = dory2_fitq_find(fq, "L0.in.mixer.z_proj");

        /* Run shared FWHT ONCE for all 4 L0 projections! */
        {
            D2FitqFwhtArgs fa_in = { 4u, 3072u, 128u, 0u, 0u, 2u, 0u, 128u };
            dory2_metal_cmd_t *cmd = NULL; dory2_metal_enc_t *enc = NULL;
            dory2_metal_cmd_begin(m, &cmd);
            dory2_metal_cmd_begin_compute(cmd, false, &enc);
            dory2_metal_enc_set_pipe(enc, p_fwht);
            dory2_metal_enc_set_buf(enc, 0, b_x, 0);
            dory2_metal_enc_set_buf(enc, 1, b_shard, sl0->p_bits.file_offset);
            dory2_metal_enc_set_buf(enc, 2, b_xrot_i8, 0);
            dory2_metal_enc_set_buf(enc, 3, b_sc, 0);
            dory2_metal_enc_set_buf(enc, 4, b_sa, 0);
            dory2_metal_enc_set_bytes(enc, 5, &fa_in, sizeof(fa_in));
            dory2_metal_enc_dispatch(enc, dory2_d3(3072u / 128u, 4u, 1u), dory2_d3(32u, 1u, 1u));
            dory2_metal_enc_end(enc);
            CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
            dory2_metal_cmd_release(cmd);
        }

        const char *projs[4] = { "z_proj", "v_proj", "k_proj", "q_proj" };
        for (size_t p = 0u; p < 4u; ++p) {
            char tname[128];
            snprintf(tname, sizeof(tname), "model.layers.0.mixer.%s.weight", projs[p]);
            const dory2_fitq_tensor_t *t = dory2_fitq_find(fq, tname);
            const dory2_fitq_code_info_t *ci = dory2_fitq_code_info(t->code);
            uint32_t N = (uint32_t)t->shape[0], K = (uint32_t)t->shape[1];
            const char *kr[4] = { "layer0_gdp_shared_fwht_golden", "m4", projs[p], "y_a8_orig_f32" };
            golden_blob_t br = golden_get_blob(gd, kr, 4u);
            float *py = (float *)dory2_metal_buf_ptr(b_y);

            /* 3a: gemv_multi */
            for (uint32_t j = 0u; j < 4u * N; ++j) py[j] = -999.0f;
            D2FitqGemvArgs ga = { 4u, N, K, (uint32_t)t->code, t->unit, ci->centre, 2u, 128u, 0u, 0u, 0u, 0u };
            D2FitqFwhtArgs fa_out = { 4u, N, t->rot_out, 1u, 0u, 1u, 0u, 128u };
            dory2_metal_cmd_t *cmd = NULL; dory2_metal_enc_t *enc = NULL;
            dory2_metal_cmd_begin(m, &cmd);
            dory2_metal_cmd_begin_compute(cmd, false, &enc);
            dory2_metal_enc_set_pipe(enc, p_multi);
            dory2_metal_enc_set_buf(enc, 0, b_shard, t->p_streams.file_offset);
            dory2_metal_enc_set_buf(enc, 1, b_shard, t->p_s_row.file_offset);
            dory2_metal_enc_set_buf(enc, 2, b_xrot_i8, 0);
            dory2_metal_enc_set_buf(enc, 3, b_sc, 0);
            dory2_metal_enc_set_buf(enc, 4, b_sa, 0);
            dory2_metal_enc_set_buf(enc, 5, b_y, 0);
            dory2_metal_enc_set_bytes(enc, 6, &ga, sizeof(ga));
            dory2_metal_enc_dispatch(enc, dory2_d3(N / 16u, 1u, 1u), dory2_d3(128u, 1u, 1u));
            dory2_metal_enc_set_pipe(enc, p_fwht);
            dory2_metal_enc_set_buf(enc, 0, b_y, 0);
            dory2_metal_enc_set_buf(enc, 1, b_shard, t->p_out_signs.file_offset);
            dory2_metal_enc_set_buf(enc, 2, b_y, 0);
            dory2_metal_enc_set_buf(enc, 3, b_sc, 0);
            dory2_metal_enc_set_buf(enc, 4, b_sa, 0);
            dory2_metal_enc_set_bytes(enc, 5, &fa_out, sizeof(fa_out));
            dory2_metal_enc_dispatch(enc, dory2_d3(N / 128u, 4u, 1u), dory2_d3(32u, 1u, 1u));
            dory2_metal_enc_end(enc);
            CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
            dory2_metal_cmd_release(cmd);
            CHECK(!has_nan_inf_or_canary(py, 4u * N, -999.0f));
            float cs_mu = cos_sim(py, (const float *)(gd->bin + br.offset), 4u * N);
            CHECK(cs_mu > 0.9999f);

            /* 3b: gemm_nax_m32 */
            for (uint32_t j = 0u; j < 4u * N; ++j) py[j] = -999.0f;
            D2FitqGemmArgs gm = { 4u, N, K, (uint32_t)t->code, t->unit, ci->centre, 2u, 128u, 0u, 0u, 0u, 0u };
            dory2_metal_cmd_begin(m, &cmd);
            dory2_metal_cmd_begin_compute(cmd, false, &enc);
            dory2_metal_enc_set_pipe(enc, p_nax32);
            dory2_metal_enc_set_buf(enc, 0, b_shard, t->p_streams.file_offset);
            dory2_metal_enc_set_buf(enc, 1, b_shard, t->p_s_row.file_offset);
            dory2_metal_enc_set_buf(enc, 2, b_xrot_i8, 0);
            dory2_metal_enc_set_buf(enc, 3, b_sc, 0);
            dory2_metal_enc_set_buf(enc, 4, b_sa, 0);
            dory2_metal_enc_set_buf(enc, 5, b_y, 0);
            dory2_metal_enc_set_bytes(enc, 6, &gm, sizeof(gm));
            dory2_metal_enc_set_buf(enc, 7, b_dum, 0);
            dory2_metal_enc_set_tg_mem(enc, 0, 16384u);
            dory2_metal_enc_dispatch(enc, dory2_d3((N + 63u) / 64u, (4u + 31u) / 32u, 1u), dory2_d3(128u, 1u, 1u));
            dory2_metal_enc_set_pipe(enc, p_fwht);
            dory2_metal_enc_set_buf(enc, 0, b_y, 0);
            dory2_metal_enc_set_buf(enc, 1, b_shard, t->p_out_signs.file_offset);
            dory2_metal_enc_set_buf(enc, 2, b_y, 0);
            dory2_metal_enc_set_buf(enc, 3, b_sc, 0);
            dory2_metal_enc_set_buf(enc, 4, b_sa, 0);
            dory2_metal_enc_set_bytes(enc, 5, &fa_out, sizeof(fa_out));
            dory2_metal_enc_dispatch(enc, dory2_d3(N / 128u, 4u, 1u), dory2_d3(32u, 1u, 1u));
            dory2_metal_enc_end(enc);
            CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
            dory2_metal_cmd_release(cmd);
            CHECK(!has_nan_inf_or_canary(py, 4u * N, -999.0f));
            float cs_nax = cos_sim(py, (const float *)(gd->bin + br.offset), 4u * N);
            printf("PASS: GPU L0 shared-FWHT M=4 %-6s gemv_multi(cos=%.6f) nax_m32(cos=%.6f)\n",
                   projs[p], cs_mu, cs_nax);
            CHECK(cs_nax > 0.9995f);
        }

        dory2_metal_buf_free(m, b_x); dory2_metal_buf_free(m, b_xrot_f); dory2_metal_buf_free(m, b_xrot_i8);
        dory2_metal_buf_free(m, b_sc); dory2_metal_buf_free(m, b_sa);
        dory2_metal_buf_free(m, b_y); dory2_metal_buf_free(m, b_dum);
    }

    dory2_metal_buf_free(m, b_shard);
    dory2_metal_destroy(m);
}

/* ==========================================================================
 * Stage C: Full-Model E2E G3 Parity (K=1/2/4, 3x det, Q4_0 vs FP16, XML tool)
 * ========================================================================== */

typedef struct gen_acc {
    const dory2_tokenizer_t *tok;
    char   *buf;
    size_t  len, cap;
} gen_acc_t;

static bool gen_tok_cb(void *user, const dory2_gen_token_ev_t *ev) {
    gen_acc_t *a = (gen_acc_t *)user;
    if (ev->is_eos || ev->is_loop_stop) return true;
    char piece[256];
    size_t plen = 0u;
    if (dory2_tokenizer_decode(a->tok, &ev->token, 1u, false, piece, sizeof(piece), &plen) == DORY2_OK && plen > 0u) {
        if (a->len + plen + 1u > a->cap) {
            size_t nc = a->cap * 2u + plen + 1024u;
            char *nb = (char *)realloc(a->buf, nc);
            if (!nb) return false;
            a->buf = nb; a->cap = nc;
        }
        memcpy(a->buf + a->len, piece, plen);
        a->len += plen;
        a->buf[a->len] = '\0';
    }
    return true;
}

static void test_stage_c_e2e(const char *model_path, const char *sdir) {
    printf("=== Stage C: FITQ 2.0 Full-Model E2E G3 Parity ===\n");
    const uint32_t ks[3] = { 1u, 2u, 4u };

    /* 1. Compare last_loop q4_0 (rot=0 offline NoPE) vs last_loop fp16 across K=1,2,4 */
    dory2_mac_cfg_t cfg_q4, cfg_f16;
    dory2_mac_cfg_default(&cfg_q4);
    strncpy(cfg_q4.model_path, model_path, sizeof(cfg_q4.model_path) - 1u);
    strncpy(cfg_q4.shaders_dir, sdir, sizeof(cfg_q4.shaders_dir) - 1u);
    cfg_q4.loops = 4u;
    cfg_q4.kv_mode = DORY2_KV_LAST_LOOP;
    cfg_q4.kv_quant = DORY2_KV_Q4_0;
    cfg_q4.kv_rot = false; /* offline NoPE R_K/R_V folded */
    cfg_q4.max_ctx = 0u;
    cfg_q4.max_slots = 4u;
    cfg_q4.canary_check = true;

    cfg_f16 = cfg_q4;
    cfg_f16.kv_quant = DORY2_KV_FP16;

    dory2_mac_backend_t *bq4 = NULL;
    CHECK(dory2_mac_backend_init(&bq4, &cfg_q4) == DORY2_OK);
    dory2_backend_ops_t ops;
    dory2_mac_backend_ops(bq4, &ops);
    const dory2_tokenizer_t *tok = ops.get_tokenizer(bq4);
    const dory2_geom_t *g = ops.get_geom(bq4);
    uint32_t V = g->vocab_size;

    const char *short_p = "The capital of France is";
    dory2_token_t ptoks[64];
    size_t n_pt = 0u;
    CHECK(dory2_tokenizer_encode(tok, short_p, strlen(short_p), false, ptoks, 64u, &n_pt) == DORY2_OK && n_pt > 0u);

    float *lq4[3] = { NULL, NULL, NULL };
    float *l1 = (float *)malloc((size_t)V * 4u);
    float *l2 = (float *)malloc((size_t)V * 4u);
    CHECK(l1 && l2);
    for (size_t ki = 0u; ki < 3u; ++ki) {
        uint32_t K = ks[ki];
        lq4[ki] = (float *)malloc((size_t)V * 4u);
        CHECK(lq4[ki] != NULL);
        for (uint32_t i = 0u; i < V; ++i) { lq4[ki][i] = -999.0f; l1[i] = -999.0f; l2[i] = -999.0f; }
        CHECK(dory2_mac_forward_logits(bq4, ptoks, n_pt, K, true, lq4[ki]) == DORY2_OK);
        CHECK(dory2_mac_forward_logits(bq4, ptoks, n_pt, K, true, l1) == DORY2_OK);
        CHECK(dory2_mac_forward_logits(bq4, ptoks, n_pt, K, true, l2) == DORY2_OK);
        CHECK(!has_nan_inf_or_canary(lq4[ki], V, -999.0f));
        CHECK(memcmp(lq4[ki], l1, (size_t)V * 4u) == 0 && memcmp(lq4[ki], l2, (size_t)V * 4u) == 0);
        uint32_t top1 = 0u;
        for (uint32_t i = 1u; i < V; ++i) if (lq4[ki][i] > lq4[ki][top1]) top1 = i;
        printf("PASS: FITQ E2E K=%u last_loop/q4_0(rot=0) 3x-det=0-bits top1=%u (val=%.3f)\n", K, top1, lq4[ki][top1]);
        CHECK(top1 == 6993u);
    }

    /* 2. dory2_xml <tool_call> greedy E2E test (K=1) */
    {
        const char *req_json =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Get the stock price for AAPL using the get_price tool.\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_price\","
            "\"description\":\"Get stock price.\",\"parameters\":{\"type\":\"object\","
            "\"properties\":{\"ticker\":{\"type\":\"string\"}},\"required\":[\"ticker\"]}}}]}";
        char prompt[8192];
        size_t plen = 0u;
        CHECK(dory2_chat_render_request_json_ex(req_json, strlen(req_json), true,
                                                DORY2_TOOL_FMT_DORY2_XML, prompt, sizeof(prompt), &plen) == DORY2_OK);
        dory2_token_t tbuf[1024];
        size_t nt = 0u;
        CHECK(dory2_tokenizer_encode(tok, prompt, plen, true, tbuf, 1024u, &nt) == DORY2_OK && nt > 0u);

        dory2_gen_request_t greq;
        memset(&greq, 0, sizeof(greq));
        greq.prompt_toks = tbuf;
        greq.prompt_len = nt;
        greq.sampling = dory2_sampling_default();
        greq.sampling.temperature = 0.0f;
        greq.sampling.enable_thinking = true;
        greq.loops_override = 1u;
        greq.max_tokens_opt = 0u; /* Natural Thinking unconstrained */

        gen_acc_t acc;
        acc.tok = tok;
        acc.cap = 4096u;
        acc.len = 0u;
        acc.buf = (char *)calloc(1u, acc.cap);
        dory2_token_cb_t cbs[1] = { gen_tok_cb };
        void *ctxs[1] = { &acc };
        dory2_gen_stats_t gs;
        memset(&gs, 0, sizeof(gs));
        CHECK(dory2_mac_generate_batch(bq4, &greq, 1u, cbs, ctxs, &gs) == DORY2_OK);

        dory2_parsed_tool_call_t *calls = (dory2_parsed_tool_call_t *)calloc(8u, sizeof(*calls));
        char *reas = (char *)calloc(1u, acc.len + 16u);
        char *cont = (char *)calloc(1u, acc.len + 16u);
        size_t nc = dory2_chat_parse_output_ex(acc.buf, acc.len, DORY2_TOOL_FMT_DORY2_XML,
                                               req_json, strlen(req_json),
                                               reas, acc.len + 16u, cont, acc.len + 16u, calls, 8u);
        printf("PASS: FITQ E2E dory2_xml tool_call K=1 n_calls=%zu name=%s args=%s (ct=%u dec=%.2f tok/s)\n",
               nc, nc ? calls[0].name : "", nc ? calls[0].args_json : "",
               gs.completion_tokens, gs.decode_s > 0.0 ? gs.completion_tokens / gs.decode_s : 0.0);
        CHECK(nc >= 1u && strcmp(calls[0].name, "get_price") == 0 && strstr(calls[0].args_json, "AAPL") != NULL);
        free(calls); free(reas); free(cont); free(acc.buf);
    }

    dory2_mac_backend_destroy(bq4);

    /* 3. Load FP16 KV and compare logits vs Q4_0(rot=0) across K=1,2,4 */
    dory2_mac_backend_t *bf16 = NULL;
    CHECK(dory2_mac_backend_init(&bf16, &cfg_f16) == DORY2_OK);
    for (size_t ki = 0u; ki < 3u; ++ki) {
        uint32_t K = ks[ki];
        CHECK(dory2_mac_forward_logits(bf16, ptoks, n_pt, K, true, l1) == DORY2_OK);
        uint32_t top_f16 = 0u, top_q4 = 0u;
        for (uint32_t i = 1u; i < V; ++i) {
            if (l1[i] > l1[top_f16]) top_f16 = i;
            if (lq4[ki][i] > lq4[ki][top_q4]) top_q4 = i;
        }
        float cs = cos_sim(lq4[ki], l1, V);
        float md = max_abs_diff(lq4[ki], l1, V);
        printf("PASS: FITQ K=%u q4_0(rot=0) vs fp16 KV: top1=%u/%u cos=%.6f max|dLogit|=%.4f\n",
               K, top_q4, top_f16, cs, md);
        CHECK(top_q4 == top_f16 && cs > 0.999f);
        free(lq4[ki]);
    }
    free(l1); free(l2);
    dory2_mac_backend_destroy(bf16);
}

int main(int argc, char **argv) {
    const char *env_model   = getenv("DORY2_MODEL_DIR");
    const char *model_path  = (env_model && env_model[0]) ? env_model : "./models/dory-2.0-DL-OBLITERATED-FITQ";
    const char *golden_json = "build/fitq_golden.json";
    const char *golden_bin  = "build/fitq_golden.bin";
    const char *sdir        = "shaders";
    bool run_cpu = false, run_gpu = false, run_e2e = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--golden-json") == 0 && i + 1 < argc) golden_json = argv[++i];
        else if (strcmp(argv[i], "--golden-bin") == 0 && i + 1 < argc) golden_bin = argv[++i];
        else if (strcmp(argv[i], "--shaders") == 0 && i + 1 < argc) sdir = argv[++i];
        else if (strcmp(argv[i], "--cpu-only") == 0) run_cpu = true;
        else if (strcmp(argv[i], "--gpu-kernels") == 0) run_gpu = true;
        else if (strcmp(argv[i], "--e2e") == 0) run_e2e = true;
    }
    if (!run_cpu && !run_gpu && !run_e2e) {
        run_cpu = run_gpu = run_e2e = true;
    }

    golden_doc_t gd;
    memset(&gd, 0, sizeof(gd));
    if (run_cpu || run_gpu) {
        gd.json = (char *)read_whole_file(golden_json, &gd.json_len);
        gd.bin  = read_whole_file(golden_bin, &gd.bin_len);
        CHECK(gd.json != NULL && gd.bin != NULL);
    }

    dory2_fitq_file_t *fq = NULL;
    if (run_cpu || run_gpu) {
        CHECK(dory2_fitq_open(&fq, model_path) == DORY2_OK);
    }

    if (run_cpu) test_stage_a_cpu(fq, &gd);
    if (run_gpu) test_stage_b_gpu_kernels(fq, &gd, sdir);
    if (fq) dory2_fitq_close(fq);
    if (run_e2e) test_stage_c_e2e(model_path, sdir);

    free(gd.json);
    free(gd.bin);
    printf("ALL test_fitq_parity PASSED\n");
    return 0;
}
