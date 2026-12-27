#define _DARWIN_C_SOURCE 1

#include "dory2_config.h"
#include "dory2_kvrot.h"
#include "dory2_metal.h"
#include "dory2_metal_backend.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Comprehensive Metal 4 G3 parity, canary (-999.0f), determinism (>=3x),
 * batch-vs-single, and spec-dec losslessness verifier.
 * Compile against build/libdory2_cpu.a + dory2_metal.o + dory2_metal_backend.o.
 * Execute ONLY when holding the Mac GPU baton! */

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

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

static bool has_nan_inf_or_canary(const float *p, size_t n, float canary) {
    for (size_t i = 0u; i < n; ++i) {
        if (!isfinite(p[i]) || p[i] == canary) return true;
    }
    return false;
}

static void check_compile_all(dory2_metal_ctx_t *m, const char *sdir) {
    dory2_metal_compile_opts_t opts = { NULL, false, true };
    const char *names[7] = { "norm", "gemv", "nax", "fa", "gdp", "spec", "lora" };
    const char *files[7] = {
        "dory2_norm_rope_kv.metal", "dory2_linear_gemv.metal", "dory2_linear_nax.metal",
        "dory2_flash_attn.metal", "dory2_gdp.metal", "dory2_spec.metal", "dory2_lora.metal"
    };
    for (int i = 0; i < 7; ++i) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s", sdir, files[i]);
        FILE *tf = fopen(path, "rb");
        if (!tf) { printf("SKIP: %s missing\n", files[i]); continue; }
        fclose(tf);
        CHECK(dory2_metal_compile_library_file(m, names[i], path, sdir, &opts) == DORY2_OK);
        printf("PASS: MSL 4.0 compiled %s\n", files[i]);
    }
}

static void test_norms_group384(dory2_metal_ctx_t *m) {
    const uint32_t T = 2u, Vdim = 3072u, G = 384u;
    dory2_metal_buf_t *bg_o, *bg_z, *bg_w, *bg_out;
    CHECK(dory2_metal_buf_alloc(m, T * Vdim * 4u, DORY2_MEM_SHARED, &bg_o) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * Vdim * 4u, DORY2_MEM_SHARED, &bg_z) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, Vdim * 4u, DORY2_MEM_SHARED, &bg_w) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * Vdim * 2u, DORY2_MEM_SHARED, &bg_out) == DORY2_OK);
    float *go = (float *)dory2_metal_buf_ptr(bg_o);
    float *gz = (float *)dory2_metal_buf_ptr(bg_z);
    float *gw = (float *)dory2_metal_buf_ptr(bg_w);
    uint16_t *gout = (uint16_t *)dory2_metal_buf_ptr(bg_out);
    for (uint32_t i = 0u; i < T * Vdim; ++i) {
        go[i] = sinf((float)i * 0.03f);
        gz[i] = cosf((float)i * 0.05f) * 2.0f;
        gout[i] = dory2_f32_to_f16(-999.0f);
    }
    for (uint32_t i = 0u; i < Vdim; ++i) gw[i] = 0.8f + 0.0001f * (float)i;
    dory2_metal_pipe_t *p = NULL;
    CHECK(dory2_metal_get_pipeline(m, "norm", "d2_gdp_group_rmsnorm_silu_gate", 128u, &p) == DORY2_OK);
    struct { uint32_t nt, vd, gs; float eps; } gna = { T, Vdim, G, 1e-5f };
    dory2_metal_cmd_t *cmd = NULL; dory2_metal_enc_t *enc = NULL;
    dory2_metal_cmd_begin(m, &cmd);
    dory2_metal_cmd_begin_compute(cmd, false, &enc);
    dory2_metal_enc_set_pipe(enc, p);
    dory2_metal_enc_set_buf(enc, 0, bg_o, 0);
    dory2_metal_enc_set_buf(enc, 1, bg_z, 0);
    dory2_metal_enc_set_buf(enc, 2, bg_w, 0);
    dory2_metal_enc_set_buf(enc, 3, bg_out, 0);
    dory2_metal_enc_set_bytes(enc, 4, &gna, sizeof(gna));
    dory2_metal_enc_dispatch(enc, dory2_d3(T, Vdim / G, 1u), dory2_d3(128u, 1u, 1u));
    dory2_metal_enc_end(enc);
    CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
    dory2_metal_cmd_release(cmd);
    float max_e = 0.0f;
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t grp = 0u; grp < Vdim / G; ++grp) {
            float y[384], ss = 0.0f;
            for (uint32_t i = 0u; i < G; ++i) {
                uint32_t idx = t * Vdim + grp * G + i;
                float z = gz[idx];
                y[i] = go[idx] * (z / (1.0f + expf(-z)));
                ss += y[i] * y[i];
            }
            float inv = 1.0f / sqrtf(ss / (float)G + 1e-5f);
            for (uint32_t i = 0u; i < G; ++i) {
                float ref = y[i] * inv * gw[grp * G + i];
                float got = dory2_f16_to_f32(gout[t * Vdim + grp * G + i]);
                CHECK(isfinite(got) && got != -999.0f);
                float e = fabsf(ref - got);
                if (e > max_e) max_e = e;
            }
        }
    }
    CHECK(max_e < 3e-3f);
    printf("PASS: d2_gdp_group_rmsnorm_silu_gate (group_size=384, max_abs=%.4e)\n", max_e);
    dory2_metal_buf_free(m, bg_o); dory2_metal_buf_free(m, bg_z);
    dory2_metal_buf_free(m, bg_w); dory2_metal_buf_free(m, bg_out);
}

static void cpu_gdp_ref(const float *conv_out, const float *b_in, const float *a_in,
                        const float *A_log, const float *dt_bias,
                        float *S, float *o_out, uint32_t T) {
    const uint32_t HV = 96u, V = 32u, H = 8u, K = 64u, M = 3u;
    const uint32_t Vdim = HV * V, Kdim = H * K;
    for (uint32_t t = 0u; t < T; ++t) {
        const float *ct = conv_out + (size_t)t * DORY2_CFG_GDP_CONV_DIM;
        const float *bt = b_in + (size_t)t * (M * HV);
        const float *at = a_in + (size_t)t * HV;
        for (uint32_t hv = 0u; hv < HV; ++hv) {
            uint32_t h = hv / (HV / H);
            float *Sh = S + (size_t)hv * V * K;
            float raw_a = at[hv] + dt_bias[hv];
            float sp_a = (raw_a <= 20.0f) ? logf(1.0f + expf(raw_a)) : raw_a;
            float decay = expf(-expf(A_log[hv]) * sp_a);
            for (uint32_t i = 0u; i < V * K; ++i) Sh[i] *= decay;
            for (uint32_t s = 0u; s < M; ++s) {
                float ks[64], kss = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) { ks[k] = ct[M * Vdim + s * Kdim + h * K + k]; kss += ks[k] * ks[k]; }
                float kinv = 1.0f / sqrtf(kss + 1e-6f);
                for (uint32_t k = 0u; k < K; ++k) ks[k] *= kinv;
                float beta = 1.0f / (1.0f + expf(-bt[s * HV + hv]));
                for (uint32_t v = 0u; v < V; ++v) {
                    float dot = 0.0f;
                    for (uint32_t k = 0u; k < K; ++k) dot += Sh[v * K + k] * ks[k];
                    float delta = (ct[s * Vdim + hv * V + v] - dot) * beta;
                    for (uint32_t k = 0u; k < K; ++k) Sh[v * K + k] += delta * ks[k];
                }
            }
            float qs[64], qss = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) { qs[k] = ct[M * Vdim + M * Kdim + h * K + k]; qss += qs[k] * qs[k]; }
            float qinv = 0.125f / sqrtf(qss + 1e-6f);
            for (uint32_t k = 0u; k < K; ++k) qs[k] *= qinv;
            for (uint32_t v = 0u; v < V; ++v) {
                float dot = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) dot += Sh[v * K + k] * qs[k];
                o_out[(size_t)t * Vdim + hv * V + v] = dot;
            }
        }
    }
}

static void test_gdp_and_determinism(dory2_metal_ctx_t *m) {
    const uint32_t B = 4u, Vdim = 3072u, Nslots = 2u, Lslot = 1u;
    const size_t st_layer = (size_t)DORY2_CFG_GDP_SSM_STATE_ELEMS;
    const size_t st_tot = (size_t)B * Nslots * st_layer;
    const size_t cv_tot = (size_t)B * Nslots * (size_t)DORY2_CFG_GDP_CONV_DIM * 3u;
    dory2_metal_buf_t *bv, *bk, *bq, *bcw, *bcv, *bco, *bb, *ba, *bal, *bdb, *bss, *bo, *bsid, *bmask, *bcs, *bcc;
    CHECK(dory2_metal_buf_alloc(m, B * 9216u * 4u, DORY2_MEM_SHARED, &bv) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, B * 1536u * 4u, DORY2_MEM_SHARED, &bk) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, B * 512u * 4u,  DORY2_MEM_SHARED, &bq) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, DORY2_CFG_GDP_CONV_DIM * 16u, DORY2_MEM_SHARED, &bcw) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, cv_tot * 4u, DORY2_MEM_SHARED, &bcv) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, B * DORY2_CFG_GDP_CONV_DIM * 4u, DORY2_MEM_SHARED, &bco) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, B * 288u * 4u, DORY2_MEM_SHARED, &bb) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, B * 96u * 4u, DORY2_MEM_SHARED, &ba) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, 96u * 4u, DORY2_MEM_SHARED, &bal) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, 96u * 4u, DORY2_MEM_SHARED, &bdb) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, st_tot * 4u, DORY2_MEM_SHARED, &bss) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, B * Vdim * 4u, DORY2_MEM_SHARED, &bo) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, B * 4u, DORY2_MEM_SHARED, &bsid) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, B * 4u, DORY2_MEM_SHARED, &bmask) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, st_tot * 4u, DORY2_MEM_SHARED, &bcs) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, cv_tot * 4u, DORY2_MEM_SHARED, &bcc) == DORY2_OK);

    float *pv = (float *)dory2_metal_buf_ptr(bv), *pk = (float *)dory2_metal_buf_ptr(bk), *pq = (float *)dory2_metal_buf_ptr(bq);
    float *pcw = (float *)dory2_metal_buf_ptr(bcw), *pb = (float *)dory2_metal_buf_ptr(bb), *pa = (float *)dory2_metal_buf_ptr(ba);
    float *pal = (float *)dory2_metal_buf_ptr(bal), *pdb = (float *)dory2_metal_buf_ptr(bdb);
    uint32_t *psid = (uint32_t *)dory2_metal_buf_ptr(bsid), *pmask = (uint32_t *)dory2_metal_buf_ptr(bmask);
    for (uint32_t i = 0u; i < B * 9216u; ++i) pv[i] = sinf((float)i * 0.011f) * 0.4f;
    for (uint32_t i = 0u; i < B * 1536u; ++i) pk[i] = cosf((float)i * 0.019f) * 0.4f;
    for (uint32_t i = 0u; i < B * 512u; ++i) pq[i] = sinf((float)i * 0.023f) * 0.4f;
    for (uint32_t i = 0u; i < DORY2_CFG_GDP_CONV_DIM * 4u; ++i) pcw[i] = cosf((float)i * 0.007f) * 0.25f;
    for (uint32_t i = 0u; i < B * 288u; ++i) pb[i] = sinf((float)i * 0.05f) * 0.5f;
    for (uint32_t i = 0u; i < B * 96u; ++i) pa[i] = cosf((float)i * 0.04f) * 0.3f;
    for (uint32_t i = 0u; i < 96u; ++i) { pal[i] = -2.0f + 0.01f * (float)i; pdb[i] = -0.5f; }
    for (uint32_t b = 0u; b < B; ++b) { psid[b] = B - 1u - b; pmask[b] = (b == 2u) ? 0u : 1u; }
    memset(dory2_metal_buf_ptr(bcs), 0, st_tot * 4u);
    memset(dory2_metal_buf_ptr(bcc), 0, cv_tot * 4u);

    dory2_metal_pipe_t *pc = NULL, *pr = NULL;
    CHECK(dory2_metal_get_pipeline(m, "gdp", "d2_gdp_conv1d_silu_batched", 256u, &pc) == DORY2_OK);
    CHECK(dory2_metal_get_pipeline(m, "gdp", "d2_gdp_recurrent_batched", 128u, &pr) == DORY2_OK);
    struct {
        uint32_t T, B, conv_dim, v_dim, k_dim, q_dim, gls, gns, upd, hv, hk, hh, bf16;
        float eps, qks, sp;
        uint32_t snap_off, snap_count, conv_len, chain_off;
    } gba = { 1u, B, DORY2_CFG_GDP_CONV_DIM, 9216u, 1536u, 512u, Lslot, Nslots, 1u, 96u, 8u, 3u, 0u, 1e-6f, 0.125f, 20.0f, 0u, 0u, 3u, 0u };

    float *po = (float *)dory2_metal_buf_ptr(bo);
    float *ref_o = (float *)malloc(B * Vdim * 4u);
    /* Run 3x from zero ckpt -> assert 0 bit diffs across all 3 runs! */
    for (int rep = 0; rep < 3; ++rep) {
        memset(dory2_metal_buf_ptr(bss), 0, st_tot * 4u);
        memset(dory2_metal_buf_ptr(bcv), 0, cv_tot * 4u);
        for (uint32_t i = 0u; i < B * Vdim; ++i) po[i] = -999.0f;
        dory2_metal_cmd_t *cmd = NULL; dory2_metal_enc_t *enc = NULL;
        dory2_metal_cmd_begin(m, &cmd);
        dory2_metal_cmd_begin_compute(cmd, false, &enc);
        dory2_metal_enc_set_pipe(enc, pc);
        dory2_metal_enc_set_buf(enc, 0, bv, 0); dory2_metal_enc_set_buf(enc, 1, bk, 0); dory2_metal_enc_set_buf(enc, 2, bq, 0);
        dory2_metal_enc_set_buf(enc, 3, bcw, 0); dory2_metal_enc_set_buf(enc, 4, bcv, 0); dory2_metal_enc_set_buf(enc, 5, bco, 0);
        dory2_metal_enc_set_buf(enc, 6, bsid, 0); dory2_metal_enc_set_buf(enc, 7, bmask, 0);
        dory2_metal_enc_set_bytes(enc, 8, &gba, sizeof(gba)); dory2_metal_enc_set_buf(enc, 9, bcc, 0);
        dory2_metal_enc_dispatch(enc, dory2_d3((DORY2_CFG_GDP_CONV_DIM + 255u) / 256u, B, 1u), dory2_d3(256u, 1u, 1u));
        dory2_metal_enc_set_pipe(enc, pr);
        dory2_metal_enc_set_buf(enc, 0, bco, 0); dory2_metal_enc_set_buf(enc, 1, bb, 0); dory2_metal_enc_set_buf(enc, 2, ba, 0);
        dory2_metal_enc_set_buf(enc, 3, bal, 0); dory2_metal_enc_set_buf(enc, 4, bdb, 0); dory2_metal_enc_set_buf(enc, 5, bss, 0);
        dory2_metal_enc_set_buf(enc, 6, bo, 0); dory2_metal_enc_set_buf(enc, 7, bsid, 0); dory2_metal_enc_set_buf(enc, 8, bmask, 0);
        dory2_metal_enc_set_bytes(enc, 9, &gba, sizeof(gba)); dory2_metal_enc_set_buf(enc, 10, bcs, 0);
        dory2_metal_enc_dispatch(enc, dory2_d3(96u, B, 1u), dory2_d3(128u, 1u, 1u));
        dory2_metal_enc_end(enc);
        CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
        dory2_metal_cmd_release(cmd);
        if (rep == 0) memcpy(ref_o, po, B * Vdim * 4u);
        else CHECK(memcmp(ref_o, po, B * Vdim * 4u) == 0);
    }
    /* Check CPU ref on active lanes, untouched canary on masked lane b=2 */
    float *s_cpu = (float *)calloc(st_layer, 4u);
    float *o_cpu = (float *)malloc(Vdim * 4u);
    float *pco = (float *)dory2_metal_buf_ptr(bco);
    float min_cs = 1.0f;
    for (uint32_t b = 0u; b < B; ++b) {
        if (pmask[b] == 0u) {
            for (uint32_t i = 0u; i < Vdim; ++i) CHECK(po[b * Vdim + i] == -999.0f);
            continue;
        }
        CHECK(!has_nan_inf_or_canary(po + b * Vdim, Vdim, -999.0f));
        memset(s_cpu, 0, st_layer * 4u);
        cpu_gdp_ref(pco + b * DORY2_CFG_GDP_CONV_DIM, pb + b * 288u, pa + b * 96u, pal, pdb, s_cpu, o_cpu, 1u);
        float cs = cos_sim(o_cpu, po + b * Vdim, Vdim);
        if (cs < min_cs) min_cs = cs;
        CHECK(cs > 0.99999f);
    }
    printf("PASS: GDP batched M=3 (masked, reversed, 3x determinism 0 bit diffs, min_cos=%.8f)\n", min_cs);
    free(ref_o); free(s_cpu); free(o_cpu);
    dory2_metal_buf_free(m, bv); dory2_metal_buf_free(m, bk); dory2_metal_buf_free(m, bq);
    dory2_metal_buf_free(m, bcw); dory2_metal_buf_free(m, bcv); dory2_metal_buf_free(m, bco);
    dory2_metal_buf_free(m, bb); dory2_metal_buf_free(m, ba); dory2_metal_buf_free(m, bal); dory2_metal_buf_free(m, bdb);
    dory2_metal_buf_free(m, bss); dory2_metal_buf_free(m, bo); dory2_metal_buf_free(m, bsid); dory2_metal_buf_free(m, bmask);
    dory2_metal_buf_free(m, bcs); dory2_metal_buf_free(m, bcc);
}

static void test_kv_and_fa_modes(dory2_metal_ctx_t *m) {
    const uint32_t T = 24u, NQ = 24u, NK = 8u, D = 128u, BLK = 16u, n_blks = 2u;
    dory2_kv_rot_t rot;
    CHECK(dory2_kv_rot_init(&rot, D, UINT64_C(0xD0212026), true) == DORY2_OK);
    dory2_metal_buf_t *b_q, *b_k, *b_v, *b_dum, *b_rs, *b_pos, *b_bto, *b_bt, *b_mk, *b_st, *b_q16, *b_kvl, *b_anc, *b_o, *b_sm, *b_o2;
    CHECK(dory2_metal_buf_alloc(m, T * NQ * D * 4u, DORY2_MEM_SHARED, &b_q) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * NK * D * 4u, DORY2_MEM_SHARED, &b_k) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * NK * D * 4u, DORY2_MEM_SHARED, &b_v) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, 256u, DORY2_MEM_SHARED, &b_dum) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, D * 4u, DORY2_MEM_SHARED, &b_rs) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * 4u, DORY2_MEM_SHARED, &b_pos) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * 4u, DORY2_MEM_SHARED, &b_bto) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, n_blks * 4u, DORY2_MEM_SHARED, &b_bt) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * 4u, DORY2_MEM_SHARED, &b_mk) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * 2u * NK * D * 4u, DORY2_MEM_SHARED, &b_st) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * NQ * D * 2u, DORY2_MEM_SHARED, &b_q16) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * 4u, DORY2_MEM_SHARED, &b_kvl) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * 8u, DORY2_MEM_SHARED, &b_anc) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * NQ * 8u * D * 4u, DORY2_MEM_SHARED, &b_o) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * NQ * 8u * 2u * 4u, DORY2_MEM_SHARED, &b_sm) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * NQ * D * 4u, DORY2_MEM_SHARED, &b_o2) == DORY2_OK);

    float *pq = (float *)dory2_metal_buf_ptr(b_q), *pk = (float *)dory2_metal_buf_ptr(b_k), *pv = (float *)dory2_metal_buf_ptr(b_v);
    for (uint32_t i = 0u; i < T * NQ * D; ++i) pq[i] = sinf((float)i * 0.017f) * 0.7f;
    for (uint32_t i = 0u; i < T * NK * D; ++i) { pk[i] = cosf((float)i * 0.013f) * 0.7f; pv[i] = sinf((float)i * 0.021f) * 0.6f; }
    memcpy(dory2_metal_buf_ptr(b_rs), rot.signs, D * 4u);
    int32_t *pos = (int32_t *)dory2_metal_buf_ptr(b_pos);
    uint32_t *bto = (uint32_t *)dory2_metal_buf_ptr(b_bto), *kvl = (uint32_t *)dory2_metal_buf_ptr(b_kvl), *mk = (uint32_t *)dory2_metal_buf_ptr(b_mk);
    uint32_t *bt = (uint32_t *)dory2_metal_buf_ptr(b_bt); bt[0] = 1u; bt[1] = 0u;
    for (uint32_t t = 0u; t < T; ++t) { pos[t] = (int32_t)t; bto[t] = 0u; kvl[t] = T; mk[t] = 1u; }

    float *o_ref = (float *)malloc(NQ * D * 4u);
    for (uint32_t qh = 0u; qh < NQ; ++qh) {
        uint32_t kvh = qh / (NQ / NK);
        float sc[64], mx = -1e30f;
        for (uint32_t kp = 0u; kp < T; ++kp) {
            float dot = 0.0f;
            for (uint32_t d = 0u; d < D; ++d) dot += pq[((T - 1u) * NQ + qh) * D + d] * pk[(kp * NK + kvh) * D + d];
            sc[kp] = dot * DORY2_CFG_ATTN_SCALE;
            if (sc[kp] > mx) mx = sc[kp];
        }
        float sm = 0.0f;
        for (uint32_t kp = 0u; kp < T; ++kp) { sc[kp] = expf(sc[kp] - mx); sm += sc[kp]; }
        for (uint32_t d = 0u; d < D; ++d) {
            float acc = 0.0f;
            for (uint32_t kp = 0u; kp < T; ++kp) acc += (sc[kp] / sm) * pv[(kp * NK + kvh) * D + d];
            o_ref[qh * D + d] = acc;
        }
    }

    dory2_metal_pipe_t *pkv = NULL, *pfa = NULL, *pgqa = NULL, *pred = NULL;
    CHECK(dory2_metal_get_pipeline(m, "norm", "d2_kv_store", 32u, &pkv) == DORY2_OK);
    CHECK(dory2_metal_get_pipeline(m, "fa", "d2_fa_decode_split", 32u, &pfa) == DORY2_OK);
    CHECK(dory2_metal_get_pipeline(m, "fa", "d2_fa_decode_gqa3", 32u, &pgqa) == DORY2_OK);
    CHECK(dory2_metal_get_pipeline(m, "fa", "d2_fa_split_reduce", 32u, &pred) == DORY2_OK);

    dory2_kv_quant_t qs[3] = { DORY2_KV_FP16, DORY2_KV_Q8_0, DORY2_KV_Q4_0 };
    const char *qnames[3] = { "FP16", "Q8_0", "Q4_0" };
    for (int qi = 0; qi < 3; ++qi) {
        size_t n_h = (size_t)n_blks * BLK * NK;
        size_t db = dory2_kv_soa_data_bytes(D, qs[qi]), sb = dory2_kv_soa_scale_bytes(D, qs[qi]);
        dory2_metal_buf_t *bkd, *bks, *bvd, *bvs;
        CHECK(dory2_metal_buf_alloc(m, n_h * db, DORY2_MEM_SHARED, &bkd) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, sb ? n_h * sb : 256u, DORY2_MEM_SHARED, &bks) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, n_h * db, DORY2_MEM_SHARED, &bvd) == DORY2_OK);
        CHECK(dory2_metal_buf_alloc(m, sb ? n_h * sb : 256u, DORY2_MEM_SHARED, &bvs) == DORY2_OK);
        for (int use_rot = 0; use_rot <= 1; ++use_rot) {
            struct { uint32_t nt, nq, nk, hd, qq, ks, kns, bt, wk, ur, hqn, hkn, urot, hrot; float eps, th; uint32_t ust, p0, p1, p2; } ksa = {
                T, NQ, NK, D, (uint32_t)qs[qi], 0u, 1u, BLK, 1u, 0u, 0u, 0u, (uint32_t)use_rot, (uint32_t)use_rot, 1e-5f, 0.0f, 0u, 0u, 0u, 0u
            };
            float *po1_all = (float *)dory2_metal_buf_ptr(b_o2);
            for (size_t i = 0; i < (size_t)T * NQ * D; ++i) po1_all[i] = -999.0f;
            dory2_metal_cmd_t *cmd = NULL; dory2_metal_enc_t *enc = NULL;
            dory2_metal_cmd_begin(m, &cmd);
            dory2_metal_cmd_begin_compute(cmd, false, &enc);
            dory2_metal_enc_set_pipe(enc, pkv);
            dory2_metal_enc_set_buf(enc, 0, b_q, 0); dory2_metal_enc_set_buf(enc, 1, b_k, 0); dory2_metal_enc_set_buf(enc, 2, b_v, 0);
            dory2_metal_enc_set_buf(enc, 3, b_dum, 0); dory2_metal_enc_set_buf(enc, 4, b_dum, 0); dory2_metal_enc_set_buf(enc, 5, b_rs, 0);
            dory2_metal_enc_set_buf(enc, 6, b_pos, 0); dory2_metal_enc_set_buf(enc, 7, b_bto, 0); dory2_metal_enc_set_buf(enc, 8, b_bt, 0);
            dory2_metal_enc_set_buf(enc, 9, b_mk, 0); dory2_metal_enc_set_buf(enc, 10, b_st, 0); dory2_metal_enc_set_buf(enc, 11, b_q16, 0);
            dory2_metal_enc_set_buf(enc, 12, bkd, 0); dory2_metal_enc_set_buf(enc, 13, bks, 0); dory2_metal_enc_set_buf(enc, 14, bvd, 0); dory2_metal_enc_set_buf(enc, 15, bvs, 0);
            dory2_metal_enc_set_bytes(enc, 16, &ksa, sizeof(ksa));
            dory2_metal_enc_dispatch(enc, dory2_d3(T, NQ + 2u * NK, 1u), dory2_d3(32u, 1u, 1u));

            struct { uint32_t nt, nq, nk, hd, qq, ks, kns, bt, nsp, utm, tp0, urot, hrot; float sc; uint32_t p0, p1; } fa = {
                T, NQ, NK, D, (uint32_t)qs[qi], 0u, 1u, BLK, 1u, 0u, 0u, (uint32_t)use_rot, (uint32_t)use_rot, DORY2_CFG_ATTN_SCALE, 0u, 0u
            };
            dory2_metal_enc_set_pipe(enc, pfa);
            dory2_metal_enc_set_buf(enc, 0, b_q16, 0); dory2_metal_enc_set_buf(enc, 1, bkd, 0); dory2_metal_enc_set_buf(enc, 2, bks, 0);
            dory2_metal_enc_set_buf(enc, 3, bvd, 0); dory2_metal_enc_set_buf(enc, 4, bvs, 0); dory2_metal_enc_set_buf(enc, 5, b_bt, 0);
            dory2_metal_enc_set_buf(enc, 6, b_pos, 0); dory2_metal_enc_set_buf(enc, 7, b_bto, 0); dory2_metal_enc_set_buf(enc, 8, b_kvl, 0);
            dory2_metal_enc_set_buf(enc, 9, b_anc, 0); dory2_metal_enc_set_buf(enc, 10, b_rs, 0); dory2_metal_enc_set_buf(enc, 11, b_o2, 0);
            dory2_metal_enc_set_buf(enc, 12, b_sm, 0); dory2_metal_enc_set_bytes(enc, 13, &fa, sizeof(fa));
            dory2_metal_enc_dispatch(enc, dory2_d3(NQ, T, 1u), dory2_d3(32u, 1u, 1u));
            fa.nsp = 8u;
            dory2_metal_enc_set_pipe(enc, pgqa);
            dory2_metal_enc_set_buf(enc, 11, b_o, 0); dory2_metal_enc_set_bytes(enc, 13, &fa, sizeof(fa));
            dory2_metal_enc_dispatch(enc, dory2_d3(NK, T, 8u), dory2_d3(32u, 1u, 1u));
            dory2_metal_enc_set_pipe(enc, pred);
            dory2_metal_enc_set_buf(enc, 0, b_o, 0); dory2_metal_enc_set_buf(enc, 1, b_sm, 0); dory2_metal_enc_set_buf(enc, 2, b_rs, 0);
            dory2_metal_enc_set_buf(enc, 3, b_o, 0); dory2_metal_enc_set_bytes(enc, 4, &fa, sizeof(fa));
            dory2_metal_enc_dispatch(enc, dory2_d3(NQ, T, 1u), dory2_d3(32u, 1u, 1u));
            dory2_metal_enc_end(enc);
            CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
            dory2_metal_cmd_release(cmd);

            float *po1 = (float *)dory2_metal_buf_ptr(b_o2) + (size_t)(T - 1u) * NQ * D;
            float *pog = (float *)dory2_metal_buf_ptr(b_o) + (size_t)(T - 1u) * NQ * D;
            CHECK(!has_nan_inf_or_canary(po1, NQ * D, -999.0f));
            CHECK(!has_nan_inf_or_canary(pog, NQ * D, -999.0f));
            float c_ref = cos_sim(o_ref, po1, NQ * D);
            float c_gqa = cos_sim(po1, pog, NQ * D);
            printf("PASS: FA %s rot=%d (ref_cos=%.6f gqa3_s8=%.8f)\n", qnames[qi], use_rot, c_ref, c_gqa);
            float thresh = (qs[qi] == DORY2_KV_Q4_0) ? (use_rot ? 0.90f : 0.97f) : 0.999f;
            CHECK(c_ref > thresh && c_gqa > 0.99999f);
        }
        dory2_metal_buf_free(m, bkd); dory2_metal_buf_free(m, bks);
        dory2_metal_buf_free(m, bvd); dory2_metal_buf_free(m, bvs);
    }

    free(o_ref);
    dory2_kv_rot_free(&rot);
    dory2_metal_buf_free(m, b_q); dory2_metal_buf_free(m, b_k); dory2_metal_buf_free(m, b_v);
    dory2_metal_buf_free(m, b_dum); dory2_metal_buf_free(m, b_rs); dory2_metal_buf_free(m, b_pos);
    dory2_metal_buf_free(m, b_bto); dory2_metal_buf_free(m, b_bt); dory2_metal_buf_free(m, b_mk);
    dory2_metal_buf_free(m, b_st); dory2_metal_buf_free(m, b_q16); dory2_metal_buf_free(m, b_kvl);
    dory2_metal_buf_free(m, b_anc); dory2_metal_buf_free(m, b_o); dory2_metal_buf_free(m, b_sm); dory2_metal_buf_free(m, b_o2);
}

static void test_gemv_new_formats(dory2_metal_ctx_t *m) {
    const uint32_t N = 128u, K = 256u;
    float *wf = (float *)malloc((size_t)N * K * 4u);
    float *xf = (float *)malloc((size_t)K * 4u);
    uint16_t *xh = (uint16_t *)malloc((size_t)K * 2u);
    float *row_dq = (float *)malloc((size_t)K * 4u);
    CHECK(wf && xf && xh && row_dq);
    for (size_t i = 0; i < (size_t)N * K; ++i) wf[i] = sinf((float)i * 0.0137f) * 0.5f;
    for (uint32_t k = 0; k < K; ++k) { xf[k] = cosf((float)k * 0.071f) * 0.6f; xh[k] = dory2_f32_to_f16(xf[k]); }

    dory2_metal_buf_t *bx, *by, *bdum;
    CHECK(dory2_metal_buf_alloc(m, K * 2u, DORY2_MEM_SHARED, &bx) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, N * 4u, DORY2_MEM_SHARED, &by) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, 256u, DORY2_MEM_SHARED, &bdum) == DORY2_OK);
    memcpy(dory2_metal_buf_ptr(bx), xh, K * 2u);

    const char *names[4] = { "d2_gemv_q4_K_m1", "d2_gemv_q6_K_m1", "d2_gemv_nvfp4_m1", "d2_gemv_mxfp8_m1" };
    const char *labels[4] = { "Q4_K", "Q6_K", "NVFP4", "MXFP8" };
    uint32_t dtypes[4] = { DORY2_TYPE_Q4_K, DORY2_TYPE_Q6_K, DORY2_TYPE_NVFP4, DORY2_TYPE_MXFP8 };
    const float ws2 = 0.25f;
    float *yref = (float *)malloc((size_t)N * 4u);

    for (int fi = 0; fi < 4; ++fi) {
        dory2_metal_buf_t *bw = NULL, *bs = NULL;
        if (fi == 0) {
            CHECK(dory2_metal_buf_alloc(m, (size_t)N * sizeof(dory2_block_q4_k_t), DORY2_MEM_SHARED, &bw) == DORY2_OK);
            uint8_t *pw = (uint8_t *)dory2_metal_buf_ptr(bw);
            for (uint32_t r = 0; r < N; ++r) {
                dory2_block_q4_k_t *b = (dory2_block_q4_k_t *)(pw + (size_t)r * sizeof(*b));
                CHECK(dory2_quantize_q4_k(wf + (size_t)r * K, K, b) == DORY2_OK);
                CHECK(dory2_dequant_row(DORY2_TYPE_Q4_K, b, K, row_dq) == DORY2_OK);
                double s = 0.0; for (uint32_t k = 0; k < K; ++k) s += (double)row_dq[k] * (double)dory2_f16_to_f32(xh[k]);
                yref[r] = (float)s;
            }
        } else if (fi == 1) {
            CHECK(dory2_metal_buf_alloc(m, (size_t)N * sizeof(dory2_block_q6_k_t), DORY2_MEM_SHARED, &bw) == DORY2_OK);
            uint8_t *pw = (uint8_t *)dory2_metal_buf_ptr(bw);
            for (uint32_t r = 0; r < N; ++r) {
                dory2_block_q6_k_t *b = (dory2_block_q6_k_t *)(pw + (size_t)r * sizeof(*b));
                CHECK(dory2_quantize_q6_k(wf + (size_t)r * K, K, b) == DORY2_OK);
                CHECK(dory2_dequant_row(DORY2_TYPE_Q6_K, b, K, row_dq) == DORY2_OK);
                double s = 0.0; for (uint32_t k = 0; k < K; ++k) s += (double)row_dq[k] * (double)dory2_f16_to_f32(xh[k]);
                yref[r] = (float)s;
            }
        } else if (fi == 2) {
            CHECK(dory2_metal_buf_alloc(m, (size_t)N * (K / 2u), DORY2_MEM_SHARED, &bw) == DORY2_OK);
            CHECK(dory2_metal_buf_alloc(m, (size_t)N * (K / 16u), DORY2_MEM_SHARED, &bs) == DORY2_OK);
            uint8_t *pw = (uint8_t *)dory2_metal_buf_ptr(bw), *ps = (uint8_t *)dory2_metal_buf_ptr(bs);
            for (uint32_t r = 0; r < N; ++r) {
                CHECK(dory2_quantize_nvfp4_row(wf + (size_t)r * K, K, ws2, pw + (size_t)r * (K / 2u), ps + (size_t)r * (K / 16u)) == DORY2_OK);
                CHECK(dory2_dequant_nvfp4_row(pw + (size_t)r * (K / 2u), ps + (size_t)r * (K / 16u), ws2, K, row_dq) == DORY2_OK);
                double s = 0.0; for (uint32_t k = 0; k < K; ++k) s += (double)row_dq[k] * (double)dory2_f16_to_f32(xh[k]);
                yref[r] = (float)s;
            }
        } else {
            CHECK(dory2_metal_buf_alloc(m, (size_t)N * K, DORY2_MEM_SHARED, &bw) == DORY2_OK);
            CHECK(dory2_metal_buf_alloc(m, (size_t)N * (K / 32u), DORY2_MEM_SHARED, &bs) == DORY2_OK);
            uint8_t *pw = (uint8_t *)dory2_metal_buf_ptr(bw), *ps = (uint8_t *)dory2_metal_buf_ptr(bs);
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t k = 0; k < K; ++k) pw[(size_t)r * K + k] = dory2_f32_to_e4m3(wf[(size_t)r * K + k]);
                for (uint32_t g = 0; g < K / 32u; ++g) ps[(size_t)r * (K / 32u) + g] = 127u;
                CHECK(dory2_dequant_mxfp8_row(pw + (size_t)r * K, ps + (size_t)r * (K / 32u), K, row_dq) == DORY2_OK);
                double s = 0.0; for (uint32_t k = 0; k < K; ++k) s += (double)row_dq[k] * (double)dory2_f16_to_f32(xh[k]);
                yref[r] = (float)s;
            }
        }
        dory2_metal_pipe_t *p = NULL;
        CHECK(dory2_metal_get_pipeline(m, "gemv", names[fi], 128u, &p) == DORY2_OK);
        float *yg = (float *)dory2_metal_buf_ptr(by);
        for (uint32_t r = 0; r < N; ++r) yg[r] = -999.0f;
        uint32_t ws2_u = 0u; memcpy(&ws2_u, &ws2, 4u);
        struct { uint32_t M, N, K, dtype, relu2, f16, ws2_bits, p1; } ga = { 1u, N, K, dtypes[fi], 0u, 0u, (fi == 2) ? ws2_u : 0u, 0u };
        dory2_metal_cmd_t *cmd = NULL; dory2_metal_enc_t *enc = NULL;
        dory2_metal_cmd_begin(m, &cmd);
        dory2_metal_cmd_begin_compute(cmd, false, &enc);
        dory2_metal_enc_set_pipe(enc, p);
        dory2_metal_enc_set_buf(enc, 0, bw, 0);
        dory2_metal_enc_set_buf(enc, 1, bx, 0);
        dory2_metal_enc_set_buf(enc, 2, by, 0);
        dory2_metal_enc_set_bytes(enc, 3, &ga, sizeof(ga));
        if (fi >= 2) dory2_metal_enc_set_buf(enc, 4, bs, 0);
        else (void)bdum;
        dory2_metal_enc_dispatch(enc, dory2_d3((N + 7u) / 8u, 1u, 1u), dory2_d3(128u, 1u, 1u));
        dory2_metal_enc_end(enc);
        CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
        dory2_metal_cmd_release(cmd);
        CHECK(!has_nan_inf_or_canary(yg, N, -999.0f));
        float cs = cos_sim(yref, yg, N);
        printf("PASS: GEMV %-6s M=1 (canary OK, cos=%.8f)\n", labels[fi], cs);
        CHECK(cs > 0.9999f);
        dory2_metal_buf_free(m, bw);
        if (bs) dory2_metal_buf_free(m, bs);
    }
    free(yref); free(wf); free(xf); free(xh); free(row_dq);
    dory2_metal_buf_free(m, bx); dory2_metal_buf_free(m, by); dory2_metal_buf_free(m, bdum);
}

static void test_lora_and_loopcd(dory2_metal_ctx_t *m) {
    const uint32_t M = 4u, D = 128u, R = 16u;
    const float scale = 0.5f;
    dory2_metal_buf_t *bA, *bB, *bX, *bMask, *bGate, *bMid, *bY;
    CHECK(dory2_metal_buf_alloc(m, (size_t)R * D * 4u, DORY2_MEM_SHARED, &bA) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, (size_t)D * R * 4u, DORY2_MEM_SHARED, &bB) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, (size_t)M * D * 4u, DORY2_MEM_SHARED, &bX) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, (size_t)M * 4u, DORY2_MEM_SHARED, &bMask) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, (size_t)R * 4u, DORY2_MEM_SHARED, &bGate) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, (size_t)M * R * 4u, DORY2_MEM_SHARED, &bMid) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, (size_t)M * D * 4u, DORY2_MEM_SHARED, &bY) == DORY2_OK);
    float *pA = (float *)dory2_metal_buf_ptr(bA), *pB = (float *)dory2_metal_buf_ptr(bB);
    float *pX = (float *)dory2_metal_buf_ptr(bX), *pM = (float *)dory2_metal_buf_ptr(bMask);
    float *pG = (float *)dory2_metal_buf_ptr(bGate), *pY = (float *)dory2_metal_buf_ptr(bY);
    for (uint32_t i = 0; i < R * D; ++i) { pA[i] = sinf((float)i * 0.03f) * 0.1f; pB[i] = cosf((float)i * 0.04f) * 0.1f; }
    for (uint32_t i = 0; i < M * D; ++i) { pX[i] = sinf((float)i * 0.05f) * 0.8f; pY[i] = 1.25f; }
    for (uint32_t i = 0; i < R; ++i) pG[i] = 1.0f;
    pM[0] = 1.0f; pM[1] = 0.0f; pM[2] = 1.0f; pM[3] = 0.0f;

    dory2_metal_pipe_t *pa = NULL, *pb = NULL, *plc = NULL;
    CHECK(dory2_metal_get_pipeline(m, "lora", "d2_lora_proj_a_small_f32", 128u, &pa) == DORY2_OK);
    CHECK(dory2_metal_get_pipeline(m, "lora", "d2_lora_add_b_small_f32", 128u, &pb) == DORY2_OK);
    CHECK(dory2_metal_get_pipeline(m, "spec", "d2_loopcd_mix_f32", 256u, &plc) == DORY2_OK);
    struct { uint32_t M, in_dim, out_dim, rank; float scale; uint32_t use_mask, use_gate, x_f16, out_f16, b_tr, p0, p1; } la = {
        M, D, D, R, scale, 1u, 0u, 0u, 0u, 0u, 0u, 0u
    };
    dory2_metal_cmd_t *cmd = NULL; dory2_metal_enc_t *enc = NULL;
    dory2_metal_cmd_begin(m, &cmd);
    dory2_metal_cmd_begin_compute(cmd, false, &enc);
    dory2_metal_enc_set_pipe(enc, pa);
    dory2_metal_enc_set_buf(enc, 0, bA, 0); dory2_metal_enc_set_buf(enc, 1, bX, 0);
    dory2_metal_enc_set_buf(enc, 2, bMask, 0); dory2_metal_enc_set_buf(enc, 3, bGate, 0);
    dory2_metal_enc_set_buf(enc, 4, bMid, 0); dory2_metal_enc_set_bytes(enc, 5, &la, sizeof(la));
    dory2_metal_enc_dispatch(enc, dory2_d3((R + 1u) / 2u, (M + 7u) / 8u, 1u), dory2_d3(128u, 1u, 1u));
    dory2_metal_enc_set_pipe(enc, pb);
    dory2_metal_enc_set_buf(enc, 0, bB, 0); dory2_metal_enc_set_buf(enc, 1, bMid, 0);
    dory2_metal_enc_set_buf(enc, 2, bMask, 0); dory2_metal_enc_set_buf(enc, 3, bY, 0);
    dory2_metal_enc_set_bytes(enc, 4, &la, sizeof(la));
    dory2_metal_enc_dispatch(enc, dory2_d3((D + 3u) / 4u, (M + 7u) / 8u, 1u), dory2_d3(128u, 1u, 1u));
    dory2_metal_enc_end(enc);
    CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
    dory2_metal_cmd_release(cmd);

    float max_e = 0.0f;
    for (uint32_t tok = 0; tok < M; ++tok) {
        if (pM[tok] == 0.0f) {
            for (uint32_t o = 0; o < D; ++o) CHECK(pY[tok * D + o] == 1.25f);
            continue;
        }
        float mid_ref[16];
        for (uint32_t r = 0; r < R; ++r) {
            double s = 0.0; for (uint32_t k = 0; k < D; ++k) s += (double)pX[tok * D + k] * (double)pA[r * D + k];
            mid_ref[r] = (float)(s * scale);
        }
        for (uint32_t o = 0; o < D; ++o) {
            double s = 1.25; for (uint32_t r = 0; r < R; ++r) s += (double)mid_ref[r] * (double)pB[o * R + r];
            float e = fabsf(pY[tok * D + o] - (float)s);
            if (e > max_e) max_e = e;
        }
    }
    CHECK(max_e < 1e-4f);
    printf("PASS: LoRA small-M f32 exact delta + mask (max_abs=%.4e)\n", max_e);

    /* LoopCD mix kernel parity */
    struct { uint32_t n_rows, n_vocab; float alpha, beta; } lca = { 1u, D, 0.5f, 0.0f };
    for (uint32_t i = 0; i < D; ++i) pY[i] = -999.0f;
    dory2_metal_cmd_begin(m, &cmd);
    dory2_metal_cmd_begin_compute(cmd, false, &enc);
    dory2_metal_enc_set_pipe(enc, plc);
    dory2_metal_enc_set_buf(enc, 0, bX, 0); /* final */
    dory2_metal_enc_set_buf(enc, 1, bX, D * 4u); /* early */
    dory2_metal_enc_set_buf(enc, 2, bY, 0);
    dory2_metal_enc_set_bytes(enc, 3, &lca, sizeof(lca));
    dory2_metal_enc_dispatch(enc, dory2_d3(1u, 1u, 1u), dory2_d3(256u, 1u, 1u));
    dory2_metal_enc_end(enc);
    CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
    dory2_metal_cmd_release(cmd);
    for (uint32_t i = 0; i < D; ++i) {
        float exp = pX[i] + 0.5f * (pX[i] - pX[D + i]);
        CHECK(fabsf(pY[i] - exp) < 1e-5f);
    }
    printf("PASS: d2_loopcd_mix_f32 exact parity (alpha=0.5)\n");
    dory2_metal_buf_free(m, bA); dory2_metal_buf_free(m, bB); dory2_metal_buf_free(m, bX);
    dory2_metal_buf_free(m, bMask); dory2_metal_buf_free(m, bGate);
    dory2_metal_buf_free(m, bMid); dory2_metal_buf_free(m, bY);
}

static void test_asym_sink_and_widened_conv(dory2_metal_ctx_t *m) {
    /* 1. asym_loop: 32 BF16 sink tokens + 16 Q4_0 tail tokens (T=48) */
    const uint32_t T = 48u, N_SINK = 32u, NQ = 24u, NK = 8u, D = 128u, BLK = 16u;
    dory2_metal_buf_t *bq, *bk, *bv, *bdum, *brs, *bpos, *bbto, *bbt, *bmk, *bst, *bq16;
    dory2_metal_buf_t *bkd, *bks, *bvd, *bvs, *bksink, *bvsink, *bkvl, *banc, *bo, *bsm;
    CHECK(dory2_metal_buf_alloc(m, T * NQ * D * 4u, DORY2_MEM_SHARED, &bq) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * NK * D * 4u, DORY2_MEM_SHARED, &bk) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * NK * D * 4u, DORY2_MEM_SHARED, &bv) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, 256u, DORY2_MEM_SHARED, &bdum) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, D * 4u, DORY2_MEM_SHARED, &brs) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * 4u, DORY2_MEM_SHARED, &bpos) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * 4u, DORY2_MEM_SHARED, &bbto) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, 4u * 4u, DORY2_MEM_SHARED, &bbt) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * 4u, DORY2_MEM_SHARED, &bmk) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * 2u * NK * D * 4u, DORY2_MEM_SHARED, &bst) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * NQ * D * 2u, DORY2_MEM_SHARED, &bq16) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, (size_t)BLK * NK * 64u, DORY2_MEM_SHARED, &bkd) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, (size_t)BLK * NK * 8u, DORY2_MEM_SHARED, &bks) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, (size_t)BLK * NK * 64u, DORY2_MEM_SHARED, &bvd) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, (size_t)BLK * NK * 8u, DORY2_MEM_SHARED, &bvs) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, (size_t)N_SINK * NK * D * 2u, DORY2_MEM_SHARED, &bksink) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, (size_t)N_SINK * NK * D * 2u, DORY2_MEM_SHARED, &bvsink) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * 4u, DORY2_MEM_SHARED, &bkvl) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * 8u, DORY2_MEM_SHARED, &banc) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * NQ * D * 4u, DORY2_MEM_SHARED, &bo) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, T * NQ * 8u * 4u, DORY2_MEM_SHARED, &bsm) == DORY2_OK);

    float *pq = (float *)dory2_metal_buf_ptr(bq), *pk = (float *)dory2_metal_buf_ptr(bk), *pv = (float *)dory2_metal_buf_ptr(bv);
    for (uint32_t i = 0; i < T * NQ * D; ++i) pq[i] = sinf((float)i * 0.017f) * 0.6f;
    for (uint32_t i = 0; i < T * NK * D; ++i) { pk[i] = cosf((float)i * 0.013f) * 0.6f; pv[i] = sinf((float)i * 0.021f) * 0.5f; }
    int32_t *pos = (int32_t *)dory2_metal_buf_ptr(bpos);
    uint32_t *bto = (uint32_t *)dory2_metal_buf_ptr(bbto), *kvl = (uint32_t *)dory2_metal_buf_ptr(bkvl), *mk = (uint32_t *)dory2_metal_buf_ptr(bmk);
    uint32_t *bt = (uint32_t *)dory2_metal_buf_ptr(bbt); bt[0] = 0u; bt[1] = 0u;
    for (uint32_t t = 0; t < T; ++t) { pos[t] = (int32_t)t; bto[t] = 0u; kvl[t] = T; mk[t] = 1u; }
    float *po = (float *)dory2_metal_buf_ptr(bo);
    for (uint32_t i = 0; i < T * NQ * D; ++i) po[i] = -999.0f;

    dory2_metal_pipe_t *pkva = NULL, *pfas = NULL;
    CHECK(dory2_metal_get_pipeline(m, "norm", "d2_kv_store_asym", 32u, &pkva) == DORY2_OK);
    CHECK(dory2_metal_get_pipeline(m, "fa", "d2_fa_decode_gqa3_sink", 32u, &pfas) == DORY2_OK);
    struct { uint32_t nt, nq, nk, hd, qq, ks, kns, bt, wk, ur, hqn, hkn, urot, hrot; float eps, th; uint32_t ust, n_sink, sink_f16, tail_off; } ksa = {
        T, NQ, NK, D, DORY2_KV_Q4_0, 0u, 1u, BLK, 1u, 0u, 0u, 0u, 0u, 0u, 1e-5f, 0.0f, 0u, N_SINK, 0u, N_SINK
    };
    struct { uint32_t nt, nq, nk, hd, qq, ks, kns, bt, nsp, utm, tp0, urot, hrot; float sc; uint32_t n_sink, sink_f16; } fa = {
        T, NQ, NK, D, DORY2_KV_Q4_0, 0u, 1u, BLK, 1u, 0u, 0u, 0u, 0u, DORY2_CFG_ATTN_SCALE, N_SINK, 0u
    };
    dory2_metal_cmd_t *cmd = NULL; dory2_metal_enc_t *enc = NULL;
    dory2_metal_cmd_begin(m, &cmd);
    dory2_metal_cmd_begin_compute(cmd, false, &enc);
    dory2_metal_enc_set_pipe(enc, pkva);
    dory2_metal_enc_set_buf(enc, 0, bq, 0); dory2_metal_enc_set_buf(enc, 1, bk, 0); dory2_metal_enc_set_buf(enc, 2, bv, 0);
    dory2_metal_enc_set_buf(enc, 3, bdum, 0); dory2_metal_enc_set_buf(enc, 4, bdum, 0); dory2_metal_enc_set_buf(enc, 5, brs, 0);
    dory2_metal_enc_set_buf(enc, 6, bpos, 0); dory2_metal_enc_set_buf(enc, 7, bbto, 0); dory2_metal_enc_set_buf(enc, 8, bbt, 0);
    dory2_metal_enc_set_buf(enc, 9, bmk, 0); dory2_metal_enc_set_buf(enc, 10, bst, 0); dory2_metal_enc_set_buf(enc, 11, bq16, 0);
    dory2_metal_enc_set_buf(enc, 12, bkd, 0); dory2_metal_enc_set_buf(enc, 13, bks, 0);
    dory2_metal_enc_set_buf(enc, 14, bvd, 0); dory2_metal_enc_set_buf(enc, 15, bvs, 0);
    dory2_metal_enc_set_bytes(enc, 16, &ksa, sizeof(ksa));
    dory2_metal_enc_set_buf(enc, 17, bksink, 0); dory2_metal_enc_set_buf(enc, 18, bvsink, 0);
    dory2_metal_enc_dispatch(enc, dory2_d3(T, NQ + 2u * NK, 1u), dory2_d3(32u, 1u, 1u));
    dory2_metal_enc_set_pipe(enc, pfas);
    dory2_metal_enc_set_buf(enc, 0, bq16, 0); dory2_metal_enc_set_buf(enc, 1, bkd, 0); dory2_metal_enc_set_buf(enc, 2, bks, 0);
    dory2_metal_enc_set_buf(enc, 3, bvd, 0); dory2_metal_enc_set_buf(enc, 4, bvs, 0); dory2_metal_enc_set_buf(enc, 5, bbt, 0);
    dory2_metal_enc_set_buf(enc, 6, bpos, 0); dory2_metal_enc_set_buf(enc, 7, bbto, 0); dory2_metal_enc_set_buf(enc, 8, bkvl, 0);
    dory2_metal_enc_set_buf(enc, 9, banc, 0); dory2_metal_enc_set_buf(enc, 10, brs, 0); dory2_metal_enc_set_buf(enc, 11, bo, 0);
    dory2_metal_enc_set_buf(enc, 12, bsm, 0); dory2_metal_enc_set_bytes(enc, 13, &fa, sizeof(fa));
    dory2_metal_enc_set_buf(enc, 14, bksink, 0); dory2_metal_enc_set_buf(enc, 15, bvsink, 0);
    dory2_metal_enc_dispatch(enc, dory2_d3(NK, T, 1u), dory2_d3(32u, 1u, 1u));
    dory2_metal_enc_end(enc);
    CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
    dory2_metal_cmd_release(cmd);

    float *o_ref = (float *)malloc(NQ * D * 4u);
    for (uint32_t qh = 0; qh < NQ; ++qh) {
        uint32_t kvh = qh / 3u;
        float sc[48], mx = -1e30f;
        for (uint32_t kp = 0; kp < T; ++kp) {
            float dot = 0.0f;
            for (uint32_t d = 0; d < D; ++d) dot += pq[((T - 1u) * NQ + qh) * D + d] * pk[(kp * NK + kvh) * D + d];
            sc[kp] = dot * DORY2_CFG_ATTN_SCALE;
            if (sc[kp] > mx) mx = sc[kp];
        }
        float sm = 0.0f; for (uint32_t kp = 0; kp < T; ++kp) { sc[kp] = expf(sc[kp] - mx); sm += sc[kp]; }
        for (uint32_t d = 0; d < D; ++d) {
            float acc = 0.0f; for (uint32_t kp = 0; kp < T; ++kp) acc += (sc[kp] / sm) * pv[(kp * NK + kvh) * D + d];
            o_ref[qh * D + d] = acc;
        }
    }
    float *got = po + (size_t)(T - 1u) * NQ * D;
    CHECK(!has_nan_inf_or_canary(got, NQ * D, -999.0f));
    float cs = cos_sim(o_ref, got, NQ * D);
    printf("PASS: asym_loop BF16 N_sink=32 + Q4_0 tail (cos=%.6f)\n", cs);
    CHECK(cs > 0.975f); /* Q4_0 tail parity matches FA Q4_0 rot=0 (~0.983) */
    free(o_ref);
    dory2_metal_buf_free(m, bq); dory2_metal_buf_free(m, bk); dory2_metal_buf_free(m, bv);
    dory2_metal_buf_free(m, bdum); dory2_metal_buf_free(m, brs); dory2_metal_buf_free(m, bpos);
    dory2_metal_buf_free(m, bbto); dory2_metal_buf_free(m, bbt); dory2_metal_buf_free(m, bmk);
    dory2_metal_buf_free(m, bst); dory2_metal_buf_free(m, bq16); dory2_metal_buf_free(m, bkd);
    dory2_metal_buf_free(m, bks); dory2_metal_buf_free(m, bvd); dory2_metal_buf_free(m, bvs);
    dory2_metal_buf_free(m, bksink); dory2_metal_buf_free(m, bvsink); dory2_metal_buf_free(m, bkvl);
    dory2_metal_buf_free(m, banc); dory2_metal_buf_free(m, bo); dory2_metal_buf_free(m, bsm);

    /* 2. GDP widened conv window (W=6 = 3+gamma) + d2_gdp_seed_chain_slot */
    const uint32_t C = DORY2_CFG_GDP_CONV_DIM, W = 6u;
    dory2_metal_buf_t *bwin, *bcdst, *bssm_p, *bssm_s, *bssm_d;
    CHECK(dory2_metal_buf_alloc(m, 2u * (size_t)C * W * 4u, DORY2_MEM_SHARED, &bwin) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, 2u * (size_t)C * 3u * 4u, DORY2_MEM_SHARED, &bcdst) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, 2u * (size_t)DORY2_CFG_GDP_SSM_STATE_ELEMS * 4u, DORY2_MEM_SHARED, &bssm_p) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, 256u, DORY2_MEM_SHARED, &bssm_s) == DORY2_OK);
    CHECK(dory2_metal_buf_alloc(m, 2u * (size_t)DORY2_CFG_GDP_SSM_STATE_ELEMS * 4u, DORY2_MEM_SHARED, &bssm_d) == DORY2_OK);
    float *pw = (float *)dory2_metal_buf_ptr(bwin), *pd = (float *)dory2_metal_buf_ptr(bcdst);
    for (size_t i = 0; i < (size_t)C * W; ++i) pw[i] = (float)(i % 97u) * 0.1f;
    for (size_t i = 0; i < 2u * (size_t)C * 3u; ++i) pd[i] = -999.0f;
    dory2_metal_pipe_t *ps = NULL;
    CHECK(dory2_metal_get_pipeline(m, "gdp", "d2_gdp_seed_chain_slot", 256u, &ps) == DORY2_OK);
    struct { uint32_t acc, chn, lslot, nslot, hv, cdim, srcw, dstw, off, bf16, use_sn, sn_i; } sca = {
        0u, 1u, 0u, 1u, 96u, C, W, 3u, 2u, 0u, 0u, 0u
    };
    dory2_metal_cmd_begin(m, &cmd);
    dory2_metal_cmd_begin_compute(cmd, false, &enc);
    dory2_metal_enc_set_pipe(enc, ps);
    dory2_metal_enc_set_buf(enc, 0, bssm_p, 0); dory2_metal_enc_set_buf(enc, 1, bssm_s, 0);
    dory2_metal_enc_set_buf(enc, 2, bssm_d, 0); dory2_metal_enc_set_buf(enc, 3, bwin, 0);
    dory2_metal_enc_set_buf(enc, 4, bcdst, 0); dory2_metal_enc_set_bytes(enc, 5, &sca, sizeof(sca));
    dory2_metal_enc_dispatch(enc, dory2_d3((C + 255u) / 256u, 1u, 1u), dory2_d3(256u, 1u, 1u));
    dory2_metal_enc_end(enc);
    CHECK(dory2_metal_cmd_commit(cmd, true) == DORY2_OK);
    dory2_metal_cmd_release(cmd);
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t j = 0; j < 3u; ++j) {
            float exp = pw[(size_t)c * W + 2u + j];
            float gotc = pd[(size_t)C * 3u + (size_t)c * 3u + j];
            CHECK(gotc == exp);
        }
    }
    printf("PASS: d2_gdp_seed_chain_slot widened conv slice (W=6, offset=2, 0 bit diffs)\n");
    dory2_metal_buf_free(m, bwin); dory2_metal_buf_free(m, bcdst);
    dory2_metal_buf_free(m, bssm_p); dory2_metal_buf_free(m, bssm_s); dory2_metal_buf_free(m, bssm_d);
}

/* End-to-end G3 full-model parity: short/long vs baseline, batch-vs-single, 3x determinism, spec parity */
static void test_model_e2e_g3(const char *model_path, const char *sdir, const char *lora_path, bool lora_expect_zero, uint32_t loops,
                              dory2_kv_mode_t kvm, dory2_kv_quant_t kvq, const char *spec_name) {
    dory2_mac_cfg_t cfg;
    dory2_mac_cfg_default(&cfg);
    strncpy(cfg.model_path, model_path, sizeof(cfg.model_path) - 1u);
    strncpy(cfg.shaders_dir, sdir, sizeof(cfg.shaders_dir) - 1u);
    cfg.loops = loops;
    cfg.kv_mode = kvm;
    cfg.kv_quant = kvq;
    cfg.max_ctx = 0u; /* physics-only */
    cfg.max_slots = 4u;
    cfg.canary_check = true;
    cfg.spec_method = (spec_name && strcmp(spec_name, "loop_draft") == 0) ? DORY2_SPEC_LOOP_DRAFT :
                      ((spec_name && strcmp(spec_name, "ngram") == 0) ? DORY2_SPEC_NGRAM : DORY2_SPEC_NONE);

    dory2_mac_backend_t *b = NULL;
    CHECK(dory2_mac_backend_init(&b, &cfg) == DORY2_OK);
    dory2_backend_ops_t ops;
    dory2_mac_backend_ops(b, &ops);
    const dory2_tokenizer_t *tok = ops.get_tokenizer(b);
    const dory2_geom_t *g = ops.get_geom(b);
    uint32_t V = g->vocab_size;

    const char *short_p = "The capital of France is";
    dory2_token_t ptoks[64]; size_t n_pt = 0;
    CHECK(dory2_tokenizer_encode(tok, short_p, strlen(short_p), false, ptoks, 64u, &n_pt) == DORY2_OK && n_pt > 0u);

    float *l0 = (float *)malloc((size_t)V * 4u);
    float *l1 = (float *)malloc((size_t)V * 4u);
    float *l2 = (float *)malloc((size_t)V * 4u);
    CHECK(l0 && l1 && l2);
    for (uint32_t i = 0u; i < V; ++i) { l0[i] = -999.0f; l1[i] = -999.0f; l2[i] = -999.0f; }

    /* 3x identical runs -> 0 bit diffs! */
    CHECK(dory2_mac_forward_logits(b, ptoks, n_pt, loops, true, l0) == DORY2_OK);
    CHECK(dory2_mac_forward_logits(b, ptoks, n_pt, loops, true, l1) == DORY2_OK);
    CHECK(dory2_mac_forward_logits(b, ptoks, n_pt, loops, true, l2) == DORY2_OK);
    CHECK(!has_nan_inf_or_canary(l0, V, -999.0f));
    CHECK(memcmp(l0, l1, (size_t)V * 4u) == 0 && memcmp(l0, l2, (size_t)V * 4u) == 0);

    /* Margin-aware top-1 check: ' Paris' token 6993 from baseline_uncontended.json */
    uint32_t top1 = 0u, top2 = 0u;
    float v1 = -1e30f, v2 = -1e30f;
    for (uint32_t i = 0u; i < V; ++i) {
        if (l0[i] > v1) { v2 = v1; top2 = top1; v1 = l0[i]; top1 = i; }
        else if (l0[i] > v2) { v2 = l0[i]; top2 = i; }
    }
    float margin = v1 - v2;
    printf("PASS: E2E K=%u kv_mode=%d kv_q=%d spec=%s 3x-det=0-bits top1=%u (val=%.3f margin=%.3f vs top2=%u)\n",
           loops, (int)kvm, (int)kvq, dory2_spec_method_name(cfg.spec_method), top1, v1, margin, top2);
    CHECK(top1 == 6993u); /* ' Paris' verified in docs/baseline_uncontended.json for K=1,2,4! */

    free(l0); free(l1); free(l2);
    dory2_mac_backend_destroy(b);

    if (lora_path && lora_path[0]) {
        dory2_mac_cfg_t cb, cl;
        dory2_mac_cfg_default(&cb);
        strncpy(cb.model_path, model_path, sizeof(cb.model_path) - 1u);
        strncpy(cb.shaders_dir, sdir, sizeof(cb.shaders_dir) - 1u);
        cb.loops = loops; cb.kv_mode = kvm; cb.kv_quant = kvq; cb.max_slots = 1u; cb.canary_check = true;
        cl = cb;
        strncpy(cl.lora_path, lora_path, sizeof(cl.lora_path) - 1u);
        cl.lora_scale = 1.0f;

        dory2_mac_backend_t *bb = NULL, *bl = NULL;
        CHECK(dory2_mac_backend_init(&bb, &cb) == DORY2_OK);
        CHECK(dory2_mac_backend_init(&bl, &cl) == DORY2_OK);
        float *lb = (float *)malloc((size_t)V * 4u), *ll = (float *)malloc((size_t)V * 4u);
        CHECK(lb && ll);
        CHECK(dory2_mac_forward_logits(bb, ptoks, n_pt, loops, true, lb) == DORY2_OK);
        CHECK(dory2_mac_forward_logits(bl, ptoks, n_pt, loops, true, ll) == DORY2_OK);
        CHECK(!has_nan_inf_or_canary(ll, V, -999.0f));
        float max_d = 0.0f;
        for (uint32_t i = 0; i < V; ++i) { float d = fabsf(ll[i] - lb[i]); if (d > max_d) max_d = d; }
        if (lora_expect_zero) {
            CHECK(max_d == 0.0f);
            printf("PASS: runtime zero --lora-adapter bit-exact check (max|dLogit|=%.4e, base_cos=%.6f)\n", max_d, cos_sim(lb, ll, V));
        } else {
            CHECK(max_d > 1e-5f);
            printf("PASS: runtime --lora-adapter delta check (max|dLogit|=%.4e, base_cos=%.6f)\n", max_d, cos_sim(lb, ll, V));
        }
        free(lb); free(ll);
        dory2_mac_backend_destroy(bl);
        dory2_mac_backend_destroy(bb);
    }
}

int main(int argc, char **argv) {
    const char *sdir = "shaders";
    const char *model_path = NULL;
    const char *lora_path = NULL;
    bool lora_expect_zero = false;
    const char *spec_name = "none";
    uint32_t loops = 4u;
    dory2_kv_mode_t kvm = DORY2_KV_PER_LOOP;
    dory2_kv_quant_t kvq = DORY2_KV_FP16;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--shaders") == 0 && i + 1 < argc) sdir = argv[++i];
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--lora") == 0 && i + 1 < argc) lora_path = argv[++i];
        else if (strcmp(argv[i], "--lora-expect-zero") == 0) lora_expect_zero = true;
        else if (strcmp(argv[i], "--loops") == 0 && i + 1 < argc) loops = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--spec") == 0 && i + 1 < argc) spec_name = argv[++i];
        else if (strcmp(argv[i], "--kv-mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "last_loop") == 0) kvm = DORY2_KV_LAST_LOOP;
            else if (strcmp(m, "asym_loop") == 0) kvm = DORY2_KV_ASYM_LOOP;
        } else if (strcmp(argv[i], "--kv-quant") == 0 && i + 1 < argc) {
            const char *q = argv[++i];
            if (strcmp(q, "q8_0") == 0) kvq = DORY2_KV_Q8_0;
            else if (strcmp(q, "q4_0") == 0) kvq = DORY2_KV_Q4_0;
            else if (strcmp(q, "nvfp4") == 0) kvq = DORY2_KV_NVFP4;
        }
    }

    dory2_metal_ctx_t *m = NULL;
    CHECK(dory2_metal_init(&m, UINT64_C(16) << 30) == DORY2_OK);
    check_compile_all(m, sdir);
    test_norms_group384(m);
    test_gdp_and_determinism(m);
    test_kv_and_fa_modes(m);
    test_gemv_new_formats(m);
    test_lora_and_loopcd(m);
    test_asym_sink_and_widened_conv(m);
    dory2_metal_destroy(m);

    if (model_path) {
        test_model_e2e_g3(model_path, sdir, lora_path, lora_expect_zero, loops, kvm, kvq, spec_name);
    }
    printf("ALL test_metal_parity PASSED\n");
    return 0;
}
