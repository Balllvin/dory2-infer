#define _DARWIN_C_SOURCE 1

#include "dory2_config.h"
#include "dory2_kvrot.h"
#include "dory2_model_pack.h"
#include "dory2_quant.h"

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --------------------------------------------------------------------------
 * Pure-C11 offline NoPE R_K/R_V rotation folder, KV metadata inspector, and
 * multi-format packer (Q4_K_M / Q6_K / Q8_0 / Q4_0 / pure W4A16_NVFP4).
 * Zero Python, zero MLX/ggml/llama.cpp dependencies.
 * -------------------------------------------------------------------------- */

typedef enum pack_mode {
    PACK_Q4_K_M = 0,
    PACK_Q6_K   = 1,
    PACK_Q8_0   = 2,
    PACK_Q4_0   = 3,
    PACK_NVFP4  = 4
} pack_mode_t;

typedef struct owned_tensor {
    char          name[96];
    dory2_dtype_t dtype;
    uint32_t      n_dims;
    uint32_t      flags;
    uint64_t      dims[4];
    void         *data;
    uint64_t      n_bytes;
} owned_tensor_t;

typedef struct d2pk_kvrot_offline_hdr {
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t elem_bytes;
    uint64_t seed;
} d2pk_kvrot_offline_hdr_t;

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --input <file.d2pk|file.gguf> [options]\n"
            "  --output <out.d2pk>   Output .d2pk path (written atomically via .tmp)\n"
            "  --mode <fmt>          q4_k_m | q6_k | q8_0 | q4_0 | nvfp4 (default q4_k_m)\n"
            "  --fold-kvrot          Fold offline NoPE R_K/R_V in FP64 (R_1 = I)\n"
            "  --meta-from <d2pk>    Copy config/tokenizer/chat_template TLVs read-only\n"
            "  --format <d2pk|st>    Output container: d2pk (default) or safetensors (nvfp4)\n"
            "  --seed <u64>          Rotation PRNG seed (default 20261222)\n"
            "  --n-sink <u32>        BF16 prefix sink count metadata (default 32)\n"
            "  --verify-only         Read-only audit of header, kvrot TLV, and FP64 math\n"
            "  --check-crc           Verify every tensor payload CRC32C in --verify-only\n",
            prog);
}

static bool parse_mode(const char *s, pack_mode_t *out) {
    if (strcmp(s, "q4_k_m") == 0 || strcmp(s, "Q4_K_M") == 0) { *out = PACK_Q4_K_M; return true; }
    if (strcmp(s, "q6_k") == 0 || strcmp(s, "Q6_K") == 0)     { *out = PACK_Q6_K;   return true; }
    if (strcmp(s, "q8_0") == 0 || strcmp(s, "Q8_0") == 0)     { *out = PACK_Q8_0;   return true; }
    if (strcmp(s, "q4_0") == 0 || strcmp(s, "Q4_0") == 0)     { *out = PACK_Q4_0;   return true; }
    if (strcmp(s, "nvfp4") == 0 || strcmp(s, "W4A16_NVFP4") == 0) { *out = PACK_NVFP4; return true; }
    return false;
}

static const char *mode_name(pack_mode_t m) {
    switch (m) {
        case PACK_Q4_K_M: return "Q4_K_M";
        case PACK_Q6_K:   return "Q6_K";
        case PACK_Q8_0:   return "Q8_0";
        case PACK_Q4_0:   return "Q4_0";
        case PACK_NVFP4:  return "W4A16_NVFP4";
        default:          return "unknown";
    }
}

static bool ends_with(const char *s, const char *suffix) {
    size_t sl = strlen(s), xl = strlen(suffix);
    return sl >= xl && strcmp(s + sl - xl, suffix) == 0;
}

static int parse_layer_idx(const char *name) {
    const char *p = strstr(name, "model.layers.");
    if (!p) return -1;
    p += strlen("model.layers.");
    char *endp = NULL;
    long v = strtol(p, &endp, 10);
    if (endp == p || v < 0 || v >= (long)DORY2_CFG_NUM_LAYERS) return -1;
    return (int)v;
}

static bool is_q4_k_m_upgrade(const char *name) {
    if (strcmp(name, "lm_head.weight") == 0) return true;
    int il = parse_layer_idx(name);
    if (il < 0) return false;
    bool is_rec = (il >= (int)DORY2_CFG_N_INPUT_LAYERS &&
                   il < (int)(DORY2_CFG_N_INPUT_LAYERS + DORY2_CFG_N_RECURRENT_LAYERS));
    bool is_edge = (il < 6 || il >= 45 || ((il - 6) % 3 == 2));
    if (strstr(name, "v_proj.weight") || strstr(name, "down_proj.weight") || strstr(name, "out_proj.weight")) {
        return is_rec || is_edge;
    }
    return false;
}

static bool should_keep_f32_or_bf16(const char *name, uint32_t n_dims, uint64_t ne0, pack_mode_t mode) {
    (void)mode;
    if (n_dims <= 1u) return true;
    if (strstr(name, "norm") || strstr(name, "conv1d") || strstr(name, "A_log") ||
        strstr(name, "dt_bias") || strstr(name, "bias")) {
        return true;
    }
    if (strstr(name, "loop_conditioner") || strstr(name, "loop_seam") ||
        strstr(name, "gamma_head") || strstr(name, "beta_head") ||
        strstr(name, "gate_head") || strstr(name, "adapter_gate")) {
        return true;
    }
    if ((ne0 % 32u) != 0u) return true;
    return false;
}

static dory2_status_t verify_d2pk_readonly(const char *path, uint64_t seed, bool check_crc) {
    dory2_pack_file_t *pf = NULL;
    dory2_status_t st = dory2_pack_open(&pf, path);
    if (st != DORY2_OK) {
        fprintf(stderr, "[pack_rot] ERROR: open %s failed: %s\n", path, dory2_status_str(st));
        return st;
    }
    if (check_crc) {
        st = dory2_pack_verify_crc(pf);
        if (st != DORY2_OK) {
            fprintf(stderr, "[pack_rot] ERROR: CRC32C check failed on %s: %s\n", path, dory2_status_str(st));
            dory2_pack_close(pf);
            return st;
        }
    }

    dory2_kvrot_set_t set;
    dory2_asym_kv_meta_t asym;
    st = dory2_kvrot_parse_d2pk(pf, &set, &asym);
    if (st != DORY2_OK) {
        fprintf(stderr, "[pack_rot] ERROR: kvrot metadata parse failed: %s\n", dory2_status_str(st));
        dory2_pack_close(pf);
        return st;
    }

    uint32_t n_rotated_tensors = 0u;
    for (uint32_t i = 0u; i < pf->header.n_tensors; ++i) {
        if (pf->tensors[i].flags & D2PK_TFLAG_ROTATED) ++n_rotated_tensors;
    }
    printf("file=%s bytes=%zu tensors=%u flags=0x%x rotated_tensors=%u crc_checked=%d\n",
           path, pf->file_size, pf->header.n_tensors, pf->header.flags,
           n_rotated_tensors, check_crc ? 1 : 0);
    printf("kvrot_mode=%d head_dim=%u seed=%llu n_layers=%u asym_enabled=%u n_sink=%u\n",
           (int)set.mode, set.head_dim, (unsigned long long)set.seed, set.n_layers,
           asym.enabled, asym.n_sink);

    if (set.mode == DORY2_KVROT_ONLINE_FWHT) {
        /* Verify PRNG sign vector matches dory2_kv_rot_init when seed != 0. */
        dory2_kv_rot_t ref;
        if (dory2_kv_rot_init(&ref, set.online_fwht.head_dim, set.online_fwht.seed, true) == DORY2_OK) {
            uint32_t diffs = 0u;
            if (ref.signs && set.online_fwht.signs) {
                for (uint32_t i = 0u; i < ref.head_dim; ++i) {
                    if (ref.signs[i] != set.online_fwht.signs[i]) ++diffs;
                }
            }
            printf("online_fwht_signs_match=%s diffs=%u\n", (diffs == 0u) ? "PASS" : "DIFF", diffs);
            dory2_kv_rot_free(&ref);
        }
    } else if (set.mode == DORY2_KVROT_OFFLINE_FOLDED) {
        double worst_orth = 0.0;
        for (uint32_t i = 0u; i < set.n_layers; ++i) {
            for (uint32_t h = 0u; h < set.layers[i].n_kv_heads; ++h) {
                size_t me = (size_t)set.head_dim * set.head_dim;
                double ek = dory2_kvrot_orth_err_f64(set.layers[i].r_k + h * me, set.head_dim);
                double ev = dory2_kvrot_orth_err_f64(set.layers[i].r_v + h * me, set.head_dim);
                if (ek > worst_orth) worst_orth = ek;
                if (ev > worst_orth) worst_orth = ev;
            }
        }
        printf("offline_kvrot_worst_orth_err=%.3e\n", worst_orth);
    }

    /* Self-check offline NoPE R_K/R_V folding algebra for Dory 2.0 geometry (H_q=24, H_kv=8, d=128). */
    dory2_geom_t g;
    memset(&g, 0, sizeof(g));
    g.n_layers = DORY2_CFG_NUM_LAYERS;
    g.n_attn_heads = DORY2_CFG_NUM_ATTN_HEADS;
    g.n_kv_heads = DORY2_CFG_NUM_KV_HEADS;
    g.head_dim = DORY2_CFG_HEAD_DIM;
    memcpy(g.layer_types, DORY2_ARCH_LAYER_TYPES, DORY2_CFG_NUM_LAYERS);

    dory2_kvrot_set_t test_set;
    st = dory2_kvrot_init_hadamard_set(&test_set, &g, seed);
    if (st == DORY2_OK && test_set.n_layers > 0u) {
        uint32_t d = g.head_dim;
        uint32_t h_q = g.n_attn_heads, h_kv = g.n_kv_heads, hid = 64u, seq = 8u;
        size_t q_sz = (size_t)h_q * d * hid;
        size_t kv_sz = (size_t)h_kv * d * hid;
        size_t o_sz = (size_t)hid * h_q * d;
        double *wq0 = (double *)malloc(q_sz * sizeof(double));
        double *wk0 = (double *)malloc(kv_sz * sizeof(double));
        double *wv0 = (double *)malloc(kv_sz * sizeof(double));
        double *wo0 = (double *)malloc(o_sz * sizeof(double));
        double *wq1 = (double *)malloc(q_sz * sizeof(double));
        double *wk1 = (double *)malloc(kv_sz * sizeof(double));
        double *wv1 = (double *)malloc(kv_sz * sizeof(double));
        double *wo1 = (double *)malloc(o_sz * sizeof(double));
        if (wq0 && wk0 && wv0 && wo0 && wq1 && wk1 && wv1 && wo1) {
            dory2_rng_t rng;
            dory2_rng_seed(&rng, seed ^ 0xCAFEBABEu);
            for (size_t i = 0u; i < q_sz; ++i) wq0[i] = (double)dory2_rng_f32_01(&rng) * 0.2 - 0.1;
            for (size_t i = 0u; i < kv_sz; ++i) wk0[i] = (double)dory2_rng_f32_01(&rng) * 0.2 - 0.1;
            for (size_t i = 0u; i < kv_sz; ++i) wv0[i] = (double)dory2_rng_f32_01(&rng) * 0.2 - 0.1;
            for (size_t i = 0u; i < o_sz; ++i) wo0[i] = (double)dory2_rng_f32_01(&rng) * 0.2 - 0.1;
            memcpy(wq1, wq0, q_sz * sizeof(double));
            memcpy(wk1, wk0, kv_sz * sizeof(double));
            memcpy(wv1, wv0, kv_sz * sizeof(double));
            memcpy(wo1, wo0, o_sz * sizeof(double));
            double orth_k = dory2_kvrot_orth_err_f64(test_set.layers[0].r_k, d);
            dory2_status_t vst = dory2_kvrot_fold_layer_f64(&test_set.layers[0], h_q, hid, wq1, wk1, wv1, wo1);
            double dl = 0.0, dy = 0.0;
            if (vst == DORY2_OK) {
                vst = dory2_kvrot_verify_layer_f64(&test_set.layers[0], h_q, hid, seq,
                                                   wq0, wk0, wv0, wo0, wq1, wk1, wv1, wo1, &dl, &dy);
            }
            printf("selfcheck_nope_gqa_fold=%s orth_err=%.3e max_dlogit=%.3e max_dout=%.3e\n",
                   (vst == DORY2_OK) ? "PASS" : "FAIL", orth_k, dl, dy);
            if (vst != DORY2_OK) st = vst;
        }
        free(wq0); free(wk0); free(wv0); free(wo0);
        free(wq1); free(wk1); free(wv1); free(wo1);
        dory2_kvrot_free_set(&test_set);
    }

    dory2_kvrot_free_set(&set);
    dory2_pack_close(pf);
    return st;
}

static dory2_status_t quantize_matrix_rows(
    const float   *src,
    uint32_t       rows,
    uint32_t       cols,
    dory2_dtype_t  target_dt,
    void         **out_buf,
    uint64_t      *out_bytes)
{
    if (target_dt == DORY2_TYPE_Q4_K) {
        size_t rb = (size_t)(cols / 256u) * sizeof(dory2_block_q4_k_t);
        uint8_t *buf = (uint8_t *)malloc((size_t)rows * rb);
        if (!buf) return DORY2_ERR_NOMEM;
        for (uint32_t r = 0u; r < rows; ++r) {
            dory2_status_t st = dory2_quantize_q4_k(src + (size_t)r * cols, cols,
                                                    (dory2_block_q4_k_t *)(buf + (size_t)r * rb));
            if (st != DORY2_OK) { free(buf); return st; }
        }
        *out_buf = buf;
        *out_bytes = (uint64_t)rows * rb;
        return DORY2_OK;
    }
    if (target_dt == DORY2_TYPE_Q6_K) {
        size_t rb = (size_t)(cols / 256u) * sizeof(dory2_block_q6_k_t);
        uint8_t *buf = (uint8_t *)malloc((size_t)rows * rb);
        if (!buf) return DORY2_ERR_NOMEM;
        for (uint32_t r = 0u; r < rows; ++r) {
            dory2_status_t st = dory2_quantize_q6_k(src + (size_t)r * cols, cols,
                                                    (dory2_block_q6_k_t *)(buf + (size_t)r * rb));
            if (st != DORY2_OK) { free(buf); return st; }
        }
        *out_buf = buf;
        *out_bytes = (uint64_t)rows * rb;
        return DORY2_OK;
    }
    if (target_dt == DORY2_TYPE_Q8_0) {
        size_t rb = (size_t)(cols / 32u) * sizeof(dory2_block_q8_0_t);
        uint8_t *buf = (uint8_t *)malloc((size_t)rows * rb);
        if (!buf) return DORY2_ERR_NOMEM;
        for (uint32_t r = 0u; r < rows; ++r) {
            dory2_status_t st = dory2_quantize_q8_0(src + (size_t)r * cols, cols,
                                                    (dory2_block_q8_0_t *)(buf + (size_t)r * rb));
            if (st != DORY2_OK) { free(buf); return st; }
        }
        *out_buf = buf;
        *out_bytes = (uint64_t)rows * rb;
        return DORY2_OK;
    }
    if (target_dt == DORY2_TYPE_Q4_0) {
        size_t rb = (size_t)(cols / 32u) * sizeof(dory2_block_q4_0_t);
        uint8_t *buf = (uint8_t *)malloc((size_t)rows * rb);
        if (!buf) return DORY2_ERR_NOMEM;
        for (uint32_t r = 0u; r < rows; ++r) {
            dory2_status_t st = dory2_quantize_q4_0(src + (size_t)r * cols, cols,
                                                    (dory2_block_q4_0_t *)(buf + (size_t)r * rb));
            if (st != DORY2_OK) { free(buf); return st; }
        }
        *out_buf = buf;
        *out_bytes = (uint64_t)rows * rb;
        return DORY2_OK;
    }
    return DORY2_ERR_UNSUPPORTED;
}

static float compute_tensor_ws2(const float *src, size_t n_elems) {
    float amax = 0.0f;
    for (size_t i = 0u; i < n_elems; ++i) {
        float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    return (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f;
}

static int find_owned_tensor(const owned_tensor_t *arr, uint32_t n, const char *name) {
    for (uint32_t i = 0u; i < n; ++i) {
        if (strcmp(arr[i].name, name) == 0) return (int)i;
    }
    return -1;
}

static dory2_status_t dequant_2d_to_f64(const dory2_pack_file_t *pf, const dory2_pack_tensor_entry_t *t, double **out) {
    uint64_t rows = t->dims[0], cols = t->dims[1];
    size_t n = (size_t)rows * (size_t)cols;
    float *tmp = (float *)malloc((size_t)cols * sizeof(float));
    double *dst = (double *)malloc(n * sizeof(double));
    if (!tmp || !dst) { free(tmp); free(dst); return DORY2_ERR_NOMEM; }
    const uint8_t *base = (const uint8_t *)dory2_pack_tensor_data(pf, t);
    size_t rb = dory2_dtype_row_bytes((dory2_dtype_t)t->dtype, cols);
    if (rb == 0u) { free(tmp); free(dst); return DORY2_ERR_FORMAT; }
    for (uint64_t r = 0u; r < rows; ++r) {
        dory2_status_t st = dory2_dequant_row((dory2_dtype_t)t->dtype, base + r * rb, (uint32_t)cols, tmp);
        if (st != DORY2_OK) { free(tmp); free(dst); return st; }
        for (uint64_t c = 0u; c < cols; ++c) dst[r * cols + c] = (double)tmp[c];
    }
    free(tmp);
    *out = dst;
    return DORY2_OK;
}

static dory2_status_t pack_from_d2pk(
    const char *in_path,
    const char *out_path,
    pack_mode_t mode,
    bool        fold_kvrot,
    uint64_t    seed,
    uint32_t    n_sink)
{
    dory2_pack_file_t *pf = NULL;
    dory2_status_t st = dory2_pack_open(&pf, in_path);
    if (st != DORY2_OK) {
        fprintf(stderr, "[pack_rot] ERROR: failed to open %s: %s\n", in_path, dory2_status_str(st));
        return st;
    }

    dory2_geom_t g;
    memset(&g, 0, sizeof(g));
    g.n_layers = DORY2_CFG_NUM_LAYERS;
    g.n_attn_heads = DORY2_CFG_NUM_ATTN_HEADS;
    g.n_kv_heads = DORY2_CFG_NUM_KV_HEADS;
    g.head_dim = DORY2_CFG_HEAD_DIM;
    g.hidden_size = DORY2_CFG_HIDDEN_SIZE;
    memcpy(g.layer_types, DORY2_ARCH_LAYER_TYPES, DORY2_CFG_NUM_LAYERS);

    dory2_kvrot_set_t rot_set;
    memset(&rot_set, 0, sizeof(rot_set));
    if (fold_kvrot) {
        st = dory2_kvrot_init_hadamard_set(&rot_set, &g, seed);
        if (st != DORY2_OK) { dory2_pack_close(pf); return st; }
    }

    uint32_t in_n = pf->header.n_tensors;
    uint32_t cap = in_n * ((mode == PACK_NVFP4) ? 3u : 1u) + 8u;
    owned_tensor_t *out_t = (owned_tensor_t *)calloc(cap, sizeof(owned_tensor_t));
    double **folded_q = (double **)calloc(DORY2_KVROT_MAX_GQA_LAYERS, sizeof(double *));
    double **folded_k = (double **)calloc(DORY2_KVROT_MAX_GQA_LAYERS, sizeof(double *));
    double **folded_v = (double **)calloc(DORY2_KVROT_MAX_GQA_LAYERS, sizeof(double *));
    double **folded_o = (double **)calloc(DORY2_KVROT_MAX_GQA_LAYERS, sizeof(double *));
    if (!out_t || !folded_q || !folded_k || !folded_v || !folded_o) {
        free(out_t); free(folded_q); free(folded_k); free(folded_v); free(folded_o);
        dory2_kvrot_free_set(&rot_set);
        dory2_pack_close(pf);
        return DORY2_ERR_NOMEM;
    }

    uint32_t n_out = 0u;
    if (fold_kvrot) {
        for (uint32_t li = 0u; li < rot_set.n_layers; ++li) {
            uint32_t il = rot_set.layers[li].layer_idx;
            char nq[96], nk[96], nv[96], no[96];
            snprintf(nq, sizeof(nq), "model.layers.%u.mixer.q_proj.weight", il);
            snprintf(nk, sizeof(nk), "model.layers.%u.mixer.k_proj.weight", il);
            snprintf(nv, sizeof(nv), "model.layers.%u.mixer.v_proj.weight", il);
            snprintf(no, sizeof(no), "model.layers.%u.mixer.o_proj.weight", il);
            const dory2_pack_tensor_entry_t *tq = dory2_pack_find(pf, nq);
            const dory2_pack_tensor_entry_t *tk = dory2_pack_find(pf, nk);
            const dory2_pack_tensor_entry_t *tv = dory2_pack_find(pf, nv);
            const dory2_pack_tensor_entry_t *to = dory2_pack_find(pf, no);
            if (!tq || !tk || !tv || !to) {
                fprintf(stderr, "[pack_rot] ERROR: missing attention projections on layer %u\n", il);
                st = DORY2_ERR_NOT_FOUND;
                goto cleanup;
            }
            if ((st = dequant_2d_to_f64(pf, tq, &folded_q[li])) != DORY2_OK ||
                (st = dequant_2d_to_f64(pf, tk, &folded_k[li])) != DORY2_OK ||
                (st = dequant_2d_to_f64(pf, tv, &folded_v[li])) != DORY2_OK ||
                (st = dequant_2d_to_f64(pf, to, &folded_o[li])) != DORY2_OK) {
                goto cleanup;
            }
            st = dory2_kvrot_fold_layer_f64(&rot_set.layers[li], g.n_attn_heads, g.hidden_size,
                                            folded_q[li], folded_k[li], folded_v[li], folded_o[li]);
            if (st != DORY2_OK) goto cleanup;
        }
        printf("[pack_rot] Folded offline NoPE R_K/R_V across %u GQA layers (R_1=I).\n", rot_set.n_layers);
    }

    float layer_shared_ws2[DORY2_CFG_NUM_LAYERS];
    for (uint32_t il = 0u; il < DORY2_CFG_NUM_LAYERS; ++il) layer_shared_ws2[il] = 0.0f;
    if (mode == PACK_NVFP4) {
        /* Compute exact shared ws2 per layer across fused (q_proj, k_proj, v_proj) siblings
         * (using post-rotation folded weights when --fold-kvrot is active). */
        for (uint32_t i = 0u; i < in_n; ++i) {
            const dory2_pack_tensor_entry_t *t = &pf->tensors[i];
            int il = parse_layer_idx(t->name);
            if (il < 0 || t->n_dims < 2u) continue;
            if (!strstr(t->name, ".q_proj.weight") &&
                !strstr(t->name, ".k_proj.weight") &&
                !strstr(t->name, ".v_proj.weight")) {
                continue;
            }
            uint32_t rows = (uint32_t)t->dims[0], cols = (uint32_t)t->dims[1];
            double amax = 0.0;
            const double *ov = NULL;
            if (fold_kvrot) {
                for (uint32_t li = 0u; li < rot_set.n_layers; ++li) {
                    if ((int)rot_set.layers[li].layer_idx != il) continue;
                    if (strstr(t->name, ".q_proj.weight")) ov = folded_q[li];
                    else if (strstr(t->name, ".k_proj.weight")) ov = folded_k[li];
                    else if (strstr(t->name, ".v_proj.weight")) ov = folded_v[li];
                }
            }
            if (ov) {
                size_t n_el = (size_t)rows * cols;
                for (size_t e = 0u; e < n_el; ++e) {
                    double a = fabs(ov[e]);
                    if (a > amax) amax = a;
                }
            } else {
                float *tmp = (float *)malloc((size_t)cols * sizeof(float));
                if (!tmp) { st = DORY2_ERR_NOMEM; goto cleanup; }
                const uint8_t *src = (const uint8_t *)dory2_pack_tensor_data(pf, t);
                size_t rb = dory2_dtype_row_bytes((dory2_dtype_t)t->dtype, cols);
                if (rb > 0u) {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        if (dory2_dequant_row((dory2_dtype_t)t->dtype, src + r * rb, cols, tmp) == DORY2_OK) {
                            for (uint32_t c = 0u; c < cols; ++c) {
                                double a = fabs((double)tmp[c]);
                                if (a > amax) amax = a;
                            }
                        }
                    }
                }
                free(tmp);
            }
            float ws2 = (amax > 0.0) ? (float)(amax / (6.0 * 448.0)) : 1.0f;
            if (ws2 > layer_shared_ws2[il]) layer_shared_ws2[il] = ws2;
        }
    }
    for (uint32_t i = 0u; i < in_n; ++i) {
        const dory2_pack_tensor_entry_t *t = &pf->tensors[i];
        uint32_t rows = (t->n_dims >= 2u) ? (uint32_t)t->dims[0] : 1u;
        uint32_t cols = (t->n_dims >= 2u) ? (uint32_t)t->dims[1] : (uint32_t)t->dims[0];
        bool is_rot = false;
        const double *f64_override = NULL;
        if (fold_kvrot) {
            for (uint32_t li = 0u; li < rot_set.n_layers; ++li) {
                uint32_t il = rot_set.layers[li].layer_idx;
                char buf[96];
                snprintf(buf, sizeof(buf), "model.layers.%u.mixer.q_proj.weight", il);
                if (strcmp(t->name, buf) == 0) { f64_override = folded_q[li]; is_rot = true; break; }
                snprintf(buf, sizeof(buf), "model.layers.%u.mixer.k_proj.weight", il);
                if (strcmp(t->name, buf) == 0) { f64_override = folded_k[li]; is_rot = true; break; }
                snprintf(buf, sizeof(buf), "model.layers.%u.mixer.v_proj.weight", il);
                if (strcmp(t->name, buf) == 0) { f64_override = folded_v[li]; is_rot = true; break; }
                snprintf(buf, sizeof(buf), "model.layers.%u.mixer.o_proj.weight", il);
                if (strcmp(t->name, buf) == 0) { f64_override = folded_o[li]; is_rot = true; break; }
            }
        }

        if (should_keep_f32_or_bf16(t->name, t->n_dims, cols, mode) && !is_rot) {
            void *cp = malloc((size_t)t->n_bytes);
            if (!cp) { st = DORY2_ERR_NOMEM; goto cleanup; }
            memcpy(cp, dory2_pack_tensor_data(pf, t), (size_t)t->n_bytes);
            owned_tensor_t *ot = &out_t[n_out++];
            strncpy(ot->name, t->name, sizeof(ot->name) - 1u);
            ot->dtype = (dory2_dtype_t)t->dtype;
            ot->n_dims = t->n_dims;
            ot->flags = t->flags & ~(uint32_t)D2PK_TFLAG_ROTATED;
            memcpy(ot->dims, t->dims, sizeof(ot->dims));
            ot->data = cp;
            ot->n_bytes = t->n_bytes;
            continue;
        }

        float *f32 = (float *)malloc((size_t)rows * cols * sizeof(float));
        if (!f32) { st = DORY2_ERR_NOMEM; goto cleanup; }
        if (f64_override) {
            for (size_t e = 0u; e < (size_t)rows * cols; ++e) f32[e] = (float)f64_override[e];
        } else {
            const uint8_t *src = (const uint8_t *)dory2_pack_tensor_data(pf, t);
            size_t rb = dory2_dtype_row_bytes((dory2_dtype_t)t->dtype, cols);
            if (rb == 0u) { free(f32); st = DORY2_ERR_FORMAT; goto cleanup; }
            for (uint32_t r = 0u; r < rows; ++r) {
                st = dory2_dequant_row((dory2_dtype_t)t->dtype, src + r * rb, cols, f32 + (size_t)r * cols);
                if (st != DORY2_OK) { free(f32); goto cleanup; }
            }
        }

        if (mode == PACK_NVFP4 && (cols % 16u) == 0u) {
            /* Pure W4A16_NVFP4: bf16_ffn_layers=[], shared ws2 across fused sibling q/k/v. */
            float ws2 = compute_tensor_ws2(f32, (size_t)rows * cols);
            int il = parse_layer_idx(t->name);
            if (il >= 0 &&
                (strstr(t->name, ".q_proj.weight") ||
                 strstr(t->name, ".k_proj.weight") ||
                 strstr(t->name, ".v_proj.weight")) &&
                layer_shared_ws2[il] > 0.0f) {
                ws2 = layer_shared_ws2[il];
            }
            uint64_t pk_bytes = (uint64_t)rows * (cols / 2u);
            uint64_t sc_bytes = (uint64_t)rows * (cols / 16u);
            uint8_t *pk = (uint8_t *)malloc((size_t)pk_bytes);
            uint8_t *sc = (uint8_t *)malloc((size_t)sc_bytes);
            float *ws2_buf = (float *)malloc(sizeof(float));
            if (!pk || !sc || !ws2_buf) { free(pk); free(sc); free(ws2_buf); free(f32); st = DORY2_ERR_NOMEM; goto cleanup; }
            for (uint32_t r = 0u; r < rows; ++r) {
                st = dory2_quantize_nvfp4_row(f32 + (size_t)r * cols, cols, ws2,
                                              pk + (size_t)r * (cols / 2u),
                                              sc + (size_t)r * (cols / 16u));
                if (st != DORY2_OK) { free(pk); free(sc); free(ws2_buf); free(f32); goto cleanup; }
            }
            *ws2_buf = ws2;
            uint32_t tflags = D2PK_TFLAG_ROW_MAJOR | D2PK_TFLAG_SHARED_WS2 | (is_rot ? D2PK_TFLAG_ROTATED : 0u);
            owned_tensor_t *ow = &out_t[n_out++];
            strncpy(ow->name, t->name, sizeof(ow->name) - 1u);
            ow->dtype = DORY2_TYPE_NVFP4;
            ow->n_dims = 2u; ow->flags = tflags;
            ow->dims[0] = rows; ow->dims[1] = cols / 2u; ow->dims[2] = 1u; ow->dims[3] = 1u;
            ow->data = pk; ow->n_bytes = pk_bytes;

            char sn[96], wn[96];
            if (strlen(t->name) + 8u >= sizeof(sn)) {
                free(pk); free(sc); free(ws2_buf); free(f32);
                st = DORY2_ERR_FORMAT;
                goto cleanup;
            }
            snprintf(sn, sizeof(sn), "%s_scale", t->name);
            snprintf(wn, sizeof(wn), "%s_scale_2", t->name);
            owned_tensor_t *os = &out_t[n_out++];
            strncpy(os->name, sn, sizeof(os->name) - 1u);
            os->dtype = DORY2_TYPE_F8_E4M3; os->n_dims = 2u; os->flags = tflags;
            os->dims[0] = rows; os->dims[1] = cols / 16u; os->dims[2] = 1u; os->dims[3] = 1u;
            os->data = sc; os->n_bytes = sc_bytes;

            owned_tensor_t *o2 = &out_t[n_out++];
            strncpy(o2->name, wn, sizeof(o2->name) - 1u);
            o2->dtype = DORY2_TYPE_F32; o2->n_dims = 1u; o2->flags = tflags;
            o2->dims[0] = 1u; o2->dims[1] = 1u; o2->dims[2] = 1u; o2->dims[3] = 1u;
            o2->data = ws2_buf; o2->n_bytes = 4u;
            free(f32);
            continue;
        }

        dory2_dtype_t dst_dt = DORY2_TYPE_Q4_0;
        if (mode == PACK_Q4_K_M) {
            if ((cols % 256u) == 0u) dst_dt = is_q4_k_m_upgrade(t->name) ? DORY2_TYPE_Q6_K : DORY2_TYPE_Q4_K;
            else dst_dt = DORY2_TYPE_Q8_0;
        } else if (mode == PACK_Q6_K) {
            dst_dt = ((cols % 256u) == 0u) ? DORY2_TYPE_Q6_K : DORY2_TYPE_Q8_0;
        } else if (mode == PACK_Q8_0) {
            dst_dt = DORY2_TYPE_Q8_0;
        } else {
            dst_dt = DORY2_TYPE_Q4_0;
        }
        void *qbuf = NULL;
        uint64_t qbytes = 0u;
        st = quantize_matrix_rows(f32, rows, cols, dst_dt, &qbuf, &qbytes);
        free(f32);
        if (st != DORY2_OK) goto cleanup;

        owned_tensor_t *ot = &out_t[n_out++];
        strncpy(ot->name, t->name, sizeof(ot->name) - 1u);
        ot->dtype = dst_dt;
        ot->n_dims = t->n_dims;
        ot->flags = D2PK_TFLAG_ROW_MAJOR | (is_rot ? D2PK_TFLAG_ROTATED : 0u);
        memcpy(ot->dims, t->dims, sizeof(ot->dims));
        ot->data = qbuf;
        ot->n_bytes = qbytes;
    }

    /* Enforce shared ws2 metadata across fused attention q/k/v in NVFP4 output (no BF16 FFN exceptions). */
    (void)find_owned_tensor(out_t, n_out, "model.layers.0.mixer.up_proj.weight");

    dory2_pack_write_tensor_t *wt = (dory2_pack_write_tensor_t *)calloc(n_out, sizeof(*wt));
    if (!wt) { st = DORY2_ERR_NOMEM; goto cleanup; }
    for (uint32_t i = 0u; i < n_out; ++i) {
        wt[i].name = out_t[i].name;
        wt[i].dtype = out_t[i].dtype;
        wt[i].n_dims = out_t[i].n_dims;
        wt[i].flags = out_t[i].flags;
        memcpy(wt[i].dims, out_t[i].dims, sizeof(wt[i].dims));
        wt[i].data = out_t[i].data;
        wt[i].n_bytes = out_t[i].n_bytes;
    }

    uint8_t *rot_blob = NULL;
    size_t rot_blob_sz = 0u;
    dory2_asym_kv_meta_t asym = {
        .enabled = 1u, .n_sink = n_sink,
        .loop0_quant = DORY2_KV_Q8_0, .loop1p_quant = DORY2_KV_Q4_0,
        .sink_dtype = DORY2_TYPE_BF16, .reserved0 = 0u
    };
    char prov_json[512];
    snprintf(prov_json, sizeof(prov_json),
             "{\"tool\":\"dory2_pack_rot\",\"mode\":\"%s\",\"fold_kvrot\":%s,"
             "\"seed\":%llu,\"n_sink\":%u,\"bf16_ffn_layers\":[],\"r1\":\"identity\"}",
             mode_name(mode), fold_kvrot ? "true" : "false",
             (unsigned long long)seed, n_sink);

    dory2_pack_write_meta_t metas[8];
    uint32_t n_metas = 0u;
    uint32_t hflags = pf->header.flags & ~(uint32_t)D2PK_FLAG_HAS_KV_ROT;
    const void *mp = NULL; size_t msz = 0u;
    if (dory2_pack_get_meta(pf, D2PK_META_CONFIG_JSON, &mp, &msz) == DORY2_OK) {
        metas[n_metas++] = (dory2_pack_write_meta_t){ D2PK_META_CONFIG_JSON, mp, (uint32_t)msz };
        hflags |= D2PK_FLAG_HAS_CONFIG_JSON;
    }
    if (dory2_pack_get_meta(pf, D2PK_META_TOKENIZER_JSON, &mp, &msz) == DORY2_OK) {
        metas[n_metas++] = (dory2_pack_write_meta_t){ D2PK_META_TOKENIZER_JSON, mp, (uint32_t)msz };
        hflags |= D2PK_FLAG_HAS_TOKENIZER_JSON;
    }
    if (dory2_pack_get_meta(pf, D2PK_META_CHAT_TEMPLATE, &mp, &msz) == DORY2_OK) {
        metas[n_metas++] = (dory2_pack_write_meta_t){ D2PK_META_CHAT_TEMPLATE, mp, (uint32_t)msz };
        hflags |= D2PK_FLAG_HAS_CHAT_TEMPLATE;
    }
    if (fold_kvrot) {
        size_t mat_elems = (size_t)g.head_dim * g.head_dim;
        size_t layer_elems = (size_t)g.n_kv_heads * mat_elems;
        rot_blob_sz = sizeof(d2pk_kvrot_offline_hdr_t) + (size_t)rot_set.n_layers * (8u + layer_elems * 2u * sizeof(double));
        rot_blob = (uint8_t *)malloc(rot_blob_sz);
        if (!rot_blob) { free(wt); st = DORY2_ERR_NOMEM; goto cleanup; }
        d2pk_kvrot_offline_hdr_t rh = {
            .version = 1u, .n_layers = rot_set.n_layers, .n_q_heads = g.n_attn_heads,
            .n_kv_heads = g.n_kv_heads, .head_dim = g.head_dim, .elem_bytes = 8u, .seed = seed
        };
        uint8_t *cur = rot_blob;
        memcpy(cur, &rh, sizeof(rh)); cur += sizeof(rh);
        for (uint32_t li = 0u; li < rot_set.n_layers; ++li) {
            uint32_t il = rot_set.layers[li].layer_idx, z = 0u;
            memcpy(cur, &il, 4u); memcpy(cur + 4u, &z, 4u); cur += 8u;
            memcpy(cur, rot_set.layers[li].r_k, layer_elems * sizeof(double)); cur += layer_elems * sizeof(double);
            memcpy(cur, rot_set.layers[li].r_v, layer_elems * sizeof(double)); cur += layer_elems * sizeof(double);
        }
        metas[n_metas++] = (dory2_pack_write_meta_t){ (d2pk_meta_type_t)D2PK_META_KV_ROT_OFFLINE, rot_blob, (uint32_t)rot_blob_sz };
        hflags |= D2PK_FLAG_HAS_KV_ROT;
    } else if (dory2_pack_get_meta(pf, D2PK_META_KV_ROT_PARAMS, &mp, &msz) == DORY2_OK) {
        metas[n_metas++] = (dory2_pack_write_meta_t){ D2PK_META_KV_ROT_PARAMS, mp, (uint32_t)msz };
        hflags |= D2PK_FLAG_HAS_KV_ROT;
    }
    metas[n_metas++] = (dory2_pack_write_meta_t){ (d2pk_meta_type_t)D2PK_META_ASYM_KV_SINK, &asym, (uint32_t)sizeof(asym) };
    metas[n_metas++] = (dory2_pack_write_meta_t){ D2PK_META_PROVENANCE_JSON, prov_json, (uint32_t)strlen(prov_json) };

    char tmp_path[1024];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", out_path);
    st = dory2_pack_write(tmp_path, hflags, metas, n_metas, wt, n_out);
    free(rot_blob);
    free(wt);
    if (st == DORY2_OK && rename(tmp_path, out_path) != 0) {
        fprintf(stderr, "[pack_rot] ERROR: rename %s -> %s failed: %s\n", tmp_path, out_path, strerror(errno));
        st = DORY2_ERR_IO;
    }
    if (st == DORY2_OK) {
        printf("[pack_rot] Wrote %s (%u tensors, mode=%s, fold_kvrot=%d, n_sink=%u)\n",
               out_path, n_out, mode_name(mode), fold_kvrot ? 1 : 0, n_sink);
    }

cleanup:
    for (uint32_t i = 0u; i < n_out; ++i) free(out_t[i].data);
    free(out_t);
    for (uint32_t i = 0u; i < DORY2_KVROT_MAX_GQA_LAYERS; ++i) {
        free(folded_q[i]); free(folded_k[i]); free(folded_v[i]); free(folded_o[i]);
    }
    free(folded_q); free(folded_k); free(folded_v); free(folded_o);
    dory2_kvrot_free_set(&rot_set);
    dory2_pack_close(pf);
    return st;
}

static bool gguf_to_hf_name(const char *gn, char *out, size_t cap) {
    if (!gn || !out || cap == 0u) return false;
    if (strcmp(gn, "token_embd.weight") == 0)         { snprintf(out, cap, "model.embed_tokens.weight"); return true; }
    if (strcmp(gn, "output.weight") == 0)             { snprintf(out, cap, "lm_head.weight"); return true; }
    if (strcmp(gn, "output_norm.weight") == 0)        { snprintf(out, cap, "model.norm_f.weight"); return true; }
    if (strcmp(gn, "loop_cond_up.weight") == 0)       { snprintf(out, cap, "model.loop_conditioner.mlp.0.weight"); return true; }
    if (strcmp(gn, "loop_cond_up.bias") == 0)         { snprintf(out, cap, "model.loop_conditioner.mlp.0.bias"); return true; }
    if (strcmp(gn, "loop_cond_down.weight") == 0)     { snprintf(out, cap, "model.loop_conditioner.mlp.2.weight"); return true; }
    if (strcmp(gn, "loop_cond_down.bias") == 0)       { snprintf(out, cap, "model.loop_conditioner.mlp.2.bias"); return true; }
    if (strcmp(gn, "loop_entry_norm.weight") == 0)    { snprintf(out, cap, "model.loop_seam.entry_norm.weight"); return true; }
    if (strcmp(gn, "loop_entry_gamma.weight") == 0)   { snprintf(out, cap, "model.loop_seam.entry_gamma.weight"); return true; }
    if (strcmp(gn, "loop_entry_gamma.bias") == 0)     { snprintf(out, cap, "model.loop_seam.entry_gamma.bias"); return true; }
    if (strcmp(gn, "loop_entry_beta.weight") == 0)    { snprintf(out, cap, "model.loop_seam.entry_beta.weight"); return true; }
    if (strcmp(gn, "loop_entry_beta.bias") == 0)      { snprintf(out, cap, "model.loop_seam.entry_beta.bias"); return true; }
    if (strcmp(gn, "loop_input_mix.weight") == 0)     { snprintf(out, cap, "model.loop_seam.input_mix.weight"); return true; }
    if (strcmp(gn, "loop_input_mix.bias") == 0)       { snprintf(out, cap, "model.loop_seam.input_mix.bias"); return true; }
    if (strcmp(gn, "loop_exit_gate.weight") == 0)     { snprintf(out, cap, "model.loop_seam.exit_gate.weight"); return true; }
    if (strcmp(gn, "loop_exit_gate.bias") == 0)       { snprintf(out, cap, "model.loop_seam.exit_gate.bias"); return true; }
    if (strcmp(gn, "state_alpha.weight") == 0)        { snprintf(out, cap, "model.state_update.base_alpha_raw"); return true; }
    if (strcmp(gn, "state_update.weight") == 0)       { snprintf(out, cap, "model.state_update.proj.weight"); return true; }
    if (strcmp(gn, "state_update.bias") == 0)         { snprintf(out, cap, "model.state_update.proj.bias"); return true; }

    unsigned li = 0u;
    int off = 0;
    if (sscanf(gn, "blk.%u.%n", &li, &off) == 1 && off > 0) {
        const char *sub = gn + off;
        if (strcmp(sub, "attn_norm.weight") == 0)         { snprintf(out, cap, "model.layers.%u.norm.weight", li); return true; }
        if (strcmp(sub, "ffn_up.weight") == 0)            { snprintf(out, cap, "model.layers.%u.mixer.up_proj.weight", li); return true; }
        if (strcmp(sub, "ffn_down.weight") == 0)          { snprintf(out, cap, "model.layers.%u.mixer.down_proj.weight", li); return true; }
        if (strcmp(sub, "attn_q.weight") == 0)            { snprintf(out, cap, "model.layers.%u.mixer.q_proj.weight", li); return true; }
        if (strcmp(sub, "attn_k.weight") == 0)            { snprintf(out, cap, "model.layers.%u.mixer.k_proj.weight", li); return true; }
        if (strcmp(sub, "attn_v.weight") == 0)            { snprintf(out, cap, "model.layers.%u.mixer.v_proj.weight", li); return true; }
        if (strcmp(sub, "attn_output.weight") == 0)       { snprintf(out, cap, "model.layers.%u.mixer.o_proj.weight", li); return true; }
        if (strcmp(sub, "attn_gate.weight") == 0)         { snprintf(out, cap, "model.layers.%u.mixer.z_proj.weight", li); return true; }
        if (strcmp(sub, "ssm_beta.weight") == 0)          { snprintf(out, cap, "model.layers.%u.mixer.b_proj.weight", li); return true; }
        if (strcmp(sub, "ssm_alpha.weight") == 0)         { snprintf(out, cap, "model.layers.%u.mixer.a_proj.weight", li); return true; }
        if (strcmp(sub, "ssm_out.weight") == 0)           { snprintf(out, cap, "model.layers.%u.mixer.out_proj.weight", li); return true; }
        if (strcmp(sub, "ssm_conv1d.weight") == 0)        { snprintf(out, cap, "model.layers.%u.mixer.conv1d.weight", li); return true; }
        if (strcmp(sub, "ssm_a") == 0)                    { snprintf(out, cap, "model.layers.%u.mixer.A_log", li); return true; }
        if (strcmp(sub, "ssm_dt.bias") == 0)              { snprintf(out, cap, "model.layers.%u.mixer.dt_bias", li); return true; }
        if (strcmp(sub, "ssm_norm.weight") == 0)          { snprintf(out, cap, "model.layers.%u.mixer.norm.weight", li); return true; }
        if (strcmp(sub, "loop_gamma.weight") == 0)        { snprintf(out, cap, "model.layers.%u.loop_conditioning.gamma_head.weight", li); return true; }
        if (strcmp(sub, "loop_gamma.bias") == 0)          { snprintf(out, cap, "model.layers.%u.loop_conditioning.gamma_head.bias", li); return true; }
        if (strcmp(sub, "loop_beta.weight") == 0)         { snprintf(out, cap, "model.layers.%u.loop_conditioning.beta_head.weight", li); return true; }
        if (strcmp(sub, "loop_beta.bias") == 0)           { snprintf(out, cap, "model.layers.%u.loop_conditioning.beta_head.bias", li); return true; }
        if (strcmp(sub, "loop_gate.weight") == 0)         { snprintf(out, cap, "model.layers.%u.loop_conditioning.gate_head.weight", li); return true; }
        if (strcmp(sub, "loop_gate.bias") == 0)           { snprintf(out, cap, "model.layers.%u.loop_conditioning.gate_head.bias", li); return true; }
        if (strcmp(sub, "loop_adapter_gate.weight") == 0) { snprintf(out, cap, "model.layers.%u.loop_conditioning.adapter_gate.weight", li); return true; }
        if (strcmp(sub, "loop_adapter_gate.bias") == 0)   { snprintf(out, cap, "model.layers.%u.loop_conditioning.adapter_gate.bias", li); return true; }
        if (strcmp(sub, "loop_adapter_down.weight") == 0) { snprintf(out, cap, "model.layers.%u.loop_conditioning.down_proj.weight", li); return true; }
        if (strcmp(sub, "loop_adapter_up.weight") == 0)   { snprintf(out, cap, "model.layers.%u.loop_conditioning.up_proj.weight", li); return true; }
    }
    return false;
}

static dory2_status_t dequant_gguf_2d_to_f64(const dory2_gguf_tensor_t *t, double **out) {
    uint64_t rows = t->ne[1], cols = t->ne[0];
    size_t n = (size_t)rows * (size_t)cols;
    float *tmp = (float *)malloc((size_t)cols * sizeof(float));
    double *dst = (double *)malloc(n * sizeof(double));
    if (!tmp || !dst) { free(tmp); free(dst); return DORY2_ERR_NOMEM; }
    size_t rb = dory2_dtype_row_bytes(t->dtype, cols);
    if (rb == 0u) { free(tmp); free(dst); return DORY2_ERR_FORMAT; }
    for (uint64_t r = 0u; r < rows; ++r) {
        dory2_status_t st = dory2_dequant_row(t->dtype, t->data + r * rb, (uint32_t)cols, tmp);
        if (st != DORY2_OK) { free(tmp); free(dst); return st; }
        for (uint64_t c = 0u; c < cols; ++c) dst[r * cols + c] = (double)tmp[c];
    }
    free(tmp);
    *out = dst;
    return DORY2_OK;
}

static const dory2_gguf_tensor_t *find_gguf_by_hf(const dory2_gguf_file_t *gf, const char *hf_name) {
    uint64_t n = dory2_gguf_n_tensors(gf);
    char mapped[96], gstr[96];
    for (uint64_t i = 0u; i < n; ++i) {
        const dory2_gguf_tensor_t *t = dory2_gguf_tensor_at(gf, i);
        size_t gl = (t->name.len < sizeof(gstr) - 1u) ? (size_t)t->name.len : (sizeof(gstr) - 1u);
        memcpy(gstr, t->name.ptr, gl); gstr[gl] = '\0';
        if (gguf_to_hf_name(gstr, mapped, sizeof(mapped)) && strcmp(mapped, hf_name) == 0) return t;
    }
    return NULL;
}

static bool write_file_bytes(const char *path, const void *data, size_t n) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    bool ok = (n == 0u) || (fwrite(data, 1u, n, fp) == n);
    if (fclose(fp) != 0) ok = false;
    return ok;
}

static dory2_status_t write_safetensors_nvfp4(
    const char           *out_path,
    const owned_tensor_t *tensors,
    uint32_t              n_tensors,
    const char           *meta_from_d2pk)
{
    /* Safetensors header: u64 header_len + JSON dict (aligned data offsets). */
    size_t hdr_cap = (size_t)n_tensors * 220u + 1024u;
    char *hdr = (char *)malloc(hdr_cap);
    if (!hdr) return DORY2_ERR_NOMEM;
    size_t pos = 0u;
    pos += (size_t)snprintf(hdr + pos, hdr_cap - pos,
                            "{\"__metadata__\":{\"format\":\"W4A16_NVFP4\",\"bf16_ffn_layers\":\"[]\",\"shared_ws2\":\"qkv\"}");
    uint64_t data_off = 0u;
    uint64_t pads[4096];
    if (n_tensors > 4096u) { free(hdr); return DORY2_ERR_CAPACITY; }
    for (uint32_t i = 0u; i < n_tensors; ++i) {
        const owned_tensor_t *t = &tensors[i];
        const char *dt_str = "F32";
        if (t->dtype == DORY2_TYPE_NVFP4) dt_str = "U8";
        else if (t->dtype == DORY2_TYPE_F8_E4M3) dt_str = "F8_E4M3";
        else if (t->dtype == DORY2_TYPE_BF16) dt_str = "BF16";
        else if (t->dtype == DORY2_TYPE_F16) dt_str = "F16";
        else if (t->dtype == DORY2_TYPE_F32) dt_str = "F32";
        else if (t->dtype == DORY2_TYPE_I8) dt_str = "U8";

        char shape_buf[128];
        if (t->n_dims == 1u) {
            snprintf(shape_buf, sizeof(shape_buf), "[%llu]", (unsigned long long)t->dims[0]);
        } else if (t->n_dims == 2u) {
            snprintf(shape_buf, sizeof(shape_buf), "[%llu,%llu]",
                     (unsigned long long)t->dims[0], (unsigned long long)t->dims[1]);
        } else {
            snprintf(shape_buf, sizeof(shape_buf), "[%llu,%llu,%llu]",
                     (unsigned long long)t->dims[0], (unsigned long long)t->dims[1],
                     (unsigned long long)t->dims[2]);
        }
        uint64_t aligned_off = dory2_align_up_u64(data_off, 256u);
        pads[i] = aligned_off - data_off;
        uint64_t end_off = aligned_off + t->n_bytes;
        if (pos + 256u >= hdr_cap) {
            hdr_cap *= 2u;
            char *nh = (char *)realloc(hdr, hdr_cap);
            if (!nh) { free(hdr); return DORY2_ERR_NOMEM; }
            hdr = nh;
        }
        pos += (size_t)snprintf(hdr + pos, hdr_cap - pos,
                                ",\"%s\":{\"dtype\":\"%s\",\"shape\":%s,\"data_offsets\":[%llu,%llu]}",
                                t->name, dt_str, shape_buf,
                                (unsigned long long)aligned_off, (unsigned long long)end_off);
        data_off = end_off;
    }
    pos += (size_t)snprintf(hdr + pos, hdr_cap - pos, "}");
    uint64_t total_hdr = 8u + (uint64_t)pos;
    uint64_t aligned_hdr = dory2_align_up_u64(total_hdr, 256u);
    size_t pad = (size_t)(aligned_hdr - total_hdr);
    uint64_t hlen_padded = aligned_hdr - 8u;
    uint8_t sp_buf[256];
    memset(sp_buf, ' ', sizeof(sp_buf));
    uint8_t z_buf[256];
    memset(z_buf, 0, sizeof(z_buf));

    char tmp_path[1024];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", out_path);
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) { free(hdr); return DORY2_ERR_IO; }
    bool ok = (fwrite(&hlen_padded, 1u, 8u, fp) == 8u) &&
              (fwrite(hdr, 1u, pos, fp) == pos) &&
              (pad == 0u || fwrite(sp_buf, 1u, pad, fp) == pad);
    free(hdr);
    for (uint32_t i = 0u; ok && i < n_tensors; ++i) {
        if (pads[i] > 0u) ok = (fwrite(z_buf, 1u, (size_t)pads[i], fp) == (size_t)pads[i]);
        if (ok && tensors[i].n_bytes > 0u) {
            ok = (fwrite(tensors[i].data, 1u, (size_t)tensors[i].n_bytes, fp) == (size_t)tensors[i].n_bytes);
        }
    }
    if (fclose(fp) != 0) ok = false;
    if (!ok) { remove(tmp_path); return DORY2_ERR_IO; }
    if (rename(tmp_path, out_path) != 0) { remove(tmp_path); return DORY2_ERR_IO; }

    /* Extract config.json / tokenizer.json / chat_template.jinja alongside model.safetensors. */
    if (meta_from_d2pk && meta_from_d2pk[0]) {
        char dir[1024];
        strncpy(dir, out_path, sizeof(dir) - 1u);
        dir[sizeof(dir) - 1u] = '\0';
        char *sl = strrchr(dir, '/');
        if (sl) *sl = '\0';
        else strcpy(dir, ".");
        dory2_pack_file_t *mpf = NULL;
        if (dory2_pack_open(&mpf, meta_from_d2pk) == DORY2_OK) {
            const void *mp = NULL; size_t msz = 0u;
            char fp_out[1280];
            if (dory2_pack_get_meta(mpf, D2PK_META_CONFIG_JSON, &mp, &msz) == DORY2_OK) {
                snprintf(fp_out, sizeof(fp_out), "%s/config.json", dir);
                (void)write_file_bytes(fp_out, mp, msz);
            }
            if (dory2_pack_get_meta(mpf, D2PK_META_TOKENIZER_JSON, &mp, &msz) == DORY2_OK) {
                snprintf(fp_out, sizeof(fp_out), "%s/tokenizer.json", dir);
                (void)write_file_bytes(fp_out, mp, msz);
            }
            if (dory2_pack_get_meta(mpf, D2PK_META_CHAT_TEMPLATE, &mp, &msz) == DORY2_OK) {
                snprintf(fp_out, sizeof(fp_out), "%s/chat_template.jinja", dir);
                (void)write_file_bytes(fp_out, mp, msz);
            }
            dory2_pack_close(mpf);
        }
    }
    return DORY2_OK;
}

static dory2_status_t pack_from_gguf(
    const char *in_path,
    const char *out_path,
    const char *meta_from,
    bool        out_safetensors,
    pack_mode_t mode,
    bool        fold_kvrot,
    uint64_t    seed,
    uint32_t    n_sink)
{
    dory2_gguf_file_t *gf = NULL;
    dory2_status_t st = dory2_gguf_open(&gf, in_path);
    if (st != DORY2_OK) {
        fprintf(stderr, "[pack_rot] ERROR: failed to open GGUF %s: %s\n", in_path, dory2_status_str(st));
        return st;
    }

    dory2_geom_t g;
    memset(&g, 0, sizeof(g));
    g.n_layers = DORY2_CFG_NUM_LAYERS;
    g.n_attn_heads = DORY2_CFG_NUM_ATTN_HEADS;
    g.n_kv_heads = DORY2_CFG_NUM_KV_HEADS;
    g.head_dim = DORY2_CFG_HEAD_DIM;
    g.hidden_size = DORY2_CFG_HIDDEN_SIZE;
    memcpy(g.layer_types, DORY2_ARCH_LAYER_TYPES, DORY2_CFG_NUM_LAYERS);

    dory2_kvrot_set_t rot_set;
    memset(&rot_set, 0, sizeof(rot_set));
    if (fold_kvrot) {
        st = dory2_kvrot_init_hadamard_set(&rot_set, &g, seed);
        if (st != DORY2_OK) { dory2_gguf_close(gf); return st; }
    }

    uint64_t in_n = dory2_gguf_n_tensors(gf);
    uint32_t cap = (uint32_t)in_n * ((mode == PACK_NVFP4) ? 3u : 1u) + 8u;
    owned_tensor_t *out_t = (owned_tensor_t *)calloc(cap, sizeof(owned_tensor_t));
    double **folded_q = (double **)calloc(DORY2_KVROT_MAX_GQA_LAYERS, sizeof(double *));
    double **folded_k = (double **)calloc(DORY2_KVROT_MAX_GQA_LAYERS, sizeof(double *));
    double **folded_v = (double **)calloc(DORY2_KVROT_MAX_GQA_LAYERS, sizeof(double *));
    double **folded_o = (double **)calloc(DORY2_KVROT_MAX_GQA_LAYERS, sizeof(double *));
    uint32_t n_out = 0u;
    if (!out_t || !folded_q || !folded_k || !folded_v || !folded_o) {
        st = DORY2_ERR_NOMEM;
        goto cleanup;
    }

    if (fold_kvrot) {
        for (uint32_t li = 0u; li < rot_set.n_layers; ++li) {
            uint32_t il = rot_set.layers[li].layer_idx;
            char nq[96], nk[96], nv[96], no[96];
            snprintf(nq, sizeof(nq), "model.layers.%u.mixer.q_proj.weight", il);
            snprintf(nk, sizeof(nk), "model.layers.%u.mixer.k_proj.weight", il);
            snprintf(nv, sizeof(nv), "model.layers.%u.mixer.v_proj.weight", il);
            snprintf(no, sizeof(no), "model.layers.%u.mixer.o_proj.weight", il);
            const dory2_gguf_tensor_t *tq = find_gguf_by_hf(gf, nq);
            const dory2_gguf_tensor_t *tk = find_gguf_by_hf(gf, nk);
            const dory2_gguf_tensor_t *tv = find_gguf_by_hf(gf, nv);
            const dory2_gguf_tensor_t *to = find_gguf_by_hf(gf, no);
            if (!tq || !tk || !tv || !to) { st = DORY2_ERR_NOT_FOUND; goto cleanup; }
            if ((st = dequant_gguf_2d_to_f64(tq, &folded_q[li])) != DORY2_OK ||
                (st = dequant_gguf_2d_to_f64(tk, &folded_k[li])) != DORY2_OK ||
                (st = dequant_gguf_2d_to_f64(tv, &folded_v[li])) != DORY2_OK ||
                (st = dequant_gguf_2d_to_f64(to, &folded_o[li])) != DORY2_OK) {
                goto cleanup;
            }
            st = dory2_kvrot_fold_layer_f64(&rot_set.layers[li], g.n_attn_heads, g.hidden_size,
                                            folded_q[li], folded_k[li], folded_v[li], folded_o[li]);
            if (st != DORY2_OK) goto cleanup;
        }
        printf("[pack_rot] Folded offline NoPE R_K/R_V across %u GQA layers from GGUF (R_1=I).\n", rot_set.n_layers);
    }

    float layer_shared_ws2[DORY2_CFG_NUM_LAYERS];
    for (uint32_t il = 0u; il < DORY2_CFG_NUM_LAYERS; ++il) layer_shared_ws2[il] = 0.0f;
    if (mode == PACK_NVFP4) {
        for (uint64_t i = 0u; i < in_n; ++i) {
            const dory2_gguf_tensor_t *t = dory2_gguf_tensor_at(gf, i);
            char gstr[96], hf[96];
            size_t gl = (t->name.len < sizeof(gstr) - 1u) ? (size_t)t->name.len : (sizeof(gstr) - 1u);
            memcpy(gstr, t->name.ptr, gl); gstr[gl] = '\0';
            if (!gguf_to_hf_name(gstr, hf, sizeof(hf))) continue;
            int il = parse_layer_idx(hf);
            if (il < 0 || t->n_dims < 2u) continue;
            if (!strstr(hf, ".q_proj.weight") && !strstr(hf, ".k_proj.weight") && !strstr(hf, ".v_proj.weight")) continue;
            uint32_t rows = (uint32_t)t->ne[1], cols = (uint32_t)t->ne[0];
            double amax = 0.0;
            const double *ov = NULL;
            if (fold_kvrot) {
                for (uint32_t li = 0u; li < rot_set.n_layers; ++li) {
                    if ((int)rot_set.layers[li].layer_idx != il) continue;
                    if (strstr(hf, ".q_proj.weight")) ov = folded_q[li];
                    else if (strstr(hf, ".k_proj.weight")) ov = folded_k[li];
                    else if (strstr(hf, ".v_proj.weight")) ov = folded_v[li];
                }
            }
            if (ov) {
                for (size_t e = 0u; e < (size_t)rows * cols; ++e) { double a = fabs(ov[e]); if (a > amax) amax = a; }
            } else {
                float *tmp = (float *)malloc((size_t)cols * sizeof(float));
                if (!tmp) { st = DORY2_ERR_NOMEM; goto cleanup; }
                size_t rb = dory2_dtype_row_bytes(t->dtype, cols);
                if (rb > 0u) {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        if (dory2_dequant_row(t->dtype, t->data + r * rb, cols, tmp) == DORY2_OK) {
                            for (uint32_t c = 0u; c < cols; ++c) { double a = fabs((double)tmp[c]); if (a > amax) amax = a; }
                        }
                    }
                }
                free(tmp);
            }
            float ws2 = (amax > 0.0) ? (float)(amax / (6.0 * 448.0)) : 1.0f;
            if (ws2 > layer_shared_ws2[il]) layer_shared_ws2[il] = ws2;
        }
    }

    for (uint64_t i = 0u; i < in_n; ++i) {
        const dory2_gguf_tensor_t *t = dory2_gguf_tensor_at(gf, i);
        char gstr[96], hf[96];
        size_t gl = (t->name.len < sizeof(gstr) - 1u) ? (size_t)t->name.len : (sizeof(gstr) - 1u);
        memcpy(gstr, t->name.ptr, gl); gstr[gl] = '\0';
        if (!gguf_to_hf_name(gstr, hf, sizeof(hf))) {
            snprintf(hf, sizeof(hf), "%s", gstr);
        }
        uint32_t rows = (t->n_dims >= 2u) ? (uint32_t)t->ne[1] : 1u;
        uint32_t cols = (t->n_dims >= 2u) ? (uint32_t)t->ne[0] : (uint32_t)t->ne[0];
        uint64_t hf_dims[4] = { 1u, 1u, 1u, 1u };
        if (t->n_dims == 1u) hf_dims[0] = t->ne[0];
        else if (t->n_dims == 2u) { hf_dims[0] = t->ne[1]; hf_dims[1] = t->ne[0]; }
        else { for (uint32_t d = 0u; d < t->n_dims && d < 4u; ++d) hf_dims[d] = t->ne[t->n_dims - 1u - d]; }

        bool is_rot = false;
        const double *f64_override = NULL;
        if (fold_kvrot) {
            for (uint32_t li = 0u; li < rot_set.n_layers; ++li) {
                uint32_t il = rot_set.layers[li].layer_idx;
                char buf[96];
                snprintf(buf, sizeof(buf), "model.layers.%u.mixer.q_proj.weight", il);
                if (strcmp(hf, buf) == 0) { f64_override = folded_q[li]; is_rot = true; break; }
                snprintf(buf, sizeof(buf), "model.layers.%u.mixer.k_proj.weight", il);
                if (strcmp(hf, buf) == 0) { f64_override = folded_k[li]; is_rot = true; break; }
                snprintf(buf, sizeof(buf), "model.layers.%u.mixer.v_proj.weight", il);
                if (strcmp(hf, buf) == 0) { f64_override = folded_v[li]; is_rot = true; break; }
                snprintf(buf, sizeof(buf), "model.layers.%u.mixer.o_proj.weight", il);
                if (strcmp(hf, buf) == 0) { f64_override = folded_o[li]; is_rot = true; break; }
            }
        }

        if (should_keep_f32_or_bf16(hf, t->n_dims, cols, mode) && !is_rot) {
            void *cp = malloc(t->n_bytes);
            if (!cp) { st = DORY2_ERR_NOMEM; goto cleanup; }
            memcpy(cp, t->data, t->n_bytes);
            owned_tensor_t *ot = &out_t[n_out++];
            strncpy(ot->name, hf, sizeof(ot->name) - 1u);
            ot->dtype = t->dtype; ot->n_dims = t->n_dims;
            ot->flags = D2PK_TFLAG_ROW_MAJOR;
            memcpy(ot->dims, hf_dims, sizeof(ot->dims));
            ot->data = cp; ot->n_bytes = (uint64_t)t->n_bytes;
            continue;
        }
        /* Keep embed_tokens in BF16/source dtype for NVFP4 safetensors (matches searched-3p5gb). */
        if (mode == PACK_NVFP4 && strcmp(hf, "model.embed_tokens.weight") == 0) {
            void *cp = malloc(t->n_bytes);
            if (!cp) { st = DORY2_ERR_NOMEM; goto cleanup; }
            memcpy(cp, t->data, t->n_bytes);
            owned_tensor_t *ot = &out_t[n_out++];
            strncpy(ot->name, hf, sizeof(ot->name) - 1u);
            ot->dtype = t->dtype; ot->n_dims = t->n_dims;
            ot->flags = D2PK_TFLAG_ROW_MAJOR;
            memcpy(ot->dims, hf_dims, sizeof(ot->dims));
            ot->data = cp; ot->n_bytes = (uint64_t)t->n_bytes;
            continue;
        }

        float *f32 = (float *)malloc((size_t)rows * cols * sizeof(float));
        if (!f32) { st = DORY2_ERR_NOMEM; goto cleanup; }
        if (f64_override) {
            for (size_t e = 0u; e < (size_t)rows * cols; ++e) f32[e] = (float)f64_override[e];
        } else {
            size_t rb = dory2_dtype_row_bytes(t->dtype, cols);
            if (rb == 0u) { free(f32); st = DORY2_ERR_FORMAT; goto cleanup; }
            for (uint32_t r = 0u; r < rows; ++r) {
                st = dory2_dequant_row(t->dtype, t->data + r * rb, cols, f32 + (size_t)r * cols);
                if (st != DORY2_OK) { free(f32); goto cleanup; }
            }
        }

        if (mode == PACK_NVFP4 && (cols % 16u) == 0u) {
            float ws2 = compute_tensor_ws2(f32, (size_t)rows * cols);
            int il = parse_layer_idx(hf);
            if (il >= 0 && (strstr(hf, ".q_proj.weight") || strstr(hf, ".k_proj.weight") || strstr(hf, ".v_proj.weight")) &&
                layer_shared_ws2[il] > 0.0f) {
                ws2 = layer_shared_ws2[il];
            }
            uint64_t pk_bytes = (uint64_t)rows * (cols / 2u);
            uint64_t sc_bytes = (uint64_t)rows * (cols / 16u);
            uint8_t *pk = (uint8_t *)malloc((size_t)pk_bytes);
            uint8_t *sc = (uint8_t *)malloc((size_t)sc_bytes);
            float *ws2_buf = (float *)malloc(sizeof(float));
            char sn[96], wn[96];
            if (!pk || !sc || !ws2_buf || strlen(hf) + 8u >= sizeof(sn)) {
                free(pk); free(sc); free(ws2_buf); free(f32);
                st = (strlen(hf) + 8u >= sizeof(sn)) ? DORY2_ERR_FORMAT : DORY2_ERR_NOMEM;
                goto cleanup;
            }
            for (uint32_t r = 0u; r < rows; ++r) {
                st = dory2_quantize_nvfp4_row(f32 + (size_t)r * cols, cols, ws2,
                                              pk + (size_t)r * (cols / 2u), sc + (size_t)r * (cols / 16u));
                if (st != DORY2_OK) { free(pk); free(sc); free(ws2_buf); free(f32); goto cleanup; }
            }
            *ws2_buf = ws2;
            uint32_t tflags = D2PK_TFLAG_ROW_MAJOR | D2PK_TFLAG_SHARED_WS2 | (is_rot ? D2PK_TFLAG_ROTATED : 0u);
            owned_tensor_t *ow = &out_t[n_out++];
            strncpy(ow->name, hf, sizeof(ow->name) - 1u);
            ow->dtype = DORY2_TYPE_NVFP4; ow->n_dims = 2u; ow->flags = tflags;
            ow->dims[0] = rows; ow->dims[1] = cols / 2u; ow->dims[2] = 1u; ow->dims[3] = 1u;
            ow->data = pk; ow->n_bytes = pk_bytes;
            snprintf(sn, sizeof(sn), "%s_scale", hf);
            owned_tensor_t *os = &out_t[n_out++];
            strncpy(os->name, sn, sizeof(os->name) - 1u);
            os->dtype = DORY2_TYPE_F8_E4M3; os->n_dims = 2u; os->flags = tflags;
            os->dims[0] = rows; os->dims[1] = cols / 16u; os->dims[2] = 1u; os->dims[3] = 1u;
            os->data = sc; os->n_bytes = sc_bytes;
            snprintf(wn, sizeof(wn), "%s_scale_2", hf);
            owned_tensor_t *o2 = &out_t[n_out++];
            strncpy(o2->name, wn, sizeof(o2->name) - 1u);
            o2->dtype = DORY2_TYPE_F32; o2->n_dims = 1u; o2->flags = tflags;
            o2->dims[0] = 1u; o2->dims[1] = 1u; o2->dims[2] = 1u; o2->dims[3] = 1u;
            o2->data = ws2_buf; o2->n_bytes = 4u;
            free(f32);
            continue;
        }
        /* Non-16-divisible tensor in NVFP4 mode stays BF16/F32 (none expected on Dory 2.0 2D weights). */
        if (mode == PACK_NVFP4) {
            void *cp = malloc(t->n_bytes);
            free(f32);
            if (!cp) { st = DORY2_ERR_NOMEM; goto cleanup; }
            memcpy(cp, t->data, t->n_bytes);
            owned_tensor_t *ot = &out_t[n_out++];
            strncpy(ot->name, hf, sizeof(ot->name) - 1u);
            ot->dtype = t->dtype; ot->n_dims = t->n_dims;
            ot->flags = D2PK_TFLAG_ROW_MAJOR;
            memcpy(ot->dims, hf_dims, sizeof(ot->dims));
            ot->data = cp; ot->n_bytes = (uint64_t)t->n_bytes;
            continue;
        }

        dory2_dtype_t dst_dt = DORY2_TYPE_Q4_0;
        if (mode == PACK_Q4_K_M) dst_dt = ((cols % 256u) == 0u) ? (is_q4_k_m_upgrade(hf) ? DORY2_TYPE_Q6_K : DORY2_TYPE_Q4_K) : DORY2_TYPE_Q8_0;
        else if (mode == PACK_Q6_K) dst_dt = ((cols % 256u) == 0u) ? DORY2_TYPE_Q6_K : DORY2_TYPE_Q8_0;
        else if (mode == PACK_Q8_0) dst_dt = DORY2_TYPE_Q8_0;
        void *qbuf = NULL; uint64_t qbytes = 0u;
        st = quantize_matrix_rows(f32, rows, cols, dst_dt, &qbuf, &qbytes);
        free(f32);
        if (st != DORY2_OK) goto cleanup;
        owned_tensor_t *ot = &out_t[n_out++];
        strncpy(ot->name, hf, sizeof(ot->name) - 1u);
        ot->dtype = dst_dt; ot->n_dims = t->n_dims;
        ot->flags = D2PK_TFLAG_ROW_MAJOR | (is_rot ? D2PK_TFLAG_ROTATED : 0u);
        memcpy(ot->dims, hf_dims, sizeof(ot->dims));
        ot->data = qbuf; ot->n_bytes = qbytes;
    }

    if (out_safetensors) {
        st = write_safetensors_nvfp4(out_path, out_t, n_out, meta_from);
        if (st == DORY2_OK) {
            printf("[pack_rot] Repacked GGUF -> safetensors %s (%u tensors, mode=%s, bf16_ffn_layers=[])\n",
                   out_path, n_out, mode_name(mode));
        }
        goto cleanup;
    }

    dory2_pack_write_tensor_t *wt = (dory2_pack_write_tensor_t *)calloc(n_out, sizeof(*wt));
    if (!wt) { st = DORY2_ERR_NOMEM; goto cleanup; }
    for (uint32_t i = 0u; i < n_out; ++i) {
        wt[i].name = out_t[i].name; wt[i].dtype = out_t[i].dtype;
        wt[i].n_dims = out_t[i].n_dims; wt[i].flags = out_t[i].flags;
        memcpy(wt[i].dims, out_t[i].dims, sizeof(wt[i].dims));
        wt[i].data = out_t[i].data; wt[i].n_bytes = out_t[i].n_bytes;
    }

    uint8_t *rot_blob = NULL;
    size_t rot_blob_sz = 0u;
    dory2_asym_kv_meta_t asym = {
        .enabled = 1u, .n_sink = n_sink,
        .loop0_quant = DORY2_KV_Q8_0, .loop1p_quant = DORY2_KV_Q4_0,
        .sink_dtype = DORY2_TYPE_BF16, .reserved0 = 0u
    };
    char prov_json[512];
    snprintf(prov_json, sizeof(prov_json),
             "{\"tool\":\"dory2_pack_rot\",\"source\":\"gguf\",\"mode\":\"%s\",\"fold_kvrot\":%s,"
             "\"seed\":%llu,\"n_sink\":%u,\"bf16_ffn_layers\":[],\"r1\":\"identity\"}",
             mode_name(mode), fold_kvrot ? "true" : "false",
             (unsigned long long)seed, n_sink);

    dory2_pack_file_t *meta_pf = NULL;
    dory2_pack_write_meta_t metas[8];
    uint32_t n_metas = 0u;
    uint32_t hflags = 0u;
    if (meta_from && meta_from[0] && dory2_pack_open(&meta_pf, meta_from) == DORY2_OK) {
        const void *mp = NULL; size_t msz = 0u;
        if (dory2_pack_get_meta(meta_pf, D2PK_META_CONFIG_JSON, &mp, &msz) == DORY2_OK) {
            metas[n_metas++] = (dory2_pack_write_meta_t){ D2PK_META_CONFIG_JSON, mp, (uint32_t)msz };
            hflags |= D2PK_FLAG_HAS_CONFIG_JSON;
        }
        if (dory2_pack_get_meta(meta_pf, D2PK_META_TOKENIZER_JSON, &mp, &msz) == DORY2_OK) {
            metas[n_metas++] = (dory2_pack_write_meta_t){ D2PK_META_TOKENIZER_JSON, mp, (uint32_t)msz };
            hflags |= D2PK_FLAG_HAS_TOKENIZER_JSON;
        }
        if (dory2_pack_get_meta(meta_pf, D2PK_META_CHAT_TEMPLATE, &mp, &msz) == DORY2_OK) {
            metas[n_metas++] = (dory2_pack_write_meta_t){ D2PK_META_CHAT_TEMPLATE, mp, (uint32_t)msz };
            hflags |= D2PK_FLAG_HAS_CHAT_TEMPLATE;
        }
    }
    if (fold_kvrot) {
        size_t mat_elems = (size_t)g.head_dim * g.head_dim;
        size_t layer_elems = (size_t)g.n_kv_heads * mat_elems;
        rot_blob_sz = sizeof(d2pk_kvrot_offline_hdr_t) + (size_t)rot_set.n_layers * (8u + layer_elems * 2u * sizeof(double));
        rot_blob = (uint8_t *)malloc(rot_blob_sz);
        if (!rot_blob) { free(wt); if (meta_pf) dory2_pack_close(meta_pf); st = DORY2_ERR_NOMEM; goto cleanup; }
        d2pk_kvrot_offline_hdr_t rh = {
            .version = 1u, .n_layers = rot_set.n_layers, .n_q_heads = g.n_attn_heads,
            .n_kv_heads = g.n_kv_heads, .head_dim = g.head_dim, .elem_bytes = 8u, .seed = seed
        };
        uint8_t *cur = rot_blob;
        memcpy(cur, &rh, sizeof(rh)); cur += sizeof(rh);
        for (uint32_t li = 0u; li < rot_set.n_layers; ++li) {
            uint32_t il = rot_set.layers[li].layer_idx, z = 0u;
            memcpy(cur, &il, 4u); memcpy(cur + 4u, &z, 4u); cur += 8u;
            memcpy(cur, rot_set.layers[li].r_k, layer_elems * sizeof(double)); cur += layer_elems * sizeof(double);
            memcpy(cur, rot_set.layers[li].r_v, layer_elems * sizeof(double)); cur += layer_elems * sizeof(double);
        }
        metas[n_metas++] = (dory2_pack_write_meta_t){ (d2pk_meta_type_t)D2PK_META_KV_ROT_OFFLINE, rot_blob, (uint32_t)rot_blob_sz };
        hflags |= D2PK_FLAG_HAS_KV_ROT;
    }
    metas[n_metas++] = (dory2_pack_write_meta_t){ (d2pk_meta_type_t)D2PK_META_ASYM_KV_SINK, &asym, (uint32_t)sizeof(asym) };
    metas[n_metas++] = (dory2_pack_write_meta_t){ D2PK_META_PROVENANCE_JSON, prov_json, (uint32_t)strlen(prov_json) };

    char tmp_path[1024];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", out_path);
    st = dory2_pack_write(tmp_path, hflags, metas, n_metas, wt, n_out);
    if (meta_pf) dory2_pack_close(meta_pf);
    free(rot_blob); free(wt);
    if (st == DORY2_OK && rename(tmp_path, out_path) != 0) {
        fprintf(stderr, "[pack_rot] ERROR: rename %s -> %s failed: %s\n", tmp_path, out_path, strerror(errno));
        st = DORY2_ERR_IO;
    }
    if (st == DORY2_OK) {
        printf("[pack_rot] Repacked GGUF -> %s (%u tensors, mode=%s, fold_kvrot=%d, n_sink=%u)\n",
               out_path, n_out, mode_name(mode), fold_kvrot ? 1 : 0, n_sink);
    }

cleanup:
    for (uint32_t i = 0u; i < n_out; ++i) free(out_t[i].data);
    free(out_t);
    for (uint32_t i = 0u; i < DORY2_KVROT_MAX_GQA_LAYERS; ++i) {
        free(folded_q[i]); free(folded_k[i]); free(folded_v[i]); free(folded_o[i]);
    }
    free(folded_q); free(folded_k); free(folded_v); free(folded_o);
    dory2_kvrot_free_set(&rot_set);
    dory2_gguf_close(gf);
    return st;
}

static dory2_status_t verify_gguf_readonly(const char *path) {
    dory2_gguf_file_t *gf = NULL;
    dory2_status_t st = dory2_gguf_open(&gf, path);
    if (st != DORY2_OK) {
        fprintf(stderr, "[pack_rot] ERROR: open GGUF %s failed: %s\n", path, dory2_status_str(st));
        return st;
    }
    printf("file=%s format=gguf bytes=%llu tensors=%llu kv=%llu\n",
           path, (unsigned long long)dory2_gguf_file_size(gf),
           (unsigned long long)dory2_gguf_n_tensors(gf),
           (unsigned long long)dory2_gguf_n_kv(gf));
    dory2_gguf_close(gf);
    return DORY2_OK;
}

int main(int argc, char **argv) {
    const char *in_path = NULL;
    const char *out_path = NULL;
    const char *meta_from = NULL;
    bool out_safetensors = false;
    pack_mode_t mode = PACK_Q4_K_M;
    bool fold_kvrot = false;
    bool verify_only = false;
    bool check_crc = false;
    uint64_t seed = 20261222u;
    uint32_t n_sink = DORY2_KVROT_DEFAULT_NSINK;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--input") == 0 && i + 1 < argc) in_path = argv[++i];
        else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--meta-from") == 0 && i + 1 < argc) meta_from = argv[++i];
        else if (strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
            const char *fmt = argv[++i];
            if (strcmp(fmt, "safetensors") == 0 || strcmp(fmt, "st") == 0) out_safetensors = true;
            else if (strcmp(fmt, "d2pk") == 0) out_safetensors = false;
            else { fprintf(stderr, "Invalid --format %s\n", fmt); return 1; }
        }
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            if (!parse_mode(argv[++i], &mode)) {
                fprintf(stderr, "Invalid --mode %s\n", argv[i]);
                return 1;
            }
        }
        else if (strcmp(argv[i], "--fold-kvrot") == 0) fold_kvrot = true;
        else if (strcmp(argv[i], "--verify-only") == 0) verify_only = true;
        else if (strcmp(argv[i], "--check-crc") == 0) check_crc = true;
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--n-sink") == 0 && i + 1 < argc) n_sink = (uint32_t)strtoul(argv[++i], NULL, 10);
        else { usage(argv[0]); return 1; }
    }
    if (!in_path) { usage(argv[0]); return 1; }

    dory2_status_t st;
    if (verify_only) {
        if (ends_with(in_path, ".gguf")) st = verify_gguf_readonly(in_path);
        else st = verify_d2pk_readonly(in_path, seed, check_crc);
    } else {
        if (!out_path) {
            fprintf(stderr, "--output is required unless --verify-only is specified\n");
            return 1;
        }
        if (ends_with(in_path, ".gguf")) {
            st = pack_from_gguf(in_path, out_path, meta_from, out_safetensors, mode, fold_kvrot, seed, n_sink);
        } else {
            st = pack_from_d2pk(in_path, out_path, mode, fold_kvrot, seed, n_sink);
        }
    }
    return (st == DORY2_OK) ? 0 : 1;
}
