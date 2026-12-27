#include "dory2_kvrot.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* --------------------------------------------------------------------------
 * Offline NoPE R_K/R_V orthogonal rotation folding, D2PK metadata parsing,
 * FP64 QR polish & attention invariance verification, BF16 sink online-softmax
 * merge, and bit-exact Q4_K / Q6_K block packers (PDF 675bcf2d).
 * Zero external deps, zero Python, strict C11 (-Wall -Wextra -Werror).
 * -------------------------------------------------------------------------- */

typedef struct d2pk_kvrot_offline_hdr {
    uint32_t version;    /* 1 */
    uint32_t n_layers;
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t elem_bytes; /* 4 (float32) or 8 (float64) */
    uint64_t seed;
} d2pk_kvrot_offline_hdr_t;

static inline bool is_pow2_u32(uint32_t x) {
    return x > 0u && (x & (x - 1u)) == 0u;
}

static inline uint32_t popcount_u32(uint32_t x) {
    return (uint32_t)__builtin_popcount(x);
}

static void free_layer(dory2_kvrot_layer_t *l) {
    if (!l) return;
    free(l->r_k);
    free(l->r_v);
    memset(l, 0, sizeof(*l));
}

void dory2_kvrot_free_set(dory2_kvrot_set_t *set) {
    if (!set) return;
    for (uint32_t i = 0u; i < DORY2_KVROT_MAX_GQA_LAYERS; ++i) {
        free_layer(&set->layers[i]);
    }
    dory2_kv_rot_free(&set->online_fwht);
    memset(set, 0, sizeof(*set));
}

/* --------------------------------------------------------------------------
 * FP64 orthogonality check & signed Modified Gram-Schmidt QR polish
 * -------------------------------------------------------------------------- */

double dory2_kvrot_orth_err_f64(const double *r_mat, uint32_t d) {
    if (!r_mat || d == 0u) return INFINITY;
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < d; ++i) {
        for (uint32_t j = 0u; j < d; ++j) {
            double dot = 0.0;
            for (uint32_t k = 0u; k < d; ++k) {
                dot += r_mat[(size_t)k * d + i] * r_mat[(size_t)k * d + j];
            }
            double diff = dot - ((i == j) ? 1.0 : 0.0);
            sum_sq += diff * diff;
        }
    }
    return sqrt(sum_sq);
}

dory2_status_t dory2_kvrot_qr_polish_f64(double *r_mat, uint32_t d) {
    if (!r_mat || d == 0u || d > 512u) return DORY2_ERR_INVALID_ARG;
    double *orig = (double *)malloc((size_t)d * sizeof(double));
    if (!orig) return DORY2_ERR_NOMEM;

    for (uint32_t j = 0u; j < d; ++j) {
        for (uint32_t r = 0u; r < d; ++r) orig[r] = r_mat[(size_t)r * d + j];
        /* Two-pass MGS ("twice is enough") pins ||R^T R - I||_F <= ~1e-14. */
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t p = 0u; p < j; ++p) {
                double dot = 0.0;
                for (uint32_t r = 0u; r < d; ++r) {
                    dot += r_mat[(size_t)r * d + p] * r_mat[(size_t)r * d + j];
                }
                for (uint32_t r = 0u; r < d; ++r) {
                    r_mat[(size_t)r * d + j] -= dot * r_mat[(size_t)r * d + p];
                }
            }
        }
        double norm2 = 0.0;
        for (uint32_t r = 0u; r < d; ++r) {
            double v = r_mat[(size_t)r * d + j];
            norm2 += v * v;
        }
        double norm = sqrt(norm2);
        if (!isfinite(norm) || norm < 1.0e-14) {
            free(orig);
            return DORY2_ERR_FORMAT;
        }
        double dot_orig = 0.0;
        for (uint32_t r = 0u; r < d; ++r) dot_orig += r_mat[(size_t)r * d + j] * orig[r];
        double inv = (dot_orig < 0.0) ? (-1.0 / norm) : (1.0 / norm);
        for (uint32_t r = 0u; r < d; ++r) r_mat[(size_t)r * d + j] *= inv;
    }
    free(orig);
    return DORY2_OK;
}

/* --------------------------------------------------------------------------
 * Random signed Walsh-Hadamard matrix set for NoPE GQA layers
 * -------------------------------------------------------------------------- */

static void fill_signed_hadamard_f64(double *out, uint32_t d, uint64_t seed) {
    double signs[512];
    if (seed == 0u) {
        for (uint32_t c = 0u; c < d; ++c) signs[c] = 1.0;
    } else {
        dory2_rng_t rng;
        dory2_rng_seed(&rng, seed);
        for (uint32_t c = 0u; c < d; ++c) signs[c] = (dory2_rng_u32(&rng) & 1u) ? -1.0 : 1.0;
    }
    double scale = 1.0 / sqrt((double)d);
    for (uint32_t r = 0u; r < d; ++r) {
        double *row = out + (size_t)r * d;
        for (uint32_t c = 0u; c < d; ++c) {
            double h = (popcount_u32(r & c) & 1u) ? -scale : scale;
            row[c] = h * signs[c];
        }
    }
}

dory2_status_t dory2_kvrot_init_hadamard_set(dory2_kvrot_set_t *set, const dory2_geom_t *g, uint64_t seed) {
    if (!set || !g) return DORY2_ERR_INVALID_ARG;
    memset(set, 0, sizeof(*set));
    if (g->head_dim == 0u || g->head_dim > 512u || !is_pow2_u32(g->head_dim)) return DORY2_ERR_INVALID_ARG;
    if (g->n_kv_heads == 0u || g->n_kv_heads > DORY2_KVROT_MAX_KV_HEADS) return DORY2_ERR_INVALID_ARG;
    if (g->n_attn_heads == 0u || (g->n_attn_heads % g->n_kv_heads) != 0u) return DORY2_ERR_INVALID_ARG;

    set->mode = DORY2_KVROT_OFFLINE_FOLDED;
    set->n_q_heads = g->n_attn_heads;
    set->n_kv_heads = g->n_kv_heads;
    set->head_dim = g->head_dim;
    set->seed = seed;

    size_t mat_elems = (size_t)g->head_dim * (size_t)g->head_dim;
    size_t layer_elems = (size_t)g->n_kv_heads * mat_elems;
    uint32_t n_gqa = 0u;
    for (uint32_t il = 0u; il < g->n_layers && il < DORY2_MAX_LAYERS; ++il) {
        if (g->layer_types[il] != (uint8_t)DORY2_LAYER_FULL_ATTN) continue;
        if (n_gqa >= DORY2_KVROT_MAX_GQA_LAYERS) {
            dory2_kvrot_free_set(set);
            return DORY2_ERR_CAPACITY;
        }
        dory2_kvrot_layer_t *l = &set->layers[n_gqa];
        l->layer_idx = il;
        l->n_kv_heads = g->n_kv_heads;
        l->head_dim = g->head_dim;
        l->r_k = (double *)malloc(layer_elems * sizeof(double));
        l->r_v = (double *)malloc(layer_elems * sizeof(double));
        if (!l->r_k || !l->r_v) {
            dory2_kvrot_free_set(set);
            return DORY2_ERR_NOMEM;
        }
        for (uint32_t h = 0u; h < g->n_kv_heads; ++h) {
            uint64_t mix = seed ^ ((uint64_t)(il + 1u) * UINT64_C(0x9E3779B97F4A7C15))
                                ^ ((uint64_t)(h + 1u) * UINT64_C(0xBF58476D1CE4E5B9));
            fill_signed_hadamard_f64(l->r_k + (size_t)h * mat_elems, g->head_dim, mix ^ UINT64_C(0x1));
            fill_signed_hadamard_f64(l->r_v + (size_t)h * mat_elems, g->head_dim, mix ^ UINT64_C(0x94D049BB133111EB));
        }
        ++n_gqa;
    }
    set->n_layers = n_gqa;
    return DORY2_OK;
}

/* --------------------------------------------------------------------------
 * D2PK metadata parser (supports both v1 ONLINE_FWHT and OFFLINE_FOLDED)
 * -------------------------------------------------------------------------- */

dory2_status_t dory2_kvrot_parse_d2pk(
    const dory2_pack_file_t *pf,
    dory2_kvrot_set_t       *out_set,
    dory2_asym_kv_meta_t    *out_asym)
{
    if (!pf || !out_set) return DORY2_ERR_INVALID_ARG;
    memset(out_set, 0, sizeof(*out_set));
    if (out_asym) memset(out_asym, 0, sizeof(*out_asym));

    const void *meta_ptr = NULL;
    size_t meta_sz = 0u;
    if (out_asym &&
        dory2_pack_get_meta(pf, (d2pk_meta_type_t)D2PK_META_ASYM_KV_SINK, &meta_ptr, &meta_sz) == DORY2_OK) {
        if (meta_sz >= sizeof(*out_asym)) {
            memcpy(out_asym, meta_ptr, sizeof(*out_asym));
        }
    }

    if (dory2_pack_get_meta(pf, (d2pk_meta_type_t)D2PK_META_KV_ROT_OFFLINE, &meta_ptr, &meta_sz) == DORY2_OK) {
        if (meta_sz < sizeof(d2pk_kvrot_offline_hdr_t)) return DORY2_ERR_FORMAT;
        d2pk_kvrot_offline_hdr_t hdr;
        memcpy(&hdr, meta_ptr, sizeof(hdr));
        if (hdr.version != 1u || hdr.n_layers > DORY2_KVROT_MAX_GQA_LAYERS ||
            hdr.n_kv_heads == 0u || hdr.n_kv_heads > DORY2_KVROT_MAX_KV_HEADS ||
            hdr.head_dim == 0u || hdr.head_dim > 512u ||
            (hdr.elem_bytes != 4u && hdr.elem_bytes != 8u)) {
            return DORY2_ERR_FORMAT;
        }
        size_t mat_elems = (size_t)hdr.head_dim * (size_t)hdr.head_dim;
        size_t layer_elems = (size_t)hdr.n_kv_heads * mat_elems;
        if (mat_elems > SIZE_MAX / hdr.n_kv_heads / 2u / hdr.elem_bytes) return DORY2_ERR_FORMAT;
        size_t layer_pay = 8u + layer_elems * 2u * (size_t)hdr.elem_bytes;
        if (meta_sz != sizeof(hdr) + (size_t)hdr.n_layers * layer_pay) return DORY2_ERR_FORMAT;

        out_set->mode = DORY2_KVROT_OFFLINE_FOLDED;
        out_set->n_q_heads = hdr.n_q_heads;
        out_set->n_kv_heads = hdr.n_kv_heads;
        out_set->head_dim = hdr.head_dim;
        out_set->n_layers = hdr.n_layers;
        out_set->seed = hdr.seed;

        const uint8_t *cur = (const uint8_t *)meta_ptr + sizeof(hdr);
        for (uint32_t i = 0u; i < hdr.n_layers; ++i) {
            uint32_t lidx = 0u, rsv = 0u;
            memcpy(&lidx, cur, 4u);
            memcpy(&rsv, cur + 4u, 4u);
            (void)rsv;
            cur += 8u;
            dory2_kvrot_layer_t *l = &out_set->layers[i];
            l->layer_idx = lidx;
            l->n_kv_heads = hdr.n_kv_heads;
            l->head_dim = hdr.head_dim;
            l->r_k = (double *)malloc(layer_elems * sizeof(double));
            l->r_v = (double *)malloc(layer_elems * sizeof(double));
            if (!l->r_k || !l->r_v) {
                dory2_kvrot_free_set(out_set);
                return DORY2_ERR_NOMEM;
            }
            if (hdr.elem_bytes == 8u) {
                memcpy(l->r_k, cur, layer_elems * sizeof(double));
                cur += layer_elems * sizeof(double);
                memcpy(l->r_v, cur, layer_elems * sizeof(double));
                cur += layer_elems * sizeof(double);
            } else {
                for (size_t e = 0u; e < layer_elems; ++e) {
                    float fv = 0.0f;
                    memcpy(&fv, cur + e * 4u, 4u);
                    l->r_k[e] = (double)fv;
                }
                cur += layer_elems * 4u;
                for (size_t e = 0u; e < layer_elems; ++e) {
                    float fv = 0.0f;
                    memcpy(&fv, cur + e * 4u, 4u);
                    l->r_v[e] = (double)fv;
                }
                cur += layer_elems * 4u;
            }
        }
        return DORY2_OK;
    }

    dory2_status_t st = dory2_pack_get_meta(pf, D2PK_META_KV_ROT_PARAMS, &meta_ptr, &meta_sz);
    if (st == DORY2_OK) {
        if (meta_sz < sizeof(dory2_d2pk_kvrot_header_t)) return DORY2_ERR_FORMAT;
        dory2_d2pk_kvrot_header_t h;
        memcpy(&h, meta_ptr, sizeof(h));
        if (h.enabled == 0u) {
            out_set->mode = DORY2_KVROT_NONE;
            return DORY2_OK;
        }
        if (h.head_dim == 0u || h.head_dim > 512u || !is_pow2_u32(h.head_dim)) {
            return DORY2_ERR_FORMAT;
        }
        if (meta_sz == sizeof(h) + (size_t)h.head_dim * sizeof(float)) {
            out_set->online_fwht.enabled = true;
            out_set->online_fwht.head_dim = h.head_dim;
            out_set->online_fwht.seed = h.seed;
            out_set->online_fwht.signs = (float *)malloc((size_t)h.head_dim * sizeof(float));
            if (!out_set->online_fwht.signs) return DORY2_ERR_NOMEM;
            memcpy(out_set->online_fwht.signs, (const uint8_t *)meta_ptr + sizeof(h),
                   (size_t)h.head_dim * sizeof(float));
        } else if (meta_sz == sizeof(h)) {
            st = dory2_kv_rot_init(&out_set->online_fwht, h.head_dim, h.seed, true);
            if (st != DORY2_OK) return st;
        } else {
            return DORY2_ERR_FORMAT;
        }
        out_set->mode = DORY2_KVROT_ONLINE_FWHT;
        out_set->head_dim = h.head_dim;
        out_set->seed = h.seed;
        return DORY2_OK;
    }
    if (st != DORY2_ERR_NOT_FOUND) return st;
    out_set->mode = DORY2_KVROT_NONE;
    return DORY2_OK;
}

/* --------------------------------------------------------------------------
 * Offline FP64 folding into row-major [out, in] W_Q, W_K, W_V, W_O (R_1 = I)
 *   W'_K^(g) = (R_K^(g))^T * W_K^(g)
 *   W'_Q^(h) = (R_K^(h/G))^T * W_Q^(h)
 *   W'_V^(g) = (R_V^(g))^T * W_V^(g)
 *   W'_O^(h) = W_O^(h) * R_V^(h/G)
 * -------------------------------------------------------------------------- */

static void apply_left_rt_f64(const double *r_mat, double *w_slice, uint32_t d, uint32_t cols, double *tmp) {
    /* w_slice is [d, cols]; compute tmp[i] = sum_k R[k, i] * w[k, c]. */
    for (uint32_t c = 0u; c < cols; ++c) {
        for (uint32_t i = 0u; i < d; ++i) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < d; ++k) {
                acc += r_mat[(size_t)k * d + i] * w_slice[(size_t)k * cols + c];
            }
            tmp[i] = acc;
        }
        for (uint32_t i = 0u; i < d; ++i) w_slice[(size_t)i * cols + c] = tmp[i];
    }
}

static void apply_right_r_f64(double *w_full, uint32_t rows, uint32_t row_stride, uint32_t col_off,
                              const double *r_mat, uint32_t d, double *tmp) {
    /* w_block[row, j] = sum_k w_orig[row, k] * R[k, j]. */
    for (uint32_t row = 0u; row < rows; ++row) {
        double *wp = w_full + (size_t)row * row_stride + col_off;
        for (uint32_t j = 0u; j < d; ++j) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < d; ++k) {
                acc += wp[k] * r_mat[(size_t)k * d + j];
            }
            tmp[j] = acc;
        }
        memcpy(wp, tmp, (size_t)d * sizeof(double));
    }
}

dory2_status_t dory2_kvrot_fold_layer_f64(
    const dory2_kvrot_layer_t *rot,
    uint32_t                   n_q_heads,
    uint32_t                   hidden_size,
    double                    *w_q,
    double                    *w_k,
    double                    *w_v,
    double                    *w_o)
{
    if (!rot || !rot->r_k || !rot->r_v || !w_q || !w_k || !w_v || !w_o) return DORY2_ERR_INVALID_ARG;
    uint32_t d = rot->head_dim;
    uint32_t h_kv = rot->n_kv_heads;
    if (d == 0u || d > 512u || h_kv == 0u || n_q_heads == 0u || (n_q_heads % h_kv) != 0u || hidden_size == 0u) {
        return DORY2_ERR_INVALID_ARG;
    }
    uint32_t group = n_q_heads / h_kv;
    uint32_t q_dim = n_q_heads * d;
    size_t mat_elems = (size_t)d * (size_t)d;
    double tmp[512];

    for (uint32_t g = 0u; g < h_kv; ++g) {
        const double *rk = rot->r_k + (size_t)g * mat_elems;
        const double *rv = rot->r_v + (size_t)g * mat_elems;
        apply_left_rt_f64(rk, w_k + (size_t)g * d * hidden_size, d, hidden_size, tmp);
        apply_left_rt_f64(rv, w_v + (size_t)g * d * hidden_size, d, hidden_size, tmp);
    }
    for (uint32_t h = 0u; h < n_q_heads; ++h) {
        uint32_t g = h / group;
        const double *rk = rot->r_k + (size_t)g * mat_elems;
        const double *rv = rot->r_v + (size_t)g * mat_elems;
        apply_left_rt_f64(rk, w_q + (size_t)h * d * hidden_size, d, hidden_size, tmp);
        apply_right_r_f64(w_o, hidden_size, q_dim, h * d, rv, d, tmp);
    }
    return DORY2_OK;
}

/* --------------------------------------------------------------------------
 * Exact FP64 single-layer NoPE GQA parity verifier
 * -------------------------------------------------------------------------- */

static void run_nope_gqa_f64(
    const double *x, uint32_t seq_len, uint32_t hidden,
    uint32_t n_q, uint32_t n_kv, uint32_t d,
    const double *wq, const double *wk, const double *wv, const double *wo,
    double *logits_out, double *attn_y_out)
{
    uint32_t group = n_q / n_kv;
    uint32_t q_dim = n_q * d;
    uint32_t kv_dim = n_kv * d;
    double scale = 1.0 / sqrt((double)d);

    double *q = (double *)calloc((size_t)seq_len * q_dim, sizeof(double));
    double *k = (double *)calloc((size_t)seq_len * kv_dim, sizeof(double));
    double *v = (double *)calloc((size_t)seq_len * kv_dim, sizeof(double));
    double *o = (double *)calloc((size_t)seq_len * q_dim, sizeof(double));
    double *probs = (double *)calloc(seq_len, sizeof(double));
    if (!q || !k || !v || !o || !probs) {
        free(q); free(k); free(v); free(o); free(probs);
        return;
    }

    for (uint32_t t = 0u; t < seq_len; ++t) {
        const double *xt = x + (size_t)t * hidden;
        for (uint32_t r = 0u; r < q_dim; ++r) {
            double acc = 0.0;
            const double *wr = wq + (size_t)r * hidden;
            for (uint32_t c = 0u; c < hidden; ++c) acc += xt[c] * wr[c];
            q[(size_t)t * q_dim + r] = acc;
        }
        for (uint32_t r = 0u; r < kv_dim; ++r) {
            double ak = 0.0, av = 0.0;
            const double *wkr = wk + (size_t)r * hidden;
            const double *wvr = wv + (size_t)r * hidden;
            for (uint32_t c = 0u; c < hidden; ++c) { ak += xt[c] * wkr[c]; av += xt[c] * wvr[c]; }
            k[(size_t)t * kv_dim + r] = ak;
            v[(size_t)t * kv_dim + r] = av;
        }
    }
    for (uint32_t h = 0u; h < n_q; ++h) {
        uint32_t g = h / group;
        for (uint32_t qt = 0u; qt < seq_len; ++qt) {
            const double *qh = q + (size_t)qt * q_dim + h * d;
            double m = -INFINITY;
            for (uint32_t kt = 0u; kt <= qt; ++kt) {
                const double *kg = k + (size_t)kt * kv_dim + g * d;
                double s = 0.0;
                for (uint32_t i = 0u; i < d; ++i) s += qh[i] * kg[i];
                s *= scale;
                logits_out[((size_t)h * seq_len + qt) * seq_len + kt] = s;
                probs[kt] = s;
                if (s > m) m = s;
            }
            double sum = 0.0;
            for (uint32_t kt = 0u; kt <= qt; ++kt) {
                probs[kt] = exp(probs[kt] - m);
                sum += probs[kt];
            }
            double inv = (sum > 0.0) ? (1.0 / sum) : 0.0;
            double *oh = o + (size_t)qt * q_dim + h * d;
            for (uint32_t kt = 0u; kt <= qt; ++kt) {
                double p = probs[kt] * inv;
                const double *vg = v + (size_t)kt * kv_dim + g * d;
                for (uint32_t i = 0u; i < d; ++i) oh[i] += p * vg[i];
            }
        }
    }
    for (uint32_t t = 0u; t < seq_len; ++t) {
        const double *ot = o + (size_t)t * q_dim;
        for (uint32_t r = 0u; r < hidden; ++r) {
            double acc = 0.0;
            const double *wr = wo + (size_t)r * q_dim;
            for (uint32_t c = 0u; c < q_dim; ++c) acc += ot[c] * wr[c];
            attn_y_out[(size_t)t * hidden + r] = acc;
        }
    }
    free(q); free(k); free(v); free(o); free(probs);
}

dory2_status_t dory2_kvrot_verify_layer_f64(
    const dory2_kvrot_layer_t *rot,
    uint32_t                   n_q_heads,
    uint32_t                   hidden_size,
    uint32_t                   seq_len,
    const double              *w_q_orig,
    const double              *w_k_orig,
    const double              *w_v_orig,
    const double              *w_o_orig,
    const double              *w_q_fold,
    const double              *w_k_fold,
    const double              *w_v_fold,
    const double              *w_o_fold,
    double                    *out_max_dlogit,
    double                    *out_max_dout)
{
    if (!rot || !w_q_orig || !w_k_orig || !w_v_orig || !w_o_orig ||
        !w_q_fold || !w_k_fold || !w_v_fold || !w_o_fold || seq_len == 0u || hidden_size == 0u) {
        return DORY2_ERR_INVALID_ARG;
    }
    uint32_t n_kv = rot->n_kv_heads;
    uint32_t d = rot->head_dim;
    size_t l_sz = (size_t)n_q_heads * seq_len * seq_len;
    size_t y_sz = (size_t)seq_len * hidden_size;

    double *x = (double *)malloc(y_sz * sizeof(double));
    double *l0 = (double *)calloc(l_sz, sizeof(double));
    double *l1 = (double *)calloc(l_sz, sizeof(double));
    double *y0 = (double *)calloc(y_sz, sizeof(double));
    double *y1 = (double *)calloc(y_sz, sizeof(double));
    if (!x || !l0 || !l1 || !y0 || !y1) {
        free(x); free(l0); free(l1); free(y0); free(y1);
        return DORY2_ERR_NOMEM;
    }

    dory2_rng_t rng;
    dory2_rng_seed(&rng, UINT64_C(0xD0212026));
    for (size_t i = 0u; i < y_sz; ++i) x[i] = (double)dory2_rng_f32_01(&rng) * 2.0 - 1.0;

    run_nope_gqa_f64(x, seq_len, hidden_size, n_q_heads, n_kv, d, w_q_orig, w_k_orig, w_v_orig, w_o_orig, l0, y0);
    run_nope_gqa_f64(x, seq_len, hidden_size, n_q_heads, n_kv, d, w_q_fold, w_k_fold, w_v_fold, w_o_fold, l1, y1);

    double max_dl = 0.0, max_dy = 0.0;
    for (size_t i = 0u; i < l_sz; ++i) {
        double df = fabs(l0[i] - l1[i]);
        if (df > max_dl) max_dl = df;
    }
    for (size_t i = 0u; i < y_sz; ++i) {
        double df = fabs(y0[i] - y1[i]);
        if (df > max_dy) max_dy = df;
    }
    if (out_max_dlogit) *out_max_dlogit = max_dl;
    if (out_max_dout) *out_max_dout = max_dy;
    free(x); free(l0); free(l1); free(y0); free(y1);
    return (max_dl < 1.0e-11 && max_dy < 1.0e-11) ? DORY2_OK : DORY2_ERR_CHECKSUM;
}

/* --------------------------------------------------------------------------
 * Exact FP32 online-softmax BF16 sink + Q4_0 tail merge
 * -------------------------------------------------------------------------- */

void dory2_kvrot_merge_sink_tail_f32(
    const float *o_sink,
    float        m_sink,
    float        l_sink,
    const float *o_tail,
    float        m_tail,
    float        l_tail,
    uint32_t     head_dim,
    float       *o_out,
    float       *m_out,
    float       *l_out)
{
    if (!o_out || head_dim == 0u) return;
    bool has_s = (o_sink != NULL && l_sink > 0.0f && isfinite(m_sink));
    bool has_t = (o_tail != NULL && l_tail > 0.0f && isfinite(m_tail));
    if (!has_s && !has_t) {
        memset(o_out, 0, (size_t)head_dim * sizeof(float));
        if (m_out) *m_out = -INFINITY;
        if (l_out) *l_out = 0.0f;
        return;
    }
    if (!has_t) {
        if (o_out != o_sink) memmove(o_out, o_sink, (size_t)head_dim * sizeof(float));
        if (m_out) *m_out = m_sink;
        if (l_out) *l_out = l_sink;
        return;
    }
    if (!has_s) {
        if (o_out != o_tail) memmove(o_out, o_tail, (size_t)head_dim * sizeof(float));
        if (m_out) *m_out = m_tail;
        if (l_out) *l_out = l_tail;
        return;
    }
    float m = (m_sink > m_tail) ? m_sink : m_tail;
    float ws = l_sink * exp2f(m_sink - m);
    float wt = l_tail * exp2f(m_tail - m);
    float l = ws + wt;
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint32_t i = 0u; i < head_dim; ++i) {
        o_out[i] = (ws * o_sink[i] + wt * o_tail[i]) * inv_l;
    }
    if (m_out) *m_out = m;
    if (l_out) *l_out = l;
}

/* --------------------------------------------------------------------------
 * Bit-exact Q4_K (144B/256w) & Q6_K (210B/256w) packers (PDF 675bcf2d §1)
 * -------------------------------------------------------------------------- */

dory2_status_t dory2_quantize_q4_k(const float *src, uint32_t n, dory2_block_q4_k_t *dst) {
    if (!src || !dst || (n % 256u) != 0u) return DORY2_ERR_INVALID_ARG;
    uint32_t nb = n / 256u;
    for (uint32_t bi = 0u; bi < nb; ++bi) {
        const float *blk = src + (size_t)bi * 256u;
        float s_raw[8], m_raw[8];
        float max_s = 0.0f, max_m = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const float *sub = blk + j * 32;
            float w_min = 0.0f;
            float w_max = sub[0];
            for (int l = 0; l < 32; ++l) {
                if (sub[l] < w_min) w_min = sub[l];
                if (sub[l] > w_max) w_max = sub[l];
            }
            if (w_max < w_min) w_max = w_min;
            s_raw[j] = (w_max - w_min) / 15.0f;
            m_raw[j] = -w_min;
            if (s_raw[j] > max_s) max_s = s_raw[j];
            if (m_raw[j] > max_m) max_m = m_raw[j];
        }
        uint16_t d_f16 = dory2_f32_to_f16(max_s / 63.0f);
        uint16_t dm_f16 = dory2_f32_to_f16(max_m / 63.0f);
        float d_f32 = dory2_f16_to_f32(d_f16);
        float dm_f32 = dory2_f16_to_f32(dm_f16);
        float inv_s = (max_s > 0.0f) ? (63.0f / max_s) : 0.0f;
        float inv_m = (max_m > 0.0f) ? (63.0f / max_m) : 0.0f;

        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; ++j) {
            int si = (int)floorf(s_raw[j] * inv_s + 0.5f);
            int mi = (int)floorf(m_raw[j] * inv_m + 0.5f);
            if (si < 0) si = 0;
            if (si > 63) si = 63;
            if (mi < 0) mi = 0;
            if (mi > 63) mi = 63;
            sc[j] = (uint8_t)si;
            mn[j] = (uint8_t)mi;
        }
        dst[bi].d = d_f16;
        dst[bi].dmin = dm_f16;
        for (int k = 0; k < 4; ++k) {
            dst[bi].scales[k]     = (uint8_t)((sc[k] & 63u) | ((sc[k + 4] >> 4) << 6));
            dst[bi].scales[k + 4] = (uint8_t)((mn[k] & 63u) | ((mn[k + 4] >> 4) << 6));
            dst[bi].scales[k + 8] = (uint8_t)((sc[k + 4] & 0x0Fu) | ((mn[k + 4] & 0x0Fu) << 4));
        }

        uint8_t q[8][32];
        for (int j = 0; j < 8; ++j) {
            float d_eff = d_f32 * (float)sc[j];
            float m_eff = dm_f32 * (float)mn[j];
            float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
            const float *sub = blk + j * 32;
            for (int l = 0; l < 32; ++l) {
                int qi = (d_eff > 0.0f) ? (int)floorf((sub[l] + m_eff) * inv_d + 0.5f) : 0;
                if (qi < 0) qi = 0;
                if (qi > 15) qi = 15;
                q[j][l] = (uint8_t)qi;
            }
        }
        for (int pair = 0; pair < 4; ++pair) {
            for (int l = 0; l < 32; ++l) {
                dst[bi].qs[pair * 32 + l] = (uint8_t)(q[2 * pair][l] | (q[2 * pair + 1][l] << 4));
            }
        }
    }
    return DORY2_OK;
}

dory2_status_t dory2_quantize_q6_k(const float *src, uint32_t n, dory2_block_q6_k_t *dst) {
    if (!src || !dst || (n % 256u) != 0u) return DORY2_ERR_INVALID_ARG;
    uint32_t nb = n / 256u;
    for (uint32_t bi = 0u; bi < nb; ++bi) {
        const float *blk = src + (size_t)bi * 256u;
        memset(&dst[bi], 0, sizeof(dst[bi]));
        float s[16];
        float s_max = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float *sub = blk + j * 16;
            float amax = 0.0f;
            for (int l = 0; l < 16; ++l) {
                float a = fabsf(sub[l]);
                if (a > amax) amax = a;
            }
            s[j] = amax / 32.0f;
            if (s[j] > s_max) s_max = s[j];
        }
        uint8_t q[256];
        if (s_max <= 0.0f) {
            dst[bi].d = 0u;
            for (int i = 0; i < 256; ++i) q[i] = 32u;
        } else {
            uint16_t d_f16 = dory2_f32_to_f16(-s_max / 128.0f);
            float d_f32 = dory2_f16_to_f32(d_f16);
            dst[bi].d = d_f16;
            for (int j = 0; j < 16; ++j) {
                int sci = (int)lrintf((-128.0f * s[j]) / s_max);
                if (sci < -128) sci = -128;
                if (sci > 127) sci = 127;
                dst[bi].scales[j] = (int8_t)sci;
                float d_eff = d_f32 * (float)sci;
                float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
                const float *sub = blk + j * 16;
                for (int l = 0; l < 16; ++l) {
                    int qi = (d_eff != 0.0f) ? ((int)lrintf(sub[l] * inv_d) + 32) : 32;
                    if (qi < 0) qi = 0;
                    if (qi > 63) qi = 63;
                    q[j * 16 + l] = (uint8_t)qi;
                }
            }
        }
        for (int m = 0; m < 256; m += 128) {
            uint8_t *ql = dst[bi].ql + (m / 2);
            uint8_t *qh = dst[bi].qh + (m / 4);
            for (int l = 0; l < 32; ++l) {
                uint8_t q1 = q[m + l + 0];
                uint8_t q2 = q[m + l + 32];
                uint8_t q3 = q[m + l + 64];
                uint8_t q4 = q[m + l + 96];
                ql[l + 0]  = (uint8_t)((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
                ql[l + 32] = (uint8_t)((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
                qh[l] = (uint8_t)(((q1 >> 4) & 3u) |
                                  (((q2 >> 4) & 3u) << 2) |
                                  (((q3 >> 4) & 3u) << 4) |
                                  (((q4 >> 4) & 3u) << 6));
            }
        }
    }
    return DORY2_OK;
}
