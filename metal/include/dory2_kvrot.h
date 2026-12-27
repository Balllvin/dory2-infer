#ifndef DORY2_KVROT_H
#define DORY2_KVROT_H

#include "dory2_common.h"
#include "dory2_model_pack.h"
#include "dory2_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DORY2_KVROT_DEFAULT_NSINK     32u
#define DORY2_KVROT_DEFAULT_HEAD_DIM  128u
#define DORY2_KVROT_MAX_GQA_LAYERS    16u
#define DORY2_KVROT_MAX_KV_HEADS      16u

typedef enum dory2_kvrot_mode {
    DORY2_KVROT_NONE           = 0,
    DORY2_KVROT_ONLINE_FWHT    = 1, /* matches Dory2.0-4B-ablit-Q4_0-kvrot.d2pk */
    DORY2_KVROT_OFFLINE_FOLDED = 2  /* R_K/R_V folded into W_Q/W_K/W_V/W_O; 0 runtime FLOPs */
} dory2_kvrot_mode_t;

typedef struct dory2_asym_kv_meta {
    uint32_t enabled;
    uint32_t n_sink;           /* default 32 BF16 tokens */
    uint32_t loop0_quant;      /* DORY2_KV_Q8_0 */
    uint32_t loop1p_quant;     /* DORY2_KV_Q4_0 */
    uint32_t sink_dtype;       /* DORY2_TYPE_BF16 */
    uint32_t reserved0;
} dory2_asym_kv_meta_t;

/* Matches D2PK_META_KV_ROT_PARAMS binary header (16B + optional float signs[head_dim]) */
typedef struct dory2_d2pk_kvrot_header {
    uint32_t enabled;
    uint32_t head_dim;
    uint64_t seed;
} dory2_d2pk_kvrot_header_t;

/* One full-attention layer's per-KV-head orthogonal rotations (R_K, R_V in O(d_h)) */
typedef struct dory2_kvrot_layer {
    uint32_t layer_idx;
    uint32_t n_kv_heads;       /* 8 for Dory 2.0 */
    uint32_t head_dim;         /* 128 for Dory 2.0 */
    double  *r_k;              /* [n_kv_heads * head_dim * head_dim], row-major */
    double  *r_v;              /* [n_kv_heads * head_dim * head_dim], row-major */
} dory2_kvrot_layer_t;

typedef struct dory2_kvrot_set {
    dory2_kvrot_mode_t  mode;
    uint32_t            n_q_heads;     /* 24 */
    uint32_t            n_kv_heads;    /* 8 */
    uint32_t            head_dim;      /* 128 */
    uint32_t            n_layers;      /* 6 */
    uint64_t            seed;
    dory2_kvrot_layer_t layers[DORY2_KVROT_MAX_GQA_LAYERS];
    dory2_kv_rot_t      online_fwht;   /* populated when mode == ONLINE_FWHT */
} dory2_kvrot_set_t;

dory2_status_t dory2_kvrot_parse_d2pk(const dory2_pack_file_t *pf, dory2_kvrot_set_t *out_set, dory2_asym_kv_meta_t *out_asym);
dory2_status_t dory2_kvrot_init_hadamard_set(dory2_kvrot_set_t *set, const dory2_geom_t *g, uint64_t seed);
void           dory2_kvrot_free_set(dory2_kvrot_set_t *set);

/* Orthogonalization & invariants (FP64 modified Gram-Schmidt QR polish) */
dory2_status_t dory2_kvrot_qr_polish_f64(double *r_mat, uint32_t d);
double         dory2_kvrot_orth_err_f64(const double *r_mat, uint32_t d);

/* Offline FP64 folding into row-major [out, in] matrices (R_1 = I; NoPE, zero QK-norm) */
dory2_status_t dory2_kvrot_fold_layer_f64(
    const dory2_kvrot_layer_t *rot,
    uint32_t                   n_q_heads,
    uint32_t                   hidden_size,
    double                    *w_q,  /* [n_q_heads*d_h, hidden_size] */
    double                    *w_k,  /* [n_kv_heads*d_h, hidden_size] */
    double                    *w_v,  /* [n_kv_heads*d_h, hidden_size] */
    double                    *w_o); /* [hidden_size, n_q_heads*d_h] */

/* Exact FP64 single-layer NoPE GQA parity verifier (asserts max|dLogit| < 1e-12, max|dOut| < 1e-12) */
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
    double                    *out_max_dout);

/* Exact FP32 online-softmax sink+tail merge helper (CPU reference for unit tests) */
void dory2_kvrot_merge_sink_tail_f32(
    const float *o_sink, float m_sink, float l_sink,
    const float *o_tail, float m_tail, float l_tail,
    uint32_t head_dim, float *o_out, float *m_out, float *l_out);

/* Bit-exact Q4_K / Q6_K block packers */
dory2_status_t dory2_quantize_q4_k(const float *src, uint32_t n, dory2_block_q4_k_t *dst);
dory2_status_t dory2_quantize_q6_k(const float *src, uint32_t n, dory2_block_q6_k_t *dst);

#ifdef __cplusplus
}
#endif

#endif /* DORY2_KVROT_H */
