#ifndef DORY2_FITQ_H
#define DORY2_FITQ_H

#include "dory2_common.h"
#include "dory2_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Pure-C11 FITQ 2.0 Container Loader, Integrity Verifier, CPU Reference
 * Decoder, and Metal 4 Shader ABI.
 *
 * Implements FORMAT.md (container version 2, tile_order="input_major"):
 *   - Standard sharded .safetensors with 256B tensor alignment & 16 KiB shard
 *     padding for zero-copy mmap + MTLDevice newBufferWithBytesNoCopy:.
 *   - Strict manifest validation (version==2, tile_order=="input_major",
 *     meta.names, meta.partial==null, meta.trim==null, meta.required_features,
 *     meta.a8_block_size default 128, refuses legacy FITQ 1.0 t2..t6).
 *   - Normative meta.signature & float-free meta.weights_sha256 verification.
 *   - All 6 v2 storage kinds (packed, plain8, int8row, packedrow, exact, signs)
 *     and all 15 v2 fq codes (fq0p5..fq6).
 * -------------------------------------------------------------------------- */

#define DORY2_FITQ_MAX_SHARDS  32u
#define DORY2_FITQ_ALIGN_BYTES 256u
#define DORY2_FITQ_SHARD_ALIGN 16384u

typedef enum dory2_fitq_kind {
    DORY2_FITQ_KIND_NONE      = 0,
    DORY2_FITQ_KIND_PACKED    = 1,
    DORY2_FITQ_KIND_PLAIN8    = 2,
    DORY2_FITQ_KIND_INT8ROW   = 3,
    DORY2_FITQ_KIND_PACKEDROW = 4,
    DORY2_FITQ_KIND_EXACT     = 5,
    DORY2_FITQ_KIND_SIGNS     = 6
} dory2_fitq_kind_t;

typedef enum dory2_fitq_code {
    DORY2_FITQ_CODE_NONE    = 0,
    DORY2_FITQ_CODE_FQ0P5   = 1,
    DORY2_FITQ_CODE_FQ0P75  = 2,
    DORY2_FITQ_CODE_FQ1     = 3,
    DORY2_FITQ_CODE_FQ1P25  = 4,
    DORY2_FITQ_CODE_FQ1P5   = 5,
    DORY2_FITQ_CODE_FQ1P75  = 6,
    DORY2_FITQ_CODE_FQ2     = 7,
    DORY2_FITQ_CODE_FQ2P5   = 8,
    DORY2_FITQ_CODE_FQ3     = 9,
    DORY2_FITQ_CODE_FQ3P5   = 10,
    DORY2_FITQ_CODE_FQ4     = 11,
    DORY2_FITQ_CODE_FQ4P5   = 12,
    DORY2_FITQ_CODE_FQ5     = 13,
    DORY2_FITQ_CODE_FQ5P5   = 14,
    DORY2_FITQ_CODE_FQ6     = 15,
    DORY2_FITQ_CODE_PLAIN8  = 16,
    DORY2_FITQ_CODE_INT8ROW = 17,
    DORY2_FITQ_CODE_COUNT
} dory2_fitq_code_t;

typedef enum dory2_fitq_family {
    DORY2_FITQ_FAM_NONE     = 0,
    DORY2_FITQ_FAM_V16_LIN  = 1,
    DORY2_FITQ_FAM_V16_TERN = 2,
    DORY2_FITQ_FAM_U4_V8    = 3,
    DORY2_FITQ_FAM_Q2       = 4,
    DORY2_FITQ_FAM_Q3       = 5,
    DORY2_FITQ_FAM_Q4       = 6
} dory2_fitq_family_t;

typedef struct dory2_fitq_code_info {
    dory2_fitq_code_t   code;
    const char         *name;
    dory2_fitq_family_t family;
    uint32_t            V;
    uint32_t            L;
    uint32_t            kS_c;
    uint32_t            f_bits;
    uint32_t            sc;
    uint32_t            delta;
    uint32_t            W;        /* uint32 words per 16x16 (256-val) tile */
    uint32_t            max_q;
    float               centre;
    uint32_t            default_unit_bits; /* informative default FP32 hex */
} dory2_fitq_code_info_t;

/* ---------- Metal 4 Shader ABI structs (shared with shaders/dory2_fitq.metal) ---------- */

typedef struct D2FitqFwhtArgs {
    uint32_t M;             /* number of token rows */
    uint32_t dim;           /* K (dir=0) or N (dir=1), multiple of block_size */
    uint32_t block_size;    /* rot_in or rot_out (power of 2 <= 128; 1 = identity) */
    uint32_t dir;           /* 0 = input (sign_in -> FWHT), 1 = output (FWHT -> out_signs) */
    uint32_t in_is_f16;     /* 1 = half*, 0 = float* */
    uint32_t out_mode;      /* 0 = half* (A16), 1 = float*, 2 = int8_t* A8 + scale + sum_a */
    uint32_t relu2_out;     /* dir=1 only: apply max(v,0)^2 after out_signs */
    uint32_t a8_block_size; /* dir=0, out_mode=2: block size (default 128, power of 2 >= 16) */
} D2FitqFwhtArgs;

typedef struct D2FitqEmbedArgs {
    uint32_t n_tokens;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t _pad0;
} D2FitqEmbedArgs;

typedef struct D2FitqGemvArgs {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t code;          /* dory2_fitq_code_t (1..16) */
    float    unit;          /* exact stored FP32 unit (1.0f for plain8) */
    float    centre;        /* exact code centre (128.0f for plain8) */
    uint32_t act_mode;      /* 0 = half* (A16), 1 = float*, 2 = int8_t* block-A8 */
    uint32_t a8_block_size; /* default 128 */
    uint32_t relu2_out;     /* only when rot_out == 1 */
    uint32_t out_f16;       /* 1 = half*, 0 = float* */
    uint32_t n_blocks;      /* lm_argmax_s1 blocks (256); 0 for GEMV */
    uint32_t _pad0;
} D2FitqGemvArgs;

typedef struct D2FitqGemmArgs {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t code;          /* dory2_fitq_code_t (1..16) */
    float    unit;
    float    centre;
    uint32_t act_mode;      /* 0 = half* (A16), 1 = float*, 2 = int8_t* block-A8 */
    uint32_t a8_block_size;
    uint32_t relu2_out;
    uint32_t out_f16;
    uint32_t flags;         /* bit0: signed_i8_lower (q^0x80, centre-128), bit1: reserved */
    uint32_t _pad0;
} D2FitqGemmArgs;

typedef struct D2FitqFwhtOut4Args {
    uint32_t M;
    uint32_t N0;
    uint32_t N1;
    uint32_t N2;
    uint32_t N3;
    uint32_t block_size;
    uint32_t out_mode;      /* 0 = half*, 1 = float* */
    uint32_t _pad0;
} D2FitqFwhtOut4Args;

typedef struct D2FitqProj4Args {
    uint32_t K;
    uint32_t code;          /* dory2_fitq_code_t (1..15) */
    uint32_t act_mode;      /* 0 = half* (A16), 1 = float*, 2 = int8_t* block-A8 */
    uint32_t a8_block_size;
    uint32_t N0;
    uint32_t N1;
    uint32_t N2;
    uint32_t N3;
    float    unit0;
    float    unit1;
    float    unit2;
    float    unit3;
    float    centre;
    uint32_t out_f16;       /* 1 = half*, 0 = float* */
    uint32_t flags;
    uint32_t _pad0;
} D2FitqProj4Args;

typedef struct D2FitqNormFwhtArgs {
    uint32_t M;
    uint32_t dim;
    uint32_t group_size;    /* 384 for GDP group norm, 256 for loop ad_up, 0 for rmsnorm */
    uint32_t out_mode;      /* 0 = half* (A16), 1 = float*, 2 = int8_t* block-A8 */
    float    eps;
    float    scale;
    uint32_t write_y_f16;   /* non-zero: also write unrotated half* to y_f16 */
    uint32_t a8_block_size; /* default 128 */
} D2FitqNormFwhtArgs;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(D2FitqFwhtArgs)  == 32u, "D2FitqFwhtArgs must be 32 bytes");
_Static_assert(sizeof(D2FitqEmbedArgs) == 16u, "D2FitqEmbedArgs must be 16 bytes");
_Static_assert(sizeof(D2FitqGemvArgs)  == 48u, "D2FitqGemvArgs must be 48 bytes");
_Static_assert(sizeof(D2FitqGemmArgs)  == 48u, "D2FitqGemmArgs must be 48 bytes");
_Static_assert(sizeof(D2FitqFwhtOut4Args) == 32u, "D2FitqFwhtOut4Args must be 32 bytes");
_Static_assert(sizeof(D2FitqProj4Args)    == 64u, "D2FitqProj4Args must be 64 bytes");
_Static_assert(sizeof(D2FitqNormFwhtArgs) == 32u, "D2FitqNormFwhtArgs must be 32 bytes");
#endif

/* ---------- Container structures ---------- */

typedef struct dory2_fitq_part {
    bool     present;
    uint32_t shard_idx;
    uint64_t file_offset; /* absolute byte offset in shard file */
    uint64_t n_bytes;
} dory2_fitq_part_t;

typedef struct dory2_fitq_shard {
    int      fd;
    uint8_t *base;
    size_t   file_size;
    uint64_t data_offset;
    char     filename[256];
    char     path[1024];
    char     sha256[65];
} dory2_fitq_shard_t;

typedef struct dory2_fitq_tensor {
    char              name[160];
    dory2_fitq_kind_t kind;
    dory2_fitq_code_t code;       /* packed / packedrow / plain8 / int8row */
    dory2_dtype_t     exact_dtype;/* exact only */
    int32_t           layer;
    char              role[64];
    uint32_t          n_dims;
    uint64_t          shape[4];
    uint32_t          shard_idx;
    uint32_t          rot_in;     /* packed / plain8 (1 or pow2) */
    uint32_t          rot_out;    /* packed / plain8 (1 or pow2) */
    uint32_t          signs_n;    /* signs only */
    uint32_t          signs_block;/* signs only */
    float             unit;       /* exact stored FP32 unit (packed / packedrow) */
    uint32_t          unit_bits;  /* IEEE-754 binary32 bits of unit */
    char              sign_in_name[128];
    int32_t           sign_in_idx;/* index into f->tensors, or -1 */
    char              tensor_sha256[65];

    /* Resolved physical parts (absolute file offsets in mmap'd shard) */
    dory2_fitq_part_t p_streams;   /* packed / packedrow */
    dory2_fitq_part_t p_u8;        /* plain8 / int8row */
    dory2_fitq_part_t p_s_row;     /* packed / plain8 (F32) */
    dory2_fitq_part_t p_scale;     /* int8row / packedrow (F16) */
    dory2_fitq_part_t p_out_signs; /* packed / plain8 when rot_out > 1 */
    dory2_fitq_part_t p_data;      /* exact */
    dory2_fitq_part_t p_bits;      /* signs */
} dory2_fitq_tensor_t;

typedef struct dory2_fitq_name_slot {
    uint64_t hash;
    int32_t  idx; /* -1 = empty */
} dory2_fitq_name_slot_t;

typedef struct dory2_fitq_file {
    char                    folder[1024];
    char                    manifest_path[1024];
    char                    snapshot[32];
    uint32_t                version;
    uint32_t                a8_block_size; /* 0 = null/whole-token, default 128 */
    bool                    kv_rot_offline;/* true when checkpoint folds R_K/R_V offline */
    char                    signature_hex[65];
    char                    weights_sha256_hex[65];
    dory2_fitq_shard_t      shards[DORY2_FITQ_MAX_SHARDS];
    uint32_t                n_shards;
    dory2_fitq_tensor_t    *tensors;
    size_t                  n_tensors;
    size_t                  cap_tensors;
    dory2_fitq_name_slot_t *name_map;
    uint32_t                name_map_mask;
} dory2_fitq_file_t;

/* ---------- Code table & normative helpers ---------- */

const dory2_fitq_code_info_t *dory2_fitq_code_info(dory2_fitq_code_t code);
dory2_fitq_code_t             dory2_fitq_parse_code(const char *name);
bool                          dory2_fitq_is_legacy_v1_code(const char *name);
void                          dory2_fitq_ring_words(uint32_t n_steps, const dory2_fitq_code_info_t *ci,
                                                    uint32_t *out_wc, uint32_t *out_wf);
uint32_t                      dory2_fitq_row_words(uint32_t d, const dory2_fitq_code_info_t *ci);

/* ---------- Container lifecycle & integrity ---------- */

bool           dory2_fitq_detect(const char *path_or_dir);
dory2_status_t dory2_fitq_open(dory2_fitq_file_t **out_f, const char *path_or_dir);
void           dory2_fitq_close(dory2_fitq_file_t *f);
const dory2_fitq_tensor_t *dory2_fitq_find(const dory2_fitq_file_t *f, const char *name);
const void    *dory2_fitq_part_ptr(const dory2_fitq_file_t *f, const dory2_fitq_part_t *p);

/* Verify meta.weights_sha256 from raw manifest JSON bytes (unit-testable on FORMAT.md vector!) */
dory2_status_t dory2_fitq_compute_weights_sha256_json(
    const char *manifest_json,
    size_t      manifest_len,
    char        out_hex[65]);

/* Full offline verification of every shard SHA-256 and every tensor_sha256 */
dory2_status_t dory2_fitq_verify_all_hashes(const dory2_fitq_file_t *f);

/* ---------- Pure-C11 CPU reference decoder & math (bit-exact vs FORMAT.md) ---------- */

dory2_status_t dory2_fitq_decode_ring_cpu(
    const uint32_t   *words,
    uint32_t          nvals,
    dory2_fitq_code_t code,
    uint8_t          *out_q);

void dory2_fitq_fwht_f32_cpu(
    float          *x,
    uint32_t        dim,
    uint32_t        block_size,
    const uint32_t *signs,     /* NULL if block_size == 1 */
    bool            is_output); /* false: signs -> FWHT, true: FWHT -> signs */

void dory2_fitq_quant_a8_cpu(
    const float *x_rot,
    uint32_t     K,
    uint32_t     a8_block_size,
    int8_t      *out_a,
    float       *out_scale,
    float       *out_sum_a);

/* Reference matvec y = W x (handles packed/plain8, rot_in/rot_out, A16 or block-A8) */
dory2_status_t dory2_fitq_matvec_cpu(
    const dory2_fitq_file_t   *f,
    const dory2_fitq_tensor_t *t,
    const float               *x,
    bool                       use_a8,
    float                     *out_y);

#ifdef __cplusplus
}
#endif

#endif /* DORY2_FITQ_H */
