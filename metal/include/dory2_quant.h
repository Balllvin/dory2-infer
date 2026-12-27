#ifndef DORY2_QUANT_H
#define DORY2_QUANT_H

#include "dory2_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Quantization types, packed block structs, IEEE-754 half/bf16 converters,
 * CPU reference quant/dequant, and KV Walsh-Hadamard rotation helpers.
 * Pure C11, zero external dependencies, strict-aliasing/UBSan safe.
 * -------------------------------------------------------------------------- */

typedef enum dory2_dtype {
    DORY2_TYPE_F32     = 0,
    DORY2_TYPE_F16     = 1,
    DORY2_TYPE_Q4_0    = 2,
    DORY2_TYPE_Q4_1    = 3,
    DORY2_TYPE_Q5_0    = 6,
    DORY2_TYPE_Q5_1    = 7,
    DORY2_TYPE_Q8_0    = 8,
    DORY2_TYPE_Q8_1    = 9,
    DORY2_TYPE_Q2_K    = 10,
    DORY2_TYPE_Q3_K    = 11,
    DORY2_TYPE_Q4_K    = 12,
    DORY2_TYPE_Q5_K    = 13,
    DORY2_TYPE_Q6_K    = 14,
    DORY2_TYPE_Q8_K    = 15,
    DORY2_TYPE_I8      = 24,
    DORY2_TYPE_I16     = 25,
    DORY2_TYPE_I32     = 26,
    DORY2_TYPE_I64     = 27,
    DORY2_TYPE_F64     = 28,
    DORY2_TYPE_BF16    = 30,
    DORY2_TYPE_NVFP4   = 32, /* metadata/packed-E2M1 support (not native on SM 7.5) */
    DORY2_TYPE_KV_FP16  = 33,
    DORY2_TYPE_KV_Q8_0  = 34,
    DORY2_TYPE_KV_Q4_0  = 35,
    DORY2_TYPE_MXFP8    = 36, /* F8_E4M3 weights + U8 E8M0 scale per 32 elems */
    DORY2_TYPE_F8_E4M3  = 37, /* Raw FP8 E4M3FN weights / NVFP4 block scales */
    DORY2_TYPE_KV_NVFP4 = 38, /* Packed E2M1 + F8_E4M3 scale per 16 elems */
    DORY2_TYPE_COUNT
} dory2_dtype_t;

const char *dory2_dtype_name(dory2_dtype_t dt);
uint32_t    dory2_dtype_block_size(dory2_dtype_t dt);
size_t      dory2_dtype_type_size(dory2_dtype_t dt);
size_t      dory2_dtype_row_bytes(dory2_dtype_t dt, uint64_t ne0);

/* Packed block layouts (little-endian, matches GGML wire bytes exactly) */
typedef struct dory2_block_q4_0 {
    uint16_t d;      /* fp16 scale */
    uint8_t  qs[16]; /* 32 4-bit unsigned nibbles (low=0..15, high=16..31), bias -8 */
} dory2_block_q4_0_t;

typedef struct dory2_block_q8_0 {
    uint16_t d;      /* fp16 scale */
    int8_t   qs[32]; /* 32 signed int8 quants */
} dory2_block_q8_0_t;

typedef struct dory2_block_q8_1 {
    uint16_t d;      /* fp16 scale */
    uint16_t s;      /* fp16 d * sum(qs) */
    int8_t   qs[32];
} dory2_block_q8_1_t;

typedef struct dory2_block_q4_k {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
} dory2_block_q4_k_t;

typedef struct dory2_block_q5_k {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
} dory2_block_q5_k_t;

typedef struct dory2_block_q6_k {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
} dory2_block_q6_k_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(dory2_block_q4_0_t) == 18u,  "Q4_0 block size");
_Static_assert(sizeof(dory2_block_q8_0_t) == 34u,  "Q8_0 block size");
_Static_assert(sizeof(dory2_block_q8_1_t) == 36u,  "Q8_1 block size");
_Static_assert(sizeof(dory2_block_q4_k_t) == 144u, "Q4_K block size");
_Static_assert(sizeof(dory2_block_q5_k_t) == 176u, "Q5_K block size");
_Static_assert(sizeof(dory2_block_q6_k_t) == 210u, "Q6_K block size");
#endif

/* Bit-exact IEEE-754 scalar conversions */
float    dory2_f16_to_f32(uint16_t h);
uint16_t dory2_f32_to_f16(float f);
float    dory2_bf16_to_f32(uint16_t b);
uint16_t dory2_f32_to_bf16(float f);
float    dory2_e4m3_to_f32(uint8_t v);
uint8_t  dory2_f32_to_e4m3(float f);
float    dory2_e8m0_to_f32(uint8_t v);
float    dory2_e2m1_to_f32(uint8_t code4);

/* CPU reference weight quant/dequant (row length n must be multiple of block_size) */
dory2_status_t dory2_dequant_row(dory2_dtype_t dt, const void *src, uint32_t n, float *dst);
dory2_status_t dory2_dequant_nvfp4_row(const uint8_t *packed, const uint8_t *scales_e4m3, float ws2, uint32_t n, float *dst);
dory2_status_t dory2_dequant_mxfp8_row(const uint8_t *weights_e4m3, const uint8_t *scales_e8m0, uint32_t n, float *dst);
dory2_status_t dory2_quantize_nvfp4_row(const float *src, uint32_t n, float ws2, uint8_t *dst_packed, uint8_t *dst_scales_e4m3);
dory2_status_t dory2_quantize_q4_0(const float *src, uint32_t n, dory2_block_q4_0_t *dst);
dory2_status_t dory2_quantize_q8_0(const float *src, uint32_t n, dory2_block_q8_0_t *dst);
void           dory2_dequant_q4_0_block(const dory2_block_q4_0_t *b, float out[32]);
void           dory2_dequant_q4_1_block(const uint8_t raw[20], float out[32]);
void           dory2_dequant_q8_0_block(const dory2_block_q8_0_t *b, float out[32]);
void           dory2_dequant_q2_k_block(const uint8_t raw[84], float out[256]);
void           dory2_dequant_q3_k_block(const uint8_t raw[110], float out[256]);
void           dory2_dequant_q4_k_block(const dory2_block_q4_k_t *b, float out[256]);
void           dory2_dequant_q5_k_block(const dory2_block_q5_k_t *b, float out[256]);
void           dory2_dequant_q6_k_block(const dory2_block_q6_k_t *b, float out[256]);

/* --------------------------------------------------------------------------
 * KV-cache Hadamard rotation & optional K-bias (matches ablit-prep KV tuning)
 * Rotation is orthonormal: x -> FWHT(x * signs) / sqrt(dim).
 * Inverse: x_hat -> FWHT(x_hat) / sqrt(dim) * signs.
 * -------------------------------------------------------------------------- */

typedef struct dory2_kv_rot {
    bool     enabled;
    uint32_t head_dim;  /* must be power of two (e.g. 128) */
    uint64_t seed;      /* 0 -> identity sign vector (pure FWHT) */
    float   *signs;     /* optional [head_dim], values +1.0f or -1.0f */
} dory2_kv_rot_t;

dory2_status_t dory2_kv_rot_init(dory2_kv_rot_t *rot, uint32_t head_dim, uint64_t seed, bool enabled);
void           dory2_kv_rot_free(dory2_kv_rot_t *rot);
void           dory2_fwht_inplace_f32(float *x, uint32_t dim);
void           dory2_kv_rot_forward_f32(const dory2_kv_rot_t *rot, float *x);
void           dory2_kv_rot_inverse_f32(const dory2_kv_rot_t *rot, float *x);

/* SoA KV-head payload sizes (coalesced 4B/2B-aligned device layout):
 *   FP16: head_dim * 2 bytes (e.g. 256 B for d=128)
 *   Q8_0: head_dim bytes int8 + (head_dim/32) * 2 bytes fp16 scales (136 B for d=128)
 *   Q4_0: head_dim/2 bytes nibbles + (head_dim/32) * 2 bytes fp16 scales (72 B for d=128)
 */
size_t dory2_kv_soa_data_bytes(uint32_t head_dim, dory2_kv_quant_t q);
size_t dory2_kv_soa_scale_bytes(uint32_t head_dim, dory2_kv_quant_t q);
size_t dory2_kv_soa_head_bytes(uint32_t head_dim, dory2_kv_quant_t q);

/* Pack/unpack one KV head vector (with optional rotation) into SoA bytes */
dory2_status_t dory2_kv_pack_head(
    dory2_kv_quant_t      q,
    const dory2_kv_rot_t *rot,
    const float          *src,
    uint32_t              head_dim,
    uint8_t              *dst_data,
    uint16_t             *dst_scales_f16);

dory2_status_t dory2_kv_unpack_head(
    dory2_kv_quant_t      q,
    const dory2_kv_rot_t *rot,
    const uint8_t        *src_data,
    const uint16_t       *src_scales_f16,
    uint32_t              head_dim,
    float                *dst);

#ifdef __cplusplus
}
#endif

#endif /* DORY2_QUANT_H */
