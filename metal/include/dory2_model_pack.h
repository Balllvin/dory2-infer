#ifndef DORY2_MODEL_PACK_H
#define DORY2_MODEL_PACK_H

#include "dory2_common.h"
#include "dory2_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * 1) Custom aligned packed binary format (.d2pk v1)
 *    Shared byte-for-byte across Python exporter, CUDA, and Metal.
 *    All tensor payloads start at 256-byte aligned file offsets.
 *    All integer fields are little-endian.
 *
 * File layout:
 *   [0 .. 63]                     dory2_pack_header_t (64 bytes)
 *   [tensor_table_offset .. ]     n_tensors * dory2_pack_tensor_entry_t (160 B each)
 *   [meta_offset .. +meta_size]   sequence of dory2_pack_meta_tlv_t records
 *   [data_offset .. total_size]   256B-aligned raw/quantized tensor payloads
 * -------------------------------------------------------------------------- */

#define D2PK_MAGIC   "D2PK"
#define D2PK_VERSION 1u

/* Header flags */
#define D2PK_FLAG_HAS_CONFIG_JSON    (1u << 0)
#define D2PK_FLAG_HAS_TOKENIZER_JSON (1u << 1)
#define D2PK_FLAG_HAS_CHAT_TEMPLATE  (1u << 2)
#define D2PK_FLAG_HAS_KV_ROT         (1u << 3)
#define D2PK_FLAG_HAS_K_BIAS         (1u << 4)
#define D2PK_FLAG_HAS_DRAFTER        (1u << 5)
#define D2PK_FLAG_INT4_KV_TUNED      (1u << 6)
#define D2PK_FLAG_LAST_LOOP_TUNED    (1u << 7)

/* Per-tensor flags */
#define D2PK_TFLAG_SHARED_WS2 (1u << 0)
#define D2PK_TFLAG_ROTATED    (1u << 1)
#define D2PK_TFLAG_DRAFTER    (1u << 2)
#define D2PK_TFLAG_ROW_MAJOR  (1u << 3) /* default convention: [out_dim, in_dim] */

/* Metadata TLV types */
typedef enum d2pk_meta_type {
    D2PK_META_CONFIG_JSON     = 1u,
    D2PK_META_TOKENIZER_JSON  = 2u,
    D2PK_META_CHAT_TEMPLATE   = 3u,
    D2PK_META_KV_ROT_PARAMS   = 4u, /* {u32 enabled, u32 head_dim, u64 seed, f32 signs[head_dim]?} */
    D2PK_META_K_BIAS_META     = 5u, /* JSON descriptor mapping layer -> K-bias tensor name */
    D2PK_META_DRAFTER_JSON    = 6u,
    D2PK_META_PROVENANCE_JSON = 7u,
    D2PK_META_KV_ROT_OFFLINE  = 8u, /* offline-folded R_K/R_V orthogonal rotation metadata */
    D2PK_META_ASYM_KV_SINK    = 9u  /* asymmetric per-loop KV + N_sink=32 BF16 sink metadata */
} d2pk_meta_type_t;

typedef struct dory2_pack_header {
    char     magic[4];            /* "D2PK" */
    uint32_t version;             /* 1 */
    uint32_t flags;               /* D2PK_FLAG_* */
    uint32_t n_tensors;
    uint64_t tensor_table_offset; /* typically 64 */
    uint64_t meta_offset;
    uint64_t meta_size;
    uint64_t data_offset;         /* 256B aligned */
    uint64_t total_file_size;
    uint32_t header_crc32c;       /* CRC32C of header bytes with this field = 0 */
    uint32_t reserved0;
} dory2_pack_header_t;

typedef struct dory2_pack_tensor_entry {
    char     name[96];     /* NUL-terminated canonical HF/Dory2 tensor name */
    uint32_t dtype;        /* dory2_dtype_t */
    uint32_t n_dims;       /* 1..4 */
    uint32_t flags;        /* D2PK_TFLAG_* */
    uint32_t crc32c;       /* CRC32C of payload bytes (0 if unchecked) */
    uint64_t dims[4];      /* logical shape (unused dims = 1) */
    uint64_t data_offset;  /* absolute file offset, multiple of 256 */
    uint64_t n_bytes;      /* exact payload bytes */
} dory2_pack_tensor_entry_t;

typedef struct dory2_pack_meta_tlv {
    uint32_t type;         /* d2pk_meta_type_t */
    uint32_t size;         /* unpadded payload bytes */
    uint32_t crc32c;       /* CRC32C of payload bytes */
    uint32_t reserved;     /* 0 */
} dory2_pack_meta_tlv_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(dory2_pack_header_t) == 64u, "d2pk header must be 64B");
_Static_assert(sizeof(dory2_pack_tensor_entry_t) == 160u, "d2pk tensor entry must be 160B");
_Static_assert(sizeof(dory2_pack_meta_tlv_t) == 16u, "d2pk meta TLV header must be 16B");
#endif

typedef struct dory2_pack_file {
    const uint8_t                   *base;
    size_t                           file_size;
    int                              fd;
    dory2_pack_header_t              header;
    const dory2_pack_tensor_entry_t *tensors;
} dory2_pack_file_t;

dory2_status_t dory2_pack_open(dory2_pack_file_t **out_pf, const char *path);
void           dory2_pack_close(dory2_pack_file_t *pf);
const dory2_pack_tensor_entry_t *dory2_pack_find(const dory2_pack_file_t *pf, const char *name);
const void    *dory2_pack_tensor_data(const dory2_pack_file_t *pf, const dory2_pack_tensor_entry_t *t);
dory2_status_t dory2_pack_get_meta(const dory2_pack_file_t *pf, d2pk_meta_type_t type, const void **out_ptr, size_t *out_size);
dory2_status_t dory2_pack_verify_crc(const dory2_pack_file_t *pf);

/* Minimal writer for unit tests and C tools */
typedef struct dory2_pack_write_tensor {
    const char   *name;
    dory2_dtype_t dtype;
    uint32_t      n_dims;
    uint32_t      flags;
    uint64_t      dims[4];
    const void   *data;
    uint64_t      n_bytes;
} dory2_pack_write_tensor_t;

typedef struct dory2_pack_write_meta {
    d2pk_meta_type_t type;
    const void      *data;
    uint32_t         size;
} dory2_pack_write_meta_t;

dory2_status_t dory2_pack_write(
    const char                      *path,
    uint32_t                         flags,
    const dory2_pack_write_meta_t   *metas,
    uint32_t                         n_metas,
    const dory2_pack_write_tensor_t *tensors,
    uint32_t                         n_tensors);

/* --------------------------------------------------------------------------
 * 2) Zero-copy mmap GGUF v3 loader (for direct official Dory2.0 GGUF loading)
 * -------------------------------------------------------------------------- */

#define DORY2_GGUF_MAGIC   0x46554747u /* "GGUF" LE */
#define DORY2_GGUF_VERSION 3u

typedef enum dory2_gguf_vtype {
    DORY2_GGUF_T_UINT8   = 0,
    DORY2_GGUF_T_INT8    = 1,
    DORY2_GGUF_T_UINT16  = 2,
    DORY2_GGUF_T_INT16   = 3,
    DORY2_GGUF_T_UINT32  = 4,
    DORY2_GGUF_T_INT32   = 5,
    DORY2_GGUF_T_FLOAT32 = 6,
    DORY2_GGUF_T_BOOL    = 7,
    DORY2_GGUF_T_STRING  = 8,
    DORY2_GGUF_T_ARRAY   = 9,
    DORY2_GGUF_T_UINT64  = 10,
    DORY2_GGUF_T_INT64   = 11,
    DORY2_GGUF_T_FLOAT64 = 12
} dory2_gguf_vtype_t;

typedef struct dory2_gguf_str {
    const char *ptr;
    uint64_t    len;
} dory2_gguf_str_t;

typedef struct dory2_gguf_kv {
    dory2_gguf_str_t   key;
    dory2_gguf_vtype_t type;
    dory2_gguf_vtype_t arr_type;
    uint64_t           arr_len;
    const uint8_t     *raw_val;
    uint64_t           raw_bytes;
} dory2_gguf_kv_t;

typedef struct dory2_gguf_tensor {
    dory2_gguf_str_t name;
    uint32_t         n_dims;
    uint64_t         ne[4];
    dory2_dtype_t    dtype;
    uint64_t         rel_offset;
    const uint8_t   *data;
    size_t           n_bytes;
} dory2_gguf_tensor_t;

typedef struct dory2_gguf_file dory2_gguf_file_t;

dory2_status_t dory2_gguf_open(dory2_gguf_file_t **out_gf, const char *path);
void           dory2_gguf_close(dory2_gguf_file_t *gf);
uint64_t       dory2_gguf_file_size(const dory2_gguf_file_t *gf);
int            dory2_gguf_fd(const dory2_gguf_file_t *gf);
const uint8_t *dory2_gguf_base(const dory2_gguf_file_t *gf);
uint64_t       dory2_gguf_n_kv(const dory2_gguf_file_t *gf);
uint64_t       dory2_gguf_n_tensors(const dory2_gguf_file_t *gf);
const dory2_gguf_kv_t     *dory2_gguf_find_kv(const dory2_gguf_file_t *gf, const char *key);
const dory2_gguf_tensor_t *dory2_gguf_find_tensor(const dory2_gguf_file_t *gf, const char *name);
const dory2_gguf_tensor_t *dory2_gguf_tensor_at(const dory2_gguf_file_t *gf, uint64_t idx);
bool           dory2_gguf_kv_u32(const dory2_gguf_file_t *gf, const char *key, uint32_t *out);
bool           dory2_gguf_kv_i32(const dory2_gguf_file_t *gf, const char *key, int32_t *out);
bool           dory2_gguf_kv_f32(const dory2_gguf_file_t *gf, const char *key, float *out);
bool           dory2_gguf_kv_bool(const dory2_gguf_file_t *gf, const char *key, bool *out);
bool           dory2_gguf_kv_str(const dory2_gguf_file_t *gf, const char *key, dory2_gguf_str_t *out);

dory2_status_t dory2_tokenizer_init_from_gguf(dory2_tokenizer_t **out_tok, const dory2_gguf_file_t *gf);

#ifdef __cplusplus
}
#endif

#endif /* DORY2_MODEL_PACK_H */
