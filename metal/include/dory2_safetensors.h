#ifndef DORY2_SAFETENSORS_H
#define DORY2_SAFETENSORS_H

#include "dory2_common.h"
#include "dory2_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Pure-C11 zero-copy mmap safetensors loader (single file OR sharded directory)
 * Zero Python, zero external deps — uses common/dory2_json_* helpers. */

#define DORY2_ST_MAX_SHARDS 8u

typedef struct dory2_st_shard {
    int            fd;
    uint8_t       *base;
    size_t         file_size;
    uint64_t       data_start;
    char           path[1024];
} dory2_st_shard_t;

typedef struct dory2_st_tensor {
    char           name[128];
    uint32_t       shard_idx;
    dory2_dtype_t  dtype;
    uint32_t       n_dims;
    uint64_t       shape[4];
    uint64_t       file_offset; /* absolute offset in shard file */
    uint64_t       n_bytes;
} dory2_st_tensor_t;

typedef struct dory2_st_name_slot {
    uint64_t hash;
    int32_t  idx; /* -1 = empty */
} dory2_st_name_slot_t;

typedef struct dory2_st_file {
    dory2_st_shard_t      shards[DORY2_ST_MAX_SHARDS];
    uint32_t              n_shards;
    dory2_st_tensor_t    *tensors;
    size_t                n_tensors;
    size_t                cap_tensors;
    dory2_st_name_slot_t *name_map;
    uint32_t              name_map_mask;
} dory2_st_file_t;

dory2_status_t dory2_st_open(dory2_st_file_t **out_st, const char *path_or_dir);
void           dory2_st_close(dory2_st_file_t *st);
const dory2_st_tensor_t *dory2_st_find(const dory2_st_file_t *st, const char *name);
const void    *dory2_st_data(const dory2_st_file_t *st, const dory2_st_tensor_t *t);

#ifdef __cplusplus
}
#endif

#endif /* DORY2_SAFETENSORS_H */
