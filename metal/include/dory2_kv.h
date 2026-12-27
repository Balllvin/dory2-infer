#ifndef DORY2_KV_H
#define DORY2_KV_H

#include "dory2_common.h"
#include "dory2_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Pure-C LZ4 codec, Dory 2.0 KV-slot mapping (per_loop vs last_loop),
 * GDP state size & checkpointing metadata, and paged COW radix block pool.
 * Zero GPU dependencies — shared identically by CUDA and Metal backends.
 * -------------------------------------------------------------------------- */

/* Pure-C bounds-checked LZ4 block codec + multi-chunk wrapper */
size_t dory2_lz4_compress_bound(size_t src_len);
size_t dory2_lz4_compress(const void *src, size_t src_len, void *dst, size_t dst_cap);
size_t dory2_lz4_decompress(const void *src, size_t src_len, void *dst, size_t dst_cap);
size_t dory2_lz4_compress_chunked(const void *src, size_t src_len, void *dst, size_t dst_cap, size_t chunk_bytes);
size_t dory2_lz4_decompress_chunked(const void *src, size_t src_len, void *dst, size_t dst_cap);

/* Active full-attention KV slot mapping */
typedef struct dory2_kv_map {
    int32_t          kv_slot;      /* [0..active_slots-1], or -1 if not a full-attn layer */
    bool             should_read;  /* true for full-attn layer */
    bool             should_write; /* true on every active loop (ref_vllm overwrites active token each loop) */
    dory2_kv_quant_t slot_quant;   /* per-slot quant (supports asym_loop Q8_0 vs Q4_0!) */
    bool             use_rot;      /* true on rotated Q4_0 loops under asym_loop */
} dory2_kv_map_t;

dory2_kv_quant_t dory2_kv_quant_for_layer_loop(
    const dory2_geom_t *g,
    uint32_t            layer_idx,
    uint32_t            loop_idx,
    dory2_kv_mode_t     mode,
    dory2_kv_quant_t    default_quant);

uint32_t       dory2_kv_active_slots(const dory2_geom_t *g, uint32_t loops, dory2_kv_mode_t mode);
dory2_kv_map_t dory2_kv_map_layer_loop(
    const dory2_geom_t *g,
    uint32_t            layer_idx,
    uint32_t            loop_idx,
    uint32_t            loops,
    dory2_kv_mode_t     mode);

/* Exact KV bytes per token (K + V across all active full-attn slots) */
uint64_t dory2_kv_bytes_per_token(const dory2_geom_t *g, uint32_t loops, dory2_kv_mode_t mode, dory2_kv_quant_t q);

/* Exact GDP recurrent state bytes per slot (S matrix + conv1d history buffer) */
uint64_t dory2_gdp_state_bytes_per_layer(const dory2_geom_t *g);
uint64_t dory2_gdp_conv_bytes_per_layer(const dory2_geom_t *g);
uint32_t dory2_gdp_active_slots(const dory2_geom_t *g, uint32_t loops);
uint64_t dory2_gdp_total_bytes_per_seq(const dory2_geom_t *g, uint32_t loops);

/* Speculative rollback GDP checkpoint descriptor */
typedef struct dory2_gdp_ckpt {
    uint32_t ckpt_id;
    uint32_t slot_id;
    dory2_pos_t pos;
    uint64_t generation;
    bool     valid;
} dory2_gdp_ckpt_t;

/* --------------------------------------------------------------------------
 * Pure-C paged COW radix block allocator (CPU metadata for device KV pool)
 * Prefix hashes ALWAYS fold in (loops, kv_mode, kv_quant, model_hash) so
 * cache entries stay strictly separate across loop counts & quant modes.
 * -------------------------------------------------------------------------- */

typedef struct dory2_kv_pool_cfg {
    uint32_t         max_slots;
    uint32_t         block_tokens;      /* default 16 */
    uint32_t         n_phys_blocks;
    uint32_t         loops;
    dory2_kv_mode_t  kv_mode;
    dory2_kv_quant_t kv_quant;
    uint32_t         asym_sink_tokens;  /* default 32 for asym_loop BF16 sinks */
    uint64_t         model_compat_hash;
    uint64_t         l2_ram_budget_bytes;
    const char      *l3_disk_dir;       /* NULL disables L3 */
    uint64_t         l3_disk_budget_bytes;
    bool             l3_async_write;    /* true enables background F_NOCACHE writer */
} dory2_kv_pool_cfg_t;

typedef struct dory2_kv_stats {
    uint64_t l1_block_hits;
    uint64_t l2_block_promotions;
    uint64_t l3_block_promotions;
    uint64_t l2_evictions;
    uint64_t l3_evictions;
    uint64_t l3_crc_failures;
    uint64_t cow_splits;
    uint64_t l2_used_bytes;
    uint64_t l3_used_bytes;
    uint32_t l2_entries;
    uint32_t l3_entries;
    uint32_t free_blocks;
} dory2_kv_stats_t;

typedef struct dory2_kv_match {
    uint32_t    matched_tokens; /* always aligned down to block_tokens */
    uint32_t    n_blocks;
    dory2_pos_t pos_resume;
} dory2_kv_match_t;

typedef struct dory2_kv_pool dory2_kv_pool_t;

dory2_status_t dory2_kv_pool_init(dory2_kv_pool_t **out_pool, const dory2_kv_pool_cfg_t *cfg);
void           dory2_kv_pool_destroy(dory2_kv_pool_t *pool);

dory2_status_t dory2_kv_pool_match_prefix(
    dory2_kv_pool_t     *pool,
    dory2_slot_id_t      slot,
    const dory2_token_t *toks,
    size_t               n_toks,
    dory2_kv_match_t    *out_match);

dory2_status_t dory2_kv_pool_alloc_range(
    dory2_kv_pool_t *pool,
    dory2_slot_id_t  slot,
    dory2_pos_t      pos_start,
    uint32_t         n_new_toks);

dory2_status_t dory2_kv_pool_commit_tokens(
    dory2_kv_pool_t     *pool,
    dory2_slot_id_t      slot,
    const dory2_token_t *toks,
    dory2_pos_t          pos_start,
    uint32_t             n_toks);

void           dory2_kv_pool_truncate(dory2_kv_pool_t *pool, dory2_slot_id_t slot, dory2_pos_t new_len);
dory2_status_t dory2_kv_pool_cow_fork(dory2_kv_pool_t *pool, dory2_slot_id_t src_slot, dory2_slot_id_t dst_slot);
dory2_status_t dory2_kv_pool_cow_ensure_unique(dory2_kv_pool_t *pool, dory2_slot_id_t slot, dory2_pos_t pos_start, uint32_t n_toks, uint32_t *out_src_blk, uint32_t *out_dst_blk);
void           dory2_kv_pool_release_slot(dory2_kv_pool_t *pool, dory2_slot_id_t slot);
void           dory2_kv_pool_set_slot_namespace(dory2_kv_pool_t *pool, dory2_slot_id_t slot, uint64_t ns_hash);

uint32_t dory2_kv_pool_free_blocks(const dory2_kv_pool_t *pool);
dory2_pos_t dory2_kv_pool_slot_len(const dory2_kv_pool_t *pool, dory2_slot_id_t slot);
const uint32_t *dory2_kv_pool_slot_blocks(const dory2_kv_pool_t *pool, dory2_slot_id_t slot, uint32_t *out_n_blocks);
uint32_t dory2_kv_pool_max_blocks_per_slot(const dory2_kv_pool_t *pool);
uint32_t dory2_kv_pool_block_refcount(const dory2_kv_pool_t *pool, dory2_block_id_t blk);
void     dory2_kv_pool_get_stats(const dory2_kv_pool_t *pool, dory2_kv_stats_t *out);
void     dory2_kv_pool_reset_stats(dory2_kv_pool_t *pool);
uint64_t dory2_kv_pool_pressure_trim(dory2_kv_pool_t *pool, uint64_t target_free_bytes);
uint32_t dory2_kv_pool_evict_radix_lru(dory2_kv_pool_t *pool, uint32_t need_blocks);

/* L2 LZ4 RAM ring & L3 direct-IO CRC32C disk block helpers */
dory2_status_t dory2_kv_l2_put(dory2_kv_pool_t *pool, dory2_hash128_t key, const void *raw, size_t raw_len);
dory2_status_t dory2_kv_l2_get(dory2_kv_pool_t *pool, dory2_hash128_t key, void *out_raw, size_t cap, size_t *out_len);
dory2_status_t dory2_kv_l3_put(dory2_kv_pool_t *pool, dory2_hash128_t key, const void *raw, size_t raw_len);
dory2_status_t dory2_kv_l3_put_async(dory2_kv_pool_t *pool, dory2_hash128_t key, const void *raw, size_t raw_len);
dory2_status_t dory2_kv_l3_get(dory2_kv_pool_t *pool, dory2_hash128_t key, void *out_raw, size_t cap, size_t *out_len);
void           dory2_kv_l3_flush(dory2_kv_pool_t *pool);

#ifdef __cplusplus
}
#endif

#endif /* DORY2_KV_H */
