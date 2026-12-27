#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#else
#define _GNU_SOURCE 1
#endif

#include "dory2_kv.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define D2_LZ4_HASH_LOG 12u
#define D2_LZ4_HASH_SZ  (1u << D2_LZ4_HASH_LOG)
#define D2_LZ4_MINMATCH 4u
#define D2_LZ4_MAX_DIST 65535u
#define D2_L3_MAGIC     0x44324B56u /* "D2KV" */
#define D2_LZ_MAGIC     0x5A4C3244u /* "D2LZ" */

static inline uint32_t lz4_r32(const uint8_t *p) { uint32_t v = 0; memcpy(&v, p, 4); return v; }
static inline uint32_t lz4_h4(uint32_t v) { return (v * 2654435761u) >> (32u - D2_LZ4_HASH_LOG); }

size_t dory2_lz4_compress_bound(size_t src_len) {
    return (src_len > (SIZE_MAX - 64u)) ? 0u : (src_len + (src_len / 255u) + 32u);
}

static size_t lz4_write_ext(uint8_t *dst, size_t pos, size_t cap, size_t extra) {
    while (extra >= 255u) { if (pos >= cap) return 0u; dst[pos++] = 255u; extra -= 255u; }
    if (pos >= cap) return 0u;
    dst[pos++] = (uint8_t)extra;
    return pos;
}

size_t dory2_lz4_compress(const void *src, size_t src_len, void *dst, size_t dst_cap) {
    if (!dst || dst_cap == 0u || (!src && src_len > 0u)) return 0u;
    const uint8_t *in = (const uint8_t *)src;
    uint8_t *out = (uint8_t *)dst;
    if (src_len == 0u) { out[0] = 0u; return 1u; }
    uint32_t table[D2_LZ4_HASH_SZ];
    memset(table, 0, sizeof(table));
    size_t anchor = 0u, ip = 0u, op = 0u;
    size_t limit = (src_len > 12u) ? (src_len - 12u) : 0u;
    while (ip < limit) {
        uint32_t seq = lz4_r32(in + ip);
        uint32_t h = lz4_h4(seq);
        size_t ref = (size_t)table[h];
        table[h] = (uint32_t)ip;
        if (ref < ip && (ip - ref) <= D2_LZ4_MAX_DIST && lz4_r32(in + ref) == seq) {
            size_t lit = ip - anchor;
            if (op >= dst_cap) return 0u;
            size_t tok_pos = op++;
            uint8_t tok = (uint8_t)((lit >= 15u ? 15u : lit) << 4);
            if (lit >= 15u) { op = lz4_write_ext(out, op, dst_cap, lit - 15u); if (op == 0u) return 0u; }
            if (op + lit + 2u > dst_cap) return 0u;
            if (lit > 0u) { memcpy(out + op, in + anchor, lit); op += lit; }
            uint16_t dist = (uint16_t)(ip - ref);
            out[op++] = (uint8_t)(dist & 0xFFu);
            out[op++] = (uint8_t)(dist >> 8);
            size_t mlen = D2_LZ4_MINMATCH;
            while (ip + mlen + 8u <= src_len) {
                uint64_t a = 0, b = 0;
                memcpy(&a, in + ref + mlen, 8);
                memcpy(&b, in + ip + mlen, 8);
                if (a == b) { mlen += 8u; continue; }
                break;
            }
            while (ip + mlen < src_len && in[ref + mlen] == in[ip + mlen]) ++mlen;
            size_t enc_m = mlen - D2_LZ4_MINMATCH;
            if (enc_m >= 15u) { tok |= 15u; op = lz4_write_ext(out, op, dst_cap, enc_m - 15u); if (op == 0u) return 0u; }
            else tok |= (uint8_t)enc_m;
            out[tok_pos] = tok;
            ip += mlen;
            anchor = ip;
        } else {
            ++ip;
        }
    }
    size_t last = src_len - anchor;
    if (op >= dst_cap) return 0u;
    out[op++] = (uint8_t)((last >= 15u ? 15u : last) << 4);
    if (last >= 15u) { op = lz4_write_ext(out, op, dst_cap, last - 15u); if (op == 0u) return 0u; }
    if (op + last > dst_cap) return 0u;
    if (last > 0u) { memcpy(out + op, in + anchor, last); op += last; }
    return op;
}

size_t dory2_lz4_decompress(const void *src, size_t src_len, void *dst, size_t dst_cap) {
    if (!src || src_len == 0u || (!dst && dst_cap > 0u)) return 0u;
    const uint8_t *in = (const uint8_t *)src;
    uint8_t *out = (uint8_t *)dst;
    size_t ip = 0u, op = 0u;
    while (ip < src_len) {
        uint8_t tok = in[ip++];
        size_t lit = (size_t)(tok >> 4);
        if (lit == 15u) {
            uint8_t s;
            do {
                if (ip >= src_len) return 0u;
                s = in[ip++];
                if (lit > SIZE_MAX - (size_t)s) return 0u;
                lit += (size_t)s;
            } while (s == 255u);
        }
        if (lit > src_len - ip || lit > dst_cap - op) return 0u;
        if (lit > 0u) { memcpy(out + op, in + ip, lit); ip += lit; op += lit; }
        if (ip >= src_len) return op;
        if (src_len - ip < 2u) return 0u;
        uint16_t dist = (uint16_t)in[ip] | ((uint16_t)in[ip + 1] << 8);
        ip += 2u;
        if (dist == 0u || dist > op) return 0u;
        size_t mlen = (size_t)(tok & 0x0Fu) + D2_LZ4_MINMATCH;
        if ((tok & 0x0Fu) == 15u) {
            uint8_t s;
            do {
                if (ip >= src_len) return 0u;
                s = in[ip++];
                if (mlen > SIZE_MAX - (size_t)s) return 0u;
                mlen += (size_t)s;
            } while (s == 255u);
        }
        if (mlen > dst_cap - op) return 0u;
        size_t mp = op - (size_t)dist;
        if (dist >= 8u) {
            size_t k = 0u;
            while (k + 8u <= mlen) { memcpy(out + op + k, out + mp + k, 8u); k += 8u; }
            for (; k < mlen; ++k) out[op + k] = out[mp + k];
            op += mlen;
        } else {
            for (size_t k = 0u; k < mlen; ++k) out[op++] = out[mp++];
        }
    }
    return op;
}

typedef struct lz_chunk_hdr { uint32_t magic, n_chunks; } lz_chunk_hdr_t;
typedef struct lz_chunk_rec { uint32_t raw_len, comp_len; } lz_chunk_rec_t;

size_t dory2_lz4_compress_chunked(const void *src, size_t src_len, void *dst, size_t dst_cap, size_t chunk_bytes) {
    if (!src || !dst || src_len == 0u || dst_cap < sizeof(lz_chunk_hdr_t)) return 0u;
    if (chunk_bytes == 0u) chunk_bytes = 64u * 1024u;
    size_t n_ch = (src_len + chunk_bytes - 1u) / chunk_bytes;
    if (n_ch > 65536u) return 0u;
    size_t hdr_sz = sizeof(lz_chunk_hdr_t) + n_ch * sizeof(lz_chunk_rec_t);
    if (hdr_sz > dst_cap) return 0u;
    uint8_t *out = (uint8_t *)dst;
    const uint8_t *in = (const uint8_t *)src;
    lz_chunk_hdr_t hdr = { D2_LZ_MAGIC, (uint32_t)n_ch };
    memcpy(out, &hdr, sizeof(hdr));
    size_t op = hdr_sz;
    for (size_t i = 0u; i < n_ch; ++i) {
        size_t off = i * chunk_bytes;
        size_t cl = (src_len - off < chunk_bytes) ? (src_len - off) : chunk_bytes;
        size_t cw = dory2_lz4_compress(in + off, cl, out + op, dst_cap - op);
        if (cw == 0u || cl > UINT32_MAX || cw > UINT32_MAX) return 0u;
        lz_chunk_rec_t rec = { (uint32_t)cl, (uint32_t)cw };
        memcpy(out + sizeof(hdr) + i * sizeof(rec), &rec, sizeof(rec));
        op += cw;
    }
    return op;
}

size_t dory2_lz4_decompress_chunked(const void *src, size_t src_len, void *dst, size_t dst_cap) {
    if (!src || !dst || src_len < sizeof(lz_chunk_hdr_t)) return 0u;
    const uint8_t *in = (const uint8_t *)src;
    uint8_t *out = (uint8_t *)dst;
    lz_chunk_hdr_t hdr;
    memcpy(&hdr, in, sizeof(hdr));
    if (hdr.magic != D2_LZ_MAGIC || hdr.n_chunks == 0u || hdr.n_chunks > 65536u) return 0u;
    size_t hdr_sz = sizeof(hdr) + (size_t)hdr.n_chunks * sizeof(lz_chunk_rec_t);
    if (hdr_sz > src_len) return 0u;
    size_t ip = hdr_sz, op = 0u;
    for (uint32_t i = 0u; i < hdr.n_chunks; ++i) {
        lz_chunk_rec_t rec;
        memcpy(&rec, in + sizeof(hdr) + (size_t)i * sizeof(rec), sizeof(rec));
        if (rec.comp_len > src_len - ip || rec.raw_len > dst_cap - op) return 0u;
        size_t got = dory2_lz4_decompress(in + ip, rec.comp_len, out + op, rec.raw_len);
        if (got != rec.raw_len) return 0u;
        ip += rec.comp_len;
        op += got;
    }
    return op;
}

dory2_kv_quant_t dory2_kv_quant_for_layer_loop(
    const dory2_geom_t *g, uint32_t layer_idx, uint32_t loop_idx,
    dory2_kv_mode_t mode, dory2_kv_quant_t default_quant)
{
    if (mode != DORY2_KV_ASYM_LOOP || !g) return default_quant;
    uint32_t rec_start = g->n_input_layers;
    uint32_t rec_end = rec_start + g->n_recurrent_layers;
    /* Prelude [0..13], coda [38..51], and Loop 1 (loop_idx==0) use Q8_0; Loops 2..4 use rotated Q4_0 */
    if (layer_idx < rec_start || layer_idx >= rec_end || loop_idx == 0u) {
        return DORY2_KV_Q8_0;
    }
    return DORY2_KV_Q4_0;
}

uint32_t dory2_kv_active_slots(const dory2_geom_t *g, uint32_t loops, dory2_kv_mode_t mode) {
    if (!g) return 0u;
    if (loops == 0u) loops = g->default_loops ? g->default_loops : 1u;
    return g->n_full_input + g->n_full_output +
           g->n_full_recurrent * ((mode == DORY2_KV_LAST_LOOP) ? 1u : loops);
}

dory2_kv_map_t dory2_kv_map_layer_loop(
    const dory2_geom_t *g, uint32_t layer_idx, uint32_t loop_idx,
    uint32_t loops, dory2_kv_mode_t mode)
{
    dory2_kv_map_t r = { -1, false, false, DORY2_KV_FP16, false };
    if (!g || layer_idx >= g->n_layers || g->layer_types[layer_idx] != DORY2_LAYER_FULL_ATTN) return r;
    if (loops == 0u) loops = g->default_loops ? g->default_loops : 1u;
    uint32_t rec_start = g->n_input_layers, rec_end = rec_start + g->n_recurrent_layers;
    if (layer_idx < rec_start) {
        int32_t idx = 0;
        for (uint32_t i = 0u; i < layer_idx; ++i) if (g->layer_types[i] == DORY2_LAYER_FULL_ATTN) ++idx;
        r.kv_slot = idx;
        r.should_read = true;
        r.should_write = true;
        r.slot_quant = (mode == DORY2_KV_ASYM_LOOP) ? DORY2_KV_Q8_0 : DORY2_KV_FP16;
        return r;
    }
    if (layer_idx < rec_end) {
        if (loop_idx >= loops) return r;
        int32_t local = 0;
        for (uint32_t i = rec_start; i < layer_idx; ++i) if (g->layer_types[i] == DORY2_LAYER_FULL_ATTN) ++local;
        if (mode == DORY2_KV_LAST_LOOP) {
            r.kv_slot = (int32_t)g->n_full_input + local;
            r.should_read = true;
            r.should_write = true;
        } else {
            r.kv_slot = (int32_t)g->n_full_input + (int32_t)loop_idx * (int32_t)g->n_full_recurrent + local;
            r.should_read = true;
            r.should_write = true;
            if (mode == DORY2_KV_ASYM_LOOP) {
                r.slot_quant = (loop_idx == 0u) ? DORY2_KV_Q8_0 : DORY2_KV_Q4_0;
                r.use_rot = (loop_idx >= 1u);
            }
        }
        return r;
    }
    int32_t local = 0;
    for (uint32_t i = rec_end; i < layer_idx; ++i) if (g->layer_types[i] == DORY2_LAYER_FULL_ATTN) ++local;
    uint32_t rec_slots = (mode == DORY2_KV_LAST_LOOP) ? g->n_full_recurrent : (loops * g->n_full_recurrent);
    r.kv_slot = (int32_t)(g->n_full_input + rec_slots) + local;
    r.should_read = true;
    r.should_write = true;
    r.slot_quant = (mode == DORY2_KV_ASYM_LOOP) ? DORY2_KV_Q8_0 : DORY2_KV_FP16;
    return r;
}

uint64_t dory2_kv_bytes_per_token(const dory2_geom_t *g, uint32_t loops, dory2_kv_mode_t mode, dory2_kv_quant_t q) {
    if (!g) return 0u;
    if (loops == 0u) loops = g->default_loops ? g->default_loops : 1u;
    if (mode == DORY2_KV_ASYM_LOOP) {
        uint64_t q8_slots = (uint64_t)g->n_full_input + (uint64_t)g->n_full_output + (uint64_t)g->n_full_recurrent;
        uint64_t q4_slots = (loops > 1u) ? (uint64_t)g->n_full_recurrent * (uint64_t)(loops - 1u) : 0u;
        uint64_t b8 = 2u * (uint64_t)g->n_kv_heads * (uint64_t)dory2_kv_soa_head_bytes(g->head_dim, DORY2_KV_Q8_0);
        uint64_t b4 = 2u * (uint64_t)g->n_kv_heads * (uint64_t)dory2_kv_soa_head_bytes(g->head_dim, DORY2_KV_Q4_0);
        return q8_slots * b8 + q4_slots * b4;
    }
    return (uint64_t)dory2_kv_active_slots(g, loops, mode) * 2u * (uint64_t)g->n_kv_heads *
           (uint64_t)dory2_kv_soa_head_bytes(g->head_dim, q);
}

uint64_t dory2_gdp_state_bytes_per_layer(const dory2_geom_t *g) {
    if (!g) return 0u;
    return (uint64_t)g->linear_num_v_heads * (uint64_t)g->linear_k_head_dim * (uint64_t)g->linear_v_head_dim * sizeof(float);
}

uint64_t dory2_gdp_conv_bytes_per_layer(const dory2_geom_t *g) {
    if (!g || g->linear_conv_kernel <= 1u) return 0u;
    uint64_t hh = g->linear_num_householder ? (uint64_t)g->linear_num_householder : 1u;
    uint64_t q_dim = (uint64_t)g->linear_num_k_heads * (uint64_t)g->linear_k_head_dim;
    uint64_t kv_dim = hh * (q_dim + (uint64_t)g->linear_num_v_heads * (uint64_t)g->linear_v_head_dim);
    uint64_t qkv_dim = q_dim + kv_dim;
    return qkv_dim * (uint64_t)(g->linear_conv_kernel - 1u) * sizeof(float);
}

uint32_t dory2_gdp_active_slots(const dory2_geom_t *g, uint32_t loops) {
    if (!g) return 0u;
    if (loops == 0u) loops = g->default_loops ? g->default_loops : 1u;
    return g->n_linear_input + g->n_linear_output + g->n_linear_recurrent * (g->gdp_state_per_loop ? loops : 1u);
}

uint64_t dory2_gdp_total_bytes_per_seq(const dory2_geom_t *g, uint32_t loops) {
    if (!g) return 0u;
    return (uint64_t)dory2_gdp_active_slots(g, loops) * (dory2_gdp_state_bytes_per_layer(g) + dory2_gdp_conv_bytes_per_layer(g));
}

typedef struct kv_blk_meta {
    uint32_t        refcount;
    dory2_hash128_t key;
    bool            indexed;
    uint64_t        lru_tick;
    uint32_t        next_free;
} kv_blk_meta_t;

typedef struct kv_radix_slot { dory2_hash128_t key; uint32_t blk_id; } kv_radix_slot_t;
typedef struct kv_l2_entry { dory2_hash128_t key; uint8_t *comp; size_t comp_len; size_t raw_len; uint64_t lru_tick; } kv_l2_entry_t;
typedef struct kv_l3_entry { dory2_hash128_t key; uint64_t file_bytes; uint64_t lru_tick; } kv_l3_entry_t;

typedef struct kv_slot_state {
    uint32_t        *blocks;
    dory2_hash128_t *blk_hashes;     /* full-block hash after block i */
    dory2_token_t   *pending_toks;   /* partial tail block tokens [0..block_tokens-1] */
    uint32_t         pending_count;
    uint32_t         n_blocks;
    uint32_t         n_hashed_blocks;
    dory2_pos_t      len;
    dory2_hash128_t  tip_hash;
    uint64_t         ns_hash;
} kv_slot_state_t;

typedef struct l3_write_job {
    dory2_hash128_t      key;
    uint8_t             *data;
    size_t               len;
    struct l3_write_job *next;
} l3_write_job_t;

struct dory2_kv_pool {
    dory2_kv_pool_cfg_t cfg;
    uint64_t            mode_seed;
    uint32_t            max_blocks_per_slot;
    uint32_t            free_head;
    uint32_t            n_free;
    uint32_t            radix_mask;
    kv_blk_meta_t      *blks;
    kv_radix_slot_t    *radix;
    kv_slot_state_t    *slots;
    /* L2 LZ4 RAM cache */
    kv_l2_entry_t      *l2;
    uint32_t            l2_cap, l2_count;
    uint64_t            l2_used_bytes;
    /* L3 SSD index & async writer */
    kv_l3_entry_t      *l3;
    uint32_t            l3_cap, l3_count;
    uint64_t            l3_used_bytes;
    pthread_mutex_t     l3_mu;
    pthread_cond_t      l3_cv;
    pthread_t           l3_th;
    bool                l3_running, l3_stop;
    l3_write_job_t     *l3_q_head, *l3_q_tail;
    uint64_t            lru_clock;
    dory2_kv_stats_t    stats;
};

static dory2_hash128_t base_mode_hash(uint64_t seed) {
    dory2_hash128_t h = { seed, seed ^ UINT64_C(0x517CC1B727220A95) };
    return h;
}

static uint64_t compute_mode_seed(const dory2_kv_pool_cfg_t *c) {
    return (c->model_compat_hash ^ UINT64_C(0xD024020000000001)) ^
           (((uint64_t)c->loops << 40) ^ ((uint64_t)c->kv_mode << 32) ^
            ((uint64_t)c->kv_quant << 24) ^ ((uint64_t)c->asym_sink_tokens << 12) ^
            (uint64_t)c->block_tokens);
}

static void radix_remove(dory2_kv_pool_t *p, uint32_t b) {
    if (!p->blks[b].indexed) return;
    uint32_t idx = (uint32_t)p->blks[b].key.lo & p->radix_mask;
    for (uint32_t s = 0u; s <= p->radix_mask; ++s) {
        kv_radix_slot_t *e = &p->radix[(idx + s) & p->radix_mask];
        if (e->blk_id == b) {
            e->blk_id = DORY2_INVALID_BLOCK;
            /* Linear-probe delete fixup: reinsert following cluster */
            uint32_t hole = (idx + s) & p->radix_mask;
            for (uint32_t k = 1u; k <= p->radix_mask; ++k) {
                uint32_t cur = (hole + k) & p->radix_mask;
                if (p->radix[cur].blk_id == DORY2_INVALID_BLOCK) break;
                kv_radix_slot_t mv = p->radix[cur];
                p->radix[cur].blk_id = DORY2_INVALID_BLOCK;
                uint32_t dst = (uint32_t)mv.key.lo & p->radix_mask;
                while (p->radix[dst].blk_id != DORY2_INVALID_BLOCK) dst = (dst + 1u) & p->radix_mask;
                p->radix[dst] = mv;
            }
            break;
        }
        if (e->blk_id == DORY2_INVALID_BLOCK) break;
    }
    p->blks[b].indexed = false;
    p->blks[b].key.lo = 0u;
    p->blks[b].key.hi = 0u;
}

static void radix_insert(dory2_kv_pool_t *p, dory2_hash128_t key, uint32_t blk_id) {
    uint32_t idx = (uint32_t)key.lo & p->radix_mask;
    for (uint32_t s = 0u; s <= p->radix_mask; ++s) {
        kv_radix_slot_t *e = &p->radix[(idx + s) & p->radix_mask];
        if (e->blk_id == DORY2_INVALID_BLOCK || dory2_hash128_eq(e->key, key)) {
            if (e->blk_id != DORY2_INVALID_BLOCK && e->blk_id != blk_id && e->blk_id < p->cfg.n_phys_blocks) {
                p->blks[e->blk_id].indexed = false;
                p->blks[e->blk_id].key.lo = 0u;
                p->blks[e->blk_id].key.hi = 0u;
            }
            e->key = key;
            e->blk_id = blk_id;
            return;
        }
    }
}

static uint32_t radix_lookup(const dory2_kv_pool_t *p, dory2_hash128_t key) {
    uint32_t idx = (uint32_t)key.lo & p->radix_mask;
    for (uint32_t s = 0u; s <= p->radix_mask; ++s) {
        const kv_radix_slot_t *e = &p->radix[(idx + s) & p->radix_mask];
        if (e->blk_id == DORY2_INVALID_BLOCK) return DORY2_INVALID_BLOCK;
        if (dory2_hash128_eq(e->key, key)) return e->blk_id;
    }
    return DORY2_INVALID_BLOCK;
}

/* Removes block b from free list if present (for L1 cached block resurrection on radix hit) */
static bool remove_from_free_list(dory2_kv_pool_t *p, uint32_t target) {
    uint32_t prev = DORY2_INVALID_BLOCK;
    uint32_t cur = p->free_head;
    while (cur != DORY2_INVALID_BLOCK) {
        if (cur == target) {
            if (prev == DORY2_INVALID_BLOCK) p->free_head = p->blks[cur].next_free;
            else p->blks[prev].next_free = p->blks[cur].next_free;
            p->blks[cur].next_free = DORY2_INVALID_BLOCK;
            --p->n_free;
            return true;
        }
        prev = cur;
        cur = p->blks[cur].next_free;
    }
    return false;
}

uint32_t dory2_kv_pool_evict_radix_lru(dory2_kv_pool_t *p, uint32_t need_blocks) {
    if (!p || need_blocks == 0u) return 0u;
    uint32_t evicted = 0u;
    while (evicted < need_blocks) {
        uint32_t victim = DORY2_INVALID_BLOCK;
        uint64_t best_tick = UINT64_MAX;
        for (uint32_t i = 0u; i < p->cfg.n_phys_blocks; ++i) {
            if (p->blks[i].refcount == 0u && p->blks[i].indexed && p->blks[i].lru_tick < best_tick) {
                best_tick = p->blks[i].lru_tick;
                victim = i;
            }
        }
        if (victim == DORY2_INVALID_BLOCK) break;
        radix_remove(p, victim);
        ++evicted;
    }
    return evicted;
}

static uint32_t alloc_phys_block(dory2_kv_pool_t *p) {
    if (p->n_free == 0u || p->free_head == DORY2_INVALID_BLOCK) return DORY2_INVALID_BLOCK;
    /* Prefer unindexed free block first; if all free blocks are cached, evict LRU indexed block */
    uint32_t prev = DORY2_INVALID_BLOCK, cur = p->free_head;
    uint32_t best_unidx = DORY2_INVALID_BLOCK, best_unidx_prev = DORY2_INVALID_BLOCK;
    uint32_t best_lru = cur, best_lru_prev = DORY2_INVALID_BLOCK;
    uint64_t best_tick = p->blks[cur].lru_tick;
    while (cur != DORY2_INVALID_BLOCK) {
        if (!p->blks[cur].indexed) {
            best_unidx = cur;
            best_unidx_prev = prev;
            break;
        }
        if (p->blks[cur].lru_tick < best_tick) {
            best_tick = p->blks[cur].lru_tick;
            best_lru = cur;
            best_lru_prev = prev;
        }
        prev = cur;
        cur = p->blks[cur].next_free;
    }
    uint32_t b = (best_unidx != DORY2_INVALID_BLOCK) ? best_unidx : best_lru;
    uint32_t bp = (best_unidx != DORY2_INVALID_BLOCK) ? best_unidx_prev : best_lru_prev;
    if (bp == DORY2_INVALID_BLOCK) p->free_head = p->blks[b].next_free;
    else p->blks[bp].next_free = p->blks[b].next_free;
    --p->n_free;
    if (p->blks[b].indexed) radix_remove(p, b);
    p->blks[b].refcount = 1u;
    p->blks[b].next_free = DORY2_INVALID_BLOCK;
    p->blks[b].lru_tick = ++p->lru_clock;
    return b;
}

static void free_phys_block_unref(dory2_kv_pool_t *p, uint32_t b) {
    if (b >= p->cfg.n_phys_blocks || p->blks[b].refcount == 0u) return;
    if (--p->blks[b].refcount == 0u) {
        /* Keep indexed blocks cached in radix for cross-request L1 prefix reuse until evicted! */
        p->blks[b].lru_tick = ++p->lru_clock;
        p->blks[b].next_free = p->free_head;
        p->free_head = b;
        ++p->n_free;
    }
}

static void l3_path(const char *dir, dory2_hash128_t key, char *buf, size_t cap) {
    snprintf(buf, cap, "%s/kv_%016llx%016llx.d2kv", dir,
             (unsigned long long)key.hi, (unsigned long long)key.lo);
}

typedef struct l3_hdr { uint32_t magic, raw_len, crc32c, reserved; } l3_hdr_t;

static dory2_status_t l3_write_file_sync(dory2_kv_pool_t *p, dory2_hash128_t key, const void *raw, size_t raw_len) {
    if (!p->cfg.l3_disk_dir || !raw || raw_len == 0u || raw_len > UINT32_MAX) return DORY2_ERR_UNSUPPORTED;
    (void)mkdir(p->cfg.l3_disk_dir, 0755);
    char path[512], tmp_path[528];
    l3_path(p->cfg.l3_disk_dir, key, path, sizeof(path));
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return DORY2_ERR_IO;
#ifdef __APPLE__
    (void)fcntl(fd, F_NOCACHE, 1);
#endif
    l3_hdr_t h = { D2_L3_MAGIC, (uint32_t)raw_len, dory2_crc32c(0u, raw, raw_len), 0u };
    ssize_t w1 = write(fd, &h, sizeof(h));
    size_t done = 0u;
    const uint8_t *rp = (const uint8_t *)raw;
    while (w1 == (ssize_t)sizeof(h) && done < raw_len) {
        ssize_t w = write(fd, rp + done, raw_len - done);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            close(fd);
            unlink(tmp_path);
            return DORY2_ERR_IO;
        }
        done += (size_t)w;
    }
    int crc_ok = (close(fd) == 0 && w1 == (ssize_t)sizeof(h) && done == raw_len);
    if (!crc_ok) { unlink(tmp_path); return DORY2_ERR_IO; }
    if (rename(tmp_path, path) != 0) { unlink(tmp_path); return DORY2_ERR_IO; }

    uint64_t fsz = (uint64_t)sizeof(h) + (uint64_t)raw_len;
    pthread_mutex_lock(&p->l3_mu);
    if (!p->l3) {
        p->l3_cap = 256u;
        p->l3 = (kv_l3_entry_t *)calloc(p->l3_cap, sizeof(*p->l3));
    }
    if (p->l3) {
        bool found = false;
        for (uint32_t i = 0u; i < p->l3_count; ++i) {
            if (dory2_hash128_eq(p->l3[i].key, key)) {
                p->l3_used_bytes = (p->l3_used_bytes >= p->l3[i].file_bytes)
                    ? (p->l3_used_bytes - p->l3[i].file_bytes + fsz) : fsz;
                p->l3[i].file_bytes = fsz;
                p->l3[i].lru_tick = ++p->lru_clock;
                found = true;
                break;
            }
        }
        if (!found) {
            while (p->cfg.l3_disk_budget_bytes > 0u &&
                   p->l3_used_bytes + fsz > p->cfg.l3_disk_budget_bytes &&
                   p->l3_count > 0u) {
                uint32_t victim = 0u;
                for (uint32_t i = 1u; i < p->l3_count; ++i) {
                    if (p->l3[i].lru_tick < p->l3[victim].lru_tick) victim = i;
                }
                char vpath[512];
                l3_path(p->cfg.l3_disk_dir, p->l3[victim].key, vpath, sizeof(vpath));
                unlink(vpath);
                p->l3_used_bytes = (p->l3_used_bytes >= p->l3[victim].file_bytes)
                    ? (p->l3_used_bytes - p->l3[victim].file_bytes) : 0u;
                p->l3[victim] = p->l3[--p->l3_count];
                p->stats.l3_evictions++;
            }
            if (p->l3_count == p->l3_cap) {
                uint32_t ncap = p->l3_cap * 2u;
                kv_l3_entry_t *nl = (kv_l3_entry_t *)realloc(p->l3, (size_t)ncap * sizeof(*nl));
                if (nl) { p->l3 = nl; p->l3_cap = ncap; }
            }
            if (p->l3_count < p->l3_cap) {
                p->l3[p->l3_count].key = key;
                p->l3[p->l3_count].file_bytes = fsz;
                p->l3[p->l3_count].lru_tick = ++p->lru_clock;
                p->l3_count++;
                p->l3_used_bytes += fsz;
            }
        }
        p->stats.l3_used_bytes = p->l3_used_bytes;
        p->stats.l3_entries = p->l3_count;
    }
    pthread_mutex_unlock(&p->l3_mu);
    return DORY2_OK;
}

static void *l3_writer_main(void *arg) {
    dory2_kv_pool_t *p = (dory2_kv_pool_t *)arg;
    for (;;) {
        pthread_mutex_lock(&p->l3_mu);
        while (!p->l3_q_head && !p->l3_stop) {
            pthread_cond_wait(&p->l3_cv, &p->l3_mu);
        }
        if (!p->l3_q_head && p->l3_stop) {
            pthread_mutex_unlock(&p->l3_mu);
            return NULL;
        }
        l3_write_job_t *job = p->l3_q_head;
        p->l3_q_head = job->next;
        if (!p->l3_q_head) p->l3_q_tail = NULL;
        pthread_mutex_unlock(&p->l3_mu);

        (void)l3_write_file_sync(p, job->key, job->data, job->len);
        free(job->data);
        free(job);
    }
}

dory2_status_t dory2_kv_pool_init(dory2_kv_pool_t **out_pool, const dory2_kv_pool_cfg_t *cfg) {
    if (!out_pool || !cfg || cfg->max_slots == 0u || cfg->n_phys_blocks == 0u || cfg->block_tokens == 0u) {
        return DORY2_ERR_INVALID_ARG;
    }
    *out_pool = NULL;
    dory2_kv_pool_t *p = (dory2_kv_pool_t *)calloc(1u, sizeof(*p));
    if (!p) return DORY2_ERR_NOMEM;
    p->cfg = *cfg;
    p->mode_seed = compute_mode_seed(cfg);
    p->max_blocks_per_slot = cfg->n_phys_blocks;
    pthread_mutex_init(&p->l3_mu, NULL);
    pthread_cond_init(&p->l3_cv, NULL);

    p->blks = (kv_blk_meta_t *)calloc(cfg->n_phys_blocks, sizeof(kv_blk_meta_t));
    p->slots = (kv_slot_state_t *)calloc(cfg->max_slots, sizeof(kv_slot_state_t));
    uint32_t rcap = 64u;
    while (rcap < cfg->n_phys_blocks * 4u) rcap <<= 1;
    p->radix = (kv_radix_slot_t *)malloc((size_t)rcap * sizeof(kv_radix_slot_t));
    if (!p->blks || !p->slots || !p->radix) { dory2_kv_pool_destroy(p); return DORY2_ERR_NOMEM; }

    p->radix_mask = rcap - 1u;
    for (uint32_t i = 0u; i < rcap; ++i) p->radix[i].blk_id = DORY2_INVALID_BLOCK;
    for (uint32_t i = 0u; i < cfg->n_phys_blocks; ++i) {
        p->blks[i].next_free = (i + 1u < cfg->n_phys_blocks) ? (i + 1u) : DORY2_INVALID_BLOCK;
    }
    p->free_head = 0u;
    p->n_free = cfg->n_phys_blocks;
    for (uint32_t s = 0u; s < cfg->max_slots; ++s) {
        p->slots[s].blocks = (uint32_t *)malloc((size_t)p->max_blocks_per_slot * sizeof(uint32_t));
        p->slots[s].blk_hashes = (dory2_hash128_t *)malloc((size_t)p->max_blocks_per_slot * sizeof(dory2_hash128_t));
        p->slots[s].pending_toks = (dory2_token_t *)malloc((size_t)cfg->block_tokens * sizeof(dory2_token_t));
        if (!p->slots[s].blocks || !p->slots[s].blk_hashes || !p->slots[s].pending_toks) {
            dory2_kv_pool_destroy(p);
            return DORY2_ERR_NOMEM;
        }
        p->slots[s].tip_hash = base_mode_hash(p->mode_seed);
    }
    if (cfg->l2_ram_budget_bytes > 0u) {
        p->l2_cap = 256u;
        p->l2 = (kv_l2_entry_t *)calloc(p->l2_cap, sizeof(kv_l2_entry_t));
        if (!p->l2) { dory2_kv_pool_destroy(p); return DORY2_ERR_NOMEM; }
    }
    if (cfg->l3_disk_dir && cfg->l3_disk_dir[0] && cfg->l3_async_write) {
        if (pthread_create(&p->l3_th, NULL, l3_writer_main, p) == 0) p->l3_running = true;
    }
    *out_pool = p;
    return DORY2_OK;
}

void dory2_kv_pool_destroy(dory2_kv_pool_t *p) {
    if (!p) return;
    if (p->l3_running) {
        pthread_mutex_lock(&p->l3_mu);
        p->l3_stop = true;
        pthread_cond_broadcast(&p->l3_cv);
        pthread_mutex_unlock(&p->l3_mu);
        pthread_join(p->l3_th, NULL);
        p->l3_running = false;
    }
    while (p->l3_q_head) {
        l3_write_job_t *j = p->l3_q_head;
        p->l3_q_head = j->next;
        free(j->data);
        free(j);
    }
    pthread_cond_destroy(&p->l3_cv);
    pthread_mutex_destroy(&p->l3_mu);
    if (p->slots) {
        for (uint32_t s = 0u; s < p->cfg.max_slots; ++s) {
            free(p->slots[s].blocks);
            free(p->slots[s].blk_hashes);
            free(p->slots[s].pending_toks);
        }
        free(p->slots);
    }
    if (p->l2) {
        for (uint32_t i = 0u; i < p->l2_count; ++i) free(p->l2[i].comp);
        free(p->l2);
    }
    free(p->l3);
    free(p->radix);
    free(p->blks);
    free(p);
}

void dory2_kv_pool_release_slot(dory2_kv_pool_t *p, dory2_slot_id_t slot) {
    if (!p || slot >= p->cfg.max_slots) return;
    kv_slot_state_t *st = &p->slots[slot];
    for (uint32_t i = 0u; i < st->n_blocks; ++i) free_phys_block_unref(p, st->blocks[i]);
    st->n_blocks = 0u;
    st->n_hashed_blocks = 0u;
    st->pending_count = 0u;
    st->len = 0;
    st->tip_hash = base_mode_hash(p->mode_seed ^ st->ns_hash);
}

void dory2_kv_pool_set_slot_namespace(dory2_kv_pool_t *p, dory2_slot_id_t slot, uint64_t ns_hash) {
    if (!p || slot >= p->cfg.max_slots) return;
    kv_slot_state_t *st = &p->slots[slot];
    st->ns_hash = ns_hash;
    if (st->n_hashed_blocks == 0u) {
        st->tip_hash = base_mode_hash(p->mode_seed ^ ns_hash);
    }
}

dory2_status_t dory2_kv_pool_match_prefix(
    dory2_kv_pool_t *p, dory2_slot_id_t slot,
    const dory2_token_t *toks, size_t n_toks, dory2_kv_match_t *out_match)
{
    if (!p || slot >= p->cfg.max_slots || !out_match) return DORY2_ERR_INVALID_ARG;
    memset(out_match, 0, sizeof(*out_match));
    dory2_kv_pool_release_slot(p, slot);
    if (!toks || n_toks < p->cfg.block_tokens) return DORY2_OK;
    kv_slot_state_t *st = &p->slots[slot];
    uint32_t bt = p->cfg.block_tokens;
    size_t full_blks = n_toks / bt;
    dory2_hash128_t h = st->tip_hash;
    for (size_t bi = 0u; bi < full_blks; ++bi) {
        h = dory2_hash128_chain(h, toks + bi * bt, (size_t)bt * sizeof(dory2_token_t));
        uint32_t phys = radix_lookup(p, h);
        if (phys == DORY2_INVALID_BLOCK) break;
        if (p->blks[phys].refcount == 0u) {
            (void)remove_from_free_list(p, phys);
        }
        ++p->blks[phys].refcount;
        p->blks[phys].lru_tick = ++p->lru_clock;
        st->blk_hashes[st->n_blocks] = h;
        st->blocks[st->n_blocks++] = phys;
        st->n_hashed_blocks = st->n_blocks;
        st->len += (dory2_pos_t)bt;
        st->tip_hash = h;
        p->stats.l1_block_hits++;
    }
    out_match->n_blocks = st->n_blocks;
    out_match->matched_tokens = (uint32_t)st->len;
    out_match->pos_resume = st->len;
    return DORY2_OK;
}

dory2_status_t dory2_kv_pool_alloc_range(dory2_kv_pool_t *p, dory2_slot_id_t slot, dory2_pos_t pos_start, uint32_t n_new_toks) {
    if (!p || slot >= p->cfg.max_slots || pos_start < 0) return DORY2_ERR_INVALID_ARG;
    if (n_new_toks == 0u) return DORY2_OK;
    kv_slot_state_t *st = &p->slots[slot];
    uint32_t bt = p->cfg.block_tokens;
    uint32_t need_blks = ((uint32_t)pos_start + n_new_toks + bt - 1u) / bt;
    if (need_blks > p->max_blocks_per_slot) return DORY2_ERR_CAPACITY;
    uint32_t orig_blocks = st->n_blocks;
    while (st->n_blocks < need_blks) {
        uint32_t nb = alloc_phys_block(p);
        if (nb == DORY2_INVALID_BLOCK) {
            while (st->n_blocks > orig_blocks) {
                free_phys_block_unref(p, st->blocks[--st->n_blocks]);
            }
            return DORY2_ERR_CAPACITY;
        }
        st->blocks[st->n_blocks++] = nb;
    }
    return DORY2_OK;
}

dory2_status_t dory2_kv_pool_cow_ensure_unique(
    dory2_kv_pool_t *p, dory2_slot_id_t slot, dory2_pos_t pos_start, uint32_t n_toks,
    uint32_t *out_src_blk, uint32_t *out_dst_blk)
{
    if (out_src_blk) *out_src_blk = DORY2_INVALID_BLOCK;
    if (out_dst_blk) *out_dst_blk = DORY2_INVALID_BLOCK;
    if (!p || slot >= p->cfg.max_slots || pos_start < 0) return DORY2_ERR_INVALID_ARG;
    if (n_toks == 0u) return DORY2_OK;
    kv_slot_state_t *st = &p->slots[slot];
    uint32_t bt = p->cfg.block_tokens;
    uint32_t b0 = (uint32_t)pos_start / bt;
    uint32_t b1 = ((uint32_t)pos_start + n_toks - 1u) / bt;
    if (b1 >= st->n_blocks) return DORY2_ERR_INVALID_ARG;
    for (uint32_t bi = b0; bi <= b1; ++bi) {
        uint32_t old_b = st->blocks[bi];
        if (p->blks[old_b].refcount > 1u) {
            uint32_t new_b = alloc_phys_block(p);
            if (new_b == DORY2_INVALID_BLOCK) return DORY2_ERR_CAPACITY;
            --p->blks[old_b].refcount;
            st->blocks[bi] = new_b;
            if (bi < st->n_hashed_blocks) {
                st->n_hashed_blocks = bi;
                st->tip_hash = (bi == 0u) ? base_mode_hash(p->mode_seed ^ st->ns_hash) : st->blk_hashes[bi - 1u];
                st->pending_count = 0u;
            }
            p->stats.cow_splits++;
            if (out_src_blk && *out_src_blk == DORY2_INVALID_BLOCK) *out_src_blk = old_b;
            if (out_dst_blk && *out_dst_blk == DORY2_INVALID_BLOCK) *out_dst_blk = new_b;
        }
    }
    return DORY2_OK;
}

dory2_status_t dory2_kv_pool_commit_tokens(
    dory2_kv_pool_t *p, dory2_slot_id_t slot,
    const dory2_token_t *toks, dory2_pos_t pos_start, uint32_t n_toks)
{
    if (!p || slot >= p->cfg.max_slots || pos_start < 0) return DORY2_ERR_INVALID_ARG;
    if (n_toks == 0u) return DORY2_OK;
    if (!toks) return DORY2_ERR_INVALID_ARG;
    kv_slot_state_t *st = &p->slots[slot];
    uint32_t bt = p->cfg.block_tokens;
    uint32_t new_len = (uint32_t)pos_start + n_toks;
    if (((new_len + bt - 1u) / bt) > st->n_blocks) return DORY2_ERR_INVALID_ARG;

    /* Index every completed block cleanly, including 1-token-at-a-time decode commits! */
    uint32_t cur_pos = (uint32_t)pos_start;
    uint32_t idx = 0u;
    while (idx < n_toks) {
        uint32_t bi = cur_pos / bt;
        uint32_t boff = cur_pos % bt;
        if (boff == 0u && bi == st->n_hashed_blocks && (n_toks - idx) >= bt) {
            dory2_hash128_t h = dory2_hash128_chain(st->tip_hash, toks + idx, (size_t)bt * sizeof(dory2_token_t));
            uint32_t phys = st->blocks[bi];
            if (!p->blks[phys].indexed && p->blks[phys].refcount == 1u) {
                p->blks[phys].key = h;
                p->blks[phys].indexed = true;
                p->blks[phys].lru_tick = ++p->lru_clock;
                radix_insert(p, h, phys);
            }
            st->blk_hashes[bi] = h;
            st->tip_hash = h;
            st->n_hashed_blocks = bi + 1u;
            st->pending_count = 0u;
            cur_pos += bt;
            idx += bt;
        } else if (bi == st->n_hashed_blocks) {
            uint32_t take = bt - boff;
            if (take > n_toks - idx) take = n_toks - idx;
            memcpy(st->pending_toks + boff, toks + idx, (size_t)take * sizeof(dory2_token_t));
            if (boff + take > st->pending_count) st->pending_count = boff + take;
            if (boff + take == bt) {
                dory2_hash128_t h = dory2_hash128_chain(st->tip_hash, st->pending_toks, (size_t)bt * sizeof(dory2_token_t));
                uint32_t phys = st->blocks[bi];
                if (!p->blks[phys].indexed && p->blks[phys].refcount == 1u) {
                    p->blks[phys].key = h;
                    p->blks[phys].indexed = true;
                    p->blks[phys].lru_tick = ++p->lru_clock;
                    radix_insert(p, h, phys);
                }
                st->blk_hashes[bi] = h;
                st->tip_hash = h;
                st->n_hashed_blocks = bi + 1u;
                st->pending_count = 0u;
            }
            cur_pos += take;
            idx += take;
        } else {
            break;
        }
    }
    if ((dory2_pos_t)new_len > st->len) st->len = (dory2_pos_t)new_len;
    return DORY2_OK;
}

void dory2_kv_pool_truncate(dory2_kv_pool_t *p, dory2_slot_id_t slot, dory2_pos_t new_len) {
    if (!p || slot >= p->cfg.max_slots || new_len < 0) return;
    kv_slot_state_t *st = &p->slots[slot];
    if (new_len >= st->len) return;
    uint32_t bt = p->cfg.block_tokens;
    uint32_t keep_blks = ((uint32_t)new_len + bt - 1u) / bt;
    uint32_t full_blks = (uint32_t)new_len / bt;
    while (st->n_blocks > keep_blks) free_phys_block_unref(p, st->blocks[--st->n_blocks]);
    if (st->n_hashed_blocks > full_blks) st->n_hashed_blocks = full_blks;
    /* Recompute tip_hash strictly from last surviving full block (fixes stale hash after rollback!) */
    st->tip_hash = (st->n_hashed_blocks == 0u)
        ? base_mode_hash(p->mode_seed ^ st->ns_hash)
        : st->blk_hashes[st->n_hashed_blocks - 1u];
    uint32_t tail = (uint32_t)new_len % bt;
    if (tail < st->pending_count) st->pending_count = tail;
    if (tail == 0u) st->pending_count = 0u;
    st->len = new_len;
}

dory2_status_t dory2_kv_pool_cow_fork(dory2_kv_pool_t *p, dory2_slot_id_t src, dory2_slot_id_t dst) {
    if (!p || src >= p->cfg.max_slots || dst >= p->cfg.max_slots || src == dst) return DORY2_ERR_INVALID_ARG;
    dory2_kv_pool_release_slot(p, dst);
    kv_slot_state_t *ss = &p->slots[src], *ds = &p->slots[dst];
    for (uint32_t i = 0u; i < ss->n_blocks; ++i) {
        ++p->blks[ss->blocks[i]].refcount;
        ds->blocks[i] = ss->blocks[i];
        ds->blk_hashes[i] = ss->blk_hashes[i];
    }
    ds->n_blocks = ss->n_blocks;
    ds->n_hashed_blocks = ss->n_hashed_blocks;
    ds->pending_count = ss->pending_count;
    if (ss->pending_count > 0u) {
        memcpy(ds->pending_toks, ss->pending_toks, (size_t)ss->pending_count * sizeof(dory2_token_t));
    }
    ds->len = ss->len;
    ds->ns_hash = ss->ns_hash;
    ds->tip_hash = ss->tip_hash;
    return DORY2_OK;
}

uint32_t dory2_kv_pool_free_blocks(const dory2_kv_pool_t *p) { return p ? p->n_free : 0u; }
dory2_pos_t dory2_kv_pool_slot_len(const dory2_kv_pool_t *p, dory2_slot_id_t slot) {
    return (p && slot < p->cfg.max_slots) ? p->slots[slot].len : 0;
}
const uint32_t *dory2_kv_pool_slot_blocks(const dory2_kv_pool_t *p, dory2_slot_id_t slot, uint32_t *out_n) {
    if (!p || slot >= p->cfg.max_slots) { if (out_n) *out_n = 0u; return NULL; }
    if (out_n) *out_n = p->slots[slot].n_blocks;
    return p->slots[slot].blocks;
}
uint32_t dory2_kv_pool_max_blocks_per_slot(const dory2_kv_pool_t *p) { return p ? p->max_blocks_per_slot : 0u; }
uint32_t dory2_kv_pool_block_refcount(const dory2_kv_pool_t *p, dory2_block_id_t blk) {
    return (p && blk < p->cfg.n_phys_blocks) ? p->blks[blk].refcount : 0u;
}

void dory2_kv_pool_get_stats(const dory2_kv_pool_t *p, dory2_kv_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!p) return;
    *out = p->stats;
    out->l2_used_bytes = p->l2_used_bytes;
    out->l2_entries = p->l2_count;
    out->free_blocks = p->n_free;
}

void dory2_kv_pool_reset_stats(dory2_kv_pool_t *p) {
    if (!p) return;
    uint64_t l2b = p->l2_used_bytes, l3b = p->l3_used_bytes;
    uint32_t l2e = p->l2_count, l3e = p->l3_count;
    memset(&p->stats, 0, sizeof(p->stats));
    p->stats.l2_used_bytes = l2b;
    p->stats.l3_used_bytes = l3b;
    p->stats.l2_entries = l2e;
    p->stats.l3_entries = l3e;
}

uint64_t dory2_kv_pool_pressure_trim(dory2_kv_pool_t *p, uint64_t target_free_bytes) {
    if (!p || !p->l2) return 0u;
    uint64_t freed = 0u;
    while (freed < target_free_bytes && p->l2_count > 0u) {
        uint32_t victim = 0u;
        for (uint32_t i = 1u; i < p->l2_count; ++i) {
            if (p->l2[i].lru_tick < p->l2[victim].lru_tick) victim = i;
        }
        uint64_t cb = p->l2[victim].comp_len;
        p->l2_used_bytes = (p->l2_used_bytes >= cb) ? (p->l2_used_bytes - cb) : 0u;
        free(p->l2[victim].comp);
        p->l2[victim] = p->l2[--p->l2_count];
        freed += cb;
        p->stats.l2_evictions++;
    }
    p->stats.l2_used_bytes = p->l2_used_bytes;
    p->stats.l2_entries = p->l2_count;
    return freed;
}

dory2_status_t dory2_kv_l2_put(dory2_kv_pool_t *p, dory2_hash128_t key, const void *raw, size_t raw_len) {
    if (!p || !p->l2 || !raw || raw_len == 0u) return DORY2_ERR_UNSUPPORTED;
    size_t bound = dory2_lz4_compress_bound(raw_len);
    if (bound == 0u || bound > p->cfg.l2_ram_budget_bytes) return DORY2_ERR_BUDGET;
    uint8_t *comp = (uint8_t *)malloc(bound);
    if (!comp) return DORY2_ERR_NOMEM;
    size_t clen = dory2_lz4_compress(raw, raw_len, comp, bound);
    if (clen == 0u) { free(comp); return DORY2_ERR_INTERNAL; }
    for (uint32_t i = 0u; i < p->l2_count; ++i) {
        if (dory2_hash128_eq(p->l2[i].key, key)) {
            p->l2_used_bytes = (p->l2_used_bytes >= p->l2[i].comp_len) ? (p->l2_used_bytes - p->l2[i].comp_len) : 0u;
            free(p->l2[i].comp);
            p->l2[i].comp = comp; p->l2[i].comp_len = clen; p->l2[i].raw_len = raw_len; p->l2[i].lru_tick = ++p->lru_clock;
            p->l2_used_bytes += clen;
            p->stats.l2_used_bytes = p->l2_used_bytes;
            return DORY2_OK;
        }
    }
    while (p->l2_used_bytes + clen > p->cfg.l2_ram_budget_bytes && p->l2_count > 0u) {
        uint32_t victim = 0u;
        for (uint32_t i = 1u; i < p->l2_count; ++i) {
            if (p->l2[i].lru_tick < p->l2[victim].lru_tick) victim = i;
        }
        p->l2_used_bytes -= p->l2[victim].comp_len;
        free(p->l2[victim].comp);
        p->l2[victim] = p->l2[--p->l2_count];
        p->stats.l2_evictions++;
    }
    if (p->l2_count == p->l2_cap) {
        uint32_t ncap = p->l2_cap * 2u;
        kv_l2_entry_t *nl = (kv_l2_entry_t *)realloc(p->l2, (size_t)ncap * sizeof(kv_l2_entry_t));
        if (!nl) { free(comp); return DORY2_ERR_NOMEM; }
        p->l2 = nl;
        p->l2_cap = ncap;
    }
    kv_l2_entry_t *e = &p->l2[p->l2_count++];
    e->key = key; e->comp = comp; e->comp_len = clen; e->raw_len = raw_len; e->lru_tick = ++p->lru_clock;
    p->l2_used_bytes += clen;
    p->stats.l2_used_bytes = p->l2_used_bytes;
    p->stats.l2_entries = p->l2_count;
    return DORY2_OK;
}

dory2_status_t dory2_kv_l2_get(dory2_kv_pool_t *p, dory2_hash128_t key, void *out_raw, size_t cap, size_t *out_len) {
    if (!p || !p->l2 || !out_raw) return DORY2_ERR_NOT_FOUND;
    for (uint32_t i = 0u; i < p->l2_count; ++i) {
        if (dory2_hash128_eq(p->l2[i].key, key)) {
            if (p->l2[i].raw_len > cap) return DORY2_ERR_CAPACITY;
            size_t got = dory2_lz4_decompress(p->l2[i].comp, p->l2[i].comp_len, out_raw, cap);
            if (got != p->l2[i].raw_len) return DORY2_ERR_CHECKSUM;
            p->l2[i].lru_tick = ++p->lru_clock;
            p->stats.l2_block_promotions++;
            if (out_len) *out_len = got;
            return DORY2_OK;
        }
    }
    return DORY2_ERR_NOT_FOUND;
}

dory2_status_t dory2_kv_l3_put(dory2_kv_pool_t *p, dory2_hash128_t key, const void *raw, size_t raw_len) {
    if (!p) return DORY2_ERR_INVALID_ARG;
    return l3_write_file_sync(p, key, raw, raw_len);
}

dory2_status_t dory2_kv_l3_put_async(dory2_kv_pool_t *p, dory2_hash128_t key, const void *raw, size_t raw_len) {
    if (!p || !p->cfg.l3_disk_dir || !raw || raw_len == 0u) return DORY2_ERR_UNSUPPORTED;
    if (!p->l3_running) return l3_write_file_sync(p, key, raw, raw_len);
    uint8_t *cp = (uint8_t *)malloc(raw_len);
    l3_write_job_t *job = (l3_write_job_t *)calloc(1u, sizeof(*job));
    if (!cp || !job) { free(cp); free(job); return DORY2_ERR_NOMEM; }
    memcpy(cp, raw, raw_len);
    job->key = key; job->data = cp; job->len = raw_len;
    pthread_mutex_lock(&p->l3_mu);
    if (p->l3_q_tail) p->l3_q_tail->next = job;
    else p->l3_q_head = job;
    p->l3_q_tail = job;
    pthread_cond_signal(&p->l3_cv);
    pthread_mutex_unlock(&p->l3_mu);
    return DORY2_OK;
}

void dory2_kv_l3_flush(dory2_kv_pool_t *p) {
    if (!p || !p->l3_running) return;
    for (;;) {
        pthread_mutex_lock(&p->l3_mu);
        bool empty = (p->l3_q_head == NULL);
        pthread_mutex_unlock(&p->l3_mu);
        if (empty) break;
        usleep(500);
    }
}

dory2_status_t dory2_kv_l3_get(dory2_kv_pool_t *p, dory2_hash128_t key, void *out_raw, size_t cap, size_t *out_len) {
    if (!p || !p->cfg.l3_disk_dir || !out_raw) return DORY2_ERR_NOT_FOUND;
    char path[512];
    l3_path(p->cfg.l3_disk_dir, key, path, sizeof(path));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return DORY2_ERR_NOT_FOUND;
#ifdef __APPLE__
    (void)fcntl(fd, F_NOCACHE, 1);
#endif
    l3_hdr_t h;
    if (read(fd, &h, sizeof(h)) != (ssize_t)sizeof(h) || h.magic != D2_L3_MAGIC) {
        close(fd);
        unlink(path);
        p->stats.l3_crc_failures++;
        return DORY2_ERR_FORMAT;
    }
    if ((size_t)h.raw_len > cap) { close(fd); return DORY2_ERR_CAPACITY; }
    uint8_t *op = (uint8_t *)out_raw;
    size_t done = 0u;
    while (done < h.raw_len) {
        ssize_t r = read(fd, op + done, h.raw_len - done);
        if (r <= 0) { if (r < 0 && errno == EINTR) continue; close(fd); return DORY2_ERR_IO; }
        done += (size_t)r;
    }
    close(fd);
    if (dory2_crc32c(0u, out_raw, h.raw_len) != h.crc32c) {
        unlink(path);
        p->stats.l3_crc_failures++;
        return DORY2_ERR_CHECKSUM;
    }
    p->stats.l3_block_promotions++;
    if (out_len) *out_len = (size_t)h.raw_len;
    return DORY2_OK;
}
