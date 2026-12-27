#define _DARWIN_C_SOURCE 1

#include "dory2_safetensors.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static uint64_t read_u64_le(const uint8_t *p) {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) v |= ((uint64_t)p[i]) << (i * 8);
    return v;
}

static dory2_dtype_t parse_st_dtype(const char *s) {
    if (strcmp(s, "BF16") == 0)    return DORY2_TYPE_BF16;
    if (strcmp(s, "F16") == 0)     return DORY2_TYPE_F16;
    if (strcmp(s, "F32") == 0)     return DORY2_TYPE_F32;
    if (strcmp(s, "F8_E4M3") == 0) return DORY2_TYPE_F8_E4M3;
    if (strcmp(s, "I8") == 0)      return DORY2_TYPE_I8;
    if (strcmp(s, "U8") == 0)      return DORY2_TYPE_I8;
    if (strcmp(s, "I16") == 0)     return DORY2_TYPE_I16;
    if (strcmp(s, "I32") == 0)     return DORY2_TYPE_I32;
    if (strcmp(s, "I64") == 0)     return DORY2_TYPE_I64;
    if (strcmp(s, "F64") == 0)     return DORY2_TYPE_F64;
    return DORY2_TYPE_COUNT;
}

static uint64_t st_fnv1a(const char *s) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (; *s; ++s) { h ^= (uint8_t)*s; h *= UINT64_C(1099511628211); }
    return h ? h : 1u;
}

static void st_build_index(dory2_st_file_t *st) {
    if (!st || st->n_tensors == 0u) return;
    free(st->name_map);
    uint32_t cap = 64u;
    while (cap < st->n_tensors * 2u) cap <<= 1;
    st->name_map = (dory2_st_name_slot_t *)malloc((size_t)cap * sizeof(*st->name_map));
    if (!st->name_map) { st->name_map_mask = 0u; return; }
    st->name_map_mask = cap - 1u;
    for (uint32_t i = 0u; i < cap; ++i) { st->name_map[i].hash = 0u; st->name_map[i].idx = -1; }
    for (size_t i = 0u; i < st->n_tensors; ++i) {
        uint64_t h = st_fnv1a(st->tensors[i].name);
        uint32_t idx = (uint32_t)h & st->name_map_mask;
        while (st->name_map[idx].idx >= 0) idx = (idx + 1u) & st->name_map_mask;
        st->name_map[idx].hash = h;
        st->name_map[idx].idx = (int32_t)i;
    }
}

static dory2_status_t push_tensor(dory2_st_file_t *st, const dory2_st_tensor_t *t) {
    if (st->n_tensors == st->cap_tensors) {
        size_t nc = st->cap_tensors ? st->cap_tensors * 2u : 512u;
        dory2_st_tensor_t *nt = (dory2_st_tensor_t *)realloc(st->tensors, nc * sizeof(*nt));
        if (!nt) return DORY2_ERR_NOMEM;
        st->tensors = nt;
        st->cap_tensors = nc;
    }
    st->tensors[st->n_tensors++] = *t;
    return DORY2_OK;
}

static dory2_status_t add_shard(dory2_st_file_t *st, const char *path) {
    if (st->n_shards >= DORY2_ST_MAX_SHARDS) return DORY2_ERR_CAPACITY;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return DORY2_ERR_IO;
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 16) { close(fd); return DORY2_ERR_IO; }
    size_t fsz = (size_t)sb.st_size;
    uint8_t *base = (uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) { close(fd); return DORY2_ERR_NOMEM; }

    uint64_t hlen = read_u64_le(base);
    if (hlen == 0u || hlen > (uint64_t)(fsz - 8u) || hlen > (128ULL * 1024ULL * 1024ULL)) {
        munmap(base, fsz); close(fd); return DORY2_ERR_FORMAT;
    }
    uint32_t sidx = st->n_shards;
    st->shards[sidx].fd = fd;
    st->shards[sidx].base = base;
    st->shards[sidx].file_size = fsz;
    st->shards[sidx].data_start = 8u + hlen;
    strncpy(st->shards[sidx].path, path, sizeof(st->shards[sidx].path) - 1u);
    st->n_shards++;

    const char *p = (const char *)(base + 8u);
    const char *end = p + hlen;
    p = dory2_json_skip_ws(p, end);
    if (p >= end || *p != '{') return DORY2_ERR_FORMAT;
    p++;

    while (p < end) {
        p = dory2_json_skip_ws(p, end);
        if (p < end && *p == '}') break;
        char name[128];
        if (!dory2_json_parse_string(&p, end, name, sizeof(name), NULL)) return DORY2_ERR_FORMAT;
        p = dory2_json_skip_ws(p, end);
        if (p >= end || *p != ':') return DORY2_ERR_FORMAT;
        p++;
        p = dory2_json_skip_ws(p, end);
        if (strcmp(name, "__metadata__") == 0) {
            if (!dory2_json_skip_value(&p, end)) return DORY2_ERR_FORMAT;
        } else {
            if (p >= end || *p != '{') return DORY2_ERR_FORMAT;
            p++;
            dory2_st_tensor_t t;
            memset(&t, 0, sizeof(t));
            strncpy(t.name, name, sizeof(t.name) - 1u);
            t.shard_idx = sidx;
            t.dtype = DORY2_TYPE_COUNT;
            uint64_t off0 = 0u, off1 = 0u;
            while (p < end) {
                p = dory2_json_skip_ws(p, end);
                if (p < end && *p == '}') { p++; break; }
                char fk[64];
                if (!dory2_json_parse_string(&p, end, fk, sizeof(fk), NULL)) return DORY2_ERR_FORMAT;
                p = dory2_json_skip_ws(p, end);
                if (p >= end || *p != ':') return DORY2_ERR_FORMAT;
                p++;
                p = dory2_json_skip_ws(p, end);
                if (strcmp(fk, "dtype") == 0) {
                    char ds[32];
                    if (!dory2_json_parse_string(&p, end, ds, sizeof(ds), NULL)) return DORY2_ERR_FORMAT;
                    t.dtype = parse_st_dtype(ds);
                } else if (strcmp(fk, "shape") == 0) {
                    if (p >= end || *p != '[') return DORY2_ERR_FORMAT;
                    p++;
                    while (p < end) {
                        p = dory2_json_skip_ws(p, end);
                        if (p < end && *p == ']') { p++; break; }
                        int64_t dval = 0;
                        if (!dory2_json_parse_i64(&p, end, &dval)) return DORY2_ERR_FORMAT;
                        if (t.n_dims < 4u && dval >= 0) t.shape[t.n_dims++] = (uint64_t)dval;
                        p = dory2_json_skip_ws(p, end);
                        if (p < end && *p == ',') p++;
                    }
                } else if (strcmp(fk, "data_offsets") == 0) {
                    if (p >= end || *p != '[') return DORY2_ERR_FORMAT;
                    p++;
                    int64_t a = 0, b = 0;
                    p = dory2_json_skip_ws(p, end);
                    if (!dory2_json_parse_i64(&p, end, &a)) return DORY2_ERR_FORMAT;
                    p = dory2_json_skip_ws(p, end);
                    if (p < end && *p == ',') p++;
                    p = dory2_json_skip_ws(p, end);
                    if (!dory2_json_parse_i64(&p, end, &b)) return DORY2_ERR_FORMAT;
                    p = dory2_json_skip_ws(p, end);
                    if (p < end && *p == ']') p++;
                    if (a < 0 || b < a) return DORY2_ERR_FORMAT;
                    off0 = (uint64_t)a;
                    off1 = (uint64_t)b;
                } else {
                    if (!dory2_json_skip_value(&p, end)) return DORY2_ERR_FORMAT;
                }
                p = dory2_json_skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
            t.file_offset = st->shards[sidx].data_start + off0;
            t.n_bytes = off1 - off0;
            if (t.file_offset > (uint64_t)fsz || t.n_bytes > (uint64_t)fsz - t.file_offset) {
                return DORY2_ERR_FORMAT;
            }
            dory2_status_t rc = push_tensor(st, &t);
            if (rc != DORY2_OK) return rc;
        }
        p = dory2_json_skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    return DORY2_OK;
}

static char *read_small(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz <= 0 || sz > 16 * 1024 * 1024) { fclose(fp); return NULL; }
    fseek(fp, 0, SEEK_SET);
    char *b = (char *)malloc((size_t)sz + 1u);
    if (!b) { fclose(fp); return NULL; }
    size_t nr = fread(b, 1u, (size_t)sz, fp);
    fclose(fp);
    b[nr] = '\0';
    if (out_len) *out_len = nr;
    return b;
}

dory2_status_t dory2_st_open(dory2_st_file_t **out_st, const char *path_or_dir) {
    if (!out_st || !path_or_dir) return DORY2_ERR_INVALID_ARG;
    *out_st = NULL;
    struct stat sb;
    if (stat(path_or_dir, &sb) != 0) return DORY2_ERR_IO;

    dory2_st_file_t *st = (dory2_st_file_t *)calloc(1u, sizeof(*st));
    if (!st) return DORY2_ERR_NOMEM;
    for (uint32_t i = 0u; i < DORY2_ST_MAX_SHARDS; ++i) st->shards[i].fd = -1;

    if (S_ISREG(sb.st_mode)) {
        dory2_status_t rc = add_shard(st, path_or_dir);
        if (rc != DORY2_OK) { dory2_st_close(st); return rc; }
        st_build_index(st);
        *out_st = st;
        return DORY2_OK;
    }

    char idx_path[1024];
    snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", path_or_dir);
    size_t ilen = 0u;
    char *ibuf = read_small(idx_path, &ilen);
    if (!ibuf) {
        char single[1024];
        snprintf(single, sizeof(single), "%s/model.safetensors", path_or_dir);
        dory2_status_t rc = add_shard(st, single);
        if (rc != DORY2_OK) { dory2_st_close(st); return rc; }
        st_build_index(st);
        *out_st = st;
        return DORY2_OK;
    }

    /* Collect unique shard filenames from weight_map */
    char shard_names[DORY2_ST_MAX_SHARDS][256];
    uint32_t n_sn = 0u;
    const char *wm = strstr(ibuf, "\"weight_map\"");
    if (wm) {
        const char *p = strchr(wm, '{');
        const char *end = ibuf + ilen;
        if (p) {
            p++;
            while (p < end) {
                p = dory2_json_skip_ws(p, end);
                if (p < end && *p == '}') break;
                char k[128], fn[256];
                if (!dory2_json_parse_string(&p, end, k, sizeof(k), NULL)) break;
                p = dory2_json_skip_ws(p, end);
                if (p >= end || *p != ':') break;
                p++;
                p = dory2_json_skip_ws(p, end);
                if (!dory2_json_parse_string(&p, end, fn, sizeof(fn), NULL)) break;
                bool seen = false;
                for (uint32_t i = 0u; i < n_sn; ++i) if (strcmp(shard_names[i], fn) == 0) seen = true;
                if (!seen && n_sn < DORY2_ST_MAX_SHARDS) {
                    strncpy(shard_names[n_sn], fn, sizeof(shard_names[0]) - 1u);
                    shard_names[n_sn][sizeof(shard_names[0]) - 1u] = '\0';
                    n_sn++;
                }
                p = dory2_json_skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
        }
    }
    free(ibuf);
    if (n_sn == 0u) { dory2_st_close(st); return DORY2_ERR_FORMAT; }

    for (uint32_t i = 0u; i < n_sn; ++i) {
        char sp[1024];
        snprintf(sp, sizeof(sp), "%s/%s", path_or_dir, shard_names[i]);
        dory2_status_t rc = add_shard(st, sp);
        if (rc != DORY2_OK) { dory2_st_close(st); return rc; }
    }
    st_build_index(st);
    *out_st = st;
    return DORY2_OK;
}

void dory2_st_close(dory2_st_file_t *st) {
    if (!st) return;
    for (uint32_t i = 0u; i < st->n_shards; ++i) {
        if (st->shards[i].base && st->shards[i].file_size > 0u) {
            munmap(st->shards[i].base, st->shards[i].file_size);
        }
        if (st->shards[i].fd >= 0) close(st->shards[i].fd);
    }
    free(st->name_map);
    free(st->tensors);
    free(st);
}

const dory2_st_tensor_t *dory2_st_find(const dory2_st_file_t *st, const char *name) {
    if (!st || !name) return NULL;
    if (st->name_map && st->name_map_mask > 0u) {
        uint64_t h = st_fnv1a(name);
        uint32_t idx = (uint32_t)h & st->name_map_mask;
        for (;;) {
            int32_t ti = st->name_map[idx].idx;
            if (ti < 0) return NULL;
            if (st->name_map[idx].hash == h && strcmp(st->tensors[ti].name, name) == 0) {
                return &st->tensors[ti];
            }
            idx = (idx + 1u) & st->name_map_mask;
        }
    }
    for (size_t i = 0u; i < st->n_tensors; ++i) {
        if (strcmp(st->tensors[i].name, name) == 0) return &st->tensors[i];
    }
    return NULL;
}

const void *dory2_st_data(const dory2_st_file_t *st, const dory2_st_tensor_t *t) {
    if (!st || !t || t->shard_idx >= st->n_shards) return NULL;
    return st->shards[t->shard_idx].base + t->file_offset;
}
