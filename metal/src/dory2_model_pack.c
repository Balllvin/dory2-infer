#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#else
#define _GNU_SOURCE 1
#endif

#include "dory2_model_pack.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ==========================================================================
 * 1) Custom aligned .d2pk v1 format (mmap reader + writer + CRC32C check)
 * ========================================================================== */

static bool check_header_valid(const dory2_pack_header_t *h, size_t file_size) {
    if (memcmp(h->magic, D2PK_MAGIC, 4u) != 0) return false;
    if (h->version != D2PK_VERSION) return false;
    if (h->total_file_size > (uint64_t)file_size || h->total_file_size < sizeof(*h)) return false;
    if (h->tensor_table_offset < sizeof(*h) || h->tensor_table_offset > h->total_file_size) return false;
    if ((uint64_t)h->n_tensors > (h->total_file_size - h->tensor_table_offset) / sizeof(dory2_pack_tensor_entry_t)) return false;
    uint64_t tbl_end = h->tensor_table_offset + (uint64_t)h->n_tensors * sizeof(dory2_pack_tensor_entry_t);
    if (h->meta_size > 0u) {
        if (h->meta_offset < tbl_end || h->meta_offset > h->total_file_size || h->meta_size > h->total_file_size - h->meta_offset) return false;
    }
    if ((h->data_offset % DORY2_ALIGNMENT_BYTES) != 0u) return false;
    if (h->data_offset > h->total_file_size) return false;
    dory2_pack_header_t tmp = *h;
    uint32_t expected = tmp.header_crc32c;
    tmp.header_crc32c = 0u;
    if (dory2_crc32c(0u, &tmp, sizeof(tmp)) != expected) return false;
    return true;
}

dory2_status_t dory2_pack_open(dory2_pack_file_t **out_pf, const char *path) {
    if (!out_pf || !path) return DORY2_ERR_INVALID_ARG;
    *out_pf = NULL;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return DORY2_ERR_IO;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(dory2_pack_header_t)) {
        close(fd); return DORY2_ERR_FORMAT;
    }
    size_t fsz = (size_t)st.st_size;
    void *base = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); return DORY2_ERR_IO; }

    dory2_pack_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (!check_header_valid(&hdr, fsz)) {
        munmap(base, fsz); close(fd); return DORY2_ERR_FORMAT;
    }
    const dory2_pack_tensor_entry_t *ents = (const dory2_pack_tensor_entry_t *)((const uint8_t *)base + hdr.tensor_table_offset);
    for (uint32_t i = 0u; i < hdr.n_tensors; ++i) {
        if ((ents[i].data_offset % DORY2_ALIGNMENT_BYTES) != 0u ||
            ents[i].data_offset < hdr.data_offset ||
            ents[i].data_offset > hdr.total_file_size ||
            ents[i].n_bytes > hdr.total_file_size - ents[i].data_offset ||
            ents[i].n_dims == 0u || ents[i].n_dims > 4u) {
            munmap(base, fsz); close(fd); return DORY2_ERR_FORMAT;
        }
    }
    dory2_pack_file_t *pf = (dory2_pack_file_t *)calloc(1u, sizeof(*pf));
    if (!pf) { munmap(base, fsz); close(fd); return DORY2_ERR_NOMEM; }
    pf->base = (const uint8_t *)base;
    pf->file_size = fsz;
    pf->fd = fd;
    pf->header = hdr;
    pf->tensors = ents;
    *out_pf = pf;
    return DORY2_OK;
}

void dory2_pack_close(dory2_pack_file_t *pf) {
    if (!pf) return;
    if (pf->base && pf->file_size > 0u) munmap((void *)pf->base, pf->file_size);
    if (pf->fd >= 0) close(pf->fd);
    free(pf);
}

const dory2_pack_tensor_entry_t *dory2_pack_find(const dory2_pack_file_t *pf, const char *name) {
    if (!pf || !name) return NULL;
    for (uint32_t i = 0u; i < pf->header.n_tensors; ++i) {
        if (strncmp(pf->tensors[i].name, name, sizeof(pf->tensors[i].name)) == 0) {
            return &pf->tensors[i];
        }
    }
    return NULL;
}

const void *dory2_pack_tensor_data(const dory2_pack_file_t *pf, const dory2_pack_tensor_entry_t *t) {
    if (!pf || !t) return NULL;
    return pf->base + t->data_offset;
}

dory2_status_t dory2_pack_get_meta(const dory2_pack_file_t *pf, d2pk_meta_type_t type, const void **out_ptr, size_t *out_size) {
    if (!pf || !out_ptr || !out_size) return DORY2_ERR_INVALID_ARG;
    *out_ptr = NULL; *out_size = 0u;
    uint64_t off = pf->header.meta_offset;
    uint64_t end = off + pf->header.meta_size;
    while (off + sizeof(dory2_pack_meta_tlv_t) <= end) {
        dory2_pack_meta_tlv_t tlv;
        memcpy(&tlv, pf->base + off, sizeof(tlv));
        uint64_t pay_off = off + sizeof(tlv);
        if (tlv.size > end - pay_off) return DORY2_ERR_FORMAT;
        if (tlv.type == (uint32_t)type) {
            if (dory2_crc32c(0u, pf->base + pay_off, tlv.size) != tlv.crc32c) return DORY2_ERR_CHECKSUM;
            *out_ptr = pf->base + pay_off;
            *out_size = (size_t)tlv.size;
            return DORY2_OK;
        }
        off = dory2_align_up_u64(pay_off + tlv.size, 16u);
    }
    return DORY2_ERR_NOT_FOUND;
}

dory2_status_t dory2_pack_verify_crc(const dory2_pack_file_t *pf) {
    if (!pf) return DORY2_ERR_INVALID_ARG;
    dory2_pack_header_t tmp = pf->header;
    uint32_t expected = tmp.header_crc32c;
    tmp.header_crc32c = 0u;
    if (dory2_crc32c(0u, &tmp, sizeof(tmp)) != expected) return DORY2_ERR_CHECKSUM;
    for (uint32_t i = 0u; i < pf->header.n_tensors; ++i) {
        const dory2_pack_tensor_entry_t *t = &pf->tensors[i];
        uint32_t got = dory2_crc32c(0u, pf->base + t->data_offset, (size_t)t->n_bytes);
        if (t->crc32c != 0u && got != t->crc32c) return DORY2_ERR_CHECKSUM;
    }
    return DORY2_OK;
}

static bool write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < n) {
        ssize_t w = write(fd, p + done, n - done);
        if (w <= 0) { if (w < 0 && errno == EINTR) continue; return false; }
        done += (size_t)w;
    }
    return true;
}

static bool write_zeros(int fd, size_t n) {
    uint8_t z[256]; memset(z, 0, sizeof(z));
    while (n > 0u) {
        size_t c = (n > sizeof(z)) ? sizeof(z) : n;
        if (!write_all(fd, z, c)) return false;
        n -= c;
    }
    return true;
}

dory2_status_t dory2_pack_write(
    const char *path, uint32_t flags,
    const dory2_pack_write_meta_t *metas, uint32_t n_metas,
    const dory2_pack_write_tensor_t *tensors, uint32_t n_tensors)
{
    if (!path || (n_metas > 0u && !metas) || (n_tensors > 0u && !tensors)) return DORY2_ERR_INVALID_ARG;
    uint64_t tbl_off = sizeof(dory2_pack_header_t);
    uint64_t meta_off = tbl_off + (uint64_t)n_tensors * sizeof(dory2_pack_tensor_entry_t);
    uint64_t meta_sz = 0u;
    for (uint32_t i = 0u; i < n_metas; ++i) {
        meta_sz = dory2_align_up_u64(meta_sz + sizeof(dory2_pack_meta_tlv_t) + metas[i].size, 16u);
    }
    uint64_t data_off = dory2_align_up_u64(meta_off + meta_sz, DORY2_ALIGNMENT_BYTES);

    dory2_pack_tensor_entry_t *ents = NULL;
    if (n_tensors > 0u) {
        ents = (dory2_pack_tensor_entry_t *)calloc(n_tensors, sizeof(dory2_pack_tensor_entry_t));
        if (!ents) return DORY2_ERR_NOMEM;
    }
    uint64_t cur = data_off;
    for (uint32_t i = 0u; i < n_tensors; ++i) {
        if (!tensors[i].name || strlen(tensors[i].name) >= sizeof(ents[i].name) ||
            tensors[i].n_dims == 0u || tensors[i].n_dims > 4u ||
            (!tensors[i].data && tensors[i].n_bytes > 0u)) {
            free(ents); return DORY2_ERR_INVALID_ARG;
        }
        strncpy(ents[i].name, tensors[i].name, sizeof(ents[i].name) - 1u);
        ents[i].dtype = (uint32_t)tensors[i].dtype;
        ents[i].n_dims = tensors[i].n_dims;
        ents[i].flags = tensors[i].flags;
        for (uint32_t d = 0u; d < 4u; ++d) ents[i].dims[d] = (d < tensors[i].n_dims) ? tensors[i].dims[d] : 1u;
        ents[i].data_offset = cur;
        ents[i].n_bytes = tensors[i].n_bytes;
        ents[i].crc32c = dory2_crc32c(0u, tensors[i].data, (size_t)tensors[i].n_bytes);
        cur = dory2_align_up_u64(cur + tensors[i].n_bytes, DORY2_ALIGNMENT_BYTES);
    }

    dory2_pack_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, D2PK_MAGIC, 4u);
    hdr.version = D2PK_VERSION;
    hdr.flags = flags;
    hdr.n_tensors = n_tensors;
    hdr.tensor_table_offset = tbl_off;
    hdr.meta_offset = meta_off;
    hdr.meta_size = meta_sz;
    hdr.data_offset = data_off;
    hdr.total_file_size = cur;
    hdr.header_crc32c = dory2_crc32c(0u, &hdr, sizeof(hdr));

    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { free(ents); return DORY2_ERR_IO; }
    bool ok = write_all(fd, &hdr, sizeof(hdr));
    if (ok && n_tensors > 0u) ok = write_all(fd, ents, (size_t)n_tensors * sizeof(*ents));
    for (uint32_t i = 0u; ok && i < n_metas; ++i) {
        dory2_pack_meta_tlv_t tlv = { (uint32_t)metas[i].type, metas[i].size, dory2_crc32c(0u, metas[i].data, metas[i].size), 0u };
        ok = write_all(fd, &tlv, sizeof(tlv)) && (metas[i].size == 0u || write_all(fd, metas[i].data, metas[i].size));
        uint64_t raw_m = sizeof(tlv) + metas[i].size;
        uint64_t pad = dory2_align_up_u64(raw_m, 16u) - raw_m;
        if (ok && pad > 0u) ok = write_zeros(fd, (size_t)pad);
    }
    if (ok && data_off > meta_off + meta_sz) ok = write_zeros(fd, (size_t)(data_off - (meta_off + meta_sz)));
    for (uint32_t i = 0u; ok && i < n_tensors; ++i) {
        if (tensors[i].n_bytes > 0u) ok = write_all(fd, tensors[i].data, (size_t)tensors[i].n_bytes);
        uint64_t pad = dory2_align_up_u64(tensors[i].n_bytes, DORY2_ALIGNMENT_BYTES) - tensors[i].n_bytes;
        if (ok && pad > 0u) ok = write_zeros(fd, (size_t)pad);
    }
    close(fd);
    free(ents);
    return ok ? DORY2_OK : DORY2_ERR_IO;
}

/* ==========================================================================
 * 2) Zero-copy mmap GGUF v3 loader (strict bounds checks)
 * ========================================================================== */

struct dory2_gguf_file {
    const uint8_t       *base;
    uint64_t             file_size;
    int                  fd;
    uint32_t             version;
    uint64_t             alignment;
    uint64_t             data_offset;
    uint64_t             n_kv;
    dory2_gguf_kv_t     *kvs;
    uint64_t             n_tensors;
    dory2_gguf_tensor_t *tensors;
};

typedef struct gguf_rdr { const uint8_t *base; uint64_t size, pos; } gguf_rdr_t;
static bool gr_bytes(gguf_rdr_t *r, void *out, uint64_t n) {
    if (n > r->size || r->pos > r->size - n) return false;
    if (out && n > 0u) memcpy(out, r->base + r->pos, (size_t)n);
    r->pos += n; return true;
}
static bool gr_u32(gguf_rdr_t *r, uint32_t *o) { return gr_bytes(r, o, 4u); }
static bool gr_u64(gguf_rdr_t *r, uint64_t *o) { return gr_bytes(r, o, 8u); }
static bool gr_str(gguf_rdr_t *r, dory2_gguf_str_t *o) {
    uint64_t len = 0u;
    if (!gr_u64(r, &len) || len > r->size || r->pos > r->size - len) return false;
    if (o) { o->ptr = (const char *)(r->base + r->pos); o->len = len; }
    r->pos += len; return true;
}
static uint64_t g_scalar_sz(dory2_gguf_vtype_t t) {
    switch (t) {
        case DORY2_GGUF_T_UINT8: case DORY2_GGUF_T_INT8: case DORY2_GGUF_T_BOOL: return 1u;
        case DORY2_GGUF_T_UINT16: case DORY2_GGUF_T_INT16: return 2u;
        case DORY2_GGUF_T_UINT32: case DORY2_GGUF_T_INT32: case DORY2_GGUF_T_FLOAT32: return 4u;
        case DORY2_GGUF_T_UINT64: case DORY2_GGUF_T_INT64: case DORY2_GGUF_T_FLOAT64: return 8u;
        default: return 0u;
    }
}
static bool g_skip_val(gguf_rdr_t *r, dory2_gguf_vtype_t t, dory2_gguf_vtype_t *at, uint64_t *al) {
    if (t == DORY2_GGUF_T_STRING) return gr_str(r, NULL);
    if (t == DORY2_GGUF_T_ARRAY) {
        uint32_t et = 0u; uint64_t cnt = 0u;
        if (!gr_u32(r, &et) || !gr_u64(r, &cnt)) return false;
        if (at) *at = (dory2_gguf_vtype_t)et;
        if (al) *al = cnt;
        if ((dory2_gguf_vtype_t)et == DORY2_GGUF_T_STRING) {
            for (uint64_t i = 0u; i < cnt; ++i) if (!gr_str(r, NULL)) return false;
            return true;
        }
        uint64_t es = g_scalar_sz((dory2_gguf_vtype_t)et);
        if (es == 0u || cnt > UINT64_MAX / es) return false;
        return gr_bytes(r, NULL, cnt * es);
    }
    uint64_t sz = g_scalar_sz(t);
    return sz > 0u && gr_bytes(r, NULL, sz);
}

static bool gstr_eq(dory2_gguf_str_t s, const char *c) {
    size_t cl = strlen(c);
    return s.len == (uint64_t)cl && (cl == 0u || memcmp(s.ptr, c, cl) == 0);
}

dory2_status_t dory2_gguf_open(dory2_gguf_file_t **out_gf, const char *path) {
    if (!out_gf || !path) return DORY2_ERR_INVALID_ARG;
    *out_gf = NULL;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return DORY2_ERR_IO;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) { close(fd); return DORY2_ERR_FORMAT; }
    uint64_t fsz = (uint64_t)st.st_size;
    void *base = mmap(NULL, (size_t)fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); return DORY2_ERR_IO; }

    dory2_gguf_file_t *gf = (dory2_gguf_file_t *)calloc(1u, sizeof(*gf));
    if (!gf) { munmap(base, (size_t)fsz); close(fd); return DORY2_ERR_NOMEM; }
    gf->base = (const uint8_t *)base; gf->file_size = fsz; gf->fd = fd; gf->alignment = 32u;

    gguf_rdr_t r = { gf->base, fsz, 0u };
    uint32_t magic = 0u, ver = 0u;
    uint64_t n_t = 0u, n_k = 0u;
    if (!gr_u32(&r, &magic) || magic != DORY2_GGUF_MAGIC ||
        !gr_u32(&r, &ver) || (ver != 2u && ver != 3u) ||
        !gr_u64(&r, &n_t) || !gr_u64(&r, &n_k)) {
        dory2_gguf_close(gf); return DORY2_ERR_FORMAT;
    }
    gf->version = ver; gf->n_kv = n_k; gf->n_tensors = n_t;
    if (n_k > 0u) {
        if (n_k > 1000000u) { dory2_gguf_close(gf); return DORY2_ERR_FORMAT; }
        gf->kvs = (dory2_gguf_kv_t *)calloc((size_t)n_k, sizeof(dory2_gguf_kv_t));
        if (!gf->kvs) { dory2_gguf_close(gf); return DORY2_ERR_NOMEM; }
    }
    for (uint64_t i = 0u; i < n_k; ++i) {
        dory2_gguf_str_t k; uint32_t vt = 0u;
        if (!gr_str(&r, &k) || !gr_u32(&r, &vt)) { dory2_gguf_close(gf); return DORY2_ERR_FORMAT; }
        uint64_t vpos = r.pos; dory2_gguf_vtype_t at = DORY2_GGUF_T_UINT8; uint64_t al = 0u;
        if (!g_skip_val(&r, (dory2_gguf_vtype_t)vt, &at, &al)) { dory2_gguf_close(gf); return DORY2_ERR_FORMAT; }
        gf->kvs[i].key = k; gf->kvs[i].type = (dory2_gguf_vtype_t)vt;
        gf->kvs[i].arr_type = at; gf->kvs[i].arr_len = al;
        gf->kvs[i].raw_val = gf->base + vpos; gf->kvs[i].raw_bytes = r.pos - vpos;
        if (gstr_eq(k, "general.alignment") && vt == DORY2_GGUF_T_UINT32) {
            uint32_t av = 0u; memcpy(&av, gf->kvs[i].raw_val, 4u);
            if (av > 0u && (av & (av - 1u)) == 0u) gf->alignment = av;
        }
    }
    if (n_t > 0u) {
        if (n_t > 1000000u) { dory2_gguf_close(gf); return DORY2_ERR_FORMAT; }
        gf->tensors = (dory2_gguf_tensor_t *)calloc((size_t)n_t, sizeof(dory2_gguf_tensor_t));
        if (!gf->tensors) { dory2_gguf_close(gf); return DORY2_ERR_NOMEM; }
    }
    for (uint64_t i = 0u; i < n_t; ++i) {
        dory2_gguf_tensor_t *t = &gf->tensors[i];
        uint32_t dt = 0u;
        if (!gr_str(&r, &t->name) || !gr_u32(&r, &t->n_dims) || t->n_dims > 4u) { dory2_gguf_close(gf); return DORY2_ERR_FORMAT; }
        for (uint32_t d = 0u; d < 4u; ++d) t->ne[d] = 1u;
        for (uint32_t d = 0u; d < t->n_dims; ++d) if (!gr_u64(&r, &t->ne[d])) { dory2_gguf_close(gf); return DORY2_ERR_FORMAT; }
        if (!gr_u32(&r, &dt) || !gr_u64(&r, &t->rel_offset)) { dory2_gguf_close(gf); return DORY2_ERR_FORMAT; }
        t->dtype = (dory2_dtype_t)dt;
    }
    gf->data_offset = dory2_align_up_u64(r.pos, gf->alignment);
    for (uint64_t i = 0u; i < n_t; ++i) {
        dory2_gguf_tensor_t *t = &gf->tensors[i];
        size_t rb = dory2_dtype_row_bytes(t->dtype, t->ne[0]);
        uint64_t rows = t->ne[1] * t->ne[2] * t->ne[3];
        if (rb == 0u || rows > UINT64_MAX / rb) { dory2_gguf_close(gf); return DORY2_ERR_FORMAT; }
        uint64_t nb = rows * (uint64_t)rb;
        if (gf->data_offset > fsz || t->rel_offset > fsz - gf->data_offset || nb > fsz - gf->data_offset - t->rel_offset) {
            dory2_gguf_close(gf); return DORY2_ERR_FORMAT;
        }
        t->data = gf->base + gf->data_offset + t->rel_offset;
        t->n_bytes = (size_t)nb;
    }
    *out_gf = gf; return DORY2_OK;
}

void dory2_gguf_close(dory2_gguf_file_t *gf) {
    if (!gf) return;
    if (gf->base && gf->file_size > 0u) munmap((void *)gf->base, (size_t)gf->file_size);
    if (gf->fd >= 0) close(gf->fd);
    free(gf->kvs); free(gf->tensors); free(gf);
}
uint64_t dory2_gguf_file_size(const dory2_gguf_file_t *gf) { return gf ? gf->file_size : 0u; }
int dory2_gguf_fd(const dory2_gguf_file_t *gf) { return gf ? gf->fd : -1; }
const uint8_t *dory2_gguf_base(const dory2_gguf_file_t *gf) { return gf ? gf->base : NULL; }
uint64_t dory2_gguf_n_kv(const dory2_gguf_file_t *gf) { return gf ? gf->n_kv : 0u; }
uint64_t dory2_gguf_n_tensors(const dory2_gguf_file_t *gf) { return gf ? gf->n_tensors : 0u; }
const dory2_gguf_kv_t *dory2_gguf_find_kv(const dory2_gguf_file_t *gf, const char *key) {
    if (!gf || !key) return NULL;
    for (uint64_t i = 0u; i < gf->n_kv; ++i) if (gstr_eq(gf->kvs[i].key, key)) return &gf->kvs[i];
    return NULL;
}
const dory2_gguf_tensor_t *dory2_gguf_find_tensor(const dory2_gguf_file_t *gf, const char *name) {
    if (!gf || !name) return NULL;
    for (uint64_t i = 0u; i < gf->n_tensors; ++i) if (gstr_eq(gf->tensors[i].name, name)) return &gf->tensors[i];
    return NULL;
}
const dory2_gguf_tensor_t *dory2_gguf_tensor_at(const dory2_gguf_file_t *gf, uint64_t idx) {
    return (gf && idx < gf->n_tensors) ? &gf->tensors[idx] : NULL;
}
bool dory2_gguf_kv_u32(const dory2_gguf_file_t *gf, const char *key, uint32_t *out) {
    const dory2_gguf_kv_t *kv = dory2_gguf_find_kv(gf, key);
    if (!kv || kv->type != DORY2_GGUF_T_UINT32 || kv->raw_bytes < 4u) return false;
    if (out) memcpy(out, kv->raw_val, 4u);
    return true;
}
bool dory2_gguf_kv_i32(const dory2_gguf_file_t *gf, const char *key, int32_t *out) {
    const dory2_gguf_kv_t *kv = dory2_gguf_find_kv(gf, key);
    if (!kv || kv->type != DORY2_GGUF_T_INT32 || kv->raw_bytes < 4u) return false;
    if (out) memcpy(out, kv->raw_val, 4u);
    return true;
}
bool dory2_gguf_kv_f32(const dory2_gguf_file_t *gf, const char *key, float *out) {
    const dory2_gguf_kv_t *kv = dory2_gguf_find_kv(gf, key);
    if (!kv || kv->type != DORY2_GGUF_T_FLOAT32 || kv->raw_bytes < 4u) return false;
    if (out) memcpy(out, kv->raw_val, 4u);
    return true;
}
bool dory2_gguf_kv_bool(const dory2_gguf_file_t *gf, const char *key, bool *out) {
    const dory2_gguf_kv_t *kv = dory2_gguf_find_kv(gf, key);
    if (!kv || kv->type != DORY2_GGUF_T_BOOL || kv->raw_bytes < 1u) return false;
    if (out) *out = (kv->raw_val[0] != 0u);
    return true;
}
bool dory2_gguf_kv_str(const dory2_gguf_file_t *gf, const char *key, dory2_gguf_str_t *out) {
    const dory2_gguf_kv_t *kv = dory2_gguf_find_kv(gf, key);
    if (!kv || kv->type != DORY2_GGUF_T_STRING || kv->raw_bytes < 8u) return false;
    uint64_t len = 0u; memcpy(&len, kv->raw_val, 8u);
    if (8u + len > kv->raw_bytes) return false;
    if (out) { out->ptr = (const char *)(kv->raw_val + 8u); out->len = len; }
    return true;
}
