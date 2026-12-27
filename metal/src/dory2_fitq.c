#define _DARWIN_C_SOURCE 1

#include "dory2_fitq.h"

#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* --------------------------------------------------------------------------
 * Pure-C11 FITQ 2.0 Container Loader, Integrity Verifier & Reference Decoder
 * Implements FORMAT.md (container version 2, tile_order="input_major").
 * Zero external deps, strict C11, ASan/UBSan clean.
 * -------------------------------------------------------------------------- */

static const uint32_t k_fitq_k0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
static const uint32_t k_fitq_k1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

static const dory2_fitq_code_info_t k_code_table[DORY2_FITQ_CODE_COUNT] = {
    [DORY2_FITQ_CODE_NONE]    = { DORY2_FITQ_CODE_NONE,    "none",    DORY2_FITQ_FAM_NONE,     0,  0,  0, 0, 0, 0,  0,   0,   0.0f, 0x00000000u },
    [DORY2_FITQ_CODE_FQ0P5]   = { DORY2_FITQ_CODE_FQ0P5,   "fq0p5",   DORY2_FITQ_FAM_V16_LIN, 16, 32,  8, 0, 1, 0,  4,   3,   1.5f, 0x3F40BFF2u },
    [DORY2_FITQ_CODE_FQ0P75]  = { DORY2_FITQ_CODE_FQ0P75,  "fq0p75",  DORY2_FITQ_FAM_V16_TERN,16, 32, 12, 0, 1, 0,  6,   2,   1.0f, 0x3FA43882u },
    [DORY2_FITQ_CODE_FQ1]     = { DORY2_FITQ_CODE_FQ1,     "fq1",     DORY2_FITQ_FAM_U4_V8,    8, 32,  8, 0, 1, 0,  8,  15,   7.5f, 0x3E56958Au },
    [DORY2_FITQ_CODE_FQ1P25]  = { DORY2_FITQ_CODE_FQ1P25,  "fq1p25",  DORY2_FITQ_FAM_Q2,       8, 32, 10, 0, 1, 0, 10,  30,  15.0f, 0x3E18AD25u },
    [DORY2_FITQ_CODE_FQ1P5]   = { DORY2_FITQ_CODE_FQ1P5,   "fq1p5",   DORY2_FITQ_FAM_Q2,       8, 32, 12, 0, 1, 0, 12,  30,  15.0f, 0x3E19EED5u },
    [DORY2_FITQ_CODE_FQ1P75]  = { DORY2_FITQ_CODE_FQ1P75,  "fq1p75",  DORY2_FITQ_FAM_Q2,       4, 32,  7, 0, 1, 0, 14,  30,  15.0f, 0x3E24ED9Bu },
    [DORY2_FITQ_CODE_FQ2]     = { DORY2_FITQ_CODE_FQ2,     "fq2",     DORY2_FITQ_FAM_Q3,       4, 32,  8, 0, 1, 0, 16,  45,  22.5f, 0x3E004030u },
    [DORY2_FITQ_CODE_FQ2P5]   = { DORY2_FITQ_CODE_FQ2P5,   "fq2p5",   DORY2_FITQ_FAM_Q3,       4, 32, 10, 0, 1, 0, 20,  45,  22.5f, 0x3E05617Au },
    [DORY2_FITQ_CODE_FQ3]     = { DORY2_FITQ_CODE_FQ3,     "fq3",     DORY2_FITQ_FAM_Q2,       4, 32,  8, 1, 1, 8, 24,  38,  19.0f, 0x3E18A01Cu },
    [DORY2_FITQ_CODE_FQ3P5]   = { DORY2_FITQ_CODE_FQ3P5,   "fq3p5",   DORY2_FITQ_FAM_Q2,       4, 24,  6, 2, 1, 4, 28,  42,  21.0f, 0x3E14F4B8u },
    [DORY2_FITQ_CODE_FQ4]     = { DORY2_FITQ_CODE_FQ4,     "fq4",     DORY2_FITQ_FAM_Q3,       4, 32,  8, 2, 1, 4, 32,  57,  28.5f, 0x3DF62ACFu },
    [DORY2_FITQ_CODE_FQ4P5]   = { DORY2_FITQ_CODE_FQ4P5,   "fq4p5",   DORY2_FITQ_FAM_Q3,       4, 32, 10, 2, 1, 4, 36,  57,  28.5f, 0x3DFCE181u },
    [DORY2_FITQ_CODE_FQ5]     = { DORY2_FITQ_CODE_FQ5,     "fq5",     DORY2_FITQ_FAM_Q3,       4, 32,  8, 3, 4, 7, 40, 229, 114.5f, 0x3D073D59u },
    [DORY2_FITQ_CODE_FQ5P5]   = { DORY2_FITQ_CODE_FQ5P5,   "fq5p5",   DORY2_FITQ_FAM_Q3,       4, 24,  6, 4, 3, 4, 44, 195,  97.5f, 0x3D1DDC2Bu },
    [DORY2_FITQ_CODE_FQ6]     = { DORY2_FITQ_CODE_FQ6,     "fq6",     DORY2_FITQ_FAM_Q4,       4, 32,  8, 4, 3, 4, 48, 240, 120.0f, 0x3D116618u },
    [DORY2_FITQ_CODE_PLAIN8]  = { DORY2_FITQ_CODE_PLAIN8,  "plain8",  DORY2_FITQ_FAM_NONE,     1,  0,  0, 0, 1, 0,  0, 255, 128.0f, 0x3F800000u },
    [DORY2_FITQ_CODE_INT8ROW] = { DORY2_FITQ_CODE_INT8ROW, "int8row", DORY2_FITQ_FAM_NONE,     1,  0,  0, 0, 1, 0,  0, 255, 128.0f, 0x3F800000u },
};

const dory2_fitq_code_info_t *dory2_fitq_code_info(dory2_fitq_code_t code) {
    if ((uint32_t)code >= (uint32_t)DORY2_FITQ_CODE_COUNT) return &k_code_table[DORY2_FITQ_CODE_NONE];
    return &k_code_table[code];
}

dory2_fitq_code_t dory2_fitq_parse_code(const char *name) {
    if (!name || !name[0]) return DORY2_FITQ_CODE_NONE;
    for (uint32_t i = 1u; i < (uint32_t)DORY2_FITQ_CODE_COUNT; ++i) {
        if (strcmp(name, k_code_table[i].name) == 0) return (dory2_fitq_code_t)i;
    }
    return DORY2_FITQ_CODE_NONE;
}

bool dory2_fitq_is_legacy_v1_code(const char *name) {
    if (!name) return false;
    return strcmp(name, "t2") == 0 || strcmp(name, "t2p5") == 0 ||
           strcmp(name, "t3") == 0 || strcmp(name, "t3p5") == 0 ||
           strcmp(name, "t4") == 0 || strcmp(name, "t5") == 0 ||
           strcmp(name, "t6") == 0;
}

void dory2_fitq_ring_words(uint32_t n_steps, const dory2_fitq_code_info_t *ci,
                           uint32_t *out_wc, uint32_t *out_wf) {
    uint32_t wc = (n_steps * ci->kS_c + 31u) / 32u;
    uint32_t wf = 0u;
    if (ci->f_bits == 1u)      wf = (n_steps + 7u) / 8u;
    else if (ci->f_bits == 2u) wf = n_steps / 4u;
    else if (ci->f_bits == 3u) wf = (3u * n_steps + 7u) / 8u;
    else if (ci->f_bits == 4u) wf = n_steps / 2u;
    if (out_wc) *out_wc = wc;
    if (out_wf) *out_wf = wf;
}

uint32_t dory2_fitq_row_words(uint32_t d, const dory2_fitq_code_info_t *ci) {
    uint32_t nfull = d / 256u;
    uint32_t r = d % 256u;
    if (r == 0u) return nfull * ci->W;
    uint32_t wc = 0u, wf = 0u;
    dory2_fitq_ring_words(r / ci->V, ci, &wc, &wf);
    return nfull * ci->W + wc + wf;
}

/* ---------- Small utilities ---------- */

static bool is_pow2_u64(uint64_t x) {
    return x >= 1u && (x & (x - 1u)) == 0u;
}

static bool is_hex64_lower(const char *s, size_t len) {
    if (len != 64u) return false;
    for (size_t i = 0u; i < 64u; ++i) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

static uint64_t read_u64_le(const uint8_t *p) {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) v |= ((uint64_t)p[i]) << (i * 8);
    return v;
}

static uint64_t fitq_fnv1a(const char *s) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (; *s; ++s) { h ^= (uint8_t)*s; h *= UINT64_C(1099511628211); }
    return h ? h : 1u;
}

static bool ends_with(const char *s, const char *suf) {
    size_t sl = strlen(s), sufl = strlen(suf);
    return sl >= sufl && strcmp(s + sl - sufl, suf) == 0;
}

static bool is_fitq_pad_name(const char *name) {
    return strcmp(name, "__fitq_shard_pad") == 0 ||
           strncmp(name, "__fitq_pad_", 11u) == 0;
}

static bool is_aligned_part_name(const char *name) {
    return ends_with(name, ".streams") || ends_with(name, ".q") ||
           ends_with(name, ".s_row")   || ends_with(name, ".scales");
}

static dory2_dtype_t parse_exact_dtype(const char *s, uint32_t *out_itemsize) {
    uint32_t isz = 0u;
    dory2_dtype_t dt = DORY2_TYPE_COUNT;
    if (strcmp(s, "BOOL") == 0 || strcmp(s, "U8") == 0 || strcmp(s, "I8") == 0) { dt = DORY2_TYPE_I8; isz = 1u; }
    else if (strcmp(s, "F8_E4M3") == 0 || strcmp(s, "F8_E5M2") == 0)            { dt = DORY2_TYPE_F8_E4M3; isz = 1u; }
    else if (strcmp(s, "U16") == 0 || strcmp(s, "I16") == 0)                    { dt = DORY2_TYPE_I16; isz = 2u; }
    else if (strcmp(s, "F16") == 0)                                             { dt = DORY2_TYPE_F16; isz = 2u; }
    else if (strcmp(s, "BF16") == 0)                                            { dt = DORY2_TYPE_BF16; isz = 2u; }
    else if (strcmp(s, "U32") == 0 || strcmp(s, "I32") == 0)                    { dt = DORY2_TYPE_I32; isz = 4u; }
    else if (strcmp(s, "F32") == 0)                                             { dt = DORY2_TYPE_F32; isz = 4u; }
    else if (strcmp(s, "U64") == 0 || strcmp(s, "I64") == 0)                    { dt = DORY2_TYPE_I64; isz = 8u; }
    else if (strcmp(s, "F64") == 0)                                             { dt = DORY2_TYPE_F64; isz = 8u; }
    if (out_itemsize) *out_itemsize = isz;
    return dt;
}

static char *read_file_bytes(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0 || sz > 64 * 1024 * 1024) { fclose(fp); return NULL; }
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    if (nr != (size_t)sz) { free(buf); return NULL; }
    buf[nr] = '\0';
    if (out_len) *out_len = nr;
    return buf;
}

/* ---------- Dynamic string buffer & canonical JSON emitter for weights_sha256 ---------- */

typedef struct d2_sbuf {
    char  *data;
    size_t len;
    size_t cap;
    bool   oom;
} d2_sbuf_t;

static void sbuf_append(d2_sbuf_t *sb, const char *s, size_t n) {
    if (sb->oom || n == 0u) return;
    if (sb->len + n + 1u > sb->cap) {
        size_t nc = sb->cap ? sb->cap * 2u : 4096u;
        while (nc < sb->len + n + 1u) nc *= 2u;
        char *nb = (char *)realloc(sb->data, nc);
        if (!nb) { sb->oom = true; return; }
        sb->data = nb;
        sb->cap = nc;
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void sbuf_ch(d2_sbuf_t *sb, char c) { sbuf_append(sb, &c, 1u); }

static void sbuf_canon_str(d2_sbuf_t *sb, const char *s, size_t n) {
    sbuf_ch(sb, '"');
    size_t i = 0u;
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"')       { sbuf_append(sb, "\\\"", 2u); ++i; }
        else if (c == '\\') { sbuf_append(sb, "\\\\", 2u); ++i; }
        else if (c == 0x08) { sbuf_append(sb, "\\b", 2u);  ++i; }
        else if (c == 0x09) { sbuf_append(sb, "\\t", 2u);  ++i; }
        else if (c == 0x0A) { sbuf_append(sb, "\\n", 2u);  ++i; }
        else if (c == 0x0C) { sbuf_append(sb, "\\f", 2u);  ++i; }
        else if (c == 0x0D) { sbuf_append(sb, "\\r", 2u);  ++i; }
        else if (c >= 0x20u && c <= 0x7Eu) { sbuf_ch(sb, (char)c); ++i; }
        else if (c < 0x80u) {
            char u[8];
            snprintf(u, sizeof(u), "\\u%04x", (unsigned)c);
            sbuf_append(sb, u, 6u);
            ++i;
        } else {
            /* Decode UTF-8 code point for canonical \uXXXX ASCII escaping */
            uint32_t cp = 0u;
            size_t adv = 1u;
            if ((c & 0xE0u) == 0xC0u && i + 1u < n) {
                cp = ((uint32_t)(c & 0x1Fu) << 6) | ((uint32_t)s[i + 1u] & 0x3Fu);
                adv = 2u;
            } else if ((c & 0xF0u) == 0xE0u && i + 2u < n) {
                cp = ((uint32_t)(c & 0x0Fu) << 12) | (((uint32_t)s[i + 1u] & 0x3Fu) << 6) | ((uint32_t)s[i + 2u] & 0x3Fu);
                adv = 3u;
            } else if ((c & 0xF8u) == 0xF0u && i + 3u < n) {
                cp = ((uint32_t)(c & 0x07u) << 18) | (((uint32_t)s[i + 1u] & 0x3Fu) << 12) |
                     (((uint32_t)s[i + 2u] & 0x3Fu) << 6) | ((uint32_t)s[i + 3u] & 0x3Fu);
                adv = 4u;
            } else {
                cp = c;
            }
            char u[16];
            if (cp > 0xFFFFu) {
                cp -= 0x10000u;
                snprintf(u, sizeof(u), "\\u%04x\\u%04x", 0xD800u | (cp >> 10), 0xDC00u | (cp & 0x3FFu));
                sbuf_append(sb, u, 12u);
            } else {
                snprintf(u, sizeof(u), "\\u%04x", cp);
                sbuf_append(sb, u, 6u);
            }
            i += adv;
        }
    }
    sbuf_ch(sb, '"');
}

typedef struct d2_kv_span {
    char       *key;
    size_t      key_len;
    const char *val_s;
    const char *val_e;
} d2_kv_span_t;

static int cmp_kv_span(const void *a, const void *b) {
    const d2_kv_span_t *ka = (const d2_kv_span_t *)a;
    const d2_kv_span_t *kb = (const d2_kv_span_t *)b;
    size_t ml = ka->key_len < kb->key_len ? ka->key_len : kb->key_len;
    int r = memcmp(ka->key, kb->key, ml);
    if (r != 0) return r;
    if (ka->key_len < kb->key_len) return -1;
    if (ka->key_len > kb->key_len) return 1;
    return 0;
}

static bool canon_json_val(const char *s, const char *e, int mode, d2_sbuf_t *out);

static bool canon_json_obj(const char *s, const char *e, int mode, d2_sbuf_t *out) {
    /* mode: 0 = plain recursive, 1 = tensors map (children are tensor records), 2 = tensor record */
    const char *p = dory2_json_skip_ws(s, e);
    if (p >= e || *p != '{') return false;
    ++p;
    d2_kv_span_t *kvs = NULL;
    size_t n = 0u, cap = 0u;
    bool ok = true;
    for (;;) {
        p = dory2_json_skip_ws(p, e);
        if (p >= e) { ok = false; break; }
        if (*p == '}') { ++p; break; }
        if (*p != '"') { ok = false; break; }
        const char *ks = p;
        const char *ke = p;
        if (!dory2_json_skip_value(&ke, e)) { ok = false; break; }
        size_t kcap = (size_t)(ke - ks) + 16u;
        char *kbuf = (char *)malloc(kcap);
        size_t klen = 0u;
        if (!kbuf) { ok = false; break; }
        if (!dory2_json_parse_string(&p, e, kbuf, kcap, &klen)) { free(kbuf); ok = false; break; }
        p = dory2_json_skip_ws(p, e);
        if (p >= e || *p != ':') { free(kbuf); ok = false; break; }
        ++p;
        p = dory2_json_skip_ws(p, e);
        const char *vs = p;
        if (!dory2_json_skip_value(&p, e)) { free(kbuf); ok = false; break; }
        const char *ve = p;
        if (n == cap) {
            size_t nc = cap ? cap * 2u : 16u;
            d2_kv_span_t *nk = (d2_kv_span_t *)realloc(kvs, nc * sizeof(*nk));
            if (!nk) { free(kbuf); ok = false; break; }
            kvs = nk; cap = nc;
        }
        kvs[n].key = kbuf; kvs[n].key_len = klen; kvs[n].val_s = vs; kvs[n].val_e = ve;
        ++n;
        p = dory2_json_skip_ws(p, e);
        if (p < e && *p == ',') ++p;
    }
    if (ok && n > 1u) qsort(kvs, n, sizeof(*kvs), cmp_kv_span);
    if (ok) {
        sbuf_ch(out, '{');
        bool first = true;
        for (size_t i = 0u; i < n; ++i) {
            if (mode == 2 && (strcmp(kvs[i].key, "parts") == 0 || strcmp(kvs[i].key, "shard") == 0)) {
                continue;
            }
            if (!first) sbuf_ch(out, ',');
            first = false;
            sbuf_canon_str(out, kvs[i].key, kvs[i].key_len);
            sbuf_ch(out, ':');
            if (mode == 2 && strcmp(kvs[i].key, "unit") == 0 && kvs[i].val_s < kvs[i].val_e && *kvs[i].val_s != '"') {
                const char *up = kvs[i].val_s;
                double ud = 0.0;
                if (!dory2_json_parse_f64(&up, kvs[i].val_e, &ud) || !isfinite(ud)) { ok = false; break; }
                float uf = (float)ud;
                uint32_t ub = 0u;
                memcpy(&ub, &uf, 4u);
                char hex[16];
                snprintf(hex, sizeof(hex), "\"%08x\"", ub);
                sbuf_append(out, hex, 10u);
            } else {
                int child_mode = (mode == 1) ? 2 : 0;
                if (!canon_json_val(kvs[i].val_s, kvs[i].val_e, child_mode, out)) { ok = false; break; }
            }
        }
        sbuf_ch(out, '}');
    }
    for (size_t i = 0u; i < n; ++i) free(kvs[i].key);
    free(kvs);
    return ok && !out->oom;
}

static bool canon_json_val(const char *s, const char *e, int mode, d2_sbuf_t *out) {
    const char *p = dory2_json_skip_ws(s, e);
    if (p >= e) return false;
    if (*p == '{') return canon_json_obj(p, e, mode, out);
    if (*p == '[') {
        sbuf_ch(out, '[');
        ++p;
        bool first = true;
        for (;;) {
            p = dory2_json_skip_ws(p, e);
            if (p >= e) return false;
            if (*p == ']') { ++p; break; }
            const char *es = p;
            if (!dory2_json_skip_value(&p, e)) return false;
            if (!first) sbuf_ch(out, ',');
            first = false;
            if (!canon_json_val(es, p, 0, out)) return false;
            p = dory2_json_skip_ws(p, e);
            if (p < e && *p == ',') ++p;
        }
        sbuf_ch(out, ']');
        return !out->oom;
    }
    if (*p == '"') {
        size_t scap = (size_t)(e - p) + 16u;
        char *sbuf = (char *)malloc(scap);
        size_t slen = 0u;
        if (!sbuf) return false;
        bool ok = dory2_json_parse_string(&p, e, sbuf, scap, &slen);
        if (ok) sbuf_canon_str(out, sbuf, slen);
        free(sbuf);
        return ok && !out->oom;
    }
    if (e - p >= 4 && memcmp(p, "true", 4u) == 0)  { sbuf_append(out, "true", 4u);  return !out->oom; }
    if (e - p >= 5 && memcmp(p, "false", 5u) == 0) { sbuf_append(out, "false", 5u); return !out->oom; }
    if (e - p >= 4 && memcmp(p, "null", 4u) == 0)  { sbuf_append(out, "null", 4u);  return !out->oom; }
    /* Number: copy trimmed canonical integer/number literal */
    const char *ne = p;
    if (!dory2_json_skip_value(&ne, e)) return false;
    while (ne > p && (ne[-1] == ' ' || ne[-1] == '\t' || ne[-1] == '\n' || ne[-1] == '\r')) --ne;
    sbuf_append(out, p, (size_t)(ne - p));
    return !out->oom;
}

static bool find_obj_member_span(const char *obj_s, const char *obj_e, const char *target_key,
                                 const char **out_vs, const char **out_ve) {
    const char *p = dory2_json_skip_ws(obj_s, obj_e);
    if (p >= obj_e || *p != '{') return false;
    ++p;
    for (;;) {
        p = dory2_json_skip_ws(p, obj_e);
        if (p >= obj_e || *p == '}') return false;
        char k[128];
        if (!dory2_json_parse_string(&p, obj_e, k, sizeof(k), NULL)) return false;
        p = dory2_json_skip_ws(p, obj_e);
        if (p >= obj_e || *p != ':') return false;
        ++p; p = dory2_json_skip_ws(p, obj_e);
        const char *vs = p;
        if (!dory2_json_skip_value(&p, obj_e)) return false;
        const char *ve = p;
        if (strcmp(k, target_key) == 0) {
            if (out_vs) *out_vs = vs;
            if (out_ve) *out_ve = ve;
            return true;
        }
        p = dory2_json_skip_ws(p, obj_e);
        if (p < obj_e && *p == ',') ++p;
    }
}

dory2_status_t dory2_fitq_compute_weights_sha256_json(
    const char *manifest_json, size_t manifest_len, char out_hex[65])
{
    if (!manifest_json || manifest_len == 0u || !out_hex) return DORY2_ERR_INVALID_ARG;
    const char *end = manifest_json + manifest_len;
    const char *meta_s = NULL, *meta_e = NULL;
    const char *tens_s = NULL, *tens_e = NULL;
    const char *tsha_s = NULL, *tsha_e = NULL;

    /* Accept either full manifest {"meta":{"tensor_sha256":...},"tensors":...}
     * OR direct {"tensor_sha256":...,"tensors":...} object for unit vector tests. */
    if (!find_obj_member_span(manifest_json, end, "tensors", &tens_s, &tens_e)) return DORY2_ERR_FORMAT;
    if (find_obj_member_span(manifest_json, end, "meta", &meta_s, &meta_e)) {
        if (!find_obj_member_span(meta_s, meta_e, "tensor_sha256", &tsha_s, &tsha_e)) return DORY2_ERR_FORMAT;
    } else if (!find_obj_member_span(manifest_json, end, "tensor_sha256", &tsha_s, &tsha_e)) {
        return DORY2_ERR_FORMAT;
    }

    d2_sbuf_t sb = { NULL, 0u, 0u, false };
    sbuf_append(&sb, "{\"tensor_sha256\":", 17u);
    if (!canon_json_obj(tsha_s, tsha_e, 0, &sb)) { free(sb.data); return DORY2_ERR_FORMAT; }
    sbuf_append(&sb, ",\"tensors\":", 11u);
    if (!canon_json_obj(tens_s, tens_e, 1, &sb)) { free(sb.data); return DORY2_ERR_FORMAT; }
    sbuf_ch(&sb, '}');
    if (sb.oom) { free(sb.data); return DORY2_ERR_NOMEM; }

    dory2_sha256_t h;
    dory2_sha256_compute(sb.data, sb.len, &h);
    dory2_sha256_hex(&h, out_hex);
    free(sb.data);
    return DORY2_OK;
}

/* ---------- Safetensors shard header parser (256B + 16KiB strict FITQ 2.0 invariants) ---------- */

typedef struct d2_st_entry {
    char     name[192];
    char     dtype[16];
    uint32_t n_dims;
    uint64_t shape[4];
    uint64_t off0;
    uint64_t off1;
} d2_st_entry_t;

typedef struct d2_st_hdr_index {
    d2_st_entry_t *entries;
    size_t         n;
    size_t         cap;
    int32_t       *buckets;
    uint32_t       mask;
} d2_st_hdr_index_t;

static void st_hdr_free(d2_st_hdr_index_t *hi) {
    free(hi->entries);
    free(hi->buckets);
    memset(hi, 0, sizeof(*hi));
}

static const d2_st_entry_t *st_hdr_find(const d2_st_hdr_index_t *hi, const char *name) {
    if (!hi->buckets || hi->mask == 0u) return NULL;
    uint64_t h = fitq_fnv1a(name);
    uint32_t slot = (uint32_t)h & hi->mask;
    for (;;) {
        int32_t idx = hi->buckets[slot];
        if (idx < 0) return NULL;
        if (strcmp(hi->entries[idx].name, name) == 0) return &hi->entries[idx];
        slot = (slot + 1u) & hi->mask;
    }
}

static dory2_status_t parse_fitq_shard(dory2_fitq_shard_t *sh, d2_st_hdr_index_t *out_idx) {
    memset(out_idx, 0, sizeof(*out_idx));
    int fd = open(sh->path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[dory2_fitq] missing shard: %s\n", sh->path);
        return DORY2_ERR_IO;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || (uint64_t)sb.st_size != sh->file_size) {
        fprintf(stderr, "[dory2_fitq] shard size mismatch: %s\n", sh->path);
        close(fd);
        return DORY2_ERR_FORMAT;
    }
    if (sh->file_size < 16u || (sh->file_size % DORY2_FITQ_SHARD_ALIGN) != 0u) {
        fprintf(stderr, "[dory2_fitq] shard %s size %zu not 16 KiB aligned\n", sh->filename, sh->file_size);
        close(fd);
        return DORY2_ERR_FORMAT;
    }
    uint8_t *base = (uint8_t *)mmap(NULL, sh->file_size, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) { close(fd); return DORY2_ERR_NOMEM; }

    uint64_t hlen = read_u64_le(base);
    uint64_t doff = 8u + hlen;
    if (hlen == 0u || doff != sh->data_offset || (doff % DORY2_FITQ_ALIGN_BYTES) != 0u || doff >= sh->file_size) {
        fprintf(stderr, "[dory2_fitq] shard %s invalid data_offset=%llu (expected %llu)\n",
                sh->filename, (unsigned long long)doff, (unsigned long long)sh->data_offset);
        munmap(base, sh->file_size); close(fd);
        return DORY2_ERR_FORMAT;
    }
    sh->fd = fd;
    sh->base = base;

    const char *p = (const char *)(base + 8u);
    const char *end = p + hlen;
    p = dory2_json_skip_ws(p, end);
    if (p >= end || *p != '{') return DORY2_ERR_FORMAT;
    ++p;

    bool saw_meta = false;
    uint64_t data_len = (uint64_t)sh->file_size - doff;
    while (p < end) {
        p = dory2_json_skip_ws(p, end);
        if (p >= end || *p == '}') break;
        char tname[192];
        if (!dory2_json_parse_string(&p, end, tname, sizeof(tname), NULL)) return DORY2_ERR_FORMAT;
        p = dory2_json_skip_ws(p, end);
        if (p >= end || *p != ':') return DORY2_ERR_FORMAT;
        ++p; p = dory2_json_skip_ws(p, end);

        if (strcmp(tname, "__metadata__") == 0) {
            const char *ms = p;
            if (!dory2_json_skip_value(&p, end)) return DORY2_ERR_FORMAT;
            const char *fs = NULL, *fe = NULL, *ts = NULL, *te = NULL;
            if (!find_obj_member_span(ms, p, "format", &fs, &fe) ||
                !find_obj_member_span(ms, p, "tile_order", &ts, &te)) return DORY2_ERR_FORMAT;
            char fmt[32] = "", to[32] = "";
            const char *fp = fs, *tp = ts;
            if (!dory2_json_parse_string(&fp, fe, fmt, sizeof(fmt), NULL) || strcmp(fmt, "fitq") != 0) return DORY2_ERR_FORMAT;
            if (!dory2_json_parse_string(&tp, te, to, sizeof(to), NULL) || strcmp(to, "input_major") != 0) return DORY2_ERR_FORMAT;
            saw_meta = true;
        } else {
            if (p >= end || *p != '{') return DORY2_ERR_FORMAT;
            ++p;
            d2_st_entry_t ent;
            memset(&ent, 0, sizeof(ent));
            strncpy(ent.name, tname, sizeof(ent.name) - 1u);
            while (p < end) {
                p = dory2_json_skip_ws(p, end);
                if (p >= end || *p == '}') { ++p; break; }
                char fk[32];
                if (!dory2_json_parse_string(&p, end, fk, sizeof(fk), NULL)) return DORY2_ERR_FORMAT;
                p = dory2_json_skip_ws(p, end);
                if (p >= end || *p != ':') return DORY2_ERR_FORMAT;
                ++p; p = dory2_json_skip_ws(p, end);
                if (strcmp(fk, "dtype") == 0) {
                    if (!dory2_json_parse_string(&p, end, ent.dtype, sizeof(ent.dtype), NULL)) return DORY2_ERR_FORMAT;
                } else if (strcmp(fk, "shape") == 0) {
                    if (p >= end || *p != '[') return DORY2_ERR_FORMAT;
                    ++p;
                    while (p < end) {
                        p = dory2_json_skip_ws(p, end);
                        if (p < end && *p == ']') { ++p; break; }
                        int64_t dv = 0;
                        if (!dory2_json_parse_i64(&p, end, &dv) || dv < 0) return DORY2_ERR_FORMAT;
                        if (ent.n_dims < 4u) ent.shape[ent.n_dims++] = (uint64_t)dv;
                        p = dory2_json_skip_ws(p, end);
                        if (p < end && *p == ',') ++p;
                    }
                } else if (strcmp(fk, "data_offsets") == 0) {
                    if (p >= end || *p != '[') return DORY2_ERR_FORMAT;
                    ++p;
                    int64_t a = 0, b = 0;
                    p = dory2_json_skip_ws(p, end);
                    if (!dory2_json_parse_i64(&p, end, &a)) return DORY2_ERR_FORMAT;
                    p = dory2_json_skip_ws(p, end);
                    if (p < end && *p == ',') ++p;
                    p = dory2_json_skip_ws(p, end);
                    if (!dory2_json_parse_i64(&p, end, &b)) return DORY2_ERR_FORMAT;
                    p = dory2_json_skip_ws(p, end);
                    if (p < end && *p == ']') ++p;
                    if (a < 0 || b < a || (uint64_t)b > data_len) return DORY2_ERR_FORMAT;
                    ent.off0 = (uint64_t)a;
                    ent.off1 = (uint64_t)b;
                } else if (!dory2_json_skip_value(&p, end)) {
                    return DORY2_ERR_FORMAT;
                }
                p = dory2_json_skip_ws(p, end);
                if (p < end && *p == ',') ++p;
            }
            uint64_t nb = ent.off1 - ent.off0;
            if (!is_fitq_pad_name(ent.name)) {
                if ((nb >= DORY2_FITQ_ALIGN_BYTES || is_aligned_part_name(ent.name)) &&
                    (ent.off0 % DORY2_FITQ_ALIGN_BYTES) != 0u) {
                    fprintf(stderr, "[dory2_fitq] tensor %s offset %llu not 256B aligned\n",
                            ent.name, (unsigned long long)ent.off0);
                    return DORY2_ERR_FORMAT;
                }
            }
            if (out_idx->n == out_idx->cap) {
                size_t nc = out_idx->cap ? out_idx->cap * 2u : 256u;
                d2_st_entry_t *ne = (d2_st_entry_t *)realloc(out_idx->entries, nc * sizeof(*ne));
                if (!ne) return DORY2_ERR_NOMEM;
                out_idx->entries = ne;
                out_idx->cap = nc;
            }
            out_idx->entries[out_idx->n++] = ent;
        }
        p = dory2_json_skip_ws(p, end);
        if (p < end && *p == ',') ++p;
    }
    if (!saw_meta) return DORY2_ERR_FORMAT;

    uint32_t bcap = 64u;
    while (bcap < out_idx->n * 2u) bcap <<= 1;
    out_idx->buckets = (int32_t *)malloc((size_t)bcap * sizeof(int32_t));
    if (!out_idx->buckets) return DORY2_ERR_NOMEM;
    out_idx->mask = bcap - 1u;
    for (uint32_t i = 0u; i < bcap; ++i) out_idx->buckets[i] = -1;
    for (size_t i = 0u; i < out_idx->n; ++i) {
        uint32_t sl = (uint32_t)fitq_fnv1a(out_idx->entries[i].name) & out_idx->mask;
        while (out_idx->buckets[sl] >= 0) sl = (sl + 1u) & out_idx->mask;
        out_idx->buckets[sl] = (int32_t)i;
    }
    return DORY2_OK;
}

/* ---------- Detection & Opening ---------- */

bool dory2_fitq_detect(const char *path_or_dir) {
    if (!path_or_dir || !path_or_dir[0]) return false;
    struct stat sb;
    if (stat(path_or_dir, &sb) != 0) return false;
    if (S_ISDIR(sb.st_mode)) {
        char mp[1280];
        snprintf(mp, sizeof(mp), "%s/fitq_manifest.json", path_or_dir);
        return access(mp, R_OK) == 0;
    }
    return ends_with(path_or_dir, "fitq_manifest.json") || ends_with(path_or_dir, ".fitq");
}

static void build_name_map(dory2_fitq_file_t *f) {
    free(f->name_map);
    f->name_map = NULL;
    f->name_map_mask = 0u;
    if (f->n_tensors == 0u) return;
    uint32_t cap = 64u;
    while (cap < f->n_tensors * 2u) cap <<= 1;
    f->name_map = (dory2_fitq_name_slot_t *)malloc((size_t)cap * sizeof(*f->name_map));
    if (!f->name_map) return;
    f->name_map_mask = cap - 1u;
    for (uint32_t i = 0u; i < cap; ++i) { f->name_map[i].hash = 0u; f->name_map[i].idx = -1; }
    for (size_t i = 0u; i < f->n_tensors; ++i) {
        uint64_t h = fitq_fnv1a(f->tensors[i].name);
        uint32_t sl = (uint32_t)h & f->name_map_mask;
        while (f->name_map[sl].idx >= 0) sl = (sl + 1u) & f->name_map_mask;
        f->name_map[sl].hash = h;
        f->name_map[sl].idx = (int32_t)i;
    }
}

static int32_t find_tensor_idx(const dory2_fitq_file_t *f, const char *name) {
    if (!f || !name || !name[0]) return -1;
    if (f->name_map && f->name_map_mask > 0u) {
        uint64_t h = fitq_fnv1a(name);
        uint32_t sl = (uint32_t)h & f->name_map_mask;
        for (;;) {
            int32_t idx = f->name_map[sl].idx;
            if (idx < 0) return -1;
            if (f->name_map[sl].hash == h && strcmp(f->tensors[idx].name, name) == 0) return idx;
            sl = (sl + 1u) & f->name_map_mask;
        }
    }
    for (size_t i = 0u; i < f->n_tensors; ++i) {
        if (strcmp(f->tensors[i].name, name) == 0) return (int32_t)i;
    }
    return -1;
}

const dory2_fitq_tensor_t *dory2_fitq_find(const dory2_fitq_file_t *f, const char *name) {
    int32_t idx = find_tensor_idx(f, name);
    return (idx >= 0) ? &f->tensors[idx] : NULL;
}

const void *dory2_fitq_part_ptr(const dory2_fitq_file_t *f, const dory2_fitq_part_t *p) {
    if (!f || !p || !p->present || p->shard_idx >= f->n_shards) return NULL;
    return f->shards[p->shard_idx].base + p->file_offset;
}

static bool check_meta_names(const char *s, const char *e) {
    const char *req[4] = { "embedding", "experts", "head", "layers" };
    for (int i = 0; i < 4; ++i) {
        const char *vs = NULL, *ve = NULL;
        if (!find_obj_member_span(s, e, req[i], &vs, &ve)) return false;
        char val[128] = "";
        const char *p = vs;
        if (!dory2_json_parse_string(&p, ve, val, sizeof(val), NULL) || val[0] == '\0') return false;
    }
    return true;
}

static bool detect_kv_rot_offline_in_meta(const char *meta_s, const char *meta_e) {
    const char *vs = NULL, *ve = NULL;
    if (find_obj_member_span(meta_s, meta_e, "kv_rot_offline", &vs, &ve)) {
        bool v = false;
        const char *p = vs;
        if (dory2_json_parse_bool(&p, ve, &v) && v) return true;
    }
    if (find_obj_member_span(meta_s, meta_e, "kv_rotation", &vs, &ve) && vs < ve && *vs == '{') {
        return true;
    }
    const char *oes = NULL, *oee = NULL;
    if (find_obj_member_span(meta_s, meta_e, "optional_extensions", &oes, &oee) && oes < oee && *oes == '{') {
        if (find_obj_member_span(oes, oee, "kv_rot_offline", &vs, &ve)) {
            bool v = false;
            const char *p = vs;
            if (dory2_json_parse_bool(&p, ve, &v) && v) return true;
        }
        if (find_obj_member_span(oes, oee, "kv_rotation", &vs, &ve) && vs < ve && *vs == '{') return true;
        if (find_obj_member_span(oes, oee, "kv_rot", &vs, &ve) && vs < ve && (*vs == '{' || *vs == 't')) return true;
        if (find_obj_member_span(oes, oee, "nope_kv_rot", &vs, &ve) && vs < ve && (*vs == '{' || *vs == 't')) return true;
    }
    return false;
}

dory2_status_t dory2_fitq_open(dory2_fitq_file_t **out_f, const char *path_or_dir) {
    if (!out_f || !path_or_dir || !path_or_dir[0]) return DORY2_ERR_INVALID_ARG;
    *out_f = NULL;

    if (ends_with(path_or_dir, ".fitq")) {
        fprintf(stderr, "[dory2_fitq] ERROR: legacy FITQ 1.0 .fitq binary refused (use FITQ 2.0 folder)\n");
        return DORY2_ERR_UNSUPPORTED;
    }

    struct stat sb;
    if (stat(path_or_dir, &sb) != 0) return DORY2_ERR_IO;

    dory2_fitq_file_t *f = (dory2_fitq_file_t *)calloc(1u, sizeof(*f));
    if (!f) return DORY2_ERR_NOMEM;
    for (uint32_t i = 0u; i < DORY2_FITQ_MAX_SHARDS; ++i) f->shards[i].fd = -1;
    f->a8_block_size = 128u; /* normative FITQ 2.0 default */

    if (S_ISDIR(sb.st_mode)) {
        strncpy(f->folder, path_or_dir, sizeof(f->folder) - 1u);
        snprintf(f->manifest_path, sizeof(f->manifest_path), "%s/fitq_manifest.json", path_or_dir);
    } else {
        strncpy(f->manifest_path, path_or_dir, sizeof(f->manifest_path) - 1u);
        strncpy(f->folder, path_or_dir, sizeof(f->folder) - 1u);
        char *sl = strrchr(f->folder, '/');
        if (sl) *sl = '\0'; else strcpy(f->folder, ".");
    }

    size_t mlen = 0u;
    char *mtxt = read_file_bytes(f->manifest_path, &mlen);
    if (!mtxt) { dory2_fitq_close(f); return DORY2_ERR_IO; }

    d2_st_hdr_index_t *shard_hdrs = NULL;
    dory2_status_t st = DORY2_ERR_FORMAT;
    const char *mend = mtxt + mlen;

    /* 1. Top-level keys: format, version, tile_order, meta, tensors */
    const char *vs = NULL, *ve = NULL;
    char sbuf[64] = "";
    if (!find_obj_member_span(mtxt, mend, "format", &vs, &ve)) goto fail;
    { const char *p = vs; if (!dory2_json_parse_string(&p, ve, sbuf, sizeof(sbuf), NULL) || strcmp(sbuf, "FITQ") != 0) goto fail; }

    if (!find_obj_member_span(mtxt, mend, "version", &vs, &ve)) goto fail;
    { const char *p = vs; int64_t ver = 0; if (!dory2_json_parse_i64(&p, ve, &ver) || ver != 2) goto fail; f->version = 2u; }

    if (!find_obj_member_span(mtxt, mend, "tile_order", &vs, &ve)) goto fail;
    { const char *p = vs; if (!dory2_json_parse_string(&p, ve, sbuf, sizeof(sbuf), NULL) || strcmp(sbuf, "input_major") != 0) goto fail; }

    const char *meta_s = NULL, *meta_e = NULL;
    const char *tens_s = NULL, *tens_e = NULL;
    if (!find_obj_member_span(mtxt, mend, "meta", &meta_s, &meta_e)) goto fail;
    if (!find_obj_member_span(mtxt, mend, "tensors", &tens_s, &tens_e)) goto fail;

    /* 2. Validate meta keys */
    if (find_obj_member_span(meta_s, meta_e, "sizes", &vs, &ve) ||
        find_obj_member_span(meta_s, meta_e, "stats", &vs, &ve)) {
        fprintf(stderr, "[dory2_fitq] ERROR: forbidden meta.sizes or meta.stats key\n");
        goto fail;
    }
    if (find_obj_member_span(meta_s, meta_e, "snapshot", &vs, &ve)) {
        const char *p = vs;
        if (!dory2_json_parse_string(&p, ve, f->snapshot, sizeof(f->snapshot), NULL)) goto fail;
        if (strcmp(f->snapshot, "2.0") != 0 && strcmp(f->snapshot, "2.0-dev") != 0) goto fail;
    } else {
        strcpy(f->snapshot, "2.0");
    }
    if (!find_obj_member_span(meta_s, meta_e, "names", &vs, &ve) || !check_meta_names(vs, ve)) {
        fprintf(stderr, "[dory2_fitq] ERROR: missing or malformed meta.names\n");
        goto fail;
    }
    if (!find_obj_member_span(meta_s, meta_e, "partial", &vs, &ve) ||
        (size_t)(ve - vs) < 4u || memcmp(vs, "null", 4u) != 0) {
        fprintf(stderr, "[dory2_fitq] ERROR: partial FITQ checkpoint refused (meta.partial != null)\n");
        goto fail;
    }
    if (find_obj_member_span(meta_s, meta_e, "trim", &vs, &ve) &&
        ((size_t)(ve - vs) < 4u || memcmp(vs, "null", 4u) != 0)) {
        fprintf(stderr, "[dory2_fitq] ERROR: trimmed FITQ checkpoint refused (meta.trim != null)\n");
        goto fail;
    }
    if (find_obj_member_span(meta_s, meta_e, "required_features", &vs, &ve)) {
        const char *p = dory2_json_skip_ws(vs, ve);
        if (p >= ve || *p != '[') goto fail;
        p = dory2_json_skip_ws(p + 1, ve);
        if (p >= ve || *p != ']') {
            fprintf(stderr, "[dory2_fitq] ERROR: unsupported meta.required_features entry\n");
            st = DORY2_ERR_UNSUPPORTED;
            goto fail;
        }
    }
    if (find_obj_member_span(meta_s, meta_e, "a8_block_size", &vs, &ve)) {
        const char *p = dory2_json_skip_ws(vs, ve);
        if (ve - p >= 4 && memcmp(p, "null", 4u) == 0) {
            f->a8_block_size = 0u;
        } else {
            int64_t bs = 0;
            if (!dory2_json_parse_i64(&p, ve, &bs) || bs < 16 || !is_pow2_u64((uint64_t)bs)) {
                fprintf(stderr, "[dory2_fitq] ERROR: invalid meta.a8_block_size\n");
                goto fail;
            }
            f->a8_block_size = (uint32_t)bs;
        }
    }
    f->kv_rot_offline = detect_kv_rot_offline_in_meta(meta_s, meta_e);
    if (!f->kv_rot_offline) {
        char nrp[1280];
        snprintf(nrp, sizeof(nrp), "%s/nope_rotation_receipt.json", f->folder);
        size_t nrlen = 0u;
        char *nrtxt = read_file_bytes(nrp, &nrlen);
        if (nrtxt) {
            if (strstr(nrtxt, "\"mode\"") != NULL && strstr(nrtxt, "\"r1_residual_rotation\"") != NULL) {
                f->kv_rot_offline = true;
            }
            free(nrtxt);
        }
    }

    /* 3. Verify meta.signature over exact stored manifest bytes */
    const char *sig_s = NULL, *sig_e = NULL;
    if (!find_obj_member_span(meta_s, meta_e, "signature", &sig_s, &sig_e)) goto fail;
    if (sig_e - sig_s != 66 || sig_s[0] != '"' || sig_s[65] != '"' || !is_hex64_lower(sig_s + 1, 64u)) {
        fprintf(stderr, "[dory2_fitq] ERROR: malformed meta.signature\n");
        goto fail;
    }
    memcpy(f->signature_hex, sig_s + 1, 64u);
    f->signature_hex[64] = '\0';
    {
        char *mcopy = (char *)malloc(mlen);
        if (!mcopy) { st = DORY2_ERR_NOMEM; goto fail; }
        memcpy(mcopy, mtxt, mlen);
        memset(mcopy + (size_t)(sig_s + 1 - mtxt), '0', 64u);
        dory2_sha256_t sh;
        char got_sig[65];
        dory2_sha256_compute(mcopy, mlen, &sh);
        dory2_sha256_hex(&sh, got_sig);
        free(mcopy);
        if (strcmp(got_sig, f->signature_hex) != 0) {
            fprintf(stderr, "[dory2_fitq] ERROR: meta.signature mismatch (got %s, manifest %s)\n",
                    got_sig, f->signature_hex);
            goto fail;
        }
    }

    /* 4. Verify normative float-free meta.weights_sha256 */
    if (!find_obj_member_span(meta_s, meta_e, "weights_sha256", &vs, &ve)) goto fail;
    {
        const char *p = vs;
        if (!dory2_json_parse_string(&p, ve, f->weights_sha256_hex, sizeof(f->weights_sha256_hex), NULL) ||
            !is_hex64_lower(f->weights_sha256_hex, strlen(f->weights_sha256_hex))) goto fail;
        char got_wsha[65];
        st = dory2_fitq_compute_weights_sha256_json(mtxt, mlen, got_wsha);
        if (st != DORY2_OK) goto fail;
        if (strcmp(got_wsha, f->weights_sha256_hex) != 0) {
            fprintf(stderr, "[dory2_fitq] ERROR: meta.weights_sha256 mismatch (got %s, manifest %s)\n",
                    got_wsha, f->weights_sha256_hex);
            st = DORY2_ERR_FORMAT;
            goto fail;
        }
    }

    /* 5. Parse meta.shards and mmap every safetensors shard */
    const char *sh_s = NULL, *sh_e = NULL;
    if (!find_obj_member_span(meta_s, meta_e, "shards", &sh_s, &sh_e)) { st = DORY2_ERR_FORMAT; goto fail; }
    {
        const char *p = dory2_json_skip_ws(sh_s, sh_e);
        if (p >= sh_e || *p != '[') { st = DORY2_ERR_FORMAT; goto fail; }
        ++p;
        while (p < sh_e) {
            p = dory2_json_skip_ws(p, sh_e);
            if (p >= sh_e || *p == ']') break;
            if (f->n_shards >= DORY2_FITQ_MAX_SHARDS) { st = DORY2_ERR_CAPACITY; goto fail; }
            const char *os = p;
            if (!dory2_json_skip_value(&p, sh_e)) { st = DORY2_ERR_FORMAT; goto fail; }
            dory2_fitq_shard_t *sh = &f->shards[f->n_shards];
            const char *fs = NULL, *fe = NULL, *bs = NULL, *be = NULL, *ds = NULL, *de = NULL, *hs = NULL, *he = NULL;
            if (!find_obj_member_span(os, p, "file", &fs, &fe) ||
                !find_obj_member_span(os, p, "bytes", &bs, &be) ||
                !find_obj_member_span(os, p, "data_offset", &ds, &de) ||
                !find_obj_member_span(os, p, "sha256", &hs, &he)) { st = DORY2_ERR_FORMAT; goto fail; }
            int64_t bval = 0, dval = 0;
            const char *fp = fs, *bp = bs, *dp = ds, *hp = hs;
            if (!dory2_json_parse_string(&fp, fe, sh->filename, sizeof(sh->filename), NULL)) { st = DORY2_ERR_FORMAT; goto fail; }
            if (!dory2_json_parse_i64(&bp, be, &bval) || bval <= 0) { st = DORY2_ERR_FORMAT; goto fail; }
            if (!dory2_json_parse_i64(&dp, de, &dval) || dval <= 0) { st = DORY2_ERR_FORMAT; goto fail; }
            if (!dory2_json_parse_string(&hp, he, sh->sha256, sizeof(sh->sha256), NULL) || !is_hex64_lower(sh->sha256, strlen(sh->sha256))) {
                st = DORY2_ERR_FORMAT; goto fail;
            }
            if (!ends_with(sh->filename, ".safetensors") || strchr(sh->filename, '/') != NULL) { st = DORY2_ERR_FORMAT; goto fail; }
            sh->file_size = (size_t)bval;
            sh->data_offset = (uint64_t)dval;
            snprintf(sh->path, sizeof(sh->path), "%s/%s", f->folder, sh->filename);
            f->n_shards++;
            p = dory2_json_skip_ws(p, sh_e);
            if (p < sh_e && *p == ',') ++p;
        }
    }
    if (f->n_shards == 0u) { st = DORY2_ERR_FORMAT; goto fail; }

    shard_hdrs = (d2_st_hdr_index_t *)calloc(f->n_shards, sizeof(*shard_hdrs));
    if (!shard_hdrs) { st = DORY2_ERR_NOMEM; goto fail; }
    for (uint32_t si = 0u; si < f->n_shards; ++si) {
        st = parse_fitq_shard(&f->shards[si], &shard_hdrs[si]);
        if (st != DORY2_OK) goto fail;
    }

    /* 6. Parse tensors map and bind all parts to mmap shard offsets */
    const char *tsha_s = NULL, *tsha_e = NULL;
    if (!find_obj_member_span(meta_s, meta_e, "tensor_sha256", &tsha_s, &tsha_e)) { st = DORY2_ERR_FORMAT; goto fail; }

    {
        const char *p = dory2_json_skip_ws(tens_s, tens_e);
        if (p >= tens_e || *p != '{') { st = DORY2_ERR_FORMAT; goto fail; }
        ++p;
        while (p < tens_e) {
            p = dory2_json_skip_ws(p, tens_e);
            if (p >= tens_e || *p == '}') break;
            dory2_fitq_tensor_t t;
            memset(&t, 0, sizeof(t));
            t.sign_in_idx = -1;
            t.rot_in = 1u;
            t.rot_out = 1u;
            t.unit = 1.0f;
            if (!dory2_json_parse_string(&p, tens_e, t.name, sizeof(t.name), NULL)) { st = DORY2_ERR_FORMAT; goto fail; }
            p = dory2_json_skip_ws(p, tens_e);
            if (p >= tens_e || *p != ':') { st = DORY2_ERR_FORMAT; goto fail; }
            ++p; p = dory2_json_skip_ws(p, tens_e);
            const char *rs = p;
            if (!dory2_json_skip_value(&p, tens_e)) { st = DORY2_ERR_FORMAT; goto fail; }
            const char *re = p;

            const char *ks = NULL, *ke = NULL;
            char kind_s[32] = "";
            if (!find_obj_member_span(rs, re, "kind", &ks, &ke)) { st = DORY2_ERR_FORMAT; goto fail; }
            { const char *kp = ks; if (!dory2_json_parse_string(&kp, ke, kind_s, sizeof(kind_s), NULL)) { st = DORY2_ERR_FORMAT; goto fail; } }
            if (strcmp(kind_s, "packed") == 0)         t.kind = DORY2_FITQ_KIND_PACKED;
            else if (strcmp(kind_s, "plain8") == 0)    { t.kind = DORY2_FITQ_KIND_PLAIN8; t.code = DORY2_FITQ_CODE_PLAIN8; }
            else if (strcmp(kind_s, "int8row") == 0)   { t.kind = DORY2_FITQ_KIND_INT8ROW; t.code = DORY2_FITQ_CODE_INT8ROW; }
            else if (strcmp(kind_s, "packedrow") == 0) t.kind = DORY2_FITQ_KIND_PACKEDROW;
            else if (strcmp(kind_s, "exact") == 0)     t.kind = DORY2_FITQ_KIND_EXACT;
            else if (strcmp(kind_s, "signs") == 0)     t.kind = DORY2_FITQ_KIND_SIGNS;
            else {
                fprintf(stderr, "[dory2_fitq] ERROR: unsupported kind %s for %s\n", kind_s, t.name);
                st = DORY2_ERR_UNSUPPORTED; goto fail;
            }

            if (find_obj_member_span(rs, re, "layer", &ks, &ke)) {
                int64_t lv = 0; const char *lp = ks;
                if (!dory2_json_parse_i64(&lp, ke, &lv)) { st = DORY2_ERR_FORMAT; goto fail; }
                t.layer = (int32_t)lv;
            }
            if (find_obj_member_span(rs, re, "role", &ks, &ke)) {
                const char *rp = ks; (void)dory2_json_parse_string(&rp, ke, t.role, sizeof(t.role), NULL);
            }
            if (!find_obj_member_span(rs, re, "shard", &ks, &ke)) { st = DORY2_ERR_FORMAT; goto fail; }
            {
                int64_t sv = 0; const char *sp = ks;
                if (!dory2_json_parse_i64(&sp, ke, &sv) || sv < 0 || (uint64_t)sv >= f->n_shards) { st = DORY2_ERR_FORMAT; goto fail; }
                t.shard_idx = (uint32_t)sv;
            }
            if (!find_obj_member_span(rs, re, "shape", &ks, &ke)) { st = DORY2_ERR_FORMAT; goto fail; }
            {
                const char *sp = dory2_json_skip_ws(ks, ke);
                if (sp >= ke || *sp != '[') { st = DORY2_ERR_FORMAT; goto fail; }
                ++sp;
                while (sp < ke) {
                    sp = dory2_json_skip_ws(sp, ke);
                    if (sp < ke && *sp == ']') break;
                    int64_t dv = 0;
                    if (!dory2_json_parse_i64(&sp, ke, &dv) || dv < 0) { st = DORY2_ERR_FORMAT; goto fail; }
                    if (t.n_dims < 4u) t.shape[t.n_dims++] = (uint64_t)dv;
                    sp = dory2_json_skip_ws(sp, ke);
                    if (sp < ke && *sp == ',') ++sp;
                }
            }

            if (t.kind == DORY2_FITQ_KIND_PACKED || t.kind == DORY2_FITQ_KIND_PACKEDROW) {
                char cname[32] = "";
                if (!find_obj_member_span(rs, re, "code", &ks, &ke)) { st = DORY2_ERR_FORMAT; goto fail; }
                { const char *cp = ks; if (!dory2_json_parse_string(&cp, ke, cname, sizeof(cname), NULL)) { st = DORY2_ERR_FORMAT; goto fail; } }
                if (dory2_fitq_is_legacy_v1_code(cname)) {
                    fprintf(stderr, "[dory2_fitq] ERROR: legacy FITQ 1.0 code %s refused in v2 (%s)\n", cname, t.name);
                    st = DORY2_ERR_UNSUPPORTED; goto fail;
                }
                t.code = dory2_fitq_parse_code(cname);
                if (t.code == DORY2_FITQ_CODE_NONE || t.code >= DORY2_FITQ_CODE_PLAIN8) {
                    fprintf(stderr, "[dory2_fitq] ERROR: unknown v2 code %s (%s)\n", cname, t.name);
                    st = DORY2_ERR_UNSUPPORTED; goto fail;
                }
                if (t.kind == DORY2_FITQ_KIND_PACKED) {
                    char to[32] = "";
                    if (!find_obj_member_span(rs, re, "tile_order", &ks, &ke)) { st = DORY2_ERR_FORMAT; goto fail; }
                    const char *tp = ks;
                    if (!dory2_json_parse_string(&tp, ke, to, sizeof(to), NULL) || strcmp(to, "input_major") != 0) {
                        st = DORY2_ERR_FORMAT; goto fail;
                    }
                }
                if (!find_obj_member_span(rs, re, "unit", &ks, &ke)) { st = DORY2_ERR_FORMAT; goto fail; }
                {
                    double ud = 0.0; const char *up = ks;
                    if (!dory2_json_parse_f64(&up, ke, &ud) || !isfinite(ud) || ud <= 0.0) { st = DORY2_ERR_FORMAT; goto fail; }
                    t.unit = (float)ud;
                    memcpy(&t.unit_bits, &t.unit, 4u);
                }
            }
            if (t.kind == DORY2_FITQ_KIND_PACKED || t.kind == DORY2_FITQ_KIND_PLAIN8) {
                if (t.n_dims != 2u || t.shape[0] < 16u || t.shape[1] < 16u ||
                    (t.shape[0] % 16u) != 0u || (t.shape[1] % 16u) != 0u) { st = DORY2_ERR_FORMAT; goto fail; }
                int64_t ri = 1, ro = 1;
                if (!find_obj_member_span(rs, re, "rot_in", &ks, &ke)) { st = DORY2_ERR_FORMAT; goto fail; }
                { const char *rp = ks; if (!dory2_json_parse_i64(&rp, ke, &ri) || !is_pow2_u64((uint64_t)ri) || (t.shape[1] % (uint64_t)ri) != 0u) { st = DORY2_ERR_FORMAT; goto fail; } }
                if (!find_obj_member_span(rs, re, "rot_out", &ks, &ke)) { st = DORY2_ERR_FORMAT; goto fail; }
                { const char *rp = ks; if (!dory2_json_parse_i64(&rp, ke, &ro) || !is_pow2_u64((uint64_t)ro) || (t.shape[0] % (uint64_t)ro) != 0u) { st = DORY2_ERR_FORMAT; goto fail; } }
                t.rot_in = (uint32_t)ri;
                t.rot_out = (uint32_t)ro;
                if (!find_obj_member_span(rs, re, "sign_in", &ks, &ke)) { st = DORY2_ERR_FORMAT; goto fail; }
                const char *sp = dory2_json_skip_ws(ks, ke);
                if (ke - sp >= 4 && memcmp(sp, "null", 4u) == 0) {
                    if (t.rot_in != 1u) { st = DORY2_ERR_FORMAT; goto fail; }
                } else {
                    if (t.rot_in == 1u) { st = DORY2_ERR_FORMAT; goto fail; }
                    if (!dory2_json_parse_string(&sp, ke, t.sign_in_name, sizeof(t.sign_in_name), NULL)) { st = DORY2_ERR_FORMAT; goto fail; }
                }
            } else if (t.kind == DORY2_FITQ_KIND_EXACT) {
                char dt_s[32] = "";
                if (!find_obj_member_span(rs, re, "dtype", &ks, &ke)) { st = DORY2_ERR_FORMAT; goto fail; }
                const char *dp = ks;
                if (!dory2_json_parse_string(&dp, ke, dt_s, sizeof(dt_s), NULL)) { st = DORY2_ERR_FORMAT; goto fail; }
                uint32_t isz = 0u;
                t.exact_dtype = parse_exact_dtype(dt_s, &isz);
                if (t.exact_dtype == DORY2_TYPE_COUNT || isz == 0u) { st = DORY2_ERR_UNSUPPORTED; goto fail; }
            } else if (t.kind == DORY2_FITQ_KIND_SIGNS) {
                int64_t nv = 0, bv = 0;
                if (!find_obj_member_span(rs, re, "n", &ks, &ke)) { st = DORY2_ERR_FORMAT; goto fail; }
                { const char *np = ks; if (!dory2_json_parse_i64(&np, ke, &nv) || nv < 1) { st = DORY2_ERR_FORMAT; goto fail; } }
                if (!find_obj_member_span(rs, re, "block", &ks, &ke)) { st = DORY2_ERR_FORMAT; goto fail; }
                { const char *bp = ks; if (!dory2_json_parse_i64(&bp, ke, &bv) || !is_pow2_u64((uint64_t)bv) || ((uint64_t)nv % (uint64_t)bv) != 0u) { st = DORY2_ERR_FORMAT; goto fail; } }
                t.signs_n = (uint32_t)nv;
                t.signs_block = (uint32_t)bv;
            }

            /* Resolve physical parts from shard header */
            const char *ps = NULL, *pe = NULL;
            if (!find_obj_member_span(rs, re, "parts", &ps, &pe)) { st = DORY2_ERR_FORMAT; goto fail; }
            const char *pp = dory2_json_skip_ws(ps, pe);
            if (pp >= pe || *pp != '{') { st = DORY2_ERR_FORMAT; goto fail; }
            ++pp;
            const d2_st_hdr_index_t *hi = &shard_hdrs[t.shard_idx];
            uint64_t doff = f->shards[t.shard_idx].data_offset;
            while (pp < pe) {
                pp = dory2_json_skip_ws(pp, pe);
                if (pp >= pe || *pp == '}') break;
                char pn[32] = "", stn[192] = "";
                if (!dory2_json_parse_string(&pp, pe, pn, sizeof(pn), NULL)) { st = DORY2_ERR_FORMAT; goto fail; }
                pp = dory2_json_skip_ws(pp, pe);
                if (pp >= pe || *pp != ':') { st = DORY2_ERR_FORMAT; goto fail; }
                ++pp; pp = dory2_json_skip_ws(pp, pe);
                if (!dory2_json_parse_string(&pp, pe, stn, sizeof(stn), NULL)) { st = DORY2_ERR_FORMAT; goto fail; }
                const d2_st_entry_t *ent = st_hdr_find(hi, stn);
                if (!ent) {
                    fprintf(stderr, "[dory2_fitq] ERROR: part %s (%s) missing in shard %u\n", pn, stn, t.shard_idx);
                    st = DORY2_ERR_FORMAT; goto fail;
                }
                dory2_fitq_part_t part = { true, t.shard_idx, doff + ent->off0, ent->off1 - ent->off0 };
                if (strcmp(pn, "streams") == 0)        t.p_streams = part;
                else if (strcmp(pn, "u8") == 0)        t.p_u8 = part;
                else if (strcmp(pn, "s_row") == 0)     t.p_s_row = part;
                else if (strcmp(pn, "scale") == 0)     t.p_scale = part;
                else if (strcmp(pn, "out_signs") == 0) t.p_out_signs = part;
                else if (strcmp(pn, "data") == 0)      t.p_data = part;
                else if (strcmp(pn, "bits") == 0)      t.p_bits = part;
                else { st = DORY2_ERR_FORMAT; goto fail; }
                pp = dory2_json_skip_ws(pp, pe);
                if (pp < pe && *pp == ',') ++pp;
            }

            /* Validate expected part presence and byte counts */
            if (t.kind == DORY2_FITQ_KIND_PACKED) {
                const dory2_fitq_code_info_t *ci = dory2_fitq_code_info(t.code);
                uint64_t exp_st = (t.shape[0] / 16u) * (t.shape[1] / 16u) * (uint64_t)ci->W * 4u;
                if (!t.p_streams.present || t.p_streams.n_bytes != exp_st) { st = DORY2_ERR_FORMAT; goto fail; }
                if (!t.p_s_row.present || t.p_s_row.n_bytes != t.shape[0] * 4u) { st = DORY2_ERR_FORMAT; goto fail; }
                if (t.rot_out > 1u && (!t.p_out_signs.present || t.p_out_signs.n_bytes != ((t.shape[0] + 31u) / 32u) * 4u)) {
                    st = DORY2_ERR_FORMAT; goto fail;
                }
            } else if (t.kind == DORY2_FITQ_KIND_PLAIN8) {
                if (!t.p_u8.present || t.p_u8.n_bytes != t.shape[0] * t.shape[1]) { st = DORY2_ERR_FORMAT; goto fail; }
                if (!t.p_s_row.present || t.p_s_row.n_bytes != t.shape[0] * 4u) { st = DORY2_ERR_FORMAT; goto fail; }
                if (t.rot_out > 1u && (!t.p_out_signs.present || t.p_out_signs.n_bytes != ((t.shape[0] + 31u) / 32u) * 4u)) {
                    st = DORY2_ERR_FORMAT; goto fail;
                }
            } else if (t.kind == DORY2_FITQ_KIND_INT8ROW) {
                if (t.n_dims != 2u || !t.p_u8.present || !t.p_scale.present ||
                    t.p_u8.n_bytes != t.shape[0] * t.shape[1] || t.p_scale.n_bytes != t.shape[0] * 2u) {
                    st = DORY2_ERR_FORMAT; goto fail;
                }
            } else if (t.kind == DORY2_FITQ_KIND_PACKEDROW) {
                const dory2_fitq_code_info_t *ci = dory2_fitq_code_info(t.code);
                uint64_t exp_st = t.shape[0] * (uint64_t)dory2_fitq_row_words((uint32_t)t.shape[1], ci) * 4u;
                if (t.n_dims != 2u || !t.p_streams.present || !t.p_scale.present ||
                    t.p_streams.n_bytes != exp_st || t.p_scale.n_bytes != t.shape[0] * 2u) {
                    st = DORY2_ERR_FORMAT; goto fail;
                }
            } else if (t.kind == DORY2_FITQ_KIND_EXACT) {
                if (!t.p_data.present || t.p_data.n_bytes == 0u) { st = DORY2_ERR_FORMAT; goto fail; }
            } else if (t.kind == DORY2_FITQ_KIND_SIGNS) {
                if (!t.p_bits.present || t.p_bits.n_bytes != ((uint64_t)(t.signs_n + 31u) / 32u) * 4u) {
                    st = DORY2_ERR_FORMAT; goto fail;
                }
            }

            if (f->n_tensors == f->cap_tensors) {
                size_t nc = f->cap_tensors ? f->cap_tensors * 2u : 1024u;
                dory2_fitq_tensor_t *nt = (dory2_fitq_tensor_t *)realloc(f->tensors, nc * sizeof(*nt));
                if (!nt) { st = DORY2_ERR_NOMEM; goto fail; }
                f->tensors = nt;
                f->cap_tensors = nc;
            }
            f->tensors[f->n_tensors++] = t;
            p = dory2_json_skip_ws(p, tens_e);
            if (p < tens_e && *p == ',') ++p;
        }
    }

    build_name_map(f);

    /* Record tensor_sha256 entries */
    {
        const char *p = dory2_json_skip_ws(tsha_s, tsha_e);
        if (p >= tsha_e || *p != '{') { st = DORY2_ERR_FORMAT; goto fail; }
        ++p;
        size_t seen = 0u;
        while (p < tsha_e) {
            p = dory2_json_skip_ws(p, tsha_e);
            if (p >= tsha_e || *p == '}') break;
            char tn[160] = "", hx[72] = "";
            if (!dory2_json_parse_string(&p, tsha_e, tn, sizeof(tn), NULL)) { st = DORY2_ERR_FORMAT; goto fail; }
            p = dory2_json_skip_ws(p, tsha_e);
            if (p >= tsha_e || *p != ':') { st = DORY2_ERR_FORMAT; goto fail; }
            ++p; p = dory2_json_skip_ws(p, tsha_e);
            if (!dory2_json_parse_string(&p, tsha_e, hx, sizeof(hx), NULL) || !is_hex64_lower(hx, strlen(hx))) {
                st = DORY2_ERR_FORMAT; goto fail;
            }
            int32_t idx = find_tensor_idx(f, tn);
            if (idx < 0) { st = DORY2_ERR_FORMAT; goto fail; }
            memcpy(f->tensors[idx].tensor_sha256, hx, 65u);
            ++seen;
            p = dory2_json_skip_ws(p, tsha_e);
            if (p < tsha_e && *p == ',') ++p;
        }
        if (seen != f->n_tensors) { st = DORY2_ERR_FORMAT; goto fail; }
    }

    /* Resolve sign_in links & validate dimensions */
    for (size_t i = 0u; i < f->n_tensors; ++i) {
        dory2_fitq_tensor_t *t = &f->tensors[i];
        if (t->sign_in_name[0]) {
            int32_t sidx = find_tensor_idx(f, t->sign_in_name);
            if (sidx < 0 || f->tensors[sidx].kind != DORY2_FITQ_KIND_SIGNS ||
                f->tensors[sidx].signs_n != t->shape[1] || f->tensors[sidx].signs_block != t->rot_in) {
                fprintf(stderr, "[dory2_fitq] ERROR: invalid sign_in %s for %s\n", t->sign_in_name, t->name);
                st = DORY2_ERR_FORMAT; goto fail;
            }
            t->sign_in_idx = sidx;
        }
    }

    for (uint32_t si = 0u; si < f->n_shards; ++si) st_hdr_free(&shard_hdrs[si]);
    free(shard_hdrs);
    free(mtxt);
    *out_f = f;
    return DORY2_OK;

fail:
    if (shard_hdrs) {
        for (uint32_t si = 0u; si < f->n_shards; ++si) st_hdr_free(&shard_hdrs[si]);
        free(shard_hdrs);
    }
    free(mtxt);
    dory2_fitq_close(f);
    return st;
}

void dory2_fitq_close(dory2_fitq_file_t *f) {
    if (!f) return;
    for (uint32_t i = 0u; i < f->n_shards; ++i) {
        if (f->shards[i].base && f->shards[i].file_size > 0u) {
            munmap(f->shards[i].base, f->shards[i].file_size);
        }
        if (f->shards[i].fd >= 0) close(f->shards[i].fd);
    }
    free(f->name_map);
    free(f->tensors);
    free(f);
}

dory2_status_t dory2_fitq_verify_all_hashes(const dory2_fitq_file_t *f) {
    if (!f) return DORY2_ERR_INVALID_ARG;
    for (uint32_t si = 0u; si < f->n_shards; ++si) {
        dory2_sha256_t h;
        char hex[65];
        dory2_sha256_compute(f->shards[si].base, f->shards[si].file_size, &h);
        dory2_sha256_hex(&h, hex);
        if (strcmp(hex, f->shards[si].sha256) != 0) return DORY2_ERR_FORMAT;
    }
    /* Per-tensor sorted part-name concatenation hash */
    for (size_t i = 0u; i < f->n_tensors; ++i) {
        const dory2_fitq_tensor_t *t = &f->tensors[i];
        /* Sorted logical part names per kind:
         * exact: [data]; signs: [bits]; int8row: [scale, u8]; packedrow: [scale, streams];
         * packed: [out_signs?, s_row, streams]; plain8: [out_signs?, s_row, u8]. */
        const dory2_fitq_part_t *parts[3];
        size_t np = 0u;
        if (t->kind == DORY2_FITQ_KIND_EXACT)           { parts[np++] = &t->p_data; }
        else if (t->kind == DORY2_FITQ_KIND_SIGNS)      { parts[np++] = &t->p_bits; }
        else if (t->kind == DORY2_FITQ_KIND_INT8ROW)    { parts[np++] = &t->p_scale; parts[np++] = &t->p_u8; }
        else if (t->kind == DORY2_FITQ_KIND_PACKEDROW)  { parts[np++] = &t->p_scale; parts[np++] = &t->p_streams; }
        else if (t->kind == DORY2_FITQ_KIND_PACKED) {
            if (t->p_out_signs.present) parts[np++] = &t->p_out_signs;
            parts[np++] = &t->p_s_row;
            parts[np++] = &t->p_streams;
        } else if (t->kind == DORY2_FITQ_KIND_PLAIN8) {
            if (t->p_out_signs.present) parts[np++] = &t->p_out_signs;
            parts[np++] = &t->p_s_row;
            parts[np++] = &t->p_u8;
        }
        size_t tot = 0u;
        for (size_t k = 0u; k < np; ++k) tot += (size_t)parts[k]->n_bytes;
        dory2_sha256_t h;
        char hex[65];
        if (np == 1u) {
            dory2_sha256_compute(dory2_fitq_part_ptr(f, parts[0]), tot, &h);
        } else {
            uint8_t *cat = (uint8_t *)malloc(tot);
            if (!cat) return DORY2_ERR_NOMEM;
            size_t off = 0u;
            for (size_t k = 0u; k < np; ++k) {
                memcpy(cat + off, dory2_fitq_part_ptr(f, parts[k]), (size_t)parts[k]->n_bytes);
                off += (size_t)parts[k]->n_bytes;
            }
            dory2_sha256_compute(cat, tot, &h);
            free(cat);
        }
        dory2_sha256_hex(&h, hex);
        if (strcmp(hex, t->tensor_sha256) != 0) return DORY2_ERR_FORMAT;
    }
    return DORY2_OK;
}

/* ---------- Pure-C11 CPU Reference Decoder (FORMAT.md §2 & §3) ---------- */

static uint32_t extract_window_msb(const uint32_t *cw, uint32_t wc, uint32_t B,
                                   uint32_t t, uint32_t kS_c, uint32_t L) {
    int64_t raw = ((int64_t)(t + 1u) * (int64_t)kS_c - (int64_t)L) % (int64_t)B;
    if (raw < 0) raw += (int64_t)B;
    uint32_t s0 = (uint32_t)raw;
    if (B == 32u * wc) {
        uint32_t j = s0 >> 5;
        uint32_t off = s0 & 31u;
        uint64_t hi = (uint64_t)cw[j];
        uint64_t lo = (uint64_t)cw[(j + 1u == wc) ? 0u : (j + 1u)];
        uint64_t comb = (hi << 32) | lo;
        uint64_t mask = (L == 32u) ? UINT64_C(0xFFFFFFFF) : ((UINT64_C(1) << L) - 1u);
        return (uint32_t)((comb >> (64u - off - L)) & mask);
    }
    uint32_t state = 0u;
    for (uint32_t b = 0u; b < L; ++b) {
        uint32_t bp = s0 + b;
        if (bp >= B) bp -= B;
        uint32_t bit = (cw[bp >> 5] >> (31u - (bp & 31u))) & 1u;
        state = (state << 1) | bit;
    }
    return state;
}

static uint32_t extract_fine_word(const uint32_t *wf, uint32_t t, uint32_t f_bits) {
    if (f_bits == 1u) return (wf[t >> 3] >> (t & 7u)) & 0x01010101u;
    if (f_bits == 2u) return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    if (f_bits == 4u) return (wf[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
    if (f_bits == 3u) {
        uint32_t g = t >> 3, s = t & 7u;
        const uint32_t *u = wf + 3u * g;
        switch (s) {
            case 0: return u[0] & 0x07070707u;
            case 1: return (u[0] >> 3) & 0x07070707u;
            case 2: return u[1] & 0x07070707u;
            case 3: return (u[1] >> 3) & 0x07070707u;
            case 4: return u[2] & 0x07070707u;
            case 5: return (u[2] >> 3) & 0x07070707u;
            case 6: return ((u[0] >> 6) & 0x03030303u) | ((u[1] >> 4) & 0x04040404u);
            default:return ((u[1] >> 7) & 0x01010101u) | ((u[2] >> 5) & 0x06060606u);
        }
    }
    return 0u;
}

dory2_status_t dory2_fitq_decode_ring_cpu(
    const uint32_t *words, uint32_t nvals, dory2_fitq_code_t code, uint8_t *out_q)
{
    if (!words || !out_q || nvals == 0u || nvals > 256u || (nvals & 31u) != 0u) return DORY2_ERR_INVALID_ARG;
    const dory2_fitq_code_info_t *ci = dory2_fitq_code_info(code);
    if (ci->family == DORY2_FITQ_FAM_NONE) return DORY2_ERR_INVALID_ARG;
    if (ci->V == 16u && (nvals % 64u) != 0u) return DORY2_ERR_INVALID_ARG;
    uint32_t ns = nvals / ci->V;
    if ((ns & 3u) != 0u || ns * ci->kS_c < ci->L) return DORY2_ERR_INVALID_ARG;

    uint32_t wc = 0u, wf_cnt = 0u;
    dory2_fitq_ring_words(ns, ci, &wc, &wf_cnt);
    const uint32_t *wf = words + wc;
    uint32_t B = ns * ci->kS_c;
    uint32_t nq = ci->V / 4u;

    for (uint32_t t = 0u; t < ns; ++t) {
        uint32_t s = extract_window_msb(words, wc, B, t, ci->kS_c, ci->L);
        uint32_t ph = t & 3u;
        uint32_t A = s * k_fitq_k0[ph];
        uint32_t Bw = s * k_fitq_k1[ph];
        uint32_t fw = (ci->f_bits > 0u) ? extract_fine_word(wf, t, ci->f_bits) : 0u;

        for (uint32_t qi = 0u; qi < nq; ++qi) {
            uint32_t cw = 0u;
            switch (ci->family) {
                case DORY2_FITQ_FAM_V16_LIN:
                    cw = (A >> (2u * qi)) & 0x03030303u;
                    break;
                case DORY2_FITQ_FAM_V16_TERN: {
                    uint32_t S = A - ((A >> 1) & 0x55555555u);
                    cw = (S >> (2u * qi)) & 0x03030303u;
                    break;
                }
                case DORY2_FITQ_FAM_U4_V8:
                    cw = (qi == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
                    break;
                case DORY2_FITQ_FAM_Q2: {
                    uint32_t X = (qi == 0u) ? A : Bw;
                    cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
                    break;
                }
                case DORY2_FITQ_FAM_Q3:
                    cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
                    break;
                case DORY2_FITQ_FAM_Q4:
                    cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
                    break;
                default:
                    return DORY2_ERR_INVALID_ARG;
            }
            for (uint32_t e = 0u; e < 4u; ++e) {
                uint32_t cv = (cw >> (8u * e)) & 0xFFu;
                uint32_t qv = (ci->f_bits > 0u)
                            ? (ci->sc * cv + ci->delta * ((fw >> (8u * e)) & 0xFFu))
                            : cv;
                out_q[t * ci->V + 4u * qi + e] = (uint8_t)qv;
            }
        }
    }
    return DORY2_OK;
}

static void fwht_block_f32(float *x, uint32_t b) {
    for (uint32_t h = 1u; h < b; h <<= 1) {
        for (uint32_t i = 0u; i < b; i += (h << 1)) {
            for (uint32_t j = 0u; j < h; ++j) {
                float u = x[i + j];
                float v = x[i + j + h];
                x[i + j]     = u + v;
                x[i + j + h] = u - v;
            }
        }
    }
    float inv = 1.0f / sqrtf((float)b);
    for (uint32_t i = 0u; i < b; ++i) x[i] *= inv;
}

void dory2_fitq_fwht_f32_cpu(
    float *x, uint32_t dim, uint32_t block_size, const uint32_t *signs, bool is_output)
{
    if (!x || block_size <= 1u || dim == 0u) return;
    if (!is_output && signs) {
        for (uint32_t i = 0u; i < dim; ++i) {
            if ((signs[i >> 5] >> (i & 31u)) & 1u) x[i] = -x[i];
        }
    }
    for (uint32_t off = 0u; off < dim; off += block_size) {
        fwht_block_f32(x + off, block_size);
    }
    if (is_output && signs) {
        for (uint32_t i = 0u; i < dim; ++i) {
            if ((signs[i >> 5] >> (i & 31u)) & 1u) x[i] = -x[i];
        }
    }
}

void dory2_fitq_quant_a8_cpu(
    const float *x_rot, uint32_t K, uint32_t a8_block_size,
    int8_t *out_a, float *out_scale, float *out_sum_a)
{
    uint32_t bs = (a8_block_size == 0u || a8_block_size > K) ? K : a8_block_size;
    uint32_t nb = K / bs;
    for (uint32_t b = 0u; b < nb; ++b) {
        const float *xb = x_rot + (size_t)b * bs;
        int8_t *ab = out_a + (size_t)b * bs;
        float amax = 1e-8f;
        for (uint32_t i = 0u; i < bs; ++i) {
            float av = fabsf(xb[i]);
            if (av > amax) amax = av;
        }
        float s_inv = 127.0f / amax;
        int32_t sa = 0;
        for (uint32_t i = 0u; i < bs; ++i) {
            float qf = rintf(xb[i] * s_inv);
            if (qf < -127.0f) qf = -127.0f;
            if (qf >  127.0f) qf =  127.0f;
            int8_t qi = (int8_t)qf;
            ab[i] = qi;
            sa += (int32_t)qi;
        }
        out_scale[b] = amax / 127.0f;
        out_sum_a[b] = (float)sa;
    }
}

dory2_status_t dory2_fitq_matvec_cpu(
    const dory2_fitq_file_t *f, const dory2_fitq_tensor_t *t,
    const float *x, bool use_a8, float *out_y)
{
    if (!f || !t || !x || !out_y) return DORY2_ERR_INVALID_ARG;
    if (t->kind != DORY2_FITQ_KIND_PACKED && t->kind != DORY2_FITQ_KIND_PLAIN8) return DORY2_ERR_UNSUPPORTED;
    const uint32_t N = (uint32_t)t->shape[0];
    const uint32_t K = (uint32_t)t->shape[1];

    float *x_rot = (float *)malloc((size_t)K * sizeof(float));
    if (!x_rot) return DORY2_ERR_NOMEM;
    memcpy(x_rot, x, (size_t)K * sizeof(float));
    if (t->rot_in > 1u && t->sign_in_idx >= 0) {
        const uint32_t *sin_bits = (const uint32_t *)dory2_fitq_part_ptr(f, &f->tensors[t->sign_in_idx].p_bits);
        dory2_fitq_fwht_f32_cpu(x_rot, K, t->rot_in, sin_bits, false);
    }

    const float *s_row = (const float *)dory2_fitq_part_ptr(f, &t->p_s_row);
    uint32_t bs = (f->a8_block_size == 0u || f->a8_block_size > K) ? K : f->a8_block_size;
    while ((K % bs) != 0u && bs > 1u) bs >>= 1;
    uint32_t nb = K / bs;

    int8_t *a8 = NULL;
    float *asc = NULL, *asum = NULL;
    float s_sum_a_tot = 0.0f;
    if (use_a8 && t->rot_in > 1u) {
        a8 = (int8_t *)malloc((size_t)K);
        asc = (float *)malloc((size_t)nb * sizeof(float));
        asum = (float *)malloc((size_t)nb * sizeof(float));
        if (!a8 || !asc || !asum) { free(x_rot); free(a8); free(asc); free(asum); return DORY2_ERR_NOMEM; }
        dory2_fitq_quant_a8_cpu(x_rot, K, bs, a8, asc, asum);
        for (uint32_t b = 0u; b < nb; ++b) s_sum_a_tot += asc[b] * asum[b];
    }

    memset(out_y, 0, (size_t)N * sizeof(float));
    if (t->kind == DORY2_FITQ_KIND_PLAIN8) {
        const uint8_t *q = (const uint8_t *)dory2_fitq_part_ptr(f, &t->p_u8);
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t *qr = q + (size_t)r * K;
            if (a8) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    int32_t dot = 0;
                    for (uint32_t i = 0u; i < bs; ++i) dot += ((int32_t)qr[b * bs + i] - 128) * (int32_t)a8[b * bs + i];
                    acc += asc[b] * (float)dot;
                }
                out_y[r] = s_row[r] * acc;
            } else {
                float acc = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) acc += ((float)qr[k] - 128.0f) * x_rot[k];
                out_y[r] = s_row[r] * acc;
            }
        }
    } else {
        const dory2_fitq_code_info_t *ci = dory2_fitq_code_info(t->code);
        const uint32_t *streams = (const uint32_t *)dory2_fitq_part_ptr(f, &t->p_streams);
        const uint32_t n_tiles = N / 16u;
        const uint32_t k_tiles = K / 16u;
        uint8_t tile_q[256];
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            uint32_t blk = (kt * 16u) / bs;
            for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
                const uint32_t *tw = streams + ((size_t)kt * n_tiles + nt) * ci->W;
                (void)dory2_fitq_decode_ring_cpu(tw, 256u, t->code, tile_q);
                for (uint32_t lr = 0u; lr < 16u; ++lr) {
                    uint32_t r = nt * 16u + lr;
                    if (a8) {
                        int32_t dot = 0;
                        for (uint32_t lc = 0u; lc < 16u; ++lc) {
                            dot += (int32_t)tile_q[lr * 16u + lc] * (int32_t)a8[kt * 16u + lc];
                        }
                        out_y[r] += asc[blk] * (float)dot;
                    } else {
                        float dot = 0.0f;
                        for (uint32_t lc = 0u; lc < 16u; ++lc) {
                            dot += ((float)tile_q[lr * 16u + lc] - ci->centre) * x_rot[kt * 16u + lc];
                        }
                        out_y[r] += dot;
                    }
                }
            }
        }
        for (uint32_t r = 0u; r < N; ++r) {
            if (a8) {
                out_y[r] = s_row[r] * t->unit * (out_y[r] - ci->centre * s_sum_a_tot);
            } else {
                out_y[r] = s_row[r] * t->unit * out_y[r];
            }
        }
    }

    if (t->rot_out > 1u && t->p_out_signs.present) {
        const uint32_t *sout_bits = (const uint32_t *)dory2_fitq_part_ptr(f, &t->p_out_signs);
        dory2_fitq_fwht_f32_cpu(out_y, N, t->rot_out, sout_bits, true);
    }

    free(x_rot); free(a8); free(asc); free(asum);
    return DORY2_OK;
}
