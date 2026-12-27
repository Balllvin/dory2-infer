#include "dory2_model_pack.h"
#include "dory2_unicode_tbl.h"

#include <stdlib.h>
#include <string.h>

/* --------------------------------------------------------------------------
 * Pure-C Pixtral / Tekken Byte-Level BPE Tokenizer (O(N log N) heap BPE)
 *   - Supports all 1,000+ added/special tokens (no 128-entry cap) with O(1)
 *     first-byte bucket dispatch.
 *   - Implements exact Dory 2.0 Pixtral/Tekken Unicode regex pre-tokenization:
 *       [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
 *       |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
 *       |\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
 *   - Uses doubly-linked list + min-heap for O(N log N) merge execution.
 *   - Decodes 1/2/3/4-byte UTF-8 sequences safely.
 * -------------------------------------------------------------------------- */

typedef struct tok_piece {
    char    *str;
    uint32_t len;
    int32_t  type; /* 1=normal, 3=control/special, 4=user-defined */
} tok_piece_t;

typedef struct str_slot { uint64_t hash; int32_t id; } str_slot_t;
typedef struct merge_slot { uint64_t key; uint32_t rank; } merge_slot_t;

struct dory2_tokenizer {
    uint32_t      n_vocab;
    tok_piece_t  *vocab;
    str_slot_t   *tok_map;
    uint32_t      tok_map_mask;
    merge_slot_t *merge_map;
    uint32_t      merge_map_mask;
    int32_t      *special_ids;
    uint32_t      n_special;
    int32_t       sp_head[256];
    int32_t      *sp_next;
    char         *chat_template;
    dory2_token_t bos_id, eos_id, pad_id;
    char          byte_enc[256][4];
    uint8_t       byte_enc_len[256];
    int16_t       cp_to_byte[512];
};

static uint64_t fnv1a(const char *s, size_t n) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0u; i < n; ++i) { h ^= (uint8_t)s[i]; h *= UINT64_C(1099511628211); }
    return h ? h : 1u;
}
static uint64_t mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static void init_gpt2_bytes(dory2_tokenizer_t *t) {
    for (int i = 0; i < 512; ++i) t->cp_to_byte[i] = -1;
    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        int cp = direct ? b : next_cp++;
        t->cp_to_byte[cp] = (int16_t)b;
        if (cp < 0x80) {
            t->byte_enc[b][0] = (char)cp;
            t->byte_enc_len[b] = 1u;
        } else {
            t->byte_enc[b][0] = (char)(0xC0u | (cp >> 6));
            t->byte_enc[b][1] = (char)(0x80u | (cp & 0x3Fu));
            t->byte_enc_len[b] = 2u;
        }
    }
}

static int32_t tok_find(const dory2_tokenizer_t *t, const char *s, size_t n) {
    uint64_t h = fnv1a(s, n);
    uint32_t idx = (uint32_t)h & t->tok_map_mask;
    for (;;) {
        int32_t id = t->tok_map[idx].id;
        if (id < 0) return -1;
        if (t->tok_map[idx].hash == h && t->vocab[id].len == (uint32_t)n &&
            (n == 0u || memcmp(t->vocab[id].str, s, n) == 0)) return id;
        idx = (idx + 1u) & t->tok_map_mask;
    }
}

static uint32_t merge_find(const dory2_tokenizer_t *t, int32_t a, int32_t b) {
    if (!t->merge_map) return UINT32_MAX;
    uint64_t k = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t idx = (uint32_t)mix64(k) & t->merge_map_mask;
    for (;;) {
        uint32_t r = t->merge_map[idx].rank;
        if (r == UINT32_MAX) return UINT32_MAX;
        if (t->merge_map[idx].key == k) return r;
        idx = (idx + 1u) & t->merge_map_mask;
    }
}

static const dory2_tokenizer_t *g_sort_tok = NULL;
static int cmp_sp_desc(const void *a, const void *b) {
    uint32_t la = g_sort_tok->vocab[*(const int32_t *)a].len;
    uint32_t lb = g_sort_tok->vocab[*(const int32_t *)b].len;
    return (la > lb) ? -1 : ((la < lb) ? 1 : 0);
}

dory2_status_t dory2_tokenizer_init_from_arrays(
    dory2_tokenizer_t **out_tok,
    const char *const *pieces, const uint32_t *lens, const int32_t *types, uint32_t n_vocab,
    const char *const *merges, uint32_t n_merges,
    const char *chat_template,
    dory2_token_t bos_id, dory2_token_t eos_id, dory2_token_t pad_id)
{
    if (!out_tok || !pieces || !lens || n_vocab == 0u) return DORY2_ERR_INVALID_ARG;
    *out_tok = NULL;
    dory2_tokenizer_t *t = (dory2_tokenizer_t *)calloc(1u, sizeof(*t));
    if (!t) return DORY2_ERR_NOMEM;
    init_gpt2_bytes(t);
    for (int i = 0; i < 256; ++i) t->sp_head[i] = -1;
    t->n_vocab = n_vocab; t->bos_id = bos_id; t->eos_id = eos_id; t->pad_id = pad_id;
    t->vocab = (tok_piece_t *)calloc(n_vocab, sizeof(tok_piece_t));
    uint32_t tcap = 64u; while (tcap < n_vocab * 2u) tcap <<= 1;
    t->tok_map = (str_slot_t *)malloc((size_t)tcap * sizeof(str_slot_t));
    t->special_ids = (int32_t *)malloc((size_t)n_vocab * sizeof(int32_t));
    if (!t->vocab || !t->tok_map || !t->special_ids) { dory2_tokenizer_destroy(t); return DORY2_ERR_NOMEM; }
    t->tok_map_mask = tcap - 1u;
    for (uint32_t i = 0u; i < tcap; ++i) { t->tok_map[i].hash = 0u; t->tok_map[i].id = -1; }

    for (uint32_t i = 0u; i < n_vocab; ++i) {
        t->vocab[i].len = lens[i];
        t->vocab[i].type = types ? types[i] : 1;
        t->vocab[i].str = (char *)malloc((size_t)lens[i] + 1u);
        if (!t->vocab[i].str) { dory2_tokenizer_destroy(t); return DORY2_ERR_NOMEM; }
        if (lens[i] > 0u) memcpy(t->vocab[i].str, pieces[i], lens[i]);
        t->vocab[i].str[lens[i]] = '\0';
        uint64_t h = fnv1a(t->vocab[i].str, lens[i]);
        uint32_t idx = (uint32_t)h & t->tok_map_mask;
        while (t->tok_map[idx].id >= 0) idx = (idx + 1u) & t->tok_map_mask;
        t->tok_map[idx].hash = h; t->tok_map[idx].id = (int32_t)i;
        if ((t->vocab[i].type == 3 || t->vocab[i].type == 4) && lens[i] > 0u) {
            t->special_ids[t->n_special++] = (int32_t)i;
        }
    }
    if (t->n_special > 0u) {
        /* Sort ascending? No, longest-first inside each first-byte bucket! */
        g_sort_tok = t;
        qsort(t->special_ids, t->n_special, sizeof(int32_t), cmp_sp_desc);
        g_sort_tok = NULL;
        t->sp_next = (int32_t *)malloc((size_t)t->n_special * sizeof(int32_t));
        if (!t->sp_next) { dory2_tokenizer_destroy(t); return DORY2_ERR_NOMEM; }
        /* Insert in reverse so each bucket head holds the longest token */
        for (int64_t k = (int64_t)t->n_special - 1; k >= 0; --k) {
            unsigned char fb = (unsigned char)t->vocab[t->special_ids[k]].str[0];
            t->sp_next[k] = t->sp_head[fb];
            t->sp_head[fb] = (int32_t)k;
        }
    }
    if (merges && n_merges > 0u) {
        uint32_t mcap = 64u; while (mcap < n_merges * 2u) mcap <<= 1;
        t->merge_map = (merge_slot_t *)malloc((size_t)mcap * sizeof(merge_slot_t));
        if (!t->merge_map) { dory2_tokenizer_destroy(t); return DORY2_ERR_NOMEM; }
        t->merge_map_mask = mcap - 1u;
        for (uint32_t i = 0u; i < mcap; ++i) { t->merge_map[i].key = 0u; t->merge_map[i].rank = UINT32_MAX; }
        for (uint32_t r = 0u; r < n_merges; ++r) {
            const char *m = merges[r];
            const char *sp = m ? strchr(m, ' ') : NULL;
            if (!sp) continue;
            int32_t a = tok_find(t, m, (size_t)(sp - m));
            int32_t b = tok_find(t, sp + 1, strlen(sp + 1));
            if (a < 0 || b < 0) continue;
            uint64_t k = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
            uint32_t idx = (uint32_t)mix64(k) & t->merge_map_mask;
            while (t->merge_map[idx].rank != UINT32_MAX && t->merge_map[idx].key != k) idx = (idx + 1u) & t->merge_map_mask;
            if (t->merge_map[idx].rank == UINT32_MAX) { t->merge_map[idx].key = k; t->merge_map[idx].rank = r; }
        }
    }
    if (chat_template) {
        size_t l = strlen(chat_template);
        t->chat_template = (char *)malloc(l + 1u);
        if (t->chat_template) memcpy(t->chat_template, chat_template, l + 1u);
    }
    *out_tok = t;
    return DORY2_OK;
}

dory2_status_t dory2_tokenizer_init_from_gguf(dory2_tokenizer_t **out_tok, const dory2_gguf_file_t *gf) {
    if (!out_tok || !gf) return DORY2_ERR_INVALID_ARG;
    const dory2_gguf_kv_t *kv_t = dory2_gguf_find_kv(gf, "tokenizer.ggml.tokens");
    if (!kv_t || kv_t->type != DORY2_GGUF_T_ARRAY || kv_t->arr_type != DORY2_GGUF_T_STRING || kv_t->arr_len == 0u) {
        return DORY2_ERR_FORMAT;
    }
    uint32_t n_vocab = (uint32_t)kv_t->arr_len;
    const char **pieces = (const char **)calloc(n_vocab, sizeof(char *));
    uint32_t *lens = (uint32_t *)calloc(n_vocab, sizeof(uint32_t));
    int32_t *types = (int32_t *)calloc(n_vocab, sizeof(int32_t));
    if (!pieces || !lens || !types) { free(pieces); free(lens); free(types); return DORY2_ERR_NOMEM; }

    const uint8_t *p = kv_t->raw_val + 12u;
    const uint8_t *end = kv_t->raw_val + kv_t->raw_bytes;
    for (uint32_t i = 0u; i < n_vocab; ++i) {
        uint64_t l = 0u;
        if ((size_t)(end - p) < 8u) { free(pieces); free(lens); free(types); return DORY2_ERR_FORMAT; }
        memcpy(&l, p, 8u); p += 8u;
        if (l > (uint64_t)(end - p)) { free(pieces); free(lens); free(types); return DORY2_ERR_FORMAT; }
        pieces[i] = (const char *)p; lens[i] = (uint32_t)l; p += l; types[i] = 1;
    }
    const dory2_gguf_kv_t *kv_ty = dory2_gguf_find_kv(gf, "tokenizer.ggml.token_type");
    if (kv_ty && kv_ty->type == DORY2_GGUF_T_ARRAY && kv_ty->arr_type == DORY2_GGUF_T_INT32 && kv_ty->arr_len == n_vocab) {
        memcpy(types, kv_ty->raw_val + 12u, (size_t)n_vocab * sizeof(int32_t));
    }
    char **merges = NULL; uint32_t n_merges = 0u;
    const dory2_gguf_kv_t *kv_m = dory2_gguf_find_kv(gf, "tokenizer.ggml.merges");
    if (kv_m && kv_m->type == DORY2_GGUF_T_ARRAY && kv_m->arr_type == DORY2_GGUF_T_STRING && kv_m->arr_len > 0u) {
        n_merges = (uint32_t)kv_m->arr_len;
        merges = (char **)calloc(n_merges, sizeof(char *));
        if (merges) {
            const uint8_t *mp = kv_m->raw_val + 12u, *mend = kv_m->raw_val + kv_m->raw_bytes;
            for (uint32_t i = 0u; i < n_merges; ++i) {
                uint64_t l = 0u;
                if ((size_t)(mend - mp) < 8u) break;
                memcpy(&l, mp, 8u); mp += 8u;
                if (l > (uint64_t)(mend - mp)) break;
                merges[i] = (char *)malloc((size_t)l + 1u);
                if (merges[i]) { memcpy(merges[i], mp, (size_t)l); merges[i][l] = '\0'; }
                mp += l;
            }
        }
    }
    dory2_gguf_str_t ct_s = { NULL, 0u }; char *ct = NULL;
    if (dory2_gguf_kv_str(gf, "tokenizer.chat_template", &ct_s)) {
        ct = (char *)malloc((size_t)ct_s.len + 1u);
        if (ct) { memcpy(ct, ct_s.ptr, (size_t)ct_s.len); ct[ct_s.len] = '\0'; }
    }
    uint32_t bos = 1u, eos = 11u, pad = 11u;
    (void)dory2_gguf_kv_u32(gf, "tokenizer.ggml.bos_token_id", &bos);
    (void)dory2_gguf_kv_u32(gf, "tokenizer.ggml.eos_token_id", &eos);
    (void)dory2_gguf_kv_u32(gf, "tokenizer.ggml.padding_token_id", &pad);

    dory2_status_t st = dory2_tokenizer_init_from_arrays(
        out_tok, pieces, lens, types, n_vocab, (const char *const *)merges, n_merges, ct,
        (dory2_token_t)bos, (dory2_token_t)eos, (dory2_token_t)pad);
    free(ct);
    if (merges) { for (uint32_t i = 0u; i < n_merges; ++i) free(merges[i]); free(merges); }
    free(pieces); free(lens); free(types);
    return st;
}

dory2_status_t dory2_tokenizer_init_from_json(
    dory2_tokenizer_t **out_tok, const char *json, size_t len, const char *ct,
    dory2_token_t bos, dory2_token_t eos, dory2_token_t pad)
{
    if (!out_tok || !json || len == 0u) return DORY2_ERR_INVALID_ARG;
    const char *p = dory2_json_skip_ws(json, json + len), *end = json + len;
    if (p >= end || *p != '{') return DORY2_ERR_FORMAT;
    ++p;

    uint32_t vcap = 131072u, n_vocab = 0u;
    char **pieces = (char **)calloc(vcap, sizeof(char *));
    uint32_t *lens = (uint32_t *)calloc(vcap, sizeof(uint32_t));
    int32_t *types = (int32_t *)calloc(vcap, sizeof(int32_t));
    char **merges = NULL; uint32_t mcap = 0u, n_merges = 0u;
    if (!pieces || !lens || !types) { free(pieces); free(lens); free(types); return DORY2_ERR_NOMEM; }

    uint32_t add_cap = 1024u, n_add = 0u;
    int32_t *add_ids = (int32_t *)calloc(add_cap, sizeof(int32_t));
    char **add_strs = (char **)calloc(add_cap, sizeof(char *));
    uint32_t *add_lens = (uint32_t *)calloc(add_cap, sizeof(uint32_t));
    int32_t *add_sp = (int32_t *)calloc(add_cap, sizeof(int32_t));
    if (!add_ids || !add_strs || !add_lens || !add_sp) {
        free(pieces); free(lens); free(types); free(add_ids); free(add_strs); free(add_lens); free(add_sp);
        return DORY2_ERR_NOMEM;
    }

    dory2_status_t err = DORY2_OK;
    for (;;) {
        p = dory2_json_skip_ws(p, end);
        if (p >= end) { err = DORY2_ERR_FORMAT; break; }
        if (*p == '}') break;
        char topk[64];
        if (!dory2_json_parse_string(&p, end, topk, sizeof(topk), NULL)) { err = DORY2_ERR_FORMAT; break; }
        p = dory2_json_skip_ws(p, end);
        if (p >= end || *p != ':') { err = DORY2_ERR_FORMAT; break; }
        ++p; p = dory2_json_skip_ws(p, end);

        if (strcmp(topk, "added_tokens") == 0 && p < end && *p == '[') {
            ++p;
            for (;;) {
                p = dory2_json_skip_ws(p, end);
                if (p >= end) { err = DORY2_ERR_FORMAT; break; }
                if (*p == ']') { ++p; break; }
                if (*p != '{') { err = DORY2_ERR_FORMAT; break; }
                ++p;
                int64_t aid = -1; bool asp = false; char abuf[256]; abuf[0] = '\0'; size_t alen = 0u;
                for (;;) {
                    p = dory2_json_skip_ws(p, end);
                    if (p >= end) { err = DORY2_ERR_FORMAT; break; }
                    if (*p == '}') { ++p; break; }
                    char ak[64];
                    if (!dory2_json_parse_string(&p, end, ak, sizeof(ak), NULL)) { err = DORY2_ERR_FORMAT; break; }
                    p = dory2_json_skip_ws(p, end); if (p >= end || *p != ':') { err = DORY2_ERR_FORMAT; break; } ++p;
                    if (strcmp(ak, "id") == 0) (void)dory2_json_parse_i64(&p, end, &aid);
                    else if (strcmp(ak, "content") == 0) (void)dory2_json_parse_string(&p, end, abuf, sizeof(abuf), &alen);
                    else if (strcmp(ak, "special") == 0) (void)dory2_json_parse_bool(&p, end, &asp);
                    else if (!dory2_json_skip_value(&p, end)) { err = DORY2_ERR_FORMAT; break; }
                    p = dory2_json_skip_ws(p, end); if (p < end && *p == ',') ++p;
                }
                if (err != DORY2_OK) break;
                if (aid >= 0 && aid < 1048576) {
                    if (n_add == add_cap) {
                        uint32_t nc = add_cap * 2u;
                        int32_t *ni = (int32_t *)realloc(add_ids, (size_t)nc * sizeof(int32_t));
                        char **ns = (char **)realloc(add_strs, (size_t)nc * sizeof(char *));
                        uint32_t *nl = (uint32_t *)realloc(add_lens, (size_t)nc * sizeof(uint32_t));
                        int32_t *nsp = (int32_t *)realloc(add_sp, (size_t)nc * sizeof(int32_t));
                        if (!ni || !ns || !nl || !nsp) {
                            if (ni) add_ids = ni;
                            if (ns) add_strs = ns;
                            if (nl) add_lens = nl;
                            if (nsp) add_sp = nsp;
                            err = DORY2_ERR_NOMEM;
                            break;
                        }
                        add_ids = ni; add_strs = ns; add_lens = nl; add_sp = nsp; add_cap = nc;
                    }
                    add_ids[n_add] = (int32_t)aid;
                    add_strs[n_add] = (char *)malloc(alen + 1u);
                    if (!add_strs[n_add]) { err = DORY2_ERR_NOMEM; break; }
                    if (alen > 0u) memcpy(add_strs[n_add], abuf, alen);
                    add_strs[n_add][alen] = '\0';
                    add_lens[n_add] = (uint32_t)alen;
                    add_sp[n_add] = asp ? 3 : 4;
                    ++n_add;
                }
                p = dory2_json_skip_ws(p, end); if (p < end && *p == ',') ++p;
            }
        } else if (strcmp(topk, "model") == 0 && p < end && *p == '{') {
            ++p;
            for (;;) {
                p = dory2_json_skip_ws(p, end);
                if (p >= end) { err = DORY2_ERR_FORMAT; break; }
                if (*p == '}') { ++p; break; }
                char mk[64];
                if (!dory2_json_parse_string(&p, end, mk, sizeof(mk), NULL)) { err = DORY2_ERR_FORMAT; break; }
                p = dory2_json_skip_ws(p, end); if (p >= end || *p != ':') { err = DORY2_ERR_FORMAT; break; } ++p;
                p = dory2_json_skip_ws(p, end);
                if (strcmp(mk, "vocab") == 0 && p < end && *p == '{') {
                    ++p;
                    char vbuf[2048];
                    for (;;) {
                        p = dory2_json_skip_ws(p, end);
                        if (p >= end) { err = DORY2_ERR_FORMAT; break; }
                        if (*p == '}') { ++p; break; }
                        size_t vl = 0u; int64_t vid = -1;
                        if (!dory2_json_parse_string(&p, end, vbuf, sizeof(vbuf), &vl)) { err = DORY2_ERR_FORMAT; break; }
                        p = dory2_json_skip_ws(p, end); if (p >= end || *p != ':') { err = DORY2_ERR_FORMAT; break; } ++p;
                        if (!dory2_json_parse_i64(&p, end, &vid) || vid < 0 || vid >= 1048576) { err = DORY2_ERR_FORMAT; break; }
                        if ((uint32_t)vid >= vcap) {
                            uint32_t nc = vcap;
                            while (nc <= (uint32_t)vid) nc *= 2u;
                            char **np = (char **)realloc(pieces, (size_t)nc * sizeof(char *));
                            uint32_t *nl = (uint32_t *)realloc(lens, (size_t)nc * sizeof(uint32_t));
                            int32_t *nt = (int32_t *)realloc(types, (size_t)nc * sizeof(int32_t));
                            if (!np || !nl || !nt) {
                                if (np) pieces = np;
                                if (nl) lens = nl;
                                if (nt) types = nt;
                                err = DORY2_ERR_NOMEM;
                                break;
                            }
                            pieces = np; lens = nl; types = nt;
                            memset(pieces + vcap, 0, (size_t)(nc - vcap) * sizeof(char *));
                            memset(lens + vcap, 0, (size_t)(nc - vcap) * sizeof(uint32_t));
                            memset(types + vcap, 0, (size_t)(nc - vcap) * sizeof(int32_t));
                            vcap = nc;
                        }
                        if (!pieces[vid]) {
                            pieces[vid] = (char *)malloc(vl + 1u);
                            if (!pieces[vid]) { err = DORY2_ERR_NOMEM; break; }
                            if (vl > 0u) memcpy(pieces[vid], vbuf, vl);
                            pieces[vid][vl] = '\0';
                            lens[vid] = (uint32_t)vl; types[vid] = 1;
                        }
                        if ((uint32_t)vid + 1u > n_vocab) n_vocab = (uint32_t)vid + 1u;
                        p = dory2_json_skip_ws(p, end); if (p < end && *p == ',') ++p;
                    }
                } else if (strcmp(mk, "merges") == 0 && p < end && *p == '[') {
                    ++p;
                    mcap = 262144u;
                    merges = (char **)malloc((size_t)mcap * sizeof(char *));
                    if (!merges) { err = DORY2_ERR_NOMEM; break; }
                    char ma[512], mb[512];
                    for (;;) {
                        p = dory2_json_skip_ws(p, end);
                        if (p >= end) { err = DORY2_ERR_FORMAT; break; }
                        if (*p == ']') { ++p; break; }
                        size_t la = 0u, lb = 0u; char *ms = NULL;
                        if (*p == '[') {
                            ++p;
                            if (!dory2_json_parse_string(&p, end, ma, sizeof(ma), &la)) { err = DORY2_ERR_FORMAT; break; }
                            p = dory2_json_skip_ws(p, end); if (p < end && *p == ',') ++p;
                            if (!dory2_json_parse_string(&p, end, mb, sizeof(mb), &lb)) { err = DORY2_ERR_FORMAT; break; }
                            p = dory2_json_skip_ws(p, end); if (p >= end || *p != ']') { err = DORY2_ERR_FORMAT; break; } ++p;
                            ms = (char *)malloc(la + 1u + lb + 1u);
                            if (ms) { memcpy(ms, ma, la); ms[la] = ' '; memcpy(ms + la + 1u, mb, lb); ms[la + 1u + lb] = '\0'; }
                        } else if (*p == '"') {
                            if (!dory2_json_parse_string(&p, end, ma, sizeof(ma), &la)) { err = DORY2_ERR_FORMAT; break; }
                            ms = (char *)malloc(la + 1u);
                            if (ms) { memcpy(ms, ma, la); ms[la] = '\0'; }
                        } else { err = DORY2_ERR_FORMAT; break; }
                        if (!ms) { err = DORY2_ERR_NOMEM; break; }
                        if (n_merges == mcap) {
                            uint32_t nc = mcap * 2u;
                            char **nm = (char **)realloc(merges, (size_t)nc * sizeof(char *));
                            if (!nm) { free(ms); err = DORY2_ERR_NOMEM; break; }
                            merges = nm; mcap = nc;
                        }
                        merges[n_merges++] = ms;
                        p = dory2_json_skip_ws(p, end); if (p < end && *p == ',') ++p;
                    }
                } else {
                    if (!dory2_json_skip_value(&p, end)) { err = DORY2_ERR_FORMAT; break; }
                }
                if (err != DORY2_OK) break;
                p = dory2_json_skip_ws(p, end); if (p < end && *p == ',') ++p;
            }
        } else {
            if (!dory2_json_skip_value(&p, end)) { err = DORY2_ERR_FORMAT; break; }
        }
        if (err != DORY2_OK) break;
        p = dory2_json_skip_ws(p, end); if (p < end && *p == ',') ++p;
    }

    if (err == DORY2_OK) {
        for (uint32_t i = 0u; i < n_add; ++i) {
            uint32_t id = (uint32_t)add_ids[i];
            if (id < vcap && add_strs[i]) {
                free(pieces[id]); pieces[id] = add_strs[i]; add_strs[i] = NULL;
                lens[id] = add_lens[i]; types[id] = add_sp[i];
                if (id + 1u > n_vocab) n_vocab = id + 1u;
            }
        }
        for (uint32_t i = 0u; i < n_vocab; ++i) {
            if (!pieces[i]) { pieces[i] = (char *)calloc(1u, 1u); lens[i] = 0u; types[i] = 1; }
        }
        err = dory2_tokenizer_init_from_arrays(
            out_tok, (const char *const *)pieces, lens, types, n_vocab,
            (const char *const *)merges, n_merges, ct, bos, eos, pad);
    }
    for (uint32_t i = 0u; i < n_add; ++i) free(add_strs[i]);
    free(add_ids); free(add_strs); free(add_lens); free(add_sp);
    if (merges) { for (uint32_t i = 0u; i < n_merges; ++i) free(merges[i]); free(merges); }
    for (uint32_t i = 0u; i < vcap; ++i) free(pieces[i]);
    free(pieces); free(lens); free(types);
    return err;
}

void dory2_tokenizer_destroy(dory2_tokenizer_t *t) {
    if (!t) return;
    if (t->vocab) { for (uint32_t i = 0u; i < t->n_vocab; ++i) free(t->vocab[i].str); free(t->vocab); }
    free(t->tok_map);
    free(t->merge_map);
    free(t->special_ids);
    free(t->sp_next);
    free(t->chat_template);
    free(t);
}

uint32_t dory2_tokenizer_vocab_size(const dory2_tokenizer_t *t) { return t ? t->n_vocab : 0u; }
const char *dory2_tokenizer_chat_template(const dory2_tokenizer_t *t) { return t ? t->chat_template : NULL; }
bool dory2_tokenizer_is_special(const dory2_tokenizer_t *t, dory2_token_t id) {
    if (!t || id < 0 || (uint32_t)id >= t->n_vocab) return false;
    return t->vocab[id].type == 3 || t->vocab[id].type == 4;
}

/* ---- O(N log N) linked-list + min-heap BPE encoder on one pre-tokenized piece ---- */

typedef struct bpe_item {
    uint32_t rank;
    int32_t  left;
    int32_t  right;
    uint32_t ver_l;
    uint32_t ver_r;
} bpe_item_t;

typedef struct bpe_heap {
    bpe_item_t *a;
    size_t len, cap;
} bpe_heap_t;

static void heap_push(bpe_heap_t *h, bpe_item_t it) {
    if (h->len == h->cap) {
        size_t nc = h->cap ? h->cap * 2u : 64u;
        bpe_item_t *na = (bpe_item_t *)realloc(h->a, nc * sizeof(*na));
        if (!na) return;
        h->a = na; h->cap = nc;
    }
    size_t i = h->len++;
    while (i > 0u) {
        size_t p = (i - 1u) >> 1;
        if (h->a[p].rank < it.rank || (h->a[p].rank == it.rank && h->a[p].left <= it.left)) break;
        h->a[i] = h->a[p];
        i = p;
    }
    h->a[i] = it;
}

static bpe_item_t heap_pop(bpe_heap_t *h) {
    bpe_item_t top = h->a[0];
    bpe_item_t x = h->a[--h->len];
    size_t i = 0u;
    for (;;) {
        size_t l = (i << 1) + 1u;
        if (l >= h->len) break;
        size_t r = l + 1u;
        size_t c = (r < h->len && (h->a[r].rank < h->a[l].rank || (h->a[r].rank == h->a[l].rank && h->a[r].left < h->a[l].left))) ? r : l;
        if (x.rank < h->a[c].rank || (x.rank == h->a[c].rank && x.left <= h->a[c].left)) break;
        h->a[i] = h->a[c];
        i = c;
    }
    if (h->len > 0u) h->a[i] = x;
    return top;
}

static size_t encode_bpe_word(const dory2_tokenizer_t *t, const char *s, size_t n, dory2_token_t *out, size_t cap) {
    if (n == 0u) return 0u;
    if (n == 1u) {
        unsigned char b = (unsigned char)s[0];
        int32_t id = tok_find(t, t->byte_enc[b], t->byte_enc_len[b]);
        if (out && cap > 0u) out[0] = (dory2_token_t)(id >= 0 ? id : 0);
        return 1u;
    }
    int32_t *ids = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *prev = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *next = (int32_t *)malloc(n * sizeof(int32_t));
    uint32_t *ver = (uint32_t *)calloc(n, sizeof(uint32_t));
    uint8_t *alive = (uint8_t *)malloc(n);
    if (!ids || !prev || !next || !ver || !alive) {
        free(ids); free(prev); free(next); free(ver); free(alive);
        return 0u;
    }
    for (size_t i = 0u; i < n; ++i) {
        unsigned char b = (unsigned char)s[i];
        int32_t id = tok_find(t, t->byte_enc[b], t->byte_enc_len[b]);
        ids[i] = (id >= 0) ? id : 0;
        prev[i] = (int32_t)i - 1;
        next[i] = (i + 1u < n) ? (int32_t)(i + 1u) : -1;
        alive[i] = 1u;
    }
    bpe_heap_t hp = { NULL, 0u, 0u };
    for (size_t i = 0u; i + 1u < n; ++i) {
        uint32_t r = merge_find(t, ids[i], ids[i + 1u]);
        if (r != UINT32_MAX) {
            bpe_item_t it = { r, (int32_t)i, (int32_t)(i + 1u), 0u, 0u };
            heap_push(&hp, it);
        }
    }
    char stack_buf[256];
    while (hp.len > 0u) {
        bpe_item_t it = heap_pop(&hp);
        if (!alive[it.left] || !alive[it.right]) continue;
        if (next[it.left] != it.right) continue;
        if (ver[it.left] != it.ver_l || ver[it.right] != it.ver_r) continue;
        const tok_piece_t *pa = &t->vocab[ids[it.left]];
        const tok_piece_t *pb = &t->vocab[ids[it.right]];
        size_t clen = (size_t)pa->len + (size_t)pb->len;
        char *cat = (clen <= sizeof(stack_buf)) ? stack_buf : (char *)malloc(clen);
        if (!cat) break;
        memcpy(cat, pa->str, pa->len);
        memcpy(cat + pa->len, pb->str, pb->len);
        int32_t mid = tok_find(t, cat, clen);
        if (cat != stack_buf) free(cat);
        if (mid < 0) continue;

        ids[it.left] = mid;
        ver[it.left]++;
        alive[it.right] = 0u;
        int32_t rn = next[it.right];
        next[it.left] = rn;
        if (rn >= 0) prev[rn] = it.left;
        if (prev[it.left] >= 0) {
            int32_t pl = prev[it.left];
            uint32_t r = merge_find(t, ids[pl], ids[it.left]);
            if (r != UINT32_MAX) {
                bpe_item_t ni = { r, pl, it.left, ver[pl], ver[it.left] };
                heap_push(&hp, ni);
            }
        }
        if (rn >= 0) {
            uint32_t r = merge_find(t, ids[it.left], ids[rn]);
            if (r != UINT32_MAX) {
                bpe_item_t ni = { r, it.left, rn, ver[it.left], ver[rn] };
                heap_push(&hp, ni);
            }
        }
    }
    free(hp.a);
    size_t count = 0u;
    for (int32_t cur = 0; cur >= 0; cur = next[cur]) {
        if (out && count < cap) out[count] = (dory2_token_t)ids[cur];
        ++count;
    }
    free(ids); free(prev); free(next); free(ver); free(alive);
    return count;
}

/* Exact Pixtral/Tekken Unicode pre-tokenizer regex matcher:
 *   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
 *   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
 *   |\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
 */
static inline bool pt_is_letter(uint8_t c) {
    return c == DORY2_UC_LU_LT || c == DORY2_UC_LL || c == DORY2_UC_LM_LO;
}
static inline bool pt_is_upper_set(uint8_t c) {
    return c == DORY2_UC_LU_LT || c == DORY2_UC_LM_LO || c == DORY2_UC_MARK;
}
static inline bool pt_is_lower_set(uint8_t c) {
    return c == DORY2_UC_LL || c == DORY2_UC_LM_LO || c == DORY2_UC_MARK;
}
static inline bool pt_is_num(uint8_t c) { return c == DORY2_UC_NUM; }
static inline bool pt_is_ws(uint8_t c)  { return c == DORY2_UC_WS; }
static inline bool pt_is_pre(uint32_t cp, uint8_t c) {
    return cp != '\r' && cp != '\n' && !pt_is_letter(c) && !pt_is_num(c);
}
static inline bool pt_is_p4(uint8_t c) {
    return !pt_is_ws(c) && !pt_is_letter(c) && !pt_is_num(c);
}

static size_t decode_utf8_one(const char *s, size_t n, uint32_t *out_cp) {
    unsigned char b0 = (unsigned char)s[0];
    if (b0 < 0x80u) { *out_cp = b0; return 1u; }
    if (b0 >= 0xC2u && b0 <= 0xDFu && n >= 2u) {
        unsigned char b1 = (unsigned char)s[1];
        if ((b1 & 0xC0u) == 0x80u) {
            *out_cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
            return 2u;
        }
    } else if (b0 >= 0xE0u && b0 <= 0xEFu && n >= 3u) {
        unsigned char b1 = (unsigned char)s[1];
        unsigned char b2 = (unsigned char)s[2];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u &&
            (b0 != 0xE0u || b1 >= 0xA0u) && (b0 != 0xEDu || b1 <= 0x9Fu)) {
            *out_cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
            return 3u;
        }
    } else if (b0 >= 0xF0u && b0 <= 0xF4u && n >= 4u) {
        unsigned char b1 = (unsigned char)s[1];
        unsigned char b2 = (unsigned char)s[2];
        unsigned char b3 = (unsigned char)s[3];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u &&
            (b0 != 0xF0u || b1 >= 0x90u) && (b0 != 0xF4u || b1 <= 0x8Fu)) {
            *out_cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
                      ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu);
            return 4u;
        }
    }
    *out_cp = 0xFFFDu;
    return 1u;
}

static size_t match_u_star_l_plus(const uint8_t *cats, size_t n, size_t start) {
    size_t u_end = start;
    while (u_end < n && pt_is_upper_set(cats[u_end])) ++u_end;
    for (size_t k = u_end + 1u; k > start; --k) {
        size_t idx = k - 1u;
        if (idx < n && pt_is_lower_set(cats[idx])) {
            size_t j = idx + 1u;
            while (j < n && pt_is_lower_set(cats[j])) ++j;
            return j;
        }
    }
    return 0u;
}

static size_t match_u_plus_l_star(const uint8_t *cats, size_t n, size_t start) {
    if (start >= n || !pt_is_upper_set(cats[start])) return 0u;
    size_t i = start + 1u;
    while (i < n && pt_is_upper_set(cats[i])) ++i;
    while (i < n && pt_is_lower_set(cats[i])) ++i;
    return i;
}

static size_t next_pretok_piece_cp(const uint32_t *cps, const uint8_t *cats, size_t n, size_t pos) {
    if (pos >= n) return 0u;

    /* Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+ */
    if (pos + 1u < n && pt_is_pre(cps[pos], cats[pos])) {
        size_t e1 = match_u_star_l_plus(cats, n, pos + 1u);
        if (e1 > 0u) return e1 - pos;
    }
    {
        size_t e0 = match_u_star_l_plus(cats, n, pos);
        if (e0 > 0u) return e0 - pos;
    }

    /* Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]* */
    if (pos + 1u < n && pt_is_pre(cps[pos], cats[pos])) {
        size_t e1 = match_u_plus_l_star(cats, n, pos + 1u);
        if (e1 > 0u) return e1 - pos;
    }
    {
        size_t e0 = match_u_plus_l_star(cats, n, pos);
        if (e0 > 0u) return e0 - pos;
    }

    /* Branch 3: \p{N} (single Unicode number character) */
    if (pt_is_num(cats[pos])) return 1u;

    /* Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]* */
    {
        size_t i = pos;
        if (cps[i] == ' ' && i + 1u < n && pt_is_p4(cats[i + 1u])) ++i;
        if (i < n && pt_is_p4(cats[i])) {
            ++i;
            while (i < n && pt_is_p4(cats[i])) ++i;
            while (i < n && (cps[i] == '\r' || cps[i] == '\n' || cps[i] == '/')) ++i;
            return i - pos;
        }
    }

    /* Branch 5: \s*[\r\n]+ */
    {
        size_t i = pos;
        size_t last_rn = 0u;
        while (i < n && pt_is_ws(cats[i])) {
            if (cps[i] == '\r' || cps[i] == '\n') last_rn = i + 1u;
            ++i;
        }
        if (last_rn > 0u) return last_rn - pos;

        /* Branch 6: \s+(?!\S) */
        if (i > pos) {
            if (i == n) return i - pos;
            if (i - pos > 1u) return (i - pos) - 1u;
            /* Branch 7: \s+ */
            return i - pos;
        }
    }

    return 1u;
}

static size_t encode_bpe_span(const dory2_tokenizer_t *t, const char *s, size_t n, dory2_token_t *out, size_t cap) {
    if (n == 0u) return 0u;
    uint32_t stack_cps[256];
    uint8_t  stack_cats[256];
    size_t   stack_offs[257];
    uint32_t *cps  = stack_cps;
    uint8_t  *cats = stack_cats;
    size_t   *offs = stack_offs;
    bool heap = false;
    if (n > 256u) {
        cps  = (uint32_t *)malloc(n * sizeof(uint32_t));
        cats = (uint8_t *)malloc(n * sizeof(uint8_t));
        offs = (size_t *)malloc((n + 1u) * sizeof(size_t));
        if (!cps || !cats || !offs) {
            free(cps); free(cats); free(offs);
            return 0u;
        }
        heap = true;
    }
    size_t nc = 0u, boff = 0u;
    while (boff < n) {
        uint32_t cp = 0u;
        size_t step = decode_utf8_one(s + boff, n - boff, &cp);
        offs[nc] = boff;
        cps[nc]  = cp;
        cats[nc] = dory2_uc_cat(cp);
        ++nc;
        boff += step;
    }
    offs[nc] = n;

    size_t pos = 0u, out_n = 0u;
    while (pos < nc) {
        size_t clen = next_pretok_piece_cp(cps, cats, nc, pos);
        if (clen == 0u) break;
        size_t b0 = offs[pos];
        size_t b1 = offs[pos + clen];
        out_n += encode_bpe_word(t, s + b0, b1 - b0,
                                 (out && out_n < cap) ? out + out_n : NULL,
                                 (out && out_n < cap) ? cap - out_n : 0u);
        pos += clen;
    }
    if (heap) { free(cps); free(cats); free(offs); }
    return out_n;
}

dory2_status_t dory2_tokenizer_encode(
    const dory2_tokenizer_t *t, const char *utf8, size_t utf8_len, bool parse_special,
    dory2_token_t *out_ids, size_t out_cap, size_t *out_len)
{
    if (!t || (!utf8 && utf8_len > 0u) || (!out_ids && out_cap > 0u)) return DORY2_ERR_INVALID_ARG;
    size_t pos = 0u, out_n = 0u, span_start = 0u;
    while (pos < utf8_len) {
        int32_t hit = -1;
        uint32_t hit_len = 0u;
        if (parse_special && t->sp_next) {
            unsigned char fb = (unsigned char)utf8[pos];
            for (int32_t k = t->sp_head[fb]; k >= 0; k = t->sp_next[k]) {
                int32_t id = t->special_ids[k];
                uint32_t sl = t->vocab[id].len;
                if (sl > 0u && sl <= utf8_len - pos && memcmp(utf8 + pos, t->vocab[id].str, sl) == 0) {
                    hit = id;
                    hit_len = sl;
                    break;
                }
            }
        }
        if (hit >= 0) {
            if (pos > span_start) {
                out_n += encode_bpe_span(t, utf8 + span_start, pos - span_start,
                                         out_n < out_cap ? out_ids + out_n : NULL,
                                         out_n < out_cap ? out_cap - out_n : 0u);
            }
            if (out_n < out_cap) out_ids[out_n] = (dory2_token_t)hit;
            ++out_n;
            pos += hit_len;
            span_start = pos;
        } else {
            ++pos;
        }
    }
    if (utf8_len > span_start) {
        out_n += encode_bpe_span(t, utf8 + span_start, utf8_len - span_start,
                                 out_n < out_cap ? out_ids + out_n : NULL,
                                 out_n < out_cap ? out_cap - out_n : 0u);
    }
    if (out_len) *out_len = out_n;
    return (out_n <= out_cap) ? DORY2_OK : DORY2_ERR_CAPACITY;
}

dory2_status_t dory2_tokenizer_decode(
    const dory2_tokenizer_t *t, const dory2_token_t *ids, size_t n_ids, bool skip_special,
    char *out_utf8, size_t out_cap, size_t *out_len)
{
    if (!t || (!ids && n_ids > 0u) || (!out_utf8 && out_cap > 0u)) return DORY2_ERR_INVALID_ARG;
    size_t pos = 0u;
    for (size_t i = 0u; i < n_ids; ++i) {
        dory2_token_t id = ids[i];
        if (id < 0 || (uint32_t)id >= t->n_vocab) continue;
        const tok_piece_t *vp = &t->vocab[id];
        bool is_sp = (vp->type == 3 || vp->type == 4);
        if (is_sp) {
            if (skip_special) continue;
            if (out_utf8 && pos + vp->len < out_cap) memcpy(out_utf8 + pos, vp->str, vp->len);
            pos += vp->len;
            continue;
        }
        size_t j = 0u;
        while (j < vp->len) {
            unsigned char c = (unsigned char)vp->str[j];
            uint32_t cp = c;
            size_t step = 1u;
            if (c < 0x80u) {
                cp = c; step = 1u;
            } else if ((c & 0xE0u) == 0xC0u && j + 1u < vp->len && ((unsigned char)vp->str[j + 1u] & 0xC0u) == 0x80u) {
                cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)((unsigned char)vp->str[j + 1u] & 0x3Fu);
                step = 2u;
            } else if ((c & 0xF0u) == 0xE0u && j + 2u < vp->len &&
                       ((unsigned char)vp->str[j + 1u] & 0xC0u) == 0x80u &&
                       ((unsigned char)vp->str[j + 2u] & 0xC0u) == 0x80u) {
                step = 3u; cp = 0xFFFFFFFFu;
            } else if ((c & 0xF8u) == 0xF0u && j + 3u < vp->len &&
                       ((unsigned char)vp->str[j + 1u] & 0xC0u) == 0x80u &&
                       ((unsigned char)vp->str[j + 2u] & 0xC0u) == 0x80u &&
                       ((unsigned char)vp->str[j + 3u] & 0xC0u) == 0x80u) {
                step = 4u; cp = 0xFFFFFFFFu;
            }
            if (cp < 512u && t->cp_to_byte[cp] >= 0) {
                if (out_utf8 && pos + 1u < out_cap) out_utf8[pos] = (char)t->cp_to_byte[cp];
                ++pos;
            } else {
                for (size_t k = 0u; k < step && j + k < vp->len; ++k) {
                    if (out_utf8 && pos + 1u < out_cap) out_utf8[pos] = vp->str[j + k];
                    ++pos;
                }
            }
            j += step;
        }
    }
    if (out_utf8 && out_cap > 0u) out_utf8[(pos < out_cap) ? pos : (out_cap - 1u)] = '\0';
    if (out_len) *out_len = pos;
    return (out_cap == 0u || pos < out_cap) ? DORY2_OK : DORY2_ERR_CAPACITY;
}
