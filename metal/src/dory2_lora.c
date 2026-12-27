#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#else
#define _GNU_SOURCE 1
#endif

#include "dory2_lora.h"
#include "dory2_model_pack.h"
#include "dory2_safetensors.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

struct dory2_lora_adapter {
    dory2_st_file_t   *sf;
    dory2_gguf_file_t *gf;
    dory2_lora_entry_t entries[DORY2_LORA_MAX_MODULES];
    uint32_t           n_entries;
    uint32_t           max_rank;
    bool               nope_rotated;
    char               nope_rotations_sha256[65];
    char               base_weights_sha256[65];
};

static bool parse_adapter_config(
    const char *dir,
    float      *out_alpha,
    uint32_t   *out_r,
    bool       *out_nope_rotated,
    char       *out_rot_sha,
    size_t      rot_sha_cap,
    char       *out_base_sha,
    size_t      base_sha_cap)
{
    char cfg_path[1280];
    snprintf(cfg_path, sizeof(cfg_path), "%s/adapter_config.json", dir);
    FILE *fp = fopen(cfg_path, "rb");
    if (!fp) return false;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz <= 0 || sz > 1024 * 1024) { fclose(fp); return false; }
    fseek(fp, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return false; }
    size_t nr = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    buf[nr] = '\0';

    const char *p = dory2_json_skip_ws(buf, buf + nr), *end = buf + nr;
    bool got_a = false, got_r = false;
    if (p < end && *p == '{') {
        ++p;
        for (;;) {
            p = dory2_json_skip_ws(p, end);
            if (p >= end || *p == '}') break;
            char k[64];
            if (!dory2_json_parse_string(&p, end, k, sizeof(k), NULL)) break;
            p = dory2_json_skip_ws(p, end);
            if (p >= end || *p != ':') break;
            ++p; p = dory2_json_skip_ws(p, end);
            if (strcmp(k, "lora_alpha") == 0) {
                double v = 0.0;
                if (dory2_json_parse_f64(&p, end, &v) && v > 0.0) { *out_alpha = (float)v; got_a = true; }
            } else if (strcmp(k, "r") == 0) {
                int64_t v = 0;
                if (dory2_json_parse_i64(&p, end, &v) && v > 0) { *out_r = (uint32_t)v; got_r = true; }
            } else if (strcmp(k, "nope_rotated") == 0) {
                bool v = false;
                if (dory2_json_parse_bool(&p, end, &v) && out_nope_rotated) *out_nope_rotated = v;
            } else if (strcmp(k, "nope_rotations_sha256") == 0 && p < end && *p == '"') {
                (void)dory2_json_parse_string(&p, end, out_rot_sha, rot_sha_cap, NULL);
            } else if (strcmp(k, "base_weights_sha256") == 0 && p < end && *p == '"') {
                (void)dory2_json_parse_string(&p, end, out_base_sha, base_sha_cap, NULL);
            } else if (!dory2_json_skip_value(&p, end)) {
                break;
            }
            p = dory2_json_skip_ws(p, end);
            if (p < end && *p == ',') ++p;
        }
    }
    free(buf);
    return got_a && got_r;
}

static bool strip_peft_prefix_suffix(const char *name, char *out_target, size_t cap, bool *out_is_b) {
    const char *base = name;
    if (strncmp(base, "base_model.model.", 17) == 0) base += 17;

    const char *pos_a = strstr(base, ".lora_A");
    const char *pos_b = strstr(base, ".lora_B");
    const char *pos_ga = strstr(base, ".lora_a");
    const char *pos_gb = strstr(base, ".lora_b");
    const char *hit = NULL;
    bool is_b = false;
    if (pos_a) { hit = pos_a; is_b = false; }
    else if (pos_b) { hit = pos_b; is_b = true; }
    else if (pos_ga) { hit = pos_ga; is_b = false; }
    else if (pos_gb) { hit = pos_gb; is_b = true; }
    if (!hit) return false;

    size_t stem_len = (size_t)(hit - base);
    if (stem_len + 8u >= cap) return false;
    memcpy(out_target, base, stem_len);
    out_target[stem_len] = '\0';
    if (stem_len < 7u || strcmp(out_target + stem_len - 7u, ".weight") != 0) {
        strncat(out_target, ".weight", cap - stem_len - 1u);
    }
    *out_is_b = is_b;
    return true;
}

static dory2_lora_entry_t *get_or_add(dory2_lora_adapter_t *la, const char *target) {
    for (uint32_t i = 0u; i < la->n_entries; ++i) {
        if (strcmp(la->entries[i].target_name, target) == 0) return &la->entries[i];
    }
    if (la->n_entries >= DORY2_LORA_MAX_MODULES) return NULL;
    dory2_lora_entry_t *e = &la->entries[la->n_entries++];
    memset(e, 0, sizeof(*e));
    strncpy(e->target_name, target, sizeof(e->target_name) - 1u);
    return e;
}

dory2_status_t dory2_lora_open(dory2_lora_adapter_t **out, const char *path, float global_scale) {
    if (!out || !path || !path[0]) return DORY2_ERR_INVALID_ARG;
    *out = NULL;
    struct stat sb;
    if (stat(path, &sb) != 0) return DORY2_ERR_IO;

    dory2_lora_adapter_t *la = (dory2_lora_adapter_t *)calloc(1u, sizeof(*la));
    if (!la) return DORY2_ERR_NOMEM;
    if (global_scale <= 0.0f) global_scale = 1.0f;

    float cfg_alpha = 0.0f;
    uint32_t cfg_r = 0u;
    char dir[1024];
    strncpy(dir, path, sizeof(dir) - 1u);
    dir[sizeof(dir) - 1u] = '\0';

    if (S_ISDIR(sb.st_mode)) {
        (void)parse_adapter_config(dir, &cfg_alpha, &cfg_r, &la->nope_rotated,
                                   la->nope_rotations_sha256, sizeof(la->nope_rotations_sha256),
                                   la->base_weights_sha256, sizeof(la->base_weights_sha256));
        char sp[1280];
        snprintf(sp, sizeof(sp), "%s/adapter_model.safetensors", dir);
        dory2_status_t st = dory2_st_open(&la->sf, sp);
        if (st != DORY2_OK) { dory2_lora_close(la); return st; }
    } else {
        uint8_t magic[4] = {0};
        FILE *fp = fopen(path, "rb");
        if (fp) { (void)fread(magic, 1u, 4u, fp); fclose(fp); }
        char *sl = strrchr(dir, '/');
        if (sl) *sl = '\0';
        (void)parse_adapter_config(dir, &cfg_alpha, &cfg_r, &la->nope_rotated,
                                   la->nope_rotations_sha256, sizeof(la->nope_rotations_sha256),
                                   la->base_weights_sha256, sizeof(la->base_weights_sha256));
        if (memcmp(magic, "GGUF", 4u) == 0) {
            dory2_status_t st = dory2_gguf_open(&la->gf, path);
            if (st != DORY2_OK) { dory2_lora_close(la); return st; }
        } else {
            dory2_status_t st = dory2_st_open(&la->sf, path);
            if (st != DORY2_OK) { dory2_lora_close(la); return st; }
        }
    }

    if (la->sf) {
        for (size_t i = 0u; i < la->sf->n_tensors; ++i) {
            const dory2_st_tensor_t *t = &la->sf->tensors[i];
            char target[128];
            bool is_b = false;
            if (!strip_peft_prefix_suffix(t->name, target, sizeof(target), &is_b)) continue;
            if (t->n_dims != 2u || (t->dtype != DORY2_TYPE_F32 && t->dtype != DORY2_TYPE_F16 && t->dtype != DORY2_TYPE_BF16)) {
                continue;
            }
            dory2_lora_entry_t *e = get_or_add(la, target);
            if (!e) break;
            if (!is_b) {
                e->dtype_a = t->dtype;
                e->rank    = (uint32_t)t->shape[0];
                e->in_dim  = (uint32_t)t->shape[1];
                e->data_a  = dory2_st_data(la->sf, t);
                e->bytes_a = (size_t)t->n_bytes;
            } else {
                e->dtype_b = t->dtype;
                e->out_dim = (uint32_t)t->shape[0];
                if (e->rank == 0u) e->rank = (uint32_t)t->shape[1];
                e->data_b  = dory2_st_data(la->sf, t);
                e->bytes_b = (size_t)t->n_bytes;
            }
        }
    } else if (la->gf) {
        float g_alpha = cfg_alpha;
        (void)dory2_gguf_kv_f32(la->gf, "adapter.lora.alpha", &g_alpha);
        if (g_alpha > 0.0f) cfg_alpha = g_alpha;
        uint64_t nt = dory2_gguf_n_tensors(la->gf);
        for (uint64_t i = 0u; i < nt; ++i) {
            const dory2_gguf_tensor_t *t = dory2_gguf_tensor_at(la->gf, i);
            char nm[160];
            size_t nl = (t->name.len < sizeof(nm) - 1u) ? (size_t)t->name.len : (sizeof(nm) - 1u);
            memcpy(nm, t->name.ptr, nl);
            nm[nl] = '\0';
            char target[128];
            bool is_b = false;
            if (!strip_peft_prefix_suffix(nm, target, sizeof(target), &is_b)) continue;
            if (t->n_dims != 2u || (t->dtype != DORY2_TYPE_F32 && t->dtype != DORY2_TYPE_F16 && t->dtype != DORY2_TYPE_BF16)) {
                continue;
            }
            dory2_lora_entry_t *e = get_or_add(la, target);
            if (!e) break;
            if (!is_b) {
                /* GGML ne[0] = innermost = in_dim, ne[1] = rank */
                e->dtype_a = t->dtype;
                e->in_dim  = (uint32_t)t->ne[0];
                e->rank    = (uint32_t)t->ne[1];
                e->data_a  = t->data;
                e->bytes_a = t->n_bytes;
            } else {
                e->dtype_b = t->dtype;
                if (e->rank == 0u) e->rank = (uint32_t)t->ne[0];
                e->out_dim = (uint32_t)t->ne[1];
                e->data_b  = t->data;
                e->bytes_b = t->n_bytes;
            }
        }
    }

    /* Compact incomplete pairs & compute final scale */
    uint32_t keep = 0u;
    for (uint32_t i = 0u; i < la->n_entries; ++i) {
        dory2_lora_entry_t *e = &la->entries[i];
        if (!e->data_a || !e->data_b || e->rank == 0u || e->in_dim == 0u || e->out_dim == 0u) continue;
        float alpha = (cfg_alpha > 0.0f) ? cfg_alpha : (float)e->rank;
        e->scale = (alpha / (float)e->rank) * global_scale;
        if (e->rank > la->max_rank) la->max_rank = e->rank;
        la->entries[keep++] = *e;
    }
    la->n_entries = keep;
    if (la->n_entries == 0u) {
        dory2_lora_close(la);
        return DORY2_ERR_FORMAT;
    }
    *out = la;
    return DORY2_OK;
}

void dory2_lora_close(dory2_lora_adapter_t *la) {
    if (!la) return;
    if (la->sf) dory2_st_close(la->sf);
    if (la->gf) dory2_gguf_close(la->gf);
    free(la);
}

uint32_t dory2_lora_count(const dory2_lora_adapter_t *la) { return la ? la->n_entries : 0u; }
uint32_t dory2_lora_max_rank(const dory2_lora_adapter_t *la) { return la ? la->max_rank : 0u; }

const dory2_lora_entry_t *dory2_lora_at(const dory2_lora_adapter_t *la, uint32_t idx) {
    return (la && idx < la->n_entries) ? &la->entries[idx] : NULL;
}

const dory2_lora_entry_t *dory2_lora_find(const dory2_lora_adapter_t *la, const char *target_weight_name) {
    if (!la || !target_weight_name) return NULL;
    for (uint32_t i = 0u; i < la->n_entries; ++i) {
        if (strcmp(la->entries[i].target_name, target_weight_name) == 0) return &la->entries[i];
    }
    return NULL;
}

bool dory2_lora_is_nope_rotated(const dory2_lora_adapter_t *la) {
    return la ? la->nope_rotated : false;
}

const char *dory2_lora_nope_rotations_sha256(const dory2_lora_adapter_t *la) {
    return (la && la->nope_rotations_sha256[0]) ? la->nope_rotations_sha256 : NULL;
}

const char *dory2_lora_base_weights_sha256(const dory2_lora_adapter_t *la) {
    return (la && la->base_weights_sha256[0]) ? la->base_weights_sha256 : NULL;
}

static bool ends_with_cstr(const char *s, const char *suf) {
    size_t sl = strlen(s), fl = strlen(suf);
    return sl >= fl && memcmp(s + (sl - fl), suf, fl) == 0;
}

static bool is_nope_attn_layer(uint32_t layer_idx, const dory2_geom_t *geom) {
    if (geom && geom->n_layers > 0u) {
        return layer_idx < geom->n_layers && geom->layer_types[layer_idx] == DORY2_LAYER_FULL_ATTN;
    }
    /* Canonical Dory 2.0 4B NoPE full-attention layers */
    return layer_idx == 5u || layer_idx == 12u || layer_idx == 19u ||
           layer_idx == 26u || layer_idx == 33u || layer_idx == 42u;
}

static bool is_nope_attn_weight_name(const char *name, const dory2_geom_t *geom) {
    if (!name) return false;
    const char *lp = strstr(name, "layers.");
    if (!lp) return false;
    lp += 7;
    if (*lp < '0' || *lp > '9') return false;
    char *ep = NULL;
    unsigned long li = strtoul(lp, &ep, 10);
    if (!ep || *ep != '.' || li > 1024ul) return false;
    if (!is_nope_attn_layer((uint32_t)li, geom)) return false;
    return ends_with_cstr(name, ".q_proj.weight") ||
           ends_with_cstr(name, ".k_proj.weight") ||
           ends_with_cstr(name, ".v_proj.weight") ||
           ends_with_cstr(name, ".o_proj.weight");
}

bool dory2_lora_has_nope_attn_modules(
    const dory2_lora_adapter_t *la,
    const dory2_geom_t         *geom,
    char                       *first_hit,
    size_t                      first_hit_cap)
{
    if (first_hit && first_hit_cap > 0u) first_hit[0] = '\0';
    if (!la) return false;
    for (uint32_t i = 0u; i < la->n_entries; ++i) {
        if (is_nope_attn_weight_name(la->entries[i].target_name, geom)) {
            if (first_hit && first_hit_cap > 0u) {
                strncpy(first_hit, la->entries[i].target_name, first_hit_cap - 1u);
                first_hit[first_hit_cap - 1u] = '\0';
            }
            return true;
        }
    }
    return false;
}

dory2_status_t dory2_lora_validate_offline_nope(
    const dory2_lora_adapter_t *la,
    const dory2_geom_t         *geom,
    bool                        kv_rot_offline,
    char                       *err_buf,
    size_t                      err_cap)
{
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!la || !kv_rot_offline) return DORY2_OK;
    char hit[128] = "";
    if (dory2_lora_has_nope_attn_modules(la, geom, hit, sizeof(hit)) && !la->nope_rotated) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap,
                     "unrotated NoPE attention LoRA (%s) is incompatible with offline-rotated (R_K/R_V) weights; "
                     "export with rotate_lora_for_fitq.py (stamps \"nope_rotated\": true) or restrict LoRA to GDP/MLP modules",
                     hit);
        }
        return DORY2_ERR_UNSUPPORTED;
    }
    return DORY2_OK;
}

bool dory2_lora_valid_name(const char *name) {
    if (!name || !name[0]) return false;
    if (strcmp(name, "none") == 0) return false;
    size_t len = 0u;
    for (const unsigned char *p = (const unsigned char *)name; *p; ++p) {
        if (*p <= 0x20u || *p == ':' || *p == '=' || *p == '/' || *p == '\\' || *p == ',') return false;
        if (++len >= DORY2_LORA_NAME_MAX) return false;
    }
    return len > 0u;
}

dory2_status_t dory2_lora_parse_spec(
    const char *spec,
    char       *out_name,
    size_t      name_cap,
    char       *out_path,
    size_t      path_cap)
{
    if (!spec || !spec[0] || !out_name || name_cap < 2u || !out_path || path_cap < 2u) {
        return DORY2_ERR_INVALID_ARG;
    }
    const char *eq = strchr(spec, '=');
    const char *sl = strchr(spec, '/');
    if (eq && (!sl || eq < sl)) {
        size_t nlen = (size_t)(eq - spec);
        const char *path = eq + 1;
        if (nlen == 0u || nlen >= name_cap || !path[0] || strlen(path) >= path_cap) {
            return DORY2_ERR_INVALID_ARG;
        }
        memcpy(out_name, spec, nlen);
        out_name[nlen] = '\0';
        if (!dory2_lora_valid_name(out_name)) {
            out_name[0] = '\0';
            return DORY2_ERR_INVALID_ARG;
        }
        strcpy(out_path, path);
        return DORY2_OK;
    }
    if (strlen(spec) >= path_cap || name_cap <= 7u) return DORY2_ERR_INVALID_ARG;
    strcpy(out_name, "default");
    strcpy(out_path, spec);
    return DORY2_OK;
}
