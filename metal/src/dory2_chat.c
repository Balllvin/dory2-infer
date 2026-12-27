#include "dory2_common.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

/* --------------------------------------------------------------------------
 * Model profile descriptors + modular tool-call format renderer/parser
 * Supports Dory 2.0 XML (matching chat_template.jinja:47-146), Mistral JSON
 * ([AVAILABLE_TOOLS]/[TOOL_CALLS]), and OpenAI JSON, with schema-aware XML
 * parameter typing, strict declared-tool bare-JSON fallback, and
 * reasoning_effort -> medium_effort mapping (Natural Thinking kept ON).
 * -------------------------------------------------------------------------- */

static const dory2_model_profile_t k_model_profiles[] = {
    { "dory2",   DORY2_TOOL_FMT_DORY2_XML,    true,  true,  true,  4u },
    { "dory-2",  DORY2_TOOL_FMT_DORY2_XML,    true,  true,  true,  4u },
    { "mistral", DORY2_TOOL_FMT_MISTRAL_JSON, false, false, false, 1u },
    { "default", DORY2_TOOL_FMT_DORY2_XML,    true,  true,  true,  4u },
};

const char *dory2_tool_format_name(dory2_tool_format_t fmt) {
    switch (fmt) {
        case DORY2_TOOL_FMT_AUTO:         return "auto";
        case DORY2_TOOL_FMT_DORY2_XML:    return "dory2_xml";
        case DORY2_TOOL_FMT_MISTRAL_JSON: return "mistral_json";
        case DORY2_TOOL_FMT_OPENAI_JSON:  return "openai_json";
    }
    return "unknown";
}

bool dory2_parse_tool_format(const char *s, dory2_tool_format_t *out) {
    if (!s || !out) return false;
    if (strcasecmp(s, "auto") == 0)         { *out = DORY2_TOOL_FMT_AUTO;         return true; }
    if (strcasecmp(s, "dory2_xml") == 0)    { *out = DORY2_TOOL_FMT_DORY2_XML;    return true; }
    if (strcasecmp(s, "mistral_json") == 0) { *out = DORY2_TOOL_FMT_MISTRAL_JSON; return true; }
    if (strcasecmp(s, "openai_json") == 0)  { *out = DORY2_TOOL_FMT_OPENAI_JSON;  return true; }
    return false;
}

static bool str_contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return false;
    size_t nl = strlen(needle);
    for (const char *p = hay; *p; ++p) {
        if (strncasecmp(p, needle, nl) == 0) return true;
    }
    return false;
}

const dory2_model_profile_t *dory2_model_profile_resolve(const char *model_id) {
    size_t n = sizeof(k_model_profiles) / sizeof(k_model_profiles[0]);
    if (model_id && model_id[0]) {
        for (size_t i = 0u; i + 1u < n; ++i) {
            if (str_contains_ci(model_id, k_model_profiles[i].family)) {
                return &k_model_profiles[i];
            }
        }
    }
    return &k_model_profiles[n - 1u];
}

dory2_tool_format_t dory2_resolve_tool_format(dory2_tool_format_t requested, const char *model_id) {
    if (requested != DORY2_TOOL_FMT_AUTO) return requested;
    return dory2_model_profile_resolve(model_id)->tool_format;
}

/* ---------- Bounded buffer & span helpers ---------- */

static bool append_str(char *out, size_t cap, size_t *pos, const char *s, size_t n) {
    if (*pos + n + 1u > cap) return false;
    if (n > 0u) memcpy(out + *pos, s, n);
    *pos += n;
    out[*pos] = '\0';
    return true;
}

static bool append_cstr(char *out, size_t cap, size_t *pos, const char *s) {
    return append_str(out, cap, pos, s, strlen(s));
}

static const char *find_mem(const char *hay, size_t hay_len, const char *needle) {
    size_t nl = strlen(needle);
    if (nl == 0u || nl > hay_len) return NULL;
    size_t lim = hay_len - nl;
    for (size_t i = 0u; i <= lim; ++i) {
        if (hay[i] == needle[0] && memcmp(hay + i, needle, nl) == 0) return hay + i;
    }
    return NULL;
}

static const char *find_last_mem(const char *hay, size_t hay_len, const char *needle) {
    size_t nl = strlen(needle);
    if (nl == 0u || nl > hay_len) return NULL;
    for (size_t i = hay_len - nl + 1u; i > 0u; --i) {
        size_t idx = i - 1u;
        if (hay[idx] == needle[0] && memcmp(hay + idx, needle, nl) == 0) return hay + idx;
    }
    return NULL;
}

typedef struct d2_sbuf {
    char  *data;
    size_t len;
    size_t cap;
} d2_sbuf_t;

static void sbuf_free(d2_sbuf_t *sb) {
    if (!sb) return;
    free(sb->data);
    sb->data = NULL;
    sb->len = sb->cap = 0u;
}

static bool sbuf_append(d2_sbuf_t *sb, const char *s, size_t n) {
    if (!sb) return false;
    if (sb->len + n + 1u > sb->cap) {
        size_t ncap = sb->cap ? sb->cap : 256u;
        while (ncap < sb->len + n + 1u) ncap *= 2u;
        char *nd = (char *)realloc(sb->data, ncap);
        if (!nd) return false;
        sb->data = nd;
        sb->cap = ncap;
    }
    if (n > 0u && s) memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return true;
}

static bool sbuf_append_cstr(d2_sbuf_t *sb, const char *s) {
    return sbuf_append(sb, s, strlen(s));
}

void dory2_parsed_tool_calls_free(dory2_parsed_tool_call_t *calls, size_t n_calls) {
    if (!calls) return;
    for (size_t i = 0u; i < n_calls; ++i) {
        free(calls[i].args_json_dyn);
        calls[i].args_json_dyn = NULL;
        calls[i].args_json_len = 0u;
    }
}

static bool store_parsed_args_json(dory2_parsed_tool_call_t *tc, const char *s, size_t len) {
    if (!tc) return false;
    tc->args_json_dyn = NULL;
    tc->args_json_len = len;
    if (len < sizeof(tc->args_json)) {
        if (len > 0u && s) memcpy(tc->args_json, s, len);
        tc->args_json[len] = '\0';
        return true;
    }
    size_t inline_n = sizeof(tc->args_json) - 1u;
    memcpy(tc->args_json, s, inline_n);
    tc->args_json[inline_n] = '\0';
    char *heap = (char *)malloc(len + 1u);
    if (!heap) {
        tc->args_json_len = inline_n;
        return false;
    }
    memcpy(heap, s, len);
    heap[len] = '\0';
    tc->args_json_dyn = heap;
    return true;
}

static void trim_ws(const char **ps, size_t *pl) {
    const char *s = *ps;
    size_t l = *pl;
    while (l > 0u && (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r')) { ++s; --l; }
    while (l > 0u && (s[l - 1u] == ' ' || s[l - 1u] == '\t' || s[l - 1u] == '\n' || s[l - 1u] == '\r')) --l;
    *ps = s;
    *pl = l;
}

static bool apply_reasoning_effort(const char *val, bool *io_medium_effort) {
    if (!val || !io_medium_effort) return false;
    if (strcasecmp(val, "low") == 0 || strcasecmp(val, "efficient") == 0 || strcasecmp(val, "medium") == 0) {
        *io_medium_effort = true;
        return true;
    }
    if (strcasecmp(val, "high") == 0 || strcasecmp(val, "xhigh") == 0) {
        *io_medium_effort = false;
        return true;
    }
    return false;
}

/* ---------- Declared tool schema extraction (used for bare-JSON guard & XML typing) ---------- */

typedef struct d2_decl_param {
    char name[128];
    char type[32];
} d2_decl_param_t;

typedef struct d2_decl_tool {
    char             name[128];
    d2_decl_param_t *params;
    size_t           n_params, cap_params;
} d2_decl_tool_t;

typedef struct d2_decl_tools {
    d2_decl_tool_t *items;
    size_t          n, cap;
} d2_decl_tools_t;

static void decl_tools_free(d2_decl_tools_t *dt) {
    if (!dt) return;
    for (size_t i = 0u; i < dt->n; ++i) free(dt->items[i].params);
    free(dt->items);
    dt->items = NULL; dt->n = dt->cap = 0u;
}

static const d2_decl_tool_t *decl_tools_find(const d2_decl_tools_t *dt, const char *name) {
    if (!dt || !name || !name[0]) return NULL;
    for (size_t i = 0u; i < dt->n; ++i) {
        if (strcmp(dt->items[i].name, name) == 0) return &dt->items[i];
    }
    return NULL;
}

static const char *decl_tool_param_type(const d2_decl_tool_t *t, const char *pname) {
    if (!t || !pname || !pname[0]) return NULL;
    for (size_t i = 0u; i < t->n_params; ++i) {
        if (strcmp(t->params[i].name, pname) == 0) return t->params[i].type;
    }
    return NULL;
}

static bool decl_tool_add_param(d2_decl_tool_t *t, const char *pname, const char *ptype) {
    if (t->n_params == t->cap_params) {
        size_t nc = t->cap_params ? t->cap_params * 2u : 8u;
        d2_decl_param_t *np = (d2_decl_param_t *)realloc(t->params, nc * sizeof(*np));
        if (!np) return false;
        t->params = np; t->cap_params = nc;
    }
    d2_decl_param_t *dp = &t->params[t->n_params++];
    memset(dp, 0, sizeof(*dp));
    strncpy(dp->name, pname, sizeof(dp->name) - 1u);
    if (ptype) strncpy(dp->type, ptype, sizeof(dp->type) - 1u);
    return true;
}

static void parse_decl_properties(const char *ps, const char *pe, d2_decl_tool_t *t) {
    const char *p = dory2_json_skip_ws(ps, pe);
    if (p >= pe || *p != '{') return;
    ++p;
    for (;;) {
        p = dory2_json_skip_ws(p, pe);
        if (p >= pe || *p == '}') break;
        char pname[128];
        if (!dory2_json_parse_string(&p, pe, pname, sizeof(pname), NULL)) break;
        p = dory2_json_skip_ws(p, pe);
        if (p >= pe || *p != ':') break;
        ++p; p = dory2_json_skip_ws(p, pe);
        char ptype[32] = "";
        if (p < pe && *p == '{') {
            ++p;
            for (;;) {
                p = dory2_json_skip_ws(p, pe);
                if (p >= pe) break;
                if (*p == '}') { ++p; break; }
                char fk[64];
                if (!dory2_json_parse_string(&p, pe, fk, sizeof(fk), NULL)) break;
                p = dory2_json_skip_ws(p, pe);
                if (p >= pe || *p != ':') break;
                ++p; p = dory2_json_skip_ws(p, pe);
                if (strcmp(fk, "type") == 0 && *p == '"') {
                    (void)dory2_json_parse_string(&p, pe, ptype, sizeof(ptype), NULL);
                } else if (!dory2_json_skip_value(&p, pe)) break;
                p = dory2_json_skip_ws(p, pe);
                if (p < pe && *p == ',') ++p;
            }
        } else if (!dory2_json_skip_value(&p, pe)) break;
        (void)decl_tool_add_param(t, pname, ptype);
        p = dory2_json_skip_ws(p, pe);
        if (p < pe && *p == ',') ++p;
    }
}

static void parse_decl_tools_from_req(const char *req_json, size_t req_len, d2_decl_tools_t *out) {
    memset(out, 0, sizeof(*out));
    if (!req_json || req_len == 0u) return;
    const char *p = dory2_json_skip_ws(req_json, req_json + req_len);
    const char *end = req_json + req_len;
    if (p >= end || *p != '{') return;
    ++p;
    const char *ts = NULL, *te = NULL;
    for (;;) {
        p = dory2_json_skip_ws(p, end);
        if (p >= end || *p == '}') break;
        char k[64];
        if (!dory2_json_parse_string(&p, end, k, sizeof(k), NULL)) break;
        p = dory2_json_skip_ws(p, end);
        if (p >= end || *p != ':') break;
        ++p; p = dory2_json_skip_ws(p, end);
        if (strcmp(k, "tools") == 0 && p < end && *p == '[') {
            ts = p;
            if (!dory2_json_skip_value(&p, end)) return;
            te = p;
            break;
        }
        if (!dory2_json_skip_value(&p, end)) return;
        p = dory2_json_skip_ws(p, end);
        if (p < end && *p == ',') ++p;
    }
    if (!ts || te <= ts) return;
    p = ts + 1;
    for (;;) {
        p = dory2_json_skip_ws(p, te);
        if (p >= te || *p == ']') break;
        if (*p != '{') break;
        const char *os = p;
        if (!dory2_json_skip_value(&p, te)) break;
        const char *oe = p;
        /* Unwrap OpenAI {"type":"function","function":{...}} if present */
        const char *fs = os, *fe = oe;
        const char *q = os + 1;
        for (;;) {
            q = dory2_json_skip_ws(q, oe);
            if (q >= oe || *q == '}') break;
            char tk[64];
            if (!dory2_json_parse_string(&q, oe, tk, sizeof(tk), NULL)) break;
            q = dory2_json_skip_ws(q, oe);
            if (q >= oe || *q != ':') break;
            ++q; q = dory2_json_skip_ws(q, oe);
            if (strcmp(tk, "function") == 0 && q < oe && *q == '{') {
                fs = q;
                if (dory2_json_skip_value(&q, oe)) fe = q;
                break;
            }
            if (!dory2_json_skip_value(&q, oe)) break;
            q = dory2_json_skip_ws(q, oe);
            if (q < oe && *q == ',') ++q;
        }
        d2_decl_tool_t dt;
        memset(&dt, 0, sizeof(dt));
        q = fs + 1;
        for (;;) {
            q = dory2_json_skip_ws(q, fe);
            if (q >= fe || *q == '}') break;
            char fk[64];
            if (!dory2_json_parse_string(&q, fe, fk, sizeof(fk), NULL)) break;
            q = dory2_json_skip_ws(q, fe);
            if (q >= fe || *q != ':') break;
            ++q; q = dory2_json_skip_ws(q, fe);
            if (strcmp(fk, "name") == 0 && *q == '"') {
                (void)dory2_json_parse_string(&q, fe, dt.name, sizeof(dt.name), NULL);
            } else if (strcmp(fk, "parameters") == 0 && *q == '{') {
                const char *ps = q;
                if (!dory2_json_skip_value(&q, fe)) break;
                const char *pe = q;
                const char *pq = ps + 1;
                for (;;) {
                    pq = dory2_json_skip_ws(pq, pe);
                    if (pq >= pe || *pq == '}') break;
                    char pk[64];
                    if (!dory2_json_parse_string(&pq, pe, pk, sizeof(pk), NULL)) break;
                    pq = dory2_json_skip_ws(pq, pe);
                    if (pq >= pe || *pq != ':') break;
                    ++pq; pq = dory2_json_skip_ws(pq, pe);
                    if (strcmp(pk, "properties") == 0 && *pq == '{') {
                        const char *prs = pq;
                        if (dory2_json_skip_value(&pq, pe)) parse_decl_properties(prs, pq, &dt);
                    } else if (!dory2_json_skip_value(&pq, pe)) break;
                    pq = dory2_json_skip_ws(pq, pe);
                    if (pq < pe && *pq == ',') ++pq;
                }
            } else if (!dory2_json_skip_value(&q, fe)) break;
            q = dory2_json_skip_ws(q, fe);
            if (q < fe && *q == ',') ++q;
        }
        if (dt.name[0]) {
            if (out->n == out->cap) {
                size_t nc = out->cap ? out->cap * 2u : 8u;
                d2_decl_tool_t *ni = (d2_decl_tool_t *)realloc(out->items, nc * sizeof(*ni));
                if (!ni) { free(dt.params); break; }
                out->items = ni; out->cap = nc;
            }
            out->items[out->n++] = dt;
        } else {
            free(dt.params);
        }
        p = dory2_json_skip_ws(p, te);
        if (p < te && *p == ',') ++p;
    }
}

/* ---------- Exact Dory 2.0 XML tools + history replay renderers ---------- */

static bool key_in_list(const char *k, const char *const *handled, size_t n) {
    for (size_t i = 0u; i < n; ++i) if (strcmp(k, handled[i]) == 0) return true;
    return false;
}

static bool append_xml_extra_key(const char *k, const char *vs, const char *ve,
                                 char *out, size_t cap, size_t *pos) {
    bool ok = append_cstr(out, cap, pos, "\n<") &&
              append_cstr(out, cap, pos, k) &&
              append_cstr(out, cap, pos, ">");
    if (!ok) return false;
    if (vs < ve && *vs == '"') {
        size_t scap = (size_t)(ve - vs) + 16u;
        char *sbuf = (char *)malloc(scap);
        size_t slen = 0u;
        if (!sbuf) return false;
        const char *sp = vs;
        ok = dory2_json_parse_string(&sp, ve, sbuf, scap, &slen) &&
             append_str(out, cap, pos, sbuf, slen);
        free(sbuf);
    } else {
        ok = append_str(out, cap, pos, vs, (size_t)(ve - vs));
    }
    return ok && append_cstr(out, cap, pos, "</") &&
           append_cstr(out, cap, pos, k) &&
           append_cstr(out, cap, pos, ">");
}

static bool append_dory2_xml_param(const char *pname, const char *os, const char *oe,
                                   char *out, size_t cap, size_t *pos) {
    static const char *const k_handled[] = { "name", "type", "description", "enum" };
    if (!append_cstr(out, cap, pos, "\n<parameter>\n<name>") ||
        !append_cstr(out, cap, pos, pname) ||
        !append_cstr(out, cap, pos, "</name>")) return false;
    const char *p = dory2_json_skip_ws(os, oe);
    if (p < oe && *p == '{') {
        ++p;
        for (;;) {
            p = dory2_json_skip_ws(p, oe);
            if (p >= oe || *p == '}') break;
            char fk[128];
            if (!dory2_json_parse_string(&p, oe, fk, sizeof(fk), NULL)) return false;
            p = dory2_json_skip_ws(p, oe);
            if (p >= oe || *p != ':') return false;
            ++p; p = dory2_json_skip_ws(p, oe);
            const char *vs = p;
            if (!dory2_json_skip_value(&p, oe)) return false;
            const char *ve = p;
            if (strcmp(fk, "type") == 0) {
                if (!append_xml_extra_key("type", vs, ve, out, cap, pos)) return false;
            } else if (strcmp(fk, "description") == 0 && *vs == '"') {
                size_t dcap = (size_t)(ve - vs) + 16u;
                char *dbuf = (char *)malloc(dcap);
                size_t dlen = 0u;
                if (!dbuf) return false;
                const char *dp = vs;
                bool ok = dory2_json_parse_string(&dp, ve, dbuf, dcap, &dlen);
                const char *ts = dbuf;
                trim_ws(&ts, &dlen);
                ok = ok && append_cstr(out, cap, pos, "\n<description>") &&
                     append_str(out, cap, pos, ts, dlen) &&
                     append_cstr(out, cap, pos, "</description>");
                free(dbuf);
                if (!ok) return false;
            } else if (strcmp(fk, "enum") == 0) {
                if (!append_cstr(out, cap, pos, "\n<enum>") ||
                    !append_str(out, cap, pos, vs, (size_t)(ve - vs)) ||
                    !append_cstr(out, cap, pos, "</enum>")) return false;
            } else if (!key_in_list(fk, k_handled, sizeof(k_handled) / sizeof(k_handled[0]))) {
                if (!append_xml_extra_key(fk, vs, ve, out, cap, pos)) return false;
            }
            p = dory2_json_skip_ws(p, oe);
            if (p < oe && *p == ',') ++p;
        }
    }
    return append_cstr(out, cap, pos, "\n</parameter>");
}

static bool append_dory2_xml_function(const char *os, const char *oe,
                                      char *out, size_t cap, size_t *pos) {
    static const char *const k_tool_handled[] = { "type", "name", "description", "parameters" };
    static const char *const k_prm_handled[]  = { "type", "properties", "required" };
    const char *fs = os, *fe = oe;
    const char *q = dory2_json_skip_ws(os, oe);
    if (q >= oe || *q != '{') return false;
    ++q;
    for (;;) {
        q = dory2_json_skip_ws(q, oe);
        if (q >= oe || *q == '}') break;
        char k[64];
        if (!dory2_json_parse_string(&q, oe, k, sizeof(k), NULL)) return false;
        q = dory2_json_skip_ws(q, oe);
        if (q >= oe || *q != ':') return false;
        ++q; q = dory2_json_skip_ws(q, oe);
        if (strcmp(k, "function") == 0 && q < oe && *q == '{') {
            fs = q;
            if (!dory2_json_skip_value(&q, oe)) return false;
            fe = q;
            break;
        }
        if (!dory2_json_skip_value(&q, oe)) return false;
        q = dory2_json_skip_ws(q, oe);
        if (q < oe && *q == ',') ++q;
    }

    char name[128] = "";
    const char *desc_s = NULL, *desc_e = NULL;
    const char *prm_s = NULL, *prm_e = NULL;
    q = fs + 1;
    for (;;) {
        q = dory2_json_skip_ws(q, fe);
        if (q >= fe || *q == '}') break;
        char fk[128];
        if (!dory2_json_parse_string(&q, fe, fk, sizeof(fk), NULL)) return false;
        q = dory2_json_skip_ws(q, fe);
        if (q >= fe || *q != ':') return false;
        ++q; q = dory2_json_skip_ws(q, fe);
        const char *vs = q;
        if (!dory2_json_skip_value(&q, fe)) return false;
        const char *ve = q;
        if (strcmp(fk, "name") == 0 && *vs == '"') {
            const char *np = vs;
            (void)dory2_json_parse_string(&np, ve, name, sizeof(name), NULL);
        } else if (strcmp(fk, "description") == 0) {
            desc_s = vs; desc_e = ve;
        } else if (strcmp(fk, "parameters") == 0 && *vs == '{') {
            prm_s = vs; prm_e = ve;
        }
        q = dory2_json_skip_ws(q, fe);
        if (q < fe && *q == ',') ++q;
    }

    if (!append_cstr(out, cap, pos, "\n<function>\n<name>") ||
        !append_cstr(out, cap, pos, name) ||
        !append_cstr(out, cap, pos, "</name>")) return false;
    if (desc_s && desc_e > desc_s && *desc_s == '"') {
        size_t dcap = (size_t)(desc_e - desc_s) + 16u;
        char *dbuf = (char *)malloc(dcap);
        size_t dlen = 0u;
        if (!dbuf) return false;
        const char *dp = desc_s;
        bool ok = dory2_json_parse_string(&dp, desc_e, dbuf, dcap, &dlen);
        const char *ts = dbuf;
        trim_ws(&ts, &dlen);
        ok = ok && append_cstr(out, cap, pos, "\n<description>") &&
             append_str(out, cap, pos, ts, dlen) &&
             append_cstr(out, cap, pos, "</description>");
        free(dbuf);
        if (!ok) return false;
    }
    if (!append_cstr(out, cap, pos, "\n<parameters>")) return false;
    const char *req_s = NULL, *req_e = NULL;
    if (prm_s && prm_e > prm_s) {
        q = prm_s + 1;
        for (;;) {
            q = dory2_json_skip_ws(q, prm_e);
            if (q >= prm_e || *q == '}') break;
            char pk[128];
            if (!dory2_json_parse_string(&q, prm_e, pk, sizeof(pk), NULL)) return false;
            q = dory2_json_skip_ws(q, prm_e);
            if (q >= prm_e || *q != ':') return false;
            ++q; q = dory2_json_skip_ws(q, prm_e);
            const char *vs = q;
            if (!dory2_json_skip_value(&q, prm_e)) return false;
            const char *ve = q;
            if (strcmp(pk, "properties") == 0 && *vs == '{') {
                const char *pp = vs + 1;
                for (;;) {
                    pp = dory2_json_skip_ws(pp, ve);
                    if (pp >= ve || *pp == '}') break;
                    char pn[128];
                    if (!dory2_json_parse_string(&pp, ve, pn, sizeof(pn), NULL)) return false;
                    pp = dory2_json_skip_ws(pp, ve);
                    if (pp >= ve || *pp != ':') return false;
                    ++pp; pp = dory2_json_skip_ws(pp, ve);
                    const char *ps = pp;
                    if (!dory2_json_skip_value(&pp, ve)) return false;
                    if (!append_dory2_xml_param(pn, ps, pp, out, cap, pos)) return false;
                    pp = dory2_json_skip_ws(pp, ve);
                    if (pp < ve && *pp == ',') ++pp;
                }
            } else if (strcmp(pk, "required") == 0) {
                req_s = vs; req_e = ve;
            } else if (!key_in_list(pk, k_prm_handled, sizeof(k_prm_handled) / sizeof(k_prm_handled[0]))) {
                if (!append_xml_extra_key(pk, vs, ve, out, cap, pos)) return false;
            }
            q = dory2_json_skip_ws(q, prm_e);
            if (q < prm_e && *q == ',') ++q;
        }
    }
    if (req_s && req_e > req_s) {
        if (!append_cstr(out, cap, pos, "\n<required>") ||
            !append_str(out, cap, pos, req_s, (size_t)(req_e - req_s)) ||
            !append_cstr(out, cap, pos, "</required>")) return false;
    }
    if (!append_cstr(out, cap, pos, "\n</parameters>")) return false;
    q = fs + 1;
    for (;;) {
        q = dory2_json_skip_ws(q, fe);
        if (q >= fe || *q == '}') break;
        char fk[128];
        if (!dory2_json_parse_string(&q, fe, fk, sizeof(fk), NULL)) return false;
        q = dory2_json_skip_ws(q, fe);
        if (q >= fe || *q != ':') return false;
        ++q; q = dory2_json_skip_ws(q, fe);
        const char *vs = q;
        if (!dory2_json_skip_value(&q, fe)) return false;
        if (!key_in_list(fk, k_tool_handled, sizeof(k_tool_handled) / sizeof(k_tool_handled[0]))) {
            if (!append_xml_extra_key(fk, vs, q, out, cap, pos)) return false;
        }
        q = dory2_json_skip_ws(q, fe);
        if (q < fe && *q == ',') ++q;
    }
    return append_cstr(out, cap, pos, "\n</function>");
}

static bool append_tools_block(dory2_tool_format_t fmt, bool has_sys_text,
                               const char *ts, const char *te,
                               char *out, size_t cap, size_t *pos) {
    if (!ts || te <= ts) return true;
    const char *chk = dory2_json_skip_ws(ts + 1, te);
    if (chk >= te || *chk == ']') return true; /* empty tools: [] */

    switch (fmt) {
        case DORY2_TOOL_FMT_MISTRAL_JSON:
            return append_cstr(out, cap, pos, "\n\n[AVAILABLE_TOOLS]") &&
                   append_str(out, cap, pos, ts, (size_t)(te - ts)) &&
                   append_cstr(out, cap, pos, "[/AVAILABLE_TOOLS]");
        case DORY2_TOOL_FMT_OPENAI_JSON:
            return (has_sys_text ? append_cstr(out, cap, pos, "\n\n") : true) &&
                   append_cstr(out, cap, pos, "# Tools\n\n") &&
                   append_str(out, cap, pos, ts, (size_t)(te - ts)) &&
                   append_cstr(out, cap, pos,
                       "\n\nIf you call a function, reply ONLY with JSON: {\"name\":\"function_name\",\"arguments\":{...}}");
        case DORY2_TOOL_FMT_AUTO:
        case DORY2_TOOL_FMT_DORY2_XML: {
            if (has_sys_text && !append_cstr(out, cap, pos, "\n\n")) return false;
            if (!append_cstr(out, cap, pos, "# Tools\n\nYou have access to the following functions:\n\n<tools>")) return false;
            const char *p = ts + 1;
            for (;;) {
                p = dory2_json_skip_ws(p, te);
                if (p >= te || *p == ']') break;
                const char *os = p;
                if (!dory2_json_skip_value(&p, te)) return false;
                if (!append_dory2_xml_function(os, p, out, cap, pos)) return false;
                p = dory2_json_skip_ws(p, te);
                if (p < te && *p == ',') ++p;
            }
            return append_cstr(out, cap, pos,
                "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                "<tool_call>\n"
                "<function=example_function_name>\n"
                "<parameter=example_parameter_1>\n"
                "value_1\n"
                "</parameter>\n"
                "<parameter=example_parameter_2>\n"
                "This is the value for the second parameter\n"
                "that can span\n"
                "multiple lines\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>\n\n"
                "<IMPORTANT>\n"
                "Reminder:\n"
                "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
                "- Required parameters MUST be specified\n"
                "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                "</IMPORTANT>");
        }
    }
    return false;
}

static bool append_dory2_xml_replay_args(const char *as, const char *ae,
                                         char *out, size_t cap, size_t *pos) {
    char *decoded = NULL;
    const char *s = dory2_json_skip_ws(as, ae), *e = ae;
    if (s < ae && *s == '"') {
        size_t dcap = (size_t)(ae - s) + 16u;
        decoded = (char *)malloc(dcap);
        size_t dlen = 0u;
        if (!decoded) return false;
        const char *dp = s;
        if (!dory2_json_parse_string(&dp, ae, decoded, dcap, &dlen)) { free(decoded); return false; }
        s = dory2_json_skip_ws(decoded, decoded + dlen);
        e = decoded + dlen;
    }
    bool ok = true;
    if (s < e && *s == '{') {
        ++s;
        for (;;) {
            s = dory2_json_skip_ws(s, e);
            if (s >= e || *s == '}') break;
            char pk[128];
            if (!dory2_json_parse_string(&s, e, pk, sizeof(pk), NULL)) { ok = false; break; }
            s = dory2_json_skip_ws(s, e);
            if (s >= e || *s != ':') { ok = false; break; }
            ++s; s = dory2_json_skip_ws(s, e);
            const char *vs = s;
            if (!dory2_json_skip_value(&s, e)) { ok = false; break; }
            const char *ve = s;
            ok = append_cstr(out, cap, pos, "<parameter=") &&
                 append_cstr(out, cap, pos, pk) &&
                 append_cstr(out, cap, pos, ">\n");
            if (ok && *vs == '"') {
                size_t vcap = (size_t)(ve - vs) + 16u;
                char *vbuf = (char *)malloc(vcap);
                size_t vlen = 0u;
                if (!vbuf) { ok = false; break; }
                const char *vp = vs;
                ok = dory2_json_parse_string(&vp, ve, vbuf, vcap, &vlen) &&
                     append_str(out, cap, pos, vbuf, vlen);
                free(vbuf);
            } else if (ok) {
                ok = append_str(out, cap, pos, vs, (size_t)(ve - vs));
            }
            ok = ok && append_cstr(out, cap, pos, "\n</parameter>\n");
            if (!ok) break;
            s = dory2_json_skip_ws(s, e);
            if (s < e && *s == ',') ++s;
        }
    }
    free(decoded);
    return ok;
}

static bool append_assistant_tool_calls(dory2_tool_format_t fmt, const char *tc_s, const char *tc_e,
                                        char *out, size_t cap, size_t *pos) {
    if (!tc_s || tc_e <= tc_s) return true;
    switch (fmt) {
        case DORY2_TOOL_FMT_MISTRAL_JSON:
            return append_cstr(out, cap, pos, "[TOOL_CALLS]") &&
                   append_str(out, cap, pos, tc_s, (size_t)(tc_e - tc_s)) &&
                   append_cstr(out, cap, pos, "[/TOOL_CALLS]");
        case DORY2_TOOL_FMT_OPENAI_JSON:
            return append_cstr(out, cap, pos, "{\"tool_calls\":") &&
                   append_str(out, cap, pos, tc_s, (size_t)(tc_e - tc_s)) &&
                   append_cstr(out, cap, pos, "}");
        case DORY2_TOOL_FMT_AUTO:
        case DORY2_TOOL_FMT_DORY2_XML: {
            const char *p = dory2_json_skip_ws(tc_s, tc_e);
            if (p >= tc_e || *p != '[') return false;
            ++p;
            for (;;) {
                p = dory2_json_skip_ws(p, tc_e);
                if (p >= tc_e || *p == ']') break;
                const char *os = p;
                if (!dory2_json_skip_value(&p, tc_e)) return false;
                const char *oe = p;
                const char *fs = os, *fe = oe;
                const char *q = os + 1;
                for (;;) {
                    q = dory2_json_skip_ws(q, oe);
                    if (q >= oe || *q == '}') break;
                    char tk[64];
                    if (!dory2_json_parse_string(&q, oe, tk, sizeof(tk), NULL)) return false;
                    q = dory2_json_skip_ws(q, oe);
                    if (q >= oe || *q != ':') return false;
                    ++q; q = dory2_json_skip_ws(q, oe);
                    if (strcmp(tk, "function") == 0 && q < oe && *q == '{') {
                        fs = q;
                        if (!dory2_json_skip_value(&q, oe)) return false;
                        fe = q;
                        break;
                    }
                    if (!dory2_json_skip_value(&q, oe)) return false;
                    q = dory2_json_skip_ws(q, oe);
                    if (q < oe && *q == ',') ++q;
                }
                char name[128] = "";
                const char *as = NULL, *ae = NULL;
                q = fs + 1;
                for (;;) {
                    q = dory2_json_skip_ws(q, fe);
                    if (q >= fe || *q == '}') break;
                    char fk[64];
                    if (!dory2_json_parse_string(&q, fe, fk, sizeof(fk), NULL)) return false;
                    q = dory2_json_skip_ws(q, fe);
                    if (q >= fe || *q != ':') return false;
                    ++q; q = dory2_json_skip_ws(q, fe);
                    if (strcmp(fk, "name") == 0 && *q == '"') {
                        (void)dory2_json_parse_string(&q, fe, name, sizeof(name), NULL);
                    } else if (strcmp(fk, "arguments") == 0) {
                        as = q;
                        if (!dory2_json_skip_value(&q, fe)) return false;
                        ae = q;
                    } else if (!dory2_json_skip_value(&q, fe)) return false;
                    q = dory2_json_skip_ws(q, fe);
                    if (q < fe && *q == ',') ++q;
                }
                if (!append_cstr(out, cap, pos, "<tool_call>\n<function=") ||
                    !append_cstr(out, cap, pos, name) ||
                    !append_cstr(out, cap, pos, ">\n")) return false;
                if (as && ae > as && !append_dory2_xml_replay_args(as, ae, out, cap, pos)) return false;
                if (!append_cstr(out, cap, pos, "</function>\n</tool_call>\n")) return false;
                p = dory2_json_skip_ws(p, tc_e);
                if (p < tc_e && *p == ',') ++p;
            }
            return true;
        }
    }
    return false;
}

static bool append_content_array(const char **pp, const char *end, char *buf, size_t cap, size_t *io_len) {
    const char *p = dory2_json_skip_ws(*pp, end);
    if (p >= end || *p != '[') return false;
    ++p;
    size_t part_cap = (size_t)(end - p) + 16u;
    char *part_text = (char *)malloc(part_cap);
    if (!part_text) return false;
    bool ok = true;
    for (;;) {
        p = dory2_json_skip_ws(p, end);
        if (p >= end) { ok = false; break; }
        if (*p == ']') { *pp = p + 1; break; }
        if (*p != '{') { ok = false; break; }
        ++p;
        char part_type[32] = "";
        part_text[0] = '\0'; size_t tl = 0u;
        for (;;) {
            p = dory2_json_skip_ws(p, end);
            if (p >= end) { ok = false; break; }
            if (*p == '}') { ++p; break; }
            char pk[64];
            if (!dory2_json_parse_string(&p, end, pk, sizeof(pk), NULL)) { ok = false; break; }
            p = dory2_json_skip_ws(p, end);
            if (p >= end || *p != ':') { ok = false; break; }
            ++p; p = dory2_json_skip_ws(p, end);
            if (strcmp(pk, "type") == 0) {
                if (!dory2_json_parse_string(&p, end, part_type, sizeof(part_type), NULL)) { ok = false; break; }
            } else if (strcmp(pk, "text") == 0 && *p == '"') {
                if (!dory2_json_parse_string(&p, end, part_text, part_cap, &tl)) { ok = false; break; }
            } else {
                if (!dory2_json_skip_value(&p, end)) { ok = false; break; }
            }
            p = dory2_json_skip_ws(p, end);
            if (p < end && *p == ',') ++p;
        }
        if (!ok) break;
        if ((part_type[0] == '\0' || strcmp(part_type, "text") == 0 || strcmp(part_type, "input_text") == 0) && tl > 0u) {
            if (!append_str(buf, cap, io_len, part_text, tl)) { ok = false; break; }
        }
        p = dory2_json_skip_ws(p, end);
        if (p < end && *p == ',') ++p;
    }
    free(part_text);
    return ok;
}

dory2_status_t dory2_chat_render_request_json_ex(
    const char *req_json, size_t req_len, bool enable_thinking,
    dory2_tool_format_t tool_fmt,
    char *out_prompt, size_t out_cap, size_t *out_len)
{
    if (!req_json || !out_prompt || out_cap == 0u) return DORY2_ERR_INVALID_ARG;
    const char *p = req_json, *end = req_json + req_len;
    p = dory2_json_skip_ws(p, end);
    if (p >= end || *p != '{') return DORY2_ERR_FORMAT;
    ++p;

    size_t pos = 0u;
    out_prompt[0] = '\0';
    bool think = enable_thinking;
    bool medium_effort = false;
    bool truncate_history_thinking = true;
    const char *msgs_start = NULL;
    const char *tools_start = NULL, *tools_end = NULL;

    for (;;) {
        p = dory2_json_skip_ws(p, end);
        if (p >= end) return DORY2_ERR_FORMAT;
        if (*p == '}') break;
        char key[128];
        if (!dory2_json_parse_string(&p, end, key, sizeof(key), NULL)) return DORY2_ERR_FORMAT;
        p = dory2_json_skip_ws(p, end);
        if (p >= end || *p != ':') return DORY2_ERR_FORMAT;
        ++p; p = dory2_json_skip_ws(p, end);
        if (strcmp(key, "messages") == 0) {
            if (p >= end || *p != '[') return DORY2_ERR_FORMAT;
            msgs_start = p;
        } else if (strcmp(key, "input") == 0 && !msgs_start) {
            if (p < end && *p == '[') msgs_start = p;
            else if (p < end && *p == '"') {
                size_t mcap = (size_t)(end - p) + 16u;
                char *msg = (char *)malloc(mcap);
                size_t ml = 0u;
                if (!msg) return DORY2_ERR_NOMEM;
                bool ok = dory2_json_parse_string(&p, end, msg, mcap, &ml);
                if (!ok) { free(msg); return DORY2_ERR_FORMAT; }
                ok = append_cstr(out_prompt, out_cap, &pos, "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n") &&
                     append_str(out_prompt, out_cap, &pos, msg, ml) &&
                     append_cstr(out_prompt, out_cap, &pos, "<|im_end|>\n") &&
                     append_cstr(out_prompt, out_cap, &pos, think ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think></think>");
                free(msg);
                if (!ok) return DORY2_ERR_CAPACITY;
                if (out_len) *out_len = pos;
                return DORY2_OK;
            }
        } else if (strcmp(key, "tools") == 0 && p < end && *p == '[') {
            tools_start = p;
            if (!dory2_json_skip_value(&p, end)) return DORY2_ERR_FORMAT;
            tools_end = p;
            goto next_kv;
        } else if (strcmp(key, "enable_thinking") == 0) {
            if (!dory2_json_parse_bool(&p, end, &think)) return DORY2_ERR_FORMAT;
            goto next_kv;
        } else if (strcmp(key, "medium_effort") == 0) {
            if (!dory2_json_parse_bool(&p, end, &medium_effort)) return DORY2_ERR_FORMAT;
            goto next_kv;
        } else if (strcmp(key, "truncate_history_thinking") == 0) {
            if (!dory2_json_parse_bool(&p, end, &truncate_history_thinking)) return DORY2_ERR_FORMAT;
            goto next_kv;
        } else if (strcmp(key, "reasoning_effort") == 0 && p < end && *p == '"') {
            char eff[32] = "";
            if (!dory2_json_parse_string(&p, end, eff, sizeof(eff), NULL)) return DORY2_ERR_FORMAT;
            (void)apply_reasoning_effort(eff, &medium_effort);
            goto next_kv;
        } else if (strcmp(key, "chat_template_kwargs") == 0 && p < end && *p == '{') {
            ++p;
            for (;;) {
                p = dory2_json_skip_ws(p, end);
                if (p >= end) return DORY2_ERR_FORMAT;
                if (*p == '}') { ++p; break; }
                char kw[64];
                if (!dory2_json_parse_string(&p, end, kw, sizeof(kw), NULL)) return DORY2_ERR_FORMAT;
                p = dory2_json_skip_ws(p, end);
                if (p >= end || *p != ':') return DORY2_ERR_FORMAT;
                ++p; p = dory2_json_skip_ws(p, end);
                if (strcmp(kw, "enable_thinking") == 0) (void)dory2_json_parse_bool(&p, end, &think);
                else if (strcmp(kw, "medium_effort") == 0) (void)dory2_json_parse_bool(&p, end, &medium_effort);
                else if (strcmp(kw, "truncate_history_thinking") == 0) (void)dory2_json_parse_bool(&p, end, &truncate_history_thinking);
                else if (strcmp(kw, "reasoning_effort") == 0 && p < end && *p == '"') {
                    char eff[32] = "";
                    if (dory2_json_parse_string(&p, end, eff, sizeof(eff), NULL)) {
                        (void)apply_reasoning_effort(eff, &medium_effort);
                    }
                } else if (!dory2_json_skip_value(&p, end)) return DORY2_ERR_FORMAT;
                p = dory2_json_skip_ws(p, end);
                if (p < end && *p == ',') ++p;
            }
            goto next_kv;
        }
        if (!dory2_json_skip_value(&p, end)) return DORY2_ERR_FORMAT;
    next_kv:
        p = dory2_json_skip_ws(p, end);
        if (p < end && *p == ',') { ++p; continue; }
        if (p < end && *p == '}') break;
        return DORY2_ERR_FORMAT;
    }

    if (!msgs_start) return DORY2_ERR_FORMAT;

    /* Find index of last user message for optional medium_effort suffix */
    int last_user_idx = -1, scan_idx = 0;
    const char *sp = msgs_start + 1;
    while (sp < end) {
        sp = dory2_json_skip_ws(sp, end);
        if (sp >= end || *sp == ']') break;
        if (*sp != '{') return DORY2_ERR_FORMAT;
        ++sp;
        char srole[32] = "";
        for (;;) {
            sp = dory2_json_skip_ws(sp, end);
            if (sp >= end) return DORY2_ERR_FORMAT;
            if (*sp == '}') { ++sp; break; }
            char mk[64];
            if (!dory2_json_parse_string(&sp, end, mk, sizeof(mk), NULL)) return DORY2_ERR_FORMAT;
            sp = dory2_json_skip_ws(sp, end);
            if (sp >= end || *sp != ':') return DORY2_ERR_FORMAT;
            ++sp; sp = dory2_json_skip_ws(sp, end);
            if (strcmp(mk, "role") == 0) {
                if (!dory2_json_parse_string(&sp, end, srole, sizeof(srole), NULL)) return DORY2_ERR_FORMAT;
            } else if (!dory2_json_skip_value(&sp, end)) return DORY2_ERR_FORMAT;
            sp = dory2_json_skip_ws(sp, end);
            if (sp < end && *sp == ',') ++sp;
        }
        if (strcmp(srole, "user") == 0) last_user_idx = scan_idx;
        ++scan_idx;
        sp = dory2_json_skip_ws(sp, end);
        if (sp < end && *sp == ',') ++sp;
    }

    p = msgs_start + 1;
    bool first = true;
    bool has_system = false;
    bool in_tool_group = false;
    int msg_idx = 0;
    size_t content_cap = req_len + 64u;
    size_t reas_cap = req_len + 64u;
    size_t tool_xml_cap = req_len * 3u + 4096u;
    char *content = (char *)malloc(content_cap);
    char *reas = (char *)malloc(reas_cap);
    char *tool_xml = (char *)malloc(tool_xml_cap);
    if (!content || !reas || !tool_xml) { free(content); free(reas); free(tool_xml); return DORY2_ERR_NOMEM; }

    for (;;) {
        p = dory2_json_skip_ws(p, end);
        if (p >= end) { free(content); free(reas); free(tool_xml); return DORY2_ERR_FORMAT; }
        if (*p == ']') break;
        if (*p != '{') { free(content); free(reas); free(tool_xml); return DORY2_ERR_FORMAT; }
        ++p;
        char role[32] = "";
        content[0] = '\0'; size_t clen = 0u;
        reas[0] = '\0'; size_t rlen = 0u;
        tool_xml[0] = '\0'; size_t txlen = 0u;
        for (;;) {
            p = dory2_json_skip_ws(p, end);
            if (p >= end) { free(content); free(reas); free(tool_xml); return DORY2_ERR_FORMAT; }
            if (*p == '}') { ++p; break; }
            char mk[64];
            if (!dory2_json_parse_string(&p, end, mk, sizeof(mk), NULL)) { free(content); free(reas); free(tool_xml); return DORY2_ERR_FORMAT; }
            p = dory2_json_skip_ws(p, end);
            if (p >= end || *p != ':') { free(content); free(reas); free(tool_xml); return DORY2_ERR_FORMAT; }
            ++p; p = dory2_json_skip_ws(p, end);
            if (strcmp(mk, "role") == 0) {
                if (!dory2_json_parse_string(&p, end, role, sizeof(role), NULL)) { free(content); free(reas); free(tool_xml); return DORY2_ERR_FORMAT; }
            } else if (strcmp(mk, "content") == 0 && *p == '"') {
                if (!dory2_json_parse_string(&p, end, content, content_cap, &clen)) { free(content); free(reas); free(tool_xml); return DORY2_ERR_FORMAT; }
            } else if (strcmp(mk, "content") == 0 && *p == '[') {
                if (!append_content_array(&p, end, content, content_cap, &clen)) { free(content); free(reas); free(tool_xml); return DORY2_ERR_FORMAT; }
            } else if (strcmp(mk, "reasoning_content") == 0 && *p == '"') {
                if (!dory2_json_parse_string(&p, end, reas, reas_cap, &rlen)) { free(content); free(reas); free(tool_xml); return DORY2_ERR_FORMAT; }
            } else if (strcmp(mk, "tool_calls") == 0 && *p == '[') {
                const char *tc_s = p;
                if (!dory2_json_skip_value(&p, end)) { free(content); free(reas); free(tool_xml); return DORY2_ERR_FORMAT; }
                if (!append_assistant_tool_calls(tool_fmt, tc_s, p, tool_xml, tool_xml_cap, &txlen)) {
                    free(content); free(reas); free(tool_xml); return DORY2_ERR_CAPACITY;
                }
            } else {
                if (!dory2_json_skip_value(&p, end)) { free(content); free(reas); free(tool_xml); return DORY2_ERR_FORMAT; }
            }
            p = dory2_json_skip_ws(p, end);
            if (p < end && *p == ',') ++p;
        }
        bool ok = true;
        if (first && strcmp(role, "system") == 0) {
            has_system = true;
            ok = append_cstr(out_prompt, out_cap, &pos, "<|im_start|>system\n") &&
                 append_str(out_prompt, out_cap, &pos, content, clen) &&
                 append_tools_block(tool_fmt, clen > 0u, tools_start, tools_end, out_prompt, out_cap, &pos) &&
                 append_cstr(out_prompt, out_cap, &pos, "<|im_end|>\n");
        } else {
            if (first && !has_system) {
                has_system = true;
                ok = append_cstr(out_prompt, out_cap, &pos, "<|im_start|>system\n") &&
                     append_tools_block(tool_fmt, false, tools_start, tools_end, out_prompt, out_cap, &pos) &&
                     append_cstr(out_prompt, out_cap, &pos, "<|im_end|>\n");
            }
            if (ok && in_tool_group && strcmp(role, "tool") != 0) {
                ok = append_cstr(out_prompt, out_cap, &pos, "<|im_end|>\n");
                in_tool_group = false;
            }
            if (ok && strcmp(role, "tool") == 0) {
                if (!in_tool_group) {
                    ok = append_cstr(out_prompt, out_cap, &pos, "<|im_start|>user\n");
                    in_tool_group = true;
                }
                if (ok) {
                    ok = append_cstr(out_prompt, out_cap, &pos, "<tool_response>\n") &&
                         append_str(out_prompt, out_cap, &pos, content, clen) &&
                         append_cstr(out_prompt, out_cap, &pos, "\n</tool_response>\n");
                }
            } else if (ok && strcmp(role, "assistant") == 0) {
                /* Match chat_template.jinja:102-160 byte-for-byte */
                d2_sbuf_t eff = { NULL, 0u, 0u };
                const char *tr = reas;
                size_t trl = rlen;
                trim_ws(&tr, &trl);
                if (trl > 0u) {
                    ok = sbuf_append_cstr(&eff, "<think>\n") &&
                         sbuf_append(&eff, reas, rlen) &&
                         sbuf_append_cstr(&eff, "</think>") &&
                         sbuf_append(&eff, content, clen);
                } else {
                    bool has_tk = (find_mem(content, clen, "<think>") != NULL) ||
                                  (find_mem(content, clen, "</think>") != NULL);
                    if (!has_tk) {
                        ok = sbuf_append_cstr(&eff, "<think></think>") &&
                             sbuf_append(&eff, content, clen);
                    } else {
                        ok = sbuf_append(&eff, content, clen);
                    }
                }
                bool trunc_hist = (truncate_history_thinking && msg_idx < last_user_idx);
                if (ok && txlen > 0u) {
                    ok = append_cstr(out_prompt, out_cap, &pos, "<|im_start|>assistant\n");
                    const char *te = eff.data ? eff.data : "";
                    size_t tel = eff.len;
                    trim_ws(&te, &tel);
                    if (ok && tel > 0u) {
                        if (!trunc_hist) {
                            ok = append_str(out_prompt, out_cap, &pos, te, tel) &&
                                 append_cstr(out_prompt, out_cap, &pos, "\n");
                        } else {
                            const char *base = eff.data ? eff.data : "";
                            const char *p_close = find_last_mem(base, eff.len, "</think>");
                            const char *tail = base;
                            size_t tail_len = eff.len;
                            if (p_close) {
                                tail = p_close + 8;
                                tail_len = (size_t)((base + eff.len) - tail);
                            } else {
                                const char *p_open = find_mem(base, eff.len, "<think>");
                                if (p_open) {
                                    tail = base;
                                    tail_len = (size_t)(p_open - base);
                                }
                            }
                            ok = append_cstr(out_prompt, out_cap, &pos, "<think></think>") &&
                                 append_str(out_prompt, out_cap, &pos, tail, tail_len) &&
                                 append_cstr(out_prompt, out_cap, &pos, "\n");
                        }
                    } else if (ok) {
                        ok = append_cstr(out_prompt, out_cap, &pos, "<think></think>");
                    }
                    if (ok) ok = append_str(out_prompt, out_cap, &pos, tool_xml, txlen);
                    if (ok) ok = append_cstr(out_prompt, out_cap, &pos, "<|im_end|>\n");
                } else if (ok) {
                    if (!trunc_hist) {
                        const char *te = eff.data ? eff.data : "";
                        size_t tel = eff.len;
                        trim_ws(&te, &tel);
                        ok = append_cstr(out_prompt, out_cap, &pos, "<|im_start|>assistant\n") &&
                             append_str(out_prompt, out_cap, &pos, te, tel) &&
                             append_cstr(out_prompt, out_cap, &pos, "<|im_end|>\n");
                    } else {
                        const char *base = eff.data ? eff.data : "";
                        const char *p_open = find_mem(base, eff.len, "<think>");
                        const char *p_close = find_last_mem(base, eff.len, "</think>");
                        d2_sbuf_t stripped = { NULL, 0u, 0u };
                        if (p_open && p_close) {
                            const char *tail = p_close + 8;
                            size_t tail_len = (size_t)((base + eff.len) - tail);
                            ok = sbuf_append_cstr(&stripped, "<think></think>") &&
                                 sbuf_append(&stripped, tail, tail_len);
                        } else {
                            ok = sbuf_append(&stripped, base, eff.len);
                        }
                        if (ok) {
                            const char *tc = stripped.data ? stripped.data : "";
                            size_t tcl = stripped.len;
                            trim_ws(&tc, &tcl);
                            ok = append_cstr(out_prompt, out_cap, &pos, "<|im_start|>assistant\n") &&
                                 append_str(out_prompt, out_cap, &pos, tc, tcl) &&
                                 append_cstr(out_prompt, out_cap, &pos, "<|im_end|>\n");
                        }
                        sbuf_free(&stripped);
                    }
                }
                sbuf_free(&eff);
            } else if (ok) {
                ok = append_cstr(out_prompt, out_cap, &pos, "<|im_start|>") &&
                     append_cstr(out_prompt, out_cap, &pos, role[0] ? role : "user") &&
                     append_cstr(out_prompt, out_cap, &pos, "\n") &&
                     append_str(out_prompt, out_cap, &pos, content, clen);
                if (ok && medium_effort && strcmp(role, "user") == 0 && msg_idx == last_user_idx) {
                    ok = append_cstr(out_prompt, out_cap, &pos, "\n\n{reasoning effort: efficient}");
                }
                if (ok) ok = append_cstr(out_prompt, out_cap, &pos, "<|im_end|>\n");
            }
        }
        if (!ok) { free(content); free(reas); free(tool_xml); return DORY2_ERR_CAPACITY; }
        first = false;
        ++msg_idx;
        p = dory2_json_skip_ws(p, end);
        if (p < end && *p == ',') ++p;
    }

    if (in_tool_group) {
        if (!append_cstr(out_prompt, out_cap, &pos, "<|im_end|>\n")) {
            free(content); free(reas); free(tool_xml); return DORY2_ERR_CAPACITY;
        }
    }

    free(content);
    free(reas);
    free(tool_xml);
    const char *gen_prompt = think ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think></think>";
    if (!append_cstr(out_prompt, out_cap, &pos, gen_prompt)) return DORY2_ERR_CAPACITY;
    if (out_len) *out_len = pos;
    return DORY2_OK;
}

dory2_status_t dory2_chat_render_request_json(
    const char *req_json, size_t req_len, bool enable_thinking,
    char *out_prompt, size_t out_cap, size_t *out_len)
{
    return dory2_chat_render_request_json_ex(
        req_json, req_len, enable_thinking, DORY2_TOOL_FMT_DORY2_XML,
        out_prompt, out_cap, out_len);
}

/* ---------- Output parsing: XML <tool_call>, Mistral, OpenAI, strict bare-JSON ---------- */

static bool is_strict_json_number(const char *s, size_t len, bool integer_only) {
    if (len == 0u) return false;
    size_t i = 0u;
    if (s[i] == '-') { if (++i >= len) return false; }
    if (s[i] == '0') {
        ++i;
        if (i < len && isdigit((unsigned char)s[i])) return false; /* leading zero */
    } else if (isdigit((unsigned char)s[i])) {
        while (i < len && isdigit((unsigned char)s[i])) ++i;
    } else {
        return false;
    }
    if (i < len && s[i] == '.') {
        if (integer_only) return false;
        if (++i >= len || !isdigit((unsigned char)s[i])) return false;
        while (i < len && isdigit((unsigned char)s[i])) ++i;
    }
    if (i < len && (s[i] == 'e' || s[i] == 'E')) {
        if (integer_only) return false;
        if (++i >= len) return false;
        if (s[i] == '+' || s[i] == '-') { if (++i >= len) return false; }
        if (!isdigit((unsigned char)s[i])) return false;
        while (i < len && isdigit((unsigned char)s[i])) ++i;
    }
    return i == len;
}

static bool is_valid_json_container(const char *s, size_t len, char open_ch) {
    if (len < 2u || s[0] != open_ch) return false;
    const char *p = s, *e = s + len;
    return dory2_json_skip_value(&p, e) && dory2_json_skip_ws(p, e) == e;
}

static bool resolve_raw_json_param(const char *vs, size_t vl, const char *decl_type,
                                   const char **out_raw, size_t *out_len) {
    bool is_true  = (vl == 4u && strncasecmp(vs, "true", 4u) == 0);
    bool is_false = (vl == 5u && strncasecmp(vs, "false", 5u) == 0);
    bool is_null  = (vl == 4u && (strncasecmp(vs, "null", 4u) == 0 || strncasecmp(vs, "none", 4u) == 0));
    if (decl_type && decl_type[0]) {
        if (strcmp(decl_type, "string") == 0) return false;
        if (is_null) { *out_raw = "null"; *out_len = 4u; return true; }
        if (strcmp(decl_type, "boolean") == 0) {
            if (is_true)  { *out_raw = "true";  *out_len = 4u; return true; }
            if (is_false) { *out_raw = "false"; *out_len = 5u; return true; }
            return false;
        }
        if (strcmp(decl_type, "integer") == 0) {
            if (is_strict_json_number(vs, vl, true)) { *out_raw = vs; *out_len = vl; return true; }
            return false;
        }
        if (strcmp(decl_type, "number") == 0) {
            if (is_strict_json_number(vs, vl, false)) { *out_raw = vs; *out_len = vl; return true; }
            return false;
        }
        if (strcmp(decl_type, "array") == 0) {
            if (is_valid_json_container(vs, vl, '[')) { *out_raw = vs; *out_len = vl; return true; }
            return false;
        }
        if (strcmp(decl_type, "object") == 0) {
            if (is_valid_json_container(vs, vl, '{')) { *out_raw = vs; *out_len = vl; return true; }
            return false;
        }
        return false;
    }
    /* No schema: emit canonical JSON literals/containers; keep leading-zero strings quoted. */
    if (is_true)  { *out_raw = "true";  *out_len = 4u; return true; }
    if (is_false) { *out_raw = "false"; *out_len = 5u; return true; }
    if (is_null)  { *out_raw = "null";  *out_len = 4u; return true; }
    if (vl >= 2u && (vs[0] == '[' || vs[0] == '{') && is_valid_json_container(vs, vl, vs[0])) {
        *out_raw = vs; *out_len = vl; return true;
    }
    return false;
}

static bool parse_json_call_object(const char *os, const char *oe,
                                   const d2_decl_tools_t *decl, bool require_declared,
                                   size_t call_idx, dory2_parsed_tool_call_t *out) {
    const char *p = dory2_json_skip_ws(os, oe);
    if (p >= oe || *p != '{') return false;
    const char *obj_end = p;
    if (!dory2_json_skip_value(&obj_end, oe)) return false;
    if (dory2_json_skip_ws(obj_end, oe) != oe) return false;

    ++p;
    char tname[128] = "";
    const char *as = NULL, *ae = NULL;
    bool has_args = false;
    for (;;) {
        p = dory2_json_skip_ws(p, obj_end);
        if (p >= obj_end) return false;
        if (*p == '}') break;
        char jk[64];
        if (!dory2_json_parse_string(&p, obj_end, jk, sizeof(jk), NULL)) return false;
        p = dory2_json_skip_ws(p, obj_end);
        if (p >= obj_end || *p != ':') return false;
        ++p; p = dory2_json_skip_ws(p, obj_end);
        if (strcmp(jk, "name") == 0) {
            if (*p != '"' || !dory2_json_parse_string(&p, obj_end, tname, sizeof(tname), NULL)) return false;
        } else if (strcmp(jk, "arguments") == 0) {
            as = p;
            if (!dory2_json_skip_value(&p, obj_end)) return false;
            ae = p;
            has_args = true;
        } else if (!dory2_json_skip_value(&p, obj_end)) return false;
        p = dory2_json_skip_ws(p, obj_end);
        if (p < obj_end && *p == ',') ++p;
    }
    if (!tname[0]) return false;
    if (require_declared) {
        if (!has_args || !decl || !decl_tools_find(decl, tname)) return false;
        if (!(as < ae && (*as == '{' || *as == '"'))) return false;
    }

    memset(out, 0, sizeof(*out));
    strncpy(out->name, tname, sizeof(out->name) - 1u);
    out->name[sizeof(out->name) - 1u] = '\0';
    snprintf(out->id, sizeof(out->id), "call_%zu", call_idx);
    if (has_args && as && ae > as) {
        if (*as == '"') {
            size_t dcap = (size_t)(ae - as) + 16u;
            char *dbuf = (char *)malloc(dcap);
            size_t dlen = 0u;
            if (!dbuf) return false;
            const char *dp = as;
            bool ok = dory2_json_parse_string(&dp, ae, dbuf, dcap, &dlen) &&
                      is_valid_json_container(dbuf, dlen, '{');
            if (ok) {
                (void)store_parsed_args_json(out, dbuf, dlen);
            }
            free(dbuf);
            if (!ok) {
                if (require_declared) return false;
                (void)store_parsed_args_json(out, "{}", 2u);
            }
        } else {
            (void)store_parsed_args_json(out, as, (size_t)(ae - as));
        }
    } else {
        (void)store_parsed_args_json(out, "{}", 2u);
    }
    return true;
}

static size_t parse_xml_tool_calls(const char *body, size_t body_len,
                                   const d2_decl_tools_t *decl,
                                   char *out_content, size_t content_cap,
                                   dory2_parsed_tool_call_t *out_calls, size_t calls_cap) {
    const char *tc_pos = find_mem(body, body_len, "<tool_call>");
    if (!tc_pos) return 0u;
    size_t clen = (size_t)(tc_pos - body);
    if (out_content && content_cap > 0u) {
        size_t c = (clen < content_cap - 1u) ? clen : (content_cap - 1u);
        memcpy(out_content, body, c);
        out_content[c] = '\0';
    }
    size_t n_calls = 0u;
    const char *cur = tc_pos, *bend = body + body_len;
    while (cur < bend && n_calls < calls_cap && out_calls) {
        const char *open_tc = find_mem(cur, (size_t)(bend - cur), "<tool_call>");
        if (!open_tc) break;
        const char *close_tc = find_mem(open_tc + 11, (size_t)(bend - (open_tc + 11)), "</tool_call>");
        if (!close_tc) break;
        const char *inner = open_tc + 11;
        size_t inner_len = (size_t)(close_tc - inner);
        const char *fn = find_mem(inner, inner_len, "<function=");
        if (fn) {
            fn += 10;
            const char *fn_gt = (const char *)memchr(fn, '>', (size_t)(close_tc - fn));
            if (fn_gt) {
                memset(&out_calls[n_calls], 0, sizeof(out_calls[n_calls]));
                size_t nl = (size_t)(fn_gt - fn);
                if (nl >= sizeof(out_calls[n_calls].name)) nl = sizeof(out_calls[n_calls].name) - 1u;
                memcpy(out_calls[n_calls].name, fn, nl);
                out_calls[n_calls].name[nl] = '\0';
                const d2_decl_tool_t *dtool = decl_tools_find(decl, out_calls[n_calls].name);
                snprintf(out_calls[n_calls].id, sizeof(out_calls[n_calls].id), "call_%zu", n_calls);
                const char *fn_end = find_mem(fn_gt + 1, (size_t)(close_tc - (fn_gt + 1)), "</function>");
                const char *pend = fn_end ? fn_end : close_tc;
                d2_sbuf_t ab = { NULL, 0u, 0u };
                (void)sbuf_append_cstr(&ab, "{");
                const char *pp = fn_gt + 1;
                bool first_p = true;
                while (pp < pend) {
                    const char *po = find_mem(pp, (size_t)(pend - pp), "<parameter=");
                    if (!po) break;
                    po += 11;
                    const char *pgt = (const char *)memchr(po, '>', (size_t)(pend - po));
                    if (!pgt) break;
                    const char *pc = find_mem(pgt + 1, (size_t)(pend - (pgt + 1)), "</parameter>");
                    if (!pc) break;
                    if (!first_p) (void)sbuf_append_cstr(&ab, ",");
                    first_p = false;
                    char pk[128]; size_t pkl = (size_t)(pgt - po);
                    if (pkl >= sizeof(pk)) pkl = sizeof(pk) - 1u;
                    memcpy(pk, po, pkl); pk[pkl] = '\0';
                    const char *vs = pgt + 1; size_t vl = (size_t)(pc - vs);
                    while (vl > 0u && (*vs == '\n' || *vs == '\r')) { ++vs; --vl; }
                    while (vl > 0u && (vs[vl - 1u] == '\n' || vs[vl - 1u] == '\r')) --vl;
                    const char *ptype = decl_tool_param_type(dtool, pk);
                    const char *tvs = vs; size_t tvl = vl;
                    trim_ws(&tvs, &tvl);
                    char kesc[256]; dory2_json_escape(pk, strlen(pk), kesc, sizeof(kesc));
                    (void)sbuf_append_cstr(&ab, "\"");
                    (void)sbuf_append_cstr(&ab, kesc);
                    const char *raw_v = NULL; size_t raw_l = 0u;
                    if (resolve_raw_json_param(tvs, tvl, ptype, &raw_v, &raw_l)) {
                        (void)sbuf_append_cstr(&ab, "\":");
                        (void)sbuf_append(&ab, raw_v, raw_l);
                    } else {
                        size_t ecap = vl * 6u + 16u;
                        char stack_esc[2048];
                        char *esc = (ecap <= sizeof(stack_esc)) ? stack_esc : (char *)malloc(ecap);
                        if (esc) {
                            size_t elen = dory2_json_escape(vs, vl, esc, ecap);
                            (void)sbuf_append_cstr(&ab, "\":\"");
                            (void)sbuf_append(&ab, esc, elen < ecap ? elen : (ecap - 1u));
                            (void)sbuf_append_cstr(&ab, "\"");
                            if (esc != stack_esc) free(esc);
                        }
                    }
                    pp = pc + 12;
                }
                (void)sbuf_append_cstr(&ab, "}");
                if (ab.data) (void)store_parsed_args_json(&out_calls[n_calls], ab.data, ab.len);
                else (void)store_parsed_args_json(&out_calls[n_calls], "{}", 2u);
                sbuf_free(&ab);
                ++n_calls;
            }
        } else if (parse_json_call_object(inner, close_tc, decl, false, n_calls, &out_calls[n_calls])) {
            ++n_calls;
        }
        cur = close_tc + 12;
    }
    return n_calls;
}

static size_t parse_mistral_tool_calls(const char *body, size_t body_len,
                                       const d2_decl_tools_t *decl,
                                       char *out_content, size_t content_cap,
                                       dory2_parsed_tool_call_t *out_calls, size_t calls_cap) {
    const char *mp = find_mem(body, body_len, "[TOOL_CALLS]");
    if (!mp) return 0u;
    const char *bend = body + body_len;
    const char *arr = dory2_json_skip_ws(mp + 12, bend);
    if (arr >= bend || *arr != '[') return 0u;
    const char *arr_end = arr;
    if (!dory2_json_skip_value(&arr_end, bend)) return 0u;

    size_t n_calls = 0u;
    const char *p = arr + 1;
    while (p < arr_end && n_calls < calls_cap && out_calls) {
        p = dory2_json_skip_ws(p, arr_end);
        if (p >= arr_end || *p == ']') break;
        const char *os = p;
        if (!dory2_json_skip_value(&p, arr_end)) break;
        if (parse_json_call_object(os, p, decl, false, n_calls, &out_calls[n_calls])) {
            ++n_calls;
        }
        p = dory2_json_skip_ws(p, arr_end);
        if (p < arr_end && *p == ',') ++p;
    }
    if (n_calls > 0u && out_content && content_cap > 0u) {
        size_t clen = (size_t)(mp - body);
        size_t c = (clen < content_cap - 1u) ? clen : (content_cap - 1u);
        memcpy(out_content, body, c);
        out_content[c] = '\0';
    }
    return n_calls;
}

static size_t parse_openai_tool_calls_wrapper(const char *body, size_t body_len,
                                              const d2_decl_tools_t *decl,
                                              char *out_content, size_t content_cap,
                                              dory2_parsed_tool_call_t *out_calls, size_t calls_cap) {
    if (!out_calls || calls_cap == 0u) return 0u;
    const char *ts = body;
    size_t tl = body_len;
    trim_ws(&ts, &tl);
    if (tl < 2u || ts[0] != '{' || ts[tl - 1u] != '}') return 0u;
    const char *te = ts + tl;
    const char *p = ts + 1;
    for (;;) {
        p = dory2_json_skip_ws(p, te);
        if (p >= te || *p == '}') break;
        char k[64];
        if (!dory2_json_parse_string(&p, te, k, sizeof(k), NULL)) break;
        p = dory2_json_skip_ws(p, te);
        if (p >= te || *p != ':') break;
        ++p; p = dory2_json_skip_ws(p, te);
        if (strcmp(k, "tool_calls") == 0 && *p == '[') {
            const char *ae = p;
            if (!dory2_json_skip_value(&ae, te)) break;
            size_t n_calls = 0u;
            const char *q = p + 1;
            while (q < ae && n_calls < calls_cap) {
                q = dory2_json_skip_ws(q, ae);
                if (q >= ae || *q == ']') break;
                const char *os = q;
                if (!dory2_json_skip_value(&q, ae)) break;
                if (parse_json_call_object(os, q, decl, decl && decl->n > 0u, n_calls, &out_calls[n_calls])) {
                    ++n_calls;
                }
                q = dory2_json_skip_ws(q, ae);
                if (q < ae && *q == ',') ++q;
            }
            if (n_calls > 0u && out_content && content_cap > 0u) out_content[0] = '\0';
            return n_calls;
        }
        if (!dory2_json_skip_value(&p, te)) break;
        p = dory2_json_skip_ws(p, te);
        if (p < te && *p == ',') ++p;
    }
    return 0u;
}

static size_t parse_openai_or_bare_json_call(const char *body, size_t body_len,
                                             const d2_decl_tools_t *decl, bool require_declared,
                                             char *out_content, size_t content_cap,
                                             dory2_parsed_tool_call_t *out_calls, size_t calls_cap) {
    if (!out_calls || calls_cap == 0u) return 0u;
    const char *ts = body;
    size_t tl = body_len;
    trim_ws(&ts, &tl);
    if (tl < 2u || ts[0] != '{' || ts[tl - 1u] != '}') return 0u;
    const char *te = ts + tl;
    if (parse_json_call_object(ts, te, decl, require_declared, 0u, &out_calls[0])) {
        if (out_content && content_cap > 0u) out_content[0] = '\0';
        return 1u;
    }
    if (require_declared) return 0u; /* bare fallback only matches {"name":"<decl>","arguments":{...}} */
    return parse_openai_tool_calls_wrapper(ts, tl, decl, out_content, content_cap, out_calls, calls_cap);
}

size_t dory2_chat_parse_output_ex(
    const char *raw_utf8, size_t raw_len,
    dory2_tool_format_t tool_fmt,
    const char *req_json, size_t req_len,
    char *out_reasoning, size_t reasoning_cap,
    char *out_content, size_t content_cap,
    dory2_parsed_tool_call_t *out_calls, size_t calls_cap)
{
    if (out_reasoning && reasoning_cap > 0u) out_reasoning[0] = '\0';
    if (out_content && content_cap > 0u) out_content[0] = '\0';
    if (!raw_utf8 || raw_len == 0u) return 0u;

    size_t len = raw_len;
    const char *end_tag = "<|im_end|>";
    size_t el = strlen(end_tag);
    if (len >= el && memcmp(raw_utf8 + len - el, end_tag, el) == 0) len -= el;

    const char *end = raw_utf8 + len;
    const char *start = raw_utf8;
    const char *tk_open = find_mem(start, (size_t)(end - start), "<think>");
    if (tk_open) start = tk_open + 7;

    const char *tk_close = find_mem(start, (size_t)(end - start), "</think>");
    const char *body = start;
    size_t body_len = (size_t)(end - start);
    if (tk_close) {
        size_t rlen = (size_t)(tk_close - start);
        if (out_reasoning && reasoning_cap > 0u) {
            size_t c = (rlen < reasoning_cap - 1u) ? rlen : (reasoning_cap - 1u);
            memcpy(out_reasoning, start, c);
            out_reasoning[c] = '\0';
        }
        body = tk_close + 8;
        while (body < end && (*body == '\n' || *body == '\r')) ++body;
        body_len = (size_t)(end - body);
    }

    d2_decl_tools_t decl;
    parse_decl_tools_from_req(req_json, req_len, &decl);

    size_t n_calls = 0u;
    switch (tool_fmt) {
        case DORY2_TOOL_FMT_MISTRAL_JSON:
            n_calls = parse_mistral_tool_calls(body, body_len, &decl, out_content, content_cap, out_calls, calls_cap);
            if (n_calls == 0u) {
                n_calls = parse_xml_tool_calls(body, body_len, &decl, out_content, content_cap, out_calls, calls_cap);
            }
            break;
        case DORY2_TOOL_FMT_OPENAI_JSON:
            n_calls = parse_openai_or_bare_json_call(body, body_len, &decl, decl.n > 0u, out_content, content_cap, out_calls, calls_cap);
            if (n_calls == 0u && decl.n > 0u) {
                n_calls = parse_openai_tool_calls_wrapper(body, body_len, &decl, out_content, content_cap, out_calls, calls_cap);
            }
            if (n_calls == 0u) {
                n_calls = parse_xml_tool_calls(body, body_len, &decl, out_content, content_cap, out_calls, calls_cap);
            }
            break;
        case DORY2_TOOL_FMT_AUTO:
        case DORY2_TOOL_FMT_DORY2_XML:
            n_calls = parse_xml_tool_calls(body, body_len, &decl, out_content, content_cap, out_calls, calls_cap);
            if (n_calls == 0u && decl.n > 0u) {
                /* Safe bare-JSON fallback ONLY when caller declared tools and entire trimmed body matches one. */
                n_calls = parse_openai_or_bare_json_call(body, body_len, &decl, true, out_content, content_cap, out_calls, calls_cap);
            }
            break;
    }

    decl_tools_free(&decl);
    if (n_calls == 0u && out_content && content_cap > 0u) {
        size_t c = (body_len < content_cap - 1u) ? body_len : (content_cap - 1u);
        memcpy(out_content, body, c);
        out_content[c] = '\0';
    }
    return n_calls;
}

size_t dory2_chat_parse_output(
    const char *raw_utf8, size_t raw_len,
    char *out_reasoning, size_t reasoning_cap,
    char *out_content, size_t content_cap,
    dory2_parsed_tool_call_t *out_calls, size_t calls_cap)
{
    return dory2_chat_parse_output_ex(
        raw_utf8, raw_len, DORY2_TOOL_FMT_DORY2_XML, NULL, 0u,
        out_reasoning, reasoning_cap, out_content, content_cap, out_calls, calls_cap);
}
