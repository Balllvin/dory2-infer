#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#else
#define _GNU_SOURCE 1
#endif

#include "dory2_common.h"
#include "dory2_config.h"
#include "dory2_router.h"
#include "dory2_sdl_probe.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#ifdef __APPLE__
#include <sys/event.h>
#endif
#include <sys/resource.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

/* --------------------------------------------------------------------------
 * Pure-C11 Non-Blocking kqueue HTTP/1.1 + SSE Server
 *
 * Endpoints:
 *   GET  /health
 *   GET  /metrics                       (Prometheus text, or ?format=json)
 *   GET  /slots                         (live scheduler slot snapshot JSON)
 *   GET  /v1/models
 *   POST /v1/chat/completions           (SSE + tool_calls + reasoning_content)
 *   POST /v1/completions                (SSE + text completion)
 *   POST /v1/responses                  (OpenAI Responses API compat + SSE)
 *   GET  /v1/admin/metrics | /admin/metrics
 *   POST /v1/admin/metrics/reset | /admin/metrics/reset
 *   POST /v1/admin/offload | /admin/offload
 *   POST /v1/admin/onload  | /admin/onload
 *
 * Headers:
 *   X-Sun-Priority / X-Harbor-Priority (0..3)
 *   X-Sun-Prefix-Key / X-Harbor-Prefix-Key
 *   X-Sun-No-Cache: 1
 *
 * Strict hardening: oversized header 431, duplicate/negative/overflow
 * Content-Length 400, strict chunked decoding, invalid UTF-8 400,
 * prompt >= max_ctx 400, immediate EV_EOF cancel signaling.
 * -------------------------------------------------------------------------- */

#define D2_MAX_HDR_BYTES (64u * 1024u)
#define D2_MAX_HDR_LINES 128u
#define D2_MAX_EVENTS    128

typedef struct d2_req_job {
    dory2_server_t *srv;
    int             fd;
    char            method[16];
    char            path[256];
    char            query[256];
    char           *body;
    size_t          body_len;
    uint32_t        priority;
    bool            no_cache;
    char            prefix_key[128];
    volatile int    cancel_flag;
    atomic_bool     done;
    struct d2_conn *owner;
} d2_req_job_t;

typedef struct d2_conn {
    int           fd;
    char         *rbuf;
    size_t        rlen;
    size_t        rcap;
    bool          hdr_done;
    size_t        hdr_len;
    size_t        body_expected;
    bool          chunked;
    uint32_t      priority;
    bool          no_cache;
    bool          want_json_metrics;
    char          prefix_key[128];
    char          method[16];
    char          path[256];
    char          query[256];
    bool          dispatched;
    d2_req_job_t *job;
} d2_conn_t;

typedef struct dory2_pending_req {
    const dory2_gen_request_t *req;
    dory2_token_cb_t           cb;
    void                      *cb_ctx;
    dory2_gen_stats_t         *stats;
    dory2_status_t             status;
    bool                       done;
    pthread_cond_t             done_cv;
    struct dory2_pending_req  *next;
} dory2_pending_req_t;

struct dory2_server {
    dory2_server_config_t cfg;
    dory2_backend_ops_t   ops;
    void                 *backend_ctx;
    int                   listen_fd;
    int                   kq;
    atomic_bool           stop_flag;
    pthread_mutex_t       gen_mu;
    pthread_mutex_t       conn_mu;
    d2_conn_t           **conns;
    size_t                n_conns;
    size_t                cap_conns;
    pthread_mutex_t       q_mu;
    pthread_cond_t        q_cv;
    pthread_t             batch_th;
    bool                  batch_started;
    dory2_pending_req_t  *q_head, *q_tail;
    size_t                q_len;
    atomic_uint_fast64_t  req_seq;
};

static int set_nonblock(int fd) {
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl < 0) return -1;
    return fcntl(fd, F_SETFL, fl | O_NONBLOCK);
}

static bool send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    int eagain_tries = 0;
    while (done < len) {
#ifdef MSG_NOSIGNAL
        ssize_t w = send(fd, p + done, len - done, MSG_NOSIGNAL);
#else
        ssize_t w = send(fd, p + done, len - done, 0);
#endif
        if (w > 0) { done += (size_t)w; eagain_tries = 0; continue; }
        if (w < 0 && errno == EINTR) continue;
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (++eagain_tries > 200) return false;
            struct pollfd pf = { fd, POLLOUT, 0 };
            (void)poll(&pf, 1, 10);
            continue;
        }
        return false;
    }
    return true;
}

static void send_http(int fd, int code, const char *status, const char *ctype, const char *body, size_t blen) {
    char hdr[512];
    int hl = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
        code, status, ctype, blen);
    if (hl > 0 && send_all(fd, hdr, (size_t)hl) && blen > 0u) {
        (void)send_all(fd, body, blen);
    }
    if (code >= 400) {
        /* Graceful half-close + drain so clients sending large rejected bodies read HTTP 4xx instead of RST */
        (void)shutdown(fd, SHUT_WR);
        char sink[4096];
        for (int i = 0; i < 64; ++i) {
            ssize_t r = recv(fd, sink, sizeof(sink), 0);
            if (r <= 0) break;
        }
    }
}

static void send_err_json(int fd, int code, const char *status, const char *msg) {
    char esc[256];
    dory2_json_escape(msg ? msg : "error", strlen(msg ? msg : "error"), esc, sizeof(esc));
    char body[384];
    int bl = snprintf(body, sizeof(body), "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\"}}", esc);
    send_http(fd, code, status, "application/json", body, bl > 0 ? (size_t)bl : 0u);
}

static bool valid_utf8(const uint8_t *s, size_t len) {
    size_t i = 0u;
    while (i < len) {
        uint8_t c = s[i];
        if (c < 0x80u) { ++i; continue; }
        if ((c & 0xE0u) == 0xC0u) {
            if (i + 1u >= len || c < 0xC2u || (s[i + 1u] & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if ((c & 0xF0u) == 0xE0u) {
            if (i + 2u >= len || (s[i + 1u] & 0xC0u) != 0x80u || (s[i + 2u] & 0xC0u) != 0x80u) return false;
            uint32_t cp = ((uint32_t)(c & 0x0Fu) << 12) | ((uint32_t)(s[i + 1u] & 0x3Fu) << 6) | (s[i + 2u] & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
            i += 3u;
        } else if ((c & 0xF8u) == 0xF0u) {
            if (i + 3u >= len || c > 0xF4u || (s[i + 1u] & 0xC0u) != 0x80u ||
                (s[i + 2u] & 0xC0u) != 0x80u || (s[i + 3u] & 0xC0u) != 0x80u) return false;
            uint32_t cp = ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)(s[i + 1u] & 0x3Fu) << 12) |
                          ((uint32_t)(s[i + 2u] & 0x3Fu) << 6) | (s[i + 3u] & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

static const char *find_header_ci(const char *hdr, size_t hdr_len, const char *name, size_t *out_vlen) {
    size_t nlen = strlen(name);
    const char *p = hdr;
    const char *end = hdr + hdr_len;
    const char *hit = NULL;
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        if (!nl) break;
        const char *line = nl + 1;
        if (line >= end) break;
        const char *le = (const char *)memchr(line, '\n', (size_t)(end - line));
        if (!le) le = end;
        const char *trim_e = (le > line && le[-1] == '\r') ? (le - 1) : le;
        if ((size_t)(trim_e - line) > nlen && strncasecmp(line, name, nlen) == 0 && line[nlen] == ':') {
            const char *v = line + nlen + 1;
            while (v < trim_e && (*v == ' ' || *v == '\t')) ++v;
            while (trim_e > v && (trim_e[-1] == ' ' || trim_e[-1] == '\t')) --trim_e;
            if (hit) { /* Duplicate header: signal via special sentinel */
                if (out_vlen) *out_vlen = SIZE_MAX;
                return hit;
            }
            hit = v;
            if (out_vlen) *out_vlen = (size_t)(trim_e - v);
        }
        p = le;
    }
    return hit;
}

static int parse_chunked_body(const char *src, size_t src_len, size_t max_body, char **out, size_t *out_len) {
    /* Returns: 1 = complete, 0 = need more bytes, -1 = malformed/too large */
    size_t pos = 0u, cap = 4096u, len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) return -1;
    for (;;) {
        const char *nl = NULL;
        for (size_t i = pos; i + 1u < src_len; ++i) {
            if (src[i] == '\r' && src[i + 1u] == '\n') { nl = src + i; break; }
        }
        if (!nl) { free(buf); return 0; }
        size_t lsz = (size_t)(nl - (src + pos));
        if (lsz == 0u || lsz > 64u) { free(buf); return -1; }
        size_t ch_sz = 0u;
        bool any_hex = false;
        for (size_t i = 0u; i < lsz; ++i) {
            char c = src[pos + i];
            if (c == ';') break;
            int hv = -1;
            if (c >= '0' && c <= '9') hv = c - '0';
            else if (c >= 'a' && c <= 'f') hv = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') hv = c - 'A' + 10;
            else if (c == ' ' || c == '\t') continue;
            else { free(buf); return -1; }
            if (ch_sz > (SIZE_MAX >> 4)) { free(buf); return -1; }
            ch_sz = (ch_sz << 4) | (size_t)hv;
            any_hex = true;
        }
        if (!any_hex) { free(buf); return -1; }
        pos = (size_t)((nl + 2) - src);
        if (ch_sz == 0u) {
            if (src_len - pos < 2u) { free(buf); return 0; }
            if (src[pos] != '\r' || src[pos + 1u] != '\n') { free(buf); return -1; }
            buf[len] = '\0';
            *out = buf;
            *out_len = len;
            return 1;
        }
        if (ch_sz > max_body || len > max_body - ch_sz) { free(buf); return -1; }
        if (src_len - pos < ch_sz + 2u) { free(buf); return 0; }
        if (src[pos + ch_sz] != '\r' || src[pos + ch_sz + 1u] != '\n') { free(buf); return -1; }
        while (len + ch_sz + 1u > cap) {
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); return -1; }
            buf = nb;
        }
        memcpy(buf + len, src + pos, ch_sz);
        len += ch_sz;
        pos += ch_sz + 2u;
    }
}

typedef struct d2_batch_slot_done_ctx {
    dory2_server_t      *srv;
    dory2_pending_req_t *item;
    bool                 signaled;
} d2_batch_slot_done_ctx_t;

static void batch_slot_signal_done(void *vp, dory2_status_t st, const dory2_gen_stats_t *stats) {
    d2_batch_slot_done_ctx_t *bc = (d2_batch_slot_done_ctx_t *)vp;
    if (!bc || !bc->srv || !bc->item) return;
    pthread_mutex_lock(&bc->srv->q_mu);
    if (!bc->signaled) {
        bc->signaled = true;
        if (stats && bc->item->stats) *bc->item->stats = *stats;
        bc->item->status = st;
        bc->item->done = true;
        pthread_cond_signal(&bc->item->done_cv);
    }
    pthread_mutex_unlock(&bc->srv->q_mu);
}

static void run_batch_safe_notify(dory2_server_t *srv, dory2_pending_req_t **items, size_t n) {
    if (n == 0u) return;
    if (n == 1u) {
        dory2_status_t st = srv->ops.generate(srv->backend_ctx, items[0]->req, items[0]->cb, items[0]->cb_ctx, items[0]->stats);
        pthread_mutex_lock(&srv->q_mu);
        items[0]->status = st;
        items[0]->done = true;
        pthread_cond_signal(&items[0]->done_cv);
        pthread_mutex_unlock(&srv->q_mu);
        return;
    }
    dory2_gen_request_t *reqs = (dory2_gen_request_t *)malloc(n * sizeof(*reqs));
    dory2_token_cb_t *cbs = (dory2_token_cb_t *)malloc(n * sizeof(*cbs));
    void **ctxs = (void **)malloc(n * sizeof(*ctxs));
    dory2_gen_stats_t *sts = (dory2_gen_stats_t *)calloc(n, sizeof(*sts));
    d2_batch_slot_done_ctx_t *bctxs = (d2_batch_slot_done_ctx_t *)calloc(n, sizeof(*bctxs));
    dory2_status_t st = DORY2_ERR_NOMEM;
    if (reqs && cbs && ctxs && sts && bctxs) {
        for (size_t i = 0u; i < n; ++i) {
            bctxs[i].srv = srv;
            bctxs[i].item = items[i];
            bctxs[i].signaled = false;
            reqs[i] = *items[i]->req;
            reqs[i].on_done = batch_slot_signal_done;
            reqs[i].on_done_ctx = &bctxs[i];
            cbs[i] = items[i]->cb;
            ctxs[i] = items[i]->cb_ctx;
        }
        st = srv->ops.generate_batch(srv->backend_ctx, reqs, n, cbs, ctxs, sts);
    }
    if (st == DORY2_ERR_CAPACITY && n > 1u) {
        /* Collect any unsignaled items and split in half. */
        dory2_pending_req_t **rem = (dory2_pending_req_t **)malloc(n * sizeof(*rem));
        size_t n_rem = 0u;
        if (rem && bctxs) {
            for (size_t i = 0u; i < n; ++i) {
                if (!bctxs[i].signaled) rem[n_rem++] = items[i];
            }
        }
        free(reqs); free(cbs); free(ctxs); free(sts); free(bctxs);
        if (rem && n_rem > 1u) {
            size_t half = n_rem / 2u;
            run_batch_safe_notify(srv, rem, half);
            run_batch_safe_notify(srv, rem + half, n_rem - half);
        } else if (rem && n_rem == 1u) {
            run_batch_safe_notify(srv, rem, 1u);
        }
        free(rem);
        return;
    }
    pthread_mutex_lock(&srv->q_mu);
    for (size_t i = 0u; i < n; ++i) {
        if (!bctxs || !bctxs[i].signaled) {
            if (st == DORY2_OK && sts && items[i]->stats) *items[i]->stats = sts[i];
            items[i]->status = st;
            items[i]->done = true;
            pthread_cond_signal(&items[i]->done_cv);
        }
    }
    pthread_mutex_unlock(&srv->q_mu);
    free(reqs); free(cbs); free(ctxs); free(sts); free(bctxs);
}

static void *batch_worker_thread(void *vp) {
    dory2_server_t *srv = (dory2_server_t *)vp;
    uint32_t max_b = srv->cfg.max_batch ? srv->cfg.max_batch : 32u;
    uint32_t win_ms = srv->cfg.batch_window_ms ? srv->cfg.batch_window_ms : 40u;
    dory2_pending_req_t **items = (dory2_pending_req_t **)malloc((size_t)max_b * sizeof(*items));
    if (!items) return NULL;
    for (;;) {
        pthread_mutex_lock(&srv->q_mu);
        while (!srv->q_head && !atomic_load(&srv->stop_flag)) pthread_cond_wait(&srv->q_cv, &srv->q_mu);
        if (!srv->q_head && atomic_load(&srv->stop_flag)) { pthread_mutex_unlock(&srv->q_mu); break; }
        if (srv->q_len < max_b && win_ms > 0u) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            uint64_t nsec = (uint64_t)ts.tv_nsec + (uint64_t)win_ms * UINT64_C(1000000);
            ts.tv_sec += (time_t)(nsec / UINT64_C(1000000000));
            ts.tv_nsec = (long)(nsec % UINT64_C(1000000000));
            while (srv->q_len < max_b && !atomic_load(&srv->stop_flag)) {
                if (pthread_cond_timedwait(&srv->q_cv, &srv->q_mu, &ts) == ETIMEDOUT) break;
            }
        }
        size_t n = 0u;
        while (srv->q_head && n < max_b) {
            dory2_pending_req_t *it = srv->q_head;
            srv->q_head = it->next;
            if (!srv->q_head) srv->q_tail = NULL;
            --srv->q_len;
            it->next = NULL;
            items[n++] = it;
        }
        pthread_mutex_unlock(&srv->q_mu);
        run_batch_safe_notify(srv, items, n);
    }
    free(items);
    return NULL;
}

static dory2_status_t srv_submit_generate(
    dory2_server_t *srv, const dory2_gen_request_t *req,
    dory2_token_cb_t cb, void *cb_ctx, dory2_gen_stats_t *out_stats)
{
    if (srv->ops.concurrent_generate) {
        return srv->ops.generate(srv->backend_ctx, req, cb, cb_ctx, out_stats);
    }
    if (!srv->ops.generate_batch || !srv->batch_started) {
        pthread_mutex_lock(&srv->gen_mu);
        dory2_status_t st = srv->ops.generate(srv->backend_ctx, req, cb, cb_ctx, out_stats);
        pthread_mutex_unlock(&srv->gen_mu);
        return st;
    }
    dory2_pending_req_t pr;
    memset(&pr, 0, sizeof(pr));
    pr.req = req; pr.cb = cb; pr.cb_ctx = cb_ctx; pr.stats = out_stats;
    pthread_cond_init(&pr.done_cv, NULL);
    pthread_mutex_lock(&srv->q_mu);
    if (srv->q_tail) srv->q_tail->next = &pr;
    else srv->q_head = &pr;
    srv->q_tail = &pr;
    ++srv->q_len;
    pthread_cond_broadcast(&srv->q_cv);
    while (!pr.done) pthread_cond_wait(&pr.done_cv, &srv->q_mu);
    pthread_mutex_unlock(&srv->q_mu);
    pthread_cond_destroy(&pr.done_cv);
    return pr.status;
}

typedef struct sse_ctx {
    int                 fd;
    bool                stream;
    bool                is_responses;
    bool                disconnected;
    bool                in_think;
    bool                hold_tools;
    bool                hold_tool_locked;
    bool                body_had_non_ws;
    dory2_tool_format_t tool_fmt;
    char                req_id[32];
    char                model_id[128];
    const dory2_tokenizer_t *tok;
    char               *acc;
    size_t              acc_len, acc_cap;
    char               *hold;
    size_t              hold_len, hold_cap;
    dory2_utf8_stream_t utf8;
    volatile int       *cancel_ptr;
} sse_ctx_t;

static bool send_sse_text_delta(sse_ctx_t *sc, bool is_reasoning, const char *s, size_t len) {
    if (!sc->stream || len == 0u) return true;
    size_t ecap = len * 6u + 16u;
    char stack_esc[1024];
    char *esc = (ecap <= sizeof(stack_esc)) ? stack_esc : (char *)malloc(ecap);
    if (!esc) return false;
    dory2_json_escape(s, len, esc, ecap);
    size_t elen = strlen(esc);
    size_t ccap = elen + 512u;
    char stack_chunk[1536];
    char *chunk = (ccap <= sizeof(stack_chunk)) ? stack_chunk : (char *)malloc(ccap);
    if (!chunk) {
        if (esc != stack_esc) free(esc);
        return false;
    }
    int cl = 0;
    if (sc->is_responses) {
        cl = snprintf(chunk, ccap,
            "event: response.%s.delta\ndata: {\"type\":\"response.%s.delta\",\"item_id\":\"%s\",\"delta\":\"%s\"}\n\n",
            is_reasoning ? "reasoning_text" : "output_text",
            is_reasoning ? "reasoning_text" : "output_text",
            sc->req_id, esc);
    } else {
        const char *field = is_reasoning ? "reasoning_content" : "content";
        cl = snprintf(chunk, ccap,
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{\"%s\":\"%s\"},\"finish_reason\":null}]}\n\n",
            sc->req_id, sc->model_id, field, esc);
    }
    bool ok = (cl > 0 && (size_t)cl < ccap) ? send_all(sc->fd, chunk, (size_t)cl) : false;
    if (chunk != stack_chunk) free(chunk);
    if (esc != stack_esc) free(esc);
    if (!ok) {
        sc->disconnected = true;
        if (sc->cancel_ptr) *sc->cancel_ptr = 1;
    }
    return ok;
}

static bool has_non_ws_bytes(const char *s, size_t len) {
    for (size_t i = 0u; i < len; ++i) {
        if (s[i] != ' ' && s[i] != '\t' && s[i] != '\n' && s[i] != '\r') return true;
    }
    return false;
}

static bool sse_hold_and_flush(sse_ctx_t *sc, const char *piece, size_t plen) {
    if (sc->hold_len + plen + 1u > sc->hold_cap) {
        size_t ncap = (sc->hold_cap ? sc->hold_cap * 2u : 1024u) + plen + 256u;
        char *nh = (char *)realloc(sc->hold, ncap);
        if (!nh) return false;
        sc->hold = nh;
        sc->hold_cap = ncap;
    }
    memcpy(sc->hold + sc->hold_len, piece, plen);
    sc->hold_len += plen;
    sc->hold[sc->hold_len] = '\0';

    if (sc->hold_tool_locked) return true;

    if (!sc->body_had_non_ws) {
        size_t i = 0u;
        while (i < sc->hold_len && (sc->hold[i] == ' ' || sc->hold[i] == '\t' || sc->hold[i] == '\n' || sc->hold[i] == '\r')) {
            ++i;
        }
        if (i == sc->hold_len) return true;
        if (sc->hold[i] == '{' && sc->tool_fmt != DORY2_TOOL_FMT_MISTRAL_JSON) {
            sc->hold_tool_locked = true;
            return true;
        }
    }

    const char *trigs[2];
    size_t n_trigs = 0u;
    trigs[n_trigs++] = "<tool_call>";
    if (sc->tool_fmt == DORY2_TOOL_FMT_MISTRAL_JSON) trigs[n_trigs++] = "[TOOL_CALLS]";

    size_t best_hit = sc->hold_len;
    for (size_t t = 0u; t < n_trigs; ++t) {
        size_t tl = strlen(trigs[t]);
        if (tl <= sc->hold_len) {
            for (size_t i = 0u; i <= sc->hold_len - tl; ++i) {
                if (sc->hold[i] == trigs[t][0] && memcmp(sc->hold + i, trigs[t], tl) == 0) {
                    if (i < best_hit) best_hit = i;
                    break;
                }
            }
        }
    }
    if (best_hit < sc->hold_len) {
        if (best_hit > 0u && (sc->body_had_non_ws || has_non_ws_bytes(sc->hold, best_hit))) {
            if (!send_sse_text_delta(sc, false, sc->hold, best_hit)) return false;
            sc->body_had_non_ws = true;
        }
        size_t rem = sc->hold_len - best_hit;
        memmove(sc->hold, sc->hold + best_hit, rem);
        sc->hold_len = rem;
        sc->hold[rem] = '\0';
        sc->hold_tool_locked = true;
        return true;
    }

    size_t keep = 0u;
    for (size_t t = 0u; t < n_trigs; ++t) {
        size_t tl = strlen(trigs[t]);
        size_t max_k = (tl - 1u < sc->hold_len) ? (tl - 1u) : sc->hold_len;
        for (size_t k = max_k; k > keep; --k) {
            if (memcmp(sc->hold + sc->hold_len - k, trigs[t], k) == 0) {
                keep = k;
                break;
            }
        }
    }
    size_t flush_len = sc->hold_len - keep;
    if (flush_len == 0u) return true;
    if (!sc->body_had_non_ws && !has_non_ws_bytes(sc->hold, flush_len)) return true;
    if (!send_sse_text_delta(sc, false, sc->hold, flush_len)) return false;
    sc->body_had_non_ws = true;
    if (keep > 0u) memmove(sc->hold, sc->hold + flush_len, keep);
    sc->hold_len = keep;
    sc->hold[keep] = '\0';
    return true;
}

static bool sse_emit_text(sse_ctx_t *sc, bool is_reasoning, const char *s, size_t len) {
    if (!sc->stream || len == 0u) return true;
    if (!is_reasoning && sc->hold_tools) {
        return sse_hold_and_flush(sc, s, len);
    }
    return send_sse_text_delta(sc, is_reasoning, s, len);
}

static bool sse_flush_utf8(sse_ctx_t *sc, bool is_reasoning) {
    if (!sc->stream || sc->utf8.pend_len == 0u) return true;
    char fbuf[8];
    size_t flen = dory2_utf8_stream_flush(&sc->utf8, fbuf, sizeof(fbuf));
    if (flen == 0u) return true;
    return sse_emit_text(sc, is_reasoning, fbuf, flen);
}

static bool send_cmpl_sse_delta(sse_ctx_t *sc, const char *s, size_t len) {
    if (!sc->stream || len == 0u) return true;
    size_t ecap = len * 6u + 16u;
    char stack_esc[1024];
    char *esc = (ecap <= sizeof(stack_esc)) ? stack_esc : (char *)malloc(ecap);
    if (!esc) return false;
    dory2_json_escape(s, len, esc, ecap);
    size_t elen = strlen(esc);
    size_t ccap = elen + 512u;
    char stack_chunk[1536];
    char *chunk = (ccap <= sizeof(stack_chunk)) ? stack_chunk : (char *)malloc(ccap);
    if (!chunk) {
        if (esc != stack_esc) free(esc);
        return false;
    }
    int cl = snprintf(chunk, ccap,
        "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"model\":\"%s\","
        "\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":null}]}\n\n",
        sc->req_id, sc->model_id, esc);
    bool ok = (cl > 0 && (size_t)cl < ccap) ? send_all(sc->fd, chunk, (size_t)cl) : false;
    if (chunk != stack_chunk) free(chunk);
    if (esc != stack_esc) free(esc);
    if (!ok) {
        sc->disconnected = true;
        if (sc->cancel_ptr) *sc->cancel_ptr = 1;
    }
    return ok;
}

static bool sse_flush_cmpl_utf8(sse_ctx_t *sc) {
    if (!sc->stream || sc->utf8.pend_len == 0u) return true;
    char fbuf[8];
    size_t flen = dory2_utf8_stream_flush(&sc->utf8, fbuf, sizeof(fbuf));
    if (flen == 0u) return true;
    return send_cmpl_sse_delta(sc, fbuf, flen);
}

static bool on_tok_cb(void *user, const dory2_gen_token_ev_t *ev) {
    sse_ctx_t *sc = (sse_ctx_t *)user;
    if (sc->disconnected || (sc->cancel_ptr && *sc->cancel_ptr)) return false;
    if (ev->is_eos || ev->is_loop_stop) return true;
    char piece[256];
    size_t plen = 0u;
    if (sc->tok) (void)dory2_tokenizer_decode(sc->tok, &ev->token, 1u, false, piece, sizeof(piece), &plen);
    if (plen == 0u) return true;
    if ((plen == 3u && memcmp(piece, "<s>", 3u) == 0) ||
        (plen == 4u && memcmp(piece, "</s>", 4u) == 0) ||
        (plen == 12u && memcmp(piece, "<|im_start|>", 12u) == 0) ||
        (plen == 10u && memcmp(piece, "<|im_end|>", 10u) == 0)) return true;
    if (sc->acc_len + plen + 1u > sc->acc_cap) {
        size_t ncap = (sc->acc_cap * 2u) + plen + 1024u;
        char *na = (char *)realloc(sc->acc, ncap);
        if (!na) return false;
        sc->acc = na; sc->acc_cap = ncap;
    }
    memcpy(sc->acc + sc->acc_len, piece, plen);
    sc->acc_len += plen;
    sc->acc[sc->acc_len] = '\0';
    if (sc->stream) {
        if (plen == 7u && memcmp(piece, "<think>", 7u) == 0) {
            if (!sse_flush_utf8(sc, sc->in_think)) return false;
            sc->in_think = true;
            return true;
        }
        if (plen == 8u && memcmp(piece, "</think>", 8u) == 0) {
            if (!sse_flush_utf8(sc, sc->in_think)) return false;
            sc->in_think = false;
            return true;
        }
        char ubuf[1024];
        size_t ulen = dory2_utf8_stream_feed(&sc->utf8, piece, plen, ubuf, sizeof(ubuf));
        if (ulen == 0u) return true;
        return sse_emit_text(sc, sc->in_think, ubuf, ulen);
    }
    return true;
}

static bool on_cmpl_tok_cb(void *user, const dory2_gen_token_ev_t *ev) {
    sse_ctx_t *sc = (sse_ctx_t *)user;
    if (sc->disconnected || (sc->cancel_ptr && *sc->cancel_ptr)) return false;
    if (ev->is_eos || ev->is_loop_stop) return true;
    char piece[256];
    size_t plen = 0u;
    if (sc->tok) (void)dory2_tokenizer_decode(sc->tok, &ev->token, 1u, false, piece, sizeof(piece), &plen);
    if (plen == 0u) return true;
    if (sc->acc_len + plen + 1u > sc->acc_cap) {
        size_t ncap = (sc->acc_cap * 2u) + plen + 1024u;
        char *na = (char *)realloc(sc->acc, ncap);
        if (!na) return false;
        sc->acc = na; sc->acc_cap = ncap;
    }
    memcpy(sc->acc + sc->acc_len, piece, plen);
    sc->acc_len += plen;
    sc->acc[sc->acc_len] = '\0';
    if (sc->stream) {
        char ubuf[1024];
        size_t ulen = dory2_utf8_stream_feed(&sc->utf8, piece, plen, ubuf, sizeof(ubuf));
        if (ulen == 0u) return true;
        return send_cmpl_sse_delta(sc, ubuf, ulen);
    }
    return true;
}

static int32_t find_lora_by_name(const dory2_server_t *srv, const char *name) {
    if (!srv || !name || !name[0] || !srv->ops.get_lora_count || !srv->ops.get_lora_name) return -1;
    uint32_t n = srv->ops.get_lora_count(srv->backend_ctx);
    if (n > DORY2_MAX_LORA_ADAPTERS) n = DORY2_MAX_LORA_ADAPTERS;
    for (uint32_t i = 0u; i < n; ++i) {
        const char *an = srv->ops.get_lora_name(srv->backend_ctx, i);
        if (an && strcmp(an, name) == 0) return (int32_t)i;
    }
    return -1;
}

static bool resolve_request_lora(
    const dory2_server_t *srv,
    const char           *req_model,
    const char           *lora_field,
    bool                  has_lora_field,
    int32_t              *out_id,
    const char          **out_name,
    char                 *err_buf,
    size_t                err_cap)
{
    *out_id = -1;
    *out_name = NULL;
    const char *want = NULL;
    bool explicit_none = false;

    if (has_lora_field) {
        if (!lora_field[0] || strcmp(lora_field, "none") == 0) explicit_none = true;
        else want = lora_field;
    } else if (req_model && req_model[0]) {
        size_t mlen = strlen(srv->cfg.model_id);
        if (strcmp(req_model, srv->cfg.model_id) != 0) {
            const char *suf = NULL;
            if (mlen > 0u && strncmp(req_model, srv->cfg.model_id, mlen) == 0 && req_model[mlen] == ':') {
                suf = req_model + mlen + 1;
            } else {
                const char *col = strrchr(req_model, ':');
                if (col) suf = col + 1;
            }
            if (suf) {
                if (strcmp(suf, "none") == 0) explicit_none = true;
                else want = suf;
            }
        }
    }

    if (explicit_none) return true;
    if (want != NULL) {
        if (!want[0]) {
            snprintf(err_buf, err_cap, "unknown lora adapter");
            return false;
        }
        int32_t idx = find_lora_by_name(srv, want);
        if (idx < 0) {
            snprintf(err_buf, err_cap, "unknown lora adapter: %s", want);
            return false;
        }
        *out_id = idx;
        *out_name = srv->ops.get_lora_name(srv->backend_ctx, (uint32_t)idx);
        return true;
    }
    int32_t def_idx = find_lora_by_name(srv, "default");
    if (def_idx >= 0) {
        *out_id = def_idx;
        *out_name = srv->ops.get_lora_name(srv->backend_ctx, (uint32_t)def_idx);
    }
    return true;
}

static void format_extra_usage(const dory2_gen_stats_t *gs, const char *lora_name, char *buf, size_t cap) {
    if (!buf || cap == 0u) return;
    buf[0] = '\0';
    size_t pos = 0u;
    if (gs && gs->routed_loops > 0u) {
        int w = snprintf(buf + pos, cap - pos,
                         ",\"dory_routed_loops\":%u,\"dory_router_score\":%.4f",
                         gs->routed_loops, (double)gs->router_score);
        if (w > 0 && (size_t)w < cap - pos) pos += (size_t)w;
    }
    if (gs && gs->sdl_mode != DORY2_SDL_OFF) {
        double mean_k = (gs->completion_tokens > 0u)
                      ? ((double)gs->sdl_sum_k / (double)gs->completion_tokens)
                      : (double)gs->routed_loops;
        int w = snprintf(buf + pos, cap - pos,
                         ",\"dory_sdl_mode\":\"%s\",\"dory_sdl_deescalations\":%u,"
                         "\"dory_sdl_think_tokens\":%u,\"dory_sdl_answer_tokens\":%u,"
                         "\"dory_sdl_mean_k\":%.4f",
                         dory2_sdl_mode_name((dory2_sdl_mode_t)gs->sdl_mode),
                         gs->sdl_deescalations, gs->sdl_think_tokens,
                         gs->sdl_answer_tokens, mean_k);
        if (w > 0 && (size_t)w < cap - pos) pos += (size_t)w;
    }
    if (lora_name && lora_name[0] && pos + 32u < cap) {
        char esc[DORY2_LORA_NAME_MAX * 2u + 8u];
        dory2_json_escape(lora_name, strlen(lora_name), esc, sizeof(esc));
        int w = snprintf(buf + pos, cap - pos, ",\"dory_lora_adapter\":\"%s\"", esc);
        if (w > 0 && (size_t)w < cap - pos) pos += (size_t)w;
    }
}

static size_t find_last_turn_byte_offset(const char *prompt, size_t plen) {
    /* Rendered ChatML prompt ends with `<|im_start|>assistant\n...`; the active turn starts at the
     * preceding `<|im_start|>` marker. */
    static const char k_tag[] = "<|im_start|>";
    const size_t tlen = sizeof(k_tag) - 1u;
    if (!prompt || plen < tlen * 2u) return 0u;
    size_t hits = 0u;
    for (size_t i = plen - tlen + 1u; i > 0u; --i) {
        size_t idx = i - 1u;
        if (prompt[idx] == '<' && memcmp(prompt + idx, k_tag, tlen) == 0) {
            hits++;
            if (hits == 2u) return idx;
        }
    }
    return 0u;
}

static void handle_completion(d2_req_job_t *job) {
    dory2_server_t *srv = job->srv;
    int fd = job->fd;
    const char *body = job->body, *end = body + job->body_len;
    if (!valid_utf8((const uint8_t *)body, job->body_len)) {
        send_err_json(fd, 400, "Bad Request", "invalid utf-8");
        return;
    }
    dory2_sampling_cfg_t samp = dory2_sampling_default();
    samp.enable_thinking = false;
    bool stream = false, echo = false;
    bool dynamic_loops = false, is_compaction_turn = false;
    bool has_lora_field = false, has_stratum_override = false;
    dory2_router_stratum_t stratum_override = DORY2_STRATUM_GENERAL;
    char req_model[256] = "";
    char lora_field[DORY2_LORA_NAME_MAX] = "";
    uint32_t max_tok = 0u, loops_ov = 0u;
    size_t pcap = job->body_len + 1024u, plen = 0u;
    char *prompt = (char *)calloc(1u, pcap);
    if (!prompt) { send_err_json(fd, 500, "Internal Server Error", "nomem"); return; }

    const char *p = dory2_json_skip_ws(body, end);
    if (p >= end || *p != '{') { free(prompt); send_err_json(fd, 400, "Bad Request", "bad json"); return; }
    ++p;
    for (;;) {
        p = dory2_json_skip_ws(p, end);
        if (p >= end) { free(prompt); send_err_json(fd, 400, "Bad Request", "bad json"); return; }
        if (*p == '}') break;
        char k[64];
        if (!dory2_json_parse_string(&p, end, k, sizeof(k), NULL)) { free(prompt); send_err_json(fd, 400, "Bad Request", "bad json"); return; }
        p = dory2_json_skip_ws(p, end);
        if (p >= end || *p != ':') { free(prompt); send_err_json(fd, 400, "Bad Request", "bad json"); return; }
        ++p; p = dory2_json_skip_ws(p, end);
        if (strcmp(k, "prompt") == 0) { if (!dory2_json_parse_string(&p, end, prompt, pcap, &plen)) { free(prompt); send_err_json(fd, 400, "Bad Request", "bad prompt"); return; } }
        else if (strcmp(k, "model") == 0) {
            if (p < end && *p == '"') {
                if (!dory2_json_parse_string(&p, end, req_model, sizeof(req_model), NULL)) { free(prompt); send_err_json(fd, 400, "Bad Request", "bad model"); return; }
            } else if (!dory2_json_skip_value(&p, end)) { free(prompt); send_err_json(fd, 400, "Bad Request", "bad json"); return; }
        } else if (strcmp(k, "lora_adapter") == 0) {
            if (p < end && *p == '"') {
                if (!dory2_json_parse_string(&p, end, lora_field, sizeof(lora_field), NULL)) { free(prompt); send_err_json(fd, 400, "Bad Request", "bad lora_adapter"); return; }
                has_lora_field = true;
            } else if (p + 4 <= end && memcmp(p, "null", 4) == 0) {
                p += 4;
            } else { free(prompt); send_err_json(fd, 400, "Bad Request", "bad lora_adapter"); return; }
        }
        else if (strcmp(k, "stream") == 0) { if (!dory2_json_parse_bool(&p, end, &stream)) { free(prompt); send_err_json(fd, 400, "Bad Request", "bad stream"); return; } }
        else if (strcmp(k, "cache_prompt") == 0) { bool cp = true; if (dory2_json_parse_bool(&p, end, &cp) && !cp) job->no_cache = true; }
        else if (strcmp(k, "echo") == 0) { (void)dory2_json_parse_bool(&p, end, &echo); }
        else if (strcmp(k, "temperature") == 0) { double v = 0.0; if (!dory2_json_parse_f64(&p, end, &v)) { free(prompt); send_err_json(fd, 400, "Bad Request", "bad temperature"); return; } samp.temperature = (float)v; }
        else if (strcmp(k, "top_p") == 0) { double v = 1.0; if (dory2_json_parse_f64(&p, end, &v)) samp.top_p = (float)v; }
        else if (strcmp(k, "min_p") == 0) { double v = 0.0; if (dory2_json_parse_f64(&p, end, &v)) samp.min_p = (float)v; }
        else if (strcmp(k, "top_k") == 0) { int64_t v = 0; if (dory2_json_parse_i64(&p, end, &v) && v >= 0) samp.top_k = (uint32_t)v; }
        else if (strcmp(k, "seed") == 0) { int64_t v = 0; if (dory2_json_parse_i64(&p, end, &v)) samp.seed = (uint64_t)v; }
        else if (strcmp(k, "max_tokens") == 0) { int64_t v = 0; if (dory2_json_parse_i64(&p, end, &v) && v > 0) max_tok = (uint32_t)v; }
        else if (strcmp(k, "n_recurrent_loops") == 0 || strcmp(k, "loops") == 0) {
            if (p < end && *p == '"') {
                char lv[32];
                if (!dory2_json_parse_string(&p, end, lv, sizeof(lv), NULL) ||
                    (strcmp(lv, "auto") != 0 && strcmp(lv, "dynamic") != 0)) {
                    free(prompt);
                    send_err_json(fd, 400, "Bad Request", "loops must be 1..4 or auto");
                    return;
                }
                dynamic_loops = true;
                loops_ov = 0u;
            } else {
                int64_t v = 0;
                if (!dory2_json_parse_i64(&p, end, &v) || v < 1 || v > (int64_t)DORY2_CFG_LOOP_COND_MAX_LOOPS) {
                    free(prompt);
                    send_err_json(fd, 400, "Bad Request", "loops must be 1..4 or auto");
                    return;
                }
                loops_ov = (uint32_t)v;
                dynamic_loops = false;
            }
        } else if (strcmp(k, "is_compaction_turn") == 0 || strcmp(k, "is_eocc_turn") == 0) {
            bool cv = false;
            if (dory2_json_parse_bool(&p, end, &cv) && cv) is_compaction_turn = true;
        } else if (strcmp(k, "router_stratum") == 0) {
            char st_str[64];
            if (dory2_json_parse_string(&p, end, st_str, sizeof(st_str), NULL)) {
                if (dory2_router_parse_stratum(st_str, &stratum_override)) has_stratum_override = true;
            } else if (!dory2_json_skip_value(&p, end)) { free(prompt); send_err_json(fd, 400, "Bad Request", "bad json"); return; }
        }
        else if (!dory2_json_skip_value(&p, end)) { free(prompt); send_err_json(fd, 400, "Bad Request", "bad json"); return; }
        p = dory2_json_skip_ws(p, end); if (p < end && *p == ',') ++p;
    }

    int32_t lora_id = -1;
    const char *lora_name = NULL;
    char lora_err[192] = "";
    if (!resolve_request_lora(srv, req_model, lora_field, has_lora_field, &lora_id, &lora_name, lora_err, sizeof(lora_err))) {
        free(prompt);
        send_err_json(fd, 400, "Bad Request", lora_err);
        return;
    }

    const dory2_tokenizer_t *tok = srv->ops.get_tokenizer ? srv->ops.get_tokenizer(srv->backend_ctx) : NULL;
    size_t tcap = plen + 64u, nt = 0u;
    dory2_token_t *ptoks = (dory2_token_t *)malloc(tcap * sizeof(dory2_token_t));
    if (!ptoks || !tok || dory2_tokenizer_encode(tok, prompt, plen, true, ptoks, tcap, &nt) != DORY2_OK) {
        free(prompt); free(ptoks); send_err_json(fd, 500, "Internal Server Error", "tokenize failed"); return;
    }

    sse_ctx_t sc;
    memset(&sc, 0, sizeof(sc));
    sc.fd = fd; sc.stream = stream; sc.tok = tok; sc.cancel_ptr = &job->cancel_flag;
    snprintf(sc.req_id, sizeof(sc.req_id), "cmpl-%llu", (unsigned long long)atomic_fetch_add(&srv->req_seq, 1u));
    memcpy(sc.model_id, srv->cfg.model_id, sizeof(sc.model_id) - 1u);
    sc.acc_cap = 4096u; sc.acc = (char *)calloc(1u, sc.acc_cap);
    if (echo && plen > 0u && sc.acc) {
        size_t ncap = plen + 4096u; char *na = (char *)realloc(sc.acc, ncap);
        if (na) { sc.acc = na; sc.acc_cap = ncap; memcpy(sc.acc, prompt, plen); sc.acc_len = plen; sc.acc[plen] = '\0'; }
    }
    if (!is_compaction_turn && dory2_router_detect_compaction_text(prompt, plen)) {
        is_compaction_turn = true;
    }
    dory2_router_turn_meta_t tmeta;
    dory2_router_infer_turn_meta_from_text(prompt, plen, (uint32_t)nt, &tmeta);
    if (has_stratum_override) tmeta.stratum = stratum_override;
    free(prompt);

    if (stream) {
        const char *hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        (void)send_all(fd, hdr, strlen(hdr));
    }

    dory2_gen_request_t greq;
    memset(&greq, 0, sizeof(greq));
    greq.prompt_toks = ptoks; greq.prompt_len = nt; greq.sampling = samp;
    greq.loops_override = loops_ov; greq.max_tokens_opt = max_tok;
    greq.dynamic_loops = dynamic_loops; greq.is_compaction_turn = is_compaction_turn;
    greq.router_is_post_tool_error = tmeta.is_post_tool_error;
    greq.router_is_retry_after_fail = tmeta.is_retry_after_fail;
    greq.router_has_traceback = tmeta.has_traceback;
    greq.router_turn_idx = tmeta.turn_idx;
    greq.router_turn_start_idx = tmeta.turn_start_idx;
    greq.router_stratum = (uint32_t)tmeta.stratum;
    greq.lora_id = lora_id; greq.lora_explicit = true;
    greq.cancel_flag = &job->cancel_flag; greq.priority = job->priority;
    greq.no_cache_prompt = job->no_cache;
    greq.prefix_key = job->prefix_key[0] ? job->prefix_key : NULL;

    dory2_gen_stats_t gs; memset(&gs, 0, sizeof(gs));
    dory2_status_t st = srv_submit_generate(srv, &greq, on_cmpl_tok_cb, &sc, &gs);
    free(ptoks);

    uint32_t cold_toks = (gs.prompt_tokens > gs.cached_tokens) ? (gs.prompt_tokens - gs.cached_tokens) : 0u;
    double prompt_ms = gs.prefill_s * 1000.0;
    double prompt_tps = (gs.prefill_s > 0.0) ? ((double)cold_toks / gs.prefill_s) : 0.0;
    double pred_ms = gs.decode_s * 1000.0;
    double pred_tps = (gs.decode_s > 0.0) ? ((double)gs.completion_tokens / gs.decode_s) : 0.0;

    if (stream) {
        if (!sc.disconnected) (void)sse_flush_cmpl_utf8(&sc);
        if (!sc.disconnected) {
            char done_buf[1024];
            int cl = snprintf(done_buf, sizeof(done_buf),
                "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}],"
                "\"timings\":{\"prompt_n\":%u,\"cache_n\":%u,\"prompt_ms\":%.3f,\"prompt_per_second\":%.2f,"
                "\"predicted_n\":%u,\"predicted_ms\":%.3f,\"predicted_per_second\":%.2f}}\n\ndata: [DONE]\n\n",
                sc.req_id, srv->cfg.model_id, gs.finish_reason ? gs.finish_reason : (st == DORY2_OK ? "stop" : "error"),
                gs.prompt_tokens, gs.cached_tokens, prompt_ms, prompt_tps,
                gs.completion_tokens, pred_ms, pred_tps);
            if (cl > 0) (void)send_all(fd, done_buf, (size_t)cl);
        }
    } else if (st == DORY2_OK) {
        size_t rsz = (sc.acc_len * 6u) + 1024u;
        char *esc = (char *)malloc(rsz), *resp = (char *)malloc(rsz + 1024u);
        if (esc && resp) {
            dory2_json_escape(sc.acc ? sc.acc : "", sc.acc_len, esc, rsz);
            char extra_usage[512] = "";
            format_extra_usage(&gs, lora_name, extra_usage, sizeof(extra_usage));
            int rl = snprintf(resp, rsz + 1024u,
                "{\"id\":\"%s\",\"object\":\"text_completion\",\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%u,\"prompt_tokens_details\":{\"cached_tokens\":%u},\"completion_tokens\":%u,\"total_tokens\":%u%s},"
                "\"timings\":{\"prompt_n\":%u,\"cache_n\":%u,\"prompt_ms\":%.3f,\"prompt_per_second\":%.2f,"
                "\"predicted_n\":%u,\"predicted_ms\":%.3f,\"predicted_per_second\":%.2f}}",
                sc.req_id, srv->cfg.model_id, esc, gs.finish_reason ? gs.finish_reason : "stop",
                gs.prompt_tokens, gs.cached_tokens, gs.completion_tokens, gs.prompt_tokens + gs.completion_tokens,
                extra_usage,
                gs.prompt_tokens, gs.cached_tokens, prompt_ms, prompt_tps,
                gs.completion_tokens, pred_ms, pred_tps);
            send_http(fd, 200, "OK", "application/json", resp, rl > 0 ? (size_t)rl : 0u);
        }
        free(esc); free(resp);
    } else {
        int code = (st == DORY2_ERR_CAPACITY || st == DORY2_ERR_INVALID_ARG) ? 400 : (st == DORY2_ERR_OFFLOADED ? 503 : 500);
        send_err_json(fd, code, code == 400 ? "Bad Request" : (code == 503 ? "Service Unavailable" : "Internal Server Error"), dory2_status_str(st));
    }
    free(sc.acc);
}

static char *format_tool_calls_json_alloc(const dory2_parsed_tool_call_t *calls, size_t n_calls,
                                          bool include_index, size_t *out_len) {
    if (out_len) *out_len = 0u;
    if (!calls || n_calls == 0u) return NULL;
    size_t est = 64u;
    for (size_t i = 0u; i < n_calls; ++i) {
        const char *args = dory2_parsed_tool_call_args(&calls[i]);
        est += strlen(calls[i].name) * 6u + strlen(args) * 6u + 256u;
    }
    char *buf = (char *)malloc(est);
    if (!buf) return NULL;
    size_t pos = 0u;
    buf[pos++] = '[';
    for (size_t i = 0u; i < n_calls; ++i) {
        if (i > 0u && pos + 1u < est) buf[pos++] = ',';
        const char *args = dory2_parsed_tool_call_args(&calls[i]);
        size_t alen = strlen(args);
        size_t ecap = alen * 6u + 16u;
        char esc_name[256];
        char *esc_args = (char *)malloc(ecap);
        if (!esc_args) { free(buf); return NULL; }
        dory2_json_escape(calls[i].name, strlen(calls[i].name), esc_name, sizeof(esc_name));
        dory2_json_escape(args, alen, esc_args, ecap);
        int w = include_index
            ? snprintf(buf + pos, est - pos,
                "{\"index\":%zu,\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":\"%s\",\"arguments\":\"%s\"}}",
                i, calls[i].id, esc_name, esc_args)
            : snprintf(buf + pos, est - pos,
                "{\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":\"%s\",\"arguments\":\"%s\"}}",
                calls[i].id, esc_name, esc_args);
        free(esc_args);
        if (w <= 0 || (size_t)w >= est - pos) break;
        pos += (size_t)w;
    }
    if (pos + 1u < est) buf[pos++] = ']';
    buf[pos] = '\0';
    if (out_len) *out_len = pos;
    return buf;
}

static void handle_chat_or_responses(d2_req_job_t *job, bool is_responses) {
    dory2_server_t *srv = job->srv;
    int fd = job->fd;
    const char *body = job->body, *end = body + job->body_len;
    if (!valid_utf8((const uint8_t *)body, job->body_len)) {
        send_err_json(fd, 400, "Bad Request", "invalid utf-8");
        return;
    }
    dory2_sampling_cfg_t samp = dory2_sampling_default();
    samp.enable_thinking = srv->cfg.default_thinking;
    bool stream = false;
    bool has_tools = false;
    bool dynamic_loops = false, loops_explicit = false;
    bool effort_auto = false, is_compaction_turn = false;
    bool has_lora_field = false, has_stratum_override = false;
    dory2_router_stratum_t stratum_override = DORY2_STRATUM_GENERAL;
    char req_model[256] = "";
    char lora_field[DORY2_LORA_NAME_MAX] = "";
    uint32_t max_tok = 0u, loops_ov = 0u, effort_loops = 0u;

    const char *p = dory2_json_skip_ws(body, end);
    if (p >= end || *p != '{') { send_err_json(fd, 400, "Bad Request", "bad json"); return; }
    ++p;
    for (;;) {
        p = dory2_json_skip_ws(p, end);
        if (p >= end) { send_err_json(fd, 400, "Bad Request", "bad json"); return; }
        if (*p == '}') break;
        char k[64];
        if (!dory2_json_parse_string(&p, end, k, sizeof(k), NULL)) { send_err_json(fd, 400, "Bad Request", "bad json"); return; }
        p = dory2_json_skip_ws(p, end);
        if (p >= end || *p != ':') { send_err_json(fd, 400, "Bad Request", "bad json"); return; }
        ++p; p = dory2_json_skip_ws(p, end);
        if (strcmp(k, "stream") == 0) { if (!dory2_json_parse_bool(&p, end, &stream)) { send_err_json(fd, 400, "Bad Request", "bad stream"); return; } }
        else if (strcmp(k, "model") == 0) {
            if (p < end && *p == '"') {
                if (!dory2_json_parse_string(&p, end, req_model, sizeof(req_model), NULL)) { send_err_json(fd, 400, "Bad Request", "bad model"); return; }
            } else if (!dory2_json_skip_value(&p, end)) { send_err_json(fd, 400, "Bad Request", "bad json"); return; }
        } else if (strcmp(k, "lora_adapter") == 0) {
            if (p < end && *p == '"') {
                if (!dory2_json_parse_string(&p, end, lora_field, sizeof(lora_field), NULL)) { send_err_json(fd, 400, "Bad Request", "bad lora_adapter"); return; }
                has_lora_field = true;
            } else if (p + 4 <= end && memcmp(p, "null", 4) == 0) {
                p += 4;
            } else { send_err_json(fd, 400, "Bad Request", "bad lora_adapter"); return; }
        }
        else if (strcmp(k, "cache_prompt") == 0) { bool cp = true; if (dory2_json_parse_bool(&p, end, &cp) && !cp) job->no_cache = true; }
        else if (strcmp(k, "temperature") == 0) { double v = 1.0; if (!dory2_json_parse_f64(&p, end, &v)) { send_err_json(fd, 400, "Bad Request", "bad temperature"); return; } samp.temperature = (float)v; }
        else if (strcmp(k, "top_p") == 0) { double v = 0.95; if (dory2_json_parse_f64(&p, end, &v)) samp.top_p = (float)v; }
        else if (strcmp(k, "min_p") == 0) { double v = 0.0; if (dory2_json_parse_f64(&p, end, &v)) samp.min_p = (float)v; }
        else if (strcmp(k, "top_k") == 0) { int64_t v = 0; if (dory2_json_parse_i64(&p, end, &v) && v >= 0) samp.top_k = (uint32_t)v; }
        else if (strcmp(k, "seed") == 0) { int64_t v = 0; if (dory2_json_parse_i64(&p, end, &v)) samp.seed = (uint64_t)v; }
        else if (strcmp(k, "max_tokens") == 0 || strcmp(k, "max_completion_tokens") == 0 || strcmp(k, "max_output_tokens") == 0) {
            int64_t v = 0; if (dory2_json_parse_i64(&p, end, &v) && v > 0) max_tok = (uint32_t)v;
        } else if (strcmp(k, "n_recurrent_loops") == 0 || strcmp(k, "loops") == 0) {
            if (p < end && *p == '"') {
                char lv[32];
                if (!dory2_json_parse_string(&p, end, lv, sizeof(lv), NULL) ||
                    (strcmp(lv, "auto") != 0 && strcmp(lv, "dynamic") != 0)) {
                    send_err_json(fd, 400, "Bad Request", "loops must be 1..4 or auto");
                    return;
                }
                dynamic_loops = true;
                loops_ov = 0u;
                loops_explicit = true;
            } else {
                int64_t v = 0;
                if (!dory2_json_parse_i64(&p, end, &v) || v < 1 || v > (int64_t)DORY2_CFG_LOOP_COND_MAX_LOOPS) {
                    send_err_json(fd, 400, "Bad Request", "loops must be 1..4 or auto");
                    return;
                }
                loops_ov = (uint32_t)v;
                dynamic_loops = false;
                loops_explicit = true;
            }
        } else if (strcmp(k, "reasoning_effort") == 0) {
            char ef[32];
            if (dory2_json_parse_string(&p, end, ef, sizeof(ef), NULL)) {
                if (strcmp(ef, "auto") == 0 || strcmp(ef, "dynamic") == 0) { effort_auto = true; effort_loops = 0u; }
                else if (strcmp(ef, "low") == 0) { effort_auto = false; effort_loops = 1u; }
                else if (strcmp(ef, "medium") == 0) { effort_auto = false; effort_loops = 2u; }
                else if (strcmp(ef, "high") == 0) { effort_auto = false; effort_loops = 4u; }
            } else if (!dory2_json_skip_value(&p, end)) {
                send_err_json(fd, 400, "Bad Request", "bad json");
                return;
            }
        } else if (strcmp(k, "is_compaction_turn") == 0 || strcmp(k, "is_eocc_turn") == 0) {
            bool cv = false;
            if (dory2_json_parse_bool(&p, end, &cv) && cv) is_compaction_turn = true;
        } else if (strcmp(k, "router_stratum") == 0) {
            char st_str[64];
            if (dory2_json_parse_string(&p, end, st_str, sizeof(st_str), NULL)) {
                if (dory2_router_parse_stratum(st_str, &stratum_override)) has_stratum_override = true;
            } else if (!dory2_json_skip_value(&p, end)) {
                send_err_json(fd, 400, "Bad Request", "bad json");
                return;
            }
        } else if (strcmp(k, "turn_type") == 0) {
            char tt[64];
            if (dory2_json_parse_string(&p, end, tt, sizeof(tt), NULL)) {
                if (strcmp(tt, "compaction") == 0 || strcmp(tt, "compaction_brief") == 0 ||
                    strcmp(tt, "sssm_compaction") == 0 || strcmp(tt, "eocc") == 0 ||
                    strcmp(tt, "eocc_compaction") == 0 || strcmp(tt, "eocc_brief") == 0 ||
                    strcmp(tt, "eocc_turn") == 0) {
                    is_compaction_turn = true;
                }
            } else if (!dory2_json_skip_value(&p, end)) {
                send_err_json(fd, 400, "Bad Request", "bad json");
                return;
            }
        } else if (strcmp(k, "enable_thinking") == 0) {
            (void)dory2_json_parse_bool(&p, end, &samp.enable_thinking);
        } else if (strcmp(k, "tools") == 0 && p < end && *p == '[') {
            const char *ts = dory2_json_skip_ws(p + 1, end);
            if (ts < end && *ts != ']') has_tools = true;
            if (!dory2_json_skip_value(&p, end)) { send_err_json(fd, 400, "Bad Request", "bad json"); return; }
        } else if (!dory2_json_skip_value(&p, end)) {
            send_err_json(fd, 400, "Bad Request", "bad json");
            return;
        }
        p = dory2_json_skip_ws(p, end); if (p < end && *p == ',') ++p;
    }

    int32_t lora_id = -1;
    const char *lora_name = NULL;
    char lora_err[192] = "";
    if (!resolve_request_lora(srv, req_model, lora_field, has_lora_field, &lora_id, &lora_name, lora_err, sizeof(lora_err))) {
        send_err_json(fd, 400, "Bad Request", lora_err);
        return;
    }

    dory2_tool_format_t tool_fmt = dory2_resolve_tool_format(srv->cfg.tool_format, srv->cfg.model_id);
    size_t pcap = job->body_len * 3u + 16384u;
    char *prompt = (char *)malloc(pcap);
    size_t plen = 0u;
    if (!prompt || dory2_chat_render_request_json_ex(body, job->body_len, samp.enable_thinking, tool_fmt, prompt, pcap, &plen) != DORY2_OK) {
        free(prompt); send_err_json(fd, 400, "Bad Request", "invalid messages"); return;
    }
    const dory2_tokenizer_t *tok = srv->ops.get_tokenizer ? srv->ops.get_tokenizer(srv->backend_ctx) : NULL;
    size_t tcap = plen + 64u, nt = 0u;
    dory2_token_t *ptoks = (dory2_token_t *)malloc(tcap * sizeof(dory2_token_t));
    if (!ptoks || !tok || dory2_tokenizer_encode(tok, prompt, plen, true, ptoks, tcap, &nt) != DORY2_OK) {
        free(prompt); free(ptoks); send_err_json(fd, 500, "Internal Server Error", "tokenize failed"); return;
    }
    if (!loops_explicit) {
        if (effort_auto) { dynamic_loops = true; loops_ov = 0u; }
        else if (effort_loops > 0u) { loops_ov = effort_loops; dynamic_loops = false; }
    }
    if (!is_compaction_turn && dory2_router_detect_compaction_text(prompt, plen)) {
        is_compaction_turn = true;
    }
    dory2_router_turn_meta_t tmeta;
    dory2_router_infer_turn_meta_from_json(body, job->body_len, has_tools, (uint32_t)nt, &tmeta);
    if (has_stratum_override) tmeta.stratum = stratum_override;
    if (tmeta.turn_idx > 0u && nt > 1u) {
        size_t boff = find_last_turn_byte_offset(prompt, plen);
        if (boff > 0u && boff < plen) {
            dory2_token_t *pref_toks = (dory2_token_t *)malloc((boff + 64u) * sizeof(dory2_token_t));
            size_t pref_nt = 0u;
            if (pref_toks && dory2_tokenizer_encode(tok, prompt, boff, true, pref_toks, boff + 64u, &pref_nt) == DORY2_OK) {
                if (pref_nt < nt) tmeta.turn_start_idx = (uint32_t)pref_nt;
            }
            free(pref_toks);
        }
    }
    bool prompt_opens_think = (plen >= 8u && memcmp(prompt + plen - 8u, "<think>\n", 8u) == 0);
    free(prompt);

    sse_ctx_t sc;
    memset(&sc, 0, sizeof(sc));
    sc.fd = fd; sc.stream = stream; sc.is_responses = is_responses; sc.tok = tok;
    sc.in_think = prompt_opens_think || samp.enable_thinking;
    sc.hold_tools = stream && has_tools && !is_responses;
    sc.tool_fmt = tool_fmt;
    sc.cancel_ptr = &job->cancel_flag;
    snprintf(sc.req_id, sizeof(sc.req_id), "%s-%llu", is_responses ? "resp" : "chatcmpl",
             (unsigned long long)atomic_fetch_add(&srv->req_seq, 1u));
    memcpy(sc.model_id, srv->cfg.model_id, sizeof(sc.model_id) - 1u);
    sc.acc_cap = 4096u; sc.acc = (char *)calloc(1u, sc.acc_cap);

    if (stream) {
        const char *hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        (void)send_all(fd, hdr, strlen(hdr));
    }

    dory2_gen_request_t greq;
    memset(&greq, 0, sizeof(greq));
    greq.prompt_toks = ptoks; greq.prompt_len = nt; greq.sampling = samp;
    greq.loops_override = loops_ov; greq.max_tokens_opt = max_tok;
    greq.dynamic_loops = dynamic_loops; greq.is_compaction_turn = is_compaction_turn;
    greq.router_is_post_tool_error = tmeta.is_post_tool_error;
    greq.router_is_retry_after_fail = tmeta.is_retry_after_fail;
    greq.router_has_traceback = tmeta.has_traceback;
    greq.router_turn_idx = tmeta.turn_idx;
    greq.router_turn_start_idx = tmeta.turn_start_idx;
    greq.router_stratum = (uint32_t)tmeta.stratum;
    greq.lora_id = lora_id; greq.lora_explicit = true;
    greq.cancel_flag = &job->cancel_flag; greq.priority = job->priority;
    greq.no_cache_prompt = job->no_cache;
    greq.prefix_key = job->prefix_key[0] ? job->prefix_key : NULL;

    dory2_gen_stats_t gs; memset(&gs, 0, sizeof(gs));
    dory2_status_t st = srv_submit_generate(srv, &greq, on_tok_cb, &sc, &gs);
    free(ptoks);

    uint32_t cold_toks = (gs.prompt_tokens > gs.cached_tokens) ? (gs.prompt_tokens - gs.cached_tokens) : 0u;
    double prompt_ms = gs.prefill_s * 1000.0;
    double prompt_tps = (gs.prefill_s > 0.0) ? ((double)cold_toks / gs.prefill_s) : 0.0;
    double pred_ms = gs.decode_s * 1000.0;
    double pred_tps = (gs.decode_s > 0.0) ? ((double)gs.completion_tokens / gs.decode_s) : 0.0;

    if (stream) {
        if (!sc.disconnected) (void)sse_flush_utf8(&sc, sc.in_think);
        if (!sc.disconnected) {
            const char *fin = gs.finish_reason ? gs.finish_reason : (st == DORY2_OK ? "stop" : "error");
            if (st == DORY2_OK && sc.hold_tools) {
                dory2_parsed_tool_call_t *calls = (dory2_parsed_tool_call_t *)calloc(32u, sizeof(*calls));
                size_t n_calls = calls ? dory2_chat_parse_output_ex(
                    sc.acc, sc.acc_len, tool_fmt, body, job->body_len,
                    NULL, 0u, NULL, 0u, calls, 32u) : 0u;
                if (n_calls > 0u) {
                    size_t tc_len = 0u;
                    char *tc_json = format_tool_calls_json_alloc(calls, n_calls, true, &tc_len);
                    char *tc_chunk = tc_json ? (char *)malloc(tc_len + 512u) : NULL;
                    if (tc_json && tc_chunk) {
                        int tl = snprintf(tc_chunk, tc_len + 512u,
                            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\","
                            "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":%s},\"finish_reason\":null}]}\n\n",
                            sc.req_id, srv->cfg.model_id, tc_json);
                        if (tl > 0 && !send_all(fd, tc_chunk, (size_t)tl)) sc.disconnected = true;
                        if (strcmp(fin, "stop") == 0) fin = "tool_calls";
                    }
                    free(tc_json);
                    free(tc_chunk);
                } else if (sc.hold_len > 0u) {
                    (void)send_sse_text_delta(&sc, false, sc.hold, sc.hold_len);
                }
                dory2_parsed_tool_calls_free(calls, n_calls);
                free(calls);
            }
            if (!sc.disconnected) {
                char router_usage[512] = "";
                format_extra_usage(&gs, lora_name, router_usage, sizeof(router_usage));
                char done_msg[1792];
                int dl = 0;
                if (is_responses) {
                    dl = snprintf(done_msg, sizeof(done_msg),
                        "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"%s\",\"model\":\"%s\",\"status\":\"%s\","
                        "\"usage\":{\"input_tokens\":%u,\"output_tokens\":%u,\"total_tokens\":%u%s}}}\n\n",
                        sc.req_id, srv->cfg.model_id,
                        st == DORY2_OK ? "completed" : "failed",
                        gs.prompt_tokens, gs.completion_tokens, gs.prompt_tokens + gs.completion_tokens,
                        router_usage);
                } else {
                    dl = snprintf(done_msg, sizeof(done_msg),
                        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\","
                        "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                        "\"usage\":{\"prompt_tokens\":%u,\"prompt_tokens_details\":{\"cached_tokens\":%u},\"completion_tokens\":%u,\"total_tokens\":%u%s},"
                        "\"timings\":{\"prompt_n\":%u,\"cache_n\":%u,\"prompt_ms\":%.3f,\"prompt_per_second\":%.2f,"
                        "\"predicted_n\":%u,\"predicted_ms\":%.3f,\"predicted_per_second\":%.2f}}\n\ndata: [DONE]\n\n",
                        sc.req_id, srv->cfg.model_id, fin,
                        gs.prompt_tokens, gs.cached_tokens, gs.completion_tokens, gs.prompt_tokens + gs.completion_tokens,
                        router_usage,
                        gs.prompt_tokens, gs.cached_tokens, prompt_ms, prompt_tps,
                        gs.completion_tokens, pred_ms, pred_tps);
                }
                if (dl > 0) (void)send_all(fd, done_msg, (size_t)dl);
            }
        }
    } else if (st == DORY2_OK) {
        dory2_parsed_tool_call_t *calls = (dory2_parsed_tool_call_t *)calloc(32u, sizeof(*calls));
        char *reas = (char *)calloc(1u, sc.acc_len + 16u);
        char *cont = (char *)calloc(1u, sc.acc_len + 16u);
        size_t n_calls = calls ? dory2_chat_parse_output_ex(sc.acc, sc.acc_len, tool_fmt, body, job->body_len,
                                                            reas, sc.acc_len + 16u, cont, sc.acc_len + 16u, calls, 32u) : 0u;
        if (prompt_opens_think && reas && cont && reas[0] == '\0' && cont[0] != '\0' &&
            (!sc.acc || !strstr(sc.acc, "</think>")) && n_calls == 0u) {
            char *tmp = reas; reas = cont; cont = tmp;
        }
        size_t rsz = (sc.acc_len * 6u) + 2048u;
        size_t tc_len = 0u;
        char *tc_json = (n_calls > 0u) ? format_tool_calls_json_alloc(calls, n_calls, false, &tc_len) : NULL;
        char *esc_r = (char *)malloc(rsz);
        char *esc_c = (char *)malloc(rsz);
        size_t resp_cap = rsz * 2u + tc_len + 2048u;
        char *resp = (char *)malloc(resp_cap);
        if (reas && cont && esc_r && esc_c && resp && (n_calls == 0u || tc_json != NULL)) {
            dory2_json_escape(reas, strlen(reas), esc_r, rsz);
            dory2_json_escape(cont, strlen(cont), esc_c, rsz);
            char router_usage[512] = "";
            format_extra_usage(&gs, lora_name, router_usage, sizeof(router_usage));
            int rl = 0;
            if (is_responses) {
                rl = snprintf(resp, resp_cap,
                    "{\"id\":\"%s\",\"object\":\"response\",\"model\":\"%s\",\"status\":\"completed\","
                    "\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"%s\"}]}],"
                    "\"reasoning_content\":\"%s\","
                    "\"usage\":{\"input_tokens\":%u,\"output_tokens\":%u,\"total_tokens\":%u%s}}",
                    sc.req_id, srv->cfg.model_id, esc_c, esc_r,
                    gs.prompt_tokens, gs.completion_tokens, gs.prompt_tokens + gs.completion_tokens,
                    router_usage);
            } else {
                const char *fin = (n_calls > 0u && gs.finish_reason && strcmp(gs.finish_reason, "stop") == 0)
                                ? "tool_calls" : (gs.finish_reason ? gs.finish_reason : "stop");
                if (n_calls > 0u) {
                    rl = snprintf(resp, resp_cap,
                        "{\"id\":\"%s\",\"object\":\"chat.completion\",\"model\":\"%s\","
                        "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\",\"reasoning_content\":\"%s\",\"tool_calls\":%s},"
                        "\"finish_reason\":\"%s\"}],"
                        "\"usage\":{\"prompt_tokens\":%u,\"prompt_tokens_details\":{\"cached_tokens\":%u},\"completion_tokens\":%u,\"total_tokens\":%u%s},"
                        "\"timings\":{\"prompt_n\":%u,\"cache_n\":%u,\"prompt_ms\":%.3f,\"prompt_per_second\":%.2f,"
                        "\"predicted_n\":%u,\"predicted_ms\":%.3f,\"predicted_per_second\":%.2f}}",
                        sc.req_id, srv->cfg.model_id, esc_c, esc_r, tc_json, fin,
                        gs.prompt_tokens, gs.cached_tokens, gs.completion_tokens, gs.prompt_tokens + gs.completion_tokens,
                        router_usage,
                        gs.prompt_tokens, gs.cached_tokens, prompt_ms, prompt_tps,
                        gs.completion_tokens, pred_ms, pred_tps);
                } else {
                    rl = snprintf(resp, resp_cap,
                        "{\"id\":\"%s\",\"object\":\"chat.completion\",\"model\":\"%s\","
                        "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\",\"reasoning_content\":\"%s\"},"
                        "\"finish_reason\":\"%s\"}],"
                        "\"usage\":{\"prompt_tokens\":%u,\"prompt_tokens_details\":{\"cached_tokens\":%u},\"completion_tokens\":%u,\"total_tokens\":%u%s},"
                        "\"timings\":{\"prompt_n\":%u,\"cache_n\":%u,\"prompt_ms\":%.3f,\"prompt_per_second\":%.2f,"
                        "\"predicted_n\":%u,\"predicted_ms\":%.3f,\"predicted_per_second\":%.2f}}",
                        sc.req_id, srv->cfg.model_id, esc_c, esc_r, fin,
                        gs.prompt_tokens, gs.cached_tokens, gs.completion_tokens, gs.prompt_tokens + gs.completion_tokens,
                        router_usage,
                        gs.prompt_tokens, gs.cached_tokens, prompt_ms, prompt_tps,
                        gs.completion_tokens, pred_ms, pred_tps);
                }
            }
            send_http(fd, 200, "OK", "application/json", resp, rl > 0 ? (size_t)rl : 0u);
        }
        dory2_parsed_tool_calls_free(calls, n_calls);
        free(reas); free(cont); free(esc_r); free(esc_c); free(tc_json); free(resp); free(calls);
    } else {
        int code = (st == DORY2_ERR_CAPACITY || st == DORY2_ERR_INVALID_ARG) ? 400 : (st == DORY2_ERR_OFFLOADED ? 503 : 500);
        send_err_json(fd, code, code == 400 ? "Bad Request" : (code == 503 ? "Service Unavailable" : "Internal Server Error"), dory2_status_str(st));
    }
    free(sc.hold);
    free(sc.acc);
}

static void *job_worker(void *vp) {
    d2_req_job_t *job = (d2_req_job_t *)vp;
    if (strcmp(job->path, "/v1/chat/completions") == 0) handle_chat_or_responses(job, false);
    else if (strcmp(job->path, "/v1/responses") == 0) handle_chat_or_responses(job, true);
    else if (strcmp(job->path, "/v1/completions") == 0) handle_completion(job);
    atomic_store(&job->done, true);
#ifdef __APPLE__
    if (job->srv->kq >= 0) {
        struct kevent uev;
        EV_SET(&uev, 1u, EVFILT_USER, 0, NOTE_TRIGGER, 0, NULL);
        (void)kevent(job->srv->kq, &uev, 1, NULL, 0, NULL);
    }
#else
    close(job->fd);
    free(job->body);
    free(job);
#endif
    return NULL;
}

static void conn_remove(dory2_server_t *srv, d2_conn_t *c, bool close_fd) {
    if (!c) return;
#ifdef __APPLE__
    if (srv->kq >= 0 && c->fd >= 0) {
        struct kevent ev;
        EV_SET(&ev, (uintptr_t)c->fd, EVFILT_READ, EV_DELETE, 0, 0, NULL);
        (void)kevent(srv->kq, &ev, 1, NULL, 0, NULL);
    }
#endif
    if (close_fd && c->fd >= 0) close(c->fd);
    pthread_mutex_lock(&srv->conn_mu);
    for (size_t i = 0u; i < srv->n_conns; ++i) {
        if (srv->conns[i] == c) {
            srv->conns[i] = srv->conns[--srv->n_conns];
            break;
        }
    }
    pthread_mutex_unlock(&srv->conn_mu);
    free(c->rbuf);
    free(c);
}

static void handle_fast_endpoint(dory2_server_t *srv, d2_conn_t *c, const char *body, size_t blen) {
    (void)body; (void)blen;
    int fd = c->fd;
    if (strcmp(c->method, "GET") == 0 && strcmp(c->path, "/health") == 0) {
        dory2_status_t hs = srv->ops.health ? srv->ops.health(srv->backend_ctx) : DORY2_OK;
        const char *ok_b = (hs == DORY2_OK) ? "{\"status\":\"ok\"}" : "{\"status\":\"offloaded\"}";
        send_http(fd, hs == DORY2_OK ? 200 : 503, hs == DORY2_OK ? "OK" : "Service Unavailable", "application/json", ok_b, strlen(ok_b));
    } else if (strcmp(c->method, "GET") == 0 && strcmp(c->path, "/v1/models") == 0) {
        char mb[4096];
        char esc_base[256];
        dory2_json_escape(srv->cfg.model_id, strlen(srv->cfg.model_id), esc_base, sizeof(esc_base));
        size_t pos = 0u;
        int w = snprintf(mb, sizeof(mb), "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\"}", esc_base);
        if (w > 0 && (size_t)w < sizeof(mb)) pos = (size_t)w;
        uint32_t n_loras = (srv->ops.get_lora_count && srv->ops.get_lora_name)
                         ? srv->ops.get_lora_count(srv->backend_ctx) : 0u;
        if (n_loras > DORY2_MAX_LORA_ADAPTERS) n_loras = DORY2_MAX_LORA_ADAPTERS;
        for (uint32_t i = 0u; i < n_loras && pos + 32u < sizeof(mb); ++i) {
            const char *an = srv->ops.get_lora_name(srv->backend_ctx, i);
            if (!an || !an[0]) continue;
            char esc_an[DORY2_LORA_NAME_MAX * 2u + 8u];
            dory2_json_escape(an, strlen(an), esc_an, sizeof(esc_an));
            w = snprintf(mb + pos, sizeof(mb) - pos, ",{\"id\":\"%s:%s\",\"object\":\"model\"}", esc_base, esc_an);
            if (w > 0 && (size_t)w < sizeof(mb) - pos) pos += (size_t)w;
        }
        if (pos + 2u < sizeof(mb)) { mb[pos++] = ']'; mb[pos++] = '}'; mb[pos] = '\0'; }
        send_http(fd, 200, "OK", "application/json", mb, pos);
    } else if (strcmp(c->method, "GET") == 0 && strcmp(c->path, "/slots") == 0) {
        dory2_slot_info_t *slots = (dory2_slot_info_t *)calloc(DORY2_MAX_SLOTS, sizeof(*slots));
        uint32_t ns = (slots && srv->ops.get_slots) ? srv->ops.get_slots(srv->backend_ctx, slots, DORY2_MAX_SLOTS) : 0u;
        size_t bcap = (size_t)ns * 512u + 64u;
        char *buf = (char *)malloc(bcap);
        if (!buf) { free(slots); send_err_json(fd, 500, "Internal Server Error", "oom"); return; }
        size_t pos = 0u;
        buf[pos++] = '[';
        for (uint32_t i = 0u; i < ns && pos + 512u < bcap; ++i) {
            if (i > 0u) buf[pos++] = ',';
            char epk[256];
            dory2_json_escape(slots[i].prefix_key, strlen(slots[i].prefix_key), epk, sizeof(epk));
            int w = snprintf(buf + pos, bcap - pos,
                "{\"id\":%u,\"active\":%s,\"priority\":%u,\"state\":%u,\"loops\":%u,"
                "\"prompt_tokens\":%u,\"cached_tokens\":%u,\"decoded_tokens\":%u,\"kv_len\":%u,\"prefix_key\":\"%s\"}",
                slots[i].slot_id, slots[i].active ? "true" : "false", slots[i].priority, slots[i].state,
                slots[i].loops, slots[i].prompt_tokens, slots[i].cached_tokens, slots[i].decoded_tokens,
                slots[i].kv_len, epk);
            if (w > 0 && (size_t)w < bcap - pos) pos += (size_t)w;
        }
        buf[pos++] = ']'; buf[pos] = '\0';
        send_http(fd, 200, "OK", "application/json", buf, pos);
        free(buf);
        free(slots);
    } else if (strcmp(c->method, "GET") == 0 && (strcmp(c->path, "/metrics") == 0 || strcmp(c->path, "/v1/admin/metrics") == 0 || strcmp(c->path, "/admin/metrics") == 0)) {
        dory2_metrics_t *mt = srv->ops.get_metrics ? srv->ops.get_metrics(srv->backend_ctx) : NULL;
        dory2_metrics_snapshot_t sn; memset(&sn, 0, sizeof(sn));
        if (mt) dory2_metrics_snapshot(mt, &sn);
        char ob[4096];
        bool want_json = (c->want_json_metrics || strstr(c->query, "format=json") != NULL || strstr(c->path, "admin") != NULL);
        size_t ol = want_json ? dory2_metrics_format_json(&sn, ob, sizeof(ob)) : dory2_metrics_format_prometheus(&sn, ob, sizeof(ob));
        send_http(fd, 200, "OK", want_json ? "application/json" : "text/plain", ob, ol);
    } else if (strcmp(c->method, "POST") == 0 && (strcmp(c->path, "/v1/admin/metrics/reset") == 0 || strcmp(c->path, "/admin/metrics/reset") == 0)) {
        if (srv->ops.reset_metrics) srv->ops.reset_metrics(srv->backend_ctx);
        else {
            dory2_metrics_t *mt = srv->ops.get_metrics ? srv->ops.get_metrics(srv->backend_ctx) : NULL;
            if (mt) dory2_metrics_reset(mt);
        }
        send_http(fd, 200, "OK", "application/json", "{\"ok\":true}", 11);
    } else if (strcmp(c->method, "POST") == 0 && (strcmp(c->path, "/v1/admin/offload") == 0 || strcmp(c->path, "/admin/offload") == 0)) {
        pthread_mutex_lock(&srv->gen_mu);
        dory2_status_t st = srv->ops.offload ? srv->ops.offload(srv->backend_ctx) : DORY2_ERR_UNSUPPORTED;
        pthread_mutex_unlock(&srv->gen_mu);
        send_http(fd, st == DORY2_OK ? 200 : 500, st == DORY2_OK ? "OK" : "Internal Server Error", "application/json",
                  st == DORY2_OK ? "{\"ok\":true}" : "{\"ok\":false}", st == DORY2_OK ? 11 : 12);
    } else if (strcmp(c->method, "POST") == 0 && (strcmp(c->path, "/v1/admin/onload") == 0 || strcmp(c->path, "/admin/onload") == 0)) {
        pthread_mutex_lock(&srv->gen_mu);
        dory2_status_t st = srv->ops.onload ? srv->ops.onload(srv->backend_ctx) : DORY2_ERR_UNSUPPORTED;
        pthread_mutex_unlock(&srv->gen_mu);
        send_http(fd, st == DORY2_OK ? 200 : 500, st == DORY2_OK ? "OK" : "Internal Server Error", "application/json",
                  st == DORY2_OK ? "{\"ok\":true}" : "{\"ok\":false}", st == DORY2_OK ? 11 : 12);
    } else {
        send_err_json(fd, 404, "Not Found", "not found");
    }
}

static bool is_gen_endpoint(const char *method, const char *path) {
    return strcmp(method, "POST") == 0 &&
           (strcmp(path, "/v1/chat/completions") == 0 ||
            strcmp(path, "/v1/completions") == 0 ||
            strcmp(path, "/v1/responses") == 0);
}

static void process_conn_read(dory2_server_t *srv, d2_conn_t *c, bool eof_ev) {
    if (c->dispatched) {
        if (eof_ev && c->job) c->job->cancel_flag = 1;
        return;
    }
    for (;;) {
        if (c->rlen + 4096u + 1u > c->rcap) {
            size_t ncap = c->rcap ? c->rcap * 2u : 16384u;
            if (ncap > srv->cfg.max_body_bytes + D2_MAX_HDR_BYTES + 4096u) {
                send_err_json(c->fd, 413, "Payload Too Large", "request too large");
                conn_remove(srv, c, true);
                return;
            }
            char *nb = (char *)realloc(c->rbuf, ncap);
            if (!nb) { conn_remove(srv, c, true); return; }
            c->rbuf = nb; c->rcap = ncap;
        }
        ssize_t r = recv(c->fd, c->rbuf + c->rlen, c->rcap - c->rlen - 1u, 0);
        if (r > 0) { c->rlen += (size_t)r; c->rbuf[c->rlen] = '\0'; continue; }
        if (r == 0) { eof_ev = true; break; }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        conn_remove(srv, c, true);
        return;
    }

    if (!c->hdr_done) {
        char *sep = strstr(c->rbuf, "\r\n\r\n");
        if (!sep) {
            if (c->rlen >= D2_MAX_HDR_BYTES) {
                send_err_json(c->fd, 431, "Header Too Large", "header too large");
                conn_remove(srv, c, true);
            } else if (eof_ev) {
                conn_remove(srv, c, true);
            }
            return;
        }
        c->hdr_len = (size_t)(sep - c->rbuf) + 4u;
        if (c->hdr_len > D2_MAX_HDR_BYTES) {
            send_err_json(c->fd, 431, "Header Too Large", "header too large");
            conn_remove(srv, c, true);
            return;
        }
        size_t hdr_lines = 0u;
        for (size_t hi = 0u; hi < c->hdr_len; ++hi) {
            if (c->rbuf[hi] == '\n') hdr_lines++;
        }
        if (hdr_lines > D2_MAX_HDR_LINES + 2u) { /* request line + blank terminator */
            send_err_json(c->fd, 431, "Header Too Large", "too many headers");
            conn_remove(srv, c, true);
            return;
        }
        c->hdr_done = true;

        char full_path[512] = "";
        if (sscanf(c->rbuf, "%15s %511s", c->method, full_path) != 2) {
            send_err_json(c->fd, 400, "Bad Request", "malformed request line");
            conn_remove(srv, c, true);
            return;
        }
        char *qmark = strchr(full_path, '?');
        if (qmark) {
            *qmark = '\0';
            strncpy(c->query, qmark + 1, sizeof(c->query) - 1u);
        }
        strncpy(c->path, full_path, sizeof(c->path) - 1u);

        size_t vl = 0u;
        const char *te = find_header_ci(c->rbuf, c->hdr_len, "Transfer-Encoding", &vl);
        if (te && vl != SIZE_MAX && vl >= 7u && strncasecmp(te, "chunked", 7) == 0) {
            c->chunked = true;
        }
        vl = 0u;
        const char *cl = find_header_ci(c->rbuf, c->hdr_len, "Content-Length", &vl);
        if (cl) {
            if (vl == SIZE_MAX || c->chunked) {
                send_err_json(c->fd, 400, "Bad Request", "conflicting content-length");
                conn_remove(srv, c, true);
                return;
            }
            char tmp[64];
            if (vl == 0u || vl >= sizeof(tmp)) {
                send_err_json(c->fd, 400, "Bad Request", "bad content-length");
                conn_remove(srv, c, true);
                return;
            }
            memcpy(tmp, cl, vl); tmp[vl] = '\0';
            for (size_t i = 0u; i < vl; ++i) {
                if (!isdigit((unsigned char)tmp[i])) {
                    send_err_json(c->fd, 400, "Bad Request", "bad content-length");
                    conn_remove(srv, c, true);
                    return;
                }
            }
            errno = 0;
            unsigned long long cv = strtoull(tmp, NULL, 10);
            if (errno != 0 || cv > srv->cfg.max_body_bytes) {
                send_err_json(c->fd, 400, "Bad Request", "content-length overflow");
                conn_remove(srv, c, true);
                return;
            }
            c->body_expected = (size_t)cv;
        }
        vl = 0u;
        const char *pr = find_header_ci(c->rbuf, c->hdr_len, "X-Sun-Priority", &vl);
        if (!pr) pr = find_header_ci(c->rbuf, c->hdr_len, "X-Harbor-Priority", &vl);
        if (pr && vl > 0u && vl != SIZE_MAX && isdigit((unsigned char)pr[0])) {
            uint32_t pv = (uint32_t)(pr[0] - '0');
            if (pv >= DORY2_MAX_PRIORITY_TIER) pv = DORY2_MAX_PRIORITY_TIER - 1u;
            c->priority = pv;
        }
        vl = 0u;
        const char *pk = find_header_ci(c->rbuf, c->hdr_len, "X-Sun-Prefix-Key", &vl);
        if (!pk) pk = find_header_ci(c->rbuf, c->hdr_len, "X-Harbor-Prefix-Key", &vl);
        if (pk && vl > 0u && vl != SIZE_MAX) {
            size_t copy_n = (vl < sizeof(c->prefix_key) - 1u) ? vl : (sizeof(c->prefix_key) - 1u);
            memcpy(c->prefix_key, pk, copy_n);
            c->prefix_key[copy_n] = '\0';
        }
        vl = 0u;
        const char *nc = find_header_ci(c->rbuf, c->hdr_len, "X-Sun-No-Cache", &vl);
        if (nc && vl > 0u && vl != SIZE_MAX && nc[0] == '1') c->no_cache = true;
        vl = 0u;
        const char *acc = find_header_ci(c->rbuf, c->hdr_len, "Accept", &vl);
        if (acc && vl > 0u && vl != SIZE_MAX) {
            for (size_t ai = 0u; ai + 16u <= vl; ++ai) {
                if (strncasecmp(acc + ai, "application/json", 16) == 0) { c->want_json_metrics = true; break; }
            }
        }
    }

    char *body = NULL;
    size_t body_len = 0u;
    bool own_body = false;
    if (c->chunked) {
        int rc = parse_chunked_body(c->rbuf + c->hdr_len, c->rlen - c->hdr_len, srv->cfg.max_body_bytes, &body, &body_len);
        if (rc < 0) { send_err_json(c->fd, 400, "Bad Request", "bad chunked encoding"); conn_remove(srv, c, true); return; }
        if (rc == 0) { if (eof_ev) conn_remove(srv, c, true); return; }
        own_body = true;
    } else {
        if (c->rlen < c->hdr_len + c->body_expected) {
            if (eof_ev) conn_remove(srv, c, true);
            return;
        }
        body = c->rbuf + c->hdr_len;
        body_len = c->body_expected;
    }

    if (!is_gen_endpoint(c->method, c->path)) {
        handle_fast_endpoint(srv, c, body, body_len);
        if (own_body) free(body);
        conn_remove(srv, c, true);
        return;
    }

    d2_req_job_t *job = (d2_req_job_t *)calloc(1u, sizeof(*job));
    if (!job) {
        if (own_body) free(body);
        send_err_json(c->fd, 500, "Internal Server Error", "nomem");
        conn_remove(srv, c, true);
        return;
    }
    job->srv = srv;
    job->fd = c->fd;
    strncpy(job->method, c->method, sizeof(job->method) - 1u);
    strncpy(job->path, c->path, sizeof(job->path) - 1u);
    strncpy(job->query, c->query, sizeof(job->query) - 1u);
    strncpy(job->prefix_key, c->prefix_key, sizeof(job->prefix_key) - 1u);
    job->priority = c->priority;
    job->no_cache = c->no_cache;
    atomic_init(&job->done, false);
    if (own_body) {
        job->body = body;
    } else {
        job->body = (char *)malloc(body_len + 1u);
        if (!job->body) { free(job); conn_remove(srv, c, true); return; }
        if (body_len > 0u) memcpy(job->body, body, body_len);
        job->body[body_len] = '\0';
    }
    job->body_len = body_len;

    /* Keep EVFILT_READ registered on kqueue so EV_EOF cancels mid-prefill in < 1 ms.
     * The kqueue thread owns close(fd), conn_remove, free(c), and free(job) once job->done fires via EVFILT_USER. */
    job->owner = c;
    c->job = job;
    c->dispatched = true;
    pthread_t th;
    if (pthread_create(&th, NULL, job_worker, job) == 0) {
        pthread_detach(th);
    } else {
        c->dispatched = false;
        c->job = NULL;
        free(job->body);
        free(job);
        send_err_json(c->fd, 503, "Service Unavailable", "thread spawn failed");
        conn_remove(srv, c, true);
    }
}

dory2_status_t dory2_server_init(
    dory2_server_t **out_srv, const dory2_backend_ops_t *ops,
    void *backend_ctx, const dory2_server_config_t *cfg)
{
    if (!out_srv || !ops || !ops->generate || !cfg) return DORY2_ERR_INVALID_ARG;
    dory2_server_t *s = (dory2_server_t *)calloc(1u, sizeof(*s));
    if (!s) return DORY2_ERR_NOMEM;
    s->cfg = *cfg; s->ops = *ops; s->backend_ctx = backend_ctx; s->listen_fd = -1; s->kq = -1;
    if (s->cfg.host[0] == '\0') strcpy(s->cfg.host, "127.0.0.1");
    if (s->cfg.port == 0u) s->cfg.port = 18220u;
    if (s->cfg.max_connections == 0u) s->cfg.max_connections = 64u;
    if (s->cfg.max_body_bytes == 0u) s->cfg.max_body_bytes = 64ULL * 1024ULL * 1024ULL;
    if (s->cfg.model_id[0] == '\0') strcpy(s->cfg.model_id, "dory2-4b");
    if (s->cfg.max_batch == 0u) s->cfg.max_batch = 32u;
    if (s->cfg.batch_window_ms == 0u) s->cfg.batch_window_ms = 40u;
    atomic_init(&s->stop_flag, false);
    atomic_init(&s->req_seq, 1u);
    pthread_mutex_init(&s->gen_mu, NULL);
    pthread_mutex_init(&s->conn_mu, NULL);
    pthread_mutex_init(&s->q_mu, NULL);
    pthread_cond_init(&s->q_cv, NULL);
    if (s->ops.generate_batch && !s->ops.concurrent_generate) {
        if (pthread_create(&s->batch_th, NULL, batch_worker_thread, s) == 0) s->batch_started = true;
    }
    *out_srv = s;
    return DORY2_OK;
}

dory2_status_t dory2_server_run(dory2_server_t *srv) {
    if (!srv) return DORY2_ERR_INVALID_ARG;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return DORY2_ERR_IO;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr; memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET; addr.sin_port = htons(srv->cfg.port);
    if (inet_pton(AF_INET, srv->cfg.host, &addr.sin_addr) != 1) { close(fd); return DORY2_ERR_INVALID_ARG; }
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0) {
        rlim_t want = (rlim_t)(srv->cfg.max_connections * 2u + 128u);
        if (want < 4096u) want = 4096u;
        if (rl.rlim_max != RLIM_INFINITY && want > rl.rlim_max) want = rl.rlim_max;
        if (rl.rlim_cur < want) {
            rl.rlim_cur = want;
            (void)setrlimit(RLIMIT_NOFILE, &rl);
        }
    }
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(fd, 1024) != 0) { close(fd); return DORY2_ERR_IO; }
    (void)set_nonblock(fd);
    srv->listen_fd = fd;

#ifdef __APPLE__
    srv->kq = kqueue();
    if (srv->kq < 0) { close(fd); srv->listen_fd = -1; return DORY2_ERR_IO; }
    struct kevent kev[2];
    EV_SET(&kev[0], (uintptr_t)fd, EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, NULL);
    EV_SET(&kev[1], 1u, EVFILT_USER, EV_ADD | EV_ENABLE | EV_CLEAR, 0, 0, NULL);
    if (kevent(srv->kq, kev, 2, NULL, 0, NULL) < 0) {
        close(srv->kq); srv->kq = -1; close(fd); srv->listen_fd = -1; return DORY2_ERR_IO;
    }
    fprintf(stdout, "[dory2_server] kqueue listening on http://%s:%u (model=%s)\n",
            srv->cfg.host, srv->cfg.port, srv->cfg.model_id);
    fflush(stdout);

    struct kevent events[D2_MAX_EVENTS];
    while (!atomic_load(&srv->stop_flag)) {
        struct timespec ts = { 0, 100000000L }; /* 100 ms wake for stop_flag */
        int nev = kevent(srv->kq, NULL, 0, events, D2_MAX_EVENTS, &ts);
        if (nev < 0) { if (errno == EINTR) continue; break; }
        bool reap_done = false;
        for (int i = 0; i < nev; ++i) {
            if (events[i].filter == EVFILT_USER) { reap_done = true; continue; }
            int efd = (int)events[i].ident;
            if (efd == fd) {
                for (;;) {
                    struct sockaddr_in cli; socklen_t clen = sizeof(cli);
                    int cfd = accept(fd, (struct sockaddr *)&cli, &clen);
                    if (cfd < 0) break;
                    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                    (void)set_nonblock(cfd);
                    d2_conn_t *c = (d2_conn_t *)calloc(1u, sizeof(*c));
                    if (!c) { close(cfd); continue; }
                    c->fd = cfd;
                    pthread_mutex_lock(&srv->conn_mu);
                    if (srv->n_conns == srv->cap_conns) {
                        size_t nc = srv->cap_conns ? srv->cap_conns * 2u : 64u;
                        d2_conn_t **arr = (d2_conn_t **)realloc(srv->conns, nc * sizeof(*arr));
                        if (!arr) { pthread_mutex_unlock(&srv->conn_mu); free(c); close(cfd); continue; }
                        srv->conns = arr; srv->cap_conns = nc;
                    }
                    srv->conns[srv->n_conns++] = c;
                    pthread_mutex_unlock(&srv->conn_mu);
                    struct kevent cev;
                    EV_SET(&cev, (uintptr_t)cfd, EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, c);
                    (void)kevent(srv->kq, &cev, 1, NULL, 0, NULL);
                }
            } else {
                d2_conn_t *c = (d2_conn_t *)events[i].udata;
                bool eof = (events[i].flags & EV_EOF) != 0;
                if (c) process_conn_read(srv, c, eof);
            }
        }
        /* Reap completed dispatched jobs strictly on kqueue thread (zero UAF/double-close) */
        if (reap_done) {
            for (size_t i = 0u; i < srv->n_conns; ) {
                d2_conn_t *c = srv->conns[i];
                if (c && c->dispatched && c->job && atomic_load(&c->job->done)) {
                    d2_req_job_t *j = c->job;
                    c->job = NULL;
                    conn_remove(srv, c, true); /* swaps last into slot i */
                    free(j->body);
                    free(j);
                    continue;
                }
                ++i;
            }
        }
    }
    /* Wait briefly for any in-flight jobs to mark done before tearing down srv */
    for (int wait_i = 0; wait_i < 200; ++wait_i) {
        size_t active = 0u;
        for (size_t i = 0u; i < srv->n_conns; ++i) {
            if (srv->conns[i] && srv->conns[i]->dispatched && srv->conns[i]->job && !atomic_load(&srv->conns[i]->job->done)) {
                srv->conns[i]->job->cancel_flag = 1;
                active++;
            }
        }
        if (active == 0u) break;
        usleep(10000);
    }
    for (size_t i = 0u; i < srv->n_conns; ) {
        d2_conn_t *c = srv->conns[i];
        if (c && c->job) { free(c->job->body); free(c->job); c->job = NULL; }
        conn_remove(srv, c, true);
    }
    close(srv->kq); srv->kq = -1;
#endif
    close(fd); srv->listen_fd = -1;
    return DORY2_OK;
}

void dory2_server_stop(dory2_server_t *srv) {
    if (!srv) return;
    atomic_store(&srv->stop_flag, true);
    pthread_mutex_lock(&srv->q_mu);
    pthread_cond_broadcast(&srv->q_cv);
    pthread_mutex_unlock(&srv->q_mu);
}

void dory2_server_destroy(dory2_server_t *srv) {
    if (!srv) return;
    dory2_server_stop(srv);
    if (srv->batch_started) { pthread_join(srv->batch_th, NULL); srv->batch_started = false; }
    pthread_mutex_lock(&srv->conn_mu);
    for (size_t i = 0u; i < srv->n_conns; ++i) {
        if (srv->conns[i]) {
            if (srv->conns[i]->fd >= 0) close(srv->conns[i]->fd);
            free(srv->conns[i]->rbuf);
            free(srv->conns[i]);
        }
    }
    free(srv->conns);
    srv->conns = NULL; srv->n_conns = 0u;
    pthread_mutex_unlock(&srv->conn_mu);
    pthread_cond_destroy(&srv->q_cv);
    pthread_mutex_destroy(&srv->q_mu);
    pthread_mutex_destroy(&srv->conn_mu);
    pthread_mutex_destroy(&srv->gen_mu);
    free(srv);
}
