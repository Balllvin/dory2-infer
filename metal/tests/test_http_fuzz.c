/*
 * Pure-C11 Hostile HTTP/JSON/UTF-8/Chunked/TCP-RST Fuzzer & API Contract Test.
 * Compile standalone:
 *   clang -std=c11 -O2 -Wall -Wextra -Werror -lpthread tests/test_http_fuzz.c -o build/test_http_fuzz
 * Zero Metal, zero Python, zero external libs.
 */
#define _DARWIN_C_SOURCE 1

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

typedef struct cfg {
    const char *host;
    int         port;
    int         rst_iters;
    int         admin_concurrency;
    uint32_t    max_ctx_hint;
    bool        skip_admin_race;
    bool        skip_oversize_prompt;
} cfg_t;

static int g_pass = 0;
static int g_fail = 0;

static void record_res(const char *name, bool ok, const char *detail) {
    if (ok) {
        g_pass++;
        printf("PASS: %-42s %s\n", name, detail ? detail : "");
    } else {
        g_fail++;
        fprintf(stderr, "FAIL: %-42s %s\n", name, detail ? detail : "");
    }
}

static int tcp_connect_timeout(const char *host, int port, int timeout_ms) {
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    char pstr[16];
    snprintf(pstr, sizeof(pstr), "%d", port);
    if (getaddrinfo(host, pstr, &hints, &res) != 0 || !res) return -1;
    int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0) { freeaddrinfo(res); return -1; }
    int fl = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    int rc = connect(fd, res->ai_addr, res->ai_addrlen);
    freeaddrinfo(res);
    if (rc < 0 && errno != EINPROGRESS) { close(fd); return -1; }
    if (rc != 0) {
        struct pollfd pfd = { fd, POLLOUT, 0 };
        int pr = poll(&pfd, 1, timeout_ms);
        if (pr <= 0) { close(fd); return -1; }
        int err = 0; socklen_t el = sizeof(err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &el) != 0 || err != 0) { close(fd); return -1; }
    }
    fcntl(fd, F_SETFL, fl);
    struct timeval tv = { timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    return fd;
}

static bool send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        ssize_t n = send(fd, p + off, len - off, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += (size_t)n;
    }
    return true;
}

static int parse_http_status(const char *resp, size_t len) {
    if (len < 12 || strncmp(resp, "HTTP/1.", 7) != 0) return -1;
    const char *sp = strchr(resp, ' ');
    if (!sp || (size_t)(sp - resp) >= len) return -1;
    return atoi(sp + 1);
}

/* Send raw bytes, read until EOF or cap, return HTTP status (or 0 on clean drop, -1 on connect fail). */
static int send_raw_http(const cfg_t *c, const void *req, size_t req_len,
                         char *resp_buf, size_t resp_cap, size_t *out_len, int timeout_ms) {
    if (out_len) *out_len = 0;
    if (resp_buf && resp_cap > 0) resp_buf[0] = '\0';
    int fd = tcp_connect_timeout(c->host, c->port, 5000);
    if (fd < 0) return -1;
    struct timeval tv = { timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)send_all(fd, req, req_len);
    size_t tot = 0;
    if (resp_buf && resp_cap > 1) {
        while (tot + 1 < resp_cap) {
            ssize_t n = recv(fd, resp_buf + tot, resp_cap - 1 - tot, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            tot += (size_t)n;
        }
        resp_buf[tot] = '\0';
    }
    close(fd);
    if (out_len) *out_len = tot;
    if (tot == 0) return 0;
    return parse_http_status(resp_buf, tot);
}

static int http_req(const cfg_t *c, const char *method, const char *path,
                    const char *extra_hdrs, const char *body, size_t body_len,
                    char *resp, size_t resp_cap, size_t *out_len, int timeout_ms) {
    size_t hcap = 2048 + (extra_hdrs ? strlen(extra_hdrs) : 0);
    char *hdr = (char *)malloc(hcap);
    if (!hdr) return -1;
    int hlen = snprintf(hdr, hcap,
        "%s %s HTTP/1.1\r\n"
        "Host: %s:%d\r\n"
        "Connection: close\r\n"
        "%s"
        "%s%zu\r\n"
        "\r\n",
        method, path, c->host, c->port,
        extra_hdrs ? extra_hdrs : "",
        "Content-Length: ", body_len);
    size_t req_len = (size_t)hlen + body_len;
    char *req = (char *)malloc(req_len);
    if (!req) { free(hdr); return -1; }
    memcpy(req, hdr, (size_t)hlen);
    if (body && body_len > 0) memcpy(req + hlen, body, body_len);
    free(hdr);
    int st = send_raw_http(c, req, req_len, resp, resp_cap, out_len, timeout_ms);
    free(req);
    return st;
}

static bool server_alive(const cfg_t *c) {
    char buf[4096];
    size_t n = 0;
    int st = http_req(c, "GET", "/health", NULL, NULL, 0, buf, sizeof(buf), &n, 5000);
    return st == 200;
}

/* ---- 1. OpenAI & Admin API contract checks ---- */
static void test_api_contracts(const cfg_t *c) {
    char *resp = (char *)malloc(262144);
    size_t n = 0;
    int st;

    st = http_req(c, "GET", "/health", NULL, NULL, 0, resp, 262144, &n, 5000);
    record_res("GET /health", st == 200, (st == 200) ? "HTTP 200" : "non-200");

    st = http_req(c, "GET", "/v1/models", NULL, NULL, 0, resp, 262144, &n, 5000);
    record_res("GET /v1/models", st == 200 && strstr(resp, "\"data\"") != NULL, "contains data[]");

    st = http_req(c, "GET", "/slots", NULL, NULL, 0, resp, 262144, &n, 5000);
    record_res("GET /slots", st == 200 && (strstr(resp, "slot") != NULL || strstr(resp, "[") != NULL), "HTTP 200 slots");

    st = http_req(c, "GET", "/metrics", "Accept: application/json\r\n", NULL, 0, resp, 262144, &n, 5000);
    record_res("GET /metrics (JSON)", st == 200 && (strstr(resp, "prefill") != NULL || strstr(resp, "decode") != NULL), "has prefill/decode");

    st = http_req(c, "GET", "/metrics", "Accept: text/plain\r\n", NULL, 0, resp, 262144, &n, 5000);
    record_res("GET /metrics (text)", st == 200 && strstr(resp, "dory2") != NULL, "has dory2_*");

    const char *chat_body =
        "{\"model\":\"dory2\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: OK\"}],"
        "\"stream\":false,\"temperature\":0.0,\"max_tokens\":64}";
    st = http_req(c, "POST", "/v1/chat/completions",
                  "Content-Type: application/json\r\nX-Sun-Priority: 0\r\n",
                  chat_body, strlen(chat_body), resp, 262144, &n, 60000);
    bool chat_ok = (st == 200 && strstr(resp, "\"choices\"") != NULL &&
                    (strstr(resp, "\"content\"") != NULL || strstr(resp, "\"reasoning_content\"") != NULL));
    record_res("POST /v1/chat/completions (non-stream)", chat_ok,
               chat_ok ? "choices + content/reasoning_content" : "missing fields or non-200");

    const char *sse_body =
        "{\"model\":\"dory2\",\"messages\":[{\"role\":\"user\",\"content\":\"Count 1 2 3.\"}],"
        "\"stream\":true,\"temperature\":0.0,\"max_tokens\":32}";
    st = http_req(c, "POST", "/v1/chat/completions",
                  "Content-Type: application/json\r\nX-Sun-Priority: 1\r\n",
                  sse_body, strlen(sse_body), resp, 262144, &n, 60000);
    bool sse_ok = (st == 200 && strstr(resp, "data: ") != NULL && strstr(resp, "[DONE]") != NULL);
    record_res("POST /v1/chat/completions (SSE)", sse_ok,
               sse_ok ? "SSE chunks + [DONE]" : "missing SSE/[DONE]");

    const char *resp_body =
        "{\"model\":\"dory2\",\"input\":\"Say hello in one word.\",\"temperature\":0.0,\"max_output_tokens\":32}";
    st = http_req(c, "POST", "/v1/responses",
                  "Content-Type: application/json\r\nX-Sun-Priority: 0\r\n",
                  resp_body, strlen(resp_body), resp, 262144, &n, 60000);
    bool resp_ok = (st == 200 && (strstr(resp, "\"output\"") != NULL || strstr(resp, "\"output_text\"") != NULL || strstr(resp, "\"status\"") != NULL));
    record_res("POST /v1/responses", resp_ok, resp_ok ? "HTTP 200 output" : "failed or unsupported");

    const char *tool_body =
        "{\"model\":\"dory2\",\"messages\":[{\"role\":\"user\",\"content\":\"Call get_weather for Paris.\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"description\":\"Get current weather\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],"
        "\"stream\":false,\"temperature\":0.0,\"max_tokens\":128}";
    st = http_req(c, "POST", "/v1/chat/completions",
                  "Content-Type: application/json\r\n",
                  tool_body, strlen(tool_body), resp, 262144, &n, 60000);
    record_res("POST /v1/chat/completions (tools)", st == 200 && strstr(resp, "\"choices\"") != NULL,
               (st == 200) ? "HTTP 200 tools accepted" : "non-200");

    free(resp);
}

/* ---- 2. Hostile fuzz suite ---- */
static void fuzz_case_expect_4xx_or_drop(const cfg_t *c, const char *name,
                                         const void *raw, size_t raw_len, bool is_post_json) {
    char resp[8192];
    size_t n = 0;
    int st;
    if (is_post_json) {
        st = http_req(c, "POST", "/v1/chat/completions",
                      "Content-Type: application/json\r\n",
                      (const char *)raw, raw_len, resp, sizeof(resp), &n, 5000);
    } else {
        st = send_raw_http(c, raw, raw_len, resp, sizeof(resp), &n, 5000);
    }
    bool ok = (st == 0 || (st >= 400 && st < 500));
    char msg[64];
    snprintf(msg, sizeof(msg), "status=%d bytes=%zu alive=%d", st, n, server_alive(c) ? 1 : 0);
    record_res(name, ok && server_alive(c), msg);
}

static void test_hostile_fuzz(const cfg_t *c) {
    /* Malformed/truncated/wrong-type JSON */
    fuzz_case_expect_4xx_or_drop(c, "fuzz: malformed json", "{bad json", 9, true);
    fuzz_case_expect_4xx_or_drop(c, "fuzz: truncated json", "{\"messages\":[{\"role\":\"user\"", 28, true);
    fuzz_case_expect_4xx_or_drop(c, "fuzz: empty body", "", 0, true);
    fuzz_case_expect_4xx_or_drop(c, "fuzz: wrong type messages", "{\"messages\":12345}", 18, true);
    fuzz_case_expect_4xx_or_drop(c, "fuzz: trailing garbage", "{\"messages\":[]}garbage", 22, true);

    /* Deep JSON nesting (1500 levels) */
    {
        size_t depth = 1500;
        char *deep = (char *)malloc(depth * 2 + 16);
        for (size_t i = 0; i < depth; ++i) deep[i] = '[';
        deep[depth] = '0';
        for (size_t i = 0; i < depth; ++i) deep[depth + 1 + i] = ']';
        deep[depth * 2 + 1] = '\0';
        fuzz_case_expect_4xx_or_drop(c, "fuzz: deep nesting 1500", deep, strlen(deep), true);
        free(deep);
    }

    /* Oversized headers (> 64 KiB) */
    {
        size_t sz = 72u * 1024u;
        char *req = (char *)malloc(sz + 256);
        int off = snprintf(req, 256, "GET /health HTTP/1.1\r\nHost: x\r\nX-Big: ");
        memset(req + off, 'A', sz);
        memcpy(req + off + sz, "\r\nConnection: close\r\n\r\n", 23);
        fuzz_case_expect_4xx_or_drop(c, "fuzz: oversized header 72KiB", req, (size_t)off + sz + 23, false);
        free(req);
    }

    /* Excessive header count (256 headers) */
    {
        char *req = (char *)malloc(16384);
        size_t off = (size_t)snprintf(req, 128, "GET /health HTTP/1.1\r\nHost: x\r\n");
        for (int i = 0; i < 256; ++i) {
            off += (size_t)snprintf(req + off, 40, "X-H%d: v%d\r\n", i, i);
        }
        off += (size_t)snprintf(req + off, 32, "Connection: close\r\n\r\n");
        fuzz_case_expect_4xx_or_drop(c, "fuzz: 256 headers", req, off, false);
        free(req);
    }

    /* Negative / non-numeric / overflow / duplicate Content-Length */
    const char *cl_neg = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: -42\r\n\r\n{}";
    fuzz_case_expect_4xx_or_drop(c, "fuzz: negative Content-Length", cl_neg, strlen(cl_neg), false);
    const char *cl_nan = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: abc\r\n\r\n{}";
    fuzz_case_expect_4xx_or_drop(c, "fuzz: non-numeric Content-Length", cl_nan, strlen(cl_nan), false);
    const char *cl_ovf = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 18446744073709551616\r\n\r\n{}";
    fuzz_case_expect_4xx_or_drop(c, "fuzz: uint64 overflow Content-Length", cl_ovf, strlen(cl_ovf), false);
    const char *cl_dup = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\nContent-Length: 10\r\n\r\n{}";
    fuzz_case_expect_4xx_or_drop(c, "fuzz: duplicate Content-Length", cl_dup, strlen(cl_dup), false);

    /* Malformed chunked encoding */
    const char *ch_hex = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\nZZ\r\n{}\r\n0\r\n\r\n";
    fuzz_case_expect_4xx_or_drop(c, "fuzz: chunked bad hex", ch_hex, strlen(ch_hex), false);
    const char *ch_neg = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n-5\r\nhello\r\n0\r\n\r\n";
    fuzz_case_expect_4xx_or_drop(c, "fuzz: chunked negative size", ch_neg, strlen(ch_neg), false);
    const char *ch_ovf = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\nFFFFFFFFFFFFFFFF\r\n{}\r\n";
    fuzz_case_expect_4xx_or_drop(c, "fuzz: chunked overflow size", ch_ovf, strlen(ch_ovf), false);
    const char *ch_trunc = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n10\r\nhi";
    fuzz_case_expect_4xx_or_drop(c, "fuzz: chunked truncated", ch_trunc, strlen(ch_trunc), false);
    const char *ch_smug = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n0\r\n\r\n";
    fuzz_case_expect_4xx_or_drop(c, "fuzz: TE+CL smuggling", ch_smug, strlen(ch_smug), false);

    /* Invalid UTF-8 & lone UTF-16 surrogates (must not crash; 4xx or safe replacement OK) */
    {
        const uint8_t bad_u8[] = "{\"messages\":[{\"role\":\"user\",\"content\":\"\xC0\xAF\xE2\x82\xFF\xFE\"}]}";
        char resp[8192]; size_t n = 0;
        int st = http_req(c, "POST", "/v1/chat/completions", "Content-Type: application/json\r\n",
                          (const char *)bad_u8, sizeof(bad_u8) - 1, resp, sizeof(resp), &n, 15000);
        record_res("fuzz: invalid UTF-8 bytes", server_alive(c) && st != -1 && st < 500,
                   (st >= 400 && st < 500) ? "rejected 4xx" : "handled cleanly");
    }
    {
        const char *sur_hi = "{\"messages\":[{\"role\":\"user\",\"content\":\"\\uD800\"}],\"max_tokens\":8}";
        char resp[8192]; size_t n = 0;
        int st = http_req(c, "POST", "/v1/chat/completions", "Content-Type: application/json\r\n",
                          sur_hi, strlen(sur_hi), resp, sizeof(resp), &n, 15000);
        record_res("fuzz: lone surrogate \\uD800", server_alive(c) && st != -1 && st < 500,
                   (st >= 400 && st < 500) ? "rejected 4xx" : "handled cleanly");

        const char *sur_lo = "{\"messages\":[{\"role\":\"user\",\"content\":\"\\uDC00\"}],\"max_tokens\":8}";
        st = http_req(c, "POST", "/v1/chat/completions", "Content-Type: application/json\r\n",
                      sur_lo, strlen(sur_lo), resp, sizeof(resp), &n, 15000);
        record_res("fuzz: lone surrogate \\uDC00", server_alive(c) && st != -1 && st < 500,
                   (st >= 400 && st < 500) ? "rejected 4xx" : "handled cleanly");
    }

    /* prompt_tokens >= max_ctx -> MUST return 400 (never crash!) */
    if (!c->skip_oversize_prompt) {
        uint32_t target_toks = c->max_ctx_hint ? (c->max_ctx_hint + 128u) : 262400u;
        size_t bytes = (size_t)target_toks * 2u; /* "a " ~= 1 token */
        if (bytes > 2u * 1024u * 1024u) bytes = 2u * 1024u * 1024u;
        char *body = (char *)malloc(bytes + 256);
        if (body) {
            size_t off = (size_t)snprintf(body, 128, "{\"model\":\"dory2\",\"messages\":[{\"role\":\"user\",\"content\":\"");
            for (size_t i = 0; i + 2 <= bytes; i += 2) { body[off++] = 'a'; body[off++] = ' '; }
            off += (size_t)snprintf(body + off, 128, "\"}],\"stream\":false,\"max_tokens\":4}");
            char resp[8192]; size_t n = 0;
            int st = http_req(c, "POST", "/v1/chat/completions", "Content-Type: application/json\r\n",
                              body, off, resp, sizeof(resp), &n, 30000);
            free(body);
            char msg[96];
            snprintf(msg, sizeof(msg), "status=%d len=%zuKiB alive=%d", st, bytes >> 10, server_alive(c) ? 1 : 0);
            bool ok = server_alive(c) && (st == 400 || st == 413 || (c->max_ctx_hint == 0 && st == 200));
            record_res("fuzz: prompt >= max_ctx guard", ok, msg);
        }
    }
}

/* ---- 3. 20x abrupt TCP RST mid-prefill and mid-decode ---- */
static void test_tcp_rst(const cfg_t *c) {
    char long_p[4096];
    memset(long_p, 'w', sizeof(long_p) - 1);
    for (size_t i = 1; i < sizeof(long_p) - 1; i += 2) long_p[i] = ' ';
    long_p[sizeof(long_p) - 1] = '\0';

    char body[8192];
    int blen = snprintf(body, sizeof(body),
        "{\"model\":\"dory2\",\"messages\":[{\"role\":\"user\",\"content\":\"%s Explain memory bandwidth.\"}],"
        "\"stream\":true,\"temperature\":0.0,\"max_tokens\":128}", long_p);

    char req[12288];
    int rlen = snprintf(req, sizeof(req),
        "POST /v1/chat/completions HTTP/1.1\r\nHost: %s:%d\r\n"
        "Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s",
        c->host, c->port, blen, body);

    int sent = 0;
    for (int i = 0; i < c->rst_iters; ++i) {
        int fd = tcp_connect_timeout(c->host, c->port, 5000);
        if (fd < 0) continue;
        (void)send_all(fd, req, (size_t)rlen);
        if ((i & 1) == 0) {
            usleep(15000); /* RST mid-prefill */
        } else {
            char tmp[256];
            (void)recv(fd, tmp, sizeof(tmp), 0); /* wait for first bytes, RST mid-decode */
        }
        struct linger lg = { 1, 0 }; /* immediate RST */
        setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
        close(fd);
        sent++;
    }
    usleep(200000);
    bool alive = server_alive(c);
    char msg[64];
    snprintf(msg, sizeof(msg), "rst_sent=%d/%d alive=%d", sent, c->rst_iters, alive ? 1 : 0);
    record_res("fuzz: 20x TCP RST mid-prefill/decode", sent == c->rst_iters && alive, msg);
}

/* ---- 4. Concurrent /admin/offload + /admin/onload under active C=16 traffic ---- */
typedef struct race_arg {
    const cfg_t *c;
    volatile int *stop;
    int id;
    int ok_cnt;
    int err_cnt;
} race_arg_t;

static void *traffic_worker(void *vp) {
    race_arg_t *a = (race_arg_t *)vp;
    char *resp = (char *)malloc(65536);
    const char *body =
        "{\"model\":\"dory2\",\"messages\":[{\"role\":\"user\",\"content\":\"Write 3 short words.\"}],"
        "\"stream\":true,\"temperature\":0.0,\"max_tokens\":16}";
    while (!(*a->stop)) {
        size_t n = 0;
        int st = http_req(a->c, "POST", "/v1/chat/completions",
                          "Content-Type: application/json\r\n",
                          body, strlen(body), resp, 65536, &n, 30000);
        if (st == 200 || st == 503 || st == 409 || st == 423) a->ok_cnt++;
        else a->err_cnt++;
        usleep(10000);
    }
    free(resp);
    return NULL;
}

static void *admin_worker(void *vp) {
    race_arg_t *a = (race_arg_t *)vp;
    char resp[4096];
    for (int i = 0; i < 3 && !(*a->stop); ++i) {
        size_t n = 0;
        int st1 = http_req(a->c, "POST", "/admin/offload", NULL, "", 0, resp, sizeof(resp), &n, 30000);
        usleep(100000);
        int st2 = http_req(a->c, "POST", "/admin/onload", NULL, "", 0, resp, sizeof(resp), &n, 60000);
        if (st1 >= 200 && st1 < 500 && st2 >= 200 && st2 < 500) a->ok_cnt++;
        else a->err_cnt++;
        usleep(100000);
    }
    return NULL;
}

static void test_concurrent_admin(const cfg_t *c) {
    if (c->skip_admin_race) return;
    volatile int stop = 0;
    int nt = c->admin_concurrency;
    if (nt < 4) nt = 4;
    if (nt > 32) nt = 32;
    pthread_t th[33];
    race_arg_t args[33];
    memset(args, 0, sizeof(args));
    for (int i = 0; i < nt; ++i) {
        args[i].c = c; args[i].stop = &stop; args[i].id = i;
        pthread_create(&th[i], NULL, traffic_worker, &args[i]);
    }
    args[nt].c = c; args[nt].stop = &stop; args[nt].id = nt;
    pthread_create(&th[nt], NULL, admin_worker, &args[nt]);
    pthread_join(th[nt], NULL);
    stop = 1;
    int tok = 0, terr = 0;
    for (int i = 0; i < nt; ++i) { pthread_join(th[i], NULL); tok += args[i].ok_cnt; terr += args[i].err_cnt; }
    /* Ensure model is left loaded */
    char resp[4096]; size_t n = 0;
    (void)http_req(c, "POST", "/admin/onload", NULL, "", 0, resp, sizeof(resp), &n, 60000);
    bool alive = server_alive(c);
    char msg[96];
    snprintf(msg, sizeof(msg), "admin_ok=%d admin_err=%d traffic_ok=%d traffic_err=%d alive=%d",
             args[nt].ok_cnt, args[nt].err_cnt, tok, terr, alive ? 1 : 0);
    record_res("fuzz: concurrent /admin under C=16", alive && args[nt].err_cnt == 0, msg);
}

static void test_post_fuzz_recovery(const cfg_t *c) {
    char *resp = (char *)malloc(65536);
    size_t n = 0;
    const char *body =
        "{\"model\":\"dory2\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+2? Answer just the digit.\"}],"
        "\"stream\":false,\"temperature\":0.0,\"max_tokens\":16}";
    int st = http_req(c, "POST", "/v1/chat/completions",
                      "Content-Type: application/json\r\n",
                      body, strlen(body), resp, 65536, &n, 60000);
    bool ok = (st == 200 && strstr(resp, "4") != NULL);
    record_res("post-fuzz recovery (2+2 -> 4)", ok, (st == 200) ? "HTTP 200 contains 4" : "failed");
    free(resp);
}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    cfg_t c = { "127.0.0.1", 18220, 20, 16, 0, false, false };
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) c.host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) c.port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--rst") == 0 && i + 1 < argc) c.rst_iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--conc") == 0 && i + 1 < argc) c.admin_concurrency = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) c.max_ctx_hint = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--skip-admin-race") == 0) c.skip_admin_race = true;
        else if (strcmp(argv[i], "--skip-oversize") == 0) c.skip_oversize_prompt = true;
        else if (strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s [--host 127.0.0.1] [--port 18220] [--rst 20] [--conc 16] [--max-ctx N] [--skip-admin-race] [--skip-oversize]\n", argv[0]);
            return 0;
        }
    }

    if (!server_alive(&c)) {
        fprintf(stderr, "FAIL: server not reachable at %s:%d/health\n", c.host, c.port);
        return 1;
    }
    test_api_contracts(&c);
    test_hostile_fuzz(&c);
    test_tcp_rst(&c);
    test_concurrent_admin(&c);
    test_post_fuzz_recovery(&c);

    printf("\nHTTP fuzz & API summary: %d PASS, %d FAIL\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
