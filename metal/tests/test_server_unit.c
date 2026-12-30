/*
 * Offline pure-C11 unit test for dory2_server.c using an in-process mock backend.
 * Zero Metal GPU usage, zero live services touched!
 * Tests:
 *   1. SSE streaming UTF-8 holdback across split 1-byte BPE tokens (≡, ≠, ✓, →, 🚀, 中文)
 *      in BOTH reasoning_content (<think>) AND content — asserts 0xEF 0xBF 0xBD (\ufffd)
 *      NEVER appears and all multi-byte characters arrive intact.
 *   2. "timings" JSON object (prompt_n, cache_n, prompt_ms, prompt_per_second,
 *      predicted_n, predicted_ms, predicted_per_second) on /v1/chat/completions
 *      for BOTH streaming final chunk AND non-streaming response.
 *   3. Large (>20KB) XML tool call arguments over /v1/chat/completions (both
 *      streaming and non-streaming) with ZERO 8KB/16KB truncation.
 */
#define _DARWIN_C_SOURCE 1

#include "dory2_common.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

typedef struct mock_backend {
    dory2_tokenizer_t *tok;
    const dory2_token_t *seq;
    size_t seq_len;
    uint32_t cached_tokens;
    double prefill_s;
    double decode_s;
    bool last_dynamic_loops;
    bool last_is_compaction;
    bool last_post_tool_error;
    bool last_retry_after_fail;
    bool last_has_traceback;
    uint32_t last_turn_idx;
    uint32_t last_turn_start_idx;
    uint32_t last_stratum;
    uint32_t last_loops_override;
    uint32_t mock_routed_loops;
    float mock_router_score;
    uint32_t mock_sdl_mode;
    uint32_t mock_sdl_deesc;
    uint32_t mock_sdl_think;
    uint32_t mock_sdl_ans;
    uint64_t mock_sdl_sum_k;
    const char *lora_names[DORY2_MAX_LORA_ADAPTERS];
    uint32_t n_loras;
    int32_t last_lora_id;
    bool last_lora_explicit;
    uint32_t generate_calls;
} mock_backend_t;

static dory2_status_t mock_generate(
    void *ctx, const dory2_gen_request_t *req,
    dory2_token_cb_t cb, void *cb_ctx, dory2_gen_stats_t *st)
{
    mock_backend_t *mb = (mock_backend_t *)ctx;
    mb->generate_calls++;
    mb->last_dynamic_loops = req->dynamic_loops;
    mb->last_is_compaction = req->is_compaction_turn;
    mb->last_post_tool_error = req->router_is_post_tool_error;
    mb->last_retry_after_fail = req->router_is_retry_after_fail;
    mb->last_has_traceback = req->router_has_traceback;
    mb->last_turn_idx = req->router_turn_idx;
    mb->last_turn_start_idx = req->router_turn_start_idx;
    mb->last_stratum = req->router_stratum;
    mb->last_loops_override = req->loops_override;
    mb->last_lora_id = req->lora_id;
    mb->last_lora_explicit = req->lora_explicit;
    for (size_t i = 0u; i < mb->seq_len; ++i) {
        dory2_gen_token_ev_t ev;
        memset(&ev, 0, sizeof(ev));
        ev.token = mb->seq[i];
        if (cb && !cb(cb_ctx, &ev)) break;
    }
    if (st) {
        st->prompt_tokens = (uint32_t)req->prompt_len;
        st->cached_tokens = mb->cached_tokens;
        st->completion_tokens = (uint32_t)mb->seq_len;
        st->prefill_s = mb->prefill_s;
        st->decode_s = mb->decode_s;
        st->finish_reason = "stop";
        st->routed_loops = mb->mock_routed_loops;
        st->router_score = mb->mock_router_score;
        st->router_used = (mb->mock_routed_loops > 0u);
        st->sdl_mode = mb->mock_sdl_mode;
        st->sdl_deescalations = mb->mock_sdl_deesc;
        st->sdl_think_tokens = mb->mock_sdl_think;
        st->sdl_answer_tokens = mb->mock_sdl_ans;
        st->sdl_sum_k = mb->mock_sdl_sum_k;
    }
    return DORY2_OK;
}

static const dory2_tokenizer_t *mock_get_tok(void *ctx) { return ((mock_backend_t *)ctx)->tok; }
static dory2_status_t mock_health(void *ctx) { (void)ctx; return DORY2_OK; }
static uint32_t mock_get_lora_count(void *ctx) { return ((mock_backend_t *)ctx)->n_loras; }
static const char *mock_get_lora_name(void *ctx, uint32_t idx) {
    mock_backend_t *mb = (mock_backend_t *)ctx;
    return (idx < mb->n_loras) ? mb->lora_names[idx] : NULL;
}

static void *server_thread_fn(void *vp) {
    (void)dory2_server_run((dory2_server_t *)vp);
    return NULL;
}

static char *http_get(uint16_t port, const char *path, size_t *out_len) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    struct timeval tv = { 5, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int connected = 0;
    for (int i = 0; i < 50; ++i) {
        if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) { connected = 1; break; }
        usleep(10000);
    }
    CHECK(connected == 1);
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "GET %s HTTP/1.1\r\nHost: 127.0.0.1:%u\r\nConnection: close\r\n\r\n",
        path, (unsigned)port);
    CHECK(hlen > 0);
    CHECK(send(fd, hdr, (size_t)hlen, 0) == (ssize_t)hlen);
    size_t cap = 65536u, len = 0u;
    char *resp = (char *)malloc(cap);
    CHECK(resp != NULL);
    for (;;) {
        if (len + 4096u + 1u > cap) {
            cap *= 2u;
            char *nr = (char *)realloc(resp, cap);
            CHECK(nr != NULL);
            resp = nr;
        }
        ssize_t n = recv(fd, resp + len, 4096u, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        len += (size_t)n;
    }
    resp[len] = '\0';
    close(fd);
    if (out_len) *out_len = len;
    return resp;
}

static char *http_post(uint16_t port, const char *path, const char *body, size_t *out_len) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    struct timeval tv = { 5, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int connected = 0;
    for (int i = 0; i < 50; ++i) {
        if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) { connected = 1; break; }
        usleep(10000);
    }
    CHECK(connected == 1);
    size_t blen = strlen(body);
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "POST %s HTTP/1.1\r\nHost: 127.0.0.1:%u\r\nContent-Type: application/json\r\n"
        "Content-Length: %zu\r\nConnection: close\r\n\r\n",
        path, (unsigned)port, blen);
    CHECK(hlen > 0);
    CHECK(send(fd, hdr, (size_t)hlen, 0) == (ssize_t)hlen);
    CHECK(send(fd, body, blen, 0) == (ssize_t)blen);

    size_t cap = 65536u, len = 0u;
    char *resp = (char *)malloc(cap);
    CHECK(resp != NULL);
    for (;;) {
        if (len + 4096u + 1u > cap) {
            cap *= 2u;
            char *nr = (char *)realloc(resp, cap);
            CHECK(nr != NULL);
            resp = nr;
        }
        ssize_t n = recv(fd, resp + len, 4096u, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        len += (size_t)n;
    }
    resp[len] = '\0';
    close(fd);
    if (out_len) *out_len = len;
    return resp;
}

/* Build a minimal 260-token byte-level tokenizer:
 *   0..255: GPT-2 single-byte tokens (exact byte_enc for every byte 0..255)
 *   256: <think>, 257: </think>, 258: <|im_start|>, 259: <|im_end|>
 */
static dory2_tokenizer_t *make_byte_tokenizer(void) {
    char *pieces[260];
    uint32_t lens[260];
    int32_t types[260];
    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        int cp = direct ? b : next_cp++;
        pieces[b] = (char *)calloc(1u, 4u);
        if (cp < 0x80) {
            pieces[b][0] = (char)cp;
            lens[b] = 1u;
        } else {
            pieces[b][0] = (char)(0xC0u | (cp >> 6));
            pieces[b][1] = (char)(0x80u | (cp & 0x3Fu));
            lens[b] = 2u;
        }
        types[b] = 1;
    }
    const char *sp[4] = { "<think>", "</think>", "<|im_start|>", "<|im_end|>" };
    for (int i = 0; i < 4; ++i) {
        pieces[256 + i] = strdup(sp[i]);
        lens[256 + i] = (uint32_t)strlen(sp[i]);
        types[256 + i] = 3;
    }
    dory2_tokenizer_t *tok = NULL;
    CHECK(dory2_tokenizer_init_from_arrays(&tok, (const char *const *)pieces, lens, types, 260u,
                                           NULL, 0u, NULL, 258, 259, 259) == DORY2_OK);
    for (int i = 0; i < 260; ++i) free(pieces[i]);
    return tok;
}

static size_t encode_raw_bytes(const char *s, size_t len, dory2_token_t *out) {
    for (size_t i = 0u; i < len; ++i) out[i] = (dory2_token_t)(unsigned char)s[i];
    return len;
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);

    dory2_tokenizer_t *tok = make_byte_tokenizer();
    mock_backend_t mb;
    memset(&mb, 0, sizeof(mb));
    mb.tok = tok;
    mb.cached_tokens = 12u;
    mb.prefill_s = 0.025;
    mb.decode_s = 0.100;

    dory2_backend_ops_t ops;
    memset(&ops, 0, sizeof(ops));
    ops.generate = mock_generate;
    ops.get_tokenizer = mock_get_tok;
    ops.health = mock_health;
    ops.get_lora_count = mock_get_lora_count;
    ops.get_lora_name = mock_get_lora_name;

    dory2_server_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    strcpy(cfg.host, "127.0.0.1");
    cfg.port = (uint16_t)(28200u + (getpid() % 1000));
    strcpy(cfg.model_id, "dory2-unit-test");
    cfg.default_thinking = true;
    cfg.tool_format = DORY2_TOOL_FMT_DORY2_XML;

    dory2_server_t *srv = NULL;
    CHECK(dory2_server_init(&srv, &ops, &mb, &cfg) == DORY2_OK);
    pthread_t th;
    CHECK(pthread_create(&th, NULL, server_thread_fn, srv) == 0);
    usleep(50000);

    /* Test 1: Split 1-byte UTF-8 tokens across SSE in reasoning_content + content + timings */
    {
        const char *think_txt = "check \xE2\x89\xA1 \xE2\x89\xA0 \xE2\x9C\x93"; /* ≡ ≠ ✓ */
        const char *body_txt  = "ok \xE2\x86\x92 \xF0\x9F\x9A\x80 \xE4\xB8\xAD\xE6\x96\x87"; /* → 🚀 中文 */
        dory2_token_t seq[256];
        size_t n = 0u;
        n += encode_raw_bytes(think_txt, strlen(think_txt), seq + n);
        seq[n++] = 257; /* </think> */
        n += encode_raw_bytes(body_txt, strlen(body_txt), seq + n);
        mb.seq = seq;
        mb.seq_len = n;

        const char *req_stream = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}";
        size_t rlen = 0u;
        char *resp = http_post(cfg.port, "/v1/chat/completions", req_stream, &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        /* Zero U+FFFD replacement bytes (\xEF\xBF\xBD) allowed anywhere in SSE output! */
        CHECK(strstr(resp, "\xEF\xBF\xBD") == NULL);
        CHECK(strstr(resp, "\xE2\x89\xA1") != NULL); /* ≡ intact */
        CHECK(strstr(resp, "\xE2\x89\xA0") != NULL); /* ≠ intact */
        CHECK(strstr(resp, "\xE2\x9C\x93") != NULL); /* ✓ intact */
        CHECK(strstr(resp, "\xE2\x86\x92") != NULL); /* → intact */
        CHECK(strstr(resp, "\xF0\x9F\x9A\x80") != NULL); /* 🚀 intact */
        CHECK(strstr(resp, "\xE4\xB8\xAD") != NULL); /* 中 intact */
        /* Timings MUST be present on streaming final chunk */
        CHECK(strstr(resp, "\"timings\":{") != NULL);
        CHECK(strstr(resp, "\"prompt_n\":") != NULL);
        CHECK(strstr(resp, "\"prompt_ms\":25.000") != NULL);
        CHECK(strstr(resp, "\"prompt_per_second\":") != NULL);
        CHECK(strstr(resp, "\"predicted_n\":") != NULL);
        CHECK(strstr(resp, "\"predicted_ms\":100.000") != NULL);
        CHECK(strstr(resp, "\"predicted_per_second\":") != NULL);
        CHECK(strstr(resp, "data: [DONE]") != NULL);
        free(resp);

        /* Non-streaming /v1/chat/completions MUST also emit timings */
        const char *req_nostream = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}";
        resp = http_post(cfg.port, "/v1/chat/completions", req_nostream, &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(resp, "\xEF\xBF\xBD") == NULL);
        CHECK(strstr(resp, "\"timings\":{") != NULL);
        CHECK(strstr(resp, "\"prompt_n\":") != NULL);
        CHECK(strstr(resp, "\"prompt_ms\":25.000") != NULL);
        CHECK(strstr(resp, "\"predicted_ms\":100.000") != NULL);
        CHECK(strstr(resp, "\"predicted_per_second\":") != NULL);
        free(resp);
        printf("PASS: server SSE UTF-8 holdback (0 \\ufffd) + /v1/chat/completions timings (stream & non-stream)\n");
    }

    /* Test 2: Large (>20KB) XML tool call over /v1/chat/completions (stream & non-stream) */
    {
        const size_t payload_sz = 22000u;
        char *big_val = (char *)malloc(payload_sz + 1u);
        CHECK(big_val != NULL);
        memset(big_val, 'X', payload_sz);
        memcpy(big_val, "START_MARKER_", 13u);
        memcpy(big_val + payload_sz - 11u, "_END_MARKER", 11u);
        big_val[payload_sz] = '\0';

        size_t xml_cap = payload_sz + 512u;
        char *xml_out = (char *)malloc(xml_cap);
        CHECK(xml_out != NULL);
        int xl = snprintf(xml_out, xml_cap,
            "<tool_call>\n<function=write_file>\n<parameter=content>\n%s\n</parameter>\n</function>\n</tool_call>",
            big_val);
        CHECK(xl > 0 && (size_t)xl < xml_cap);

        dory2_token_t *seq = (dory2_token_t *)malloc(((size_t)xl + 8u) * sizeof(*seq));
        CHECK(seq != NULL);
        size_t n = 0u;
        seq[n++] = 257; /* </think> */
        n += encode_raw_bytes(xml_out, (size_t)xl, seq + n);
        mb.seq = seq;
        mb.seq_len = n;

        const char *req_t_ns =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"write\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"write_file\","
            "\"parameters\":{\"type\":\"object\",\"properties\":{\"content\":{\"type\":\"string\"}}}}}],"
            "\"stream\":false}";
        size_t rlen = 0u;
        char *resp = http_post(cfg.port, "/v1/chat/completions", req_t_ns, &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(resp, "START_MARKER_") != NULL);
        CHECK(strstr(resp, "_END_MARKER") != NULL);
        CHECK(strstr(resp, "\"finish_reason\":\"tool_calls\"") != NULL);
        CHECK(strstr(resp, "\"timings\":{") != NULL);
        free(resp);

        const char *req_t_st =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"write\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"write_file\","
            "\"parameters\":{\"type\":\"object\",\"properties\":{\"content\":{\"type\":\"string\"}}}}}],"
            "\"stream\":true}";
        resp = http_post(cfg.port, "/v1/chat/completions", req_t_st, &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(resp, "START_MARKER_") != NULL);
        CHECK(strstr(resp, "_END_MARKER") != NULL);
        CHECK(strstr(resp, "\"finish_reason\":\"tool_calls\"") != NULL);
        CHECK(strstr(resp, "\"timings\":{") != NULL);
        free(resp);

        free(seq);
        free(xml_out);
        free(big_val);
        printf("PASS: server large 22KB XML tool_call (stream & non-stream, zero truncation + timings)\n");
    }

    /* Test 3: Dynamic loops ("loops":"auto", "reasoning_effort":"auto", compaction pin, usage telemetry) */
    {
        dory2_token_t seq[32];
        size_t n = 0u;
        seq[n++] = 257; /* </think> */
        n += encode_raw_bytes("ok", 2u, seq + n);
        mb.seq = seq;
        mb.seq_len = n;
        mb.mock_routed_loops = 2u;
        mb.mock_router_score = 2.1875f;

        const char *req_auto_ns =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"solve 2+2\"}],\"loops\":\"auto\",\"stream\":false}";
        size_t rlen = 0u;
        char *resp = http_post(cfg.port, "/v1/chat/completions", req_auto_ns, &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(mb.last_dynamic_loops == true && mb.last_loops_override == 0u && mb.last_is_compaction == false);
        CHECK(strstr(resp, "\"dory_routed_loops\":2") != NULL);
        CHECK(strstr(resp, "\"dory_router_score\":2.1875") != NULL);
        free(resp);

        const char *req_auto_st =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"generate <compaction_brief>\"}],\"reasoning_effort\":\"auto\",\"stream\":true}";
        mb.mock_routed_loops = 4u;
        mb.mock_router_score = 4.0000f;
        resp = http_post(cfg.port, "/v1/chat/completions", req_auto_st, &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(mb.last_dynamic_loops == true && mb.last_is_compaction == true);
        CHECK(strstr(resp, "\"dory_routed_loops\":4") != NULL);
        CHECK(strstr(resp, "\"dory_router_score\":4.0000") != NULL);
        free(resp);

        const char *req_comp_flag =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"summarize\"}],\"loops\":\"auto\",\"is_compaction_turn\":true,\"stream\":false}";
        resp = http_post(cfg.port, "/v1/chat/completions", req_comp_flag, &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(mb.last_dynamic_loops == true && mb.last_is_compaction == true);
        free(resp);

        /* Multi-turn tool error + traceback metadata propagation */
        const char *req_tool_err =
            "{\"messages\":["
            "{\"role\":\"user\",\"content\":\"fix pytest\"},"
            "{\"role\":\"assistant\",\"content\":\"running pytest\"},"
            "{\"role\":\"tool\",\"content\":\"exit code: 1\\nTraceback (most recent call last):\\nAssertionError: fail\"}"
            "],\"loops\":\"auto\",\"stream\":false}";
        resp = http_post(cfg.port, "/v1/chat/completions", req_tool_err, &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(mb.last_turn_idx == 1u && mb.last_post_tool_error == true &&
              mb.last_retry_after_fail == true && mb.last_has_traceback == true &&
              mb.last_turn_start_idx > 0u && mb.last_stratum == 2u);
        free(resp);

        /* Clean multi-turn tool output (exit code: 0 + empty stderr:\n) must NOT flag tool error */
        const char *req_tool_ok =
            "{\"messages\":["
            "{\"role\":\"user\",\"content\":\"list files\"},"
            "{\"role\":\"assistant\",\"content\":\"running ls\"},"
            "{\"role\":\"tool\",\"content\":\"exit code: 0\\nstderr:\\n\\nREADME.md\"}"
            "],\"loops\":\"auto\",\"stream\":false}";
        resp = http_post(cfg.port, "/v1/chat/completions", req_tool_ok, &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(mb.last_turn_idx == 1u && mb.last_post_tool_error == false &&
              mb.last_retry_after_fail == false && mb.last_has_traceback == false &&
              mb.last_stratum == 2u);
        free(resp);

        printf("PASS: server dynamic routing (loops:auto, reasoning_effort:auto, compaction pin, v3 turn-meta propagation)\n");
    }

    /* Test 4: Multi-adapter hot-loading (/v1/models, model:adapter suffix, lora_adapter field, 400 unknown, default compat) */
    {
        dory2_token_t seq[32];
        size_t n = 0u;
        seq[n++] = 257; /* </think> */
        n += encode_raw_bytes("ok", 2u, seq + n);
        mb.seq = seq;
        mb.seq_len = n;
        mb.mock_routed_loops = 0u;

        /* 4a. Zero adapters loaded: /v1/models lists base only, unknown adapter -> 400 without invoking generate */
        mb.n_loras = 0u;
        size_t rlen = 0u;
        char *resp = http_get(cfg.port, "/v1/models", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(resp, "\"id\":\"dory2-unit-test\"") != NULL);
        CHECK(strstr(resp, "\"id\":\"dory2-unit-test:") == NULL);
        free(resp);

        uint32_t calls_before = mb.generate_calls;
        resp = http_post(cfg.port, "/v1/chat/completions",
            "{\"model\":\"dory2-unit-test:math\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 400 Bad Request") != NULL);
        CHECK(strstr(resp, "unknown lora adapter: math") != NULL);
        CHECK(mb.generate_calls == calls_before);
        free(resp);

        /* 4b. Named adapters only (code, math, chat) -> no "default" */
        mb.lora_names[0] = "code";
        mb.lora_names[1] = "math";
        mb.lora_names[2] = "chat";
        mb.n_loras = 3u;

        resp = http_get(cfg.port, "/v1/models", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(resp, "\"id\":\"dory2-unit-test\"") != NULL);
        CHECK(strstr(resp, "\"id\":\"dory2-unit-test:code\"") != NULL);
        CHECK(strstr(resp, "\"id\":\"dory2-unit-test:math\"") != NULL);
        CHECK(strstr(resp, "\"id\":\"dory2-unit-test:chat\"") != NULL);
        free(resp);

        /* Base model (omitted adapter when no "default") -> lora_id = -1, no dory_lora_adapter in usage */
        resp = http_post(cfg.port, "/v1/chat/completions",
            "{\"model\":\"dory2-unit-test\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(mb.last_lora_explicit == true && mb.last_lora_id == -1);
        CHECK(strstr(resp, "\"dory_lora_adapter\"") == NULL);
        free(resp);

        /* model:math suffix on /v1/chat/completions (non-stream & stream) */
        resp = http_post(cfg.port, "/v1/chat/completions",
            "{\"model\":\"dory2-unit-test:math\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(mb.last_lora_explicit == true && mb.last_lora_id == 1);
        CHECK(strstr(resp, "\"dory_lora_adapter\":\"math\"") != NULL);
        free(resp);

        resp = http_post(cfg.port, "/v1/chat/completions",
            "{\"model\":\"dory2-unit-test:math\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(mb.last_lora_explicit == true && mb.last_lora_id == 1);
        CHECK(strstr(resp, "\"dory_lora_adapter\":\"math\"") != NULL);
        free(resp);

        /* Explicit lora_adapter field on /v1/chat/completions & /v1/responses */
        resp = http_post(cfg.port, "/v1/chat/completions",
            "{\"model\":\"dory2-unit-test\",\"lora_adapter\":\"chat\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(mb.last_lora_explicit == true && mb.last_lora_id == 2);
        CHECK(strstr(resp, "\"dory_lora_adapter\":\"chat\"") != NULL);
        free(resp);

        resp = http_post(cfg.port, "/v1/responses",
            "{\"model\":\"dory2-unit-test:code\",\"input\":\"hi\",\"stream\":false}", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(mb.last_lora_explicit == true && mb.last_lora_id == 0);
        CHECK(strstr(resp, "\"dory_lora_adapter\":\"code\"") != NULL);
        free(resp);

        resp = http_post(cfg.port, "/v1/responses",
            "{\"model\":\"dory2-unit-test\",\"lora_adapter\":\"chat\",\"input\":\"hi\",\"stream\":true}", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(mb.last_lora_explicit == true && mb.last_lora_id == 2);
        CHECK(strstr(resp, "\"dory_lora_adapter\":\"chat\"") != NULL);
        free(resp);

        /* model:none explicitly selects base (-1) */
        resp = http_post(cfg.port, "/v1/chat/completions",
            "{\"model\":\"dory2-unit-test:none\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(mb.last_lora_explicit == true && mb.last_lora_id == -1);
        CHECK(strstr(resp, "\"dory_lora_adapter\"") == NULL);
        free(resp);

        /* Unknown adapter returns 400 Bad Request cleanly */
        calls_before = mb.generate_calls;
        resp = http_post(cfg.port, "/v1/responses",
            "{\"model\":\"dory2-unit-test\",\"lora_adapter\":\"ghost\",\"input\":\"hi\",\"stream\":false}", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 400 Bad Request") != NULL);
        CHECK(strstr(resp, "unknown lora adapter: ghost") != NULL);
        CHECK(mb.generate_calls == calls_before);
        free(resp);

        /* 4c. Backwards-compat "default" adapter applies when omitted, overridden by :none or :math */
        mb.lora_names[0] = "default";
        mb.lora_names[1] = "math";
        mb.n_loras = 2u;

        resp = http_post(cfg.port, "/v1/chat/completions",
            "{\"model\":\"dory2-unit-test\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(mb.last_lora_explicit == true && mb.last_lora_id == 0);
        CHECK(strstr(resp, "\"dory_lora_adapter\":\"default\"") != NULL);
        free(resp);

        resp = http_post(cfg.port, "/v1/chat/completions",
            "{\"model\":\"dory2-unit-test:none\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(mb.last_lora_explicit == true && mb.last_lora_id == -1);
        CHECK(strstr(resp, "\"dory_lora_adapter\"") == NULL);
        free(resp);

        resp = http_post(cfg.port, "/v1/chat/completions",
            "{\"model\":\"dory2-unit-test:math\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(mb.last_lora_explicit == true && mb.last_lora_id == 1);
        CHECK(strstr(resp, "\"dory_lora_adapter\":\"math\"") != NULL);
        free(resp);

        printf("PASS: server multi-adapter LoRA (/v1/models, model:adapter, lora_adapter, :none, default compat, 400 unknown)\n");
    }

    /* 5. Server SDL telemetry fields in usage JSON (non-stream & stream) */
    {
        dory2_token_t seq[16];
        size_t n = 0u;
        n += encode_raw_bytes("think", 5u, seq + n);
        seq[n++] = 257; /* </think> */
        n += encode_raw_bytes("done", 4u, seq + n);
        mb.seq = seq;
        mb.seq_len = n;
        mb.n_loras = 0u;
        mb.mock_routed_loops = 4u;
        mb.mock_router_score = 3.25f;
        mb.mock_sdl_mode = 1u; /* hybrid_k2 */
        mb.mock_sdl_deesc = 1u;
        mb.mock_sdl_think = 6u;
        mb.mock_sdl_ans = 4u;
        mb.mock_sdl_sum_k = 32u; /* mean_k = 3.2000 */

        size_t rlen = 0u;
        char *resp = http_post(cfg.port, "/v1/chat/completions",
            "{\"model\":\"dory2-unit-test\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(resp, "\"dory_sdl_mode\":\"hybrid_k2\"") != NULL);
        CHECK(strstr(resp, "\"dory_sdl_deescalations\":1") != NULL);
        CHECK(strstr(resp, "\"dory_sdl_think_tokens\":6") != NULL);
        CHECK(strstr(resp, "\"dory_sdl_answer_tokens\":4") != NULL);
        CHECK(strstr(resp, "\"dory_sdl_mean_k\":3.2000") != NULL);
        free(resp);

        resp = http_post(cfg.port, "/v1/chat/completions",
            "{\"model\":\"dory2-unit-test\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}", &rlen);
        CHECK(strstr(resp, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(resp, "\"dory_sdl_mode\":\"hybrid_k2\"") != NULL);
        CHECK(strstr(resp, "\"dory_sdl_mean_k\":3.2000") != NULL);
        free(resp);

        mb.mock_sdl_mode = 0u;
        printf("PASS: server SDL usage telemetry (dory_sdl_mode, deescalations, think/answer tokens, mean_k)\n");
    }

    dory2_server_stop(srv);
    pthread_join(th, NULL);
    dory2_server_destroy(srv);
    dory2_tokenizer_destroy(tok);
    printf("ALL test_server_unit PASSED\n");
    return 0;
}
