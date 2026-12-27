/*
 * Pure-C11 Tokenizer & Chat-Template Parity Harness.
 * Modes:
 *   (default / --self-test): Loads Dory 2.0 tokenizer.json and validates key
 *     Pixtral/Tekken tokenizations + encode/decode round-trip.
 *   --tokenizer <path> --batch: Reads N test cases from stdin:
 *     Line format: <parse_special 0|1> <byte_len>\n<raw bytes of byte_len>
 *     Outputs one line per case: comma-separated token IDs (empty line if 0).
 *   --chat-render: Reads a JSON chat request from stdin, writes rendered
 *     Dory 2.0 prompt bytes to stdout.
 */
#include "dory2_common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

static char *read_entire_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t got = (sz > 0) ? fread(buf, 1u, (size_t)sz, f) : 0u;
    fclose(f);
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

static char *read_entire_stdin(size_t *out_len) {
    size_t cap = 4096u, len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    for (;;) {
        if (len + 4096u + 1u > cap) {
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
        }
        size_t n = fread(buf + len, 1u, 4096u, stdin);
        len += n;
        if (n < 4096u) break;
    }
    buf[len] = '\0';
    if (out_len) *out_len = len;
    return buf;
}

static int run_batch_mode(const dory2_tokenizer_t *tok) {
    int ps = 1;
    size_t blen = 0u;
    size_t cap_in = 4096u;
    char *in_buf = (char *)malloc(cap_in);
    size_t cap_ids = 4096u;
    dory2_token_t *ids = (dory2_token_t *)malloc(cap_ids * sizeof(*ids));
    CHECK(in_buf && ids);

    while (scanf("%d %zu", &ps, &blen) == 2) {
        int nl = fgetc(stdin);
        CHECK(nl == '\n');
        if (blen + 1u > cap_in) {
            cap_in = blen + 1u;
            char *nb = (char *)realloc(in_buf, cap_in);
            CHECK(nb != NULL);
            in_buf = nb;
        }
        if (blen > 0u) {
            CHECK(fread(in_buf, 1u, blen, stdin) == blen);
        }
        in_buf[blen] = '\0';

        size_t need_ids = blen + 64u;
        if (need_ids > cap_ids) {
            cap_ids = need_ids;
            dory2_token_t *ni = (dory2_token_t *)realloc(ids, cap_ids * sizeof(*ids));
            CHECK(ni != NULL);
            ids = ni;
        }
        size_t n_out = 0u;
        dory2_status_t st = dory2_tokenizer_encode(tok, in_buf, blen, ps != 0, ids, cap_ids, &n_out);
        if (st == DORY2_ERR_CAPACITY) {
            cap_ids = n_out + 64u;
            dory2_token_t *ni = (dory2_token_t *)realloc(ids, cap_ids * sizeof(*ids));
            CHECK(ni != NULL);
            ids = ni;
            st = dory2_tokenizer_encode(tok, in_buf, blen, ps != 0, ids, cap_ids, &n_out);
        }
        CHECK(st == DORY2_OK);
        for (size_t i = 0u; i < n_out; ++i) {
            if (i > 0u) fputc(',', stdout);
            fprintf(stdout, "%d", (int)ids[i]);
        }
        fputc('\n', stdout);
        fflush(stdout);
    }

    free(in_buf);
    free(ids);
    return 0;
}

static void check_roundtrip(const dory2_tokenizer_t *tok, const char *text) {
    size_t len = strlen(text);
    size_t id_cap = len + 64u;
    dory2_token_t *ids = (dory2_token_t *)malloc(id_cap * sizeof(*ids));
    char *dec = (char *)malloc(len * 4u + 256u);
    CHECK(ids && dec);
    size_t n_ids = 0u, dlen = 0u;
    CHECK(dory2_tokenizer_encode(tok, text, len, true, ids, id_cap, &n_ids) == DORY2_OK);
    CHECK(dory2_tokenizer_decode(tok, ids, n_ids, false, dec, len * 4u + 256u, &dlen) == DORY2_OK);
    CHECK(dlen == len && memcmp(dec, text, len) == 0);
    free(ids);
    free(dec);
}

static int run_self_test(const dory2_tokenizer_t *tok) {
    /* Verify exact Pixtral/Tekken token counts & roundtrips on critical regression inputs */
    static const char *const k_cases[] = {
        "ACCEPT_INCUMBENT",
        "upgrade_directives",
        "quality_band",
        "EV-FTAI-EST-01",
        "EV-FCX-FUND-01",
        "ANTO.L",
        "LUN.TO",
        "rev_growth_pct",
        "min_mktcap_b",
        "    def foo(self):\n        self.d.move_to_end(k)\n",
        "metal/src/dory2_tokenizer.c",
        "<tool_call>\n<function=run_screen>\n<parameter=ticker>\nAAPL\n</parameter>\n</function>\n</tool_call>",
        ("Caf\xC3\xA9 \xC3\xBC" "ber \xCE\xA9 \xCE\xB1 \xE2\x89\xA1 \xE2\x89\xA0 \xE2\x9C\x93 \xE2\x86\x92 \xF0\x9F\x9A\x80 \xE4\xB8\xAD\xE6\x96\x87"),
        "12345 78.40% $1,881.7M",
        "<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    };
    for (size_t i = 0u; i < sizeof(k_cases) / sizeof(k_cases[0]); ++i) {
        check_roundtrip(tok, k_cases[i]);
    }

    /* Spot-check exact HF token counts from #25/#27 regression evidence */
    dory2_token_t ids[64];
    size_t n = 0u;

    /* self.d.move_to_end(k) must be 7 tokens under Pixtral (was 12 under broken GPT-2) */
    const char *py_expr = "self.d.move_to_end(k)";
    CHECK(dory2_tokenizer_encode(tok, py_expr, strlen(py_expr), true, ids, 64u, &n) == DORY2_OK);
    CHECK(n == 7u);

    /* ACCEPT_INCUMBENT must NOT emit standalone '_' (1095) */
    const char *s1 = "ACCEPT_INCUMBENT";
    CHECK(dory2_tokenizer_encode(tok, s1, strlen(s1), true, ids, 64u, &n) == DORY2_OK);
    CHECK(n == 7u);
    for (size_t i = 0u; i < n; ++i) CHECK(ids[i] != 1095);

    /* EV-FTAI-EST-01 must be 9 tokens with single-digit '0','1' */
    const char *s2 = "EV-FTAI-EST-01";
    CHECK(dory2_tokenizer_encode(tok, s2, strlen(s2), true, ids, 64u, &n) == DORY2_OK);
    CHECK(n == 9u);

    /* ANTO.L must be 3 tokens (['AN','TO','.L']) */
    const char *s3 = "ANTO.L";
    CHECK(dory2_tokenizer_encode(tok, s3, strlen(s3), true, ids, 64u, &n) == DORY2_OK);
    CHECK(n == 3u);

    /* 12345 must be 5 single-digit tokens under \p{N} */
    const char *s4 = "12345";
    CHECK(dory2_tokenizer_encode(tok, s4, strlen(s4), true, ids, 64u, &n) == DORY2_OK);
    CHECK(n == 5u);

    printf("PASS: test_tokenizer_parity self-test (%zu roundtrips + Pixtral exact spot checks)\n",
           sizeof(k_cases) / sizeof(k_cases[0]));
    return 0;
}

int main(int argc, char **argv) {
    char default_tok_path[1024];
    const char *env_dir = getenv("DORY2_MODEL_DIR");
    snprintf(default_tok_path, sizeof(default_tok_path), "%s/tokenizer.json",
             (env_dir && env_dir[0]) ? env_dir : "./models/dory-2.0-DL-OBLITERATED-FITQ");
    const char *tok_path = default_tok_path;
    bool batch_mode = false;
    bool chat_render = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) tok_path = argv[++i];
        else if (strcmp(argv[i], "--batch") == 0) batch_mode = true;
        else if (strcmp(argv[i], "--chat-render") == 0) chat_render = true;
    }

    if (chat_render) {
        size_t req_len = 0u;
        char *req = read_entire_stdin(&req_len);
        CHECK(req != NULL);
        size_t pcap = req_len * 4u + 65536u;
        char *prompt = (char *)malloc(pcap);
        size_t plen = 0u;
        CHECK(prompt != NULL);
        dory2_status_t st = dory2_chat_render_request_json_ex(
            req, req_len, true, DORY2_TOOL_FMT_DORY2_XML, prompt, pcap, &plen);
        CHECK(st == DORY2_OK);
        if (plen > 0u) CHECK(fwrite(prompt, 1u, plen, stdout) == plen);
        free(prompt);
        free(req);
        return 0;
    }

    size_t jlen = 0u;
    char *json = read_entire_file(tok_path, &jlen);
    if (!json) {
        fprintf(stderr, "ERROR: failed to read tokenizer json: %s\n", tok_path);
        return 1;
    }
    dory2_tokenizer_t *tok = NULL;
    dory2_status_t st = dory2_tokenizer_init_from_json(&tok, json, jlen, NULL, 1, 11, 11);
    free(json);
    CHECK(st == DORY2_OK && tok != NULL);

    int rc = batch_mode ? run_batch_mode(tok) : run_self_test(tok);
    dory2_tokenizer_destroy(tok);
    return rc;
}
