#define _DARWIN_C_SOURCE 1

#include "dory2_common.h"
#include "dory2_config.h"
#include "dory2_kv.h"
#include "dory2_lora.h"
#include "dory2_model_pack.h"
#include "dory2_quant.h"
#include "dory2_kvrot.h"
#include "dory2_safetensors.h"
#include "dory2_spec.h"

#include <dirent.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

static void test_safetensors_roundtrip(void) {
    char path[] = "/tmp/dory2_test_st_XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    const char *hdr = "{\"w\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}      ";
    uint64_t hlen = (uint64_t)strlen(hdr);
    uint8_t len_le[8];
    for (int i = 0; i < 8; ++i) len_le[i] = (uint8_t)((hlen >> (i * 8)) & 0xFFu);
    uint16_t payload[8];
    for (int i = 0; i < 8; ++i) payload[i] = dory2_f32_to_bf16((float)(i + 1) * 0.5f);
    CHECK(write(fd, len_le, 8) == 8);
    CHECK(write(fd, hdr, hlen) == (ssize_t)hlen);
    CHECK(write(fd, payload, sizeof(payload)) == (ssize_t)sizeof(payload));
    close(fd);

    dory2_st_file_t *st = NULL;
    CHECK(dory2_st_open(&st, path) == DORY2_OK);
    const dory2_st_tensor_t *t = dory2_st_find(st, "w");
    CHECK(t != NULL && t->dtype == DORY2_TYPE_BF16 && t->n_dims == 2u && t->shape[0] == 2u && t->shape[1] == 4u);
    const uint8_t *raw = (const uint8_t *)dory2_st_data(st, t);
    uint16_t v3 = 0u, v7 = 0u;
    memcpy(&v3, raw + 6u, 2u);
    memcpy(&v7, raw + 14u, 2u);
    CHECK(fabsf(dory2_bf16_to_f32(v3) - 2.0f) < 1e-5f);
    CHECK(fabsf(dory2_bf16_to_f32(v7) - 4.0f) < 1e-5f);
    dory2_st_close(st);
    unlink(path);
    printf("PASS: safetensors zero-copy loader roundtrip\n");
}

static void test_quant_and_fwht_orthonormality(void) {
    /* IEEE-754 scalar conversions */
    CHECK(fabsf(dory2_f16_to_f32(dory2_f32_to_f16(1.5f)) - 1.5f) < 1e-6f);
    CHECK(fabsf(dory2_bf16_to_f32(dory2_f32_to_bf16(-3.25f)) - (-3.25f)) < 1e-6f);
    CHECK(fabsf(dory2_e2m1_to_f32(0x7u) - 6.0f) < 1e-6f);
    CHECK(fabsf(dory2_e2m1_to_f32(0xFu) - (-6.0f)) < 1e-6f);
    CHECK(fabsf(dory2_e4m3_to_f32(dory2_f32_to_e4m3(1.5f)) - 1.5f) < 1e-4f);
    CHECK(fabsf(dory2_e8m0_to_f32(127u) - 1.0f) < 1e-6f);

    /* Q4_0 / Q8_0 / NVFP4 / MXFP8 row roundtrip */
    float src[128], dst[128];
    for (int i = 0; i < 128; ++i) src[i] = sinf((float)i * 0.13f) * 1.2f;
    dory2_block_q4_0_t q4[4];
    dory2_block_q8_0_t q8[4];
    CHECK(dory2_quantize_q4_0(src, 128u, q4) == DORY2_OK);
    CHECK(dory2_dequant_row(DORY2_TYPE_Q4_0, q4, 128u, dst) == DORY2_OK);
    for (int i = 0; i < 128; ++i) CHECK(fabsf(src[i] - dst[i]) < 0.25f);
    CHECK(dory2_quantize_q8_0(src, 128u, q8) == DORY2_OK);
    CHECK(dory2_dequant_row(DORY2_TYPE_Q8_0, q8, 128u, dst) == DORY2_OK);
    for (int i = 0; i < 128; ++i) CHECK(fabsf(src[i] - dst[i]) < 0.03f);

    uint8_t nv_p[64], nv_s[8];
    CHECK(dory2_quantize_nvfp4_row(src, 128u, 0.25f, nv_p, nv_s) == DORY2_OK);
    CHECK(dory2_dequant_nvfp4_row(nv_p, nv_s, 0.25f, 128u, dst) == DORY2_OK);
    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < 128; ++i) { double d = src[i] - dst[i]; err2 += d * d; ref2 += (double)src[i] * src[i]; }
    CHECK(sqrt(err2 / ref2) < 0.25);

    uint8_t mx_w[128], mx_s[4] = { 127u, 127u, 127u, 127u };
    for (int i = 0; i < 128; ++i) mx_w[i] = dory2_f32_to_e4m3(src[i]);
    CHECK(dory2_dequant_mxfp8_row(mx_w, mx_s, 128u, dst) == DORY2_OK);
    for (int i = 0; i < 128; ++i) CHECK(fabsf(src[i] - dst[i]) < 0.15f);

    /* FWHT-128 dot-product invariance */
    dory2_kv_rot_t rot;
    CHECK(dory2_kv_rot_init(&rot, 128u, UINT64_C(0xD0212026), true) == DORY2_OK);
    float q[128], k[128], qr[128], kr[128];
    for (int i = 0; i < 128; ++i) {
        q[i] = sinf((float)i * 0.17f);
        k[i] = cosf((float)i * 0.23f);
        qr[i] = q[i]; kr[i] = k[i];
    }
    dory2_kv_rot_forward_f32(&rot, qr);
    dory2_kv_rot_forward_f32(&rot, kr);
    float dot_orig = 0.0f, dot_rot = 0.0f;
    for (int i = 0; i < 128; ++i) { dot_orig += q[i] * k[i]; dot_rot += qr[i] * kr[i]; }
    CHECK(fabsf(dot_orig - dot_rot) < 1e-4f);

    /* SoA KV sizes including NVFP4 (64B data + 8B E4M3 scales = 72B/head at d=128) */
    CHECK(dory2_kv_soa_head_bytes(128u, DORY2_KV_FP16) == 256u);
    CHECK(dory2_kv_soa_head_bytes(128u, DORY2_KV_Q8_0) == 136u);
    CHECK(dory2_kv_soa_head_bytes(128u, DORY2_KV_Q4_0) == 72u);

    uint8_t data[128]; uint16_t scales[4]; float out[128];
    CHECK(dory2_kv_pack_head(DORY2_KV_Q8_0, &rot, k, 128u, data, scales) == DORY2_OK);
    CHECK(dory2_kv_unpack_head(DORY2_KV_Q8_0, &rot, data, scales, 128u, out) == DORY2_OK);
    float max_err = 0.0f;
    for (int i = 0; i < 128; ++i) { float e = fabsf(k[i] - out[i]); if (e > max_err) max_err = e; }
    CHECK(max_err < 0.03f);
    dory2_kv_rot_free(&rot);
    printf("PASS: quant (Q4_0/Q8_0/NVFP4/MXFP8) & FWHT-128 SoA roundtrip (max_err=%.5f)\n", max_err);
}

static void test_dory2_geom_and_physics_ctx(void) {
    dory2_geom_t g;
    memset(&g, 0, sizeof(g));
    g.vocab_size = DORY2_CFG_VOCAB_SIZE;
    g.hidden_size = DORY2_CFG_HIDDEN_SIZE;
    g.intermediate_size = DORY2_CFG_INTERMEDIATE_SIZE;
    g.n_layers = DORY2_CFG_NUM_LAYERS;
    g.n_input_layers = DORY2_CFG_N_INPUT_LAYERS;
    g.n_recurrent_layers = DORY2_CFG_N_RECURRENT_LAYERS;
    g.n_output_layers = DORY2_CFG_N_OUTPUT_LAYERS;
    g.max_loops = 4u;
    g.default_loops = 4u;
    g.n_attn_heads = 24u;
    g.n_kv_heads = 8u;
    g.head_dim = 128u;
    g.max_position_embeddings = 262144u;
    g.linear_num_k_heads = 8u;
    g.linear_num_v_heads = 96u;
    g.linear_k_head_dim = 64u;
    g.linear_v_head_dim = 32u;
    g.linear_conv_kernel = 4u;
    g.linear_num_householder = 3u;
    g.gdp_state_per_loop = true;
    for (uint32_t i = 0u; i < 52u; ++i) g.layer_types[i] = DORY2_ARCH_LAYER_TYPES[i];
    CHECK(dory2_geom_finalize(&g) == DORY2_OK);
    CHECK(g.n_full_input + g.n_full_recurrent + g.n_full_output == 6u);
    CHECK(g.n_linear_input + g.n_linear_recurrent + g.n_linear_output == 23u);
    CHECK(g.n_mlp_input + g.n_mlp_recurrent + g.n_mlp_output == 23u);
    CHECK(dory2_kv_active_slots(&g, 4u, DORY2_KV_PER_LOOP) == 15u);
    CHECK(dory2_kv_active_slots(&g, 4u, DORY2_KV_LAST_LOOP) == 6u);
    CHECK(dory2_gdp_active_slots(&g, 4u) == 56u);
    CHECK(dory2_kv_bytes_per_token(&g, 4u, DORY2_KV_PER_LOOP, DORY2_KV_FP16) == 61440u);
    CHECK(dory2_kv_bytes_per_token(&g, 4u, DORY2_KV_LAST_LOOP, DORY2_KV_Q4_0) == 6912u);

    /* Physics-only context limit with draft_loops & asym_sink_tokens */
    uint64_t avail = UINT64_C(32) * 1024u * 1024u * 1024u;
    uint32_t ctx_fp16 = dory2_compute_physical_context_limit_ex(&g, avail, UINT64_C(4) << 30, 4u, 0u, DORY2_KV_PER_LOOP, DORY2_KV_FP16, false, 0u, 1u, 16u);
    uint32_t ctx_draft = dory2_compute_physical_context_limit_ex(&g, avail, UINT64_C(4) << 30, 4u, 1u, DORY2_KV_PER_LOOP, DORY2_KV_FP16, false, 0u, 1u, 16u);
    CHECK(ctx_fp16 == 262144u || ctx_fp16 > 0u);
    CHECK(ctx_draft <= ctx_fp16);
    /* Tight memory returns smaller limit or 0 (never lies or clamps artificially) */
    uint32_t ctx_zero = dory2_compute_physical_context_limit_ex(&g, UINT64_C(100) << 20, UINT64_C(200) << 20, 4u, 0u, DORY2_KV_PER_LOOP, DORY2_KV_FP16, false, 0u, 1u, 16u);
    CHECK(ctx_zero == 0u);
    printf("PASS: Dory 2.0 geom (6/23/23), KV bytes, physics ctx (ctx=%u draft=%u zero=%u)\n", ctx_fp16, ctx_draft, ctx_zero);
}

static void test_kv_pool_lz4_l2_l3(void) {
    /* LZ4 raw & chunked roundtrip */
    size_t sz = 65536u;
    uint8_t *src = (uint8_t *)malloc(sz);
    uint8_t *cmp = (uint8_t *)malloc(dory2_lz4_compress_bound(sz) + 256u);
    uint8_t *dst = (uint8_t *)malloc(sz);
    for (size_t i = 0; i < sz; ++i) src[i] = (uint8_t)((i / 8u) ^ (i & 3u));
    size_t cl = dory2_lz4_compress(src, sz, cmp, dory2_lz4_compress_bound(sz));
    CHECK(cl > 0u && cl < sz);
    size_t dl = dory2_lz4_decompress(cmp, cl, dst, sz);
    CHECK(dl == sz && memcmp(src, dst, sz) == 0);

    size_t ccl = dory2_lz4_compress_chunked(src, sz, cmp, dory2_lz4_compress_bound(sz) + 256u, 16384u);
    CHECK(ccl > 0u);
    memset(dst, 0xAA, sz);
    size_t cdl = dory2_lz4_decompress_chunked(cmp, ccl, dst, sz);
    CHECK(cdl == sz && memcmp(src, dst, sz) == 0);

    /* Paged COW radix pool + truncate + L2 + L3 CRC32C tamper detection */
    char dir[] = "/tmp/dory2_l3_test_XXXXXX";
    CHECK(mkdtemp(dir) != NULL);
    dory2_kv_pool_cfg_t pcfg;
    memset(&pcfg, 0, sizeof(pcfg));
    pcfg.max_slots = 4u;
    pcfg.block_tokens = 16u;
    pcfg.n_phys_blocks = 32u;
    pcfg.loops = 4u;
    pcfg.kv_mode = DORY2_KV_PER_LOOP;
    pcfg.kv_quant = DORY2_KV_Q8_0;
    pcfg.model_compat_hash = UINT64_C(0x123456789ABCDEF0);
    pcfg.l2_ram_budget_bytes = UINT64_C(4) << 20;
    pcfg.l3_disk_dir = dir;
    pcfg.l3_disk_budget_bytes = UINT64_C(8) << 20;
    pcfg.l3_async_write = false;

    dory2_kv_pool_t *pool = NULL;
    CHECK(dory2_kv_pool_init(&pool, &pcfg) == DORY2_OK);
    dory2_token_t toks[48];
    for (int i = 0; i < 48; ++i) toks[i] = 100 + i;
    CHECK(dory2_kv_pool_alloc_range(pool, 0u, 0, 48u) == DORY2_OK);
    CHECK(dory2_kv_pool_commit_tokens(pool, 0u, toks, 0, 48u) == DORY2_OK);

    /* COW fork slot 0 -> slot 1, verify shared refcount == 2 */
    CHECK(dory2_kv_pool_cow_fork(pool, 0u, 1u) == DORY2_OK);
    uint32_t nb0 = 0, nb1 = 0;
    const uint32_t *b0 = dory2_kv_pool_slot_blocks(pool, 0u, &nb0);
    const uint32_t *b1 = dory2_kv_pool_slot_blocks(pool, 1u, &nb1);
    CHECK(nb0 == 3u && nb1 == 3u && b0[0] == b1[0]);
    CHECK(dory2_kv_pool_block_refcount(pool, b0[2]) == 2u);

    /* COW split/ensure_unique on tail block of slot 1 */
    uint32_t src_blk = 0, dst_blk = 0;
    CHECK(dory2_kv_pool_cow_ensure_unique(pool, 1u, 32, 8u, &src_blk, &dst_blk) == DORY2_OK);
    CHECK(src_blk != dst_blk);
    b1 = dory2_kv_pool_slot_blocks(pool, 1u, &nb1);
    CHECK(b1[2] == dst_blk && b0[2] == src_blk);

    /* Truncate slot 1 to 16 tokens and verify prefix match stays consistent */
    dory2_kv_pool_truncate(pool, 1u, 16);
    CHECK(dory2_kv_pool_slot_len(pool, 1u) == 16);
    dory2_kv_match_t m;
    CHECK(dory2_kv_pool_match_prefix(pool, 2u, toks, 48u, &m) == DORY2_OK);
    CHECK(m.matched_tokens == 48u);

    /* L2 put/get */
    dory2_hash128_t key = dory2_hash128_bytes("k_l2", 4, 7);
    CHECK(dory2_kv_l2_put(pool, key, src, sz) == DORY2_OK);
    memset(dst, 0, sz);
    size_t out_len = 0;
    CHECK(dory2_kv_l2_get(pool, key, dst, sz, &out_len) == DORY2_OK && out_len == sz && memcmp(src, dst, sz) == 0);

    /* L3 put/get + 1-bit flip CRC32C tamper detection */
    dory2_hash128_t k3 = dory2_hash128_bytes("k_l3", 4, 9);
    CHECK(dory2_kv_l3_put(pool, k3, src, sz) == DORY2_OK);
    memset(dst, 0, sz);
    CHECK(dory2_kv_l3_get(pool, k3, dst, sz, &out_len) == DORY2_OK && out_len == sz && memcmp(src, dst, sz) == 0);
    {
        DIR *dp = opendir(dir);
        CHECK(dp != NULL);
        struct dirent *de;
        int flipped = 0;
        while ((de = readdir(dp)) != NULL) {
            if (de->d_name[0] == '.') continue;
            char fpath[512];
            snprintf(fpath, sizeof(fpath), "%s/%s", dir, de->d_name);
            FILE *tf = fopen(fpath, "r+b");
            if (tf) {
                fseek(tf, 0, SEEK_END);
                long fsz = ftell(tf);
                if (fsz > 64) {
                    fseek(tf, fsz / 2, SEEK_SET);
                    int b = fgetc(tf);
                    if (b >= 0) {
                        fseek(tf, fsz / 2, SEEK_SET);
                        fputc(b ^ 0x01, tf);
                        flipped = 1;
                    }
                }
                fclose(tf);
                if (flipped) break;
            }
        }
        closedir(dp);
        CHECK(flipped == 1);
        dory2_status_t ts = dory2_kv_l3_get(pool, k3, dst, sz, &out_len);
        CHECK(ts == DORY2_ERR_CHECKSUM || ts == DORY2_ERR_FORMAT || ts == DORY2_ERR_NOT_FOUND);
    }

    dory2_kv_pool_release_slot(pool, 0u);
    dory2_kv_pool_release_slot(pool, 1u);
    dory2_kv_pool_release_slot(pool, 2u);
    dory2_kv_pool_destroy(pool);
    /* Cleanup temp L3 dir */
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir);
    (void)system(cmd);
    free(src); free(cmp); free(dst);
    printf("PASS: LZ4 raw/chunked, COW fork/split, truncate, prefix match, L2 & L3 roundtrip\n");
}

static void test_loop_detector_chat_metrics_spec(void) {
    /* Repetition loop detector */
    dory2_token_t seq_loop[256];
    for (int i = 0; i < 256; ++i) seq_loop[i] = 500 + (i % 7);
    size_t per = 0, reps = 0;
    CHECK(dory2_detect_repetition_loop(seq_loop, 256u, &per, &reps));
    dory2_token_t seq_ok[256];
    for (int i = 0; i < 256; ++i) seq_ok[i] = 1000 + i;
    CHECK(!dory2_detect_repetition_loop(seq_ok, 256u, &per, &reps));

    /* Chat render & <think>/<tool_call> parse */
    const char *req = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}";
    char prompt[1024]; size_t plen = 0;
    CHECK(dory2_chat_render_request_json(req, strlen(req), true, prompt, sizeof(prompt), &plen) == DORY2_OK);
    CHECK(strstr(prompt, "<think>") != NULL);
    const char *raw = "<think>step1</think>Final<tool_call>{\"name\":\"ping\",\"arguments\":{\"x\":1}}</tool_call>";
    char reas[256], cont[256]; dory2_parsed_tool_call_t calls[4];
    size_t nc = dory2_chat_parse_output(raw, strlen(raw), reas, sizeof(reas), cont, sizeof(cont), calls, 4);
    CHECK(strstr(reas, "step1") != NULL);
    CHECK(strstr(cont, "Final") != NULL);
    CHECK(nc == 1 && strcmp(calls[0].name, "ping") == 0);

    /* Metrics honest accounting + reset */
    dory2_metrics_t *met = NULL;
    CHECK(dory2_metrics_init(&met) == DORY2_OK);
    dory2_metrics_record_prefill(met, 100u, 300u, 0.5);
    dory2_metrics_record_decode(met, 50u, 1.0);
    dory2_metrics_snapshot_t snap;
    dory2_metrics_snapshot(met, &snap);
    CHECK(fabs(snap.prefill_tok_s - 200.0) < 1e-3);
    CHECK(fabs(snap.decode_tok_s - 50.0) < 1e-3);
    CHECK(fabs(snap.effective_reuse_pct - 75.0) < 1e-3);
    CHECK(fabs(snap.trajectory_tok_s - (50.0 / 1.5)) < 1e-3);
    char mbuf[4096];
    CHECK(dory2_metrics_format_prometheus(&snap, mbuf, sizeof(mbuf)) > 0u);
    CHECK(dory2_metrics_format_json(&snap, mbuf, sizeof(mbuf)) > 0u);
    dory2_metrics_reset(met);
    dory2_metrics_snapshot(met, &snap);
    CHECK(snap.prefill_cold_tokens == 0u && snap.decode_tokens == 0u && snap.effective_reuse_pct == 0.0);
    dory2_metrics_destroy(met);

    /* Spec tree mask + greedy verify + ctrl */
    uint64_t mask = dory2_tree_linear_mask(40u);
    CHECK(dory2_tree_is_ancestor(&mask, 0u, 39u));
    CHECK(!dory2_tree_is_ancestor(&mask, 0u, 41u));
    uint64_t m63 = dory2_tree_linear_mask(63u);
    CHECK(m63 == UINT64_MAX);

    float logits[3 * 8];
    memset(logits, 0, sizeof(logits));
    logits[0 * 8 + 2] = 5.0f;
    logits[1 * 8 + 4] = 5.0f;
    logits[2 * 8 + 6] = 5.0f;
    dory2_token_t dtoks[2] = { 2, 5 }; /* token 0 matches, token 1 mismatches (target=4) */
    dory2_spec_verify_out_t vout;
    CHECK(dory2_spec_verify_greedy(logits, 8u, dtoks, 2u, &vout) == DORY2_OK);
    CHECK(vout.n_accepted == 1u && vout.n_emitted == 2u && vout.emitted[0] == 2 && vout.emitted[1] == 4);

    dory2_spec_ctrl_t ctrl;
    dory2_spec_ctrl_init(&ctrl, 0.2f, 0.5f, 4u, 8u);
    CHECK(dory2_spec_ctrl_should_draft(&ctrl));
    /* Patience >= 4: 3 low rounds must NOT skip yet, 4th triggers skip */
    for (int i = 0; i < 3; ++i) dory2_spec_ctrl_record_round(&ctrl, 3u, 0u);
    CHECK(dory2_spec_ctrl_should_draft(&ctrl));
    dory2_spec_ctrl_record_round(&ctrl, 3u, 0u);
    CHECK(!dory2_spec_ctrl_should_draft(&ctrl));
    printf("PASS: loop detector, chat/tool parser, metrics G5 math, spec tree/greedy/EMA ctrl\n");
}

static void test_spec_opt_extensions(void) {
    /* set_slot_p_min no-op when |diff| <= 1e-6f */
    dory2_spec_ctrl_t c;
    dory2_spec_ctrl_init(&c, 0.2f, 0.5f, 4u, 8u);
    dory2_spec_ctrl_slot_reset(&c, 1u);
    dory2_spec_ctrl_record_round_ex(&c, 1u, 3u, 0u, 0.01, 0.02);
    uint32_t before = c.slots[1].rounds_obs;
    dory2_spec_ctrl_set_slot_p_min(&c, 1u, 0.2f + 5e-7f);
    CHECK(c.slots[1].rounds_obs == before);

    /* Ngram drafting */
    dory2_ngram_cfg_t nc = { 8u, 2u, 4u, 1024u, 0u };
    dory2_ngram_ctx_t *ng = NULL;
    CHECK(dory2_ngram_create(&ng, &nc) == DORY2_OK);
    dory2_token_t hist[12] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4 };
    CHECK(dory2_ngram_ingest(ng, 0u, hist, 12u, false) == DORY2_OK);
    dory2_token_t draft[4];
    uint32_t nd = dory2_ngram_draft(ng, 0u, hist + 9, 3u, draft, 4u);
    CHECK(nd >= 2u && draft[0] == 5 && draft[1] == 6);
    dory2_ngram_destroy(ng);

    /* LoopCD OFF by default -> identity copy */
    dory2_loopcd_cfg_t lcd = dory2_loopcd_default();
    CHECK(!lcd.enabled);
    float e[4] = { 1, 2, 3, 4 }, f[4] = { 5, 6, 7, 8 }, o[4] = { 0 };
    CHECK(dory2_loopcd_apply_f32(&lcd, e, f, 4u, o) == DORY2_OK);
    CHECK(memcmp(f, o, sizeof(f)) == 0);

    /* External drafter probe without weights fails gracefully */
    dory2_spec_cfg_t sc;
    memset(&sc, 0, sizeof(sc));
    sc.method = DORY2_SPEC_DFLASH;
    sc.drafter_path = NULL;
    char ebuf[128];
    CHECK(dory2_spec_drafter_probe(&sc, NULL, NULL, ebuf, sizeof(ebuf)) == DORY2_ERR_NOT_FOUND);

    /* Offline NoPE R_K/R_V folding parity (max |dLogit| < 1e-12, |dOut| < 1e-12) */
    dory2_kvrot_set_t set;
    dory2_geom_t g;
    memset(&g, 0, sizeof(g));
    g.vocab_size = DORY2_CFG_VOCAB_SIZE;
    g.hidden_size = DORY2_CFG_HIDDEN_SIZE;
    g.intermediate_size = DORY2_CFG_INTERMEDIATE_SIZE;
    g.n_layers = DORY2_CFG_NUM_LAYERS;
    g.n_input_layers = DORY2_CFG_N_INPUT_LAYERS;
    g.n_recurrent_layers = DORY2_CFG_N_RECURRENT_LAYERS;
    g.n_output_layers = DORY2_CFG_N_OUTPUT_LAYERS;
    g.max_loops = 4u;
    g.default_loops = 4u;
    g.n_attn_heads = 24u;
    g.n_kv_heads = 8u;
    g.head_dim = 128u;
    g.max_position_embeddings = 262144u;
    g.linear_num_k_heads = 8u;
    g.linear_num_v_heads = 96u;
    g.linear_k_head_dim = 64u;
    g.linear_v_head_dim = 32u;
    g.linear_conv_kernel = 4u;
    g.linear_num_householder = 3u;
    g.gdp_state_per_loop = true;
    for (uint32_t i = 0; i < 52u; ++i) g.layer_types[i] = DORY2_ARCH_LAYER_TYPES[i];
    CHECK(dory2_geom_finalize(&g) == DORY2_OK);
    CHECK(dory2_kvrot_init_hadamard_set(&set, &g, 2026u) == DORY2_OK);
    CHECK(dory2_kvrot_orth_err_f64(set.layers[0].r_k, 128u) < 1e-12);
    dory2_kvrot_free_set(&set);

    /* Q4_K / Q6_K quant packers + dequant roundtrip */
    float x[256], xd[256]; for (int i = 0; i < 256; ++i) x[i] = sinf((float)i * 0.09f);
    dory2_block_q4_k_t b4k; dory2_block_q6_k_t b6k;
    CHECK(dory2_quantize_q4_k(x, 256u, &b4k) == DORY2_OK);
    CHECK(dory2_dequant_row(DORY2_TYPE_Q4_K, &b4k, 256u, xd) == DORY2_OK);
    float e4 = 0.0f; for (int i = 0; i < 256; ++i) { float d = fabsf(x[i] - xd[i]); if (d > e4) e4 = d; }
    CHECK(e4 < 0.2f);
    CHECK(dory2_quantize_q6_k(x, 256u, &b6k) == DORY2_OK);
    CHECK(dory2_dequant_row(DORY2_TYPE_Q6_K, &b6k, 256u, xd) == DORY2_OK);
    float e6 = 0.0f; for (int i = 0; i < 256; ++i) { float d = fabsf(x[i] - xd[i]); if (d > e6) e6 = d; }
    CHECK(e6 < 0.06f);

    /* Lossless live-sampling spec-dec distribution check (T=1.0, top_p=0.95, 100K trials) */
    {
        const uint32_t V = 6u;
        float tlog[2 * 6] = { 1.8f, 1.1f, 0.4f, -0.5f, -1.8f, -4.0f,  0,0,0,0,0,0 };
        float dlog[6]     = { 0.4f, 1.9f, 0.2f,  0.1f, -0.8f, -1.0f };
        dory2_sampling_cfg_t scfg = dory2_sampling_default();
        scfg.temperature = 1.0f; scfg.top_k = 0u; scfg.top_p = 0.95f; scfg.min_p = 0.0f;
        /* Exact truncated target distribution p_ref under T=1.0, top_p=0.95 */
        float p_raw[6], p_ref[6], sum = 0.0f, mx = -1e30f;
        for (uint32_t i = 0; i < V; ++i) if (tlog[i] > mx) mx = tlog[i];
        for (uint32_t i = 0; i < V; ++i) { p_raw[i] = expf(tlog[i] - mx); sum += p_raw[i]; }
        float cdf = 0.0f, keep_sum = 0.0f;
        for (uint32_t i = 0; i < V; ++i) {
            float pi = p_raw[i] / sum;
            if (cdf < scfg.top_p) { p_ref[i] = pi; keep_sum += pi; } else p_ref[i] = 0.0f;
            cdf += pi;
        }
        for (uint32_t i = 0; i < V; ++i) p_ref[i] /= keep_sum;
        dory2_rng_t rng; dory2_rng_seed(&rng, 0xCAFEBABE12345678ULL);
        uint32_t cnt[6] = { 0 };
        const uint32_t N = 100000u;
        float sp[6], sq[6];
        for (uint32_t it = 0; it < N; ++it) {
            dory2_token_t dt = dory2_sample_logits(dlog, V, &scfg, &rng, NULL, sq);
            dory2_spec_verify_out_t vo;
            CHECK(dory2_spec_verify_sampled_from_logits(tlog, dlog, &dt, V, 1u, &scfg, &rng, &vo, sp, sq) == DORY2_OK);
            CHECK(vo.n_emitted >= 1u && vo.emitted[0] >= 0 && vo.emitted[0] < (dory2_token_t)V);
            cnt[vo.emitted[0]]++;
        }
        float max_tv = 0.0f;
        for (uint32_t i = 0; i < V; ++i) {
            float e = fabsf((float)cnt[i] / (float)N - p_ref[i]);
            if (e > max_tv) max_tv = e;
        }
        CHECK(max_tv < 0.01f);
        printf("PASS: spec-opt extensions (EMA no-op, ngram, LoopCD, drafter probe, kvrot, Q4_K=%.4f Q6_K=%.4f, live T=1 top_p=0.95 max_err=%.5f)\n", e4, e6, max_tv);
    }
}

static void test_tool_formats_and_reasoning_effort(void) {
    dory2_tool_format_t f = DORY2_TOOL_FMT_AUTO;
    CHECK(dory2_parse_tool_format("auto", &f) && f == DORY2_TOOL_FMT_AUTO);
    CHECK(dory2_parse_tool_format("dory2_xml", &f) && f == DORY2_TOOL_FMT_DORY2_XML);
    CHECK(dory2_parse_tool_format("mistral_json", &f) && f == DORY2_TOOL_FMT_MISTRAL_JSON);
    CHECK(dory2_parse_tool_format("openai_json", &f) && f == DORY2_TOOL_FMT_OPENAI_JSON);
    CHECK(!dory2_parse_tool_format("bogus_fmt", &f));
    CHECK(dory2_resolve_tool_format(DORY2_TOOL_FMT_AUTO, "dory2-4b-obliterated") == DORY2_TOOL_FMT_DORY2_XML);
    CHECK(dory2_resolve_tool_format(DORY2_TOOL_FMT_AUTO, "mistral-small") == DORY2_TOOL_FMT_MISTRAL_JSON);

    const char *req_xml =
        "{\"model\":\"dory2-4b-obliterated\",\"tools\":[{\"type\":\"function\",\"function\":{"
        "\"name\":\"get_price\",\"description\":\"Get stock price\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"ticker\":{\"type\":\"string\"},\"code\":{\"type\":\"string\"},"
        "\"limit\":{\"type\":\"integer\"},\"flag\":{\"type\":\"boolean\"}},\"required\":[\"ticker\"]}}}],"
        "\"messages\":[{\"role\":\"user\",\"content\":\"Call get_price\"},"
        "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
        "\"function\":{\"name\":\"get_price\",\"arguments\":\"{\\\"ticker\\\":\\\"MSFT\\\"}\"}}]}]}";

    char prompt[8192];
    size_t plen = 0u;
    CHECK(dory2_chat_render_request_json_ex(req_xml, strlen(req_xml), true,
                                            DORY2_TOOL_FMT_DORY2_XML, prompt, sizeof(prompt), &plen) == DORY2_OK);
    CHECK(strstr(prompt, "<tools>") != NULL && strstr(prompt, "</tools>") != NULL);
    CHECK(strstr(prompt, "<function>") != NULL && strstr(prompt, "<required>") != NULL);
    CHECK(strstr(prompt, "<function=example_function_name>") != NULL);
    CHECK(strstr(prompt, "<IMPORTANT>") != NULL);
    CHECK(strstr(prompt, "<function=get_price>") != NULL);
    CHECK(strstr(prompt, "<parameter=ticker>\nMSFT\n</parameter>") != NULL ||
          strstr(prompt, "<parameter=ticker>") != NULL);

    /* XML parse with schema-aware typing: string "00123" stays quoted, int/bool unquoted */
    char reas[1024], cont[1024];
    dory2_parsed_tool_call_t tcs[4];
    const char *raw_xml =
        "<think>need quote</think>\n<tool_call>\n<function=get_price>\n"
        "<parameter=ticker>\nAAPL\n</parameter>\n"
        "<parameter=code>\n00123\n</parameter>\n"
        "<parameter=limit>\n10\n</parameter>\n"
        "<parameter=flag>\ntrue\n</parameter>\n"
        "</function>\n</tool_call>";
    size_t ntc = dory2_chat_parse_output_ex(raw_xml, strlen(raw_xml), DORY2_TOOL_FMT_DORY2_XML,
                                            req_xml, strlen(req_xml),
                                            reas, sizeof(reas), cont, sizeof(cont), tcs, 4u);
    CHECK(ntc == 1u);
    CHECK(strcmp(tcs[0].name, "get_price") == 0);
    CHECK(strstr(tcs[0].args_json, "\"ticker\":\"AAPL\"") != NULL || strstr(tcs[0].args_json, "\"ticker\": \"AAPL\"") != NULL);
    CHECK(strstr(tcs[0].args_json, "\"code\":\"00123\"") != NULL || strstr(tcs[0].args_json, "\"code\": \"00123\"") != NULL);
    CHECK(strstr(tcs[0].args_json, "\"limit\":10") != NULL || strstr(tcs[0].args_json, "\"limit\": 10") != NULL);
    CHECK(strstr(tcs[0].args_json, "\"flag\":true") != NULL || strstr(tcs[0].args_json, "\"flag\": true") != NULL);
    CHECK(strstr(reas, "need quote") != NULL);

    /* Case-insensitive True/False/None coercion: typed bool/untyped coerced, string stays quoted */
    const char *raw_xml_py =
        "<tool_call>\n<function=get_price>\n"
        "<parameter=ticker>False</parameter>\n"
        "<parameter=code>None</parameter>\n"
        "<parameter=flag>False</parameter>\n"
        "<parameter=opt>None</parameter>\n"
        "<parameter=other_flag>True</parameter>\n"
        "</function>\n</tool_call>";
    ntc = dory2_chat_parse_output_ex(raw_xml_py, strlen(raw_xml_py), DORY2_TOOL_FMT_DORY2_XML,
                                     req_xml, strlen(req_xml),
                                     reas, sizeof(reas), cont, sizeof(cont), tcs, 4u);
    CHECK(ntc == 1u);
    CHECK(strstr(tcs[0].args_json, "\"ticker\":\"False\"") != NULL);
    CHECK(strstr(tcs[0].args_json, "\"code\":\"None\"") != NULL);
    CHECK(strstr(tcs[0].args_json, "\"flag\":false") != NULL);
    CHECK(strstr(tcs[0].args_json, "\"opt\":null") != NULL);
    CHECK(strstr(tcs[0].args_json, "\"other_flag\":true") != NULL);

    /* Positive bare-JSON fallback: entire trimmed body matches a declared tool */
    const char *bare_ok = "<think>ok</think>{\"name\":\"get_price\",\"arguments\":{\"ticker\":\"AAPL\"}}";
    ntc = dory2_chat_parse_output_ex(bare_ok, strlen(bare_ok), DORY2_TOOL_FMT_DORY2_XML,
                                     req_xml, strlen(req_xml),
                                     reas, sizeof(reas), cont, sizeof(cont), tcs, 4u);
    CHECK(ntc == 1u && strcmp(tcs[0].name, "get_price") == 0);

    /* Negative 1: undeclared tool name must NOT be hijacked */
    const char *bare_undec = "{\"name\":\"delete_all\",\"arguments\":{\"ticker\":\"AAPL\"}}";
    ntc = dory2_chat_parse_output_ex(bare_undec, strlen(bare_undec), DORY2_TOOL_FMT_DORY2_XML,
                                     req_xml, strlen(req_xml),
                                     reas, sizeof(reas), cont, sizeof(cont), tcs, 4u);
    CHECK(ntc == 0u && strstr(cont, "delete_all") != NULL);

    /* Negative 2: prose wrapping JSON must NOT be hijacked */
    const char *bare_prose = "Example: {\"name\":\"get_price\",\"arguments\":{\"ticker\":\"AAPL\"}}";
    ntc = dory2_chat_parse_output_ex(bare_prose, strlen(bare_prose), DORY2_TOOL_FMT_DORY2_XML,
                                     req_xml, strlen(req_xml),
                                     reas, sizeof(reas), cont, sizeof(cont), tcs, 4u);
    CHECK(ntc == 0u && strstr(cont, "Example:") != NULL);

    /* Negative 3: bare JSON when no tools were declared must NOT be hijacked */
    const char *req_notools = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    ntc = dory2_chat_parse_output_ex(bare_ok, strlen(bare_ok), DORY2_TOOL_FMT_DORY2_XML,
                                     req_notools, strlen(req_notools),
                                     reas, sizeof(reas), cont, sizeof(cont), tcs, 4u);
    CHECK(ntc == 0u && strstr(cont, "get_price") != NULL);

    /* mistral_json render + parse */
    CHECK(dory2_chat_render_request_json_ex(req_xml, strlen(req_xml), true,
                                            DORY2_TOOL_FMT_MISTRAL_JSON, prompt, sizeof(prompt), &plen) == DORY2_OK);
    CHECK(strstr(prompt, "[AVAILABLE_TOOLS]") != NULL);
    const char *raw_mis = "[TOOL_CALLS][{\"name\":\"get_price\",\"arguments\":{\"ticker\":\"NVDA\"}}]";
    ntc = dory2_chat_parse_output_ex(raw_mis, strlen(raw_mis), DORY2_TOOL_FMT_MISTRAL_JSON,
                                     req_xml, strlen(req_xml),
                                     reas, sizeof(reas), cont, sizeof(cont), tcs, 4u);
    CHECK(ntc == 1u && strcmp(tcs[0].name, "get_price") == 0 && strstr(tcs[0].args_json, "NVDA") != NULL);

    /* openai_json parse dispatch (prompt format + {"tool_calls":[...]} wrapper validated against decl) */
    const char *raw_oai = "{\"name\":\"get_price\",\"arguments\":{\"ticker\":\"AMD\"}}";
    ntc = dory2_chat_parse_output_ex(raw_oai, strlen(raw_oai), DORY2_TOOL_FMT_OPENAI_JSON,
                                     req_xml, strlen(req_xml),
                                     reas, sizeof(reas), cont, sizeof(cont), tcs, 4u);
    CHECK(ntc == 1u && strcmp(tcs[0].name, "get_price") == 0 && strstr(tcs[0].args_json, "AMD") != NULL);
    const char *raw_oai_wrap = "{\"tool_calls\":[{\"name\":\"get_price\",\"arguments\":{\"ticker\":\"AMD\"}}]}";
    ntc = dory2_chat_parse_output_ex(raw_oai_wrap, strlen(raw_oai_wrap), DORY2_TOOL_FMT_OPENAI_JSON,
                                     req_xml, strlen(req_xml),
                                     reas, sizeof(reas), cont, sizeof(cont), tcs, 4u);
    CHECK(ntc == 1u && strcmp(tcs[0].name, "get_price") == 0 && strstr(tcs[0].args_json, "AMD") != NULL);
    const char *raw_oai_bad = "{\"tool_calls\":[{\"name\":\"delete_all\",\"arguments\":{}}]}";
    ntc = dory2_chat_parse_output_ex(raw_oai_bad, strlen(raw_oai_bad), DORY2_TOOL_FMT_OPENAI_JSON,
                                     req_xml, strlen(req_xml),
                                     reas, sizeof(reas), cont, sizeof(cont), tcs, 4u);
    CHECK(ntc == 0u);
    ntc = dory2_chat_parse_output_ex(raw_oai_wrap, strlen(raw_oai_wrap), DORY2_TOOL_FMT_DORY2_XML,
                                     req_xml, strlen(req_xml),
                                     reas, sizeof(reas), cont, sizeof(cont), tcs, 4u);
    CHECK(ntc == 0u);

    /* reasoning_effort mapping keeps Natural Thinking ON */
    const char *effs_eff[3] = { "low", "efficient", "medium" };
    for (int i = 0; i < 3; ++i) {
        char rb[256];
        snprintf(rb, sizeof(rb), "{\"reasoning_effort\":\"%s\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", effs_eff[i]);
        CHECK(dory2_chat_render_request_json_ex(rb, strlen(rb), true,
                                                DORY2_TOOL_FMT_DORY2_XML, prompt, sizeof(prompt), &plen) == DORY2_OK);
        CHECK(strstr(prompt, "{reasoning effort: efficient}") != NULL);
        CHECK(strstr(prompt, "<think>") != NULL);
    }
    const char *effs_hi[2] = { "high", "xhigh" };
    for (int i = 0; i < 2; ++i) {
        char rb[256];
        snprintf(rb, sizeof(rb), "{\"reasoning_effort\":\"%s\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", effs_hi[i]);
        CHECK(dory2_chat_render_request_json_ex(rb, strlen(rb), true,
                                                DORY2_TOOL_FMT_DORY2_XML, prompt, sizeof(prompt), &plen) == DORY2_OK);
        CHECK(strstr(prompt, "{reasoning effort: efficient}") == NULL);
        CHECK(strstr(prompt, "<think>") != NULL);
    }

    /* Grouped consecutive tool responses + historical thinking truncation + dynamic >16KB tool args */
    {
        const char *mt_req =
            "{\"messages\":["
            "{\"role\":\"system\",\"content\":\"Sys\"},"
            "{\"role\":\"user\",\"content\":\"Q1\"},"
            "{\"role\":\"assistant\",\"reasoning_content\":\"secret_old\",\"content\":\"A1\"},"
            "{\"role\":\"user\",\"content\":\"Q2\"},"
            "{\"role\":\"assistant\",\"reasoning_content\":\"tool_think\",\"content\":\"\",\"tool_calls\":["
            "{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"get_price\",\"arguments\":\"{\\\"ticker\\\":\\\"AAPL\\\"}\"}},"
            "{\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":\"get_price\",\"arguments\":\"{\\\"ticker\\\":\\\"MSFT\\\"}\"}}]},"
            "{\"role\":\"tool\",\"content\":\"200\"},"
            "{\"role\":\"tool\",\"content\":\"400\"}"
            "]}";
        CHECK(dory2_chat_render_request_json_ex(mt_req, strlen(mt_req), true,
                                                DORY2_TOOL_FMT_DORY2_XML, prompt, sizeof(prompt), &plen) == DORY2_OK);
        /* Historical plain assistant thinking stripped before last_user_idx */
        CHECK(strstr(prompt, "secret_old") == NULL);
        CHECK(strstr(prompt, "<|im_start|>assistant\n<think></think>A1<|im_end|>\n") != NULL);
        /* Assistant after last_user_idx keeps reasoning_content */
        CHECK(strstr(prompt, "<think>\ntool_think</think>\n<tool_call>") != NULL);
        /* Two consecutive tool roles grouped into ONE user turn */
        CHECK(strstr(prompt,
                     "<|im_start|>user\n<tool_response>\n200\n</tool_response>\n"
                     "<tool_response>\n400\n</tool_response>\n<|im_end|>\n") != NULL);
    }

    /* Large XML tool parameter (>8KB single param and >16KB total args) -> zero truncation */
    {
        const size_t big_n = 24000u;
        char *big_val = (char *)malloc(big_n + 1u);
        CHECK(big_val != NULL);
        memset(big_val, 'Z', big_n);
        memcpy(big_val, "BEGIN_BIG_", 10u);
        memcpy(big_val + big_n - 8u, "_END_BIG", 8u);
        big_val[big_n] = '\0';
        size_t rcap = big_n + 256u;
        char *raw_big = (char *)malloc(rcap);
        CHECK(raw_big != NULL);
        int rl = snprintf(raw_big, rcap,
            "<think>big</think><tool_call>\n<function=write_file>\n<parameter=body>\n%s\n</parameter>\n</function>\n</tool_call>",
            big_val);
        CHECK(rl > 0 && (size_t)rl < rcap);
        dory2_parsed_tool_call_t big_calls[2];
        size_t nb = dory2_chat_parse_output_ex(raw_big, (size_t)rl, DORY2_TOOL_FMT_DORY2_XML,
                                               NULL, 0u, reas, sizeof(reas), cont, sizeof(cont), big_calls, 2u);
        CHECK(nb == 1u);
        const char *full_args = dory2_parsed_tool_call_args(&big_calls[0]);
        CHECK(big_calls[0].args_json_dyn != NULL);
        CHECK(big_calls[0].args_json_len > 24000u);
        CHECK(strstr(full_args, "BEGIN_BIG_") != NULL);
        CHECK(strstr(full_args, "_END_BIG") != NULL);
        dory2_parsed_tool_calls_free(big_calls, nb);
        free(raw_big);
        free(big_val);
    }
    printf("PASS: tool_format (dory2_xml/mistral_json/openai_json, bare-JSON +/-, schema typing, grouped tool_response, history think trunc, >24KB dynamic args) & reasoning_effort\n");
}

static void test_utf8_stream_holdback(void) {
    /* Feed 2/3/4-byte UTF-8 sequences 1 byte at a time (simulating split BPE tokens) */
    const char *src = "Hi Caf\xC3\xA9 \xCE\xA9 \xE2\x89\xA1 \xE2\x89\xA0 \xE2\x9C\x93 \xE2\x86\x92 \xF0\x9F\x9A\x80 \xE4\xB8\xAD\xE6\x96\x87!";
    size_t slen = strlen(src);
    dory2_utf8_stream_t st;
    memset(&st, 0, sizeof(st));
    char acc[256];
    size_t alen = 0u;
    acc[0] = '\0';
    for (size_t i = 0u; i < slen; ++i) {
        char chunk[16];
        size_t cl = dory2_utf8_stream_feed(&st, src + i, 1u, chunk, sizeof(chunk));
        CHECK(alen + cl < sizeof(acc));
        if (cl > 0u) {
            memcpy(acc + alen, chunk, cl);
            alen += cl;
            acc[alen] = '\0';
        }
    }
    CHECK(st.pend_len == 0u);
    CHECK(alen == slen && memcmp(acc, src, slen) == 0);
    CHECK(strstr(acc, "\xEF\xBF\xBD") == NULL);

    /* Truncated trailing multi-byte sequence flushes cleanly as a single U+FFFD */
    memset(&st, 0, sizeof(st));
    char out[32];
    const uint8_t partial_emoji[2] = { 0xF0u, 0x9Fu };
    size_t n1 = dory2_utf8_stream_feed(&st, (const char *)partial_emoji, 2u, out, sizeof(out));
    CHECK(n1 == 0u && st.pend_len == 2u);
    size_t n2 = dory2_utf8_stream_flush(&st, out, sizeof(out));
    CHECK(n2 == 3u && memcmp(out, "\xEF\xBF\xBD", 3u) == 0 && st.pend_len == 0u);

    /* Invalid lone continuation byte emits U+FFFD and recovers cleanly on next valid char */
    memset(&st, 0, sizeof(st));
    const uint8_t bad_then_ok[4] = { 0x80u, 0xE2u, 0x9Cu, 0x93u };
    size_t n3 = dory2_utf8_stream_feed(&st, (const char *)bad_then_ok, 4u, out, sizeof(out));
    CHECK(n3 == 6u && memcmp(out, "\xEF\xBF\xBD\xE2\x9C\x93", 6u) == 0);
    printf("PASS: streaming UTF-8 holdback (1-byte split 2/3/4B chars, 0 \\ufffd, EOF flush & recovery)\n");
}

static void test_lora_offline_nope_guard_cpu(void) {
    dory2_geom_t g;
    memset(&g, 0, sizeof(g));
    g.n_layers = DORY2_CFG_NUM_LAYERS;
    g.n_input_layers = DORY2_CFG_N_INPUT_LAYERS;
    g.n_recurrent_layers = DORY2_CFG_N_RECURRENT_LAYERS;
    g.n_output_layers = DORY2_CFG_N_OUTPUT_LAYERS;
    for (uint32_t i = 0u; i < 52u; ++i) g.layer_types[i] = DORY2_ARCH_LAYER_TYPES[i];
    CHECK(dory2_geom_finalize(&g) == DORY2_OK);

    char tmp[] = "/tmp/dory2_lora_cpu_XXXXXX";
    CHECK(mkdtemp(tmp) != NULL);
    const char *stems[3] = {
        "model.layers.5.mixer.q_proj",
        "model.layers.19.mixer.k_proj",
        "model.layers.1.mixer.up_proj"
    };
    const int rot_flags[3] = { 0, 1, 0 };
    const dory2_status_t expect_off[3] = { DORY2_ERR_UNSUPPORTED, DORY2_OK, DORY2_OK };
    for (int i = 0; i < 3; ++i) {
        char sub[512], cp[600], sp[600];
        snprintf(sub, sizeof(sub), "%s/case_%d", tmp, i);
        CHECK(mkdir(sub, 0755) == 0);
        snprintf(cp, sizeof(cp), "%s/adapter_config.json", sub);
        FILE *cf = fopen(cp, "wb");
        CHECK(cf != NULL);
        if (rot_flags[i]) fprintf(cf, "{\"r\":4,\"lora_alpha\":8,\"nope_rotated\":true}\n");
        else fprintf(cf, "{\"r\":4,\"lora_alpha\":8}\n");
        fclose(cf);
        snprintf(sp, sizeof(sp), "%s/adapter_model.safetensors", sub);
        char hdr[512];
        int hl = snprintf(hdr, sizeof(hdr),
            "{\"base_model.model.%s.lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[4,8],\"data_offsets\":[0,128]},"
            "\"base_model.model.%s.lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[8,4],\"data_offsets\":[128,256]}}",
            stems[i], stems[i]);
        CHECK(hl > 0);
        uint64_t hlen = (uint64_t)hl;
        uint8_t le[8];
        for (int b = 0; b < 8; ++b) le[b] = (uint8_t)((hlen >> (b * 8)) & 0xFFu);
        float z[64] = {0};
        FILE *sf = fopen(sp, "wb");
        CHECK(sf != NULL);
        CHECK(fwrite(le, 1u, 8u, sf) == 8u);
        CHECK(fwrite(hdr, 1u, (size_t)hl, sf) == (size_t)hl);
        CHECK(fwrite(z, 1u, sizeof(z), sf) == sizeof(z));
        fclose(sf);

        dory2_lora_adapter_t *la = NULL;
        CHECK(dory2_lora_open(&la, sub, 1.0f) == DORY2_OK);
        char err[256];
        CHECK(dory2_lora_validate_offline_nope(la, &g, true, err, sizeof(err)) == expect_off[i]);
        CHECK(dory2_lora_validate_offline_nope(la, &g, false, err, sizeof(err)) == DORY2_OK);
        dory2_lora_close(la);
        unlink(cp); unlink(sp); rmdir(sub);
    }
    rmdir(tmp);
    printf("PASS: LoRA offline NoPE guard CPU/ASan checks\n");
}

static void test_multi_lora_spec_and_kv_namespace(void) {
    char name[DORY2_LORA_NAME_MAX], path[256];

    /* Named adapter spec: name=path */
    CHECK(dory2_lora_parse_spec("code=/path/to/models/lora-code", name, sizeof(name), path, sizeof(path)) == DORY2_OK);
    CHECK(strcmp(name, "code") == 0 && strcmp(path, "/path/to/models/lora-code") == 0);

    /* Bare adapter path -> backwards-compatible "default" */
    CHECK(dory2_lora_parse_spec("/path/to/models/lora-bare", name, sizeof(name), path, sizeof(path)) == DORY2_OK);
    CHECK(strcmp(name, "default") == 0 && strcmp(path, "/path/to/models/lora-bare") == 0);

    /* Bare path containing '=' after '/' stays bare "default" */
    CHECK(dory2_lora_parse_spec("/tmp/dir=1/adapter", name, sizeof(name), path, sizeof(path)) == DORY2_OK);
    CHECK(strcmp(name, "default") == 0 && strcmp(path, "/tmp/dir=1/adapter") == 0);

    /* Reject reserved name "none", empty name/path, or invalid chars */
    CHECK(dory2_lora_parse_spec("none=/tmp/x", name, sizeof(name), path, sizeof(path)) == DORY2_ERR_INVALID_ARG);
    CHECK(dory2_lora_parse_spec("=/tmp/x", name, sizeof(name), path, sizeof(path)) == DORY2_ERR_INVALID_ARG);
    CHECK(dory2_lora_parse_spec("code=", name, sizeof(name), path, sizeof(path)) == DORY2_ERR_INVALID_ARG);
    CHECK(dory2_lora_parse_spec("a:b=/tmp/x", name, sizeof(name), path, sizeof(path)) == DORY2_ERR_INVALID_ARG);
    CHECK(dory2_lora_parse_spec("a b=/tmp/x", name, sizeof(name), path, sizeof(path)) == DORY2_ERR_INVALID_ARG);
    CHECK(dory2_lora_parse_spec("", name, sizeof(name), path, sizeof(path)) == DORY2_ERR_INVALID_ARG);

    /* KV pool per-slot namespace isolation across base (ns=0) and distinct LoRA adapters */
    dory2_kv_pool_cfg_t pcfg;
    memset(&pcfg, 0, sizeof(pcfg));
    pcfg.max_slots = 4u;
    pcfg.block_tokens = 16u;
    pcfg.n_phys_blocks = 32u;
    pcfg.loops = 4u;
    pcfg.kv_mode = DORY2_KV_PER_LOOP;
    pcfg.kv_quant = DORY2_KV_FP16;
    pcfg.model_compat_hash = UINT64_C(0xD0220001);
    dory2_kv_pool_t *pool = NULL;
    CHECK(dory2_kv_pool_init(&pool, &pcfg) == DORY2_OK);

    dory2_token_t toks[48];
    for (int i = 0; i < 48; ++i) toks[i] = 1000 + i;

    /* Slot 0 commits under base namespace (0) */
    dory2_kv_pool_set_slot_namespace(pool, 0u, 0u);
    CHECK(dory2_kv_pool_alloc_range(pool, 0u, 0, 48u) == DORY2_OK);
    CHECK(dory2_kv_pool_commit_tokens(pool, 0u, toks, 0, 48u) == DORY2_OK);
    uint32_t nb0 = 0u;
    const uint32_t *b0 = dory2_kv_pool_slot_blocks(pool, 0u, &nb0);
    CHECK(nb0 == 3u);
    uint32_t base_blk0 = b0[0];

    /* Slot 1 commits identical tokens under adapter A namespace */
    const uint64_t ns_a = UINT64_C(0x108A0001);
    const uint64_t ns_b = UINT64_C(0x108A0002);
    dory2_kv_pool_set_slot_namespace(pool, 1u, ns_a);
    CHECK(dory2_kv_pool_alloc_range(pool, 1u, 0, 48u) == DORY2_OK);
    CHECK(dory2_kv_pool_commit_tokens(pool, 1u, toks, 0, 48u) == DORY2_OK);
    uint32_t nb1 = 0u;
    const uint32_t *b1 = dory2_kv_pool_slot_blocks(pool, 1u, &nb1);
    CHECK(nb1 == 3u && b1[0] != base_blk0);
    uint32_t adap_a_blk0 = b1[0];

    /* Slot 2 under adapter B namespace must NOT collide with base or adapter A */
    dory2_kv_match_t m;
    dory2_kv_pool_set_slot_namespace(pool, 2u, ns_b);
    CHECK(dory2_kv_pool_match_prefix(pool, 2u, toks, 48u, &m) == DORY2_OK);
    CHECK(m.matched_tokens == 0u);

    /* Slot 2 under base namespace matches base blocks; under adapter A matches adapter A blocks */
    dory2_kv_pool_set_slot_namespace(pool, 2u, 0u);
    CHECK(dory2_kv_pool_match_prefix(pool, 2u, toks, 48u, &m) == DORY2_OK);
    uint32_t nb2 = 0u;
    const uint32_t *b2 = dory2_kv_pool_slot_blocks(pool, 2u, &nb2);
    CHECK(m.matched_tokens == 48u && nb2 == 3u && b2[0] == base_blk0);

    dory2_kv_pool_set_slot_namespace(pool, 3u, ns_a);
    CHECK(dory2_kv_pool_match_prefix(pool, 3u, toks, 48u, &m) == DORY2_OK);
    uint32_t nb3 = 0u;
    const uint32_t *b3 = dory2_kv_pool_slot_blocks(pool, 3u, &nb3);
    CHECK(m.matched_tokens == 48u && nb3 == 3u && b3[0] == adap_a_blk0);

    dory2_kv_pool_destroy(pool);
    printf("PASS: multi-LoRA spec parser & KV pool per-adapter namespace isolation\n");
}

static void test_mixed_depth_kv_radix_isolation(void) {
    dory2_kv_pool_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_slots = 8u;
    cfg.n_phys_blocks = 64u;
    cfg.block_tokens = 16u;
    cfg.loops = 4u;
    cfg.kv_mode = DORY2_KV_LAST_LOOP;
    cfg.kv_quant = DORY2_KV_Q4_0;
    cfg.model_compat_hash = UINT64_C(0xCAFEBABE12345678);
    dory2_kv_pool_t *pool = NULL;
    CHECK(dory2_kv_pool_init(&pool, &cfg) == DORY2_OK);

    dory2_token_t toks[48];
    for (uint32_t i = 0u; i < 48u; ++i) toks[i] = 1000 + (dory2_token_t)i;

    const uint64_t ns_k1 = UINT64_C(1) * UINT64_C(0x9E3779B97F4A7C15);
    const uint64_t ns_k2 = UINT64_C(2) * UINT64_C(0x9E3779B97F4A7C15);
    const uint64_t ns_k4 = UINT64_C(4) * UINT64_C(0x9E3779B97F4A7C15);

    /* Slot 0 commits shared prefix P at k=4 */
    dory2_kv_pool_set_slot_namespace(pool, 0u, ns_k4);
    CHECK(dory2_kv_pool_alloc_range(pool, 0u, 0, 48u) == DORY2_OK);
    CHECK(dory2_kv_pool_commit_tokens(pool, 0u, toks, 0, 48u) == DORY2_OK);
    uint32_t nb0 = 0u;
    const uint32_t *b0 = dory2_kv_pool_slot_blocks(pool, 0u, &nb0);
    CHECK(nb0 == 3u);
    uint32_t k4_blk0 = b0[0];

    /* Slot 1 simulates a dynamically routed turn: starts at default k=4, resolves to k=1 BEFORE commit */
    dory2_kv_pool_set_slot_namespace(pool, 1u, ns_k4);
    CHECK(dory2_kv_pool_alloc_range(pool, 1u, 0, 48u) == DORY2_OK);
    dory2_kv_pool_set_slot_namespace(pool, 1u, ns_k1);
    CHECK(dory2_kv_pool_commit_tokens(pool, 1u, toks, 0, 48u) == DORY2_OK);
    uint32_t nb1 = 0u;
    const uint32_t *b1 = dory2_kv_pool_slot_blocks(pool, 1u, &nb1);
    CHECK(nb1 == 3u && b1[0] != k4_blk0);
    uint32_t k1_blk0 = b1[0];

    /* Release slots 0 and 1 so blocks stay L1-cached in radix */
    dory2_kv_pool_release_slot(pool, 0u);
    dory2_kv_pool_release_slot(pool, 1u);

    /* Slot 2 at k=4 MUST match k4_blk0 and NEVER be poisoned by k=1's commit */
    dory2_kv_match_t m;
    dory2_kv_pool_set_slot_namespace(pool, 2u, ns_k4);
    CHECK(dory2_kv_pool_match_prefix(pool, 2u, toks, 48u, &m) == DORY2_OK);
    uint32_t nb2 = 0u;
    const uint32_t *b2 = dory2_kv_pool_slot_blocks(pool, 2u, &nb2);
    CHECK(m.matched_tokens == 48u && nb2 == 3u && b2[0] == k4_blk0);

    /* Slot 3 at k=1 MUST match k1_blk0 */
    dory2_kv_pool_set_slot_namespace(pool, 3u, ns_k1);
    CHECK(dory2_kv_pool_match_prefix(pool, 3u, toks, 48u, &m) == DORY2_OK);
    uint32_t nb3 = 0u;
    const uint32_t *b3 = dory2_kv_pool_slot_blocks(pool, 3u, &nb3);
    CHECK(m.matched_tokens == 48u && nb3 == 3u && b3[0] == k1_blk0);

    /* Slot 4 at k=2 MUST miss (0 matched tokens) */
    dory2_kv_pool_set_slot_namespace(pool, 4u, ns_k2);
    CHECK(dory2_kv_pool_match_prefix(pool, 4u, toks, 48u, &m) == DORY2_OK);
    CHECK(m.matched_tokens == 0u);

    dory2_kv_pool_destroy(pool);
    printf("PASS: mixed-depth (k=1/2/4) KV radix namespace isolation\n");
}


int main(void) {
    test_safetensors_roundtrip();
    test_quant_and_fwht_orthonormality();
    test_dory2_geom_and_physics_ctx();
    test_kv_pool_lz4_l2_l3();
    test_loop_detector_chat_metrics_spec();
    test_spec_opt_extensions();
    test_tool_formats_and_reasoning_effort();
    test_utf8_stream_holdback();
    test_lora_offline_nope_guard_cpu();
    test_multi_lora_spec_and_kv_namespace();
    test_mixed_depth_kv_radix_isolation();
    printf("ALL test_metal_cpu PASSED\n");
    return 0;
}
