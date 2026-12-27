#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#else
#define _GNU_SOURCE 1
#endif

#include "dory2_common.h"
#include "dory2_kv.h"
#include "dory2_quant.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#define DORY2_HAVE_ARM_CRC32 1
#else
#define DORY2_HAVE_ARM_CRC32 0
#endif

__extension__ typedef unsigned __int128 dory2_u128_t;

const char *dory2_status_str(dory2_status_t err) {
    switch (err) {
        case DORY2_OK:              return "OK";
        case DORY2_ERR_INVALID_ARG: return "invalid argument";
        case DORY2_ERR_NOMEM:       return "out of memory";
        case DORY2_ERR_IO:          return "I/O error";
        case DORY2_ERR_FORMAT:      return "invalid format";
        case DORY2_ERR_UNSUPPORTED: return "unsupported feature or type";
        case DORY2_ERR_NOT_FOUND:   return "not found";
        case DORY2_ERR_CAPACITY:    return "capacity exceeded";
        case DORY2_ERR_BACKEND:     return "backend runtime error";
        case DORY2_ERR_TIMEOUT:     return "timeout";
        case DORY2_ERR_CHECKSUM:    return "checksum mismatch";
        case DORY2_ERR_CANCELLED:   return "cancelled";
        case DORY2_ERR_OFFLOADED:   return "engine offloaded";
        case DORY2_ERR_PREEMPTED:   return "preempted";
        case DORY2_ERR_BUDGET:      return "memory budget exceeded";
        case DORY2_ERR_INTERNAL:    return "internal error";
        default:                    return "unknown error";
    }
}

static inline uint64_t r8_u(const uint8_t *p) { uint64_t v = 0; memcpy(&v, p, 8); return v; }
static inline uint64_t r4_u(const uint8_t *p) { uint32_t v = 0; memcpy(&v, p, 4); return (uint64_t)v; }
static inline uint64_t mum64(uint64_t a, uint64_t b) {
    dory2_u128_t r = (dory2_u128_t)a * (dory2_u128_t)b;
    return (uint64_t)(r ^ (r >> 64));
}

static const uint64_t k_ws0 = UINT64_C(0xA0761D6478BD642F);
static const uint64_t k_ws1 = UINT64_C(0xE7037ED1A0B428DB);
static const uint64_t k_ws2 = UINT64_C(0x8EBC6AF09C88C6E3);
static const uint64_t k_ws3 = UINT64_C(0x589965CC75374CC3);
static const uint64_t k_ws4 = UINT64_C(0x1D8E4E27C47D124F);

dory2_hash128_t dory2_hash128_bytes(const void *data, size_t len, uint64_t seed) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h0 = seed ^ mum64(seed ^ k_ws0, k_ws1);
    uint64_t h1 = (seed + UINT64_C(0x9E3779B97F4A7C15)) ^ mum64(seed ^ k_ws2, k_ws3);
    size_t rem = len;
    if (p && rem > 0u) {
        while (rem >= 32u) {
            h0 = mum64(r8_u(p) ^ k_ws1, r8_u(p + 8) ^ h0);
            h1 = mum64(r8_u(p + 16) ^ k_ws2, r8_u(p + 24) ^ h1);
            h0 ^= mum64(h1 ^ k_ws3, rem);
            p += 32u; rem -= 32u;
        }
        if (rem >= 16u) {
            h0 = mum64(r8_u(p) ^ k_ws1, r8_u(p + 8) ^ h0);
            p += 16u; rem -= 16u;
        }
        uint64_t t0 = 0u, t1 = 0u;
        if (rem >= 8u) { t0 = r8_u(p); p += 8u; rem -= 8u; }
        if (rem >= 4u) { t1 = r4_u(p); p += 4u; rem -= 4u; }
        uint64_t tail = 0u;
        for (size_t i = 0u; i < rem; ++i) tail |= ((uint64_t)p[i]) << (i * 8u);
        t1 ^= tail << 32;
        h0 = mum64(t0 ^ k_ws4, h0 ^ (uint64_t)len);
        h1 = mum64(t1 ^ k_ws3, h1 ^ h0);
    }
    dory2_hash128_t out;
    uint64_t m0 = mum64(h0 ^ (uint64_t)len ^ k_ws0, h1 ^ k_ws1);
    uint64_t m1 = mum64(h1 ^ (uint64_t)len ^ k_ws2, h0 ^ k_ws4);
    out.lo = mum64(m0 ^ k_ws3, m1 ^ k_ws0);
    out.hi = mum64(m1 ^ k_ws1, m0 ^ k_ws2) ^ out.lo;
    return out;
}

dory2_hash128_t dory2_hash128_tokens(const dory2_token_t *toks, size_t n_toks, uint64_t seed) {
    if (!toks || n_toks == 0u || n_toks > SIZE_MAX / sizeof(dory2_token_t)) {
        return dory2_hash128_bytes(NULL, 0u, seed);
    }
    return dory2_hash128_bytes(toks, n_toks * sizeof(dory2_token_t), seed);
}

dory2_hash128_t dory2_hash128_chain(dory2_hash128_t prev, const void *data, size_t len) {
    uint64_t seed = mum64(prev.lo ^ k_ws0, prev.hi ^ k_ws3);
    dory2_hash128_t cur = dory2_hash128_bytes(data, len, seed);
    dory2_hash128_t out;
    out.lo = mum64(prev.lo ^ cur.hi ^ k_ws1, cur.lo ^ k_ws2);
    out.hi = mum64(prev.hi ^ cur.lo ^ k_ws3, cur.hi ^ k_ws4);
    return out;
}

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static const uint32_t k_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static void sha256_blk(uint32_t s[8], const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)b[i * 4] << 24) | ((uint32_t)b[i * 4 + 1] << 16) |
               ((uint32_t)b[i * 4 + 2] << 8) | (uint32_t)b[i * 4 + 3];
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s[0], bb = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + k_sha256_k[i] + w[i];
        uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = bb; bb = a; a = t1 + t2;
    }
    s[0] += a; s[1] += bb; s[2] += c; s[3] += d;
    s[4] += e; s[5] += f; s[6] += g; s[7] += h;
}

void dory2_sha256_compute(const void *data, size_t len, dory2_sha256_t *out) {
    if (!out) return;
    uint32_t s[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const uint8_t *p = (const uint8_t *)data;
    size_t off = 0u;
    while (p && len - off >= 64u) {
        sha256_blk(s, p + off);
        off += 64u;
    }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - off;
    if (p && rem > 0u) memcpy(tail, p + off, rem);
    tail[rem] = 0x80u;
    size_t pad_len = (rem < 56u) ? 64u : 128u;
    uint64_t bit_len = (uint64_t)len * UINT64_C(8);
    for (int i = 0; i < 8; ++i) tail[pad_len - 1u - (size_t)i] = (uint8_t)(bit_len >> (i * 8));
    sha256_blk(s, tail);
    if (pad_len == 128u) sha256_blk(s, tail + 64u);
    for (int i = 0; i < 8; ++i) {
        out->bytes[i * 4 + 0] = (uint8_t)(s[i] >> 24);
        out->bytes[i * 4 + 1] = (uint8_t)(s[i] >> 16);
        out->bytes[i * 4 + 2] = (uint8_t)(s[i] >> 8);
        out->bytes[i * 4 + 3] = (uint8_t)(s[i]);
    }
}

void dory2_sha256_hex(const dory2_sha256_t *h, char out_hex[65]) {
    static const char k_hex[] = "0123456789abcdef";
    for (size_t i = 0u; i < 32u; ++i) {
        out_hex[i * 2]     = k_hex[h->bytes[i] >> 4];
        out_hex[i * 2 + 1] = k_hex[h->bytes[i] & 0x0Fu];
    }
    out_hex[64] = '\0';
}

#if !DORY2_HAVE_ARM_CRC32
static uint32_t g_crc32c_tbl[256];
static int      g_crc32c_ready = 0;

static void crc32c_init_tbl(void) {
    if (g_crc32c_ready) return;
    for (uint32_t i = 0u; i < 256u; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
        g_crc32c_tbl[i] = c;
    }
    g_crc32c_ready = 1;
}
#endif

uint32_t dory2_crc32c(uint32_t init, const void *data, size_t len) {
    if (!data || len == 0u) return init;
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = ~init;
#if DORY2_HAVE_ARM_CRC32
    while (len >= 8u) {
        uint64_t v = 0; memcpy(&v, p, 8);
        crc = __crc32cd(crc, v);
        p += 8u; len -= 8u;
    }
    while (len > 0u) { crc = __crc32cb(crc, *p++); --len; }
#else
    crc32c_init_tbl();
    for (size_t i = 0u; i < len; ++i) crc = g_crc32c_tbl[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
#endif
    return ~crc;
}

uint64_t dory2_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

double dory2_now_ms(void) { return (double)dory2_now_ns() * 1e-6; }

dory2_status_t dory2_geom_finalize(dory2_geom_t *g) {
    if (!g) return DORY2_ERR_INVALID_ARG;
    if (g->n_layers == 0u || g->n_layers > DORY2_MAX_LAYERS) return DORY2_ERR_FORMAT;
    if (g->n_input_layers + g->n_recurrent_layers + g->n_output_layers != g->n_layers) return DORY2_ERR_FORMAT;
    g->n_full_input = g->n_full_recurrent = g->n_full_output = 0u;
    g->n_linear_input = g->n_linear_recurrent = g->n_linear_output = 0u;
    g->n_mlp_input = g->n_mlp_recurrent = g->n_mlp_output = 0u;

    uint32_t rec_start = g->n_input_layers;
    uint32_t rec_end   = rec_start + g->n_recurrent_layers;
    for (uint32_t i = 0u; i < g->n_layers; ++i) {
        uint8_t k = g->layer_types[i];
        int region = (i < rec_start) ? 0 : (i < rec_end ? 1 : 2);
        if (k == DORY2_LAYER_FULL_ATTN) {
            if (region == 0) g->n_full_input++;
            else if (region == 1) g->n_full_recurrent++;
            else g->n_full_output++;
        } else if (k == DORY2_LAYER_LINEAR_ATTN) {
            if (region == 0) g->n_linear_input++;
            else if (region == 1) g->n_linear_recurrent++;
            else g->n_linear_output++;
        } else if (k == DORY2_LAYER_MLP) {
            if (region == 0) g->n_mlp_input++;
            else if (region == 1) g->n_mlp_recurrent++;
            else g->n_mlp_output++;
        } else {
            return DORY2_ERR_FORMAT;
        }
    }
    if (g->default_loops == 0u) g->default_loops = (g->max_loops > 0u) ? g->max_loops : 1u;
    if (g->rms_norm_eps <= 0.0f) g->rms_norm_eps = 1.0e-5f;
    /* Keep rope_theta == 0.0f for NoPE architectures (Dory 2.0 has zero RoPE). */
    return DORY2_OK;
}

bool dory2_geom_is_eos(const dory2_geom_t *g, dory2_token_t tok) {
    if (!g) return false;
    for (uint32_t i = 0u; i < g->n_eos_ids && i < DORY2_MAX_EOS_IDS; ++i) {
        if (g->eos_token_ids[i] == tok) return true;
    }
    return false;
}

uint32_t dory2_compute_physical_context_limit_ex(
    const dory2_geom_t *g,
    uint64_t            free_mem_bytes,
    uint64_t            fixed_overhead_bytes,
    uint32_t            loops,
    uint32_t            draft_loops,
    dory2_kv_mode_t     kv_mode,
    dory2_kv_quant_t    kv_quant,
    bool                gdp_state_bf16,
    uint32_t            asym_sink_tokens,
    uint32_t            max_slots,
    uint32_t            block_tokens)
{
    if (!g || max_slots == 0u) return 0u;
    if (loops == 0u) loops = g->default_loops ? g->default_loops : 1u;
    if (block_tokens == 0u) block_tokens = DORY2_DEFAULT_BLOCK_TOKENS;

    uint64_t ssm_eb = gdp_state_bf16 ? 2u : (uint64_t)sizeof(float);
    uint64_t ssm_b  = (uint64_t)g->linear_num_v_heads * (uint64_t)g->linear_k_head_dim *
                      (uint64_t)g->linear_v_head_dim * ssm_eb;
    uint64_t conv_b = dory2_gdp_conv_bytes_per_layer(g);
    uint64_t gdp_bytes = (uint64_t)dory2_gdp_active_slots(g, loops) * (ssm_b + conv_b);
    uint64_t b_per_tok = dory2_kv_bytes_per_token(g, loops, kv_mode, kv_quant);
    uint64_t sink_bytes = 0u;
    if (kv_mode == DORY2_KV_ASYM_LOOP && loops > 1u && asym_sink_tokens > 0u) {
        /* BF16 sinks for Loops 2..K recurrent full-attention caches: 2 (K+V) * n_kv_heads * head_dim * 2B */
        uint64_t sink_slots = (uint64_t)g->n_full_recurrent * (uint64_t)(loops - 1u);
        sink_bytes = sink_slots * (uint64_t)asym_sink_tokens * 2u * (uint64_t)g->n_kv_heads *
                     (uint64_t)g->head_dim * 2u;
    }
    if (draft_loops > 0u) {
        gdp_bytes += (uint64_t)dory2_gdp_active_slots(g, draft_loops) * (ssm_b + conv_b);
        b_per_tok += dory2_kv_bytes_per_token(g, draft_loops, kv_mode, kv_quant);
        if (kv_mode == DORY2_KV_ASYM_LOOP && draft_loops > 1u && asym_sink_tokens > 0u) {
            uint64_t dsink_slots = (uint64_t)g->n_full_recurrent * (uint64_t)(draft_loops - 1u);
            sink_bytes += dsink_slots * (uint64_t)asym_sink_tokens * 2u * (uint64_t)g->n_kv_heads *
                          (uint64_t)g->head_dim * 2u;
        }
    }
    if (gdp_bytes > UINT64_MAX - sink_bytes) return 0u;
    uint64_t per_slot_fixed = gdp_bytes + sink_bytes;
    if (per_slot_fixed > UINT64_MAX / (uint64_t)max_slots) return 0u;
    uint64_t slots_fixed = per_slot_fixed * (uint64_t)max_slots;
    if (fixed_overhead_bytes > UINT64_MAX - slots_fixed) return 0u;
    uint64_t base_used = fixed_overhead_bytes + slots_fixed;
    if (free_mem_bytes <= base_used || b_per_tok == 0u) return 0u;

    uint64_t kv_budget = free_mem_bytes - base_used;
    if (b_per_tok > UINT64_MAX / (uint64_t)max_slots) return 0u;
    uint64_t denom = b_per_tok * (uint64_t)max_slots;
    uint64_t max_tok = kv_budget / denom;
    if (g->max_position_embeddings > 0u && max_tok > (uint64_t)g->max_position_embeddings) {
        max_tok = (uint64_t)g->max_position_embeddings;
    }
    max_tok = (max_tok / (uint64_t)block_tokens) * (uint64_t)block_tokens;
    if (max_tok > (uint64_t)UINT32_MAX) max_tok = (uint64_t)UINT32_MAX;
    return (uint32_t)max_tok;
}

uint32_t dory2_compute_physical_context_limit(
    const dory2_geom_t *g,
    uint64_t            free_mem_bytes,
    uint64_t            fixed_overhead_bytes,
    uint32_t            loops,
    dory2_kv_mode_t     kv_mode,
    dory2_kv_quant_t    kv_quant,
    uint32_t            max_slots,
    uint32_t            block_tokens)
{
    return dory2_compute_physical_context_limit_ex(
        g, free_mem_bytes, fixed_overhead_bytes, loops, 0u, kv_mode, kv_quant,
        false, (kv_mode == DORY2_KV_ASYM_LOOP) ? 32u : 0u, max_slots, block_tokens);
}

bool dory2_detect_repetition_loop(
    const dory2_token_t *toks,
    size_t               n_toks,
    size_t              *out_period,
    size_t              *out_repeats)
{
    if (!toks || n_toks < 16u) return false;
    size_t max_p = 128u;
    if (max_p > n_toks / 3u) max_p = n_toks / 3u;
    for (size_t p = 1u; p <= max_p; ++p) {
        size_t min_reps = (p == 1u) ? 24u : (p <= 3u ? 12u : (p <= 16u ? 6u : 4u));
        size_t min_span = p * min_reps;
        if (p >= 4u && min_span < 96u) {
            min_reps = (96u + p - 1u) / p;
            min_span = p * min_reps;
        }
        if (n_toks < min_span) continue;
        size_t match_toks = 0u;
        for (size_t i = 0u; i < n_toks - p; ++i) {
            if (toks[n_toks - 1u - i] == toks[n_toks - 1u - i - p]) ++match_toks;
            else break;
        }
        size_t reps = (match_toks / p) + 1u;
        if (reps >= min_reps && match_toks + p >= min_span) {
            if (out_period)  *out_period  = p;
            if (out_repeats) *out_repeats = reps;
            return true;
        }
    }
    return false;
}

void dory2_rng_seed(dory2_rng_t *rng, uint64_t seed) {
    if (rng) rng->state = seed ? seed : UINT64_C(0x9E3779B97F4A7C15);
}

uint32_t dory2_rng_u32(dory2_rng_t *rng) {
    uint64_t x = rng ? rng->state : UINT64_C(0x9E3779B97F4A7C15);
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    if (rng) rng->state = x;
    return (uint32_t)((x * UINT64_C(0x2545F4914F6CDD1D)) >> 32);
}

float dory2_rng_f32_01(dory2_rng_t *rng) {
    return (float)(dory2_rng_u32(rng) >> 8) * (1.0f / 16777216.0f);
}

dory2_sampling_cfg_t dory2_sampling_default(void) {
    dory2_sampling_cfg_t c;
    memset(&c, 0, sizeof(c));
    c.temperature = 1.0f; c.top_k = 0u; c.top_p = 0.95f; c.min_p = 0.0f;
    c.repeat_penalty = 1.0f; c.trunc_penalty = 0.0f; c.seed = 42u;
    c.enable_thinking = true; c.think_budget = 0u;
    return c;
}

typedef struct tok_prob_pair { uint32_t id; float p; } tok_prob_pair_t;
static int cmp_pair_desc(const void *a, const void *b) {
    float pa = ((const tok_prob_pair_t *)a)->p;
    float pb = ((const tok_prob_pair_t *)b)->p;
    return (pa > pb) ? -1 : ((pa < pb) ? 1 : 0);
}

dory2_token_t dory2_sample_logits(
    const float *logits, uint32_t vocab_size,
    const dory2_sampling_cfg_t *cfg, dory2_rng_t *rng,
    float *out_chosen_prob, float *scratch_probs)
{
    if (!logits || vocab_size == 0u) {
        if (out_chosen_prob) *out_chosen_prob = 0.0f;
        return 0;
    }
    float temp = cfg ? cfg->temperature : 0.0f;
    if (temp <= 1.0e-6f) {
        uint32_t best = 0u; float bv = logits[0];
        for (uint32_t i = 1u; i < vocab_size; ++i) if (logits[i] > bv) { bv = logits[i]; best = i; }
        if (out_chosen_prob) *out_chosen_prob = 1.0f;
        return (dory2_token_t)best;
    }
    float *probs = scratch_probs;
    bool own = false;
    if (!probs) {
        probs = (float *)malloc((size_t)vocab_size * sizeof(float));
        if (!probs) { if (out_chosen_prob) *out_chosen_prob = 1.0f; return 0; }
        own = true;
    }
    float inv_t = 1.0f / temp, mx = logits[0];
    for (uint32_t i = 1u; i < vocab_size; ++i) if (logits[i] > mx) mx = logits[i];
    double sum = 0.0;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        float v = expf((logits[i] - mx) * inv_t);
        probs[i] = v; sum += (double)v;
    }
    float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f, max_p = 0.0f;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        probs[i] *= inv_sum;
        if (probs[i] > max_p) max_p = probs[i];
    }
    float min_p = cfg ? cfg->min_p : 0.0f;
    float top_p = cfg ? cfg->top_p : 1.0f;
    uint32_t top_k = cfg ? cfg->top_k : 0u;
    if (top_k > vocab_size) top_k = vocab_size;
    dory2_token_t chosen = 0; float chosen_p = 0.0f;
    if (min_p <= 0.0f && (top_p >= 1.0f || top_p <= 0.0f) && top_k == 0u) {
        float u = dory2_rng_f32_01(rng), acc = 0.0f;
        chosen = (dory2_token_t)(vocab_size - 1u);
        for (uint32_t i = 0u; i < vocab_size; ++i) { acc += probs[i]; if (u <= acc) { chosen = (dory2_token_t)i; break; } }
        chosen_p = probs[(uint32_t)chosen];
    } else {
        float thr = (min_p > 0.0f) ? (min_p * max_p) : 0.0f;
        tok_prob_pair_t stack_cands[2048];
        tok_prob_pair_t *cands = stack_cands;
        bool own_cands = false;
        size_t n = 0u;
        bool fast_ok = false;
        /* Fast exact threshold pass: if top_k<=2048 or top_p mass is already captured by >=1e-4 (or >=1e-5), skip sorting 131K tail! */
        if (top_k > 0u && top_k <= 2048u) {
            /* Maintain small descending buffer via quick min-gate scan */
            float gate = thr;
            size_t cap_k = top_k;
            for (uint32_t i = 0u; i < vocab_size; ++i) {
                float pi = probs[i];
                if (pi <= 0.0f || pi < gate) continue;
                if (n < cap_k) {
                    cands[n].id = i; cands[n].p = pi; ++n;
                    if (n == cap_k) {
                        qsort(cands, n, sizeof(tok_prob_pair_t), cmp_pair_desc);
                        gate = cands[n - 1u].p;
                    }
                } else {
                    size_t pos = n - 1u;
                    while (pos > 0u && cands[pos - 1u].p < pi) { cands[pos] = cands[pos - 1u]; --pos; }
                    cands[pos].id = i; cands[pos].p = pi;
                    gate = cands[n - 1u].p;
                }
            }
            if (n > 0u && n < cap_k) qsort(cands, n, sizeof(tok_prob_pair_t), cmp_pair_desc);
            fast_ok = (n > 0u);
        } else if (top_p > 0.0f && top_p < 1.0f) {
            const float f_thrs[2] = { 1.0e-4f, 1.0e-5f };
            for (int ti = 0; ti < 2 && !fast_ok; ++ti) {
                float ft = (f_thrs[ti] > thr) ? f_thrs[ti] : thr;
                double fsum = 0.0; n = 0u; bool overflow = false;
                for (uint32_t i = 0u; i < vocab_size; ++i) {
                    float pi = probs[i];
                    if (pi > 0.0f && pi >= ft) {
                        if (n >= 2048u) { overflow = true; break; }
                        stack_cands[n].id = i; stack_cands[n].p = pi; fsum += (double)pi; ++n;
                    }
                }
                if (!overflow && n > 0u && fsum >= (double)top_p) {
                    qsort(stack_cands, n, sizeof(tok_prob_pair_t), cmp_pair_desc);
                    fast_ok = true;
                }
            }
        }
        if (!fast_ok) {
            cands = (tok_prob_pair_t *)malloc((size_t)vocab_size * sizeof(tok_prob_pair_t));
            if (!cands) { if (own) free(probs); if (out_chosen_prob) *out_chosen_prob = 0.0f; return 0; }
            own_cands = true; n = 0u;
            for (uint32_t i = 0u; i < vocab_size; ++i) if (probs[i] > 0.0f && probs[i] >= thr) { cands[n].id = i; cands[n].p = probs[i]; ++n; }
            if (n == 0u) { cands[0].id = 0u; cands[0].p = 1.0f; n = 1u; }
            qsort(cands, n, sizeof(tok_prob_pair_t), cmp_pair_desc);
        }
        if (top_k > 0u && n > top_k) n = top_k;
        double kept = 0.0; size_t cut = n;
        if (top_p > 0.0f && top_p < 1.0f) {
            for (size_t i = 0u; i < n; ++i) { kept += (double)cands[i].p; if (kept >= (double)top_p) { cut = i + 1u; break; } }
        } else {
            for (size_t i = 0u; i < n; ++i) kept += (double)cands[i].p;
        }
        double u = (double)dory2_rng_f32_01(rng) * kept, acc = 0.0;
        chosen = (dory2_token_t)cands[cut - 1u].id;
        chosen_p = (kept > 0.0) ? (float)((double)cands[cut - 1u].p / kept) : 1.0f;
        for (size_t i = 0u; i < cut; ++i) {
            acc += (double)cands[i].p;
            if (u <= acc) { chosen = (dory2_token_t)cands[i].id; chosen_p = (kept > 0.0) ? (float)((double)cands[i].p / kept) : 1.0f; break; }
        }
        if (own_cands) free(cands);
    }
    if (own) free(probs);
    if (out_chosen_prob) *out_chosen_prob = chosen_p;
    return chosen;
}

const char *dory2_json_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    return p;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static size_t append_utf8(uint32_t cp, char *out, size_t pos, size_t cap) {
    if (cp <= 0x7Fu) { if (pos + 1u < cap) out[pos] = (char)cp; return pos + 1u; }
    if (cp <= 0x7FFu) {
        if (pos + 2u < cap) { out[pos] = (char)(0xC0u | (cp >> 6)); out[pos + 1] = (char)(0x80u | (cp & 0x3Fu)); }
        return pos + 2u;
    }
    if (cp <= 0xFFFFu) {
        if (pos + 3u < cap) { out[pos] = (char)(0xE0u | (cp >> 12)); out[pos + 1] = (char)(0x80u | ((cp >> 6) & 0x3Fu)); out[pos + 2] = (char)(0x80u | (cp & 0x3Fu)); }
        return pos + 3u;
    }
    if (cp <= 0x10FFFFu) {
        if (pos + 4u < cap) { out[pos] = (char)(0xF0u | (cp >> 18)); out[pos + 1] = (char)(0x80u | ((cp >> 12) & 0x3Fu)); out[pos + 2] = (char)(0x80u | ((cp >> 6) & 0x3Fu)); out[pos + 3] = (char)(0x80u | (cp & 0x3Fu)); }
        return pos + 4u;
    }
    return pos;
}

bool dory2_json_parse_string(const char **pp, const char *end, char *out, size_t cap, size_t *out_len) {
    const char *p = dory2_json_skip_ws(*pp, end);
    if (p >= end || *p != '"') return false;
    ++p;
    size_t pos = 0u;
    while (p < end && *p != '"') {
        unsigned char ch = (unsigned char)*p++;
        if (ch < 0x20u) return false;
        if (ch == '\\') {
            if (p >= end) return false;
            char esc = *p++;
            switch (esc) {
                case '"':  if (out && pos + 1u < cap) out[pos] = '"';  ++pos; break;
                case '\\': if (out && pos + 1u < cap) out[pos] = '\\'; ++pos; break;
                case '/':  if (out && pos + 1u < cap) out[pos] = '/';  ++pos; break;
                case 'b':  if (out && pos + 1u < cap) out[pos] = '\b'; ++pos; break;
                case 'f':  if (out && pos + 1u < cap) out[pos] = '\f'; ++pos; break;
                case 'n':  if (out && pos + 1u < cap) out[pos] = '\n'; ++pos; break;
                case 'r':  if (out && pos + 1u < cap) out[pos] = '\r'; ++pos; break;
                case 't':  if (out && pos + 1u < cap) out[pos] = '\t'; ++pos; break;
                case 'u': {
                    if (end - p < 4) return false;
                    int h0 = hex_val(p[0]), h1 = hex_val(p[1]), h2 = hex_val(p[2]), h3 = hex_val(p[3]);
                    if (h0 < 0 || h1 < 0 || h2 < 0 || h3 < 0) return false;
                    uint32_t cp = ((uint32_t)h0 << 12) | ((uint32_t)h1 << 8) | ((uint32_t)h2 << 4) | (uint32_t)h3;
                    p += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            int l0 = hex_val(p[2]), l1 = hex_val(p[3]), l2 = hex_val(p[4]), l3 = hex_val(p[5]);
                            if (l0 >= 0 && l1 >= 0 && l2 >= 0 && l3 >= 0) {
                                uint32_t lo = ((uint32_t)l0 << 12) | ((uint32_t)l1 << 8) | ((uint32_t)l2 << 4) | (uint32_t)l3;
                                if (lo >= 0xDC00u && lo <= 0xDFFFu) { cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u)); p += 6; }
                                else cp = 0xFFFDu;
                            } else cp = 0xFFFDu;
                        } else cp = 0xFFFDu;
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        cp = 0xFFFDu;
                    }
                    if (out && cap > 0u) pos = append_utf8(cp, out, pos, cap);
                    else pos += (cp <= 0x7Fu ? 1u : (cp <= 0x7FFu ? 2u : (cp <= 0xFFFFu ? 3u : 4u)));
                    break;
                }
                default: return false;
            }
        } else {
            if (out && pos + 1u < cap) out[pos] = (char)ch;
            ++pos;
        }
    }
    if (p >= end || *p != '"') return false;
    ++p;
    if (out && cap > 0u) out[(pos < cap) ? pos : (cap - 1u)] = '\0';
    if (out_len) *out_len = (out && cap > 0u && pos >= cap) ? (cap - 1u) : pos;
    *pp = p;
    return true;
}

static bool skip_val_depth(const char **pp, const char *end, int depth) {
    if (depth > 128) return false;
    const char *p = dory2_json_skip_ws(*pp, end);
    if (p >= end) return false;
    if (*p == '"') { if (!dory2_json_parse_string(&p, end, NULL, 0u, NULL)) return false; *pp = p; return true; }
    if (*p == '{') {
        ++p; p = dory2_json_skip_ws(p, end);
        if (p < end && *p == '}') { *pp = p + 1; return true; }
        for (;;) {
            if (!dory2_json_parse_string(&p, end, NULL, 0u, NULL)) return false;
            p = dory2_json_skip_ws(p, end);
            if (p >= end || *p != ':') return false;
            ++p;
            if (!skip_val_depth(&p, end, depth + 1)) return false;
            p = dory2_json_skip_ws(p, end);
            if (p >= end) return false;
            if (*p == '}') { *pp = p + 1; return true; }
            if (*p != ',') return false;
            ++p;
        }
    }
    if (*p == '[') {
        ++p; p = dory2_json_skip_ws(p, end);
        if (p < end && *p == ']') { *pp = p + 1; return true; }
        for (;;) {
            if (!skip_val_depth(&p, end, depth + 1)) return false;
            p = dory2_json_skip_ws(p, end);
            if (p >= end) return false;
            if (*p == ']') { *pp = p + 1; return true; }
            if (*p != ',') return false;
            ++p;
        }
    }
    if (end - p >= 4 && memcmp(p, "true", 4) == 0)  { *pp = p + 4; return true; }
    if (end - p >= 5 && memcmp(p, "false", 5) == 0) { *pp = p + 5; return true; }
    if (end - p >= 4 && memcmp(p, "null", 4) == 0)  { *pp = p + 4; return true; }
    char buf[64]; size_t n = 0u;
    while (p < end && n + 1u < sizeof(buf) &&
           (*p == '-' || *p == '+' || *p == '.' || *p == 'e' || *p == 'E' || (*p >= '0' && *p <= '9'))) buf[n++] = *p++;
    if (n == 0u) return false;
    buf[n] = '\0'; char *ep = NULL; (void)strtod(buf, &ep);
    if (ep != buf + n) return false;
    *pp = p; return true;
}

bool dory2_json_skip_value(const char **pp, const char *end) { return skip_val_depth(pp, end, 0); }

bool dory2_json_parse_i64(const char **pp, const char *end, int64_t *out) {
    const char *p = dory2_json_skip_ws(*pp, end);
    char buf[32]; size_t n = 0u;
    while (p < end && n + 1u < sizeof(buf) && (*p == '-' || (*p >= '0' && *p <= '9'))) buf[n++] = *p++;
    if (n == 0u) return false;
    buf[n] = '\0'; char *ep = NULL; errno = 0;
    long long v = strtoll(buf, &ep, 10);
    if (errno != 0 || ep != buf + n) return false;
    if (out) *out = (int64_t)v;
    *pp = p; return true;
}

bool dory2_json_parse_f64(const char **pp, const char *end, double *out) {
    const char *p = dory2_json_skip_ws(*pp, end);
    char buf[64]; size_t n = 0u;
    while (p < end && n + 1u < sizeof(buf) &&
           (*p == '-' || *p == '+' || *p == '.' || *p == 'e' || *p == 'E' || (*p >= '0' && *p <= '9'))) buf[n++] = *p++;
    if (n == 0u) return false;
    buf[n] = '\0'; char *ep = NULL; errno = 0;
    double v = strtod(buf, &ep);
    if (errno != 0 || ep != buf + n) return false;
    if (out) *out = v;
    *pp = p; return true;
}

bool dory2_json_parse_bool(const char **pp, const char *end, bool *out) {
    const char *p = dory2_json_skip_ws(*pp, end);
    if (end - p >= 4 && memcmp(p, "true", 4) == 0)  { if (out) *out = true;  *pp = p + 4; return true; }
    if (end - p >= 5 && memcmp(p, "false", 5) == 0) { if (out) *out = false; *pp = p + 5; return true; }
    return false;
}

size_t dory2_json_escape(const char *src, size_t len, char *dst, size_t cap) {
    size_t pos = 0u;
    static const char k_hex[] = "0123456789abcdef";
    for (size_t i = 0u; i < len; ++i) {
        unsigned char c = (unsigned char)src[i];
        const char *rep = NULL; char esc_buf[6]; size_t rlen = 0u;
        if (c == '"')       { rep = "\\\""; rlen = 2u; }
        else if (c == '\\') { rep = "\\\\"; rlen = 2u; }
        else if (c == '\b') { rep = "\\b";  rlen = 2u; }
        else if (c == '\f') { rep = "\\f";  rlen = 2u; }
        else if (c == '\n') { rep = "\\n";  rlen = 2u; }
        else if (c == '\r') { rep = "\\r";  rlen = 2u; }
        else if (c == '\t') { rep = "\\t";  rlen = 2u; }
        else if (c < 0x20u) {
            esc_buf[0] = '\\'; esc_buf[1] = 'u'; esc_buf[2] = '0'; esc_buf[3] = '0';
            esc_buf[4] = k_hex[c >> 4]; esc_buf[5] = k_hex[c & 0x0Fu];
            rep = esc_buf; rlen = 6u;
        }
        if (rep) { if (dst && pos + rlen < cap) memcpy(dst + pos, rep, rlen); pos += rlen; }
        else     { if (dst && pos + 1u < cap) dst[pos] = (char)c; ++pos; }
    }
    if (dst && cap > 0u) dst[(pos < cap) ? pos : (cap - 1u)] = '\0';
    return pos;
}

static void utf8_emit(char *out, size_t out_cap, size_t *pos, const uint8_t *src, size_t n) {
    if (out && out_cap > 0u) {
        for (size_t i = 0u; i < n; ++i) {
            if (*pos + 1u < out_cap) out[*pos] = (char)src[i];
            (*pos)++;
        }
    } else {
        *pos += n;
    }
}

size_t dory2_utf8_stream_feed(
    dory2_utf8_stream_t *st,
    const char          *in,
    size_t               in_len,
    char                *out,
    size_t               out_cap)
{
    static const uint8_t k_fffd[3] = { 0xEFu, 0xBFu, 0xBDu };
    if (!st) return 0u;
    if (st->pend_len > 4u) st->pend_len = 0u;
    size_t tot = st->pend_len + in_len;
    if (tot == 0u) {
        if (out && out_cap > 0u) out[0] = '\0';
        return 0u;
    }
    uint8_t stack_buf[512];
    uint8_t *buf = (tot <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)malloc(tot);
    if (!buf) {
        if (out && out_cap > 0u) out[0] = '\0';
        return 0u;
    }
    if (st->pend_len > 0u) memcpy(buf, st->pend, st->pend_len);
    if (in && in_len > 0u) memcpy(buf + st->pend_len, in, in_len);
    st->pend_len = 0u;

    size_t pos = 0u, i = 0u;
    while (i < tot) {
        uint8_t b0 = buf[i];
        size_t rem = tot - i;
        if (b0 < 0x80u) {
            utf8_emit(out, out_cap, &pos, &b0, 1u);
            i += 1u;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (rem < 2u) {
                memcpy(st->pend, buf + i, rem);
                st->pend_len = rem;
                break;
            }
            if ((buf[i + 1u] & 0xC0u) != 0x80u) {
                utf8_emit(out, out_cap, &pos, k_fffd, 3u);
                i += 1u;
            } else {
                utf8_emit(out, out_cap, &pos, buf + i, 2u);
                i += 2u;
            }
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (rem >= 2u) {
                uint8_t b1 = buf[i + 1u];
                bool b1_ok = ((b1 & 0xC0u) == 0x80u) &&
                             (b0 != 0xE0u || b1 >= 0xA0u) &&
                             (b0 != 0xEDu || b1 <= 0x9Fu);
                if (!b1_ok) {
                    utf8_emit(out, out_cap, &pos, k_fffd, 3u);
                    i += 1u;
                    continue;
                }
            }
            if (rem < 3u) {
                memcpy(st->pend, buf + i, rem);
                st->pend_len = rem;
                break;
            }
            if ((buf[i + 2u] & 0xC0u) != 0x80u) {
                utf8_emit(out, out_cap, &pos, k_fffd, 3u);
                i += 2u;
            } else {
                utf8_emit(out, out_cap, &pos, buf + i, 3u);
                i += 3u;
            }
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (rem >= 2u) {
                uint8_t b1 = buf[i + 1u];
                bool b1_ok = ((b1 & 0xC0u) == 0x80u) &&
                             (b0 != 0xF0u || b1 >= 0x90u) &&
                             (b0 != 0xF4u || b1 <= 0x8Fu);
                if (!b1_ok) {
                    utf8_emit(out, out_cap, &pos, k_fffd, 3u);
                    i += 1u;
                    continue;
                }
            }
            if (rem >= 3u) {
                if ((buf[i + 2u] & 0xC0u) != 0x80u) {
                    utf8_emit(out, out_cap, &pos, k_fffd, 3u);
                    i += 2u;
                    continue;
                }
            }
            if (rem < 4u) {
                memcpy(st->pend, buf + i, rem);
                st->pend_len = rem;
                break;
            }
            if ((buf[i + 3u] & 0xC0u) != 0x80u) {
                utf8_emit(out, out_cap, &pos, k_fffd, 3u);
                i += 3u;
            } else {
                utf8_emit(out, out_cap, &pos, buf + i, 4u);
                i += 4u;
            }
        } else {
            utf8_emit(out, out_cap, &pos, k_fffd, 3u);
            i += 1u;
        }
    }
    if (buf != stack_buf) free(buf);
    if (out && out_cap > 0u) out[(pos < out_cap) ? pos : (out_cap - 1u)] = '\0';
    return (out && out_cap > 0u && pos >= out_cap) ? (out_cap - 1u) : pos;
}

size_t dory2_utf8_stream_flush(
    dory2_utf8_stream_t *st,
    char                *out,
    size_t               out_cap)
{
    static const uint8_t k_fffd[3] = { 0xEFu, 0xBFu, 0xBDu };
    if (!st || st->pend_len == 0u) {
        if (out && out_cap > 0u) out[0] = '\0';
        return 0u;
    }
    st->pend_len = 0u;
    size_t pos = 0u;
    utf8_emit(out, out_cap, &pos, k_fffd, 3u);
    if (out && out_cap > 0u) out[(pos < out_cap) ? pos : (out_cap - 1u)] = '\0';
    return (out && out_cap > 0u && pos >= out_cap) ? (out_cap - 1u) : pos;
}
