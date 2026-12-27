#define _DARWIN_C_SOURCE 1

#include "dory2_common.h"
#include "dory2_config.h"
#include "dory2_quant.h"

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/* --------------------------------------------------------------------------
 * Pure-C11 deterministic synthetic PEFT LoRA adapter generator for testing
 * exact runtime `--lora-adapter` serving without mutating base weights.
 * Emits `<out_dir>/adapter_model.safetensors` + `<out_dir>/adapter_config.json`.
 * -------------------------------------------------------------------------- */

typedef struct lora_spec {
    const char   *target;
    uint32_t      in_dim;
    uint32_t      out_dim;
    dory2_dtype_t dtype;
} lora_spec_t;

static const lora_spec_t k_specs[] = {
    { "model.layers.5.mixer.q_proj",    3072u,  3072u, DORY2_TYPE_BF16 },
    { "model.layers.19.mixer.o_proj",   3072u,  3072u, DORY2_TYPE_F32  },
    { "model.layers.1.mixer.up_proj",   3072u, 12288u, DORY2_TYPE_F16  },
    { "model.layers.1.mixer.down_proj",12288u,  3072u, DORY2_TYPE_F32  },
    { "model.layers.0.mixer.out_proj",  3072u,  3072u, DORY2_TYPE_BF16 },
};

static const char *st_dt_name(dory2_dtype_t dt) {
    if (dt == DORY2_TYPE_BF16) return "BF16";
    if (dt == DORY2_TYPE_F16)  return "F16";
    return "F32";
}

static size_t dt_bytes(dory2_dtype_t dt) {
    return (dt == DORY2_TYPE_F32) ? 4u : 2u;
}

static void *encode_vals(const float *src, size_t n, dory2_dtype_t dt, size_t *out_bytes) {
    size_t nb = n * dt_bytes(dt);
    void *buf = malloc(nb);
    if (!buf) return NULL;
    if (dt == DORY2_TYPE_F32) {
        memcpy(buf, src, nb);
    } else if (dt == DORY2_TYPE_F16) {
        uint16_t *p = (uint16_t *)buf;
        for (size_t i = 0u; i < n; ++i) p[i] = dory2_f32_to_f16(src[i]);
    } else {
        uint16_t *p = (uint16_t *)buf;
        for (size_t i = 0u; i < n; ++i) p[i] = dory2_f32_to_bf16(src[i]);
    }
    *out_bytes = nb;
    return buf;
}

int main(int argc, char **argv) {
    const char *out_dir = NULL;
    uint32_t rank = 16u;
    float alpha = 32.0f;
    float amp = 0.01f;
    bool zero_b = false;
    uint64_t seed = 20261225u;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) rank = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--alpha") == 0 && i + 1 < argc) alpha = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--amp") == 0 && i + 1 < argc) amp = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--zero-b") == 0) zero_b = true;
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else {
            fprintf(stderr, "Usage: %s --out-dir <dir> [--rank 16] [--alpha 32] [--amp 0.01] [--zero-b] [--seed u64]\n", argv[0]);
            return 1;
        }
    }
    if (!out_dir || rank == 0u || rank > 256u) {
        fprintf(stderr, "Invalid arguments\n");
        return 1;
    }
    if (mkdir(out_dir, 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "Failed to create %s: %s\n", out_dir, strerror(errno));
        return 1;
    }

    const size_t n_mod = sizeof(k_specs) / sizeof(k_specs[0]);
    void *blobs[16];
    size_t blob_sz[16];
    memset(blobs, 0, sizeof(blobs));
    memset(blob_sz, 0, sizeof(blob_sz));

    dory2_rng_t rng;
    dory2_rng_seed(&rng, seed);

    char hdr[16384];
    size_t hpos = (size_t)snprintf(hdr, sizeof(hdr), "{\"__metadata__\":{\"format\":\"pt\",\"synthetic\":\"true\"}");
    uint64_t off = 0u;
    size_t bi = 0u;

    for (size_t m = 0u; m < n_mod; ++m) {
        const lora_spec_t *sp = &k_specs[m];
        size_t na = (size_t)rank * sp->in_dim;
        size_t nb = (size_t)sp->out_dim * rank;
        float *fa = (float *)malloc(na * sizeof(float));
        float *fb = (float *)malloc(nb * sizeof(float));
        if (!fa || !fb) { free(fa); free(fb); return 1; }
        for (size_t i = 0u; i < na; ++i) fa[i] = (dory2_rng_f32_01(&rng) * 2.0f - 1.0f) * amp;
        if (zero_b) memset(fb, 0, nb * sizeof(float));
        else for (size_t i = 0u; i < nb; ++i) fb[i] = (dory2_rng_f32_01(&rng) * 2.0f - 1.0f) * amp;

        blobs[bi] = encode_vals(fa, na, sp->dtype, &blob_sz[bi]);
        free(fa);
        if (!blobs[bi]) { free(fb); return 1; }
        hpos += (size_t)snprintf(hdr + hpos, sizeof(hdr) - hpos,
                                 ",\"base_model.model.%s.lora_A.weight\":{\"dtype\":\"%s\",\"shape\":[%u,%u],\"data_offsets\":[%llu,%llu]}",
                                 sp->target, st_dt_name(sp->dtype), rank, sp->in_dim,
                                 (unsigned long long)off, (unsigned long long)(off + blob_sz[bi]));
        off += blob_sz[bi];
        ++bi;

        blobs[bi] = encode_vals(fb, nb, sp->dtype, &blob_sz[bi]);
        free(fb);
        if (!blobs[bi]) return 1;
        hpos += (size_t)snprintf(hdr + hpos, sizeof(hdr) - hpos,
                                 ",\"base_model.model.%s.lora_B.weight\":{\"dtype\":\"%s\",\"shape\":[%u,%u],\"data_offsets\":[%llu,%llu]}",
                                 sp->target, st_dt_name(sp->dtype), sp->out_dim, rank,
                                 (unsigned long long)off, (unsigned long long)(off + blob_sz[bi]));
        off += blob_sz[bi];
        ++bi;
    }
    hpos += (size_t)snprintf(hdr + hpos, sizeof(hdr) - hpos, "}");
    uint64_t hlen = (uint64_t)hpos;
    size_t pad = (size_t)((8u - (hlen & 7u)) & 7u);
    uint64_t hlen_p = hlen + pad;
    uint8_t sp_pad[8] = { ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ' };

    char st_path[1280], cfg_path[1280];
    snprintf(st_path, sizeof(st_path), "%s/adapter_model.safetensors", out_dir);
    snprintf(cfg_path, sizeof(cfg_path), "%s/adapter_config.json", out_dir);

    FILE *fp = fopen(st_path, "wb");
    if (!fp) { fprintf(stderr, "Failed to write %s\n", st_path); return 1; }
    bool ok = (fwrite(&hlen_p, 1u, 8u, fp) == 8u) &&
              (fwrite(hdr, 1u, hpos, fp) == hpos) &&
              (pad == 0u || fwrite(sp_pad, 1u, pad, fp) == pad);
    for (size_t i = 0u; ok && i < bi; ++i) ok = (fwrite(blobs[i], 1u, blob_sz[i], fp) == blob_sz[i]);
    if (fclose(fp) != 0) ok = false;
    for (size_t i = 0u; i < bi; ++i) free(blobs[i]);
    if (!ok) { fprintf(stderr, "Short write on %s\n", st_path); return 1; }

    FILE *cf = fopen(cfg_path, "wb");
    if (!cf) return 1;
    fprintf(cf, "{\"peft_type\":\"LORA\",\"r\":%u,\"lora_alpha\":%.1f,\"zero_b\":%s,\"seed\":%llu}\n",
            rank, (double)alpha, zero_b ? "true" : "false", (unsigned long long)seed);
    fclose(cf);

    printf("Generated synthetic PEFT LoRA adapter in %s (%zu modules, r=%u, alpha=%.1f, zero_b=%d)\n",
           out_dir, n_mod, rank, (double)alpha, zero_b ? 1 : 0);
    return 0;
}
