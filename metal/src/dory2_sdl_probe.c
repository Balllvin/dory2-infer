#pragma STDC FP_CONTRACT OFF

#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#ifndef DORY2_SDL_PROBE_NO_ACCELERATE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif
#else
#define _GNU_SOURCE 1
#endif

#include "dory2_sdl_probe.h"

#include <fcntl.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define D2_SDL_PROBE_NEON 1
#else
#define D2_SDL_PROBE_NEON 0
#endif

struct dory2_sdl_probe {
    dory2_d2sp_header_t hdr;
    uint32_t            in_dim;          /* 2 * rank + num_scalars */

    /* RMSNorm weights pre-folded into projections: proj_fused[r, h] = proj[r, h] * norm_w[h] */
    float              *proj_h13_fused;  /* [rank, hidden_size] row-major FP32 */
    float              *proj_h37_fused;  /* [rank, hidden_size] row-major FP32 */
    float              *mlp0_w;          /* [mlp_hidden, in_dim] row-major FP32 */
    float              *mlp0_b;          /* [mlp_hidden] FP32 */
    float              *mlp2_w;          /* [2, mlp_hidden] row-major FP32 */
    float               mlp2_b[2];       /* [2] FP32 */
};

static inline float sdl_f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | (0xFFu << 23) | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float sdl_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        float ez = expf(-x);
        return 1.0f / (1.0f + ez);
    }
    float ez = expf(x);
    return ez / (1.0f + ez);
}

static inline float sdl_silu_f32(float x) {
    return x * sdl_sigmoid_f32(x);
}

static inline float sdl_sum_sq_f32(const float *x, uint32_t n) {
#if D2_SDL_PROBE_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        float32x4_t v0 = vld1q_f32(x + i);
        float32x4_t v1 = vld1q_f32(x + i + 4u);
        float32x4_t v2 = vld1q_f32(x + i + 8u);
        float32x4_t v3 = vld1q_f32(x + i + 12u);
        acc0 = vaddq_f32(acc0, vmulq_f32(v0, v0));
        acc1 = vaddq_f32(acc1, vmulq_f32(v1, v1));
        acc2 = vaddq_f32(acc2, vmulq_f32(v2, v2));
        acc3 = vaddq_f32(acc3, vmulq_f32(v3, v3));
    }
    float32x4_t acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    float s = vaddvq_f32(acc);
    for (; i < n; ++i) s += x[i] * x[i];
    return s;
#else
    double s = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double v = (double)x[i];
        s += v * v;
    }
    return (float)s;
#endif
}

static inline float sdl_dot_f32(const float *a, const float *b, uint32_t n) {
#if D2_SDL_PROBE_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        float32x4_t a0 = vld1q_f32(a + i);
        float32x4_t b0 = vld1q_f32(b + i);
        float32x4_t a1 = vld1q_f32(a + i + 4u);
        float32x4_t b1 = vld1q_f32(b + i + 4u);
        acc0 = vaddq_f32(acc0, vmulq_f32(a0, b0));
        acc1 = vaddq_f32(acc1, vmulq_f32(a1, b1));
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) s += a[i] * b[i];
    return s;
#endif
}

static bool sdl_unpack_tensor_f32(const uint8_t **pp, const uint8_t *end,
                                  uint16_t dtype_code, size_t n_elems, float *dst) {
    size_t elem_sz = (dtype_code == DORY2_SDL_PROBE_DTYPE_FP32) ? 4u : 2u;
    if (n_elems > (size_t)(end - *pp) / elem_sz) return false;
    const uint8_t *p = *pp;
    if (dtype_code == DORY2_SDL_PROBE_DTYPE_FP32) {
        memcpy(dst, p, n_elems * 4u);
        for (size_t i = 0u; i < n_elems; ++i) {
            if (!isfinite(dst[i])) return false;
        }
    } else {
        for (size_t i = 0u; i < n_elems; ++i) {
            uint16_t h = 0u;
            memcpy(&h, p + i * 2u, 2u);
            float v = sdl_f16_bits_to_f32(h);
            if (!isfinite(v)) return false;
            dst[i] = v;
        }
    }
    *pp = p + n_elems * elem_sz;
    return true;
}

static dory2_status_t sdl_validate_header(const uint8_t *raw, size_t total_len,
                                          dory2_d2sp_header_t *out_hdr,
                                          uint64_t *out_expected_payload) {
    if (!raw || total_len < sizeof(dory2_d2sp_header_t)) return DORY2_ERR_FORMAT;

    dory2_d2sp_header_t h;
    memcpy(&h, raw, sizeof(h));

    if (memcmp(h.magic, DORY2_SDL_PROBE_MAGIC, 4u) != 0) return DORY2_ERR_FORMAT;
    if (h.version != DORY2_SDL_PROBE_VERSION) return DORY2_ERR_UNSUPPORTED;
    if (h.dtype_code != DORY2_SDL_PROBE_DTYPE_FP32 &&
        h.dtype_code != DORY2_SDL_PROBE_DTYPE_FP16) return DORY2_ERR_FORMAT;

    /* Fail-closed header Castagnoli CRC32C over bytes [0..60) */
    uint32_t actual_hdr_crc = dory2_crc32c(0u, raw, sizeof(dory2_d2sp_header_t) - 4u);
    if (actual_hdr_crc != h.crc32c_header) return DORY2_ERR_CHECKSUM;

    /* Validate dimensions and calibration scalars */
    if (h.hidden_size == 0u || h.hidden_size > DORY2_SDL_PROBE_MAX_HIDDEN) return DORY2_ERR_FORMAT;
    if (h.rank == 0u || h.rank > DORY2_SDL_PROBE_MAX_RANK) return DORY2_ERR_FORMAT;
    if (h.mlp_hidden == 0u || h.mlp_hidden > DORY2_SDL_PROBE_MAX_MLP_HIDDEN) return DORY2_ERR_FORMAT;
    if (h.num_scalars != DORY2_SDL_PROBE_NUM_SCALARS) return DORY2_ERR_FORMAT;
    if (!isfinite(h.eps) || h.eps <= 0.0f) return DORY2_ERR_FORMAT;
    if (!isfinite(h.tau_1) || !isfinite(h.tau_2) || !isfinite(h.alpha)) return DORY2_ERR_FORMAT;

    /* Exact overflow-safe payload byte calculation matching D2SP_TENSOR_ORDER */
    uint64_t H = (uint64_t)h.hidden_size;
    uint64_t R = (uint64_t)h.rank;
    uint64_t M = (uint64_t)h.mlp_hidden;
    uint64_t S = (uint64_t)h.num_scalars;
    uint64_t in_dim = 2ULL * R + S;
    uint64_t n_elems = H + R * H
                     + H + R * H
                     + M * in_dim + M
                     + 2ULL * M + 2ULL;
    uint64_t elem_sz = (h.dtype_code == DORY2_SDL_PROBE_DTYPE_FP32) ? 4ULL : 2ULL;
    uint64_t expected_bytes = n_elems * elem_sz;

    if ((uint64_t)h.payload_bytes != expected_bytes) return DORY2_ERR_FORMAT;
    if ((uint64_t)total_len != (uint64_t)sizeof(dory2_d2sp_header_t) + expected_bytes) {
        return DORY2_ERR_FORMAT;
    }

    /* Fail-closed payload Castagnoli CRC32C over bytes [64..64+payload_bytes) */
    const uint8_t *payload = raw + sizeof(dory2_d2sp_header_t);
    uint32_t actual_pay_crc = dory2_crc32c(0u, payload, (size_t)expected_bytes);
    if (actual_pay_crc != h.crc32c_payload) return DORY2_ERR_CHECKSUM;

    if (out_hdr) *out_hdr = h;
    if (out_expected_payload) *out_expected_payload = expected_bytes;
    return DORY2_OK;
}

dory2_status_t dory2_sdl_probe_load_mem(dory2_sdl_probe_t **out, const void *buf, size_t len) {
    if (!out || !buf) return DORY2_ERR_INVALID_ARG;
    *out = NULL;

    const uint8_t *raw = (const uint8_t *)buf;
    dory2_d2sp_header_t hdr;
    uint64_t payload_bytes = 0u;
    dory2_status_t st = sdl_validate_header(raw, len, &hdr, &payload_bytes);
    if (st != DORY2_OK) return st;

    const size_t H = (size_t)hdr.hidden_size;
    const size_t R = (size_t)hdr.rank;
    const size_t M = (size_t)hdr.mlp_hidden;
    const size_t in_dim = 2u * R + (size_t)hdr.num_scalars;

    dory2_sdl_probe_t *p = (dory2_sdl_probe_t *)calloc(1u, sizeof(*p));
    if (!p) return DORY2_ERR_NOMEM;
    p->hdr = hdr;
    p->in_dim = (uint32_t)in_dim;

    float *norm_tmp = (float *)malloc(H * sizeof(float));
    p->proj_h13_fused = (float *)malloc(R * H * sizeof(float));
    p->proj_h37_fused = (float *)malloc(R * H * sizeof(float));
    p->mlp0_w         = (float *)malloc(M * in_dim * sizeof(float));
    p->mlp0_b         = (float *)malloc(M * sizeof(float));
    p->mlp2_w         = (float *)malloc(2u * M * sizeof(float));
    if (!norm_tmp || !p->proj_h13_fused || !p->proj_h37_fused ||
        !p->mlp0_w || !p->mlp0_b || !p->mlp2_w) {
        free(norm_tmp);
        dory2_sdl_probe_free(p);
        return DORY2_ERR_NOMEM;
    }

    const uint8_t *cur = raw + sizeof(dory2_d2sp_header_t);
    const uint8_t *end = cur + (size_t)payload_bytes;
    bool ok = true;

    /* 1. norm_h13_weight [H] + proj_h13.weight [R, H] -> pre-fold norm_h13 into proj_h13 */
    ok = ok && sdl_unpack_tensor_f32(&cur, end, hdr.dtype_code, H, norm_tmp);
    ok = ok && sdl_unpack_tensor_f32(&cur, end, hdr.dtype_code, R * H, p->proj_h13_fused);
    if (ok) {
        for (size_t r = 0u; r < R; ++r) {
            float *row = p->proj_h13_fused + r * H;
            for (size_t j = 0u; j < H; ++j) {
                row[j] = row[j] * norm_tmp[j];
                if (!isfinite(row[j])) { ok = false; break; }
            }
            if (!ok) break;
        }
    }

    /* 2. norm_h37_weight [H] + proj_h37.weight [R, H] -> pre-fold norm_h37 into proj_h37 */
    ok = ok && sdl_unpack_tensor_f32(&cur, end, hdr.dtype_code, H, norm_tmp);
    ok = ok && sdl_unpack_tensor_f32(&cur, end, hdr.dtype_code, R * H, p->proj_h37_fused);
    if (ok) {
        for (size_t r = 0u; r < R; ++r) {
            float *row = p->proj_h37_fused + r * H;
            for (size_t j = 0u; j < H; ++j) {
                row[j] = row[j] * norm_tmp[j];
                if (!isfinite(row[j])) { ok = false; break; }
            }
            if (!ok) break;
        }
    }

    /* 3. mlp.0.weight [M, in_dim], mlp.0.bias [M], mlp.2.weight [2, M], mlp.2.bias [2] */
    ok = ok && sdl_unpack_tensor_f32(&cur, end, hdr.dtype_code, M * in_dim, p->mlp0_w);
    ok = ok && sdl_unpack_tensor_f32(&cur, end, hdr.dtype_code, M, p->mlp0_b);
    ok = ok && sdl_unpack_tensor_f32(&cur, end, hdr.dtype_code, 2u * M, p->mlp2_w);
    ok = ok && sdl_unpack_tensor_f32(&cur, end, hdr.dtype_code, 2u, p->mlp2_b);
    ok = ok && (cur == end);

    free(norm_tmp);
    if (!ok) {
        dory2_sdl_probe_free(p);
        return DORY2_ERR_FORMAT;
    }

    *out = p;
    return DORY2_OK;
}

dory2_status_t dory2_sdl_probe_load(dory2_sdl_probe_t **out, const char *path) {
    if (!out || !path || !path[0]) return DORY2_ERR_INVALID_ARG;
    *out = NULL;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return DORY2_ERR_NOT_FOUND;

    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < (off_t)sizeof(dory2_d2sp_header_t)) {
        close(fd);
        return DORY2_ERR_FORMAT;
    }
    size_t fsz = (size_t)sb.st_size;
    void *mapped = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return DORY2_ERR_IO;

    dory2_status_t st = dory2_sdl_probe_load_mem(out, mapped, fsz);
    munmap(mapped, fsz);
    return st;
}

void dory2_sdl_probe_free(dory2_sdl_probe_t *p) {
    if (!p) return;
    free(p->proj_h13_fused);
    free(p->proj_h37_fused);
    free(p->mlp0_w);
    free(p->mlp0_b);
    free(p->mlp2_w);
    free(p);
}

const dory2_d2sp_header_t *dory2_sdl_probe_header(const dory2_sdl_probe_t *p) {
    return p ? &p->hdr : NULL;
}

bool dory2_sdl_probe_is_certified(const dory2_sdl_probe_t *p) {
    return p ? ((p->hdr.flags & DORY2_SDL_PROBE_FLAG_CERTIFIED) != 0u) : false;
}

float dory2_sdl_probe_tau_1(const dory2_sdl_probe_t *p) {
    return p ? p->hdr.tau_1 : 0.0f;
}

float dory2_sdl_probe_tau_2(const dory2_sdl_probe_t *p) {
    return p ? p->hdr.tau_2 : 0.0f;
}

float dory2_sdl_probe_alpha(const dory2_sdl_probe_t *p) {
    return p ? p->hdr.alpha : 0.0f;
}

dory2_status_t dory2_sdl_probe_eval(
    const dory2_sdl_probe_t *p,
    const float             *h_l13,
    const float             *h_l37,
    const float              scalars[DORY2_SDL_PROBE_NUM_SCALARS],
    float                   *out_p_gt1,
    float                   *out_p_eq4)
{
    if (!p || !h_l13 || !h_l37 || !scalars || !out_p_gt1 || !out_p_eq4) {
        return DORY2_ERR_INVALID_ARG;
    }

    const uint32_t H = p->hdr.hidden_size;
    const uint32_t R = p->hdr.rank;
    const uint32_t M = p->hdr.mlp_hidden;
    const uint32_t in_dim = p->in_dim;

    /* Stack-allocated feature & hidden buffers (zero heap allocation, thread-safe) */
    float feat[2u * DORY2_SDL_PROBE_MAX_RANK + DORY2_SDL_PROBE_NUM_SCALARS];
    float hidden[DORY2_SDL_PROBE_MAX_MLP_HIDDEN];

    /* 1. Dual-tap RMSNorm + Rank-R projection (pre-folded norm weight, scalar rstd) */
    const float inv_h = 1.0f / (float)H;
    const float rstd_13 = 1.0f / sqrtf(sdl_sum_sq_f32(h_l13, H) * inv_h + p->hdr.eps);
    const float rstd_37 = 1.0f / sqrtf(sdl_sum_sq_f32(h_l37, H) * inv_h + p->hdr.eps);

#if defined(__APPLE__) && !defined(DORY2_SDL_PROBE_NO_ACCELERATE)
    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)R, (int)H,
                rstd_13, p->proj_h13_fused, (int)H, h_l13, 1, 0.0f, feat, 1);
    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)R, (int)H,
                rstd_37, p->proj_h37_fused, (int)H, h_l37, 1, 0.0f, feat + R, 1);
#else
    for (uint32_t r = 0u; r < R; ++r) {
        feat[r]     = rstd_13 * sdl_dot_f32(p->proj_h13_fused + (size_t)r * H, h_l13, H);
        feat[R + r] = rstd_37 * sdl_dot_f32(p->proj_h37_fused + (size_t)r * H, h_l37, H);
    }
#endif

    /* 2. Concatenate 10 online scalars */
    memcpy(feat + 2u * R, scalars, DORY2_SDL_PROBE_NUM_SCALARS * sizeof(float));

    /* 3. MLP Layer 0 + SiLU: [in_dim] -> [M] */
    for (uint32_t m = 0u; m < M; ++m) {
        float acc = p->mlp0_b[m] + sdl_dot_f32(p->mlp0_w + (size_t)m * in_dim, feat, in_dim);
        hidden[m] = sdl_silu_f32(acc);
    }

    /* 4. MLP Layer 2 + Sigmoid: [M] -> [2] -> (p_gt1, p_eq4) */
    float z0 = p->mlp2_b[0] + sdl_dot_f32(p->mlp2_w, hidden, M);
    float z1 = p->mlp2_b[1] + sdl_dot_f32(p->mlp2_w + M, hidden, M);
    *out_p_gt1 = sdl_sigmoid_f32(z0);
    *out_p_eq4 = sdl_sigmoid_f32(z1);
    return DORY2_OK;
}

dory2_status_t dory2_sdl_probe_eval_batch(
    const dory2_sdl_probe_t *p,
    const float             *h_l13,
    const float             *h_l37,
    const float             *scalars,
    uint32_t                 n_tokens,
    float                   *out_p_gt1,
    float                   *out_p_eq4)
{
    if (!p || !h_l13 || !h_l37 || !scalars || !out_p_gt1 || !out_p_eq4) {
        return DORY2_ERR_INVALID_ARG;
    }
    const size_t H = (size_t)p->hdr.hidden_size;
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        dory2_status_t st = dory2_sdl_probe_eval(
            p,
            h_l13 + (size_t)t * H,
            h_l37 + (size_t)t * H,
            scalars + (size_t)t * DORY2_SDL_PROBE_NUM_SCALARS,
            &out_p_gt1[t],
            &out_p_eq4[t]);
        if (st != DORY2_OK) return st;
    }
    return DORY2_OK;
}

bool dory2_sdl_parse_mode(const char *s, dory2_sdl_mode_t *out) {
    if (!s || !out) return false;
    if (strcmp(s, "off") == 0 || strcmp(s, "none") == 0) {
        *out = DORY2_SDL_OFF;
        return true;
    }
    if (strcmp(s, "hybrid_k2") == 0 || strcmp(s, "mode_c_k2") == 0) {
        *out = DORY2_SDL_HYBRID_K2;
        return true;
    }
    if (strcmp(s, "hybrid_k1") == 0 || strcmp(s, "mode_b") == 0) {
        *out = DORY2_SDL_HYBRID_K1;
        return true;
    }
    return false;
}

const char *dory2_sdl_mode_name(dory2_sdl_mode_t mode) {
    switch (mode) {
        case DORY2_SDL_HYBRID_K2: return "hybrid_k2";
        case DORY2_SDL_HYBRID_K1: return "hybrid_k1";
        default:                  return "off";
    }
}

void dory2_sdl_slot_init(dory2_sdl_slot_state_t *st, dory2_sdl_mode_t mode, dory2_token_t think_close_id) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->mode = mode;
    st->think_close_id = think_close_id;
    st->grace_tokens = (mode == DORY2_SDL_HYBRID_K1) ? DORY2_SDL_HYBRID_K1_GRACE_TOKENS : 0u;
}

uint32_t dory2_sdl_slot_on_token(dory2_sdl_slot_state_t *st, dory2_token_t tok, uint32_t *cur_loops) {
    if (!st || !cur_loops || st->mode == DORY2_SDL_OFF) return 0u;

    const uint32_t k_used = *cur_loops;
    st->sum_k += (uint64_t)k_used;

    if (!st->think_closed) {
        st->think_tokens++;
        if (tok == st->think_close_id) {
            st->think_closed = true;
            if (!st->deescalated && k_used == 4u) {
                if (st->mode == DORY2_SDL_HYBRID_K2) {
                    st->deescalated = true;
                    st->deescalations++;
                    *cur_loops = 2u;
                    return 2u;
                }
                if (st->mode == DORY2_SDL_HYBRID_K1) {
                    if (st->grace_tokens == 0u) {
                        st->deescalated = true;
                        st->deescalations++;
                        *cur_loops = 1u;
                        return 1u;
                    }
                    st->grace_rem = st->grace_tokens;
                }
            }
        }
        return 0u;
    }

    st->answer_tokens++;
    if (!st->deescalated && st->mode == DORY2_SDL_HYBRID_K1 && k_used == 4u && st->grace_rem > 0u) {
        st->grace_rem--;
        if (st->grace_rem == 0u) {
            st->deescalated = true;
            st->deescalations++;
            *cur_loops = 1u;
            return 1u;
        }
    }
    return 0u;
}

void dory2_sdl_slot_fill_stats(const dory2_sdl_slot_state_t *st, dory2_gen_stats_t *out_stats) {
    if (!st || !out_stats || st->mode == DORY2_SDL_OFF) return;
    out_stats->sdl_mode          = (uint32_t)st->mode;
    out_stats->sdl_deescalations = st->deescalations;
    out_stats->sdl_think_tokens  = st->think_tokens;
    out_stats->sdl_answer_tokens = st->answer_tokens;
    out_stats->sdl_sum_k         = st->sum_k;
}
