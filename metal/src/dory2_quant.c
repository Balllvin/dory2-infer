#include "dory2_quant.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct dtype_meta { const char *name; uint32_t block_size; size_t type_size; } dtype_meta_t;

static const dtype_meta_t k_dt[DORY2_TYPE_COUNT] = {
    [DORY2_TYPE_F32]      = { "F32",      1u,   4u   },
    [DORY2_TYPE_F16]      = { "F16",      1u,   2u   },
    [DORY2_TYPE_Q4_0]     = { "Q4_0",     32u,  18u  },
    [DORY2_TYPE_Q4_1]     = { "Q4_1",     32u,  20u  },
    [DORY2_TYPE_Q5_0]     = { "Q5_0",     32u,  22u  },
    [DORY2_TYPE_Q5_1]     = { "Q5_1",     32u,  24u  },
    [DORY2_TYPE_Q8_0]     = { "Q8_0",     32u,  34u  },
    [DORY2_TYPE_Q8_1]     = { "Q8_1",     32u,  36u  },
    [DORY2_TYPE_Q2_K]     = { "Q2_K",     256u, 84u  },
    [DORY2_TYPE_Q3_K]     = { "Q3_K",     256u, 110u },
    [DORY2_TYPE_Q4_K]     = { "Q4_K",     256u, 144u },
    [DORY2_TYPE_Q5_K]     = { "Q5_K",     256u, 176u },
    [DORY2_TYPE_Q6_K]     = { "Q6_K",     256u, 210u },
    [DORY2_TYPE_Q8_K]     = { "Q8_K",     256u, 292u },
    [DORY2_TYPE_I8]       = { "I8",       1u,   1u   },
    [DORY2_TYPE_I16]      = { "I16",      1u,   2u   },
    [DORY2_TYPE_I32]      = { "I32",      1u,   4u   },
    [DORY2_TYPE_I64]      = { "I64",      1u,   8u   },
    [DORY2_TYPE_F64]      = { "F64",      1u,   8u   },
    [DORY2_TYPE_BF16]     = { "BF16",     1u,   2u   },
    [DORY2_TYPE_NVFP4]    = { "NVFP4",    16u,  9u   },
    [DORY2_TYPE_KV_FP16]  = { "KV_FP16",  1u,   2u   },
    [DORY2_TYPE_KV_Q8_0]  = { "KV_Q8_0",  32u,  34u  },
    [DORY2_TYPE_KV_Q4_0]  = { "KV_Q4_0",  32u,  18u  },
    [DORY2_TYPE_MXFP8]    = { "MXFP8",    32u,  33u  },
    [DORY2_TYPE_F8_E4M3]  = { "F8_E4M3",  1u,   1u   },
    [DORY2_TYPE_KV_NVFP4] = { "KV_NVFP4", 16u,  9u   },
};

const char *dory2_dtype_name(dory2_dtype_t dt) {
    if ((uint32_t)dt >= (uint32_t)DORY2_TYPE_COUNT || !k_dt[dt].name) return "UNKNOWN";
    return k_dt[dt].name;
}
uint32_t dory2_dtype_block_size(dory2_dtype_t dt) {
    return ((uint32_t)dt < (uint32_t)DORY2_TYPE_COUNT) ? k_dt[dt].block_size : 0u;
}
size_t dory2_dtype_type_size(dory2_dtype_t dt) {
    return ((uint32_t)dt < (uint32_t)DORY2_TYPE_COUNT) ? k_dt[dt].type_size : 0u;
}
size_t dory2_dtype_row_bytes(dory2_dtype_t dt, uint64_t ne0) {
    uint32_t bs = dory2_dtype_block_size(dt);
    size_t   sz = dory2_dtype_type_size(dt);
    if (bs == 0u || sz == 0u || (ne0 % (uint64_t)bs) != 0u) return 0u;
    uint64_t nb = ne0 / (uint64_t)bs;
    if (nb > (uint64_t)(SIZE_MAX / sz)) return 0u;
    return (size_t)nb * sz;
}

float dory2_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp == 0u) {
        if (mant == 0u) u = sign;
        else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out; memcpy(&out, &u, sizeof(out)); return out;
}

uint16_t dory2_f32_to_f16(float f) {
    uint32_t u; memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        int shift = 14 - exp;
        uint32_t half_m = mant >> shift;
        uint32_t rem    = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_m & 1u))) ++half_m;
        return (uint16_t)(sign | half_m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t half_m = mant >> 13;
    uint32_t rem    = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        ++half_m;
        if (half_m >= 0x0400u) {
            half_m = 0u; ++exp;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | half_m);
}

float dory2_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float out; memcpy(&out, &u, sizeof(out)); return out;
}

uint16_t dory2_f32_to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding) >> 16);
}

float dory2_e4m3_to_f32(uint8_t v) {
    uint32_t sign = (v & 0x80u) ? 1u : 0u;
    uint32_t exp  = (v >> 3) & 0x0Fu;
    uint32_t mant = v & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) return NAN;
    float mag;
    if (exp == 0u) mag = ldexpf((float)mant, -9);
    else           mag = ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
    return sign ? -mag : mag;
}

uint8_t dory2_f32_to_e4m3(float f) {
    if (isnan(f)) return 0x7Fu;
    uint8_t sign = signbit(f) ? 0x80u : 0x00u;
    float a = fabsf(f);
    if (a == 0.0f) return sign;
    if (a >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    /* Subnormal range: < 2^-6 = 0.015625, step 2^-9 */
    if (a < 0.015625f) {
        int m = (int)lrintf(a * 512.0f);
        if (m < 0) m = 0;
        if (m > 7) m = 7;
        return (uint8_t)(sign | (uint8_t)m);
    }
    int e = 0;
    float frac = frexpf(a, &e); /* a = frac * 2^e, 0.5 <= frac < 1 */
    int exp_unb = e - 1;
    int exp_b = exp_unb + 7;
    if (exp_b <= 0) {
        int m = (int)lrintf(a * 512.0f);
        if (m > 7) m = 7;
        return (uint8_t)(sign | (uint8_t)m);
    }
    int m = (int)lrintf((frac * 2.0f - 1.0f) * 8.0f);
    if (m >= 8) { m = 0; ++exp_b; }
    if (exp_b >= 15 && m >= 7) { exp_b = 15; m = 6; }
    if (exp_b > 15) { exp_b = 15; m = 6; }
    return (uint8_t)(sign | ((uint8_t)exp_b << 3) | (uint8_t)m);
}

float dory2_e8m0_to_f32(uint8_t v) {
    if (v == 0xFFu) return NAN;
    return ldexpf(1.0f, (int)v - 127);
}

float dory2_e2m1_to_f32(uint8_t code4) {
    static const float k_lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return k_lut[code4 & 0x0Fu];
}

static uint8_t encode_e2m1(float x) {
    static const float k_pos[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    uint8_t sign = signbit(x) ? 0x08u : 0x00u;
    float a = fabsf(x);
    uint8_t best = 0u;
    float bd = fabsf(a - k_pos[0]);
    for (uint8_t i = 1u; i < 8u; ++i) {
        float d = fabsf(a - k_pos[i]);
        if (d < bd) { bd = d; best = i; }
    }
    return (uint8_t)(sign | best);
}

dory2_status_t dory2_dequant_nvfp4_row(const uint8_t *packed, const uint8_t *scales_e4m3, float ws2, uint32_t n, float *dst) {
    if (!packed || !scales_e4m3 || !dst || (n % 16u) != 0u) return DORY2_ERR_INVALID_ARG;
    uint32_t ng = n / 16u;
    for (uint32_t g = 0u; g < ng; ++g) {
        float sc = dory2_e4m3_to_f32(scales_e4m3[g]) * ws2;
        const uint8_t *pb = packed + g * 8u;
        float *out = dst + g * 16u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            out[2u * i + 0u] = dory2_e2m1_to_f32(pb[i] & 0x0Fu) * sc;
            out[2u * i + 1u] = dory2_e2m1_to_f32(pb[i] >> 4) * sc;
        }
    }
    return DORY2_OK;
}

dory2_status_t dory2_dequant_mxfp8_row(const uint8_t *weights_e4m3, const uint8_t *scales_e8m0, uint32_t n, float *dst) {
    if (!weights_e4m3 || !scales_e8m0 || !dst || (n % 32u) != 0u) return DORY2_ERR_INVALID_ARG;
    uint32_t ng = n / 32u;
    for (uint32_t g = 0u; g < ng; ++g) {
        float sc = dory2_e8m0_to_f32(scales_e8m0[g]);
        for (uint32_t i = 0u; i < 32u; ++i) {
            dst[g * 32u + i] = dory2_e4m3_to_f32(weights_e4m3[g * 32u + i]) * sc;
        }
    }
    return DORY2_OK;
}

dory2_status_t dory2_quantize_nvfp4_row(const float *src, uint32_t n, float ws2, uint8_t *dst_packed, uint8_t *dst_scales_e4m3) {
    if (!src || !dst_packed || !dst_scales_e4m3 || (n % 16u) != 0u || ws2 <= 0.0f) return DORY2_ERR_INVALID_ARG;
    uint32_t ng = n / 16u;
    for (uint32_t g = 0u; g < ng; ++g) {
        const float *x = src + g * 16u;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 16u; ++i) { float a = fabsf(x[i]); if (a > amax) amax = a; }
        uint8_t sb = dory2_f32_to_e4m3(amax / (6.0f * ws2));
        float sc = dory2_e4m3_to_f32(sb) * ws2;
        float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        dst_scales_e4m3[g] = sb;
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint8_t lo = encode_e2m1(x[2u * i + 0u] * isc);
            uint8_t hi = encode_e2m1(x[2u * i + 1u] * isc);
            dst_packed[g * 8u + i] = (uint8_t)(lo | (hi << 4));
        }
    }
    return DORY2_OK;
}

static inline uint16_t r16_le(const uint8_t *p) { uint16_t v = 0; memcpy(&v, p, 2); return v; }

static void k4_sc_min(const uint8_t *sc12, int is, uint32_t *sc, uint32_t *mn) {
    if (is < 4) { *sc = sc12[is] & 63u; *mn = sc12[is + 4] & 63u; }
    else {
        int k = is - 4;
        *sc = (sc12[is + 4] & 0x0Fu) | ((uint32_t)(sc12[k] >> 6) << 4);
        *mn = (sc12[is + 4] >> 4)    | ((uint32_t)(sc12[is] >> 6) << 4);
    }
}

void dory2_dequant_q4_0_block(const dory2_block_q4_0_t *b, float out[32]) {
    float d = dory2_f16_to_f32(b->d);
    for (int i = 0; i < 16; ++i) {
        out[i]      = d * (float)((int)(b->qs[i] & 0x0Fu) - 8);
        out[i + 16] = d * (float)((int)(b->qs[i] >> 4) - 8);
    }
}

void dory2_dequant_q4_1_block(const uint8_t raw[20], float out[32]) {
    float d = dory2_f16_to_f32(r16_le(raw + 0));
    float m = dory2_f16_to_f32(r16_le(raw + 2));
    const uint8_t *qs = raw + 4;
    for (int i = 0; i < 16; ++i) {
        out[i]      = d * (float)(qs[i] & 0x0Fu) + m;
        out[i + 16] = d * (float)(qs[i] >> 4) + m;
    }
}

void dory2_dequant_q8_0_block(const dory2_block_q8_0_t *b, float out[32]) {
    float d = dory2_f16_to_f32(b->d);
    for (int i = 0; i < 32; ++i) out[i] = d * (float)b->qs[i];
}

void dory2_dequant_q2_k_block(const uint8_t raw[84], float out[256]) {
    const uint8_t *scales = raw;
    const uint8_t *qs = raw + 16;
    float d  = dory2_f16_to_f32(r16_le(raw + 80));
    float dm = dory2_f16_to_f32(r16_le(raw + 82));
    int is = 0, oi = 0;
    for (int n = 0; n < 256; n += 128) {
        const uint8_t *q = qs + (n / 4);
        uint32_t shift = 0u;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            float dl = d * (float)(sc & 0x0Fu), ml = dm * (float)(sc >> 4);
            for (int l = 0; l < 16; ++l) out[oi++] = dl * (float)((int8_t)((q[l] >> shift) & 3u)) - ml;
            sc = scales[is++];
            dl = d * (float)(sc & 0x0Fu); ml = dm * (float)(sc >> 4);
            for (int l = 0; l < 16; ++l) out[oi++] = dl * (float)((int8_t)((q[l + 16] >> shift) & 3u)) - ml;
            shift += 2u;
        }
    }
}

void dory2_dequant_q3_k_block(const uint8_t raw[110], float out[256]) {
    const uint8_t *hmask = raw;
    const uint8_t *qs = raw + 32;
    const uint8_t *scales_raw = raw + 96;
    float d_all = dory2_f16_to_f32(r16_le(raw + 108));
    uint32_t aux[4];
    memcpy(aux, scales_raw, 12u);
    uint32_t tmp = aux[2];
    uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    int8_t scales[16];
    memcpy(scales, aux, 16u);
    uint8_t m = 1u;
    int is = 0, oi = 0;
    for (int n = 0; n < 256; n += 128) {
        const uint8_t *q = qs + (n / 4);
        uint32_t shift = 0u;
        for (int j = 0; j < 4; ++j) {
            float dl = d_all * (float)(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                int8_t qv = (int8_t)(((q[l] >> shift) & 3u) - ((hmask[l] & m) ? 0 : 4));
                out[oi++] = dl * (float)qv;
            }
            dl = d_all * (float)(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                int8_t qv = (int8_t)(((q[l + 16] >> shift) & 3u) - ((hmask[l + 16] & m) ? 0 : 4));
                out[oi++] = dl * (float)qv;
            }
            shift += 2u; m <<= 1;
        }
    }
}

void dory2_dequant_q4_k_block(const dory2_block_q4_k_t *b, float out[256]) {
    float d = dory2_f16_to_f32(b->d), dm = dory2_f16_to_f32(b->dmin);
    for (int pair = 0; pair < 4; ++pair) {
        uint32_t s0, m0, s1, m1;
        k4_sc_min(b->scales, 2 * pair, &s0, &m0);
        k4_sc_min(b->scales, 2 * pair + 1, &s1, &m1);
        const uint8_t *qs = b->qs + pair * 32;
        for (int l = 0; l < 32; ++l) {
            out[pair * 64 + l]      = d * (float)s0 * (float)(qs[l] & 0x0Fu) - dm * (float)m0;
            out[pair * 64 + l + 32] = d * (float)s1 * (float)(qs[l] >> 4)    - dm * (float)m1;
        }
    }
}

void dory2_dequant_q5_k_block(const dory2_block_q5_k_t *b, float out[256]) {
    float d = dory2_f16_to_f32(b->d), dm = dory2_f16_to_f32(b->dmin);
    for (int pair = 0; pair < 4; ++pair) {
        uint32_t s0, m0, s1, m1;
        k4_sc_min(b->scales, 2 * pair, &s0, &m0);
        k4_sc_min(b->scales, 2 * pair + 1, &s1, &m1);
        const uint8_t *qs = b->qs + pair * 32;
        uint32_t sh0 = (uint32_t)(2 * pair), sh1 = sh0 + 1u;
        for (int l = 0; l < 32; ++l) {
            uint32_t q0 = (qs[l] & 0x0Fu) | (((uint32_t)(b->qh[l] >> sh0) & 1u) << 4);
            uint32_t q1 = (qs[l] >> 4)    | (((uint32_t)(b->qh[l] >> sh1) & 1u) << 4);
            out[pair * 64 + l]      = d * (float)s0 * (float)q0 - dm * (float)m0;
            out[pair * 64 + l + 32] = d * (float)s1 * (float)q1 - dm * (float)m1;
        }
    }
}

void dory2_dequant_q6_k_block(const dory2_block_q6_k_t *b, float out[256]) {
    float d = dory2_f16_to_f32(b->d);
    for (int n = 0; n < 256; n += 128) {
        const uint8_t *ql = b->ql + (n / 2);
        const uint8_t *qh = b->qh + (n / 4);
        const int8_t  *sc = b->scales + (n / 16);
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            int8_t q1 = (int8_t)(((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32);
            int8_t q2 = (int8_t)(((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32);
            int8_t q3 = (int8_t)(((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32);
            int8_t q4 = (int8_t)(((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32);
            out[n + l +  0] = d * (float)sc[is + 0] * (float)q1;
            out[n + l + 32] = d * (float)sc[is + 2] * (float)q2;
            out[n + l + 64] = d * (float)sc[is + 4] * (float)q3;
            out[n + l + 96] = d * (float)sc[is + 6] * (float)q4;
        }
    }
}

dory2_status_t dory2_quantize_q8_0(const float *src, uint32_t n, dory2_block_q8_0_t *dst) {
    if (!src || !dst || (n % 32u) != 0u) return DORY2_ERR_INVALID_ARG;
    for (uint32_t bi = 0u; bi < n / 32u; ++bi) {
        const float *x = src + bi * 32u;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) { float a = fabsf(x[i]); if (a > amax) amax = a; }
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst[bi].d = dory2_f32_to_f16(d);
        for (int i = 0; i < 32; ++i) {
            int q = (int)lrintf(x[i] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[bi].qs[i] = (int8_t)q;
        }
    }
    return DORY2_OK;
}

dory2_status_t dory2_quantize_q4_0(const float *src, uint32_t n, dory2_block_q4_0_t *dst) {
    if (!src || !dst || (n % 32u) != 0u) return DORY2_ERR_INVALID_ARG;
    for (uint32_t bi = 0u; bi < n / 32u; ++bi) {
        const float *x = src + bi * 32u;
        float maxv = 0.0f, amax = 0.0f;
        for (int i = 0; i < 32; ++i) { float a = fabsf(x[i]); if (a > amax) { amax = a; maxv = x[i]; } }
        float d = maxv / -8.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst[bi].d = dory2_f32_to_f16(d);
        for (int i = 0; i < 16; ++i) {
            int q0 = (int)floorf(x[i] * id + 8.5f);
            int q1 = (int)floorf(x[i + 16] * id + 8.5f);
            if (q0 < 0) q0 = 0;
            if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0;
            if (q1 > 15) q1 = 15;
            dst[bi].qs[i] = (uint8_t)(q0 | (q1 << 4));
        }
    }
    return DORY2_OK;
}

dory2_status_t dory2_dequant_row(dory2_dtype_t dt, const void *src, uint32_t n, float *dst) {
    if (!src || !dst) return DORY2_ERR_INVALID_ARG;
    const uint8_t *p = (const uint8_t *)src;
    switch (dt) {
        case DORY2_TYPE_F32:  memcpy(dst, src, (size_t)n * 4u); return DORY2_OK;
        case DORY2_TYPE_F16:  for (uint32_t i = 0u; i < n; ++i) dst[i] = dory2_f16_to_f32(r16_le(p + i * 2u)); return DORY2_OK;
        case DORY2_TYPE_BF16: for (uint32_t i = 0u; i < n; ++i) dst[i] = dory2_bf16_to_f32(r16_le(p + i * 2u)); return DORY2_OK;
        case DORY2_TYPE_F8_E4M3: for (uint32_t i = 0u; i < n; ++i) dst[i] = dory2_e4m3_to_f32(p[i]); return DORY2_OK;
        case DORY2_TYPE_Q4_0:
            if (n % 32u) return DORY2_ERR_INVALID_ARG;
            for (uint32_t bi = 0u; bi < n / 32u; ++bi) {
                dory2_block_q4_0_t b; memcpy(&b, p + bi * 18u, sizeof(b));
                dory2_dequant_q4_0_block(&b, dst + bi * 32u);
            }
            return DORY2_OK;
        case DORY2_TYPE_Q4_1:
            if (n % 32u) return DORY2_ERR_INVALID_ARG;
            for (uint32_t bi = 0u; bi < n / 32u; ++bi) dory2_dequant_q4_1_block(p + bi * 20u, dst + bi * 32u);
            return DORY2_OK;
        case DORY2_TYPE_Q8_0:
            if (n % 32u) return DORY2_ERR_INVALID_ARG;
            for (uint32_t bi = 0u; bi < n / 32u; ++bi) {
                dory2_block_q8_0_t b; memcpy(&b, p + bi * 34u, sizeof(b));
                dory2_dequant_q8_0_block(&b, dst + bi * 32u);
            }
            return DORY2_OK;
        case DORY2_TYPE_Q2_K:
            if (n % 256u) return DORY2_ERR_INVALID_ARG;
            for (uint32_t bi = 0u; bi < n / 256u; ++bi) dory2_dequant_q2_k_block(p + bi * 84u, dst + bi * 256u);
            return DORY2_OK;
        case DORY2_TYPE_Q3_K:
            if (n % 256u) return DORY2_ERR_INVALID_ARG;
            for (uint32_t bi = 0u; bi < n / 256u; ++bi) dory2_dequant_q3_k_block(p + bi * 110u, dst + bi * 256u);
            return DORY2_OK;
        case DORY2_TYPE_Q4_K:
            if (n % 256u) return DORY2_ERR_INVALID_ARG;
            for (uint32_t bi = 0u; bi < n / 256u; ++bi) {
                dory2_block_q4_k_t b; memcpy(&b, p + bi * 144u, sizeof(b));
                dory2_dequant_q4_k_block(&b, dst + bi * 256u);
            }
            return DORY2_OK;
        case DORY2_TYPE_Q5_K:
            if (n % 256u) return DORY2_ERR_INVALID_ARG;
            for (uint32_t bi = 0u; bi < n / 256u; ++bi) {
                dory2_block_q5_k_t b; memcpy(&b, p + bi * 176u, sizeof(b));
                dory2_dequant_q5_k_block(&b, dst + bi * 256u);
            }
            return DORY2_OK;
        case DORY2_TYPE_Q6_K:
            if (n % 256u) return DORY2_ERR_INVALID_ARG;
            for (uint32_t bi = 0u; bi < n / 256u; ++bi) {
                dory2_block_q6_k_t b; memcpy(&b, p + bi * 210u, sizeof(b));
                dory2_dequant_q6_k_block(&b, dst + bi * 256u);
            }
            return DORY2_OK;
        default: return DORY2_ERR_UNSUPPORTED;
    }
}

static bool is_pow2(uint32_t x) { return x > 0u && (x & (x - 1u)) == 0u; }

dory2_status_t dory2_kv_rot_init(dory2_kv_rot_t *rot, uint32_t head_dim, uint64_t seed, bool enabled) {
    if (!rot) return DORY2_ERR_INVALID_ARG;
    memset(rot, 0, sizeof(*rot));
    rot->enabled = enabled; rot->head_dim = head_dim; rot->seed = seed;
    if (!enabled) return DORY2_OK;
    if (!is_pow2(head_dim)) return DORY2_ERR_INVALID_ARG;
    if (seed != 0u) {
        rot->signs = (float *)malloc((size_t)head_dim * sizeof(float));
        if (!rot->signs) return DORY2_ERR_NOMEM;
        dory2_rng_t rng; dory2_rng_seed(&rng, seed);
        for (uint32_t i = 0u; i < head_dim; ++i) rot->signs[i] = (dory2_rng_u32(&rng) & 1u) ? -1.0f : 1.0f;
    }
    return DORY2_OK;
}

void dory2_kv_rot_free(dory2_kv_rot_t *rot) {
    if (!rot) return;
    free(rot->signs);
    memset(rot, 0, sizeof(*rot));
}

void dory2_fwht_inplace_f32(float *x, uint32_t dim) {
    if (!x || !is_pow2(dim)) return;
    for (uint32_t len = 1u; len < dim; len <<= 1) {
        uint32_t step = len << 1;
        for (uint32_t i = 0u; i < dim; i += step) {
            for (uint32_t j = 0u; j < len; ++j) {
                float u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v; x[i + j + len] = u - v;
            }
        }
    }
    float inv_sqrt = 1.0f / sqrtf((float)dim);
    for (uint32_t i = 0u; i < dim; ++i) x[i] *= inv_sqrt;
}

void dory2_kv_rot_forward_f32(const dory2_kv_rot_t *rot, float *x) {
    if (!rot || !rot->enabled || !x) return;
    if (rot->signs) for (uint32_t i = 0u; i < rot->head_dim; ++i) x[i] *= rot->signs[i];
    dory2_fwht_inplace_f32(x, rot->head_dim);
}

void dory2_kv_rot_inverse_f32(const dory2_kv_rot_t *rot, float *x) {
    if (!rot || !rot->enabled || !x) return;
    dory2_fwht_inplace_f32(x, rot->head_dim);
    if (rot->signs) for (uint32_t i = 0u; i < rot->head_dim; ++i) x[i] *= rot->signs[i];
}

size_t dory2_kv_soa_data_bytes(uint32_t head_dim, dory2_kv_quant_t q) {
    switch (q) {
        case DORY2_KV_FP16:  return (size_t)head_dim * 2u;
        case DORY2_KV_Q8_0:  return (size_t)head_dim;
        case DORY2_KV_Q4_0:
        case DORY2_KV_NVFP4: return (size_t)head_dim / 2u;
        default:             return 0u;
    }
}
size_t dory2_kv_soa_scale_bytes(uint32_t head_dim, dory2_kv_quant_t q) {
    switch (q) {
        case DORY2_KV_FP16:  return 0u;
        case DORY2_KV_Q8_0:
        case DORY2_KV_Q4_0:  return ((size_t)head_dim / 32u) * 2u;
        case DORY2_KV_NVFP4: return (size_t)head_dim / 16u; /* 1 E4M3 byte per 16 elems */
        default:             return 0u;
    }
}
size_t dory2_kv_soa_head_bytes(uint32_t head_dim, dory2_kv_quant_t q) {
    return dory2_kv_soa_data_bytes(head_dim, q) + dory2_kv_soa_scale_bytes(head_dim, q);
}

dory2_status_t dory2_kv_pack_head(
    dory2_kv_quant_t q, const dory2_kv_rot_t *rot,
    const float *src, uint32_t head_dim,
    uint8_t *dst_data, uint16_t *dst_scales_f16)
{
    if (!src || !dst_data || head_dim == 0u || head_dim > 512u) return DORY2_ERR_INVALID_ARG;
    float tmp[512];
    memcpy(tmp, src, (size_t)head_dim * sizeof(float));
    if (rot && rot->enabled) {
        if (rot->head_dim != head_dim) return DORY2_ERR_INVALID_ARG;
        dory2_kv_rot_forward_f32(rot, tmp);
    }
    if (q == DORY2_KV_FP16) {
        for (uint32_t i = 0u; i < head_dim; ++i) {
            uint16_t h = dory2_f32_to_f16(tmp[i]);
            memcpy(dst_data + i * 2u, &h, 2u);
        }
        return DORY2_OK;
    }
    if (q == DORY2_KV_NVFP4) {
        if ((head_dim % 16u) != 0u || !dst_scales_f16) return DORY2_ERR_INVALID_ARG;
        return dory2_quantize_nvfp4_row(tmp, head_dim, 1.0f, dst_data, (uint8_t *)dst_scales_f16);
    }
    if ((head_dim % 32u) != 0u || !dst_scales_f16) return DORY2_ERR_INVALID_ARG;
    uint32_t nb = head_dim / 32u;
    if (q == DORY2_KV_Q8_0) {
        for (uint32_t bi = 0u; bi < nb; ++bi) {
            dory2_block_q8_0_t b;
            dory2_status_t st = dory2_quantize_q8_0(tmp + bi * 32u, 32u, &b);
            if (st != DORY2_OK) return st;
            dst_scales_f16[bi] = b.d;
            memcpy(dst_data + bi * 32u, b.qs, 32u);
        }
        return DORY2_OK;
    }
    if (q == DORY2_KV_Q4_0) {
        for (uint32_t bi = 0u; bi < nb; ++bi) {
            dory2_block_q4_0_t b;
            dory2_status_t st = dory2_quantize_q4_0(tmp + bi * 32u, 32u, &b);
            if (st != DORY2_OK) return st;
            dst_scales_f16[bi] = b.d;
            memcpy(dst_data + bi * 16u, b.qs, 16u);
        }
        return DORY2_OK;
    }
    return DORY2_ERR_INVALID_ARG;
}

dory2_status_t dory2_kv_unpack_head(
    dory2_kv_quant_t q, const dory2_kv_rot_t *rot,
    const uint8_t *src_data, const uint16_t *src_scales_f16,
    uint32_t head_dim, float *dst)
{
    if (!src_data || !dst || head_dim == 0u || head_dim > 512u) return DORY2_ERR_INVALID_ARG;
    if (q == DORY2_KV_FP16) {
        for (uint32_t i = 0u; i < head_dim; ++i) dst[i] = dory2_f16_to_f32(r16_le(src_data + i * 2u));
    } else if (q == DORY2_KV_NVFP4) {
        if ((head_dim % 16u) != 0u || !src_scales_f16) return DORY2_ERR_INVALID_ARG;
        dory2_status_t st = dory2_dequant_nvfp4_row(src_data, (const uint8_t *)src_scales_f16, 1.0f, head_dim, dst);
        if (st != DORY2_OK) return st;
    } else if (q == DORY2_KV_Q8_0) {
        if ((head_dim % 32u) != 0u || !src_scales_f16) return DORY2_ERR_INVALID_ARG;
        for (uint32_t bi = 0u; bi < head_dim / 32u; ++bi) {
            dory2_block_q8_0_t b; b.d = src_scales_f16[bi];
            memcpy(b.qs, src_data + bi * 32u, 32u);
            dory2_dequant_q8_0_block(&b, dst + bi * 32u);
        }
    } else if (q == DORY2_KV_Q4_0) {
        if ((head_dim % 32u) != 0u || !src_scales_f16) return DORY2_ERR_INVALID_ARG;
        for (uint32_t bi = 0u; bi < head_dim / 32u; ++bi) {
            dory2_block_q4_0_t b; b.d = src_scales_f16[bi];
            memcpy(b.qs, src_data + bi * 16u, 16u);
            dory2_dequant_q4_0_block(&b, dst + bi * 32u);
        }
    } else return DORY2_ERR_INVALID_ARG;
    if (rot && rot->enabled) {
        if (rot->head_dim != head_dim) return DORY2_ERR_INVALID_ARG;
        dory2_kv_rot_inverse_f32(rot, dst);
    }
    return DORY2_OK;
}
