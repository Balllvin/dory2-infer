// Dory 2.0 Norms, Embedding, ReLU^2, Elastic Loop Conditioning & Seam/State Gates,
// NoPE/Optional-RoPE + Optional FWHT-128 + Paged SoA KV Store (FP16/Q8_0/Q4_0/NVFP4),
// Asymmetric Per-Loop KV Store (BF16/F16 sinks + rotated Q4_0/Q8_0/NVFP4 tail),
// Gated Group RMSNorm (group_size=384, norm_before_gate=False), Canary Fill, Tap Copy.
// Pure MSL 4.0 — zero external dependencies.

#include "dory2_quant.h"

struct D2FillArgs {
    uint32_t n_elems;
    float    val_f32;
    int32_t  val_i32;
    uint32_t _pad;
};

struct D2EmbedArgs {
    uint32_t n_tokens;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t dtype;
};

struct D2NormArgs {
    uint32_t n_rows;
    uint32_t dim;
    float    eps;
    float    scale;
};

struct D2ActArgs {
    uint32_t n_elems;
    float    scale;
    uint32_t _pad0;
    uint32_t _pad1;
};

struct D2KvStoreArgs {
    uint32_t n_tokens;
    uint32_t n_q_heads;       // 24
    uint32_t n_kv_heads;      // 8
    uint32_t head_dim;        // 128
    uint32_t kv_quant;        // D2_KV_FP16 / Q8_0 / Q4_0 / NVFP4
    uint32_t kv_slot;         // mapped full-attn KV slot
    uint32_t kv_n_slots;      // total active full-attn KV slots
    uint32_t block_tokens;    // e.g. 16
    uint32_t write_kv;        // 1 = overwrite slot (always 1 for active loops incl. last_loop)
    uint32_t use_rope;        // 0 = NoPE (Dory 2.0 exact), 1 = NEOX, 2 = interleaved
    uint32_t has_q_norm;      // 0 (Dory 2.0 exact) / 1
    uint32_t has_k_norm;      // 0 (Dory 2.0 exact) / 1
    uint32_t use_kv_rot;      // 0 (offline folded R_K/R_V or unrotated) / 1 (online FWHT-128)
    uint32_t has_rot_signs;   // 0/1
    float    rms_eps;         // 1e-5f
    float    rope_theta;      // unused when use_rope == 0
    uint32_t use_stash;       // 1 = mixed-loop last_loop stash (dory2.py:451-456)
    uint32_t n_sink;          // prefix sink tokens routed to BF16/F16 sink buffer (0=disabled, 32=asym_loop)
    uint32_t sink_is_f16;     // 0 = BF16 sinks (M5 Pro default), 1 = F16 fallback
    uint32_t tail_pos_offset; // subtracted from logical pos when indexing tail block table (0 or n_sink)
};

struct D2GroupNormArgs {
    uint32_t n_tokens;
    uint32_t value_dim;       // 3072
    uint32_t group_size;      // 384 (12 value heads x 32 dims per key group, NOT 32!)
    float    eps;             // 1e-5f
};

struct D2GroupNormStridedArgs {
    uint32_t n_tokens;
    uint32_t value_dim;       // 3072
    uint32_t group_size;      // 384
    float    eps;             // 1e-5f
    uint32_t z_offset;        // column offset of z inside z_in
    uint32_t z_stride;        // row stride of z_in (e.g. 14720 for fused in_proj)
    uint32_t write_f32;       // 1 = also write float* out_f32
    uint32_t _pad;
};

struct D2SeamArgs {
    uint32_t n_tokens;
    uint32_t hidden_size;     // 3072
    uint32_t t_gt_0;          // 0 -> x = state + h_in, 1 -> entry_scale*rmsnorm + entry_shift + input_mix*h_in
    float    eps;             // 1e-5f
};

struct D2TapCopyArgs {
    uint32_t n_tokens;
    uint32_t hidden_size;
    uint32_t tap_idx;
    uint32_t n_taps;
};

struct D2KvCopyBlkArgs {
    uint32_t n_blocks;
    uint32_t heads_per_block; // kv_n_slots * block_tokens * n_kv_heads
    uint32_t kv_quant;
    uint32_t _pad;
};

kernel void d2_fill_f32(device float* dst [[buffer(0)]], constant D2FillArgs& a [[buffer(1)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid < a.n_elems) dst[tid] = a.val_f32;
}

kernel void d2_fill_i32(device int32_t* dst [[buffer(0)]], constant D2FillArgs& a [[buffer(1)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid < a.n_elems) dst[tid] = a.val_i32;
}

kernel void d2_cast_f32_to_f16(device const float* src [[buffer(0)]], device half* dst [[buffer(1)]],
                               constant D2ActArgs& a [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid < a.n_elems) dst[tid] = (half)(src[tid] * a.scale);
}

kernel void d2_cast_f16_to_f32(device const half* src [[buffer(0)]], device float* dst [[buffer(1)]],
                               constant D2ActArgs& a [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid < a.n_elems) dst[tid] = (float)src[tid] * a.scale;
}

kernel void d2_relu2_f32_to_f16(device const float* src [[buffer(0)]], device half* dst [[buffer(1)]],
                                constant D2ActArgs& a [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid < a.n_elems) dst[tid] = (half)(d2_relu2(src[tid]) * a.scale);
}

kernel void d2_add_scaled_f32(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]],
                              constant D2ActArgs& a [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid < a.n_elems) dst[tid] = fma(src[tid], a.scale, dst[tid]);
}

kernel void d2_add_f32_to_f16(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]],
                              device half* out_f16 [[buffer(2)]], constant D2ActArgs& a [[buffer(3)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid < a.n_elems) {
        const float v = fma(src[tid], a.scale, dst[tid]);
        dst[tid] = v;
        out_f16[tid] = (half)v;
    }
}

kernel void d2_loop_state_update_bias(
    device float*          state          [[buffer(0)]],
    device const float*    x              [[buffer(1)]],
    device const float*    proj_out       [[buffer(2)]],
    device const float*    proj_bias      [[buffer(3)]],
    device const float*    base_alpha_raw [[buffer(4)]],
    device const float*    exit_gate      [[buffer(5)]],
    device const uint32_t* active_mask    [[buffer(6)]],
    constant D2NormArgs&   args           [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= args.dim || gid.y >= args.n_rows) return;
    if (active_mask[gid.y] == 0u) return;
    const uint64_t idx = (uint64_t)gid.y * args.dim + gid.x;
    const float beta = d2_sigmoid(proj_out[idx] + proj_bias[gid.x]) * d2_softplus(base_alpha_raw[gid.x]);
    const float st = state[idx];
    state[idx] = fma(exit_gate[gid.x] * beta, x[idx] - st, st);
}

kernel void d2_loop_state_update_bias_idx(
    device float*          state          [[buffer(0)]],
    device const float*    x              [[buffer(1)]],
    device const float*    proj_out       [[buffer(2)]],
    device const float*    proj_bias      [[buffer(3)]],
    device const float*    base_alpha_raw [[buffer(4)]],
    device const float*    exit_gate      [[buffer(5)]],
    device const uint32_t* active_mask    [[buffer(6)]],
    constant D2NormArgs&   args           [[buffer(7)]],
    device const uint32_t* row_ids        [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= args.dim || gid.y >= args.n_rows) return;
    if (active_mask[gid.y] == 0u) return;
    const uint64_t idx = (uint64_t)gid.y * args.dim + gid.x;
    const uint64_t gidx = (uint64_t)row_ids[gid.y] * args.dim + gid.x;
    const float beta = d2_sigmoid(proj_out[idx] + proj_bias[gid.x]) * d2_softplus(base_alpha_raw[gid.x]);
    const float st = state[idx];
    state[idx] = fma(exit_gate[gidx] * beta, x[idx] - st, st);
}

kernel void d2_embed_lookup(
    device const uint8_t* table [[buffer(0)]],
    device const int32_t* toks  [[buffer(1)]],
    device float*         out   [[buffer(2)]],
    constant D2EmbedArgs& args  [[buffer(3)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint tgsz  [[threads_per_threadgroup]])
{
    if (tgid >= args.n_tokens) return;
    int32_t tok = toks[tgid];
    if (tok < 0 || (uint32_t)tok >= args.vocab_size) tok = 0;
    const uint32_t D = args.hidden_size;
    const uint64_t rb = d2_row_bytes(args.dtype, D);
    device const uint8_t* row = table + (uint64_t)(uint32_t)tok * rb;
    device float* dst = out + (uint64_t)tgid * D;

    if (args.dtype == D2_DTYPE_BF16) {
        device const uint16_t* bp = (device const uint16_t*)row;
        for (uint i = tiitg; i < D; i += tgsz) dst[i] = d2_bf16_to_f32(bp[i]);
    } else if (args.dtype == D2_DTYPE_F16) {
        device const half* hp = (device const half*)row;
        for (uint i = tiitg; i < D; i += tgsz) dst[i] = (float)hp[i];
    } else if (args.dtype == D2_DTYPE_F32) {
        device const float* fp = (device const float*)row;
        for (uint i = tiitg; i < D; i += tgsz) dst[i] = fp[i];
    } else if (args.dtype == D2_DTYPE_Q8_0) {
        const uint nb = D >> 5;
        for (uint b = tiitg; b < nb; b += tgsz) {
            device const uint8_t* bp = row + (uint64_t)b * 34ul;
            const float sc = (float)d2_load_half_2b(bp);
            device const int8_t* qs = (device const int8_t*)(bp + 2u);
            for (uint j = 0u; j < 32u; ++j) dst[b * 32u + j] = (float)qs[j] * sc;
        }
    } else if (args.dtype == D2_DTYPE_Q4_0) {
        const uint nb = D >> 5;
        for (uint b = tiitg; b < nb; b += tgsz) {
            device const uint8_t* bp = row + (uint64_t)b * 18ul;
            const float sc = (float)d2_load_half_2b(bp);
            for (uint j = 0u; j < 16u; ++j) {
                const uint8_t q = bp[2u + j];
                dst[b * 32u + j]       = ((float)(q & 0x0Fu) - 8.0f) * sc;
                dst[b * 32u + j + 16u] = ((float)(q >> 4)    - 8.0f) * sc;
            }
        }
    } else if (args.dtype == D2_DTYPE_Q4_1) {
        const uint nb = D >> 5;
        for (uint b = tiitg; b < nb; b += tgsz) {
            device const uint8_t* bp = row + (uint64_t)b * 20ul;
            const float sc = (float)d2_load_half_2b(bp);
            const float mn = (float)d2_load_half_2b(bp + 2u);
            for (uint j = 0u; j < 16u; ++j) {
                const uint8_t q = bp[4u + j];
                dst[b * 32u + j]       = fma((float)(q & 0x0Fu), sc, mn);
                dst[b * 32u + j + 16u] = fma((float)(q >> 4),    sc, mn);
            }
        }
    } else if (args.dtype == D2_DTYPE_Q4_K || args.dtype == D2_DTYPE_Q5_K) {
        const uint nb = D >> 8;
        const uint bsz = (args.dtype == D2_DTYPE_Q5_K) ? 176u : 144u;
        const uint qoff = (args.dtype == D2_DTYPE_Q5_K) ? 48u : 16u;
        for (uint b = tiitg; b < nb; b += tgsz) {
            device const uint8_t* bp = row + (uint64_t)b * bsz;
            const uint4 hdr = *((device const uint4*)bp);
            for (int pair = 0; pair < 4; ++pair) {
                const float2 dm0 = d2_k4_dm_hdr_f2(hdr, 2 * pair);
                const float2 dm1 = d2_k4_dm_hdr_f2(hdr, 2 * pair + 1);
                const uint sh0 = (uint)(2 * pair), sh1 = sh0 + 1u;
                for (uint j = 0u; j < 32u; ++j) {
                    const uint8_t q = bp[qoff + (uint)pair * 32u + j];
                    uint q0 = q & 0x0Fu, q1 = q >> 4;
                    if (args.dtype == D2_DTYPE_Q5_K) {
                        const uint8_t h = bp[16u + j];
                        q0 |= ((h >> sh0) & 1u) << 4;
                        q1 |= ((h >> sh1) & 1u) << 4;
                    }
                    dst[b * 256u + (uint)pair * 64u + j]       = fma(dm0.x, (float)q0, -dm0.y);
                    dst[b * 256u + (uint)pair * 64u + j + 32u] = fma(dm1.x, (float)q1, -dm1.y);
                }
            }
        }
    } else if (args.dtype == D2_DTYPE_Q6_K) {
        const uint nb = D >> 8;
        for (uint b = tiitg; b < nb; b += tgsz) {
            device const uint8_t* bp = row + (uint64_t)b * 210ul;
            const float d = (float)d2_load_half_2b(bp + 208u);
            device const int8_t* sc = (device const int8_t*)(bp + 192u);
            for (uint n = 0u; n < 2u; ++n) {
                for (uint l = 0u; l < 32u; ++l) {
                    const uint is = l >> 4;
                    const uint8_t ql0 = bp[n * 64u + l];
                    const uint8_t ql1 = bp[n * 64u + l + 32u];
                    const uint8_t qh  = bp[128u + n * 32u + l];
                    const int q1 = (int)((ql0 & 0x0Fu) | (((qh >> 0) & 3u) << 4)) - 32;
                    const int q2 = (int)((ql1 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32;
                    const int q3 = (int)((ql0 >> 4)    | (((qh >> 4) & 3u) << 4)) - 32;
                    const int q4 = (int)((ql1 >> 4)    | (((qh >> 6) & 3u) << 4)) - 32;
                    dst[b * 256u + n * 128u + l]       = d * (float)sc[n * 8u + is + 0u] * (float)q1;
                    dst[b * 256u + n * 128u + l + 32u] = d * (float)sc[n * 8u + is + 2u] * (float)q2;
                    dst[b * 256u + n * 128u + l + 64u] = d * (float)sc[n * 8u + is + 4u] * (float)q3;
                    dst[b * 256u + n * 128u + l + 96u] = d * (float)sc[n * 8u + is + 6u] * (float)q4;
                }
            }
        }
    }
}

kernel void d2_embed_lookup_nvfp4(
    device const uint8_t* table   [[buffer(0)]],
    device const uint8_t* scales  [[buffer(1)]],
    device const int32_t* toks    [[buffer(2)]],
    device float*         out     [[buffer(3)]],
    constant D2EmbedArgs& args    [[buffer(4)]],
    constant float&       ws2     [[buffer(5)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint tgsz  [[threads_per_threadgroup]])
{
    if (tgid >= args.n_tokens) return;
    int32_t tok = toks[tgid];
    if (tok < 0 || (uint32_t)tok >= args.vocab_size) tok = 0;
    const uint32_t D = args.hidden_size;
    device const uint8_t* row = table + (uint64_t)(uint32_t)tok * (D >> 1);
    device const uint8_t* sr  = scales + (uint64_t)(uint32_t)tok * (D >> 4);
    device float* dst = out + (uint64_t)tgid * D;
    const float g = 128.0f * ws2;
    for (uint g16 = tiitg; g16 < (D >> 4); g16 += tgsz) {
        const float sc = d2_e4m3_to_f32_scaled(sr[g16]) * g;
        device const uint8_t* p = row + g16 * 8u;
        for (uint j = 0u; j < 8u; ++j) {
            const half2 pair = d2_nvfp4_pair_x2[p[j]];
            dst[g16 * 16u + j * 2u + 0u] = (float)pair.x * sc;
            dst[g16 * 16u + j * 2u + 1u] = (float)pair.y * sc;
        }
    }
}

kernel void d2_embed_lookup_mxfp8(
    device const uint8_t* table   [[buffer(0)]],
    device const uint8_t* scales  [[buffer(1)]],
    device const int32_t* toks    [[buffer(2)]],
    device float*         out     [[buffer(3)]],
    constant D2EmbedArgs& args    [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint tgsz  [[threads_per_threadgroup]])
{
    if (tgid >= args.n_tokens) return;
    int32_t tok = toks[tgid];
    if (tok < 0 || (uint32_t)tok >= args.vocab_size) tok = 0;
    const uint32_t D = args.hidden_size;
    device const uint8_t* row = table + (uint64_t)(uint32_t)tok * D;
    device const uint8_t* sr  = scales + (uint64_t)(uint32_t)tok * (D >> 5);
    device float* dst = out + (uint64_t)tgid * D;
    for (uint i = tiitg; i < D; i += tgsz) {
        dst[i] = d2_e4m3_to_f32_scaled(row[i]) * d2_mxfp8_scale((uint)sr[i >> 5]);
    }
}

kernel void d2_rmsnorm_f16(
    device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
    device half* y_f16 [[buffer(2)]], constant D2NormArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]], uint n_sg [[simdgroups_per_threadgroup]])
{
    if (tgid >= args.n_rows) return;
    threadgroup float scratch[32];
    const uint D = args.dim, tid = sgitg * 32u + tiisg, stride = n_sg * 32u;
    device const float* xr = x + (uint64_t)tgid * D;
    device half* yr = y_f16 + (uint64_t)tgid * D;
    float ss = 0.0f;
    if ((D & 3u) == 0u) {
        const uint D4 = D >> 2;
        device const float4* x4 = (device const float4*)xr;
        device const float4* w4 = (device const float4*)w;
        device half4* y4 = (device half4*)yr;
        if (D4 <= stride * 4u) {
            float4 v_reg[4];
            uint nr = 0u;
            for (uint i = tid; i < D4; i += stride) {
                const float4 v = x4[i];
                v_reg[nr++] = v;
                ss += dot(v, v);
            }
            const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps) * args.scale;
            uint k = 0u;
            for (uint i = tid; i < D4; i += stride) y4[i] = half4(v_reg[k++] * inv * w4[i]);
        } else {
            for (uint i = tid; i < D4; i += stride) { const float4 v = x4[i]; ss += dot(v, v); }
            const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps) * args.scale;
            for (uint i = tid; i < D4; i += stride) y4[i] = half4(x4[i] * inv * w4[i]);
        }
    } else {
        for (uint i = tid; i < D; i += stride) { float v = xr[i]; ss = fma(v, v, ss); }
        const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps) * args.scale;
        for (uint i = tid; i < D; i += stride) yr[i] = (half)(xr[i] * inv * w[i]);
    }
}

// AdaLN modulation for conditioned layers 14..51 (MODEL_SPEC.md §2.6)
kernel void d2_rmsnorm_adaln_f32_f16(
    device const float* x     [[buffer(0)]],
    device const float* w     [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const float* shift [[buffer(3)]],
    device float*       y_f32 [[buffer(4)]],
    device half*        y_f16 [[buffer(5)]],
    constant D2NormArgs& args [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]], uint n_sg [[simdgroups_per_threadgroup]])
{
    if (tgid >= args.n_rows) return;
    threadgroup float scratch[32];
    const uint D = args.dim, tid = sgitg * 32u + tiisg, stride = n_sg * 32u;
    device const float* xr = x + (uint64_t)tgid * D;
    device float* yf = y_f32 + (uint64_t)tgid * D;
    device half*  yh = y_f16 + (uint64_t)tgid * D;
    float ss = 0.0f;
    if ((D & 3u) == 0u) {
        const uint D4 = D >> 2;
        device const float4* x4 = (device const float4*)xr;
        device const float4* w4 = (device const float4*)w;
        device const float4* sc4 = (device const float4*)scale;
        device const float4* sh4 = (device const float4*)shift;
        device float4* yf4 = (device float4*)yf;
        device half4*  yh4 = (device half4*)yh;
        if (D4 <= stride * 4u) {
            float4 v_reg[4];
            uint nr = 0u;
            for (uint i = tid; i < D4; i += stride) {
                const float4 v = x4[i];
                v_reg[nr++] = v;
                ss += dot(v, v);
            }
            const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps);
            uint k = 0u;
            for (uint i = tid; i < D4; i += stride) {
                const float4 y = fma(sc4[i], v_reg[k++] * inv * w4[i], sh4[i]);
                yf4[i] = y;
                yh4[i] = half4(y);
            }
        } else {
            for (uint i = tid; i < D4; i += stride) { const float4 v = x4[i]; ss += dot(v, v); }
            const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps);
            for (uint i = tid; i < D4; i += stride) {
                const float4 y = fma(sc4[i], x4[i] * inv * w4[i], sh4[i]);
                yf4[i] = y;
                yh4[i] = half4(y);
            }
        }
    } else {
        for (uint i = tid; i < D; i += stride) { float v = xr[i]; ss = fma(v, v, ss); }
        const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps);
        for (uint i = tid; i < D; i += stride) {
            float y = fma(scale[i], xr[i] * inv * w[i], shift[i]);
            yf[i] = y;
            yh[i] = (half)y;
        }
    }
}

kernel void d2_rmsnorm_adaln_f32_f16_idx(
    device const float*    x       [[buffer(0)]],
    device const float*    w       [[buffer(1)]],
    device const float*    scale   [[buffer(2)]],
    device const float*    shift   [[buffer(3)]],
    device float*          y_f32   [[buffer(4)]],
    device half*           y_f16   [[buffer(5)]],
    constant D2NormArgs&   args    [[buffer(6)]],
    device const uint32_t* row_ids [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]], uint n_sg [[simdgroups_per_threadgroup]])
{
    if (tgid >= args.n_rows) return;
    threadgroup float scratch[32];
    const uint D = args.dim, tid = sgitg * 32u + tiisg, stride = n_sg * 32u;
    const uint64_t roff = (uint64_t)row_ids[tgid] * D;
    device const float* xr = x + (uint64_t)tgid * D;
    device const float* sc = scale + roff;
    device const float* sh = shift + roff;
    device float* yf = y_f32 + (uint64_t)tgid * D;
    device half*  yh = y_f16 + (uint64_t)tgid * D;
    float ss = 0.0f;
    if ((D & 3u) == 0u) {
        const uint D4 = D >> 2;
        device const float4* x4 = (device const float4*)xr;
        device const float4* w4 = (device const float4*)w;
        device const float4* sc4 = (device const float4*)sc;
        device const float4* sh4 = (device const float4*)sh;
        device float4* yf4 = (device float4*)yf;
        device half4*  yh4 = (device half4*)yh;
        if (D4 <= stride * 4u) {
            float4 v_reg[4];
            uint nr = 0u;
            for (uint i = tid; i < D4; i += stride) {
                const float4 v = x4[i];
                v_reg[nr++] = v;
                ss += dot(v, v);
            }
            const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps);
            uint k = 0u;
            for (uint i = tid; i < D4; i += stride) {
                const float4 y = fma(sc4[i], v_reg[k++] * inv * w4[i], sh4[i]);
                yf4[i] = y;
                yh4[i] = half4(y);
            }
        } else {
            for (uint i = tid; i < D4; i += stride) { const float4 v = x4[i]; ss += dot(v, v); }
            const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps);
            for (uint i = tid; i < D4; i += stride) {
                const float4 y = fma(sc4[i], x4[i] * inv * w4[i], sh4[i]);
                yf4[i] = y;
                yh4[i] = half4(y);
            }
        }
    } else {
        for (uint i = tid; i < D; i += stride) { float v = xr[i]; ss = fma(v, v, ss); }
        const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps);
        for (uint i = tid; i < D; i += stride) {
            float y = fma(sc[i], xr[i] * inv * w[i], sh[i]);
            yf[i] = y;
            yh[i] = (half)y;
        }
    }
}

// Fused gated residual add + AdaLN RMSNorm (saves 1 full DRAM round-trip per conditioned layer!)
// x += prev_gate * prev_y; y = scale * rms_norm(x, w) + shift
kernel void d2_res_rmsnorm_adaln_f32_f16(
    device float*       x         [[buffer(0)]],
    device const float* prev_y    [[buffer(1)]],
    device const float* prev_gate [[buffer(2)]],
    device const float* w         [[buffer(3)]],
    device const float* scale     [[buffer(4)]],
    device const float* shift     [[buffer(5)]],
    device float*       y_f32     [[buffer(6)]],
    device half*        y_f16     [[buffer(7)]],
    constant D2NormArgs& args     [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]], uint n_sg [[simdgroups_per_threadgroup]])
{
    if (tgid >= args.n_rows) return;
    threadgroup float scratch[32];
    const uint D = args.dim, tid = sgitg * 32u + tiisg, stride = n_sg * 32u;
    const uint64_t base = (uint64_t)tgid * D;
    float ss = 0.0f;
    if ((D & 3u) == 0u) {
        const uint D4 = D >> 2;
        device float4* x4 = (device float4*)(x + base);
        device const float4* py4 = (device const float4*)(prev_y + base);
        device const float4* pg4 = (device const float4*)prev_gate;
        device const float4* w4  = (device const float4*)w;
        device const float4* sc4 = (device const float4*)scale;
        device const float4* sh4 = (device const float4*)shift;
        device float4* yf4 = (device float4*)(y_f32 + base);
        device half4*  yh4 = (device half4*)(y_f16 + base);
        if (D4 <= stride * 4u) {
            float4 v_reg[4];
            uint nr = 0u;
            for (uint i = tid; i < D4; i += stride) {
                const float4 v = fma(pg4[i], py4[i], x4[i]);
                x4[i] = v;
                v_reg[nr++] = v;
                ss += dot(v, v);
            }
            const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps);
            uint k = 0u;
            for (uint i = tid; i < D4; i += stride) {
                const float4 y = fma(sc4[i], v_reg[k++] * inv * w4[i], sh4[i]);
                yf4[i] = y;
                yh4[i] = half4(y);
            }
        } else {
            for (uint i = tid; i < D4; i += stride) {
                const float4 v = fma(pg4[i], py4[i], x4[i]);
                x4[i] = v;
                ss += dot(v, v);
            }
            const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps);
            for (uint i = tid; i < D4; i += stride) {
                const float4 y = fma(sc4[i], x4[i] * inv * w4[i], sh4[i]);
                yf4[i] = y;
                yh4[i] = half4(y);
            }
        }
    } else {
        for (uint i = tid; i < D; i += stride) {
            const float v = fma(prev_gate[i], prev_y[base + i], x[base + i]);
            x[base + i] = v;
            ss = fma(v, v, ss);
        }
        const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps);
        for (uint i = tid; i < D; i += stride) {
            const float y = fma(scale[i], x[base + i] * inv * w[i], shift[i]);
            y_f32[base + i] = y;
            y_f16[base + i] = (half)y;
        }
    }
}

kernel void d2_res_rmsnorm_adaln_f32_f16_idx(
    device float*          x         [[buffer(0)]],
    device const float*    prev_y    [[buffer(1)]],
    device const float*    prev_gate [[buffer(2)]],
    device const float*    w         [[buffer(3)]],
    device const float*    scale     [[buffer(4)]],
    device const float*    shift     [[buffer(5)]],
    device float*          y_f32     [[buffer(6)]],
    device half*           y_f16     [[buffer(7)]],
    constant D2NormArgs&   args      [[buffer(8)]],
    device const uint32_t* row_ids   [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]], uint n_sg [[simdgroups_per_threadgroup]])
{
    if (tgid >= args.n_rows) return;
    threadgroup float scratch[32];
    const uint D = args.dim, tid = sgitg * 32u + tiisg, stride = n_sg * 32u;
    const uint64_t base = (uint64_t)tgid * D;
    const uint64_t roff = (uint64_t)row_ids[tgid] * D;
    device const float* pg = prev_gate + roff;
    device const float* sc = scale + roff;
    device const float* sh = shift + roff;
    float ss = 0.0f;
    if ((D & 3u) == 0u) {
        const uint D4 = D >> 2;
        device float4* x4 = (device float4*)(x + base);
        device const float4* py4 = (device const float4*)(prev_y + base);
        device const float4* pg4 = (device const float4*)pg;
        device const float4* w4  = (device const float4*)w;
        device const float4* sc4 = (device const float4*)sc;
        device const float4* sh4 = (device const float4*)sh;
        device float4* yf4 = (device float4*)(y_f32 + base);
        device half4*  yh4 = (device half4*)(y_f16 + base);
        if (D4 <= stride * 4u) {
            float4 v_reg[4];
            uint nr = 0u;
            for (uint i = tid; i < D4; i += stride) {
                const float4 v = fma(pg4[i], py4[i], x4[i]);
                x4[i] = v;
                v_reg[nr++] = v;
                ss += dot(v, v);
            }
            const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps);
            uint k = 0u;
            for (uint i = tid; i < D4; i += stride) {
                const float4 y = fma(sc4[i], v_reg[k++] * inv * w4[i], sh4[i]);
                yf4[i] = y;
                yh4[i] = half4(y);
            }
        } else {
            for (uint i = tid; i < D4; i += stride) {
                const float4 v = fma(pg4[i], py4[i], x4[i]);
                x4[i] = v;
                ss += dot(v, v);
            }
            const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps);
            for (uint i = tid; i < D4; i += stride) {
                const float4 y = fma(sc4[i], x4[i] * inv * w4[i], sh4[i]);
                yf4[i] = y;
                yh4[i] = half4(y);
            }
        }
    } else {
        for (uint i = tid; i < D; i += stride) {
            const float v = fma(pg[i], prev_y[base + i], x[base + i]);
            x[base + i] = v;
            ss = fma(v, v, ss);
        }
        const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps);
        for (uint i = tid; i < D; i += stride) {
            const float y = fma(sc[i], x[base + i] * inv * w[i], sh[i]);
            y_f32[base + i] = y;
            y_f16[base + i] = (half)y;
        }
    }
}

kernel void d2_mul_gate_f32_to_f16(
    device const float* x    [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device half*        out  [[buffer(2)]],
    constant D2NormArgs& args [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= args.dim || gid.y >= args.n_rows) return;
    const uint64_t idx = (uint64_t)gid.y * args.dim + gid.x;
    out[idx] = (half)(x[idx] * gate[gid.x]);
}

kernel void d2_mul_gate_f32_to_f16_idx(
    device const float*    x       [[buffer(0)]],
    device const float*    gate    [[buffer(1)]],
    device half*           out     [[buffer(2)]],
    constant D2NormArgs&   args    [[buffer(3)]],
    device const uint32_t* row_ids [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= args.dim || gid.y >= args.n_rows) return;
    const uint64_t idx = (uint64_t)gid.y * args.dim + gid.x;
    const uint64_t gidx = (uint64_t)row_ids[gid.y] * args.dim + gid.x;
    out[idx] = (half)(x[idx] * gate[gidx]);
}

kernel void d2_gated_res_add(
    device float*       x    [[buffer(0)]],
    device const float* y    [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    constant D2NormArgs& args [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= args.dim || gid.y >= args.n_rows) return;
    const uint64_t idx = (uint64_t)gid.y * args.dim + gid.x;
    x[idx] = fma(gate[gid.x], y[idx], x[idx]);
}

kernel void d2_gated_res_add_idx(
    device float*          x       [[buffer(0)]],
    device const float*    y       [[buffer(1)]],
    device const float*    gate    [[buffer(2)]],
    constant D2NormArgs&   args    [[buffer(3)]],
    device const uint32_t* row_ids [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= args.dim || gid.y >= args.n_rows) return;
    const uint64_t idx = (uint64_t)gid.y * args.dim + gid.x;
    const uint64_t gidx = (uint64_t)row_ids[gid.y] * args.dim + gid.x;
    x[idx] = fma(gate[gidx], y[idx], x[idx]);
}

kernel void d2_loop_seam_entry(
    device const float* state       [[buffer(0)]],
    device const float* h_in        [[buffer(1)]],
    device const float* entry_w     [[buffer(2)]],
    device const float* entry_scale [[buffer(3)]],
    device const float* entry_shift [[buffer(4)]],
    device const float* input_mix   [[buffer(5)]],
    device float*       loop_input  [[buffer(6)]],
    device float*       x_out       [[buffer(7)]],
    constant D2SeamArgs& args       [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]], uint n_sg [[simdgroups_per_threadgroup]])
{
    if (tgid >= args.n_tokens) return;
    threadgroup float scratch[32];
    const uint D = args.hidden_size, tid = sgitg * 32u + tiisg, stride = n_sg * 32u;
    const uint64_t base = (uint64_t)tgid * D;
    float ss = 0.0f;
    for (uint i = tid; i < D; i += stride) {
        float li = state[base + i] + h_in[base + i];
        loop_input[base + i] = li;
        if (args.t_gt_0 != 0u) ss = fma(li, li, ss);
        else x_out[base + i] = li;
    }
    if (args.t_gt_0 == 0u) return;
    const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps);
    for (uint i = tid; i < D; i += stride) {
        float nrm = loop_input[base + i] * inv * entry_w[i];
        x_out[base + i] = fma(entry_scale[i], nrm, fma(input_mix[i], h_in[base + i], entry_shift[i]));
    }
}

kernel void d2_loop_seam_entry_idx(
    device const float*    state       [[buffer(0)]],
    device const float*    h_in        [[buffer(1)]],
    device const float*    entry_w     [[buffer(2)]],
    device const float*    entry_scale [[buffer(3)]],
    device const float*    entry_shift [[buffer(4)]],
    device const float*    input_mix   [[buffer(5)]],
    device float*          loop_input  [[buffer(6)]],
    device float*          x_out       [[buffer(7)]],
    constant D2SeamArgs&   args        [[buffer(8)]],
    device const uint32_t* row_ids     [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]], uint n_sg [[simdgroups_per_threadgroup]])
{
    if (tgid >= args.n_tokens) return;
    threadgroup float scratch[32];
    const uint D = args.hidden_size, tid = sgitg * 32u + tiisg, stride = n_sg * 32u;
    const uint64_t base = (uint64_t)tgid * D;
    float ss = 0.0f;
    for (uint i = tid; i < D; i += stride) {
        float li = state[base + i] + h_in[base + i];
        loop_input[base + i] = li;
        if (args.t_gt_0 != 0u) ss = fma(li, li, ss);
        else x_out[base + i] = li;
    }
    if (args.t_gt_0 == 0u) return;
    const uint64_t roff = (uint64_t)row_ids[tgid] * D;
    const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)D + args.eps);
    for (uint i = tid; i < D; i += stride) {
        float nrm = loop_input[base + i] * inv * entry_w[i];
        x_out[base + i] = fma(entry_scale[roff + i], nrm, fma(input_mix[roff + i], h_in[base + i], entry_shift[roff + i]));
    }
}

kernel void d2_loop_state_update(
    device float*          state          [[buffer(0)]],
    device const float*    x              [[buffer(1)]],
    device const float*    proj_out       [[buffer(2)]],
    device const float*    base_alpha_raw [[buffer(3)]],
    device const float*    exit_gate      [[buffer(4)]],
    device const uint32_t* active_mask    [[buffer(5)]],
    constant D2NormArgs&   args           [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= args.dim || gid.y >= args.n_rows) return;
    if (active_mask[gid.y] == 0u) return;
    const uint64_t idx = (uint64_t)gid.y * args.dim + gid.x;
    const float beta = d2_sigmoid(proj_out[idx]) * d2_softplus(base_alpha_raw[gid.x]);
    const float st = state[idx];
    state[idx] = fma(exit_gate[gid.x] * beta, x[idx] - st, st);
}

// Gated Group RMSNorm (MODEL_SPEC.md §2.5, group_size=384, norm_before_gate=False!)
kernel void d2_gdp_group_rmsnorm_silu_gate(
    device const float*       o_in    [[buffer(0)]],
    device const float*       z_in    [[buffer(1)]],
    device const float*       w       [[buffer(2)]],
    device half*              out_f16 [[buffer(3)]],
    constant D2GroupNormArgs& args    [[buffer(4)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tiisg [[thread_index_in_simdgroup]],
    uint  sgitg [[simdgroup_index_in_threadgroup]],
    uint  n_sg  [[simdgroups_per_threadgroup]])
{
    const uint tok = tgid.x;
    const uint grp = tgid.y;
    const uint G = args.group_size;
    if (tok >= args.n_tokens || grp * G >= args.value_dim) return;
    threadgroup float scratch[32];
    const uint tid = sgitg * 32u + tiisg;
    const uint stride = n_sg * 32u;
    const uint64_t base = (uint64_t)tok * args.value_dim + (uint64_t)grp * G;
    const uint wbase = grp * G;

    float ss = 0.0f;
    float y_reg[4];
    uint n_reg = 0u;
    if (G <= stride * 4u) {
        for (uint i = tid; i < G; i += stride) {
            const float y = o_in[base + i] * d2_silu(z_in[base + i]);
            y_reg[n_reg++] = y;
            ss = fma(y, y, ss);
        }
        const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)G + args.eps);
        uint k = 0u;
        for (uint i = tid; i < G; i += stride) {
            out_f16[base + i] = (half)(y_reg[k++] * inv * w[wbase + i]);
        }
    } else {
        for (uint i = tid; i < G; i += stride) {
            const float y = o_in[base + i] * d2_silu(z_in[base + i]);
            ss = fma(y, y, ss);
        }
        const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)G + args.eps);
        for (uint i = tid; i < G; i += stride) {
            const float y = o_in[base + i] * d2_silu(z_in[base + i]);
            out_f16[base + i] = (half)(y * inv * w[wbase + i]);
        }
    }
}

// Strided z_in variant (reads z directly out of fused in_proj [M, z_stride] + z_offset)
kernel void d2_gdp_group_rmsnorm_silu_gate_strided(
    device const float*              o_in    [[buffer(0)]],
    device const float*              z_in    [[buffer(1)]],
    device const float*              w       [[buffer(2)]],
    device half*                     out_f16 [[buffer(3)]],
    device float*                    out_f32 [[buffer(4)]],
    constant D2GroupNormStridedArgs& args    [[buffer(5)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tiisg [[thread_index_in_simdgroup]],
    uint  sgitg [[simdgroup_index_in_threadgroup]],
    uint  n_sg  [[simdgroups_per_threadgroup]])
{
    const uint tok = tgid.x;
    const uint grp = tgid.y;
    const uint G = args.group_size;
    if (tok >= args.n_tokens || grp * G >= args.value_dim) return;
    threadgroup float scratch[32];
    const uint tid = sgitg * 32u + tiisg;
    const uint stride = n_sg * 32u;
    const uint64_t obase = (uint64_t)tok * args.value_dim + (uint64_t)grp * G;
    const uint64_t zbase = (uint64_t)tok * args.z_stride + args.z_offset + (uint64_t)grp * G;
    const uint wbase = grp * G;

    float ss = 0.0f;
    float y_reg[4];
    uint n_reg = 0u;
    if (G <= stride * 4u) {
        for (uint i = tid; i < G; i += stride) {
            const float y = o_in[obase + i] * d2_silu(z_in[zbase + i]);
            y_reg[n_reg++] = y;
            ss = fma(y, y, ss);
        }
        const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)G + args.eps);
        uint k = 0u;
        for (uint i = tid; i < G; i += stride) {
            const float v = y_reg[k++] * inv * w[wbase + i];
            out_f16[obase + i] = (half)v;
            if (args.write_f32) out_f32[obase + i] = v;
        }
    } else {
        for (uint i = tid; i < G; i += stride) {
            const float y = o_in[obase + i] * d2_silu(z_in[zbase + i]);
            ss = fma(y, y, ss);
        }
        const float inv = metal::rsqrt(d2_tg_sum_f32(ss, tiisg, sgitg, n_sg, scratch) / (float)G + args.eps);
        for (uint i = tid; i < G; i += stride) {
            const float v = o_in[obase + i] * d2_silu(z_in[zbase + i]) * inv * w[wbase + i];
            out_f16[obase + i] = (half)v;
            if (args.write_f32) out_f32[obase + i] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// KV Physical Indexing & Quantized SoA Writer (FP16 / Q8_0 / Q4_0 / NVFP4)
// ---------------------------------------------------------------------------
static inline uint64_t d2_kv_phys_head_idx(
    int kv_pos, uint32_t kv_h, uint32_t n_kv_heads, uint32_t kv_slot, uint32_t kv_n_slots,
    uint32_t block_tokens, uint32_t bt_off, device const uint32_t* block_table)
{
    const uint32_t blk_idx  = (uint32_t)kv_pos / block_tokens;
    const uint32_t blk_rem  = (uint32_t)kv_pos - blk_idx * block_tokens;
    const uint32_t phys_blk = block_table[bt_off + blk_idx];
    return (((uint64_t)phys_blk * kv_n_slots + kv_slot) * block_tokens + blk_rem) * n_kv_heads + kv_h;
}

static inline void d2_kv_write_quant_head(
    float4 x, uint64_t ph, uint lane, uint32_t kv_quant,
    device uint8_t* dst_d, device half* dst_s)
{
    if (kv_quant == D2_KV_FP16) {
        ((device half4*)(dst_d + ph * 256ul))[lane] = half4(x);
    } else if (kv_quant == D2_KV_Q8_0) {
        float amax = max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w)));
        amax = max(amax, simd_shuffle_xor(amax, 1u));
        amax = max(amax, simd_shuffle_xor(amax, 2u));
        amax = max(amax, simd_shuffle_xor(amax, 4u));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const int4 q = clamp(int4(rint(x * id)), int4(-127), int4(127));
        ((device char4*)(dst_d + ph * 128ul))[lane] = char4(q);
        if ((lane & 7u) == 0u) dst_s[ph * 4ul + (lane >> 3)] = (half)d;
    } else if (kv_quant == D2_KV_Q4_0) {
        float amax = fabs(x.x), smax = x.x;
        if (fabs(x.y) > amax) { amax = fabs(x.y); smax = x.y; }
        if (fabs(x.z) > amax) { amax = fabs(x.z); smax = x.z; }
        if (fabs(x.w) > amax) { amax = fabs(x.w); smax = x.w; }
        for (uint m = 1u; m < 8u; m <<= 1u) {
            float pa = simd_shuffle_xor(amax, m);
            float ps = simd_shuffle_xor(smax, m);
            if (pa > amax) { amax = pa; smax = ps; }
        }
        const float d = smax / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        const uint4 q = uint4(clamp(int4(floor(x * id + 8.5f)), int4(0), int4(15)));
        const uint4 p = simd_shuffle_xor(q, 4u);
        if ((lane & 7u) < 4u) {
            device uint8_t* dp = dst_d + ph * 64ul + (lane >> 3) * 16u + (lane & 3u) * 4u;
            dp[0] = (uint8_t)((q.x & 0x0Fu) | ((p.x & 0x0Fu) << 4));
            dp[1] = (uint8_t)((q.y & 0x0Fu) | ((p.y & 0x0Fu) << 4));
            dp[2] = (uint8_t)((q.z & 0x0Fu) | ((p.z & 0x0Fu) << 4));
            dp[3] = (uint8_t)((q.w & 0x0Fu) | ((p.w & 0x0Fu) << 4));
        }
        if ((lane & 7u) == 0u) dst_s[ph * 4ul + (lane >> 3)] = (half)d;
    } else {
        // D2_KV_NVFP4: 16 elems per group = 4 lanes x float4; 8 groups per d_h=128 head.
        // Data: 64 B/head (uint2 per group), Scales: 8 B/head (uint8_t E4M3FN per group).
        float amax = max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w)));
        uint mag = as_type<uint>(amax) & 0x7FFFFFFFu;
        mag = max(mag, simd_shuffle_xor(mag, 1u));
        mag = max(mag, simd_shuffle_xor(mag, 2u));
        const uint8_t sb = d2_nvfp4_encode_scale(as_type<float>(mag));
        const float sc = d2_e4m3_to_f32(sb);
        const uint n0 = d2_nvfp4_encode_nibble(x.x, sc);
        const uint n1 = d2_nvfp4_encode_nibble(x.y, sc);
        const uint n2 = d2_nvfp4_encode_nibble(x.z, sc);
        const uint n3 = d2_nvfp4_encode_nibble(x.w, sc);
        const uint16_t packed = uint16_t((n0 & 0xFu) | ((n1 & 0xFu) << 4) | ((n2 & 0xFu) << 8) | ((n3 & 0xFu) << 12));
        ((device uint16_t*)(dst_d + ph * 64ul))[lane] = packed;
        if ((lane & 3u) == 0u) {
            ((device uint8_t*)dst_s)[ph * 8ul + (lane >> 2)] = sb;
        }
    }
}

static inline float4 d2_kv_prepare_qkv(
    uint tok, uint h, bool is_q, bool is_k,
    device const float* q_in, device const float* k_in, device const float* v_in,
    device const float* q_norm_w, device const float* k_norm_w,
    device const float* rot_signs, device const int32_t* positions,
    device const uint32_t* active_mask, device float* kv_stash,
    constant D2KvStoreArgs& args, uint lane)
{
    const uint nq = args.n_q_heads;
    const uint nk = args.n_kv_heads;
    const uint64_t src_base = ((uint64_t)tok * (is_q ? nq : nk) + h) * 128u;
    float4 x = ((device const float4*)((is_q ? q_in : (is_k ? k_in : v_in)) + src_base))[lane];

    if (!is_q && args.use_stash != 0u) {
        const uint64_t stash_off = ((uint64_t)tok * 2u + (is_k ? 0u : 1u)) * (nk * 128u) + h * 128u;
        device float4* stp = (device float4*)(kv_stash + stash_off);
        if (active_mask[tok] != 0u) stp[lane] = x;
        else                        x = stp[lane];
    }

    if ((is_q && args.has_q_norm) || (is_k && args.has_k_norm)) {
        const float ss = simd_sum(dot(x, x));
        const float inv = metal::rsqrt(ss * (1.0f / 128.0f) + args.rms_eps);
        x = x * inv * ((device const float4*)(is_q ? q_norm_w : k_norm_w))[lane];
    }

    if ((is_q || is_k) && args.use_rope != 0u) {
        const float pos = (float)positions[tok];
        if (args.use_rope == 2u) {
            const uint p0 = 2u * lane;
            const float f0 = pos * pow(args.rope_theta, -((float)(p0 * 2u)) / 128.0f);
            const float f1 = pos * pow(args.rope_theta, -((float)((p0 + 1u) * 2u)) / 128.0f);
            const float c0 = cos(f0), s0 = sin(f0), c1 = cos(f1), s1 = sin(f1);
            x = float4(x.x * c0 - x.y * s0, x.x * s0 + x.y * c0,
                       x.z * c1 - x.w * s1, x.z * s1 + x.w * c1);
        } else {
            const float4 partner = simd_shuffle_xor(x, 16u);
            const uint base_d = (lane & 15u) * 4u;
            const float4 freqs = float4(
                pos * pow(args.rope_theta, -((float)(base_d + 0u) * 2.0f) / 128.0f),
                pos * pow(args.rope_theta, -((float)(base_d + 1u) * 2.0f) / 128.0f),
                pos * pow(args.rope_theta, -((float)(base_d + 2u) * 2.0f) / 128.0f),
                pos * pow(args.rope_theta, -((float)(base_d + 3u) * 2.0f) / 128.0f));
            const float4 cs = cos(freqs), sn = sin(freqs);
            x = (lane < 16u) ? (x * cs - partner * sn) : (partner * sn + x * cs);
        }
    }

    if (args.use_kv_rot != 0u) {
        if (args.has_rot_signs != 0u) x *= ((device const float4*)rot_signs)[lane];
        x = d2_fwht128_simd(x, lane);
    }
    return x;
}

kernel void d2_kv_store(
    device const float*      q_in        [[buffer(0)]],
    device const float*      k_in        [[buffer(1)]],
    device const float*      v_in        [[buffer(2)]],
    device const float*      q_norm_w    [[buffer(3)]],
    device const float*      k_norm_w    [[buffer(4)]],
    device const float*      rot_signs   [[buffer(5)]],
    device const int32_t*    positions   [[buffer(6)]],
    device const uint32_t*   tok_bt_off  [[buffer(7)]],
    device const uint32_t*   block_table [[buffer(8)]],
    device const uint32_t*   active_mask [[buffer(9)]],
    device float*            kv_stash    [[buffer(10)]],
    device half*             q_out_f16   [[buffer(11)]],
    device uint8_t*          k_data      [[buffer(12)]],
    device half*             k_scales    [[buffer(13)]],
    device uint8_t*          v_data      [[buffer(14)]],
    device half*             v_scales    [[buffer(15)]],
    constant D2KvStoreArgs&  args        [[buffer(16)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint tok = tgid.x;
    const uint hid = tgid.y;
    if (tok >= args.n_tokens || args.head_dim != 128u) return;
    const uint nq = args.n_q_heads;
    const uint nk = args.n_kv_heads;
    const bool is_q = (hid < nq);
    const bool is_k = (!is_q && hid < nq + nk);
    const uint h = is_q ? hid : (is_k ? (hid - nq) : (hid - nq - nk));

    const float4 x = d2_kv_prepare_qkv(
        tok, h, is_q, is_k, q_in, k_in, v_in, q_norm_w, k_norm_w, rot_signs,
        positions, active_mask, kv_stash, args, lane);

    if (is_q) {
        const uint64_t src_base = ((uint64_t)tok * nq + h) * 128u;
        ((device half4*)(q_out_f16 + src_base))[lane] = half4(x);
        return;
    }
    if (args.write_kv == 0u) return;

    const uint64_t ph = d2_kv_phys_head_idx(
        positions[tok], h, nk, args.kv_slot, args.kv_n_slots,
        args.block_tokens, tok_bt_off[tok], block_table);
    d2_kv_write_quant_head(x, ph, lane, args.kv_quant, is_k ? k_data : v_data, is_k ? k_scales : v_scales);
}

// Asymmetric per-loop KV writer: positions < n_sink write to BF16 (or F16 fallback) sink buffer;
// positions >= n_sink write to paged quantized tail buffer (Q4_0 / Q8_0 / NVFP4 / FP16).
// Sink layout: [kv_n_slots, n_sink, n_kv_heads, 128] (per sequence slot_id passed via seq_sink_off=tok_bt_off?
// Wait: block_table[tok_bt_off[tok]] holds physical block 0 for this sequence, so sinks live cleanly at
// block 0 slot or dedicated seq slot indexed via sink_slot = block_table[tok_bt_off[tok]] / caller slab!).
// Here sink buffers are indexed as ((kv_slot * n_sink + pos) * n_kv_heads + h) * 128 per sequence slab;
// caller binds the sequence's sink slab (offset by seq_id * kv_n_slots * n_sink * n_kv_heads * 256 B).
kernel void d2_kv_store_asym(
    device const float*      q_in        [[buffer(0)]],
    device const float*      k_in        [[buffer(1)]],
    device const float*      v_in        [[buffer(2)]],
    device const float*      q_norm_w    [[buffer(3)]],
    device const float*      k_norm_w    [[buffer(4)]],
    device const float*      rot_signs   [[buffer(5)]],
    device const int32_t*    positions   [[buffer(6)]],
    device const uint32_t*   tok_bt_off  [[buffer(7)]],
    device const uint32_t*   block_table [[buffer(8)]],
    device const uint32_t*   active_mask [[buffer(9)]],
    device float*            kv_stash    [[buffer(10)]],
    device half*             q_out_f16   [[buffer(11)]],
    device uint8_t*          k_data      [[buffer(12)]],
    device half*             k_scales    [[buffer(13)]],
    device uint8_t*          v_data      [[buffer(14)]],
    device half*             v_scales    [[buffer(15)]],
    constant D2KvStoreArgs&  args        [[buffer(16)]],
    device uint8_t*          k_sink      [[buffer(17)]],
    device uint8_t*          v_sink      [[buffer(18)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint tok = tgid.x;
    const uint hid = tgid.y;
    if (tok >= args.n_tokens || args.head_dim != 128u) return;
    const uint nq = args.n_q_heads;
    const uint nk = args.n_kv_heads;
    const bool is_q = (hid < nq);
    const bool is_k = (!is_q && hid < nq + nk);
    const uint h = is_q ? hid : (is_k ? (hid - nq) : (hid - nq - nk));

    const float4 x = d2_kv_prepare_qkv(
        tok, h, is_q, is_k, q_in, k_in, v_in, q_norm_w, k_norm_w, rot_signs,
        positions, active_mask, kv_stash, args, lane);

    if (is_q) {
        const uint64_t src_base = ((uint64_t)tok * nq + h) * 128u;
        ((device half4*)(q_out_f16 + src_base))[lane] = half4(x);
        return;
    }
    if (args.write_kv == 0u) return;

    const int pos = positions[tok];
    if (args.n_sink > 0u && pos >= 0 && (uint32_t)pos < args.n_sink) {
        const uint64_t sph = ((uint64_t)args.kv_slot * args.n_sink + (uint32_t)pos) * nk + h;
        device uint8_t* dst = is_k ? k_sink : v_sink;
        if (args.sink_is_f16 != 0u) {
            ((device half4*)(dst + sph * 256ul))[lane] = half4(x);
        } else {
            ((device bfloat4*)(dst + sph * 256ul))[lane] = bfloat4(x);
        }
        return;
    }

    const int tail_pos = pos - (int)args.tail_pos_offset;
    if (tail_pos < 0) return;
    const uint64_t ph = d2_kv_phys_head_idx(
        tail_pos, h, nk, args.kv_slot, args.kv_n_slots,
        args.block_tokens, tok_bt_off[tok], block_table);
    d2_kv_write_quant_head(x, ph, lane, args.kv_quant, is_k ? k_data : v_data, is_k ? k_scales : v_scales);
}

// Device-side paged KV block copy (for COW fork & rollback without CPU stall)
kernel void d2_kv_copy_blocks(
    device const uint32_t* src_blks [[buffer(0)]],
    device const uint32_t* dst_blks [[buffer(1)]],
    device uint8_t*        k_data   [[buffer(2)]],
    device half*           k_scales [[buffer(3)]],
    device uint8_t*        v_data   [[buffer(4)]],
    device half*           v_scales [[buffer(5)]],
    constant D2KvCopyBlkArgs& args  [[buffer(6)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint2 tiitg [[thread_position_in_threadgroup]],
    uint2 tgsz  [[threads_per_threadgroup]])
{
    const uint bi = tgid.x;
    if (bi >= args.n_blocks) return;
    const uint64_t sb = (uint64_t)src_blks[bi] * args.heads_per_block;
    const uint64_t db = (uint64_t)dst_blks[bi] * args.heads_per_block;
    const uint64_t d_bytes = (args.kv_quant == D2_KV_FP16) ? 256ul
                           : (args.kv_quant == D2_KV_Q8_0) ? 128ul : 64ul;
    const uint64_t s_bytes = (args.kv_quant == D2_KV_FP16) ? 0ul : 8ul;
    const uint64_t total_u4 = ((uint64_t)args.heads_per_block * d_bytes) >> 4;
    device uint4* kd = (device uint4*)(k_data + db * d_bytes);
    device const uint4* ks = (device const uint4*)(k_data + sb * d_bytes);
    device uint4* vd = (device uint4*)(v_data + db * d_bytes);
    device const uint4* vs = (device const uint4*)(v_data + sb * d_bytes);
    for (uint64_t i = tiitg.x; i < total_u4; i += tgsz.x) {
        kd[i] = ks[i];
        vd[i] = vs[i];
    }
    if (s_bytes > 0ul) {
        const uint64_t sc_u2 = ((uint64_t)args.heads_per_block * s_bytes) >> 3;
        device uint2* ksd = (device uint2*)((device uint8_t*)k_scales + db * s_bytes);
        device const uint2* kss = (device const uint2*)((device const uint8_t*)k_scales + sb * s_bytes);
        device uint2* vsd = (device uint2*)((device uint8_t*)v_scales + db * s_bytes);
        device const uint2* vss = (device const uint2*)((device const uint8_t*)v_scales + sb * s_bytes);
        for (uint64_t i = tiitg.x; i < sc_u2; i += tgsz.x) {
            ksd[i] = kss[i];
            vsd[i] = vss[i];
        }
    }
}

kernel void d2_tap_copy(
    device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
    constant D2TapCopyArgs& args [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= args.hidden_size || gid.y >= args.n_tokens) return;
    dst[((uint64_t)gid.y * args.n_taps + args.tap_idx) * args.hidden_size + gid.x] =
        src[(uint64_t)gid.y * args.hidden_size + gid.x];
}
