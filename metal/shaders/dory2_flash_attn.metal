// Dory 2.0 Single-Pass Fused NoPE GQA FlashAttention (H_q=24, H_kv=8, d_h=128)
//   - NoPE, zero QK-norm, scale = 1/sqrt(128) = 0.08838834764831843
//   - FP32 online softmax in base-2, split-KV for long ctx, paged COW block tables
//   - uint64_t tree ancestor masks (tot <= 64) on BOTH decode_split AND decode_gqa3!
//   - Vectorized SoA loads for FP16 (256B), Q8_0 (128B+8B), Q4_0 (64B+8B), NVFP4 (64B+8B)
//   - asym_loop Path 2 single-pass fused BF16/F16 N_sink=32 prologue + Q4_0/Q8_0/NVFP4 tail
//     (accumulates/rescales strictly in float4, never bfloat4 *= float!)
//   - asym_loop Path 1 dual-cache merge kernel (d2_fa_merge_sink_tail) for parity oracle
//   - Tiled prefill FlashAttention (d2_fa_prefill_gqa3, BQ=16, BKV=16, 8 KiB TG mem, 48x KV reuse)
//   - Honors use_kv_rot=0 fast path when R_K/R_V are folded offline into weights
// Pure MSL 4.0 — zero external dependencies.

#include "dory2_quant.h"

struct D2FlashAttnArgs {
    uint32_t n_q_tokens;     // M
    uint32_t n_q_heads;      // 24
    uint32_t n_kv_heads;     // 8 (GQA 3:1)
    uint32_t head_dim;       // 128
    uint32_t kv_quant;       // D2_KV_FP16 / Q8_0 / Q4_0 / NVFP4
    uint32_t kv_slot;        // mapped full-attn KV slot
    uint32_t kv_n_slots;     // total active full-attn KV slots
    uint32_t block_tokens;   // e.g. 16
    uint32_t n_splits;       // Split-KV (>= 1)
    uint32_t use_tree_mask;  // 0 = causal, 1 = uint64_t anc_masks for q/k >= tree_pos0
    uint32_t tree_pos0;      // starting logical pos of tree block
    uint32_t use_kv_rot;     // 0 (offline-folded R_K/R_V or plain), 1 (online FWHT-128 inverse)
    uint32_t has_rot_signs;  // 0/1
    float    scale;          // 0.08838834764831843f (1/sqrt(128))
    uint32_t n_sink;         // BF16/F16 prefix sink token count (0=off, 32=asym_loop)
    uint32_t sink_is_f16;    // 0 = BF16 sinks (M5 Pro default), 1 = F16 fallback
};

static inline float4 d2_fa_load_head4_spec(
    uint64_t ph, uint lane, uint32_t kvq,
    device const uint8_t* data, device const half* scales)
{
    if (kvq == D2_KV_FP16) {
        return float4(((device const half4*)(data + ph * 256ul))[lane]);
    }
    if (kvq == D2_KV_Q8_0) {
        const float d = (float)scales[ph * 4ul + (lane >> 3)];
        const char4 q = ((device const char4*)(data + ph * 128ul))[lane];
        return float4(q) * d;
    }
    if (kvq == D2_KV_NVFP4) {
        // 8 groups of 16 elems = 4 lanes x float4 per group; 64B data + 8B E4M3FN scales
        const uint8_t sb = ((device const uint8_t*)scales)[ph * 8ul + (lane >> 2)];
        const float sc = d2_e4m3_to_f32_scaled(sb) * 128.0f;
        const uint16_t pk = ((device const uint16_t*)(data + ph * 64ul))[lane];
        return d2_nvfp4_byte2_to_f32x4(uint8_t(pk & 0xFFu), uint8_t(pk >> 8)) * sc;
    }
    // Q4_0 SoA: 64B/head (16B-aligned per head, 4B-aligned uint32_t load per lane!)
    const uint blk = lane >> 3;
    const uint sl  = lane & 7u;
    const bool hi  = (sl >= 4u);
    const uint32_t w = *((device const uint32_t*)(data + ph * 64ul + blk * 16u + (sl & 3u) * 4u));
    const uchar4 b = as_type<uchar4>(w);
    const float d = (float)scales[ph * 4ul + blk];
    return (float4(hi ? (b >> 4) : (b & 0x0Fu)) - 8.0f) * d;
}

static inline float4 d2_fa_load_head4(
    uint64_t ph, uint lane, uint32_t kv_quant,
    device const uint8_t* data, device const half* scales)
{
    if (kv_quant == D2_KV_FP16)  return d2_fa_load_head4_spec(ph, lane, D2_KV_FP16, data, scales);
    if (kv_quant == D2_KV_Q8_0)  return d2_fa_load_head4_spec(ph, lane, D2_KV_Q8_0, data, scales);
    if (kv_quant == D2_KV_NVFP4) return d2_fa_load_head4_spec(ph, lane, D2_KV_NVFP4, data, scales);
    return d2_fa_load_head4_spec(ph, lane, D2_KV_Q4_0, data, scales);
}

static inline float4 d2_fa_load_sink4(
    uint64_t sph, uint lane, uint32_t sink_is_f16, device const uint8_t* sink)
{
    if (sink_is_f16 != 0u) {
        return float4(((device const half4*)(sink + sph * 256ul))[lane]);
    }
    return float4(((device const bfloat4*)(sink + sph * 256ul))[lane]);
}

// ---------------------------------------------------------------------------
// 1. General 1-SG-per-(q_tok, q_head, split) decode FlashAttention
//    Supports FP16, Q8_0, Q4_0, NVFP4, paged COW, split-KV, uint64_t tree masks.
// ---------------------------------------------------------------------------
kernel void d2_fa_decode_split(
    device const half*       q_buf       [[buffer(0)]],
    device const uint8_t*    k_data      [[buffer(1)]],
    device const half*       k_scales    [[buffer(2)]],
    device const uint8_t*    v_data      [[buffer(3)]],
    device const half*       v_scales    [[buffer(4)]],
    device const uint32_t*   block_table [[buffer(5)]],
    device const int32_t*    positions   [[buffer(6)]],
    device const uint32_t*   tok_bt_off  [[buffer(7)]],
    device const uint32_t*   tok_kv_len  [[buffer(8)]],
    device const uint64_t*   anc_masks   [[buffer(9)]],
    device const float*      rot_signs   [[buffer(10)]],
    device float*            out_buf     [[buffer(11)]],
    device float*            partial_sm  [[buffer(12)]],
    constant D2FlashAttnArgs& args       [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr float kLog2e = 1.4426950408889634f;
    const uint qh    = tgid.x;
    const uint q_tok = tgid.y;
    const uint split = tgid.z;
    if (qh >= args.n_q_heads || q_tok >= args.n_q_tokens || split >= max(1u, args.n_splits)) return;
    if (args.head_dim != 128u) return;

    const uint gqa = args.n_q_heads / args.n_kv_heads;
    const uint kv_h = qh / gqa;
    const int q_pos  = positions[q_tok];
    const int kv_len = (int)tok_kv_len[q_tok];
    const int kv_hi  = args.use_tree_mask ? (kv_len - 1) : min(q_pos, kv_len - 1);
    const int span   = max(0, kv_hi + 1);
    const int n_sp   = max(1, (int)args.n_splits);
    const int chunk  = (span + n_sp - 1) / n_sp;
    const int k_beg  = (int)split * chunk;
    const int k_end  = min(kv_hi + 1, k_beg + chunk);

    const float4 qv = float4(((device const half4*)(q_buf + ((uint64_t)q_tok * args.n_q_heads + qh) * 128ul))[lane])
                      * (args.scale * kLog2e);
    float4 o_acc = float4(0.0f);
    float M_run = -INFINITY;
    float S_run = 0.0f;
    const uint bt_off = tok_bt_off[q_tok];
    const uint64_t tree_mask = args.use_tree_mask ? anc_masks[q_tok] : (~0ul);
    const int t0 = (int)args.tree_pos0;

    if (k_beg < k_end) {
        const uint bt = args.block_tokens;
        const int blk_lo = k_beg / (int)bt;
        const int blk_hi = (k_end - 1) / (int)bt;
        const uint64_t slot_stride = (uint64_t)args.kv_n_slots * bt * args.n_kv_heads;
        const uint64_t slot_off = (uint64_t)args.kv_slot * bt * args.n_kv_heads + kv_h;
        for (int blk = blk_lo; blk <= blk_hi; ++blk) {
            const uint32_t phys_blk = block_table[bt_off + (uint32_t)blk];
            const uint64_t ph_blk = (uint64_t)phys_blk * slot_stride + slot_off;
            const int base_kp = blk * (int)bt;
            const int r_lo = max(0, k_beg - base_kp);
            const int r_hi = min((int)bt, k_end - base_kp);
            for (int r = r_lo; r < r_hi; ++r) {
                const int kp = base_kp + r;
                if (args.use_tree_mask && kp >= t0) {
                    const uint k_idx = (uint)(kp - t0);
                    if (k_idx >= 64u || ((tree_mask >> k_idx) & 1ul) == 0u) continue;
                } else if (!args.use_tree_mask && kp > q_pos) {
                    continue;
                }
                const uint64_t ph = ph_blk + (uint64_t)r * args.n_kv_heads;
                const float4 kv = d2_fa_load_head4(ph, lane, args.kv_quant, k_data, k_scales);
                const float4 vv = d2_fa_load_head4(ph, lane, args.kv_quant, v_data, v_scales);
                const float score = simd_sum(dot(qv, kv));
                const float m_new = max(M_run, score);
                const float alpha = (S_run > 0.0f) ? fast::exp2(M_run - m_new) : 0.0f;
                const float beta  = fast::exp2(score - m_new);
                S_run = fma(S_run, alpha, beta);
                o_acc = fma(o_acc, alpha, beta * vv);
                M_run = m_new;
            }
        }
    }

    if (n_sp == 1) {
        float4 o = (S_run > 0.0f) ? (o_acc / S_run) : float4(0.0f);
        if (args.use_kv_rot != 0u) {
            o = d2_fwht128_simd(o, lane);
            if (args.has_rot_signs != 0u) o *= ((device const float4*)rot_signs)[lane];
        }
        ((device float4*)(out_buf + ((uint64_t)q_tok * args.n_q_heads + qh) * 128ul))[lane] = o;
    } else {
        const uint64_t base = (((uint64_t)q_tok * args.n_q_heads + qh) * (uint32_t)n_sp + split);
        ((device float4*)(out_buf + base * 128ul))[lane] = o_acc;
        if (lane == 0u) {
            partial_sm[base * 2ul + 0u] = S_run;
            partial_sm[base * 2ul + 1u] = M_run;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Split-KV merge + single inverse FWHT-128 (if use_kv_rot != 0)
// ---------------------------------------------------------------------------
kernel void d2_fa_split_reduce(
    device const float*      partial_o   [[buffer(0)]],
    device const float*      partial_sm  [[buffer(1)]],
    device const float*      rot_signs   [[buffer(2)]],
    device float*            out_buf     [[buffer(3)]],
    constant D2FlashAttnArgs& args       [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint qh = tgid.x, q_tok = tgid.y;
    if (qh >= args.n_q_heads || q_tok >= args.n_q_tokens) return;
    const uint n_sp = max(1u, args.n_splits);
    const uint64_t base = ((uint64_t)q_tok * args.n_q_heads + qh) * n_sp;

    float m_max = -INFINITY;
    for (uint s = 0u; s < n_sp; ++s) {
        if (partial_sm[(base + s) * 2ul + 0u] > 0.0f) {
            m_max = max(m_max, partial_sm[(base + s) * 2ul + 1u]);
        }
    }
    float4 o_acc = float4(0.0f);
    float s_tot = 0.0f;
    for (uint s = 0u; s < n_sp; ++s) {
        const float ls = partial_sm[(base + s) * 2ul + 0u];
        if (ls <= 0.0f) continue;
        const float w = fast::exp2(partial_sm[(base + s) * 2ul + 1u] - m_max);
        s_tot = fma(ls, w, s_tot);
        o_acc = fma(((device const float4*)(partial_o + (base + s) * 128ul))[lane], w, o_acc);
    }
    float4 o = (s_tot > 0.0f) ? (o_acc / s_tot) : float4(0.0f);
    if (args.use_kv_rot != 0u) {
        o = d2_fwht128_simd(o, lane);
        if (args.has_rot_signs != 0u) o *= ((device const float4*)rot_signs)[lane];
    }
    ((device float4*)(out_buf + ((uint64_t)q_tok * args.n_q_heads + qh) * 128ul))[lane] = o;
}

// Direct-FP16 Split-KV reducer (skips separate p_cast_f16 launch on decode FA!)
kernel void d2_fa_split_reduce_f16(
    device const float*      partial_o   [[buffer(0)]],
    device const float*      partial_sm  [[buffer(1)]],
    device const float*      rot_signs   [[buffer(2)]],
    device half*             out_f16     [[buffer(3)]],
    constant D2FlashAttnArgs& args       [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint qh = tgid.x, q_tok = tgid.y;
    if (qh >= args.n_q_heads || q_tok >= args.n_q_tokens) return;
    const uint n_sp = max(1u, args.n_splits);
    const uint64_t base = ((uint64_t)q_tok * args.n_q_heads + qh) * n_sp;

    float m_max = -INFINITY;
    for (uint s = 0u; s < n_sp; ++s) {
        if (partial_sm[(base + s) * 2ul + 0u] > 0.0f) {
            m_max = max(m_max, partial_sm[(base + s) * 2ul + 1u]);
        }
    }
    float4 o_acc = float4(0.0f);
    float s_tot = 0.0f;
    for (uint s = 0u; s < n_sp; ++s) {
        const float ls = partial_sm[(base + s) * 2ul + 0u];
        if (ls <= 0.0f) continue;
        const float w = fast::exp2(partial_sm[(base + s) * 2ul + 1u] - m_max);
        s_tot = fma(ls, w, s_tot);
        o_acc = fma(((device const float4*)(partial_o + (base + s) * 128ul))[lane], w, o_acc);
    }
    float4 o = (s_tot > 0.0f) ? (o_acc / s_tot) : float4(0.0f);
    if (args.use_kv_rot != 0u) {
        o = d2_fwht128_simd(o, lane);
        if (args.has_rot_signs != 0u) o *= ((device const float4*)rot_signs)[lane];
    }
    ((device half4*)(out_f16 + ((uint64_t)q_tok * args.n_q_heads + qh) * 128ul))[lane] = half4(o);
}

// ---------------------------------------------------------------------------
// 3. Path 1 Dual-Cache Online-Softmax Merge (BF16 sink + Q4_0 tail parity oracle)
//    o_sink/sm_sink and o_tail/sm_tail hold unnormalized (O, l_sum, m_max_ln2).
// ---------------------------------------------------------------------------
kernel void d2_fa_merge_sink_tail(
    device const float*       o_sink     [[buffer(0)]],
    device const float*       sm_sink    [[buffer(1)]],
    device const float*       o_tail     [[buffer(2)]],
    device const float*       sm_tail    [[buffer(3)]],
    device const float*       rot_signs  [[buffer(4)]],
    device float*             out_buf    [[buffer(5)]],
    constant D2FlashAttnArgs& args       [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint qh = tgid.x, q_tok = tgid.y;
    if (qh >= args.n_q_heads || q_tok >= args.n_q_tokens) return;
    const uint64_t idx = (uint64_t)q_tok * args.n_q_heads + qh;
    const float ls = sm_sink[idx * 2ul + 0u];
    const float ms = sm_sink[idx * 2ul + 1u];
    const float lt = sm_tail[idx * 2ul + 0u];
    const float mt = sm_tail[idx * 2ul + 1u];

    float4 o = float4(0.0f);
    if (ls > 0.0f || lt > 0.0f) {
        const float m = max((ls > 0.0f) ? ms : -INFINITY, (lt > 0.0f) ? mt : -INFINITY);
        const float ws = (ls > 0.0f) ? fast::exp2(ms - m) : 0.0f;
        const float wt = (lt > 0.0f) ? fast::exp2(mt - m) : 0.0f;
        const float denom = fma(ls, ws, lt * wt);
        const float4 os = (ls > 0.0f) ? ((device const float4*)(o_sink + idx * 128ul))[lane] : float4(0.0f);
        const float4 ot = (lt > 0.0f) ? ((device const float4*)(o_tail + idx * 128ul))[lane] : float4(0.0f);
        o = (denom > 0.0f) ? (fma(os, ws, ot * wt) / denom) : float4(0.0f);
    }
    if (args.use_kv_rot != 0u) {
        o = d2_fwht128_simd(o, lane);
        if (args.has_rot_signs != 0u) o *= ((device const float4*)rot_signs)[lane];
    }
    ((device float4*)(out_buf + idx * 128ul))[lane] = o;
}

// ---------------------------------------------------------------------------
// 4. GQA 3:1 Specialized Decode FlashAttention (FP16 / Q8_0 / Q4_0 / NVFP4)
//    Fixes starter tree-mask omission + vectorized Q4_0 uint32_t loads.
// ---------------------------------------------------------------------------
template <uint32_t KVQ>
static inline void d2_fa_gqa3_step4(
    uint64_t ph0, uint32_t step, uint lane,
    device const uint8_t* k_data, device const half* k_scales,
    device const uint8_t* v_data, device const half* v_scales,
    float4 qv0, float4 qv1, float4 qv2,
    thread float4& o0, thread float4& o1, thread float4& o2,
    thread float& M0, thread float& M1, thread float& M2,
    thread float& S0, thread float& S1, thread float& S2)
{
    const uint64_t p0 = ph0;
    const uint64_t p1 = ph0 + step;
    const uint64_t p2 = ph0 + step * 2ul;
    const uint64_t p3 = ph0 + step * 3ul;

    const float4 k0 = d2_fa_load_head4_spec(p0, lane, KVQ, k_data, k_scales);
    const float4 k1 = d2_fa_load_head4_spec(p1, lane, KVQ, k_data, k_scales);
    const float4 k2 = d2_fa_load_head4_spec(p2, lane, KVQ, k_data, k_scales);
    const float4 k3 = d2_fa_load_head4_spec(p3, lane, KVQ, k_data, k_scales);

    // Issue V loads BEFORE the 12 dependent simd_sum + 15 exp2 ops to overlap K/V DRAM latency!
    half4 vh0, vh1, vh2, vh3;
    float4 v0, v1, v2, v3;
    if constexpr (KVQ == D2_KV_FP16) {
        vh0 = ((device const half4*)(v_data + p0 * 256ul))[lane];
        vh1 = ((device const half4*)(v_data + p1 * 256ul))[lane];
        vh2 = ((device const half4*)(v_data + p2 * 256ul))[lane];
        vh3 = ((device const half4*)(v_data + p3 * 256ul))[lane];
    } else {
        v0 = d2_fa_load_head4_spec(p0, lane, KVQ, v_data, v_scales);
        v1 = d2_fa_load_head4_spec(p1, lane, KVQ, v_data, v_scales);
        v2 = d2_fa_load_head4_spec(p2, lane, KVQ, v_data, v_scales);
        v3 = d2_fa_load_head4_spec(p3, lane, KVQ, v_data, v_scales);
    }

    const float s0_0 = simd_sum(dot(qv0, k0)), s0_1 = simd_sum(dot(qv0, k1)), s0_2 = simd_sum(dot(qv0, k2)), s0_3 = simd_sum(dot(qv0, k3));
    const float s1_0 = simd_sum(dot(qv1, k0)), s1_1 = simd_sum(dot(qv1, k1)), s1_2 = simd_sum(dot(qv1, k2)), s1_3 = simd_sum(dot(qv1, k3));
    const float s2_0 = simd_sum(dot(qv2, k0)), s2_1 = simd_sum(dot(qv2, k1)), s2_2 = simd_sum(dot(qv2, k2)), s2_3 = simd_sum(dot(qv2, k3));

    const float m0_n = max(M0, max(max(s0_0, s0_1), max(s0_2, s0_3)));
    const float m1_n = max(M1, max(max(s1_0, s1_1), max(s1_2, s1_3)));
    const float m2_n = max(M2, max(max(s2_0, s2_1), max(s2_2, s2_3)));

    const float a0 = (S0 > 0.0f) ? fast::exp2(M0 - m0_n) : 0.0f;
    const float a1 = (S1 > 0.0f) ? fast::exp2(M1 - m1_n) : 0.0f;
    const float a2 = (S2 > 0.0f) ? fast::exp2(M2 - m2_n) : 0.0f;

    const float b0_0 = fast::exp2(s0_0 - m0_n), b0_1 = fast::exp2(s0_1 - m0_n), b0_2 = fast::exp2(s0_2 - m0_n), b0_3 = fast::exp2(s0_3 - m0_n);
    const float b1_0 = fast::exp2(s1_0 - m1_n), b1_1 = fast::exp2(s1_1 - m1_n), b1_2 = fast::exp2(s1_2 - m1_n), b1_3 = fast::exp2(s1_3 - m1_n);
    const float b2_0 = fast::exp2(s2_0 - m2_n), b2_1 = fast::exp2(s2_1 - m2_n), b2_2 = fast::exp2(s2_2 - m2_n), b2_3 = fast::exp2(s2_3 - m2_n);

    if constexpr (KVQ == D2_KV_FP16) {
        v0 = float4(vh0); v1 = float4(vh1); v2 = float4(vh2); v3 = float4(vh3);
    }

    o0 = fma(o0, a0, fma(b0_0, v0, fma(b0_1, v1, fma(b0_2, v2, b0_3 * v3))));
    o1 = fma(o1, a1, fma(b1_0, v0, fma(b1_1, v1, fma(b1_2, v2, b1_3 * v3))));
    o2 = fma(o2, a2, fma(b2_0, v0, fma(b2_1, v1, fma(b2_2, v2, b2_3 * v3))));
    S0 = fma(S0, a0, (b0_0 + b0_1) + (b0_2 + b0_3));
    S1 = fma(S1, a1, (b1_0 + b1_1) + (b1_2 + b1_3));
    S2 = fma(S2, a2, (b2_0 + b2_1) + (b2_2 + b2_3));
    M0 = m0_n; M1 = m1_n; M2 = m2_n;
}

template <uint32_t KVQ, bool TREE_MASK>
static inline void d2_fa_gqa3_loop(
    int k_beg, int k_end, uint32_t bt_off, uint32_t kv_h,
    int tree_pos0, uint64_t tree_mask,
    device const uint8_t* k_data, device const half* k_scales,
    device const uint8_t* v_data, device const half* v_scales,
    device const uint32_t* block_table, constant D2FlashAttnArgs& args,
    float4 qv0, float4 qv1, float4 qv2, uint lane,
    thread float4& o0, thread float4& o1, thread float4& o2,
    thread float& M0, thread float& M1, thread float& M2,
    thread float& S0, thread float& S1, thread float& S2)
{
    if (k_beg >= k_end) return;
    const uint bt = args.block_tokens;
    const uint nkh = args.n_kv_heads;
    const int blk_lo = k_beg / (int)bt;
    const int blk_hi = (k_end - 1) / (int)bt;
    const uint64_t slot_stride = (uint64_t)args.kv_n_slots * bt * nkh;
    const uint64_t slot_off = (uint64_t)args.kv_slot * bt * nkh + kv_h;
    for (int blk = blk_lo; blk <= blk_hi; ++blk) {
        const uint32_t phys_blk = block_table[bt_off + (uint32_t)blk];
        const uint64_t ph_blk = (uint64_t)phys_blk * slot_stride + slot_off;
        const int base_kp = blk * (int)bt;
        const int r_lo = max(0, k_beg - base_kp);
        const int r_hi = min((int)bt, k_end - base_kp);
        int r = r_lo;
        if constexpr (!TREE_MASK) {
            for (; r + 3 < r_hi; r += 4) {
                d2_fa_gqa3_step4<KVQ>(ph_blk + (uint64_t)r * nkh, nkh, lane,
                                      k_data, k_scales, v_data, v_scales,
                                      qv0, qv1, qv2, o0, o1, o2, M0, M1, M2, S0, S1, S2);
            }
        }
        for (; r < r_hi; ++r) {
            if constexpr (TREE_MASK) {
                const int kp = base_kp + r;
                if (kp >= tree_pos0) {
                    const uint k_idx = (uint)(kp - tree_pos0);
                    if (k_idx >= 64u || ((tree_mask >> k_idx) & 1ul) == 0u) continue;
                }
            }
            const uint64_t ph = ph_blk + (uint64_t)r * nkh;
            const float4 kv = d2_fa_load_head4_spec(ph, lane, KVQ, k_data, k_scales);
            const float4 vv = d2_fa_load_head4_spec(ph, lane, KVQ, v_data, v_scales);
            const float s0 = simd_sum(dot(qv0, kv));
            const float s1 = simd_sum(dot(qv1, kv));
            const float s2 = simd_sum(dot(qv2, kv));
            const float m0 = max(M0, s0), m1 = max(M1, s1), m2 = max(M2, s2);
            const float a0 = (S0 > 0.0f) ? fast::exp2(M0 - m0) : 0.0f;
            const float a1 = (S1 > 0.0f) ? fast::exp2(M1 - m1) : 0.0f;
            const float a2 = (S2 > 0.0f) ? fast::exp2(M2 - m2) : 0.0f;
            const float b0 = fast::exp2(s0 - m0), b1 = fast::exp2(s1 - m1), b2 = fast::exp2(s2 - m2);
            S0 = fma(S0, a0, b0); o0 = fma(o0, a0, b0 * vv); M0 = m0;
            S1 = fma(S1, a1, b1); o1 = fma(o1, a1, b1 * vv); M1 = m1;
            S2 = fma(S2, a2, b2); o2 = fma(o2, a2, b2 * vv); M2 = m2;
        }
    }
}

static inline void d2_fa_gqa3_emit(
    uint64_t q_base, uint q_tok, uint qh0, uint split, uint n_sp, uint lane,
    device const float* rot_signs, device float* out_buf, device float* partial_sm,
    constant D2FlashAttnArgs& args,
    float4 o0, float4 o1, float4 o2,
    float M0, float M1, float M2,
    float S0, float S1, float S2)
{
    if (n_sp == 1u) {
        const float4 rs = (args.use_kv_rot != 0u && args.has_rot_signs != 0u) ? ((device const float4*)rot_signs)[lane] : float4(1.0f);
        float4 res0 = (S0 > 0.0f) ? (o0 / S0) : float4(0.0f);
        float4 res1 = (S1 > 0.0f) ? (o1 / S1) : float4(0.0f);
        float4 res2 = (S2 > 0.0f) ? (o2 / S2) : float4(0.0f);
        if (args.use_kv_rot != 0u) {
            res0 = d2_fwht128_simd(res0, lane) * rs;
            res1 = d2_fwht128_simd(res1, lane) * rs;
            res2 = d2_fwht128_simd(res2, lane) * rs;
        }
        ((device float4*)(out_buf + q_base +   0ul))[lane] = res0;
        ((device float4*)(out_buf + q_base + 128ul))[lane] = res1;
        ((device float4*)(out_buf + q_base + 256ul))[lane] = res2;
    } else {
        const uint64_t b0 = ((uint64_t)q_tok * args.n_q_heads + qh0 + 0u) * n_sp + split;
        const uint64_t b1 = ((uint64_t)q_tok * args.n_q_heads + qh0 + 1u) * n_sp + split;
        const uint64_t b2 = ((uint64_t)q_tok * args.n_q_heads + qh0 + 2u) * n_sp + split;
        ((device float4*)(out_buf + b0 * 128ul))[lane] = o0;
        ((device float4*)(out_buf + b1 * 128ul))[lane] = o1;
        ((device float4*)(out_buf + b2 * 128ul))[lane] = o2;
        if (lane == 0u) {
            partial_sm[b0 * 2ul + 0u] = S0; partial_sm[b0 * 2ul + 1u] = M0;
            partial_sm[b1 * 2ul + 0u] = S1; partial_sm[b1 * 2ul + 1u] = M1;
            partial_sm[b2 * 2ul + 0u] = S2; partial_sm[b2 * 2ul + 1u] = M2;
        }
    }
}

kernel void d2_fa_decode_gqa3(
    device const half*       q_buf       [[buffer(0)]],
    device const uint8_t*    k_data      [[buffer(1)]],
    device const half*       k_scales    [[buffer(2)]],
    device const uint8_t*    v_data      [[buffer(3)]],
    device const half*       v_scales    [[buffer(4)]],
    device const uint32_t*   block_table [[buffer(5)]],
    device const int32_t*    positions   [[buffer(6)]],
    device const uint32_t*   tok_bt_off  [[buffer(7)]],
    device const uint32_t*   tok_kv_len  [[buffer(8)]],
    device const uint64_t*   anc_masks   [[buffer(9)]],
    device const float*      rot_signs   [[buffer(10)]],
    device float*            out_buf     [[buffer(11)]],
    device float*            partial_sm  [[buffer(12)]],
    constant D2FlashAttnArgs& args       [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr float kLog2e = 1.4426950408889634f;
    const uint kv_h  = tgid.x;
    const uint q_tok = tgid.y;
    const uint split = tgid.z;
    if (kv_h >= args.n_kv_heads || q_tok >= args.n_q_tokens || split >= max(1u, args.n_splits)) return;
    if (args.head_dim != 128u || args.n_q_heads != args.n_kv_heads * 3u) return;

    const uint qh0   = kv_h * 3u;
    const int q_pos  = positions[q_tok];
    const int kv_len = (int)tok_kv_len[q_tok];
    const int kv_hi  = args.use_tree_mask ? (kv_len - 1) : min(q_pos, kv_len - 1);
    const int span   = max(0, kv_hi + 1);
    const int n_sp   = max(1, (int)args.n_splits);
    const int chunk  = (n_sp > 1) ? max(128, (span + n_sp - 1) / n_sp) : span;
    const int k_beg  = (int)split * chunk;
    const int k_end  = min(kv_hi + 1, k_beg + chunk);
    const uint64_t q_base = ((uint64_t)q_tok * args.n_q_heads + qh0) * 128ul;

    if (k_beg >= k_end) {
        d2_fa_gqa3_emit(q_base, q_tok, qh0, split, (uint)n_sp, lane, rot_signs, out_buf, partial_sm, args,
                        float4(0.0f), float4(0.0f), float4(0.0f), -INFINITY, -INFINITY, -INFINITY, 0.0f, 0.0f, 0.0f);
        return;
    }

    const float sc = args.scale * kLog2e;
    const float4 qv0 = float4(((device const half4*)(q_buf + q_base +   0ul))[lane]) * sc;
    const float4 qv1 = float4(((device const half4*)(q_buf + q_base + 128ul))[lane]) * sc;
    const float4 qv2 = float4(((device const half4*)(q_buf + q_base + 256ul))[lane]) * sc;

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);
    float M0 = -INFINITY, M1 = -INFINITY, M2 = -INFINITY;
    float S0 = 0.0f, S1 = 0.0f, S2 = 0.0f;

    const uint bt_off = tok_bt_off[q_tok];
    const uint64_t tmask = args.use_tree_mask ? anc_masks[q_tok] : (~0ul);
    const int t0 = (int)args.tree_pos0;

    if (args.use_tree_mask != 0u) {
        if (args.kv_quant == D2_KV_FP16)
            d2_fa_gqa3_loop<D2_KV_FP16, true>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
        else if (args.kv_quant == D2_KV_Q8_0)
            d2_fa_gqa3_loop<D2_KV_Q8_0, true>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
        else if (args.kv_quant == D2_KV_NVFP4)
            d2_fa_gqa3_loop<D2_KV_NVFP4, true>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
        else
            d2_fa_gqa3_loop<D2_KV_Q4_0, true>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
    } else {
        if (args.kv_quant == D2_KV_FP16)
            d2_fa_gqa3_loop<D2_KV_FP16, false>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
        else if (args.kv_quant == D2_KV_Q8_0)
            d2_fa_gqa3_loop<D2_KV_Q8_0, false>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
        else if (args.kv_quant == D2_KV_NVFP4)
            d2_fa_gqa3_loop<D2_KV_NVFP4, false>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
        else
            d2_fa_gqa3_loop<D2_KV_Q4_0, false>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
    }

    d2_fa_gqa3_emit(q_base, q_tok, qh0, split, (uint)n_sp, lane, rot_signs, out_buf, partial_sm, args,
                    o0, o1, o2, M0, M1, M2, S0, S1, S2);
}

// ---------------------------------------------------------------------------
// 5. Path 2 Single-Pass Fused asym_loop Decode FlashAttention (BF16/F16 sinks + tail)
//    Only split == 0 executes the sink prologue [0 .. min(n_sink, kv_hi + 1)).
//    All splits stream tail [max(n_sink, ...)). Strictly float4 accumulation/rescale!
//    k_sink/v_sink layout: [kv_n_slots, n_sink, n_kv_heads, 128] for the sequence slab.
// ---------------------------------------------------------------------------
kernel void d2_fa_decode_gqa3_sink(
    device const half*       q_buf       [[buffer(0)]],
    device const uint8_t*    k_data      [[buffer(1)]],
    device const half*       k_scales    [[buffer(2)]],
    device const uint8_t*    v_data      [[buffer(3)]],
    device const half*       v_scales    [[buffer(4)]],
    device const uint32_t*   block_table [[buffer(5)]],
    device const int32_t*    positions   [[buffer(6)]],
    device const uint32_t*   tok_bt_off  [[buffer(7)]],
    device const uint32_t*   tok_kv_len  [[buffer(8)]],
    device const uint64_t*   anc_masks   [[buffer(9)]],
    device const float*      rot_signs   [[buffer(10)]],
    device float*            out_buf     [[buffer(11)]],
    device float*            partial_sm  [[buffer(12)]],
    constant D2FlashAttnArgs& args       [[buffer(13)]],
    device const uint8_t*    k_sink      [[buffer(14)]],
    device const uint8_t*    v_sink      [[buffer(15)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr float kLog2e = 1.4426950408889634f;
    const uint kv_h  = tgid.x;
    const uint q_tok = tgid.y;
    const uint split = tgid.z;
    if (kv_h >= args.n_kv_heads || q_tok >= args.n_q_tokens || split >= max(1u, args.n_splits)) return;
    if (args.head_dim != 128u || args.n_q_heads != args.n_kv_heads * 3u) return;

    const uint qh0    = kv_h * 3u;
    const int q_pos   = positions[q_tok];
    const int kv_len  = (int)tok_kv_len[q_tok];
    const int kv_hi   = args.use_tree_mask ? (kv_len - 1) : min(q_pos, kv_len - 1);
    const int n_sink  = (int)args.n_sink;
    const int sink_end = min(n_sink, max(0, kv_hi + 1));
    const int tail_lo  = n_sink;
    const int tail_span = max(0, kv_hi + 1 - tail_lo);
    const int n_sp    = max(1, (int)args.n_splits);
    const int chunk   = (n_sp > 1) ? max(128, (tail_span + n_sp - 1) / n_sp) : tail_span;
    const int k_beg   = tail_lo + (int)split * chunk;
    const int k_end   = min(kv_hi + 1, k_beg + chunk);
    const bool do_sink = (split == 0u && sink_end > 0);
    const uint64_t q_base = ((uint64_t)q_tok * args.n_q_heads + qh0) * 128ul;

    if (!do_sink && k_beg >= k_end) {
        d2_fa_gqa3_emit(q_base, q_tok, qh0, split, (uint)n_sp, lane, rot_signs, out_buf, partial_sm, args,
                        float4(0.0f), float4(0.0f), float4(0.0f), -INFINITY, -INFINITY, -INFINITY, 0.0f, 0.0f, 0.0f);
        return;
    }

    const float sc = args.scale * kLog2e;
    const float4 qv0 = float4(((device const half4*)(q_buf + q_base +   0ul))[lane]) * sc;
    const float4 qv1 = float4(((device const half4*)(q_buf + q_base + 128ul))[lane]) * sc;
    const float4 qv2 = float4(((device const half4*)(q_buf + q_base + 256ul))[lane]) * sc;

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);
    float M0 = -INFINITY, M1 = -INFINITY, M2 = -INFINITY;
    float S0 = 0.0f, S1 = 0.0f, S2 = 0.0f;

    const uint64_t tmask = args.use_tree_mask ? anc_masks[q_tok] : (~0ul);
    const int t0 = (int)args.tree_pos0;

    // BF16 (or F16 fallback) sink prologue loop (strictly FP32 math, 4-token batched!)
    if (do_sink) {
        const uint64_t slot_base = (uint64_t)args.kv_slot * args.n_sink;
        int kp = 0;
        if (args.use_tree_mask == 0u) {
            for (; kp + 3 < sink_end; kp += 4) {
                const uint64_t sp0 = (slot_base + (uint64_t)(kp + 0)) * args.n_kv_heads + kv_h;
                const uint64_t sp1 = sp0 + args.n_kv_heads;
                const uint64_t sp2 = sp1 + args.n_kv_heads;
                const uint64_t sp3 = sp2 + args.n_kv_heads;
                const float4 k0 = d2_fa_load_sink4(sp0, lane, args.sink_is_f16, k_sink);
                const float4 k1 = d2_fa_load_sink4(sp1, lane, args.sink_is_f16, k_sink);
                const float4 k2 = d2_fa_load_sink4(sp2, lane, args.sink_is_f16, k_sink);
                const float4 k3 = d2_fa_load_sink4(sp3, lane, args.sink_is_f16, k_sink);
                const float4 v0 = d2_fa_load_sink4(sp0, lane, args.sink_is_f16, v_sink);
                const float4 v1 = d2_fa_load_sink4(sp1, lane, args.sink_is_f16, v_sink);
                const float4 v2 = d2_fa_load_sink4(sp2, lane, args.sink_is_f16, v_sink);
                const float4 v3 = d2_fa_load_sink4(sp3, lane, args.sink_is_f16, v_sink);
                const float s0_0 = simd_sum(dot(qv0, k0)), s0_1 = simd_sum(dot(qv0, k1)), s0_2 = simd_sum(dot(qv0, k2)), s0_3 = simd_sum(dot(qv0, k3));
                const float s1_0 = simd_sum(dot(qv1, k0)), s1_1 = simd_sum(dot(qv1, k1)), s1_2 = simd_sum(dot(qv1, k2)), s1_3 = simd_sum(dot(qv1, k3));
                const float s2_0 = simd_sum(dot(qv2, k0)), s2_1 = simd_sum(dot(qv2, k1)), s2_2 = simd_sum(dot(qv2, k2)), s2_3 = simd_sum(dot(qv2, k3));
                const float m0 = max(M0, max(max(s0_0, s0_1), max(s0_2, s0_3)));
                const float m1 = max(M1, max(max(s1_0, s1_1), max(s1_2, s1_3)));
                const float m2 = max(M2, max(max(s2_0, s2_1), max(s2_2, s2_3)));
                const float a0 = (S0 > 0.0f) ? fast::exp2(M0 - m0) : 0.0f;
                const float a1 = (S1 > 0.0f) ? fast::exp2(M1 - m1) : 0.0f;
                const float a2 = (S2 > 0.0f) ? fast::exp2(M2 - m2) : 0.0f;
                const float b0_0 = fast::exp2(s0_0 - m0), b0_1 = fast::exp2(s0_1 - m0), b0_2 = fast::exp2(s0_2 - m0), b0_3 = fast::exp2(s0_3 - m0);
                const float b1_0 = fast::exp2(s1_0 - m1), b1_1 = fast::exp2(s1_1 - m1), b1_2 = fast::exp2(s1_2 - m1), b1_3 = fast::exp2(s1_3 - m1);
                const float b2_0 = fast::exp2(s2_0 - m2), b2_1 = fast::exp2(s2_1 - m2), b2_2 = fast::exp2(s2_2 - m2), b2_3 = fast::exp2(s2_3 - m2);
                o0 = fma(o0, a0, fma(b0_0, v0, fma(b0_1, v1, fma(b0_2, v2, b0_3 * v3))));
                o1 = fma(o1, a1, fma(b1_0, v0, fma(b1_1, v1, fma(b1_2, v2, b1_3 * v3))));
                o2 = fma(o2, a2, fma(b2_0, v0, fma(b2_1, v1, fma(b2_2, v2, b2_3 * v3))));
                S0 = fma(S0, a0, (b0_0 + b0_1) + (b0_2 + b0_3));
                S1 = fma(S1, a1, (b1_0 + b1_1) + (b1_2 + b1_3));
                S2 = fma(S2, a2, (b2_0 + b2_1) + (b2_2 + b2_3));
                M0 = m0; M1 = m1; M2 = m2;
            }
        }
        for (; kp < sink_end; ++kp) {
            if (args.use_tree_mask != 0u && kp >= t0) {
                const uint k_idx = (uint)(kp - t0);
                if (k_idx >= 64u || ((tmask >> k_idx) & 1ul) == 0u) continue;
            }
            const uint64_t sph = (slot_base + (uint64_t)kp) * args.n_kv_heads + kv_h;
            const float4 kv = d2_fa_load_sink4(sph, lane, args.sink_is_f16, k_sink);
            const float4 vv = d2_fa_load_sink4(sph, lane, args.sink_is_f16, v_sink);
            const float s0 = simd_sum(dot(qv0, kv));
            const float s1 = simd_sum(dot(qv1, kv));
            const float s2 = simd_sum(dot(qv2, kv));
            const float m0 = max(M0, s0), m1 = max(M1, s1), m2 = max(M2, s2);
            const float a0 = (S0 > 0.0f) ? fast::exp2(M0 - m0) : 0.0f;
            const float a1 = (S1 > 0.0f) ? fast::exp2(M1 - m1) : 0.0f;
            const float a2 = (S2 > 0.0f) ? fast::exp2(M2 - m2) : 0.0f;
            const float b0 = fast::exp2(s0 - m0), b1 = fast::exp2(s1 - m1), b2 = fast::exp2(s2 - m2);
            S0 = fma(S0, a0, b0); o0 = fma(o0, a0, b0 * vv); M0 = m0;
            S1 = fma(S1, a1, b1); o1 = fma(o1, a1, b1 * vv); M1 = m1;
            S2 = fma(S2, a2, b2); o2 = fma(o2, a2, b2 * vv); M2 = m2;
        }
    }

    if (k_beg < k_end) {
        const uint bt_off = tok_bt_off[q_tok];
        if (args.use_tree_mask != 0u) {
            if (args.kv_quant == D2_KV_FP16)
                d2_fa_gqa3_loop<D2_KV_FP16, true>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
            else if (args.kv_quant == D2_KV_Q8_0)
                d2_fa_gqa3_loop<D2_KV_Q8_0, true>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
            else if (args.kv_quant == D2_KV_NVFP4)
                d2_fa_gqa3_loop<D2_KV_NVFP4, true>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
            else
                d2_fa_gqa3_loop<D2_KV_Q4_0, true>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
        } else {
            if (args.kv_quant == D2_KV_FP16)
                d2_fa_gqa3_loop<D2_KV_FP16, false>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
            else if (args.kv_quant == D2_KV_Q8_0)
                d2_fa_gqa3_loop<D2_KV_Q8_0, false>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
            else if (args.kv_quant == D2_KV_NVFP4)
                d2_fa_gqa3_loop<D2_KV_NVFP4, false>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
            else
                d2_fa_gqa3_loop<D2_KV_Q4_0, false>(k_beg, k_end, bt_off, kv_h, t0, tmask, k_data, k_scales, v_data, v_scales, block_table, args, qv0, qv1, qv2, lane, o0, o1, o2, M0, M1, M2, S0, S1, S2);
        }
    }

    d2_fa_gqa3_emit(q_base, q_tok, qh0, split, (uint)n_sp, lane, rot_signs, out_buf, partial_sm, args,
                    o0, o1, o2, M0, M1, M2, S0, S1, S2);
}

// ---------------------------------------------------------------------------
// 6. Tiled Prefill FlashAttention (BQ=16, BKV=16, TG=256 (8 SGs), 8 KiB TG!)
//    Zero-branch <KVQ, HAS_SINK, TREE_MASK> template + 4-row batched softmax.
//    Grid: (n_kv_heads=8, ceil(M/16), 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
template <uint32_t KVQ, bool HAS_SINK, bool TREE_MASK>
static inline void d2_fa_prefill_gqa3_tile_loop(
    int max_kv_hi, uint q_tile0, uint q_cnt, uint kv_h, uint bt0,
    bool v0, bool v1, int hi0, int hi1, uint64_t tm0, uint64_t tm1,
    int t0, int n_sink, uint lane, uint tid,
    device const uint8_t* k_data, device const half* k_scales,
    device const uint8_t* v_data, device const half* v_scales,
    device const uint32_t* block_table,
    device const uint8_t* k_sink, device const uint8_t* v_sink,
    constant D2FlashAttnArgs& args,
    threadgroup half4* sk_h, threadgroup half4* sv_h,
    thread float4 (&q0)[3], thread float4 (&q1)[3],
    thread float4 (&o0)[3], thread float4 (&o1)[3],
    thread float (&M0)[3],  thread float (&M1)[3],
    thread float (&S0)[3],  thread float (&S1)[3])
{
    (void)q_tile0; (void)q_cnt;
    constexpr uint BKV = 16u;
    const uint bt = args.block_tokens;
    const uint nkh = args.n_kv_heads;
    const uint64_t slot_stride = (uint64_t)args.kv_n_slots * bt * nkh;
    const uint64_t slot_off = (uint64_t)args.kv_slot * bt * nkh + kv_h;
    const uint64_t sink_base = (uint64_t)args.kv_slot * args.n_sink;

    for (int kb = 0; kb <= max_kv_hi; kb += (int)BKV) {
        const int tc = min((int)BKV, max_kv_hi + 1 - kb);
        for (uint idx = tid; idx < (uint)tc * 32u; idx += 256u) {
            const int r = (int)(idx >> 5);
            const uint ln = idx & 31u;
            const int kp = kb + r;
            float4 kv, vv;
            if (HAS_SINK && kp < n_sink) {
                const uint64_t sph = (sink_base + (uint64_t)kp) * nkh + kv_h;
                kv = d2_fa_load_sink4(sph, ln, args.sink_is_f16, k_sink);
                vv = d2_fa_load_sink4(sph, ln, args.sink_is_f16, v_sink);
            } else {
                const uint32_t pb = block_table[bt0 + (uint32_t)(kp / (int)bt)];
                const uint64_t ph = (uint64_t)pb * slot_stride + slot_off + (uint64_t)(kp % (int)bt) * nkh;
                kv = d2_fa_load_head4_spec(ph, ln, KVQ, k_data, k_scales);
                vv = d2_fa_load_head4_spec(ph, ln, KVQ, v_data, v_scales);
            }
            sk_h[idx] = half4(kv);
            sv_h[idx] = half4(vv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int r_all0 = v0 ? min(tc, max(0, hi0 + 1 - kb)) : 0;
        const int r_all1 = v1 ? min(tc, max(0, hi1 + 1 - kb)) : 0;
        const int r_both = min(r_all0, r_all1);
        int r = 0;
        if constexpr (!TREE_MASK) {
            // 4-row batched online softmax fast path when both rows attend full chunk
            for (; r + 3 < r_both; r += 4) {
                const float4 k0 = float4(sk_h[(uint)(r + 0) * 32u + lane]);
                const float4 k1 = float4(sk_h[(uint)(r + 1) * 32u + lane]);
                const float4 k2 = float4(sk_h[(uint)(r + 2) * 32u + lane]);
                const float4 k3 = float4(sk_h[(uint)(r + 3) * 32u + lane]);
                const float4 v_0 = float4(sv_h[(uint)(r + 0) * 32u + lane]);
                const float4 v_1 = float4(sv_h[(uint)(r + 1) * 32u + lane]);
                const float4 v_2 = float4(sv_h[(uint)(r + 2) * 32u + lane]);
                const float4 v_3 = float4(sv_h[(uint)(r + 3) * 32u + lane]);
                #pragma unroll
                for (uint g = 0u; g < 3u; ++g) {
                    const float s0 = simd_sum(dot(q0[g], k0)), s1 = simd_sum(dot(q0[g], k1));
                    const float s2 = simd_sum(dot(q0[g], k2)), s3 = simd_sum(dot(q0[g], k3));
                    const float mn = max(M0[g], max(max(s0, s1), max(s2, s3)));
                    const float al = (S0[g] > 0.0f) ? fast::exp2(M0[g] - mn) : 0.0f;
                    const float b0 = fast::exp2(s0 - mn), b1 = fast::exp2(s1 - mn);
                    const float b2 = fast::exp2(s2 - mn), b3 = fast::exp2(s3 - mn);
                    S0[g] = fma(S0[g], al, (b0 + b1) + (b2 + b3));
                    o0[g] = fma(o0[g], al, fma(b0, v_0, fma(b1, v_1, fma(b2, v_2, b3 * v_3))));
                    M0[g] = mn;
                }
                #pragma unroll
                for (uint g = 0u; g < 3u; ++g) {
                    const float s0 = simd_sum(dot(q1[g], k0)), s1 = simd_sum(dot(q1[g], k1));
                    const float s2 = simd_sum(dot(q1[g], k2)), s3 = simd_sum(dot(q1[g], k3));
                    const float mn = max(M1[g], max(max(s0, s1), max(s2, s3)));
                    const float al = (S1[g] > 0.0f) ? fast::exp2(M1[g] - mn) : 0.0f;
                    const float b0 = fast::exp2(s0 - mn), b1 = fast::exp2(s1 - mn);
                    const float b2 = fast::exp2(s2 - mn), b3 = fast::exp2(s3 - mn);
                    S1[g] = fma(S1[g], al, (b0 + b1) + (b2 + b3));
                    o1[g] = fma(o1[g], al, fma(b0, v_0, fma(b1, v_1, fma(b2, v_2, b3 * v_3))));
                    M1[g] = mn;
                }
            }
        }
        for (; r < tc; ++r) {
            const int kp = kb + r;
            const bool m0 = v0 && (kp <= hi0) && (!TREE_MASK || kp < t0 || (((uint)(kp - t0) < 64u) && ((tm0 >> (uint)(kp - t0)) & 1ul) != 0u));
            const bool m1 = v1 && (kp <= hi1) && (!TREE_MASK || kp < t0 || (((uint)(kp - t0) < 64u) && ((tm1 >> (uint)(kp - t0)) & 1ul) != 0u));
            if (!m0 && !m1) continue;
            const float4 kv = float4(sk_h[(uint)r * 32u + lane]);
            const float4 vv = float4(sv_h[(uint)r * 32u + lane]);
            if (m0) {
                #pragma unroll
                for (uint g = 0u; g < 3u; ++g) {
                    const float s = simd_sum(dot(q0[g], kv));
                    const float mn = max(M0[g], s), al = (S0[g] > 0.0f) ? fast::exp2(M0[g] - mn) : 0.0f, bw = fast::exp2(s - mn);
                    S0[g] = fma(S0[g], al, bw); o0[g] = fma(o0[g], al, bw * vv); M0[g] = mn;
                }
            }
            if (m1) {
                #pragma unroll
                for (uint g = 0u; g < 3u; ++g) {
                    const float s = simd_sum(dot(q1[g], kv));
                    const float mn = max(M1[g], s), al = (S1[g] > 0.0f) ? fast::exp2(M1[g] - mn) : 0.0f, bw = fast::exp2(s - mn);
                    S1[g] = fma(S1[g], al, bw); o1[g] = fma(o1[g], al, bw * vv); M1[g] = mn;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void d2_fa_prefill_gqa3(
    device const half*       q_buf       [[buffer(0)]],
    device const uint8_t*    k_data      [[buffer(1)]],
    device const half*       k_scales    [[buffer(2)]],
    device const uint8_t*    v_data      [[buffer(3)]],
    device const half*       v_scales    [[buffer(4)]],
    device const uint32_t*   block_table [[buffer(5)]],
    device const int32_t*    positions   [[buffer(6)]],
    device const uint32_t*   tok_bt_off  [[buffer(7)]],
    device const uint32_t*   tok_kv_len  [[buffer(8)]],
    device const uint64_t*   anc_masks   [[buffer(9)]],
    device const float*      rot_signs   [[buffer(10)]],
    device float*            out_buf     [[buffer(11)]],
    device const uint8_t*    k_sink      [[buffer(14)]],
    device const uint8_t*    v_sink      [[buffer(15)]],
    constant D2FlashAttnArgs& args       [[buffer(13)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    constexpr uint BQ = 16u, BKV = 16u;
    constexpr float kLog2e = 1.4426950408889634f;
    const uint kv_h = tgid.x;
    const uint q_tile0 = tgid.y * BQ;
    if (kv_h >= args.n_kv_heads || q_tile0 >= args.n_q_tokens) return;
    if (args.head_dim != 128u || args.n_q_heads != args.n_kv_heads * 3u) return;

    const uint q_cnt = min(BQ, args.n_q_tokens - q_tile0);
    const uint qh0 = kv_h * 3u;
    const uint tid = sg * 32u + lane;
    const uint bt0 = tok_bt_off[q_tile0];

    // Check whether all query rows in this tile share one sequence block table
    bool same_seq = true;
    int max_kv_hi = -1;
    for (uint i = 0u; i < q_cnt; ++i) {
        if (tok_bt_off[q_tile0 + i] != bt0) same_seq = false;
        const int qp = positions[q_tile0 + i];
        const int kl = (int)tok_kv_len[q_tile0 + i];
        max_kv_hi = max(max_kv_hi, args.use_tree_mask ? (kl - 1) : min(qp, kl - 1));
    }

    // 2 query rows per SG (row0 = sg*2, row1 = sg*2+1) x 3 Q heads
    const uint lr0 = sg * 2u;
    const uint lr1 = lr0 + 1u;
    const bool v0 = (lr0 < q_cnt), v1 = (lr1 < q_cnt);
    const int pos0 = v0 ? positions[q_tile0 + lr0] : -1;
    const int pos1 = v1 ? positions[q_tile0 + lr1] : -1;
    const int kvl0 = v0 ? (int)tok_kv_len[q_tile0 + lr0] : 0;
    const int kvl1 = v1 ? (int)tok_kv_len[q_tile0 + lr1] : 0;
    const int hi0  = v0 ? (args.use_tree_mask ? (kvl0 - 1) : min(pos0, kvl0 - 1)) : -1;
    const int hi1  = v1 ? (args.use_tree_mask ? (kvl1 - 1) : min(pos1, kvl1 - 1)) : -1;
    const uint64_t tm0 = (v0 && args.use_tree_mask) ? anc_masks[q_tile0 + lr0] : (~0ul);
    const uint64_t tm1 = (v1 && args.use_tree_mask) ? anc_masks[q_tile0 + lr1] : (~0ul);
    const int t0 = (int)args.tree_pos0;
    const int n_sink = (int)args.n_sink;
    const float sc = args.scale * kLog2e;

    float4 q0[3] = { float4(0.0f), float4(0.0f), float4(0.0f) };
    float4 q1[3] = { float4(0.0f), float4(0.0f), float4(0.0f) };
    if (v0) {
        const uint64_t qb = ((uint64_t)(q_tile0 + lr0) * args.n_q_heads + qh0) * 128ul;
        #pragma unroll
        for (uint g = 0u; g < 3u; ++g) q0[g] = float4(((device const half4*)(q_buf + qb + g * 128ul))[lane]) * sc;
    }
    if (v1) {
        const uint64_t qb = ((uint64_t)(q_tile0 + lr1) * args.n_q_heads + qh0) * 128ul;
        #pragma unroll
        for (uint g = 0u; g < 3u; ++g) q1[g] = float4(((device const half4*)(q_buf + qb + g * 128ul))[lane]) * sc;
    }

    float4 o0[3] = { float4(0.0f), float4(0.0f), float4(0.0f) };
    float4 o1[3] = { float4(0.0f), float4(0.0f), float4(0.0f) };
    float M0[3]  = { -INFINITY, -INFINITY, -INFINITY };
    float M1[3]  = { -INFINITY, -INFINITY, -INFINITY };
    float S0[3]  = { 0.0f, 0.0f, 0.0f };
    float S1[3]  = { 0.0f, 0.0f, 0.0f };

    // Safe fallback if a 16-token tile crosses multiple sequence block tables
    if (!same_seq) {
        if (v0) {
            const uint bto = tok_bt_off[q_tile0 + lr0];
            if (n_sink > 0) {
                const int se = min(n_sink, hi0 + 1);
                const uint64_t sb = (uint64_t)args.kv_slot * args.n_sink;
                for (int kp = 0; kp < se; ++kp) {
                    if (args.use_tree_mask && kp >= t0 && (((uint)(kp - t0) >= 64u) || ((tm0 >> (uint)(kp - t0)) & 1ul) == 0u)) continue;
                    const uint64_t sph = (sb + (uint64_t)kp) * args.n_kv_heads + kv_h;
                    const float4 kv = d2_fa_load_sink4(sph, lane, args.sink_is_f16, k_sink);
                    const float4 vv = d2_fa_load_sink4(sph, lane, args.sink_is_f16, v_sink);
                    #pragma unroll
                    for (uint g = 0u; g < 3u; ++g) {
                        const float s = simd_sum(dot(q0[g], kv));
                        const float mn = max(M0[g], s), al = (S0[g] > 0.0f) ? fast::exp2(M0[g] - mn) : 0.0f, bt = fast::exp2(s - mn);
                        S0[g] = fma(S0[g], al, bt); o0[g] = fma(o0[g], al, bt * vv); M0[g] = mn;
                    }
                }
            }
            if (hi0 >= n_sink) {
                if (args.kv_quant == D2_KV_FP16)
                    d2_fa_gqa3_loop<D2_KV_FP16, true>(n_sink, hi0 + 1, bto, kv_h, t0, tm0, k_data, k_scales, v_data, v_scales, block_table, args, q0[0], q0[1], q0[2], lane, o0[0], o0[1], o0[2], M0[0], M0[1], M0[2], S0[0], S0[1], S0[2]);
                else if (args.kv_quant == D2_KV_Q8_0)
                    d2_fa_gqa3_loop<D2_KV_Q8_0, true>(n_sink, hi0 + 1, bto, kv_h, t0, tm0, k_data, k_scales, v_data, v_scales, block_table, args, q0[0], q0[1], q0[2], lane, o0[0], o0[1], o0[2], M0[0], M0[1], M0[2], S0[0], S0[1], S0[2]);
                else if (args.kv_quant == D2_KV_NVFP4)
                    d2_fa_gqa3_loop<D2_KV_NVFP4, true>(n_sink, hi0 + 1, bto, kv_h, t0, tm0, k_data, k_scales, v_data, v_scales, block_table, args, q0[0], q0[1], q0[2], lane, o0[0], o0[1], o0[2], M0[0], M0[1], M0[2], S0[0], S0[1], S0[2]);
                else
                    d2_fa_gqa3_loop<D2_KV_Q4_0, true>(n_sink, hi0 + 1, bto, kv_h, t0, tm0, k_data, k_scales, v_data, v_scales, block_table, args, q0[0], q0[1], q0[2], lane, o0[0], o0[1], o0[2], M0[0], M0[1], M0[2], S0[0], S0[1], S0[2]);
            }
        }
        // Emit directly without TG staging in rare mixed-seq tile
        const float4 rs = (args.use_kv_rot != 0u && args.has_rot_signs != 0u) ? ((device const float4*)rot_signs)[lane] : float4(1.0f);
        if (v0) {
            const uint64_t qb = ((uint64_t)(q_tile0 + lr0) * args.n_q_heads + qh0) * 128ul;
            #pragma unroll
            for (uint g = 0u; g < 3u; ++g) {
                float4 r = (S0[g] > 0.0f) ? (o0[g] / S0[g]) : float4(0.0f);
                if (args.use_kv_rot != 0u) r = d2_fwht128_simd(r, lane) * rs;
                ((device float4*)(out_buf + qb + g * 128ul))[lane] = r;
            }
        }
        if (v1) {
            const uint bto = tok_bt_off[q_tile0 + lr1];
            const int se = (n_sink > 0) ? min(n_sink, hi1 + 1) : 0;
            const uint64_t sb = (uint64_t)args.kv_slot * args.n_sink;
            for (int kp = 0; kp < se; ++kp) {
                if (args.use_tree_mask && kp >= t0 && (((uint)(kp - t0) >= 64u) || ((tm1 >> (uint)(kp - t0)) & 1ul) == 0u)) continue;
                const uint64_t sph = (sb + (uint64_t)kp) * args.n_kv_heads + kv_h;
                const float4 kv = d2_fa_load_sink4(sph, lane, args.sink_is_f16, k_sink);
                const float4 vv = d2_fa_load_sink4(sph, lane, args.sink_is_f16, v_sink);
                #pragma unroll
                for (uint g = 0u; g < 3u; ++g) {
                    const float s = simd_sum(dot(q1[g], kv));
                    const float mn = max(M1[g], s), al = (S1[g] > 0.0f) ? fast::exp2(M1[g] - mn) : 0.0f, bt = fast::exp2(s - mn);
                    S1[g] = fma(S1[g], al, bt); o1[g] = fma(o1[g], al, bt * vv); M1[g] = mn;
                }
            }
            const uint bt = args.block_tokens;
            const uint64_t slot_stride = (uint64_t)args.kv_n_slots * bt * args.n_kv_heads;
            const uint64_t slot_off = (uint64_t)args.kv_slot * bt * args.n_kv_heads + kv_h;
            for (int kp = n_sink; kp <= hi1; ++kp) {
                if (args.use_tree_mask && kp >= t0 && (((uint)(kp - t0) >= 64u) || ((tm1 >> (uint)(kp - t0)) & 1ul) == 0u)) continue;
                const uint32_t pb = block_table[bto + (uint32_t)(kp / (int)bt)];
                const uint64_t ph = (uint64_t)pb * slot_stride + slot_off + (uint64_t)(kp % (int)bt) * args.n_kv_heads;
                const float4 kv = d2_fa_load_head4(ph, lane, args.kv_quant, k_data, k_scales);
                const float4 vv = d2_fa_load_head4(ph, lane, args.kv_quant, v_data, v_scales);
                #pragma unroll
                for (uint g = 0u; g < 3u; ++g) {
                    const float s = simd_sum(dot(q1[g], kv));
                    const float mn = max(M1[g], s), al = (S1[g] > 0.0f) ? fast::exp2(M1[g] - mn) : 0.0f, bt_w = fast::exp2(s - mn);
                    S1[g] = fma(S1[g], al, bt_w); o1[g] = fma(o1[g], al, bt_w * vv); M1[g] = mn;
                }
            }
            const uint64_t qb = ((uint64_t)(q_tile0 + lr1) * args.n_q_heads + qh0) * 128ul;
            #pragma unroll
            for (uint g = 0u; g < 3u; ++g) {
                float4 r = (S1[g] > 0.0f) ? (o1[g] / S1[g]) : float4(0.0f);
                if (args.use_kv_rot != 0u) r = d2_fwht128_simd(r, lane) * rs;
                ((device float4*)(out_buf + qb + g * 128ul))[lane] = r;
            }
        }
        return;
    }

    // Fast TG-staged KV tile loop (8 KiB total TG: sk_h[16*128] + sv_h[16*128] half)
    threadgroup half4 sk_h[BKV * 32u];
    threadgroup half4 sv_h[BKV * 32u];
    #define D2_DISPATCH_PF(KVQ_V) \
        if (args.use_tree_mask != 0u) { \
            if (n_sink > 0) d2_fa_prefill_gqa3_tile_loop<KVQ_V, true,  true >(max_kv_hi, q_tile0, q_cnt, kv_h, bt0, v0, v1, hi0, hi1, tm0, tm1, t0, n_sink, lane, tid, k_data, k_scales, v_data, v_scales, block_table, k_sink, v_sink, args, sk_h, sv_h, q0, q1, o0, o1, M0, M1, S0, S1); \
            else            d2_fa_prefill_gqa3_tile_loop<KVQ_V, false, true >(max_kv_hi, q_tile0, q_cnt, kv_h, bt0, v0, v1, hi0, hi1, tm0, tm1, t0, n_sink, lane, tid, k_data, k_scales, v_data, v_scales, block_table, k_sink, v_sink, args, sk_h, sv_h, q0, q1, o0, o1, M0, M1, S0, S1); \
        } else { \
            if (n_sink > 0) d2_fa_prefill_gqa3_tile_loop<KVQ_V, true,  false>(max_kv_hi, q_tile0, q_cnt, kv_h, bt0, v0, v1, hi0, hi1, tm0, tm1, t0, n_sink, lane, tid, k_data, k_scales, v_data, v_scales, block_table, k_sink, v_sink, args, sk_h, sv_h, q0, q1, o0, o1, M0, M1, S0, S1); \
            else            d2_fa_prefill_gqa3_tile_loop<KVQ_V, false, false>(max_kv_hi, q_tile0, q_cnt, kv_h, bt0, v0, v1, hi0, hi1, tm0, tm1, t0, n_sink, lane, tid, k_data, k_scales, v_data, v_scales, block_table, k_sink, v_sink, args, sk_h, sv_h, q0, q1, o0, o1, M0, M1, S0, S1); \
        }
    if (args.kv_quant == D2_KV_FP16)       { D2_DISPATCH_PF(D2_KV_FP16); }
    else if (args.kv_quant == D2_KV_Q8_0)  { D2_DISPATCH_PF(D2_KV_Q8_0); }
    else if (args.kv_quant == D2_KV_NVFP4) { D2_DISPATCH_PF(D2_KV_NVFP4); }
    else                                   { D2_DISPATCH_PF(D2_KV_Q4_0); }
    #undef D2_DISPATCH_PF

    const float4 rs = (args.use_kv_rot != 0u && args.has_rot_signs != 0u) ? ((device const float4*)rot_signs)[lane] : float4(1.0f);
    if (v0) {
        const uint64_t qb = ((uint64_t)(q_tile0 + lr0) * args.n_q_heads + qh0) * 128ul;
        #pragma unroll
        for (uint g = 0u; g < 3u; ++g) {
            float4 r = (S0[g] > 0.0f) ? (o0[g] / S0[g]) : float4(0.0f);
            if (args.use_kv_rot != 0u) r = d2_fwht128_simd(r, lane) * rs;
            ((device float4*)(out_buf + qb + g * 128ul))[lane] = r;
        }
    }
    if (v1) {
        const uint64_t qb = ((uint64_t)(q_tile0 + lr1) * args.n_q_heads + qh0) * 128ul;
        #pragma unroll
        for (uint g = 0u; g < 3u; ++g) {
            float4 r = (S1[g] > 0.0f) ? (o1[g] / S1[g]) : float4(0.0f);
            if (args.use_kv_rot != 0u) r = d2_fwht128_simd(r, lane) * rs;
            ((device float4*)(out_buf + qb + g * 128ul))[lane] = r;
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Metal 4 NAX Prefill FlashAttention (BQ=16, BKV=32, d_h=128, NSG=4, 13.4 KiB TG!)
//    Uses hardware NAX matmul2d (32 TF on M5 Pro, ~4.4x FP32 ALU peak!).
//    All 3 paired Q heads reuse one K/V tile staged in skv[32,128] (48x KV reuse).
//    Exact FP32 online softmax (base-2) and FP32 O accumulation.
//    Static TG memory: skv (8 KiB) + ss (2 KiB) + sp (3 KiB) + sr (192 B) = 13,376 B.
//    Grid: (n_kv_heads=8, ceil(M/16), 1), TG: (128, 1, 1) — NO set_tg_mem needed!
// ---------------------------------------------------------------------------
#if D2_HAS_NAX
using namespace mpp::tensor_ops;

template <uint32_t KVQ, bool HAS_SINK, bool TREE_MASK, bool OUT_F16>
static inline void d2_fa_prefill_gqa3_nax_impl(
    device const half*       q_buf,
    device const uint8_t*    k_data,
    device const half*       k_scales,
    device const uint8_t*    v_data,
    device const half*       v_scales,
    device const uint32_t*   block_table,
    device const int32_t*    positions,
    device const uint32_t*   tok_bt_off,
    device const uint32_t*   tok_kv_len,
    device const uint64_t*   anc_masks,
    device const float*      rot_signs,
    device void*             out_raw,
    device const uint8_t*    k_sink,
    device const uint8_t*    v_sink,
    constant D2FlashAttnArgs& args,
    threadgroup half*        skv,  // [32 * 128] = 8192 B (also reused as float[16*128] for rot)
    threadgroup float*       ss,   // [16 * 32]  = 2048 B
    threadgroup half*        sp,   // [3 * 16 * 32] = 3072 B
    threadgroup float*       sr,   // [3 * 16]   = 192 B
    uint2 tgid, ushort tiitg, uint sg, uint lane)
{
    constexpr int Q = 16, C = 32, D = 128, NT = 128;
    constexpr float kLog2e = 1.4426950408889634f;

    const uint kv_h = tgid.x;
    const uint q_tile0 = tgid.y * (uint)Q;
    if (kv_h >= args.n_kv_heads || q_tile0 >= args.n_q_tokens) return;
    if (args.head_dim != 128u || args.n_q_heads != args.n_kv_heads * 3u) return;

    const uint q_cnt = min((uint)Q, args.n_q_tokens - q_tile0);
    const uint qh0 = kv_h * 3u;
    const uint bt0 = tok_bt_off[q_tile0];
    const int n_sink = (int)args.n_sink;
    const int t0 = (int)args.tree_pos0;
    const int q_stride = (int)(args.n_q_heads * 128u);
    const float qscale = args.scale * kLog2e;

    bool same_seq = true;
    int max_kv_hi = -1;
    for (uint i = 0u; i < q_cnt; ++i) {
        if (tok_bt_off[q_tile0 + i] != bt0) same_seq = false;
        const int qp = positions[q_tile0 + i];
        const int kl = (int)tok_kv_len[q_tile0 + i];
        max_kv_hi = max(max_kv_hi, TREE_MASK ? (kl - 1) : min(qp, kl - 1));
    }

    // Rare cross-sequence boundary tile: exact per-row scalar fallback (zero dropped tokens)
    if (!same_seq) {
        const uint bt = args.block_tokens;
        const uint nkh = args.n_kv_heads;
        const uint64_t slot_stride = (uint64_t)args.kv_n_slots * bt * nkh;
        const uint64_t slot_off = (uint64_t)args.kv_slot * bt * nkh + kv_h;
        const uint64_t sb = (uint64_t)args.kv_slot * args.n_sink;
        const float4 rs = (args.use_kv_rot != 0u && args.has_rot_signs != 0u) ? ((device const float4*)rot_signs)[lane] : float4(1.0f);
        for (uint lr = sg; lr < q_cnt; lr += 4u) {
            const uint qt = q_tile0 + lr;
            const uint bto = tok_bt_off[qt];
            const int qp = positions[qt], kl = (int)tok_kv_len[qt];
            const int hi = TREE_MASK ? (kl - 1) : min(qp, kl - 1);
            const uint64_t tm = TREE_MASK ? anc_masks[qt] : (~0ul);
            const uint64_t qb = ((uint64_t)qt * args.n_q_heads + qh0) * 128ul;
            float4 qv[3], ov[3]; float Mv[3], Sv[3];
            #pragma unroll
            for (uint g = 0u; g < 3u; ++g) {
                qv[g] = float4(((device const half4*)(q_buf + qb + g * 128ul))[lane]) * qscale;
                ov[g] = float4(0.0f); Mv[g] = -INFINITY; Sv[g] = 0.0f;
            }
            if (HAS_SINK) {
                const int se = min(n_sink, hi + 1);
                for (int kp = 0; kp < se; ++kp) {
                    if (TREE_MASK && kp >= t0 && (((uint)(kp - t0) >= 64u) || ((tm >> (uint)(kp - t0)) & 1ul) == 0u)) continue;
                    const uint64_t sph = (sb + (uint64_t)kp) * nkh + kv_h;
                    const float4 kv = d2_fa_load_sink4(sph, lane, args.sink_is_f16, k_sink);
                    const float4 vv = d2_fa_load_sink4(sph, lane, args.sink_is_f16, v_sink);
                    #pragma unroll
                    for (uint g = 0u; g < 3u; ++g) {
                        const float s = simd_sum(dot(qv[g], kv));
                        const float mn = max(Mv[g], s), al = (Sv[g] > 0.0f) ? fast::exp2(Mv[g] - mn) : 0.0f, bw = fast::exp2(s - mn);
                        Sv[g] = fma(Sv[g], al, bw); ov[g] = fma(ov[g], al, bw * vv); Mv[g] = mn;
                    }
                }
            }
            for (int kp = HAS_SINK ? n_sink : 0; kp <= hi; ++kp) {
                if (TREE_MASK && kp >= t0 && (((uint)(kp - t0) >= 64u) || ((tm >> (uint)(kp - t0)) & 1ul) == 0u)) continue;
                const uint32_t pb = block_table[bto + (uint32_t)(kp / (int)bt)];
                const uint64_t ph = (uint64_t)pb * slot_stride + slot_off + (uint64_t)(kp % (int)bt) * nkh;
                const float4 kv = d2_fa_load_head4_spec(ph, lane, KVQ, k_data, k_scales);
                const float4 vv = d2_fa_load_head4_spec(ph, lane, KVQ, v_data, v_scales);
                #pragma unroll
                for (uint g = 0u; g < 3u; ++g) {
                    const float s = simd_sum(dot(qv[g], kv));
                    const float mn = max(Mv[g], s), al = (Sv[g] > 0.0f) ? fast::exp2(Mv[g] - mn) : 0.0f, bw = fast::exp2(s - mn);
                    Sv[g] = fma(Sv[g], al, bw); ov[g] = fma(ov[g], al, bw * vv); Mv[g] = mn;
                }
            }
            #pragma unroll
            for (uint g = 0u; g < 3u; ++g) {
                float4 r = (Sv[g] > 0.0f) ? (ov[g] / Sv[g]) : float4(0.0f);
                if (args.use_kv_rot != 0u) r = d2_fwht128_simd(r, lane) * rs;
                if constexpr (OUT_F16) ((device half4*)((device half*)out_raw + qb + g * 128ul))[lane] = half4(r);
                else                   ((device float4*)((device float*)out_raw + qb + g * 128ul))[lane] = r;
            }
        }
        return;
    }

    auto tk = tensor(skv, dextents<int32_t, 2>(D, C));
    auto tv = tensor(skv, dextents<int32_t, 2>(D, C));
    // ss holds float[3 * 16 * 32] (6,144 B); after reading sv4[0..2] into regs,
    // half* sp aliases ss[0..3071] (3,072 B) -> total TG = 8 + 6 + 0.2 = 14.2 KiB <= 16 KiB!
    // Cuts barriers per C=32 KV tile from 9 -> 5 and pipelines all 3 mm_qk calls back-to-back!
    auto ts0 = tensor(ss + 0 * Q * C, dextents<int32_t, 2>(C, Q));
    auto ts1 = tensor(ss + 1 * Q * C, dextents<int32_t, 2>(C, Q));
    auto ts2 = tensor(ss + 2 * Q * C, dextents<int32_t, 2>(C, Q));

    matmul2d<matmul2d_descriptor(Q, C, D, false, true, false, matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> mm_qk;
    matmul2d<matmul2d_descriptor(Q, D, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm_pv;

    auto tp0 = tensor(sp + 0 * Q * C, dextents<int32_t, 2>(C, Q));
    auto tp1 = tensor(sp + 1 * Q * C, dextents<int32_t, 2>(C, Q));
    auto tp2 = tensor(sp + 2 * Q * C, dextents<int32_t, 2>(C, Q));
    auto tq_init = tensor((device half*)q_buf, dextents<int32_t, 2>(D, (int)q_cnt), array<int, 2>({1, q_stride}));
    auto cs0 = mm_qk.template get_destination_cooperative_tensor<decltype(tq_init), decltype(tk), float>();
    auto cs1 = mm_qk.template get_destination_cooperative_tensor<decltype(tq_init), decltype(tk), float>();
    auto cs2 = mm_qk.template get_destination_cooperative_tensor<decltype(tq_init), decltype(tk), float>();
    auto co0 = mm_pv.template get_destination_cooperative_tensor<decltype(tp0), decltype(tv), float>();
    auto co1 = mm_pv.template get_destination_cooperative_tensor<decltype(tp1), decltype(tv), float>();
    auto co2 = mm_pv.template get_destination_cooperative_tensor<decltype(tp2), decltype(tv), float>();
    #pragma unroll
    for (uint16_t i = 0; i < co0.get_capacity(); ++i) {
        if (co0.is_valid_element(i)) { co0[i] = 0.0f; co1[i] = 0.0f; co2[i] = 0.0f; }
    }

    const short sm_row  = (short)tiitg >> 3;   // 0..15 (8 lanes per row)
    const short sm_part = (short)tiitg & 7;    // 0..7
    const short sm_col  = sm_part * 4;         // 0, 4, ..., 28
    const bool r_valid  = ((uint)sm_row < q_cnt);
    const int r_pos     = r_valid ? positions[q_tile0 + (uint)sm_row] : -1;
    const int r_kvl     = r_valid ? (int)tok_kv_len[q_tile0 + (uint)sm_row] : 0;
    const int r_hi      = r_valid ? (TREE_MASK ? (r_kvl - 1) : min(r_pos, r_kvl - 1)) : -1;
    const uint64_t r_tm = (TREE_MASK && r_valid) ? anc_masks[q_tile0 + (uint)sm_row] : (~0ul);

    float M_row[3] = { -INFINITY, -INFINITY, -INFINITY };
    float S_row[3] = { 0.0f, 0.0f, 0.0f };

    const uint bt = args.block_tokens;
    const uint nkh = args.n_kv_heads;
    const bool bt_is_16 = (bt == 16u);
    const uint64_t slot_stride = (uint64_t)args.kv_n_slots * bt * nkh;
    const uint64_t slot_off = (uint64_t)args.kv_slot * bt * nkh + kv_h;
    const uint64_t sink_base = (uint64_t)args.kv_slot * args.n_sink;
    const uint64_t q_tile_base = ((uint64_t)q_tile0 * args.n_q_heads + qh0) * 128ul;

    for (int ic = 0; ic <= max_kv_hi; ic += C) {
        const int tc = min(C, max_kv_hi + 1 - ic);
        // Hoist physical block lookups for aligned bt==16 (C=32 covers exactly 2 blocks: pb0, pb1!)
        const uint32_t pb0 = bt_is_16 ? block_table[bt0 + (uint32_t)(ic >> 4)] : 0u;
        const uint32_t pb1 = (bt_is_16 && tc > 16) ? block_table[bt0 + (uint32_t)(ic >> 4) + 1u] : pb0;
        const uint64_t ph_b0 = (uint64_t)pb0 * slot_stride + slot_off;
        const uint64_t ph_b1 = (uint64_t)pb1 * slot_stride + slot_off;

        // 1. Load & dequant K[32, 128] scaled by (scale * log2(e)) -> skv (8 KiB)
        for (uint idx = tiitg; idx < (uint)(C * 32); idx += (uint)NT) {
            const int r = (int)(idx >> 5);
            const uint ln = idx & 31u;
            if (r < tc) {
                const int kp = ic + r;
                float4 kv;
                if (HAS_SINK && kp < n_sink) {
                    kv = d2_fa_load_sink4((sink_base + (uint64_t)kp) * nkh + kv_h, ln, args.sink_is_f16, k_sink);
                } else if (bt_is_16) {
                    const uint64_t ph = ((r < 16) ? ph_b0 : ph_b1) + (uint64_t)(r & 15) * nkh;
                    kv = d2_fa_load_head4_spec(ph, ln, KVQ, k_data, k_scales);
                } else {
                    const uint32_t pb = block_table[bt0 + (uint32_t)(kp / (int)bt)];
                    const uint64_t ph = (uint64_t)pb * slot_stride + slot_off + (uint64_t)(kp % (int)bt) * nkh;
                    kv = d2_fa_load_head4_spec(ph, ln, KVQ, k_data, k_scales);
                }
                ((threadgroup half4*)skv)[idx] = half4(kv * qscale);
            } else {
                ((threadgroup half4*)skv)[idx] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Back-to-back NAX Q @ K^T for all 3 paired Q heads -> store into ss[0..2] (1 barrier!)
        if (q_cnt == (uint)Q) {
            auto tq0 = tensor((device half*)(q_buf + q_tile_base +   0ul), dextents<int32_t, 2>(D, Q), array<int, 2>({1, q_stride}));
            auto tq1 = tensor((device half*)(q_buf + q_tile_base + 128ul), dextents<int32_t, 2>(D, Q), array<int, 2>({1, q_stride}));
            auto tq2 = tensor((device half*)(q_buf + q_tile_base + 256ul), dextents<int32_t, 2>(D, Q), array<int, 2>({1, q_stride}));
            mm_qk.run(tq0, tk, cs0);
            mm_qk.run(tq1, tk, cs1);
            mm_qk.run(tq2, tk, cs2);
        } else {
            auto tq0 = tensor((device half*)(q_buf + q_tile_base +   0ul), dextents<int32_t, 2>(D, (int)q_cnt), array<int, 2>({1, q_stride}));
            auto tq1 = tensor((device half*)(q_buf + q_tile_base + 128ul), dextents<int32_t, 2>(D, (int)q_cnt), array<int, 2>({1, q_stride}));
            auto tq2 = tensor((device half*)(q_buf + q_tile_base + 256ul), dextents<int32_t, 2>(D, (int)q_cnt), array<int, 2>({1, q_stride}));
            mm_qk.run(tq0, tk, cs0);
            mm_qk.run(tq1, tk, cs1);
            mm_qk.run(tq2, tk, cs2);
        }
        cs0.store(ts0);
        cs1.store(ts1);
        cs2.store(ts2);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Softmax all 3 heads: read sv4[0..2] from ss FIRST, then alias sp onto ss (14.2 KiB TG!)
        float4 sv4[3];
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            sv4[g] = *((threadgroup const float4*)(ss + g * Q * C + sm_row * C + sm_col));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float s[4] = { sv4[g].x, sv4[g].y, sv4[g].z, sv4[g].w };
            #pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
                const int kp = ic + (int)sm_col + ii;
                const bool ok = r_valid && (kp <= r_hi) &&
                                (!TREE_MASK || kp < t0 || (((uint)(kp - t0) < 64u) && ((r_tm >> (uint)(kp - t0)) & 1ul) != 0u));
                if (!ok) s[ii] = -INFINITY;
            }
            float m = max(M_row[g], max(max(s[0], s[1]), max(s[2], s[3])));
            m = max(m, simd_shuffle_xor(m, (ushort)1));
            m = max(m, simd_shuffle_xor(m, (ushort)2));
            m = max(m, simd_shuffle_xor(m, (ushort)4));
            float ms = 1.0f;
            if (m > M_row[g]) {
                ms = (S_row[g] > 0.0f) ? fast::exp2(M_row[g] - m) : 0.0f;
                M_row[g] = m;
            }
            const half4 p = half4(
                (s[0] == -INFINITY) ? 0.0h : (half)fast::exp2(s[0] - M_row[g]),
                (s[1] == -INFINITY) ? 0.0h : (half)fast::exp2(s[1] - M_row[g]),
                (s[2] == -INFINITY) ? 0.0h : (half)fast::exp2(s[2] - M_row[g]),
                (s[3] == -INFINITY) ? 0.0h : (half)fast::exp2(s[3] - M_row[g]));
            *((threadgroup half4*)(sp + g * Q * C + sm_row * C + sm_col)) = p;
            float sum = ((float)p.x + (float)p.y) + ((float)p.z + (float)p.w);
            sum += simd_shuffle_xor(sum, (ushort)1);
            sum += simd_shuffle_xor(sum, (ushort)2);
            sum += simd_shuffle_xor(sum, (ushort)4);
            S_row[g] = fma(S_row[g], ms, sum);
            if (sm_part == 0) sr[g * Q + sm_row] = ms;
        }
        // Safe to load V into skv right here after barrier (all 3 mm_qk reads of skv finished!)
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Load & dequant V[32, 128] -> skv (hoisted pb0/pb1!)
        for (uint idx = tiitg; idx < (uint)(C * 32); idx += (uint)NT) {
            const int r = (int)(idx >> 5);
            const uint ln = idx & 31u;
            if (r < tc) {
                const int kp = ic + r;
                float4 vv;
                if (HAS_SINK && kp < n_sink) {
                    vv = d2_fa_load_sink4((sink_base + (uint64_t)kp) * nkh + kv_h, ln, args.sink_is_f16, v_sink);
                } else if (bt_is_16) {
                    const uint64_t ph = ((r < 16) ? ph_b0 : ph_b1) + (uint64_t)(r & 15) * nkh;
                    vv = d2_fa_load_head4_spec(ph, ln, KVQ, v_data, v_scales);
                } else {
                    const uint32_t pb = block_table[bt0 + (uint32_t)(kp / (int)bt)];
                    const uint64_t ph = (uint64_t)pb * slot_stride + slot_off + (uint64_t)(kp % (int)bt) * nkh;
                    vv = d2_fa_load_head4_spec(ph, ln, KVQ, v_data, v_scales);
                }
                ((threadgroup half4*)skv)[idx] = half4(vv);
            } else {
                ((threadgroup half4*)skv)[idx] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Rescale & NAX P @ V for all 3 paired Q heads
        #pragma unroll
        for (uint16_t i = 0; i < co0.get_capacity(); ++i) {
            if (co0.is_valid_element(i)) {
                const int r = (int)co0.get_multidimensional_index(i)[1];
                co0[i] *= sr[0 * Q + r];
                co1[i] *= sr[1 * Q + r];
                co2[i] *= sr[2 * Q + r];
            }
        }
        mm_pv.run(tp0, tv, co0);
        mm_pv.run(tp1, tv, co1);
        mm_pv.run(tp2, tv, co2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store normalized 1 / S_row into sr[g*Q + r]
    if (sm_part == 0) {
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            sr[g * Q + sm_row] = (S_row[g] > 0.0f) ? (1.0f / S_row[g]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (args.use_kv_rot == 0u) {
        // Direct output write (offline-folded R_K/R_V or unrotated!)
        #pragma unroll
        for (uint16_t i = 0; i < co0.get_capacity(); ++i) {
            if (co0.is_valid_element(i)) {
                const auto coord = co0.get_multidimensional_index(i);
                const uint col = (uint)coord[0], r = (uint)coord[1];
                if (r < q_cnt) {
                    const uint64_t o = q_tile_base + (uint64_t)r * (uint32_t)q_stride + col;
                    const float y0 = co0[i] * sr[0 * Q + r];
                    const float y1 = co1[i] * sr[1 * Q + r];
                    const float y2 = co2[i] * sr[2 * Q + r];
                    if constexpr (OUT_F16) {
                        ((device half*)out_raw)[o +   0ul] = (half)y0;
                        ((device half*)out_raw)[o + 128ul] = (half)y1;
                        ((device half*)out_raw)[o + 256ul] = (half)y2;
                    } else {
                        ((device float*)out_raw)[o +   0ul] = y0;
                        ((device float*)out_raw)[o + 128ul] = y1;
                        ((device float*)out_raw)[o + 256ul] = y2;
                    }
                }
            }
        }
    } else {
        // Online FWHT-128 inverse via skv reused as threadgroup float[16 * 128] (8 KiB exact!)
        threadgroup float* stage = (threadgroup float*)skv;
        auto tStage = tensor(stage, dextents<int32_t, 2>(D, Q));
        const float4 rs = (args.has_rot_signs != 0u) ? ((device const float4*)rot_signs)[lane] : float4(1.0f);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            if (g == 0)      co0.store(tStage);
            else if (g == 1) co1.store(tStage);
            else             co2.store(tStage);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = sg; r < q_cnt; r += 4u) {
                const float inv_s = sr[g * Q + r];
                float4 v = ((threadgroup float4*)(stage + r * D))[lane] * inv_s;
                v = d2_fwht128_simd(v, lane) * rs;
                const uint64_t o = q_tile_base + (uint64_t)r * (uint32_t)q_stride + (uint64_t)g * 128ul;
                if constexpr (OUT_F16) ((device half4*)((device half*)out_raw + o))[lane] = half4(v);
                else                   ((device float4*)((device float*)out_raw + o))[lane] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define DEF_FA_PREFILL_NAX(NAME, OUT_F16_V) \
kernel void NAME( \
    device const half*       q_buf       [[buffer(0)]], \
    device const uint8_t*    k_data      [[buffer(1)]], \
    device const half*       k_scales    [[buffer(2)]], \
    device const uint8_t*    v_data      [[buffer(3)]], \
    device const half*       v_scales    [[buffer(4)]], \
    device const uint32_t*   block_table [[buffer(5)]], \
    device const int32_t*    positions   [[buffer(6)]], \
    device const uint32_t*   tok_bt_off  [[buffer(7)]], \
    device const uint32_t*   tok_kv_len  [[buffer(8)]], \
    device const uint64_t*   anc_masks   [[buffer(9)]], \
    device const float*      rot_signs   [[buffer(10)]], \
    device void*             out_raw     [[buffer(11)]], \
    device const uint8_t*    k_sink      [[buffer(14)]], \
    device const uint8_t*    v_sink      [[buffer(15)]], \
    constant D2FlashAttnArgs& args       [[buffer(13)]], \
    uint2 tgid  [[threadgroup_position_in_grid]], \
    ushort tiitg [[thread_index_in_threadgroup]], \
    uint  sg    [[simdgroup_index_in_threadgroup]], \
    uint  lane  [[thread_index_in_simdgroup]]) \
{ \
    alignas(16) threadgroup half  skv[32 * 128]; \
    alignas(16) threadgroup float ss[3 * 16 * 32]; \
    threadgroup half* sp = (threadgroup half*)ss; \
    alignas(16) threadgroup float sr[3 * 16]; \
    const bool has_s = (args.n_sink > 0u); \
    const bool has_t = (args.use_tree_mask != 0u); \
    if (args.kv_quant == D2_KV_Q4_0) { \
        if (!has_s && !has_t)      d2_fa_prefill_gqa3_nax_impl<D2_KV_Q4_0,  false, false, OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
        else if (has_s && !has_t)  d2_fa_prefill_gqa3_nax_impl<D2_KV_Q4_0,  true,  false, OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
        else if (!has_s && has_t)  d2_fa_prefill_gqa3_nax_impl<D2_KV_Q4_0,  false, true,  OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
        else                       d2_fa_prefill_gqa3_nax_impl<D2_KV_Q4_0,  true,  true,  OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
    } else if (args.kv_quant == D2_KV_Q8_0) { \
        if (!has_s && !has_t)      d2_fa_prefill_gqa3_nax_impl<D2_KV_Q8_0,  false, false, OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
        else if (has_s && !has_t)  d2_fa_prefill_gqa3_nax_impl<D2_KV_Q8_0,  true,  false, OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
        else if (!has_s && has_t)  d2_fa_prefill_gqa3_nax_impl<D2_KV_Q8_0,  false, true,  OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
        else                       d2_fa_prefill_gqa3_nax_impl<D2_KV_Q8_0,  true,  true,  OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
    } else if (args.kv_quant == D2_KV_NVFP4) { \
        if (!has_s && !has_t)      d2_fa_prefill_gqa3_nax_impl<D2_KV_NVFP4, false, false, OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
        else if (has_s && !has_t)  d2_fa_prefill_gqa3_nax_impl<D2_KV_NVFP4, true,  false, OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
        else if (!has_s && has_t)  d2_fa_prefill_gqa3_nax_impl<D2_KV_NVFP4, false, true,  OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
        else                       d2_fa_prefill_gqa3_nax_impl<D2_KV_NVFP4, true,  true,  OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
    } else { \
        if (!has_s && !has_t)      d2_fa_prefill_gqa3_nax_impl<D2_KV_FP16,  false, false, OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
        else if (has_s && !has_t)  d2_fa_prefill_gqa3_nax_impl<D2_KV_FP16,  true,  false, OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
        else if (!has_s && has_t)  d2_fa_prefill_gqa3_nax_impl<D2_KV_FP16,  false, true,  OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
        else                       d2_fa_prefill_gqa3_nax_impl<D2_KV_FP16,  true,  true,  OUT_F16_V>(q_buf, k_data, k_scales, v_data, v_scales, block_table, positions, tok_bt_off, tok_kv_len, anc_masks, rot_signs, out_raw, k_sink, v_sink, args, skv, ss, sp, sr, tgid, tiitg, sg, lane); \
    } \
}

DEF_FA_PREFILL_NAX(d2_fa_prefill_gqa3_nax,     false)
DEF_FA_PREFILL_NAX(d2_fa_prefill_gqa3_nax_f16, true)

#endif // D2_HAS_NAX
