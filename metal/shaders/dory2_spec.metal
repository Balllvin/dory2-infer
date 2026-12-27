// Dory 2.0 Speculative Decoding, Tree Verify, Floodgates/LoopMax, LoopCD & External Drafter Kernels:
//   1. SoloSpec Q8_0 LoRA conditional add-on (supports One-Pass [V|D] lora_mask)
//   2. DFlash2 causal dynamic conv + bidirectional block attention (uint64_t mask, fast d=128)
//   3. Deterministic top-K selector + optional sparse softmax probs
//   4. GPU greedy verify (linear & uint64_t tree) avoiding full-vocab CPU logit copies
//   5. Floodgates / LoopMax mask-token injection & confidence early-stop gate
//   6. LoopCD contrastive decoding (OFF by default): raw mix & plausibility-masked log-prob form
// Pure MSL 4.0 — zero external dependencies.

#include "dory2_quant.h"

struct D2SsLoraArgs {
    uint32_t n_tokens;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t rank;
    float    scale;
    uint32_t use_mask;
    uint32_t _pad0;
    uint32_t _pad1;
};

struct D2DfConvArgs {
    uint32_t n_tokens;
    uint32_t dim;
    uint32_t conv_k;
    uint32_t _pad;
};

struct D2DfAttnArgs {
    uint32_t n_tokens;
    uint32_t n_heads;
    uint32_t head_dim;
    float    scale;
};

struct D2TopkArgs {
    uint32_t n_rows;
    uint32_t n_vocab;
    uint32_t k;       // <= 16
    uint32_t emit_probs;
};

struct D2VerifyArgs {
    uint32_t n_draft;   // <= 63 (n_rows = n_draft + 1)
    uint32_t n_vocab;
    uint32_t n_nodes;   // <= 64 for tree verify
    float    p_min;     // confidence gate threshold
};

struct D2FgMaskArgs {
    uint32_t n_tokens;
    uint32_t hidden_size;
    uint32_t mask_start; // first token index to replace with mask_emb
    uint32_t mask_count; // number of suffix mask tokens
};

struct D2LoopCdArgs {
    uint32_t n_rows;
    uint32_t n_vocab;
    float    alpha;      // contrastive weight (e.g. 0.5..1.0)
    float    beta_plaus; // plausibility cutoff in (0, 1] (0 = disabled for raw mix)
};

// 1. SoloSpec Q8_0 LoRA step A
kernel void d2_ss_lora_a_q8_0(
    device const uint8_t*  A         [[buffer(0)]],
    device const half*     x         [[buffer(1)]],
    device const float*    lora_mask [[buffer(2)]],
    device float*          mid       [[buffer(3)]],
    constant D2SsLoraArgs& args      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint r   = tgid.x;
    const uint tok = tgid.y;
    if (r >= args.rank || tok >= args.n_tokens) return;
    const float mk = args.use_mask ? lora_mask[tok] : 1.0f;
    if (mk == 0.0f) {
        if (lane == 0u) mid[(uint64_t)tok * args.rank + r] = 0.0f;
        return;
    }
    const uint nb = args.in_dim >> 5;
    device const uint8_t* row = A + (uint64_t)r * (uint64_t)nb * 34ul;
    device const half* xt = x + (uint64_t)tok * args.in_dim;
    float acc = 0.0f;
    for (uint bi = lane; bi < nb; bi += 32u) {
        device const uint8_t* bp = row + (uint64_t)bi * 34ul;
        const float d = (float)d2_load_half_2b(bp);
        device const packed_ushort4* u = (device const packed_ushort4*)(bp + 2u);
        device const half4* x4 = (device const half4*)(xt + bi * 32u);
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const ushort4 v = ushort4(u[j]);
            s += dot(float4(as_type<char4>(v.xy)), float4(x4[2 * j + 0]));
            s += dot(float4(as_type<char4>(v.zw)), float4(x4[2 * j + 1]));
        }
        acc = fma(d, s, acc);
    }
    const float tot = simd_sum(acc);
    if (lane == 0u) mid[(uint64_t)tok * args.rank + r] = tot * args.scale * mk;
}

kernel void d2_ss_lora_b_add_q8_0(
    device const uint8_t*  B         [[buffer(0)]],
    device const float*    mid       [[buffer(1)]],
    device const float*    lora_mask [[buffer(2)]],
    device float*          y         [[buffer(3)]],
    constant D2SsLoraArgs& args      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint o   = tgid.x;
    const uint tok = tgid.y;
    if (o >= args.out_dim || tok >= args.n_tokens) return;
    if (args.use_mask && lora_mask[tok] == 0.0f) return;
    const uint nb = args.rank >> 5;
    device const uint8_t* row = B + (uint64_t)o * (uint64_t)nb * 34ul;
    device const float* mt = mid + (uint64_t)tok * args.rank;
    float acc = 0.0f;
    for (uint bi = lane; bi < nb; bi += 32u) {
        device const uint8_t* bp = row + (uint64_t)bi * 34ul;
        const float d = (float)d2_load_half_2b(bp);
        device const packed_ushort4* u = (device const packed_ushort4*)(bp + 2u);
        device const float4* m4 = (device const float4*)(mt + bi * 32u);
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const ushort4 v = ushort4(u[j]);
            s += dot(float4(as_type<char4>(v.xy)), m4[2 * j + 0]);
            s += dot(float4(as_type<char4>(v.zw)), m4[2 * j + 1]);
        }
        acc = fma(d, s, acc);
    }
    const float tot = simd_sum(acc);
    if (lane == 0u) y[(uint64_t)tok * args.out_dim + o] += tot;
}

// 2. DFlash2 causal dynamic conv
kernel void d2_df_causal_conv(
    device const float*    x     [[buffer(0)]],
    device const float*    w     [[buffer(1)]],
    device float*          out   [[buffer(2)]],
    constant D2DfConvArgs& args  [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= args.dim || gid.y >= args.n_tokens) return;
    float acc = 0.0f;
    for (uint k = 0u; k < args.conv_k; ++k) {
        if (gid.y >= k) {
            acc = fma(x[(uint64_t)(gid.y - k) * args.dim + gid.x],
                      w[(uint64_t)gid.x * args.conv_k + k], acc);
        }
    }
    out[(uint64_t)gid.y * args.dim + gid.x] = acc;
}

// 3. DFlash2 bidirectional block attention (uint64_t mask, fast float4 path for d=128)
kernel void d2_df_block_attn(
    device const float*    q         [[buffer(0)]],
    device const float*    k         [[buffer(1)]],
    device const float*    v         [[buffer(2)]],
    device const uint64_t* anc_masks [[buffer(3)]],
    device float*          out       [[buffer(4)]],
    constant D2DfAttnArgs& args      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x, qt = tgid.y;
    if (h >= args.n_heads || qt >= args.n_tokens || args.head_dim > 256u) return;
    const uint64_t qbase = ((uint64_t)qt * args.n_heads + h) * args.head_dim;
    const uint64_t mask = (qt < 64u) ? anc_masks[qt] : (~0ul);

    if (args.head_dim == 128u) {
        constexpr float kLog2e = 1.4426950408889634f;
        const float4 qv = ((device const float4*)(q + qbase))[lane] * (args.scale * kLog2e);
        float4 o_acc = float4(0.0f);
        float m_run = -INFINITY, s_run = 0.0f;
        for (uint kt = 0u; kt < args.n_tokens && kt < 64u; ++kt) {
            if (((mask >> kt) & 1ul) == 0u) continue;
            const uint64_t kbase = ((uint64_t)kt * args.n_heads + h) * 128ul;
            const float4 kv = ((device const float4*)(k + kbase))[lane];
            const float4 vv = ((device const float4*)(v + kbase))[lane];
            const float score = simd_sum(dot(qv, kv));
            const float m_new = max(m_run, score);
            const float alpha = (s_run > 0.0f) ? fast::exp2(m_run - m_new) : 0.0f;
            const float beta  = fast::exp2(score - m_new);
            s_run = fma(s_run, alpha, beta);
            o_acc = fma(o_acc, alpha, beta * vv);
            m_run = m_new;
        }
        ((device float4*)(out + qbase))[lane] = (s_run > 0.0f) ? (o_acc / s_run) : float4(0.0f);
        return;
    }

    float m_run = -INFINITY, s_run = 0.0f;
    float acc[8];
    for (uint j = 0u; j < 8u; ++j) acc[j] = 0.0f;
    for (uint kt = 0u; kt < args.n_tokens && kt < 64u; ++kt) {
        if (((mask >> kt) & 1ul) == 0u) continue;
        const uint64_t kbase = ((uint64_t)kt * args.n_heads + h) * args.head_dim;
        float dot_qk = 0.0f;
        for (uint d = lane; d < args.head_dim; d += 32u) dot_qk = fma(q[qbase + d], k[kbase + d], dot_qk);
        const float score = simd_sum(dot_qk) * args.scale;
        const float m_new = max(m_run, score);
        const float alpha = (s_run > 0.0f) ? exp(m_run - m_new) : 0.0f;
        const float beta  = exp(score - m_new);
        s_run = fma(s_run, alpha, beta);
        for (uint j = 0u, d = lane; d < args.head_dim; d += 32u, ++j) acc[j] = fma(acc[j], alpha, beta * v[kbase + d]);
        m_run = m_new;
    }
    const float inv = (s_run > 0.0f) ? (1.0f / s_run) : 0.0f;
    for (uint j = 0u, d = lane; d < args.head_dim; d += 32u, ++j) out[qbase + d] = acc[j] * inv;
}

// 4. Deterministic top-K selector (k <= 16) with optional normalized probability output
kernel void d2_spec_topk_f32(
    device const float*   logits  [[buffer(0)]],
    device int32_t*       out_ids [[buffer(1)]],
    device float*         out_val [[buffer(2)]],
    constant D2TopkArgs&  args    [[buffer(3)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]])
{
    if (tgid >= args.n_rows || args.k == 0u || args.k > 16u) return;
    device const float* row = logits + (uint64_t)tgid * args.n_vocab;
    threadgroup float   sv[32];
    threadgroup int32_t si[32];
    int32_t picked[16];
    float   picked_v[16];
    const uint tid = sgitg * 32u + tiisg;
    const uint stride = n_sg * 32u;

    for (uint kk = 0u; kk < args.k; ++kk) {
        float bv = -INFINITY; int32_t bi = 0;
        for (uint v = tid; v < args.n_vocab; v += stride) {
            bool skip = false;
            for (uint p = 0u; p < kk; ++p) if (picked[p] == (int32_t)v) { skip = true; break; }
            if (!skip && (row[v] > bv || (row[v] == bv && (int32_t)v < bi))) { bv = row[v]; bi = (int32_t)v; }
        }
        const float sm = simd_max(bv);
        const int32_t wi = simd_min((bv == sm) ? bi : INT_MAX);
        if (tiisg == 0u) { sv[sgitg] = sm; si[sgitg] = wi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u && tiisg == 0u) {
            float fv = sv[0]; int32_t fi = si[0];
            for (uint s = 1u; s < n_sg; ++s) {
                if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) { fv = sv[s]; fi = si[s]; }
            }
            sv[0] = fv; si[0] = fi;
            out_ids[(uint64_t)tgid * args.k + kk] = fi;
            out_val[(uint64_t)tgid * args.k + kk] = fv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        picked[kk] = si[0];
        picked_v[kk] = sv[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (args.emit_probs != 0u) {
        const float mx = picked_v[0];
        float local_z = 0.0f;
        for (uint v = tid; v < args.n_vocab; v += stride) {
            const float x = row[v];
            if (isfinite(x)) local_z += exp(x - mx);
        }
        const float Z = d2_tg_sum_f32(local_z, tiisg, sgitg, n_sg, sv);
        if (tid == 0u) {
            const float iz = (Z > 0.0f) ? (1.0f / Z) : 0.0f;
            for (uint kk = 0u; kk < args.k; ++kk) {
                out_val[(uint64_t)tgid * args.k + kk] = exp(picked_v[kk] - mx) * iz;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 5. GPU greedy verify over target argmax tokens (linear chain, zero full-vocab CPU copy)
// Grid: (1, 1, 1), TG: (64, 1, 1)
kernel void d2_spec_verify_greedy_ids(
    device const int32_t* target_argmax [[buffer(0)]], // [n_draft + 1]
    device const int32_t* draft_toks    [[buffer(1)]], // [n_draft]
    device uint32_t*      out_n_acc     [[buffer(2)]], // [1]
    device int32_t*       out_emitted   [[buffer(3)]], // [n_draft + 1]
    constant D2VerifyArgs& args         [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    uint acc = 0u;
    for (uint i = 0u; i < args.n_draft; ++i) {
        const int32_t t = target_argmax[i];
        out_emitted[i] = t;
        if (t == draft_toks[i]) acc++;
        else {
            *out_n_acc = acc;
            return;
        }
    }
    out_emitted[args.n_draft] = target_argmax[args.n_draft];
    *out_n_acc = args.n_draft;
}

// GPU greedy verify over uint64_t tree (tot <= 64): finds longest exact ancestor match chain
// Grid: (1, 1, 1), TG: (1, 1, 1)
kernel void d2_spec_verify_tree_greedy(
    device const int32_t*  target_argmax [[buffer(0)]], // [n_nodes]
    device const int32_t*  node_toks     [[buffer(1)]], // [n_nodes] (node 0 = anchor)
    device const uint64_t* anc_masks     [[buffer(2)]], // [n_nodes]
    device uint32_t*       out_best_node [[buffer(3)]], // [1] deepest matched leaf/node
    device uint32_t*       out_best_len  [[buffer(4)]], // [1] matched draft count (excluding anchor)
    device int32_t*        out_path_toks [[buffer(5)]], // [n_nodes]
    constant D2VerifyArgs& args          [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u || args.n_nodes == 0u || args.n_nodes > 64u) return;
    uint best_node = 0u;
    uint best_len = 0u;
    for (uint n = 1u; n < args.n_nodes; ++n) {
        // Walk ancestors from root (0) to node n using anc_masks[n]
        uint64_t m = anc_masks[n];
        uint prev = 0u;
        uint matched = 0u;
        bool ok = ((m & 1ul) != 0ul);
        m &= ~1ul;
        while (ok && m != 0ul) {
            const uint next = (uint)ctz(m);
            m &= (m - 1ul);
            if (target_argmax[prev] != node_toks[next]) { ok = false; break; }
            prev = next;
            matched++;
        }
        if (ok && matched > best_len) {
            best_len = matched;
            best_node = n;
        }
    }
    *out_best_node = best_node;
    *out_best_len = best_len;
    // Emit path tokens (excluding root node 0 input) + bonus token from best_node
    uint64_t m = anc_masks[best_node] & ~1ul;
    uint idx = 0u;
    while (m != 0ul) {
        const uint k = (uint)ctz(m);
        m &= (m - 1ul);
        out_path_toks[idx++] = node_toks[k];
    }
    out_path_toks[idx] = target_argmax[best_node];
}

// 6. Floodgates / LoopMax: inject learned mask embedding into suffix rows [mask_start .. +mask_count)
kernel void d2_fg_inject_mask_tokens(
    device float*          hidden   [[buffer(0)]], // [n_tokens, hidden_size]
    device const float*    mask_emb [[buffer(1)]], // [hidden_size]
    constant D2FgMaskArgs& args     [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= args.hidden_size || gid.y >= args.mask_count) return;
    const uint tok = args.mask_start + gid.y;
    if (tok >= args.n_tokens) return;
    hidden[(uint64_t)tok * args.hidden_size + gid.x] = mask_emb[gid.x];
}

// Floodgates confidence gate: compute softmax max_p per row and mark keep = (max_p >= p_min)
// Grid: (n_rows, 1, 1), TG: (256, 1, 1)
kernel void d2_fg_confidence_gate(
    device const float*   logits    [[buffer(0)]],
    device float*         out_maxp  [[buffer(1)]],
    device uint32_t*      out_keep  [[buffer(2)]],
    constant D2VerifyArgs& args     [[buffer(3)]], // n_nodes = n_rows, n_vocab, p_min
    uint tgid  [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]])
{
    if (tgid >= args.n_nodes || args.n_vocab == 0u) return;
    threadgroup float scratch[32];
    device const float* row = logits + (uint64_t)tgid * args.n_vocab;
    const uint tid = sgitg * 32u + tiisg;
    const uint stride = n_sg * 32u;

    float lm = -INFINITY;
    for (uint v = tid; v < args.n_vocab; v += stride) {
        const float x = row[v];
        if (isfinite(x)) lm = max(lm, x);
    }
    const float mx = d2_tg_max_f32(lm, tiisg, sgitg, n_sg, scratch);
    float ls = 0.0f;
    for (uint v = tid; v < args.n_vocab; v += stride) {
        const float x = row[v];
        if (isfinite(x)) ls += exp(x - mx);
    }
    const float Z = d2_tg_sum_f32(ls, tiisg, sgitg, n_sg, scratch);
    if (tid == 0u) {
        const float max_p = (Z > 0.0f) ? (1.0f / Z) : 0.0f;
        out_maxp[tgid] = max_p;
        out_keep[tgid] = (max_p >= args.p_min) ? 1u : 0u;
    }
}

// 7. LoopCD (OFF by default!): raw logit mixing requested by @spec-opt (#7)
//    out[i] = final[i] + alpha * (final[i] - early[i])
kernel void d2_loopcd_mix_f32(
    device const float*   logits_final [[buffer(0)]],
    device const float*   logits_early [[buffer(1)]],
    device float*         out_logits   [[buffer(2)]],
    constant D2LoopCdArgs& args        [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    const uint64_t total = (uint64_t)args.n_rows * args.n_vocab;
    if ((uint64_t)tid >= total) return;
    const float f = logits_final[tid];
    const float e = logits_early[tid];
    out_logits[tid] = fma(args.alpha, f - e, f);
}

// LoopCD exact plausibility-masked log-prob contrastive decoding (OFF by default!)
// Grid: (n_rows, 1, 1), TG: (256, 1, 1)
kernel void d2_loopcd_contrast_logits(
    device const float*   logits_final [[buffer(0)]],
    device const float*   logits_early [[buffer(1)]],
    device float*         out_logits   [[buffer(2)]],
    constant D2LoopCdArgs& args        [[buffer(3)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint n_sg  [[simdgroups_per_threadgroup]])
{
    if (tgid >= args.n_rows || args.n_vocab == 0u) return;
    threadgroup float scratch[32];
    const uint64_t base = (uint64_t)tgid * args.n_vocab;
    device const float* rf = logits_final + base;
    device const float* re = logits_early + base;
    device float* ro = out_logits + base;
    const uint tid = sgitg * 32u + tiisg;
    const uint stride = n_sg * 32u;

    float mf = -INFINITY, me = -INFINITY;
    for (uint v = tid; v < args.n_vocab; v += stride) {
        if (isfinite(rf[v])) mf = max(mf, rf[v]);
        if (isfinite(re[v])) me = max(me, re[v]);
    }
    const float max_f = d2_tg_max_f32(mf, tiisg, sgitg, n_sg, scratch);
    const float max_e = d2_tg_max_f32(me, tiisg, sgitg, n_sg, scratch);

    float zf = 0.0f, ze = 0.0f;
    for (uint v = tid; v < args.n_vocab; v += stride) {
        if (isfinite(rf[v])) zf += exp(rf[v] - max_f);
        if (isfinite(re[v])) ze += exp(re[v] - max_e);
    }
    const float log_zf = log(max(d2_tg_sum_f32(zf, tiisg, sgitg, n_sg, scratch), 1.0e-30f));
    const float log_ze = log(max(d2_tg_sum_f32(ze, tiisg, sgitg, n_sg, scratch), 1.0e-30f));
    // Cutoff: log_p_f >= max_log_p_f + log(beta)  <=>  (rf[v] - max_f) >= log(beta)
    const float cutoff = (args.beta_plaus > 0.0f) ? log(args.beta_plaus) : -1.0e30f;

    for (uint v = tid; v < args.n_vocab; v += stride) {
        const float uf = rf[v] - max_f;
        if (!isfinite(uf) || uf < cutoff) {
            ro[v] = -INFINITY;
        } else {
            const float lpf = uf - log_zf;
            const float lpe = (re[v] - max_e) - log_ze;
            ro[v] = fma(args.alpha, lpf - lpe, lpf);
        }
    }
}
