// Dory 2.0 Exact Gated DeltaProduct (GDP) Metal 4 Kernels
// Verified against docs/MODEL_SPEC.md §2.5 & ref_vllm/gated_delta_product.py:
//   - HV=96 value heads, V=32, H=8 key/query groups, K=64, M=3 Householder sub-steps
//   - conv_k=4, conv_state_len=3 (legacy) or 3+gamma (widened loop_draft rollback)
//   - conv_dim = 3*3072 + 4*512 = 11264, in_proj = 14720
//   - Decay on sub-step s==0 only (precise exp/log), l2norm_eps=1e-6, qk_scale=0.125
//   - Default FP32 SSM state (optional BF16 round-trip for spec-verify parity)
//   - Barrier-reduced single-SG L2 norm (~12 barriers/tok vs ~24 in starter)
// Pure MSL 4.0 — zero external dependencies.

#include "dory2_quant.h"

struct D2GdpConvArgs {
    uint32_t n_tokens;       // T
    uint32_t conv_dim;       // 11264
    uint32_t in_proj_dim;    // 14720
    uint32_t conv_offset;    // 3072 (skip z)
    uint32_t conv_k;         // 4
    uint32_t conv_state_len; // 3 (legacy) or 3 + gamma (widened rollback)
    uint32_t update_state;   // 1 = commit final conv_state_len cols
    uint32_t _pad;
};

struct D2GdpStepArgs {
    uint32_t n_tokens;
    uint32_t num_v_heads;    // 96
    uint32_t v_head_dim;     // 32
    uint32_t num_k_heads;    // 8
    uint32_t k_head_dim;     // 64
    uint32_t num_householder;// 3
    uint32_t conv_dim;       // 11264
    uint32_t in_proj_dim;    // 14720
    uint32_t b_offset;       // 14336
    uint32_t a_offset;       // 14624
    uint32_t state_is_bf16;  // 0 = FP32 (default), 1 = BF16 boundary cast
    float    l2norm_eps;     // 1e-6f
    float    qk_scale;       // 0.125f
    float    softplus_thresh;// 20.0f
    uint32_t _pad0;
    uint32_t _pad1;
};

struct D2GdpCkptArgs {
    uint32_t n_elems;
    uint32_t src_off;
    uint32_t dst_off;
    uint32_t _pad;
};

struct D2GdpPackArgs {
    uint32_t n_tokens;
    uint32_t in_proj_dim;
    uint32_t dst_col;
    uint32_t width;
};

struct D2GdpBatchArgs {
    uint32_t seq_tok_len;    // T (>=1 single seq, 1 multi-slot decode)
    uint32_t n_seqs;         // B (1..64)
    uint32_t conv_dim;       // 11264
    uint32_t v_dim;          // 9216
    uint32_t k_dim;          // 1536
    uint32_t q_dim;          // 512
    uint32_t gdp_layer_slot; // [0..gdp_n_slots-1]
    uint32_t gdp_n_slots;    // total GDP layer slots per seq
    uint32_t update_state;   // 1 = commit state
    uint32_t num_v_heads;    // 96
    uint32_t num_k_heads;    // 8
    uint32_t num_householder;// 3
    uint32_t state_is_bf16;  // 0 = FP32, 1 = BF16
    float    l2norm_eps;     // 1e-6f
    float    qk_scale;       // 0.125f
    float    softplus_thresh;// 20.0f
    uint32_t snap_off;       // step snapshot base index
    uint32_t snap_count;     // 0 = off, else snapshot t < snap_count (b == 0)
    uint32_t conv_state_len; // 0/3 = legacy 3-col, else widened 3 + gamma (<= 32)
    uint32_t chain_offset;   // offset in widened conv window for d2_gdp_seed_chain_slot
};

struct D2GdpSeedChainArgs {
    uint32_t accepted_slot;  // source slot index
    uint32_t chain_slot;     // destination draft chain slot index
    uint32_t gdp_layer_slot;
    uint32_t gdp_n_slots;
    uint32_t num_v_heads;    // 96
    uint32_t conv_dim;       // 11264
    uint32_t src_conv_len;   // 3 + gamma (or 3)
    uint32_t dst_conv_len;   // 3
    uint32_t conv_offset;    // start col in [0..src_conv_len-3]
    uint32_t state_is_bf16;  // 0 = FP32, 1 = BF16
    uint32_t use_ssm_snap;   // 1 = copy SSM from snap buffer at snap_idx
    uint32_t snap_idx;
};

static inline float d2_gdp_softplus_exact(float x, float thresh) {
    return (x <= thresh) ? precise::log(1.0f + precise::exp(x)) : x;
}

static inline float4 d2_gdp_bf16_round_f4(float4 v) {
    const uint4 u = as_type<uint4>(v);
    return as_type<float4>((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

static inline void d2_gdp_store_state4(
    device void* pool, uint64_t off, float4 sr[4], uint32_t state_is_bf16)
{
    if (state_is_bf16 != 0u) {
        device uint16_t* sp = (device uint16_t*)pool + off;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint4 u = as_type<uint4>(sr[j]);
            sp[j * 4u + 0u] = uint16_t((u.x + 0x7FFFu + ((u.x >> 16) & 1u)) >> 16);
            sp[j * 4u + 1u] = uint16_t((u.y + 0x7FFFu + ((u.y >> 16) & 1u)) >> 16);
            sp[j * 4u + 2u] = uint16_t((u.z + 0x7FFFu + ((u.z >> 16) & 1u)) >> 16);
            sp[j * 4u + 3u] = uint16_t((u.w + 0x7FFFu + ((u.w >> 16) & 1u)) >> 16);
        }
    } else {
        device float4* sp = (device float4*)((device float*)pool + off);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) sp[j] = sr[j];
    }
}

static inline void d2_gdp_load_state4(
    device const void* pool, uint64_t off, thread float4 sr[4], uint32_t state_is_bf16)
{
    if (state_is_bf16 != 0u) {
        device const uint16_t* sp = (device const uint16_t*)pool + off;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            sr[j] = float4(d2_bf16_to_f32(sp[j * 4u + 0u]), d2_bf16_to_f32(sp[j * 4u + 1u]),
                           d2_bf16_to_f32(sp[j * 4u + 2u]), d2_bf16_to_f32(sp[j * 4u + 3u]));
        }
    } else {
        device const float4* sp = (device const float4*)((device const float*)pool + off);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) sr[j] = sp[j];
    }
}

// Legacy causal depthwise conv1d (k=4) + SiLU over [v0..v2 | k0..k2 | q]
kernel void d2_gdp_conv1d_silu(
    device const float*   in_proj    [[buffer(0)]],
    device const float*   conv_w     [[buffer(1)]],
    device float*         conv_state [[buffer(2)]],
    device float*         conv_out   [[buffer(3)]],
    constant D2GdpConvArgs& args     [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= args.conv_dim) return;
    const uint C = args.conv_dim;
    const uint P = args.in_proj_dim;
    const uint O = args.conv_offset;
    const uint W = (args.conv_state_len >= 3u) ? args.conv_state_len : 3u;
    const uint64_t base = (uint64_t)tid * W;

    float h0 = conv_state[base + W - 3u];
    float h1 = conv_state[base + W - 2u];
    float h2 = conv_state[base + W - 1u];
    const float w0 = conv_w[(uint64_t)tid * 4ul + 0u];
    const float w1 = conv_w[(uint64_t)tid * 4ul + 1u];
    const float w2 = conv_w[(uint64_t)tid * 4ul + 2u];
    const float w3 = conv_w[(uint64_t)tid * 4ul + 3u];

    for (uint t = 0u; t < args.n_tokens; ++t) {
        const float x = in_proj[(uint64_t)t * P + O + tid];
        const float acc = fma(w0, h0, fma(w1, h1, fma(w2, h2, w3 * x)));
        conv_out[(uint64_t)t * C + tid] = d2_silu(acc);
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (args.update_state != 0u) {
        if (W == 3u) {
            conv_state[base + 0u] = h0;
            conv_state[base + 1u] = h1;
            conv_state[base + 2u] = h2;
        } else {
            const uint T = args.n_tokens;
            if (T < W) {
                for (uint i = T; i < W; ++i) conv_state[base + (i - T)] = conv_state[base + i];
                for (uint t = 0u; t < T; ++t) conv_state[base + (W - T + t)] = in_proj[(uint64_t)t * P + O + tid];
            } else {
                for (uint i = 0u; i < W; ++i) conv_state[base + i] = in_proj[(uint64_t)(T - W + i) * P + O + tid];
            }
        }
    }
}

// Zero-barrier quad-lane (4 lanes per v_row, k_seg = tid & 3) GDP token update.
// Eliminates all 12 threadgroup_barriers/tok + tg_k4/tg_v + sg0 stall!
// Every 4 consecutive lanes share one simdgroup (32 % 4 == 0) and hold one full
// 64-element row of sr[0..3] (16 floats/lane). L1 broadcasts k[64] across all 32 rows.
static inline float d2_gdp_quad_step(
    thread float4 sr[4],
    device const float* k_base,
    device const float* v_base,
    device const float* q_base,
    device const float* b_ptr,
    float raw_a, float neg_exp_a,
    uint hv, uint h, uint v_row, uint k_seg,
    uint Vdim, uint Kdim, uint num_v_heads, uint num_householder,
    float l2norm_eps, float qk_scale, float softplus_thresh,
    uint state_is_bf16)
{
    const uint k4_off = k_seg * 4u;
    const float sp_a  = d2_gdp_softplus_exact(raw_a, softplus_thresh);
    const float decay = precise::exp(neg_exp_a * sp_a);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) sr[j] *= decay;

    // Householder delta-rule loop (M = 3 typical)
    for (uint s = 0u; s < num_householder; ++s) {
        device const float4* kp = (device const float4*)(k_base + (uint64_t)s * Kdim + (uint64_t)h * 64ul);
        const float4 k0 = kp[k4_off + 0u];
        const float4 k1 = kp[k4_off + 1u];
        const float4 k2 = kp[k4_off + 2u];
        const float4 k3 = kp[k4_off + 3u];
        float ss = (dot(k0, k0) + dot(k1, k1)) + (dot(k2, k2) + dot(k3, k3));
        ss += simd_shuffle_xor(ss, 1u);
        ss += simd_shuffle_xor(ss, 2u);
        const float inv = metal::rsqrt(ss + l2norm_eps);

        float p_dot = (dot(sr[0], k0) + dot(sr[1], k1)) + (dot(sr[2], k2) + dot(sr[3], k3));
        p_dot += simd_shuffle_xor(p_dot, 1u);
        p_dot += simd_shuffle_xor(p_dot, 2u);
        p_dot *= inv;

        const float beta_s = d2_sigmoid(b_ptr[s * num_v_heads + hv]);
        const float v_val  = v_base[(uint64_t)s * Vdim + (uint64_t)hv * 32ul + v_row];
        const float delta  = (v_val - p_dot) * beta_s * inv;

        sr[0] = fma(delta, k0, sr[0]);
        sr[1] = fma(delta, k1, sr[1]);
        sr[2] = fma(delta, k2, sr[2]);
        sr[3] = fma(delta, k3, sr[3]);
    }

    // Query read (normalized + qk_scale)
    device const float4* qp = (device const float4*)(q_base + (uint64_t)h * 64ul);
    const float4 q0 = qp[k4_off + 0u];
    const float4 q1 = qp[k4_off + 1u];
    const float4 q2 = qp[k4_off + 2u];
    const float4 q3 = qp[k4_off + 3u];
    float qss = (dot(q0, q0) + dot(q1, q1)) + (dot(q2, q2) + dot(q3, q3));
    qss += simd_shuffle_xor(qss, 1u);
    qss += simd_shuffle_xor(qss, 2u);
    const float qinv = metal::rsqrt(qss + l2norm_eps) * qk_scale;

    float q_dot = (dot(sr[0], q0) + dot(sr[1], q1)) + (dot(sr[2], q2) + dot(sr[3], q3));
    q_dot += simd_shuffle_xor(q_dot, 1u);
    q_dot += simd_shuffle_xor(q_dot, 2u);

    if (state_is_bf16 != 0u) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) sr[j] = d2_gdp_bf16_round_f4(sr[j]);
    }
    return q_dot * qinv;
}

// Register-resident FP32 GDP recurrent scan (1 TG = 1 value head hv, 128 threads = 4 SGs)
// Zero threadgroup memory and zero barriers inside the token loop!
kernel void d2_gdp_recurrent(
    device const float*   conv_out   [[buffer(0)]],
    device const float*   in_proj    [[buffer(1)]],
    device const float*   A_log      [[buffer(2)]],
    device const float*   dt_bias    [[buffer(3)]],
    device void*          ssm_state  [[buffer(4)]],
    device float*         o_out      [[buffer(5)]],
    constant D2GdpStepArgs& args     [[buffer(6)]],
    uint hv    [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]])
{
    (void)sgitg; (void)tiisg;
    if (hv >= args.num_v_heads) return;
    if (args.v_head_dim != 32u || args.k_head_dim != 64u) return;

    const uint g_per_k = args.num_v_heads / args.num_k_heads;
    const uint h = hv / g_per_k;
    const uint v_row = tid >> 2;
    const uint k_seg = tid & 3u;
    const float neg_exp_a = -precise::exp(A_log[hv]);
    const float bias_hv   = dt_bias[hv];

    const uint64_t state_off = ((uint64_t)hv * 32ul + v_row) * 64ul + k_seg * 16u;
    float4 sr[4];
    d2_gdp_load_state4(ssm_state, state_off, sr, args.state_is_bf16);

    const uint Vdim = args.num_v_heads * 32u;
    const uint Kdim = args.num_k_heads * 64u;
    const uint k_off_ct = args.num_householder * Vdim;
    const uint q_off_ct = k_off_ct + args.num_householder * Kdim;

    for (uint t = 0u; t < args.n_tokens; ++t) {
        device const float* ct = conv_out + (uint64_t)t * args.conv_dim;
        device const float* ip = in_proj  + (uint64_t)t * args.in_proj_dim;
        const float out_val = d2_gdp_quad_step(
            sr, ct + k_off_ct, ct, ct + q_off_ct, ip + args.b_offset,
            ip[args.a_offset + hv] + bias_hv, neg_exp_a,
            hv, h, v_row, k_seg, Vdim, Kdim, args.num_v_heads, args.num_householder,
            args.l2norm_eps, args.qk_scale, args.softplus_thresh, args.state_is_bf16);
        if (k_seg == 0u) o_out[(uint64_t)t * Vdim + hv * 32u + v_row] = out_val;
    }

    d2_gdp_store_state4(ssm_state, state_off, sr, args.state_is_bf16);
}

kernel void d2_gdp_copy_u32(
    device const uint32_t* src  [[buffer(0)]],
    device uint32_t*       dst  [[buffer(1)]],
    constant D2GdpCkptArgs& args [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < args.n_elems) dst[args.dst_off + tid] = src[args.src_off + tid];
}

kernel void d2_gdp_pack_in_proj(
    device const float*   src  [[buffer(0)]],
    device float*         dst  [[buffer(1)]],
    constant D2GdpPackArgs& args [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= args.width || gid.y >= args.n_tokens) return;
    dst[(uint64_t)gid.y * args.in_proj_dim + args.dst_col + gid.x] =
        src[(uint64_t)gid.y * args.width + gid.x];
}

kernel void d2_add_bias_f32(
    device float*       x    [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant D2GdpPackArgs& args [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= args.width || gid.y >= args.n_tokens) return;
    x[(uint64_t)gid.y * args.width + gid.x] += bias[gid.x];
}

// Batched split-projection conv1d + SiLU (supports legacy W=3 and widened W=3+gamma window!)
kernel void d2_gdp_conv1d_silu_batched(
    device const float*    v_in       [[buffer(0)]],
    device const float*    k_in       [[buffer(1)]],
    device const float*    q_in       [[buffer(2)]],
    device const float*    conv_w     [[buffer(3)]],
    device float*          conv_pool  [[buffer(4)]], // [max_slots, gdp_n_slots, C, W]
    device float*          conv_out   [[buffer(5)]],
    device const uint32_t* slot_ids   [[buffer(6)]],
    device const uint32_t* active_mask[[buffer(7)]],
    constant D2GdpBatchArgs& args     [[buffer(8)]],
    device float*          conv_snap  [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint tid = gid.x;
    const uint b   = gid.y;
    if (tid >= args.conv_dim || b >= args.n_seqs) return;
    if (active_mask[b] == 0u) return;

    const uint C = args.conv_dim;
    const uint W = (args.conv_state_len >= 3u) ? args.conv_state_len : 3u;
    const uint64_t layer_elems = (uint64_t)C * W;
    const uint64_t cs_base = ((uint64_t)slot_ids[b] * args.gdp_n_slots + args.gdp_layer_slot) * layer_elems + (uint64_t)tid * W;
    float h0 = conv_pool[cs_base + W - 3u];
    float h1 = conv_pool[cs_base + W - 2u];
    float h2 = conv_pool[cs_base + W - 1u];
    const float w0 = conv_w[(uint64_t)tid * 4ul + 0u];
    const float w1 = conv_w[(uint64_t)tid * 4ul + 1u];
    const float w2 = conv_w[(uint64_t)tid * 4ul + 2u];
    const float w3 = conv_w[(uint64_t)tid * 4ul + 3u];

    const bool is_v = (tid < args.v_dim);
    const bool is_k = (!is_v && tid < args.v_dim + args.k_dim);
    const uint src_dim = is_v ? args.v_dim : (is_k ? args.k_dim : args.q_dim);
    const uint src_col = is_v ? tid : (is_k ? (tid - args.v_dim) : (tid - args.v_dim - args.k_dim));
    device const float* src_base = is_v ? v_in : (is_k ? k_in : q_in);

    const uint T = args.seq_tok_len;
    const uint t0 = b * T;
    if (args.snap_count == 0u || b != 0u) {
        uint t = 0u;
        for (; t + 3u < T; t += 4u) {
            const float x0 = src_base[(uint64_t)(t0 + t + 0u) * src_dim + src_col];
            const float x1 = src_base[(uint64_t)(t0 + t + 1u) * src_dim + src_col];
            const float x2 = src_base[(uint64_t)(t0 + t + 2u) * src_dim + src_col];
            const float x3 = src_base[(uint64_t)(t0 + t + 3u) * src_dim + src_col];
            conv_out[(uint64_t)(t0 + t + 0u) * C + tid] = d2_silu(fma(w0, h0, fma(w1, h1, fma(w2, h2, w3 * x0))));
            conv_out[(uint64_t)(t0 + t + 1u) * C + tid] = d2_silu(fma(w0, h1, fma(w1, h2, fma(w2, x0, w3 * x1))));
            conv_out[(uint64_t)(t0 + t + 2u) * C + tid] = d2_silu(fma(w0, h2, fma(w1, x0, fma(w2, x1, w3 * x2))));
            conv_out[(uint64_t)(t0 + t + 3u) * C + tid] = d2_silu(fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * x3))));
            h0 = x1; h1 = x2; h2 = x3;
        }
        for (; t < T; ++t) {
            const float x = src_base[(uint64_t)(t0 + t) * src_dim + src_col];
            conv_out[(uint64_t)(t0 + t) * C + tid] = d2_silu(fma(w0, h0, fma(w1, h1, fma(w2, h2, w3 * x))));
            h0 = h1; h1 = h2; h2 = x;
        }
    } else {
        for (uint t = 0u; t < T; ++t) {
            const float x = src_base[(uint64_t)(t0 + t) * src_dim + src_col];
            const float acc = fma(w0, h0, fma(w1, h1, fma(w2, h2, w3 * x)));
            conv_out[(uint64_t)(t0 + t) * C + tid] = d2_silu(acc);
            h0 = h1; h1 = h2; h2 = x;
            if (t < args.snap_count) {
                const uint64_t scs = ((uint64_t)(args.snap_off + t) * args.gdp_n_slots + args.gdp_layer_slot) * ((uint64_t)C * 3ul) + (uint64_t)tid * 3ul;
                conv_snap[scs + 0u] = h0;
                conv_snap[scs + 1u] = h1;
                conv_snap[scs + 2u] = h2;
            }
        }
    }
    if (args.update_state != 0u) {
        if (W == 3u) {
            conv_pool[cs_base + 0u] = h0;
            conv_pool[cs_base + 1u] = h1;
            conv_pool[cs_base + 2u] = h2;
        } else {
            if (T < W) {
                for (uint i = T; i < W; ++i) conv_pool[cs_base + (i - T)] = conv_pool[cs_base + i];
                for (uint t = 0u; t < T; ++t) conv_pool[cs_base + (W - T + t)] = src_base[(uint64_t)(t0 + t) * src_dim + src_col];
            } else {
                for (uint i = 0u; i < W; ++i) conv_pool[cs_base + i] = src_base[(uint64_t)(t0 + T - W + i) * src_dim + src_col];
            }
        }
    }
}

// Explicit widened conv window kernel writing conv_win_out[slot, layer_slot, C, W] (W = 3 + gamma)
// for zero-replay loop_draft rollback. Mirrors vLLM speculator.py widened conv window.
kernel void d2_gdp_conv1d_silu_widened(
    device const float*    v_in         [[buffer(0)]],
    device const float*    k_in         [[buffer(1)]],
    device const float*    q_in         [[buffer(2)]],
    device const float*    conv_w       [[buffer(3)]],
    device float*          conv_pool    [[buffer(4)]], // [max_slots, gdp_n_slots, C, 3]
    device float*          conv_win_out [[buffer(5)]], // [max_slots, gdp_n_slots, C, W] (W = 3 + gamma)
    device float*          conv_out     [[buffer(6)]],
    device const uint32_t* slot_ids     [[buffer(7)]],
    device const uint32_t* active_mask  [[buffer(8)]],
    constant D2GdpBatchArgs& args       [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint tid = gid.x;
    const uint b   = gid.y;
    if (tid >= args.conv_dim || b >= args.n_seqs) return;
    if (active_mask[b] == 0u) return;

    const uint C = args.conv_dim;
    const uint W = max(3u, args.conv_state_len);
    const uint64_t cs_base = ((uint64_t)slot_ids[b] * args.gdp_n_slots + args.gdp_layer_slot) * ((uint64_t)C * 3ul) + (uint64_t)tid * 3ul;
    const uint64_t cw_base = ((uint64_t)slot_ids[b] * args.gdp_n_slots + args.gdp_layer_slot) * ((uint64_t)C * W) + (uint64_t)tid * W;

    const float init0 = conv_pool[cs_base + 0u];
    const float init1 = conv_pool[cs_base + 1u];
    const float init2 = conv_pool[cs_base + 2u];
    float h0 = init0, h1 = init1, h2 = init2;

    const float w0 = conv_w[(uint64_t)tid * 4ul + 0u];
    const float w1 = conv_w[(uint64_t)tid * 4ul + 1u];
    const float w2 = conv_w[(uint64_t)tid * 4ul + 2u];
    const float w3 = conv_w[(uint64_t)tid * 4ul + 3u];

    const bool is_v = (tid < args.v_dim);
    const bool is_k = (!is_v && tid < args.v_dim + args.k_dim);
    const uint src_dim = is_v ? args.v_dim : (is_k ? args.k_dim : args.q_dim);
    const uint src_col = is_v ? tid : (is_k ? (tid - args.v_dim) : (tid - args.v_dim - args.k_dim));
    device const float* src_base = is_v ? v_in : (is_k ? k_in : q_in);

    // Populate widened window [init0, init1, init2, x_0, x_1, ...] up to W columns
    conv_win_out[cw_base + 0u] = init0;
    conv_win_out[cw_base + 1u] = init1;
    conv_win_out[cw_base + 2u] = init2;

    const uint T = args.seq_tok_len;
    const uint t0 = b * T;
    for (uint t = 0u; t < T; ++t) {
        const float x = src_base[(uint64_t)(t0 + t) * src_dim + src_col];
        const float acc = fma(w0, h0, fma(w1, h1, fma(w2, h2, w3 * x)));
        conv_out[(uint64_t)(t0 + t) * C + tid] = d2_silu(acc);
        if (3u + t < W) conv_win_out[cw_base + 3u + t] = x;
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (args.update_state != 0u) {
        conv_pool[cs_base + 0u] = h0;
        conv_pool[cs_base + 1u] = h1;
        conv_pool[cs_base + 2u] = h2;
    }
}

// Seed loop_draft chain_slot from accepted_slot SSM state (or snapshot) + sliced conv window
// Grid: (max(ceil(conv_dim/256), (num_v_heads*32*64/4 + 255)/256), 1, 1), TG: (256, 1, 1)
kernel void d2_gdp_seed_chain_slot(
    device const uint8_t*      ssm_pool [[buffer(0)]],
    device const uint8_t*      ssm_snap [[buffer(1)]],
    device uint8_t*            ssm_dst  [[buffer(2)]],
    device const float*        conv_win [[buffer(3)]],
    device float*              conv_dst [[buffer(4)]],
    constant D2GdpSeedChainArgs& args   [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    // 1. Slice 3 conv columns at conv_offset into chain_slot
    if (tid < args.conv_dim && args.conv_offset + args.dst_conv_len <= args.src_conv_len) {
        const uint64_t src_base = ((uint64_t)args.accepted_slot * args.gdp_n_slots + args.gdp_layer_slot)
                                * ((uint64_t)args.conv_dim * args.src_conv_len)
                                + (uint64_t)tid * args.src_conv_len + args.conv_offset;
        const uint64_t dst_base = ((uint64_t)args.chain_slot * args.gdp_n_slots + args.gdp_layer_slot)
                                * ((uint64_t)args.conv_dim * args.dst_conv_len)
                                + (uint64_t)tid * args.dst_conv_len;
        for (uint j = 0u; j < args.dst_conv_len; ++j) {
            conv_dst[dst_base + j] = conv_win[src_base + j];
        }
    }

    // 2. Copy SSM state (196,608 elems = 786,432 B FP32 or 393,216 B BF16) as uint4 chunks
    const uint64_t ssm_elems = (uint64_t)args.num_v_heads * 32ul * 64ul;
    const uint64_t elem_b = (args.state_is_bf16 != 0u) ? 2ul : 4ul;
    const uint64_t layer_b = ssm_elems * elem_b;
    const uint64_t total_u4 = layer_b >> 4;
    if (tid < total_u4) {
        const uint64_t src_off = (args.use_ssm_snap != 0u)
            ? ((uint64_t)args.snap_idx * args.gdp_n_slots + args.gdp_layer_slot) * layer_b
            : ((uint64_t)args.accepted_slot * args.gdp_n_slots + args.gdp_layer_slot) * layer_b;
        const uint64_t dst_off = ((uint64_t)args.chain_slot * args.gdp_n_slots + args.gdp_layer_slot) * layer_b;
        device const uint4* sp = (device const uint4*)((args.use_ssm_snap != 0u ? ssm_snap : ssm_pool) + src_off);
        device uint4* dp = (device uint4*)(ssm_dst + dst_off);
        dp[tid] = sp[tid];
    }
}

// Batched split-projection GDP recurrence (per_loop gdp_layer_slot, active_mask, snapshot)
// Zero TG memory and zero threadgroup barriers inside the token loop!
kernel void d2_gdp_recurrent_batched(
    device const float*    conv_out    [[buffer(0)]],
    device const float*    b_in        [[buffer(1)]],
    device const float*    a_in        [[buffer(2)]],
    device const float*    A_log       [[buffer(3)]],
    device const float*    dt_bias     [[buffer(4)]],
    device void*           ssm_pool    [[buffer(5)]],
    device float*          o_out       [[buffer(6)]],
    device const uint32_t* slot_ids    [[buffer(7)]],
    device const uint32_t* active_mask [[buffer(8)]],
    constant D2GdpBatchArgs& args      [[buffer(9)]],
    device void*           ssm_snap    [[buffer(10)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sgitg [[simdgroup_index_in_threadgroup]],
    uint  tiisg [[thread_index_in_simdgroup]])
{
    (void)sgitg; (void)tiisg;
    const uint hv = tgid.x;
    const uint b  = tgid.y;
    if (hv >= args.num_v_heads || b >= args.n_seqs) return;
    if (active_mask[b] == 0u) return;

    const uint g_per_k = args.num_v_heads / args.num_k_heads;
    const uint h = hv / g_per_k;
    const uint v_row = tid >> 2;
    const uint k_seg = tid & 3u;
    const float neg_exp_a = -precise::exp(A_log[hv]);
    const float bias_hv   = dt_bias[hv];

    const uint64_t layer_elems = (uint64_t)args.num_v_heads * 32ul * 64ul;
    const uint64_t state_off = ((uint64_t)slot_ids[b] * args.gdp_n_slots + args.gdp_layer_slot) * layer_elems
                             + ((uint64_t)hv * 32ul + v_row) * 64ul + k_seg * 16u;
    float4 sr[4];
    d2_gdp_load_state4(ssm_pool, state_off, sr, args.state_is_bf16);

    const uint Vdim = args.num_v_heads * 32u;
    const uint Kdim = args.num_k_heads * 64u;
    const uint Bdim = args.num_householder * args.num_v_heads;
    const uint k_off_ct = args.num_householder * Vdim;
    const uint q_off_ct = k_off_ct + args.num_householder * Kdim;
    const uint T = args.seq_tok_len;
    const uint t0 = b * T;
    const bool do_snap = (args.snap_count != 0u && b == 0u);

    for (uint t = 0u; t < T; ++t) {
        const uint row = t0 + t;
        device const float* ct = conv_out + (uint64_t)row * args.conv_dim;
        device const float* bt = b_in     + (uint64_t)row * Bdim;
        device const float* at = a_in     + (uint64_t)row * args.num_v_heads;

        // Overlap decay + s=0..2 key/beta/v loads & rsqrt with ssm_pool DRAM load latency on t==0;
        // keep q0..q3 loads AFTER s=0..2 to keep peak live registers low (~36 vs ~52)!
        const uint k4_off = k_seg * 4u;
        const float sp_a  = d2_gdp_softplus_exact(at[hv] + bias_hv, args.softplus_thresh);
        const float decay = precise::exp(neg_exp_a * sp_a);

        if (args.num_householder == 3u) {
            // Prefetch s=0 k/ss/inv/beta/v BEFORE touching sr[0..3]!
            device const float4* kp0 = (device const float4*)(ct + k_off_ct + (uint64_t)h * 64ul);
            const float4 ka0 = kp0[k4_off + 0u], ka1 = kp0[k4_off + 1u];
            const float4 ka2 = kp0[k4_off + 2u], ka3 = kp0[k4_off + 3u];
            float ssa = (dot(ka0, ka0) + dot(ka1, ka1)) + (dot(ka2, ka2) + dot(ka3, ka3));
            ssa += simd_shuffle_xor(ssa, 1u);
            ssa += simd_shuffle_xor(ssa, 2u);
            const float inva = metal::rsqrt(ssa + args.l2norm_eps);
            const float betaa = d2_sigmoid(bt[hv]);
            const float va = ct[(uint64_t)hv * 32ul + v_row];

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sr[j] *= decay;
            {
                float p_dot = (dot(sr[0], ka0) + dot(sr[1], ka1)) + (dot(sr[2], ka2) + dot(sr[3], ka3));
                p_dot += simd_shuffle_xor(p_dot, 1u);
                p_dot += simd_shuffle_xor(p_dot, 2u);
                const float delta = (va - p_dot * inva) * betaa * inva;
                sr[0] = fma(delta, ka0, sr[0]);
                sr[1] = fma(delta, ka1, sr[1]);
                sr[2] = fma(delta, ka2, sr[2]);
                sr[3] = fma(delta, ka3, sr[3]);
            }
            #pragma unroll
            for (uint s = 1u; s < 3u; ++s) {
                device const float4* kp = (device const float4*)(ct + k_off_ct + (uint64_t)s * Kdim + (uint64_t)h * 64ul);
                const float4 k0 = kp[k4_off + 0u], k1 = kp[k4_off + 1u];
                const float4 k2 = kp[k4_off + 2u], k3 = kp[k4_off + 3u];
                float ss = (dot(k0, k0) + dot(k1, k1)) + (dot(k2, k2) + dot(k3, k3));
                ss += simd_shuffle_xor(ss, 1u);
                ss += simd_shuffle_xor(ss, 2u);
                const float inv = metal::rsqrt(ss + args.l2norm_eps);
                const float beta_s = d2_sigmoid(bt[s * args.num_v_heads + hv]);
                const float v_val  = ct[(uint64_t)s * Vdim + (uint64_t)hv * 32ul + v_row];
                float p_dot = (dot(sr[0], k0) + dot(sr[1], k1)) + (dot(sr[2], k2) + dot(sr[3], k3));
                p_dot += simd_shuffle_xor(p_dot, 1u);
                p_dot += simd_shuffle_xor(p_dot, 2u);
                const float delta = (v_val - p_dot * inv) * beta_s * inv;
                sr[0] = fma(delta, k0, sr[0]);
                sr[1] = fma(delta, k1, sr[1]);
                sr[2] = fma(delta, k2, sr[2]);
                sr[3] = fma(delta, k3, sr[3]);
            }
            device const float4* qp = (device const float4*)(ct + q_off_ct + (uint64_t)h * 64ul);
            const float4 q0 = qp[k4_off + 0u], q1 = qp[k4_off + 1u];
            const float4 q2 = qp[k4_off + 2u], q3 = qp[k4_off + 3u];
            float qss = (dot(q0, q0) + dot(q1, q1)) + (dot(q2, q2) + dot(q3, q3));
            qss += simd_shuffle_xor(qss, 1u);
            qss += simd_shuffle_xor(qss, 2u);
            const float qinv = metal::rsqrt(qss + args.l2norm_eps) * args.qk_scale;
            float q_dot = (dot(sr[0], q0) + dot(sr[1], q1)) + (dot(sr[2], q2) + dot(sr[3], q3));
            q_dot += simd_shuffle_xor(q_dot, 1u);
            q_dot += simd_shuffle_xor(q_dot, 2u);
            if (args.state_is_bf16 != 0u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) sr[j] = d2_gdp_bf16_round_f4(sr[j]);
            }
            if (k_seg == 0u) o_out[(uint64_t)row * Vdim + hv * 32u + v_row] = q_dot * qinv;
        } else {
            const float out_val = d2_gdp_quad_step(
                sr, ct + k_off_ct, ct, ct + q_off_ct, bt,
                at[hv] + bias_hv, neg_exp_a,
                hv, h, v_row, k_seg, Vdim, Kdim, args.num_v_heads, args.num_householder,
                args.l2norm_eps, args.qk_scale, args.softplus_thresh, args.state_is_bf16);
            if (k_seg == 0u) o_out[(uint64_t)row * Vdim + hv * 32u + v_row] = out_val;
        }

        if (do_snap && t < args.snap_count) {
            const uint64_t soff = ((uint64_t)(args.snap_off + t) * args.gdp_n_slots + args.gdp_layer_slot) * layer_elems
                                + ((uint64_t)hv * 32ul + v_row) * 64ul + k_seg * 16u;
            d2_gdp_store_state4(ssm_snap, soff, sr, args.state_is_bf16);
        }
    }

    if (args.update_state != 0u) {
        d2_gdp_store_state4(ssm_pool, state_off, sr, args.state_is_bf16);
    }
}

// High-occupancy 2-row/quad batched GDP recurrence (0 B TG, 0 barriers, 2x fewer K/Q/exp/rsqrt ops!)
// Grid: (num_v_heads * 2 = 192, n_seqs, 1), TG: (32, 1, 1) [1 SG/TG -> 9.6 TGs/core, 4% tail vs 20%!].
// Exact same bindings (0..10) and D2GdpBatchArgs as d2_gdp_recurrent_batched.
kernel void d2_gdp_recurrent_batched_2r(
    device const float*    conv_out    [[buffer(0)]],
    device const float*    b_in        [[buffer(1)]],
    device const float*    a_in        [[buffer(2)]],
    device const float*    A_log       [[buffer(3)]],
    device const float*    dt_bias     [[buffer(4)]],
    device void*           ssm_pool    [[buffer(5)]],
    device float*          o_out       [[buffer(6)]],
    device const uint32_t* slot_ids    [[buffer(7)]],
    device const uint32_t* active_mask [[buffer(8)]],
    constant D2GdpBatchArgs& args      [[buffer(9)]],
    device void*           ssm_snap    [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint hv = tgid.x >> 1;
    const uint half_v = tgid.x & 1u;  // 0 -> rows [0..7, 8..15], 1 -> rows [16..23, 24..31]
    const uint b = tgid.y;
    if (hv >= args.num_v_heads || b >= args.n_seqs) return;
    if (active_mask[b] == 0u) return;

    const uint g_per_k = args.num_v_heads / args.num_k_heads;
    const uint h = hv / g_per_k;
    const uint v_r0 = half_v * 16u + (lane >> 2);
    const uint v_r1 = v_r0 + 8u;
    const uint k_seg = lane & 3u;
    const uint k4_off = k_seg * 4u;
    const float neg_exp_a = -precise::exp(A_log[hv]);
    const float bias_hv = dt_bias[hv];

    const uint64_t layer_elems = (uint64_t)args.num_v_heads * 32ul * 64ul;
    const uint64_t base_hv = ((uint64_t)slot_ids[b] * args.gdp_n_slots + args.gdp_layer_slot) * layer_elems
                           + (uint64_t)hv * 32ul * 64ul + k_seg * 16u;
    const uint64_t off0 = base_hv + (uint64_t)v_r0 * 64ul;
    const uint64_t off1 = base_hv + (uint64_t)v_r1 * 64ul;
    float4 sr0[4], sr1[4];
    d2_gdp_load_state4(ssm_pool, off0, sr0, args.state_is_bf16);
    d2_gdp_load_state4(ssm_pool, off1, sr1, args.state_is_bf16);

    const uint Vdim = args.num_v_heads * 32u;
    const uint Kdim = args.num_k_heads * 64u;
    const uint Bdim = args.num_householder * args.num_v_heads;
    const uint k_off_ct = args.num_householder * Vdim;
    const uint q_off_ct = k_off_ct + args.num_householder * Kdim;
    const uint T = args.seq_tok_len;
    const uint t0 = b * T;
    const bool do_snap = (args.snap_count != 0u && b == 0u);

    for (uint t = 0u; t < T; ++t) {
        const uint row = t0 + t;
        device const float* ct = conv_out + (uint64_t)row * args.conv_dim;
        device const float* bt = b_in     + (uint64_t)row * Bdim;
        device const float* at = a_in     + (uint64_t)row * args.num_v_heads;

        const float sp_a  = d2_gdp_softplus_exact(at[hv] + bias_hv, args.softplus_thresh);
        const float decay = precise::exp(neg_exp_a * sp_a);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) { sr0[j] *= decay; sr1[j] *= decay; }

        for (uint s = 0u; s < args.num_householder; ++s) {
            device const float4* kp = (device const float4*)(ct + k_off_ct + (uint64_t)s * Kdim + (uint64_t)h * 64ul);
            const float4 k0 = kp[k4_off + 0u], k1 = kp[k4_off + 1u];
            const float4 k2 = kp[k4_off + 2u], k3 = kp[k4_off + 3u];
            float ss = (dot(k0, k0) + dot(k1, k1)) + (dot(k2, k2) + dot(k3, k3));
            ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 2u);
            const float inv = metal::rsqrt(ss + args.l2norm_eps);

            float p0 = (dot(sr0[0], k0) + dot(sr0[1], k1)) + (dot(sr0[2], k2) + dot(sr0[3], k3));
            float p1 = (dot(sr1[0], k0) + dot(sr1[1], k1)) + (dot(sr1[2], k2) + dot(sr1[3], k3));
            p0 += simd_shuffle_xor(p0, 1u); p0 += simd_shuffle_xor(p0, 2u);
            p1 += simd_shuffle_xor(p1, 1u); p1 += simd_shuffle_xor(p1, 2u);
            const float b_inv = d2_sigmoid(bt[s * args.num_v_heads + hv]) * inv;
            const uint64_t vb = (uint64_t)s * Vdim + (uint64_t)hv * 32ul;
            const float d0 = (ct[vb + v_r0] - p0 * inv) * b_inv;
            const float d1 = (ct[vb + v_r1] - p1 * inv) * b_inv;

            sr0[0] = fma(d0, k0, sr0[0]); sr0[1] = fma(d0, k1, sr0[1]);
            sr0[2] = fma(d0, k2, sr0[2]); sr0[3] = fma(d0, k3, sr0[3]);
            sr1[0] = fma(d1, k0, sr1[0]); sr1[1] = fma(d1, k1, sr1[1]);
            sr1[2] = fma(d1, k2, sr1[2]); sr1[3] = fma(d1, k3, sr1[3]);
        }

        device const float4* qp = (device const float4*)(ct + q_off_ct + (uint64_t)h * 64ul);
        const float4 q0 = qp[k4_off + 0u], q1 = qp[k4_off + 1u];
        const float4 q2 = qp[k4_off + 2u], q3 = qp[k4_off + 3u];
        float qss = (dot(q0, q0) + dot(q1, q1)) + (dot(q2, q2) + dot(q3, q3));
        qss += simd_shuffle_xor(qss, 1u); qss += simd_shuffle_xor(qss, 2u);
        const float qinv = metal::rsqrt(qss + args.l2norm_eps) * args.qk_scale;

        float o0 = (dot(sr0[0], q0) + dot(sr0[1], q1)) + (dot(sr0[2], q2) + dot(sr0[3], q3));
        float o1 = (dot(sr1[0], q0) + dot(sr1[1], q1)) + (dot(sr1[2], q2) + dot(sr1[3], q3));
        o0 += simd_shuffle_xor(o0, 1u); o0 += simd_shuffle_xor(o0, 2u);
        o1 += simd_shuffle_xor(o1, 1u); o1 += simd_shuffle_xor(o1, 2u);
        if (k_seg == 0u) {
            o_out[(uint64_t)row * Vdim + hv * 32u + v_r0] = o0 * qinv;
            o_out[(uint64_t)row * Vdim + hv * 32u + v_r1] = o1 * qinv;
        }
        if (args.state_is_bf16 != 0u) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                sr0[j] = d2_gdp_bf16_round_f4(sr0[j]);
                sr1[j] = d2_gdp_bf16_round_f4(sr1[j]);
            }
        }
        if (do_snap && t < args.snap_count) {
            const uint64_t sb = ((uint64_t)(args.snap_off + t) * args.gdp_n_slots + args.gdp_layer_slot) * layer_elems
                              + (uint64_t)hv * 32ul * 64ul + k_seg * 16u;
            d2_gdp_store_state4(ssm_snap, sb + (uint64_t)v_r0 * 64ul, sr0, args.state_is_bf16);
            d2_gdp_store_state4(ssm_snap, sb + (uint64_t)v_r1 * 64ul, sr1, args.state_is_bf16);
        }
    }
    if (args.update_state != 0u) {
        d2_gdp_store_state4(ssm_pool, off0, sr0, args.state_is_bf16);
        d2_gdp_store_state4(ssm_pool, off1, sr1, args.state_is_bf16);
    }
}

// Maximum-occupancy 1-row/quad batched GDP recurrence (1 SG/TG, 0 B TG, 0 barriers, ~28 regs!)
// Grid: (num_v_heads * 4 = 384, n_seqs, 1), TG: (32, 1, 1).
kernel void d2_gdp_recurrent_batched_1r(
    device const float*    conv_out    [[buffer(0)]],
    device const float*    b_in        [[buffer(1)]],
    device const float*    a_in        [[buffer(2)]],
    device const float*    A_log       [[buffer(3)]],
    device const float*    dt_bias     [[buffer(4)]],
    device void*           ssm_pool    [[buffer(5)]],
    device float*          o_out       [[buffer(6)]],
    device const uint32_t* slot_ids    [[buffer(7)]],
    device const uint32_t* active_mask [[buffer(8)]],
    constant D2GdpBatchArgs& args      [[buffer(9)]],
    device void*           ssm_snap    [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint hv = tgid.x >> 2;
    const uint sg_part = tgid.x & 3u;
    const uint b = tgid.y;
    if (hv >= args.num_v_heads || b >= args.n_seqs) return;
    if (active_mask[b] == 0u) return;

    const uint g_per_k = args.num_v_heads / args.num_k_heads;
    const uint h = hv / g_per_k;
    const uint v_row = sg_part * 8u + (lane >> 2);
    const uint k_seg = lane & 3u;
    const float neg_exp_a = -precise::exp(A_log[hv]);
    const float bias_hv = dt_bias[hv];

    const uint64_t layer_elems = (uint64_t)args.num_v_heads * 32ul * 64ul;
    const uint64_t state_off = ((uint64_t)slot_ids[b] * args.gdp_n_slots + args.gdp_layer_slot) * layer_elems
                             + ((uint64_t)hv * 32ul + v_row) * 64ul + k_seg * 16u;
    float4 sr[4];
    d2_gdp_load_state4(ssm_pool, state_off, sr, args.state_is_bf16);

    const uint Vdim = args.num_v_heads * 32u;
    const uint Kdim = args.num_k_heads * 64u;
    const uint Bdim = args.num_householder * args.num_v_heads;
    const uint k_off_ct = args.num_householder * Vdim;
    const uint q_off_ct = k_off_ct + args.num_householder * Kdim;
    const uint T = args.seq_tok_len;
    const uint t0 = b * T;
    const bool do_snap = (args.snap_count != 0u && b == 0u);

    for (uint t = 0u; t < T; ++t) {
        const uint row = t0 + t;
        device const float* ct = conv_out + (uint64_t)row * args.conv_dim;
        device const float* bt = b_in     + (uint64_t)row * Bdim;
        device const float* at = a_in     + (uint64_t)row * args.num_v_heads;

        // Overlap decay + s=0..2 key/beta/v loads & rsqrt with ssm_pool DRAM load latency on t==0;
        // keep q0..q3 loads AFTER s=0..2 to keep peak live registers low (~36 vs ~52)!
        const uint k4_off = k_seg * 4u;
        const float sp_a  = d2_gdp_softplus_exact(at[hv] + bias_hv, args.softplus_thresh);
        const float decay = precise::exp(neg_exp_a * sp_a);

        if (args.num_householder == 3u) {
            // Prefetch s=0 k/ss/inv/beta/v BEFORE touching sr[0..3]!
            device const float4* kp0 = (device const float4*)(ct + k_off_ct + (uint64_t)h * 64ul);
            const float4 ka0 = kp0[k4_off + 0u], ka1 = kp0[k4_off + 1u];
            const float4 ka2 = kp0[k4_off + 2u], ka3 = kp0[k4_off + 3u];
            float ssa = (dot(ka0, ka0) + dot(ka1, ka1)) + (dot(ka2, ka2) + dot(ka3, ka3));
            ssa += simd_shuffle_xor(ssa, 1u);
            ssa += simd_shuffle_xor(ssa, 2u);
            const float inva = metal::rsqrt(ssa + args.l2norm_eps);
            const float betaa = d2_sigmoid(bt[hv]);
            const float va = ct[(uint64_t)hv * 32ul + v_row];

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sr[j] *= decay;
            {
                float p_dot = (dot(sr[0], ka0) + dot(sr[1], ka1)) + (dot(sr[2], ka2) + dot(sr[3], ka3));
                p_dot += simd_shuffle_xor(p_dot, 1u);
                p_dot += simd_shuffle_xor(p_dot, 2u);
                const float delta = (va - p_dot * inva) * betaa * inva;
                sr[0] = fma(delta, ka0, sr[0]);
                sr[1] = fma(delta, ka1, sr[1]);
                sr[2] = fma(delta, ka2, sr[2]);
                sr[3] = fma(delta, ka3, sr[3]);
            }
            #pragma unroll
            for (uint s = 1u; s < 3u; ++s) {
                device const float4* kp = (device const float4*)(ct + k_off_ct + (uint64_t)s * Kdim + (uint64_t)h * 64ul);
                const float4 k0 = kp[k4_off + 0u], k1 = kp[k4_off + 1u];
                const float4 k2 = kp[k4_off + 2u], k3 = kp[k4_off + 3u];
                float ss = (dot(k0, k0) + dot(k1, k1)) + (dot(k2, k2) + dot(k3, k3));
                ss += simd_shuffle_xor(ss, 1u);
                ss += simd_shuffle_xor(ss, 2u);
                const float inv = metal::rsqrt(ss + args.l2norm_eps);
                const float beta_s = d2_sigmoid(bt[s * args.num_v_heads + hv]);
                const float v_val  = ct[(uint64_t)s * Vdim + (uint64_t)hv * 32ul + v_row];
                float p_dot = (dot(sr[0], k0) + dot(sr[1], k1)) + (dot(sr[2], k2) + dot(sr[3], k3));
                p_dot += simd_shuffle_xor(p_dot, 1u);
                p_dot += simd_shuffle_xor(p_dot, 2u);
                const float delta = (v_val - p_dot * inv) * beta_s * inv;
                sr[0] = fma(delta, k0, sr[0]);
                sr[1] = fma(delta, k1, sr[1]);
                sr[2] = fma(delta, k2, sr[2]);
                sr[3] = fma(delta, k3, sr[3]);
            }
            device const float4* qp = (device const float4*)(ct + q_off_ct + (uint64_t)h * 64ul);
            const float4 q0 = qp[k4_off + 0u], q1 = qp[k4_off + 1u];
            const float4 q2 = qp[k4_off + 2u], q3 = qp[k4_off + 3u];
            float qss = (dot(q0, q0) + dot(q1, q1)) + (dot(q2, q2) + dot(q3, q3));
            qss += simd_shuffle_xor(qss, 1u);
            qss += simd_shuffle_xor(qss, 2u);
            const float qinv = metal::rsqrt(qss + args.l2norm_eps) * args.qk_scale;
            float q_dot = (dot(sr[0], q0) + dot(sr[1], q1)) + (dot(sr[2], q2) + dot(sr[3], q3));
            q_dot += simd_shuffle_xor(q_dot, 1u);
            q_dot += simd_shuffle_xor(q_dot, 2u);
            if (args.state_is_bf16 != 0u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) sr[j] = d2_gdp_bf16_round_f4(sr[j]);
            }
            if (k_seg == 0u) o_out[(uint64_t)row * Vdim + hv * 32u + v_row] = q_dot * qinv;
        } else {
            const float out_val = d2_gdp_quad_step(
                sr, ct + k_off_ct, ct, ct + q_off_ct, bt,
                at[hv] + bias_hv, neg_exp_a,
                hv, h, v_row, k_seg, Vdim, Kdim, args.num_v_heads, args.num_householder,
                args.l2norm_eps, args.qk_scale, args.softplus_thresh, args.state_is_bf16);
            if (k_seg == 0u) o_out[(uint64_t)row * Vdim + hv * 32u + v_row] = out_val;
        }

        if (do_snap && t < args.snap_count) {
            const uint64_t soff = ((uint64_t)(args.snap_off + t) * args.gdp_n_slots + args.gdp_layer_slot) * layer_elems
                                + ((uint64_t)hv * 32ul + v_row) * 64ul + k_seg * 16u;
            d2_gdp_store_state4(ssm_snap, soff, sr, args.state_is_bf16);
        }
    }
    if (args.update_state != 0u) {
        d2_gdp_store_state4(ssm_pool, state_off, sr, args.state_is_bf16);
    }
}
// Grid: (num_v_heads=96, n_seqs, 1), TG: (128, 1, 1) — zero TG memory, zero barriers!
kernel void d2_gdp_recurrent_ragged(
    device const float*    conv_out    [[buffer(0)]],
    device const float*    b_in        [[buffer(1)]],
    device const float*    a_in        [[buffer(2)]],
    device const float*    A_log       [[buffer(3)]],
    device const float*    dt_bias     [[buffer(4)]],
    device void*           ssm_pool    [[buffer(5)]],
    device float*          o_out       [[buffer(6)]],
    device const uint32_t* slot_ids    [[buffer(7)]],
    device const uint32_t* tok_active  [[buffer(8)]],  // [total_tokens]
    constant D2GdpBatchArgs& args      [[buffer(9)]],
    device const uint32_t* seq_offsets [[buffer(10)]], // [n_seqs + 1]
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sgitg [[simdgroup_index_in_threadgroup]],
    uint  tiisg [[thread_index_in_simdgroup]])
{
    (void)sgitg; (void)tiisg;
    const uint hv = tgid.x;
    const uint b  = tgid.y;
    if (hv >= args.num_v_heads || b >= args.n_seqs) return;

    const uint beg = seq_offsets[b];
    const uint end = seq_offsets[b + 1u];
    if (beg >= end) return;

    const uint g_per_k = args.num_v_heads / args.num_k_heads;
    const uint h = hv / g_per_k;
    const uint v_row = tid >> 2;
    const uint k_seg = tid & 3u;
    const float neg_exp_a = -precise::exp(A_log[hv]);
    const float bias_hv   = dt_bias[hv];

    const uint64_t layer_elems = (uint64_t)args.num_v_heads * 32ul * 64ul;
    const uint64_t state_off = ((uint64_t)slot_ids[b] * args.gdp_n_slots + args.gdp_layer_slot) * layer_elems
                             + ((uint64_t)hv * 32ul + v_row) * 64ul + k_seg * 16u;
    float4 sr[4];
    d2_gdp_load_state4(ssm_pool, state_off, sr, args.state_is_bf16);

    const uint Vdim = args.num_v_heads * 32u;
    const uint Kdim = args.num_k_heads * 64u;
    const uint Bdim = args.num_householder * args.num_v_heads;
    const uint k_off_ct = args.num_householder * Vdim;
    const uint q_off_ct = k_off_ct + args.num_householder * Kdim;

    for (uint row = beg; row < end; ++row) {
        if (tok_active[row] == 0u) continue;
        device const float* ct = conv_out + (uint64_t)row * args.conv_dim;
        device const float* bt = b_in     + (uint64_t)row * Bdim;
        device const float* at = a_in     + (uint64_t)row * args.num_v_heads;

        const float out_val = d2_gdp_quad_step(
            sr, ct + k_off_ct, ct, ct + q_off_ct, bt,
            at[hv] + bias_hv, neg_exp_a,
            hv, h, v_row, k_seg, Vdim, Kdim, args.num_v_heads, args.num_householder,
            args.l2norm_eps, args.qk_scale, args.softplus_thresh, args.state_is_bf16);
        if (k_seg == 0u) o_out[(uint64_t)row * Vdim + hv * 32u + v_row] = out_val;
    }

    if (args.update_state != 0u) {
        d2_gdp_store_state4(ssm_pool, state_off, sr, args.state_is_bf16);
    }
}

// ---------------------------------------------------------------------------
// Chunked Parallel Gated DeltaProduct (M=3) Prefill — Exact WY / UT Solve!
//   B_T = 16 tokens/chunk, L = 48 sub-steps/chunk (zero-padded to 64 for NAX).
//   T_SLAB_MAX = 128 tokens (8 chunks/slab) -> s_gdp_wy = 14,204,928 B (13.55 MiB,
//   fits 100% inside M5 Pro 32 MiB SLC at 5.28 TB/s!).
//   Layout of wy_buf (float*):
//     U_buf: offset 0,          [num_v_heads=96, 8, 48, 32] =  4,718,592 B
//     W_buf: offset 4,718,592,  [num_v_heads=96, 8, 48, 64] =  9,437,184 B
//     G_buf: offset 14,155,776, [num_v_heads=96, 8, 16]     =     49,152 B
//   Note: exact FP32 A, (I+A)^-1, U, W, and carried S[32,64]; zero overflow
//   because every exp() exponent is <= 0.
// ---------------------------------------------------------------------------
struct D2GdpWyArgs {
    uint32_t seq_tok_len;    // total T in conv_out/b_in/a_in/o_out
    uint32_t tok_off;        // slab start token offset (0, 128, 256, ...)
    uint32_t slab_toks;      // tokens in this slab (1..128)
    uint32_t conv_dim;       // 11264
    uint32_t v_dim;          // 9216
    uint32_t k_dim;          // 1536
    uint32_t gdp_layer_slot; // [0..gdp_n_slots-1]
    uint32_t gdp_n_slots;    // total GDP layer slots per seq
    uint32_t slot_id;        // sequence slot id
    uint32_t update_state;   // must be 1 on every slab (carries S[32,64] across slabs via ssm_pool)
    uint32_t num_v_heads;    // 96
    uint32_t num_k_heads;    // 8
    uint32_t num_householder;// 3
    uint32_t state_is_bf16;  // 0 = FP32 (WY path requires 0 or final cast)
    float    l2norm_eps;     // 1e-6f
    float    qk_scale;       // 0.125f
    float    softplus_thresh;// 20.0f
    uint32_t _pad0;
};

constant uint D2_WY_SLAB_CHUNKS = 8u;
constant uint D2_WY_BT = 16u;
constant uint D2_WY_L  = 48u;
constant uint D2_WY_U_OFF_F = 0u;
constant uint D2_WY_W_OFF_F = 96u * 8u * 48u * 32u;                          // 1,179,648 floats
constant uint D2_WY_G_OFF_F = D2_WY_W_OFF_F + 96u * 8u * 48u * 64u;          // 3,538,944 floats

// Stage 1: 100% parallel across (hv, chunk_c) — 96 * 8 = 768 TGs/slab!
// Grid: (96, ceil(slab_toks / 16), 1), TG: (128, 1, 1).
// Static TG: 28,288 B (27.6 KiB <= 32 KiB non-NAX limit) — ZERO private-array stack spills!
// (Previous float y[48] indexed by runtime i/j spilled 192 B/thread to DRAM -> 218 ms!)
kernel void d2_gdp_wy_prep_f32(
    device const float*   conv_out [[buffer(0)]],
    device const float*   b_in     [[buffer(1)]],
    device const float*   a_in     [[buffer(2)]],
    device const float*   A_log    [[buffer(3)]],
    device const float*   dt_bias  [[buffer(4)]],
    device float*         wy_buf   [[buffer(5)]],
    constant D2GdpWyArgs& args     [[buffer(6)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sgitg [[simdgroup_index_in_threadgroup]],
    uint  tiisg [[thread_index_in_simdgroup]])
{
    const uint hv = tgid.x;
    const uint c  = tgid.y;
    if (hv >= args.num_v_heads || c >= D2_WY_SLAB_CHUNKS) return;
    if (c * D2_WY_BT >= args.slab_toks) return;

    const uint g_per_k = args.num_v_heads / args.num_k_heads;
    const uint h = hv / g_per_k;
    const uint tc = min(D2_WY_BT, args.slab_toks - c * D2_WY_BT);
    const uint L_eff = tc * 3u;
    const uint c_tok0 = args.tok_off + c * D2_WY_BT;
    const uint Vdim = args.num_v_heads * 32u;
    const uint Kdim = args.num_k_heads * 64u;
    const uint Bdim = args.num_householder * args.num_v_heads;
    const uint k_off_ct = args.num_householder * Vdim;

    // sy[48, 96]: cols 0..31 = U (V), cols 32..95 = W (K_hat -> W). Stride 96 is 16B-aligned!
    alignas(16) threadgroup float sy[48 * 96];   // 18,432 B (zero bank conflicts for cols 0..95!)
    alignas(16) threadgroup float sa[48 * 48];   //  9,216 B (strictly lower-tri A)
    threadgroup float sg_t[16];                  //     64 B (cumulative log-decay G_t <= 0)
    threadgroup float sb_p[48];                  //    192 B (beta_p)
    threadgroup float s_kns[2 * 48];             //    384 B (partial ||k||^2 from sg 1 & 2)

    // 1. Cumulative log-decay G_t (exact FP32 prefix sum of 16 tokens) + beta_p
    if (tid == 0u) {
        const float neg_exp_a = -precise::exp(A_log[hv]);
        const float bias_hv   = dt_bias[hv];
        float acc_g = 0.0f;
        for (uint t = 0u; t < 16u; ++t) {
            if (t < tc) {
                const float raw_a = a_in[(uint64_t)(c_tok0 + t) * args.num_v_heads + hv] + bias_hv;
                acc_g += neg_exp_a * d2_gdp_softplus_exact(raw_a, args.softplus_thresh);
            }
            sg_t[t] = acc_g;
        }
    }
    if (tid < 48u) {
        const uint t = tid / 3u;
        const uint s = tid - t * 3u;
        sb_p[tid] = (t < tc) ? d2_sigmoid(b_in[(uint64_t)(c_tok0 + t) * Bdim + s * args.num_v_heads + hv]) : 0.0f;
    }

    // 2. Load V -> sy[:, 0:32] and K -> sy[:, 32:96] + compute partial ||k_i||^2
    if (tid < 32u) {
        for (uint i = 0u; i < L_eff; ++i) {
            const uint t = i / 3u, s = i - t * 3u;
            sy[i * 96u + tid] = conv_out[(uint64_t)(c_tok0 + t) * args.conv_dim + s * Vdim + hv * 32u + tid];
        }
    } else if (tid < 96u) {
        const uint kcol = tid - 32u;
        for (uint i = 0u; i < L_eff; ++i) {
            const uint t = i / 3u, s = i - t * 3u;
            const float kv = conv_out[(uint64_t)(c_tok0 + t) * args.conv_dim + k_off_ct + s * Kdim + h * 64u + kcol];
            sy[i * 96u + tid] = kv;
            const float ps = simd_sum(kv * kv);
            if (tiisg == 0u) s_kns[(sgitg - 1u) * 48u + i] = ps;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Exact L2 normalize K_hat in TG sy[:, 32:96]
    if (tid >= 32u && tid < 96u) {
        for (uint i = 0u; i < L_eff; ++i) {
            sy[i * 96u + tid] *= metal::rsqrt(s_kns[i] + s_kns[48u + i] + args.l2norm_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Single-pass vectorized float4 A[i,j] = beta_i * exp(G_i - G_j) * dot(k_hat_i, k_hat_j) (i > j)
    for (uint i = 1u; i < L_eff; ++i) {
        const float row_sc = sb_p[i];
        const float gi = sg_t[i / 3u];
        threadgroup const float4* ki4 = (threadgroup const float4*)(sy + i * 96u + 32u);
        for (uint j = tid; j < i; j += 128u) {
            threadgroup const float4* kj4 = (threadgroup const float4*)(sy + j * 96u + 32u);
            float d = 0.0f;
            #pragma unroll
            for (uint k4 = 0u; k4 < 16u; ++k4) d += dot(ki4[k4], kj4[k4]);
            sa[i * 48u + j] = d * row_sc * precise::exp(gi - sg_t[j / 3u]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Build RHS in-place (U: beta * V; W: beta * exp(G) * K_hat) in TG sy
    if (tid < 32u) {
        for (uint i = 0u; i < L_eff; ++i) sy[i * 96u + tid] *= sb_p[i];
    } else if (tid < 96u) {
        for (uint i = 0u; i < L_eff; ++i) sy[i * 96u + tid] *= sb_p[i] * precise::exp(sg_t[i / 3u]);
    }

    // 6. Forward-solve (I + A) Y = RHS entirely in TG SRAM (zero stack spill, zero barriers!)
    if (tid < 96u) {
        for (uint i = 1u; i < L_eff; ++i) {
            float acc = sy[i * 96u + tid];
            const uint arow = i * 48u;
            for (uint j = 0u; j < i; ++j) acc = fma(-sa[arow + j], sy[j * 96u + tid], acc);
            sy[i * 96u + tid] = acc;
        }
    }

    // 7. Store exact FP32 U, W, G into SLC-resident wy_buf
    const uint hc = hv * D2_WY_SLAB_CHUNKS + c;
    if (tid < 32u) {
        device float* udst = wy_buf + D2_WY_U_OFF_F + (uint64_t)hc * (48ul * 32ul);
        for (uint i = 0u; i < 48u; ++i) udst[i * 32u + tid] = (i < L_eff) ? sy[i * 96u + tid] : 0.0f;
    } else if (tid < 96u) {
        const uint kcol = tid - 32u;
        device float* wdst = wy_buf + D2_WY_W_OFF_F + (uint64_t)hc * (48ul * 64ul);
        for (uint i = 0u; i < 48u; ++i) wdst[i * 64u + kcol] = (i < L_eff) ? sy[i * 96u + tid] : 0.0f;
    }
    if (tid < 16u) {
        wy_buf[D2_WY_G_OFF_F + (uint64_t)hc * 16ul + tid] = sg_t[tid];
    }
}

#if D2_HAS_NAX
using namespace mpp::tensor_ops;

// Stage 2: Chunk-level NAX matmul2d scan (96 TGs, <= 8 chunks/slab, exact 16 KiB TG!)
// All matmul2d tiles are power-of-2 (64/32/16). S[32,64] stays 100% EXACT FP32 across chunks!
// Grid: (96, 1, 1), TG: (128, 1, 1).
kernel void d2_gdp_wy_scan_nax(
    device const float*   conv_out [[buffer(0)]],
    device const float*   wy_buf   [[buffer(1)]],
    device float*         ssm_pool [[buffer(2)]],
    device float*         o_out    [[buffer(3)]],
    constant D2GdpWyArgs& args     [[buffer(4)]],
    uint hv  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (hv >= args.num_v_heads) return;
    const uint g_per_k = args.num_v_heads / args.num_k_heads;
    const uint h = hv / g_per_k;
    const uint v_row = tid >> 2;
    const uint k_seg = tid & 3u;
    const uint Vdim = args.num_v_heads * 32u;
    const uint Kdim = args.num_k_heads * 64u;
    const uint k_off_ct = args.num_householder * Vdim;
    const uint q_off_ct = k_off_ct + args.num_householder * Kdim;

    const uint64_t layer_elems = (uint64_t)args.num_v_heads * 32ul * 64ul;
    const uint64_t state_off = ((uint64_t)args.slot_id * args.gdp_n_slots + args.gdp_layer_slot) * layer_elems
                             + ((uint64_t)hv * 32ul + v_row) * 64ul + k_seg * 16u;
    float4 sr[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) sr[j] = ((device const float4*)(ssm_pool + state_off))[j];

    alignas(16) threadgroup half s_ut[64 * 32]; // 4,096 B
    alignas(16) threadgroup half s_k[64 * 64];  // 8,192 B (also reused as float[32*64] for dS!)
    alignas(16) threadgroup half s_s[32 * 64];  // 4,096 B -> 16,384 B EXACT

    auto t_w64  = tensor(s_k,  dextents<int32_t, 2>(64, 64));
    auto t_s32  = tensor(s_s,  dextents<int32_t, 2>(64, 32));
    auto t_ut   = tensor(s_ut, dextents<int32_t, 2>(32, 64));
    auto t_q16  = tensor(s_k,  dextents<int32_t, 2>(64, 16));
    auto t_qh16 = tensor(s_s,  dextents<int32_t, 2>(64, 16));
    auto t_p16  = tensor(s_s,  dextents<int32_t, 2>(64, 16));
    auto t_ds_f = tensor((threadgroup float*)s_k, dextents<int32_t, 2>(64, 32));

    matmul2d<matmul2d_descriptor(64, 32, 64, false, true,  false, matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> mm_ws;
    matmul2d<matmul2d_descriptor(16, 32, 64, false, true,  false, matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> mm_qs;
    matmul2d<matmul2d_descriptor(16, 64, 64, false, true,  false, matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> mm_qk;
    matmul2d<matmul2d_descriptor(16, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm_pu;
    matmul2d<matmul2d_descriptor(32, 64, 64, true,  false, false, matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> mm_uk;

    auto c_ws = mm_ws.template get_destination_cooperative_tensor<decltype(t_w64), decltype(t_s32), float>();
    auto c_o  = mm_qs.template get_destination_cooperative_tensor<decltype(t_q16), decltype(t_s32), float>();
    auto c_p  = mm_qk.template get_destination_cooperative_tensor<decltype(t_qh16), decltype(t_w64), float>();
    auto c_ds = mm_uk.template get_destination_cooperative_tensor<decltype(t_ut), decltype(t_w64), float>();

    const uint n_chunks = (args.slab_toks + D2_WY_BT - 1u) / D2_WY_BT;
    const uint lr8 = tid >> 3;          // 0..15 (8 lanes per 64-elem row)
    const uint lc8 = (tid & 7u) * 8u;   // 0,8,..,56

    for (uint c = 0u; c < n_chunks; ++c) {
        const uint tc = min(D2_WY_BT, args.slab_toks - c * D2_WY_BT);
        const uint L_eff = tc * 3u;
        const uint c_tok0 = args.tok_off + c * D2_WY_BT;
        const uint hc = hv * D2_WY_SLAB_CHUNKS + c;
        device const float* u_src = wy_buf + D2_WY_U_OFF_F + (uint64_t)hc * (48ul * 32ul);
        device const float* w_src = wy_buf + D2_WY_W_OFF_F + (uint64_t)hc * (48ul * 64ul);
        device const float* g_src = wy_buf + D2_WY_G_OFF_F + (uint64_t)hc * 16ul;

        // 1. Stage half(S_fp32) -> s_s and half(W_pad) -> s_k
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            ((threadgroup half4*)(s_s + v_row * 64u + k_seg * 16u))[j] = half4(sr[j]);
        }
        for (uint idx = tid; idx < 64u * 16u; idx += 128u) {
            const uint r = idx >> 4, k4 = (idx & 15u) * 4u;
            ((threadgroup half4*)s_k)[idx] = (r < L_eff) ? half4(((device const float4*)(w_src + r * 64u + k4))[0]) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. U_tilde = U - W @ S^T -> s_ut (4 KiB)
        mm_ws.run(t_w64, t_s32, c_ws);
        #pragma unroll
        for (uint16_t i = 0; i < c_ws.get_capacity(); ++i) {
            if (c_ws.is_valid_element(i)) {
                const auto coord = c_ws.get_multidimensional_index(i);
                const uint col = (uint)coord[0], r = (uint)coord[1];
                s_ut[r * 32u + col] = (r < L_eff) ? (half)(u_src[r * 32u + col] - c_ws[i]) : 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Load Q_hat (exact FP32 L2 norm * qk_scale) -> write Q_exp to s_k[0..1023]
        float4 q0 = float4(0.0f), q1 = float4(0.0f);
        if (lr8 < tc) {
            device const float* qp = conv_out + (uint64_t)(c_tok0 + lr8) * args.conv_dim + q_off_ct + h * 64u + lc8;
            q0 = ((device const float4*)qp)[0];
            q1 = ((device const float4*)qp)[1];
            float ss = dot(q0, q0) + dot(q1, q1);
            ss += simd_shuffle_xor(ss, 1u);
            ss += simd_shuffle_xor(ss, 2u);
            ss += simd_shuffle_xor(ss, 4u);
            const float inv = metal::rsqrt(ss + args.l2norm_eps) * args.qk_scale;
            q0 *= inv; q1 *= inv;
        }
        const float eg_t = (lr8 < tc) ? precise::exp(g_src[lr8]) : 0.0f;
        ((threadgroup half4*)(s_k + lr8 * 64u + lc8))[0] = half4(q0 * eg_t);
        ((threadgroup half4*)(s_k + lr8 * 64u + lc8))[1] = half4(q1 * eg_t);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. O_c = Q_exp @ S^T (FP32 regs c_o)
        mm_qs.run(t_q16, t_s32, c_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Done with S in s_s! Write un-decayed Q_hat -> s_s[0..1023] and K_hat -> s_k[0..4095]
        ((threadgroup half4*)(s_s + lr8 * 64u + lc8))[0] = half4(q0);
        ((threadgroup half4*)(s_s + lr8 * 64u + lc8))[1] = half4(q1);
        #pragma unroll
        for (uint p = 0u; p < 3u; ++p) {
            const uint r = p * 16u + lr8;
            half4 kh0 = half4(0.0h), kh1 = half4(0.0h);
            if (r < L_eff) {
                const uint t = r / 3u, s = r - t * 3u;
                device const float* kp = conv_out + (uint64_t)(c_tok0 + t) * args.conv_dim + k_off_ct + s * Kdim + h * 64u + lc8;
                const float4 k0 = ((device const float4*)kp)[0];
                const float4 k1 = ((device const float4*)kp)[1];
                float ss = dot(k0, k0) + dot(k1, k1);
                ss += simd_shuffle_xor(ss, 1u);
                ss += simd_shuffle_xor(ss, 2u);
                ss += simd_shuffle_xor(ss, 4u);
                const float inv = metal::rsqrt(ss + args.l2norm_eps);
                kh0 = half4(k0 * inv); kh1 = half4(k1 * inv);
            }
            ((threadgroup half4*)(s_k + r * 64u + lc8))[0] = kh0;
            ((threadgroup half4*)(s_k + r * 64u + lc8))[1] = kh1;
        }
        // Zero rows 48..63 of s_k
        ((threadgroup half4*)(s_k + (48u + lr8) * 64u + lc8))[0] = half4(0.0h);
        ((threadgroup half4*)(s_k + (48u + lr8) * 64u + lc8))[1] = half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. P_qk = causal(Q_hat @ K_hat^T * exp(G_t - G_{j/3})) -> s_s[0..1023]
        mm_qk.run(t_qh16, t_w64, c_p);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < c_p.get_capacity(); ++i) {
            if (c_p.is_valid_element(i)) {
                const auto coord = c_p.get_multidimensional_index(i);
                const uint j = (uint)coord[0], t = (uint)coord[1];
                half pv = 0.0h;
                if (t < tc && j <= t * 3u + 2u) {
                    pv = (half)(c_p[i] * precise::exp(g_src[t] - g_src[j / 3u]));
                }
                s_s[t * 64u + j] = pv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 7. O_c += P_qk @ U_tilde (reads s_s, s_ut -> accumulates into FP32 c_o)
        mm_pu.run(t_p16, t_ut, c_o);

        // 8. Rescale K_hat rows in s_k by exp(G_end - G_{r/3}) -> K_exp
        const float g_end = g_src[tc - 1u];
        #pragma unroll
        for (uint p = 0u; p < 3u; ++p) {
            const uint r = p * 16u + lr8;
            if (r < L_eff) {
                const half sc = (half)precise::exp(g_end - g_src[r / 3u]);
                ((threadgroup half4*)(s_k + r * 64u + lc8))[0] *= sc;
                ((threadgroup half4*)(s_k + r * 64u + lc8))[1] *= sc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 9. dS = U_tilde^T @ K_exp -> c_ds, then store FP32 dS into s_k (8 KiB exact!)
        mm_uk.run(t_ut, t_w64, c_ds);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c_ds.store(t_ds_f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 10. Exact FP32 state recurrence update: S = exp(G_end) * S + dS
        const float ge = precise::exp(g_end);
        threadgroup const float4* tds4 = (threadgroup const float4*)((threadgroup float*)s_k + v_row * 64u + k_seg * 16u);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) sr[j] = fma(sr[j], ge, tds4[j]);

        // 11. Emit chunk outputs O_c -> o_out
        #pragma unroll
        for (uint16_t i = 0; i < c_o.get_capacity(); ++i) {
            if (c_o.is_valid_element(i)) {
                const auto coord = c_o.get_multidimensional_index(i);
                const uint col = (uint)coord[0], t = (uint)coord[1];
                if (t < tc) o_out[(uint64_t)(c_tok0 + t) * Vdim + hv * 32u + col] = c_o[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (args.update_state != 0u) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) ((device float4*)(ssm_pool + state_off))[j] = sr[j];
    }
}
#endif // D2_HAS_NAX
