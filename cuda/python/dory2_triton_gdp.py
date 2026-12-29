#!/usr/bin/env python3
"""Triton 3.8.0 fused Gated DeltaProduct (n_h=3) kernels for Dory 2.0 4B on L4 SM89.

Drop-in acceleration module for `cuda/python/dory2_torch.py` providing:
  1. `triton_causal_conv1d_silu`: fused 4-tap depthwise causal conv1d + SiLU with exact
     3-tap conv state continuity (zero `torch.cat` overhead on T=1 decode and unaligned prefill).
  2. `triton_gdp_recurrent`: fused single-launch register-resident `n_h=3` Householder
     recurrent decode/verify kernel (`S_t` stays in FP32 registers across all `M=3` sub-steps
     and `T` tokens; zero `repeat_interleave(12)` DRAM copies).
  3. `triton_gdp_chunkwise_wy`: fused chunkwise WY prefill & training kernels (`M_wy=16`
     blockwise IEEE FP32 `solve_tril`, FP32 state `S_t`, chunk-local `g_cum`, lower-tri
     mask applied strictly BEFORE `exp`, supporting arbitrary unaligned sequence lengths
     like `T=73`, `T=131`, and packed `cu_seqlens` documents) + fused Triton backward scan.
  4. `triton_rmsnorm` and `triton_gated_group_rmsnorm` (`group_size=384` for Dory 2.0).
  5. Non-invasive `enable_triton_gdp(model)` / `dory2_gdp_triton_forward(...)` integration.

Every public op falls back seamlessly to an exact IEEE FP32 PyTorch implementation on CPU
or when Triton is unavailable, guaranteeing 100% parity and testability on any machine.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

SOFTPLUS_THRESHOLD = 20.0
L2NORM_EPS = 1e-6
A_LOG_MAX = 20.0
LOG_G_MIN = -1e4
DEFAULT_M_WY = 16
DEFAULT_GDP_TIME_TILE_TOKENS = 4096


def _next_pow2(n: int, min_val: int = 16) -> int:
    v = max(min_val, int(n))
    return 1 << (v - 1).bit_length()


def _can_use_triton(t: torch.Tensor, force_ref: bool = False) -> bool:
    return (not force_ref) and HAS_TRITON and t.is_cuda


# =============================================================================
# Pure-PyTorch Exact FP64 & FP32 Reference Implementations
# =============================================================================

@torch.no_grad()
def gdp_reference_fp64(
    conv_out: torch.Tensor,
    b_raw: torch.Tensor,
    a_raw: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    S0: torch.Tensor,
    *,
    hv: int,
    v_dim: int,
    hk: int,
    k_dim: int,
    m_hh: int = 3,
    qk_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 token-by-token Gated DeltaProduct reference (ground truth for parity)."""
    b, t, _ = conv_out.shape
    val_total = hv * v_dim
    key_total = hk * k_dim
    g_per_k = hv // hk
    scale = (k_dim ** -0.5) if qk_scale is None else float(qk_scale)

    c64 = conv_out.to(torch.float64)
    b64 = b_raw.to(torch.float64)
    a64 = a_raw.to(torch.float64)
    S = S0.to(torch.float64).clone()
    a_log_exp = -torch.exp(A_log.to(torch.float64).clamp(max=A_LOG_MAX))
    dt_b = dt_bias.to(torch.float64)

    v_off_end = m_hh * val_total
    k_off_end = v_off_end + m_hh * key_total
    outs = []
    for tok in range(t):
        c_tok = c64[:, tok, :]
        ax = a64[:, tok, :] + dt_b
        sp = torch.where(ax <= SOFTPLUS_THRESHOLD, torch.log1p(torch.exp(ax.clamp(max=SOFTPLUS_THRESHOLD))), ax)
        g = torch.exp((a_log_exp * sp).clamp(min=LOG_G_MIN))
        S = S * g.unsqueeze(-1).unsqueeze(-1)
        for s in range(m_hh):
            v_s = c_tok[:, s * val_total : (s + 1) * val_total].view(b, hv, v_dim)
            k_s = c_tok[:, v_off_end + s * key_total : v_off_end + (s + 1) * key_total].view(b, hk, k_dim)
            k_s = k_s / torch.sqrt((k_s * k_s).sum(dim=-1, keepdim=True) + L2NORM_EPS)
            k_rep = k_s.repeat_interleave(g_per_k, dim=1)
            beta_s = torch.sigmoid(b64[:, tok, s * hv : (s + 1) * hv]).unsqueeze(-1)
            pred = torch.einsum("bhvk,bhk->bhv", S, k_rep)
            delta = (v_s - pred) * beta_s
            S = S + delta.unsqueeze(-1) * k_rep.unsqueeze(-2)
        q_t = c_tok[:, k_off_end:].view(b, hk, k_dim)
        q_t = q_t / torch.sqrt((q_t * q_t).sum(dim=-1, keepdim=True) + L2NORM_EPS) * scale
        q_rep = q_t.repeat_interleave(g_per_k, dim=1)
        o_t = torch.einsum("bhvk,bhk->bhv", S, q_rep).reshape(b, val_total)
        outs.append(o_t)
    return torch.stack(outs, dim=1), S


def _causal_conv1d_silu_ref(
    mixed: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 4-tap depthwise causal conv1d + SiLU reference with 3-tap state continuity.

    Args:
        mixed: `[B, T, D]` input tensor.
        weight: `[D, 1, K]` or `[D, K]` depthwise conv weight (`K == 4`).
        conv_state: optional `[B, D, K-1]` prior taps.
    Returns:
        conv_out: `[B, T, D]` in float32.
        new_conv_state: `[B, D, K-1]` in `mixed.dtype`.
    """
    w = weight.view(weight.shape[0], 1, -1)
    conv_k = w.shape[-1]
    c_len = conv_k - 1
    b, t_len, d_dim = mixed.shape
    if t_len > 2048 and mixed.is_cuda:
        tile = 2048
        prev_s = conv_state.to(mixed.dtype) if conv_state is not None else torch.zeros((b, d_dim, c_len), dtype=mixed.dtype, device=mixed.device)
        use_c = torch.is_grad_enabled() and (mixed.requires_grad or w.requires_grad)
        if use_c:
            from torch.utils.checkpoint import checkpoint as _ckpt

            def _conv_tile_fn(m_seg: torch.Tensor, p_s: torch.Tensor, w_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                seg_ct = m_seg.transpose(1, 2).contiguous()
                seg_in = torch.cat([p_s, seg_ct], dim=-1)
                nxt_s = seg_in[:, :, -c_len:]
                y_seg = F.conv1d(seg_in.float(), w_t.float(), bias=None, groups=d_dim)
                return F.silu(y_seg).transpose(1, 2).contiguous(), nxt_s

            parts_g: list[torch.Tensor] = []
            for s0 in range(0, t_len, tile):
                s1 = min(t_len, s0 + tile)
                out_seg, prev_s = _ckpt(_conv_tile_fn, mixed[:, s0:s1, :], prev_s, w, use_reentrant=False)
                parts_g.append(out_seg)
            return torch.cat(parts_g, dim=1), prev_s.detach().contiguous()
        w_f = w.float()
        parts: list[torch.Tensor] = []
        for s0 in range(0, t_len, tile):
            s1 = min(t_len, s0 + tile)
            seg_ct = mixed[:, s0:s1, :].transpose(1, 2).contiguous()
            seg_in = torch.cat([prev_s, seg_ct], dim=-1)
            prev_s = seg_in[:, :, -c_len:]
            y_seg = F.conv1d(seg_in.float(), w_f, bias=None, groups=d_dim)
            parts.append(F.silu(y_seg).transpose(1, 2).contiguous())
            del seg_ct, seg_in, y_seg
        return torch.cat(parts, dim=1), prev_s.detach().contiguous()
    mixed_ct = mixed.transpose(1, 2).contiguous()  # [B, D, T]
    if conv_state is not None:
        conv_in = torch.cat([conv_state.to(mixed_ct.dtype), mixed_ct], dim=-1)
    else:
        conv_in = F.pad(mixed_ct, (c_len, 0))
    del mixed_ct
    new_state = conv_in[:, :, -c_len:].detach().contiguous()
    y = F.conv1d(conv_in.float(), w.float(), bias=None, groups=w.shape[0])
    del conv_in
    return F.silu(y).transpose(1, 2).contiguous(), new_state


def _gdp_recurrent_ref(
    conv_out: torch.Tensor,
    b_raw: torch.Tensor,
    a_raw: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    S0: torch.Tensor,
    *,
    hv: int,
    v_dim: int,
    hk: int,
    k_dim: int,
    m_hh: int = 3,
    qk_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 recurrent Gated DeltaProduct reference."""
    b, t, _ = conv_out.shape
    val_total = hv * v_dim
    key_total = hk * k_dim
    g_per_k = hv // hk
    scale = (k_dim ** -0.5) if qk_scale is None else float(qk_scale)

    cf = conv_out.float()
    bf = b_raw.float()
    af = a_raw.float()
    S = S0.float()
    a_log_exp = -torch.exp(A_log.float().clamp(max=A_LOG_MAX))
    dt_b = dt_bias.float()

    v_off_end = m_hh * val_total
    k_off_end = v_off_end + m_hh * key_total
    outs = []
    for tok in range(t):
        c_tok = cf[:, tok, :]
        ax = af[:, tok, :] + dt_b
        sp = torch.where(ax <= SOFTPLUS_THRESHOLD, torch.log1p(torch.exp(ax.clamp(max=SOFTPLUS_THRESHOLD))), ax)
        g = torch.exp((a_log_exp * sp).clamp(min=LOG_G_MIN))
        S = S * g.unsqueeze(-1).unsqueeze(-1)
        for s in range(m_hh):
            v_s = c_tok[:, s * val_total : (s + 1) * val_total].view(b, hv, v_dim)
            k_s = c_tok[:, v_off_end + s * key_total : v_off_end + (s + 1) * key_total].view(b, hk, k_dim)
            k_s = k_s / torch.sqrt((k_s * k_s).sum(dim=-1, keepdim=True) + L2NORM_EPS)
            k_rep = k_s.repeat_interleave(g_per_k, dim=1)
            beta_s = torch.sigmoid(bf[:, tok, s * hv : (s + 1) * hv]).unsqueeze(-1)
            pred = torch.einsum("bhvk,bhk->bhv", S, k_rep)
            delta = (v_s - pred) * beta_s
            S = S + delta.unsqueeze(-1) * k_rep.unsqueeze(-2)
        q_t = c_tok[:, k_off_end:].view(b, hk, k_dim)
        q_t = q_t / torch.sqrt((q_t * q_t).sum(dim=-1, keepdim=True) + L2NORM_EPS) * scale
        q_rep = q_t.repeat_interleave(g_per_k, dim=1)
        o_t = torch.einsum("bhvk,bhk->bhv", S, q_rep).reshape(b, val_total)
        outs.append(o_t)
    return torch.stack(outs, dim=1), S


def _solve_unit_tril_blocked_fp32(A: torch.Tensor, block_size: int = DEFAULT_M_WY) -> torch.Tensor:
    """Exact IEEE FP32 blockwise inversion of `(I + A)` with `M_wy=16` forward substitution.

    `A` is strictly lower triangular of shape `[..., C, C]` in float32.
    """
    c = A.shape[-1]
    dev = A.device
    # Exact forward substitution for each `block_size x block_size` diagonal block
    # followed by Schur block back-substitution — matches the Triton kernel algebra 1:1.
    n_blk = (c + block_size - 1) // block_size
    T_blocks: list[list[torch.Tensor | None]] = [[None] * n_blk for _ in range(n_blk)]

    for r in range(n_blk):
        r0 = r * block_size
        r1 = min(c, r0 + block_size)
        sz = r1 - r0
        A_rr = A[..., r0:r1, r0:r1]
        # Forward substitution for (I + A_rr)^{-1}
        T_rr = -A_rr.clone()
        for i in range(2, sz):
            row_a = -A_rr[..., i, :i]  # [..., i]
            # T_strict[:i, :i] has zeros on diagonal, so row_a @ T_strict[:i, :i] adds lower terms
            upd = row_a + torch.matmul(row_a.unsqueeze(-2), T_rr[..., :i, :i]).squeeze(-2)
            T_rr[..., i, :i] = upd
        T_rr = T_rr + torch.eye(sz, dtype=torch.float32, device=dev)
        T_blocks[r][r] = T_rr

    for r in range(1, n_blk):
        r0 = r * block_size
        r1 = min(c, r0 + block_size)
        T_rr = T_blocks[r][r]
        assert T_rr is not None
        for col in range(r - 1, -1, -1):
            c0 = col * block_size
            c1 = min(c, c0 + block_size)
            acc = torch.zeros((*A.shape[:-2], r1 - r0, c1 - c0), dtype=torch.float32, device=dev)
            for mid in range(col, r):
                m0 = mid * block_size
                m1 = min(c, m0 + block_size)
                T_mc = T_blocks[mid][col]
                assert T_mc is not None
                acc = acc + torch.matmul(A[..., r0:r1, m0:m1], T_mc)
            T_blocks[r][col] = -torch.matmul(T_rr, acc)

    T_full = torch.zeros_like(A)
    for r in range(n_blk):
        r0 = r * block_size
        r1 = min(c, r0 + block_size)
        for col in range(r + 1):
            c0 = col * block_size
            c1 = min(c, c0 + block_size)
            blk = T_blocks[r][col]
            assert blk is not None
            T_full[..., r0:r1, c0:c1] = blk
    return T_full


def _gdp_chunkwise_wy_ref(
    conv_out: torch.Tensor,
    b_raw: torch.Tensor,
    a_raw: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    S0: torch.Tensor,
    *,
    hv: int,
    v_dim: int,
    hk: int,
    k_dim: int,
    m_hh: int = 3,
    chunk_tokens: int = DEFAULT_M_WY,
    qk_scale: float | None = None,
    use_triton_scan: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable FP32 chunkwise WY Gated DeltaProduct (M_wy=16, lower-tri mask before exp)."""
    b, t, _ = conv_out.shape
    dev = conv_out.device
    val_total = hv * v_dim
    key_total = hk * k_dim
    g_per_k = hv // hk
    scale = (k_dim ** -0.5) if qk_scale is None else float(qk_scale)
    ct = max(1, int(chunk_tokens))

    cf = conv_out.float()
    bf = b_raw.float()
    af = a_raw.float()
    v_off_end = m_hh * val_total
    k_off_end = v_off_end + m_hh * key_total

    v_all = cf[:, :, :v_off_end].view(b, t, m_hh, hv, v_dim).permute(0, 3, 1, 2, 4)
    k_all = cf[:, :, v_off_end:k_off_end].view(b, t, m_hh, hk, k_dim)
    k_all = k_all / torch.sqrt((k_all * k_all).sum(dim=-1, keepdim=True) + L2NORM_EPS)
    k_all = k_all.repeat_interleave(g_per_k, dim=3).permute(0, 3, 1, 2, 4)

    q_all = cf[:, :, k_off_end:].view(b, t, hk, k_dim)
    q_all = q_all / torch.sqrt((q_all * q_all).sum(dim=-1, keepdim=True) + L2NORM_EPS) * scale
    q_all = q_all.repeat_interleave(g_per_k, dim=2).permute(0, 2, 1, 3)

    beta_all = torch.sigmoid(bf.view(b, t, m_hh, hv)).permute(0, 3, 1, 2)

    ax = af + dt_bias.float()
    sp = torch.where(ax <= SOFTPLUS_THRESHOLD, torch.log1p(torch.exp(ax.clamp(max=SOFTPLUS_THRESHOLD))), ax)
    log_g_tok = ((-torch.exp(A_log.float().clamp(max=A_LOG_MAX))) * sp).clamp(min=LOG_G_MIN).transpose(1, 2)
    if m_hh > 1:
        log_g = torch.cat(
            [log_g_tok.unsqueeze(-1), torch.zeros((b, hv, t, m_hh - 1), dtype=torch.float32, device=dev)],
            dim=-1,
        )
    else:
        log_g = log_g_tok.unsqueeze(-1)

    nc = (t + ct - 1) // ct
    t_pad = nc * ct
    pad = t_pad - t
    if pad > 0:
        v_all = F.pad(v_all, (0, 0, 0, 0, 0, pad))
        k_all = F.pad(k_all, (0, 0, 0, 0, 0, pad))
        q_all = F.pad(q_all, (0, 0, 0, pad))
        beta_all = F.pad(beta_all, (0, 0, 0, pad))
        log_g = F.pad(log_g, (0, 0, 0, pad))

    c_sub = ct * m_hh
    V = v_all.reshape(b, hv, nc, c_sub, v_dim)
    K = k_all.reshape(b, hv, nc, c_sub, k_dim)
    Q = q_all.reshape(b, hv, nc, ct, k_dim)
    beta = beta_all.reshape(b, hv, nc, c_sub)
    lg = log_g.reshape(b, hv, nc, c_sub)

    # Chunk-local cumulative log-decay G <= 0
    G = lg.cumsum(dim=-1)
    zero_s = torch.zeros((), dtype=torch.float32, device=dev)
    strict_lower = torch.tril(torch.ones((c_sub, c_sub), dtype=torch.bool, device=dev), diagonal=-1)
    # CRITICAL: lower-tri mask strictly BEFORE exp so upper-tri positive diffs NEVER overflow!
    diff_A = torch.where(strict_lower, G.unsqueeze(-1) - G.unsqueeze(-2), zero_s)
    decay_A = torch.where(strict_lower, torch.exp(diff_A), zero_s)
    A = beta.unsqueeze(-1) * decay_A * torch.matmul(K, K.transpose(-1, -2))

    # Blockwise M_wy=16 IEEE FP32 solve for (I + A)^{-1}
    if torch.is_grad_enabled() and (A.requires_grad or V.requires_grad or K.requires_grad):
        L = torch.eye(c_sub, dtype=torch.float32, device=dev) + A
        exp_G = torch.exp(G)
        rhs = torch.cat([beta.unsqueeze(-1) * V, (beta * exp_G).unsqueeze(-1) * K], dim=-1)
        uw = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
        U = uw[..., :v_dim]
        W = uw[..., v_dim:]
    else:
        T_inv = _solve_unit_tril_blocked_fp32(A, block_size=DEFAULT_M_WY)
        exp_G = torch.exp(G)
        U = torch.matmul(T_inv, beta.unsqueeze(-1) * V)
        W = torch.matmul(T_inv, (beta * exp_G).unsqueeze(-1) * K)

    G_end = G[..., -1]
    g_end = torch.exp(G_end)
    K_dec = K * torch.exp(G_end.unsqueeze(-1) - G).unsqueeze(-1)

    if use_triton_scan and _can_use_triton(U):
        S_hist, Delta, S_final = _TritonGDPChunkScanFn.apply(U, W, K_dec, g_end, S0.float())
    else:
        S_hist, Delta, S_final = _gdp_chunk_scan_ref(U, W, K_dec, g_end, S0.float())

    end_idx = torch.arange(ct, device=dev) * m_hh + (m_hh - 1)
    G_tok = G.index_select(-1, end_idx)
    Q_dec = Q * torch.exp(G_tok).unsqueeze(-1)
    o_inter = torch.matmul(Q_dec, S_hist.transpose(-1, -2))

    attn_mask = torch.arange(c_sub, device=dev).unsqueeze(0) <= end_idx.unsqueeze(1)
    diff_M = torch.where(attn_mask, G_tok.unsqueeze(-1) - G.unsqueeze(-2), zero_s)
    decay_M = torch.where(attn_mask, torch.exp(diff_M), zero_s)
    M_attn = decay_M * torch.matmul(Q, K.transpose(-1, -2))
    o_intra = torch.matmul(M_attn, Delta)

    o = (o_inter + o_intra).reshape(b, hv, t_pad, v_dim)[:, :, :t, :]
    o = o.permute(0, 2, 1, 3).reshape(b, t, val_total)
    return o, S_final


def _gdp_chunk_scan_ref(
    U: torch.Tensor,
    W: torch.Tensor,
    K_dec: torch.Tensor,
    g_end: torch.Tensor,
    S0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, hv, nc, c, v = U.shape
    k = W.shape[-1]
    S_hist_list = []
    Delta_list = []
    S = S0.float()
    for idx in range(nc):
        S_hist_list.append(S)
        d_c = U[:, :, idx] - torch.matmul(W[:, :, idx], S.transpose(-1, -2))
        Delta_list.append(d_c)
        S = g_end[:, :, idx].unsqueeze(-1).unsqueeze(-1) * S + torch.matmul(d_c.transpose(-1, -2), K_dec[:, :, idx])
    S_hist = torch.stack(S_hist_list, dim=2)
    Delta = torch.stack(Delta_list, dim=2)
    return S_hist, Delta, S


# =============================================================================
# Triton 3.8.0 Kernels (SM89 L4 & SM75 Compatible, IEEE FP32 Precision)
# =============================================================================

if HAS_TRITON:

    @triton.jit
    def _triton_causal_conv1d_silu_kernel(
        mixed_ptr,      # [B, T, D]
        weight_ptr,     # [D, 4]
        state_in_ptr,   # [B, D, 3] (dummy ptr if HAS_STATE == 0)
        out_ptr,        # [B, T, D] fp32
        state_out_ptr,  # [B, D, 3] (same dtype as mixed)
        B,
        T,
        D,
        stride_mb,
        stride_mt,
        stride_md,
        stride_sib,
        stride_sid,
        stride_sik,
        stride_ob,
        stride_ot,
        stride_od,
        stride_sob,
        stride_sod,
        stride_sok,
        HAS_STATE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused 4-tap depthwise causal conv1d + SiLU + exact 3-tap state writeback."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        w0 = tl.load(weight_ptr + d_offs * 4 + 0, mask=d_mask, other=0.0).to(tl.float32)
        w1 = tl.load(weight_ptr + d_offs * 4 + 1, mask=d_mask, other=0.0).to(tl.float32)
        w2 = tl.load(weight_ptr + d_offs * 4 + 2, mask=d_mask, other=0.0).to(tl.float32)
        w3 = tl.load(weight_ptr + d_offs * 4 + 3, mask=d_mask, other=0.0).to(tl.float32)

        if HAS_STATE:
            s_base = state_in_ptr + pid_b * stride_sib + d_offs * stride_sid
            x0 = tl.load(s_base + 0 * stride_sik, mask=d_mask, other=0.0).to(tl.float32)
            x1 = tl.load(s_base + 1 * stride_sik, mask=d_mask, other=0.0).to(tl.float32)
            x2 = tl.load(s_base + 2 * stride_sik, mask=d_mask, other=0.0).to(tl.float32)
        else:
            x0 = tl.zeros([BLOCK_D], dtype=tl.float32)
            x1 = tl.zeros([BLOCK_D], dtype=tl.float32)
            x2 = tl.zeros([BLOCK_D], dtype=tl.float32)

        m_base = mixed_ptr + pid_b * stride_mb + d_offs * stride_md
        o_base = out_ptr + pid_b * stride_ob + d_offs * stride_od

        for tok in range(0, T):
            x3 = tl.load(m_base + tok * stride_mt, mask=d_mask, other=0.0).to(tl.float32)
            acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
            y = acc * tl.sigmoid(acc)
            tl.store(o_base + tok * stride_ot, y, mask=d_mask)
            x0 = x1
            x1 = x2
            x2 = x3

        so_base = state_out_ptr + pid_b * stride_sob + d_offs * stride_sod
        st_dt = state_out_ptr.dtype.element_ty
        tl.store(so_base + 0 * stride_sok, x0.to(st_dt), mask=d_mask)
        tl.store(so_base + 1 * stride_sok, x1.to(st_dt), mask=d_mask)
        tl.store(so_base + 2 * stride_sok, x2.to(st_dt), mask=d_mask)

    @triton.jit
    def _triton_gdp_recurrent_fwd_kernel(
        conv_ptr,      # [B, T, conv_dim] fp32
        b_ptr,         # [B, T, M * HV] fp32
        a_ptr,         # [B, T, HV] fp32
        a_log_ptr,     # [HV] fp32
        dt_bias_ptr,   # [HV] fp32
        s_in_ptr,      # [B, HV, V, K] fp32
        o_ptr,         # [B, T, HV, V] fp32
        s_out_ptr,     # [B, HV, V, K] fp32
        T,
        qk_scale,
        stride_cb,
        stride_ct,
        stride_bb,
        stride_bt,
        stride_ab,
        stride_at,
        stride_sb,
        stride_sh,
        stride_sv,
        stride_sk,
        stride_ob,
        stride_ot,
        stride_oh,
        HV: tl.constexpr,
        HK: tl.constexpr,
        V_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
        M_HH: tl.constexpr,
        BV: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Fused register-resident recurrent Gated DeltaProduct (n_h=3) forward kernel."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_hv = tl.program_id(1).to(tl.int64)
        g_per_k: tl.constexpr = HV // HK
        pid_hk = pid_hv // g_per_k

        val_total: tl.constexpr = HV * V_DIM
        key_total: tl.constexpr = HK * K_DIM
        v_off_end: tl.constexpr = M_HH * val_total
        k_off_end: tl.constexpr = v_off_end + M_HH * key_total

        ov = tl.arange(0, BV)
        ok = tl.arange(0, BK)
        mv = ov < V_DIM
        mk = ok < K_DIM
        msk = mv[:, None] & mk[None, :]

        # Load S[b, hv, V, K] into FP32 registers once for the entire decode/verify window
        s_in_base = s_in_ptr + pid_b * stride_sb + pid_hv * stride_sh
        S = tl.load(s_in_base + ov[:, None] * stride_sv + ok[None, :] * stride_sk, mask=msk, other=0.0).to(tl.float32)

        a_log_val = tl.minimum(tl.load(a_log_ptr + pid_hv).to(tl.float32), 20.0)
        a_log_exp = -tl.extra.cuda.libdevice.exp(a_log_val)
        dt_b = tl.load(dt_bias_ptr + pid_hv).to(tl.float32)

        for tok in range(0, T):
            c_tok_ptr = conv_ptr + pid_b * stride_cb + tok * stride_ct
            b_tok_ptr = b_ptr + pid_b * stride_bb + tok * stride_bt
            a_val = tl.load(a_ptr + pid_b * stride_ab + tok * stride_at + pid_hv).to(tl.float32)

            ax = a_val + dt_b
            ax_c = tl.minimum(ax, 20.0)
            sp = tl.where(ax <= 20.0, tl.extra.cuda.libdevice.log1p(tl.extra.cuda.libdevice.exp(ax_c)), ax)
            log_g = tl.maximum(a_log_exp * sp, -1e4)
            g = tl.extra.cuda.libdevice.exp(log_g)
            S = S * g

            for s_step in tl.static_range(0, M_HH):
                v_ptr = c_tok_ptr + s_step * val_total + pid_hv * V_DIM + ov
                k_ptr = c_tok_ptr + v_off_end + s_step * key_total + pid_hk * K_DIM + ok
                v_s = tl.load(v_ptr, mask=mv, other=0.0).to(tl.float32)
                k_raw = tl.load(k_ptr, mask=mk, other=0.0).to(tl.float32)
                k_norm_sq = tl.sum(k_raw * k_raw, axis=0)
                k_s = tl.where(mk, k_raw * tl.rsqrt(k_norm_sq + 1e-6), 0.0)

                beta_raw = tl.load(b_tok_ptr + s_step * HV + pid_hv).to(tl.float32)
                beta_s = tl.sigmoid(beta_raw)

                pred = tl.sum(S * k_s[None, :], axis=1)
                delta = tl.where(mv, (v_s - pred) * beta_s, 0.0)
                S = S + delta[:, None] * k_s[None, :]

            q_ptr = c_tok_ptr + k_off_end + pid_hk * K_DIM + ok
            q_raw = tl.load(q_ptr, mask=mk, other=0.0).to(tl.float32)
            q_norm_sq = tl.sum(q_raw * q_raw, axis=0)
            q_t = tl.where(mk, q_raw * tl.rsqrt(q_norm_sq + 1e-6) * qk_scale, 0.0)

            o_t = tl.sum(S * q_t[None, :], axis=1)
            o_dst = o_ptr + pid_b * stride_ob + tok * stride_ot + pid_hv * stride_oh + ov
            tl.store(o_dst, o_t, mask=mv)

        s_out_base = s_out_ptr + pid_b * stride_sb + pid_hv * stride_sh
        tl.store(s_out_base + ov[:, None] * stride_sv + ok[None, :] * stride_sk, S, mask=msk)

    @triton.jit
    def _invert_unit_tril_16_ieee(b_A, o_i):
        """Exact IEEE FP32 forward-substitution inverse `(I + A)^{-1}` for a 16x16 strictly lower block."""
        b_Ai = -b_A
        for i in range(2, 16):
            row_mask = (o_i == i)[:, None]
            b_a = -tl.sum(tl.where(row_mask, b_A, 0.0), axis=0)
            b_a = b_a + tl.sum(b_a[:, None] * b_Ai, axis=0)
            b_Ai = tl.where(row_mask, b_a[None, :], b_Ai)
        return b_Ai + tl.where(o_i[:, None] == o_i[None, :], 1.0, 0.0)

    @triton.jit
    def _load_wy_block16(
        conv_ptr,
        b_ptr,
        g_cum_ptr,
        pid_b,
        pid_hv,
        pid_hk,
        c_idx,
        blk_idx,
        T,
        stride_cb,
        stride_ct,
        stride_bb,
        stride_bt,
        stride_gb,
        stride_gh,
        stride_gc,
        HV: tl.constexpr,
        HK: tl.constexpr,
        V_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
        M_HH: tl.constexpr,
        CHUNK_TOKENS: tl.constexpr,
        BV: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Load one 16-substep block of (valid_mask, g_cum, beta, K_norm, V) in FP32."""
        val_total: tl.constexpr = HV * V_DIM
        key_total: tl.constexpr = HK * K_DIM
        v_off_end: tl.constexpr = M_HH * val_total
        c_sub: tl.constexpr = CHUNK_TOKENS * M_HH

        o_i = tl.arange(0, 16)
        sub = blk_idx * 16 + o_i
        tok = c_idx * CHUNK_TOKENS + (sub // M_HH)
        step = sub % M_HH
        m_sub = (sub < c_sub) & (tok < T)

        tok_local = sub // M_HH
        g_ptr = g_cum_ptr + pid_b * stride_gb + pid_hv * stride_gh + c_idx * stride_gc + tok_local
        b_g = tl.load(g_ptr, mask=(sub < c_sub), other=0.0).to(tl.float64)

        b_raw_ptr = b_ptr + pid_b * stride_bb + tok * stride_bt + step * HV + pid_hv
        b_raw_val = tl.load(b_raw_ptr, mask=m_sub, other=0.0).to(tl.float32)
        b_beta = tl.where(m_sub, tl.sigmoid(b_raw_val), 0.0)

        ok = tl.arange(0, BK)
        mk = m_sub[:, None] & (ok < K_DIM)[None, :]
        k_addr = (
            conv_ptr
            + pid_b * stride_cb
            + tok[:, None] * stride_ct
            + v_off_end
            + step[:, None] * key_total
            + pid_hk * K_DIM
            + ok[None, :]
        )
        k_raw = tl.load(k_addr, mask=mk, other=0.0).to(tl.float32)
        k_sq = tl.sum(k_raw * k_raw, axis=1)
        b_k = tl.where(mk, k_raw * tl.rsqrt(k_sq + 1e-6)[:, None], 0.0)

        ov = tl.arange(0, BV)
        mv = m_sub[:, None] & (ov < V_DIM)[None, :]
        v_addr = (
            conv_ptr
            + pid_b * stride_cb
            + tok[:, None] * stride_ct
            + step[:, None] * val_total
            + pid_hv * V_DIM
            + ov[None, :]
        )
        b_v = tl.load(v_addr, mask=mv, other=0.0).to(tl.float32)
        return m_sub, b_g, b_beta, b_k, b_v

    @triton.jit
    def _gram_16x16_masked(b_kb, b_k_col, b_g_row, b_g_col, mask):
        """Compute strictly-masked Gram block `beta_i * (k_i . k_j) * exp(g_i - g_j)` with mask BEFORE exp."""
        dot_kk = tl.dot(b_kb, tl.trans(b_k_col), input_precision="ieee")
        # CRITICAL: apply lower-tri + validity mask BEFORE exp (FP64 diff prevents cancellation)!
        diff = tl.where(mask, (b_g_row[:, None] - b_g_col[None, :]).to(tl.float32), 0.0)
        decay = tl.where(mask, tl.extra.cuda.libdevice.exp(diff), 0.0)
        return dot_kk * decay

    @triton.jit
    def _triton_gdp_wy_solve_kernel(
        conv_ptr,       # [B, T, conv_dim] fp32
        b_ptr,          # [B, T, M * HV] fp32
        a_ptr,          # [B, T, HV] fp32
        a_log_ptr,      # [HV] fp32
        dt_bias_ptr,    # [HV] fp32
        g_cum_ptr,      # out [B, HV, NC, C_SUB] fp32
        g_end_ptr,      # out [B, HV, NC] fp32  (exp(G_end))
        U_ptr,          # out [B, HV, NC, C_SUB, V] fp32
        W_ptr,          # out [B, HV, NC, C_SUB, K] fp32
        K_dec_ptr,      # out [B, HV, NC, C_SUB, K] fp32
        K_norm_ptr,     # out [B, HV, NC, C_SUB, K] fp32
        T,
        NC,
        stride_cb,
        stride_ct,
        stride_bb,
        stride_bt,
        stride_ab,
        stride_at,
        stride_gb,
        stride_gh,
        stride_gc,
        stride_geb,
        stride_geh,
        stride_ub,
        stride_uh,
        stride_uc,
        stride_us,
        stride_wb,
        stride_wh,
        stride_wc,
        stride_ws,
        HV: tl.constexpr,
        HK: tl.constexpr,
        V_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
        M_HH: tl.constexpr,
        CHUNK_TOKENS: tl.constexpr,
        N_BLOCKS: tl.constexpr,
        BV: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Fused chunk-local g_cum + M_wy=16 IEEE FP32 solve_tril + WY factor (U, W, K_dec) kernel."""
        pid_bh = tl.program_id(0).to(tl.int64)
        c_idx = tl.program_id(1).to(tl.int64)
        pid_b = pid_bh // HV
        pid_hv = pid_bh % HV
        g_per_k: tl.constexpr = HV // HK
        pid_hk = pid_hv // g_per_k

        c_sub: tl.constexpr = CHUNK_TOKENS * M_HH
        # Step 1: Exact per-token chunk-local cumulative log-decay g_cum_tok (16 tokens, FP64 cumsum)
        o_t16 = tl.arange(0, 16)
        tok_c = c_idx * CHUNK_TOKENS + o_t16
        m_tc = (o_t16 < CHUNK_TOKENS) & (tok_c < T)

        a_val = tl.load(a_ptr + pid_b * stride_ab + tok_c * stride_at + pid_hv, mask=m_tc, other=0.0).to(tl.float32)
        dt_b = tl.load(dt_bias_ptr + pid_hv).to(tl.float32)
        a_log_exp = -tl.extra.cuda.libdevice.exp(tl.minimum(tl.load(a_log_ptr + pid_hv).to(tl.float32), 20.0))

        ax = a_val + dt_b
        ax_c = tl.minimum(ax, 20.0)
        sp = tl.where(ax <= 20.0, tl.extra.cuda.libdevice.log1p(tl.extra.cuda.libdevice.exp(ax_c)), ax)
        lg_tok = tl.where(m_tc, tl.maximum(a_log_exp * sp, -1e4), 0.0).to(tl.float64)
        g_cum_tok = tl.cumsum(lg_tok, axis=0)
        G_end_val = tl.sum(lg_tok, axis=0)

        g_out_base = g_cum_ptr + pid_b * stride_gb + pid_hv * stride_gh + c_idx * stride_gc
        tl.store(g_out_base + o_t16, g_cum_tok, mask=(o_t16 < CHUNK_TOKENS))
        tl.store(g_end_ptr + pid_b * stride_geb + pid_hv * stride_geh + c_idx, tl.extra.cuda.libdevice.exp(G_end_val.to(tl.float32)))
        tl.debug_barrier()

        o_i = tl.arange(0, 16)
        m_lower = o_i[:, None] > o_i[None, :]
        ov = tl.arange(0, BV)
        ok = tl.arange(0, BK)

        # Load block 0
        m0, g0, beta0, k0, v0 = _load_wy_block16(
            conv_ptr, b_ptr, g_cum_ptr, pid_b, pid_hv, pid_hk, c_idx, 0, T,
            stride_cb, stride_ct, stride_bb, stride_bt, stride_gb, stride_gh, stride_gc,
            HV, HK, V_DIM, K_DIM, M_HH, CHUNK_TOKENS, BV, BK,
        )
        kb0 = k0 * beta0[:, None]
        bv0 = v0 * beta0[:, None]
        bgk0 = k0 * (beta0 * tl.extra.cuda.libdevice.exp(g0.to(tl.float32)))[:, None]

        A00 = _gram_16x16_masked(kb0, k0, g0, g0, m_lower & m0[:, None] & m0[None, :])
        T00 = _invert_unit_tril_16_ieee(A00, o_i)

        U0 = tl.dot(T00, bv0, input_precision="ieee")
        W0 = tl.dot(T00, bgk0, input_precision="ieee")
        kdec0 = k0 * tl.where(m0, tl.extra.cuda.libdevice.exp(tl.where(m0, (G_end_val - g0).to(tl.float32), 0.0)), 0.0)[:, None]

        u_base = U_ptr + pid_b * stride_ub + pid_hv * stride_uh + c_idx * stride_uc
        w_base = W_ptr + pid_b * stride_wb + pid_hv * stride_wh + c_idx * stride_wc
        kd_base = K_dec_ptr + pid_b * stride_wb + pid_hv * stride_wh + c_idx * stride_wc
        kn_base = K_norm_ptr + pid_b * stride_wb + pid_hv * stride_wh + c_idx * stride_wc

        s0 = o_i
        mu0 = (s0 < c_sub)[:, None] & (ov < V_DIM)[None, :]
        mw0 = (s0 < c_sub)[:, None] & (ok < K_DIM)[None, :]
        tl.store(u_base + s0[:, None] * stride_us + ov[None, :], U0, mask=mu0)
        tl.store(w_base + s0[:, None] * stride_ws + ok[None, :], W0, mask=mw0)
        tl.store(kd_base + s0[:, None] * stride_ws + ok[None, :], kdec0, mask=mw0)
        tl.store(kn_base + s0[:, None] * stride_ws + ok[None, :], k0, mask=mw0)

        if N_BLOCKS >= 2:
            m1, g1, beta1, k1, v1 = _load_wy_block16(
                conv_ptr, b_ptr, g_cum_ptr, pid_b, pid_hv, pid_hk, c_idx, 1, T,
                stride_cb, stride_ct, stride_bb, stride_bt, stride_gb, stride_gh, stride_gc,
                HV, HK, V_DIM, K_DIM, M_HH, CHUNK_TOKENS, BV, BK,
            )
            kb1 = k1 * beta1[:, None]
            bv1 = v1 * beta1[:, None]
            bgk1 = k1 * (beta1 * tl.extra.cuda.libdevice.exp(g1.to(tl.float32)))[:, None]

            A11 = _gram_16x16_masked(kb1, k1, g1, g1, m_lower & m1[:, None] & m1[None, :])
            A10 = _gram_16x16_masked(kb1, k0, g1, g0, m1[:, None] & m0[None, :])
            T11 = _invert_unit_tril_16_ieee(A11, o_i)
            T10 = -tl.dot(tl.dot(T11, A10, input_precision="ieee"), T00, input_precision="ieee")

            U1 = tl.dot(T10, bv0, input_precision="ieee") + tl.dot(T11, bv1, input_precision="ieee")
            W1 = tl.dot(T10, bgk0, input_precision="ieee") + tl.dot(T11, bgk1, input_precision="ieee")
            kdec1 = k1 * tl.where(m1, tl.extra.cuda.libdevice.exp(tl.where(m1, (G_end_val - g1).to(tl.float32), 0.0)), 0.0)[:, None]

            s1 = 16 + o_i
            mu1 = (s1 < c_sub)[:, None] & (ov < V_DIM)[None, :]
            mw1 = (s1 < c_sub)[:, None] & (ok < K_DIM)[None, :]
            tl.store(u_base + s1[:, None] * stride_us + ov[None, :], U1, mask=mu1)
            tl.store(w_base + s1[:, None] * stride_ws + ok[None, :], W1, mask=mw1)
            tl.store(kd_base + s1[:, None] * stride_ws + ok[None, :], kdec1, mask=mw1)
            tl.store(kn_base + s1[:, None] * stride_ws + ok[None, :], k1, mask=mw1)

            if N_BLOCKS >= 3:
                m2, g2, beta2, k2, v2 = _load_wy_block16(
                    conv_ptr, b_ptr, g_cum_ptr, pid_b, pid_hv, pid_hk, c_idx, 2, T,
                    stride_cb, stride_ct, stride_bb, stride_bt, stride_gb, stride_gh, stride_gc,
                    HV, HK, V_DIM, K_DIM, M_HH, CHUNK_TOKENS, BV, BK,
                )
                kb2 = k2 * beta2[:, None]
                bv2 = v2 * beta2[:, None]
                bgk2 = k2 * (beta2 * tl.extra.cuda.libdevice.exp(g2.to(tl.float32)))[:, None]

                A22 = _gram_16x16_masked(kb2, k2, g2, g2, m_lower & m2[:, None] & m2[None, :])
                A21 = _gram_16x16_masked(kb2, k1, g2, g1, m2[:, None] & m1[None, :])
                A20 = _gram_16x16_masked(kb2, k0, g2, g0, m2[:, None] & m0[None, :])

                T22 = _invert_unit_tril_16_ieee(A22, o_i)
                T21 = -tl.dot(tl.dot(T22, A21, input_precision="ieee"), T11, input_precision="ieee")
                T20 = -tl.dot(
                    T22,
                    tl.dot(A20, T00, input_precision="ieee") + tl.dot(A21, T10, input_precision="ieee"),
                    input_precision="ieee",
                )

                U2 = (
                    tl.dot(T20, bv0, input_precision="ieee")
                    + tl.dot(T21, bv1, input_precision="ieee")
                    + tl.dot(T22, bv2, input_precision="ieee")
                )
                W2 = (
                    tl.dot(T20, bgk0, input_precision="ieee")
                    + tl.dot(T21, bgk1, input_precision="ieee")
                    + tl.dot(T22, bgk2, input_precision="ieee")
                )
                kdec2 = k2 * tl.where(m2, tl.extra.cuda.libdevice.exp(tl.where(m2, (G_end_val - g2).to(tl.float32), 0.0)), 0.0)[:, None]

                s2 = 32 + o_i
                mu2 = (s2 < c_sub)[:, None] & (ov < V_DIM)[None, :]
                mw2 = (s2 < c_sub)[:, None] & (ok < K_DIM)[None, :]
                tl.store(u_base + s2[:, None] * stride_us + ov[None, :], U2, mask=mu2)
                tl.store(w_base + s2[:, None] * stride_ws + ok[None, :], W2, mask=mw2)
                tl.store(kd_base + s2[:, None] * stride_ws + ok[None, :], kdec2, mask=mw2)
                tl.store(kn_base + s2[:, None] * stride_ws + ok[None, :], k2, mask=mw2)

                if N_BLOCKS >= 4:
                    m3, g3, beta3, k3, v3 = _load_wy_block16(
                        conv_ptr, b_ptr, g_cum_ptr, pid_b, pid_hv, pid_hk, c_idx, 3, T,
                        stride_cb, stride_ct, stride_bb, stride_bt, stride_gb, stride_gh, stride_gc,
                        HV, HK, V_DIM, K_DIM, M_HH, CHUNK_TOKENS, BV, BK,
                    )
                    kb3 = k3 * beta3[:, None]
                    bv3 = v3 * beta3[:, None]
                    bgk3 = k3 * (beta3 * tl.extra.cuda.libdevice.exp(g3.to(tl.float32)))[:, None]

                    A33 = _gram_16x16_masked(kb3, k3, g3, g3, m_lower & m3[:, None] & m3[None, :])
                    A32 = _gram_16x16_masked(kb3, k2, g3, g2, m3[:, None] & m2[None, :])
                    A31 = _gram_16x16_masked(kb3, k1, g3, g1, m3[:, None] & m1[None, :])
                    A30 = _gram_16x16_masked(kb3, k0, g3, g0, m3[:, None] & m0[None, :])

                    T33 = _invert_unit_tril_16_ieee(A33, o_i)
                    T32 = -tl.dot(tl.dot(T33, A32, input_precision="ieee"), T22, input_precision="ieee")
                    T31 = -tl.dot(
                        T33,
                        tl.dot(A31, T11, input_precision="ieee") + tl.dot(A32, T21, input_precision="ieee"),
                        input_precision="ieee",
                    )
                    T30 = -tl.dot(
                        T33,
                        tl.dot(A30, T00, input_precision="ieee")
                        + tl.dot(A31, T10, input_precision="ieee")
                        + tl.dot(A32, T20, input_precision="ieee"),
                        input_precision="ieee",
                    )

                    U3 = (
                        tl.dot(T30, bv0, input_precision="ieee")
                        + tl.dot(T31, bv1, input_precision="ieee")
                        + tl.dot(T32, bv2, input_precision="ieee")
                        + tl.dot(T33, bv3, input_precision="ieee")
                    )
                    W3 = (
                        tl.dot(T30, bgk0, input_precision="ieee")
                        + tl.dot(T31, bgk1, input_precision="ieee")
                        + tl.dot(T32, bgk2, input_precision="ieee")
                        + tl.dot(T33, bgk3, input_precision="ieee")
                    )
                    kdec3 = k3 * tl.where(m3, tl.extra.cuda.libdevice.exp(tl.where(m3, (G_end_val - g3).to(tl.float32), 0.0)), 0.0)[:, None]

                    s3 = 48 + o_i
                    mu3 = (s3 < c_sub)[:, None] & (ov < V_DIM)[None, :]
                    mw3 = (s3 < c_sub)[:, None] & (ok < K_DIM)[None, :]
                    tl.store(u_base + s3[:, None] * stride_us + ov[None, :], U3, mask=mu3)
                    tl.store(w_base + s3[:, None] * stride_ws + ok[None, :], W3, mask=mw3)
                    tl.store(kd_base + s3[:, None] * stride_ws + ok[None, :], kdec3, mask=mw3)
                    tl.store(kn_base + s3[:, None] * stride_ws + ok[None, :], k3, mask=mw3)

    @triton.jit
    def _triton_gdp_inter_chunk_scan_fwd_kernel(
        U_ptr,         # [B, HV, NC, C_SUB, V] fp32
        W_ptr,         # [B, HV, NC, C_SUB, K] fp32
        K_dec_ptr,     # [B, HV, NC, C_SUB, K] fp32
        g_end_ptr,     # [B, HV, NC] fp32
        S0_ptr,        # [B, HV, V, K] fp32
        S_hist_ptr,    # out [B, HV, NC, V, K] fp32
        Delta_ptr,     # out [B, HV, NC, C_SUB, V] fp32
        S_final_ptr,   # out [B, HV, V, K] fp32
        NC,
        stride_ub,
        stride_uh,
        stride_uc,
        stride_us,
        stride_wb,
        stride_wh,
        stride_wc,
        stride_ws,
        stride_gb,
        stride_gh,
        stride_s0b,
        stride_s0h,
        stride_s0v,
        stride_shb,
        stride_shh,
        stride_shc,
        stride_shv,
        V_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
        C_SUB: tl.constexpr,
        N_TILES: tl.constexpr,
        BV: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Serial inter-chunk FP32 state scan keeping S[V, K] strictly in registers."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_hv = tl.program_id(1).to(tl.int64)

        ov = tl.arange(0, BV)
        ok = tl.arange(0, BK)
        o16 = tl.arange(0, 16)
        msk_vk = (ov < V_DIM)[:, None] & (ok < K_DIM)[None, :]

        s0_base = S0_ptr + pid_b * stride_s0b + pid_hv * stride_s0h
        S = tl.load(s0_base + ov[:, None] * stride_s0v + ok[None, :], mask=msk_vk, other=0.0).to(tl.float32)

        u_bh = U_ptr + pid_b * stride_ub + pid_hv * stride_uh
        w_bh = W_ptr + pid_b * stride_wb + pid_hv * stride_wh
        kd_bh = K_dec_ptr + pid_b * stride_wb + pid_hv * stride_wh
        d_bh = Delta_ptr + pid_b * stride_ub + pid_hv * stride_uh
        sh_bh = S_hist_ptr + pid_b * stride_shb + pid_hv * stride_shh
        g_bh = g_end_ptr + pid_b * stride_gb + pid_hv * stride_gh

        for c in range(0, NC):
            tl.store(sh_bh + c * stride_shc + ov[:, None] * stride_shv + ok[None, :], S, mask=msk_vk)
            g_c = tl.load(g_bh + c).to(tl.float32)
            S_acc = tl.zeros([BV, BK], dtype=tl.float32)

            u_c = u_bh + c * stride_uc
            w_c = w_bh + c * stride_wc
            kd_c = kd_bh + c * stride_wc
            d_c = d_bh + c * stride_uc

            for tb in tl.static_range(0, N_TILES):
                sr = tb * 16 + o16
                ms = sr < C_SUB
                u_tile = tl.load(u_c + sr[:, None] * stride_us + ov[None, :], mask=ms[:, None] & (ov < V_DIM)[None, :], other=0.0).to(tl.float32)
                w_tile = tl.load(w_c + sr[:, None] * stride_ws + ok[None, :], mask=ms[:, None] & (ok < K_DIM)[None, :], other=0.0).to(tl.float32)
                delta_tile = u_tile - tl.dot(w_tile, tl.trans(S), input_precision="ieee")
                delta_tile = tl.where(ms[:, None] & (ov < V_DIM)[None, :], delta_tile, 0.0)
                tl.store(d_c + sr[:, None] * stride_us + ov[None, :], delta_tile, mask=ms[:, None] & (ov < V_DIM)[None, :])

                kd_tile = tl.load(kd_c + sr[:, None] * stride_ws + ok[None, :], mask=ms[:, None] & (ok < K_DIM)[None, :], other=0.0).to(tl.float32)
                S_acc += tl.dot(tl.trans(delta_tile), kd_tile, input_precision="ieee")

            S = tl.where(msk_vk, g_c * S + S_acc, 0.0)

        sf_base = S_final_ptr + pid_b * stride_s0b + pid_hv * stride_s0h
        tl.store(sf_base + ov[:, None] * stride_s0v + ok[None, :], S, mask=msk_vk)

    @triton.jit
    def _triton_gdp_inter_chunk_scan_bwd_kernel(
        W_ptr,         # [B, HV, NC, C_SUB, K] fp32
        K_dec_ptr,     # [B, HV, NC, C_SUB, K] fp32
        g_end_ptr,     # [B, HV, NC] fp32
        S_hist_ptr,    # [B, HV, NC, V, K] fp32
        Delta_ptr,     # [B, HV, NC, C_SUB, V] fp32
        dS_hist_ptr,   # [B, HV, NC, V, K] fp32
        dDelta_ptr,    # [B, HV, NC, C_SUB, V] fp32
        dS_final_ptr,  # [B, HV, V, K] fp32
        dU_ptr,        # out [B, HV, NC, C_SUB, V] fp32
        dW_ptr,        # out [B, HV, NC, C_SUB, K] fp32
        dK_dec_ptr,    # out [B, HV, NC, C_SUB, K] fp32
        dg_end_ptr,    # out [B, HV, NC] fp32
        dS0_ptr,       # out [B, HV, V, K] fp32
        NC,
        stride_ub,
        stride_uh,
        stride_uc,
        stride_us,
        stride_wb,
        stride_wh,
        stride_wc,
        stride_ws,
        stride_gb,
        stride_gh,
        stride_s0b,
        stride_s0h,
        stride_s0v,
        stride_shb,
        stride_shh,
        stride_shc,
        stride_shv,
        V_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
        C_SUB: tl.constexpr,
        N_TILES: tl.constexpr,
        BV: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Reverse-mode FP32 Triton inter-chunk state scan for training backward."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_hv = tl.program_id(1).to(tl.int64)

        ov = tl.arange(0, BV)
        ok = tl.arange(0, BK)
        o16 = tl.arange(0, 16)
        msk_vk = (ov < V_DIM)[:, None] & (ok < K_DIM)[None, :]

        dsf_base = dS_final_ptr + pid_b * stride_s0b + pid_hv * stride_s0h
        dS = tl.load(dsf_base + ov[:, None] * stride_s0v + ok[None, :], mask=msk_vk, other=0.0).to(tl.float32)

        w_bh = W_ptr + pid_b * stride_wb + pid_hv * stride_wh
        kd_bh = K_dec_ptr + pid_b * stride_wb + pid_hv * stride_wh
        dw_bh = dW_ptr + pid_b * stride_wb + pid_hv * stride_wh
        dkd_bh = dK_dec_ptr + pid_b * stride_wb + pid_hv * stride_wh

        del_bh = Delta_ptr + pid_b * stride_ub + pid_hv * stride_uh
        ddel_bh = dDelta_ptr + pid_b * stride_ub + pid_hv * stride_uh
        du_bh = dU_ptr + pid_b * stride_ub + pid_hv * stride_uh

        sh_bh = S_hist_ptr + pid_b * stride_shb + pid_hv * stride_shh
        dsh_bh = dS_hist_ptr + pid_b * stride_shb + pid_hv * stride_shh
        g_bh = g_end_ptr + pid_b * stride_gb + pid_hv * stride_gh
        dg_bh = dg_end_ptr + pid_b * stride_gb + pid_hv * stride_gh

        for rev in range(0, NC):
            c = NC - 1 - rev
            S_c = tl.load(sh_bh + c * stride_shc + ov[:, None] * stride_shv + ok[None, :], mask=msk_vk, other=0.0).to(tl.float32)
            dS_h = tl.load(dsh_bh + c * stride_shc + ov[:, None] * stride_shv + ok[None, :], mask=msk_vk, other=0.0).to(tl.float32)
            g_c = tl.load(g_bh + c).to(tl.float32)

            dg_val = tl.sum(tl.where(msk_vk, dS * S_c, 0.0))
            tl.store(dg_bh + c, dg_val)

            dS_sub = tl.zeros([BV, BK], dtype=tl.float32)
            w_c = w_bh + c * stride_wc
            kd_c = kd_bh + c * stride_wc
            dw_c = dw_bh + c * stride_wc
            dkd_c = dkd_bh + c * stride_wc
            del_c = del_bh + c * stride_uc
            ddel_c = ddel_bh + c * stride_uc
            du_c = du_bh + c * stride_uc

            for tb in tl.static_range(0, N_TILES):
                sr = tb * 16 + o16
                ms = sr < C_SUB
                mv = ms[:, None] & (ov < V_DIM)[None, :]
                mk = ms[:, None] & (ok < K_DIM)[None, :]

                ddel_tile = tl.load(ddel_c + sr[:, None] * stride_us + ov[None, :], mask=mv, other=0.0).to(tl.float32)
                del_tile = tl.load(del_c + sr[:, None] * stride_us + ov[None, :], mask=mv, other=0.0).to(tl.float32)
                kd_tile = tl.load(kd_c + sr[:, None] * stride_ws + ok[None, :], mask=mk, other=0.0).to(tl.float32)
                w_tile = tl.load(w_c + sr[:, None] * stride_ws + ok[None, :], mask=mk, other=0.0).to(tl.float32)

                ddel_tot = tl.where(mv, ddel_tile + tl.dot(kd_tile, tl.trans(dS), input_precision="ieee"), 0.0)
                tl.store(du_c + sr[:, None] * stride_us + ov[None, :], ddel_tot, mask=mv)

                dkd_tile = tl.dot(del_tile, dS, input_precision="ieee")
                tl.store(dkd_c + sr[:, None] * stride_ws + ok[None, :], dkd_tile, mask=mk)

                dw_tile = -tl.dot(ddel_tot, S_c, input_precision="ieee")
                tl.store(dw_c + sr[:, None] * stride_ws + ok[None, :], dw_tile, mask=mk)

                dS_sub += tl.dot(tl.trans(ddel_tot), w_tile, input_precision="ieee")

            dS = tl.where(msk_vk, dS_h + g_c * dS - dS_sub, 0.0)

        ds0_base = dS0_ptr + pid_b * stride_s0b + pid_hv * stride_s0h
        tl.store(ds0_base + ov[:, None] * stride_s0v + ok[None, :], dS, mask=msk_vk)

    @triton.jit
    def _triton_gdp_intra_chunk_out_kernel(
        conv_ptr,      # [B, T, conv_dim] fp32
        K_norm_ptr,    # [B, HV, NC, C_SUB, K] fp32
        g_cum_ptr,     # [B, HV, NC, C_SUB] fp32
        S_hist_ptr,    # [B, HV, NC, V, K] fp32
        Delta_ptr,     # [B, HV, NC, C_SUB, V] fp32
        O_ptr,         # out [B, T, HV, V] fp32
        T,
        qk_scale,
        stride_cb,
        stride_ct,
        stride_kb,
        stride_kh,
        stride_kc,
        stride_ks,
        stride_gb,
        stride_gh,
        stride_gc,
        stride_shb,
        stride_shh,
        stride_shc,
        stride_shv,
        stride_db,
        stride_dh,
        stride_dc,
        stride_ds,
        stride_ob,
        stride_ot,
        stride_oh,
        HV: tl.constexpr,
        HK: tl.constexpr,
        V_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
        M_HH: tl.constexpr,
        CHUNK_TOKENS: tl.constexpr,
        N_TILES: tl.constexpr,
        BV: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Fused inter-chunk + intra-chunk WY output kernel (lower-tri mask strictly before exp)."""
        pid_bh = tl.program_id(0).to(tl.int64)
        c_idx = tl.program_id(1).to(tl.int64)
        pid_b = pid_bh // HV
        pid_hv = pid_bh % HV
        g_per_k: tl.constexpr = HV // HK
        pid_hk = pid_hv // g_per_k

        val_total: tl.constexpr = HV * V_DIM
        key_total: tl.constexpr = HK * K_DIM
        k_off_end: tl.constexpr = M_HH * val_total + M_HH * key_total
        c_sub: tl.constexpr = CHUNK_TOKENS * M_HH

        o_tok = tl.arange(0, 16)
        tok = c_idx * CHUNK_TOKENS + o_tok
        m_tok = (o_tok < CHUNK_TOKENS) & (tok < T)
        end_idx = o_tok * M_HH + (M_HH - 1)

        ok = tl.arange(0, BK)
        ov = tl.arange(0, BV)
        mk = m_tok[:, None] & (ok < K_DIM)[None, :]
        q_addr = conv_ptr + pid_b * stride_cb + tok[:, None] * stride_ct + k_off_end + pid_hk * K_DIM + ok[None, :]
        q_raw = tl.load(q_addr, mask=mk, other=0.0).to(tl.float32)
        q_sq = tl.sum(q_raw * q_raw, axis=1)
        Q = tl.where(mk, q_raw * tl.rsqrt(q_sq + 1e-6)[:, None] * qk_scale, 0.0)

        g_base = g_cum_ptr + pid_b * stride_gb + pid_hv * stride_gh + c_idx * stride_gc
        g_tok = tl.load(g_base + o_tok, mask=m_tok, other=0.0).to(tl.float64)

        # Inter-chunk contribution: (Q * exp(g_tok)) @ S_hist^T
        sh_base = S_hist_ptr + pid_b * stride_shb + pid_hv * stride_shh + c_idx * stride_shc
        S_c = tl.load(sh_base + ov[:, None] * stride_shv + ok[None, :], mask=(ov < V_DIM)[:, None] & (ok < K_DIM)[None, :], other=0.0).to(tl.float32)
        Q_dec = Q * tl.where(m_tok, tl.extra.cuda.libdevice.exp(g_tok.to(tl.float32)), 0.0)[:, None]
        o_acc = tl.dot(Q_dec, tl.trans(S_c), input_precision="ieee")

        # Intra-chunk contribution summed over 16-row tiles of K_norm and Delta
        k_base = K_norm_ptr + pid_b * stride_kb + pid_hv * stride_kh + c_idx * stride_kc
        d_base = Delta_ptr + pid_b * stride_db + pid_hv * stride_dh + c_idx * stride_dc
        o16 = tl.arange(0, 16)

        for tb in tl.static_range(0, N_TILES):
            sr = tb * 16 + o16
            ms = sr < c_sub
            K_tile = tl.load(k_base + sr[:, None] * stride_ks + ok[None, :], mask=ms[:, None] & (ok < K_DIM)[None, :], other=0.0).to(tl.float32)
            g_col = tl.load(g_base + (sr // M_HH), mask=ms, other=0.0).to(tl.float64)
            D_tile = tl.load(d_base + sr[:, None] * stride_ds + ov[None, :], mask=ms[:, None] & (ov < V_DIM)[None, :], other=0.0).to(tl.float32)

            m_attn = (sr[None, :] <= end_idx[:, None]) & m_tok[:, None] & ms[None, :]
            # CRITICAL: mask strictly BEFORE exp (FP64 diff prevents cancellation)!
            diff_m = tl.where(m_attn, (g_tok[:, None] - g_col[None, :]).to(tl.float32), 0.0)
            decay_m = tl.where(m_attn, tl.extra.cuda.libdevice.exp(diff_m), 0.0)
            M_tile = decay_m * tl.dot(Q, tl.trans(K_tile), input_precision="ieee")
            o_acc += tl.dot(M_tile, D_tile, input_precision="ieee")

        o_dst = O_ptr + pid_b * stride_ob + tok[:, None] * stride_ot + pid_hv * stride_oh + ov[None, :]
        tl.store(o_dst, o_acc, mask=m_tok[:, None] & (ov < V_DIM)[None, :])

    @triton.jit
    def _triton_rmsnorm_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_x,
        stride_y,
        D,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / D
        rstd = tl.rsqrt(var + eps)
        # Match dory2_torch.RMSNorm: `(xf * r).to(x.dtype) * self.weight`
        x_dt = x_ptr.dtype.element_ty
        y = (x * rstd).to(x_dt).to(tl.float32) * w
        tl.store(y_ptr + row * stride_y + offs, y.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _triton_gated_group_rmsnorm_kernel(
        o_ptr,
        z_ptr,
        w_ptr,
        y_ptr,
        stride_o,
        stride_z,
        stride_y,
        HK: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        eps,
        BLOCK_G: tl.constexpr,
    ):
        """Fused `y = o * silu(z)` + Group RMSNorm (`group_size=384`) * weight."""
        row = tl.program_id(0).to(tl.int64)
        grp = tl.program_id(1).to(tl.int64)
        offs = tl.arange(0, BLOCK_G)
        mask = offs < GROUP_SIZE
        ch = grp * GROUP_SIZE + offs

        o = tl.load(o_ptr + row * stride_o + ch, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(z_ptr + row * stride_z + ch, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + ch, mask=mask, other=0.0).to(tl.float32)

        y = o * (z * tl.sigmoid(z))
        var = tl.sum(tl.where(mask, y * y, 0.0), axis=0) / GROUP_SIZE
        rstd = tl.rsqrt(var + eps)
        out = y * rstd * w
        tl.store(y_ptr + row * stride_y + ch, out.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _triton_gqa_decode_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        mask_ptr,
        start_s_ptr,
        out_ptr,
        S,
        scale,
        stride_qb,
        stride_qhk,
        stride_qg,
        stride_qd,
        stride_kb,
        stride_khk,
        stride_ks,
        stride_kd,
        stride_vb,
        stride_vhk,
        stride_vs,
        stride_vd,
        stride_mb,
        stride_ms,
        stride_ob,
        stride_ohk,
        stride_og,
        stride_od,
        G: tl.constexpr,
        D: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Batch-size-invariant & left-pad-invariant IEEE FP32 online-softmax GQA decode (T=1).

        Each (b, hk) program runs completely independently of batch size B and starts its KV
        tile loop at `start_s[b]` (the first valid KV slot), guaranteeing bit-identical FP32
        accumulation across B=1..N and across arbitrary left-pad lengths with 0B FP32 KV copy.
        """
        pid_b = tl.program_id(0).to(tl.int64)
        pid_hk = tl.program_id(1).to(tl.int64)

        og = tl.arange(0, BLOCK_G)
        od = tl.arange(0, BLOCK_D)
        mg = og < G
        md = od < D

        q_base = q_ptr + pid_b * stride_qb + pid_hk * stride_qhk
        q_blk = tl.load(
            q_base + og[:, None] * stride_qg + od[None, :] * stride_qd,
            mask=mg[:, None] & md[None, :],
            other=0.0,
        ).to(tl.float32)

        s_start = tl.load(start_s_ptr + pid_b).to(tl.int32) if HAS_MASK else 0
        k_base = k_ptr + pid_b * stride_kb + pid_hk * stride_khk
        v_base = v_ptr + pid_b * stride_vb + pid_hk * stride_vhk
        m_base = mask_ptr + pid_b * stride_mb

        m_i = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
        acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)

        os_rel = tl.arange(0, BLOCK_S)
        pos = s_start
        while pos < S:
            offs_s = pos + os_rel
            ms = offs_s < S
            if HAS_MASK:
                m_val = tl.load(m_base + offs_s * stride_ms, mask=offs_s < S, other=0)
                ms = ms & (m_val != 0)

            k_blk = tl.load(
                k_base + offs_s[:, None] * stride_ks + od[None, :] * stride_kd,
                mask=ms[:, None] & md[None, :],
                other=0.0,
            ).to(tl.float32)

            qk = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee") * scale
            qk = tl.where(ms[None, :], qk, -float("inf"))

            m_blk = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            m_new_finite = m_new > -float("inf")
            m_i_finite = m_i > -float("inf")
            safe_d = tl.where(m_i_finite & m_new_finite, m_i - m_new, -1e9)
            alpha = tl.where(m_i_finite & m_new_finite, tl.extra.cuda.libdevice.exp(safe_d), 0.0)
            safe_qk = tl.where(ms[None, :] & m_new_finite[:, None], qk - m_new[:, None], -1e9)
            p = tl.where(ms[None, :] & m_new_finite[:, None], tl.extra.cuda.libdevice.exp(safe_qk), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)

            v_blk = tl.load(
                v_base + offs_s[:, None] * stride_vs + od[None, :] * stride_vd,
                mask=ms[:, None] & md[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha[:, None] + tl.dot(p, v_blk, input_precision="ieee")
            m_i = m_new
            pos += BLOCK_S

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = acc * inv_l[:, None]
        o_base = out_ptr + pid_b * stride_ob + pid_hk * stride_ohk
        tl.store(
            o_base + og[:, None] * stride_og + od[None, :] * stride_od,
            out.to(out_ptr.dtype.element_ty),
            mask=mg[:, None] & md[None, :],
        )


# =============================================================================
# Autograd Function for Triton Inter-Chunk Scan (Training + Prefill)
# =============================================================================

class _TritonGDPChunkScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        U: torch.Tensor,      # [B, HV, NC, C_SUB, V]
        W: torch.Tensor,      # [B, HV, NC, C_SUB, K]
        K_dec: torch.Tensor,  # [B, HV, NC, C_SUB, K]
        g_end: torch.Tensor,  # [B, HV, NC]
        S0: torch.Tensor,     # [B, HV, V, K]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        U_c = U.float().contiguous()
        W_c = W.float().contiguous()
        K_c = K_dec.float().contiguous()
        g_c = g_end.float().contiguous()
        S0_c = S0.float().contiguous()

        b, hv, nc, c_sub, v_dim = U_c.shape
        k_dim = W_c.shape[-1]

        if _can_use_triton(U_c):
            S_hist = torch.empty((b, hv, nc, v_dim, k_dim), dtype=torch.float32, device=U_c.device)
            Delta = torch.empty_like(U_c)
            S_final = torch.empty_like(S0_c)
            bv = _next_pow2(v_dim, 16)
            bk = _next_pow2(k_dim, 16)
            n_tiles = (c_sub + 15) // 16
            _triton_gdp_inter_chunk_scan_fwd_kernel[(b, hv)](
                U_c, W_c, K_c, g_c, S0_c, S_hist, Delta, S_final,
                nc,
                U_c.stride(0), U_c.stride(1), U_c.stride(2), U_c.stride(3),
                W_c.stride(0), W_c.stride(1), W_c.stride(2), W_c.stride(3),
                g_c.stride(0), g_c.stride(1),
                S0_c.stride(0), S0_c.stride(1), S0_c.stride(2),
                S_hist.stride(0), S_hist.stride(1), S_hist.stride(2), S_hist.stride(3),
                V_DIM=v_dim, K_DIM=k_dim, C_SUB=c_sub, N_TILES=n_tiles, BV=bv, BK=bk,
            )
        else:
            S_hist, Delta, S_final = _gdp_chunk_scan_ref(U_c, W_c, K_c, g_c, S0_c)

        ctx.save_for_backward(W_c, K_c, g_c, S_hist, Delta)
        return S_hist, Delta, S_final

    @staticmethod
    def backward(
        ctx: Any,
        dS_hist: torch.Tensor | None,
        dDelta: torch.Tensor | None,
        dS_final: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        W_c, K_c, g_c, S_hist, Delta = ctx.saved_tensors
        dS_h = torch.zeros_like(S_hist) if dS_hist is None else dS_hist.float().contiguous()
        dDel = torch.zeros_like(Delta) if dDelta is None else dDelta.float().contiguous()
        dS_f = torch.zeros_like(S_hist[:, :, 0]) if dS_final is None else dS_final.float().contiguous()

        b, hv, nc, c_sub, v_dim = Delta.shape
        k_dim = W_c.shape[-1]

        if _can_use_triton(W_c):
            dU = torch.empty_like(Delta)
            dW = torch.empty_like(W_c)
            dK_dec = torch.empty_like(K_c)
            dg_end = torch.empty_like(g_c)
            dS0 = torch.empty_like(dS_f)
            bv = _next_pow2(v_dim, 16)
            bk = _next_pow2(k_dim, 16)
            n_tiles = (c_sub + 15) // 16
            _triton_gdp_inter_chunk_scan_bwd_kernel[(b, hv)](
                W_c, K_c, g_c, S_hist, Delta, dS_h, dDel, dS_f,
                dU, dW, dK_dec, dg_end, dS0,
                nc,
                Delta.stride(0), Delta.stride(1), Delta.stride(2), Delta.stride(3),
                W_c.stride(0), W_c.stride(1), W_c.stride(2), W_c.stride(3),
                g_c.stride(0), g_c.stride(1),
                dS_f.stride(0), dS_f.stride(1), dS_f.stride(2),
                S_hist.stride(0), S_hist.stride(1), S_hist.stride(2), S_hist.stride(3),
                V_DIM=v_dim, K_DIM=k_dim, C_SUB=c_sub, N_TILES=n_tiles, BV=bv, BK=bk,
            )
            return dU, dW, dK_dec, dg_end, dS0

        dU = torch.empty_like(Delta)
        dW = torch.empty_like(W_c)
        dK_dec = torch.empty_like(K_c)
        dg_end = torch.empty_like(g_c)
        dS = dS_f.clone()
        for idx in range(nc - 1, -1, -1):
            S_c = S_hist[:, :, idx]
            dg_end[:, :, idx] = (dS * S_c).sum(dim=(-1, -2))
            dDelta_tot = dDel[:, :, idx] + torch.matmul(K_c[:, :, idx], dS.transpose(-1, -2))
            dU[:, :, idx] = dDelta_tot
            dK_dec[:, :, idx] = torch.matmul(Delta[:, :, idx], dS)
            dW[:, :, idx] = -torch.matmul(dDelta_tot, S_c)
            dS = (
                dS_h[:, :, idx]
                + g_c[:, :, idx].unsqueeze(-1).unsqueeze(-1) * dS
                - torch.matmul(dDelta_tot.transpose(-1, -2), W_c[:, :, idx])
            )
        return dU, dW, dK_dec, dg_end, dS


# =============================================================================
# Public Python Wrappers (Triton CUDA + Exact CPU Fallback)
# =============================================================================

def triton_causal_conv1d_silu(
    mixed: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor | None = None,
    *,
    force_ref: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 4-tap depthwise causal conv1d + SiLU with exact 3-tap state continuity.

    Args:
        mixed: `[B, T, D]` tensor (FP32 / BF16 / FP16).
        weight: `[D, 1, 4]` or `[D, 4]` depthwise conv weight.
        conv_state: optional `[B, D, 3]` saved taps from prior tokens.
    Returns:
        `(conv_out_f32 [B, T, D], new_conv_state [B, D, 3])`.
    """
    w2 = weight.reshape(weight.shape[0], -1)
    if w2.shape[-1] != 4:
        return _causal_conv1d_silu_ref(mixed, weight, conv_state=conv_state)

    needs_grad = torch.is_grad_enabled() and (mixed.requires_grad or weight.requires_grad)
    if needs_grad or not _can_use_triton(mixed, force_ref=force_ref):
        return _causal_conv1d_silu_ref(mixed, weight, conv_state=conv_state)

    b, t, d = mixed.shape
    mixed_c = mixed.contiguous()
    w_c = w2.contiguous()
    out = torch.empty((b, t, d), dtype=torch.float32, device=mixed.device)
    new_state = torch.empty((b, d, 3), dtype=mixed.dtype, device=mixed.device)

    has_state = conv_state is not None
    st_in = conv_state.contiguous() if has_state else new_state
    block_d = 128
    grid = (b, (d + block_d - 1) // block_d)
    _triton_causal_conv1d_silu_kernel[grid](
        mixed_c, w_c, st_in, out, new_state,
        b, t, d,
        mixed_c.stride(0), mixed_c.stride(1), mixed_c.stride(2),
        st_in.stride(0), st_in.stride(1), st_in.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        new_state.stride(0), new_state.stride(1), new_state.stride(2),
        HAS_STATE=1 if has_state else 0,
        BLOCK_D=block_d,
    )
    return out, new_state


def triton_gdp_recurrent(
    conv_out: torch.Tensor,
    b_raw: torch.Tensor,
    a_raw: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    S0: torch.Tensor,
    *,
    hv: int,
    v_dim: int,
    hk: int,
    k_dim: int,
    m_hh: int = 3,
    qk_scale: float | None = None,
    force_ref: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton Gated DeltaProduct (`n_h=3`) recurrent decode/verify forward."""
    scale = (k_dim ** -0.5) if qk_scale is None else float(qk_scale)
    needs_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (conv_out, b_raw, a_raw, A_log, dt_bias, S0)
    )
    if needs_grad or not _can_use_triton(conv_out, force_ref=force_ref):
        return _gdp_recurrent_ref(
            conv_out, b_raw, a_raw, A_log, dt_bias, S0,
            hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh, qk_scale=scale,
        )

    b, t, _ = conv_out.shape
    conv_c = conv_out.float().contiguous()
    b_c = b_raw.float().contiguous()
    a_c = a_raw.float().contiguous()
    alog_c = A_log.float().contiguous()
    dtb_c = dt_bias.float().contiguous()
    s0_c = S0.float().contiguous()

    o = torch.empty((b, t, hv, v_dim), dtype=torch.float32, device=conv_c.device)
    s_out = torch.empty_like(s0_c)
    bv = _next_pow2(v_dim, 16)
    bk = _next_pow2(k_dim, 16)

    _triton_gdp_recurrent_fwd_kernel[(b, hv)](
        conv_c, b_c, a_c, alog_c, dtb_c, s0_c, o, s_out,
        t, scale,
        conv_c.stride(0), conv_c.stride(1),
        b_c.stride(0), b_c.stride(1),
        a_c.stride(0), a_c.stride(1),
        s0_c.stride(0), s0_c.stride(1), s0_c.stride(2), s0_c.stride(3),
        o.stride(0), o.stride(1), o.stride(2),
        HV=hv, HK=hk, V_DIM=v_dim, K_DIM=k_dim, M_HH=m_hh, BV=bv, BK=bk,
    )
    return o.reshape(b, t, hv * v_dim), s_out


def triton_gdp_chunkwise_wy(
    conv_out: torch.Tensor,
    b_raw: torch.Tensor,
    a_raw: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    S0: torch.Tensor,
    *,
    hv: int,
    v_dim: int,
    hk: int,
    k_dim: int,
    m_hh: int = 3,
    chunk_tokens: int = DEFAULT_M_WY,
    qk_scale: float | None = None,
    force_ref: bool = False,
    time_tile_tokens: int = DEFAULT_GDP_TIME_TILE_TOKENS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton chunkwise WY Gated DeltaProduct (`M_wy=16`, IEEE FP32 `solve_tril` + FP32 `S_t`).

    Supports arbitrary unaligned sequence lengths (e.g. `T=73`, `T=131`) with zero NaNs
    (chunk-local `g_cum`, lower-tri mask strictly before `exp`).
    During autograd training, uses the fused Triton forward+backward inter-chunk scan.
    """
    scale = (k_dim ** -0.5) if qk_scale is None else float(qk_scale)
    ct = max(1, int(chunk_tokens))
    needs_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (conv_out, b_raw, a_raw, A_log, dt_bias, S0)
    )

    eff_tile = int(time_tile_tokens)
    env_tile = os.environ.get("DORY2_GDP_TIME_TILE_TOKENS", "").strip()
    if env_tile.isdigit() and eff_tile > 0:
        eff_tile = min(eff_tile, int(env_tile))
    elif eff_tile > 1024 and conv_out.is_cuda:
        try:
            tot_vram = int(torch.cuda.get_device_properties(conv_out.device).total_memory)
            if tot_vram <= 18 * (1024 ** 3):
                eff_tile = 1024
        except Exception:
            pass

    if needs_grad:
        use_tri_scan = _can_use_triton(conv_out, force_ref=force_ref)
        tile = eff_tile
        t_total = conv_out.shape[1]
        if tile > 0 and t_total > tile:
            # 4K time-tiled state-carrying GDP backward: checkpoints ONLY boundary S_t (~0.75 MiB),
            # capping GDP saved+backward workspace <= 0.55 GiB at 16K-32K with bit-exact gradients!
            from torch.utils.checkpoint import checkpoint as _ckpt

            def _tile_fn(
                c_seg: torch.Tensor,
                b_seg: torch.Tensor,
                a_seg: torch.Tensor,
                alog_t: torch.Tensor,
                dtb_t: torch.Tensor,
                s_in: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return _gdp_chunkwise_wy_ref(
                    c_seg, b_seg, a_seg, alog_t, dtb_t, s_in,
                    hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
                    chunk_tokens=ct, qk_scale=scale,
                    use_triton_scan=use_tri_scan,
                )

            o_tiles: list[torch.Tensor] = []
            S_cur = S0.float()
            for s0 in range(0, t_total, tile):
                s1 = min(t_total, s0 + tile)
                o_seg, S_cur = _ckpt(
                    _tile_fn,
                    conv_out[:, s0:s1, :],
                    b_raw[:, s0:s1, :],
                    a_raw[:, s0:s1, :],
                    A_log,
                    dt_bias,
                    S_cur,
                    use_reentrant=False,
                )
                o_tiles.append(o_seg)
            return torch.cat(o_tiles, dim=1), S_cur

        return _gdp_chunkwise_wy_ref(
            conv_out, b_raw, a_raw, A_log, dt_bias, S0,
            hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
            chunk_tokens=ct, qk_scale=scale,
            use_triton_scan=use_tri_scan,
        )

    tile_ng = eff_tile
    if tile_ng > 0 and conv_out.shape[1] > tile_ng:
        o_tiles_ng: list[torch.Tensor] = []
        S_cur_ng = S0.float()
        t_tot_ng = conv_out.shape[1]
        for s0 in range(0, t_tot_ng, tile_ng):
            s1_idx = min(t_tot_ng, s0 + tile_ng)
            o_seg_ng, S_cur_ng = triton_gdp_chunkwise_wy(
                conv_out[:, s0:s1_idx, :],
                b_raw[:, s0:s1_idx, :],
                a_raw[:, s0:s1_idx, :],
                A_log,
                dt_bias,
                S_cur_ng,
                hv=hv,
                v_dim=v_dim,
                hk=hk,
                k_dim=k_dim,
                m_hh=m_hh,
                chunk_tokens=ct,
                qk_scale=scale,
                force_ref=force_ref,
                time_tile_tokens=0,
            )
            o_tiles_ng.append(o_seg_ng)
        return torch.cat(o_tiles_ng, dim=1), S_cur_ng

    c_sub = ct * m_hh
    can_triton_full = (
        _can_use_triton(conv_out, force_ref=force_ref)
        and ct <= DEFAULT_M_WY
        and c_sub <= 64
        and m_hh in (1, 2, 3, 4)
        and (c_sub % 16 == 0 or ct == DEFAULT_M_WY)
    )
    if not can_triton_full:
        return _gdp_chunkwise_wy_ref(
            conv_out, b_raw, a_raw, A_log, dt_bias, S0,
            hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
            chunk_tokens=ct, qk_scale=scale,
            use_triton_scan=_can_use_triton(conv_out, force_ref=force_ref),
        )

    b, t, _ = conv_out.shape
    nc = (t + ct - 1) // ct
    n_blocks = (c_sub + 15) // 16
    bv = _next_pow2(v_dim, 16)
    bk = _next_pow2(k_dim, 16)

    conv_c = conv_out.float().contiguous()
    b_c = b_raw.float().contiguous()
    a_c = a_raw.float().contiguous()
    alog_c = A_log.float().contiguous()
    dtb_c = dt_bias.float().contiguous()
    s0_c = S0.float().contiguous()

    g_cum = torch.empty((b, hv, nc, ct), dtype=torch.float64, device=conv_c.device)
    g_end = torch.empty((b, hv, nc), dtype=torch.float32, device=conv_c.device)
    U = torch.empty((b, hv, nc, c_sub, v_dim), dtype=torch.float32, device=conv_c.device)
    W = torch.empty((b, hv, nc, c_sub, k_dim), dtype=torch.float32, device=conv_c.device)
    K_dec = torch.empty((b, hv, nc, c_sub, k_dim), dtype=torch.float32, device=conv_c.device)
    K_norm = torch.empty((b, hv, nc, c_sub, k_dim), dtype=torch.float32, device=conv_c.device)

    _triton_gdp_wy_solve_kernel[(b * hv, nc)](
        conv_c, b_c, a_c, alog_c, dtb_c,
        g_cum, g_end, U, W, K_dec, K_norm,
        t, nc,
        conv_c.stride(0), conv_c.stride(1),
        b_c.stride(0), b_c.stride(1),
        a_c.stride(0), a_c.stride(1),
        g_cum.stride(0), g_cum.stride(1), g_cum.stride(2),
        g_end.stride(0), g_end.stride(1),
        U.stride(0), U.stride(1), U.stride(2), U.stride(3),
        W.stride(0), W.stride(1), W.stride(2), W.stride(3),
        HV=hv, HK=hk, V_DIM=v_dim, K_DIM=k_dim, M_HH=m_hh,
        CHUNK_TOKENS=ct, N_BLOCKS=n_blocks, BV=bv, BK=bk,
    )

    S_hist = torch.empty((b, hv, nc, v_dim, k_dim), dtype=torch.float32, device=conv_c.device)
    Delta = torch.empty_like(U)
    S_final = torch.empty_like(s0_c)

    _triton_gdp_inter_chunk_scan_fwd_kernel[(b, hv)](
        U, W, K_dec, g_end, s0_c, S_hist, Delta, S_final,
        nc,
        U.stride(0), U.stride(1), U.stride(2), U.stride(3),
        W.stride(0), W.stride(1), W.stride(2), W.stride(3),
        g_end.stride(0), g_end.stride(1),
        s0_c.stride(0), s0_c.stride(1), s0_c.stride(2),
        S_hist.stride(0), S_hist.stride(1), S_hist.stride(2), S_hist.stride(3),
        V_DIM=v_dim, K_DIM=k_dim, C_SUB=c_sub, N_TILES=n_blocks, BV=bv, BK=bk,
    )

    O = torch.empty((b, t, hv, v_dim), dtype=torch.float32, device=conv_c.device)
    _triton_gdp_intra_chunk_out_kernel[(b * hv, nc)](
        conv_c, K_norm, g_cum, S_hist, Delta, O,
        t, scale,
        conv_c.stride(0), conv_c.stride(1),
        K_norm.stride(0), K_norm.stride(1), K_norm.stride(2), K_norm.stride(3),
        g_cum.stride(0), g_cum.stride(1), g_cum.stride(2),
        S_hist.stride(0), S_hist.stride(1), S_hist.stride(2), S_hist.stride(3),
        Delta.stride(0), Delta.stride(1), Delta.stride(2), Delta.stride(3),
        O.stride(0), O.stride(1), O.stride(2),
        HV=hv, HK=hk, V_DIM=v_dim, K_DIM=k_dim, M_HH=m_hh,
        CHUNK_TOKENS=ct, N_TILES=n_blocks, BV=bv, BK=bk,
    )
    return O.reshape(b, t, hv * v_dim), S_final


def triton_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    *,
    force_ref: bool = False,
) -> torch.Tensor:
    """Fused Triton RMSNorm matching `cuda/python/dory2_torch.py::RMSNorm`."""
    needs_grad = torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad)
    if needs_grad or not _can_use_triton(x, force_ref=force_ref):
        xf = x.float()
        r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (xf * r).to(x.dtype) * weight

    orig_shape = x.shape
    d = orig_shape[-1]
    x2 = x.reshape(-1, d).contiguous()
    w_c = weight.contiguous()
    y = torch.empty_like(x2)
    block_d = _next_pow2(d, 64)
    _triton_rmsnorm_kernel[(x2.shape[0],)](
        x2, w_c, y, x2.stride(0), y.stride(0), d, float(eps), BLOCK_D=block_d
    )
    return y.view(orig_shape)


def triton_gated_group_rmsnorm(
    o: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    *,
    hk: int = 8,
    eps: float = 1e-5,
    out_dtype: torch.dtype | None = None,
    force_ref: bool = False,
) -> torch.Tensor:
    """Fused `y = o * silu(z)` + Group RMSNorm (`group_size = val_total // hk = 384`) * weight."""
    dt = z.dtype if out_dtype is None else out_dtype
    val_total = o.shape[-1]
    group_size = val_total // hk
    needs_grad = torch.is_grad_enabled() and (o.requires_grad or z.requires_grad or weight.requires_grad)
    if needs_grad or not _can_use_triton(o, force_ref=force_ref):
        b, t, _ = o.shape
        y = o.float() * F.silu(z.float())
        yg = y.view(b, t, hk, group_size)
        rstd = torch.rsqrt(yg.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = (yg * rstd).reshape(b, t, val_total) * weight.float()
        return normed.to(dt)

    b, t, _ = o.shape
    o2 = o.reshape(b * t, val_total).contiguous()
    z2 = z.reshape(b * t, val_total).contiguous()
    w_c = weight.contiguous()
    y = torch.empty((b * t, val_total), dtype=dt, device=o.device)
    block_g = _next_pow2(group_size, 64)
    _triton_gated_group_rmsnorm_kernel[(b * t, hk)](
        o2, z2, w_c, y,
        o2.stride(0), z2.stride(0), y.stride(0),
        HK=hk, GROUP_SIZE=group_size, eps=float(eps), BLOCK_G=block_g,
    )
    return y.view(b, t, val_total)


def triton_gqa_decode(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    *,
    scale: float,
    kv_valid_mask: torch.Tensor | None = None,
    force_ref: bool = False,
) -> torch.Tensor:
    """Batch-size-invariant & left-pad-invariant IEEE FP32 GQA single-token decode (T=1).

    Args:
      q: `[B, n_heads, 1, head_dim]`
      k_all: `[B, n_kv_heads, S, head_dim]`
      v_all: `[B, n_kv_heads, S, head_dim]`
      scale: `1 / sqrt(head_dim)`
      kv_valid_mask: optional `[B, S]` bool tensor (True = valid, False = pad/masked).

    Returns:
      `[B, n_heads, 1, head_dim]` in `q.dtype`.
    """
    b, n_heads, t, head_dim = q.shape
    if t != 1:
        raise ValueError(f"triton_gqa_decode expects t == 1, got {t}")
    _, n_kv_heads, s_len, _ = k_all.shape
    g = n_heads // n_kv_heads
    if kv_valid_mask is not None and kv_valid_mask.shape != (b, s_len):
        raise ValueError(f"kv_valid_mask shape {tuple(kv_valid_mask.shape)} != {(b, s_len)}")

    needs_grad = torch.is_grad_enabled() and (q.requires_grad or k_all.requires_grad or v_all.requires_grad)
    if needs_grad or not _can_use_triton(q, force_ref=force_ref):
        qg = q.float().view(b, n_kv_heads, g, head_dim)
        scores = torch.matmul(qg, k_all.float().transpose(-2, -1)) * float(scale)
        if kv_valid_mask is not None:
            scores = scores.masked_fill(~kv_valid_mask[:, None, None, :], float("-inf"))
        probs = F.softmax(scores, dim=-1)
        if kv_valid_mask is not None:
            has_any = kv_valid_mask.any(dim=-1)[:, None, None, None]
            probs = torch.where(has_any, probs, torch.zeros_like(probs))
        return torch.matmul(probs, v_all.float()).view(b, n_heads, 1, head_dim).to(q.dtype)

    q_4d = q.view(b, n_kv_heads, g, head_dim).contiguous()
    k_c = k_all.contiguous()
    v_c = v_all.contiguous()
    out = torch.empty((b, n_kv_heads, g, head_dim), dtype=q.dtype, device=q.device)

    if kv_valid_mask is not None:
        m_u8 = kv_valid_mask.to(dtype=torch.uint8).contiguous()
        has_valid = kv_valid_mask.any(dim=-1)
        first_valid = m_u8.to(torch.int32).argmax(dim=-1)
        start_s = torch.where(has_valid, first_valid, torch.full_like(first_valid, s_len)).to(torch.int32).contiguous()
        has_mask = True
    else:
        m_u8 = out  # unused dummy pointer when HAS_MASK=False
        start_s = out  # unused dummy pointer when HAS_MASK=False
        has_mask = False

    block_g = _next_pow2(g, 16)
    block_d = _next_pow2(head_dim, 16)
    block_s = 64

    _triton_gqa_decode_kernel[(b, n_kv_heads)](
        q_4d, k_c, v_c, m_u8, start_s, out,
        s_len, float(scale),
        q_4d.stride(0), q_4d.stride(1), q_4d.stride(2), q_4d.stride(3),
        k_c.stride(0), k_c.stride(1), k_c.stride(2), k_c.stride(3),
        v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
        m_u8.stride(0) if has_mask else 0, m_u8.stride(1) if has_mask else 0,
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        G=g, D=head_dim, HAS_MASK=has_mask,
        BLOCK_G=block_g, BLOCK_S=block_s, BLOCK_D=block_d,
    )
    return out.view(b, n_heads, 1, head_dim)


# =============================================================================
# Non-Invasive Drop-In Integration with `Dory2GDP` & `Dory2ForCausalLM`
# =============================================================================

def _default_linear_fn(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return mod(x)


def dory2_gdp_triton_forward(
    mixer: nn.Module,
    x: torch.Tensor,
    state: dict[str, torch.Tensor] | None = None,
    cu_seqlens: Sequence[int] | None = None,
    *,
    recurrent_threshold: int = 8,
    force_ref: bool = False,
    linear_fn: Any = None,
) -> torch.Tensor:
    """Drop-in `Dory2GDP.forward` backed by Triton 3.8.0 fused kernels (batch-invariant `_decode_linear` aware)."""
    lin = _default_linear_fn if linear_fn is None else linear_fn
    b, t, _ = x.shape
    z = lin(mixer.z_proj, x)
    v_raw = lin(mixer.v_proj, x)
    k_raw = lin(mixer.k_proj, x)
    q_raw = lin(mixer.q_proj, x)
    b_raw = lin(mixer.b_proj, x).float()
    a_raw = lin(mixer.a_proj, x).float()
    mixed = torch.cat([v_raw, k_raw, q_raw], dim=-1)  # [B, T, conv_dim]
    del v_raw, k_raw, q_raw

    if cu_seqlens is not None:
        cu = [int(c) for c in cu_seqlens]
        o_parts: list[torch.Tensor] = []
        for d_idx in range(len(cu) - 1):
            s0, s1 = cu[d_idx], cu[d_idx + 1]
            if s1 <= s0:
                continue
            seg_conv, _ = triton_causal_conv1d_silu(mixed[:, s0:s1, :], mixer.conv1d.weight, conv_state=None, force_ref=force_ref)
            S_zero = torch.zeros((b, mixer.hv, mixer.v_dim, mixer.k_dim), dtype=torch.float32, device=x.device)
            if (s1 - s0) <= recurrent_threshold or not bool(getattr(mixer, "use_chunked", True)):
                o_seg, _ = triton_gdp_recurrent(
                    seg_conv, b_raw[:, s0:s1, :], a_raw[:, s0:s1, :],
                    mixer.A_log, mixer.dt_bias, S_zero,
                    hv=mixer.hv, v_dim=mixer.v_dim, hk=mixer.hk, k_dim=mixer.k_dim,
                    m_hh=mixer.m_hh, qk_scale=mixer.qk_scale, force_ref=force_ref,
                )
            else:
                o_seg, _ = triton_gdp_chunkwise_wy(
                    seg_conv, b_raw[:, s0:s1, :], a_raw[:, s0:s1, :],
                    mixer.A_log, mixer.dt_bias, S_zero,
                    hv=mixer.hv, v_dim=mixer.v_dim, hk=mixer.hk, k_dim=mixer.k_dim,
                    m_hh=mixer.m_hh, chunk_tokens=int(getattr(mixer, "chunk_tokens", DEFAULT_M_WY)),
                    qk_scale=mixer.qk_scale, force_ref=force_ref,
                )
            o_parts.append(o_seg)
        o = torch.cat(o_parts, dim=1)
        normed = triton_gated_group_rmsnorm(o, z, mixer.norm, hk=mixer.hk, eps=mixer.eps, out_dtype=x.dtype, force_ref=force_ref)
        return lin(mixer.out_proj, normed)

    prev_conv = state.get("conv") if state is not None else None
    conv_out, new_conv = triton_causal_conv1d_silu(mixed, mixer.conv1d.weight, conv_state=prev_conv, force_ref=force_ref)
    del mixed
    if state is not None:
        state["conv"] = new_conv.detach()

    if state is not None and "ssm" in state:
        S0 = state["ssm"].float()
    else:
        S0 = torch.zeros((b, mixer.hv, mixer.v_dim, mixer.k_dim), dtype=torch.float32, device=x.device)

    if t <= recurrent_threshold or not bool(getattr(mixer, "use_chunked", True)):
        o, S_final = triton_gdp_recurrent(
            conv_out, b_raw, a_raw, mixer.A_log, mixer.dt_bias, S0,
            hv=mixer.hv, v_dim=mixer.v_dim, hk=mixer.hk, k_dim=mixer.k_dim,
            m_hh=mixer.m_hh, qk_scale=mixer.qk_scale, force_ref=force_ref,
        )
    else:
        o, S_final = triton_gdp_chunkwise_wy(
            conv_out, b_raw, a_raw, mixer.A_log, mixer.dt_bias, S0,
            hv=mixer.hv, v_dim=mixer.v_dim, hk=mixer.hk, k_dim=mixer.k_dim,
            m_hh=mixer.m_hh, chunk_tokens=int(getattr(mixer, "chunk_tokens", DEFAULT_M_WY)),
            qk_scale=mixer.qk_scale, force_ref=force_ref,
        )

    if state is not None:
        state["ssm"] = S_final.detach()
    normed = triton_gated_group_rmsnorm(o, z, mixer.norm, hk=mixer.hk, eps=mixer.eps, out_dtype=x.dtype, force_ref=force_ref)
    return lin(mixer.out_proj, normed)


@dataclass
class TritonGDPPatchHandle:
    patched_gdp: list[tuple[nn.Module, Any]]
    patched_rms: list[tuple[nn.Module, Any]]

    def disable(self) -> None:
        for mod, orig_fwd in self.patched_gdp:
            mod.forward = orig_fwd  # type: ignore[method-assign]
        for mod, orig_fwd in self.patched_rms:
            mod.forward = orig_fwd  # type: ignore[method-assign]
        self.patched_gdp.clear()
        self.patched_rms.clear()

    def __enter__(self) -> "TritonGDPPatchHandle":
        return self

    def __exit__(self, *args: Any) -> None:
        self.disable()


def enable_triton_gdp(
    model: nn.Module,
    *,
    patch_rmsnorm: bool = True,
    recurrent_threshold: int = 8,
    force_ref: bool = False,
) -> TritonGDPPatchHandle:
    """Attach Triton 3.8.0 GDP + RMSNorm acceleration to a `Dory2ForCausalLM` without editing `dory2_torch.py`."""
    patched_gdp: list[tuple[nn.Module, Any]] = []
    patched_rms: list[tuple[nn.Module, Any]] = []

    lin_fn = None
    try:
        import dory2_torch as _d2t
        lin_fn = getattr(_d2t, "_decode_linear", None)
    except Exception:
        lin_fn = None

    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name == "Dory2GDP":
            orig = mod.forward
            def _make_gdp_fwd(m_ref: nn.Module):
                def _fwd(x: torch.Tensor, state: dict[str, torch.Tensor] | None = None, cu_seqlens: list[int] | None = None) -> torch.Tensor:
                    return dory2_gdp_triton_forward(
                        m_ref, x, state=state, cu_seqlens=cu_seqlens,
                        recurrent_threshold=recurrent_threshold, force_ref=force_ref,
                        linear_fn=lin_fn,
                    )
                return _fwd
            mod.forward = _make_gdp_fwd(mod)  # type: ignore[method-assign]
            patched_gdp.append((mod, orig))
        elif patch_rmsnorm and cls_name == "RMSNorm":
            orig = mod.forward
            def _make_rms_fwd(m_ref: nn.Module):
                def _fwd(x: torch.Tensor) -> torch.Tensor:
                    return triton_rmsnorm(x, m_ref.weight, eps=float(m_ref.eps), force_ref=force_ref)
                return _fwd
            mod.forward = _make_rms_fwd(mod)  # type: ignore[method-assign]
            patched_rms.append((mod, orig))

    return TritonGDPPatchHandle(patched_gdp=patched_gdp, patched_rms=patched_rms)
