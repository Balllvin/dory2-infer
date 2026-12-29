#!/usr/bin/env python3
"""Standalone pure-PyTorch Dory 2.0 4B implementation synced 1:1 with docs/MODEL_SPEC.md.

Loads `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` directly from safetensors shards
without requiring `vllm` or custom `trust_remote_code` registration. Supports:
  - Elastic `n_recurrent_loops` (1, 2, 3, 4) with exact sinusoidal conditioning
  - `per_loop` and `last_loop` full-attention KV caches (NoPE, no QK-norm, scale=1/sqrt(head_dim))
  - Always `per_loop` GDP recurrent state (M=3 Householder, conv_dim=11,264, group_norm=384)
  - Per-(physical_layer, loop_pass) residual capture callbacks for ablation / drafter taps
  - Optional KV fake-quant hooks for KV-aware QAD
  - Exact compact safetensors save/load
"""

from __future__ import annotations

import json
import math
import os
import shutil
import types
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

SOFTPLUS_THRESHOLD = 20.0
L2NORM_EPS = 1e-6
DEFAULT_GDP_CHUNK_TOKENS = 16
A_LOG_MAX = 20.0
LOG_G_MIN = -1e4
_SDPA_HAS_ENABLE_GQA: bool | None = None
_DECODE_LINEAR_PAD_M: int = 16
_TRITON_GDP_MOD: Any = False


def _get_triton_gdp_mod() -> Any:
    """Lazy import of `dory2_triton_gdp` (returns None if unavailable or Triton missing)."""
    global _TRITON_GDP_MOD
    if _TRITON_GDP_MOD is False:
        try:
            import dory2_triton_gdp as _tgdp
            _TRITON_GDP_MOD = _tgdp if bool(getattr(_tgdp, "HAS_TRITON", False)) else None
        except Exception:
            _TRITON_GDP_MOD = None
    return _TRITON_GDP_MOD


def _sdpa_supports_enable_gqa() -> bool:
    """One-time probe for native GQA support in F.scaled_dot_product_attention.

    `inspect.signature(F.scaled_dot_product_attention)` fails with ValueError on C++
    builtins in PyTorch 2.x, silently forcing an 8x KV `repeat_interleave` fallback.
    """
    global _SDPA_HAS_ENABLE_GQA
    if _SDPA_HAS_ENABLE_GQA is None:
        try:
            q_t = torch.zeros((1, 2, 1, 4), dtype=torch.float32)
            k_t = torch.zeros((1, 1, 1, 4), dtype=torch.float32)
            F.scaled_dot_product_attention(q_t, k_t, k_t, enable_gqa=True)
            _SDPA_HAS_ENABLE_GQA = True
        except Exception:
            _SDPA_HAS_ENABLE_GQA = False
    return _SDPA_HAS_ENABLE_GQA


def _decode_linear(mod: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """Batch-size-invariant linear projection for 1-token CUDA FP16/BF16 inference decode.

    On Turing/Ampere Tensor Cores, cuBLAS chooses different split-K / tile algorithms across
    small batch sizes (e.g. B=5 vs B=10 vs B=15 on wide MLP `down_proj` 10240->3072),
    causing ~2e-3..4e-3 FP16 drift per layer that flips greedy argmax across static vs
    dynamic-routed buckets and across dynamic `slice_cache` batch shrinking.
    Padding dim-0 in [1, 16) up to 16 forces one identical GEMM kernel across all B <= 16
    at ~0.2% latency overhead (same 16-row Tensor Core warp tile).
    """
    if (
        not torch.is_grad_enabled()
        and _DECODE_LINEAR_PAD_M > 1
        and x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and x.ndim == 3
        and x.shape[1] == 1
        and 0 < x.shape[0] < _DECODE_LINEAR_PAD_M
    ):
        b = x.shape[0]
        return mod(F.pad(x, (0, 0, 0, 0, 0, _DECODE_LINEAR_PAD_M - b)))[:b]
    return mod(x)


def _cond_linear(mod: nn.Linear, c: torch.Tensor) -> torch.Tensor:
    """Batch-size-invariant linear for 1D [C] and 3D [B, 1, C] loop-conditioning vectors."""
    if (
        not torch.is_grad_enabled()
        and _DECODE_LINEAR_PAD_M > 1
        and c.is_cuda
        and c.dtype in (torch.float16, torch.bfloat16)
    ):
        if c.ndim == 1:
            return _decode_linear(mod, c.view(1, 1, -1)).view(-1)
        if c.ndim == 3 and c.shape[1] == 1:
            return _decode_linear(mod, c)
    return mod(c)


def _is_tok_subseq(needle: Sequence[int], haystack: Sequence[int]) -> bool:
    m = len(needle)
    n = len(haystack)
    if m == 0 or m > n:
        return False
    first = needle[0]
    last = needle[-1]
    for i in range(n - m + 1):
        if haystack[i] == first and haystack[i + m - 1] == last:
            if list(haystack[i : i + m]) == list(needle):
                return True
    return False


def detect_genuine_repetition_loop(
    gen_ids: Sequence[int],
    prompt_ids: Sequence[int] = (),
    *,
    think_end_id: int | None = None,
) -> tuple[bool, str]:
    """Strict token-level genuine repetition-loop detector (zero false positives on code/CoT).

    Scans only the active segment (post-`</think>` once thinking closes) so drafting code
    in `<think>` and emitting the final answer after `</think>` never triggers a false stop.
    Never uses line/clause/digit-normalized text heuristics that false-positive on normal
    Python code (`def task_func`, `except Exception as e:`, `for ... in ...:`).

    Triggers ONLY on:
      1. Single-token spam: >= 48 consecutive identical tokens.
      2. Exact short periodic cycle (p in 2..63) repeating consecutively for >= max(48, 6*p)
         tokens (excluding prompt substrings).
      3. Exact medium block repeat (L in 64..127) repeating >= 3x back-to-back.
      4. Exact long block repeat (L in 128..1024) repeating >= 2x back-to-back.
      5. Non-contiguous exact 128-token block occurring >= 5 non-overlapping times in the
         last 8,192 tokens of the SAME segment (excluding prompt substrings).
    """
    seg = list(gen_ids)
    if think_end_id is not None:
        try:
            pos = seg.index(int(think_end_id))
            seg = seg[pos + 1 :]
        except ValueError:
            pass
    n = len(seg)
    if n < 48:
        return False, ""

    last_tok = seg[-1]
    run = 0
    for tok in reversed(seg[-64:]):
        if tok == last_tok:
            run += 1
        else:
            break
    if run >= 48:
        return True, f"tok_repeat:1x{run}"

    max_short_p = min(63, n // 6)
    for p in range(2, max_short_p + 1):
        need = max(6, (48 + p - 1) // p)
        if n < p * need:
            continue
        if seg[n - p - 1] != last_tok:
            continue
        unit = seg[n - p : n]
        if len(set(unit)) < 2:
            continue
        ok = True
        for r in range(2, need + 1):
            if seg[n - r * p : n - (r - 1) * p] != unit:
                ok = False
                break
        if ok:
            if not _is_tok_subseq(unit * 2, prompt_ids):
                return True, f"tok_cycle:{p}x{need}"

    if n >= 192:
        tail16 = seg[n - 16 : n]
        for L in range(64, min(127, n // 3) + 1):
            if seg[n - L - 1] == last_tok and seg[n - 2 * L - 1] == last_tok:
                if seg[n - L - 16 : n - L] == tail16:
                    blk = seg[n - L : n]
                    if seg[n - 2 * L : n - L] == blk and seg[n - 3 * L : n - 2 * L] == blk:
                        if not _is_tok_subseq(blk, prompt_ids):
                            return True, f"exact_block_repeat:L={L}x3"

    if n >= 256:
        tail16 = seg[n - 16 : n]
        for L in range(128, min(1024, n // 2) + 1):
            if seg[n - L - 1] == last_tok and seg[n - L - 16 : n - L] == tail16:
                if seg[n - L : n] == seg[n - 2 * L : n - L]:
                    blk128 = seg[n - 128 : n]
                    if not _is_tok_subseq(blk128, prompt_ids):
                        return True, f"exact_block_repeat:L={L}x2"

    if n >= 640:
        tail16 = seg[n - 16 : n]
        blk128 = seg[n - 128 : n]
        if not _is_tok_subseq(blk128, prompt_ids):
            hits = 1
            min_pos = max(0, n - 8192)
            pos = n - 256
            while pos >= min_pos:
                if seg[pos + 127] == last_tok and seg[pos + 112 : pos + 128] == tail16:
                    if seg[pos : pos + 128] == blk128:
                        hits += 1
                        if hits >= 5:
                            return True, "noncontig_block_repeat:L=128x5"
                        pos -= 128
                        continue
                pos -= 1

    return False, ""


def _apply_top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = F.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(probs, dim=-1)
    remove = cum_probs > float(top_p)
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    masked_sorted = sorted_logits.masked_fill(remove, float("-inf"))
    out = torch.full_like(logits, float("-inf"))
    out.scatter_(-1, sorted_idx, masked_sorted)
    return out


def _parse_cu_seqlens(
    cu_seqlens: torch.Tensor | Sequence[int],
    *,
    seq_len: int,
    batch_size: int,
) -> list[int]:
    if batch_size != 1:
        raise ValueError(f"1D cu_seqlens requires batch_size == 1 (packed varlen sequence), got batch_size={batch_size}")
    if isinstance(cu_seqlens, torch.Tensor):
        if cu_seqlens.ndim != 1:
            raise ValueError(f"cu_seqlens must be 1D, got shape {tuple(cu_seqlens.shape)}")
        cu = [int(x) for x in cu_seqlens.detach().cpu().tolist()]
    else:
        cu = [int(x) for x in cu_seqlens]
    if len(cu) < 2 or cu[0] != 0 or cu[-1] != seq_len:
        raise ValueError(f"Invalid cu_seqlens {cu}: must start at 0, end at seq_len={seq_len}, len >= 2")
    for i in range(len(cu) - 1):
        if cu[i] > cu[i + 1]:
            raise ValueError(f"cu_seqlens must be monotonically non-decreasing, got {cu}")
    return cu


def _build_cu_seqlens_attn_mask(cu_list: list[int], seq_len: int, device: torch.device) -> torch.Tensor:
    doc_ids = torch.empty((seq_len,), dtype=torch.long, device=device)
    for d_idx in range(len(cu_list) - 1):
        s0, s1 = cu_list[d_idx], cu_list[d_idx + 1]
        if s1 > s0:
            doc_ids[s0:s1] = d_idx
    same_doc = doc_ids[:, None] == doc_ids[None, :]
    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
    return (same_doc & causal)[None, None, :, :]


class _GDPChunkScanFn(torch.autograd.Function):
    """Exact inter-chunk recurrence for Gated DeltaProduct (WY representation).

    Uses the fused CUDA kernel in `dory2_fast_ops.cu` when available on GPU,
    with a pure-PyTorch chunk-level matmul fallback on CPU / non-CUDA devices.
    Saves only chunk-boundary states `S_hist` (NC tensors instead of T*M).
    """

    @staticmethod
    def forward(
        ctx: Any,
        U: torch.Tensor,      # [B, HV, NC, C, V]
        W: torch.Tensor,      # [B, HV, NC, C, K]
        K_dec: torch.Tensor,  # [B, HV, NC, C, K]
        g_end: torch.Tensor,  # [B, HV, NC]
        S0: torch.Tensor,     # [B, HV, V, K]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fast = None
        if U.is_cuda:
            try:
                from dory2_fast_ops import try_cuda_gdp_chunk_scan_fwd

                fast = try_cuda_gdp_chunk_scan_fwd(U, W, K_dec, g_end, S0)
            except Exception:
                fast = None
        if fast is not None:
            S_hist, Delta, S_final = fast
        else:
            b, hv, nc, c, v = U.shape
            k = W.shape[-1]
            S_hist = torch.empty((b, hv, nc, v, k), dtype=torch.float32, device=U.device)
            Delta = torch.empty((b, hv, nc, c, v), dtype=torch.float32, device=U.device)
            S = S0.float()
            for idx in range(nc):
                S_hist[:, :, idx] = S
                # [B, HV, C, K] @ [B, HV, K, V] -> [B, HV, C, V]
                d_c = U[:, :, idx] - torch.matmul(W[:, :, idx], S.transpose(-1, -2))
                Delta[:, :, idx] = d_c
                # [B, HV, V, C] @ [B, HV, C, K] -> [B, HV, V, K]
                S = g_end[:, :, idx].unsqueeze(-1).unsqueeze(-1) * S + torch.matmul(d_c.transpose(-1, -2), K_dec[:, :, idx])
            S_final = S

        ctx.save_for_backward(W, K_dec, g_end, S_hist, Delta)
        return S_hist, Delta, S_final

    @staticmethod
    def backward(
        ctx: Any,
        dS_hist: torch.Tensor | None,
        dDelta: torch.Tensor | None,
        dS_final: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        W, K_dec, g_end, S_hist, Delta = ctx.saved_tensors
        if dS_hist is None:
            dS_hist = torch.zeros_like(S_hist)
        if dDelta is None:
            dDelta = torch.zeros_like(Delta)
        if dS_final is None:
            dS_final = torch.zeros_like(S_hist[:, :, 0])

        fast = None
        if W.is_cuda:
            try:
                from dory2_fast_ops import try_cuda_gdp_chunk_scan_bwd

                fast = try_cuda_gdp_chunk_scan_bwd(W, K_dec, g_end, S_hist, Delta, dS_hist, dDelta, dS_final)
            except Exception:
                fast = None
        if fast is not None:
            return fast

        nc = W.shape[2]
        dU = torch.empty_like(Delta)
        dW = torch.empty_like(W)
        dK_dec = torch.empty_like(K_dec)
        dg_end = torch.empty_like(g_end)
        dS = dS_final.float()
        for idx in range(nc - 1, -1, -1):
            S_c = S_hist[:, :, idx]
            dg_end[:, :, idx] = (dS * S_c).sum(dim=(-1, -2))
            dDelta_tot = dDelta[:, :, idx] + torch.matmul(K_dec[:, :, idx], dS.transpose(-1, -2))
            dU[:, :, idx] = dDelta_tot
            dK_dec[:, :, idx] = torch.matmul(Delta[:, :, idx], dS)
            dW[:, :, idx] = -torch.matmul(dDelta_tot, S_c)
            dS = (
                dS_hist[:, :, idx]
                + g_end[:, :, idx].unsqueeze(-1).unsqueeze(-1) * dS
                - torch.matmul(dDelta_tot.transpose(-1, -2), W[:, :, idx])
            )
        return dU, dW, dK_dec, dg_end, dS


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, *, use_triton: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.use_triton = bool(use_triton)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_triton and x.is_cuda and not (torch.is_grad_enabled() and (x.requires_grad or self.weight.requires_grad)):
            tgdp = _get_triton_gdp_mod()
            if tgdp is not None:
                return tgdp.triton_rmsnorm(x, self.weight, eps=self.eps)
        xf = x.float()
        r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * r).to(x.dtype) * self.weight


class Dory2Attention(nn.Module):
    """NoPE GQA attention, zero QK-norm, zero bias, scale = 1/sqrt(head_dim)."""

    def __init__(self, cfg: Mapping[str, Any], layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        h = int(cfg["hidden_size"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(h, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(h, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, h, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: dict[str, torch.Tensor] | None = None,
        kv_hook: Callable[[int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        kv_overwrite: bool = False,
        kv_valid_mask: torch.Tensor | None = None,
        attn_mask_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = _decode_linear(self.q_proj, x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = _decode_linear(self.k_proj, x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = _decode_linear(self.v_proj, x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if kv_hook is not None:
            k, v = kv_hook(self.layer_idx, k, v)
        if kv_cache is not None:
            if kv_overwrite:
                # last_loop non-first loop: overwrite current chunk slots (matches ref_vllm/dory2.py:451-458)
                k_prev = kv_cache["k"][:, :, :-t, :] if kv_cache["k"].shape[2] > t else None
                v_prev = kv_cache["v"][:, :, :-t, :] if kv_cache["v"].shape[2] > t else None
                k_all = torch.cat([k_prev, k], dim=2) if k_prev is not None else k
                v_all = torch.cat([v_prev, v], dim=2) if v_prev is not None else v
            elif "k" in kv_cache:
                k_all = torch.cat([kv_cache["k"], k], dim=2)
                v_all = torch.cat([kv_cache["v"], v], dim=2)
            else:
                k_all, v_all = k, v
            kv_cache["k"] = k_all
            kv_cache["v"] = v_all
        else:
            k_all, v_all = k, v

        s_len = k_all.shape[2]
        # Batch-size-invariant & left-pad-invariant IEEE FP32 GQA decode for single-token inference (t == 1):
        # 1) On CUDA + Triton, fused `triton_gqa_decode` gives bit-exact (0.0 diff) parity across B=1..N
        #    and across any left-pad length, with 0B temporary FP32 KV copy and no 80M SDPA cliff.
        # 2) Fallback FP32 matmul path on CPU or when Triton is unavailable.
        if t == 1 and attn_mask_override is None and not torch.is_grad_enabled():
            if kv_valid_mask is not None and kv_valid_mask.shape != (b, s_len):
                raise ValueError(f"kv_valid_mask shape {tuple(kv_valid_mask.shape)} != {(b, s_len)}")
            if q.is_cuda:
                tgdp = _get_triton_gdp_mod()
                if tgdp is not None and hasattr(tgdp, "triton_gqa_decode"):
                    out = tgdp.triton_gqa_decode(q, k_all, v_all, scale=self.scale, kv_valid_mask=kv_valid_mask)
                    out = out.transpose(1, 2).contiguous().view(b, 1, self.n_heads * self.head_dim)
                    return _decode_linear(self.o_proj, out)
            if (b * self.n_kv_heads * s_len * self.head_dim) <= 80_000_000:
                g = self.n_heads // self.n_kv_heads
                qg = q.float().view(b, self.n_kv_heads, g, self.head_dim)
                scores = torch.matmul(qg, k_all.float().transpose(-2, -1)) * self.scale
                if kv_valid_mask is not None:
                    scores = scores.masked_fill(~kv_valid_mask[:, None, None, :], float("-inf"))
                probs = F.softmax(scores, dim=-1)
                out = torch.matmul(probs, v_all.float()).view(b, self.n_heads, 1, self.head_dim).to(x.dtype)
                out = out.transpose(1, 2).contiguous().view(b, 1, self.n_heads * self.head_dim)
                return _decode_linear(self.o_proj, out)

        use_native_gqa = False
        if self.n_kv_heads != self.n_heads:
            sm_ge_8 = (not q.is_cuda) or (torch.cuda.get_device_capability(q.device)[0] >= 8)
            use_native_gqa = _sdpa_supports_enable_gqa() and sm_ge_8
            if use_native_gqa:
                k_rep, v_rep = k_all, v_all
            else:
                rep = self.n_heads // self.n_kv_heads
                k_rep = k_all.repeat_interleave(rep, dim=1)
                v_rep = v_all.repeat_interleave(rep, dim=1)
        else:
            k_rep, v_rep = k_all, v_all

        sdpa_kw: dict[str, Any] = {"dropout_p": 0.0, "scale": self.scale}
        if use_native_gqa:
            sdpa_kw["enable_gqa"] = True

        if attn_mask_override is not None:
            out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask_override, is_causal=False, **sdpa_kw)
        elif kv_valid_mask is not None:
            if kv_valid_mask.shape != (b, s_len):
                raise ValueError(f"kv_valid_mask shape {tuple(kv_valid_mask.shape)} != {(b, s_len)}")
            key_mask = kv_valid_mask[:, None, None, :]
            if t > 1:
                causal = torch.tril(
                    torch.ones((t, s_len), dtype=torch.bool, device=q.device),
                    diagonal=s_len - t,
                )
                attn_mask = causal[None, None, :, :] & key_mask
            else:
                attn_mask = key_mask
            out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask, is_causal=False, **sdpa_kw)
        elif t > 1 and s_len == t:
            out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=None, is_causal=True, **sdpa_kw)
        elif t > 1 and s_len > t:
            attn_mask = torch.tril(
                torch.ones((t, s_len), dtype=torch.bool, device=q.device),
                diagonal=s_len - t,
            )
            out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask, is_causal=False, **sdpa_kw)
        else:
            out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=None, is_causal=False, **sdpa_kw)
        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        return _decode_linear(self.o_proj, out)


class Dory2MLP(nn.Module):
    """Squared-ReLU MLP: down_proj(relu(up_proj(x))^2), no gate, no bias."""

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        h = int(cfg["hidden_size"])
        inter = int(cfg["intermediate_size"])
        self.up_proj = nn.Linear(h, inter, bias=False)
        self.down_proj = nn.Linear(inter, h, bias=False)

    def _mlp_chunk(self, xs: torch.Tensor) -> torch.Tensor:
        h = _decode_linear(self.up_proj, xs)
        if h.dtype == torch.float16:
            # Guard against float16 overflow in ReLU^2 (max float16 = 65504 -> sqrt = 255.94).
            h = F.relu(h.float()).square().clamp(max=65504.0).to(torch.float16)
        else:
            h = F.relu(h).square()
        return _decode_linear(self.down_proj, h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > 2048 and x.is_cuda:
            parts: list[torch.Tensor] = []
            use_c = torch.is_grad_enabled() and x.requires_grad
            for s0 in range(0, x.shape[1], 2048):
                xs = x[:, s0 : s0 + 2048, :]
                if use_c:
                    parts.append(_grad_checkpoint(self._mlp_chunk, xs, use_reentrant=False))
                else:
                    parts.append(self._mlp_chunk(xs))
            return torch.cat(parts, dim=1)
        return self._mlp_chunk(x)


class Dory2GDP(nn.Module):
    """Gated DeltaProduct (M=3 Householder, conv_k=4, conv_dim=11,264, group_size=384)."""

    def __init__(self, cfg: Mapping[str, Any], layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        h = int(cfg["hidden_size"])
        self.hv = int(cfg["linear_num_value_heads"])
        self.v_dim = int(cfg["linear_value_head_dim"])
        self.hk = int(cfg["linear_num_key_heads"])
        self.k_dim = int(cfg["linear_key_head_dim"])
        self.m_hh = int(cfg.get("linear_num_householder", 3))
        self.conv_k = int(cfg.get("linear_conv_kernel_dim", 4))
        self.eps = float(cfg.get("rms_norm_eps", 1e-5))
        self.val_total = self.hv * self.v_dim      # 3072
        self.key_total = self.hk * self.k_dim      # 512
        self.conv_dim = self.m_hh * self.val_total + (self.m_hh + 1) * self.key_total  # 11264
        self.g_per_k = self.hv // self.hk          # 12
        self.group_size = self.val_total // self.hk  # 384
        self.qk_scale = self.k_dim ** -0.5         # 0.125

        self.z_proj = nn.Linear(h, self.val_total, bias=False)
        self.v_proj = nn.Linear(h, self.m_hh * self.val_total, bias=False)
        self.k_proj = nn.Linear(h, self.m_hh * self.key_total, bias=False)
        self.q_proj = nn.Linear(h, self.key_total, bias=False)
        self.b_proj = nn.Linear(h, self.m_hh * self.hv, bias=False)
        self.a_proj = nn.Linear(h, self.hv, bias=False)
        self.out_proj = nn.Linear(self.val_total, h, bias=False)

        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size=self.conv_k, groups=self.conv_dim, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.hv))
        self.A_log._no_weight_decay = True  # type: ignore[attr-defined]
        self.dt_bias = nn.Parameter(torch.zeros(self.hv))
        self.dt_bias._no_weight_decay = True  # type: ignore[attr-defined]
        self.norm = nn.Parameter(torch.ones(self.val_total))  # stored as mixer.norm.weight
        self.chunk_tokens = int(cfg.get("gdp_chunk_tokens", DEFAULT_GDP_CHUNK_TOKENS))
        self.use_chunked = True
        self.use_triton_gdp = bool(cfg.get("use_triton_gdp", True))

    def _prep_inputs(
        self,
        x: torch.Tensor,
        state: dict[str, torch.Tensor] | None = None,
        cu_seqlens: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        z = _decode_linear(self.z_proj, x)
        v_raw = _decode_linear(self.v_proj, x)
        k_raw = _decode_linear(self.k_proj, x)
        q_raw = _decode_linear(self.q_proj, x)
        b_raw = _decode_linear(self.b_proj, x).float()
        a_raw = _decode_linear(self.a_proj, x).float()

        mixed = torch.cat([v_raw, k_raw, q_raw], dim=-1).transpose(1, 2)  # [B, conv_dim, T]
        c_len = self.conv_k - 1
        if cu_seqlens is not None:
            conv_parts: list[torch.Tensor] = []
            for d_idx in range(len(cu_seqlens) - 1):
                s0, s1 = cu_seqlens[d_idx], cu_seqlens[d_idx + 1]
                if s1 <= s0:
                    continue
                seg = F.pad(mixed[:, :, s0:s1], (c_len, 0))
                conv_parts.append(F.silu(F.conv1d(seg, self.conv1d.weight, bias=None, groups=self.conv_dim)))
            conv_out = torch.cat(conv_parts, dim=-1).transpose(1, 2).float()
        else:
            if state is not None and "conv" in state:
                conv_in = torch.cat([state["conv"], mixed], dim=-1)
            else:
                conv_in = F.pad(mixed, (c_len, 0))
            if state is not None:
                state["conv"] = conv_in[:, :, -c_len:].detach()
            conv_out = F.silu(F.conv1d(conv_in, self.conv1d.weight, bias=None, groups=self.conv_dim)).transpose(1, 2).float()

        if state is not None and "ssm" in state:
            S0 = state["ssm"].float()
        else:
            S0 = torch.zeros((b, self.hv, self.v_dim, self.k_dim), dtype=torch.float32, device=x.device)
        return z, conv_out, b_raw, a_raw, S0

    def _finish_output(self, o: torch.Tensor, z: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        b, t, _ = o.shape
        y = o * F.silu(z.float())
        yg = y.view(b, t, self.hk, self.group_size)
        rstd = torch.rsqrt(yg.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (yg * rstd).reshape(b, t, self.val_total) * self.norm.float()
        return _decode_linear(self.out_proj, normed.to(out_dtype))

    def _forward_recurrent_core(
        self,
        conv_out: torch.Tensor,
        b_raw: torch.Tensor,
        a_raw: torch.Tensor,
        S0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = conv_out.shape
        S = S0
        a_log_exp = -torch.exp(self.A_log.float().clamp(max=A_LOG_MAX))  # [HV]
        dt_b = self.dt_bias.float()
        outs = []
        v_off_end = self.m_hh * self.val_total
        k_off_end = v_off_end + self.m_hh * self.key_total

        for tok in range(t):
            c_tok = conv_out[:, tok, :]  # [B, conv_dim]
            ax = a_raw[:, tok, :] + dt_b
            sp = torch.where(ax <= SOFTPLUS_THRESHOLD, torch.log1p(torch.exp(ax.clamp(max=SOFTPLUS_THRESHOLD))), ax)
            g = torch.exp((a_log_exp * sp).clamp(min=LOG_G_MIN))  # [B, HV]
            S = S * g.unsqueeze(-1).unsqueeze(-1)

            for s in range(self.m_hh):
                v_s = c_tok[:, s * self.val_total : (s + 1) * self.val_total].view(b, self.hv, self.v_dim)
                k_s = c_tok[:, v_off_end + s * self.key_total : v_off_end + (s + 1) * self.key_total].view(b, self.hk, self.k_dim)
                k_s = k_s / torch.sqrt((k_s * k_s).sum(dim=-1, keepdim=True) + L2NORM_EPS)
                k_s_rep = k_s.repeat_interleave(self.g_per_k, dim=1)  # [B, HV, K]
                beta_s = torch.sigmoid(b_raw[:, tok, s * self.hv : (s + 1) * self.hv]).unsqueeze(-1)  # [B, HV, 1]
                pred = torch.einsum("bhvk,bhk->bhv", S, k_s_rep)
                delta = (v_s - pred) * beta_s
                S = S + delta.unsqueeze(-1) * k_s_rep.unsqueeze(-2)

            q_t = c_tok[:, k_off_end:].view(b, self.hk, self.k_dim)
            q_t = q_t / torch.sqrt((q_t * q_t).sum(dim=-1, keepdim=True) + L2NORM_EPS) * self.qk_scale
            q_rep = q_t.repeat_interleave(self.g_per_k, dim=1)
            o_t = torch.einsum("bhvk,bhk->bhv", S, q_rep).reshape(b, self.val_total)
            outs.append(o_t)
            S = S.to(torch.float32)

        return torch.stack(outs, dim=1), S

    def _forward_recurrent_ref(
        self, x: torch.Tensor, state: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Exact reference token-by-token GDP loop (kept for numerical parity tests)."""
        z, conv_out, b_raw, a_raw, S0 = self._prep_inputs(x, state=state)
        o, S = self._forward_recurrent_core(conv_out, b_raw, a_raw, S0)
        if state is not None:
            state["ssm"] = S.detach()
        return self._finish_output(o, z, x.dtype)

    def _forward_chunked_core(
        self,
        conv_out: torch.Tensor,
        b_raw: torch.Tensor,
        a_raw: torch.Tensor,
        S0: torch.Tensor,
        *,
        chunk_tokens: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Chunkwise WY-representation Gated DeltaProduct forward + backward."""
        b, t, _ = conv_out.shape
        dev = conv_out.device
        m = self.m_hh
        ct = max(1, int(chunk_tokens if chunk_tokens is not None else self.chunk_tokens))
        ct = min(ct, t) if t < ct else ct
        v_off_end = m * self.val_total
        k_off_end = v_off_end + m * self.key_total

        v_all = conv_out[:, :, :v_off_end].view(b, t, m, self.hv, self.v_dim).permute(0, 3, 1, 2, 4)
        k_all = conv_out[:, :, v_off_end:k_off_end].view(b, t, m, self.hk, self.k_dim)
        k_all = k_all / torch.sqrt((k_all * k_all).sum(dim=-1, keepdim=True) + L2NORM_EPS)
        k_all = k_all.repeat_interleave(self.g_per_k, dim=3).permute(0, 3, 1, 2, 4)  # [B, HV, T, M, K]

        q_all = conv_out[:, :, k_off_end:].view(b, t, self.hk, self.k_dim)
        q_all = q_all / torch.sqrt((q_all * q_all).sum(dim=-1, keepdim=True) + L2NORM_EPS) * self.qk_scale
        q_all = q_all.repeat_interleave(self.g_per_k, dim=2).permute(0, 2, 1, 3)  # [B, HV, T, K]

        beta_all = torch.sigmoid(b_raw.view(b, t, m, self.hv)).permute(0, 3, 1, 2)  # [B, HV, T, M]

        ax = a_raw + self.dt_bias.float()
        sp = torch.where(ax <= SOFTPLUS_THRESHOLD, torch.log1p(torch.exp(ax.clamp(max=SOFTPLUS_THRESHOLD))), ax)
        log_g_tok = ((-torch.exp(self.A_log.float().clamp(max=A_LOG_MAX))) * sp).clamp(min=LOG_G_MIN).transpose(1, 2)  # [B, HV, T]
        if m > 1:
            log_g = torch.cat(
                [log_g_tok.unsqueeze(-1), torch.zeros((b, self.hv, t, m - 1), dtype=torch.float32, device=dev)],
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

        c_sub = ct * m
        V = v_all.reshape(b, self.hv, nc, c_sub, self.v_dim)
        K = k_all.reshape(b, self.hv, nc, c_sub, self.k_dim)
        Q = q_all.reshape(b, self.hv, nc, ct, self.k_dim)
        beta = beta_all.reshape(b, self.hv, nc, c_sub)
        lg = log_g.reshape(b, self.hv, nc, c_sub)

        G = lg.cumsum(dim=-1)  # [B, HV, NC, C], <= 0
        zero_s = torch.zeros((), dtype=torch.float32, device=dev)
        strict_lower = torch.tril(torch.ones((c_sub, c_sub), dtype=torch.bool, device=dev), diagonal=-1)
        diff_A = torch.where(strict_lower, G.unsqueeze(-1) - G.unsqueeze(-2), zero_s)
        decay_A = torch.where(strict_lower, torch.exp(diff_A), zero_s)
        A = beta.unsqueeze(-1) * decay_A * torch.matmul(K, K.transpose(-1, -2))
        L = torch.eye(c_sub, dtype=torch.float32, device=dev) + A

        exp_G = torch.exp(G)
        rhs = torch.cat([beta.unsqueeze(-1) * V, (beta * exp_G).unsqueeze(-1) * K], dim=-1)
        uw = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
        U = uw[..., : self.v_dim]
        W = uw[..., self.v_dim :]

        G_end = G[..., -1]
        g_end = torch.exp(G_end)
        K_dec = K * torch.exp(G_end.unsqueeze(-1) - G).unsqueeze(-1)

        S_hist, Delta, S_final = _GDPChunkScanFn.apply(U, W, K_dec, g_end, S0)

        end_idx = torch.arange(ct, device=dev) * m + (m - 1)
        G_tok = G.index_select(-1, end_idx)  # [B, HV, NC, ct]
        Q_dec = Q * torch.exp(G_tok).unsqueeze(-1)
        o_inter = torch.matmul(Q_dec, S_hist.transpose(-1, -2))

        attn_mask = torch.arange(c_sub, device=dev).unsqueeze(0) <= end_idx.unsqueeze(1)  # [ct, C]
        diff_M = torch.where(attn_mask, G_tok.unsqueeze(-1) - G.unsqueeze(-2), zero_s)
        decay_M = torch.where(attn_mask, torch.exp(diff_M), zero_s)
        M_attn = decay_M * torch.matmul(Q, K.transpose(-1, -2))
        o_intra = torch.matmul(M_attn, Delta)

        o = (o_inter + o_intra).reshape(b, self.hv, t_pad, self.v_dim)[:, :, :t, :]
        o = o.permute(0, 2, 1, 3).reshape(b, t, self.val_total)
        return o, S_final

    def forward(
        self,
        x: torch.Tensor,
        state: dict[str, torch.Tensor] | None = None,
        cu_seqlens: list[int] | None = None,
    ) -> torch.Tensor:
        if self.use_triton_gdp and x.is_cuda:
            tgdp = _get_triton_gdp_mod()
            if tgdp is not None:
                return tgdp.dory2_gdp_triton_forward(
                    self, x, state=state, cu_seqlens=cu_seqlens, linear_fn=_decode_linear
                )
        if cu_seqlens is not None:
            z, conv_out, b_raw, a_raw, _ = self._prep_inputs(x, state=None, cu_seqlens=cu_seqlens)
            b = x.shape[0]
            o_parts: list[torch.Tensor] = []
            for d_idx in range(len(cu_seqlens) - 1):
                s0, s1 = cu_seqlens[d_idx], cu_seqlens[d_idx + 1]
                if s1 <= s0:
                    continue
                S_zero = torch.zeros((b, self.hv, self.v_dim, self.k_dim), dtype=torch.float32, device=x.device)
                if (s1 - s0) == 1 or not self.use_chunked:
                    o_seg, _ = self._forward_recurrent_core(
                        conv_out[:, s0:s1, :], b_raw[:, s0:s1, :], a_raw[:, s0:s1, :], S_zero
                    )
                else:
                    o_seg, _ = self._forward_chunked_core(
                        conv_out[:, s0:s1, :], b_raw[:, s0:s1, :], a_raw[:, s0:s1, :], S_zero
                    )
                o_parts.append(o_seg)
            o = torch.cat(o_parts, dim=1)
            return self._finish_output(o, z, x.dtype)
        if x.shape[1] == 1 or not self.use_chunked:
            return self._forward_recurrent_ref(x, state=state)
        z, conv_out, b_raw, a_raw, S0 = self._prep_inputs(x, state=state)
        o, S_final = self._forward_chunked_core(conv_out, b_raw, a_raw, S0)
        if state is not None:
            state["ssm"] = S_final.detach()
        return self._finish_output(o, z, x.dtype)


class LoopConditioning(nn.Module):
    def __init__(self, hidden_size: int, cond_size: int, rank: int) -> None:
        super().__init__()
        self.gamma_head = nn.Linear(cond_size, hidden_size, bias=True)
        self.beta_head = nn.Linear(cond_size, hidden_size, bias=True)
        self.gate_head = nn.Linear(cond_size, hidden_size, bias=True)
        self.adapter_gate = nn.Linear(cond_size, rank, bias=True)
        self.down_proj = nn.Linear(hidden_size, rank, bias=False)
        self.up_proj = nn.Linear(rank, hidden_size, bias=False)

    def params_for(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            1.0 + _cond_linear(self.gamma_head, c),
            _cond_linear(self.beta_head, c),
            _cond_linear(self.adapter_gate, c),
            1.0 + _cond_linear(self.gate_head, c),
        )


class Dory2Layer(nn.Module):
    def __init__(self, cfg: Mapping[str, Any], layer_idx: int, ltype: str, conditioned: bool) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.ltype = ltype
        h = int(cfg["hidden_size"])
        self.norm = RMSNorm(h, float(cfg.get("rms_norm_eps", 1e-5)))
        if ltype == "linear_attention":
            self.mixer = Dory2GDP(cfg, layer_idx)
        elif ltype == "full_attention":
            self.mixer = Dory2Attention(cfg, layer_idx)
        else:
            self.mixer = Dory2MLP(cfg)
        self.loop_conditioning = (
            LoopConditioning(h, int(cfg["loop_conditioning_hidden_size"]), int(cfg["loop_adapter_rank"]))
            if conditioned
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        cond_vec: torch.Tensor | None = None,
        attn_cache: dict[str, torch.Tensor] | None = None,
        gdp_state: dict[str, torch.Tensor] | None = None,
        kv_hook: Callable[[int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        kv_overwrite: bool = False,
        kv_valid_mask: torch.Tensor | None = None,
        cu_seqlens: list[int] | None = None,
        attn_mask_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y = self.norm(x)
        gate: torch.Tensor | None = None
        if self.loop_conditioning is not None and cond_vec is not None:
            sc, sh, ag, gate = self.loop_conditioning.params_for(cond_vec)
            y = y * sc.to(y.dtype) + sh.to(y.dtype)
            y = y + _decode_linear(
                self.loop_conditioning.up_proj,
                _decode_linear(self.loop_conditioning.down_proj, y) * ag.to(y.dtype),
            )
        if self.ltype == "linear_attention":
            y = self.mixer(y, state=gdp_state, cu_seqlens=cu_seqlens)
        elif self.ltype == "full_attention":
            y = self.mixer(
                y,
                kv_cache=attn_cache,
                kv_hook=kv_hook,
                kv_overwrite=kv_overwrite,
                kv_valid_mask=kv_valid_mask,
                attn_mask_override=attn_mask_override,
            )
        else:
            y = self.mixer(y)
        if gate is not None:
            return x + y * gate.to(y.dtype)
        return x + y


class Dory2ForCausalLM(nn.Module):
    def __init__(self, cfg: Mapping[str, Any], *, use_triton_gdp: bool = True) -> None:
        super().__init__()
        self.cfg_dict = dict(cfg)
        self.config = types.SimpleNamespace(**cfg)
        h = int(cfg["hidden_size"])
        v = int(cfg["vocab_size"])
        c_dim = int(cfg["loop_conditioning_hidden_size"])
        n_in = int(cfg["n_input_layers"])
        n_rec = int(cfg["n_recurrent_layers"])
        n_out = int(cfg["n_output_layers"])
        self.n_in = n_in
        self.n_rec = n_rec
        self.n_out = n_out
        self.k_max = int(cfg.get("loop_conditioning_max_loops", 4))
        self.eps = float(cfg.get("rms_norm_eps", 1e-5))
        self.cond_dim = c_dim

        self.embed_tokens = nn.Embedding(v, h)
        self.lm_head = nn.Linear(h, v, bias=False)
        self.norm_f = RMSNorm(h, self.eps)
        self.layers = nn.ModuleList(
            [Dory2Layer(cfg, i, str(t), conditioned=(i >= n_in)) for i, t in enumerate(cfg["layer_types"])]
        )

        # model.loop_conditioner.mlp.{0,2}
        self.loop_conditioner_mlp = nn.Sequential(
            nn.Linear(2 * c_dim, c_dim, bias=True),
            nn.SiLU(),
            nn.Linear(c_dim, c_dim, bias=True),
        )
        # model.loop_seam.*
        self.seam_entry_norm = RMSNorm(h, self.eps)
        self.seam_entry_gamma = nn.Linear(c_dim, h, bias=True)
        self.seam_entry_beta = nn.Linear(c_dim, h, bias=True)
        self.seam_input_mix = nn.Linear(c_dim, h, bias=True)
        self.seam_exit_gate = nn.Linear(c_dim, h, bias=True)
        # model.state_update.*
        self.state_update_base_alpha_raw = nn.Parameter(torch.zeros(h))
        self.state_update_base_alpha_raw._no_weight_decay = True  # type: ignore[attr-defined]
        self.state_update_proj = nn.Linear(h, h, bias=True)
        self.gradient_checkpointing = False
        self.use_triton_gdp = bool(use_triton_gdp)
        self.set_triton_gdp(self.use_triton_gdp)

    def optimizer_param_groups(self, weight_decay: float = 0.01) -> list[dict[str, Any]]:
        """Split trainable params into decay / no-decay groups respecting `_no_weight_decay`."""
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if (
                p.ndim < 2
                or bool(getattr(p, "_no_weight_decay", False))
                or "norm" in name
                or "bias" in name
            ):
                no_decay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay, "weight_decay": float(weight_decay)},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = bool(enabled)

    def set_gdp_chunked(self, enabled: bool = True, chunk_tokens: int | None = None) -> None:
        for ly in self.layers:
            if ly.ltype == "linear_attention":
                ly.mixer.use_chunked = bool(enabled)
                if chunk_tokens is not None:
                    ly.mixer.chunk_tokens = max(1, int(chunk_tokens))

    def set_triton_gdp(self, enabled: bool = True, *, patch_rmsnorm: bool = True) -> None:
        self.use_triton_gdp = bool(enabled)
        for mod in self.modules():
            if isinstance(mod, Dory2GDP):
                mod.use_triton_gdp = bool(enabled)
            elif patch_rmsnorm and isinstance(mod, RMSNorm):
                mod.use_triton = bool(enabled)

    @staticmethod
    def _sin_emb(val: float, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        half = dim // 2
        i = torch.arange(half, device=device, dtype=torch.float32)
        freqs = torch.exp(-math.log(100.0) * i / float(half))
        args = float(val) * freqs * 100.0
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(dtype)

    def _cond_vec(self, k: int, t: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        prog = ((t + 1) / float(k)) if t < k else 1.0
        budg = min(k, self.k_max) / float(self.k_max)
        inp = torch.cat([self._sin_emb(prog, self.cond_dim, device, dtype), self._sin_emb(budg, self.cond_dim, device, dtype)], dim=-1)
        return self.loop_conditioner_mlp(inp.unsqueeze(0)).squeeze(0)

    def _cond_vec_mixed(
        self,
        ks: Sequence[int],
        ts: Sequence[int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build per-row conditioning tensor [B, 1, C] bit-identical to scalar `_cond_vec(k, t)`."""
        memo: dict[tuple[int, int], torch.Tensor] = {}
        rows: list[torch.Tensor] = []
        for ki, ti in zip(ks, ts):
            pair = (int(ki), int(ti))
            v = memo.get(pair)
            if v is None:
                v = self._cond_vec(pair[0], pair[1], device, dtype)
                memo[pair] = v
            rows.append(v)
        return torch.stack(rows, dim=0).unsqueeze(1)

    def new_cache(self) -> dict[str, Any]:
        return {"attn": {}, "gdp": {}, "kv_valid_mask": None}

    @staticmethod
    def stack_caches(
        caches: list[dict[str, Any]],
        *,
        n_loops_per_seq: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Stack per-prompt b=1 caches into a single batched cache with left-padded KV + kv_valid_mask.

        Supports both uniform-depth caches and mixed-depth prefix-descending caches where
        `n_loops_per_seq` is non-increasing (`k_0 >= k_1 >= ... >= k_{B-1}`). In mixed-depth
        mode, per-loop recurrent keys `(layer, t)` (`t >= 1`) are stacked strictly across the
        contiguous active prefix `0..m_t-1` (zero wasted VRAM on inactive slots).
        """
        if not caches:
            out_empty: dict[str, Any] = {"attn": {}, "gdp": {}, "kv_valid_mask": None, "kv_pad_lens": []}
            if n_loops_per_seq is not None:
                out_empty["n_loops_per_seq"] = []
            return out_empty
        b = len(caches)
        ks_list: list[int] | None = None
        if n_loops_per_seq is not None:
            ks_list = [int(v) for v in n_loops_per_seq]
            if len(ks_list) != b:
                raise ValueError(f"stack_caches n_loops_per_seq len {len(ks_list)} != caches len {b}")
            if any(ks_list[i] < ks_list[i + 1] for i in range(b - 1)):
                raise ValueError(
                    f"stack_caches requires n_loops_per_seq sorted non-increasing (descending), got {ks_list}"
                )

        for j, c in enumerate(caches):
            for key, d in c.get("gdp", {}).items():
                if int(d["ssm"].shape[0]) != 1:
                    raise ValueError(f"stack_caches expects b=1 caches, got batch={d['ssm'].shape[0]} at index {j} gdp[{key}]")
                break
            for key, d in c.get("attn", {}).items():
                if int(d["k"].shape[0]) != 1:
                    raise ValueError(f"stack_caches expects b=1 caches, got batch={d['k'].shape[0]} at index {j} attn[{key}]")
                break

        def _ordered_union_keys(kind: str) -> list[Any]:
            seen: set[Any] = set()
            ordered: list[Any] = []
            for c in caches:
                for key in c.get(kind, {}).keys():
                    if key not in seen:
                        seen.add(key)
                        ordered.append(key)
            return ordered

        def _prefix_count(kind: str, key: Any) -> int:
            m = 0
            while m < b and key in caches[m].get(kind, {}):
                m += 1
            for j in range(m, b):
                if key in caches[j].get(kind, {}):
                    raise ValueError(
                        f"Mixed-depth stack_caches requires caches ordered by non-increasing n_loops "
                        f"(key {kind}[{key}] missing at row {m} but present at row {j})."
                    )
            return m

        out_gdp: dict[Any, dict[str, torch.Tensor]] = {}
        for key in _ordered_union_keys("gdp"):
            m_k = _prefix_count("gdp", key)
            out_gdp[key] = {
                "conv": torch.cat([caches[j]["gdp"][key]["conv"] for j in range(m_k)], dim=0),
                "ssm": torch.cat([caches[j]["gdp"][key]["ssm"] for j in range(m_k)], dim=0),
            }

        out_attn: dict[Any, dict[str, torch.Tensor]] = {}
        attn_keys = _ordered_union_keys("attn")
        kv_valid_mask: torch.Tensor | None = None
        pad_lens: list[int] = [0] * b
        if attn_keys:
            # Find a key present in all B caches (e.g. prelude/coda/loop-0 full_attention) for prompt lengths.
            k0_key = next((key for key in attn_keys if _prefix_count("attn", key) == b), attn_keys[0])
            lens = [int(c["attn"][k0_key]["k"].shape[2]) for c in caches]
            l_max = max(lens)
            l_min = min(lens)
            pad_lens = [l_max - ln for ln in lens]
            dev = caches[0]["attn"][k0_key]["k"].device
            if l_min < l_max:
                kv_valid_mask = torch.zeros((b, l_max), dtype=torch.bool, device=dev)
                for j, pad in enumerate(pad_lens):
                    kv_valid_mask[j, pad:] = True
            for key in attn_keys:
                m_k = _prefix_count("attn", key)
                sample_k = caches[0]["attn"][key]["k"]
                sample_v = caches[0]["attn"][key]["v"]
                _, n_kv, _, h_dim = sample_k.shape
                if l_min == l_max:
                    out_attn[key] = {
                        "k": torch.cat([caches[j]["attn"][key]["k"] for j in range(m_k)], dim=0),
                        "v": torch.cat([caches[j]["attn"][key]["v"] for j in range(m_k)], dim=0),
                    }
                else:
                    k_buf = torch.zeros((m_k, n_kv, l_max, h_dim), dtype=sample_k.dtype, device=sample_k.device)
                    v_buf = torch.zeros((m_k, n_kv, l_max, h_dim), dtype=sample_v.dtype, device=sample_v.device)
                    for j in range(m_k):
                        pad = pad_lens[j]
                        k_buf[j, :, pad:, :] = caches[j]["attn"][key]["k"][0]
                        v_buf[j, :, pad:, :] = caches[j]["attn"][key]["v"][0]
                    out_attn[key] = {"k": k_buf, "v": v_buf}
        res: dict[str, Any] = {
            "attn": out_attn,
            "gdp": out_gdp,
            "kv_valid_mask": kv_valid_mask,
            "kv_pad_lens": pad_lens,
        }
        if ks_list is not None:
            res["n_loops_per_seq"] = ks_list
        return res

    @staticmethod
    def slice_cache(cache: dict[str, Any], active_indices: list[int]) -> dict[str, Any]:
        """Compact finished rows out of a batched cache and trim dead leading left-pad KV columns.

        Supports mixed-depth prefix-compacted caches: for per-loop keys with batch dim `m_k < B`,
        selects `[i for i in active_indices if i < m_k]` and drops keys whose active subset becomes
        empty (immediately reclaiming VRAM when all deeper-loop slots finish).
        """
        old_ks: list[int] | None = cache.get("n_loops_per_seq")
        if not active_indices:
            out_empty: dict[str, Any] = {"attn": {}, "gdp": {}, "kv_valid_mask": None, "kv_pad_lens": []}
            if old_ks is not None:
                out_empty["n_loops_per_seq"] = []
            return out_empty
        new_ks: list[int] | None = None
        if old_ks is not None:
            new_ks = [int(old_ks[i]) for i in active_indices]
            if any(new_ks[j] < new_ks[j + 1] for j in range(len(new_ks) - 1)):
                raise ValueError(
                    f"slice_cache on mixed-depth cache must preserve non-increasing n_loops order; "
                    f"active_indices={active_indices} yielded {new_ks}"
                )

        dev: torch.device | None = None
        for d in cache["gdp"].values():
            dev = d["ssm"].device
            break
        if dev is None:
            for d in cache["attn"].values():
                dev = d["k"].device
                break
        idx_t = torch.tensor(active_indices, dtype=torch.long, device=dev)
        sub_idx_cache: dict[int, torch.Tensor | None] = {}

        def _get_idx_t(cur_b: int) -> torch.Tensor | None:
            if cur_b in sub_idx_cache:
                return sub_idx_cache[cur_b]
            sub = [i for i in active_indices if i < cur_b]
            t_sub = torch.tensor(sub, dtype=torch.long, device=dev) if sub else None
            sub_idx_cache[cur_b] = t_sub
            return t_sub

        old_pads: list[int] = cache.get("kv_pad_lens") or []
        if old_pads:
            new_pads = [old_pads[i] for i in active_indices]
            trim = min(new_pads)
            new_pads = [p - trim for p in new_pads]
        else:
            new_pads = []
            trim = 0

        # Mutate layer-by-layer in place (popping each old tensor before slicing the next)
        # so compaction never holds 2x full KV+GDP caches in VRAM simultaneously.
        old_gdp = cache["gdp"]
        new_gdp: dict[Any, dict[str, torch.Tensor]] = {}
        for key in list(old_gdp.keys()):
            d = old_gdp.pop(key)
            conv_old = d.pop("conv")
            ssm_old = d.pop("ssm")
            cur_b = int(ssm_old.shape[0])
            k_idx = idx_t if all(i < cur_b for i in active_indices) else _get_idx_t(cur_b)
            if k_idx is None:
                del conv_old, ssm_old
                continue
            conv_s = conv_old.index_select(0, k_idx)
            del conv_old
            ssm_s = ssm_old.index_select(0, k_idx)
            del ssm_old
            new_gdp[key] = {"conv": conv_s, "ssm": ssm_s}

        old_attn = cache["attn"]
        new_attn: dict[Any, dict[str, torch.Tensor]] = {}
        for key in list(old_attn.keys()):
            d = old_attn.pop(key)
            k_old = d.pop("k")
            v_old = d.pop("v")
            cur_b = int(k_old.shape[0])
            k_idx = idx_t if all(i < cur_b for i in active_indices) else _get_idx_t(cur_b)
            if k_idx is None:
                del k_old, v_old
                continue
            k_s = k_old.index_select(0, k_idx)
            del k_old
            if trim > 0:
                k_s = k_s[:, :, trim:, :].contiguous()
            v_s = v_old.index_select(0, k_idx)
            del v_old
            if trim > 0:
                v_s = v_s[:, :, trim:, :].contiguous()
            new_attn[key] = {"k": k_s, "v": v_s}

        old_mask = cache.get("kv_valid_mask")
        if old_mask is None:
            new_mask = None
        elif new_pads and max(new_pads) == 0:
            new_mask = None
        else:
            new_mask = old_mask.index_select(0, idx_t)
            if trim > 0:
                new_mask = new_mask[:, trim:].contiguous()

        res: dict[str, Any] = {
            "attn": new_attn,
            "gdp": new_gdp,
            "kv_valid_mask": new_mask,
            "kv_pad_lens": new_pads,
        }
        if new_ks is not None:
            res["n_loops_per_seq"] = new_ks
        return res

    @staticmethod
    def concat_caches(cache_a: dict[str, Any], cache_b: dict[str, Any]) -> dict[str, Any]:
        """Merge two batched caches along dim 0, left-padding NoPE KV to max(S_a, S_b)."""
        a_empty = (not cache_a.get("gdp")) and (not cache_a.get("attn"))
        b_empty = (not cache_b.get("gdp")) and (not cache_b.get("attn"))
        if a_empty:
            return cache_b
        if b_empty:
            return cache_a

        # Merge layer-by-layer while popping old entries immediately to avoid 2x peak VRAM.
        out_gdp: dict[Any, dict[str, torch.Tensor]] = {}
        for key in list(cache_a["gdp"].keys()):
            da = cache_a["gdp"].pop(key)
            db = cache_b["gdp"].pop(key)
            ca, cb = da.pop("conv"), db.pop("conv")
            conv_cat = torch.cat([ca, cb], dim=0)
            del ca, cb
            sa, sb = da.pop("ssm"), db.pop("ssm")
            ssm_cat = torch.cat([sa, sb], dim=0)
            del sa, sb
            out_gdp[key] = {"conv": conv_cat, "ssm": ssm_cat}

        out_attn: dict[Any, dict[str, torch.Tensor]] = {}
        attn_keys = list(cache_a["attn"].keys())
        new_mask: torch.Tensor | None = None
        new_pads: list[int] = []
        if attn_keys:
            k0 = attn_keys[0]
            ka0 = cache_a["attn"][k0]["k"]
            kb0 = cache_b["attn"][k0]["k"]
            b_a, _, s_a, _ = ka0.shape
            b_b, _, s_b, _ = kb0.shape
            dev = ka0.device
            s_max = max(s_a, s_b)
            extra_a = s_max - s_a
            extra_b = s_max - s_b
            del ka0, kb0

            pads_a = list(cache_a.get("kv_pad_lens") or [0] * b_a)
            pads_b = list(cache_b.get("kv_pad_lens") or [0] * b_b)
            new_pads = [p + extra_a for p in pads_a] + [p + extra_b for p in pads_b]

            for key in attn_keys:
                da = cache_a["attn"].pop(key)
                db = cache_b["attn"].pop(key)
                ka, kb = da.pop("k"), db.pop("k")
                if extra_a > 0:
                    ka = F.pad(ka, (0, 0, extra_a, 0))
                if extra_b > 0:
                    kb = F.pad(kb, (0, 0, extra_b, 0))
                k_cat = torch.cat([ka, kb], dim=0)
                del ka, kb
                va, vb = da.pop("v"), db.pop("v")
                if extra_a > 0:
                    va = F.pad(va, (0, 0, extra_a, 0))
                if extra_b > 0:
                    vb = F.pad(vb, (0, 0, extra_b, 0))
                v_cat = torch.cat([va, vb], dim=0)
                del va, vb
                out_attn[key] = {"k": k_cat, "v": v_cat}

            mask_a = cache_a.get("kv_valid_mask")
            mask_b = cache_b.get("kv_valid_mask")
            if max(new_pads) == 0 and mask_a is None and mask_b is None:
                new_mask = None
            else:
                ma = torch.ones((b_a, s_a), dtype=torch.bool, device=dev) if mask_a is None else mask_a
                if extra_a > 0:
                    ma = torch.cat([torch.zeros((b_a, extra_a), dtype=torch.bool, device=dev), ma], dim=1)
                mb = torch.ones((b_b, s_b), dtype=torch.bool, device=dev) if mask_b is None else mask_b
                if extra_b > 0:
                    mb = torch.cat([torch.zeros((b_b, extra_b), dtype=torch.bool, device=dev), mb], dim=1)
                new_mask = torch.cat([ma, mb], dim=0)

        return {
            "attn": out_attn,
            "gdp": out_gdp,
            "kv_valid_mask": new_mask,
            "kv_pad_lens": new_pads,
        }

    def _run_input_block(
        self,
        x: torch.Tensor,
        *,
        cache: dict[str, Any] | None = None,
        residual_cb: Callable[[int, int, torch.Tensor], None] | None = None,
        kv_hook: Callable[[int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        kv_valid_mask: torch.Tensor | None = None,
        cu_seqlens: list[int] | None = None,
        attn_mask_override: torch.Tensor | None = None,
        use_ckpt: bool = False,
    ) -> torch.Tensor:
        for i in range(0, self.n_in):
            if use_ckpt:
                def _ly_in(h_arg: torch.Tensor, idx: int = i) -> torch.Tensor:
                    return self.layers[idx](
                        h_arg,
                        cond_vec=None,
                        kv_hook=kv_hook,
                        cu_seqlens=cu_seqlens,
                        attn_mask_override=attn_mask_override,
                    )

                x = _grad_checkpoint(_ly_in, x, use_reentrant=False)
            else:
                ac = cache["attn"].setdefault((i, 0), {}) if (cache is not None and self.layers[i].ltype == "full_attention") else None
                gs = cache["gdp"].setdefault((i, 0), {}) if (cache is not None and self.layers[i].ltype == "linear_attention") else None
                x = self.layers[i](
                    x,
                    cond_vec=None,
                    attn_cache=ac,
                    gdp_state=gs,
                    kv_hook=kv_hook,
                    kv_valid_mask=kv_valid_mask,
                    cu_seqlens=cu_seqlens,
                    attn_mask_override=attn_mask_override,
                )
            if residual_cb is not None:
                residual_cb(i, 0, x)
        return x

    def _run_recurrent_loop(
        self,
        state: torch.Tensor,
        h_in: torch.Tensor,
        k: int | Sequence[int],
        t: int,
        *,
        kv_mode: str = "per_loop",
        cache: dict[str, Any] | None = None,
        residual_cb: Callable[[int, int, torch.Tensor], None] | None = None,
        kv_hook: Callable[[int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        kv_valid_mask: torch.Tensor | None = None,
        cu_seqlens: list[int] | None = None,
        attn_mask_override: torch.Tensor | None = None,
        use_ckpt: bool = False,
    ) -> torch.Tensor:
        dev, dt = state.device, state.dtype
        if isinstance(k, int):
            c = self._cond_vec(k, t, dev, dt)
        else:
            ks_t = [int(v) for v in k]
            if len(set(ks_t)) == 1:
                c = self._cond_vec(ks_t[0], t, dev, dt)
            else:
                c = self._cond_vec_mixed(ks_t, [t] * len(ks_t), dev, dt)
        loop_input = state + h_in
        if t == 0:
            xr = loop_input
        else:
            e_sc = (1.0 + _cond_linear(self.seam_entry_gamma, c)).to(dt)
            e_sh = _cond_linear(self.seam_entry_beta, c).to(dt)
            i_mix = _cond_linear(self.seam_input_mix, c).to(dt)
            xr = e_sc * self.seam_entry_norm(loop_input) + e_sh + i_mix * h_in
        b_cur = int(state.shape[0])
        for i in range(self.n_in, self.n_in + self.n_rec):
            if use_ckpt:
                def _ly_rec(h_arg: torch.Tensor, c_arg: torch.Tensor, idx: int = i, ov: bool = (kv_mode == "last_loop" and t > 0)) -> torch.Tensor:
                    return self.layers[idx](
                        h_arg,
                        cond_vec=c_arg,
                        kv_hook=kv_hook,
                        kv_overwrite=ov,
                        cu_seqlens=cu_seqlens,
                        attn_mask_override=attn_mask_override,
                    )

                xr = _grad_checkpoint(_ly_rec, xr, c, use_reentrant=False)
            else:
                lkey = (i, t) if kv_mode == "per_loop" else (i, 0)
                ac = cache["attn"].setdefault(lkey, {}) if (cache is not None and self.layers[i].ltype == "full_attention") else None
                # Handle mixed-depth `last_loop` where shared `(i, 0)` holds full B rows while `t >= 1` updates prefix `[:b_cur]`.
                ac_partial_parent: dict[str, torch.Tensor] | None = None
                if ac is not None and "k" in ac and int(ac["k"].shape[0]) > b_cur:
                    ac_partial_parent = ac
                    ac = {"k": ac["k"][:b_cur], "v": ac["v"][:b_cur]}
                # GDP is ALWAYS per_loop per MODEL_SPEC.md!
                gs = cache["gdp"].setdefault((i, t), {}) if (cache is not None and self.layers[i].ltype == "linear_attention") else None
                xr = self.layers[i](
                    xr,
                    cond_vec=c,
                    attn_cache=ac,
                    gdp_state=gs,
                    kv_hook=kv_hook,
                    kv_overwrite=(kv_mode == "last_loop" and t > 0),
                    kv_valid_mask=kv_valid_mask,
                    cu_seqlens=cu_seqlens,
                    attn_mask_override=attn_mask_override,
                )
                if ac_partial_parent is not None and ac is not None:
                    ac_partial_parent["k"][:b_cur] = ac["k"]
                    ac_partial_parent["v"][:b_cur] = ac["v"]
            if residual_cb is not None:
                residual_cb(i, t, xr)
        alpha_base = F.softplus(self.state_update_base_alpha_raw.float()).to(dt)
        beta = torch.sigmoid(_decode_linear(self.state_update_proj, loop_input).float()).to(dt) * alpha_base
        exit_prior = 1.0 if t == 0 else 0.0
        exit_proj = _cond_linear(self.seam_exit_gate, c)
        exit_g = (exit_prior + exit_proj).to(dt)
        return state + exit_g * beta * (xr - state)

    def _run_output_block(
        self,
        xo: torch.Tensor,
        k: int | Sequence[int],
        *,
        cache: dict[str, Any] | None = None,
        residual_cb: Callable[[int, int, torch.Tensor], None] | None = None,
        kv_hook: Callable[[int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        kv_valid_mask: torch.Tensor | None = None,
        cu_seqlens: list[int] | None = None,
        attn_mask_override: torch.Tensor | None = None,
        use_ckpt: bool = False,
    ) -> torch.Tensor:
        if isinstance(k, int):
            c_out = self._cond_vec(k, k, xo.device, xo.dtype)
        else:
            ks_out = [int(v) for v in k]
            if len(set(ks_out)) == 1:
                c_out = self._cond_vec(ks_out[0], ks_out[0], xo.device, xo.dtype)
            else:
                c_out = self._cond_vec_mixed(ks_out, ks_out, xo.device, xo.dtype)
        for i in range(self.n_in + self.n_rec, len(self.layers)):
            if use_ckpt:
                def _ly_out(h_arg: torch.Tensor, c_arg: torch.Tensor, idx: int = i) -> torch.Tensor:
                    return self.layers[idx](
                        h_arg,
                        cond_vec=c_arg,
                        kv_hook=kv_hook,
                        cu_seqlens=cu_seqlens,
                        attn_mask_override=attn_mask_override,
                    )

                xo = _grad_checkpoint(_ly_out, xo, c_out, use_reentrant=False)
            else:
                ac = cache["attn"].setdefault((i, 0), {}) if (cache is not None and self.layers[i].ltype == "full_attention") else None
                gs = cache["gdp"].setdefault((i, 0), {}) if (cache is not None and self.layers[i].ltype == "linear_attention") else None
                xo = self.layers[i](
                    xo,
                    cond_vec=c_out,
                    attn_cache=ac,
                    gdp_state=gs,
                    kv_hook=kv_hook,
                    kv_valid_mask=kv_valid_mask,
                    cu_seqlens=cu_seqlens,
                    attn_mask_override=attn_mask_override,
                )
            if residual_cb is not None:
                residual_cb(i, 0, xo)
        return xo

    def prelude_is_frozen(self) -> bool:
        """Return True when `embed_tokens` and all Prelude layers `L0..L(n_in-1)` have zero trainable params."""
        if any(p.requires_grad for p in self.embed_tokens.parameters()):
            return False
        for i in range(0, self.n_in):
            if any(p.requires_grad for p in self.layers[i].parameters()):
                return False
        return True

    @torch.no_grad()
    def forward_prelude_h_in(
        self,
        input_ids: torch.Tensor,
        *,
        kv_hook: Callable[[int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        cu_seqlens: torch.Tensor | Sequence[int] | None = None,
        packed: bool = False,
    ) -> torch.Tensor:
        """Run frozen Prelude `L0..L(n_in-1)` under `torch.no_grad()` and return cached `h_in` (`h_13`)."""
        if packed and cu_seqlens is None:
            raise ValueError("packed=True requires explicit cu_seqlens")
        cu_list: list[int] | None = None
        attn_doc_mask: torch.Tensor | None = None
        if cu_seqlens is not None:
            b_sz, t_seq = input_ids.shape
            cu_list = _parse_cu_seqlens(cu_seqlens, seq_len=t_seq, batch_size=b_sz)
            attn_doc_mask = _build_cu_seqlens_attn_mask(cu_list, t_seq, input_ids.device)
        x = self.embed_tokens(input_ids)
        return self._run_input_block(
            x,
            cache=None,
            residual_cb=None,
            kv_hook=kv_hook,
            kv_valid_mask=None,
            cu_seqlens=cu_list,
            attn_mask_override=attn_doc_mask,
            use_ckpt=False,
        ).detach()

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        n_loops: int | Sequence[int] | torch.Tensor | None = None,
        kv_mode: str = "per_loop",
        cache: dict[str, Any] | None = None,
        residual_cb: Callable[[int, int, torch.Tensor], None] | None = None,
        kv_hook: Callable[[int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        grad_checkpoint: bool | None = None,
        cu_seqlens: torch.Tensor | Sequence[int] | None = None,
        packed: bool = False,
        h_in_cached: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if packed and cu_seqlens is None:
            raise ValueError(
                "packed=True requires explicit cu_seqlens to prevent cross-document SSM/conv1d/attention leakage."
            )
        b_sz, t_seq = int(input_ids.shape[0]), int(input_ids.shape[1])

        # Normalize scalar vs per-row mixed `n_loops`.
        ks_mixed: list[int] | None = None
        unperm_idx: torch.Tensor | None = None
        if n_loops is None:
            k_scalar = int(getattr(self.config, "n_recurrent_loops", 4))
        elif isinstance(n_loops, int):
            k_scalar = int(n_loops)
        elif isinstance(n_loops, torch.Tensor) and n_loops.ndim == 0:
            k_scalar = int(n_loops.item())
        else:
            ks_raw = [int(v) for v in (n_loops.tolist() if isinstance(n_loops, torch.Tensor) else n_loops)]
            if len(ks_raw) != b_sz:
                raise ValueError(f"n_loops sequence len {len(ks_raw)} != batch size {b_sz}")
            if any(v < 1 or v > self.k_max for v in ks_raw):
                raise ValueError(f"n_loops entries must be in [1, {self.k_max}], got {ks_raw}")
            if len(set(ks_raw)) == 1:
                k_scalar = ks_raw[0]
            else:
                k_scalar = max(ks_raw)
                is_desc = all(ks_raw[i] >= ks_raw[i + 1] for i in range(b_sz - 1))
                if not is_desc:
                    if cache is not None:
                        raise ValueError(
                            f"Mixed-depth cached forward requires n_loops sorted non-increasing (descending), got {ks_raw}"
                        )
                    order = sorted(range(b_sz), key=lambda i: ks_raw[i], reverse=True)
                    inv_order = [0] * b_sz
                    for new_pos, old_pos in enumerate(order):
                        inv_order[old_pos] = new_pos
                    perm_t = torch.tensor(order, dtype=torch.long, device=input_ids.device)
                    unperm_idx = torch.tensor(inv_order, dtype=torch.long, device=input_ids.device)
                    input_ids = input_ids.index_select(0, perm_t)
                    if h_in_cached is not None:
                        h_in_cached = h_in_cached.index_select(0, perm_t)
                    ks_mixed = [ks_raw[i] for i in order]
                else:
                    ks_mixed = ks_raw
                if cache is not None and cache.get("n_loops_per_seq") is not None:
                    if list(cache["n_loops_per_seq"]) != ks_mixed:
                        raise ValueError(
                            f"cache n_loops_per_seq {cache['n_loops_per_seq']} != forward n_loops {ks_mixed}"
                        )

        cu_list: list[int] | None = None
        attn_doc_mask: torch.Tensor | None = None
        if cu_seqlens is not None:
            if cache is not None:
                raise ValueError("cu_seqlens cannot be combined with incremental decode cache.")
            cu_list = _parse_cu_seqlens(cu_seqlens, seq_len=t_seq, batch_size=b_sz)
            attn_doc_mask = _build_cu_seqlens_attn_mask(cu_list, t_seq, input_ids.device)

        use_ckpt = self.gradient_checkpointing if grad_checkpoint is None else bool(grad_checkpoint)
        use_ckpt = use_ckpt and torch.is_grad_enabled() and (cache is None) and (residual_cb is None)

        kv_valid_mask: torch.Tensor | None = None
        if cache is not None and cache.get("kv_valid_mask") is not None:
            prev_mask = cache["kv_valid_mask"]
            if prev_mask.shape[0] != b_sz:
                raise ValueError(f"cache kv_valid_mask batch {prev_mask.shape[0]} != input_ids batch {b_sz}")
            kv_valid_mask = torch.cat(
                [prev_mask, torch.ones((b_sz, t_seq), dtype=torch.bool, device=prev_mask.device)],
                dim=1,
            )
            cache["kv_valid_mask"] = kv_valid_mask

        if h_in_cached is not None:
            h_in = h_in_cached
        elif cache is None and residual_cb is None and self.prelude_is_frozen():
            # Frozen Prelude L0..L(n_in-1): run strictly under torch.no_grad() to save 14 boundary tensors & 6.6-8.1% FLOPs!
            with torch.no_grad():
                x = self.embed_tokens(input_ids)
                h_in = self._run_input_block(
                    x,
                    cache=None,
                    residual_cb=None,
                    kv_hook=kv_hook,
                    kv_valid_mask=kv_valid_mask,
                    cu_seqlens=cu_list,
                    attn_mask_override=attn_doc_mask,
                    use_ckpt=False,
                ).detach()
        else:
            x = self.embed_tokens(input_ids)
            h_in = self._run_input_block(
                x,
                cache=cache,
                residual_cb=residual_cb,
                kv_hook=kv_hook,
                kv_valid_mask=kv_valid_mask,
                cu_seqlens=cu_list,
                attn_mask_override=attn_doc_mask,
                use_ckpt=use_ckpt,
            )

        state = h_in
        if ks_mixed is None:
            for t in range(k_scalar):
                state = self._run_recurrent_loop(
                    state,
                    h_in,
                    k_scalar,
                    t,
                    kv_mode=kv_mode,
                    cache=cache,
                    residual_cb=residual_cb,
                    kv_hook=kv_hook,
                    kv_valid_mask=kv_valid_mask,
                    cu_seqlens=cu_list,
                    attn_mask_override=attn_doc_mask,
                    use_ckpt=use_ckpt,
                )
            xo = self._run_output_block(
                state,
                k_scalar,
                cache=cache,
                residual_cb=residual_cb,
                kv_hook=kv_hook,
                kv_valid_mask=kv_valid_mask,
                cu_seqlens=cu_list,
                attn_mask_override=attn_doc_mask,
                use_ckpt=use_ckpt,
            )
        else:
            # Zero-Copy Prefix-Descending Single-Sweep Mixed-Depth Execution:
            # ks_mixed is sorted non-increasing, so rows with k > t are always contiguous prefix [:m_t].
            k_max_batch = ks_mixed[0]
            for t in range(k_max_batch):
                m_t = 0
                while m_t < b_sz and ks_mixed[m_t] > t:
                    m_t += 1
                if m_t == 0:
                    break
                ks_t = ks_mixed[:m_t]
                mask_t = kv_valid_mask[:m_t] if kv_valid_mask is not None else None
                next_prefix = self._run_recurrent_loop(
                    state[:m_t],
                    h_in[:m_t],
                    ks_t,
                    t,
                    kv_mode=kv_mode,
                    cache=cache,
                    residual_cb=residual_cb,
                    kv_hook=kv_hook,
                    kv_valid_mask=mask_t,
                    cu_seqlens=cu_list,
                    attn_mask_override=attn_doc_mask,
                    use_ckpt=use_ckpt,
                )
                if m_t == b_sz:
                    state = next_prefix
                else:
                    state = torch.cat([next_prefix, state[m_t:]], dim=0)
            xo = self._run_output_block(
                state,
                ks_mixed,
                cache=cache,
                residual_cb=residual_cb,
                kv_hook=kv_hook,
                kv_valid_mask=kv_valid_mask,
                cu_seqlens=cu_list,
                attn_mask_override=attn_doc_mask,
                use_ckpt=use_ckpt,
            )

        out = self.norm_f(xo)
        if unperm_idx is not None:
            out = out.index_select(0, unperm_idx)
        return out

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        n_loops: int | Sequence[int] | torch.Tensor | None = None,
        kv_mode: str = "per_loop",
        cache: dict[str, Any] | None = None,
        residual_cb: Callable[[int, int, torch.Tensor], None] | None = None,
        kv_hook: Callable[[int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        grad_checkpoint: bool | None = None,
        return_hidden: bool = False,
        cu_seqlens: torch.Tensor | Sequence[int] | None = None,
        packed: bool = False,
    ) -> torch.Tensor:
        hidden = self.forward_hidden(
            input_ids,
            n_loops=n_loops,
            kv_mode=kv_mode,
            cache=cache,
            residual_cb=residual_cb,
            kv_hook=kv_hook,
            grad_checkpoint=grad_checkpoint,
            cu_seqlens=cu_seqlens,
            packed=packed,
        )
        if return_hidden:
            return hidden
        return _decode_linear(self.lm_head, hidden)

    def chunked_cross_entropy(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        *,
        chunk_size: int = 1024,
        ignore_index: int = -100,
        shift_labels: bool = True,
    ) -> torch.Tensor:
        """Memory-bounded chunked cross-entropy over lm_head without [B, T, V] materialization."""
        if shift_labels and hidden_states.ndim == 3:
            h_flat = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
            y_flat = labels[:, 1:].reshape(-1)
        else:
            h_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            y_flat = labels.reshape(-1)

        n_tok = h_flat.shape[0]
        n_valid = (y_flat != ignore_index).sum()
        if n_tok == 0 or int(n_valid.item()) == 0:
            return (h_flat.sum() * 0.0).float()

        cs = max(1, int(chunk_size))
        total_loss = torch.zeros((), dtype=torch.float32, device=h_flat.device)
        use_ckpt = torch.is_grad_enabled()

        def _ce_slab(hc: torch.Tensor, yc: torch.Tensor) -> torch.Tensor:
            return F.cross_entropy(self.lm_head(hc).float(), yc, ignore_index=ignore_index, reduction="sum")

        for pos in range(0, n_tok, cs):
            end = min(n_tok, pos + cs)
            hc = h_flat[pos:end]
            yc = y_flat[pos:end]
            if not bool((yc != ignore_index).any().item()):
                continue
            slab = _grad_checkpoint(_ce_slab, hc, yc, use_reentrant=False) if use_ckpt else _ce_slab(hc, yc)
            total_loss = total_loss + slab
        return total_loss / n_valid.float()

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        *,
        n_loops: int | None = None,
        kv_mode: str = "per_loop",
        chunk_size: int = 1024,
        ignore_index: int = -100,
        grad_checkpoint: bool | None = None,
        kv_hook: Callable[[int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        cu_seqlens: torch.Tensor | Sequence[int] | None = None,
        packed: bool = False,
    ) -> torch.Tensor:
        hidden = self.forward_hidden(
            input_ids,
            n_loops=n_loops,
            kv_mode=kv_mode,
            grad_checkpoint=grad_checkpoint,
            kv_hook=kv_hook,
            cu_seqlens=cu_seqlens,
            packed=packed,
        )
        labels_eff = labels
        if cu_seqlens is not None:
            cu_list = _parse_cu_seqlens(cu_seqlens, seq_len=input_ids.shape[1], batch_size=input_ids.shape[0])
            if len(cu_list) > 2:
                labels_eff = labels.clone()
                for boundary in cu_list[1:-1]:
                    if 0 < boundary < labels_eff.shape[1]:
                        labels_eff[:, boundary] = ignore_index
        return self.chunked_cross_entropy(hidden, labels_eff, chunk_size=chunk_size, ignore_index=ignore_index, shift_labels=True)

    def chunked_kl_divergence(
        self,
        student_hidden: torch.Tensor,
        teacher_hidden: torch.Tensor,
        teacher_lm_head: nn.Linear,
        *,
        chunk_size: int = 1024,
    ) -> torch.Tensor:
        """Chunked forward KL(p_teacher || p_student) without materializing full [B, T, V] logits."""
        sh = student_hidden.reshape(-1, student_hidden.shape[-1])
        th = teacher_hidden.detach().reshape(-1, teacher_hidden.shape[-1])
        n_tok = sh.shape[0]
        if n_tok == 0:
            return (sh.sum() * 0.0).float()
        cs = max(1, int(chunk_size))
        total_kl = torch.zeros((), dtype=torch.float32, device=sh.device)
        use_ckpt = torch.is_grad_enabled()

        def _kl_slab(s_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                tp = F.log_softmax(teacher_lm_head(t_c).float(), dim=-1)
                pt = torch.exp(tp)
            sp = F.log_softmax(self.lm_head(s_c).float(), dim=-1)
            return (pt * (tp - sp)).sum(dim=-1).sum()

        for pos in range(0, n_tok, cs):
            end = min(n_tok, pos + cs)
            slab = _grad_checkpoint(_kl_slab, sh[pos:end], th[pos:end], use_reentrant=False) if use_ckpt else _kl_slab(sh[pos:end], th[pos:end])
            total_kl = total_kl + slab
        return total_kl / float(n_tok)

    def writer_module(self, layer_idx: int) -> nn.Linear:
        ly = self.layers[layer_idx]
        if ly.ltype == "linear_attention":
            return ly.mixer.out_proj
        if ly.ltype == "full_attention":
            return ly.mixer.o_proj
        return ly.mixer.down_proj

    def loop_conditioning_writer(self, layer_idx: int) -> nn.Linear | None:
        ly = self.layers[layer_idx]
        return ly.loop_conditioning.up_proj if ly.loop_conditioning is not None else None

    def hf_writer_key(self, layer_idx: int) -> str:
        ly = self.layers[layer_idx]
        leaf = "out_proj" if ly.ltype == "linear_attention" else ("o_proj" if ly.ltype == "full_attention" else "down_proj")
        return f"model.layers.{layer_idx}.mixer.{leaf}.weight"

    @torch.inference_mode()
    def generate_greedy_ids(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        n_loops: int = 4,
        kv_mode: str = "per_loop",
        eos_ids: tuple[int, ...] = (11, 2),
        stop_cb: Callable[[list[int]], bool] | None = None,
    ) -> list[int]:
        """Exact cached greedy decode (note: uses full prompt recompute fallback if last_loop kv overwrite differs)."""
        cache = self.new_cache()
        cur_ids = prompt_ids
        gen: list[int] = []
        for _ in range(max_new_tokens):
            if cache is not None:
                logits = self.forward(cur_ids if not gen else cur_ids[:, -1:], n_loops=n_loops, kv_mode=kv_mode, cache=cache)
            else:
                logits = self.forward(cur_ids, n_loops=n_loops, kv_mode=kv_mode, cache=None)
            nxt = int(logits[0, -1].argmax(dim=-1).item())
            gen.append(nxt)
            if nxt in eos_ids:
                break
            if stop_cb is not None and len(gen) >= 32 and len(gen) % 16 == 0 and stop_cb(gen):
                break
            nxt_t = torch.tensor([[nxt]], dtype=prompt_ids.dtype, device=prompt_ids.device)
            cur_ids = torch.cat([cur_ids, nxt_t], dim=1)
        return gen

    @torch.inference_mode()
    def generate_greedy_batch(
        self,
        prompt_ids_list: list[torch.Tensor],
        *,
        max_new_tokens_list: list[int] | int,
        n_loops: int = 4,
        kv_mode: str = "per_loop",
        eos_ids: tuple[int, ...] = (11, 2),
        stop_cb: Callable[[int, list[int]], bool] | None = None,
        stop_check_min: int = 32,
        stop_check_interval: int = 16,
        max_concurrent_streams: int | None = None,
        vram_guard_free_bytes: int = 8 * 1024**3,
        telemetry_out: dict[str, Any] | None = None,
        log_every: int = 512,
    ) -> list[list[int]]:
        """Exact continuous-batching greedy decode with unpadded b=1 prefill, dynamic slot refill, and VRAM guard."""
        import time

        t0 = time.monotonic()
        n = len(prompt_ids_list)
        if n == 0:
            if telemetry_out is not None:
                telemetry_out.update({
                    "max_concurrent_streams": 0,
                    "peak_active_streams": 0,
                    "refill_events": 0,
                    "vram_pause_events": 0,
                    "total_gen_tokens": 0,
                    "wall_s": 0.0,
                    "agg_tok_s": 0.0,
                })
            return []
        if isinstance(max_new_tokens_list, int):
            max_new_list = [int(max_new_tokens_list)] * n
        else:
            max_new_list = [int(m) for m in max_new_tokens_list]
            if len(max_new_list) != n:
                raise ValueError(f"len(max_new_tokens_list)={len(max_new_list)} != len(prompt_ids_list)={n}")

        eos_set = {int(x) for x in eos_ids}
        chk_min = max(1, int(stop_check_min))
        chk_int = max(1, int(stop_check_interval))
        max_conc = n if (max_concurrent_streams is None or int(max_concurrent_streams) <= 0) else min(n, int(max_concurrent_streams))
        refill_threshold = max(1, min(8, max_conc // 8))
        results: list[list[int]] = [[] for _ in range(n)]

        ref_t = next((p for p in prompt_ids_list if p.numel() > 0), prompt_ids_list[0])
        dev, id_dtype = ref_t.device, ref_t.dtype
        is_cuda = (dev.type == "cuda") and torch.cuda.is_available()
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        def _has_vram_headroom() -> bool:
            if not is_cuda or vram_guard_free_bytes <= 0:
                return True
            free_b, _ = torch.cuda.mem_get_info(dev)
            return int(free_b) >= int(vram_guard_free_bytes)

        pending_idx = 0
        batched_cache: dict[str, Any] | None = None
        active_orig: list[int] = []
        active_toks: list[int] = []
        peak_active = 0
        refill_events = 0
        vram_pause_events = 0
        vram_paused = False

        def _prefill_into_batch(target_slots: int) -> bool:
            nonlocal pending_idx, batched_cache, peak_active
            new_orig: list[int] = []
            new_caches: list[dict[str, Any]] = []
            new_toks: list[int] = []
            paused_now = False

            while pending_idx < n and (len(active_orig) + len(new_orig)) < target_slots:
                if (len(active_orig) + len(new_orig)) > 0 and not _has_vram_headroom():
                    paused_now = True
                    break
                orig_idx = pending_idx
                pending_idx += 1
                max_new = max_new_list[orig_idx]
                if max_new <= 0:
                    continue
                p_ids = prompt_ids_list[orig_idx]
                ids_2d = p_ids.unsqueeze(0) if p_ids.ndim == 1 else p_ids
                c_i = self.new_cache()
                logits_i = self.forward(ids_2d, n_loops=n_loops, kv_mode=kv_mode, cache=c_i)
                nxt = int(logits_i[0, -1].argmax(dim=-1).item())
                gen = results[orig_idx]
                gen.append(nxt)
                finished = (nxt in eos_set) or (len(gen) >= max_new)
                if (
                    not finished
                    and stop_cb is not None
                    and len(gen) >= chk_min
                    and len(gen) % chk_int == 0
                    and stop_cb(orig_idx, gen)
                ):
                    finished = True
                if not finished:
                    new_orig.append(orig_idx)
                    new_caches.append(c_i)
                    new_toks.append(nxt)

            if new_caches:
                stacked_new = self.stack_caches(new_caches)
                del new_caches
                if batched_cache is None:
                    batched_cache = stacked_new
                else:
                    batched_cache = self.concat_caches(batched_cache, stacked_new)
                active_orig.extend(new_orig)
                active_toks.extend(new_toks)
                peak_active = max(peak_active, len(active_orig))
            return paused_now

        # Initial fill up to max_conc concurrent streams (VRAM-guarded on CUDA)
        vram_paused = _prefill_into_batch(max_conc)
        if vram_paused:
            vram_pause_events += 1

        decode_step = 0
        while active_orig or pending_idx < n:
            if not active_orig:
                if vram_paused and is_cuda:
                    torch.cuda.empty_cache()
                prev_len = len(active_orig)
                vram_paused = _prefill_into_batch(max_conc)
                if len(active_orig) > prev_len:
                    refill_events += 1
                if vram_paused:
                    vram_pause_events += 1
                if not active_orig:
                    break

            step_ids = torch.tensor(active_toks, dtype=id_dtype, device=dev).unsqueeze(1)
            logits = self.forward(step_ids, n_loops=n_loops, kv_mode=kv_mode, cache=batched_cache)
            next_toks = logits[:, -1, :].argmax(dim=-1).tolist()
            decode_step += 1
            if log_every > 0 and decode_step % int(log_every) == 0:
                dt_now = max(1e-6, time.monotonic() - t0)
                cur_gen = sum(len(g) for g in results)
                kv_s = 0
                if batched_cache and batched_cache.get("attn"):
                    kv_s = int(next(iter(batched_cache["attn"].values()))["k"].shape[2])
                print(
                    f"[batch] step={decode_step} active={len(active_orig)} pending={n - pending_idx} "
                    f"kv_s={kv_s} gen_toks={cur_gen:,} agg_tok_s={cur_gen / dt_now:.1f}",
                    flush=True,
                )

            keep_local: list[int] = []
            keep_orig: list[int] = []
            keep_toks: list[int] = []
            for local_j, (orig_idx, nxt_val) in enumerate(zip(active_orig, next_toks)):
                nxt = int(nxt_val)
                gen = results[orig_idx]
                gen.append(nxt)
                finished = (nxt in eos_set) or (len(gen) >= max_new_list[orig_idx])
                if (
                    not finished
                    and stop_cb is not None
                    and len(gen) >= chk_min
                    and len(gen) % chk_int == 0
                    and stop_cb(orig_idx, gen)
                ):
                    finished = True
                if not finished:
                    keep_local.append(local_j)
                    keep_orig.append(orig_idx)
                    keep_toks.append(nxt)

            freed_rows = len(active_orig) - len(keep_local)
            if not keep_orig:
                batched_cache = None
                active_orig = []
                active_toks = []
                if vram_paused and is_cuda:
                    torch.cuda.empty_cache()
            else:
                if freed_rows > 0:
                    batched_cache = self.slice_cache(batched_cache, keep_local)
                    active_orig = keep_orig
                    if vram_paused and is_cuda:
                        torch.cuda.empty_cache()
                active_toks = keep_toks

            if pending_idx < n:
                open_slots = max_conc - len(active_orig)
                cur_kv_s = (
                    int(next(iter(batched_cache["attn"].values()))["k"].shape[2])
                    if (batched_cache and batched_cache.get("attn"))
                    else 0
                )
                # Avoid left-padding fresh short prompts into a >2048-col long-tail batch
                allow_refill = (len(active_orig) == 0) or (open_slots >= refill_threshold and cur_kv_s <= 2048)
                if allow_refill:
                    prev_len = len(active_orig)
                    vram_paused = _prefill_into_batch(max_conc)
                    if len(active_orig) > prev_len:
                        refill_events += 1
                    if vram_paused:
                        vram_pause_events += 1

        if telemetry_out is not None:
            dt = max(1e-6, time.monotonic() - t0)
            tot_toks = sum(len(g) for g in results)
            telemetry_out.update({
                "max_concurrent_streams": max_conc,
                "peak_active_streams": peak_active,
                "refill_events": refill_events,
                "vram_pause_events": vram_pause_events,
                "total_gen_tokens": tot_toks,
                "wall_s": round(dt, 3),
                "agg_tok_s": round(tot_toks / dt, 2),
            })

        return results

    @torch.inference_mode()
    def generate_sample_batch(
        self,
        prompt_ids_list: list[torch.Tensor],
        *,
        max_new_tokens_list: list[int] | int,
        n_loops: int = 4,
        kv_mode: str = "per_loop",
        eos_ids: tuple[int, ...] = (11, 2),
        stop_cb: Callable[[int, list[int]], bool] | None = None,
        stop_check_min: int = 32,
        stop_check_interval: int = 16,
        temperature: float = 1.0,
        top_p: float = 1.0,
        return_logprobs: bool = True,
        seed: int | None = None,
        max_concurrent_streams: int | None = None,
        vram_guard_free_bytes: int = 8 * 1024**3,
        telemetry_out: dict[str, Any] | None = None,
        log_every: int = 512,
    ) -> tuple[list[list[int]], list[list[float]]] | list[list[int]]:
        """Continuous-batching stochastic decode returning exact decode-time post-temp TITO logprobs."""
        import time

        if float(temperature) <= 0.0:
            raise ValueError(f"temperature must be > 0 for stochastic sampling, got {temperature}")
        if not (0.0 < float(top_p) <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")

        t0 = time.monotonic()
        n = len(prompt_ids_list)
        if n == 0:
            if telemetry_out is not None:
                telemetry_out.update({
                    "max_concurrent_streams": 0,
                    "peak_active_streams": 0,
                    "refill_events": 0,
                    "vram_pause_events": 0,
                    "total_gen_tokens": 0,
                    "wall_s": 0.0,
                    "agg_tok_s": 0.0,
                })
            return ([], []) if return_logprobs else []
        if isinstance(max_new_tokens_list, int):
            max_new_list = [int(max_new_tokens_list)] * n
        else:
            max_new_list = [int(m) for m in max_new_tokens_list]
            if len(max_new_list) != n:
                raise ValueError(f"len(max_new_tokens_list)={len(max_new_list)} != len(prompt_ids_list)={n}")

        eos_set = {int(x) for x in eos_ids}
        chk_min = max(1, int(stop_check_min))
        chk_int = max(1, int(stop_check_interval))
        temp_f = float(temperature)
        top_p_f = float(top_p)
        max_conc = n if (max_concurrent_streams is None or int(max_concurrent_streams) <= 0) else min(n, int(max_concurrent_streams))
        refill_threshold = max(1, min(8, max_conc // 8))
        results: list[list[int]] = [[] for _ in range(n)]
        logprobs_out: list[list[float]] = [[] for _ in range(n)]

        base_seed = int(seed) if seed is not None else int(torch.randint(0, 2**31 - 1, (1,)).item())
        rngs = [torch.Generator(device="cpu").manual_seed(base_seed + i * 1009) for i in range(n)]

        ref_t = next((p for p in prompt_ids_list if p.numel() > 0), prompt_ids_list[0])
        dev, id_dtype = ref_t.device, ref_t.dtype
        is_cuda = (dev.type == "cuda") and torch.cuda.is_available()
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        def _has_vram_headroom() -> bool:
            if not is_cuda or vram_guard_free_bytes <= 0:
                return True
            free_b, _ = torch.cuda.mem_get_info(dev)
            return int(free_b) >= int(vram_guard_free_bytes)

        def _sample_row(logits_1d: torch.Tensor, orig_idx: int) -> tuple[int, float]:
            scaled = logits_1d.float() / temp_f
            filtered = _apply_top_p_filter(scaled, top_p_f)
            lp = F.log_softmax(filtered, dim=-1)
            probs = torch.exp(lp).cpu()
            nxt = int(torch.multinomial(probs, num_samples=1, generator=rngs[orig_idx]).item())
            return nxt, float(lp[nxt].item())

        pending_idx = 0
        batched_cache: dict[str, Any] | None = None
        active_orig: list[int] = []
        active_toks: list[int] = []
        peak_active = 0
        refill_events = 0
        vram_pause_events = 0
        vram_paused = False

        def _prefill_into_batch(target_slots: int) -> bool:
            nonlocal pending_idx, batched_cache, peak_active
            new_orig: list[int] = []
            new_caches: list[dict[str, Any]] = []
            new_toks: list[int] = []
            paused_now = False

            while pending_idx < n and (len(active_orig) + len(new_orig)) < target_slots:
                if (len(active_orig) + len(new_orig)) > 0 and not _has_vram_headroom():
                    paused_now = True
                    break
                orig_idx = pending_idx
                pending_idx += 1
                max_new = max_new_list[orig_idx]
                if max_new <= 0:
                    continue
                p_ids = prompt_ids_list[orig_idx]
                ids_2d = p_ids.unsqueeze(0) if p_ids.ndim == 1 else p_ids
                c_i = self.new_cache()
                logits_i = self.forward(ids_2d, n_loops=n_loops, kv_mode=kv_mode, cache=c_i)
                nxt, tok_lp = _sample_row(logits_i[0, -1], orig_idx)
                gen = results[orig_idx]
                gen.append(nxt)
                logprobs_out[orig_idx].append(tok_lp)
                finished = (nxt in eos_set) or (len(gen) >= max_new)
                if (
                    not finished
                    and stop_cb is not None
                    and len(gen) >= chk_min
                    and len(gen) % chk_int == 0
                    and stop_cb(orig_idx, gen)
                ):
                    finished = True
                if not finished:
                    new_orig.append(orig_idx)
                    new_caches.append(c_i)
                    new_toks.append(nxt)

            if new_caches:
                stacked_new = self.stack_caches(new_caches)
                del new_caches
                if batched_cache is None:
                    batched_cache = stacked_new
                else:
                    batched_cache = self.concat_caches(batched_cache, stacked_new)
                active_orig.extend(new_orig)
                active_toks.extend(new_toks)
                peak_active = max(peak_active, len(active_orig))
            return paused_now

        vram_paused = _prefill_into_batch(max_conc)
        if vram_paused:
            vram_pause_events += 1

        decode_step = 0
        while active_orig or pending_idx < n:
            if not active_orig:
                if vram_paused and is_cuda:
                    torch.cuda.empty_cache()
                prev_len = len(active_orig)
                vram_paused = _prefill_into_batch(max_conc)
                if len(active_orig) > prev_len:
                    refill_events += 1
                if vram_paused:
                    vram_pause_events += 1
                if not active_orig:
                    break

            step_ids = torch.tensor(active_toks, dtype=id_dtype, device=dev).unsqueeze(1)
            logits = self.forward(step_ids, n_loops=n_loops, kv_mode=kv_mode, cache=batched_cache)
            step_logits = logits[:, -1, :].float()
            scaled_b = step_logits / temp_f
            filtered_b = _apply_top_p_filter(scaled_b, top_p_f)
            lp_b = F.log_softmax(filtered_b, dim=-1)
            probs_b = torch.exp(lp_b).cpu()
            decode_step += 1
            if log_every > 0 and decode_step % int(log_every) == 0:
                dt_now = max(1e-6, time.monotonic() - t0)
                cur_gen = sum(len(g) for g in results)
                kv_s = 0
                if batched_cache and batched_cache.get("attn"):
                    kv_s = int(next(iter(batched_cache["attn"].values()))["k"].shape[2])
                print(
                    f"[sample-batch] step={decode_step} active={len(active_orig)} pending={n - pending_idx} "
                    f"kv_s={kv_s} gen_toks={cur_gen:,} agg_tok_s={cur_gen / dt_now:.1f}",
                    flush=True,
                )

            keep_local: list[int] = []
            keep_orig: list[int] = []
            keep_toks: list[int] = []
            for local_j, orig_idx in enumerate(active_orig):
                nxt = int(torch.multinomial(probs_b[local_j], num_samples=1, generator=rngs[orig_idx]).item())
                tok_lp = float(lp_b[local_j, nxt].item())
                gen = results[orig_idx]
                gen.append(nxt)
                logprobs_out[orig_idx].append(tok_lp)
                finished = (nxt in eos_set) or (len(gen) >= max_new_list[orig_idx])
                if (
                    not finished
                    and stop_cb is not None
                    and len(gen) >= chk_min
                    and len(gen) % chk_int == 0
                    and stop_cb(orig_idx, gen)
                ):
                    finished = True
                if not finished:
                    keep_local.append(local_j)
                    keep_orig.append(orig_idx)
                    keep_toks.append(nxt)

            freed_rows = len(active_orig) - len(keep_local)
            if not keep_orig:
                batched_cache = None
                active_orig = []
                active_toks = []
                if vram_paused and is_cuda:
                    torch.cuda.empty_cache()
            else:
                if freed_rows > 0:
                    batched_cache = self.slice_cache(batched_cache, keep_local)
                    active_orig = keep_orig
                    if vram_paused and is_cuda:
                        torch.cuda.empty_cache()
                active_toks = keep_toks

            if pending_idx < n:
                open_slots = max_conc - len(active_orig)
                cur_kv_s = (
                    int(next(iter(batched_cache["attn"].values()))["k"].shape[2])
                    if (batched_cache and batched_cache.get("attn"))
                    else 0
                )
                allow_refill = (len(active_orig) == 0) or (open_slots >= refill_threshold and cur_kv_s <= 2048)
                if allow_refill:
                    prev_len = len(active_orig)
                    vram_paused = _prefill_into_batch(max_conc)
                    if len(active_orig) > prev_len:
                        refill_events += 1
                    if vram_paused:
                        vram_pause_events += 1

        if telemetry_out is not None:
            dt = max(1e-6, time.monotonic() - t0)
            tot_toks = sum(len(g) for g in results)
            telemetry_out.update({
                "max_concurrent_streams": max_conc,
                "peak_active_streams": peak_active,
                "refill_events": refill_events,
                "vram_pause_events": vram_pause_events,
                "total_gen_tokens": tot_toks,
                "wall_s": round(dt, 3),
                "agg_tok_s": round(tot_toks / dt, 2),
            })

        return (results, logprobs_out) if return_logprobs else results

    @classmethod
    def _map_hf_key(cls, k: str) -> str:
        if k == "model.embed_tokens.weight":
            return "embed_tokens.weight"
        if k == "model.norm_f.weight":
            return "norm_f.weight"
        if k == "lm_head.weight":
            return "lm_head.weight"
        if k.startswith("model.loop_conditioner.mlp."):
            return "loop_conditioner_mlp." + k[len("model.loop_conditioner.mlp.") :]
        if k.startswith("model.loop_seam."):
            return "seam_" + k[len("model.loop_seam.") :]
        if k.startswith("model.state_update."):
            return "state_update_" + k[len("model.state_update.") :]
        if k.startswith("model.layers."):
            rest = k[len("model.layers.") :]
            if rest.endswith(".mixer.norm.weight"):
                return "layers." + rest.replace(".mixer.norm.weight", ".mixer.norm")
            return "layers." + rest
        return k

    @classmethod
    def from_pretrained_safetensors(cls, model_dir: str | Path, *, dtype: torch.dtype = torch.bfloat16, device: str | torch.device = "cpu", use_triton_gdp: bool = True) -> "Dory2ForCausalLM":
        from safetensors import safe_open

        mdir = Path(model_dir)
        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            with torch.device(device):
                model = cls(cfg, use_triton_gdp=use_triton_gdp)
        finally:
            torch.set_default_dtype(prev_dtype)
        param_map = dict(model.named_parameters())

        index_p = mdir / "model.safetensors.index.json"
        if index_p.is_file():
            wmap = json.loads(index_p.read_text(encoding="utf-8"))["weight_map"]
            shards = sorted(set(wmap.values()))
        else:
            shards = [p.name for p in sorted(mdir.glob("*.safetensors"))]

        _e2m1_lut = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), dtype=torch.float32)

        def _decode_nvfp4(packed: torch.Tensor, scale_b: torch.Tensor, ws2_t: torch.Tensor) -> torch.Tensor:
            codes = torch.empty((packed.shape[0], packed.shape[1] * 2), dtype=torch.uint8)
            codes[:, 0::2] = packed & 0x0F
            codes[:, 1::2] = (packed >> 4) & 0x0F
            sign = 1.0 - 2.0 * ((codes >> 3) & 1).float()
            vals = sign * _e2m1_lut[(codes & 7).long()]
            sb = scale_b.view(torch.float8_e4m3fn) if scale_b.dtype == torch.uint8 else scale_b
            s = sb.float().repeat_interleave(16, dim=1) * float(ws2_t.item())
            return vals * s

        loaded = 0
        for sh in shards:
            with safe_open(str(mdir / sh), framework="pt", device="cpu") as f:
                keys_set = set(f.keys())
                for k in f.keys():
                    if k.endswith(".weight_scale") or k.endswith(".weight_scale_2"):
                        continue
                    mk = cls._map_hf_key(k)
                    if mk not in param_map:
                        raise KeyError(f"Unmapped HF tensor {k!r} -> {mk!r}")
                    t = f.get_tensor(k)
                    if k.endswith(".weight"):
                        base = k[: -len(".weight")]
                        sk, s2k = f"{base}.weight_scale", f"{base}.weight_scale_2"
                        if sk in keys_set and s2k in keys_set:
                            t = _decode_nvfp4(t, f.get_tensor(sk), f.get_tensor(s2k))
                    p = param_map[mk]
                    assert tuple(t.shape) == tuple(p.shape), f"Shape mismatch {k}: {t.shape} vs {p.shape}"
                    p.data.copy_(t.to(device=p.device, dtype=dtype), non_blocking=True)
                    loaded += 1
        assert loaded == len(param_map), f"Loaded {loaded} tensors != {len(param_map)} params"
        return model

    def export_hf_safetensors(
        self,
        src_dir: str | Path,
        out_dir: str | Path,
        *,
        save_dtype: torch.dtype | None = None,
        max_shard_bytes: int = 4_500_000_000,
    ) -> list[str]:
        """Save edited model using exact original HF tensor names + config/tokenizer files.

        Writes a single `model.safetensors` when total bytes <= `max_shard_bytes`, or
        HF-standard sharded `model-00001-of-0000N.safetensors` + `model.safetensors.index.json`
        for 4B BF16 checkpoints (~8.2 GB).
        """
        from safetensors.torch import save_file

        src = Path(src_dir)
        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for stale in list(dst.glob("model*.safetensors")) + [dst / "model.safetensors.index.json"]:
            if stale.is_file():
                stale.unlink()
        for fn in (
            "config.json",
            "generation_config.json",
            "chat_template.jinja",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ):
            src_f = src / fn
            dst_f = dst / fn
            if src_f.is_file():
                if not dst_f.exists() or src_f.resolve() != dst_f.resolve():
                    shutil.copyfile(src_f, dst_f)
                os.chmod(dst_f, 0o644)

        inv: dict[str, torch.Tensor] = {}
        total_bytes = 0
        for mk, p in self.named_parameters():
            if mk == "embed_tokens.weight":
                hk = "model.embed_tokens.weight"
            elif mk == "norm_f.weight":
                hk = "model.norm_f.weight"
            elif mk == "lm_head.weight":
                hk = "lm_head.weight"
            elif mk.startswith("loop_conditioner_mlp."):
                hk = "model.loop_conditioner.mlp." + mk[len("loop_conditioner_mlp.") :]
            elif mk.startswith("seam_"):
                hk = "model.loop_seam." + mk[len("seam_") :]
            elif mk.startswith("state_update_"):
                hk = "model.state_update." + mk[len("state_update_") :]
            elif mk.startswith("layers."):
                if mk.endswith(".mixer.norm"):
                    hk = "model.layers." + mk[len("layers.") :].replace(".mixer.norm", ".mixer.norm.weight")
                else:
                    hk = "model.layers." + mk[len("layers.") :]
            else:
                hk = mk
            t = p.detach().cpu()
            if save_dtype is not None and t.is_floating_point():
                t = t.to(dtype=save_dtype)
            t = t.contiguous()
            inv[hk] = t
            total_bytes += t.numel() * t.element_size()

        if max_shard_bytes <= 0 or total_bytes <= max_shard_bytes:
            save_file(inv, str(dst / "model.safetensors"))
            return ["model.safetensors"]

        shards: list[dict[str, torch.Tensor]] = []
        cur: dict[str, torch.Tensor] = {}
        cur_bytes = 0
        for hk, t in inv.items():
            tb = t.numel() * t.element_size()
            if cur and cur_bytes + tb > max_shard_bytes:
                shards.append(cur)
                cur = {}
                cur_bytes = 0
            cur[hk] = t
            cur_bytes += tb
        if cur:
            shards.append(cur)

        n_shards = len(shards)
        weight_map: dict[str, str] = {}
        written: list[str] = []
        for idx, sh in enumerate(shards, start=1):
            fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            save_file(sh, str(dst / fname))
            written.append(fname)
            for hk in sh:
                weight_map[hk] = fname
        index_obj = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
        (dst / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")
        return written


def compute_max_concurrent_streams(
    spec: Any,
    free_vram_bytes: int,
    *,
    loops: int = 4,
    kv_mode: str = "per_loop",
    kv_quant: str = "fp16",
    avg_seq_tokens: int = 2048,
    hard_cap: int = 256,
    reserve_frac: float = 0.80,
) -> int:
    """Compute maximum concurrent decode streams from actual GPU VRAM physics.

    Accounts for per-stream GDP conv+SSM state bytes, NoPE KV bytes at `avg_seq_tokens`,
    and working activations using `reserve_frac` of post-load free VRAM, clamped to [1, hard_cap].
    """
    if free_vram_bytes <= 0:
        return 1
    cap = max(1, int(hard_cap))
    if hasattr(spec, "gdp_state_bytes_per_seq") and hasattr(spec, "kv_bytes_per_token"):
        gdp_bytes = int(spec.gdp_state_bytes_per_seq(loops=loops))
        kv_bpt = float(spec.kv_bytes_per_token(loops=loops, kv_mode=kv_mode, kv_quant=kv_quant))
    else:
        from dory2_common import load_dory2_spec

        s_obj = load_dory2_spec(spec)
        gdp_bytes = int(s_obj.gdp_state_bytes_per_seq(loops=loops))
        kv_bpt = float(s_obj.kv_bytes_per_token(loops=loops, kv_mode=kv_mode, kv_quant=kv_quant))

    kv_bytes = int(kv_bpt * max(1, int(avg_seq_tokens)))
    act_bytes = 8 * 1024 * 1024  # ~8 MiB/stream working activations + logits slab
    bytes_per_stream = max(1, gdp_bytes + kv_bytes + act_bytes)
    usable = int(float(free_vram_bytes) * float(reserve_frac))
    return max(1, min(cap, usable // bytes_per_stream))
