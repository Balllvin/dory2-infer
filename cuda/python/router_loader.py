#!/usr/bin/env python3
"""Unified Router Loader for Dory 2.0 (auto-detects Router v3 CORN vs legacy Router v2 EMA).

Supports:
  - Router v3 CORN checkpoints (`router_v3_corn.pt` and `D2RT` v3 `.d2rt` binaries):
      CORNMultiScaleRouterV3 + per-head Beta calibrators + 2-Stratum Mondrian (t_1, t_4)
      dominance-safe 2D cascade + deterministic post-tool-error/retry K>=2 safety floor
      + hard architectural K=4 pins (prompt_len >= 32768 or compaction turn).
  - Legacy Router v2 checkpoints (`p1a_router_v2_3way.pt` and `D2RT` v1 `.d2rt` binaries):
      ContextEMADory2Router scored bit-identically to dory2_router.c (no load_bias, exact
      tail_weight * linspace(0.5, 1.5) tail + (1 - tail_weight) * causal_ema pooling)
      + hard architectural K=4 pins.

Single clean call site for `serve_dory2_openai.py` and inference runners:
    router = load_unified_router(ckpt_path, device=device)
    k, info = router.route_prelude_h13(h13, prompt_len=p_len, turn_meta=meta, stratum=stratum)
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_PY_DIR = Path(__file__).resolve().parent
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

try:
    from router_v2_ref import ContextEMADory2Router, causal_ema_scan
except ImportError:
    from .router_v2_ref import ContextEMADory2Router, causal_ema_scan


# =============================================================================
# Standalone D2RT v1/v3 Constants, Router v3 Architecture & Calibration Helpers
# =============================================================================

_CRC32C_POLY = 0x82F63B78


def _make_crc32c_table() -> tuple[int, ...]:
    tbl: list[int] = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c >> 1) ^ _CRC32C_POLY) if (c & 1) else (c >> 1)
        tbl.append(c & 0xFFFFFFFF)
    return tuple(tbl)


_CRC32C_TBL: tuple[int, ...] = _make_crc32c_table()

D2RT_DTYPE_F32 = 0
D2RT_DTYPE_F16 = 1
DEFAULT_META_DIM = 6
def crc32c(data: bytes, init: int = 0) -> int:
    crc = (~init) & 0xFFFFFFFF
    tbl = _CRC32C_TBL
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF
def _associative_query_pool(
    z: torch.Tensor,
    queries: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact associative attention pooling `[B, T, r]` x `[Q, r]` -> `[B, Q, r]`.

    Mathematically identical to online streaming log-sum-exp chunk accumulation
    `(m_new, l_new, acc_new)` across arbitrary prefill chunks (zero forgetting of distant tokens!).
    """
    r = int(z.shape[-1])
    scale = 1.0 / math.sqrt(float(r))
    scores = torch.einsum("btr,qr->bqt", z, queries) * scale
    mask = valid_mask.unsqueeze(1)
    scores = scores.masked_fill(~mask, -1e9)
    has_any = mask.any(dim=-1, keepdim=True)
    weights = F.softmax(scores, dim=-1)
    weights = torch.where(has_any, weights, torch.zeros_like(weights))
    return torch.einsum("bqt,btr->bqr", weights, z)
class StreamingCORNPooledState:
    """Associative O(r) streaming state for chunked prefill (exact parity with full-sequence pass!)."""

    def __init__(self, r: int, device: torch.device | str = "cpu") -> None:
        self.r = int(r)
        dev = torch.device(device)
        self.g_m = torch.full((2,), -1e9, dtype=torch.float32, device=dev)
        self.g_l = torch.zeros((2,), dtype=torch.float32, device=dev)
        self.g_num = torch.zeros((2, self.r), dtype=torch.float32, device=dev)

        self.t_m = torch.full((2,), -1e9, dtype=torch.float32, device=dev)
        self.t_l = torch.zeros((2,), dtype=torch.float32, device=dev)
        self.t_num = torch.zeros((2, self.r), dtype=torch.float32, device=dev)

        self.count = 0
        self.mean = torch.zeros((self.r,), dtype=torch.float32, device=dev)
        self.m2 = torch.zeros((self.r,), dtype=torch.float32, device=dev)
        self.last4: list[torch.Tensor] = []

    def reset_current_turn(self) -> None:
        self.t_m.fill_(-1e9)
        self.t_l.zero_()
        self.t_num.zero_()
def _init_bounded_slope_param(init_val: float, lo: float, hi: float) -> float:
    if lo <= 0.0 and hi >= 1e5:
        return math.log(math.expm1(max(1e-4, init_val)))
    frac = min(1.0 - 1e-4, max(1e-4, (init_val - lo) / max(1e-6, hi - lo)))
    return math.log(frac / (1.0 - frac))
_D2RT_V3_TENSOR_ORDER: tuple[str, ...] = (
    "norm_weight",
    "proj.weight",
    "proj.bias",
    "queries_global",
    "queries_turn",
    "feat_norm.weight",
    "feat_norm.bias",
    "mlp_up.weight",
    "mlp_up.bias",
    "mlp_out.weight",
    "skip_proj.weight",
    "skip_proj.bias",
)

D2RT_MAGIC = b"D2RT"
D2RT_VERSION_V1 = 1
D2RT_VERSION_V3 = 3
D2RT_V1_HEADER_FMT = "<4sIIIIIfffffIfI4III"
D2RT_V3_HEADER_FMT = "<4sIIIIIIIIfffffffffffffIIIIIIIIII"
DEFAULT_HARD_PIN_CTX = 32768
@dataclass
class TurnMetadata:
    """Turn-structure metadata fed to Router v3 (6 floats) + hard safety override flags."""

    is_post_tool_error: float = 0.0
    is_retry_after_fail: float = 0.0
    has_traceback: float = 0.0
    turn_idx: int = 0
    prompt_len: int = 1
    hard_pin_ctx: int = DEFAULT_HARD_PIN_CTX
    is_compaction_turn: bool = False

    def to_tensor(self) -> torch.Tensor:
        return torch.tensor(
            [
                float(self.is_post_tool_error),
                float(self.is_retry_after_fail),
                float(self.has_traceback),
                min(1.0, math.log1p(max(0, int(self.turn_idx))) / math.log1p(16.0)),
                min(1.0, math.log1p(max(1, int(self.prompt_len))) / math.log1p(32768.0)),
                min(1.0, float(max(1, int(self.prompt_len))) / float(max(1, int(self.hard_pin_ctx)))),
            ],
            dtype=torch.float32,
        )
def infer_turn_metadata_from_text(
    prompt_text: str,
    prompt_len: int,
    *,
    turn_idx: int = 0,
    is_post_tool_error: bool | None = None,
    is_retry_after_fail: bool | None = None,
    has_traceback: bool | None = None,
) -> TurnMetadata:
    low = (prompt_text or "").lower()
    tb = (
        bool(has_traceback)
        if has_traceback is not None
        else any(tok in low for tok in ("traceback (most recent call last)", "assertionerror", "syntaxerror", "exception:", "errno "))
    )
    tool_err = (
        bool(is_post_tool_error)
        if is_post_tool_error is not None
        else any(tok in low for tok in ("tool_error", "command failed", "exit code:", "returncode", "stderr:"))
    )
    retry = (
        bool(is_retry_after_fail)
        if is_retry_after_fail is not None
        else any(tok in low for tok in ("try again", "fix the error", "previous attempt failed", "tests failed", "failed (failures="))
    )
    comp = any(
        tok in low
        for tok in (
            "<compaction_brief>",
            "[compaction_brief]",
            "compaction brief",
            "eocc_compaction",
            "sssm_compaction",
            "compact the conversation",
        )
    )
    return TurnMetadata(
        is_post_tool_error=1.0 if tool_err else 0.0,
        is_retry_after_fail=1.0 if retry else 0.0,
        has_traceback=1.0 if tb else 0.0,
        turn_idx=int(turn_idx),
        prompt_len=max(1, int(prompt_len)),
        is_compaction_turn=comp,
    )
class CORNMultiScaleRouterV3(nn.Module):
    """Prompt C Router v3: Multi-Scale Associative Attention + SwiGLU + CORN Conditional Ordinal Heads."""

    def __init__(
        self,
        hidden_size: int,
        *,
        rank: int = 128,
        bottleneck_dim: int | None = None,
        meta_dim: int = DEFAULT_META_DIM,
        rms_norm_eps: float = 1e-5,
        dropout: float = 0.15,
        meta_dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.bottleneck_dim = int(bottleneck_dim) if bottleneck_dim is not None else int(rank)
        self.meta_dim = int(meta_dim)
        self.rms_norm_eps = float(rms_norm_eps)
        self.meta_dropout = float(meta_dropout)

        self.norm_weight = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.float32))
        self.proj = nn.Linear(self.hidden_size, self.rank, bias=True)
        self.queries_global = nn.Parameter(torch.randn(2, self.rank) * (1.0 / math.sqrt(self.rank)))
        self.queries_turn = nn.Parameter(torch.randn(2, self.rank) * (1.0 / math.sqrt(self.rank)))

        feat_dim = 7 * self.rank + self.meta_dim
        self.feat_dim = feat_dim
        self.feat_norm = nn.LayerNorm(feat_dim)
        self.mlp_up = nn.Linear(feat_dim, 2 * self.bottleneck_dim, bias=True)
        self.dropout = nn.Dropout(p=float(dropout))
        self.mlp_out = nn.Linear(self.bottleneck_dim, 2, bias=False)
        self.skip_proj = nn.Linear(feat_dim, 2, bias=True)

        self.register_buffer("aux_bias", torch.zeros(2, dtype=torch.float32))

        nn.init.normal_(self.proj.weight, mean=0.0, std=1.0 / math.sqrt(self.hidden_size))
        nn.init.zeros_(self.proj.bias)
        nn.init.normal_(self.mlp_up.weight, mean=0.0, std=1.0 / math.sqrt(feat_dim))
        nn.init.zeros_(self.mlp_up.bias)
        nn.init.normal_(self.mlp_out.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.skip_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.skip_proj.bias)

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _project_h13(self, h_in: torch.Tensor) -> torch.Tensor:
        x = h_in.float()
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        h_norm = (x * inv_rms) * self.norm_weight.float()
        return self.proj(h_norm)

    def pool_features(
        self,
        h_padded: torch.Tensor,
        lengths: torch.Tensor,
        *,
        turn_starts: torch.Tensor | None = None,
        metadata: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, max_t, _ = h_padded.shape
        dev = h_padded.device
        z = self._project_h13(h_padded)

        pos = torch.arange(max_t, device=dev).unsqueeze(0)
        len_col = lengths.long().to(dev).unsqueeze(1)
        global_mask = pos < len_col

        if turn_starts is None:
            t_start = torch.zeros_like(len_col)
        else:
            t_start = turn_starts.long().to(dev).unsqueeze(1).clamp(min=0)
            t_start = torch.minimum(t_start, (len_col - 1).clamp(min=0))
        turn_mask = (pos >= t_start) & global_mask

        q_g = _associative_query_pool(z, self.queries_global, global_mask)
        q_t = _associative_query_pool(z, self.queries_turn, turn_mask)

        batch_idx = torch.arange(bsz, device=dev)
        last_idx = (lengths.long().to(dev) - 1).clamp(min=0, max=max_t - 1)
        last_1 = z[batch_idx, last_idx, :]

        l4_start = (len_col - 4).clamp(min=0)
        l4_mask = ((pos >= l4_start) & global_mask).float()
        last_4_mean = (z * l4_mask.unsqueeze(-1)).sum(dim=1) / l4_mask.sum(dim=1, keepdim=True).clamp_min(1.0)

        gm_f = global_mask.float().unsqueeze(-1)
        cnt = gm_f.sum(dim=1).clamp_min(1.0)
        mean_z = (z * gm_f).sum(dim=1) / cnt
        var_z = (((z - mean_z.unsqueeze(1)) ** 2) * gm_f).sum(dim=1) / cnt
        std_z = torch.sqrt(var_z.clamp_min(1e-8))

        pooled = torch.cat(
            [q_g[:, 0, :], q_g[:, 1, :], q_t[:, 0, :], q_t[:, 1, :], last_1, last_4_mean, std_z],
            dim=-1,
        )

        if self.meta_dim > 0:
            if metadata is None:
                meta = torch.zeros((bsz, self.meta_dim), dtype=torch.float32, device=dev)
            else:
                meta = metadata.float().to(dev)
            if self.training and self.meta_dropout > 0.0:
                keep = (torch.rand((bsz, 1), device=dev) >= self.meta_dropout).float()
                meta = meta * keep
            pooled = torch.cat([pooled, meta], dim=-1)
        return pooled

    @torch.no_grad()
    def stream_feed_chunk(
        self,
        state: StreamingCORNPooledState,
        h_chunk: torch.Tensor,
        *,
        is_current_turn: bool = True,
    ) -> None:
        if h_chunk.ndim != 2 or h_chunk.shape[0] == 0:
            return
        z = self._project_h13(h_chunk.unsqueeze(0)).squeeze(0)
        scale = 1.0 / math.sqrt(float(self.rank))

        def _update_lse(
            queries: torch.Tensor,
            m_cur: torch.Tensor,
            l_cur: torch.Tensor,
            num_cur: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            sc = torch.matmul(queries, z.t()) * scale
            m_blk = sc.max(dim=-1).values
            m_new = torch.maximum(m_cur, m_blk)
            exp_old = torch.exp(m_cur - m_new)
            exp_blk = torch.exp(sc - m_new.unsqueeze(-1))
            l_new = l_cur * exp_old + exp_blk.sum(dim=-1)
            num_new = num_cur * exp_old.unsqueeze(-1) + torch.matmul(exp_blk, z)
            return m_new, l_new, num_new

        state.g_m, state.g_l, state.g_num = _update_lse(
            self.queries_global, state.g_m, state.g_l, state.g_num
        )
        if is_current_turn:
            state.t_m, state.t_l, state.t_num = _update_lse(
                self.queries_turn, state.t_m, state.t_l, state.t_num
            )

        c_n = int(z.shape[0])
        c_mean = z.mean(dim=0)
        c_m2 = ((z - c_mean.unsqueeze(0)) ** 2).sum(dim=0)
        if state.count == 0:
            state.count = c_n
            state.mean = c_mean
            state.m2 = c_m2
        else:
            tot = state.count + c_n
            delta = c_mean - state.mean
            state.mean = state.mean + delta * (float(c_n) / float(tot))
            state.m2 = state.m2 + c_m2 + (delta ** 2) * (float(state.count * c_n) / float(tot))
            state.count = tot

        for row in z[-4:]:
            state.last4.append(row.detach().clone())
        if len(state.last4) > 4:
            state.last4 = state.last4[-4:]

    @torch.no_grad()
    def stream_finish(
        self,
        state: StreamingCORNPooledState,
        *,
        metadata: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        dev = state.mean.device
        q_g = state.g_num / state.g_l.unsqueeze(-1).clamp_min(1e-12)
        q_t = state.t_num / state.t_l.unsqueeze(-1).clamp_min(1e-12)
        last_1 = state.last4[-1]
        last_4_mean = torch.stack(state.last4, dim=0).mean(dim=0)
        std_z = torch.sqrt((state.m2 / float(max(1, state.count))).clamp_min(1e-8))
        pooled = torch.cat([q_g[0], q_g[1], q_t[0], q_t[1], last_1, last_4_mean, std_z], dim=-1).unsqueeze(0)
        if self.meta_dim > 0:
            meta = (
                torch.zeros((1, self.meta_dim), dtype=torch.float32, device=dev)
                if metadata is None
                else metadata.float().to(dev).reshape(1, self.meta_dim)
            )
            pooled = torch.cat([pooled, meta], dim=-1)
        return self._head_from_pooled(pooled, use_aux_bias=False)

    def _head_from_pooled(
        self,
        pooled: torch.Tensor,
        *,
        use_aux_bias: bool = False,
    ) -> dict[str, torch.Tensor]:
        x = self.feat_norm(pooled)
        up = self.mlp_up(x)
        val, gate = up.chunk(2, dim=-1)
        h_bot = self.dropout(val * F.silu(gate))
        logits = self.skip_proj(x) + self.mlp_out(h_bot)
        sel_logits = logits + self.aux_bias.unsqueeze(0) if use_aux_bias else logits

        p_1 = torch.sigmoid(logits[:, 0])
        p_2 = torch.sigmoid(logits[:, 1])
        p_k1 = (1.0 - p_1).clamp(min=1e-7, max=1.0)
        p_k2 = (p_1 * (1.0 - p_2)).clamp(min=1e-7, max=1.0)
        p_k4 = (p_1 * p_2).clamp(min=1e-7, max=1.0)
        probs_3way = torch.stack([p_k1, p_k2, p_k4], dim=-1)
        exp_k = p_k1 * 1.0 + p_k2 * 2.0 + p_k4 * 4.0
        return {
            "logits": logits,
            "sel_logits": sel_logits,
            "p_1": p_1,
            "p_2": p_2,
            "p_4": p_k4,
            "probs_3way": probs_3way,
            "expected_k": exp_k,
        }

    def forward(
        self,
        h_padded: torch.Tensor,
        lengths: torch.Tensor,
        *,
        turn_starts: torch.Tensor | None = None,
        metadata: torch.Tensor | None = None,
        use_aux_bias: bool = False,
    ) -> dict[str, torch.Tensor]:
        pooled = self.pool_features(h_padded, lengths, turn_starts=turn_starts, metadata=metadata)
        return self._head_from_pooled(pooled, use_aux_bias=use_aux_bias)
@dataclass
class BetaCalibrator:
    """Monotonic Beta/Platt/Temperature calibration: p_cal = sigmoid(a * log(p) - b * log(1 - p) + c).

    Special exact subfamilies (100% wire-compatible with D2RT v3 128-byte header):
      - Temperature scaling (`mode="temp"`):  a = b = 1/T >= min_slope, c = 0.0  (1 param)
      - Regularized Platt   (`mode="platt"`): a = b = s   >= min_slope, c free   (2 params)
      - Regularized Beta    (`mode="beta_reg"`): a, b >= min_slope, symmetry-shrunk (3 params)
      - Legacy Beta         (`mode="beta"`):  a, b >= 0, l2_reg = 1e-3           (3 params)
      - Auto inner-CV       (`mode="auto"`):  selects best of temp/platt/beta_reg by 5-fold CV NLL + non-collapse guard
    """

    a: float = 1.0
    b: float = 1.0
    c: float = 0.0

    def transform(self, p: np.ndarray | float) -> np.ndarray:
        arr = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        z = self.a * np.log(arr) - self.b * np.log(1.0 - arr) + self.c
        z = np.clip(z, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))

    @classmethod
    def _fit_single_mode(
        cls,
        p_np: np.ndarray,
        y_np: np.ndarray,
        w_np: np.ndarray,
        *,
        mode: str,
        l2_reg: float,
        min_slope: float,
        max_slope: float,
        sym_reg: float,
        steps: int,
    ) -> "BetaCalibrator":
        log_p = torch.tensor(np.log(p_np), dtype=torch.float64)
        log_1mp = torch.tensor(np.log(1.0 - p_np), dtype=torch.float64)
        y_t = torch.tensor(y_np, dtype=torch.float64)
        w_t = torch.tensor(w_np, dtype=torch.float64).clamp_min(1e-4)
        w_t = w_t / w_t.mean().clamp_min(1e-8)

        if mode == "beta" and min_slope <= 0.0:
            u_a = torch.tensor(math.log(math.expm1(1.0)), dtype=torch.float64, requires_grad=True)
            u_b = torch.tensor(math.log(math.expm1(1.0)), dtype=torch.float64, requires_grad=True)
            c_p = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
            opt = torch.optim.Adam([u_a, u_b, c_p], lr=0.05)
            for _ in range(int(steps)):
                opt.zero_grad()
                a = F.softplus(u_a)
                b = F.softplus(u_b)
                z = a * log_p - b * log_1mp + c_p
                bce = F.binary_cross_entropy_with_logits(z, y_t, reduction="none")
                reg = float(l2_reg) * ((a - 1.0) ** 2 + (b - 1.0) ** 2 + 0.1 * (c_p ** 2))
                loss = (bce * w_t).mean() + reg
                loss.backward()
                opt.step()
            return cls(
                a=round(float(F.softplus(u_a).item()), 6),
                b=round(float(F.softplus(u_b).item()), 6),
                c=round(float(c_p.item()), 6),
            )

        lo = float(min_slope if min_slope > 0.0 else 0.35)
        hi = float(max(lo + 0.25, max_slope))
        init_s = min(hi - 1e-3, max(lo + 1e-3, 1.0))
        u0 = _init_bounded_slope_param(init_s, lo, hi)
        eff_l2 = float(max(l2_reg, 0.05)) if mode in ("platt", "beta_reg") else float(max(l2_reg, 0.02))
        eff_sym = float(sym_reg if sym_reg > 0.0 else 0.15)

        if mode == "temp":
            u_s = torch.tensor(u0, dtype=torch.float64, requires_grad=True)
            opt = torch.optim.Adam([u_s], lr=0.05)
            for _ in range(int(steps)):
                opt.zero_grad()
                s = lo + (hi - lo) * torch.sigmoid(u_s)
                z = s * (log_p - log_1mp)
                bce = F.binary_cross_entropy_with_logits(z, y_t, reduction="none")
                reg = eff_l2 * ((s - 1.0) ** 2)
                ((bce * w_t).mean() + reg).backward()
                opt.step()
            s_val = round(float((lo + (hi - lo) * torch.sigmoid(u_s)).item()), 6)
            return cls(a=s_val, b=s_val, c=0.0)

        if mode == "platt":
            u_s = torch.tensor(u0, dtype=torch.float64, requires_grad=True)
            c_p = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
            opt = torch.optim.Adam([u_s, c_p], lr=0.05)
            for _ in range(int(steps)):
                opt.zero_grad()
                s = lo + (hi - lo) * torch.sigmoid(u_s)
                z = s * (log_p - log_1mp) + c_p
                bce = F.binary_cross_entropy_with_logits(z, y_t, reduction="none")
                reg = eff_l2 * ((s - 1.0) ** 2 + 0.25 * (c_p ** 2))
                ((bce * w_t).mean() + reg).backward()
                opt.step()
            s_val = round(float((lo + (hi - lo) * torch.sigmoid(u_s)).item()), 6)
            return cls(a=s_val, b=s_val, c=round(float(c_p.item()), 6))

        if mode in ("beta_reg", "beta"):
            u_a = torch.tensor(u0, dtype=torch.float64, requires_grad=True)
            u_b = torch.tensor(u0, dtype=torch.float64, requires_grad=True)
            c_p = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
            opt = torch.optim.Adam([u_a, u_b, c_p], lr=0.05)
            for _ in range(int(steps)):
                opt.zero_grad()
                a = lo + (hi - lo) * torch.sigmoid(u_a)
                b = lo + (hi - lo) * torch.sigmoid(u_b)
                z = a * log_p - b * log_1mp + c_p
                bce = F.binary_cross_entropy_with_logits(z, y_t, reduction="none")
                reg = eff_l2 * ((a - 1.0) ** 2 + (b - 1.0) ** 2 + 0.25 * (c_p ** 2)) + eff_sym * ((a - b) ** 2)
                ((bce * w_t).mean() + reg).backward()
                opt.step()
            return cls(
                a=round(float((lo + (hi - lo) * torch.sigmoid(u_a)).item()), 6),
                b=round(float((lo + (hi - lo) * torch.sigmoid(u_b)).item()), 6),
                c=round(float(c_p.item()), 6),
            )

        raise ValueError(f"Unsupported calibrator mode: {mode!r}")

def decide_depth_2d_cascade(
    p_1: float,
    p_2: float,
    *,
    t_1: float,
    t_4: float,
    is_post_tool_error: bool = False,
    is_retry_after_fail: bool = False,
    prompt_len: int = 1,
    hard_pin_ctx: int = DEFAULT_HARD_PIN_CTX,
    is_compaction_turn: bool = False,
) -> int:
    """Dominance-safe 2D CORN decision cascade (`t_4 <= t_1` invariant).

    1. Hard architectural pins (ctx >= 32768 or compaction turn) -> K=4
    2. Check `p_1 * p_2 >= t_4` FIRST -> K=4
    3. Else if `p_1 >= t_1` or `is_post_tool_error` or `is_retry_after_fail` -> K=2
    4. Else -> K=1
    """
    if is_compaction_turn or (hard_pin_ctx > 0 and prompt_len >= hard_pin_ctx):
        return 4
    p_4 = float(p_1) * float(p_2)
    if p_4 >= float(t_4):
        return 4
    if float(p_1) >= float(t_1) or is_post_tool_error or is_retry_after_fail:
        return 2
    return 1
def infer_mondrian_stratum(domain: str, task_id: str, metadata: TurnMetadata) -> str:
    low = f"{domain} {task_id}".lower()
    if (
        metadata.turn_idx > 0
        or metadata.is_post_tool_error > 0.5
        or metadata.is_retry_after_fail > 0.5
        or any(tok in low for tok in ("terminal", "swe", "agent", "multi_turn", "ptc"))
    ):
        return "multi_turn_terminal"
    if any(tok in low for tok in ("bigcodebench", "bcb", "code", "coding", "math", "slice_3", "hard")):
        return "hard_code"
    return "general"
def load_d2rt_v3(path: Path) -> tuple[CORNMultiScaleRouterV3, dict[str, Any]]:
    raw = path.read_bytes()
    if len(raw) < 128:
        raise ValueError(f"File too small for D2RT v3 header: {len(raw)}")
    vals = struct.unpack(D2RT_V3_HEADER_FMT, raw[:128])
    (
        magic, ver, d_model, rank, bottleneck_dim, n_queries, meta_dim, dtype_code,
        hard_pin_ctx, rms_eps,
        b1_a, b1_b, b1_c, b2_a, b2_b, b2_c,
        t1_hc, t4_hc, t1_mt, t4_mt, t1_gn, t4_gn,
        *_reserved, expected_crc,
    ) = vals
    if magic != D2RT_MAGIC or ver != D2RT_VERSION_V3:
        raise ValueError(f"Bad D2RT v3 magic/version: {magic!r} v{ver}")
    payload = raw[128:]
    got_crc = crc32c(payload)
    if expected_crc != 0 and got_crc != expected_crc:
        raise ValueError(f"D2RT v3 CRC32C mismatch: got 0x{got_crc:08x}, expected 0x{expected_crc:08x}")

    np_dt = np.dtype("<f4") if dtype_code == D2RT_DTYPE_F32 else np.dtype("<f2")
    feat_dim = 7 * rank + meta_dim
    shapes: dict[str, tuple[int, ...]] = {
        "norm_weight": (d_model,),
        "proj.weight": (rank, d_model),
        "proj.bias": (rank,),
        "queries_global": (2, rank),
        "queries_turn": (2, rank),
        "feat_norm.weight": (feat_dim,),
        "feat_norm.bias": (feat_dim,),
        "mlp_up.weight": (2 * bottleneck_dim, feat_dim),
        "mlp_up.bias": (2 * bottleneck_dim,),
        "mlp_out.weight": (2, bottleneck_dim),
        "skip_proj.weight": (2, feat_dim),
        "skip_proj.bias": (2,),
    }
    pos = 0
    sd: dict[str, torch.Tensor] = {}
    for name in _D2RT_V3_TENSOR_ORDER:
        shp = shapes[name]
        cnt = int(math.prod(shp))
        arr = np.frombuffer(payload, dtype=np_dt, count=cnt, offset=pos).astype(np.float32).reshape(shp)
        pos += cnt * np_dt.itemsize
        sd[name] = torch.from_numpy(arr.copy())
    if pos != len(payload):
        raise ValueError(f"D2RT v3 payload size mismatch: consumed {pos} != {len(payload)}")

    router = CORNMultiScaleRouterV3(
        hidden_size=d_model, rank=rank, bottleneck_dim=bottleneck_dim,
        meta_dim=meta_dim, rms_norm_eps=rms_eps, dropout=0.0, meta_dropout=0.0,
    )
    sd["aux_bias"] = torch.zeros(2, dtype=torch.float32)
    router.load_state_dict(sd, strict=True)
    router.eval()
    meta = {
        "version": ver,
        "d_model": d_model,
        "rank": rank,
        "bottleneck_dim": bottleneck_dim,
        "n_queries": n_queries,
        "meta_dim": meta_dim,
        "dtype": dtype_code,
        "hard_pin_ctx_tokens": hard_pin_ctx,
        "beta_head1": {"a": b1_a, "b": b1_b, "c": b1_c},
        "beta_head2": {"a": b2_a, "b": b2_b, "c": b2_c},
        "strata": {
            "hard_code": {"t_1": t1_hc, "t_4": t4_hc},
            "multi_turn_terminal": {"t_1": t1_mt, "t_4": t4_mt},
            "general": {"t_1": t1_gn, "t_4": t4_gn},
        },
        "crc32c": f"0x{got_crc:08x}",
    }
    return router, meta



def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_v2_state_dict(ckpt: Any) -> dict[str, torch.Tensor]:
    if not isinstance(ckpt, Mapping):
        raise ValueError(f"Unsupported checkpoint object type: {type(ckpt).__name__}")
    for key in ("state_dict", "router_state_dict", "router_state"):
        sub = ckpt.get(key)
        if isinstance(sub, Mapping) and "norm.weight" in sub:
            return dict(sub)
    if "norm.weight" in ckpt:
        return dict(ckpt)
    raise ValueError(f"Could not locate ContextEMADory2Router state_dict in keys: {list(ckpt.keys())}")


def _is_v3_corn_checkpoint(ckpt: Any) -> bool:
    if not isinstance(ckpt, Mapping):
        return False
    fmt = str(ckpt.get("format") or "")
    if "router_v3_corn" in fmt:
        return True
    sd = ckpt.get("state_dict") if isinstance(ckpt.get("state_dict"), Mapping) else ckpt
    return isinstance(sd, Mapping) and "queries_global" in sd and "mlp_up.weight" in sd


def _load_v1_d2rt_weights(path: Path) -> tuple[ContextEMADory2Router, dict[str, Any]]:
    """Load a D2RT v1 binary directly into a PyTorch ContextEMADory2Router."""
    import math
    import numpy as np

    raw = path.read_bytes()
    if len(raw) < 80:
        raise ValueError(f"Invalid D2RT v1 file (len={len(raw)})")
    (
        magic,
        ver,
        d_model,
        rank,
        n_classes,
        dtype_code,
        ema_alpha,
        rms_eps,
        _ln_eps,
        tau_12,
        tau_24,
        tail_window,
        tail_weight,
        hard_pin_ctx,
        k0,
        k1,
        k2,
        k3,
        _flags,
        _crc,
    ) = struct.unpack(D2RT_V1_HEADER_FMT, raw[:80])
    if magic != D2RT_MAGIC or ver != D2RT_VERSION_V1:
        raise ValueError(f"Bad D2RT v1 header: magic={magic!r} ver={ver}")

    k_values = tuple(int(k) for k in (k0, k1, k2, k3)[:n_classes])
    order = (
        ("norm.weight", (d_model,), False),
        ("down_proj.weight", (rank, 3 * d_model), True),
        ("down_proj.bias", (rank,), False),
        ("bottleneck_norm.weight", (rank,), False),
        ("bottleneck_norm.bias", (rank,), False),
        ("gate_proj.weight", (rank, rank), False),
        ("gate_proj.bias", (rank,), False),
        ("out_proj.weight", (n_classes, rank), False),
        ("skip_proj.weight", (n_classes, 3 * d_model), True),
        ("skip_proj.bias", (n_classes,), False),
        ("load_bias", (n_classes,), False),
    )
    payload = raw[80:]
    small_dt = np.dtype("<f4") if dtype_code == 0 else np.dtype("<f2")
    pos = 0
    sd: dict[str, torch.Tensor] = {}
    for name, shp, is_q8 in order:
        if dtype_code == 2 and is_q8:
            rows, cols = shp
            q = np.frombuffer(payload, dtype=np.int8, count=rows * cols, offset=pos).reshape(rows, cols)
            pos += rows * cols
            sc = np.frombuffer(payload, dtype="<f4", count=rows, offset=pos).reshape(rows, 1)
            pos += rows * 4
            arr = q.astype(np.float32) * sc
        else:
            cnt = int(math.prod(shp))
            arr = np.frombuffer(payload, dtype=small_dt, count=cnt, offset=pos).astype(np.float32).reshape(shp)
            pos += cnt * small_dt.itemsize
        sd[name] = torch.from_numpy(arr.copy())

    router = ContextEMADory2Router(
        hidden_size=d_model,
        k_values=k_values,
        rank=rank,
        alpha_ema=ema_alpha,
        rms_norm_eps=rms_eps,
        dropout=0.0,
    )
    sd["depth_values"] = torch.tensor([float(k) for k in k_values], dtype=torch.float32)
    sd["depth_values_long"] = torch.tensor([int(k) for k in k_values], dtype=torch.long)
    router.load_state_dict(sd, strict=True)
    router.eval()
    return router, {
        "tau_12": float(tau_12),
        "tau_24": float(tau_24),
        "tail_window": int(tail_window),
        "tail_weight": float(tail_weight),
        "hard_pin_ctx_tokens": int(hard_pin_ctx),
        "ema_alpha": float(ema_alpha),
    }


def _coerce_turn_metadata(
    turn_meta: TurnMetadata | Mapping[str, Any] | None,
    prompt_len: int,
    hard_pin_ctx: int,
) -> tuple[TurnMetadata, int]:
    """Normalize dict/TurnMetadata/None into `(TurnMetadata, turn_start_idx)`."""
    if isinstance(turn_meta, TurnMetadata):
        tm = TurnMetadata(
            is_post_tool_error=turn_meta.is_post_tool_error,
            is_retry_after_fail=turn_meta.is_retry_after_fail,
            has_traceback=turn_meta.has_traceback,
            turn_idx=turn_meta.turn_idx,
            prompt_len=max(1, int(prompt_len)),
            hard_pin_ctx=int(hard_pin_ctx),
            is_compaction_turn=turn_meta.is_compaction_turn,
        )
        return tm, 0

    if isinstance(turn_meta, Mapping):
        prompt_text = str(turn_meta.get("prompt_text") or turn_meta.get("prompt") or "")
        inferred = infer_turn_metadata_from_text(
            prompt_text,
            prompt_len,
            turn_idx=int(turn_meta.get("turn_idx") or 0),
            is_post_tool_error=turn_meta.get("is_post_tool_error"),
            is_retry_after_fail=turn_meta.get("is_retry_after_fail"),
            has_traceback=turn_meta.get("has_traceback"),
        )
        if "is_compaction_turn" in turn_meta and turn_meta["is_compaction_turn"] is not None:
            inferred.is_compaction_turn = bool(turn_meta["is_compaction_turn"])
        inferred.hard_pin_ctx = int(hard_pin_ctx)
        t_start = max(0, int(turn_meta.get("turn_start_idx") or 0))
        return inferred, t_start

    return TurnMetadata(prompt_len=max(1, int(prompt_len)), hard_pin_ctx=int(hard_pin_ctx)), 0


class UnifiedDory2Router:
    """Unified runtime wrapper for both Router v3 CORN and legacy Router v2 EMA checkpoints."""

    def __init__(
        self,
        *,
        version: str,
        model: torch.nn.Module,
        device: torch.device,
        source_path: Path | None = None,
        sha256: str = "",
        hard_pin_ctx_tokens: int = DEFAULT_HARD_PIN_CTX,
        # v3 CORN fields
        beta_head1: BetaCalibrator | None = None,
        beta_head2: BetaCalibrator | None = None,
        strata_thresholds: Mapping[str, Mapping[str, float]] | None = None,
        default_t1: float = 0.45,
        default_t4: float = 0.30,
        # v2 EMA fields
        tau_12: float = 2.450,
        tau_24: float = 2.451,
        tail_window: int = 32,
        tail_weight: float = 0.65,
    ) -> None:
        self.version = version
        self.model = model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.source_path = source_path
        self.sha256 = sha256
        self.hard_pin_ctx_tokens = int(hard_pin_ctx_tokens)

        self.beta_head1 = beta_head1 or BetaCalibrator(1.0, 1.0, 0.0)
        self.beta_head2 = beta_head2 or BetaCalibrator(1.0, 1.0, 0.0)
        self.strata_thresholds: dict[str, dict[str, float]] = {}
        if strata_thresholds:
            for k_st, v_st in strata_thresholds.items():
                self.strata_thresholds[str(k_st)] = {
                    "t_1": float(v_st["t_1"]),
                    "t_4": float(v_st["t_4"]),
                }
        self.default_t1 = float(default_t1)
        self.default_t4 = float(default_t4)

        self.tau_12 = float(tau_12)
        self.tau_24 = float(tau_24)
        self.tail_window = int(tail_window)
        self.tail_weight = float(tail_weight)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: torch.device | str = "cpu",
        tau_12: float | None = None,
        tau_24: float | None = None,
        tail_window: int | None = None,
        tail_weight: float | None = None,
        hard_pin_ctx_tokens: int | None = None,
    ) -> "UnifiedDory2Router":
        ckpt_path = Path(path)
        dev = torch.device(device)
        sha = _sha256_file(ckpt_path)

        # Check binary .d2rt magic first
        head = ckpt_path.read_bytes()[:8]
        if len(head) >= 8 and head[:4] == D2RT_MAGIC:
            ver = struct.unpack("<I", head[4:8])[0]
            if ver == D2RT_VERSION_V3:
                router_v3, meta = load_d2rt_v3(ckpt_path)
                st = meta["strata"]
                gn = st.get("general") or next(iter(st.values()))
                return cls(
                    version="v3_corn",
                    model=router_v3,
                    device=dev,
                    source_path=ckpt_path,
                    sha256=sha,
                    hard_pin_ctx_tokens=int(
                        hard_pin_ctx_tokens if hard_pin_ctx_tokens is not None else meta["hard_pin_ctx_tokens"]
                    ),
                    beta_head1=BetaCalibrator(**meta["beta_head1"]),
                    beta_head2=BetaCalibrator(**meta["beta_head2"]),
                    strata_thresholds=st,
                    default_t1=float(gn["t_1"]),
                    default_t4=float(gn["t_4"]),
                )
            if ver == D2RT_VERSION_V1:
                router_v2, meta = _load_v1_d2rt_weights(ckpt_path)
                return cls(
                    version="v2_ema",
                    model=router_v2,
                    device=dev,
                    source_path=ckpt_path,
                    sha256=sha,
                    hard_pin_ctx_tokens=int(
                        hard_pin_ctx_tokens if hard_pin_ctx_tokens is not None else meta["hard_pin_ctx_tokens"]
                    ),
                    tau_12=float(tau_12 if tau_12 is not None else meta["tau_12"]),
                    tau_24=float(tau_24 if tau_24 is not None else meta["tau_24"]),
                    tail_window=int(tail_window if tail_window is not None else meta["tail_window"]),
                    tail_weight=float(tail_weight if tail_weight is not None else meta["tail_weight"]),
                )
            raise ValueError(f"Unsupported .d2rt version: {ver}")

        # PyTorch .pt checkpoint
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if _is_v3_corn_checkpoint(ckpt):
            sd = dict(ckpt["state_dict"]) if isinstance(ckpt.get("state_dict"), Mapping) else dict(ckpt)
            d_model = int(ckpt.get("d_model") or sd["norm_weight"].shape[0])
            rank = int(ckpt.get("rank") or sd["proj.weight"].shape[0])
            bdim = int(ckpt.get("bottleneck_dim") or sd["mlp_out.weight"].shape[1])
            meta_dim = int(ckpt.get("meta_dim") if ckpt.get("meta_dim") is not None else (sd["feat_norm.weight"].shape[0] - 7 * rank))
            router_v3 = CORNMultiScaleRouterV3(
                hidden_size=d_model,
                rank=rank,
                bottleneck_dim=bdim,
                meta_dim=meta_dim,
                dropout=0.0,
                meta_dropout=0.0,
            )
            router_v3.load_state_dict(sd, strict=True)
            cal = ckpt.get("calibration") or {}
            b1 = BetaCalibrator(**cal["beta_head1"]) if "beta_head1" in cal else BetaCalibrator(1.0, 1.0, 0.0)
            b2 = BetaCalibrator(**cal["beta_head2"]) if "beta_head2" in cal else BetaCalibrator(1.0, 1.0, 0.0)
            strata = cal.get("strata") or {}
            glob = cal.get("global") or {}
            t1_def = float(glob.get("t_1", 0.45))
            t4_def = float(glob.get("t_4", 0.30))
            return cls(
                version="v3_corn",
                model=router_v3,
                device=dev,
                source_path=ckpt_path,
                sha256=sha,
                hard_pin_ctx_tokens=int(
                    hard_pin_ctx_tokens if hard_pin_ctx_tokens is not None else ckpt.get("hard_pin_ctx_tokens", DEFAULT_HARD_PIN_CTX)
                ),
                beta_head1=b1,
                beta_head2=b2,
                strata_thresholds=strata,
                default_t1=t1_def,
                default_t4=t4_def,
            )

        # Legacy Router v2 .pt
        sd = _extract_v2_state_dict(ckpt)
        d_model = int(sd["norm.weight"].shape[0])
        rank = int(sd["down_proj.weight"].shape[0])
        if "depth_values_long" in sd:
            k_values = tuple(int(x) for x in sd["depth_values_long"].cpu().tolist())
        elif "depth_values" in sd:
            k_values = tuple(int(round(float(x))) for x in sd["depth_values"].cpu().tolist())
        elif isinstance(ckpt, Mapping) and "k_values" in ckpt:
            k_values = tuple(int(x) for x in ckpt["k_values"])
        else:
            k_values = (1, 2, 4)
        alpha_ema = float(ckpt.get("alpha_ema", 0.15)) if isinstance(ckpt, Mapping) else 0.15
        router_v2 = ContextEMADory2Router(
            hidden_size=d_model,
            k_values=k_values,
            rank=rank,
            alpha_ema=alpha_ema,
            dropout=0.0,
        )
        router_v2.load_state_dict(sd, strict=True)
        t12_ckpt = float(ckpt.get("tau_12", 2.450)) if isinstance(ckpt, Mapping) else 2.450
        t24_ckpt = float(ckpt.get("tau_24", 2.451)) if isinstance(ckpt, Mapping) else 2.451
        tw_ckpt = int(ckpt.get("tail_window", 32)) if isinstance(ckpt, Mapping) else 32
        twt_ckpt = float(ckpt.get("tail_weight", 0.65)) if isinstance(ckpt, Mapping) else 0.65
        return cls(
            version="v2_ema",
            model=router_v2,
            device=dev,
            source_path=ckpt_path,
            sha256=sha,
            hard_pin_ctx_tokens=int(
                hard_pin_ctx_tokens if hard_pin_ctx_tokens is not None else DEFAULT_HARD_PIN_CTX
            ),
            tau_12=float(tau_12 if tau_12 is not None else t12_ckpt),
            tau_24=float(tau_24 if tau_24 is not None else t24_ckpt),
            tail_window=int(tail_window if tail_window is not None else tw_ckpt),
            tail_weight=float(tail_weight if tail_weight is not None else twt_ckpt),
        )

    def _resolve_thresholds_v3(self, stratum: str) -> tuple[float, float]:
        if stratum in self.strata_thresholds:
            ent = self.strata_thresholds[stratum]
            return float(ent["t_1"]), float(ent["t_4"])
        if "general" in self.strata_thresholds:
            ent = self.strata_thresholds["general"]
            return float(ent["t_1"]), float(ent["t_4"])
        return self.default_t1, self.default_t4

    @torch.inference_mode()
    def route_prelude_h13(
        self,
        h13: torch.Tensor,
        prompt_len: int | None = None,
        turn_meta: TurnMetadata | Mapping[str, Any] | None = None,
        stratum: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Route a single prompt from Prelude L0..L13 hidden states `h13` (`[P, D]` or `[1, P, D]`).

        Returns `(k, info)` where `k in {1, 2, 4}` and `info` has full diagnostics.
        """
        if h13.ndim == 2:
            h_3d = h13.unsqueeze(0)
        elif h13.ndim == 3 and int(h13.shape[0]) == 1:
            h_3d = h13
        else:
            raise ValueError(f"route_prelude_h13 expects [P, D] or [1, P, D], got {tuple(h13.shape)}")

        seq_len = int(h_3d.shape[1])
        eff_prompt_len = int(prompt_len) if prompt_len is not None else seq_len
        tm, turn_start_idx = _coerce_turn_metadata(turn_meta, eff_prompt_len, self.hard_pin_ctx_tokens)

        if stratum is None:
            dom = str(turn_meta.get("domain", "")) if isinstance(turn_meta, Mapping) else ""
            tid = str(turn_meta.get("task_id", "")) if isinstance(turn_meta, Mapping) else ""
            resolved_stratum = infer_mondrian_stratum(dom, tid, tm)
        else:
            resolved_stratum = str(stratum)

        h_dev = h_3d.to(device=self.device, dtype=torch.float32)

        if self.version == "v3_corn":
            assert isinstance(self.model, CORNMultiScaleRouterV3)
            lens = torch.tensor([seq_len], dtype=torch.long, device=self.device)
            tstarts = torch.tensor([min(turn_start_idx, max(0, seq_len - 1))], dtype=torch.long, device=self.device)
            meta_t = tm.to_tensor().unsqueeze(0).to(device=self.device)
            out = self.model(h_dev, lens, turn_starts=tstarts, metadata=meta_t, use_aux_bias=False)

            raw_p1 = float(out["p_1"][0].item())
            raw_p2 = float(out["p_2"][0].item())
            cal_p1 = float(self.beta_head1.transform(raw_p1))
            cal_p2 = float(self.beta_head2.transform(raw_p2))
            cal_p4 = cal_p1 * cal_p2
            cal_exp_k = (1.0 - cal_p1) * 1.0 + cal_p1 * (1.0 - cal_p2) * 2.0 + cal_p4 * 4.0

            t_1, t_4 = self._resolve_thresholds_v3(resolved_stratum)
            err_or_retry = (tm.is_post_tool_error > 0.5) or (tm.is_retry_after_fail > 0.5)
            k = decide_depth_2d_cascade(
                cal_p1,
                cal_p2,
                t_1=t_1,
                t_4=t_4,
                is_post_tool_error=(tm.is_post_tool_error > 0.5),
                is_retry_after_fail=(tm.is_retry_after_fail > 0.5),
                prompt_len=eff_prompt_len,
                hard_pin_ctx=self.hard_pin_ctx_tokens,
                is_compaction_turn=tm.is_compaction_turn,
            )
            if tm.is_compaction_turn:
                pin_reason = "hard_pin_compaction_k4"
            elif self.hard_pin_ctx_tokens > 0 and eff_prompt_len >= self.hard_pin_ctx_tokens:
                pin_reason = "hard_pin_long_context_32k_k4"
            elif k == 2 and cal_p4 < t_4 and cal_p1 < t_1 and err_or_retry:
                pin_reason = "safety_floor_tool_error_or_retry_k2"
            else:
                pin_reason = "none"

            return int(k), {
                "router_version": "v3_corn",
                "k": int(k),
                "router_score": round(cal_exp_k, 5),
                "stratum": resolved_stratum,
                "pin_reason": pin_reason,
                "raw_p1": round(raw_p1, 5),
                "raw_p2": round(raw_p2, 5),
                "cal_p1": round(cal_p1, 5),
                "cal_p2": round(cal_p2, 5),
                "cal_p4": round(cal_p4, 5),
                "t_1": round(t_1, 4),
                "t_4": round(t_4, 4),
                "prompt_len": eff_prompt_len,
            }

        # Legacy v2 EMA exact scoring (matching dory2_router.c: NO load_bias!)
        assert isinstance(self.model, ContextEMADory2Router)
        r_v2 = self.model
        x = h_dev
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        h_norm = (x * inv_rms) * r_v2.norm.weight.float()
        h_ema, _ = causal_ema_scan(h_norm, alpha=float(r_v2.alpha_ema), chunk_size=int(r_v2.ema_chunk_size))
        feats = torch.cat([h_norm, h_ema, h_norm - h_ema], dim=-1)
        z = r_v2.bottleneck_norm(r_v2.down_proj(feats))
        h_bot = F.silu(z) * torch.sigmoid(r_v2.gate_proj(z))
        logits = (r_v2.skip_proj(feats) + r_v2.out_proj(h_bot)).float()
        probs = F.softmax(logits, dim=-1)
        dvals = r_v2.depth_values.to(device=self.device, dtype=torch.float32)
        exp_k = (probs * dvals.view(1, 1, -1)).sum(dim=-1)[0]  # [P]

        tail_n = min(seq_len, int(self.tail_window))
        if tail_n == 1:
            tail_exp_k = float(exp_k[-1].item())
        else:
            w_tail = torch.linspace(0.5, 1.5, tail_n, device=self.device, dtype=torch.float32)
            w_tail = w_tail / w_tail.sum()
            tail_exp_k = float((exp_k[-tail_n:] * w_tail).sum().item())
        ema_seq, _ = causal_ema_scan(exp_k.view(1, seq_len, 1), alpha=float(r_v2.alpha_ema))
        seq_ema_exp_k = float(ema_seq[0, -1, 0].item())
        s_prompt = self.tail_weight * tail_exp_k + (1.0 - self.tail_weight) * seq_ema_exp_k

        if tm.is_compaction_turn:
            k = 4
            pin_reason = "hard_pin_compaction_k4"
        elif self.hard_pin_ctx_tokens > 0 and eff_prompt_len >= self.hard_pin_ctx_tokens:
            k = 4
            pin_reason = "hard_pin_long_context_32k_k4"
        elif s_prompt < self.tau_12:
            k = 1
            pin_reason = "none"
        elif s_prompt < self.tau_24:
            k = 2
            pin_reason = "none"
        else:
            k = 4
            pin_reason = "none"

        return int(k), {
            "router_version": "v2_ema",
            "k": int(k),
            "router_score": round(s_prompt, 5),
            "s_prompt": round(s_prompt, 5),
            "tail_expected_k": round(tail_exp_k, 5),
            "seq_ema_expected_k": round(seq_ema_exp_k, 5),
            "tau_12": round(self.tau_12, 4),
            "tau_24": round(self.tau_24, 4),
            "stratum": resolved_stratum,
            "pin_reason": pin_reason,
            "prompt_len": eff_prompt_len,
        }


def load_unified_router(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
    tau_12: float | None = None,
    tau_24: float | None = None,
    tail_window: int | None = None,
    tail_weight: float | None = None,
    hard_pin_ctx_tokens: int | None = None,
) -> UnifiedDory2Router:
    return UnifiedDory2Router.from_checkpoint(
        path,
        device=device,
        tau_12=tau_12,
        tau_24=tau_24,
        tail_window=tail_window,
        tail_weight=tail_weight,
        hard_pin_ctx_tokens=hard_pin_ctx_tokens,
    )


def route_prelude_h13(
    router: UnifiedDory2Router,
    h13: torch.Tensor,
    prompt_len: int | None = None,
    turn_meta: TurnMetadata | Mapping[str, Any] | None = None,
    stratum: str | None = None,
) -> tuple[int, dict[str, Any]]:
    return router.route_prelude_h13(h13, prompt_len=prompt_len, turn_meta=turn_meta, stratum=stratum)
