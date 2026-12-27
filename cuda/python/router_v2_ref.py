"""Inference-only PyTorch reference for ContextEMADory2Router (Router v2) and causal EMA scan."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(x.dtype) * self.weight


def _build_chunk_ema_weights(
    chunk_len: int,
    alpha: float,
    *,
    init_from_first: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    beta = 1.0 - float(alpha)
    idx = torch.arange(chunk_len, device=device, dtype=torch.float32)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    mask = diff >= 0
    powers = torch.pow(
        torch.tensor(beta, device=device, dtype=torch.float32),
        diff.clamp_min(0.0),
    )
    w = torch.where(mask, float(alpha) * powers, torch.zeros_like(powers))
    if init_from_first:
        w[:, 0] = powers[:, 0]
    state_decay = torch.pow(
        torch.tensor(beta, device=device, dtype=torch.float32),
        idx + 1.0,
    ).view(1, chunk_len, 1)
    return w, state_decay


def causal_ema_scan(
    x: torch.Tensor,
    alpha: float = 0.15,
    ema_state: torch.Tensor | None = None,
    *,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact causal exponential moving average along dim=1 for x: [B, T, D]."""
    if x.ndim != 3:
        raise ValueError(f"causal_ema_scan expects 3D [B, T, D] tensor, got shape {tuple(x.shape)}")
    a = float(alpha)
    if not (0.0 < a <= 1.0):
        raise ValueError(f"alpha must be in (0.0, 1.0], got {alpha}")

    bsz, seq_len, hidden = x.shape
    x_f = x.float()
    beta = 1.0 - a

    state: torch.Tensor | None = None
    if ema_state is not None:
        state = ema_state.float().to(device=x.device)
        if state.ndim == 3 and state.shape[1] == 1:
            state = state.squeeze(1)

    if seq_len == 0:
        out_state = state if state is not None else torch.zeros((bsz, hidden), device=x.device, dtype=torch.float32)
        return x_f, out_state

    if seq_len == 1:
        x0 = x_f[:, 0, :]
        ema_0 = x0 if state is None else (beta * state + a * x0)
        return ema_0.unsqueeze(1), ema_0

    csz = max(1, int(chunk_size))
    chunks: list[torch.Tensor] = []
    cached_w_cont: torch.Tensor | None = None
    cached_d_cont: torch.Tensor | None = None

    for s0 in range(0, seq_len, csz):
        s1 = min(seq_len, s0 + csz)
        clen = s1 - s0
        xc = x_f[:, s0:s1, :]
        if state is None:
            w, _ = _build_chunk_ema_weights(clen, a, init_from_first=True, device=x.device)
            ec = torch.matmul(w, xc)
        else:
            if clen == csz and cached_w_cont is not None and cached_d_cont is not None:
                w, d_vec = cached_w_cont, cached_d_cont
            else:
                w, d_vec = _build_chunk_ema_weights(clen, a, init_from_first=False, device=x.device)
                if clen == csz:
                    cached_w_cont, cached_d_cont = w, d_vec
            ec = torch.matmul(w, xc) + d_vec * state.unsqueeze(1)
        state = ec[:, -1, :]
        chunks.append(ec)

    ema_out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)
    assert state is not None
    return ema_out, state


@dataclass
class RouterV2Output:
    logits: torch.Tensor
    biased_logits: torch.Tensor
    probs: torch.Tensor
    k_selected: torch.Tensor
    entropy: torch.Tensor
    expected_k: torch.Tensor
    ema_state: torch.Tensor | None = None
    norm_expected_k: torch.Tensor | None = None


class ContextEMADory2Router(nn.Module):
    """Streaming O(D) Context-EMA Router v2 with gated low-rank bottleneck MLP."""

    def __init__(
        self,
        hidden_size: int,
        *,
        k_values: Sequence[int] = (1, 2, 3, 4),
        rank: int = 64,
        alpha_ema: float = 0.15,
        rms_norm_eps: float = 1e-5,
        dropout: float = 0.0,
        ema_chunk_size: int = 128,
    ) -> None:
        super().__init__()
        vals = tuple(int(k) for k in k_values)
        if len(vals) < 2 or any(vals[i] >= vals[i + 1] for i in range(len(vals) - 1)):
            raise ValueError(f"k_values must be strictly ascending with >= 2 elements, got {vals!r}")
        self.hidden_size = int(hidden_size)
        self.k_values = vals
        self.num_classes = len(vals)
        self.k_min = vals[0]
        self.k_max = vals[-1]
        self.rank = int(rank)
        self.alpha_ema = float(alpha_ema)
        self.ema_chunk_size = max(1, int(ema_chunk_size))

        feat_dim = 3 * self.hidden_size
        self.norm = RMSNorm(self.hidden_size, eps=float(rms_norm_eps))
        self.down_proj = nn.Linear(feat_dim, self.rank, bias=True)
        self.bottleneck_norm = nn.LayerNorm(self.rank)
        self.gate_proj = nn.Linear(self.rank, self.rank, bias=True)
        self.dropout = nn.Dropout(p=float(dropout))
        self.out_proj = nn.Linear(self.rank, self.num_classes, bias=False)
        self.skip_proj = nn.Linear(feat_dim, self.num_classes, bias=True)

        nn.init.normal_(self.down_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(feat_dim)))
        nn.init.zeros_(self.down_proj.bias)
        nn.init.normal_(self.gate_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(self.rank)))
        nn.init.zeros_(self.gate_proj.bias)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.skip_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.skip_proj.bias)

        self.register_buffer("load_bias", torch.zeros(self.num_classes, dtype=torch.float32))
        self.register_buffer("depth_values", torch.tensor([float(k) for k in vals], dtype=torch.float32))
        self.register_buffer("depth_values_long", torch.tensor([int(k) for k in vals], dtype=torch.long))

    def forward(
        self,
        h_in: torch.Tensor,
        *,
        ema_state: torch.Tensor | None = None,
        tau: float = 1.0,
        hard: bool = True,
        use_gumbel: bool = False,
    ) -> RouterV2Output:
        del hard, use_gumbel
        tau_f = max(float(tau), 1e-4)
        h_norm = self.norm(h_in).float()
        if h_norm.ndim == 2:
            st_in = ema_state.unsqueeze(0) if (ema_state is not None and ema_state.ndim == 1) else ema_state
            h_ema_3d, st_3d = causal_ema_scan(
                h_norm.unsqueeze(0), alpha=self.alpha_ema, ema_state=st_in, chunk_size=self.ema_chunk_size
            )
            h_ema, next_state = h_ema_3d.squeeze(0), st_3d.squeeze(0)
        else:
            h_ema, next_state = causal_ema_scan(
                h_norm, alpha=self.alpha_ema, ema_state=ema_state, chunk_size=self.ema_chunk_size
            )
        feats = torch.cat([h_norm, h_ema, h_norm - h_ema], dim=-1)
        param_dtype = self.down_proj.weight.dtype
        feats_in = feats.to(dtype=param_dtype) if feats.dtype != param_dtype else feats

        z = self.bottleneck_norm(self.down_proj(feats_in))
        h_bot = self.dropout(F.silu(z) * torch.sigmoid(self.gate_proj(z)))
        logits = (self.skip_proj(feats_in) + self.out_proj(h_bot)).float()

        probs = F.softmax(logits / tau_f, dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1)
        dvals = self.depth_values.to(probs.device)
        expected_k = (probs * dvals).sum(dim=-1)
        norm_expected_k = (expected_k - float(self.k_min)) / max(1.0, float(self.k_max - self.k_min))

        sel_logits = logits + self.load_bias.detach().to(logits.device)
        idx = sel_logits.argmax(dim=-1)
        k_selected = self.depth_values_long.to(idx.device)[idx]

        return RouterV2Output(
            logits=logits,
            biased_logits=sel_logits,
            probs=probs,
            k_selected=k_selected,
            entropy=entropy,
            expected_k=expected_k,
            ema_state=next_state,
            norm_expected_k=norm_expected_k,
        )
