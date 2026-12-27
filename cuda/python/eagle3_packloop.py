"""Lossless High-MFU Acceleration Primitives for NVIDIA Dory 2.0 4B.

Implements the five production acceleration primitives derived from Dory 2.0 4B's
verified architecture (`specs/dory2_bf16/config.json`) and High-MFU Lossless
Acceleration roofline analysis:

1. `DirectEAGLE3Drafter` + `FrequencyPrunedDraftHead`:
   1-layer EAGLE-3 drafter fusing `[h_prelude, h_core_mid, h_coda] -> d_model=3072`
   with a 32,768-token frequency-pruned draft head (`c_d ~= 0.028`, ~16x cheaper
   than `K=1` self-speculation) and bidirectional full<->draft vocab projection so
   Leviathan/Chen rejection sampling against `K=4`'s full 131,072 LM head remains
   100% mathematically lossless.
2. `M3TreeWYVerifier`:
   Rank-3 (`M=3`) Householder TreeWY verifier generalizing TreeWY (arXiv:2608.20961)
   to Dory 2.0's Gated DeltaProduct (GDP) with ancestor-indexed 4-tap Conv1d
   correction, `N <= 16` SMEM/LDS budget enforcement (L4 100 KiB / Radeon Pro VII
   64 KiB), single-pass `(I + diag(beta) * G_tree) V_tilde = R` triangular solve
   across `3N` virtual steps, and ancestor-only continuation state reconstruction.
3. `PackLoopScheduler` + `compute_verify_cost_breakeven`:
   `Q=4` intra-request row-packed multi-loop scheduler on deep loops `r in {2,3,4}`
   cutting KV layer-reads `15 -> 8.25` (`45%`) and GDP DRAM traffic `56 -> 31.25`
   R+W/tok (`44.2%`), paired with the Core Weight Conservation Law guard (rejecting
   naive inter-request fixed-`K=4` staggering) and heterogeneous CDB Refill batching
   `K_acc = clamp(W // 2, 16, 64)` (never `K_acc = 1`).
4. `AdaptiveConfidenceDraftStopper`:
   Dynamic confidence/margin draft halter enforcing `gamma_min <= step <= gamma_cap`
   under lossless `K=4` verification to prevent static `gamma=20..30` throughput
   collapse while capturing long streaks when `alpha = 0.95..0.97`.
5. `ThreeRegimeReLU2Dispatcher`:
   Predictor-free exact `ReLU^2` `down_proj` dispatch across `L4 FP8`, `L4 W4A16`,
   `HBM2E FP8`, and `Radeon Pro VII (gfx906)` (`SpUn` for `M <= 12` rejecting
   FWHT-rotated FITQ tiles, `Dense` in mid-batch dead zones, `SpTS` for compute-
   bound chunks).
"""

from __future__ import annotations

import json
import math
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Verified Dory 2.0 4B Architectural Constants (specs/dory2_bf16/config.json)
# ---------------------------------------------------------------------------
DORY2_D_MODEL: int = 3072
DORY2_FULL_VOCAB_SIZE: int = 131072
DORY2_DRAFT_VOCAB_SIZE: int = 32768
DORY2_INTERMEDIATE_SIZE: int = 12288
DORY2_NUM_ATTN_HEADS: int = 24
DORY2_NUM_KV_HEADS: int = 8
DORY2_HEAD_DIM: int = 128
DORY2_RMS_NORM_EPS: float = 1e-5

DORY2_GDP_NUM_VALUE_HEADS: int = 96
DORY2_GDP_VALUE_HEAD_DIM: int = 32
DORY2_GDP_NUM_KEY_HEADS: int = 8
DORY2_GDP_KEY_HEAD_DIM: int = 64
DORY2_GDP_HOUSEHOLDER_M: int = 3
DORY2_GDP_CONV_KERNEL: int = 4
DORY2_GDP_CONV_DIM: int = (
    DORY2_GDP_HOUSEHOLDER_M * DORY2_GDP_NUM_VALUE_HEADS * DORY2_GDP_VALUE_HEAD_DIM
    + (DORY2_GDP_HOUSEHOLDER_M + 1) * DORY2_GDP_NUM_KEY_HEADS * DORY2_GDP_KEY_HEAD_DIM
)  # 11,264

DORY2_N_INPUT_LAYERS: int = 14
DORY2_N_CORE_LAYERS: int = 24
DORY2_N_OUTPUT_LAYERS: int = 14
DORY2_N_LOOPS: int = 4

DORY2_INPUT_FULL_ATTN: int = 2
DORY2_CORE_FULL_ATTN: int = 3
DORY2_OUTPUT_FULL_ATTN: int = 1

DORY2_INPUT_GDP: int = 6
DORY2_CORE_GDP: int = 11
DORY2_OUTPUT_GDP: int = 6

DORY2_INPUT_MLP: int = 6
DORY2_CORE_MLP: int = 10
DORY2_OUTPUT_MLP: int = 7

DORY2_TREEWY_MAX_NODES: int = 16
L4_SMEM_BYTES: int = 100 * 1024
GFX906_LDS_BYTES: int = 64 * 1024


class _RMSNorm(nn.Module):
    """Dory 2.0 pre-norm RMSNorm (`weight` only, no bias, FP32 variance)."""

    def __init__(self, dim: int, eps: float = DORY2_RMS_NORM_EPS) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rstd * self.weight.float()).to(x.dtype)


# ===========================================================================
# 1. DirectEAGLE3Drafter + FrequencyPrunedDraftHead
# ===========================================================================


@dataclass
class DraftVocabCoverageReport:
    """Coverage audit of a pruned draft vocabulary against token streams."""

    total_tokens: int
    covered_tokens: int
    oov_tokens: int
    coverage_rate: float
    unique_tokens: int
    unique_covered: int
    unique_coverage_rate: float
    top_missed_token_ids: list[tuple[int, int]]
    per_category: dict[str, dict[str, float | int]] = field(default_factory=dict)


@dataclass
class LosslessVerifyResult:
    """Result of exact Leviathan/Chen verification over `gamma` drafted tokens."""

    accepted_tokens: list[int]
    num_draft_accepted: int
    total_emitted: int
    bonus_token_id: int
    rejected_at: int | None


@dataclass
class DraftStepResult:
    """Output of multi-step EAGLE-3 autoregressive drafting."""

    draft_token_ids: torch.Tensor  # [B, L] in full vocabulary IDs
    draft_logits: torch.Tensor  # [B, L, draft_vocab_size]
    confidences: list[float]
    margins: list[float]
    stopped_reason: str


class FrequencyPrunedDraftHead(nn.Module):
    """Frequency-pruned LM head (`32,768` subset of Dory 2.0's `131,072` vocab).

    Maintains bidirectional `draft_to_full` and `full_to_draft` index maps and
    projects draft probabilities cleanly into full-vocabulary space (`q(x) = 0`
    for `x` outside the pruned draft subset) so Leviathan/Chen rejection sampling
    against `K=4`'s full `131,072` LM head is 100% mathematically lossless across
    ALL `131,072` tokens—including tokens absent from the draft head.
    """

    def __init__(
        self,
        d_model: int = DORY2_D_MODEL,
        full_vocab_size: int = DORY2_FULL_VOCAB_SIZE,
        draft_vocab_size: int = DORY2_DRAFT_VOCAB_SIZE,
        *,
        draft_token_ids: Sequence[int] | torch.Tensor | None = None,
        allow_oov_bin: bool = False,
    ) -> None:
        super().__init__()
        if allow_oov_bin:
            raise ValueError(
                "OOV_BIN token is strictly forbidden in EAGLE-3.1: Case A "
                "(q_A(d2t[i]) = softmax(z_d)_i, q_A(OOV) = 0) strictly dominates "
                "Case B (OOV_BIN) in acceptance rate while remaining 100% lossless. "
                "Use the 1-scalar auxiliary OOV-risk head (halt if > 0.35) instead."
            )
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if full_vocab_size <= 0:
            raise ValueError(f"full_vocab_size must be positive, got {full_vocab_size}")
        if not (1 <= draft_vocab_size <= full_vocab_size):
            raise ValueError(
                f"draft_vocab_size must satisfy 1 <= {draft_vocab_size} <= {full_vocab_size}"
            )

        self.d_model = int(d_model)
        self.full_vocab_size = int(full_vocab_size)
        self.draft_vocab_size = int(draft_vocab_size)
        self.lm_head = nn.Linear(self.d_model, self.draft_vocab_size, bias=False)

        self.register_buffer(
            "draft_to_full",
            torch.arange(self.draft_vocab_size, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "full_to_draft",
            torch.full((self.full_vocab_size,), -1, dtype=torch.long),
            persistent=True,
        )
        if draft_token_ids is not None:
            self.set_draft_vocab(draft_token_ids)
        else:
            self.full_to_draft[: self.draft_vocab_size] = torch.arange(
                self.draft_vocab_size, dtype=torch.long
            )

    @classmethod
    def from_token_frequencies(
        cls,
        d_model: int,
        token_counts: Mapping[int, int] | torch.Tensor,
        *,
        full_vocab_size: int = DORY2_FULL_VOCAB_SIZE,
        draft_vocab_size: int = DORY2_DRAFT_VOCAB_SIZE,
    ) -> "FrequencyPrunedDraftHead":
        """Build a pruned draft head keeping the top-frequency `draft_vocab_size` tokens."""
        counts = torch.zeros(full_vocab_size, dtype=torch.long)
        if isinstance(token_counts, torch.Tensor):
            if token_counts.numel() != full_vocab_size:
                raise ValueError(
                    f"token_counts length {token_counts.numel()} != full_vocab_size {full_vocab_size}"
                )
            counts.copy_(token_counts.to(dtype=torch.long).reshape(-1))
        else:
            for tid, cnt in token_counts.items():
                if not (0 <= int(tid) < full_vocab_size):
                    raise ValueError(f"token id {tid} out of range [0, {full_vocab_size})")
                counts[int(tid)] += int(cnt)

        indices = torch.arange(full_vocab_size, dtype=torch.long)
        order = torch.argsort(counts, descending=True, stable=True)
        top_ids = indices[order[:draft_vocab_size]]
        return cls(
            d_model=d_model,
            full_vocab_size=full_vocab_size,
            draft_vocab_size=draft_vocab_size,
            draft_token_ids=top_ids,
        )

    def set_draft_vocab(self, draft_token_ids: Sequence[int] | torch.Tensor) -> None:
        """Replace bidirectional `draft_to_full` and `full_to_draft` maps."""
        ids = (
            draft_token_ids.detach().to(dtype=torch.long).reshape(-1)
            if isinstance(draft_token_ids, torch.Tensor)
            else torch.tensor(list(draft_token_ids), dtype=torch.long)
        )
        if ids.numel() != self.draft_vocab_size:
            raise ValueError(
                f"Expected {self.draft_vocab_size} draft_token_ids, got {ids.numel()}"
            )
        if int(ids.min().item()) < 0 or int(ids.max().item()) >= self.full_vocab_size:
            raise ValueError(
                f"draft_token_ids must be in [0, {self.full_vocab_size - 1}]"
            )
        if torch.unique(ids).numel() != self.draft_vocab_size:
            raise ValueError("draft_token_ids must contain unique token IDs")

        device = self.draft_to_full.device
        ids = ids.to(device)
        self.draft_to_full.copy_(ids)
        self.full_to_draft.fill_(-1)
        self.full_to_draft[ids] = torch.arange(
            self.draft_vocab_size, dtype=torch.long, device=device
        )

    @torch.no_grad()
    def init_from_full_lm_head(self, full_lm_head_weight: torch.Tensor) -> None:
        """Initialize pruned draft head weights by slicing `K=4`'s full LM head."""
        if full_lm_head_weight.shape != (self.full_vocab_size, self.d_model):
            raise ValueError(
                f"Expected full LM head shape {(self.full_vocab_size, self.d_model)}, "
                f"got {tuple(full_lm_head_weight.shape)}"
            )
        self.lm_head.weight.copy_(
            full_lm_head_weight.index_select(
                0, self.draft_to_full.to(full_lm_head_weight.device)
            )
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def map_draft_to_full(self, draft_ids: torch.Tensor) -> torch.Tensor:
        if draft_ids.numel() > 0:
            if (
                int(draft_ids.min().item()) < 0
                or int(draft_ids.max().item()) >= self.draft_vocab_size
            ):
                raise ValueError(
                    f"draft_ids out of bounds for draft_vocab_size={self.draft_vocab_size}"
                )
        return self.draft_to_full[
            draft_ids.to(device=self.draft_to_full.device, dtype=torch.long)
        ]

    def map_full_to_draft(self, full_ids: torch.Tensor) -> torch.Tensor:
        if full_ids.numel() > 0:
            if (
                int(full_ids.min().item()) < 0
                or int(full_ids.max().item()) >= self.full_vocab_size
            ):
                raise ValueError(
                    f"full_ids out of bounds for full_vocab_size={self.full_vocab_size}"
                )
        return self.full_to_draft[
            full_ids.to(device=self.full_to_draft.device, dtype=torch.long)
        ]

    def project_draft_probs_to_full(
        self,
        draft_logits: torch.Tensor,
        *,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Project draft logits `[..., V_draft]` into full-vocab probabilities `[..., V_full]`.

        Tokens absent from `draft_to_full` receive exact probability `0.0`, preserving
        exact total probability mass `1.0` and guaranteeing mathematically lossless
        Leviathan/Chen speculative verification across all `full_vocab_size` tokens.
        """
        if draft_logits.shape[-1] != self.draft_vocab_size:
            raise ValueError(
                f"Expected draft_logits last dim {self.draft_vocab_size}, got {draft_logits.shape[-1]}"
            )
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0, got {temperature}")

        logits_f = draft_logits.float()
        if temperature == 0.0:
            top_idx = torch.argmax(logits_f, dim=-1, keepdim=True)
            q_draft = torch.zeros_like(logits_f)
            q_draft.scatter_(-1, top_idx, 1.0)
        else:
            q_draft = F.softmax(logits_f / float(temperature), dim=-1)

        out_shape = (*logits_f.shape[:-1], self.full_vocab_size)
        q_full = torch.zeros(out_shape, dtype=torch.float32, device=logits_f.device)
        idx = self.draft_to_full.to(logits_f.device)
        expand_shape = (*([1] * (logits_f.ndim - 1)), self.draft_vocab_size)
        idx_exp = idx.view(*expand_shape).expand_as(q_draft)
        q_full.scatter_(-1, idx_exp, q_draft)
        return q_full

    def lossless_rejection_sample_step(
        self,
        target_logits: torch.Tensor,
        draft_logits: torch.Tensor,
        draft_full_token_id: int,
        *,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[bool, int]:
        """Single-position lossless Leviathan/Chen rejection sampling against full `K=4` logits."""
        if target_logits.ndim != 1 or target_logits.shape[0] != self.full_vocab_size:
            raise ValueError(
                f"Expected target_logits shape ({self.full_vocab_size},), got {tuple(target_logits.shape)}"
            )
        if draft_logits.ndim != 1 or draft_logits.shape[0] != self.draft_vocab_size:
            raise ValueError(
                f"Expected draft_logits shape ({self.draft_vocab_size},), got {tuple(draft_logits.shape)}"
            )
        if not (0 <= int(draft_full_token_id) < self.full_vocab_size):
            raise ValueError(
                f"draft_full_token_id={draft_full_token_id} out of range [0, {self.full_vocab_size})"
            )

        if temperature == 0.0:
            target_tok = int(torch.argmax(target_logits.float()).item())
            if int(draft_full_token_id) == target_tok:
                return True, target_tok
            return False, target_tok

        p_full = F.softmax(target_logits.float() / float(temperature), dim=-1)
        q_full = self.project_draft_probs_to_full(draft_logits, temperature=temperature)

        p_x = float(p_full[int(draft_full_token_id)].item())
        q_x = float(q_full[int(draft_full_token_id)].item())
        accept_prob = min(1.0, p_x / q_x) if q_x > 0.0 else 0.0

        u = float(torch.rand((), generator=generator, device=p_full.device).item())
        if u < accept_prob:
            return True, int(draft_full_token_id)

        residual = torch.clamp(p_full - q_full, min=0.0)
        z = float(residual.sum().item())
        if z <= 1e-12:
            probs = p_full
        else:
            probs = residual / z
        sampled = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
        return False, sampled

    def lossless_verify_sequence(
        self,
        target_logits: torch.Tensor,
        draft_logits: torch.Tensor,
        draft_full_token_ids: Sequence[int] | torch.Tensor,
        *,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> LosslessVerifyResult:
        """Verify `gamma` draft tokens against `K=4` logits `[gamma + 1, full_vocab_size]`."""
        draft_ids_list = (
            [int(x) for x in draft_full_token_ids.reshape(-1).tolist()]
            if isinstance(draft_full_token_ids, torch.Tensor)
            else [int(x) for x in draft_full_token_ids]
        )
        gamma = len(draft_ids_list)
        if target_logits.shape != (gamma + 1, self.full_vocab_size):
            raise ValueError(
                f"Expected target_logits shape {(gamma + 1, self.full_vocab_size)}, "
                f"got {tuple(target_logits.shape)}"
            )
        if draft_logits.shape != (gamma, self.draft_vocab_size):
            raise ValueError(
                f"Expected draft_logits shape {(gamma, self.draft_vocab_size)}, "
                f"got {tuple(draft_logits.shape)}"
            )

        accepted: list[int] = []
        for i in range(gamma):
            ok, tok = self.lossless_rejection_sample_step(
                target_logits[i],
                draft_logits[i],
                draft_ids_list[i],
                temperature=temperature,
                generator=generator,
            )
            accepted.append(tok)
            if not ok:
                return LosslessVerifyResult(
                    accepted_tokens=accepted,
                    num_draft_accepted=i,
                    total_emitted=len(accepted),
                    bonus_token_id=tok,
                    rejected_at=i,
                )

        if temperature == 0.0:
            bonus = int(torch.argmax(target_logits[gamma].float()).item())
        else:
            p_bonus = F.softmax(target_logits[gamma].float() / float(temperature), dim=-1)
            bonus = int(torch.multinomial(p_bonus, num_samples=1, generator=generator).item())
        accepted.append(bonus)
        return LosslessVerifyResult(
            accepted_tokens=accepted,
            num_draft_accepted=gamma,
            total_emitted=len(accepted),
            bonus_token_id=bonus,
            rejected_at=None,
        )

    def audit_draft_vocab_coverage(
        self,
        token_ids: Sequence[int] | torch.Tensor | Mapping[str, Sequence[int] | torch.Tensor],
        *,
        categories: Sequence[str] | None = None,
        top_k_missed: int = 10,
    ) -> DraftVocabCoverageReport:
        """Report draft-vocabulary coverage on code/reasoning/general token streams."""
        per_category_streams: dict[str, list[int]] = {}
        flat_tokens: list[int] = []

        if isinstance(token_ids, Mapping):
            for cat, seq in token_ids.items():
                vals = (
                    [int(x) for x in seq.reshape(-1).tolist()]
                    if isinstance(seq, torch.Tensor)
                    else [int(x) for x in seq]
                )
                per_category_streams[str(cat)] = vals
                flat_tokens.extend(vals)
        else:
            flat_tokens = (
                [int(x) for x in token_ids.reshape(-1).tolist()]
                if isinstance(token_ids, torch.Tensor)
                else [int(x) for x in token_ids]
            )
            if categories is not None:
                if len(categories) != len(flat_tokens):
                    raise ValueError(
                        f"categories length {len(categories)} != token_ids length {len(flat_tokens)}"
                    )
                for tid, cat in zip(flat_tokens, categories):
                    per_category_streams.setdefault(str(cat), []).append(tid)

        full_to_draft_cpu = self.full_to_draft.detach().cpu()

        def _score_stream(stream: list[int]) -> tuple[int, int, int, int, Counter[int]]:
            total = len(stream)
            covered = 0
            missed_counts: Counter[int] = Counter()
            uniq_all: set[int] = set()
            uniq_cov: set[int] = set()
            for tid in stream:
                if not (0 <= tid < self.full_vocab_size):
                    raise ValueError(f"Token id {tid} out of range [0, {self.full_vocab_size})")
                uniq_all.add(tid)
                if int(full_to_draft_cpu[tid].item()) >= 0:
                    covered += 1
                    uniq_cov.add(tid)
                else:
                    missed_counts[tid] += 1
            return total, covered, len(uniq_all), len(uniq_cov), missed_counts

        total, covered, uniq_total, uniq_cov, missed = _score_stream(flat_tokens)
        per_cat_report: dict[str, dict[str, float | int]] = {}
        for cat, stream in per_category_streams.items():
            c_tot, c_cov, c_u_tot, c_u_cov, _ = _score_stream(stream)
            per_cat_report[cat] = {
                "total_tokens": c_tot,
                "covered_tokens": c_cov,
                "oov_tokens": c_tot - c_cov,
                "coverage_rate": (c_cov / c_tot) if c_tot > 0 else 1.0,
                "unique_tokens": c_u_tot,
                "unique_covered": c_u_cov,
                "unique_coverage_rate": (c_u_cov / c_u_tot) if c_u_tot > 0 else 1.0,
            }

        return DraftVocabCoverageReport(
            total_tokens=total,
            covered_tokens=covered,
            oov_tokens=total - covered,
            coverage_rate=(covered / total) if total > 0 else 1.0,
            unique_tokens=uniq_total,
            unique_covered=uniq_cov,
            unique_coverage_rate=(uniq_cov / uniq_total) if uniq_total > 0 else 1.0,
            top_missed_token_ids=missed.most_common(max(0, int(top_k_missed))),
            per_category=per_cat_report,
        )


class DirectEAGLE3Drafter(nn.Module):
    """Lightweight 1-layer Direct EAGLE-3 drafter with 32K pruned head for Dory 2.0 4B.

    Fuses multi-layer `K=4` hidden states `[h_prelude, h_core_mid, h_coda] -> d_model`,
    combines with shifted token embeddings, runs a single NoPE GQA attention + `ReLU^2`
    MLP layer with KV caching, and projects through `FrequencyPrunedDraftHead`.
    At Dory 2.0 4B geometry (`d_model=3072`, `draft_vocab_size=32768`), per-step
    active weight cost is `c_d ~= 0.028` of a `K=4` decode step (~16x cheaper than
    `K=1` self-speculation).
    """

    def __init__(
        self,
        d_model: int = DORY2_D_MODEL,
        full_vocab_size: int = DORY2_FULL_VOCAB_SIZE,
        draft_vocab_size: int = DORY2_DRAFT_VOCAB_SIZE,
        *,
        num_heads: int = DORY2_NUM_ATTN_HEADS,
        num_kv_heads: int = DORY2_NUM_KV_HEADS,
        head_dim: int | None = None,
        intermediate_size: int | None = None,
        num_fused_layers: int = 3,
        rms_norm_eps: float = DORY2_RMS_NORM_EPS,
        draft_token_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0 and head_dim is None:
            raise ValueError(
                f"d_model={d_model} must be divisible by num_heads={num_heads} when head_dim is None"
            )
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_heads={num_heads} must be divisible by num_kv_heads={num_kv_heads}"
            )
        if num_fused_layers < 1:
            raise ValueError(f"num_fused_layers must be >= 1, got {num_fused_layers}")

        self.d_model = int(d_model)
        self.full_vocab_size = int(full_vocab_size)
        self.draft_vocab_size = int(draft_vocab_size)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim) if head_dim is not None else (self.d_model // self.num_heads)
        self.intermediate_size = (
            int(intermediate_size) if intermediate_size is not None else (4 * self.d_model)
        )
        self.num_fused_layers = int(num_fused_layers)

        # Multi-layer K=4 feature fusion: [h_prelude, h_core_mid, h_coda] -> d_model
        self.feature_norms = nn.ModuleList(
            [_RMSNorm(self.d_model, eps=rms_norm_eps) for _ in range(self.num_fused_layers)]
        )
        self.fc_fuse = nn.Linear(self.num_fused_layers * self.d_model, self.d_model, bias=False)

        # EAGLE-3 input merge: [RMSNorm(embed(tok)), RMSNorm(prev_hidden)] -> d_model
        self.embed_norm = _RMSNorm(self.d_model, eps=rms_norm_eps)
        self.hidden_norm = _RMSNorm(self.d_model, eps=rms_norm_eps)
        self.input_proj = nn.Linear(2 * self.d_model, self.d_model, bias=False)

        # Single NoPE GQA attention layer (matching Dory 2.0 full_attention geometry)
        self.attn_norm = _RMSNorm(self.d_model, eps=rms_norm_eps)
        self.q_proj = nn.Linear(self.d_model, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.d_model, bias=False)

        # Single squared-ReLU MLP layer (matching Dory 2.0 MLP geometry)
        self.mlp_norm = _RMSNorm(self.d_model, eps=rms_norm_eps)
        self.up_proj = nn.Linear(self.d_model, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.d_model, bias=False)

        self.final_norm = _RMSNorm(self.d_model, eps=rms_norm_eps)
        self.draft_head = FrequencyPrunedDraftHead(
            d_model=self.d_model,
            full_vocab_size=self.full_vocab_size,
            draft_vocab_size=self.draft_vocab_size,
            draft_token_ids=draft_token_ids,
        )

    def fuse_target_features(
        self,
        h_prelude: torch.Tensor,
        h_core_mid: torch.Tensor,
        h_coda: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse `[h_prelude, h_core_mid, h_coda]` (`[B, T, d_model]` each) into `[B, T, d_model]`."""
        feats = (h_prelude, h_core_mid, h_coda)
        if len(feats) != self.num_fused_layers:
            raise ValueError(
                f"Expected {self.num_fused_layers} target feature tensors, got {len(feats)}"
            )
        normed = [norm(f) for norm, f in zip(self.feature_norms, feats)]
        return self.fc_fuse(torch.cat(normed, dim=-1))

    def _attention(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        past_len = 0
        if past_kv is not None:
            k_past, v_past = past_kv
            past_len = k_past.shape[2]
            k = torch.cat([k_past, k], dim=2)
            v = torch.cat([v_past, v], dim=2)

        next_kv = (k, v) if use_cache else None
        kv_len = k.shape[2]

        gqa_repeat = self.num_heads // self.num_kv_heads
        if gqa_repeat > 1:
            k_exp = k.repeat_interleave(gqa_repeat, dim=1)
            v_exp = v.repeat_interleave(gqa_repeat, dim=1)
        else:
            k_exp, v_exp = k, v

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * scale

        if seq_len > 1:
            q_pos = torch.arange(past_len, past_len + seq_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(kv_len, device=x.device).unsqueeze(0)
            causal_mask = k_pos > q_pos
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_probs = F.softmax(scores, dim=-1).to(v_exp.dtype)
        out = torch.matmul(attn_probs, v_exp)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out), next_kv

    def forward(
        self,
        token_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Run 1 EAGLE-3 drafter step/chunk returning `(next_hidden, draft_logits, next_kv)`."""
        if token_embeds.shape != hidden_states.shape:
            raise ValueError(
                f"token_embeds shape {tuple(token_embeds.shape)} != "
                f"hidden_states shape {tuple(hidden_states.shape)}"
            )
        merged = self.input_proj(
            torch.cat([self.embed_norm(token_embeds), self.hidden_norm(hidden_states)], dim=-1)
        )
        h = merged
        attn_out, next_kv = self._attention(self.attn_norm(h), past_kv=past_kv, use_cache=use_cache)
        h = h + attn_out
        mlp_act = F.relu(self.up_proj(self.mlp_norm(h))).square()
        h = h + self.down_proj(mlp_act)
        next_hidden = self.final_norm(h)
        draft_logits = self.draft_head(next_hidden)
        return next_hidden, draft_logits, next_kv

    @torch.no_grad()
    def draft_steps(
        self,
        fused_hidden: torch.Tensor,
        last_token_ids: torch.Tensor,
        embed_fn: Callable[[torch.Tensor], torch.Tensor],
        gamma: int,
        *,
        temperature: float = 0.0,
        stopper: "AdaptiveConfidenceDraftStopper | None" = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[DraftStepResult, tuple[torch.Tensor, torch.Tensor] | None]:
        """Autoregressively draft up to `gamma` full-vocab tokens using the 32K head."""
        if gamma < 1:
            raise ValueError(f"gamma must be >= 1, got {gamma}")
        if fused_hidden.ndim != 3 or fused_hidden.shape[1] != 1:
            raise ValueError(
                f"fused_hidden must have shape [B, 1, d_model], got {tuple(fused_hidden.shape)}"
            )

        cur_hidden = fused_hidden
        cur_tok = last_token_ids.reshape(-1, 1)
        cur_kv = past_kv

        if stopper is not None:
            stopper.reset()

        drafted_full: list[torch.Tensor] = []
        drafted_logits: list[torch.Tensor] = []
        confidences: list[float] = []
        margins: list[float] = []
        stopped_reason = "gamma_cap_reached"

        for step_idx in range(1, gamma + 1):
            tok_emb = embed_fn(cur_tok)
            cur_hidden, step_logits, cur_kv = self.forward(
                tok_emb, cur_hidden, past_kv=cur_kv, use_cache=True
            )
            step_logits_2d = step_logits[:, 0, :]
            drafted_logits.append(step_logits_2d)

            if temperature == 0.0:
                draft_idx = torch.argmax(step_logits_2d, dim=-1)
                probs = F.softmax(step_logits_2d.float(), dim=-1)
            else:
                probs = F.softmax(step_logits_2d.float() / float(temperature), dim=-1)
                draft_idx = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)

            top2 = torch.topk(probs[0], k=min(2, self.draft_vocab_size)).values
            conf = float(top2[0].item())
            marg = float((top2[0] - top2[1]).item()) if top2.numel() > 1 else conf
            confidences.append(conf)
            margins.append(marg)

            full_tok = self.draft_head.map_draft_to_full(draft_idx)
            drafted_full.append(full_tok)
            cur_tok = full_tok.unsqueeze(-1)

            if stopper is not None:
                decision = stopper.step_check(confidence=conf, margin=marg, step=step_idx)
                if decision.should_stop:
                    stopped_reason = decision.reason
                    break

        result = DraftStepResult(
            draft_token_ids=torch.stack(drafted_full, dim=1),
            draft_logits=torch.stack(drafted_logits, dim=1),
            confidences=confidences,
            margins=margins,
            stopped_reason=stopped_reason,
        )
        return result, cur_kv

    def estimate_relative_draft_cost(self) -> dict[str, float]:
        """Analytical active-weight cost `c_d` relative to Dory 2.0 4B `K=4` and `K=1`.

        Computes the exact per-draft-step weight traffic of this 1-layer EAGLE-3
        drafter + pruned head versus Dory 2.0 4B's active layer passes (`K=4`: 124
        layer passes + 131K head ~= 7.84B active weight-reads; `K=1`: 52 layer passes
        + 131K head ~= 3.53B active weight-reads).
        """
        per_step_params = (
            self.input_proj.weight.numel()
            + self.q_proj.weight.numel()
            + self.k_proj.weight.numel()
            + self.v_proj.weight.numel()
            + self.o_proj.weight.numel()
            + self.up_proj.weight.numel()
            + self.down_proj.weight.numel()
            + self.draft_head.lm_head.weight.numel()
        )
        d = self.d_model
        inter = self.intermediate_size
        mlp_params = 2 * d * inter
        attn_params = (
            self.num_heads * self.head_dim
            + 2 * self.num_kv_heads * self.head_dim
            + self.num_heads * self.head_dim
        ) * d
        gdp_params = int(round((17792.0 / 3072.0) * d * d))
        full_head_params = d * self.full_vocab_size

        k4_mlp = DORY2_INPUT_MLP + DORY2_N_LOOPS * DORY2_CORE_MLP + DORY2_OUTPUT_MLP
        k4_attn = (
            DORY2_INPUT_FULL_ATTN
            + DORY2_N_LOOPS * DORY2_CORE_FULL_ATTN
            + DORY2_OUTPUT_FULL_ATTN
        )
        k4_gdp = DORY2_INPUT_GDP + DORY2_N_LOOPS * DORY2_CORE_GDP + DORY2_OUTPUT_GDP
        k4_active = (
            k4_mlp * mlp_params
            + k4_attn * attn_params
            + k4_gdp * gdp_params
            + full_head_params
        )

        k1_mlp = DORY2_INPUT_MLP + DORY2_CORE_MLP + DORY2_OUTPUT_MLP
        k1_attn = DORY2_INPUT_FULL_ATTN + DORY2_CORE_FULL_ATTN + DORY2_OUTPUT_FULL_ATTN
        k1_gdp = DORY2_INPUT_GDP + DORY2_CORE_GDP + DORY2_OUTPUT_GDP
        k1_active = (
            k1_mlp * mlp_params
            + k1_attn * attn_params
            + k1_gdp * gdp_params
            + full_head_params
        )

        c_d = per_step_params / float(k4_active)
        c_d_k1 = k1_active / float(k4_active)
        return {
            "drafter_step_params": float(per_step_params),
            "k4_active_weight_reads": float(k4_active),
            "k1_active_weight_reads": float(k1_active),
            "c_d": float(c_d),
            "c_d_k1_self_spec": float(c_d_k1),
            "cheaper_vs_k1_ratio": float(k1_active / per_step_params),
        }


# ===========================================================================
# 2. M3TreeWYVerifier (Rank-3 Householder TreeWY for Dory 2.0 GDP M=3)
# ===========================================================================


@dataclass
class TreeWYMemoryStats:
    """Scratch memory and SMEM/LDS fit report for `M3TreeWYVerifier`."""

    num_nodes: int
    max_tree_nodes: int
    naive_state_copy_bytes: int
    treewy_scratch_bytes: int
    memory_reduction_ratio: float
    per_cta_smem_bytes: int
    fits_l4_smem_100kib: bool
    fits_gfx906_lds_64kib: bool


@dataclass
class TreeWYResult:
    """Outputs and pseudo-values from a single-pass `M=3` Householder TreeWY pass."""

    outputs: torch.Tensor  # [N, HV, V]
    V_tilde: torch.Tensor  # [HV, 3N, V]
    k_virtual: torch.Tensor  # [H, 3N, K] (L2-normalized keys)
    cum_log_g: torch.Tensor  # [HV, 3N] (cumulative log-decay along tree ancestors)
    parents: list[int]
    conv_out: torch.Tensor | None = None


class M3TreeWYVerifier:
    """Rank-3 (`M=3`) Householder TreeWY Verifier for Dory 2.0 Gated DeltaProduct.

    Generalizes TreeWY (arXiv:2608.20961) from rank-1 Gated DeltaNet to Dory 2.0's
    rank-3 Householder GDP:
    - Enforces `N <= 16` (`3N <= 48`) so per-CTA scratch fits in L4 `100 KiB` SMEM
      and Radeon Pro VII `64 KiB` LDS.
    - Unrolls each DFS-ordered tree node (`parent[u] < u`) into `M=3` virtual steps
      with scalar log-decay `g` strictly on sub-step `m=1` (`s=0`) and query readout
      strictly after sub-step `m=3` (`s=2`).
    - Solves one strictly lower-triangular ancestor-masked unit-triangular system
      `(I + diag(beta) * G_tree) V_tilde = R` for all `3N` pseudo-values in one pass,
      producing exact outputs `o_u` for EVERY node without materializing `N+1` full
      state copies (`20-24x` less scratch memory).
    - Provides exact ancestor-indexed 4-tap causal depthwise Conv1d (`conv_tree_forward`)
      and ancestor-only continuation state reconstruction (`reconstruct_state`,
      `reconstruct_conv_state`) upon accepting leaf/node `a`.
    """

    def __init__(
        self,
        *,
        num_value_heads: int = DORY2_GDP_NUM_VALUE_HEADS,
        num_key_heads: int = DORY2_GDP_NUM_KEY_HEADS,
        value_head_dim: int = DORY2_GDP_VALUE_HEAD_DIM,
        key_head_dim: int = DORY2_GDP_KEY_HEAD_DIM,
        num_householder: int = DORY2_GDP_HOUSEHOLDER_M,
        conv_kernel_size: int = DORY2_GDP_CONV_KERNEL,
        max_tree_nodes: int = DORY2_TREEWY_MAX_NODES,
        key_eps: float = 1e-6,
        softplus_threshold: float = 20.0,
    ) -> None:
        if num_value_heads <= 0 or num_key_heads <= 0:
            raise ValueError("num_value_heads and num_key_heads must be positive")
        if num_value_heads % num_key_heads != 0:
            raise ValueError(
                f"num_value_heads={num_value_heads} must be divisible by num_key_heads={num_key_heads}"
            )
        if num_householder != DORY2_GDP_HOUSEHOLDER_M:
            raise ValueError(
                f"M3TreeWYVerifier is specialized for M=3 Householder GDP, got M={num_householder}"
            )
        if not (1 <= max_tree_nodes <= DORY2_TREEWY_MAX_NODES):
            raise ValueError(
                f"max_tree_nodes must be in [1, {DORY2_TREEWY_MAX_NODES}] to fit "
                f"L4 100 KiB SMEM / Radeon Pro VII 64 KiB LDS, got {max_tree_nodes}"
            )
        if conv_kernel_size < 2:
            raise ValueError(f"conv_kernel_size must be >= 2, got {conv_kernel_size}")

        self.HV = int(num_value_heads)
        self.H = int(num_key_heads)
        self.group_size = self.HV // self.H
        self.V = int(value_head_dim)
        self.K = int(key_head_dim)
        self.M = int(num_householder)
        self.conv_kernel_size = int(conv_kernel_size)
        self.conv_state_len = self.conv_kernel_size - 1
        self.max_tree_nodes = int(max_tree_nodes)
        self.key_eps = float(key_eps)
        self.softplus_threshold = float(softplus_threshold)
        self.conv_dim = self.M * self.HV * self.V + (self.M + 1) * self.H * self.K

    def validate_tree(self, parents: Sequence[int]) -> list[int]:
        """Validate DFS/topological candidate tree (`1 <= N <= 16`, `parent[u] < u`)."""
        p_list = [int(p) for p in parents]
        n = len(p_list)
        if n < 1:
            raise ValueError("Candidate tree must contain at least 1 node")
        if n > self.max_tree_nodes:
            raise ValueError(
                f"Candidate tree has N={n} nodes exceeding max_tree_nodes={self.max_tree_nodes} "
                f"(hard ceiling for L4 100 KiB SMEM / Radeon Pro VII 64 KiB LDS)"
            )
        for u, p in enumerate(p_list):
            if p < -1 or p >= u:
                raise ValueError(
                    f"Tree must be DFS/topologically ordered with -1 <= parent[u] < u; "
                    f"violated at node u={u} with parent[{u}]={p}"
                )
        return p_list

    def _build_ancestor_structures(
        self, parents: list[int], device: torch.device
    ) -> tuple[list[int], torch.Tensor, torch.Tensor]:
        """Build virtual parent table (`3N`), strict ancestor mask, and inclusive ancestor mask."""
        n = len(parents)
        m = self.M
        vlen = m * n
        vparents: list[int] = [-1] * vlen
        for u, p in enumerate(parents):
            base = m * u
            vparents[base] = (m * p + (m - 1)) if p >= 0 else -1
            for s in range(1, m):
                vparents[base + s] = base + s - 1

        strict_anc = torch.zeros((vlen, vlen), dtype=torch.bool, device=device)
        incl_anc = torch.zeros((vlen, vlen), dtype=torch.bool, device=device)
        for i in range(vlen):
            incl_anc[i, i] = True
            cur = vparents[i]
            while cur >= 0:
                strict_anc[i, cur] = True
                incl_anc[i, cur] = True
                cur = vparents[cur]
        return vparents, strict_anc, incl_anc

    def compute_log_decay(
        self,
        a: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Dory 2.0 FP32 scalar log-decay `g = -exp(A_log) * softplus(a + dt_bias)`."""
        x = a.float() + dt_bias.float().unsqueeze(0)
        sp = torch.where(
            x <= self.softplus_threshold,
            torch.log1p(torch.exp(torch.clamp(x, max=self.softplus_threshold))),
            x,
        )
        return -torch.exp(A_log.float()).unsqueeze(0) * sp

    def conv_tree_forward(
        self,
        mixed_qkv: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        parents: Sequence[int],
        *,
        conv_bias: torch.Tensor | None = None,
        apply_silu: bool = True,
    ) -> torch.Tensor:
        """Exact ancestor-indexed 4-tap depthwise causal Conv1d over a branching tree.

        Args:
            mixed_qkv: `[N, C]` pre-conv inputs for DFS-ordered tree nodes.
            conv_weight: `[C, K_conv]` or `[C, 1, K_conv]` depthwise conv weights
                ordered oldest-to-newest (`[:, 0]` is lag `K_conv-1`, `[:, -1]` is lag `0`).
            conv_state: `[C, K_conv - 1]` committed prefix history `[x_{-(K-1)}, ..., x_{-1}]`.
            parents: DFS-ordered parent indices (`parent[u] < u`, `-1` for root).
            conv_bias: Optional `[C]` bias.
            apply_silu: Whether to apply SiLU activation (True in Dory 2.0).

        Returns:
            `conv_out` of shape `[N, C]` in FP32 matching sequential root-to-leaf Conv1d.
        """
        p_list = self.validate_tree(parents)
        n = len(p_list)
        if mixed_qkv.ndim != 2 or mixed_qkv.shape[0] != n:
            raise ValueError(f"Expected mixed_qkv shape [N={n}, C], got {tuple(mixed_qkv.shape)}")
        c_dim = mixed_qkv.shape[1]

        w = conv_weight.float()
        if w.ndim == 3 and w.shape[1] == 1:
            w = w.squeeze(1)
        if w.shape != (c_dim, self.conv_kernel_size):
            raise ValueError(
                f"Expected conv_weight shape {(c_dim, self.conv_kernel_size)}, got {tuple(w.shape)}"
            )
        if conv_state.shape != (c_dim, self.conv_state_len):
            raise ValueError(
                f"Expected conv_state shape {(c_dim, self.conv_state_len)}, got {tuple(conv_state.shape)}"
            )

        bank = torch.cat([conv_state.float().transpose(0, 1), mixed_qkv.float()], dim=0)
        tap_indices = torch.empty((n, self.conv_kernel_size), dtype=torch.long, device=mixed_qkv.device)

        for u in range(n):
            cur = u
            prefix_lag = 0
            for d in range(self.conv_kernel_size):
                slot = self.conv_kernel_size - 1 - d
                if cur >= 0:
                    tap_indices[u, slot] = self.conv_state_len + cur
                    cur = p_list[cur]
                else:
                    tap_indices[u, slot] = (self.conv_state_len - 1) - prefix_lag
                    prefix_lag += 1

        windows = bank[tap_indices]  # [N, K_conv, C]
        out = (windows * w.transpose(0, 1).unsqueeze(0)).sum(dim=1)  # [N, C]
        if conv_bias is not None:
            out = out + conv_bias.float().unsqueeze(0)
        if apply_silu:
            out = F.silu(out)
        return out

    def reconstruct_conv_state(
        self,
        mixed_qkv: torch.Tensor,
        conv_state: torch.Tensor,
        parents: Sequence[int],
        accepted_node: int,
    ) -> torch.Tensor:
        """Reconstruct exact post-leaf `[C, K_conv - 1]` Conv1d continuation state."""
        p_list = self.validate_tree(parents)
        if accepted_node == -1:
            return conv_state.float().clone()
        if not (0 <= accepted_node < len(p_list)):
            raise ValueError(f"accepted_node={accepted_node} out of range [-1, {len(p_list) - 1}]")

        bank = torch.cat([conv_state.float().transpose(0, 1), mixed_qkv.float()], dim=0)
        taps = [0] * self.conv_state_len
        cur = accepted_node
        prefix_lag = 0
        for d in range(self.conv_state_len):
            slot = self.conv_state_len - 1 - d
            if cur >= 0:
                taps[slot] = self.conv_state_len + cur
                cur = p_list[cur]
            else:
                taps[slot] = (self.conv_state_len - 1) - prefix_lag
                prefix_lag += 1
        idx = torch.tensor(taps, dtype=torch.long, device=mixed_qkv.device)
        return bank[idx].transpose(0, 1).contiguous()

    def verify_tree(
        self,
        conv_out: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        S0: torch.Tensor,
        parents: Sequence[int],
        *,
        scale: float | None = None,
    ) -> TreeWYResult:
        """Single-pass Rank-3 Householder TreeWY verification over an `N <= 16` tree.

        Args:
            conv_out: `[N, M*HV*V + (M+1)*H*K]` post-conv1d+SiLU tensor in Dory 2.0 layout
                `[v_0..v_2 | k_0..k_2 | q]`.
            b: `[N, M*HV]` step-major delta-rule gate logits (`sigmoid(b)`).
            a: `[N, HV]` decay projection outputs.
            A_log: `[HV]` log decay rate parameter.
            dt_bias: `[HV]` decay bias parameter.
            S0: `[HV, V, K]` committed pre-tree recurrent state.
            parents: DFS-ordered parent indices (`-1 <= parent[u] < u`, `N <= 16`).
            scale: Query scale (defaults to `K ** -0.5`).
        """
        p_list = self.validate_tree(parents)
        n = len(p_list)
        m = self.M
        vlen = m * n
        device = conv_out.device

        if conv_out.shape != (n, self.conv_dim):
            raise ValueError(
                f"Expected conv_out shape {(n, self.conv_dim)}, got {tuple(conv_out.shape)}"
            )
        if b.shape != (n, m * self.HV):
            raise ValueError(f"Expected b shape {(n, m * self.HV)}, got {tuple(b.shape)}")
        if a.shape != (n, self.HV):
            raise ValueError(f"Expected a shape {(n, self.HV)}, got {tuple(a.shape)}")
        if S0.shape != (self.HV, self.V, self.K):
            raise ValueError(
                f"Expected S0 shape {(self.HV, self.V, self.K)}, got {tuple(S0.shape)}"
            )

        q_scale = (1.0 / math.sqrt(self.K)) if scale is None else float(scale)
        conv_f = conv_out.float()
        s0_f = S0.float()

        vdim = self.HV * self.V
        kdim = self.H * self.K

        v_raw = conv_f[:, : m * vdim].view(n, m, self.HV, self.V)
        k_raw = conv_f[:, m * vdim : m * vdim + m * kdim].view(n, m, self.H, self.K)
        q_raw = conv_f[:, m * vdim + m * kdim :].view(n, self.H, self.K)

        k_norm = k_raw / torch.sqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + self.key_eps)
        q_norm = (
            q_raw / torch.sqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + self.key_eps)
        ) * q_scale

        v_virt = v_raw.reshape(vlen, self.HV, self.V).permute(1, 0, 2).contiguous()
        k_virt_h = k_norm.reshape(vlen, self.H, self.K).permute(1, 0, 2).contiguous()
        k_virt_hv = k_virt_h.repeat_interleave(self.group_size, dim=0)
        q_hv = q_norm.permute(1, 0, 2).repeat_interleave(self.group_size, dim=0)

        beta_virt = (
            torch.sigmoid(b.float().view(n, m, self.HV))
            .reshape(vlen, self.HV)
            .transpose(0, 1)
            .contiguous()
        )

        # Scalar log-decay g strictly on m=1 (s=0); 0 on m=2, 3 (s=1, 2).
        g_node = self.compute_log_decay(a, A_log, dt_bias)
        _, strict_anc, incl_anc = self._build_ancestor_structures(p_list, device)

        cum_log_g_node = torch.empty((self.HV, n), dtype=torch.float32, device=device)
        g_node_t = g_node.transpose(0, 1)
        for u, p in enumerate(p_list):
            if p < 0:
                cum_log_g_node[:, u] = g_node_t[:, u]
            else:
                cum_log_g_node[:, u] = cum_log_g_node[:, p] + g_node_t[:, u]
        cum_log_g = cum_log_g_node.repeat_interleave(m, dim=1)

        kk_h = torch.bmm(k_virt_h, k_virt_h.transpose(1, 2))
        kk_hv = kk_h.repeat_interleave(self.group_size, dim=0)

        diff_log_g = cum_log_g.unsqueeze(2) - cum_log_g.unsqueeze(1)
        safe_diff = torch.where(strict_anc.unsqueeze(0), diff_log_g, torch.zeros_like(diff_log_g))
        G_tree = torch.where(
            strict_anc.unsqueeze(0), torch.exp(safe_diff) * kk_hv, torch.zeros_like(kk_hv)
        )

        # Single strictly lower-triangular ancestor-masked solve: (I + diag(beta) * G_tree) V_tilde = R.
        eye = torch.eye(vlen, dtype=torch.float32, device=device).unsqueeze(0)
        A_sys = eye + beta_virt.unsqueeze(2) * G_tree

        s0_k = torch.bmm(k_virt_hv, s0_f.transpose(1, 2))
        exp_cum_g = torch.exp(cum_log_g).unsqueeze(2)
        R = beta_virt.unsqueeze(2) * (v_virt - exp_cum_g * s0_k)

        V_tilde = torch.linalg.solve_triangular(A_sys, R, upper=False, unitriangular=True)

        # Parallel query readout at m=3 (virtual index 3u + 2) for ALL N nodes at once.
        readout_vidxs = torch.arange(m - 1, vlen, m, dtype=torch.long, device=device)
        q_anc_mask = incl_anc[readout_vidxs]
        qk_h = torch.bmm(q_norm.permute(1, 0, 2), k_virt_h.transpose(1, 2))
        qk_hv = qk_h.repeat_interleave(self.group_size, dim=0)

        q_diff_log_g = cum_log_g_node.unsqueeze(2) - cum_log_g.unsqueeze(1)
        q_safe_diff = torch.where(
            q_anc_mask.unsqueeze(0), q_diff_log_g, torch.zeros_like(q_diff_log_g)
        )
        Q_tree = torch.where(
            q_anc_mask.unsqueeze(0), torch.exp(q_safe_diff) * qk_hv, torch.zeros_like(qk_hv)
        )

        s0_q = torch.bmm(q_hv, s0_f.transpose(1, 2))
        out_hv = torch.exp(cum_log_g_node).unsqueeze(2) * s0_q + torch.bmm(Q_tree, V_tilde)
        outputs = out_hv.permute(1, 0, 2).contiguous()

        return TreeWYResult(
            outputs=outputs,
            V_tilde=V_tilde,
            k_virtual=k_virt_h,
            cum_log_g=cum_log_g,
            parents=p_list,
            conv_out=conv_f,
        )

    def verify_tree_with_conv(
        self,
        mixed_qkv: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        S0: torch.Tensor,
        parents: Sequence[int],
        *,
        conv_bias: torch.Tensor | None = None,
        apply_silu: bool = True,
        scale: float | None = None,
    ) -> TreeWYResult:
        """End-to-end ancestor-indexed 4-tap Conv1d + Rank-3 Householder TreeWY pass."""
        conv_out = self.conv_tree_forward(
            mixed_qkv=mixed_qkv,
            conv_weight=conv_weight,
            conv_state=conv_state,
            parents=parents,
            conv_bias=conv_bias,
            apply_silu=apply_silu,
        )
        return self.verify_tree(
            conv_out=conv_out,
            b=b,
            a=a,
            A_log=A_log,
            dt_bias=dt_bias,
            S0=S0,
            parents=parents,
            scale=scale,
        )

    def reconstruct_state(
        self,
        result: TreeWYResult,
        S0: torch.Tensor,
        accepted_node: int,
    ) -> torch.Tensor:
        """Reconstruct exact continuation state `S_a` exclusively across `a`'s ancestors.

        Implements `S_a = g_a S_0 + sum_{i <=_tree a} (g_a / g_i) v_tilde_i k_i^T`
        in log-domain (`exp(Gamma_a - Gamma_i)`) for numerical stability.
        """
        if accepted_node == -1:
            return S0.float().clone()
        n = len(result.parents)
        if not (0 <= accepted_node < n):
            raise ValueError(f"accepted_node={accepted_node} out of range [-1, {n - 1}]")

        anc_nodes: list[int] = []
        cur = accepted_node
        while cur >= 0:
            anc_nodes.append(cur)
            cur = result.parents[cur]
        anc_nodes.reverse()

        m = self.M
        anc_vidxs = [m * u + s for u in anc_nodes for s in range(m)]
        idx_t = torch.tensor(anc_vidxs, dtype=torch.long, device=result.V_tilde.device)

        g_a_log = result.cum_log_g[:, m * accepted_node + (m - 1)]
        g_anc_log = result.cum_log_g.index_select(1, idx_t)
        ratio_weights = torch.exp(g_a_log.unsqueeze(1) - g_anc_log)

        v_tilde_anc = result.V_tilde.index_select(1, idx_t)
        k_anc_h = result.k_virtual.index_select(1, idx_t)
        k_anc_hv = k_anc_h.repeat_interleave(self.group_size, dim=0)

        update = torch.einsum("hl,hlv,hlk->hvk", ratio_weights, v_tilde_anc, k_anc_hv)
        return torch.exp(g_a_log).view(self.HV, 1, 1) * S0.float() + update

    def naive_sequential_path_rollout(
        self,
        mixed_qkv: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        S0: torch.Tensor,
        path_nodes: Sequence[int],
        *,
        conv_bias: torch.Tensor | None = None,
        apply_silu: bool = True,
        scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact sequential root-to-leaf M=3 GDP + 4-tap Conv1d rollout reference.

        Returns `(path_outputs [len(path), HV, V], final_S [HV, V, K], final_conv_state [C, 3])`.
        """
        q_scale = (1.0 / math.sqrt(self.K)) if scale is None else float(scale)
        w = conv_weight.float()
        if w.ndim == 3 and w.shape[1] == 1:
            w = w.squeeze(1)

        cur_conv = conv_state.float().clone()
        cur_S = S0.float().clone()
        vdim = self.HV * self.V
        kdim = self.H * self.K
        outs: list[torch.Tensor] = []

        for u in path_nodes:
            x_u = mixed_qkv[u].float()
            win = torch.cat([cur_conv, x_u.unsqueeze(1)], dim=1)
            conv_y = (win * w).sum(dim=1)
            if conv_bias is not None:
                conv_y = conv_y + conv_bias.float()
            if apply_silu:
                conv_y = F.silu(conv_y)
            cur_conv = win[:, 1:].contiguous()

            g_u = self.compute_log_decay(a[u : u + 1], A_log, dt_bias)[0]
            cur_S = cur_S * torch.exp(g_u).view(self.HV, 1, 1)

            b_u = torch.sigmoid(b[u].float().view(self.M, self.HV))
            for s in range(self.M):
                v_s = conv_y[s * vdim : (s + 1) * vdim].view(self.HV, self.V)
                k_s = conv_y[self.M * vdim + s * kdim : self.M * vdim + (s + 1) * kdim].view(
                    self.H, self.K
                )
                k_s = k_s / torch.sqrt((k_s * k_s).sum(dim=-1, keepdim=True) + self.key_eps)
                k_s_hv = k_s.repeat_interleave(self.group_size, dim=0)
                sk = torch.einsum("hvk,hk->hv", cur_S, k_s_hv)
                delta = (v_s - sk) * b_u[s].unsqueeze(1)
                cur_S = cur_S + torch.einsum("hv,hk->hvk", delta, k_s_hv)

            q_u = conv_y[self.M * vdim + self.M * kdim :].view(self.H, self.K)
            q_u = (
                q_u / torch.sqrt((q_u * q_u).sum(dim=-1, keepdim=True) + self.key_eps)
            ) * q_scale
            q_u_hv = q_u.repeat_interleave(self.group_size, dim=0)
            o_u = torch.einsum("hvk,hk->hv", cur_S, q_u_hv)
            outs.append(o_u)

        return torch.stack(outs, dim=0), cur_S, cur_conv

    def estimate_scratch_memory(
        self, num_nodes: int, *, dtype_bytes: int = 4
    ) -> TreeWYMemoryStats:
        """Compare naive `(N+1)` state copies vs single-pass M=3 TreeWY scratch memory."""
        if num_nodes < 1 or num_nodes > self.max_tree_nodes:
            raise ValueError(
                f"num_nodes must be in [1, {self.max_tree_nodes}], got {num_nodes}"
            )
        vlen = self.M * num_nodes
        naive_bytes = (num_nodes + 1) * self.HV * self.V * self.K * dtype_bytes
        # Layer-wide persistent TreeWY scratch: V_tilde [HV, 3N, V] + per-key-group
        # Gram matrix G_tree [H, 3N, 3N] (no N+1 full state copies; readout is fused).
        v_tilde_bytes = self.HV * vlen * self.V * dtype_bytes
        g_tree_group_bytes = self.H * vlen * vlen * dtype_bytes
        treewy_bytes = v_tilde_bytes + g_tree_group_bytes

        # Per-CTA (1 head tile) SMEM/LDS footprint: S0 [V, K] + G [3N, 3N] + V_tilde [3N, V] + Q [N, 3N]
        per_cta_smem = (
            self.V * self.K + vlen * vlen + vlen * self.V + num_nodes * vlen
        ) * dtype_bytes

        return TreeWYMemoryStats(
            num_nodes=num_nodes,
            max_tree_nodes=self.max_tree_nodes,
            naive_state_copy_bytes=naive_bytes,
            treewy_scratch_bytes=treewy_bytes,
            memory_reduction_ratio=naive_bytes / float(treewy_bytes),
            per_cta_smem_bytes=per_cta_smem,
            fits_l4_smem_100kib=per_cta_smem <= L4_SMEM_BYTES,
            fits_gfx906_lds_64kib=per_cta_smem <= GFX906_LDS_BYTES,
        )


# ===========================================================================
# 3. PackLoopScheduler + Verify-Cost Breakeven + Conservation Law Guard
# ===========================================================================


@dataclass
class VerifyCostBreakeven:
    """Speculative verification cost breakeven thresholds (`v_max` and `v_1_5x`)."""

    E_tau: float
    gamma: int
    c_d: float
    eta_rag: float
    draft_overhead: float
    effective_tokens: float
    v_max: float
    v_1_5x: float
    feasible_breakeven: bool
    feasible_1_5x: bool

    def speedup_at(self, verify_cost: float) -> float:
        """Net end-to-end speedup `eta_rag * E_tau / (gamma * c_d + verify_cost)`."""
        if verify_cost <= 0.0:
            raise ValueError(f"verify_cost must be > 0, got {verify_cost}")
        return self.effective_tokens / (self.draft_overhead + float(verify_cost))


def compute_verify_cost_breakeven(
    E_tau: float,
    gamma: int,
    c_d: float,
    eta_rag: float = 0.93,
) -> VerifyCostBreakeven:
    """Compute speculative verification cost thresholds `v_max` (1.0x) and `v_1_5x` (1.5x).

    Under normalized target decode cost = 1.0:
        Speedup(v) = eta_rag * E_tau / (gamma * c_d + v)
        v_max      = eta_rag * E_tau - gamma * c_d          (Speedup = 1.0x)
        v_1_5x     = (eta_rag * E_tau) / 1.5 - gamma * c_d  (Speedup = 1.5x)
    """
    if E_tau <= 0.0:
        raise ValueError(f"E_tau must be > 0, got {E_tau}")
    if gamma < 1:
        raise ValueError(f"gamma must be >= 1, got {gamma}")
    if c_d < 0.0:
        raise ValueError(f"c_d must be >= 0, got {c_d}")
    if not (0.0 < eta_rag <= 1.0):
        raise ValueError(f"eta_rag must be in (0, 1], got {eta_rag}")

    draft_overhead = float(gamma) * float(c_d)
    effective_tokens = float(eta_rag) * float(E_tau)
    v_max = effective_tokens - draft_overhead
    v_1_5x = (effective_tokens / 1.5) - draft_overhead
    return VerifyCostBreakeven(
        E_tau=float(E_tau),
        gamma=int(gamma),
        c_d=float(c_d),
        eta_rag=float(eta_rag),
        draft_overhead=draft_overhead,
        effective_tokens=effective_tokens,
        v_max=v_max,
        v_1_5x=v_1_5x,
        feasible_breakeven=v_max >= 1.0,
        feasible_1_5x=v_1_5x >= 1.0,
    )


@dataclass(frozen=True)
class PackedLoopRow:
    """One intra-request row-packed deep-loop chunk (`r in {2, 3, 4}`, up to `Q` positions)."""

    req_id: str
    loop_r: int
    positions: tuple[int, ...]
    pack_size: int
    is_full_pack: bool


@dataclass
class SharedCoreBatch:
    """Single shared mixed-loop Core pass reading 24-layer Core weights ONCE."""

    step_id: int
    loop1_items: list[tuple[str, int]]
    packed_deep_rows: list[PackedLoopRow]
    total_effective_tokens: int
    core_weight_reads: int = 1


@dataclass(frozen=True)
class PackLoopTrafficMetrics:
    """Exact KV-read and GDP DRAM R+W traffic reductions for PackLoop `Q`."""

    pack_q: int
    n_loops: int
    baseline_kv_layer_reads_per_tok: float
    packloop_kv_layer_reads_per_tok: float
    kv_read_reduction_frac: float
    baseline_gdp_rw_per_tok: float
    packloop_gdp_rw_per_tok: float
    gdp_rw_reduction_frac: float


_FORBIDDEN_STAGGER_MODES: frozenset[str] = frozenset(
    {
        "naive_inter_request_stagger",
        "inter_request_fixed_k_stagger",
        "inter_request_stagger",
        "fixed_k4_stagger",
    }
)


class PackLoopScheduler:
    """`Q=4` Intra-Request Row-Packed Multi-Loop Scheduler + Conservation Law Guard.

    Accumulates `Q=4` ready positions per request on deep loops `r in {2, 3, 4}`
    and dispatches them as one packed row inside a shared mixed-loop Core pass:
    - Reduces full-attention KV layer-reads/tok from `15.0 -> 8.25` (`45.0%` cut).
    - Reduces GDP DRAM state R+W/tok from `56.0 -> 31.25` (`44.2%` cut).
    - Explicitly rejects naive inter-request fixed-`K=4` staggering under the
      Core Weight Conservation Law (`0.58-0.87x` slowdown).
    - Enforces heterogeneous CDB Refill batching `K_acc = clamp(W // 2, 16, 64)`
      and strictly forbids `K_acc = 1`.
    """

    CONSERVATION_LAW_SLOWDOWN_RANGE: tuple[float, float] = (0.58, 0.87)

    def __init__(
        self,
        *,
        pack_q: int = 4,
        n_loops: int = DORY2_N_LOOPS,
        n_input_attn: int = DORY2_INPUT_FULL_ATTN,
        n_core_attn: int = DORY2_CORE_FULL_ATTN,
        n_output_attn: int = DORY2_OUTPUT_FULL_ATTN,
        n_input_gdp: int = DORY2_INPUT_GDP,
        n_core_gdp: int = DORY2_CORE_GDP,
        n_output_gdp: int = DORY2_OUTPUT_GDP,
        scheduling_mode: str = "packloop_intra_request",
    ) -> None:
        self.validate_scheduling_policy(scheduling_mode, fixed_k=n_loops)
        if pack_q < 1:
            raise ValueError(f"pack_q must be >= 1, got {pack_q}")
        if n_loops < 2:
            raise ValueError(f"n_loops must be >= 2 for multi-loop packing, got {n_loops}")

        self.pack_q = int(pack_q)
        self.n_loops = int(n_loops)
        self.n_input_attn = int(n_input_attn)
        self.n_core_attn = int(n_core_attn)
        self.n_output_attn = int(n_output_attn)
        self.n_input_gdp = int(n_input_gdp)
        self.n_core_gdp = int(n_core_gdp)
        self.n_output_gdp = int(n_output_gdp)
        self.scheduling_mode = str(scheduling_mode)

        self._deep_buffers: dict[tuple[str, int], list[int]] = {}
        self._ready_deep_rows: deque[PackedLoopRow] = deque()
        self._ready_loop1: deque[tuple[str, int]] = deque()
        self._step_counter: int = 0

        self._dispatched_deep_rows_count: int = 0
        self._dispatched_deep_positions: int = 0
        self._dispatched_loop1_tokens: int = 0

    @classmethod
    def validate_scheduling_policy(cls, mode: str, *, fixed_k: int = DORY2_N_LOOPS) -> None:
        """Enforce the Core Weight Conservation Law (reject naive fixed-K staggering)."""
        norm = mode.strip().lower()
        if norm in _FORBIDDEN_STAGGER_MODES:
            lo, hi = cls.CONSERVATION_LAW_SLOWDOWN_RANGE
            raise ValueError(
                f"Rejected scheduling_mode={mode!r} (fixed_k={fixed_k}): violates the Core "
                f"Weight Conservation Law — naive inter-request fixed-K={fixed_k} staggering "
                f"splits active batch width across loop stages, multiplying Core weight traffic "
                f"and causing a {lo:.2f}-{hi:.2f}x slowdown. Use 'packloop_intra_request' "
                f"(Q=4 intra-request row packing inside a shared mixed-loop Core pass) instead."
            )
        if norm not in {"packloop_intra_request", "shared_mixed_loop_core"}:
            raise ValueError(
                f"Unknown scheduling_mode={mode!r}; expected 'packloop_intra_request' or "
                f"'shared_mixed_loop_core'"
            )

    @staticmethod
    def compute_k_acc(W: int, *, k_acc_override: int | None = None) -> int:
        """Heterogeneous CDB Refill batching accumulator: `K_acc = clamp(W // 2, 16, 64)`.

        Explicitly forbids `K_acc = 1` (or any override outside `[16, 64]`).
        """
        if W < 1:
            raise ValueError(f"Batch width W must be >= 1, got {W}")
        canonical = max(16, min(64, int(W) // 2))
        if k_acc_override is not None:
            k_val = int(k_acc_override)
            if k_val == 1:
                raise ValueError(
                    "K_acc=1 is strictly forbidden for heterogeneous CDB Refill batching; "
                    f"must enforce K_acc = clamp(W // 2, 16, 64) (got {canonical} for W={W})."
                )
            if not (16 <= k_val <= 64):
                raise ValueError(
                    f"k_acc_override={k_val} out of valid CDB Refill range [16, 64] "
                    f"(canonical clamp(W // 2, 16, 64) = {canonical} for W={W})."
                )
            return k_val
        return canonical

    @staticmethod
    def compute_verify_cost_breakeven(
        E_tau: float,
        gamma: int,
        c_d: float,
        eta_rag: float = 0.93,
    ) -> VerifyCostBreakeven:
        return compute_verify_cost_breakeven(E_tau=E_tau, gamma=gamma, c_d=c_d, eta_rag=eta_rag)

    def compute_traffic_metrics(self, pack_q: int | None = None) -> PackLoopTrafficMetrics:
        """Compute exact analytical KV-read and GDP DRAM R+W reductions."""
        q = self.pack_q if pack_q is None else int(pack_q)
        if q < 1:
            raise ValueError(f"pack_q must be >= 1, got {q}")
        deep_loops = self.n_loops - 1

        base_kv = float(self.n_input_attn + self.n_loops * self.n_core_attn + self.n_output_attn)
        pack_kv = float(
            self.n_input_attn
            + self.n_core_attn
            + deep_loops * (self.n_core_attn / float(q))
            + self.n_output_attn
        )

        base_gdp = float(self.n_input_gdp + self.n_loops * self.n_core_gdp + self.n_output_gdp)
        pack_gdp = float(
            self.n_input_gdp
            + self.n_core_gdp
            + deep_loops * (self.n_core_gdp / float(q))
            + self.n_output_gdp
        )

        return PackLoopTrafficMetrics(
            pack_q=q,
            n_loops=self.n_loops,
            baseline_kv_layer_reads_per_tok=base_kv,
            packloop_kv_layer_reads_per_tok=pack_kv,
            kv_read_reduction_frac=(base_kv - pack_kv) / base_kv,
            baseline_gdp_rw_per_tok=base_gdp,
            packloop_gdp_rw_per_tok=pack_gdp,
            gdp_rw_reduction_frac=(base_gdp - pack_gdp) / base_gdp,
        )

    def enqueue_loop1(self, req_id: str, position_id: int) -> None:
        """Enqueue a loop-1 token into the shared mixed-loop Core pass."""
        self._ready_loop1.append((str(req_id), int(position_id)))

    def enqueue_deep_loop(
        self, req_id: str, loop_r: int, position_id: int
    ) -> PackedLoopRow | None:
        """Accumulate a ready position for `(req_id, loop_r)` on deep loops `r in {2..K}`.

        Emits a full `PackedLoopRow` into the shared Core queue as soon as `Q`
        positions accumulate for `(req_id, loop_r)`.
        """
        r = int(loop_r)
        if not (2 <= r <= self.n_loops):
            raise ValueError(
                f"Deep-loop packing applies only to r in [2, {self.n_loops}], got loop_r={r}"
            )
        key = (str(req_id), r)
        buf = self._deep_buffers.setdefault(key, [])
        buf.append(int(position_id))
        if len(buf) >= self.pack_q:
            packed_positions = tuple(buf[: self.pack_q])
            del buf[: self.pack_q]
            if not buf:
                del self._deep_buffers[key]
            row = PackedLoopRow(
                req_id=str(req_id),
                loop_r=r,
                positions=packed_positions,
                pack_size=len(packed_positions),
                is_full_pack=True,
            )
            self._ready_deep_rows.append(row)
            return row
        return None

    def flush_request(self, req_id: str) -> list[PackedLoopRow]:
        """Flush any partial (< Q) deep-loop buffers for a finishing/EOS request."""
        flushed: list[PackedLoopRow] = []
        rid = str(req_id)
        for r in range(2, self.n_loops + 1):
            key = (rid, r)
            buf = self._deep_buffers.pop(key, None)
            if buf:
                row = PackedLoopRow(
                    req_id=rid,
                    loop_r=r,
                    positions=tuple(buf),
                    pack_size=len(buf),
                    is_full_pack=(len(buf) == self.pack_q),
                )
                self._ready_deep_rows.append(row)
                flushed.append(row)
        return flushed

    def dispatch_shared_core_pass(
        self,
        *,
        flush_req_ids: Sequence[str] | None = None,
        flush_all: bool = False,
    ) -> SharedCoreBatch:
        """Dispatch all ready loop-1 tokens and `Q`-packed deep rows in ONE Core pass."""
        if flush_req_ids:
            for rid in flush_req_ids:
                self.flush_request(rid)
        if flush_all:
            for rid in sorted({k[0] for k in self._deep_buffers}):
                self.flush_request(rid)

        loop1_items = list(self._ready_loop1)
        self._ready_loop1.clear()
        packed_rows = list(self._ready_deep_rows)
        self._ready_deep_rows.clear()

        self._step_counter += 1
        deep_pos = sum(row.pack_size for row in packed_rows)
        self._dispatched_loop1_tokens += len(loop1_items)
        self._dispatched_deep_rows_count += len(packed_rows)
        self._dispatched_deep_positions += deep_pos

        return SharedCoreBatch(
            step_id=self._step_counter,
            loop1_items=loop1_items,
            packed_deep_rows=packed_rows,
            total_effective_tokens=len(loop1_items) + deep_pos,
            core_weight_reads=1 if (loop1_items or packed_rows) else 0,
        )

    def pending_counts(self) -> dict[str, int]:
        return {
            "ready_loop1": len(self._ready_loop1),
            "ready_deep_rows": len(self._ready_deep_rows),
            "buffered_deep_positions": sum(len(v) for v in self._deep_buffers.values()),
        }

    def realized_traffic_metrics(self) -> dict[str, float]:
        """Realized average KV layer-reads/tok and GDP R+W/tok from dispatched rows."""
        if self._dispatched_deep_positions == 0:
            m = self.compute_traffic_metrics()
            return {
                "effective_pack_q": float(self.pack_q),
                "realized_kv_layer_reads_per_tok": m.packloop_kv_layer_reads_per_tok,
                "realized_gdp_rw_per_tok": m.packloop_gdp_rw_per_tok,
            }
        eff_q = self._dispatched_deep_positions / float(self._dispatched_deep_rows_count)
        deep_loops = self.n_loops - 1
        realized_kv = (
            self.n_input_attn
            + self.n_core_attn
            + deep_loops * (self.n_core_attn / eff_q)
            + self.n_output_attn
        )
        realized_gdp = (
            self.n_input_gdp
            + self.n_core_gdp
            + deep_loops * (self.n_core_gdp / eff_q)
            + self.n_output_gdp
        )
        return {
            "effective_pack_q": float(eff_q),
            "realized_kv_layer_reads_per_tok": float(realized_kv),
            "realized_gdp_rw_per_tok": float(realized_gdp),
        }


# ===========================================================================
# 4. AdaptiveConfidenceDraftStopper
# ===========================================================================


@dataclass(frozen=True)
class DraftStopDecision:
    """Per-step decision from `AdaptiveConfidenceDraftStopper`."""

    should_stop: bool
    reason: str
    step: int
    confidence: float
    margin: float
    cumulative_survival: float
    oov_risk: float | None = None


class AdaptiveConfidenceDraftStopper:
    """Dynamic confidence/margin draft halter preventing static `gamma=20..30` collapse.

    Halts `K=1` or EAGLE-3 drafting as soon as draft top-1 confidence, top1-top2
    margin, or cumulative survival probability dips below calibrated thresholds
    while strictly enforcing `gamma_min <= step <= gamma_cap`. Because the stopping
    rule depends solely on draft-side statistics before `K=4` verification, the
    subsequent Leviathan/Chen verification step remains 100% lossless.
    """

    def __init__(
        self,
        *,
        gamma_min: int = 2,
        gamma_cap: int = 24,
        confidence_threshold: float = 0.72,
        margin_threshold: float = 0.45,
        min_cumulative_survival: float = 0.25,
        ema_decay: float = 0.85,
        oov_risk_threshold: float = 0.35,
    ) -> None:
        if gamma_min < 1:
            raise ValueError(f"gamma_min must be >= 1, got {gamma_min}")
        if gamma_cap < gamma_min:
            raise ValueError(f"gamma_cap={gamma_cap} must be >= gamma_min={gamma_min}")
        if not (0.0 <= confidence_threshold <= 1.0):
            raise ValueError(f"confidence_threshold must be in [0, 1], got {confidence_threshold}")
        if not (0.0 <= margin_threshold <= 1.0):
            raise ValueError(f"margin_threshold must be in [0, 1], got {margin_threshold}")
        if not (0.0 <= min_cumulative_survival <= 1.0):
            raise ValueError(
                f"min_cumulative_survival must be in [0, 1], got {min_cumulative_survival}"
            )
        if not (0.0 < ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in (0, 1), got {ema_decay}")

        self.gamma_min = int(gamma_min)
        self.gamma_cap = int(gamma_cap)
        self.confidence_threshold = float(confidence_threshold)
        self.margin_threshold = float(margin_threshold)
        if not (0.0 <= oov_risk_threshold <= 1.0):
            raise ValueError(
                f"oov_risk_threshold must be in [0, 1], got {oov_risk_threshold}"
            )
        self.min_cumulative_survival = float(min_cumulative_survival)
        self.ema_decay = float(ema_decay)
        self.oov_risk_threshold = float(oov_risk_threshold)

        self.ema_alpha: float = 0.85
        self.total_rounds: int = 0
        self.total_drafted: int = 0
        self.total_accepted: int = 0

        self._step: int = 0
        self._cumulative_survival: float = 1.0

    def reset(self) -> None:
        """Reset per-round step counter and cumulative survival estimate."""
        self._step = 0
        self._cumulative_survival = 1.0

    @staticmethod
    def extract_confidence_and_margin(
        logits_or_probs: torch.Tensor,
        *,
        is_probs: bool = False,
        temperature: float = 1.0,
    ) -> tuple[float, float]:
        """Compute `(top1_prob, top1_prob - top2_prob)` from 1D logits or probabilities."""
        vec = logits_or_probs.detach().float().reshape(-1)
        if vec.numel() == 0:
            raise ValueError("logits_or_probs must be non-empty")
        if is_probs:
            probs = vec
        else:
            t = 1.0 if temperature <= 0.0 else float(temperature)
            probs = F.softmax(vec / t, dim=-1)
        k = min(2, probs.numel())
        top = torch.topk(probs, k=k).values
        conf = float(top[0].item())
        margin = float((top[0] - top[1]).item()) if k == 2 else conf
        return conf, margin

    @classmethod
    def for_batch_regime(
        cls,
        batch_size: int,
        *,
        gamma_cap: int = 5,
        gamma_min: int = 1,
    ) -> "AdaptiveConfidenceDraftStopper":
        """Build confidence + OOV-risk stopper calibrated for `B >= 8` vs low-batch regimes.

        For `B >= 8`, enforces EAGLE-3.1 early draft stopping (`tau_stop = 0.35` or
        `oov_risk > 0.35`) before step `j+1` to prevent batched verify stalls.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if batch_size >= 8:
            return cls(
                gamma_min=gamma_min,
                gamma_cap=gamma_cap,
                confidence_threshold=0.35,
                margin_threshold=0.0,
                min_cumulative_survival=0.10,
                oov_risk_threshold=0.35,
            )
        return cls(
            gamma_min=max(1, gamma_min),
            gamma_cap=gamma_cap,
            confidence_threshold=0.72,
            margin_threshold=0.45,
            min_cumulative_survival=0.25,
            oov_risk_threshold=0.35,
        )

    def step_check(
        self,
        confidence: float,
        margin: float | None = None,
        *,
        step: int | None = None,
        oov_risk: float | None = None,
    ) -> DraftStopDecision:
        """Evaluate whether to stop drafting after the current step."""
        conf = max(0.0, min(1.0, float(confidence)))
        marg = conf if margin is None else max(0.0, min(1.0, float(margin)))
        oov_val = None if oov_risk is None else max(0.0, min(1.0, float(oov_risk)))

        if step is None:
            self._step += 1
            cur_step = self._step
        else:
            cur_step = int(step)
            self._step = cur_step

        self._cumulative_survival *= conf

        if cur_step >= self.gamma_cap:
            return DraftStopDecision(
                should_stop=True,
                reason="gamma_cap_reached",
                step=cur_step,
                confidence=conf,
                margin=marg,
                cumulative_survival=self._cumulative_survival,
                oov_risk=oov_val,
            )

        if oov_val is not None and oov_val > self.oov_risk_threshold:
            return DraftStopDecision(
                should_stop=True,
                reason="oov_risk_exceeded",
                step=cur_step,
                confidence=conf,
                margin=marg,
                cumulative_survival=self._cumulative_survival,
                oov_risk=oov_val,
            )

        if cur_step < self.gamma_min:
            return DraftStopDecision(
                should_stop=False,
                reason="below_gamma_min",
                step=cur_step,
                confidence=conf,
                margin=marg,
                cumulative_survival=self._cumulative_survival,
                oov_risk=oov_val,
            )

        if conf < self.confidence_threshold:
            return DraftStopDecision(
                should_stop=True,
                reason="confidence_dip",
                step=cur_step,
                confidence=conf,
                margin=marg,
                cumulative_survival=self._cumulative_survival,
                oov_risk=oov_val,
            )

        if marg < self.margin_threshold:
            return DraftStopDecision(
                should_stop=True,
                reason="margin_dip",
                step=cur_step,
                confidence=conf,
                margin=marg,
                cumulative_survival=self._cumulative_survival,
                oov_risk=oov_val,
            )

        if self._cumulative_survival < self.min_cumulative_survival:
            return DraftStopDecision(
                should_stop=True,
                reason="cumulative_survival_dip",
                step=cur_step,
                confidence=conf,
                margin=marg,
                cumulative_survival=self._cumulative_survival,
                oov_risk=oov_val,
            )

        return DraftStopDecision(
            should_stop=False,
            reason="continue",
            step=cur_step,
            confidence=conf,
            margin=marg,
            cumulative_survival=self._cumulative_survival,
            oov_risk=oov_val,
        )

    def step_check_from_logits(
        self,
        logits: torch.Tensor,
        *,
        step: int | None = None,
        temperature: float = 1.0,
    ) -> DraftStopDecision:
        conf, marg = self.extract_confidence_and_margin(
            logits, is_probs=False, temperature=temperature
        )
        return self.step_check(confidence=conf, margin=marg, step=step)

    def observe_round_outcome(self, num_accepted: int, draft_len: int) -> float:
        """Update online empirical acceptance rate EMA after lossless `K=4` verification."""
        if draft_len < 1:
            raise ValueError(f"draft_len must be >= 1, got {draft_len}")
        if not (0 <= num_accepted <= draft_len):
            raise ValueError(
                f"num_accepted={num_accepted} must be in [0, draft_len={draft_len}]"
            )
        round_alpha = num_accepted / float(draft_len)
        self.ema_alpha = self.ema_decay * self.ema_alpha + (1.0 - self.ema_decay) * round_alpha
        self.total_rounds += 1
        self.total_drafted += int(draft_len)
        self.total_accepted += int(num_accepted)
        return self.ema_alpha

    def calibrate_thresholds(
        self,
        calibration_samples: Sequence[tuple[float, float, bool]],
        *,
        target_precision: float = 0.85,
    ) -> tuple[float, float]:
        """Calibrate `(confidence_threshold, margin_threshold)` from `(conf, margin, accepted)` logs.

        Selects the lowest confidence/margin thresholds whose empirical acceptance
        precision meets `target_precision` (maximizing long-streak capture when
        `alpha=0.95..0.97` while halting promptly when confidence collapses).
        """
        if not calibration_samples:
            raise ValueError("calibration_samples must be non-empty")
        if not (0.0 < target_precision <= 1.0):
            raise ValueError(f"target_precision must be in (0, 1], got {target_precision}")

        best_conf = self.confidence_threshold
        for cand_i in range(40, 98, 2):
            cand = cand_i / 100.0
            kept = [acc for c, _, acc in calibration_samples if c >= cand]
            if not kept:
                continue
            prec = sum(1 for a in kept if a) / float(len(kept))
            if prec >= target_precision:
                best_conf = cand
                break

        best_marg = self.margin_threshold
        for cand_i in range(15, 92, 5):
            cand = cand_i / 100.0
            kept = [acc for _, m, acc in calibration_samples if m >= cand]
            if not kept:
                continue
            prec = sum(1 for a in kept if a) / float(len(kept))
            if prec >= target_precision:
                best_marg = cand
                break

        self.confidence_threshold = best_conf
        self.margin_threshold = best_marg
        return best_conf, best_marg


# ===========================================================================
# 5. ThreeRegimeReLU2Dispatcher (Predictor-Free Exact ReLU^2 down_proj)
# ===========================================================================


@dataclass(frozen=True)
class HardwareTargetSpec:
    """Roofline and three-regime exact `ReLU^2` `down_proj` thresholds per GPU target."""

    name: str
    mem_bw_gbs: float
    peak_tflops_fp16: float
    peak_tops_int8_or_fp8: float
    weight_bytes_per_param: float
    spun_max_m: int
    dead_zone_low_m: int
    dead_zone_high_m: int
    spts_min_m: int


@dataclass(frozen=True)
class ReLU2DispatchDecision:
    """Exact predictor-free `ReLU^2` `down_proj` kernel dispatch decision."""

    kernel: Literal["SpUn", "Dense", "SpTS"]
    hardware: str
    batch_m: int
    reason: str
    fwht_rejected: bool
    requires_transposed_unrotated_down_proj: bool
    expected_down_proj_shape: tuple[int, int]


_HARDWARE_SPECS: dict[str, HardwareTargetSpec] = {
    "l4_fp8": HardwareTargetSpec(
        name="l4_fp8",
        mem_bw_gbs=300.0,
        peak_tflops_fp16=121.0,
        peak_tops_int8_or_fp8=242.0,
        weight_bytes_per_param=1.0,
        spun_max_m=12,
        dead_zone_low_m=16,
        dead_zone_high_m=414,
        spts_min_m=415,
    ),
    "l4_w4a16": HardwareTargetSpec(
        name="l4_w4a16",
        mem_bw_gbs=300.0,
        peak_tflops_fp16=121.0,
        peak_tops_int8_or_fp8=242.0,
        weight_bytes_per_param=0.5,
        spun_max_m=12,
        dead_zone_low_m=16,
        dead_zone_high_m=75,
        spts_min_m=80,
    ),
    "hbm2e_fp8": HardwareTargetSpec(
        name="hbm2e_fp8",
        mem_bw_gbs=3350.0,
        peak_tflops_fp16=989.0,
        peak_tops_int8_or_fp8=1979.0,
        weight_bytes_per_param=1.0,
        spun_max_m=12,
        dead_zone_low_m=16,
        dead_zone_high_m=185,
        spts_min_m=190,
    ),
    "radeon_pro_vii_gfx906": HardwareTargetSpec(
        name="radeon_pro_vii_gfx906",
        mem_bw_gbs=1024.0,
        peak_tflops_fp16=26.2,
        peak_tops_int8_or_fp8=52.4,
        weight_bytes_per_param=2.0,
        spun_max_m=12,
        dead_zone_low_m=16,
        dead_zone_high_m=75,
        spts_min_m=80,
    ),
}

_HARDWARE_ALIASES: dict[str, str] = {
    "l4_fp8": "l4_fp8",
    "l4-fp8": "l4_fp8",
    "l4_w4a16": "l4_w4a16",
    "l4-w4a16": "l4_w4a16",
    "w4a16": "l4_w4a16",
    "hbm2e_fp8": "hbm2e_fp8",
    "hbm2e-fp8": "hbm2e_fp8",
    "radeon_pro_vii_gfx906": "radeon_pro_vii_gfx906",
    "radeon_pro_vii": "radeon_pro_vii_gfx906",
    "gfx906": "radeon_pro_vii_gfx906",
    "v100": "radeon_pro_vii_gfx906",
}


class ThreeRegimeReLU2Dispatcher:
    """Predictor-free exact `ReLU^2` `down_proj` three-regime dispatcher & executor.

    Regimes across `L4 FP8`, `L4 W4A16`, `HBM2E FP8`, and `Radeon Pro VII (gfx906)`:
    1. `SpUn` (unrotated transposed `down_proj` `[12288, 3072]`):
       For `M <= 12`. Explicitly rejects FWHT-rotated FITQ tiles (which destroy
       elementwise `ReLU^2` activation sparsity).
    2. `Dense`:
       Mid-batch dead zone (`16 <= M <= 75` on `gfx906`/V100/`L4 W4A16`;
       `16 <= M <= 185` on `HBM2E FP8`; `SpTS` disabled below `M=415` on `L4 FP8`,
       plus narrow transition bands `13..15`, `76..79`, `186..189`).
    3. `SpTS` (Token-Sorted Per-Token SpMM):
       Compute-bound verify/prefill chunks (`M >= 80` on `gfx906`/V100/`L4 W4A16`;
       `M >= 190` on `HBM2E FP8`; `M >= 415` on `L4 FP8`).
    """

    def __init__(
        self,
        *,
        intermediate_size: int = DORY2_INTERMEDIATE_SIZE,
        hidden_size: int = DORY2_D_MODEL,
    ) -> None:
        if intermediate_size <= 0 or hidden_size <= 0:
            raise ValueError("intermediate_size and hidden_size must be positive")
        self.intermediate_size = int(intermediate_size)
        self.hidden_size = int(hidden_size)

    @staticmethod
    def get_hardware_spec(hardware: str) -> HardwareTargetSpec:
        key = _HARDWARE_ALIASES.get(hardware.strip().lower())
        if key is None:
            valid = ", ".join(sorted(_HARDWARE_SPECS.keys()))
            raise ValueError(f"Unknown hardware target {hardware!r}; expected one of: {valid}")
        return _HARDWARE_SPECS[key]

    def validate_unrotated_down_proj(
        self,
        down_proj_t_shape: tuple[int, int],
        *,
        is_fwht_rotated: bool = False,
    ) -> None:
        """Ensure `down_proj_t` is unrotated transposed `[intermediate_size, hidden_size]`."""
        if is_fwht_rotated:
            raise ValueError(
                "FWHT-rotated FITQ tiles are explicitly rejected for SpUn/SpTS: "
                "Walsh-Hadamard rotation mixes all 12,288 channels and destroys exact "
                "ReLU^2 activation sparsity. Use unrotated transposed down_proj "
                f"[{(self.intermediate_size, self.hidden_size)}] or Dense."
            )
        expected = (self.intermediate_size, self.hidden_size)
        if tuple(down_proj_t_shape) != expected:
            raise ValueError(
                f"SpUn/SpTS require transposed down_proj shape {expected}, got {tuple(down_proj_t_shape)}"
            )

    def select_kernel(
        self,
        batch_m: int,
        hardware: str,
        *,
        is_fwht_rotated: bool = False,
        strict_reject_fwht: bool = False,
    ) -> ReLU2DispatchDecision:
        """Select exact predictor-free kernel (`SpUn`, `Dense`, or `SpTS`) for `(batch_m, hardware)`."""
        if batch_m < 1:
            raise ValueError(f"batch_m must be >= 1, got {batch_m}")
        spec = self.get_hardware_spec(hardware)
        transposed_shape = (self.intermediate_size, self.hidden_size)

        if is_fwht_rotated:
            if strict_reject_fwht:
                self.validate_unrotated_down_proj(transposed_shape, is_fwht_rotated=True)
            return ReLU2DispatchDecision(
                kernel="Dense",
                hardware=spec.name,
                batch_m=int(batch_m),
                reason="fwht_rotated_fitq_rejected_fallback_dense",
                fwht_rejected=True,
                requires_transposed_unrotated_down_proj=False,
                expected_down_proj_shape=(self.hidden_size, self.intermediate_size),
            )

        if batch_m <= spec.spun_max_m:
            return ReLU2DispatchDecision(
                kernel="SpUn",
                hardware=spec.name,
                batch_m=int(batch_m),
                reason="memory_bound_small_batch_spun",
                fwht_rejected=False,
                requires_transposed_unrotated_down_proj=True,
                expected_down_proj_shape=transposed_shape,
            )

        if batch_m >= spec.spts_min_m:
            return ReLU2DispatchDecision(
                kernel="SpTS",
                hardware=spec.name,
                batch_m=int(batch_m),
                reason="compute_bound_chunk_spts",
                fwht_rejected=False,
                requires_transposed_unrotated_down_proj=True,
                expected_down_proj_shape=transposed_shape,
            )

        if spec.name == "l4_fp8":
            reason = "l4_fp8_spts_disabled_below_415_dense"
        elif spec.dead_zone_low_m <= batch_m <= spec.dead_zone_high_m:
            reason = "mid_batch_dead_zone_dense"
        else:
            reason = "regime_transition_band_dense"

        return ReLU2DispatchDecision(
            kernel="Dense",
            hardware=spec.name,
            batch_m=int(batch_m),
            reason=reason,
            fwht_rejected=False,
            requires_transposed_unrotated_down_proj=False,
            expected_down_proj_shape=transposed_shape,
        )

    @staticmethod
    def relu2(up_out: torch.Tensor) -> torch.Tensor:
        """Exact squared-ReLU activation `max(0, x)^2`."""
        return F.relu(up_out).square()

    def forward_spun(
        self,
        act_relu2: torch.Tensor,
        down_proj_t: torch.Tensor,
        *,
        is_fwht_rotated: bool = False,
    ) -> tuple[torch.Tensor, float]:
        """Exact predictor-free `SpUn`: union-active rows of unrotated `down_proj_t [12288, 3072]`."""
        self.validate_unrotated_down_proj(
            (int(down_proj_t.shape[0]), int(down_proj_t.shape[1])),
            is_fwht_rotated=is_fwht_rotated,
        )
        if act_relu2.ndim != 2 or act_relu2.shape[1] != self.intermediate_size:
            raise ValueError(
                f"Expected act_relu2 shape [M, {self.intermediate_size}], got {tuple(act_relu2.shape)}"
            )
        active_mask = (act_relu2 != 0).any(dim=0)
        active_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if active_idx.numel() == 0:
            out = torch.zeros(
                (act_relu2.shape[0], self.hidden_size),
                dtype=act_relu2.dtype,
                device=act_relu2.device,
            )
            return out, 0.0
        out = torch.matmul(
            act_relu2.index_select(1, active_idx), down_proj_t.index_select(0, active_idx)
        )
        active_frac = float(active_idx.numel()) / float(self.intermediate_size)
        return out, active_frac

    def forward_dense(
        self,
        act_relu2: torch.Tensor,
        down_proj_t: torch.Tensor,
    ) -> tuple[torch.Tensor, float]:
        """Pure Dense GEMM `act_relu2 @ down_proj_t`."""
        if act_relu2.ndim != 2 or act_relu2.shape[1] != self.intermediate_size:
            raise ValueError(
                f"Expected act_relu2 shape [M, {self.intermediate_size}], got {tuple(act_relu2.shape)}"
            )
        if tuple(down_proj_t.shape) != (self.intermediate_size, self.hidden_size):
            raise ValueError(
                f"Expected down_proj_t shape {(self.intermediate_size, self.hidden_size)}, "
                f"got {tuple(down_proj_t.shape)}"
            )
        return torch.matmul(act_relu2, down_proj_t), 1.0

    def forward_spts(
        self,
        act_relu2: torch.Tensor,
        down_proj_t: torch.Tensor,
        *,
        is_fwht_rotated: bool = False,
    ) -> tuple[torch.Tensor, float]:
        """Exact predictor-free `SpTS` (Token-Sorted Per-Token SpMM).

        Sorts tokens by per-token non-zero neuron count for load-balanced execution,
        accumulates strictly over each token's exact non-zero `ReLU^2` support, and
        restores original token ordering with zero approximation error.
        """
        self.validate_unrotated_down_proj(
            (int(down_proj_t.shape[0]), int(down_proj_t.shape[1])),
            is_fwht_rotated=is_fwht_rotated,
        )
        if act_relu2.ndim != 2 or act_relu2.shape[1] != self.intermediate_size:
            raise ValueError(
                f"Expected act_relu2 shape [M, {self.intermediate_size}], got {tuple(act_relu2.shape)}"
            )
        m = act_relu2.shape[0]
        nnz_per_tok = (act_relu2 != 0).sum(dim=1)
        sort_order = torch.argsort(nnz_per_tok, descending=True, stable=True)

        out_sorted = torch.zeros(
            (m, self.hidden_size), dtype=act_relu2.dtype, device=act_relu2.device
        )
        for pos, tok_idx in enumerate(sort_order.tolist()):
            row = act_relu2[tok_idx]
            nz = torch.nonzero(row, as_tuple=False).squeeze(-1)
            if nz.numel() > 0:
                out_sorted[pos] = torch.matmul(
                    row.index_select(0, nz), down_proj_t.index_select(0, nz)
                )

        out = torch.empty_like(out_sorted)
        out[sort_order] = out_sorted
        mean_active_frac = float(nnz_per_tok.float().mean().item()) / float(self.intermediate_size)
        return out, mean_active_frac

    def dispatch_and_forward(
        self,
        act_relu2: torch.Tensor,
        down_proj_t: torch.Tensor,
        hardware: str,
        *,
        is_fwht_rotated: bool = False,
        strict_reject_fwht: bool = False,
    ) -> tuple[torch.Tensor, ReLU2DispatchDecision, float]:
        """Select kernel for `(M, hardware)` and execute exact predictor-free `down_proj`."""
        decision = self.select_kernel(
            batch_m=int(act_relu2.shape[0]),
            hardware=hardware,
            is_fwht_rotated=is_fwht_rotated,
            strict_reject_fwht=strict_reject_fwht,
        )
        if decision.kernel == "SpUn":
            out, active_frac = self.forward_spun(act_relu2, down_proj_t, is_fwht_rotated=False)
        elif decision.kernel == "SpTS":
            out, active_frac = self.forward_spts(act_relu2, down_proj_t, is_fwht_rotated=False)
        else:
            out, active_frac = self.forward_dense(act_relu2, down_proj_t)
        return out, decision, active_frac



# ===========================================================================
# 6. Direct 1-Layer EAGLE-3.1 Hybrid Drafter Architecture, Training Recipe,
#    Stratified Pinned Vocab, Case-A Sampler & Cross-Hardware Guardrails
# ===========================================================================

EAGLE31_4TAP_NAMES: tuple[str, ...] = ("h_13", "s_2", "s_4", "h_51")
EAGLE31_4TAP_DESCRIPTIONS: dict[str, str] = {
    "h_13": "L13 Prelude exit",
    "s_2": "Core Loop 2 Seam.exit",
    "s_4": "Core Loop 4 Seam.exit",
    "h_51": "Coda L51 pre-norm_f",
}
EAGLE31_3TAP_ABLATION_NAMES: tuple[str, ...] = ("s_2", "s_4", "h_51")

EAGLE31_FFN_INTERMEDIATE_SIZE: int = 8192  # Compact 2-projection ReLU^2 FFN (NOT 12288)
EAGLE31_SWA_NUM_HEADS: int = 24
EAGLE31_SWA_NUM_KV_HEADS: int = 2
EAGLE31_SWA_HEAD_DIM: int = 128
EAGLE31_SWA_SINK_TOKENS: int = 32
EAGLE31_WINNER_B_SWA_WINDOW: int = 2048
EAGLE31_WINNER_A_SWA_WINDOW: int = 4096

EAGLE31_GDN_NUM_KEY_HEADS: int = 8
EAGLE31_GDN_KEY_HEAD_DIM: int = 64      # 8 x 64 = 512
EAGLE31_GDN_NUM_VALUE_HEADS: int = 32
EAGLE31_GDN_VALUE_HEAD_DIM: int = 32    # 32 x 32 = 1024
EAGLE31_GDN_CONV_KERNEL: int = 4        # 3-tap BF16 rolling conv state = 12 KiB
EAGLE31_GDN_CONV_DIM: int = (
    2 * EAGLE31_GDN_NUM_KEY_HEADS * EAGLE31_GDN_KEY_HEAD_DIM
    + EAGLE31_GDN_NUM_VALUE_HEADS * EAGLE31_GDN_VALUE_HEAD_DIM
)  # 512 + 512 + 1024 = 2048

EAGLE31_OOV_RISK_THRESHOLD: float = 0.35
EAGLE31_EAGLE4_OOV_TRIGGER: float = 0.03
EAGLE31_Q8_0_BYTES_PER_PARAM: float = 34.0 / 32.0  # 8.5 bpe block-32 Q8_0
EAGLE31_HARD_VRAM_GATE_GIB: float = 15.0
EAGLE31_TARGET_FITQ_5P05_WEIGHTS_GIB: float = 3.068
EAGLE31_RUNTIME_WORKSPACE_GIB: float = 1.000
EAGLE31_PER_AGENT_FIXED_DRAFT_OVERHEAD_BYTES: int = (
    (64 + 16) * 2 * EAGLE31_SWA_NUM_KV_HEADS * EAGLE31_SWA_HEAD_DIM * 2  # W_ver=64 + N=16 BF16 tail/tree KV
    + 4 * DORY2_D_MODEL * 2                                              # 4-tap anchor BF16 buffer
)  # 106,496 B = 104 KiB

EAGLE31_DEFAULT_VOCAB_DOMAIN_WEIGHTS: dict[str, float] = {
    "code_swe": 0.40,
    "math_think": 0.25,
    "json_xml": 0.15,
    "prose": 0.20,
}

EAGLE31_DEFAULT_TRAIN_DOMAIN_MIX: dict[str, float] = {
    "code_swe": 0.35,
    "math_think": 0.20,
    "agentic_tool": 0.20,
    "json_xml": 0.15,
    "general_prose": 0.10,
}

_FORBIDDEN_4BIT_QUANT_TOKENS: tuple[str, ...] = (
    "q4",
    "int4",
    "nf4",
    "fp4",
    "w4",
    "iq4",
    "4bit",
    "4_bit",
    "q3",
    "q2",
    "3bit",
    "2bit",
)


# ---------------------------------------------------------------------------
# 6.1 Four-Tap Loop-Aware Fusion (`fc_norm=True, norm_output=True`)
# ---------------------------------------------------------------------------


class FourTapLoopAwareFusion(nn.Module):
    """Loop-aware 4-tap feature fusion for Dory 2.0 4B EAGLE-3.1.

    Fuses the exact 4 loop-aware anchor taps:
      `[h_13 (L13 Prelude), s_2 (Core Loop 2 Seam.exit),
        s_4 (Core Loop 4 Seam.exit), h_51 (Coda L51 pre-norm_f)]`
    through 4 independent FP32-accumulated `RMSNorm(3072, eps=1e-5)` modules
    (`fc_norm.0..3`) and a bias-free linear projection `fc: 12288 -> 3072`.
    Supports an optional 3-tap ablation (`num_taps=3`, `[s_2, s_4, h_51]`).
    """

    def __init__(
        self,
        d_model: int = DORY2_D_MODEL,
        *,
        num_taps: int = 4,
        fc_norm: bool = True,
        rms_norm_eps: float = DORY2_RMS_NORM_EPS,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_taps not in (3, 4):
            raise ValueError(
                f"FourTapLoopAwareFusion supports num_taps=4 (primary) or 3 (ablation), got {num_taps}"
            )
        self.d_model = int(d_model)
        self.num_taps = int(num_taps)
        self.use_fc_norm = bool(fc_norm)
        self.tap_names: tuple[str, ...] = (
            EAGLE31_4TAP_NAMES if self.num_taps == 4 else EAGLE31_3TAP_ABLATION_NAMES
        )

        if self.use_fc_norm:
            self.fc_norm: nn.ModuleList | None = nn.ModuleList(
                [_RMSNorm(self.d_model, eps=rms_norm_eps) for _ in range(self.num_taps)]
            )
        else:
            self.fc_norm = None

        self.fc = nn.Linear(self.num_taps * self.d_model, self.d_model, bias=False)

    def forward(
        self,
        *taps: torch.Tensor | Sequence[torch.Tensor] | Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Fuse 4 (or 3 ablation) hidden-state tensors `[..., d_model]` -> `[..., d_model]`."""
        if len(taps) == 1 and isinstance(taps[0], Mapping):
            tap_map = taps[0]
            missing = [k for k in self.tap_names if k not in tap_map]
            if missing:
                raise ValueError(
                    f"Missing required tap(s) {missing} for {self.num_taps}-tap fusion "
                    f"(expected {self.tap_names})"
                )
            ordered = [tap_map[k] for k in self.tap_names]
        elif len(taps) == 1 and isinstance(taps[0], (list, tuple)):
            ordered = list(taps[0])
        else:
            ordered = list(taps)  # type: ignore[arg-type]

        if len(ordered) != self.num_taps:
            raise ValueError(
                f"Expected {self.num_taps} tap tensors {self.tap_names}, got {len(ordered)}"
            )
        ref_shape = ordered[0].shape
        for idx, t in enumerate(ordered):
            if not isinstance(t, torch.Tensor):
                raise TypeError(f"Tap {idx} must be a torch.Tensor, got {type(t).__name__}")
            if t.shape != ref_shape:
                raise ValueError(
                    f"Tap {idx} shape {tuple(t.shape)} != tap 0 shape {tuple(ref_shape)}"
                )
            if t.shape[-1] != self.d_model:
                raise ValueError(
                    f"Tap {idx} last dim {t.shape[-1]} != d_model {self.d_model}"
                )

        if self.fc_norm is not None:
            normed = [norm(t) for norm, t in zip(self.fc_norm, ordered)]
        else:
            normed = ordered
        return self.fc(torch.cat(normed, dim=-1))


# ---------------------------------------------------------------------------
# 6.2 Winner B (HybridParallelSWAGDNBlock) & Winner A (PureSWANoPEBlock)
# ---------------------------------------------------------------------------


@dataclass
class SWAKVCache:
    """Functional SWA KV cache with pinned BF16 attention sinks (`S=32`) + rolling window (`W`)."""

    k_sinks: torch.Tensor    # [B, H_kv, S_filled, d_h]
    v_sinks: torch.Tensor    # [B, H_kv, S_filled, d_h]
    k_window: torch.Tensor   # [B, H_kv, W_filled, d_h]
    v_window: torch.Tensor   # [B, H_kv, W_filled, d_h]
    sink_size: int = EAGLE31_SWA_SINK_TOKENS
    window_size: int = EAGLE31_WINNER_B_SWA_WINDOW
    total_tokens_seen: int = 0

    @property
    def cached_len(self) -> int:
        return int(self.k_sinks.shape[2] + self.k_window.shape[2])

    def full_kv(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k_window.shape[2] == 0:
            return self.k_sinks, self.v_sinks
        if self.k_sinks.shape[2] == 0:
            return self.k_window, self.v_window
        return (
            torch.cat([self.k_sinks, self.k_window], dim=2),
            torch.cat([self.v_sinks, self.v_window], dim=2),
        )

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> "SWAKVCache":
        """Return a new `SWAKVCache` preserving the first `S` sinks + most recent `W` tokens."""
        t_new = int(k_new.shape[2])
        s_filled = int(self.k_sinks.shape[2])
        s_rem = max(0, self.sink_size - s_filled)

        if s_rem > 0:
            take_s = min(s_rem, t_new)
            k_sinks_next = torch.cat([self.k_sinks, k_new[:, :, :take_s, :]], dim=2)
            v_sinks_next = torch.cat([self.v_sinks, v_new[:, :, :take_s, :]], dim=2)
            k_rest = k_new[:, :, take_s:, :]
            v_rest = v_new[:, :, take_s:, :]
        else:
            k_sinks_next = self.k_sinks
            v_sinks_next = self.v_sinks
            k_rest = k_new
            v_rest = v_new

        if k_rest.shape[2] > 0:
            k_win = torch.cat([self.k_window, k_rest], dim=2)
            v_win = torch.cat([self.v_window, v_rest], dim=2)
            if k_win.shape[2] > self.window_size:
                k_win = k_win[:, :, -self.window_size :, :].contiguous()
                v_win = v_win[:, :, -self.window_size :, :].contiguous()
        else:
            k_win = self.k_window
            v_win = self.v_window

        return SWAKVCache(
            k_sinks=k_sinks_next,
            v_sinks=v_sinks_next,
            k_window=k_win,
            v_window=v_win,
            sink_size=self.sink_size,
            window_size=self.window_size,
            total_tokens_seen=self.total_tokens_seen + t_new,
        )


@dataclass
class PrefixGDNState:
    """Committed Read-Only Prefix GDN-1024 state (`256 KiB` FP32 `S_prefix` + `12 KiB` BF16 3-tap conv).

    Advances EXCLUSIVELY via `commit_verified_tokens(g_verified)` and is strictly
    read-only across every `draft_step` (zero drafter-side recurrent rollback).
    """

    S_prefix: torch.Tensor    # [B, H_v=32, d_k=64, d_v=32] float32 (256 KiB/agent)
    conv_state: torch.Tensor  # [B, conv_dim=2048, 3] bfloat16 (12 KiB/agent)
    committed_tokens: int = 0

    def state_bytes_per_agent(self) -> int:
        s_bytes = int(self.S_prefix[0].numel() * self.S_prefix.element_size())
        c_bytes = int(self.conv_state[0].numel() * self.conv_state.element_size())
        return s_bytes + c_bytes

    def clone(self) -> "PrefixGDNState":
        return PrefixGDNState(
            S_prefix=self.S_prefix.clone(),
            conv_state=self.conv_state.clone(),
            committed_tokens=int(self.committed_tokens),
        )


def _swa_nope_gqa_attention(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    *,
    past_kv: SWAKVCache | None,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    sink_size: int,
    window_size: int,
    use_cache: bool = True,
) -> tuple[torch.Tensor, SWAKVCache | None]:
    """NoPE GQA Sliding-Window Attention with pinned `S=32` sinks and causal masking."""
    bsz, _, seq_len, _ = q.shape

    if past_kv is None:
        empty_k = k_new[:, :, :0, :]
        empty_v = v_new[:, :, :0, :]
        base_cache = SWAKVCache(
            k_sinks=empty_k,
            v_sinks=empty_v,
            k_window=empty_k,
            v_window=empty_v,
            sink_size=sink_size,
            window_size=window_size,
            total_tokens_seen=0,
        )
    else:
        base_cache = past_kv

    past_k, past_v = base_cache.full_kv()
    past_len = int(past_k.shape[2])

    k_all = torch.cat([past_k, k_new], dim=2) if past_len > 0 else k_new
    v_all = torch.cat([past_v, v_new], dim=2) if past_len > 0 else v_new
    kv_len = int(k_all.shape[2])

    gqa_repeat = num_heads // num_kv_heads
    if gqa_repeat > 1:
        k_exp = k_all.repeat_interleave(gqa_repeat, dim=1)
        v_exp = v_all.repeat_interleave(gqa_repeat, dim=1)
    else:
        k_exp, v_exp = k_all, v_all

    scale = 1.0 / math.sqrt(head_dim)
    scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * scale

    if seq_len > 1:
        q_pos = torch.arange(past_len, past_len + seq_len, device=q.device).unsqueeze(1)
        k_pos = torch.arange(kv_len, device=q.device).unsqueeze(0)
        causal_mask = k_pos > q_pos
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

    attn_probs = F.softmax(scores, dim=-1).to(v_exp.dtype)
    out = torch.matmul(attn_probs, v_exp)
    out = out.transpose(1, 2).contiguous().view(bsz, seq_len, num_heads * head_dim)

    next_cache = base_cache.append(k_new, v_new) if use_cache else None
    return out, next_cache


class HybridParallelSWAGDNBlock(nn.Module):
    """Winner B (Primary): Parallel SWA-2048 + Read-Only Prefix GDN-1024 + ReLU^2 FFN (d_ff=8192).

    Architecture (at Dory 2.0 4B geometry, d_model=3072):
      - Shared `fc_in: [2d -> d]` fusing `[embed_norm(e), hidden_norm(h)]`.
      - Local Exact-Copy Branch: `SWA NoPE GQA (H_q=24, H_kv=2, d_h=128, W=2048 + S=32 BF16 sinks, Q8_0)`.
      - Long-Range Prefix Branch: `Read-Only Prefix GDN-1024 (8 K-heads x 64 = 512,
        32 V-heads x 32 = 1024, FP32 state = 256 KiB + 12 KiB BF16 3-tap conv = 0.26 MiB/agent)`.
        State `S_prefix` advances EXCLUSIVELY via `commit_verified_tokens(g_verified)`.
        During `draft_step`, performs ONLY a read-only lookup `o_gdn = S_prefix^T q_t`
        blended with SWA via a learned per-channel sigmoid gate (`ZERO` recurrent rollback!).
      - Compact 2-projection `ReLU^2 FFN (d_ff=8192)` (NOT 12288).
    """

    def __init__(
        self,
        d_model: int = DORY2_D_MODEL,
        *,
        num_heads: int = EAGLE31_SWA_NUM_HEADS,
        num_kv_heads: int = EAGLE31_SWA_NUM_KV_HEADS,
        head_dim: int | None = None,
        swa_window: int = EAGLE31_WINNER_B_SWA_WINDOW,
        swa_sinks: int = EAGLE31_SWA_SINK_TOKENS,
        gdn_num_key_heads: int = EAGLE31_GDN_NUM_KEY_HEADS,
        gdn_key_head_dim: int = EAGLE31_GDN_KEY_HEAD_DIM,
        gdn_num_value_heads: int = EAGLE31_GDN_NUM_VALUE_HEADS,
        gdn_value_head_dim: int = EAGLE31_GDN_VALUE_HEAD_DIM,
        gdn_conv_kernel: int = EAGLE31_GDN_CONV_KERNEL,
        ffn_intermediate_size: int = EAGLE31_FFN_INTERMEDIATE_SIZE,
        rms_norm_eps: float = DORY2_RMS_NORM_EPS,
        key_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_heads={num_heads} must be divisible by num_kv_heads={num_kv_heads}"
            )
        if gdn_num_value_heads % gdn_num_key_heads != 0:
            raise ValueError(
                f"gdn_num_value_heads={gdn_num_value_heads} must be divisible by "
                f"gdn_num_key_heads={gdn_num_key_heads}"
            )
        if gdn_conv_kernel < 2:
            raise ValueError(f"gdn_conv_kernel must be >= 2, got {gdn_conv_kernel}")

        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim) if head_dim is not None else (self.d_model // self.num_heads)
        self.swa_window = int(swa_window)
        self.swa_sinks = int(swa_sinks)

        self.gdn_h_k = int(gdn_num_key_heads)
        self.gdn_d_k = int(gdn_key_head_dim)
        self.gdn_h_v = int(gdn_num_value_heads)
        self.gdn_d_v = int(gdn_value_head_dim)
        self.gdn_group_size = self.gdn_h_v // self.gdn_h_k
        self.gdn_k_dim = self.gdn_h_k * self.gdn_d_k
        self.gdn_v_dim = self.gdn_h_v * self.gdn_d_v
        self.gdn_conv_kernel = int(gdn_conv_kernel)
        self.gdn_conv_state_len = self.gdn_conv_kernel - 1
        self.gdn_conv_dim = 2 * self.gdn_k_dim + self.gdn_v_dim
        self.ffn_intermediate_size = int(ffn_intermediate_size)
        self.key_eps = float(key_eps)

        # Shared input fusion: [2d -> d]
        self.embed_norm = _RMSNorm(self.d_model, eps=rms_norm_eps)
        self.hidden_norm = _RMSNorm(self.d_model, eps=rms_norm_eps)
        self.fc_in = nn.Linear(2 * self.d_model, self.d_model, bias=False)

        # Shared pre-mixer norm
        self.mixer_norm = _RMSNorm(self.d_model, eps=rms_norm_eps)

        # Branch 1: Local Exact-Copy SWA NoPE GQA (H_kv=2, W=2048 + S=32)
        self.q_proj = nn.Linear(self.d_model, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.d_model, bias=False)

        # Branch 2: Long-Range Read-Only Prefix GDN-1024
        self.gdn_q_proj = nn.Linear(self.d_model, self.gdn_k_dim, bias=False)
        self.gdn_k_proj = nn.Linear(self.d_model, self.gdn_k_dim, bias=False)
        self.gdn_v_proj = nn.Linear(self.d_model, self.gdn_v_dim, bias=False)
        self.gdn_z_proj = nn.Linear(self.d_model, self.gdn_v_dim, bias=False)
        self.gdn_a_proj = nn.Linear(self.d_model, self.gdn_h_v, bias=False)
        self.gdn_b_proj = nn.Linear(self.d_model, self.gdn_h_v, bias=False)
        self.gdn_conv_weight = nn.Parameter(
            torch.randn(self.gdn_conv_dim, self.gdn_conv_kernel) * 0.02
        )
        self.gdn_A_log = nn.Parameter(torch.full((self.gdn_h_v,), -1.0))
        self.gdn_dt_bias = nn.Parameter(torch.zeros(self.gdn_h_v))
        self.gdn_out_norm = _RMSNorm(self.gdn_d_v, eps=rms_norm_eps)
        self.gdn_o_proj = nn.Linear(self.gdn_v_dim, self.d_model, bias=False)

        # Learned per-channel sigmoid gate blending SWA and Read-Only GDN
        self.branch_gate_weight = nn.Parameter(torch.zeros(self.d_model))
        self.branch_gate_bias = nn.Parameter(torch.zeros(self.d_model))

        # Compact 2-projection ReLU^2 FFN (d_ff=8192)
        self.mlp_norm = _RMSNorm(self.d_model, eps=rms_norm_eps)
        self.up_proj = nn.Linear(self.d_model, self.ffn_intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.ffn_intermediate_size, self.d_model, bias=False)

    def init_prefix_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
    ) -> PrefixGDNState:
        """Allocate zero-initialized FP32 `S_prefix` (`256 KiB`) + BF16 3-tap conv (`12 KiB`)."""
        dev = device if device is not None else self.gdn_q_proj.weight.device
        return PrefixGDNState(
            S_prefix=torch.zeros(
                (batch_size, self.gdn_h_v, self.gdn_d_k, self.gdn_d_v),
                dtype=torch.float32,
                device=dev,
            ),
            conv_state=torch.zeros(
                (batch_size, self.gdn_conv_dim, self.gdn_conv_state_len),
                dtype=torch.bfloat16,
                device=dev,
            ),
            committed_tokens=0,
        )

    def commit_verified_tokens(
        self,
        g_verified: torch.Tensor,
        prefix_state: PrefixGDNState | None = None,
    ) -> PrefixGDNState:
        """Advance `S_prefix` and 3-tap BF16 conv state EXCLUSIVELY on committed anchor vectors."""
        if g_verified.ndim != 3 or g_verified.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected g_verified shape [B, T, {self.d_model}], got {tuple(g_verified.shape)}"
            )
        bsz, seq_len, _ = g_verified.shape
        state = (
            self.init_prefix_state(bsz, device=g_verified.device)
            if prefix_state is None
            else prefix_state
        )
        if seq_len == 0:
            return state.clone()

        g_norm = self.mixer_norm(g_verified)
        q_raw = self.gdn_q_proj(g_norm)
        k_raw = self.gdn_k_proj(g_norm)
        v_raw = self.gdn_v_proj(g_norm)
        qkv = torch.cat([q_raw, k_raw, v_raw], dim=-1)  # [B, T, conv_dim]

        conv_hist = state.conv_state.float()  # [B, C, 3]
        qkv_t = qkv.float().transpose(1, 2)   # [B, C, T]
        padded = torch.cat([conv_hist, qkv_t], dim=2)  # [B, C, 3 + T]
        w = self.gdn_conv_weight.float().unsqueeze(1)  # [C, 1, 4]
        conv_out = F.conv1d(padded, w, groups=self.gdn_conv_dim)  # [B, C, T]
        conv_out = F.silu(conv_out).transpose(1, 2)  # [B, T, C]
        next_conv_state = padded[:, :, -self.gdn_conv_state_len :].to(torch.bfloat16).contiguous()

        k_conv = conv_out[:, :, self.gdn_k_dim : 2 * self.gdn_k_dim].view(
            bsz, seq_len, self.gdn_h_k, self.gdn_d_k
        )
        v_conv = conv_out[:, :, 2 * self.gdn_k_dim :].view(
            bsz, seq_len, self.gdn_h_v, self.gdn_d_v
        )
        k_unit = k_conv / torch.sqrt((k_conv * k_conv).sum(dim=-1, keepdim=True) + self.key_eps)
        k_hv = k_unit.repeat_interleave(self.gdn_group_size, dim=2)  # [B, T, H_v, d_k]

        a_in = self.gdn_a_proj(g_norm).float() + self.gdn_dt_bias.float().view(1, 1, -1)
        sp = F.softplus(a_in, beta=1.0, threshold=20.0)
        log_decay = -torch.exp(self.gdn_A_log.float()).view(1, 1, -1) * sp
        decay = torch.exp(log_decay)  # [B, T, H_v]
        beta = torch.sigmoid(self.gdn_b_proj(g_norm).float())  # [B, T, H_v]

        S = state.S_prefix.float().clone()  # [B, H_v, d_k, d_v]
        for t in range(seq_len):
            k_t = k_hv[:, t]
            v_t = v_conv[:, t]
            d_t = decay[:, t].unsqueeze(-1).unsqueeze(-1)
            b_t = beta[:, t].unsqueeze(-1)
            S = S * d_t
            v_pred = torch.einsum("bhkv,bhk->bhv", S, k_t)
            delta = (v_t - v_pred) * b_t
            S = S + torch.einsum("bhk,bhv->bhkv", k_t, delta)

        return PrefixGDNState(
            S_prefix=S.contiguous(),
            conv_state=next_conv_state,
            committed_tokens=state.committed_tokens + seq_len,
        )

    def _readonly_gdn_lookup(
        self,
        h_norm: torch.Tensor,
        prefix_state: PrefixGDNState | None,
    ) -> torch.Tensor:
        """Strictly read-only lookup `o_gdn = S_prefix^T q_t` (NEVER mutates `S_prefix`)."""
        bsz, seq_len, _ = h_norm.shape
        if prefix_state is None:
            return torch.zeros_like(h_norm)

        q_raw = self.gdn_q_proj(h_norm).float().view(bsz, seq_len, self.gdn_h_k, self.gdn_d_k)
        q_unit = (
            q_raw / torch.sqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + self.key_eps)
        ) * (1.0 / math.sqrt(self.gdn_d_k))
        q_hv = q_unit.repeat_interleave(self.gdn_group_size, dim=2)

        o_raw = torch.einsum("bhkv,bthk->bthv", prefix_state.S_prefix.float(), q_hv)
        o_norm = self.gdn_out_norm(o_raw.to(h_norm.dtype))
        z_gate = F.silu(self.gdn_z_proj(h_norm)).view(bsz, seq_len, self.gdn_h_v, self.gdn_d_v)
        o_gated = (o_norm * z_gate).reshape(bsz, seq_len, self.gdn_v_dim)
        return self.gdn_o_proj(o_gated)

    def draft_step(
        self,
        token_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        swa_kv: SWAKVCache | None = None,
        prefix_state: PrefixGDNState | None = None,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, SWAKVCache | None, PrefixGDNState | None]:
        """Run one Winner B block step with strictly read-only GDN-1024 lookup."""
        if token_embeds.shape != hidden_states.shape:
            raise ValueError(
                f"token_embeds shape {tuple(token_embeds.shape)} != "
                f"hidden_states shape {tuple(hidden_states.shape)}"
            )
        bsz, seq_len, _ = token_embeds.shape
        x = self.fc_in(
            torch.cat([self.embed_norm(token_embeds), self.hidden_norm(hidden_states)], dim=-1)
        )
        h_norm = self.mixer_norm(x)

        # Branch 1: SWA NoPE GQA
        q = self.q_proj(h_norm).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h_norm).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h_norm).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        swa_attn, next_swa_kv = _swa_nope_gqa_attention(
            q,
            k,
            v,
            past_kv=swa_kv,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            sink_size=self.swa_sinks,
            window_size=self.swa_window,
            use_cache=use_cache,
        )
        o_swa = self.o_proj(swa_attn)

        # Branch 2: Read-Only Prefix GDN-1024 (S_prefix untouched!)
        o_gdn = self._readonly_gdn_lookup(h_norm, prefix_state)

        # Learned per-channel sigmoid gate blending SWA and GDN
        gate = torch.sigmoid(
            h_norm * self.branch_gate_weight.view(1, 1, -1)
            + self.branch_gate_bias.view(1, 1, -1)
        )
        h = x + (gate * o_swa + (1.0 - gate) * o_gdn)

        # Compact 2-projection ReLU^2 FFN (d_ff=8192)
        mlp_act = F.relu(self.up_proj(self.mlp_norm(h))).square()
        h = h + self.down_proj(mlp_act)
        return h, next_swa_kv, prefix_state

    forward = draft_step

    def dynamic_state_bytes_per_agent(self) -> dict[str, int | float]:
        """Exact per-agent dynamic state budget for Winner B (`1.46 MiB/agent`)."""
        swa_q8_bytes_per_tok = 2 * self.num_kv_heads * (self.head_dim // 32) * 34  # 544 B/tok
        swa_window_bytes = self.swa_window * swa_q8_bytes_per_tok
        swa_sink_bytes = self.swa_sinks * 2 * self.num_kv_heads * self.head_dim * 2  # BF16
        gdn_s_bytes = self.gdn_h_v * self.gdn_d_k * self.gdn_d_v * 4  # 256 KiB FP32
        gdn_conv_bytes = self.gdn_conv_dim * self.gdn_conv_state_len * 2  # 12 KiB BF16
        gdn_total_bytes = gdn_s_bytes + gdn_conv_bytes
        fixed_draft_bytes = EAGLE31_PER_AGENT_FIXED_DRAFT_OVERHEAD_BYTES
        total_bytes = swa_window_bytes + swa_sink_bytes + gdn_total_bytes + fixed_draft_bytes
        return {
            "swa_window_bytes": swa_window_bytes,
            "swa_sink_bytes": swa_sink_bytes,
            "gdn_s_prefix_bytes": gdn_s_bytes,
            "gdn_conv_state_bytes": gdn_conv_bytes,
            "gdn_total_bytes": gdn_total_bytes,
            "gdn_total_mib": gdn_total_bytes / float(1024 * 1024),
            "fixed_draft_overhead_bytes": fixed_draft_bytes,
            "total_bytes": total_bytes,
            "total_mib": total_bytes / float(1024 * 1024),
        }


class PureSWANoPEBlock(nn.Module):
    """Winner A (Low-Eng Runner-Up): Pure SWA NoPE GQA (H_kv=2, W=4096 + S=32, Q8_0) + ReLU^2 FFN (d_ff=8192).

    At Dory 2.0 4B geometry (`d_model=3072`, `V_d=32768`):
      - `220.2M` total params (`0.218 GiB` Q8_0 weights), `2.26 MiB/agent` dynamic state.
    """

    def __init__(
        self,
        d_model: int = DORY2_D_MODEL,
        *,
        num_heads: int = EAGLE31_SWA_NUM_HEADS,
        num_kv_heads: int = EAGLE31_SWA_NUM_KV_HEADS,
        head_dim: int | None = None,
        swa_window: int = EAGLE31_WINNER_A_SWA_WINDOW,
        swa_sinks: int = EAGLE31_SWA_SINK_TOKENS,
        ffn_intermediate_size: int = EAGLE31_FFN_INTERMEDIATE_SIZE,
        rms_norm_eps: float = DORY2_RMS_NORM_EPS,
        use_shared_fc_in: bool = False,
    ) -> None:
        super().__init__()
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_heads={num_heads} must be divisible by num_kv_heads={num_kv_heads}"
            )
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim) if head_dim is not None else (self.d_model // self.num_heads)
        self.swa_window = int(swa_window)
        self.swa_sinks = int(swa_sinks)
        self.ffn_intermediate_size = int(ffn_intermediate_size)
        self.use_shared_fc_in = bool(use_shared_fc_in)

        self.embed_norm = _RMSNorm(self.d_model, eps=rms_norm_eps)
        self.hidden_norm = _RMSNorm(self.d_model, eps=rms_norm_eps)

        if self.use_shared_fc_in:
            self.fc_in: nn.Linear | None = nn.Linear(2 * self.d_model, self.d_model, bias=False)
            self.attn_norm: _RMSNorm | None = _RMSNorm(self.d_model, eps=rms_norm_eps)
            attn_in_dim = self.d_model
        else:
            self.fc_in = None
            self.attn_norm = None
            attn_in_dim = 2 * self.d_model

        self.q_proj = nn.Linear(attn_in_dim, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(attn_in_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(attn_in_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.d_model, bias=False)

        self.mlp_norm = _RMSNorm(self.d_model, eps=rms_norm_eps)
        self.up_proj = nn.Linear(self.d_model, self.ffn_intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.ffn_intermediate_size, self.d_model, bias=False)

    def draft_step(
        self,
        token_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        swa_kv: SWAKVCache | None = None,
        prefix_state: PrefixGDNState | None = None,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, SWAKVCache | None, PrefixGDNState | None]:
        """Run one Winner A pure SWA NoPE block step."""
        if token_embeds.shape != hidden_states.shape:
            raise ValueError(
                f"token_embeds shape {tuple(token_embeds.shape)} != "
                f"hidden_states shape {tuple(hidden_states.shape)}"
            )
        bsz, seq_len, _ = token_embeds.shape
        cat_in = torch.cat(
            [self.embed_norm(token_embeds), self.hidden_norm(hidden_states)], dim=-1
        )
        if self.fc_in is not None and self.attn_norm is not None:
            residual = self.fc_in(cat_in)
            attn_in = self.attn_norm(residual)
        else:
            residual = hidden_states
            attn_in = cat_in

        q = self.q_proj(attn_in).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(attn_in).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(attn_in).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        swa_attn, next_swa_kv = _swa_nope_gqa_attention(
            q,
            k,
            v,
            past_kv=swa_kv,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            sink_size=self.swa_sinks,
            window_size=self.swa_window,
            use_cache=use_cache,
        )
        h = residual + self.o_proj(swa_attn)
        mlp_act = F.relu(self.up_proj(self.mlp_norm(h))).square()
        h = h + self.down_proj(mlp_act)
        return h, next_swa_kv, prefix_state

    forward = draft_step

    def dynamic_state_bytes_per_agent(self) -> dict[str, int | float]:
        """Exact per-agent dynamic state budget for Winner A (`2.26 MiB/agent`)."""
        swa_q8_bytes_per_tok = 2 * self.num_kv_heads * (self.head_dim // 32) * 34  # 544 B/tok
        swa_window_bytes = self.swa_window * swa_q8_bytes_per_tok
        swa_sink_bytes = self.swa_sinks * 2 * self.num_kv_heads * self.head_dim * 2  # BF16
        fixed_draft_bytes = EAGLE31_PER_AGENT_FIXED_DRAFT_OVERHEAD_BYTES
        total_bytes = swa_window_bytes + swa_sink_bytes + fixed_draft_bytes
        return {
            "swa_window_bytes": swa_window_bytes,
            "swa_sink_bytes": swa_sink_bytes,
            "gdn_total_bytes": 0,
            "fixed_draft_overhead_bytes": fixed_draft_bytes,
            "total_bytes": total_bytes,
            "total_mib": total_bytes / float(1024 * 1024),
        }


@dataclass
class EAGLE31DraftResult:
    """Output of EAGLE-3.1 autoregressive drafting with Case-A logits and OOV-risk scores."""

    draft_token_ids: torch.Tensor   # [B, L] full vocabulary IDs
    draft_logits: torch.Tensor      # [B, L, draft_vocab_size]
    oov_risks: list[float]          # scalar OOV-risk per drafted step
    confidences: list[float]
    margins: list[float]
    stopped_reason: str


class DirectEAGLE31Drafter(nn.Module):
    """Complete Direct 1-Layer EAGLE-3.1 Hybrid Drafter for NVIDIA Dory 2.0 4B.

    Combines:
      - `FourTapLoopAwareFusion` (`fc_norm=True`, 4-tap `[h_13, s_2, s_4, h_51]` default
        or 3-tap `[s_2, s_4, h_51]` ablation).
      - Primary Winner B (`HybridParallelSWAGDNBlock`: `240.9M`, `0.238 GiB` Q8_0,
        `1.46 MiB/agent`, zero-rollback read-only Prefix GDN-1024) or runner-up
        Winner A (`PureSWANoPEBlock`: `220.2M`, `0.218 GiB` Q8_0, `2.26 MiB/agent`).
      - `norm_output=True` routing `self.norm` over every TTT / draft step output
        BEFORE feeding the next step AND the LM head.
      - Case-A 32K `FrequencyPrunedDraftHead` (`q_A(OOV)=0`, NEVER `OOV_BIN`) +
        optional 1-scalar auxiliary `oov_risk_head (d_model -> 1)` halting before
        step `j+1` whenever `oov_risk > 0.35`.
    """

    def __init__(
        self,
        d_model: int = DORY2_D_MODEL,
        full_vocab_size: int = DORY2_FULL_VOCAB_SIZE,
        draft_vocab_size: int = DORY2_DRAFT_VOCAB_SIZE,
        *,
        variant: Literal["winner_b", "winner_a"] = "winner_b",
        num_taps: int = 4,
        fc_norm: bool = True,
        norm_output: bool = True,
        num_heads: int = EAGLE31_SWA_NUM_HEADS,
        num_kv_heads: int = EAGLE31_SWA_NUM_KV_HEADS,
        head_dim: int | None = None,
        swa_window: int | None = None,
        swa_sinks: int = EAGLE31_SWA_SINK_TOKENS,
        gdn_num_key_heads: int = EAGLE31_GDN_NUM_KEY_HEADS,
        gdn_key_head_dim: int = EAGLE31_GDN_KEY_HEAD_DIM,
        gdn_num_value_heads: int = EAGLE31_GDN_NUM_VALUE_HEADS,
        gdn_value_head_dim: int = EAGLE31_GDN_VALUE_HEAD_DIM,
        ffn_intermediate_size: int = EAGLE31_FFN_INTERMEDIATE_SIZE,
        rms_norm_eps: float = DORY2_RMS_NORM_EPS,
        draft_token_ids: Sequence[int] | torch.Tensor | None = None,
        use_oov_risk_head: bool = True,
        oov_risk_threshold: float = EAGLE31_OOV_RISK_THRESHOLD,
    ) -> None:
        super().__init__()
        if variant not in ("winner_b", "winner_a"):
            raise ValueError(f"variant must be 'winner_b' or 'winner_a', got {variant!r}")

        self.d_model = int(d_model)
        self.full_vocab_size = int(full_vocab_size)
        self.draft_vocab_size = int(draft_vocab_size)
        self.variant = variant
        self.norm_output = bool(norm_output)
        self.use_oov_risk_head = bool(use_oov_risk_head)
        self.oov_risk_threshold = float(oov_risk_threshold)

        self.fusion = FourTapLoopAwareFusion(
            d_model=self.d_model,
            num_taps=num_taps,
            fc_norm=fc_norm,
            rms_norm_eps=rms_norm_eps,
        )

        if variant == "winner_b":
            win = EAGLE31_WINNER_B_SWA_WINDOW if swa_window is None else int(swa_window)
            self.block: HybridParallelSWAGDNBlock | PureSWANoPEBlock = HybridParallelSWAGDNBlock(
                d_model=self.d_model,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                swa_window=win,
                swa_sinks=swa_sinks,
                gdn_num_key_heads=gdn_num_key_heads,
                gdn_key_head_dim=gdn_key_head_dim,
                gdn_num_value_heads=gdn_num_value_heads,
                gdn_value_head_dim=gdn_value_head_dim,
                ffn_intermediate_size=ffn_intermediate_size,
                rms_norm_eps=rms_norm_eps,
            )
        else:
            win = EAGLE31_WINNER_A_SWA_WINDOW if swa_window is None else int(swa_window)
            self.block = PureSWANoPEBlock(
                d_model=self.d_model,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                swa_window=win,
                swa_sinks=swa_sinks,
                ffn_intermediate_size=ffn_intermediate_size,
                rms_norm_eps=rms_norm_eps,
            )

        self.norm = _RMSNorm(self.d_model, eps=rms_norm_eps)
        self.draft_head = FrequencyPrunedDraftHead(
            d_model=self.d_model,
            full_vocab_size=self.full_vocab_size,
            draft_vocab_size=self.draft_vocab_size,
            draft_token_ids=draft_token_ids,
        )
        self.oov_risk_head: nn.Linear | None = (
            nn.Linear(self.d_model, 1, bias=True) if self.use_oov_risk_head else None
        )

    def fuse_target_taps(
        self,
        *taps: torch.Tensor | Sequence[torch.Tensor] | Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        return self.fusion(*taps)

    def init_prefix_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
    ) -> PrefixGDNState | None:
        if isinstance(self.block, HybridParallelSWAGDNBlock):
            return self.block.init_prefix_state(batch_size, device=device)
        return None

    def commit_verified_tokens(
        self,
        g_verified: torch.Tensor,
        prefix_state: PrefixGDNState | None = None,
    ) -> PrefixGDNState | None:
        """Advance Winner B `S_prefix` strictly on target-verified anchor vectors."""
        if isinstance(self.block, HybridParallelSWAGDNBlock):
            return self.block.commit_verified_tokens(g_verified, prefix_state=prefix_state)
        return None

    def draft_step(
        self,
        token_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        swa_kv: SWAKVCache | None = None,
        prefix_state: PrefixGDNState | None = None,
        use_cache: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        SWAKVCache | None,
        PrefixGDNState | None,
    ]:
        """Execute one EAGLE-3.1 draft/TTT step.

        When `norm_output=True`, applies `self.norm` to the block output BEFORE
        returning `next_hidden` (fed to the next TTT step) AND before `draft_head`
        and `oov_risk_head`.
        """
        h_raw, next_swa_kv, out_prefix = self.block.draft_step(
            token_embeds,
            hidden_states,
            swa_kv=swa_kv,
            prefix_state=prefix_state,
            use_cache=use_cache,
        )
        next_hidden = self.norm(h_raw) if self.norm_output else h_raw
        draft_logits = self.draft_head(next_hidden)
        oov_risk = (
            torch.sigmoid(self.oov_risk_head(next_hidden).float()).squeeze(-1)
            if self.oov_risk_head is not None
            else None
        )
        return next_hidden, draft_logits, oov_risk, next_swa_kv, out_prefix

    def forward_ttt(
        self,
        fused_hidden: torch.Tensor,
        shifted_token_embeds: torch.Tensor,
        *,
        ttt_steps: int = 6,
        prefix_state: PrefixGDNState | None = None,
    ) -> dict[str, Any]:
        """Run `k` (default 6) Training-Time Test (TTT) steps with `norm_output=True` routing."""
        if ttt_steps < 1:
            raise ValueError(f"ttt_steps must be >= 1, got {ttt_steps}")
        if shifted_token_embeds.ndim != 4 or shifted_token_embeds.shape[2] != ttt_steps:
            raise ValueError(
                f"Expected shifted_token_embeds shape [B, T, k={ttt_steps}, d_model], "
                f"got {tuple(shifted_token_embeds.shape)}"
            )
        cur_h = fused_hidden
        step_hiddens: list[torch.Tensor] = []
        step_logits: list[torch.Tensor] = []
        step_oov_risks: list[torch.Tensor] = []

        for step_idx in range(ttt_steps):
            emb_i = shifted_token_embeds[:, :, step_idx, :]
            cur_h, logits_i, oov_i, _, prefix_state = self.draft_step(
                emb_i,
                cur_h,
                swa_kv=None,
                prefix_state=prefix_state,
                use_cache=False,
            )
            step_hiddens.append(cur_h)
            step_logits.append(logits_i)
            if oov_i is not None:
                step_oov_risks.append(oov_i)

        return {
            "step_hiddens": torch.stack(step_hiddens, dim=2),    # [B, T, k, d_model]
            "step_logits": torch.stack(step_logits, dim=2),      # [B, T, k, V_d]
            "step_oov_risks": (
                torch.stack(step_oov_risks, dim=2) if step_oov_risks else None
            ),
        }

    @torch.no_grad()
    def draft_steps(
        self,
        fused_hidden: torch.Tensor,
        last_token_ids: torch.Tensor,
        embed_fn: Callable[[torch.Tensor], torch.Tensor],
        gamma: int,
        *,
        temperature: float = 0.0,
        stopper: AdaptiveConfidenceDraftStopper | None = None,
        swa_kv: SWAKVCache | None = None,
        prefix_state: PrefixGDNState | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[EAGLE31DraftResult, SWAKVCache | None, PrefixGDNState | None]:
        """Autoregressively draft up to `gamma` tokens with read-only GDN & OOV-risk halting."""
        if gamma < 1:
            raise ValueError(f"gamma must be >= 1, got {gamma}")
        if fused_hidden.ndim != 3 or fused_hidden.shape[1] != 1:
            raise ValueError(
                f"fused_hidden must have shape [B, 1, d_model], got {tuple(fused_hidden.shape)}"
            )

        cur_h = fused_hidden
        cur_tok = last_token_ids.reshape(-1, 1)
        cur_kv = swa_kv
        if stopper is not None:
            stopper.reset()

        drafted_full: list[torch.Tensor] = []
        drafted_logits: list[torch.Tensor] = []
        oov_risks: list[float] = []
        confidences: list[float] = []
        margins: list[float] = []
        stopped_reason = "gamma_cap_reached"

        for step_idx in range(1, gamma + 1):
            tok_emb = embed_fn(cur_tok)
            cur_h, step_logits, oov_t, cur_kv, prefix_state = self.draft_step(
                tok_emb,
                cur_h,
                swa_kv=cur_kv,
                prefix_state=prefix_state,
                use_cache=True,
            )
            step_logits_2d = step_logits[:, 0, :]
            drafted_logits.append(step_logits_2d)

            if temperature == 0.0:
                draft_idx = torch.argmax(step_logits_2d, dim=-1)
                probs = F.softmax(step_logits_2d.float(), dim=-1)
            else:
                probs = F.softmax(step_logits_2d.float() / float(temperature), dim=-1)
                draft_idx = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)

            top2 = torch.topk(probs[0], k=min(2, self.draft_vocab_size)).values
            conf = float(top2[0].item())
            marg = float((top2[0] - top2[1]).item()) if top2.numel() > 1 else conf
            oov_val = float(oov_t[0, 0].item()) if oov_t is not None else 0.0

            confidences.append(conf)
            margins.append(marg)
            oov_risks.append(oov_val)

            full_tok = self.draft_head.map_draft_to_full(draft_idx)
            drafted_full.append(full_tok)
            cur_tok = full_tok.unsqueeze(-1)

            if stopper is not None:
                dec = stopper.step_check(
                    confidence=conf,
                    margin=marg,
                    step=step_idx,
                    oov_risk=oov_val if self.oov_risk_head is not None else None,
                )
                if dec.should_stop:
                    stopped_reason = dec.reason
                    break
            elif self.oov_risk_head is not None and oov_val > self.oov_risk_threshold:
                stopped_reason = "oov_risk_exceeded"
                break

        res = EAGLE31DraftResult(
            draft_token_ids=torch.stack(drafted_full, dim=1),
            draft_logits=torch.stack(drafted_logits, dim=1),
            oov_risks=oov_risks,
            confidences=confidences,
            margins=margins,
            stopped_reason=stopped_reason,
        )
        return res, cur_kv, prefix_state

    def parameter_and_memory_summary(self) -> dict[str, float | int | str]:
        """Exact parameter count, Q8_0 weight GiB, and per-agent dynamic state MiB."""
        total_params = sum(p.numel() for p in self.parameters())
        q8_0_weight_bytes = total_params * EAGLE31_Q8_0_BYTES_PER_PARAM
        state_stats = self.block.dynamic_state_bytes_per_agent()
        return {
            "variant": self.variant,
            "total_params": int(total_params),
            "total_params_m": total_params / 1e6,
            "q8_0_weight_gib": q8_0_weight_bytes / float(1024**3),
            "dynamic_state_mib_per_agent": float(state_stats["total_mib"]),
            "gdn_state_mib_per_agent": float(state_stats.get("gdn_total_mib", 0.0)),
            "ffn_intermediate_size": self.block.ffn_intermediate_size,
            "num_taps": self.fusion.num_taps,
            "fc_norm": self.fusion.use_fc_norm,
            "norm_output": self.norm_output,
        }


@dataclass(frozen=True)
class DrafterSwarmVRAMRow:
    """Single `(variant, B, L, gdp_dtype)` row from `verify_drafter_swarm_vram_budget`."""

    variant: str
    n_agents: int
    context_tokens: int
    shared_prefix_tokens: int
    gdp_dtype: str
    target_kv_and_state_gib: float
    target_weights_gib: float
    runtime_workspace_gib: float
    drafter_weights_gib: float
    drafter_state_gib: float
    total_vram_gib: float
    hard_gate_gib: float
    fits_hard_gate: bool


@dataclass
class DrafterSwarmVRAMReport:
    """Swarm VRAM audit report asserting `<= 15.0 GiB` hard gate across `B=32/45 x 32K/48K`."""

    variant: str
    hard_gate_gib: float
    all_passed: bool
    max_total_vram_gib: float
    rows: list[DrafterSwarmVRAMRow]
    rejected_rows: list[DrafterSwarmVRAMRow]


def verify_drafter_swarm_vram_budget(
    variant: Literal[
        "winner_b",
        "winner_a",
        "full_context_hkv8_q8",
        "full_context_hkv8_bf16",
    ] = "winner_b",
    *,
    agent_counts: Sequence[int] = (32, 45),
    context_lengths: Sequence[int] = (32 * 1024, 48 * 1024),
    gdp_dtypes: Sequence[str] = ("bf16", "fp32"),
    shared_prefix_tokens: int = 0,
    hard_gate_gib: float = EAGLE31_HARD_VRAM_GATE_GIB,
    target_weights_gib: float = EAGLE31_TARGET_FITQ_5P05_WEIGHTS_GIB,
    runtime_workspace_gib: float = EAGLE31_RUNTIME_WORKSPACE_GIB,
    strict: bool = True,
) -> DrafterSwarmVRAMReport:
    """Verify exact `B=32/45 x 32K/48K` swarm VRAM against the `<= 15.0 GiB` hard gate.

    Uses `dynamic_loop.kv_compression.compute_exact_swarm_vram_table` (`SVD-512 Q8_0`,
    `ReplaySSM`) for exact target KV + GDP state, adds FITQ 5.05 bpw target weights,
    runtime workspace, and EAGLE-3.1 drafter Q8_0 weights + per-agent dynamic state:
      - Winner B @ `B=45, 48K, P=0`: **`12.83 GiB`** (BF16-GDP) / **`13.75 GiB`** (FP32-GDP) -> PASS
      - Full-context `H_kv=8` (Q8_0 or BF16) @ `B=45, 48K, P=0`: `17.25-21.20 GiB` -> REJECTED OOM!
    """
    from dynamic_loop.kv_compression import compute_exact_swarm_vram_table

    if variant == "winner_b":
        with torch.device("meta"):
            m = DirectEAGLE31Drafter(variant="winner_b")
            summary = m.parameter_and_memory_summary()
        drafter_w_gib = float(summary["q8_0_weight_gib"])
        fixed_state_mib = float(summary["dynamic_state_mib_per_agent"])
        kv_bytes_per_tok = 0
    elif variant == "winner_a":
        with torch.device("meta"):
            m = DirectEAGLE31Drafter(variant="winner_a")
            summary = m.parameter_and_memory_summary()
        drafter_w_gib = float(summary["q8_0_weight_gib"])
        fixed_state_mib = float(summary["dynamic_state_mib_per_agent"])
        kv_bytes_per_tok = 0
    elif variant == "full_context_hkv8_q8":
        drafter_w_gib = 0.238
        fixed_state_mib = 0.10
        kv_bytes_per_tok = 2 * 8 * (128 // 32) * 34
    elif variant == "full_context_hkv8_bf16":
        drafter_w_gib = 0.238
        fixed_state_mib = 0.10
        kv_bytes_per_tok = 2 * 8 * 128 * 2
    else:
        raise ValueError(f"Unknown drafter VRAM variant {variant!r}")

    kv_rows = compute_exact_swarm_vram_table(
        kv_formats=("svd512_q8_0_kv2",),
        agent_counts=tuple(int(b) for b in agent_counts),
        context_lengths=tuple(int(c) for c in context_lengths),
        shared_prefix_lengths=(int(shared_prefix_tokens),),
        gdp_dtypes=tuple(str(d) for d in gdp_dtypes),
        include_replay_ssm=True,
        weights_gib=float(target_weights_gib),
    )

    out_rows: list[DrafterSwarmVRAMRow] = []
    rejected: list[DrafterSwarmVRAMRow] = []
    for r in kv_rows:
        if kv_bytes_per_tok > 0:
            per_agent_bytes = int(round(fixed_state_mib * 1024 * 1024)) + r.context_tokens * kv_bytes_per_tok
            drafter_state_gib = (r.n_agents * per_agent_bytes) / float(1024**3)
        else:
            drafter_state_gib = (r.n_agents * fixed_state_mib) / 1024.0

        total_gib = (
            r.total_gib
            + float(target_weights_gib)
            + float(runtime_workspace_gib)
            + drafter_w_gib
            + drafter_state_gib
        )
        fits = total_gib <= float(hard_gate_gib)
        row = DrafterSwarmVRAMRow(
            variant=variant,
            n_agents=r.n_agents,
            context_tokens=r.context_tokens,
            shared_prefix_tokens=r.shared_prefix_tokens,
            gdp_dtype=r.gdp_dtype,
            target_kv_and_state_gib=r.total_gib,
            target_weights_gib=float(target_weights_gib),
            runtime_workspace_gib=float(runtime_workspace_gib),
            drafter_weights_gib=drafter_w_gib,
            drafter_state_gib=drafter_state_gib,
            total_vram_gib=total_gib,
            hard_gate_gib=float(hard_gate_gib),
            fits_hard_gate=fits,
        )
        out_rows.append(row)
        if not fits:
            rejected.append(row)

    max_vram = max((r.total_vram_gib for r in out_rows), default=0.0)
    report = DrafterSwarmVRAMReport(
        variant=variant,
        hard_gate_gib=float(hard_gate_gib),
        all_passed=(len(rejected) == 0),
        max_total_vram_gib=max_vram,
        rows=out_rows,
        rejected_rows=rejected,
    )
    if strict and rejected:
        worst = max(rejected, key=lambda x: x.total_vram_gib)
        raise ValueError(
            f"Drafter config {variant!r} FAILED {hard_gate_gib:.1f} GiB hard VRAM gate: "
            f"B={worst.n_agents} x {worst.context_tokens // 1024}K ({worst.gdp_dtype}-GDP, "
            f"P={worst.shared_prefix_tokens}) requires {worst.total_vram_gib:.2f} GiB "
            f"(drafter state alone = {worst.drafter_state_gib:.2f} GiB). Reject full-context H_kv=8 OOM configs."
        )
    return report


# ---------------------------------------------------------------------------
# 6.3 Stratified 4-Step Pinned 32,768 Draft Vocabulary + Case-A vs Case-B +
#     EAGLE4LowRankCandidateHead Contingency
# ---------------------------------------------------------------------------


@dataclass
class PinnedVocabBuildResult:
    """Result of `build_pinned_own_model_vocab` stratified 4-step vocab construction."""

    draft_token_ids: torch.Tensor   # [draft_vocab_size] long (d2t)
    full_to_draft: torch.Tensor     # [full_vocab_size] long (t2d, -1 for OOV)
    pinned_token_ids: list[int]
    pinned_by_group: dict[str, list[int]]
    domain_weights: dict[str, float]
    sublinear_exponent: float
    scores: torch.Tensor            # [full_vocab_size] float64 sub-linear scores S(v)

    def to_draft_head(self, d_model: int = DORY2_D_MODEL) -> FrequencyPrunedDraftHead:
        return FrequencyPrunedDraftHead(
            d_model=d_model,
            full_vocab_size=int(self.full_to_draft.numel()),
            draft_vocab_size=int(self.draft_token_ids.numel()),
            draft_token_ids=self.draft_token_ids,
        )


_STRUCTURAL_DELIMITERS: frozenset[str] = frozenset(
    {
        "{", "}", "[", "]", "(", ")", "<", ">", ":", ";", ",", ".", "\"", "'", "`",
        "\\", "/", "=", "+", "-", "*", "_", "#", "$", "%", "&", "|", "^", "~", "!", "?",
        "@", "->", "=>", "::", "==", "!=", "<=", ">=", "//", "/*", "*/", "```",
        "\\frac", "\\sqrt", "\\sum", "\\int", "\\boxed", "$$",
    }
)

_MANDATORY_SPECIAL_SUBSTRINGS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<s>",
    "</s>",
    "<bos>",
    "<eos>",
)


def _auto_detect_structural_pins(
    tokenizer_vocab: Mapping[int, str] | Sequence[str],
    full_vocab_size: int,
) -> dict[str, list[int]]:
    """Auto-classify mandatory structural pin categories from a token->string vocab."""
    groups: dict[str, list[int]] = {
        "special_chatml_think_tool": [],
        "single_bytes_256": [],
        "whitespace": [],
        "numbers_0_999": [],
        "delimiters_latex_json_xml_code": [],
    }
    items = (
        tokenizer_vocab.items()
        if isinstance(tokenizer_vocab, Mapping)
        else enumerate(tokenizer_vocab)
    )
    for tid, piece in items:
        idx = int(tid)
        if not (0 <= idx < full_vocab_size):
            continue
        s = str(piece)
        if any(tag in s for tag in _MANDATORY_SPECIAL_SUBSTRINGS):
            groups["special_chatml_think_tool"].append(idx)
            continue
        if (s.startswith("<0x") and s.endswith(">") and len(s) == 6) or (
            len(s.encode("utf-8")) == 1 and len(groups["single_bytes_256"]) < 256
        ):
            groups["single_bytes_256"].append(idx)
            continue
        if len(s) > 0 and all(ch in " \t\n\r\u0120\u010a" for ch in s):
            groups["whitespace"].append(idx)
            continue
        stripped = s.lstrip(" \u0120\u2581")
        if stripped.isdigit() and 0 <= int(stripped) <= 999:
            groups["numbers_0_999"].append(idx)
            continue
        if stripped in _STRUCTURAL_DELIMITERS:
            groups["delimiters_latex_json_xml_code"].append(idx)
    return groups


def build_pinned_own_model_vocab(
    domain_token_counts: Mapping[str, Mapping[int, int] | Sequence[int] | torch.Tensor],
    *,
    full_vocab_size: int = DORY2_FULL_VOCAB_SIZE,
    draft_vocab_size: int = DORY2_DRAFT_VOCAB_SIZE,
    domain_weights: Mapping[str, float] | None = None,
    sublinear_exponent: float = 0.85,
    pinned_groups: Mapping[str, Sequence[int]] | None = None,
    tokenizer_vocab: Mapping[int, str] | Sequence[str] | None = None,
) -> PinnedVocabBuildResult:
    """Stratified 4-step pinned 32,768 draft vocabulary builder on Dory 2.0 `K=4`'s own outputs.

    Steps:
      1. Pin mandatory structural tokens (special/ChatML/`<think>`/`<tool_call>`,
         256 bytes, whitespace, `0-999`, LaTeX/JSON/XML/code delimiters).
      2. Compute per-domain normalized token frequencies `f_m(v)` on Dory 2.0 `K=4`
         outputs across balanced domains (default `40%` Code/SWE, `25%` Math/`<think>`,
         `15%` JSON/XML, `20%` Prose).
      3. Score remaining unpinned tokens via sub-linear domain-balanced quotas:
         `S(v) = sum_m pi_m * f_m(v)^0.85`.
      4. Deterministically assemble `[pinned] + [top unpinned by S(v)]` to exact
         `draft_vocab_size` and construct bidirectional `d2t` / `t2d` maps.
    """
    if not (1 <= draft_vocab_size <= full_vocab_size):
        raise ValueError(
            f"draft_vocab_size={draft_vocab_size} must be in [1, {full_vocab_size}]"
        )
    if not (0.0 < sublinear_exponent <= 1.0):
        raise ValueError(
            f"sublinear_exponent must be in (0, 1], got {sublinear_exponent}"
        )
    if not domain_token_counts:
        raise ValueError("domain_token_counts must be non-empty")

    resolved_groups: dict[str, list[int]] = {}
    if tokenizer_vocab is not None:
        for grp, ids in _auto_detect_structural_pins(tokenizer_vocab, full_vocab_size).items():
            resolved_groups[grp] = list(ids)
    if pinned_groups is not None:
        for grp, ids in pinned_groups.items():
            existing = resolved_groups.setdefault(str(grp), [])
            existing.extend(int(x) for x in ids)

    pinned_ordered: list[int] = []
    pinned_set: set[int] = set()
    clean_groups: dict[str, list[int]] = {}
    for grp, ids in resolved_groups.items():
        grp_clean: list[int] = []
        for tid in ids:
            t_int = int(tid)
            if not (0 <= t_int < full_vocab_size):
                raise ValueError(
                    f"Pinned token id {t_int} in group {grp!r} out of [0, {full_vocab_size})"
                )
            if t_int not in pinned_set:
                pinned_set.add(t_int)
                pinned_ordered.append(t_int)
                grp_clean.append(t_int)
        clean_groups[grp] = grp_clean

    if len(pinned_ordered) > draft_vocab_size:
        raise ValueError(
            f"Pinned structural tokens ({len(pinned_ordered)}) exceed draft_vocab_size ({draft_vocab_size})"
        )

    if domain_weights is None:
        weights_raw = {
            m: EAGLE31_DEFAULT_VOCAB_DOMAIN_WEIGHTS.get(m, 1.0 / len(domain_token_counts))
            for m in domain_token_counts
        }
    else:
        weights_raw = {m: float(domain_weights[m]) for m in domain_token_counts}
    w_sum = sum(weights_raw.values())
    if w_sum <= 0.0:
        raise ValueError("Sum of domain_weights must be positive")
    pi = {m: w / w_sum for m, w in weights_raw.items()}

    scores = torch.zeros(full_vocab_size, dtype=torch.float64)
    for domain, data in domain_token_counts.items():
        counts = torch.zeros(full_vocab_size, dtype=torch.float64)
        if isinstance(data, torch.Tensor):
            if data.ndim == 1 and data.numel() == full_vocab_size:
                counts.copy_(data.double())
            else:
                flat = data.reshape(-1).to(torch.long)
                if flat.numel() > 0:
                    if int(flat.min().item()) < 0 or int(flat.max().item()) >= full_vocab_size:
                        raise ValueError(f"Token id out of bounds in domain {domain!r}")
                    counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.float64))
        elif isinstance(data, Mapping):
            for tid, cnt in data.items():
                t_int = int(tid)
                if not (0 <= t_int < full_vocab_size):
                    raise ValueError(f"Token id {t_int} out of bounds in domain {domain!r}")
                if cnt < 0:
                    raise ValueError(f"Negative count {cnt} for token {t_int} in domain {domain!r}")
                counts[t_int] += float(cnt)
        else:
            for tid in data:
                t_int = int(tid)
                if not (0 <= t_int < full_vocab_size):
                    raise ValueError(f"Token id {t_int} out of bounds in domain {domain!r}")
                counts[t_int] += 1.0

        total_m = float(counts.sum().item())
        if total_m > 0.0:
            f_m = counts / total_m
            scores += float(pi[domain]) * torch.pow(f_m, float(sublinear_exponent))

    remaining = draft_vocab_size - len(pinned_ordered)
    if remaining > 0:
        masked_scores = scores.clone()
        if pinned_ordered:
            masked_scores[torch.tensor(pinned_ordered, dtype=torch.long)] = -1.0
        order = torch.argsort(masked_scores, descending=True, stable=True)
        selected_unpinned = [int(x) for x in order[:remaining].tolist()]
    else:
        selected_unpinned = []

    final_ids = pinned_ordered + selected_unpinned
    d2t = torch.tensor(final_ids, dtype=torch.long)
    t2d = torch.full((full_vocab_size,), -1, dtype=torch.long)
    t2d[d2t] = torch.arange(draft_vocab_size, dtype=torch.long)

    return PinnedVocabBuildResult(
        draft_token_ids=d2t,
        full_to_draft=t2d,
        pinned_token_ids=pinned_ordered,
        pinned_by_group=clean_groups,
        domain_weights=pi,
        sublinear_exponent=float(sublinear_exponent),
        scores=scores,
    )


def compare_case_a_vs_case_b_acceptance(
    target_probs: torch.Tensor,
    draft_logits_in_vocab: torch.Tensor,
    draft_to_full: torch.Tensor,
    *,
    oov_bin_prob: float = 0.05,
    temperature: float = 1.0,
) -> dict[str, float]:
    """Analytically prove Case A (`q_A(OOV)=0`) dominates Case B (`OOV_BIN`) in acceptance."""
    if not (0.0 <= oov_bin_prob < 1.0):
        raise ValueError(f"oov_bin_prob must be in [0, 1), got {oov_bin_prob}")
    p = target_probs.detach().float().reshape(-1)
    p = p / p.sum().clamp(min=1e-12)
    z = draft_logits_in_vocab.detach().float().reshape(-1)
    d2t = draft_to_full.detach().long().reshape(-1)

    t = 1.0 if temperature <= 0.0 else float(temperature)
    q_a_sub = F.softmax(z / t, dim=-1)
    q_b_sub = (1.0 - float(oov_bin_prob)) * q_a_sub

    p_in_vd = p.index_select(0, d2t)
    alpha_a = float(torch.minimum(p_in_vd, q_a_sub).sum().item())
    alpha_b = float(torch.minimum(p_in_vd, q_b_sub).sum().item())
    in_vocab_target_mass = float(p_in_vd.sum().item())

    return {
        "alpha_case_a": alpha_a,
        "alpha_case_b_oov_bin": alpha_b,
        "acceptance_gain_a_minus_b": alpha_a - alpha_b,
        "in_vocab_target_mass": in_vocab_target_mass,
        "oov_target_mass": max(0.0, 1.0 - in_vocab_target_mass),
        "case_a_dominates": float(alpha_a >= alpha_b - 1e-12),
    }


class EAGLE4LowRankCandidateHead(nn.Module):
    """EAGLE-4 Low-Rank Candidate Retrieval Contingency Head (`r=128, K=128`).

    Activated ONLY if empirical OOV rate `eps_OOV > 3.0%` (`0.03`) on the 32K pinned
    head. Uses a rank-`r` (`128`) bottleneck over all `131,072` tokens to retrieve
    Top-`K` (`128`) dynamic candidates per position, rescores those `K` candidates
    against exact full LM head rows, and preserves 100% lossless Case-A Leviathan/Chen
    rejection sampling (`q(v) = 0` outside the `K` candidates).
    """

    def __init__(
        self,
        d_model: int = DORY2_D_MODEL,
        full_vocab_size: int = DORY2_FULL_VOCAB_SIZE,
        *,
        rank: int = 128,
        top_k: int = 128,
        oov_trigger_threshold: float = EAGLE31_EAGLE4_OOV_TRIGGER,
    ) -> None:
        super().__init__()
        if not (1 <= rank <= min(d_model, full_vocab_size)):
            raise ValueError(f"rank={rank} must be in [1, min(d_model, full_vocab_size)]")
        if not (1 <= top_k <= full_vocab_size):
            raise ValueError(f"top_k={top_k} must be in [1, {full_vocab_size}]")
        self.d_model = int(d_model)
        self.full_vocab_size = int(full_vocab_size)
        self.rank = int(rank)
        self.top_k = int(top_k)
        self.oov_trigger_threshold = float(oov_trigger_threshold)

        self.u_proj = nn.Linear(self.d_model, self.rank, bias=False)
        self.v_proj = nn.Linear(self.rank, self.full_vocab_size, bias=False)

    def should_activate(self, eps_oov: float) -> bool:
        """Return True iff empirical OOV mass exceeds the 3.0% contingency trigger."""
        return float(eps_oov) > self.oov_trigger_threshold

    @torch.no_grad()
    def init_from_full_lm_head_svd(self, full_lm_head_weight: torch.Tensor) -> None:
        """Initialize `(u_proj, v_proj)` from truncated rank-`r` SVD of full LM head `[V, d]`."""
        if full_lm_head_weight.shape != (self.full_vocab_size, self.d_model):
            raise ValueError(
                f"Expected full LM head shape {(self.full_vocab_size, self.d_model)}, "
                f"got {tuple(full_lm_head_weight.shape)}"
            )
        w_f = full_lm_head_weight.float()
        u, s, vh = torch.linalg.svd(w_f, full_matrices=False)
        u_r = u[:, : self.rank]
        s_r = s[: self.rank]
        vh_r = vh[: self.rank, :]
        sqrt_s = torch.sqrt(s_r.clamp(min=0.0))
        self.v_proj.weight.copy_((u_r * sqrt_s.unsqueeze(0)).to(self.v_proj.weight.dtype))
        self.u_proj.weight.copy_((sqrt_s.unsqueeze(1) * vh_r).to(self.u_proj.weight.dtype))

    def retrieve_and_rescore(
        self,
        hidden_states: torch.Tensor,
        full_lm_head_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retrieve Top-`K` (`128`) full-vocab IDs via rank-`r` bottleneck & exact-rescore."""
        if hidden_states.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected hidden_states last dim {self.d_model}, got {hidden_states.shape[-1]}"
            )
        if full_lm_head_weight.shape != (self.full_vocab_size, self.d_model):
            raise ValueError(
                f"Expected full_lm_head_weight shape {(self.full_vocab_size, self.d_model)}, "
                f"got {tuple(full_lm_head_weight.shape)}"
            )
        low_rank = self.u_proj(hidden_states)
        coarse_logits = self.v_proj(low_rank)
        cand_ids = torch.topk(coarse_logits.float(), k=self.top_k, dim=-1).indices

        w_cand = full_lm_head_weight[cand_ids]
        exact_logits = torch.einsum("...d,...kd->...k", hidden_states.float(), w_cand.float())
        return cand_ids, exact_logits

    def lossless_rejection_sample_step(
        self,
        target_logits: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_logits: torch.Tensor,
        draft_full_token_id: int,
        *,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[bool, int]:
        """Exact Case-A Leviathan/Chen rejection sampling over the `K`-candidate sparse support."""
        if temperature == 0.0:
            target_tok = int(torch.argmax(target_logits.float()).item())
            return (int(draft_full_token_id) == target_tok), target_tok

        p_full = F.softmax(target_logits.float() / float(temperature), dim=-1)
        q_cand = F.softmax(cand_logits.float() / float(temperature), dim=-1)
        q_full = torch.zeros_like(p_full)
        q_full.scatter_(0, cand_ids.long(), q_cand)

        p_x = float(p_full[int(draft_full_token_id)].item())
        q_x = float(q_full[int(draft_full_token_id)].item())
        accept_prob = min(1.0, p_x / q_x) if q_x > 0.0 else 0.0

        u = float(torch.rand((), generator=generator, device=p_full.device).item())
        if u < accept_prob:
            return True, int(draft_full_token_id)

        residual = torch.clamp(p_full - q_full, min=0.0)
        z = float(residual.sum().item())
        probs = (residual / z) if z > 1e-12 else p_full
        sampled = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
        return False, sampled
