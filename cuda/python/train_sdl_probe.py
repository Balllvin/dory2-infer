#!/usr/bin/env python3
"""Offline Self-Built Oracle Labeler, Rank-32 Dual-Tap Probe Trainer & CompCRC Calibrator.

100% clean inference-only utility (MIT-clean) for Dory 2.0 4B Super Dynamic Looping (SDL).

Pipeline:
  1. Self-Built Oracle Collection (`collect_self_built_oracle_dataset`):
     Generates self-built prefixes on live `Dory2ForCausalLM` (honoring Theorem 5 — never
     relying solely on frozen native prefixes!), then runs paired `K=1` vs `K=4` (and optional
     `K=2`) passes capturing exact dual-tap features `(h_13, h_37^(1))` + the 10 online FP32
     scalars (`H_t, V_t, margin, ema_surprisal, loop_drift, mean_gdp_innov, max_forget_flush,
     3 FSM flags`).
  2. Divergence Utility + Viterbi Dwell Smoothing (`compute_oracle_labels_viterbi`):
     Labels tokens where `KL(P_4 || P_1) > kl_thresh` (default `0.02`), OR `K=1` argmax
     disagrees with high-confidence `P_4(v*) > conf_thresh` (default `0.85`), OR forward-horizon
     downstream utility spikes, then runs exact Viterbi dynamic programming enforcing minimum
     dwell `D_min` (`8..16`) and ordinal monotonicity (`y_eq4 <= y_gt1`).
  3. Gain-Weighted `BCE_delta` Training with Annealed Auxiliary-Loss-Free Load Biasing
     (`train_trigger_probe`):
     Trains `Rank32DualTapTriggerProbe` (`205,218` params FP32 at `H=3072`, `74->32->2`
     outputting `(p_gt1, p_eq4)`), annealing selection-only load bias cleanly to `0.0`.
  4. Compositional Conformal Risk Control (`calibrate_comp_crc`, `alpha <= 0.015`):
     Calibrates `(tau_1, tau_2)` over disjoint held-out sequences using the exact finite-sample
     CRC upper bound `(sum_i L_i(tau) + 1) / (n_cal + 1) <= alpha`, and exports a compact
     FP32 checkpoint (`sdl_trigger_probe.pt`, `< 1 MB`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

_PY_DIR = Path(__file__).resolve().parent
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import dory2_torch as d2t
    from sdl_engine import (
        Rank32DualTapTriggerProbe,
        SDLEngine,
        StructuralFSM,
        ieee_fp32_guard,
    )
except ImportError:
    from . import dory2_torch as d2t
    from .sdl_engine import (
        Rank32DualTapTriggerProbe,
        SDLEngine,
        StructuralFSM,
        ieee_fp32_guard,
    )


_KV_BYTES_PER_ELEM: dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
    "nvfp4": 0.5625,
}


def resolve_dory2_model_dir(model_ref: str | Path, *, cache_dir: str | Path | None = None) -> Path:
    """Resolve a local checkpoint directory or repository ID into a local directory."""
    p = Path(model_ref)
    if p.is_dir():
        return p
    import os

    from huggingface_hub import snapshot_download

    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    kwargs: dict[str, Any] = {"repo_id": str(model_ref), "token": tok}
    if cache_dir is not None:
        kwargs["local_dir"] = str(Path(cache_dir) / str(model_ref).replace("/", "__"))
    return Path(snapshot_download(**kwargs))


def compute_physical_context_limit(
    cfg: Mapping[str, Any],
    free_vram_bytes: int,
    *,
    loops: int = 4,
    kv_mode: str = "per_loop",
    kv_quant: str = "bf16",
    batch_size: int = 1,
    reserve_frac: float = 0.80,
    min_ctx: int = 1024,
) -> int:
    """Compute max context length physically sustainable by free GPU VRAM."""
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), Mapping) else cfg
    max_pos = int(tc.get("max_position_embeddings", 262144))
    if free_vram_bytes <= 0:
        return max_pos
    layer_types = tuple(str(x) for x in tc.get("layer_types", ()))
    n_in = int(tc.get("n_input_layers", 0))
    n_rec = int(tc.get("n_recurrent_layers", 0))
    if not layer_types:
        return max_pos
    kv_mult = int(loops) if kv_mode == "per_loop" else 1
    attn_slots = sum(
        (kv_mult if n_in <= i < n_in + n_rec else 1)
        for i, t in enumerate(layer_types)
        if t == "full_attention"
    )
    gdp_slots = sum(
        (int(loops) if n_in <= i < n_in + n_rec else 1)
        for i, t in enumerate(layer_types)
        if t == "linear_attention"
    )
    n_kv = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    hv = int(tc["linear_num_value_heads"])
    v_dim = int(tc["linear_value_head_dim"])
    hk = int(tc["linear_num_key_heads"])
    k_dim = int(tc["linear_key_head_dim"])
    m_hh = int(tc.get("linear_num_householder", 3))
    conv_k = int(tc.get("linear_conv_kernel_dim", 4))
    bpe = _KV_BYTES_PER_ELEM.get(str(kv_quant or "bf16").strip().lower(), 2.0)
    kv_bpt = attn_slots * 2.0 * n_kv * head_dim * bpe
    mat_elems = hv * v_dim * k_dim
    conv_ch = m_hh * (hv * v_dim) + (m_hh + 1) * (hk * k_dim)
    state_bytes = gdp_slots * (mat_elems * 4 + conv_ch * max(0, conv_k - 1) * 4)
    bs = max(1, int(batch_size))
    usable = int(free_vram_bytes * reserve_frac) - bs * state_bytes
    if usable <= 0:
        return min_ctx
    phys = int(usable // max(1.0, bs * kv_bpt))
    return min(max_pos, max(min_ctx, (phys // 512) * 512))


# =============================================================================
# Data Containers & Viterbi Dwell-Smoothed Oracle Labeling
# =============================================================================

@dataclass
class OracleLabelConfig:
    kl_gt1_threshold: float = 0.012
    kl_eq4_threshold: float = 0.020
    p4_conf_threshold: float = 0.85
    forward_horizon: int = 8
    forward_gamma: float = 0.85
    forward_weight: float = 0.35
    viterbi_d_min: int = 8
    viterbi_esc_penalty: float = 1.25
    viterbi_deesc_penalty: float = 2.00
    gain_clip_min: float = 0.25
    gain_clip_max: float = 8.00


@dataclass
class SDLProbeDataset:
    """Flat token-level dual-tap feature & oracle dataset with disjoint sequence IDs."""

    h_13: torch.Tensor          # [N, H] float16/bfloat16/float32
    h_37_pass1: torch.Tensor    # [N, H] float16/bfloat16/float32
    scalars: torch.Tensor       # [N, 10] strict float32
    y_gt1: torch.Tensor         # [N] float32 in {0.0, 1.0}
    y_eq4: torch.Tensor         # [N] float32 in {0.0, 1.0}, strictly <= y_gt1
    gain_weight: torch.Tensor   # [N] float32 >= 0
    kl_4_1: torch.Tensor        # [N] float32
    kl_4_2: torch.Tensor        # [N] float32
    seq_ids: torch.Tensor       # [N] int64 disjoint sequence IDs
    is_self_built: bool = True

    def __len__(self) -> int:
        return int(self.scalars.shape[0])

    def slice_by_seq_ids(self, keep_seq_ids: Sequence[int]) -> "SDLProbeDataset":
        keep = set(int(s) for s in keep_seq_ids)
        mask = torch.tensor([int(s.item()) in keep for s in self.seq_ids], dtype=torch.bool)
        return SDLProbeDataset(
            h_13=self.h_13[mask],
            h_37_pass1=self.h_37_pass1[mask],
            scalars=self.scalars[mask],
            y_gt1=self.y_gt1[mask],
            y_eq4=self.y_eq4[mask],
            gain_weight=self.gain_weight[mask],
            kl_4_1=self.kl_4_1[mask],
            kl_4_2=self.kl_4_2[mask],
            seq_ids=self.seq_ids[mask],
            is_self_built=self.is_self_built,
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "h_13": self.h_13.cpu(),
                "h_37_pass1": self.h_37_pass1.cpu(),
                "scalars": self.scalars.cpu().float(),
                "y_gt1": self.y_gt1.cpu().float(),
                "y_eq4": self.y_eq4.cpu().float(),
                "gain_weight": self.gain_weight.cpu().float(),
                "kl_4_1": self.kl_4_1.cpu().float(),
                "kl_4_2": self.kl_4_2.cpu().float(),
                "seq_ids": self.seq_ids.cpu().long(),
                "is_self_built": bool(self.is_self_built),
            },
            p,
        )

    @classmethod
    def load(cls, path: str | Path) -> "SDLProbeDataset":
        raw = torch.load(Path(path), map_location="cpu", weights_only=True)
        return cls(**raw)


def viterbi_smooth_dwell_labels(
    raw_scores: Sequence[float] | torch.Tensor,
    *,
    d_min: int = 8,
    esc_penalty: float = 1.25,
    deesc_penalty: float = 2.00,
) -> torch.Tensor:
    """Exact Viterbi DP over binary states `{0, 1}` enforcing minimum dwell `d_min`.

    `raw_scores[t]` is the signed net evidence for state `1` vs state `0` (`> 0` favors
    escalated state `1`, `<= 0` favors fast state `0`). Transitions `0 -> 1` and `1 -> 0`
    are only allowed once the current state has been held for at least `d_min` consecutive
    tokens (with asymmetric penalties so de-escalation is stricter than escalation).
    """
    scores = [float(x) for x in (raw_scores.tolist() if isinstance(raw_scores, torch.Tensor) else raw_scores)]
    t_len = len(scores)
    if t_len == 0:
        return torch.zeros((0,), dtype=torch.float32)

    d = max(1, min(int(d_min), t_len))
    neg_inf = -1e18

    # State encoding: (mode in {0, 1}, age in {1..d}) where age == d means "dwell satisfied (>= d)"
    # Index = mode * d + (age - 1), total 2*d states
    n_states = 2 * d
    dp = [neg_inf] * n_states
    back: list[list[int]] = []

    # Initial token t = 0: can start in mode 0 (age 1) or mode 1 (age 1)
    dp[0 * d + 0] = -scores[0]
    dp[1 * d + 0] = +scores[0]

    for t in range(1, t_len):
        s_t = scores[t]
        ndp = [neg_inf] * n_states
        bp = [-1] * n_states

        for mode in (0, 1):
            emit = s_t if mode == 1 else -s_t
            other = 1 - mode
            trans_pen = esc_penalty if mode == 1 else deesc_penalty

            # Stay in same mode: age 1 -> 2, ..., d-1 -> d, d -> d
            for age in range(1, d + 1):
                cur_idx = mode * d + (age - 1)
                if age == 1:
                    # Entering mode at age 1 only via switching from `other` at age == d
                    prev_idx = other * d + (d - 1)
                    cand = dp[prev_idx] - trans_pen + emit
                    if cand > ndp[cur_idx]:
                        ndp[cur_idx] = cand
                        bp[cur_idx] = prev_idx
                elif age < d:
                    prev_idx = mode * d + (age - 2)
                    cand = dp[prev_idx] + emit
                    if cand > ndp[cur_idx]:
                        ndp[cur_idx] = cand
                        bp[cur_idx] = prev_idx
                else:
                    # age == d: can arrive from (mode, d-1) or stay in (mode, d)
                    for prev_age in (d - 1, d):
                        if prev_age < 1:
                            continue
                        prev_idx = mode * d + (prev_age - 1)
                        cand = dp[prev_idx] + emit
                        if cand > ndp[cur_idx]:
                            ndp[cur_idx] = cand
                            bp[cur_idx] = prev_idx

        dp = ndp
        back.append(bp)

    # Backtrack from best terminal state
    best_state = max(range(n_states), key=lambda idx: dp[idx])
    path_modes = [0] * t_len
    cur = best_state
    for t in range(t_len - 1, 0, -1):
        path_modes[t] = cur // d
        cur = back[t - 1][cur]
    path_modes[0] = cur // d
    return torch.tensor(path_modes, dtype=torch.float32)


@torch.no_grad()
def compute_oracle_labels_viterbi(
    p_k1: torch.Tensor,
    p_k4: torch.Tensor,
    *,
    p_k2: torch.Tensor | None = None,
    cfg: OracleLabelConfig | None = None,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Compute exact K=4 vs K=1 (and K=2) divergence utility + Viterbi-smoothed dwell labels.

    Args:
        p_k1: `[T, V]` target-step probabilities from K=1 along a self-built prefix.
        p_k4: `[T, V]` target-step probabilities from K=4 along the same prefix.
        p_k2: optional `[T, V]` probabilities from K=2.
    """
    c = OracleLabelConfig() if cfg is None else cfg
    p1 = p_k1.float().clamp(min=eps)
    p4 = p_k4.float().clamp(min=eps)
    t_len = p4.shape[0]

    kl_4_1 = (p4 * (torch.log(p4) - torch.log(p1))).sum(dim=-1).clamp(min=0.0)
    if p_k2 is not None:
        p2 = p_k2.float().clamp(min=eps)
        kl_4_2 = (p4 * (torch.log(p4) - torch.log(p2))).sum(dim=-1).clamp(min=0.0)
    else:
        kl_4_2 = kl_4_1 * 0.5

    v1 = torch.argmax(p1, dim=-1)
    v4 = torch.argmax(p4, dim=-1)
    p4_max = p4.max(dim=-1).values
    high_conf_disagree = ((p4_max > c.p4_conf_threshold) & (v1 != v4)).float()

    # Forward-horizon discounted downstream divergence (adjoint future-utility proxy)
    fut_util = torch.zeros_like(kl_4_1)
    h_fwd = max(0, int(c.forward_horizon))
    if h_fwd > 0 and t_len > 1:
        for delta in range(1, h_fwd + 1):
            w = c.forward_gamma ** (delta - 1)
            if delta < t_len:
                fut_util[:-delta] += w * kl_4_1[delta:]
        fut_util = fut_util / max(1.0, sum(c.forward_gamma ** (k - 1) for k in range(1, h_fwd + 1)))

    # Immediate + future utility score
    eff_util_4 = kl_4_1 + c.forward_weight * fut_util + 0.50 * high_conf_disagree
    eff_util_2 = (kl_4_1 - 0.5 * kl_4_2).clamp(min=0.0) + c.forward_weight * fut_util + 0.35 * high_conf_disagree

    raw_eq4 = ((kl_4_1 > c.kl_eq4_threshold) | (high_conf_disagree > 0.5) | (eff_util_4 > c.kl_eq4_threshold * 1.5)).float()
    raw_gt1 = ((kl_4_1 > c.kl_gt1_threshold) | (raw_eq4 > 0.5)).float()

    # Signed Viterbi evidence centered at thresholds
    ev_eq4 = (eff_util_4 - c.kl_eq4_threshold) / max(c.kl_eq4_threshold, 1e-4) + 1.5 * high_conf_disagree
    ev_gt1 = (eff_util_2 - c.kl_gt1_threshold) / max(c.kl_gt1_threshold, 1e-4) + 1.5 * high_conf_disagree
    ev_eq4 = ev_eq4.clamp(min=-4.0, max=6.0)
    ev_gt1 = ev_gt1.clamp(min=-4.0, max=6.0)

    y_eq4 = viterbi_smooth_dwell_labels(
        ev_eq4,
        d_min=c.viterbi_d_min,
        esc_penalty=c.viterbi_esc_penalty,
        deesc_penalty=c.viterbi_deesc_penalty,
    )
    y_gt1 = viterbi_smooth_dwell_labels(
        ev_gt1,
        d_min=c.viterbi_d_min,
        esc_penalty=c.viterbi_esc_penalty,
        deesc_penalty=c.viterbi_deesc_penalty,
    )
    # Enforce strict ordinal monotonicity: y_gt1 >= y_eq4 everywhere
    y_gt1 = torch.maximum(y_gt1, y_eq4)

    gain_weight = (1.0 + eff_util_4 / max(c.kl_eq4_threshold, 1e-4)).clamp(
        min=c.gain_clip_min, max=c.gain_clip_max
    )
    return {
        "kl_4_1": kl_4_1,
        "kl_4_2": kl_4_2,
        "raw_gt1": raw_gt1,
        "raw_eq4": raw_eq4,
        "y_gt1": y_gt1,
        "y_eq4": y_eq4,
        "gain_weight": gain_weight,
        "high_conf_disagree": high_conf_disagree,
    }


# =============================================================================
# Self-Built Paired Trajectory Feature Collector (Theorem 5 Compliant)
# =============================================================================

@torch.no_grad()
def _extract_k1_step_features(
    model: d2t.Dory2ForCausalLM,
    token_ids: Sequence[int],
    *,
    fsm: StructuralFSM | None = None,
    ema_alpha: float = 0.20,
    record_from: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run causal K=1 pass over `token_ids`, returning `(h_13, h_37_p1, scalars_fp32, probs_k1)`."""
    device = next(model.parameters()).device
    core_gdp_ids = [
        i for i in range(model.n_in, model.n_in + model.n_rec)
        if model.layers[i].ltype == "linear_attention"
    ]
    cache = model.new_cache()
    if fsm is not None:
        fsm.reset()

    h13_list: list[torch.Tensor] = []
    h37_list: list[torch.Tensor] = []
    sc_list: list[torch.Tensor] = []
    p1_list: list[torch.Tensor] = []
    ema_surp = 0.0
    prev_ssm: dict[int, torch.Tensor] = {}

    for pos, tid in enumerate(token_ids):
        inp = torch.tensor([[int(tid)]], dtype=torch.long, device=device)
        with ieee_fp32_guard():
            x = model.embed_tokens(inp)
            h_in = model._run_input_block(x, cache=cache)

            # Capture exact max forget-gate flush across Core GDP layers during K=1 step
            flush_vals: list[float] = []
            state = model._run_recurrent_loop(h_in, h_in, 1, 0, kv_mode="per_loop", cache=cache)
            innov_norms: list[float] = []
            for li in core_gdp_ids:
                cur_s = cache["gdp"][(li, 0)]["ssm"].float()
                if li in prev_ssm:
                    innov_norms.append(float((cur_s - prev_ssm[li]).norm().item()))
                else:
                    innov_norms.append(float(cur_s.norm().item()))
                prev_ssm[li] = cur_s.clone()
                # Estimate forget-gate flush from layer A_log / dt_bias (lightweight scalar proxy)
                ly_gdp = model.layers[li].mixer
                a_log_exp = -torch.exp(ly_gdp.A_log.float().clamp(max=20.0))
                sp = F.softplus(ly_gdp.dt_bias.float())
                g_nom = torch.exp((a_log_exp * sp).clamp(min=-1e4))
                flush_vals.append(float((1.0 - g_nom).max().item()))

            xo = model._run_output_block(state, 1, cache=cache)
            hidden = model.norm_f(xo)
            logits = d2t._decode_linear(model.lm_head, hidden)[:, -1, :]
            probs = F.softmax(logits.float(), dim=-1)

        fsm_flags = fsm.step(int(tid)).flags_fp32 if fsm is not None else (0.0, 0.0, 0.0)
        mean_innov = sum(innov_norms) / max(1, len(innov_norms))
        max_flush = max(flush_vals) if flush_vals else 0.0

        sc = Rank32DualTapTriggerProbe.extract_online_scalars(
            logits,
            h_in[:, -1, :],
            state[:, -1, :],
            ema_surprisal=ema_surp,
            mean_gdp_innov_norm=mean_innov,
            max_forget_flush=max_flush,
            fsm_flags=fsm_flags,
        )

        # Update EMA surprisal for next token if next token exists
        if pos + 1 < len(token_ids):
            nxt = int(token_ids[pos + 1])
            nll = -math.log(max(float(probs[0, nxt].item()), 1e-12))
            ema_surp = nll if pos == 0 else (ema_alpha * nll + (1.0 - ema_alpha) * ema_surp)

        if pos >= int(record_from):
            h13_list.append(h_in[:, -1, :].detach().cpu())
            h37_list.append(state[:, -1, :].detach().cpu())
            sc_list.append(sc.squeeze(0).detach().cpu())
            p1_list.append(probs.squeeze(0).detach().cpu())

    return (
        torch.cat(h13_list, dim=0),
        torch.cat(h37_list, dim=0),
        torch.stack(sc_list, dim=0),
        torch.stack(p1_list, dim=0),
    )


def resolve_sdl_safe_eos_ids(
    tokenizer: Any | None = None,
    *,
    eos_token_id: int | Sequence[int] | None = None,
    fallback: Sequence[int] = (11, 2),
) -> tuple[int, ...]:
    """Resolve EOS token IDs strictly excluding `0` and `unk_token_id` (prevents `!` EOS trap)."""
    forbidden: set[int] = {0}
    if tokenizer is not None:
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if unk_id is not None:
            forbidden.add(int(unk_id))
    out: list[int] = []

    def _add(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, (list, tuple, set)):
            for x in val:
                _add(x)
            return
        iv = int(val)
        if iv > 0 and iv not in forbidden and iv not in out:
            out.append(iv)

    _add(eos_token_id)
    if tokenizer is not None:
        _add(getattr(tokenizer, "eos_token_id", None))
        for special_eos in ("<|im_end|>", "</s>"):
            try:
                ids = tokenizer.encode(special_eos, add_special_tokens=False)
                if len(ids) == 1:
                    _add(ids[0])
            except Exception:
                pass
    for fb in fallback:
        _add(fb)
    return tuple(out) if out else (11, 2)


def load_sdl_tokenizer(model_dir: str | Path) -> Any:
    """Transformers v5-safe tokenizer loader: PreTrainedTokenizerFast -> Qwen2TokenizerFast -> AutoTokenizer."""
    try:
        from transformers import PreTrainedTokenizerFast

        md = Path(model_dir)
        if not md.is_dir():
            md = resolve_dory2_model_dir(model_dir)
        tok_file = md / "tokenizer.json"
        if tok_file.is_file():
            tcfg_path = md / "tokenizer_config.json"
            tcfg = json.loads(tcfg_path.read_text(encoding="utf-8")) if tcfg_path.is_file() else {}
            ct_path = md / "chat_template.jinja"
            chat_template = ct_path.read_text(encoding="utf-8") if ct_path.is_file() else tcfg.get("chat_template")

            def _tok_str(val: Any) -> str | None:
                if isinstance(val, dict):
                    return val.get("content")
                return str(val) if val is not None else None

            bos = _tok_str(tcfg.get("bos_token"))
            eos = _tok_str(tcfg.get("eos_token"))
            unk = _tok_str(tcfg.get("unk_token"))
            pad = _tok_str(tcfg.get("pad_token")) or eos
            return PreTrainedTokenizerFast(
                tokenizer_file=str(tok_file),
                bos_token=bos,
                eos_token=eos,
                unk_token=unk,
                pad_token=pad,
                chat_template=chat_template,
            )
    except Exception:
        pass
    try:
        from transformers import Qwen2TokenizerFast

        return Qwen2TokenizerFast.from_pretrained(str(model_dir))
    except Exception:
        pass
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)


@torch.no_grad()
def collect_self_built_oracle_dataset(
    model: d2t.Dory2ForCausalLM,
    prompt_token_seqs: Sequence[Sequence[int]],
    *,
    rollout_tokens_per_prompt: int = 24,
    include_k2: bool = False,
    fsm_factory: Any | None = None,
    label_cfg: OracleLabelConfig | None = None,
    eos_token_id: int | Sequence[int] | None = None,
    eos_token_ids: Sequence[int] | None = None,
    think_end_id: int | None = None,
    kv_quant: str = "bf16",
    store_dtype: torch.dtype = torch.bfloat16,
) -> SDLProbeDataset:
    """Build a Theorem-5-compliant self-built dual-tap oracle dataset on live `Dory2ForCausalLM`.

    For each prompt:
      1. Generates a self-built continuation under `K=1` (reflecting the actual low-depth
         self-built prefix distribution the runtime probe operates on, NOT frozen native-only
         prefixes!), stopping strictly on safe EOS (`!= 0`), genuine repetition loop, or
         physical VRAM context headroom (`rollout_tokens_per_prompt=0` for pure physics-only).
      2. Runs paired `K=1` (capturing `h_13`, `h_37^(1)`, 10 FP32 scalars, `P_1`), `K=4`
         (capturing `P_4`), and optional `K=2` (`P_2`) passes over the self-built prefix.
      3. Computes Viterbi-smoothed dwell labels (`y_gt1`, `y_eq4`) and gain weights `w_t`.
    """
    device = next(model.parameters()).device
    engine = SDLEngine(model, use_triton_wy=(device.type == "cuda"))

    eos_set: set[int] = set()
    if eos_token_ids is not None:
        eos_set.update(int(x) for x in eos_token_ids if int(x) > 0)
    if eos_token_id is not None:
        if isinstance(eos_token_id, (list, tuple, set)):
            eos_set.update(int(x) for x in eos_token_id if int(x) > 0)
        elif int(eos_token_id) > 0:
            eos_set.add(int(eos_token_id))

    kv_q = str(kv_quant or "bf16").strip().lower()
    if kv_q == "none":
        kv_q = "bf16"
    max_pos = int(model.cfg_dict.get("max_position_embeddings", 262144))
    phys_ctx = max_pos
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info(device)
            phys_ctx = compute_physical_context_limit(
                model.cfg_dict, int(free_b), loops=4, kv_mode="per_loop", kv_quant=kv_q, batch_size=1
            )
        except Exception:
            phys_ctx = max_pos

    all_h13: list[torch.Tensor] = []
    all_h37: list[torch.Tensor] = []
    all_sc: list[torch.Tensor] = []
    all_y1: list[torch.Tensor] = []
    all_y4: list[torch.Tensor] = []
    all_w: list[torch.Tensor] = []
    all_kl41: list[torch.Tensor] = []
    all_kl42: list[torch.Tensor] = []
    all_seq: list[torch.Tensor] = []

    for seq_idx, p_ids in enumerate(prompt_token_seqs):
        if not p_ids:
            continue
        phys_room = max(1, phys_ctx - len(p_ids) - 16)
        step_lim = phys_room if int(rollout_tokens_per_prompt) <= 0 else min(phys_room, int(rollout_tokens_per_prompt))
        # Step 1: Generate self-built continuation using SDLEngine at K=1 (Theorem 5!)
        req = engine.create_request(f"oracle_sb_{seq_idx}", initial_k=1)
        last_logits: torch.Tensor | None = None
        for tid in p_ids:
            last_logits, _ = engine.step_token(
                req, int(tid), enable_mode_b_fallback=False, enable_maintenance_flush=False
            )
        gen_ids: list[int] = []
        assert last_logits is not None
        nxt = int(torch.argmax(last_logits, dim=-1).item())
        for step_i in range(step_lim):
            gen_ids.append(nxt)
            if nxt in eos_set:
                break
            if step_i >= 47 and step_i % 16 == 15:
                is_lp, _ = d2t.detect_genuine_repetition_loop(gen_ids, p_ids, think_end_id=think_end_id)
                if is_lp:
                    break
            last_logits, _ = engine.step_token(
                req, nxt, enable_mode_b_fallback=False, enable_maintenance_flush=False
            )
            nxt = int(torch.argmax(last_logits, dim=-1).item())

        full_seq = list(p_ids) + gen_ids
        gen_start = len(p_ids)

        # Step 2: Paired K=1 feature extraction + K=4 (and optional K=2) exact oracle pass
        # Slice hidden states to [gen_start:] BEFORE lm_head to avoid materializing [T_prompt, 131k] logits!
        fsm = fsm_factory() if fsm_factory is not None else None
        h13_g, h37_g, sc_g, p1_g = _extract_k1_step_features(
            model, full_seq, fsm=fsm, record_from=gen_start
        )

        ids_t = torch.tensor([full_seq], dtype=torch.long, device=device)
        with ieee_fp32_guard():
            h4 = model.forward_hidden(ids_t, n_loops=4, kv_mode="per_loop")[:, gen_start:, :]
            l4_g = d2t._decode_linear(model.lm_head, h4).squeeze(0)
            p4_g = F.softmax(l4_g.float(), dim=-1).cpu()
            del h4, l4_g
            p2_g: torch.Tensor | None = None
            if include_k2:
                h2 = model.forward_hidden(ids_t, n_loops=2, kv_mode="per_loop")[:, gen_start:, :]
                l2_g = d2t._decode_linear(model.lm_head, h2).squeeze(0)
                p2_g = F.softmax(l2_g.float(), dim=-1).cpu()
                del h2, l2_g

        lbl = compute_oracle_labels_viterbi(p1_g, p4_g, p_k2=p2_g, cfg=label_cfg)
        n_tok = sc_g.shape[0]
        all_h13.append(h13_g.to(store_dtype))
        all_h37.append(h37_g.to(store_dtype))
        all_sc.append(sc_g.float())
        all_y1.append(lbl["y_gt1"])
        all_y4.append(lbl["y_eq4"])
        all_w.append(lbl["gain_weight"])
        all_kl41.append(lbl["kl_4_1"])
        all_kl42.append(lbl["kl_4_2"])
        all_seq.append(torch.full((n_tok,), seq_idx, dtype=torch.long))

    return SDLProbeDataset(
        h_13=torch.cat(all_h13, dim=0),
        h_37_pass1=torch.cat(all_h37, dim=0),
        scalars=torch.cat(all_sc, dim=0),
        y_gt1=torch.cat(all_y1, dim=0),
        y_eq4=torch.cat(all_y4, dim=0),
        gain_weight=torch.cat(all_w, dim=0),
        kl_4_1=torch.cat(all_kl41, dim=0),
        kl_4_2=torch.cat(all_kl42, dim=0),
        seq_ids=torch.cat(all_seq, dim=0),
        is_self_built=True,
    )


# =============================================================================
# Gain-Weighted BCE_delta Trainer + Annealed Auxiliary-Loss-Free Load Biasing
# =============================================================================

def _binary_auroc(probs: torch.Tensor, labels: torch.Tensor) -> float:
    p = probs.detach().float().cpu()
    y = labels.detach().float().cpu()
    pos = y > 0.5
    neg = ~pos
    n_pos = int(pos.sum().item())
    n_neg = int(neg.sum().item())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = torch.argsort(p, descending=False)
    ranks = torch.arange(1, len(p) + 1, dtype=torch.float64)
    sum_pos_ranks = ranks[pos[order]].sum().item()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _probe_logits_fp32(
    probe: Rank32DualTapTriggerProbe,
    h_13: torch.Tensor,
    h_37: torch.Tensor,
    scalars: torch.Tensor,
) -> torch.Tensor:
    """Differentiable strict-FP32 forward returning raw logits `[B, 2]`."""
    b = scalars.shape[0]
    r13 = F.linear(
        probe._rmsnorm_fp32(h_13.reshape(b, probe.hidden_size), probe.norm_h13_weight),
        probe.proj_h13.weight,
    )
    r37 = F.linear(
        probe._rmsnorm_fp32(h_37.reshape(b, probe.hidden_size), probe.norm_h37_weight),
        probe.proj_h37.weight,
    )
    feat = torch.cat([r13, r37, scalars.float().reshape(b, probe.NUM_SCALARS)], dim=-1)
    return probe.mlp(feat)


@dataclass
class ProbeTrainResult:
    probe: Rank32DualTapTriggerProbe
    initial_loss: float
    final_loss: float
    final_load_bias: tuple[float, float]
    train_auroc_gt1: float
    train_auroc_eq4: float
    train_brier_gt1: float
    train_brier_eq4: float
    epochs: int


def train_trigger_probe(
    dataset: SDLProbeDataset,
    *,
    hidden_size: int | None = None,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    load_bias_lr: float = 0.05,
    target_rate_gt1: float | None = None,
    target_rate_eq4: float | None = None,
    seed: int = 42,
    device: str | torch.device = "cpu",
) -> ProbeTrainResult:
    """Train `Rank32DualTapTriggerProbe` in strict IEEE FP32 with gain-weighted `BCE_delta`
    and auxiliary-loss-free load biasing annealed strictly to `0.0`.
    """
    torch.manual_seed(seed)
    dev = torch.device(device)
    h = int(dataset.h_13.shape[-1]) if hidden_size is None else int(hidden_size)
    probe = Rank32DualTapTriggerProbe(hidden_size=h).to(device=dev, dtype=torch.float32)

    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, p in probe.named_parameters():
        if p.ndim < 2 or "norm" in name or "bias" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": float(weight_decay)},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=float(lr),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)))

    n = len(dataset)
    if n == 0:
        raise ValueError("Cannot train trigger probe on an empty dataset")

    # Target active rates default to empirical oracle base rates (clamped to [0.10, 0.90])
    tgt_1 = float(dataset.y_gt1.mean().item()) if target_rate_gt1 is None else float(target_rate_gt1)
    tgt_4 = float(dataset.y_eq4.mean().item()) if target_rate_eq4 is None else float(target_rate_eq4)
    tgt_1 = max(0.10, min(0.90, tgt_1))
    tgt_4 = max(0.10, min(0.90, tgt_4))

    # Auxiliary-loss-free selection-only load bias (annealed linearly -> 0.0 by final epoch!)
    load_bias = torch.zeros(2, dtype=torch.float32, device=dev)

    h13_all = dataset.h_13.to(dev)
    h37_all = dataset.h_37_pass1.to(dev)
    sc_all = dataset.scalars.to(device=dev, dtype=torch.float32)
    y1_all = dataset.y_gt1.to(device=dev, dtype=torch.float32)
    y4_all = dataset.y_eq4.to(device=dev, dtype=torch.float32)
    w_all = dataset.gain_weight.to(device=dev, dtype=torch.float32)

    initial_loss = 0.0
    final_loss = 0.0

    probe.train()
    g_perm = torch.Generator(device="cpu").manual_seed(seed)
    with ieee_fp32_guard():
        for ep in range(max(1, int(epochs))):
            # Cosine/linear annealing factor: 1.0 at ep=0 -> 0.0 at final epoch
            anneal = max(0.0, 1.0 - (ep / max(1, epochs - 1))) if epochs > 1 else 0.0
            eff_bias = (load_bias * anneal).detach()

            perm = torch.randperm(n, generator=g_perm)
            ep_loss_sum = 0.0
            ep_count = 0

            for s0 in range(0, n, max(1, int(batch_size))):
                idx = perm[s0 : s0 + batch_size].to(dev)
                opt.zero_grad(set_to_none=True)

                logits = _probe_logits_fp32(probe, h13_all[idx], h37_all[idx], sc_all[idx])
                # Gain-weighted BCE_delta (selection-only detached load bias added to logits,
                # zero auxiliary gradient distortion!)
                adj_logits = logits + eff_bias.unsqueeze(0)
                bce_1 = F.binary_cross_entropy_with_logits(adj_logits[:, 0], y1_all[idx], reduction="none")
                bce_4 = F.binary_cross_entropy_with_logits(adj_logits[:, 1], y4_all[idx], reduction="none")

                # Enforce ordinal consistency gently (p_eq4 <= p_gt1)
                ord_pen = F.relu(logits[:, 1] - logits[:, 0]).pow(2) * 0.1
                wb = w_all[idx]
                loss = ((wb * (bce_1 + bce_4)) / wb.sum().clamp(min=1e-6)).sum() + ord_pen.mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
                opt.step()

                # Auxiliary-loss-free load-bias update (sign step, annealed to 0 at end!)
                if anneal > 0.0:
                    with torch.no_grad():
                        sel = (torch.sigmoid(adj_logits) >= 0.5).float().mean(dim=0)
                        load_bias[0] += load_bias_lr * anneal * (tgt_1 - sel[0])
                        load_bias[1] += load_bias_lr * anneal * (tgt_4 - sel[1])
                        load_bias.clamp_(-1.5, 1.5)

                bs = int(idx.numel())
                ep_loss_sum += float(loss.item()) * bs
                ep_count += bs

            sched.step()
            avg_loss = ep_loss_sum / max(1, ep_count)
            if ep == 0:
                initial_loss = avg_loss
            final_loss = avg_loss

    # Final annealed bias is strictly 0.0!
    final_bias = (0.0, 0.0)
    probe.eval()
    with torch.no_grad(), ieee_fp32_guard():
        p1, p4 = probe(h13_all, h37_all, sc_all)
        auroc_1 = _binary_auroc(p1, y1_all)
        auroc_4 = _binary_auroc(p4, y4_all)
        brier_1 = float((p1 - y1_all).pow(2).mean().item())
        brier_4 = float((p4 - y4_all).pow(2).mean().item())

    return ProbeTrainResult(
        probe=probe,
        initial_loss=initial_loss,
        final_loss=final_loss,
        final_load_bias=final_bias,
        train_auroc_gt1=auroc_1,
        train_auroc_eq4=auroc_4,
        train_brier_gt1=brier_1,
        train_brier_eq4=brier_4,
        epochs=int(epochs),
    )


# =============================================================================
# Compositional Conformal Risk Control (CompCRC, alpha <= 0.015)
# =============================================================================

@dataclass
class CompCRCResult:
    tau_1: float
    tau_2: float
    alpha: float
    n_cal_sequences: int
    empirical_risk: float
    crc_upper_bound: float
    certified: bool
    escalation_rate_gt1: float
    escalation_rate_eq4: float


@torch.no_grad()
def calibrate_comp_crc(
    probe: Rank32DualTapTriggerProbe,
    cal_dataset: SDLProbeDataset,
    *,
    alpha: float = 0.015,
    grid_steps: int = 41,
    device: str | torch.device | None = None,
) -> CompCRCResult:
    """Calibrate `(tau_1, tau_2)` via finite-sample Compositional Conformal Risk Control (CompCRC).

    Disjoint sequence-level bounded loss `L_i(tau_1, tau_2) in [0, 1]`:
      gain-weighted fraction of oracle-critical tokens (`y_gt1 == 1` missed by `p_gt1 < tau_1`,
      or `y_eq4 == 1` missed by `p_eq4 < tau_2` or `p_gt1 < tau_1`).
    Certifies:
      `R_hat_plus(tau_1, tau_2) = (sum_{i=1}^{n_cal} L_i + 1.0) / (n_cal + 1) <= alpha`.
    Selects the highest-threshold (lowest escalation rate) pair satisfying the CRC bound.
    """
    dev = next(probe.parameters()).device if device is None else torch.device(device)
    probe.eval()
    with ieee_fp32_guard():
        p1, p4 = probe(
            cal_dataset.h_13.to(dev),
            cal_dataset.h_37_pass1.to(dev),
            cal_dataset.scalars.to(device=dev, dtype=torch.float32),
        )
    p1_c = p1.cpu()
    p4_c = p4.cpu()
    y1_c = cal_dataset.y_gt1.cpu()
    y4_c = cal_dataset.y_eq4.cpu()
    w_c = cal_dataset.gain_weight.cpu()
    seq_c = cal_dataset.seq_ids.cpu()

    uniq_seqs = torch.unique(seq_c).tolist()
    n_cal = len(uniq_seqs)
    if n_cal == 0:
        raise ValueError("Calibration dataset has zero sequences")

    # Pre-slice per-sequence tensors for fast exact grid search
    seq_slices = []
    for sid in uniq_seqs:
        m = seq_c == sid
        seq_slices.append((p1_c[m], p4_c[m], y1_c[m], y4_c[m], w_c[m]))

    grid = [round(i / max(1, grid_steps - 1), 6) for i in range(grid_steps)]
    best: tuple[float, float, float, float, float, float, float] | None = None
    fallback: tuple[float, float, float, float, float, float, float] | None = None

    for tau_1 in grid:
        for tau_2 in grid:
            # Dominance-safe ordinal cascade: tau_2 <= tau_1
            if tau_2 > tau_1 + 1e-9:
                continue
            loss_sum = 0.0
            for sp1, sp4, sy1, sy4, sw in seq_slices:
                pred_gt1 = sp1 >= tau_1
                pred_eq4 = (sp1 >= tau_1) & (sp4 >= tau_2)
                miss_gt1 = (sy1 > 0.5) & (~pred_gt1)
                miss_eq4 = (sy4 > 0.5) & (~pred_eq4)
                miss = (miss_gt1 | miss_eq4).float()
                seq_loss = float((sw * miss).sum().item() / sw.sum().clamp(min=1e-6).item())
                loss_sum += min(1.0, max(0.0, seq_loss))

            emp_risk = loss_sum / n_cal
            crc_ub = (loss_sum + 1.0) / (n_cal + 1.0)
            r_gt1 = float((p1_c >= tau_1).float().mean().item())
            r_eq4 = float(((p1_c >= tau_1) & (p4_c >= tau_2)).float().mean().item())
            cost_proxy = r_gt1 + r_eq4  # prefer lower escalation rate among certified pairs

            cand = (cost_proxy, tau_1, tau_2, emp_risk, crc_ub, r_gt1, r_eq4)
            if crc_ub <= alpha + 1e-12:
                if best is None or cand[0] < best[0] or (cand[0] == best[0] and (tau_1 + tau_2) > (best[1] + best[2])):
                    best = cand
            if fallback is None or crc_ub < fallback[4] or (abs(crc_ub - fallback[4]) < 1e-12 and cand[0] < fallback[0]):
                fallback = cand

    if best is not None:
        _, t1, t2, er, ub, rg1, rg4 = best
        return CompCRCResult(
            tau_1=t1,
            tau_2=t2,
            alpha=float(alpha),
            n_cal_sequences=n_cal,
            empirical_risk=er,
            crc_upper_bound=ub,
            certified=True,
            escalation_rate_gt1=rg1,
            escalation_rate_eq4=rg4,
        )

    assert fallback is not None
    _, t1, t2, er, ub, rg1, rg4 = fallback
    return CompCRCResult(
        tau_1=t1,
        tau_2=t2,
        alpha=float(alpha),
        n_cal_sequences=n_cal,
        empirical_risk=er,
        crc_upper_bound=ub,
        certified=False,
        escalation_rate_gt1=rg1,
        escalation_rate_eq4=rg4,
    )


# =============================================================================
# Compact FP32 Checkpoint Export / Load (< 1 MB at H=3072)
# =============================================================================

def save_sdl_probe_checkpoint(
    path: str | Path,
    probe: Rank32DualTapTriggerProbe,
    crc: CompCRCResult,
    *,
    train_metrics: Mapping[str, Any] | None = None,
    label_cfg: OracleLabelConfig | None = None,
) -> Path:
    """Save compact strict-FP32 `sdl_trigger_probe.pt` (`~825 KB < 1 MB` at `H=3072`)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    state_fp32 = {k: v.detach().cpu().float() for k, v in probe.state_dict().items()}
    payload: dict[str, Any] = {
        "format_version": "sdl_trigger_probe_v1",
        "config": {
            "hidden_size": probe.hidden_size,
            "rank": probe.rank,
            "mlp_hidden": int(probe.mlp[0].out_features),
            "eps": probe.eps,
        },
        "thresholds": {
            "tau_1": float(crc.tau_1),
            "tau_2": float(crc.tau_2),
        },
        "comp_crc": asdict(crc),
        "train_metrics": dict(train_metrics or {}),
        "label_config": asdict(label_cfg) if label_cfg is not None else {},
        "state_dict": state_fp32,
    }
    torch.save(payload, p)
    return p


def load_sdl_probe_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[Rank32DualTapTriggerProbe, dict[str, Any]]:
    """Load strict-FP32 `Rank32DualTapTriggerProbe` + calibrated thresholds & metadata."""
    raw = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = raw["config"]
    probe = Rank32DualTapTriggerProbe(
        hidden_size=int(cfg["hidden_size"]),
        rank=int(cfg["rank"]),
        mlp_hidden=int(cfg["mlp_hidden"]),
        eps=float(cfg["eps"]),
    )
    probe.load_state_dict({k: v.float() for k, v in raw["state_dict"].items()})
    probe.to(device=device, dtype=torch.float32)
    probe.eval()
    meta = {
        "format_version": raw.get("format_version", "sdl_trigger_probe_v1"),
        "thresholds": raw["thresholds"],
        "comp_crc": raw["comp_crc"],
        "train_metrics": raw.get("train_metrics", {}),
        "label_config": raw.get("label_config", {}),
    }
    return probe, meta


# =============================================================================
# CLI Entrypoint for Live L4 / CUDA Probe Training & CompCRC Calibration
# =============================================================================

DEFAULT_CALIBRATION_PROMPTS: tuple[str, ...] = (
    "<|im_start|>user\nWrite a Python function to compute the longest increasing subsequence in O(n log n) time.<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "<|im_start|>user\nSolve 3x^2 - 14x + 8 = 0 and verify both roots.<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "<|im_start|>user\nImplement an LRU cache with O(1) get and put using a doubly linked list and hash map.<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "<|im_start|>user\nExplain how Raft leader election prevents split votes.<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "<|im_start|>user\nWrite a SQL query to find the top 3 earners per department.<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "<|im_start|>user\nDerive the closed-form sum of i^2 from i=1 to n by induction.<|im_end|>\n<|im_start|>assistant\n<think>\n",
)


def format_dory2_chat_prompt(row_or_text: Mapping[str, Any] | str, tokenizer: Any | None = None) -> str:
    """Format a decontaminated prompt row (`messages` or `prompt`) using Dory 2.0 native chat template."""
    if isinstance(row_or_text, Mapping):
        msgs = row_or_text.get("messages")
        if isinstance(msgs, list) and msgs:
            if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
                try:
                    return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                except Exception:
                    pass
            parts: list[str] = []
            for m in msgs:
                if isinstance(m, Mapping):
                    role = str(m.get("role") or "user")
                    content = str(m.get("content") or "")
                    parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            return "".join(parts) + "<|im_start|>assistant\n<think>\n"
        txt = str(row_or_text.get("prompt") or row_or_text.get("text") or "")
    else:
        txt = str(row_or_text or "")

    if not txt:
        return ""
    if "<|im_start|>" in txt:
        return txt
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": txt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except Exception:
            pass
    return f"<|im_start|>user\n{txt}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def _load_prompts_jsonl(path: Path, max_prompts: int, *, tokenizer: Any | None = None) -> list[str]:
    prompts: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            txt = format_dory2_chat_prompt(row, tokenizer=tokenizer)
            if txt:
                prompts.append(txt)
            if len(prompts) >= max_prompts:
                break
    return prompts


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train & CompCRC-calibrate SDL Rank-32 Dual-Tap Trigger Probe.")
    ap.add_argument("--model-dir", type=str, required=True, help="Local Dory 2.0 checkpoint dir or HF repo ID.")
    ap.add_argument(
        "--prompts-jsonl",
        type=str,
        default=None,
        help="Optional decontaminated JSONL prompt file (e.g. results/router_v3_prompts_strat180.jsonl).",
    )
    ap.add_argument("--dataset-in", type=str, default=None, help="Optional pre-collected SDLProbeDataset .pt path.")
    ap.add_argument("--dataset-out", type=str, default=None, help="Optional path to save collected oracle dataset .pt.")
    ap.add_argument("--out-ckpt", type=str, required=True, help="Output path for sdl_trigger_probe.pt (<1 MB).")
    ap.add_argument("--max-prompts", type=int, default=32)
    ap.add_argument(
        "--rollout-tokens",
        type=int,
        default=0,
        help="Oracle self-built tokens per prompt (0 = physics-only context limit; stops on EOS or genuine repetition loop).",
    )
    ap.add_argument("--kv-quant", type=str, default="bf16")
    ap.add_argument("--include-k2", action="store_true")
    ap.add_argument("--d-min", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--alpha", type=float, default=0.015, help="CompCRC target risk ceiling (<= 0.015).")
    ap.add_argument("--cal-frac", type=float, default=0.35, help="Disjoint sequence fraction reserved for CompCRC.")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float32"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    lbl_cfg = OracleLabelConfig(viterbi_d_min=args.d_min)

    if args.dataset_in:
        ds = SDLProbeDataset.load(args.dataset_in)
    else:
        dt = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
        resolved_dir = resolve_dory2_model_dir(args.model_dir)
        tok = load_sdl_tokenizer(resolved_dir)
        model = d2t.Dory2ForCausalLM.from_pretrained_safetensors(
            resolved_dir, dtype=dt, device=args.device, use_triton_gdp=(args.device.startswith("cuda"))
        )
        model.eval()

        if args.prompts_jsonl:
            raw_prompts = _load_prompts_jsonl(Path(args.prompts_jsonl), args.max_prompts, tokenizer=tok)
        else:
            raw_prompts = list(DEFAULT_CALIBRATION_PROMPTS[: args.max_prompts])

        prompt_seqs = [tok.encode(p, add_special_tokens=False) for p in raw_prompts]
        think_open = tok.encode("<think>", add_special_tokens=False)
        think_close = tok.encode("</think>", add_special_tokens=False)
        tool_open = tok.encode("<tool_call>", add_special_tokens=False)
        tool_close = tok.encode("</tool_call>", add_special_tokens=False)
        closed_delims = []
        for ch in (".", "\n", ";", "}", "]", ")"):
            ids = tok.encode(ch, add_special_tokens=False)
            if len(ids) == 1:
                closed_delims.append(ids[0])
        safe_eos_ids = resolve_sdl_safe_eos_ids(tok)

        def _make_fsm() -> StructuralFSM:
            return StructuralFSM(
                think_open_ids=think_open[-1:],
                think_close_ids=think_close[-1:],
                tool_open_ids=tool_open[-1:],
                tool_close_ids=tool_close[-1:],
                closed_delim_ids=closed_delims,
            )

        ds = collect_self_built_oracle_dataset(
            model,
            prompt_seqs,
            rollout_tokens_per_prompt=args.rollout_tokens,
            include_k2=args.include_k2,
            fsm_factory=_make_fsm,
            label_cfg=lbl_cfg,
            eos_token_ids=safe_eos_ids,
            think_end_id=think_close[-1] if think_close else None,
            kv_quant=args.kv_quant,
        )
        if args.dataset_out:
            ds.save(args.dataset_out)

    # Disjoint sequence-level train / CompCRC calibration split
    uniq_seqs = sorted(int(s) for s in torch.unique(ds.seq_ids).tolist())
    n_cal = max(1, int(round(len(uniq_seqs) * args.cal_frac)))
    if len(uniq_seqs) >= 2:
        train_seqs = uniq_seqs[:-n_cal]
        cal_seqs = uniq_seqs[-n_cal:]
    else:
        train_seqs = uniq_seqs
        cal_seqs = uniq_seqs

    train_ds = ds.slice_by_seq_ids(train_seqs)
    cal_ds = ds.slice_by_seq_ids(cal_seqs)

    res = train_trigger_probe(
        train_ds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
    )
    crc = calibrate_comp_crc(res.probe, cal_ds, alpha=args.alpha, device=args.device)
    out_path = save_sdl_probe_checkpoint(
        args.out_ckpt,
        res.probe,
        crc,
        train_metrics={
            "initial_loss": res.initial_loss,
            "final_loss": res.final_loss,
            "train_auroc_gt1": res.train_auroc_gt1,
            "train_auroc_eq4": res.train_auroc_eq4,
            "train_brier_gt1": res.train_brier_gt1,
            "train_brier_eq4": res.train_brier_eq4,
            "n_train_tokens": len(train_ds),
            "n_cal_tokens": len(cal_ds),
            "n_cal_sequences": crc.n_cal_sequences,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        label_cfg=lbl_cfg,
    )
    size_kb = out_path.stat().st_size / 1024.0
    print(
        json.dumps(
            {
                "checkpoint": str(out_path),
                "size_kb": round(size_kb, 2),
                "params": res.probe.num_parameters(),
                "tau_1": crc.tau_1,
                "tau_2": crc.tau_2,
                "crc_upper_bound": round(crc.crc_upper_bound, 5),
                "certified": crc.certified,
                "train_auroc_eq4": round(res.train_auroc_eq4, 4),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
