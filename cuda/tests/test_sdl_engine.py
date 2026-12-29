#!/usr/bin/env python3
"""L0-L4 Numerical, State-Continuity & Scheduler Parity Test Suite for SDL Engine.

Covers:
  - L0: Order-3 GDP Anchor-Read-Only WY vs sequential FP64 reference on prime lengths
        `T=73` and `T=131` with nonzero 3-tap `conv_state` halo & extreme decay
        (`< 1e-13` FP64, `< 1e-5` FP32, exact `0.0` conv boundary continuity at `72, 73..75`).
  - L1: TreeWY prefix-commit rollback exactness across ALL offsets `j in {-1, 0, 1, 3, 7, 11, 15}`
        including adversarial `beta -> 0.99, alpha -> 0.20` where Sherman-Morrison explodes
        (`< 1e-14` FP64, `< 1e-5` FP32, exact `0.0` conv_state continuity).
  - L2: Full 52-layer miniature Dory 2.0 (`14-24-14`, 56 GDP slots, 15 Attn KV slots)
        `K=1 (M=19) -> Exact 4-Pass Core + Parallel Coda Backfill (No LM Head) -> K=4`
        asserting `< 1e-5` FP32 / `< 1e-3` BF16 parity across ALL 56 GDP states, 56 3-tap
        conv states, 15 KV caches, and 32/32 post-escalation greedy token equality.
  - L3: Adversarial multi-cycle switching (`16 K=1 -> 16 K=4 -> 16 K=1 -> K=4`) proving
        100% orthogonal needle retention inside the `K=1` gap (vs naive unbackfilled skip),
        exact behavior across all 3 `deesc_mode` variants (`mode_b`, `dual_track_k1`,
        `mode_c_k2`), 3-tap `conv1d` flush grace window, Mode B 1-token fallback guard,
        and periodic Deep-KV maintenance flush.
  - L4: `StructuralFSM`, `Rank32DualTapTriggerProbe` (`~205K` params FP32, `< 0.2 ms` B=1),
        `AsymmetricHysteresisController`, `FourGateSBOKVerifier`, `JuDiStrictMaskSVB`
        live rollback, and `ThreeLaneCDBScheduler` escalation-storm `B_bf_cap` enforcement
        + 100% token emission parity across mixed `K=1 / K=2 / K=4 / BACKFILLING` streams.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

CUDA_DIR = Path(__file__).resolve().parents[1]
if str(CUDA_DIR / "python") not in sys.path:
    sys.path.insert(0, str(CUDA_DIR / "python"))

import dory2_torch as d2t
import dory2_triton_gdp as tgdp
from sdl_engine import (
    AnchorReadOnlyWYCommit,
    AsymmetricHysteresisController,
    DORY2_52L_LAYER_TYPES,
    FourGateSBOKVerifier,
    H13RingBuffer,
    HARDWARE_BF_CAPS,
    JuDiStrictMaskSVB,
    Rank32DualTapTriggerProbe,
    SDLEngine,
    SDLStatePoolSpec,
    StructuralFSM,
    ThreeLaneCDBScheduler,
    build_mini_dory2_52l_config,
    ieee_fp32_guard,
)


def _devices() -> list[str]:
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


def _make_gdp_case(
    *,
    b: int = 1,
    t: int = 73,
    hv: int = 8,
    v_dim: int = 16,
    hk: int = 2,
    k_dim: int = 16,
    m_hh: int = 3,
    conv_k: int = 4,
    extreme_decay: bool = True,
    adversarial_sm: bool = False,
    device: str = "cpu",
    seed: int = 1234,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    val_total = hv * v_dim
    key_total = hk * k_dim
    conv_dim = m_hh * val_total + (m_hh + 1) * key_total
    c_len = conv_k - 1

    mixed = torch.randn((b, t, conv_dim), generator=g, dtype=torch.float64) * 0.5
    conv_weight = torch.randn((conv_dim, 1, conv_k), generator=g, dtype=torch.float64) * 0.35
    conv_halo = torch.randn((b, conv_dim, c_len), generator=g, dtype=torch.float64) * 0.6
    S_anchor = torch.randn((b, hv, v_dim, k_dim), generator=g, dtype=torch.float64) * 0.4

    if adversarial_sm:
        # Adversarial regime: beta -> 0.99 (sigmoid(4.6) ~= 0.99005), alpha -> 0.20 (log_g ~= -1.6094)
        # Over 16 tokens: alpha^(-16) ~= 1.5e11, (1 - beta)^(-48) ~= 1e96 -> Sherman-Morrison explodes!
        b_raw = torch.full((b, t, m_hh * hv), 4.6, dtype=torch.float64) + 0.05 * torch.randn(
            (b, t, m_hh * hv), generator=g, dtype=torch.float64
        )
        A_log = torch.zeros((hv,), dtype=torch.float64)  # -exp(0) = -1.0
        # softplus(ax) ~= 1.6094 -> ax = log(exp(1.6094) - 1) ~= 1.3863
        a_raw = torch.full((b, t, hv), 1.3863, dtype=torch.float64) + 0.02 * torch.randn(
            (b, t, hv), generator=g, dtype=torch.float64
        )
        dt_bias = torch.zeros((hv,), dtype=torch.float64)
    elif extreme_decay:
        b_raw = torch.randn((b, t, m_hh * hv), generator=g, dtype=torch.float64) * 2.5
        A_log = torch.linspace(-2.0, 3.8, hv, dtype=torch.float64)
        a_raw = torch.randn((b, t, hv), generator=g, dtype=torch.float64) * 3.5 + 1.5
        dt_bias = torch.randn((hv,), generator=g, dtype=torch.float64) * 0.5
    else:
        b_raw = torch.randn((b, t, m_hh * hv), generator=g, dtype=torch.float64) * 0.8
        A_log = torch.full((hv,), -1.5, dtype=torch.float64)
        a_raw = torch.randn((b, t, hv), generator=g, dtype=torch.float64) * 0.5
        dt_bias = torch.zeros((hv,), dtype=torch.float64)

    return {
        "mixed": mixed.to(device),
        "conv_weight": conv_weight.to(device),
        "conv_halo": conv_halo.to(device),
        "b_raw": b_raw.to(device),
        "a_raw": a_raw.to(device),
        "A_log": A_log.to(device),
        "dt_bias": dt_bias.to(device),
        "S_anchor": S_anchor.to(device),
        "hv": hv,
        "v_dim": v_dim,
        "hk": hk,
        "k_dim": k_dim,
        "m_hh": m_hh,
        "conv_k": conv_k,
    }


def _conv1d_silu_fp64_ref(
    mixed: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_halo: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    c_len = conv_weight.shape[-1] - 1
    mixed_ct = mixed.to(torch.float64).transpose(1, 2).contiguous()
    conv_in = torch.cat([conv_halo.to(torch.float64), mixed_ct], dim=-1)
    y = F.conv1d(conv_in, conv_weight.to(torch.float64), bias=None, groups=conv_weight.shape[0])
    return F.silu(y).transpose(1, 2).contiguous(), conv_in[:, :, -c_len:].contiguous()


def _build_mini_52l_model(
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 2026,
    use_triton_gdp: bool = False,
) -> d2t.Dory2ForCausalLM:
    """Construct a full 52-layer (14-24-14) miniature Dory 2.0 with well-conditioned init."""
    torch.manual_seed(seed)
    cfg = build_mini_dory2_52l_config(
        vocab_size=96,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        linear_num_value_heads=4,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        loop_conditioning_hidden_size=16,
        loop_adapter_rank=8,
        dtype="bfloat16" if dtype == torch.bfloat16 else "float32",
    )
    model = d2t.Dory2ForCausalLM(cfg, use_triton_gdp=use_triton_gdp)
    # Realistic transformer residual scaling across 52 physical / 124 effective layers
    res_scale = 0.04 / math.sqrt(2.0 * 52.0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim >= 2:
                if any(k in name for k in ("out_proj", "o_proj", "down_proj", "up_proj")):
                    nn.init.normal_(p, mean=0.0, std=res_scale)
                else:
                    nn.init.normal_(p, mean=0.0, std=0.04)
            elif "norm" in name:
                p.fill_(1.0)
            elif "A_log" in name:
                p.fill_(-1.2)
            elif "dt_bias" in name:
                p.fill_(-0.5)
            elif "base_alpha_raw" in name:
                p.fill_(0.0)
            else:
                p.zero_()
    model.to(device=device, dtype=dtype)
    model.eval()
    return model


# =============================================================================
# L0: Kernel Exactness (Prime Lengths T=73, T=131 + Nonzero Halo + Extreme Decay)
# =============================================================================

@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("seq_len", [73, 131])
def test_l0_order3_gdp_anchor_readonly_wy_prime_lengths_extreme_decay(device: str, seq_len: int) -> None:
    case = _make_gdp_case(t=seq_len, extreme_decay=True, device=device, seed=100 + seq_len)

    # Ground-truth sequential FP64 reference
    conv_out_ref, conv_state_ref = _conv1d_silu_fp64_ref(
        case["mixed"], case["conv_weight"], case["conv_halo"]
    )
    o_ref64, S_ref64 = tgdp.gdp_reference_fp64(
        conv_out_ref,
        case["b_raw"],
        case["a_raw"],
        case["A_log"],
        case["dt_bias"],
        case["S_anchor"],
        hv=case["hv"],
        v_dim=case["v_dim"],
        hk=case["hk"],
        k_dim=case["k_dim"],
        m_hh=case["m_hh"],
    )

    # 1. FP64 Anchor-Read-Only WY exactness (< 1e-13)
    S_anchor_orig64 = case["S_anchor"].clone()
    wy64 = AnchorReadOnlyWYCommit(m_wy=16, m_hh=3, precision="fp64", use_triton=False)
    o_wy64, buf64 = wy64.verify_chunk(
        mixed=case["mixed"],
        conv_weight=case["conv_weight"],
        conv_halo=case["conv_halo"],
        b_raw=case["b_raw"],
        a_raw=case["a_raw"],
        A_log=case["A_log"],
        dt_bias=case["dt_bias"],
        S_anchor=case["S_anchor"],
        hv=case["hv"],
        v_dim=case["v_dim"],
        hk=case["hk"],
        k_dim=case["k_dim"],
    )
    S_wy64, conv_wy64 = wy64.commit_prefix(buf64, seq_len - 1)
    assert torch.isfinite(o_wy64).all() and torch.isfinite(S_wy64).all()
    assert torch.equal(case["S_anchor"], S_anchor_orig64), "S_anchor must remain strictly READ-ONLY"

    err_o64 = (o_wy64 - o_ref64).abs().max().item()
    err_s64 = (S_wy64 - S_ref64).abs().max().item()
    err_c64 = (conv_wy64 - conv_state_ref).abs().max().item()
    assert err_o64 < 1e-13, f"L0 FP64 output err {err_o64:.3e} >= 1e-13 (T={seq_len}, {device})"
    assert err_s64 < 1e-13, f"L0 FP64 state err {err_s64:.3e} >= 1e-13 (T={seq_len}, {device})"
    assert err_c64 == 0.0, f"L0 FP64 conv_state err {err_c64:.3e} != 0.0"

    # 2. Strict IEEE FP32 Anchor-Read-Only WY exactness (< 1e-5) — exercises Triton on CUDA!
    S_anchor32 = case["S_anchor"].float()
    S_anchor32_orig = S_anchor32.clone()
    wy32 = AnchorReadOnlyWYCommit(m_wy=16, m_hh=3, precision="fp32", use_triton=(device == "cuda"))
    o_wy32, buf32 = wy32.verify_chunk(
        mixed=case["mixed"].float(),
        conv_weight=case["conv_weight"].float(),
        conv_halo=case["conv_halo"].float(),
        b_raw=case["b_raw"].float(),
        a_raw=case["a_raw"].float(),
        A_log=case["A_log"].float(),
        dt_bias=case["dt_bias"].float(),
        S_anchor=S_anchor32,
        hv=case["hv"],
        v_dim=case["v_dim"],
        hk=case["hk"],
        k_dim=case["k_dim"],
    )
    S_wy32, conv_wy32 = wy32.commit_prefix(buf32, seq_len - 1)
    assert torch.isfinite(o_wy32).all() and torch.isfinite(S_wy32).all()
    assert torch.equal(S_anchor32, S_anchor32_orig), "S_anchor FP32 must remain strictly READ-ONLY"

    err_o32 = (o_wy32.double() - o_ref64).abs().max().item()
    err_s32 = (S_wy32.double() - S_ref64).abs().max().item()
    err_c32 = (conv_wy32.float() - conv_state_ref.float()).abs().max().item()
    assert err_o32 < 1e-5, f"L0 FP32 output err {err_o32:.3e} >= 1e-5 (T={seq_len}, {device})"
    assert err_s32 < 1e-5, f"L0 FP32 state err {err_s32:.3e} >= 1e-5 (T={seq_len}, {device})"
    assert err_c32 == 0.0, f"L0 FP32 conv_state err {err_c32:.3e} != 0.0"


@pytest.mark.parametrize("device", _devices())
def test_l0_exact_zero_conv_boundary_continuity_at_72_to_75(device: str) -> None:
    """Exact 0.0 conv1d boundary continuity across prime split at indices 72, 73..75."""
    case = _make_gdp_case(t=76, extreme_decay=False, device=device, seed=7275)
    wy = AnchorReadOnlyWYCommit(m_wy=16, m_hh=3, precision="fp32", use_triton=False)

    # Full 76-token single-shot conv
    full_conv, full_conv_in = wy.apply_causal_conv1d_silu(
        case["mixed"].float(), case["conv_weight"].float(), conv_halo=case["conv_halo"].float()
    )

    # Split at prime boundary: first 73 tokens [0..72], commit conv_state at index 72, then [73..75]
    _, buf_a = wy.verify_chunk(
        mixed=case["mixed"][:, :73, :].float(),
        conv_weight=case["conv_weight"].float(),
        conv_halo=case["conv_halo"].float(),
        b_raw=case["b_raw"][:, :73, :].float(),
        a_raw=case["a_raw"][:, :73, :].float(),
        A_log=case["A_log"].float(),
        dt_bias=case["dt_bias"].float(),
        S_anchor=case["S_anchor"].float(),
        hv=case["hv"],
        v_dim=case["v_dim"],
        hk=case["hk"],
        k_dim=case["k_dim"],
    )
    _, conv_state_72 = wy.commit_prefix(buf_a, 72)
    assert conv_state_72 is not None

    part_a_conv, _ = wy.apply_causal_conv1d_silu(
        case["mixed"][:, :73, :].float(), case["conv_weight"].float(), conv_halo=case["conv_halo"].float()
    )
    part_b_conv, part_b_in = wy.apply_causal_conv1d_silu(
        case["mixed"][:, 73:76, :].float(), case["conv_weight"].float(), conv_halo=conv_state_72
    )

    # Exact 0.0 difference at boundary index 72 and post-boundary indices 73, 74, 75!
    assert (part_a_conv[:, 72, :] - full_conv[:, 72, :]).abs().max().item() == 0.0
    assert (part_b_conv - full_conv[:, 73:76, :]).abs().max().item() == 0.0
    assert (part_b_in[:, :, -3:] - full_conv_in[:, :, -3:]).abs().max().item() == 0.0


# =============================================================================
# L1: TreeWY Prefix-Commit Rollback Exactness (incl. Adversarial beta->0.99, alpha->0.20)
# =============================================================================

@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("adversarial_sm", [False, True])
def test_l1_treewy_prefix_commit_all_offsets_and_adversarial_regime(
    device: str, adversarial_sm: bool
) -> None:
    t_win = 16
    offsets = [-1, 0, 1, 3, 7, 11, 15]
    case = _make_gdp_case(
        t=t_win,
        extreme_decay=not adversarial_sm,
        adversarial_sm=adversarial_sm,
        device=device,
        seed=901 if adversarial_sm else 902,
    )

    conv_out_ref, _ = _conv1d_silu_fp64_ref(case["mixed"], case["conv_weight"], case["conv_halo"])
    full_conv_in64 = torch.cat([case["conv_halo"], case["mixed"].transpose(1, 2)], dim=-1)

    if adversarial_sm:
        # Prove naive backward Sherman-Morrison explodes in this adversarial regime!
        beta_mean = torch.sigmoid(case["b_raw"]).mean().item()
        ax = case["a_raw"] + case["dt_bias"]
        sp = torch.log1p(torch.exp(ax))
        alpha_mean = torch.exp(-torch.exp(case["A_log"]) * sp).mean().item()
        assert beta_mean > 0.985 and alpha_mean < 0.22
        # Inverse amplification factor over 16 tokens (48 Householder reflections):
        sm_blowup = ((1.0 / max(1.0 - beta_mean, 1e-9)) ** 48) * ((1.0 / alpha_mean) ** 16)
        assert sm_blowup > 1e50 or math.isinf(sm_blowup)

    # Single forward Anchor-Read-Only WY pass (FP64 & FP32)
    wy64 = AnchorReadOnlyWYCommit(m_wy=16, m_hh=3, precision="fp64", use_triton=False)
    S_anchor64_copy = case["S_anchor"].clone()
    _, buf64 = wy64.verify_chunk(
        mixed=case["mixed"],
        conv_weight=case["conv_weight"],
        conv_halo=case["conv_halo"],
        b_raw=case["b_raw"],
        a_raw=case["a_raw"],
        A_log=case["A_log"],
        dt_bias=case["dt_bias"],
        S_anchor=case["S_anchor"],
        hv=case["hv"],
        v_dim=case["v_dim"],
        hk=case["hk"],
        k_dim=case["k_dim"],
    )

    wy32 = AnchorReadOnlyWYCommit(m_wy=16, m_hh=3, precision="fp32", use_triton=(device == "cuda"))
    S_anchor32 = case["S_anchor"].float()
    S_anchor32_copy = S_anchor32.clone()
    _, buf32 = wy32.verify_chunk(
        mixed=case["mixed"].float(),
        conv_weight=case["conv_weight"].float(),
        conv_halo=case["conv_halo"].float(),
        b_raw=case["b_raw"].float(),
        a_raw=case["a_raw"].float(),
        A_log=case["A_log"].float(),
        dt_bias=case["dt_bias"].float(),
        S_anchor=S_anchor32,
        hv=case["hv"],
        v_dim=case["v_dim"],
        hk=case["hk"],
        k_dim=case["k_dim"],
    )

    for j in offsets:
        if j == -1:
            S_seq = case["S_anchor"]
            conv_seq = case["conv_halo"]
        else:
            _, S_seq = tgdp.gdp_reference_fp64(
                conv_out_ref[:, : j + 1, :],
                case["b_raw"][:, : j + 1, :],
                case["a_raw"][:, : j + 1, :],
                case["A_log"],
                case["dt_bias"],
                case["S_anchor"],
                hv=case["hv"],
                v_dim=case["v_dim"],
                hk=case["hk"],
                k_dim=case["k_dim"],
                m_hh=case["m_hh"],
            )
            conv_seq = full_conv_in64[:, :, j + 1 : j + 4]

        S_c64, conv_c64 = wy64.commit_prefix(buf64, j)
        S_c32, conv_c32 = wy32.commit_prefix(buf32, j)

        err64 = (S_c64 - S_seq).abs().max().item()
        err32 = (S_c32.double() - S_seq).abs().max().item()
        assert torch.isfinite(S_c64).all() and torch.isfinite(S_c32).all()
        assert err64 < 1e-14, f"L1 FP64 prefix j={j} err {err64:.3e} >= 1e-14 (adv={adversarial_sm})"
        assert err32 < 1e-5, f"L1 FP32 prefix j={j} err {err32:.3e} >= 1e-5 (adv={adversarial_sm})"
        assert (conv_c64 - conv_seq).abs().max().item() == 0.0
        assert (conv_c32.float() - conv_seq.float()).abs().max().item() == 0.0

    # S_anchor must NEVER have been mutated by any commit_prefix call
    assert torch.equal(case["S_anchor"], S_anchor64_copy)
    assert torch.equal(S_anchor32, S_anchor32_copy)


# =============================================================================
# L2: Full 52-Layer Model Exact K=1 -> Backfill -> K=4 State & Logit Parity
# =============================================================================

@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_l2_full_52l_k1_to_backfill_to_k4_exact_state_and_logit_parity(
    device: str, dtype: torch.dtype
) -> None:
    if dtype == torch.bfloat16 and device == "cuda" and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA device does not natively support BF16")

    # Verify exact Dory 2.0 4B pool geometry accounting
    spec = SDLStatePoolSpec()
    assert spec.per_loop_gdp_slots == 56
    assert spec.shadow_pass1_gdp_slots == 11
    assert spec.coda_anchor_gdp_slots == 6
    assert spec.dual_track_k1_gdp_slots == 17
    assert spec.per_loop_attn_slots == 15
    ring_4b = H13RingBuffer(3072, capacity=256, dtype=torch.bfloat16, device="cpu")
    assert ring_4b.bytes_per_token() == 6144  # 6.00 KiB/tok

    model = _build_mini_52l_model(device=device, dtype=dtype, seed=2026, use_triton_gdp=(device == "cuda" and dtype == torch.float32))
    engine = SDLEngine(model, m_wy=16, ring_capacity=256, use_triton_wy=(device == "cuda" and dtype == torch.float32))

    # 19-token prime-length prefix streamed at K=1, then escalated to K=4
    m_prefix = 19
    g = torch.Generator(device="cpu").manual_seed(42)
    prompt_tokens = torch.randint(3, 90, (m_prefix,), generator=g).tolist()

    # Path A: Continuous native K=4 from token 0
    native_cache = model.new_cache()
    with torch.no_grad(), ieee_fp32_guard():
        for tid in prompt_tokens:
            inp = torch.tensor([[tid]], dtype=torch.long, device=device)
            native_logits = model(inp, n_loops=4, kv_mode="per_loop", cache=native_cache)[:, -1, :]

    # Path B: Stream 19 tokens at K=1 buffering h_13 -> 4-Pass Core + Parallel Coda Backfill -> K=4
    req = engine.create_request("l2_req", initial_k=1, deesc_mode="mode_b")
    for tid in prompt_tokens:
        engine.step_token(req, tid, enable_mode_b_fallback=False, enable_maintenance_flush=False)
    assert len(req.h13_ring) == m_prefix
    assert req.prelude_recompute_count == 0

    bf_info = engine.backfill_upward(req, target_k=4, run_lm_head=False)
    assert bf_info["backfilled_tokens"] == m_prefix
    assert bf_info["logits"] is None  # Strictly NO lm_head during backfill
    assert bf_info["prelude_recomputed"] is False
    assert req.prelude_recompute_count == 0
    assert req.active_k == 4

    tol = 1e-5 if dtype == torch.float32 else 1e-3

    # Assert ALL 56 GDP states & ALL 56 3-tap conv_states match continuous native K=4!
    assert len(native_cache["gdp"]) == 56
    assert len(req.active_cache["gdp"]) == 56
    max_ssm_err = 0.0
    max_conv_err = 0.0
    for key, ref_slot in native_cache["gdp"].items():
        got_slot = req.active_cache["gdp"][key]
        e_ssm = (got_slot["ssm"].float() - ref_slot["ssm"].float()).abs().max().item()
        e_conv = (got_slot["conv"].float() - ref_slot["conv"].float()).abs().max().item()
        max_ssm_err = max(max_ssm_err, e_ssm)
        max_conv_err = max(max_conv_err, e_conv)
        assert e_ssm < tol, f"L2 GDP ssm mismatch at {key}: {e_ssm:.3e} >= {tol} ({dtype}, {device})"
        if dtype == torch.float32:
            assert e_conv < tol, f"L2 GDP conv mismatch at {key}: {e_conv:.3e} >= {tol} ({dtype}, {device})"
        else:
            # BF16 conv_state has 7-bit mantissa (eps = 2^-7 = 7.8125e-3; 1 ULP at 0.5 is 3.906e-3).
            assert torch.allclose(got_slot["conv"].float(), ref_slot["conv"].float(), atol=2e-3, rtol=1.6e-2), (
                f"L2 BF16 GDP conv mismatch at {key}: {e_conv:.3e} ({device})"
            )

    # Assert ALL 15 Attention KV caches match continuous native K=4!
    assert len(native_cache["attn"]) == 15
    assert len(req.active_cache["attn"]) == 15
    max_kv_err = 0.0
    for key, ref_kv in native_cache["attn"].items():
        got_kv = req.active_cache["attn"][key]
        ek = (got_kv["k"].float() - ref_kv["k"].float()).abs().max().item()
        ev = (got_kv["v"].float() - ref_kv["v"].float()).abs().max().item()
        max_kv_err = max(max_kv_err, ek, ev)
        if dtype == torch.float32:
            assert ek < tol and ev < tol, f"L2 Attn KV mismatch at {key}: k={ek:.3e}, v={ev:.3e}"
        else:
            assert torch.allclose(got_kv["k"].float(), ref_kv["k"].float(), atol=2e-3, rtol=1.6e-2)
            assert torch.allclose(got_kv["v"].float(), ref_kv["v"].float(), atol=2e-3, rtol=1.6e-2)

    # Assert next-token logits & 32/32 greedy token equality post-escalation!
    next_tok = int(torch.argmax(native_logits, dim=-1).item())
    sdl_gen: list[int] = []
    nat_gen: list[int] = []
    max_logit_err = 0.0
    cur_sdl = next_tok
    cur_nat = next_tok
    with torch.no_grad(), ieee_fp32_guard():
        for step in range(32):
            sdl_logits, _ = engine.step_token(req, cur_sdl, enable_mode_b_fallback=False, enable_maintenance_flush=False)
            nat_logits = model(
                torch.tensor([[cur_nat]], dtype=torch.long, device=device),
                n_loops=4,
                kv_mode="per_loop",
                cache=native_cache,
            )[:, -1, :]
            l_err = (sdl_logits.float() - nat_logits.float()).abs().max().item()
            max_logit_err = max(max_logit_err, l_err)
            if dtype == torch.float32 or device == "cuda":
                assert l_err < tol, f"L2 logit err at post-step {step}: {l_err:.3e} >= {tol} ({dtype}, {device})"
            else:
                # BF16 logits on CPU (oneDNN GEMM vs GEMV) can differ by 1 BF16 ULP (2^-9 = 1.953e-3)
                assert torch.allclose(sdl_logits.float(), nat_logits.float(), atol=2e-3, rtol=1.6e-2), (
                    f"L2 BF16 CPU logit err at post-step {step}: {l_err:.3e}"
                )
            cur_sdl = int(torch.argmax(sdl_logits, dim=-1).item())
            cur_nat = int(torch.argmax(nat_logits, dim=-1).item())
            sdl_gen.append(cur_sdl)
            nat_gen.append(cur_nat)

    assert sdl_gen == nat_gen, f"L2 greedy token divergence: {sdl_gen} != {nat_gen}"


@pytest.mark.parametrize("device", _devices())
def test_l2_chained_1_to_2_to_4_upward_backfill_parity(device: str) -> None:
    """Verify 2-pass `1 -> 2` backfill matches continuous `K=2`, and chained `1 -> 2 -> 4` matches `K=4`."""
    model = _build_mini_52l_model(device=device, dtype=torch.float32, seed=2027, use_triton_gdp=False)
    engine = SDLEngine(model, m_wy=16, ring_capacity=256, use_triton_wy=False)

    tokens_a = [5, 12, 19, 27, 33, 41, 52, 61]
    tokens_b = [7, 14, 21, 29, 38, 46, 55, 64]

    # Native K=2 over tokens_a
    nat_k2 = model.new_cache()
    with torch.no_grad(), ieee_fp32_guard():
        for tid in tokens_a:
            model(torch.tensor([[tid]], device=device), n_loops=2, kv_mode="per_loop", cache=nat_k2)

    # Native K=4 over tokens_a + tokens_b
    nat_k4 = model.new_cache()
    with torch.no_grad(), ieee_fp32_guard():
        for tid in tokens_a + tokens_b:
            model(torch.tensor([[tid]], device=device), n_loops=4, kv_mode="per_loop", cache=nat_k4)

    # SDL: K=1 (8 tok) -> backfill 1->2 -> K=2 (8 tok) -> backfill 2->4
    req = engine.create_request("l2_chain", initial_k=1)
    for tid in tokens_a:
        engine.step_token(req, tid, enable_mode_b_fallback=False, enable_maintenance_flush=False)
    engine.backfill_upward(req, target_k=2, run_lm_head=False)
    assert req.active_k == 2
    for key, ref_slot in nat_k2["gdp"].items():
        assert (req.active_cache["gdp"][key]["ssm"] - ref_slot["ssm"]).abs().max().item() < 1e-5

    for tid in tokens_b:
        engine.step_token(req, tid, enable_mode_b_fallback=False, enable_maintenance_flush=False)
    engine.backfill_upward(req, target_k=4, run_lm_head=False)
    assert req.active_k == 4
    for key, ref_slot in nat_k4["gdp"].items():
        assert (req.active_cache["gdp"][key]["ssm"] - ref_slot["ssm"]).abs().max().item() < 1e-5
    for key, ref_kv in nat_k4["attn"].items():
        assert (req.active_cache["attn"][key]["k"] - ref_kv["k"]).abs().max().item() < 1e-5
        assert (req.active_cache["attn"][key]["v"] - ref_kv["v"]).abs().max().item() < 1e-5


# =============================================================================
# L3: Adversarial Multi-Cycle Switching & Orthogonal Needle Continuity
# =============================================================================

@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("deesc_mode", ["mode_b", "dual_track_k1", "mode_c_k2"])
def test_l3_multicycle_switching_and_orthogonal_needle_continuity(
    device: str, deesc_mode: str
) -> None:
    """Forced periodic switching: 16 K=1 -> 16 K=4 -> 16 de-escalated (needle!) -> K=4.

    Proves 100% retention of an orthogonal needle written EXCLUSIVELY inside the second
    low-depth gap (vs naive unbackfilled skipping losing the needle completely).
    """
    model = _build_mini_52l_model(device=device, dtype=torch.float32, seed=3003, use_triton_gdp=False)
    engine = SDLEngine(model, m_wy=16, ring_capacity=256, use_triton_wy=False)

    # Create a strong orthogonal needle token (token ID 91) whose embedding sits in a distinct
    # high-signal orthogonal direction so writing it inside pos 32..47 leaves an unmistakable
    # signature in Core t=1..3 GDP states.
    needle_token_id = 91
    with torch.no_grad():
        model.embed_tokens.weight[needle_token_id].zero_()
        model.embed_tokens.weight[needle_token_id, -4:] = 4.0

    g = torch.Generator(device="cpu").manual_seed(303)
    seg1_k1 = torch.randint(3, 50, (16,), generator=g).tolist()
    seg2_k4 = torch.randint(3, 50, (16,), generator=g).tolist()
    # Orthogonal needle appears EXCLUSIVELY inside seg3 (pos 32..47) during low-depth span!
    seg3_gap = torch.randint(3, 50, (16,), generator=g).tolist()
    seg3_gap[6] = needle_token_id
    seg3_gap[7] = needle_token_id
    seg4_probe = torch.randint(3, 50, (8,), generator=g).tolist()

    # 1. Native continuous K=4 ground truth across all 48 + 8 tokens
    native_k4 = model.new_cache()
    with torch.no_grad(), ieee_fp32_guard():
        for tid in seg1_k1 + seg2_k4 + seg3_gap:
            model(torch.tensor([[tid]], device=device), n_loops=4, kv_mode="per_loop", cache=native_k4)

    # 2. Naive unbackfilled skipper baseline (skips updating Core t=1..3 during seg3_gap)
    naive_k4 = model.new_cache()
    with torch.no_grad(), ieee_fp32_guard():
        for tid in seg1_k1 + seg2_k4:
            model(torch.tensor([[tid]], device=device), n_loops=4, kv_mode="per_loop", cache=naive_k4)
        # During seg3_gap, naive skipper runs K=1 without backfilling t=1..3
        for tid in seg3_gap:
            model(torch.tensor([[tid]], device=device), n_loops=1, kv_mode="per_loop", cache=naive_k4)

    # 3. SDL engine with pluggable deesc_mode
    req = engine.create_request(f"l3_{deesc_mode}", initial_k=1, deesc_mode=deesc_mode)
    # Segment 1: 16 tok K=1 -> escalate K=4
    for tid in seg1_k1:
        engine.step_token(req, tid, enable_mode_b_fallback=False, enable_maintenance_flush=False)
    engine.backfill_upward(req, target_k=4, run_lm_head=False)
    assert req.active_k == 4

    # Segment 2: 16 tok K=4 -> de-escalate via chosen mode
    for tid in seg2_k4:
        engine.step_token(req, tid, enable_mode_b_fallback=False, enable_maintenance_flush=False)

    # Capture Coda 3-tap conv_state before de-escalation to verify it is NEVER zero-reset in mode_b
    coda_conv_before = {
        i: req.active_cache["gdp"][(i, 0)]["conv"].clone() for i in engine.coda_gdp_indices
    }

    if deesc_mode == "mode_b":
        # Verify mandatory 3-token conv1d flush grace window after </think>
        r_g0 = engine.deescalate(req, after_think_close=True, force_immediate=False)
        assert r_g0["deescalated"] is False and r_g0["reason"] == "conv1d_grace_window"
        assert req.grace_tokens_remaining == 3 and req.active_k == 4
        # Force immediate for exact alignment at pos 32 in the multi-cycle comparison
        req.grace_tokens_remaining = 0
        req.pending_deesc_request = False
        r_d = engine.deescalate(req, after_think_close=False, force_immediate=True)
        assert r_d["deescalated"] is True and req.active_k == 1 and req.mode_b_active
        # Coda conv_state must NOT be zero-reset!
        for i in engine.coda_gdp_indices:
            assert torch.equal(req.active_cache["gdp"][(i, 0)]["conv"], coda_conv_before[i])
            assert req.active_cache["gdp"][(i, 0)]["conv"].abs().sum().item() > 0.0
    elif deesc_mode == "dual_track_k1":
        r_d = engine.deescalate(req, force_immediate=True)
        assert r_d["deescalated"] is True and r_d["resynced_tokens"] == 16 and req.active_k == 1
        # Verify 1-pass K=1 WY sync matches standalone continuous K=1 at pos=32 to < 1e-5!
        nat_k1 = model.new_cache()
        with torch.no_grad(), ieee_fp32_guard():
            for tid in seg1_k1 + seg2_k4:
                model(torch.tensor([[tid]], device=device), n_loops=1, kv_mode="per_loop", cache=nat_k1)
        for i in engine.core_gdp_indices + engine.coda_gdp_indices:
            e_k1 = (req.active_cache["gdp"][(i, 0)]["ssm"] - nat_k1["gdp"][(i, 0)]["ssm"]).abs().max().item()
            assert e_k1 < 1e-5, f"dual_track_k1 sync err at layer {i}: {e_k1:.3e}"
    else:
        r_d = engine.deescalate(req, force_immediate=True)
        assert r_d["deescalated"] is True and req.active_k == 2

    # Segment 3: 16 tok in de-escalated mode (containing the orthogonal needle!) -> re-escalate K=4
    for tid in seg3_gap:
        engine.step_token(req, tid, enable_mode_b_fallback=False, enable_maintenance_flush=False)
    engine.backfill_upward(req, target_k=4, run_lm_head=False)
    assert req.active_k == 4

    # Measure needle retention in deep Core loops t=1..3: SDL vs Naive Skipper!
    sdl_deep_err = max(
        (req.active_cache["gdp"][(i, t)]["ssm"] - native_k4["gdp"][(i, t)]["ssm"]).abs().max().item()
        for i in engine.core_gdp_indices
        for t in (1, 2, 3)
    )
    naive_deep_err = max(
        (naive_k4["gdp"][(i, t)]["ssm"] - native_k4["gdp"][(i, t)]["ssm"]).abs().max().item()
        for i in engine.core_gdp_indices
        for t in (1, 2, 3)
    )
    assert sdl_deep_err < 1e-5, f"L3 ({deesc_mode}) deep Core state err {sdl_deep_err:.3e} >= 1e-5"
    assert naive_deep_err > 1e-2, f"Expected naive skipper to lose needle, got err={naive_deep_err:.3e}"

    # Verify ALL 56 GDP states, 15 KV caches, and post-re-escalation logits match native K=4!
    for key, ref_slot in native_k4["gdp"].items():
        assert (req.active_cache["gdp"][key]["ssm"] - ref_slot["ssm"]).abs().max().item() < 1e-5
        assert (req.active_cache["gdp"][key]["conv"] - ref_slot["conv"]).abs().max().item() < 1e-5
    for key, ref_kv in native_k4["attn"].items():
        assert (req.active_cache["attn"][key]["k"] - ref_kv["k"]).abs().max().item() < 1e-5
        assert (req.active_cache["attn"][key]["v"] - ref_kv["v"]).abs().max().item() < 1e-5

    with torch.no_grad(), ieee_fp32_guard():
        for tid in seg4_probe:
            sdl_l, _ = engine.step_token(req, tid, enable_mode_b_fallback=False, enable_maintenance_flush=False)
            nat_l = model(torch.tensor([[tid]], device=device), n_loops=4, kv_mode="per_loop", cache=native_k4)[:, -1, :]
            assert (sdl_l - nat_l).abs().max().item() < 1e-5


@pytest.mark.parametrize("device", _devices())
def test_l3_mode_b_grace_window_fallback_guard_and_maintenance_flush(device: str) -> None:
    """Verify Mode B 3-token grace countdown, 1-token entropy fallback guard, and periodic maintenance flush."""
    model = _build_mini_52l_model(device=device, dtype=torch.float32, seed=3099, use_triton_gdp=False)
    engine = SDLEngine(model, m_wy=16, ring_capacity=64, use_triton_wy=False)

    # 1. Mode B 3-token conv1d grace window countdown + 1-token K=4 fallback guard
    req = engine.create_request(
        "l3_grace",
        initial_k=4,
        deesc_mode="mode_b",
        mode_b_anchor_loop=2,  # test a=2 anchor as well as a=4 above!
        mode_b_fallback_entropy=0.01,  # force fallback trigger on first Mode B token
    )
    for tid in [5, 6, 7, 8]:
        engine.step_token(req, tid, enable_mode_b_fallback=True, enable_maintenance_flush=False)

    # Request de-escalation after </think>: must wait strictly 3 flush tokens!
    res = engine.deescalate(req, after_think_close=True, force_immediate=False)
    assert res["deescalated"] is False and req.grace_tokens_remaining == 3
    for step in range(2):
        _, d = engine.step_token(req, 10 + step, enable_mode_b_fallback=False, enable_maintenance_flush=False)
        assert req.active_k == 4 and not d["grace_completed_deesc"]
    # 3rd flush token completes the grace window and transitions cleanly into Mode B (a=2)
    _, d3 = engine.step_token(req, 12, enable_mode_b_fallback=False, enable_maintenance_flush=False)
    assert d3["grace_completed_deesc"] is True
    assert req.active_k == 1 and req.mode_b_active and req.mode_b_kv_alias_loop == 1

    # Next token triggers zero-FLOP entropy/margin 1-token K=4 fallback guard!
    _, d_fb = engine.step_token(req, 13, enable_mode_b_fallback=True, enable_maintenance_flush=False)
    assert d_fb["mode_b_fallback_triggered"] is True
    assert req.mode_b_fallback_count == 1
    assert req.active_k == 4

    # 2. Periodic Deep-KV Maintenance Flush (scaled W_max=24, tail_keep=8) keeps exact K=4 continuity!
    req_fl = engine.create_request("l3_flush", initial_k=1, w_flush_max=24, w_flush_tail_keep=8)
    nat_k4 = model.new_cache()
    seq = list(range(4, 34))  # 30 tokens -> triggers flush at 24 (flushing 16, keeping 8), then 6 more -> 14 buffered
    with torch.no_grad(), ieee_fp32_guard():
        for tid in seq:
            engine.step_token(req_fl, tid, enable_mode_b_fallback=False, enable_maintenance_flush=True)
            model(torch.tensor([[tid]], device=device), n_loops=4, kv_mode="per_loop", cache=nat_k4)

    assert req_fl.maintenance_flush_count == 1
    assert req_fl.k4_anchor_pos == 16
    assert len(req_fl.h13_ring) == 14
    engine.backfill_upward(req_fl, target_k=4, run_lm_head=False)
    for key, ref_slot in nat_k4["gdp"].items():
        assert (req_fl.active_cache["gdp"][key]["ssm"] - ref_slot["ssm"]).abs().max().item() < 1e-5


@pytest.mark.parametrize("device", _devices())
def test_l3_mode_c_k2_deep_anchor_03_to_01_transfer_and_re_escalation_parity(device: str) -> None:
    """Verify winning `(0, 3) -> (0, 1)` Deep-Anchor K=2 transfer, `mode_c_k2_native`,
    Mode B default `anchor_slot=3` (`a=4`) + grace window, and exact `< 1e-5` `2 -> 4` re-escalation parity.
    """
    model = _build_mini_52l_model(device=device, dtype=torch.float32, seed=3104, use_triton_gdp=False)
    engine = SDLEngine(model, m_wy=16, ring_capacity=128, use_triton_wy=False)

    # 1. Verify Mode B defaults: anchor_slot=3 (a=4) + mandatory 3-token conv1d grace by default!
    req_b = engine.create_request("l3_b_default", initial_k=4, deesc_mode="mode_b")
    assert req_b.mode_b_anchor_slot == 3 and req_b.mode_b_anchor_loop == 4
    for tid in [4, 9, 14, 19]:
        engine.step_token(req_b, tid, enable_mode_b_fallback=False, enable_maintenance_flush=False)
    res_b_grace = engine.deescalate(req_b)  # default after_think_close=True, force_immediate=False
    assert res_b_grace["deescalated"] is False and res_b_grace["reason"] == "conv1d_grace_window"
    assert req_b.grace_tokens_remaining == 3 and req_b.active_k == 4

    # 2. Verify Mode C Deep-Anchor K=2: exact (0, 3) -> (0, 1) state transfer + exact 2 -> 4 re-escalation!
    seg_k4 = [5, 11, 17, 23, 29, 35, 41, 47, 53, 59]
    seg_k2 = [6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72]
    probe_tok = 77

    # Continuous native K=4 reference over seg_k4 + seg_k2 + probe_tok
    nat_k4 = model.new_cache()
    with torch.no_grad(), ieee_fp32_guard():
        for tid in seg_k4 + seg_k2:
            model(torch.tensor([[tid]], device=device), n_loops=4, kv_mode="per_loop", cache=nat_k4)
        nat_logits = model(torch.tensor([[probe_tok]], device=device), n_loops=4, kv_mode="per_loop", cache=nat_k4)[:, -1, :]

    for mode_name, expected_src_slots in (("mode_c_k2", (0, 3)), ("mode_c_k2_native", (0, 1))):
        req = engine.create_request(f"l3_{mode_name}", initial_k=4, deesc_mode=mode_name)
        for tid in seg_k4:
            engine.step_token(req, tid, enable_mode_b_fallback=False, enable_maintenance_flush=False)

        # Snapshot pre-de-escalation K=4 Pass 0, Pass 1, Pass 3 Core slots & Coda conv_state
        p0_gdp = {i: (req.active_cache["gdp"][(i, 0)]["ssm"].clone(), req.active_cache["gdp"][(i, 0)]["conv"].clone()) for i in engine.core_gdp_indices}
        p1_gdp = {i: (req.active_cache["gdp"][(i, 1)]["ssm"].clone(), req.active_cache["gdp"][(i, 1)]["conv"].clone()) for i in engine.core_gdp_indices}
        p3_gdp = {i: (req.active_cache["gdp"][(i, 3)]["ssm"].clone(), req.active_cache["gdp"][(i, 3)]["conv"].clone()) for i in engine.core_gdp_indices}
        p0_kv = {i: (req.active_cache["attn"][(i, 0)]["k"].clone(), req.active_cache["attn"][(i, 0)]["v"].clone()) for i in engine.core_attn_indices}
        p1_kv = {i: (req.active_cache["attn"][(i, 1)]["k"].clone(), req.active_cache["attn"][(i, 1)]["v"].clone()) for i in engine.core_attn_indices}
        p3_kv = {i: (req.active_cache["attn"][(i, 3)]["k"].clone(), req.active_cache["attn"][(i, 3)]["v"].clone()) for i in engine.core_attn_indices}
        coda_conv_pre = {i: req.active_cache["gdp"][(i, 0)]["conv"].clone() for i in engine.coda_gdp_indices}

        res_d = engine.deescalate(req, force_immediate=True)
        assert res_d["deescalated"] is True
        assert res_d["mode"] == mode_name
        assert res_d["active_k"] == 2 and req.active_k == 2
        assert res_d["source_slots"] == expected_src_slots
        assert req.mode_c_deep_anchor_active is (mode_name == "mode_c_k2")

        # Verify exact bit-for-bit slot seeding: Pass 0 <- K=4 Pass 0; Pass 1 <- K=4 Pass 3 (or Pass 1 for native)
        target_p1_gdp = p3_gdp if mode_name == "mode_c_k2" else p1_gdp
        target_p1_kv = p3_kv if mode_name == "mode_c_k2" else p1_kv
        for i in engine.core_gdp_indices:
            assert torch.equal(req.active_cache["gdp"][(i, 0)]["ssm"], p0_gdp[i][0])
            assert torch.equal(req.active_cache["gdp"][(i, 0)]["conv"], p0_gdp[i][1])
            assert torch.equal(req.active_cache["gdp"][(i, 1)]["ssm"], target_p1_gdp[i][0])
            assert torch.equal(req.active_cache["gdp"][(i, 1)]["conv"], target_p1_gdp[i][1])
            if mode_name == "mode_c_k2":
                # Confirm Pass 3 actually differs from Pass 1 so the (0,3)->(0,1) copy is non-trivial!
                assert (req.active_cache["gdp"][(i, 1)]["ssm"] - p1_gdp[i][0]).abs().max().item() > 1e-4
            # Original Pass-0 and Pass-1 K=4 anchors must be preserved in shadow slots!
            assert torch.equal(req.slot_shadow_core_gdp[(i, 0)]["ssm"], p0_gdp[i][0])
            assert torch.equal(req.slot_shadow_core_gdp[(i, 1)]["ssm"], p1_gdp[i][0])

        for i in engine.core_attn_indices:
            assert torch.equal(req.active_cache["attn"][(i, 0)]["k"], p0_kv[i][0])
            assert torch.equal(req.active_cache["attn"][(i, 0)]["v"], p0_kv[i][1])
            assert torch.equal(req.active_cache["attn"][(i, 1)]["k"], target_p1_kv[i][0])
            assert torch.equal(req.active_cache["attn"][(i, 1)]["v"], target_p1_kv[i][1])
            assert torch.equal(req.slot_shadow_core_attn[(i, 0)]["k"], p0_kv[i][0])
            assert torch.equal(req.slot_shadow_core_attn[(i, 1)]["k"], p1_kv[i][0])

        # Coda 3-tap conv_state must remain strictly intact!
        for i in engine.coda_gdp_indices:
            assert torch.equal(req.active_cache["gdp"][(i, 0)]["conv"], coda_conv_pre[i])

        # Stream 12 tokens at K=2, verify K=4 Pass-3 slots stay untouched at k4_anchor_pos!
        for tid in seg_k2:
            engine.step_token(req, tid, enable_mode_b_fallback=False, enable_maintenance_flush=False)
        for i in engine.core_gdp_indices:
            assert torch.equal(req.active_cache["gdp"][(i, 3)]["ssm"], p3_gdp[i][0])
        for i in engine.core_attn_indices:
            assert torch.equal(req.active_cache["attn"][(i, 3)]["k"], p3_kv[i][0])

        # Re-escalate 2 -> 4 via exact 4-Pass Core + Parallel Coda backfill -> assert < 1e-5 parity!
        bf_res = engine.backfill_upward(req, target_k=4, run_lm_head=False)
        assert bf_res["backfilled_tokens"] == len(seg_k2) and req.active_k == 4
        assert req.mode_c_deep_anchor_active is False

        sdl_logits, _ = engine.step_token(req, probe_tok, enable_mode_b_fallback=False, enable_maintenance_flush=False)
        assert (sdl_logits - nat_logits).abs().max().item() < 1e-5
        for key, ref_slot in nat_k4["gdp"].items():
            assert (req.active_cache["gdp"][key]["ssm"] - ref_slot["ssm"]).abs().max().item() < 1e-5
            assert (req.active_cache["gdp"][key]["conv"] - ref_slot["conv"]).abs().max().item() < 1e-5
        for key, ref_kv in nat_k4["attn"].items():
            assert (req.active_cache["attn"][key]["k"] - ref_kv["k"]).abs().max().item() < 1e-5
            assert (req.active_cache["attn"][key]["v"] - ref_kv["v"]).abs().max().item() < 1e-5


# =============================================================================
# L4: Trigger Stack, 4-Gate SBOK, JuDi SVB, and Three-Lane CDB Scheduler
# =============================================================================

def test_l4_structural_fsm_pins_and_deesc_arming() -> None:
    THINK_OPEN, THINK_CLOSE = 100, 101
    TOOL_OPEN, TOOL_CLOSE = 102, 103
    JSON_OPEN, JSON_CLOSE = 104, 105
    PERIOD, WORD = 106, 107

    fsm = StructuralFSM(
        think_open_ids=[THINK_OPEN],
        think_close_ids=[THINK_CLOSE],
        tool_open_ids=[TOOL_OPEN],
        tool_close_ids=[TOOL_CLOSE],
        json_open_ids=[JSON_OPEN],
        json_close_ids=[JSON_CLOSE],
        closed_delim_ids=[PERIOD],
        post_tool_pin_tokens=20,
        think_flush_tokens=3,
    )

    # Inside <think> ... </think>
    assert fsm.step(THINK_OPEN).pin_k4 is True
    assert fsm.step(WORD).pin_k4 is True
    d_close = fsm.step(THINK_CLOSE)
    assert d_close.pin_k4 is True and d_close.deesc_armed is False and d_close.think_flush_remaining == 3

    # First 2 flush tokens: still pinned, NOT armed (even on a period!)
    d_f1 = fsm.step(PERIOD)
    assert d_f1.pin_k4 is True and d_f1.deesc_armed is False
    d_f2 = fsm.step(PERIOD)
    assert d_f2.pin_k4 is True and d_f2.deesc_armed is False

    # 3rd flush token on non-delimiter: pin drops, still NOT armed until closed delimiter!
    d_f3 = fsm.step(WORD)
    assert d_f3.pin_k4 is False and d_f3.deesc_armed is False

    # Closed delimiter after </think> + 3 flush tokens -> de-escalation armed!
    d_arm = fsm.step(PERIOD)
    assert d_arm.pin_k4 is False and d_arm.deesc_armed is True

    # JSON { ... } and <tool_call> ... </tool_call> hard-pin K=4
    assert fsm.step(JSON_OPEN).pin_k4 is True
    assert fsm.step(WORD).pin_k4 is True
    assert fsm.step(JSON_CLOSE).pin_k4 is True  # boundary token still pinned
    assert fsm.step(TOOL_OPEN).pin_k4 is True
    assert fsm.step(WORD).pin_k4 is True
    assert fsm.step(TOOL_CLOSE).pin_k4 is True

    # Post-tool-output pin for 20 tokens (16..32 range)
    fsm.on_tool_output_end()
    for step in range(19):
        d = fsm.step(PERIOD)
        assert d.pin_k4 is True and d.deesc_armed is False, f"Expected pin at post-tool step {step}"
    # 20th token clears remaining=0 -> unpinned and armed on closed delimiter
    d20 = fsm.step(PERIOD)
    assert d20.pin_k4 is False and d20.deesc_armed is True


@pytest.mark.parametrize("device", _devices())
def test_l4_rank32_probe_fp32_determinism_latency_and_hysteresis(device: str) -> None:
    # Full Dory 2.0 4B hidden_size=3072 -> verify ~205K params, FP32 determinism, and < 0.2 ms B=1 latency!
    probe = Rank32DualTapTriggerProbe(hidden_size=3072).to(device=device)
    probe.eval()
    n_params = probe.num_parameters()
    assert 200_000 <= n_params <= 210_000, f"Expected ~205K params, got {n_params}"
    for p in probe.parameters():
        assert p.dtype == torch.float32

    torch.manual_seed(404)
    h13 = torch.randn((1, 3072), device=device, dtype=torch.bfloat16)
    h37 = torch.randn((1, 3072), device=device, dtype=torch.bfloat16)
    logits = torch.randn((1, 256), device=device, dtype=torch.float32)
    scalars = Rank32DualTapTriggerProbe.extract_online_scalars(
        logits, h13, h37, ema_surprisal=1.2, mean_gdp_innov_norm=0.4, max_forget_flush=0.3, fsm_flags=(0.0, 0.0, 0.0)
    )
    assert scalars.shape == (1, 10) and scalars.dtype == torch.float32

    # Bit-exact determinism in strict IEEE FP32
    p1_a, p4_a = probe(h13, h37, scalars)
    p1_b, p4_b = probe(h13, h37, scalars)
    assert p1_a.dtype == torch.float32 and p4_a.dtype == torch.float32
    assert torch.equal(p1_a, p1_b) and torch.equal(p4_a, p4_b)

    # Latency benchmark (< 0.2 ms B=1 on CPU & CUDA via CUDA Graph replay!)
    if device == "cuda":
        cg, io_bufs = probe.capture_cuda_graph(batch_size=1, input_dtype=torch.bfloat16)
        io_bufs["h_13"].copy_(h13)
        io_bufs["h_37_pass1"].copy_(h37)
        io_bufs["scalars"].copy_(scalars)
        for _ in range(20):
            cg.replay()
        torch.cuda.synchronize()
        assert torch.equal(io_bufs["p_gt1"], p1_a) and torch.equal(io_bufs["p_eq4"], p4_a)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        ev0.record()
        for _ in range(200):
            cg.replay()
        ev1.record()
        torch.cuda.synchronize()
        cg_wall_ms = (time.perf_counter() - t0) * 1e3 / 200.0
        cg_gpu_ms = ev0.elapsed_time(ev1) / 200.0
        assert cg_gpu_ms < 0.20, f"Probe B=1 CUDA-Graph GPU latency {cg_gpu_ms:.4f} ms >= 0.20 ms on cuda"
        assert cg_wall_ms < 0.20, f"Probe B=1 CUDA-Graph wall latency {cg_wall_ms:.4f} ms >= 0.20 ms on cuda"
    else:
        for _ in range(20):
            probe(h13, h37, scalars)
        times_ms: list[float] = []
        for _ in range(100):
            t0 = time.perf_counter()
            probe(h13, h37, scalars)
            times_ms.append((time.perf_counter() - t0) * 1e3)
        times_ms.sort()
        median_ms = times_ms[len(times_ms) // 2]
        assert median_ms < 0.20, f"Probe B=1 median latency {median_ms:.4f} ms >= 0.20 ms on cpu"

    # Asymmetric Hysteresis Controller + Maintenance Flush (W_max=192, tail_keep=32)
    ctrl = AsymmetricHysteresisController(d_min=8, tau_up=0.65, esc_confirm=2, tau_down=0.25, cos_converge_min=0.96)
    fsm_free = StructuralFSM(think_close_ids=[1], closed_delim_ids=[2])
    fsm_free.step(1)
    for _ in range(3):
        fsm_free.step(9)
    dec_armed = fsm_free.step(2)
    assert dec_armed.deesc_armed is True

    # Single high spike -> streak=1, does NOT escalate yet
    r1 = ctrl.step(p_gt1=0.90, p_eq4=0.90, fsm_decision=dec_armed, unbackfilled_len=10)
    assert r1.target_k == 1 and r1.action == "hold"
    # Second consecutive high score (s_med >= 0.65) -> escalates to K=4!
    r2 = ctrl.step(p_gt1=0.95, p_eq4=0.95, fsm_decision=dec_armed, unbackfilled_len=11)
    assert r2.target_k == 4 and r2.action == "escalate"

    # Low scores for 8 dwell tokens, but cos(h_37^(3), h_37^(4)) = 0.90 < 0.96 -> blocks cooldown!
    for _ in range(12):
        r_blk = ctrl.step(p_gt1=0.05, p_eq4=0.05, fsm_decision=dec_armed, cos_h37_3_4=0.90)
        assert r_blk.target_k == 4
    # Once cos >= 0.96 & s_slow <= 0.25 & dwell >= 8 -> cools down to K=1!
    r_cool = ctrl.step(p_gt1=0.05, p_eq4=0.05, fsm_decision=dec_armed, cos_h37_3_4=0.97)
    assert r_cool.target_k == 1 and r_cool.action == "deescalate"
    # Maintenance flush signal when unbackfilled_len >= 192
    r_fl = ctrl.step(p_gt1=0.10, p_eq4=0.10, fsm_decision=dec_armed, unbackfilled_len=192)
    assert r_fl.need_maintenance_flush is True


def test_l4_four_gate_sbok_verifier_all_gates() -> None:
    V = 64
    red_zone = {0, 1, 2}  # digits/operators/delimiters/tags
    verifier = FourGateSBOKVerifier(red_zone_ids=red_zone)

    def _dist(weights: dict[int, float]) -> torch.Tensor:
        p = torch.full((V,), 1e-6, dtype=torch.float32)
        for k, v in weights.items():
            p[k] = v
        return p / p.sum()

    # 1. Gate 0: Lossless fast-pass (decays deficit D <- 0.90 * D, resets c_rel = 0)
    p0 = _dist({10: 0.6, 11: 0.4})
    q0 = _dist({10: 0.5, 11: 0.5})
    d0 = verifier.verify([10], q0.unsqueeze(0), p0.unsqueeze(0), initial_deficit=2.0, initial_consec_relaxed=3)
    assert d0.accepted_count == 1 and d0.gate_reasons == ["gate0_lossless"]
    assert abs(d0.final_deficit - 1.8) < 1e-6 and d0.consecutive_relaxed == 0

    # 2. Gate 1: Red-Zone exactness shield rejects non-lossless red-zone token even in high entropy
    p_hi = torch.full((V,), 1.0 / V)
    p_hi[5] = 0.08
    p_hi[1] = 0.05  # token 1 is in Red-Zone
    p_hi = p_hi / p_hi.sum()
    q_hi = p_hi.clone()
    q_hi[1] = 0.07
    q_hi = q_hi / q_hi.sum()
    d_rz = verifier.verify([1], q_hi.unsqueeze(0), p_hi.unsqueeze(0))
    assert d_rz.accepted_count == 0 and d_rz.gate_reasons == ["gate1_red_zone"]

    # 3. Gate 1: Low-entropy shield (H_norm < 0.25) rejects relaxed accept
    p_lo = _dist({10: 0.96, 11: 0.04})
    q_lo = _dist({10: 0.90, 11: 0.10})
    d_le = verifier.verify([11], q_lo.unsqueeze(0), p_lo.unsqueeze(0))
    assert d_le.accepted_count == 0 and d_le.gate_reasons == ["gate1_low_entropy"]

    # 4. Gate 2: Overshoot ceiling q/p > 1/0.35 (2.857) rejected!
    p_os = torch.full((V,), 0.005)
    p_os[10] = 0.35
    p_os[11] = 0.20  # normalized p(11) ~= 0.2326 >= 0.35 * p_max, -log p ~= 1.46 <= 2.5
    p_os = p_os / p_os.sum()
    q_os = p_os.clone()
    # Set normalized q_os[11] = 0.72 -> overshoot 0.72 / 0.2326 = 3.096 > 1/0.35 = 2.857!
    q_os[11] = 0.0
    q_os = q_os * (0.28 / q_os.sum())
    q_os[11] = 0.72
    assert float(q_os[11] / p_os[11]) > (1.0 / 0.35)
    d_os = verifier.verify([11], q_os.unsqueeze(0), p_os.unsqueeze(0))
    assert d_os.accepted_count == 0 and d_os.gate_reasons == ["gate2_overshoot"]

    # 5. Gate 3: Consecutive relaxed cap (c_rel <= 4) & Lookahead veto (>= 2 Gate-2 fails in next W=6)
    p_ok = torch.full((V,), 0.004)
    p_ok[10] = 0.42
    p_ok[11] = 0.35  # valid relaxed token: high H_norm, margin ok, q/p ~= 1.2 <= 2.857, -log p ~= 1.05
    p_ok = p_ok / p_ok.sum()
    q_ok = p_ok.clone()
    q_ok[10] = 0.30
    q_ok[11] = 0.44
    q_ok = q_ok / q_ok.sum()

    # 5 consecutive relaxed tokens with high D_max -> 5th hits c_rel > 4!
    v_cap = FourGateSBOKVerifier(red_zone_ids=red_zone, max_deficit=10.0, max_consec_relaxed=4)
    d_cap = v_cap.verify([11] * 5, q_ok.repeat(5, 1), p_ok.repeat(5, 1))
    assert d_cap.accepted_count == 4 and d_cap.gate_reasons[-1] == "gate3_consec_cap"

    # Lookahead veto: token 0 passes Gate 2, but tokens 2 and 4 fail Gate 2 inside W=6 -> vetoes at 0!
    p_bad = p_os
    q_bad = q_os
    p_seq = torch.stack([p_ok, p_ok, p_bad, p_ok, p_bad, p_ok], dim=0)
    q_seq = torch.stack([q_ok, q_ok, q_bad, q_ok, q_bad, q_ok], dim=0)
    d_la = v_cap.verify([11] * 6, q_seq, p_seq)
    assert d_la.accepted_count == 0 and d_la.gate_reasons == ["gate3_lookahead_veto"]


@pytest.mark.parametrize("device", _devices())
def test_l4_judi_strict_mask_svb_and_exact_model_rollback(device: str) -> None:
    """Verify JuDi Strict-Mask SVB (`P_4 > 0.90`, `KL <= 0.004`) + exact TreeWY rollback on 52L model."""
    svb = JuDiStrictMaskSVB(p_strict_mask=0.90, tau_kl=0.004)
    V = 32
    p = torch.full((4, V), 1e-4)
    p[:, 5] = 0.95  # P_4(v*) > 0.90 -> strict exact match required
    p = p / p.sum(dim=-1, keepdim=True)
    q = p.clone()
    # Mismatch at index a = 2!
    dec = svb.verify([5, 5, 6, 5], q, p)
    assert dec.first_reject_idx == 2 and dec.accepted_count == 2 and dec.accept_idx == 1
    assert dec.reject_reason == "strict_mask_mismatch"

    # KL > 0.004 rejection at index a = 1
    p2 = torch.full((3, V), 1.0 / V)
    q2 = p2.clone()
    q2[1, 0] = 0.35
    q2[1] = q2[1] / q2[1].sum()
    dec2 = svb.verify([0, 0, 0], q2, p2)
    assert dec2.first_reject_idx == 1 and dec2.reject_reason == "kl_exceeded"

    # Live 52-layer model rollback via SDLEngine.verify_and_commit_backfill_judi!
    model = _build_mini_52l_model(device=device, dtype=torch.float32, seed=4401, use_triton_gdp=False)
    engine = SDLEngine(model, m_wy=16, ring_capacity=64, use_triton_wy=False)
    req = engine.create_request("judi_req", initial_k=1)

    m_draft = 10
    draft_tokens = [4, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    draft_probs_list = []
    for tid in draft_tokens:
        l_k1, _ = engine.step_token(req, tid, enable_mode_b_fallback=False, enable_maintenance_flush=False)
        draft_probs_list.append(F.softmax(l_k1.float(), dim=-1).squeeze(0))
    draft_probs = torch.stack(draft_probs_list, dim=0)

    # First run native K=4 over the whole 10-token window to get exact K=4 probs, then
    # inject a controlled KL divergence at index a=5 so JuDi SVB rolls back to a=5!
    nat_k4_full = model.new_cache()
    k4_probs_list = []
    with torch.no_grad(), ieee_fp32_guard():
        for tid in draft_tokens:
            l4 = model(torch.tensor([[tid]], device=device), n_loops=4, kv_mode="per_loop", cache=nat_k4_full)[:, -1, :]
            k4_probs_list.append(F.softmax(l4.float(), dim=-1).squeeze(0))
    k4_probs = torch.stack(k4_probs_list, dim=0)

    # Match q == p on indices 0..4 (KL == 0), perturb q at index 5 so KL > 0.004 -> exact rollback to a=5!
    q_controlled = k4_probs.clone()
    q_controlled[5] = torch.roll(q_controlled[5], shifts=1)
    q_controlled[5, 0] += 0.5
    q_controlled[5] = q_controlled[5] / q_controlled[5].sum()
    # Use loose strict_mask (1.0) so KL alone triggers deterministically at a=5
    svb_kl = JuDiStrictMaskSVB(p_strict_mask=1.01, tau_kl=0.004)
    res = engine.verify_and_commit_backfill_judi(req, draft_tokens, q_controlled, svb_kl, target_k=4)
    assert res["first_reject_idx"] == 5 and res["accepted_count"] == 5 and res["wy_buffer_bytes"] > 0

    # Compare all 50 Core+Coda GDP (ssm, conv) states & 13 Core+Coda KV caches against native K=4 at prefix 5!
    nat_k4_5 = model.new_cache()
    with torch.no_grad(), ieee_fp32_guard():
        for tid in draft_tokens[:5]:
            model(torch.tensor([[tid]], device=device), n_loops=4, kv_mode="per_loop", cache=nat_k4_5)

    for key, ref_slot in nat_k4_5["gdp"].items():
        if key[0] < model.n_in:
            continue  # Prelude handled separately
        assert (req.active_cache["gdp"][key]["ssm"] - ref_slot["ssm"]).abs().max().item() < 1e-5
        conv_err = (req.active_cache["gdp"][key]["conv"] - ref_slot["conv"]).abs().max().item()
        assert conv_err < 1e-5, f"L4 JuDi rollback conv err at {key}: {conv_err:.3e}"
    for key, ref_kv in nat_k4_5["attn"].items():
        if key[0] < model.n_in:
            continue
        assert (req.active_cache["attn"][key]["k"] - ref_kv["k"]).abs().max().item() < 1e-5
        assert (req.active_cache["attn"][key]["v"] - ref_kv["v"]).abs().max().item() < 1e-5


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("sched_mode", ["piggybacked_3lane", "coalesced_wave"])
def test_l4_three_lane_cdb_scheduler_storm_cap_and_mixed_parity(
    device: str, sched_mode: str
) -> None:
    """Verify escalation-storm `B_bf_cap` enforcement, 1.00x weight amp, and 100% mixed-lane token parity."""
    model = _build_mini_52l_model(device=device, dtype=torch.float32, seed=4505, use_triton_gdp=False)
    engine = SDLEngine(model, m_wy=16, ring_capacity=128, use_triton_wy=False)

    # 1. Mixed-lane concurrency parity: K=1, K=2, K=4, and K=1->BACKFILLING->K=4->K=1
    def _dyn_hook(emitted_n: int, req_st: Any) -> tuple[str, int | None] | None:
        if emitted_n == 6 and req_st.active_k == 1 and req_st.upward_backfill_count == 0:
            return ("escalate", 4)
        if emitted_n == 10 and req_st.active_k == 4 and req_st.deesc_count == 0:
            return ("deescalate", None)
        return None

    specs = [
        ("r_k1", 1, 5, 14, None),
        ("r_k2", 2, 12, 10, None),
        ("r_k4", 4, 21, 8, None),
        ("r_dyn", 1, 33, 14, _dyn_hook),
    ]

    # Run solo single-request reference for each stream
    solo_tokens: dict[str, list[int]] = {}
    for rid, init_k, start_tok, n_gen, hook in specs:
        req_solo = engine.create_request(f"solo_{rid}", initial_k=init_k, deesc_mode="mode_b")
        tok = start_tok
        out: list[int] = []
        for _ in range(n_gen):
            logits, _ = engine.step_token(req_solo, tok, enable_mode_b_fallback=False, enable_maintenance_flush=False)
            tok = int(torch.argmax(logits, dim=-1).item())
            out.append(tok)
            if hook is not None and len(out) < n_gen:
                cmd = hook(len(out), req_solo)
                if cmd is not None:
                    if cmd[0] == "escalate":
                        engine.backfill_upward(req_solo, target_k=int(cmd[1] or 4), run_lm_head=False)
                    elif cmd[0] == "deescalate":
                        engine.deescalate(req_solo, force_immediate=True)
        solo_tokens[rid] = out

    # Run all 4 mixed streams concurrently through ThreeLaneCDBScheduler
    sched = ThreeLaneCDBScheduler(
        engine,
        hardware_profile="m5_pro",
        b_bf_cap=32,
        mode=sched_mode,
        wave_chunk=16,
        wave_concurrency=4,
    )
    for rid, init_k, start_tok, n_gen, hook in specs:
        req_c = engine.create_request(rid, initial_k=init_k, deesc_mode="mode_b")
        sched.add_request(req_c, first_token_id=start_tok, max_new_tokens=n_gen, policy_hook=hook)

    summary = sched.run_to_completion(max_ticks=400)
    assert summary.max_bf_tokens_in_tick <= 32
    if sched_mode == "piggybacked_3lane":
        assert summary.weight_amplification_ratio == 1.0, (
            f"Expected 1.00x Core weight amplification, got {summary.weight_amplification_ratio}"
        )

    for rid, expected in solo_tokens.items():
        assert summary.emitted_by_req[rid] == expected, (
            f"Scheduler ({sched_mode}) token mismatch for {rid}: "
            f"{summary.emitted_by_req[rid]} != {expected}"
        )

    # 2. Escalation-storm B_bf_cap enforcement (8 simultaneous escalations with M=20 tokens under gfx906 cap=16)
    if sched_mode == "piggybacked_3lane":
        assert HARDWARE_BF_CAPS == {
            "m5_pro": 32,
            "l4": 64,
            "a100": 128,
            "h100": 128,
            "h200": 128,
            "b200": 128,
            "gfx906": 16,
            "t4": 32,
            "t2000": 16,
        }
        storm_sched = ThreeLaneCDBScheduler(
            engine,
            hardware_profile="gfx906",
            tick_token_budget=24,
            mode="piggybacked_3lane",
        )
        assert storm_sched.b_bf_cap == 16
        for idx in range(8):
            r_st = engine.create_request(f"storm_{idx}", initial_k=1)
            for t_i in range(20):
                engine.step_token(r_st, 4 + ((idx + t_i) % 50), enable_mode_b_fallback=False, enable_maintenance_flush=False)
            sr = storm_sched.add_request(r_st, first_token_id=10 + idx, max_new_tokens=2)
            storm_sched.enqueue_escalation(sr, target_k=4)

        storm_sum = storm_sched.run_to_completion(max_ticks=500)
        assert storm_sum.max_bf_tokens_in_tick <= 16
        assert storm_sum.weight_amplification_ratio == 1.0
        for idx in range(8):
            assert len(storm_sum.emitted_by_req[f"storm_{idx}"]) == 2


@pytest.mark.parametrize("device", _devices())
def test_l4_regression_sdl_hybrid_v1_post_think_code_fence_stays_k2(device: str) -> None:
    """Regression test for T4 Bug 1: in `sdl_hybrid_v1`, emitting a Python code fence + dict `{}`
    after `</think>` MUST stay at `K=2` (`deesc == 1`, `esc_after_think == 0`, `mean_k_answer == 2.0`),
    never re-escalating on `think_flush_remaining` or code fences / braces.
    """
    from run_sdl_live_bench import SDLSpecialTokenIDs, generate_self_built_sdl

    model = _build_mini_52l_model(device=device, dtype=torch.float32, seed=4601, use_triton_gdp=False)
    engine = SDLEngine(model, m_wy=16, ring_capacity=128, use_triton_wy=False)

    THINK_OPEN, THINK_CLOSE = 90, 91
    FENCE, PY, NL, DEF, FOO, LBRACE, RBRACE, RET, ONE, EOS = 70, 71, 87, 72, 73, 84, 85, 74, 75, 2
    special_ids = SDLSpecialTokenIDs(
        eos_id=EOS,
        eos_ids=(EOS,),
        think_open_ids=(THINK_OPEN,),
        think_close_ids=(THINK_CLOSE,),
        json_open_ids=(LBRACE,),
        json_close_ids=(RBRACE,),
        closed_delim_ids=(NL, RBRACE, 86),
    )

    # Prompt ends inside <think>
    prompt_ids = [10, 11, 12, THINK_OPEN, NL]
    # Forced stream: 4 think tokens -> </think> -> ```python\ndef foo():\n d = {1}\n return 1\n```<eos>
    forced = [
        20, 21, 22, 23, THINK_CLOSE,
        NL, FENCE, PY, NL, DEF, FOO, NL, LBRACE, ONE, RBRACE, NL, RET, ONE, NL, FENCE, EOS,
    ]
    res = generate_self_built_sdl(
        engine,
        prompt_ids,
        mode="sdl_hybrid_v1",
        special_ids=special_ids,
        hybrid_post_think="mode_c_k2",
        forced_token_stream=forced,
    )
    assert res.nan_count == 0
    assert res.deescalations == 1, f"Expected exactly 1 post-</think> deesc, got {res.deescalations}"
    assert res.esc_after_think == 0, f"Post-</think> code fence triggered re-escalation: {res.esc_after_think}"
    assert res.backfill_count == 0
    assert res.think_tokens == 5  # 4 think tokens + </think>
    assert res.mean_k_think == 4.0
    assert res.answer_tokens == len(forced) - 5
    assert res.mean_k_answer == 2.0, f"Expected mean_k_answer == 2.0, got {res.mean_k_answer}"
    assert res.mean_effective_k < 3.0


@pytest.mark.parametrize("device", _devices())
def test_l4_regression_sdl_full_bidir_prompt_fence_no_pin_and_bidir_probe(device: str) -> None:
    """Regression test for T4 Bug 2:
    1. A prompt containing ```python and `{` MUST NOT permanently pin generated tokens to `K=4`.
    2. Inside `<think>`, low-risk probe outputs genuinely de-escalate (`deesc > 0`, `mean_k < 3.0`).
    3. A high-risk probe spike escalates cleanly back to `K=4` via exact backfill (`prelude_recompute_count == 0`).
    """
    from run_sdl_live_bench import SDLSpecialTokenIDs, generate_self_built_sdl

    class _ScriptedTriggerProbe(Rank32DualTapTriggerProbe):
        """Deterministic scripted probe: low risk on early/late steps, high risk on hard span."""

        def __init__(self, hidden_size: int) -> None:
            super().__init__(hidden_size=hidden_size)
            self.step_counter = 0

        @torch.no_grad()
        def forward(
            self, h_13: torch.Tensor, h_37_pass1: torch.Tensor, scalars: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            idx = self.step_counter
            self.step_counter += 1
            # Steps 0..17: low risk -> cool down K=4 -> K=2 -> K=1 inside <think>!
            # Steps 18..25: high risk -> escalate K=1 -> K=4 with exact backfill!
            # Steps 26..end: low risk -> cool down again and stay low post-</think>!
            if 18 <= idx <= 25:
                v1, v4 = 0.95, 0.95
            else:
                v1, v4 = 0.05, 0.02
            dev = scalars.device
            return (
                torch.full((scalars.shape[0],), v1, dtype=torch.float32, device=dev),
                torch.full((scalars.shape[0],), v4, dtype=torch.float32, device=dev),
            )

    model = _build_mini_52l_model(device=device, dtype=torch.float32, seed=4602, use_triton_gdp=False)
    engine = SDLEngine(model, m_wy=16, ring_capacity=128, use_triton_wy=False)
    probe = _ScriptedTriggerProbe(hidden_size=32).to(device)

    THINK_OPEN, THINK_CLOSE = 90, 91
    FENCE, PY, NL, LBRACE, RBRACE, DOT, EOS = 70, 71, 87, 84, 85, 86, 2
    special_ids = SDLSpecialTokenIDs(
        eos_id=EOS,
        eos_ids=(EOS,),
        think_open_ids=(THINK_OPEN,),
        think_close_ids=(THINK_CLOSE,),
        json_open_ids=(LBRACE,),
        json_close_ids=(RBRACE,),
        closed_delim_ids=(NL, DOT, RBRACE),
    )

    # Adversarial prompt with code fence + UNCLOSED `{` before `<think>`!
    prompt_ids = [10, FENCE, PY, NL, LBRACE, 15, 16, NL, FENCE, THINK_OPEN, NL]
    # 34 think tokens (including a dict `{1}` and `.` / `\n`) + </think> + 12 Python answer tokens + EOS
    forced = (
        [20, 21, 22, DOT, 23, 24, 25, NL, 26, 27, 28, DOT, 29, 30, 31, NL, 32, 33]  # 0..17 low risk
        + [40, 41, 42, 43, 44, 45, 46, 47]                                          # 18..25 high risk
        + [20, 21, DOT, 22, 23, NL, 24, 25, THINK_CLOSE]                            # 26..34 cool + </think>
        + [NL, FENCE, PY, NL, LBRACE, 50, RBRACE, NL, 51, 52, FENCE, EOS]           # post-</think> code
    )
    res = generate_self_built_sdl(
        engine,
        prompt_ids,
        mode="sdl_full_bidir",
        special_ids=special_ids,
        hybrid_post_think="mode_c_k2",
        probe=probe,
        probe_tau_1=0.325,
        probe_tau_2=0.50,
        bidir_verifier="none",
        forced_token_stream=forced,
    )
    assert res.nan_count == 0
    assert res.prelude_recompute_count == 0
    assert res.deescalations >= 1, f"Expected mid-<think> + post-</think> de-escalations, got {res.deescalations}"
    assert res.escalations >= 1, f"Expected probe-driven upward escalation on hard span, got {res.escalations}"
    assert res.backfill_count >= 1, f"Expected exact WY backfill on upward escalation, got {res.backfill_count}"
    assert res.mean_effective_k < 3.0, f"Expected mean_effective_k < 3.0, got {res.mean_effective_k} (hist={res.k_histogram})"
    assert res.mean_k_answer <= 2.0, f"Expected post-</think> answer mean_k <= 2.0, got {res.mean_k_answer}"

