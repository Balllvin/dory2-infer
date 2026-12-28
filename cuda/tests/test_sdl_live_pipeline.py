#!/usr/bin/env python3
"""End-to-End CPU + CUDA Verification Suite for `train_sdl_probe.py` and `run_sdl_live_bench.py`.

Verifies on a full 52-layer miniature Dory 2.0 (14-24-14, 56 GDP slots, 15 Attn KV slots):
  1. `train_sdl_probe.py`:
     - Self-built dual-tap oracle feature collection (Theorem 5 compliant, `is_self_built=True`)
     - Exact Viterbi dwell-smoothed oracle labeling (`D_min=8`, ordinal monotonicity `y_eq4 <= y_gt1`)
     - Gain-weighted `BCE_delta` training with annealed auxiliary-loss-free load biasing (`-> 0.0`)
     - Finite-sample Compositional Conformal Risk Control (`calibrate_comp_crc`, `alpha <= 0.015`)
     - Compact FP32 checkpoint export/reload (`< 1 MB` even at full Dory 2.0 4B `H=3072`!)
  2. `run_sdl_live_bench.py`:
     - End-to-end self-built generation across `fixed_k4`, `fixed_k2`, `fixed_k1`,
       `sdl_hybrid_v1` (both `mode_c_k2` `(0,3)->(0,1)` and `mode_b` `a=4 + 3-tok grace`),
       and `sdl_full_bidir` (with `JuDiStrictMaskSVB` and `FourGateSBOKVerifier`)
     - Exact state continuity on synthetic UUID Needle-in-`K=1`-Gap check (`< 1e-5` FP32 vs native `K=4`)
     - Zero NaNs, zero Prelude recomputations, BigCodeBench code extraction & isolated unittest grading.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import pytest
import torch
import torch.nn as nn

CUDA_DIR = Path(__file__).resolve().parents[1]
if str(CUDA_DIR / "python") not in sys.path:
    sys.path.insert(0, str(CUDA_DIR / "python"))

import dory2_torch as d2t
from run_sdl_live_bench import (
    extract_python_code,
    generate_self_built_sdl,
    grade_bigcodebench_solution,
    resolve_special_token_ids,
    run_benchmark_suite,
    run_uuid_needle_continuity_bench,
)
from sdl_engine import (
    Rank32DualTapTriggerProbe,
    SDLEngine,
    StructuralFSM,
    build_mini_dory2_52l_config,
)
from train_sdl_probe import (
    OracleLabelConfig,
    SDLProbeDataset,
    calibrate_comp_crc,
    collect_self_built_oracle_dataset,
    compute_oracle_labels_viterbi,
    load_sdl_probe_checkpoint,
    save_sdl_probe_checkpoint,
    train_trigger_probe,
    viterbi_smooth_dwell_labels,
)


def _devices() -> list[str]:
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


class _MockDory2Tokenizer:
    """Minimal deterministic tokenizer supporting Dory 2.0 special tags for unit tests."""

    eos_token_id: int = 2
    _SPECIAL_MAP = {
        "<think>": 90,
        "</think>": 91,
        "<tool_call>": 92,
        "</tool_call>": 93,
        "{": 84,
        "}": 85,
        ".": 86,
        "\n": 87,
        ";": 88,
        ")": 89,
    }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._SPECIAL_MAP:
            return [self._SPECIAL_MAP[text]]
        ids: list[int] = []
        for tok in text.replace("\n", " \n ").split():
            if tok in self._SPECIAL_MAP:
                ids.append(self._SPECIAL_MAP[tok])
            else:
                ids.append(4 + (sum(ord(c) for c in tok) % 75))
        return ids or [4]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        rev = {v: k for k, v in self._SPECIAL_MAP.items()}
        parts = [rev.get(int(i), f"w{int(i)}") for i in ids if not (skip_special_tokens and int(i) == self.eos_token_id)]
        return " ".join(parts)


def _build_mini_52l_model(
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 2026,
) -> d2t.Dory2ForCausalLM:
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
    model = d2t.Dory2ForCausalLM(cfg, use_triton_gdp=False)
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
# 1. `train_sdl_probe.py` Unit & End-to-End Tests (CPU + CUDA)
# =============================================================================

def test_viterbi_dwell_smoothing_and_compcrc_certification_math(tmp_path: Path) -> None:
    """Verify exact Viterbi minimum-dwell enforcement, CompCRC bound, and <1 MB full-4B checkpoint."""
    # Single-token spike inside a negative run MUST be smoothed away when d_min=8
    raw = [-2.0] * 12 + [3.0] + [-2.0] * 12 + [3.5] * 12 + [-2.0] * 12
    path = viterbi_smooth_dwell_labels(raw, d_min=8, esc_penalty=1.25, deesc_penalty=2.0)
    assert path.shape == (len(raw),)
    # Check every interior run has length >= 8
    runs: list[tuple[int, int]] = []
    cur, cnt = int(path[0].item()), 1
    for v in path[1:].tolist():
        if int(v) == cur:
            cnt += 1
        else:
            runs.append((cur, cnt))
            cur, cnt = int(v), 1
    runs.append((cur, cnt))
    for idx, (_val, length) in enumerate(runs):
        if idx < len(runs) - 1:
            assert length >= 8, f"Viterbi violated d_min=8: runs={runs}"
    # The isolated 1-token spike at index 12 must NOT flip to 1
    assert path[12].item() == 0.0
    # The sustained 12-token positive block [25..36] MUST flip to 1
    assert path[27:35].mean().item() == 1.0

    # Verify CompCRC certification on 80 synthetic sequences at alpha=0.015 (1/81 = 0.0123 <= 0.015!)
    torch.manual_seed(11)
    n_seq, seq_len, h_dim = 80, 12, 32
    total = n_seq * seq_len
    y_eq4 = torch.cat([torch.zeros(total // 2), torch.ones(total - total // 2)])
    y_gt1 = y_eq4.clone()
    h13 = torch.randn(total, h_dim) + 2.0 * y_eq4.unsqueeze(-1)
    h37 = torch.randn(total, h_dim) - 2.0 * y_eq4.unsqueeze(-1)
    sc = torch.randn(total, 10)
    sc[:, 0] += 3.0 * y_eq4
    seq_ids = torch.arange(n_seq).repeat_interleave(seq_len)

    ds = SDLProbeDataset(
        h_13=h13,
        h_37_pass1=h37,
        scalars=sc,
        y_gt1=y_gt1,
        y_eq4=y_eq4,
        gain_weight=torch.ones(total),
        kl_4_1=y_eq4 * 0.05,
        kl_4_2=y_eq4 * 0.02,
        seq_ids=seq_ids,
        is_self_built=True,
    )
    # Balanced train split (10 neg + 10 pos) and 70-seq balanced CompCRC cal split (1/71 = 0.0141 <= 0.015!)
    train_ids = list(range(0, 5)) + list(range(40, 45))
    cal_ids = list(range(5, 40)) + list(range(45, 80))
    train_res = train_trigger_probe(ds.slice_by_seq_ids(train_ids), epochs=25, batch_size=32, lr=5e-3, seed=7)
    assert train_res.final_loss < train_res.initial_loss
    assert train_res.final_load_bias == (0.0, 0.0)
    assert train_res.train_auroc_eq4 > 0.95

    crc70 = calibrate_comp_crc(train_res.probe, ds.slice_by_seq_ids(cal_ids), alpha=0.015)
    assert crc70.n_cal_sequences == 70
    assert crc70.certified is True
    assert crc70.crc_upper_bound <= 0.015
    assert crc70.tau_2 <= crc70.tau_1 + 1e-9

    # Verify full Dory 2.0 4B H=3072 FP32 checkpoint size is strictly < 1 MB!
    probe_4b = Rank32DualTapTriggerProbe(hidden_size=3072)
    assert probe_4b.num_parameters() == 205_218
    ckpt_4b = save_sdl_probe_checkpoint(tmp_path / "sdl_trigger_probe_4b.pt", probe_4b, crc70)
    size_bytes = ckpt_4b.stat().st_size
    assert size_bytes < 1_000_000, f"Checkpoint {size_bytes} B >= 1 MB!"
    reloaded, meta = load_sdl_probe_checkpoint(ckpt_4b)
    assert meta["thresholds"]["tau_1"] == crc70.tau_1
    assert meta["thresholds"]["tau_2"] == crc70.tau_2
    x1 = torch.randn(1, 3072)
    x2 = torch.randn(1, 3072)
    s1 = torch.randn(1, 10)
    assert torch.equal(probe_4b(x1, x2, s1)[0], reloaded(x1, x2, s1)[0])
    assert torch.equal(probe_4b(x1, x2, s1)[1], reloaded(x1, x2, s1)[1])


@pytest.mark.parametrize("device", _devices())
def test_train_sdl_probe_end_to_end_52l_self_built_oracle(device: str, tmp_path: Path) -> None:
    """Full 52-layer miniature Dory 2.0 self-built oracle collection -> train -> CompCRC -> save/load."""
    model = _build_mini_52l_model(device=device, dtype=torch.float32, seed=5101)
    prompts = [
        [90, 10, 15, 22, 31],
        [90, 12, 18, 25, 34],
        [90, 14, 21, 28, 37],
        [90, 16, 24, 30, 40],
    ]
    lbl_cfg = OracleLabelConfig(
        kl_gt1_threshold=1e-5,
        kl_eq4_threshold=5e-5,
        viterbi_d_min=4,
    )
    ds = collect_self_built_oracle_dataset(
        model,
        prompts,
        rollout_tokens_per_prompt=10,
        include_k2=True,
        fsm_factory=lambda: StructuralFSM(think_open_ids=[90], think_close_ids=[91], closed_delim_ids=[86]),
        label_cfg=lbl_cfg,
        eos_token_id=2,
        store_dtype=torch.float32,
    )
    assert ds.is_self_built is True
    n_tok = len(ds)
    assert 4 <= n_tok <= 40
    assert ds.h_13.shape == (n_tok, 32)
    assert ds.h_37_pass1.shape == (n_tok, 32)
    assert ds.scalars.shape == (n_tok, 10) and ds.scalars.dtype == torch.float32
    assert torch.isfinite(ds.scalars).all() and torch.isfinite(ds.kl_4_1).all()
    assert (ds.y_gt1 >= ds.y_eq4).all(), "Ordinal monotonicity y_gt1 >= y_eq4 violated!"

    # Save & reload dataset
    ds_path = tmp_path / "oracle_ds.pt"
    ds.save(ds_path)
    ds_reloaded = SDLProbeDataset.load(ds_path)
    assert len(ds_reloaded) == len(ds)

    train_res = train_trigger_probe(
        ds_reloaded.slice_by_seq_ids([0, 1, 2]),
        epochs=12,
        batch_size=16,
        lr=3e-3,
        device=device,
    )
    assert train_res.final_load_bias == (0.0, 0.0)
    for p in train_res.probe.parameters():
        assert p.dtype == torch.float32

    crc = calibrate_comp_crc(train_res.probe, ds_reloaded.slice_by_seq_ids([3]), alpha=0.015, device=device)
    assert 0.0 <= crc.tau_2 <= crc.tau_1 <= 1.0
    ckpt = save_sdl_probe_checkpoint(tmp_path / "probe.pt", train_res.probe, crc, label_cfg=lbl_cfg)
    probe_ld, meta = load_sdl_probe_checkpoint(ckpt, device=device)
    assert meta["format_version"] == "sdl_trigger_probe_v1"
    p1, p4 = probe_ld(ds.h_13[:2].to(device), ds.h_37_pass1[:2].to(device), ds.scalars[:2].to(device))
    assert p1.dtype == torch.float32 and p4.dtype == torch.float32
    assert torch.isfinite(p1).all() and torch.isfinite(p4).all()


# =============================================================================
# 2. `run_sdl_live_bench.py` End-to-End Self-Built Verification (CPU + CUDA)
# =============================================================================

def test_bcb_code_extraction_and_isolated_unittest_grader() -> None:
    """Verify clean Python code-block extraction post-</think> and subprocess unittest grading."""
    resp = (
        "<think>\nDrafting helper...\n```python\ndef task_func(x): return 0\n```\n</think>\n"
        "Here is the final implementation:\n```python\ndef task_func(x):\n    return x * 2 + 1\n```\n"
    )
    code = extract_python_code(resp)
    assert "return x * 2 + 1" in code and "return 0" not in code

    test_code = (
        "import unittest\n"
        "class TestCases(unittest.TestCase):\n"
        "    def test_basic(self):\n"
        "        self.assertEqual(task_func(3), 7)\n"
        "        self.assertEqual(task_func(0), 1)\n"
    )
    ok, note = grade_bigcodebench_solution(code, test_code)
    assert ok is True and note == "passed"

    bad_ok, bad_note = grade_bigcodebench_solution("def task_func(x): return -1", test_code)
    assert bad_ok is False and "rc=" in bad_note


@pytest.mark.parametrize("device", _devices())
def test_run_sdl_live_bench_all_modes_and_uuid_needle_continuity(device: str, tmp_path: Path) -> None:
    """End-to-end self-built run across fixed_k4/k2/k1, sdl_hybrid_v1 (mode_c_k2 & mode_b),
    sdl_full_bidir (JuDi SVB & SBOK), + UUID needle-in-K=1-gap continuity proof.
    """
    model = _build_mini_52l_model(device=device, dtype=torch.float32, seed=5202)
    tok = _MockDory2Tokenizer()
    special_ids = resolve_special_token_ids(tok, fallback_eos=2)
    assert 90 in special_ids.think_open_ids and 91 in special_ids.think_close_ids

    # Save a calibrated probe checkpoint for sdl_full_bidir
    probe = Rank32DualTapTriggerProbe(hidden_size=32).to(device)
    ds_mini = collect_self_built_oracle_dataset(
        model,
        [[90, 10, 15, 91, 20]],
        rollout_tokens_per_prompt=6,
        eos_token_id=2,
        store_dtype=torch.float32,
    )
    crc = calibrate_comp_crc(probe, ds_mini, alpha=0.015, device=device)
    probe_ckpt = save_sdl_probe_checkpoint(tmp_path / "mini_probe.pt", probe, crc)

    # 1. Full benchmark suite with Mode C Deep-Anchor K=2 + JuDi SVB
    tasks = [
        {"task_id": "Mini/1", "prompt": "<think> solve problem one </think> answer ."},
        {"task_id": "Mini/2", "prompt": "<think> write function two </think> code ."},
    ]
    report = run_benchmark_suite(
        model,
        tok,
        modes=("fixed_k4", "fixed_k2", "fixed_k1", "sdl_hybrid_v1", "sdl_full_bidir"),
        tasks=tasks,
        hybrid_post_think="mode_c_k2",
        probe_ckpt=probe_ckpt,
        bidir_verifier="judi",
        run_needle_check=True,
        grade_code=False,
        debug_step_limit=10,
    )

    # Verify UUID needle-in-K=1-gap continuity (< 1e-5 FP32 parity vs native K=4, vs naive skip error!)
    needle = report["uuid_needle_continuity"]
    assert needle["sdl_max_ssm_err"] < 1e-5, f"UUID needle SSM err {needle['sdl_max_ssm_err']:.3e}"
    assert needle["sdl_max_kv_err"] < 1e-5, f"UUID needle KV err {needle['sdl_max_kv_err']:.3e}"
    assert needle["sdl_max_logit_err"] < 1e-5, f"UUID needle logit err {needle['sdl_max_logit_err']:.3e}"
    assert needle["sdl_vs_native_k4_greedy_match"] is True
    assert needle["prelude_recompute_count"] == 0
    assert needle["naive_skip_max_ssm_err"] > 1e-3

    # Verify all 5 modes ran cleanly with zero NaNs and valid lambda / speedup receipts
    for m in ("fixed_k4", "fixed_k2", "fixed_k1", "sdl_hybrid_v1", "sdl_full_bidir"):
        md = report["modes"][m]
        assert md["nan_count"] == 0
        assert md["n_tasks"] == 2
        assert md["total_generated_tokens"] > 0
        assert md["length_ratio_lambda"] > 0.0
        assert md["wall_speedup_vs_k4"] > 0.0
    assert report["modes"]["fixed_k4"]["mean_effective_k"] == 4.0
    assert report["modes"]["fixed_k2"]["mean_effective_k"] == 2.0
    assert report["modes"]["fixed_k1"]["mean_effective_k"] == 1.0

    # Verify JSON serialization cleanly
    serialized = json.dumps(report)
    assert len(serialized) > 200

    # 2. Also verify sdl_hybrid_v1 with Mode B (a=4 + 3-tok grace) and sdl_full_bidir with SBOK verifier
    engine = SDLEngine(model, use_triton_wy=False)
    p_ids = [90, 12, 18, 91, 22, 24]
    g_mb = generate_self_built_sdl(
        engine,
        p_ids,
        mode="sdl_hybrid_v1",
        special_ids=special_ids,
        tokenizer=tok,
        hybrid_post_think="mode_b",
        debug_step_limit=8,
    )
    assert g_mb.nan_count == 0 and g_mb.prelude_recompute_count == 0 and g_mb.generated_tokens > 0

    g_sbok = generate_self_built_sdl(
        engine,
        p_ids,
        mode="sdl_full_bidir",
        special_ids=special_ids,
        tokenizer=tok,
        hybrid_post_think="mode_b",
        probe=probe,
        bidir_verifier="sbok",
        debug_step_limit=8,
    )
    assert g_sbok.nan_count == 0 and g_sbok.prelude_recompute_count == 0 and g_sbok.generated_tokens > 0
