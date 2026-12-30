#!/usr/bin/env python3
"""Batched SDL Engine (B > 1 Single-Sweep Mixed-Depth CDB) + .d2sp Binary Probe + Multi-Alpha CompCRC Suite.

Verifies:
  1. Castagnoli CRC32C (RFC 3720 vector) + compact zero-pickle `.d2sp` binary export/load
     (FP32 bit-exact ~801.7 KiB, FP16 ~400.9 KiB at H=3072, strict CRC32C tamper rejection).
  2. Incremental `--resume-dataset` wave collection parity (`.pt` and `.partial.pt`) +
     multi-alpha CompCRC Pareto sweep (`0.03..0.12`) + single-checkpoint `.pt` + `.d2sp` export.
  3. `BatchedSDLEngine` (`B=4` unequal prompt lengths, mixed depths `{4, 2, 1, 1}`, independent
     mid-generation `1->4` / `2->4` Anchor-Read-Only WY escalations, `Mode C (0,3)->(0,1)` &
     `Mode B a=4 + 3-tok grace` de-escalations, and dynamic in-place EOS `slice_cache` removal)
     matching 4 independent solo `B=1` `SDLEngine` runs on CPU FP32 and CUDA FP32/BF16!
  4. Batched `Rank32DualTapTriggerProbe` + per-stream `StructuralFSM` + `AsymmetricHysteresisController`
     (`step_triggers`) AND real batched throughput speedup vs uniform `K=4`!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
import torch
import torch.nn as nn

CUDA_DIR = Path(__file__).resolve().parents[1]
if str(CUDA_DIR / "python") not in sys.path:
    sys.path.insert(0, str(CUDA_DIR / "python"))

import dory2_torch as d2t
from sdl_engine import (
    AsymmetricHysteresisController,
    BatchedSDLEngine,
    Rank32DualTapTriggerProbe,
    SDLEngine,
    StructuralFSM,
    build_mini_dory2_52l_config,
)
from train_sdl_probe import (
    CompCRCResult,
    D2SP_HEADER_SIZE,
    OracleLabelConfig,
    SDLProbeDataset,
    collect_self_built_oracle_dataset,
    crc32c,
    export_d2sp,
    format_comp_crc_pareto_table,
    load_d2sp,
    load_sdl_probe_checkpoint,
    main as train_probe_main,
    select_comp_crc_operating_point,
    sweep_comp_crc_alphas,
    train_trigger_probe,
)


def _build_mini_dory2(
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 2026,
    hidden_size: int = 64,
    vocab_size: int = 128,
    init_std: float = 0.02,
) -> d2t.Dory2ForCausalLM:
    torch.manual_seed(seed)
    cfg = build_mini_dory2_52l_config(hidden_size=hidden_size, vocab_size=vocab_size)
    model = d2t.Dory2ForCausalLM(cfg, use_triton_gdp=(str(device).startswith("cuda")))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=init_std)
            elif "norm" in name or "gamma" in name:
                p.fill_(1.0)
            elif "A_log" in name:
                p.uniform_(-1.5, -0.2)
            elif "dt_bias" in name:
                p.uniform_(-0.5, 0.5)
            else:
                p.zero_()
    model.to(device=device, dtype=dtype)
    model.eval()
    return model


# =============================================================================
# 1. Castagnoli CRC32C & Compact Zero-Pickle `.d2sp` Binary Probe Format
# =============================================================================

def test_crc32c_and_d2sp_binary_export_load_fp32_fp16_tamper(tmp_path: Path) -> None:
    # RFC 3720 standard Castagnoli CRC32C test vector
    assert crc32c(b"123456789") == 0xE3069283
    assert crc32c(b"") == 0x00000000

    # Full 4B production hidden size (H=3072 -> 205,218 params)
    torch.manual_seed(7)
    probe = Rank32DualTapTriggerProbe(hidden_size=3072, rank=32, mlp_hidden=32, eps=1e-5)
    assert probe.num_parameters() == 205_218

    crc_res = CompCRCResult(
        tau_1=0.625,
        tau_2=0.450,
        alpha=0.05,
        n_cal_sequences=50,
        empirical_risk=0.021,
        crc_upper_bound=0.0402,
        certified=True,
        escalation_rate_gt1=0.42,
        escalation_rate_eq4=0.18,
    )
    assert abs(crc_res.est_mean_k - (1.0 + 0.42 + 2.0 * 0.18)) < 1e-9

    # FP32 export: exact size = 64 + 205218 * 4 = 820,936 B (~801.7 KiB), bit-exact reload
    p_fp32 = export_d2sp(tmp_path / "probe_fp32.d2sp", probe, crc_res, dtype="fp32")
    assert p_fp32.stat().st_size == D2SP_HEADER_SIZE + 205_218 * 4
    assert p_fp32.stat().st_size == 820_936

    loaded_fp32, meta_fp32 = load_d2sp(p_fp32, device="cpu")
    assert meta_fp32["dtype"] == "fp32"
    assert abs(meta_fp32["thresholds"]["tau_1"] - 0.625) < 1e-6
    assert abs(meta_fp32["thresholds"]["tau_2"] - 0.450) < 1e-6
    assert meta_fp32["comp_crc"]["certified"] is True

    h13 = torch.randn(4, 3072, dtype=torch.float32)
    h37 = torch.randn(4, 3072, dtype=torch.float32)
    sc = torch.randn(4, 10, dtype=torch.float32)
    p1_ref, p4_ref = probe(h13, h37, sc)
    p1_32, p4_32 = loaded_fp32(h13, h37, sc)
    assert float((p1_ref - p1_32).abs().max().item()) == 0.0
    assert float((p4_ref - p4_32).abs().max().item()) == 0.0

    # Auto-dispatch via load_sdl_probe_checkpoint
    loaded_auto, meta_auto = load_sdl_probe_checkpoint(p_fp32, device="cpu")
    p1_a, p4_a = loaded_auto(h13, h37, sc)
    assert float((p1_ref - p1_a).abs().max().item()) == 0.0
    assert meta_auto["crc32c_payload"] == meta_fp32["crc32c_payload"]

    # FP16 export: exact size = 64 + 205218 * 2 = 410,500 B (~400.9 KiB), < 1e-3 diff
    p_fp16 = export_d2sp(tmp_path / "probe_fp16.d2sp", probe, crc_res, dtype="fp16")
    assert p_fp16.stat().st_size == D2SP_HEADER_SIZE + 205_218 * 2
    assert p_fp16.stat().st_size == 410_500

    loaded_fp16, meta_fp16 = load_d2sp(p_fp16, device="cpu")
    assert meta_fp16["dtype"] == "fp16"
    p1_16, p4_16 = loaded_fp16(h13, h37, sc)
    assert float((p1_ref - p1_16).abs().max().item()) < 2e-3
    assert float((p4_ref - p4_16).abs().max().item()) < 2e-3

    # Strict CRC32C tamper rejection: 1-bit flip in header AND 1-bit flip in payload
    raw_bytes = bytearray(p_fp32.read_bytes())
    hdr_tampered = tmp_path / "hdr_bad.d2sp"
    raw_hdr = bytearray(raw_bytes)
    raw_hdr[36] ^= 0x01  # flip bit inside tau_1
    hdr_tampered.write_bytes(bytes(raw_hdr))
    with pytest.raises(ValueError, match="header CRC32C mismatch"):
        load_d2sp(hdr_tampered)

    pay_tampered = tmp_path / "pay_bad.d2sp"
    raw_pay = bytearray(raw_bytes)
    raw_pay[D2SP_HEADER_SIZE + 123] ^= 0x80  # flip bit in payload
    pay_tampered.write_bytes(bytes(raw_pay))
    with pytest.raises(ValueError, match="payload CRC32C mismatch"):
        load_d2sp(pay_tampered)


# =============================================================================
# 2. Incremental `--resume-dataset` Wave Collection & Multi-Alpha CompCRC Sweep
# =============================================================================

def test_resume_dataset_waves_and_multi_alpha_comp_crc_cli(tmp_path: Path) -> None:
    model = _build_mini_dory2(device="cpu", dtype=torch.float32, seed=99)
    prompts = [
        [5, 11, 17, 23, 29, 31],
        [7, 13, 19, 37, 41, 43, 47],
        [9, 15, 21, 53, 59],
        [12, 18, 24, 61, 67, 71],
        [14, 20, 26, 73, 79],
        [16, 22, 28, 83, 89, 97],
    ]
    lbl_cfg = OracleLabelConfig(viterbi_d_min=4)

    # Single-shot reference over all 6 prompts
    ds_ref = collect_self_built_oracle_dataset(
        model,
        prompts,
        rollout_tokens_per_prompt=10,
        label_cfg=lbl_cfg,
        store_dtype=torch.float32,
        batch_size=2,
    )

    # Wave 1: collect first 3 prompts and save finalized `.pt`
    w1_path = tmp_path / "wave1.pt"
    ds_w1 = collect_self_built_oracle_dataset(
        model,
        prompts[:3],
        rollout_tokens_per_prompt=10,
        label_cfg=lbl_cfg,
        store_dtype=torch.float32,
        batch_size=2,
        partial_ckpt_path=tmp_path / "wave1.pt.partial.pt",
    )
    ds_w1.save(w1_path)
    assert sorted(int(x) for x in torch.unique(ds_w1.seq_ids).tolist()) == [0, 1, 2]

    # Wave 2: resume from Wave 1 `.pt` for all 6 prompts (only prompts 3, 4, 5 are executed!)
    ds_w2 = collect_self_built_oracle_dataset(
        model,
        prompts,
        rollout_tokens_per_prompt=10,
        label_cfg=lbl_cfg,
        store_dtype=torch.float32,
        batch_size=2,
        resume_dataset_path=w1_path,
        partial_ckpt_path=tmp_path / "wave2.pt.partial.pt",
    )
    assert len(ds_w2) == len(ds_ref)
    assert torch.equal(ds_w2.seq_ids, ds_ref.seq_ids)
    assert torch.allclose(ds_w2.scalars, ds_ref.scalars, atol=1e-6)
    assert torch.equal(ds_w2.y_gt1, ds_ref.y_gt1)
    assert torch.equal(ds_w2.y_eq4, ds_ref.y_eq4)

    # Wave 3 (no-op resume when all 6 already done via `.partial.pt`)
    ds_w3 = collect_self_built_oracle_dataset(
        model,
        prompts,
        rollout_tokens_per_prompt=10,
        label_cfg=lbl_cfg,
        store_dtype=torch.float32,
        resume_dataset_path=tmp_path / "wave2.pt.partial.pt",
    )
    assert len(ds_w3) == len(ds_ref)
    assert torch.equal(ds_w3.seq_ids, ds_ref.seq_ids)

    # Also verify SDLProbeDataset.merge deduplication
    ds_merged = SDLProbeDataset.merge([ds_w1, ds_w2])
    assert len(ds_merged) == len(ds_ref)
    assert torch.equal(ds_merged.seq_ids, ds_ref.seq_ids)

    # Multi-alpha CompCRC Pareto sweep + single-checkpoint CLI export (`.pt` + `.d2sp`)
    ds_full_path = tmp_path / "oracle_full.pt"
    ds_w2.save(ds_full_path)

    out_pt = tmp_path / "sdl_trigger_probe.pt"
    out_d2sp = tmp_path / "sdl_trigger_probe.d2sp"
    rc = train_probe_main(
        [
            "--dataset-in", str(ds_full_path),
            "--out-ckpt", str(out_pt),
            "--out-d2sp", str(out_d2sp),
            "--d2sp-dtype", "fp32",
            "--epochs", "10",
            "--batch-size", "16",
            "--alphas", "0.03,0.05,0.08,0.10,0.12",
            "--select-alpha", "0.08",
            "--cal-frac", "0.5",
            "--device", "cpu",
        ]
    )
    assert rc == 0
    assert out_pt.is_file()
    assert out_d2sp.is_file()

    p_pt, m_pt = load_sdl_probe_checkpoint(out_pt, device="cpu")
    p_bin, m_bin = load_d2sp(out_d2sp, device="cpu")
    assert abs(m_pt["thresholds"]["tau_1"] - m_bin["thresholds"]["tau_1"]) < 1e-6
    assert abs(m_pt["thresholds"]["tau_2"] - m_bin["thresholds"]["tau_2"]) < 1e-6
    assert len(m_pt["comp_crc_sweep"]) == 5

    # Verify Pareto monotonicity & formatting directly
    train_res = train_trigger_probe(ds_w2.slice_by_seq_ids([0, 1, 2]), epochs=8, batch_size=16, device="cpu")
    sweep = sweep_comp_crc_alphas(
        train_res.probe,
        ds_w2.slice_by_seq_ids([3, 4, 5]),
        alphas=(0.03, 0.05, 0.08, 0.10, 0.12),
        device="cpu",
    )
    table = format_comp_crc_pareto_table(sweep)
    assert "est_mean_k" in table and "0.030" in table and "0.120" in table
    for r in sweep:
        assert r.tau_2 <= r.tau_1 + 1e-9
        assert abs(r.est_mean_k - (1.0 + r.escalation_rate_gt1 + 2.0 * r.escalation_rate_eq4)) < 1e-9
    chosen = select_comp_crc_operating_point(sweep)
    assert chosen in sweep
    for k_name, v_pt in p_pt.state_dict().items():
        assert torch.equal(v_pt, p_bin.state_dict()[k_name])


# =============================================================================
# 3. BatchedSDLEngine (B=4 Mixed Depths + Mid-Gen Switches + EOS) vs Solo B=1
# =============================================================================

_PARITY_PARAMS = [("cpu", torch.float32, False)]
if torch.cuda.is_available():
    _PARITY_PARAMS.append(("cuda", torch.float32, False))
    _PARITY_PARAMS.append(("cuda", torch.float16, False))
    _PARITY_PARAMS.append(("cuda", torch.bfloat16, True))


@pytest.mark.parametrize("device,dtype,equal_len", _PARITY_PARAMS)
def test_batched_sdl_mixed_depth_parity_vs_solo_with_switches_and_eos(
    device: str, dtype: torch.dtype, equal_len: bool
) -> None:
    """Prove `BatchedSDLEngine` (`B=4` mixed depths `{4, 2, 1, 1}`, independent mid-generation
    `1->4` / `2->4` escalations, `Mode C (0,3)->(0,1)` and `Mode B a=4 + 3-tok grace`
    de-escalations, and dynamic EOS `slice_cache` removal) matches 4 independent solo `B=1`
    `SDLEngine` instances with 100% greedy token equality and `< 1e-4` (FP32) / `< 1e-3`
    (CUDA FP16 unequal-len & CUDA BF16 bit-exact equal-len) max logit error across every step!
    """
    model = _build_mini_dory2(device=device, dtype=dtype, seed=31415, hidden_size=64, vocab_size=128)
    batched = BatchedSDLEngine(model, m_wy=16, ring_capacity=256)
    solo = SDLEngine(model, m_wy=16, ring_capacity=256)

    if equal_len:
        specs = {
            "s0_k4_mc": ([3, 14, 15, 9, 26, 53, 58, 97, 93, 23, 84, 62, 64, 33, 83, 27], 4, "mode_c_k2"),
            "s1_k2_mc": ([11, 22, 33, 44, 55, 66, 77, 88, 99, 10, 20, 30, 40, 50, 60, 70], 2, "mode_c_k2"),
            "s2_k1_mb": ([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], 1, "mode_b"),
            "s3_k1_dt": ([42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27], 1, "dual_track_k1"),
        }
    else:
        # Unequal prompt lengths + mixed initial depths {4, 2, 1, 1}
        specs = {
            "s0_k4_mc": ([3, 14, 15, 9, 26, 53, 58, 97, 93, 23, 84, 62, 64, 33, 83, 27, 95], 4, "mode_c_k2"),
            "s1_k2_mc": ([11, 22, 33, 44, 55, 66, 77, 88, 99, 10, 20], 2, "mode_c_k2"),
            "s2_k1_mb": ([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27], 1, "mode_b"),
            "s3_k1_dt": ([42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29], 1, "dual_track_k1"),
        }

    solo_reqs = {}
    cur_tok_b: dict[str, int] = {}
    cur_tok_s: dict[str, int] = {}

    for rid, (pids, init_k, dmode) in specs.items():
        _, lb0 = batched.prefill_stream(rid, pids, initial_k=init_k, deesc_mode=dmode)
        sr, ls0 = solo.prefill(rid, pids, initial_k=init_k, deesc_mode=dmode)
        solo_reqs[rid] = sr
        assert float((lb0.float() - ls0.float()).abs().max().item()) == 0.0
        cur_tok_b[rid] = int(torch.argmax(lb0, dim=-1).item())
        cur_tok_s[rid] = int(torch.argmax(ls0, dim=-1).item())

    tol = 1e-4 if dtype == torch.float32 else 1e-3
    max_logit_err = 0.0
    total_checked_steps = 0
    active_ids = list(specs.keys())

    for step in range(18):
        # Single-sweep batched decode step
        logits_b, diag_b, b_diag = batched.step_batch(
            {rid: cur_tok_b[rid] for rid in active_ids},
            enable_mode_b_fallback=False,
            enable_maintenance_flush=False,
        )

        # Steady-state cache reuse checks (no unnecessary rebuild!)
        if step in (1, 2, 3):
            assert b_diag["rebuilt_cache"] is False
            assert b_diag["ks_sorted"] == [4, 2, 1, 1]
            assert b_diag["m_t_schedule"] == [4, 2, 1, 1]
            assert b_diag["core_stream_passes"] == 8
            assert b_diag["uniform_k4_passes"] == 16

        # Independent solo B=1 decode steps + strict parity assertions
        for rid in active_ids:
            ls, diag_s = solo.step_token(
                solo_reqs[rid],
                cur_tok_s[rid],
                enable_mode_b_fallback=False,
                enable_maintenance_flush=False,
            )
            lb = logits_b[rid]
            err = float((lb.float() - ls.float()).abs().max().item())
            max_logit_err = max(max_logit_err, err)
            assert err < tol, f"step={step} rid={rid} logit diff {err:.3e} >= {tol}"
            tb = int(torch.argmax(lb, dim=-1).item())
            ts = int(torch.argmax(ls, dim=-1).item())
            assert tb == ts, f"step={step} rid={rid} greedy token mismatch: batched={tb} vs solo={ts}"
            assert diag_b[rid]["active_k"] == diag_s["active_k"]
            assert diag_b[rid]["grace_completed_deesc"] == diag_s["grace_completed_deesc"]
            cur_tok_b[rid] = tb
            cur_tok_s[rid] = ts
            total_checked_steps += 1

        # Scheduled mid-generation per-stream escalations, de-escalations & EOS removals
        if step == 3:
            # s2 escalates 1 -> 4 (exact WY backfill from h13_ring); s0 de-escalates 4 -> 2 Mode C (0,3)->(0,1)
            r_b2 = batched.escalate_stream("s2_k1_mb", target_k=4)
            r_s2 = solo.backfill_upward(solo_reqs["s2_k1_mb"], target_k=4)
            assert r_b2["backfilled_tokens"] == r_s2["backfilled_tokens"] == len(specs["s2_k1_mb"][0]) + 4
            assert r_b2["prelude_recomputed"] is False

            d_b0 = batched.deescalate_stream("s0_k4_mc", after_think_close=False, force_immediate=True)
            d_s0 = solo.deescalate(solo_reqs["s0_k4_mc"], after_think_close=False, force_immediate=True)
            assert d_b0["mode"] == d_s0["mode"] == "mode_c_k2"
            assert d_b0["source_slots"] == (0, 3)

        elif step == 6:
            # s1 escalates 2 -> 4; s2 requests Mode B a=4 + 3-tok conv1d grace; s3 exits via EOS!
            r_b1 = batched.escalate_stream("s1_k2_mc", target_k=4)
            r_s1 = solo.backfill_upward(solo_reqs["s1_k2_mc"], target_k=4)
            assert r_b1["backfilled_tokens"] == r_s1["backfilled_tokens"] > 0

            g_b2 = batched.deescalate_stream("s2_k1_mb", after_think_close=True, force_immediate=False)
            g_s2 = solo.deescalate(solo_reqs["s2_k1_mb"], after_think_close=True, force_immediate=False)
            assert g_b2["deescalated"] is False and g_b2["grace_tokens_remaining"] == 3
            assert g_s2["deescalated"] is False and g_s2["grace_tokens_remaining"] == 3

            # Dynamic EOS removal of s3
            batched.remove_stream("s3_k1_dt")
            active_ids.remove("s3_k1_dt")

        elif step == 10:
            # Verify s2 completed its 3-token conv1d grace automatically on step 9 and is now at K=1 Mode B!
            assert batched.active_depths["s2_k1_mb"] == 1
            assert solo_reqs["s2_k1_mb"].active_k == 1
            assert batched.get_request("s2_k1_mb").mode_b_active is True

            # Dynamic EOS removal of s1 (the ONLY remaining K=4 stream -> in-place slice_cache reclaims t=2,3!)
            prev_rebuilds = batched.cache_rebuild_count
            batched.remove_stream("s1_k2_mc")
            active_ids.remove("s1_k2_mc")
            assert batched._batched_cache is not None
            assert all(t < 2 for (_, t) in batched._batched_cache["gdp"].keys())
            assert batched.cache_rebuild_count == prev_rebuilds  # zero restack!

        elif step == 13:
            # s0 re-escalates 2 -> 4 from Mode C Deep-Anchor K=2 back into exact K=4!
            r_b0 = batched.escalate_stream("s0_k4_mc", target_k=4)
            r_s0 = solo.backfill_upward(solo_reqs["s0_k4_mc"], target_k=4)
            assert r_b0["backfilled_tokens"] == r_s0["backfilled_tokens"] == 10
            assert batched.active_depths["s0_k4_mc"] == 4

    assert total_checked_steps == 4 * 7 + 3 * 4 + 2 * 7  # 54 stream-token parity checks
    assert max_logit_err < tol
    assert batched.total_core_stream_passes < batched.total_uniform_k4_passes
    print(
        f" [parity {device}/{dtype} equal_len={equal_len}] max_logit_err={max_logit_err:.3e} "
        f"checked={total_checked_steps} core_passes={batched.total_core_stream_passes}/{batched.total_uniform_k4_passes}",
        flush=True,
    )


# =============================================================================
# 4. Probe-Driven Batched Triggers & Mixed-Depth Throughput vs Uniform K=4
# =============================================================================

def test_batched_sdl_probe_triggers_and_throughput_vs_uniform_k4() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = _build_mini_dory2(device=device, dtype=dtype, seed=777, hidden_size=64, vocab_size=128)

    # Part A: Batched probe + per-stream FSM + Hysteresis (`step_triggers`)
    # Craft deterministic probe biased to output high p_gt1/p_eq4 when FSM flag_1 (in_think) == 1
    # and low p_gt1/p_eq4 when FSM flag_1 == 0!
    probe = Rank32DualTapTriggerProbe(hidden_size=64, rank=16, mlp_hidden=16).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        for p in probe.parameters():
            p.zero_()
        probe.norm_h13_weight.fill_(1.0)
        probe.norm_h37_weight.fill_(1.0)
        # Scalar index 8 is fsm_flag_1 (in_think) -> input feature index 2*16 + 8 = 40
        probe.mlp[0].weight[0, 40] = 6.0
        probe.mlp[0].bias[0] = -2.0
        probe.mlp[2].weight[:, 0] = 4.0
        probe.mlp[2].bias[:] = -3.0
    probe.eval()

    THINK_OPEN, THINK_CLOSE, DOT = 100, 101, 102
    engine = BatchedSDLEngine(model, m_wy=16, ring_capacity=256)

    def _mk_fsm(*, in_think: bool) -> StructuralFSM:
        fsm = StructuralFSM(
            think_open_ids=(THINK_OPEN,),
            think_close_ids=(THINK_CLOSE,),
            closed_delim_ids=(DOT,),
            pin_think_body=False,
            pin_json_only_in_tool_call=True,
            disable_pins_after_think=True,
            allow_think_deesc=True,
        )
        fsm.reset_for_generation(in_think=in_think)
        return fsm

    # Stream A starts at K=1 inside <think> -> probe spikes -> escalates 1 -> 4!
    # Stream B starts at K=4 post-</think> -> probe stays low -> de-escalates 4 -> 2 (Mode C)!
    hyst_a = AsymmetricHysteresisController(d_min=2, tau_up=0.50, esc_confirm=2, tau_down=0.25, allow_k2=True, deesc_floor_k=2)
    hyst_a.reset(initial_k=1)
    hyst_b = AsymmetricHysteresisController(d_min=2, tau_up=0.50, esc_confirm=2, tau_down=0.25, cos_converge_min=-1.0, allow_k2=True, deesc_floor_k=2)
    hyst_b.reset(initial_k=4)

    _, la0 = engine.prefill_stream("a_esc", [1, 2, 3, 4, 5], initial_k=1, deesc_mode="mode_c_k2", fsm=_mk_fsm(in_think=True), hyst=hyst_a)
    _, lb0 = engine.prefill_stream("b_deesc", [6, 7, 8, 9, 10, 11], initial_k=4, deesc_mode="mode_c_k2", fsm=_mk_fsm(in_think=False), hyst=hyst_b)

    cur = {"a_esc": int(torch.argmax(la0, dim=-1).item()), "b_deesc": int(torch.argmax(lb0, dim=-1).item())}
    saw_a_esc = False
    saw_b_deesc = False
    for _ in range(8):
        logits_b, _, _ = engine.step_batch(cur, enable_mode_b_fallback=False, enable_maintenance_flush=False)
        cur = {rid: int(torch.argmax(lg, dim=-1).item()) for rid, lg in logits_b.items()}
        trig = engine.step_triggers(cur, logits_b, probe=probe)
        if trig["a_esc"]["old_k"] < trig["a_esc"]["new_k"]:
            saw_a_esc = True
        if trig["b_deesc"]["old_k"] > trig["b_deesc"]["new_k"]:
            saw_b_deesc = True

    assert saw_a_esc and engine.active_depths["a_esc"] == 4
    assert saw_b_deesc and engine.active_depths["b_deesc"] == 2

    # Part B: Batched Throughput Benchmark — Mixed {4, 2, 1, 1} & {2, 2, 1, 1} vs Uniform {4, 4, 4, 4}
    bench_model = _build_mini_dory2(device=device, dtype=dtype, seed=778, hidden_size=256, vocab_size=256)

    def _bench_batch(depths: list[int], n_steps: int = 16) -> tuple[float, int]:
        eng = BatchedSDLEngine(bench_model, m_wy=16, ring_capacity=256)
        toks: dict[str, int] = {}
        for idx, k in enumerate(depths):
            rid = f"r{idx}"
            _, lg0 = eng.prefill_stream(rid, [10 + idx, 20 + idx, 30 + idx, 40 + idx, 50 + idx, 60 + idx], initial_k=k)
            toks[rid] = int(torch.argmax(lg0, dim=-1).item())
        for _ in range(3):
            lgs, _, _ = eng.step_batch(toks, enable_mode_b_fallback=False, enable_maintenance_flush=False)
            toks = {r: int(torch.argmax(lg, dim=-1).item()) for r, lg in lgs.items()}
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        passes = 0
        for _ in range(n_steps):
            lgs, _, bd = eng.step_batch(toks, enable_mode_b_fallback=False, enable_maintenance_flush=False)
            passes += bd["core_stream_passes"]
            toks = {r: int(torch.argmax(lg, dim=-1).item()) for r, lg in lgs.items()}
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - t0, passes

    t_uniform, p_uniform = _bench_batch([4, 4, 4, 4], n_steps=16)
    t_mixed_4211, p_mixed_4211 = _bench_batch([4, 2, 1, 1], n_steps=16)
    t_mixed_2211, p_mixed_2211 = _bench_batch([2, 2, 1, 1], n_steps=16)
    sp_4211 = t_uniform / max(t_mixed_4211, 1e-9)
    sp_2211 = t_uniform / max(t_mixed_2211, 1e-9)
    print(
        f"\n[BatchedSDL {device}/{dtype} H=256] uniform_k4={t_uniform*1e3:.1f}ms ({p_uniform} passes) | "
        f"mixed_{{4,2,1,1}}={t_mixed_4211*1e3:.1f}ms ({p_mixed_4211} passes, {sp_4211:.2f}x) | "
        f"mixed_{{2,2,1,1}}={t_mixed_2211*1e3:.1f}ms ({p_mixed_2211} passes, {sp_2211:.2f}x)",
        flush=True,
    )
    assert p_mixed_4211 == p_uniform // 2
    assert p_mixed_2211 == (p_uniform * 6) // 16
    assert sp_2211 > 1.35


# =============================================================================
# 5. Anti-Oscillation Hysteresis, Zero-Rebuild Grace Arming & --baseline-json
# =============================================================================

def test_anti_oscillation_hysteresis_fast_grace_and_baseline_json(tmp_path: Path) -> None:
    from run_sdl_live_bench import run_benchmark_suite
    from sdl_engine import FSMDecision

    unpinned = FSMDecision(
        pin_k4=False,
        deesc_armed=True,
        in_think=True,
        in_tool_call=False,
        json_depth=0,
        post_tool_remaining=0,
        think_flush_remaining=0,
        flags_fp32=(0.0, 1.0, 0.0),
    )

    # A. Noisy borderline oscillating signal (alternates 10 low / 10 borderline-high for 200 steps):
    # Legacy (d_min=8, min_dwell_after_esc=None, min_dwell_low=0) oscillates heavily;
    # Upgraded SDL v3 (ema_alpha=0.25, min_dwell_after_esc=28, min_dwell_low=14, stepped_cruise=True,
    # max_backfill_frac=0.10) damps churn dramatically AND steps 4 -> 2 -> 1 cleanly!
    def _sim_controller(hyst: AsymmetricHysteresisController, *, steps: int = 200) -> tuple[int, list[int]]:
        hyst.reset(initial_k=4)
        switches = 0
        ks: list[int] = []
        prev_k = 4
        for i in range(steps):
            # 12-token low / 12-token borderline-high wave
            high = (i // 12) % 2 == 1
            pg1 = 0.80 if high else 0.10
            pq4 = 0.60 if high else 0.05
            dec = hyst.step(p_gt1=pg1, p_eq4=pq4, fsm_decision=unpinned, cos_h37_3_4=1.0)
            if dec.target_k != prev_k:
                switches += 1
                if dec.target_k > prev_k:
                    hyst.record_backfill(12)
                prev_k = dec.target_k
            ks.append(dec.target_k)
        return switches, ks

    legacy = AsymmetricHysteresisController(
        d_min=8, tau_up=0.50, tau_gt1=0.70, allow_k2=True, esc_confirm=2,
        tau_down=0.35, tau_down_gt1=0.45, cos_converge_min=0.0, deesc_floor_k=1,
    )
    v3 = AsymmetricHysteresisController(
        d_min=8, tau_up=0.50, tau_gt1=0.70, allow_k2=True, esc_confirm=2,
        tau_down=0.35, tau_down_gt1=0.45, ema_alpha=0.25, tau_fast_up=0.95,
        min_dwell_after_esc=28, min_dwell_low=14, stepped_cruise=True,
        max_backfill_frac=0.10, cos_converge_min=0.0, deesc_floor_k=1,
    )
    sw_leg, _ = _sim_controller(legacy)
    sw_v3, ks_v3 = _sim_controller(v3)
    assert sw_v3 < sw_leg, f"Expected v3 switches ({sw_v3}) < legacy switches ({sw_leg})"

    # Verify stepped 4 -> 2 -> 1 cruise & 1-step tau_fast_up bypass!
    v3.reset(initial_k=4)
    seen_ks = [4]
    for _ in range(30):
        d = v3.step(p_gt1=0.05, p_eq4=0.02, fsm_decision=unpinned, cos_h37_3_4=1.0)
        if d.target_k != seen_ks[-1]:
            seen_ks.append(d.target_k)
    assert seen_ks == [4, 2, 1], f"Expected stepped 4->2->1 cruise, got {seen_ks}"
    # Immediate 1-step escalation on high-confidence spike >= tau_fast_up (even with dwell < min_dwell_low)
    d_spike = v3.step(p_gt1=0.98, p_eq4=0.97, fsm_decision=unpinned, cos_h37_3_4=1.0)
    assert d_spike.target_k == 4 and d_spike.action == "escalate"

    # B. BatchedSDLEngine fast-path: arming Mode B grace & no-ops MUST NOT rebuild _batched_cache!
    model = _build_mini_dory2(device="cpu", dtype=torch.float32, seed=515, hidden_size=64, vocab_size=128)
    beng = BatchedSDLEngine(model, m_wy=16, ring_capacity=128)
    beng.prefill_stream("r0", [1, 2, 3, 4], initial_k=4, deesc_mode="mode_b")
    beng.prefill_stream("r1", [5, 6, 7, 8], initial_k=1, deesc_mode="mode_b")
    beng.step_batch({"r0": 9, "r1": 10}, enable_mode_b_fallback=False, enable_maintenance_flush=False)
    rebuilds_before = beng.cache_rebuild_count
    # No-op escalate (already K=4), no-op deescalate (already K=1), and arming Mode B grace on r0
    beng.escalate_stream("r0", target_k=4)
    beng.deescalate_stream("r1", after_think_close=True, force_immediate=False)
    g_res = beng.deescalate_stream("r0", after_think_close=True, force_immediate=False)
    assert g_res["deescalated"] is False and g_res["reason"] == "conv1d_grace_window"
    assert beng._batched_cache is not None
    assert beng._cache_dirty is False
    beng.step_batch({"r0": 11, "r1": 12}, enable_mode_b_fallback=False, enable_maintenance_flush=False)
    assert beng.cache_rebuild_count == rebuilds_before

    # C. run_benchmark_suite(--baseline-json) reuses saved fixed_k4 without re-running it & logs telemetry
    class _MiniTok:
        eos_token_id = 2

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [10, 11, 12, 13, 14]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "def f(): return 1"

    base_path = tmp_path / "baseline.json"
    base_path.write_text(
        json.dumps(
            {
                "modes": {
                    "fixed_k4": {
                        "pass_at_1": 0.5,
                        "n_passed": 1,
                        "n_tasks": 2,
                        "total_generated_tokens": 12,
                        "mean_tokens": 6.0,
                        "total_wall_clock_s": 10.0,
                        "mean_effective_k": 4.0,
                        "nan_count": 0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    rep = run_benchmark_suite(
        model,
        _MiniTok(),
        modes=("sdl_hybrid_v1",),
        tasks=[{"task_id": "T/1", "prompt": "hi"}, {"task_id": "T/2", "prompt": "yo"}],
        run_needle_check=False,
        grade_code=False,
        debug_step_limit=4,
        batch_size=2,
        baseline_json=base_path,
    )
    assert "fixed_k4" in rep["modes"] and "sdl_hybrid_v1" in rep["modes"]
    h_rep = rep["modes"]["sdl_hybrid_v1"]
    assert h_rep["wall_speedup_vs_k4"] > 0.0
    assert "cache_rebuilds" in h_rep and h_rep["cache_rebuilds"] >= 1
    assert "backfill_wall_s" in h_rep and "rebuild_wall_s" in h_rep

