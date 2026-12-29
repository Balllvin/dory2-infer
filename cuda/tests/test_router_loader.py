#!/usr/bin/env python3
"""Unit tests for standalone `cuda/python/router_loader.py` (Router v3 CORN + legacy Router v2 EMA)."""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

CUDA_DIR = Path(__file__).resolve().parents[1]
if str(CUDA_DIR / "python") not in sys.path:
    sys.path.insert(0, str(CUDA_DIR / "python"))

from router_loader import (  # noqa: E402
    CORNMultiScaleRouterV3,
    D2RT_DTYPE_F16,
    D2RT_MAGIC,
    D2RT_V3_HEADER_FMT,
    D2RT_VERSION_V3,
    DEFAULT_HARD_PIN_CTX,
    UnifiedDory2Router,
    _D2RT_V3_TENSOR_ORDER,
    crc32c,
    load_unified_router,
    route_prelude_h13,
)
from router_v2_ref import ContextEMADory2Router  # noqa: E402


def _pack_d2rt_v3_fp16(model: CORNMultiScaleRouterV3, out_path: Path, cal: dict[str, Any]) -> None:
    sd = model.state_dict()
    norm_w = model.norm_weight.detach().float().cpu().numpy()
    tensors = {"norm_weight": norm_w}
    for k in _D2RT_V3_TENSOR_ORDER:
        if k != "norm_weight":
            tensors[k] = sd[k].detach().float().cpu().numpy()
    payload = b"".join(tensors[k].astype(np.float16).tobytes() for k in _D2RT_V3_TENSOR_ORDER)
    b1, b2 = cal["beta_head1"], cal["beta_head2"]
    st = cal["strata"]
    hdr = struct.pack(
        D2RT_V3_HEADER_FMT,
        D2RT_MAGIC,
        D2RT_VERSION_V3,
        int(model.hidden_size),
        int(model.rank),
        int(model.bottleneck_dim),
        4,
        int(model.meta_dim),
        D2RT_DTYPE_F16,
        DEFAULT_HARD_PIN_CTX,
        float(model.rms_norm_eps),
        float(b1["a"]),
        float(b1["b"]),
        float(b1["c"]),
        float(b2["a"]),
        float(b2["b"]),
        float(b2["c"]),
        float(st["hard_code"]["t_1"]),
        float(st["hard_code"]["t_4"]),
        float(st["multi_turn_terminal"]["t_1"]),
        float(st["multi_turn_terminal"]["t_4"]),
        float(st["general"]["t_1"]),
        float(st["general"]["t_4"]),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        crc32c(payload),
    )
    assert len(hdr) == 128
    out_path.write_bytes(hdr + payload)


def test_unified_loader_auto_detects_v3_corn_pt_and_d2rt(tmp_path: Path) -> None:
    torch.manual_seed(7)
    d_model, rank = 64, 32
    m = CORNMultiScaleRouterV3(hidden_size=d_model, rank=rank, dropout=0.0, meta_dropout=0.0).eval()
    cal = {
        "beta_head1": {"a": 1.2, "b": 0.9, "c": -0.1},
        "beta_head2": {"a": 1.0, "b": 1.1, "c": 0.05},
        "global": {"t_1": 0.50, "t_4": 0.35},
        "strata": {
            "hard_code": {"t_1": 0.45, "t_4": 0.30},
            "multi_turn_terminal": {"t_1": 0.40, "t_4": 0.25},
            "general": {"t_1": 0.60, "t_4": 0.40},
        },
    }
    pt_path = tmp_path / "router_v3_corn.pt"
    torch.save(
        {
            "format": "dory2_router_v3_corn_v1",
            "state_dict": m.state_dict(),
            "d_model": d_model,
            "rank": rank,
            "bottleneck_dim": rank,
            "meta_dim": 6,
            "calibration": cal,
        },
        str(pt_path),
    )
    d2rt_path = tmp_path / "router_v3_corn.d2rt"
    _pack_d2rt_v3_fp16(m, d2rt_path, cal)

    r_pt = load_unified_router(pt_path, device="cpu")
    r_bin = load_unified_router(d2rt_path, device="cpu")
    assert r_pt.version == "v3_corn" and r_bin.version == "v3_corn"

    h = torch.randn((48, d_model), dtype=torch.float32)
    k_pt, info_pt = route_prelude_h13(r_pt, h, prompt_len=48, turn_meta={"turn_idx": 0}, stratum="hard_code")
    k_bin, info_bin = route_prelude_h13(r_bin, h, prompt_len=48, turn_meta={"turn_idx": 0}, stratum="hard_code")
    assert k_pt in (1, 2, 4) and k_pt == k_bin
    assert abs(info_pt["cal_p1"] - info_bin["cal_p1"]) < 2e-3
    assert abs(info_pt["cal_p2"] - info_bin["cal_p2"]) < 2e-3
    assert info_pt["t_1"] == 0.45 and info_pt["t_4"] == 0.30

    with torch.no_grad():
        r_pt.model.skip_proj.bias.fill_(-8.0)
        r_pt.model.mlp_out.weight.zero_()
    k_easy, info_easy = r_pt.route_prelude_h13(h, prompt_len=48, turn_meta={}, stratum="general")
    assert k_easy == 1 and info_easy["pin_reason"] == "none"
    k_err, info_err = r_pt.route_prelude_h13(
        h, prompt_len=48, turn_meta={"is_post_tool_error": True}, stratum="multi_turn_terminal"
    )
    assert k_err == 2 and info_err["pin_reason"] == "safety_floor_tool_error_or_retry_k2"

    k_pin, info_pin = r_pt.route_prelude_h13(h, prompt_len=32768, turn_meta={}, stratum="general")
    assert k_pin == 4 and info_pin["pin_reason"] == "hard_pin_long_context_32k_k4"

    k_cmp, info_cmp = r_pt.route_prelude_h13(
        h, prompt_len=64, turn_meta={"prompt_text": "Please produce <compaction_brief>"}, stratum="general"
    )
    assert k_cmp == 4 and info_cmp["pin_reason"] == "hard_pin_compaction_k4"


def test_unified_loader_auto_detects_legacy_v2_pt(tmp_path: Path) -> None:
    torch.manual_seed(11)
    d_model, rank = 64, 16
    r_v2 = ContextEMADory2Router(hidden_size=d_model, k_values=(1, 2, 4), rank=rank, alpha_ema=0.15, dropout=0.0).eval()
    pt_path = tmp_path / "router_v2_3way.pt"
    torch.save({"state_dict": r_v2.state_dict(), "alpha_ema": 0.15, "tau_12": 1.60, "tau_24": 2.80}, str(pt_path))

    loader = UnifiedDory2Router.from_checkpoint(pt_path, device="cpu")
    assert loader.version == "v2_ema"
    assert loader.tau_12 == 1.60 and loader.tau_24 == 2.80

    h = torch.randn((40, d_model), dtype=torch.float32)
    k, info = loader.route_prelude_h13(h, prompt_len=40)
    assert k in (1, 2, 4)
    assert info["router_version"] == "v2_ema"
    assert 1.0 <= info["s_prompt"] <= 4.0

    k_pin, info_pin = loader.route_prelude_h13(h, prompt_len=32768)
    assert k_pin == 4 and info_pin["pin_reason"] == "hard_pin_long_context_32k_k4"
