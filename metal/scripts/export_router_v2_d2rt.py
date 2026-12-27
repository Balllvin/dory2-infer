#!/usr/bin/env python3
"""Export a PyTorch ContextEMADory2Router checkpoint (.pt) to tiny binary .d2rt format.

Supported payload dtypes:
  - fp16 (default): ~1.22 MB (fits in L2 cache, < 1e-4 parity vs PyTorch FP32)
  - q8:             ~632 KB (per-row symmetric INT8 on down_proj & skip_proj, FP16 on small layers)
  - fp32:           ~2.44 MB (exact FP32)

Binary layout (little-endian):
  [0..79]   80-byte dory2_d2rt_header_t:
              char     magic[4]             = "D2RT"
              uint32   version              = 1
              uint32   d_model              (e.g. 3072)
              uint32   bottleneck_dim       (e.g. 64)
              uint32   n_classes            (2, 3, or 4)
              uint32   dtype                (0 = FP32, 1 = FP16, 2 = Q8)
              float32  ema_alpha            (e.g. 0.15)
              float32  rms_norm_eps         (1e-5)
              float32  layer_norm_eps       (1e-5)
              float32  tau_12               (1.75)
              float32  tau_24               (2.65)
              uint32   tail_window          (32)
              float32  tail_weight          (0.65)
              uint32   hard_pin_ctx_tokens  (32768)
              uint32   allowed_depths[4]    (padded with 0)
              uint32   flags                (0)
              uint32   crc32c               (Castagnoli CRC32C of payload bytes)
  [80..]    Contiguous tensor payload (row-major C order):
              For dtype in {FP32, FP16}, every tensor is stored in that dtype:
                1. norm.weight                [D]
                2. down_proj.weight           [R, 3*D]
                3. down_proj.bias             [R]
                4. bottleneck_norm.weight     [R]
                5. bottleneck_norm.bias       [R]
                6. gate_proj.weight           [R, R]
                7. gate_proj.bias             [R]
                8. out_proj.weight            [C, R]
                9. skip_proj.weight           [C, 3*D]
               10. skip_proj.bias             [C]
               11. load_bias                  [C]
              For dtype == Q8:
                - down_proj.weight is stored as: int8[R, 3*D] followed by float32[R] row scales
                - skip_proj.weight is stored as: int8[C, 3*D] followed by float32[C] row scales
                - all other (small) tensors are stored in float16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

D2RT_MAGIC = b"D2RT"
D2RT_VERSION = 1
D2RT_DTYPE_F32 = 0
D2RT_DTYPE_F16 = 1
D2RT_DTYPE_Q8 = 2

HEADER_FMT = "<4sIIIIIfffffIfI4III"
assert struct.calcsize(HEADER_FMT) == 80


def _make_crc32c_table() -> list[int]:
    poly = 0x82F63B78
    tbl: list[int] = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c >> 1) ^ poly) if (c & 1) else (c >> 1)
        tbl.append(c)
    return tbl


_CRC32C_TBL = _make_crc32c_table()


def crc32c(data: bytes, init: int = 0) -> int:
    crc = (~init) & 0xFFFFFFFF
    tbl = _CRC32C_TBL
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


def _extract_state_dict(ckpt: Any) -> dict[str, torch.Tensor]:
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint type: {type(ckpt).__name__}")
    for key in ("state_dict", "router_state_dict", "router_state"):
        sub = ckpt.get(key)
        if isinstance(sub, dict) and "norm.weight" in sub:
            return sub
    if "norm.weight" in ckpt:
        return ckpt
    raise ValueError(f"Could not locate ContextEMADory2Router state_dict in keys: {list(ckpt.keys())}")


def _extract_meta(ckpt: dict[str, Any], sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    d_model = int(sd["norm.weight"].shape[0])
    rank = int(sd["down_proj.weight"].shape[0])
    feat_dim = int(sd["down_proj.weight"].shape[1])
    if feat_dim != 3 * d_model:
        raise ValueError(f"down_proj.weight shape {tuple(sd['down_proj.weight'].shape)} != ({rank}, {3 * d_model})")
    n_classes = int(sd["out_proj.weight"].shape[0])
    if not (2 <= n_classes <= 4):
        raise ValueError(f"n_classes must be in 2..4, got {n_classes}")

    if "depth_values_long" in sd:
        allowed = [int(x) for x in sd["depth_values_long"].cpu().tolist()]
    elif "depth_values" in sd:
        allowed = [int(round(float(x))) for x in sd["depth_values"].cpu().tolist()]
    elif "allowed_depths" in ckpt:
        allowed = [int(x) for x in ckpt["allowed_depths"]]
    elif "k_values" in ckpt:
        allowed = [int(x) for x in ckpt["k_values"]]
    else:
        raise ValueError("Cannot infer allowed_depths from checkpoint")
    if len(allowed) != n_classes:
        raise ValueError(f"allowed_depths length {len(allowed)} != n_classes {n_classes}")

    alpha_ema = float(ckpt.get("alpha_ema", 0.15))
    return {
        "d_model": d_model,
        "bottleneck_dim": rank,
        "n_classes": n_classes,
        "allowed_depths": allowed,
        "ema_alpha": alpha_ema,
    }


def _pack_q8_rowwise(t: torch.Tensor) -> bytes:
    """Symmetric per-row INT8 quantization: q = round(w / s) in [-127, 127], s = max(|row|) / 127."""
    arr = t.detach().cpu().float().numpy()  # [rows, cols]
    amax = np.max(np.abs(arr), axis=1, keepdims=True)
    scales = np.where(amax > 0.0, amax / 127.0, 1.0).astype("<f4")
    q = np.clip(np.rint(arr / scales), -127.0, 127.0).astype(np.int8)
    return q.tobytes(order="C") + scales.reshape(-1).tobytes(order="C")


def export_checkpoint(
    pt_path: Path,
    out_path: Path,
    *,
    dtype: str = "fp16",
    tau_12: float = 1.75,
    tau_24: float = 2.65,
    tail_window: int = 32,
    tail_weight: float = 0.65,
    hard_pin_ctx_tokens: int = 32768,
    rms_norm_eps: float = 1e-5,
    layer_norm_eps: float = 1e-5,
) -> dict[str, Any]:
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    sd = _extract_state_dict(ckpt)
    meta = _extract_meta(ckpt if isinstance(ckpt, dict) else {}, sd)

    D = meta["d_model"]
    R = meta["bottleneck_dim"]
    C = meta["n_classes"]
    allowed = meta["allowed_depths"]
    alpha_ema = meta["ema_alpha"]

    expected_tensors = [
        ("norm.weight", (D,), False),
        ("down_proj.weight", (R, 3 * D), True),
        ("down_proj.bias", (R,), False),
        ("bottleneck_norm.weight", (R,), False),
        ("bottleneck_norm.bias", (R,), False),
        ("gate_proj.weight", (R, R), False),
        ("gate_proj.bias", (R,), False),
        ("out_proj.weight", (C, R), False),
        ("skip_proj.weight", (C, 3 * D), True),
        ("skip_proj.bias", (C,), False),
        ("load_bias", (C,), False),
    ]

    if dtype == "fp32":
        dtype_code = D2RT_DTYPE_F32
        np_dt = np.dtype("<f4")
    elif dtype == "fp16":
        dtype_code = D2RT_DTYPE_F16
        np_dt = np.dtype("<f2")
    elif dtype == "q8":
        dtype_code = D2RT_DTYPE_Q8
        np_dt = np.dtype("<f2")
    else:
        raise ValueError(f"Unsupported dtype: {dtype!r}")

    chunks: list[bytes] = []
    total_elems = 0
    for name, exp_shape, is_q8_mat in expected_tensors:
        if name not in sd:
            if name == "load_bias":
                t = torch.zeros(exp_shape, dtype=torch.float32)
            else:
                raise KeyError(f"Missing required tensor {name!r} in {pt_path}")
        else:
            t = sd[name].detach().cpu().float().contiguous()
        if tuple(t.shape) != exp_shape:
            raise ValueError(f"Tensor {name!r} shape {tuple(t.shape)} != expected {exp_shape}")
        if not torch.isfinite(t).all():
            raise ValueError(f"Tensor {name!r} contains NaN/Inf")
        total_elems += t.numel()
        if dtype_code == D2RT_DTYPE_Q8 and is_q8_mat:
            chunks.append(_pack_q8_rowwise(t))
        else:
            arr = t.numpy().astype(np_dt, copy=False)
            chunks.append(arr.tobytes(order="C"))

    payload = b"".join(chunks)
    csum = crc32c(payload)
    allowed_pad = (allowed + [0, 0, 0, 0])[:4]

    header = struct.pack(
        HEADER_FMT,
        D2RT_MAGIC,
        D2RT_VERSION,
        D,
        R,
        C,
        dtype_code,
        float(alpha_ema),
        float(rms_norm_eps),
        float(layer_norm_eps),
        float(tau_12),
        float(tau_24),
        int(tail_window),
        float(tail_weight),
        int(hard_pin_ctx_tokens),
        int(allowed_pad[0]),
        int(allowed_pad[1]),
        int(allowed_pad[2]),
        int(allowed_pad[3]),
        0,
        csum,
    )
    assert len(header) == 80

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        f.write(payload)
    tmp_path.replace(out_path)

    sha = hashlib.sha256(header + payload).hexdigest()
    return {
        "input": str(pt_path),
        "output": str(out_path),
        "bytes": len(header) + len(payload),
        "kb": round((len(header) + len(payload)) / 1024.0, 2),
        "elements": total_elems,
        "dtype": dtype,
        "d_model": D,
        "bottleneck_dim": R,
        "n_classes": C,
        "allowed_depths": allowed,
        "ema_alpha": alpha_ema,
        "tau_12": tau_12,
        "tau_24": tau_24,
        "tail_window": tail_window,
        "tail_weight": tail_weight,
        "hard_pin_ctx_tokens": hard_pin_ctx_tokens,
        "crc32c": f"0x{csum:08x}",
        "sha256": sha,
    }


@torch.inference_mode()
def pytorch_reference_score(
    sd: dict[str, torch.Tensor],
    h_in: torch.Tensor,
    *,
    allowed_depths: list[int],
    ema_alpha: float = 0.15,
    rms_norm_eps: float = 1e-5,
    layer_norm_eps: float = 1e-5,
    tail_window: int = 32,
    tail_weight: float = 0.65,
) -> dict[str, Any]:
    """Exact reference forward pass matching ContextEMADory2Router + CompositeTurnDynamicLooper.score_prelude_hidden."""
    x = h_in.float()  # [P, D]
    P, D = x.shape
    r = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + rms_norm_eps)
    h_norm = (x * r) * sd["norm.weight"].float()

    beta = 1.0 - float(ema_alpha)
    h_ema = torch.empty_like(h_norm)
    h_ema[0] = h_norm[0]
    for t in range(1, P):
        h_ema[t] = beta * h_ema[t - 1] + ema_alpha * h_norm[t]
    h_delta = h_norm - h_ema
    feats = torch.cat([h_norm, h_ema, h_delta], dim=-1)  # [P, 3*D]

    down = F.linear(feats, sd["down_proj.weight"].float(), sd["down_proj.bias"].float())
    z = F.layer_norm(
        down,
        (down.shape[-1],),
        weight=sd["bottleneck_norm.weight"].float(),
        bias=sd["bottleneck_norm.bias"].float(),
        eps=layer_norm_eps,
    )
    g = F.linear(z, sd["gate_proj.weight"].float(), sd["gate_proj.bias"].float())
    h_bot = F.silu(z) * torch.sigmoid(g)
    logits = (
        F.linear(feats, sd["skip_proj.weight"].float(), sd["skip_proj.bias"].float())
        + F.linear(h_bot, sd["out_proj.weight"].float(), None)
    ).float()
    probs = F.softmax(logits, dim=-1)
    dvals = torch.tensor([float(k) for k in allowed_depths], dtype=torch.float32)
    exp_k = (probs * dvals).sum(dim=-1)  # [P]

    mean_exp_k = float(exp_k.mean().item())
    tail_n = min(P, int(tail_window))
    tail_slice = exp_k[-tail_n:]
    if tail_n == 1:
        tail_exp_k = float(tail_slice[0].item())
    else:
        w_tail = torch.linspace(0.5, 1.5, tail_n, dtype=torch.float32)
        w_tail = w_tail / w_tail.sum()
        tail_exp_k = float((tail_slice * w_tail).sum().item())

    ema_seq = float(exp_k[0].item())
    for t in range(1, P):
        ema_seq = beta * ema_seq + ema_alpha * float(exp_k[t].item())

    s_prompt = tail_weight * tail_exp_k + (1.0 - tail_weight) * ema_seq
    return {
        "logits": logits,
        "probs": probs,
        "expected_k": exp_k,
        "s_prompt": float(s_prompt),
        "tail_expected_k": float(tail_exp_k),
        "seq_ema_expected_k": float(ema_seq),
        "mean_expected_k": float(mean_exp_k),
    }


def write_parity_fixture(
    pt_path: Path,
    fixture_out: Path,
    *,
    real_cache_pt: Path | None = None,
    seed: int = 20260417,
) -> dict[str, Any]:
    """Generate a compact binary parity fixture (random + long 512-tok + real 4B prompt hidden states)."""
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    sd = _extract_state_dict(ckpt)
    meta = _extract_meta(ckpt if isinstance(ckpt, dict) else {}, sd)
    D = meta["d_model"]
    C = meta["n_classes"]
    allowed = meta["allowed_depths"]
    alpha_ema = meta["ema_alpha"]

    rng = torch.Generator().manual_seed(seed)
    cases: list[tuple[str, torch.Tensor]] = [
        ("rand_len1", torch.randn((1, D), generator=rng, dtype=torch.float32) * 0.7),
        ("rand_len17", torch.randn((17, D), generator=rng, dtype=torch.float32) * 1.1),
        ("rand_len64", torch.randn((64, D), generator=rng, dtype=torch.float32) * 0.9),
        ("rand_len512", torch.randn((512, D), generator=rng, dtype=torch.float32) * 0.85),
    ]

    if real_cache_pt is not None and real_cache_pt.is_file():
        cache = torch.load(str(real_cache_pt), map_location="cpu", weights_only=False)
        samples = cache.get("val_samples") or cache.get("samples") or []
        picked = 0
        for idx, item in enumerate(samples):
            if not isinstance(item, dict) or "h_in" not in item:
                continue
            h = item["h_in"].float()
            if h.ndim == 3:
                h = h[0]
            if h.ndim != 2 or h.shape[1] != D or h.shape[0] < 4:
                continue
            h_use = h[: min(int(h.shape[0]), 96)].contiguous()
            src = str(item.get("source", f"real_{idx}"))
            cases.append((f"real_{picked}_{src[:24]}", h_use))
            picked += 1
            if picked >= 2:
                break

    fixture_out.parent.mkdir(parents=True, exist_ok=True)
    summary_cases = []
    with open(fixture_out, "wb") as f:
        f.write(struct.pack("<4sIIII", b"D2RF", 1, D, C, len(cases)))
        for name, h in cases:
            ref = pytorch_reference_score(sd, h, allowed_depths=allowed, ema_alpha=alpha_ema)
            P = int(h.shape[0])
            name_b = name.encode("utf-8")[:31].ljust(32, b"\x00")
            f.write(
                struct.pack(
                    "<32sIffff",
                    name_b,
                    P,
                    ref["s_prompt"],
                    ref["tail_expected_k"],
                    ref["seq_ema_expected_k"],
                    ref["mean_expected_k"],
                )
            )
            f.write(h.contiguous().numpy().astype("<f4").tobytes())
            f.write(ref["logits"].contiguous().numpy().astype("<f4").tobytes())
            f.write(ref["expected_k"].contiguous().numpy().astype("<f4").tobytes())
            summary_cases.append(
                {
                    "name": name,
                    "seq_len": P,
                    "s_prompt": round(ref["s_prompt"], 6),
                    "tail_expected_k": round(ref["tail_expected_k"], 6),
                    "seq_ema_expected_k": round(ref["seq_ema_expected_k"], 6),
                }
            )
    return {"fixture": str(fixture_out), "cases": summary_cases}


def main() -> int:
    ap = argparse.ArgumentParser(description="Export ContextEMADory2Router .pt -> tiny .d2rt binary")
    ap.add_argument("--input", "-i", type=Path, required=True, help="Input PyTorch .pt checkpoint")
    ap.add_argument("--output", "-o", type=Path, required=True, help="Output .d2rt file")
    ap.add_argument("--dtype", choices=("fp16", "q8", "fp32"), default="fp16")
    ap.add_argument("--tau-12", type=float, default=1.75)
    ap.add_argument("--tau-24", type=float, default=2.65)
    ap.add_argument("--tail-window", type=int, default=32)
    ap.add_argument("--tail-weight", type=float, default=0.65)
    ap.add_argument("--hard-pin-ctx-tokens", type=int, default=32768)
    ap.add_argument("--write-parity-fixture", type=Path, default=None)
    ap.add_argument("--real-cache-pt", type=Path, default=None)
    args = ap.parse_args()

    info = export_checkpoint(
        args.input,
        args.output,
        dtype=args.dtype,
        tau_12=args.tau_12,
        tau_24=args.tau_24,
        tail_window=args.tail_window,
        tail_weight=args.tail_weight,
        hard_pin_ctx_tokens=args.hard_pin_ctx_tokens,
    )
    if args.write_parity_fixture is not None:
        info["parity_fixture"] = write_parity_fixture(
            args.input,
            args.write_parity_fixture,
            real_cache_pt=args.real_cache_pt,
        )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
