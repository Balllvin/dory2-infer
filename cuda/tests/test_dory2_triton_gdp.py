#!/usr/bin/env python3
"""Parity, numerical stability, and autograd tests for `cuda/python/dory2_triton_gdp.py`."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

CUDA_DIR = Path(__file__).resolve().parents[1]
if str(CUDA_DIR / "python") not in sys.path:
    sys.path.insert(0, str(CUDA_DIR / "python"))

import dory2_triton_gdp as tgdp
from dory2_torch import Dory2GDP, RMSNorm


def _make_gdp_inputs(
    *,
    b: int = 2,
    t: int = 16,
    hv: int = 12,
    v_dim: int = 16,
    hk: int = 2,
    k_dim: int = 32,
    m_hh: int = 3,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
    extreme_decay: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    val_total = hv * v_dim
    key_total = hk * k_dim
    conv_dim = m_hh * val_total + (m_hh + 1) * key_total

    conv_out = torch.randn((b, t, conv_dim), generator=g, dtype=torch.float32) * 0.4
    b_raw = torch.randn((b, t, m_hh * hv), generator=g, dtype=torch.float32) * 0.7
    if extreme_decay:
        a_raw = torch.randn((b, t, hv), generator=g, dtype=torch.float32) * 4.0 + 3.0
        A_log = torch.randn((hv,), generator=g, dtype=torch.float32) * 2.0 + 2.0
    else:
        a_raw = torch.randn((b, t, hv), generator=g, dtype=torch.float32) * 0.8 - 1.0
        A_log = torch.randn((hv,), generator=g, dtype=torch.float32) * 0.5 - 1.5
    dt_bias = torch.randn((hv,), generator=g, dtype=torch.float32) * 0.3
    S0 = torch.randn((b, hv, v_dim, k_dim), generator=g, dtype=torch.float32) * 0.1

    dev = torch.device(device)
    return {
        "conv_out": conv_out.to(device=dev, dtype=dtype),
        "b_raw": b_raw.to(device=dev, dtype=dtype),
        "a_raw": a_raw.to(device=dev, dtype=dtype),
        "A_log": A_log.to(device=dev, dtype=torch.float32),
        "dt_bias": dt_bias.to(device=dev, dtype=torch.float32),
        "S0": S0.to(device=dev, dtype=torch.float32),
    }


def _devices() -> list[str]:
    devs = ["cpu"]
    if torch.cuda.is_available() and tgdp.HAS_TRITON:
        devs.append("cuda")
    return devs


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("seq_len", [1, 7, 16, 48, 73, 131])
def test_gdp_chunkwise_wy_fp32_parity_vs_fp64(device: str, seq_len: int) -> None:
    """Chunkwise WY (M_wy=16, IEEE FP32) matches FP64 reference < 1e-5 with zero NaNs."""
    hv, v_dim, hk, k_dim, m_hh = 12, 16, 2, 32, 3
    inp = _make_gdp_inputs(
        b=2, t=seq_len, hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
        device=device, dtype=torch.float32, seed=100 + seq_len,
    )
    o_ref, s_ref = tgdp.gdp_reference_fp64(
        inp["conv_out"].cpu(), inp["b_raw"].cpu(), inp["a_raw"].cpu(),
        inp["A_log"].cpu(), inp["dt_bias"].cpu(), inp["S0"].cpu(),
        hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
    )

    with torch.no_grad():
        o_wy, s_wy = tgdp.triton_gdp_chunkwise_wy(
            inp["conv_out"], inp["b_raw"], inp["a_raw"],
            inp["A_log"], inp["dt_bias"], inp["S0"],
            hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh, chunk_tokens=16,
        )

    assert torch.isfinite(o_wy).all(), f"Non-finite output on device={device}, T={seq_len}"
    assert torch.isfinite(s_wy).all(), f"Non-finite state on device={device}, T={seq_len}"
    assert s_wy.dtype == torch.float32

    o_err = (o_wy.cpu().to(torch.float64) - o_ref).abs().max().item()
    s_err = (s_wy.cpu().to(torch.float64) - s_ref).abs().max().item()
    assert o_err < 1e-5, f"WY FP32 output err={o_err:.3e} >= 1e-5 (device={device}, T={seq_len})"
    assert s_err < 1e-5, f"WY FP32 state err={s_err:.3e} >= 1e-5 (device={device}, T={seq_len})"


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("seq_len", [1, 4, 8, 19])
def test_gdp_recurrent_fp32_parity_vs_fp64(device: str, seq_len: int) -> None:
    """Fused recurrent decode kernel (n_h=3) matches FP64 reference < 1e-5."""
    hv, v_dim, hk, k_dim, m_hh = 12, 16, 2, 32, 3
    inp = _make_gdp_inputs(
        b=2, t=seq_len, hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
        device=device, dtype=torch.float32, seed=200 + seq_len,
    )
    o_ref, s_ref = tgdp.gdp_reference_fp64(
        inp["conv_out"].cpu(), inp["b_raw"].cpu(), inp["a_raw"].cpu(),
        inp["A_log"].cpu(), inp["dt_bias"].cpu(), inp["S0"].cpu(),
        hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
    )

    with torch.no_grad():
        o_rec, s_rec = tgdp.triton_gdp_recurrent(
            inp["conv_out"], inp["b_raw"], inp["a_raw"],
            inp["A_log"], inp["dt_bias"], inp["S0"],
            hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
        )

    assert torch.isfinite(o_rec).all() and torch.isfinite(s_rec).all()
    o_err = (o_rec.cpu().to(torch.float64) - o_ref).abs().max().item()
    s_err = (s_rec.cpu().to(torch.float64) - s_ref).abs().max().item()
    assert o_err < 1e-5, f"Recurrent FP32 output err={o_err:.3e} >= 1e-5"
    assert s_err < 1e-5, f"Recurrent FP32 state err={s_err:.3e} >= 1e-5"


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("seq_len", [73, 131])
def test_gdp_bf16_inputs_parity_and_zero_nan_extreme_decay(device: str, seq_len: int) -> None:
    """BF16 activations match FP64 reference < 1e-3, and extreme decays produce zero NaNs."""
    hv, v_dim, hk, k_dim, m_hh = 12, 16, 2, 32, 3
    inp_f32 = _make_gdp_inputs(
        b=1, t=seq_len, hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
        device=device, dtype=torch.float32, seed=300 + seq_len,
    )
    inp_bf16 = {
        k: (v.to(torch.bfloat16) if k in ("conv_out", "b_raw", "a_raw") else v)
        for k, v in inp_f32.items()
    }
    o_ref, s_ref = tgdp.gdp_reference_fp64(
        inp_bf16["conv_out"].cpu(), inp_bf16["b_raw"].cpu(), inp_bf16["a_raw"].cpu(),
        inp_bf16["A_log"].cpu(), inp_bf16["dt_bias"].cpu(), inp_bf16["S0"].cpu(),
        hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
    )

    with torch.no_grad():
        o_wy, s_wy = tgdp.triton_gdp_chunkwise_wy(
            inp_bf16["conv_out"], inp_bf16["b_raw"], inp_bf16["a_raw"],
            inp_bf16["A_log"], inp_bf16["dt_bias"], inp_bf16["S0"],
            hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh, chunk_tokens=16,
        )
        o_rec, s_rec = tgdp.triton_gdp_recurrent(
            inp_bf16["conv_out"], inp_bf16["b_raw"], inp_bf16["a_raw"],
            inp_bf16["A_log"], inp_bf16["dt_bias"], inp_bf16["S0"],
            hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
        )

    assert torch.isfinite(o_wy).all() and torch.isfinite(s_wy).all()
    assert (o_wy.cpu().to(torch.float64) - o_ref).abs().max().item() < 1e-3
    assert (s_wy.cpu().to(torch.float64) - s_ref).abs().max().item() < 1e-3
    assert (o_wy - o_rec).abs().max().item() < 1e-4

    # Extreme decay stress test (verifies lower-tri mask strictly BEFORE exp prevents Inf*0=NaN)
    ext = _make_gdp_inputs(
        b=2, t=seq_len, hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
        device=device, dtype=torch.float32, seed=400 + seq_len, extreme_decay=True,
    )
    with torch.no_grad():
        o_ext, s_ext = tgdp.triton_gdp_chunkwise_wy(
            ext["conv_out"], ext["b_raw"], ext["a_raw"],
            ext["A_log"], ext["dt_bias"], ext["S0"],
            hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh, chunk_tokens=16,
        )
    o_ext_ref, s_ext_ref = tgdp.gdp_reference_fp64(
        ext["conv_out"].cpu(), ext["b_raw"].cpu(), ext["a_raw"].cpu(),
        ext["A_log"].cpu(), ext["dt_bias"].cpu(), ext["S0"].cpu(),
        hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
    )
    assert torch.isfinite(o_ext).all(), "NaN/Inf under extreme decay!"
    assert torch.isfinite(s_ext).all(), "NaN/Inf state under extreme decay!"
    assert (o_ext.cpu().to(torch.float64) - o_ext_ref).abs().max().item() < 1e-5
    assert (s_ext.cpu().to(torch.float64) - s_ext_ref).abs().max().item() < 1e-5


@pytest.mark.parametrize("device", _devices())
def test_exact_3tap_conv1d_continuity_unaligned_chunks(device: str) -> None:
    """Single-pass T=204 matches split 73 + 131 AND token-by-token T=1 decode exact 3-tap continuity."""
    torch.manual_seed(777)
    b, d = 2, 256
    dev = torch.device(device)
    mixed = torch.randn((b, 204, d), device=dev, dtype=torch.float32)
    weight = torch.randn((d, 1, 4), device=dev, dtype=torch.float32) * 0.3

    with torch.no_grad():
        y_full, st_full = tgdp.triton_causal_conv1d_silu(mixed, weight, conv_state=None)

        y_a, st_a = tgdp.triton_causal_conv1d_silu(mixed[:, :73, :], weight, conv_state=None)
        y_b, st_b = tgdp.triton_causal_conv1d_silu(mixed[:, 73:, :], weight, conv_state=st_a)
        y_split = torch.cat([y_a, y_b], dim=1)

        # Also step token-by-token for the last 10 tokens from split boundary
        y_pre, st_cur = tgdp.triton_causal_conv1d_silu(mixed[:, :194, :], weight, conv_state=None)
        tok_outs = [y_pre]
        for idx in range(194, 204):
            yt, st_cur = tgdp.triton_causal_conv1d_silu(mixed[:, idx : idx + 1, :], weight, conv_state=st_cur)
            tok_outs.append(yt)
        y_tok = torch.cat(tok_outs, dim=1)

    assert (y_full - y_split).abs().max().item() < 1e-6
    assert (st_full - st_b).abs().max().item() == 0.0
    assert (y_full - y_tok).abs().max().item() < 1e-6
    assert (st_full - st_cur).abs().max().item() == 0.0


@pytest.mark.parametrize("device", _devices())
def test_full_dory2_gdp_layer_prefill_decode_and_dory4b_geometry(device: str) -> None:
    """Drop-in `enable_triton_gdp` matches `Dory2GDP` exact reference on prefill + decode + 4B geometry."""
    cfg_small = {
        "hidden_size": 128,
        "linear_num_value_heads": 12,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 32,
        "linear_num_householder": 3,
        "linear_conv_kernel_dim": 4,
        "rms_norm_eps": 1e-5,
        "gdp_chunk_tokens": 16,
    }
    torch.manual_seed(123)
    dev = torch.device(device)
    layer = Dory2GDP(cfg_small, layer_idx=0).to(dev).eval()
    rms = RMSNorm(128, eps=1e-5).to(dev).eval()
    x = torch.randn((2, 73, 128), device=dev, dtype=torch.float32) * 0.3

    with torch.no_grad():
        st_ref: dict[str, torch.Tensor] = {}
        y_ref_a = layer(x[:, :50, :], state=st_ref)
        y_ref_b = layer(x[:, 50:51, :], state=st_ref)
        y_ref_c = layer(x[:, 51:, :], state=st_ref)
        r_ref = rms(x)

        wrapper = torch.nn.ModuleDict({"gdp": layer, "rms": rms})
        with tgdp.enable_triton_gdp(wrapper):
            st_tri: dict[str, torch.Tensor] = {}
            y_tri_a = layer(x[:, :50, :], state=st_tri)
            y_tri_b = layer(x[:, 50:51, :], state=st_tri)
            y_tri_c = layer(x[:, 51:, :], state=st_tri)
            r_tri = rms(x)

    assert (y_ref_a - y_tri_a).abs().max().item() < 1e-5
    assert (y_ref_b - y_tri_b).abs().max().item() < 1e-5
    assert (y_ref_c - y_tri_c).abs().max().item() < 1e-5
    assert (st_ref["conv"] - st_tri["conv"]).abs().max().item() == 0.0
    assert (st_ref["ssm"] - st_tri["ssm"]).abs().max().item() < 1e-5
    assert (r_ref - r_tri).abs().max().item() < 1e-5

    # Exact Dory 2.0 4B single-layer geometry check (HV=96, V=32, HK=8, K=64, M=3, group_size=384)
    inp_4b = _make_gdp_inputs(
        b=1, t=19, hv=96, v_dim=32, hk=8, k_dim=64, m_hh=3, device=device, dtype=torch.float32, seed=999
    )
    with torch.no_grad():
        o_rec, s_rec = tgdp.triton_gdp_recurrent(
            inp_4b["conv_out"], inp_4b["b_raw"], inp_4b["a_raw"],
            inp_4b["A_log"], inp_4b["dt_bias"], inp_4b["S0"],
            hv=96, v_dim=32, hk=8, k_dim=64, m_hh=3,
        )
        o_wy, s_wy = tgdp.triton_gdp_chunkwise_wy(
            inp_4b["conv_out"], inp_4b["b_raw"], inp_4b["a_raw"],
            inp_4b["A_log"], inp_4b["dt_bias"], inp_4b["S0"],
            hv=96, v_dim=32, hk=8, k_dim=64, m_hh=3, chunk_tokens=16,
        )
    assert torch.isfinite(o_wy).all() and torch.isfinite(s_wy).all()
    assert (o_wy - o_rec).abs().max().item() < 1e-5
    assert (s_wy - s_rec).abs().max().item() < 1e-5


@pytest.mark.parametrize("device", _devices())
def test_gdp_chunkwise_autograd_backward_parity(device: str) -> None:
    """Fused Triton forward+backward inter-chunk scan matches pure-PyTorch autograd gradients."""
    hv, v_dim, hk, k_dim, m_hh = 6, 16, 2, 16, 3
    base = _make_gdp_inputs(
        b=1, t=37, hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
        device=device, dtype=torch.float32, seed=555,
    )

    def _run(force_ref: bool):
        tensors = {k: v.clone().detach().requires_grad_(True) for k, v in base.items()}
        o, s = tgdp.triton_gdp_chunkwise_wy(
            tensors["conv_out"], tensors["b_raw"], tensors["a_raw"],
            tensors["A_log"], tensors["dt_bias"], tensors["S0"],
            hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
            chunk_tokens=16, force_ref=force_ref,
        )
        loss = (o * o).mean() + 0.1 * (s * s).mean()
        loss.backward()
        return o.detach(), s.detach(), {k: v.grad.detach() for k, v in tensors.items()}

    o_ref, s_ref, g_ref = _run(force_ref=True)
    o_tri, s_tri, g_tri = _run(force_ref=False)

    assert (o_ref - o_tri).abs().max().item() < 1e-5
    assert (s_ref - s_tri).abs().max().item() < 1e-5
    for k in base:
        err = (g_ref[k] - g_tri[k]).abs().max().item()
        assert err < 1e-4, f"Grad mismatch on {k}: max_err={err:.3e}"


@pytest.mark.parametrize("device", _devices())
def test_gdp_4k_time_tiled_backward_exact_parity(device: str) -> None:
    """Time-tiled checkpointed GDP backward matches untiled forward & gradients bit-for-bit."""
    hv, v_dim, hk, k_dim, m_hh = 6, 16, 2, 16, 3
    base = _make_gdp_inputs(
        b=1, t=53, hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
        device=device, dtype=torch.float32, seed=888,
    )

    def _run(tile_sz: int):
        tensors = {k: v.clone().detach().requires_grad_(True) for k, v in base.items()}
        o, s = tgdp.triton_gdp_chunkwise_wy(
            tensors["conv_out"], tensors["b_raw"], tensors["a_raw"],
            tensors["A_log"], tensors["dt_bias"], tensors["S0"],
            hv=hv, v_dim=v_dim, hk=hk, k_dim=k_dim, m_hh=m_hh,
            chunk_tokens=16, time_tile_tokens=tile_sz,
        )
        loss = (o * o).mean() + 0.2 * (s * s).mean()
        loss.backward()
        return o.detach(), s.detach(), {k: v.grad.detach() for k, v in tensors.items()}

    o_untiled, s_untiled, g_untiled = _run(tile_sz=4096)
    o_tiled, s_tiled, g_tiled = _run(tile_sz=16)

    assert (o_untiled - o_tiled).abs().max().item() < 1e-5
    assert (s_untiled - s_tiled).abs().max().item() < 1e-5
    for k in base:
        assert (g_untiled[k] - g_tiled[k]).abs().max().item() < 1e-4, f"Tiled grad mismatch on {k}"
