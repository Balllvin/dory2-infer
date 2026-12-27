#!/usr/bin/env python3
"""Parity + edge-case + CUDA-event microbenchmark for SpUn exact ReLU^2 zero-skipping down_proj."""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path
from typing import Any

CUDA_L4_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CUDA_L4_DIR / "python"))

from dory_l4_bridge import DoryL4Bridge, detect_cuda_arch


def _make_sparse_z(
    batch: int,
    d_ff: int,
    sparsity: float,
    device: Any,
    *,
    seed: int,
    shared_mask: bool = False,
) -> Any:
    """Create FP16 pre-activations `z [B, d_ff]` with exact per-token or union sparsity."""
    import torch

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    if sparsity >= 1.0:
        z = -torch.rand((batch, d_ff), generator=gen, device=device, dtype=torch.float16)
        z[:, ::2] = 0.0
        return z
    if sparsity <= 0.0:
        return torch.rand((batch, d_ff), generator=gen, device=device, dtype=torch.float16) * 1.5 + 0.05

    vals_pos = torch.rand((batch, d_ff), generator=gen, device=device, dtype=torch.float16) * 1.5 + 0.05
    vals_neg = -(torch.rand((batch, d_ff), generator=gen, device=device, dtype=torch.float16) * 1.5)
    if shared_mask:
        mask_1d = torch.rand((1, d_ff), generator=gen, device=device) >= sparsity
        mask = mask_1d.expand(batch, d_ff)
    else:
        mask = torch.rand((batch, d_ff), generator=gen, device=device) >= sparsity
    return torch.where(mask, vals_pos, vals_neg)


def _check_parity_case(
    br: DoryL4Bridge,
    device: Any,
    batch: int,
    d_ff: int,
    d_model: int,
    sparsity: float,
    *,
    seed: int,
    w_down: Any | None = None,
) -> tuple[float, float, int]:
    import torch

    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 999)
    if w_down is None:
        w_down = (
            torch.randn((d_ff, d_model), generator=gen, device=device, dtype=torch.float16)
            * (1.0 / (d_ff ** 0.5))
        ).contiguous()

    z = _make_sparse_z(batch, d_ff, sparsity, device, seed=seed).contiguous()
    a_packed = torch.empty((batch, d_ff), device=device, dtype=torch.float16)
    active_k = torch.empty((d_ff,), device=device, dtype=torch.int32)
    num_active = torch.full((1,), -1, device=device, dtype=torch.int32)
    out = torch.full((batch, d_model), float("nan"), device=device, dtype=torch.float16)

    stream = torch.cuda.current_stream(device).cuda_stream
    # Run fused wrapper (Stage 1 -> Stage 2 with ZERO host sync between stages).
    br.relu2_sparse_down_f16(
        z.data_ptr(),
        w_down.data_ptr(),
        out.data_ptr(),
        a_packed.data_ptr(),
        active_k.data_ptr(),
        num_active.data_ptr(),
        batch=batch,
        d_ff=d_ff,
        d_model=d_model,
        stream=stream,
    )
    torch.cuda.synchronize(device)

    # Verify Stage 1 exact union active indices and bit-exact packed ReLU^2 activations.
    a_ref = torch.relu(z).pow(2)
    union_mask = (z > 0).any(dim=0)
    expected_k = torch.nonzero(union_mask, as_tuple=False).flatten().to(torch.int32)
    k_act = int(num_active.item())
    assert k_act == int(expected_k.numel()), (
        f"B={batch} sp={sparsity}: num_active={k_act} != expected={expected_k.numel()}"
    )
    if k_act > 0:
        got_k = active_k[:k_act]
        assert torch.equal(got_k, expected_k), f"B={batch} sp={sparsity}: active_k mismatch!"
        got_a = a_packed.view(-1)[: batch * k_act].view(batch, k_act)
        exp_a = a_ref[:, expected_k.long()]
        a_diff = (got_a.float() - exp_a.float()).abs().max().item()
        assert a_diff == 0.0, f"B={batch} sp={sparsity}: a_packed max diff={a_diff} (expected bit-exact 0.0)"

    # Verify Stage 2 exact parity vs FP32-accumulated dense torch.relu(z).pow(2) @ W_down.
    ref_out = torch.matmul(a_ref.float(), w_down.float()).half()
    assert torch.isfinite(out).all(), f"B={batch} sp={sparsity}: non-finite output!"
    diff = (out.float() - ref_out.float()).abs()
    max_abs_err = float(diff.max().item())
    ref_norm = float(ref_out.float().norm().item())
    diff_norm = float(diff.norm().item())
    rel_l2 = 0.0 if ref_norm == 0.0 else (diff_norm / ref_norm)

    if sparsity >= 1.0:
        assert max_abs_err == 0.0, f"B={batch} sp=1.0: expected exact 0.0, got {max_abs_err}"
    else:
        assert max_abs_err <= 2e-3, (
            f"B={batch} d_ff={d_ff} d_model={d_model} sp={sparsity}: max_abs_err={max_abs_err:.6g} > 2e-3"
        )
        assert rel_l2 < 1e-4, (
            f"B={batch} d_ff={d_ff} d_model={d_model} sp={sparsity}: rel_l2={rel_l2:.6g} >= 1e-4"
        )
    return max_abs_err, rel_l2, k_act


def test_parity_suite(br: DoryL4Bridge, device: Any) -> None:
    import torch

    print("=== [1/3] Exact Parity Suite (d_ff=12288, d_model=3072) ===")
    d_ff, d_model = 12288, 3072
    gen = torch.Generator(device=device)
    gen.manual_seed(2026)
    w_down = (
        torch.randn((d_ff, d_model), generator=gen, device=device, dtype=torch.float16)
        * (1.0 / (d_ff ** 0.5))
    ).contiguous()

    worst_abs = 0.0
    worst_rel = 0.0
    for batch in (1, 4, 8, 16):
        for idx, sp in enumerate((0.0, 0.50, 0.90, 0.93, 1.0)):
            max_abs, rel_l2, k_act = _check_parity_case(
                br, device, batch, d_ff, d_model, sp,
                seed=1000 * batch + 17 * idx, w_down=w_down,
            )
            worst_abs = max(worst_abs, max_abs)
            worst_rel = max(worst_rel, rel_l2)
            print(
                f"  [PASS] B={batch:2d} sp={sp*100:5.1f}% | K_act={k_act:5d}/{d_ff} "
                f"| max_abs_err={max_abs:.6g} | rel_l2={rel_l2:.6g}"
            )
    print(f"  Summary (12288x3072): worst_max_abs_err={worst_abs:.6g} (<=2e-3), worst_rel_l2={worst_rel:.6g} (<1e-4)")

    print("\n=== [2/3] General Shapes, Odd Batches & Split-Stage Suite ===")
    extra_cases = [
        (2, 12288, 3072, 0.90),
        (3, 12288, 3072, 0.90),
        (5, 12288, 3072, 0.90),
        (7, 12288, 3072, 0.90),
        (9, 12288, 3072, 0.90),
        (13, 12288, 3072, 0.90),
        (15, 12288, 3072, 0.90),
        (1, 32, 8, 0.50),
        (4, 96, 24, 0.75),
        (8, 256, 72, 0.90),
        (16, 1024, 136, 0.93),
        (4, 32768, 128, 0.95),
    ]
    for ci, (b, ff, dm, sp) in enumerate(extra_cases):
        max_abs, rel_l2, k_act = _check_parity_case(
            br, device, b, ff, dm, sp,
            seed=7777 + ci * 31,
            w_down=w_down if (ff == 12288 and dm == 3072) else None,
        )
        print(
            f"  [PASS] B={b:2d} d_ff={ff:5d} d_model={dm:4d} sp={sp*100:4.1f}% "
            f"| K_act={k_act:5d} | max_abs={max_abs:.6g} | rel_l2={rel_l2:.6g}"
        )

    # Also verify split-stage C ABI (relu2_union_pack_f16 + sp_union_down_proj_f16) matches fused bit-for-bit.
    z_sp = _make_sparse_z(8, d_ff, 0.90, device, seed=54321).contiguous()
    a_p = torch.empty((8, d_ff), device=device, dtype=torch.float16)
    ak = torch.empty((d_ff,), device=device, dtype=torch.int32)
    na = torch.zeros((1,), device=device, dtype=torch.int32)
    out_split = torch.empty((8, d_model), device=device, dtype=torch.float16)
    out_fused = torch.empty((8, d_model), device=device, dtype=torch.float16)
    stream = torch.cuda.current_stream(device).cuda_stream
    br.relu2_union_pack_f16(z_sp.data_ptr(), a_p.data_ptr(), ak.data_ptr(), na.data_ptr(), batch=8, d_ff=d_ff, stream=stream)
    br.sp_union_down_proj_f16(a_p.data_ptr(), ak.data_ptr(), na.data_ptr(), w_down.data_ptr(), out_split.data_ptr(), batch=8, d_ff=d_ff, d_model=d_model, stream=stream)
    br.relu2_sparse_down_f16(z_sp.data_ptr(), w_down.data_ptr(), out_fused.data_ptr(), a_p.data_ptr(), ak.data_ptr(), na.data_ptr(), batch=8, d_ff=d_ff, d_model=d_model, stream=stream)
    torch.cuda.synchronize(device)
    assert torch.equal(out_split, out_fused), "Split-stage and fused outputs differ!"
    print("  [PASS] Split-stage (Stage 1 + Stage 2) and fused wrapper are bit-identical.")


def _time_cuda_us(fn: Any, device: Any, warmup: int, iters: int) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    times_us: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    rep = 10
    n_samples = max(5, iters // rep)
    for _ in range(n_samples):
        start.record()
        for _ in range(rep):
            fn()
        end.record()
        torch.cuda.synchronize(device)
        times_us.append((start.elapsed_time(end) * 1000.0) / rep)
    return statistics.median(times_us)


def run_microbenchmark(br: DoryL4Bridge, device: Any, *, warmup: int, iters: int) -> None:
    import torch

    print("\n=== [3/3] Live CUDA-Event Microbenchmark (d_ff=12288, d_model=3072, 90% sparsity) ===")
    d_ff, d_model = 12288, 3072
    gen = torch.Generator(device=device)
    gen.manual_seed(42)
    w_down = (
        torch.randn((d_ff, d_model), generator=gen, device=device, dtype=torch.float16)
        * (1.0 / (d_ff ** 0.5))
    ).contiguous()
    stream = torch.cuda.current_stream(device).cuda_stream

    # Measure peak-BW 0%-sparsity dense baseline (K_act=12288) and PyTorch torch.matmul baseline.
    dense_torch_us: dict[int, float] = {}
    dense_bw_us: dict[int, float] = {}
    for batch in (1, 4, 8, 16):
        z_dense = _make_sparse_z(batch, d_ff, 0.0, device, seed=10 + batch).contiguous()
        a_p = torch.empty((batch, d_ff), device=device, dtype=torch.float16)
        ak = torch.empty((d_ff,), device=device, dtype=torch.int32)
        na = torch.zeros((1,), device=device, dtype=torch.int32)
        out = torch.empty((batch, d_model), device=device, dtype=torch.float16)

        dense_torch_us[batch] = _time_cuda_us(
            lambda z=z_dense: torch.matmul(torch.relu(z).pow(2), w_down),
            device, warmup, iters,
        )
        dense_bw_us[batch] = _time_cuda_us(
            lambda z=z_dense, o=out, ap=a_p, k=ak, n=na, b=batch: br.relu2_sparse_down_f16(
                z.data_ptr(), w_down.data_ptr(), o.data_ptr(),
                ap.data_ptr(), k.data_ptr(), n.data_ptr(),
                batch=b, d_ff=d_ff, d_model=d_model, stream=stream,
            ),
            device, warmup, iters,
        )

    for mode_label, shared_mask in [
        ("90% union sparsity (correlated/beam active set, K_act~1229)", True),
        ("90% independent per-token sparsity (worst-case union)", False),
    ]:
        print(f"\n  Mode: {mode_label}")
        print(
            f"  {'B':>3s} | {'K_act':>5s} ({'act%':>5s}) | {'Torch(us)':>10s} | {'Dense0(us)':>10s} | "
            f"{'Stg1(us)':>8s} | {'Stg2(us)':>8s} | {'SpUn(us)':>8s} | {'vsDense0':>8s} | {'vsTorch':>8s} | {'BW(GB/s)':>8s}"
        )
        for batch in (1, 4, 8, 16):
            z = _make_sparse_z(batch, d_ff, 0.90, device, seed=300 + batch, shared_mask=shared_mask).contiguous()
            a_packed = torch.empty((batch, d_ff), device=device, dtype=torch.float16)
            active_k = torch.empty((d_ff,), device=device, dtype=torch.int32)
            num_active = torch.zeros((1,), device=device, dtype=torch.int32)
            out = torch.empty((batch, d_model), device=device, dtype=torch.float16)

            def run_stage1() -> None:
                br.relu2_union_pack_f16(
                    z.data_ptr(), a_packed.data_ptr(), active_k.data_ptr(), num_active.data_ptr(),
                    batch=batch, d_ff=d_ff, stream=stream,
                )

            def run_stage2() -> None:
                br.sp_union_down_proj_f16(
                    a_packed.data_ptr(), active_k.data_ptr(), num_active.data_ptr(),
                    w_down.data_ptr(), out.data_ptr(),
                    batch=batch, d_ff=d_ff, d_model=d_model, stream=stream,
                )

            def run_fused() -> None:
                br.relu2_sparse_down_f16(
                    z.data_ptr(), w_down.data_ptr(), out.data_ptr(),
                    a_packed.data_ptr(), active_k.data_ptr(), num_active.data_ptr(),
                    batch=batch, d_ff=d_ff, d_model=d_model, stream=stream,
                )

            run_fused()
            torch.cuda.synchronize(device)
            k_act = int(num_active.item())

            stg1_us = _time_cuda_us(run_stage1, device, warmup, iters)
            stg2_us = _time_cuda_us(run_stage2, device, warmup, iters)
            spun_us = _time_cuda_us(run_fused, device, warmup, iters)
            d_torch = dense_torch_us[batch]
            d_zero = dense_bw_us[batch]
            w_bytes = k_act * d_model * 2
            eff_bw_gbs = (w_bytes / (stg2_us * 1e-6)) / 1e9
            print(
                f"  {batch:3d} | {k_act:5d} ({100.0*k_act/d_ff:4.1f}%) | {d_torch:10.2f} | {d_zero:10.2f} | "
                f"{stg1_us:8.2f} | {stg2_us:8.2f} | {spun_us:8.2f} | {d_zero/spun_us:7.2f}x | {d_torch/spun_us:7.2f}x | {eff_bw_gbs:8.1f}"
            )


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify SpUn ReLU^2 sparse down_proj parity and speedup")
    ap.add_argument("--lib", type=Path, default=CUDA_L4_DIR / "build" / "libdory_l4.so")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available")
        return 0

    device = torch.device("cuda:0")
    print(f"=== SpUn ReLU^2 Sparse down_proj Suite on {torch.cuda.get_device_name(0)} ({detect_cuda_arch()}) ===")
    print(f"Library: {args.lib}\n")

    with DoryL4Bridge(args.lib) as br:
        test_parity_suite(br, device)
        run_microbenchmark(br, device, warmup=args.warmup, iters=args.iters)

    print("\n=== ALL SpUn ReLU^2 SPARSE down_proj PARITY & BENCHMARK CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
