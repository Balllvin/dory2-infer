#!/usr/bin/env python3
"""Parity + edge-case + O(1) hard-pin + CUDA-event latency suite for ContextEMADory2Router CUDA kernels."""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

CUDA_L4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CUDA_L4_DIR.parent
sys.path.insert(0, str(CUDA_L4_DIR / "python"))
sys.path.insert(0, str(REPO_ROOT))

from dory_l4_bridge import DoryL4Bridge, detect_cuda_arch, pack_router_v2_weights
from router_v2_ref import ContextEMADory2Router, causal_ema_scan

DEFAULT_TAU_12 = 1.75
DEFAULT_TAU_24 = 2.65
DEFAULT_TAIL_WINDOW = 32
DEFAULT_TAIL_WEIGHT = 0.65
DEFAULT_HARD_PIN_CTX = 32768


def _reference_turn_decide(
    router: ContextEMADory2Router,
    h13_f16: Any,
    *,
    router_tau: float = 1.0,
    tail_weight: float = DEFAULT_TAIL_WEIGHT,
    tail_window: int = DEFAULT_TAIL_WINDOW,
    tau_12: float = DEFAULT_TAU_12,
    tau_24: float = DEFAULT_TAU_24,
) -> tuple[float, int]:
    """Exact PyTorch reference matching `CompositeTurnDynamicLooper.score_prelude_hidden` + `map_score_to_depth`."""
    import torch

    with torch.inference_mode():
        out = router(h13_f16.unsqueeze(0), tau=router_tau, hard=True, use_gumbel=False)
        exp_k = out.expected_k[0].float()
        p_len = int(exp_k.shape[0])
        tail_n = min(p_len, int(tail_window))
        tail_slice = exp_k[-tail_n:]
        if tail_n == 1:
            tail_exp_k = float(tail_slice[0].item())
        else:
            w_tail = torch.linspace(0.5, 1.5, tail_n, device=tail_slice.device, dtype=torch.float32)
            w_tail = w_tail / w_tail.sum()
            tail_exp_k = float((tail_slice * w_tail).sum().item())
        ema_seq, _ = causal_ema_scan(exp_k.view(1, p_len, 1), alpha=float(router.alpha_ema))
        seq_ema_exp_k = float(ema_seq[0, -1, 0].item())
        s_turn = float(tail_weight) * tail_exp_k + (1.0 - float(tail_weight)) * seq_ema_exp_k
        routed_k = 1 if s_turn < tau_12 else (2 if s_turn < tau_24 else 4)
        return s_turn, routed_k


def _cuda_turn_decide(
    br: DoryL4Bridge,
    packed: dict[str, Any],
    h13_f16: Any,
    workspace: Any,
    out_score: Any,
    out_routed_k: Any,
    *,
    prompt_len: int | None = None,
    router_tau: float = 1.0,
    tail_weight: float = DEFAULT_TAIL_WEIGHT,
    tail_window: int = DEFAULT_TAIL_WINDOW,
    tau_12: float = DEFAULT_TAU_12,
    tau_24: float = DEFAULT_TAU_24,
    hard_pin_ctx_tokens: int = DEFAULT_HARD_PIN_CTX,
    is_compaction_turn: bool = False,
    stream: int = 0,
) -> tuple[float, int]:
    import torch

    p_len = int(h13_f16.shape[0]) if prompt_len is None else int(prompt_len)
    br.router_v2_decide_f16(
        0 if h13_f16 is None else h13_f16.data_ptr(),
        packed["w_proj_f16"].data_ptr(),
        packed["proj_b_f32"].data_ptr(),
        packed["bn_w_f32"].data_ptr(),
        packed["bn_b_f32"].data_ptr(),
        packed["gate_w_f16"].data_ptr(),
        packed["gate_b_f32"].data_ptr(),
        packed["out_w_f16"].data_ptr(),
        packed["depth_values_f32"].data_ptr(),
        0 if workspace is None else workspace.data_ptr(),
        out_score.data_ptr(),
        out_routed_k.data_ptr(),
        prompt_len=p_len,
        d_model=packed["d_model"],
        d_mid=packed["d_mid"],
        n_classes=packed["n_classes"],
        alpha_ema=packed["alpha_ema"],
        rms_eps=packed["rms_eps"],
        router_tau=router_tau,
        tail_weight=tail_weight,
        tail_window=tail_window,
        tau_12=tau_12,
        tau_24=tau_24,
        hard_pin_ctx_tokens=hard_pin_ctx_tokens,
        is_compaction_turn=is_compaction_turn,
        stream=stream,
    )
    torch.cuda.synchronize(out_score.device)
    return float(out_score.item()), int(out_routed_k.item())


def _time_cuda_us(fn: Any, device: Any, warmup: int, iters: int) -> tuple[float, float]:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    times_us: list[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        times_us.append(ev0.elapsed_time(ev1) * 1000.0)
    times_us.sort()
    p50 = statistics.median(times_us)
    p95 = times_us[min(len(times_us) - 1, int(0.95 * len(times_us)))]
    return p50, p95


def _load_real_checkpoint(ckpt_path: Path, device: Any) -> ContextEMADory2Router:
    import torch

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("router_state_dict") or ck.get("state_dict")
    router = ContextEMADory2Router(
        hidden_size=int(ck["hidden_size"]),
        k_values=tuple(int(x) for x in ck["k_values"]),
        rank=int(ck["rank"]),
        alpha_ema=float(ck["alpha_ema"]),
    )
    router.load_state_dict(sd)
    return router.to(device=device).eval()


def run_parity_suite(
    br: DoryL4Bridge,
    device: Any,
    max_err_tol: float = 5e-4,
    ckpt_dir: Path | None = None,
) -> None:
    import torch

    stream = torch.cuda.current_stream(device).cuda_stream
    out_score = torch.empty((1,), device=device, dtype=torch.float32)
    out_routed_k = torch.empty((1,), device=device, dtype=torch.int32)

    print("=== [1/3] Random Weights Parity (C in {2,3,4}, P in {1,7,16,31,32,64,128,129,256,1024}) ===")
    max_rand_err = 0.0
    total_cases = 0
    for k_vals in ((2, 4), (1, 2, 4), (1, 2, 3, 4)):
        torch.manual_seed(100 + len(k_vals))
        router = ContextEMADory2Router(
            hidden_size=3072,
            k_values=k_vals,
            rank=64,
            alpha_ema=0.15,
        ).to(device=device).eval()
        # Give realistic non-trivial weights across all layers so softmax / gate / skip are all active.
        with torch.no_grad():
            router.norm.weight.uniform_(0.85, 1.15)
            router.down_proj.bias.normal_(0.0, 0.02)
            router.bottleneck_norm.weight.uniform_(0.95, 1.25)
            router.bottleneck_norm.bias.normal_(0.0, 0.05)
            router.gate_proj.bias.normal_(0.0, 0.05)
            router.out_proj.weight.normal_(0.0, 0.15)
            router.skip_proj.weight.normal_(0.0, 0.015)
            router.skip_proj.bias.normal_(0.0, 0.4)

        packed = pack_router_v2_weights(router, device=device)
        kb = packed["total_bytes"] / 1024.0
        assert packed["total_bytes"] <= int(1.25 * 1024 * 1024), f"Weight footprint {kb:.1f} KB > 1.25 MB"

        p_list = (1, 7, 16, 31, 32, 64, 128, 129, 256, 1024)
        ws = torch.empty((max(p_list), 2 * (packed["d_mid"] + packed["n_classes"])), device=device, dtype=torch.float32)

        case_max_err = 0.0
        for p_len in p_list:
            gen = torch.Generator(device=device)
            gen.manual_seed(1000 + 17 * len(k_vals) + p_len)
            h13 = (torch.randn((p_len, 3072), generator=gen, device=device, dtype=torch.float16) * 0.8).contiguous()
            ref_s, ref_k = _reference_turn_decide(router, h13)
            got_s, got_k = _cuda_turn_decide(
                br, packed, h13, ws, out_score, out_routed_k, stream=stream,
            )
            err = abs(got_s - ref_s)
            case_max_err = max(case_max_err, err)
            max_rand_err = max(max_rand_err, err)
            total_cases += 1
            assert err < max_err_tol, (
                f"Random C={len(k_vals)} P={p_len}: ref={ref_s:.6f} got={got_s:.6f} err={err:.2e} >= {max_err_tol:.1e}"
            )
            assert got_k == ref_k, (
                f"Random C={len(k_vals)} P={p_len}: routed_k mismatch ref={ref_k} got={got_k} (ref_s={ref_s:.6f}, got_s={got_s:.6f})"
            )
        print(
            f"  [PASS] Random k_values={list(k_vals)} weights={kb:.1f} KB: "
            f"{len(p_list)} lengths, max |s_err|={case_max_err:.2e}, 100% K match"
        )

    print(f"  Summary: {total_cases}/{total_cases} random cases PASS (max |s_err|={max_rand_err:.2e} < {max_err_tol:.1e})")

    print("\n=== [2/3] Optional Checkpoint Parity + O(1) Hard Pins ===")
    router_3w: ContextEMADory2Router | None = None
    if ckpt_dir is not None and ckpt_dir.is_dir():
        ckpts = [
            ckpt_dir / "p1a_router_v2_3way.pt",
            ckpt_dir / "p1a_router_v2_floor2.pt",
            ckpt_dir / "p1a_router_v2_4way.pt",
        ]
        for ck_path in ckpts:
            if not ck_path.is_file():
                continue
            router = _load_real_checkpoint(ck_path, device)
            if ck_path.name == "p1a_router_v2_3way.pt":
                router_3w = router
            packed = pack_router_v2_weights(router, device=device)
            kb = packed["total_bytes"] / 1024.0
            assert packed["total_bytes"] <= int(1.25 * 1024 * 1024), f"Weight footprint {kb:.1f} KB > 1.25 MB"

            p_list = (16, 64, 256, 1024)
            ws = torch.empty((max(p_list), 2 * (packed["d_mid"] + packed["n_classes"])), device=device, dtype=torch.float32)

            errs: list[float] = []
            k_matches = 0
            k_total = 0
            for p_len in p_list:
                for trial in range(3):
                    gen = torch.Generator(device=device)
                    gen.manual_seed(5000 + p_len * 13 + trial)
                    scale = (0.5, 1.0, 2.0)[trial]
                    h13 = (torch.randn((p_len, 3072), generator=gen, device=device, dtype=torch.float16) * scale).contiguous()
                    ref_s, ref_k = _reference_turn_decide(router, h13)
                    got_s, got_k = _cuda_turn_decide(
                        br, packed, h13, ws, out_score, out_routed_k, stream=stream,
                    )
                    err = abs(got_s - ref_s)
                    errs.append(err)
                    assert err < max_err_tol, (
                        f"{ck_path.name} P={p_len} trial={trial}: ref={ref_s:.6f} got={got_s:.6f} err={err:.2e}"
                    )
                    assert got_k == ref_k, (
                        f"{ck_path.name} P={p_len} trial={trial}: K mismatch ref={ref_k} got={got_k}"
                    )
                    k_matches += 1
                    k_total += 1
            print(
                f"  [PASS] {ck_path.name:<24s} (C={packed['n_classes']}, weights={kb:.1f} KB): "
                f"max |s_err|={max(errs):.2e}, mean |s_err|={statistics.mean(errs):.2e}, "
                f"K-decision match={k_matches}/{k_total} (100%)"
            )
    else:
        print("  [SKIP] No --ckpt-dir provided; running hard-pin and benchmark checks on synthetic 3-way weights.")

    if router_3w is None:
        torch.manual_seed(103)
        router_3w = ContextEMADory2Router(hidden_size=3072, k_values=(1, 2, 4), rank=64, alpha_ema=0.15).to(device=device).eval()
    packed_3w = pack_router_v2_weights(router_3w, device=device)

    for label, p_len, is_comp in (
        ("P=32768 (>= hard_pin_ctx_tokens)", 32768, False),
        ("P=65536 (>= hard_pin_ctx_tokens)", 65536, False),
        ("is_compaction_turn=True (P=64)", 64, True),
    ):
        out_score.fill_(-1.0)
        out_routed_k.fill_(-1)
        got_s, got_k = _cuda_turn_decide(
            br, packed_3w, None, None, out_score, out_routed_k,
            prompt_len=p_len, is_compaction_turn=is_comp, stream=stream,
        )
        assert got_s == 4.0 and got_k == 4, f"Hard pin failed for {label}: score={got_s}, k={got_k}"
        print(f"  [PASS] O(1) Hard Pin [{label}]: score={got_s:.1f}, routed_k={got_k} (null h13/ws)")


def run_benchmark(
    br: DoryL4Bridge,
    device: Any,
    warmup: int,
    iters: int,
    ckpt_dir: Path | None = None,
) -> None:
    import torch

    if ckpt_dir is not None and (ckpt_dir / "p1a_router_v2_3way.pt").is_file():
        router = _load_real_checkpoint(ckpt_dir / "p1a_router_v2_3way.pt", device)
    else:
        torch.manual_seed(103)
        router = ContextEMADory2Router(hidden_size=3072, k_values=(1, 2, 4), rank=64, alpha_ema=0.15).to(device=device).eval()
    packed = pack_router_v2_weights(router, device=device)
    stream = torch.cuda.current_stream(device).cuda_stream

    out_score = torch.empty((1,), device=device, dtype=torch.float32)
    out_routed_k = torch.empty((1,), device=device, dtype=torch.int32)
    ws = torch.empty((1024, 2 * (packed["d_mid"] + packed["n_classes"])), device=device, dtype=torch.float32)

    print(
        f"\n=== [3/3] Live CUDA-Event Latency Microbenchmark on {torch.cuda.get_device_name(0)} "
        f"(weights={packed['total_bytes']/1024.0:.1f} KB, warmup={warmup}, iters={iters}) ==="
    )
    print(
        f"  {'Case':<24s} | {'CUDA p50 (us)':>13s} | {'CUDA p95 (us)':>13s} | "
        f"{'PyTorch p50 (us)':>16s} | {'Speedup':>8s}"
    )

    # Stabilize GPU clocks
    h_warm = torch.randn((256, 3072), device=device, dtype=torch.float16).contiguous()
    for _ in range(100):
        br.router_v2_decide_f16(
            h_warm.data_ptr(),
            packed["w_proj_f16"].data_ptr(), packed["proj_b_f32"].data_ptr(),
            packed["bn_w_f32"].data_ptr(), packed["bn_b_f32"].data_ptr(),
            packed["gate_w_f16"].data_ptr(), packed["gate_b_f32"].data_ptr(),
            packed["out_w_f16"].data_ptr(), packed["depth_values_f32"].data_ptr(),
            ws.data_ptr(), out_score.data_ptr(), out_routed_k.data_ptr(),
            prompt_len=256, d_model=3072, d_mid=64, n_classes=3, stream=stream,
        )
    torch.cuda.synchronize(device)

    for p_len in (64, 256, 512, 1024):
        h13 = torch.randn((p_len, 3072), device=device, dtype=torch.float16).contiguous()

        def run_cuda() -> None:
            br.router_v2_decide_f16(
                h13.data_ptr(),
                packed["w_proj_f16"].data_ptr(), packed["proj_b_f32"].data_ptr(),
                packed["bn_w_f32"].data_ptr(), packed["bn_b_f32"].data_ptr(),
                packed["gate_w_f16"].data_ptr(), packed["gate_b_f32"].data_ptr(),
                packed["out_w_f16"].data_ptr(), packed["depth_values_f32"].data_ptr(),
                ws.data_ptr(), out_score.data_ptr(), out_routed_k.data_ptr(),
                prompt_len=p_len, d_model=3072, d_mid=64, n_classes=3, stream=stream,
            )

        def run_torch() -> None:
            with torch.inference_mode():
                out = router(h13.unsqueeze(0), tau=1.0, hard=True, use_gumbel=False)
                exp_k = out.expected_k[0].float()
                tail_n = min(p_len, 32)
                w_tail = torch.linspace(0.5, 1.5, tail_n, device=device, dtype=torch.float32)
                w_tail = w_tail / w_tail.sum()
                _ = 0.65 * (exp_k[-tail_n:] * w_tail).sum() + 0.35 * causal_ema_scan(
                    exp_k.view(1, p_len, 1), alpha=0.15
                )[0][0, -1, 0]

        c_p50, c_p95 = _time_cuda_us(run_cuda, device, warmup, iters)
        t_p50, _ = _time_cuda_us(run_torch, device, max(10, warmup // 2), max(20, iters // 2))
        print(
            f"  {'P=' + str(p_len):<24s} | {c_p50:13.2f} | {c_p95:13.2f} | "
            f"{t_p50:16.2f} | {t_p50 / max(c_p50, 1e-6):7.2f}x"
        )

    # Hard-pin latency
    def run_pin_ctx() -> None:
        br.router_v2_decide_f16(
            0, packed["w_proj_f16"].data_ptr(), packed["proj_b_f32"].data_ptr(),
            packed["bn_w_f32"].data_ptr(), packed["bn_b_f32"].data_ptr(),
            packed["gate_w_f16"].data_ptr(), packed["gate_b_f32"].data_ptr(),
            packed["out_w_f16"].data_ptr(), packed["depth_values_f32"].data_ptr(),
            0, out_score.data_ptr(), out_routed_k.data_ptr(),
            prompt_len=32768, d_model=3072, d_mid=64, n_classes=3, stream=stream,
        )

    def run_pin_comp() -> None:
        br.router_v2_decide_f16(
            0, packed["w_proj_f16"].data_ptr(), packed["proj_b_f32"].data_ptr(),
            packed["bn_w_f32"].data_ptr(), packed["bn_b_f32"].data_ptr(),
            packed["gate_w_f16"].data_ptr(), packed["gate_b_f32"].data_ptr(),
            packed["out_w_f16"].data_ptr(), packed["depth_values_f32"].data_ptr(),
            0, out_score.data_ptr(), out_routed_k.data_ptr(),
            prompt_len=64, d_model=3072, d_mid=64, n_classes=3,
            is_compaction_turn=True, stream=stream,
        )

    for name, fn in (("HardPin P=32768", run_pin_ctx), ("HardPin compaction", run_pin_comp)):
        p50, p95 = _time_cuda_us(fn, device, warmup, iters)
        print(f"  {name:<24s} | {p50:13.2f} | {p95:13.2f} | {'N/A (O(1))':>16s} | {'O(1)':>8s}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify & benchmark native CUDA ContextEMADory2Router")
    ap.add_argument("--lib", type=str, default=str(CUDA_L4_DIR / "build/libdory_l4.so"))
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Optional directory containing router_v2 *.pt checkpoints")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--tol", type=float, default=5e-4)
    args = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("FAIL: CUDA device not available.")
        return 1

    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)} (arch={detect_cuda_arch()}), lib={args.lib}")

    with DoryL4Bridge(args.lib) as br:
        run_parity_suite(br, device, max_err_tol=args.tol, ckpt_dir=args.ckpt_dir)
        run_benchmark(br, device, warmup=args.warmup, iters=args.iters, ckpt_dir=args.ckpt_dir)

    print("\n=== ALL ROUTER V2 CUDA PARITY, HARD-PIN & LATENCY CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
