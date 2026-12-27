#!/usr/bin/env python3
"""Parity + edge-case + CUDA-event latency suite for M=3 Householder TreeWY CUDA kernels."""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

CUDA_L4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CUDA_L4_DIR.parent
sys.path.insert(0, str(CUDA_L4_DIR / "python"))
sys.path.insert(0, str(REPO_ROOT))

from dory_l4_bridge import DoryL4Bridge, detect_cuda_arch
from eagle3_packloop import M3TreeWYVerifier

HV = 96
H = 8
V = 32
K = 64
M = 3
KEY_EPS = 1e-6
Q_SCALE = 1.0 / math.sqrt(K)


def _node_depths(parents: Sequence[int]) -> list[int]:
    depths: list[int] = []
    for u, p in enumerate(parents):
        depths.append(1 if p < 0 else depths[p] + 1)
    return depths


def _leaf_nodes(parents: Sequence[int]) -> list[int]:
    has_child = set(p for p in parents if p >= 0)
    return [u for u in range(len(parents)) if u not in has_child]


def _make_inputs(
    batch: int,
    num_nodes: int,
    device: Any,
    *,
    seed: int,
    extreme_decay: bool = False,
) -> dict[str, Any]:
    import torch

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    s0 = (torch.randn((batch, HV, V, K), generator=gen, device=device, dtype=torch.float32) * 0.25).contiguous()
    v_raw = (torch.randn((batch, num_nodes, M, HV, V), generator=gen, device=device, dtype=torch.float32) * 0.5).contiguous()
    k_raw = (torch.randn((batch, num_nodes, M, H, K), generator=gen, device=device, dtype=torch.float32) * 0.5).contiguous()
    q_raw = (torch.randn((batch, num_nodes, H, K), generator=gen, device=device, dtype=torch.float32) * 0.5).contiguous()
    b_logits = (torch.randn((batch, num_nodes, M * HV), generator=gen, device=device, dtype=torch.float32) * 0.7).contiguous()

    if extreme_decay:
        a_in = (torch.randn((batch, num_nodes, HV), generator=gen, device=device, dtype=torch.float32) * 2.0 + 3.0).contiguous()
        A_log = (torch.randn((HV,), generator=gen, device=device, dtype=torch.float32) * 0.5 + 1.5).contiguous()
        dt_bias = (torch.randn((HV,), generator=gen, device=device, dtype=torch.float32) * 0.5 + 1.0).contiguous()
    else:
        a_in = (torch.randn((batch, num_nodes, HV), generator=gen, device=device, dtype=torch.float32) * 0.5 - 1.5).contiguous()
        A_log = (torch.randn((HV,), generator=gen, device=device, dtype=torch.float32) * 0.3 - 1.0).contiguous()
        dt_bias = (torch.randn((HV,), generator=gen, device=device, dtype=torch.float32) * 0.3 - 1.0).contiguous()

    # Exact conv_out layout [v_0..v_2 | k_0..k_2 | q] for M3TreeWYVerifier.verify_tree
    conv_out = torch.cat(
        [
            v_raw.reshape(batch, num_nodes, M * HV * V),
            k_raw.reshape(batch, num_nodes, M * H * K),
            q_raw.reshape(batch, num_nodes, H * K),
        ],
        dim=-1,
    ).contiguous()

    # Exact pre-normalized inputs for CUDA kernel (matches M3TreeWYVerifier math)
    k_norm = (k_raw / torch.sqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + KEY_EPS)).contiguous()
    q_norm = (q_raw / torch.sqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + KEY_EPS) * Q_SCALE).contiguous()
    beta = torch.sigmoid(b_logits.view(batch, num_nodes, M, HV)).contiguous()

    verifier = M3TreeWYVerifier()
    log_g = torch.stack(
        [verifier.compute_log_decay(a_in[b], A_log, dt_bias) for b in range(batch)], dim=0
    ).contiguous()

    return {
        "s0": s0,
        "v": v_raw,
        "k": k_norm,
        "q": q_norm,
        "beta": beta,
        "log_g": log_g,
        "conv_out": conv_out,
        "b_logits": b_logits,
        "a_in": a_in,
        "A_log": A_log,
        "dt_bias": dt_bias,
    }


def _check_tree_case(
    br: DoryL4Bridge,
    verifier: M3TreeWYVerifier,
    device: Any,
    name: str,
    parents: list[int],
    batch: int,
    accepted_per_batch_list: list[list[int]],
    *,
    seed: int,
    extreme_decay: bool = False,
    check_inplace: bool = False,
    check_null_vtilde: bool = False,
    tol: float = 1e-5,
) -> tuple[float, float, float]:
    import torch

    n = len(parents)
    inp = _make_inputs(batch, n, device, seed=seed, extreme_decay=extreme_decay)
    parent_t = torch.tensor(parents, device=device, dtype=torch.int32).contiguous()

    out_cuda = torch.full((batch, n, HV, V), float("nan"), device=device, dtype=torch.float32)
    vt_cuda = torch.full((batch, M * n, HV, V), float("nan"), device=device, dtype=torch.float32)
    stream = torch.cuda.current_stream(device).cuda_stream

    br.m3_treewy_verify_f32(
        inp["s0"].data_ptr(),
        parent_t.data_ptr(),
        inp["q"].data_ptr(),
        inp["k"].data_ptr(),
        inp["v"].data_ptr(),
        inp["beta"].data_ptr(),
        inp["log_g"].data_ptr(),
        out_cuda.data_ptr(),
        vt_cuda.data_ptr(),
        batch=batch,
        num_nodes=n,
        stream=stream,
    )
    torch.cuda.synchronize(device)

    assert torch.isfinite(out_cuda).all(), f"{name}: non-finite out_cuda"
    assert torch.isfinite(vt_cuda).all(), f"{name}: non-finite vt_cuda"

    # Optional NULL v_tilde check
    if check_null_vtilde:
        out_null = torch.full((batch, n, HV, V), float("nan"), device=device, dtype=torch.float32)
        br.m3_treewy_verify_f32(
            inp["s0"].data_ptr(),
            parent_t.data_ptr(),
            inp["q"].data_ptr(),
            inp["k"].data_ptr(),
            inp["v"].data_ptr(),
            inp["beta"].data_ptr(),
            inp["log_g"].data_ptr(),
            out_null.data_ptr(),
            0,
            batch=batch,
            num_nodes=n,
            stream=stream,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(out_null, out_cuda), f"{name}: NULL v_tilde output differed from non-NULL!"

    # Reference M3TreeWYVerifier across all batch items
    ref_results = []
    max_out_err = 0.0
    max_vt_err = 0.0
    for b in range(batch):
        res = verifier.verify_tree(
            conv_out=inp["conv_out"][b],
            b=inp["b_logits"][b],
            a=inp["a_in"][b],
            A_log=inp["A_log"],
            dt_bias=inp["dt_bias"],
            S0=inp["s0"][b],
            parents=parents,
            scale=Q_SCALE,
        )
        ref_results.append(res)
        o_err = float((out_cuda[b] - res.outputs).abs().max().item())
        vt_ref = res.V_tilde.transpose(0, 1).contiguous()  # [3N, HV, V]
        vt_err = float((vt_cuda[b] - vt_ref).abs().max().item())
        max_out_err = max(max_out_err, o_err)
        max_vt_err = max(max_vt_err, vt_err)

    assert max_out_err < tol, f"{name}: out max_abs_err={max_out_err:.3e} >= {tol}"
    assert max_vt_err < tol, f"{name}: v_tilde max_abs_err={max_vt_err:.3e} >= {tol}"

    # Verify reconstruct_state across every requested accepted_nodes assignment
    max_s_err = 0.0
    for acc_list in accepted_per_batch_list:
        assert len(acc_list) == batch
        acc_t = torch.tensor(acc_list, device=device, dtype=torch.int32).contiguous()
        s_out = torch.full_like(inp["s0"], float("nan"))
        br.m3_treewy_reconstruct_state_f32(
            inp["s0"].data_ptr(),
            vt_cuda.data_ptr(),
            inp["k"].data_ptr(),
            inp["log_g"].data_ptr(),
            parent_t.data_ptr(),
            acc_t.data_ptr(),
            s_out.data_ptr(),
            batch=batch,
            num_nodes=n,
            stream=stream,
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(s_out).all(), f"{name} acc={acc_list}: non-finite s_out"

        for b in range(batch):
            s_ref = verifier.reconstruct_state(ref_results[b], inp["s0"][b], acc_list[b])
            s_err = float((s_out[b] - s_ref).abs().max().item())
            max_s_err = max(max_s_err, s_err)
            assert s_err < tol, f"{name} b={b} acc={acc_list[b]}: S_a max_abs_err={s_err:.3e} >= {tol}"

        if check_inplace:
            s_inp = inp["s0"].clone().contiguous()
            br.m3_treewy_reconstruct_state_f32(
                s_inp.data_ptr(),
                vt_cuda.data_ptr(),
                inp["k"].data_ptr(),
                inp["log_g"].data_ptr(),
                parent_t.data_ptr(),
                acc_t.data_ptr(),
                s_inp.data_ptr(),
                batch=batch,
                num_nodes=n,
                stream=stream,
            )
            torch.cuda.synchronize(device)
            assert torch.equal(s_inp, s_out), f"{name} acc={acc_list}: in-place S_out != out-of-place!"

    print(
        f"  [PASS] {name:42s} B={batch} N={n:2d} | "
        f"out_err={max_out_err:.3e} vt_err={max_vt_err:.3e} S_a_err={max_s_err:.3e}"
    )
    return max_out_err, max_vt_err, max_s_err


def _time_cuda_us(fn: Any, device: Any, warmup: int, iters: int) -> tuple[float, float]:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    samples: list[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize(device)
        samples.append(ev0.elapsed_time(ev1) * 1000.0)
    samples.sort()
    p50 = statistics.median(samples)
    p95 = samples[min(len(samples) - 1, int(0.95 * len(samples)))]
    return p50, p95


def test_parity_suite(br: DoryL4Bridge, device: Any) -> None:
    verifier = M3TreeWYVerifier()
    print("=== [1/2] Exact FP32 Parity Suite vs M3TreeWYVerifier (HV=96, H=8, V=32, K=64) ===")

    # Primary 16-node branching tree with leaves at depths 4, 5, 6
    tree_16 = [-1, 0, 1, 2, 3, 4, 3, 2, 7, 8, 1, 10, 0, 12, 13, 14]
    depths_16 = _node_depths(tree_16)
    leaves_16 = _leaf_nodes(tree_16)
    print(f"  16-node branching tree leaves={leaves_16}, leaf_depths={[depths_16[u] for u in leaves_16]}")
    assert all(4 <= depths_16[u] <= 6 for u in leaves_16)

    # Verify ALL leaves + internal nodes + reject-all (-1) + in-place + NULL v_tilde
    all_nodes_and_reject = [[u] for u in leaves_16] + [[0], [2], [7], [13], [-1]]
    _check_tree_case(
        br, verifier, device,
        "16-node branching tree (ALL leaves + -1)",
        tree_16, batch=1, accepted_per_batch_list=all_nodes_and_reject,
        seed=101, check_inplace=True, check_null_vtilde=True,
    )

    # Also cross-check CUDA outputs & reconstructed S_a directly against naive sequential root-to-leaf rollout
    import torch
    inp_seq = _make_inputs(1, len(tree_16), device, seed=101)
    parent_t = torch.tensor(tree_16, device=device, dtype=torch.int32).contiguous()
    out_cuda = torch.empty((1, len(tree_16), HV, V), device=device, dtype=torch.float32)
    vt_cuda = torch.empty((1, M * len(tree_16), HV, V), device=device, dtype=torch.float32)
    stream = torch.cuda.current_stream(device).cuda_stream
    br.m3_treewy_verify_f32(
        inp_seq["s0"].data_ptr(), parent_t.data_ptr(),
        inp_seq["q"].data_ptr(), inp_seq["k"].data_ptr(), inp_seq["v"].data_ptr(),
        inp_seq["beta"].data_ptr(), inp_seq["log_g"].data_ptr(),
        out_cuda.data_ptr(), vt_cuda.data_ptr(),
        batch=1, num_nodes=len(tree_16), stream=stream,
    )
    torch.cuda.synchronize(device)
    conv_dim = verifier.conv_dim
    conv_w_id = torch.zeros((conv_dim, 4), device=device, dtype=torch.float32)
    conv_w_id[:, 3] = 1.0
    conv_st_zero = torch.zeros((conv_dim, 3), device=device, dtype=torch.float32)
    seq_max_out = 0.0
    seq_max_s = 0.0
    for leaf in leaves_16:
        path: list[int] = []
        cur = leaf
        while cur >= 0:
            path.append(cur)
            cur = tree_16[cur]
        path.reverse()
        seq_outs, seq_s, _ = verifier.naive_sequential_path_rollout(
            inp_seq["conv_out"][0], conv_w_id, conv_st_zero,
            inp_seq["b_logits"][0], inp_seq["a_in"][0],
            inp_seq["A_log"], inp_seq["dt_bias"], inp_seq["s0"][0],
            path, apply_silu=False, scale=Q_SCALE,
        )
        acc_t = torch.tensor([leaf], device=device, dtype=torch.int32).contiguous()
        s_out = torch.empty_like(inp_seq["s0"])
        br.m3_treewy_reconstruct_state_f32(
            inp_seq["s0"].data_ptr(), vt_cuda.data_ptr(),
            inp_seq["k"].data_ptr(), inp_seq["log_g"].data_ptr(),
            parent_t.data_ptr(), acc_t.data_ptr(), s_out.data_ptr(),
            batch=1, num_nodes=len(tree_16), stream=stream,
        )
        torch.cuda.synchronize(device)
        for step_idx, node_u in enumerate(path):
            o_err = float((out_cuda[0, node_u] - seq_outs[step_idx]).abs().max().item())
            seq_max_out = max(seq_max_out, o_err)
        s_err = float((s_out[0] - seq_s).abs().max().item())
        seq_max_s = max(seq_max_s, s_err)
    assert seq_max_out < 1e-5, f"Sequential rollout out_err={seq_max_out:.3e} >= 1e-5"
    assert seq_max_s < 1e-5, f"Sequential rollout S_a_err={seq_max_s:.3e} >= 1e-5"
    print(
        f"  [PASS] {'16-node vs naive sequential rollout':42s} B=1 N=16 | "
        f"out_err={seq_max_out:.3e} S_a_err={seq_max_s:.3e} (all {len(leaves_16)} leaves)"
    )

    # Batched B=4 with heterogeneous accepted leaves per batch item
    _check_tree_case(
        br, verifier, device,
        "16-node branching tree B=4 mixed leaves",
        tree_16, batch=4,
        accepted_per_batch_list=[[5, 6, 9, 11], [15, 0, -1, 5]],
        seed=202, check_inplace=True,
    )

    # Edge cases: N=1, N=8, N=12, N=15 (odd), deep chain (depth=16), wide star, forest, extreme decay
    tree_8 = [-1, 0, 1, 2, 3, 1, 5, 0]
    tree_12 = [-1, 0, 1, 2, 3, 4, 2, 6, 0, 8, 9, 8]
    tree_15 = [-1, 0, 1, 2, 3, 4, 3, 1, 7, 8, 0, 10, 11, 12, 10]
    chain_16 = [-1] + list(range(15))
    star_16 = [-1] + [0] * 15
    forest_16 = [-1, 0, 1, 2, 3, -1, 5, 6, 7, 6, -1, 10, 11, 12, 13, 10]

    _check_tree_case(br, verifier, device, "N=1 single root", [-1], batch=1, accepted_per_batch_list=[[0], [-1]], seed=301)
    _check_tree_case(br, verifier, device, "N=8 branching tree", tree_8, batch=2, accepted_per_batch_list=[[4, 6], [7, -1]], seed=302)
    _check_tree_case(br, verifier, device, "N=12 branching tree", tree_12, batch=2, accepted_per_batch_list=[[5, 7], [10, 11]], seed=303)
    _check_tree_case(br, verifier, device, "N=15 odd branching tree", tree_15, batch=2, accepted_per_batch_list=[[5, 9], [13, 14]], seed=304)
    _check_tree_case(br, verifier, device, "N=16 deep chain (depth=16)", chain_16, batch=1, accepted_per_batch_list=[[15], [7], [0]], seed=305)
    _check_tree_case(br, verifier, device, "N=16 wide star (depth=2)", star_16, batch=1, accepted_per_batch_list=[[1], [8], [15]], seed=306)
    _check_tree_case(br, verifier, device, "N=16 multi-root forest", forest_16, batch=2, accepted_per_batch_list=[[4, 8], [14, 15]], seed=307)
    _check_tree_case(
        br, verifier, device,
        "N=16 branching tree (extreme decay)",
        tree_16, batch=2, accepted_per_batch_list=[[5, 9], [11, 15]],
        seed=308, extreme_decay=True,
    )


def run_benchmark(br: DoryL4Bridge, device: Any, warmup: int, iters: int) -> None:
    import torch

    print(f"\n=== [2/2] Live CUDA-Event Latency Microbenchmark (warmup={warmup}, iters={iters}) ===")
    print(
        f"  {'B':>2s} | {'N':>2s} | {'3N':>2s} | {'Depth':>5s} | "
        f"{'Verify p50(us)':>14s} | {'Verify p95(us)':>14s} | "
        f"{'Recon p50(us)':>13s} | {'Total p50(us)':>13s}"
    )

    trees = {
        8:  ([-1, 0, 1, 2, 3, 1, 5, 0], 4),                           # leaf 4 -> depth 5
        12: ([-1, 0, 1, 2, 3, 4, 2, 6, 0, 8, 9, 8], 5),               # leaf 5 -> depth 6
        16: ([-1, 0, 1, 2, 3, 4, 3, 2, 7, 8, 1, 10, 0, 12, 13, 14], 5), # leaf 5 -> depth 6
    }

    stream = torch.cuda.current_stream(device).cuda_stream
    # Stabilize GPU boost clocks before recording latency table
    _w_inp = _make_inputs(4, 16, device, seed=499)
    _w_par = torch.tensor(trees[16][0], device=device, dtype=torch.int32).contiguous()
    _w_out = torch.empty((4, 16, HV, V), device=device, dtype=torch.float32)
    _w_vt = torch.empty((4, M * 16, HV, V), device=device, dtype=torch.float32)
    for _ in range(80):
        br.m3_treewy_verify_f32(
            _w_inp["s0"].data_ptr(), _w_par.data_ptr(),
            _w_inp["q"].data_ptr(), _w_inp["k"].data_ptr(), _w_inp["v"].data_ptr(),
            _w_inp["beta"].data_ptr(), _w_inp["log_g"].data_ptr(),
            _w_out.data_ptr(), _w_vt.data_ptr(),
            batch=4, num_nodes=16, stream=stream,
        )
    torch.cuda.synchronize(device)

    for batch in (1, 4):
        for n in (8, 12, 16):
            parents, leaf = trees[n]
            depth = _node_depths(parents)[leaf]
            inp = _make_inputs(batch, n, device, seed=500 + 10 * batch + n)
            parent_t = torch.tensor(parents, device=device, dtype=torch.int32).contiguous()
            acc_t = torch.full((batch,), leaf, device=device, dtype=torch.int32).contiguous()
            out_buf = torch.empty((batch, n, HV, V), device=device, dtype=torch.float32)
            vt_buf = torch.empty((batch, M * n, HV, V), device=device, dtype=torch.float32)
            s_out = torch.empty_like(inp["s0"])

            def run_verify() -> None:
                br.m3_treewy_verify_f32(
                    inp["s0"].data_ptr(), parent_t.data_ptr(),
                    inp["q"].data_ptr(), inp["k"].data_ptr(), inp["v"].data_ptr(),
                    inp["beta"].data_ptr(), inp["log_g"].data_ptr(),
                    out_buf.data_ptr(), vt_buf.data_ptr(),
                    batch=batch, num_nodes=n, stream=stream,
                )

            def run_recon() -> None:
                br.m3_treewy_reconstruct_state_f32(
                    inp["s0"].data_ptr(), vt_buf.data_ptr(),
                    inp["k"].data_ptr(), inp["log_g"].data_ptr(),
                    parent_t.data_ptr(), acc_t.data_ptr(), s_out.data_ptr(),
                    batch=batch, num_nodes=n, stream=stream,
                )

            def run_total() -> None:
                run_verify()
                run_recon()

            run_verify()
            torch.cuda.synchronize(device)

            v_p50, v_p95 = _time_cuda_us(run_verify, device, warmup, iters)
            r_p50, _ = _time_cuda_us(run_recon, device, warmup, iters)
            t_p50, _ = _time_cuda_us(run_total, device, warmup, iters)
            print(
                f"  {batch:2d} | {n:2d} | {3*n:2d} | {depth:5d} | "
                f"{v_p50:14.2f} | {v_p95:14.2f} | "
                f"{r_p50:13.2f} | {t_p50:13.2f}"
            )


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify M=3 Householder TreeWY CUDA kernels")
    ap.add_argument("--lib", type=Path, default=CUDA_L4_DIR / "build" / "libdory_l4.so")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available")
        return 0

    device = torch.device("cuda:0")
    print(f"=== M=3 Householder TreeWY CUDA Suite on {torch.cuda.get_device_name(0)} ({detect_cuda_arch()}) ===")
    print(f"Library: {args.lib}\n")

    with DoryL4Bridge(args.lib) as br:
        test_parity_suite(br, device)
        run_benchmark(br, device, warmup=args.warmup, iters=args.iters)

    print("\n=== ALL M=3 HOUSEHOLDER TREEWY CUDA PARITY & BENCHMARK CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
