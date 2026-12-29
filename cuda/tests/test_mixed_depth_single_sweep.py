#!/usr/bin/env python3
"""Parity and lifecycle tests for Zero-Copy Prefix-Descending Single-Sweep Mixed-Depth Decode.

Verifies:
  1. Cache-free mixed-depth forward (both sorted and auto-permuted) matches solo K=1/2/4.
  2. Prefill + multi-step decode with mixed {K=4, K=2, K=1} + unequal prompt lengths matches
     solo K=1/2/4 in FP32 (< 1e-4) and CUDA FP16 with M=16 `_decode_linear` padding (< 1e-3),
     for both `per_loop` and `last_loop` KV modes.
  3. Dynamic `slice_cache` compaction across every exit order (K=1 exits, K=2 exits, partial K=4
     exits, all K=4 exit -> drops (i,2..3) keys, all K>=2 exit -> drops (i,1) keys) preserves
     descending order, trims left-pad columns, frees VRAM, and matches solo runs.
  4. `serve_bf16_openai_fixed.BF16BatchEngine._process_batch` runs mixed {1, 4, 2} requests in
     ONE concurrent single-sweep decode loop (no serial `prepared_by_k` draining) with exact
     output parity against solo requests.
"""

from __future__ import annotations

import importlib.util
import os
import queue
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import torch

CUDA_DIR = Path(__file__).resolve().parents[1]
if str(CUDA_DIR / "python") not in sys.path:
    sys.path.insert(0, str(CUDA_DIR / "python"))

from dory2_torch import Dory2ForCausalLM  # noqa: E402


def _tiny_cfg() -> dict[str, Any]:
    return {
        "hidden_size": 128,
        "intermediate_size": 512,
        "vocab_size": 256,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_num_value_heads": 8,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_num_householder": 3,
        "linear_conv_kernel_dim": 4,
        "rms_norm_eps": 1e-5,
        "loop_conditioning_hidden_size": 32,
        "loop_adapter_rank": 16,
        "loop_conditioning_max_loops": 4,
        "n_input_layers": 2,
        "n_recurrent_layers": 3,
        "n_output_layers": 2,
        "layer_types": [
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
            "mlp",
            "linear_attention",
            "full_attention",
        ],
        "n_recurrent_loops": 4,
        "gdp_chunk_tokens": 4,
        "use_triton_gdp": False,
    }


def _build_model(device: torch.device, dtype: torch.dtype, seed: int = 2026) -> Dory2ForCausalLM:
    torch.manual_seed(seed)
    m = Dory2ForCausalLM(_tiny_cfg(), use_triton_gdp=False).to(device=device, dtype=dtype).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, 0.0, 0.02)
    return m


def _clone_cache(c: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "attn": {k: {"k": v["k"].clone(), "v": v["v"].clone()} for k, v in c["attn"].items()},
        "gdp": {k: {"conv": v["conv"].clone(), "ssm": v["ssm"].clone()} for k, v in c["gdp"].items()},
        "kv_valid_mask": None if c.get("kv_valid_mask") is None else c["kv_valid_mask"].clone(),
        "kv_pad_lens": list(c.get("kv_pad_lens") or []),
    }
    if "n_loops_per_seq" in c:
        out["n_loops_per_seq"] = list(c["n_loops_per_seq"])
    return out


@torch.inference_mode()
def test_cache_free_mixed_depth_forward_parity_sorted_and_unsorted() -> None:
    dev = torch.device("cpu")
    model = _build_model(dev, torch.float32, seed=11)
    torch.manual_seed(77)
    ids = torch.randint(0, 256, (5, 9), device=dev)
    ks_unsorted = [1, 4, 2, 4, 1]
    ks_sorted = [4, 4, 2, 1, 1]

    solo_logits = []
    for i, k in enumerate(ks_unsorted):
        solo_logits.append(model.forward(ids[i : i + 1], n_loops=k)[0])
    solo_cat = torch.stack(solo_logits, dim=0)

    mixed_unsorted = model.forward(ids, n_loops=ks_unsorted)
    assert (mixed_unsorted - solo_cat).abs().max().item() < 1e-5

    perm = [1, 3, 2, 0, 4]
    mixed_sorted = model.forward(ids[perm], n_loops=ks_sorted)
    assert (mixed_sorted - solo_cat[perm]).abs().max().item() < 1e-5


@pytest.mark.parametrize("kv_mode", ["per_loop", "last_loop"])
@torch.inference_mode()
def test_mixed_depth_cached_decode_and_dynamic_slice_parity_fp32(kv_mode: str) -> None:
    dev = torch.device("cpu")
    model = _build_model(dev, torch.float32, seed=31)
    torch.manual_seed(99)

    # Prefix-descending depths [4, 4, 2, 1] with unequal prompt lengths (longest is K=1 -> tests trim!)
    ks = [4, 4, 2, 1]
    p_lens = [13, 19, 11, 27]
    prompts = [torch.randint(0, 256, (1, ln), device=dev) for ln in p_lens]

    # Prefill solo caches
    solo_caches = []
    solo_toks = []
    for p_t, k in zip(prompts, ks):
        c = model.new_cache()
        lg = model.forward(p_t, n_loops=k, kv_mode=kv_mode, cache=c)
        solo_caches.append(c)
        solo_toks.append(int(lg[0, -1].argmax(-1).item()))

    batched_cache = model.stack_caches([_clone_cache(c) for c in solo_caches], n_loops_per_seq=ks)

    # Verify exact prefix-compacted cache batch dims (zero wasted state for t >= k_b!)
    assert batched_cache["gdp"][(0, 0)]["ssm"].shape[0] == 4  # prelude
    assert batched_cache["gdp"][(2, 0)]["ssm"].shape[0] == 4  # core t=0
    assert batched_cache["gdp"][(2, 1)]["ssm"].shape[0] == 3  # core t=1 (K=4,4,2)
    assert batched_cache["gdp"][(2, 2)]["ssm"].shape[0] == 2  # core t=2 (K=4,4)
    assert batched_cache["gdp"][(2, 3)]["ssm"].shape[0] == 2  # core t=3 (K=4,4)
    assert batched_cache["gdp"][(5, 0)]["ssm"].shape[0] == 4  # coda
    if kv_mode == "per_loop":
        assert batched_cache["attn"][(3, 0)]["k"].shape[0] == 4
        assert batched_cache["attn"][(3, 1)]["k"].shape[0] == 3
        assert batched_cache["attn"][(3, 2)]["k"].shape[0] == 2
        assert batched_cache["attn"][(3, 3)]["k"].shape[0] == 2

    active_orig = [0, 1, 2, 3]
    active_ks = list(ks)
    active_toks = list(solo_toks)

    for step in range(12):
        # Run mixed single-sweep step
        inp = torch.tensor(active_toks, dtype=torch.long, device=dev).unsqueeze(1)
        mixed_lg = model.forward(inp, n_loops=active_ks, kv_mode=kv_mode, cache=batched_cache)[:, -1, :]

        # Run each active sequence solo and compare bit-exact / < 1e-4
        next_toks = []
        for pos, (orig_i, k_i, tok_i) in enumerate(zip(active_orig, active_ks, active_toks)):
            solo_lg = model.forward(
                torch.tensor([[tok_i]], dtype=torch.long, device=dev),
                n_loops=k_i,
                kv_mode=kv_mode,
                cache=solo_caches[orig_i],
            )[0, -1]
            diff = (mixed_lg[pos] - solo_lg).abs().max().item()
            assert diff < 1e-4, f"kv_mode={kv_mode} step={step} orig={orig_i} k={k_i} diff={diff}"
            assert int(mixed_lg[pos].argmax(-1).item()) == int(solo_lg.argmax(-1).item())
            next_toks.append(int(solo_lg.argmax(-1).item()))
        active_toks = next_toks

        # Exercise dynamic `slice_cache` shrinks at steps 2, 5, 8 covering ALL depth exit orders:
        if step == 2:
            # Drop K=1 (pos 3, longest prompt 27 -> triggers left-pad trim!) => [4, 4, 2]
            keep = [0, 1, 2]
            batched_cache = model.slice_cache(batched_cache, keep)
            active_orig = [active_orig[j] for j in keep]
            active_ks = [active_ks[j] for j in keep]
            active_toks = [active_toks[j] for j in keep]
            assert batched_cache["n_loops_per_seq"] == [4, 4, 2]
            assert batched_cache["gdp"][(2, 0)]["ssm"].shape[0] == 3
            assert batched_cache["gdp"][(2, 1)]["ssm"].shape[0] == 3
            assert batched_cache["gdp"][(2, 2)]["ssm"].shape[0] == 2
        elif step == 5:
            # Drop first K=4 (pos 0) => [4, 2]
            keep = [1, 2]
            batched_cache = model.slice_cache(batched_cache, keep)
            active_orig = [active_orig[j] for j in keep]
            active_ks = [active_ks[j] for j in keep]
            active_toks = [active_toks[j] for j in keep]
            assert batched_cache["n_loops_per_seq"] == [4, 2]
            assert batched_cache["gdp"][(2, 2)]["ssm"].shape[0] == 1
            assert batched_cache["gdp"][(2, 3)]["ssm"].shape[0] == 1
        elif step == 8:
            # Drop last K=4 (pos 0) => [2]; verify (i, 2) and (i, 3) keys are DROPPED from cache!
            keep = [1]
            batched_cache = model.slice_cache(batched_cache, keep)
            active_orig = [active_orig[j] for j in keep]
            active_ks = [active_ks[j] for j in keep]
            active_toks = [active_toks[j] for j in keep]
            assert batched_cache["n_loops_per_seq"] == [2]
            assert (2, 2) not in batched_cache["gdp"]
            assert (2, 3) not in batched_cache["gdp"]
            if kv_mode == "per_loop":
                assert (3, 2) not in batched_cache["attn"]
                assert (3, 3) not in batched_cache["attn"]
            assert batched_cache["kv_valid_mask"] is None


@torch.inference_mode()
def test_mixed_depth_slice_drop_k2_and_drop_all_k4_to_k2_k1() -> None:
    """Explicitly cover dropping K=2 while keeping [4, 1], and dropping all K=4 while keeping [2, 1]."""
    dev = torch.device("cpu")
    model = _build_model(dev, torch.float32, seed=43)
    torch.manual_seed(123)
    ks = [4, 2, 1]
    prompts = [torch.randint(0, 256, (1, ln), device=dev) for ln in (15, 21, 10)]

    solo_caches = []
    solo_toks = []
    for p_t, k in zip(prompts, ks):
        c = model.new_cache()
        lg = model.forward(p_t, n_loops=k, kv_mode="per_loop", cache=c)
        solo_caches.append(c)
        solo_toks.append(int(lg[0, -1].argmax(-1).item()))

    # Branch A: drop K=2 -> [4, 1]
    bc_a = model.stack_caches([_clone_cache(c) for c in solo_caches], n_loops_per_seq=ks)
    bc_a = model.slice_cache(bc_a, [0, 2])
    assert bc_a["n_loops_per_seq"] == [4, 1]
    assert bc_a["gdp"][(2, 0)]["ssm"].shape[0] == 2
    assert bc_a["gdp"][(2, 1)]["ssm"].shape[0] == 1
    assert bc_a["gdp"][(2, 2)]["ssm"].shape[0] == 1
    assert bc_a["gdp"][(2, 3)]["ssm"].shape[0] == 1

    sc_a = [_clone_cache(solo_caches[0]), _clone_cache(solo_caches[2])]
    toks_a = [solo_toks[0], solo_toks[2]]
    for _ in range(4):
        lg_m = model.forward(torch.tensor(toks_a, device=dev).unsqueeze(1), n_loops=[4, 1], kv_mode="per_loop", cache=bc_a)[:, -1]
        nxt = []
        for idx, (k_i, t_i) in enumerate(zip([4, 1], toks_a)):
            lg_s = model.forward(torch.tensor([[t_i]], device=dev), n_loops=k_i, kv_mode="per_loop", cache=sc_a[idx])[0, -1]
            assert (lg_m[idx] - lg_s).abs().max().item() < 1e-4
            nxt.append(int(lg_s.argmax(-1).item()))
        toks_a = nxt

    # Branch B: drop K=4 -> [2, 1] (must drop (2,2), (2,3), (3,2), (3,3)!)
    bc_b = model.stack_caches([_clone_cache(c) for c in solo_caches], n_loops_per_seq=ks)
    bc_b = model.slice_cache(bc_b, [1, 2])
    assert bc_b["n_loops_per_seq"] == [2, 1]
    assert (2, 2) not in bc_b["gdp"] and (2, 3) not in bc_b["gdp"]
    assert (3, 2) not in bc_b["attn"] and (3, 3) not in bc_b["attn"]
    assert bc_b["gdp"][(2, 1)]["ssm"].shape[0] == 1

    sc_b = [_clone_cache(solo_caches[1]), _clone_cache(solo_caches[2])]
    toks_b = [solo_toks[1], solo_toks[2]]
    for _ in range(4):
        lg_m = model.forward(torch.tensor(toks_b, device=dev).unsqueeze(1), n_loops=[2, 1], kv_mode="per_loop", cache=bc_b)[:, -1]
        nxt = []
        for idx, (k_i, t_i) in enumerate(zip([2, 1], toks_b)):
            lg_s = model.forward(torch.tensor([[t_i]], device=dev), n_loops=k_i, kv_mode="per_loop", cache=sc_b[idx])[0, -1]
            assert (lg_m[idx] - lg_s).abs().max().item() < 1e-4
            nxt.append(int(lg_s.argmax(-1).item()))
        toks_b = nxt


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FP16 _decode_linear M=16 parity")
@torch.inference_mode()
def test_mixed_depth_cuda_fp16_parity_with_m16_pad() -> None:
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    dev = torch.device("cuda")
    model = _build_model(dev, torch.float16, seed=55)
    torch.manual_seed(202)

    ks = [4, 4, 2, 2, 1, 1]
    p_lens = [17, 29, 13, 23, 31, 11]
    prompts = [torch.randint(0, 256, (1, ln), device=dev) for ln in p_lens]

    solo_caches = []
    solo_toks = []
    for p_t, k in zip(prompts, ks):
        c = model.new_cache()
        lg = model.forward(p_t, n_loops=k, kv_mode="per_loop", cache=c)
        solo_caches.append(c)
        solo_toks.append(int(lg[0, -1].argmax(-1).item()))

    bc = model.stack_caches([_clone_cache(c) for c in solo_caches], n_loops_per_seq=ks)
    active_orig = list(range(len(ks)))
    active_ks = list(ks)
    active_toks = list(solo_toks)

    max_seen_diff = 0.0
    for step in range(8):
        inp = torch.tensor(active_toks, dtype=torch.long, device=dev).unsqueeze(1)
        lg_m = model.forward(inp, n_loops=active_ks, kv_mode="per_loop", cache=bc)[:, -1].float()
        nxt = []
        for pos, (orig_i, k_i, t_i) in enumerate(zip(active_orig, active_ks, active_toks)):
            lg_s = model.forward(torch.tensor([[t_i]], device=dev), n_loops=k_i, kv_mode="per_loop", cache=solo_caches[orig_i])[0, -1].float()
            diff = (lg_m[pos] - lg_s).abs().max().item()
            max_seen_diff = max(max_seen_diff, diff)
            assert diff < 1e-3, f"CUDA FP16 step={step} orig={orig_i} k={k_i} diff={diff}"
            assert int(lg_m[pos].argmax(-1).item()) == int(lg_s.argmax(-1).item())
            nxt.append(int(lg_s.argmax(-1).item()))
        active_toks = nxt

        if step == 2:
            # Drop one K=4 (pos 0) and longest K=1 (pos 4, len=31) -> [4, 2, 2, 1]
            keep = [1, 2, 3, 5]
            bc = model.slice_cache(bc, keep)
            active_orig = [active_orig[j] for j in keep]
            active_ks = [active_ks[j] for j in keep]
            active_toks = [active_toks[j] for j in keep]
        elif step == 5:
            # Drop remaining K=4 (pos 0) and one K=2 (pos 1) -> [2, 1]
            keep = [2, 3]
            bc = model.slice_cache(bc, keep)
            active_orig = [active_orig[j] for j in keep]
            active_ks = [active_ks[j] for j in keep]
            active_toks = [active_toks[j] for j in keep]
            assert (2, 2) not in bc["gdp"] and (2, 3) not in bc["gdp"]

    assert max_seen_diff < 1e-3


@torch.inference_mode()
def test_mixed_depth_validation_errors() -> None:
    dev = torch.device("cpu")
    model = _build_model(dev, torch.float32, seed=7)
    c1 = model.new_cache()
    c4 = model.new_cache()
    model.forward(torch.randint(0, 256, (1, 5), device=dev), n_loops=1, cache=c1)
    model.forward(torch.randint(0, 256, (1, 5), device=dev), n_loops=4, cache=c4)

    with pytest.raises(ValueError, match="non-increasing"):
        model.stack_caches([c1, c4], n_loops_per_seq=[1, 4])

    bc = model.stack_caches([c4, c1], n_loops_per_seq=[4, 1])
    with pytest.raises(ValueError, match="non-increasing"):
        model.slice_cache(bc, [1, 0])

    with pytest.raises(ValueError, match="non-increasing"):
        model.forward(torch.tensor([[1], [2]], device=dev), n_loops=[1, 4], cache=bc)


@torch.inference_mode()
def test_serve_bf16_openai_fixed_single_sweep_mixed_batch() -> None:
    """Verify `serve_dory2_openai.py` runs mixed {1, 4, 2} in ONE concurrent sweep with exact parity."""
    srv_env = os.environ.get("DORY2_SERVE_SCRIPT", "").strip()
    srv_path = Path(srv_env) if srv_env else (CUDA_DIR / "python" / "serve_dory2_openai.py")
    if not srv_path.is_file():
        pytest.skip(f"DORY2_SERVE_SCRIPT not found: {srv_path}")
    spec = importlib.util.spec_from_file_location("serve_bf16_openai_fixed", srv_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    dev = torch.device("cpu")
    model = _build_model(dev, torch.float32, seed=88)

    class _FakeTok:
        eos_token_id = 11

        def apply_chat_template(self, msgs, **kwargs):
            return msgs[-1]["content"]

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [int(x) for x in s.split()]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " ".join(str(x) for x in ids)

    # Construct a lightweight BF16BatchEngine without loading 8GB weights
    engine = object.__new__(mod.BF16BatchEngine)
    engine.device = dev
    engine.dtype = torch.float32
    engine.max_ctx = 24  # short cap so requests (len 5..7 < 24-16) terminate cleanly
    engine.max_batch = 8
    engine.tokenizer = _FakeTok()
    engine.eos_ids = {11, 2}
    engine.think_end_id = None
    engine.stratum_override = None
    engine.req_q = queue.Queue()
    engine.model = model

    # Spy on decode-step model.forward calls (T == 1)
    decode_calls: list[Any] = []
    orig_forward = model.forward

    def _spy_forward(input_ids, *args, **kwargs):
        if int(input_ids.shape[1]) == 1 and kwargs.get("cache") is not None:
            decode_calls.append(list(kwargs["n_loops"]) if isinstance(kwargs.get("n_loops"), (list, tuple)) else kwargs.get("n_loops"))
        return orig_forward(input_ids, *args, **kwargs)

    model.forward = _spy_forward  # type: ignore[assignment]

    # Submit 3 requests in UNSORTED depth order [1, 4, 2] with different prompt lengths
    raw_prompts = [
        ("20 21 22 23 24 25", 1),      # len=6 -> max_new=18
        ("40 41 42 43 44", 4),         # len=5 -> max_new=19
        ("60 61 62 63 64 65 66", 2),   # len=7 -> max_new=17
    ]
    items = []
    for text, k_req in raw_prompts:
        ev = threading.Event()
        items.append(
            {
                "payload": {
                    "messages": [{"role": "user", "content": text}],
                    "loops": k_req,
                    "enable_thinking": False,
                },
                "event": ev,
                "result": None,
            }
        )

    engine._process_batch(items)

    # Every item must be completed with exact routed_loops metadata
    for it, (_, k_req) in zip(items, raw_prompts):
        assert it["event"].is_set()
        assert it["result"]["ok"] is True
        assert it["result"]["dory_routed_loops"] == k_req

    # Verify SINGLE-SWEEP mixed batching: first decode call MUST contain [4, 2, 1] together!
    assert len(decode_calls) > 0
    assert decode_calls[0] == [4, 2, 1], f"Expected single-sweep [4, 2, 1], got {decode_calls}"
    # Max completion is <= 19 tokens (1 from prefill + <=18 decode steps), NEVER 18+19+17=54 serial steps!
    assert len(decode_calls) <= 18, f"Expected <=18 single-sweep decode steps, got {len(decode_calls)}: {decode_calls}"

    # Verify exact token parity against solo execution for each request
    model.forward = orig_forward  # type: ignore[assignment]
    for it, (text, k_req) in zip(items, raw_prompts):
        solo_ev = threading.Event()
        solo_it = {
            "payload": {
                "messages": [{"role": "user", "content": text}],
                "loops": k_req,
                "enable_thinking": False,
            },
            "event": solo_ev,
            "result": None,
        }
        engine._process_batch([solo_it])
        assert it["result"]["content"] == solo_it["result"]["content"], (
            f"Mixed vs solo mismatch for K={k_req}: {it['result']['content']} != {solo_it['result']['content']}"
        )
        assert it["result"]["finish_reason"] == solo_it["result"]["finish_reason"]
