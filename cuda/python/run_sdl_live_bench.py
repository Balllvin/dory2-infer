#!/usr/bin/env python3
"""Real-Weight End-to-End Self-Built SDL (Super Dynamic Looping) Benchmark Runner.

100% clean inference-only runner (MIT-clean) built directly on `cuda/python/sdl_engine.py`,
`cuda/python/dory2_torch.py`, and `cuda/python/dory2_triton_gdp.py`.

Features:
  - Physics-only context limits computed dynamically via `compute_physical_context_limit`
    from `config.json` + free GPU VRAM (ZERO artificial `max_new_tokens` cap in live runs!).
  - Strict `detect_genuine_repetition_loop` termination (Natural Thinking ONLY).
  - Head-to-head self-built comparison across:
      * `sdl_hybrid_v1`: `K=4` during `<think>` (or escalated via exact 4-pass+Coda WY backfill
        from `h_13` ring) -> automatic `Mode C Deep-Anchor K=2` (`(0,3)->(0,1)`) after `</think>`
        for coding/math OR `Mode B a=4 + 3-tok conv1d grace` (`K=1`) + zero-FLOP entropy/margin
        1-token `K=4` fallback guard!
      * `sdl_full_bidir`: Full mid-generation bidirectional `K=1 <-> K=2 <-> K=4` driven by
        `StructuralFSM` + `Rank32DualTapTriggerProbe` + `AsymmetricHysteresisController` +
        exact 4-pass+Coda WY backfill + `JuDiStrictMaskSVB` (`P_4 > 0.90, tau_KL <= 0.004`)
        or `FourGateSBOKVerifier` verification!
      * `fixed_k4`, `fixed_k2`, `fixed_k1` baselines on identical prompts!
  - End-to-end self-built benchmarks:
      1. BigCodeBench-Hard (`bcb_v014_verified.jsonl`, default 15 tasks) Pass@1 + `lambda = L_sdl / L_k4`
         + wall-clock & tokens-to-solution speedup.
      2. Synthetic Long-Context UUID Needle-in-`K=1`-Gap Continuity Check proving 100% state
         retention across `K=1 -> Backfill -> K=4` vs naive unbackfilled skipping.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

_PY_DIR = Path(__file__).resolve().parent
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import torch
import torch.nn.functional as F

try:
    import dory2_torch as d2t
    from sdl_engine import (
        AsymmetricHysteresisController,
        FourGateSBOKVerifier,
        JuDiStrictMaskSVB,
        Rank32DualTapTriggerProbe,
        SDLEngine,
        SDLRequestState,
        StructuralFSM,
        ieee_fp32_guard,
    )
    from train_sdl_probe import load_sdl_probe_checkpoint
except ImportError:
    from . import dory2_torch as d2t
    from .sdl_engine import (
        AsymmetricHysteresisController,
        FourGateSBOKVerifier,
        JuDiStrictMaskSVB,
        Rank32DualTapTriggerProbe,
        SDLEngine,
        SDLRequestState,
        StructuralFSM,
        ieee_fp32_guard,
    )
    from .train_sdl_probe import load_sdl_probe_checkpoint


VALID_BENCH_MODES = ("fixed_k4", "fixed_k2", "fixed_k1", "sdl_hybrid_v1", "sdl_full_bidir")
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


# =============================================================================
# Token-ID Mapping & Physics-Only Context Helpers
# =============================================================================

@dataclass
class SDLSpecialTokenIDs:
    eos_id: int
    think_open_ids: tuple[int, ...] = ()
    think_close_ids: tuple[int, ...] = ()
    tool_open_ids: tuple[int, ...] = ()
    tool_close_ids: tuple[int, ...] = ()
    json_open_ids: tuple[int, ...] = ()
    json_close_ids: tuple[int, ...] = ()
    closed_delim_ids: tuple[int, ...] = ()
    red_zone_ids: tuple[int, ...] = ()


def resolve_special_token_ids(tokenizer: Any, *, fallback_eos: int = 11) -> SDLSpecialTokenIDs:
    """Resolve special delimiter / tag token IDs cleanly from any HF or mock tokenizer."""
    eos = int(getattr(tokenizer, "eos_token_id", None) or fallback_eos)

    def _single_or_last(text: str) -> tuple[int, ...]:
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
            return (int(ids[-1]),) if ids else ()
        except Exception:
            return ()

    def _single_only(texts: Sequence[str]) -> tuple[int, ...]:
        out: list[int] = []
        for s in texts:
            try:
                ids = tokenizer.encode(s, add_special_tokens=False)
                if len(ids) == 1:
                    out.append(int(ids[0]))
            except Exception:
                pass
        return tuple(dict.fromkeys(out))

    think_open = _single_or_last("<think>")
    think_close = _single_or_last("</think>")
    tool_open = _single_or_last("<tool_call>")
    tool_close = _single_or_last("</tool_call>")
    json_open = _single_only(("{",))
    json_close = _single_only(("}",))
    closed_delim = _single_only((".", "\n", ";", "}", "]", ")"))
    red_zone = tuple(
        dict.fromkeys(
            list(think_open)
            + list(think_close)
            + list(tool_open)
            + list(tool_close)
            + list(
                _single_only(
                    ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "+", "-", "*", "/", "=", "{", "}", "[", "]", "(", ")", ";", ":", ".")
                )
            )
        )
    )
    return SDLSpecialTokenIDs(
        eos_id=eos,
        think_open_ids=think_open,
        think_close_ids=think_close,
        tool_open_ids=tool_open,
        tool_close_ids=tool_close,
        json_open_ids=json_open,
        json_close_ids=json_close,
        closed_delim_ids=closed_delim,
        red_zone_ids=red_zone,
    )


def _compute_physical_context_limit(
    cfg: Mapping[str, Any],
    free_vram_bytes: int,
    *,
    loops: int = 4,
    kv_mode: str = "per_loop",
    kv_bytes_per_elem: float = 2.0,
    batch_size: int = 1,
    reserve_frac: float = 0.80,
    min_ctx: int = 1024,
) -> int:
    """Compute max context length physically sustainable by free GPU VRAM."""
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), Mapping) else cfg
    max_pos = int(tc.get("max_position_embeddings", 262144))
    if free_vram_bytes <= 0:
        return max_pos
    layer_types = tuple(str(x) for x in tc.get("layer_types", ()))
    n_in = int(tc.get("n_input_layers", 0))
    n_rec = int(tc.get("n_recurrent_layers", 0))
    if not layer_types:
        return max_pos
    kv_mult = int(loops) if kv_mode == "per_loop" else 1
    attn_slots = sum(
        (kv_mult if n_in <= i < n_in + n_rec else 1)
        for i, t in enumerate(layer_types)
        if t == "full_attention"
    )
    gdp_slots = sum(
        (int(loops) if n_in <= i < n_in + n_rec else 1)
        for i, t in enumerate(layer_types)
        if t == "linear_attention"
    )
    n_kv = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    hv = int(tc["linear_num_value_heads"])
    v_dim = int(tc["linear_value_head_dim"])
    hk = int(tc["linear_num_key_heads"])
    k_dim = int(tc["linear_key_head_dim"])
    m_hh = int(tc.get("linear_num_householder", 3))
    conv_k = int(tc.get("linear_conv_kernel_dim", 4))
    kv_bpt = attn_slots * 2.0 * n_kv * head_dim * kv_bytes_per_elem
    mat_elems = hv * v_dim * k_dim
    conv_ch = m_hh * (hv * v_dim) + (m_hh + 1) * (hk * k_dim)
    state_bytes = gdp_slots * (mat_elems * 4 + conv_ch * max(0, conv_k - 1) * 4)
    bs = max(1, int(batch_size))
    usable = int(free_vram_bytes * reserve_frac) - bs * state_bytes
    if usable <= 0:
        return min_ctx
    phys = int(usable // max(1.0, bs * kv_bpt))
    return min(max_pos, max(min_ctx, (phys // 512) * 512))


def resolve_physics_context_limit(model: d2t.Dory2ForCausalLM, *, device: torch.device) -> int:
    """Compute physical context ceiling strictly from `model.cfg_dict` + free GPU VRAM."""
    max_pos = int(model.cfg_dict.get("max_position_embeddings", 262144))
    if device.type != "cuda":
        return max_pos
    try:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        return _compute_physical_context_limit(
            model.cfg_dict,
            int(free_bytes),
            loops=4,
            kv_mode="per_loop",
            kv_bytes_per_elem=2.0,
            batch_size=1,
        )
    except Exception:
        return max_pos


# =============================================================================
# Core Self-Built Single-Prompt SDL Generation Loop
# =============================================================================

@dataclass
class SDLGenerationResult:
    mode: str
    prompt_tokens: int
    generated_tokens: int
    generated_ids: list[int]
    text: str
    stop_reason: str  # "eos" | "repetition_loop" | "physics_context_limit" | "debug_step_limit"
    wall_clock_s: float
    tok_per_s: float
    mean_effective_k: float
    k_histogram: dict[int, int]
    escalations: int
    deescalations: int
    backfill_count: int
    backfill_tokens: int
    mode_b_fallbacks: int
    judi_rollbacks: int
    sbok_relaxed_accepts: int
    prelude_recompute_count: int
    nan_count: int


@torch.no_grad()
def generate_self_built_sdl(
    engine: SDLEngine,
    prompt_ids: Sequence[int],
    *,
    mode: str,
    special_ids: SDLSpecialTokenIDs,
    tokenizer: Any | None = None,
    hybrid_post_think: str = "mode_c_k2",
    probe: Rank32DualTapTriggerProbe | None = None,
    probe_tau_1: float = 0.55,
    probe_tau_2: float = 0.65,
    bidir_verifier: str = "judi",  # "judi" | "sbok" | "none"
    physics_context_limit: int | None = None,
    debug_step_limit: int | None = None,
) -> SDLGenerationResult:
    """Run one complete self-built generation trajectory under `mode` with zero artificial caps."""
    if mode not in VALID_BENCH_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_BENCH_MODES}")
    if hybrid_post_think not in ("mode_c_k2", "mode_b"):
        raise ValueError(f"hybrid_post_think must be 'mode_c_k2' or 'mode_b', got {hybrid_post_think!r}")

    ctx_limit = (
        resolve_physics_context_limit(engine.model, device=engine.device)
        if physics_context_limit is None
        else int(physics_context_limit)
    )
    phys_room = max(1, ctx_limit - len(prompt_ids) - 16)
    step_cap = phys_room if debug_step_limit is None else min(phys_room, int(debug_step_limit))

    # Configure per-mode initial K, de-escalation policy, FSM, hysteresis & verifier
    if mode == "fixed_k4":
        init_k, deesc_mode = 4, "mode_c_k2"
    elif mode == "fixed_k2":
        init_k, deesc_mode = 2, "mode_c_k2"
    elif mode == "fixed_k1":
        init_k, deesc_mode = 1, "mode_b"
    elif mode == "sdl_hybrid_v1":
        # Start at K=4 during <think>; switch after </think> to Mode C Deep-Anchor K=2 or Mode B a=4
        init_k, deesc_mode = 4, hybrid_post_think
    else:
        # sdl_full_bidir: bidirectional K=1 <-> K=2 <-> K=4 starting in K=1 (escalates immediately on <think>)
        init_k, deesc_mode = 1, hybrid_post_think

    req: SDLRequestState = engine.create_request(
        f"bench_{mode}",
        initial_k=init_k,
        deesc_mode=deesc_mode,
        anchor_slot=3,  # Mode B winning a=4 anchor
    )
    fsm = StructuralFSM(
        think_open_ids=special_ids.think_open_ids,
        think_close_ids=special_ids.think_close_ids,
        tool_open_ids=special_ids.tool_open_ids,
        tool_close_ids=special_ids.tool_close_ids,
        json_open_ids=special_ids.json_open_ids,
        json_close_ids=special_ids.json_close_ids,
        closed_delim_ids=special_ids.closed_delim_ids,
    )
    hyst = AsymmetricHysteresisController(
        d_min=8,
        tau_up=float(probe_tau_2),
        esc_confirm=2,
        tau_down=0.25,
        cos_converge_min=0.96,
        deesc_floor_k=2 if hybrid_post_think == "mode_c_k2" else 1,
    )
    hyst.reset(initial_k=init_k)

    judi_svb = JuDiStrictMaskSVB(p_strict_mask=0.90, tau_kl=0.004)
    sbok_ver = FourGateSBOKVerifier(red_zone_ids=special_ids.red_zone_ids)

    think_end_id = special_ids.think_close_ids[-1] if special_ids.think_close_ids else None

    t0 = time.perf_counter()
    nan_count = 0
    escalations = 0
    judi_rollbacks = 0
    sbok_relaxed = 0
    k_hist: dict[int, int] = {1: 0, 2: 0, 4: 0}

    # Prefill prompt tokens step-by-step via SDLEngine (feeding FSM state accurately)
    last_logits: torch.Tensor | None = None
    for tid in prompt_ids:
        fsm_dec = fsm.step(int(tid))
        if mode == "sdl_full_bidir" and fsm_dec.pin_k4 and req.active_k < 4:
            engine.backfill_upward(req, target_k=4, run_lm_head=False)
            escalations += 1
        last_logits, _ = engine.step_token(
            req,
            int(tid),
            enable_mode_b_fallback=(mode in ("sdl_hybrid_v1", "sdl_full_bidir")),
            enable_maintenance_flush=(mode == "sdl_full_bidir"),
        )
        if not torch.isfinite(last_logits).all():
            nan_count += 1

    assert last_logits is not None
    gen_ids: list[int] = []
    draft_tok_buf: list[int] = []
    draft_prob_buf: list[torch.Tensor] = []
    ema_surp = 0.0
    stop_reason = "physics_context_limit" if debug_step_limit is None else "debug_step_limit"
    saw_think_close_hybrid = False

    nxt = int(torch.argmax(last_logits, dim=-1).item())
    for step in range(step_cap):
        gen_ids.append(nxt)
        k_hist[req.active_k] = k_hist.get(req.active_k, 0) + 1

        if nxt == special_ids.eos_id:
            stop_reason = "eos"
            break

        # Strict repetition-loop detection (zero false positives on code/CoT)
        if step >= 47:
            is_loop, _ = d2t.detect_genuine_repetition_loop(
                gen_ids, prompt_ids, think_end_id=think_end_id
            )
            if is_loop:
                stop_reason = "repetition_loop"
                break

        fsm_dec = fsm.step(nxt)

        # Mode-specific dynamic depth transitions BEFORE stepping next token
        if mode == "sdl_hybrid_v1":
            if nxt in special_ids.think_close_ids:
                saw_think_close_hybrid = True
                if req.active_k == 4:
                    if hybrid_post_think == "mode_c_k2":
                        # Winning Arm 4b: immediate Deep-Anchor (0,3)->(0,1) K=2 post-</think>
                        engine.deescalate(req, after_think_close=True, force_immediate=True)
                    else:
                        # Winning Arm 2b: Mode B a=4 + mandatory 3-token conv1d grace window
                        engine.deescalate(req, after_think_close=True, force_immediate=False)
            elif saw_think_close_hybrid and fsm_dec.pin_k4 and req.active_k < 4:
                # Re-escalate cleanly on post-answer <tool_call> or JSON structural boundaries
                engine.backfill_upward(req, target_k=4, run_lm_head=False)
                escalations += 1

        # Step the token through SDLEngine
        step_logits, step_diag = engine.step_token(
            req,
            nxt,
            enable_mode_b_fallback=(mode in ("sdl_hybrid_v1", "sdl_full_bidir")),
            enable_maintenance_flush=(mode == "sdl_full_bidir"),
        )
        if not torch.isfinite(step_logits).all():
            nan_count += 1

        probs_cur = F.softmax(step_logits.float(), dim=-1).squeeze(0)
        if req.active_k == 1 and mode == "sdl_full_bidir":
            draft_tok_buf.append(nxt)
            draft_prob_buf.append(probs_cur.detach())

        # Full bidirectional trigger stack (`sdl_full_bidir`)
        if mode == "sdl_full_bidir":
            if probe is not None and req.last_h13 is not None and req.last_h37_pass1 is not None:
                sc = Rank32DualTapTriggerProbe.extract_online_scalars(
                    step_logits,
                    req.last_h13[:, -1, :],
                    req.last_h37_pass1[:, -1, :],
                    ema_surprisal=ema_surp,
                    mean_gdp_innov_norm=req.last_gdp_innov_norm,
                    max_forget_flush=req.last_max_forget_flush,
                    fsm_flags=fsm_dec.flags_fp32,
                )
                p_gt1_t, p_eq4_t = probe(req.last_h13[:, -1, :], req.last_h37_pass1[:, -1, :], sc)
                p_gt1 = float(p_gt1_t.item())
                p_eq4 = float(p_eq4_t.item())
            else:
                # Zero-probe entropy fallback signal
                h_norm = step_diag["entropy"] / max(1.0, math.log(max(2, step_logits.shape[-1])))
                p_gt1 = min(1.0, max(0.0, h_norm))
                p_eq4 = min(1.0, max(0.0, h_norm))

            h_dec = hyst.step(
                p_gt1=p_gt1,
                p_eq4=p_eq4,
                fsm_decision=fsm_dec,
                cos_h37_3_4=req.last_cos_3_4 if req.active_k == 4 else 1.0,
                unbackfilled_len=len(req.h13_ring),
            )

            if h_dec.target_k > req.active_k:
                # Upward escalation via exact 4-pass+Coda WY backfill + optional SVB/SBOK check
                m_buf = len(req.h13_ring)
                if (
                    bidir_verifier == "judi"
                    and m_buf > 0
                    and len(draft_tok_buf) == m_buf
                    and h_dec.target_k == 4
                ):
                    h_buf_saved = req.h13_ring.get_window(m_buf, dtype=engine.model_dtype)
                    q_stack = torch.stack(draft_prob_buf, dim=0)
                    j_res = engine.verify_and_commit_backfill_judi(
                        req, draft_tok_buf, q_stack, judi_svb, target_k=4
                    )
                    if j_res["first_reject_idx"] is not None:
                        judi_rollbacks += 1
                    acc = int(j_res["accepted_count"])
                    if acc < m_buf:
                        # Re-sync Core + Coda over the remaining already-emitted self-built tokens
                        # so Prelude/Core/Coda stay 100% length- and state-aligned!
                        rem_h = h_buf_saved[:, acc:, :]
                        engine._run_core_and_coda_once(
                            rem_h, k=4, cache=req.active_cache, run_lm_head=False, req_for_diag=req
                        )
                        req.seq_len += m_buf - acc
                        req.k4_anchor_pos = req.seq_len
                        engine._snapshot_k4_anchors(req, include_pass2=False)
                elif bidir_verifier == "sbok" and m_buf > 0 and len(draft_tok_buf) == m_buf:
                    bf_out = engine.backfill_upward(req, target_k=h_dec.target_k, run_lm_head=True)
                    if bf_out["logits"] is not None:
                        p_k4 = F.softmax(bf_out["logits"].squeeze(0).float(), dim=-1)
                        q_stack = torch.stack(draft_prob_buf, dim=0)
                        sb_dec = sbok_ver.verify(draft_tok_buf, q_stack, p_k4)
                        sbok_relaxed += len(sb_dec.relaxed_accept_indices)
                else:
                    engine.backfill_upward(req, target_k=h_dec.target_k, run_lm_head=False)
                draft_tok_buf.clear()
                draft_prob_buf.clear()
                escalations += 1
            elif h_dec.target_k < req.active_k:
                engine.deescalate(
                    req,
                    after_think_close=True,
                    force_immediate=(hybrid_post_think == "mode_c_k2"),
                )
                draft_tok_buf.clear()
                draft_prob_buf.clear()

        nxt = int(torch.argmax(step_logits, dim=-1).item())
        nll_nxt = -math.log(max(float(probs_cur[nxt].item()), 1e-12))
        ema_surp = nll_nxt if step == 0 else (0.20 * nll_nxt + 0.80 * ema_surp)

    elapsed = max(1e-6, time.perf_counter() - t0)
    n_gen = len(gen_ids)
    total_k_tok = sum(k * cnt for k, cnt in k_hist.items())
    mean_k = (total_k_tok / n_gen) if n_gen > 0 else float(init_k)

    text = ""
    if tokenizer is not None:
        try:
            text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        except Exception:
            text = ""

    return SDLGenerationResult(
        mode=mode,
        prompt_tokens=len(prompt_ids),
        generated_tokens=n_gen,
        generated_ids=gen_ids,
        text=text,
        stop_reason=stop_reason,
        wall_clock_s=round(elapsed, 4),
        tok_per_s=round(n_gen / elapsed, 2),
        mean_effective_k=round(mean_k, 4),
        k_histogram={int(k): int(v) for k, v in k_hist.items()},
        escalations=escalations,
        deescalations=req.deesc_count,
        backfill_count=req.upward_backfill_count,
        backfill_tokens=req.upward_backfill_tokens,
        mode_b_fallbacks=req.mode_b_fallback_count,
        judi_rollbacks=judi_rollbacks,
        sbok_relaxed_accepts=sbok_relaxed,
        prelude_recompute_count=req.prelude_recompute_count,
        nan_count=nan_count,
    )


# =============================================================================
# BigCodeBench-Hard Code Extraction & Sandboxed Unittest Grading
# =============================================================================

def extract_python_code(response_text: str) -> str:
    """Extract the final Python code block after `</think>` (if present)."""
    body = response_text.split("</think>")[-1] if "</think>" in response_text else response_text
    blocks = _CODE_BLOCK_RE.findall(body)
    if blocks:
        return blocks[-1].strip()
    return body.strip()


def grade_bigcodebench_solution(
    solution_code: str,
    test_code: str,
    *,
    timeout_s: float = 15.0,
) -> tuple[bool, str]:
    """Execute a BigCodeBench task solution + unittest suite in an isolated temp subprocess."""
    if not solution_code.strip():
        return False, "empty_code"
    script = f"{solution_code}\n\n{test_code}\n\nif __name__ == '__main__':\n    unittest.main(verbosity=0)\n"
    with tempfile.TemporaryDirectory(prefix="sdl_bcb_") as td:
        p = Path(td) / "test_solution.py"
        p.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(p)],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            if proc.returncode == 0:
                return True, "passed"
            tail = (proc.stderr or proc.stdout)[-400:].strip()
            return False, f"rc={proc.returncode}: {tail}"
        except subprocess.TimeoutExpired:
            return False, f"timeout_{timeout_s}s"
        except Exception as exc:
            return False, f"exec_error: {exc}"


def load_bcb_tasks(path: str | Path, num_tasks: int = 15) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            tasks.append(json.loads(line))
            if len(tasks) >= num_tasks:
                break
    return tasks


# =============================================================================
# Synthetic Long-Context UUID Needle-in-K=1-Gap Continuity Benchmark
# =============================================================================

@torch.no_grad()
def run_uuid_needle_continuity_bench(
    engine: SDLEngine,
    tokenizer: Any | None = None,
    *,
    prefix_tokens: int = 32,
    gap_filler_tokens: int = 24,
    seed: int = 777,
) -> dict[str, Any]:
    """Verify 100% UUID needle retention written EXCLUSIVELY inside a `K=1` gap across `K=1 -> Backfill -> K=4`.

    Measures:
      1. Exact state continuity (`max_ssm_err`, `max_kv_err`, `max_logit_err`) between SDL
         (which processes the UUID needle span in `K=1` then runs exact 4-pass+Coda WY backfill)
         and continuous native `K=4` from token 0.
      2. Contrast against a naive unbackfilled skipper (which freezes deep Core loops `t=1..3`
         during the `K=1` gap, corrupting deep state).
    """
    needle_uuid = f"NEEDLE-{uuid.UUID(int=seed * 1000003).hex[:12].upper()}"
    vocab_sz = int(engine.model.config.vocab_size)
    g = torch.Generator(device="cpu").manual_seed(seed)

    if tokenizer is not None:
        seg_pre = tokenizer.encode(
            f"<special_10>user\nRemember every secret code carefully. " + ("padding context " * max(1, prefix_tokens // 4)),
            add_special_tokens=False,
        )[:prefix_tokens]
        seg_needle = tokenizer.encode(
            f" SECRET_UUID={needle_uuid}. " + ("more context " * max(1, gap_filler_tokens // 4)),
            add_special_tokens=False,
        )
        seg_query = tokenizer.encode(
            " What is SECRET_UUID?<special_11>\n<special_10>assistant\n<think>\n",
            add_special_tokens=False,
        )
    else:
        seg_pre = torch.randint(4, vocab_sz - 4, (prefix_tokens,), generator=g).tolist()
        seg_needle = torch.randint(4, vocab_sz - 4, (gap_filler_tokens,), generator=g).tolist()
        seg_query = torch.randint(4, vocab_sz - 4, (8,), generator=g).tolist()

    # 1. Native continuous K=4 ground truth across seg_pre + seg_needle + seg_query
    nat_cache = engine.model.new_cache()
    with ieee_fp32_guard():
        for tid in seg_pre + seg_needle + seg_query:
            nat_logits = engine.model(
                torch.tensor([[int(tid)]], dtype=torch.long, device=engine.device),
                n_loops=4,
                kv_mode="per_loop",
                cache=nat_cache,
            )[:, -1, :]

    # 2. Naive unbackfilled skipper (runs K=1 over seg_needle without backfilling deep loops)
    naive_cache = engine.model.new_cache()
    with ieee_fp32_guard():
        for tid in seg_pre:
            engine.model(
                torch.tensor([[int(tid)]], dtype=torch.long, device=engine.device),
                n_loops=4,
                kv_mode="per_loop",
                cache=naive_cache,
            )
        for tid in seg_needle:
            engine.model(
                torch.tensor([[int(tid)]], dtype=torch.long, device=engine.device),
                n_loops=1,
                kv_mode="per_loop",
                cache=naive_cache,
            )
        for tid in seg_query:
            naive_logits = engine.model(
                torch.tensor([[int(tid)]], dtype=torch.long, device=engine.device),
                n_loops=4,
                kv_mode="per_loop",
                cache=naive_cache,
            )[:, -1, :]

    # 3. SDL engine: K=4 on seg_pre -> deescalate (Mode B a=4) -> K=1 over UUID needle -> backfill K=4 -> K=4 query
    req = engine.create_request("uuid_needle_sdl", initial_k=4, deesc_mode="mode_b", anchor_slot=3)
    for tid in seg_pre:
        engine.step_token(req, int(tid), enable_mode_b_fallback=False, enable_maintenance_flush=False)
    engine.deescalate(req, force_immediate=True)
    assert req.active_k == 1
    for tid in seg_needle:
        engine.step_token(req, int(tid), enable_mode_b_fallback=False, enable_maintenance_flush=False)
    bf_info = engine.backfill_upward(req, target_k=4, run_lm_head=False)
    assert req.active_k == 4 and bf_info["backfilled_tokens"] == len(seg_needle)
    for tid in seg_query:
        sdl_logits, _ = engine.step_token(req, int(tid), enable_mode_b_fallback=False, enable_maintenance_flush=False)

    sdl_ssm_err = max(
        (req.active_cache["gdp"][k]["ssm"].float() - nat_cache["gdp"][k]["ssm"].float()).abs().max().item()
        for k in nat_cache["gdp"]
    )
    naive_ssm_err = max(
        (naive_cache["gdp"][k]["ssm"].float() - nat_cache["gdp"][k]["ssm"].float()).abs().max().item()
        for k in nat_cache["gdp"]
    )
    sdl_kv_err = max(
        max(
            (req.active_cache["attn"][k]["k"].float() - nat_cache["attn"][k]["k"].float()).abs().max().item(),
            (req.active_cache["attn"][k]["v"].float() - nat_cache["attn"][k]["v"].float()).abs().max().item(),
        )
        for k in nat_cache["attn"]
    )
    sdl_logit_err = float((sdl_logits.float() - nat_logits.float()).abs().max().item())
    naive_logit_err = float((naive_logits.float() - nat_logits.float()).abs().max().item())
    greedy_match = int(torch.argmax(sdl_logits, dim=-1).item()) == int(torch.argmax(nat_logits, dim=-1).item())

    return {
        "needle_uuid": needle_uuid,
        "needle_gap_tokens": len(seg_needle),
        "sdl_max_ssm_err": sdl_ssm_err,
        "sdl_max_kv_err": sdl_kv_err,
        "sdl_max_logit_err": sdl_logit_err,
        "naive_skip_max_ssm_err": naive_ssm_err,
        "naive_skip_max_logit_err": naive_logit_err,
        "sdl_vs_native_k4_greedy_match": greedy_match,
        "prelude_recompute_count": req.prelude_recompute_count,
    }


# =============================================================================
# Full Benchmark Orchestrator & CLI
# =============================================================================

def run_benchmark_suite(
    model: d2t.Dory2ForCausalLM,
    tokenizer: Any,
    *,
    modes: Sequence[str] = ("fixed_k4", "fixed_k2", "fixed_k1", "sdl_hybrid_v1", "sdl_full_bidir"),
    tasks: Sequence[Mapping[str, Any]] = (),
    hybrid_post_think: str = "mode_c_k2",
    probe_ckpt: str | Path | None = None,
    bidir_verifier: str = "judi",
    run_needle_check: bool = True,
    grade_code: bool = True,
    debug_step_limit: int | None = None,
) -> dict[str, Any]:
    """Execute end-to-end self-built SDL benchmark across requested modes and return JSON receipt."""
    device = next(model.parameters()).device
    engine = SDLEngine(model, use_triton_wy=(device.type == "cuda"))
    special_ids = resolve_special_token_ids(tokenizer)
    phys_ctx = resolve_physics_context_limit(model, device=device)

    probe: Rank32DualTapTriggerProbe | None = None
    tau_1, tau_2 = 0.55, 0.65
    if probe_ckpt is not None:
        probe, pmeta = load_sdl_probe_checkpoint(probe_ckpt, device=device)
        tau_1 = float(pmeta["thresholds"]["tau_1"])
        tau_2 = float(pmeta["thresholds"]["tau_2"])

    report: dict[str, Any] = {
        "hardware": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "dtype": str(next(model.parameters()).dtype),
            "use_triton_gdp": bool(model.use_triton_gdp),
            "physics_context_limit": phys_ctx,
        },
        "config": {
            "modes": list(modes),
            "hybrid_post_think": hybrid_post_think,
            "bidir_verifier": bidir_verifier,
            "probe_ckpt": str(probe_ckpt) if probe_ckpt is not None else None,
            "probe_tau_1": tau_1,
            "probe_tau_2": tau_2,
            "num_tasks": len(tasks),
            "debug_step_limit": debug_step_limit,
        },
        "modes": {},
    }

    if run_needle_check:
        report["uuid_needle_continuity"] = run_uuid_needle_continuity_bench(engine, tokenizer)

    for mode in modes:
        per_task: list[dict[str, Any]] = []
        n_passed = 0
        total_toks = 0
        total_wall = 0.0
        total_k_weighted = 0.0
        total_esc = 0
        total_deesc = 0
        total_bf = 0
        total_bf_toks = 0
        total_fb = 0
        total_judi = 0
        total_sbok = 0
        total_nans = 0
        total_loops = 0

        for idx, task in enumerate(tasks):
            raw_p = str(task.get("prompt", ""))
            chat_p = (
                raw_p
                if "<special_10>user" in raw_p
                else f"<special_10>user\n{raw_p}<special_11>\n<special_10>assistant\n<think>\n"
            )
            p_ids = tokenizer.encode(chat_p, add_special_tokens=False)
            gen = generate_self_built_sdl(
                engine,
                p_ids,
                mode=mode,
                special_ids=special_ids,
                tokenizer=tokenizer,
                hybrid_post_think=hybrid_post_think,
                probe=probe,
                probe_tau_1=tau_1,
                probe_tau_2=tau_2,
                bidir_verifier=bidir_verifier,
                physics_context_limit=phys_ctx,
                debug_step_limit=debug_step_limit,
            )

            passed = False
            grade_note = "ungraded"
            if grade_code and "test" in task:
                code = extract_python_code(gen.text)
                passed, grade_note = grade_bigcodebench_solution(code, str(task["test"]))
                if passed:
                    n_passed += 1

            total_toks += gen.generated_tokens
            total_wall += gen.wall_clock_s
            total_k_weighted += gen.mean_effective_k * max(1, gen.generated_tokens)
            total_esc += gen.escalations
            total_deesc += gen.deescalations
            total_bf += gen.backfill_count
            total_bf_toks += gen.backfill_tokens
            total_fb += gen.mode_b_fallbacks
            total_judi += gen.judi_rollbacks
            total_sbok += gen.sbok_relaxed_accepts
            total_nans += gen.nan_count
            if gen.stop_reason == "repetition_loop":
                total_loops += 1

            per_task.append(
                {
                    "task_id": str(task.get("task_id", f"task_{idx}")),
                    "passed": passed,
                    "grade_note": grade_note,
                    "generated_tokens": gen.generated_tokens,
                    "wall_clock_s": gen.wall_clock_s,
                    "tok_per_s": gen.tok_per_s,
                    "mean_effective_k": gen.mean_effective_k,
                    "stop_reason": gen.stop_reason,
                    "escalations": gen.escalations,
                    "deescalations": gen.deescalations,
                    "backfill_count": gen.backfill_count,
                    "backfill_tokens": gen.backfill_tokens,
                    "nan_count": gen.nan_count,
                }
            )

        n_t = max(1, len(tasks))
        report["modes"][mode] = {
            "pass_at_1": round(n_passed / n_t, 4) if grade_code else None,
            "n_passed": n_passed,
            "n_tasks": len(tasks),
            "total_generated_tokens": total_toks,
            "mean_tokens": round(total_toks / n_t, 2),
            "total_wall_clock_s": round(total_wall, 3),
            "agg_tok_per_s": round(total_toks / max(1e-6, total_wall), 2),
            "mean_effective_k": round(total_k_weighted / max(1, total_toks), 4),
            "escalations": total_esc,
            "deescalations": total_deesc,
            "backfill_count": total_bf,
            "backfill_tokens": total_bf_toks,
            "mode_b_fallbacks": total_fb,
            "judi_rollbacks": total_judi,
            "sbok_relaxed_accepts": total_sbok,
            "repetition_loop_stops": total_loops,
            "nan_count": total_nans,
            "tasks": per_task,
        }

    # Compute comparative length ratio lambda = L_mode / L_k4 & wall-clock / tokens-to-solution speedup
    if "fixed_k4" in report["modes"]:
        k4 = report["modes"]["fixed_k4"]
        k4_toks = max(1, int(k4["total_generated_tokens"]))
        k4_wall = max(1e-6, float(k4["total_wall_clock_s"]))
        k4_pass = max(1, int(k4["n_passed"])) if k4["n_passed"] else 0
        for mode, mdata in report["modes"].items():
            m_toks = max(1, int(mdata["total_generated_tokens"]))
            m_wall = max(1e-6, float(mdata["total_wall_clock_s"]))
            mdata["length_ratio_lambda"] = round(m_toks / k4_toks, 4)
            mdata["wall_speedup_vs_k4"] = round(k4_wall / m_wall, 4)
            if k4_pass > 0 and mdata["n_passed"] > 0:
                t_sol_k4 = k4_wall / k4_pass
                t_sol_m = m_wall / int(mdata["n_passed"])
                mdata["time_to_solution_speedup_vs_k4"] = round(t_sol_k4 / t_sol_m, 4)
            else:
                mdata["time_to_solution_speedup_vs_k4"] = None

    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="End-to-End Self-Built SDL Live Benchmark Runner (CUDA).")
    ap.add_argument("--model-dir", type=str, required=True, help="Path to Dory 2.0 safetensors directory.")
    ap.add_argument("--bcb-jsonl", type=str, default="results/bcb_v014_verified.jsonl")
    ap.add_argument("--num-bcb-tasks", type=int, default=15)
    ap.add_argument(
        "--modes",
        type=str,
        default="fixed_k4,fixed_k2,fixed_k1,sdl_hybrid_v1,sdl_full_bidir",
        help="Comma-separated modes to evaluate.",
    )
    ap.add_argument("--hybrid-post-think", type=str, default="mode_c_k2", choices=("mode_c_k2", "mode_b"))
    ap.add_argument("--probe-ckpt", type=str, default=None, help="Optional trained sdl_trigger_probe.pt path.")
    ap.add_argument("--bidir-verifier", type=str, default="judi", choices=("judi", "sbok", "none"))
    ap.add_argument("--out-json", type=str, required=True, help="Output JSON receipt path.")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float32"))
    ap.add_argument("--skip-needle", action="store_true")
    ap.add_argument("--no-grade", action="store_true")
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer

    dt = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = d2t.Dory2ForCausalLM.from_pretrained_safetensors(
        args.model_dir,
        dtype=dt,
        device=args.device,
        use_triton_gdp=args.device.startswith("cuda"),
    )
    model.eval()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    tasks = load_bcb_tasks(args.bcb_jsonl, num_tasks=args.num_bcb_tasks) if args.num_bcb_tasks > 0 else []

    report = run_benchmark_suite(
        model,
        tok,
        modes=modes,
        tasks=tasks,
        hybrid_post_think=args.hybrid_post_think,
        probe_ckpt=args.probe_ckpt,
        bidir_verifier=args.bidir_verifier,
        run_needle_check=not args.skip_needle,
        grade_code=not args.no_grade,
        debug_step_limit=None,  # ZERO artificial token cap on live runs!
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {
        k: {
            "pass_at_1": v["pass_at_1"],
            "mean_tokens": v["mean_tokens"],
            "lambda": v.get("length_ratio_lambda"),
            "wall_speedup_vs_k4": v.get("wall_speedup_vs_k4"),
            "mean_effective_k": v["mean_effective_k"],
            "nan_count": v["nan_count"],
        }
        for k, v in report["modes"].items()
    }
    print(json.dumps({"out_json": str(out_p), "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
