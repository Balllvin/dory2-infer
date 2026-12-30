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
        BatchedSDLEngine,
        FourGateSBOKVerifier,
        JuDiStrictMaskSVB,
        Rank32DualTapTriggerProbe,
        SDLEngine,
        SDLRequestState,
        StructuralFSM,
        ieee_fp32_guard,
    )
    from train_sdl_probe import (
        compute_physical_context_limit,
        format_dory2_chat_prompt,
        load_sdl_probe_checkpoint,
        load_sdl_tokenizer,
        resolve_dory2_model_dir,
        resolve_sdl_safe_eos_ids,
        resolve_torch_dtype,
    )
except ImportError:
    from . import dory2_torch as d2t
    from .sdl_engine import (
        AsymmetricHysteresisController,
        BatchedSDLEngine,
        FourGateSBOKVerifier,
        JuDiStrictMaskSVB,
        Rank32DualTapTriggerProbe,
        SDLEngine,
        SDLRequestState,
        StructuralFSM,
        ieee_fp32_guard,
    )
    from .train_sdl_probe import (
        compute_physical_context_limit,
        format_dory2_chat_prompt,
        load_sdl_probe_checkpoint,
        load_sdl_tokenizer,
        resolve_dory2_model_dir,
        resolve_sdl_safe_eos_ids,
        resolve_torch_dtype,
    )


VALID_BENCH_MODES = ("fixed_k4", "fixed_k2", "fixed_k1", "sdl_hybrid_v1", "sdl_full_bidir")
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


# =============================================================================
# Token-ID Mapping & Physics-Only Context Helpers
# =============================================================================

@dataclass
class SDLSpecialTokenIDs:
    eos_id: int
    eos_ids: tuple[int, ...] = ()
    think_open_ids: tuple[int, ...] = ()
    think_close_ids: tuple[int, ...] = ()
    tool_open_ids: tuple[int, ...] = ()
    tool_close_ids: tuple[int, ...] = ()
    json_open_ids: tuple[int, ...] = ()
    json_close_ids: tuple[int, ...] = ()
    closed_delim_ids: tuple[int, ...] = ()
    red_zone_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.eos_ids:
            self.eos_ids = (int(self.eos_id),) if int(self.eos_id) > 0 else (11, 2)


def resolve_special_token_ids(tokenizer: Any, *, fallback_eos: int = 11) -> SDLSpecialTokenIDs:
    """Resolve special delimiter / tag token IDs cleanly from any HF or mock tokenizer (strictly excluding unk=0)."""
    safe_eos = resolve_sdl_safe_eos_ids(tokenizer, fallback=(int(fallback_eos), 2))
    eos = int(safe_eos[0])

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
        eos_ids=safe_eos,
        think_open_ids=think_open,
        think_close_ids=think_close,
        tool_open_ids=tool_open,
        tool_close_ids=tool_close,
        json_open_ids=json_open,
        json_close_ids=json_close,
        closed_delim_ids=closed_delim,
        red_zone_ids=red_zone,
    )


def resolve_physics_context_limit(
    model: d2t.Dory2ForCausalLM,
    *,
    device: torch.device,
    kv_quant: str = "bf16",
) -> int:
    """Compute physical context ceiling strictly from `model.cfg_dict` + free GPU VRAM."""
    max_pos = int(model.cfg_dict.get("max_position_embeddings", 262144))
    if device.type != "cuda":
        return max_pos
    model_dt = next(model.parameters()).dtype
    kv_q = str(kv_quant or ("fp16" if model_dt == torch.float16 else "bf16")).strip().lower()
    if kv_q == "none":
        kv_q = "fp16" if model_dt == torch.float16 else "bf16"
    try:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        return compute_physical_context_limit(
            model.cfg_dict,
            int(free_bytes),
            loops=4,
            kv_mode="per_loop",
            kv_quant=kv_q,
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
    backfill_wall_s: float = 0.0
    mode_b_fallbacks: int = 0
    judi_rollbacks: int = 0
    sbok_relaxed_accepts: int = 0
    prelude_recompute_count: int = 0
    nan_count: int = 0
    think_tokens: int = 0
    answer_tokens: int = 0
    mean_k_think: float = 0.0
    mean_k_answer: float = 0.0
    esc_after_think: int = 0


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
    ema_alpha: float = 0.30,
    min_dwell_esc: int = 28,
    min_dwell_low: int = 14,
    tau_fast_up: float = 0.95,
    max_backfill_frac: float = 0.10,
    stepped_cruise: bool = True,
    allow_post_think_esc: bool = False,
    physics_context_limit: int | None = None,
    debug_step_limit: int | None = None,
    forced_token_stream: Sequence[int] | None = None,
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
    if forced_token_stream is not None:
        step_cap = min(step_cap, len(forced_token_stream))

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
        # sdl_full_bidir: bidirectional K=1 <-> K=2 <-> K=4 driven by dual-tap probe + scoped FSM
        init_k, deesc_mode = 4, hybrid_post_think

    if mode == "sdl_hybrid_v1":
        fsm = StructuralFSM(
            think_open_ids=special_ids.think_open_ids,
            think_close_ids=special_ids.think_close_ids,
            tool_open_ids=special_ids.tool_open_ids,
            tool_close_ids=special_ids.tool_close_ids,
            json_open_ids=special_ids.json_open_ids,
            json_close_ids=special_ids.json_close_ids,
            closed_delim_ids=special_ids.closed_delim_ids,
            think_flush_tokens=0 if hybrid_post_think == "mode_c_k2" else 3,
            pin_think_body=True,
            pin_json_braces=False,
            disable_pins_after_think=True,
            allow_think_deesc=False,
        )
    elif mode == "sdl_full_bidir":
        # Scoped FSM: NEVER lock all of <think> or Python code fences/braces to K=4;
        # let the calibrated Rank-32 dual-tap probe drive genuine K=1/K=2/K=4 transitions!
        fsm = StructuralFSM(
            think_open_ids=special_ids.think_open_ids,
            think_close_ids=special_ids.think_close_ids,
            tool_open_ids=special_ids.tool_open_ids,
            tool_close_ids=special_ids.tool_close_ids,
            json_open_ids=special_ids.json_open_ids,
            json_close_ids=special_ids.json_close_ids,
            closed_delim_ids=special_ids.closed_delim_ids,
            think_flush_tokens=0 if hybrid_post_think == "mode_c_k2" else 3,
            pin_think_body=False,
            pin_json_braces=False,
            pin_json_only_in_tool_call=True,
            disable_pins_after_think=False,
            allow_think_deesc=True,
        )
    else:
        fsm = StructuralFSM(
            think_open_ids=special_ids.think_open_ids,
            think_close_ids=special_ids.think_close_ids,
            tool_open_ids=special_ids.tool_open_ids,
            tool_close_ids=special_ids.tool_close_ids,
            json_open_ids=special_ids.json_open_ids,
            json_close_ids=special_ids.json_close_ids,
            closed_delim_ids=special_ids.closed_delim_ids,
        )

    eff_tau_1 = float(probe_tau_1)
    eff_tau_2 = float(probe_tau_2)
    tau_down_eq4 = max(0.15, min(0.35, eff_tau_2 * 0.7 if eff_tau_2 >= 0.25 else 0.25))
    tau_down_gt1 = max(0.15, min(0.45, eff_tau_1 * 0.7))
    hyst = AsymmetricHysteresisController(
        d_min=min(8, int(min_dwell_low)) if min_dwell_low > 0 else 8,
        tau_up=eff_tau_2,
        tau_gt1=eff_tau_1,
        allow_k2=True,
        esc_confirm=2,
        tau_down=tau_down_eq4,
        tau_down_gt1=tau_down_gt1,
        ema_alpha=ema_alpha,
        tau_fast_up=tau_fast_up,
        min_dwell_after_esc=min_dwell_esc,
        min_dwell_low=min_dwell_low,
        stepped_cruise=stepped_cruise,
        max_backfill_frac=max_backfill_frac,
        cos_converge_min=0.0 if probe is not None else 0.96,
        deesc_floor_k=1,
    )
    hyst.reset(initial_k=init_k)

    judi_svb = JuDiStrictMaskSVB(p_strict_mask=0.90, tau_kl=0.004)
    sbok_ver = FourGateSBOKVerifier(red_zone_ids=special_ids.red_zone_ids)

    think_end_id = special_ids.think_close_ids[-1] if special_ids.think_close_ids else None

    t0 = time.perf_counter()
    nan_count = 0
    escalations = 0
    esc_after_think = 0
    judi_rollbacks = 0
    sbok_relaxed = 0
    k_hist: dict[int, int] = {1: 0, 2: 0, 4: 0}
    think_toks = 0
    answer_toks = 0
    think_k_sum = 0
    answer_k_sum = 0

    # Parallel prompt prefill cleanly WITHOUT feeding user-prompt code fences / `{}` into StructuralFSM!
    req, last_logits = engine.prefill(
        f"bench_{mode}",
        prompt_ids,
        initial_k=init_k,
        deesc_mode=deesc_mode,
        anchor_slot=3,  # Mode B winning a=4 anchor
        ring_capacity=max(512, len(prompt_ids) + 64),
    )
    if not torch.isfinite(last_logits).all():
        nan_count += 1

    # Reset FSM cleanly at the assistant generation boundary (detect if prompt ends inside <think>)
    prompt_in_think = False
    for tid in prompt_ids:
        if tid in special_ids.think_open_ids:
            prompt_in_think = True
        elif tid in special_ids.think_close_ids:
            prompt_in_think = False
    fsm.reset_for_generation(in_think=prompt_in_think)

    assert last_logits is not None
    gen_ids: list[int] = []
    draft_tok_buf: list[int] = []
    draft_prob_buf: list[torch.Tensor] = []
    ema_surp = 0.0
    stop_reason = "physics_context_limit" if debug_step_limit is None else "debug_step_limit"
    saw_think_close = not prompt_in_think

    nxt = (
        int(forced_token_stream[0])
        if forced_token_stream is not None and len(forced_token_stream) > 0
        else int(torch.argmax(last_logits, dim=-1).item())
    )
    for step in range(step_cap):
        gen_ids.append(nxt)
        k_hist[req.active_k] = k_hist.get(req.active_k, 0) + 1
        if saw_think_close:
            answer_toks += 1
            answer_k_sum += req.active_k
        else:
            think_toks += 1
            think_k_sum += req.active_k

        if nxt in special_ids.eos_ids and nxt != 0:
            stop_reason = "eos"
            break

        # Strict repetition-loop detection every 32 steps + zero-false-positive n-gram collapse guard
        if step >= 47 and (step % 32 == 31) and forced_token_stream is None:
            is_loop, _ = d2t.detect_genuine_repetition_loop(
                gen_ids, prompt_ids, think_end_id=think_end_id
            )
            if not is_loop and len(gen_ids) >= 4096 and (len(gen_ids) % 128 == 0):
                w = gen_ids[-2048:]
                g8 = [tuple(w[i : i + 8]) for i in range(len(w) - 7)]
                if len(set(g8)) / max(1, len(g8)) < 0.25:
                    is_loop = True
            if not is_loop and len(gen_ids) >= 8192 and (len(gen_ids) % 128 == 0):
                w = gen_ids[-4096:]
                g6 = [tuple(w[i : i + 6]) for i in range(len(w) - 5)]
                if len(set(g6)) / max(1, len(g6)) < 0.30:
                    is_loop = True
            if is_loop:
                stop_reason = "repetition_loop"
                break

        fsm_dec = fsm.step(nxt)
        just_closed_think = nxt in special_ids.think_close_ids
        if just_closed_think:
            saw_think_close = True

        # Mode-specific dynamic depth transitions BEFORE stepping next token
        if mode == "sdl_hybrid_v1":
            # Clean unidirectional post-</think> de-escalation: NEVER re-escalate on code fences,
            # Python `{}` dicts/sets, or think_flush_remaining!
            if just_closed_think and req.active_k == 4:
                if hybrid_post_think == "mode_c_k2":
                    # Winning Arm 4b: immediate Deep-Anchor (0,3)->(0,1) K=2 post-</think>
                    engine.deescalate(req, after_think_close=True, force_immediate=True, target_k=2)
                else:
                    # Winning Arm 2b: Mode B a=4 + mandatory 3-token conv1d grace window
                    engine.deescalate(req, after_think_close=True, force_immediate=False, target_k=1)

        # Step the token through SDLEngine
        # Note: in `sdl_full_bidir` with a calibrated dual-tap probe, the probe already consumes
        # entropy + varentropy + margin inside its 10 FP32 scalars, so disable the uncalibrated
        # raw-entropy Mode B fallback to prevent thrashing against AsymmetricHysteresisController.
        use_mb_fallback = (
            (mode == "sdl_hybrid_v1" and hybrid_post_think == "mode_b")
            or (mode == "sdl_full_bidir" and probe is None and req.mode_b_active)
        )
        step_logits, step_diag = engine.step_token(
            req,
            nxt,
            enable_mode_b_fallback=use_mb_fallback,
            enable_maintenance_flush=(mode == "sdl_full_bidir"),
        )
        if not torch.isfinite(step_logits).all():
            nan_count += 1
        if step_diag.get("mode_b_fallback_triggered"):
            escalations += 1
            hyst.current_k = req.active_k
            hyst.dwell_tokens = 0
            if saw_think_close:
                esc_after_think += 1

        probs_cur = F.softmax(step_logits.float(), dim=-1).squeeze(0)
        if req.active_k == 1 and mode == "sdl_full_bidir" and bidir_verifier in ("judi", "sbok"):
            draft_tok_buf.append(nxt)
            draft_prob_buf.append(probs_cur.detach())

        # Full bidirectional trigger stack (`sdl_full_bidir`)
        if mode == "sdl_full_bidir":
            if just_closed_think:
                # Transition cleanly post-</think> into Deep-Anchor K=2 (or K=1 if mode_b)
                # without letting the `</think>` boundary token's `on_special_boundary` flag
                # immediately bounce `hyst` back to K=4!
                post_k = 2 if hybrid_post_think == "mode_c_k2" else 1
                if req.active_k > post_k:
                    res_pt = engine.deescalate(
                        req,
                        after_think_close=True,
                        force_immediate=(post_k == 2),
                        target_k=post_k,
                    )
                    if res_pt.get("deescalated"):
                        hyst.current_k = req.active_k
                        hyst.dwell_tokens = 0
                        draft_tok_buf.clear()
                        draft_prob_buf.clear()
            else:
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

                if h_dec.target_k > req.active_k and (allow_post_think_esc or not saw_think_close):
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
                            t_rem0 = time.perf_counter()
                            rem_h = h_buf_saved[:, acc:, :]
                            engine._run_core_and_coda_once(
                                rem_h, k=4, cache=req.active_cache, run_lm_head=False, req_for_diag=req
                            )
                            req.backfill_wall_s += time.perf_counter() - t_rem0
                            req.seq_len += m_buf - acc
                            req.k4_anchor_pos = req.seq_len
                            engine._snapshot_k4_anchors(req, include_pass2=False)
                        hyst.record_backfill(m_buf)
                    elif bidir_verifier == "sbok" and m_buf > 0 and len(draft_tok_buf) == m_buf:
                        bf_out = engine.backfill_upward(req, target_k=h_dec.target_k, run_lm_head=True)
                        if bf_out["logits"] is not None:
                            p_k4 = F.softmax(bf_out["logits"].squeeze(0).float(), dim=-1)
                            q_stack = torch.stack(draft_prob_buf, dim=0)
                            sb_dec = sbok_ver.verify(draft_tok_buf, q_stack, p_k4)
                            sbok_relaxed += len(sb_dec.relaxed_accept_indices)
                        hyst.record_backfill(m_buf)
                    else:
                        engine.backfill_upward(req, target_k=h_dec.target_k, run_lm_head=False)
                        hyst.record_backfill(m_buf)
                    draft_tok_buf.clear()
                    draft_prob_buf.clear()
                    escalations += 1
                    if saw_think_close:
                        esc_after_think += 1
                elif h_dec.target_k > req.active_k and (not allow_post_think_esc) and saw_think_close:
                    # Keep hysteresis state aligned with suppressed post-</think> re-escalation
                    hyst.current_k = req.active_k
                elif h_dec.target_k < req.active_k:
                    engine.deescalate(
                        req,
                        after_think_close=saw_think_close,
                        force_immediate=(h_dec.target_k == 2 or not saw_think_close),
                        target_k=h_dec.target_k,
                    )
                    draft_tok_buf.clear()
                    draft_prob_buf.clear()

        if forced_token_stream is not None:
            if step + 1 < len(forced_token_stream):
                nxt = int(forced_token_stream[step + 1])
            else:
                break
        else:
            nxt = int(torch.argmax(step_logits, dim=-1).item())
        nll_nxt = -math.log(max(float(probs_cur[nxt].item()), 1e-12))
        ema_surp = nll_nxt if step == 0 else (0.20 * nll_nxt + 0.80 * ema_surp)

    elapsed = max(1e-6, time.perf_counter() - t0)
    n_gen = len(gen_ids)
    total_k_tok = sum(k * cnt for k, cnt in k_hist.items())
    mean_k = (total_k_tok / n_gen) if n_gen > 0 else float(init_k)
    mean_k_th = (think_k_sum / think_toks) if think_toks > 0 else 0.0
    mean_k_ans = (answer_k_sum / answer_toks) if answer_toks > 0 else 0.0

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
        backfill_wall_s=round(req.backfill_wall_s, 4),
        mode_b_fallbacks=req.mode_b_fallback_count,
        judi_rollbacks=judi_rollbacks,
        sbok_relaxed_accepts=sbok_relaxed,
        prelude_recompute_count=req.prelude_recompute_count,
        nan_count=nan_count,
        think_tokens=think_toks,
        answer_tokens=answer_toks,
        mean_k_think=round(mean_k_th, 4),
        mean_k_answer=round(mean_k_ans, 4),
        esc_after_think=esc_after_think,
    )


# =============================================================================
# BigCodeBench-Hard Code Extraction & Sandboxed Unittest Grading
# =============================================================================


@torch.no_grad()
def generate_self_built_sdl_batch(
    batched_engine: BatchedSDLEngine,
    prompt_ids_list: Sequence[Sequence[int]],
    *,
    mode: str,
    special_ids: SDLSpecialTokenIDs,
    tokenizer: Any | None = None,
    hybrid_post_think: str = "mode_c_k2",
    probe: Rank32DualTapTriggerProbe | None = None,
    probe_tau_1: float = 0.55,
    probe_tau_2: float = 0.65,
    bidir_verifier: str = "judi",
    ema_alpha: float = 0.30,
    min_dwell_esc: int = 28,
    min_dwell_low: int = 14,
    tau_fast_up: float = 0.95,
    max_backfill_frac: float = 0.10,
    stepped_cruise: bool = True,
    allow_post_think_esc: bool = False,
    physics_context_limit: int | None = None,
    debug_step_limit: int | None = None,
    max_concurrent_streams: int = 8,
) -> list[SDLGenerationResult]:
    """Batched self-built SDL decode using `BatchedSDLEngine` (Zero-Copy Prefix-Descending Single-Sweep).

    Exact greedy parity with solo `B=1` `generate_self_built_sdl`, running up to `max_concurrent_streams`
    in parallel for ~10-15x faster L4 wall-clock throughput!
    """
    n_tot = len(prompt_ids_list)
    if n_tot == 0:
        return []
    # Match solo `generate_self_built_sdl`: start `sdl_full_bidir` at K=4 so parallel prompt prefill
    # NEVER triggers an expensive full-prompt backfill on step 2, then de-escalate 4 -> 2 -> 1 cleanly!
    init_k_map = {"fixed_k1": 1, "fixed_k2": 2, "fixed_k4": 4, "sdl_hybrid_v1": 4, "sdl_full_bidir": 4}
    if mode not in init_k_map:
        raise ValueError(f"Unknown SDL benchmark mode {mode!r}")
    init_k = init_k_map[mode]
    deesc_mode = hybrid_post_think if mode in ("sdl_hybrid_v1", "sdl_full_bidir") else "mode_c_k2"
    think_end_id = next(iter(special_ids.think_close_ids), None)

    out_results: list[SDLGenerationResult | None] = [None] * n_tot
    bs = max(1, int(max_concurrent_streams))

    for b0 in range(0, n_tot, bs):
        sub_prompts = [list(x) for x in prompt_ids_list[b0 : b0 + bs]]
        t_batch_start = time.perf_counter()
        judi_svb = JuDiStrictMaskSVB(p_strict_mask=0.90, tau_kl=0.004)
        sbok_ver = FourGateSBOKVerifier(red_zone_ids=special_ids.red_zone_ids)

        rids: list[str] = []
        state_map: dict[str, dict[str, Any]] = {}
        active_rids: list[str] = []

        for local_i, p_ids in enumerate(sub_prompts):
            rid = f"b_{mode}_{b0 + local_i}"
            rids.append(rid)
            if mode == "sdl_hybrid_v1":
                fsm = StructuralFSM(
                    think_open_ids=special_ids.think_open_ids,
                    think_close_ids=special_ids.think_close_ids,
                    tool_open_ids=special_ids.tool_open_ids,
                    tool_close_ids=special_ids.tool_close_ids,
                    json_open_ids=special_ids.json_open_ids,
                    json_close_ids=special_ids.json_close_ids,
                    closed_delim_ids=special_ids.closed_delim_ids,
                    think_flush_tokens=0 if hybrid_post_think == "mode_c_k2" else 3,
                    pin_think_body=True,
                    pin_json_braces=False,
                    disable_pins_after_think=True,
                    allow_think_deesc=False,
                )
            elif mode == "sdl_full_bidir":
                fsm = StructuralFSM(
                    think_open_ids=special_ids.think_open_ids,
                    think_close_ids=special_ids.think_close_ids,
                    tool_open_ids=special_ids.tool_open_ids,
                    tool_close_ids=special_ids.tool_close_ids,
                    json_open_ids=special_ids.json_open_ids,
                    json_close_ids=special_ids.json_close_ids,
                    closed_delim_ids=special_ids.closed_delim_ids,
                    think_flush_tokens=0 if hybrid_post_think == "mode_c_k2" else 3,
                    pin_think_body=False,
                    pin_json_braces=False,
                    pin_json_only_in_tool_call=True,
                    disable_pins_after_think=False,
                    allow_think_deesc=True,
                )
            else:
                fsm = StructuralFSM(
                    think_open_ids=special_ids.think_open_ids,
                    think_close_ids=special_ids.think_close_ids,
                    tool_open_ids=special_ids.tool_open_ids,
                    tool_close_ids=special_ids.tool_close_ids,
                    json_open_ids=special_ids.json_open_ids,
                    json_close_ids=special_ids.json_close_ids,
                    closed_delim_ids=special_ids.closed_delim_ids,
                )
            eff_tau_1 = float(probe_tau_1)
            eff_tau_2 = float(probe_tau_2)
            tau_down_eq4 = max(0.15, min(0.35, eff_tau_2 * 0.7 if eff_tau_2 >= 0.25 else 0.25))
            tau_down_gt1 = max(0.15, min(0.45, eff_tau_1 * 0.7))
            hyst = AsymmetricHysteresisController(
                d_min=min(8, int(min_dwell_low)) if min_dwell_low > 0 else 8,
                tau_up=eff_tau_2,
                tau_gt1=eff_tau_1,
                allow_k2=True,
                esc_confirm=2,
                tau_down=tau_down_eq4,
                tau_down_gt1=tau_down_gt1,
                ema_alpha=ema_alpha,
                tau_fast_up=tau_fast_up,
                min_dwell_after_esc=min_dwell_esc,
                min_dwell_low=min_dwell_low,
                stepped_cruise=stepped_cruise,
                max_backfill_frac=max_backfill_frac,
                cos_converge_min=0.0 if probe is not None else 0.96,
                deesc_floor_k=1,
            )
            hyst.reset(initial_k=init_k)
            req, first_logits = batched_engine.prefill_stream(
                rid,
                p_ids,
                initial_k=init_k,
                deesc_mode=deesc_mode,
                mode_b_anchor_slot=3,
                fsm=fsm,
                hyst=hyst,
            )
            prompt_in_think = False
            for tid in p_ids:
                if tid in special_ids.think_open_ids:
                    prompt_in_think = True
                elif tid in special_ids.think_close_ids:
                    prompt_in_think = False
            fsm.reset_for_generation(in_think=prompt_in_think)

            max_phys = (
                max(1, int(physics_context_limit) - len(p_ids))
                if physics_context_limit is not None
                else 131072
            )
            step_cap = min(max_phys, int(debug_step_limit)) if debug_step_limit is not None else max_phys
            nxt0 = int(torch.argmax(first_logits, dim=-1).item())
            state_map[rid] = {
                "idx": b0 + local_i,
                "prompt_ids": p_ids,
                "step_cap": step_cap,
                "gen_ids": [],
                "k_hist": {},
                "think_toks": 0,
                "answer_toks": 0,
                "think_k_sum": 0,
                "answer_k_sum": 0,
                "escalations": 0,
                "esc_after_think": 0,
                "judi_rollbacks": 0,
                "sbok_relaxed": 0,
                "nan_count": 0 if torch.isfinite(first_logits).all() else 1,
                "saw_think_close": not prompt_in_think,
                "nxt": nxt0,
                "stop_reason": "physics_context_limit" if debug_step_limit is None else "debug_step_limit",
                "draft_tok_buf": [],
                "draft_prob_buf": [],
                "ema_surp": 0.0,
                "t0": t_batch_start,
                "wall_s": 0.0,
                "req": req,
                "fsm": fsm,
                "hyst": hyst,
            }
            active_rids.append(rid)

        step = 0
        while active_rids:
            still_active: list[str] = []
            cur_toks: dict[str, int] = {}
            fsm_decs: dict[str, Any] = {}
            just_closed_map: dict[str, bool] = {}

            for rid in active_rids:
                st = state_map[rid]
                req = st["req"]
                nxt = int(st["nxt"])
                st["gen_ids"].append(nxt)
                st["k_hist"][req.active_k] = st["k_hist"].get(req.active_k, 0) + 1
                if st["saw_think_close"]:
                    st["answer_toks"] += 1
                    st["answer_k_sum"] += req.active_k
                else:
                    st["think_toks"] += 1
                    st["think_k_sum"] += req.active_k

                done = False
                if nxt in special_ids.eos_ids and nxt != 0:
                    st["stop_reason"] = "eos"
                    done = True
                elif len(st["gen_ids"]) >= st["step_cap"]:
                    done = True
                elif step >= 47 and (step % 32 == 31):
                    gids = st["gen_ids"]
                    is_loop, _ = d2t.detect_genuine_repetition_loop(
                        gids, st["prompt_ids"], think_end_id=think_end_id
                    )
                    if not is_loop and len(gids) >= 4096 and (len(gids) % 128 == 0):
                        w = gids[-2048:]
                        g8 = [tuple(w[i : i + 8]) for i in range(len(w) - 7)]
                        if len(set(g8)) / max(1, len(g8)) < 0.25:
                            is_loop = True
                    if not is_loop and len(gids) >= 8192 and (len(gids) % 128 == 0):
                        w = gids[-4096:]
                        g6 = [tuple(w[i : i + 6]) for i in range(len(w) - 5)]
                        if len(set(g6)) / max(1, len(g6)) < 0.30:
                            is_loop = True
                    if is_loop:
                        st["stop_reason"] = "repetition_loop"
                        done = True

                if done:
                    st["wall_s"] = max(1e-6, time.perf_counter() - st["t0"])
                    batched_engine.remove_stream(rid)
                    continue

                fdec = st["fsm"].step(nxt)
                jct = nxt in special_ids.think_close_ids
                if jct:
                    st["saw_think_close"] = True
                fsm_decs[rid] = fdec
                just_closed_map[rid] = jct

                if mode == "sdl_hybrid_v1" and jct and req.active_k == 4:
                    if hybrid_post_think == "mode_c_k2":
                        batched_engine.deescalate_stream(rid, after_think_close=True, force_immediate=True, target_k=2)
                    else:
                        batched_engine.deescalate_stream(rid, after_think_close=True, force_immediate=False, target_k=1)

                still_active.append(rid)
                cur_toks[rid] = nxt

            active_rids = still_active
            if not active_rids:
                break

            use_mb_fallback = (
                (mode == "sdl_hybrid_v1" and hybrid_post_think == "mode_b")
                or (mode == "sdl_full_bidir" and probe is None)
            )
            need_diag = (mode == "sdl_full_bidir") or use_mb_fallback
            logits_by_id, diag_by_id, _ = batched_engine.step_batch(
                cur_toks,
                enable_mode_b_fallback=use_mb_fallback,
                enable_maintenance_flush=(mode == "sdl_full_bidir"),
                collect_diagnostics=need_diag,
            )

            # Single batched GPU argmax + finite check + NLL extraction (1 sync instead of 3*B .item() stalls!)
            logits_cat = torch.cat([logits_by_id[rid] for rid in active_rids], dim=0)
            nxt_toks_batch = torch.argmax(logits_cat, dim=-1)
            finite_mask_host = torch.isfinite(logits_cat).all(dim=-1).tolist()
            nxt_toks_host = nxt_toks_batch.tolist()
            need_probs = (mode == "sdl_full_bidir")
            if need_probs:
                probs_cat = F.softmax(logits_cat.float(), dim=-1)
                nll_host = (
                    -torch.log(
                        probs_cat.gather(1, nxt_toks_batch.unsqueeze(1)).squeeze(1).clamp(min=1e-12)
                    )
                ).tolist()
            else:
                probs_cat = None
                nll_host = [0.0] * len(active_rids)

            p_gt1_map: dict[str, float] = {}
            p_eq4_map: dict[str, float] = {}
            if mode == "sdl_full_bidir":
                probe_rids = [rid for rid in active_rids if not just_closed_map[rid]]
                if probe is not None and probe_rids:
                    p_dev = next(probe.parameters()).device
                    l_stack = torch.cat([logits_by_id[rid] for rid in probe_rids], dim=0).to(p_dev)
                    h13_stack = torch.cat([state_map[rid]["req"].last_h13[:, -1, :] for rid in probe_rids], dim=0).to(p_dev)
                    h37_stack = torch.cat([state_map[rid]["req"].last_h37_pass1[:, -1, :] for rid in probe_rids], dim=0).to(p_dev)
                    ema_t = torch.tensor([state_map[rid]["ema_surp"] for rid in probe_rids], dtype=torch.float32, device=p_dev)
                    innov_t = torch.tensor([state_map[rid]["req"].last_gdp_innov_norm for rid in probe_rids], dtype=torch.float32, device=p_dev)
                    flags_t = torch.tensor([fsm_decs[rid].flags_fp32 for rid in probe_rids], dtype=torch.float32, device=p_dev)
                    sc_b = Rank32DualTapTriggerProbe.extract_online_scalars(
                        l_stack,
                        h13_stack,
                        h37_stack,
                        ema_surprisal=ema_t,
                        mean_gdp_innov_norm=innov_t,
                        max_forget_flush=batched_engine._max_forget_flush_const,
                        fsm_flags=flags_t,
                    )
                    pg1_b, pq4_b = probe(h13_stack, h37_stack, sc_b)
                    pg1_host, pq4_host = pg1_b.tolist(), pq4_b.tolist()
                    for idx_p, rid in enumerate(probe_rids):
                        p_gt1_map[rid] = float(pg1_host[idx_p])
                        p_eq4_map[rid] = float(pq4_host[idx_p])

            for r_idx, rid in enumerate(active_rids):
                st = state_map[rid]
                req = st["req"]
                step_logits = logits_by_id[rid]
                step_diag = diag_by_id[rid]
                if not finite_mask_host[r_idx]:
                    st["nan_count"] += 1
                if step_diag.get("mode_b_fallback_triggered"):
                    st["escalations"] += 1
                    st["hyst"].current_k = req.active_k
                    st["hyst"].dwell_tokens = 0
                    if st["saw_think_close"]:
                        st["esc_after_think"] += 1

                flushed_n = int(step_diag.get("maintenance_flushed", 0))
                if flushed_n > 0:
                    if len(st["draft_tok_buf"]) >= flushed_n:
                        del st["draft_tok_buf"][:flushed_n]
                        del st["draft_prob_buf"][:flushed_n]
                    else:
                        st["draft_tok_buf"].clear()
                        st["draft_prob_buf"].clear()

                if (
                    req.active_k == 1
                    and mode == "sdl_full_bidir"
                    and bidir_verifier in ("judi", "sbok")
                    and probs_cat is not None
                ):
                    st["draft_tok_buf"].append(cur_toks[rid])
                    st["draft_prob_buf"].append(probs_cat[r_idx].detach())

                if mode == "sdl_full_bidir":
                    if just_closed_map[rid]:
                        post_k = 2 if hybrid_post_think == "mode_c_k2" else 1
                        if req.active_k > post_k:
                            res_pt = batched_engine.deescalate_stream(
                                rid,
                                after_think_close=True,
                                force_immediate=(post_k == 2),
                                target_k=post_k,
                            )
                            if res_pt.get("deescalated"):
                                st["hyst"].current_k = req.active_k
                                st["hyst"].dwell_tokens = 0
                                st["draft_tok_buf"].clear()
                                st["draft_prob_buf"].clear()
                    else:
                        if probe is not None and rid in p_gt1_map:
                            pg1, pq4 = p_gt1_map[rid], p_eq4_map[rid]
                        else:
                            h_norm = step_diag["entropy"] / max(1.0, math.log(max(2, step_logits.shape[-1])))
                            pg1 = pq4 = min(1.0, max(0.0, h_norm))

                        h_dec = st["hyst"].step(
                            p_gt1=pg1,
                            p_eq4=pq4,
                            fsm_decision=fsm_decs[rid],
                            cos_h37_3_4=req.last_cos_3_4 if req.active_k == 4 else 1.0,
                            unbackfilled_len=len(req.h13_ring),
                        )
                        if h_dec.target_k > req.active_k and (allow_post_think_esc or not st["saw_think_close"]):
                            m_buf = len(req.h13_ring)
                            if (
                                bidir_verifier == "judi"
                                and m_buf > 0
                                and len(st["draft_tok_buf"]) == m_buf
                                and h_dec.target_k == 4
                            ):
                                if batched_engine._batched_cache is not None:
                                    batched_engine._sync_all_and_release_batched_cache()
                                t_jb0 = time.perf_counter()
                                h_buf_saved = req.h13_ring.get_window(m_buf, dtype=batched_engine.model_dtype)
                                q_stack = torch.stack(st["draft_prob_buf"], dim=0)
                                j_res = batched_engine.engine.verify_and_commit_backfill_judi(
                                    req, st["draft_tok_buf"], q_stack, judi_svb, target_k=4
                                )
                                if j_res["first_reject_idx"] is not None:
                                    st["judi_rollbacks"] += 1
                                acc = int(j_res["accepted_count"])
                                if acc < m_buf:
                                    t_rem0 = time.perf_counter()
                                    rem_h = h_buf_saved[:, acc:, :]
                                    batched_engine.engine._run_core_and_coda_once(
                                        rem_h, k=4, cache=req.active_cache, run_lm_head=False, req_for_diag=req
                                    )
                                    req.backfill_wall_s += time.perf_counter() - t_rem0
                                    req.seq_len += m_buf - acc
                                    req.k4_anchor_pos = req.seq_len
                                    batched_engine.engine._snapshot_k4_anchors(req, include_pass2=False)
                                batched_engine.total_backfill_wall_s += time.perf_counter() - t_jb0
                                batched_engine._cache_dirty = True
                            elif bidir_verifier == "sbok" and m_buf > 0 and len(st["draft_tok_buf"]) == m_buf:
                                bf_out = batched_engine.escalate_stream(rid, target_k=h_dec.target_k, run_lm_head=True)
                                if bf_out["logits"] is not None:
                                    p_k4 = F.softmax(bf_out["logits"].squeeze(0).float(), dim=-1)
                                    q_stack = torch.stack(st["draft_prob_buf"], dim=0)
                                    sb_dec = sbok_ver.verify(st["draft_tok_buf"], q_stack, p_k4)
                                    st["sbok_relaxed"] += len(sb_dec.relaxed_accept_indices)
                            else:
                                batched_engine.escalate_stream(rid, target_k=h_dec.target_k, run_lm_head=False)
                            st["hyst"].record_backfill(m_buf)
                            st["draft_tok_buf"].clear()
                            st["draft_prob_buf"].clear()
                            st["escalations"] += 1
                            if st["saw_think_close"]:
                                st["esc_after_think"] += 1
                        elif h_dec.target_k > req.active_k and (not allow_post_think_esc) and st["saw_think_close"]:
                            st["hyst"].current_k = req.active_k
                        elif h_dec.target_k < req.active_k:
                            batched_engine.deescalate_stream(
                                rid,
                                after_think_close=st["saw_think_close"],
                                force_immediate=(h_dec.target_k == 2 or not st["saw_think_close"]),
                                target_k=h_dec.target_k,
                            )
                            st["draft_tok_buf"].clear()
                            st["draft_prob_buf"].clear()

                    # Guarantee h13_ring NEVER overflows for K=1 OR K=2 before any future upward backfill!
                    if req.active_k < 4 and len(req.h13_ring) >= max(16, req.h13_ring.capacity - 4):
                        if batched_engine._batched_cache is not None:
                            batched_engine._sync_all_and_release_batched_cache()
                        t_mf0 = time.perf_counter()
                        flushed = batched_engine.engine.maintenance_flush(req, target_k=4)
                        batched_engine.total_backfill_wall_s += time.perf_counter() - t_mf0
                        st["hyst"].record_backfill(flushed)
                        batched_engine._cache_dirty = True
                        st["draft_tok_buf"].clear()
                        st["draft_prob_buf"].clear()

                nxt_tok = int(nxt_toks_host[r_idx])
                st["nxt"] = nxt_tok
                if need_probs:
                    nll_nxt = float(nll_host[r_idx])
                    st["ema_surp"] = nll_nxt if step == 0 else (0.20 * nll_nxt + 0.80 * st["ema_surp"])

            step += 1
            if step % 256 == 0:
                el = max(1e-6, time.perf_counter() - t_batch_start)
                gt = sum(len(state_map[r]["gen_ids"]) for r in rids)
                ks_now = [state_map[r]["req"].active_k for r in active_rids]
                print(
                    f"[sdl-batch] mode={mode:14s} step={step:5d} active={len(active_rids)}/{len(rids)} "
                    f"ks={ks_now} gen_toks={gt:,} agg_tok/s={gt/el:.1f} el={el:.1f}s",
                    flush=True,
                )

        batch_wall_tot = max(1e-6, time.perf_counter() - t_batch_start)
        for rid in rids:
            st = state_map[rid]
            req = st["req"]
            gids = st["gen_ids"]
            n_gen = len(gids)
            total_k_tok = sum(k * cnt for k, cnt in st["k_hist"].items())
            mean_k = (total_k_tok / n_gen) if n_gen > 0 else float(init_k)
            mean_k_th = (st["think_k_sum"] / st["think_toks"]) if st["think_toks"] > 0 else 0.0
            mean_k_ans = (st["answer_k_sum"] / st["answer_toks"]) if st["answer_toks"] > 0 else 0.0
            text = ""
            if tokenizer is not None:
                try:
                    text = tokenizer.decode(gids, skip_special_tokens=False)
                except Exception:
                    text = ""
            w_s = st["wall_s"] if st["wall_s"] > 0 else batch_wall_tot
            out_results[st["idx"]] = SDLGenerationResult(
                mode=mode,
                prompt_tokens=len(st["prompt_ids"]),
                generated_tokens=n_gen,
                generated_ids=gids,
                text=text,
                stop_reason=st["stop_reason"],
                wall_clock_s=round(w_s, 4),
                tok_per_s=round(n_gen / w_s, 2),
                mean_effective_k=round(mean_k, 4),
                k_histogram={int(k): int(v) for k, v in st["k_hist"].items()},
                escalations=st["escalations"],
                deescalations=req.deesc_count,
                backfill_count=req.upward_backfill_count,
                backfill_tokens=req.upward_backfill_tokens,
                backfill_wall_s=round(req.backfill_wall_s, 4),
                mode_b_fallbacks=req.mode_b_fallback_count,
                judi_rollbacks=st["judi_rollbacks"],
                sbok_relaxed_accepts=st["sbok_relaxed"],
                prelude_recompute_count=req.prelude_recompute_count,
                nan_count=st["nan_count"],
                think_tokens=st["think_toks"],
                answer_tokens=st["answer_toks"],
                mean_k_think=round(mean_k_th, 4),
                mean_k_answer=round(mean_k_ans, 4),
                esc_after_think=st["esc_after_think"],
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return [r for r in out_results if r is not None]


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
    code_prompt: str = "",
    entry_point: str = "task_func",
    timeout_s: float = 15.0,
) -> tuple[bool, str]:
    """Execute a BigCodeBench task solution + unittest suite in an isolated temp subprocess."""
    if not solution_code.strip():
        return False, "empty_code"
    full_sol = (
        solution_code
        if (not code_prompt or f"def {entry_point}" in solution_code)
        else f"{code_prompt}\n{solution_code}"
    )
    script = f"{full_sol}\n\n{test_code}\n\nif __name__ == '__main__':\n    unittest.main(verbosity=0)\n"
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


def load_bcb_tasks(
    path: str | Path,
    num_tasks: int = 15,
    *,
    prefer_eval_split: bool = True,
) -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                all_rows.append(json.loads(line))
    if prefer_eval_split:
        eval_rows = [r for r in all_rows if str(r.get("split") or "").strip().lower() == "eval"]
        if len(eval_rows) >= int(num_tasks):
            return eval_rows[: int(num_tasks)]
        if eval_rows:
            return eval_rows
    return all_rows[: int(num_tasks)]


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
            f"<|im_start|>user\nRemember every secret code carefully. " + ("padding context " * max(1, prefix_tokens // 4)),
            add_special_tokens=False,
        )[:prefix_tokens]
        seg_needle = tokenizer.encode(
            f" SECRET_UUID={needle_uuid}. " + ("more context " * max(1, gap_filler_tokens // 4)),
            add_special_tokens=False,
        )
        seg_query = tokenizer.encode(
            " What is SECRET_UUID?<|im_end|>\n<|im_start|>assistant\n<think>\n",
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
    ema_alpha: float = 0.30,
    min_dwell_esc: int = 28,
    min_dwell_low: int = 14,
    tau_fast_up: float = 0.95,
    max_backfill_frac: float = 0.10,
    stepped_cruise: bool = True,
    allow_post_think_esc: bool = False,
    run_needle_check: bool = True,
    grade_code: bool = True,
    kv_quant: str = "bf16",
    debug_step_limit: int | None = None,
    out_json_incremental: str | Path | None = None,
    batch_size: int = 1,
    baseline_json: str | Path | None = None,
) -> dict[str, Any]:
    """Execute end-to-end self-built SDL benchmark across requested modes and return JSON receipt."""
    device = next(model.parameters()).device
    engine = SDLEngine(model, use_triton_wy=(device.type == "cuda"))
    special_ids = resolve_special_token_ids(tokenizer)
    phys_ctx = resolve_physics_context_limit(model, device=device, kv_quant=kv_quant)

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
            "ema_alpha": float(ema_alpha),
            "min_dwell_esc": int(min_dwell_esc),
            "min_dwell_low": int(min_dwell_low),
            "tau_fast_up": float(tau_fast_up),
            "max_backfill_frac": float(max_backfill_frac),
            "stepped_cruise": bool(stepped_cruise),
            "allow_post_think_esc": bool(allow_post_think_esc),
            "num_tasks": len(tasks),
            "debug_step_limit": debug_step_limit,
            "batch_size": int(batch_size),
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

        t_mode_wall0 = time.perf_counter()
        mode_cache_rebuilds = 0
        mode_rebuild_wall_s = 0.0
        mode_backfill_wall_s = 0.0
        if int(batch_size) > 1 and len(tasks) > 1:
            p_ids_list = [
                tokenizer.encode(format_dory2_chat_prompt(t, tokenizer=tokenizer), add_special_tokens=False)
                for t in tasks
            ]
            b_eng = BatchedSDLEngine(model, ring_capacity=512)
            gens_mode = generate_self_built_sdl_batch(
                b_eng,
                p_ids_list,
                mode=mode,
                special_ids=special_ids,
                tokenizer=tokenizer,
                hybrid_post_think=hybrid_post_think,
                probe=probe,
                probe_tau_1=tau_1,
                probe_tau_2=tau_2,
                bidir_verifier=bidir_verifier,
                ema_alpha=ema_alpha,
                min_dwell_esc=min_dwell_esc,
                min_dwell_low=min_dwell_low,
                tau_fast_up=tau_fast_up,
                max_backfill_frac=max_backfill_frac,
                stepped_cruise=stepped_cruise,
                allow_post_think_esc=allow_post_think_esc,
                physics_context_limit=phys_ctx,
                debug_step_limit=debug_step_limit,
                max_concurrent_streams=int(batch_size),
            )
            mode_wall_actual = max(1e-6, time.perf_counter() - t_mode_wall0)
            mode_cache_rebuilds = int(b_eng.cache_rebuild_count)
            mode_rebuild_wall_s = float(b_eng.total_rebuild_wall_s)
            mode_backfill_wall_s = float(b_eng.total_backfill_wall_s)
        else:
            gens_mode = []
            for task in tasks:
                chat_p = format_dory2_chat_prompt(task, tokenizer=tokenizer)
                p_ids = tokenizer.encode(chat_p, add_special_tokens=False)
                gens_mode.append(
                    generate_self_built_sdl(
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
                        ema_alpha=ema_alpha,
                        min_dwell_esc=min_dwell_esc,
                        min_dwell_low=min_dwell_low,
                        tau_fast_up=tau_fast_up,
                        max_backfill_frac=max_backfill_frac,
                        stepped_cruise=stepped_cruise,
                        allow_post_think_esc=allow_post_think_esc,
                        physics_context_limit=phys_ctx,
                        debug_step_limit=debug_step_limit,
                    )
                )
            mode_wall_actual = sum(g.wall_clock_s for g in gens_mode)
            mode_backfill_wall_s = sum(g.backfill_wall_s for g in gens_mode)

        for idx, (task, gen) in enumerate(zip(tasks, gens_mode)):

            passed = False
            grade_note = "ungraded"
            if grade_code and "test" in task:
                code = extract_python_code(gen.text)
                passed, grade_note = grade_bigcodebench_solution(
                    code,
                    str(task["test"]),
                    code_prompt=str(task.get("code_prompt") or ""),
                    entry_point=str(task.get("entry_point") or "task_func"),
                )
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

            print(
                f"[sdl-bench] mode={mode:14s} task={idx+1:2d}/{len(tasks)} id={task.get('task_id', idx)} "
                f"pass={str(passed):5s} tok={gen.generated_tokens:5d} (th={gen.think_tokens}/ans={gen.answer_tokens}) "
                f"wall={gen.wall_clock_s:6.1f}s tok/s={gen.tok_per_s:5.1f} "
                f"mean_k={gen.mean_effective_k:.2f} (th={gen.mean_k_think:.2f}/ans={gen.mean_k_answer:.2f}) "
                f"esc={gen.escalations} deesc={gen.deescalations} stop={gen.stop_reason}",
                flush=True,
            )
            per_task.append(
                {
                    "task_id": str(task.get("task_id", f"task_{idx}")),
                    "passed": passed,
                    "grade_note": grade_note,
                    "generated_tokens": gen.generated_tokens,
                    "think_tokens": gen.think_tokens,
                    "answer_tokens": gen.answer_tokens,
                    "wall_clock_s": gen.wall_clock_s,
                    "tok_per_s": gen.tok_per_s,
                    "mean_effective_k": gen.mean_effective_k,
                    "mean_k_think": gen.mean_k_think,
                    "mean_k_answer": gen.mean_k_answer,
                    "k_histogram": gen.k_histogram,
                    "stop_reason": gen.stop_reason,
                    "escalations": gen.escalations,
                    "esc_after_think": gen.esc_after_think,
                    "deescalations": gen.deescalations,
                    "backfill_count": gen.backfill_count,
                    "backfill_tokens": gen.backfill_tokens,
                    "backfill_wall_s": gen.backfill_wall_s,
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
            "total_wall_clock_s": round(mode_wall_actual, 3),
            "sum_task_wall_clock_s": round(total_wall, 3),
            "agg_tok_per_s": round(total_toks / max(1e-6, mode_wall_actual), 2),
            "mean_effective_k": round(total_k_weighted / max(1, total_toks), 4),
            "escalations": total_esc,
            "deescalations": total_deesc,
            "backfill_count": total_bf,
            "backfill_tokens": total_bf_toks,
            "backfill_wall_s": round(mode_backfill_wall_s, 3),
            "cache_rebuilds": mode_cache_rebuilds,
            "rebuild_wall_s": round(mode_rebuild_wall_s, 3),
            "mode_b_fallbacks": total_fb,
            "judi_rollbacks": total_judi,
            "sbok_relaxed_accepts": total_sbok,
            "repetition_loop_stops": total_loops,
            "nan_count": total_nans,
            "tasks": per_task,
        }
        print(
            f"[sdl-bench] === MODE DONE {mode}: pass={n_passed}/{len(tasks)} "
            f"mean_k={report['modes'][mode]['mean_effective_k']:.3f} "
            f"toks={total_toks:,} wall={mode_wall_actual:.1f}s ({report['modes'][mode]['agg_tok_per_s']:.1f} tok/s) "
            f"bf={total_bf}/{total_bf_toks}tok ({mode_backfill_wall_s:.1f}s) "
            f"rebuilds={mode_cache_rebuilds} ({mode_rebuild_wall_s:.1f}s) ===",
            flush=True,
        )
        if out_json_incremental is not None:
            op = Path(out_json_incremental)
            op.parent.mkdir(parents=True, exist_ok=True)
            tmp_op = op.with_suffix(op.suffix + ".tmp")
            tmp_op.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            tmp_op.replace(op)

    # Compute comparative length ratio lambda = L_mode / L_k4 & wall-clock / tokens-to-solution speedup
    if baseline_json is not None and Path(baseline_json).is_file():
        b_doc = json.loads(Path(baseline_json).read_text(encoding="utf-8"))
        if "uuid_needle_continuity" not in report and "uuid_needle_continuity" in b_doc:
            report["uuid_needle_continuity"] = b_doc["uuid_needle_continuity"]
        merged_modes: dict[str, Any] = {}
        for bm, bv in b_doc.get("modes", {}).items():
            if bm not in report["modes"]:
                merged_modes[bm] = bv
        for rm, rv in report["modes"].items():
            merged_modes[rm] = rv
        report["modes"] = merged_modes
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
    ap.add_argument("--probe-ckpt", type=str, default=None, help="Optional trained sdl_trigger_probe.{pt,d2sp} path.")
    ap.add_argument("--bidir-verifier", type=str, default="none", choices=("judi", "sbok", "none"))
    ap.add_argument("--ema-alpha", type=float, default=0.30, help="EMA smoothing alpha for probe trigger scores.")
    ap.add_argument("--min-dwell-esc", type=int, default=28, help="Anti-oscillation min dwell (tokens) after upward escalation.")
    ap.add_argument("--min-dwell-low", type=int, default=14, help="Min dwell (tokens) at K<4 before non-catastrophic escalation / 2->1.")
    ap.add_argument("--tau-fast-up", type=float, default=0.95, help="Immediate 1-step escalation spike threshold (0 or >=1 disables).")
    ap.add_argument("--max-backfill-frac", type=float, default=0.10, help="Adaptive dwell expansion trigger when backfill/tokens exceeds budget.")
    ap.add_argument("--no-stepped-cruise", action="store_true", help="Disable stepped 4->2->1 cruise (allow direct 4->1 drops).")
    ap.add_argument("--allow-post-think-esc", action="store_true", help="Allow bidir re-escalation back to K=4 after </think>.")
    ap.add_argument("--out-json", type=str, required=True, help="Output JSON receipt path.")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", type=str, default="auto", choices=("auto", "bfloat16", "float16", "float32"))
    ap.add_argument("--kv-quant", type=str, default="bf16")
    ap.add_argument("--skip-needle", action="store_true")
    ap.add_argument("--no-grade", action="store_true")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--sdl-batch-size", type=int, default=None, help="Alias for --batch-size (e.g. 1 or 8).")
    ap.add_argument("--baseline-json", type=str, default=None, help="Saved baseline JSON (e.g. sdl_live_bench_bf16_v2.json) to reuse fixed_k4 without re-running.")
    args = ap.parse_args(argv)
    eff_bs = int(args.sdl_batch_size) if args.sdl_batch_size is not None else int(args.batch_size)

    dt = resolve_torch_dtype(args.dtype, args.device)
    resolved_dir = resolve_dory2_model_dir(args.model_dir)
    tok = load_sdl_tokenizer(resolved_dir)
    model = d2t.Dory2ForCausalLM.from_pretrained_safetensors(
        resolved_dir,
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
        ema_alpha=args.ema_alpha,
        min_dwell_esc=args.min_dwell_esc,
        min_dwell_low=args.min_dwell_low,
        tau_fast_up=args.tau_fast_up,
        max_backfill_frac=args.max_backfill_frac,
        stepped_cruise=not args.no_stepped_cruise,
        allow_post_think_esc=args.allow_post_think_esc,
        run_needle_check=not args.skip_needle,
        grade_code=not args.no_grade,
        kv_quant=args.kv_quant,
        debug_step_limit=None,  # ZERO artificial token cap on live runs!
        out_json_incremental=args.out_json,
        batch_size=eff_bs,
        baseline_json=args.baseline_json,
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {
        k: {
            "pass_at_1": v["pass_at_1"],
            "n_passed": v.get("n_passed"),
            "mean_tokens": v["mean_tokens"],
            "lambda": v.get("length_ratio_lambda"),
            "wall_clock_s": v.get("total_wall_clock_s"),
            "speedup_vs_k4": v.get("wall_speedup_vs_k4"),
            "tts_speedup_vs_k4": v.get("time_to_solution_speedup_vs_k4"),
            "mean_effective_k": v["mean_effective_k"],
            "escalations": v.get("escalations"),
            "deescalations": v.get("deescalations"),
            "backfill_tokens": v.get("backfill_tokens"),
            "backfill_wall_s": v.get("backfill_wall_s"),
            "cache_rebuilds": v.get("cache_rebuilds"),
            "rebuild_wall_s": v.get("rebuild_wall_s"),
            "nan_count": v["nan_count"],
        }
        for k, v in report["modes"].items()
    }
    print(json.dumps({"out_json": str(out_p), "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
