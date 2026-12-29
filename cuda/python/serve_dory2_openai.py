#!/usr/bin/env python3
"""OpenAI-compatible continuous-batching GPU server for Dory 2.0 (BF16/FP16) with unified Router v2/v3.

Supports single-sweep prefix-descending mixed-depth continuous batching, dynamic turn-level
routing (`--loops dynamic` with D2RT v1/v3 or PyTorch Router v2/v3 checkpoints), optional
runtime or startup-merged LoRA adapters, and `/v1/chat/completions` (stream and non-stream).
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import queue
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

TAU_12 = 2.450
TAU_24 = 2.451
TAIL_WINDOW = 32
TAIL_WEIGHT = 0.65
HARD_PIN_CTX_TOKENS = 32768

_XML_TC_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_fast_tokenizer(model_dir: Path) -> Any:
    from transformers import PreTrainedTokenizerFast

    tok_file = model_dir / "tokenizer.json"
    tcfg_p = model_dir / "tokenizer_config.json"
    smap_p = model_dir / "special_tokens_map.json"
    ct_p = model_dir / "chat_template.jinja"

    tcfg = json.loads(tcfg_p.read_text(encoding="utf-8")) if tcfg_p.is_file() else {}
    smap = json.loads(smap_p.read_text(encoding="utf-8")) if smap_p.is_file() else {}
    chat_template = ct_p.read_text(encoding="utf-8") if ct_p.is_file() else tcfg.get("chat_template")

    def _tok_str(val: Any) -> str | None:
        if isinstance(val, dict):
            return str(val.get("content")) if val.get("content") is not None else None
        return str(val) if val is not None else None

    bos = _tok_str(tcfg.get("bos_token") or smap.get("bos_token"))
    eos = _tok_str(tcfg.get("eos_token") or smap.get("eos_token"))
    unk = _tok_str(tcfg.get("unk_token") or smap.get("unk_token"))
    pad = _tok_str(tcfg.get("pad_token") or smap.get("pad_token")) or eos
    return PreTrainedTokenizerFast(
        tokenizer_file=str(tok_file),
        bos_token=bos,
        eos_token=eos,
        unk_token=unk,
        pad_token=pad,
        chat_template=chat_template,
    )


def _normalize_messages_for_jinja(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    norm = copy.deepcopy(messages)
    for m in norm:
        tcs = m.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except Exception:
                        fn["arguments"] = {"command": fn["arguments"]}
    return norm


def _parse_output_parts(raw_text: str, *, prompt_prefills_think: bool = False) -> tuple[str, str, list[dict[str, Any]]]:
    reasoning = ""
    rest = raw_text
    if "</think>" in raw_text:
        idx = raw_text.find("</think>")
        reasoning = raw_text[:idx]
        if reasoning.startswith("<think>"):
            reasoning = reasoning[len("<think>") :]
        reasoning = reasoning.lstrip("\n")
        rest = raw_text[idx + len("</think>") :].lstrip("\n")
    elif prompt_prefills_think or raw_text.lstrip().startswith("<think>"):
        # Unclosed thinking (e.g., hit length or genuine repetition loop) stays in reasoning_content.
        reasoning = raw_text
        if reasoning.startswith("<think>"):
            reasoning = reasoning[len("<think>") :]
        reasoning = reasoning.lstrip("\n")
        return reasoning, "", []

    tool_calls: list[dict[str, Any]] = []
    for idx, m in enumerate(_XML_TC_RE.finditer(rest)):
        fname = m.group(1).strip()
        body = m.group(2)
        args: dict[str, Any] = {}
        for pm in _XML_PARAM_RE.finditer(body):
            pk = pm.group(1).strip()
            pv = pm.group(2)
            if pk == "timeout_sec":
                try:
                    args[pk] = int(pv.strip())
                except Exception:
                    pass
            else:
                args[pk] = pv
        tool_calls.append(
            {
                "id": f"call_bf16_{idx}_{uuid.uuid4().hex[:8]}",
                "type": "function",
                "function": {"name": fname, "arguments": json.dumps(args)},
            }
        )
    content = _XML_TC_RE.sub("", rest).strip() if tool_calls else rest
    return reasoning, content, tool_calls


def _is_subseq(needle: list[int], haystack: list[int]) -> bool:
    m = len(needle)
    n = len(haystack)
    if m == 0 or m > n:
        return False
    first = needle[0]
    last = needle[-1]
    for i in range(n - m + 1):
        if haystack[i] == first and haystack[i + m - 1] == last:
            if haystack[i : i + m] == needle:
                return True
    return False


def _detect_tok_loop(
    gen_ids: list[int],
    prompt_ids: list[int],
    tokenizer: Any = None,
    *,
    think_end_id: int | None = None,
) -> tuple[bool, str]:
    """Strict token-level genuine repetition-loop detector (zero false positives on code/CoT)."""
    del tokenizer
    seg = gen_ids
    if think_end_id is not None and think_end_id in gen_ids:
        seg = gen_ids[gen_ids.index(think_end_id) + 1 :]
    n = len(seg)
    if n < 48:
            return False, ""
    last = seg[-1]
    run = 0
    for tok in reversed(seg[-64:]):
        if tok == last:
            run += 1
        else:
            break
    if run >= 48:
        return True, f"tok_repeat:1x{run}"
    for p in range(2, min(63, n // 6) + 1):
        need = max(6, (48 + p - 1) // p)
        if n < p * need or seg[n - p - 1] != last:
            continue
        unit = seg[n - p : n]
        if len(set(unit)) < 2:
            continue
        if all(seg[n - r * p : n - (r - 1) * p] == unit for r in range(2, need + 1)):
            if not _is_subseq(unit * 2, prompt_ids):
                return True, f"tok_cycle:{p}x{need}"
    if n >= 192:
        tail16 = seg[n - 16 : n]
        for L in range(64, min(127, n // 3) + 1):
            if seg[n - L - 1] == last and seg[n - 2 * L - 1] == last and seg[n - L - 16 : n - L] == tail16:
                blk = seg[n - L : n]
                if seg[n - 2 * L : n - L] == blk and seg[n - 3 * L : n - 2 * L] == blk:
                    if not _is_subseq(blk, prompt_ids):
                        return True, f"exact_block_repeat:L={L}x3"
    if n >= 256:
        tail16 = seg[n - 16 : n]
        for L in range(128, min(1024, n // 2) + 1):
            if seg[n - L - 1] == last and seg[n - L - 16 : n - L] == tail16:
                if seg[n - L : n] == seg[n - 2 * L : n - L]:
                    blk128 = seg[n - 128 : n]
                    if not _is_subseq(blk128, prompt_ids):
                        return True, f"exact_block_repeat:L={L}x2"
    if n >= 640:
        tail16 = seg[n - 16 : n]
        blk128 = seg[n - 128 : n]
        if not _is_subseq(blk128, prompt_ids):
            hits = 1
            min_pos = max(0, n - 8192)
            pos = n - 256
            while pos >= min_pos:
                if seg[pos + 127] == last and seg[pos + 112 : pos + 128] == tail16:
                    if seg[pos : pos + 128] == blk128:
                        hits += 1
                        if hits >= 5:
                            return True, "noncontig_block_repeat:L=128x5"
                        pos -= 128
                        continue
                pos -= 1
    # Rule 6: Trailing 16-gram diversity collapse (genuine repetition loop, zero false positives on real code/CoT)
    if n >= 3072:
        tail_ng = seg[-3072:]
        total_ng = len(tail_ng) - 15
        uniq_ng = len({tuple(tail_ng[i : i + 16]) for i in range(total_ng)})
        if uniq_ng / float(total_ng) < 0.25:
            return True, f"ngram16_collapse:{uniq_ng}/{total_ng}"
    return False, ""


def infer_turn_meta_from_messages(
    msgs: list[dict[str, Any]],
    prompt_len: int,
    *,
    tokenizer: Any = None,
    tools: Any = None,
    enable_thinking: bool = True,
) -> tuple[dict[str, Any], str]:
    """Infer Router v3 turn metadata & Mondrian stratum cleanly from OpenAI `messages`."""
    assistant_turns = sum(1 for m in msgs if str(m.get("role") or "") == "assistant")
    tool_msgs = [m for m in msgs if str(m.get("role") or "") == "tool"]
    has_tools = bool(tools) or bool(tool_msgs)
    last_msg = msgs[-1] if msgs else {}
    last_text = str(last_msg.get("content") or "")
    # Inspect the latest 2 non-system messages for tool errors / tracebacks / retries
    recent_texts = [str(m.get("content") or "") for m in msgs[-2:] if str(m.get("role") or "") != "system"]
    recent_low = "\n".join(recent_texts).lower()

    has_traceback = any(
        tok in recent_low
        for tok in (
            "traceback (most recent call last)",
            "assertionerror",
            "syntaxerror",
            "typeerror:",
            "valueerror:",
            "keyerror:",
            "attributeerror:",
            "filenotfounderror",
            "importerror:",
            "modulenotfounderror",
            "errno ",
            "exception:",
        )
    )
    has_nonzero_exit = bool(
        re.search(
            r"(?:exit[ \t]*(?:code|status)|return[ \t]*code|returncode|exited[ \t]+with(?:[ \t]+code)?)[ \t]*[:=]?[ \t]*-?[1-9]\d*",
            recent_low,
        )
    )
    has_nonempty_stderr = bool(re.search(r"stderr[ \t]*:[ \t]*\S", recent_low))
    is_post_tool_error = bool(tool_msgs) and (
        has_nonzero_exit
        or has_nonempty_stderr
        or has_traceback
        or any(
            tok in recent_low
            for tok in (
                "command failed",
                "command not found",
                "permission denied",
                "no such file or directory",
                "error:",
                "failed (",
                "failed:",
                "tool_error",
            )
        )
    )
    if not is_post_tool_error and last_msg.get("role") == "user":
        is_post_tool_error = has_nonzero_exit or has_nonempty_stderr or any(
            tok in recent_low
            for tok in ("command failed", "tool_error")
        )
    is_retry_after_fail = (assistant_turns >= 1 and (is_post_tool_error or has_traceback)) or any(
        tok in recent_low
        for tok in (
            "try again",
            "fix the error",
            "previous attempt failed",
            "tests failed",
            "still failing",
        )
    )

    turn_start_idx = 0
    if tokenizer is not None and len(msgs) > 1:
        try:
            prefix_str = tokenizer.apply_chat_template(
                msgs[:-1],
                tools=tools,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=enable_thinking,
            )
            turn_start_idx = min(
                max(0, len(tokenizer.encode(prefix_str, add_special_tokens=False))),
                max(0, int(prompt_len) - 1),
            )
        except Exception:
            turn_start_idx = 0

    stratum = "multi_turn_terminal" if (has_tools or assistant_turns > 0 or is_post_tool_error or is_retry_after_fail) else "hard_code"
    turn_meta = {
        "turn_idx": int(assistant_turns),
        "turn_start_idx": int(turn_start_idx),
        "is_post_tool_error": bool(is_post_tool_error),
        "is_retry_after_fail": bool(is_retry_after_fail),
        "has_traceback": bool(has_traceback),
        "prompt_text": last_text,
        "domain": stratum,
    }
    return turn_meta, stratum


class _ServerLoRALinear(nn.Module):
    """Inference-only LoRA linear wrapper (`W(x) + (alpha / r) * B(A(x))`)."""

    def __init__(self, base: nn.Linear, *, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.rank, base.in_features), device=dev, dtype=torch.float32), requires_grad=False)
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.rank), device=dev, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_l = x if x.dtype == self.lora_A.dtype else x.to(self.lora_A.dtype)
        delta = F.linear(F.linear(x_l, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)


def _normalize_lora_tensor_key(key: str) -> tuple[str, str] | None:
    nk = str(key)
    for pref in ("base_model.model.model.", "base_model.model.", "model."):
        if nk.startswith(pref):
            nk = nk[len(pref) :]
    nk = nk.replace(".lora_A.default", ".lora_A").replace(".lora_B.default", ".lora_B")
    if nk.endswith(".lora_A.weight"):
        return nk[: -len(".lora_A.weight")], "A"
    if nk.endswith(".lora_A"):
        return nk[: -len(".lora_A")], "A"
    if nk.endswith(".lora_B.weight"):
        return nk[: -len(".lora_B.weight")], "B"
    if nk.endswith(".lora_B"):
        return nk[: -len(".lora_B")], "B"
    return None


def _resolve_lora_weights_and_config(lora_path: str | Path) -> tuple[Path, dict[str, Any]]:
    p = Path(lora_path)
    if not p.exists():
        raise FileNotFoundError(f"LoRA checkpoint path not found: {p}")
    cfg_dir = p if p.is_dir() else p.parent
    cfg: dict[str, Any] = {}
    for cfg_name in ("adapter_config.json", "lora_config.json"):
        cp = cfg_dir / cfg_name
        if cp.is_file():
            cfg.update(json.loads(cp.read_text(encoding="utf-8")))

    if p.is_file():
        weights_path = p
    else:
        weights_path = None
        for cand in (
            "lora_adapter.safetensors",
            "adapter_model.safetensors",
            "adapter_weights.pt",
            "adapter_model.bin",
        ):
            cp = p / cand
            if cp.is_file():
                weights_path = cp
                break
        if weights_path is None:
            raise FileNotFoundError(
                f"No LoRA weights file found in {p} "
                "(expected lora_adapter.safetensors, adapter_model.safetensors, adapter_weights.pt, or adapter_model.bin)"
            )
    return weights_path, cfg


def _load_lora_state_dict(weights_path: Path) -> dict[str, torch.Tensor]:
    if weights_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(weights_path), device="cpu")
    raw = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported LoRA weight payload type in {weights_path}: {type(raw).__name__}")
    return {str(k): v for k, v in raw.items() if isinstance(v, torch.Tensor)}


def apply_lora_checkpoint_to_model(
    model: nn.Module,
    lora_dir: str | Path,
    *,
    merge: bool = True,
) -> dict[str, Any]:
    """Load a LoRA checkpoint onto `model`, optionally merging `W <- W + (alpha/r) * B @ A`.

    Merging into base `nn.Linear` at startup gives zero decode overhead and 100% compatibility
    with `_decode_linear` M=16 padding and single-sweep mixed-depth decode.
    """
    weights_path, cfg = _resolve_lora_weights_and_config(lora_dir)
    sd = _load_lora_state_dict(weights_path)

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        parsed = _normalize_lora_tensor_key(k)
        if parsed is None:
            continue
        mod_path, which = parsed
        pairs.setdefault(mod_path, {})[which] = v

    if not pairs:
        raise RuntimeError(f"No LoRA A/B tensors found in {weights_path}")

    first_pair = next(iter(pairs.values()))
    if "A" not in first_pair or "B" not in first_pair:
        raise RuntimeError(f"Incomplete LoRA A/B tensor pair in {weights_path}")
    inferred_rank = int(first_pair["A"].shape[0])
    rank = int(cfg.get("rank") or cfg.get("r") or inferred_rank)
    alpha = float(cfg.get("alpha") or cfg.get("lora_alpha") or (2.0 * rank))
    if rank <= 0:
        raise ValueError(f"Invalid LoRA rank={rank} in {weights_path}")
    scaling = alpha / float(rank)

    named_mods = dict(model.named_modules())
    modules_applied = 0
    tensors_loaded = 0

    with torch.no_grad():
        for mod_path, ab in sorted(pairs.items()):
            if "A" not in ab or "B" not in ab:
                raise RuntimeError(f"Missing LoRA A or B for module {mod_path!r} in {weights_path}")
            if mod_path not in named_mods:
                raise KeyError(f"LoRA target module {mod_path!r} not found on model")
            a_t, b_t = ab["A"], ab["B"]
            if int(a_t.shape[0]) != rank or int(b_t.shape[1]) != rank:
                raise ValueError(
                    f"LoRA rank mismatch on {mod_path}: config rank={rank}, "
                    f"A={tuple(a_t.shape)}, B={tuple(b_t.shape)}"
                )

            mod = named_mods[mod_path]
            base_linear = mod.base if isinstance(mod, _ServerLoRALinear) else mod
            if not isinstance(base_linear, nn.Linear):
                raise TypeError(f"Expected nn.Linear at {mod_path!r}, got {type(base_linear).__name__}")
            if tuple(b_t.shape[0:1]) + tuple(a_t.shape[1:2]) != tuple(base_linear.weight.shape):
                raise ValueError(
                    f"LoRA projection shape mismatch on {mod_path}: base={tuple(base_linear.weight.shape)}, "
                    f"B@A=({b_t.shape[0]}, {a_t.shape[1]})"
                )

            dev = base_linear.weight.device
            if merge:
                delta = (b_t.to(device=dev, dtype=torch.float32) @ a_t.to(device=dev, dtype=torch.float32)) * scaling
                merged_w = (base_linear.weight.data.to(torch.float32) + delta).to(base_linear.weight.dtype)
                base_linear.weight.data.copy_(merged_w)
                if mod is not base_linear:
                    parent_path, _, leaf = mod_path.rpartition(".")
                    parent = named_mods[parent_path] if parent_path else model
                    setattr(parent, leaf, base_linear)
            else:
                wrapped = _ServerLoRALinear(base_linear, rank=rank, alpha=alpha)
                wrapped.lora_A.data.copy_(a_t.to(device=dev, dtype=torch.float32))
                wrapped.lora_B.data.copy_(b_t.to(device=dev, dtype=torch.float32))
                parent_path, _, leaf = mod_path.rpartition(".")
                parent = named_mods[parent_path] if parent_path else model
                setattr(parent, leaf, wrapped)

            modules_applied += 1
            tensors_loaded += 2

    return {
        "lora_dir": str(Path(lora_dir)),
        "weights_file": str(weights_path),
        "rank": rank,
        "alpha": alpha,
        "scaling": scaling,
        "merged": bool(merge),
        "modules_applied": modules_applied,
        "tensors_loaded": tensors_loaded,
        "sha256": sha256_file(weights_path),
    }


class BF16BatchEngine:
    def __init__(
        self,
        model_dir: Path,
        router_pt: Path,
        max_batch: int = 8,
        stratum_override: str | None = None,
        lora_dir: Path | None = None,
        merge_lora: bool = True,
        work_dir: Path | None = None,
        default_loops: str = "dynamic",
    ) -> None:
        self.default_loops: str | int = (
            "dynamic" if str(default_loops).strip().lower() in ("dynamic", "auto", "") else int(default_loops)
        )
        _py_dir = Path(__file__).resolve().parent
        if str(_py_dir) not in sys.path:
            sys.path.insert(0, str(_py_dir))
        if work_dir is not None and str(work_dir) not in sys.path:
            sys.path.insert(0, str(work_dir))

        try:
            from dory2_torch import Dory2ForCausalLM
            from router_loader import load_unified_router, route_prelude_h13
            from train_sdl_probe import compute_physical_context_limit
        except ImportError:
            from .dory2_torch import Dory2ForCausalLM
            from .router_loader import load_unified_router, route_prelude_h13
            from .train_sdl_probe import compute_physical_context_limit

        self._route_prelude_h13 = route_prelude_h13
        self.stratum_override = stratum_override
        self.device = torch.device("cuda")
        self.gpu_name = torch.cuda.get_device_name(0)
        cc_major, cc_minor = torch.cuda.get_device_capability(0)
        self.dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
        self.precision = "BF16" if self.dtype == torch.bfloat16 else "FP16"
        kv_quant = "bf16" if self.dtype == torch.bfloat16 else "fp16"

        self.max_batch = max(1, int(max_batch))
        self.tokenizer = load_fast_tokenizer(model_dir)
        unk_id = getattr(self.tokenizer, "unk_token_id", 0)
        eos_set = {11, 2}
        if isinstance(self.tokenizer.eos_token_id, int) and self.tokenizer.eos_token_id >= 0 and self.tokenizer.eos_token_id != unk_id:
            eos_set.add(int(self.tokenizer.eos_token_id))
        self.eos_ids = eos_set
        think_end_id = self.tokenizer.convert_tokens_to_ids("</think>")
        self.think_end_id = (
            int(think_end_id)
            if (isinstance(think_end_id, int) and think_end_id >= 0 and think_end_id != unk_id)
            else None
        )

        print(f"[bf16-server] Loading {self.precision} model on {self.gpu_name} (sm_{cc_major}{cc_minor}) from {model_dir}...", flush=True)
        t0 = time.monotonic()
        self.model = Dory2ForCausalLM.from_pretrained_safetensors(model_dir, dtype=self.dtype, device="cuda")
        self.lora_info: dict[str, Any] | None = None
        if lora_dir is not None:
            self.lora_info = apply_lora_checkpoint_to_model(self.model, lora_dir, merge=bool(merge_lora))
            print(
                f"[bf16-server] Applied LoRA from {self.lora_info['weights_file']} "
                f"(r={self.lora_info['rank']}, alpha={self.lora_info['alpha']}, "
                f"merged={self.lora_info['merged']}, modules={self.lora_info['modules_applied']}, "
                f"sha256={self.lora_info['sha256'][:12]}...)",
                flush=True,
            )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print(f"[bf16-server] Model loaded in {time.monotonic()-t0:.1f}s | alloc={torch.cuda.memory_allocated(0)/(1024**3):.2f} GiB", flush=True)

        self.router = load_unified_router(
            router_pt,
            device=self.device,
            tau_12=TAU_12,
            tau_24=TAU_24,
            tail_window=TAIL_WINDOW,
            tail_weight=TAIL_WEIGHT,
            hard_pin_ctx_tokens=HARD_PIN_CTX_TOKENS,
        )
        print(
            f"[bf16-server] Loaded unified router version={self.router.version} path={router_pt} sha256={self.router.sha256[:12]}...",
            flush=True,
        )

        free_b, _ = torch.cuda.mem_get_info(0)
        self.max_ctx = int(
            compute_physical_context_limit(
                self.model.cfg_dict,
                free_b,
                loops=4,
                kv_mode="per_loop",
                kv_quant=kv_quant,
                batch_size=1,
                reserve_frac=0.80,
            )
        )
        print(
            f"[bf16-server] Ready! gpu={self.gpu_name} precision={self.precision} "
            f"max_ctx={self.max_ctx:,} free_vram={free_b/(1024**3):.2f}GiB max_batch={self.max_batch}",
            flush=True,
        )

        self.req_q: queue.Queue[dict[str, Any]] = queue.Queue()
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    @torch.inference_mode()
    def _route_one(
        self,
        ids_2d: torch.Tensor,
        *,
        turn_meta: dict[str, Any] | None = None,
        stratum: str | None = None,
    ) -> tuple[int, float]:
        p_len = int(ids_2d.shape[1])
        x = self.model.embed_tokens(ids_2d)
        h_in = self.model._run_input_block(x, cache=None)
        k_sel, info = self._route_prelude_h13(
            self.router,
            h_in,
            prompt_len=p_len,
            turn_meta=turn_meta,
            stratum=self.stratum_override or stratum,
        )
        return int(k_sel), float(info["router_score"])

    def submit(self, payload: dict[str, Any], timeout_s: float = 730.0) -> dict[str, Any]:
        ev = threading.Event()
        cancelled = threading.Event()
        item: dict[str, Any] = {
            "payload": payload,
            "event": ev,
            "cancelled": cancelled,
            "deadline": time.monotonic() + float(timeout_s),
            "result": None,
        }
        self.req_q.put(item)
        if not ev.wait(timeout=float(timeout_s)):
            cancelled.set()
            return {"ok": False, "status": 504, "error": f"request timed out after {timeout_s:.0f}s"}
        return item["result"]

    def _loop(self) -> None:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        while True:
            first = self.req_q.get()
            batch = [first]
            deadline = time.monotonic() + 0.08
            while len(batch) < self.max_batch:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                try:
                    batch.append(self.req_q.get(timeout=rem))
                except queue.Empty:
                    break
            try:
                self._process_batch(batch)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                torch.cuda.empty_cache()
                for it in batch:
                    if it["result"] is None:
                        it["result"] = {"ok": False, "status": 500, "error": f"{type(exc).__name__}: {exc}"}
                        it["event"].set()

    def _prepare_one(self, it: dict[str, Any]) -> dict[str, Any] | None:
        if it.get("cancelled") is not None and it["cancelled"].is_set():
            return None
        if it.get("deadline") is not None and time.monotonic() > float(it["deadline"]):
            it["result"] = {"ok": False, "status": 504, "error": "request deadline expired in queue"}
            it["event"].set()
            return None
        p = it["payload"]
        msgs = _normalize_messages_for_jinja(p.get("messages") or [])
        tools = p.get("tools") or None
        enable_thinking = bool(p.get("enable_thinking", True))
        default_l = getattr(self, "default_loops", "dynamic")
        loops_req = p.get("loops", p.get("n_recurrent_loops", default_l))

        prompt_str = self.tokenizer.apply_chat_template(
            msgs,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        prompt_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
        if len(prompt_ids) >= self.max_ctx - 16:
            it["result"] = {
                "ok": False,
                "status": 400,
                "error": f"prompt context length {len(prompt_ids)} exceeds physical max_ctx {self.max_ctx}",
            }
            it["event"].set()
            return None

        ids_2d = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        if loops_req in ("dynamic", "auto", None):
            turn_meta, inferred_stratum = infer_turn_meta_from_messages(
                msgs,
                len(prompt_ids),
                tokenizer=self.tokenizer,
                tools=tools,
                enable_thinking=enable_thinking,
            )
            req_stratum = p.get("router_stratum") or inferred_stratum
            k_sel, r_score = self._route_one(ids_2d, turn_meta=turn_meta, stratum=str(req_stratum))
        else:
            k_sel = int(loops_req)
            r_score = float(k_sel)

        return {
            "item": it,
            "ids_2d": ids_2d,
            "prompt_ids": prompt_ids,
            "prompt_prefills_think": prompt_str.rstrip().endswith("<think>"),
            "k_sel": k_sel,
            "r_score": r_score,
            "max_new": max(1, self.max_ctx - len(prompt_ids)),
        }

    @staticmethod
    def _split_batched_cache(batched_cache: dict[str, Any], active_ks: list[int]) -> list[dict[str, Any]]:
        b = len(active_ks)
        pads = list(batched_cache.get("kv_pad_lens") or [0] * b)
        singles: list[dict[str, Any]] = [
            {"attn": {}, "gdp": {}, "kv_valid_mask": None, "kv_pad_lens": [0]} for _ in range(b)
        ]
        for key, d in batched_cache.get("gdp", {}).items():
            conv_t = d["conv"]
            ssm_t = d["ssm"]
            m_k = int(ssm_t.shape[0])
            for j in range(min(b, m_k)):
                singles[j]["gdp"][key] = {
                    "conv": conv_t[j : j + 1].contiguous(),
                    "ssm": ssm_t[j : j + 1].contiguous(),
                }
        for key, d in batched_cache.get("attn", {}).items():
            k_t = d["k"]
            v_t = d["v"]
            m_k = int(k_t.shape[0])
            for j in range(min(b, m_k)):
                pad_j = int(pads[j]) if j < len(pads) else 0
                singles[j]["attn"][key] = {
                    "k": k_t[j : j + 1, :, pad_j:, :].contiguous(),
                    "v": v_t[j : j + 1, :, pad_j:, :].contiguous(),
                }
        return singles

    @torch.inference_mode()
    def _process_batch(self, items: list[dict[str, Any]]) -> None:
        prepared: list[dict[str, Any]] = []
        for it in items:
            rec = self._prepare_one(it)
            if rec is not None:
                prepared.append(rec)
        if not prepared:
            return
        self._decode_mixed_group(prepared)

    @torch.inference_mode()
    def _decode_mixed_group(self, group: list[dict[str, Any]]) -> None:
        # Ensure descending k_sel order for Zero-Copy Prefix-Descending single-sweep decode.
        group = sorted(group, key=lambda r: int(r["k_sel"]), reverse=True)
        caches = []
        active = []
        active_ks: list[int] = []
        active_toks = []
        gen_lists: list[list[int]] = [[] for _ in group]
        fin_reasons: list[str] = ["stop"] * len(group)

        for gi, rec in enumerate(group):
            k_i = int(rec["k_sel"])
            c_i = self.model.new_cache()
            logits = self.model.forward(rec["ids_2d"], n_loops=k_i, kv_mode="per_loop", cache=c_i)
            nxt = int(logits[0, -1].argmax(dim=-1).item())
            gen_lists[gi].append(nxt)
            if nxt in self.eos_ids:
                fin_reasons[gi] = "stop"
            elif len(gen_lists[gi]) >= rec["max_new"]:
                fin_reasons[gi] = "length"
            else:
                caches.append(c_i)
                active.append(gi)
                active_ks.append(k_i)
                active_toks.append(nxt)

        if caches:
            batched_cache = self.model.stack_caches(caches, n_loops_per_seq=active_ks)
            del caches
            step = 0
            while active:
                step += 1
                inp = torch.tensor(active_toks, dtype=torch.long, device=self.device).unsqueeze(1)
                logits = self.model.forward(inp, n_loops=active_ks, kv_mode="per_loop", cache=batched_cache)
                nxt_toks = logits[:, -1, :].argmax(dim=-1).tolist()

                keep_pos = []
                new_active = []
                new_ks: list[int] = []
                new_toks = []
                now_ts = time.monotonic()
                for pos, (gi, k_i, nxt) in enumerate(zip(active, active_ks, nxt_toks)):
                    gen_lists[gi].append(int(nxt))
                    done = False
                    it_g = group[gi]["item"]
                    if (it_g.get("cancelled") is not None and it_g["cancelled"].is_set()) or (
                        it_g.get("deadline") is not None and now_ts > float(it_g["deadline"])
                    ):
                        fin_reasons[gi] = "cancelled"
                        done = True
                    elif int(nxt) in self.eos_ids:
                        fin_reasons[gi] = "stop"
                        done = True
                    elif len(gen_lists[gi]) >= group[gi]["max_new"]:
                        fin_reasons[gi] = "length"
                        done = True
                    elif len(gen_lists[gi]) >= 64 and (len(gen_lists[gi]) % 32 == 0):
                        is_loop, _ = _detect_tok_loop(
                            gen_lists[gi],
                            group[gi]["prompt_ids"],
                            self.tokenizer,
                            think_end_id=self.think_end_id,
                        )
                        if is_loop:
                            fin_reasons[gi] = "repetition_loop"
                            done = True
                    if done:
                        rec_d = group[gi]
                        if rec_d["item"]["result"] is None:
                            g_ids = gen_lists[gi]
                            c_ids = list(g_ids)
                            while c_ids and c_ids[-1] in self.eos_ids:
                                c_ids.pop()
                            r_txt = self.tokenizer.decode(c_ids, skip_special_tokens=False)
                            reas, cont, tcalls = _parse_output_parts(
                                r_txt,
                                prompt_prefills_think=bool(rec_d.get("prompt_prefills_think", False)),
                            )
                            f_r = "tool_calls" if (tcalls and fin_reasons[gi] == "stop") else fin_reasons[gi]
                            rec_d["item"]["result"] = {
                                "ok": True,
                                "reasoning_content": reas,
                                "content": cont,
                                "tool_calls": tcalls,
                                "finish_reason": f_r,
                                "prompt_tokens": len(rec_d["prompt_ids"]),
                                "completion_tokens": len(g_ids),
                                "dory_routed_loops": rec_d["k_sel"],
                                "dory_router_score": rec_d["r_score"],
                            }
                            rec_d["item"]["event"].set()
                    else:
                        keep_pos.append(pos)
                        new_active.append(gi)
                        new_ks.append(k_i)
                        new_toks.append(int(nxt))

                if not keep_pos:
                    break
                if len(keep_pos) < len(active):
                    batched_cache = self.model.slice_cache(batched_cache, keep_pos)
                active = new_active
                active_ks = new_ks
                active_toks = new_toks

                if step % 256 == 0:
                    free_b, _ = torch.cuda.mem_get_info(self.device)
                    max_g = max((len(gen_lists[gi]) for gi in active), default=0)
                    print(
                        f"[bf16-server] step={step} active={len(active)} ks={active_ks} "
                        f"q={self.req_q.qsize()} max_gen={max_g} free={free_b/1024**3:.1f}GiB",
                        flush=True,
                    )

                # Continuous-batching refill: pull newly arrived requests from req_q into open slots!
                if step % 8 == 0 and len(active) < self.max_batch and not self.req_q.empty():
                    free_b, _ = torch.cuda.mem_get_info(self.device)
                    if free_b >= 2 * 1024**3:
                        new_recs: list[dict[str, Any]] = []
                        while len(active) + len(new_recs) < self.max_batch:
                            try:
                                nxt_it = self.req_q.get_nowait()
                            except queue.Empty:
                                break
                            rec_n = self._prepare_one(nxt_it)
                            if rec_n is not None:
                                new_recs.append(rec_n)
                        if new_recs:
                            add_caches: list[dict[str, Any]] = []
                            add_active: list[int] = []
                            add_ks: list[int] = []
                            add_toks: list[int] = []
                            for rec_n in new_recs:
                                gi_n = len(group)
                                group.append(rec_n)
                                gen_lists.append([])
                                fin_reasons.append("stop")
                                k_n = int(rec_n["k_sel"])
                                c_n = self.model.new_cache()
                                lg_n = self.model.forward(rec_n["ids_2d"], n_loops=k_n, kv_mode="per_loop", cache=c_n)
                                tok_n = int(lg_n[0, -1].argmax(dim=-1).item())
                                gen_lists[gi_n].append(tok_n)
                                if tok_n in self.eos_ids or len(gen_lists[gi_n]) >= rec_n["max_new"]:
                                    fin_reasons[gi_n] = "stop" if tok_n in self.eos_ids else "length"
                                    c_ids = [t for t in gen_lists[gi_n] if t not in self.eos_ids]
                                    r_txt = self.tokenizer.decode(c_ids, skip_special_tokens=False)
                                    reas, cont, tcalls = _parse_output_parts(
                                        r_txt, prompt_prefills_think=bool(rec_n.get("prompt_prefills_think", False))
                                    )
                                    rec_n["item"]["result"] = {
                                        "ok": True,
                                        "reasoning_content": reas,
                                        "content": cont,
                                        "tool_calls": tcalls,
                                        "finish_reason": "tool_calls" if (tcalls and fin_reasons[gi_n] == "stop") else fin_reasons[gi_n],
                                        "prompt_tokens": len(rec_n["prompt_ids"]),
                                        "completion_tokens": len(gen_lists[gi_n]),
                                        "dory_routed_loops": rec_n["k_sel"],
                                        "dory_router_score": rec_n["r_score"],
                                    }
                                    rec_n["item"]["event"].set()
                                else:
                                    add_caches.append(c_n)
                                    add_active.append(gi_n)
                                    add_ks.append(k_n)
                                    add_toks.append(tok_n)
                            if add_caches:
                                cur_singles = self._split_batched_cache(batched_cache, active_ks)
                                del batched_cache
                                merged_rows = list(zip(cur_singles + add_caches, active + add_active, active_ks + add_ks, active_toks + add_toks))
                                merged_rows.sort(key=lambda t: t[2], reverse=True)
                                all_c = [t[0] for t in merged_rows]
                                active = [t[1] for t in merged_rows]
                                active_ks = [t[2] for t in merged_rows]
                                active_toks = [t[3] for t in merged_rows]
                                batched_cache = self.model.stack_caches(all_c, n_loops_per_seq=active_ks)
                                del all_c, cur_singles, add_caches

            del batched_cache
            torch.cuda.empty_cache()

        for gi, rec in enumerate(group):
            if rec["item"]["result"] is not None:
                continue
            gen_ids = gen_lists[gi]
            clean_ids = list(gen_ids)
            while clean_ids and clean_ids[-1] in self.eos_ids:
                clean_ids.pop()
            raw_text = self.tokenizer.decode(clean_ids, skip_special_tokens=False)
            reasoning, content, tool_calls = _parse_output_parts(
                raw_text,
                prompt_prefills_think=bool(rec.get("prompt_prefills_think", False)),
            )
            fin = "tool_calls" if (tool_calls and fin_reasons[gi] == "stop") else fin_reasons[gi]
            rec["item"]["result"] = {
                "ok": True,
                "reasoning_content": reasoning,
                "content": content,
                "tool_calls": tool_calls,
                "finish_reason": fin,
                "prompt_tokens": len(rec["prompt_ids"]),
                "completion_tokens": len(gen_ids),
                "dory_routed_loops": rec["k_sel"],
                "dory_router_score": rec["r_score"],
            }
            rec["item"]["event"].set()


def make_handler(engine: BF16BatchEngine, model_id: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.startswith("/health"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": model_id,
                        "gpu": engine.gpu_name,
                        "precision": engine.precision,
                        "max_ctx": engine.max_ctx,
                        "lora": getattr(engine, "lora_info", None),
                    },
                )
            elif self.path.startswith("/v1/models"):
                self._send_json(200, {"object": "list", "data": [{"id": model_id, "object": "model"}]})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self.path.startswith("/v1/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            clen = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(clen)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"bad json: {exc}"})
                return

            stream = bool(payload.get("stream", False))
            res = engine.submit(payload)
            if not res.get("ok"):
                self._send_json(int(res.get("status", 500)), {"error": res.get("error", "inference error")})
                return

            req_id = f"chatcmpl-bf16-{uuid.uuid4().hex[:10]}"
            usage = {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                "dory_routed_loops": res["dory_routed_loops"],
                "dory_router_score": round(res["dory_router_score"], 4),
            }

            if not stream:
                msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": res["content"],
                    "reasoning_content": res["reasoning_content"],
                }
                if res["tool_calls"]:
                    msg["tool_calls"] = res["tool_calls"]
                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "model": model_id,
                        "choices": [{"index": 0, "message": msg, "finish_reason": res["finish_reason"]}],
                        "usage": usage,
                    },
                )
                return

            chunks: list[bytes] = []
            if res["reasoning_content"]:
                chunks.append(
                    f"data: {json.dumps({'id': req_id, 'object': 'chat.completion.chunk', 'model': model_id, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'reasoning_content': res['reasoning_content']}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode("utf-8")
                )
            if res["content"]:
                chunks.append(
                    f"data: {json.dumps({'id': req_id, 'object': 'chat.completion.chunk', 'model': model_id, 'choices': [{'index': 0, 'delta': {'content': res['content']}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode("utf-8")
                )
            if res["tool_calls"]:
                indexed_tcs = [dict(tc, index=i) for i, tc in enumerate(res["tool_calls"])]
                chunks.append(
                    f"data: {json.dumps({'id': req_id, 'object': 'chat.completion.chunk', 'model': model_id, 'choices': [{'index': 0, 'delta': {'tool_calls': indexed_tcs}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode("utf-8")
                )
            chunks.append(
                f"data: {json.dumps({'id': req_id, 'object': 'chat.completion.chunk', 'model': model_id, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': res['finish_reason']}], 'usage': usage}, ensure_ascii=False)}\n\n".encode("utf-8")
            )
            chunks.append(b"data: [DONE]\n\n")
            body = b"".join(chunks)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="CUDA/Triton OpenAI server for Dory 2.0 + Unified Router v2/v3.")
    ap.add_argument("--model-dir", type=Path, default=Path("./models/dory2-4b"))
    ap.add_argument("--router", "--router-pt", dest="router_pt", type=Path, default=Path("./router.d2rt"))
    ap.add_argument("--loops", type=str, default="dynamic", help="Default loop mode (dynamic or 1|2|4)")
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--lora-dir", type=Path, default=None, help="Optional LoRA checkpoint dir/file to load")
    ap.add_argument(
        "--merge-lora",
        "--lora-merge",
        dest="merge_lora",
        action="store_true",
        default=True,
        help="Merge LoRA weights W <- W + (alpha/r) * B @ A into base nn.Linear at startup (zero decode overhead; default)",
    )
    ap.add_argument(
        "--no-merge-lora",
        dest="merge_lora",
        action="store_false",
        help="Keep LoRA attached as runtime wrapper instead of merging into base nn.Linear",
    )
    ap.add_argument("--stratum", type=str, default=None, help="Optional Mondrian stratum override (hard_code|multi_turn_terminal|general)")
    ap.add_argument("--model-id", type=str, default="dory2-4b")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8205)
    ap.add_argument("--max-batch", type=int, default=8)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    engine = BF16BatchEngine(
        args.model_dir,
        args.router_pt,
        max_batch=args.max_batch,
        stratum_override=args.stratum,
        lora_dir=args.lora_dir,
        merge_lora=bool(args.merge_lora),
        work_dir=args.work_dir,
        default_loops=args.loops,
    )
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.model_id))
    print(f"[bf16-server] Listening on http://{args.host}:{args.port}/v1", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
