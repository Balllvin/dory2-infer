#!/usr/bin/env python3
"""100% HF Tokenizer & Chat-Template Parity Test Runner for dory2-mac-infer.

Compares C dory2_tokenizer_encode() token IDs against HuggingFace `tokenizers`
loaded from `${DORY2_MODEL_DIR:-./models/dory-2.0-DL-OBLITERATED-FITQ}/tokenizer.json`,
and compares C dory2_chat_render_request_json_ex() output byte-for-byte against
`chat_template.jinja`.
"""

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import jinja2
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_PATH = REPO_ROOT / "build" / "test_tokenizer_parity"
MODEL_DIR = Path(
    os.environ.get("DORY2_MODEL_DIR", "./models/dory-2.0-DL-OBLITERATED-FITQ")
)
TOK_JSON = MODEL_DIR / "tokenizer.json"
CHAT_JINJA = MODEL_DIR / "chat_template.jinja"


TOKENIZER_CASES = [
    # Identifiers / snake_case / kebab-case / dot-separated (#23/#25/#27 smoking gun)
    ("id:ACCEPT_INCUMBENT", "ACCEPT_INCUMBENT"),
    ("id:upgrade_directives", "upgrade_directives"),
    ("id:quality_band", "quality_band"),
    ("id:EV-FTAI-EST-01", "EV-FTAI-EST-01"),
    ("id:EV-FCX-FUND-01", "EV-FCX-FUND-01"),
    ("id:ANTO.L", "ANTO.L"),
    ("id:LUN.TO", "LUN.TO"),
    ("id:rev_growth_pct", "rev_growth_pct"),
    ("id:min_mktcap_b", "min_mktcap_b"),
    ("id:mixed_camel_snake", "get_HTTPResponse200_v2 __init__ _private_var FOO_BAR_baz"),
    # Python code + multi-level indentation + trailing spaces + CRLF
    (
        "py:lru_cache",
        "from collections import OrderedDict\n\n"
        "class LRUCache:\n"
        "    def __init__(self, cap: int):\n"
        "        self.cap = cap\n"
        "        self.d = OrderedDict()\n\n"
        "    def get(self, k: int) -> int:\n"
        "        if k not in self.d:\n"
        "            return -1\n"
        "        self.d.move_to_end(k)\n"
        "        return self.d[k]\n",
    ),
    ("py:move_to_end", "self.d.move_to_end(k)"),
    ("ws:indent_levels", "  a\n    b\n      c\n        d\n\t\te\r\n  \r\n   \n  x   "),
    ("ws:newlines_mix", " \n   \n  x\r\n\r\n\n\t  \n"),
    ("ws:punct_slashes", "://\n:\n//\nhttp://localhost:8204/v1/chat/completions\n"),
    # File paths
    ("path:c_source", "metal/src/dory2_tokenizer.c"),
    ("path:mac_model", "./models/dory-2.0-DL-OBLITERATED-FITQ/model.safetensors"),
    # XML tool calls
    ("xml:tool_inline", "<function=run_screen><parameter=ticker>AAPL</parameter></function>"),
    (
        "xml:tool_block",
        "<tool_call>\n<function=run_screen>\n<parameter=ticker>\nAAPL\n</parameter>\n"
        "<parameter=min_mktcap_b>\n5.0\n</parameter>\n"
        "<parameter=rev_growth_pct>\n15.5\n</parameter>\n"
        "</function>\n</tool_call>",
    ),
    # JSON schemas
    (
        "json:schema",
        json.dumps(
            {
                "verdict": "ACCEPT_INCUMBENT",
                "upgrade_directives": ["check EV-FTAI-EST-01", "compare EV-FCX-FUND-01"],
                "quality_band": "A+",
                "tickers": ["ANTO.L", "LUN.TO", "FTAI", "FCX"],
                "metrics": {"rev_growth_pct": 24.8, "min_mktcap_b": 12.5, "ok": True},
            },
            indent=2,
        ),
    ),
    # Multi-byte UTF-8: math symbols, arrows, CJK, emoji, accented Unicode, combining marks
    ("utf8:math_symbols", "a ≡ b, x ≠ y, ✓ passed, A → B, ∀x ∈ ℝ, ∑_{i=1}^n α_i Ω"),
    ("utf8:accented", "Café über naïve résumé Zürich Łódź Ω α β γ Δ π Σ"),
    ("utf8:cjk_mixed", "中文测试 日本語テスト 한국어 AA中A 中A中 a中A"),
    ("utf8:emoji", "Launch 🚀🔥✅⚠️👨‍👩‍👧‍👦 100% ready!"),
    ("utf8:combining_marks", "e\u0301 \u0301a a\u0301b !!\u0301 !!中 Café"),
    ("utf8:unicode_ws", "\u00A0abc \u3000def \u0085ghi\u2003jkl"),
    ("utf8:contractions", "don't can't I'll we've they're it's isn't I'd I'm YOU'RE"),
    # Numbers
    ("num:integers", "0 1 42 12345 9876543210"),
    ("num:finance", "78.40% $1,881.7M -3.25% +14.02bps 1.5e-4 €42,500.00 £99.95"),
    ("num:unicode_nums", "² ³ ½ ¾ Ⅰ Ⅱ Ⅲ ١٢٣ ٤٥٦"),
    # Full chat-template prompt with special tokens
    (
        "chat:full_prompt",
        "<|im_start|>system\nYou are a financial analyst.\n\n"
        "# Tools\n\n<tools>\n<function>\n<name>run_screen</name>\n</function>\n</tools><|im_end|>\n"
        "<|im_start|>user\nScreen ANTO.L and LUN.TO for rev_growth_pct >= 15% and min_mktcap_b >= 2.5.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nChecking EV-FTAI-EST-01 ≡ EV-FCX-FUND-01 → ✓\n</think>\n"
        "<tool_call>\n<function=run_screen>\n<parameter=ticker>\nANTO.L\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n{\"ticker\":\"ANTO.L\",\"rev_growth_pct\":18.4}\n</tool_response>\n"
        "<tool_response>\n{\"ticker\":\"LUN.TO\",\"rev_growth_pct\":21.2}\n</tool_response>\n<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n",
    ),
]


def build_fuzz_cases():
    rng = random.Random(20261226)
    alphabet = list(
        "abcABCxyzXYZ0123456789 _-./():;=,'\"\\<>[]{}\t\r\n"
        "éüΩα≡≠✓→中🚀\u0301\u00A0\u3000²"
    )
    out = []
    for i in range(40):
        n = rng.randint(12, 120)
        s = "".join(rng.choice(alphabet) for _ in range(n))
        out.append((f"fuzz:{i:02d}", s))
    return out


def test_tokenizer_parity():
    hf_tok = Tokenizer.from_file(str(TOK_JSON))
    cases = TOKENIZER_CASES + build_fuzz_cases()

    payload = bytearray()
    for _, text in cases:
        raw = text.encode("utf-8")
        payload.extend(f"1 {len(raw)}\n".encode("ascii"))
        payload.extend(raw)

    proc = subprocess.run(
        [str(BIN_PATH), "--tokenizer", str(TOK_JSON), "--batch"],
        input=bytes(payload),
        capture_output=True,
        check=True,
    )
    c_lines = proc.stdout.decode("ascii").splitlines()
    assert len(c_lines) == len(cases), f"Expected {len(cases)} lines, got {len(c_lines)}"

    failures = []
    total_tokens = 0
    for (name, text), line in zip(cases, c_lines):
        c_ids = [int(x) for x in line.split(",")] if line else []
        hf_ids = hf_tok.encode(text, add_special_tokens=False).ids
        total_tokens += len(hf_ids)
        if c_ids != hf_ids:
            failures.append((name, text, hf_ids, c_ids))

    if failures:
        print(f"FAIL: {len(failures)}/{len(cases)} tokenizer parity mismatches!")
        for name, text, hf_ids, c_ids in failures[:10]:
            print(f"  [{name}] text={text!r}")
            print(f"    HF ({len(hf_ids)}): {hf_ids[:25]}")
            print(f"    C  ({len(c_ids)}): {c_ids[:25]}")
        return False

    print(
        f"PASS: 100.0% HF tokenizer parity ({len(cases)}/{len(cases)} cases, "
        f"{total_tokens} tokens, 0 diffs)"
    )
    return True


def test_chat_template_parity():
    tpl_src = CHAT_JINJA.read_text(encoding="utf-8")
    env = jinja2.Environment()
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    tpl = env.from_string(tpl_src)

    chat_cases = [
        (
            "single_user",
            {"messages": [{"role": "user", "content": "Hello"}]},
            {"enable_thinking": True},
        ),
        (
            "single_user_no_think",
            {"messages": [{"role": "user", "content": "Hello"}], "enable_thinking": False},
            {"enable_thinking": False},
        ),
        (
            "multi_turn_plain_truncate",
            {
                "messages": [
                    {"role": "system", "content": "You are concise."},
                    {"role": "user", "content": "Turn 1"},
                    {
                        "role": "assistant",
                        "reasoning_content": "old reasoning to strip",
                        "content": "Answer 1",
                    },
                    {"role": "user", "content": "Turn 2"},
                ]
            },
            {"enable_thinking": True},
        ),
        (
            "multi_turn_inline_think_truncate",
            {
                "messages": [
                    {"role": "user", "content": "Turn 1"},
                    {
                        "role": "assistant",
                        "content": "<think>\ninline old thought\n</think>\nAnswer 1",
                    },
                    {"role": "user", "content": "Turn 2"},
                ]
            },
            {"enable_thinking": True},
        ),
        (
            "multi_turn_no_think_tag",
            {
                "messages": [
                    {"role": "user", "content": "Turn 1"},
                    {"role": "assistant", "content": "Plain answer 1"},
                    {"role": "user", "content": "Turn 2"},
                ]
            },
            {"enable_thinking": True},
        ),
        (
            "multi_turn_preserve_when_truncate_false",
            {
                "truncate_history_thinking": False,
                "messages": [
                    {"role": "user", "content": "Turn 1"},
                    {
                        "role": "assistant",
                        "reasoning_content": "keep this reasoning",
                        "content": "Answer 1",
                    },
                    {"role": "user", "content": "Turn 2"},
                ],
            },
            {"enable_thinking": True, "truncate_history_thinking": False},
        ),
        (
            "parallel_tool_responses_grouped",
            {
                "messages": [
                    {"role": "system", "content": "Sys"},
                    {"role": "user", "content": "Check AAPL and MSFT"},
                    {
                        "role": "assistant",
                        "reasoning_content": "calling two tools",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "get_price",
                                    "arguments": {"ticker": "AAPL"},
                                },
                            },
                            {
                                "id": "c2",
                                "type": "function",
                                "function": {
                                    "name": "get_price",
                                    "arguments": {"ticker": "MSFT"},
                                },
                            },
                        ],
                    },
                    {"role": "tool", "content": '{"price": 200}'},
                    {"role": "tool", "content": '{"price": 400}'},
                ]
            },
            {"enable_thinking": True},
        ),
        (
            "parallel_tools_then_followup_turn",
            {
                "messages": [
                    {"role": "user", "content": "Turn 1"},
                    {
                        "role": "assistant",
                        "reasoning_content": "old tool think",
                        "content": "Let me check",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "get_price",
                                    "arguments": {"ticker": "AAPL"},
                                },
                            }
                        ],
                    },
                    {"role": "tool", "content": "200"},
                    {"role": "tool", "content": "201"},
                    {
                        "role": "assistant",
                        "reasoning_content": "old final think",
                        "content": "Done",
                    },
                    {"role": "user", "content": "Turn 2"},
                ]
            },
            {"enable_thinking": True},
        ),
        (
            "medium_effort_last_user",
            {
                "reasoning_effort": "medium",
                "messages": [
                    {"role": "user", "content": "First"},
                    {"role": "assistant", "content": "Reply"},
                    {"role": "user", "content": "Second"},
                ],
            },
            {"enable_thinking": True, "medium_effort": True},
        ),
    ]

    failures = []
    for name, req_obj, jkw in chat_cases:
        expected = tpl.render(
            messages=req_obj["messages"],
            tools=req_obj.get("tools", []),
            add_generation_prompt=True,
            **jkw,
        )
        proc = subprocess.run(
            [str(BIN_PATH), "--chat-render"],
            input=json.dumps(req_obj).encode("utf-8"),
            capture_output=True,
            check=True,
        )
        got = proc.stdout.decode("utf-8")
        if got != expected:
            failures.append((name, expected, got))

    if failures:
        print(f"FAIL: {len(failures)}/{len(chat_cases)} chat_template.jinja mismatches!")
        for name, exp, got in failures:
            print(f"  [{name}]")
            print(f"    EXP: {exp!r}")
            print(f"    GOT: {got!r}")
        return False

    print(
        f"PASS: 100.0% chat_template.jinja byte-for-byte parity "
        f"({len(chat_cases)}/{len(chat_cases)} cases, 0 diffs)"
    )
    return True


def main():
    if not BIN_PATH.exists():
        print(f"ERROR: {BIN_PATH} not found; run `make test-tokenizer-parity` first", file=sys.stderr)
        return 1
    ok_tok = test_tokenizer_parity()
    ok_chat = test_chat_template_parity()
    return 0 if (ok_tok and ok_chat) else 1


if __name__ == "__main__":
    raise SystemExit(main())
