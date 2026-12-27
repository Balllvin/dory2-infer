#!/usr/bin/env bash
set -euo pipefail

# Drop-in OpenAI-compatible HTTP/SSE launcher for Dory 2.0 4B on Apple Silicon (pure C11 + Metal 4).
# Physics-only limits: --max-ctx 0 (auto-sized from free unified RAM), Natural Thinking ON,
# zero hardcoded max_new_tokens / think_budget, repetition-loop stop only.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL="${MODEL:-${DORY2_MODEL_DIR:-./models/dory-2.0-DL-OBLITERATED-FITQ}}"
SHADERS="${SHADERS:-$ROOT_DIR/shaders}"
BIN="${BIN:-$ROOT_DIR/build/dory2-mac}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18220}"
LOOPS="${LOOPS:-4}"
ROUTER="${ROUTER:-}"
ROUTER_TAU_12="${ROUTER_TAU_12:-0}"
ROUTER_TAU_24="${ROUTER_TAU_24:-0}"
KV_MODE="${KV_MODE:-per_loop}"
KV_QUANT="${KV_QUANT:-fp16}"
KV_ROT="${KV_ROT:-0}"
SPEC="${SPEC:-none}"
DRAFT_LOOPS="${DRAFT_LOOPS:-1}"
SPEC_TOKENS="${SPEC_TOKENS:-3}"
DRAFTER="${DRAFTER:-}"
LORA="${LORA:-}"
LORA_ADAPTERS="${LORA_ADAPTERS:-}"
LORA_SCALE="${LORA_SCALE:-1.0}"
MAX_SLOTS="${MAX_SLOTS:-16}"
GEMV_MODE="${GEMV_MODE:-auto}"
MEM_BUDGET_GB="${MEM_BUDGET_GB:-0}"
RAM_BUDGET_MB="${RAM_BUDGET_MB:-0}"
CACHE_RAM_MB="${CACHE_RAM_MB:-0}"
L3_DIR="${L3_DIR:-}"
L3_GB="${L3_GB:-0}"
MODEL_ID="${MODEL_ID:-NVIDIA-Nemotron-Labs-Dory2.0-4B}"
TOOL_FORMAT="${TOOL_FORMAT:-auto}"

if [[ ! -x "$BIN" ]]; then
  echo "ERROR: $BIN not built. Run: make -C $ROOT_DIR all" >&2
  exit 1
fi

EXTRA=()
if [[ -n "$ROUTER" ]]; then
  EXTRA+=(--router "$ROUTER")
fi
if [[ "$ROUTER_TAU_12" != "0" ]]; then
  EXTRA+=(--router-tau-12 "$ROUTER_TAU_12")
fi
if [[ "$ROUTER_TAU_24" != "0" ]]; then
  EXTRA+=(--router-tau-24 "$ROUTER_TAU_24")
fi
if [[ "$KV_ROT" == "1" ]]; then
  EXTRA+=(--kv-rot)
fi
if [[ -n "$DRAFTER" ]]; then
  EXTRA+=(--drafter "$DRAFTER")
fi
HAS_LORA=0
if [[ -n "$LORA" ]]; then
  EXTRA+=(--lora-adapter "$LORA")
  HAS_LORA=1
fi
if [[ -n "$LORA_ADAPTERS" ]]; then
  IFS=',' read -r -a _LORA_ARR <<< "$LORA_ADAPTERS"
  for _la in "${_LORA_ARR[@]}"; do
    _la="${_la#"${_la%%[![:space:]]*}"}"
    _la="${_la%"${_la##*[![:space:]]}"}"
    if [[ -n "$_la" ]]; then
      EXTRA+=(--lora-adapter "$_la")
      HAS_LORA=1
    fi
  done
fi
if [[ "$HAS_LORA" == "1" ]]; then
  EXTRA+=(--lora-scale "$LORA_SCALE")
fi
if [[ "$RAM_BUDGET_MB" != "0" ]]; then
  EXTRA+=(--ram-budget-mb "$RAM_BUDGET_MB")
fi
if [[ "$CACHE_RAM_MB" != "0" ]]; then
  EXTRA+=(--cache-ram-mb "$CACHE_RAM_MB")
fi
if [[ -n "$L3_DIR" ]]; then
  EXTRA+=(--l3-dir "$L3_DIR")
fi
if [[ "$L3_GB" != "0" ]]; then
  EXTRA+=(--l3-gb "$L3_GB")
fi

exec "$BIN" \
  --model "$MODEL" \
  --shaders "$SHADERS" \
  --host "$HOST" \
  --port "$PORT" \
  --loops "$LOOPS" \
  --kv-mode "$KV_MODE" \
  --kv-quant "$KV_QUANT" \
  --spec "$SPEC" \
  --draft-loops "$DRAFT_LOOPS" \
  --spec-tokens "$SPEC_TOKENS" \
  --max-ctx 0 \
  --max-slots "$MAX_SLOTS" \
  --gemv-mode "$GEMV_MODE" \
  --mem-budget-gb "$MEM_BUDGET_GB" \
  --model-id "$MODEL_ID" \
  --tool-format "$TOOL_FORMAT" \
  "${EXTRA[@]}" \
  "$@"
