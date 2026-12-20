#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#
# Reproducible same-card comparison wrapper for DX-M1: runs dx_open_rt and/or
# dx_open_llm against stock DX-RT with exclusive device guard and thermal gate.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON="${PYTHON:-python3}"

MODE="all"
OUTPUT_DIR="/tmp/dx-open-compare"
DEVICE="/dev/dxrt0"
ROUNDS=2
LOOPS=100
SECONDS_WIN=5
FRAMES=1
MOCK=0
DRY_RUN=0
SKIP_THERMAL=0
MAX_START_TEMP=70
MAX_END_TEMP=85
MIN_CLOCK_MHZ=1000
MAX_ABS_DIFF_TOL="0.0"
OFFICIAL_VERSION=""
NO_REFERENCE=0

MODEL=""
VISION_NAME=""
INPUTS=""
OFFICIAL_BACKEND="python"
PACK=""
GRAPHS=""
PREFILL_DIR=""
IDS=""
LLM_NAME="dx-llm"
LLM_BINARY="dx_open_llm"
LFM3=0
PREFILL=0
THREADS=4
SPIN_US=2000
MAX_NEW=128
CTX=512
OFFICIAL_CMD=""
OFFICIAL_BASELINE=""

usage() {
    cat <<'EOF'
Usage: bench/run_compare.sh [OPTIONS]

Options:
  --mode vision|llm|all       Suite section to run (default: all)
  --output-dir DIR            Output directory (default: /tmp/dx-open-compare)
  --device PATH               DX-M1 device node (default: /dev/dxrt0)
  --rounds N                  Alternating rounds per benchmark (default: 2)
  --mock                      Hardware-free mock run with synthetic outputs
  --dry-run                   Print planned commands without executing hardware
  --skip-thermal-gate         Disable temperature and clock gating
  --max-start-temp C          Max cool-start temperature (default: 70)
  --max-end-temp C            Max end-of-run temperature (default: 85)
  --min-clock-mhz MHZ         Minimum NPU clock in MHz (default: 1000)
  --max-abs-diff-tol FLOAT    Maximum allowed abs diff for parity (default: 0.0)
  --official-version VER      Vision DX-RT version (default: 3.5.0), also labels the LLM report
  --no-reference              Skip the bench/reference/*.csv sections in reports

Vision options:
  --model PATH                Path to .dxnn model
  --vision-name LABEL         Model label for the vision report (default: model file stem)
  --inputs DIR                Directory with <tensor>_<frame>.bin files
  --official-backend BACKEND  python or dxrun (default: python)
  --loops N                   dx_open_rt benchmark loops (default: 100)
  --seconds N                 dxrun window duration in seconds (default: 5)
  --frames N                  Frames captured for parity diff (default: 1)

LLM options:
  --name LABEL                Model label for LLM report
  --llm-binary BIN            dx_open_llm or dx_open_vlm (default: dx_open_llm)
  --pack DIR                  LLM pack directory
  --graphs DIR                LLM graphs directory
  --prefill-dir DIR           Optional separate prefill graphs directory
  --ids FILE                  Prompt token IDs file
  --lfm3                      Pass --lfm3 to dx_open_llm
  --prefill                   Pass --prefill to dx_open_llm
  --threads N                 Host CPU threads (default: 4)
  --spin-us N                 Driver completion spin budget (default: 2000)
  --max-new N                 Decode length (default: 128)
  --ctx N                     Context window length (default: 512)
  --official-cmd TEMPLATE     Stock runner command template
  --official-baseline FILE    JSON or CSV stock baseline file
  -h, --help                  Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --rounds) ROUNDS="$2"; shift 2 ;;
        --loops) LOOPS="$2"; shift 2 ;;
        --seconds) SECONDS_WIN="$2"; shift 2 ;;
        --frames) FRAMES="$2"; shift 2 ;;
        --mock) MOCK=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --skip-thermal-gate) SKIP_THERMAL=1; shift ;;
        --max-start-temp) MAX_START_TEMP="$2"; shift 2 ;;
        --max-end-temp) MAX_END_TEMP="$2"; shift 2 ;;
        --min-clock-mhz) MIN_CLOCK_MHZ="$2"; shift 2 ;;
        --max-abs-diff-tol) MAX_ABS_DIFF_TOL="$2"; shift 2 ;;
        --official-version) OFFICIAL_VERSION="$2"; shift 2 ;;
        --no-reference) NO_REFERENCE=1; shift ;;
        --model) MODEL="$2"; shift 2 ;;
        --vision-name) VISION_NAME="$2"; shift 2 ;;
        --inputs) INPUTS="$2"; shift 2 ;;
        --official-backend) OFFICIAL_BACKEND="$2"; shift 2 ;;
        --name) LLM_NAME="$2"; shift 2 ;;
        --llm-binary) LLM_BINARY="$2"; shift 2 ;;
        --pack) PACK="$2"; shift 2 ;;
        --graphs) GRAPHS="$2"; shift 2 ;;
        --prefill-dir) PREFILL_DIR="$2"; shift 2 ;;
        --ids) IDS="$2"; shift 2 ;;
        --lfm3) LFM3=1; shift ;;
        --prefill) PREFILL=1; shift ;;
        --threads) THREADS="$2"; shift 2 ;;
        --spin-us) SPIN_US="$2"; shift 2 ;;
        --max-new) MAX_NEW="$2"; shift 2 ;;
        --ctx) CTX="$2"; shift 2 ;;
        --official-cmd) OFFICIAL_CMD="$2"; shift 2 ;;
        --official-baseline) OFFICIAL_BASELINE="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "run_compare.sh: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$MODE" in
    vision|llm|all) ;;
    *) echo "run_compare.sh: --mode must be vision, llm, or all" >&2; exit 2 ;;
esac

if [ "$MOCK" -eq 0 ] && [ "$DRY_RUN" -eq 0 ]; then
    if [ ! -e "$DEVICE" ]; then
        echo "run_compare.sh: device node $DEVICE not found (pass --mock or --dry-run off-device)" >&2
        exit 1
    fi
    if command -v fuser >/dev/null 2>&1; then
        holders=$(fuser "$DEVICE" 2>/dev/null || true)
        if [ -n "$holders" ]; then
            echo "run_compare.sh: $DEVICE is busy (PIDs:$holders); close other clients first" >&2
            exit 1
        fi
    fi
fi

COMMON_FLAGS=(
    --rounds "$ROUNDS"
    --max-start-temp "$MAX_START_TEMP"
    --max-end-temp "$MAX_END_TEMP"
    --min-clock-mhz "$MIN_CLOCK_MHZ"
    --max-abs-diff-tol "$MAX_ABS_DIFF_TOL"
)
[ "$MOCK" -eq 1 ] && COMMON_FLAGS+=(--mock)
[ "$DRY_RUN" -eq 1 ] && COMMON_FLAGS+=(--dry-run)
[ "$SKIP_THERMAL" -eq 1 ] && COMMON_FLAGS+=(--skip-thermal-gate)
[ -n "$OFFICIAL_VERSION" ] && COMMON_FLAGS+=(--official-version "$OFFICIAL_VERSION")
[ "$NO_REFERENCE" -eq 1 ] && COMMON_FLAGS+=(--no-reference)

if [ "$DRY_RUN" -eq 0 ]; then
    mkdir -p "$OUTPUT_DIR"
fi

if [ "$MODE" = "vision" ] || [ "$MODE" = "all" ]; then
    VISION_ARGS=(
        "${COMMON_FLAGS[@]}"
        --output-dir "$OUTPUT_DIR/vision"
        --official-backend "$OFFICIAL_BACKEND"
        --loops "$LOOPS"
        --seconds "$SECONDS_WIN"
        --frames "$FRAMES"
    )
    [ -n "$MODEL" ] && VISION_ARGS+=(--model "$MODEL")
    [ -n "$VISION_NAME" ] && VISION_ARGS+=(--name "$VISION_NAME")
    [ -n "$INPUTS" ] && VISION_ARGS+=(--inputs "$INPUTS")
    PYTHONDONTWRITEBYTECODE=1 "$PYTHON" "$SCRIPT_DIR/bench_vision.py" "${VISION_ARGS[@]}"
fi

if [ "$MODE" = "llm" ] || [ "$MODE" = "all" ]; then
    LLM_ARGS=(
        "${COMMON_FLAGS[@]}"
        --output-dir "$OUTPUT_DIR/llm"
        --name "$LLM_NAME"
        --binary "$LLM_BINARY"
        --threads "$THREADS"
        --spin-us "$SPIN_US"
        --max-new "$MAX_NEW"
        --ctx "$CTX"
    )
    [ -n "$PACK" ] && LLM_ARGS+=(--pack "$PACK")
    [ -n "$GRAPHS" ] && LLM_ARGS+=(--graphs "$GRAPHS")
    [ -n "$PREFILL_DIR" ] && LLM_ARGS+=(--prefill-dir "$PREFILL_DIR")
    [ -n "$IDS" ] && LLM_ARGS+=(--ids "$IDS")
    [ "$LFM3" -eq 1 ] && LLM_ARGS+=(--lfm3)
    [ "$PREFILL" -eq 1 ] && LLM_ARGS+=(--prefill)
    [ -n "$OFFICIAL_CMD" ] && LLM_ARGS+=(--official-cmd "$OFFICIAL_CMD")
    [ -n "$OFFICIAL_BASELINE" ] && LLM_ARGS+=(--official-baseline "$OFFICIAL_BASELINE")
    PYTHONDONTWRITEBYTECODE=1 "$PYTHON" "$SCRIPT_DIR/bench_llm.py" "${LLM_ARGS[@]}"
fi

if [ "$DRY_RUN" -eq 0 ]; then
    SUMMARY="$OUTPUT_DIR/comparison.md"
    {
        echo "# DX-M1 comparison summary"
        echo ""
        [ -f "$OUTPUT_DIR/vision/vision_report.md" ] && cat "$OUTPUT_DIR/vision/vision_report.md" && echo ""
        [ -f "$OUTPUT_DIR/llm/llm_report.md" ] && cat "$OUTPUT_DIR/llm/llm_report.md"
    } > "$SUMMARY"
    echo "Wrote $SUMMARY"
fi
