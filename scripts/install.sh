#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# One-command bootstrap for dx-open-suite: init submodules, build/install dx_open_* & dxcc,
# optionally install the dxm1-open DKMS driver, and run the hardware-free compiler smoke.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "$0")/.." && pwd)
PREFIX="${PREFIX:-$HOME/.local}"
TARGET_DIR="${DX_TARGET_DIR:-/tmp/dx-build}"
WITH_DRIVER=0
WITH_TB=0
WITH_PYTHON=0
SKIP_TEST=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [--prefix DIR] [--target-dir DIR] [--with-driver] [--thunderbolt] [--with-python] [--skip-test]

Options:
  --prefix DIR      Install prefix for dx_open_* and dxcc (default: \$HOME/.local)
  --target-dir DIR  Cargo target directory for runtime build (default: /tmp/dx-build)
  --with-driver     Also install dxm1-open DKMS driver via sudo (auto-fetches v2.7.0 if DX_SOURCE unset)
  --thunderbolt     With --with-driver, also install Thunderbolt/USB4 udev rules
  --with-python     Also build and install the dx_open Python wheel (requires maturin)
  --skip-test       Skip post-install compiler quickstart smoke
  -h, --help        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix) PREFIX="${2:?Missing prefix directory}"; shift 2 ;;
        --target-dir) TARGET_DIR="${2:?Missing target dir}"; shift 2 ;;
        --with-driver) WITH_DRIVER=1; shift ;;
        --thunderbolt) WITH_TB=1; shift ;;
        --with-python) WITH_PYTHON=1; shift ;;
        --skip-test) SKIP_TEST=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ ! -f "$HERE/runtime/runtime/Cargo.toml" || ! -f "$HERE/compiler/Cargo.toml" ]]; then
    echo "Initializing submodules..."
    git -C "$HERE" submodule update --init --recursive
fi

RT_FLAGS=(--prefix "$PREFIX" --target-dir "$TARGET_DIR")
if [[ $WITH_PYTHON -eq 1 ]]; then RT_FLAGS+=(--with-python); fi

bash "$HERE/runtime/scripts/install.sh" "${RT_FLAGS[@]}"
bash "$HERE/compiler/scripts/install.sh" --prefix "$PREFIX"

if [[ $WITH_DRIVER -eq 1 ]]; then
    DRV_FLAGS=()
    if [[ $WITH_TB -eq 1 ]]; then DRV_FLAGS+=(--thunderbolt); fi
    sudo env DX_SOURCE="${DX_SOURCE:-}" bash "$HERE/driver/install.sh" "${DRV_FLAGS[@]}"
fi

if [[ $SKIP_TEST -eq 0 ]]; then
    DXCC="$PREFIX/bin/dxcc" bash "$HERE/compiler/scripts/quickstart.sh"
fi

echo ""
echo "dx-open-suite installed under $PREFIX/bin (dx_open_*, dxcc)."
echo "Next steps:"
echo "  dx_open_rt --info && dx_open_rt --caps"
echo "  ./runtime/scripts/run-llm.sh --model Xylolabs/LFM3-1.7B-DEEPX --prompt \"Hello\" --max-new 64"
