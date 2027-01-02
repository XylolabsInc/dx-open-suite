#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# One-command bootstrap for dx-open-suite: install dx_open_* & dxcc (from prebuilt Linux x86_64
# GitHub Releases or from source), optionally install the dxm1-open DKMS driver, and run smokes.
set -euo pipefail

SCRIPT_SOURCE="${BASH_SOURCE[0]:-}"
if [[ -n "$SCRIPT_SOURCE" && -f "$SCRIPT_SOURCE" ]]; then
    HERE=$(cd -- "$(dirname -- "$SCRIPT_SOURCE")/.." && pwd)
else
    HERE=""
fi

PREFIX="${PREFIX:-$HOME/.local}"
BIN_DIR="$PREFIX/bin"
TARGET_DIR="${DX_TARGET_DIR:-${CARGO_TARGET_DIR:-}}"
PREBUILT=0
WITH_DRIVER=0
WITH_TB=0
WITH_PYTHON=0
SKIP_TEST=0

usage() {
    cat <<EOF
Usage: install.sh [--prebuilt] [--prefix DIR] [--target-dir DIR] [--with-driver] [--thunderbolt] [--with-python] [--skip-test]

Options:
  --prebuilt        Download prebuilt Linux x86_64 release tarballs (no Rust toolchain or git clone needed)
  --prefix DIR      Install prefix for dx_open_* and dxcc (default: \$HOME/.local)
  --target-dir DIR  Cargo target directory for runtime source build (default: a new directory under \$TMPDIR or /tmp, removed on exit)
  --with-driver     Also install dxm1-open DKMS driver via sudo (with Secure Boot on, enroll the DKMS key first:
                    https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/device-interface.md#secure-boot)
  --thunderbolt     With --with-driver, also install Thunderbolt/USB4 udev rules
  --with-python     Also build and install the dx_open Python wheel (source build, requires maturin)
  --skip-test       Skip post-install compiler quickstart smoke
  -h, --help        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prebuilt) PREBUILT=1; shift ;;
        --prefix)
            PREFIX="${2:?Missing prefix directory}"
            BIN_DIR="$PREFIX/bin"
            shift 2
            ;;
        --target-dir) TARGET_DIR="${2:?Missing target dir}"; shift 2 ;;
        --with-driver) WITH_DRIVER=1; shift ;;
        --thunderbolt) WITH_TB=1; shift ;;
        --with-python) WITH_PYTHON=1; shift ;;
        --skip-test) SKIP_TEST=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

verify_sha256() {
    local sums="$1"
    local file="$2"
    local line
    line=$(grep -E "^[0-9a-fA-F]{64}[[:space:]]+\*?${file}\$" "$sums" || true)
    [[ -n "$line" ]] || { echo "Missing checksum entry for $file in $sums" >&2; exit 1; }
    if command -v sha256sum >/dev/null 2>&1; then
        printf '%s\n' "$line" | sha256sum -c - >/dev/null
    elif command -v shasum >/dev/null 2>&1; then
        printf '%s\n' "$line" | shasum -a 256 -c - >/dev/null
    else
        echo "Missing sha256sum (or shasum) to verify release archive." >&2
        exit 1
    fi
}

TMP_DIRS=()
cleanup() {
    local d
    for d in "${TMP_DIRS[@]:-}"; do
        if [[ -n "$d" && -d "$d" ]]; then
            rm -rf "$d"
        fi
    done
}
trap cleanup EXIT

install_prebuilt_bins() {
    local repo="$1"
    shift
    local archive="dx-open-${repo#xylo-npu-}-linux-x86_64.tar.gz"
    local base_url="https://github.com/XylolabsInc/$repo/releases/latest/download"
    local tmp
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/dx-suite-install.XXXXXX")
    TMP_DIRS+=("$tmp")
    echo "Downloading $base_url/$archive..."
    curl -fsSL "$base_url/$archive" -o "$tmp/$archive"
    curl -fsSL "$base_url/SHA256SUMS.txt" -o "$tmp/SHA256SUMS.txt"
    (cd "$tmp" && verify_sha256 SHA256SUMS.txt "$archive")
    tar -xzf "$tmp/$archive" -C "$tmp"
    mkdir -p "$BIN_DIR"
    for b in "$@"; do
        install -m 0755 "$tmp/$b" "$BIN_DIR/$b"
    done
    echo "Installed prebuilt from $repo under $BIN_DIR: $*"
}

if [[ $PREBUILT -eq 1 ]]; then
    if [[ $WITH_PYTHON -eq 1 ]]; then
        echo "--with-python requires a source build from a git checkout (omit --prebuilt)." >&2
        exit 2
    fi
    if [[ "$(uname -s)-$(uname -m)" != "Linux-x86_64" ]]; then
        echo "Prebuilt tarballs ship for Linux x86_64 only. Build from source on $(uname -s)-$(uname -m)." >&2
        exit 1
    fi
    for cmd in curl tar; do
        command -v "$cmd" >/dev/null 2>&1 || { echo "Missing $cmd." >&2; exit 1; }
    done
    install_prebuilt_bins xylo-npu-runtime dx_open_rt dx_open_llm dx_open_vlm dx_open_vision dx_open_vla dx_open_tts dx_open_ctc dx_open_rnnt dx_open_pack dx_open_prof
    install_prebuilt_bins xylo-npu-compiler dxcc

    if [[ $WITH_DRIVER -eq 1 ]]; then
        if [[ -n "$HERE" && -f "$HERE/driver/install.sh" ]]; then
            DRV_FLAGS=()
            if [[ $WITH_TB -eq 1 ]]; then DRV_FLAGS+=(--thunderbolt); fi
            sudo bash "$HERE/driver/install.sh" "${DRV_FLAGS[@]}"
        else
            echo "--with-driver requires a local checkout. Clone https://github.com/XylolabsInc/dx-open-driver and run sudo ./install.sh." >&2
            exit 1
        fi
    fi

    if [[ $SKIP_TEST -eq 0 ]]; then
        "$BIN_DIR/dx_open_rt" --help >/dev/null
        WORK=$(mktemp -d "${TMPDIR:-/tmp}/dxcc-smoke.XXXXXX")
        TMP_DIRS+=("$WORK")
        "$BIN_DIR/dxcc" testgen --k 64 --n 64 --bias --flat --frames 4 -o "$WORK/gen"
        "$BIN_DIR/dxcc" compile "$WORK/gen/model.onnx" --calib "$WORK/gen/calib.npy" -o "$WORK/model.dxnn" --weights mse
        "$BIN_DIR/dxcc" validate "$WORK/model.dxnn"
        "$BIN_DIR/dxcc" check "$WORK/gen/model.onnx" "$WORK/model.dxnn" --input "$WORK/gen/inputs.npy"
    fi
else
    if [[ -z "$HERE" || ! -f "$HERE/Makefile" ]]; then
        echo "No local checkout detected. Pass --prebuilt for a zero-toolchain Linux x86_64 install, or clone https://github.com/XylolabsInc/dx-open-suite first." >&2
        exit 1
    fi
    if [[ ! -f "$HERE/runtime/runtime/Cargo.toml" || ! -f "$HERE/compiler/Cargo.toml" ]]; then
        echo "Initializing submodules..."
        git -C "$HERE" submodule update --init --recursive
    fi

    if [[ -z $TARGET_DIR ]]; then
        TARGET_DIR=$(mktemp -d "${TMPDIR:-/tmp}/dx-suite-build.XXXXXX")
        TMP_DIRS+=("$TARGET_DIR")
    fi
    RT_FLAGS=(--prefix "$PREFIX" --target-dir "$TARGET_DIR")
    if [[ $WITH_PYTHON -eq 1 ]]; then RT_FLAGS+=(--with-python); fi

    bash "$HERE/runtime/scripts/install.sh" "${RT_FLAGS[@]}"
    bash "$HERE/compiler/scripts/install.sh" --prefix "$PREFIX"

    if [[ $WITH_DRIVER -eq 1 ]]; then
        DRV_FLAGS=()
        if [[ $WITH_TB -eq 1 ]]; then DRV_FLAGS+=(--thunderbolt); fi
        sudo bash "$HERE/driver/install.sh" "${DRV_FLAGS[@]}"
    fi

    if [[ $SKIP_TEST -eq 0 ]]; then
        DXCC="$BIN_DIR/dxcc" bash "$HERE/compiler/scripts/quickstart.sh"
    fi
fi

echo ""
echo "dx-open-suite installed under $BIN_DIR (dx_open_*, dxcc)."
case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "Add to PATH: export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac
echo "Next steps:"
echo "  dx_open_rt --info && dx_open_rt --caps"
echo "  ./runtime/scripts/run-llm.sh --model Xylolabs/LFM3-1.7B-DEEPX --prompt \"Hello\" --max-new 64"
