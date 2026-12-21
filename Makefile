# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

CARGO ?= cargo
PREFIX ?= $(HOME)/.local
DX_TARGET_DIR ?= $(or $(CARGO_TARGET_DIR),/tmp/dx-build)
DRIVER_OUT ?= /tmp/dxm1-open-build
# Cargo reads runtime/.cargo/config.toml (target-cpu=x86-64-v3) only when it runs inside runtime/.
RUNTIME_TARGET_DIR = $(abspath $(DX_TARGET_DIR))

.PHONY: help init update install build build-driver install-driver build-runtime build-compiler doctor quickstart bench-test test check clean

help:
	@echo "dx-open-suite targets:"
	@echo "  make init             Initialize and check out driver, runtime, and compiler submodules"
	@echo "  make update           Pull latest main commits for all submodules"
	@echo "  make install          Build and install dx_open_* and dxcc into PREFIX/bin ($(PREFIX)/bin)"
	@echo "  make build            Build runtime (dx_open_rt/llm/vlm/...) and compiler (dxcc) in release mode"
	@echo "  make build-driver     Build dx_dma.ko and dxrt_driver.ko (DX_SOURCE optional; auto-fetches v2.7.0)"
	@echo "  make install-driver   Install dxm1-open DKMS driver via sudo (DX_SOURCE optional; auto-fetches v2.7.0)"
	@echo "  make doctor           Check toolchain, installed binaries, driver status, and /dev/dxrt0"
	@echo "  make quickstart       Run hardware-free compiler ONNX-to-DXNN smoke"
	@echo "  make bench-test       Run hardware-free unit tests for bench/ comparison harness"
	@echo "  make build-runtime    Build runtime/runtime/ (dx_open_rt, dx_open_llm, dx_open_vlm, C ABI)"
	@echo "  make build-compiler   Build compiler/ (dxcc CLI)"
	@echo "  make test             Run release unit and integration tests for runtime and compiler"
	@echo "  make check            Run clippy across runtime and compiler workspaces"
	@echo "  make clean            Clean build outputs in runtime and compiler"

init:
	git submodule update --init --recursive

update:
	git submodule update --remote --merge

install:
	bash scripts/install.sh --prefix "$(PREFIX)" --target-dir "$(DX_TARGET_DIR)"

build: build-runtime build-compiler

build-driver:
	@test -f driver/driver/build.sh || { echo "Run 'make init' first so driver/ is checked out."; exit 1; }
	rm -rf "$(DRIVER_OUT)" && mkdir -p "$(DRIVER_OUT)"
	DX_SOURCE="$(DX_SOURCE)" bash driver/driver/build.sh "$(DRIVER_OUT)"

install-driver:
	@test -f driver/install.sh || { echo "Run 'make init' first so driver/ is checked out."; exit 1; }
	sudo env DX_SOURCE="$(DX_SOURCE)" bash driver/install.sh

build-runtime:
	cd runtime && $(CARGO) build --release --manifest-path runtime/Cargo.toml --target-dir "$(RUNTIME_TARGET_DIR)"

build-compiler:
	$(CARGO) build --release --manifest-path compiler/Cargo.toml

doctor:
	@echo "=== Toolchain ==="
	@rustc --version 2>/dev/null || echo "rustc: missing"
	@cargo --version 2>/dev/null || echo "cargo: missing"
	@echo "=== Installed binaries ==="
	@command -v dx_open_rt || ls -l "$(PREFIX)/bin/dx_open_rt" "$(DX_TARGET_DIR)/release/dx_open_rt" 2>/dev/null || echo "dx_open_rt: not built"
	@command -v dx_open_llm || ls -l "$(PREFIX)/bin/dx_open_llm" "$(DX_TARGET_DIR)/release/dx_open_llm" 2>/dev/null || echo "dx_open_llm: not built"
	@command -v dxcc || ls -l "$(PREFIX)/bin/dxcc" compiler/target/release/dxcc 2>/dev/null || echo "dxcc: not built"
	@echo "=== Driver and device ==="
	@if [ -x driver/install.sh ]; then bash driver/install.sh --status; else echo "driver/: run make init"; fi

quickstart:
	DXCC=$$(command -v dxcc || echo "$(PREFIX)/bin/dxcc") bash compiler/scripts/quickstart.sh

bench-test:
	PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s bench/tests -t . -v

test:
	cd runtime && $(CARGO) test --workspace --release --manifest-path runtime/Cargo.toml --target-dir "$(RUNTIME_TARGET_DIR)"
	$(CARGO) test --workspace --release --manifest-path compiler/Cargo.toml

check:
	cd runtime && $(CARGO) clippy --workspace --all-targets --manifest-path runtime/Cargo.toml --target-dir "$(RUNTIME_TARGET_DIR)"
	$(CARGO) clippy --workspace --all-targets --manifest-path compiler/Cargo.toml

clean:
	cd runtime && $(CARGO) clean --manifest-path runtime/Cargo.toml --target-dir "$(RUNTIME_TARGET_DIR)"
	$(CARGO) clean --manifest-path compiler/Cargo.toml
