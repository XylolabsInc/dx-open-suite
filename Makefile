# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

CARGO ?= cargo
DRIVER_OUT ?= /tmp/dxm1-open-build

.PHONY: help init update build build-driver install-driver build-runtime build-compiler test check clean

help:
	@echo "dx-open-suite targets:"
	@echo "  make init             Initialize and check out driver, runtime, and compiler submodules"
	@echo "  make update           Pull latest main commits for all submodules"
	@echo "  make build            Build runtime (dx_open_rt/llm/vlm) and compiler (dxcc) in release mode"
	@echo "  make build-driver     Build dx_dma.ko and dxrt_driver.ko (requires DX_SOURCE=/path/to/dx_rt_npu_linux_driver)"
	@echo "  make install-driver   Install dxm1-open DKMS driver (requires DX_SOURCE and sudo)"
	@echo "  make build-runtime    Build runtime/runtime/ (dx_open_rt, dx_open_llm, dx_open_vlm, C ABI)"
	@echo "  make build-compiler   Build compiler/ (dxcc CLI)"
	@echo "  make test             Run release unit and integration tests for runtime and compiler"
	@echo "  make check            Run clippy across runtime and compiler workspaces"
	@echo "  make clean            Clean build outputs in runtime and compiler"

init:
	git submodule update --init --recursive

update:
	git submodule update --remote --merge

build: build-runtime build-compiler

build-driver:
	@test -n "$(DX_SOURCE)" || { echo "Set DX_SOURCE=/path/to/dx_rt_npu_linux_driver (v2.7.0) first."; exit 1; }
	rm -rf "$(DRIVER_OUT)" && mkdir -p "$(DRIVER_OUT)"
	DX_SOURCE="$(DX_SOURCE)" bash driver/driver/build.sh "$(DRIVER_OUT)"

install-driver:
	@test -n "$(DX_SOURCE)" || { echo "Set DX_SOURCE=/path/to/dx_rt_npu_linux_driver (v2.7.0) first."; exit 1; }
	sudo env DX_SOURCE="$(DX_SOURCE)" bash driver/driver/install.sh

build-runtime:
	$(CARGO) build --release --manifest-path runtime/runtime/Cargo.toml

build-compiler:
	$(CARGO) build --release --manifest-path compiler/Cargo.toml

test:
	$(CARGO) test --workspace --release --manifest-path runtime/runtime/Cargo.toml
	$(CARGO) test --workspace --release --manifest-path compiler/Cargo.toml

check:
	$(CARGO) clippy --workspace --all-targets --manifest-path runtime/runtime/Cargo.toml
	$(CARGO) clippy --workspace --all-targets --manifest-path compiler/Cargo.toml

clean:
	$(CARGO) clean --manifest-path runtime/runtime/Cargo.toml
	$(CARGO) clean --manifest-path compiler/Cargo.toml
