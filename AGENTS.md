<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# AGENTS.md

Guide for automated agents working across `dx-open-suite`.

## Workspace map

- `driver/`: `dx-open-driver` (`dxm1-open 3.3.1` driver source with DKMS packaging + Thunderbolt/USB4 rules); see `driver/AGENTS.md`.
- `runtime/`: `dx-open-runtime` Rust runtime (`dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vision`, `dx_open_vla`, `dx_open_tts`, `dx_open_ctc`, `dx_open_rnnt`, `dx_open_pack`, `dx_open_prof`); see `runtime/AGENTS.md`.
- `compiler/`: `dx-open-compiler` ONNX/LLM compiler (`dxcc`, `dxcc-sim`); see `compiler/AGENTS.md`.
- `scripts/install.sh`, `Makefile`: one-command bootstrap, `make doctor`, `make quickstart`, `make bench-test`, `make test`, `make check`.
- `bench/`: [README.md](bench/README.md) (`bench_vision.py`, `bench_llm.py`, `run_compare.sh`, `reference/*.csv`, `tests/test_bench.py`) comparing `dx_open_rt`/`dx_open_llm` against stock `DX-RT`.
- Unified docs: [xylo-npu-runtime docs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/README.md) and [xylo-npu-compiler docs](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/README.md); licensing in [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Standard commands

```sh
./scripts/install.sh             # init submodules, build/install dx_open_* & dxcc, run compiler smoke
make install-driver              # DKMS driver install via sudo, from the source in driver/
make doctor                      # non-destructive toolchain, binary, and driver status check
make test && make check          # full release test suite and clippy across runtime and compiler
```

## Operational rules

- Verify changes off-device first (`dxcc validate`, `dxcc check`, `dx_open_pack verify`, `dx_open_pack dry-run`, `dx_open_llm --plan`).
- Check `fuser /dev/dxrt0` before any driver reload or hardware run; never run concurrent clients on `/dev/dxrt0`.
- With Secure Boot on (`mokutil --sb-state`), [enroll the DKMS key](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/device-interface.md#secure-boot) before `make install-driver`. Otherwise the installer unloads the old driver and the new one can't load.
- On fenced-device `EIO`, close all clients and run `sudo dx_open_rt --recover` rather than `rmmod`/`modprobe`.
- When pushing a child repo (`driver/`, `runtime/`, or `compiler/`), update and sign the submodule pointer commit in `dx-open-suite` immediately (`git commit -S`).
