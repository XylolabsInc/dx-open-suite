<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">dx-open-suite</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Rust-007ec6" alt="Language Rust">
  <a href="https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/README.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

The suite pins the Linux driver, Rust runtime (`dx_open_*`), and DXNN compiler (`dxcc`) for DEEPX DX-M1. Install prebuilt Linux `x86_64` binaries (`dx_open_*` + `dxcc`) in one command (no Rust toolchain or clone needed):

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/dx-open-suite/main/scripts/install.sh | bash -s -- --prebuilt
```

Or clone and build the full stack from source:

```sh
git clone --recurse-submodules https://github.com/XylolabsInc/dx-open-suite.git && cd dx-open-suite
./scripts/install.sh                          # add --with-driver on Linux hosts with a DX-M1 card
./runtime/scripts/run-llm.sh --model Xylolabs/LFM3-1.7B-DEEPX --prompt "Hello" --max-new 64
```

With the open stack, INT8 [Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX) decoded [46.43 tokens/s](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md) on DX-M1 (42.26 tokens/s on the 243-graph Hugging Face pack; greedy 128-in / 128-out on driver 3.2.2).

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5) · [Xylolabs](https://xylolabs.com)

## Submodules

| Path | Repository | Role | License |
| --- | --- | --- | --- |
| `driver/` | [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) | `dxm1-open 3.2.2` DKMS patchset (`dx_dma`, `dxrt_driver`), PCIe and Thunderbolt/USB4, ABI 3/4 ioctls (C) | GPL-2.0-only / Apache-2.0 |
| `runtime/` | [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) | Rust runtime over `/dev/dxrt0` (`dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vla`, `dx_open_tts`, `dx_open_pack`, `dx_open_prof`, C/Python bindings) | Apache-2.0 |
| `compiler/` | [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler) | ONNX and LLM block compiler (`dxcc`) to DXNN v9 (GPTQ/MSE/MinMax, fused FFN/ShortConv, 6/4/2-bit packing; Rust) | Apache-2.0 |

## Install, start, and run

Prebuilt Linux `x86_64` installs (`--prebuilt`) need no Rust toolchain. Source builds require Rust 1.100+ (`runtime/`), Rust 1.98+ (`compiler/`), and for driver install: Linux kernel headers, `dkms`, and `git` (upstream [dx_rt_npu_linux_driver v2.7.0](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/tree/v2.7.0) is fetched automatically unless `DX_SOURCE` is set).

```sh
# 1. Install dx_open_* and dxcc into ~/.local/bin (add --prebuilt to skip compiling Rust)
./scripts/install.sh
export PATH="$HOME/.local/bin:$PATH"

# 2. Optional: install dxm1-open DKMS driver on DX-M1 hosts (set DX_SOURCE=/path for offline hosts)
make install-driver

# 3. Verify toolchain, driver status, and hardware-free compiler smoke
make doctor
make quickstart

# 4. Inspect card, compile ONNX, or run a published LLM
dx_open_rt --info && dx_open_rt --caps
dxcc compile model.onnx --calib calib.npy -o model.dxnn --weights gptq
./runtime/scripts/run-llm.sh --model Xylolabs/LFM3-1.7B-DEEPX --prompt "Hello" --max-new 64
```

## Quickstart for Agents

Non-interactive full-stack setup and verification sequence (see [AGENTS.md](AGENTS.md)):

```sh
# Bootstrap, install, and verify without hardware
git submodule update --init --recursive
./scripts/install.sh
make doctor
make test
make check

# Live device checks (only when fuser /dev/dxrt0 is empty)
dx_open_rt --info
dx_open_rt --caps
dx_open_rt --dma-test
```

- Check `make doctor` and `fuser /dev/dxrt0` before any driver install or live run; only one process may hold `/dev/dxrt0` at a time.
- Verify new `.dxnn` outputs off-device (`dxcc validate`, `dxcc check`, `dx_open_pack dry-run`) and verify LPDDR5 budget (`<= 3.92 GiB`) with `dx_open_llm --plan` before touching hardware.
- On device-wide `EIO`, close all clients and run `sudo dx_open_rt --recover` instead of reloading `dxrt_driver`.
- After pushing commits to `driver/`, `runtime/`, or `compiler/`, fast-forward and sign the matching submodule pointer here (`git commit -S`).

## Comparison benchmark harness

Reproducible same-card comparisons (`dx_open_rt` and `dx_open_llm` against stock `DX-RT` on the same `.dxnn` files, with thermal gating, `max_abs_diff` output parity, and recorded reference rows) live under [`bench/`](bench/README.md):

```sh
# Hardware-free mock and unit checks
bash bench/run_compare.sh --mode all --mock --output-dir /tmp/dx-bench-mock
make bench-test
```

## Kernel Hub packages

PyTorch wrappers for DX-M1 programs and host SIMD kernels live under [`hub/`](hub/README.md) and publish to the Hugging Face Kernel Hub:

| Package | Kernel Hub | Role |
| --- | --- | --- |
| [`hub/dx-packed-linear/`](hub/dx-packed-linear/CARD.md) | [Xylolabs/packed-linear-DEEPX](https://huggingface.co/kernels/Xylolabs/packed-linear-DEEPX) | Packed 8/6/4/2-bit linear projection (`dxcc compile` + `dxcc pack`, built-in ONNX `Gemm` emitter, `dxcc sim`) |
| [`hub/dx-fused-ffn/`](hub/dx-fused-ffn/CARD.md) | [Xylolabs/fused-ffn-DEEPX](https://huggingface.co/kernels/Xylolabs/fused-ffn-DEEPX) | Fused two-plane SwiGLU FFN (`dxcc ffn2`, `--device-split` and `--prefill-seq`, 8/6/4/2-bit) |
| [`hub/dx-shortconv/`](hub/dx-shortconv/CARD.md) | [Xylolabs/shortconv-DEEPX](https://huggingface.co/kernels/Xylolabs/shortconv-DEEPX) | Fused LFM3 ShortConv operator (`dxcc sconv`, 8/6/4/2-bit) |
| [`hub/dx-cnn-fused/`](hub/dx-cnn-fused/CARD.md) | [Xylolabs/cnn-fused-DEEPX](https://huggingface.co/kernels/Xylolabs/cnn-fused-DEEPX) | SRAM-resident INT8 CNN compiler and runner (`dxcc cnn`, `--rgb`, `--resident`, `--emulate`) |
| [`hub/dx-host-simd/`](hub/dx-host-simd/CARD.md) | [Xylolabs/host-simd-DEEPX](https://huggingface.co/kernels/Xylolabs/host-simd-DEEPX) | Native CPU math, fixed-grid input quantization, and packed weight rows |

## License

Suite `Makefile`, scripts, and docs: [Apache-2.0](LICENSE) ([NOTICE](NOTICE), [docs/licensing.md](docs/licensing.md)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. Submodules: `driver/driver/` GPL-2.0-only; `driver/thunderbolt-linux/`, `runtime/`, and `compiler/` Apache-2.0.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
