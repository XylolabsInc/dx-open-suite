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

Compile ONNX models to DXNN with `dxcc` and run them on a DEEPX DX-M1 with
`dx_open_rt`. On Linux x86_64, the installer verifies the runtime and compiler
release archives, installs their binaries in `~/.local/bin`, and tests the
compiler on a generated model. Use Bash with `curl`, `tar`, `gzip`, `install` and
either `sha256sum` or `shasum`.

```bash
(set -o pipefail && curl -fsSL https://raw.githubusercontent.com/XylolabsInc/dx-open-suite/main/scripts/install.sh | bash -s -- --prebuilt) &&
export PATH="$HOME/.local/bin:$PATH" &&
dx_open_prof demo
```

The demo prints a profile of a synthetic trace. For a source build with
pinned versions, see [Quickstart for agents](#quickstart-for-agents).
The [DX-M1 results](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md)
show 46.43 tokens per second for INT8 [Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX)
(42.26 tokens per second on the 243-graph Hugging Face pack) with a 128-token
prompt and 128 greedy output tokens on driver 3.2.2.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5) · [Xylolabs](https://xylolabs.com)

## Submodules

| Path | Repository | Role | License |
| --- | --- | --- | --- |
| `driver/` | [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) | `dxm1-open 3.2.2` DKMS patchset (`dx_dma`, `dxrt_driver`), PCIe and Thunderbolt/USB4, ABI 3/4 ioctls (C) | GPL-2.0-only / Apache-2.0 |
| `runtime/` | [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) | Rust runtime over `/dev/dxrt0` (`dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vla`, `dx_open_tts`, `dx_open_pack`, `dx_open_prof`, C/Python bindings) | Apache-2.0 |
| `compiler/` | [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler) | ONNX and LLM block compiler (`dxcc`) to DXNN v9 (GPTQ/MSE/MinMax, fused FFN/ShortConv, 6/4/2-bit packing; Rust) | Apache-2.0 |

## Quickstart for agents

Use Git, Bash, GNU Make, a C toolchain and Rust 1.100+ with Cargo.
Run in a directory where Git can create a fresh checkout.

```sh
git clone --recurse-submodules https://github.com/XylolabsInc/dx-open-suite.git && cd dx-open-suite &&
./scripts/install.sh --prefix "$HOME/.local" --skip-test &&
PATH="$HOME/.local/bin:$PATH" make quickstart
```

The installer runs `dx_open_rt --help` and `dx_open_pack --help`. The final
command generates an ONNX model, compiles it to DXNN, validates it and compares
simulated output with FP32. Expect `dxcc quickstart PASS` and exit 0.
Stop on any nonzero exit. No driver, card or model download is required.

`test -c /dev/dxrt0` reports whether the first device node exists (0 present,
1 absent). The smoke test always runs on the host. `make doctor` reports
missing tools without failing. See [AGENTS.md](AGENTS.md) for other targets.

## Run on a DX-M1

From the source checkout on Linux, follow the
[driver setup](https://github.com/XylolabsInc/dx-open-driver#install-and-start)
for matching headers and DKMS. Once all clients have stopped, run
`make install-driver`. The LFM3 example needs access to an idle `/dev/dxrt0`,
the `hf` CLI and Python 3 with `tokenizers`.

```sh
export PATH="$HOME/.local/bin:$PATH" &&
dx_open_rt --info && dx_open_rt --caps &&
./runtime/scripts/run-llm.sh --model Xylolabs/LFM3-1.7B-DEEPX --prompt "Hello" --max-new 64
```

See [getting started](docs/getting-started.md) for a generated ONNX input and
the [recovery guide](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/recovery-and-reset.md)
for `EIO` after a device timeout.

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
