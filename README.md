<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">dx-open-suite: DEEPX DX-M1 NPU driver, runtime and compiler</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Rust-007ec6" alt="Language Rust">
  <a href="https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/README.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

This repository pins our open software stack for the DEEPX DX-M1 NPU as three
submodules and builds and installs them together:

| Path | Repository | Contents | License |
| --- | --- | --- | --- |
| `driver/` | [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) | `dxm1-open` 3.2.3 DKMS kernel driver, Thunderbolt/USB4 setup | GPL-2.0-only / Apache-2.0 |
| `runtime/` | [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) | Rust runtime and tools (`dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vla`, `dx_open_tts`, `dx_open_ctc`, `dx_open_rnnt`, `dx_open_pack`, `dx_open_prof`), C and Python bindings | Apache-2.0 |
| `compiler/` | [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler) | `dxcc`, an ONNX and LLM-block compiler to DXNN v9 with a host simulator | Apache-2.0 |

This repository also has a benchmark harness against DEEPX's DX-RT
([`bench/`](bench/README.md)), Hugging Face Kernel Hub packages
([`hub/`](hub/README.md)) and DX-M1 hardware notes ([`docs/`](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/README.md)).

## Quickstart for humans

On Linux x86-64 you need curl, tar and a CPU with AVX2 and FMA. This installs the runtime and compiler in `~/.local/bin`, compiles a test model and checks it on a simulated DX-M1:

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/dx-open-suite/main/scripts/install.sh | bash -s -- --prebuilt
export PATH="$HOME/.local/bin:$PATH"
```

Near the end it prints four checks:

```text
sample 0: cos(sim, fp32) 0.999987 rel_rms 5.254e-3
sample 1: cos(sim, fp32) 0.999992 rel_rms 4.216e-3
sample 2: cos(sim, fp32) 0.999986 rel_rms 5.264e-3
sample 3: cos(sim, fp32) 0.999970 rel_rms 7.937e-3
```

The cosine (`cos(sim, fp32)`) is 1 when the compiled model gives the same output as the float one, and `rel_rms` is the relative error.

With a DX-M1 and Linux 6.12 or newer, stop every program that uses the card, then install the driver. It needs `dkms`, a C compiler, make and your kernel's headers:

```sh
git clone --branch v0.2.2 --recurse-submodules https://github.com/XylolabsInc/dx-open-suite.git
cd dx-open-suite
make install-driver   # asks for sudo
make doctor           # lists what is still missing
```

[Getting started](docs/getting-started.md) goes on from there to a compiled model and an LLM on the card. To build the runtime and compiler from source, also on macOS, install Rust 1.100 or newer and a C compiler and run `./scripts/install.sh` in a clone made as above.

## Quickstart for agents

Start Claude Code, Codex or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/dx-open-suite for me.
Read README.md, AGENTS.md and docs/agent-quickstart.md there first, then follow
docs/agent-quickstart.md. Show me the real output of the smoke test. It should end with:
dxcc quickstart PASS
Ask me before you use sudo, install a driver or open a card.
```

[docs/agent-quickstart.md](docs/agent-quickstart.md) has the host checks, install steps with fixed versions and fixes for common errors.

## Make targets

| Target | What it does |
| --- | --- |
| `make doctor` | Report the toolchain, installed binaries, DKMS entry, modules and `/dev/dxrt*` (never fails) |
| `make quickstart` | Compile a generated ONNX model and compare the simulator with FP32 (no card) |
| `make install-driver` / `make build-driver` | Install the driver with DKMS, or only build the modules into `DRIVER_OUT` |
| `make build` / `make install` | Build the runtime and compiler, or build and install them through `scripts/install.sh` |
| `make test` / `make check` | Runtime and compiler tests, or clippy |
| `make bench-test` | Unit tests for the benchmark harness (no card) |
| `make init` / `make update` | Check out the pinned submodules, or move them to their latest `main` |

## Benchmark harness

[`bench/`](bench/README.md) runs the same `.dxnn` files through `dx_open_rt`
or `dx_open_llm` and DEEPX's DX-RT on one card, with thermal gating and output
parity checks. This runs its report pipeline on synthetic data:

```sh
bash bench/run_compare.sh --mode all --mock --output-dir /tmp/dx-bench-mock
```

On a DX-M1, `Xylolabs/Qwen3-0.6B-DEEPX` from the Hugging Face collection
decodes 42.26 tokens per second, and a build with fused `dxcc` graphs reaches
46.43, both with a 128-token prompt and 128 greedy tokens on driver 3.2.2
([DX-M1 results](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md)).

## Compared with DEEPX's stack

Same DX-M1 (firmware 2.7.6, PCIe 3.0 x4, AMD Ryzen 5 9600X host), DEEPX's
DX-COM 2.5.1 and DX-RT 3.5 on one side and this suite on the other. The
"same DXNN" rows load identical files on both stacks and match bit for bit,
so only the driver and runtime differ; there DX-RT ran on DEEPX's 2.7.0
driver, and the vision rows used its Python binding.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/stock-vs-ours-dx-m1-dark.png">
  <img src="assets/stock-vs-ours-dx-m1-light.png" alt="DX-M1 throughput, DEEPX stack vs this suite, vision, openpilot and LLM decode" width="100%">
</picture>

| Model | Metric | What differs | DEEPX stack | This suite | Ratio |
| --- | --- | --- | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | decode, tokens/s | driver + runtime, same DXNN | 35.94 | 63.69 | 1.77x |
| Qwen3-0.6B | decode, tokens/s | driver + runtime, same DXNN | 23.51 | 36.36 | 1.55x |
| LFM3-1.7B | decode, tokens/s | driver + runtime, same DXNN | 12.45 | 17.75 | 1.43x |
| openpilot Super Leicht 2 | 1 stream, FPS | driver + runtime, same DXNN | 79.55 | 98.46 | 1.24x |
| openpilot Springbock | 1 stream, FPS | driver + runtime, same DXNN | 79.48 | 95.64 | 1.20x |
| openpilot Springbock | 3 cores, FPS | runtime, same DXNN | 243.00 to 243.19 | 242.18 to 242.38 | 1.00x |
| openpilot v0.11.2 | 3 cores, FPS | runtime, same DXNN | 335.35 to 336.47 | 336.76 to 336.92 | 1.00x |
| MobileNetV2 | 3 cores, FPS | `dxcc cnn` + runtime | 3,479.4 to 3,488.5 | 4,001.4 to 4,002.1 | 1.15x |
| ResNet-50 | 3 cores, FPS | `dxcc cnn` + runtime | 1,048.3 to 1,077.0 | 1,159.9 to 1,163.4 | 1.08x to 1.11x |
| Qwen3-0.6B | decode, tokens/s | `dxcc` fused graphs, same runtime | 35.8 | 39.4 | 1.10x |

On detectors, our own DX-COM builds on the open runtime run from 0.88x
(YOLOv5n) to 1.10x (YOLOv8n) of DEEPX's Q-Lite files on DX-RT. Every row, with
accuracy and conditions:
[npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/stock-vs-ours.md#deepx-dx-m1)
and [docs/results.md](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/results.md).

## Kernel Hub packages

[`hub/`](hub/README.md) holds PyTorch wrappers for DX-M1 programs and host SIMD kernels, published to the Hugging Face Kernel Hub:

| Package | Kernel Hub | Role |
| --- | --- | --- |
| [`hub/dx-packed-linear/`](hub/dx-packed-linear/CARD.md) | [Xylolabs/packed-linear-DEEPX](https://huggingface.co/kernels/Xylolabs/packed-linear-DEEPX) | Packed 8/6/4/2-bit linear projection (`dxcc compile` + `dxcc pack`, built-in ONNX `Gemm` emitter, `dxcc sim`) |
| [`hub/dx-fused-ffn/`](hub/dx-fused-ffn/CARD.md) | [Xylolabs/fused-ffn-DEEPX](https://huggingface.co/kernels/Xylolabs/fused-ffn-DEEPX) | Fused two-plane SwiGLU FFN (`dxcc ffn2`, `--device-split` and `--prefill-seq`, 8/6/4/2-bit) |
| [`hub/dx-shortconv/`](hub/dx-shortconv/CARD.md) | [Xylolabs/shortconv-DEEPX](https://huggingface.co/kernels/Xylolabs/shortconv-DEEPX) | Fused LFM3 ShortConv operator (`dxcc sconv`, 8/6/4/2-bit) |
| [`hub/dx-cnn-fused/`](hub/dx-cnn-fused/CARD.md) | [Xylolabs/cnn-fused-DEEPX](https://huggingface.co/kernels/Xylolabs/cnn-fused-DEEPX) | SRAM-resident INT8 CNN compiler and runner (`dxcc cnn`, `--rgb`, `--resident`, `--emulate`) |
| [`hub/dx-host-simd/`](hub/dx-host-simd/CARD.md) | [Xylolabs/host-simd-DEEPX](https://huggingface.co/kernels/Xylolabs/host-simd-DEEPX) | Native CPU math, fixed-grid input quantization, and packed weight rows |

## Documentation

- [Getting started](docs/getting-started.md): driver, a compiled model on the card, an LLM run
- [DX-M1 wiki](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/wiki/README.md): the chip in short articles
- [Weight-width study](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/weight-width-study.md) and IP references
- [Documentation index](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/README.md)
- [Benchmark method](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/benchmark-method.md) and [results](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/results.md)
- [Licensing](docs/licensing.md)

## License

Suite `Makefile`, scripts, and docs: [Apache-2.0](LICENSE) ([NOTICE](NOTICE), [docs/licensing.md](docs/licensing.md)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. Submodules: `driver/driver/` GPL-2.0-only; `driver/thunderbolt-linux/`, `runtime/`, and `compiler/` Apache-2.0.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
