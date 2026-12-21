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
| `driver/` | [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) | `dxm1-open` 3.2.2 DKMS kernel driver, Thunderbolt/USB4 setup | GPL-2.0-only / Apache-2.0 |
| `runtime/` | [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) | Rust runtime and tools (`dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vla`, `dx_open_tts`, `dx_open_pack`, `dx_open_prof`), C and Python bindings | Apache-2.0 |
| `compiler/` | [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler) | `dxcc`, an ONNX and LLM-block compiler to DXNN v9 with a host simulator | Apache-2.0 |

This repository also has a benchmark harness against DEEPX's DX-RT
([`bench/`](bench/README.md)), Hugging Face Kernel Hub packages
([`hub/`](hub/README.md)) and DX-M1 hardware notes ([`docs/`](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/README.md)).

## Requirements

- Release binaries: Linux x86-64 (the runtime needs AVX2 and FMA), Bash,
  curl, tar and `sha256sum` or `shasum`.
- Source builds: Git, GNU Make, Rust 1.100 or newer and a C compiler. The
  runtime and compiler also build on macOS, where compiling, simulating and
  profiling work without a card.
- Running models: a DX-M1 card on a Linux 6.12 or newer host, with the kernel
  headers and `dkms` for the driver.

## Install

Release binaries, without a checkout:

```bash
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/dx-open-suite/main/scripts/install.sh | bash -s -- --prebuilt
export PATH="$HOME/.local/bin:$PATH"
dx_open_prof demo
```

The installer downloads the latest runtime and compiler releases, checks
their SHA-256 sums, installs `dx_open_*` and `dxcc` in `~/.local/bin`, and
compiles a generated test model. `dx_open_prof demo` prints a profile of a
synthetic trace.

From source:

```sh
git clone --recurse-submodules https://github.com/XylolabsInc/dx-open-suite.git
cd dx-open-suite
./scripts/install.sh
export PATH="$HOME/.local/bin:$PATH"
```

This builds the runtime in `/tmp/dx-build` and the compiler in
`compiler/target/`, installs both in `~/.local/bin` and runs the compiler
smoke test. `./scripts/install.sh --help` lists the options, for example
`--prefix`, `--target-dir`, `--with-driver` and `--skip-test`.

## Run on a DX-M1

From the source checkout on the Linux host with the card, install the driver
(it uses `sudo`) and check the card:

```sh
make install-driver
make doctor
dx_open_rt --info
dx_open_rt --caps
```

`make install-driver` fetches DEEPX's v2.7.0 driver source unless
`DX_SOURCE` points at a local copy. Non-root users also need a
[udev rule](https://github.com/XylolabsInc/dx-open-driver#device-permissions).

Then set up a Python environment for the download and tokenizer (on Debian
and Ubuntu, install `python3-venv` first) and run a model from the
[Hugging Face collection](https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5):

```sh
python3 -m venv ~/.venvs/dx
. ~/.venvs/dx/bin/activate
pip install huggingface-hub tokenizers
./runtime/scripts/run-llm.sh --model Xylolabs/Qwen3-0.6B-DEEPX --prompt "The capital of France is" --max-new 32
```

This Hugging Face pack of Qwen3-0.6B decodes 42.26 tokens per second, and a
build with fused `dxcc` graphs reaches 46.43, both with a 128-token prompt and
128 greedy tokens on driver 3.2.2
([DX-M1 results](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md)).
[Getting started](docs/getting-started.md) walks through compiling a model,
running it on the card and checking the output against the simulator.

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

## Quickstart for agents

From a clone made with `--recurse-submodules`, with Rust 1.100 or newer and a
C compiler, build into a fresh prefix and run the compiler smoke test. No card
is needed, and this also works on macOS.

```sh
prefix=$(mktemp -d "${TMPDIR:-/tmp}/dx-open-suite.XXXXXX")
./scripts/install.sh --prefix "$prefix" --target-dir "$prefix/target" --skip-test
PATH="$prefix/bin:$PATH" make quickstart
```

Each command exits 0 on success; stop at the first nonzero exit. A good run
ends with `dxcc quickstart PASS`. `test -c /dev/dxrt0` tells whether a card's
device node exists, and `make doctor` reports what is missing without failing.
[AGENTS.md](AGENTS.md) lists the other targets and rules.

## Benchmark harness

[`bench/`](bench/README.md) runs the same `.dxnn` files through `dx_open_rt`
or `dx_open_llm` and DEEPX's DX-RT on one card, with thermal gating and output
parity checks. This runs its report pipeline on synthetic data:

```sh
bash bench/run_compare.sh --mode all --mock --output-dir /tmp/dx-bench-mock
```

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
- [Benchmark method](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/benchmark-method.md), [results](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/results.md) and hardware notes
- [Licensing](docs/licensing.md)

## License

Suite `Makefile`, scripts, and docs: [Apache-2.0](LICENSE) ([NOTICE](NOTICE), [docs/licensing.md](docs/licensing.md)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. Submodules: `driver/driver/` GPL-2.0-only; `driver/thunderbolt-linux/`, `runtime/`, and `compiler/` Apache-2.0.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
