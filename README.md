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

## How to start with agents

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/dx-open-suite for me.
1. Read its README.md and AGENTS.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow "Quickstart (for agents)" in the README with the release it names: clone it with its submodules.
4. Run the smoke test. It should end with:
   dxcc quickstart PASS
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you use sudo, install or load a driver, or open a card.
```

Then ask for what you need, for example:

- "Run make doctor and explain what is missing before I can use my card."
- "Run Qwen3-0.6B on my DX-M1 and report tokens/s."

Building and the smoke test need no card and no root. `make install-driver` needs both, and the agent asks first. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](AGENTS.md) has the rules for working on the code.

## Quickstart (for agents)

Prerequisites. Lines marked "needs the device" matter only on the host with
the card:

```sh
uname -sm                  # Linux x86_64; Darwin builds the runtime and compiler from source for host-only work
grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo && echo avx2-fma-ok   # avx2-fma-ok (Linux x86_64 runtime)
rustc --version            # rustc 1.100.0 or newer (rust-version in runtime/runtime/Cargo.toml)
cc --version | head -n 1   # any C compiler
make --version | head -n 1 # GNU Make
df -Pk . | awk 'NR==2 {print ($4 >= 4194304) ? "disk-ok" : "need 4 GiB"}'   # disk-ok
lspci -nn -d 1ff4:         # needs the device: one line per DX-M1
uname -r                   # needs the device: 6.12 or newer, with headers and dkms installed
```

Install the `v0.2.2` release. The clone pins each submodule's commit, and
`cargo fetch --locked` stops if a `Cargo.lock` no longer matches its manifest,
so `install.sh` builds the locked versions. On a host where other jobs share
`~/.cargo`, the `CARGO_HOME` line gives this job its own Cargo cache:

```sh
git clone --branch v0.2.2 --recurse-submodules https://github.com/XylolabsInc/dx-open-suite.git
cd dx-open-suite
git submodule status       # compiler, driver, runtime; no line starts with - or +
export CARGO_HOME="$(mktemp -d)"   # shared hosts only
cargo fetch --locked --manifest-path runtime/runtime/Cargo.toml
cargo fetch --locked --manifest-path compiler/Cargo.toml
prefix="$HOME/.local"      # any writable directory
./scripts/install.sh --prefix "$prefix" --target-dir "$PWD/target" --skip-test
export PATH="$prefix/bin:$PATH"
dxcc --version             # dxcc 0.2.1 and the commit
```

Smoke test, no card. It compiles a generated ONNX model and compares the
simulator with FP32:

```sh
make quickstart            # exits 0; last line: dxcc quickstart PASS
```

Needs the device. Stop every program that uses the card first. Non-root users
also need the [udev rule](https://github.com/XylolabsInc/dx-open-driver#device-permissions):

```sh
make install-driver        # sudo; fetches DEEPX's v2.7.0 driver source unless DX_SOURCE points at a copy
make doctor                # toolchain, binaries, DKMS entry, modules and /dev/dxrt*; never fails
dx_open_rt --info          # firmware version (2.7.6 is the tested one) and device memory
dx_open_rt --caps          # execution ABI limits
python3 -m venv ~/.venvs/dx
. ~/.venvs/dx/bin/activate
pip install huggingface-hub "tokenizers<1"
./runtime/scripts/run-llm.sh --model Xylolabs/Qwen3-0.6B-DEEPX --prompt "The capital of France is" --max-new 32
```

Common failures:

- `requires rustc 1.100` → `rustup update stable`.
- `needs to be updated but --locked was passed` → a submodule is off its pinned commit or a manifest was edited; `git submodule update --init --recursive` restores the pins.
- `the dx-open-runtime tools need AVX2 and FMA` → a `RUSTFLAGS` variable replaced the runtime's own setting, or `cargo` ran outside `runtime/`. Unset it, or set `RUSTFLAGS="-C target-cpu=x86-64-v3"`.
- `dxcc not found. Run ./scripts/install.sh first.` → `export PATH="$prefix/bin:$PATH"`.
- `dx_open_rt: /dev/dxrt0: No such file or directory` → the driver is not loaded; run `make install-driver`, then `make doctor`.
- `dx_open_rt: /dev/dxrt0: Permission denied` → add the udev rule linked above, then log in again.
- `dx_open_rt: lock /dev/dxrt0: Resource temporarily unavailable` → another process holds the card; `sudo fuser /dev/dxrt0` names it.

Outputs:

- `$prefix/bin/`: `dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vla`, `dx_open_tts`, `dx_open_ctc`, `dx_open_rnnt`, `dx_open_pack`, `dx_open_prof` and `dxcc`.
- Runtime build: `target/release/` here (`--target-dir`; without it, a temporary directory that `install.sh` removes on exit). Compiler build: `compiler/target/release/`, or `$CARGO_TARGET_DIR/release/` when that is set.
- Crates: `~/.cargo/registry`, or `$CARGO_HOME/registry` when that is set.
- `make quickstart` and `run-llm.sh` work in `mktemp -d` directories under `${TMPDIR:-/tmp}` and delete them on exit.
- `run-llm.sh` downloads models to `~/.cache/dx-open/<org>__<model>` (`--cache-dir` or `DX_CACHE_DIR` changes it).
- `make build-driver` writes the modules to `DRIVER_OUT` (default `/tmp/dxm1-open-build`).

### Slow start (for humans)

The suite pins the driver, runtime and compiler as submodules, so one checkout
builds a matching set. The runtime and compiler build on Linux and macOS and
run their host tools without a card; the driver and model runs need a DX-M1 on
Linux 6.12 or newer.

1. Without a checkout, `curl -fsSL https://raw.githubusercontent.com/XylolabsInc/dx-open-suite/main/scripts/install.sh | bash -s -- --prebuilt` installs the latest Linux x86-64 runtime and compiler releases in `~/.local/bin` after checking their SHA-256 sums, then compiles a test model. `dx_open_prof demo` prints a profile of a synthetic trace.
2. From a clone, `./scripts/install.sh` builds both from source and runs the compiler smoke test. `--help` lists the options.
3. `make install-driver` installs the DKMS driver with `sudo`, and `make doctor` reports what is still missing.
4. [Getting started](docs/getting-started.md) walks through the install, a compiled model on the card and an LLM run. The [driver](https://github.com/XylolabsInc/dx-open-driver), [runtime](https://github.com/XylolabsInc/dx-open-runtime) and [compiler](https://github.com/XylolabsInc/dx-open-compiler) READMEs cover each part.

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
- [Weight-width study](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/weight-width-study.md) and IP references
- [Documentation index](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/README.md)
- [Benchmark method](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/benchmark-method.md), [results](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/results.md) and hardware notes
- [Licensing](docs/licensing.md)

## License

Suite `Makefile`, scripts, and docs: [Apache-2.0](LICENSE) ([NOTICE](NOTICE), [docs/licensing.md](docs/licensing.md)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. Submodules: `driver/driver/` GPL-2.0-only; `driver/thunderbolt-linux/`, `runtime/`, and `compiler/` Apache-2.0.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
