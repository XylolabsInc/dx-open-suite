<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Getting started

This guide starts from a fresh checkout on a Linux host with a DX-M1. You
compile a model with `dxcc`, run it on the card, compare the result with the
simulator, and then run an LLM. Step 1 and the first half of step 3 work
without a card. Agents can take the exact commands and expected output from
the [README quickstart](../README.md#quickstart-for-agents) instead.

## 1. Build and install the tools

You need Git, GNU Make, Rust 1.100 or newer and a C compiler.

```sh
git clone --recurse-submodules https://github.com/XylolabsInc/dx-open-suite.git
cd dx-open-suite
./scripts/install.sh
export PATH="$HOME/.local/bin:$PATH"
```

`install.sh` builds the runtime in a temporary directory that it removes on
exit (`--target-dir DIR` keeps the build) and the compiler in
`compiler/target/`, installs `dx_open_*` and `dxcc` in `~/.local/bin`, and
compiles a generated model as a smoke test. It checks out the submodules
itself if you cloned without `--recurse-submodules`. `git submodule status`
prints the pinned commits; keep it with any result you want to reproduce.

## 2. Install the driver

The driver needs Linux 6.12 or newer, headers for the running kernel, `dkms`,
`git`, `make` and `gcc`. Stop every program that uses the card, then run:

```sh
make install-driver
make doctor
dx_open_rt --info
dx_open_rt --caps
```

`make install-driver` runs the driver installer with `sudo`. It fetches
DEEPX's `dx_rt_npu_linux_driver` v2.7.0 and patches it; on a host without
network access, pass a local checkout with
`make install-driver DX_SOURCE=/path/to/dx_rt_npu_linux_driver`. `make doctor`
shows the DKMS entry, the loaded modules and `/dev/dxrt*`. `--info` prints the
firmware version and device memory, and `--caps` the execution ABI limits.

The device nodes are only accessible to root until you add the
[udev rule](https://github.com/XylolabsInc/dx-open-driver#device-permissions).
To build the modules without installing them, run
`make build-driver DRIVER_OUT=/tmp/dxm1-open-build`.

## 3. Compile a model and run it on the card

`dxcc testgen` writes a random 64x64 linear layer (`model.onnx`), calibration
samples (`calib.npy`), four input samples (`inputs.npy`) and the same inputs
as raw files for the runtime (`inputs/x_0.bin` to `inputs/x_3.bin`):

```sh
dxcc testgen --k 64 --n 64 -o probe
cd probe
dxcc compile model.onnx --calib calib.npy --weights gptq -o linear.dxnn
dxcc validate linear.dxnn
dxcc check model.onnx linear.dxnn --input inputs.npy
dx_open_rt --inspect linear.dxnn
```

`check` prints the cosine similarity and relative RMS error of the host
simulator against the float model for each sample. `--inspect` lists the
tensors the runtime expects:

```text
npu=1 cpu=0 commands=4
input x FLOAT32 shape=1x64x1x1 bytes=256
output y FLOAT32 shape=1x64x1x1 bytes=256
```

Now run the four frames on the card and compare the card's output with the
simulator. The `python3` line needs NumPy (`pip install numpy` in a virtual
environment, such as the one step 4 creates):

```sh
dx_open_rt --model linear.dxnn --inputs inputs --outputs outputs --frames 4
python3 -c 'import numpy as np; np.save("device.npy", np.stack([np.fromfile(f"outputs/y_{i}.bin", np.float32) for i in range(4)]))'
dxcc check model.onnx linear.dxnn --input inputs.npy --device device.npy
```

With `--device`, each line also shows the card's cosine similarity to FP32 and
its largest difference from the simulator, relative to the simulator's peak.

## 4. Run an LLM

`run-llm.sh` downloads a model from the
[Hugging Face collection](https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5)
into `~/.cache/dx-open/`, tokenizes the prompt, runs `dx_open_llm` and decodes
the output. It needs `huggingface-hub` and `tokenizers` in a Python virtual
environment (on Debian and Ubuntu, install `python3-venv` first):

```sh
python3 -m venv ~/.venvs/dx
. ~/.venvs/dx/bin/activate
pip install huggingface-hub "tokenizers<1"
./runtime/scripts/run-llm.sh --model Xylolabs/LFM3-1.7B-DEEPX --prompt "Explain DMA briefly." --max-new 64
```

To run `dx_open_llm` yourself, put space-separated prompt token IDs on the
first line of a file named `prompt.ids` and point it at the downloaded pack:

```sh
model=~/.cache/dx-open/Xylolabs__LFM3-1.7B-DEEPX
dx_open_llm --lfm3 --pack "$model/pack" --graphs "$model/graphs" --plan
dx_open_llm --lfm3 --pack "$model/pack" --graphs "$model/graphs" \
  --ids prompt.ids --ctx 1280 --max-new 64 --output results
```

`--plan` prints the graph count and device bytes without opening the card.
The run writes `results/prompt.tokens` and a per-token timing CSV,
`results/prompt.csv`. Other model families, prefill and profiling flags are in
the [runtime README](https://github.com/XylolabsInc/dx-open-runtime/blob/main/runtime/README.md#llm-decoding).

## If something fails

- Build errors, or `dx_open_rt` cannot open `/dev/dxrt0`: see the common
  failures in the [README quickstart](../README.md#quickstart-for-agents).
- Every call returns `EIO` after a timeout: stop all clients and run
  `sudo "$(command -v dx_open_rt)" --recover`
  ([recovery](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/recovery-and-reset.md)).
- More symptoms: [runtime troubleshooting](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/troubleshooting.md).
