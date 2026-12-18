# Build and run the suite

## Check out the pinned components

Linux host with Rust 1.100+ (`runtime/`, default x86-64-v3), Rust 1.98+ (`compiler/`), C compiler, Git, and Make ([README](../README.md#quick-start), [runtime build & Python bindings](https://github.com/XylolabsInc/dx-open-runtime/blob/b27d78928f92939a83aa5301ba00ce84f24cc4d7/runtime/README.md#build)).

```sh
git clone --recurse-submodules https://github.com/XylolabsInc/dx-open-suite.git
cd dx-open-suite
git submodule status --recursive

DX_WORK=$(mktemp -d /tmp/dx-open.XXXXXXXX)
export CARGO_TARGET_DIR="$DX_WORK/target"
make build
make test
```

Without `--recurse-submodules`, run `make init` first. [Makefile](../Makefile) builds `runtime/runtime/Cargo.toml` and `compiler/Cargo.toml` into `$CARGO_TARGET_DIR/release`; `make update` advances submodules to their tracked remote branches. Record superproject commit and `git submodule status` for reproduction.

## Install the driver and confirm the board

Requires kernel headers, `dkms`, upstream `dx_rt_npu_linux_driver` tag `v2.7.0`, no active DX-M1 clients, and read/write permissions on `/dev/dxrt0` ([driver install](https://github.com/XylolabsInc/dx-open-driver/blob/e0417be745b98dad26fb96f04d1a3f5ce508be69/driver/README.md#install-dkms)).

```sh
git clone --branch v2.7.0 https://github.com/DEEPX-AI/dx_rt_npu_linux_driver.git \
  "$DX_WORK/upstream-driver"
make install-driver DX_SOURCE="$DX_WORK/upstream-driver"
dkms status -m dxm1-open

DXRT="$CARGO_TARGET_DIR/release/dx_open_rt"
DXCC="$CARGO_TARGET_DIR/release/dxcc"
"$DXRT" --info
"$DXRT" --caps
```

For an install-free build, run `make build-driver DX_SOURCE=... DRIVER_OUT=...` (recreates `DRIVER_OUT`). Compare reported firmware, driver, and channel count with hardware-notes.md and [runtime README](https://github.com/XylolabsInc/dx-open-runtime/blob/b27d78928f92939a83aa5301ba00ce84f24cc4d7/runtime/README.md).

## Run a generated model

`dxcc testgen` generates a synthetic linear projection, calibration samples, and four raw frames (`<tensor>_<frame>.bin`, matching `--inspect` names and byte sizes; [compiler CLI](https://github.com/XylolabsInc/dx-open-compiler/blob/50cc3d509855449a6fd9f6ff3522ddeb6c032a1a/crates/dxcc/src/main.rs#L109-L139), [runtime CLI](https://github.com/XylolabsInc/dx-open-runtime/blob/b27d78928f92939a83aa5301ba00ce84f24cc4d7/runtime/crates/dx-cli/src/bin/dx_open_rt.rs#L23-L45)).

```sh
"$DXCC" testgen --k 64 --n 64 -o "$DX_WORK/probe"
cd "$DX_WORK/probe"
"$DXCC" compile model.onnx --calib calib.npy --weights gptq -o linear.dxnn
"$DXCC" validate linear.dxnn
"$DXRT" --inspect linear.dxnn
"$DXRT" --model linear.dxnn --inputs inputs --outputs outputs --frames 4
"$DXCC" check model.onnx linear.dxnn --input inputs.npy
```

`dxcc check` compares host-emulated output against float ONNX; pass stacked FP32 device outputs (`.npy`) to `dxcc check --device` for silicon parity.

LFM3 run (`pack/` host tensors/scales, `graphs/` DXNNs, `prompt.ids` first-line token IDs; other families and prefill flags in [runtime docs](https://github.com/XylolabsInc/dx-open-runtime/blob/b27d78928f92939a83aa5301ba00ce84f24cc4d7/runtime/README.md#llm-decoding)):

```sh
"$CARGO_TARGET_DIR/release/dx_open_llm" --lfm3 \
  --pack "$MODEL_DIR/pack" --graphs "$MODEL_DIR/graphs" \
  --ids prompt.ids --ctx 1280 --max-new 64 --output results
```
