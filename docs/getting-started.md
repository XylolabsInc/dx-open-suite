# Build and run the suite

## Check out the pinned components

Use Linux on the host that will run device commands. Install the Rust toolchain, a C compiler, Git and Make. The suite's pinned runtime requires Rust 1.100 or newer and its compiler requires 1.98 or newer, as declared in the component manifests. The default x86-64 runtime build requires the CPU features of x86-64-v3. See [the suite requirements](../README.md#quickstart) and [the pinned runtime build notes](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#build).

```sh
git clone --recurse-submodules https://github.com/XylolabsInc/dx-open-suite.git
cd dx-open-suite
git submodule status --recursive

DX_WORK=$(mktemp -d /tmp/dx-open.XXXXXXXX)
export CARGO_TARGET_DIR="$DX_WORK/target"
make build
make test
```

On a clone without submodules, run `make init` before building. Keep the superproject commit and the `git submodule status` output for reproduction. `make update` moves the component checkouts to their configured remote branches. The [Makefile](../Makefile) runs the runtime from `runtime/runtime/Cargo.toml` and the compiler from `compiler/Cargo.toml`. With the target directory above, both sets of release binaries are in `$CARGO_TARGET_DIR/release`. The build and test targets use the pinned source components. The [runtime build notes](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#build) cover the optional Python binding build separately.

## Install the driver and confirm the board

The pinned Linux DKMS patchset expects the public DEEPX driver tree at tag `v2.7.0`. Install the headers for the running kernel and DKMS, then close existing DX-M1 clients before installation. The installer applies the patches and loads the modules. The device node's permissions must allow the account running inference to open it. See [the driver install procedure](https://github.com/XylolabsInc/dx-open-driver/blob/8ea650e5d32755d57bfc7e29f4ac8cdefda66ba0/driver/README.md#install-dkms).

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

`make build-driver` compiles the modules for inspection. Pass `DX_SOURCE` and a disposable `DRIVER_OUT` directory for that target, which recreates its output directory. The open runtime uses `/dev/dxrt0`. Compare the firmware, driver and channel count you see with the [recorded hardware setup](hardware-notes.md). The [runtime README](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md) lists the firmware used with this revision.

## Run a generated model

`testgen` makes a single linear projection, calibration inputs and four raw frames. The example builds and checks a DXNN from those inputs, so it needs no downloaded model. Each runtime frame file is named `<tensor>_<frame>.bin` with the name and byte count from `--inspect`. See [the compiler CLI](https://github.com/XylolabsInc/dx-open-compiler/blob/69471355b33a417ce989f00ba1ed3d35915d0f4c/crates/dxcc/src/main.rs#L109-L139) and [the runtime CLI](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/crates/dx-cli/src/bin/dx_open_rt.rs#L23-L45).

```sh
"$DXCC" testgen --k 64 --n 64 -o "$DX_WORK/probe"
cd "$DX_WORK/probe"
"$DXCC" compile model.onnx --calib calib.npy --weights gptq -o linear.dxnn
"$DXCC" validate linear.dxnn
"$DXRT" --inspect linear.dxnn
"$DXRT" --model linear.dxnn --inputs inputs --outputs outputs --frames 4
"$DXCC" check model.onnx linear.dxnn --input inputs.npy
```

The runtime writes raw output tensors and `dxcc check` prints host-emulator agreement with float ONNX. To test silicon parity, load the output files in frame order into a FP32 NumPy array and pass it to `dxcc check --device` with the same model and inputs. For more graph shapes, follow the compiler's first-run procedure.

For LFM3, use a compatible model pack whose `pack/` contains the host tensors and scales and whose `graphs/` contains the compiled graphs. `prompt.ids` is a text file with token IDs for that pack's tokenizer on its first line. The [runtime docs](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#llm-decoding) describe flags for prefill graphs and other model families.

```sh
"$CARGO_TARGET_DIR/release/dx_open_llm" --lfm3 \
  --pack "$MODEL_DIR/pack" --graphs "$MODEL_DIR/graphs" \
  --ids prompt.ids --ctx 1280 --max-new 64 --output results
```
