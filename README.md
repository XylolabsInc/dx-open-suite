<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">dx-open-suite</h1>

<p align="center"><b>Open-source Linux DKMS driver, Rust runtime, and ONNX-to-DXNN compiler for DEEPX DX-M1 NPUs</b></p>

<p align="center">
  <img alt="DEEPX DX-M1" src="https://img.shields.io/badge/DEEPX-DX--M1-0B4F9C">
  <img alt="dxm1-open 3.2.2" src="https://img.shields.io/badge/dxm1--open-3.2.2-FCC624">
  <img alt="Rust 2024" src="https://img.shields.io/badge/Rust-2024-B7410E?logo=rust&amp;logoColor=white">
  <img alt="DXNN v9" src="https://img.shields.io/badge/DXNN-v9-41B9B9">
</p>

One Git repository tying together the three open-source DEEPX DX-M1 components as Git submodules: the `dxm1-open` Linux DKMS driver patchset, the Rust runtime (`dx_open_rt`, `dx_open_llm`, `dx_open_vlm`) with no `libdxrt.so`, and the `dxcc` ONNX-to-DXNN v9 compiler with no `dx-com`.

[Engineering documentation](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/README.md)

## Submodules

| Path | Repository | Role | Language | License |
| --- | --- | --- | --- | --- |
| `driver/` | [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) | `dxm1-open 3.2.2` DKMS patchset (`dx_dma`, `dxrt_driver`) for PCIe and Thunderbolt/USB4, ABI 3/4 execution ioctls | C | GPL-2.0-only / Apache-2.0 |
| `runtime/` | [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) | Rust runtime over `/dev/dxrt0` (`dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, C and Python bindings) for LLMs, VLMs, speech, vision, and openpilot | Rust | Apache-2.0 |
| `compiler/` | [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler) | ONNX and LLM block compiler (`dxcc`) to DXNN v9 with GPTQ/MSE/MinMax quantization, fused FFN/ShortConv, and 6/4/2-bit weight packing | Rust | Apache-2.0 |

## Quickstart

Clone with all submodules:

```sh
git clone --recurse-submodules https://github.com/XylolabsInc/dx-open-suite.git
cd dx-open-suite
```

If you cloned without `--recurse-submodules`, pull them in with:

```sh
make init
```

Build the Rust runtime and compiler (requires Rust 1.100+ for `runtime/` and Rust 1.98+ for `compiler/`):

```sh
make build
make test
```

Install the `dxm1-open` DKMS driver on Linux (requires kernel headers, `dkms`, and a clean checkout of upstream [dx_rt_npu_linux_driver v2.7.0](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/tree/v2.7.0)):

```sh
git clone --branch v2.7.0 https://github.com/DEEPX-AI/dx_rt_npu_linux_driver.git /tmp/dx_rt_npu_linux_driver
make install-driver DX_SOURCE=/tmp/dx_rt_npu_linux_driver
```

## Example workflow

```sh
# 1. Inspect DX-M1 driver version and execution ABI capabilities
./runtime/runtime/target/release/dx_open_rt --info
./runtime/runtime/target/release/dx_open_rt --caps

# 2. Compile an ONNX model to DXNN v9
./compiler/target/release/dxcc compile model.onnx --calib calib.npy -o model.dxnn --weights gptq

# 3. Run an LLM pack on DX-M1
huggingface-cli download Xylolabs/LFM3-1.7B-DX-M1 --local-dir lfm3-dxm1
./runtime/runtime/target/release/dx_open_llm --lfm3 --pack lfm3-dxm1/pack --graphs lfm3-dxm1/graphs \
  --ids prompt.ids --max-new 64 --ctx 1280 --output results
```

To pull the latest `main` commits across all three submodules:

```sh
make update
```

## Related

- [dx-openpilot](https://github.com/XylolabsInc/dx-openpilot): openpilot driving and driver-monitoring models compiled for DX-M1.
- [npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md): full DX-M1 benchmark CSVs and accuracy tables.
- [DEEPX NPU collection on Hugging Face](https://huggingface.co/collections/Xylolabs/deepx-npu): compiled DX-M1 LLM, VLM, speech, vision, and openpilot weights.

## License

The suite `Makefile`, scripts, and docs use [Apache-2.0](LICENSE) (see [NOTICE](NOTICE)). Each submodule keeps its own license: `driver/driver/` is GPL-2.0-only, `driver/thunderbolt-linux/` is Apache-2.0, `runtime/` is Apache-2.0, and `compiler/` is Apache-2.0.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
