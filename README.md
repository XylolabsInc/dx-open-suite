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

Git superproject pinning the three open-source DEEPX DX-M1 repositories as submodules: the `dxm1-open` Linux DKMS driver patchset, the Rust runtime (`dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_pack`) with no `libdxrt.so`, and the `dxcc` ONNX-to-DXNN v9 compiler with no `dx-com`. [Engineering documentation](docs/README.md).

## Submodules

| Path | Repository | Role | Language | License |
| --- | --- | --- | --- | --- |
| `driver/` | [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) | `dxm1-open 3.2.2` DKMS patchset (`dx_dma`, `dxrt_driver`), PCIe and Thunderbolt/USB4, ABI 3/4 ioctls | C | GPL-2.0-only / Apache-2.0 |
| `runtime/` | [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) | Rust runtime over `/dev/dxrt0` (`dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_pack`, C/Python bindings) for LLMs, VLMs, speech, vision, openpilot | Rust | Apache-2.0 |
| `compiler/` | [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler) | ONNX and LLM block compiler (`dxcc`) to DXNN v9 (GPTQ/MSE/MinMax, fused FFN/ShortConv, 6/4/2-bit packing) | Rust | Apache-2.0 |

## Quickstart

Requires Rust 1.100+ (`runtime/`) and Rust 1.98+ (`compiler/`).

```sh
git clone --recurse-submodules https://github.com/XylolabsInc/dx-open-suite.git
cd dx-open-suite
# If cloned without --recurse-submodules: make init
make build
make test
```

Driver install requires Linux kernel headers, `dkms`, and upstream [dx_rt_npu_linux_driver v2.7.0](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/tree/v2.7.0):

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

Pull latest `main` across all three submodules with `make update`.

## Runtime comparison

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dx-m1-runtime-comparison-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/dx-m1-runtime-comparison-light.png">
  <img alt="DEEPX DX-M1 open runtime vs vendor DX-RT comparison" src="assets/dx-m1-runtime-comparison-light.png" width="100%">
</picture>

## Related

- [dx-openpilot](https://github.com/XylolabsInc/dx-openpilot): openpilot driving and driver-monitoring models for DX-M1.
- [npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md): DX-M1 benchmark CSVs and accuracy tables.
- [DEEPX NPU collection on Hugging Face](https://huggingface.co/collections/Xylolabs/deepx-npu): compiled DX-M1 LLM, VLM, speech, vision, and openpilot weights.

## License

Suite `Makefile`, scripts, and docs: [Apache-2.0](LICENSE) ([NOTICE](NOTICE), [docs/licensing.md](docs/licensing.md)). Submodules: `driver/driver/` GPL-2.0-only; `driver/thunderbolt-linux/`, `runtime/`, and `compiler/` Apache-2.0.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
