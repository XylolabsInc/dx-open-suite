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
  <img src="https://img.shields.io/badge/language-Makefile-007ec6" alt="Language Makefile">
  <a href="https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/README.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

The suite pins the Linux driver, Rust runtime, and DXNN compiler for DEEPX DX-M1. In a [checkout with submodules](#quick-start), run the driver-independent tests.

```sh
make test
```

With the open stack, INT8 Qwen2.5-0.5B-Instruct decoded [61.75 tokens/s](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md) on DX-M1. It was a greedy run with 128 prompt tokens and 128 generated tokens.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5) · [Xylolabs](https://xylolabs.com)

## Submodules

| Path | Repository | Role | License |
| --- | --- | --- | --- |
| `driver/` | [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) | `dxm1-open 3.2.2` DKMS patchset (`dx_dma`, `dxrt_driver`), PCIe and Thunderbolt/USB4, ABI 3/4 ioctls (C) | GPL-2.0-only / Apache-2.0 |
| `runtime/` | [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) | Rust runtime over `/dev/dxrt0` (`dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vla`, `dx_open_pack`, `dx_open_prof`, C/Python bindings) | Apache-2.0 |
| `compiler/` | [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler) | ONNX and LLM block compiler (`dxcc`) to DXNN v9 (GPTQ/MSE/MinMax, fused FFN/ShortConv, 6/4/2-bit packing; Rust) | Apache-2.0 |

## Quick start

Requires Rust 1.100+ (`runtime/`), Rust 1.98+ (`compiler/`), and for driver install: kernel headers, `dkms`, and upstream [dx_rt_npu_linux_driver v2.7.0](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/tree/v2.7.0).

```sh
git clone --recurse-submodules https://github.com/XylolabsInc/dx-open-suite.git && cd dx-open-suite
# Plain clone: make init  |  Pull latest main across submodules: make update
make build && make test

# Optional: install DKMS driver
git clone --branch v2.7.0 https://github.com/DEEPX-AI/dx_rt_npu_linux_driver.git /tmp/dx_rt_npu_linux_driver
make install-driver DX_SOURCE=/tmp/dx_rt_npu_linux_driver

# Inspect hardware, compile ONNX, or run a published LLM pack
./runtime/runtime/target/release/dx_open_rt --info
./runtime/runtime/target/release/dx_open_rt --caps
./compiler/target/release/dxcc compile model.onnx --calib calib.npy -o model.dxnn --weights gptq
huggingface-cli download Xylolabs/LFM3-1.7B-DEEPX --local-dir lfm3-dxm1
./runtime/runtime/target/release/dx_open_llm --lfm3 --pack lfm3-dxm1/pack --graphs lfm3-dxm1/graphs \
  --ids prompt.ids --max-new 64 --ctx 1280 --output results
```

## License

Suite `Makefile`, scripts, and docs: [Apache-2.0](LICENSE) ([NOTICE](NOTICE), [docs/licensing.md](docs/licensing.md)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. Submodules: `driver/driver/` GPL-2.0-only; `driver/thunderbolt-linux/`, `runtime/`, and `compiler/` Apache-2.0.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
