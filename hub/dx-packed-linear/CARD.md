---
library_name: kernels
license: apache-2.0
tags:
- kernels
- deepx
- dx-m1
- npu
---

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/kernels/Xylolabs/packed-linear-DEEPX/resolve/main/assets/xylolabs-lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://huggingface.co/kernels/Xylolabs/packed-linear-DEEPX/resolve/main/assets/xylolabs-lockup.svg">
    <img class="mx-auto" alt="Xylolabs" src="https://huggingface.co/kernels/Xylolabs/packed-linear-DEEPX/resolve/main/assets/xylolabs-lockup.svg" width="256" height="40">
  </picture>
  <h1>packed-linear-DEEPX</h1>
</div>

Compile and run a linear projection for DEEPX DX-M1. The package uses [xylo-npu-compiler](https://github.com/XylolabsInc/xylo-npu-compiler/tree/v0.1.1) to write DXNN v9 with INT8 or packed 6-, 4-, or 2-bit weights.

## Usage

```python
import torch
from kernels import get_kernel

repo = "Xylolabs/packed-linear-DEEPX"
op = get_kernel(repo, version=1, backend="cpu", trust_remote_code=[repo])
with op.prepare_weight(torch.randn(256, 256) * 0.05, bits=6, quant="mse") as weight:
    y = op.linear(torch.randn(4, 256) * 0.25, weight, backend="sim")
```

`prepare_weight` takes float weights in `[out, in]` order, an optional bias, and optional calibration samples. For packed widths, use a multiple of 64 for both dimensions. `linear` returns float32 and accepts leading batch dimensions. Use `inspect` to read the packed sizes and `reference` for the float64 result.

Install `torch` and `numpy` alongside `kernels`. Put `dxcc` on `PATH` or set `DXCC_BIN`. Use `backend="device"` on a Linux host with `/dev/dxrt0` and `dx_open` or `dx_open_rt` installed.

## License

Apache License 2.0. See `LICENSE.txt` and `NOTICE.txt` in the build.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
