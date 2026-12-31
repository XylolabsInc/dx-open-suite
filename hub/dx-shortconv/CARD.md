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
    <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/kernels/Xylolabs/shortconv-DEEPX/resolve/main/assets/xylolabs-lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://huggingface.co/kernels/Xylolabs/shortconv-DEEPX/resolve/main/assets/xylolabs-lockup.svg">
    <img class="mx-auto" alt="Xylolabs" src="https://huggingface.co/kernels/Xylolabs/shortconv-DEEPX/resolve/main/assets/xylolabs-lockup.svg" width="256" height="40">
  </picture>
  <h1>shortconv-DEEPX</h1>
</div>

Run one LFM3 ShortConv step and return the projected output and newest history row. The DEEPX DX-M1 graph comes from the `sconv` template in [xylo-npu-compiler](https://github.com/XylolabsInc/xylo-npu-compiler/tree/v0.1.1).

## Usage

```python
import torch
from kernels import get_kernel

repo = "Xylolabs/shortconv-DEEPX"
op = get_kernel(repo, version=1, backend="cpu", trust_remote_code=[repo])
conv = op.prepare_shortconv(
    torch.randn(384, 128) * 0.05,
    torch.randn(128, 128) * 0.05,
    torch.randn(128, 7) * 0.25,
    bits=6,
)
history = torch.zeros(1, 6, 128)
y, bx = op.shortconv(torch.randn(1, 128) * 0.25, history, conv, backend="emulate")
history = torch.cat((history[:, 1:], bx[:, None, :]), dim=1)
conv.deallocate()
```

The input projection stores the B, C, and X rows in that order. The convolution kernel has shape `[hidden, taps]` and the state has shape `[batch, taps - 1, hidden]`. Append the returned history row and drop the oldest row before the next call. Weights can use 8, 6, 4, or 2 bits.

Install `torch` and `numpy` alongside `kernels`. Put `dxcc` on `PATH` or set `DXCC_BIN`. Device execution uses `/dev/dxrt0` and the DX runtime on Linux.

## License

Apache License 2.0. See `LICENSE.txt` and `NOTICE.txt` in the build.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
