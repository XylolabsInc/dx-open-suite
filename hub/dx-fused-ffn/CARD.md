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
    <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/kernels/Xylolabs/fused-ffn-DEEPX/resolve/main/assets/xylolabs-lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://huggingface.co/kernels/Xylolabs/fused-ffn-DEEPX/resolve/main/assets/xylolabs-lockup.svg">
    <img class="mx-auto" alt="Xylolabs" src="https://huggingface.co/kernels/Xylolabs/fused-ffn-DEEPX/resolve/main/assets/xylolabs-lockup.svg" width="256" height="40">
  </picture>
  <h1>fused-ffn-DEEPX</h1>
</div>

Compile the gate, up, and down projections of a SwiGLU FFN into one DXNN graph for DEEPX DX-M1. The package calls the `ffn2` template in [xylo-npu-compiler](https://github.com/XylolabsInc/xylo-npu-compiler/tree/v0.1.1).

## Usage

```python
import torch
from kernels import get_kernel

repo = "Xylolabs/fused-ffn-DEEPX"
op = get_kernel(repo, version=1, backend="cpu", trust_remote_code=[repo])
gate, up = (torch.randn(256, 128) * 0.05 for _ in range(2))
down = torch.randn(128, 256) * 0.05
ffn = op.prepare_ffn(gate, up, down, bits=6, device_split=True)
y = op.fused_ffn(torch.randn(1, 128) * 0.25, ffn, backend="emulate")
ffn.deallocate()
```

`prepare_ffn` takes two `[ffn, hidden]` matrices and one `[hidden, ffn]` matrix. Use `bits=8`, `6`, `4`, or `2` and set `prefill_seq` to compile a fixed-length prefill graph. `validate` checks the DXNN and `reference` computes the SwiGLU projection in float64.

Install `torch` and `numpy` alongside `kernels`. Put `dxcc` on `PATH` or set `DXCC_BIN`. The host emulator uses the compiled quantization data. For device execution, use a Linux host with `/dev/dxrt0` and `dx_open` or `dx_open_rt`.

## License

Apache License 2.0. See `LICENSE.txt` and `NOTICE.txt` in the build.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
