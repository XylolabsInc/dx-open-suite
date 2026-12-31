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
    <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/kernels/Xylolabs/cnn-fused-DEEPX/resolve/main/assets/xylolabs-lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://huggingface.co/kernels/Xylolabs/cnn-fused-DEEPX/resolve/main/assets/xylolabs-lockup.svg">
    <img class="mx-auto" alt="Xylolabs" src="https://huggingface.co/kernels/Xylolabs/cnn-fused-DEEPX/resolve/main/assets/xylolabs-lockup.svg" width="256" height="40">
  </picture>
  <h1>cnn-fused-DEEPX</h1>
</div>

Compile an ONNX CNN to an INT8 DXNN graph for DEEPX DX-M1. This package wraps CNN lowering and emulation in [xylo-npu-compiler](https://github.com/XylolabsInc/xylo-npu-compiler/tree/v0.1.1).

## Usage

```python
import torch
from kernels import get_kernel

repo = "Xylolabs/cnn-fused-DEEPX"
op = get_kernel(repo, version=1, backend="cpu", trust_remote_code=[repo])
cnn = op.compile_onnx(
    "resnet50.onnx",
    calib=torch.randn(8, 3, 224, 224),
    rgb="0.485,0.456,0.406:0.229,0.224,0.225",
    resident=True,
    calib_method="minmax",
)
logits = op.run(torch.randint(256, (1, 224, 224, 3), dtype=torch.uint8), cnn, backend="emulate")
cnn.deallocate()
```

Use `resident=True` to keep supported intermediate feature maps in SRAM. The `rgb` option takes mean and standard deviation as two comma-separated triples and enables RGB uint8 inputs in NHWC order. Without RGB preprocessing, pass float NCHW inputs.

Install `torch` and `numpy` alongside `kernels`. Put `dxcc` on `PATH` or set `DXCC_BIN`. On a Linux host with `/dev/dxrt0` and the DX runtime, select `backend="device"`. Use `backend="emulate"` for the compiler emulator.

## License

Apache License 2.0. See `LICENSE.txt` and `NOTICE.txt` in the build.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
