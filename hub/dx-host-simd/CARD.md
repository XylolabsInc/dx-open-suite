---
library_name: kernels
license: apache-2.0
tags:
- kernels
- deepx
- dx-m1
---

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/kernels/Xylolabs/host-simd-DEEPX/resolve/main/assets/xylolabs-lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://huggingface.co/kernels/Xylolabs/host-simd-DEEPX/resolve/main/assets/xylolabs-lockup.svg">
    <img class="mx-auto" alt="Xylolabs" src="https://huggingface.co/kernels/Xylolabs/host-simd-DEEPX/resolve/main/assets/xylolabs-lockup.svg" width="256" height="40">
  </picture>
  <h1>host-simd-DEEPX</h1>
</div>

Run the CPU math used by the fast decode path in [xylo-npu-runtime](https://github.com/XylolabsInc/xylo-npu-runtime/tree/v0.1.2) and prepare low-bit weight rows for DX-M1. This package uses the runtime's Rust SIMD kernels for dot products, normalization, gated activations, and softmax.

## Usage

```python
import torch
from kernels import get_kernel

repo = "Xylolabs/host-simd-DEEPX"
op = get_kernel(repo, version=1, backend="cpu", trust_remote_code=[repo])
x = op.rms_norm(torch.linspace(-0.5, 0.5, 64))
q = op.quantize_input(x)
packed = op.pack_weight_rows(torch.zeros(2, 64, dtype=torch.int8), bits=4)
```

`rms_norm` and `softmax` work on the last axis. `dot` reduces all elements and `dot_bf16` takes a bfloat16 second operand. `quantize_input` encodes the fixed DX-M1 input grid. `pack_weight_rows` and `unpack_weight_rows` convert between 64 signed codes and 16, 32, 48, or 64 bytes per row for 2, 4, 6, or 8 bits.

Install `torch` alongside `kernels` and put Rust 1.100 or later on `PATH`. The first operation compiles the included library for the host. The math runs on NEON on ARM64 and AVX2 with FMA on supported x86-64 CPUs. Inputs are float32 CPU tensors unless otherwise noted.

## License

Apache License 2.0. See `LICENSE.txt` and `NOTICE.txt` in the build.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
