---
library_name: kernels
license: apache-2.0
tags:
- kernels
- deepx
- dx-m1
- npu
---

# dx-packed-linear

Packed linear projection (`y = x @ W^T + b`) compiled to DXNN v9 for DEEPX DX-M1 NPUs, from
[dx-open-suite](https://github.com/XylolabsInc/dx-open-suite). Compiles float weights directly
through a built-in pure-Python ONNX `Gemm` serializer (`dxcc compile`), packs 6-, 4-, or 2-bit
tiles (`dxcc pack --compact-prefetch`), runs `dxcc validate`, and executes on `/dev/dxrt0` or via
host INT8/FP24 simulation (`dxcc sim`).

## Requirements

- Linux x86_64 or arm64, Python 3.10+, `torch`, and `numpy` (no `onnx` package required).
- `dxcc` on `PATH` (or `DXCC_BIN`), installed via `dx-open-suite/scripts/install.sh`.
- Optional: a DEEPX DX-M1 card (`/dev/dxrt0`) with `dx_open` or `dx_open_rt`. Without hardware,
  execution falls back to `dxcc sim`.
- Packed 6-, 4-, and 2-bit weights require `out_features` divisible by 64 and aligned `in_features`
  (multiples of 64).

## Usage

```sh
pip install kernels torch numpy
```

```python
import torch
from kernels import get_kernel

dx_linear = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
w = dx_linear.prepare_weight(torch.randn(256, 256) * 0.05, bits=6, quant="mse")
y = dx_linear.linear(torch.randn(4, 256) * 0.25, w)  # [4, 256] float32
w.deallocate()
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so `kernels` 0.19 and later load this
kernel only when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `prepare_weight(weight, bias=None, *, bits=8, quant="mse", calib=None, act="minmax", compact_prefetch=True)` | `weight` `[out, in]`, optional `bias` `[out]`, `bits` in `8, 6, 4, 2`, `quant` in `minmax`, `mse`, `gptq`, `gptq-mse` | `PackedLinear` | Compile and pack a linear layer to DXNN v9 and run `dxcc validate` |
| `linear(x, weight, *, backend="auto", device="/dev/dxrt0")` | `x` `[..., in]`, `PackedLinear`, `backend` in `auto`, `device`, `sim` | float32 `[..., out]` | Run `y = x @ W^T + b` on DX-M1 or `dxcc sim` |
| `reference(x, weight)` | `x` `[..., in]`, `PackedLinear` | float64 `[..., out]` | Float64 reference of `y = x @ W^T + b` |
| `build_gemm_onnx(weight, bias=None)` | `weight` `[out, in]`, optional `bias` `[out]` | `bytes` | Pure-Python ONNX `Gemm` (`transB=1`) serializer |
| `validate(target)` | `PackedLinear` or `.dxnn` path | `bool` | Run `dxcc validate` on the compiled DXNN v9 graph |
| `inspect(target)` | `PackedLinear` or `.dxnn` path | `dict` | Read sections, weight bytes, command count, and checksum status |
| `has_device(device="/dev/dxrt0")` | device node path | `bool` | Detect a usable DX-M1 device node and runtime |

## Supported dtypes

- Weights: signed INT8 or packed 6-, 4-, and 2-bit tiles with FP24 per-channel scales and biases.
- Inputs and outputs: float32; internal accumulation in INT32 with FP24 output scaling.

## License

Apache License 2.0 (`LICENSE.txt`, `NOTICE.txt`).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
