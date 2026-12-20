---
library_name: kernels
license: apache-2.0
tags:
- kernels
- deepx
- dx-m1
- npu
---

# dx-shortconv

Fused LFM3 ShortConv operator (`in_proj -> [B, C, X]`, `bx = B * X`, causal depthwise convolution
over `T - 1` history states plus `bx`, `z = C * conv`, `y = out_proj(z)`) compiled to a single
DXNN v9 graph via `dxcc sconv` for DEEPX DX-M1 NPUs, from
[dx-open-suite](https://github.com/XylolabsInc/dx-open-suite).

## Requirements

- Linux x86_64 or arm64, Python 3.10+, `torch`, and `numpy`.
- `dxcc` on `PATH` (or `DXCC_BIN`), installed via `dx-open-suite/scripts/install.sh`.
- Optional: a DEEPX DX-M1 card (`/dev/dxrt0`) with `dx_open` or `dx_open_rt`, or `dxcc-sim` for
  compiled-binary host simulation. Without them, `shortconv` runs the FP24 host emulator.
- Hidden dimension `D` a positive multiple of 64; convolution kernel width `T >= 3` taps.

## Usage

```sh
pip install kernels torch numpy
```

```python
import torch
from kernels import get_kernel

dx_sconv = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
op = dx_sconv.prepare_shortconv(
    torch.randn(3 * 128, 128) * 0.05,  # w_in   [3D, D] (B, C, X)
    torch.randn(128, 128) * 0.05,      # w_out  [D, D]
    torch.randn(128, 7) * 0.25,        # kernel [D, T]
    bits=6,
)
y, bx = dx_sconv.shortconv(torch.randn(1, 128) * 0.25, torch.zeros(1, 6, 128), op)
op.deallocate()
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so `kernels` 0.19 and later load this
kernel only when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `prepare_shortconv(w_in, w_out, kernel, *, bits=8, quant="mse", calib_x=None, calib_state=None, headroom=2.0, k=256.0)` | `w_in` `[3D, D]`, `w_out` `[D, D]`, `kernel` `[D, T]`, `bits` int or `(b_in, b_out)` in `8, 6, 4, 2` | `CompiledShortConv` | Quantize weights, write `sconv.json` and `.npy` tensors, compile via `dxcc sconv`, and run `dxcc validate` |
| `shortconv(x, state, op, *, backend="auto", device="/dev/dxrt0")` | `x` `[..., D]`, `state` `[..., T-1, D]` or `None`, `CompiledShortConv`, `backend` in `auto`, `device`, `sim`, `emulate` | `(y, bx)` float32 `[..., D]` | Execute ShortConv on DX-M1, `dxcc-sim`, or FP24 host emulation |
| `reference(x, state, op)` | `x`, `state`, `CompiledShortConv` | `(y, bx)` float64 `[..., D]` | Float64 ShortConv reference |
| `validate(target)` | `CompiledShortConv` or `.dxnn` path | `bool` | Run `dxcc validate` on the compiled DXNN v9 graph |
| `inspect(target)` | `CompiledShortConv` or `.dxnn` path | `dict` | Read sections, weight bytes, command count, and checksum status |
| `has_device(device="/dev/dxrt0")` | device node path | `bool` | Detect a usable DX-M1 device node and runtime |

## Supported dtypes

- Projection weights: signed INT8 or packed 6-, 4-, and 2-bit tiles (`bits` uniform or `(b_in, b_out)`).
- Convolution taps: FP24 constants inside the DXNN weight section; inputs and outputs in float32.

## License

Apache License 2.0 (`LICENSE.txt`, `NOTICE.txt`).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
