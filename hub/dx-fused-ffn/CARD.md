---
library_name: kernels
license: apache-2.0
tags:
- kernels
- deepx
- dx-m1
- npu
---

# dx-fused-ffn

Fused two-plane gated SwiGLU feed-forward block (`y = W_down (SiLU(W_gate x) * W_up x)`) compiled
to a single DXNN v9 graph via `dxcc ffn2` for DEEPX DX-M1 NPUs, from
[dx-open-suite](https://github.com/XylolabsInc/dx-open-suite). Uses two-plane INT8 activations
(`y_hi + y_lo / k`), a fitted 16-segment FP24 SiLU table, and 8-, 6-, 4-, or 2-bit packed weights
for decode (`--device-split`) or batched prefill (`--prefill-seq`).

## Requirements

- Linux x86_64 or arm64, Python 3.10+, `torch`, and `numpy`.
- `dxcc` on `PATH` (or `DXCC_BIN`), installed via `dx-open-suite/scripts/install.sh`.
- Optional: a DEEPX DX-M1 card (`/dev/dxrt0`) with `dx_open` or `dx_open_rt`, or `dxcc-sim` for
  compiled-binary host simulation. Without them, `fused_ffn` runs the FP24 host emulator.
- Hidden size `D` and intermediate size `F` multiples of 64 (`D <= 32768`, `F <= 32736`;
  `D, F <= 12288` with `prefill_seq`).

## Usage

```sh
pip install kernels torch numpy
```

```python
import torch
from kernels import get_kernel

dx_ffn = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
ffn = dx_ffn.prepare_ffn(
    torch.randn(256, 128) * 0.05,  # w_gate [F, D]
    torch.randn(256, 128) * 0.05,  # w_up   [F, D]
    torch.randn(128, 256) * 0.05,  # w_down [D, F]
    bits=6,
    device_split=True,
)
y = dx_ffn.fused_ffn(torch.randn(4, 128) * 0.25, ffn)  # [4, 128] float32
ffn.deallocate()
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so `kernels` 0.19 and later load this
kernel only when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `prepare_ffn(w_gate, w_up, w_down, *, bits=8, quant="mse", calib=None, device_split=True, prefill_seq=None, two_plane_down=False)` | `w_gate`, `w_up` `[F, D]`, `w_down` `[D, F]`, optional biases, `bits` int or `(b1, b2)` in `8, 6, 4, 2` | `CompiledFfn` | Fit SiLU table, quantize weights, compile via `dxcc ffn2`, and run `dxcc validate` |
| `fused_ffn(x, ffn, *, backend="auto", device="/dev/dxrt0")` | `x` `[..., D]` (decode) or `[..., S, D]` (prefill), `CompiledFfn`, `backend` in `auto`, `device`, `sim`, `emulate` | float32 matching `x` | Execute fused SwiGLU FFN on DX-M1, `dxcc-sim`, or FP24 host emulation |
| `reference(x, ffn)` | `x`, `CompiledFfn` | float64 matching `x` | Float64 SwiGLU FFN reference |
| `validate(target)` | `CompiledFfn` or `.dxnn` path | `bool` | Run `dxcc validate` on the compiled DXNN v9 graph |
| `inspect(target)` | `CompiledFfn` or `.dxnn` path | `dict` | Read sections, weight bytes, command count, and checksum status |
| `has_device(device="/dev/dxrt0")` | device node path | `bool` | Detect a usable DX-M1 device node and runtime |

## Supported dtypes

- Weights: signed INT8 or packed 6-, 4-, and 2-bit tiles (`bits` uniform or `(b_gate_up, b_down)`).
- Activations and outputs: float32 I/O with two-plane INT8 projections and FP24 piecewise SiLU.

## License

Apache License 2.0 (`LICENSE.txt`, `NOTICE.txt`).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
