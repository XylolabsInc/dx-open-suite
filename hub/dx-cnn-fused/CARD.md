---
library_name: kernels
license: apache-2.0
tags:
- kernels
- deepx
- dx-m1
- npu
---

# dx-cnn-fused

SRAM-resident INT8 CNN compiler and runner wrapping `dxcc cnn` for DEEPX DX-M1 NPUs, from
[dx-open-suite](https://github.com/XylolabsInc/dx-open-suite). Compiles static-shape ONNX CNN
graphs (Conv, activations, residual Add, pooling, Concat, Split, and nearest Resize) to a single
DXNN v9 binary with optional fused uint8 RGB stem normalization (`--rgb`) and PE SRAM residency
(`--resident` / `--no-resident`).

## Requirements

- Linux x86_64 or arm64, Python 3.10+, `torch`, and `numpy`.
- `dxcc` on `PATH` (or `DXCC_BIN`), installed via `dx-open-suite/scripts/install.sh`.
- Optional: a DEEPX DX-M1 card (`/dev/dxrt0`) with `dx_open` or `dx_open_rt`. Without hardware,
  `run` executes `dxcc cnn --emulate` on the compiled graph.

## Usage

```sh
pip install kernels torch numpy
```

```python
import torch
from kernels import get_kernel

dx_cnn = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
cnn = dx_cnn.compile_onnx(
    "resnet50.onnx",
    calib=torch.randn(8, 3, 224, 224),
    rgb="0.485,0.456,0.406:0.229,0.224,0.225",
    resident=True,
    calib_method="minmax",
)
logits = dx_cnn.run(torch.randint(0, 256, (1, 224, 224, 3), dtype=torch.uint8), cnn)
cnn.deallocate()
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so `kernels` 0.19 and later load this
kernel only when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `compile_onnx(onnx_path, calib, *, rgb=None, rgb_formatter=False, resident=True, calib_method="minmax", out_path=None)` | ONNX file path, `[N, C, H, W]` calibration `.npy` or tensor, optional `rgb` `"m0,m1,m2:s0,s1,s2"` or `(mean, std)` | `CompiledCnn` | Compile an ONNX CNN to DXNN v9 via `dxcc cnn` and run `dxcc validate` |
| `run(x, cnn, *, backend="auto", device="/dev/dxrt0")` | float32 `[N, C, H, W]` or uint8 `[N, H, W, 3]` (for `rgb`), `CompiledCnn`, `backend` in `auto`, `device`, `emulate` | float32 tensor | Execute on DX-M1 or `dxcc cnn --emulate` |
| `reference(x, cnn)` | input tensor/array, `CompiledCnn` | float32 tensor | Float32 ONNX reference via `dxcc cnn --float-out` |
| `validate(target)` | `CompiledCnn` or `.dxnn` path | `bool` | Run `dxcc validate` on the compiled DXNN v9 graph |
| `inspect(target)` | `CompiledCnn` or `.dxnn` path | `dict` | Read input/output shapes, weight bytes, `OUTPUT` arena size, commands, and checksum status |
| `has_device(device="/dev/dxrt0")` | device node path | `bool` | Detect a usable DX-M1 device node and runtime |

## Supported dtypes

- Weights and internal feature maps: INT8 (`--calib-method minmax`, `mse`, or `p<percentile>`).
- Inputs: float32 NCHW, or uint8 HWC `[N, H, W, 3]` with `--rgb`. Outputs: float32.

## License

Apache License 2.0 (`LICENSE.txt`, `NOTICE.txt`).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
