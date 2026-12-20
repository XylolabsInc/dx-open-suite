# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "kernels",
#     "numpy",
#     "torch",
# ]
# ///
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""dx-cnn-fused: compile an ONNX CNN to SRAM-resident INT8 DXNN v9, validate, and run on DX-M1 or host.

  python example.py
  LOCAL_KERNELS=Xylolabs/cnn-fused-DEEPX=build python example.py
"""

import tempfile
from pathlib import Path

import numpy as np
import torch
from kernels import get_kernel

REPO = "Xylolabs/cnn-fused-DEEPX"
dx_cnn = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])


def _pb_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def _pb_int(f: int, v: int) -> bytes:
    return _pb_varint((f << 3) | 0) + _pb_varint(v)


def _pb_bytes(f: int, d: bytes) -> bytes:
    return _pb_varint((f << 3) | 2) + _pb_varint(len(d)) + d


def _pb_str(f: int, s: str) -> bytes:
    return _pb_bytes(f, s.encode("utf-8"))


def _pb_tensor(name: str, arr: np.ndarray) -> bytes:
    a = np.ascontiguousarray(arr, dtype="<f4")
    return b"".join([_pb_int(1, d) for d in a.shape] + [_pb_int(2, 1), _pb_str(8, name), _pb_bytes(9, a.tobytes())])


def _pb_vi(name: str, shape: tuple[int, ...]) -> bytes:
    dims = b"".join(_pb_bytes(1, _pb_int(1, d)) for d in shape)
    return _pb_str(1, name) + _pb_bytes(2, _pb_bytes(1, _pb_int(1, 1) + _pb_bytes(2, dims)))


def _pb_ints(name: str, vals: list[int]) -> bytes:
    return _pb_str(1, name) + b"".join(_pb_int(8, v) for v in vals) + _pb_int(20, 7)


def _tiny_cnn_onnx(path: Path) -> None:
    rng = np.random.default_rng(0)
    w1 = (rng.standard_normal((64, 3, 3, 3)) * 0.15).astype(np.float32)
    b1 = (rng.standard_normal(64) * 0.05).astype(np.float32)
    w2 = (rng.standard_normal((64, 64, 1, 1)) * 0.15).astype(np.float32)
    b2 = (rng.standard_normal(64) * 0.05).astype(np.float32)
    n1 = b"".join(
        [
            _pb_str(1, "x"),
            _pb_str(1, "w1"),
            _pb_str(1, "b1"),
            _pb_str(2, "c1"),
            _pb_str(3, "conv1"),
            _pb_str(4, "Conv"),
            _pb_bytes(5, _pb_ints("kernel_shape", [3, 3])),
            _pb_bytes(5, _pb_ints("pads", [1, 1, 1, 1])),
            _pb_bytes(5, _pb_ints("strides", [1, 1])),
        ]
    )
    r1 = _pb_str(1, "c1") + _pb_str(2, "r1") + _pb_str(3, "relu1") + _pb_str(4, "Relu")
    n2 = b"".join(
        [
            _pb_str(1, "r1"),
            _pb_str(1, "w2"),
            _pb_str(1, "b2"),
            _pb_str(2, "c2"),
            _pb_str(3, "conv2"),
            _pb_str(4, "Conv"),
            _pb_bytes(5, _pb_ints("kernel_shape", [1, 1])),
            _pb_bytes(5, _pb_ints("pads", [0, 0, 0, 0])),
            _pb_bytes(5, _pb_ints("strides", [1, 1])),
        ]
    )
    r2 = _pb_str(1, "c2") + _pb_str(2, "y") + _pb_str(3, "relu2") + _pb_str(4, "Relu")
    graph = b"".join(
        [
            _pb_bytes(1, n1),
            _pb_bytes(1, r1),
            _pb_bytes(1, n2),
            _pb_bytes(1, r2),
            _pb_str(2, "tiny_cnn"),
            _pb_bytes(5, _pb_tensor("w1", w1)),
            _pb_bytes(5, _pb_tensor("b1", b1)),
            _pb_bytes(5, _pb_tensor("w2", w2)),
            _pb_bytes(5, _pb_tensor("b2", b2)),
            _pb_bytes(11, _pb_vi("x", (1, 3, 16, 16))),
            _pb_bytes(12, _pb_vi("y", (1, 64, 16, 16))),
        ]
    )
    opset = _pb_str(1, "") + _pb_int(2, 18)
    model = _pb_int(1, 9) + _pb_str(2, "dx-cnn-fused-example") + _pb_bytes(7, graph) + _pb_bytes(8, opset)
    path.write_bytes(model)


with tempfile.TemporaryDirectory() as tmp:
    onnx_path = Path(tmp) / "tiny_cnn.onnx"
    _tiny_cnn_onnx(onnx_path)
    g = torch.Generator().manual_seed(0)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    cal_rgb = torch.randint(0, 256, (8, 3, 16, 16), generator=g, dtype=torch.uint8).float() / 255.0
    calib = (cal_rgb - mean) / std
    x_rgb = torch.randint(0, 256, (2, 16, 16, 3), generator=g, dtype=torch.uint8)

    with dx_cnn.compile_onnx(
        onnx_path,
        calib,
        rgb="0.485,0.456,0.406:0.229,0.224,0.225",
        resident=True,
        calib_method="minmax",
    ) as cnn:
        assert dx_cnn.validate(cnn)
        y = dx_cnn.run(x_rgb, cnn)
        ref = dx_cnn.reference(x_rgb, cnn)
        cos = torch.nn.functional.cosine_similarity(y.double().flatten(), ref.double().flatten(), dim=0).item()
        info = dx_cnn.inspect(cnn)
        print(
            f"dx-cnn-fused (RGB SRAM-resident): commands={info['commands']} "
            f"weight_bytes={info['weight_bytes']} cos={cos:.6f}"
        )
        assert cos > 0.99, cos
