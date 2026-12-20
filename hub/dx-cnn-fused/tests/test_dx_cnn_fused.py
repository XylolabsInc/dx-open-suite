# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tests for Xylolabs/cnn-fused-DEEPX loaded via kernels.get_kernel."""

from pathlib import Path

import kernels
import numpy as np
import pytest
import torch

REPO = "Xylolabs/cnn-fused-DEEPX"
dx_cnn = kernels.get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])


# Minimal pure-Python ONNX CNN builder for standalone tests (zero `onnx` dependency).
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


def _conv_node(name: str, x: str, w: str, b: str, y: str, k: int, pad: int, stride: int = 1) -> bytes:
    return b"".join(
        [
            _pb_str(1, x),
            _pb_str(1, w),
            _pb_str(1, b),
            _pb_str(2, y),
            _pb_str(3, name),
            _pb_str(4, "Conv"),
            _pb_bytes(5, _pb_ints("kernel_shape", [k, k])),
            _pb_bytes(5, _pb_ints("pads", [pad, pad, pad, pad])),
            _pb_bytes(5, _pb_ints("strides", [stride, stride])),
        ]
    )


def _write_rgb_cnn(path: Path, h: int = 16, w: int = 16, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    w1 = (rng.standard_normal((64, 3, 3, 3)) * 0.15).astype(np.float32)
    b1 = (rng.standard_normal(64) * 0.05).astype(np.float32)
    w2 = (rng.standard_normal((64, 64, 1, 1)) * 0.15).astype(np.float32)
    b2 = (rng.standard_normal(64) * 0.05).astype(np.float32)
    nodes = [
        _conv_node("conv1", "x", "w1", "b1", "c1", 3, 1),
        _pb_str(1, "c1") + _pb_str(2, "r1") + _pb_str(3, "relu1") + _pb_str(4, "Relu"),
        _conv_node("conv2", "r1", "w2", "b2", "c2", 1, 0),
        _pb_str(1, "c2") + _pb_str(2, "y") + _pb_str(3, "relu2") + _pb_str(4, "Relu"),
    ]
    graph = b"".join(
        [_pb_bytes(1, n) for n in nodes]
        + [
            _pb_str(2, "rgb_cnn"),
            _pb_bytes(5, _pb_tensor("w1", w1)),
            _pb_bytes(5, _pb_tensor("b1", b1)),
            _pb_bytes(5, _pb_tensor("w2", w2)),
            _pb_bytes(5, _pb_tensor("b2", b2)),
            _pb_bytes(11, _pb_vi("x", (1, 3, h, w))),
            _pb_bytes(12, _pb_vi("y", (1, 64, h, w))),
        ]
    )
    opset = _pb_str(1, "") + _pb_int(2, 18)
    path.write_bytes(_pb_int(1, 9) + _pb_str(2, "dx-cnn-test") + _pb_bytes(7, graph) + _pb_bytes(8, opset))


def _pb_attr_int(name: str, val: int) -> bytes:
    return _pb_str(1, name) + _pb_int(3, val) + _pb_int(20, 2)


def _write_residual_cnn(path: Path, h: int = 8, w: int = 8, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    w1 = (rng.standard_normal((128, 64, 3, 3)) * 0.08).astype(np.float32)
    b1 = (rng.standard_normal(128) * 0.05).astype(np.float32)
    w2 = (rng.standard_normal((128, 128, 1, 1)) * 0.08).astype(np.float32)
    b2 = (rng.standard_normal(128) * 0.05).astype(np.float32)
    w3 = (rng.standard_normal((64, 128)) * 0.08).astype(np.float32)
    b3 = (rng.standard_normal(64) * 0.05).astype(np.float32)
    nodes = [
        _conv_node("conv1", "x", "w1", "b1", "c1", 3, 1),
        _pb_str(1, "c1") + _pb_str(2, "r1") + _pb_str(3, "relu1") + _pb_str(4, "Relu"),
        _conv_node("conv2", "r1", "w2", "b2", "c2", 1, 0),
        _pb_str(1, "c2") + _pb_str(1, "r1") + _pb_str(2, "a1") + _pb_str(3, "add1") + _pb_str(4, "Add"),
        _pb_str(1, "a1") + _pb_str(2, "r2") + _pb_str(3, "relu2") + _pb_str(4, "Relu"),
        _pb_str(1, "r2") + _pb_str(2, "pool") + _pb_str(3, "gap") + _pb_str(4, "GlobalAveragePool"),
        _pb_str(1, "pool")
        + _pb_str(2, "flat")
        + _pb_str(3, "flatten")
        + _pb_str(4, "Flatten")
        + _pb_bytes(5, _pb_attr_int("axis", 1)),
        _pb_str(1, "flat")
        + _pb_str(1, "w3")
        + _pb_str(1, "b3")
        + _pb_str(2, "y")
        + _pb_str(3, "fc")
        + _pb_str(4, "Gemm")
        + _pb_bytes(5, _pb_attr_int("transB", 1)),
    ]
    graph = b"".join(
        [_pb_bytes(1, n) for n in nodes]
        + [
            _pb_str(2, "res_cnn"),
            _pb_bytes(5, _pb_tensor("w1", w1)),
            _pb_bytes(5, _pb_tensor("b1", b1)),
            _pb_bytes(5, _pb_tensor("w2", w2)),
            _pb_bytes(5, _pb_tensor("b2", b2)),
            _pb_bytes(5, _pb_tensor("w3", w3)),
            _pb_bytes(5, _pb_tensor("b3", b3)),
            _pb_bytes(11, _pb_vi("x", (1, 64, h, w))),
            _pb_bytes(12, _pb_vi("y", (1, 64))),
        ]
    )
    opset = _pb_str(1, "") + _pb_int(2, 18)
    path.write_bytes(_pb_int(1, 9) + _pb_str(2, "dx-cnn-test") + _pb_bytes(7, graph) + _pb_bytes(8, opset))


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0).item()


@pytest.mark.parametrize("resident", [True, False])
@pytest.mark.parametrize("calib_method", ["minmax", "mse", "p99.9"])
def test_rgb_cnn_compile_validate_emulate(tmp_path: Path, resident: bool, calib_method: str):
    onnx_path = tmp_path / "rgb.onnx"
    _write_rgb_cnn(onnx_path)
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
        resident=resident,
        calib_method=calib_method,
    ) as cnn:
        assert dx_cnn.validate(cnn)
        info = dx_cnn.inspect(cnn)
        assert info["checksums_ok"]
        assert info["commands"] >= 1
        y = dx_cnn.run(x_rgb, cnn, backend="emulate")
        ref = dx_cnn.reference(x_rgb, cnn)
        assert y.shape == ref.shape == (2, 64, 16, 16)
        assert torch.isfinite(y).all()
        cos = _cos(y, ref)
        print(
            f"ok rgb resident={resident} calib={calib_method}: "
            f"cmds={info['commands']} out_arena={info['output_region_bytes']} cos={cos:.6f}",
            flush=True,
        )
        assert cos > 0.99, (resident, calib_method, cos)


def test_residual_gap_cnn_sram_residency_and_single_frame(tmp_path: Path):
    onnx_path = tmp_path / "res.onnx"
    _write_residual_cnn(onnx_path)
    g = torch.Generator().manual_seed(11)
    calib = torch.randn(8, 64, 8, 8, generator=g) * 0.5
    calib_npy = tmp_path / "calib.npy"
    np.save(calib_npy, calib.numpy())
    x_one = torch.randn(64, 8, 8, generator=g) * 0.5

    out_res = tmp_path / "res_sram.dxnn"
    with dx_cnn.compile_onnx(onnx_path, calib_npy, resident=True, out_path=out_res) as cnn_res, dx_cnn.compile_onnx(
        onnx_path, calib_npy, resident=False
    ) as cnn_dram:
        assert out_res.is_file()
        assert dx_cnn.validate(out_res)
        info_res = dx_cnn.inspect(cnn_res)
        info_dram = dx_cnn.inspect(cnn_dram)
        assert info_res["checksums_ok"] and info_dram["checksums_ok"]
        assert info_res["commands"] <= info_dram["commands"]
        assert info_res["output_region_bytes"] <= info_dram["output_region_bytes"]

        y_one = dx_cnn.run(x_one, cnn_res, backend="emulate")
        ref_one = dx_cnn.reference(x_one, cnn_res)
        assert y_one.shape == ref_one.shape == (64, 1, 1)
        assert _cos(y_one, ref_one) > 0.99


def test_refusals(tmp_path: Path):
    onnx_path = tmp_path / "rgb.onnx"
    _write_rgb_cnn(onnx_path)
    calib = torch.randn(4, 3, 16, 16)
    with pytest.raises(FileNotFoundError):
        dx_cnn.compile_onnx(tmp_path / "missing.onnx", calib)
    with pytest.raises(ValueError):
        dx_cnn.compile_onnx(onnx_path, calib, calib_method="bogus")
    with pytest.raises(ValueError):
        dx_cnn.compile_onnx(onnx_path, calib, rgb="bad_rgb")
    with pytest.raises(ValueError):
        dx_cnn.compile_onnx(onnx_path, calib, rgb_formatter=True)
    with dx_cnn.compile_onnx(onnx_path, calib, rgb=((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))) as cnn:
        with pytest.raises(ValueError):
            dx_cnn.run(torch.zeros(1, 3, 16, 16), cnn, backend="emulate")
        with pytest.raises(ValueError):
            dx_cnn.run(torch.zeros(1, 16, 16, 3), cnn, backend="invalid")
