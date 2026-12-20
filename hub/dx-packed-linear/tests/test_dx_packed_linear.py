# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tests for Xylolabs/packed-linear-DEEPX loaded via kernels.get_kernel."""

from pathlib import Path

import kernels
import pytest
import torch

REPO = "Xylolabs/packed-linear-DEEPX"
dx_linear = kernels.get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0).item()


def _make_problem(n: int, k: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=g) * 0.05
    b = torch.randn(n, generator=g) * 0.05
    calib = torch.empty(64, k).uniform_(-1.0, 1.0, generator=g)
    calib[0, 0] = -1.0
    calib[0, -1] = 1.0
    x = torch.empty(4, k).uniform_(-0.9, 0.9, generator=g)
    return w, b, calib, x


def test_pure_python_gemm_onnx_serializer():
    w = torch.randn(64, 64) * 0.05
    b = torch.randn(64) * 0.05
    raw_no_bias = dx_linear.build_gemm_onnx(w)
    raw_with_bias = dx_linear.build_gemm_onnx(w, b)
    assert isinstance(raw_no_bias, bytes) and len(raw_no_bias) > 64 * 64 * 4
    assert len(raw_with_bias) > len(raw_no_bias) + 64 * 4


@pytest.mark.parametrize("bits,min_cos", [(8, 0.999), (6, 0.998), (4, 0.98), (2, 0.70)])
def test_compile_pack_validate_sim_all_widths(bits, min_cos):
    w, b, calib, x = _make_problem(128, 128, seed=10 + bits)
    with dx_linear.prepare_weight(w, b, bits=bits, quant="mse", calib=calib) as pl:
        assert pl.bits == bits
        assert dx_linear.validate(pl)
        info = dx_linear.inspect(pl)
        assert info["checksums_ok"]
        assert info["commands"] >= 1
        y = dx_linear.linear(x, pl, backend="sim")
        assert y.shape == (4, 128) and y.dtype == torch.float32
        assert torch.isfinite(y).all()
        ref = dx_linear.reference(x, pl)
        cos = _cos(y, ref)
        print(f"ok W{bits}: weight_bytes={info['weight_bytes']} cos={cos:.6f}", flush=True)
        assert cos > min_cos, (bits, cos)


def test_packed_weight_bytes_strictly_shrink():
    w, b, calib, _ = _make_problem(128, 256, seed=42)
    sizes = {}
    for bits in (8, 6, 4, 2):
        with dx_linear.prepare_weight(w, b, bits=bits, quant="mse", calib=calib) as pl:
            sizes[bits] = dx_linear.inspect(pl)["weight_bytes"]
    print(f"weight_bytes by width: {sizes}", flush=True)
    assert sizes[8] > sizes[6] > sizes[4] > sizes[2]


@pytest.mark.parametrize("quant", ["minmax", "mse", "gptq", "gptq-mse"])
def test_quantizers_and_ranks(quant):
    w, b, calib, _ = _make_problem(128, 128, seed=7)
    g = torch.Generator().manual_seed(99)
    x3 = torch.empty(2, 3, 128).uniform_(-0.8, 0.8, generator=g)
    with dx_linear.prepare_weight(w, b, bits=6, quant=quant, calib=calib) as pl:
        assert dx_linear.validate(pl)
        y3 = dx_linear.linear(x3, pl, backend="sim")
        assert y3.shape == (2, 3, 128)
        cos = _cos(y3, dx_linear.reference(x3, pl))
        assert cos > 0.995, (quant, cos)

        y1 = dx_linear.linear(x3[0, 0], pl, backend="sim")
        assert y1.shape == (128,)
        assert torch.allclose(y1, y3[0, 0], atol=1e-6)


def test_no_bias_and_out_path(tmp_path: Path):
    w, _, calib, x = _make_problem(64, 64, seed=3)
    out = tmp_path / "linear_w4.dxnn"
    pl = dx_linear.prepare_weight(w, None, bits=4, quant="gptq", calib=calib, out_path=out)
    assert out.is_file()
    assert dx_linear.validate(out)
    assert dx_linear.inspect(out)["checksums_ok"]
    y = dx_linear.linear(x, pl, backend="sim")
    assert _cos(y, dx_linear.reference(x, pl)) > 0.97


def test_refusals():
    w = torch.randn(64, 64) * 0.05
    with pytest.raises(ValueError):
        dx_linear.prepare_weight(w, bits=5)
    with pytest.raises(ValueError):
        dx_linear.prepare_weight(w, quant="invalid")
    with pytest.raises(ValueError):
        dx_linear.prepare_weight(torch.randn(48, 64) * 0.05, bits=4)
    with pytest.raises(ValueError):
        dx_linear.prepare_weight(w, bias=torch.zeros(32))
    with dx_linear.prepare_weight(w, bits=8) as pl:
        with pytest.raises(ValueError):
            dx_linear.linear(torch.zeros(2, 32), pl, backend="sim")
        with pytest.raises(ValueError):
            dx_linear.linear(torch.zeros(2, 64), pl, backend="bogus")
