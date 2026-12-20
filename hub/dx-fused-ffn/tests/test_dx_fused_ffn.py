# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tests for Xylolabs/fused-ffn-DEEPX loaded via kernels.get_kernel."""

from pathlib import Path

import kernels
import pytest
import torch

REPO = "Xylolabs/fused-ffn-DEEPX"
dx_ffn = kernels.get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0).item()


def _make_ffn(d: int, f: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    wg = torch.randn(f, d, generator=g) * 0.06
    wu = torch.randn(f, d, generator=g) * 0.06
    wd = torch.randn(d, f, generator=g) * 0.06
    calib = torch.randn(64, d, generator=g) * 0.4
    x = torch.randn(4, d, generator=g) * 0.4
    return wg, wu, wd, calib, x


@pytest.mark.parametrize("bits,min_cos", [(8, 0.999), (6, 0.995), (4, 0.95), ((6, 4), 0.96), (2, 0.50)])
def test_decode_bits_validate_and_sim(bits, min_cos):
    wg, wu, wd, calib, x = _make_ffn(128, 256, seed=11)
    with dx_ffn.prepare_ffn(wg, wu, wd, bits=bits, quant="mse", calib=calib, device_split=True) as ffn:
        assert dx_ffn.validate(ffn)
        info = dx_ffn.inspect(ffn)
        assert info["checksums_ok"]
        assert info["commands"] >= 1
        y_emu = dx_ffn.fused_ffn(x, ffn, backend="emulate")
        assert y_emu.shape == x.shape and y_emu.dtype == torch.float32
        assert torch.isfinite(y_emu).all()
        ref = dx_ffn.reference(x, ffn)
        cos = _cos(y_emu, ref)
        print(f"ok ffn2 bits={bits}: weight_bytes={info['weight_bytes']} cos={cos:.6f}", flush=True)
        assert cos > min_cos, (bits, cos)

        if ffn.dxcc_sim_bin is not None:
            y_sim = dx_ffn.fused_ffn(x, ffn, backend="sim")
            assert y_sim.shape == x.shape
            sim_emu_cos = _cos(y_sim, y_emu)
            assert sim_emu_cos > 0.9999, (bits, sim_emu_cos)


def test_weight_bytes_shrink_with_packing():
    wg, wu, wd, calib, _ = _make_ffn(128, 256, seed=19)
    sizes = {}
    for bits in (8, 6, 4, 2):
        with dx_ffn.prepare_ffn(wg, wu, wd, bits=bits, quant="rtn", calib=calib, silu_fit="uniform") as ffn:
            sizes[bits] = dx_ffn.inspect(ffn)["weight_bytes"]
    print(f"ffn2 weight_bytes by width: {sizes}", flush=True)
    assert sizes[8] > sizes[6] > sizes[4] > sizes[2]


def test_host_split_biases_and_gptq():
    wg, wu, wd, calib, x = _make_ffn(64, 128, seed=23)
    g = torch.Generator().manual_seed(24)
    bg = torch.randn(128, generator=g) * 0.05
    bu = torch.randn(128, generator=g) * 0.05
    bd = torch.randn(64, generator=g) * 0.05
    with dx_ffn.prepare_ffn(
        wg,
        wu,
        wd,
        b_gate=bg,
        b_up=bu,
        b_down=bd,
        bits=6,
        quant="gptq",
        calib=calib,
        device_split=False,
    ) as ffn:
        assert dx_ffn.validate(ffn)
        y = dx_ffn.fused_ffn(x, ffn, backend="auto")
        cos = _cos(y, dx_ffn.reference(x, ffn))
        assert cos > 0.99, cos


@pytest.mark.parametrize("two_plane_down,bits", [(False, 8), (True, 8), (True, 6)])
def test_prefill_seq_mode(two_plane_down, bits, tmp_path: Path):
    wg, wu, wd, calib, _ = _make_ffn(64, 128, seed=31)
    g = torch.Generator().manual_seed(32)
    x_seq = torch.randn(2, 4, 64, generator=g) * 0.35
    out = tmp_path / f"ffn_prefill_tp{int(two_plane_down)}_w{bits}.dxnn"
    ffn = dx_ffn.prepare_ffn(
        wg,
        wu,
        wd,
        bits=bits,
        quant="mse",
        calib=calib,
        prefill_seq=4,
        two_plane_down=two_plane_down,
        out_path=out,
    )
    assert out.is_file()
    assert dx_ffn.validate(out)
    y = dx_ffn.fused_ffn(x_seq, ffn, backend="auto")
    assert y.shape == x_seq.shape
    cos = _cos(y, dx_ffn.reference(x_seq, ffn))
    assert cos > 0.985, (two_plane_down, bits, cos)


def test_refusals():
    wg, wu, wd, _, _ = _make_ffn(64, 128, seed=1)
    with pytest.raises(ValueError):
        dx_ffn.prepare_ffn(wg, wu, wd, bits=5)
    with pytest.raises(ValueError):
        dx_ffn.prepare_ffn(torch.randn(96, 64), torch.randn(96, 64), torch.randn(64, 96))
    with pytest.raises(ValueError):
        dx_ffn.prepare_ffn(wg, wu, wd, prefill_seq=200)
    with dx_ffn.prepare_ffn(wg, wu, wd, bits=8, silu_fit="uniform") as ffn:
        with pytest.raises(ValueError):
            dx_ffn.fused_ffn(torch.zeros(2, 32), ffn)
