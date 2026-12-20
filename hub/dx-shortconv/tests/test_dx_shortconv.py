# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tests for Xylolabs/shortconv-DEEPX loaded via kernels.get_kernel."""

from pathlib import Path

import kernels
import pytest
import torch

REPO = "Xylolabs/shortconv-DEEPX"
dx_sconv = kernels.get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0).item()


def _make_sconv(d: int, taps: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    w_in = torch.randn(3 * d, d, generator=g) * 0.06
    w_out = torch.randn(d, d, generator=g) * 0.06
    kernel = torch.randn(d, taps, generator=g) * 0.25
    calib_x = torch.randn(64, d, generator=g) * 0.4
    calib_s = torch.randn(64, taps - 1, d, generator=g) * 0.15
    x = torch.randn(4, d, generator=g) * 0.4
    state = torch.randn(4, taps - 1, d, generator=g) * 0.15
    return w_in, w_out, kernel, calib_x, calib_s, x, state


@pytest.mark.parametrize("bits,min_cos", [(8, 0.999), (6, 0.995), (4, 0.94), ((6, 4), 0.95), (2, 0.40)])
def test_sconv_bits_validate_and_sim(bits, min_cos):
    w_in, w_out, kernel, cx, cs, x, state = _make_sconv(128, 7, seed=13)
    with dx_sconv.prepare_shortconv(w_in, w_out, kernel, bits=bits, quant="mse", calib_x=cx, calib_state=cs) as op:
        assert dx_sconv.validate(op)
        info = dx_sconv.inspect(op)
        assert info["checksums_ok"]
        assert info["commands"] >= 1
        y_emu, bx_emu = dx_sconv.shortconv(x, state, op, backend="emulate")
        assert y_emu.shape == x.shape and bx_emu.shape == x.shape
        assert torch.isfinite(y_emu).all() and torch.isfinite(bx_emu).all()
        y_ref, bx_ref = dx_sconv.reference(x, state, op)
        cos_y, cos_bx = _cos(y_emu, y_ref), _cos(bx_emu, bx_ref)
        print(f"ok sconv bits={bits}: weight_bytes={info['weight_bytes']} cos_y={cos_y:.6f} cos_bx={cos_bx:.6f}", flush=True)
        assert cos_y > min_cos and cos_bx > min_cos, (bits, cos_y, cos_bx)

        if op.dxcc_sim_bin is not None:
            y_sim, bx_sim = dx_sconv.shortconv(x, state, op, backend="sim")
            assert _cos(y_sim, y_emu) > 0.9999
            assert _cos(bx_sim, bx_emu) > 0.9999


def test_weight_bytes_shrink_with_packing():
    w_in, w_out, kernel, cx, cs, _, _ = _make_sconv(128, 7, seed=21)
    sizes = {}
    for bits in (8, 6, 4, 2):
        with dx_sconv.prepare_shortconv(w_in, w_out, kernel, bits=bits, quant="rtn", calib_x=cx, calib_state=cs) as op:
            sizes[bits] = dx_sconv.inspect(op)["weight_bytes"]
    print(f"sconv weight_bytes by width: {sizes}", flush=True)
    assert sizes[8] > sizes[6] > sizes[4] > sizes[2]


def test_four_taps_gptq_and_autoregressive_step(tmp_path: Path):
    w_in, w_out, kernel, cx, cs, x, _ = _make_sconv(64, 4, seed=41)
    out = tmp_path / "sconv_t4_w6.dxnn"
    op = dx_sconv.prepare_shortconv(w_in, w_out, kernel, bits=6, quant="gptq", calib_x=cx, calib_state=cs, out_path=out)
    assert out.is_file()
    assert dx_sconv.validate(out)

    # Step 3 tokens sequentially, shifting bx into the state ring buffer.
    state = None
    state_ref = torch.zeros(3, 64, dtype=torch.float64)
    for step in range(3):
        tok = x[step]
        y, bx = dx_sconv.shortconv(tok, state, op, backend="auto")
        y_ref, bx_ref = dx_sconv.reference(tok, state_ref.float(), op)
        assert y.shape == (64,) and bx.shape == (64,)
        assert _cos(y, y_ref) > 0.99
        prev = torch.zeros(3, 64) if state is None else state
        state = torch.cat([prev[1:], bx.unsqueeze(0)], dim=0)
        state_ref = torch.cat([state_ref[1:], bx_ref.unsqueeze(0)], dim=0)


def test_refusals():
    w_in, w_out, kernel, _, _, x, state = _make_sconv(64, 7, seed=5)
    with pytest.raises(ValueError):
        dx_sconv.prepare_shortconv(w_in, w_out, kernel, bits=3)
    with pytest.raises(ValueError):
        dx_sconv.prepare_shortconv(w_in, w_out, torch.randn(64, 2))
    with pytest.raises(ValueError):
        dx_sconv.prepare_shortconv(torch.randn(3 * 48, 48), torch.randn(48, 48), torch.randn(48, 7))
    with dx_sconv.prepare_shortconv(w_in, w_out, kernel, bits=8) as op:
        with pytest.raises(ValueError):
            dx_sconv.shortconv(torch.zeros(2, 32), state[:2], op)
        with pytest.raises(ValueError):
            dx_sconv.shortconv(x, torch.zeros(4, 3, 64), op)
