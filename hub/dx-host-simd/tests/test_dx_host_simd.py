# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
import pytest
import torch
import torch.nn.functional as F
from kernels import get_kernel

REPO = "Xylolabs/host-simd-DEEPX"
op = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])


def test_native_math_and_noncontiguous_input():
    rng = torch.Generator().manual_seed(10)
    x = torch.randn(37, 4, generator=rng).T
    y = torch.randn(x.shape, generator=rng)
    w = torch.randn(37, generator=rng)
    assert not x.is_contiguous()
    assert op.dot(x, y) == pytest.approx((x * y).sum().item(), abs=1e-5)
    bf = y.bfloat16()
    assert op.dot_bf16(x, bf) == pytest.approx((x * bf.float()).sum().item(), abs=1e-5)
    torch.testing.assert_close(op.rms_norm(x, w), F.rms_norm(x, (37,), w, eps=1e-5))
    torch.testing.assert_close(op.softmax(x), x.softmax(-1), atol=2e-7, rtol=2e-6)
    torch.testing.assert_close(op.geglu(x, y), F.gelu(x, approximate="tanh") * y, atol=1e-6, rtol=2e-6)
    torch.testing.assert_close(op.swiglu(x, y), F.silu(x) * y, atol=1e-6, rtol=2e-6)


@pytest.mark.parametrize("bits", [2, 4, 6, 8])
def test_weight_rows_match_little_endian_bitstream(bits):
    limit = 1 << (bits - 1)
    q = (torch.arange(128) % (limit * 2) - limit).to(torch.int8).reshape(2, 64)
    expected = []
    for row in q.tolist():
        word = sum((v & (2 * limit - 1)) << (i * bits) for i, v in enumerate(row))
        expected.append(list(word.to_bytes(8 * bits, "little")))
    packed = op.pack_weight_rows(q, bits)
    torch.testing.assert_close(packed, torch.tensor(expected, dtype=torch.uint8))
    torch.testing.assert_close(op.unpack_weight_rows(packed, bits), q)


def test_fixed_grid_and_input_validation():
    x = torch.tensor([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
    torch.testing.assert_close(op.quantize_input(x), torch.tensor([-128, -128, -64, -1, 63, 127, 127], dtype=torch.int8))
    with pytest.raises(ValueError, match="grid"):
        op.pack_weight_rows(torch.full((64,), 2, dtype=torch.int8), 2)
    with pytest.raises(ValueError, match="equal shapes"):
        op.dot(torch.ones(3), torch.ones(4))
    with pytest.raises(ValueError, match="dtype"):
        op.softmax(torch.ones(3, dtype=torch.float64))
