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
"""dx-shortconv: compile, validate, and run a fused LFM3 ShortConv operator on DX-M1 or host simulator.

  python example.py
  LOCAL_KERNELS=Xylolabs/shortconv-DEEPX=build python example.py
"""

import torch
from kernels import get_kernel

REPO = "Xylolabs/shortconv-DEEPX"
dx_sconv = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])

g = torch.Generator().manual_seed(0)
d, taps = 128, 7
w_in = torch.randn(3 * d, d, generator=g) * 0.05
w_out = torch.randn(d, d, generator=g) * 0.05
kernel = torch.randn(d, taps, generator=g) * 0.25
x = torch.randn(4, d, generator=g) * 0.25
state = torch.randn(4, taps - 1, d, generator=g) * 0.1

with dx_sconv.prepare_shortconv(w_in, w_out, kernel, bits=6, quant="mse") as op:
    assert dx_sconv.validate(op)
    y, bx = dx_sconv.shortconv(x, state, op)
    y_ref, bx_ref = dx_sconv.reference(x, state, op)
    cos_y = torch.nn.functional.cosine_similarity(y.double().flatten(), y_ref.flatten(), dim=0).item()
    cos_bx = torch.nn.functional.cosine_similarity(bx.double().flatten(), bx_ref.flatten(), dim=0).item()
    info = dx_sconv.inspect(op)
    print(
        f"dx-shortconv (W6): commands={info['commands']} weight_bytes={info['weight_bytes']} "
        f"cos_y={cos_y:.6f} cos_bx={cos_bx:.6f}"
    )
    assert cos_y > 0.99 and cos_bx > 0.99, (cos_y, cos_bx)
