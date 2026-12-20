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
"""dx-packed-linear: compile, pack (6-bit), validate, and run y = x @ W^T + b on DX-M1 or `dxcc sim`.

  python example.py
  LOCAL_KERNELS=Xylolabs/packed-linear-DEEPX=build python example.py
"""

import torch
from kernels import get_kernel

REPO = "Xylolabs/packed-linear-DEEPX"
dx_linear = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])

g = torch.Generator().manual_seed(0)
w = torch.randn(256, 256, generator=g) * 0.05
b = torch.randn(256, generator=g) * 0.05
x = torch.randn(4, 256, generator=g) * 0.25

with dx_linear.prepare_weight(w, b, bits=6, quant="mse") as weight:
    assert dx_linear.validate(weight)
    y = dx_linear.linear(x, weight)
    ref = dx_linear.reference(x, weight)
    cos = torch.nn.functional.cosine_similarity(y.double().flatten(), ref.flatten(), dim=0).item()
    rel = ((y.double() - ref).norm() / ref.norm()).item()
    info = dx_linear.inspect(weight)
    print(
        f"dx-packed-linear (W6): commands={info['commands']} weight_bytes={info['weight_bytes']} "
        f"cos={cos:.6f} rel={100 * rel:.3f} %"
    )
    assert cos > 0.995, cos
