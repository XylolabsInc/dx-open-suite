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
"""dx-fused-ffn: compile, validate, and run a fused two-plane SwiGLU FFN on DX-M1 or host simulator.

  python example.py
  LOCAL_KERNELS=Xylolabs/fused-ffn-DEEPX=build python example.py
"""

import torch
from kernels import get_kernel

REPO = "Xylolabs/fused-ffn-DEEPX"
dx_ffn = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])

g = torch.Generator().manual_seed(0)
d, f = 128, 256
w_gate = torch.randn(f, d, generator=g) * 0.05
w_up = torch.randn(f, d, generator=g) * 0.05
w_down = torch.randn(d, f, generator=g) * 0.05
x = torch.randn(4, d, generator=g) * 0.25

with dx_ffn.prepare_ffn(w_gate, w_up, w_down, bits=6, quant="mse", device_split=True) as ffn:
    assert dx_ffn.validate(ffn)
    y = dx_ffn.fused_ffn(x, ffn)
    ref = dx_ffn.reference(x, ffn)
    cos = torch.nn.functional.cosine_similarity(y.double().flatten(), ref.flatten(), dim=0).item()
    info = dx_ffn.inspect(ffn)
    print(
        f"dx-fused-ffn (W6): commands={info['commands']} weight_bytes={info['weight_bytes']} cos={cos:.6f}"
    )
    assert cos > 0.99, cos
