# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
import torch
from kernels import get_kernel

repo = "Xylolabs/host-simd-DEEPX"
op = get_kernel(repo, version=1, backend="cpu", trust_remote_code=[repo])
x = op.rms_norm(torch.linspace(-0.5, 0.5, 64))
print(op.quantize_input(x))
