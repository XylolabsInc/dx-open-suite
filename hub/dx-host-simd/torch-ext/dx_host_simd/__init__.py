# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
from ctypes import CDLL, c_float, c_size_t, c_uint8, c_void_p
from functools import cache
from math import isfinite
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch


@cache
def _library():
    rustc = shutil.which("rustc")
    if rustc is None:
        raise RuntimeError("Install rustc 1.100 or later and put it on PATH.")
    extension = ".dylib" if sys.platform == "darwin" else ".so"
    source = Path(__file__).parent / "native/lib.rs"
    with TemporaryDirectory(prefix="xylolabs-simd-") as tmp:
        output = Path(tmp) / f"host_simd{extension}"
        command = [rustc, "--edition=2024", "--crate-type=cdylib", "-C", "opt-level=3",
                   str(source), "-o", str(output)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"Could not build the host SIMD library:\n{result.stderr}")
        return CDLL(str(output))


@cache
def _bind(name, returns, *arguments):
    function = getattr(_library(), name)
    function.argtypes = arguments
    function.restype = returns
    return function


def _tensor(x, dtype=torch.float32):
    if x.device.type != "cpu" or x.layout != torch.strided or x.dtype != dtype or not x.numel():
        raise ValueError(f"expected a nonempty strided CPU tensor with dtype {dtype}")
    return x.detach().resolve_neg().contiguous()


def _same_shape(a, b):
    a, b = _tensor(a), _tensor(b)
    if a.shape != b.shape:
        raise ValueError("inputs must have equal shapes")
    return a, b


def _rows(x):
    x = _tensor(x)
    if x.ndim == 0:
        raise ValueError("expected a tensor with a last dimension")
    width = x.shape[-1]
    return x, x.numel() // width, width


def _vector(x, width):
    x = _tensor(x)
    if x.shape != (width,):
        raise ValueError(f"expected a vector of length {width}")
    return x


def _float(value, name, *, positive=False):
    value = c_float(value).value
    if not isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{name} must be a {'positive ' if positive else ''}finite float32")
    return value


def dot(a: torch.Tensor, b: torch.Tensor) -> float:
    """Dot product over two tensors of the same shape."""
    a, b = _same_shape(a, b)
    return _bind("dot", c_float, c_void_p, c_void_p, c_size_t)(
        a.data_ptr(), b.data_ptr(), a.numel(),
    )


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Apply softmax along the last dimension."""
    x, rows, width = _rows(x)
    out = x.clone()
    _bind("softmax", None, c_void_p, c_size_t, c_size_t)(out.data_ptr(), rows, width)
    return out


__all__ = [
    "dot", "dot_bf16", "rms_norm", "softmax", "geglu", "swiglu",
    "quantize_input", "pack_weight_rows", "unpack_weight_rows",
]


def dot_bf16(a: torch.Tensor, b: torch.Tensor) -> float:
    """Dot product of a float32 tensor with a bfloat16 tensor."""
    a, b = _tensor(a), _tensor(b, torch.bfloat16)
    if a.shape != b.shape:
        raise ValueError("inputs must have equal shapes")
    return _bind("dot_bf16", c_float, c_void_p, c_void_p, c_size_t)(
        a.data_ptr(), b.data_ptr(), a.numel(),
    )


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-5) -> torch.Tensor:
    """RMS-normalize the last axis, with an optional weight vector."""
    x, rows, width = _rows(x)
    weight = _vector(weight, width) if weight is not None else None
    eps = _float(eps, "eps", positive=True)
    out = torch.empty_like(x)
    _bind("rms_norm", None, c_void_p, c_void_p, c_void_p, c_size_t, c_size_t, c_float)(
        x.data_ptr(), weight.data_ptr() if weight is not None else None, out.data_ptr(), rows, width, eps,
    )
    return out


def geglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Multiply a tanh-GELU gate by its companion projection."""
    gate, up = _same_shape(gate, up)
    out = torch.empty_like(gate)
    _bind("geglu", None, c_void_p, c_void_p, c_void_p, c_size_t)(
        gate.data_ptr(), up.data_ptr(), out.data_ptr(), gate.numel(),
    )
    return out


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Multiply a SiLU gate by its companion projection."""
    gate, up = _same_shape(gate, up)
    out = up.clone()
    _bind("swiglu", None, c_void_p, c_void_p, c_size_t)(out.data_ptr(), gate.data_ptr(), gate.numel())
    return out


def quantize_input(x: torch.Tensor) -> torch.Tensor:
    """Encode the fixed DX-M1 input grid as signed int8."""
    x = _tensor(x)
    out = torch.empty_like(x, dtype=torch.int8)
    _bind("quantize_input", None, c_void_p, c_void_p, c_size_t)(x.data_ptr(), out.data_ptr(), x.numel())
    return out


def pack_weight_rows(rows: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack int8 codes from rows of 64 lanes into uint8 bytes."""
    rows = _tensor(rows, torch.int8)
    if rows.ndim == 0 or rows.shape[-1] != 64 or not isinstance(bits, int) or bits not in (2, 4, 6, 8):
        raise ValueError("expected [..., 64] weight rows with bits in (2, 4, 6, 8)")
    if bits == 8:
        return rows.view(torch.uint8).clone()
    limit = 1 << (bits - 1)
    if rows.min().item() < -limit or rows.max().item() >= limit:
        raise ValueError("weight codes exceed the signed grid")
    out = torch.empty((*rows.shape[:-1], 8 * bits), dtype=torch.uint8, device="cpu")
    _bind("pack_weight_rows", None, c_void_p, c_void_p, c_size_t, c_uint8)(
        rows.data_ptr(), out.data_ptr(), rows.numel(), bits,
    )
    return out


def unpack_weight_rows(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Expand uint8 bytes into signed weight codes."""
    packed = _tensor(packed, torch.uint8)
    if packed.ndim == 0 or not isinstance(bits, int) or bits not in (2, 4, 6, 8) or packed.shape[-1] != 8 * bits:
        raise ValueError("expected [..., 8 * bits] packed bytes with bits in (2, 4, 6, 8)")
    if bits == 8:
        return packed.view(torch.int8).clone()
    out = torch.empty((*packed.shape[:-1], 64), dtype=torch.int8, device="cpu")
    _bind("unpack_weight_rows", None, c_void_p, c_void_p, c_size_t, c_uint8)(
        packed.data_ptr(), out.data_ptr(), packed.numel(), bits,
    )
    return out
