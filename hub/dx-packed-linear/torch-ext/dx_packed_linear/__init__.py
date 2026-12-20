# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""dx-packed-linear: packed linear / MatMul (y = x @ W^T + b) compiled to DXNN v9 for DEEPX DX-M1.

Compiles float weights to DXNN v9 via `dxcc compile` (`minmax`, `mse`, `gptq`, or `gptq-mse`) and
optionally packs them to 6-, 4-, or 2-bit tiles via `dxcc pack --bits B --compact-prefetch`.
Validates every compiled graph with `dxcc validate` and executes on DX-M1 (`/dev/dxrt0` through
`dx_open` or `dx_open_rt`) or bit-exact host INT8/FP24 simulation (`dxcc sim`).

Includes a pure-Python ONNX `Gemm` serializer (stdlib + numpy only, zero dependency on `onnx`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np

if TYPE_CHECKING:
    import torch

__all__ = [
    "PackedLinear",
    "build_gemm_onnx",
    "has_device",
    "inspect",
    "linear",
    "prepare_weight",
    "reference",
    "validate",
]

_BITS = (8, 6, 4, 2)
_QUANTS = ("minmax", "mse", "gptq", "gptq-mse")
_BACKENDS = ("auto", "device", "sim")
_STEP_EPS = np.float32(np.finfo(np.float32).eps)
_PAD_BIAS = np.float32(-2147483648.0)


def _torch():
    import torch as _t

    return _t


def _find_dxcc(dxcc_bin: Optional[Union[str, Path]] = None) -> str:
    candidates = [
        str(dxcc_bin) if dxcc_bin is not None else None,
        os.environ.get("DXCC_BIN"),
        os.environ.get("DXCC"),
        shutil.which("dxcc"),
        str(Path.home() / ".local" / "bin" / "dxcc"),
    ]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        "dx-packed-linear: `dxcc` binary not found. Install dx-open-suite (`./scripts/install.sh`) "
        "or set DXCC_BIN=/path/to/dxcc."
    )


def _find_dx_open_rt() -> Optional[str]:
    for c in (
        os.environ.get("DX_OPEN_RT"),
        shutil.which("dx_open_rt"),
        str(Path.home() / ".local" / "bin" / "dx_open_rt"),
    ):
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def _import_dx_open():
    try:
        import dx_open  # type: ignore

        return dx_open
    except ImportError:
        return None


def has_device(device: str = "/dev/dxrt0") -> bool:
    """Return True when a DEEPX DX-M1 device node and runtime (`dx_open` or `dx_open_rt`) are available."""
    return os.path.exists(device) and (_import_dx_open() is not None or _find_dx_open_rt() is not None)


def _run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"dx-packed-linear: command failed ({proc.returncode}): {' '.join(cmd)}\n{msg}")
    return proc


# ---------------------------------------------------------------------------
# Pure-Python ONNX Gemm protobuf serializer (stdlib + numpy only)
# ---------------------------------------------------------------------------


def _pb_varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = value & 0x7F
        value >>= 7
        if value:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_int(field: int, value: int) -> bytes:
    return _pb_varint((field << 3) | 0) + _pb_varint(value)


def _pb_bytes(field: int, data: bytes) -> bytes:
    return _pb_varint((field << 3) | 2) + _pb_varint(len(data)) + data


def _pb_str(field: int, text: str) -> bytes:
    return _pb_bytes(field, text.encode("utf-8"))


def _pb_tensor_f32(name: str, arr: np.ndarray) -> bytes:
    a = np.ascontiguousarray(arr, dtype="<f4")
    parts = [_pb_int(1, int(d)) for d in a.shape]
    parts.append(_pb_int(2, 1))  # TensorProto.FLOAT = 1
    parts.append(_pb_str(8, name))
    parts.append(_pb_bytes(9, a.tobytes()))
    return b"".join(parts)


def _pb_value_info_f32(name: str, shape: tuple[int, ...]) -> bytes:
    dims = b"".join(_pb_bytes(1, _pb_int(1, int(d))) for d in shape)
    t_shape = _pb_bytes(2, dims)
    t_tensor = _pb_int(1, 1) + t_shape  # elem_type = FLOAT
    t_proto = _pb_bytes(1, t_tensor)
    return _pb_str(1, name) + _pb_bytes(2, t_proto)


def _pb_attr_int(name: str, value: int) -> bytes:
    return _pb_str(1, name) + _pb_int(3, value) + _pb_int(20, 2)  # AttributeProto.INT = 2


def _as_numpy_f32(t) -> np.ndarray:
    if isinstance(t, np.ndarray):
        return np.ascontiguousarray(t, dtype=np.float32)
    return np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype=np.float32)


def build_gemm_onnx(
    weight: Union["torch.Tensor", np.ndarray],
    bias: Optional[Union["torch.Tensor", np.ndarray]] = None,
) -> bytes:
    """Serialize a single ONNX Gemm node (`y = x @ W^T + b`, `transB=1`) using stdlib and numpy only.

    `weight` has shape `[out_features, in_features]` (`torch.nn.Linear` layout); optional `bias` has shape
    `[out_features]`. Returns raw ONNX ModelProto bytes accepted directly by `dxcc compile`.
    """
    w = _as_numpy_f32(weight)
    if w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] <= 0:
        raise ValueError(f"dx-packed-linear: weight must be non-empty 2D [out, in], got shape {tuple(w.shape)}")
    if not np.isfinite(w).all():
        raise ValueError("dx-packed-linear: weight contains non-finite values")
    out_features, in_features = w.shape
    b = None
    if bias is not None:
        b = _as_numpy_f32(bias)
        if b.ndim != 1 or b.shape[0] != out_features:
            raise ValueError(f"dx-packed-linear: bias must be 1D [{out_features}], got shape {tuple(b.shape)}")
        if not np.isfinite(b).all():
            raise ValueError("dx-packed-linear: bias contains non-finite values")

    node_inputs = [_pb_str(1, "x"), _pb_str(1, "w")]
    inits = [_pb_bytes(5, _pb_tensor_f32("w", w))]
    if b is not None:
        node_inputs.append(_pb_str(1, "b"))
        inits.append(_pb_bytes(5, _pb_tensor_f32("b", b)))

    node = b"".join(
        [
            *node_inputs,
            _pb_str(2, "y"),
            _pb_str(3, "gemm"),
            _pb_str(4, "Gemm"),
            _pb_bytes(5, _pb_attr_int("transB", 1)),
        ]
    )
    graph = b"".join(
        [
            _pb_bytes(1, node),
            _pb_str(2, "linear"),
            *inits,
            _pb_bytes(11, _pb_value_info_f32("x", (1, in_features))),
            _pb_bytes(12, _pb_value_info_f32("y", (1, out_features))),
        ]
    )
    opset = _pb_str(1, "") + _pb_int(2, 18)
    return b"".join(
        [
            _pb_int(1, 9),  # ir_version = 9
            _pb_str(2, "dx-packed-linear"),
            _pb_bytes(7, graph),
            _pb_bytes(8, opset),
        ]
    )


# ---------------------------------------------------------------------------
# FP24 rounding, narrow-grid quantization, and DXNN v9 weight patching
# ---------------------------------------------------------------------------


def _r15(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    u = (u + np.uint64(0x7F) + ((u >> np.uint64(8)) & np.uint64(1))) & np.uint64(0xFFFFFF00)
    return u.astype(np.uint32).view(np.float32)


def _grid(bits: int) -> tuple[int, int]:
    if bits == 8:
        return (-127, 127)
    half = 1 << (bits - 1)
    return (-half, half - 1)


def _quantize_narrow(w: np.ndarray, calib: np.ndarray, bits: int, quant: str) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `w` [N, K] onto the signed `bits`-bit grid with `minmax`, `mse`, `gptq`, or `gptq-mse`."""
    lo_q, hi_q = _grid(bits)
    w64 = w.astype(np.float64)
    n, k = w64.shape
    amax = np.abs(w64).max(axis=1)
    if quant in ("minmax", "gptq"):
        step = (amax.astype(np.float32) / np.float32(hi_q) + _STEP_EPS).astype(np.float64)
    else:
        grid_n = 40
        low = 0.5 if bits >= 6 else 0.45
        best_s = (amax.astype(np.float32) / np.float32(hi_q) + _STEP_EPS).astype(np.float64)
        best_e = np.full(n, np.inf, dtype=np.float64)
        for i in range(grid_n):
            ratio = low + (1.0 - low) * i / (grid_n - 1)
            s = ((amax * ratio).astype(np.float32) / np.float32(hi_q) + _STEP_EPS).astype(np.float64)
            q_try = np.clip(np.rint(w64 / s[:, None]), lo_q, hi_q)
            err = ((q_try * s[:, None] - w64) ** 2).sum(axis=1)
            better = err < best_e
            best_s = np.where(better, s, best_s)
            best_e = np.where(better, err, best_e)
        step = best_s

    if quant in ("minmax", "mse"):
        q = np.clip(np.rint(w64 / step[:, None]), lo_q, hi_q).astype(np.int8)
        return q, step

    # Activation-order GPTQ (damping 0.01, 128-column blocks) matching dxcc-quant::Gptq.
    x64 = calib.astype(np.float64)
    h = (x64.T @ x64) / max(len(x64), 1)
    wm = w64.copy()
    dead = np.diag(h) == 0.0
    if dead.any():
        h[dead, dead] = 1.0
        wm[:, dead] = 0.0
    perm = np.argsort(-np.diag(h), kind="stable")
    hp = h[np.ix_(perm, perm)]
    wp = wm[:, perm].copy()
    mean_diag = float(np.diag(hp).mean())
    hp[np.arange(k), np.arange(k)] += 0.01 * max(mean_diag, 1e-12)
    l1 = np.linalg.cholesky(hp)
    l1_inv = np.linalg.inv(l1)
    hinv = l1_inv.T @ l1_inv
    u = np.linalg.cholesky(hinv).T  # upper Cholesky factor of H^-1

    qp = np.zeros((n, k), dtype=np.int8)
    block = 128
    for b0 in range(0, k, block):
        b1 = min(b0 + block, k)
        w_blk = wp[:, b0:b1].copy()
        u_blk = u[b0:b1, b0:b1]
        e_blk = np.zeros((n, b1 - b0), dtype=np.float64)
        for j in range(b1 - b0):
            col = w_blk[:, j]
            q_col = np.clip(np.rint(col / step), lo_q, hi_q)
            qp[:, b0 + j] = q_col.astype(np.int8)
            err = (col - q_col * step) / u_blk[j, j]
            e_blk[:, j] = err
            if j + 1 < b1 - b0:
                w_blk[:, j + 1 :] -= err[:, None] * u_blk[j, j + 1 :][None, :]
        if b1 < k:
            wp[:, b1:] -= e_blk @ u[b0:b1, b1:]
    inv_perm = np.argsort(perm)
    return np.ascontiguousarray(qp[:, inv_perm], dtype=np.int8), step


def _fold_prefix(
    q: np.ndarray,
    step: np.ndarray,
    range_lo: float,
    range_hi: float,
    bias: Optional[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    s_act = np.float32((np.float32(range_hi) - np.float32(range_lo)) / np.float32(255.0) + _STEP_EPS)
    zp = -128.0 - float(np.float32(range_lo)) / float(s_act)
    exact = step.astype(np.float32) * s_act
    row_sums = q.astype(np.int64).sum(axis=1).astype(np.float64)
    b64 = np.zeros(q.shape[0], dtype=np.float64) if bias is None else bias.astype(np.float64)
    s_out = _r15(exact)
    b_out = _r15((b64 - exact.astype(np.float64) * zp * row_sums).astype(np.float32))
    return s_out, b_out


def _pack_m1a_weight_section(q: np.ndarray, s_out: np.ndarray, b_out: np.ndarray) -> bytes:
    n, k = q.shape
    kw = max(k, 9) if k < 64 else ((k + 63) // 64) * 64
    nq = ((n + 15) // 16) * 16
    s_pad = np.zeros(nq, dtype="<f4")
    s_pad[:n] = s_out.astype("<f4")
    b_pad = np.full(nq, _PAD_BIAS, dtype="<f4")
    b_pad[:n] = b_out.astype("<f4")

    parts = [s_pad.tobytes(), b_pad.tobytes()]
    q_pad = np.zeros((nq, kw), dtype=np.int8)
    q_pad[:n, :k] = q
    for g in range((nq + 63) // 64):
        c0 = g * 64
        lanes = min(64, nq - c0)
        tile = np.ascontiguousarray(q_pad[c0 : c0 + lanes, :].T, dtype=np.int8)  # [kw, lanes]
        parts.append(tile.view(np.uint8).tobytes())
    return b"".join(parts)


def _read_dxnn_header(path: Path) -> tuple[dict[str, Any], int]:
    raw = path.read_bytes()
    if len(raw) < 32 or raw[:4] != b"DXNN":
        raise RuntimeError(f"dx-packed-linear: {path} is not a valid DXNN v9 file")
    hdr_len = struct.unpack_from("<Q", raw, 8)[0]
    header = json.loads(raw[32 : 32 + hdr_len].decode("utf-8"))
    return header, int(header["payload_offset"])


def _patch_dxnn_weight(path: Path, new_weight: bytes) -> None:
    raw = bytearray(path.read_bytes())
    header, payload_off = _read_dxnn_header(path)
    npu_graphs = header["data"]["compiled_data"]["M1A_4K"]
    if len(npu_graphs) != 1:
        raise RuntimeError(f"dx-packed-linear: expected 1 NPU graph, found {len(npu_graphs)}")
    gname = next(iter(npu_graphs))
    wdesc = npu_graphs[gname]["weight"]
    off, sz = int(wdesc["offset"]), int(wdesc["size"])
    if len(new_weight) != sz:
        raise RuntimeError(f"dx-packed-linear: weight section size mismatch ({len(new_weight)} vs {sz} B)")
    raw[payload_off + off : payload_off + off + sz] = new_weight
    path.write_bytes(raw)


def _dxnn_io_names(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    header, payload_off = _read_dxnn_header(path)
    npu_graphs = header["data"]["compiled_data"]["M1A_4K"]
    gname = next(iter(npu_graphs))
    info_desc = npu_graphs[gname]["rmap_info"]
    off, sz = int(info_desc["offset"]), int(info_desc["size"])
    info = json.loads(raw[payload_off + off : payload_off + off + sz].decode("utf-8"))
    return str(info["inputs"][0]["name"]), str(info["outputs"][0]["name"])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class PackedLinear:
    """A compiled DXNN v9 linear layer (`y = x @ W^T + b`) produced by `prepare_weight`."""

    def __init__(
        self,
        dxnn_path: Path,
        in_features: int,
        out_features: int,
        bits: int,
        quant: str,
        weight_fp32: np.ndarray,
        bias_fp32: Optional[np.ndarray],
        report: dict[str, Any],
        dxcc_bin: str,
        temp_dir: Optional[tempfile.TemporaryDirectory] = None,
    ):
        self.dxnn_path = Path(dxnn_path)
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.quant = quant
        self.weight_fp32 = weight_fp32
        self.bias_fp32 = bias_fp32
        self.report = report
        self.dxcc_bin = dxcc_bin
        self._temp_dir = temp_dir

    @property
    def file_bytes(self) -> int:
        return self.dxnn_path.stat().st_size

    def validate(self) -> bool:
        """Validate this compiled DXNN v9 file with `dxcc validate`."""
        return validate(self.dxnn_path, dxcc_bin=self.dxcc_bin)

    def inspect(self) -> dict[str, Any]:
        """Inspect sections, command count, and checksum status via `dxcc inspect`."""
        return inspect(self.dxnn_path, dxcc_bin=self.dxcc_bin)

    def deallocate(self) -> None:
        """Remove temporary compilation artifacts owned by this object."""
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> "PackedLinear":
        return self

    def __exit__(self, *_exc) -> None:
        self.deallocate()


def prepare_weight(
    weight: Union["torch.Tensor", np.ndarray],
    bias: Optional[Union["torch.Tensor", np.ndarray]] = None,
    *,
    bits: int = 8,
    quant: str = "mse",
    calib: Optional[Union["torch.Tensor", np.ndarray]] = None,
    act: str = "minmax",
    compact_prefetch: bool = True,
    out_path: Optional[Union[str, Path]] = None,
    dxcc_bin: Optional[Union[str, Path]] = None,
) -> PackedLinear:
    """Compile `weight` `[out_features, in_features]` and optional `bias` `[out_features]` to a DXNN v9 graph.

    Uses the built-in pure-Python ONNX `Gemm` emitter (no `onnx` dependency), `dxcc compile --weights <quant>`,
    and for `bits` in `(6, 4, 2)` quantizes onto the signed `bits`-bit grid and packs via
    `dxcc pack --bits <bits> --compact-prefetch`. Runs `dxcc validate` before returning.
    """
    if bits not in _BITS:
        raise ValueError(f"dx-packed-linear: bits={bits!r}, expected one of {_BITS}")
    if quant not in _QUANTS:
        raise ValueError(f"dx-packed-linear: quant={quant!r}, expected one of {_QUANTS}")

    w = _as_numpy_f32(weight)
    if w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] <= 0:
        raise ValueError(f"dx-packed-linear: weight must be 2D [out, in], got {tuple(w.shape)}")
    if not np.isfinite(w).all():
        raise ValueError("dx-packed-linear: weight contains non-finite values")
    out_features, in_features = w.shape

    b = None
    if bias is not None:
        b = _as_numpy_f32(bias)
        if b.ndim != 1 or b.shape[0] != out_features:
            raise ValueError(f"dx-packed-linear: bias must have shape [{out_features}], got {tuple(b.shape)}")
        if not np.isfinite(b).all():
            raise ValueError("dx-packed-linear: bias contains non-finite values")

    if bits < 8:
        kw = max(in_features, 9) if in_features < 64 else ((in_features + 63) // 64) * 64
        if out_features % 64 != 0:
            raise ValueError(
                f"dx-packed-linear: packed {bits}-bit weights require out_features divisible by 64, got {out_features}"
            )
        if (kw * bits) % 8 != 0:
            raise ValueError(
                f"dx-packed-linear: packed {bits}-bit tiles require aligned in_features (multiple of 64), got {in_features}"
            )

    if calib is None:
        rng = np.random.default_rng(0)
        n_cal = max(32, min(256, in_features))
        cal = rng.uniform(-1.0, 1.0, size=(n_cal, in_features)).astype(np.float32)
        cal[0, 0] = -1.0
        cal[0, -1] = 1.0
    else:
        cal = _as_numpy_f32(calib)
        if cal.ndim != 2 or cal.shape[0] == 0 or cal.shape[1] != in_features:
            raise ValueError(
                f"dx-packed-linear: calib must have shape [samples, {in_features}], got {tuple(cal.shape)}"
            )
        if not np.isfinite(cal).all():
            raise ValueError("dx-packed-linear: calib contains non-finite values")

    dxcc = _find_dxcc(dxcc_bin)
    temp_dir = tempfile.TemporaryDirectory(prefix="dx_packed_linear_")
    work = Path(temp_dir.name)
    try:
        onnx_path = work / "layer.onnx"
        calib_path = work / "calib.npy"
        report_path = work / "report.json"
        i8_path = work / "layer_i8.dxnn"
        final_path = Path(out_path).resolve() if out_path is not None else (work / f"layer_w{bits}.dxnn")
        final_path.parent.mkdir(parents=True, exist_ok=True)

        onnx_path.write_bytes(build_gemm_onnx(w, b))
        np.save(calib_path, cal)

        compile_out = final_path if bits == 8 else i8_path
        _run_cmd(
            [
                dxcc,
                "compile",
                str(onnx_path),
                "--calib",
                str(calib_path),
                "--weights",
                quant,
                "--act",
                act,
                "--report",
                str(report_path),
                "-o",
                str(compile_out),
            ]
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))

        if bits < 8:
            q_narrow, step_narrow = _quantize_narrow(w, cal, bits, quant)
            lo, hi = float(report["range"][0]), float(report["range"][1])
            s_out, b_out = _fold_prefix(q_narrow, step_narrow, lo, hi, b)
            _patch_dxnn_weight(i8_path, _pack_m1a_weight_section(q_narrow, s_out, b_out))
            pack_report = work / "pack_report.json"
            pack_cmd = [dxcc, "pack", str(i8_path), str(final_path), "--bits", str(bits), "--report", str(pack_report)]
            if compact_prefetch:
                pack_cmd.append("--compact-prefetch")
            _run_cmd(pack_cmd)
            report["pack"] = json.loads(pack_report.read_text(encoding="utf-8"))

        _run_cmd([dxcc, "validate", str(final_path)])
        report["bits"] = bits
        report["quant"] = quant

        owned_temp = temp_dir if out_path is None else None
        if out_path is not None:
            temp_dir.cleanup()
        return PackedLinear(
            dxnn_path=final_path,
            in_features=in_features,
            out_features=out_features,
            bits=bits,
            quant=quant,
            weight_fp32=w.copy(),
            bias_fp32=None if b is None else b.copy(),
            report=report,
            dxcc_bin=dxcc,
            temp_dir=owned_temp,
        )
    except Exception:
        temp_dir.cleanup()
        raise


def validate(
    target: Union[PackedLinear, str, Path],
    *,
    dxcc_bin: Optional[Union[str, Path]] = None,
) -> bool:
    """Validate a DXNN v9 file with `dxcc validate`. Returns True on exit 0, False otherwise."""
    path = target.dxnn_path if isinstance(target, PackedLinear) else Path(target)
    dxcc = _find_dxcc(dxcc_bin or (target.dxcc_bin if isinstance(target, PackedLinear) else None))
    proc = subprocess.run([dxcc, "validate", str(path)], capture_output=True, text=True)
    return proc.returncode == 0


def inspect(
    target: Union[PackedLinear, str, Path],
    *,
    dxcc_bin: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Inspect a DXNN v9 file via `dxcc inspect` and its container header."""
    path = target.dxnn_path if isinstance(target, PackedLinear) else Path(target)
    dxcc = _find_dxcc(dxcc_bin or (target.dxcc_bin if isinstance(target, PackedLinear) else None))
    proc = _run_cmd([dxcc, "inspect", str(path)])
    header, _ = _read_dxnn_header(path)
    m_cmd = re.search(r":\s+(\d+)\s+commands,\s+checksums\s+(\w+)", proc.stdout)
    npu_graphs = header.get("data", {}).get("compiled_data", {}).get("M1A_4K", {})
    weight_bytes = sum(int(g.get("weight", {}).get("size", 0)) for g in npu_graphs.values())
    return {
        "path": str(path),
        "file_bytes": path.stat().st_size,
        "hw_config": header.get("hw_config", {}),
        "payload_size": int(header.get("payload_size", 0)),
        "weight_bytes": weight_bytes,
        "commands": int(m_cmd.group(1)) if m_cmd else 0,
        "checksums_ok": (m_cmd.group(2).lower() == "ok") if m_cmd else False,
        "raw_output": proc.stdout,
    }


def _run_device(dxnn_path: Path, x2d: np.ndarray, out_features: int) -> np.ndarray:
    in_name, out_name = _dxnn_io_names(dxnn_path)
    dx_open = _import_dx_open()
    if dx_open is not None:
        rt = dx_open.Runtime(str(dxnn_path))
        rows = []
        for i in range(x2d.shape[0]):
            out = rt.run({in_name: np.ascontiguousarray(x2d[i], dtype="<f4")})
            rows.append(np.frombuffer(out[out_name], dtype="<f4").copy()[:out_features])
        return np.stack(rows, axis=0)

    rt_bin = _find_dx_open_rt()
    if rt_bin is None:
        raise RuntimeError("dx-packed-linear: neither `dx_open` nor `dx_open_rt` is available for device execution")
    with tempfile.TemporaryDirectory(prefix="dx_packed_linear_rt_") as tmp:
        in_dir = Path(tmp) / "in"
        out_dir = Path(tmp) / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        for i in range(x2d.shape[0]):
            np.ascontiguousarray(x2d[i], dtype="<f4").tofile(in_dir / f"{in_name}_{i}.bin")
        _run_cmd([rt_bin, "--run", str(dxnn_path), str(in_dir), str(out_dir), str(x2d.shape[0])])
        rows = [
            np.fromfile(out_dir / f"{out_name}_{i}.bin", dtype="<f4")[:out_features]
            for i in range(x2d.shape[0])
        ]
        return np.stack(rows, axis=0)


def linear(
    x: "torch.Tensor",
    weight: PackedLinear,
    *,
    backend: str = "auto",
    device: str = "/dev/dxrt0",
) -> "torch.Tensor":
    """Execute `y = x @ W^T + b` on DX-M1 (`backend="device"`) or host INT8/FP24 simulation (`backend="sim"`).

    `x` has shape `[..., in_features]`. With `backend="auto"`, dispatches to `/dev/dxrt0` when present
    and falls back to `dxcc sim` otherwise. Returns float32 `[..., out_features]`.
    """
    if backend not in _BACKENDS:
        raise ValueError(f"dx-packed-linear: backend={backend!r}, expected one of {_BACKENDS}")
    if x.ndim < 1 or x.shape[-1] != weight.in_features:
        raise ValueError(
            f"dx-packed-linear: x shape {tuple(x.shape)} does not match in_features={weight.in_features}"
        )

    torch = _torch()
    lead = tuple(x.shape[:-1])
    x_np = _as_numpy_f32(x).reshape(-1, weight.in_features)

    use_device = backend == "device" or (backend == "auto" and has_device(device))
    if use_device:
        if not os.path.exists(device):
            raise RuntimeError(f"dx-packed-linear: device {device} not found")
        y_np = _run_device(weight.dxnn_path, x_np, weight.out_features)
    else:
        with tempfile.TemporaryDirectory(prefix="dx_packed_linear_sim_") as tmp:
            in_npy = Path(tmp) / "x.npy"
            out_npy = Path(tmp) / "y.npy"
            np.save(in_npy, x_np)
            _run_cmd([weight.dxcc_bin, "sim", str(weight.dxnn_path), "--input", str(in_npy), "-o", str(out_npy)])
            y_np = np.load(out_npy).astype(np.float32)

    return torch.from_numpy(np.ascontiguousarray(y_np.reshape(*lead, weight.out_features), dtype=np.float32))


def reference(x: "torch.Tensor", weight: PackedLinear) -> "torch.Tensor":
    """Float64 reference of `y = x @ W^T + b` using the unquantized source weights."""
    if x.ndim < 1 or x.shape[-1] != weight.in_features:
        raise ValueError(
            f"dx-packed-linear: x shape {tuple(x.shape)} does not match in_features={weight.in_features}"
        )
    torch = _torch()
    w64 = torch.from_numpy(weight.weight_fp32.astype(np.float64))
    y = x.detach().cpu().double() @ w64.t()
    if weight.bias_fp32 is not None:
        y = y + torch.from_numpy(weight.bias_fp32.astype(np.float64))
    return y
