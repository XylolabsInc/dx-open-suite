# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""dx-fused-ffn: fused two-plane gated SwiGLU FFN compiled via `dxcc ffn2` for DEEPX DX-M1.

Compiles `y = W_down (SiLU(W_gate x + b_gate) * (W_up x + b_up)) + b_down` into a single DXNN v9
graph with two-plane INT8 activations (`y_hi + y_lo / k`), a fitted 16-segment FP24 SiLU table,
and 8-, 6-, 4-, or 2-bit packed weights (`--device-split` for decode or `--prefill-seq` for
batched prefill). Validates every compiled graph with `dxcc validate`, executes on DX-M1
(`/dev/dxrt0` via `dx_open` or `dx_open_rt`), `dxcc-sim`, or the exact FP24 host emulator, and
provides a float64 `reference()`.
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
    "CompiledFfn",
    "fused_ffn",
    "has_device",
    "inspect",
    "prepare_ffn",
    "reference",
    "validate",
]

_BITS = (8, 6, 4, 2)
_QUANTS = ("rtn", "mse", "gptq")
_SILU_FITS = ("uniform", "data")
_BACKENDS = ("auto", "device", "sim", "emulate")


def _torch():
    import torch as _t

    return _t


def _find_dxcc(dxcc_bin: Optional[Union[str, Path]] = None) -> str:
    for c in (
        str(dxcc_bin) if dxcc_bin is not None else None,
        os.environ.get("DXCC_BIN"),
        os.environ.get("DXCC"),
        shutil.which("dxcc"),
        str(Path.home() / ".local" / "bin" / "dxcc"),
    ):
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        "dx-fused-ffn: `dxcc` binary not found. Install dx-open-suite (`./scripts/install.sh`) "
        "or set DXCC_BIN=/path/to/dxcc."
    )


def _find_dxcc_sim(dxcc_bin: Optional[str] = None) -> Optional[str]:
    sibling = str(Path(dxcc_bin).with_name("dxcc-sim")) if dxcc_bin else None
    for c in (
        os.environ.get("DXCC_SIM"),
        shutil.which("dxcc-sim"),
        sibling,
        str(Path.home() / ".local" / "bin" / "dxcc-sim"),
    ):
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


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
        raise RuntimeError(f"dx-fused-ffn: command failed ({proc.returncode}): {' '.join(cmd)}\n{msg}")
    return proc


def _as_numpy_f32(t) -> np.ndarray:
    if isinstance(t, np.ndarray):
        return np.ascontiguousarray(t, dtype=np.float32)
    return np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype=np.float32)


# ---------------------------------------------------------------------------
# FP24 arithmetic and SiLU PWL fitting (matching compiler/tools/llm/ffn2.py)
# ---------------------------------------------------------------------------


def _t15(x: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(x, np.float32).view(np.uint32) & np.uint32(0xFFFFFF00)).view(np.float32)


def _r15(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + np.uint64(0x7F) + ((u >> np.uint64(8)) & np.uint64(1))) & np.uint64(0xFFFFFF00)
    return u.astype(np.uint32).view(np.float32)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def _minimax_line(a: float, b: float, n: int = 600) -> tuple[float, float, float]:
    xs = np.linspace(a, b, n)
    f = _silu(xs)
    ref = [0, n // 2, n - 1]
    m = c = err = 0.0
    for _ in range(60):
        x_ref = xs[ref]
        mat = np.stack([x_ref, np.ones(3), np.array([1.0, -1.0, 1.0])], 1)
        m, c, _ = np.linalg.solve(mat, f[ref])
        e = f - (m * xs + c)
        j = int(np.argmax(np.abs(e)))
        err = float(np.abs(e[j]))
        if j in ref:
            break
        runs: list[int] = []
        for q in sorted(ref + [j]):
            if runs and np.sign(e[q]) == np.sign(e[runs[-1]]):
                if abs(e[q]) > abs(e[runs[-1]]):
                    runs[-1] = q
            else:
                runs.append(q)
        if len(runs) < 3:
            break
        i = runs.index(j)
        start = min(max(i - 1, 0), len(runs) - 3)
        ref = runs[start : start + 3]
    return float(m), float(c), err


def _fit_silu(segments: int = 14) -> tuple[np.ndarray, float]:
    def left(eps: float) -> float:
        lo, hi = -40.0, -1.28
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if abs(float(_silu(np.float64(mid)))) <= eps else (lo, mid)
        return lo

    def right(eps: float) -> float:
        lo, hi = 1.28, 40.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if abs(float(_silu(np.float64(mid))) - mid) <= eps else (mid, hi)
        return hi

    def greedy(eps: float) -> tuple[list[float], list[tuple[float, float]]]:
        a, c = left(eps), right(eps)
        ends, lines = [a], []
        while a < c and len(lines) <= segments:
            lo, hi = a, c
            if _minimax_line(a, c)[2] <= eps:
                lo = c
            else:
                for _ in range(40):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if _minimax_line(a, mid)[2] <= eps else (lo, mid)
            lines.append(_minimax_line(a, lo)[:2])
            ends.append(lo)
            a = lo
        return ends, lines

    lo, hi = 1e-5, 0.05
    for _ in range(30):
        mid = (lo * hi) ** 0.5
        ends, lines = greedy(mid)
        lo, hi = (lo, mid) if len(lines) <= segments else (mid, hi)
    ends, lines = greedy(hi)
    while len(lines) < segments:
        i = int(np.argmax(np.diff(ends)))
        mid = (ends[i] + ends[i + 1]) / 2
        ends.insert(i + 1, mid)
        lines[i : i + 1] = [_minimax_line(ends[i], mid)[:2], _minimax_line(mid, ends[i + 2])[:2]]
    slope = [0.0] + [m for m, _ in lines] + [1.0]
    icpt = [0.0] + [c for _, c in lines] + [0.0]
    table = _t15(np.concatenate([ends, slope, icpt]).astype(np.float32))
    return table, hi


def _fit_silu_data(g: np.ndarray, w: np.ndarray, start: np.ndarray, sweeps: int = 12) -> np.ndarray:
    order = np.argsort(g)
    g = g[order].astype(np.float64)
    w = w[order].astype(np.float64)
    sv = _silu(g)
    cum = [np.concatenate([[0.0], np.cumsum(v)]) for v in (w, w * g, w * g * g, w * sv, w * g * sv, w * sv * sv)]

    def moments(lo: float, hi: float):
        i, j = np.searchsorted(g, [lo, hi], side="left")
        return [c[j] - c[i] for c in cum], int(j - i)

    def line(lo: float, hi: float) -> tuple[float, float, float]:
        (s0, sg, sgg, ss, sgs, sss), n = moments(lo, hi)
        if n < 32 or s0 <= 0:
            m, c, _ = _minimax_line(lo, hi)
        else:
            det = sgg * s0 - sg * sg
            if det > 1e-30:
                m = (sgs * s0 - sg * ss) / det
                c = (sgg * ss - sg * sgs) / det
            else:
                m, c, _ = _minimax_line(lo, hi)
        sse = sss - 2 * (m * sgs + c * ss) + m * m * sgg + 2 * m * c * sg + c * c * s0
        return float(m), float(c), max(float(sse), 0.0)

    def outer(lo: float, hi: float, slope: float) -> float:
        (s0, sg, sgg, ss, sgs, sss), _ = moments(lo, hi)
        return max(float(sss - 2 * slope * sgs + slope * slope * sgg), 0.0)

    b = [float(v) for v in start[:15]]
    lo_all, hi_all = float(g[0]) - 1.0, float(g[-1]) + 1.0

    def cost(i: int, v: float) -> float:
        bb = b[:]
        bb[i] = v
        left = outer(-np.inf, bb[0], 0.0) if i == 0 else line(bb[i - 1], bb[i])[2]
        right = outer(bb[14], np.inf, 1.0) if i == 14 else line(bb[i], bb[i + 1])[2]
        return left + right

    ratio = (5.0**0.5 - 1.0) / 2.0
    for _ in range(sweeps):
        for i in range(15):
            lo = b[i - 1] if i > 0 else min(lo_all, b[0] - 1.0)
            hi = b[i + 1] if i < 14 else max(hi_all, b[14] + 1.0)
            x0, x1 = lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo)
            c1, c2 = x1 - ratio * (x1 - x0), x0 + ratio * (x1 - x0)
            f1, f2 = cost(i, c1), cost(i, c2)
            for _ in range(30):
                if f1 < f2:
                    x1, c2, f2 = c2, c1, f1
                    c1 = x1 - ratio * (x1 - x0)
                    f1 = cost(i, c1)
                else:
                    x0, c1, f1 = c1, c2, f2
                    c2 = x0 + ratio * (x1 - x0)
                    f2 = cost(i, c2)
            v = (x0 + x1) / 2.0
            if cost(i, v) < cost(i, b[i]):
                b[i] = v
    lines = [line(b[i], b[i + 1])[:2] for i in range(14)]
    slope = [0.0] + [m for m, _ in lines] + [1.0]
    icpt = [0.0] + [c for _, c in lines] + [0.0]
    return _t15(np.concatenate([b, slope, icpt]).astype(np.float32))


def _pwl(x: np.ndarray, table: np.ndarray) -> np.ndarray:
    br, sl, ic = table[:15], table[15:31], table[31:47]
    seg = np.searchsorted(br, x, side="right")
    return _r15(_r15(sl[seg] * x) + ic[seg])


# ---------------------------------------------------------------------------
# Weight quantization on signed 8/6/4/2-bit grids (matching tools/llm/wq.py)
# ---------------------------------------------------------------------------


def _grid(bits: int) -> tuple[int, int]:
    if bits == 8:
        return (-127, 127)
    half = 1 << (bits - 1)
    return (-half, half - 1)


def _quantize_rows(w: np.ndarray, xcal: np.ndarray, bits: int, quant: str) -> tuple[np.ndarray, np.ndarray]:
    lo_q, hi_q = _grid(bits)
    w64 = w.astype(np.float64)
    n, k = w64.shape
    amax = np.maximum(np.abs(w64).max(axis=1), 1e-12)
    if quant == "rtn":
        s = amax / hi_q
        q = np.clip(np.rint(w64 / s[:, None]), lo_q, hi_q).astype(np.int8)
        return q, s

    x64 = xcal.astype(np.float64)
    h = (x64.T @ x64) / max(len(x64), 1)
    hd = np.maximum(np.diag(h), 1e-12)
    low = 0.80 if bits == 8 else (0.60 if bits == 6 else 0.45)
    steps = 32
    best_s = amax / hi_q
    best_e = np.full(n, np.inf, dtype=np.float64)
    for i in range(steps + 1):
        s = amax * (1.0 - (1.0 - low) * i / steps) / hi_q
        q_try = np.clip(np.rint(w64 / s[:, None]), lo_q, hi_q) * s[:, None]
        e = (((w64 - q_try) ** 2) * hd[None, :]).sum(axis=1)
        m = e < best_e
        best_s = np.where(m, s, best_s)
        best_e = np.where(m, e, best_e)

    if quant == "mse":
        q = np.clip(np.rint(w64 / best_s[:, None]), lo_q, hi_q).astype(np.int8)
        return q, best_s

    wm = w64.copy()
    dead = np.diag(h) == 0.0
    if dead.any():
        h[dead, dead] = 1.0
        wm[:, dead] = 0.0
    perm = np.argsort(-np.diag(h), kind="stable")
    hp = h[np.ix_(perm, perm)]
    wp = wm[:, perm].copy()
    hp[np.arange(k), np.arange(k)] += 0.01 * max(float(np.diag(hp).mean()), 1e-12)
    l1 = np.linalg.cholesky(hp)
    l1_inv = np.linalg.inv(l1)
    u = np.linalg.cholesky(l1_inv.T @ l1_inv).T
    qp = np.zeros((n, k), dtype=np.int8)
    block = 128
    for b0 in range(0, k, block):
        b1 = min(b0 + block, k)
        w_blk = wp[:, b0:b1].copy()
        u_blk = u[b0:b1, b0:b1]
        e_blk = np.zeros((n, b1 - b0), dtype=np.float64)
        for j in range(b1 - b0):
            col = w_blk[:, j]
            q_col = np.clip(np.rint(col / best_s), lo_q, hi_q)
            qp[:, b0 + j] = q_col.astype(np.int8)
            err = (col - q_col * best_s) / u_blk[j, j]
            e_blk[:, j] = err
            if j + 1 < b1 - b0:
                w_blk[:, j + 1 :] -= err[:, None] * u_blk[j, j + 1 :][None, :]
        if b1 < k:
            wp[:, b1:] -= e_blk @ u[b0:b1, b1:]
    return np.ascontiguousarray(qp[:, np.argsort(perm)], dtype=np.int8), best_s


# ---------------------------------------------------------------------------
# Bit-exact FP24 host emulator & DXNN container helpers
# ---------------------------------------------------------------------------


def _split_host(x: np.ndarray, inv_x: float, k: float) -> np.ndarray:
    x32 = x.astype(np.float32)
    qh = np.clip(np.rint(x32 * np.float32(inv_x)), -127, 127).astype(np.float32)
    xh = qh / np.float32(inv_x)
    return np.concatenate([xh, np.float32(k) * (x32 - xh)], axis=1).astype(np.float32)


def _host_planes(x: np.ndarray, inv_x: float, k: float) -> tuple[np.ndarray, np.ndarray]:
    xs = _r15(_t15(x) * np.float32(inv_x))
    q_hi = np.clip(np.rint(xs), -128, 127)
    q_lo = np.clip(np.rint(_r15(np.float32(k) * _r15(xs - q_hi))), -128, 127)
    return q_hi, q_lo


def _fp24_linear(q_in: np.ndarray, q_w: np.ndarray, s: np.ndarray, b: Optional[np.ndarray] = None) -> np.ndarray:
    acc = _r15((q_in.astype(np.float64) @ q_w.T.astype(np.float64)).astype(np.float32))
    y = _r15(_t15(s)[None, :] * acc)
    return y if b is None else _r15(y + _t15(b)[None, :])


def _emulate_ffn(x: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    k = np.float32(params["k"])
    inv_x = np.float32(params["inv_x"])
    q13, s13 = params["q13"], params["s13"]
    q2, s2 = params["q2"], params["s2"]
    b13, b2 = params.get("b13"), params.get("b2")
    silu_table = params["silu"]
    f = q13.shape[0] // 2
    d = x.shape[1]

    if params.get("prefill_seq") is not None:
        qx = np.clip(np.rint(_r15(_t15(x) * inv_x)), -128, 127)
        gu = _fp24_linear(qx, q13, s13, b13)
        g, u = gu[:, :f], gu[:, f:]
        p = _r15(_pwl(g, silu_table) * u)
        if params.get("two_plane_down"):
            ph = np.clip(np.rint(p), -128, 127)
            pl = np.clip(np.rint(_r15(k * _r15(p - ph))), -128, 127)
            b2_plane = None if b2 is None else (b2 / (1.0 + 1.0 / float(k))).astype(np.float32)
            y_hi = _fp24_linear(ph, q2, s2, b2_plane)
            y_lo = _fp24_linear(pl, q2, s2, b2_plane)
            return _r15(y_hi + _r15(y_lo * np.float32(1.0 / float(k))))
        pq = np.clip(np.rint(p), -128, 127)
        return _fp24_linear(pq, q2, s2, b2)

    if params.get("device_split"):
        q_hi, q_lo = _host_planes(x, float(inv_x), float(k))
    else:
        xin = np.clip(np.rint(_r15(_t15(_split_host(x, float(inv_x), float(k))) * inv_x)), -128, 127)
        q_hi, q_lo = xin[:, :d], xin[:, d:]
    gu_hi = _fp24_linear(q_hi, q13, s13, b13)
    gu_lo = _fp24_linear(q_lo, q13, s13, b13)
    gu = _r15(gu_hi + _r15(gu_lo * np.float32(1.0 / float(k))))
    g, u = gu[:, :f], gu[:, f:]
    p = _r15(_pwl(g, silu_table) * u)
    ph = np.clip(np.rint(p), -128, 127)
    pl = np.clip(np.rint(_r15(k * _r15(p - ph))), -128, 127)
    y_hi = _fp24_linear(ph, q2, s2, b2)
    y_lo = _fp24_linear(pl, q2, s2, b2)
    return _r15(y_hi + _r15(y_lo * np.float32(1.0 / float(k))))


def _read_dxnn_header(path: Path) -> tuple[dict[str, Any], int]:
    raw = path.read_bytes()
    if len(raw) < 32 or raw[:4] != b"DXNN":
        raise RuntimeError(f"dx-fused-ffn: {path} is not a valid DXNN v9 file")
    hdr_len = struct.unpack_from("<Q", raw, 8)[0]
    header = json.loads(raw[32 : 32 + hdr_len].decode("utf-8"))
    return header, int(header["payload_offset"])


def _dxnn_io_names(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    header, payload_off = _read_dxnn_header(path)
    npu_graphs = header["data"]["compiled_data"]["M1A_4K"]
    gname = next(iter(npu_graphs))
    info_desc = npu_graphs[gname]["rmap_info"]
    off, sz = int(info_desc["offset"]), int(info_desc["size"])
    info = json.loads(raw[payload_off + off : payload_off + off + sz].decode("utf-8"))
    return str(info["inputs"][0]["name"]), str(info["outputs"][0]["name"])


def _parse_bits(bits: Union[int, tuple[int, int]]) -> tuple[int, int]:
    if isinstance(bits, int):
        if bits not in _BITS:
            raise ValueError(f"dx-fused-ffn: bits={bits!r}, expected one of {_BITS}")
        return bits, bits
    if isinstance(bits, (tuple, list)) and len(bits) == 2:
        b1, b2 = int(bits[0]), int(bits[1])
        if b1 not in _BITS or b2 not in _BITS:
            raise ValueError(f"dx-fused-ffn: bits={(b1, b2)!r}, each width must be one of {_BITS}")
        return b1, b2
    raise ValueError(f"dx-fused-ffn: bits={bits!r}, expected int or (b_gate_up, b_down)")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class CompiledFfn:
    """A compiled DXNN v9 fused SwiGLU FFN block produced by `prepare_ffn`."""

    def __init__(
        self,
        dxnn_path: Path,
        hidden_size: int,
        intermediate_size: int,
        bits: tuple[int, int],
        device_split: bool,
        prefill_seq: Optional[int],
        two_plane_down: bool,
        weights_fp32: dict[str, Optional[np.ndarray]],
        emu_params: dict[str, Any],
        dxcc_bin: str,
        dxcc_sim_bin: Optional[str],
        temp_dir: Optional[tempfile.TemporaryDirectory] = None,
    ):
        self.dxnn_path = Path(dxnn_path)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.bits = bits
        self.device_split = device_split
        self.prefill_seq = prefill_seq
        self.two_plane_down = two_plane_down
        self._weights_fp32 = weights_fp32
        self._emu_params = emu_params
        self.dxcc_bin = dxcc_bin
        self.dxcc_sim_bin = dxcc_sim_bin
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

    def __enter__(self) -> "CompiledFfn":
        return self

    def __exit__(self, *_exc) -> None:
        self.deallocate()


def prepare_ffn(
    w_gate: Union["torch.Tensor", np.ndarray],
    w_up: Union["torch.Tensor", np.ndarray],
    w_down: Union["torch.Tensor", np.ndarray],
    *,
    b_gate: Optional[Union["torch.Tensor", np.ndarray]] = None,
    b_up: Optional[Union["torch.Tensor", np.ndarray]] = None,
    b_down: Optional[Union["torch.Tensor", np.ndarray]] = None,
    bits: Union[int, tuple[int, int]] = 8,
    quant: str = "mse",
    calib: Optional[Union["torch.Tensor", np.ndarray]] = None,
    device_split: bool = True,
    prefill_seq: Optional[int] = None,
    two_plane_down: bool = False,
    silu_fit: str = "data",
    headroom: float = 2.0,
    k: float = 256.0,
    compact_ops: bool = False,
    out_path: Optional[Union[str, Path]] = None,
    dxcc_bin: Optional[Union[str, Path]] = None,
) -> CompiledFfn:
    """Compile a fused SwiGLU FFN `W_down (SiLU(W_gate x) * W_up x)` to DXNN v9 via `dxcc ffn2`.

    `w_gate` and `w_up` have shape `[F, D]`; `w_down` has shape `[D, F]` with `D` and `F` multiples
    of 64. Supports `bits` in `8, 6, 4, 2` (scalar or `(b_gate_up, b_down)`), decode mode
    (`device_split=True|False`), and batched prefill (`prefill_seq=1..128`, or `1..64` with
    `two_plane_down=True`). Runs `dxcc validate` before returning.
    """
    b1, b2 = _parse_bits(bits)
    if quant not in _QUANTS:
        raise ValueError(f"dx-fused-ffn: quant={quant!r}, expected one of {_QUANTS}")
    if silu_fit not in _SILU_FITS:
        raise ValueError(f"dx-fused-ffn: silu_fit={silu_fit!r}, expected one of {_SILU_FITS}")
    if headroom <= 0 or not np.isfinite(headroom):
        raise ValueError(f"dx-fused-ffn: headroom must be positive finite, got {headroom}")
    if k <= 0 or not np.isfinite(k):
        raise ValueError(f"dx-fused-ffn: k must be positive finite, got {k}")

    wg = _as_numpy_f32(w_gate)
    wu = _as_numpy_f32(w_up)
    wd = _as_numpy_f32(w_down)
    if wg.ndim != 2 or wu.ndim != 2 or wd.ndim != 2:
        raise ValueError("dx-fused-ffn: w_gate, w_up, and w_down must be 2D matrices")
    f, d = wg.shape
    if wu.shape != (f, d) or wd.shape != (d, f):
        raise ValueError(
            f"dx-fused-ffn: expected w_gate/w_up [F, D]={(f, d)} and w_down [D, F]={(d, f)}, "
            f"got w_up={wu.shape}, w_down={wd.shape}"
        )
    if d < 64 or d > 32768 or d % 64 != 0 or f < 64 or f > 32736 or f % 64 != 0:
        raise ValueError(f"dx-fused-ffn: D={d} and F={f} must be multiples of 64 (D<=32768, F<=32736)")
    if not (np.isfinite(wg).all() and np.isfinite(wu).all() and np.isfinite(wd).all()):
        raise ValueError("dx-fused-ffn: weights contain non-finite values")

    if prefill_seq is not None:
        max_seq = 64 if two_plane_down else 128
        if not (1 <= prefill_seq <= max_seq):
            raise ValueError(f"dx-fused-ffn: prefill_seq={prefill_seq} must be in 1..={max_seq}")
        if d > 12288 or f > 12288:
            raise ValueError(f"dx-fused-ffn: prefill_seq requires D<=12288 and F<=12288, got D={d}, F={f}")

    bg = None if b_gate is None else _as_numpy_f32(b_gate)
    bu = None if b_up is None else _as_numpy_f32(b_up)
    bd = None if b_down is None else _as_numpy_f32(b_down)
    if bg is not None and bg.shape != (f,):
        raise ValueError(f"dx-fused-ffn: b_gate shape {bg.shape} != ({f},)")
    if bu is not None and bu.shape != (f,):
        raise ValueError(f"dx-fused-ffn: b_up shape {bu.shape} != ({f},)")
    if bd is not None and bd.shape != (d,):
        raise ValueError(f"dx-fused-ffn: b_down shape {bd.shape} != ({d},)")

    if calib is None:
        rng = np.random.default_rng(0)
        n_cal = max(64, min(256, d))
        xcal = (rng.standard_normal((n_cal, d)) * 0.5).astype(np.float32)
    else:
        xcal = _as_numpy_f32(calib)
        if xcal.ndim != 2 or xcal.shape[0] == 0 or xcal.shape[1] != d:
            raise ValueError(f"dx-fused-ffn: calib must have shape [samples, {d}], got {tuple(xcal.shape)}")
        if not np.isfinite(xcal).all():
            raise ValueError("dx-fused-ffn: calib contains non-finite values")

    w13 = np.concatenate([wg, wu], axis=0)
    gu_fp = xcal.astype(np.float64) @ w13.T.astype(np.float64)
    if bg is not None:
        gu_fp[:, :f] += bg.astype(np.float64)
    if bu is not None:
        gu_fp[:, f:] += bu.astype(np.float64)
    pcal_fp = _silu(gu_fp[:, :f]) * gu_fp[:, f:]

    r_x = max(float(np.abs(xcal).max()), 1e-6) * headroom
    r_p = max(float(np.abs(pcal_fp).max()), 1e-6) * headroom
    inv_x = float(_r15(np.array([127.0 / r_x], dtype=np.float32))[0])
    inv_p = float(_r15(np.array([127.0 / r_p], dtype=np.float32))[0])

    q13, sw13 = _quantize_rows(w13, xcal, b1, quant)
    gu_q = xcal.astype(np.float64) @ (q13.astype(np.float64) * sw13[:, None]).T
    if bg is not None:
        gu_q[:, :f] += bg.astype(np.float64)
    if bu is not None:
        gu_q[:, f:] += bu.astype(np.float64)
    pcal_q = (_silu(gu_q[:, :f]) * gu_q[:, f:]).astype(np.float32)
    q2, sw2 = _quantize_rows(wd, pcal_q, b2, quant)

    s13 = (sw13 / inv_x).astype(np.float64)
    s13[f:] *= inv_p
    s2 = (sw2 / inv_p).astype(np.float64)

    table, _ = _fit_silu()
    if silu_fit == "data":
        g_vals = gu_fp[:, :f].ravel()
        w_vals = (gu_fp[:, f:] ** 2).ravel()
        w_sum = float(w_vals.sum())
        if w_sum > 0:
            gx = np.linspace(-16.0, 16.0, 20001)
            wx = np.full(gx.shape, 0.1 * w_sum / len(gx))
            table = _fit_silu_data(np.concatenate([g_vals, gx]), np.concatenate([w_vals, wx]), table)

    b13_stored = None
    if bg is not None or bu is not None:
        b13_raw = np.concatenate(
            [
                np.zeros(f, dtype=np.float64) if bg is None else bg.astype(np.float64),
                (np.zeros(f, dtype=np.float64) if bu is None else bu.astype(np.float64)) * inv_p,
            ]
        )
        scale_b = 1.0 if prefill_seq is not None else (k / (k + 1.0))
        b13_stored = (b13_raw * scale_b).astype(np.float32)

    b2_stored = None
    if bd is not None:
        scale_b2 = 1.0 if prefill_seq is not None else (k / (k + 1.0))
        b2_stored = (bd.astype(np.float64) * scale_b2).astype(np.float32)

    dxcc = _find_dxcc(dxcc_bin)
    dxcc_sim = _find_dxcc_sim(dxcc)
    temp_dir = tempfile.TemporaryDirectory(prefix="dx_fused_ffn_")
    work = Path(temp_dir.name)
    try:
        prep = work / "prep"
        prep.mkdir()
        np.save(prep / "q13.npy", q13)
        np.save(prep / "s13.npy", s13.astype(np.float32))
        np.save(prep / "q2.npy", q2)
        np.save(prep / "s2.npy", s2.astype(np.float32))
        np.save(prep / "silu.npy", table.astype(np.float32))
        if b13_stored is not None:
            np.save(prep / "b13.npy", b13_stored)
        if b2_stored is not None:
            np.save(prep / "b2.npy", b2_stored)

        cfg = {
            "k": float(k),
            "inv_x": inv_x,
            "inv_p": inv_p,
            "d": int(d),
            "f": int(f),
            "device_split": bool(device_split and prefill_seq is None),
            "down_split": 1,
        }
        (prep / "ffn2.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        final_path = Path(out_path).resolve() if out_path is not None else (work / f"ffn2_w{b1}_{b2}.dxnn")
        final_path.parent.mkdir(parents=True, exist_ok=True)
        raw_out = work / "ffn2_raw.dxnn" if (prefill_seq is not None and (b1 != 8 or b2 != 8)) else final_path

        cmd = [dxcc, "ffn2", str(prep), "-o", str(raw_out)]
        if prefill_seq is not None:
            cmd.extend(["--prefill-seq", str(prefill_seq)])
            if two_plane_down:
                cmd.append("--two-plane-down")
        else:
            if device_split:
                cmd.append("--device-split")
            cmd.extend(["--bits", f"{b1},{b2}"])
        if compact_ops:
            cmd.append("--compact-ops")
        _run_cmd(cmd)

        if prefill_seq is not None and (b1 != 8 or b2 != 8):
            pack_bits = str(b1) if b1 == b2 else "auto"
            _run_cmd([dxcc, "pack", str(raw_out), str(final_path), "--bits", pack_bits, "--compact-prefetch"])

        _run_cmd([dxcc, "validate", str(final_path)])

        emu_params = {
            "k": float(k),
            "inv_x": inv_x,
            "inv_p": inv_p,
            "q13": q13,
            "s13": s13.astype(np.float32),
            "q2": q2,
            "s2": s2.astype(np.float32),
            "b13": b13_stored,
            "b2": b2_stored,
            "silu": table.astype(np.float32),
            "device_split": bool(device_split and prefill_seq is None),
            "prefill_seq": prefill_seq,
            "two_plane_down": two_plane_down,
        }
        weights_fp32 = {
            "w_gate": wg.copy(),
            "w_up": wu.copy(),
            "w_down": wd.copy(),
            "b_gate": None if bg is None else bg.copy(),
            "b_up": None if bu is None else bu.copy(),
            "b_down": None if bd is None else bd.copy(),
        }
        owned_temp = temp_dir if out_path is None else None
        if out_path is not None:
            temp_dir.cleanup()
        return CompiledFfn(
            dxnn_path=final_path,
            hidden_size=d,
            intermediate_size=f,
            bits=(b1, b2),
            device_split=bool(device_split and prefill_seq is None),
            prefill_seq=prefill_seq,
            two_plane_down=two_plane_down,
            weights_fp32=weights_fp32,
            emu_params=emu_params,
            dxcc_bin=dxcc,
            dxcc_sim_bin=dxcc_sim,
            temp_dir=owned_temp,
        )
    except Exception:
        temp_dir.cleanup()
        raise


def validate(
    target: Union[CompiledFfn, str, Path],
    *,
    dxcc_bin: Optional[Union[str, Path]] = None,
) -> bool:
    """Validate a DXNN v9 file with `dxcc validate`. Returns True on exit 0, False otherwise."""
    path = target.dxnn_path if isinstance(target, CompiledFfn) else Path(target)
    dxcc = _find_dxcc(dxcc_bin or (target.dxcc_bin if isinstance(target, CompiledFfn) else None))
    proc = subprocess.run([dxcc, "validate", str(path)], capture_output=True, text=True)
    return proc.returncode == 0


def inspect(
    target: Union[CompiledFfn, str, Path],
    *,
    dxcc_bin: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Inspect sections, command count, and checksum status via `dxcc inspect`."""
    path = target.dxnn_path if isinstance(target, CompiledFfn) else Path(target)
    dxcc = _find_dxcc(dxcc_bin or (target.dxcc_bin if isinstance(target, CompiledFfn) else None))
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


def _run_device_frames(dxnn_path: Path, frames: np.ndarray, out_elems: int) -> np.ndarray:
    in_name, out_name = _dxnn_io_names(dxnn_path)
    dx_open = _import_dx_open()
    if dx_open is not None:
        rt = dx_open.Runtime(str(dxnn_path))
        outs = []
        for i in range(frames.shape[0]):
            res = rt.run({in_name: np.ascontiguousarray(frames[i], dtype="<f4")})
            outs.append(np.frombuffer(res[out_name], dtype="<f4").copy()[:out_elems])
        return np.stack(outs, axis=0)

    rt_bin = _find_dx_open_rt()
    if rt_bin is None:
        raise RuntimeError("dx-fused-ffn: neither `dx_open` nor `dx_open_rt` is available for device execution")
    with tempfile.TemporaryDirectory(prefix="dx_fused_ffn_rt_") as tmp:
        in_dir, out_dir = Path(tmp) / "in", Path(tmp) / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        for i in range(frames.shape[0]):
            np.ascontiguousarray(frames[i], dtype="<f4").tofile(in_dir / f"{in_name}_{i}.bin")
        _run_cmd([rt_bin, "--run", str(dxnn_path), str(in_dir), str(out_dir), str(frames.shape[0])])
        return np.stack(
            [np.fromfile(out_dir / f"{out_name}_{i}.bin", dtype="<f4")[:out_elems] for i in range(frames.shape[0])],
            axis=0,
        )


def _run_dxcc_sim_frames(sim_bin: str, dxnn_path: Path, frames: np.ndarray, out_elems: int) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="dx_fused_ffn_sim_") as tmp:
        in_bin = Path(tmp) / "in.bin"
        out_bin = Path(tmp) / "out.bin"
        np.ascontiguousarray(frames, dtype="<f4").tofile(in_bin)
        _run_cmd([sim_bin, "run", str(dxnn_path), str(in_bin), str(out_bin), "--frames", str(frames.shape[0])])
        raw = np.fromfile(out_bin, dtype="<f4")
        return raw.reshape(frames.shape[0], -1)[:, :out_elems].copy()


def fused_ffn(
    x: "torch.Tensor",
    ffn: CompiledFfn,
    *,
    backend: str = "auto",
    device: str = "/dev/dxrt0",
) -> "torch.Tensor":
    """Execute the fused SwiGLU FFN on DX-M1 (`backend="device"`), `dxcc-sim` (`backend="sim"`), or FP24 emulation.

    In decode mode (`prefill_seq=None`), `x` has shape `[..., D]`. In prefill mode (`prefill_seq=S`),
    `x` has shape `[..., S, D]`. Returns float32 with the same shape as `x`.
    """
    if backend not in _BACKENDS:
        raise ValueError(f"dx-fused-ffn: backend={backend!r}, expected one of {_BACKENDS}")
    if x.ndim < 1 or x.shape[-1] != ffn.hidden_size:
        raise ValueError(f"dx-fused-ffn: x shape {tuple(x.shape)} does not match hidden_size={ffn.hidden_size}")

    torch = _torch()
    d = ffn.hidden_size
    x_np = _as_numpy_f32(x)

    if ffn.prefill_seq is not None:
        seq = ffn.prefill_seq
        if x.ndim < 2 or x.shape[-2] != seq:
            raise ValueError(f"dx-fused-ffn: prefill_seq={seq} requires x shape [..., {seq}, {d}], got {tuple(x.shape)}")
        lead = tuple(x.shape[:-2])
        batches = x_np.reshape(-1, seq, d)
        # Logical graph I/O is [1, D, 1, S] -> transpose [B, S, D] to [B, D, S].
        frames = np.ascontiguousarray(batches.transpose(0, 2, 1)).reshape(batches.shape[0], d * seq)
        out_elems = d * seq
        mode = _select_backend(backend, device, ffn.dxcc_sim_bin)
        if mode == "device":
            raw = _run_device_frames(ffn.dxnn_path, frames, out_elems)
            y_np = raw.reshape(batches.shape[0], d, seq).transpose(0, 2, 1)
        elif mode == "sim":
            try:
                raw = _run_dxcc_sim_frames(ffn.dxcc_sim_bin, ffn.dxnn_path, frames, out_elems)  # type: ignore[arg-type]
                y_np = raw.reshape(batches.shape[0], d, seq).transpose(0, 2, 1)
            except RuntimeError:
                if backend == "sim":
                    raise
                y_np = _emulate_ffn(batches.reshape(-1, d), ffn._emu_params).reshape(batches.shape[0], seq, d)
        else:
            y_np = _emulate_ffn(batches.reshape(-1, d), ffn._emu_params).reshape(batches.shape[0], seq, d)
        return torch.from_numpy(np.ascontiguousarray(y_np.reshape(*lead, seq, d), dtype=np.float32))

    lead = tuple(x.shape[:-1])
    x2d = x_np.reshape(-1, d)
    frames = x2d if ffn.device_split else _split_host(x2d, ffn._emu_params["inv_x"], ffn._emu_params["k"])
    mode = _select_backend(backend, device, ffn.dxcc_sim_bin)
    if mode == "device":
        y_np = _run_device_frames(ffn.dxnn_path, frames, d)
    elif mode == "sim":
        try:
            y_np = _run_dxcc_sim_frames(ffn.dxcc_sim_bin, ffn.dxnn_path, frames, d)  # type: ignore[arg-type]
        except RuntimeError:
            if backend == "sim":
                raise
            y_np = _emulate_ffn(x2d, ffn._emu_params)
    else:
        y_np = _emulate_ffn(x2d, ffn._emu_params)
    return torch.from_numpy(np.ascontiguousarray(y_np.reshape(*lead, d), dtype=np.float32))


def _select_backend(backend: str, device: str, dxcc_sim_bin: Optional[str]) -> str:
    if backend == "device":
        if not os.path.exists(device):
            raise RuntimeError(f"dx-fused-ffn: device {device} not found")
        return "device"
    if backend == "sim":
        if dxcc_sim_bin is None:
            raise FileNotFoundError("dx-fused-ffn: `dxcc-sim` binary not found for backend='sim'")
        return "sim"
    if backend == "emulate":
        return "emulate"
    if has_device(device):
        return "device"
    if dxcc_sim_bin is not None:
        return "sim"
    return "emulate"


def reference(x: "torch.Tensor", ffn: CompiledFfn) -> "torch.Tensor":
    """Float64 reference of `W_down (SiLU(W_gate x + b_gate) * (W_up x + b_up)) + b_down`."""
    if x.ndim < 1 or x.shape[-1] != ffn.hidden_size:
        raise ValueError(f"dx-fused-ffn: x shape {tuple(x.shape)} does not match hidden_size={ffn.hidden_size}")
    torch = _torch()
    x64 = x.detach().cpu().double()
    wg = torch.from_numpy(ffn._weights_fp32["w_gate"].astype(np.float64))  # type: ignore[union-attr]
    wu = torch.from_numpy(ffn._weights_fp32["w_up"].astype(np.float64))  # type: ignore[union-attr]
    wd = torch.from_numpy(ffn._weights_fp32["w_down"].astype(np.float64))  # type: ignore[union-attr]
    g = x64 @ wg.t()
    u = x64 @ wu.t()
    if ffn._weights_fp32["b_gate"] is not None:
        g = g + torch.from_numpy(ffn._weights_fp32["b_gate"].astype(np.float64))
    if ffn._weights_fp32["b_up"] is not None:
        u = u + torch.from_numpy(ffn._weights_fp32["b_up"].astype(np.float64))
    y = (torch.nn.functional.silu(g) * u) @ wd.t()
    if ffn._weights_fp32["b_down"] is not None:
        y = y + torch.from_numpy(ffn._weights_fp32["b_down"].astype(np.float64))
    return y
