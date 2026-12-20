# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""dx-shortconv: fused LFM3 ShortConv operator compiled via `dxcc sconv` for DEEPX DX-M1.

Compiles the full ShortConv block (`in_proj -> [B, C, X]`, `bx = B * X`, causal depthwise conv
over `T - 1` history states plus `bx`, `z = C * conv`, `y = out_proj(z)`) into a single DXNN v9
graph with two-plane INT8 activations at both projections, FP32 conv taps, and 8-, 6-, 4-, or
2-bit packed weights. Validates every compiled graph with `dxcc validate` and executes on DX-M1
(`/dev/dxrt0` via `dx_open` or `dx_open_rt`), `dxcc-sim`, or the exact FP24 host emulator.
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
    "CompiledShortConv",
    "has_device",
    "inspect",
    "prepare_shortconv",
    "reference",
    "shortconv",
    "validate",
]

_BITS = (8, 6, 4, 2)
_QUANTS = ("rtn", "mse", "gptq")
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
        "dx-shortconv: `dxcc` binary not found. Install dx-open-suite (`./scripts/install.sh`) "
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
        raise RuntimeError(f"dx-shortconv: command failed ({proc.returncode}): {' '.join(cmd)}\n{msg}")
    return proc


def _as_numpy_f32(t) -> np.ndarray:
    if isinstance(t, np.ndarray):
        return np.ascontiguousarray(t, dtype=np.float32)
    return np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype=np.float32)


# ---------------------------------------------------------------------------
# FP24 arithmetic, quantization, and exact ShortConv host model
# ---------------------------------------------------------------------------


def _t15(x: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(x, np.float32).view(np.uint32) & np.uint32(0xFFFFFF00)).view(np.float32)


def _r15(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + np.uint64(0x7F) + ((u >> np.uint64(8)) & np.uint64(1))) & np.uint64(0xFFFFFF00)
    return u.astype(np.uint32).view(np.float32)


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


def _fp24_linear(q_in: np.ndarray, q_w: np.ndarray, s: np.ndarray) -> np.ndarray:
    acc = _r15((q_in.astype(np.float64) @ q_w.T.astype(np.float64)).astype(np.float32))
    return _r15(_t15(s)[None, :] * acc)


def _reference_np(
    x: np.ndarray,
    state: np.ndarray,
    w_in: np.ndarray,
    w_out: np.ndarray,
    kernel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = x.shape[1]
    taps = kernel.shape[1]
    bcx = x.astype(np.float64) @ w_in.T.astype(np.float64)
    b, c, xx = bcx[:, :d], bcx[:, d : 2 * d], bcx[:, 2 * d :]
    bx = b * xx
    hist = state.astype(np.float64).reshape(len(x), taps - 1, d)
    conv = (hist * kernel.T[None, : taps - 1].astype(np.float64)).sum(axis=1) + bx * kernel[:, taps - 1].astype(
        np.float64
    )
    z = c * conv
    y = z @ w_out.T.astype(np.float64)
    return y, bx, z


def _emulate_shortconv(x: np.ndarray, state: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    k = np.float32(params["k"])
    d = x.shape[1]
    taps = params["taps"]
    n_taps = taps.shape[0]
    xs = _r15(_t15(x) * np.float32(params["inv_x"]))
    q_hi = np.clip(np.rint(xs), -128, 127)
    q_lo = np.clip(np.rint(_r15(k * _r15(xs - q_hi))), -128, 127)
    hi = _fp24_linear(q_hi, params["qin"], params["sin"])
    lo = _fp24_linear(q_lo, params["qin"], params["sin"])
    bcx = _r15(hi + _r15(lo * np.float32(1.0 / float(k))))
    b, c, xx = bcx[:, :d], bcx[:, d : 2 * d], bcx[:, 2 * d :]
    bx = _r15(b * xx)

    st = _t15(state.reshape(len(x), n_taps - 1, d))
    prod = _r15(st * _t15(taps[None, : n_taps - 1]))
    rows = n_taps - 1
    half = rows // 2
    acc = [_r15(prod[:, i] + prod[:, half + i]) for i in range(half)]
    if rows % 2:
        acc.append(prod[:, 2 * half])
    acc.append(_r15(bx * _t15(taps[n_taps - 1])[None, :]))
    while len(acc) > 1:
        h = len(acc) // 2
        nxt = [_r15(acc[i] + acc[h + i]) for i in range(h)]
        if len(acc) % 2:
            nxt.append(acc[2 * h])
        acc = nxt
    conv = acc[0]

    z = _r15(c * conv)
    zh = np.clip(np.rint(z), -128, 127)
    zl = np.clip(np.rint(_r15(k * _r15(z - zh))), -128, 127)
    y_hi = _fp24_linear(zh, params["qout"], params["sout"])
    y_lo = _fp24_linear(zl, params["qout"], params["sout"])
    y = _r15(y_hi + _r15(y_lo * np.float32(1.0 / float(k))))
    return y, bx


def _read_dxnn_header(path: Path) -> tuple[dict[str, Any], int]:
    raw = path.read_bytes()
    if len(raw) < 32 or raw[:4] != b"DXNN":
        raise RuntimeError(f"dx-shortconv: {path} is not a valid DXNN v9 file")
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
            raise ValueError(f"dx-shortconv: bits={bits!r}, expected one of {_BITS}")
        return bits, bits
    if isinstance(bits, (tuple, list)) and len(bits) == 2:
        b1, b2 = int(bits[0]), int(bits[1])
        if b1 not in _BITS or b2 not in _BITS:
            raise ValueError(f"dx-shortconv: bits={(b1, b2)!r}, each width must be one of {_BITS}")
        return b1, b2
    raise ValueError(f"dx-shortconv: bits={bits!r}, expected int or (b_in, b_out)")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class CompiledShortConv:
    """A compiled DXNN v9 fused ShortConv operator produced by `prepare_shortconv`."""

    def __init__(
        self,
        dxnn_path: Path,
        hidden_size: int,
        n_taps: int,
        bits: tuple[int, int],
        weights_fp32: dict[str, np.ndarray],
        emu_params: dict[str, Any],
        dxcc_bin: str,
        dxcc_sim_bin: Optional[str],
        temp_dir: Optional[tempfile.TemporaryDirectory] = None,
    ):
        self.dxnn_path = Path(dxnn_path)
        self.hidden_size = hidden_size
        self.n_taps = n_taps
        self.bits = bits
        self._weights_fp32 = weights_fp32
        self._emu_params = emu_params
        self.dxcc_bin = dxcc_bin
        self.dxcc_sim_bin = dxcc_sim_bin
        self._temp_dir = temp_dir

    @property
    def history_len(self) -> int:
        return self.n_taps - 1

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

    def __enter__(self) -> "CompiledShortConv":
        return self

    def __exit__(self, *_exc) -> None:
        self.deallocate()


def prepare_shortconv(
    w_in: Union["torch.Tensor", np.ndarray],
    w_out: Union["torch.Tensor", np.ndarray],
    kernel: Union["torch.Tensor", np.ndarray],
    *,
    bits: Union[int, tuple[int, int]] = 8,
    quant: str = "mse",
    calib_x: Optional[Union["torch.Tensor", np.ndarray]] = None,
    calib_state: Optional[Union["torch.Tensor", np.ndarray]] = None,
    headroom: float = 2.0,
    k: float = 256.0,
    compact_ops: bool = False,
    compact_prefetch: bool = True,
    out_path: Optional[Union[str, Path]] = None,
    dxcc_bin: Optional[Union[str, Path]] = None,
) -> CompiledShortConv:
    """Compile an LFM3 ShortConv operator to DXNN v9 via `dxcc sconv`.

    `w_in` has shape `[3*D, D]` (rows stacked as B, C, X), `w_out` has shape `[D, D]`, and
    `kernel` has shape `[D, T]` with `T >= 3` taps and `D` a multiple of 64. Supports `bits` in
    `8, 6, 4, 2` (scalar or `(b_in, b_out)`). Writes `qin.npy`, `sin.npy`, `qout.npy`, `sout.npy`,
    `taps.npy`, and `sconv.json`, compiles with `dxcc sconv`, and runs `dxcc validate`.
    """
    b1, b2 = _parse_bits(bits)
    if quant not in _QUANTS:
        raise ValueError(f"dx-shortconv: quant={quant!r}, expected one of {_QUANTS}")
    if headroom <= 0 or not np.isfinite(headroom):
        raise ValueError(f"dx-shortconv: headroom must be positive finite, got {headroom}")
    if k <= 0 or not np.isfinite(k):
        raise ValueError(f"dx-shortconv: k must be positive finite, got {k}")

    wi = _as_numpy_f32(w_in)
    wo = _as_numpy_f32(w_out)
    kern = _as_numpy_f32(kernel)
    if wi.ndim != 2 or wo.ndim != 2 or kern.ndim != 2:
        raise ValueError("dx-shortconv: w_in [3D, D], w_out [D, D], and kernel [D, T] must be 2D")
    d = wi.shape[1]
    n_taps = kern.shape[1]
    if wi.shape != (3 * d, d) or wo.shape != (d, d) or kern.shape != (d, n_taps):
        raise ValueError(
            f"dx-shortconv: expected w_in [3D, D]={(3 * d, d)}, w_out [D, D]={(d, d)}, "
            f"kernel [D, T]={(d, n_taps)}; got {wi.shape}, {wo.shape}, {kern.shape}"
        )
    if d < 64 or d % 64 != 0:
        raise ValueError(f"dx-shortconv: hidden dimension D={d} must be a positive multiple of 64")
    if n_taps < 3:
        raise ValueError(f"dx-shortconv: kernel taps T={n_taps} must be at least 3")
    if not (np.isfinite(wi).all() and np.isfinite(wo).all() and np.isfinite(kern).all()):
        raise ValueError("dx-shortconv: weights or kernel contain non-finite values")

    rng = np.random.default_rng(0)
    if calib_x is None:
        n_cal = max(64, min(256, d))
        xcal = (rng.standard_normal((n_cal, d)) * 0.5).astype(np.float32)
    else:
        xcal = _as_numpy_f32(calib_x)
        if xcal.ndim != 2 or xcal.shape[0] == 0 or xcal.shape[1] != d:
            raise ValueError(f"dx-shortconv: calib_x must have shape [samples, {d}], got {tuple(xcal.shape)}")
        if not np.isfinite(xcal).all():
            raise ValueError("dx-shortconv: calib_x contains non-finite values")

    n_cal = xcal.shape[0]
    if calib_state is None:
        scal = (rng.standard_normal((n_cal, (n_taps - 1) * d)) * 0.25).astype(np.float32)
    else:
        sc_raw = _as_numpy_f32(calib_state)
        if sc_raw.shape == (n_cal, n_taps - 1, d):
            scal = sc_raw.reshape(n_cal, (n_taps - 1) * d)
        elif sc_raw.shape == (n_cal, (n_taps - 1) * d):
            scal = sc_raw
        else:
            raise ValueError(
                f"dx-shortconv: calib_state must have shape ({n_cal}, {n_taps - 1}, {d}) or "
                f"({n_cal}, {(n_taps - 1) * d}), got {tuple(sc_raw.shape)}"
            )
        if not np.isfinite(scal).all():
            raise ValueError("dx-shortconv: calib_state contains non-finite values")

    _, _, z_fp = _reference_np(xcal, scal, wi, wo, kern)
    r_x = max(float(np.abs(xcal).max()), 1e-6) * headroom
    r_z = max(float(np.abs(z_fp).max()), 1e-6) * headroom
    inv_x = float(_r15(np.array([127.0 / r_x], dtype=np.float32))[0])
    inv_z = float(_r15(np.array([127.0 / r_z], dtype=np.float32))[0])

    qin, sw_in = _quantize_rows(wi, xcal, b1, quant)
    wi_q = (qin.astype(np.float64) * sw_in[:, None]).astype(np.float32)
    _, _, z_q = _reference_np(xcal, scal, wi_q, wo, kern)
    qout, sw_out = _quantize_rows(wo, z_q.astype(np.float32), b2, quant)

    sin = (sw_in / inv_x).astype(np.float64)
    sin[d : 2 * d] *= inv_z
    sout = (sw_out / inv_z).astype(np.float64)
    taps = _r15(np.ascontiguousarray(kern.T, dtype=np.float32))  # [T, D]

    dxcc = _find_dxcc(dxcc_bin)
    dxcc_sim = _find_dxcc_sim(dxcc)
    temp_dir = tempfile.TemporaryDirectory(prefix="dx_shortconv_")
    work = Path(temp_dir.name)
    try:
        prep = work / "prep"
        prep.mkdir()
        np.save(prep / "qin.npy", qin)
        np.save(prep / "sin.npy", sin.astype(np.float32))
        np.save(prep / "qout.npy", qout)
        np.save(prep / "sout.npy", sout.astype(np.float32))
        np.save(prep / "taps.npy", taps.astype(np.float32))
        cfg = {
            "k": float(k),
            "inv_x": inv_x,
            "inv_z": inv_z,
            "d": int(d),
            "n_taps": int(n_taps),
        }
        (prep / "sconv.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        final_path = Path(out_path).resolve() if out_path is not None else (work / f"sconv_w{b1}_{b2}.dxnn")
        final_path.parent.mkdir(parents=True, exist_ok=True)
        need_compact_pack = compact_prefetch and (b1 != 8 or b2 != 8)
        sconv_out = work / "sconv_i8.dxnn" if need_compact_pack else final_path
        cmd = [dxcc, "sconv", str(prep), "-o", str(sconv_out)]
        if not need_compact_pack:
            cmd.extend(["--bits", f"{b1},{b2}"])
        if compact_ops:
            cmd.append("--compact-ops")
        _run_cmd(cmd)
        if need_compact_pack:
            pack_bits = str(b1) if b1 == b2 else "auto"
            _run_cmd([dxcc, "pack", str(sconv_out), str(final_path), "--bits", pack_bits, "--compact-prefetch"])
        _run_cmd([dxcc, "validate", str(final_path)])

        emu_params = {
            "k": float(k),
            "inv_x": inv_x,
            "inv_z": inv_z,
            "qin": qin,
            "sin": sin.astype(np.float32),
            "qout": qout,
            "sout": sout.astype(np.float32),
            "taps": taps.astype(np.float32),
        }
        weights_fp32 = {"w_in": wi.copy(), "w_out": wo.copy(), "kernel": kern.copy()}
        owned_temp = temp_dir if out_path is None else None
        if out_path is not None:
            temp_dir.cleanup()
        return CompiledShortConv(
            dxnn_path=final_path,
            hidden_size=d,
            n_taps=n_taps,
            bits=(b1, b2),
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
    target: Union[CompiledShortConv, str, Path],
    *,
    dxcc_bin: Optional[Union[str, Path]] = None,
) -> bool:
    """Validate a DXNN v9 file with `dxcc validate`. Returns True on exit 0, False otherwise."""
    path = target.dxnn_path if isinstance(target, CompiledShortConv) else Path(target)
    dxcc = _find_dxcc(dxcc_bin or (target.dxcc_bin if isinstance(target, CompiledShortConv) else None))
    proc = subprocess.run([dxcc, "validate", str(path)], capture_output=True, text=True)
    return proc.returncode == 0


def inspect(
    target: Union[CompiledShortConv, str, Path],
    *,
    dxcc_bin: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Inspect sections, command count, and checksum status via `dxcc inspect`."""
    path = target.dxnn_path if isinstance(target, CompiledShortConv) else Path(target)
    dxcc = _find_dxcc(dxcc_bin or (target.dxcc_bin if isinstance(target, CompiledShortConv) else None))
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


def _normalize_inputs(
    x: "torch.Tensor",
    state: Optional["torch.Tensor"],
    op: CompiledShortConv,
) -> tuple[tuple[int, ...], np.ndarray, np.ndarray]:
    if x.ndim < 1 or x.shape[-1] != op.hidden_size:
        raise ValueError(f"dx-shortconv: x shape {tuple(x.shape)} does not match hidden_size={op.hidden_size}")
    lead = tuple(x.shape[:-1])
    x2d = _as_numpy_f32(x).reshape(-1, op.hidden_size)
    rows = x2d.shape[0]
    hist_elems = op.history_len * op.hidden_size
    if state is None:
        s2d = np.zeros((rows, hist_elems), dtype=np.float32)
    else:
        s_np = _as_numpy_f32(state)
        if s_np.shape == (*lead, op.history_len, op.hidden_size) or s_np.shape == (*lead, hist_elems):
            s2d = s_np.reshape(rows, hist_elems)
        else:
            raise ValueError(
                f"dx-shortconv: state shape {tuple(s_np.shape)} must match "
                f"{(*lead, op.history_len, op.hidden_size)} or {(*lead, hist_elems)}"
            )
    return lead, x2d, s2d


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
        raise RuntimeError("dx-shortconv: neither `dx_open` nor `dx_open_rt` is available for device execution")
    with tempfile.TemporaryDirectory(prefix="dx_shortconv_rt_") as tmp:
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
    with tempfile.TemporaryDirectory(prefix="dx_shortconv_sim_") as tmp:
        in_bin = Path(tmp) / "in.bin"
        out_bin = Path(tmp) / "out.bin"
        np.ascontiguousarray(frames, dtype="<f4").tofile(in_bin)
        _run_cmd([sim_bin, "run", str(dxnn_path), str(in_bin), str(out_bin), "--frames", str(frames.shape[0])])
        raw = np.fromfile(out_bin, dtype="<f4")
        return raw.reshape(frames.shape[0], -1)[:, :out_elems].copy()


def _select_backend(backend: str, device: str, dxcc_sim_bin: Optional[str]) -> str:
    if backend == "device":
        if not os.path.exists(device):
            raise RuntimeError(f"dx-shortconv: device {device} not found")
        return "device"
    if backend == "sim":
        if dxcc_sim_bin is None:
            raise FileNotFoundError("dx-shortconv: `dxcc-sim` binary not found for backend='sim'")
        return "sim"
    if backend == "emulate":
        return "emulate"
    if has_device(device):
        return "device"
    if dxcc_sim_bin is not None:
        return "sim"
    return "emulate"


def shortconv(
    x: "torch.Tensor",
    state: Optional["torch.Tensor"],
    op: CompiledShortConv,
    *,
    backend: str = "auto",
    device: str = "/dev/dxrt0",
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Execute the fused ShortConv graph and return `(y, bx)`.

    `x` has shape `[..., D]`; `state` has shape `[..., T - 1, D]` or `[..., (T - 1) * D]` (or `None`
    for zeros). Returns `(y, bx)` as float32 tensors with shape `[..., D]`; append `bx` to the conv
    ring buffer for the next token.
    """
    if backend not in _BACKENDS:
        raise ValueError(f"dx-shortconv: backend={backend!r}, expected one of {_BACKENDS}")
    torch = _torch()
    d = op.hidden_size
    lead, x2d, s2d = _normalize_inputs(x, state, op)
    frames = np.concatenate([x2d, s2d], axis=1)
    mode = _select_backend(backend, device, op.dxcc_sim_bin)
    if mode == "device":
        out = _run_device_frames(op.dxnn_path, frames, 2 * d)
        y_np, bx_np = out[:, :d], out[:, d : 2 * d]
    elif mode == "sim":
        try:
            out = _run_dxcc_sim_frames(op.dxcc_sim_bin, op.dxnn_path, frames, 2 * d)  # type: ignore[arg-type]
            y_np, bx_np = out[:, :d], out[:, d : 2 * d]
        except RuntimeError:
            if backend == "sim":
                raise
            y_np, bx_np = _emulate_shortconv(x2d, s2d, op._emu_params)
    else:
        y_np, bx_np = _emulate_shortconv(x2d, s2d, op._emu_params)
    y_t = torch.from_numpy(np.ascontiguousarray(y_np.reshape(*lead, d), dtype=np.float32))
    bx_t = torch.from_numpy(np.ascontiguousarray(bx_np.reshape(*lead, d), dtype=np.float32))
    return y_t, bx_t


def reference(
    x: "torch.Tensor",
    state: Optional["torch.Tensor"],
    op: CompiledShortConv,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Float64 reference of ShortConv returning `(y, bx)`."""
    torch = _torch()
    d = op.hidden_size
    lead, x2d, s2d = _normalize_inputs(x, state, op)
    y64, bx64, _ = _reference_np(
        x2d,
        s2d,
        op._weights_fp32["w_in"],
        op._weights_fp32["w_out"],
        op._weights_fp32["kernel"],
    )
    return (
        torch.from_numpy(np.ascontiguousarray(y64.reshape(*lead, d), dtype=np.float64)),
        torch.from_numpy(np.ascontiguousarray(bx64.reshape(*lead, d), dtype=np.float64)),
    )
