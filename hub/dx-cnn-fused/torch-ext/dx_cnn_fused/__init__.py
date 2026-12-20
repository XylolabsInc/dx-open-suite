# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""dx-cnn-fused: SRAM-resident INT8 CNN compiler and runner wrapping `dxcc cnn` for DEEPX DX-M1.

Compiles static-shape ONNX CNN models (Conv, ReLU/Clip/SiLU/Sigmoid/LeakyReLU/HardSwish, residual
Add, MaxPool/AveragePool/GAP, Concat/Split, nearest Resize) into a single DXNN v9 graph via
`dxcc cnn` (`--calib`, `--rgb`, `--resident`/`--no-resident`, `--calib-method`). Validates every
compiled graph with `dxcc validate` and executes on DX-M1 (`/dev/dxrt0` via `dx_open` or
`dx_open_rt`) or bit-exact host emulation (`dxcc cnn --emulate`), with float reference evaluation
via `dxcc cnn --float-out`.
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
    "CompiledCnn",
    "compile_onnx",
    "has_device",
    "inspect",
    "reference",
    "run",
    "validate",
]

_BACKENDS = ("auto", "device", "emulate")
_CALIB_RE = re.compile(r"^(?:minmax|mse|p\d+(?:\.\d+)?)$")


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
        "dx-cnn-fused: `dxcc` binary not found. Install dx-open-suite (`./scripts/install.sh`) "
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
        raise RuntimeError(f"dx-cnn-fused: command failed ({proc.returncode}): {' '.join(cmd)}\n{msg}")
    return proc


def _as_numpy_f32(t) -> np.ndarray:
    if isinstance(t, np.ndarray):
        return np.ascontiguousarray(t, dtype=np.float32)
    return np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype=np.float32)


def _format_rgb(rgb: Optional[Union[str, tuple[tuple[float, float, float], tuple[float, float, float]]]]) -> Optional[str]:
    if rgb is None:
        return None
    if isinstance(rgb, str):
        parts = rgb.split(":")
        if len(parts) != 2:
            raise ValueError(f"dx-cnn-fused: rgb must be 'm0,m1,m2:s0,s1,s2', got {rgb!r}")
        for part in parts:
            vals = [float(v) for v in part.split(",")]
            if len(vals) != 3 or not all(np.isfinite(vals)):
                raise ValueError(f"dx-cnn-fused: invalid rgb triplet in {rgb!r}")
        return rgb
    if isinstance(rgb, (tuple, list)) and len(rgb) == 2:
        mean, std = rgb
        if len(mean) != 3 or len(std) != 3:
            raise ValueError("dx-cnn-fused: rgb tuple must be ((m0, m1, m2), (s0, s1, s2))")
        m_str = ",".join(f"{float(v):g}" for v in mean)
        s_str = ",".join(f"{float(v):g}" for v in std)
        return f"{m_str}:{s_str}"
    raise ValueError(f"dx-cnn-fused: unsupported rgb spec {rgb!r}")


def _read_dxnn_header(path: Path) -> tuple[dict[str, Any], int]:
    raw = path.read_bytes()
    if len(raw) < 32 or raw[:4] != b"DXNN":
        raise RuntimeError(f"dx-cnn-fused: {path} is not a valid DXNN v9 file")
    hdr_len = struct.unpack_from("<Q", raw, 8)[0]
    header = json.loads(raw[32 : 32 + hdr_len].decode("utf-8"))
    return header, int(header["payload_offset"])


def _read_rmap_info(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    header, payload_off = _read_dxnn_header(path)
    npu_graphs = header["data"]["compiled_data"]["M1A_4K"]
    gname = next(iter(npu_graphs))
    info_desc = npu_graphs[gname]["rmap_info"]
    off, sz = int(info_desc["offset"]), int(info_desc["size"])
    return json.loads(raw[payload_off + off : payload_off + off + sz].decode("utf-8"))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class CompiledCnn:
    """A compiled DXNN v9 INT8 CNN graph produced by `compile_onnx`."""

    def __init__(
        self,
        dxnn_path: Path,
        onnx_path: Path,
        calib_path: Path,
        input_name: str,
        output_name: str,
        input_shape: tuple[int, ...],
        output_shape: tuple[int, ...],
        rgb: Optional[str],
        rgb_formatter: bool,
        resident: bool,
        calib_method: str,
        dxcc_bin: str,
        temp_dir: Optional[tempfile.TemporaryDirectory] = None,
    ):
        self.dxnn_path = Path(dxnn_path)
        self.onnx_path = Path(onnx_path)
        self.calib_path = Path(calib_path)
        self.input_name = input_name
        self.output_name = output_name
        self.input_shape = input_shape
        self.output_shape = output_shape
        self.rgb = rgb
        self.rgb_formatter = rgb_formatter
        self.resident = resident
        self.calib_method = calib_method
        self.dxcc_bin = dxcc_bin
        self._temp_dir = temp_dir

    @property
    def file_bytes(self) -> int:
        return self.dxnn_path.stat().st_size

    def validate(self) -> bool:
        """Validate this compiled DXNN v9 file with `dxcc validate`."""
        return validate(self.dxnn_path, dxcc_bin=self.dxcc_bin)

    def inspect(self) -> dict[str, Any]:
        """Inspect sections, command count, shapes, and checksum status via `dxcc inspect`."""
        return inspect(self.dxnn_path, dxcc_bin=self.dxcc_bin)

    def deallocate(self) -> None:
        """Remove temporary compilation artifacts owned by this object."""
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> "CompiledCnn":
        return self

    def __exit__(self, *_exc) -> None:
        self.deallocate()


def _base_cnn_cmd(
    dxcc: str,
    onnx_path: Path,
    calib_path: Path,
    out_path: Path,
    *,
    rgb: Optional[str],
    rgb_formatter: bool,
    resident: bool,
    calib_method: str,
) -> list[str]:
    cmd = [
        dxcc,
        "cnn",
        str(onnx_path),
        "--calib",
        str(calib_path),
        "--calib-method",
        calib_method,
        "-o",
        str(out_path),
    ]
    if rgb is not None:
        cmd.extend(["--rgb", rgb])
        if rgb_formatter:
            cmd.append("--rgb-formatter")
    if resident:
        cmd.append("--resident")
    else:
        cmd.append("--no-resident")
    return cmd


def compile_onnx(
    onnx_path: Union[str, Path],
    calib: Union[str, Path, "torch.Tensor", np.ndarray],
    *,
    rgb: Optional[Union[str, tuple[tuple[float, float, float], tuple[float, float, float]]]] = None,
    rgb_formatter: bool = False,
    resident: bool = True,
    calib_method: str = "minmax",
    out_path: Optional[Union[str, Path]] = None,
    dxcc_bin: Optional[Union[str, Path]] = None,
) -> CompiledCnn:
    """Compile an ONNX CNN to an INT8 DXNN v9 graph via `dxcc cnn` and validate with `dxcc validate`.

    `calib` is a path to a float32 `.npy` file or a 4D `[N, C, H, W]` tensor/array of normalized
    calibration images. When `rgb` is set (`"m0,m1,m2:s0,s1,s2"` or `(mean, std)`), the compiled
    graph folds normalization into the stem and accepts uint8 HWC `[N, H, W, 3]` RGB images.
    `resident=True` keeps intermediate feature maps in PE SRAM (`--resident`); `resident=False`
    stores them to DRAM (`--no-resident`).
    """
    onnx_file = Path(onnx_path).resolve()
    if not onnx_file.is_file():
        raise FileNotFoundError(f"dx-cnn-fused: ONNX model not found: {onnx_file}")
    if not _CALIB_RE.match(calib_method):
        raise ValueError(
            f"dx-cnn-fused: calib_method={calib_method!r}, expected 'minmax', 'mse', or 'p<percentile>'"
        )
    rgb_str = _format_rgb(rgb)
    if rgb_formatter and rgb_str is None:
        raise ValueError("dx-cnn-fused: rgb_formatter=True requires rgb to be set")

    dxcc = _find_dxcc(dxcc_bin)
    temp_dir = tempfile.TemporaryDirectory(prefix="dx_cnn_fused_")
    work = Path(temp_dir.name)
    try:
        if isinstance(calib, (str, Path)):
            calib_src = Path(calib).resolve()
            if not calib_src.is_file():
                raise FileNotFoundError(f"dx-cnn-fused: calibration file not found: {calib_src}")
            calib_arr = np.load(calib_src)
            if calib_arr.ndim != 4 or calib_arr.shape[0] == 0:
                raise ValueError(f"dx-cnn-fused: calib must be 4D [N, C, H, W], got {tuple(calib_arr.shape)}")
            calib_file = work / "calib.npy"
            np.save(calib_file, np.ascontiguousarray(calib_arr, dtype=np.float32))
        else:
            calib_arr = _as_numpy_f32(calib)
            if calib_arr.ndim != 4 or calib_arr.shape[0] == 0:
                raise ValueError(f"dx-cnn-fused: calib must be 4D [N, C, H, W], got {tuple(calib_arr.shape)}")
            if not np.isfinite(calib_arr).all():
                raise ValueError("dx-cnn-fused: calib contains non-finite values")
            calib_file = work / "calib.npy"
            np.save(calib_file, calib_arr)

        final_path = Path(out_path).resolve() if out_path is not None else (work / f"{onnx_file.stem}.dxnn")
        final_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = _base_cnn_cmd(
            dxcc,
            onnx_file,
            calib_file,
            final_path,
            rgb=rgb_str,
            rgb_formatter=rgb_formatter,
            resident=resident,
            calib_method=calib_method,
        )
        _run_cmd(cmd)
        _run_cmd([dxcc, "validate", str(final_path)])

        info = _read_rmap_info(final_path)
        inp = info["inputs"][0]
        out = info["outputs"][0]
        in_shape = tuple(int(v) for v in inp["shape"])
        out_shape = tuple(int(v) for v in out["shape"])

        return CompiledCnn(
            dxnn_path=final_path,
            onnx_path=onnx_file,
            calib_path=calib_file,
            input_name=str(inp["name"]),
            output_name=str(out["name"]),
            input_shape=in_shape,
            output_shape=out_shape,
            rgb=rgb_str,
            rgb_formatter=rgb_formatter,
            resident=resident,
            calib_method=calib_method,
            dxcc_bin=dxcc,
            temp_dir=temp_dir,
        )
    except Exception:
        temp_dir.cleanup()
        raise


def validate(
    target: Union[CompiledCnn, str, Path],
    *,
    dxcc_bin: Optional[Union[str, Path]] = None,
) -> bool:
    """Validate a DXNN v9 file with `dxcc validate`. Returns True on exit 0, False otherwise."""
    path = target.dxnn_path if isinstance(target, CompiledCnn) else Path(target)
    dxcc = _find_dxcc(dxcc_bin or (target.dxcc_bin if isinstance(target, CompiledCnn) else None))
    proc = subprocess.run([dxcc, "validate", str(path)], capture_output=True, text=True)
    return proc.returncode == 0


def inspect(
    target: Union[CompiledCnn, str, Path],
    *,
    dxcc_bin: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Inspect a compiled CNN DXNN v9 file via `dxcc inspect` and its container metadata."""
    path = target.dxnn_path if isinstance(target, CompiledCnn) else Path(target)
    dxcc = _find_dxcc(dxcc_bin or (target.dxcc_bin if isinstance(target, CompiledCnn) else None))
    proc = _run_cmd([dxcc, "inspect", str(path)])
    header, _ = _read_dxnn_header(path)
    info = _read_rmap_info(path)
    m_cmd = re.search(r":\s+(\d+)\s+commands,\s+checksums\s+(\w+)", proc.stdout)
    npu_graphs = header.get("data", {}).get("compiled_data", {}).get("M1A_4K", {})
    weight_bytes = sum(int(g.get("weight", {}).get("size", 0)) for g in npu_graphs.values())
    output_region = next((int(m["size"]) for m in info.get("memory", []) if m.get("name") == "OUTPUT"), 0)
    return {
        "path": str(path),
        "file_bytes": path.stat().st_size,
        "hw_config": header.get("hw_config", {}),
        "payload_size": int(header.get("payload_size", 0)),
        "weight_bytes": weight_bytes,
        "output_region_bytes": output_region,
        "commands": int(m_cmd.group(1)) if m_cmd else 0,
        "checksums_ok": (m_cmd.group(2).lower() == "ok") if m_cmd else False,
        "inputs": [{"name": t["name"], "shape": t["shape"]} for t in info.get("inputs", [])],
        "outputs": [{"name": t["name"], "shape": t["shape"]} for t in info.get("outputs", [])],
        "raw_output": proc.stdout,
    }


def _normalize_batch(x: Union["torch.Tensor", np.ndarray], cnn: CompiledCnn) -> tuple[bool, np.ndarray]:
    expected_tail = cnn.input_shape[1:]
    arr = x if isinstance(x, np.ndarray) else x.detach().cpu().numpy()
    if arr.ndim == len(expected_tail) and tuple(arr.shape) == expected_tail:
        return True, np.ascontiguousarray(arr[None, ...])
    if arr.ndim == len(cnn.input_shape) and tuple(arr.shape[1:]) == expected_tail and arr.shape[0] > 0:
        return False, np.ascontiguousarray(arr)
    raise ValueError(
        f"dx-cnn-fused: input shape {tuple(arr.shape)} does not match expected [N, {', '.join(map(str, expected_tail))}]"
    )


def _run_device(cnn: CompiledCnn, batch: np.ndarray) -> np.ndarray:
    out_tail = cnn.output_shape[1:]
    out_elems = int(np.prod(out_tail))
    in_dtype = np.uint8 if cnn.rgb is not None else np.dtype("<f4")
    frames = np.ascontiguousarray(batch, dtype=in_dtype)

    dx_open = _import_dx_open()
    if dx_open is not None:
        rt = dx_open.Runtime(str(cnn.dxnn_path))
        outs = []
        for i in range(frames.shape[0]):
            res = rt.run({cnn.input_name: np.ascontiguousarray(frames[i])})
            outs.append(np.frombuffer(res[cnn.output_name], dtype="<f4").copy()[:out_elems].reshape(out_tail))
        return np.stack(outs, axis=0)

    rt_bin = _find_dx_open_rt()
    if rt_bin is None:
        raise RuntimeError("dx-cnn-fused: neither `dx_open` nor `dx_open_rt` is available for device execution")
    with tempfile.TemporaryDirectory(prefix="dx_cnn_fused_rt_") as tmp:
        in_dir, out_dir = Path(tmp) / "in", Path(tmp) / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        for i in range(frames.shape[0]):
            np.ascontiguousarray(frames[i]).tofile(in_dir / f"{cnn.input_name}_{i}.bin")
        _run_cmd([rt_bin, "--run", str(cnn.dxnn_path), str(in_dir), str(out_dir), str(frames.shape[0])])
        return np.stack(
            [
                np.fromfile(out_dir / f"{cnn.output_name}_{i}.bin", dtype="<f4")[:out_elems].reshape(out_tail)
                for i in range(frames.shape[0])
            ],
            axis=0,
        )


def _run_emulate(cnn: CompiledCnn, batch: np.ndarray, *, want_float: bool = False) -> tuple[np.ndarray, Optional[np.ndarray]]:
    with tempfile.TemporaryDirectory(prefix="dx_cnn_fused_emu_") as tmp:
        work = Path(tmp)
        in_npy = work / "inputs.npy"
        emu_npy = work / "emu.npy"
        flt_npy = work / "float.npy"
        dxnn_tmp = work / "model.dxnn"
        # dxcc's .npy parser accepts float32, float64, or int8; RGB byte values pass as float32 0..255.
        np.save(in_npy, np.ascontiguousarray(batch, dtype=np.float32))
        cmd = _base_cnn_cmd(
            cnn.dxcc_bin,
            cnn.onnx_path,
            cnn.calib_path,
            dxnn_tmp,
            rgb=cnn.rgb,
            rgb_formatter=cnn.rgb_formatter,
            resident=cnn.resident,
            calib_method=cnn.calib_method,
        )
        cmd.extend(["--emulate", str(in_npy), "--emu-out", str(emu_npy)])
        if want_float:
            cmd.extend(["--float-out", str(flt_npy)])
        _run_cmd(cmd)
        emu = np.load(emu_npy).astype(np.float32)
        flt = np.load(flt_npy).astype(np.float32) if want_float else None
        return emu, flt


def run(
    x: Union["torch.Tensor", np.ndarray],
    cnn: CompiledCnn,
    *,
    backend: str = "auto",
    device: str = "/dev/dxrt0",
) -> "torch.Tensor":
    """Run a compiled CNN on DX-M1 (`backend="device"`) or host INT8/FP24 emulation (`backend="emulate"`).

    For standard models, `x` has float32 shape `[N, C, H, W]` (or `[C, H, W]`). For `--rgb` models,
    `x` has uint8 or float32 shape `[N, H, W, 3]` (or `[H, W, 3]`) with values in `0..255`.
    Returns a float32 tensor with the graph's output shape.
    """
    if backend not in _BACKENDS:
        raise ValueError(f"dx-cnn-fused: backend={backend!r}, expected one of {_BACKENDS}")
    torch = _torch()
    squeeze, batch = _normalize_batch(x, cnn)
    use_device = backend == "device" or (backend == "auto" and has_device(device))
    if use_device:
        if not os.path.exists(device):
            raise RuntimeError(f"dx-cnn-fused: device {device} not found")
        out = _run_device(cnn, batch)
    else:
        out, _ = _run_emulate(cnn, batch, want_float=False)
    if squeeze:
        out = out[0]
    return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))


def reference(
    x: Union["torch.Tensor", np.ndarray],
    cnn: CompiledCnn,
) -> "torch.Tensor":
    """Float32 ONNX reference evaluated by `dxcc cnn --float-out` on the same inputs."""
    torch = _torch()
    squeeze, batch = _normalize_batch(x, cnn)
    _, flt = _run_emulate(cnn, batch, want_float=True)
    assert flt is not None
    if squeeze:
        flt = flt[0]
    return torch.from_numpy(np.ascontiguousarray(flt, dtype=np.float32))
