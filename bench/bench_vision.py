#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Same-card DX-M1 vision benchmark: dx_open_rt vs stock DX-RT with exact output parity."""

from __future__ import annotations

import argparse
from array import array
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

try:
    from . import reference_rows
except ImportError:
    import reference_rows


CSV_FIELDS = [
    "model",
    "round",
    "order",
    "stack",
    "backend",
    "loops",
    "seconds",
    "mean_ms",
    "fps",
    "device_ms",
    "start_temp_c",
    "end_temp_c",
    "start_clock_mhz",
    "end_clock_mhz",
    "thermal_ok",
    "parity_files",
    "bit_exact",
    "max_abs_diff",
    "mean_abs_diff",
    "model_sha256",
]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_dxcli_status(text: str) -> tuple[float | None, int | None]:
    """Extract temperature (C) and NPU clock (MHz) from dxcli -s / dxrt-cli -s output."""
    temp_c = None
    clock_mhz = None
    temp_match = re.search(
        r"(?:temp(?:erature)?[^0-9\n]{0,20}|:\s*)(-?\d+(?:\.\d+)?)\s*(?:°?\s*C\b|degC\b)",
        text,
        re.IGNORECASE,
    )
    if temp_match:
        temp_c = float(temp_match.group(1))
    clk_match = re.search(
        r"(?:npu\s*clock|clock|freq(?:uency)?)[^0-9\n]{0,24}(\d+(?:\.\d+)?)\s*MHz\b",
        text,
        re.IGNORECASE,
    )
    if not clk_match:
        clk_match = re.search(r"(\d+(?:\.\d+)?)\s*MHz\b", text, re.IGNORECASE)
    if clk_match:
        clock_mhz = int(round(float(clk_match.group(1))))
    return temp_c, clock_mhz


def sample_dxcli(dxcli_bin: str | None) -> tuple[float | None, int | None]:
    """Read board temperature and clock via dxcli -s / dxrt-cli -s when present."""
    candidates = [dxcli_bin] if dxcli_bin else ["dxcli", "dxrt-cli"]
    for candidate in candidates:
        if not candidate:
            continue
        resolved = shutil.which(candidate) if not Path(candidate).is_file() else candidate
        if not resolved:
            continue
        proc = subprocess.run(
            [resolved, "-s"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return parse_dxcli_status(proc.stdout + "\n" + proc.stderr)
    return None, None


def evaluate_thermal_gate(
    start_temp: float | None,
    end_temp: float | None,
    end_clock: int | None,
    max_start_temp: float,
    max_end_temp: float,
    min_clock_mhz: int,
    skip_gate: bool,
) -> bool:
    if skip_gate:
        return True
    if start_temp is not None and start_temp > max_start_temp:
        return False
    if end_temp is not None and end_temp >= max_end_temp:
        return False
    if end_clock is not None and end_clock < min_clock_mhz:
        return False
    return True


def parse_dx_open_rt_bench(stdout: str) -> dict[str, float]:
    """Parse stdout from dx_open_rt --bench."""
    match = re.search(
        r"warmup=(\d+)\s+loops=(\d+)\s+mean_ms=([0-9.eE+-]+)\s+"
        r"fps=([0-9.eE+-]+)\s+device_ms=([0-9.eE+-]+)",
        stdout,
    )
    if not match:
        raise ValueError(f"could not parse dx_open_rt bench output: {stdout.strip()!r}")
    return {
        "warmup": float(match.group(1)),
        "loops": float(match.group(2)),
        "mean_ms": float(match.group(3)),
        "fps": float(match.group(4)),
        "device_ms": float(match.group(5)),
    }


def parse_dxrun_output(stdout: str) -> dict[str, float]:
    """Parse FPS and latency metrics from stock DX-RT dxrun output."""
    fps = None
    mean_ms = None
    device_ms = None

    fps_patterns = [
        r"(?:average|avg|mean|throughput|total)?\s*fps\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
        r"([0-9]+(?:\.[0-9]+)?)\s*fps\b",
    ]
    for pattern in fps_patterns:
        match = re.search(pattern, stdout, re.IGNORECASE)
        if match:
            fps = float(match.group(1))
            break

    ms_match = re.search(
        r"(?:average|avg|mean|latency|inference)[^0-9\n]{0,20}([0-9]+(?:\.[0-9]+)?)\s*ms\b",
        stdout,
        re.IGNORECASE,
    )
    if ms_match:
        mean_ms = float(ms_match.group(1))

    dev_match = re.search(
        r"(?:npu|device)[^0-9\n]{0,20}([0-9]+(?:\.[0-9]+)?)\s*ms\b",
        stdout,
        re.IGNORECASE,
    )
    if dev_match:
        device_ms = float(dev_match.group(1))

    if fps is None and mean_ms is not None and mean_ms > 0:
        fps = 1000.0 / mean_ms
    if mean_ms is None and fps is not None and fps > 0:
        mean_ms = 1000.0 / fps
    if fps is None or mean_ms is None:
        raise ValueError(f"could not parse dxrun throughput from output: {stdout.strip()!r}")
    return {
        "mean_ms": mean_ms,
        "fps": fps,
        "device_ms": device_ms if device_ms is not None else float("nan"),
    }


def compare_binary_tensors(ours_path: Path, official_path: Path, dtype: str = "f32") -> dict[str, Any]:
    """Compare two raw output tensor files for byte identity and float32 max_abs_diff."""
    ours_bytes = ours_path.read_bytes()
    off_bytes = official_path.read_bytes()
    if len(ours_bytes) != len(off_bytes):
        raise ValueError(
            f"size mismatch for {ours_path.name}: ours={len(ours_bytes)}B vs official={len(off_bytes)}B"
        )
    ours_sha = hashlib.sha256(ours_bytes).hexdigest()
    off_sha = hashlib.sha256(off_bytes).hexdigest()
    bit_exact = ours_bytes == off_bytes

    if dtype == "f32" and len(ours_bytes) % 4 == 0:
        arr_a = array("f")
        arr_b = array("f")
        arr_a.frombytes(ours_bytes)
        arr_b.frombytes(off_bytes)
        if sys.byteorder != "little":
            arr_a.byteswap()
            arr_b.byteswap()
        if not arr_a:
            max_abs = 0.0
            mean_abs = 0.0
        else:
            max_abs = 0.0
            total_abs = 0.0
            for va, vb in zip(arr_a, arr_b):
                if math.isnan(va) and math.isnan(vb):
                    continue
                if math.isnan(va) or math.isnan(vb):
                    max_abs = float("inf")
                    total_abs = float("inf")
                    break
                diff = abs(va - vb)
                if diff > max_abs:
                    max_abs = diff
                total_abs += diff
            mean_abs = total_abs / len(arr_a) if math.isfinite(total_abs) else float("inf")
        elements = len(arr_a)
    else:
        max_abs = float(max((abs(a - b) for a, b in zip(ours_bytes, off_bytes)), default=0))
        mean_abs = (
            sum(abs(a - b) for a, b in zip(ours_bytes, off_bytes)) / len(ours_bytes)
            if ours_bytes
            else 0.0
        )
        elements = len(ours_bytes)

    return {
        "file": ours_path.name,
        "bytes": len(ours_bytes),
        "elements": elements,
        "bit_exact": bit_exact,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "ours_sha256": ours_sha,
        "official_sha256": off_sha,
    }


def compare_output_dirs(ours_dir: Path, official_dir: Path, dtype: str = "f32") -> dict[str, Any]:
    """Compare every .bin file emitted in ours_dir against official_dir."""
    ours_files = sorted(ours_dir.glob("*.bin"))
    off_files = sorted(official_dir.glob("*.bin"))
    if not ours_files:
        raise ValueError(f"no .bin outputs found in {ours_dir}")
    ours_names = [p.name for p in ours_files]
    off_names = [p.name for p in off_files]
    if ours_names != off_names:
        raise ValueError(
            f"output file list mismatch: ours={ours_names} vs official={off_names}"
        )
    details = [
        compare_binary_tensors(ours_dir / name, official_dir / name, dtype=dtype)
        for name in ours_names
    ]
    return {
        "files": len(details),
        "bit_exact": all(item["bit_exact"] for item in details),
        "max_abs_diff": max(item["max_abs_diff"] for item in details),
        "mean_abs_diff": statistics.mean(item["mean_abs_diff"] for item in details),
        "details": details,
    }


def build_dx_open_rt_cmd(
    binary: str,
    model: Path,
    inputs: Path,
    loops: int,
    outputs: Path | None,
    frames: int,
    submission: str,
    spin_us: int,
) -> list[str]:
    cmd = [binary, "--model", str(model), "--inputs", str(inputs)]
    if loops > 0:
        cmd.extend(["--bench", str(loops)])
    if outputs is not None:
        cmd.extend(["--outputs", str(outputs), "--frames", str(frames)])
    if submission == "fast":
        cmd.append("--fast")
    elif submission == "v2":
        cmd.append("--v2")
    elif submission == "split":
        cmd.append("--split")
    cmd.extend(["--spin-us", str(spin_us)])
    return cmd


def build_dxrun_cmd(binary: str, model: Path, seconds: int) -> list[str]:
    return [binary, "-m", str(model), "-t", str(seconds), "-b"]


def run_official_python_dx_engine(
    model: Path,
    inputs: Path,
    outputs: Path | None,
    frames: int,
    loops: int,
    warmup: int = 10,
) -> dict[str, float]:
    """Run stock DX-RT via Python dx_engine on identical input tensors and dump outputs."""
    import numpy as np  # type: ignore[import-not-found]
    from dx_engine import InferenceEngine  # type: ignore[import-not-found]

    engine = InferenceEngine(str(model))
    in_infos = engine.get_input_tensors_info()
    out_infos = engine.get_output_tensors_info()

    def load_frame(frame_idx: int) -> list[Any]:
        tensors = []
        for info in in_infos:
            name = info["name"] if isinstance(info, dict) else getattr(info, "name")
            shape = info["shape"] if isinstance(info, dict) else getattr(info, "shape")
            dtype_name = str(info.get("dtype", "uint8") if isinstance(info, dict) else getattr(info, "dtype", "uint8")).lower()
            np_dtype = np.float32 if "float" in dtype_name or "f32" in dtype_name else np.uint8
            raw = (inputs / f"{name}_{frame_idx}.bin").read_bytes()
            arr = np.frombuffer(raw, dtype=np_dtype).reshape(tuple(shape))
            tensors.append(arr)
        return tensors

    frame0 = load_frame(0)
    for _ in range(warmup):
        engine.run(frame0)

    t0 = time.perf_counter()
    for _ in range(loops):
        engine.run(frame0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if outputs is not None:
        outputs.mkdir(parents=True, exist_ok=True)
        for frame_idx in range(frames):
            result = engine.run(load_frame(frame_idx))
            for idx, tensor in enumerate(result):
                if idx < len(out_infos):
                    info = out_infos[idx]
                    out_name = info["name"] if isinstance(info, dict) else getattr(info, "name")
                else:
                    out_name = f"output{idx}"
                np.asarray(tensor, dtype="<f4").tofile(outputs / f"{out_name}_{frame_idx}.bin")

    mean_ms = elapsed_ms / loops
    return {
        "mean_ms": mean_ms,
        "fps": 1000.0 / mean_ms,
        "device_ms": float("nan"),
    }


def write_mock_outputs(target_dir: Path, frames: int, elements: int = 1000) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for frame in range(frames):
        values = array("f", (math.sin(0.01 * (frame * elements + i)) for i in range(elements)))
        if sys.byteorder != "little":
            values.byteswap()
        (target_dir / f"output_{frame}.bin").write_bytes(values.tobytes())


def render_markdown(
    rows: list[dict[str, Any]],
    parity: dict[str, Any] | None,
    official_version: str = "",
) -> str:
    lines = ["# Vision comparison report", ""]
    if official_version:
        lines.extend([f"Official stack: DX-RT {official_version}", ""])
    lines += [
        "| Model | Stack | Valid rounds | Median FPS | Median latency (ms) | Device (ms) | Temp range (C) |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    by_stack: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["model"]), str(row["stack"]))
        by_stack.setdefault(key, []).append(row)

    medians: dict[tuple[str, str], float] = {}
    for (model_name, stack), group in sorted(by_stack.items()):
        valid = [r for r in group if r["thermal_ok"]]
        used = valid or group
        med_fps = statistics.median(float(r["fps"]) for r in used)
        med_ms = statistics.median(float(r["mean_ms"]) for r in used)
        dev_vals = [float(r["device_ms"]) for r in used if math.isfinite(float(r["device_ms"]))]
        med_dev = f"{statistics.median(dev_vals):.3f}" if dev_vals else "-"
        temps = [
            float(r["end_temp_c"])
            for r in used
            if r["end_temp_c"] not in ("", None)
        ]
        temp_str = f"{min(temps):.1f}..{max(temps):.1f}" if temps else "-"
        medians[(model_name, stack)] = med_fps
        lines.append(
            f"| {model_name} | {stack} | {len(valid)}/{len(group)} | {med_fps:.2f} | "
            f"{med_ms:.3f} | {med_dev} | {temp_str} |"
        )

    models = sorted({str(r["model"]) for r in rows})
    ratios = []
    for model_name in models:
        ours_fps = medians.get((model_name, "ours"))
        off_fps = medians.get((model_name, "official"))
        if ours_fps and off_fps and off_fps > 0:
            ratios.append((model_name, ours_fps / off_fps))
    if ratios:
        lines.extend(["", "## Speedup (ours / official)", ""])
        for model_name, ratio in ratios:
            lines.append(f"- `{model_name}`: `{ratio:.3f}x`")

    if parity is not None:
        lines.extend(
            [
                "",
                "## Output parity",
                "",
                f"- Files compared: `{parity['files']}`",
                f"- Bit-exact: `{parity['bit_exact']}`",
                f"- `max_abs_diff`: `{parity['max_abs_diff']:.6e}`",
                f"- `mean_abs_diff`: `{parity['mean_abs_diff']:.6e}`",
            ]
        )
    return "\n".join(lines) + "\n"


def ours_median_fps(rows: list[dict[str, Any]]) -> float | None:
    """Median FPS of thermally valid ours rows (all ours rows when none pass the gate)."""
    ours = [r for r in rows if r["stack"] == "ours"]
    used = [r for r in ours if r["thermal_ok"]] or ours
    return statistics.median(float(r["fps"]) for r in used) if used else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare dx_open_rt against stock DX-RT on the same DX-M1 card."
    )
    parser.add_argument("--model", type=Path, help="Path to .dxnn model (required unless --mock/--dry-run)")
    parser.add_argument("--inputs", type=Path, help="Directory with <tensor>_<frame>.bin inputs")
    parser.add_argument("--name", help="Model label for reports (defaults to model stem)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for CSV, JSON, Markdown, and tensor dumps")
    parser.add_argument("--stack", choices=("both", "ours", "official"), default="both")
    parser.add_argument("--official-backend", choices=("dxrun", "python"), default="dxrun")
    parser.add_argument("--official-outputs", type=Path, help="Existing stock DX-RT output .bin directory for parity comparison")
    parser.add_argument("--dx-open-rt", default="dx_open_rt")
    parser.add_argument("--dxrun", default="dxrun")
    parser.add_argument("--dxcli", default=None, help="Thermal status binary (defaults to dxcli / dxrt-cli)")
    parser.add_argument("--official-version", default="", help="Stock DX-RT version label for reports (for example 3.5.1)")
    parser.add_argument(
        "--reference",
        type=Path,
        default=reference_rows.VISION_CSV,
        help="Recorded reference rows matched by --name (default: bench/reference/vision.csv)",
    )
    parser.add_argument("--no-reference", action="store_true", help="Skip the reference-row section")
    parser.add_argument("--submission", choices=("auto", "fast", "v2", "split"), default="auto")
    parser.add_argument("--spin-us", type=int, default=250)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--loops", type=int, default=100)
    parser.add_argument("--seconds", type=int, default=5)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--output-dtype", choices=("f32", "bytes"), default="f32")
    parser.add_argument("--max-abs-diff-tol", type=float, default=0.0)
    parser.add_argument("--max-start-temp", type=float, default=70.0)
    parser.add_argument("--max-end-temp", type=float, default=85.0)
    parser.add_argument("--min-clock-mhz", type=int, default=1000)
    parser.add_argument("--skip-thermal-gate", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without running hardware")
    parser.add_argument("--mock", action="store_true", help="Run synthetic hardware-free benchmark and parity check")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.rounds < 1 or args.loops < 1 or args.seconds < 1 or args.frames < 1:
        print("bench_vision: rounds, loops, seconds, and frames must be positive", file=sys.stderr)
        return 2

    model_path = args.model or Path("mock_resnet50.dxnn")
    inputs_path = args.inputs or Path("mock_inputs")
    model_name = args.name or model_path.stem

    if not args.mock and not args.dry_run:
        if args.model is None or not args.model.is_file():
            print("bench_vision: --model must point to an existing .dxnn file", file=sys.stderr)
            return 2
        if args.stack in ("both", "ours") and (args.inputs is None or not args.inputs.is_dir()):
            print("bench_vision: --inputs must point to an existing input directory", file=sys.stderr)
            return 2

    ours_out = args.output_dir / "outputs_ours"
    off_out = args.official_outputs or (args.output_dir / "outputs_official")

    reference_path = None if args.no_reference else args.reference

    if args.dry_run:
        print(f"[dry-run] model={model_name} stack={args.stack} rounds={args.rounds}")
        if reference_path is not None and reference_path.is_file():
            matches = reference_rows.match_rows(reference_rows.load_rows(reference_path), model_name)
            for line in reference_rows.describe(matches, "ours_fps", "FPS"):
                print(f"  {line}")
        for r in range(args.rounds):
            order = ["ours", "official"] if r % 2 == 0 else ["official", "ours"]
            if args.stack != "both":
                order = [args.stack]
            for idx, side in enumerate(order):
                if side == "ours":
                    cmd = build_dx_open_rt_cmd(
                        args.dx_open_rt,
                        model_path,
                        inputs_path,
                        args.loops,
                        ours_out if r == 0 else None,
                        args.frames,
                        args.submission,
                        args.spin_us,
                    )
                    print(f"  round {r + 1} ({idx + 1}/{len(order)}) ours: {shlex.join(cmd)}")
                elif args.official_backend == "dxrun":
                    cmd = build_dxrun_cmd(args.dxrun, model_path, args.seconds)
                    print(f"  round {r + 1} ({idx + 1}/{len(order)}) official: {shlex.join(cmd)}")
                else:
                    print(
                        f"  round {r + 1} ({idx + 1}/{len(order)}) official: "
                        f"python dx_engine.InferenceEngine({model_path}) loops={args.loops} frames={args.frames}"
                    )
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_sha = (
        file_sha256(model_path)
        if model_path.is_file()
        else hashlib.sha256(model_name.encode("utf-8")).hexdigest()
    )

    rows: list[dict[str, Any]] = []
    for r in range(args.rounds):
        order = ["ours", "official"] if r % 2 == 0 else ["official", "ours"]
        if args.stack != "both":
            order = [args.stack]
        order_label = "->".join(order)
        for side in order:
            capture = r == 0
            if args.mock:
                start_temp, start_clk = 58.0 + r * 0.5, 1000
                end_temp, end_clk = 64.0 + r * 0.5, 1000
                if side == "ours":
                    metrics = {"mean_ms": 2.155 + r * 0.005, "fps": 1000.0 / (2.155 + r * 0.005), "device_ms": 1.820}
                    if capture:
                        write_mock_outputs(ours_out, args.frames)
                    backend_name = "dx_open_rt(mock)"
                else:
                    metrics = {"mean_ms": 2.405 + r * 0.005, "fps": 1000.0 / (2.405 + r * 0.005), "device_ms": float("nan")}
                    if capture and args.official_outputs is None:
                        write_mock_outputs(off_out, args.frames)
                    backend_name = f"{args.official_backend}(mock)"
            else:
                start_temp, start_clk = sample_dxcli(args.dxcli)
                if side == "ours":
                    cmd = build_dx_open_rt_cmd(
                        args.dx_open_rt,
                        model_path,
                        inputs_path,
                        args.loops,
                        ours_out if capture else None,
                        args.frames,
                        args.submission,
                        args.spin_us,
                    )
                    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    if proc.returncode != 0:
                        print(f"bench_vision: dx_open_rt failed: {proc.stderr.strip()}", file=sys.stderr)
                        return proc.returncode
                    metrics = parse_dx_open_rt_bench(proc.stdout)
                    backend_name = "dx_open_rt"
                elif args.official_backend == "dxrun":
                    cmd = build_dxrun_cmd(args.dxrun, model_path, args.seconds)
                    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    if proc.returncode != 0:
                        print(f"bench_vision: dxrun failed: {proc.stderr.strip()}", file=sys.stderr)
                        return proc.returncode
                    metrics = parse_dxrun_output(proc.stdout + "\n" + proc.stderr)
                    backend_name = "dxrun"
                else:
                    metrics = run_official_python_dx_engine(
                        model_path,
                        inputs_path,
                        off_out if capture and args.official_outputs is None else None,
                        args.frames,
                        args.loops,
                    )
                    backend_name = "dx_engine"
                end_temp, end_clk = sample_dxcli(args.dxcli)

            thermal_ok = evaluate_thermal_gate(
                start_temp,
                end_temp,
                end_clk,
                args.max_start_temp,
                args.max_end_temp,
                args.min_clock_mhz,
                args.skip_thermal_gate,
            )
            rows.append(
                {
                    "model": model_name,
                    "round": r + 1,
                    "order": order_label,
                    "stack": side,
                    "backend": backend_name,
                    "loops": args.loops if side == "ours" or args.official_backend == "python" else 0,
                    "seconds": args.seconds if side == "official" and args.official_backend == "dxrun" else 0,
                    "mean_ms": f"{metrics['mean_ms']:.6f}",
                    "fps": f"{metrics['fps']:.6f}",
                    "device_ms": f"{metrics['device_ms']:.6f}" if math.isfinite(metrics["device_ms"]) else "nan",
                    "start_temp_c": "" if start_temp is None else f"{start_temp:.1f}",
                    "end_temp_c": "" if end_temp is None else f"{end_temp:.1f}",
                    "start_clock_mhz": "" if start_clk is None else str(start_clk),
                    "end_clock_mhz": "" if end_clk is None else str(end_clk),
                    "thermal_ok": thermal_ok,
                    "parity_files": 0,
                    "bit_exact": "",
                    "max_abs_diff": "",
                    "mean_abs_diff": "",
                    "model_sha256": model_sha,
                }
            )

    parity = None
    if ours_out.is_dir() and off_out.is_dir() and any(ours_out.glob("*.bin")) and any(off_out.glob("*.bin")):
        parity = compare_output_dirs(ours_out, off_out, dtype=args.output_dtype)
        for row in rows:
            row["parity_files"] = parity["files"]
            row["bit_exact"] = parity["bit_exact"]
            row["max_abs_diff"] = f"{parity['max_abs_diff']:.6e}"
            row["mean_abs_diff"] = f"{parity['mean_abs_diff']:.6e}"

    csv_path = args.output_dir / "vision_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    reference_md, reference_matches = reference_rows.reference_section(
        reference_path, model_name, ours_median_fps(rows), "vision"
    )
    summary = {
        "model": model_name,
        "mock": args.mock,
        "official_version": args.official_version,
        "model_sha256": model_sha,
        "rows": rows,
        "parity": parity,
        "reference_rows": reference_matches,
    }
    (args.output_dir / "vision_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    report_md = render_markdown(rows, parity, args.official_version)
    if reference_md:
        report_md += "\n" + reference_md
    (args.output_dir / "vision_report.md").write_text(report_md, encoding="utf-8")
    print(report_md, end="")

    if parity is not None and parity["max_abs_diff"] > args.max_abs_diff_tol:
        print(
            f"bench_vision: parity failed max_abs_diff={parity['max_abs_diff']:.6e} "
            f"> tol={args.max_abs_diff_tol:.6e}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
