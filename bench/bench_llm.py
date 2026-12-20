#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Same-card DX-M1 LLM/VLM benchmark: dx_open_llm vs stock DX-RT with token and logit parity."""

from __future__ import annotations

import argparse
from array import array
import csv
import hashlib
import json
import math
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
from typing import Any

try:
    from . import reference_rows
    from .bench_vision import evaluate_thermal_gate, sample_dxcli
except ImportError:
    import reference_rows
    from bench_vision import evaluate_thermal_gate, sample_dxcli


CSV_FIELDS = [
    "model",
    "round",
    "order",
    "stack",
    "ttft_ms",
    "tpot_ms",
    "decode_tok_s",
    "npu_ms_mean",
    "head_ms_mean",
    "host_cpu_ms_mean",
    "decode_steps",
    "start_temp_c",
    "end_temp_c",
    "start_clock_mhz",
    "end_clock_mhz",
    "thermal_ok",
    "token_exact",
    "token_matches",
    "token_total",
    "logits_max_abs_diff",
    "logits_mean_abs_diff",
]


def parse_dx_open_llm_csv(csv_path: Path) -> dict[str, float]:
    """Parse <stem>.csv produced by dx_open_llm / dx_open_vlm into TTFT and TPOT metrics."""
    first_rows: list[dict[str, str]] = []
    decode_rows: list[dict[str, str]] = []
    with csv_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            stage = row.get("stage", "").strip()
            if stage == "first":
                first_rows.append(row)
            elif stage == "decode":
                decode_rows.append(row)

    if not first_rows:
        raise ValueError(f"no stage=first row in {csv_path}")
    first = first_rows[-1]
    ttft_ms = float(first.get("since_prompt_ms") or first["wall_ms"])
    if not decode_rows:
        raise ValueError(f"no stage=decode rows in {csv_path}")

    wall_vals = [float(r["wall_ms"]) for r in decode_rows]
    npu_vals = [float(r["npu_ms"]) for r in decode_rows]
    head_vals = [float(r["head_ms"]) for r in decode_rows]
    cpu_vals = [float(r["host_cpu_ms"]) for r in decode_rows]

    tpot_ms = statistics.mean(wall_vals)
    if tpot_ms <= 0:
        raise ValueError(f"non-positive TPOT in {csv_path}")
    return {
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "decode_tok_s": 1000.0 / tpot_ms,
        "npu_ms_mean": statistics.mean(npu_vals),
        "head_ms_mean": statistics.mean(head_vals),
        "host_cpu_ms_mean": statistics.mean(cpu_vals),
        "decode_steps": float(len(decode_rows)),
    }


def read_tokens(path: Path) -> list[int]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return [int(tok) for tok in text.split()]


def compare_token_lists(ours: list[int], official: list[int]) -> dict[str, Any]:
    total = max(len(ours), len(official))
    shared = min(len(ours), len(official))
    matches = 0
    first_diff = None
    for idx in range(shared):
        if ours[idx] == official[idx]:
            matches += 1
        elif first_diff is None:
            first_diff = idx
    if first_diff is None and len(ours) != len(official):
        first_diff = shared
    return {
        "exact": ours == official and total > 0,
        "matches": matches,
        "total": total,
        "first_diff": first_diff,
    }


def compare_logits_f32(ours_path: Path, official_path: Path) -> dict[str, Any]:
    ours_raw = ours_path.read_bytes()
    off_raw = official_path.read_bytes()
    if len(ours_raw) != len(off_raw) or len(ours_raw) % 4 != 0:
        raise ValueError(
            f"logits size mismatch: ours={len(ours_raw)}B vs official={len(off_raw)}B"
        )
    a = array("f")
    b = array("f")
    a.frombytes(ours_raw)
    b.frombytes(off_raw)
    if sys.byteorder != "little":
        a.byteswap()
        b.byteswap()
    max_abs = 0.0
    total_abs = 0.0
    for va, vb in zip(a, b):
        if math.isnan(va) or math.isnan(vb):
            max_abs = float("inf")
            total_abs = float("inf")
            break
        diff = abs(va - vb)
        if diff > max_abs:
            max_abs = diff
        total_abs += diff
    mean_abs = total_abs / len(a) if a and math.isfinite(total_abs) else (0.0 if not a else float("inf"))
    return {
        "elements": len(a),
        "bit_exact": ours_raw == off_raw,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "ours_sha256": hashlib.sha256(ours_raw).hexdigest(),
        "official_sha256": hashlib.sha256(off_raw).hexdigest(),
    }


def build_dx_open_llm_cmd(args: argparse.Namespace, out_dir: Path, trace: bool = False) -> list[str]:
    cmd = [
        args.binary,
        "--pack",
        str(args.pack),
        "--graphs",
        str(args.graphs),
        "--ids",
        str(args.ids),
        "--output",
        str(out_dir),
        "--ctx",
        str(args.ctx),
        "--max-new",
        str(args.max_new),
        "--temperature",
        "0",
        "--ignore-eos",
        "--threads",
        str(args.threads),
        "--spin-us",
        str(args.spin_us),
    ]
    if args.lfm3:
        cmd.append("--lfm3")
    if args.prefill:
        cmd.append("--prefill")
    if args.prefill_dir:
        cmd.extend(["--prefill-dir", str(args.prefill_dir)])
    if args.fast:
        cmd.append("--fast")
    if args.async_reap:
        cmd.append("--async-reap")
    if args.kv_dtype != "fp32":
        cmd.extend(["--kv-dtype", args.kv_dtype])
    if trace:
        cmd.append("--trace")
    return cmd


def build_official_cmd(args: argparse.Namespace, out_dir: Path) -> list[str]:
    return [
        part.format(
            ids=args.ids, graphs=args.graphs, output_dir=out_dir,
            max_new=args.max_new, ctx=args.ctx,
        )
        for part in shlex.split(args.official_cmd)
    ]


def round_order(round_index: int, live_official: bool) -> list[str]:
    if not live_official:
        return ["ours"]
    return ["ours", "official"] if round_index % 2 == 0 else ["official", "ours"]


def load_official_baseline(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        ttft = float(data["ttft_ms"])
        tpot = float(data["tpot_ms"])
        return {
            "ttft_ms": ttft,
            "tpot_ms": tpot,
            "decode_tok_s": float(data.get("decode_tok_s", 1000.0 / tpot)),
            "tokens_path": Path(data["tokens_path"]) if data.get("tokens_path") else None,
            "logits_path": Path(data["logits_path"]) if data.get("logits_path") else None,
            "decode_steps": float(data.get("decode_steps", 127)),
        }
    return parse_dx_open_llm_csv(path)


def write_mock_llm_run(
    out_dir: Path,
    stem: str,
    ttft_ms: float,
    tpot_ms: float,
    max_new: int,
    write_logits: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens = [100 + (i % 97) for i in range(max_new)]
    (out_dir / f"{stem}.tokens").write_text(" ".join(str(t) for t in tokens) + "\n", encoding="utf-8")
    csv_path = out_dir / f"{stem}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "pos",
                "stage",
                "wall_ms",
                "npu_ms",
                "runtime_ms",
                "prediction",
                "head_ms",
                "head_npu_sum_ms",
                "host_cpu_ms",
                "since_prompt_ms",
            ]
        )
        writer.writerow([127, "first", f"{ttft_ms:.4f}", f"{ttft_ms * 0.72:.4f}", f"{ttft_ms * 0.15:.4f}", tokens[0], "4.2000", "3.1000", "18.0000", f"{ttft_ms:.4f}"])
        elapsed = ttft_ms
        for step in range(1, max_new):
            elapsed += tpot_ms
            writer.writerow(
                [
                    127 + step,
                    "decode",
                    f"{tpot_ms:.4f}",
                    f"{tpot_ms * 0.74:.4f}",
                    f"{tpot_ms * 0.12:.4f}",
                    tokens[step],
                    "3.8000",
                    "2.9000",
                    "6.5000",
                    f"{elapsed:.4f}",
                ]
            )
    if write_logits:
        logits = array("f", (math.cos(0.05 * i) for i in range(256)))
        if sys.byteorder != "little":
            logits.byteswap()
        (out_dir / f"{stem}.logits.f32").write_bytes(logits.tobytes())


def render_markdown(
    rows: list[dict[str, Any]],
    token_parity: dict[str, Any] | None,
    logit_parity: dict[str, Any] | None,
    official_version: str = "",
) -> str:
    lines = ["# LLM comparison report", ""]
    if official_version:
        lines.extend([f"Official stack: DX-RT {official_version}", ""])
    lines += [
        "| Model | Stack | Valid rounds | Decode rate (tok/s) | Median TPOT (ms) | Median TTFT (ms) | Temp range (C) |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    by_stack: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        by_stack.setdefault((str(row["model"]), str(row["stack"])), []).append(row)

    summary_meds: dict[tuple[str, str], tuple[float, float]] = {}
    for (model_name, stack), group in sorted(by_stack.items()):
        valid = [r for r in group if r["thermal_ok"]]
        used = valid or group
        med_ttft = statistics.median(float(r["ttft_ms"]) for r in used)
        med_tpot = statistics.median(float(r["tpot_ms"]) for r in used)
        med_tps = 1000.0 / med_tpot
        temps = [float(r["end_temp_c"]) for r in used if r["end_temp_c"] not in ("", None)]
        temp_str = f"{min(temps):.1f}..{max(temps):.1f}" if temps else "-"
        summary_meds[(model_name, stack)] = (med_ttft, med_tpot)
        lines.append(
            f"| {model_name} | {stack} | {len(valid)}/{len(group)} | {med_tps:.2f} | "
            f"{med_tpot:.3f} | {med_ttft:.2f} | {temp_str} |"
        )

    for model_name in sorted({str(r["model"]) for r in rows}):
        ours = summary_meds.get((model_name, "ours"))
        off = summary_meds.get((model_name, "official"))
        if ours and off:
            ttft_ratio = off[0] / ours[0] if ours[0] > 0 else float("nan")
            tpot_ratio = off[1] / ours[1] if ours[1] > 0 else float("nan")
            lines.extend(
                [
                    "",
                    "## Relative speed (official / ours)",
                    "",
                    f"- `{model_name}` TTFT speedup: `{ttft_ratio:.3f}x`",
                    f"- `{model_name}` TPOT speedup: `{tpot_ratio:.3f}x`",
                ]
            )

    if token_parity is not None or logit_parity is not None:
        lines.extend(["", "## Parity", ""])
        if token_parity is not None:
            lines.append(
                f"- Greedy tokens: `{token_parity['matches']}/{token_parity['total']}` "
                f"(exact=`{token_parity['exact']}`)"
            )
        if logit_parity is not None:
            lines.append(
                f"- Float32 logits: bit-exact=`{logit_parity['bit_exact']}`, "
                f"`max_abs_diff={logit_parity['max_abs_diff']:.6e}`, "
                f"`mean_abs_diff={logit_parity['mean_abs_diff']:.6e}`"
            )
    return "\n".join(lines) + "\n"


def ours_median_tok_s(rows: list[dict[str, Any]]) -> float | None:
    """Decode rate from the median TPOT of thermally valid ours rows."""
    ours = [r for r in rows if r["stack"] == "ours"]
    used = [r for r in ours if r["thermal_ok"]] or ours
    if not used:
        return None
    med_tpot = statistics.median(float(r["tpot_ms"]) for r in used)
    return 1000.0 / med_tpot if med_tpot > 0 else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare dx_open_llm / dx_open_vlm against stock DX-RT on DX-M1."
    )
    parser.add_argument("--name", default="mock-llm", help="Model label for reports")
    parser.add_argument("--binary", default="dx_open_llm", help="Open LLM binary (dx_open_llm or dx_open_vlm)")
    parser.add_argument("--pack", type=Path, help="Model pack directory")
    parser.add_argument("--graphs", type=Path, help="Model graphs directory")
    parser.add_argument("--prefill-dir", type=Path, help="Optional separate prefill graph directory")
    parser.add_argument("--ids", type=Path, help="Prompt token IDs file")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--spin-us", type=int, default=2000)
    parser.add_argument("--kv-dtype", choices=("fp32", "bf16", "int8"), default="fp32")
    parser.add_argument("--lfm3", action="store_true")
    parser.add_argument("--prefill", action="store_true")
    parser.add_argument("--fast", action="store_true", default=True)
    parser.add_argument("--no-fast", dest="fast", action="store_false")
    parser.add_argument("--async-reap", action="store_true")
    parser.add_argument("--trace", action="store_true", help="Also run logit trace parity check")
    parser.add_argument(
        "--official-cmd",
        help="Command template for stock DX-RT runner ({ids}, {graphs}, {output_dir}, {max_new}, {ctx}); must emit <stem>.csv and optionally <stem>.tokens/<stem>.logits.f32",
    )
    parser.add_argument("--official-baseline", type=Path, help="JSON or CSV baseline file for stock DX-RT metrics")
    parser.add_argument("--dxcli", default=None)
    parser.add_argument("--official-version", default="", help="Stock DX-RT version label for reports (for example 3.5.0)")
    parser.add_argument(
        "--reference",
        type=Path,
        default=reference_rows.LLM_CSV,
        help="Recorded reference rows matched by --name (default: bench/reference/llm.csv)",
    )
    parser.add_argument("--no-reference", action="store_true", help="Skip the reference-row section")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--max-abs-diff-tol", type=float, default=0.0)
    parser.add_argument("--require-token-exact", action="store_true")
    parser.add_argument("--max-start-temp", type=float, default=70.0)
    parser.add_argument("--max-end-temp", type=float, default=85.0)
    parser.add_argument("--min-clock-mhz", type=int, default=1000)
    parser.add_argument("--skip-thermal-gate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mock", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.rounds < 1 or args.max_new < 2 or args.ctx < args.max_new:
        print("bench_llm: invalid rounds, max-new, or ctx", file=sys.stderr)
        return 2

    if args.pack is None:
        args.pack = Path("mock_pack")
    if args.graphs is None:
        args.graphs = Path("mock_graphs")
    if args.ids is None:
        args.ids = Path("prompt_128.ids")
    stem = args.ids.stem

    if not args.mock and not args.dry_run:
        for flag, path, check_dir in (
            ("--pack", args.pack, True),
            ("--graphs", args.graphs, True),
            ("--ids", args.ids, False),
        ):
            ok = path.is_dir() if check_dir else path.is_file()
            if not ok:
                print(f"bench_llm: {flag} does not exist: {path}", file=sys.stderr)
                return 2

    reference_path = None if args.no_reference else args.reference

    if args.dry_run:
        print(f"[dry-run] model={args.name} rounds={args.rounds} max_new={args.max_new}")
        if reference_path is not None and reference_path.is_file():
            matches = reference_rows.match_rows(reference_rows.load_rows(reference_path), args.name)
            for line in reference_rows.describe(matches, "ours_tok_s", "tok/s"):
                print(f"  {line}")
        if args.official_baseline:
            print(f"  official baseline file: {args.official_baseline}")
        for r in range(args.rounds):
            for side in round_order(r, bool(args.official_cmd)):
                run_dir = args.output_dir / f"round_{r + 1}" / side
                if side == "ours":
                    cmd = build_dx_open_llm_cmd(args, run_dir, trace=args.trace and r == 0)
                else:
                    cmd = build_official_cmd(args, run_dir)
                print(f"  round {r + 1} {side}: {shlex.join(cmd)}")
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    ours_round1_dir = args.output_dir / "round_1" / "ours"
    off_round1_dir = args.output_dir / "round_1" / "official"

    baseline = load_official_baseline(args.official_baseline) if args.official_baseline else None
    has_live_official = bool(args.official_cmd) or args.mock

    for r in range(args.rounds):
        order = round_order(r, has_live_official)
        order_label = "->".join(order)
        for side in order:
            run_dir = args.output_dir / f"round_{r + 1}" / side
            run_dir.mkdir(parents=True, exist_ok=True)
            if args.mock:
                start_temp, start_clk = 59.0 + r * 0.4, 1000
                end_temp, end_clk = 66.0 + r * 0.4, 1000
                if side == "ours":
                    write_mock_llm_run(run_dir, stem, 268.0 + r, 41.20 + r * 0.05, args.max_new, write_logits=True)
                else:
                    write_mock_llm_run(run_dir, stem, 286.0 + r, 45.10 + r * 0.05, args.max_new, write_logits=True)
                metrics = parse_dx_open_llm_csv(run_dir / f"{stem}.csv")
            else:
                start_temp, start_clk = sample_dxcli(args.dxcli)
                if side == "ours":
                    cmd = build_dx_open_llm_cmd(args, run_dir, trace=(args.trace and r == 0))
                    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    if proc.returncode != 0:
                        print(f"bench_llm: {args.binary} failed: {proc.stderr.strip()}", file=sys.stderr)
                        return proc.returncode
                    metrics = parse_dx_open_llm_csv(run_dir / f"{stem}.csv")
                else:
                    cmd = build_official_cmd(args, run_dir)
                    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    if proc.returncode != 0:
                        print(f"bench_llm: official command failed: {proc.stderr.strip()}", file=sys.stderr)
                        return proc.returncode
                    metrics = parse_dx_open_llm_csv(run_dir / f"{stem}.csv")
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
                    "model": args.name,
                    "round": r + 1,
                    "order": order_label,
                    "stack": side,
                    "ttft_ms": f"{metrics['ttft_ms']:.4f}",
                    "tpot_ms": f"{metrics['tpot_ms']:.4f}",
                    "decode_tok_s": f"{metrics['decode_tok_s']:.4f}",
                    "npu_ms_mean": f"{metrics.get('npu_ms_mean', float('nan')):.4f}",
                    "head_ms_mean": f"{metrics.get('head_ms_mean', float('nan')):.4f}",
                    "host_cpu_ms_mean": f"{metrics.get('host_cpu_ms_mean', float('nan')):.4f}",
                    "decode_steps": int(metrics.get("decode_steps", args.max_new - 1)),
                    "start_temp_c": "" if start_temp is None else f"{start_temp:.1f}",
                    "end_temp_c": "" if end_temp is None else f"{end_temp:.1f}",
                    "start_clock_mhz": "" if start_clk is None else str(start_clk),
                    "end_clock_mhz": "" if end_clk is None else str(end_clk),
                    "thermal_ok": thermal_ok,
                    "token_exact": "",
                    "token_matches": "",
                    "token_total": "",
                    "logits_max_abs_diff": "",
                    "logits_mean_abs_diff": "",
                }
            )

    if baseline is not None and not has_live_official:
        rows.append(
            {
                "model": args.name,
                "round": 1,
                "order": "baseline",
                "stack": "official",
                "ttft_ms": f"{baseline['ttft_ms']:.4f}",
                "tpot_ms": f"{baseline['tpot_ms']:.4f}",
                "decode_tok_s": f"{baseline['decode_tok_s']:.4f}",
                "npu_ms_mean": "nan",
                "head_ms_mean": "nan",
                "host_cpu_ms_mean": "nan",
                "decode_steps": int(baseline.get("decode_steps", args.max_new - 1)),
                "start_temp_c": "",
                "end_temp_c": "",
                "start_clock_mhz": "",
                "end_clock_mhz": "",
                "thermal_ok": True,
                "token_exact": "",
                "token_matches": "",
                "token_total": "",
                "logits_max_abs_diff": "",
                "logits_mean_abs_diff": "",
            }
        )

    token_parity = None
    logit_parity = None
    ours_tok_path = ours_round1_dir / f"{stem}.tokens"
    off_tok_path = (
        baseline["tokens_path"]
        if baseline and baseline.get("tokens_path")
        else off_round1_dir / f"{stem}.tokens"
    )
    if ours_tok_path.is_file() and off_tok_path and off_tok_path.is_file():
        token_parity = compare_token_lists(read_tokens(ours_tok_path), read_tokens(off_tok_path))
        for row in rows:
            row["token_exact"] = token_parity["exact"]
            row["token_matches"] = token_parity["matches"]
            row["token_total"] = token_parity["total"]

    ours_log_path = ours_round1_dir / f"{stem}.logits.f32"
    off_log_path = (
        baseline["logits_path"]
        if baseline and baseline.get("logits_path")
        else off_round1_dir / f"{stem}.logits.f32"
    )
    if ours_log_path.is_file() and off_log_path and off_log_path.is_file():
        logit_parity = compare_logits_f32(ours_log_path, off_log_path)
        for row in rows:
            row["logits_max_abs_diff"] = f"{logit_parity['max_abs_diff']:.6e}"
            row["logits_mean_abs_diff"] = f"{logit_parity['mean_abs_diff']:.6e}"

    with (args.output_dir / "llm_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    reference_md, reference_matches = reference_rows.reference_section(
        reference_path, args.name, ours_median_tok_s(rows), "llm"
    )
    summary = {
        "model": args.name,
        "mock": args.mock,
        "official_version": args.official_version,
        "rows": rows,
        "token_parity": token_parity,
        "logit_parity": logit_parity,
        "reference_rows": reference_matches,
    }
    (args.output_dir / "llm_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    report_md = render_markdown(rows, token_parity, logit_parity, args.official_version)
    if reference_md:
        report_md += "\n" + reference_md
    (args.output_dir / "llm_report.md").write_text(report_md, encoding="utf-8")
    print(report_md, end="")

    if logit_parity is not None and logit_parity["max_abs_diff"] > args.max_abs_diff_tol:
        print(
            f"bench_llm: logit parity failed max_abs_diff={logit_parity['max_abs_diff']:.6e} "
            f"> tol={args.max_abs_diff_tol:.6e}",
            file=sys.stderr,
        )
        return 1
    if args.require_token_exact and token_parity is not None and not token_parity["exact"]:
        print(
            f"bench_llm: token parity failed ({token_parity['matches']}/{token_parity['total']})",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
