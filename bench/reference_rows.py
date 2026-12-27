# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Recorded DX-M1 reference rows (bench/reference/*.csv) and their report sections."""

from __future__ import annotations

import csv
from pathlib import Path
import re
from typing import Any


REFERENCE_DIR = Path(__file__).resolve().parent / "reference"
VISION_CSV = REFERENCE_DIR / "vision.csv"
LLM_CSV = REFERENCE_DIR / "llm.csv"


def normalize_name(name: str) -> str:
    """Match key: drop any `org/` prefix, lowercase, keep only letters and digits."""
    base = name.rsplit("/", 1)[-1]
    return re.sub(r"[^0-9a-z]", "", base.lower())


def parse_value(text: str) -> float | None:
    """Parse `12.3` or a two-round range `1159.9-1163.4` (midpoint); blank gives None."""
    text = (text or "").strip()
    if not text:
        return None
    match = re.fullmatch(r"([0-9.]+)\s*-\s*([0-9.]+)", text)
    if match:
        return (float(match.group(1)) + float(match.group(2))) / 2.0
    return float(text)


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def match_rows(rows: list[dict[str, str]], name: str) -> list[dict[str, str]]:
    key = normalize_name(name)
    return [row for row in rows if normalize_name(row["model"]) == key]


def _cell(text: str) -> str:
    return text.strip() if text and text.strip() else "-"


def _ratio(measured: float | None, row: dict[str, str], field: str) -> str:
    recorded = parse_value(row.get(field, ""))
    if measured is None or recorded is None or recorded <= 0 or row.get("comparable") != "yes":
        return "-"
    return f"{measured / recorded:.3f}x"


def render_vision(matches: list[dict[str, str]], measured_ours_fps: float | None) -> str:
    lines = [
        "## Reference rows (`bench/reference/vision.csv`)",
        "",
        "| Basis | Ours artifact | Ours FPS | Vendor FPS | Speedup | Ours quality | Vendor quality | This run / recorded ours | Date |",
        "| --- | --- | ---: | ---: | --- | --- | ---: | --- |",
    ]
    for row in matches:
        lines.append(
            f"| {row['basis']} | {_cell(row['ours_artifact'])} | {_cell(row['ours_fps'])} | "
            f"{_cell(row['vendor_fps'])} | {_cell(row['speedup'])}x | {_cell(row['ours_quality'])} | "
            f"{_cell(row['vendor_quality'])} | {_ratio(measured_ours_fps, row, 'ours_fps')} | {row['date']} |"
        )
    lines.extend(["", "Conditions:", ""])
    lines.extend(f"- {row['basis']} ({row['date']}): {row['conditions']}" for row in matches)
    return "\n".join(lines) + "\n"


def render_llm(matches: list[dict[str, str]], measured_ours_tok_s: float | None) -> str:
    lines = [
        "## Reference rows (`bench/reference/llm.csv`)",
        "",
        "| Basis | Build | Ours tok/s | Vendor tok/s | Ours TPOT (ms) | Vendor TPOT (ms) | Ours TTFT (ms) | Vendor TTFT (ms) | Speedup | Quality | This run / recorded ours | Date |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |",
    ]
    for row in matches:
        speedup = f"{row['speedup']}x" if row["speedup"] else "-"
        lines.append(
            f"| {row['basis']} | {_cell(row.get('build_status', ''))} | {_cell(row['ours_tok_s'])} | {_cell(row['vendor_tok_s'])} | "
            f"{_cell(row['ours_tpot_ms'])} | {_cell(row['vendor_tpot_ms'])} | {_cell(row['ours_ttft_ms'])} | "
            f"{_cell(row['vendor_ttft_ms'])} | {speedup} | {_cell(row['quality'])} | "
            f"{_ratio(measured_ours_tok_s, row, 'ours_tok_s')} | {row['date']} |"
        )
    lines.extend(["", "Conditions:", ""])
    for row in matches:
        source = f" [Source]({row['source']})" if row.get("source") else ""
        lines.append(f"- {row['basis']} ({row['date']}): {row['conditions']}{source}")
    return "\n".join(lines) + "\n"


def describe(matches: list[dict[str, str]], value_field: str, unit: str) -> list[str]:
    """One line per matched row for --dry-run output."""
    vendor_field = value_field.replace("ours_", "vendor_", 1)
    lines = []
    for row in matches:
        measurements = f"ours {_cell(row[value_field])} {unit}"
        if row.get(vendor_field):
            measurements += f", vendor {row[vendor_field]} {unit}"
        build = f", {row['build_status']}" if row.get("build_status") else ""
        speedup = f", speedup {row['speedup']}x" if row["speedup"] else ""
        lines.append(
            f"[reference] {row['basis']} {row['model']}: {measurements}{speedup}{build} ({row['date']})"
        )
    return lines


def reference_section(
    path: Path | None,
    name: str,
    measured: float | None,
    kind: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Return (markdown, matched rows) for a model name; empty when nothing matches."""
    if path is None or not path.is_file():
        return "", []
    matches = match_rows(load_rows(path), name)
    if not matches:
        return "", []
    render = render_vision if kind == "vision" else render_llm
    return render(matches, measured), matches
