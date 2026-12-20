# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Hardware-free tests for the DX-M1 comparison benchmark harness."""

from __future__ import annotations

from array import array
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

BENCH_DIR = Path(__file__).resolve().parent.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_llm  # noqa: E402
import bench_vision  # noqa: E402


class VisionBenchTests(unittest.TestCase):
    def test_parse_dx_open_rt_bench(self) -> None:
        sample = "device_bytes=1234\nwarmup=10 loops=100 mean_ms=2.154000 fps=464.252553 device_ms=1.810000\n"
        parsed = bench_vision.parse_dx_open_rt_bench(sample)
        self.assertAlmostEqual(parsed["mean_ms"], 2.154, places=6)
        self.assertAlmostEqual(parsed["fps"], 464.252553, places=6)
        self.assertAlmostEqual(parsed["device_ms"], 1.81, places=6)

    def test_parse_dxrun_output(self) -> None:
        parsed = bench_vision.parse_dxrun_output("Average FPS : 415.72\nAverage inference time: 2.405 ms\n")
        self.assertAlmostEqual(parsed["fps"], 415.72, places=2)
        self.assertAlmostEqual(parsed["mean_ms"], 2.405, places=3)

    def test_parse_dxcli_and_thermal_gate(self) -> None:
        temp, clk = bench_vision.parse_dxcli_status("Device 0: Temperature: 62.5 C, NPU Clock: 1000 MHz")
        self.assertEqual(temp, 62.5)
        self.assertEqual(clk, 1000)
        self.assertTrue(bench_vision.evaluate_thermal_gate(62.5, 74.0, 1000, 70.0, 85.0, 1000, False))
        self.assertFalse(bench_vision.evaluate_thermal_gate(71.0, 74.0, 1000, 70.0, 85.0, 1000, False))
        self.assertFalse(bench_vision.evaluate_thermal_gate(62.0, 85.0, 1000, 70.0, 85.0, 1000, False))
        self.assertFalse(bench_vision.evaluate_thermal_gate(62.0, 78.0, 800, 70.0, 85.0, 1000, False))

    def test_parity_exact_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ours = root / "ours"
            off = root / "off"
            ours.mkdir()
            off.mkdir()
            vals_a = array("f", [1.0, -2.5, 3.25, 0.0])
            vals_b = array("f", [1.0, -2.5, 3.25, 0.0])
            vals_c = array("f", [1.0, -2.5, 3.50, 0.0])
            if sys.byteorder != "little":
                vals_a.byteswap()
                vals_b.byteswap()
                vals_c.byteswap()
            (ours / "out_0.bin").write_bytes(vals_a.tobytes())
            (off / "out_0.bin").write_bytes(vals_b.tobytes())

            exact = bench_vision.compare_output_dirs(ours, off)
            self.assertTrue(exact["bit_exact"])
            self.assertEqual(exact["max_abs_diff"], 0.0)

            (off / "out_0.bin").write_bytes(vals_c.tobytes())
            diff = bench_vision.compare_output_dirs(ours, off)
            self.assertFalse(diff["bit_exact"])
            self.assertAlmostEqual(diff["max_abs_diff"], 0.25, places=6)

    def test_mock_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "vision_mock"
            rc = bench_vision.main(["--mock", "--rounds", "2", "--output-dir", str(out)])
            self.assertEqual(rc, 0)
            summary = json.loads((out / "vision_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(summary["rows"]), 4)
            self.assertTrue(summary["parity"]["bit_exact"])
            self.assertEqual(summary["parity"]["max_abs_diff"], 0.0)
            self.assertTrue((out / "vision_results.csv").is_file())
            self.assertTrue((out / "vision_report.md").is_file())

            dry_rc = bench_vision.main(["--dry-run", "--rounds", "2", "--output-dir", str(Path(tmp) / "dry")])
            self.assertEqual(dry_rc, 0)


class LlmBenchTests(unittest.TestCase):
    def test_parse_dx_open_llm_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            bench_llm.write_mock_llm_run(out, "prompt", 270.0, 40.0, 16, write_logits=False)
            parsed = bench_llm.parse_dx_open_llm_csv(out / "prompt.csv")
            self.assertAlmostEqual(parsed["ttft_ms"], 270.0, places=4)
            self.assertAlmostEqual(parsed["tpot_ms"], 40.0, places=4)
            self.assertAlmostEqual(parsed["decode_tok_s"], 25.0, places=4)
            self.assertEqual(int(parsed["decode_steps"]), 15)

    def test_mock_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "llm_mock"
            rc = bench_llm.main(["--mock", "--rounds", "2", "--max-new", "32", "--output-dir", str(out)])
            self.assertEqual(rc, 0)
            summary = json.loads((out / "llm_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(summary["rows"]), 4)
            self.assertTrue(summary["token_parity"]["exact"])
            self.assertEqual(summary["token_parity"]["matches"], 32)
            self.assertTrue(summary["logit_parity"]["bit_exact"])
            self.assertEqual(summary["logit_parity"]["max_abs_diff"], 0.0)

            dry_rc = bench_llm.main(["--dry-run", "--rounds", "2", "--output-dir", str(Path(tmp) / "dry")])
            self.assertEqual(dry_rc, 0)


class WrapperScriptTests(unittest.TestCase):
    def test_run_compare_mock_and_dry_run(self) -> None:
        script = BENCH_DIR / "run_compare.sh"
        with tempfile.TemporaryDirectory() as tmp:
            mock_dir = Path(tmp) / "all_mock"
            proc = subprocess.run(
                ["bash", str(script), "--mode", "all", "--mock", "--rounds", "2", "--max-new", "16", "--output-dir", str(mock_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue((mock_dir / "comparison.md").is_file())
            self.assertTrue((mock_dir / "vision" / "vision_results.csv").is_file())
            self.assertTrue((mock_dir / "llm" / "llm_results.csv").is_file())

            dry = subprocess.run(
                ["bash", str(script), "--mode", "all", "--dry-run", "--rounds", "2", "--output-dir", str(Path(tmp) / "dry")],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(dry.returncode, 0, msg=dry.stderr)
            self.assertIn("[dry-run]", dry.stdout)


if __name__ == "__main__":
    unittest.main()
