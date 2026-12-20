<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DX-M1 comparison benchmark harness

Compares `dx_open_rt` and `dx_open_llm` (`dx_open_vlm`) against stock `DX-RT` (`dxrun` or Python `dx_engine`, plus an official LLM command or baseline) on the same DEEPX DX-M1 card. Each run writes CSV, JSON, and Markdown summaries with latency, throughput, thermal and clock status around timed windows, and exact output parity (`max_abs_diff`, `mean_abs_diff`, and SHA-256 match).

Full measurement boundaries and thermal gating rules live in [docs/benchmark-method.md](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/benchmark-method.md).

## Scripts

| File | Role |
| --- | --- |
| `bench_vision.py` | Same-card vision comparison (`dx_open_rt` vs stock `dxrun` or `dx_engine`) with alternating rounds, `dxcli -s` thermal gating, and float32/byte output `max_abs_diff` parity |
| `bench_llm.py` | Same-card LLM/VLM comparison (`dx_open_llm` / `dx_open_vlm` vs stock runner or baseline JSON/CSV) for 128-in / 128-out greedy decode (MTP off), token parity, and float32 logit `max_abs_diff` |
| `run_compare.sh` | Exclusive-device wrapper (`fuser /dev/dxrt0`) running vision, LLM, or both and assembling `<output-dir>/comparison.md` |
| `tests/test_bench.py` | Hardware-free `unittest` suite exercising `--mock`, `--dry-run`, output parsers, thermal gating, and `max_abs_diff` tolerance enforcement |

## Hardware-free checks

Both scripts and the wrapper run without a DX-M1 card under `--dry-run` (prints planned commands without opening `/dev/dxrt0`) or `--mock` (executes the full timing, parity, CSV, and Markdown pipeline on synthetic outputs):

```sh
python3 bench/bench_vision.py --mock --output-dir /tmp/dx-bench-mock/vision
python3 bench/bench_llm.py --mock --output-dir /tmp/dx-bench-mock/llm
bash bench/run_compare.sh --mode all --mock --output-dir /tmp/dx-bench-mock/all
bash bench/run_compare.sh --mode all --dry-run --output-dir /tmp/dx-bench-dry

PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s bench/tests -t . -v
```

## Live same-card comparison

Confirm `/dev/dxrt0` is idle (`fuser /dev/dxrt0` empty) and that the card starts at or below 70 °C at 1000 MHz. Only one process may hold `/dev/dxrt0` at a time.

### Vision (`dx_open_rt` vs stock `DX-RT`)

```sh
# Compare identical .dxnn graph and raw input tensors (<tensor>_0.bin)
python3 bench/bench_vision.py \
  --model /path/to/resnet50.dxnn \
  --inputs /path/to/inputs \
  --official-backend dxrun \
  --rounds 2 --loops 100 --seconds 5 \
  --output-dir /tmp/dx-bench-vision

# Use --official-backend python (dx_engine) to capture stock float32 outputs
# and enforce bit-exact max_abs_diff == 0.0 against dx_open_rt
python3 bench/bench_vision.py \
  --model /path/to/resnet50.dxnn \
  --inputs /path/to/inputs \
  --official-backend python \
  --frames 4 --max-abs-diff-tol 0.0 \
  --rounds 2 --loops 100 \
  --output-dir /tmp/dx-bench-vision-parity
```

### LLM / VLM (`dx_open_llm` vs stock `DX-RT`)

```sh
# Compare against a local stock command (placeholders: {ids}, {output_dir}, {max_new})
python3 bench/bench_llm.py \
  --name LFM3-1.7B \
  --pack /path/to/pack --graphs /path/to/graphs --ids /path/to/prompt_128.ids \
  --lfm3 --prefill --fast --spin-us 2000 --threads 4 --max-new 128 \
  --official-cmd "/path/to/official_llm_runner --ids {ids} --out {output_dir} --max-new {max_new}" \
  --rounds 3 \
  --output-dir /tmp/dx-bench-llm

# Or compare against a recorded baseline JSON file (ttft_ms, tpot_ms, tokens, logits)
python3 bench/bench_llm.py \
  --name Qwen3-0.6B \
  --pack /path/to/pack --graphs /path/to/graphs --ids /path/to/prompt_128.ids \
  --prefill --fast --spin-us 2000 --threads 6 --max-new 128 \
  --official-baseline /path/to/official_baseline.json \
  --rounds 5 \
  --output-dir /tmp/dx-bench-llm
```

### Combined wrapper

```sh
bash bench/run_compare.sh --mode all \
  --model /path/to/resnet50.dxnn --inputs /path/to/inputs \
  --pack /path/to/pack --graphs /path/to/graphs --ids /path/to/prompt_128.ids \
  --lfm3 --prefill --rounds 2 --output-dir /tmp/dx-bench-all
```

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
