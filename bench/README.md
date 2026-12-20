<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DX-M1 comparison benchmark harness

Compares `dx_open_rt` and `dx_open_llm` (`dx_open_vlm`) against stock DEEPX `DX-RT` (`dxrun` or Python `dx_engine`, plus an official LLM command or baseline) on the same `.dxnn` files and the same DX-M1 card. Each run writes CSV, JSON, and Markdown summaries with latency, throughput, thermal and clock status around timed windows, exact output parity (`max_abs_diff`, `mean_abs_diff`, and SHA-256 match), and the recorded [reference rows](#reference-rows) for the same model. The reference rows used DX-RT 3.5.1; pass `--official-version` to label your own runs.

Full measurement boundaries and thermal gating rules live in [docs/benchmark-method.md](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/benchmark-method.md).

## Scripts

| File | Role |
| --- | --- |
| `bench_vision.py` | Same-card vision comparison (`dx_open_rt` vs stock `dxrun` or `dx_engine`) with alternating rounds, `dxcli -s` thermal gating, and float32/byte output `max_abs_diff` parity |
| `bench_llm.py` | Same-card LLM/VLM comparison (`dx_open_llm` / `dx_open_vlm` vs stock runner or baseline JSON/CSV) for 128-in / 128-out greedy decode (MTP off), token parity, and float32 logit `max_abs_diff` |
| `run_compare.sh` | Exclusive-device wrapper (`fuser /dev/dxrt0`) running vision, LLM, or both and assembling `<output-dir>/comparison.md` |
| `reference/vision.csv`, `reference/llm.csv` | Recorded DX-M1 measurements that reports and `--dry-run` print next to a run of the same model |
| `reference_rows.py` | Loads the reference CSVs, matches them by model name, and renders the report section |
| `tests/test_bench.py` | Hardware-free `unittest` suite exercising `--mock`, `--dry-run`, output parsers, thermal gating, reference rows, and `max_abs_diff` tolerance enforcement |

## Hardware-free checks

Both scripts and the wrapper run without a DX-M1 card under `--dry-run` (prints the exact `dx_open_rt`, `dxrun`, and `dx_open_llm` command lines plus matching reference rows, without opening `/dev/dxrt0`) or `--mock` (executes the full timing, parity, CSV, and Markdown pipeline on synthetic outputs):

```sh
python3 bench/bench_vision.py --mock --output-dir /tmp/dx-bench-mock/vision
python3 bench/bench_llm.py --mock --output-dir /tmp/dx-bench-mock/llm
bash bench/run_compare.sh --mode all --mock --output-dir /tmp/dx-bench-mock/all

bash bench/run_compare.sh --mode all --dry-run \
  --model /path/to/resnet50.dxnn --inputs /path/to/inputs --vision-name ResNet-50 \
  --name LFM3-1.7B --pack /path/to/pack --graphs /path/to/graphs --ids /path/to/prompt_128.ids \
  --lfm3 --prefill --output-dir /tmp/dx-bench-dry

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
  --name ResNet-50 --official-version 3.5.1 \
  --official-backend dxrun \
  --rounds 2 --loops 100 --seconds 5 \
  --output-dir /tmp/dx-bench-vision

# Use --official-backend python (dx_engine) to capture stock float32 outputs
# and enforce bit-exact max_abs_diff == 0.0 against dx_open_rt
python3 bench/bench_vision.py \
  --model /path/to/resnet50.dxnn \
  --inputs /path/to/inputs \
  --name ResNet-50 --official-version 3.5.1 \
  --official-backend python \
  --frames 4 --max-abs-diff-tol 0.0 \
  --rounds 2 --loops 100 \
  --output-dir /tmp/dx-bench-vision-parity
```

### LLM / VLM (`dx_open_llm` vs stock `DX-RT`)

```sh
# Compare against a local stock command (placeholders: {ids}, {output_dir}, {max_new})
python3 bench/bench_llm.py \
  --name LFM3-1.7B --official-version 3.5.1 \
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
bash bench/run_compare.sh --mode all --official-version 3.5.1 \
  --model /path/to/resnet50.dxnn --inputs /path/to/inputs --vision-name ResNet-50 \
  --name LFM3-1.7B --pack /path/to/pack --graphs /path/to/graphs --ids /path/to/prompt_128.ids \
  --lfm3 --prefill --rounds 2 --output-dir /tmp/dx-bench-all
```

## Reference rows

`--name` (or `--vision-name` in the wrapper) selects rows by model name, ignoring case, punctuation, and any `org/` prefix. Reports list every matching row. When a row is marked `comparable=yes`, they also give this run's ours throughput divided by the recorded ours value. `--reference FILE` points at another CSV, and `--no-reference` drops the section.

Rows come in two kinds. `same-file` rows ran one DXNN file on both stacks, which is what this harness does. `results` rows compare our best build with DEEPX's own file or published figure, so the two sides used different artifacts. Speedup is ours over vendor: FPS for vision, decode speed for LLMs.

### Same file on both stacks (2026-12-14, driver 3.0.0)

Vision rows ran batch 1 with one request in flight (10 warmups, 100 iterations) against the stock DX-RT Python binding. LLM rows decoded greedily over 4 to 8 prompts.

| Model | Ours | Speedup vs stock DX-RT | Output parity (`max_abs_diff` 0) |
| --- | ---: | ---: | --- |
| ResNet-50 | 464.04 FPS | 1.12x | 40 frames |
| MobileNetV2 | 1,234.32 FPS | 1.25x | 40 frames |
| YOLO11n | 96.03 FPS | 1.30x | 5 frames, 3 outputs each |
| openpilot Springbock (driving policy) | 95.64 FPS | 1.20x | 30 replay frames |
| openpilot Super Leicht 2 (driver monitoring) | 98.46 FPS | 1.24x | 30 replay frames |
| LFM3-1.7B | 17.75 tok/s (56.32 ms/token) | 1.43x (DX-RT 3.5.1: 12.45 tok/s) | 38,656,000 logits |
| Qwen3-0.6B | 36.36 tok/s (27.50 ms/token) | 1.55x | 18,840,064 logits |
| SmolLM2-135M-Instruct | 63.69 tok/s (15.70 ms/token) | 1.77x (35.94 tok/s) | 6,782,976 logits |

### Vision against DEEPX's Q-Lite files (DX-RT 3.5.1, driver 3.2.2)

Both stacks used all three cores with six requests in flight, 5 s windows, and alternating cool holds (start at or below 70 °C, 1000 MHz). Accuracy uses ImageNet val at 5 images per class (top-1) or the first 500 COCO val2017 images (mAP).

| Model | Ours artifact | Ours FPS | DX-RT FPS | Ours accuracy | DEEPX Q-Lite accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| YOLOv8n | DX-COM 2.5.1, split class head | 506.02 | 458.14 | 39.92 mAP | 40.01 mAP |
| YOLOv8s | DX-COM 2.5.1, Q-Lite settings | 365.06 | 364.15 | 48.33 mAP | 47.99 mAP |
| YOLO11n | DX-COM 2.5.1, split class head | 432.86 | 420.90 | 41.90 mAP | 41.97 mAP |
| YOLO11s | DX-COM 2.5.1, Q-Lite settings | 256.10 | 257.46 | - | - |
| ResNet-50 | W6 GPTQ repack | 1,196.28 | 1,077.17 | 81.02% | 81.06% |
| MobileNetV2 | W6 GPTQ repack | 3,606.41 | 3,571.97 | 72.78% | 72.64% |
| ResNet-50 | `dxcc cnn` | 1,159.9 to 1,163.4 | 1,048.3 to 1,077.0 | 81.14% | 81.06% |
| MobileNetV2 | `dxcc cnn` | 4,001.4 to 4,002.1 | 3,479.4 to 3,488.5 | 73.28% | 72.64% |

### LLM and VLM against DEEPX's published figures (driver 3.2.2)

128-token prompt, 128 greedy tokens, `--prefill --fast --spin-us 2000`, cool start. Ours is the median of 10 trials (5 for the 4B W6 builds). DEEPX's figures come from its DX-M1 LLM Software v0.4.3 alpha results on an Intel Core Ultra 7 265K host. Qwen3.5-0.8B, Qwen3.5-2B and gemma-4-E2B-it ran on a separate decoder build that has not moved to `dx_open_vlm` yet, so their rows are marked `comparable=no`.

| Model | Ours tok/s | DEEPX tok/s | Ours TTFT (ms) | DEEPX TTFT (ms) |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 61.75 | 58.30 | 144.0 | 148.0 |
| Qwen3-0.6B | 46.43 | 44.20 | 171.2 | 260.0 |
| MiniCPM5-1B | 38.48 | 37.80 | 227.4 | 259.0 |
| LFM2.5-1.2B-Instruct | 33.25 | 33.20 | 174.6 | 188.0 |
| LFM2.5-1.2B-Thinking | 33.28 | 33.20 | 175.9 | 187.0 |
| Llama-3.2-1B-Instruct | 31.07 | 30.80 | 173.8 | 249.0 |
| Qwen2.5-1.5B-Instruct | 24.25 | 24.10 | 271.8 | 322.0 |
| LFM3-1.7B | 22.27 | 22.20 | 267.6 | 286.0 |
| Qwen3-1.7B | 22.10 | 21.30 | 290.1 | 373.0 |
| MiniCPM5-2B | 16.61 | 16.30 | 410.3 | 527.0 |
| LFM2.5-2.6B | 15.01 | 15.00 | 374.8 | 380.0 |
| Llama-3.2-3B-Instruct | 12.61 | 12.60 | 401.9 | 590.0 |
| Qwen3.5-0.8B | 43.62 | 39.80 | 220.4 | 372.0 |
| Qwen3-VL-2B-Instruct | 21.94 | 21.90 | 325.2 | 349.0 |
| Qwen3.5-2B | 20.32 | 20.20 | 370.5 | 462.0 |
| gemma-4-E2B-it | 15.77 | 15.40 | 378.0 | 747.0 |
| LFM3-VL-2B | 22.22 | 22.20 | 262.7 | 286.0 |
| Qwen3-4B (W6) | 11.33 | 11.30 | - | 803.0 |
| Qwen3-VL-4B-Instruct (W6) | 9.78 | 11.40 | - | 751.0 |
| Qwen3.5-4B (W6) | 10.84 | 10.60 | - | 1,113.0 |
| gemma-4-E4B-it (W6) | 9.42 | 9.40 | 11,894 | 1,093.0 |

Per-row quality (WikiText-2 KL or answer checks), TPOT, and build details are in `reference/llm.csv`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
