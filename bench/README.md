<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DX-M1 comparison benchmark

Run the same `.dxnn` and prepared input tensors through `dx_open_rt` and DEEPX DX-RT 3.5.0 on one DX-M1. Both stacks run batch-one inference with one synchronous request in flight and 10 warmups. The harness alternates run order and records latency, FPS, the model hash, temperatures, clocks, and output parity in CSV, JSON, and Markdown. [Benchmark method](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/benchmark-method.md)

## Dry run

`--dry-run` prints the shell-quoted inference commands in run order and shows any matching reference rows. Placeholder paths work.

```sh
bash bench/run_compare.sh --mode vision --dry-run \
  --model /path/to/resnet50.dxnn --inputs /path/to/inputs \
  --vision-name ResNet-50 --output-dir /tmp/dx-bench-preview
```

Run the report pipeline with synthetic outputs using `--mock`. The test suite exercises the same synthetic path.

```sh
bash bench/run_compare.sh --mode all --mock --output-dir /tmp/dx-bench-mock
make bench-test
```

## Vision

On the DX-M1 host, put `dx_open_rt` on PATH and use a Python environment with NumPy and the `dx_engine` 3.5.0 wheel. Install the matching DX-RT 3.5.0 library. The harness checks both versions. [DX-RT v3.5.0](https://github.com/DEEPX-AI/dx_rt/tree/v3.5.0)

Use `dx_open_rt --inspect model.dxnn` to list the tensor names, shapes, and byte counts. Put the raw tensors in the input directory as `<tensor>_<frame>.bin`. Both runtimes time frame 0 and save the requested frames for parity. For non-FP32 outputs, use `--output-dtype bytes` with `bench/bench_vision.py`.

```sh
bash bench/run_compare.sh --mode vision \
  --model /path/to/resnet50.dxnn --inputs /path/to/inputs \
  --vision-name ResNet-50 --rounds 2 --loops 100 --frames 4 \
  --output-dir /tmp/dx-bench-vision
```

`--official-backend dxrun` runs the same model in the vendor's asynchronous throughput mode using `--seconds`. Use the default Python backend for paired timing and output parity. `--official-version` selects the installed DX-RT version to check.

## LLM and VLM

Supply a stock runner that loads the same graph directory through DX-RT, uses the same prompt IDs and context length, and decodes greedily with MTP off. It writes `<prompt-stem>.csv` using the open runner's timing columns and can emit `.tokens` and `.logits.f32` files for parity. Add `--dry-run` to inspect the expanded commands.

```sh
python3 bench/bench_llm.py \
  --name LFM3-1.7B --official-version 3.5.0 \
  --pack /path/to/pack --graphs /path/to/graphs --ids /path/to/prompt_128.ids \
  --lfm3 --prefill --max-new 128 --rounds 3 \
  --official-cmd '/path/to/stock-runner --graphs {graphs} --ids {ids} --output {output_dir} --max-new {max_new} --ctx {ctx}' \
  --output-dir /tmp/dx-bench-llm
```

`--official-baseline FILE` accepts recorded JSON or CSV timings. `--binary dx_open_vlm` selects the open VLM runner. The wrapper also accepts `--mode llm` and `--mode all`.

## Scripts

| File | Role |
| --- | --- |
| `run_compare.sh` | Checks device occupancy before live runs and collects reports in `comparison.md` |
| `bench_vision.py`, `dx_engine_bench.py` | Compare vision runtimes and check raw output tensors |
| `bench_llm.py` | Compare TTFT, TPOT, decode tok/s, and available token and logit outputs |
| `reference/*.csv`, `reference_rows.py` | Record prior measurements and match rows by model name |

## Reference rows

`--name` (or `--vision-name` in the wrapper) selects rows by model name, ignoring case, punctuation, and any `org/` prefix. Reports list every matching row. When a row is marked `comparable=yes`, they also give this run's ours throughput divided by the recorded ours value. `--reference FILE` points at another CSV, and `--no-reference` drops the section.

The tables preserve the versions and conditions of the recorded runs. `same-file` rows used the same DXNN on both stacks. `results` rows used each stack's own build or a published figure. Speedup is open-stack FPS or decode speed divided by the vendor value. [Suite results](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/results.md)

### Same file on both stacks (2026-12-14, driver 3.0.0)

Vision rows ran batch 1 with one request in flight (10 warmups, 100 iterations) against the stock DX-RT Python binding. LLM rows decoded greedily over 4 to 8 prompts.

| Model | Ours | Speedup vs stock DX-RT | Output parity (`max_abs_diff` 0) |
| --- | ---: | ---: | --- |
| ResNet-50 | 464.04 FPS | 1.12x | 40 frames |
| MobileNetV2 | 1,234.32 FPS | 1.25x | 40 frames |
| YOLO11n | withdrawn (the logged timing was the Springbock entry) | - | 5 frames, 3 outputs each |
| openpilot Springbock (driving policy) | 95.64 FPS | 1.20x | 30 replay frames |
| openpilot Super Leicht 2 (driver monitoring) | 98.46 FPS | 1.24x | 30 replay frames |

| Model | Ours (tok/s) | Ours (ms/token) | DX-RT (tok/s) | Speedup | Matching logits |
| --- | ---: | ---: | ---: | ---: | ---: |
| LFM3-1.7B | 17.75 | 56.32 | 12.45 (3.5.1) | 1.43x | 38,656,000 |
| Qwen3-0.6B | 36.36 | 27.50 | - | 1.55x | 18,840,064 |
| SmolLM2-135M-Instruct | 63.69 | 15.70 | 35.94 | 1.77x | 6,782,976 |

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
