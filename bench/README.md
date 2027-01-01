<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DX-M1 comparison benchmark

Runs the same `.dxnn` and input tensors through `dx_open_rt` and DEEPX DX-RT 3.5.0 on one DX-M1, batch one, one request in flight, 10 warmups, in alternating order. Results go to CSV, JSON and Markdown: latency, FPS, model hash, temperatures, clocks and output parity ([method](../docs/benchmark-method.md)).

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

`--name` (or `--vision-name` in the wrapper) selects recorded rows by model name, ignoring case, punctuation and any `org/` prefix. For rows marked `comparable=yes` the report also gives this run's throughput divided by the recorded one. `--reference FILE` on `bench_vision.py` and `bench_llm.py` points at another CSV, and `--no-reference` drops the section.

`same-file` rows used the same DXNN on both stacks, `results` rows each stack's own build or a published figure.

### Same file on both stacks (2026-12-14, driver 3.0.0)

Vision rows ran batch 1 with one request in flight (10 warmups, 100 iterations) against the stock DX-RT Python binding. LLM rows decoded greedily over 4 to 8 prompts.

The openpilot rows time the model graph alone; camera warp and output decoding run on the host CPU. The LLM decode table includes host CPU work: token embedding, attention, KV cache and sampling.

| Model | Ours | Speedup vs stock DX-RT | Output parity (`max_abs_diff` 0) |
| --- | ---: | ---: | --- |
| ResNet-50 | 464.04 FPS | 1.12x | 40 frames |
| MobileNetV2 | 1,234.32 FPS | 1.25x | 40 frames |
| YOLO11n | no timing | - | 5 frames, 3 outputs each |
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

### LLM and VLM against DEEPX's published figures

Across 19 published packs, 12 have lower TPOT, 6 have lower TTFT, and 4 have both against DEEPX v0.4.3 alpha. DEEPX used an Intel Core Ultra 7 265K. The published packs ran on a Ryzen 5 9600X. The pack runs and DEEPX used 128 prompt tokens. Decode timing uses 128 output tokens except for the published Qwen3.5-4B pack, which used 32. [DEEPX v0.4.3 alpha](https://community.deepx.ai/t/dx-m1-llm-vlm-benchmark-results-alpha-dx-m1-llm-software-v0-4-3/88)

| Model | Build | TTFT (ms) | TPOT (ms) | DEEPX TTFT (ms) | DEEPX TPOT (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX/blob/9169fa1e1b5eb81bbb206a4d472014774bdc4f83/BENCHMARKS.md#L16) | published pack | 175.67 | 24.03 | 260 | 22.6 |
| [MiniCPM5-1B](https://huggingface.co/Xylolabs/MiniCPM5-1B-DEEPX/blob/d39fe7bb79a8b928f88228b42b2ee2bf334192a5/BENCHMARKS.md#L15) | published pack | 220.5 | 24.15 | 259 | 26.5 |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-DEEPX/blob/553a6be3c1be8fde6127575f02b15aa552280903/BENCHMARKS.md#L13) | published pack | 290.7 | 36.00 | 188 | 30.1 |
| [LFM2.5-1.2B-Thinking](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-DEEPX/blob/41d351b9a9d6d60d3d56a59b55d0567623a066ff/BENCHMARKS.md#L13) | published pack | 288.1 | 36.16 | 187 | 30.1 |
| [Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DEEPX/blob/e9b3619f46b1a55751d138b562e3353bd93bea65/BENCHMARKS.md#L21) | published pack | 482.3 | 29.37 | 249 | 32.4 |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX/blob/2ccf9fd57de82bd1b1a42d38efbaab23dd2c95d5/BENCHMARKS.md#L34) | published pack | 267.7 | 40.13 | 286 | 45.1 |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-DEEPX/blob/de227005d2365e5a1394d3d6fd0fe111a8c29a37/BENCHMARKS.md#L15) | published pack | 415.2 | 42.07 | 373 | 46.9 |
| [MiniCPM5-2B](https://huggingface.co/Xylolabs/MiniCPM5-2B-DEEPX/blob/d86c2b8e28047577896e544329dbcc11c8f17530/BENCHMARKS.md#L15) | published pack | 537.0 | 55.94 | 527 | 61.2 |
| [LFM2.5-2.6B](https://huggingface.co/Xylolabs/LFM2.5-2.6B-DEEPX/blob/efebcba29f718e73ea51eccafbb9438bbb67e903/BENCHMARKS.md#L13) | published pack | 584.7 | 75.57 | 380 | 66.7 |
| [Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-DEEPX/blob/c82723352f33d8b80e7357c99d07e77afb273bcc/BENCHMARKS.md#L13) | published pack | 699.5 | 87.74 | 590 | 79.4 |
| [Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-DEEPX/blob/92f8b59e334f8fec68795b4799e755b472d513a2/BENCHMARKS.md#L21) | published pack | 243.4 | 21.99 | 372 | 25.1 |
| [Qwen3-VL-2B-Instruct](https://github.com/XylolabsInc/npu-benchmarks/blob/9516d28ecb1a5e5a1c8c05ab79d3f9b67fd3ab31/data/deepx-dx-m1-open-runtime.csv#L127) | published pack | 615.33 | 44.61 | 349 | 45.6 |
| [Qwen3.5-2B](https://github.com/XylolabsInc/npu-benchmarks/blob/9516d28ecb1a5e5a1c8c05ab79d3f9b67fd3ab31/data/deepx-dx-m1-open-runtime.csv#L128) | published pack | 743.52 | 47.29 | 462 | 49.5 |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/Gemma-4-E2B-DEEPX/blob/06032c233bbf19e27d38038454bce845386da762/BENCHMARKS.md#L34) | published pack | 424.7 | 69.46 | 747 | 64.7 |
| [LFM3-VL-2B](https://github.com/XylolabsInc/npu-benchmarks/blob/9516d28ecb1a5e5a1c8c05ab79d3f9b67fd3ab31/data/deepx-dx-m1-open-runtime.csv#L129) | published pack | 293.99 | 42.84 | 286 | 45.1 |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-DEEPX/blob/53735bf16ec8f29983fcd891be677c4b81f71ab7/BENCHMARKS.md#L52) | published pack | 1583.8 | 89.90 | 803 | 88.6 |
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Instruct-DEEPX/blob/59d92946113ec2382c19682e41823a32f1d73437/BENCHMARKS.md#L21) | published pack | 1635.7 | 87.31 | 751 | 87.7 |
| [Qwen3.5-4B](https://huggingface.co/Xylolabs/Qwen3.5-4B-DEEPX/blob/33287162f1236d182510a2616adc762426cbf9c7/BENCHMARKS.md#L29) | published pack | 1582.9 | 92.19 | 1113 | 94.1 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-DEEPX/blob/87896e93a77459f4d23b6202e72695eef8ea3eed/BENCHMARKS.md#L22) | published pack | 915.1 | 103.39 | 1093 | 106.7 |

The rows of LFM2.5, MiniCPM5, Llama-3.2-3B and Qwen3-1.7B are from 28 December 2026 with `dx-open-runtime` v0.7.4, which runs two prompt graphs at a time.

Qwen3.5-4B's decode figure uses 32 output tokens. Its first-token time uses the 16-row prompt graphs. Gemma 4 E4B uses the three-core graphs of 27 December, medians of four runs with a test build of v0.7.3; one run with the release gave 917.9 ms and 102.99 ms per token. The graphs before that took 1,026.8 ms and 107.5 to 108.2 ms.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
