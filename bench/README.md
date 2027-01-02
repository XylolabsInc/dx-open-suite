<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DX-M1 comparison benchmark

Runs the same `.dxnn` and input tensors through `dx_open_rt` and DEEPX DX-RT 3.5.0 on one DX-M1, batch one, one request in flight, 10 warmups, in alternating order. Results go to CSV, JSON and Markdown: latency, FPS, model hash, temperatures, clocks and output parity ([method](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/performance.md#rerunning-a-comparison)).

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

`same-file` rows used the same DXNN on both stacks, `results` rows each stack's own build or a published figure. Across 19 published packs, 12 have lower TPOT, 6 have lower TTFT, and 4 have both against DEEPX v0.4.3 alpha. Full comparison tables and conditions are in [xylo-npu-runtime/BENCHMARKS.md](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/BENCHMARKS.md) and [xylo-npu-runtime/docs/performance.md](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/performance.md).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
