# Benchmark method

Primary vision runs compare `dxcc` graphs on the open submission path against DX-COM Q-Lite graphs on DX-RT on the same DX-M1. Single-variable comparisons (fixed runtime or fixed compiler) are marked in [Results](results.md).

| Measure | Timing or data boundary |
| --- | --- |
| Vision throughput (FPS) | Completions per elapsed second of a saturated run: input transfer, execution, output readback. Excludes dataset preprocessing and detection postprocessing. |
| Device time | Firmware execution time returned on completion; pair with wall time to isolate transfer, dispatch, and host overhead. |
| TTFT | Wall time to first generated token; record model load separately and note batched prefill. |
| TPOT | Wall time per generated token after the first; fix prompt length, decode length, and EOS policy. |
| Accuracy | Classification top-1 or detector mAP with identical pre/postprocessing. For LLMs: logit KL and top-1 vs float on matched tokens, plus greedy task answers. |
| Size | Report DXNN disk bytes, device allocation, and DMA transfer bytes separately, stating included graphs and host tensors. |

Synchronous CLI timings and outputs: [dx_open_rt.rs](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/crates/dx-cli/src/bin/dx_open_rt.rs#L49-L67), [runtime LLM docs](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#llm-decoding).

## Same-host vision comparison

1. Record model revision, input shape, DXNN hashes, compiler/runtime/driver/firmware revisions, host CPU, PCIe link, and graph boundary. Hold host, card, firmware, driver, core count, pre/postprocessing, and evaluation sample IDs/labels fixed; keep calibration disjoint from evaluation.
2. Vendor baseline: public Q-Lite DXNN under DX-RT 3.5.1 via `dxrun -m reference.dxnn -t 5 -b` ([DEEPX DX-RT CLI](https://github.com/DEEPX-AI/dx_rt#command-line-tools)).
3. Open path: async submission across all three cores with staged uploads, one reply worker per core, 5-second window, and full valid output readback matched against sync output (queue depth 6 for detectors, 3 for classifiers).
4. Thermal gate: alternate sides; start at or below 70 °C and finish below 85 °C at 1000 MHz; read status before and after, excluding and logging breaches. [Results](results.md) lists 2-round ranges for classifiers and 2-round medians for detectors.
5. Accuracy: 5,000 ImageNet validation images (5 per class) or the first 500 COCO val2017 IDs through the common detector tail. Compare Q-Pro separately; timed vendor runs use Q-Lite.

Keep model setup and graph upload outside the timed window. Warm up each graph before timing and log warm-up count and queue depth (historical async warm-up count is unresolved). `dx_open_rt --bench` warms up 10 runs, reuses frame 0, and times a synchronous single-stream loop after [the smoke test](getting-started.md#run-a-generated-model); 3-core throughput requires async submission with full readback.

## Isolate changes and log repeats

Hold DXNN and input buffers fixed to isolate runtime changes; hold runtime and host code fixed to isolate compiler changes. Decode differing layouts before comparing logical tensors, and record output byte shifts from detector head splits.

For LLMs, fix tokenizer, prompt IDs, context length, pack, sampling mode, and decode length. Paired projection comparisons alternate five 128-token rounds per side on the open runtime. Run `--trace` separately from greedy timing. Report per-run TTFT, TPOT, device time, graph count, head time, and resident bytes ([compiler BENCHMARKS.md](https://github.com/XylolabsInc/dx-open-compiler/blob/69471355b33a417ce989f00ba1ed3d35915d0f4c/BENCHMARKS.md)).
