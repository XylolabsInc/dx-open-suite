# Benchmark method

The suite pins the software used to build the open stack. The recorded vision results came from a separate device benchmark. Its primary comparison ran our compiled graph and open submission path against a DX-COM graph under DX-RT on the same DX-M1. [Results](results.md) identify the cases that instead kept the runtime or the compiler base fixed.

| Measure | Timing or data boundary |
| --- | --- |
| Vision throughput (FPS) | Completed inferences per elapsed second of a saturated graph run. The timed path includes input transfer, execution and output readback. It excludes dataset preprocessing and detection postprocessing. |
| Device time | Firmware execution time returned with a graph completion. Keep it alongside wall time to expose transfer, dispatch and host overhead. |
| TTFT | Wall time through the first generated token. Record model loading separately and say whether the prompt used batched prefill. |
| TPOT | Wall time per generated token after the first. Report the prompt and decode lengths and use the same end-of-sequence policy. |
| Accuracy | Classification top-1 or detector mAP after the same preprocessing and postprocessing. For LLMs, compare KL and top-1 agreement with float logits on the same token context and report greedy task answers separately. |
| Size | Count DXNN bytes on disk, allocated device bytes or transferred bytes as separate quantities. Record which graphs and host tensors they include. |

The synchronous runtime CLI and LLM driver define their reported timings and output files in [the runtime CLI source](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/crates/dx-cli/src/bin/dx_open_rt.rs#L49-L67) and [the runtime docs](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#llm-decoding). The vision rows use the asynchronous run described below.

## Same-host vision comparison

1. Record the model revision and input shape, the DXNN hashes, compiler and runtime revisions, driver, firmware, host CPU, PCIe link and graph boundary. Hold the host, card, firmware, loaded driver, core count and task preprocessing/postprocessing equal. For an accuracy run, hold the sample IDs and labels equal. Calibration sets can differ between compilers. Document the quantizers and keep calibration samples disjoint from evaluation.
2. Run the public Q-Lite DXNN using the vendor timing path. The lab used DX-RT 3.5.1 and `dxrun -m reference.dxnn -t 5 -b`. DEEPX documents `dxrun` as its latency and throughput tool. [DEEPX DX-RT command-line tools](https://github.com/DEEPX-AI/dx_rt#command-line-tools)
3. Run the open graph using asynchronous submissions across all three cores. The measured open path used staged uploads and one reply worker per core. The detector harness ran with six requests in flight. The final classifier logs record queue depth three. The harness read back the valid output bytes and compared them with a synchronous run to check the output path. Count completions over a five-second window. Use the same input workload and record exactly what bytes and host transforms each implementation includes.
4. Time the two paths in separate holds, alternating the order. The final vision runs started at or below 70 °C and finished below 85 °C at 1000 MHz. Read the status just before and after the measured interval. Exclude a run that breaches the gate or changes frequency, and keep the excluded-run record. The classifier rows in [Results](results.md) show both runs per side as ranges. The detector rows report medians from two rounds.
5. Replay the captured outputs through the same evaluator. The recorded vision evaluation used five images per class from ImageNet validation (5,000 total) or the first 500 COCO val2017 image IDs with the common detector tail. Compare Q-Pro accuracy separately when available. The timed vendor artifacts in the primary comparison are Q-Lite.

Model setup and graph upload belong outside the timed interval. For a reproduction, warm each loaded graph with untimed requests before starting the measurement, recording the warm-up and queue depth. The historical async records establish the timed window and thermal policy. The warm-up count for that harness is unresolved. The public `dx_open_rt --bench` implementation warms up with ten runs, reuses input frame zero and measures a synchronous loop. It can reproduce a single-stream latency check after [the smoke test](getting-started.md#run-a-generated-model). For the three-core figures, reproduce the asynchronous schedule and read back every output.

## Isolate changes and log repeats

Use the same DXNN and input buffers under both runtimes when measuring runtime effects. Use the same runtime and host code with the two graph builds when measuring compiler effects. Run the complete pairs for the stack comparison. When output layouts differ, compare the same logical tensors after decoding the layouts. A detector head split can change the actual output transfer size. Record this as part of the result.

For LLMs, fix the tokenizer, prompt IDs, context length, model pack, sampling mode and output length before timing. A recorded same-host projection comparison uses the open runtime for both builds and alternates five 128-token runs per side. Use `--trace` and reference IDs for accuracy separately from greedy timing, since tracing changes the work on the host. Report per-run TTFT, TPOT, device time, graph count, head time and resident bytes when available. The [compiler timing record](https://github.com/XylolabsInc/dx-open-compiler/blob/69471355b33a417ce989f00ba1ed3d35915d0f4c/BENCHMARKS.md) describes the exact model paths, trace sets and timing series.
