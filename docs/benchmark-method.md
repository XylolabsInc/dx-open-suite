<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Benchmark method

| Measure | What it covers |
| --- | --- |
| Vision throughput (FPS) | Completed frames per second of a saturated run, with input transfer and output readback, without preprocessing and detection postprocessing |
| TTFT | Wall time to the first generated token, without loading the model |
| TPOT | Wall time per generated token after the first |
| Accuracy | Top-1 or mAP with the same pre- and postprocessing on both sides. For LLMs, KL and top-1 agreement with the float model on the same tokens, and greedy answers |

## Vision against DX-RT

1. Same host, card, firmware, driver, core count and sample IDs on both sides. Calibration images are not evaluation images.
2. DEEPX side: public Q-Lite DXNN on DX-RT 3.5.1 with `dxrun -m reference.dxnn -t 5 -b` ([DX-RT CLI](https://github.com/DEEPX-AI/dx_rt#command-line-tools)).
3. Our side: asynchronous submission on three cores, 5-second window, full output readback compared with a synchronous run. Queue depth 6 for detectors and the W6 GPTQ repack classifiers; queue depth is not recorded for the `dxcc cnn` classifier rows.
4. The sides alternate. Each run starts at or below 70 °C and must end below 85 °C at 1,000 MHz.
5. Accuracy on 5,000 ImageNet validation images (5 per class) or the first 500 COCO val2017 IDs.

`dx_open_rt --bench` is a synchronous single-stream loop on frame 0 with 10 warmup runs. Don't compare it with three-core throughput.

## LLMs

Tokenizer, prompt IDs, context length, pack, sampling and decode length are the same on both sides, and the sides alternate for five rounds of 128 tokens. Keep `--trace` off. Record the hashes of the DXNN files and the versions of compiler, runtime, driver and firmware with each result.
