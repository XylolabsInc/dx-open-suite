<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Results

DX-M1 M.2 module (4 GB, PCIe 3.0 x4), firmware 2.7.6, `dxm1-open` 3.2.2. Hosts: AMD Ryzen 5 9600X, AMD B850, DDR5-5200 (64 GB for vision, 32 GB for LLMs), Ubuntu 26.04.1 LTS with Linux 7.0.0-48-generic. Conditions of the runs: [benchmark method](benchmark-method.md). More models: [npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md).

## Classifiers: `dxcc cnn` and the open runtime against DX-COM and DX-RT

Three cores, two alternating rounds, DEEPX's public Q-Lite files on DX-RT 3.5.1. Accuracy on 5,000 ImageNet images.

| Model | DEEPX (FPS) | Ours (FPS) | Q-Lite top-1 | Q-Pro top-1 | Ours top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 1,048.3 to 1,077.0 | 1,159.9 to 1,163.4 | 81.06% | 81.12% | 81.14% |
| MobileNetV2 | 3,479.4 to 3,488.5 | 4,001.4 to 4,002.1 | 72.64% | 73.04% | 73.28% |

## Detectors: our DX-COM 2.5.1 builds on the open runtime against Q-Lite files on DX-RT

Three cores, median of two rounds. mAP on 500 COCO val2017 images. "Split class head" cuts the 80 classes into 64 and 16, which reads back less padding.

| Detector | DEEPX (FPS) | Ours (FPS) | DEEPX mAP | Ours mAP |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n, split class head | 458.14 | 506.02 | 40.01 | 39.92 |
| YOLOv8s, Q-Lite settings | 364.15 | 365.06 | 47.99 | 48.33 |
| YOLO11n, split class head | 420.90 | 432.86 | 41.97 | 41.90 |

## LLM graphs: DX-COM against `dxcc`, both on the open runtime

Five alternating rounds of 128 tokens.

| Model | DX-COM graphs (tokens/s) | `dxcc` fused graphs (tokens/s) |
| --- | ---: | ---: |
| Qwen3-0.6B | 35.8 | 39.4 |
| LFM3-1.7B | 17.9 | 19.5 |

## LLM decode

128-token prompt, 128 greedy tokens, FP32 KV cache, `dx-open-runtime` before v0.1.2.

| Model and build | Flags | Tokens/s | KL divergence from FP32 |
| --- | --- | ---: | --- |
| [kanana-2-3b-instruct](https://huggingface.co/Xylolabs/kanana-2-3b-instruct-DEEPX), W8 | `--fast --spin-us 2000`, median of 3 | 11.23 | 0.00139 on 8 chat prompts |
| Qwen3-VL-4B-Instruct text decoder, W6, sharded over 3 cores | `--fast --spin-us 2000 --fast-math --threads 4 --async-reap`, median of 5 | 11.37 | - |

The [published Qwen3-VL-4B pack](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Instruct-DEEPX) is the unsharded build.
