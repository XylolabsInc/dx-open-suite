# Comparison results

Host: AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). Accelerator: DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s), firmware 2.7.6, `dxm1-open 3.2.2`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/dx-m1-runtime-comparison-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../assets/dx-m1-runtime-comparison-light.png">
  <img alt="DEEPX DX-M1 open runtime vs vendor DX-RT comparison" src="../assets/dx-m1-runtime-comparison-light.png" width="100%">
</picture>

## Open compiler and runtime versus DX-COM and DX-RT

All three cores under the [cool-gated vision method](benchmark-method.md#same-host-vision-comparison). Open path: `dxcc cnn` (RGB stem, resident schedule, queue depth 3; MobileNetV2 uses GPTQ and bias correction). Vendor path: Q-Lite DXNN under DX-RT 3.5.1. FPS ranges span two alternating rounds; accuracy uses the 5,000-image ImageNet subset ([compiler results](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/results.md)).

| Model | Q-Lite DXNN + DX-RT (FPS) | dxcc + open runtime (FPS) | Q-Lite top-1 | Q-Pro top-1 | dxcc top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 1048.3 to 1077.0 | 1159.9 to 1163.4 | 81.06% | 81.12% | 81.14% |
| MobileNetV2 | 3479.4 to 3488.5 | 4001.4 to 4002.1 | 72.64% | 73.04% | 73.28% |

## Detector transfer experiment

DX-COM 2.5.1 variants on the open runtime vs public Q-Lite DXNN on DX-RT (same board). Head-split variants split 80 classes into 64 + 16 to cut FP32 output padding while preserving logical outputs. FPS is the 2-round cool median; mAP uses 500 COCO val2017 images with the same evaluator.

| Detector | Q-Lite + DX-RT (FPS) | DX-COM variant + open runtime (FPS) | Q-Lite mAP | Variant mAP |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n, split class head | 458.14 | 506.02 | 40.01 | 39.92 |
| YOLOv8s, Q-Lite rebuild | 364.15 | 365.06 | 47.99 | 48.33 |
| YOLO11n, split class head | 420.90 | 432.86 | 41.97 | 41.90 |

`dxcc`'s YOLO11n graph 1 decomposition has host-model and command-form results; full-device timing and accuracy remain open ([coverage](https://github.com/XylolabsInc/dx-open-compiler/blob/69471355b33a417ce989f00ba1ed3d35915d0f4c/README.md#coverage-vs-dx-com-251)).

## LLM graph comparison

Paired decode runs hold the open runtime fixed across five alternating 128-token rounds:

| Model | DX-COM graphs (ms per token) | Open fused graphs (ms per token) | Notes |
| --- | ---: | ---: | --- |
| Qwen3-0.6B | 27.9 | 25.4 | Fused FFN |
| LFM3-1.7B | 56.0 | 51.2 | Fused FFN (two-slice down projection) + ShortConv |

Full timing, W6 thermal conditions, KL, and top-1 traces: [compiler BENCHMARKS.md](https://github.com/XylolabsInc/dx-open-compiler/blob/69471355b33a417ce989f00ba1ed3d35915d0f4c/BENCHMARKS.md#linear-chains-in-one-graph).
