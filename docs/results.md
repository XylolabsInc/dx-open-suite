# Comparison results

## Open compiler and runtime versus DX-COM and DX-RT

These are silicon measurements on the same x86-64 host with a Ryzen 5 9600X, a PCIe Gen3 ×4 DX-M1, firmware 2.7.6 and `dxm1-open 3.2.2`. The open classifier graphs came from `dxcc cnn` with the RGB stem and resident scheduling. The vendor side ran the Q-Lite DXNN with DX-RT 3.5.1. Both paths ran all three cores under the [cool-gated method](benchmark-method.md#same-host-vision-comparison). The open run logged queue depth three. Each FPS range spans the two alternating rounds. Accuracy came from the 5,000-image ImageNet subset. The open MobileNetV2 used GPTQ and bias correction. See [the recorded classifier device runs](https://github.com/XylolabsInc/dx-open-compiler/blob/69471355b33a417ce989f00ba1ed3d35915d0f4c/ORIGINS.md#s-runs-on-our-own-dx-m1-modules).

| Model | Q-Lite DXNN + DX-RT (FPS) | dxcc + open runtime (FPS) | Q-Lite top-1 | Q-Pro top-1 | dxcc top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 1048.3 to 1077.0 | 1159.9 to 1163.4 | 81.06% | 81.12% | 81.14% |
| MobileNetV2 | 3479.4 to 3488.5 | 4001.4 to 4002.1 | 72.64% | 73.04% | 73.28% |

## Detector transfer experiment

The lab also measured graph variants built with DX-COM 2.5.1 and run by the open path on the same board. For the head-split variants, the ONNX export splits the 80 classes into groups of 64 and 16 to reduce FP32 output padding. That optimization changes the number of transferred bytes while preserving the logical output. The comparison is against each public Q-Lite DXNN under DX-RT. FPS is the median of the two cool rounds, and accuracy uses 500 COCO val2017 images and the same evaluator.

| Detector | Q-Lite + DX-RT (FPS) | DX-COM variant + open runtime (FPS) | Q-Lite mAP | Variant mAP |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n, split class head | 458.14 | 506.02 | 40.01 | 39.92 |
| YOLOv8s, Q-Lite rebuild | 364.15 | 365.06 | 47.99 | 48.33 |
| YOLO11n, split class head | 420.90 | 432.86 | 41.97 | 41.90 |

These detector results describe the DX-COM-derived graphs. The open compiler's YOLO11n graph 1 decomposition has host-model and command-form results, with the final full-device timing and accuracy still open. See [the compiler's coverage record](https://github.com/XylolabsInc/dx-open-compiler/blob/69471355b33a417ce989f00ba1ed3d35915d0f4c/README.md#coverage-vs-dx-com-251).

## LLM graph comparison

The compiler's paired decode runs hold the open runtime fixed for both graph sets. On Qwen3-0.6B the DX-COM and fused FFN graphs measured 27.9 and 25.4 ms per token, respectively. On LFM3-1.7B the DX-COM and fused FFN plus ShortConv stacks measured 56.0 and 51.2 ms per token. The second LFM3 stack uses the two-slice down projection. Both series used five alternating rounds of 128 tokens. These numbers isolate the graph changes with the same host loop and runtime. Full timing, temperature conditions for the separate W6 comparison, and KL and top-1 on matched token traces are in [the compiler benchmark record](https://github.com/XylolabsInc/dx-open-compiler/blob/69471355b33a417ce989f00ba1ed3d35915d0f4c/BENCHMARKS.md#linear-chains-in-one-graph).
