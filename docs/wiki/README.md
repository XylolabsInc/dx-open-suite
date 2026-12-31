<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DX-M1

The DX-M1 is a neural processing unit (NPU) from DEEPX for edge devices. It works as an accelerator next to an x86 or Arm host, connected over PCIe. [1]

| DX-M1 | |
| --- | --- |
| Peak compute | 25 TOPS INT8 [1] |
| NPU cores | 3 [1] |
| Memory interface | four 16-bit channels, LPDDR4X up to 4,266 Mbps or LPDDR5 up to 6,400 Mbps [1] |
| Host interface | PCIe 3.0 x4 [1] |
| Power | 2 W minimum, 5 W maximum for supported models [1] |
| Operating temperature | -25 to 65 °C, up to 85 °C with throttling [1] |
| Process | Samsung Foundry, 5 nm [3] |
| Package | FC-BGA, 17 x 17 mm, 625 balls [1] |

| Module | Form | Memory | Power |
| --- | --- | --- | --- |
| DX-M1 M.2 [2] [4] | M.2 2280, M key | 4 GB LPDDR5 at 5,600 MT/s | up to 5 W |
| DX-M1M M.2 [4] | M.2 2242, M+B key | 2 GB LPDDR4X at 4,266 MT/s | 3 W typical |

## Using it with this suite

- We use the DX-M1 M.2 module with 4 GB. Models, their commands and working data must fit in 3.92 GiB; `dx_open_llm --plan` prints what a pack needs.
- A compiled graph runs on one core, and three graphs can run at once.
- `dx-open-compiler` writes weights of 2, 4, 5, 6, 7 and 8 bits ([packed weights](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md#3a-packed-weights), [which width to use](../weight-width-study.md)).
- Give the module a heatsink for steady load. YOLO11n on three cores without pause took ours to 88 to 91 °C, and throughput fell from 425 to 387 frames per second.
- Speed of models on the card: [npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.

## References

1. DEEPX, [DX-M1 AI Accelerator Brief D25-V1](https://d3cq9fuihrmma1.cloudfront.net/wp-content/uploads/2025/09/17172147/2025-0917-DEEPX-DX-M1-Chip-AI-Accelerator-E-Brochure-1.pdf), 2025-09
2. DEEPX, [DX-M1 M.2 LPDDR5x2 Brief D25-V1](https://d3cq9fuihrmma1.cloudfront.net/wp-content/uploads/2025/09/17172223/2025-0917-DEEPX-DX-M1-M.2-LPDDR5x2-AI-Accelerator-E-Brochure.pdf), 2025-09
3. DEEPX, [export award announcement](https://newsroom.deepx.ai/news/deepx-wins-export-tower-award), 2026-12-04
4. DEEPX community, [What's the difference between DX-M1 and DX-M1M?](https://community.deepx.ai/t/whats-the-difference-between-dx-m1-and-dx-m1m/52), 2026-11-09
