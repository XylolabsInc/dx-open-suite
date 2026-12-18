<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DX-M1 hardware notes

Host: AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). Accelerator: DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s), firmware 2.7.6, ~3.92 GiB usable LPDDR5. Record the fitted module and enumerated link per test ([DEEPX DX-M1 specs](https://deepx.ai/products/dx-m1/), [runtime benchmarks](https://github.com/XylolabsInc/dx-open-runtime/blob/main/README.md#vs-stock-dx-rt)).

## Cores and memory

DX-M1 exposes three NPU cores (three firmware response channels in driver capabilities), two PE slots per command, and ~43 GB per second of shared DRAM read bandwidth across all three cores. The memory interface is four x16 LPDDR channels, 64 bits ([DEEPX DX-M1 brief](https://d3cq9fuihrmma1.cloudfront.net/wp-content/uploads/2025/09/17172147/2025-0917-DEEPX-DX-M1-Chip-AI-Accelerator-E-Brochure-1.pdf)); the 4 GB module runs LPDDR5 at 5,600 MT/s ([DEEPX FAQ](https://community.deepx.ai/t/whats-the-difference-between-dx-m1-and-dx-m1m/52)). By our calculation that is 44.8 GB per second peak, so the measured ceiling is about 96% of it. Per-core compute ceilings, packed-weight rates, and SRAM banking details are in [hardware-architecture.md](hardware-architecture.md#throughput-limits) ([execution ABI](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/interfaces.md#execution-abi), [packed timings](https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md#3a-packed-weights)).

Device DRAM holds weights, commands, and live graph I/O. When prefill and decode graphs exceed usable DRAM together, the runtime swaps a separate prefill bank against the decode bank ([LLM flags](https://github.com/XylolabsInc/dx-open-runtime/blob/main/runtime/README.md#llm-decoding)).

## Host transfers

Measured DMA ceilings on the comparison host (decimal GB/s):

| Transfer | Rate (GB/s) |
| --- | ---: |
| Host to device | 3.1 |
| Device to host | 3.1 to 3.3 |
| Simultaneous host-to-device and device-to-host, aggregate | 5.6 |

For YOLOv8n, splitting the 80-class head into 64 + 16 cut output bytes per frame from 6.45 MB to 4.84 MB by removing channel padding ([detector experiment](results.md#detector-transfer-experiment)). Board and DMA checks ([DEEPX driver](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver), [device CLI](https://github.com/XylolabsInc/dx-open-runtime/blob/main/runtime/README.md#device)):

```sh
lspci -d 1ff4:
dx_open_rt --info
dx_open_rt --caps
dx_open_rt --dma-test
```

## Clocks and temperature

On the vision test module, the NPU clock ran at 1000 MHz cool, dropped to 800 MHz near 91 °C under sustained load, and recovered near 75 °C. Sample clock and temperature around timed windows with `dxcli -s` (or `dxrt-cli -s`; [DEEPX status tool](https://github.com/DEEPX-AI/dx_rt#command-line-tools)). Reporting gates are in [benchmark-method.md](benchmark-method.md#same-host-vision-comparison).
