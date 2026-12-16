# DX-M1 hardware notes

Host: AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). Accelerator: DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s), firmware 2.7.6, ~3.92 GiB usable LPDDR5. Record the fitted module and enumerated link per test ([DEEPX DX-M1 specs](https://deepx.ai/products/dx-m1/), [module configuration](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/README.md#vs-stock-dx-rt)).

## Cores and memory

DX-M1 exposes three NPU cores (three firmware response channels in driver capabilities), two PE slots per command, and shared DRAM. On one core, INT8 weight and prefix streaming from firmware time reaches at most 41.8 GB per second (`gate/up`; 32.2 GB per second on `down`), while ~43 GB per second is the three-core INT8 rate from `run_model` inferences per second. Single-core packed weights are compute-limited on the measured shapes; across all three cores, W6 and W4 approach the ~43 GB per second DRAM ceiling while W2 stays compute-limited at 30.8 GB per second (`gate/up`) and 26.1 GB per second (`down`). Physical bus width remains open ([execution ABI](https://github.com/XylolabsInc/dx-open-driver/blob/8ea650e5d32755d57bfc7e29f4ac8cdefda66ba0/driver/README.md#execution-abi-3), [packed timings](https://github.com/XylolabsInc/dx-open-compiler/blob/69471355b33a417ce989f00ba1ed3d35915d0f4c/FORMAT.md#3a-packed-weights)).

Device DRAM holds weights, commands, and live graph I/O; when prefill and decode exceed memory together, the runtime selects a separate prefill bank ([LLM planning flags](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#llm-decoding)).

## Host transfers

Measured DMA ceilings on the comparison host (decimal GB/s):

| Transfer | Rate (GB/s) |
| --- | ---: |
| Host to device | 3.1 |
| Device to host | 3.1 to 3.3 |
| Simultaneous host-to-device and device-to-host, aggregate | 5.6 |

For YOLOv8n, splitting the class head cut output bytes per frame from 6.45 MB to 4.84 MB by reducing padding ([detector experiment](results.md#detector-transfer-experiment)). Board and DMA checks ([DEEPX driver](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver), [device CLI](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#device)):

```sh
lspci -d 1ff4:
dx_open_rt --info
dx_open_rt --caps
dx_open_rt --dma-test
```

## Clocks and temperature

On the vision test module, NPU clock ran at 1000 MHz cool, dropped to 800 MHz near 91 °C under sustained load, and recovered near 75 °C. Sample clock and temperature around timed windows with `dxcli -s` (or `dxrt-cli -s`; [DEEPX status tool](https://github.com/DEEPX-AI/dx_rt#command-line-tools)). Reporting gates are in [benchmark-method.md](benchmark-method.md#same-host-vision-comparison).
