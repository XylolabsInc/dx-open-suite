# DX-M1 hardware notes

The comparison used an M.2 DX-M1 on PCIe Gen3 ×4 with a Ryzen 5 9600X host. The device reported firmware 2.7.6 and the module exposed about 3.92 GiB of LPDDR5. DEEPX lists PCIe Gen3 ×4 and more than one memory configuration for the product, so record the fitted module and its enumerated link for each test. [DEEPX DX-M1 specifications](https://deepx.ai/products/dx-m1/) · [Recorded module configuration](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/README.md#vs-stock-dx-rt)

## Cores and memory

The board ran three NPU cores in parallel. A core runs a graph whose individual commands can use two PE slots. The driver advertises three execution channels in its capabilities and permits concurrent independent graph calls. The three cores share device DRAM. The packing experiments approached 43 gigabytes per second when streaming INT8 weights, estimated from weight bytes fetched and firmware time. With packed weights, the single-core mode was compute limited on the measured shapes, and all three cores were needed to reach a comparable DRAM rate. The physical bus width remains open. [Driver execution ABI](https://github.com/XylolabsInc/dx-open-driver/blob/8ea650e5d32755d57bfc7e29f4ac8cdefda66ba0/driver/README.md#execution-abi-3) · [Packed projection timings](https://github.com/XylolabsInc/dx-open-compiler/blob/69471355b33a417ce989f00ba1ed3d35915d0f4c/FORMAT.md#3a-packed-weights)

A model needs device space for weights, commands and live graph I/O. The runtime can select a separate prefill bank when keeping both prefill and decode graphs resident would exceed the available memory. A small checkpoint on disk can still have large device buffers. Inspect the planned footprint for a particular pack. [Runtime prefill and planning flags](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#llm-decoding)

## Host transfers

The following rates are the measured DMA ceilings from the comparison host, in decimal gigabytes per second.

| Transfer | Rate (GB/s) |
| --- | ---: |
| Host to device | 3.1 |
| Device to host | 3.1 to 3.3 |
| Simultaneous host-to-device and device-to-host, aggregate | 5.6 |

Readback throughput varies with the graph and concurrent NPU traffic. For YOLOv8n the split class head reduced measured output bytes per frame from 6.45 MB to 4.84 MB by reducing padding. This is why the benchmark records the output layout and reads back every result. See [the detector experiment](results.md#detector-transfer-experiment).

Use the public driver enumeration command and the open runtime checks to record the fitted board and validate the DMA path. `--info` reports memory, firmware and device fields, `--caps` shows execution capabilities, and `--dma-test` measures transfer rate and tests integrity. [DEEPX driver setup](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver) · [Open device checks](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#device)

```sh
lspci -d 1ff4:
dx_open_rt --info
dx_open_rt --caps
dx_open_rt --dma-test
```

## Clocks and temperature

Status readings on the vision test board showed 1000 MHz when cool, a drop to 800 MHz near 91 °C under sustained work and recovery near 75 °C. A subsequent run on a hot board can therefore start at a different clock even with the same driver and model. Read temperature and clock around the timed window using the vendor status tool (`dxcli -s`, also available as `dxrt-cli -s` in the recorded setup). Treat the temperatures as observations from that module and cooling setup. The [benchmark gates](benchmark-method.md#same-host-vision-comparison) define the stricter conditions used to report FPS. [DEEPX status tool](https://github.com/DEEPX-AI/dx_rt#command-line-tools)
