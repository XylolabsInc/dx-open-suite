<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DX-M1 hardware architecture

How the DEEPX DX-M1 M.2 module computes, what a DXNN v9 graph asks of it, and how dx-open-driver and dx-open-runtime drive it. Values marked (inferred) follow from measurements and are not published figures.

## Chip and module

| Item | Value |
| --- | --- |
| INT8 compute | 25 TOPS |
| Process | Samsung Foundry 5 nm ([lineage](#soc-lineage-and-ip)) |
| Package | FC-BGA, 17 x 17 mm, 625 balls |
| Host link | PCIe Gen3 x4 (Gen1/2 and x1/x2 also supported) |
| Memory interface | Four x16 channels of LPDDR4X (up to 4,266 Mbps) or LPDDR5 (up to 6,400 Mbps), up to 8 GB |
| M.2 module | 2280 M-key, 4 GB LPDDR5 at 5,600 MT/s as two 2 GB packages, 1 Gbit NAND |
| Module power | 5 W maximum |
| NPU cores | 3, labeled "Genesis NPU" in DEEPX's block diagram |
| Control CPU | One CPU block in DEEPX's 2025 block diagram; its 2023 design showed dual Arm Cortex-A and dual Cortex-M7 blocks. Production cores not confirmed |
| Device DRAM visible to the host | about 3.92 GiB |
| NPU clock | 1000 MHz; 800 MHz near 91 °C, back to 1000 MHz near 75 °C |

DEEPX's 2023 design talks give an NPU of 12K MACs and 8.25 MB of SRAM for the DX-M1; we found no later public figure. The rows below that cover them are compiled limits or inferences.

## SoC lineage and IP

DEEPX designs the DX-M1 on its own NPU architecture. Samsung Foundry makes it on 5 nm, Rambus supplies the LPDDR5 controller, and Korean press names Gaonchips, a Samsung Foundry design partner, as the design house. We found no public source that links the DX-M1 to SiFive or SEMIFIVE.

| Claim | Status | Source |
| --- | --- | --- |
| DEEPX builds the DX-M1 on its own NPU architecture, and Samsung Foundry makes it on 5 nm | Public (DEEPX, 2026-12-04) | [5] |
| Start of mass production | Conflicting: DEEPX (2026-12-04) dates it to August 2025; ZDNet Korea (2024-10-02) reported that it had begun the month before | [5], [4] |
| The DX-M1 integrates Rambus LPDDR5 controller IP | Public (Rambus, 2026-02-10) | [6] |
| DEEPX signed a DX-M1 mass-production contract with Gaonchips in 2024 and built prototypes with Gaonchips on Samsung 5, 14 and 28 nm multi-project wafers | Reported by HelloT (2024-08-08); DEEPX's own release names Gaonchips as Samsung Foundry's design partner for the 2 nm DX-M2 | [2], [1] |
| Three "Genesis NPU" blocks, one CPU block, PCIe and LPDDR5 on a system bus | Public (DEEPX block diagram) | [3] |
| Memory interface of four x16 channels, LPDDR4X up to 4,266 Mbps or LPDDR5 up to 6,400 Mbps | Public (DEEPX) | [3] |
| DEEPX's 2023 DX-M1 design: dual Arm Cortex-A with L2 cache, dual Cortex-M7, an NPU of 12K MACs with local memory and DMA, ISP, USB 2.0 OTG, PCIe Gen3 and an LPDDR4/5 combo controller | Public (DEEPX, Embedded Vision Summit 2023) | [7] |
| Which CPU cores the production DX-M1 carries | Not confirmed; the 2025 brief shows one unnamed CPU block | [3] |
| Exact 5 nm process variant | Not stated in any source we read | - |
| SiFive or SEMIFIVE IP or design services in the DX-M1 | None found in English and Korean searches on 2026-12-18 | - |
| DX-H1 on Samsung 5 nm, DX-V1 on Samsung 28 nm, DX-V3 on TSMC 12 nm | Reported by ZDNet Korea (2024-10-02) | [4] |

What our own work on the module adds:

- DEEPX's public driver runs the PCIe copy engine with an adapted Linux `dw-edma` (DesignWare eDMA) core, so the PCIe controller is most likely Synopsys DesignWare (inferred; DEEPX does not name the IP).
- The NPU cores consume 960-byte command records written to device DRAM, not a CPU instruction stream ([command stream](#the-command-stream)). Firmware answers `IDENTIFY`, schedules requests on the three cores and posts completions; we have not analyzed the firmware, so the processor that runs it is not identified.

## Inside an NPU core

| Item | Value |
| --- | --- |
| Processing elements | 2 per core, PE0 and PE1; every linear and convolution command carries one 85-word block per PE |
| MACs | about 4096 per core (inferred: `rmap_info` stores `mac: 4096` for the target `M1A_4K`, DEEPX's 2023 design shows 12K MACs for the NPU, and 3 cores x 4096 MACs x 2 ops x 1 GHz is 24.6 TOPS) |
| Lanes | 64 output channels per weight row |
| Data SRAM used by compiled graphs | 18 banks of 128 KiB (2.25 MiB) per core (per core inferred), 64-byte address units. DEEPX's 2023 compiler talk lists 8.25 MB of SRAM for DX-M1 and uses an "M1-4K, 2.25 MB" baseline; physical size per core unknown |
| Scale and bias memory | 4096 entries, 2048 per PE |
| Activation tables | 15 breakpoints, 16 slopes and 16 intercepts carried in the command |

DEEPX's register definitions for its DX-V3 NPU also list busy bits named `PRE`, `ITP`, `SFU`, `POOL` and `REDUCE` (two of each), `TRN`, `ARG`, `BI` and `PPU`, and interrupts for a command checksum error and for two accesses to one SRAM bank. The DX-M1 core likely has the same units (inferred); their functions are not documented. The completion record has `argmax` and `ppu_filter_num` fields. dx-open-compiler uses none of these units.

## Numeric formats

| Path | Format |
| --- | --- |
| Activations into the multipliers | signed INT8, codes -128 to 127 |
| Weights | signed INT8, or packed signed 6, 4 or 2 bits (DX-COM 2.5.1 writes INT8 only) |
| Accumulation | integer dot product, rounded once to FP24 before scaling; accumulator width unknown |
| Scales, biases, elementwise, tables | FP24: FP32 with the low 8 mantissa bits zero (15 stored mantissa bits) |
| Graph inputs | FP32 converted on the device, INT8 codes written by the host, or UINT8 RGB bytes |
| Graph outputs | FP32 |

Each FP24 multiply or add rounds its exact result once to 15 mantissa bits, ties to even, after truncating each operand to 15 bits. With `t15` truncation and `R` that single rounding, a linear output channel n computes:

```text
qx[k]  = clamp(round_half_even(R(R(t15(x[k]) * INV) + OFF)), -128, 127)    input conversion
acc[n] = sum_k q_w[n, k] * qx[k]                                           integer
y[n]   = R(R(t15(S[n]) * R(acc[n])) + t15(B[n]))                           per-channel scale and bias
```

A fused residual adds `R(t15(m) * code)`, a table segment computes `R(R(t15(slope) * y) + t15(intercept))`, INT8 results round half to even, and average pooling rounds half away from zero. Rounding a product in FP32 and then to 15 bits misses by one FP24 step on about 0.2% of outputs, which compounded to cosine 0.992 on ResNet-50 logits; single rounding reproduces 200,704 probe values, 2,362,368 linear outputs and the ResNet-50 and MobileNetV2 logits bit for bit.

## Input conversion and the zero code

For a calibration range `[lo, hi]`, the stored constants are `s = (hi - lo) / 255 + eps` (`eps` = 2^-23), `INV = R(1 / s)` and `OFF = R(-128 - lo / s)`, and each bias folds in the unrounded zero point. Two ranges, computed with the device arithmetic:

| Calibration range | `INV` | `OFF` | Code for 0.0 | Error of 0.0, in steps |
| --- | ---: | ---: | ---: | ---: |
| `[-1, 1]` | 127.498046875 | -0.5019378662 | -1 | -0.498 |
| `[-128/127, 1]` | 126.998046875 | -0.0019378364 | 0 | +0.002 |

A graph compiled on a symmetric range has no code for zero. The `eps` term makes `1 / s` slightly less than 127.5, so `OFF` is -0.502 rather than -0.5 and zero lands on code -1 (with -0.5 exactly, ties to even would give code 0). Every zero input then adds `-0.498 * S[n] * q_w[n, k]` to output n, and an all-zero row returns `-0.498 * S[n] * sum_k q_w[n, k]` instead of 0. Device outputs agree with this to 1.5e-5 with 0% to 99% zero inputs.

Projection graphs fed per-token absmax inputs on `[-1, 1]`, as in released DX-COM LLM packs and `dxcc compile --plus` (`[-clip, clip]`), carry this bias on sparse rows such as post-SiLU activations. Calibrating on `[-128/127, 1]`, or any range whose zero point is a whole number, keeps zero exact: the step grows by 0.4% (from 2/255 to 1/127) and inputs in `[-1, 1]` no longer use code -128. Two-plane graphs use `INV = R(127 / r)` for a calibrated magnitude `r`, and `OFF = 0`.

## Device memory and DMA

| Item | Value |
| --- | --- |
| Addressing | 32-bit offsets from a DRAM base reported by `IDENTIFY`, for commands, weights and activations alike |
| Read ceiling | about 43 GB per second, shared by the three cores, about 96% of the module's 44.8 GB per second LPDDR5 peak (our calculation) |
| Bus width and data rate | 64 bits as four x16 channels, LPDDR5 up to 6,400 Mbps on the chip (DEEPX brief); the 4 GB M.2 module runs 5,600 MT/s (DEEPX [8]) with two LPDDR5 packages wired as four x16 channels ([10]), so its peak is 44.8 GB per second by our calculation. `IDENTIFY` returns `ddr_type` and `ddr_freq` |
| Copy engine | Programmed by DEEPX's driver through an adapted Linux DesignWare eDMA core in HDMA-compatible mode (the hardware IP supplier is inferred, not stated), 4 read and 4 write channels, linked-list descriptors in BAR0 |
| Message RAM | 64 KiB in BAR3 for the request and response handshake (3 response queues) and the `IDENTIFY` mailbox |
| Host to device | 3.1 GB per second |
| Device to host | 3.1 to 3.3 GB per second |
| Both directions at once | 5.6 GB per second aggregate |

Gen3 x4 carries 3.94 GB per second per direction before packet overhead, so the copies run near the link limit. PCIe moves only graph inputs and outputs; weights stay resident in device DRAM.

## Firmware

The module runs DEEPX firmware (2.7.6 for every figure here). The host writes graphs to device DRAM and posts requests; it does not program the NPU directly. The firmware:

- answers `IDENTIFY` with the device type and variant, DRAM base and size, DMA channel count, firmware version, board type, and DDR type and frequency;
- serves three request queues, one picked by the scheduling bound option, and acknowledges an enqueue only after a queue-lock handshake (firmware 2.7.6);
- schedules requests onto the cores and posts a 40-byte completion (request id, `inf_time` in microseconds, status, process id, response channel, DDR counters) on one of three response channels it chooses, so completions can arrive out of submission order;
- spends about 36 µs per call between the queue release and the reply that `inf_time` does not count, independent of graph size (DEEPX's release notes say `inf_time` counts NPU plus "PPCPU" time since firmware 2.5.0);
- reboots on `DXRT_CMD_RECOVERY` (command 25), after which the first `IDENTIFY` can return an incomplete record.

DEEPX's block diagram shows one CPU block next to the three NPU blocks without naming the core. DEEPX's firmware 2.0.0 notes give the boot chain as ROM, secure loader, boot loader, then FreeRTOS, and describe a CPU reset that disables the D-cache and issues an ISB (Instruction Synchronization Barrier), an Arm instruction, which fits an Arm CPU running the firmware (inferred). Where the firmware is stored is not known.

## What a DXNN v9 file holds

| Part | Content |
| --- | --- |
| 32-byte prelude | `DXNN`, version 9, u64 header length, CRC-32 of the header, zero flags and reserved bytes |
| JSON header | `hw_config` (`M1A`, `mac` 4, signed), payload offset and size, section descriptors |
| `rmap` | 960-byte NPU commands in execution order |
| `weight` | FP32 scales and biases followed by weight tiles (a graph of several layers stores all scales, all biases, then each layer's tiles); FP32 constants for elementwise commands |
| `rmap_info` | region sizes for `RMAP`, `WEIGHT`, `INPUT`, `OUTPUT`, `TEMP`; logical and encoded tensor shapes, types, layouts, alignment and transposes |
| `graph_info`, `compile_config`, `vis_npu_models` | graph order, compiler identity and calibration settings, an ONNX view without weights |

DX-RT 3.5.1 refuses a file whose `compile_version` is below 1.18.1. Encoded tensors are FP32 `ALIGNED` rows padded to the alignment unit (64 for inputs; 16 for outputs up to 64 channels, 64 above), INT8 `FORMATTED` blocks `[C/64][rows][64]` written by the host, and UINT8 RGB as packed `[H][W][3]` (`PRE_FORMATTER`) or rows padded to 64 bytes (`PRE_IM2COL`). An 80-class FP32 detector head therefore pads to 128 channels; splitting it 64 + 16 cut YOLOv8n output from 6.45 to 4.84 MB per frame.

## The command stream

Each command is 240 little-endian words. Word 0 is the class, word 2 holds the layer and command index, and word 237 is the XOR of words 0 to 236. PE1's fields repeat PE0's 85 words later. A command carries descriptors for weight fetches, input loads, stores, scale and bias loads and a second operand, mostly one set per PE, and each PE names its SRAM banks in one word, with `0x3F` for none.

| Class | Role |
| --- | --- |
| `0x820` | FP32 to INT8 conversion of a graph input or an FP32 intermediate |
| `0x2008` | linear or convolution tile with FP32 result; dequantizer without weights |
| `0x808` | convolution with INT8 result, pooling, upsampling, byte conversion |
| `0x2020` | FP32 elementwise: scale, add, multiply, 16-segment table |
| `0x8` | image formatter for RGB stems |
| `0x0` | prefetch of weights or scales, SRAM-to-SRAM copy |
| `0x800`, `0x2000` | stores of INT8 and FP32 results |

DRAM addresses in commands are 64-byte-unit offsets inside a named region (`INPUT`, `OUTPUT`, `WEIGHT`). dx-open-runtime places each graph anywhere in DRAM without editing its commands, so region bases are applied at run time (inferred); whether by the firmware or by base registers is unknown.

The device trusts the stream. A weight fetch shorter than the tile computes with stale SRAM and reports nothing. A PE1 bank word left at 0 stalled the NPU, as did a residual addition into more than 64 outputs without pixel batching, and about 3% of 12,288 edited command streams hung it until recovery. `dxcc validate` checks checksums, bank words, enabled PE blocks and every DRAM range before a graph reaches a device.

## Weight layout

- INT8 tiles hold groups of 64 output channels. Inside a group each input channel is one 64-byte row. Rows per channel are the input width rounded up to 64 (the width itself below 64 channels).
- An output width that is not a multiple of 64 stores its last group with its valid channels rounded to 16; padding channels get scale 0 and bias -2^31, and the partial group is fetched on its own.
- Packed width w (6, 4 or 2) keeps the same group and row order with 8 w bytes per row, lane l at bits `[l w, (l + 1) w)`, least significant bit first, two's complement. Bits 4 to 7 of word 125 (PE1: 210) on the fetching command hold w / 2 (4 for INT8), and the fetch length is the INT8 length times w / 8. Scales, biases and the input conversion do not change, and packed outputs equal those of the same codes stored as INT8 byte for byte.
- Convolution weights use K = k x k x C with kernel taps outer and channels inner; inputs under 64 channels are stored as 64.

## Tiling and graph forms

Linear outputs split between the PEs in 64-channel units. A plan double-buffers (each tile's command also stores the previous tile) when two buffers fit 18 banks, and falls back to single buffering or one PE. One 64-channel unit takes K / 2048 banks, so the 7680-wide LFM3 down projection tiles single-buffered; cutting K into two slices of 3840 restores double buffering and took one fused feed-forward graph from 1.310 to 1.204 ms.

Graphs of several layers keep intermediates in scratch space of the `OUTPUT` region, follow every compute command with a store, and keep elementwise chains in FP32. Two pixels that share weights must be interleaved every 64 channels. Prompt graphs over P = 128 rows store INT8 as `[K/64][P][64]` and run at most 64 pixels per command, the first fetching the tile and the rest reusing it. A quantizer or dequantizer over 32768 channels gave wrong values on the device while 16384 worked.

Convolutional graphs can keep images in each PE's banks between layers, copy the boundary rows a 3x3 layer needs from the other PE, write a residual result over its dead input, and run a 1x1 and the next 3x3 layer in paired passes. These forms cut DRAM traffic per frame from 61.3 to 28.9 MB for ResNet-50 and from 30.1 to 4.9 MB for MobileNetV2, counted by the compiler's graph analysis.

## Host interface

The driver keeps DEEPX's message ioctl (`0x40184400`: a 24-byte envelope pointing at 120-byte requests and 40-byte completions) and adds plan-based execution.

| ioctl | Number | Contract |
| --- | --- | --- |
| `FAST_CAPS` | `0x80184440` | ABI 3: 32 graphs per plan, 1024 plan slots, 1 MiB mapping including the result page, 2000 µs spin limit, 3 channels |
| `FAST_PLAN` | `0x43284441` | install a plan: input offset and size, host buffers (0 selects the shared window), up to 32 graph descriptors |
| `EXEC_SYNC` | `0x4442` | run one planned graph |
| `EXEC_BATCH` | `0x4443` | run 2 to 32 graphs that share one input, up to 3 in flight; results in plan order |
| `FAST_CAPS_V2` | `0x80184444` | ABI 4 features: async submit, polled scatter-gather, chains; 4 MiB mapping |
| `EXEC_SUBMIT`, `EXEC_WAIT` | `0x4445`, `0x4446` | split submit and completion, one outstanding job per file |
| `EXEC_CHAIN` | `0x40244447` | run 2 to 8 single-graph plans with intermediates left in device DRAM |

Host buffers come in three kinds: a shared mapping whose first page holds completion records (1 MiB, or up to 4 MiB under ABI 4), registered buffers pinned per direction and exact length before the mapping is made, and per-transfer mapping on the legacy path. `Session` defaults to ABI 3 synchronous calls; `--async-reap` opts into ABI 4 submit/wait and `Session::run_chain` chains compatible plans, while full ABI 4 silicon timing tables remain open.

dx-open-runtime leaves page 0 of device DRAM unused, puts one activation arena shared by all resident graphs after it, and packs command and weight blobs downward from the top. Graphs stay resident for the life of a session; dense LLM packs that do not fit with their prompt graphs swap a prompt bank against the decode bank.

A plan call copies the input over eDMA channel 0 (polled for the shared mapping) while it takes the queue lock, posts the request, spins on the response slot (250 µs by default, then an interrupt), and copies the output back. Per call, wall time minus firmware time is 116.8 µs with the driver 3.0.0 sequence and 71.7 µs with the 3.1.0 defaults, of which about 36 µs is inside the firmware.

A session schedules with bound 0 (`NPU_ALL`), so the firmware may place a request on any core. A single synchronous call keeps one core busy (inferred); batches keep up to three graphs in flight, and the driver matches completions by request id, process and channel because they can retire out of order. Whether a response channel identifies the core that ran the graph is unknown.

A completion with a bad status ends only that session (`EIO` afterward). A 3 s reply timeout or a queue-lock or enqueue-acknowledge timeout fences the device for every client; `dx_open_rt --recover` sends `DXRT_CMD_RECOVERY`, which resets the DMA channels and reboots the firmware. Reloading the kernel module does neither.

## Runtime structure

| Crate | Role |
| --- | --- |
| `dx-uapi` | wire layouts with size and offset assertions; every ioctl, `mmap` and pinned buffer |
| `dxnn` | DXNN v9 container and tensor encodings |
| `dx-rt` | `Device` (identity, capabilities, scheduling, recovery) and `Session` (resident graphs, arena, plans, single, batched and chained runs) |
| `dx-llm` | dense, LFM3, VLM, Nemotron-H, and SmolVLA decoders, host math, INT8 and two-plane encoders (scalar, AVX2, NEON), prompt rows, sampling |
| `dx-pack` | `.dxpack` bundles and `xylo_ext` metadata, memory and chain planners, hybrid host/NPU graph runner |
| `dx-profiler` | Perfetto / Chrome Trace exporter and LPDDR5 bandwidth/hotspot analyzer |
| `dx-cli`, `dx-capi`, `dx-python` | `dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vla`, `dx_open_pack`, `dx_open_prof`; C and Python bindings |

A session parses each file, opens and locks `/dev/dxrt0`, checks `IDENTIFY` and capabilities, places and uploads the blobs, registers buffers, maps the window and installs one plan per graph. Each run encodes inputs into the window or a registered buffer, executes the plan, checks the completion record and decodes outputs.

## LLM and VLM execution

Every linear projection and the vocabulary head run on the NPU; the head is split into row shards (19 for Qwen3-0.6B, 18 for LFM3-1.7B) that run as one batch across the three cores. The host keeps embeddings, RMSNorm, RoPE, attention over a head-major FP32 KV cache, ShortConv and recurrent state, SwiGLU when it is not fused, and sampling.

Separate projection graphs receive `x * in_scale / max|x * in_scale|` per token on the `[-1, 1]` grid and return outputs the host multiplies back by that gain. A down projection can move its largest scaled inputs to host BF16 weights. One static INT8 range over a feed-forward intermediate fails on real activations: cosine -0.016 on Qwen3-0.6B layer 2, against 0.995 with a per-token host rescale.

Fused feed-forward graphs keep the gated product on the device by splitting each INT8 input into two planes, `hi = round(xs)` and `lo = round(256 (xs - hi))`, running both as two pixels that share the weights and recombining `y_hi + y_lo / 256`; SiLU is a fitted 16-segment table. LFM3 ShortConv runs in one graph that takes the six previous `B*x` rows as input and returns the new one. Packed W6 weights apply to these graphs and to the attention and head graphs.

Prompt processing uses separate graphs over 16, 32 or 128 rows (scaled projections give each row its own gain), while the host runs attention and updates the KV cache and recurrent state for the prompt rows. Some prompt graphs take INT8 codes that the host computes with the device's own `[-1, 1]` conversion, bit for bit. A 128-row two-plane feed-forward graph moves 1.5 MB per call over PCIe against 13.25 MB for DX-COM's separate gate/up and down graphs, at 10.77 against 4.80 ms of device time for twice the multiplies.

`dx_open_vlm` runs the Qwen3-VL, Qwen3.5, Gemma 4, and Nemotron-H decoders this way. Both `dx_open_vlm` and `dx_open_llm` accept spliced multimodal embeddings (`--embeds`, `--splice`) and scoped on-device vision or audio encoders (`--vision-graph`, `--audio-graph`) that release DRAM before loading the decoder. `dx_open_vla` runs SmolVLA action-chunk inference on the same session layer.

## Throughput limits

Isolated LFM3-1.7B projections on one module: firmware time on one core, and inferences per second on all three cores with DEEPX's `run_model`. Bytes per call count the weights at their stored width plus 8 bytes of scale and bias per output.

| Graph | Weights | One core (µs) | One core (G weights per second) | One core (GB per second) | Three cores (calls per second) | Three cores (GB per second) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gate/up, 2048 to 15360 | INT8 | 756 | 41.6 | 41.8 | 1368 | 43.2 |
| gate/up | W6 | 614 | 51.2 | 38.6 | 1819 | 43.1 |
| gate/up | W4 | 600 | 52.4 | 26.4 | 2668 | 42.3 |
| gate/up | W2 | 543 | 57.9 | 14.7 | 3858 | 30.8 |
| down, 7680 to 2048 | INT8 | 489 | 32.2 | 32.2 | 2705 | 42.6 |
| down | W6 | 416 | 37.8 | 28.4 | 3520 | 41.6 |
| down | W4 | 409 | 38.5 | 19.3 | 4890 | 38.5 |
| down | W2 | 381 | 41.3 | 10.4 | 6615 | 26.1 |

Three regimes follow (inferred). DRAM caps the module at about 43 GB per second, and one core streaming INT8 weights through a K = 2048 projection nearly reaches it. On one pixel a core consumes at most about 52 to 58 G weights per second on that projection, under 1.5% of 4096 MACs per cycle, so narrow weights on one core are limited on the compute side, by the multipliers or by the weight path from SRAM.

W2 on three cores reaches only 26 to 31 GB per second, for a reason not yet known. A second pixel is nearly free: the two-plane feed-forward graph takes 1309 µs against 1140 µs for DX-COM's one-pixel graph.

Decode follows the DRAM limit. The INT8 LFM3-1.7B fused stack spends 37.7 ms per token in layer graphs, 6.5 ms in the head and 6.7 ms between calls; its 1734 MB of weights over 44 ms of device time is about 39 GB per second (inferred). Packed W6 cut the token from 48.57 ms (INT8, an earlier series on the same module) to 41.28 ms in cool rounds. Splitting the W6 feed-forward graphs over three cores was slower (40.70 against about 40.0 ms per token) because dispatch, output gaps and host reduction cost more than the cores saved.

Vision follows the same limit until traffic drops. DRAM bytes per frame from the compiler's graph analysis times three-core FPS (cool-gated rounds, start at or below 70 °C, end below 85 °C at 1000 MHz):

| Build | DRAM MB per frame | FPS | Product (GB per second) |
| --- | ---: | ---: | ---: |
| ResNet-50, first SRAM-resident form | 45.1 | 879.5 | 39.7 |
| ResNet-50, final | 28.9 | 1161.7 | 33.6 |
| MobileNetV2, first SRAM-resident form | 16.8 | 2212.5 | 37.2 |
| MobileNetV2, final | 4.9 | 4001.8 | 19.6 |

Earlier forms sat near the DRAM ceiling and gained FPS almost in proportion to the traffic removed; the final MobileNetV2 graph no longer does (inferred).

## Open questions

1. Whether `IDENTIFY` reports 5,600 MT/s on every module, as DEEPX lists for the 4 GB M.2 module.
2. The MAC array geometry of a PE, and whether the one-pixel limit comes from the array or the SRAM weight path.
3. Physical SRAM per core beyond the 18 banks compiled graphs use (DEEPX's 2023 figure is 8.25 MB per chip), and the accumulator width.
4. What limits W2 on three cores.
5. Whether a response channel identifies the core, and how region base addresses are applied.
6. Which Arm core runs the firmware, if any (the 2023 design had Cortex-A and Cortex-M7 pairs), and where the firmware is stored.
7. Whether the argmax and post-processing units can serve an LLM head, which would remove logit readback.
8. The meaning of a weight-width field of 0 or above 4, and different widths in the two PEs of one command.
9. The cause of the 32768-channel conversion failure.
10. ABI 4 timing on silicon, and module power under load.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.

## References

Numbered sources for the lineage section (all read 2026-12-18):

1. DEEPX, "DEEPX Signs 2nm Process Agreement with Samsung Foundry to Develop World's First On-Device Generative AI Chip 'DX-M2'", 2025-08-20: https://markets.financialcontent.com/wral/article/gnwcq-2025-8-20-deepx-signs-2nm-process-agreement-with-samsung-foundry-to-develop-worlds-first-on-device-generative-ai-chip-dx-m2
2. HelloT, DX-M1 mass-production contract with Gaonchips, 2024-08-08: https://www.hellot.net/mobile/article.html?no=92404
3. DEEPX, DX-M1 AI Accelerator Brief-D25-V1 (block diagram and specifications), 2025-09: https://d3cq9fuihrmma1.cloudfront.net/wp-content/uploads/2025/09/17172147/2025-0917-DEEPX-DX-M1-Chip-AI-Accelerator-E-Brochure-1.pdf
4. ZDNet Korea, 2024-10-02: https://zdnet.co.kr/view/?no=20241002152042
5. DEEPX, export award announcement, 2026-12-04: https://newsroom.deepx.ai/news/deepx-wins-export-tower-award
6. Rambus, "DEEPX, Rambus and Samsung Foundry Collaborate to Enable Efficient Edge Inferencing Applications", 2026-02-10: https://www.rambus.com/blogs/deepx-rambus-and-samsung-foundry-collaborate-to-enable-efficient-edge-inferencing-applications/
7. DEEPX at Embedded Vision Summit 2023: L. Kim, slide 19 (DX-M1 block diagram): https://www.edge-ai-vision.com/wp-content/uploads/2023/06/E1W04_Kim_DEEPX_2023.pdf; H. Kim, slides 8 and 9 (SRAM sizes): https://www.edge-ai-vision.com/wp-content/uploads/2023/06/E2W06_Kim_DEEPX_2023.pdf
8. DEEPX community FAQ, DX-M1 and DX-M1M, 2026-11-09 (module memory "4 GB LPDDR5 (5600 MT/s)"): https://community.deepx.ai/t/whats-the-difference-between-dx-m1-and-dx-m1m/52
9. DEEPX firmware release notes, v2.0.0 (2025-03-24) and v2.5.0 (2026-01-02): https://github.com/DEEPX-AI/dx_fw/blob/6058f8f03e386ee7744471dd2860bab0fcace610/RELEASE_NOTES.md
10. DEEPX, DX-M1 M.2 LPDDR5x2 brief (module block diagram, "DQ 16bit x 2" per package), 2025-09: https://d3cq9fuihrmma1.cloudfront.net/wp-content/uploads/2025/09/17172223/2025-0917-DEEPX-DX-M1-M.2-LPDDR5x2-AI-Accelerator-E-Brochure.pdf

Other references:


- DEEPX DX-M1 product page: https://deepx.ai/products/dx-m1/
- DigiKey DX-M1 M.2 module listing: https://www.digikey.com/en/product-highlight/d/deepx/dx-m1-m2-ai-acceleration-module
- DEEPX Linux driver v2.7.0, request, completion and scheduling records: https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/blob/v2.7.0/modules/include/dxrt_drv.h
- DEEPX Linux driver v2.7.0, DX-V3 debug registers: https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/blob/v2.7.0/modules/include/npu_reg_debug_DX_V3.h
- DEEPX Linux driver v2.7.0, eDMA and BAR layout: https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/blob/v2.7.0/modules/pci_deepx/dw-edma-pcie.c
- DEEPX Linux driver v2.7.0, response queues: https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/blob/v2.7.0/modules/include/dx_message.h
- DEEPX DX-RT v9 model parser: https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/parsers/v9_model_parser.h
- dx-open-compiler format notes: https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md
- dx-open-compiler benchmarks: https://github.com/XylolabsInc/dx-open-compiler/blob/main/BENCHMARKS.md
- dx-open-compiler validation and results: https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/validation.md
- dx-open-driver execution ABI and dispatch latency: https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/interfaces.md and https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/testing.md
- dx-open-runtime: https://github.com/XylolabsInc/dx-open-runtime/blob/main/runtime/README.md
- Suite hardware notes, results and benchmark method: [hardware-notes.md](hardware-notes.md), [results.md](results.md), [benchmark-method.md](benchmark-method.md)
