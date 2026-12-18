<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Suite engineering docs

[Makefile](../Makefile) builds the pinned driver, runtime, and compiler submodules. Start with [Getting started](getting-started.md).

| Topic | Scope |
| --- | --- |
| [Benchmark method](benchmark-method.md) | Same-host protocol, timing boundaries, thermal gates, accuracy |
| [Results](results.md) | Open-stack and vendor rates under recorded conditions |
| [Hardware notes](hardware-notes.md) | Host rig, board checks, PCIe DMA rates, clocks, temperature |
| [Hardware architecture](hardware-architecture.md) | NPU cores, numeric formats, command stream, host interface, throughput limits |
| [Licensing](licensing.md) | Component licenses, pinned revisions, external dependencies |

Sibling docs: [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/README.md) (kernel ABI, DMA, recovery), [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/README.md) (sessions, decoders, CLI/API), [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/README.md) (command emission, quantization, validation), and [dx-openpilot](https://github.com/XylolabsInc/dx-openpilot) (openpilot driving and monitoring builds).
