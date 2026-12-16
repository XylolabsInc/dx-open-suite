# Suite engineering docs

[Makefile](../Makefile) builds the pinned driver, runtime, and compiler submodules. Start with [Getting started](getting-started.md).

| Topic | Scope |
| --- | --- |
| [Benchmark method](benchmark-method.md) | Same-host protocol, timing boundaries, thermal gates, accuracy |
| [Results](results.md) | Open-stack and vendor rates under recorded conditions |
| [Hardware notes](hardware-notes.md) | Memory, cores, clocks, PCIe transfer rates |
| [Hardware architecture](hardware-architecture.md) | NPU cores, numeric formats, command stream, host interface, throughput limits |
| [Licensing](licensing.md) | Component licenses, pinned revisions, external dependencies |

[Compiler docs](https://github.com/XylolabsInc/dx-open-compiler): command emission, quantization, validation. [Runtime docs](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md): graph and pack interfaces.
