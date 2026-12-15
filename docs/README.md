# Suite engineering docs

The suite's [Makefile](../Makefile) builds the pinned driver, runtime and compiler submodules. Start with [Getting started](getting-started.md) to run a generated model on a DX-M1.

| Topic | What it covers |
| --- | --- |
| [Benchmark method](benchmark-method.md) | Same-host comparison, timing boundaries, thermal gates and accuracy checks |
| [Results](results.md) | Open-stack and vendor rates under the recorded conditions |
| [Hardware notes](hardware-notes.md) | Observed memory, cores, clocks and PCIe transfer rates |
| [Licensing and provenance](licensing-and-provenance.md) | Source and license of each component and the inputs obtained separately |

[Compiler documentation](https://github.com/XylolabsInc/dx-open-compiler) covers command emission, quantization and validation. [Runtime documentation](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md) covers the graph and pack interfaces.
