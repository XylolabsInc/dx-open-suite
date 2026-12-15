# Licensing and provenance

The suite records three Git submodule commits. `make init` checks out those commits. The wrapper and its documentation use Apache-2.0. Each component has its own license and notices. See [.gitmodules](../.gitmodules), [LICENSE](../LICENSE) and [NOTICE](../NOTICE).

| Submodule | Pinned revision | Scope and license |
| --- | --- | --- |
| `driver/` | `8ea650e` | The `dxm1-open` DKMS patchset for `dx_dma` and `dxrt_driver` uses GPL-2.0-only. The Thunderbolt/USB4 setup scripts and udev material use Apache-2.0. |
| `runtime/` | `496a7ac` | The independent Rust userspace runtime, model parsers, tools and C/Python bindings use Apache-2.0. |
| `compiler/` | `6947135` | The clean-room ONNX and LLM graph compiler, command emitter and format tools use Apache-2.0. |

See the pinned [driver NOTICE](https://github.com/XylolabsInc/dx-open-driver/blob/8ea650e5d32755d57bfc7e29f4ac8cdefda66ba0/NOTICE), [runtime NOTICE](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/NOTICE) and [compiler NOTICE](https://github.com/XylolabsInc/dx-open-compiler/blob/69471355b33a417ce989f00ba1ed3d35915d0f4c/NOTICE).

The driver submodule applies patches to GPL kernel module files in the upstream DEEPX driver. The driver NOTICE identifies the upstream revision and distinguishes the license notices on the patched files from the top-level upstream license. The runtime implements the Linux device interface in Rust. It opens `/dev/dxrt0` directly and runs DXNN with its own userspace code. See [the upstream driver tag](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/tree/v2.7.0), [the driver NOTICE](https://github.com/XylolabsInc/dx-open-driver/blob/8ea650e5d32755d57bfc7e29f4ac8cdefda66ba0/NOTICE) and [the runtime crate map](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md).

The compiler's clean-room record traces the format to generated ONNX tests compiled with DX-COM as a black box, our observations of the output artifacts, hardware experiments and public DEEPX sources read for interface facts. The shipped emitter and test tooling implement those observations in our own code. See [compiler origins](https://github.com/XylolabsInc/dx-open-compiler/blob/69471355b33a417ce989f00ba1ed3d35915d0f4c/ORIGINS.md).

The suite distributes the open sources, driver patchset and build wrapper. Obtain the upstream driver source separately for the driver build. Obtain DEEPX firmware, official binaries, Python wheels and vendor documentation from DEEPX under their respective terms. DX-COM and DX-RT are separate installations for reproducing the reference compiles or vendor comparison. The normal compile and run path uses `dxcc`, the open runtime and firmware on the device. See [the suite build targets](../Makefile) and [DEEPX's component distribution](https://github.com/DEEPX-AI/dx-all-suite#whats-in-the-suite).
