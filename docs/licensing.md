# Licensing

Wrapper `Makefile`, scripts, and docs use Apache-2.0 ([.gitmodules](../.gitmodules), [LICENSE](../LICENSE), [NOTICE](../NOTICE)). `make init` checks out these pinned submodule revisions:

| Submodule | Pinned revision | License |
| --- | --- | --- |
| `driver/` | `8ea650e` | `dxm1-open` DKMS patchset (`dx_dma`, `dxrt_driver`, upstream [v2.7.0](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/tree/v2.7.0)): GPL-2.0-only. Thunderbolt/USB4 scripts and udev rule: Apache-2.0. ([NOTICE](https://github.com/XylolabsInc/dx-open-driver/blob/e0417be745b98dad26fb96f04d1a3f5ce508be69/NOTICE)) |
| `runtime/` | `496a7ac` | Rust runtime over `/dev/dxrt0`, parsers, tools, C/Python bindings: Apache-2.0. ([NOTICE](https://github.com/XylolabsInc/dx-open-runtime/blob/b27d78928f92939a83aa5301ba00ce84f24cc4d7/NOTICE), [crate map](https://github.com/XylolabsInc/dx-open-runtime/blob/b27d78928f92939a83aa5301ba00ce84f24cc4d7/runtime/README.md)) |
| `compiler/` | `6947135` | ONNX and LLM compiler (`dxcc`), command emitter, format tools: Apache-2.0. ([NOTICE](https://github.com/XylolabsInc/dx-open-compiler/blob/50cc3d509855449a6fd9f6ff3522ddeb6c032a1a/NOTICE)) |

External inputs obtained separately: upstream `dx_rt_npu_linux_driver` `v2.7.0` (needed for driver build), DEEPX firmware, and optional vendor binaries, wheels, and docs (`DX-COM`, `DX-RT`) for comparison ([Makefile](../Makefile), [DEEPX suite](https://github.com/DEEPX-AI/dx-all-suite#whats-in-the-suite)).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
