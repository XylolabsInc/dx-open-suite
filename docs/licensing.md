<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Licensing

Wrapper `Makefile`, scripts, and docs use Apache-2.0 ([.gitmodules](../.gitmodules), [LICENSE](../LICENSE), [NOTICE](../NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. `make init` checks out these pinned submodule revisions:

| Submodule | Pinned revision | License |
| --- | --- | --- |
| `driver/` | `8ea650e` | `dxm1-open` DKMS patchset (`dx_dma`, `dxrt_driver`, upstream [v2.7.0](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/tree/v2.7.0)): GPL-2.0-only. Thunderbolt/USB4 scripts and udev rule: Apache-2.0. ([NOTICE](https://github.com/XylolabsInc/dx-open-driver/blob/main/NOTICE)) |
| `runtime/` | `496a7ac` | Rust runtime over `/dev/dxrt0`, parsers, tools, C/Python bindings: Apache-2.0. ([NOTICE](https://github.com/XylolabsInc/dx-open-runtime/blob/main/NOTICE), [crate map](https://github.com/XylolabsInc/dx-open-runtime/blob/main/runtime/README.md)) |
| `compiler/` | `6947135` | ONNX and LLM compiler (`dxcc`), command emitter, format tools: Apache-2.0. ([NOTICE](https://github.com/XylolabsInc/dx-open-compiler/blob/main/NOTICE)) |

External inputs obtained separately: upstream `dx_rt_npu_linux_driver` `v2.7.0` (required for the driver build), DEEPX firmware, and optional vendor tools (`DX-COM`, `DX-RT`) for comparison ([Makefile](../Makefile), [DEEPX suite](https://github.com/DEEPX-AI/dx-all-suite#whats-in-the-suite)).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
