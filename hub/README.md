<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# hub

Projects for the Hugging Face [Kernel Hub](https://huggingface.co/docs/kernels), built for DEEPX DX-M1 with
[kernel-builder](https://huggingface.co/docs/kernels/builder/writing-kernels):

| Project | Hub repository | Package |
|---|---|---|
| [`dx-packed-linear/`](dx-packed-linear/CARD.md) | `Xylolabs/packed-linear-DEEPX` | `dx_packed_linear` (`dxcc compile` + `dxcc pack`) |
| [`dx-fused-ffn/`](dx-fused-ffn/CARD.md) | `Xylolabs/fused-ffn-DEEPX` | `dx_fused_ffn` (`dxcc ffn2`) |
| [`dx-shortconv/`](dx-shortconv/CARD.md) | `Xylolabs/shortconv-DEEPX` | `dx_shortconv` (`dxcc sconv`) |
| [`dx-cnn-fused/`](dx-cnn-fused/CARD.md) | `Xylolabs/cnn-fused-DEEPX` | `dx_cnn_fused` (`dxcc cnn`) |
| [`dx-host-simd/`](dx-host-simd/CARD.md) | [Xylolabs/host-simd-DEEPX](https://huggingface.co/kernels/Xylolabs/host-simd-DEEPX) | `dx_host_simd` |

## Build

Stage every package under `/tmp/dx-hub-stage` without uploading. The script imports each staged package, so run it with `numpy` and `torch` installed:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 hub/upload.py --dry-run --out /tmp/dx-hub-stage
```

With Nix and `kernel-builder` installed, each project directory also supports:

```sh
kernel-builder check-config .
kernel-builder build-and-copy -L .      # build/torch-cpu/ and build/CARD.md
```

## Tests

With `dxcc` on `PATH` (or `DXCC_BIN` set), plus `kernels`, `torch`, `numpy`, and `pytest` installed, point
`LOCAL_KERNELS` at the staged build:

```sh
LOCAL_KERNELS=Xylolabs/packed-linear-DEEPX=/tmp/dx-hub-stage/dx-packed-linear/build \
  pytest -s -p no:cacheprovider --confcutdir=hub/dx-packed-linear hub/dx-packed-linear/tests
```

On a Linux host with `/dev/dxrt0` and `dx_open` or `dx_open_rt`, each package dispatches directly to DX-M1.
Without hardware, `dx-packed-linear` uses `dxcc sim`, `dx-cnn-fused` uses `dxcc cnn --emulate`, and
`dx-fused-ffn` and `dx-shortconv` use `dxcc-sim` or their FP24 host emulators.

The `dx-host-simd` project uses Rust 1.100 or later. To refresh the bundled Rust sources, initialize the submodules and run `python3 hub/dx-host-simd/sync.py` from the suite root. Add `--check` to compare them without writing files.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
