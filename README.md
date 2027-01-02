<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">dx-open-suite: DEEPX DX-M1 NPU driver, runtime and compiler</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Rust-007ec6" alt="Language Rust">
  <a href="https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/README.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Our open software stack for the DEEPX DX-M1 NPU: a Linux driver (`driver/`), a
runtime (`runtime/`), and a compiler (`compiler/`), pinned here as submodules
and built and installed together. This repository also includes the DX-RT
comparison harness ([`bench/`](bench/README.md)) and Hugging Face Kernel Hub
packages ([`hub/`](hub/README.md)).

## Install

On Linux x86-64 (requires `curl`, `tar`, and a CPU with AVX2 and FMA), install
prebuilt runtime and compiler binaries into `~/.local/bin`:

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/dx-open-suite/main/scripts/install.sh | bash -s -- --prebuilt
export PATH="$HOME/.local/bin:$PATH"
```

With a DX-M1 and Linux 6.12 or newer, stop every program that uses the card,
then install the driver. If Secure Boot is on (`mokutil --sb-state`), enroll
the DKMS key first; otherwise the installer unloads the old driver and the new
one can't load.

```sh
sudo apt update && sudo apt install -y git dkms build-essential "linux-headers-$(uname -r)"
git clone --branch v0.3.0 --recurse-submodules https://github.com/XylolabsInc/dx-open-suite.git
cd dx-open-suite
make install-driver   # asks for sudo
make doctor
```

To build the runtime and compiler from source (Linux or macOS), install Rust
1.100 or newer and a C compiler and run `./scripts/install.sh` in the clone.

## Documentation

Driver setup, runtime tools, compiler guides, architecture notes, quantization
studies, and benchmark results live in the
[unified NPU documentation](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/README.md).

## License

Suite `Makefile`, scripts, and docs: [Apache-2.0](LICENSE) ([NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. Submodules: `driver/driver/` GPL-2.0-only; `driver/thunderbolt-linux/`, `runtime/`, and `compiler/` Apache-2.0.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
