<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Set up dx-open-suite with a coding agent

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/dx-open-suite by following its docs/agent-quickstart.md
```

Start it in an empty folder.

## For the agent

- Ask the user before you use sudo, install or load a driver, or open a card.
- Read [README.md](../README.md) and [AGENTS.md](../AGENTS.md) first. The steps below clone the repository themselves; git may warn that the release tag "is not a commit", which is harmless.
- Run the prerequisite checks. If something is missing, tell the user and ask before you install it. If not, carry on without asking. Skip everything marked "needs the device" unless the user wants to use a card.
- Follow [Steps](#steps) with the release they name, as far as the smoke test. Clone the release with its submodules. Stop there; the rest of the page is for later requests. The last output line should be:

  ```text
  dxcc quickstart PASS
  ```

- Show the user the real output, say whether it matches, and list what you installed and where.

## What to ask for next

- "Run make doctor and explain what is missing before I can use my card."
- "Run Qwen3-0.6B on my DX-M1 and report tokens/s."

Building and the smoke test need no card and no root. `make install-driver` needs both.

## Steps

Prerequisites. Lines marked "needs the device" matter only on the host with
the card:

```sh
uname -sm                  # Linux x86_64; Darwin builds the runtime and compiler from source for host-only work
grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo && echo avx2-fma-ok   # avx2-fma-ok (Linux x86_64 runtime)
rustc --version            # rustc 1.100.0 or newer (rust-version in runtime/runtime/Cargo.toml)
cc --version | head -n 1   # any C compiler
make --version | head -n 1 # GNU Make
df -Pk . | awk 'NR==2 {print ($4 >= 4194304) ? "disk-ok" : "need 4 GiB"}'   # disk-ok
lspci -nn -d 1ff4:         # needs the device: one line per DX-M1
uname -r                   # needs the device: 6.12 or newer, with headers and dkms installed
```

Install the `v0.3.0` release. The clone pins each submodule's commit, and
`cargo fetch --locked` stops if a `Cargo.lock` no longer matches its manifest,
so `install.sh` builds the locked versions. On a host where other jobs share
`~/.cargo`, the `CARGO_HOME` line gives this job its own Cargo cache:

```sh
git clone --branch v0.3.0 --recurse-submodules https://github.com/XylolabsInc/dx-open-suite.git
cd dx-open-suite
git submodule status       # compiler, driver, runtime; no line starts with - or +
export CARGO_HOME="$(mktemp -d)"   # shared hosts only
cargo fetch --locked --manifest-path runtime/runtime/Cargo.toml
cargo fetch --locked --manifest-path compiler/Cargo.toml
prefix="$HOME/.local"      # any writable directory
./scripts/install.sh --prefix "$prefix" --target-dir "$PWD/target" --skip-test
export PATH="$prefix/bin:$PATH"
dxcc --version             # dxcc 0.4.0 and the commit
```

Smoke test, no card. It compiles a generated ONNX model and compares the
simulator with FP32:

```sh
make quickstart            # exits 0; last line: dxcc quickstart PASS
```

Needs the device. Stop every program that uses the card first. Non-root users
also need the [udev rule](https://github.com/XylolabsInc/dx-open-driver#device-permissions).
If `mokutil --sb-state` prints `SecureBoot enabled`,
[enroll the DKMS key](https://github.com/XylolabsInc/dx-open-driver#secure-boot)
before `make install-driver`. Otherwise the installer unloads the old driver
and the new one can't load:

```sh
make install-driver        # sudo; builds the source in driver/, no download
make doctor                # toolchain, binaries, DKMS entry, modules and /dev/dxrt*; never fails
dx_open_rt --info          # firmware version (2.7.6 and 2.8.1 are tested) and device memory
dx_open_rt --caps          # execution ABI limits
python3 -m venv ~/.venvs/dx
. ~/.venvs/dx/bin/activate
pip install huggingface-hub "tokenizers<1"
./runtime/scripts/run-llm.sh --model Xylolabs/Qwen3-0.6B-DEEPX --prompt "The capital of France is" --max-new 32
```

Common failures:

- `requires rustc 1.100` → `rustup update stable`.
- `needs to be updated but --locked was passed` → a submodule is off its pinned commit or a manifest was edited; `git submodule update --init --recursive` restores the pins.
- `the dx-open-runtime tools need AVX2 and FMA` → a `RUSTFLAGS` variable replaced the runtime's own setting, or `cargo` ran outside `runtime/`. Unset it, or set `RUSTFLAGS="-C target-cpu=x86-64-v3"`.
- `dxcc not found. Run ./scripts/install.sh first.` → `export PATH="$prefix/bin:$PATH"`.
- `dx_open_rt: /dev/dxrt0: No such file or directory` → the driver is not loaded; run `make install-driver`, then `make doctor`. With Secure Boot on, enroll the DKMS key first.
- `dx_open_rt: /dev/dxrt0: Permission denied` → add the udev rule linked above, then log in again.
- `dx_open_rt: lock /dev/dxrt0: Resource temporarily unavailable` → another process holds the card; `sudo fuser /dev/dxrt0` names it.

Outputs:

- `$prefix/bin/`: `dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vision`, `dx_open_vla`, `dx_open_tts`, `dx_open_ctc`, `dx_open_rnnt`, `dx_open_pack`, `dx_open_prof` and `dxcc`.
- Runtime build: `target/release/` for the command above. In general, `--target-dir` selects the directory, followed by `$DX_TARGET_DIR` or `$CARGO_TARGET_DIR` when set; otherwise `install.sh` uses a temporary directory and removes it on exit. Compiler build: `compiler/target/release/`, or `$CARGO_TARGET_DIR/release/` when that is set.
- Crates: `~/.cargo/registry`, or `$CARGO_HOME/registry` when that is set.
- `make quickstart` and `run-llm.sh` work in `mktemp -d` directories under `${TMPDIR:-/tmp}` and delete them on exit.
- `run-llm.sh` downloads models to `~/.cache/dx-open/<org>__<model>` (`--cache-dir` or `DX_CACHE_DIR` changes it).
- `make build-driver` writes the modules to `DRIVER_OUT` (default `/tmp/dxm1-open-build`).
