# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Copy the SIMD modules and their standalone math helpers from the pinned sources."""

import argparse
from pathlib import Path
import re

PROJECT = Path(__file__).resolve().parent
SUITE = PROJECT.parents[1]
NATIVE = PROJECT / "torch-ext/dx_host_simd/native"
HEADER = """// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Copied by sync.py.
"""


def const(source: str, name: str) -> str:
    match = re.search(rf"^(?:pub )?const {name}: .+;(?: //.*)?$", source, flags=re.M)
    if match is None:
        raise ValueError(f"Missing constant {name}")
    return match[0]


def function(source: str, name: str) -> str:
    match = re.search(rf"^(?:pub(?:\(crate\))? )?fn {name}\(.*?^}}", source, flags=re.M | re.S)
    if match is None:
        raise ValueError(f"Missing function {name}")
    return match[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=SUITE / "runtime")
    parser.add_argument("--compiler", type=Path, default=SUITE / "compiler")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    llm = args.runtime / "runtime/crates/dx-llm/src"
    target = args.compiler / "crates/dxcc-target/src"
    kernels = (llm / "kernels.rs").read_text()
    vlm = (llm / "vlm/math.rs").read_text()
    quant = (llm / "quant.rs").read_text()
    m1a = (target / "m1a.rs").read_text()
    pack = (target / "m1a_pack.rs").read_text()
    files = {
        path: (llm / path).read_text()
        for path in ("host_simd.rs", "host_simd/avx2.rs", "host_simd/neon.rs")
    }
    files["kernels.rs"] = "\n\n".join([
        HEADER.rstrip(), const(kernels, "LANES"),
        *(function(kernels, name) for name in ("exp_cephes", "exp_cephes_normal", "hsum8", "bf16")),
    ]) + "\n"
    files["vlm/math.rs"] = "\n\n".join([
        HEADER.rstrip(), "#[allow(clippy::excessive_precision)]",
        const(vlm, "GELU_SCALE"), function(vlm, "gelu_tanh"),
    ]) + "\n"
    files["quant.rs"] = "\n\n".join([
        HEADER.rstrip(), *(const(quant, name) for name in
                           ("INPUT_INV", "INPUT_OFF", "FP24_F64_SHIFT", "FP24_F64_MASK")),
        *(function(quant, name) for name in
          ("fp24_trunc", "fp24_round", "fp24_mul", "encode_byte", "device_input_q")),
    ]) + "\n"
    files["pack.rs"] = "\n\n".join([
        HEADER.rstrip(), const(m1a, "LANES"), function(pack, "pack_rows"), function(pack, "unpack_rows"),
    ]) + "\n"
    for name, expected in files.items():
        path = NATIVE / name
        if args.check:
            if path.read_text() != expected:
                parser.exit(1, f"{name} differs from the compiler or runtime submodule\n")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(expected)


if __name__ == "__main__":
    main()
