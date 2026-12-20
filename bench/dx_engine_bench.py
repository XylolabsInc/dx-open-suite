#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Time synchronous inference through the stock DX-RT Python binding."""

import argparse
from pathlib import Path
from time import perf_counter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--loops", type=int, required=True)
    parser.add_argument("--official-version", required=True)
    parser.add_argument("--outputs", type=Path)
    parser.add_argument("--frames", type=int, default=1)
    args = parser.parse_args()
    if args.loops < 1 or args.frames < 1:
        parser.error("--loops and --frames must be positive")

    import numpy as np
    from dx_engine import Configuration, InferenceEngine, InferenceOption, __version__

    runtime_version = Configuration().get_version().removeprefix("v")
    if args.official_version and {__version__, runtime_version} != {args.official_version}:
        parser.error(
            f"expected dx_engine and libdxrt {args.official_version}, "
            f"got dx_engine {__version__} and libdxrt {runtime_version}"
        )
    options = InferenceOption()
    options.use_ort = False
    engine = InferenceEngine(str(args.model), options)
    input_info = engine.get_input_tensors_info()

    def load_frame(frame: int) -> list[np.ndarray]:
        return [
            np.fromfile(args.inputs / f"{info['name']}_{frame}.bin", dtype=info["dtype"]).reshape(info["shape"])
            for info in input_info
        ]

    frame0 = load_frame(0)
    warmup = 10
    for _ in range(warmup):
        engine.run(frame0)
    start = perf_counter()
    for _ in range(args.loops):
        engine.run(frame0)
    elapsed = perf_counter() - start

    if args.outputs is not None:
        args.outputs.mkdir(parents=True, exist_ok=True)
        output_info = engine.get_output_tensors_info()
        for frame in range(args.frames):
            for info, tensor in zip(output_info, engine.run(load_frame(frame)), strict=True):
                tensor.tofile(args.outputs / f"{info['name']}_{frame}.bin")

    print(
        f"warmup={warmup} loops={args.loops} mean_ms={1000 * elapsed / args.loops:.6f} "
        f"fps={args.loops / elapsed:.6f} device_ms=nan"
    )


if __name__ == "__main__":
    main()
