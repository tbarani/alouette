# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
## \file
# \brief Compare full short-horizon fields from separate Host and CUDA solver processes.
# \author Tommaso Barani

import argparse
from array import array
import math
import os
from pathlib import Path
import subprocess
import tempfile

FIELD_TOL = 1e-10
REDUCTION_TOL = 1e-12  # fields and domain-normalized diagnostics are O(1)


def compare(prefix, dimension):
    three_d = dimension == "3"
    expected = (
        16 * 12 * (10 if three_d else 1)
        + 3 * 16**2 * (16 if three_d else 1)
        + 4 * 8 * 192 * (8 if three_d else 1)
        + 4 * 48**(3 if three_d else 2)
        + 2 * 16**2 * (5 if three_d else 1)
    )
    host, cuda = (array("d", []) for _ in range(2))
    for data, backend in ((host, "host"), (cuda, "cuda")):
        data.frombytes(Path(f"{prefix}.{backend}.fields").read_bytes())
        if len(data) != expected:
            raise ValueError(f"{backend}: expected {expected} field values, got {len(data)}")
    worst = 0.0
    for i, (h, d) in enumerate(zip(host, cuda, strict=True)):
        error = abs(h - d)
        if not error < FIELD_TOL:
            raise ValueError(f"field value {i}: Host {h}, CUDA {d}, abs error {error}")
        worst = max(worst, error)
    print(f"PASS {expected} short-horizon field values: max abs difference={worst:.6e}")

    labels = ("ch.initial_mean", "ch.initial_energy", "ch.short_mean", "ch.short_energy",
              "flat.final_energy", "grain.initial_energy", "grain.final_energy")
    rows = [
        [line.split() for line in Path(f"{prefix}.{backend}.reductions").read_text().splitlines()]
        for backend in ("host", "cuda")
    ]
    for name, (hl, h), (dl, d) in zip(labels, *rows, strict=True):
        error = abs(float(h) - float(d))
        if name != hl or name != dl or not math.isfinite(error) or error >= REDUCTION_TOL:
            raise ValueError(f"reduction {name}: Host {hl}={h}, CUDA {dl}={d}")
        print(f"reduction {name}: abs difference={error:.6e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("cuda")
    parser.add_argument("dimension", choices=("2", "3"))
    parser.add_argument("fft", choices=("r2c", "c2c"))
    args = parser.parse_args()
    separate_host = Path(args.host).resolve() != Path(args.cuda).resolve()
    with tempfile.TemporaryDirectory(prefix="periodic_physics_", dir=Path.cwd()) as tmp:
        prefix = Path(tmp) / "fixture"
        for binary, mode in ((args.host, "seed"), (args.host, "host"), (args.cuda, "cuda")):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""} if separate_host and mode != "cuda" else None
            subprocess.run([binary, mode, args.dimension, args.fft, str(prefix)], env=env, check=True)
        compare(prefix, args.dimension)


if __name__ == "__main__":
    main()
