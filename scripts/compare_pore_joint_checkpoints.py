#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""
\file
\brief Compare mixed-boundary pore HDF5 checkpoints field by field.
\author Tommaso Barani
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

NAMES = ("phi", "T", "psi", "rho", "phi_old", "T_old", "psi_old")


def read(path):
    """Read the seven global fields and time from one checkpoint."""
    with h5py.File(path, "r") as handle:
        fields = {name: handle[f"u{i}"][:] for i, name in enumerate(NAMES)}
        time = float(handle.attrs["time"])
    return time, fields


def main():
    """Report max-absolute and relative differences; refuse mismatched grids."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    ta, a = read(args.first)
    tb, b = read(args.second)
    if any(a[k].shape != b[k].shape for k in NAMES):
        raise SystemExit("checkpoint grid shapes differ")
    report = {"first": str(args.first), "second": str(args.second),
              "time_first_s": ta, "time_second_s": tb, "fields": {}}
    for key in NAMES:
        difference = float(np.max(np.abs(a[key] - b[key])))
        scale = float(np.max(np.abs(a[key])))
        report["fields"][key] = {
            "max_abs_difference": difference,
            "max_abs_value": scale,
            "relative": difference / scale if scale else 0.0,
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
