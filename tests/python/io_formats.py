#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file io_formats.py
# \brief Python OutputSeries format selection and legacy ASCII compatibility.
# \author Tommaso Barani

import math
from pathlib import Path
import sys

import numpy as np

import alouette


MODEL = "gp_fixture"
NX = 16
NY = 16
NZ = 1
LX = 2.0 * math.pi
LY = 2.0 * math.pi
DT = 0.01
LABEL = "fmt"


def main():
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} <output-directory>", file=sys.stderr)
        return 2
    base = Path(sys.argv[1])
    alouette.init()
    if alouette.size() != 1:
        raise RuntimeError("io_formats.py Task 3 check is serial-only")
    out = None
    solver = None
    model = None
    grid = None
    try:
        model = alouette.Model(MODEL)
        grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
        solver = alouette.Solver(grid, model, dt=DT)
        solver.set_field(0, np.full((NZ, NY, NX), 0.4))
        solver.set_field(1, np.full((NZ, NY, NX), 0.6))

        def write_one(name, token=None):
            nonlocal out
            kwargs = {} if token is None else {"format": token}
            out = alouette.OutputSeries(str(base / name), LABEL, solver, **kwargs)
            out.add("u0", 0)
            out.write(0.0)
            frame = Path(out.frame_path(0))
            collector = Path(out.collector_path())
            out = None
            return frame, collector

        default_frame, default_collector = write_one("default")
        for token in ["ascii", "binary", "hdf5"]:
            frame, collector = write_one(token, token)
            expected_frame_suffix = ".h5" if token == "hdf5" else ".vti"
            expected_collector_suffix = ".xmf" if token == "hdf5" else ".pvd"
            assert frame.suffix == expected_frame_suffix, (token, frame)
            assert collector.suffix == expected_collector_suffix, (token, collector)
            assert frame.is_file(), (token, frame)
            assert collector.is_file(), (token, collector)
            if token == "ascii":
                assert default_frame.read_bytes() == frame.read_bytes()
                assert default_collector.read_bytes() == collector.read_bytes()

        for index, bad in enumerate(["", "ASCII", "vti"]):
            bad_dir = base / f"invalid_{index}"
            try:
                out = alouette.OutputSeries(str(bad_dir), LABEL, solver, format=bad)
            except ValueError as error:
                assert "unknown output format value" in str(error), str(error)
            else:
                raise AssertionError(f"invalid format {bad!r} was accepted")
            finally:
                out = None
            assert not bad_dir.exists(), (bad, bad_dir)
    finally:
        out = None
        solver = None
        model = None
        grid = None
        alouette.finalize()
    print("PASS: Python OutputSeries formats and default ASCII byte stability")
    return 0


if __name__ == "__main__":
    sys.exit(main())
