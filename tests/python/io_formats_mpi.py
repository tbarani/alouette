#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file io_formats_mpi.py
# \brief Collective Python output parity against gathered global solver state.
# \author Tommaso Barani

from pathlib import Path
import shutil
import sys

import numpy as np

import alouette
from io_formats import (DT, FORMATS, LX, LY, PARITY_LABEL, assert_same_values,
                        decode_u0, expected_paths, mosaic_pieces)


NX = 65
NY = 64
NZ = 1


def write_series(solver, directory, token):
    """Write one collective frame on every rank, then release the series."""
    out = None
    try:
        out = alouette.OutputSeries(str(directory), PARITY_LABEL, solver,
                                    format=token)
        out.add("u0", 0)
        out.write(solver.time())
        frame = Path(out.frame_path(0))
        collector = Path(out.collector_path())
        expected_frame, expected_collector = expected_paths(
            directory, token, parallel=True)
        if frame != expected_frame or collector != expected_collector:
            raise AssertionError(f"wrong MPI paths: {frame} / {collector}")
        return frame, collector
    finally:
        out = None


def main():
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <output-directory>", file=sys.stderr)
        return 2
    base = Path(sys.argv[1]).resolve()
    alouette.init()
    rank = alouette.rank()
    nranks = alouette.size()
    if nranks != 2:
        alouette.finalize()
        raise RuntimeError("io_formats_mpi.py requires exactly two ranks")
    solver = None
    model = None
    grid = None
    expected = None
    paths = {}
    try:
        if rank == 0:
            if base.exists():
                shutil.rmtree(base)
            base.mkdir(parents=True)
        model = alouette.Model("mms_ch")
        grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
        solver = alouette.Solver(grid, model, dt=DT)
        # Cleanup barrier, not a physics reference: rank 0 removed the old
        # tree before constructing the solver, and the collective Allgather
        # cannot complete until rank 0 participates after that removal.
        solver.gather(0)
        solver.set_field(0, np.full((NZ, NY, NX), 0.3))
        solver.step()
        for token in FORMATS:
            paths[token] = write_series(solver, base / token, token)
        # Collective on every rank; only rank 0 receives the owned global copy.
        expected = solver.gather(0)
    finally:
        solver = None
        model = None
        grid = None
        alouette.finalize()

    if rank != 0:
        return 0
    if not isinstance(expected, np.ndarray):
        raise AssertionError("rank 0 did not receive the gathered global field")
    global_extent = (0, NX - 1, 0, NY - 1, 0, 0)
    for token in FORMATS:
        frame, collector = paths[token]
        if not frame.is_file() or not collector.is_file():
            raise AssertionError(f"missing {token} output: {frame} / {collector}")
        if token == "hdf5":
            values, shape, _, _ = decode_u0(frame, token)
            if shape != expected.shape:
                raise AssertionError(f"HDF5 shape {shape}, expected {expected.shape}")
            assert_same_values(values, expected.ravel(), "MPI HDF5 global u0")
            continue

        pieces = mosaic_pieces(frame)
        if len(pieces) != nranks:
            raise AssertionError(f"{frame}: {len(pieces)} pieces, expected {nranks}")
        sources = set()
        for mosaic_box, source in pieces:
            if source in sources:
                raise AssertionError(f"duplicate PVTI source {source}")
            sources.add(source)
            piece_path = frame.parent / source
            values, shape, whole, piece = decode_u0(piece_path, token)
            if whole != global_extent or piece != mosaic_box:
                raise AssertionError(f"{piece_path}: extent mismatch "
                                     f"{whole} / {piece} versus {mosaic_box}")
            x0, x1, y0, y1, z0, z1 = piece
            expected_piece = expected[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1]
            if shape != expected_piece.shape:
                raise AssertionError(f"{piece_path}: shape {shape}, "
                                     f"expected {expected_piece.shape}")
            assert_same_values(values, expected_piece.ravel(),
                               f"MPI {token} piece {source}")
    print("PASS: collective Python ASCII/binary/HDF5 output matches gathered state")
    return 0


if __name__ == "__main__":
    sys.exit(main())
