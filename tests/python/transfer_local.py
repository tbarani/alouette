#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file transfer_local.py
# \brief Rank-local scatter, robust gather and coordinated transfer refusals.
# \author Tommaso Barani

import numpy as np
import alouette


def expected_global(nx, ny, nz):
    values = np.empty((nz, ny, nx), dtype=np.float64)
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                values[k, j, i] = 0.1 + 0.001 * (i + nx * (j + ny * k))
    return values


def main():
    alouette.init()
    grid = alouette.Grid(nx=16, ny=12, lx=8.0, ly=6.0)
    model = alouette.Model("spinodal_ch")
    solver = alouette.Solver(grid, model, dt=0.01)
    rank = alouette.rank()
    size = alouette.size()

    view = solver.field(0)
    lnz, lny, lnx = view.shape
    x0, y0, z0 = solver.local_x0(), solver.local_y0(), solver.local_z0()
    local = np.empty((lnz, lny, lnx), dtype=np.float64)
    for k in range(lnz):
        for j in range(lny):
            for i in range(lnx):
                local[k, j, i] = 0.1 + 0.001 * (
                    (x0 + i) + 16 * ((y0 + j) + 12 * (z0 + k)))

    # The local path: no global array on any rank.
    solver.set_field_local(0, local)
    assert np.array_equal(np.asarray(view), local), "set_field_local did not copy"

    gathered = solver.gather(0)
    if rank == 0:
        assert gathered is not None
        assert gathered.shape == (1, 12, 16), gathered.shape
        assert np.array_equal(gathered, expected_global(16, 12, 1)), (
            "gather did not reconstruct the global field")
    else:
        assert gathered is None

    # The global path still round-trips.
    global_values = expected_global(16, 12, 1)
    solver.set_field(0, global_values)
    gathered = solver.gather(0)
    if rank == 0:
        assert np.array_equal(gathered, global_values)

    # A rank-local bad shape must refuse on EVERY rank, not hang the peers.
    before_refusal = np.asarray(view).copy()
    bad_shape = np.zeros((lnz, lny, max(lnx - 1, 0)), dtype=np.float64)
    if size > 1 and rank == 1:
        try:
            solver.set_field_local(0, bad_shape)
        except RuntimeError as error:
            assert "set_field_local" in str(error), str(error)
        else:
            raise AssertionError("a rank-local bad shape was accepted")
    elif size > 1:
        try:
            solver.set_field_local(0, local)
        except RuntimeError as error:
            assert "set_field_local" in str(error), str(error)
        else:
            raise AssertionError("the coordinated shape refusal did not reach rank 0")

    assert np.array_equal(np.asarray(view), before_refusal), (
        "a refused set_field_local changed the field")

    # A rank-local bad index must refuse on EVERY rank before any send/recv.
    if size > 1 and rank == 1:
        try:
            solver.gather(99)
        except RuntimeError as error:
            assert "gather" in str(error), str(error)
        else:
            raise AssertionError("a rank-local bad gather index was accepted")
    elif size > 1:
        try:
            solver.gather(0)
        except RuntimeError as error:
            assert "gather" in str(error), str(error)
        else:
            raise AssertionError("the coordinated index refusal did not reach rank 0")

    # A refusal must leave the solver usable: one step and a gather.
    solver.step()
    gathered = solver.gather(0)
    if rank == 0:
        assert gathered is not None and np.isfinite(gathered).all()

    del view, solver, model
    alouette.finalize()
    print("PASS local scatter, gather and coordinated transfer refusals")


if __name__ == "__main__":
    main()
