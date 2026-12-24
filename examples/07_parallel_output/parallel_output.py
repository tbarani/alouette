#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file parallel_output.py
# \brief Example 07 in Python: parallel FieldState, NoiseCoefficient,
#       SpectralEvolutionProblem, and VtiPostProcessing (.vti / .pvti).
# \author Tommaso Barani

import sys

import numpy as np

import alouette

KN = 128          # Cells per axis (the C++ example's kN).
KL = 64.0         # Domain [0, 64)^2.
KDT = 0.05        # Time step.
SNAP_EVERY = 30   # Steps between frames.
STEPS_DEFAULT = 600
SEED = 7          # Deterministic global-index noise seed.
MEAN = 0.0        # Zero-mean noise for spinodal separation.
AMPLITUDE = 0.05  # Perturbation half-width.


def _allreduce_scalar(value, op_name):
    """Reduce a scalar across MPI_COMM_WORLD when running on multiple ranks.

    \\param value Local scalar value.
    \\param op_name Reduction operation ('sum', 'min', or 'max').
    \\return Globally reduced float value.
    """
    if alouette.size() == 1:
        return float(value)
    from mpi4py import MPI  # imported only after alouette.init()

    op = {"sum": MPI.SUM, "min": MPI.MIN, "max": MPI.MAX}[op_name]
    return float(MPI.COMM_WORLD.allreduce(float(value), op=op))


def _global_mean(snap, grid):
    """Compute the global mean over all grid cells from a local slab.

    \\param snap Local (Nz, Ny, Nx) slab snapshot.
    \\param grid Global spectral grid.
    \\return Global mean value across all ranks.
    """
    cells = float(grid.nx * grid.ny * grid.nz)
    return _allreduce_scalar(float(np.sum(snap)), "sum") / cells


def _run_body(steps):
    """Drive the parallel workflow so all handles die before finalize().

    \\param steps Number of time steps to execute.
    """
    rank = alouette.rank()
    nranks = alouette.size()
    out_dir = f"out_parallel_np{nranks}"

    # ---- 1. model and global grid ------------------------------------------
    model = alouette.Model("spinodal_ch")
    grid = alouette.Grid(nx=KN, ny=KN, lx=KL, ly=KL)

    # ---- 2. decomposition-matched FieldState -------------------------------
    state = alouette.FieldState.periodic(grid, fft="r2c", device="host")
    state.add_field("phi", with_history=True)

    # Every rank reports its own slab once. This is the ONE place where
    # per-rank output is the point: it makes the decomposition visible.
    ox0, oy0, _ = state.local_origin()
    lnx, lny, _ = state.local_shape()
    print(f"  rank {rank}/{nranks}: slab = "
          f"[{ox0}..{ox0 + lnx - 1}] x [{oy0}..{oy0 + lny - 1}] "
          f"(local {lnx}x{lny})")

    # ---- 3. MPI-invariant initial condition --------------------------------
    # NoiseCoefficient hashes the GLOBAL index (ox0 + i, oy0 + j, oz0 + k), so
    # every rank count starts from the exact same physical field.
    ic = alouette.NoiseCoefficient(MEAN, AMPLITUDE, SEED)
    state.initialize_field("phi", ic, 0.0)

    # ---- 4. composable evolution problem -----------------------------------
    problem = alouette.SpectralEvolutionProblem("spinodal_ch", grid)
    problem.set_model(model, ["phi"])
    int_params = alouette.Parameters()
    int_params.set_str("fft", "r2c")
    int_params.set_double("dt", KDT)
    problem.set_time_integrator("StabilizedSemiImplicit", int_params)
    problem.initialize(state)

    # ---- 5. post-processing (.vti at np = 1, .pvti mosaic at np > 1) -------
    vti_pp = alouette.VtiPostProcessing(out_dir, "parallel", ["phi"], every=1)

    # Collective: every rank must call lyapunov(); only rank 0 prints.
    F0 = problem.lyapunov()
    if rank == 0:
        print(f"parallel_output: {KN}x{KN}, L={KL:g}, dt={KDT:g}, "
              f"steps={steps}")
        print(f"  F(0) = {F0:.12g}")

    # ---- 6. time loop ------------------------------------------------------
    t = 0.0
    frame_count = 0
    for n in range(steps):
        report = problem.solve(state, t, KDT)
        t += KDT
        if (n + 1) % SNAP_EVERY == 0:
            vti_pp.execute(state, t, KDT, report.metrics)  # collective
            frame_count += 1

    # ---- 7. final report ---------------------------------------------------
    F1 = problem.lyapunov()  # collective
    mean = _global_mean(state.field_snapshot("phi"), grid)
    pvd = f"{out_dir}/parallel.pvd"
    if rank == 0:
        print(f"  F({steps}) = {F1:.12g}  (compare across np: must agree)")
        print(f"  mean phi = {mean:.12g}  (conserved)")
        print(f"  wrote {frame_count} frames + {pvd}")
        print(f"  verify with:  ./scripts/verify_vti.sh {out_dir}")


def run(steps):
    """Run Example 07 inside a managed alouette session.

    \\param steps Number of time steps to execute.
    """
    with alouette.session():
        _run_body(steps)


def main(argv):
    """Entry point: parse optional step count and run Example 07.

    \\param argv sys.argv[1:]; argv[0] is an optional step count.
    \\return The process exit code.
    """
    steps = int(argv[0]) if argv else STEPS_DEFAULT
    try:
        run(steps)
    except Exception as exc:  # noqa: BLE001 -- mirror the C++ catch-all
        print(f"parallel_output: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
