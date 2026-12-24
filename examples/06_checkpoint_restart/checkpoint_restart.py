#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file checkpoint_restart.py
# \brief Example 06 (Python mirror): FieldState HDF5 checkpoint and restart
#       with SpectralEvolutionProblem and save_field_state_h5 / load_field_state_h5.
# \author Tommaso Barani

import os
import sys

import numpy as np

import alouette

# ---- the problem, pinned to checkpoint_restart.cxx -------------------------
N = 64                    # cells per axis
L = 32.0                  # domain [0, 32)^2
DT = 0.05                 # time step
SEED = 11                 # IC seed: the SAME for both runs
MEAN = 0.0                # IC mean
AMPLITUDE = 0.05          # IC noise amplitude around mean 0
DEFAULT_STEPS = 400

OUT_DIR = "out_checkpoint"
CKPT_NAME = "state.h5"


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


def _make_problem(name, grid, model, int_params):
    """Construct and configure a SpectralEvolutionProblem for spinodal CH.

    \\param name Problem identifier string.
    \\param grid Global spectral grid.
    \\param model Model instance to evolve.
    \\param int_params Time-integrator Parameters.
    \\return Configured SpectralEvolutionProblem instance.
    """
    problem = alouette.SpectralEvolutionProblem(name, grid)
    problem.set_model(model, ["phi"])
    problem.set_time_integrator("StabilizedSemiImplicit", int_params)
    return problem


def _first_half(grid, model, ic, int_params, half, ckpt, rank):
    """Run `half` steps in its own scope, save FieldState HDF5, then destroy.

    All objects are locals of this function, so after return the state exists
    only in the HDF5 file.

    \\param grid Global spectral grid.
    \\param model Model instance to evolve.
    \\param ic Initial-condition Coefficient.
    \\param int_params Time-integrator Parameters.
    \\param half Number of steps before checkpointing.
    \\param ckpt Destination HDF5 checkpoint path.
    \\param rank MPI rank of this process.
    """
    state = alouette.FieldState.periodic(grid, fft="r2c", device="host")
    state.add_field("phi", with_history=True)
    state.initialize_field("phi", ic, 0.0)

    problem = _make_problem("spinodal_ch_b", grid, model, int_params)
    problem.initialize(state)

    t = 0.0
    last_metrics = alouette.Parameters()
    for _ in range(half):
        report = problem.solve(state, t, DT)
        last_metrics = report.metrics
        t += DT

    # COLLECTIVE: every rank must call save_field_state_h5.
    alouette.save_field_state_h5(ckpt, state, t, DT, last_metrics)
    if rank == 0:
        print(f"checkpoint_restart: saved {ckpt} at t={t:g} ({half} steps)")


def _run_body(steps):
    """Drive run A, checkpoint/restart run B, and compare inside a session.

    \\param steps Total number of time steps to run.
    """
    rank = alouette.rank()
    half = steps // 2
    ckpt = os.path.join(OUT_DIR, CKPT_NAME)

    # ---- 1. model, grid, and initial-condition coefficient -----------------
    model = alouette.Model("spinodal_ch")
    grid = alouette.Grid(nx=N, ny=N, lx=L, ly=L)
    ic = alouette.NoiseCoefficient(MEAN, AMPLITUDE, SEED)
    int_params = alouette.Parameters()
    int_params.set_str("fft", "r2c")
    int_params.set_double("dt", DT)

    # ---- 2. run A: the uninterrupted reference trajectory ------------------
    state_a = alouette.FieldState.periodic(grid, fft="r2c", device="host")
    state_a.add_field("phi", with_history=True)
    state_a.initialize_field("phi", ic, 0.0)

    run_a = _make_problem("spinodal_ch_a", grid, model, int_params)
    run_a.initialize(state_a)
    t_a = 0.0
    for _ in range(steps):
        run_a.solve(state_a, t_a, DT)
        t_a += DT

    # ---- 3. run B (first half): stop, checkpoint, destroy ------------------
    _first_half(grid, model, ic, int_params, half, ckpt, rank)
    if rank == 0:
        print("  first-half FieldState and problem destroyed: the state "
              "exists only in the file")

    # ---- 4. run B (second half): load FieldState from HDF5 and continue ----
    state_b = alouette.FieldState.periodic(grid, fft="r2c", device="host")
    state_b.add_field("phi", with_history=True)
    # NOT initialized from `ic`: the checkpoint IS the initial condition.
    info = alouette.load_field_state_h5(ckpt, state_b)

    run_b = _make_problem("spinodal_ch_b", grid, model, int_params)
    run_b.initialize(state_b)
    t_b = info.time
    for _ in range(steps - half):
        run_b.solve(state_b, t_b, info.dt)
        t_b += info.dt

    # ---- 5. final report ---------------------------------------------------
    ua = state_a.field_snapshot("phi")
    ub = state_b.field_snapshot("phi")
    local_max = float(np.max(np.abs(ua - ub))) if ua.size > 0 else 0.0
    max_diff = _allreduce_scalar(local_max, "max")
    fa = run_a.lyapunov()  # COLLECTIVE
    fb = run_b.lyapunov()  # COLLECTIVE
    if rank == 0:
        verdict = ("bit-for-bit identical" if max_diff == 0.0
                   else "DIFFERENT (the restart is not exact!)")
        print(f"  t: uninterrupted {t_a:.17g}  restarted {t_b:.17g}")
        print(f"  F: uninterrupted {fa:.17g}  restarted {fb:.17g}")
        print(f"  max |phi_A - phi_B| = {max_diff:.3g}  -> {verdict}")
        print(f"  inspect the file:  h5dump -H {ckpt}")


def run(steps):
    """Run Example 06 inside a managed alouette session.

    \\param steps Total number of time steps to run.
    """
    with alouette.session():
        _run_body(steps)


def main(argv):
    """Parse argv and run Example 06.

    \\param argv Full argument vector (argv[1] = optional step count).
    \\return Process exit code (0 on success, 1 on failure).
    """
    steps = int(argv[1]) if len(argv) > 1 else DEFAULT_STEPS
    try:
        run(steps)
    except Exception as exc:  # noqa: BLE001 -- mirror the C++ catch-all
        sys.stderr.write(f"checkpoint_restart: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
