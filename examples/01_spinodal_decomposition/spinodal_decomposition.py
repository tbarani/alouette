#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file spinodal_decomposition.py
# \brief Example 01 in Python: binary Cahn-Hilliard spinodal decomposition on
#       the composable FieldState + SpectralEvolutionProblem API.
# \author Tommaso Barani

import sys

import numpy as np

import alouette

# ---- the problem, mirroring the constants in spinodal_decomposition.cxx ----
KN = 128            # cells per axis (128^2)
KL = 64.0           # domain [0, 64)^2; kappa = 0.125 gives ~20 spinodal
                    # wavelengths of pi across the box
KDT = 0.05          # time step
KSNAP_EVERY = 50    # steps between VTI/CSV outputs and prints
KMEAN_PHI = 0.0     # initial mean composition
KNOISE_AMP = 0.05   # initial perturbation amplitude
KSEED = 20261013    # IC seed, fixed so runs are reproducible
DEFAULT_STEPS = 1000
OUT_DIR = "out_spinodal"


def _global_mean_and_max_abs(state, name, grid):
    """Compute global mean and max|field| across all MPI ranks.

    \\param state Active FieldState holding the field.
    \\param name  Field name to reduce.
    \\param grid  Global Grid defining total cell count.
    \\return Tuple `(mean, max_abs)` identical on every rank.
    """
    slab = state.field_snapshot(name)
    local_sum = float(np.sum(slab))
    local_max = float(np.max(np.abs(slab))) if slab.size > 0 else 0.0
    if alouette.size() == 1:
        total_sum = local_sum
        global_max = local_max
    else:
        from mpi4py import MPI  # noqa: PLC0415
        comm = MPI.COMM_WORLD
        total_sum = comm.allreduce(local_sum, op=MPI.SUM)
        global_max = comm.allreduce(local_max, op=MPI.MAX)
    total_cells = float(grid.nx * grid.ny * grid.nz)
    return total_sum / total_cells, global_max


def _run_body(steps):
    """Drive the composable workflow inside an active alouette session.

    All live handles (`grid`, `state`, `problem`, `model`, post-processings)
    stay local to this helper frame so they are destroyed before
    ``alouette.session()`` exits and calls ``finalize()``.

    \\param steps Number of time steps to take.
    """
    # ---- 1. grid and decomposition-matched FieldState ----------------------
    grid = alouette.Grid(nx=KN, ny=KN, lx=KL, ly=KL)
    state = alouette.FieldState.periodic(grid, fft="r2c", device="host")
    state.add_field("phi", with_history=True)

    # ---- 2. initial state --------------------------------------------------
    # NoiseCoefficient hashes the GLOBAL index, so the IC is MPI-invariant.
    ic = alouette.NoiseCoefficient(KMEAN_PHI, KNOISE_AMP, KSEED)
    state.initialize_field("phi", ic)

    # ---- 3. model and SpectralEvolutionProblem -----------------------------
    model = alouette.Model("spinodal_ch")
    problem = alouette.SpectralEvolutionProblem("spinodal_ch", grid)
    problem.set_model(model, ["phi"])
    integrator_params = alouette.Parameters()
    integrator_params.set_str("fft", "r2c")
    problem.set_time_integrator("StabilizedSemiImplicit", integrator_params)

    # ---- 4. post-processing observers --------------------------------------
    csv_path = f"{OUT_DIR}/diagnostics.csv"
    vti_pp = alouette.VtiPostProcessing(
        OUT_DIR, "spinodal", ["phi"], every=KSNAP_EVERY
    )
    csv_pp = alouette.CsvDiagnosticsPostProcessing(
        csv_path, ["phi"], every=KSNAP_EVERY
    )
    problem.add_post_processing(vti_pp)
    problem.add_post_processing(csv_pp)

    problem.initialize(state)

    # Collectives before the rank-0 guard.
    F0 = problem.lyapunov()
    mean0, _ = _global_mean_and_max_abs(state, "phi", grid)
    if alouette.rank() == 0:
        print(f"spinodal_decomposition: {KN}x{KN}, L={KL:g}, dt={KDT:g}, "
              f"steps={steps}")
        print(f"  F(0) = {F0:.10g}   mean phi = {mean0:.12g}")

    # ---- 5. explicit user-owned time loop ----------------------------------
    t = 0.0
    for n in range(1, steps + 1):
        report = problem.solve(state, t, KDT)
        state.update()
        t += KDT
        problem.execute_post_processings(state, t, KDT)
        if n % KSNAP_EVERY == 0:
            F_now = report.metrics.get_double("lyapunov")
            _, vmax = _global_mean_and_max_abs(state, "phi", grid)
            if alouette.rank() == 0:
                print(f"  t={t:7.3f}  F={F_now:.10g}  max|phi|={vmax:.4f}")

    # ---- 6. final report ---------------------------------------------------
    F1 = problem.lyapunov()
    mean1, _ = _global_mean_and_max_abs(state, "phi", grid)
    if alouette.rank() == 0:
        verdict = "decreased" if F1 < F0 else "DID NOT DECREASE"
        print(f"  F({steps}) = {F1:.10g}  ({verdict})")
        print(f"  mean phi drift = {mean1 - mean0:.3g}  "
              f"(conserved to roundoff)")
        print(f"  wrote {OUT_DIR}/spinodal.pvd and {csv_path}")
        print(f"  open in ParaView:  paraview {OUT_DIR}/spinodal.pvd")


def run(steps):
    """Run Example 01 inside a managed alouette runtime session.

    \\param steps Number of time steps to take.
    """
    with alouette.session():
        _run_body(steps)


def main():
    """Entry point: parse optional step count from argv[1] and run."""
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_STEPS
    run(steps)


if __name__ == "__main__":
    main()
