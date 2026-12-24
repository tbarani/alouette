#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file grand_potential.py
# \brief Example 03 in Python: grand-potential (KKS/Plapp) two-phase model on
#       the composable FieldState + SpectralEvolutionProblem API.
# \author Tommaso Barani

import sys

import numpy as np

import alouette

# ---- the problem, mirroring the constants in grand_potential.cxx -----------
KN = 128            # cells per axis (128^2)
KL = 8.0            # domain [0, 8)^2: 40 interface widths across
KDT = 0.05          # time step
KSNAP_EVERY = 50    # steps between frames
KPHI_MEAN = 0.5     # barrier top so both phases nucleate
KPHI_NOISE = 0.05   # initial perturbation amplitude on phi
KC0 = 0.45          # mean composition: middle of the two-phase window
                    # [0.20, 0.70], so equilibrium mu settles near mu* = 0.1
KSEED_PHI = 31      # seed for the phi noise
DEFAULT_STEPS = 1000
OUT_DIR = "out_grand_potential"

# gp_fixture thermodynamic parameters (from free_energies/gp_fixture.json),
# used to refresh the derived "mu" field inside FieldState before VTI output
# because Python's Model.derived_field() currently takes a legacy Solver.
CA_EQ = 0.7
CB_EQ = 0.2
CHI_A = 0.8
CHI_B = 1.2
MU_EQ = 0.1

EVOLVED_FIELDS = ["phi", "c"]
VTI_FIELDS = ["phi", "c", "mu"]


def _global_mean(state, name, grid):
    """Compute the global mean of a field across all MPI ranks.

    \\param state Active FieldState holding the field.
    \\param name  Field name to reduce.
    \\param grid  Global Grid defining total cell count.
    \\return Global mean identical on every rank.
    """
    local_sum = float(np.sum(state.field_snapshot(name)))
    if alouette.size() == 1:
        total_sum = local_sum
    else:
        from mpi4py import MPI  # noqa: PLC0415
        total_sum = MPI.COMM_WORLD.allreduce(local_sum, op=MPI.SUM)
    total_cells = float(grid.nx * grid.ny * grid.nz)
    return total_sum / total_cells


def _refresh_mu(state):
    """Compute and store the derived chemical potential `mu` in `state`.

    Matches `free_energies/gp_fixture.json`:
    \\verbatim
      h(phi) = phi^2 * (3 - 2*phi)
      c_eq   = h * ca_eq + (1 - h) * cb_eq
      chi    = h * chi_a + (1 - h) * chi_b
      mu     = mu_eq + (c - c_eq) / chi
    \\endverbatim

    \\param state FieldState containing `phi`, `c`, and `mu`.
    """
    phi = state.field_snapshot("phi")
    c = state.field_snapshot("c")
    h = phi * phi * (3.0 - 2.0 * phi)
    c_eq = h * CA_EQ + (1.0 - h) * CB_EQ
    chi = h * CHI_A + (1.0 - h) * CHI_B
    mu = MU_EQ + (c - c_eq) / chi
    state.set_field_local("mu", mu)


def _run_body(steps):
    """Drive the composable workflow inside an active alouette session.

    All live handles stay local to this helper frame so they are destroyed
    before ``alouette.session()`` exits and calls ``finalize()``.

    \\param steps Number of time steps to take.
    """
    # ---- 1. grid and decomposition-matched FieldState ----------------------
    grid = alouette.Grid(nx=KN, ny=KN, lx=KL, ly=KL)
    state = alouette.FieldState.periodic(grid, fft="r2c", device="host")
    state.add_field("phi", with_history=True)
    state.add_field("c", with_history=True)
    state.add_field("mu", with_history=False)

    # ---- 2. initial state --------------------------------------------------
    state.initialize_field(
        "phi", alouette.NoiseCoefficient(KPHI_MEAN, KPHI_NOISE, KSEED_PHI)
    )
    state.initialize_field("c", alouette.ConstantCoefficient(KC0))

    # ---- 3. model and SpectralEvolutionProblem -----------------------------
    # Only {"phi", "c"} are passed to set_model(); writes() excludes "mu".
    model = alouette.Model("gp_fixture")
    problem = alouette.SpectralEvolutionProblem("gp_fixture", grid)
    problem.set_model(model, EVOLVED_FIELDS)
    if problem.writes() != EVOLVED_FIELDS:
        raise RuntimeError(
            "grand_potential: SpectralEvolutionProblem.writes() mismatch"
        )
    integrator_params = alouette.Parameters()
    integrator_params.set_str("fft", "r2c")
    problem.set_time_integrator("StabilizedSemiImplicit", integrator_params)

    # ---- 4. post-processing ------------------------------------------------
    vti_pp = alouette.VtiPostProcessing(
        OUT_DIR, "grand_potential", VTI_FIELDS, every=1
    )

    problem.initialize(state)
    _refresh_mu(state)

    F0 = problem.lyapunov()  # collective
    mean_c0 = _global_mean(state, "c", grid)
    if alouette.rank() == 0:
        print(f"grand_potential: {KN}x{KN}, L={KL:g}, dt={KDT:g}, "
              f"steps={steps}")
        print(f"  F(0) = {F0:.10g}   mean c = {mean_c0:.12g}")

    # ---- 5. explicit user-owned time loop ----------------------------------
    t = 0.0
    for n in range(1, steps + 1):
        report = problem.solve(state, t, KDT)
        state.update()
        t += KDT
        if n % KSNAP_EVERY == 0:
            _refresh_mu(state)
            mean_mu = _global_mean(state, "mu", grid)
            mean_c = _global_mean(state, "c", grid)
            F_now = report.metrics.get_double("lyapunov")
            vti_pp.execute(state, t, KDT, report.metrics)  # collective
            if alouette.rank() == 0:
                print(f"  t={t:7.3f}  F={F_now:.10g}  mean c={mean_c:.12g}"
                      f"  mean mu={mean_mu:.6g}")

    # ---- 6. final report ---------------------------------------------------
    F1 = problem.lyapunov()
    mean_c1 = _global_mean(state, "c", grid)
    if alouette.rank() == 0:
        print(f"  F({steps}) = {F1:.10g}")
        print(f"  mean c drift = {mean_c1 - mean_c0:.3g}  "
              f"(conserved by construction)")
        print(f"  wrote {OUT_DIR}/grand_potential.pvd  "
              f"(each frame carries phi, c AND mu)")
        print(f"  open in ParaView:  paraview {OUT_DIR}/grand_potential.pvd")


def run(steps):
    """Run Example 03 inside a managed alouette runtime session.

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
