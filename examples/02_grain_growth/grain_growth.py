#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file grain_growth.py
# \brief Example 02 in Python: multi-phase grain growth on the composable
#       FieldState + SpectralEvolutionProblem API.
# \author Tommaso Barani

import math
import sys

import numpy as np

import alouette

# ---- the problem, mirroring the constants in grain_growth.cxx --------------
KN = 128          # cells per axis (128^2)
KL = 64.0         # domain [0, 64)^2; the interface width sqrt(2 kappa / W)
                  # = sqrt(2) is ~3 cells
KDT = 0.1         # time step
KSNAP_EVERY = 30  # steps between frames
DEFAULT_STEPS = 600
OUT_DIR = "out_grain_growth"

GRAIN_FIELDS = ["phi0", "phi1", "phi2", "phi3"]
VTI_FIELDS = ["phi0", "phi1", "phi2", "phi3", "sumsq"]


def init_grains(state):
    """Fill the four grain fields with analytic TanhCircleCoefficient ICs.

    \\param state FieldState holding `phi0..phi3`.
    """
    radius = 0.18 * KL
    width = math.sqrt(2.0)
    centers = ((0.25 * KL, 0.25 * KL), (0.75 * KL, 0.25 * KL),
               (0.25 * KL, 0.75 * KL), (0.75 * KL, 0.75 * KL))
    for name, (cx, cy) in zip(GRAIN_FIELDS, centers):
        ic = alouette.TanhCircleCoefficient(cx, cy, radius, width, 1.0, 0.0)
        state.initialize_field(name, ic)


def refresh_sumsq(state):
    """Refresh the derived `sumsq = sum_a phi_a^2` field on this rank's slab.

    \\param state FieldState holding `phi0..phi3` and `sumsq`.
    """
    acc = None
    for name in GRAIN_FIELDS:
        v = state.field_snapshot(name)
        acc = v * v if acc is None else acc + v * v
    state.set_field_local("sumsq", acc)


def _run_body(steps):
    """Drive the composable workflow inside an active alouette session.

    All live handles remain local to this helper frame so they are destroyed
    before ``alouette.session()`` exits and calls ``finalize()``.

    \\param steps Number of time steps to take.
    """
    # ---- 1. grid and decomposition-matched FieldState ----------------------
    grid = alouette.Grid(nx=KN, ny=KN, lx=KL, ly=KL)
    state = alouette.FieldState.periodic(grid, fft="r2c", device="host")
    for name in GRAIN_FIELDS:
        state.add_field(name, with_history=True)
    state.add_field("sumsq", with_history=False)

    # ---- 2. initial state --------------------------------------------------
    init_grains(state)
    refresh_sumsq(state)

    # ---- 3. model and SpectralEvolutionProblem -----------------------------
    model = alouette.Model("grain_growth")
    problem = alouette.SpectralEvolutionProblem("grain_growth", grid)
    problem.set_model(model, GRAIN_FIELDS)
    integrator_params = alouette.Parameters()
    integrator_params.set_str("fft", "r2c")
    problem.set_time_integrator("StabilizedSemiImplicit", integrator_params)

    # ---- 4. post-processing ------------------------------------------------
    vti_pp = alouette.VtiPostProcessing(
        OUT_DIR, "grain_growth", VTI_FIELDS, every=1
    )

    problem.initialize(state)

    F0 = problem.lyapunov()  # collective: every rank
    if alouette.rank() == 0:
        print(f"grain_growth: {KN}x{KN}, L={KL:g}, dt={KDT:g}, steps={steps}")
        print(f"  F(0) = {F0:.10g}  (four grains of radius {0.18 * KL:.2f})")

    # ---- 5. explicit user-owned time loop ----------------------------------
    t = 0.0
    for n in range(1, steps + 1):
        report = problem.solve(state, t, KDT)
        state.update()
        t += KDT
        if n % KSNAP_EVERY == 0:
            refresh_sumsq(state)
            vti_pp.execute(state, t, KDT, report.metrics)  # collective
            F_now = report.metrics.get_double("lyapunov")
            if alouette.rank() == 0:
                print(f"  t={t:7.3f}  F={F_now:.10g}")

    # ---- 6. final report ---------------------------------------------------
    F1 = problem.lyapunov()
    if alouette.rank() == 0:
        verdict = "decreased" if F1 < F0 else "DID NOT DECREASE"
        print(f"  F({steps}) = {F1:.10g}  ({verdict})")
        print(f"  wrote {OUT_DIR}/grain_growth.pvd")
        print(f"  open in ParaView:  paraview {OUT_DIR}/grain_growth.pvd")


def run(steps):
    """Run Example 02 inside a managed alouette runtime session.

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
