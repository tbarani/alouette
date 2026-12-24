#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file run.py
# \brief Example 11: guided tour of the composable `alouette` Python API
#       (`session`, `Parameters`, `Grid`, `FieldState.periodic`,
#       `Coefficient`, `SpectralEvolutionProblem`, `HomogenizationProblem`,
#       `VtiPostProcessing`, `CsvDiagnosticsPostProcessing`, and `gp_fixture`
#       derived `mu` recovery).
# \author Tommaso Barani

import sys

import numpy as np

import alouette

STEPS_DEFAULT = 20
DT = 0.05
MODEL = "gp_fixture"   # grand-potential (KKS/Plapp) model: fields (phi, c)
NX = 64
NY = 64
LX = 2.0 * np.pi
LY = 2.0 * np.pi
C0 = 0.45              # middle of gp_fixture's two-phase window [0.20, 0.70]
SEED = 7
OUT_DIR = "out_python_bindings"
COND_ALPHA = 1.0
COND_BETA = 10.0


def _run_body(steps):
    """Run the composable Python tour inside an active alouette session.

    All live handles (FieldState, Problem, PostProcessing, Solver) stay in
    this helper frame so they are released before ``alouette.session()`` exits
    and calls ``finalize()``.

    \\param steps Number of time steps to execute.
    """
    rank = alouette.rank()
    nranks = alouette.size()

    # ---- 1. physics registry -----------------------------------------------
    names = alouette.registered_physics_names()
    if rank == 0:
        print(
            f"python_bindings: {nranks} rank(s); "
            f"{len(names)} models in the registry"
        )
        print(f"  e.g. {', '.join(names[:4])}, ...")

    # ---- 2. Grid and typed Parameters --------------------------------------
    grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
    evo_params = alouette.Parameters()
    evo_params.set_str("fft", "r2c")
    evo_params.set_double("dt", DT)

    hom_params = alouette.Parameters()
    hom_params.set_str("fft", "r2c")
    hom_params.set_int("max_iter", 200)
    hom_params.set_double("eta_tol", 1e-6)

    # ---- 3. decomposition-matched FieldState + Coefficients ----------------
    state = alouette.FieldState.periodic(grid, fft="r2c", device="host")
    state.add_field("phi", with_history=True)
    state.add_field("c", with_history=True)
    state.initialize_field("phi", alouette.NoiseCoefficient(0.5, 0.05, SEED))
    state.initialize_field("c", alouette.ConstantCoefficient(C0))

    if rank == 0:
        print(
            f"  local slab: shape {state.local_shape()}, "
            f"origin {state.local_origin()}"
        )

    # ---- 4. evolution and homogenization problems --------------------------
    evolution = alouette.SpectralEvolutionProblem("gp_tour", grid)
    evolution.set_model(MODEL, ["phi", "c"])
    evolution.set_time_integrator("StabilizedSemiImplicit", evo_params)
    evolution.initialize(state)

    homogenization = alouette.HomogenizationProblem(
        "thermal_hom", grid, alouette.HomogenizationKind.Thermal
    )
    homogenization.set_phase_field("phi", 0.0, 1.0)
    homogenization.set_scalar_map(
        alouette.ScalarMap.HInterpolation, COND_ALPHA, COND_BETA
    )
    homogenization.set_cadence(max(1, steps))
    homogenization.set_solver_parameters(hom_params)
    homogenization.initialize(state)

    # ---- 5. post-processing observers --------------------------------------
    vti = alouette.VtiPostProcessing(OUT_DIR, "tour", ["phi", "c"], every=1)
    csv_pp = alouette.CsvDiagnosticsPostProcessing(
        f"{OUT_DIR}/diagnostics.csv", ["phi", "c"], every=1
    )

    init_metrics = alouette.Parameters()
    init_metrics.set_double("lyapunov", evolution.lyapunov())
    vti.execute(state, 0.0, DT, init_metrics)
    csv_pp.execute(state, 0.0, DT, init_metrics)

    # ---- 6. explicit time loop ---------------------------------------------
    t = 0.0
    for _ in range(steps):
        evo_report = evolution.solve(state, t, DT)
        hom_report = homogenization.solve(state, t, DT)
        t += DT
        metrics = alouette.Parameters()
        metrics.merge(evo_report.metrics)
        if (
            hom_report.metrics.contains("skipped")
            and not hom_report.metrics.get_bool("skipped")
        ):
            metrics.merge(hom_report.metrics)
        csv_pp.execute(state, t, DT, metrics)

    vti.execute(state, t, DT, init_metrics)

    # ---- 7. diagnostics ----------------------------------------------------
    energy = evolution.lyapunov()  # collective
    phi_slab = state.field_snapshot("phi")
    k_eff = homogenization.last_effective_tensor()
    if rank == 0:
        print(f"  t = {t:.3f}")
        print(f"  F = {energy:.10g}  (collective: same value on every rank)")
        print(
            f"  phi slab: shape {phi_slab.shape}, "
            f"mean {float(np.mean(phi_slab)):.6g}"
        )
        if k_eff.shape == (3, 3):
            print(
                f"  k_eff (xx, yy) = ({k_eff[0, 0]:.8g}, {k_eff[1, 1]:.8g})"
            )

    # ---- 8. derived `mu` recovery on gp_fixture (legacy Solver helper) -----
    # Model.derived_field(name, solver) recovers pointwise quantities such as
    # `mu` from (phi, c) on the classic Solver wrapper.
    gp_model = alouette.Model(MODEL)
    mu_solver = alouette.Solver(grid, gp_model, dt=DT, fft="r2c")
    global_shape = (grid.nz, grid.ny, grid.nx)
    mu_solver.set_field(0, np.full(global_shape, 0.5))
    mu_solver.set_field(1, np.full(global_shape, C0))
    mu = gp_model.derived_field("mu", mu_solver)
    if rank == 0:
        print(
            f"  derived mu (at phi=0.5, c={C0}): "
            f"slab {mu.shape}, mean {float(np.mean(mu)):.6g}"
        )
        print(
            f"  wrote {OUT_DIR}/tour.pvd and {OUT_DIR}/diagnostics.csv"
        )
        print(f"  open in ParaView:  paraview {OUT_DIR}/tour.pvd")


def run(steps):
    """Run the guided tour inside ``alouette.session()``.

    \\param steps Number of time steps to take.
    \\return Process exit code.
    """
    rc = 0
    error = None
    with alouette.session():
        try:
            _run_body(steps)
        except Exception as exc:
            error = str(exc)
            rc = 1
    if error is not None:
        print(f"python_bindings: {error}", file=sys.stderr)
    return rc


def main(argv):
    """Parse optional step count from argv[1] and execute Example 11.

    \\param argv sys.argv[1:]; argv[0] is an optional step count.
    \\return Process exit code.
    """
    steps = int(argv[0]) if argv else STEPS_DEFAULT
    return run(steps)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
