#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file coupled_thermal.py
# \brief Example 04 in Python: coupled thermal / phase-field on the composable
#       FieldState + SpectralEvolutionProblem API.
# \author Tommaso Barani

import math
import sys

import numpy as np

import alouette

# ---- the problem, pinned to coupled_thermal.cxx ----------------------------
N = 64                  # cells per axis
L = 8.0                 # domain [0, 8)^2
DT = 1e-3               # time step (thermal diffusion needs a small one)
SNAP_EVERY = 200        # steps between frames
T_MELTING = 1.0         # melting temperature T_m
SEED_RADIUS = 0.3 * L   # radius of the solid seed
DEFAULT_STEPS = 2000
DEFAULT_UNDERCOOLING = 0.5

# ThermalPhaseFieldParams, exactly the C++ example's values.
ALPHA_ALPHA = 3.0       # solid (phi = 1): the high-conductivity phase
ALPHA_BETA = 1.0        # liquid (phi = 0)
LATENT = 0.4            # S_L = L / c_p
CP = 1.0                # specific heat
W = 1.0                 # barrier height in W g(phi)
KAPPA = 1.0             # gradient coefficient
L_PHI = 1.0             # well below the (resolved) mobility ceiling
STABILIZATION = 0.1     # S for the nonlinear (phi) term

OUT_DIR = "out_coupled_thermal"
LABEL = "coupled_thermal"

EVOLVED_FIELDS = ["phi", "H"]
VTI_FIELDS = ["phi", "H", "T", "alpha"]


def interpolation_h(phi):
    """Moelans' two-phase interpolation `h(phi) = phi^2 (3 - 2 phi)`.

    \\param phi Order-parameter array.
    \\return Interpolated alpha-phase fraction array.
    """
    return phi * phi * (3.0 - 2.0 * phi)


def _refresh_derived(state):
    """Compute and store derived `T` and `alpha` fields in `state`.

    Transcribed from `ThermalPhaseField` because Python's
    `Model.derived_field()` currently accepts only the legacy `Solver`.

    \\param state FieldState holding `phi`, `H`, `T`, and `alpha`.
    """
    phi = state.field_snapshot("phi")
    enthalpy = state.field_snapshot("H")
    h = interpolation_h(phi)
    state.set_field_local("T", (enthalpy + LATENT * h) / CP)
    state.set_field_local("alpha", h * ALPHA_ALPHA + (1.0 - h) * ALPHA_BETA)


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


def _global_min_max(state, name):
    """Compute global minimum and maximum of a field across all MPI ranks.

    \\param state Active FieldState holding the field.
    \\param name  Field name to reduce.
    \\return Tuple `(global_min, global_max)` identical on every rank.
    """
    slab = state.field_snapshot(name)
    local_min = float(np.min(slab)) if slab.size > 0 else float("inf")
    local_max = float(np.max(slab)) if slab.size > 0 else float("-inf")
    if alouette.size() == 1:
        return local_min, local_max
    from mpi4py import MPI  # noqa: PLC0415
    comm = MPI.COMM_WORLD
    return (comm.allreduce(local_min, op=MPI.MIN),
            comm.allreduce(local_max, op=MPI.MAX))


def _run_body(steps, undercooling):
    """Drive the composable workflow inside an active alouette session.

    All live handles remain local to this helper frame so they are destroyed
    before ``alouette.session()`` exits and calls ``finalize()``.

    \\param steps        Number of time steps to take.
    \\param undercooling Liquid undercooling `T_m - T0`.
    """
    rank = alouette.rank()
    t0 = T_MELTING - undercooling

    # ---- 1. model ----------------------------------------------------------
    model = alouette.ThermalPhaseField(
        alpha_alpha=ALPHA_ALPHA, alpha_beta=ALPHA_BETA, latent=LATENT,
        melting=T_MELTING, cp=CP, W=W, kappa=KAPPA, L_phi=L_PHI,
        stabilization=STABILIZATION)

    # ---- 2. grid and decomposition-matched FieldState ----------------------
    grid = alouette.Grid(nx=N, ny=N, lx=L, ly=L)
    state = alouette.FieldState.periodic(grid, fft="r2c", device="host")
    state.add_field("phi", with_history=True)
    state.add_field("H", with_history=True)
    state.add_field("T", with_history=False)
    state.add_field("alpha", with_history=False)

    # ---- 3. initial state --------------------------------------------------
    width = math.sqrt(2.0 * KAPPA / W)
    phi_ic = alouette.TanhCircleCoefficient(
        0.5 * L, 0.5 * L, SEED_RADIUS, width, 1.0, 0.0
    )
    state.initialize_field("phi", phi_ic)
    phi0 = state.field_snapshot("phi")
    state.set_field_local("H", CP * t0 - LATENT * interpolation_h(phi0))
    state.copy_current_to_previous("H")
    _refresh_derived(state)

    # ---- 4. SpectralEvolutionProblem ---------------------------------------
    problem = alouette.SpectralEvolutionProblem("coupled_thermal", grid)
    problem.set_model(model, EVOLVED_FIELDS)
    if problem.writes() != EVOLVED_FIELDS:
        raise RuntimeError(
            "coupled_thermal: SpectralEvolutionProblem.writes() mismatch"
        )
    integrator_params = alouette.Parameters()
    integrator_params.set_str("fft", "r2c")
    problem.set_time_integrator("StabilizedSemiImplicit", integrator_params)

    # ---- 5. post-processing ------------------------------------------------
    vti_pp = alouette.VtiPostProcessing(OUT_DIR, LABEL, VTI_FIELDS, every=1)

    problem.initialize(state)

    h0_mean = _global_mean(state, "H", grid)
    if rank == 0:
        print(f"coupled_thermal (Python mirror): {N}x{N}, L={L:g}, "
              f"dt={DT:g}, steps={steps}")
        print(f"  solid seed r={SEED_RADIUS:.3f} in liquid T={t0:.2f} "
              f"(T_m={T_MELTING:g}, S_L={LATENT:g})")
        print(f"  mean H(0) = {h0_mean:.12g}")

    # ---- 6. explicit user-owned time loop ----------------------------------
    t = 0.0
    for n in range(1, steps + 1):
        report = problem.solve(state, t, DT)
        state.update()
        t += DT
        if n % SNAP_EVERY == 0:
            _refresh_derived(state)
            tmin, tmax = _global_min_max(state, "T")
            h_mean = _global_mean(state, "H", grid)
            phi_mean = _global_mean(state, "phi", grid)
            vti_pp.execute(state, t, DT, report.metrics)  # collective
            if rank == 0:
                print(f"  t={t:6.3f}  mean phi={phi_mean:.4f}  "
                      f"T in [{tmin:.4f}, {tmax:.4f}]  "
                      f"mean H={h_mean:.12g}")

    # ---- 7. final report ---------------------------------------------------
    h1_mean = _global_mean(state, "H", grid)
    if rank == 0:
        drift = h1_mean - h0_mean
        print(f"  mean H drift = {drift:.3g}  (conserved to roundoff; this "
              f"is the\n                   check for this model -- NOT "
              f"lyapunov())")
        print(f"  wrote {OUT_DIR}/{LABEL}.pvd  (each frame carries phi, H, T "
              f"AND alpha)")
        print(f"  open in ParaView:  paraview {OUT_DIR}/{LABEL}.pvd")


def run(steps, undercooling):
    """Run Example 04 inside a managed alouette runtime session.

    \\param steps        Number of time steps to take.
    \\param undercooling Liquid undercooling `T_m - T0`.
    """
    with alouette.session():
        _run_body(steps, undercooling)


def main(argv):
    """Parse optional CLI arguments and execute Example 04.

    \\param argv Process argument list (`argv[1]` = steps,
                `argv[2]` = undercooling).
    \\return Process exit code (0 on success, 1 on error).
    """
    steps = int(argv[1]) if len(argv) > 1 else DEFAULT_STEPS
    undercooling = float(argv[2]) if len(argv) > 2 else DEFAULT_UNDERCOOLING

    try:
        run(steps, undercooling)
        return 0
    except Exception as exc:  # noqa: BLE001 -- mirror the C++ catch-all
        sys.stderr.write(f"coupled_thermal: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
