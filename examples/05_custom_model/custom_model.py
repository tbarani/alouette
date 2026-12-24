#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file custom_model.py
# \brief Example 05 (Python mirror): JSON-declared model running on the
#       composable FieldState + SpectralEvolutionProblem + VtiPostProcessing API.
# \author Tommaso Barani

import json
import sys
from pathlib import Path

import numpy as np

import alouette

# ---- the problem, pinned to custom_model.cxx -------------------------------
N = 128                   # cells per axis
L = 32.0                  # domain [0, 32)^2
DT = 0.05                 # time step
SNAP_EVERY = 50           # steps between frames
SEED = 5                  # IC seed (the C++ example's kSeed)
MEAN = 0.5                # IC mean, well inside the spinodal
AMPLITUDE = 0.05          # IC noise amplitude, well inside (0, 1)
DEFAULT_STEPS = 1000

OUT_DIR = "out_custom_model"
LABEL = "custom_model"

# The declaration this mirror runs. Read from the tree so the parameters and
# the name come from the DECLARATION, not from a copy of it in the script.
DECLARATION = (Path(__file__).resolve().parents[2] / "free_energies" /
               "spinodal_ch.json")


def analytic_reference(kappa, M):
    """The spinodal and fastest-mode reference, derived from the PARAMETERS.

    `spinodal_ch` declares f = (phi^2 - 1)^2 / 4, so f'' = 3 phi^2 - 1 (at
    phi = 1/2: -0.25) and the linearised CH growth rate is

        sigma(k) = -M k^2 (f'' + kappa k^2),

    fastest at k*^2 = -f'' / (2 kappa).

    \\param kappa Gradient energy coefficient.
    \\param M Mobility coefficient.
    \\return (f'', lambda*, sigma*) with lambda* = 2 pi / k*.
    """
    fpp = 3.0 * (0.5 ** 2) - 1.0
    k_star = np.sqrt(-fpp / (2.0 * kappa))
    return fpp, 2.0 * np.pi / k_star, M * fpp * fpp / (4.0 * kappa)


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


def _global_min_max(snap):
    """Compute the global min and max over all grid cells from a local slab.

    \\param snap Local (Nz, Ny, Nx) slab snapshot.
    \\return Tuple (global_min, global_max).
    """
    lmin = float(np.min(snap)) if snap.size > 0 else float("inf")
    lmax = float(np.max(snap)) if snap.size > 0 else float("-inf")
    return _allreduce_scalar(lmin, "min"), _allreduce_scalar(lmax, "max")


def _run_body(steps):
    """Drive the composable workflow so all handles die before finalize().

    \\param steps Number of time steps to execute.
    """
    rank = alouette.rank()

    # The declaration is the source of truth: name and parameters come from
    # the JSON, so a changed file changes the run (the data-driven pattern).
    spec = json.loads(DECLARATION.read_text(encoding="utf-8"))
    name = spec["name"]
    params = spec["parameters"]
    kappa = float(params["kappa"])
    M = float(params["M"])
    S = float(params["S"])

    # ---- 1. model ----------------------------------------------------------
    if rank == 0:
        print(f"custom_model (Python mirror): registry has "
              f"{len(alouette.model_names())} declared models")
        # The C++ example's model is hand-written and therefore NOT in the
        # registry; its name is refused with the list of names that exist.
        try:
            alouette.Model("regular_solution_ch")
        except ValueError as exc:
            print("  hand-written models are C++-only; the registry refuses")
            print(f"  the example's name: {exc}")
    model = alouette.Model(name)

    # ---- 2. grid and decomposition-matched FieldState ----------------------
    grid = alouette.Grid(nx=N, ny=N, lx=L, ly=L)
    state = alouette.FieldState.periodic(grid, fft="r2c", device="host")
    state.add_field("phi", with_history=True)

    # ---- 3. initial state via global-index NoiseCoefficient ----------------
    ic = alouette.NoiseCoefficient(MEAN, AMPLITUDE, SEED)
    state.initialize_field("phi", ic, 0.0)
    mean0 = _global_mean(state.field_snapshot("phi"), grid)

    # ---- 4. composable evolution problem -----------------------------------
    problem = alouette.SpectralEvolutionProblem("custom_model", grid)
    problem.set_model(model, ["phi"])
    int_params = alouette.Parameters()
    int_params.set_str("fft", "r2c")
    int_params.set_double("dt", DT)
    problem.set_time_integrator("StabilizedSemiImplicit", int_params)
    problem.initialize(state)

    # ---- 5. post-processing ------------------------------------------------
    # Generated Cahn-Hilliard models expose no derived 'mu' field (only
    # grand-potential models do -- see example 03), so the frames carry 'phi'.
    vti_pp = alouette.VtiPostProcessing(OUT_DIR, LABEL, ["phi"], every=1)

    # The analytic reference values, derived from the declaration's parameters.
    fpp, lam_star, sigma_star = analytic_reference(kappa, M)
    F0 = problem.lyapunov()  # COLLECTIVE: every rank must call it.
    if rank == 0:
        print(f"custom_model: {N}x{N}, L={L:g}, dt={DT:g}, steps={steps}")
        print(f"  model '{model.name()}': n_fields={model.n_fields()} "
              f"({model.n_nonconserved()} non-conserved + "
              f"{model.n_conserved()} conserved)")
        print("  derived 'mu': NOT provided by a generated CH model (the")
        print("    C++ example's is hand-written); the frames carry phi. "
              "Grand-potential")
        print("    models do emit 'mu' -- see example 03.")
        print(f"  kappa={kappa:g}  M={M:g}  S={S:g}   "
              f"(from {DECLARATION.name})")
        if fpp < 0.0 and kappa > 0.0:
            print(f"  analytic: f''(1/2) = 3(1/2)^2 - 1 = {fpp:g} < 0  -> "
                  f"spinodal")
            print(f"  analytic: fastest mode lambda* = {lam_star:.3f}, growth "
                  f"rate sigma* = {sigma_star:.3f}")
        else:
            print(f"  analytic: f''(1/2) = {fpp:g} is NOT negative -> outside "
                  f"the spinodal,\n  nothing grows")
        print(f"  F(0) = {F0:.10g}")

    # ---- 6. time loop ------------------------------------------------------
    t = 0.0
    frame_count = 0
    for n in range(1, steps + 1):
        report = problem.solve(state, t, DT)
        t += DT
        if n % SNAP_EVERY == 0:
            F_now = report.metrics.get_double("lyapunov")
            pmin, pmax = _global_min_max(state.field_snapshot("phi"))
            vti_pp.execute(state, t, DT, report.metrics)  # COLLECTIVE
            frame_count += 1
            if rank == 0:
                dev = max(abs(pmax - MEAN), abs(MEAN - pmin))
                print(f"  t={t:7.3f}  F={F_now:.10g}  max|phi-1/2|={dev:.4f}")

    # ---- 7. final report ---------------------------------------------------
    F1 = problem.lyapunov()  # COLLECTIVE
    mean1 = _global_mean(state.field_snapshot("phi"), grid)
    pvd = f"{OUT_DIR}/{LABEL}.pvd"
    if rank == 0:
        print(f"  F({steps}) = {F1:.10g}")
        print(f"  mean phi = {mean1:.12g}  (drift {mean1 - mean0:.3g} vs "
              f"t=0; conserved)")
        print(f"  wrote {frame_count} frames + {pvd}")
        print(f"  open in ParaView:  paraview {pvd}")


def run(steps):
    """Run Example 05 inside a managed alouette session.

    \\param steps Number of time steps to execute.
    """
    with alouette.session():
        _run_body(steps)


def main(argv):
    """Parse argv and run Example 05.

    \\param argv Full argument vector (argv[1] = optional step count).
    \\return Process exit code (0 on success, 1 on failure).
    """
    steps = int(argv[1]) if len(argv) > 1 else DEFAULT_STEPS
    try:
        run(steps)
    except Exception as exc:  # noqa: BLE001 -- mirror the C++ catch-all
        sys.stderr.write(f"custom_model: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
