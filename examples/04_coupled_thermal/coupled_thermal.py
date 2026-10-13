#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file coupled_thermal.py
\brief Example 04 (Python mirror): coupled thermal / phase-field --
       enthalpy + order parameter, phase-dependent conductivity, derived
       T and alpha, through the Python binding.
\author Tommaso Barani

The same workflow as `coupled_thermal.cxx`: `alouette.ThermalPhaseField` (the
library's ONE hand-written model -- not in the JSON registry, so the binding
exposes its constructor directly), a 64^2 grid on [0, 8)^2, a solid seed in an
undercooled liquid, and 2000 steps of dt = 1e-3. The seed grows only above the
Gibbs-Thomson critical radius; the measured transition for this seed sits
between dT = 0.15 (MELTS) and dT = 0.20 (grows), and the optional undercooling
argument is here so you can watch both regimes.

Three things the binding shapes, each stated where it happens:

  * the evolved fields are (phi, H). The temperature is NOT a field: it is
    recovered pointwise, and `model.derived_field("T", solver)` (resp.
    "alpha") is how to read it. Both go into the frames as derived arrays.
  * `H` is seeded from the model's own enthalpy formula, transcribed here as
    H = c_p T - S_L h(phi). The binding does not expose `enthalpy()`, and
    writing H = c_p T would silently drop the latent part of the initial
    state -- the C++ example's own warning. NOTE the transcription risk: it
    MIRRORS the kernel, it does not test it (AGENTS.md); the gated comparison
    is tests/test_thermal_phase_field.cxx.
  * the printed `T` range is a GLOBAL reduction, and the binding exposes no
    reduction over an arbitrary array -- only `gather()`, which returns the
    global field on rank 0. The range is therefore computed on rank 0 from
    the two gathered fields, with the model's own recovery formula.

`lyapunov()` is NOT this system's Lyapunov functional (the temperature
equation is a diffusion, not a gradient flow of the free energy): the gate is
the enthalpy, whose equation is a divergence, so the mean H is conserved to
roundoff. The C++ example prints the same drift.

Rank-safe by construction: every collective (step, gather, write, lyapunov)
is called by every rank; only the `printf`s are rank-0 guarded. Run under
`mpirun` with OMP_NUM_THREADS=1 (Kokkos would otherwise start one thread per
core in EVERY rank).

Usage, from the repository root, spack-env Python with the env activated:
    python examples/04_coupled_thermal/coupled_thermal.py [steps] [undercooling]
    # defaults: 2000 steps of dt = 1e-3, dT = 0.5
    mpirun -x OMP_NUM_THREADS=1 -np 2 python \
        examples/04_coupled_thermal/coupled_thermal.py 2000 0.5
"""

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


def interpolation_h(phi):
    """h(phi) = phi^2 (3 - 2 phi): Moelans' two-phase interpolation.

    Transcribed from ThermalPhaseField::interpolation. Both consumers below
    (the seed's H and the printed temperature recovery) need it.
    """
    return phi * phi * (3.0 - 2.0 * phi)


def seed_fields(t0):
    """The solid seed: phi a tanh profile, H from the model's enthalpy.

    Coordinates run over the GLOBAL index (i * dx - L/2). The same
    (1, N, N) array is built on every rank and `set_field` scatters the
    right slab out of it, so the initial condition cannot depend on the
    decomposition -- the `support.h::fill_noise` trap, in numpy form.

    H = c_p t0 - S_L h(phi): the model's own enthalpy() (see the module
    docstring -- this is a transcription, not a call into the model).
    """
    dx = L / N
    x = np.arange(N) * dx - 0.5 * L
    yy, xx = np.meshgrid(x, x, indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)
    width = np.sqrt(2.0 * KAPPA / W)
    phi = 0.5 * (1.0 - np.tanh((r - SEED_RADIUS) / width))
    enthalpy = CP * t0 - LATENT * interpolation_h(phi)
    return phi[None, :, :], enthalpy[None, :, :]


def temperature_from(phi, H):
    """T = (H + S_L h(phi)) / c_p, pointwise -- the model's own recovery.

    Used on rank 0's GATHERED arrays for the printed T range. The frames use
    `model.derived_field("T", solver)` instead, which is the same formula
    applied on every rank to its own slab.
    """
    return (H + LATENT * interpolation_h(phi)) / CP


def run(steps, undercooling):
    """Drive the whole example. All objects die before `finalize()`.

    Everything that keeps the runtime alive (the model, the solver, the
    OutputSeries) is a local here, so the strict `alouette.finalize()` in
    main() sees nothing live when this function returns.
    """
    rank = alouette.rank()
    t0 = T_MELTING - undercooling

    # ---- 1. model ----------------------------------------------------------
    model = alouette.ThermalPhaseField(
        alpha_alpha=ALPHA_ALPHA, alpha_beta=ALPHA_BETA, latent=LATENT,
        melting=T_MELTING, cp=CP, W=W, kappa=KAPPA, L_phi=L_PHI,
        stabilization=STABILIZATION)

    # ---- 2. grid -----------------------------------------------------------
    grid = alouette.Grid(nx=N, ny=N, lx=L, ly=L)

    # ---- 3. solver ---------------------------------------------------------
    # StabilizedSemiImplicit is the default scheme.
    solver = alouette.Solver(grid, model, dt=DT)

    # ---- 4. initial state --------------------------------------------------
    phi0, H0 = seed_fields(t0)
    solver.set_field(0, phi0)
    solver.set_field(1, H0)

    # ---- 5. output ---------------------------------------------------------
    # T and alpha are DERIVED: the model recovers them pointwise from (phi, H)
    # inside every write(), so a frame can never carry a stale array.
    out = alouette.OutputSeries(OUT_DIR, LABEL, solver)
    out.add("phi", 0)
    out.add("H", 1)
    out.add_derived("T", model)
    out.add_derived("alpha", model)

    # mean H(0). `gather` is COLLECTIVE (every rank calls it); rank 0 gets the
    # global array, everyone else gets None.
    h_g = solver.gather(1)
    if rank == 0:
        h0_mean = float(h_g.mean())
        print(f"coupled_thermal (Python mirror): {N}x{N}, L={L:g}, "
              f"dt={DT:g}, steps={steps}")
        print(f"  solid seed r={SEED_RADIUS:.3f} in liquid T={t0:.2f} "
              f"(T_m={T_MELTING:g}, S_L={LATENT:g})")
        print(f"  mean H(0) = {h0_mean:.12g}")

    # ---- 6. time loop ------------------------------------------------------
    for n in range(1, steps + 1):
        solver.step()
        if n % SNAP_EVERY == 0:
            # Global diagnostics: two collective gathers, then numpy on rank 0.
            phi_g = solver.gather(0)
            h_g = solver.gather(1)
            out.write(solver.time())  # COLLECTIVE, outside the rank guard
            if rank == 0:
                t_g = temperature_from(phi_g, h_g)
                print(f"  t={solver.time():6.3f}  "
                      f"mean phi={float(phi_g.mean()):.4f}  "
                      f"T in [{float(t_g.min()):.4f}, {float(t_g.max()):.4f}]  "
                      f"mean H={float(h_g.mean()):.12g}")

    # ---- 7. final report ---------------------------------------------------
    h_g = solver.gather(1)
    if rank == 0:
        drift = float(h_g.mean()) - h0_mean
        print(f"  mean H drift = {drift:.3g}  (conserved to roundoff; this "
              f"is the\n                   gate for this model -- NOT "
              f"lyapunov())")
        print(f"  wrote {out.frame_count()} frames + {out.collector_path()}"
              f"  (each frame\n           carries phi, H, T AND alpha)")
        print(f"  open in ParaView:  paraview {out.collector_path()}")


def main(argv):
    """Parse argv, run, and finalize exactly once."""
    steps = int(argv[1]) if len(argv) > 1 else DEFAULT_STEPS
    undercooling = float(argv[2]) if len(argv) > 2 else DEFAULT_UNDERCOOLING

    alouette.init()
    rc = 0
    error = None
    try:
        run(steps, undercooling)
    except Exception as exc:  # noqa: BLE001 -- mirror the C++ catch-all
        error = str(exc)
        rc = 1
    # Outside the handler on purpose: the exception (and the traceback that
    # would keep run()'s frame, and any solver it still held, alive) is
    # released when `exc` goes out of scope, so the strict finalize() below
    # sees no live Solver/OutputSeries.
    if error is not None:
        sys.stderr.write(f"coupled_thermal: {error}\n")
    alouette.finalize()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
