#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file custom_model.py
\brief Example 05 (Python mirror): the closest Python route to "writing your
       own model" -- a JSON declaration, code-generated, run by name.
\author Tommaso Barani

WHAT THE C++ EXAMPLE DOES, AND WHAT PYTHON CANNOT. `custom_model.cxx`
hand-writes a `Model` (Cahn-Hilliard with the regular-solution free energy)
and walks through the whole interface contract. That mechanism does not exist
in Python, and it is deliberately out of scope for M8 (no trampolines: a
Python-defined model would be a kernel nobody compares a reference against --
exactly the failure mode AGENTS.md documents twice). The SUPPORTED route to
"your own model" is the same in both front-ends: declare the free energy in
`free_energies/*.json`, let the build-time codegen turn it into a class, and
construct it by name from the registry -- `alouette.model_names()` and
`alouette.Model(name)`.

This mirror therefore runs the declared one-field Cahn-Hilliard model closest
to the example's physics, `spinodal_ch` (registered, one conserved field), and
keeps the same SHAPE of diagnostics: an analytic reference derived from the
declaration's parameters, `F(t)` from `lyapunov()`, the conserved mean and its
drift, `max|phi - 1/2|`, and frames. ONE diagnostic has no counterpart and the
script prints that rather than faking it: the C++ example's hand-written
`derived_field("mu")`. The generated Cahn-Hilliard models expose NO derived
fields (only the grand-potential ones emit `mu` -- example 03), because `mu`
is a property of a KKS formulation, not of a double well.

The script also exercises the refusal: `alouette.Model("regular_solution_ch")`
(the C++ example's hand-written name) raises `ValueError` listing the declared
names -- the registry is the menu, not the C++ source tree. The one
hand-written model Python CAN construct is `alouette.ThermalPhaseField`,
because the binding exposes that constructor directly (example 04).

What is NOT parity, stated plainly: the free energy here is the declared
double well, not the example's `T [phi ln phi + (1-phi) ln(1-phi)] +
Omega phi(1-phi)`, and the analytic block is for the declared model. The
hand-transcribed `f''` below is a transcription (risky by construction); a
production driver would take it from the generator's derivative tables. The
regular-solution declaration itself WOULD be expressible in the JSON schema
(the codegen runs sympy, which handles the logarithms); what is missing is the
file, which this example cannot add without changing the registry and the
pinned codegen baseline.

Rank-safe by construction: every collective (step, lyapunov, gather, write)
is called by every rank; only the `printf`s are rank-0 guarded.

Usage, from the repository root, spack-env Python with the env activated:
    python examples/05_custom_model/custom_model.py [steps]
    # defaults: 1000 steps of dt = 0.05 on 128^2 over [0, 32)^2
"""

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

    fastest at k*^2 = -f'' / (2 kappa). Derived from the parameters, not from
    the model -- a reference that shares an implementation with the thing it
    checks is not a reference (the C++ example's own rule). The hand
    transcription of f'' is the weak link; see the module docstring.

    \\return (f'', lambda*, sigma*) with lambda* = 2 pi / k*.
    """
    fpp = 3.0 * (0.5 ** 2) - 1.0
    k_star = np.sqrt(-fpp / (2.0 * kappa))
    return fpp, 2.0 * np.pi / k_star, M * fpp * fpp / (4.0 * kappa)


def run(steps):
    """Drive the whole example. All objects die before `finalize()`."""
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
        # Print the refusal rather than hiding it: this is the C++/Python
        # boundary, and asking is not an error.
        try:
            alouette.Model("regular_solution_ch")
        except ValueError as exc:
            print("  hand-written models are C++-only; the registry refuses")
            print(f"  the example's name: {exc}")
    model = alouette.Model(name)

    # ---- 2. grid -----------------------------------------------------------
    grid = alouette.Grid(nx=N, ny=N, lx=L, ly=L)

    # ---- 3. solver ---------------------------------------------------------
    solver = alouette.Solver(grid, model, dt=DT)

    # ---- 4. initial state --------------------------------------------------
    # phi = 1/2 + small noise. The seeded generator builds the WHOLE (1, N, N)
    # array once, identically on every rank; `set_field` scatters each rank's
    # slab. A generator walked over the local slab would make the run depend
    # on np (the `support.h::fill_noise` trap, in numpy form).
    rng = np.random.default_rng(SEED)
    phi0 = MEAN + AMPLITUDE * rng.uniform(-1.0, 1.0, (N, N))
    mean0 = float(phi0.mean())  # the array is global, so its mean is too
    solver.set_field(0, phi0[None, :, :])

    # ---- 5. output ---------------------------------------------------------
    out = alouette.OutputSeries(OUT_DIR, LABEL, solver)
    out.add("phi", 0)
    # In the C++ example `mu` comes from the MODEL. Ask this one whether it
    # has it: generated CAHN-HILLIARD models expose NO derived fields (only
    # grand-potential ones emit `mu`), so the frames carry `phi` alone and the
    # header says why. Asking is not an error -- `derived_field` raises
    # ValueError when the model does not answer to the name (the C++
    # "return false" contract, surfaced as an exception in Python).
    try:
        model.derived_field("mu", solver)
    except ValueError:
        has_mu = False
    else:
        has_mu = True
        out.add_derived("mu", model)

    # The analytic reference values, derived from the declaration's parameters.
    fpp, lam_star, sigma_star = analytic_reference(kappa, M)
    F0 = solver.lyapunov()  # COLLECTIVE: every rank must call it.
    if rank == 0:
        print(f"custom_model: {N}x{N}, L={L:g}, dt={DT:g}, steps={steps}")
        print(f"  model '{model.name()}': n_fields={model.n_fields()} "
              f"({model.n_nonconserved()} non-conserved + "
              f"{model.n_conserved()} conserved)")
        if has_mu:
            print("  derived 'mu': provided by the model, written to the "
                  "frames")
        else:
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
    for n in range(1, steps + 1):
        solver.step()
        if n % SNAP_EVERY == 0:
            F_now = solver.lyapunov()   # COLLECTIVE
            phi_g = solver.gather(0)    # COLLECTIVE; global array on rank 0
            out.write(solver.time())    # COLLECTIVE, outside the rank guard
            if rank == 0:
                dev = float(np.max(np.abs(phi_g - MEAN)))
                print(f"  t={solver.time():7.3f}  F={F_now:.10g}  "
                      f"max|phi-1/2|={dev:.4f}")

    # ---- 7. final report ---------------------------------------------------
    F1 = solver.lyapunov()
    phi_g = solver.gather(0)
    if rank == 0:
        mean1 = float(phi_g.mean())
        print(f"  F({steps}) = {F1:.10g}")
        print(f"  mean phi = {mean1:.12g}  (drift {mean1 - mean0:.3g} vs "
              f"t=0; conserved)")
        print(f"  wrote {out.frame_count()} frames + {out.collector_path()}")
        print(f"  open in ParaView:  paraview {out.collector_path()}")


def main(argv):
    """Parse argv, run, and finalize exactly once."""
    steps = int(argv[1]) if len(argv) > 1 else DEFAULT_STEPS

    alouette.init()
    rc = 0
    error = None
    try:
        run(steps)
    except Exception as exc:  # noqa: BLE001 -- mirror the C++ catch-all
        error = str(exc)
        rc = 1
    # Outside the handler on purpose: the exception (and the traceback that
    # would keep run()'s frame, and any solver it still held, alive) is
    # released when `exc` goes out of scope, so the strict finalize() below
    # sees no live Solver/OutputSeries.
    if error is not None:
        sys.stderr.write(f"custom_model: {error}\n")
    alouette.finalize()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
