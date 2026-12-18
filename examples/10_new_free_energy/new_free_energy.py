#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file new_free_energy.py
# \brief Example 10 through the Python binding: the CONSUMER side of a new
#       free-energy declaration -- the registry sees it, and the model runs.
# \author Tommaso Barani

import json
import sys

import numpy as np

import alouette

DECLARATION = "examples/10_new_free_energy/regular_solution_ch.json"
FALLBACK_MODEL = "spinodal_ch"   # a model THIS frozen build does have
STEPS_DEFAULT = 500
DT = 0.05                        # The workflow's --dt 0.05.
AMPLITUDE = 0.05                 # The phi noise amplitude.
SEED = 12345


def run_consumer(model_name, steps, center):
    """The seven-step consumer run for one registered model.

    This is the SAME code path for the declaration (when the build has
    adopted it) and for the fallback: one `alouette.Model(name)`, one
    grid, one series. Nothing here knows which of the two it is running.

    :param model_name: A name from alouette.model_names().
    :param steps: Number of time steps to take.
    :param center: Mean of the phi noise IC (the free energy's domain
        decides what is sensible: 0.5 for the regular solution, 0.0 for
        the double well).
    :return: The final Lyapunov value.
    """
    rank = alouette.rank()
    model = alouette.Model(model_name)
    grid = alouette.Grid(nx=64, ny=64, lx=2.0 * np.pi, ly=2.0 * np.pi)
    solver = alouette.Solver(grid, model, dt=DT)

    rng = np.random.default_rng(SEED)
    shape = (grid.nz, grid.ny, grid.nx)
    solver.set_field(0, center + AMPLITUDE * rng.uniform(-1.0, 1.0, shape))

    out = alouette.OutputSeries(f"out_{model_name}", model_name, solver)
    out.add("u0", 0)

    snap_every = steps // 20 if steps > 20 else 1
    F0 = solver.lyapunov()   # collective
    if rank == 0:
        print(f"  model         = {model_name}")
        print(f"  grid          = 64x64 on 2*pi x 2*pi, dt={DT:g}, "
              f"steps={steps}")
        print(f"  F(0)          = {F0:.10g}")

    for n in range(steps):
        solver.step()
        if (n + 1) % snap_every == 0:
            out.write(solver.time())   # collective

    F1 = solver.lyapunov()
    if rank == 0:
        print(f"  F({steps}) = {F1:.10g}")
        print(f"  wrote {out.frame_count()} frames + {out.collector_path()}")
    return F1


def run(steps):
    """Read the declaration, check the registry, run the consumer path.

    :param steps: Number of time steps to take.
    :return: The process exit code.
    """
    rank = alouette.rank()

    with open(DECLARATION) as fh:
        spec = json.load(fh)

    name = spec.get("name", "")
    n_nonconserved = len(spec.get("nonconserved", []))
    n_conserved = len(spec.get("conserved", []))
    params = spec.get("parameters", {})

    if rank == 0:
        print(f"new_free_energy: reading {DECLARATION}")
        print(f"  declared name = {name}")
        print(f"  layout        = {n_nonconserved} nonconserved + "
              f"{n_conserved} conserved field(s)")
        print("  parameters    = "
              + ", ".join(f"{k}={v}" for k, v in params.items()))

    names = alouette.model_names()
    if rank == 0:
        print(f"  this build's registry has {len(names)} model(s); "
              f"'{name}' is {'PRESENT' if name in names else 'NOT PRESENT'}")

    if name in names:
        # The declaration HAS been adopted (copied into free_energies/ and
        # rebuilt): it is selectable BY NAME because it exists.
        if rank == 0:
            print(f"  {name} is selectable by name -- running it")
        run_consumer(name, steps, 0.5)
    else:
        # Producer-side steps remain; print them, then demonstrate the
        # consumer path with a model this build does have.
        if rank == 0:
            print("  adopting it is a build-time step (Python cannot define")
            print("  a model; that is M8b, out of scope):")
            print(f"      cp {DECLARATION} free_energies/")
            print(f"      cmake -S . -B build -DCMAKE_BUILD_TYPE=Release "
                  f"&& cmake --build build -j8")
            print(f"  falling back to '{FALLBACK_MODEL}' to exercise the "
                  f"consumer path:")
        run_consumer(FALLBACK_MODEL, steps, 0.0)
    return 0


def main(argv):
    """Entry point: init, run, finalize.

    :param argv: sys.argv[1:]; argv[0] is an optional step count.
    :return: The process exit code.
    """
    alouette.init()
    rc = 0
    try:
        steps = int(argv[0]) if argv else STEPS_DEFAULT
        rc = run(steps)
    except Exception as exc:
        print(f"new_free_energy: {exc}", file=sys.stderr)
        rc = 1
    alouette.finalize()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
