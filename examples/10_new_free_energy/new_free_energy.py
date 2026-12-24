#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file new_free_energy.py
# \brief Example 10 through the Python composable API: the consumer side of a
#       free-energy declaration using FieldState.periodic,
#       SpectralEvolutionProblem, VtiPostProcessing, and alouette.session().
# \author Tommaso Barani

import json
import sys

import numpy as np

import alouette

DECLARATION = "examples/10_new_free_energy/regular_solution_ch.json"
FALLBACK_MODEL = "spinodal_ch"   # a model this build always ships
STEPS_DEFAULT = 500
DT = 0.05                        # The workflow's --dt 0.05.
AMPLITUDE = 0.05                 # The phi noise amplitude.
SEED = 12345
TARGET_SNAPSHOTS = 20


def _run_consumer(model_name, steps, center):
    """Run the composable consumer workflow for one registered model.

    This is the same code path whether the declaration has been adopted into
    ``free_energies/`` (Schema v1), loaded from a Schema v2 plugin, or falls
    back to ``spinodal_ch``.

    \\param model_name Name present in alouette.registered_physics_names().
    \\param steps Number of time steps to take.
    \\param center Mean of the deterministic phi noise IC (0.5 for the regular
        solution inside (0, 1); 0.0 for the double well).
    \\return Final Lyapunov functional value.
    """
    rank = alouette.rank()
    grid = alouette.Grid(nx=64, ny=64, lx=2.0 * np.pi, ly=2.0 * np.pi)

    params = alouette.Parameters()
    params.set_str("fft", "r2c")
    params.set_double("dt", DT)

    state = alouette.FieldState.periodic(grid, fft="r2c", device="host")
    state.add_field("phi", with_history=True)
    state.initialize_field(
        "phi", alouette.NoiseCoefficient(center, AMPLITUDE, SEED), 0.0
    )

    problem = alouette.SpectralEvolutionProblem(model_name, grid)
    problem.set_model(model_name, ["phi"])
    problem.set_time_integrator("StabilizedSemiImplicit", params)
    problem.initialize(state)

    out_dir = f"out_{model_name}"
    vti = alouette.VtiPostProcessing(out_dir, model_name, ["phi"], every=1)

    snap_every = steps // TARGET_SNAPSHOTS if steps > TARGET_SNAPSHOTS else 1
    f0 = problem.lyapunov()  # collective
    if rank == 0:
        print(f"  model         = {model_name}")
        print(
            f"  grid          = 64x64 on 2*pi x 2*pi, dt={DT:g}, steps={steps}"
        )
        print(f"  F(0)          = {f0:.10g}")

    t = 0.0
    frames = 0
    for n in range(steps):
        report = problem.solve(state, t, DT)
        t += DT
        if (n + 1) % snap_every == 0:
            vti.execute(state, t, DT, report.metrics)  # collective
            frames += 1

    f1 = problem.lyapunov()  # collective
    pvd = f"{out_dir}/{model_name}.pvd"
    if rank == 0:
        print(f"  F({steps}) = {f1:.10g}")
        print(f"  wrote {frames} frames + {pvd}")
    return f1


def _run_body(steps):
    """Read the declaration, inspect the registry, and run the consumer path.

    Keeping all live handles in this helper frame ensures they are released
    before ``alouette.session()`` exits and calls ``finalize()``.

    \\param steps Number of time steps to take.
    \\return Process exit code.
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
        print(
            f"  layout        = {n_nonconserved} nonconserved + "
            f"{n_conserved} conserved field(s)"
        )
        print(
            "  parameters    = "
            + ", ".join(f"{k}={v}" for k, v in params.items())
        )

    names = alouette.registered_physics_names()
    if rank == 0:
        status = "PRESENT" if name in names else "NOT PRESENT"
        print(
            f"  this build's registry has {len(names)} model(s); "
            f"'{name}' is {status}"
        )

    if name in names:
        if rank == 0:
            print(f"  {name} is selectable by name -- running it")
        _run_consumer(name, steps, 0.5)
    else:
        if rank == 0:
            print("  adopting a Schema v1 JSON in-tree is a build-time step:")
            print(f"      cp {DECLARATION} free_energies/")
            print(
                "      cmake -S . -B build -DCMAKE_BUILD_TYPE=Release "
                "&& cmake --build build -j8"
            )
            print("  For Schema v2 models without editing Alouette:")
            print("      - generate portable code with tools/codegen_physics.py")
            print("      - compile & cache opt-in via alouette.compile_physics()")
            print(
                "      - build out-of-tree plugins with "
                "alouette_codegen_physics() (see Example 16)"
            )
            print(
                f"  falling back to '{FALLBACK_MODEL}' to exercise the "
                "consumer path:"
            )
        _run_consumer(FALLBACK_MODEL, steps, 0.0)
    return 0


def run(steps):
    """Execute Example 10 inside ``alouette.session()``.

    \\param steps Number of time steps to take.
    \\return Process exit code.
    """
    rc = 0
    error = None
    with alouette.session():
        try:
            rc = _run_body(steps)
        except Exception as exc:
            error = str(exc)
            rc = 1
    if error is not None:
        print(f"new_free_energy: {error}", file=sys.stderr)
    return rc


def main(argv):
    """Parse optional step count from argv[1] and execute Example 10.

    \\param argv sys.argv[1:]; argv[0] is an optional step count.
    \\return Process exit code.
    """
    steps = int(argv[0]) if argv else STEPS_DEFAULT
    return run(steps)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
