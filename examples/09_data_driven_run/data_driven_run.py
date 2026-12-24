#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file data_driven_run.py
# \brief Example 09 through the Python composable API: a run configured by the
#       JSON declaration alone using FieldState.periodic,
#       SpectralEvolutionProblem, VtiPostProcessing, and alouette.session().
# \author Tommaso Barani

import json
import os
import sys

import numpy as np

import alouette

DT = 0.05                                  # The C++ default (argv[3]).
STEPS_DEFAULT = 500
DEFAULT_SPEC = "free_energies/kks_two_phase.json"
SEED = 12345                               # The C++ example's seed.
GENERIC_MEAN = 0.0                         # Generic fallback settings,
GENERIC_AMPLITUDE = 0.1                    # mirroring the C++ example.
TARGET_SNAPSHOTS = 20


def load_spec(path):
    """Read the declaration's JSON.

    \\param path Path to a free-energy declaration.
    \\return The parsed spec dict.
    """
    with open(path) as fh:
        return json.load(fh)


def spec_field_names(spec, n_model):
    """Extract ordered field names from a model declaration.

    \\param spec Parsed JSON declaration.
    \\param n_model Field count reported by the model.
    \\return Ordered list of field names (nonconserved then conserved).
    \\raises ValueError If the declaration count does not match the model.
    """
    names = list(spec.get("nonconserved", [])) + list(spec.get("conserved", []))
    if len(names) != n_model:
        raise ValueError(
            "initial_condition: the declaration lists "
            f"{len(names)} field names but the model has {n_model} fields"
        )
    return names


def init_from_spec(state, names, spec, seed):
    """Seed FieldState entries from the declaration's `initial_condition` block.

    Schema, per field name::

        "initial_condition": {
          "phi": {"kind": "noise",   "mean": 0.5, "amplitude": 0.05},
          "c":   {"kind": "uniform", "value": 0.75}
        }

    \\param state FieldState to register and initialize.
    \\param names Ordered field names matching the model layout.
    \\param spec Parsed JSON declaration.
    \\param seed Deterministic hash seed for the `noise` kind.
    \\raises ValueError On an unknown initial-condition kind.
    """
    ic = spec.get("initial_condition", {})
    for fname in names:
        state.add_field(fname, with_history=True)
        entry = ic.get(fname, {})
        kind = entry.get("kind", "noise")
        if kind == "uniform":
            coeff = alouette.ConstantCoefficient(float(entry.get("value", 0.0)))
        elif kind == "noise":
            mean = float(entry.get("mean", GENERIC_MEAN))
            amplitude = float(entry.get("amplitude", GENERIC_AMPLITUDE))
            coeff = alouette.NoiseCoefficient(mean, amplitude, seed)
        else:
            raise ValueError(
                f"initial_condition for '{fname}': unknown kind '{kind}' "
                "(expected 'noise' or 'uniform')"
            )
        state.initialize_field(fname, coeff, 0.0)


def _run_body(steps, spec_path):
    """Execute the composable data-driven loop inside an active session.

    All live handles stay in this helper frame so they are released before
    ``alouette.session()`` exits and calls ``finalize()``.

    \\param steps Number of time steps to take.
    \\param spec_path Path to the free-energy declaration to run.
    \\return 0 on success, 2 on a usage-style refusal.
    """
    rank = alouette.rank()

    if not os.path.exists(spec_path):
        print(f"cannot open model JSON {spec_path}", file=sys.stderr)
        return 2
    spec = load_spec(spec_path)

    # ---- 1. model: resolved by NAME through the physics registry -----------
    name = spec.get("name", "")
    try:
        model = alouette.Model(name)
    except ValueError as exc:
        print(f"data_driven_run: {exc}", file=sys.stderr)
        return 2

    # ---- 2. parameters and grid from the spec ------------------------------
    g = spec.get("grid", {})
    nx = int(g.get("Nx", 64))
    ny = int(g.get("Ny", 64))
    lx = float(g.get("Lx", 2.0 * np.pi))
    ly = float(g.get("Ly", 2.0 * np.pi))
    grid = alouette.Grid(nx=nx, ny=ny, lx=lx, ly=ly)

    params = alouette.Parameters()
    params.set_str("fft", "r2c")
    params.set_double("dt", DT)

    # ---- 3. FieldState matched to heFFTe's r2c pencil layout ---------------
    state = alouette.FieldState.periodic(grid, fft="r2c", device="host")
    field_names = spec_field_names(spec, model.n_fields())
    init_from_spec(state, field_names, spec, SEED)

    # ---- 4. evolution problem ----------------------------------------------
    problem = alouette.SpectralEvolutionProblem(name, grid)
    problem.set_model(name, field_names)
    problem.set_time_integrator("StabilizedSemiImplicit", params)
    problem.initialize(state)

    # ---- 5. post-processing (VTI/PVTI snapshots of FieldState fields) ------
    out_dir = f"out_{name}"
    vti = alouette.VtiPostProcessing(out_dir, name, field_names, every=1)

    snap_every = steps // TARGET_SNAPSHOTS if steps > TARGET_SNAPSHOTS else 1
    f0 = problem.lyapunov()  # collective
    if rank == 0:
        print(
            f"data_driven_run: model={name} grid={nx}x{ny} dt={DT:g} "
            f"steps={steps}"
        )
        print(f"  F(0) = {f0:.10g}")

    # ---- 6. explicit time loop ---------------------------------------------
    t = 0.0
    frames = 0
    for n in range(steps):
        report = problem.solve(state, t, DT)
        t += DT
        if (n + 1) % snap_every == 0:
            vti.execute(state, t, DT, report.metrics)  # collective
            frames += 1

    # ---- 7. final report ---------------------------------------------------
    f1 = problem.lyapunov()  # collective
    pvd = f"{out_dir}/{name}.pvd"
    if rank == 0:
        print(f"  F({steps}) = {f1:.10g}")
        print(f"  wrote {frames} frames + {pvd}")
        print(f"  open in ParaView:  paraview {pvd}")
    return 0


def run(steps, spec_path):
    """Run the declaration-driven example inside ``alouette.session()``.

    \\param steps Number of time steps to take.
    \\param spec_path Path to the free-energy declaration to run.
    \\return Process exit code.
    """
    rc = 0
    error = None
    with alouette.session():
        try:
            rc = _run_body(steps, spec_path)
        except Exception as exc:
            error = str(exc)
            rc = 1
    if error is not None:
        print(f"data_driven_run: {error}", file=sys.stderr)
    return rc


def main(argv):
    """Parse optional CLI arguments and execute Example 09.

    \\param argv sys.argv[1:]; argv[0] = optional step count, argv[1] =
        optional model JSON path.
    \\return Process exit code.
    """
    steps = int(argv[0]) if argv else STEPS_DEFAULT
    spec_path = argv[1] if len(argv) > 1 else DEFAULT_SPEC
    return run(steps, spec_path)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
