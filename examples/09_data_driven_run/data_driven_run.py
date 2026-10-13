#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file data_driven_run.py
\brief Example 09 through the Python binding: a run configured by the JSON
       declaration alone -- the model by name, the grid from the spec's
       `grid` block, the initial condition from its `initial_condition`.
\author Tommaso Barani

This is the Python mirror of `data_driven_run.cxx`: the same three things
made data-driven (model, grid, initial condition), the same output layout
(`out_<name>`, arrays `u0..un` plus every derived name the model answers
to), and the same progress/final diagnostics.

WHAT DIFFERS FROM THE C++ ROUTE, HONESTLY
-----------------------------------------
  * ARGUMENT ORDER. The C++ binary is `data_driven_run <model.json>
    [steps] [dt]`. The mirrors keep one convention -- argv[1] is a
    step-count override -- so this script is
    `data_driven_run.py [steps] [model.json]`, and `dt` is fixed at the
    C++ default of 0.05.
  * THE MECHANISM. The C++ example is compiled against
    `free_energy_registry.h` and calls `make_model(name)`. Python has no
    compiled-in driver: it reads the SAME JSON with `json`, takes the
    `name` from it, constructs `alouette.Model(name)` (which resolves
    through the generated registry exactly the same way), and sets the
    fields and knobs directly instead of going through a C++ helper.
  * THE INITIAL CONDITION. The C++ helper fills this rank's slab with
    `support.h`'s index-hash noise. Python builds the whole GLOBAL
    (Nz, Ny, Nx) array once with numpy and scatters it with `set_field`
    -- the same array on every rank, so it is np-independent by
    construction. `noise` is uniform in [-amplitude, +amplitude] around
    `mean` (the C++ hash's range); the values are not bit-identical.
  * THE DERIVED PROBE. `Model::derived_field` returns bool in C++ and
    raises ValueError in Python, so the probe below is a try/except.
    A name the model does not provide is skipped, never registered as an
    empty array for the whole run.

RUN IT (from the repository root, with the spack-env Python)
-----------------------------------------------------------
    export PYTHONPATH=$PWD/build/python
    OMP_NUM_THREADS=1 python examples/09_data_driven_run/data_driven_run.py 500
    OMP_NUM_THREADS=1 python examples/09_data_driven_run/data_driven_run.py \
        500 free_energies/spinodal_ch.json
    paraview out_kks_two_phase/kks_two_phase.pvd

The first runs the KKS/Plapp declaration that CARRIES an
`initial_condition` block (phi = 0.5 + noise, c = 0.75 uniform); the
second runs a declaration with none, so the generic noise fallback
applies. argv[1] defaults to 500 steps (the C++ example's count).
"""
import json
import os
import sys

import numpy as np

import alouette

DT = 0.05                                  # The C++ default (argv[3]).
STEPS_DEFAULT = 500
DEFAULT_SPEC = "free_energies/kks_two_phase.json"
SEED = 12345                               # The C++ example's seed.
GENERIC_MEAN = 0.0                         # The generic fallback's settings,
GENERIC_AMPLITUDE = 0.1                    # mirroring the C++ example.


def load_spec(path):
    """Read the declaration's JSON.

    :param path: Path to a free-energy declaration.
    :return: The parsed spec.
    """
    with open(path) as fh:
        return json.load(fh)


def init_from_spec(solver, spec, shape, seed):
    """Seed the fields from the declaration's `initial_condition` block.

    Schema, per field name:

        "initial_condition": {
          "phi": {"kind": "noise",   "mean": 0.5, "amplitude": 0.05},
          "c":   {"kind": "uniform", "value": 0.75}
        }

    The field NAMES come from the declaration's nonconserved/conserved
    arrays, in that order -- the model's fixed field layout. A field with
    no entry falls back to noise around 0.

    :param solver: The solver whose fields to fill.
    :param spec: The parsed declaration.
    :param shape: The GLOBAL (Nz, Ny, Nx) array shape.
    :param seed: Seed for the `noise` kind.
    :raises ValueError: On an unknown kind, or when the declaration's
        field names do not match the model's field count.
    """
    ic = spec.get("initial_condition", {})
    names = list(spec.get("nonconserved", [])) + list(spec.get("conserved", []))
    if len(names) != solver.n_fields():
        raise ValueError(
            "initial_condition: the declaration lists "
            f"{len(names)} field names but the model has "
            f"{solver.n_fields()} fields")

    rng = np.random.default_rng(seed)
    for a, fname in enumerate(names):
        entry = ic.get(fname, {})
        kind = entry.get("kind", "noise")
        if kind not in ("noise", "uniform"):
            raise ValueError(
                f"initial_condition for '{fname}': unknown kind '{kind}' "
                "(expected 'noise' or 'uniform')")
        if kind == "uniform":
            # A constant field: mean = value, amplitude = 0 in C++ terms.
            u = np.full(shape, float(entry.get("value", 0.0)))
        else:
            mean = float(entry.get("mean", GENERIC_MEAN))
            amplitude = float(entry.get("amplitude", GENERIC_AMPLITUDE))
            u = mean + amplitude * rng.uniform(-1.0, 1.0, shape)
        solver.set_field(a, u)


def run(steps, spec_path):
    """The seven steps with 1, 2 and 4 made data-driven.

    :param steps: Number of time steps to take.
    :param spec_path: Path to the free-energy declaration to run.
    :return: 0 on success, 2 on a usage-style refusal (missing spec,
        unknown model name).
    """
    rank = alouette.rank()

    if not os.path.exists(spec_path):
        print(f"cannot open model JSON {spec_path}", file=sys.stderr)
        return 2
    spec = load_spec(spec_path)

    # ---- 1. model: resolved by NAME through the generated registry --------
    name = spec.get("name", "")
    try:
        model = alouette.Model(name)
    except ValueError as exc:
        # The binding's refusal names the available models, like the CLI's.
        print(f"data_driven_run: {exc}", file=sys.stderr)
        return 2

    # ---- 2. grid: from the spec's "grid" object, else the defaults --------
    g = spec.get("grid", {})
    nx = int(g.get("Nx", 64))
    ny = int(g.get("Ny", 64))
    lx = float(g.get("Lx", 2.0 * np.pi))
    ly = float(g.get("Ly", 2.0 * np.pi))
    grid = alouette.Grid(nx=nx, ny=ny, lx=lx, ly=ly)

    # ---- 3. solver ---------------------------------------------------------
    solver = alouette.Solver(grid, model, dt=DT)

    # ---- 4. initial state: from the spec, else generic noise --------------
    init_from_spec(solver, spec, (grid.nz, grid.ny, grid.nx), SEED)

    # ---- 5. output ---------------------------------------------------------
    out_dir = f"out_{name}"
    out = alouette.OutputSeries(out_dir, name, solver)
    for a in range(solver.n_fields()):
        out.add(f"u{a}", a)

    # Probe the derived names the model might answer to, and register the
    # ones it does. A name it does not provide raises ValueError here and is
    # skipped, so it never becomes an empty array in every frame.
    for derived in ("mu", "c", "T", "alpha"):
        try:
            model.derived_field(derived, solver)   # the probe
        except ValueError:
            continue
        out.add_derived(derived, model)
        if rank == 0:
            print(f"  frame array {derived:<5} = derived (recomputed per frame)")

    snap_every = steps // 20 if steps > 20 else 1
    F0 = solver.lyapunov()   # collective
    if rank == 0:
        print(f"data_driven_run: model={name} grid={nx}x{ny} dt={DT:g} "
              f"steps={steps}")
        print(f"  F(0) = {F0:.10g}")

    # ---- 6. time loop ------------------------------------------------------
    for n in range(steps):
        solver.step()
        if (n + 1) % snap_every == 0:
            out.write(solver.time())   # collective

    # ---- 7. final report ---------------------------------------------------
    F1 = solver.lyapunov()
    if rank == 0:
        print(f"  F({steps}) = {F1:.10g}")
        print(f"  wrote {out.frame_count()} frames + {out.collector_path()}")
        print(f"  open in ParaView:  paraview {out.collector_path()}")
    return 0


def main(argv):
    """Entry point: init, run, finalize.

    :param argv: sys.argv[1:]; argv[0] = optional step count, argv[1] =
        optional model JSON path.
    :return: The process exit code.
    """
    alouette.init()
    rc = 0
    try:
        steps = int(argv[0]) if argv else STEPS_DEFAULT
        spec_path = argv[1] if len(argv) > 1 else DEFAULT_SPEC
        rc = run(steps, spec_path)
    except Exception as exc:
        print(f"data_driven_run: {exc}", file=sys.stderr)
        rc = 1
    alouette.finalize()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
