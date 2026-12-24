#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file fission_gas.py
# \brief Python mirror of examples/15_fission_gas: coupled Allen-Cahn /
#        grand-potential fission-gas model in SI units using FieldState,
#        SpectralEvolutionProblem, VtiPostProcessing, and alouette.session().
# \author Tommaso Barani

import argparse
import math
import sys

import numpy as np

import alouette

# Pinned geometry, mirroring fission_gas.cxx (metres).
LX = 1200e-9
LY = 1120e-9
GB1 = 300e-9
GB2 = 900e-9
SPACING = 224e-9
RADIUS = 44e-9
WIDTH = 30e-9
BUBBLES = 5
NX = 240
NY = 224
DX = LX / NX
DY = LY / NY
DT = 0.5
SNAPSHOT_EVERY = 20

# Explicit SLOTH test1 SI parameters, mirroring parameters() in fission_gas.cxx.
PARAMETERS = dict(
    phases=3,
    barrier_coeff=3.0e8,
    kappa=3.375e-8,
    interaction=[[0.0, 0.922, 0.922],
                 [0.922, 0.0, 1.5],
                 [0.922, 1.5, 0.0]],
    mobility=1.5625e-11,
    stabilization=0.0,
    atomic_volume=4.09e-29,
    gas_curvature_matrix=2.57e9,
    gas_curvature_bubble=9.0e10,
    gas_equilibrium_matrix=2.507e-13,
    gas_equilibrium_bubble=0.454,
    vacancy_curvature_matrix=2.57e9,
    vacancy_curvature_bubble=9.0e10,
    vacancy_equilibrium_matrix=2.507e-13,
    vacancy_equilibrium_bubble=0.546,
    diffusivity_gas=1e-19,
    diffusivity_vacancy=1e-19,
    reference_diffusivity_gas=1e-19,
    reference_diffusivity_vacancy=1e-19,
    production_gas=2.35e18,
    production_vacancy=2.35e19,
)

EVOLVED = ("eta_b", "eta_1", "eta_2", "c_g", "c_v")
DERIVED = ("h", "mu_g", "mu_v", "chi_g", "chi_v", "rho_g", "rho_v")
ALL_FIELDS = EVOLVED + DERIVED


def wrap(value, period):
    """Return the nearest periodic image of ``value`` over ``period``.

    \\param value  Offset coordinate array or scalar.
    \\param period Periodic box length.
    \\return Wrapped offset in ``[-period/2, period/2]``.
    """
    return value - period * np.round(value / period)


def bubble_y(k):
    """Return the jittered SLOTH bubble centre coordinate along y.

    \\param k Bubble index along one grain boundary.
    \\return Bubble centre coordinate in metres.
    """
    return (k + 0.5 + 0.18 * math.sin(7.3 * k + 1.1)) * SPACING


def initial_fields():
    """Build the global (5, 1, NY, NX) initial order-parameter arrays.

    \\return Float64 NumPy array of shape (5, 1, NY, NX).
    """
    x = np.arange(NX)[None, :] * DX
    y = np.arange(NY)[:, None] * DY
    eta_b = np.zeros((NY, NX))
    for k in range(BUBBLES):
        yk = bubble_y(k)
        for xgb in (GB1, GB2):
            dx = wrap(x - xgb, LX)
            dy = wrap(y - yk, LY)
            r = np.hypot(dx, dy)
            eta_b = np.maximum(
                eta_b, 0.5 - 0.5 * np.tanh(2.0 * (r - RADIUS) / WIDTH)
            )
    s1 = (
        1.0 / (1.0 + np.exp((x - GB1) / (WIDTH / 4.0)))
        + 1.0
        - 1.0 / (1.0 + np.exp((x - GB2) / (WIDTH / 4.0)))
    )
    s1 = np.clip(s1, 0.0, 1.0)
    fields = np.zeros((5, 1, NY, NX))
    fields[0, 0] = eta_b
    fields[1, 0] = (1.0 - eta_b) * s1
    fields[2, 0] = (1.0 - eta_b) * (1.0 - s1)
    return fields


def _sync_probe_solver(state, probe_solver):
    """Mirror evolved fields from ``state`` into the Host derived-field probe.

    Python's ``Model.derived_field(name, solver)`` currently accepts a
    ``Solver`` handle rather than a ``FieldState`` directly.

    \\param state        Active FieldState holding evolved fields.
    \\param probe_solver Host Solver scratch view for ``model.derived_field``.
    """
    for a, name in enumerate(EVOLVED):
        probe_solver.set_field(a, state.field_snapshot(name))


def _populate_derived(model, state, probe_solver):
    """Evaluate all derived fields via the model and store them in ``state``.

    \\param model        ``alouette.FissionGas`` model instance.
    \\param state        Active FieldState with registered derived fields.
    \\param probe_solver Host Solver scratch view synced from ``state``.
    """
    _sync_probe_solver(state, probe_solver)
    for name in DERIVED:
        state.set_field_local(name, model.derived_field(name, probe_solver))


def _run_body(steps, device):
    """Execute Example 15 inside an active ``alouette.session()``.

    Keeping all live alouette handles inside this helper ensures they are
    released before ``finalize()`` runs.

    \\param steps  Number of time steps to execute.
    \\param device Execution backend string (``"host"`` or ``"cuda"``).
    \\return Process exit status (0 on success, 2 for unsupported np > 1).
    """
    if alouette.size() > 1:
        if alouette.rank() == 0:
            print(
                "fission_gas.py: this mirror is SERIAL-ONLY until the "
                "stage-5 binding coverage lands. Run the C++ driver under "
                "mpirun for the parallel path.",
                file=sys.stderr,
            )
        return 2

    if alouette.rank() == 0:
        print(
            f"fission_gas (Python mirror): {NX}x{NY} cells, dx = {DX * 1e9:.3g} nm, "
            f"dt = {DT:g} s, {steps} steps"
        )
        print(
            f"  parameters: m = {PARAMETERS['barrier_coeff']:.4g} J/m3, "
            f"kappa = {PARAMETERS['kappa']:.4g} J/m, "
            f"L = {PARAMETERS['mobility']:.4g} m3/(J s), "
            f"D = {PARAMETERS['diffusivity_gas']:.4g} m2/s, "
            f"s_g0 = {PARAMETERS['production_gas']:.4g} /(m3 s)"
        )
        print(f"  bubbles: {BUBBLES} per boundary, {2 * BUBBLES} total")

    grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
    model = alouette.FissionGas(**PARAMETERS)
    state = alouette.FieldState.periodic(grid, fft="r2c", device=device)
    for name in EVOLVED:
        state.add_field(name, with_history=True)
    for name in DERIVED:
        state.add_field(name, with_history=False)

    fields = initial_fields()
    for a, name in enumerate(EVOLVED[:3]):
        state.set_field_global(name, np.ascontiguousarray(fields[a]))
    for name in EVOLVED[3:]:
        state.set_field_global(name, np.zeros((1, NY, NX), dtype=np.float64))

    # Host Solver view used solely because Model.derived_field expects Solver.
    probe_solver = alouette.Solver(grid, model, dt=DT, device="host")
    _sync_probe_solver(state, probe_solver)
    h0 = model.derived_field("h", probe_solver)
    state.set_field_global(
        "c_g",
        (1.0 - h0) * PARAMETERS["gas_equilibrium_matrix"]
        + h0 * PARAMETERS["gas_equilibrium_bubble"],
    )
    state.set_field_global(
        "c_v",
        (1.0 - h0) * PARAMETERS["vacancy_equilibrium_matrix"]
        + h0 * PARAMETERS["vacancy_equilibrium_bubble"],
    )
    state.update()

    evolution = alouette.SpectralEvolutionProblem(
        "fission_gas", grid, device=device
    )
    evolution.set_model(model, list(EVOLVED))
    evo_params = alouette.Parameters()
    evo_params.set_str("fft", "r2c")
    evo_params.set_double("dt", DT)
    evolution.set_time_integrator("StabilizedSemiImplicit", evo_params)
    evolution.initialize(state)

    if alouette.rank() == 0:
        print(f"  execution: {state.execution()}")

    vti_pp = alouette.VtiPostProcessing(
        "out_fission_gas_py", "fission_gas", list(ALL_FIELDS), every=1
    )
    cell_area = DX * DY

    def diagnostics(time):
        """Print coupled bubble, inventory, and chemical-potential diagnostics."""
        eta_b = state.field_snapshot("eta_b")
        c_g = state.field_snapshot("c_g")
        c_v = state.field_snapshot("c_v")
        mu_g = state.field_snapshot("mu_g")
        mu_v = state.field_snapshot("mu_v")
        if alouette.rank() == 0:
            integral = float(np.sum(eta_b)) * cell_area
            left = float(np.sum(eta_b[:, :, : NX // 2])) * cell_area
            right = float(np.sum(eta_b[:, :, NX // 2 :])) * cell_area
            print(
                f"  t={time:8.3g}  eta_b={integral * 1e18:11.5f} nm2  "
                f"[left={left * 1e18:11.5f} right={right * 1e18:11.5f}]  "
                f"c_g={float(np.mean(c_g)):.9f} c_v={float(np.mean(c_v)):.9f}  "
                f"mu_g mean={float(np.mean(mu_g)):.3e} "
                f"[{float(np.min(mu_g)):.3e},{float(np.max(mu_g)):.3e}]  "
                f"mu_v mean={float(np.mean(mu_v)):.3e} "
                f"[{float(np.min(mu_v)):.3e},{float(np.max(mu_v)):.3e}]"
            )

    t = 0.0
    _populate_derived(model, state, probe_solver)
    vti_pp.execute(state, t, DT)
    produced_gas = 0.0
    produced_vacancy = 0.0
    initial_gas = float(np.sum(state.field_snapshot("c_g"))) * cell_area
    initial_vacancy = float(np.sum(state.field_snapshot("c_v"))) * cell_area
    diagnostics(t)

    for n in range(steps):
        _sync_probe_solver(state, probe_solver)
        h_now = model.derived_field("h", probe_solver)
        produced_gas += (
            PARAMETERS["atomic_volume"]
            * PARAMETERS["production_gas"]
            * float(np.sum(1.0 - h_now))
            * cell_area
            * DT
        )
        produced_vacancy += (
            PARAMETERS["atomic_volume"]
            * PARAMETERS["production_vacancy"]
            * float(np.sum(1.0 - h_now))
            * cell_area
            * DT
        )
        evolution.solve(state, t, DT)
        state.update()
        t += DT
        do_snap = (n + 1) % SNAPSHOT_EVERY == 0
        if do_snap or (n + 1) == steps:
            _populate_derived(model, state, probe_solver)
            if do_snap:
                vti_pp.execute(state, t, DT)
            diagnostics(t)

    final_gas = float(np.sum(state.field_snapshot("c_g"))) * cell_area
    final_vacancy = float(np.sum(state.field_snapshot("c_v"))) * cell_area
    if alouette.rank() == 0:
        print(
            f"  gas inventory    : delta = {final_gas - initial_gas:.9e}, "
            f"production = {produced_gas:.9e}, "
            f"budget residual = {abs((final_gas - initial_gas) - produced_gas) / max(abs(produced_gas), 1e-300):.3e} (relative)"
        )
        print(
            f"  vacancy inventory: delta = {final_vacancy - initial_vacancy:.9e}, "
            f"production = {produced_vacancy:.9e}, "
            f"budget residual = {abs((final_vacancy - initial_vacancy) - produced_vacancy) / max(abs(produced_vacancy), 1e-300):.3e} (relative)"
        )
        print("  output           = out_fission_gas_py/fission_gas.pvd")
    return 0


def main(argv):
    """Parse CLI arguments and run Example 15 inside ``alouette.session()``.

    \\param argv Command-line arguments (optional steps and ``--device``).
    \\return Process exit status.
    """
    parser = argparse.ArgumentParser(
        description="The Python mirror of examples/15_fission_gas."
    )
    parser.add_argument(
        "steps",
        nargs="?",
        type=int,
        default=20,
        help="number of solver steps (default 20)",
    )
    parser.add_argument(
        "--device",
        choices=("host", "cuda"),
        default="host",
        help="execution backend (default host)",
    )
    args = parser.parse_args(argv[1:])
    if args.steps <= 0:
        sys.stderr.write("fission_gas.py: steps must be positive\n")
        return 2
    with alouette.session():
        return _run_body(args.steps, args.device)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
