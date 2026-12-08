#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file fission_gas.py
# \brief The Python mirror of examples/15_fission_gas: the coupled
#       Allen-Cahn / grand-potential fission-gas model on two periodic grain
#       boundaries, through the M8 binding. Host by default; --device cuda
#       selects the opt-in device path.
# \author Tommaso Barani

import argparse
import math
import sys

import numpy as np

import alouette

# The pinned geometry, mirroring fission_gas.cxx (metres).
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
SNAPSHOT_EVERY = 20  # the C++ example's default

# The parameters, mirroring parameters() in fission_gas.cxx. The binding's
# defaults are Kim's; every value here is explicit.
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

# The derived arrays, in the model's names.
DERIVED = ("h", "mu_g", "mu_v", "chi_g", "chi_v", "rho_g", "rho_v")


def wrap(value, period):
    """The nearest periodic image."""
    return value - period * np.round(value / period)


def bubble_y(k):
    """The SLOTH bubble centre, with its reproducible jitter."""
    return (k + 0.5 + 0.18 * math.sin(7.3 * k + 1.1)) * SPACING


def initial_fields():
    """The (5, 1, Ny, Nx) initial state, as functions of the GLOBAL index.

    :return: A numpy array of shape (5, 1, NY, NX).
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
                eta_b, 0.5 - 0.5 * np.tanh(2.0 * (r - RADIUS) / WIDTH))
    # The two-kink grain profile: 1 around x = 0/LX, 0 in (GB1, GB2).
    s1 = 1.0 / (1.0 + np.exp((x - GB1) / (WIDTH / 4.0))) + 1.0 - \
        1.0 / (1.0 + np.exp((x - GB2) / (WIDTH / 4.0)))
    s1 = np.clip(s1, 0.0, 1.0)
    fields = np.zeros((5, 1, NY, NX))
    fields[0, 0] = eta_b
    fields[1, 0] = (1.0 - eta_b) * s1
    fields[2, 0] = (1.0 - eta_b) * (1.0 - s1)
    # c_s = c_eq(h) at mu = 0, built from the model's OWN h after the etas are
    # set (see main); the placeholders are overwritten there.
    return fields


def main(argv):
    """Run the mirror.

    :param argv The command line; the optional positional argument is the
                 step count, and --device selects host or cuda.
    :return: The process exit status.
    """
    parser = argparse.ArgumentParser(
        description="The Python mirror of examples/15_fission_gas.")
    parser.add_argument("steps", nargs="?", type=int, default=20,
                        help="number of solver steps (default 20)")
    parser.add_argument("--device", choices=("host", "cuda"), default="host",
                        help="execution backend (default host)")
    args = parser.parse_args(argv[1:])
    steps = args.steps
    if steps <= 0:
        sys.stderr.write("fission_gas.py: steps must be positive\n")
        return 2
    alouette.init()
    if alouette.size() > 1:
        if alouette.rank() == 0:
            print("fission_gas.py: this mirror is SERIAL-ONLY until the "
                  "stage-5 binding coverage lands (the model's np > 1 checks "
                  "are stage-5 work, docs/DESIGN_STAGE5_MULTID.md). Run the "
                  "C++ driver under mpirun for the parallel path.",
                  file=sys.stderr)
        alouette.finalize()
        return 2
    if alouette.rank() == 0:
        print("fission_gas (Python mirror): {0}x{1} cells, dx = {2:.3g} nm, "
              "dt = {3:.3g} s, {4} steps".format(NX, NY, DX * 1e9, DT, steps))
        print("  parameters: m = {0:.4g} J/m3, kappa = {1:.4g} J/m, "
              "L = {2:.4g} m3/(J s), D = {3:.4g} m2/s, s_g0 = {4:.4g} "
              "/(m3 s)".format(PARAMETERS["barrier_coeff"],
                               PARAMETERS["kappa"],
                               PARAMETERS["mobility"],
                               PARAMETERS["diffusivity_gas"],
                               PARAMETERS["production_gas"]))
        print("  bubbles: {0} per boundary, {1} total (the periodic mirror "
              "of the SLOTH half-grain: 1200 nm = the full grain, so twice "
              "its area and twice its count; the areal density and the "
              "per-bubble matrix supply match)".format(BUBBLES, 2 * BUBBLES))

    model = alouette.FissionGas(**PARAMETERS)
    grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
    solver = alouette.Solver(grid, model, dt=DT, device=args.device)
    if alouette.rank() == 0:
        print("  execution: {0}".format(solver.execution()))

    fields = initial_fields()
    for a in range(3):
        solver.set_field(a, np.ascontiguousarray(fields[a]))
    # c_s = c_eq(h) at mu = 0, from the model's own switching weight.
    h = model.derived_field("h", solver)
    solver.set_field(3, (1.0 - h) * PARAMETERS["gas_equilibrium_matrix"] +
                     h * PARAMETERS["gas_equilibrium_bubble"])
    solver.set_field(4, (1.0 - h) * PARAMETERS["vacancy_equilibrium_matrix"] +
                     h * PARAMETERS["vacancy_equilibrium_bubble"])

    out = alouette.OutputSeries("out_fission_gas_py", "fission_gas", solver)
    names = ("eta_b", "eta_1", "eta_2", "c_g", "c_v")
    for a, name in enumerate(names):
        out.add(name, a)
    for name in DERIVED:
        out.add_derived(name, model)

    cell_area = DX * DY

    def diagnostics(time, produced):
        """Print the coupled diagnostics and return the updated budget."""
        eta_b = solver.gather(0)
        c_g = solver.gather(3)
        c_v = solver.gather(4)
        mu_g = model.derived_field("mu_g", solver)
        mu_v = model.derived_field("mu_v", solver)
        if alouette.rank() == 0:
            integral = float(np.sum(eta_b)) * cell_area
            left = float(np.sum(eta_b[:, :, : NX // 2])) * cell_area
            right = float(np.sum(eta_b[:, :, NX // 2:])) * cell_area
            print("  t={0:8.3g}  eta_b={1:11.5f} nm2  "
                  "[left={2:11.5f} right={3:11.5f}]  c_g={4:.9f} "
                  "c_v={5:.9f}  mu_g mean={6:.3e} [{7:.3e},{8:.3e}] "
                  "mu_v mean={9:.3e} [{10:.3e},{11:.3e}]".format(
                      time, integral * 1e18, left * 1e18, right * 1e18,
                      float(np.mean(c_g)), float(np.mean(c_v)),
                      float(np.mean(mu_g)), float(np.min(mu_g)),
                      float(np.max(mu_g)), float(np.mean(mu_v)),
                      float(np.min(mu_v)), float(np.max(mu_v))))
        return produced

    out.write(0.0)
    produced_gas = 0.0
    produced_vacancy = 0.0
    initial_gas = float(np.sum(solver.gather(3))) * cell_area
    initial_vacancy = float(np.sum(solver.gather(4))) * cell_area
    diagnostics(0.0, (produced_gas, produced_vacancy))
    for n in range(steps):
        # The production budget uses the state at the START of the step (the
        # scheme's explicit source is evaluated there).
        h_now = model.derived_field("h", solver)
        produced_gas += PARAMETERS["atomic_volume"] * \
            PARAMETERS["production_gas"] * \
            float(np.sum(1.0 - h_now)) * cell_area * DT
        produced_vacancy += PARAMETERS["atomic_volume"] * \
            PARAMETERS["production_vacancy"] * \
            float(np.sum(1.0 - h_now)) * cell_area * DT
        solver.step()
        if (n + 1) % SNAPSHOT_EVERY == 0:
            out.write(solver.time())
            diagnostics(solver.time(), (produced_gas, produced_vacancy))
        elif (n + 1) == steps:
            diagnostics(solver.time(), (produced_gas, produced_vacancy))

    final_gas = float(np.sum(solver.gather(3))) * cell_area
    final_vacancy = float(np.sum(solver.gather(4))) * cell_area
    if alouette.rank() == 0:
        print("  gas inventory    : delta = {0:.9e}, production = {1:.9e}, "
              "budget residual = {2:.3e} (relative)".format(
                  final_gas - initial_gas, produced_gas,
                  abs((final_gas - initial_gas) - produced_gas) /
                  max(abs(produced_gas), 1e-300)))
        print("  vacancy inventory: delta = {0:.9e}, production = {1:.9e}, "
              "budget residual = {2:.3e} (relative)".format(
                  final_vacancy - initial_vacancy, produced_vacancy,
                  abs((final_vacancy - initial_vacancy) - produced_vacancy) /
                  max(abs(produced_vacancy), 1e-300)))
        print("  output           = {0}".format(out.collector_path()))

    out = None
    solver = None
    model = None
    grid = None
    alouette.finalize()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
