#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file composable_multiphysics.py
# \brief Example 16 in Python: composable FieldState + Problem + Coupling loop.
# \author Tommaso Barani

import sys

import numpy as np

import alouette

KNX = 32
KNY = 32
KLX = 32.0
KLY = 32.0
KDT = 0.05
DEFAULT_STEPS = 20
KHOM_EVERY = 5
KRADIUS = 8.0
KWIDTH = 1.5
KPHI0 = -1.0
KPHI1 = 1.0
KCOND0 = 1.0
KCOND1 = 10.0


def tanh_circle_field(nx, ny, lx, ly, radius, width, inside, outside):
    """Build a global 2D tanh-circle array of shape (1, ny, nx).

    \\param nx      Global cell count along x.
    \\param ny      Global cell count along y.
    \\param lx      Domain length along x.
    \\param ly      Domain length along y.
    \\param radius  Circle radius.
    \\param width   Diffuse interface width.
    \\param inside  Value inside the circle.
    \\param outside Value outside the circle.
    \\return Float64 NumPy array of shape (1, ny, nx).
    """
    xs = np.arange(nx, dtype=np.float64) * (lx / nx)
    ys = np.arange(ny, dtype=np.float64) * (ly / ny)
    x, y = np.meshgrid(xs, ys, indexing="xy")
    r = np.sqrt((x - 0.5 * lx) ** 2 + (y - 0.5 * ly) ** 2)
    phi = outside + (inside - outside) * 0.5 * (1.0 - np.tanh((r - radius) / width))
    return phi[None, :, :]


def _run_body(steps):
    """Execute the coupled loop inside an active alouette session.

    Keeping handles in this helper frame ensures they are released before
    ``alouette.session()`` exits and calls ``finalize()``.

    \\param steps Number of staggered time steps to execute.
    """
    grid = alouette.Grid(nx=KNX, ny=KNY, lx=KLX, ly=KLY)
    state = alouette.FieldState(grid)
    state.add_field("phi", with_history=True)
    state.set_field_local(
        "phi",
        tanh_circle_field(
            KNX, KNY, KLX, KLY, KRADIUS, KWIDTH, KPHI1, KPHI0
        ),
    )

    evolution = alouette.SpectralEvolutionProblem("ch", grid)
    evolution.set_model(alouette.Model("spinodal_ch"), ["phi"])
    integrator_params = alouette.Parameters()
    integrator_params.set_str("fft", "r2c")
    evolution.set_time_integrator(
        "StabilizedSemiImplicit", integrator_params
    )

    homogenization = alouette.HomogenizationProblem(
        "thermal_hom", grid, alouette.HomogenizationKind.Thermal
    )
    homogenization.set_phase_field("phi", KPHI0, KPHI1)
    homogenization.set_scalar_map(
        alouette.ScalarMap.HInterpolation, KCOND0, KCOND1
    )
    homogenization.set_cadence(KHOM_EVERY)

    coupling = alouette.StaggeredCoupling()
    coupling.add_problem(evolution)
    coupling.add_problem(homogenization)
    coupling.initialize(state)

    t = 0.0
    for _ in range(steps):
        coupling.execute(state, t, KDT)
        t += KDT

    final_lyapunov = evolution.lyapunov()
    k_eff = homogenization.last_effective_tensor()
    if alouette.rank() == 0:
        print(
            f"composable_multiphysics.py: {KNX}x{KNY}, steps={steps}, "
            f"t={t:.6f}"
        )
        print(f"  final lyapunov = {final_lyapunov:.10g}")
        if len(k_eff) >= 5:
            print(f"  k_eff (xx, yy) = ({k_eff[0]:.8g}, {k_eff[4]:.8g})")


def run(steps):
    """Run the composable Cahn-Hilliard + thermal homogenization loop.

    \\param steps Number of staggered time steps to execute.
    """
    with alouette.session():
        _run_body(steps)


def main():
    """Parse optional step count from argv[1] and execute Example 16."""
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_STEPS
    run(steps)


if __name__ == "__main__":
    main()
