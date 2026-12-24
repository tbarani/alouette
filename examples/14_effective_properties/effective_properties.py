#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file effective_properties.py
# \brief Python mirror of examples/14_effective_properties: composable
#        spinodal_ch evolution driving thermal homogenization lambda*(t) and
#        composite elastic stiffness C* via LaminateLaw + MechanicsCell.
# \author Tommaso Barani

import sys

import numpy as np

import alouette

# Small 32x32 grid so examples.python_smoke finishes well under 5 s.
KNX = 32
KNY = 32
KLX = 16.0
KLY = 16.0
C1 = -1.0
C2 = 1.0
COND1 = 1.0
COND2 = 10.0
LAMBDA1 = 0.4
MU1 = 0.4
LAMBDA2 = 4.0
MU2 = 4.0
DT = 0.05
DEFAULT_STEPS = 20
NOISE_AMPLITUDE = 0.05
SEED = 20261018
COMPONENT_NAMES = ("xx", "yy", "zz", "xy", "xz", "yz")
ZZ_INDEX = 2


def make_global_noise(nx, ny, amplitude, seed):
    """Build deterministic global (1, ny, nx) noise around zero.

    \\param nx        Global cell count along x.
    \\param ny        Global cell count along y.
    \\param amplitude Noise amplitude.
    \\param seed      Integer hash seed.
    \\return Float64 NumPy array of shape (1, ny, nx).
    """
    ix = np.arange(nx, dtype=np.uint64)[None, :]
    iy = np.arange(ny, dtype=np.uint64)[:, None]
    h = np.uint64(0x9E3779B9) ^ (np.uint64(seed) * np.uint64(0x85EBCA6B))
    with np.errstate(over="ignore"):
        h = (h ^ (ix * np.uint64(0x85EBCA6B)) ^ (iy * np.uint64(0xC2B2AE35)))
        h = h * np.uint64(0x27D4EB2F)
        h = h ^ (h >> np.uint64(15))
    vals = -1.0 + 2.0 * ((h & np.uint64(0xFFFFFF)).astype(np.float64) / 16777216.0)
    return np.ascontiguousarray((amplitude * vals)[None, :, :])


def print_cstar(c_eff):
    """Print the 6x6 effective stiffness matrix in TFEL true-shear order.

    \\param c_eff NumPy array of shape (6, 6).
    """
    print("   C* (PhaseFieldMap + LaminateLaw + MechanicsCell) =")
    print(
        "        "
        + f"{'load:':<6}"
        + "".join(f"{name:>15}" for name in COMPONENT_NAMES)
    )
    for ij, row_name in enumerate(COMPONENT_NAMES):
        row = []
        for kl in range(6):
            row.append(
                f"{'--':>15}" if kl == ZZ_INDEX else f"{c_eff[ij, kl]:15.9g}"
            )
        print("        " + f"{row_name:<6}" + "".join(row))


def _run_body(steps):
    """Execute the coupled thermal + elastic pipeline inside an active session.

    All live alouette handles stay inside this helper frame so they are
    released before ``alouette.session()`` exits and calls ``finalize()``.

    \\param steps Number of Cahn-Hilliard evolution steps to run.
    """
    grid = alouette.Grid(nx=KNX, ny=KNY, lx=KLX, ly=KLY)
    state = alouette.FieldState.periodic(grid, fft="r2c")
    state.add_field("phi", with_history=True)
    state.set_field_global("phi", make_global_noise(KNX, KNY, NOISE_AMPLITUDE, SEED))
    state.update()

    evolution = alouette.SpectralEvolutionProblem("ch", grid)
    evolution.set_model("spinodal_ch", ["phi"])
    evo_params = alouette.Parameters()
    evo_params.set_str("fft", "r2c")
    evo_params.set_double("dt", DT)
    evolution.set_time_integrator("StabilizedSemiImplicit", evo_params)

    hom_every = max(1, min(5, steps))
    hom = alouette.HomogenizationProblem(
        "thermal", grid, alouette.HomogenizationKind.Thermal
    )
    hom.set_phase_field("phi", C1, C2)
    hom.set_scalar_map(alouette.ScalarMap.ReussMixture, COND1, COND2)
    hom.set_cadence(hom_every)

    coupling = alouette.StaggeredCoupling()
    coupling.add_problem(evolution)
    coupling.add_problem(hom)
    coupling.initialize(state)

    if alouette.rank() == 0:
        print(
            f"effective_properties.py: {KNX}x{KNY}, L={KLX:g}x{KLY:g}, "
            f"dt={DT:g}, steps={steps}, np={alouette.size()}"
        )
        print(
            f"   {'step':>6} {'t':>10} {'lambda*_xx':>13} {'lambda*_yy':>13}"
        )

    t = 0.0
    for step in range(1, steps + 1):
        coupling.execute(state, t, DT)
        t += DT
        if (step - 1) % hom_every == 0 or step == steps:
            k_eff = hom.last_effective_tensor()
            if alouette.rank() == 0 and k_eff.shape == (3, 3):
                print(
                    f"   {step:6d} {t:10.4f} {k_eff[0, 0]:13.8g} {k_eff[1, 1]:13.8g}"
                )

    # Final elastic composite stiffness via PhaseFieldMap + LaminateLaw + MechanicsCell.
    pf_map = alouette.PhaseFieldMap(grid, C1, C2, fft="r2c")
    geom = pf_map.compute(state.field_snapshot("phi"))
    law = alouette.LaminateLaw(geom, LAMBDA1, MU1, LAMBDA2, MU2)
    cell = alouette.MechanicsCell(
        grid,
        law,
        lambda_ref=0.5 * (LAMBDA1 + LAMBDA2),
        mu_ref=0.5 * (MU1 + MU2),
        kind="willot_hex1",
        fft="r2c",
    )
    try:
        c_eff = cell.effective_stiffness(max_iter=500, eta_tol=1e-8)
    except RuntimeError as exc:
        if alouette.rank() == 0:
            print(f"   elastic solve did not converge: {exc}")
        return

    if alouette.rank() == 0:
        print(
            f"   final lyapunov = {evolution.lyapunov():.10g}, "
            f"band_voxels = {geom.band_voxels}"
        )
        print_cstar(c_eff)


def run(steps):
    """Run Example 14 inside an ``alouette.session()`` block.

    \\param steps Number of Cahn-Hilliard evolution steps to run.
    """
    with alouette.session():
        _run_body(steps)


def main(argv):
    """Parse optional step count from argv[1] and execute Example 14.

    \\param argv Command-line arguments.
    \\return Process exit status (0 on success, 2 on invalid input).
    """
    if len(argv) > 1:
        try:
            steps = int(argv[1])
        except ValueError:
            sys.stderr.write(
                f"effective_properties.py: steps must be an integer, got '{argv[1]}'\n"
            )
            return 2
        if steps < 1:
            sys.stderr.write("effective_properties.py: steps must be >= 1\n")
            return 2
    else:
        steps = DEFAULT_STEPS
    run(steps)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
