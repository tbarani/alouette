#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
# \file coupling_diagnostics_rollback.py
# \brief Example 18 in Python: coupling diagnostics, rollback, retry, restart.
# \author Tommaso Barani

import os
import sys

import numpy as np

import alouette

KNX = 16
KNY = 16
KLX = 16.0
KLY = 16.0
KDT = 0.025
DEFAULT_STEPS = 4
KRADIUS = 4.0
KWIDTH = 1.2
KCOND0 = 1.0
KCOND1 = 5.0
GOOD_MAX_ITER = 500
GOOD_ETA_TOL = 1e-10
FAIL_ETA_TOL = 1e-15


def _build_coupled():
    """Construct a fresh coupled CH + thermal homogenization state."""
    grid = alouette.Grid(nx=KNX, ny=KNY, lx=KLX, ly=KLY)
    state = alouette.FieldState(grid)
    state.addField("phi", with_history=True)
    state.initializeField(
        "phi",
        alouette.TanhCircleCoefficient(
            0.5 * KLX, 0.5 * KLY, KRADIUS, KWIDTH, 1.0, -1.0
        ),
        0.0,
    )
    evo = alouette.SpectralEvolutionProblem("ch", grid)
    evo.setModel("spinodal_ch", ["phi"])
    ev_p = alouette.Parameters()
    ev_p.setStr("fft", "r2c")
    evo.setTimeIntegrator("StabilizedSemiImplicit", ev_p)

    hom = alouette.HomogenizationProblem(
        "thermal_hom", grid, alouette.HomogenizationKind.Thermal
    )
    hom.setPhaseField("phi", -1.0, 1.0)
    hom.setScalarMap(alouette.ScalarMap.HInterpolation, KCOND0, KCOND1)
    hom.setCadence(1)
    hp = alouette.Parameters()
    hp.setInt("max_iter", GOOD_MAX_ITER)
    hp.setDouble("eta_tol", GOOD_ETA_TOL)
    hom.setSolverParameters(hp)

    coupling = alouette.StaggeredCoupling()
    coupling.addProblem(evo)
    coupling.addProblem(hom)
    coupling.initialize(state)
    return state, evo, hom, coupling


def _run_body(steps, out_dir):
    """Run clean reference, forced failure rollback, retry, and HDF5 resume."""
    cs, _, ch, cc = _build_coupled()
    for step in range(steps):
        cc.execute(cs, step * KDT, KDT)

    rs, _, rh, rc = _build_coupled()
    if steps > 0:
        rc.execute(rs, 0.0, KDT)

    if steps > 1:
        bad_hp = alouette.Parameters()
        bad_hp.setInt("max_iter", 1)
        bad_hp.setDouble("eta_tol", FAIL_ETA_TOL)
        rh.setSolverParameters(bad_hp)
        fail_rep = rc.execute(rs, KDT, KDT)
        if alouette.rank() == 0:
            print(
                f"forced failure: converged={fail_rep.converged} "
                f"iters={fail_rep.iterations} residual={fail_rep.residual:.3e} "
                f"tolerance={fail_rep.tolerance:.3e} "
                f"failing_problem={fail_rep.failing_problem}"
            )

        good_hp = alouette.Parameters()
        good_hp.setInt("max_iter", GOOD_MAX_ITER)
        good_hp.setDouble("eta_tol", GOOD_ETA_TOL)
        rh.setSolverParameters(good_hp)
        retry_rep = rc.execute(rs, KDT, KDT)
        if alouette.rank() == 0:
            print(
                f"retry step 1:   converged={retry_rep.converged} "
                f"iters={retry_rep.iterations} residual={retry_rep.residual:.3e} "
                f"tolerance={retry_rep.tolerance:.3e} "
                f"failing_problem='{retry_rep.failing_problem}'"
            )

        os.makedirs(out_dir, exist_ok=True)
        ckpt = os.path.join(out_dir, "state.h5")
        alouette.saveFieldStateH5(ckpt, rs, 2.0 * KDT, KDT, retry_rep.metrics)

        res_s, _, res_h, res_c = _build_coupled()
        alouette.loadFieldStateH5(ckpt, res_s)
        res_c.initialize(res_s)
        for step in range(2, steps):
            res_c.execute(res_s, step * KDT, KDT)

        match = np.array_equal(
            res_s.fieldSnapshot("phi"), cs.fieldSnapshot("phi")
        ) and np.array_equal(
            res_s.fieldSnapshot("phi", previous=True),
            cs.fieldSnapshot("phi", previous=True),
        )
        if alouette.rank() == 0:
            print(
                f"resumed matches clean reference bit-identically: "
                f"{'yes' if match else 'no'}"
            )
            k_eff = res_h.lastEffectiveTensor()
            if len(k_eff) >= 2:
                print(f"final k_eff (xx, yy) = ({k_eff[0, 0]:.8g}, {k_eff[1, 1]:.8g})")


def main():
    """Parse optional step count from argv[1] and execute Example 18."""
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_STEPS
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "out_coupling_diag"
    with alouette.session():
        _run_body(steps, out_dir)


if __name__ == "__main__":
    main()
