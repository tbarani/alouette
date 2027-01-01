# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
"""
\\file test_python_p1_adaptive.py
\\brief Python binding verification for ImexBdf2, AdaptiveTimeController, and AdaptiveCoupling.
\\author Tommaso Barani
"""
import math
import numpy as np
import alouette


def main():
    alouette.init()
    try:
        grid = alouette.Grid(16, 16, 2.0 * math.pi, 2.0 * math.pi)
        model = alouette.Model("spinodal_ch")
        solver = alouette.Solver(grid, model, 0.01, scheme="imex_bdf2")

        assert not solver.hasErrorEstimate()
        assert not solver.hasHistory()
        assert math.isclose(solver.maxStepRatio(), 2.0)
        solver.setMaxStepRatio(1.8)
        assert math.isclose(solver.maxStepRatio(), 1.8)

        # Initialize field globally (C-order (Nz, Ny, Nx)).
        xs = (np.arange(16) + 0.0) * (2.0 * math.pi / 16)
        ys = (np.arange(16) + 0.0) * (2.0 * math.pi / 16)
        X, Y = np.meshgrid(xs, ys)
        u0 = (0.15 * np.cos(X) * np.sin(Y))[np.newaxis, :, :]
        solver.setField(0, u0)

        solver.step()
        assert solver.hasErrorEstimate()
        assert solver.hasHistory()
        assert solver.lastUpdateFinite()
        assert solver.normalizedError(1e-2, 1e-4) > 0.0
        assert len(solver.lastFieldErrorRms()) == 1
        assert len(solver.lastFieldScaleRms()) == 1

        # Non-ImexBdf2 refuses IMEX-BDF2 controls.
        ssi = alouette.Solver(grid, model, 0.01, scheme="stabilized")
        assert not ssi.hasErrorEstimate()
        try:
            ssi.normalizedError(1e-2, 1e-4)
            raise AssertionError("expected RuntimeError for non-imex_bdf2")
        except RuntimeError as exc:
            assert 'scheme="imex_bdf2"' in str(exc)

        # AdaptiveTimeController with callback.
        opts = alouette.AdaptiveTimeOptions()
        opts.rtol = 1e-2
        opts.atol = 1e-4
        opts.dt_min = 1e-5
        opts.dt_max = 0.2
        opts.validate()
        ctrl = alouette.AdaptiveTimeController(opts)
        seen = []
        rep = ctrl.advanceTo(solver, 0.2, lambda res: seen.append(res.dt_used))
        assert rep.accepted_steps > 0
        assert len(seen) == rep.accepted_steps
        assert math.isclose(solver.time(), 0.2, abs_tol=1e-14)

        # finalize() must refuse while AdaptiveTimeController is still alive.
        try:
            alouette.finalize()
            raise AssertionError("expected finalize() refusal with live controller")
        except RuntimeError as exc:
            assert "live" in str(exc)

        # SpectralEvolutionProblem + AdaptiveCoupling.
        sys_ch = alouette.EquationSystem("spinodal_adaptive")
        sys_ch.addField("phi", alouette.FieldLayout.Conserved, 0.0, 0.125)
        sys_ch.addBulkEnergy(alouette.doubleWellSymmetric("f_phi", "phi", 1.0))
        sys_ch.addEquation(alouette.cahnHilliard("phi", 1.0, 0.125, "f_phi"))
        eq_model = alouette.assembleSpectral(sys_ch)
        prob = alouette.SpectralEvolutionProblem("ch", grid)
        prob.setModel(eq_model, ["phi"])
        prob.setTimeIntegrator("ImexBdf2")

        ox = solver.localX0()
        oy = solver.localY0()
        lnx = solver.field(0).shape[2]
        lny = solver.field(0).shape[1]
        state = alouette.FieldState(grid, "host", lnx, lny, 1, ox, oy, 0)
        state.addField("phi", True)
        state.setFieldLocal("phi", u0[:, oy:oy + lny, ox:ox + lnx])

        cpl = alouette.StaggeredCoupling()
        cpl.addProblem(prob)
        cpl.initialize(state)
        ac = alouette.AdaptiveCoupling(opts)
        ac_rep, t_end = ac.advanceTo(cpl, state, 0.0, 0.15, 0.01)
        assert ac_rep.accepted_steps > 0
        assert math.isclose(t_end, 0.15, abs_tol=1e-14)

        del ac, cpl, state, prob, eq_model, ctrl, ssi, solver, model, grid
    finally:
        alouette.finalize()

    print("PASS test_python_p1_adaptive")


if __name__ == "__main__":
    main()
