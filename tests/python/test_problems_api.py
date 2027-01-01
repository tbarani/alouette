# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
"""
\\file test_problems_api.py
\\brief Smoke and contract tests for the Wave 5A Python problems bindings.
\\author Tommaso Barani
"""
import json
import math
import os
import shutil
import tempfile

import numpy as np

import alouette


def _test_parameters():
    p = alouette.Parameters()
    p.setDouble("kappa", 0.02)
    p.setInt("max_iter", 200)
    p.setBool("use_anderson", True)
    p.setStr("fft", "r2c")

    assert p.has("kappa")
    assert not p.has("missing")
    assert math.isclose(p.getDouble("kappa"), 0.02, rel_tol=0.0, abs_tol=1e-15)
    assert p.getInt("max_iter") == 200
    assert p.getBool("use_anderson") is True
    assert p.getStr("fft") == "r2c"
    assert p.keys() == ["fft", "kappa", "max_iter", "use_anderson"]

    p.applyOverride("solver.rtol", "1e-8")
    assert math.isclose(
        p.getParameters("solver").getDouble("rtol"),
        1e-8,
        rel_tol=0.0,
        abs_tol=1e-16,
    )

    text = p.toJsonString()
    p2 = alouette.Parameters.fromJsonString(text)
    assert p2 == p


def _test_scalar_expr():
    expr = alouette.ScalarExpr.compile("a * h3(phi) + b * g(phi)", ["a", "b", "phi"])
    phi = 0.25
    h3 = phi * phi * (3.0 - 2.0 * phi)
    g = phi * phi * (1.0 - phi) * (1.0 - phi)
    got = expr.eval([2.0, 4.0, phi])
    expected = 2.0 * h3 + 4.0 * g
    assert math.isclose(got, expected, rel_tol=1e-14, abs_tol=1e-14)
    assert expr.variables() == ["a", "b", "phi"]


def _test_field_state_round_trip():
    grid = alouette.Grid(16, 12, 1.0, 1.0, nz=1, lz=1.0)
    state = alouette.FieldState(grid)
    state.registerField("u", with_history=True)
    assert state.hasField("u")
    assert state.hasHistory("u")
    assert state.fieldNames() == ["u"]

    arr = np.arange(1 * 12 * 16, dtype=np.float64).reshape((1, 12, 16))
    state.setFieldLocal("u", arr)
    snap = state.fieldSnapshot("u")
    assert snap.shape == (1, 12, 16)
    assert np.array_equal(snap, arr)

    state.copyCurrentToPrevious("u")
    prev = state.fieldSnapshot("u", previous=True)
    assert np.array_equal(prev, arr)

    arr2 = arr + 5.0
    state.setFieldLocal("u", arr2)
    assert np.array_equal(state.fieldSnapshot("u"), arr2)
    state.revert()
    assert np.array_equal(state.fieldSnapshot("u"), arr)

    state.setFieldLocal("u", arr2)
    state.update()
    assert np.array_equal(state.fieldSnapshot("u", previous=True), arr2)
    state.checkFinite()


def _test_spectral_and_homogenization_coupling():
    grid = alouette.Grid(16, 16, 1.0, 1.0)
    state = alouette.FieldState(grid)
    state.addField("c", with_history=True)
    init_c = alouette.SineCoefficient(0.5, 0.05, 2.0 * math.pi, 2.0 * math.pi)
    state.initializeField("c", init_c, 0.0)

    ev = alouette.SpectralEvolutionProblem("ch", grid)
    ev.setModel("spinodal_ch", ["c"])
    ev_params = alouette.Parameters()
    ev_params.setStr("fft", "r2c")
    ev.setTimeIntegrator("StabilizedSemiImplicit", ev_params)

    hom = alouette.HomogenizationProblem(
        "hom_k", grid, alouette.HomogenizationKind.Thermal
    )
    hom.setPhaseField("c", 0.0, 1.0)
    hom.setScalarMap(alouette.ScalarMap.HInterpolation, 1.0, 2.0)

    coupling = alouette.StaggeredCoupling()
    coupling.addProblem(ev)
    coupling.addProblem(hom)
    coupling.initialize(state)
    report = coupling.execute(state, 0.0, 1e-4)

    assert report.converged
    assert math.isfinite(ev.lyapunov())
    k_eff = hom.lastEffectiveTensor()
    assert k_eff.shape == (3, 3)
    assert 1.0 < k_eff[0, 0] < 2.0
    assert 1.0 < k_eff[1, 1] < 2.0


def _test_boundary_and_steady_coupling():
    bgrid = alouette.BoundaryGrid(16, 16, 1.0, 1.0)
    state = alouette.FieldState(bgrid)
    state.addField("u", with_history=True)
    state.addField("T", with_history=True)
    state.initializeField("u", alouette.ConstantCoefficient(1.0), 0.0)
    state.initializeField("T", alouette.ConstantCoefficient(0.0), 0.0)

    b_ev = alouette.BoundaryEvolutionProblem("diff", bgrid, "u")
    b_ev.setDiffusivity(0.5)
    b_ev.addBoundaryCondition(
        alouette.BoundaryCondition.insulated(alouette.BoundarySide.All)
    )

    steady = alouette.SteadyConductionProblem("cond", bgrid, "T")
    steady.setConductivity(alouette.ConstantCoefficient(2.0))
    steady.addBoundaryCondition(
        alouette.BoundaryCondition.dirichlet(alouette.BoundarySide.XMin, 300.0)
    )
    steady.addBoundaryCondition(
        alouette.BoundaryCondition.dirichlet(alouette.BoundarySide.XMax, 400.0)
    )
    steady.addBoundaryCondition(
        alouette.BoundaryCondition.insulated(alouette.BoundarySide.YBoth)
    )

    coupling = alouette.StaggeredCoupling()
    coupling.addProblem(b_ev)
    coupling.addProblem(steady)
    coupling.initialize(state)
    report = coupling.execute(state, 0.0, 0.01)

    assert report.converged
    t_arr = state.fieldSnapshot("T")[0]
    x_centers = np.array([bgrid.xCenter(i) for i in range(bgrid.nx())])
    expected_row = 300.0 + 100.0 * x_centers
    assert np.allclose(t_arr, expected_row[None, :], rtol=1e-6, atol=1e-6)


def _test_field_state_h5_round_trip():
    tmpdir = tempfile.mkdtemp(prefix="alouette_py_h5_")
    try:
        path = os.path.join(tmpdir, "state.h5")
        grid = alouette.Grid(8, 8, 1.0, 1.0)
        state = alouette.FieldState(grid)
        state.addField("phi", with_history=True)
        arr_curr = np.linspace(0.0, 1.0, 64, dtype=np.float64).reshape((1, 8, 8))
        arr_prev = arr_curr * 0.5
        state.setFieldLocal("phi", arr_curr, previous=False)
        state.setFieldLocal("phi", arr_prev, previous=True)

        metrics = alouette.Parameters()
        metrics.setDouble("energy", 3.25)
        alouette.saveFieldStateH5(path, state, 1.5, 0.1, metrics)

        state2 = alouette.FieldState(grid)
        state2.addField("phi", with_history=True)
        info = alouette.loadFieldStateH5(path, state2)

        assert math.isclose(info.time, 1.5, rel_tol=0.0, abs_tol=1e-15)
        assert math.isclose(info.dt, 0.1, rel_tol=0.0, abs_tol=1e-15)
        assert info.field_names == ["phi"]
        assert math.isclose(
            info.metrics.getDouble("energy"), 3.25, rel_tol=0.0, abs_tol=1e-15
        )
        assert np.array_equal(state2.fieldSnapshot("phi"), arr_curr)
        assert np.array_equal(
            state2.fieldSnapshot("phi", previous=True), arr_prev
        )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _test_compile_physics_jit_cache_hit():
    tmpdir = tempfile.mkdtemp(prefix="alouette_py_jit_")
    try:
        spec_a = json.dumps(
            {
                "schemaVersion": 2,
                "name": "py_jit_probe",
                "parameters": {"W": 1.0, "kappa": 0.02, "L": 1.0},
                "variables": [
                    {
                        "name": "phi",
                        "kind": "nonconserved",
                        "mobility": "L",
                        "kappa": "kappa",
                        "stabilization": 0.0,
                    }
                ],
                "helmholtz": "W * g(phi)",
            }
        )
        spec_b = json.dumps(
            {
                "schemaVersion": 2,
                "name": "py_jit_probe",
                "parameters": {"W": 4.0, "kappa": 0.09, "L": 2.0},
                "variables": [
                    {
                        "name": "phi",
                        "kind": "nonconserved",
                        "mobility": "L",
                        "kappa": "kappa",
                        "stabilization": 0.0,
                    }
                ],
                "helmholtz": "W * g(phi)",
            }
        )
        key_a = alouette.computePhysicsCacheKey(spec_a)
        key_b = alouette.computePhysicsCacheKey(spec_b)
        assert len(key_a) == 32 and key_a == key_b

        m1 = alouette.compilePhysics(spec_a, cache_dir=tmpdir)
        assert m1.name() == "py_jit_probe"
        cached_files_1 = sorted(os.listdir(tmpdir))
        assert len(cached_files_1) == 1

        overrides = alouette.Parameters()
        overrides.setDouble("kappa", 0.07)
        m2 = alouette.compilePhysics(spec_b, overrides=overrides, cache_dir=tmpdir)
        assert m2.name() == "py_jit_probe"
        cached_files_2 = sorted(os.listdir(tmpdir))
        assert cached_files_2 == cached_files_1

        # Verify model loaded from JIT cache works directly in SpectralEvolutionProblem
        grid = alouette.Grid(8, 8, 1.0, 1.0)
        state = alouette.FieldState(grid)
        state.addField("phi", with_history=True)
        state.initializeField("phi", alouette.ConstantCoefficient(0.3), 0.0)
        prob = alouette.SpectralEvolutionProblem("jit_ev", grid)
        prob.setModel(m2, ["phi"])
        prob.initialize(state)
        rep = prob.solve(state, 0.0, 1e-4)
        assert rep.converged
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _expect_raises(exc_type, fn, label):
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} to be raised")


def _test_model_derived_field_on_field_state():
    grid = alouette.Grid(16, 12, 1.0, 1.0, nz=1, lz=1.0)

    # 1. gp_fixture parity against legacy Solver (with an extra 'mu' field present)
    gp = alouette.Model("gp_fixture")
    state = alouette.FieldState(grid)
    state.addField("phi", with_history=True)
    state.addField("c", with_history=True)
    state.addField("mu", with_history=False)

    phi = np.linspace(0.1, 0.9, 12 * 16, dtype=np.float64).reshape((1, 12, 16))
    c = np.linspace(0.2, 0.8, 12 * 16, dtype=np.float64).reshape((1, 12, 16))
    state.setFieldLocal("phi", phi)
    state.setFieldLocal("c", c)
    state.update()

    solver = alouette.Solver(grid, gp, dt=0.01, fft="r2c")
    solver.setField(0, phi)
    solver.setField(1, c)
    expected_mu = gp.derivedField("mu", solver)
    got_mu = gp.derivedField("mu", state, fields=["phi", "c"])
    assert got_mu.shape == (1, 12, 16)
    assert np.array_equal(got_mu, expected_mu)
    del solver

    # 2. previous=True reads the s0 slab instead of mutated s1
    state.setFieldLocal("c", c + 0.15)
    mu_curr = gp.derivedField("mu", state, ["phi", "c"])
    mu_prev = gp.derivedField("mu", state, ["phi", "c"], previous=True)
    assert not np.array_equal(mu_curr, mu_prev)
    assert np.array_equal(mu_prev, expected_mu)

    # 3. Default fields=None when state has exact field count
    exact_state = alouette.FieldState(grid)
    exact_state.addField("phi", with_history=True)
    exact_state.addField("c", with_history=True)
    exact_state.setFieldLocal("phi", phi)
    exact_state.setFieldLocal("c", c)
    assert np.array_equal(gp.derivedField("mu", exact_state), expected_mu)

    # 4. Default fields=None when state carries default model.fieldName(a) + extra
    default_state = alouette.FieldState(grid)
    default_state.addField("u0", with_history=True)
    default_state.addField("u1", with_history=True)
    default_state.addField("extra", with_history=False)
    default_state.setFieldLocal("u0", phi)
    default_state.setFieldLocal("u1", c)
    assert np.array_equal(gp.derivedField("mu", default_state), expected_mu)

    # 5. ThermalPhaseField analytic parity
    th = alouette.ThermalPhaseField(
        alpha_alpha=3.0, alpha_beta=1.0, latent=0.4, melting=1.0, cp=2.0
    )
    th_state = alouette.FieldState(grid)
    th_state.addField("phi", with_history=True)
    th_state.addField("H", with_history=True)
    h_vals = phi * phi * (3.0 - 2.0 * phi)
    enthalpy = 1.5 - 0.4 * h_vals
    th_state.setFieldLocal("phi", phi)
    th_state.setFieldLocal("H", enthalpy)
    got_t = th.derivedField("T", th_state, ["phi", "H"])
    got_alpha = th.derivedField("alpha", th_state, ["phi", "H"])
    expected_t = (enthalpy + 0.4 * h_vals) / 2.0
    expected_alpha = h_vals * 3.0 + (1.0 - h_vals) * 1.0
    assert np.allclose(got_t, expected_t, rtol=1e-14, atol=1e-14)
    assert np.allclose(got_alpha, expected_alpha, rtol=1e-14, atol=1e-14)

    # 6. FissionGas derived field 'h'
    fg = alouette.FissionGas()
    fg_state = alouette.FieldState(grid)
    for name in ("eta_b", "eta_1", "c_g", "c_v"):
        fg_state.addField(name, with_history=True)
    fg_state.setFieldLocal("eta_b", np.full((1, 12, 16), 0.3))
    fg_state.setFieldLocal("eta_1", np.full((1, 12, 16), 0.7))
    fg_state.setFieldLocal("c_g", np.full((1, 12, 16), 0.1))
    fg_state.setFieldLocal("c_v", np.full((1, 12, 16), 0.1))
    got_h = fg.derivedField("h", fg_state, ["eta_b", "eta_1", "c_g", "c_v"])
    assert got_h.shape == (1, 12, 16)
    assert np.all((got_h >= 0.0) & (got_h <= 1.0))

    # 7. Error contracts
    _expect_raises(
        ValueError,
        lambda: gp.derivedField("mu", state),
        "ambiguous FieldState with extra fields and fields=None",
    )
    _expect_raises(
        ValueError,
        lambda: gp.derivedField("mu", state, fields=["phi"]),
        "wrong fields count",
    )
    _expect_raises(
        ValueError,
        lambda: gp.derivedField("mu", state, fields=["phi", "missing"]),
        "unknown field name in fields",
    )
    _expect_raises(
        ValueError,
        lambda: gp.derivedField("mu", state, fields=["phi", "mu"], previous=True),
        "previous=True on history-less field",
    )
    _expect_raises(
        ValueError,
        lambda: gp.derivedField("no_such_derived", state, fields=["phi", "c"]),
        "unknown derived field name",
    )
    _expect_raises(
        TypeError,
        lambda: gp.derivedField("mu", 123),
        "non-Solver/non-FieldState argument",
    )


def _test_coupling_diagnostics_and_rollback():
    grid = alouette.Grid(16, 16, 16.0, 16.0)
    dt = 0.025
    init = alouette.TanhCircleCoefficient(8.0, 8.0, 4.0, 1.2, 1.0, -1.0)

    def _build_coupled():
        state = alouette.FieldState(grid)
        state.addField("phi", with_history=True)
        state.initializeField("phi", init, 0.0)
        ev = alouette.SpectralEvolutionProblem("ch", grid)
        ev.setModel("spinodal_ch", ["phi"])
        ev_p = alouette.Parameters()
        ev_p.setStr("fft", "r2c")
        ev_p.setInt("order", 3)
        ev_p.setInt("correctors", 1)
        ev.setTimeIntegrator("AdamsBashforthMoulton", ev_p)
        hom = alouette.HomogenizationProblem(
            "thermal_hom", grid, alouette.HomogenizationKind.Thermal
        )
        hom.setPhaseField("phi", -1.0, 1.0)
        hom.setScalarMap(alouette.ScalarMap.HInterpolation, 1.0, 5.0)
        hom.setCadence(2)
        hp = alouette.Parameters()
        hp.setInt("max_iter", 500)
        hp.setDouble("eta_tol", 1e-10)
        hom.setSolverParameters(hp)
        coupling = alouette.StaggeredCoupling()
        coupling.addProblem(ev)
        coupling.addProblem(hom)
        coupling.initialize(state)
        return state, ev, hom, coupling

    # Clean 4-step reference.
    cs, ce, ch, cc = _build_coupled()
    for step in range(4):
        rep = cc.execute(cs, step * dt, dt)
        assert rep.converged and rep.failing_problem == ""
        assert cc.lastReport().converged and cc.lastReport().failing_problem == ""

    # Faulted trajectory: accept 0..1, force failure on 2, verify rollback, retry 2..3.
    rs, re, rh, rc = _build_coupled()
    for step in range(2):
        assert rc.execute(rs, step * dt, dt).converged
    snap_curr = rs.fieldSnapshot("phi").copy()
    snap_prev = rs.fieldSnapshot("phi", previous=True).copy()
    snap_k = rh.lastEffectiveTensor().copy()

    bad_hp = alouette.Parameters()
    bad_hp.setInt("max_iter", 1)
    bad_hp.setDouble("eta_tol", 1e-15)
    rh.setSolverParameters(bad_hp)
    fail_rep = rc.execute(rs, 2 * dt, dt)
    assert not fail_rep.converged
    assert fail_rep.failing_problem == "thermal_hom"
    assert math.isclose(fail_rep.tolerance, 1e-15, rel_tol=0.0, abs_tol=1e-20)
    assert fail_rep.residual > 1e-15 and fail_rep.iterations >= 1
    assert not rc.lastReport().converged
    assert rc.lastReport().failing_problem == "thermal_hom"
    assert np.array_equal(rs.fieldSnapshot("phi"), snap_curr)
    assert np.array_equal(rs.fieldSnapshot("phi", previous=True), snap_prev)
    assert np.array_equal(rh.lastEffectiveTensor(), snap_k)

    good_hp = alouette.Parameters()
    good_hp.setInt("max_iter", 500)
    good_hp.setDouble("eta_tol", 1e-10)
    rh.setSolverParameters(good_hp)
    for step in range(2, 4):
        rep = rc.execute(rs, step * dt, dt)
        assert rep.converged and rep.failing_problem == ""

    assert np.array_equal(rs.fieldSnapshot("phi"), cs.fieldSnapshot("phi"))
    assert np.array_equal(
        rs.fieldSnapshot("phi", previous=True),
        cs.fieldSnapshot("phi", previous=True),
    )
    assert np.allclose(rh.lastEffectiveTensor(), ch.lastEffectiveTensor(), rtol=0.0, atol=1e-14)
    assert math.isclose(re.lyapunov(), ce.lyapunov(), rel_tol=0.0, abs_tol=1e-14)

    # Forced PicardCoupling max_iters=1 refusal.
    ps, pe, ph, _ = _build_coupled()
    picard = alouette.PicardCoupling(max_iters=1, rtol=1e-12)
    picard.addProblem(pe)
    picard.addProblem(ph)
    picard.initialize(ps)
    _expect_raises(
        RuntimeError,
        lambda: picard.execute(ps, 0.0, dt),
        "Picard max_iters=1 refusal",
    )
    last = picard.lastReport()
    assert not last.converged
    assert last.iterations == 1
    assert math.isclose(last.tolerance, 1e-12, rel_tol=0.0, abs_tol=1e-20)
    assert last.residual >= 1e-12
    assert last.failing_problem == "PicardCoupling"


def _test_restart_completeness():
    tmpdir = tempfile.mkdtemp(prefix="alouette_py_p52_")
    try:
        grid = alouette.Grid(16, 16, 16.0, 16.0)
        dt = 0.025
        # 1. FieldState v2 metadata.
        state = alouette.FieldState(grid)
        state.addField("phi", with_history=True)
        state.initializeField("phi", alouette.ConstantCoefficient(0.25), 0.0)
        v2_path = os.path.join(tmpdir, "v2_state.h5")
        alouette.saveFieldStateH5(v2_path, state, 0.5, dt)
        state2 = alouette.FieldState(grid)
        state2.addField("phi", with_history=True)
        info = alouette.loadFieldStateH5(v2_path, state2)
        assert info.format_version == 2
        assert info.cell_centered is False
        assert info.x_origin == 0.0 and info.y_origin == 0.0 and info.z_origin == 0.0
        assert info.abm_hist_len == 0 and info.abm_hist_fields == 0

        # 2. Assembled ABM saveStateCheckpoint / loadStateCheckpoint round-trip.
        def _make_abm(order):
            sys = alouette.EquationSystem("py_p52_abm")
            sys.addField("u", alouette.FieldLayout.Conserved)
            sys.addEquation(
                alouette.Equation("u").add(alouette.selfDiffusion(0.4))
            )
            model = alouette.assembleSpectral(sys)
            prob = alouette.SpectralEvolutionProblem("py_abm", grid)
            prob.setModel(model, ["u"])
            ip = alouette.Parameters()
            ip.setStr("fft", "r2c")
            ip.setInt("order", order)
            ip.setInt("correctors", 1)
            prob.setTimeIntegrator("AdamsBashforthMoulton", ip)
            st = alouette.FieldState(grid)
            st.addField("u", with_history=True)
            st.initializeField(
                "u",
                alouette.SineCoefficient(0.3, 0.05, 2.0 * math.pi / 16.0, 2.0 * math.pi / 16.0),
                0.0,
            )
            prob.initialize(st)
            return prob, st

        ref_p, ref_s = _make_abm(3)
        t = 0.0
        for _ in range(3):
            ref_p.solve(ref_s, t, dt)
            t += dt
            ref_s.update()
        abm_path = os.path.join(tmpdir, "abm_v2.h5")
        ref_p.saveStateCheckpoint(abm_path, ref_s)

        bad_p, bad_s = _make_abm(2)
        _expect_raises(
            Exception,
            lambda: bad_p.loadStateCheckpoint(abm_path, bad_s),
            "ABM order mismatch refusal",
        )

        res_p, res_s = _make_abm(3)
        res_p.loadStateCheckpoint(abm_path, res_s)
        for _ in range(2):
            ref_p.solve(ref_s, t, dt)
            res_p.solve(res_s, t, dt)
            t += dt
            ref_s.update()
            res_s.update()
        assert np.allclose(
            res_s.fieldSnapshot("u"), ref_s.fieldSnapshot("u"), rtol=0.0, atol=1e-12
        )

        # 3. HomogenizationProblem stepCount / setStepCount.
        hom = alouette.HomogenizationProblem(
            "hom_sc", grid, alouette.HomogenizationKind.Thermal
        )
        assert hom.stepCount() == 0
        hom.setStepCount(2)
        assert hom.stepCount() == 2
        _expect_raises(ValueError, lambda: hom.setStepCount(-1), "negative stepCount")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def main():
    with alouette.session():
        _test_parameters()
        _test_scalar_expr()
        _test_field_state_round_trip()
        _test_spectral_and_homogenization_coupling()
        _test_boundary_and_steady_coupling()
        _test_field_state_h5_round_trip()
        _test_compile_physics_jit_cache_hit()
        _test_model_derived_field_on_field_state()
        _test_coupling_diagnostics_and_rollback()
        _test_restart_completeness()
    print("test_problems_api: PASS")


if __name__ == "__main__":
    main()
