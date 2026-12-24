# SPDX-License-Identifier: GPL-3.0-or-later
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
    p.set_double("kappa", 0.02)
    p.set_int("max_iter", 200)
    p.set_bool("use_anderson", True)
    p.set_str("fft", "r2c")

    assert p.has("kappa")
    assert not p.has("missing")
    assert math.isclose(p.get_double("kappa"), 0.02, rel_tol=0.0, abs_tol=1e-15)
    assert p.get_int("max_iter") == 200
    assert p.get_bool("use_anderson") is True
    assert p.get_str("fft") == "r2c"
    assert p.keys() == ["fft", "kappa", "max_iter", "use_anderson"]

    p.apply_override("solver.rtol", "1e-8")
    assert math.isclose(
        p.get_parameters("solver").get_double("rtol"),
        1e-8,
        rel_tol=0.0,
        abs_tol=1e-16,
    )

    text = p.to_json_string()
    p2 = alouette.Parameters.from_json_string(text)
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
    state.register_field("u", with_history=True)
    assert state.has_field("u")
    assert state.has_history("u")
    assert state.field_names() == ["u"]

    arr = np.arange(1 * 12 * 16, dtype=np.float64).reshape((1, 12, 16))
    state.set_field_local("u", arr)
    snap = state.field_snapshot("u")
    assert snap.shape == (1, 12, 16)
    assert np.array_equal(snap, arr)

    state.copy_current_to_previous("u")
    prev = state.field_snapshot("u", previous=True)
    assert np.array_equal(prev, arr)

    arr2 = arr + 5.0
    state.set_field_local("u", arr2)
    assert np.array_equal(state.field_snapshot("u"), arr2)
    state.revert()
    assert np.array_equal(state.field_snapshot("u"), arr)

    state.set_field_local("u", arr2)
    state.update()
    assert np.array_equal(state.field_snapshot("u", previous=True), arr2)
    state.check_finite()


def _test_spectral_and_homogenization_coupling():
    grid = alouette.Grid(16, 16, 1.0, 1.0)
    state = alouette.FieldState(grid)
    state.add_field("c", with_history=True)
    init_c = alouette.SineCoefficient(0.5, 0.05, 2.0 * math.pi, 2.0 * math.pi)
    state.initialize_field("c", init_c, 0.0)

    ev = alouette.SpectralEvolutionProblem("ch", grid)
    ev.set_model("spinodal_ch", ["c"])
    ev_params = alouette.Parameters()
    ev_params.set_str("fft", "r2c")
    ev.set_time_integrator("StabilizedSemiImplicit", ev_params)

    hom = alouette.HomogenizationProblem(
        "hom_k", grid, alouette.HomogenizationKind.Thermal
    )
    hom.set_phase_field("c", 0.0, 1.0)
    hom.set_scalar_map(alouette.ScalarMap.HInterpolation, 1.0, 2.0)

    coupling = alouette.StaggeredCoupling()
    coupling.add_problem(ev)
    coupling.add_problem(hom)
    coupling.initialize(state)
    report = coupling.execute(state, 0.0, 1e-4)

    assert report.converged
    assert math.isfinite(ev.lyapunov())
    k_eff = hom.last_effective_tensor()
    assert k_eff.shape == (3, 3)
    assert 1.0 < k_eff[0, 0] < 2.0
    assert 1.0 < k_eff[1, 1] < 2.0


def _test_boundary_and_steady_coupling():
    bgrid = alouette.BoundaryGrid(16, 16, 1.0, 1.0)
    state = alouette.FieldState(bgrid)
    state.add_field("u", with_history=True)
    state.add_field("T", with_history=True)
    state.initialize_field("u", alouette.ConstantCoefficient(1.0), 0.0)
    state.initialize_field("T", alouette.ConstantCoefficient(0.0), 0.0)

    b_ev = alouette.BoundaryEvolutionProblem("diff", bgrid, "u")
    b_ev.set_diffusivity(0.5)
    b_ev.add_boundary_condition(
        alouette.BoundaryCondition.insulated(alouette.BoundarySide.All)
    )

    steady = alouette.SteadyConductionProblem("cond", bgrid, "T")
    steady.set_conductivity(alouette.ConstantCoefficient(2.0))
    steady.add_boundary_condition(
        alouette.BoundaryCondition.dirichlet(alouette.BoundarySide.XMin, 300.0)
    )
    steady.add_boundary_condition(
        alouette.BoundaryCondition.dirichlet(alouette.BoundarySide.XMax, 400.0)
    )
    steady.add_boundary_condition(
        alouette.BoundaryCondition.insulated(alouette.BoundarySide.YBoth)
    )

    coupling = alouette.StaggeredCoupling()
    coupling.add_problem(b_ev)
    coupling.add_problem(steady)
    coupling.initialize(state)
    report = coupling.execute(state, 0.0, 0.01)

    assert report.converged
    t_arr = state.field_snapshot("T")[0]
    x_centers = np.array([bgrid.x_center(i) for i in range(bgrid.nx())])
    expected_row = 300.0 + 100.0 * x_centers
    assert np.allclose(t_arr, expected_row[None, :], rtol=1e-6, atol=1e-6)


def _test_field_state_h5_round_trip():
    tmpdir = tempfile.mkdtemp(prefix="alouette_py_h5_")
    try:
        path = os.path.join(tmpdir, "state.h5")
        grid = alouette.Grid(8, 8, 1.0, 1.0)
        state = alouette.FieldState(grid)
        state.add_field("phi", with_history=True)
        arr_curr = np.linspace(0.0, 1.0, 64, dtype=np.float64).reshape((1, 8, 8))
        arr_prev = arr_curr * 0.5
        state.set_field_local("phi", arr_curr, previous=False)
        state.set_field_local("phi", arr_prev, previous=True)

        metrics = alouette.Parameters()
        metrics.set_double("energy", 3.25)
        alouette.save_field_state_h5(path, state, 1.5, 0.1, metrics)

        state2 = alouette.FieldState(grid)
        state2.add_field("phi", with_history=True)
        info = alouette.load_field_state_h5(path, state2)

        assert math.isclose(info.time, 1.5, rel_tol=0.0, abs_tol=1e-15)
        assert math.isclose(info.dt, 0.1, rel_tol=0.0, abs_tol=1e-15)
        assert info.field_names == ["phi"]
        assert math.isclose(
            info.metrics.get_double("energy"), 3.25, rel_tol=0.0, abs_tol=1e-15
        )
        assert np.array_equal(state2.field_snapshot("phi"), arr_curr)
        assert np.array_equal(
            state2.field_snapshot("phi", previous=True), arr_prev
        )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _test_compile_physics_jit_cache_hit():
    tmpdir = tempfile.mkdtemp(prefix="alouette_py_jit_")
    try:
        spec_a = json.dumps(
            {
                "schema_version": 2,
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
                "schema_version": 2,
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
        key_a = alouette.compute_physics_cache_key(spec_a)
        key_b = alouette.compute_physics_cache_key(spec_b)
        assert len(key_a) == 32 and key_a == key_b

        m1 = alouette.compile_physics(spec_a, cache_dir=tmpdir)
        assert m1.name() == "py_jit_probe"
        cached_files_1 = sorted(os.listdir(tmpdir))
        assert len(cached_files_1) == 1

        overrides = alouette.Parameters()
        overrides.set_double("kappa", 0.07)
        m2 = alouette.compile_physics(spec_b, overrides=overrides, cache_dir=tmpdir)
        assert m2.name() == "py_jit_probe"
        cached_files_2 = sorted(os.listdir(tmpdir))
        assert cached_files_2 == cached_files_1

        # Verify model loaded from JIT cache works directly in SpectralEvolutionProblem
        grid = alouette.Grid(8, 8, 1.0, 1.0)
        state = alouette.FieldState(grid)
        state.add_field("phi", with_history=True)
        state.initialize_field("phi", alouette.ConstantCoefficient(0.3), 0.0)
        prob = alouette.SpectralEvolutionProblem("jit_ev", grid)
        prob.set_model(m2, ["phi"])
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
    state.add_field("phi", with_history=True)
    state.add_field("c", with_history=True)
    state.add_field("mu", with_history=False)

    phi = np.linspace(0.1, 0.9, 12 * 16, dtype=np.float64).reshape((1, 12, 16))
    c = np.linspace(0.2, 0.8, 12 * 16, dtype=np.float64).reshape((1, 12, 16))
    state.set_field_local("phi", phi)
    state.set_field_local("c", c)
    state.update()

    solver = alouette.Solver(grid, gp, dt=0.01, fft="r2c")
    solver.set_field(0, phi)
    solver.set_field(1, c)
    expected_mu = gp.derived_field("mu", solver)
    got_mu = gp.derived_field("mu", state, fields=["phi", "c"])
    assert got_mu.shape == (1, 12, 16)
    assert np.array_equal(got_mu, expected_mu)
    del solver

    # 2. previous=True reads the s0 slab instead of mutated s1
    state.set_field_local("c", c + 0.15)
    mu_curr = gp.derived_field("mu", state, ["phi", "c"])
    mu_prev = gp.derived_field("mu", state, ["phi", "c"], previous=True)
    assert not np.array_equal(mu_curr, mu_prev)
    assert np.array_equal(mu_prev, expected_mu)

    # 3. Default fields=None when state has exact field count
    exact_state = alouette.FieldState(grid)
    exact_state.add_field("phi", with_history=True)
    exact_state.add_field("c", with_history=True)
    exact_state.set_field_local("phi", phi)
    exact_state.set_field_local("c", c)
    assert np.array_equal(gp.derived_field("mu", exact_state), expected_mu)

    # 4. Default fields=None when state carries default model.field_name(a) + extra
    default_state = alouette.FieldState(grid)
    default_state.add_field("u0", with_history=True)
    default_state.add_field("u1", with_history=True)
    default_state.add_field("extra", with_history=False)
    default_state.set_field_local("u0", phi)
    default_state.set_field_local("u1", c)
    assert np.array_equal(gp.derived_field("mu", default_state), expected_mu)

    # 5. ThermalPhaseField analytic parity
    th = alouette.ThermalPhaseField(
        alpha_alpha=3.0, alpha_beta=1.0, latent=0.4, melting=1.0, cp=2.0
    )
    th_state = alouette.FieldState(grid)
    th_state.add_field("phi", with_history=True)
    th_state.add_field("H", with_history=True)
    h_vals = phi * phi * (3.0 - 2.0 * phi)
    enthalpy = 1.5 - 0.4 * h_vals
    th_state.set_field_local("phi", phi)
    th_state.set_field_local("H", enthalpy)
    got_t = th.derived_field("T", th_state, ["phi", "H"])
    got_alpha = th.derived_field("alpha", th_state, ["phi", "H"])
    expected_t = (enthalpy + 0.4 * h_vals) / 2.0
    expected_alpha = h_vals * 3.0 + (1.0 - h_vals) * 1.0
    assert np.allclose(got_t, expected_t, rtol=1e-14, atol=1e-14)
    assert np.allclose(got_alpha, expected_alpha, rtol=1e-14, atol=1e-14)

    # 6. FissionGas derived field 'h'
    fg = alouette.FissionGas()
    fg_state = alouette.FieldState(grid)
    for name in ("eta_b", "eta_1", "c_g", "c_v"):
        fg_state.add_field(name, with_history=True)
    fg_state.set_field_local("eta_b", np.full((1, 12, 16), 0.3))
    fg_state.set_field_local("eta_1", np.full((1, 12, 16), 0.7))
    fg_state.set_field_local("c_g", np.full((1, 12, 16), 0.1))
    fg_state.set_field_local("c_v", np.full((1, 12, 16), 0.1))
    got_h = fg.derived_field("h", fg_state, ["eta_b", "eta_1", "c_g", "c_v"])
    assert got_h.shape == (1, 12, 16)
    assert np.all((got_h >= 0.0) & (got_h <= 1.0))

    # 7. Error contracts
    _expect_raises(
        ValueError,
        lambda: gp.derived_field("mu", state),
        "ambiguous FieldState with extra fields and fields=None",
    )
    _expect_raises(
        ValueError,
        lambda: gp.derived_field("mu", state, fields=["phi"]),
        "wrong fields count",
    )
    _expect_raises(
        ValueError,
        lambda: gp.derived_field("mu", state, fields=["phi", "missing"]),
        "unknown field name in fields",
    )
    _expect_raises(
        ValueError,
        lambda: gp.derived_field("mu", state, fields=["phi", "mu"], previous=True),
        "previous=True on history-less field",
    )
    _expect_raises(
        ValueError,
        lambda: gp.derived_field("no_such_derived", state, fields=["phi", "c"]),
        "unknown derived field name",
    )
    _expect_raises(
        TypeError,
        lambda: gp.derived_field("mu", 123),
        "non-Solver/non-FieldState argument",
    )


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
    print("test_problems_api: PASS")


if __name__ == "__main__":
    main()
