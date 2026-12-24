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


def main():
    with alouette.session():
        _test_parameters()
        _test_scalar_expr()
        _test_field_state_round_trip()
        _test_spectral_and_homogenization_coupling()
        _test_boundary_and_steady_coupling()
        _test_field_state_h5_round_trip()
        _test_compile_physics_jit_cache_hit()
    print("test_problems_api: PASS")


if __name__ == "__main__":
    main()
