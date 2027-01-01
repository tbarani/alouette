# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Tommaso Barani
"""P2 Python tests for dealiasingPolicy, spectralDiagnostics, and thin-interface ThermalPhaseField."""

import math
import numpy as np
import alouette


def test_dealiasing_policies_and_alias_elimination():
    n = 24
    two_pi = 2.0 * math.pi
    grid = alouette.Grid(n, n, two_pi, two_pi)
    model = alouette.Model("spinodal_ch")
    M = 1.0
    kappa = 0.125
    S = 2.0
    dt = 1e-5
    x = np.arange(n) * (two_pi / n)
    ic = np.cos(7.0 * x)[None, None, :] * np.ones((1, n, n))

    def run_policy(policy):
        solver = alouette.Solver(grid, model, dt, scheme="stabilized")
        solver.setDealiasingPolicy(policy)
        assert solver.dealiasingPolicy() == policy
        solver.setField(0, ic)
        solver.step()
        u = solver.gather(0)
        if u is None:
            return None
        spec = np.fft.rfft(u[0, 0, :])
        a3 = 2.0 * spec[3].real / n
        a7 = 2.0 * spec[7].real / n
        return a3, a7

    # Default policy is two_thirds.
    s_default = alouette.Solver(grid, model, dt, scheme="stabilized")
    assert s_default.dealiasingPolicy() == "two_thirds"
    try:
        s_default.setDealiasingPolicy("bogus_filter")
        raise AssertionError("expected ValueError for invalid dealiasingPolicy")
    except ValueError:
        pass

    res_23 = run_policy("two_thirds")
    res_pad = run_policy("padded")
    if res_23 is not None:
        a3_23, _ = res_23
        a3_pad, a7_pad = res_pad
        expected_a3 = -0.25 * 9.0 * dt / (1.0 + dt * (S + M * kappa * 81.0))
        expected_a7 = ((1.0 + S * dt) + dt * (M * 49.0 * 0.25)) / (
            1.0 + dt * (S + M * kappa * 49.0 * 49.0)
        )
        assert abs(a3_23 - expected_a3) / abs(expected_a3) < 1e-9
        assert abs(a3_pad) < 1e-13
        assert abs(a7_pad - expected_a7) < 1e-12

    # HalfBand removes mode 7 completely and retains mode 5 exactly.
    ic5 = np.cos(5.0 * x)[None, None, :] * np.ones((1, n, n))
    s_hb = alouette.Solver(grid, model, dt, scheme="stabilized")
    s_hb.setDealiasingPolicy("half_band")
    assert s_hb.dealiasingPolicy() == "half_band"
    s_hb.setField(0, ic5)
    s_hb.step()
    u5 = s_hb.gather(0)
    if u5 is not None:
        spec5 = np.fft.rfft(u5[0, 0, :])
        expected_a5 = ((1.0 + S * dt) + dt * (M * 25.0 * 0.25)) / (
            1.0 + dt * (S + M * kappa * 25.0 * 25.0)
        )
        assert abs(2.0 * spec5[5].real / n - expected_a5) < 1e-12
        for m in range(1, n // 2):
            if m != 5:
                assert abs(2.0 * spec5[m].real / n) < 1e-13


def test_spectral_diagnostics():
    n = 32
    two_pi = 2.0 * math.pi
    grid = alouette.Grid(n, n, two_pi, two_pi)
    model = alouette.Model("spinodal_ch")
    solver = alouette.Solver(grid, model, 1e-5, scheme="stabilized")
    x = np.arange(n) * (two_pi / n)
    solver.setField(0, np.cos(3.0 * x)[None, None, :] * np.ones((1, n, n)))
    diag = solver.spectralDiagnostics(0)
    expected_keys = {
        "total_energy",
        "ac_energy",
        "tail_energy",
        "cubic_tail_energy",
        "nyquist_energy",
        "tail_ratio",
        "cubic_tail_ratio",
        "nyquist_ratio",
        "max_tail_amplitude",
        "finite",
    }
    assert set(diag.keys()) == expected_keys
    assert diag["finite"] is True
    assert abs(diag["ac_energy"] - 0.5) < 1e-12
    assert diag["tail_ratio"] < 1e-13


def test_thermal_thin_interface_helpers():
    c_cubic = alouette.ThermalPhaseField.thinInterfaceConstant(1.0, "cubic")
    c_quintic = alouette.ThermalPhaseField.thinInterfaceConstant(1.0, "quintic")
    assert abs(c_cubic - 19.0 / 60.0) < 1e-12
    assert abs(c_quintic - 209.0 / 840.0) < 1e-12

    l_star = alouette.ThermalPhaseField.thinInterfaceMobility(
        alpha_alpha=0.1,
        alpha_beta=1.0,
        latent=1.0,
        melting=1.0,
        cp=1.0,
        W=2.0,
        kappa=0.04,
        interpolation="quintic",
    )
    model = alouette.ThermalPhaseField(
        alpha_alpha=0.1,
        alpha_beta=1.0,
        latent=1.0,
        melting=1.0,
        cp=1.0,
        W=2.0,
        kappa=0.04,
        L_phi=l_star,
        interpolation="quintic",
    )
    assert abs(model.interfaceWidth() - 0.2) < 1e-12
    assert abs(model.effectiveKineticCoeff()) < 1e-12
    try:
        alouette.ThermalPhaseField(interpolation="invalid")
        raise AssertionError("expected ValueError for invalid interpolation")
    except ValueError:
        pass


def main():
    alouette.init()
    test_dealiasing_policies_and_alias_elimination()
    test_spectral_diagnostics()
    test_thermal_thin_interface_helpers()
    print("PASS: test_python_p2_spectral")


if __name__ == "__main__":
    main()
