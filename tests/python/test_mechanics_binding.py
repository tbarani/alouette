# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""
\\file test_mechanics_binding.py
\\brief Tests for M5/M6 mechanics and composite Python bindings.
\\author Tommaso Barani
"""
import math

import numpy as np

import alouette


def _expected_isotropic_c(lam, mu):
    c = np.zeros((6, 6), dtype=np.float64)
    c[0, 0] = c[1, 1] = c[2, 2] = lam + 2.0 * mu
    c[0, 1] = c[0, 2] = c[1, 0] = c[1, 2] = c[2, 0] = c[2, 1] = lam
    c[3, 3] = c[4, 4] = c[5, 5] = 2.0 * mu
    return c


def _test_isotropic_law():
    lam_val, mu_val = 2.5, 1.75
    lam = np.full((1, 8, 8), lam_val, dtype=np.float64)
    mu = np.full((1, 8, 8), mu_val, dtype=np.float64)
    law = alouette.IsotropicLaw(lam, mu)
    assert law.supports_execution("host")
    assert law.supports_tangent()

    eps_vec = [0.01, -0.02, 0.0, 0.03, -0.01, 0.005]
    strain = [np.full((1, 8, 8), e, dtype=np.float64) for e in eps_vec]
    c_expected = _expected_isotropic_c(lam_val, mu_val)
    sig_expected = c_expected @ np.array(eps_vec)

    sigma = law.stress(strain)
    assert len(sigma) == 6
    for i in range(6):
        assert np.allclose(sigma[i], sig_expected[i], rtol=1e-13, atol=1e-13)

    sigma2, tangent = law.stress_and_tangent(strain)
    assert tangent.shape == (36, 1, 8, 8)
    for i in range(6):
        assert np.allclose(sigma2[i], sig_expected[i], rtol=1e-13, atol=1e-13)
    assert np.allclose(tangent[:, 0, 0, 0].reshape((6, 6)), c_expected, rtol=1e-14, atol=1e-14)


def _test_mechanics_cell_homogeneous():
    lam_val, mu_val = 3.0, 1.5
    c0 = _expected_isotropic_c(lam_val, mu_val)

    # 3D homogeneous cell: full 6x6 C_eff == C0
    grid3 = alouette.Grid(8, 8, 1.0, 1.0, nz=8, lz=1.0)
    lam3 = np.full((8, 8, 8), lam_val, dtype=np.float64)
    mu3 = np.full((8, 8, 8), mu_val, dtype=np.float64)
    cell3 = alouette.MechanicsCell(grid3, lam3, mu3)
    assert cell3.d() == 3
    c_eff3 = cell3.effective_stiffness(max_iter=200, eta_tol=1e-10)
    assert c_eff3.shape == (6, 6)
    assert np.allclose(c_eff3, c0, rtol=1e-10, atol=1e-10)

    # Same via explicit IsotropicLaw + solve_newton
    law3 = alouette.IsotropicLaw(lam3, mu3)
    cell_law = alouette.MechanicsCell(grid3, law3, lam_val, mu_val)
    cell_law.set_applied_strain([0.01, 0.0, 0.0, 0.02, 0.0, 0.0])
    assert cell_law.solve_newton(max_iter=20, eta_tol=1e-10)
    expected_s = c0 @ np.array([0.01, 0.0, 0.0, 0.02, 0.0, 0.0])
    for i in range(6):
        assert math.isclose(cell_law.mean_stress(i), expected_s[i], rel_tol=1e-10, abs_tol=1e-10)
    assert math.isclose(cell_law.mean_strain(0), 0.01, rel_tol=1e-10, abs_tol=1e-10)
    assert math.isclose(cell_law.mean_strain(3), 0.02, rel_tol=1e-10, abs_tol=1e-10)

    # 2D homogeneous cell: column 2 (eps_zz) stays zero; all other columns match C0
    grid2 = alouette.Grid(8, 8, 1.0, 1.0)
    lam2 = np.full((1, 8, 8), lam_val, dtype=np.float64)
    mu2 = np.full((1, 8, 8), mu_val, dtype=np.float64)
    cell2 = alouette.MechanicsCell(grid2, lam2, mu2)
    assert cell2.d() == 2
    c_eff2 = cell2.effective_stiffness(max_iter=200, eta_tol=1e-10)
    assert np.allclose(c_eff2[:, 2], 0.0, atol=1e-15)
    for col in [0, 1, 3, 4, 5]:
        assert np.allclose(c_eff2[:, col], c0[:, col], rtol=1e-10, atol=1e-10)


def _test_phase_field_map_and_laminate_parity():
    nx, ny = 16, 16
    grid = alouette.Grid(nx, ny, 1.0, 1.0)
    pf_map = alouette.PhaseFieldMap(grid, 0.0, 1.0)

    x = (np.arange(nx, dtype=np.float64) / nx)[None, :]
    phi = 0.5 * (1.0 - np.tanh((x - 0.5) / 0.08))
    phi3 = np.broadcast_to(phi[None, :, :], (1, ny, nx)).copy()

    geom = pf_map.compute(phi3)
    assert geom.band_voxels > 0
    f2 = geom.f2_snapshot()
    assert f2.shape == (1, ny, nx)
    assert np.all((f2 >= 0.0) & (f2 <= 1.0))

    # ScalarMap rules agree on pure phases and respect Voigt >= Reuss everywhere
    k_voigt = pf_map.scalar_property(geom, alouette.ScalarMap.VoigtMixture, 1.0, 5.0)
    k_reuss = pf_map.scalar_property(geom, alouette.ScalarMap.ReussMixture, 1.0, 5.0)
    k_h = pf_map.scalar_property(geom, alouette.ScalarMap.HInterpolation, 1.0, 5.0)
    k_thr = pf_map.scalar_property(geom, alouette.ScalarMap.Threshold, 1.0, 5.0)
    assert np.all(k_voigt + 1e-12 >= k_reuss)
    assert np.all((k_h >= 1.0 - 1e-12) & (k_h <= 5.0 + 1e-12))
    assert np.all((k_thr == 1.0) | (k_thr == 5.0))

    # LaminateLaw parity when both phases share identical moduli
    lam_val, mu_val = 2.0, 1.2
    c0 = _expected_isotropic_c(lam_val, mu_val)
    lam_same = alouette.LaminateLaw(geom, lam_val, mu_val, lam_val, mu_val)
    assert math.isclose(lam_same.stiffness_ratio(), 1.0, rel_tol=1e-14, abs_tol=1e-14)
    assert lam_same.band_voxels() == geom.band_voxels

    cell = alouette.MechanicsCell(grid, lam_same, lam_val, mu_val)
    c_eff = cell.effective_stiffness(max_iter=200, eta_tol=1e-10)
    for col in [0, 1, 3, 4, 5]:
        assert np.allclose(c_eff[:, col], c0[:, col], rtol=1e-10, atol=1e-10)

    # Non-trivial two-phase laminate stays bounded in stiffness ratio
    lam_mix = alouette.LaminateLaw(geom, 1.0, 0.5, 4.0, 2.0)
    assert lam_mix.stiffness_ratio() > 1.0
    eps = [np.full((1, ny, nx), 0.01 if i == 0 else 0.0, dtype=np.float64) for i in range(6)]
    sig_mix, tang_mix = lam_mix.stress_and_tangent(eps)
    assert len(sig_mix) == 6
    assert tang_mix.shape == (36, 1, ny, nx)


def main():
    with alouette.session():
        _test_isotropic_law()
        _test_mechanics_cell_homogeneous()
        _test_phase_field_map_and_laminate_parity()
    print("test_mechanics_binding: PASS")


if __name__ == "__main__":
    main()
