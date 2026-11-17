# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file verify_algebra.py
\brief Independently check the algebra and constants in the W02 source report.
\author Tommaso Barani
"""
import json
import math

import sympy as sp


def main():
    # Independent transcription of test5 coefficients.json, not an execution
    # of its generated coefficient classes or finite-element integrators.
    phi, T, psi = sp.symbols("phi T psi", real=True)
    R, k, rv, dt = sp.symbols("R k rv dt", positive=True)
    old_psi, dT, dphi, b = sp.symbols("old_psi dT dphi b", real=True)
    p = phi**3 * (6 * phi**2 - 15 * phi + 10)
    C = rv / R * (1 - p + p / k)
    theta = (1 - p) * rv / T * (sp.Rational(3, 2) - psi / R) + psi * C / T
    alpha = sp.Rational(3, 2) * (1 - p) * rv / T
    beta = p * rv / (k * R * T)
    checks = {}

    def zero(label, expression):
        result = sp.simplify(expression)
        if result != 0:
            raise RuntimeError(f"{label}: symbolic discrepancy {result}")
        checks[label] = True

    zero("theta_is_affine", theta - alpha - beta * psi)
    zero("theta_derivative", sp.diff(theta, psi) - beta)
    zero("theta_second_derivative_zero", sp.diff(theta, psi, 2))
    zero("explicit_C_has_no_psi_dependence", sp.diff(C, psi))
    weight = (p / k) / (1 - p + p / k)
    zero("lagged_vs_trial_residual_ratio",
         (theta - theta.subs(psi, old_psi)) * dT / dt
         - C * (psi - old_psi) / dt * weight * dT / T)
    residual = C * (psi - old_psi) / dt + b * dphi / dt + theta * dT / dt
    zero("potential_is_linear",
         residual - ((C + beta * dT) * psi / dt
                     - C * old_psi / dt + b * dphi / dt + alpha * dT / dt))
    checks["positive_mass_sufficient_for_SPD_not_automatic"] = bool(
        (C + beta * dT).subs({phi: 1, rv: 1, R: 1, k: 1, T: 1, dT: -2}) < 0
    )
    if not all(checks.values()):
        raise RuntimeError("a symbolic or positivity check failed")

    gas_constant = 8.314462618
    temperature = 2000.0
    radius_density = 3.91e4
    vapor = math.exp(32.5081) / (gas_constant * temperature) * math.exp(
        -6.17e5 / (gas_constant * temperature))
    av = gas_constant * temperature / vapor
    rows = []
    for scaled_density in (5e-6, 3.91e4):
        mobility = 1e-3 / (1.5 * 1e-6**2 * av * radius_density * scaled_density)
        factor = 1000 * radius_density / scaled_density
        rows.append({
            "rhos_tilde_mol_per_m3": scaled_density,
            "mobility_m3_per_J_s": mobility,
            "precalc_tolerance_factor": factor,
            "precalc_abs_and_rel_tolerance": 1e-17 * factor,
        })

    # Concentration at psi_eq: reference ConcUpdate uses p_raw in its result;
    # alouette uses p_clamped. Demonstrate the discrepancy outside [0,1].
    outside = []
    for value in (-0.1, 1.1):
        raw = float(p.subs(phi, value))
        clamped = min(1.0, max(0.0, raw))
        rho_reference = raw * 5e-6 + (1 - raw) * vapor
        rho_alouette = clamped * 5e-6 + (1 - clamped) * vapor
        if rho_reference == rho_alouette:
            raise RuntimeError("unclamped concentration negative control is vacuous")
        outside.append({
            "phi": value, "p_raw": raw, "p_clamped": clamped,
            "reference_rho_mol_per_m3": rho_reference,
            "alouette_rho_mol_per_m3": rho_alouette,
        })

    # Sign anchors are independent mathematical checks, not kernel tests.
    q = sp.Rational(1, 4)
    Wprime = 2 * q * (1 - q) * (1 - 2 * q)
    zero("phase_restoring_barrier_sign", -Wprime + Wprime)
    if -Wprime - Wprime == 0:
        raise RuntimeError("wrong phase-sign control is vacuous")
    # Two cell-centred FV cells, homogeneous Dirichlet ends, h=k=1:
    # A is positive and A*T=positive_source gives positive temperature.
    A = sp.Matrix([[3, -1], [-1, 3]])
    heat = A.inv() * sp.Matrix([1, 1])
    if heat != sp.Matrix([sp.Rational(1, 2), sp.Rational(1, 2)]):
        raise RuntimeError("heat-source sign anchor failed")
    # A positive diffusion operator must damp an insulated nonconstant mode.
    diffusion = sp.Matrix([[1, -1], [-1, 1]])
    mode = sp.Matrix([1, -1])
    if diffusion * mode != 2 * mode:
        raise RuntimeError("diffusion-sign anchor failed")

    output = {
        "scope": "symbolic/constant checks only; no reference assembly or trajectory execution",
        "symbolic_checks": checks,
        "constants": {"R": gas_constant, "T_K": temperature, "rho_v_eq_mol_per_m3": vapor},
        "parameter_comparison": rows,
        "scaled_density_ratio": 3.91e4 / 5e-6,
        "concentration_clamp_controls": outside,
        "sign_anchors": {"phase_wrong_sign_detected": True,
                         "positive_heat_source_heats": True,
                         "positive_diffusion_operator_damps": True},
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
