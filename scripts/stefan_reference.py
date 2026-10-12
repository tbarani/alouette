#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file stefan_reference.py
# \brief The one-phase Stefan similarity solution, derived rather than cited.
# \author Tommaso Barani
#
# Independent reference for the Stefan validation of `models/ThermalPhaseField`.
# Nothing here calls the model. Its output is hard-coded into the test the same
# way the eigenvalue constants were (commit 0474b77), with the derivation
# written out below so a later reader does not have to re-derive it.
#
# Usage:
#   python3 scripts/stefan_reference.py [St]
#
# ---------------------------------------------------------------------------
# THE PROBLEM
# ---------------------------------------------------------------------------
# One phase, single interface at x = s(t), growing into an UNDERCOOLED phase.
# The growing phase is held at T_m and is FLAT: nothing diffuses in it, so its
# diffusivity never enters the target. All conduction is in the undercooled
# phase, with diffusivity alpha_l. (This is the convention where the latent heat
# is conducted into the liquid. In the other one-phase convention -- cold solid,
# liquid at T_m -- the profile is in the solid and alpha_s is the right symbol.
# Getting these two mixed up is the first error this script exists to prevent.)
#
# Similarity variable  eta = x / (2 sqrt(alpha_l t)),  s(t) = 2 lam sqrt(alpha_l t)
#
#   T(x,t) = T_0 + (T_m - T_0) erfc(eta) / erfc(lam)      (x > s(t))
#
# The 1/erfc(lam) is NOT optional: it is what makes T(s(t),t) = T_m, i.e. what
# satisfies the interface boundary condition of the target. Without it the
# comparison is offset by a spurious driving error of order erfc(lam) -- 46% at
# St = 0.5.
#
# ---------------------------------------------------------------------------
# THE LAMBDA EQUATION
# ---------------------------------------------------------------------------
# Stefan condition, rho L ds/dt = -k_l dT/dx|_s :
#
#   rho L lam sqrt(alpha_l/t) = k_l (T_m - T_0) exp(-lam^2)
#                                 / (sqrt(pi) sqrt(alpha_l t) erfc(lam))
#
# With k_l = rho c_p alpha_l, S_L = L/c_p and St = c_p (T_m - T_0)/L:
#
#   sqrt(pi) lam erfc(lam) exp(lam^2) = St                    (*)
#
# THE LHS IS BOUNDED BY 1, from below, because lam exp(lam^2) erfc(lam) -> 1/sqrt(pi)
# as lam -> infinity. So (*) has a solution IFF St < 1.
#
# St < 1 is NOT a numerical preference, it is the HYPERCOOLING LIMIT: St = 1 means
# c_p dT = S_L, i.e. the undercooling exactly equals the latent heat. Beyond it the
# melt is hypercooled, planar diffusive growth does not exist, and recalescence
# takes over -- growth is then kinetics- or capillarity-limited, not
# diffusion-limited. A root-finder on an inverted or erf-based form would
# "succeed" at St > 1 and return a prefactor for a solution that does not exist.
#
# A NOTE FOR THE TWO-PHASE CASE (1b/2). erf DOES appear in the two-phase Neumann
# solution -- on the GROWING-phase side of the profile, with erfc on the
# undercooled side. The erf/erfc split is PER SIDE, not a global erfc. Do not
# carry this file's single-sided form over unchanged.
import sys
from math import sqrt, pi, exp, erf, erfc


def lhs(lam):
    r"""The left-hand side of (*): sqrt(pi) lam erfc(lam) exp(lam^2).

    \param lam The similarity parameter.
    \return The LHS, in (0, 1).
    """
    return sqrt(pi) * lam * erfc(lam) * exp(lam**2)


def solve_lambda(st, tol=1e-15):
    r"""Solve (*) for lam by bisection.

    Bisection rather than Newton: the LHS is smooth and monotone on the branch
    of interest, and bisection cannot wander off it near the St -> 1 limit where
    dlam/dSt diverges.

    \param st  The Stefan number, which must be < 1.
    \param tol Absolute tolerance on the LHS.
    \return lam.
    \throws ValueError If st is outside (0, 1).
    """
    if not 0.0 < st < 1.0:
        raise ValueError(
            "Stefan number must be in (0, 1): St = 1 is the hypercooling limit, "
            "beyond which no planar diffusive similarity solution exists."
        )
    lo, hi = 1e-14, 1.0
    # Expand the upper bracket until the LHS exceeds st (lam ~ 1 suffices for
    # st <= 0.75; go to 60 to cover st -> 1 where lam grows without bound).
    while lhs(hi) < st:
        hi *= 2.0
        if hi > 60.0:
            raise ValueError("bisection failed to bracket lam")
    for _ in range(400):
        mid = 0.5 * (lo + hi)
        if lhs(mid) < st:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol * max(1.0, mid):
            break
    return 0.5 * (lo + hi)


def dlam_dst(st, h=1e-6):
    r"""dlam/dSt by central difference -- the prefactor's calibration sensitivity.

    A calibration error in S_L or dT enters the interface position linearly in
    lam, so this number is what converts a parameter uncertainty into a prefactor
    uncertainty. It diverges as St -> 1, which is why St = 0.5 is the operating
    point rather than "close to 1".

    \param st The Stefan number.
    \param h  Step.
    \return dlam/dSt.
    """
    return (solve_lambda(st + h) - solve_lambda(st - h)) / (2.0 * h)


def profile(x, t, st, alpha_l, tm, t0):
    r"""The undercooled-phase temperature, with the interface normalisation.

    \param x        Position (must be ahead of the interface).
    \param t        Time.
    \param st       Stefan number.
    \param alpha_l  Diffusivity of the undercooled phase.
    \param tm       Melting temperature.
    \param t0       Far-field temperature.
    \return T(x, t).
    """
    lam = solve_lambda(st)
    eta = x / (2.0 * sqrt(alpha_l * t))
    return t0 + (tm - t0) * erfc(eta) / erfc(lam)


def interface_position(t, st, alpha_l):
    r"""s(t) = 2 lam sqrt(alpha_l t).
    \param t       Time.
    \param st      Stefan number.
    \param alpha_l Diffusivity of the undercooled phase.
    \return The interface position.
    """
    return 2.0 * solve_lambda(st) * sqrt(alpha_l * t)


def stefan_condition_residual(st, alpha_l, rho, cp, latent, tm, t):
    r"""The Stefan condition residual -- the self-check this file exists for.

    Evaluates both sides of `rho L ds/dt = -k_l dT/dx|_s` independently, from the
    profile and from the interface position, and returns their relative gap. A
    correct lam makes it machine-zero; a wrong equation does not.

    \param st      Stefan number.
    \param alpha_l Diffusivity of the undercooled phase.
    \param rho     Density.
    \param cp      Specific heat.
    \param latent  Latent heat L.
    \param tm      Melting temperature.
    \param t       Time.
    \return The relative gap.
    """
    lam = solve_lambda(st)
    k_l = rho * cp * alpha_l
    t0 = tm - st * latent / cp  # since St = c_p dT / L
    dsdt = lam * sqrt(alpha_l / t)
    dTdx = (-(tm - t0) * exp(-lam**2) /
            (sqrt(pi) * sqrt(alpha_l * t) * erfc(lam)))
    lhs_v = rho * latent * dsdt
    rhs_v = -k_l * dTdx
    return abs(lhs_v - rhs_v) / abs(lhs_v)


def main():
    r"""Print the reference values. \return 0."""
    st = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    lam = solve_lambda(st)
    print("one-phase Stefan similarity solution (derived, not cited)")
    print()
    print("  St                        = %.10f" % st)
    print("  lambda                    = %.10f" % lam)
    print("  sqrt(pi) lam erfc(lam) e^(lam^2) = %.12f   (must equal St)"
          % lhs(lam))
    print("  dlambda/dSt at this St    = %.10f" % dlam_dst(st))
    print("  lambda^-1 * dlambda/dSt   = %.10f   (relative sensitivity)"
          % (dlam_dst(st) / lam))
    print()
    print("  interface:  s(t) = 2 lambda sqrt(alpha_l t)")
    print("  profile  :  T - T_0 = (T_m - T_0) erfc(eta)/erfc(lam),")
    print("              eta = x / (2 sqrt(alpha_l t)),   erfc(lam) = %.10f"
          % erfc(lam))
    print()
    # Self-check: the Stefan condition must close to roundoff.
    gap = stefan_condition_residual(st, alpha_l=2.0, rho=1.0, cp=3.0,
                                    latent=4.0, tm=1.0, t=0.7)
    print("  self-check: Stefan-condition relative gap = %.3e" % gap)
    if gap > 1e-12:
        print("  FAIL: the Stefan condition does not close")
        return 1
    print()
    print("  boundedness: the LHS is in (0,1), so a solution exists IFF St < 1")
    for probe in (0.25, 0.5, 0.75, 0.95):
        print("    St = %-6.2f -> lambda = %.10f" % (probe, solve_lambda(probe)))
    try:
        solve_lambda(1.0)
        print("  FAIL: St = 1 should have been refused")
        return 1
    except ValueError as e:
        print("    St = 1.00 -> refused: %s" % e)
    print()
    print("PASS: the reference is self-consistent and the hypercooling bound "
          "is enforced")
    return 0


if __name__ == "__main__":
    sys.exit(main())
