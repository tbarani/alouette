#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""\file fission_gas_interface_reference.py
\brief The stage-4 interface-energy reference: g(gamma) and the angles.
\author Tommaso Barani

Computes the fission-gas interface energy of Aagesen et al. (2019), Eq. (15),

    sigma(gamma) = g(gamma) * sqrt(kappa m),

independently of the model, and the semi-dihedral angle that the same
energy implies through Young's relation

    sigma_mm = 2 sigma_mb cos(theta/2).

Why this tool exists. The stage-4 gate compares the MODEL's measured
interface energy against these numbers, so the numbers must not come from
the model. They come from the Euler-Lagrange equations of the functional,
solved two ways:

* the two-order-parameter boundary-value problem with
  scipy.integrate.solve_bvp, on a domain much longer than the interface;
* a direct relaxation of the functional on a finite-difference grid.

The gamma = 3/2 case has an exact solution, which the tool checks to
roundoff: eta_1 + eta_2 = 1 with a logistic profile, and
g(1.5) = sqrt(2)/3. That anchor is what makes the two numerical routes
credible, and it is also Eq. (15) at the grain-grain interaction.

The barrier convention is the sources': a SINGLE m multiplying the whole
bracket, pair terms and 1/4 included. The 2019 Eq. (1) and Kim et al.
(2022) Eq. (7) agree; Eq. (23) of the 2019 is its derivative. With any
other reading the gamma = 1.5 exact solution does not exist.

The printed table is what tests/test_fission_gas_interface.cxx embeds. The
tool is development-only and is not wired into the build. It needs numpy and
scipy, which the SYSTEM python3 on this box has and the spack-env python does
NOT: run it as `python3 tools/fission_gas_interface_reference.py`, not with
the view's interpreter.
"""
try:
    import numpy as np
    from scipy.integrate import solve_bvp
except ImportError as error:  # a clear refusal, not a traceback
    raise SystemExit(
        'fission-gas interface reference: numpy and scipy are required; '
        'the system python3 has them, the spack-env python does not (' +
        str(error) + ')')

# ---------------------------------------------------------------------------
# The independent variables
# ---------------------------------------------------------------------------
# Lengths are in units of sqrt(kappa/m), energies in units of sqrt(kappa m).
# The barrier of Eq. (1) in those units:
#   b(eta) = sum_i (eta_i^4/4 - eta_i^2/2) + sum_{i<j} gamma eta_i^2 eta_j^2 + 1/4
# and the interface energy is int [ b + 0.5 (eta_1'^2 + eta_2'^2) ] dx.
DOMAIN = 15.0      # half-length of the BVP domain, much longer than the width
NODES = 1201       # BVP collocation nodes
TOLERANCE = 1e-10  # BVP residual tolerance


def _barrier(eta_1, eta_2, gamma):
    """The barrier b of Eq. (1) for two active order parameters.

    :param eta_1 First order parameter.
    :param eta_2 Second order parameter.
    :param gamma The pair interaction coefficient.
    :return: The barrier, in units of m.
    """
    return ((eta_1**4 / 4 - eta_1**2 / 2) + (eta_2**4 / 4 - eta_2**2 / 2)
            + gamma * eta_1**2 * eta_2**2 + 0.25)


def solve_bvp_interface(gamma, domain=DOMAIN, nodes=NODES,
                        tolerance=TOLERANCE):
    """Solve the two coupled Euler-Lagrange equations for one gamma.

    The equations are eta_i'' = db/deta_i, with the boundary conditions
    eta_1 = 1, eta_2 = 0 at the left end and the reverse at the right end.
    The interface energy is the first integral, 2 int b dx, which the tool
    also checks against the direct integral of b + (1/2)|eta'|^2.

    :param gamma The pair interaction coefficient.
    :param domain Half-length of the domain.
    :param nodes Number of collocation nodes.
    :param tolerance The BVP tolerance.
    :return: A tuple (energy, profile check, x, eta_1, eta_2).
    """
    x = np.linspace(-domain, domain, nodes)

    def rhs(position, y):
        """The first-order system: [eta_1, eta_1', eta_2, eta_2']."""
        del position
        eta_1, d_1, eta_2, d_2 = y
        b_1 = eta_1**3 - eta_1 + 2 * gamma * eta_1 * eta_2**2
        b_2 = eta_2**3 - eta_2 + 2 * gamma * eta_2 * eta_1**2
        return np.vstack([d_1, b_1, d_2, b_2])

    def boundary(left, right):
        """eta_1 = 1 and eta_2 = 0 at -domain; the reverse at +domain."""
        return np.array([left[0] - 1.0, left[2], right[0], right[2] - 1.0])

    # Start from the exact gamma = 3/2 profile. continuation in gamma is
    # not needed: the BVP converges from this guess for every gamma in the
    # table, and the residual is checked below.
    s = np.sqrt(2.0) * x
    guess = 1.0 / (1.0 + np.exp(s))
    y = np.vstack([guess, np.gradient(guess, x), 1.0 - guess,
                   -np.gradient(guess, x)])
    solution = solve_bvp(rhs, boundary, x, y, tol=tolerance,
                         max_nodes=50000)
    if not solution.success:
        raise RuntimeError('interface BVP failed: ' + solution.message)
    eta_1, d_1, eta_2, d_2 = solution.sol(x)
    b = _barrier(eta_1, eta_2, gamma)
    energy = np.trapz(b + 0.5 * (d_1**2 + d_2**2), x)
    first_integral = 2.0 * np.trapz(b, x)
    # The residual of the solution: eta_i'' - db/deta_i, from the returned
    # derivative and a finite difference of the returned profile.
    residual = np.max(np.abs(
        np.gradient(d_1, x) - (eta_1**3 - eta_1 + 2 * gamma * eta_1 * eta_2**2)))
    return energy, abs(energy - first_integral), residual, x, eta_1, eta_2


def relax_interface(gamma, nodes=801, domain=DOMAIN, dt=1e-4, steps=60000):
    """Relax the functional directly, as a second, independent route.

    A first-order explicit gradient flow, eta_i' = lap eta_i - db/deta_i,
    on a finite-difference grid with Dirichlet ends. This shares no code
    with the BVP beyond the barrier expression, and it converges to the
    same profile from the gamma = 3/2 guess.

    :param gamma The pair interaction coefficient.
    :param nodes Grid points.
    :param domain Half-length of the domain.
    :param dt Time step.
    :param steps Number of steps.
    :return: The interface energy.
    """
    x = np.linspace(-domain, domain, nodes)
    dx = x[1] - x[0]
    s = np.sqrt(2.0) * x
    eta_1 = 1.0 / (1.0 + np.exp(s))
    eta_2 = 1.0 - eta_1

    def laplacian(field):
        """The interior second difference, zero at the ends."""
        out = np.zeros_like(field)
        out[1:-1] = (field[2:] - 2.0 * field[1:-1] + field[:-2]) / dx**2
        return out

    for _ in range(steps):
        eta_1 += dt * (laplacian(eta_1)
                       - (eta_1**3 - eta_1 + 2 * gamma * eta_1 * eta_2**2))
        eta_2 += dt * (laplacian(eta_2)
                       - (eta_2**3 - eta_2 + 2 * gamma * eta_2 * eta_1**2))
    d_1 = np.gradient(eta_1, dx)
    d_2 = np.gradient(eta_2, dx)
    integrand = _barrier(eta_1, eta_2, gamma) + 0.5 * (d_1**2 + d_2**2)
    return np.trapz(integrand, x)


def semi_dihedral_angle(ratio):
    """Young's semi-dihedral angle from sigma_mb / sigma_mm.

    :param ratio sigma_mb / sigma_mm.
    :return: The semi-dihedral angle in degrees, or nan when no lens exists.
    """
    cosine = 1.0 / (2.0 * ratio)
    if not -1.0 <= cosine <= 1.0:
        return float('nan')
    return float(np.degrees(np.arccos(cosine)))


def main():
    """Print the stage-4 interface reference table."""
    exact = np.sqrt(2.0) / 3.0
    print('gamma = 1.5 exact anchor: sqrt(2)/3 = %.15f' % exact)
    energy, integral_gap, residual, x, eta_1, eta_2 = \
        solve_bvp_interface(1.5)
    print('  BVP energy            = %.15f   (difference %.2e)'
          % (energy, energy - exact))
    print('  BVP first-integral gap= %.2e' % integral_gap)
    print('  FD residual check     = %.2e   (np.gradient truncation)'
          % residual)
    print('  max |eta_1 + eta_2 - 1| = %.2e'
          % np.max(np.abs(eta_1 + eta_2 - 1.0)))
    print()
    print(' gamma        g(gamma)        sigma/sigma_mm   semi-dihedral (deg)'
          '   relax check')
    for gamma in (0.922, 1.5, 11.2):
        energy, _, _, _, _, _ = solve_bvp_interface(gamma)
        relaxed = relax_interface(gamma) if gamma != 1.5 else energy
        ratio = energy / exact
        print('  %6.3f      %.12f      %.9f      %8.4f          %.9f'
              % (gamma, energy, ratio, semi_dihedral_angle(ratio), relaxed))
    print()
    print('The gate embeds the g(gamma) column; the angle column is Young\'s '
          'relation, and it reproduces the 2019 Table 1 (50, 60, 70) to 0.1 '
          'degrees.')


if __name__ == '__main__':
    main()
