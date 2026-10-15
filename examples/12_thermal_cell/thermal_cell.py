#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file thermal_cell.py
\brief The Python mirror of examples/12_thermal_cell: the steady cell problem
       on the two analytic fixtures, through the M8 binding.
\author Tommaso Barani

The C++ example (thermal_cell.cxx) runs the disk and the laminate fixtures,
prints the effective-conductivity matrix with the Wiener bracket as the
reference and the self-adjointness symmetry, and optionally writes ONE
ParaView frame. This mirror runs the SAME two fixtures through the bound
alouette.ThermalCell (docs/DESIGN_VOXEL_INPUT.md section 10) and prints the
same quantities.

WHAT THE MIRROR DELIBERATELY DOES NOT DO: write a frame. The Python
OutputSeries binds SOLVER fields (it is constructed from a Solver and takes
field indices), and ThermalCell is not a Solver -- its lambda/eps fields are
not reachable through that binding. The C++ example writes the frame with
the grid+comm OutputSeries overload, which the Python surface does not
expose. A frame-writing cell path from Python would need an
OutputSeries(grid, fields...) binding; that is an M8b-style follow-up, not a
mirror's job. The gated equivalents of this workflow live in
tests/python/voxel_pipeline.py (voxel.python_binding,
voxel.python_rank_invariance_{1,2,4}); this mirror is the rot alarm the
examples.python_smoke gate runs.

Usage (the env Python only; see AGENTS.md):
    PYTHONPATH=build/python python examples/12_thermal_cell/thermal_cell.py [max_iter]

argv[1] overrides the per-solve iteration budget (default 2000; the smoke
gate passes 5, under which converged=False is EXPECTED -- a five-iteration
fixed point has not converged, and the mirror prints rather than asserts
exactly because of that).
"""
import sys

import numpy as np

import alouette

# The C++ example's fixture constants (examples/12_thermal_cell/thermal_cell.cxx).
K_NX = 64  # voxels along x (h = 1)
K_NY = 64  # voxels along y
K_LX = 64.0  # domain length along x
K_LY = 64.0  # domain length along y
K_DISK_LAM1 = 1.0  # matrix conductivity
K_DISK_LAM2 = 100.0  # disk conductivity
K_DISK_FRACTION = 0.25  # disk area fraction
K_LAM1 = 1.0  # laminate layer 1
K_LAM2 = 1000.0  # laminate layer 2
K_SPLIT = 32  # first layer's voxel width (of 64)
K_ETA_TOL = 1e-10  # the m4 gates' solve tolerance
K_DEFAULT_MAX_ITER = 2000


def disk_lambda() -> np.ndarray:
    """The disk fixture: a centred disk of K_DISK_LAM2 in a K_DISK_LAM1 matrix."""
    radius = K_NX * np.sqrt(K_DISK_FRACTION / np.pi)
    i = np.arange(K_NX)[None, :] - (K_NX // 2)
    j = np.arange(K_NY)[:, None] - (K_NY // 2)
    lam = np.where(np.sqrt(i * i + j * j) <= radius, K_DISK_LAM2, K_DISK_LAM1)
    return lam[None, :, :]  # (Nz, Ny, Nx) = (1, 64, 64), the M8 convention


def laminate_lambda() -> np.ndarray:
    """The two-layer laminate: i < K_SPLIT gets K_LAM1, the rest K_LAM2."""
    lam = np.where(np.arange(K_NX)[None, None, :] < K_SPLIT, K_LAM1, K_LAM2)
    return np.broadcast_to(lam, (1, K_NY, K_NX)).copy()


def solve_matrix(lam: np.ndarray, max_iter: int) -> list:
    """Sweep both unit loads and return the 2x2 effective-conductivity matrix.

    :param lam: The GLOBAL (Nz, Ny, Nx) conductivity array.
    :param max_iter: The per-solve iteration budget.
    :return: star[i][j] = <J_i> under the load E = e_j.
    """
    grid = alouette.Grid(nx=K_NX, ny=K_NY, lx=K_LX, ly=K_LY)
    cell = alouette.ThermalCell(grid, lam)
    star = [[0.0, 0.0], [0.0, 0.0]]
    for axis in (0, 1):
        cell.set_applied_gradient(axis)
        ok = cell.solve(max_iter=max_iter, eta_tol=K_ETA_TOL)
        print(f"   load E = e_{axis}  iterations = {cell.iterations():<6d}"
              f"  eta = {cell.residual():.3e}  converged = {ok}")
        for row in (0, 1):
            star[row][axis] = cell.effective(row, axis)
    return star


def print_matrix(tag: str, star: list) -> None:
    """Print the matrix the way the C++ example does.

    :param tag: The fixture's name.
    :param star: The 2x2 effective-conductivity matrix.
    """
    print(f"   {tag}: lambda* = [ {star[0][0]:.10g}  {star[0][1]:.10g} ]")
    print(f"{' ' * (len(tag) + 13)}[ {star[1][0]:.10g}  {star[1][1]:.10g} ]")


def main() -> int:
    max_iter = int(sys.argv[1]) if len(sys.argv) > 1 else K_DEFAULT_MAX_ITER
    alouette.init()
    if alouette.size() != 1:
        raise RuntimeError(
            "thermal_cell.py: the example is serial (the C++ example refuses "
            f"np != 1 too); got np = {alouette.size()}")
    print(f"thermal_cell.py: the steady cell problem on the two analytic "
          f"fixtures (max_iter = {max_iter})")

    # The disk: the reference is the Wiener bracket (the arithmetic mean's
    # bounds), not an exact target -- the rasterised disk has no closed form.
    print("\n1. the disk fixture (lambda 1 vs 100, 25% area):")
    star = solve_matrix(disk_lambda(), max_iter)
    print_matrix("disk", star)
    fraction = K_DISK_FRACTION
    lo = 1.0 / (fraction / K_DISK_LAM2 + (1.0 - fraction) / K_DISK_LAM1)
    hi = fraction * K_DISK_LAM2 + (1.0 - fraction) * K_DISK_LAM1
    verdicts = []
    for entry in (star[0][0], star[1][1]):
        verdicts.append("yes" if lo <= entry <= hi else "NO")
    print(f"   lambda*_xx = {star[0][0]:.10g} in [{lo:.10g}, {hi:.10g}]: "
          f"{verdicts[0]}")
    print(f"   lambda*_yy = {star[1][1]:.10g} in [{lo:.10g}, {hi:.10g}]: "
          f"{verdicts[1]}")
    print(f"   symmetry: |lambda*_xy - lambda*_yx| = "
          f"{abs(star[0][1] - star[1][0]):.3e} (self-adjointness)")

    # The laminate: the exact discrete answers (the m4.laminate_2d anchors).
    print("\n2. the two-layer laminate (lambda 1 vs 1000, 50/50):")
    star = solve_matrix(laminate_lambda(), max_iter)
    print_matrix("laminate", star)
    series = 2.0 * K_LAM1 * K_LAM2 / (K_LAM1 + K_LAM2)
    parallel = (K_LAM1 + K_LAM2) / 2.0
    for name, computed, reference in (("lambda*_xx (series, harmonic)",
                                       star[0][0], series),
                                      ("lambda*_yy (parallel, arithmetic)",
                                       star[1][1], parallel)):
        rel = abs(computed - reference) / abs(reference)
        verdict = "yes" if rel <= 1e-8 else "NO"
        print(f"   {name} = {computed:.10g}  vs {reference:.10g} "
              f"(rel {rel:.2e}): {verdict}")

    print("\nno frame written from Python (OutputSeries binds Solver fields; "
          "see the header) -- the C++ example writes it.")
    alouette.finalize()
    return 0


if __name__ == "__main__":
    sys.exit(main())
