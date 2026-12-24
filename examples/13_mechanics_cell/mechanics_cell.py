#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file mechanics_cell.py
# \brief Python mirror of examples/13_mechanics_cell: M5 steady elastic cell
#        problem on the 2D 25%-area Willot disk using IsotropicLaw and
#        MechanicsCell.effective_stiffness().
# \author Tommaso Barani

import math
import sys

import numpy as np

import alouette

KNX = 64
KNY = 64
KLX = 64.0
KLY = 64.0
DISK_AREA_FRACTION = 0.25
DISK_CENTER = 32.0
MATRIX_LAMBDA = 0.4
MATRIX_MU = 0.4
INCLUSION_LAMBDA = 4.0
INCLUSION_MU = 4.0
C0_LAMBDA = 0.5 * (MATRIX_LAMBDA + INCLUSION_LAMBDA)
C0_MU = 0.5 * (MATRIX_MU + INCLUSION_MU)
ETA_TOL = 1e-8
DEFAULT_MAX_ITER = 20000
COMPONENT_NAMES = ("xx", "yy", "zz", "xy", "xz", "yz")
ZZ_INDEX = 2


def build_disk_lame(nx_global, ny_global, ox0, oy0, local_nx, local_ny):
    """Build local (1, local_ny, local_nx) Lame arrays for the 2D Willot disk.

    \\param nx_global Global cell count along x.
    \\param ny_global Global cell count along y.
    \\param ox0       Global x offset of this rank's local slab.
    \\param oy0       Global y offset of this rank's local slab.
    \\param local_nx  Local slab extent along x.
    \\param local_ny  Local slab extent along y.
    \\return Tuple `(lam, mu, global_inclusion_count)` with float64 arrays.
    """
    radius2 = (nx_global * math.sqrt(DISK_AREA_FRACTION / math.pi)) ** 2
    gx = ox0 + np.arange(local_nx, dtype=np.float64)[None, :] + 0.5 - DISK_CENTER
    gy = oy0 + np.arange(local_ny, dtype=np.float64)[:, None] + 0.5 - DISK_CENTER
    inside = (gx * gx + gy * gy) <= radius2
    lam = np.where(inside, INCLUSION_LAMBDA, MATRIX_LAMBDA).astype(np.float64)[
        None, :, :
    ]
    mu = np.where(inside, INCLUSION_MU, MATRIX_MU).astype(np.float64)[None, :, :]

    all_x = np.arange(nx_global, dtype=np.float64)[None, :] + 0.5 - DISK_CENTER
    all_y = np.arange(ny_global, dtype=np.float64)[:, None] + 0.5 - DISK_CENTER
    n_incl = int(np.count_nonzero((all_x * all_x + all_y * all_y) <= radius2))
    return (
        np.ascontiguousarray(lam),
        np.ascontiguousarray(mu),
        n_incl,
    )


def print_cstar(c_eff):
    """Print the 6x6 effective stiffness matrix in TFEL true-shear order.

    \\param c_eff NumPy array of shape (6, 6).
    """
    print("   C* (IsotropicLaw + MechanicsCell.effective_stiffness) =")
    header = "        " + f"{'load:':<6}" + "".join(
        f"{name:>15}" for name in COMPONENT_NAMES
    )
    print(header)
    for ij, row_name in enumerate(COMPONENT_NAMES):
        cells = []
        for kl in range(6):
            if kl == ZZ_INDEX:
                cells.append(f"{'--':>15}")
            else:
                cells.append(f"{c_eff[ij, kl]:15.9g}")
        print("        " + f"{row_name:<6}" + "".join(cells))


def _run_body(max_iter):
    """Execute the steady elastic cell solve inside an active session.

    All live alouette handles stay inside this helper frame so they are
    released before ``alouette.session()`` exits and calls ``finalize()``.

    \\param max_iter Maximum fixed-point iterations per unit strain load.
    """
    grid = alouette.Grid(nx=KNX, ny=KNY, lx=KLX, ly=KLY)
    state = alouette.FieldState.periodic(grid, fft="r2c")
    ox0, oy0, _ = state.local_origin()
    local_nx, local_ny, _ = state.local_shape()

    lam_local, mu_local, n_incl = build_disk_lame(
        KNX, KNY, ox0, oy0, local_nx, local_ny
    )
    law = alouette.IsotropicLaw(lam_local, mu_local)
    cell = alouette.MechanicsCell(
        grid,
        law,
        lambda_ref=C0_LAMBDA,
        mu_ref=C0_MU,
        kind="willot_hex1",
        fft="r2c",
    )

    total_cells = KNX * KNY
    f2 = n_incl / total_cells
    f1 = 1.0 - f2
    if alouette.rank() == 0:
        print(
            f"mechanics_cell.py: M5 steady elastic cell problem, {KNX}x{KNY} "
            f"cells (2D), Lx = Ly = {KLX:g}, np = {alouette.size()}"
        )
        print(
            f"   measured fractions: f1 = {total_cells - n_incl}/{total_cells} "
            f"= {f1:.10g}, f2 = {n_incl}/{total_cells} = {f2:.10g}"
        )
        print(
            f"   operator: willot_hex1; C0 = (lambda0, mu0) = "
            f"({cell.lambda0():g}, {cell.mu0():g}); max_iter = {max_iter}"
        )

    try:
        c_eff = cell.effective_stiffness(
            max_iter=max_iter, eta_tol=ETA_TOL, use_newton=False
        )
    except RuntimeError as exc:
        if alouette.rank() == 0:
            print(
                f"   converged=False (max_iter={max_iter}, "
                f"residual={cell.residual():.3e}: {exc})"
            )
        return

    if alouette.rank() == 0:
        print(f"   converged=True (last residual={cell.residual():.3e})")
        print_cstar(c_eff)


def run(max_iter):
    """Run Example 13 inside an ``alouette.session()`` block.

    \\param max_iter Maximum fixed-point iterations per unit strain load.
    """
    with alouette.session():
        _run_body(max_iter)


def main(argv):
    """Parse optional max_iter from argv[1] and execute Example 13.

    \\param argv Command-line arguments.
    \\return Process exit status (0 on success, 2 on invalid input).
    """
    if len(argv) > 1:
        try:
            max_iter = int(argv[1])
        except ValueError:
            sys.stderr.write(
                f"mechanics_cell.py: max_iter must be an integer, got '{argv[1]}'\n"
            )
            return 2
        if max_iter < 1:
            sys.stderr.write("mechanics_cell.py: max_iter must be >= 1\n")
            return 2
    else:
        max_iter = DEFAULT_MAX_ITER
    run(max_iter)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
