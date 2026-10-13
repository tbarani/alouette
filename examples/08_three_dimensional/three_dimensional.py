#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file three_dimensional.py
\brief Example 08 through the Python binding: a genuine 3D run -- three
       extents, a 3D initial condition, and 3D frames.
\author Tommaso Barani

This is the Python mirror of `three_dimensional.cxx`: the same 48^3 box
over [0, 24)^3, the same dt = 0.05, the same diagnostics. 3D is the
general case in alouette (2D is Nz = 1), and the binding keeps that
shape: `alouette.Grid(nx, ny, lx, ly, nz, lz)` takes the third extent and
length, and `solver.field(a)` is ALWAYS shaped (Nz, Ny, Nx).

THE 2D-ACCESSOR TRAP IS DESIGNED OUT
------------------------------------
The C++ example triggers `host(i, j)` on a 3D field once, on purpose: it
THROWS rather than silently addressing the k = 0 plane. The Python
binding has no 2D accessor to trip -- the numpy view is 3-shaped for a
3D field and for a 2D one (which is (1, ny, nx)) -- so the mirror reports
the view's shape where the C++ example catches the refusal. The trap
cannot be reproduced from Python because it cannot be expressed there;
see the README section.

THE INITIAL CONDITION
---------------------
The C++ example uses `fill_noise_3d` from `examples/support.h`, a hash of
the GLOBAL (i, j, k) index evaluated over this rank's slab. The Python
route builds the whole (Nz, Ny, Nx) noise field once with numpy, on the
global grid, and hands it to `set_field` -- the same array on every rank,
so the run is np-independent by construction. The noise VALUES differ
from the C++ hash (this example prints, it does not compare); the seed
(kSeed = 48) and the amplitude (0.05 around 0) are the same.

RUN IT (from the repository root, with the spack-env Python)
-----------------------------------------------------------
    export PYTHONPATH=$PWD/build/python
    OMP_NUM_THREADS=1 python examples/08_three_dimensional/three_dimensional.py 400
    paraview out_3d/three_dimensional.pvd

argv[1] is a step-count override (default 400, the C++ example's count).
In parallel, `mpirun -x OMP_NUM_THREADS=1 -np 4 python ...` on this grid
takes the single-axis z-split (np <= Nz = 48) and writes a 3D `.pvti`
mosaic; the parallel rules are in example 07.
"""
import sys

import numpy as np

import alouette

KN = 48            # Cells per axis (48^3).
KL = 24.0          # Domain [0, 24)^3; dx = 0.5.
KDT = 0.05         # Time step.
SNAP_EVERY = 40    # Steps between frames.
STEPS_DEFAULT = 400
SEED = 48          # The C++ example's kSeed.
AMPLITUDE = 0.05   # Noise amplitude around 0.


def run(steps):
    """The seven steps on a 3D grid, unchanged from the 2D workflow.

    :param steps: Number of time steps to take.
    """
    rank = alouette.rank()
    nranks = alouette.size()

    # ---- 1. model ----------------------------------------------------------
    # The model is dimensionality-agnostic: the same generated class serves
    # 2D and 3D, because it only ever sees ksq() at this rank's global modes.
    model = alouette.Model("spinodal_ch")

    # ---- 2. grid -----------------------------------------------------------
    # Three extents, three lengths. A 2D run is this with Nz = 1, Lz = 1.
    grid = alouette.Grid(nx=KN, ny=KN, lx=KL, ly=KL, nz=KN, lz=KL)

    # ---- 3. solver ---------------------------------------------------------
    solver = alouette.Solver(grid, model, dt=KDT)

    # ---- 4. initial state --------------------------------------------------
    # Noise around 0 on the GLOBAL grid; set_field scatters the same array
    # into every rank's slab. The deterministic default_rng(SEED) makes the
    # run reproducible and identical across np.
    rng = np.random.default_rng(SEED)
    phi0 = AMPLITUDE * rng.uniform(-1.0, 1.0, size=(grid.nz, grid.ny, grid.nx))
    solver.set_field(0, phi0)

    # The C++ example calls `host(i, j)` on a 3D field and catches the
    # refusal, so the trap is recognisable. In Python the views are always
    # 3-shaped -- show that instead: there is no 2D accessor to reach for.
    view = solver.field(0)
    if rank == 0:
        print(f"  field view shape = {view.shape} (always (Nz, Ny, Nx); "
              f"the host(i,j)-on-3D trap is designed out)")

    # ---- 5. output ---------------------------------------------------------
    # The same OutputSeries as in 2D; the 3D frames follow from the grid.
    out = alouette.OutputSeries("out_3d", "three_dimensional", solver)
    out.add("phi", 0)

    F0 = solver.lyapunov()   # collective
    if rank == 0:
        print(f"three_dimensional: {KN}x{KN}x{KN}, L={KL:g}, dt={KDT:g}, "
              f"steps={steps}")
        print(f"  F(0) = {F0:.10g}")

    # ---- 6. time loop ------------------------------------------------------
    for n in range(steps):
        solver.step()
        if (n + 1) % SNAP_EVERY == 0:
            F_now = solver.lyapunov()   # collective
            out.write(solver.time())    # collective
            if rank == 0:
                print(f"  t={solver.time():7.3f}  F={F_now:.10g}")

    # ---- 7. final report ---------------------------------------------------
    F1 = solver.lyapunov()
    if rank == 0:
        verdict = "decreased" if F1 < F0 else "DID NOT DECREASE"
        print(f"  F({steps}) = {F1:.10g}  ({verdict})")
        print(f"  wrote {out.frame_count()} frames + {out.collector_path()}")
        print(f"  open in ParaView:  paraview {out.collector_path()}")


def main(argv):
    """Entry point: init, run, finalize.

    :param argv: sys.argv[1:]; argv[0] is an optional step count.
    :return: The process exit code.
    """
    alouette.init()
    rc = 0
    try:
        steps = int(argv[0]) if argv else STEPS_DEFAULT
        run(steps)
    except Exception as exc:
        print(f"three_dimensional: {exc}", file=sys.stderr)
        rc = 1
    alouette.finalize()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
