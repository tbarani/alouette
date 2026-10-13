#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file grain_growth.py
\brief Example 02 in Python: multi-phase grain growth -- four non-conserved
       fields and a tanh initial condition through the alouette binding.
\author Tommaso Barani

Python mirror of grain_growth.cxx: same model (grain_growth, four
non-conserved fields), grid (128^2 on [0, 64)^2), dt (0.1), frame cadence
(every 30 steps), the same four circular tanh grains at the quadrant
centres, and the same printed diagnostics (F before/after, per-frame F,
where the frames are). It PRINTS rather than gates -- the C++ example is
the reference.

Run it from the REPOSITORY ROOT (so out_grain_growth/ lands there; out_*
is gitignored) with the spack-env Python -- the system Python has no
numpy and no alouette module:

    source /tmp/alouette_env.sh
    export PYTHONPATH=$PWD/build/python
    OMP_NUM_THREADS=1 python examples/02_grain_growth/grain_growth.py [steps]

argv[1] overrides the C++ example's 600-step default (the smoke gate uses
that). The output directory is out_grain_growth, as in C++.

RANK SAFETY. step(), lyapunov() and write() are collective and are called
on EVERY rank; only the prints sit behind `alouette.rank() == 0`. The
initial condition is built in numpy on the GLOBAL grid and scattered with
set_field (which takes the same global array on every rank), so there is
no local-index trap and the run does not change with np:
`mpirun -x OMP_NUM_THREADS=1 -np 2 python ...` is correct as written.

Two deliberate differences from C++. (1) The derived field `sumsq` is
registered as a Python-callable provider: it receives this rank's slab
view, sums the four fields' squares pointwise in numpy and returns True --
the binding's one-to-one map of the C++ FieldProvider. (2) The binding
does not expose the model's stabilization coefficient, so the header line
omits the C++ example's trailing `, S=...` (the value is the
declaration's, free_energies/grain_growth.json).
"""

import math
import sys

import numpy as np

import alouette

# ---- the problem, mirroring the constants in grain_growth.cxx --------------
KN = 128          # cells per axis (128^2)
KL = 64.0         # domain [0, 64)^2; the interface width sqrt(2 kappa / W)
                  # = sqrt(2) is ~3 cells
KDT = 0.1         # time step
KSNAP_EVERY = 30  # steps between frames
KGRAINS = 4       # one field per grain (the model's layout)
DEFAULT_STEPS = 600
OUT_DIR = "out_grain_growth"


def init_grains(solver):
    r"""Fill the four fields with four circular grains (tanh profile).

    Mirror of `init_grains` in grain_growth.cxx: grain a is 1 inside
    grain a and 0 outside, with an interface of width sqrt(2 kappa / W) =
    sqrt(2); the grains are disjoint and interior, so the initial state is
    a valid multi-well state (exactly one field non-zero at each point).

    The numpy construction is on the GLOBAL grid (the binding's set_field
    takes the whole global array), which is the decomposition-safe
    equivalent of the C++ helper's "local extent, global coordinate"
    loops: the coordinates are the global ones either way.

    \param solver The solver, already constructed.
    """
    radius = 0.18 * KL  # C++: 0.18 * min(Lx, Ly); here Lx == Ly == KL
    width = math.sqrt(2.0)
    centers = ((0.25 * KL, 0.25 * KL), (0.75 * KL, 0.25 * KL),
               (0.25 * KL, 0.75 * KL), (0.75 * KL, 0.75 * KL))
    x = np.arange(KN) * (KL / KN)
    y = np.arange(KN) * (KL / KN)
    xx, yy = np.meshgrid(x, y, indexing="xy")  # xx[j, i] = x_i
    for a, (cx, cy) in enumerate(centers):
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        solver.set_field(
            a, (0.5 * (1.0 - np.tanh((r - radius) / width)))[None, :, :])


def run(steps):
    r"""Drive the example; every object lives and dies in this scope.

    The strict ``alouette.finalize()`` refuses while any Solver or
    OutputSeries is alive, so the caller must drop them first -- keeping
    everything local to `run` and finalizing from `main` is the standard
    pattern (design sec 4.4).

    \param steps Number of time steps to take.
    """
    # ---- 1. model ----------------------------------------------------------
    model = alouette.Model("grain_growth")

    # ---- 2. grid -----------------------------------------------------------
    grid = alouette.Grid(nx=KN, ny=KN, lx=KL, ly=KL)

    # ---- 3. solver ---------------------------------------------------------
    # Stabilized semi-implicit; the Allen-Cahn symbols (L_a = -M_a kappa_a
    # k^2, P_a = 1) come from the model.
    solver = alouette.Solver(grid, model, dt=KDT)

    # ---- 4. initial state --------------------------------------------------
    init_grains(solver)

    # ---- 5. output ----------------------------------------------------------
    # Every field goes in the SAME frames under its declared name, so a
    # ParaView session can contour any single grain or the sum of squares.
    out = alouette.OutputSeries(OUT_DIR, "grain_growth", solver)
    for a in range(KGRAINS):
        out.add(f"phi{a}", a)

    # A derived array across ALL fields: sum_a phi_a^2 is ~1 inside any
    # grain and ~0 in the matrix -- the cheapest "is there still a grain
    # here" indicator. The series refills it inside every write().
    def local_sumsq(dst):
        acc = np.zeros_like(dst)
        for a in range(KGRAINS):
            v = solver.field(a)
            acc += v * v
        dst[...] = acc
        return True

    out.add_derived("sumsq", local_sumsq)

    F0 = solver.lyapunov()  # collective: every rank
    if alouette.rank() == 0:
        # The C++ line ends with `, S=<declared stabilization>`; the
        # binding does not expose that coefficient, so it is omitted here.
        print(f"grain_growth: {KN}x{KN}, L={KL:g}, dt={KDT:g}, "
              f"steps={steps}")
        print(f"  F(0) = {F0:.10g}  (four grains of radius "
              f"{0.18 * KL:.2f})")

    # ---- 6. time loop ------------------------------------------------------
    for n in range(1, steps + 1):
        solver.step()
        if n % KSNAP_EVERY == 0:
            F_now = solver.lyapunov()  # collective
            t = solver.time()
            out.write(t)               # collective
            if alouette.rank() == 0:
                print(f"  t={t:7.3f}  F={F_now:.10g}")

    # ---- 7. final report ---------------------------------------------------
    F1 = solver.lyapunov()
    if alouette.rank() == 0:
        verdict = "decreased" if F1 < F0 else "DID NOT DECREASE"
        print(f"  F({steps}) = {F1:.10g}  ({verdict})")
        print(f"  wrote {out.frame_count()} frames + {out.collector_path()}")
        print(f"  open in ParaView:  paraview {out.collector_path()}")


def main():
    """Entry point: init, run, finalize (strict)."""
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_STEPS
    alouette.init()
    run(steps)
    # run()'s locals (solver, series, views) are gone by now, which is
    # what lets the strict finalize() succeed.
    alouette.finalize()


if __name__ == "__main__":
    main()
