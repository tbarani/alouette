#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file grand_potential.py
\brief Example 03 in Python: grand-potential (KKS/Plapp) two-phase model and
       a derived chemical potential, through the alouette binding.
\author Tommaso Barani

Python mirror of grand_potential.cxx: same fixture (gp_fixture; chi_alpha
= 0.8, chi_beta = 1.2, ca_eq = 0.7, cb_eq = 0.2), grid (128^2 on [0, 8)^2),
dt (0.05), frame cadence (every 50 steps), same initial state (phi = 0.5 +
noise(0.05), c = 0.45 uniform, the middle of the two-phase window [0.20,
0.70]) and the same printed diagnostics (F, mean c, mean mu, frame count).
It PRINTS rather than gates -- the C++ example is the reference.

The point of the example is preserved: the chemical potential is NOT a
field, so it cannot go in with add(); it is recovered pointwise from
(phi, c) and registered in the frames with the model-aware form
`out.add_derived("mu", model)`, so every frame carries phi, c AND mu.

Run it from the REPOSITORY ROOT (so out_grand_potential/ lands there;
out_* is gitignored) with the spack-env Python -- the system Python has no
numpy and no alouette module:

    source /tmp/alouette_env.sh
    export PYTHONPATH=$PWD/build/python
    OMP_NUM_THREADS=1 python examples/03_grand_potential/grand_potential.py [steps]

argv[1] overrides the C++ example's 1000-step default (the smoke gate uses
that). The output directory is out_grand_potential, as in C++.

RANK SAFETY. step(), lyapunov(), gather() and write() are collective and
are called on EVERY rank; only the prints sit behind `alouette.rank() ==
0`. The initial condition is a function of the GLOBAL cell index (the
`noise_at` port below is the hash examples/support.h uses) and is
scattered with set_field, which takes the same global array on every rank.

One surface difference to know about: Model.derived_field("mu", solver)
returns this rank's slab, and the binding exposes no MPI reduction for
arrays outside the solver's own fields (gather() covers solver fields
only), so under mpirun the progress line's `mean mu` is the mean over
rank 0's slab while the `mean c` beside it is grid-wide. At np=1 -- how
the READMEs run it -- the two coincide. The FRAMES carry mu correctly at
any np: the series recomputes it on every rank.
"""

import sys

import numpy as np

import alouette

# ---- the problem, mirroring the constants in grand_potential.cxx -----------
KN = 128          # cells per axis (128^2)
KL = 8.0          # domain [0, 8)^2: 40 interface widths across
KDT = 0.05        # time step
KSNAP_EVERY = 50  # steps between frames
KC0 = 0.45        # mean composition: the middle of the two-phase window
                  # [0.20, 0.70], so the equilibrium is an equal alpha/beta
                  # mixture and the mean mu settles near mu* = 0.1
KSEED_PHI = 31    # seed for the phi noise
DEFAULT_STEPS = 1000
OUT_DIR = "out_grand_potential"


def noise_at(ix, iy, seed):
    r"""Deterministic pseudo-random value in [-1, 1) at a GLOBAL 2D index.

    A vectorized, bit-for-bit port of `noise_at` in examples/support.h
    (the same integer hash, with uint32 wraparound): the Python side lays
    down the SAME initial condition the C++ example builds over its
    local slabs.

    \param ix   Int array of global x (fast-axis) indices.
    \param iy   Int array of global y indices, broadcastable with `ix`.
    \param seed Seed, so two fields or two runs can differ.
    \return Float64 array of the same shape, values in [-1, 1).
    """
    h = np.uint32((0x9E3779B9 ^ ((seed * 0x85EBCA6B) & 0xFFFFFFFF)) & 0xFFFFFFFF)
    h = h ^ (ix.astype(np.uint32) * np.uint32(0x85EBCA6B))
    h = h ^ (iy.astype(np.uint32) * np.uint32(0xC2B2AE35))
    h = h * np.uint32(0x27D4EB2F)
    h = h ^ (h >> np.uint32(15))
    return -1.0 + 2.0 * (
        (h & np.uint32(0xFFFFFF)).astype(np.float64) / 16777216.0)


def run(steps):
    r"""Drive the example; every object lives and dies in this scope.

    The strict ``alouette.finalize()`` refuses while any Solver or
    OutputSeries is alive, so the caller must drop them first -- keeping
    everything local to `run` and finalizing from `main` is the standard
    pattern (design sec 4.4).

    \param steps Number of time steps to take.
    """
    # ---- 1. model ----------------------------------------------------------
    # Field layout: 0 = phi (non-conserved), 1 = c (conserved).
    model = alouette.Model("gp_fixture")

    # ---- 2. grid -----------------------------------------------------------
    grid = alouette.Grid(nx=KN, ny=KN, lx=KL, ly=KL)

    # ---- 3. solver ---------------------------------------------------------
    solver = alouette.Solver(grid, model, dt=KDT)

    # ---- 4. initial state --------------------------------------------------
    # phi: 0.5 (the barrier top, so both phases are present) plus noise to
    # select the pattern. c: uniform 0.45, inside the two-phase window
    # [0.20, 0.70] -- outside it the whole domain becomes ONE phase and the
    # run converges to nothing (see the C++ file header).
    ix, iy = np.meshgrid(np.arange(KN), np.arange(KN), indexing="xy")
    solver.set_field(0, (0.5 + 0.05 * noise_at(ix, iy, KSEED_PHI))[None, :, :])
    solver.set_field(1, np.full((1, KN, KN), KC0))  # exactly 0.45, as in C++

    # ---- 5. output ----------------------------------------------------------
    out = alouette.OutputSeries(OUT_DIR, "grand_potential", solver)
    out.add("phi", 0)
    out.add("c", 1)

    # The model-aware derived form: the series asks the MODEL for "mu" and
    # owns the buffer, refilling it inside every write(). A name the model
    # does not answer to is refused here, not written as an empty array.
    out.add_derived("mu", model)

    F0 = solver.lyapunov()  # collective
    c0_global = solver.gather(1)
    mean_c0 = float(c0_global.mean()) if alouette.rank() == 0 else 0.0
    if alouette.rank() == 0:
        print(f"grand_potential: {KN}x{KN}, L={KL:g}, dt={KDT:g}, "
              f"steps={steps}")
        print(f"  F(0) = {F0:.10g}   mean c = {mean_c0:.12g}")

    # ---- 6. time loop ------------------------------------------------------
    for n in range(1, steps + 1):
        solver.step()
        if n % KSNAP_EVERY == 0:
            # Recover mu exactly as the writer does, so the progress line
            # reports the same quantity the frames carry (see the header
            # note on the np>1 slab caveat).
            mu = model.derived_field("mu", solver)
            F_now = solver.lyapunov()  # collective
            c_global = solver.gather(1)
            t = solver.time()
            out.write(t)               # collective
            if alouette.rank() == 0:
                mean_mu = float(np.mean(mu))
                mean_c = float(c_global.mean())
                print(f"  t={t:7.3f}  F={F_now:.10g}  mean c={mean_c:.12g}"
                      f"  mean mu={mean_mu:.6g}")

    # ---- 7. final report ---------------------------------------------------
    F1 = solver.lyapunov()
    c1_global = solver.gather(1)
    if alouette.rank() == 0:
        mean_c1 = float(c1_global.mean())
        print(f"  F({steps}) = {F1:.10g}")
        print(f"  mean c drift = {mean_c1 - mean_c0:.3g}  "
              f"(conserved by construction)")
        print(f"  wrote {out.frame_count()} frames + {out.collector_path()}  "
              f"(each frame carries phi, c AND mu)")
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
