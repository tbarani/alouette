#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file spinodal_decomposition.py
\brief Example 01 in Python: binary Cahn-Hilliard spinodal decomposition --
       the minimal complete workflow through the alouette binding.
\author Tommaso Barani

Python mirror of spinodal_decomposition.cxx: same model (spinodal_ch),
grid (128^2 on [0, 64)^2), dt (0.05), frame cadence (every 50 steps) and
the same printed diagnostics (F, mean phi, max|phi|, frame count). It
PRINTS rather than gates -- the C++ example is the reference, this script
keeps the two front-ends in sight of each other.

Run it from the REPOSITORY ROOT (so out_spinodal/ lands there; out_* is
gitignored) with the spack-env Python -- the system Python has no numpy
and no alouette module:

    source /tmp/alouette_env.sh
    export PYTHONPATH=$PWD/build/python
    OMP_NUM_THREADS=1 python examples/01_spinodal_decomposition/spinodal_decomposition.py [steps]

argv[1] overrides the C++ example's 1000-step default (the smoke gate
uses that). The output directory is out_spinodal, as in C++.

RANK SAFETY. step(), lyapunov(), gather() and write() are collective and
are called on EVERY rank; only the prints sit behind `alouette.rank() ==
0`. The initial condition is a function of the GLOBAL cell index (the
`noise_at` port below is the hash examples/support.h uses, so the field
is the same, not merely similar), and the mean/max diagnostics go through
solver.gather() -- i.e. they are grid-wide at any np. Nothing here
branches on np, so `mpirun -x OMP_NUM_THREADS=1 -np 2 python ...` is
correct as written.

One deliberate difference from C++: the derived free-energy density `f`
is registered as a Python-callable provider (add_derived(name, callable),
the binding's one-to-one map of the C++ FieldProvider) computing the
declaration's local density f(phi) = (phi^2 - 1)^2 / 4 in numpy, because
the binding does not expose Model::bulk_density.
"""

import sys

import numpy as np

import alouette

# ---- the problem, mirroring the constants in spinodal_decomposition.cxx ----
KN = 128          # cells per axis (128^2)
KL = 64.0         # domain [0, 64)^2; kappa = 0.125 gives ~20 spinodal
                  # wavelengths of pi across the box
KDT = 0.05        # time step
KSNAP_EVERY = 50  # steps between frames
KSEED = 20261013  # IC seed, fixed so runs are reproducible
DEFAULT_STEPS = 1000
OUT_DIR = "out_spinodal"


def noise_at(ix, iy, seed):
    r"""Deterministic pseudo-random value in [-1, 1) at a GLOBAL 2D index.

    A vectorized, bit-for-bit port of `noise_at` in examples/support.h
    (the same integer hash, with uint32 wraparound): the Python side lays
    down the SAME initial condition the C++ example builds over its
    local slabs, so the two runs start from the same field.

    Because the index is global, passing the full `(iy, ix)` mesh here
    keeps the IC independent of the decomposition -- the trap the C++
    helper exists to avoid.

    \param ix   Int array of global x (fast-axis) indices.
    \param iy   Int array of global y indices, broadcastable with `ix`.
    \param seed Seed, so two fields or two runs can differ.
    \return Float64 array of the same shape, values in [-1, 1).
    """
    # The seed's product is masked in Python ints: the same uint32
    # wraparound the C++ does, without a numpy scalar-overflow warning.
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
    # The generated subclass of free_energies/spinodal_ch.json, by name
    # from the compiled registry (the Python equivalent of constructing
    # alouette::generated::FreeEnergy_spinodal_ch).
    model = alouette.Model("spinodal_ch")

    # ---- 2. grid -----------------------------------------------------------
    # The GLOBAL box. A 2D problem is Nz = 1; the solver copies the grid
    # and fills in this rank's pencil decomposition.
    grid = alouette.Grid(nx=KN, ny=KN, lx=KL, ly=KL)

    # ---- 3. solver ---------------------------------------------------------
    # Stabilized semi-implicit (the default scheme), dt = 0.05.
    solver = alouette.Solver(grid, model, dt=KDT)

    # ---- 4. initial state --------------------------------------------------
    # phi = 0 + noise(0.05) on the GLOBAL grid. set_field scatters the same
    # global array into every rank's slab -- no rank branch, and no
    # local-index trap: the noise is a function of the global index.
    ix, iy = np.meshgrid(np.arange(KN), np.arange(KN), indexing="xy")
    solver.set_field(0, (0.05 * noise_at(ix, iy, KSEED))[None, :, :])

    # ---- 5. output ----------------------------------------------------------
    # One series = one directory, one .pvd collector, every registered
    # array in every frame. The series derives the grid and communicator
    # from the SOLVER (the only authority on this rank's slab).
    out = alouette.OutputSeries(OUT_DIR, "spinodal", solver)
    out.add("phi", 0)

    # A derived array: the local free-energy density f(phi) -- the
    # landscape whose gradient drives the dynamics. Registered as a
    # callable: it receives this rank's slab view, mutates it in place
    # and returns True; the series owns the buffer and refills it inside
    # every write(), so a frame can never carry a stale array.
    def local_f(dst):
        t = solver.field(0) * solver.field(0) - 1.0
        dst[...] = 0.25 * t * t
        return True

    out.add_derived("f", local_f)

    # Collectives BEFORE the guard: lyapunov() and gather() act across
    # ranks, so every rank must call them. Printing stays inside the
    # guard, or the same numbers appear np times.
    F0 = solver.lyapunov()
    g0 = solver.gather(0)  # global phi on rank 0, None on the others
    mean0 = float(g0.mean()) if alouette.rank() == 0 else 0.0
    if alouette.rank() == 0:
        print(f"spinodal_decomposition: {KN}x{KN}, L={KL:g}, dt={KDT:g}, "
              f"steps={steps}")
        print(f"  F(0) = {F0:.10g}   mean phi = {mean0:.12g}")

    # ---- 6. time loop ------------------------------------------------------
    for n in range(1, steps + 1):
        solver.step()
        if n % KSNAP_EVERY == 0:
            # Collectives first (every rank), then the report (rank 0).
            F_now = solver.lyapunov()
            g = solver.gather(0)
            t = solver.time()
            out.write(t)
            if alouette.rank() == 0:
                vmax = float(np.max(np.abs(g)))
                print(f"  t={t:7.3f}  F={F_now:.10g}  max|phi|={vmax:.4f}")

    # ---- 7. final report ---------------------------------------------------
    F1 = solver.lyapunov()
    g1 = solver.gather(0)
    if alouette.rank() == 0:
        mean1 = float(g1.mean())
        verdict = "decreased" if F1 < F0 else "DID NOT DECREASE"
        print(f"  F({steps}) = {F1:.10g}  ({verdict})")
        print(f"  mean phi drift = {mean1 - mean0:.3g}  "
              f"(conserved to roundoff)")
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
