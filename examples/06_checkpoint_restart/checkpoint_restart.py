#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file checkpoint_restart.py
\brief Example 06 (Python mirror): checkpoint and restart -- stop a run and
       continue the SAME trajectory.
\author Tommaso Barani

The same workflow as `checkpoint_restart.cxx` through the binding: run A is
the uninterrupted reference (400 steps by default), and run B stops at half
the steps, saves, DESTROYS its solver, and a fresh solver loads the file and
finishes the remaining steps. The comparison is the point: the two final
fields must be bit-for-bit identical -- a restart that is merely close would
make a long run depend on where it was interrupted.

The physics is `free_energies/spinodal_ch.json` (the same binary CH spinodal
as example 01), on 64^2 over [0, 32)^2, dt = 0.05. Nothing here is new
physics; the run is deliberately short.

Two translations, both stated where they happen:

  * `save_checkpoint()` / `load_checkpoint()` are COLLECTIVE (every rank
    calls them), and the file is decomposition-independent -- running this
    script under `mpirun` writes and reads the same global layout. The
    cross-np restart (write on 4 ranks, read on 1) is gated in
    tests/test_checkpoint.cxx.
  * the C++ example destroys the first-half solver with a scope brace; in
    Python the same thing is a function boundary -- `first_half()` returns
    and its local solver is released, so the state then exists only in the
    file. The script prints that line rather than leaving it implicit.

Rank-safe by construction: every collective (step, save/load_checkpoint,
lyapunov, gather) is called by every rank; only the `printf`s are rank-0
guarded.

Usage, from the repository root, spack-env Python with the env activated:
    python examples/06_checkpoint_restart/checkpoint_restart.py [steps]
    # defaults: 400 steps; the file lands in out_checkpoint/state.h5
    mpirun -x OMP_NUM_THREADS=1 -np 2 python \
        examples/06_checkpoint_restart/checkpoint_restart.py
"""

import os
import sys

import numpy as np

import alouette

# ---- the problem, pinned to checkpoint_restart.cxx -------------------------
N = 64                    # cells per axis
L = 32.0                  # domain [0, 32)^2
DT = 0.05                 # time step
SEED = 11                 # IC seed: the SAME for both runs
AMPLITUDE = 0.05          # IC noise amplitude around mean 0
DEFAULT_STEPS = 400

OUT_DIR = "out_checkpoint"
CKPT_NAME = "state.h5"


def initial_field():
    """phi = 0 + noise(0.05): the same GLOBAL array on every rank.

    The seeded generator builds the whole (1, N, N) array once, identically
    on every rank; `set_field` scatters each rank's slab. A generator walked
    over the local slab would make the IC -- and therefore the run -- depend
    on np (the `support.h::fill_noise` trap, in numpy form).
    """
    rng = np.random.default_rng(SEED)
    return (AMPLITUDE * rng.uniform(-1.0, 1.0, (N, N)))[None, :, :]


def first_half(grid, model, phi0, half, ckpt, rank):
    """Run `half` steps in its own scope, then checkpoint.

    The solver is a LOCAL of this function. When it returns, the solver is
    destroyed and the state exists only in the file -- the C++ example's
    closing brace, in Python. `save_checkpoint` is COLLECTIVE: every rank
    must call it, idle ranks included.
    """
    solver = alouette.Solver(grid, model, dt=DT)
    solver.set_field(0, phi0)
    for _ in range(half):
        solver.step()
    solver.save_checkpoint(ckpt)
    if rank == 0:
        print(f"checkpoint_restart: saved {ckpt} at t={solver.time():g} "
              f"({half} steps)")


def run(steps):
    """Drive the whole example. All objects die before `finalize()`."""
    rank = alouette.rank()
    half = steps // 2
    # The checkpoint writer needs its directory to exist (unlike the output
    # series, which creates its own). Every rank calls makedirs; exist_ok
    # absorbs the race.
    os.makedirs(OUT_DIR, exist_ok=True)
    ckpt = os.path.join(OUT_DIR, CKPT_NAME)

    # ---- 1. model ----------------------------------------------------------
    model = alouette.Model("spinodal_ch")

    # ---- 2. grid -----------------------------------------------------------
    grid = alouette.Grid(nx=N, ny=N, lx=L, ly=L)

    # One IC array, used by BOTH runs: the same seed, the same starting state.
    phi0 = initial_field()

    # ---- 3. run A: the uninterrupted reference trajectory ------------------
    run_a = alouette.Solver(grid, model, dt=DT)
    run_a.set_field(0, phi0)
    for _ in range(steps):
        run_a.step()

    # ---- 4..6. run B: stop, checkpoint, restart ----------------------------
    first_half(grid, model, phi0, half, ckpt, rank)
    if rank == 0:
        print("  first-half solver destroyed: the state exists only in the "
              "file")
    run_b = alouette.Solver(grid, model, dt=DT)
    # NOT initialised afterwards: the checkpoint IS the initial condition.
    run_b.load_checkpoint(ckpt)
    for _ in range(steps - half):
        run_b.step()

    # ---- 7. final report ---------------------------------------------------
    # Both solvers live on the same decomposition, so the comparison is one
    # gather per solver (COLLECTIVE; rank 0 gets the global arrays) followed
    # by an elementwise numpy pass on rank 0.
    ua = run_a.gather(0)
    ub = run_b.gather(0)
    fa = run_a.lyapunov()  # COLLECTIVE
    fb = run_b.lyapunov()  # COLLECTIVE
    if rank == 0:
        max_diff = float(np.max(np.abs(ua - ub)))
        verdict = ("bit-for-bit identical" if max_diff == 0.0
                   else "DIFFERENT (the restart is not exact!)")
        print(f"  t: uninterrupted {run_a.time():.17g}  "
              f"restarted {run_b.time():.17g}")
        print(f"  F: uninterrupted {fa:.17g}  restarted {fb:.17g}")
        print(f"  max |phi_A - phi_B| = {max_diff:.3g}  -> {verdict}")
        print(f"  inspect the file:  h5dump -H {ckpt}")


def main(argv):
    """Parse argv, run, and finalize exactly once."""
    steps = int(argv[1]) if len(argv) > 1 else DEFAULT_STEPS

    alouette.init()
    rc = 0
    error = None
    try:
        run(steps)
    except Exception as exc:  # noqa: BLE001 -- mirror the C++ catch-all
        error = str(exc)
        rc = 1
    # Outside the handler on purpose: the exception (and the traceback that
    # would keep run()'s frame, and any solver it still held, alive) is
    # released when `exc` goes out of scope, so the strict finalize() below
    # sees no live Solver/OutputSeries.
    if error is not None:
        sys.stderr.write(f"checkpoint_restart: {error}\n")
    alouette.finalize()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
