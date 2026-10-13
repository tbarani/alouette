#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file run.py
\brief Example 11: the Python binding itself -- a compact guided tour of
       the `alouette` module, written as living documentation.
\author Tommaso Barani

WHAT THIS SHOWS
---------------
The whole module surface a driver needs, in the order a driver uses it:

    init() -> model_names() -> Grid / Model / Solver -> set_field ->
    step -> lyapunov -> gather -> OutputSeries (with a derived mu) ->
    finalize()

Every examples/01-10 mirror is a variation of this script; this one is
short on purpose and every line carries a comment, because it doubles as
the reference for the binding's conventions.

THE SPMD RULE -- THE ONE THING TO TAKE AWAY
-------------------------------------------
The module is one interpreter per MPI rank. EVERY rank runs the SAME
calls; a collective (`step()`, `lyapunov()`, `write()`, `gather()`,
`save_checkpoint()`) called by a subset of ranks DEADLOCKS, and no
binding can detect that. Branch only around the USE of a return value:

    u = solver.gather(0)              # every rank calls this
    if alouette.rank() == 0:          # the branch is around the print,
        print(u.shape)                # not around the gathered call

`set_field(a, u)` takes the GLOBAL array shaped (Nz, Ny, Nx), the SAME
array on every rank; `solver.field(a)` is the opposite direction -- a
LIVE zero-copy view of THIS rank's slab, which is (Nz, Ny, Nx) as well
but a pencil, not the global box. Use `gather` when you need the whole
grid on rank 0.

RUN IT (from the repository root, with the spack-env Python)
-----------------------------------------------------------
    export PYTHONPATH=$PWD/build/python
    OMP_NUM_THREADS=1 python examples/11_python_bindings/run.py
    # the same tour on 4 ranks (OMP_NUM_THREADS=1 is NOT optional)
    OMP_NUM_THREADS=1 mpirun -x OMP_NUM_THREADS=1 -np 4 \
        python examples/11_python_bindings/run.py

argv[1] is a step-count override (default 20: a few steps, so the tour
stays quick). The module is built against the spack-env Python; the
system Python will not import it.
"""
import sys

import numpy as np

import alouette

STEPS_DEFAULT = 20
DT = 0.05
MODEL = "gp_fixture"   # a grand-potential (KKS) model: fields (phi, c),
                       # with `mu` recovered from them -- see step 5.
NX = 64
NY = 64
LX = 2.0 * np.pi
LY = 2.0 * np.pi
C0 = 0.45              # the middle of this model's two-phase window
                       # [0.20, 0.70]: equal alpha/beta fractions.


def run(steps):
    """The tour. All the objects it creates die when it returns, which is
    what lets main() call the strict finalize() afterwards.

    :param steps: Number of time steps to take.
    """
    rank = alouette.rank()   # this process' rank; a local call, any rank
    nranks = alouette.size()

    # ---- 1. the registry: what can this build construct? -------------------
    # One name per JSON in free_energies/, from the generated registry.
    # There are no Python-defined models at M8 (M8b, deliberately out of
    # scope): a model is always a declaration the build has adopted.
    names = alouette.model_names()
    if rank == 0:
        print(f"python_bindings: {nranks} rank(s); "
              f"{len(names)} models in the registry")
        print(f"  e.g. {', '.join(names[:4])}, ...")

    # ---- 2. the three objects ----------------------------------------------
    # Model: by name, from the registry. Grid: the GLOBAL box -- 2D is
    # Nz = 1, which is why the binding's Grid defaults nz=1, lz=1. Solver:
    # one class over both schemes, 'stabilized' (default) or 'abm'. The
    # solver keeps the model alive for you.
    model = alouette.Model(MODEL)
    grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
    solver = alouette.Solver(grid, model, dt=DT)

    # ---- 3. the initial state ----------------------------------------------
    # set_field(a, u): u is the GLOBAL (Nz, Ny, Nx) array -- the SAME array
    # on every rank; each rank copies its own slab out of it. The global
    # shape comes from the Grid; the field VIEW is this rank's slab and at
    # np > 1 is NOT the global shape. For this model field 0 is the
    # non-conserved phi, field 1 the conserved c.
    rng = np.random.default_rng(7)
    shape = (grid.nz, grid.ny, grid.nx)
    solver.set_field(0, 0.5 + 0.05 * rng.uniform(-1.0, 1.0, shape))
    solver.set_field(1, np.full(shape, C0))

    # ---- 4. output, before stepping: a frame of the initial state ----------
    # OutputSeries takes the SOLVER: the grid description and the
    # communicator come from it, so they cannot be passed wrong. At np = 1
    # frames are .vti; at np > 1 the writer emits the .pvti mosaic itself.
    # Fields are registered BY INDEX (a numpy view cannot be turned back
    # into the C++ Field& it wraps -- the one structural API difference).
    out = alouette.OutputSeries("out_python_bindings", "tour", solver)
    out.add("phi", 0)
    out.add("c", 1)

    # A MODEL-DERIVED array: `mu` is not a field of a grand-potential model,
    # it is recovered pointwise from (phi, c). The series asks the model
    # for it and REFRESHES it inside every write(), so a frame can never
    # carry a stale mu. (An unknown name raises ValueError here, not
    # silently in every frame.)
    out.add_derived("mu", model)
    out.write(solver.time())   # COLLECTIVE, frame 0

    # ---- 5. time integration -----------------------------------------------
    # step() is COLLECTIVE: every rank calls it, idle ranks included. dt is
    # re-read every step, so set_dt() can change it mid-run.
    for _ in range(steps):
        solver.step()

    # ---- 6. diagnostics ----------------------------------------------------
    # lyapunov() is COLLECTIVE: it is an MPI_Allreduce over the grid, and
    # its value is identical on every rank. gather(a) is COLLECTIVE too: it
    # returns the global array ON RANK 0 and None elsewhere.
    energy = solver.lyapunov()
    phi_global = solver.gather(0)
    if rank == 0:
        # Only rank 0 has `phi_global`; the guard is around the USE of the
        # return value, after the call that every rank made.
        mean_phi = float(np.mean(phi_global))
        print(f"  t = {solver.time():.3f}")
        print(f"  F = {energy:.10g}  (collective: same value on every rank)")
        print(f"  gathered phi: shape {phi_global.shape} on rank 0, "
              f"mean {mean_phi:.6g}")
    # On every other rank `phi_global` is None -- the documented value of a
    # gather off rank 0, not an error, and the reason nothing prints there.

    # The model-derived recovery works OUTSIDE the writer too, e.g. for a
    # progress line: this rank's slab, owned by the caller.
    mu = model.derived_field("mu", solver)
    if rank == 0:
        print(f"  derived mu: local slab {mu.shape}, "
              f"mean {float(np.mean(mu)):.6g}")

    # ---- 7. the final frame, and where the files went ----------------------
    out.write(solver.time())   # COLLECTIVE
    if rank == 0:
        print(f"  wrote {out.frame_count()} frames + {out.collector_path()}")
        print(f"  open in ParaView:  paraview {out.collector_path()}")


def main(argv):
    """Entry point. init() first, run() inside, then the STRICT finalize().

    finalize() refuses (RuntimeError) while any Solver/OutputSeries is
    alive: destroying one under a live Kokkos view is undefined behaviour,
    so the binding makes the bug loud instead of papering over it. run()'s
    objects die when it returns, which is what makes the call below legal.

    :param argv: sys.argv[1:]; argv[0] is an optional step count.
    :return: The process exit code.
    """
    # init() brings MPI and the backend up. A Python process has no argv to
    # forward, hence the no-argument form; it is idempotent, so calling it
    # twice (or under mpi4py, which already started MPI) is a no-op.
    alouette.init()
    rc = 0
    try:
        steps = int(argv[0]) if argv else STEPS_DEFAULT
        run(steps)
    except Exception as exc:
        print(f"python_bindings: {exc}", file=sys.stderr)
        rc = 1
    alouette.finalize()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
