#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file parallel_output.py
\brief Example 07 through the Python binding: the same parallel run, the
       binding's transfer layer, and the `.pvti` mosaic.
\author Tommaso Barani

This is the Python mirror of `parallel_output.cxx`: the same physics, the
same parameters (128x128, L = 64, dt = 0.05, the deterministic two-mode
wave), the same printed diagnostics. Read the two side by side.

WHAT THE BINDING CHANGES, AND WHAT IT DOES NOT
----------------------------------------------
The C++ example's three parallel rules are still the rules. Two of them
become structural in Python; one is unchanged and cannot be designed away:

  1. THE INITIAL CONDITION IS A FUNCTION OF THE GLOBAL INDEX. In C++ that
     is a loop over this rank's slab that evaluates the wave at
     `(x0 + i) * dx`. The binding replaces the loop convention:
     `set_field(a, u)` takes the GLOBAL array, shaped (Nz, Ny, Nx), and
     scatters each rank's slab out of it -- the SAME array on every rank.
     The IC below is built once, with numpy, on the global grid, so there
     is no local index left to get wrong.

  2. EVERY COLLECTIVE CALL IS CALLED BY EVERY RANK. `step()`,
     `lyapunov()`, `write()` and `gather()` reduce or communicate across
     ranks in Python too. A collective inside `if alouette.rank() == 0:`
     deadlocks, and no binding can detect that. The shape used below is
     the safe one: collectives first, prints inside the rank guard after.

  3. THE WRITER PICKS .vti vs .pvti BY ITSELF. One rank writes one .vti
     per frame; more ranks write the .pvti mosaic plus the per-rank piece
     files. Nothing below branches on np for that. `OutputSeries` takes
     the solver, so the grid description and the communicator come from
     the solver and cannot be passed wrong.

RUN IT (from the repository root, with the spack-env Python)
-----------------------------------------------------------
    export PYTHONPATH=$PWD/build/python
    # the serial reference
    OMP_NUM_THREADS=1 python examples/07_parallel_output/parallel_output.py 600
    # the same run on 4 ranks (OMP_NUM_THREADS=1 is NOT optional)
    OMP_NUM_THREADS=1 mpirun -x OMP_NUM_THREADS=1 -np 4 \
        python examples/07_parallel_output/parallel_output.py 600
    # the REAL VTK reader, not a text scan
    ./scripts/verify_vti.sh out_parallel_np4

argv[1] is a step-count override (default 600, the C++ example's count).
The output directory is chosen by np -- `out_parallel_np1`,
`out_parallel_np4` -- mirroring the two C++ command lines. The final F
must agree between the two runs to roundoff: the decomposition is a
numerical device, not physics. (The wave is the same formula evaluated
with numpy rather than libm, so the Python state matches the C++ run only
to floating-point; the across-np check is the one that must hold.)

RANK CEILING: in 2D, np <= min(Nx, Ny) = 128 here. Beyond that the backend
refuses (docs/HEFFTE_LIMITATION.md). `OMP_NUM_THREADS=1` on mpirun is not
optional on a small box: Kokkos' OpenMP backend otherwise starts one
thread per core in EVERY rank, and the run thrashes instead of scaling.
"""
import sys

import numpy as np

import alouette

KN = 128          # Cells per axis (the C++ example's kN).
KL = 64.0         # Domain [0, 64)^2.
KDT = 0.05        # Time step.
SNAP_EVERY = 30   # Steps between frames.
STEPS_DEFAULT = 600
A1 = 0.25         # Amplitudes of the two modes of the IC; both are inside
A2 = 0.25         # the spinodal band (k < sqrt(1/(2 kappa)) = 2).


def wave_ic(nx, ny, lx, ly):
    """The C++ example's deterministic two-mode wave, on the GLOBAL grid.

    No noise: np = 1 and np = 4 start from the same state, which is what
    makes the decomposition-safety check unambiguous. Both cosines are
    periodic on the box, so the exact spectral Lyapunov sees no seam.

    :param nx: Global extent along x.
    :param ny: Global extent along y.
    :param lx: Global domain length along x.
    :param ly: Global domain length along y.
    :return: A (ny, nx) array; the caller reshapes to the (Nz, Ny, Nx)
        global convention set_field expects.
    """
    x = np.arange(nx) * (lx / nx)
    y = np.arange(ny) * (ly / ny)
    wave = (A1 * np.cos(2.0 * np.pi * x / lx)[None, :]
            * np.cos(2.0 * np.pi * y / ly)[:, None]
            + A2 * np.cos(4.0 * np.pi * x / lx)[None, :]
            * np.cos(4.0 * np.pi * y / ly)[:, None])
    return wave


def run(steps):
    """The seven steps, unchanged from C++/example 01.

    :param steps: Number of time steps to take.
    """
    rank = alouette.rank()
    nranks = alouette.size()
    out_dir = f"out_parallel_np{nranks}"

    # ---- 1. model ----------------------------------------------------------
    model = alouette.Model("spinodal_ch")

    # ---- 2. grid -----------------------------------------------------------
    # The GLOBAL box. 2D is Nz = 1; the solver copies it and fills in this
    # rank's pencil decomposition.
    grid = alouette.Grid(nx=KN, ny=KN, lx=KL, ly=KL)

    # ---- 3. solver ---------------------------------------------------------
    solver = alouette.Solver(grid, model, dt=KDT)

    # Every rank reports its own slab once. This is the ONE place where
    # per-rank output is the point: it makes the decomposition visible.
    # `solver.field(0)` is THIS rank's (Nz, Ny, Nx) slab, NOT the global
    # array -- only `gather(0)` returns the global one, and only on rank 0.
    slab = solver.field(0)
    print(f"  rank {rank}/{nranks}: slab = "
          f"[{solver.local_x0()}..{solver.local_x0() + slab.shape[2] - 1}] x "
          f"[{solver.local_y0()}..{solver.local_y0() + slab.shape[1] - 1}] "
          f"(local {slab.shape[2]}x{slab.shape[1]})")

    # ---- 4. initial state --------------------------------------------------
    # One GLOBAL array, the same on every rank; set_field scatters it into
    # this rank's slab. The C++ `init_wave` loop over local indices with
    # global coordinates is what this replaces.
    solver.set_field(0, wave_ic(KN, KN, KL, KL)[None, :, :])

    # ---- 5. output ---------------------------------------------------------
    out = alouette.OutputSeries(out_dir, "parallel", solver)
    out.add("phi", 0)

    # Collective: every rank must call lyapunov(); only rank 0 prints.
    F0 = solver.lyapunov()
    if rank == 0:
        print(f"parallel_output: {KN}x{KN}, L={KL:g}, dt={KDT:g}, "
              f"steps={steps}")
        print(f"  F(0) = {F0:.12g}")

    # ---- 6. time loop ------------------------------------------------------
    for n in range(steps):
        solver.step()
        if (n + 1) % SNAP_EVERY == 0:
            out.write(solver.time())   # collective: EVERY rank calls it

    # ---- 7. final report ---------------------------------------------------
    F1 = solver.lyapunov()             # collective
    u = solver.gather(0)               # collective; global array on rank 0
    if rank == 0:
        # rank 0 is the only rank that HAS `u`; branching on the USE of a
        # return value is safe because the call itself already happened on
        # every rank.
        mean = float(np.mean(u))
        print(f"  F({steps}) = {F1:.12g}  (compare across np: must agree)")
        print(f"  mean phi = {mean:.12g}  (conserved)")
        print(f"  wrote {out.frame_count()} frames + {out.collector_path()}")
        print(f"  verify with:  ./scripts/verify_vti.sh {out_dir}")


def main(argv):
    """Entry point: init, run, finalize.

    The objects are created inside run() so that they are dead when
    finalize() is called: the binding's finalize() is strict and refuses
    while a Solver/OutputSeries is alive (destroying one under a live
    Kokkos view would be undefined behaviour).

    :param argv: sys.argv[1:]; argv[0] is an optional step count.
    :return: The process exit code.
    """
    alouette.init()
    rc = 0
    try:
        steps = int(argv[0]) if argv else STEPS_DEFAULT
        run(steps)
    except Exception as exc:
        print(f"parallel_output: {exc}", file=sys.stderr)
        rc = 1
    alouette.finalize()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
