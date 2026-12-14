#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file rank_invariance.py
\brief M8.2 check 4 (`m8.rank_invariance_{1,2,4}`): the binding's transfer
       layer and collective path are invariant under the MPI rank count --
       fields BIT-EXACT, lyapunov to a documented rel <= 1e-12.
\author Tommaso Barani

Two modes, one problem. `--anchor` is the np=1 entry (ctest FIXTURES_SETUP
`m8_np1_anchor`): it evolves 100 steps of spinodal_ch on a 64x64 grid
(L = 2*pi, dt = 0.05), verifies its own set_field -> gather identity BEFORE
stepping, and writes the anchor artifacts under CWD/m8_np1/ (ctest runs the
Python entries with CWD = build/tests):

    m8_np1/u0.npy       the analytic deterministic IC, as set
    m8_np1/final.npy    the global final field, after 100 steps
    m8_np1/scalars.txt  "F <hexfloat>" and "mean <hexfloat>"

The default mode is the np=2 / np=4 entry (ctest FIXTURES_REQUIRED
`m8_np1_anchor`; launched through `mpirun -x OMP_NUM_THREADS=1`): every rank
loads the SAME anchor files -- the replicated-global convention set_field
rides on -- evolves the identical problem, and compares.

Why the comparison is the check (docs/DESIGN_M8_PYTHON.md sec 4.3, Fact 3).
The binding adds no arithmetic: set_field is a memcpy of each rank's own box
out of the replicated global array, gather is a point-to-point box assembly
on rank 0. Therefore the np>1 global field must reproduce the np=1 anchor
BIT-FOR-BIT, and the np=1 set_field -> gather identity must hold at every np.
A tolerance here would hide exactly the bug this check exists to catch, the
`oy0` class: a gather that ignores slab origins cannot reproduce the np=1
global field, so the comparison is its own negative control -- no
deliberately broken variant is needed (design sec 4.3).

lyapunov() is the ONE non-bit comparison in M8, and only because it is an
MPI_Allreduce whose summation order changes with the rank count; the reason
is repeated at the comparison site. The fields stay byte-for-byte.

SPMD rule (design sec 4.6): every rank runs the same calls. step(), gather()
and lyapunov() are COLLECTIVE and are called unconditionally on ALL ranks
here; rank branching happens ONLY around printing, file writes and
comparisons, never around a call. A collective called on a subset of ranks
deadlocks and no binding can detect it: copy this file's structure, not an
`if rank == 0:` around step(). set_field() is not collective (the data is
replicated) but is called on every rank anyway, because every rank copies
its own box out of the same global array. gather() is called on every rank
and its return value is USED only on rank 0 (None elsewhere).

Failure propagation without mpi4py: a rank that finds a mismatch prints the
diagnosis (rank 0 for the field comparisons, which only rank 0 can see) and
exits 1; mpirun propagates the job's non-zero exit code, so ctest sees the
failure. No mpi4py is used or needed.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

import alouette

# ---- the pinned problem: identical in both modes --------------------------
# spinodal_ch, 64x64, L = 2*pi, dt = 0.05, 100 steps. The point is the
# comparison, not the physics: 100 steps keeps the check cheap while still
# exercising the full FFT/step path at every np.
MODEL_NAME = "spinodal_ch"
NX = 64
NY = 64
NZ = 1
LX = 2.0 * math.pi
LY = 2.0 * math.pi
DT = 0.05
STEPS = 100

# Anchor artifacts, relative to the CWD (ctest runs with CWD = build/tests).
# The np=1 FIXTURES_SETUP writes them; the mpirun entries require it.
ANCHOR_DIR = Path("m8_np1")
U0_FILE = ANCHOR_DIR / "u0.npy"
FINAL_FILE = ANCHOR_DIR / "final.npy"
SCALARS_FILE = ANCHOR_DIR / "scalars.txt"

# The one non-bit comparison in M8: lyapunov() is an MPI_Allreduce, whose
# summation order changes with the rank count. 1e-12 relative is the bound
# fixed by the design (docs/DESIGN_M8_PYTHON.md sec 4.3, docs/HANDOVER_M8.md check
# 4); the field comparisons are byte-for-byte and this bound does not touch
# them.
F_REL_TOL = 1e-12


def initial_condition():
    """Build the deterministic analytic spinodal IC, shaped (NZ, NY, NX).

    Computed from integer indices only -- no RNG, no rank-dependent input --
    so the anchor and every mpirun entry start from a bit-identical state:

        u0[0, j, i] = 0.3 + 0.1 * sin(2*pi*i/NX) * cos(2*pi*j/NY)

    :return: a C-contiguous float64 array of shape (NZ, NY, NX).
    """
    ix, iy = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    u = (0.3
         + 0.1 * np.sin(2.0 * np.pi * ix / NX)
         * np.cos(2.0 * np.pi * iy / NY))
    return u.reshape(NZ, NY, NX)


def build_solver():
    """Construct the pinned model/grid/solver triple.

    The solver (pybind11 keep_alive) holds the model alive; returning all
    three lets the caller drop them explicitly before the strict
    alouette.finalize(), so a keep_alive leak would surface as a refused
    finalize() rather than pass silently.

    :return: (model, grid, solver) for the pinned problem.
    """
    model = alouette.Model(MODEL_NAME)
    grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
    solver = alouette.Solver(grid, model, dt=DT)
    return model, grid, solver


def field_mismatch_message(computed, expected, what):
    """Describe the first difference of two (NZ, NY, NX) float64 arrays.

    The comparison is byte-for-byte: a uint64 view of the C-contiguous
    storage is exactly the bytes tobytes() yields, so the check also pins
    signed zeros and NaN payloads that a value comparison would let through.
    This is the strongest possible transfer check (design Fact 3).

    :param computed: The array produced by this process.
    :param expected: The reference array (the analytic IC, or the anchor).
    :param what: Context for the message, e.g. "set_field -> gather at np=4".
    :return: None when bit-identical, else a message naming the first
             differing element and both hex values.
    """
    ca = np.ascontiguousarray(computed)
    cb = np.ascontiguousarray(expected)
    if ca.shape != cb.shape:
        return ("{0}: shape mismatch: computed {1} vs reference {2}".format(
            what, ca.shape, cb.shape))
    cf = ca.reshape(-1)
    rf = cb.reshape(-1)
    bad = np.flatnonzero(cf.view(np.uint64) != rf.view(np.uint64))
    if bad.size == 0:
        return None
    idx = int(bad[0])
    i = idx % NX
    j = (idx // NX) % NY
    k = idx // (NX * NY)
    return (
        "{0}: byte comparison failed: {1} of {2} doubles differ; first at "
        "flat index {3} (k={4}, j={5}, i={6}): computed {7!r} ({8}) != "
        "reference {9!r} ({10})".format(
            what, int(bad.size), cf.size, idx, k, j, i,
            float(cf[idx]), float(cf[idx]).hex(),
            float(rf[idx]), float(rf[idx]).hex()))


def identity_failure(computed, expected, what):
    """np.array_equal AND byte equality of two fields; message or None.

    The check's identity checks are stated as "np.array_equal and byte
    equality". Byte equality is the stronger of the two (it also pins the
    sign of zero and NaN payloads), so it is what the failure message
    reports; np.array_equal is kept literally in the condition.

    :param computed: The array produced by this process.
    :param expected: The reference array.
    :param what: Context for the message.
    :return: None when identical, else a failure message.
    """
    message = field_mismatch_message(computed, expected, what)
    if message is None:
        if np.array_equal(computed, expected):
            return None
        return ("{0}: np.array_equal is False although the bytes are "
                "identical (NaN payloads?)".format(what))
    return message


def lyapunov_relative_error(computed, reference):
    """Relative difference of two Lyapunov values, safe at reference 0.

    :param computed: The np>1 value from solver.lyapunov().
    :param reference: The np=1 anchor value parsed from scalars.txt.
    :return: abs(computed - reference) / max(abs(reference), tiny).
    """
    return abs(computed - reference) / max(abs(reference), sys.float_info.min)


def parse_scalars(path):
    """Parse the anchor's `name <hexfloat>` lines into a dict.

    Hexfloat (float.hex() / float.fromhex()) crosses the process boundary
    exactly: a decimal round trip could lose a bit, and this value is
    compared against.

    :param path: The scalars.txt path.
    :return: {"F": float, "mean": float}.
    :raises ValueError: when the file carries no "F" line.
    """
    values = {}
    for line in path.read_text(encoding="ascii").splitlines():
        parts = line.split()
        if len(parts) == 2:
            values[parts[0]] = float.fromhex(parts[1])
    if "F" not in values:
        raise ValueError(
            "anchor file {0} has no 'F <hexfloat>' line".format(path))
    return values


def run_anchor():
    """np=1 side: evolve, verify the identity, write the m8_np1/ artifacts.

    :return: 0 on success, 1 on a mismatch or a misuse of the mode.
    """
    alouette.init()
    rank = alouette.rank()
    if alouette.size() != 1:
        if rank == 0:
            print("m8.rank_invariance --anchor is the np=1 anchor: it writes "
                  "the files the mpirun entries compare against, so a "
                  "multi-rank --anchor run would mislabel its output as "
                  "np=1. Run it without mpirun.", file=sys.stderr)
        return 1

    u0 = initial_condition()
    model, grid, solver = build_solver()
    solver.set_field(0, u0)

    # Identity BEFORE stepping: self-contained at any np, and it must hold at
    # np=1 by construction, so a failure here is a transfer bug and nothing
    # else. gather() is COLLECTIVE: every rank calls it; only rank 0 has a
    # non-None return to compare.
    g0 = solver.gather(0)
    if rank == 0:
        msg = identity_failure(
            g0, u0, "set_field(0, u0) -> gather(0) before stepping (np=1)")
        if msg is not None:
            print("m8.rank_invariance: " + msg, file=sys.stderr)
            return 1

    for _ in range(STEPS):
        solver.step()          # COLLECTIVE: every rank.
    F = solver.lyapunov()      # COLLECTIVE: every rank.

    g1 = solver.gather(0)      # COLLECTIVE: every rank.

    if rank == 0:
        ANCHOR_DIR.mkdir(exist_ok=True)
        np.save(U0_FILE, u0)
        np.save(FINAL_FILE, g1)
        SCALARS_FILE.write_text(
            "F {0}\nmean {1}\n".format(float(F).hex(),
                                       float(g1.mean()).hex()),
            encoding="ascii")

    del g0, g1, solver, model, grid
    alouette.finalize()
    if rank == 0:
        print("PASS m8.rank_invariance (--anchor, np=1): set_field -> "
              "gather(0) identity bit-exact; {0} steps of {1}; F={2!r}; "
              "wrote {3}/ (u0.npy, final.npy, scalars.txt)".format(
                  STEPS, MODEL_NAME, F, ANCHOR_DIR))
    return 0


def run_check():
    """np>1 side: reload the anchor, evolve identically, compare.

    :return: 0 on success (rank 0 prints PASS), 1 on any mismatch.
    """
    alouette.init()
    rank = alouette.rank()
    np_size = alouette.size()

    # Every rank loads the anchor. set_field's replicated-global convention
    # needs the same global array in every process, and the F comparison
    # needs the anchor scalar on every rank (so ANY rank can exit 1 below).
    missing = [str(p) for p in (U0_FILE, FINAL_FILE, SCALARS_FILE)
               if not p.is_file()]
    if missing:
        if rank == 0:
            print("m8.rank_invariance: anchor file(s) missing from the "
                  "current directory ({0!s}): {1}. The np=1 FIXTURES_SETUP "
                  "entry (`--anchor`) must run first, with CWD = "
                  "build/tests.".format(Path.cwd(), ", ".join(missing)),
                  file=sys.stderr)
        return 1
    u0 = np.load(U0_FILE)
    anchor = parse_scalars(SCALARS_FILE)

    model, grid, solver = build_solver()
    solver.set_field(0, u0)

    g0 = solver.gather(0)      # COLLECTIVE: every rank.
    if rank == 0:
        msg = identity_failure(
            g0, u0, "set_field(0, u0) -> gather(0) at np={0} before "
            "stepping".format(np_size))
        if msg is not None:
            print("m8.rank_invariance: " + msg, file=sys.stderr)
            # Rank 0 exits 1; mpirun tears the job down. Non-zero ranks
            # cannot be told (no mpi4py by design) and will be killed by
            # mpirun's process-exit detection.
            return 1

    for _ in range(STEPS):
        solver.step()          # COLLECTIVE: every rank.
    F = solver.lyapunov()      # COLLECTIVE: every rank.

    # F invariance is checked on ALL ranks: every rank holds the Allreduce
    # result, so any rank can exit 1; the diagnostic is printed by rank 0.
    #
    # This is the ONE non-bit comparison in M8, on purpose: lyapunov() is an
    # MPI_Allreduce, and a floating-point sum's result depends on the
    # summation order, which is a function of the rank count. The FIELDS are
    # unaffected by this: the per-slab step arithmetic is identical and the
    # fields below are compared byte-for-byte. rel <= 1e-12 is the bound
    # fixed in the design; nothing here loosens the field comparisons.
    rel = lyapunov_relative_error(F, anchor["F"])
    if rank == 0:
        print("  F invariance: np={0} computed={1!r} reference={2!r} "
              "rel={3:.3e} {4}".format(
                  np_size, F, anchor["F"], rel,
                  "ok" if rel <= F_REL_TOL else "FAIL"))
    if not (rel <= F_REL_TOL):
        if rank != 0:
            print("m8.rank_invariance: F mismatch on rank {0}: computed "
                  "{1!r} reference {2!r} rel={3:.3e} > {4:g}".format(
                      rank, F, anchor["F"], rel, F_REL_TOL),
                  file=sys.stderr)
        return 1

    g1 = solver.gather(0)      # COLLECTIVE: every rank.
    if rank == 0:
        reference = np.load(FINAL_FILE)
        msg = field_mismatch_message(
            g1, reference,
            "gather(0) after {0} steps vs the np=1 anchor at np={1}".format(
                STEPS, np_size))
        if msg is not None:
            print("m8.rank_invariance: " + msg + "\n  (the np=1 result is "
                  "itself anchored by m8.serial_equivalence and "
                  "m8.cli_reproduction; a mismatch here is a transfer-layer "
                  "origin/stride bug, not physics)", file=sys.stderr)
            return 1

    del g0, g1, solver, model, grid
    alouette.finalize()
    if rank == 0:
        print("PASS m8.rank_invariance (np={0}): set_field -> gather(0) "
              "identity bit-exact; {1} steps of {2}; F rel={3:.3e} <= {4:g}; "
              "final field bit-identical to the np=1 anchor".format(
                  np_size, STEPS, MODEL_NAME, rel, F_REL_TOL))
    return 0


def main(argv):
    """Dispatch: `--anchor` (np=1, FIXTURES_SETUP) or the np>1 comparison.

    :param argv: The command-line arguments (sys.argv[1:]).
    :return: The process exit code (0 pass, 1 failure).
    """
    parser = argparse.ArgumentParser(
        description="M8.2 check 4: rank invariance of the Python binding's "
                    "transfer layer and collectives.")
    parser.add_argument(
        "--anchor", action="store_true",
        help="run the np=1 anchor side: evolve, verify the set_field -> "
             "gather identity, write m8_np1/ (ctest FIXTURES_SETUP "
             "m8_np1_anchor).")
    args = parser.parse_args(argv)
    if args.anchor:
        return run_anchor()
    return run_check()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
