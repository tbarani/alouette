#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file output_provider_throw.py
\brief A03 (the 2026-11-09 audit): a derived-field provider that RAISES on one
       rank is refused, collectively, on every rank (m8.output_provider_throw,
       run under `mpirun -np 2`).
\author Tommaso Barani

WHY THIS CHECK EXISTS. `OutputSeries::write` coordinates a provider's `false`
return across ranks (F07 of the 2026-10-18 audit), but it did not cover a
provider that THROWS. A Python callback raising `ValueError` on one rank used
to unwind that rank while its peers entered the writer's collective halo
exchange: a hang, not an error. The fix catches inside the per-entry loop and
reduces through `core::collective_failure`, so every rank raises the SAME
`RuntimeError` naming the first failing rank and the derived field.

TWO LEGS, because both cross the same seam differently:
  (a) the callback raises `ValueError`: pybind11 translates it to
      `py::error_already_set`, which `src/python/output.cxx` converts to a
      `std::runtime_error` before `OutputSeries::write` sees it;
  (b) the callback returns a non-boolean: a list: so `rv.cast<bool>()`
      throws `py::cast_error` on the rank that returned it.

WHY A HANG FAILS THE CHECK. The ctest entry carries a bounded TIMEOUT; a
regression that loses the coordination leaves rank 0 blocked in the halo
exchange and the entry fails on time, while every assertion below is also
checked on EACH rank (each rank prints its own verdicts and exits non-zero on
its own failure, which mpirun propagates). No mpi4py is used, matching the
other M8 MPI checks: the SPMD script is identical on every rank.
"""
import os
import shutil
import sys

import numpy as np

import alouette

# A small plane: the check is about the exception path, not the physics.
NX = 16
NY = 16
NZ = 1
DT = 0.01
SHAPE = (NZ, NY, NX)

_failures = 0
_checks = 0


def check(ok, label, detail=None):
    """Print one verdict line; count failures.

    :param ok: The verdict.
    :param label: One-line description of the condition.
    :param detail: Extra text printed when the check fails.
    :return: `ok`, coerced to bool.
    """
    global _failures, _checks
    _checks += 1
    if ok:
        print("ok    " + label, flush=True)
    else:
        print("FAIL  " + label, flush=True)
        if detail:
            print("      " + str(detail), flush=True)
        _failures += 1
    return bool(ok)


def run_leg(rank, solver, leg, provider, expected_substrings):
    """Run one throwing-provider leg and check the coordinated refusal.

    :param rank: This rank (used for the injected fault and the messages).
    :param solver: The live Solver.
    :param leg: Short leg name ("raise" or "nonbool"), part of the directory.
    :param provider: The callable registered with add_derived.
    :param expected_substrings: Message parts the refusal must carry on EVERY
        rank, in addition to "rank 1" and the derived field name.
    :return: None.
    """
    directory = "out_provider_throw_" + leg
    frame_path = os.path.join(directory, "throw_000000.vti")
    # Rank 0 clears a previous run's directory BEFORE the series constructor
    # (whose rank-0 mkdir is followed by an internal barrier), so a stale
    # frame cannot make the file-absence check pass or fail for the wrong
    # reason.
    if rank == 0:
        shutil.rmtree(directory, ignore_errors=True)

    series = alouette.OutputSeries(directory, "throw", solver)
    series.add("phi", 0)
    series.add_derived("throwing_field", provider)

    caught = None
    try:
        series.write(0.0)
    except Exception as exc:  # noqa: BLE001 - the type IS the assertion
        caught = exc

    if caught is None:
        check(False, leg + ": write() did not raise")
    else:
        check(isinstance(caught, RuntimeError),
              leg + ": the coordinated refusal is a RuntimeError",
              "raised {0}: {1}".format(type(caught).__name__, caught))
        text = str(caught)
        check("rank 1" in text,
              leg + ": the message names the failing rank",
              "message: {0}".format(text))
        check("the derived field 'throwing_field'" in text,
              leg + ": the message names the derived field",
              "message: {0}".format(text))
        for part in expected_substrings:
            check(part in text,
                  leg + ": the message carries {0!r}".format(part),
                  "message: {0}".format(text))
        print("      [{0}] {1}".format(rank, text), flush=True)

    check(series.frame_count() == 0,
          leg + ": no frame counter advance despite the refusal",
          "frame_count() = {0}".format(series.frame_count()))
    check(not os.path.exists(frame_path),
          leg + ": no frame file exists despite the refusal",
          "found {0}".format(frame_path))
    # Break the exception -> traceback -> frame -> locals cycle before the
    # series is dropped: the caught RuntimeError's traceback references this
    # frame, which references `series`, so without this the strict
    # finalize() would still see a live OutputSeries.
    caught = None
    del series


def main(argv):
    """Run both legs under MPI; every rank executes this identical script.

    :param argv: Unused (the ctest entry passes none).
    :return: 0 when every rank's checks pass, 1 otherwise.
    """
    del argv
    alouette.init()
    rank = alouette.rank()
    size = alouette.size()
    print("m8.output_provider_throw: np={0}, rank={1}".format(size, rank),
          flush=True)
    if size != 2:
        print("FAIL: this check is registered at np=2 (a rank-local fault "
              "needs a peer)", flush=True)
        alouette.finalize()
        return 1

    grid = alouette.Grid(nx=NX, ny=NY, lx=float(NX), ly=float(NY))
    model = alouette.Model("spinodal_ch")
    solver = alouette.Solver(grid, model, dt=DT)
    solver.set_field(0, np.full(SHAPE, 0.5))

    # Leg (a): the callback RAISES a ValueError on rank 1 only.
    def raising_provider(view):
        if rank == 1:
            raise ValueError("boom on rank 1")
        view[...] = 1.0
        return True

    run_leg(rank, solver, "raise", raising_provider,
            ("the Python provider raised", "ValueError", "boom on rank 1"))

    # Leg (b): the callback returns a non-boolean (a list) on rank 1 only, so
    # rv.cast<bool>() throws py::cast_error there. (None would NOT throw: the
    # bool caster converts it to False, which is the `return false` path.)
    def nonbool_provider(view):
        if rank == 1:
            return [1, 2]
        view[...] = 2.0
        return True

    run_leg(rank, solver, "nonbool", nonbool_provider,
            ("the Python provider raised", "cast"))

    del solver
    del model
    alouette.finalize()

    if _failures:
        print("FAIL: m8.output_provider_throw: {0} of {1} checks failed on "
              "rank {2}".format(_failures, _checks, rank), flush=True)
        return 1
    print("PASS: m8.output_provider_throw: {0} checks on rank {1}".format(
        _checks, rank), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
