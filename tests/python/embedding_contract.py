#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file embedding_contract.py
\brief M8 gate 7 (`m8.embedding_contract`): the embedding and shutdown
       contract of the Python binding -- the exit paths of
       docs/DESIGN_M8_PYTHON.md sec 4.4, one subprocess each.
\author Tommaso Barani

The hazard this gate exists for. A Kokkos View destructor that runs after
Kokkos::finalize is undefined behaviour, and a Python interpreter tears
module objects down AFTER the atexit hooks run. A binding that
"finalizes at exit" unconditionally therefore ships a crash-on-exit that
fires only when a solver is still alive -- precisely the crash the design
forbids. The C++ analogue is tests/test_runtime_contract.cxx
(`runtime.init_contract`).

The contract (docs/DESIGN_M8_PYTHON.md sec 4.4), pinned case by case:

  (a) Ownership. MPI brought up by the embedder (mpi4py, a scheduler) is
      never torn down: alouette.init() no-ops on it and a following
      alouette.finalize() tears down nothing it does not own.
  (b) Exit with nothing live. The module's atexit hook finalises cleanly,
      with no live-object warning.
  (c) Exit with live objects. The hook warns, naming them, SKIPS the
      finalize (destroying them at exit would be the UB above), and the
      process still exits 0.
  (d) Owned-teardown terminality. After an init -> finalize that tore down
      a runtime alouette OWNS, a second init must REFUSE with a clear
      RuntimeError, never abort inside Kokkos (Kokkos 4.7 cannot be
      re-initialised; measured). Cycling stays legal only when the host
      owns the runtime and nothing was torn down.
  (e) A fresh import of the module does not bring MPI up (init is
      explicit).

  (f) Liveness after an OWNED teardown. After init -> finalize that tore a
      runtime alouette OWNS, the process has MPI FINALISED and the backend
      gone; every guard that probed only MPI_Initialized used to pass.
      Measured before the fix: rank() then aborted inside MPI ("The
      MPI_Comm_rank() function was called after MPI_FINALIZE was invoked.
      ... Your MPI job will now abort.", exit 1). The contract: the
      library's own guard refuses with RuntimeError naming the caller, exit
      0, no MPI abort; Solver construction rides the same guard
      (require_init("Solver")), checked here as the second caller.

  (g) Liveness with FOREIGN MPI. mpi4py owns MPI and stays up; alouette's
      init() no-ops on the foreign communicator and owns only the backend,
      so finalize() tears the backend down while MPI remains live. Measured
      before the fix: rank() silently returned 0 on the dead backend. The
      contract: RuntimeError (the backend is gone -- MPI alive is not
      enough), while mpi4py's MPI is untouched on both sides of the call.

  (h) Externally finalised MPI. An embedder may init AND finalise MPI
      before calling alouette; nobody owns it. Measured before the fix:
      alouette.init() silently succeeded and the process was handed a dead
      runtime. The contract: Runtime::init refuses with a clear
      RuntimeError BEFORE it touches Kokkos, cleanly, exit 0.

Why one subprocess per case. These are PROCESS-EXIT behaviours -- exit
code, atexit ordering, teardown after finalize -- and MPI allows exactly
one MPI_Init per process, so they cannot share one interpreter. Each case
runs as `sys.executable -c SNIPPET`; the return code AND stdout/stderr
markers are asserted. A hang is a failure (per-case timeout below).

The mpi4py confound, measured (2026-10-13, mpi4py 4.1.1). mpi4py
initialises MPI at import time by default (`mpi4py.rc.initialize` is
True). Two consequences the specced snippets did not account for: (i) an
explicit `MPI.Init()` after `from mpi4py import MPI` would be a FATAL
second init -- OpenMPI 4.1.8 aborts, it does not error-return -- and
(ii) `MPI.Is_initialized()` is already True after the mpi4py import
alone, before alouette is imported at all. Cases (a) and (e) therefore
set `mpi4py.rc.initialize = False` BEFORE the first `from mpi4py import
MPI`: (a) so the explicit MPI.Init() is the first, mpi4py-owned init --
the sequence the case is meant to exercise -- and (e) so the assertion
measures whether importing alouette brings MPI up rather than whether
importing mpi4py does. No assertion is weakened by this; the confound is
removed.

Two measured amplifications, both pinned below. OpenMPI's
`MPI.Is_initialized()` stays True even after MPI_Finalize (measured:
init = True, fin = True), so case (a) also asserts `not
MPI.Is_finalized()` -- without it the specced assertion could not notice
a foreign-MPI teardown. And case (c) names the expected message
explicitly (live count + Solver/OutputSeries + skipped), so a warning
that says anything else still fails.

Status (2026-10-13): this gate was red on (c) and (d) against the first
frozen module, for two real defects it is credited with finding. (c): the
live-object counter lived in an anonymous namespace in
src/python/bindings.h -- ONE COPY PER TRANSLATION UNIT once inlined, so
the strict finalize() and the atexit hook always saw zero; the hook then
finalised Kokkos under a live Solver and the process died of the very UB
this contract forbids (SIGABRT). Fixed: the counter is an inline variable,
one shared entity. (d): Kokkos 4.7 refuses a second initialize() after
finalize() ("Kokkos can be initialized at most once"), so the original
"cycling stays clean" wording was not implementable; Runtime::init now
refuses a re-init after an OWNED teardown with a clear
std::runtime_error (docs/DESIGN_M8_PYTHON.md sec 4.4 amended). The
assertions below are the CONTRACT: do not loosen them to match the
behaviour; fix the binding.

The script exits 0 only when every case passes, 1 otherwise. It is a
plain script, not unittest: it is a driver for subprocesses.
"""
import os
import subprocess
import sys

# Seconds per case. A hang is a contract violation (the atexit path must
# terminate by itself), so a timeout is a FAIL, not an infinite wait.
CASE_TIMEOUT_S = 120

# The module's atexit warning (src/python/module.cxx). Case (c) asserts
# these markers rather than mere non-emptiness: "warned" must mean this
# warning, not e.g. an OpenMPI teardown note.
_WARNING_LIVE = "live"
_WARNING_NAMES = "Solver/OutputSeries"
_WARNING_SKIPPED = "skipped"
_WARNING_ORIGIN = "alouette:"

# ---------------------------------------------------------------------
# The case snippets. Each runs on a genuinely fresh interpreter: that is
# the only place these exit behaviours are observable. Comments inside
# the snippets are deliberate -- they are the rationale a reader of a
# failure needs.
# ---------------------------------------------------------------------

# (a) mpi4py owns MPI; alouette owns nothing and finalises nothing of it.
# `rc.initialize = False` is REQUIRED: mpi4py's import auto-initialises
# MPI by default, and an explicit MPI.Init() after that is a fatal second
# init in OpenMPI. The switch makes the explicit call the first one.
_SNIPPET_A = """\
import mpi4py
mpi4py.rc.initialize = False   # else the mpi4py import initialises MPI
from mpi4py import MPI
MPI.Init()                     # from here on, mpi4py owns MPI
import alouette
alouette.init()                # must no-op on foreign MPI
alouette.finalize()            # must tear down nothing it does not own
assert MPI.Is_initialized()
assert not MPI.Is_finalized()  # the unambiguous "still up" probe: OpenMPI
                               # keeps Is_initialized True after Finalize
print("OK")
"""

# (b) Clean exit with nothing live: the module's atexit hook finalises.
# No finalize() call here on purpose -- the hook is the thing under test.
_SNIPPET_B = """\
import alouette
alouette.init()
print("OK")
"""

# (c) Exit with a live Solver: the hook must warn, name it, skip the
# finalize and still exit 0. `s` is left to the interpreter on purpose --
# destroying it here would test nothing.
_SNIPPET_C = """\
import alouette
alouette.init()
s = alouette.Solver(
    alouette.Grid(nx=16, ny=16, lx=1.0, ly=1.0),
    alouette.Model("spinodal_ch"), dt=0.01)
print("OK")
"""

# (d) An owned teardown is terminal: a second init must refuse CLEARLY.
# Kokkos 4.7 cannot be re-initialised; the failure this replaces was an
# abort INSIDE Kokkos::initialize, which is not a refusal.
_SNIPPET_D = """\
import alouette
alouette.init()
alouette.finalize()
try:
    alouette.init()
except RuntimeError as e:
    msg = str(e)
    assert "terminal" in msg or "re-initialis" in msg, msg
    print("OK")
else:
    raise AssertionError("init after an owned finalize did not refuse")
"""

# (e) Importing alouette must NOT initialise MPI: init() is explicit.
# Imported FIRST, so a True answer could only come from alouette; the
# rc switch removes mpi4py's own auto-init from the measurement.
_SNIPPET_E = """\
import alouette
import mpi4py
mpi4py.rc.initialize = False   # else the mpi4py import initialises MPI
from mpi4py import MPI
assert not MPI.Is_initialized()
print("OK")
"""

# (f) Liveness after an OWNED teardown (F11 of
# docs/CODE_AUDIT_2026-10-18.md). Before the fix this snippet died with
# "MPI_Comm_rank() ... was called after MPI_FINALIZE was invoked" -> MPI
# abort, exit 1: the guard only probed MPI_Initialized. Both callers are
# checked: rank() and the Solver constructor (require_init("Solver")).
_SNIPPET_F = """\
import alouette
alouette.init()
alouette.finalize()
for what, call in (
    ("rank()", lambda: alouette.rank()),
    ("Solver()", lambda: alouette.Solver(
        alouette.Grid(nx=8, ny=8, lx=1.0, ly=1.0),
        alouette.Model("spinodal_ch"), dt=0.01)),
):
    try:
        call()
    except RuntimeError as e:
        msg = str(e)
        assert "live alouette runtime" in msg, msg
        assert "finalis" in msg, msg
        assert what.split("(")[0] in msg, msg   # the message names the caller
        print("OK " + what)
    else:
        raise AssertionError(what + " after an owned finalize did not refuse")
"""

# (g) Liveness with FOREIGN MPI: mpi4py's MPI must stay up and usable
# around the refusal. Before the fix rank() returned 0 on the dead backend
# (MPI_Initialized was still True). The backend is what died here, so the
# refusal must come from the backend probe, not the MPI probe.
_SNIPPET_G = """\
import mpi4py
mpi4py.rc.initialize = False   # else the mpi4py import initialises MPI
from mpi4py import MPI
MPI.Init()                     # from here on, mpi4py owns MPI
import alouette
alouette.init()                # no-ops on foreign MPI, starts OUR backend
alouette.finalize()            # tears down OUR backend only
assert MPI.Is_initialized() and not MPI.Is_finalized()
try:
    alouette.rank()
except RuntimeError as e:
    msg = str(e)
    assert "live alouette runtime" in msg, msg
    assert "torn down" in msg, msg
    print("OK")
else:
    raise AssertionError(
        "rank() with the backend torn down did not refuse")
assert MPI.Is_initialized() and not MPI.Is_finalized()  # still mpi4py's
"""

# (h) Externally finalised MPI: init() must refuse BEFORE touching Kokkos.
# Before the fix this initialised Kokkos over a finalised MPI and returned
# a dead runtime with no error at all.
_SNIPPET_H = """\
import mpi4py
mpi4py.rc.initialize = False   # else the mpi4py import initialises MPI
from mpi4py import MPI
MPI.Init()
MPI.Finalize()                 # external teardown: nobody owns MPI now
import alouette
try:
    alouette.init()
except RuntimeError as e:
    msg = str(e)
    assert "finalis" in msg, msg
    print("OK")
else:
    raise AssertionError(
        "init() on externally-finalised MPI did not refuse")
"""


class Case:
    """One exit path: a snippet plus the markers it must produce.

    :param cid: Short case id, e.g. "(a)".
    :param title: One-line description for the PASS/FAIL/summary lines.
    :param snippet: The program run via `sys.executable -c`.
    :param stdout_must: Substrings that must appear on the child's stdout.
    :param stderr_must: Substrings that must appear on the child's stderr.
    :param stderr_must_not: Substrings that must NOT appear on stderr.
    :param stderr_note: What the summary table says the stderr carried.
    """

    def __init__(self, cid, title, snippet, stdout_must=(),
                 stderr_must=(), stderr_must_not=(), stderr_note="--"):
        self.cid = cid
        self.title = title
        self.snippet = snippet
        self.stdout_must = tuple(stdout_must)
        self.stderr_must = tuple(stderr_must)
        self.stderr_must_not = tuple(stderr_must_not)
        self.stderr_note = stderr_note


class Result:
    """The outcome of one case's subprocess.

    :param case: The Case that was run.
    :param returncode: The child's exit code (None on timeout/launch error).
    :param stdout: The child's captured stdout.
    :param stderr: The child's captured stderr.
    :param problems: Non-empty when the case failed; one string per
        violated assertion.
    :param timed_out: True when the child had to be killed.
    """

    def __init__(self, case, returncode, stdout, stderr, problems,
                 timed_out=False):
        self.case = case
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.problems = problems
        self.timed_out = timed_out

    @property
    def ok(self):
        """True when no assertion was violated.

        :return: `not problems`.
        """
        return not self.problems


def _as_text(data):
    """Decode TimeoutExpired output, which may still be bytes.

    `subprocess.run(text=True)` decodes only after a successful wait; the
    timeout path can hand back undecoded bytes. Normalise both.

    :param data: str, bytes or None.
    :return: A str (empty for None).
    """
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", "replace")
    return data


def run_case(case):
    """Run one case in a fresh interpreter and check its contract markers.

    :param case: The Case to run.
    :return: A Result with the child's streams and any violated checks.
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-c", case.snippet],
            capture_output=True, text=True, timeout=CASE_TIMEOUT_S,
            env=os.environ.copy())
    except subprocess.TimeoutExpired as exc:
        return Result(
            case, None, _as_text(exc.stdout), _as_text(exc.stderr),
            ["timed out after {0} s (a hang is a contract violation)"
             .format(CASE_TIMEOUT_S)], timed_out=True)
    except OSError as exc:
        return Result(case, None, "", "",
                      ["could not launch the subprocess: {0}".format(exc)])

    problems = []
    if proc.returncode != 0:
        problems.append("exit code {0}, expected 0".format(proc.returncode))
    for marker in case.stdout_must:
        if marker not in proc.stdout:
            problems.append("stdout missing {0!r}".format(marker))
    for marker in case.stderr_must:
        if marker not in proc.stderr:
            problems.append("stderr missing {0!r}".format(marker))
    for marker in case.stderr_must_not:
        if marker in proc.stderr:
            problems.append(
                "stderr must not contain {0!r} (the live-object warning)"
                .format(marker))
    return Result(case, proc.returncode, proc.stdout, proc.stderr, problems)


def _dump(label, text):
    """Print a child stream, prefixed line by line, for a failure report.

    :param label: "stdout" or "stderr".
    :param text: The captured stream.
    """
    lines = text.rstrip("\n").splitlines()
    print("    {0}:".format(label))
    if not lines:
        print("      | (empty)")
        return
    for line in lines:
        print("      | " + line)


def print_failure(result):
    """Print every violated check and the full captured streams.

    The streams are printed in full (not truncated): for this gate the
    crash output IS the evidence, and ctest captures it for the log.

    :param result: The failed Result.
    """
    for problem in result.problems:
        print("      - {0}".format(problem))
    _dump("stdout", result.stdout)
    _dump("stderr", result.stderr)
    if "No module named 'alouette'" in result.stderr:
        print("    hint: the built module is not importable; run with "
              "PYTHONPATH=<build>/python (the ctest entry sets it).")


def print_summary(results):
    """Print the per-case summary table.

    :param results: Every Result, in case order.
    """
    print()
    print("summary")
    print("-------")
    print("{0:<5} {1:<8} {2:<34} {3}"
          .format("case", "exit", "stderr", "verdict"))
    for res in results:
        exit_col = "timeout" if res.timed_out else str(res.returncode)
        verdict = "PASS" if res.ok else (
            "FAIL ({0} problem(s))".format(len(res.problems)))
        print("{0:<5} {1:<8} {2:<34} {3}"
              .format(res.case.cid, exit_col, res.case.stderr_note, verdict))


CASES = (
    Case(
        "(a)",
        "mpi4py owns MPI: init() no-ops on it, finalize() tears down "
        "nothing it does not own",
        _SNIPPET_A,
        stdout_must=("OK",),
        stderr_note="-- (nothing asserted)"),
    Case(
        "(b)",
        "clean exit, nothing live: the atexit hook finalises",
        _SNIPPET_B,
        stdout_must=("OK",),
        stderr_must_not=(_WARNING_LIVE,),
        stderr_note="no 'live' warning"),
    Case(
        "(c)",
        "exit with live objects: warned, named, finalize skipped, clean rc",
        _SNIPPET_C,
        stdout_must=("OK",),
        stderr_must=(_WARNING_ORIGIN, _WARNING_LIVE, _WARNING_NAMES,
                     _WARNING_SKIPPED),
        stderr_note="warning: live objects; skipped"),
    Case(
        "(d)",
        "an owned teardown is terminal: re-init refuses with RuntimeError",
        _SNIPPET_D,
        stdout_must=("OK",),
        stderr_note="-- (nothing asserted)"),
    Case(
        "(e)",
        "a fresh import does not bring MPI up (init is explicit)",
        _SNIPPET_E,
        stdout_must=("OK",),
        stderr_note="-- (nothing asserted)"),
    Case(
        "(f)",
        "owned teardown: rank() and Solver() refuse with RuntimeError, "
        "no MPI abort",
        _SNIPPET_F,
        stdout_must=("OK rank()", "OK Solver()"),
        stderr_note="-- (nothing asserted)"),
    Case(
        "(g)",
        "foreign MPI: backend torn down, rank() refuses, mpi4py's MPI "
        "still up",
        _SNIPPET_G,
        stdout_must=("OK",),
        stderr_note="-- (nothing asserted)"),
    Case(
        "(h)",
        "externally finalised MPI: init() refuses cleanly before Kokkos",
        _SNIPPET_H,
        stdout_must=("OK",),
        stderr_note="-- (nothing asserted)"),
)


def main():
    """Run every case, print the PASS/FAIL lines and the summary table.

    :return: 0 when every case passed, 1 otherwise.
    """
    print("m8.embedding_contract: the Python embedding/shutdown contract "
          "(docs/DESIGN_M8_PYTHON.md sec 4.4)")
    print("Each case runs in a fresh interpreter: "
          "{0} -c SNIPPET".format(sys.executable))
    print()

    results = []
    failed = 0
    for case in CASES:
        result = run_case(case)
        results.append(result)
        if result.ok:
            print("PASS {0} {1}".format(case.cid, case.title))
        else:
            failed += 1
            print("FAIL {0} {1}".format(case.cid, case.title))
            print_failure(result)

    print_summary(results)
    if failed:
        print("FAIL: m8.embedding_contract -- {0} of {1} cases failed; "
              "the shutdown contract is not met."
              .format(failed, len(results)))
        return 1
    print("PASS: m8.embedding_contract -- all {0} exit paths behave as "
          "designed".format(len(results)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
