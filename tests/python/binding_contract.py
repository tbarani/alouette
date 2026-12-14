#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file binding_contract.py
\brief M8 check 1 (m8.binding_contract): the Python binding's contract --
       the init-required guard, the exception mapping, the live zero-copy
       view, the byte-exact scatter/gather round trip, keep_alive, and the
       strict finalize().
\author Tommaso Barani

WHAT THIS PINS, AND WHY IT IS DEFENSIBLE. The reference is the documented
C++ contract, not "what the code printed last time":

  - the Field layout (include/alouette/core/Field.h): host-accessible
    Kokkos storage, LayoutLeft, offset i + Nx*(j + Ny*k), i.e. exactly a
    C-order (Nz, Ny, Nx) float64 array -- so a view wraps it with no copy;
  - the headers' ownership rules (Solver borrows its Model; a field view
    keeps its solver alive through the numpy base object);
  - the generated registry: model_names() must equal the `name` fields of
    free_energies/*.json, read from the source tree (the CLI reads the same
    declarations, and the two front-ends must not drift);
  - the refusals the C++ side already owns (non-positive extents, unknown
    model, wrong scatter shape, out-of-range field index) surfacing as
    ValueError / IndexError / RuntimeError, never as a silent truncation;
  - set_field refuses any NON-3-D input (0-D, 1-D, 2-D, 4-D) with a
    ValueError naming the actual rank, raised BEFORE any shape access, and
    leaves the field unchanged (F10 of the 2026-10-18 audit: the
    binding used to read u.shape(0..2) first, so a 0-D/1-D/2-D input died
    inside the shape access and a 4-D input got a bogus 3-tuple message);
  - a valid but non-contiguous 3-D input is still accepted (the scatter
    reads through unchecked<3>() and must honour strides);
  - A04 (the 2026-11-09 audit): `Model.derived_field` refuses a
    model/solver field-count mismatch with ValueError BEFORE the model
    kernel indexes the supplied vector: pre-fix it read past the end and
    SIGSEGV'd the interpreter (so this case must run in-process);
  - A06 (the 2026-11-09 audit): `advance(h, t)` refuses a non-positive,
    NaN or infinite step and a non-finite stage time with ValueError, and a
    refused call leaves the fields and the clock bit-identical (the same
    predicate the constructor and set_dt use).

THE ZERO-COPY PROOF CARRIES ITS OWN NEGATIVE CONTROL. `v += 0.25` writes
through the view and the companion assertion reads the SOLVER's state
through a fresh view: a "view" that secretly copied would leave the state
unchanged, so the assertion fails exactly when the mechanism is broken.
The scatter/gather round trip is byte-for-byte (tobytes(), not a tolerance)
because the binding adds no arithmetic -- every double crossing the Python
boundary is a memcpy (docs/DESIGN_M8_PYTHON.md Fact 3) -- so anything looser
would hide a dtype, stride or offset bug.

WHY A PLAIN ORDERED SCRIPT, NOT unittest. Two phases only mean something in
a fixed position: the pre-init refusals (group 1) must run before any
init(), and the teardown (the finalize-refusal with live objects, then the
ThermalPhaseField surface, then dropping EVERY live object and the final
finalize) must run last. unittest's alphabetical method ordering cannot
express either, so this is an ordered program with a check() helper that
prints one `ok`/`FAIL` verdict per line; the summary is the last line and a
non-zero exit status is the verdict (docs/HANDOVER_M8.md sec 5 check 1).

ORDERING NOTE (the work order's): groups 12 (refusal), 13 and 14 all run
BEFORE the final finalize(), so the whole check needs exactly one
init/finalize cycle. There is no re-init path: Kokkos 4.7 refuses
re-initialisation after finalize (measured: "Kokkos::initialize() has
already been called", SIGABRT), so the script must never need a second one.

SHUTDOWN SAFETY OF THE CHECK ITSELF. If the strict finalize() does NOT
refuse with live Solver objects -- the exact contract this check verifies --
then the runtime is already down while objects that hold Kokkos views are
still alive, and destroying them at interpreter teardown is
Kokkos-view-after-finalize UB (measured: SIGABRT, exit 134). That crash
would mask the verdict, so on that path the script prints the summary and
exits with os._exit(1): the failing check stays the observable outcome.
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

import alouette

# The one configuration every check below uses: spinodal_ch on a 32x32,
# L = 2*pi plane at dt = 0.01. Small enough to run in the check's 120 s
# timeout many times over, large enough that the position-sensitive
# scatter/gather round trip is not degenerate.
NX = 32
NY = 32
NZ = 1
LX = 2.0 * math.pi
LY = 2.0 * math.pi
DT = 0.01
SHAPE = (NZ, NY, NX)

# tests/python/binding_contract.py -> tests/python -> tests -> repo root.
# The script is run with cwd = build/tests (the ctest default), so the
# source tree must be located from __file__, not from the cwd.
ROOT = Path(__file__).resolve().parents[2]

_failures = []
_checks = 0

# Set when the finalize-refusal check fails: the runtime is then down with
# Solver objects still alive, and the ordinary interpreter teardown would
# destroy Kokkos views after Kokkos::finalize (UB). finish() consults it.
_teardown_unsafe = False


def check(ok, label, detail=None):
    """Print one verdict line; record failures for the summary.

    :param ok: The verdict for this check.
    :param label: One-line description of what was checked.
    :param detail: Extra text, printed indented, when the check fails.
    :return: `ok`, coerced to bool.
    """
    global _checks
    _checks += 1
    if ok:
        print("ok    " + label, flush=True)
    else:
        print("FAIL  " + label, flush=True)
        if detail:
            print("      " + str(detail), flush=True)
        _failures.append(label)
    return bool(ok)


def expect_raises(exc_type, fn, label, msg_all=()):
    """PASS when fn() raises `exc_type` whose message contains `msg_all`.

    A wrong exception type or no exception at all is a FAIL with the
    actual outcome shown; the exception (or None) is returned so the
    caller can branch on it.

    :param exc_type: The required exception class.
    :param fn: Zero-argument callable expected to raise.
    :param label: Check label for the verdict line.
    :param msg_all: Substrings the message must contain.
    :return: The exception on success, otherwise None.
    """
    try:
        fn()
    except exc_type as exc:
        missing = [part for part in msg_all if part not in str(exc)]
        check(not missing, label,
              "the message lacks {0}; raised: {1}".format(missing, exc))
        return exc
    except Exception as exc:  # a different exception type: report, do not mask
        check(False, label, "raised {0} instead: {1}".format(
            type(exc).__name__, exc))
        return None
    check(False, label, "nothing was raised")
    return None


def finish():
    """Print the check's summary and exit (0 on PASS, non-zero on FAIL)."""
    if _failures:
        print("FAIL: m8.binding_contract -- {0} of {1} checks failed:".format(
            len(_failures), _checks), flush=True)
        for label in _failures:
            print("      - " + label, flush=True)
        if _teardown_unsafe:
            print("      finalize() did not refuse with live Solver objects, so "
                  "the runtime is already finalised; exiting with os._exit so "
                  "destroying those live Kokkos views during interpreter "
                  "teardown (UB -- a measured SIGABRT) cannot mask the "
                  "verdict.", flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        sys.exit(1)
    print("PASS: m8.binding_contract -- {0} checks: init guard, exception "
          "mapping, non-3-D set_field refusals, zero-copy view, byte-exact "
          "scatter/gather, keep_alive, strict finalize".format(_checks),
          flush=True)
    sys.exit(0)


print("m8.binding_contract: the Python binding contract", flush=True)

# --- 1. refusals before init() ----------------------------------------------
# Model() and Grid() do not touch MPI/Kokkos and must construct before
# init(); everything else refuses, so Kokkos is never used uninitialised.
try:
    model = alouette.Model("spinodal_ch")
    grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
    check(True, "Model() and Grid() construct before init() (no init required)")
except Exception as exc:
    check(False, "Model() and Grid() construct before init() (no init required)",
          "raised {0}: {1}".format(type(exc).__name__, exc))
    finish()

expect_raises(RuntimeError, alouette.rank,
              "rank() before init() raises RuntimeError naming init",
              msg_all=("init",))
expect_raises(RuntimeError, alouette.size,
              "size() before init() raises RuntimeError")
expect_raises(RuntimeError, lambda: alouette.Solver(grid, model, dt=DT),
              "Solver() before init() raises RuntimeError")
expect_raises(RuntimeError, alouette.configure_cuda,
              "configure_cuda() before MPI init raises RuntimeError",
              msg_all=("mpi4py.MPI", "before alouette.init()"))

# --- 2. init ----------------------------------------------------------------
try:
    alouette.init()
    check(True, "init() succeeds")
except Exception as exc:
    check(False, "init() succeeds", "raised {0}: {1}".format(
        type(exc).__name__, exc))
    finish()

rank = alouette.rank()
check(rank == 0, "rank() == 0",
      "rank() returned {0}; this check is run without mpirun".format(rank))
size = alouette.size()
check(size == 1, "size() == 1",
      "size() returned {0}; the ctest entry runs without mpirun".format(size))

# --- 3. the generated registry vs the declarations --------------------------
names = alouette.model_names()
check(isinstance(names, list) and names == sorted(names),
      "model_names() is a sorted list")
declared = sorted(
    json.loads(path.read_text())["name"]
    for path in (ROOT / "free_energies").glob("*.json"))
check(names == declared,
      "model_names() equals the sorted name fields of free_energies/*.json",
      "module-only: {0}; free_energies-only: {1}".format(
          sorted(set(names) - set(declared)),
          sorted(set(declared) - set(names))))

# --- 4. unknown model: refused, listing what exists -------------------------
expect_raises(ValueError, lambda: alouette.Model("definitely_not_a_real_model"),
              "Model(unknown) raises ValueError listing the available names",
              msg_all=("spinodal_ch", "gp_fixture"))

# --- 5. Grid refusals (the C++ constructor's validation, mapped) ------------
expect_raises(ValueError, lambda: alouette.Grid(nx=0, ny=8, lx=1.0, ly=1.0),
              "Grid(nx=0, ...) raises ValueError")
expect_raises(ValueError, lambda: alouette.Grid(nx=8, ny=8, lx=-1.0, ly=1.0),
              "Grid(lx=-1.0, ...) raises ValueError")

# --- 6. the live zero-copy view ---------------------------------------------
solver = alouette.Solver(grid, model, dt=DT)
solver.set_field(0, np.full(SHAPE, 0.5))
view = solver.field(0)
check(view.shape == SHAPE and view.dtype == np.dtype("float64"),
      "field(0) is a (1, 32, 32) float64 view",
      "shape {0}, dtype {1}".format(view.shape, view.dtype))
check(view.flags["C_CONTIGUOUS"] and view.strides == (NY * NX * 8, NX * 8, 8),
      "field(0) has the storage's C-order strides (8192, 256, 8) bytes",
      "c_contiguous={0}, strides={1}".format(view.flags["C_CONTIGUOUS"],
                                             view.strides))
view += 0.25
check(np.array_equal(solver.field(0), np.full(SHAPE, 0.75)),
      "writing through the view changes the solver state (live, not a copy)")
view[0, 7, 9] = 1.0
check(solver.field(0)[0, 7, 9] == 1.0,
      "a single-element write-through is visible through a fresh view")

# --- 7. wrong-scatter-shape refusal names BOTH shapes -----------------------
expect_raises(ValueError, lambda: solver.set_field(0, np.zeros((NX, NY, NZ))),
              "set_field with shape (32, 32, 1) raises ValueError naming both",
              msg_all=("(32, 32, 1)", "(Nz, Ny, Nx)"))

# --- 7b. set_field refuses a non-3-D input BEFORE touching its shape --------
# F10 (the 2026-10-18 audit): the binding read u.shape(0..2) before checking
# u.ndim(), so a 0-D/1-D/2-D input died inside the shape access (a
# deterministic IndexError on pybind11 3.x: "invalid axis: N (ndim = N)";
# garbage or UB on older pybind11) instead of the documented ValueError, and
# a 4-D input produced a bogus 3-tuple shape message built from its first
# three axes. The contract: ValueError naming the ACTUAL rank, raised before
# any shape access -- and a refused scatter must leave the field UNTOUCHED
# (a partial assignment through a rejected call would be silent corruption).
_before_refusals = np.array(solver.field(0))  # a copy: the view is live
for _label, _bad in (
        ("0-D", np.float64(0.75)),
        ("1-D", np.zeros(NX)),
        ("2-D", np.zeros((NY, NX))),
        ("4-D", np.zeros((NZ, NY, NX, 2))),
):
    expect_raises(ValueError,
                  lambda bad=_bad: solver.set_field(0, bad),
                  "set_field with a {0} input raises ValueError naming the "
                  "expected rank".format(_label),
                  msg_all=("3-D", _label))
    check(np.array_equal(solver.field(0), _before_refusals),
          "the field is unchanged after the {0} set_field refusal".format(
              _label))

# --- 8. set_field -> gather round trip, byte-exact --------------------------
ix, iy = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
u = (0.5 + 0.1 * np.sin(ix) * np.cos(iy)).reshape(SHAPE)
solver.set_field(0, u)
gathered = solver.gather(0)
if rank != 0:
    check(gathered is None, "gather() returns None on a non-zero rank")
else:
    check(gathered is not None, "gather() returns the global array on rank 0")
    if gathered is not None:
        check(gathered.tobytes() == np.ascontiguousarray(u).tobytes(),
              "set_field -> gather round trip is byte-for-byte exact")
        check(np.array_equal(gathered, u),
              "gather() equals the scattered array")
        check(np.array_equal(gathered, solver.field(0)),
              "gather() equals the live field view")

# --- 8b. a valid but NON-CONTIGUOUS 3-D input is still accepted -------------
# set_field's documented contract is "any strided float64 array with the
# right shape" (src/python/solver.cxx): the scatter reads through
# unchecked<3>(), which honours the strides. Pin it -- a regression that
# demanded C-contiguity would reject a perfectly valid strided view.
# (Slice the LAST axis: NumPy ignores the stride of an extent-1 axis when
# computing the contiguous flags, so a row-slice of (1, 33, 32) is still
# reported C-contiguous -- measured.)
_nc_base = np.zeros((NZ, NY, NX + 1))
_nc = _nc_base[:, :, :NX]
_nc[...] = u
check(not _nc.flags["C_CONTIGUOUS"] and _nc.shape == SHAPE,
      "the non-contiguous probe is a strided (1, 32, 32) float64 view",
      "c_contiguous={0}, strides={1}".format(_nc.flags["C_CONTIGUOUS"],
                                             _nc.strides))
try:
    solver.set_field(0, _nc)
    check(True, "set_field accepts a non-contiguous 3-D input")
except Exception as exc:
    check(False, "set_field accepts a non-contiguous 3-D input",
          "raised {0}: {1}".format(type(exc).__name__, exc))
_gathered_nc = solver.gather(0)  # collective: every rank calls it
if rank == 0:
    check(_gathered_nc is not None and np.array_equal(_gathered_nc, u),
          "the scattered non-contiguous data arrives intact (gather == u)")

# --- 9. out-of-range field indices ------------------------------------------
expect_raises(IndexError, lambda: solver.field(7), "field(7) raises IndexError")
# gather validates the index collectively, so the refusal is a RuntimeError
# naming the failing rank on every rank (the F07-safe contract), not the
# local-only IndexError field() uses.
expect_raises(RuntimeError, lambda: solver.gather(7),
              "gather(7) raises the coordinated RuntimeError",
              ("index 7", "out of range"))

# --- 9b. the source-derived workload report ---------------------------------
_report = solver.workload_report()
check(_report["schema"] == "alouette-solver-workload",
      "workload_report names its schema")
check(_report["fields"] == 1 and _report["needs_gradients"] is False,
      "workload_report describes the spinodal model")
check(_report["local_real_cells"] == NX * NY,
      "workload_report reports this rank's real cells")
check(_report["local_spectral_modes"] == (NX // 2 + 1) * NY,
      "workload_report reports the r2c half spectrum")
check(_report["transforms_per_step"] == 4,
      "workload_report counts the four base transforms")
check(_report["bytes"]["total"] ==
      _report["bytes"]["state_real"] + _report["bytes"]["state_spectral"] +
      _report["bytes"]["shared_spectral"] + _report["bytes"]["derivatives"] +
      _report["bytes"]["flux"] + _report["bytes"]["scheme_history"],
      "workload_report total is the sum of its byte categories")
check(_report["excluded"] and
      "heffte_plan_and_workspace" in _report["excluded"],
      "workload_report names the excluded costs")
check(solver.workload_report() == _report,
      "workload_report is deterministic")

# --- 9c. fft="c2c" selects full complex spectrum (not silent r2c) --------
_c2c_solver = alouette.Solver(grid, model, dt=DT, fft="c2c")
_c2c_report = _c2c_solver.workload_report()
check(_c2c_report["local_spectral_modes"] == NX * NY,
      "Solver(..., fft='c2c') uses full complex spectrum (Nx * Ny modes)",
      "got {0}, expected {1}".format(_c2c_report["local_spectral_modes"],
                                     NX * NY))
check(_c2c_solver.run_manifest()["fft"]["representation"] == "c2c",
      "Solver(..., fft='c2c') records representation='c2c' in run_manifest()")
expect_raises(ValueError,
              lambda: alouette.Solver(grid, model, dt=DT, fft="bogus"),
              "Solver(..., fft='bogus') raises ValueError",
              msg_all=("unknown fft", "bogus"))
del _c2c_solver

# --- 9d. Solver(..., comm=MPI.COMM_NULL) raises ValueError ------------------
# In OpenMPI, MPI_COMM_NULL is a non-null pointer (handle != 0), so a naive
# `handle <= 0` check misses it. Keep rc.initialize/finalize False so alouette
# retains MPI ownership through the final finalize() in step 12b.
import mpi4py
mpi4py.rc.initialize = False
mpi4py.rc.finalize = False
from mpi4py import MPI
expect_raises(ValueError,
              lambda: alouette.Solver(grid, model, dt=DT, comm=MPI.COMM_NULL),
              "Solver(..., comm=MPI.COMM_NULL) raises ValueError",
              msg_all=("MPI_Comm",))

# --- 10. keep_alive: the solver keeps its model alive -----------------------
m2 = alouette.Model("spinodal_ch")
s2 = alouette.Solver(grid, m2, dt=DT)
del m2
try:
    s2.step()
    check(s2.time() > 0.0 and s2.model().name() == "spinodal_ch",
          "the solver keeps its model alive: step() after `del m2`")
except Exception as exc:
    check(False, "the solver keeps its model alive: step() after `del m2`",
          "raised {0}: {1}".format(type(exc).__name__, exc))

# --- 11. keep_alive: the view keeps its solver alive ------------------------
v2 = s2.field(0)
del s2
try:
    total = float(v2.sum())
    before = float(v2[0, 0, 0])
    v2[0, 0, 0] = before + 1.0
    check(np.isfinite(total) and float(v2[0, 0, 0]) == before + 1.0,
          "the view keeps its solver alive: sum()/write-through after `del s2`")
except Exception as exc:
    check(False, "the view keeps its solver alive: sum()/write-through after "
                 "`del s2`", "raised {0}: {1}".format(type(exc).__name__, exc))

# --- 11b. A04: a model/solver field-count mismatch is refused, not a crash --
# The grand-potential model has two fields (phi, c) and its `mu` kernel
# indexes u[0] and u[1]; handing it the one-field Cahn-Hilliard solver used
# to read past the vector and SIGSEGV the interpreter (the 2026-11-09 audit,
# A04). The check runs IN-PROCESS on purpose: a subprocess wrapper would pass
# while the interpreter dies.
_gp = alouette.Model("gp_fixture")
check(_gp.n_fields() == 2 and model.n_fields() == 1,
      "the A04 fixture is a 2-field GP model against the 1-field CH solver",
      "gp n_fields={0}, ch n_fields={1}".format(_gp.n_fields(),
                                                model.n_fields()))
expect_raises(ValueError, lambda: _gp.derived_field("mu", solver),
              "derived_field with a mismatched field count raises ValueError",
              msg_all=("gp_fixture", "declares 2 field(s)",
                       "carries 1 field(s)"))
del _gp

# --- 11c. A06: advance() refuses an invalid stage step, state untouched -----
# advance(h, t) is the public low-level stage primitive (bound here); h scales
# every update and t feeds the manufactured source. NaN comparisons are false,
# so the predicate must be `!(h > 0) || !isfinite(h)` (the constructor and
# set_dt precedent), and a non-finite t is refused too. A refused call must
# leave the fields and the clock untouched.
_state_before_advance = np.array(solver.field(0))  # a copy: the view is live
_time_before_advance = solver.time()
for _label, _h, _t in (
        ("advance(NaN, 0)", float("nan"), 0.0),
        ("advance(0, 0)", 0.0, 0.0),
        ("advance(-0.01, 0)", -0.01, 0.0),
        ("advance(0.01, NaN)", DT, float("nan")),
        # The whole predicate, not only the mandated four values.
        ("advance(+inf, 0)", float("inf"), 0.0),
        ("advance(0.01, +inf)", DT, float("inf")),
):
    expect_raises(ValueError, lambda h=_h, t=_t: solver.advance(h, t),
                  _label + " raises ValueError")
    check(np.array_equal(solver.field(0), _state_before_advance) and
          solver.time() == _time_before_advance,
          _label + " leaves the state and the clock bit-identical",
          "time {0} -> {1}".format(_time_before_advance, solver.time()))

# --- 12a. strict finalize() refuses while objects are live ------------------
refused = expect_raises(RuntimeError, alouette.finalize,
                        "finalize() with live Solver objects raises RuntimeError "
                        "naming them",
                        msg_all=("live", "Solver"))
if refused is None:
    # The refusal did not fire: finalize() has already taken the runtime
    # down while Solver objects are still alive. The final finalize cannot
    # be exercised from this state, and the live objects cannot be dropped
    # (their Kokkos views would be destroyed after Kokkos::finalize).
    _teardown_unsafe = True
    print("      NOTE: the strict finalize() did not refuse; the runtime is "
          "already finalised with Solver objects still alive, so the final "
          "finalize step is skipped and this run will exit early.", flush=True)

# --- 13. the hand-written ThermalPhaseField surface (no solver needed) ------
thermal = None
try:
    thermal = alouette.ThermalPhaseField()
    check(thermal.name() == "thermal_phase_field" and thermal.n_fields() == 2,
          "ThermalPhaseField(): name 'thermal_phase_field', n_fields 2",
          "name={0!r}, n_fields={1}".format(thermal.name(), thermal.n_fields()))
except Exception as exc:
    check(False, "ThermalPhaseField(): name 'thermal_phase_field', n_fields 2",
          "raised {0}: {1}".format(type(exc).__name__, exc))

# --- 14. Grid repr ----------------------------------------------------------
check("nx=32" in str(grid), "str(Grid) reports nx=32",
      "str(Grid) = {0!r}".format(str(grid)))

# --- 12b. the final finalize, after EVERY live object is dropped ------------
if refused is not None:
    del view     # the views must go first: v2's base holds the second solver
    del v2
    del solver   # drops the first solver (and, through keep_alive, `model`)
    if thermal is not None:
        del thermal
    del model
    try:
        alouette.finalize()
        check(True, "final finalize() succeeds once every live object is dropped")
    except Exception as exc:
        check(False, "final finalize() succeeds once every live object is dropped",
              "raised {0}: {1}".format(type(exc).__name__, exc))
else:
    print("      final finalize() NOT RUN: the refusal contract failed above, "
          "so the runtime is already down and the live objects cannot be "
          "destroyed safely.", flush=True)

finish()
