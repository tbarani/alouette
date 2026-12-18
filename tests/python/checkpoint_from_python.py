#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file checkpoint_from_python.py
\brief M8.2 check 6 (`m8.checkpoint_from_python`): save / continue / restart
       through the Python binding -- bit-exact at np=1 and portable from
       np=4 back to np=1.
\author Tommaso Barani

WHAT IS BEING VERIFIED (each property, and why each must be bit-exact):

  1. EXACTNESS. The default stabilized semi-implicit scheme is single-step,
     so the solver state IS (fields, clock). Saving at step 20, throwing the
     solver away and loading into a FRESH solver must reproduce the
     uninterrupted trajectory double-for-double: bit-identical fields at
     t=20, a bit-identical continuation to t=30, and a bit-identical
     Lyapunov (at a fixed np the MPI_Allreduce inside lyapunov() has one,
     deterministic summation order). "Close enough" would make every long
     run irreproducible -- the argument of tests/test_checkpoint.cxx, whose
     C++ leg this check mirrors on the Python side.
  2. CROSS-NP PORTABILITY. A checkpoint written at np=4 (parallel HDF5,
     one hyperslab per rank) must read back at np=1 with the SAME doubles.
     The M2 measurement this rests on is m2.np_match_serial: fields are
     bit-exact across np by design; only lyapunov() differs across np, by
     the Allreduce ordering, which is why leg B compares fields and the
     clock, never F. Cross-np cannot be observed inside one process -- an
     np=4 job has no np=1 solver to compare against (the trap
     test_checkpoint.cxx documents) -- so this script subprocess-runs
     ITSELF under mpirun in `--save-np4` child mode, exactly the C++ driver
     pattern.
  3. REFUSALS. A checkpoint that belongs to another model must be refused,
     not silently misread (a wrong-model restart is numerically plausible
     and wrong). The binding maps the C++ std::runtime_error to
     RuntimeError; the MESSAGE is asserted too, not just the type. Note the
     C++ validation order (io/Checkpoint.cxx, then
     StabilizedSemiImplicit::load_checkpoint): the field COUNT is checked
     BEFORE the model NAME, so the specified gp_fixture probe (2 fields vs
     spinodal_ch's 1) necessarily surfaces the field-count refusal. A
     second probe with the same field count and a different name (mms_ch)
     is the one that reaches the model-name guard, and its message is
     asserted to name BOTH models. Both legs are kept: the first is the
     specified leg, the second carries the teeth the specification asks
     for ("the message mentions the model mismatch").

WHY THE CHILD'S ENVIRONMENT IS FILTERED (measured on this box, not a
precaution): the parent process has called alouette.init(), and OpenMPI's
MPI_Init setenv()s ~25 OMPI_*/PMIX_* variables (OMPI_MCA_ess=singleton,
PMIX_SERVER_URI, ...) into the C-level environ -- invisible to os.environ,
because Python's mapping is a snapshot from interpreter start. A child
`mpirun` inheriting them detects the enclosing MPI session and exits 1
SILENTLY (no stdout, no stderr -- measured). Launching the child with
`env=dict(os.environ)` restores the pre-init environment and the child
launcher works. Removing that `env=` argument makes this check fail with an
empty child output, not with a diagnosable error; do not "simplify" it
away.

Modes:
  - default (argv[1] = the mpirun executable, as ctest passes
    ${MPIEXEC_EXECUTABLE}): run the whole check at np=1.
  - `--save-np4 <path>`: child mode, run under mpirun at np=4: evolve 20
    steps from the same IC and save the checkpoint, then exit 0.

Every failure prints computed vs reference (hex for doubles, house style)
and exits 1; success prints PASS and the scratch paths. All objects are
dropped before the strict alouette.finalize() (a Kokkos-backed object
deallocated after finalize aborts the process -- measured).
"""
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

import alouette

# ---- the problem, pinned ---------------------------------------------------
# Grid and dt fixed so the 20-step state is a meaningful, non-trivial
# continuation point; the IC is the deterministic analytic field of the
# rank_invariance pattern (identical on every rank: it depends on global
# indices only above).
NX = 64
NY = 64
LX = 2.0 * math.pi
LY = 2.0 * math.pi
DT = 0.05
STEPS_TO_CHECKPOINT = 20   # steps taken before the checkpoint is written
STEPS_CONTINUATION = 10    # steps the restarted solver must reproduce
NP_CHILD = 4               # the rank count of the cross-np child leg
MODEL = "spinodal_ch"
IC_MEAN = 0.3
IC_AMPLITUDE = 0.1


class GateFailure(Exception):
    """A failed check: main() prints it as FAIL and exits 1."""


def require(condition, message):
    """Raise GateFailure with `message` when `condition` is false."""
    if not condition:
        raise GateFailure(message)


def hex_of(value):
    """Exact hex form of a double, for the house-style failure messages."""
    return float(value).hex()


def initial_condition():
    """The deterministic analytic IC, shape (1, Ny, Nx), float64 C-order.

    The value at global (i, j) depends only on (i, j), so every rank lays
    down the same global field through set_field -- there is no
    decomposition-dependent state anywhere in the check, at any np.
    """
    ix, iy = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    u0 = (IC_MEAN
          + IC_AMPLITUDE * np.sin(2.0 * math.pi * ix / NX)
          * np.cos(2.0 * math.pi * iy / NY)).reshape(1, NY, NX)
    return np.ascontiguousarray(u0, dtype=np.float64)


def make_solver(model_name=MODEL):
    """Build (grid, model, solver) on the pinned problem.

    The model must outlive the solver (borrowed in C++); both are returned
    so the caller controls when they are dropped.
    """
    grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
    model = alouette.Model(model_name)
    solver = alouette.Solver(grid, model, dt=DT)
    return grid, model, solver


def field_bytes(solver, a=0):
    """Exact storage-order bytes of field `a` (np=1: the whole global field).

    The view is C-contiguous shape (nz, ny, nx), which is the same order
    the checkpoint uses for its global datasets, so tobytes() is directly
    comparable at np=1.
    """
    return solver.field(a).tobytes()


def check_bytes(what, got, ref):
    """Bit-exact byte comparison, with the first differing doubles shown.

    The reference is the anchor state this check captured; the comparison is
    equality of every double, never a tolerance (the binding adds no
    arithmetic -- design Fact 3).
    """
    if got == ref:
        print("GOLD checkpoint.{0} bytes identical ({1} bytes)".format(
            what, len(got)))
        return
    g = np.frombuffer(got, dtype="<f8")
    r = np.frombuffer(ref, dtype="<f8")
    if g.size != r.size:
        raise GateFailure(
            "{0}: byte-count mismatch: computed {1} doubles, reference "
            "{2}".format(what, g.size, r.size))
    bad = np.nonzero(g.view("<u8") != r.view("<u8"))[0]
    lines = ["{0}: {1} of {2} doubles differ (first {3} shown):".format(
        what, bad.size, g.size, min(int(bad.size), 4))]
    for idx in bad[:4]:
        i = int(idx)
        lines.append(
            "  flat index {0}: computed {1!r} ({2}) != reference {3!r} "
            "({4})".format(i, float(g[i]), hex_of(g[i]), float(r[i]),
                           hex_of(r[i])))
    raise GateFailure("\n".join(lines))


def check_double(what, got, ref):
    """Bit-exact double comparison (hex), for the clock and the Lyapunov."""
    if float(got) == float(ref):
        print("GOLD checkpoint.{0} {1} == {2} ok".format(
            what, hex_of(got), hex_of(ref)))
        return
    raise GateFailure(
        "{0}: computed {1!r} ({2}) != reference {3!r} ({4})".format(
            what, float(got), hex_of(got), float(ref), hex_of(ref)))


def expect_refusal(model_name, path, required, what):
    """Load `path` into a fresh `model_name` solver; it MUST be refused.

    Asserts the mapped RuntimeError AND that its message contains every
    string in `required` -- a refusal for the wrong reason (unreadable
    file, wrong grid) must not pass as the refusal this check is about.
    """
    grid, model, solver = make_solver(model_name)
    message = None
    try:
        solver.load_checkpoint(path)
    except RuntimeError as exc:
        message = str(exc)
    del solver
    del model
    del grid
    require(message is not None,
            "{0}: loading the spinodal_ch checkpoint into '{1}' was NOT "
            "refused (silently accepted)".format(what, model_name))
    missing = [s for s in required if s not in message]
    require(not missing,
            "{0}: refused, but the message does not mention {1}: {2!r}"
            .format(what, missing, message))
    print("GOLD checkpoint.{0} refused: RuntimeError: {1}".format(
        what, message))


def leg_a(ck_np1):
    """np=1: save -> fresh load -> identical continuation; refusals.

    Returns (bytes_after_20, time_after_20): the t=20 anchor leg B compares
    the np=4-written checkpoint against.
    """
    # ---- 1/2: run 20 steps, checkpoint, continue 10 more -----------------
    grid, model, s1 = make_solver()
    s1.set_field(0, initial_condition())
    for _ in range(STEPS_TO_CHECKPOINT):
        s1.step()
    bytes_after_20 = field_bytes(s1)
    time_after_20 = s1.time()
    s1.save_checkpoint(ck_np1)

    for _ in range(STEPS_CONTINUATION):
        s1.step()
    bytes_after_30 = field_bytes(s1)
    F_after_30 = s1.lyapunov()

    # ---- 3/4: a FRESH solver loads and must continue identically ---------
    grid2, model2, s2 = make_solver()
    s2.load_checkpoint(ck_np1)
    check_bytes("np1_roundtrip_t20", field_bytes(s2), bytes_after_20)
    check_double("np1_time_t20", s2.time(), time_after_20)
    for _ in range(STEPS_CONTINUATION):
        s2.step()
    check_bytes("np1_continuation_t30", field_bytes(s2), bytes_after_30)
    # Same np => the same Allreduce order inside lyapunov(), so this is
    # bit-exact, not merely close (spec: compare .hex()).
    check_double("np1_F_t30", s2.lyapunov(), F_after_30)

    # ---- 5: refusals ------------------------------------------------------
    # The specified leg: gp_fixture against a spinodal_ch checkpoint. It is
    # refused with RuntimeError, but the field-count guard fires first
    # (gp_fixture has 2 fields, spinodal_ch 1), so the message names the
    # count mismatch; require exactly that, not the model name.
    expect_refusal("gp_fixture", ck_np1, ("mismatch",),
                   "gp_fixture_refused")
    # The model-NAME guard needs a same-field-count model: mms_ch (1 field)
    # passes read_checkpoint's grid/length/count checks and reaches the
    # name comparison, whose message must name both models.
    expect_refusal("mms_ch", ck_np1, ("model", "spinodal_ch", "mms_ch"),
                   "model_name_refused")

    del s1
    del model
    del grid
    del s2
    del model2
    del grid2
    return bytes_after_20, time_after_20


def leg_b(mpirun, ck_np4, bytes_after_20, time_after_20):
    """Cross-np: an np=4 child writes the checkpoint; np=1 reads it back."""
    # ---- 6: the np=4 child -------------------------------------------------
    child_cmd = [
        mpirun,
        "-x", "OMP_NUM_THREADS=1",
        "-x", "PYTHONPATH=" + os.environ.get("PYTHONPATH", ""),
        "-np", str(NP_CHILD),
        sys.executable,
        os.path.abspath(__file__),
        "--save-np4", ck_np4,
    ]
    try:
        # env=dict(os.environ) strips the OMPI_*/PMIX_* variables MPI_Init
        # leaked into the C-level environ (see the module docstring): a
        # child mpirun inheriting them exits 1 with NO output.
        subprocess.run(child_cmd, check=True, capture_output=True, text=True,
                       env=dict(os.environ))
    except subprocess.CalledProcessError as exc:
        raise GateFailure(
            "np={0} child failed with exit code {1}\ncommand: {2}\n"
            "stdout:\n{3}\nstderr:\n{4}".format(
                NP_CHILD, exc.returncode, " ".join(child_cmd), exc.stdout,
                exc.stderr))
    # Captured so mpirun's warnings never pollute this check's stdout; the
    # child's output is printed only when it fails (above).
    print("GOLD checkpoint.np4_child exit 0 (np={0}, output captured)"
          .format(NP_CHILD))

    # ---- 7: read the np=4 file back at np=1, bit-exactly -------------------
    grid, model, solver = make_solver()
    solver.load_checkpoint(ck_np4)
    check_bytes("np4_to_np1_t20", field_bytes(solver), bytes_after_20)
    check_double("np4_time_t20", solver.time(), time_after_20)
    del solver
    del model
    del grid


def run_child(path):
    """`--save-np4 <path>` under mpirun: 20 steps at this np, save, exit 0."""
    failure = None
    try:
        alouette.init()
        rank = alouette.rank()
        size = alouette.size()
        grid, model, solver = make_solver()
        solver.set_field(0, initial_condition())
        for _ in range(STEPS_TO_CHECKPOINT):
            solver.step()
        solver.save_checkpoint(path)
        time_saved = solver.time()
        del solver
        del model
        del grid
        alouette.finalize()
        if rank == 0:
            print("child: saved {0} at t={1!r} on {2} ranks".format(
                path, time_saved, size))
        return 0
    except Exception as exc:  # the traceback releases the objects first
        failure = str(exc)
    print("FAIL: m8.checkpoint_from_python child (np={0}): {1}".format(
        NP_CHILD, failure), file=sys.stderr)
    return 1


def run_gate(argv):
    """The default mode: the whole check, at np=1."""
    if len(argv) != 2:
        print("usage: {0} <path-to-mpirun>".format(argv[0]),
              file=sys.stderr)
        return 2
    mpirun = shutil.which(argv[1]) or argv[1]
    if not os.path.isfile(mpirun):
        print("mpirun not found: {0}".format(argv[1]), file=sys.stderr)
        return 2

    # The scratch checkpoints stay for inspection: the PASS line prints
    # their paths (tempfile keeps the tree clean).
    tmpdir = tempfile.mkdtemp(prefix="m8_checkpoint_from_python_")
    ck_np1 = os.path.join(tmpdir, "checkpoint_np1.h5")
    ck_np4 = os.path.join(tmpdir, "checkpoint_np4.h5")

    failure = None
    try:
        alouette.init()
        require(
            alouette.size() == 1,
            "this check drives the np=1 reference in-process and launches "
            "its own np=4 child under mpirun, so it must run at np=1 "
            "(ctest registers it without mpirun); got size() = {0}".format(
                alouette.size()))
        bytes_after_20, time_after_20 = leg_a(ck_np1)
        leg_b(mpirun, ck_np4, bytes_after_20, time_after_20)
    except Exception as exc:  # GateFailure, and anything pybind mapped
        failure = str(exc)
    if failure is not None:
        # The failing leg's frames (and any live solver) are released with
        # the traceback, so the interpreter can exit without a
        # Kokkos-after-finalize deallocation.
        print("FAIL: m8.checkpoint_from_python: " + failure, file=sys.stderr)
        return 1

    # All objects are dropped (legs deleted theirs); the strict finalize()
    # sees nothing live and tears down what init() started.
    alouette.finalize()
    print(
        "PASS: m8.checkpoint_from_python -- np=1 save/continue is "
        "bit-identical through a fresh solver (fields, clock and F); the "
        "np=4-written checkpoint reads back at np=1 bit-exactly ({0} "
        "doubles); gp_fixture and mms_ch refusals map to RuntimeError."
        .format(NX * NY))
    print("  np=1 checkpoint: {0}".format(ck_np1))
    print("  np=4 checkpoint: {0}".format(ck_np4))
    print("  scratch dir:     {0}".format(tmpdir))
    return 0


def main(argv):
    """Dispatch child mode or the full check."""
    if len(argv) > 1 and argv[1] == "--save-np4":
        if len(argv) != 3:
            print("usage: {0} --save-np4 <checkpoint-path>".format(argv[0]),
                  file=sys.stderr)
            return 2
        return run_child(argv[2])
    return run_gate(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
