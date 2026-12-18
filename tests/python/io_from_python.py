#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file io_from_python.py
\brief M8 check 5 (`m8.io_from_python_{1,4}`): ParaView frames written from
       Python, checked against the FILES and by the REAL VTK reader.
\author Tommaso Barani

The chain that must hold, and why each link has teeth:

  * gp_fixture (phi, c) on a 64x64 / 2*pi grid, dt = 0.01, uniform IC
    (phi = 0.4, c = 0.6), three frames: t = 0, +25 steps, +25 steps. phi
    relaxes away from the uniform state, so the frames are NOT three copies
    of one state -- a check on three identical frames could not tell a stale
    buffer from physics.
  * `OutputSeries` registers `u0`, `u1` (solver fields), `mu` (the model's
    derived field, mirroring tests/test_io_derived_field.cxx) and `tau`, a
    PYTHON CALLABLE:
        tau[i] = 100 * frame + u0[i]
    The callable closes over the LIVE zero-copy `solver.field(0)` view and
    over a mutable frame counter incremented once per provider call.
    `write()` calls every provider exactly once, so frame f's file must
    carry `tau_i == 100*f + u0_i` for EVERY i. A stale buffer (frame 0's tau
    left in frames 1 and 2) cannot satisfy that for f > 0 whatever the
    physics did: the identity in the file IS the freshness proof. This also
    pins the binding's write-through claim for `add_derived(name,
    callable)`: if the view handed to the callable is a COPY (pybind11 3.x
    `array_t(shape, ptr)` with no base object copies -- measured), the
    callable's writes are discarded and every frame carries tau = 0, which
    this check fails on. `tau = 0` at index 0 in every frame is that
    signature; a stale buffer shows a *plausible* previous-frame value
    instead.
  * `mu` freshness is checked on the serial path by snapshotting
    `model.derived_field("mu", solver)` (an owned copy) before each write()
    and comparing the parsed frame-f array against snapshot f, bit for bit.
    The writer emits `%.17g`, which round-trips a double exactly, so the
    ASCII parse is lossless.
  * The independent reader is `scripts/verify_vti.sh` -- the REAL VTK reader
    (system Python + VTK, not the spack env), a script that is itself checked
    by `io.verify_vti_script`. Marker/regex checks have shipped two writer
    bugs before; a real reader is the only acceptable reference.

The exact identity is `tau == 100*f + u0`, RECOMPUTED, not
`(tau - 100*f) == u0`. Subtraction is not the inverse of addition in binary
floating point: `(100.0 + x) - 100.0 != x` for generic x (the sum is rounded
on a coarser grid), so the subtraction form fails on a perfectly correct
file. Recomputing `100*f + u0` is exact because the file's tau IS that
double -- `%.17g` round-trips, and the provider computed the same sum.

Parallel path (np>1): the series writes a `.pvti` mosaic plus one
halo-extended `.vti` piece per rank (`<Piece Source="...">`), and the pieces
OVERLAP by one point layer -- concatenating them would double-count it
(AGENTS.md). So the script parses each PIECE, takes the frame index from the
piece's own file stem, and checks the tau identity elementwise there (the
halo rows inherit u0 and tau from the same neighbour exchange, so the
identity survives the extension). `mu` presence is checked in every piece.
The full-file `mu`-versus-snapshot comparison is serial-only: a piece is not
a slab, so snapshot comparison is only defined at np = 1; on the parallel
path the tau identity is the freshness guarantee.

Rank discipline: every rank runs the identical script; `write()` is
collective; only the FILE checks are rank-branched (to rank 0), plus the
verifier subprocess (not an MPI participant). Rank 0 exits 1 on any failure,
the other ranks exit 0; mpirun propagates the non-zero status. argv[1] is the
output directory -- ctest passes `out_m8_io_np1` / `out_m8_io_np4` and runs
the script from build/tests.

Usage:
    python io_from_python.py <output-directory>
"""

import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

import alouette

# ---- the problem, pinned ------------------------------------------------
# gp_fixture with unequal chi (0.8 / 1.2) deliberately: the specification's
# fixture is built to expose coupling mistakes, and `mu` is exactly the
# quantity those mistakes corrupt.
MODEL = "gp_fixture"
NX = 64
NY = 64
NZ = 1
LX = 2.0 * math.pi
LY = 2.0 * math.pi
DT = 0.01
PHI0 = 0.4
C0 = 0.6
STEP_CHUNK = 25          # 25 steps between frames: t = 0, 0.25, 0.50
FRAMES = 3
LABEL = "m8io"
TAU_FACTOR = 100.0       # named: the identity is tau = TAU_FACTOR*frame + u0

# Repo root from tests/python/io_from_python.py: tests/python -> tests -> root.
REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFY_VTI = REPO_ROOT / "scripts" / "verify_vti.sh"

# `<Piece Extent="..." Source="..."/>` in a .pvti mosaic; the Source is a
# bare filename resolved relative to the mosaic's own directory.
_PIECE_RE = re.compile(r'<Piece Extent="[^"]*" Source="([^"]+)"')
# Piece filename: <label>_<frame:06d>_r<rank>.vti -- the frame index is taken
# from the piece's OWN stem, not assumed from the loop.
_PIECE_FRAME_RE = re.compile(r"_(\d{6})_r\d+\.vti$")


def read_data_array(path, name):
    """Parse one named Float64 DataArray out of an ASCII .vti payload.

    The writer streams values whitespace-separated (`%.17g`, 12 per line),
    so the payload is split on whitespace -- no assumption beyond that. The
    17 significant digits round-trip a double exactly, which is what makes
    the bit-for-bit comparisons below legitimate.

    :param path: The .vti file to parse.
    :param name: The DataArray name.
    :return: The values in file (storage) order, or None when the array is
        absent from the file.
    """
    text = Path(path).read_text(encoding="ascii")
    needle = '<DataArray type="Float64" Name="{0}"'.format(name)
    at = text.find(needle)
    if at < 0:
        return None
    opened = text.find(">", at)
    if opened < 0:
        raise ValueError("{0}: unterminated <DataArray Name=\"{1}\">".format(
            path, name))
    closed = text.find("</DataArray>", opened)
    if closed < 0:
        raise ValueError("{0}: unterminated </DataArray> for {1!r}".format(
            path, name))
    return [float(token) for token in text[opened + 1:closed].split()]


def mosaic_pieces(path):
    """The `<Piece Source="...">` filenames listed by a .pvti mosaic.

    :param path: The .pvti file.
    :return: The Source attributes, in file order.
    """
    return _PIECE_RE.findall(Path(path).read_text(encoding="ascii"))


def fmt(value):
    """A float in decimal and hex -- house style for failure messages.

    :param value: The value to render.
    :return: "repr (hex)".
    """
    return "{0!r} ({1})".format(value, float.hex(value))


def report(problems, message):
    """Record and print one failed check.

    :param problems: The failure list being accumulated.
    :param message: The failure description.
    """
    problems.append(message)
    print("  FAIL {0}".format(message))


def read_or_report(path, name, problems):
    """Read a named array, recording absence or malformation as a failure.

    :param path: The file to parse.
    :param name: The array name.
    :param problems: The failure list being accumulated.
    :return: The values, or None when absent/unreadable.
    """
    try:
        values = read_data_array(path, name)
    except (OSError, ValueError) as exc:
        report(problems, "cannot parse {0!r} from {1}: {2}".format(
            name, path, exc))
        return None
    if values is None:
        report(problems, "{0} carries no array named {1!r}".format(path, name))
    return values


def check_tau_identity(path, frame, u0, tau, problems):
    """The file must satisfy tau_i == 100*frame + u0_i for every i.

    The sum is recomputed rather than inverting it by subtraction: `(x + c)
    - c` is not an identity in binary floating point (see the module
    docstring). Both sides are parsed `%.17g` payloads, so a correct file
    compares exactly; a stale tau (or a stale u0) cannot.

    :param path: The file the two arrays came from (for messages).
    :param frame: The frame index (from the loop, cross-checked elsewhere
        against the file's own stem on the parallel path).
    :param u0: The parsed `u0` values.
    :param tau: The parsed `tau` values.
    :param problems: The failure list being accumulated.
    """
    if len(u0) != len(tau):
        report(problems, "{0}: u0 has {1} values but tau has {2}".format(
            path, len(u0), len(tau)))
        return
    for i, (t, u) in enumerate(zip(tau, u0)):
        expected = TAU_FACTOR * frame + u
        if t != expected:
            report(problems, (
                "{0}: tau is stale or wrong at index {1} for frame {2}: "
                "tau={3} but 100*{2} + u0 = {4}").format(
                    path, i, frame, fmt(t), fmt(expected)))
            return
    print("  {0}: tau == 100*{1} + u0 for all {2} values (per-frame "
          "fresh)".format(path, frame, len(u0)))


def check_mu_snapshot(path, frame, mu, snapshot, problems):
    """Frame f's `mu` must match the state snapshot taken before write f.

    Bit-for-bit: the snapshot is an OWNED copy (`Model::derived_field` writes
    into a fresh scratch buffer and the binding returns a copy), the file
    payload round-trips exactly, and both were computed from the same solver
    state by the same deterministic kernel. So any difference -- in
    particular a stale frame-(f-1) buffer -- is a defect, not rounding.

    :param path: The frame file the array was parsed from.
    :param frame: The frame index.
    :param mu: The parsed `mu` values.
    :param snapshot: The owned numpy snapshot for this frame.
    :param problems: The failure list being accumulated.
    """
    want = snapshot.ravel().tolist()  # exact Python floats, C-order
    if len(mu) != len(want):
        report(problems, "{0}: mu has {1} values, the state snapshot has "
               "{2}".format(path, len(mu), len(want)))
        return
    for i, (got, ref) in enumerate(zip(mu, want)):
        if got != ref:
            report(problems, (
                "{0}: mu at index {1} is {2} but frame {3}'s state snapshot "
                "is {4} -- a stale buffer would look exactly like this"
                ).format(path, i, fmt(got), frame, fmt(ref)))
            return
    print("  {0}: mu matches frame {1}'s state snapshot bit-for-bit "
          "({2} values)".format(path, frame, len(mu)))


def check_serial(frame_paths, snapshots, problems):
    """np=1: parse each full-file frame and check presence, tau, mu.

    :param frame_paths: One path per frame (.vti).
    :param snapshots: The per-frame owned `mu` snapshots.
    :param problems: The failure list being accumulated.
    """
    cells = NX * NY * NZ
    for f, path in enumerate(frame_paths):
        if not path.exists():
            report(problems, "frame {0} is missing on disk: {1}".format(
                f, path))
            continue
        u0 = read_or_report(path, "u0", problems)
        tau = read_or_report(path, "tau", problems)
        mu = read_or_report(path, "mu", problems)
        if u0 is None or tau is None or mu is None:
            continue
        for name, values in (("u0", u0), ("tau", tau), ("mu", mu)):
            if len(values) != cells:
                report(problems, "{0}: {1} has {2} values, the grid has "
                       "{3} cells".format(path, name, len(values), cells))
        check_tau_identity(path, f, u0, tau, problems)
        check_mu_snapshot(path, f, mu, snapshots[f], problems)


def check_parallel(frame_paths, nranks, problems):
    """np>1: enumerate each mosaic's pieces and check them elementwise.

    The pieces overlap by one halo row, so each is parsed on its own (never
    concatenated) and the tau identity is checked inside it. The frame index
    comes from the piece's own filename stem -- if the mosaic listed a piece
    from the wrong frame, the stem cross-check fails rather than silently
    checking the wrong frame.

    :param frame_paths: One path per frame (.pvti).
    :param nranks: The number of ranks in MPI_COMM_WORLD.
    :param problems: The failure list being accumulated.
    """
    for f, path in enumerate(frame_paths):
        if not path.exists():
            report(problems, "frame {0} is missing on disk: {1}".format(
                f, path))
            continue
        try:
            pieces = mosaic_pieces(path)
        except OSError as exc:
            report(problems, "cannot parse the mosaic {0}: {1}".format(
                path, exc))
            continue
        print("  {0}: {1} piece(s): {2}".format(
            path, len(pieces), ", ".join(pieces)))
        if len(pieces) != nranks:
            report(problems, "{0} lists {1} pieces, MPI_COMM_WORLD has {2} "
                   "ranks".format(path, len(pieces), nranks))
        for source in pieces:
            piece = path.parent / source
            m = _PIECE_FRAME_RE.search(source)
            if m is None:
                report(problems, "piece {0!r} does not carry a frame index "
                       "and a rank suffix".format(source))
                continue
            if int(m.group(1)) != f:
                report(problems, "{0} lists piece {1!r}, which belongs to "
                       "frame {2}, not frame {3}".format(
                           path, source, int(m.group(1)), f))
            u0 = read_or_report(piece, "u0", problems)
            tau = read_or_report(piece, "tau", problems)
            mu = read_or_report(piece, "mu", problems)
            if u0 is None or tau is None or mu is None:
                continue
            if not (len(u0) == len(tau) == len(mu)):
                report(problems, "{0}: u0/tau/mu have {1}/{2}/{3} values; "
                       "every array of a piece must have the same "
                       "length".format(piece, len(u0), len(tau), len(mu)))
            if not mu:
                report(problems, "{0}: mu is present but empty".format(piece))
            check_tau_identity(piece, f, u0, tau, problems)


def main():
    """Drive the run, drop every live object, then check the files.

    :return: 0 on success, 1 on any check failure (rank 0 only; other ranks
        return 0 and mpirun propagates rank 0's status), 2 on a usage error.
    """
    if len(sys.argv) < 2:
        print("usage: {0} <output-directory>".format(sys.argv[0]),
              file=sys.stderr)
        return 2
    outdir = sys.argv[1]

    alouette.init()
    rank = alouette.rank()
    nranks = alouette.size()

    model = alouette.Model(MODEL)
    grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
    solver = alouette.Solver(grid, model, dt=DT)

    # Uniform IC, the SAME global array on every rank (set_field's contract).
    solver.set_field(0, np.full((NZ, NY, NX), PHI0))
    solver.set_field(1, np.full((NZ, NY, NX), C0))

    out = alouette.OutputSeries(outdir, LABEL, solver)
    out.add("u0", 0)
    out.add("u1", 1)
    out.add_derived("mu", model)

    # The freshness witness: a Python callable that closes over the LIVE
    # zero-copy u0 view and over the provider-call counter. It is called
    # exactly once per write(), on every rank; the counter is therefore the
    # frame index, and the file must carry tau == 100*f + u0.
    frame = [0]
    u0 = solver.field(0)

    def tau(view):
        view[...] = TAU_FACTOR * frame[0] + u0
        frame[0] += 1
        return True

    out.add_derived("tau", tau)

    # Snapshot mu from the state BEFORE each write; these are owned copies,
    # so they survive the objects below and are the serial path's reference.
    snapshots = []
    snapshots.append(model.derived_field("mu", solver))
    out.write(solver.time())                      # frame 0, t = 0
    for _ in range(STEP_CHUNK):
        solver.step()
    snapshots.append(model.derived_field("mu", solver))
    out.write(solver.time())                      # frame 1, t = 0.25
    for _ in range(STEP_CHUNK):
        solver.step()
    snapshots.append(model.derived_field("mu", solver))
    out.write(solver.time())                      # frame 2, t = 0.50

    frame_count = out.frame_count()
    frame_paths = [Path(out.frame_path(f)) for f in range(FRAMES)]

    # Drop every live object (the tau closure holds the u0 view, which holds
    # the solver alive) so the strict finalize() can run, then finalize on
    # every rank BEFORE the rank-0 file checks -- finalize is collective.
    del out, tau, u0, solver, model
    alouette.finalize()

    if rank != 0:
        return 0

    problems = []
    outdir_abs = Path.cwd() / outdir
    kind = ".vti" if nranks == 1 else ".pvti"
    print("m8.io_from_python: {0} frames in {1} ({2}, np={3}, dt={4})".format(
        FRAMES, outdir_abs, kind, nranks, DT))

    # 1. the series' own bookkeeping.
    if frame_count != FRAMES:
        report(problems, "frame_count() == {0}, expected {1}".format(
            frame_count, FRAMES))
    if not frame_paths[0].exists():
        report(problems, "frame_path(0) does not exist on disk: {0}".format(
            frame_paths[0]))

    # 2. the real VTK reader -- the independent reference. It selects
    # vtkXMLPImageDataReader for a .pvti by itself.
    print("  running {0} {1}".format(VERIFY_VTI, outdir_abs))
    try:
        subprocess.run(["bash", str(VERIFY_VTI), str(outdir_abs)],
                       check=True, cwd=str(REPO_ROOT))
    except subprocess.CalledProcessError as exc:
        report(problems, "scripts/verify_vti.sh exited with {0}".format(
            exc.returncode))

    # 3. the file contents: presence, the tau identity, mu freshness.
    if nranks == 1:
        check_serial(frame_paths, snapshots, problems)
    else:
        check_parallel(frame_paths, nranks, problems)

    if problems:
        print("FAIL: m8.io_from_python -- {0} problem(s), see above".format(
            len(problems)), file=sys.stderr)
        return 1
    print("PASS: m8.io_from_python -- {0} frames in {1} ({2}, np={3}); "
          "verify_vti.sh accepted every frame; tau == 100*f + u0 in every "
          "frame; mu present and (np=1) bit-fresh in every frame".format(
              FRAMES, outdir_abs, kind, nranks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
