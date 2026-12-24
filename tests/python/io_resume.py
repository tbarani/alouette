#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file io_resume.py
# \brief Track C C1 task 3 (m8.io_resume_1/2): OutputSeries append/restart
#        through the Python binding, checked against the tasks 1-2 C++ contract.
# \author Tommaso Barani
#
# The same script runs at np=1 (m8.io_resume_1) and np=2 (m8.io_resume_2,
# LABELS mpi). It drives the REAL binding with a small mms_ch solver and
# hand-derived expectations; the collector entries are re-parsed here by an
# INDEPENDENT reader (no production parsing code is imported), and no
# collector editing or frame-index calculation is duplicated in Python --
# every resume decision is made by the C++ constructor the binding forwards
# to (tests/test_io_resume.cxx pins that contract at the C++ level).
#
# Scenarios, per format (ascii, binary, hdf5), in independent directories:
#   * default_identity: DEFAULT construction vs explicit
#     append=False, restart_time=NaN. The relative file sets of the two
#     trees must be identical, and every DETERMINISTIC file -- ASCII and
#     binary frames and per-rank pieces, and the non-.h5 collectors
#     (.pvd/.xmf) -- is compared BYTE-FOR-BYTE. Corresponding .h5 frames are
#     compared by DECODED frame values (every frame index; the collective
#     .h5 carries all ranks' slabs, so every rank piece is covered
#     semantically) plus independent collector-entry equality, as the
#     authoritative plan specifies. Raw .h5 container-byte equality is not
#     asserted: HDF5 object track times store wall-clock epoch seconds in
#     the container (measured at offset 972 on this platform), so two .h5
#     files written in different seconds differ even when both come from
#     DEFAULT constructions.
#   * truncate: append=False with a FINITE restart_time truncates the
#     collector and resets to frame zero (the cutoff is ignored unless
#     appending -- a retained t=0.0 entry below the 0.5 cutoff would prove
#     the cutoff leaked into the non-append path).
#   * append_nan / append_inf: append=True with NaN and with math.inf
#     preserves every entry and resumes the frame numbering (non-finite
#     values impose no cutoff).
#   * cutoff: a finite restart_time drops entries at or after the cutoff and
#     the resumed frame index must not collide with the retained suffix.
#   * missing / empty: a missing collector and a valid EMPTY collector both
#     resume at frame zero.
#   * malformed_*: arbitrary and truncated collectors raise RuntimeError on
#     EVERY rank, leave the planted bytes byte-identical (refusal before
#     truncation), and write no new frame.
#
# Rank discipline: all ranks construct and write collectively; rank 0 plants
# the malformed inputs and captures the valid-empty collector bytes between
# collective barriers; ALL file checks run on rank 0 only, after the
# collective writes and after strict finalization (bindings released first).
# Non-zero ranks return only after those collectives. A stale output tree
# carrying a sentinel is created and removed by rank 0 BEFORE solver
# construction, and the post-finalize checks prove the sentinel is absent,
# so no stale output can satisfy this test.
#
# Usage:
#     python3 io_resume.py <output-directory>

import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np

import alouette
from io_formats import assertSameValues, decodeU0, mosaicPieces

FORMATS = ("ascii", "binary", "hdf5")
NX = 16
NY = 16
LX = 4.0
LY = 4.0
DT = 0.1
NAN = math.nan
FIELD = "u0"
IC_FILL = 0.25

# The exact malformed collector inputs, byte for byte the ones
# tests/test_io_resume.cxx plants (the tasks 1-2 C++ anchor).
PVD_ARBITRARY = b"this is not a PVD collector\n"
PVD_TRUNCATED = b'<DataSet timestep="0"'
XDMF_ARBITRARY = b"this is not an XDMF collector\n"
XDMF_TRUNCATED_COLLECTION = (
    b'<?xml version="1.0"?>\n'
    b'<Xdmf Version="3.0">\n'
    b'  <Domain>\n'
    b'    <Grid Name="TimeSeries" GridType="Collection" '
    b'CollectionType="Temporal">\n'
)
XDMF_TRUNCATED_ENTRY = XDMF_TRUNCATED_COLLECTION + (
    b'      <Grid Name="Frame_0" GridType="Uniform">\n'
    b'        <Time Value="0.0"/>\n'
)


def makeIc():
    """The hand-derived global initial state: deterministic and non-uniform.

    Non-uniform on purpose: a decoded comparison over a constant field could
    not tell a fresh write from a stale buffer.
    """
    ramp = np.arange(NX * NY, dtype=np.float64).reshape(1, NY, NX)
    return IC_FILL + 0.001 * ramp


def frameSuffix(token, nranks):
    """Suffix of framePath() and of the file name a collector records."""
    if token == "hdf5":
        return ".h5"
    return ".pvti" if nranks > 1 else ".vti"


def collectorSuffix(token):
    return ".xmf" if token == "hdf5" else ".pvd"


def expectedFramePath(directory, label, index, token, nranks):
    return f"{directory}/{label}_{index:06d}{frameSuffix(token, nranks)}"


def expectedCollectorPath(directory, label, token):
    return f"{directory}/{label}{collectorSuffix(token)}"


def expectedTreeFiles(label, indices, token, nranks):
    """Hand-derived relative file set of one series directory."""
    files = [f"{label}{collectorSuffix(token)}"]
    for index in indices:
        files.append(f"{label}_{index:06d}{frameSuffix(token, nranks)}")
        if nranks > 1 and token != "hdf5":
            for r in range(nranks):
                files.append(f"{label}_{index:06d}_r{r}.vti")
    return sorted(files)


def barrier(solver):
    """Collective sync point (a gather of field 0; rank 0 receives a copy)."""
    solver.gather(0)


def openSeries(directory, label, solver, token, nranks, **kwargs):
    """Construct a series, register u0, and pin the collector path.

    The binding-reported paths are checked against the hand-derived ones on
    EVERY rank (they are rank-local strings), which also pins the
    .vti/.pvti/.h5 and .pvd/.xmf suffix coverage.
    """
    series = alouette.OutputSeries(str(directory), label, solver,
                                   format=token, **kwargs)
    try:
        series.add(FIELD, 0)
        want = expectedCollectorPath(str(directory), label, token)
        got = series.collectorPath()
        if got != want:
            raise AssertionError(
                f"collectorPath() = {got!r}, expected {want!r}")
    except BaseException:
        # Release before the frame joins a traceback: the strict finalize()
        # refuses while any series is alive.
        series = None
        raise
    return series


def pinFramePath(series, directory, label, index, token, nranks):
    want = expectedFramePath(str(directory), label, index, token, nranks)
    got = series.framePath(index)
    if got != want:
        raise AssertionError(f"framePath({index}) = {got!r}, expected {want!r}")


def expectFrameCount(series, want, what):
    got = series.frameCount()
    if got != want:
        raise AssertionError(f"{what}: frameCount() = {got}, expected {want}")


# ---------------------------------------------------------------------------
# Independent collector readers (test-side; they share no code with the
# production parsers in src/io/pvd.cxx and src/io/xdmf.cxx).
# ---------------------------------------------------------------------------

def readPvdEntries(path):
    """Return [(time, file)] for every <DataSet> of a .pvd, in document order."""
    text = Path(path).read_bytes().decode("ascii")
    entries = []
    for match in re.finditer(r"<DataSet\b[^>]*>", text):
        tag = match.group(0)
        ts = re.search(r'\btimestep="([^"]*)"', tag)
        fn = re.search(r'\bfile="([^"]*)"', tag)
        if ts is None or fn is None:
            raise AssertionError(f"malformed <DataSet> tag in {path}: {tag!r}")
        entries.append((float(ts.group(1)), fn.group(1)))
    return entries


def readXmfEntries(path):
    """Return [(time, h5 file)] for every Uniform grid of an .xmf, in order."""
    text = Path(path).read_bytes().decode("ascii")
    entries = []
    pattern = r'<Grid\b[^>]*\bGridType="Uniform"[^>]*>(.*?)</Grid>'
    for match in re.finditer(pattern, text, re.S):
        block = match.group(1)
        tm = re.search(r'<Time\b[^>]*\bValue="([^"]*)"', block)
        if tm is None:
            raise AssertionError(f"Uniform grid without <Time> in {path}")
        href = re.search(r'Format="HDF"[^>]*>([^<]*)<', block)
        if href is None:
            raise AssertionError(f"Uniform grid without an HDF reference in {path}")
        entries.append((float(tm.group(1)), href.group(1).split(":/")[0]))
    return entries


def readCollectorEntries(path, token):
    if token == "hdf5":
        return readXmfEntries(path)
    return readPvdEntries(path)


def expectEntries(entries, expected, what):
    """Exact count, exact times, exact recorded file names."""
    if len(entries) != len(expected):
        raise AssertionError(
            f"{what}: {len(entries)} collector entries {entries}, "
            f"expected {len(expected)} {expected}")
    for index, (got, want) in enumerate(zip(entries, expected)):
        if got[0] != want[0]:
            raise AssertionError(
                f"{what}: entry {index} time {got[0]!r}, expected {want[0]!r}")
        if got[1] != want[1]:
            raise AssertionError(
                f"{what}: entry {index} file {got[1]!r}, expected {want[1]!r}")


def isValidEmptyCollector(data, token):
    """Mirror of the C++ anchor's valid-empty document check."""
    text = data.decode("ascii")
    if token == "hdf5":
        return ('<Xdmf' in text and '<Domain>' in text
                and 'GridType="Collection"' in text
                and 'CollectionType="Temporal"' in text
                and '</Grid>' in text and '</Domain>' in text
                and '</Xdmf>' in text
                and 'GridType="Uniform"' not in text and '<Time' not in text)
    return ('<VTKFile' in text and '<Collection>' in text
            and '</Collection>' in text and '</VTKFile>' in text
            and '<DataSet' not in text)


# ---------------------------------------------------------------------------
# Collective scenarios (executed identically on every rank).
# ---------------------------------------------------------------------------

def scenarioDefaultIdentity(solver, base, token, nranks):
    """Default construction vs explicit append=False, restart_time=NaN."""
    root = base / token / "default_identity"
    dir_a = root / "default"
    dir_b = root / "explicit_default"
    label = "f1"
    series_a = None
    series_b = None
    try:
        series_a = openSeries(dir_a, label, solver, token, nranks)
        series_b = openSeries(dir_b, label, solver, token, nranks,
                               append=False, restart_time=NAN)
        for series in (series_a, series_b):
            for time in (0.0, 0.5):
                series.write(time)
        for series, directory in ((series_a, dir_a), (series_b, dir_b)):
            expectFrameCount(series, 2, f"[{token}] default identity {directory}")
            for index in (0, 1):
                pinFramePath(series, directory, label, index, token, nranks)
    finally:
        series_a = None
        series_b = None


def scenarioTruncate(solver, base, token, nranks):
    """append=False with a finite restart_time truncates and resets to frame 0."""
    root = base / token / "truncate"
    label = "trunc"
    series = None
    try:
        series = openSeries(root, label, solver, token, nranks)
        for time in (0.0, 0.5, 1.0):
            series.write(time)
        expectFrameCount(series, 3, f"[{token}] truncate initial run")
        series = None
        barrier(solver)
        # Reopen WITHOUT appending but WITH a finite cutoff. The collector is
        # truncated and the series restarts at frame zero; the t=0.0 entry
        # (below the 0.5 cutoff) must NOT be retained, because the cutoff
        # applies only when appending.
        series = openSeries(root, label, solver, token, nranks,
                             append=False, restart_time=0.5)
        expectFrameCount(series, 0, f"[{token}] truncate reopen (reset)")
        series.write(2.0)
        expectFrameCount(series, 1, f"[{token}] truncate after write")
        pinFramePath(series, root, label, 0, token, nranks)
    finally:
        series = None


def scenarioAppendNan(solver, base, token, nranks):
    """append=True with NaN preserves every entry and resumes numbering."""
    root = base / token / "append_nan"
    label = "seqn"
    series = None
    try:
        series = openSeries(root, label, solver, token, nranks)
        for time in (0.0, 0.5, 1.0):
            series.write(time)
        series = None
        barrier(solver)
        series = openSeries(root, label, solver, token, nranks,
                             append=True, restart_time=NAN)
        expectFrameCount(series, 3, f"[{token}] append/NaN resume")
        series.write(1.5)
        expectFrameCount(series, 4, f"[{token}] append/NaN after write")
        for index in range(4):
            pinFramePath(series, root, label, index, token, nranks)
    finally:
        series = None


def scenarioAppendInf(solver, base, token, nranks):
    """append=True with math.inf also imposes no cutoff (non-finite)."""
    root = base / token / "append_inf"
    label = "seqi"
    series = None
    try:
        series = openSeries(root, label, solver, token, nranks)
        for time in (0.0, 0.5):
            series.write(time)
        series = None
        barrier(solver)
        series = openSeries(root, label, solver, token, nranks,
                             append=True, restart_time=math.inf)
        expectFrameCount(series, 2, f"[{token}] append/inf resume")
        series.write(1.0)
        expectFrameCount(series, 3, f"[{token}] append/inf after write")
        for index in range(3):
            pinFramePath(series, root, label, index, token, nranks)
    finally:
        series = None


def scenarioCutoff(solver, base, token, nranks):
    """A finite cutoff drops entries at/after it; the resume must not collide."""
    root = base / token / "cutoff"
    label = "cut"
    series = None
    try:
        series = openSeries(root, label, solver, token, nranks)
        for time in (0.0, 0.5, 1.0, 1.5):
            series.write(time)
        series = None
        barrier(solver)
        # Cutoff 0.5: only t=0.0 survives; the next frame index is 1, which
        # must not collide with the retained suffix (frame 0).
        series = openSeries(root, label, solver, token, nranks,
                             append=True, restart_time=0.5)
        expectFrameCount(series, 1, f"[{token}] cutoff resume")
        series.write(0.75)
        expectFrameCount(series, 2, f"[{token}] cutoff after write")
        for index in (0, 1):
            pinFramePath(series, root, label, index, token, nranks)
    finally:
        series = None


def scenarioMissing(solver, base, token, nranks):
    """A missing collector with append=True starts a new series at frame 0."""
    root = base / token / "missing"
    label = "miss"
    series = None
    try:
        series = openSeries(root, label, solver, token, nranks,
                             append=True, restart_time=NAN)
        expectFrameCount(series, 0, f"[{token}] missing collector resume")
        series.write(0.25)
        expectFrameCount(series, 1, f"[{token}] missing collector after write")
        pinFramePath(series, root, label, 0, token, nranks)
    finally:
        series = None


def scenarioEmpty(solver, base, token, nranks, rank, captured):
    """A valid EMPTY collector (written with no frames) resumes at frame 0."""
    root = base / token / "empty"
    label = "empty"
    series = None
    try:
        series = openSeries(root, label, solver, token, nranks)
        # No write(): the collector on disk is a valid, empty document.
        series = None
        barrier(solver)
        if rank == 0:
            collector = Path(expectedCollectorPath(str(root), label, token))
            captured["empty_bytes"][token] = collector.read_bytes()
        barrier(solver)
        series = openSeries(root, label, solver, token, nranks,
                             append=True, restart_time=NAN)
        expectFrameCount(series, 0, f"[{token}] valid-empty resume")
        series.write(0.5)
        expectFrameCount(series, 1, f"[{token}] valid-empty after write")
        pinFramePath(series, root, label, 0, token, nranks)
    finally:
        series = None


def malformedCases(token):
    """(scenario, label, planted bytes, check_message) per collector type.

    check_message mirrors the C++ anchor: the arbitrary-text defect cases pin
    the full refusal message (writer name, 'malformed collector', path).
    """
    if token == "hdf5":
        return (("arbitrary", "bad", XDMF_ARBITRARY, True),
                ("truncated_collection", "trunc_col",
                 XDMF_TRUNCATED_COLLECTION, False),
                ("truncated_entry", "trunc_entry", XDMF_TRUNCATED_ENTRY, False))
    return (("arbitrary", "bad", PVD_ARBITRARY, True),
            ("truncated", "trunc", PVD_TRUNCATED, False))


def scenarioMalformed(solver, base, token, nranks, rank):
    """Arbitrary/truncated collectors: RuntimeError on EVERY rank, no rewrite."""
    writer = "XdmfWriter" if token == "hdf5" else "PvdWriter"
    for scenario, label, payload, check_message in malformedCases(token):
        root = base / token / f"malformed_{scenario}"
        collector = root / f"{label}{collectorSuffix(token)}"
        if rank == 0:
            root.mkdir(parents=True, exist_ok=True)
            collector.write_bytes(payload)
            if collector.read_bytes() != payload:
                raise AssertionError(f"could not plant {collector}")
        barrier(solver)
        try:
            series = alouette.OutputSeries(str(root), label, solver,
                                           format=token, append=True,
                                           restart_time=NAN)
        except RuntimeError as error:
            message = str(error)
            if str(collector) not in message:
                raise AssertionError(
                    f"[{token}] {scenario}: refusal does not name the "
                    f"collector {collector}: {message}")
            if writer not in message:
                raise AssertionError(
                    f"[{token}] {scenario}: refusal does not name {writer}: "
                    f"{message}")
            if check_message and "malformed collector" not in message:
                raise AssertionError(
                    f"[{token}] {scenario}: refusal does not say 'malformed "
                    f"collector': {message}")
        else:
            series = None
            raise AssertionError(
                f"[{token}] {scenario}: malformed collector was accepted")
        barrier(solver)


# ---------------------------------------------------------------------------
# Rank-0 file checks, executed only after the collective writes and after
# strict finalization.
# ---------------------------------------------------------------------------

def compareTrees(dir_a, dir_b, what, expected_files):
    """Default vs explicit-default tree comparison.

    The relative file sets must be identical (and match the hand-derived
    expectation). Every DETERMINISTIC file -- ASCII/binary frames and
    per-rank pieces, and the non-.h5 collectors (.pvd/.xmf) -- is compared
    BYTE-FOR-BYTE. Corresponding .h5 frames are NOT compared as raw
    container bytes: HDF5 object track times store wall-clock epoch seconds
    (measured at offset 972 on this platform), so two .h5 files written in
    different seconds differ even when both come from DEFAULT constructions.
    Their equality is required semantically instead -- decoded frame values
    for every frame index (the collective .h5 carries all ranks' slabs, so
    every rank piece is covered) and independent collector-entry equality --
    by the checks in rank0FileChecks.
    """
    dir_a = Path(dir_a)
    dir_b = Path(dir_b)
    files_a = sorted(str(p.relative_to(dir_a))
                     for p in dir_a.rglob("*") if p.is_file())
    files_b = sorted(str(p.relative_to(dir_b))
                     for p in dir_b.rglob("*") if p.is_file())
    if files_a != files_b:
        raise AssertionError(f"{what}: file sets differ: {files_a} vs {files_b}")
    if files_a != expected_files:
        raise AssertionError(
            f"{what}: file set {files_a}, hand-derived expectation "
            f"{expected_files}")
    for rel in files_a:
        if rel.endswith(".h5"):
            # Raw container bytes are timing-dependent (object track times);
            # this frame's equality is required by the decoded comparison.
            continue
        bytes_a = (dir_a / rel).read_bytes()
        bytes_b = (dir_b / rel).read_bytes()
        if bytes_a != bytes_b:
            raise AssertionError(
                f"{what}: {rel} is not byte-identical between default and "
                f"explicit-default construction ({len(bytes_a)} vs "
                f"{len(bytes_b)} bytes)")
    return files_a


def decodedFrameValues(directory, label, index, token, nranks):
    """Decode u0 from one frame; returns a list of value arrays (pieces)."""
    stem = f"{label}_{index:06d}"
    directory = Path(directory)
    if token == "hdf5":
        values, _shape, _whole, _piece = decodeU0(
            directory / f"{stem}.h5", token)
        return [values]
    if nranks == 1:
        values, _shape, _whole, _piece = decodeU0(
            directory / f"{stem}.vti", token)
        return [values]
    arrays = []
    for _box, source in mosaicPieces(directory / f"{stem}.pvti"):
        if not source.endswith(".vti"):
            raise AssertionError(f"mosaic piece source {source!r} lacks .vti")
        if not (directory / source).is_file():
            raise AssertionError(f"mosaic piece {source!r} is missing")
        values, _shape, _whole, _piece = decodeU0(directory / source, token)
        arrays.append(values)
    if not arrays:
        raise AssertionError(f"no pieces decoded from {directory}/{stem}.pvti")
    return arrays


def rank0FileChecks(base, nranks, captured):
    # Stale-output probe: the sentinel tree was removed before the solver
    # existed; nothing stale may satisfy (or survive into) this run.
    if (base / "SENTINEL_STALE").exists():
        raise AssertionError("the stale sentinel survived the pre-solver removal")
    if (base / "stale_tree").exists():
        raise AssertionError("the stale tree survived the pre-solver removal")
    if not base.is_dir():
        raise AssertionError("no fresh output tree was written")

    ic = makeIc()
    for token in FORMATS:
        ref = frameSuffix(token, nranks)
        tag = f"[{token}]"

        # --- default vs explicit append=False, restart_time=NaN ------------
        root = base / token / "default_identity"
        dir_a = root / "default"
        dir_b = root / "explicit_default"
        what = f"{tag} default identity"
        # Identical relative file sets, and byte equality for every
        # deterministic file (.h5 frames are skipped there -- see
        # compareTrees; their equality is required below, semantically).
        compareTrees(dir_a, dir_b, what,
                      expectedTreeFiles("f1", (0, 1), token, nranks))
        # Decoded frame values for every frame index and every rank piece
        # (for .h5 this decoded equality is the REQUIRED check, not a
        # supplement; the collective .h5 carries all ranks' slabs), plus
        # independent collector-entry equality for both trees.
        for index in (0, 1):
            values_a = decodedFrameValues(dir_a, "f1", index, token, nranks)
            values_b = decodedFrameValues(dir_b, "f1", index, token, nranks)
            if len(values_a) != len(values_b):
                raise AssertionError(f"{what}: decoded piece counts differ")
            for k, (va, vb) in enumerate(zip(values_a, values_b)):
                assertSameValues(va, vb, f"{what} frame {index} piece {k}")
                if np.all(va == va.flat[0]):
                    raise AssertionError(
                        f"{what}: decoded frame {index} piece {k} is constant; "
                        "the comparison would not see a stale buffer")
            if nranks == 1:
                assertSameValues(values_a[0], ic.ravel(),
                                   f"{what} frame {index} vs hand-derived IC")
        entries_a = readCollectorEntries(
            expectedCollectorPath(str(dir_a), "f1", token), token)
        entries_b = readCollectorEntries(
            expectedCollectorPath(str(dir_b), "f1", token), token)
        expected_entries = [(0.0, f"f1_000000{ref}"), (0.5, f"f1_000001{ref}")]
        expectEntries(entries_a, expected_entries, f"{what} collector A")
        expectEntries(entries_b, expected_entries, f"{what} collector B")

        # --- truncate: append=False + finite cutoff resets to frame zero ---
        root = base / token / "truncate"
        collector = expectedCollectorPath(str(root), "trunc", token)
        expectEntries(readCollectorEntries(collector, token),
                       [(2.0, f"trunc_000000{ref}")],
                       f"{tag} truncate collector")
        if not Path(expectedFramePath(str(root), "trunc", 0, token,
                                        nranks)).is_file():
            raise AssertionError(f"{tag} truncate: frame 0 was not written")

        # --- append/NaN: entries preserved, numbering resumed --------------
        root = base / token / "append_nan"
        collector = expectedCollectorPath(str(root), "seqn", token)
        expectEntries(readCollectorEntries(collector, token),
                       [(0.0, f"seqn_000000{ref}"), (0.5, f"seqn_000001{ref}"),
                        (1.0, f"seqn_000002{ref}"), (1.5, f"seqn_000003{ref}")],
                       f"{tag} append/NaN collector")
        for index in range(4):
            if not Path(expectedFramePath(str(root), "seqn", index, token,
                                            nranks)).is_file():
                raise AssertionError(
                    f"{tag} append/NaN: frame {index} was not written")

        # --- append/inf: non-finite cutoff preserves entries too -----------
        root = base / token / "append_inf"
        collector = expectedCollectorPath(str(root), "seqi", token)
        expectEntries(readCollectorEntries(collector, token),
                       [(0.0, f"seqi_000000{ref}"), (0.5, f"seqi_000001{ref}"),
                        (1.0, f"seqi_000002{ref}")],
                       f"{tag} append/inf collector")
        for index in range(3):
            if not Path(expectedFramePath(str(root), "seqi", index, token,
                                            nranks)).is_file():
                raise AssertionError(
                    f"{tag} append/inf: frame {index} was not written")

        # --- cutoff: entries at/after 0.5 dropped, no suffix collision -----
        root = base / token / "cutoff"
        collector = expectedCollectorPath(str(root), "cut", token)
        entries = readCollectorEntries(collector, token)
        expectEntries(entries,
                       [(0.0, f"cut_000000{ref}"), (0.75, f"cut_000001{ref}")],
                       f"{tag} cutoff collector")
        for time, _fn in entries:
            if time in (0.5, 1.0, 1.5):
                raise AssertionError(
                    f"{tag} cutoff: dropped entry at {time} survives")
        for index in (0, 1):
            if not Path(expectedFramePath(str(root), "cut", index, token,
                                            nranks)).is_file():
                raise AssertionError(f"{tag} cutoff: frame {index} missing")

        # --- missing collector resumes at frame zero -----------------------
        root = base / token / "missing"
        collector = expectedCollectorPath(str(root), "miss", token)
        expectEntries(readCollectorEntries(collector, token),
                       [(0.25, f"miss_000000{ref}")],
                       f"{tag} missing collector")
        if not Path(expectedFramePath(str(root), "miss", 0, token,
                                        nranks)).is_file():
            raise AssertionError(f"{tag} missing: frame 0 was not written")

        # --- valid-empty collector resumes at frame zero -------------------
        root = base / token / "empty"
        empty_bytes = captured["empty_bytes"].get(token)
        if empty_bytes is None:
            raise AssertionError(f"{tag} valid-empty bytes were not captured")
        if not isValidEmptyCollector(empty_bytes, token):
            raise AssertionError(
                f"{tag} the no-write collector is not a valid empty document")
        collector = expectedCollectorPath(str(root), "empty", token)
        expectEntries(readCollectorEntries(collector, token),
                       [(0.5, f"empty_000000{ref}")],
                       f"{tag} valid-empty collector")
        if not Path(expectedFramePath(str(root), "empty", 0, token,
                                        nranks)).is_file():
            raise AssertionError(f"{tag} valid-empty: frame 0 was not written")

        # --- malformed collectors: bytes untouched, no new frame -----------
        for scenario, label, payload, _check in malformedCases(token):
            root = base / token / f"malformed_{scenario}"
            collector = root / f"{label}{collectorSuffix(token)}"
            if not collector.is_file():
                raise AssertionError(f"{tag} {scenario}: collector is missing")
            if collector.read_bytes() != payload:
                raise AssertionError(
                    f"{tag} {scenario}: the malformed collector bytes changed "
                    "(refusal happened after truncation)")
            files = sorted(p.name for p in root.iterdir() if p.is_file())
            if files != [f"{label}{collectorSuffix(token)}"]:
                raise AssertionError(
                    f"{tag} {scenario}: unexpected files {files}; a new frame "
                    "was written despite the refusal")


def main():
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <output-directory>", file=sys.stderr)
        return 2
    base = Path(sys.argv[1]).resolve()
    alouette.init()
    rank = alouette.rank()
    nranks = alouette.size()
    if rank == 0:
        # Stale-output probe: plant a sentinel tree at the output root, then
        # remove it BEFORE the solver exists, so no stale output can satisfy
        # the later file checks.
        if base.exists():
            shutil.rmtree(base)
        base.mkdir(parents=True)
        (base / "SENTINEL_STALE").write_bytes(b"stale sentinel\n")
        stale = base / "stale_tree"
        stale.mkdir()
        (stale / "f1_000000.vti").write_bytes(b"stale frame\n")
        shutil.rmtree(base)
    captured = {"empty_bytes": {}}
    solver = None
    model = None
    grid = None
    try:
        model = alouette.Model("mms_ch")
        grid = alouette.Grid(nx=NX, ny=NY, lx=LX, ly=LY)
        solver = alouette.Solver(grid, model, dt=DT)
        # Cleanup barrier, following solver construction: no rank can write
        # an output before rank 0 has removed the stale tree.
        barrier(solver)
        solver.setField(0, makeIc())
        for token in FORMATS:
            scenarioDefaultIdentity(solver, base, token, nranks)
            barrier(solver)
            scenarioTruncate(solver, base, token, nranks)
            barrier(solver)
            scenarioAppendNan(solver, base, token, nranks)
            barrier(solver)
            scenarioAppendInf(solver, base, token, nranks)
            barrier(solver)
            scenarioCutoff(solver, base, token, nranks)
            barrier(solver)
            scenarioMissing(solver, base, token, nranks)
            barrier(solver)
            scenarioEmpty(solver, base, token, nranks, rank, captured)
            barrier(solver)
            scenarioMalformed(solver, base, token, nranks, rank)
            barrier(solver)
    finally:
        # Release every binding before the strict finalize().
        solver = None
        model = None
        grid = None
        alouette.finalize()
    if rank != 0:
        return 0
    rank0FileChecks(base, nranks, captured)
    print("PASS: Python OutputSeries append/restart matches the C++ collector "
          f"contract (np={nranks}, ascii + binary + hdf5; default vs "
          "explicit-default trees: identical file sets, byte-identical "
          "deterministic files, decoded-equal .h5 frames + collector entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
