#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file verify_vti.sh
# \brief Check a .vti / .pvti / .pvd time series with the REAL VTK reader.
# \author Tommaso Barani
#
# Usage:
#   ./scripts/verify_vti.sh <dir-containing-pvd>
#
# Uses /usr/bin/python3 with the system VTK (NOT the spack env, whose
# LD_LIBRARY_PATH breaks VTK's OpenSSL linkage).
#
# Why this exists: an earlier revision of the writer emitted a malformed
# appended-binary block that ParaView refused to open while the project's own
# marker-only test still passed. Always verify with a real reader.
#
# FIXED (this revision): the script used vtkXMLImageDataReader unconditionally,
# which is the SINGLE-PIECE reader. On a parallel .pvti it returns 0 points, so
# every np>1 frame was reported as "READ ERROR" while the mosaic was fine --
# and three files name this script as the independent check for the parallel
# path (tests/test_m2_pvti.cxx, tests/test_io_output_3d.cxx, AGENTS.md), so that
# claim was never exercised. Now:
#
#   * the reader is chosen by extension (.pvti -> vtkXMLPImageDataReader);
#   * the mosaic's own <Piece Extent=...> list is parsed and checked for
#     NON-OVERLAPPING COVERAGE of the WholeExtent, for empty pieces, and for the
#     one-layer overlap VTK requires -- which is the property that actually
#     broke once before (a .pvti whose pieces did not overlap).
#
# The script is itself tested by scripts/verify_vti_selftest.sh.
set -euo pipefail

DIR="${1:?usage: scripts/verify_vti.sh <dir>}"
[[ -d "$DIR" ]] || { echo "not a directory: $DIR"; exit 1; }

exec env -u LD_LIBRARY_PATH -u PYTHONPATH -u PYTHONHOME \
  /usr/bin/python3 - "$DIR" <<'PY'
import os
import re
import sys

import vtk

d = sys.argv[1]
pvd = None
for n in sorted(os.listdir(d)):
    if n.endswith(".pvd"):
        pvd = os.path.join(d, n)
        break
if not pvd:
    print("FAIL: no .pvd found in %s" % d)
    sys.exit(1)

s = open(pvd).read()
files = [l.split('file="')[1].split('"')[0] for l in s.splitlines() if 'file="' in l]
times = [float(l.split('timestep="')[1].split('"')[0])
         for l in s.splitlines() if 'timestep="' in l]
print("pvd: %s  (%d frames)" % (pvd, len(files)))
if not files:
    print("FAIL: the collector lists no frames")
    sys.exit(1)


def whole_extent(path):
    """(nx, ny, nz) from the file's own WholeExtent, or None."""
    with open(path, "rb") as f:
        head = f.read(4096).decode("ascii", "replace")
    m = re.search(r'WholeExtent="(-?\d+) (-?\d+) (-?\d+) (-?\d+) (-?\d+) (-?\d+)"', head)
    if not m:
        return None
    v = [int(g) for g in m.groups()]
    return (v[1] - v[0] + 1, v[3] - v[2] + 1, v[5] - v[4] + 1)


def piece_extents(path):
    """[[x0,x1,y0,y1,z0,z1], ...] from the collector's <Piece> list."""
    with open(path) as f:
        txt = f.read()
    out = []
    for m in re.finditer(
            r'<Piece\s+Extent="(-?\d+) (-?\d+) (-?\d+) (-?\d+) (-?\d+) (-?\d+)"', txt):
        out.append([int(g) for g in m.groups()])
    return out


def check_mosaic(fn, path, want):
    """Structural checks on a .pvti: coverage, non-empty pieces, shared layer."""
    bad = 0
    ext = piece_extents(path)
    if not ext:
        print("  NO PIECES %s" % fn)
        return 1
    for pi, e in enumerate(ext):
        if e[1] < e[0] or e[3] < e[2] or e[5] < e[4]:
            print("  EMPTY PIECE %s piece %d extent %s" % (fn, pi, e))
            bad += 1
    if want is None:
        return bad
    for ax, (a, b) in enumerate(((0, 1), (2, 3), (4, 5))):
        lo = min(e[a] for e in ext)
        hi = max(e[b] for e in ext)
        if (lo, hi) != (0, want[ax] - 1):
            print("  PIECE COVERAGE %s: axis %d spans [%d,%d] but WholeExtent needs "
                  "[0,%d]" % (fn, ax, lo, hi, want[ax] - 1))
            bad += 1
    # The split axis: adjacent pieces must SHARE one point layer (VTK rejects a
    # disjoint partition), so the piece lengths must sum to MORE than the global
    # extent. Sum == extent means the pieces are disjoint.
    split = 2 if want[2] > 1 else 1
    a, b = (4, 5) if split == 2 else (2, 3)
    total = sum(e[b] - e[a] + 1 for e in ext)
    if len(ext) > 1 and total <= want[split]:
        print("  NO SHARED LAYER %s: pieces on axis %d sum to %d, global extent is "
              "%d -- the partition is disjoint and VTK will refuse it"
              % (fn, split, total, want[split]))
        bad += 1
    return bad


bad = 0
prev = None
for fn, t in zip(files, times):
    path = os.path.join(d, fn)
    if not os.path.exists(path):
        print("  MISSING %s" % fn)
        bad += 1
        continue

    want = whole_extent(path)

    if fn.endswith(".pvti"):
        bad += check_mosaic(fn, path, want)

    if fn.endswith(".pvti"):
        r = vtk.vtkXMLPImageDataReader()
    else:
        r = vtk.vtkXMLImageDataReader()
    r.SetFileName(path)
    r.Update()
    img = r.GetOutput()
    if img is None or img.GetNumberOfPoints() == 0:
        print("  READ ERROR %s (reader %s)" % (fn, type(r).__name__))
        bad += 1
        continue

    arr = img.GetPointData().GetScalars()
    if arr is None:
        print("  NO SCALARS %s" % fn)
        bad += 1
        continue

    dim = tuple(img.GetDimensions())
    if want is not None and dim != want:
        print("  DIMENSION MISMATCH %s: reader gave %s, file says %s" % (fn, dim, want))
        bad += 1
        continue

    # EVERY declared array must come back, not just the active scalars.
    # Checking GetScalars() alone would pass a frame that silently dropped the
    # other arrays -- which is the whole point of a multi-array frame, and what
    # a derived field like `mu` depends on. A dropped array is invisible in
    # ParaView (the variable simply is not in the list), so nothing else
    # notices either.
    want_names = re.findall(r'(?:P)?DataArray[^>]*Name="([^"]+)"',
                            open(path, encoding="utf-8").read())
    pd = img.GetPointData()
    got_names = [pd.GetArrayName(i) for i in range(pd.GetNumberOfArrays())]
    if sorted(want_names) != sorted(got_names):
        print("  ARRAY MISMATCH %s: file declares %s, reader gave %s"
              % (fn, want_names, got_names))
        bad += 1
    elif len(files) <= 5 or fn in (files[0], files[-1]):
        print("  arrays %s" % ",".join(got_names))

    lo, hi = arr.GetRange()
    if prev is not None and t <= prev:
        print("  NOT CHRONOLOGICAL %s: t=%s after %s" % (fn, t, prev))
        bad += 1
    prev = t
    if len(files) <= 5 or fn in (files[0], files[-1]):
        print("  OK %s: t=%8.3f dims=%s npts=%d name=%s range=[%+.5f,%+.5f]"
              % (fn, t, dim, img.GetNumberOfPoints(), arr.GetName(), lo, hi))

print()
if bad:
    print("FAIL: %d problem(s) across %d frames" % (bad, len(files)))
    sys.exit(1)
print("PASS: all %d frames load in the real VTK reader" % len(files))
PY
