#!/usr/bin/env bash
# verify_vti.sh -- check a .vti / .pvd time series with the REAL VTK reader.
#
#   ./scripts/verify_vti.sh <dir-containing-pvd>
#
# Uses /usr/bin/python3 with the system VTK (NOT the spack env, whose
# LD_LIBRARY_PATH breaks VTK's OpenSSL linkage).
#
# Why this exists: an earlier revision of write_vti_2d emitted a malformed
# appended-binary block that ParaView refused to open while the project's own
# marker-only test still passed. Always verify with a real reader.
set -euo pipefail

DIR="${1:?usage: scripts/verify_vti.sh <dir>}"
[[ -d "$DIR" ]] || { echo "not a directory: $DIR"; exit 1; }

exec env -u LD_LIBRARY_PATH -u PYTHONPATH -u PYTHONHOME \
  /usr/bin/python3 - "$DIR" <<'PY'
import os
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
times = [float(l.split('timestep="')[1].split('"')[0]) for l in s.splitlines() if 'timestep="' in l]
print("pvd: %s  (%d frames)" % (pvd, len(files)))

bad = 0
prev = None
for fn, t in zip(files, times):
    path = os.path.join(d, fn)
    if not os.path.exists(path):
        print("  MISSING %s" % fn)
        bad += 1
        continue
    r = vtk.vtkXMLImageDataReader()
    r.SetFileName(path)
    r.Update()
    img = r.GetOutput()
    if img is None or img.GetNumberOfPoints() == 0:
        print("  READ ERROR %s" % fn)
        bad += 1
        continue
    arr = img.GetPointData().GetScalars()
    if arr is None:
        print("  NO SCALARS %s" % fn)
        bad += 1
        continue
    lo, hi = arr.GetRange()
    dim = img.GetDimensions()
    if prev is not None and t <= prev:
        print("  NOT CHRONOLOGICAL %s: t=%s after %s" % (fn, t, prev))
        bad += 1
    prev = t
    if len(files) <= 5 or fn in (files[0], files[-1]):
        print("  OK %s: t=%8.3f %dx%d npts=%d name=%s range=[%+.5f,%+.5f]"
              % (fn, t, dim[0], dim[1], img.GetNumberOfPoints(),
                 arr.GetName(), lo, hi))

print()
if bad:
    print("FAIL: %d of %d frames bad" % (bad, len(files)))
    sys.exit(1)
print("PASS: all %d frames load in the real VTK reader" % len(files))
PY
