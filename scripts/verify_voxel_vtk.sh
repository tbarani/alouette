#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file verify_voxel_vtk.sh
# \brief Check a Merope-format BINARY .vtk voxel file with the REAL VTK legacy
#        reader and dump a canonical text form of it.
# \author Tommaso Barani

set -euo pipefail

FILE="${1:?usage: scripts/verify_voxel_vtk.sh <file.vtk>}"
[[ -f "$FILE" ]] || { echo "not a file: $FILE"; exit 1; }

exec env -u LD_LIBRARY_PATH -u PYTHONPATH -u PYTHONHOME \
  /usr/bin/python3 - "$FILE" <<'PY'
import sys

import vtk

# The legacy integer dtypes VTK can hand back for SCALARS. Anything else is
# rendered with %.17g (float/double) or refused.
INT_DTYPES = {
    vtk.VTK_CHAR, vtk.VTK_SIGNED_CHAR, vtk.VTK_UNSIGNED_CHAR,
    vtk.VTK_SHORT, vtk.VTK_UNSIGNED_SHORT,
    vtk.VTK_INT, vtk.VTK_UNSIGNED_INT,
    vtk.VTK_LONG, vtk.VTK_UNSIGNED_LONG,
    vtk.VTK_LONG_LONG, vtk.VTK_UNSIGNED_LONG_LONG,
}
FLOAT_DTYPES = {vtk.VTK_FLOAT, vtk.VTK_DOUBLE}

path = sys.argv[1]

reader = vtk.vtkStructuredPointsReader()
reader.SetFileName(path)
reader.Update()
if reader.GetErrorCode() != 0:
    print("FAIL: vtkStructuredPointsReader reported an error on %s" % path)
    sys.exit(1)
image = reader.GetOutput()
if image is None or image.GetNumberOfCells() <= 0:
    print("FAIL: the reader produced no cells for %s" % path)
    sys.exit(1)

# DIMENSIONS are NODE counts; the voxels are the cells. The z-rule is
# max(z-1, 1) because a 2D file carries DIMENSIONS nx+1 ny+1 1 (design note
# 2.2); the same max applies per axis in the cross-check.
nodes = image.GetDimensions()
nx = max(nodes[0] - 1, 1)
ny = max(nodes[1] - 1, 1)
nz = max(nodes[2] - 1, 1)

# Legacy structured-points voxel data is CELL data -- see the header note.
array = image.GetCellData().GetScalars()
if array is None:
    print("FAIL: no CELL scalars in %s (the payload is cell data in this "
          "format; point data is the wrong layer)" % path)
    sys.exit(1)

dtype = array.GetDataType()
if dtype not in INT_DTYPES and dtype not in FLOAT_DTYPES:
    print("FAIL: unsupported SCALARS dtype %s in %s" % (array.GetDataTypeAsString(), path))
    sys.exit(1)

n_values = array.GetNumberOfTuples()
expected = nx * ny * nz
if n_values != expected:
    print("FAIL: cell-data size %d does not match the %dx%dx%d voxel dims "
          "(%d)" % (n_values, nx, ny, nz, expected))
    sys.exit(1)

print("dims %d %d %d" % (nx, ny, nz))
print("scalars %s" % array.GetName())
for p in range(n_values):
    i = p % nx
    j = (p // nx) % ny
    k = p // (nx * ny)
    if dtype in INT_DTYPES:
        value = "%d" % int(array.GetTuple1(p))
    else:
        value = "%.17g" % array.GetTuple1(p)
    print("%d %d %d %s" % (i, j, k, value))

print("PASS: %s: %dx%dx%d voxels, %d cell values, cell-data size matches"
      % (path, nx, ny, nz, n_values))
PY
