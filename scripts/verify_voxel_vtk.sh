#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file verify_voxel_vtk.sh
# \brief Check a Merope-format BINARY .vtk voxel file with the REAL VTK legacy
#        reader and dump a canonical text form of it.
# \author Tommaso Barani
#
# Usage:
#   ./scripts/verify_voxel_vtk.sh <file.vtk>
#
# Uses /usr/bin/python3 with the system VTK (NOT the spack env, whose
# LD_LIBRARY_PATH breaks VTK's OpenSSL linkage -- the verify_vti.sh precedent,
# measured again for this script: with the view's lib on LD_LIBRARY_PATH, even
# `import vtk` fails with "libcrypto.so.3: version `OPENSSL_3.3.0' not found").
#
# Why this exists: the voxel reader's fixtures are hand-authored to the
# byte-level spec of docs/DESIGN_VOXEL_INPUT.md section 2 (extracted from
# Merope's writer, GitHub MarcJos/Merope, commit 6aaaa00). A hand-authored
# fixture is only worth what an independent reader makes of it, so
# tests/test_voxel_cross_read.cxx authors one, runs THIS script on it, and
# compares the dump voxel-by-voxel against alouette::voxel::read_structure --
# two independent readers, one file, full agreement. The script doubles as the
# fixtures' endianness oracle (design note D6): VTK legacy BINARY is
# big-endian, so a fixture whose payload was written little-endian comes back
# byte-swapped (measured: ids 1/2/3 read back as 256/512/768) and the
# comparison FAILS, which is what the gate's negative control pins.
#
# THE CELL-DATA TRAP, stated because copying verify_vti.sh verbatim is wrong:
# in this format the voxels are the CELLS (the file's DIMENSIONS are NODE
# counts, one more than the voxels per axis), so the payload lives in
# GetCellData().GetScalars(), NOT GetPointData().GetScalars(). The latter
# returns an empty array for this file family -- an empty read that looks like
# "no scalars" rather than a wrong layer (design note 2.1, review catch in
# section 8.3).
#
# Canonical output (fixed line order, so tests can parse it):
#
#   dims <nx> <ny> <nz>     VOXEL counts. The reader's GetDimensions() are NODE
#                           counts; subtract 1 per axis, with the 2D rule
#                           max(z-1, 1) the design note 2.2 shares with
#                           Merope's own reader.
#   scalars <name>          the SCALARS name.
#   <i> <j> <k> <value>     one line per voxel, x-fastest -- the file's own
#                           payload order (design note 2.3), iterating the
#                           cell-data array.
#
# ...then one PASS/FAIL line on internal consistency: the cell-data array
# length must equal the product of the voxel dims (the same cross-check the
# reader performs against CELL_DATA, design note 2.1). Exit status 0 on PASS,
# 1 on FAIL. Printed values are integers for integer dtypes and %.17g for
# float/double.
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
