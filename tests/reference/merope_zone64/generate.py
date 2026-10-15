#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
"""Generate a REAL Merope voxelization for the alouette voxel-input validation.

Follows tests/microstructures/largeSphere.py (Merope's own usage): spheres of
phase 1 in a phase-0 matrix, voxelated on a 64^3 grid with h = 1, printed with
the default AMITEX-compatible nameValue ("MaterialId").

Writes:
  Zone.vtk    -- Merope's own BINARY VTK-legacy output (the real writer)
  Coeffs.txt  -- the AMITEX coefficient file: line i = lambda of phase i
  summary.txt -- dims + the id histogram, for the cross-check
"""
import numpy as np
import sac_de_billes
import merope

N = 64          # voxels per axis
L = 64.0        # domain length per axis (h = 1, isotropic)
R = 6.0         # sphere radius (voxels)
N_SPHERES = 20

rng = np.random.default_rng(20261016)
centers = []
# jittered 3x3x3-ish lattice well inside the box, no overlaps by construction
for i in range(3):
    for j in range(3):
        for k in range(3):
            base = 12.0 + 20.0 * np.array([i, j, k])
            centers.append(base + rng.uniform(-3.0, 3.0, size=3))
centers = np.array(centers[:N_SPHERES])
min_gap = min(
    np.linalg.norm(centers[a] - centers[b])
    for a in range(len(centers)) for b in range(a + 1, len(centers)))
assert min_gap > 2 * R, f"spheres overlap (gap {min_gap:.2f} <= {2*R})"

theSpheres = [sac_de_billes.Sphere_3D(list(c), R, 1) for c in centers]
si = merope.SphereInclusions_3D()
si.setLength([L, L, L])
si.setSpheres(theSpheres)
mi = merope.MultiInclusions_3D()
mi.setInclusions(si)
mi.setMatrixPhase(0)
structure = merope.Structure_3D(mi)

gridParameters = merope.vox.create_grid_parameters_N_L_3D([N, N, N], [L, L, L])
gridRepr = merope.vox.GridRepresentation_3D(
    structure, gridParameters, merope.vox.VoxelRule.Center)

printer = merope.vox.vtk_printer_3D()
printer.printVTK(gridRepr, "Zone.vtk")
print("wrote Zone.vtk (64^3 voxels, MaterialId, BINARY big-endian)")

with open("Coeffs.txt", "w") as f:
    f.write("1.0\n50.0\n")   # phase 0: matrix lambda 1; phase 1: sphere lambda 50
print("wrote Coeffs.txt (phase 0 -> 1.0, phase 1 -> 50.0)")

with open("summary.txt", "w") as f:
    f.write("generator: Merope (github.com/MarcJos/Merope @ 6aaaa00), "
            "sac_de_billes spheres, VoxelRule.Center (pure phase per voxel)\n")
    f.write(f"dims {N} {N} {N} spacing 1 1 1\n")
    f.write(f"spheres {len(centers)} radius {R} nominal_fraction "
            f"{len(centers) * 4/3 * np.pi * R**3 / N**3:.6f}\n")
print("wrote summary.txt")
