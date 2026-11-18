# Two-axis `.pvti` output (2026-11-16)

## Scope

Branch `audit/physics-identity`, commit `5478b8e`. Same-machine,
same-toolchain result (GCC 11.4.0, OpenMPI 4.1.8, heFFTe 2.4.1, 4 physical
cores). The main pore-migration working tree was not modified.

This records the resolution of the `.pvti` two-axis gap
(`docs/HEFFTE_LIMITATION.md` §6 item 1): `write_pvti_mosaic` now writes a
mosaic for a decomposition that splits both y and z, using two sequential face
exchanges. The real VTK reader is the gate.

## Result

| Check | Result |
|---|---|
| Targeted output surface (`m2.pvti_mosaic_{1,3,4}`, `m2.pvti_multiaxis_np8`, `io.output_3d_{1,4}`, `io.verify_vti_script`) | **7/7** |
| Default suite (Release, Python ON, MGIS OFF) | **264/264** (174 serial + 90 MPI) |
| MGIS tree rebuild + output/MGIS surface | **14/14** (the MGIS tree has 276 tests; the last full MGIS suite is the `11f6aa4` run, 274/275 + quiet `m2.strong_scale` rerun) |
| Doxygen | warning-clean |

The direct `m2.pvti_multiaxis_np8` run writes a 32x32x4 frame at np=8 (np > Nz
forces the two-axis split). The real VTK reader reports:

```text
pvd: out_pvti_multiaxis_evidence/m2_multiaxis.pvd  (1 frames)
  arrays u0
  OK m2_multiaxis_000000.pvti: t=   0.250 dims=(32, 32, 4) npts=4096 name=u0 range=[-0.00010,+0.00010]
PASS: all 1 frames load in the real VTK reader
ok    real VTK reader accepted the two-axis mosaic
ok    two-axis mosaic: 8 pieces, y sum 132 > 32, z sum 14 > 4
```

## What changed

- **Neighbour matching from the gathered box list.** The writer no longer
  walks a linear `rank ± 1` chain. It finds each rank's +y and +z neighbours by
  exact box match and refuses a box list that is not a Cartesian y/z grid
  rather than writing a mosaic with a hole.
- **Two sequential face exchanges.** The z exchange sends the local first
  z-plane and receives the +z neighbour's; the y exchange then sends the first
  y-plane of the **z-extended** field and receives the +y neighbour's, which
  already carries its z halo. The corner element arrives with the second
  exchange. The single-axis paths are preserved: a 2D y-only split sends
  `nx * ext_nz` with `ext_nz = 1` (the old row payload), and a z-only split
  skips the y exchange.
- **Piece extents.** Each piece extends by one layer in every split direction;
  the collector records those extents. The collector form follows the grid
  (3D even for a y-only split), not the split axis.
- **The gate.** `m2.pvti_multiaxis_np8` writes the frame and runs
  `scripts/verify_vti.sh` (the real `vtkXMLPImageDataReader`), then checks
  8 pieces, the whole x extent, y/z coverage, and that the y and z piece
  lengths sum to **more** than the global extents (the shared layers).

## Limits

- The pieces overlap by one layer in both y and z, so concatenating them
  double-counts the shared planes. This is the VTK requirement, not a writer
  bug.
- `scripts/verify_vti.sh`'s structural check only inspects the z shared layer
  (it picks one split axis); the test adds the y check, and the real reader is
  the authoritative acceptance.
- The MGIS full suite was not repeated for this I/O-only change; the MGIS tree
  was rebuilt and its output/MGIS surface re-run. The last full MGIS result is
  the `11f6aa4` run.
- No GPU measurement and no performance claim.

The logs are indexed with byte counts and SHA256 in `MANIFEST.md`.
