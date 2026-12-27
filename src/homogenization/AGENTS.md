# Homogenization, Materials & Voxel Rules (`src/homogenization/`)

- **Green operators:** M4/M5 use `WillotFD` / HEX1 Green operators;
  `Classical`/`Continuum` are retained only as negative controls.
- **M4 thermal (`ThermalCell`):** Uses the harmonic face conductivity rule and
  `core::Anderson` with global `MPI_Allreduce` (single-axis split only;
  multi-axis splits are refused).
- **M5 elasticity (`MechanicsCell`) & MGIS (`MgisLaw`):**
  - MGIS is Host-only (`ALOUETTE_WITH_MGIS=ON` in a separate `build-mgis/`; see
    `.agents/skills/alouette-build-and-test/SKILL.md`).
  - `MgisLaw` uses zero-copy voxel views, requires `Temperature`, uses true
    tensor shear (`sigma_xy = 2 mu eps_xy`), 6x6 tangent `sigma = K eps`, 2D via
    `Nz = 1`, and `update()` promotes `s0 <- s1`.
- **M6 mapping pipeline (`PhaseFieldMap`, `LaminateLaw`):** Rank-one laminate
  with lever fraction over the model's coexistence pair `(c1, c2)` (never raw
  `[0, 1]`), and spectral normals.
- **Voxel input (`io/voxel.h`, `io/png.h`):** Mérope VTK legacy uses
  node-count `DIMENSIONS = voxels + 1`, `CELL_DATA` voxel count, big-endian
  binary or ASCII, x-fastest order. Grayscale PNG (8/16-bit) encodes
  `gray = phase id`. Use explicit `fillLocal` with box origin; unmapped IDs
  throw.
- **GPU residency:** Keep `LaminateLaw` residency matched to the cell;
  `gradient()`/`strain()` return device fields without Host pointers; MGIS and
  `solveNewton()` remain Host-only.
