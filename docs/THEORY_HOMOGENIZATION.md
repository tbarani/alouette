# Homogenization: theory and implementation

**Audience:** someone who wants the *why* behind the cell solvers and the
microstructure → effective-properties pipeline. Design records:
`DESIGN_M4_HOMOGENIZATION.md`, `DESIGN_M5_ELASTICITY.md`, `DESIGN_M6_PIPELINE.md`,
`DESIGN_VOXEL_INPUT.md`. **Status:** live. Code: `include/alouette/homogenization/`,
`src/homogenization/`, shared Anderson in `core/`.

---

## 1. The cell problem and the Lippmann–Schwinger fixed point

Both cell solvers use a **Lippmann–Schwinger fixed point**. Split the local
response into a homogeneous reference part and a polarization. In the
thermal problem let `g = E + D₊θ`, `J = λ_face g`, and
`P = (λ_face−λ₀)g`, where `D₊` is the forward face difference. Equilibrium
`D₋·J = 0` gives `λ₀ D₋·D₊θ = −D₋·P`. At each iteration, assemble `P` from
the current `g`, invert the reference equation spectrally only for nonzero
modes, and form the next compatible `g`. The x, y and z face differences
use their own physical spacings. In mechanics the polarization is
`σ − C₀:ε` and the tensor Green operator gives the compatible strain update.
The mean mode is pinned to the total sample count times `E` in both cases.
For a check of the thermal mean load see `m4.mean_gradient`.
The fixed point of this iteration with the **discrete** Green operator IS the
discrete network; that is the point of the WillotFD operator (below) rather
than the continuum one.

## 2. The Green operator: WillotFD vs classical

- The **classical Moulinec–Suquet** operator (continuum `ik⊗ik/k²`) rings at
  sharp interfaces and **diverges** at contrast 1e4 within 3x the FD budget;
  Anderson does not rescue it. It is kept behind `GreenOperatorKind::Classical`
  as the checked negative control.
- The **WillotFD** operator is the exact inverse of the 5/7-point finite-difference
  scheme (HEX1 in 3D for mechanics); the fixed point is exactly the discrete
  network, and the voxel-aligned laminate's series limit is **exact** under the
  derived harmonic face rule (`m4.laminate_2d` pins 8.7e-12; the arithmetic rule
  misses by 3.2e-2). The face rule is derived, not stylistic.
- The thermal stopping monitor uses **physical backward-difference symbols**
  consistent with the discrete flux. It reports the RMS divergence divided
  by the magnitude of the mean current; if coordinates carry length units
  this ratio has inverse-length units. The old pixel-unit monitor could
  stall at an exact fixed point on anisotropic grids (`m4.anisotropic_monitor`).
- `k = 0` carries the load: the operator's symbols vanish there and the rank
  owning global mode (0,0,0) pins `ε̂(0) = N·E` after every operator application.

Acceleration is `core::Anderson` (AA(5)) on the residual, with **global**
`MPI_Allreduce` inner products (per-rank sums are a correctness bug). Measured
6.78x vs the plain scheme. Rank invariance is bit-exact only on the plain scheme
with a fixed iteration count (Anderson's Gram matrix is an `MPI_SUM` whose order
changes with np).

## 3. The two cell problems

- **M4 thermal** (`ThermalCell`): steady scalar `div(λ(x)(∇θ + E)) = 0`,
  `λ*_{ij} = ⟨λ(∇θ_j + e_j)⟩_i`; `effective(i,j)` is one column per unit load;
  sweep `j` to fill the matrix. First real-space stencil in the code: the face
  precompute exchanges one ghost slice along the single split axis at
  construction (a ring shift; a naive same-neighbour `MPI_Sendrecv` pairing
  deadlocks, measured); multi-axis decompositions are refused loudly.
- **M5 mechanics** (`MechanicsCell`): steady tensor `div(C(x):ε) = 0`, strain
  form, WillotFD HEX1; `mean_stress(ij)` is the C* column. The constitutive
  seam is `LocalLaw` (strain in, stress out, no MGIS type in sight):
  `IsotropicLaw` is the fast path; `materials::MgisLaw` (only under
  `ALOUETTE_WITH_MGIS=ON`) implements it over ONE 1:1 MGIS manager whose
  integration points ARE the voxels; buffers are borrowed, never copied.
  `solve_newton` is the homogeneous-scope Newton on the fixed point.

## 4. M6: the microstructure → effective-properties pipeline

A phase-field microstructure evolves; at each snapshot its effective properties
are measured (λ*(t) via M4, C* via M5). The coupling is **post-hoc, one-directional**:
the phase field drives the property fields, never the reverse; the solvers are
unchanged as solvers; the composite voxel is, in the literature's own words,
only a material property modification (`DESIGN_M6_PIPELINE.md`).

Interface-crossing voxels carry the rank-one **laminate rule** (Lendvai–Kabel–
Schneider 2026), not a mixture average, with the fraction by the **lever rule**
over the model's coexistence pair `(c1, c2)`, never the raw `[0,1]` reading
(the house's wells sit at ±1 and 0.3/0.7; a naive reading gives smooth,
plausible-looking, WRONG composites). The normal comes from the **spectral**
gradient (exact, no halo). Sub-floor fallback voxels are loud and counted.
The four scalar maps (Threshold / HInterpolation / ReussMixture / VoigtMixture)
are ranked by measurement (`m6.scalar_maps`), never assumed. The measured claim
shape: a constant-FACTOR error reduction (0.5-2 orders; factors 13.99 at 64²,
8.50 at 128² vs the ≥2× floor), not a higher convergence order and not fewer
iterations.

## 5. Voxel input

`io/voxel.h` reads Mérope-style VTK legacy (binary big-endian or ASCII; the
file's DIMENSIONS are NODE counts, CELL_DATA is the voxel count, payload
x-fastest) and grayscale PNG (hand-written decoder; the gray value IS the phase
id). `PhaseMap` (`from_coeffs` = Mérope's Coeffs.txt, or `from_json`) →
`fill_local` with an explicit box origin → the cell solver. An unmapped id
throws; nothing defaults silently. Formats and fixtures are specified
byte-by-byte in `DESIGN_VOXEL_INPUT.md`, cross-validated against the real VTK
reader and PIL.

## 6. Where to read more

The four design notes above (each has a §10 with the measured outcome and the
review catches), `DESIGN_M5_ELASTICITY.md` §3g for the MGIS integration
conventions (component order, true shear components, 6x6 tangent, Temperature
required, s0/s1 discipline), `IMPLEMENTATION.md` §5 for the module layout.
