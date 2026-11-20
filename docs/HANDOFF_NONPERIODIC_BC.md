# Implementation handoff: transform-based boundary conditions and AMR-test5 pore physics

**Audience:** the colleague implementing this work in alouette.  
**Status:** historical implementation proposal. For delivered capabilities see
the [theory manual](THEORY_ALOUETTE.md#5-mixed-boundary-heat-conduction) and
[G12 evidence](evidence/gpu_2026-11-18/G12_PROGRESS.md).

**Date:** 2026-11-13.  
**Immediate task:** implement and verify the mixed-boundary steady heat solver;
then integrate it into a boundary-aware pore solver, without changing the
existing periodic solver's answers.

## 0. Read this before editing anything

The user first asked for a pore closer to the cold end, then identified
PoroMigration's latest AMR test as the physical target. They subsequently
asked for the boundary-condition capability in the core, but **replaced the
implementation request with this detailed handoff request**. No boundary
implementation has been made in this session.

Read `AGENTS.md`, `docs/DEVELOPMENT_PLAN.md`, `docs/README.md`,
`docs/DESIGN_PORE_MIGRATION.md`, and
`docs/DESIGN_PORE_TEST5_ALIGNMENT.md`. The current development contract says
**periodic BCs only**. Non-periodic BC support therefore requires a documented,
scoped amendment, explicitly authorized by the user; do not quietly rewrite
the existing periodic contract. This handoff proposes that amendment for a
new opt-in solver path, not a replacement of the old one.

Terms used below:

- **Verified:** inspected in the current source or measured in this session.
- **Proposed:** a concrete implementation choice, still requiring the stated
  numerical checks before it is treated as established.
- **Unresolved:** inspect/derive/test this first; do not guess its value or
  claim source equivalence until closed.

No document can promise an error-free future implementation. The purpose of
the independently derived tests below is to catch errors in this specification
as well as in the code. Where a source fact is unresolved, it is named as a
blocking gate rather than filled in with an assumption.

## 1. Goal and non-goals

### Required outcome

Add a C++-core capability to solve, on a 2D rectangle,

```text
-div(k(x,y) grad T) = S(x,y),
T(x,0) = T_hot,  T(x,Ly) = T_cold,
normal conductive flux = 0 at x=0 and x=Lx.
```

It must support positive spatially varying conductivity, nonzero net latent
heat, MPI distribution, and an independently measured energy balance. Use
FFT-based sine/cosine transforms to solve the constant-coefficient reference
operator and precondition the variable-coefficient solve. Do not advertise
the variable-coefficient problem as a single diagonal transform solve.

Then couple this thermal solver to pore evolution with phase Neumann BCs and
potential mixed BCs, preserving the temperature-history term and actual phase
increments. A heat-only implementation is useful, but is **not** a completed
test5 reproduction if phase and potential remain periodic.

### Explicit non-goals for the first delivery

- No AMR implementation in alouette; convergence on uniform grids replaces AMR.
- No GPU claim, no 3D claim, no thousand-rank claim.
- No arbitrary Robin BCs, arbitrary per-face spatial Dirichlet functions,
  curved domains, or independently selectable BCs for every generated model.
- No modification of the frozen C coupling ABI or existing `FftKind` values.
- No phi clipping, constitutive retuning, automatic IC replacement, or changing
  stored regression references to hide a failure.
- No guarantee of deformation: translation can occur while the pore remains
  nearly circular. Deformation is an observable, not an acceptance assumption.

## 2. Repository state and source provenance

### Alouette

Working root on this machine: `/home/tb263902/projects/alouette`.
Inspected HEAD: `9c93f74e3a917d59d33b286c631bc1ba64c58787`.
There is substantial **uncommitted** work implementing and testing the
potential-primary frozen-temperature pore formulation. Preserve it.

Before starting, run `git status --short`, `git diff --stat`, and inspect
`git worktree list`. The observed untracked `.worktrees/` and
`docs/AUDIT_USABILITY_PERFORMANCE_GPU_2026-11-13.md` are not the BC work;
do not overwrite or delete them. Do not commit all untracked files blindly.
Prefer a user-agreed integration branch after identifying which current
changes the colleague is expected to inherit.

Existing relevant files:

| File | Why it matters |
|---|---|
| `include/alouette/fft/FftBackend.h` | Periodic real/complex transform interface; c2c/r2c semantics |
| `src/fft/HeffteBackend.cxx` | Periodic decomposition, MPI convention, FFT implementation |
| `include/alouette/core/SpectralGrid.h` | Periodic grid, FFT wavenumbers and offsets; not a mixed-BC grid |
| `include/alouette/core/Field.h` | Storage, local indexing, host access restrictions |
| `include/alouette/core/Collective.h` | Coordinated rank-local failures |
| `include/alouette/time/StabilizedSemiImplicit.h` | Existing integrator and its fixed periodic derivative plumbing |
| `src/time/StabilizedSemiImplicit.cxx` | `forward_state`, nonlinear evaluation, filtering, flux divergence |
| `include/alouette/models/PoreMigration.h` | Parameters, geometry descriptor, constitutive API |
| `src/models/PoreMigration.cxx` | Density, transient thermal, affine, and frozen potential-primary kernels |
| `include/alouette/homogenization/thermal/ThermalCell.h` | Existing source-free periodic unit-load cell problem |
| `src/homogenization/thermal/ThermalCell.cxx` | Harmonic face conductances, halo precedent, global monitoring |
| `src/python/bindings.h` | Runtime/ownership guards, live-object counting, `PySolver` |
| `src/python/pore_migration.cxx` | Existing pore bindings |
| `src/python/thermalcell.cxx` | Thermal wrapper and collective data validation precedent |
| `include/alouette/io/Output.h`, `src/io/Output.cxx` | Snapshot geometry and borrowed/derived fields |
| `include/alouette/io/Checkpoint.h`, `src/io/Checkpoint.cxx` | Transactional HDF5 restart precedent |
| `src/CMakeLists.txt`, `tests/CMakeLists.txt` | Build/test registration |

Do not use the default `Model::linear_symbol` plus a different FFT plan and
assume BCs are solved. `SpectralGrid` derivatives, flux divergence, filtering,
layout, IC coordinates, and I/O geometry would all still be periodic.

### External physical reference

PoroMigration checkout: `/home/tb263902/projects/PoroMigration`, inspected
clean at `10990304c14e2d3d77303c6aaea7df37060a31ac`.

Latest test: `tests/ThermalCoupling/2D_amr/test5/main.cpp`.
Introduced by `e284db7`; latest commit concerns pre-initialization rebalancing.
Its interface AMR criterion uses the phase band `0.0001..0.9999`.

Also inspect:

```text
src/TestParameters/TestParameters.hpp
src/TestParameters/TestParameters.cpp
src/PoreGeometry/PoreGeometry.hpp
src/Coefficients/{Susceptibility,PotentialMobility,LatentConcentration,ThetaPsi}.hpp
src/Coefficients/TwoPhaseConductivity.hpp
src/Integrators/{PotentialTime,PotentialDiffusion,LatentConcentration,
                TemperatureTimePotential,SolidGasPhaseChange}NLFormIntegrator.tpp
clusters/run_example_pleiades.sh
clusters/run_example_topaze.sh
```

SLOTH source: `/home/tb263902/projects/SLOTH`, inspected HEAD
`e5e39b00c4c4a8ae12c87f75138d7e23f052cdd7`. It contains unrelated local
modifications; do not reset, modify, or push this repository. Relevant kernel
files include `Integrators/FourierNLFormIntegrator.*`,
`DiffusionNLFormIntegrator.*`, `TimeNLFormIntegrator.*`, the coupling driver,
and the operator/integrator factory. Determine whether the reference binary
was built from this checkout, the installed headers under
`/home/tb263902/projects/SlothInstall`, or another revision. Source HEAD alone
is not evidence of which binary generated a reference result.

The PoroMigration repository is private CEA code. Cite the inspected paths and
revision; do not copy its sources or private outputs into a public artifact
without checking permission and licensing. Implement independently from the
specified equations and public dependencies.

## 3. Physical contract to freeze before implementation

### 3.1 Boundary conditions verified in test5

Use coordinates with bottom `y=0`, top `y=Ly`:

| Field | Left/right | Bottom/top |
|---|---|---|
| Phase phi | Homogeneous Neumann | Homogeneous Neumann |
| Temperature T | Intended homogeneous Neumann | T_hot / T_cold |
| Potential psi=mu/T | Homogeneous Neumann | psi_eq(T_hot) / psi_eq(T_cold) |

Test5 spells the fourth thermal boundary's name `right` with attribute 3.
Check how SLOTH resolves name versus numeric attribute; do not duplicate a
possible labeling defect. The intended insulated left/right problem above
is the proposed alouette contract. Record the source discrepancy.

The reference's variable named `mu` is actually **psi=mu/T**. Never apply
boundary values in J/mol to an unknown in J/(mol K).

### 3.2 Equations and signs

At the continuum level, using the existing port's symbols:

```text
phi_t = M_phi [lambda lap(phi) - W'(phi)
              + p'(phi) rho_s T (psi - psi_eq(T))],
C psi_t + b phi_t + theta_ref T_t = div(M_psi grad psi),
C = T chi(phi,T),
b = xi rho_s_tilde p'(phi),
M_psi = (1-clamp(q(phi),0,1)) xi D_v rho_vap_eq(T)/R,
-div(k(phi) grad T) = DeltaH xi rho_s_tilde phi_t.
```

The **thermal** latent source in test5 has NO p' factor. Verified in
PoroMigration's `LatentConcentrationNLFormIntegrator.tpp`: the coefficient is
multiplied by `(phi-phi_old)/dt`. Test5 supplies the constant
`-DeltaH xi rho_s_tilde` in the positive-stiffness Fourier weak residual.
Hence `-div(k grad T)=+DeltaH xi rho_s_tilde phi_t`.
The **potential** latent coefficient b is different and DOES contain p'.
Existing alouette transient temperature intentionally uses p' in its thermal
source; do not inherit it in a new path and call it test5-exact.

The temperature is solved **steadily at every coupling step**, not with
`c(phi) T_t` in the heat equation. Nevertheless T changes between steady
solutions, so `theta_ref (T_new-T_old)/dt` MUST remain in the potential
equation. `T_t=0` is not a valid shortcut here.

Keep the existing scope of constitutive clamps. Do not clamp the evolved
phase itself. Reuse the model's constitutive callables where applicable;
new thermodynamic derivatives must be generated with SymPy, not hand-coded.

### 3.3 Blocking source-normalization and scheduling audit

**Do this before assigning reference mobility or calling the schedule exact.**

1. Read SLOTH's actual time-discretization/operator factory and Allen--Cahn
   residual. Determine whether mobility is scaled by T, where the time-step
   factor is inserted, and which auxiliary temperature is used.
2. Derive the complete cell-local residual with units, not isolated terms.
3. Pin a uniform phase state with nonzero driving and compare the two codes'
   one-step phase increment. Include a state with nonzero W' and another with
   nonzero `(psi-psi_eq)` so neither term can be accidentally untested.
4. Read coupling/history updates: declared order is phi -> T -> psi, but
   establish exactly when old fields are promoted and which auxiliary states
   each subproblem sees. Write the resolved schedule in the fixture.
5. Audit every constructor/default of the reference coefficient classes,
   including flags not explicitly passed by test5. An uninitialized flag or
   runtime-dependent behavior is not an acceptable golden specification.

The existing port says `mobility=0.125` corresponds to a reference raw input
`-mob 250` divided by 2000 K. The script's raw 250 versus the port's 0.125
therefore **must not be interpreted as a proven 2000-fold physical speed
difference**. That earlier informal comparison was insufficient. Verify the
current reference normalization rather than changing the coefficient to 250
on faith. This handoff deliberately does not settle it without that audit.

### 3.4 Geometry and run inputs: defaults are not a reference run

The checked-in cluster scripts target **test4**, not test5. Their overrides
plus `TestParameters.hpp` defaults suggest this candidate:

```text
Lx=50e-6 m, Ly=300e-6 m
centre=(50e-6,250e-6) m
R=25e-6 m, ax=ay=1, epsilon=1e-6 m
T_ref=2000 K at the INITIAL pore centre, G=1e5 K/m
T_hot=T_ref+G*centre_y=2025 K
T_cold=T_ref-G*(Ly-centre_y)=1995 K
rho_s_tilde=5e-6 mol/m^3
raw phase mobility option=250 (normalization unresolved above)
dt=1e-9 s, t_end=5e-4 s
```

Get the actual test5 command and `Simulation_params` if available; otherwise
label this a **proposed fixture**, not a reproduced published/measured case.

The centre is at **x=Lx**: the domain contains a half-pore touching the
reflecting right boundary. It is not a centered full pore and not evidence
of cylindrical geometry. For contour comparison either reflect the half-pore
across x=Lx into a full pore, or use symmetry-aware observables. Do not close
the open half-contour along the wall and count that wall as pore perimeter.

Changing centre_y while recomputing T_hot/T_cold with these formulas retains
the INITIAL centre temperature; moving a pore under fixed end temperatures
does not. Expose these as distinct configuration choices. During a run hold
the end temperatures fixed; never recenter the temperature profile on the
moving centroid.

## 4. Numerical design choice: separate new path, cell-centred finite volumes

**Proposed and explicit:** use a cell-centred, conservative two-point-flux
discretization, with a transform-diagonal constant-coefficient reference.
This is an **FFT-preconditioned finite-volume method**, not a claim of
spectral spatial accuracy or byte-equivalence to SLOTH's Q1 finite elements.
Verify convergence toward the same continuum problem.

Do not mix this layout with the old periodic point samples:

```text
hx=Lx/Nx, hy=Ly/Ny
x_i=x_origin+(i+1/2)hx,  i=0..Nx-1
y_j=y_origin+(j+1/2)hy,  j=0..Ny-1
```

All new-path phi/T/psi fields share these centres. Boundary data live on
faces at x=0,Lx and y=0,Ly. `Nx,Ny` mean CELLS in this path, not FE node
counts. Do not change `SpectralGrid`'s existing coordinate semantics.

### 4.1 Discrete positive operator A=-div(a grad)

For an interior face between cells c and n:

```text
a_face = 2*a_c*a_n/(a_c+a_n)
contribution to (A u)_c = a_face*(u_c-u_n)/h_axis^2
```

Use positive finite conductivity at every thermal cell; validate before
division. For potential mobility zero is allowed and requires a separately
safe harmonic-mean implementation with zero conductance when either side
is zero. Negative or non-finite mobility is refused. Do not route mobility
through a thermal-only positive-coefficient refusal.

For an insulated boundary: face contribution is zero; no periodic wrap.

For a Dirichlet face with specified u_b and cell-centre coefficient a_c:

```text
distance centre-to-boundary = h_axis/2
matrix diagonal contribution = 2*a_c/h_axis^2
RHS boundary contribution   = 2*a_c*u_b/h_axis^2
```

This boundary rule models constant a_c over the outer half-cell. Keep that
convention in the laminate analytic comparison. A prescribed separate boundary
coefficient would be a new API/discretization, not a casual substitution.

For example, with constant a and one y Dirichlet boundary, a boundary row
has `(3a*u_0-a*u_1)/hy^2`, not `(2a*u_0-a*u_1)/hy^2`. With `Ny=1` and
Dirichlet data at both y ends, it has `4a*u_0/hy^2`, with both boundary RHS
terms. Test these tiny-grid cases explicitly.

Use local volume-weighted inner products reduced across the solver's actual
communicator. On this uniform grid the volume factor cancels in CG ratios,
but include it in reported physical norms and balances.

### 4.2 Transform basis: DCT-II in x, DST-II in y

For insulated x faces, the eigenvectors of the homogeneous constant-a
operator are

```text
cos(pi*p*(i+1/2)/Nx),       p=0..Nx-1
lambda_x(p)=4*sin(pi*p/(2*Nx))^2/hx^2.
```

For homogeneous Dirichlet y faces:

```text
sin(pi*(q+1)*(j+1/2)/Ny),   q=0..Ny-1
lambda_y(q)=4*sin(pi*(q+1)/(2*Ny))^2/hy^2.
```

The mixed 2D eigenvalue is `a0*(lambda_x+lambda_y)`. There is **NO zero
eigenvalue** in this mixed problem: the y sine index starts at 1. Do not
zero the `(p=0,q=0)` coefficient as though it were a periodic Poisson mode.

FFTW real-to-real plan kinds for these cell-centred bases:

| Direction | Forward | Inverse |
|---|---|---|
| x Neumann | `FFTW_REDFT10` (DCT-II) | `FFTW_REDFT01` (DCT-III) |
| y Dirichlet | `FFTW_RODFT10` (DST-II) | `FFTW_RODFT01` (DST-III) |

Each 1D forward/inverse pair multiplies by `2*N`; normalize the 2D inverse
by **`1/(4*Nx*Ny)`**. Unlike r2c this is a full REAL coefficient array, not
`Nx/2+1` complex storage. There are no Hermitian weights or r2c Nyquist-column
rules. For residual checks use physical-space norms initially; raw DCT/DST
coefficient squares have nonuniform endpoint weights and cannot be summed as
an unweighted Parseval norm.

**Do not use DST-I here.** DST-I is appropriate to a different placement of
unknowns/endpoints. Changing to nodal unknowns would require a complete
re-derivation of spacing, boundary rows, eigenvalues, output, and normalization.

### 4.3 Inhomogeneous data and the reference inverse

For uniform hot/cold end data define the lift

```text
ell(y)=T_hot+(T_cold-T_hot)*(y-y_origin)/Ly
T=ell+theta.
```

Let `A_hom` be the matrix from section 4.1 with homogeneous Dirichlet faces,
and let `b_bc` contain the actual boundary values. Then solve

```text
A_hom(theta) = S + b_bc - A_hom(ell).
```

For variable k the lift is NOT generally a solution: do not drop
`b_bc-A_hom(ell)`. With constant k and zero source it cancels to roundoff.
For the linear solve use PCG with the fixed, SPD preconditioner

```text
P = k0 * A_unit_mixed
P^{-1}r = inverse_transform(transform(r)/(k0*(lambda_x+lambda_y))).
```

Choose k0 from globally reduced coefficient extrema (midpoint is a reasonable
initial choice); freeze it for that PCG solve. Check symmetry/positivity
before assuming CG is valid. Do not change the preconditioner within ordinary
PCG; use a flexible method if that is later required.

Zero and nonzero mean S are both legal here. Dirichlet reservoirs carry the
imbalance. **No source-mean subtraction and no uniform thermostat.**

For all-Neumann phi the reference is DCT-II in both axes. Its Laplacian has
a genuine constant null mode; `I+dt*M*lambda*A` remains invertible and must
preserve a constant field. A separate pure-Neumann Poisson API would need
compatibility and a gauge; do not accidentally expose one without them.

## 5. Proposed code boundaries and files

Names below are proposals: first search the current tree for collisions.
Every new public header has a companion `.cxx`, resource ownership is RAII,
and FFTW/MPI implementation types stay out of public headers where possible.

```text
include/alouette/core/BoundaryGrid.h
src/core/BoundaryGrid.cxx
    Cell-centred 2D geometry, origins, counts, owned y-slab, neighbour layout.

include/alouette/fft/RealTransform.h
src/fft/RealTransform.cxx
    Real tensor-product transform, per-axis basis, explicit forward/inverse
    conventions; FFTW plan/buffer RAII; initial serial implementation.

include/alouette/fft/DistributedRealTransform.h
src/fft/DistributedRealTransform.cxx
    MPI transpose implementation of the same real-transform contract.

include/alouette/thermal/BoundaryConduction.h
src/thermal/BoundaryConduction.cxx
    Mixed-BC FV operator, face conductances, source, boundary RHS, PCG,
    residual, temperature, and boundary-heat balance.

include/alouette/time/BoundaryPoreSolver.h
src/time/BoundaryPoreSolver.cxx
    Opt-in coupled boundary-aware phase/T/psi driver, actual increments,
    staged step commit, checkpoint state, thermal diagnostics.

src/python/boundary_conduction.cxx
src/python/boundary_pore.cxx
    Thin wrappers with Runtime guards and ownership rules.

tests/test_real_transform.cxx
tests/test_boundary_conduction.cxx
tests/test_boundary_pore.cxx
tests/python/boundary_pore.py
```

`thermal/` here denotes a source-driven PDE service, NOT homogenization.
Confirm this module placement in the contract amendment before writing files.
Do not turn M4's `ThermalCell` source-free unit-load/effective-property API
into this driver. Its tests and stopping-monitor semantics are different.

Do not subclass `StabilizedSemiImplicit` merely to override `apply_update`:
its surrounding derivative and flux plumbing remains periodic. Retain the
existing solver unmodified. Reuse constitutive functions, generic Field,
Runtime, collectives, IO, and algebra where contracts genuinely match.

If extracting pore constitutive helpers for the new driver, keep the legacy
path's evaluation order unchanged and require the existing bit-exact
promotion anchors to re-pass. Do not refactor the entire old model in the
same change as adding boundaries.

## 6. Step-by-step implementation and exit checks

### Step 1 — Freeze scope, source facts, and reference inputs

1. Make the scoped non-periodic contract amendment and link this handoff.
2. Resolve section 3.3's mobility/history/constructor questions.
3. Store an explicit reference-input JSON plus units and provenance, separating
   raw reference options from internal alouette coefficients.
4. Add a new named example/case; keep example 17's default behavior unchanged.
5. Record the expected geometry type: half-pore on a symmetry wall or reflected
   full pore. Do not reuse its periodic collar refusal on a wall-attached pore.

**Exit:** source equations, coefficients, timing/history, BCs, geometry and
initialization are unambiguous. No physical reference claim before this exit.

### Step 2 — Implement and independently test the serial transforms

1. Discover FFTW explicitly in CMake. Current `Heffte::Heffte` linkage is not
   a portable promise that direct FFTW headers/symbols are public transitives.
   Inspect available imported targets/pkg-config; if necessary use a small
   project Find module with `find_path(fftw3.h)` and `find_library(fftw3)`.
   Do not hard-code a Spack store hash. Link the direct dependency explicitly.
2. Start with double precision, CPU, `FFTW_ESTIMATE`, one FFTW execution thread.
   Planning may alter arrays with other flags; never plan on live solver data.
   Never call `fftw_cleanup()` from an object destructor (it affects other plans).
3. Wrap plans and scratch in RAII; create plans outside parallel regions.
   Catch allocation/plan failures before any subsequent collective.
4. Implement contiguous x transforms and y transforms with verified strides
   for Field's x-fast storage. A 2D FFTW plan's dimension ordering is not
   alouette's `(Nx,Ny)` naming: verify it with a rectangular mode test.
5. Keep inputs read-only as an API contract; stage internally if necessary.

**Tests:** direct O(N^2) sums for the DCT-II/DST-II definitions, round trip,
single-mode eigenvectors, rectangular and anisotropic grids, odd/even counts,
Nx or Ny equal to 1, preservation of input bytes, and invalid sizes.
Use a relative L2 round-trip target of `1e-12` on O(1) fixtures. Compare the
assembled dense tiny-grid matrix to every transform eigenpair to `1e-12`
relative to the matrix scale. A round trip alone cannot catch the wrong basis.

### Step 3 — Implement the FV operator and serial heat solve

1. Implement the boundary rows and harmonic faces from section 4.1.
2. Assemble the lift and full RHS. Keep operator application independent of
   the transform implementation for the cross-check.
3. Implement PCG with real-space residuals, bounded iterations, and finite
   positive `p.Ap`/`r.Pinv.r` checks. Use global reductions in the eventual
   distributed path; do not later replace local norms piecemeal.
4. Recompute the **true unpreconditioned** residual of the returned T. Stop
   on a documented `atol + rtol*||rhs||` criterion; report units/norm definition.
   For very small/nonzero RHS provide an absolute floor, not division by zero.
5. Stage outputs. A bad coefficient, nonconvergence, or non-finite result must
   not leave a plausible partially updated temperature in a coupled solver.
6. Compute boundary heat flow using the same face distances and conductances
   as the operator; do not differentiate T with periodic Fourier symbols.

**Independent thermal gates:**

- Constant k, S=0: reproduce the imposed linear T at cell centres to `1e-11`
  times a declared temperature scale (include T_hot != T_cold).
- Constant k and constant positive S: continuum solution
  `T=ell+S*y*(Ly-y)/(2k)` with relative coordinates. For this cell-centred
  boundary closure expect discretization error, not exact nodal reproduction;
  measure second-order convergence on three grids and boundary balance.
- A nonzero mixed cosine/sine manufactured solution: compare discrete RHS
  assembled by an independent tiny dense matrix, then a continuum refinement
  study. Do not manufacture RHS with the production operator alone.
- A voxel-aligned laminate normal to y: compare flux against the series
  resistance including half-cell boundary resistances. A lateral laminate
  tests the complementary direction. Use anisotropic spacing and noisy seeds.
- Dense direct solve comparison on at least one heterogeneous 7x11 grid.
- Positive source balance: `sum_boundary(q_out*A_face) = sum_cells(S*V_cell)`
  with **physical** `q_out=-k grad(T).n`. Test S with nonzero mean.
- An arbitrary-vector check that A is symmetric and `v.Av>0` for mixed BCs.
- Refuse zero/negative/NaN/Inf thermal conductivity and iteration exhaustion.

For algebraic tests aim for `1e-10` relative residual/balance on scaled O(1)
fixtures and tighter errors where exact. Freeze tolerances and scale definitions
in the tests before running the physical pore comparison; do not choose them
from the final observed deformation.

In 2D report integrated heat quantities **per unit out-of-plane depth**:
cell measure is hx*hy and boundary-face measure is hx or hy. The integrated
source and integrated boundary heat both then have units W/m, not W, unless
an explicit physical thickness has been supplied. State the convention in
CSV/JSON names and documentation.

### Step 4 — Add distributed transforms and non-wrapping halos

Initial production decomposition: 2D y slabs with full x rows. Support uneven
partition counts; the existing user benchmark used np=12 but the API must
not quietly require divisibility. An explicit v1 rank ceiling
`np <= min(Nx,Ny)` is acceptable if documented and checked collectively.

Recommended distributed transform sequence:

1. Each rank transforms its complete x rows locally.
2. Partition global x into contiguous blocks x_r. Alltoallv from y slabs to
   x slabs so each rank owns all y values for its subset of x coefficients.
3. Each rank transforms its full y columns. This is the real coefficient
   layout: `(local_x_count, global_Ny)` with explicit global x origin.
4. Apply the eigenvalue inverse using GLOBAL p and q indices.
5. Invert y, reverse the transpose, invert x, and apply the 2D normalization.

For an original rank s with n_y[s] rows and destination r with n_x[r]
columns, send count is `n_y[s]*n_x[r]`. On r the count received from s is
`n_x[r]*n_y[s]`. Explicitly pack/unpack in a documented x-fast order, use
prefix displacements, and bounds-check integer counts before MPI calls.
The inverse swaps the decomposition and count roles; do not reuse forward
displacements without deriving them. In x-slab Field storage a full y column
has stride `local_x_count`, not stride one.

FV stencil halos exchange adjacent y rows, **not a ring**. Top and bottom
physical neighbours are MPI_PROC_NULL and use their BC rows. For np=1 no
halo exchange is needed. Exchange coefficient rows when coefficients change
and iterate rows at every operator application. Derive neighbours from the
layout rather than assuming a stale periodic rank chain. In the future
multi-axis extension face/corner communication must be designed separately;
v1 should refuse unsupported layouts.

Use the passed communicator throughout, including FFT transposes, scalar
norms, bad-input flags, and IO. No hard-coded MPI_COMM_WORLD. The sanctioned
opaque boundary is the MPI handle VALUE reinterpreted to/from `void*`, not
the address of an MPI_Comm variable. An address-of-handle error aborted an
earlier pore test harness in this working tree.

**Exit tests:** np=1/2/3/4 on uneven rectangular grids, field reconstruction,
serial/distributed reference-inverse agreement, global thermal balance,
rank-local bad-coefficient and bad-shape refusals with timeouts,
MPI_COMM_SELF isolation, no-wrap negative control, and global-index-offset
negative control. Do not demand bit identity of a tolerance-stopped PCG
trajectory across rank counts; reductions can change roundoff/iteration count.
Demand bounded true residual and pointwise agreement against the same solution.

Do not gather the whole problem onto rank 0 as the production implementation.
A gather is acceptable ONLY in an explicitly labelled test oracle.

### Step 5 — Implement the coupled driver with real histories

Do not simply overwrite T between calls to the existing periodic `Solver.step()`.
That would leave periodic phase/potential operators, incorrect boundary fluxes,
and omit the thermal-history contribution.

Introduce explicit accepted state `(phi^n,T^n,psi^n,t_n)` and staged trial
fields. The target backward-Euler residuals are, after section 3.3 resolves
the reference coefficient evaluations,

```text
R_phi = (phi^{n+1}-phi^n)/dt
        - M_phi[lambda lap_N(phi^{n+1})-W'(phi^{n+1})
                +p'(phi^{n+1}) rho_s T* (psi* - psi_eq(T*))],

R_T   = A_k(phi*)(T^{n+1}) - b_T
        - DeltaH xi rho_s_tilde (phi^{n+1}-phi^n)/dt,

R_psi = C* (psi^{n+1}-psi^n)/dt
        + A_M*(psi^{n+1}) - b_psi
        + b* (phi^{n+1}-phi^n)/dt
        + theta_ref* (T^{n+1}-T^n)/dt.
```

Here A denotes the positive FV operator, b_T/b_psi the corresponding
Dirichlet boundary RHS, and `*` explicitly denotes the source-audited
lagged/current evaluation, NOT unspecified freedom for the implementer.
Do not conflate latent coefficient b* with boundary RHS b_psi.

Recommended first milestones:

1. Implement a one-pass phi -> T -> psi schedule only after its `*` states
   match a written reference schedule. Label it staggered, not monolithic.
2. If a fully converged coupled step is needed, add Picard/Newton iterations
   without promoting old fields inside them. Use true coupled residuals,
   damping and an iteration cap. Do not silently replace the reference's
   staggered method by iterating it and still claim discrete equivalence.
3. For the potential solve with frozen C*/M*, the matrix
   `diag(C*/dt)+A_M*` is SPD for C*>0 and M*>=0, even when mobility vanishes
   in solid cells. Use an SPD reference mass-plus-Laplacian preconditioner.
   Do not apply CG to an unfrozen nonlinear Jacobian without checking it.
4. The Allen--Cahn nonlinear Jacobian can be indefinite. Do not blindly use
   PCG for it. Start with a tested damped Newton/Krylov method or a clearly
   specified first-order semi-implicit variant; if the latter differs from
   the reference, state that and establish convergence to the same solution.
   Any new nonlinear derivative is generated and checked against the kernel.
5. Compare un-divided potential residuals with C on the time term. Avoid
   expanding `div(M grad psi)/C` unnecessarily in this new FV path: the
   conservative face operator already expresses it without a gradient-C
   cancellation. This is a new discretization, not a reason to delete the old
   frozen potential-primary split or change its anchors.

**Crucial histories:** thermal latent heat uses the ACTUAL accepted-to-trial
phase increment; the potential thermal term uses the ACTUAL temperature
increment. A continuum rate evaluated before the new state is known is not
the same quantity. If dt/substeps change, every increment uses the current
inner dt. Refuse unsupported substepping until this is implemented correctly.

**Filtering policy must be explicit.** Keep the old periodic path's filtering
unchanged. This new FV path is not a periodic collocation method, so copying
its r2c 2/3 mask to real sine/cosine coefficients is not justified. If a
high-mode filter is introduced, specify each field's basis, boundary lift,
cutoff and when it acts, then repeat balance and resolution tests. Do not
add/remove a filter merely to make the pore run. The user prohibited filter
removal as a workaround; obtain an explicit design decision for this genuinely
new discretization before running the new physical case.

**Initialization:** verify the reference's pre-relaxation target and volume
behavior; an unconstrained free Allen--Cahn steady solve can remove a finite
pore. Do not silently collapse it and call it pre-relaxed. Record before/after
radius, area, interface energy, thermal residual and potential departure.
Initialize the potential boundary lift and equilibrium field using the solved
physical T, not a guessed frozen profile. Save a frame before AND after any
pre-relaxation so the initial-state change is visible.

**Step transaction:** only commit phi, T, psi, time and histories when every
subsolve/validation succeeds on every rank. A failed step leaves accepted
state intact, with a coordinated failure message. Do not continue after a
temperature solve reports nonconvergence.

### Step 6 — Add coupling-specific verification before the SI run

- Uniform equilibrium/no-driving test and analytic constant-phase limits.
- Nonuniform kernel assembly versus independent residual transcription with
  nonzero phase AND temperature increments. Set each increment to zero in
  separate negative controls so omission of either coupling term is detected.
- A manufactured coupled problem with independent sources and first-order
  temporal refinement at the SAME final physical time.
- Source sign tests: positive phi increment produces the predicted thermal
  response; reversing it reverses latent heat. Do not test only S=0.
- Potential reservoir budget using the actual FV boundary flux and all C/b/
  theta terms. Total reconstructed rho is NOT assumed exactly conserved:
  the reference latent coefficients are approximations to constitutive
  derivatives, and Dirichlet potential ends are material reservoirs.
- Physical boundary heat balance at every sampled step, including net source.
- Gradient reversal/reflected geometry test for migration direction, with
  temperature-dependent material properties transformed consistently.
- np=1/2/3/4, uneven partitions, restart across ranks, iteration-failure
  transaction, a rank-local NaN, unsupported boundary combinations.
- A three-level spatial study of migration and contour circularity, not just
  success/no-NaN. Compare same initial geometry and final physical times.

Do not establish a physical displacement tolerance by recording the first
run's value. Freeze convergence and balance criteria before comparing runs.
Archive fields and enough diagnostics to explain a failure, not only PASS.

### Step 7 — Checkpoint and output integration

New checkpoint identity: e.g. `pore_migration_mixed_bc_v1`, distinct from
`pore_migration`, `pore_migration_potential`, and the historical prototype.
The checkpoint stores grid placement/origin, BC kinds/values, physical
parameters/fingerprint, scheme and coupling schedule, time/dt, accepted
phi/T/psi and every history affecting continuation. If a thermal update
cadence is ever supported, its counter and held fields are state too.
Warm-start Krylov vectors are optional caches, not hidden physical history.

Stage all validation/read buffers before mutation. Test wrong-BC, wrong-grid-
placement, wrong-model, parameter-mismatch and malformed-file refusals with
zero changes to live state. Do not rely on the old checkpoint root metadata
being sufficient: it currently knows periodic solver fields/geometry, not the
new BC contract.

For cell-centred field samples, existing point-data VTI can represent them
with Origin `(x_origin+hx/2,y_origin+hy/2,...)` and Spacing `(hx,hy,...)`.
That omits explicit face locations from the sampled point mesh, which is
fine if documented; alternatively add deliberate CellData support. Do not
write cell-centred values with the old zero-origin point geometry. Existing
parallel mosaics share point rows; preserve reader-valid overlaps without
double-counting them when computing global diagnostics.

Write phi,T,psi,rho plus enough diagnostics to interpret the coupling:
thermal residual, subsolve iterations, total latent heat and outward boundary
heat, potential reservoir flux/budget, min/max state, and actual timestep.
Use `OutputSeries`, extending its generic grid interface only if necessary;
do not force a fake periodic `Solver` merely to satisfy a Python wrapper.

Circularity is `4*pi*A/P^2` with A and P from the SAME phi=0.5 contour.
Do not combine thresholded area and diffuse TV perimeter (that gave C>1).
For the reference half-pore reconstruct its reflected contour first. Record
the contour extraction convention and convergence error; a five-digit change
near C=1 is not evidence of a physical shape instability by itself.

### Step 8 — Bind, document, and run the candidate case

1. Add thin bindings only after the C++ tests pass. Keep pybind11 out of core.
2. Match `(Nz,Ny,Nx)` array convention, global-versus-local contract, rank
   slicing, MPI collectivity, keep-alive and strict runtime finalization.
3. Test shape errors, unknown BC names, zero-copy/copy semantics, lifecycle,
   serial C++/Python equivalence, MPI restart, and actual VTK reading.
4. Expose BCs and steady-thermal selection explicitly; do not repurpose
   `fft="r2c"` to mean DST/DCT or change example 17's defaults silently.
5. Start short and small, then resolution/temporal comparisons, then the
   500-microsecond candidate only if the shorter evidence and measured cost
   justify it. Do not automatically reuse reference dt=1e-9 with an untested
   alouette scheme or promise that more substeps fixes a spatial instability.
6. Save into a NEW output directory. Never overwrite the user's historical
   `examples/17_pore_morphology/out_pore_morphology_py` or the completed runs.

## 7. Build, regression, and performance protocol

On THIS machine the env view is
`/home/tb263902/projects/alouette/.spack-env/view`. Source the supported
environment setup if available and verify it. Do not copy historical
`/home/tommy/...` paths blindly. The system make and view make have differed:
the pybind11 LTO link fails if PATH selects make 4.3 while the cached build
uses gmake 4.4 FIFO jobserver syntax.

Example commands (run from repository root, after environment activation):

```bash
export PATH="$PWD/.spack-env/view/bin:$PATH"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
OMP_NUM_THREADS=1 ctest --test-dir build -R '^bc\.' --output-on-failure
OMP_NUM_THREADS=1 ctest --test-dir build -R '^pore_migration\.potential_' --output-on-failure
cmake --build build --target run-ctest
git diff --check
git ls-files '*.cpp' '*.hpp'
```

Implementation update (2026-11-16): steps 1–4 now have `bc.*` checks; the
coupled pore path remains planned. See `STATUS_NONPERIODIC_BC_2026-11-16.md`
for the implementation evidence and the changed external reference branch.
The remaining names below are proposed. Add every MPI-launching entry
with `LABELS mpi`, a finite timeout and OMP_NUM_THREADS=1 for correctness tests.
Reconfigure after CMake edits before building new targets. Build/test the
Python-OFF shared-library configuration too; the frozen ABI consumer must
continue to work. Do not change generated free-energy SHA baselines unless
an explicitly intended generator change requires it.

Recorded pre-BC regression baseline from the ongoing potential campaign:
serial 158/160, MPI 83/83. Two serial failures were independently reproduced
on untouched HEAD: `docs.doxygen_clean` (unresolved `data()` reference in
`FftBackend.h`) and `t.monotone_schedule` (archive checksum). The old pinned
checksum was not updated; the untouched and modified archives were byte equal.
These are historical observations, not permission to ignore a new failure.
Re-establish the baseline at the colleague's exact starting tree/toolchain,
then compare. Later small working-tree edits only had focused tests rerun;
do not imply the broad suites verified every later edit.

Wall time is the user's priority. This machine was measured as 32 physical
cores/64 hardware threads. Short old-periodic-case benchmarks favored
12 MPI x 4 OpenMP threads (~44--46 s per 10,000 steps); that is NOT a prediction
for the new transform/transposition/Krylov workload. Benchmark the new solver
after correctness. Report time separately for phase, thermal PCG/transforms,
potential solve, MPI reductions/transposes, and IO. Avoid spawning FFTW
threads inside already threaded Kokkos/rank placement without a measured plan.
Do not run competing MPI jobs during a timing comparison.

Temperature update cadence is a later optimization: default one solve per
accepted inner step. Skipping solves changes thermal history and cannot be
added without cadence refinement, budget tests and checkpoint metadata.

## 8. Suggested commit sequence and deliverables

Each numbered item is independently reviewable. Do not push without asking.

1. Contract amendment, verified source audit, frozen input fixture and gate table.
2. BoundaryGrid + serial real transforms + independent basis/eigenvalue tests.
3. Serial mixed-BC conduction + PCG + source and boundary-balance tests.
4. Distributed transpose/halos + uneven-grid/MPI/refusal/isolation tests.
5. Boundary-aware pore residuals + source-normalized one-step/coupling tests.
6. Staged coupled driver + restart/IO + temporal/spatial studies.
7. Python/CLI/example + real-reader and end-to-end checks.
8. Physical reference comparison and performance report, with limitations.

Handoff artifacts the implementer must leave:

- Exact source/build revisions and actual reference command/diagnostics.
- Resolved normalization and auxiliary-state schedule, with units and tests.
- BC/grid/transform API docs and normalization/eigenvalue derivation.
- A source/heat/material-budget report, not just a moving-pore animation.
- Three-level convergence results for displacement AND contour circularity.
- Full regression results with pre-existing failures attributed explicitly.
- Measured performance and a reproducible command using a new output path.
- Open-item list: AMR/FE-versus-FV differences, remaining cross-validation,
  rank/GPU/3D limits, and anything not tested. Never label an unrun gate passed.

**First concrete action for the colleague:** finish the source-normalization
and coupling-history audit in section 3.3 and freeze the fixture; then build
the serial DCT-II/DST-II eigenpair tests in step 2. Do not start by running a
larger or longer version of the existing periodic example.

## 9. Checks performed on this handoff itself

This session independently assembled the dimensionless 1D dense FV matrices
for both homogeneous Neumann and Dirichlet ends at N=1,2,3,7,8, and compared
their eigenvectors/eigenvalues to section 4.2. Maximum absolute eigenpair
residual was `1.78e-15`. The direct-sum forward-II/inverse-III conventions
also reproduced O(1) inputs within `1e-13` for those sizes. This checks the
proposed mathematical stencil/basis pairing and normalization, including the
single-cell boundary rows. It is NOT a test of an FFTW implementation, MPI
transpose, variable-coefficient solver, or new production capability: those
remain the implementation gates above.
