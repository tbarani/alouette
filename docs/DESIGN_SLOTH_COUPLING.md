# The SLOTH / alouette double-scale interface

Status: **design for approval**. No coupling code exists yet. This note is the contract for the
coupling; `docs/DESIGN_M4_HOMOGENIZATION.md`, `docs/DESIGN_M6_PIPELINE.md` and
`docs/DESIGN_AAGESEN_UO2.md` remain authoritative for the solvers themselves, and SLOTH's own
`tests/Studies/fissiongas/IMPLEMENTATION.md` and `test1/VERIFICATION.md` remain authoritative for
its side.

Base: alouette `main` at `619cb3d`; branch `sloth-coupling`. SLOTH checkout
`Collab4Sloth/SLOTH`, branch `fissiongas-uo2` at `ec1d973` (v2.1.0 plus the local fission-gas
work); the coupling branch is `alouette-multiscale`, to be created from it.

---

## 0. What is proposed, in one paragraph

A double-scale (FE²) interface in which alouette is called as the **micro solver at the material
points of a SLOTH macro mesh**: SLOTH supplies the macroscopic state at the quadrature points
(the applied gradient, the temperature, the time, and in the fission-gas lane the chemical
potential of the surrounding matrix and grain boundary), alouette evolves the periodic micro cell
and returns the homogenized response (the effective conductivity tensor, the mean flux, the gas
exchange, the swelling) to the macro assembly. Two lanes are designed:

- **Lane T (thermal FE²)**, the first deliverable: a SLOTH transient heat-conduction problem whose
  conductivity at every material point is the homogenized `lambda*(t)` of an evolving two-phase
  microstructure (a Cahn-Hilliard spinodal), computed by the M4 cell solver.
- **Lane F (intragranular fission gas)**, the second deliverable: SLOTH solves the intergranular
  part (the `test1` model: grain boundaries and intergranular bubbles), alouette solves the
  intragranular part (a periodic grain RVE with intragranular bubbles) at the material points that
  the macro order parameter identifies as grain interiors, and the two exchange gas through the
  matrix chemical potential.

The interface is **in-process**, through a small C ABI, with alouette answering every material
point; the micro cells are periodic (alouette's standing contract), serial per macro rank, and the
macro/micro split is staggered. A process-level (file or socket) coupling remains the fallback for
the licence and for a non-unified MPI stack.

---

## 1. The two lanes

### 1.1 Lane T: thermal FE² with an evolving conductivity

The macro problem is SLOTH's heat equation `rho cp dT/dt = div(lambda(x,t) grad T) + s`, assembled
from the `Fourier` RHS integrator and the `HeatTimeDerivative` LHS integrator (the same pair the
`tests/HeatTransfer` family uses). The conductivity is not a constant and not an analytical
function: it is the effective conductivity of a microstructure that evolves under the thermal
history.

The micro cell is a periodic two-phase Cahn-Hilliard spinodal (`free_energies/spinodal_ch.json`,
the M1 model), with phase conductivities `lambda_1`, `lambda_2`. At every material point:

1. the macro gradient `E = grad T` at the material point is the applied load of the M4 cell
   problem `div(lambda(x)(grad theta + E)) = 0`;
2. the M4 solver returns the `d x d` effective conductivity `lambda*` and the mean current;
3. the macro assembly uses `lambda*` (v1: its isotropic projection; see 4.3);
4. between macro steps the micro phase field is advanced by the macro clock, so `lambda*` evolves
   with the coarsening morphology and feeds back into the macro temperature.

This is the **online** counterpart of the M6 pipeline. M6 already computes `lambda*(t)` from a
phase-field microstructure post hoc (`PhaseFieldMap` + `scalar_property` + `ThermalCell`); the
coupling replaces the post-hoc table by a call at the macro material point. The M6 gates
(`m6.pipeline_endtoend`, `m6.scalar_maps`, `m6.composite_vs_threshold`) are the micro-side
precedent, not a substitute for the coupling gates.

The physical story is a two-phase ceramic or cermet with a conductivity contrast (for the demo,
`lambda_1 = 2`, `lambda_2 = 40 W/(m K)`, a 20x contrast). The spinodal is a deliberate choice for
the first lane: it is the microstructure whose homogenization is already gated end to end in this
repository (M6), it needs no new model, and its coarsening gives a measurable `lambda*(t)` at a
contrast where the morphology matters. The alternative, more fuel-relevant micro physics (porosity
from fission-gas bubbles, `lambda = lambda_0 (1-p)/(1+p/2)`) is the natural bridge to Lane F and is
deferred to stage T4 (section 4.6): it needs the bubble population to evolve, which is Lane F's
model, and it would couple the two lanes before either is gated.

### 1.2 Lane F: intragranular fission gas against the SLOTH intergranular solve

The macro problem is SLOTH's `test1` model: the coupled Allen-Cahn order parameters (two grains and
the bubble phase) and the two grand-potential transport equations for U vacancies and Xe
(`tests/Studies/fissiongas/test1/main.cpp`, the three-problem staggered coupling). It resolves the
grain boundaries and the intergranular bubbles.

The micro cell is alouette's `FissionGas` model on a periodic grain RVE, the same model and the
same numerical configuration as `examples/15_fission_gas`: a matrix grain with intragranular
bubbles (and, in v1, the two grain-boundary planes of the periodic cell, so the RVE is a grain
interior with its boundaries). The macro order parameters decide **where** micro cells exist: a
material point whose macro `h_m` (the matrix switching function) is above a threshold is a grain
interior and gets an alouette cell; grain-boundary and bubble-phase material points stay macro-only
(section 5.4). This is the "inside a grain limited by an order parameter" of the request.

The exchange is the matrix chemical potential. The macro matrix supplies `mu_g`, `mu_v` at the
material point; the micro cell holds a reservoir at that potential and evolves its intragranular
bubbles; the net gas absorbed (or released) and the swelling are returned to the macro transport
equations as a volumetric source. v1 is one-way (macro to micro, micro source back) with the
consistency checks of section 5.6; the two-way fixed point is stage F2.

The scale separation is explicit: the macro `test1` cell is 240-600 nm across, the micro RVE is a
grain interior (the example's 1200 x 1120 nm periodic cell, or a smaller grain RVE), the interface
width is 30 nm in both, and the micro cell is chosen to be statistically representative of the
intragranular bubble population.

---

## 2. Source verification (what is established before any code)

The house rule applies: every fact below was read in the source or measured, not assumed. The
consequences are marked.

### 2.1 SLOTH: language, licence, build, and the integration surface

- **Language and standard.** `SLOTH/CMakeLists.txt:8-9` sets `CMAKE_CXX_STANDARD 20`. The kernel is
  header-only templated C++ (`kernel/include/`, `.hpp` + `.tpp`), the applications are
  `tests/.../main.cpp` executables linked against `Sloth` (`tests/Studies/fissiongas/test1/CMakeLists.txt`).
- **Licence.** `SLOTH/LICENSE` is the GNU Lesser General Public License v3. The source headers
  carry the LGPLv3 block.
- **MFEM.** The build cache selects MFEM 4.9.0 and hypre 3.1.0 from the SLOTH spack tree; the
  build uses the system `/usr/bin/g++` (gcc 13.3) with the spack `gcc-runtime` 13.3 and the spack
  OpenMPI 5.0.10.
- **The coefficient callback does not see the element or the quadrature point.**
  `kernel/include/Coefficients/FunctionCoefficient.hpp:48-59` defines the callback as
  `(values, exp_values, aux_values, dimension)`; `Coefficient.hpp:62-74` wraps it. The diffusion
  integrator computes `gradU` at the quadrature point and multiplies it by the scalar coefficient
  (`kernel/include/Integrators/DiffusionNLFormIntegrator.tpp:156-167`), calling
  `compute_coefficient` with the value spans only (`:158`). **Consequence: an FE² coefficient
  cannot be expressed through today's `Coefficient`.** It needs the element, the quadrature point
  and the macro gradient, none of which reaches the callback.
- **The existing bridge goes the other way.** `kernel/include/Coefficients/MfemCoefficient.hpp:39-124`
  implements an `mfem::Coefficient` whose `Eval(T, ip)` evaluates a SLOTH coefficient; it gives
  the element and the integration point to the *wrapping* code, not to a SLOTH coefficient. It is
  the opposite of the direction the coupling needs.
- **The property mechanism is a candidate but not a free one.** `Property/PropertyBase.hpp:70-85`
  computes properties from input vectors to output vectors; `Property/InterDiffusionCoefficient.hpp`
  is the worked example, used through `PB_PROPERTY` (`Sloth/tests.hpp:129`) and coupled as a
  problem (`tests/Diffusion/2D/test4/main.cpp:183-205`). The property outputs are `mfem::Vector`
  data, and the FE spaces the kernel uses are H1 (the search found `H1_FECollection` only; no L2
  collection in `kernel/include` or the tests examined). **Consequence: the lambda* field is
  representable as a nodal H1 field, with smoothing at element boundaries; it is not an element-wise
  L2 field today.** This is why the plan's target is the small explicit hook (R2), not the
  property route (R1) alone.
- **The macro thermal machinery exists.** `Integrators/FourierNLFormIntegrator.hpp` and
  `HeatTimeNLFormIntegrator` are the RHS/LHS pair used by `tests/HeatTransfer/2D/test1/main.cpp`
  (constant `rho`, `cp`, `cond`; Dirichlet/Neumann boundaries; `TransientOPE` + `TransientPB` +
  `Coupling` + `TimeDiscretization`). The conductivity is a `Coefficient(Glossary::Conductivity, ...)`.
- **The intergranular reference exists.** `tests/Studies/fissiongas/test1/main.cpp` is the
  three-problem staggered coupling (`OrderParameters`, `MuVac`, `MuGas`), 2D, `mpirun -np 2` in its
  ctest; `IMPLEMENTATION.md` records how the Aagesen model maps onto SLOTH (the conservative
  rewrite as a heat equation with latent heat), `VERIFICATION.md` records what was measured and
  what was refuted. The 44 nm bubbles, the 30 nm interface, the 240-600 nm cells and the
  sensitivity to the cell length are documented there.
- **The measured environment.** SLOTH spack is `1.3.0.dev0`; installed OpenMPI 5.0.10, MFEM 4.9.0,
  hypre 3.1.0; compilers gcc 9.5, 11.5, 13.3. The PRRTE slot limit (4 slots per `mpirun`) is
  recorded in `sloth_trials/AGENTS.md`.

### 2.2 alouette: the micro surface

- **Runtime ownership.** `include/alouette/core/Runtime.h` and `src/core/Runtime.cxx` already
  implement the host-owns-MPI case: `Runtime::init` detects `MPI_Initialized`, initializes only
  what it owns, and `finalize` tears down only what it initialized. The Python binding's mpi4py
  path is the precedent. **Consequence: SLOTH can own MPI and Kokkos can be initialized once
  inside the SLOTH process; no MPI init/final conflict.**
- **The micro solvers.** `homogenization/thermal/ThermalCell.h` is the M4 steady cell solver:
  `div(lambda(x)(grad theta + E)) = 0`, WillotFD Green operator, harmonic face rule, Anderson
  acceleration, `lambda*(i,j)` per unit load, `mean_current`, `gradient`. **v1 accepts unit loads
  only** (`set_applied_gradient` throws otherwise); the caller sweeps the `d` loads and owns the
  tensor. **Consequence: the FE² micro solve for an arbitrary macro gradient is `d` unit-load
  solves and a matrix-vector application, exact by linearity; no M4 API change is required for
  v1.** The solver also takes the MPI communicator as an opaque `void*`.
- **The offline analogue.** M6 (`homogenization/composite`, `PhaseFieldMap`, `scalar_property`,
  `LaminateLaw`, `m6.*`) is the post-hoc phase-field -> property pipeline; `examples/14_effective_properties`
  is its workflow. The coupling is the online version of the same computation.
- **The fission-gas micro.** `models/FissionGas.h` / `src/models/FissionGas.cxx`, the two code
  generators, the seven `fission_gas.*` gates, and `examples/15_fission_gas` (the 1200 x 1120 nm
  periodic cell with two grain boundaries and ten 44 nm bubbles, the SI mix documented in its
  README).
- **The embedding precedent.** The M8 Python module is a leaf that links the core and never the
  reverse; the C++ embedding path (Runtime, Model registry, SpectralGrid, Solver, OutputSeries) is
  exercised by the binding and by every test.
- **MPI API surface.** The library uses MPI-3 collectives only (`MPI_Allreduce`, `MPI_Allgather`,
  `MPI_Bcast`, `MPI_Gatherv`, `MPI_Barrier`, `MPI_Comm_rank/size`, `MPI_Init/Finalize/Initialized/Finalized`,
  `MPI_Comm_split`); no MPI-1 deprecated calls. **Consequence: OpenMPI 5.0.10 is compatible at the
  API level; the coupling build is a rebuild against it, not a port.**
- **The measured stack.** OpenMPI 4.1.8 (the current alouette view), heFFTe 2.4.1 with FFTW 3.3.10,
  Kokkos 4.7, HDF5 1.14.6, pybind11 3.0.4, gcc 13.3.

### 2.3 MFEM prior art: the quadrature-point micro solve

The direct precedent is MFEM issue #4406, *Multiscale: An FE domain solve for every integration
point* (Karthik Chockalingam, July-August 2024), where a `MultiscaleIntegrator` modelled on
`DiffusionIntegrator` calls a micro problem at every macro integration point. The MFEM team's
guidance and the author's working state are the relevant part:

- the macro-to-micro transfer is done by locating the micro boundary points in the macro mesh with
  GSLIB (`FindPointsGSLIB`), evaluating the macro basis there, and assigning the values to the
  micro boundary DOFs (`GetBdrElementDofs`, `GetBoundaryTrueDofs`, `ProjectBdrCoefficient`);
- the author reports a working micro diffusion problem with the macro basis imposed as its
  boundary condition, and the next step was spawning the micro mesh at every macro integration
  point;
- the open cost is exactly the one this plan budgets for: one micro solve per quadrature point and
  per assembly call.

MFEM's primitives that the plan reuses: `GridFunction::GetGradient` for the macro gradient at the
quadrature point, `ElementTransformation` for the element and the physical point,
`QuadratureFunction`/`CoefficientVector` for the material-point state, `FindPointsGSLIB` for the
general macro-to-micro transfer (needed in Lane F's non-periodic extension, not in the periodic
v1). The MFEM/MGIS project is the precedent for storing material state at quadrature points.

**Difference from the issue's design, and why.** The issue's `MultiscaleIntegrator` calls the micro
solve *inside* the assembly. This plan does not: the assembly is called several times per time step
(Newton iterations, residual and Jacobian, multiple forms), while the staggered FE² freezes
`lambda*` during a step. The micro advance and the `lambda*` update run in a **pre-step manager**
once per macro step; the assembly only looks up the current material-point response. This is the
difference between a numerically correct and an affordable coupling, and it is the main design
decision of section 3.5.

### 2.4 The MPI stack: the measured unification

The two stacks currently disagree: alouette is built over OpenMPI 4.1.8, SLOTH over OpenMPI
5.0.10; two MPI implementations cannot coexist in one process. The plan switches **alouette** onto
SLOTH's OpenMPI 5.0.10, in a separate build tree, leaving both native stacks untouched. The
concretization was dry-run with the SLOTH spack (`1.3.0.dev0`, gcc 13.3):

| spec | concretized |
|---|---|
| `heffte@2.4.1 +fftw ~cuda ~mkl ^openmpi@5.0.10` | heffte + fftw@3.3.11 (spack default) + cmake 3.31.12 + openmpi 5.0.10, gcc 13.3 |
| `fftw@3.3.10 +mpi +openmp ^openmpi@5.0.10` | fftw 3.3.10 + gcc-runtime 13.3 |
| `kokkos@4 +openmp ~cuda ~rocm ^openmpi@5.0.10` | kokkos 4.7.04 +openmp, cxxstd 17, gcc 13.3 |
| `hdf5@1.14 +mpi ~cxx ~fortran ^openmpi@5.0.10` | hdf5 1.14.6 +mpi, gcc 13.3 |
| `nlohmann-json` | 3.12.0 |

The dry run is not an install; stage S0 measures the install and the suite. **The fallback if the
install or the suite fails is the out-of-process coupling** (section 3.10), which needs no shared
MPI at all.

### 2.5 Licensing

alouette is GPL-3.0-or-later (FFTW is GPLv2+ and is the default heFFTe CPU backend; the AGENTS
licensing section records that GPL is the only available family while FFTW is used). SLOTH is
LGPLv3. LGPLv3 section 4 permits conveying a Combined Work under terms of your choice that allow
modification of the Library and reverse engineering for debugging, which GPLv3 does. **A linked
SLOTH + alouette binary is therefore permitted, and the combined work is GPL-3.0-or-later.** The
SLOTH-side patch stays LGPLv3 in the SLOTH repository; the coupling glue in alouette is
GPL-3.0-or-later. If the SLOTH binary must remain distributable under LGPLv3 alone, the in-process
link is not available and the process-level coupling (3.10) is the design; this is a decision
request (section 11).

---

## 3. The interface

### 3.1 Dependency direction and module layout

```
SLOTH (LGPLv3)                         alouette (GPL-3.0-or-later)
  macro problem, mesh, assembly          core -> fft -> models | homogenization
  material-point manager                 coupling/ (new leaf: the micro API + the C ABI)
  MultiscaleCoefficient (R2)  --------->  alouette_micro_*  (extern "C")
  or the R1 driver loop                    ThermalCell / Solver / Model / OutputSeries
```

- alouette **never** includes MFEM or SLOTH headers and never learns about them. The coupling
  module is a generic "micro cell at a macro material point" API; it links the core the same way
  the Python module does (a leaf, never the reverse, no `heffte.h` outside the FFT layer).
- The SLOTH adapter (the manager, the coefficient, the test application) lives in the SLOTH
  repository, on the `alouette-multiscale` branch. The kernel change there is additive and is
  described in 3.6.
- The C ABI is the seam: SLOTH includes only `alouette_coupling.h` (POD structs, opaque handles,
  `extern "C"`), so a C++-ABI or compiler change on either side is a rebuild, not a redesign. A
  thin C++ wrapper in the SLOTH test hides the raw calls.

### 3.2 The C ABI (sketch, to be frozen in S0)

```c
typedef struct alouette_micro alouette_micro;   /* opaque */

typedef struct {
  int    kind;            /* AL_MICRO_THERMAL | AL_MICRO_PHASE_FIELD */
  int    dim;             /* 2 or 3; 2D is a 3D grid with nz = 1 */
  int    nx, ny, nz;      /* the micro grid */
  double lx, ly, lz;      /* the micro cell size (m) */
  const char* model;      /* the free-energy registry name, or NULL for a hand-written model */
  const double* parameters; int n_parameters;   /* model-specific, e.g. lambda_1, lambda_2 */
  int    phases;          /* the FissionGas lane: number of phases */
} alouette_micro_config;

typedef struct {
  double gradient[3];        /* the macroscopic gradient E (or grad T), dimensionless/consistent */
  double temperature;        /* K, for a temperature-dependent property; 0 if unused */
  double chemical_potential[2]; /* AL_MICRO_PHASE_FIELD: the matrix mu_g, mu_v */
  double time, dt;           /* s: the micro clock advance */
} alouette_macro_state;

alouette_micro* alouette_micro_create(const alouette_micro_config*, char* err, int err_len);
int  alouette_micro_set_microstructure(alouette_micro*, const double* field, const int* dims);
int  alouette_micro_set_macro_state(alouette_micro*, const alouette_macro_state*);
int  alouette_micro_advance(alouette_micro*, double dt);          /* the micro evolution */
int  alouette_micro_solve(alouette_micro*);                       /* the steady cell problem */
int  alouette_micro_effective(alouette_micro*, double* lambda_star);  /* d*d, row major */
int  alouette_micro_flux(alouette_micro*, double* flux);          /* d, the mean current */
int  alouette_micro_exchange(alouette_micro*, double* exchange);  /* Lane F: the species exchange */
int  alouette_micro_field(alouette_micro*, const char* name, double* data, int* dims);
int  alouette_micro_save(alouette_micro*, const char* path);
int  alouette_micro_load(alouette_micro*, const char* path);
void alouette_micro_destroy(alouette_micro*);
const char* alouette_micro_version(void);
```

Contract points:

- **Errors.** Every call returns 0 on success and a nonzero code on refusal; the message goes to
  the caller's `err` buffer. No exception crosses the ABI. A refusal must leave the handle usable
  or terminally destroyed, never half-updated (the checkpoint's transactional rule, reused).
- **Collective discipline.** A micro handle is created on `MPI_COMM_SELF` and its calls are
  rank-local: the macro rank owns its material points, and no micro call is a cross-rank
  collective. The macro driver calls the API on every rank that owns cells, with its own handle
  list. This is the same SPMD shape as the rest of alouette, with a serial communicator.
- **Lifecycle.** One handle per material point (or a reused handle per rank, re-initialized
  between material points; the `set_microstructure` path exists for that reuse, and the M4 face
  precompute is the part to make re-initializable). The plan requires the reuse path because the
  micro solve is the dominant cost.
- **Versioning.** `alouette_micro_version` and an ABI integer in the header; the SLOTH adapter
  refuses a mismatch at construction, not at the first solve.

### 3.3 The macro state and the micro state

The macro state is everything the micro cell needs from the macro mesh at a material point:

- the macroscopic gradient `E` (Lane T: `grad T`; Lane F: the macro potential gradients if the
  micro transport is driven by them, otherwise zero and the chemical potentials are the drivers);
- the temperature (for a temperature-dependent micro property; the v1 models are isothermal);
- the chemical potentials (Lane F);
- the clock and the macro step (`t`, `dt`), which is the micro clock advance.

The micro state is the cell's own fields (the phase field, the composition, the chemical
potentials), the solver state, and the material-point identity/parameters. The macro never reads
the micro fields except through the declared queries (`effective`, `flux`, `exchange`, `field` for
output). This is the "declared queries, no field peeking" contract of M6's `PhaseFieldMap`.

### 3.4 The material-point map and the phase-selective selection

- A **material point** is a macro element (v1), with the element's quadrature points used to
  sample the macro state. One micro cell per material point is the standard FE² clustering: one
  RVE per macro element, the element-average `E`, the response constant over the element. The
  alternative (one RVE per quadrature point) multiplies the cost by the quadrature order and is
  the option R2 exposes, not the default.
- The map is an explicit array: `element index -> micro cell id`, with the cell's parameters and
  state path. It is built once from the macro mesh (all elements, or a subset), and it is the
  object the checkpoint stores alongside the micro states.
- **Lane F phase selection.** The map is filtered by the macro order parameters: a material point
  is active only if the macro `h_m` at its centre is above `h_min` (a named constant; the value is
  chosen in S5 and recorded). The grain-boundary and bubble-phase material points are macro-only.
  This is what "the points inside a grain limited by an order parameter" means operationally, and
  it is the one place the macro phase state changes the micro topology.

### 3.5 Where the micro solve is called: the pre-step manager

The micro advance and the `lambda*` update happen **once per macro step**, in a material-point
manager owned by the coupling driver, before the macro assembly:

```
for each macro step n:
    manager.gather_macro_state(T^n, mu^n)         # element loop, qp sampling
    for each active material point:
        micro.set_macro_state(E, T, mu, t, dt)
        micro.advance(dt)                         # optional; Lane T micro clock
        micro.solve()                             # M4: d unit loads
        lambda_star[p] = micro.effective()
    macro.assemble(lambda_star)                   # the R2 coefficient / R1 field
    macro.solve_step()
```

The reasons, stated rather than implied:

1. **The assembly is not a step.** It is called per Newton iteration and per form; calling a micro
   solve there multiplies the cost by an unbounded factor and makes the result depend on the
   solver's iteration count.
2. **The staggered FE² is the declared scheme.** The macro sees `lambda*` at `t^n`; the micro
   advances to `t^{n+1}`; both are first order in `dt`. The fixed-point iteration over the
   macro/micro within a step is a declared extension (section 3.7), not a hidden behaviour.
3. **The micro cells are independent.** The manager's loop is embarrassingly parallel across the
   material points (and the macro ranks); no cross-cell communication, no global solve on the
   micro side.

The macro gradient sampling is a standard MFEM element loop: for each local element, for each
quadrature point of the chosen rule, `Tr.SetIntPoint(&ip)`, `T.GetGradient(Tr, grad)` (the
`GridFunction::GetGradient` path), then the micro call. The element-average or the per-qp value is
a switch; v1 uses the element average and gates the difference on a smooth macro field.

### 3.6 The SLOTH-side hook: R1 and R2

The coefficient callback cannot see the element or the quadrature point (2.1). Two routes:

- **R1, kernel-free.** The manager writes `lambda*(x)` into a nodal H1 field (a property problem's
  output, or an auxiliary field), and the conductivity coefficient reads it at the quadrature
  point through the existing aux mechanism (`MfemCoefficient::Eval` shows the `GetValue(T, ip)`
  path). No SLOTH kernel change. The cost is nodal smoothing of an element-wise quantity; the
  field is H1 unless SLOTH gains an L2 path.
- **R2, the small additive hook (target).** A new `MultiscaleCoefficient` type (a
  `SlothBaseCoefficient` subclass or a sibling) whose virtual `eval_at(Tr, ip, values, aux,
  grad_u)` is called by the diffusion integrator when the coefficient is of that type. The
  integrator change is a type branch around the existing `compute_coefficient` call and the flux
  multiply (`DiffusionNLFormIntegrator.tpp:156-167`), plus the Jacobian branch
  (`:230-247`). The coefficient returns the material point's `lambda*` (v1 scalar, the isotropic
  projection; v2 the full tensor and the flux vector). The micro solve is **not** inside
  `eval_at`: the manager has already computed `lambda*`, and `eval_at` is a lookup by element
  index. The Jacobian keeps `lambda*` frozen, so the assembly's tangent is the existing one (the
  staggered tangent is exact for a frozen coefficient).
- **Decision.** R2 is the target because it is exact, cheap at assembly time, and gives the
  quadrature-point semantics of the request. R1 is the first runnable fallback and the
  no-kernel-change option for a SLOTH fork policy that forbids kernel edits. Both share the same
  manager and the same C ABI; switching is a local change.

The v2 tensor path: the diffusion integrator's scalar `gradU *= diffu` becomes `flux = lambda* .
gradU` for a tensor coefficient. That is a second, still additive branch, and it is what makes an
anisotropic micro cell exact at the macro level. v1 measures the anisotropy and uses the isotropic
projection (section 4.3).

### 3.7 The time split and the consistency conditions

- The macro time step is SLOTH's; the micro clock is the same physical time. Between two macro
  steps the micro advances by the macro `dt`, either in one micro step (if the micro scheme is
  stable there) or in `n_sub` substeps of `dt/n_sub`. The substep count is a declared parameter,
  and the convergence gate is a `dt`-halving check on the macro response, not on the micro fields.
- The exchange is staggered: the macro uses the micro response at `t^n`, the micro uses the macro
  state at `t^n`. Both are first order in `dt`; the split error is measured, not assumed.
- The optional Picard loop (stage T3/F2): within a macro step, alternate the micro update and the
  macro solve until the `lambda*` (or the exchange) change is below a tolerance. The macro heat
  problem is linear, so the loop is cheap; it is off by default and gated by its own convergence
  test, because it changes the time-integration semantics and must not appear silently.
- The **conservation contract**: Lane T's heat balance (the macro energy change equals the boundary
  flux plus the source, to the solver tolerance) is a gate at every stage; Lane F's gas balance
  (production = macro inventory + micro inventory + exchange) is its Lane F counterpart. The
  reference for both is the scheme's own bookkeeping, not a continuum idealisation (the house's
  rule).

### 3.8 Units

- Lane T: SI (W/(m K), J/(m^3 K), K, s). The M4 cell is scale-free in `lambda` (linear), so the
  micro `lambda(x)` and the macro `lambda*` are the same units; the cell length only enters
  through the (dimensionless) contrast problem.
- Lane F: SI for the dimensional quantities (the `test1` and `examples/15_fission_gas` mix is
  documented in the example README: Kim's thermodynamics with the 2019 interface, transport and
  production). The nondimensional gates of the fission-gas model stay as they are; the coupling's
  Lane F gates state their scales in their own headers.
- The interface does not convert units. The adapter states the units in the config; a mismatch is
  a refusal at construction (the G0 factory rule: a wrong parameter set is a named refusal, not a
  silent default).

### 3.9 MPI, Kokkos, threading

- **One MPI runtime per process**: alouette is rebuilt against SLOTH's OpenMPI 5.0.10 (2.4), in a
  separate `build-sloth` tree. The native alouette tree (OpenMPI 4.1.8) is untouched and remains
  the development/test tree.
- **`Runtime::init` in the SLOTH process**: SLOTH initializes MPI; alouette's `Runtime` detects it
  and does not re-initialize or finalize it. Kokkos is initialized once by alouette on first use
  and finalized by the adapter at exit (or left to the process, with the ownership rules of
  `Runtime`). The exact init/teardown sequence is an S0 gate.
- **The micro communicator is `MPI_COMM_SELF`** (one handle per macro rank, serial micro solves).
  No heFFTe collective crosses ranks; the micro FFT is serial. This is the natural SPMD layout and
  the only one that needs no sub-communicator allocator. The multi-rank-per-micro option
  (sub-communicators) is a scaling extension, not v1.
- **Threads.** Kokkos' OpenMP backend and MFEM's assembly both want threads; the coupling runs
  with `OMP_NUM_THREADS=1` for the macro assembly initially (the existing ctest convention) and a
  thread-safety gate for the manager (the micro handles are not shared across threads; one handle
  per thread if the assembly is threaded).

### 3.10 Build and deployment

Two build trees, no change to the native ones:

1. **The coupling spack environment** (SLOTH spack, a new environment, not SLOTH's own): the specs
   of 2.4 (heFFTe, FFTW, Kokkos, HDF5, nlohmann-json) over `openmpi@5.0.10`, gcc 13.3. The
   environment's view is the `CMAKE_PREFIX_PATH` for the alouette coupling build.
2. **`build-sloth/`** in alouette: `cmake -S . -B build-sloth -DALOUETTE_BUILD_PYTHON=OFF
   -DCMAKE_BUILD_TYPE=Release` with that view; the full non-Python suite is the S0 gate. (The
   Python module is not part of the coupled executable; the native tree keeps it.)
3. **The SLOTH coupling branch** `alouette-multiscale`: the R2 hook (if approved), the manager,
   the test applications, and the SLOTH-side ctest entries. Its build tree is a second SLOTH build
   (or the existing one reconfigured against the coupling environment, decided in S0).

The process-level fallback, if the in-process link is refused (licence, MPI, or fork policy): the
same C ABI behind a file/pipe/socket protocol, with the manager running as a separate alouette
program. The offline variant (SLOTH dumps the macro states, alouette computes the responses,
SLOTH re-reads) is stage T1 and needs no protocol at all.

### 3.11 Licensing consequence (recorded, not implied)

The coupled binary is GPL-3.0-or-later because alouette is. The SLOTH sources remain LGPLv3 and
the SLOTH-side patch is contributed under LGPLv3. The plan does not relicense either project; it
records that a distributed coupled binary is GPL-3.0-or-later and asks whether that is acceptable
(section 11). Internal research use is unaffected.

---

## 4. Lane T: thermal FE²

### 4.1 The macro problem

A 2D transient heat-conduction problem on a rectangle (v1), Q1 elements, `rho`, `cp` constant, a
Dirichlet temperature on one side and a Neumann flux (or a second Dirichlet) on the other, and
optionally a volumetric source. The mesh is coarse by FE² standards (the material points are
macro elements), e.g. 20 x 20 elements. The first gate is the **1D layered analytic** case: a
macro strip with a layered micro structure whose exact effective conductivity is the harmonic
mean in the layer direction; the coupled solver must reproduce the analytic steady profile and
the exact transient response of the homogenized strip to the discretisation error.

The macro assembly is SLOTH's `Fourier` + `HeatTimeDerivative`; the only new ingredient is the
conductivity coefficient, R2 (or R1). The heat test `tests/HeatTransfer/2D/test1` is the template.

### 4.2 The micro cell

A periodic `L x L` cell, `N x N` voxels (64 or 128), initialized with a spinodal seed and evolved
with the `spinodal_ch` model. The conductivity map is the M6 `HInterpolation`
(`lambda = lambda_1 + h(phi)(lambda_2 - lambda_1)`) or the sharp `Threshold`; the choice is a
declared parameter, and the two are compared in the design note's gate (the M6 map ranking is the
precedent, not an assumption). The M4 solver returns `lambda*` (2 x 2) from the two unit loads;
the mean current is available for the flux check.

The cell size is the RVE: the spinodal wavelength is set by the CH parameters, and the gate is the
cell-size convergence (a cell of 2 x 2, 4 x 4 spinodal periods must give the same `lambda*` within
a stated tolerance). The periodic cell is alouette's standing contract; no boundary condition is
imported from the macro in v1 (the macro load is the gradient `E`).

### 4.3 The macro gradient and the isotropic projection

M4 v1 accepts unit loads only; the FE² load is an arbitrary `E`. By linearity, the two unit-load
solves give the full `lambda*`, and the mean flux for `E` is `lambda* . E`. The macro coefficient
in v1 is the **isotropic projection** `lambda_iso = trace(lambda*)/d`, because SLOTH's diffusion
integrator multiplies a scalar. The gate records the anisotropy
`max |lambda* - lambda_iso I| / lambda_iso` per cell and the macro response's sensitivity to it;
the anisotropic microstructures (a strongly aligned spinodal) are the v2 case with the tensor
branch (3.6). A statistically isotropic spinodal is the v1 demo, and the anisotropy is measured
rather than assumed.

### 4.4 The coupling loop and the demo

The demo: a 2D slab, 20 x 20 Q1 macro elements, 400 static material points, each with a 64 x 64
spinodal cell, `lambda_1 = 2`, `lambda_2 = 40`, a quench at `t = 0`, a macro Dirichlet/Neumann
pair, 20-100 macro steps. The micro cells are initialized once (one seed per material point,
deterministic from the element index) and evolved by the macro clock; the `lambda*` field is
updated every macro step in v1 (the update cadence is a later optimization). The cost target is
measured in S2: the M4 cost per cell, the number of cells, the wall time per macro step, and the
fraction of the step spent in the micro solver. The first budget is "the demo runs in minutes on
this 4-core box", stated as a measurement, not a promise.

### 4.5 The Lane T gates

| gate | claim | reference |
|---|---|---|
| `t.abi` | the C ABI round trip, the error protocol, the lifecycle, the version refusal | the contract in 3.2 |
| `t.thermal_cell` | the micro cell through the ABI matches the native M4 result | bit-identical (the same code path) |
| `t.layered_steady` | the coupled steady profile equals the 1D series solution | the analytic harmonic-mean `lambda*`, discretisation error stated |
| `t.layered_transient` | the coupled transient matches the homogenized 1D solution | the analytic/one-dimensional reference, `dt` convergence |
| `t.homogeneous` | a homogeneous micro cell reproduces SLOTH's standalone constant-conductivity test | the SLOTH test's own reference, solver tolerance |
| `t.rank_invariance` | np = 1, 2, 4 give the same macro fields and micro responses | bit-exact on the macro fields (fixed schedule); the micro serial |
| `t.monotone_micro` | the CH micro Helmholtz decreases per micro step | the stage-3 CH gate's rule |
| `t.rve` | the cell-size convergence of `lambda*` | 2x2 and 4x4 periods, stated tolerance |
| `t.cost` | the per-step cost model | measured, recorded in the results JSON |
| `t.checkpoint` | the macro + micro restart is bit-identical | HDF5, the checkpoint rule |

### 4.6 The deferred micro alternative

Bubble porosity: the micro cell is a UO2 matrix with intragranular fission-gas bubbles (the
`FissionGas` model), and the conductivity is the porosity law (`lambda = lambda_0 (1-p)/(1+p/2)`,
Maxwell-Eucken); `lambda*` follows the bubble population. This is physically the more relevant
fuel problem and the natural bridge to Lane F, but it needs the bubble population to evolve (the
Lane F model) and the production/transport parameters, so it is stage T4/F3, after both lanes'
v1. The plan records it now so the interface's `kind` and the parameter set are designed to admit
it (the `phases` field, the `exchange` query).

---

## 5. Lane F: intragranular fission gas

### 5.1 The macro intergranular model

SLOTH's `test1` (`tests/Studies/fissiongas/test1/main.cpp`): the order parameters (two grains, the
bubble phase) and the two grand-potential transport equations, staggered, 2D, `np = 2` in its
ctest. The macro provides, at a material point inside a grain, the matrix chemical potentials
`mu_g`, `mu_v`; at a grain-boundary point, the GB physics stays entirely macro.

### 5.2 The micro grain RVE

alouette's `FissionGas` model on a periodic grain cell: the matrix plus intragranular bubbles,
with the same numerical configuration as `examples/15_fission_gas` (the two GB planes of the
periodic cell are kept in v1, so the RVE is a grain interior with its boundaries; the
intragranular bubbles are the new population). The SI parameter mix of the example is the
starting point, with the caveat recorded there (Kim's thermodynamics; the 2019 interface,
transport and production) and the temperature mix documented.

### 5.3 The exchange

The macro matrix is a reservoir at `(mu_g, mu_v)`. The micro cell holds a pointwise exchange term
in the matrix phase, `s_ex = -k (mu_micro - mu_macro) h_m`, which drives the cell toward the macro
potential and measures the gas absorbed. The exchange is the volume integral of `s_ex`, returned by
`alouette_micro_exchange`; the macro transport equations receive `+ exchange` as a volumetric
source (the macro loses what the micro gains). The swelling (the micro's volume change) is
returned as a diagonal eigenstrain contribution (Lane F v2; v1 records it).

The v1 formulation is deliberately the **reservoir** rather than a Dirichlet boundary value: the
micro cell is periodic, the matrix phase is part of the RVE, and the macro potential is a
thermodynamic reservoir, not a boundary condition. It is the only formulation that keeps the
periodic contract. The stiffness `k` is a numerical parameter (large enough for the reservoir to
act, small enough for the micro step to be stable); the gate is the `k`-independence of the
steady exchange.

### 5.4 The phase-selective placement

The macro order parameters define the active set: a material point is a grain interior iff
`h_m(centre) >= h_min` (a named constant). The GB and bubble-phase points are macro-only. The
active set is stored in the material-point map, and it changes only when the macro microstructure
changes (a re-mapping policy is an S5 item; v1 fixes the active set at `t = 0` and records the
limitation).

### 5.5 The non-periodic question

The true grain-cut boundary condition (a grain RVE whose boundary carries the macro potential as a
Dirichlet condition) is **not** v1: alouette's solver is periodic, and the periodic cell is the
standing contract. The reservoir formulation (5.3) is the periodic surrogate. The non-periodic
extension is a separate design with its own note: the candidates are the Fourier extension /
active-mask method (a periodic embedding of a Dirichlet problem with a correction), a real-space
finite-difference micro solver, or the GSLIB-style macro-basis transfer of MFEM issue #4406. It is
recorded as an open item, not smuggled into v1.

### 5.6 The Lane F gates

| gate | claim | reference |
|---|---|---|
| `f.equilibrium` | a micro cell at the macro potential has zero net exchange | the equilibrium condition, a stated tolerance |
| `f.reservoir_k` | the steady exchange is independent of the reservoir stiffness `k` | a `k` sweep, the plateau |
| `f.conservation` | production = macro inventory + micro inventory + exchange | the coupled bookkeeping |
| `f.mu_continuity` | the micro matrix potential converges to the macro potential | the reservoir driving check |
| `f.test1` | the macro-only run (no active micro points) reproduces SLOTH's `test1` | the existing SLOTH ctest reference |
| `f.oneway` | the one-way coupled run is stable and conserves | the accumulation, the exchange sign |
| `f.swelling` | the micro volume change is returned and bounded | the recorded eigenstrain |

---

## 6. The stages

Each stage has an exit gate; no stage starts before the previous one's gate is green and recorded
in the results JSON.

### S0: the contract and the two build trees (no physics)

- write this note, create the alouette branch `sloth-coupling` and the SLOTH branch
  `alouette-multiscale`;
- install the coupling spack environment over OpenMPI 5.0.10, configure `build-sloth`, run the
  non-Python alouette suite; record the install time and the suite count;
- freeze the C ABI header and implement the handle lifecycle with a stub micro (thermal cell
  wired, model returned), the error protocol, and the version query;
- the SLOTH-side skeleton: the material-point manager, the R1 or R2 coefficient (the decision of
  section 11), a homogeneous-micro heat test reproducing SLOTH's standalone test;
- **exit**: the non-Python alouette suite green in `build-sloth`; the null-micro SLOTH test green
  and identical to the standalone; the ABI contract test green; the versions and the build recipe
  recorded.

### S1: offline thermal FE² (sequential)

- the SLOTH dumper (element, qp, x, grad T, T, t) at each macro step; the alouette batch that
  reads it, runs the micro cells, writes `lambda*(t)`; the SLOTH re-run with the table;
- **exit**: the offline and the constant-`lambda*` runs agree where they must; the 1D layered
  analytic steady and transient gates green; the data format documented.

### S2: in-process thermal FE², static microstructure

- the R2 hook (or the R1 field) and the manager; the 400 material points; the M4 micro; the
  isotropic projection; the MPI layout;
- **exit**: the in-process run reproduces S1; the homogeneous-micro run reproduces the standalone;
  the layered analytic gates green; the rank invariance and the cost measurements recorded.

### S3: evolving thermal microstructure

- the micro clock and the sub-cycling; `lambda*(t)` feedback; the update cadence; the RVE and
  `dt` convergence; the checkpoint/restart of the macro + micro state;
- **exit**: the micro energy monotone; the macro energy balance; the `dt`-halving convergence; the
  RVE convergence; the restart bit-identical.

### S4: the fission-gas lane, one-way

- the FissionGas micro cell; the reservoir exchange; the phase-selective active set; the macro
  source; the Lane F gates;
- **exit**: the equilibrium, reservoir-`k`, conservation, `mu`-continuity and `test1`-non-regression
  gates green.

### S5: hardening, performance, outputs, docs

- the cost model and the caching; the load balance; the output (macro fields + micro drill-down);
  the restart; the documentation and the results JSON;
- **exit**: the documented performance envelope on this 4-core box; the full coupled test suite
  green; the results JSON written.

---

## 7. Cross-cutting verification

- **The reference is the scheme's own bookkeeping** (the house rule). The layered analytic is the
  continuum reference for the macro; the M4 analytic laminate limits are the micro reference; the
  Lane F conservation is the coupled bookkeeping. No gate compares a per-step rate to a total.
- **Gold samples** for every physical claim, in alouette's `tests/reference/gold.h` style on the
  alouette side, and in SLOTH's `create_col_comparison` style on the SLOTH side.
- **Determinism**: the micro cells are seeded from the material-point index; the macro fields are
  bit-exact across np at fixed schedules (the M4 rank-invariance precedent); the micro solve is
  serial and deterministic.
- **Refusals**: a bad parameter set, a mismatched unit/version, a non-finite macro state, a
  material point without a cell, and a micro failure are named refusals, not silent fallbacks
  (the G0 factory rule).
- **2D before 3D**, per the house rule; the 3D extension is a later gate.

---

## 8. Cost model and performance

The dominant cost is the micro solve: `n_points x d` M4 solves per `lambda*` update (d = 2 in 2D),
plus the micro evolution (Lane T: the CH step; Lane F: the FissionGas step). The first demo's
budget is measured in S2 and recorded; the plan does not claim a production envelope. The levers,
in order: the material-point count (one RVE per element), the micro grid (64 vs 128), the update
cadence (every step vs every N), the M4 Anderson acceleration (already gated at 6.78x), the
reuse of the FFT plans across material points (`set_microstructure`), and the SPMD spread across
the macro ranks. The first budget target is "a 400-point, 64^2, 20-step demo in minutes on this
box", which the S2 measurement will confirm or refute.

---

## 9. Risks and fallbacks

| risk | mitigation / fallback |
|---|---|
| the coupling spack install or the alouette suite fails on OpenMPI 5.0.10 | the out-of-process coupling (3.10); the dry-run is already green |
| SLOTH's kernel hook is not acceptable upstream | R1 (kernel-free, nodal smoothing), same ABI and manager |
| the per-qp/per-element micro cost is too high | the element clustering, the update cadence, the plan reuse, the micro grid; the driver-level R1 |
| the tensor `lambda*` vs the scalar assembly | the isotropic projection with the anisotropy gated (v1); the tensor branch (v2) |
| the non-periodic grain boundary in Lane F | the reservoir formulation v1; the extension is a separate design |
| the restart consistency of two codes | the checkpoint contract in S3, HDF5, bit-identical gate |
| the licence (GPL-3 combined work) | recorded; the process-level fallback for a non-GPL distribution |
| the time-split error | the staggered scheme declared; the `dt`-halving gate; the Picard option |
| the SLOTH fork divergence | the kernel change is additive and behind the new coefficient type; the branch is rebased |

---

## 10. What this plan does not claim

- No GPU, no 3D-first, no production-scale performance; the 2D demo is the first deliverable.
- No non-periodic boundary condition in alouette; Lane F v1 is the periodic reservoir.
- No two-way Lane F in v1 (one-way, with the conservation gate); the fixed point is F2.
- No change to the native alouette or SLOTH build trees; the coupling lives in separate trees.
- No claim that the spinodal thermal demo is a fuel property; it is a gated numerical
  demonstration of the double scale, and the porosity variant is the physical follow-up.

---

## 11. Open questions for the reviewer (the decision requested)

1. **Lane T micro physics.** Spinodal CH first (recommended: it reuses the gated M6 pipeline and
   needs no new model) or bubble porosity first (more fuel-relevant, needs Lane F's model and the
   temperature-dependent parameters)?
2. **The SLOTH-side hook.** R2 (a small additive kernel hook; exact, recommended) or R1
   (kernel-free, nodal smoothing)? If the SLOTH fork policy forbids kernel edits, R1 is the
   design.
3. **The SLOTH branch base.** `alouette-multiscale` off `fissiongas-uo2` (it carries `test1`;
   recommended for Lane F) or off `master` (clean, Lane T only)?
4. **The licence.** Is a GPL-3.0-or-later combined binary acceptable for the SLOTH side, or must
   the coupling be process-level to keep the SLOTH binary LGPLv3?
5. **The first demo.** The 2D thermal slab + spinodal (recommended) or straight to the fission-gas
   lane?
6. **Lane F v1.** Is the periodic reservoir formulation acceptable, with the true non-periodic
   grain cut deferred to its own design?
7. **The target envelope.** How many macro material points and micro cells should the interface be
   designed for (demo vs a target problem size)? This sets the caching and the MPI layout.
8. **The macro geometry.** A rectangle for the analytic gates (recommended) or the
   `HeatTransfer/2D/test1` camembert geometry from the start?

---

## 12. Branch and deployment record

- alouette: branch `sloth-coupling` from `main` at `619cb3d`; this note; the coupling module
  (`src/coupling/`, `include/alouette/coupling/`) and the C ABI header are the first code, in S0.
- SLOTH: branch `alouette-multiscale` (to be created) off `fissiongas-uo2` at `ec1d973`; the
  R2 hook (if approved), the manager, the test applications; nothing is pushed until the user
  decides the fork/remote policy (the existing fork remote is `fork` -> `tbarani/SLOTH`).
- The coupling spack environment: a new environment over the SLOTH spack's OpenMPI 5.0.10; the
  exact `spack.yaml` and the installed hashes are recorded in S0, in this note.
- The alouette native tree and SLOTH's native build tree are untouched by the coupling build.
