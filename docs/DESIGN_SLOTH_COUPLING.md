# The SLOTH / alouette double-scale interface

> **RETIRED (2026-12-24).** The C ABI v2 this note specifies
> (`include/alouette/coupling/alouette_micro.h`), the `alouette_offline_batch`
> binary and the `t.abi` / `t.abi_v2` / `t.abi_guard_pairing` / `t.offline_batch`
> gates were retired in commit `4e2cff1` (branch `feat/composable-multiphysics`).
> SLOTH now links `alouette::core` directly in-process over `MPI_COMM_WORLD`
> (`-DSLOTH_USE_ALOUETTE=ON -DAlouette_DIR=<install>/lib/cmake/Alouette`) and
> drives the full-field cell API on `MechanicsCell` / `ThermalCell`
> (`setMacroStrain`, `setReferenceModuli`, `setMacroGradient`,
> `updateConductivity`, `flux`, `localLow`/`localHigh`); the current contract is
> the "Direct SLOTH coupling" bullet in `AGENTS.md`. Everything below is the
> **historical record** of the retired design, kept for provenance.

Status: **S0 EXECUTED AND CLOSED** (2026-10-23; the exit record with all the evidence is in
section 6). The 2026-10-21 two-round council review approved
the amended contract, and S0 then delivered it: the coupling spack environment installed over
SLOTH's OpenMPI 5.0.10 (two 5.0.10 installs exist in the store, SLOTH's own and the coupling
env's; 2.4 records the finding), `build-sloth` (the shared-library build, the non-Python suite green),
the default-preserving communicator plumb with the asymmetric checks, the **C ABI FROZEN at
`ALOUETTE_MICRO_ABI_VERSION 1`** (any surface change from here bumps the integer), and the
SLOTH-side skeleton on branch `alouette-multiscale` (the R2 provider, the manager as a first
Coupling member, the null-micro test byte-identical to the standalone through the real loop).
This note is the contract for the coupling; `docs/DESIGN_M4_HOMOGENIZATION.md`,
`docs/DESIGN_M6_PIPELINE.md` and `docs/DESIGN_AAGESEN_UO2.md` remain authoritative for the
solvers themselves, and SLOTH's own `tests/Studies/fissiongas/IMPLEMENTATION.md` and
`test1/VERIFICATION.md` remain authoritative for its side.

Amendment (2026-10-22): `docs/DESIGN_SLOTH_COUPLING_TEMPERATURE.md` extends Lane T with the
temperature-dependent cases, T-lambda (the phase conductivities follow a declared `lambda_i(T)`
law) and T-feedback (an Arrhenius effective clock `d_tau/dt = clock_scale * r(T_q)`). For those
cases it supersedes the temperature-independence of sections 1.1, 3.2-3.3, 3.5, 3.7 and 4, and
the corresponding stage/exit requirements of section 6; every other requirement of this note
remains in force. The temperature-independent T0 stays the mandatory regression baseline; S0-S2,
the ABI-freeze discipline, the communicator plumb and Lane F's blockers are unchanged. The
amendment was council-reviewed on 2026-10-25 (five seats, unanimous APPROVE WITH MUST-FIXES;
the record is the 2026-10-25 temperature-amendment council review) and its nine must-fixes
are folded into it; its implementation and its nine checks are UNEXECUTED, and no deviations
from this note are recorded with it.

Base: alouette `main` at `619cb3d`; branch `sloth-coupling`. SLOTH checkout
`Collab4Sloth/SLOTH`, branch `fissiongas-uo2` at `ec1d973` (v2.1.0 plus the local fission-gas
work); the coupling branch is `alouette-multiscale`, created from it.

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
4. between macro steps the micro phase field is advanced by the macro clock, so `lambda*`
   evolves with the coarsening morphology and feeds back into the macro temperature.

Stated honestly (the council's correction, both rounds): by linearity the cell problem's
`lambda*` does not depend on `E`. The macro gradient matters for the flux query
`<J> = lambda* . E`, not for the tensor. The v1 spinodal is isothermal
(`free_energies/spinodal_ch.json` has no temperature input), so Lane T's T0 case is an
**evolving-morphology demonstration**, the micro sees only the clock, and not a
microstructure driven by the macro thermal history; the temperature-dependent cases are the
2026-10-22 amendment (`docs/DESIGN_SLOTH_COUPLING_TEMPERATURE.md`: T-lambda makes the phase
conductivities follow a declared `lambda_i(T)` law, T-feedback rescales the effective clock by
an Arrhenius `r(T)`; T0 stays the mandatory regression baseline, and the amendment is NOT
council-reviewed). The micro clock is nondimensional, so the config carries a
named time-scale factor (section 3.2); without it, "advanced by the macro clock" is undefined.

This is the **online** counterpart of the M6 pipeline. M6 already computes `lambda*(t)` from a
phase-field microstructure post hoc (`PhaseFieldMap` + `scalarProperty` + `ThermalCell`); the
coupling replaces the post-hoc table by a call at the macro material point. The M6 checks
(`m6.pipeline_endtoend`, `m6.scalar_maps`, `m6.composite_vs_threshold`) are the micro-side
precedent, not a substitute for the coupling checks.

The physical story is a two-phase ceramic or cermet with a conductivity contrast (for the demo,
`lambda_1 = 2`, `lambda_2 = 40 W/(m K)`, a 20x contrast). The spinodal is a deliberate choice for
the first lane: it is the microstructure whose homogenization is already checked end to end in this
repository (M6), it needs no new model, and its coarsening gives a measurable `lambda*(t)` at a
contrast where the morphology matters. The alternative, more fuel-relevant micro physics (porosity
from fission-gas bubbles, `lambda = lambda_0 (1-p)/(1+p/2)`) is the natural bridge to Lane F and is
deferred to stage T4 (section 4.6): it needs the bubble population to evolve, which is Lane F's
model, and it would couple the two lanes before either is checked.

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

The scale separation was INVERTED in the first draft and is corrected here (the council's
finding, round 2 unanimous, with test1's own numbers): the macro `test1` domain is
**600 x 1120 nm at dx = 5 nm** (~27,000 Q1 elements; the ctest shape is 600 x 224 nm), while the
example's 1200 x 1120 nm cell is the periodic mirror of that same problem, two GB planes, ten
GB bubbles, larger than the macro domain, and is NOT a grain-interior RVE: it duplicates the
intergranular physics the macro resolves. Lane F v1 therefore requires a **re-scoped micro
cell** (section 5.2): a GB-free, sub-grain periodic RVE with an INTRAGRANULAR bubble population
(a new initial condition with its own checks; Aagesen's model provides no calibrated intragranular
population), and a macro domain genuinely larger than the RVE (a multi-grain cell), or, failing
that, a clearly-labelled mechanism-only prototype with no FE² claim. The example remains the
parameter and codegen source, never the geometry; the placement options (one RVE per grain, a
cluster map) and the AMR policy are recorded in section 5.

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
- **The property mechanism is a candidate, and it is the manager's home (round 2's finding).**
  `Property/PropertyBase.hpp:70-85` computes properties from input vectors to output vectors;
  `Property/InterDiffusionCoefficient.hpp` is the worked example, used through `PB_PROPERTY`
  (`Sloth/tests.hpp:129`) and coupled as a **coupling member**
  (`tests/Diffusion/2D/test4/main.cpp:183-205`). The property outputs are `mfem::Vector` data, and
  the primary-variable FE spaces are H1 (corrected by the council: `L2_FECollection` DOES exist
  in the kernel, at `kernel/src/AMR/SlothErrorEstimators.cpp:80,96`, but only for AMR flux
  estimators, never solution spaces, the load-bearing statement is "no L2 primary-variable
  space"). **Consequences: (i) the lambda* field is representable as a nodal H1 field, with
  smoothing at element boundaries; (ii) a property-shaped problem declared FIRST in a `Coupling`
  runs once per macro step before the transport/thermal problems, the pre-step manager's
  interposition point, with no kernel edit (section 3.5).** This is why the coefficient target
  is the small explicit hook (R2), with the property route carrying the manager.
- **The macro thermal machinery exists, and the hook chain is now traced end to end (round 2).**
  `Integrators/FourierNLFormIntegrator.hpp` derives from `DiffusionNLFormIntegrator` and overrides
  ONLY `get_coefficients()` (pulling `Glossary::Conductivity`), so both the thermal residual
  (`DiffusionNLFormIntegrator.tpp:156-167`) and its Jacobian (`:230-247`) flow through the base's
  two conductivity call sites, where `Tr` and `ip` are in scope and `gradU` is already computed:
  the R2 hook location is confirmed (all six round-2 seats). `HeatTimeNLFormIntegrator` is the
  LHS pair; `tests/HeatTransfer/2D/test1` uses `{"Fourier"}` + `"HeatTimeDerivative"` with the
  camembert GMSH mesh, so the rectangle demo geometry is new. Two constraints the first draft
  missed: **(a) `Coefficients` stores `std::vector<Coefficient>` BY VALUE**
  (`Coefficients.hpp:43-64`) and `compute_coefficient` copies again, so a
  `SlothBaseCoefficient` subclass is SLICED. The multiscale state must live in a
  `FunctionCoefficient` subclass behind the surviving `shared_ptr` (section 3.6). **(b) the base
  is shared with `Fick`** (Lane F's own mu transport), so the hook branch must leave every
  existing Fick/Fourier test bit-identical, checked. The Jacobian's coefficient-derivative term
  (`grad_diffu`) is zero for a frozen `lambda*`, so the staggered tangent is exactly the existing
  one, pin it in the branch. `test1`'s macro parameters (round 2, read from `TestParameters`):
  lx = 600 nm, ly = 224 nm per bubble x nb, dx = 5 nm, AMR attached to the order-parameter
  problem (error 1e-4, level 3), and the post-processing saves the switching functions under
  SWAPPED names (`SwitchingFunctionBubble` as `hG1`, `SwitchingFunctionGrain1` as `h_b`,
  `test1/main.cpp:339-344`), the Lane F adapter reads the field definitions, never the labels
  (section 5.4). The conductivity is a `Coefficient(Glossary::Conductivity, ...)`.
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
- **The micro solvers, and the communicator truth (the council's headline correction).**
  `homogenization/thermal/ThermalCell.h` is the M4 steady cell solver:
  `div(lambda(x)(grad theta + E)) = 0`, WillotFD Green operator, harmonic face rule, Anderson
  acceleration, `lambda*(i,j)` per unit load, `meanCurrent`, `gradient`. **v1 accepts unit loads
  only** (`setAppliedGradient` throws otherwise); the caller sweeps the `d` loads and owns the
  tensor, so the FE² micro solve for an arbitrary macro gradient is `d` unit-load solves and a
  matrix-vector application, exact by linearity, no M4 API change is required FOR THE LOAD.
  `ThermalCell` (and `PhaseFieldMap`) take the MPI communicator as an opaque `void*`; but
  **`StabilizedSemiImplicit` and `FissionGas::guarded_cells` DO NOT**: they hardwire
  `Runtime::mpiComm()`, which is unconditionally `MPI_COMM_WORLD`
  (`StabilizedSemiImplicit.cxx:90-91,527,598,614`; `FissionGas.cxx:66-70`;
  `Runtime.cxx:154-158`). The first draft's "micro handles on MPI_COMM_SELF, no cross-rank
  collective" claim was therefore **FALSE for the evolving micro** (Lane T's CH advance, all of
  Lane F): at macro np > 1 the micro FFTs would pencil-decompose over the whole world and the
  guards' reductions would mismatch across ranks, the F07 hang, invisible at np = 1 and
  passable on a symmetric demo. **The communicator plumb is a budgeted, default-preserving
  alouette task in S0** (section 6): an optional communicator on `StabilizedSemiImplicit`
  (inherited by ABM, which overrides only `applyUpdate`), plumbed to the backend, `lyapunov` and
  both checkpoint paths, plus a comm path for the FissionGas guards, defaulting to today's world
  behaviour so every pinned number stays byte-identical. The `Model` interface carries no
  communicator today, so the FissionGas path is a per-handle setter or a model plumb, decided in
  S0; the manager additionally coordinates micro failures across the macro communicator
  (section 3.2).
- **The offline analogue.** M6 (`homogenization/composite`, `PhaseFieldMap`, `scalarProperty`,
  `LaminateLaw`, `m6.*`) is the post-hoc phase-field -> property pipeline; `examples/14_effective_properties`
  is its workflow. The coupling is the online version of the same computation.
- **The fission-gas micro.** `models/FissionGas.h` / `src/models/FissionGas.cxx`, the two code
  generators, the seven `fission_gas.*` checks, and `examples/15_fission_gas` (the 1200 x 1120 nm
  periodic cell with two grain boundaries and ten 44 nm bubbles, the SI mix documented in its
  README).
- **The embedding precedent.** The M8 Python module is a leaf that links the core and never the
  reverse; the C++ embedding path (Runtime, Model registry, SpectralGrid, Solver, OutputSeries) is
  exercised by the binding and by every test.
- **MPI API surface.** The library uses MPI-3 collectives only (`MPI_Allreduce`,
  `MPI_Allgather`, `MPI_Bcast`, `MPI_Barrier`, `MPI_Gatherv`, `MPI_Send/Recv/Sendrecv`, the init
  and finalize probes); no MPI-1 deprecated calls (corrected by the council: the first draft
  listed `MPI_Comm_split`, which appears in comments only, and omitted the point-to-point
  calls). **Consequence: OpenMPI 5.0.10 is compatible at the API level; the coupling build is a
  rebuild against it, not a port.**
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
| `heffte@2.4.1 +fftw ~cuda ~mkl ^openmpi@5.0.10` | heffte + cmake 3.31.12 + openmpi 5.0.10, gcc 13.3 |
| `fftw@3.3.10 +mpi +openmp ^openmpi@5.0.10` | fftw **3.3.10 PINNED**: the native tree's anchors were recorded under 3.3.10, and the dry run defaulted to 3.3.11, which would shift roundoff and the pinned gold numbers silently |
| `kokkos@4 +openmp ~cuda ~rocm ^openmpi@5.0.10` | kokkos 4.7.04 +openmp (the dry run shows cxxstd 17, state the standard explicitly in the environment) |
| `hdf5@1.14 +mpi ~cxx ~fortran ^openmpi@5.0.10` | hdf5 1.14.6 +mpi, gcc 13.3 |
| `nlohmann-json` | 3.12.0 |
| `py-sympy@1.14.0` | **PINNED to the native tree's version** (the council's round-1 catch: the build-time codegen needs sympy even with `ALOUETTE_BUILD_PYTHON=OFF`, and a different sympy can shift the sha-pinned codegen baselines spuriously); the interpreter is the SLOTH spack's python (`ALOUETTE_CODEGEN_PYTHON`), or the configure-time smoke check fires on the wrong interpreter |

Two toolchain discrepancies the council found and S0 must reconcile: `SLOTH/spack.yaml:3` pins
`%gcc@14` while the existing build cache uses `/usr/bin/g++` (13.3), the environment is the
record, not the YAML, and the SLOTH workspace's `CLAUDE.md` still says C++17 where
`SLOTH/CMakeLists.txt:8` sets C++20 (the stale doc is to be fixed on the SLOTH side).

The dry run is not an install; stage S0 measures the install and the suite. **The fallback if the
install or the suite fails is the out-of-process coupling** (section 3.10), which needs no shared
MPI at all.

**The measured record (S0, 2026-10-22; the install is DONE and green, 0 errors, the log at
`.spack-coupling/install.log`).** Installed: heffte `evtvyt5` 2.4.1 (1m35s), fftw `yakdzjk`
**3.3.10** (13m45s, the pin held), kokkos `rtykl2g` 4.7.04 (40s), hdf5 `tacyivh` 1.14.6 (3m46s),
nlohmann-json 3.12.0, py-sympy 1.14.0 (the pin held, proven by BOTH sha-pinned codegen baseline
checks passing), cmake 3.31.12 (reused from the SLOTH store, 0s); the compiler is GNU 13.3.0
throughout (the reconciliation: SLOTH's `spack.yaml` `%gcc@14` is stale and unregistered; the
`spack.lock` pins the concrete compiler). Python 3.14.5 was REUSED (SLOTH's own install).

**The OpenMPI finding, corrected twice.** The concretizer REBUILT openmpi@5.0.10 as `5yylz57`
(8m38s) instead of reusing SLOTH's `yxirjn`: the concretized variants differ (`+internal-hwloc
+internal-pmix` against yxirjn's `~internal-*` external-system set), so the hash could not match.
First correction: the rebuild is accepted, not undone. Second correction (the check-1 review's F4,
verified against the verbatim specs): BOTH installs are `~romio`, the earlier "`+romio` required
because `~romio` means no MPI-IO" was a paraphrase error, and the spack `romio` variant
demonstrably does NOT remove the MPI-IO the parallel-HDF5 checkpoint needs: `test_checkpoint`
(np=1/4, byte-equal restarts) is GREEN over 5yyl's libmpi. The verbatim 5yyl spec:
`openmpi@5.0.10+atomics~cuda~debug+fortran~gpfs+internal-hwloc~internal-libevent+internal-pmix~ipv6~java~lustre~memchecker~openshmem~rocm~romio+rsh~static~two_level_namespace+vt+wrapper-rpath build_system=autotools fabrics:=none patches:=646eb1a,caecbd6 romio-filesystem:=none schedulers:=none`.
What stands: TWO OpenMPI 5.0.10 installs exist in the store, SLOTH's yxirjn (what SLOTH's own
build links, CMakeCache-verified) and the coupling env's 5yyl (what build-sloth links,
ldd-verified), and the coupled binary must bind ONE of them: the one-runtime link contract
(3.10, item 4). Whether yxirjn would also serve alouette is untested and now moot, re-pointing
the env at yxirjn would reopen settled, suite-proven evidence for no functional gain.

### 2.5 Licensing

alouette is GPL-3.0-or-later (FFTW is GPLv2+ and is the default heFFTe CPU backend; the AGENTS
licensing section records that GPL is the only available family while FFTW is used). SLOTH is
LGPLv3. LGPLv3 section 4 permits conveying a Combined Work under terms of your choice that allow
modification of the Library and reverse engineering for debugging, which GPLv3 does. **A linked
SLOTH + alouette binary is therefore permitted, and the combined work is GPL-3.0-or-later.**
The council's refinements (both rounds): the section 4 permission is **CONDITIONAL**, the
notices, the licence, the modification and reverse-engineering rights, and the source/relink or
suitable-shared-library means, so the alouette coupling build is a **SHARED library** and the
distribution obligations are recorded in both repositories; a C ABI does not change the linked
work's licence. **The decision (adopted 2026-10-21 with the council's answers): in-process for
the research prototype; any conveyed coupled binary is GPL-3.0-or-later with the section 4
obligations met; the process-level fallback (3.10) stays designed, the C ABI is already
protocol-shaped, and the SLOTH-side adapter stays optional in SLOTH's build so standalone
SLOTH remains distributable LGPLv3 alone.** One recorded dissent: the deepseek seat preferred
process-level by default; noted, not adopted. The SLOTH-side patch stays LGPLv3 in the SLOTH
repository; the coupling glue in alouette is GPL-3.0-or-later.

> **Addendum 2026-12-24 (supersedes the licence conclusion above, not the
> architecture decision).** The sole copyright holder approved relicensing
> alouette to **BSD-3-Clause**; every SPDX header, `LICENSE` and `NOTICE` now
> say so, and the GPL-3.0-or-later references throughout this document
> (including the §3.1 diagram) are historical. A linked SLOTH + alouette binary
> now combines LGPLv3 (SLOTH) with permissive BSD-3-Clause (alouette), which
> LGPLv3 explicitly permits; the section 4 conditions (notices, modification
> and reverse-engineering rights, source/relink or suitable-shared-library
> means) continue to apply to the SLOTH parts, so the SHARED-library coupling
> build and the recorded distribution obligations stay as decided. One caveat
> carries over: coupling environments that link an heFFTe built `+fftw` still
> carry FFTW's GPL-2.0-or-later obligations in the combined binary (see
> `NOTICE`); a no-FFTW coupling env (heFFTe `~fftw`) removes them.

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
  double coexistence[2];  /* the phase-field well pair (c1, c2) for the property map. REQUIRED:
                             the spinodal pair is (-1, +1) and a raw-field reading is the
                             M3-kernel bug class, so a missing pair is a LOUD REFUSAL, never a
                             silent default */
  double clock_scale;     /* micro time per macro second; the CH models are nondimensional, so
                             "advance by the macro clock" is undefined without it (REQUIRED > 0) */
  unsigned long long seed;/* the material-point identity: the microstate is seeded from it, so
                             the response is deterministic and np-independent (a GLOBAL identity,
                             never the rank-local iteration order) */
  int    n_sub;           /* micro substeps per advance() (the stability budget, declared) */
} alouette_micro_config;

typedef struct {
  double gradient[3];        /* the macroscopic gradient E (or grad T) */
  double temperature;        /* K, for a temperature-dependent property; 0 if unused */
  double chemical_potential[2]; /* AL_MICRO_PHASE_FIELD: the matrix mu_g, mu_v, MAPPED (3.8) */
  double time, dt;          /* the macro clock (s) and the macro step; the micro advance is
                               dt * clock_scale / n_sub per substep -- the dt is stated ONCE
                               (the first draft duplicated it across state and advance) */
} alouette_macro_state;

/* The lifecycle is EXPLICIT and ordered (3.9): the host initializes MPI (MFEM) FIRST, then
   alouetteMicroInit (Kokkos up; nothing the host owns is taken over), and every handle is
   destroyed and alouetteMicroFinalize called BEFORE the host's MPI_Finalize. MFEM is built
   WITHOUT exceptions: mfem::Mpi::Init ABORTS if MPI is already up, so the order is a gate. */
int  alouetteMicroInit(void);
int  alouetteMicroFinalize(void);

alouette_micro* alouetteMicroCreate(const alouette_micro_config*, void* mpi_comm,
                                      char* err, int err_len);
int  alouetteMicroSetMicrostructure(alouette_micro*, const double* field, int n_dims,
                                       const int* dims);  /* v1 semantics: REBUILD the cell (the
                                       face precompute and the FFT backend are construction-time;
                                       the in-place set_lambda-style update is the recorded
                                       optimization, implemented only if the measured rebuild
                                       cost forces it) */
int  alouetteMicroSetMacroState(alouette_micro*, const alouette_macro_state*);
int  alouetteMicroAdvance(alouette_micro*);               /* n_sub substeps of the micro clock */
int  alouetteMicroSolve(alouette_micro*);                  /* the steady cell problem */
int  alouetteMicroEffective(alouette_micro*, double* lambda_star);  /* d*d, row major */
int  alouetteMicroFlux(alouette_micro*, double* flux);     /* d, the mean current */
int  alouetteMicroExchange(alouette_micro*, double* exchange);  /* Lane F: the transfer OUT of
                                       the micro cell, per species [2]; the macro carries it with
                                       the OPPOSITE sign in its inventory equation,
                                       volume-weighted (5.3) */
int  alouetteMicroField(alouette_micro*, const char* name, double* data, int* dims);
int  alouetteMicroSave(alouette_micro*, const char* path);
int  alouetteMicroLoad(alouette_micro*, const char* path);
int  alouetteMicroLastError(alouette_micro*, char* err, int err_len);
void alouetteMicroDestroy(alouette_micro*);
const char* alouetteMicroVersion(void);
```

Contract points:

- **Errors.** Every call returns 0 on success and a nonzero code on refusal; the message goes to
  the caller's `err` buffer. No exception crosses the ABI. A refusal must leave the handle usable
  or terminally destroyed, never half-updated (the checkpoint's transactional rule, reused).
- **Collective discipline (corrected by the council).** A micro handle takes an explicit
  communicator (the adapter passes `MPI_COMM_SELF`), and "its calls are rank-local" holds ONLY
  after the S0 communicator plumb (section 2.2): today the phase-field solver and the FissionGas
  guards hardwire `MPI_COMM_WORLD`, and a micro handle on a macro np > 1 run would mismatch
  collectives across ranks, the F07 hang one level up. The plumb, its default-preserving check,
  and an asymmetric negative control (two ranks, deliberately different cell counts and call
  sequences, per-cell responses compared by persistent cell identity) are S0 exit criteria. Even
  after the plumb, a micro FAILURE is rank-local while the macro's next step is collective: the
  manager reduces the failure flags across the macro communicator and every rank aborts the macro
  step BEFORE the next macro collective (the coordinated-refusal check, `t.coordinated_refusal`).
- **Lifecycle.** One handle per material point. `set_microstructure` in v1 REBUILDS the cell: the M4 face precompute, halo and FFT backend are construction-time, and M6 already rebuilds per
  snapshot for exactly that reason (`DESIGN_M6_PIPELINE.md` R14c): at the demo schedule that is
  ~4e4 backend constructions, and the rebuild cost is a MEASURED S2 number, not a promise. The
  `set_lambda`-style in-place update (re-running the face precompute over a reused backend) is
  the recorded optimization, implemented only if the measurement forces it; "reuse of the FFT
  plans" is not an existing lever and is not claimed. The warm start (seeding the M4 iterate from
  the previous macro step's `gradient(axis)`) is the other cost lever, also measured in S2.
- **Versioning.** `alouetteMicroVersion` and an ABI integer in the header; the SLOTH adapter
  refuses a mismatch at construction, not at the first solve.
- **Thermal configuration (the 2026-10-22 amendment).** The temperature-dependent cases are
  selected at construction (T0 / T-lambda / T-feedback); the case selector, the law identifiers
  and named parameters, the kelvin/SI conventions, the validity interval, the map identifier and
  the coexistence pair, `clock_scale`, `A`, `T_ref` and the effective-substep cap are the
  handle's OWNED configuration (`DESIGN_SLOTH_COUPLING_TEMPERATURE.md` section 7), documented
  BEFORE the ABI freezes. The frozen-coefficient tangent is unchanged.

### 3.3 The macro state and the micro state

The macro state is everything the micro cell needs from the macro mesh at a material point:

- the macroscopic gradient `E` (Lane T: `grad T`; Lane F: the macro potential gradients if the
  micro transport is driven by them, otherwise zero and the chemical potentials are the drivers);
- the temperature (the amendment's T-lambda/T-feedback cases make this field load-bearing: the
  conductivity law `lambda_i(T)` and the Arrhenius clock factor `r(T)` are part of the handle's
  OWNED configuration, with a declared validity interval; an out-of-range `T` is a coordinated
  refusal, never a clamp. T0 ignores it, the T0 models are isothermal);
- the chemical potentials (Lane F);
- the clock and the macro step (`t`, `dt`), which the config's `clock_scale` maps onto the
  micro's nondimensional clock (`dt_micro = dt * clock_scale / n_sub`; a declared parameter, or
  "the same physical time" is undefined, the council's catch).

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
manager that runs as a **coupling member declared FIRST in the `Coupling`**, the verified
kernel-free interposition point (round 2's finding): a SLOTH application does not drive the
time loop (`TimeDiscretization::solve()` owns it, `Time.tpp:404-451`, with no per-step
callback), but `Coupling::execute` staggers its members in declaration order
(`Coupling.tpp:270-297`), and a property-shaped problem is a legitimate member that runs once
per step BEFORE the thermal/transport problems (the `PB_PROPERTY` precedent,
`tests/Diffusion/2D/test4/main.cpp:183-196`). The manager is that member. The alternatives are
recorded and not chosen: a lazy first-eval trigger inside the R2 coefficient (rejected: a hidden
side effect inside the assembly), a driver-owned loop re-implementing the dt ramp and the saves
(rejected: test1 needs them), an additive pre-step callback in `TimeDiscretization` (the
kernel-edit alternative if the coupling-member route ever fails).

The per-step ordering is the LAGGED scheme, and the pseudocode now says so (the first draft
advanced the micro and computed `lambda*` before the assembly, a different scheme than the
text declared; the council caught the contradiction):

```
at construction: the map, the handles, the initial microstates, lambda*(t^0) computed once
for each macro step n:                      # the manager runs FIRST in the Coupling
    for each active material point:
        state = gather(T^n, mu^n)            # element loop, qp sampling
        micro.set_macro_state(state)         # the macro state at t^n
        lambda_star[p] = micro.response()    # FROZEN for this macro step (solve or cached)
    macro.assemble_and_solve_step()          # uses lambda*(t^n)
    for each active material point:
        micro.advance()                      # n_sub substeps toward t^{n+1}, from the t^n state
```

The response used by step n is the one computed from the micro state at `t^n` (or cached from
it); the advance to `t^{n+1}` happens AFTER the macro step, so both halves are the declared
first-order lagged split. The reasons, stated rather than implied:

1. **The assembly is not a step.** It is called per Newton iteration and per form; calling a
   micro solve there multiplies the cost by an unbounded factor and makes the result depend on
   the solver's iteration count.
2. **The staggered FE² is the declared scheme.** The macro sees `lambda*(t^n)`; the micro
   advances to `t^{n+1}`; both are first order in `dt`. The fixed-point iteration over the
   macro/micro within a step is a declared extension (section 3.7), not a hidden behaviour.
3. **The micro cells are independent.** The manager's loop is embarrassingly parallel across
   the material points (and the macro ranks); no cross-cell communication, no global solve on
   the micro side.

The macro gradient sampling is a standard MFEM element loop: for each local element, for each
quadrature point of the chosen rule, `Tr.SetIntPoint(&ip)`, `T.GetGradient(Tr, grad)` (the
`GridFunction::GetGradient` path), then the micro call. The element-average or the per-qp value is
a switch; v1 uses the element average and checks the difference on a smooth macro field.

### 3.6 The SLOTH-side hook: R1 and R2

The coefficient callback cannot see the element or the quadrature point (2.1). Two routes:

- **R1: kernel-free.** The manager writes `lambda*(x)` into a nodal H1 field (a property problem's
  output, or an auxiliary field), and the conductivity coefficient reads it at the quadrature
  point through the existing aux mechanism (`MfemCoefficient::Eval` shows the `GetValue(T, ip)`
  path). No SLOTH kernel change. The cost is nodal smoothing of an element-wise quantity; the
  field is H1 unless SLOTH gains an L2 path.
- **R2: the context-aware provider (target; the council's redesign).** The first draft proposed
  a `SlothBaseCoefficient` subclass; that is NOT implementable: `Coefficients` stores
  `std::vector<Coefficient>` BY VALUE (`Coefficients.hpp:43-64`) and the copies slice a derived
  virtual. The multiscale state therefore lives in a **`FunctionCoefficient` subclass** held by
  the surviving `shared_ptr` inside the base, a small non-virtual predicate on the base exposes
  it, and the two call sites in `DiffusionNLFormIntegrator.tpp` (`:158` residual, `:230` Jacobian,
  where `Tr` and `ip` are in scope and `gradU` is already computed) branch to its
  `evalAt(Tr, ip, ...)`: a lookup by element index into the manager's frozen table. The
  Jacobian's `grad_diffu` term is ZERO for a frozen `lambda*`, pin it in the branch, or the
  Newton matrix carries a stale derivative of a quantity that is not a function of the macro
  unknown; with it pinned, the staggered tangent is exactly the existing one. The base is SHARED
  WITH `FICK` (Lane F's own mu transport), so the branch must leave every existing Fick/Fourier
  test bit-identical, checked. The coefficient returns the material point's `lambda*` (v1 scalar,
  the isotropic projection; the tensor/flux-vector branch is the explicitly-promoted option of
  4.1). The micro solve is **not** inside `evalAt`: the manager has already computed
  `lambda*`, and `evalAt` is a lookup.
- **Decision (adopted 2026-10-21).** R2 is the target. The round-2 council is unanimous (round
  1 was 5-1, the free seat preferring R1-first; it moved to R2 once the coupling-member manager
  made the kernel-free path orthogonal to the coefficient choice). R1, the nodal H1 field fed
  by the same manager, remains the no-kernel-edit fallback; the zai seat's variant (R1 as the
  first S0/S1 runnable, R2 landing in S2) is recorded. Both share the same manager and the same
  C ABI; switching is a local change.

The v2 tensor path: the diffusion integrator's scalar `gradU *= diffu` becomes `flux = lambda* .
gradU` for a tensor coefficient. That is a second, still additive branch, and it is what makes an
anisotropic micro cell exact at the macro level. v1 measures the anisotropy and uses the isotropic
projection (section 4.3).

### 3.7 The time split and the consistency conditions

- The macro time step is SLOTH's; the micro clock is the same physical time MAPPED through the
  config's `clock_scale` (the CH micro is nondimensional, the council's catch). Between two macro
  steps the micro advances by the macro `dt`, either in one micro step (if the micro scheme is
  stable there) or in `n_sub` substeps of `dt/n_sub`. The substep count is a declared parameter,
  and the convergence check is a `dt`-halving check on the macro response, not on the micro fields.
- The exchange is staggered: the macro uses the micro response at `t^n`, the micro uses the macro
  state at `t^n`. Both are first order in `dt`; the split error is measured, not assumed.
- The optional Picard loop (stage T3/F2): within a macro step, alternate the micro update and the
  macro solve until the `lambda*` (or the exchange) change is below a tolerance. The macro problem is linear in T at a frozen `lambda*`, so the loop is cheap while the
  coefficient is frozen; it is off by default and checked by its own convergence
  test, because it changes the time-integration semantics and must not appear silently.
- The **conservation contract**: Lane T's heat balance (the macro energy change equals the boundary
  flux plus the source, to the solver tolerance) is a check at every stage; Lane F's gas balance
  (production = macro inventory + micro inventory + exchange) is its Lane F counterpart. The
  reference for both is the scheme's own bookkeeping, not a continuum idealisation (the house's
  rule).

### 3.8 Units

- Lane T: SI (W/(m K), J/(m^3 K), K, s). The M4 cell is scale-free in `lambda` (linear), so the
  micro `lambda(x)` and the macro `lambda*` are the same units; the cell length only enters
  through the (dimensionless) contrast problem.
- Lane F: the two sides are NOT in one unit system (the council's round-2 catch): the macro
  `test1` is NONDIMENSIONAL (lengths in nm, times in 0.1 s, energy densities in 64e9 J/m3,
  `test1/main.cpp:24-27`) while the alouette example is SI, and the example README forbids a
  per-parameter conversion table (its nondimensionalization is not one coherent system; map the
  quantities instead: the interface width, the decay length, sqrt(kappa m), L kappa, D, the
  production). The **quantity mapping is an S4 design deliverable** with its own check
  (`f.quantity_mapping`, pinned both ways) before any exchange number is computed.
- The interface does not convert units; the ADAPTER carries the mapping. The adapter states
  the units in the config; a mismatch is a refusal at construction (the G0 factory rule: a wrong
  parameter set is a named refusal, not a silent default).

### 3.9 MPI, Kokkos, threading

- **One MPI runtime per process**: alouette is rebuilt against SLOTH's OpenMPI 5.0.10 (2.4), in a
  separate `build-sloth` tree. The native alouette tree (OpenMPI 4.1.8) is untouched and remains
  the development/test tree.
- **`Runtime::init` in the SLOTH process, and the ORDER (the council's round-2 catch).** The
  SLOTH spack's MFEM is built WITHOUT exceptions and WITHOUT OpenMP (`config/_config.hpp`), so
  `mfem::Mpi::Init`'s `MFEM_VERIFY(!IsInitialized())` ABORTS, it does not throw, if MPI is
  already up: the coupled main calls `mfem::Mpi::Init` FIRST, then `alouetteMicroInit`. Kokkos
  initialization is explicit and terminal (4.7 refuses re-init after an owned teardown), so the
  teardown order is: destroy every handle, `alouetteMicroFinalize`, then the host's
  `MPI_Finalize`, and no handle may outlive MFEM's `Mpi` singleton, which finalizes from a
  static destructor. `MFEM_USE_OPENMP = NO` and no Kokkos anywhere in SLOTH's link line RETIRE the dual-runtime risk for this build (record the `ldd` of the coupled binary in S0 anyway;
the AGENTS libgomp note stands). The coupled binary's ldd is item (ii) of the one-runtime link
contract's mandatory VERIFY list (section 3.10, item 4). MFEM's `default_thread_required` value is not in the installed
  headers, so S0 prints `MPI_Query_thread`'s provided level; alouette's collectives are all
  main-thread (verified at every call site by the council), so SINGLE and FUNNELED both work,
  and "no MPI call from a Kokkos worker thread" is an S0 check.
- **The micro communicator is `MPI_COMM_SELF`** (one handle per macro rank, serial micro
  solves), CONDITIONAL on the S0 communicator plumb (section 2.2): today the phase-field solver
  and the FissionGas guards hardwire `MPI_COMM_WORLD`, so the first draft's "no heFFTe
  collective crosses ranks" was false for the evolving micro, invisible at np = 1, passable on
  a symmetric demo, and a mismatched-collective hang otherwise. After the plumb the contract is
  true, and the asymmetric negative-control check proves it. The multi-rank-per-micro option
  (sub-communicators) is a scaling extension, not v1.
- **Threads.** Kokkos' OpenMP backend and MFEM's assembly both want threads; the coupling runs
  with `OMP_NUM_THREADS=1` for the macro assembly initially (the existing ctest convention) and a
  thread-safety check for the manager (the micro handles are not shared across threads; one handle
  per thread if the assembly is threaded).

### 3.10 Build and deployment

Two build trees, no change to the native ones:

1. **The coupling spack environment** (SLOTH spack, a new environment, not SLOTH's own): the specs
   of 2.4 (heFFTe, FFTW, Kokkos, HDF5, nlohmann-json) over `openmpi@5.0.10`, gcc 13.3. The
   environment's view is the `CMAKE_PREFIX_PATH` for the alouette coupling build.
2. **`build-sloth/`** in alouette: `cmake -S . -B build-sloth -DALOUETTE_BUILD_PYTHON=OFF
   -DCMAKE_BUILD_TYPE=Release` with that view (the codegen interpreter set to the SLOTH spack's
   python, `py-sympy` pinned per 2.4), building alouette as a **SHARED library** (the LGPLv3
   section 4(e) means for any conveyed combined work). The S0 check is the non-Python suite
   INCLUDING the MPI-labelled entries: heFFTe 2.4.1 over OpenMPI 5.0.10 (2025) is an experiment
   until those pass, and a failure there is likely a hang or wrong data, not a build error. (The
   Python module is not part of the coupled executable; the native tree keeps it.) **Measured
   (S0, 2026-10-22):** the recipe as run, `cmake -S . -B build-sloth -DCMAKE_BUILD_TYPE=Release
   -DALOUETTE_BUILD_PYTHON=OFF -DBUILD_SHARED_LIBS=ON
   -DALOUETTE_CODEGEN_PYTHON=<coupling-view>/bin/python3` with `CMAKE_PREFIX_PATH` = the view.
   Green: heffte 2.4.1 (the "SHARED FFTW" modules), hdf5 1.14.6, kokkos OPENMP;
   `libalouette_core.so` built (the LGPLv3 4(e) means); **0 build warnings** (the ~40
   configure-time libgomp rpath warnings are the AGENTS' documented benign case: the view's
   gcc-runtime 13.3.0 matches the compiler); the non-Python suite **138/138** (101 serial + 37
   MPI, including `m2.strong_scale`, the np=1/4 checkpoint byte-equality, both plumb checks and
   both codegen baselines), **the heFFTe-2.4.1-over-OpenMPI-5.0.10 experiment is CONFIRMED**,
   under the coupling view's own mpirun, up to np=8 oversubscribed. The count reconciles BY NAME:
   the 17 absent entries are exactly the python-dependent ones (the m8 family x11,
   `examples.python_smoke`, `fission_gas.python`, `voxel.python_binding`,
   `voxel.python_rank_invariance` x3); every m2/m3/m4/m5/m6/voxel/thermal/codegen/docs entry
   ran. What this does NOT establish: the coupled binary, the PRRTE cross under SLOTH's mpirun, and
   the MFEM-first init order, all phase-4 items (item 4 below). Re-measured at the S0-final
   HEAD after the ABI checks landed: **140/140** (102 serial + 38 MPI; section 6's exit record).
   A build-sloth test binary's `ldd`: every MPI soname (`libmpi.so.40`, `libopen-pal.so.80`,
   `libpmix.so.2`, `libhwloc.so.15`, `libevent_core/pthreads-2.1.so.7`) resolves from 5yyl's
   closure, the view's heffte/kokkos/fftw3/hdf5 beside it, `libprrte` launcher-only, none from
   yxirjn's prefix and none from `/usr/lib`, the suite's binaries bind 5yyl. Operational: run
   the two trees in isolated shells, one env each (the rule, section 6).
3. **The SLOTH coupling branch** `alouette-multiscale`: the R2 hook, the manager, the test
   applications, and the SLOTH-side ctest entries. Its build tree is a second SLOTH build
   (or the existing one reconfigured against the coupling environment, decided in S0).
   **Decided in S0: a SECOND build tree, `SLOTH/build-alouette/`, never a reconfigure of the
   native `SLOTH/build`.** The measured recipe (2026-10-23): the coupling view first on
   `CMAKE_PREFIX_PATH`; `MFEM_DIR`/`HYPRE_DIR`/`METIS_DIR`/`SuiteSparse_DIR` from the SLOTH
   spack store; `-DSLOTH_BUILD_ALOUETTE_TESTS=ON` plus the four explicit path flags
   (`ALOUETTE_COUPLING_INCLUDE_DIR`, `ALOUETTE_COUPLING_LIBRARY`, `ALOUETTE_MPI_LIBRARY_DIR`,
   `ALOUETTE_MPI_CLOSURE_LIBRARY_DIRS`), the family is an OPT-IN, default OFF, with empty
   path defaults (the auto-enable would have leaked the coupling view's MPI into the native
   tree, and machine-local absolute paths do not belong in an upstreamable branch); plain
   `make` (the workspace's LTO jobserver rule). The branch carries three additive commits on
   `fissiongas-uo2` at `ec1d973`: `084df22` the kernel provider, `75910ee` the manager + the
   coupled app, `dfa72af` the opt-in gating.
4. **The one-runtime link contract** (measured 2026-10-22; the store holds TWO OpenMPI 5.0.10
   installs, SLOTH's `yxirjn` and the coupling env's `5yyl`, and the coupled binary must bind
   exactly ONE, 5yyl's closure). The mechanism: glibc maps the executable's direct `DT_NEEDED`
   breadth-first and a soname already loaded is REUSED for every later `DT_NEEDED` of the same
   name, so an explicit executable-level libmpi link makes 5yyl win for the whole closure,
   including `libHYPRE.so`'s own `libmpi.so.40` (the exe's `DT_RUNPATH` is NOT transitive; it
   resolves only the exe's own `DT_NEEDED` entries). The static half (`libSloth.a`, `libmfem.a`)
   merges its MPI references into the exe; MFEM was built against yxirjn's headers but both are
   5.0.10 (ABI-compatible). The executable links
   `-Wl,--no-as-needed -lmpi -Wl,--as-needed` from the coupling view, rpath view-first, the
   `--no-as-needed` guard is mandatory: `--as-needed` would DROP `libmpi.so.40` from the exe's
   `DT_NEEDED` when no exe-level object references an MPI symbol, collapsing the guarantee to
   "first second-level resolver wins" (yxirjn, if `libHYPRE.so` precedes us). The VERIFY list,
   all mandatory at phase 4:
   (i) `readelf -d` on the coupled exe: `DT_NEEDED` contains `libmpi.so.40`;
   (ii) `ldd` in the RUN environment: every MPI soname (`libmpi.so.40`, `libopen-pal.so.80`,
        `libpmix.so.2`, `libhwloc.so.15`, `libprrte.so.3`, libevent as loaded) resolves from
        exactly one tree, 5yyl's closure, and NONE from yxirjn's prefix and NONE from `/usr/lib`
        (yxirjn's external-system hwloc/pmix make `/usr/lib` a live wrong answer; the sonames
        collide). The run env must not put SLOTH's view on `LD_LIBRARY_PATH` (it is searched
        BEFORE `DT_RUNPATH`);
   (iii) the coupled `t.checkpoint` check is the functional backstop: a wholesale wrong runtime
        leaves `MPI_File_*` undefined, failing loudly at load or at the first parallel-HDF5 call;
   (iv) the PRRTE cross: the coupled binary runs under SLOTH's mpirun (yxirjn's prted, per
        SLOTH's CMakeCache `MPIEXEC_EXECUTABLE`) with app procs loading 5yyl's libmpi, same
        5.0.10, PMIx wire-compatible in principle, UNVERIFIED in fact: check the null-micro test
        under SLOTH's `mpirun -np 2`, record which mpirun launched it, keep the coupling view's
        mpirun as the controlled comparison.

The process-level fallback, if the in-process link is refused (licence, MPI, or fork policy): the
same C ABI behind a file/pipe/socket protocol, with the manager running as a separate alouette
program. The offline variant (SLOTH dumps the macro states, alouette computes the responses, SLOTH re-reads) is stage T1 and needs no protocol at all.

**The S1 exchange format (version 1, measured 2026-10-23).** The macro dump
(`alouette-macro-dump 1`, written at 17 significant digits): the header, `dim`, `extent lx ly
1`, `n_steps`, `n_material_points`, `n_qp` -- then per step `step <s> time <t> dt <dt>`, then per
material point x per quadrature point the row `qp <element> <qp> <x> <y> <z> <gradT_x> <gradT_y>
<gradT_z> <T>`, in a fixed step-major row order (this section's (element, qp, x, grad T, T, t)
columns). The response table (`alouette-response-table 1`): the header, `dim`, `n_steps`,
`n_material_points`, then per step `step <s> time <t>`, then per point `point <e> <lambda*
row-major d x d> <mean flux d>`. The table's write is transactional (`<out>.tmp` then rename: a
refusal leaves no half table for the macro side to read as an answer). The reader is strict and
loud, naming the offending line: a 3D dump (S1 is 2D), an unknown format version, a
missing/duplicated/out-of-order row, a non-positive conductivity (the command-line check names
the offending values; the per-material-point naming lives in the ABI path the command line
makes unreachable), a non-finite value, an interface outside the extent or an element whose
quadrature points straddle it (the macro mesh must resolve the layer boundary), or a dump whose
quadrature geometry moves between steps (the S1 geometry is time-invariant) are all refused.
The format lives HERE, not in one side's source: the two sides are separate programs, so the file IS the interface, and an
interface documented only in one side's source is how the two drift apart. Any format change
bumps the version tokens.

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
macro elements), e.g. 20 x 20 elements. The first analytic check is the **1D layered case, REDEFINED (the council)**: a laminate is
maximally anisotropic, harmonic across the layers, arithmetic along them; at the demo's own
2/40 contrast that is 3.81 vs 21, while the v1 scalar projection `trace/d` is 12.4, matching
NEITHER, so the first draft's layered check could not pass under the projection it also
declared (a 3.3x error; four round-1 seats, all six in round 2). The adopted repair keeps the
scalar v1 and anchors it honestly: (i) the macro layered check layers HOMOGENEOUS cells (each
material point's cell is a uniform-lambda microstructure whose `lambda*` is exact), so the check
tests the macro assembly and the coupling plumbing against the exact series/parallel composite
response; (ii) the micro laminate tensor stays pinned where it is already exact
(`m4.laminate_2d`, 8.7e-12), re-checked through the coupling by `t.micro_laminate`; (iii) the
steady layered profile is lambda-blind (a source-free strip is linear regardless of `lambda`),
so the check anchors on the FLUX and a conductivity-sensitive transient, never on the steady
profile alone; (iv) if the anisotropic macro anchor is wanted, the tensor branch (3.6) is
promoted EXPLICITLY, with its own check, a named decision, not a drift.

The macro assembly is SLOTH's `Fourier` + `HeatTimeDerivative`; the only new ingredient is the
conductivity coefficient, R2 (or R1). The heat test `tests/HeatTransfer/2D/test1` is the template.

### 4.2 The micro cell

A periodic `L x L` cell, `N x N` voxels (64 or 128), initialized with a spinodal seed and evolved
with the `spinodal_ch` model. The conductivity map is the M6 `HInterpolation` **through the lever-rule fraction**: the
coexistence pair `(c1, c2) = (-1, +1)` of the spinodal wells, the fraction
`f_2 = (phi - c1)/(c2 - c1)`, and `lambda = (1 - h(f_2)) lambda_1 + h(f_2) lambda_2` with the
Moelans quintic, or the sharp `Threshold` on the same fraction (cut at `phi = 0`).
**Never `h(phi)` on the raw field**: the wells are at +/-1, the raw reading is the M3-kernel bug
class (the exact error M6's R1 records), and the first draft printed it. The council caught it;
the pair is REQUIRED in the ABI config and a missing pair is a loud refusal (3.2). The two maps
are compared in a check (the M6 map ranking is the precedent, not an assumption). The M4 solver
returns `lambda*` (2 x 2) from the two unit loads; the mean current is available for the flux
check; and the solve is WARM-STARTABLE from the previous macro step's iterate (`gradient(axis)`
is public for exactly that): the biggest single cost lever, measured in S2.

The cell size is the RVE: the spinodal wavelength is set by the CH parameters, and the check is the
cell-size convergence (a cell of 2 x 2, 4 x 4 spinodal periods must give the same `lambda*` within
a stated tolerance). The periodic cell is alouette's standing contract; no boundary condition is
imported from the macro in v1 (the macro load is the gradient `E`).

### 4.3 The macro gradient and the isotropic projection

M4 v1 accepts unit loads only; the FE² load is an arbitrary `E`. By linearity, the two unit-load
solves give the full `lambda*`, and the mean flux for `E` is `lambda* . E`. The macro coefficient in v1 is the **isotropic projection** `lambda_iso = trace(lambda*)/d`,
because SLOTH's diffusion integrator multiplies a scalar (`DiffusionNLFormIntegrator.tpp:166`).
The anisotropy `max |lambda* - lambda_iso I| / lambda_iso` is measured per cell against a
PRE-REGISTERED acceptance bound (the council: "measured and checked" is not a pass criterion; the
bound is stated before the run), and the macro response's sensitivity to it is part of `t.cost`.
The anisotropic microstructures (a strongly aligned spinodal, a laminate) are the tensor-branch
case (3.6), promoted explicitly per 4.1(iv) if wanted. A statistically isotropic spinodal is
the v1 demo, and its anisotropy is measured, not assumed.

**The S2 measurement (2026-10-24) put two limits on this definition, recorded in the S2 exit
record (section 6):** the acceptance rule above is DIAGONAL-only, so a rotated anisotropic tensor
reads isotropic (the off-diagonal is measured and reported per cell but does not feed the acceptance check; the
matrix-norm form or the tensor branch is the follow-up); and a 50/50 spinodal at 20x contrast and
64^2 does NOT meet a 10 percent bound per sample; the percolation-threshold anisotropy is
heavy-tailed, so the bound is a claim about morphologies away from the threshold, and the S2
demo's morphology is off-critical (the high-conductivity matrix with ~10 percent low inclusions).

### 4.4 The coupling loop and the demo

The demo: a 2D slab, 20 x 20 Q1 macro elements, 400 static material points, each with a 64 x 64
spinodal cell, `lambda_1 = 2`, `lambda_2 = 40`, a quench at `t = 0`, a macro Dirichlet/Neumann
pair, 20-100 macro steps. The micro cells are initialized once (one seed per material point,
deterministic from the element index) and evolved by the macro clock; the `lambda*` field is
updated every macro step in v1 (the update cadence is a later optimization). The cost target is
measured in S2: the M4 cost per cell, the number of cells, the wall time per macro step, and the
fraction of the step spent in the micro solver. The first budget is "the demo runs in minutes on
this 4-core box", stated as a measurement, not a promise.

**Measured at S2 (2026-10-24):** the demo runs in ~26 minutes on this box (the budget CONFIRMED in
the loose reading; the tight five-minute reading needs the update-cadence lever, which is the
single dominant one), at +2695 kB per handle (1.11 GB for 400 cells); the demo's morphology is
off-critical (see 4.3's note), and the cells are STATIC in S2. The micro evolution by the macro
clock is S3, so `lambda*(t)` here is the static morphology's constant response. The numbers and
their attribution: the S2 exit record (section 6).

### 4.5 The Lane T checks

| check | claim | reference |
|---|---|---|
| `t.abi` | the C ABI round trip, the error protocol, the lifecycle, the version refusal | the contract in 3.2 |
| `t.thermal_cell` | the micro cell through the ABI matches the native M4 result | bit-identical (the same code path) |
| `t.layered_macro` | the macro assembly + coupling reproduce the exact series/parallel response of a strip of HOMOGENEOUS layered cells | the analytic 1D composite solution; the steady profile alone is lambda-blind, so the anchor is the FLUX and a conductivity-sensitive transient |
| `t.micro_laminate` | the micro laminate's tensor stays pinned through the coupling | `m4.laminate_2d` (harmonic 8.7e-12); the anisotropic anchor stays on the micro side |
| `t.communicator_isolation` | two macro ranks with deliberately different cell counts and call sequences give per-cell-identical micro responses | the persistent cell identity, bit-exact; the asymmetric negative control |
| `t.coordinated_refusal` | a micro refusal on one rank aborts the macro step on ALL ranks, no hang | the F07 pattern one level up |
| `t.homogeneous` | a homogeneous micro cell reproduces SLOTH's standalone constant-conductivity test | the SLOTH test's own reference, solver tolerance |
| `t.rank_invariance` | np = 1, 2, 4 (the PRRTE 4-slot limit; np = 8 needs oversubscribe) give the same micro responses and macro fields | the MICRO responses bit-exact per persistent cell identity; the MACRO fields at a stated tolerance, a parallel FEM solve is not bit-exact across np, and the first draft's bit-exact macro claim was rejected by the council |
| `t.monotone_micro` | the CH micro Helmholtz decreases per micro step | the stage-3 CH check's rule |
| `t.rve` | the cell-size convergence of `lambda*` | 2x2 and 4x4 periods, stated tolerance |
| `t.cost` | the per-step cost AND memory model (the handle footprint, not only the wall time) | measured, recorded in the results JSON |
| `t.checkpoint` | the macro + micro restart is bit-identical | HDF5, the checkpoint rule |

### 4.6 The deferred micro alternative

Bubble porosity: the micro cell is a UO2 matrix with intragranular fission-gas bubbles (the
`FissionGas` model), and the conductivity is the porosity law (`lambda = lambda_0 (1-p)/(1+p/2)`,
Maxwell-Eucken); `lambda*` follows the bubble population. This is physically the more relevant
fuel problem and the natural bridge to Lane F, but it needs the bubble population to evolve (the
Lane F model) and the production/transport parameters, so it is stage T4/F3, after both lanes'
v1. The plan records it now so the interface's `kind` and the parameter set are designed to admit
it (the `phases` field, the `exchange` query).

### 4.7 The temperature-dependent cases (the 2026-10-22 amendment)

The temperature-dependent extension of this lane is designed and recorded in
`docs/DESIGN_SLOTH_COUPLING_TEMPERATURE.md`; for its cases it supersedes the
temperature-independence of sections 1.1, 3.2-3.3, 3.5, 3.7 and 4 above, and T0 remains the
mandatory regression baseline. Its two cases: **T-lambda**: the phase conductivities follow a
declared `lambda_i(T)` law evaluated by the adapter at the material-point temperature, frozen
and uniform over the RVE (never the unit-load fluctuation fed back into the law, that would
break the linear superposition the cell sweep rests on), through the same M6 lever-rule map; and
**T-feedback**, an Arrhenius effective clock `d_tau/dt = clock_scale * r(T_q)` multiplying the
WHOLE source-free CH right-hand side (`A = 0` recovers T0; `setDt` + `setSubsteps` + `step()`,
never a naked `advance()`; both clocks retained and validated separately; ABM refused until a
variable-step contract exists). The frozen-coefficient tangent is unchanged even though
`d_lambda/dT != 0`. A thermal-HISTORY claim additionally requires the amendment's physical
scale-separation check (the RVE temperature variation and its induced `lambda`/`r` variation
against pre-registered tolerances), or the run is labelled a mechanism-only prototype. The
amendment's nine proposed checks and its S3a/S3b staging are UNEXECUTED; they are not covered
by the 2026-10-21 council review. Their contract is the 2026-10-25
temperature-amendment council review, whose must-fixes are folded into
the amendment.

---

## 5. Lane F: intragranular fission gas

### 5.1 The macro intergranular model

SLOTH's `test1` (`tests/Studies/fissiongas/test1/main.cpp`): the order parameters (two grains, the
bubble phase) and the two grand-potential transport equations, staggered, 2D, `np = 2` in its
ctest. The macro provides, at a material point inside a grain, the matrix chemical potentials
`mu_g`, `mu_v`; at a grain-boundary point, the GB physics stays entirely macro.

### 5.2 The micro grain RVE

**Re-scoped by the council (round 2, unanimous).** The v1 micro cell is a **GB-free, sub-grain
periodic RVE**: the matrix plus an INTRAGRANULAR bubble population. A NEW initial condition
with its own checks, because Aagesen's model provides no calibrated intragranular population, so
the representativeness argument is part of the design, sized well below a macro grain and well
above the 30 nm interface. The `examples/15_fission_gas` cell is NOT the RVE (it is the periodic
mirror of the macro problem itself: two GB planes, GB bubbles, 1200 x 1120 nm, LARGER than the
macro domain); it remains the parameter and codegen source only. The macro side must then be a
MULTI-GRAIN domain genuinely larger than the RVE, or Lane F v1 is a MECHANISM-ONLY prototype,
labelled as such with no FE² claim. The recorded placement options: one RVE per grain (the qwen
seat), a cluster map with an explicit scale-separation ratio (the free seat), and mistral's
domain-decomposition alternative. The AMR policy and the `f.test1` non-regression check are part
of the re-scope (5.4); the SI parameter mix of the example remains the starting point, with the
caveat recorded there (Kim's thermodynamics; the 2019 interface, transport and production) and
the temperature mix documented.

### 5.3 The exchange

The macro matrix is a reservoir at `(mu_g, mu_v)`, MAPPED into the micro's unit system (3.8:
the macro is nondimensional, the micro is SI). The micro cell holds a pointwise exchange term in
the matrix phase, `s_ex = -k (mu_micro - mu_macro) h_m`, which drives the cell toward the macro
potential and measures the gas absorbed. **The sign convention is fixed (the council caught the
first draft adding the same signed source to both systems, which does not conserve)**:
`alouetteMicroExchange` reports the transfer **OUT of the micro cell, per species**; the micro
inventory equation carries `- exchange` and the macro carries `+ exchange`, volume-weighted by
the RVE-to-material-point volume ratio, so the macro loses what the micro gains, production is
counted EXACTLY ONCE (the micro's own production term is separated from the exchange in the
conservation bookkeeping, one equation over named terms), and the macro's source enters through
the same MassSource/explicit-density functional its own production uses (`FgDensityGas`,
telescoping conservation), or the conservation check measures noise. The reservoir term is NEW
MODEL CODE in `FissionGas` (a state-dependent density-path source, exactly where production
lives; today `explicit_rhs` carries production only), with the branch's own checks: the
assembled model's exchange against an independent closed form on a NON-UNIFORM state, and the
NaN-prefill of the buffers the kernel writes. The stiffness `k` carries a MEASURED stability
bound (a k-vs-dt check; the example README's mobility-ceiling lesson: predict nothing). The
swelling (the micro's volume change) is returned as a diagonal eigenstrain contribution
(Lane F v2; v1 records it).

The v1 formulation is deliberately the **reservoir** rather than a Dirichlet boundary value: the
micro cell is periodic, the matrix phase is part of the RVE, and the macro potential is a
thermodynamic reservoir, not a boundary condition. It is the only formulation that keeps the
periodic contract. The stiffness `k` is a numerical parameter (large enough for the reservoir to
act, small enough for the micro step to be stable); the check is the `k`-independence of the
steady exchange.

### 5.4 The phase-selective placement

The macro order parameters define the active set: a material point is a grain interior iff
`h_m(centre) >= h_min` (a named constant). The GB and bubble-phase points are macro-only. The
active set is stored in the material-point map, and it changes only when the macro
microstructure changes (a re-mapping policy is an S5 item; v1 fixes the active set at `t = 0`
and records the limitation). Two adapter landmines the council found in `test1`: its AMR
(attached to the order-parameter problem, error 1e-4, level 3) makes a fixed
`element -> cell` map STALE under refinement, v1 disables AMR on the coupled prototype or
defines the state transfer; and its post-processing saves the switching functions under SWAPPED
names (`SwitchingFunctionBubble` as `hG1`, `SwitchingFunctionGrain1` as `h_b`,
`test1/main.cpp:339-344`), the adapter reads `h_m` from the field definitions, never from the
output labels.

### 5.5 The non-periodic question

The true grain-cut boundary condition (a grain RVE whose boundary carries the macro potential as a
Dirichlet condition) is **not** v1: alouette's solver is periodic, and the periodic cell is the
standing contract. The reservoir formulation (5.3) is the periodic surrogate. The non-periodic
extension is a separate design with its own note: the candidates are the Fourier extension /
active-mask method (a periodic embedding of a Dirichlet problem with a correction), a real-space
finite-difference micro solver, or the GSLIB-style macro-basis transfer of MFEM issue #4406. It is
recorded as an open item, not smuggled into v1.

### 5.6 The Lane F checks

| check | claim | reference |
|---|---|---|
| `f.equilibrium` | a micro cell at the macro potential has zero net exchange | the equilibrium condition, a stated tolerance |
| `f.reservoir_k` | the steady exchange is independent of the reservoir stiffness `k` | a `k` sweep, the plateau |
| `f.quantity_mapping` | the macro-nondimensional / micro-SI conversion is pinned both ways | the mapped quantities (the width, the decay, sqrt(kappa m), L kappa, D, the production), BEFORE any exchange number is computed |
| `f.conservation` | production = macro inventory + micro inventory + exchange, production counted once | ONE equation over named terms; the micro production separated from the exchange; the MassSource functional |
| `f.mu_continuity` | the micro matrix potential converges to the macro potential | the reservoir driving check |
| `f.test1` | the macro-only run (no active micro points) reproduces SLOTH's `test1` | the existing SLOTH ctest reference |
| `f.oneway` | the one-way coupled run is stable and conserves | the accumulation, the exchange sign |
| `f.swelling` | the micro volume change is returned and bounded | the recorded eigenstrain |

---

## 6. The stages

Each stage has an exit check; no stage starts before the previous one's check is green and recorded
in the results JSON.

### S0: the contract and the two build trees (no physics)

- write this note, create the alouette branch `sloth-coupling` and the SLOTH branch
  `alouette-multiscale`;
- install the coupling spack environment over OpenMPI 5.0.10 (the pins of 2.4: `py-sympy`
  pinned, fftw 3.3.10 pinned, the compiler reconciled against the build cache, the codegen
  interpreter set), configure `build-sloth` (alouette as a shared library), run the non-Python
  alouette suite INCLUDING the MPI-labelled entries; record the install time, the suite count,
  the `ldd` of a test binary, and the `MPI_Query_thread` provided level;
- the alouette-side **communicator plumb** (2.2): the optional communicator on
  `StabilizedSemiImplicit`/ABM and the FissionGas guard path, defaulting to the world behaviour
  so the native suite stays byte-identical; its own check is the asymmetric negative control;
- freeze the C ABI header, NOT before the contract decisions above, and implement the
  handle lifecycle with a stub micro (thermal cell wired, model returned), the explicit
  init/finalize, the error protocol with the macro-level coordination, and the version query;
- the SLOTH-side skeleton: the material-point manager as a first Coupling member, the R2
  provider (or the R1 field), a homogeneous-micro heat test reproducing SLOTH's standalone test
  **through the real `Coupling`/`TimeDiscretization` loop**, with the Fick/Fourier legacy tests
  bit-identical;
- **exit**: the non-Python suite green in `build-sloth` (the MPI entries included); the
  communicator-isolation and coordinated-refusal checks green; the null-micro SLOTH test green
  and identical to the standalone through the real loop; the ABI contract test green; the
  MFEM-first init order verified (the abort path exercised once); the versions, the thread
  level, the `ldd`, and the build recipe recorded.

**S0 exit record (2026-10-23): CLOSED.** Every exit criterion is met, with the evidence:

- **The suites.** The native tree: 157/157 (111 serial + 46 MPI, including both t.abi checks) at
  the S0-final HEAD; the plumb's default-preservation is byte-identity-proven.
  `build-sloth`: 140/140 (102 + 38), the heFFTe-2.4.1-over-OpenMPI-5.0.10 experiment
  CONFIRMED, both codegen baseline checks green (the sympy-1.14.0 pin proven by its own checks).
  The MGIS tree, re-run on the branch after the fission-gas merge (the house obligation): 163/163
  (117 + 46), the expected 159 plus the four new checks (the plumb pair, the ABI pair).
- **The communicator checks**: `t.communicator_isolation` (the asymmetric np=2 negative control
  with analytic anchors, the SELF checkpoint round trip) and `t.coordinated_refusal` (the F07
  pattern one level up) green (commit 058bc08; the check-2 remediation bbaf86f).
- **The ABI**: frozen at `ALOUETTE_MICRO_ABI_VERSION 1` (62eb523 + the freeze-check remediation
  750c34d); `t.abi` and `t.abi_guard_pairing` green (the SELF-comm FissionGas np=2 pairing the
  phase-2 check mandated).
- **The null-micro identity**: the coupled app is byte-identical to the standalone through the
  real `Coupling`/`TimeDiscretization` loop (sha256, 23 files), byte-for-byte under a common
  zlib: the coupled binary resolves the coupling view's zlib-ng through its rpath by the link
  contract, the standalone resolves the system zlib; with `LD_PRELOAD` of the view's `libz` the
  bytes are identical, and the decompressed payloads are identical either way. The provider was
  visited on 3594/3594 elements (411030 calls), the value the exact constant.
- **The MFEM-first order**: verified; the abort path exercised once (`--wrong-order`: the
  inverted order aborts at `mfem::Mpi::Init`'s `MFEM_VERIFY(!IsInitialized())`, exit 1, captured).
- **The thread level**: requested = provided = `MPI_THREAD_SINGLE` (np=1 and np=2, both
  launchers), SINGLE is what MFEM 4.9 requests here, and alouette's collectives are all
  main-thread, so the design's SINGLE/FUNNELED statement holds.
- **The one-runtime link contract**: all four VERIFY items green, `readelf` `DT_NEEDED
  libmpi.so.40` (the `--no-as-needed` link), the ldd (every MPI soname from the 5yyl closure,
  none from yxirjn's prefix, none from `/usr/lib`, `libprrte` launcher-only), item (iii)
  delivered as the build-sloth checkpoint check over the 5yyl closure (the np=1/4 byte-equal
  restarts; the coupled-binary `t.checkpoint` form is S3 scope per the staging), and the PRRTE
  cross (yxirjn's and the coupling view's mpirun at np=1/2, all green, every launch by absolute
  path; the bare `/usr/bin/mpirun` 4.1.6 trap noted).
- **The Fick/Fourier identity, scoped**: the compared set is the complete intersection of BUILT
  binaries in the two trees, 14 `diff -r` comparisons, all empty; the call-site coverage is 5
  tests / 13 trees (Fourier x3: transient Newton, sweep, staggered coupling; Fick x2: steady,
  SDIRK33), plus `Diffusion2Dtest5` as a same-kernel regression (MassFlux); the remaining
  families' pre-change binaries do not exist in the native tree, and producing them would
  rebuild it, which the two-build-trees constraint forbids. The comparison covers the
  combination of the coupling hook with the other in-flight task's unstaged work in the shared
  SLOTH tree; if that work lands non-inert changes to these families, the comparison must be
  re-run.
- **The operational rule** (measured: the close-out-chain incident, confirmed by the clean-shell
re-run): ONE ENV PER SHELL, the native env and the
  coupling env must never be sourced into the same shell that then runs a suite. The native
  env's residue poisons the 5yyl launcher's PMIx wiring and every proc reports as rank 0 (the
  singleton-worlds signature: m3.io_pa's diagnostics doubled at np=2, tripled at np=3). The
  close-out suites ran in isolated shells, one env each.
- **The records**: the versions, hashes and install times (2.4), the build-sloth recipe
  (3.10 item 2), the build-alouette recipe (3.10 item 3, updated), the SLOTH branch state (12).
  The test form is a deliberate deviation from "the SLOTH-side ctest entries": a manual target
  whose link line is part of what the test establishes, with the PRRTE cross run by hand and the
  launcher recorded.

S0's transfer obligations to the later stages (recorded, not blocking): at S2 the manager's
`fold()` must be replaced by the element-to-dof scatter WITH a check that a heterogeneous table
publishes a non-constant field (or heterogeneous tables refused until then, the current probe
cannot detect a folded heterogeneous table); and the SLOTH-side ABI version comparison lands
with the S2 adapter wrapper (the S0 main prints but compares nothing, no construction site).

**Discharged at S2 (2026-10-24, the check-1 ruling):** the fold-channel refusal is the PERMANENT
form (the S0 identity path must stay exact anyway), the heterogeneous table publishes through the
R2 per-element channel, which is not a nodal field and needs no scatter, and the scatter stays
owed only for R1-with-heterogeneous-tables and the parallel dump's global element numbering. The
version comparison landed with the adapter wrapper (`AlouetteMicro.hpp`, compared at construction,
checked by `t.alouette_adapter`). See the S2 exit record (section 6).

### S1: offline thermal FE² (sequential)

- the SLOTH dumper (element, qp, x, grad T, T, t) at each macro step; the alouette batch that
  reads it, runs the micro cells, writes `lambda*(t)`; the SLOTH re-run with the table;
- **exit**: the offline and the constant-`lambda*` runs agree where they must; the redefined
  layered macro check (4.1) green; the data format documented.

**S1 exit record (2026-10-23): CLOSED.**

- The chain check `t.layered_macro` (the SLOTH family, one ctest driving the whole chain): for
  each of the three cases (series, parallel, transient) the dump run -> the batch (a separate
  process, over the frozen C ABI) -> the table re-run -> the constant-`lambda*` run -> the
  compare. GREEN: the offline table run lands ~1.3e-11 from the exact closed forms (the harmonic
  3.8095...: `lambda_eff` and the mean current at 1e-11; the probe temperatures at 7e-10:
  1.3e-10 series, 6.6e-10 parallel; `T_left`/`T_right` echoed exactly: the summary's boundary
  temperatures are the case's own inputs, so the script's 1e-12 check is that echo's round
  trip, not a field measurement, the FIELD boundary attainment is the app's own
  `kBoundaryTolerance` assertion at 1e-6), the table-vs-constant agreement to 1e-12 relative
  (measured 0: the three summary pairs are bit-identical), and the per-step driver gap 0
  against a single long `TimeDiscretization` run.
- The anchors are 4.1's own, with the independence rule honored: the chain script hard-codes
  the closed forms on purpose (a script re-deriving them from the app's helpers would only
  compare the app with itself) and reads the SUMMARY files, a different claim than the app's
  own assertions: the numbers the two sides EXCHANGE are the analytic ones. The steady probes
  are exact-discrete (the Q1 space contains the piecewise-linear profile; the steady profile is
  never the lone anchor), the FLUX is anchored, and the homogeneous TRANSIENT is the
  conductivity-sensitive member (one decay time; a table carrying the harmonic 3.81 reads 4.4 K
  off and the arithmetic 21 reads 7.5 K off, both far outside the 1 K anchor; the two probes
  share x and differ in y, pinning the y-independence).
- The batch (`src/offline/batch.cxx`, the `alouette_offline_batch` target): one steady M4 cell
  per material point through the frozen ABI; the material points are homogeneous layered cells
  (`lambda* = lambda I` exactly). The unit test `t.offline_batch` green (the reader/writer
  round trip + the refusals).
- The data format documented: 3.10's S1 format block (the two schemas, the transactional
  write, the loud refusals, the version-bump rule).
- The SLOTH side: commit `7f28e4c` (the test2 app: the rectangle, the layered layout, the
  dump/table/constant/compare modes); the alouette side: the batch + the test + the format
  block + this record.
- DEVIATION CLOSED (2026-10-24): the oracle check was DEFERRED. The account's subagent quota
  was exhausted mid-stage (the implementation lane died after committing the SLOTH side and
  writing the complete alouette side, which was verified and completed directly: the build
  green, the unit test green, the chain green), and it has now RUN, before any S2 work, as
  recorded: an independent read-only review of this exit record against every artifact (the
  chain registration and its ctest log, the 15 workdir evidence files, the script's literals
  recomputed from the closed forms, the transient anchor bit-exact, the batch's ABI-only
  call surface, the transactional write, the unit test's refusals, both commits). VERDICT:
  THE RECORD STANDS. Three LOW findings, closed in the same commit: (1) the moving-geometry
  refusal was documented and implemented but UNPINNED; the one documented refusal no check
  exercised, on the file interface S2 builds on; `t.offline_batch` now carries the case
  (green: one qp moved between steps is refused with a named message and no table, while the
  same coordinate in both steps is accepted, so the refusal fires on the change, not the
  value); (2) the 3.10 non-positive-conductivity wording named the per-material-point ABI
  path the command line makes unreachable instead of the command-line check that fires,
  reworded; (3) this record's probe-temperature figure was series-only (1.3e-10) where the
  parallel worst case is 6.6e-10, and `T_left`/`T_right` at 1e-12 was an input echo, not a
  field measurement, the GREEN paragraph now states the honest worst case and names the
  echo for what it is (the field boundary attainment is the app's own `kBoundaryTolerance`
  assertion at 1e-6).

### S2: in-process thermal FE², static microstructure

- the R2 provider (or the R1 field) and the coupling-member manager; the material points (the
  first end-to-end run at 4-16, the 400-point demo measured here); the M4 micro; the isotropic
  projection with its pre-registered anisotropy bound; the MPI layout;
- **exit**: the in-process run reproduces S1; the homogeneous-micro run reproduces the
  standalone; the redefined layered check green; the split rank-invariance check green; the cost
  AND memory measurements recorded.

**S2 exit record (2026-10-24): CLOSED.** Every exit item is delivered, checked, and was re-verified
live by the final phase check (the family re-run 6/6; the bitwise regressions re-proven against the
P2/P3 baselines artifact by artifact). The implementation was the SLOTH side alone, three
commits, LOCAL ONLY, never pushed (the standing user rule of 2026-10-24): `a7aab34` (the adapter
wrapper, the in-process manager, the layered reproduction of S1), `7469d1c` (the homogeneous check,
the parallel form, the rank-invariance check), `398d33f` (the projection, the pre-registered bound,
the cost check). The alouette side carries NO S2 code (the repo clean at `47e3af4`; the ABI v1
frozen throughout).

- **The five exit items, with their evidence.** (1) The in-process run reproduces S1:
  `t.layered_macro_inprocess`, the per-element lambda* BIT-IDENTICAL to the offline batch's
  tables (40 points x series/parallel/transient), the summaries matching the S1 anchors to all 17
  digits, the S1 offline chain check still green. (2) The homogeneous-micro run reproduces the
  standalone: `t.homogeneous`, four real cells whose lambda* is compared BITWISE with the
  constant, the Saves tree byte-identical to the standalone's (23 files, sha256 + `diff -r`), the
  S0 null-micro identity preserved. (3) The redefined layered check green: `t.layered_macro`
  throughout. (4) The split rank-invariance check green: `t.rank_invariance` at np 1/2/4, the micro
  responses bit-exact per the PERSISTENT cell identity, the macro summaries at 1e-11 (measured worst
  5.40e-13 at np=2, the bound 18.5x above); the zero-local-element path exercised by the phase check
  at np=41 (oversubscribed; the reassembled table bit-identical to np=1). (5) The cost AND memory
  measurements recorded: `t.cost` + the 400-point JSON artifact (the numbers below).
- **The S0 transfer obligations, discharged and annotated.** The manager's fold REFUSES a
  heterogeneous table PERMANENTLY (the S0 identity path must stay exact anyway); heterogeneous
  tables route through the R2 per-element channel, which needs NO scatter (an element-index lookup
  is not a nodal field); the element-to-dof scatter is owed only for R1-with-heterogeneous-tables
  and the parallel dump's global element numbering. The SLOTH-side ABI version comparison landed
  with the adapter wrapper (compared at construction, checked by `t.alouette_adapter`).
- **The deferred surface, stated rather than hidden.** `t.micro_laminate` and `t.thermal_cell` as
  named ctest entries do not exist: their anchors are pinned through the coupling by the cost
  check's teeth (the within-cell laminate: the harmonic 80/21 to 4.8e-14, the arithmetic 21 exact;
  the homogeneous lambda* = lambda*I bitwise), recorded as their discharge unless separately
  registered. `t.monotone_micro`, `t.rve` and the coupled-binary `t.checkpoint` are S3 (the S0
  record's staging). The SPMD spread across macro ranks is recorded, not measured (the demo is
  serial by design; the rank-invariance check is a plumbing check, not a scaling check). The
  temperature amendment's nine checks are design-only (S3a/S3b; council-reviewed 2026-10-25
  with the must-fixes folded, nothing executed). Lane F stays
  blocked on the re-scope. The tensor branch is a named decision, not taken. The WARM START is
  ABI-blocked: `alouetteMicroSolve` exposes no iterate seed in v1, so the warm re-solve reuses the
  FFT backend and the face precompute but not the iterate, and the measured saving is ~1 percent,
  not sec 8's hypothesised "biggest single win"; exposing it needs an ABI bump.
- **The uniform-lattice identity limit.** The persistent cell identity is GEOMETRY-derived (the
  element centre on the uniform lattice, round-tripped and checked); MFEM's global element number
  is partition order (measured: at np=2 rank 0's local element 0 reports global 0 while its centre
  is at serial element 10) and is NOT the identity. The code refuses a non-lattice mesh loudly;
  every planned stage uses a uniform Cartesian lattice. AMR would break the derivation, the
  contract already disables it on the prototype.
- **The percolation-threshold morphology finding, the pre-registration discipline working.** The
  acceptance bound `kAnisotropyAcceptance = 0.10` was written into the code BEFORE any P4
  anisotropy was measured (the council's rule: the bound is stated before the run), and it never
  moved. It REFUSED the design's own demo morphology: at the 50/50 critical composition a 2D
  two-phase cell at 20x contrast and 64^2 sits at the percolation threshold, where the effective
  tensor is controlled by rare spanning channels and the sample anisotropy is heavy-tailed;
  measured over 400 cells: band |k| in [8,16] gives median 3.58e-2, max 1.68e-1, 22 above the
  bound; band |k| in [4,8] gives max 2.99e-1, 115 above; a twelve-vector ring at |k| = 5 gives max
  3.12e-1 (the discrete directions act as a lattice); the first six-wave generator was refused at
  material point 9 (anisotropy 0.1031). The S2 demo therefore uses an OFF-CRITICAL morphology (the
  high-conductivity phase as the matrix, ~10 percent low inclusions, threshold at the 10 percent
  quantile), chosen on its measured character through the report-only anisotropy diagnostic:
  median 6.36e-3, max 3.25e-2, ZERO of 400 above the bound. Consequence, stated rather than hidden:
  the scalar v1 projection with the 0.10 bound is a claim about morphologies AWAY FROM the
  percolation threshold; sec 4.4's demo morphology as written cannot meet sec 4.3's bound; and S3's
  evolving microstructure PASSES THROUGH the critical composition during coarsening, so the
  bound's meaning for evolving cells is an S3 design question.
- **The sec 8 cost model, measured (the inversion).** The construction is FREE and the solve is
  everything: rebuild 0.1844 s/cell vs warm re-solve 0.1858 s/cell at 400 points (0.75-3.1 percent
  across runs, inside run-to-run noise), against sec 8's "~4e4 backend constructions" emphasis.
  The solve is 99.99 percent of the per-step schedule (1486.44 of 1486.57 s); the update CADENCE is
  the single lever (re-solving every fifth step gives ~5.5 min for the whole demo). The cold build
  is 75.51 s (0.1888 s/cell); the one-shot schedule 6.18 ms/step; the memory +2694.5 kB per handle
  (33.05 MB -> 1,110.8 MB for 400, peak RSS 1.269 GB, the DURING samples linear). The served
  lambda* spread is 29.14-32.84 (median 30.91), lambda_eff 30.92. The budget verdict: the measured
  demo (cold build + 20 per-step steps) is 1562 s ~ 26 minutes, "minutes on this 4-core box"
  CONFIRMED (<= 1800 s); the tight five-minute reading is NOT met, and the artifact records both.
  Run-to-run 0.7 percent (1551.7 / 1562.1 s). Per-run attribution (check-3 F1): the per-step mean is
  the final run's; the max step and the DURING deltas quoted in the phase record are the first
  run's.
- **The rotation-dependence of sec 4.3's anisotropy, recorded and not widened.** The acceptance rule
  evaluates the DIAGONAL form only, so a 45-degree-rotated anisotropic tensor reads isotropic
  (eigenvalues (6,12) at 45 degrees give xx = yy = 9). The off-diagonal ratio is MEASURED and
  reported per cell (max 2.49e-2 on the 400-point demo) but does not feed the check. A tilted or strongly
  anisotropic microstructure needs the matrix-norm form (max over all entries) or the tensor branch
  (3.6 / 4.1(iv)), S3 scope.
- **The macro-sensitivity scoping.** Sec 4.3's "the macro response's sensitivity to it is part of
  `t.cost`" is discharged as BOUNDED, not measured: the per-cell anisotropy distribution is
  recorded and bounded by the pre-registered bound, and the teeth quantify what the bound prevents
  (the laminate's 69 percent projection error, "matches neither direction"). A macro-level A/B of
  the projection (serving xx vs trace/2 through the macro) belongs to the tensor branch.
- **The operational constraints.** np <= 4 (the PRRTE slot ceiling; np=41 was a one-off
  oversubscribed exercise of the zero-element path); `t.rank_invariance` launches 9 mpiruns and must
  not run concurrently with another MPI job (no `ctest -j` for the family); every launch by absolute
  path under the one-runtime link contract; ONE ENV PER SHELL.
- **The ABI discipline.** v1 FROZEN throughout S2; any future iterate-seed exposure bumps
  `ALOUETTE_MICRO_ABI_VERSION`.

### S3: evolving thermal microstructure (extended by the 2026-10-22 amendment)

- the micro clock and the sub-cycling; `lambda*(t)` feedback; the update cadence; the RVE and
  `dt` convergence; the checkpoint/restart of the macro + micro state;
- **exit (T0, unchanged)**: the micro energy monotone; the macro energy balance; the
  `dt`-halving convergence; the RVE convergence; the restart bit-identical;
- **S3a / T-lambda** (after T0 is green): the temperature-law, common-scaling, laminate and
  macro-anchor checks (`t.temperature_law`, `t.temperature_scaling`, `t.temperature_laminate`,
  `t.temperature_macro_anchor`);
- **S3b / T-feedback** (after S3a): the effective-clock, feedback-attribution, convergence,
  restart and asymmetric-parallel checks (`t.mobility_clock`, `t.temperature_feedback`,
  `t.temperature_convergence`, `t.temperature_restart`, `t.temperature_parallel`);
- both amendment stages' checks are UNEXECUTED and specified in
  `docs/DESIGN_SLOTH_COUPLING_TEMPERATURE.md` section 8; their tolerances are derived in
  committed fixture-freeze artifacts before the runs, each naming its binding error term,
  never chosen after the run.


**S3 exit record (2026-10-24): CLOSED.** Every T0 exit item is delivered, checked, and was
re-verified live by the final phase check (the family re-run 11/11; the frozen artifacts untouched
and their regeneration byte-identical). The implementation is the SLOTH side plus one alouette-side
TEST: eight SLOTH commits on `alouette-multiscale`, LOCAL ONLY, never pushed (the standing user rule
of 2026-10-24), `38ab8cf` (the micro clock through the evolving manager, P2), `8c5adf7` (the
fixture pre-run and the freeze), `ef2ed55` (the archived direct-solver trajectory), `89add3d` (the
map identifier in the check artifact), `e0a7c20` (the P3-S family slim-down: one app harness, one
check scaffold), `b9c3f97` (the four T0 acceptance checks), `a487976` (the G3 remediations),
`7bb2cbd` (P4: the pre-registered k-scan, the frozen demo measurement, the k-scan analysis), and
one alouette tests-only commit `5f8bd64` (`t.monotone_schedule`) plus this record's own commit
(docs + AGENTS.md only; the alouette tree otherwise clean at `5f8bd64`), the ABI v1 frozen
throughout: no ABI change was needed, so none was made.

- **The five T0 exit items, with their evidence.** (1) *The micro energy monotone*:
  `t.monotone_schedule` (alouette), a direct `StabilizedSemiImplicit` + `spinodal_ch` on the
  coupled schedule (`setDt(clock_scale*dt)` / `setSubsteps(n_sub)` / `step()`), 20 macro steps on
  the frozen fixture's four archived seeds; the spectral Lyapunov is non-increasing at EVERY
  advance (20 GOLD lines `dF_advance_00..19`, all <= 0; F 15.2109514714 -> 11.1669572011, total
  drop 3.1748338104, no rise anywhere), a second full pass is byte-identical, and the archive's
  FNV is pinned (0x4170ce4ef95557a7). Per-substep monotonicity is NOT claimed: `step()` is atomic
  and the Lyapunov is not observable between substeps through the public driver. The chain to the
  manager is `t.monotone_micro`: the manager's every per-step `field("u0")` memcmp'd against the
  COMMITTED archive, 20 steps, 80 buffers, 327 680 values, 0 mismatches, the header checked
  against the fixture before a byte is compared, the file's FNV re-computed by the script.
  (2) *The macro energy balance*: `t.evolving`, `dU = sum dt Q(t^{n+1})` with Q from the FROZEN
  SERVED table and the FE gradient: residual 1.081e-1 relative on the smooth-transient run against
  the pre-registered 1.5e-1 (the Q1 boundary flux's O(h) at h = 1/4; see the quoting list), the
  frozen-IC run's 1.434e-1 recorded beside it; the conserved micro mean 5.662e-15 <= 1e-12 (the
  tolerance pinned by the script, not self-declared by the app). (3) *The dt-halving
  convergence*: `t.evolving`,
  three levels at the SAME final time (dt, dt/2, dt/4; steps x1, x2, x4), the micro substep held
  fixed (n_sub doubles as dt halves, so the ratio measures the macro scheme), the adjacent-level
  (Richardson) ratio 2.086 inside the pre-registered [1.7, 2.3] (p = 1.06); the finest-reference
  form 3.086 recorded beside it. (4) *The RVE convergence*: `t.rve`, the ensemble mean lambda*
  over the FROZEN 8-seed set at 16^2/32^2/64^2 over the frozen window at cadence 4: the
  |64 - 32| gap 0.40832 inside the window 2.58523 that the SCRIPT re-derives from the artifact's
  own sigmas (3 standard errors of the difference), every sample under 0.10 (worst 4.194e-2 /
  3.081e-2 / 1.464e-2). (5) *The restart bit-identical*: `t.checkpoint`, per-handle HDF5 plus a
  sidecar carrying the identity, the CONFIGURATION FINGERPRINT (cadence included) and the schedule
  position, the served table and the macro state's true-DOF file; bit-identical at a cadence
  boundary (8) and MID-CADENCE (6) at np = 1, at np = 4, and CROSSING a rank count (micro written
  at np = 4, macro at np = 1, resumed at np = 1); 15 fingerprint fields per comparison; three
  transactional refusals (a cadence mismatch, a foreign identity, a stale counter), each leaving
  the live state byte-identical.
- **The frozen fixture: the pre-registration boundary.** `tests/Alouette/2D/test4/fixture_freeze.json`
  (SLOTH) froze candidate E BEFORE any acceptance check existed: `spinodal_ch`, the THRESHOLD map
  over the coexistence pair {-1,+1} (a sharp-interface convention on the evolved tanh, named in
  every artifact and fingerprint), mean target 0.70 measured 0.700000369455115, threshold
  -1.3970928192138672, the seeded band [3, 5] cycles on the 12.0-long 64^2 cell, clock_scale
  0.0078125 (1/128, dyadic), n_sub 4, cadence 4, contrast 2/40, the FIXED 8-seed set {0..7} (the
  archived subset {0,1,2,3}), interface width 0.5. The selection rule was written before the
  sweep: eligibility = the 0.10 bound at EVERY cadence solve at EVERY retained size, a measured
  two-phase state (2..50 percent minority), a live ensemble, a relative drift >= 5 percent, and a
  factor-2 margin to the bound; among the eligible, the largest DRIFT-TO-LAG ratio (the window's
  signal per unit of the cadence's own staleness). Measured: the sweep (8 candidates x 3 sizes x 8
  seeds x 20 steps at cadence 1, 196.8 s) accepted all three sizes so NO fallback was needed; the
  frozen trajectory's worst anisotropy 4.232950e-2 (16^2), 3.080850e-2 (32^2), 1.463583e-2 (64^2),
  2.36x margin at the worst, every sample under the bound; the measured minority 7.736e-2 at
  step 0 and 3.418e-2 at the end; lambda* 33.85889781421887 -> 37.13853070178765 (9.686 percent
  drift) at the frozen size. The three windows are DERIVED in the artifact, not chosen: the
  staleness bound 1.6366405708448113 = (k-1)*dt*max|d lambda*/dt| with the measured slope
  0.54554685694827043 (4.834 percent of lambda*(0)); the RVE window
  2.5852297633677024 = 3*sqrt(sigma_64^2/S + sigma_32^2/S) with sigma 0.7827041966695616 /
  2.3082862979530585; the dt-ratio band [1.7, 2.3] (a 15 percent second-over-first-order
  allowance) with levels 1 / 0.5 / 0.25 and steps 20 / 40 / 80. The selection rule's statement is
  in the app (`run_freeze`'s doc block, `tests/Alouette/2D/test4/main.cpp`) and applied
  mechanically; the artifact carries the parameters, the trajectory, the windows and their
  derivations, and the archived subset.
- **The monotone chain: no unpinned link.** The archived direct-solver trajectory
  (`tests/Alouette/2D/test4/fixtures/monotone_trajectory.bin`, ALOUETTE-MONO-1, 2 622 064 bytes,
  FNV-1a 0x4170ce4ef95557a7, 20 steps x 4 points x 64^2 doubles plus the per-step clock/energy,
  provenance sidecar beside it) is produced by the alouette test, whose energy is measured
  non-increasing per advance; the manager reproduces it BYTE FOR BYTE through the frozen ABI
  (`t.monotone_micro`, and the freeze's own `--archive` verification, which the artifact records
  as `archive.archived = 1`, 20 steps, 327 680 values). The G1 must-fix 1 chain is therefore
  closed: manager == archived-trajectory-whose-energy-is-decreasing, not a second ABI drive.
- **The check list (the family, 11 ctest entries, LABELS "2D ALOUETTE").** The six S0-S2 checks
  unchanged (`t.alouette_adapter`, `t.homogeneous`, `t.layered_macro`,
  `t.layered_macro_inprocess`, `t.rank_invariance`, `t.cost`), plus `t.micro_clock` (P2), plus the
  four T0 checks (`t.monotone_micro`, `t.rve`, `t.checkpoint`, `t.evolving`), all green with every
  anchor self-asserted. The WHOLE suites re-ran to close G3 must-fix 5: native **159/159**,
  `build-sloth` **142/142** (815.1 s), `build-mgis` **165/165** (849.8 s), the house MGIS
  obligation's letter. The family's runtime on the final commit (`7bb2cbd`): 262.3 s of test time
  (t.cost 59.62, t.evolving 159.68, t.checkpoint 15.05, t.rve 7.72, t.monotone_micro 4.39,
  t.micro_clock 4.39). Two harness files carry the family's plumbing
  (`tests/Alouette/CouplingApp.hpp`, `tests/Alouette/gate_common.sh`); the checks read their
  FIXTURE parameters and WINDOWS from the freeze artifact at run time, while the balance's 1.5e-1
  and the conserved mean's 1e-12 are the checks' OWN pre-registered constants, PINNED by the
  scripts rather than read from it.
- **The P4 measurements.** The k-scan (the pre-registered design in
  `tests/Alouette/2D/test5/k_scan_preregistration.json`, committed BEFORE any run; the driver is
  test5's `--mode kscan`, the analysis `analyse_k_scan.py`, which re-derives every bound from the
  freeze artifact and never trusts a number the driver printed): the FROZEN DEMO SCALE (400
  points, 20 steps of dt 1, the frozen fixture), cadence k in {1, 2, 4}, referenced to k = 1, each
  run a separate process, serial. Measured (wall = the step loop; the process total is ~7 s more at
  every k, the build plus MPI init):

  | k | wall s | resolve s | advance s | macro s | probe error vs BOUND | served-table deviation | resolves |
  |---|---|---|---|---|---|---|---|
  | 1 | 1145.4 | 1119.8 | 25.5 | 0.1 | 0 (the reference) / 0 | 0 (the reference) | 20 |
  | 2 | 583.4 | 557.6 | 25.7 | 0.1 | 5.978663e-2 vs 5.455469e-1 (11.0 %) | 2.319970e-1 (6.401e-3 relative) | 10 |
  | 4 | 302.6 | 277.2 | 25.3 | 0.1 | 1.909514e-1 vs 1.636641e0 (11.7 %) | 6.209234e-1 (1.669e-2 relative) | 5 |

  BOTH halves of the artifact's named functional are inside their bounds at every k, so the k-scan
  has no finding. The per-operation costs are FLAT across k: the advance is 25.3-25.7 s for 8000
  point advances = 3.16-3.21 ms per point-advance (8000 in every run, so the advance's share FALLS
  from 8.4 percent at k = 4 to 2.2 percent at k = 1); a resolve is 0.1386-0.1400 s per
  point-resolve against the S2 anchor's 0.37 (2.7x conservative). The cadence lever is 3.79x
  (1145.4 / 302.6 s). The k = 4 member IS the frozen demo run: 302.6 s of steps + 6.8 s build, 309.5 s process
  wall (the artifact's run+build sum is 309.34 s); the RSS 20.1 MB -> 1 155.4 MB at the
  two-handle construction (+2838.2 kB per point for BOTH kinds, against the S2 one-kind
  +2694.5 kB) -> 1 404.8 MB peak (1.37 GB) with the DURING samples rising 1 289.6 -> 1 404.8 MB
  across the five resolves (the cold rebuild churn); the
  served lambda*(t) 33.44696227577705 -> 36.58917667310354 (mean over the 400 points) with
  [31.692798, 39.81893] at the final step; the probes 704.590592 / 718.052991 / 750.112787 and
  mean_current_x 3646.52379. The pre-registered budgets (740/1480/2960 s at the anchor) are beaten
  by 2.45x/2.54x/2.58x. The budget verdict: 302.6 s <= 1800 s, "minutes on this 4-core box"
  CONFIRMED, with the every-step 1145.4 s ALSO inside the reading (19.1 minutes). The path
  evidence: created 800 (two handles x 400), advanced 8000 (400 x 20), resolves 5/10/20, rebuilt
  2400/4400/8400, solved 2000/4000/8000, micro time 0.15625 in every run.
- **The ABI-bump decision: NO BUMP.** condition (a), the every-step resolve unaffordable at the
  frozen demo scale, is FALSE: k = 1 measures 1145.4 s of steps (1152.8 s the process wall; the artifact's
  run+build sum is 1152.65 s) against the 1800 s "in minutes" reading, 36.0 percent of margin
  under it on the process wall (36.4 percent on the steps), and 2.58x under its pre-registered
  2960 s expectation. Condition (b), the affordable cadence's staleness error exceeding its
  pre-registered bound, is FALSE: at k = 4 the probe error is 0.1909514 against 1.636641 (11.7
  percent of the bound) and the served-table deviation 0.6209234 (1.669 percent relative). The
  bump requires BOTH; neither holds. NO BUMP: the cadence lever suffices at the frozen scale
  (1145.4 -> 302.6 s, 3.79x), the warm-start iterate seed stays unexposed, and the FIRST
  candidate bump of pre-registration 2 is not taken. (S3a is a bump regardless: the reserved
  thermal configuration becomes fields.)
- **The quoting list (G3 must-fix 6), item by item.** (i) *The dt-halving check's first catch.*
  The pre-registered band [1.7, 2.3] REFUSED a real schedule bug: `HeatSlab::step()` integrated
  the header's default dt instead of the caller's, so the three "levels" were three different
  FINAL TIMES (20 / 40 / 80 s) and the measured ratio read 0.48 order with the three levels' mean
  temperatures agreeing only to 5 K. Fixed (`step(step, dt)` required, both test4 call sites pass
  `kMacroDt`), the ratio is 2.086 (p = 1.06) and the levels agree to 0.09 K. TWO DIFFERENT 0.48s
  must not be conflated: the pre-fix 0.48 was the broken schedule's nonsense ratio; the frozen-IC
  0.48 ORDER (measured post-fix, on the frozen fixture's macro IC) is the O(dt^0.5) limit of
  INCOMPATIBLE initial data (a uniform 700 K field against a hot boundary is discontinuous at
  t = 0), a property of the data, not of the scheme, which is why the check's dt-halving runs on
  a smooth boundary-compatible IC (700 + 100x + 20 sin(pi x)) and records the frozen-IC number as
  well. (ii) *The balance tolerance, exactly as derived.* It is NOT the solver's: the measured
  residual 1.081e-1 sits SEVEN orders above the Newton absolute floor (1e-8), so the linear solve
  is not the binding term; the binding term is the Q1 boundary flux's O(h) error at h = 1/4, and
  the pre-registered band is 1.5e-1 (a 40 percent margin over that discretisation). The teeth: a
  factor-2 wrong lambda gives ~0.5, a sign error 2.0, a missing boundary face ~0.5. The check
  asserts the smooth-transient balance; the frozen-IC residual 1.434e-1 is recorded, not asserted.
  A one-resolve-stale table in the flux (~0.5 percent of the flux) would pass the balance. That
  bug class is checked elsewhere: the cadence staleness (the probe error 0.1879 <= 1.6366 WITH the
  served-table deviation 0.4277172611830409, 1.186e-2 relative, recorded, both halves of the
  named functional), the served-table bit-identity against an independent map + solve, and
  `t.micro_clock`'s cache rule. (iii) *The
  dissolution physics.* The frozen fixture's microstructure DISSOLVES over the window (the
  measured minority 7.74e-2 -> 3.42e-2, lambda* 33.859 -> 37.139 toward the pure matrix): an
  off-critical CH quench from a diffuse initial state is metastable, the uniform state at mean
  0.6-0.8 is linearly stable (f''(0.8) = 0.92 > 0), and the transient is a dissolution, not a
  long-lived two-phase morphology. The record says so rather than implying otherwise; the S2
  record measured the same shape (6.8 -> 2.4 percent). (iv) *The two RVE gaps, different
  functionals, both inside.* The check's 0.40832 is the ensemble gap at the FROZEN cadence 4 (the
  checked value); the freeze's `windows.rve.measured_gap` 0.8395673717372389 (32.5 percent of the
  window) is the CADENCE-1 sweep's own measurement, recorded at freeze time. The exit record
  quotes the check's number for the claim and the sweep's for the pre-run. (v) *The selection
  rule's statement location*: the app's `run_freeze` doc block
  (`tests/Alouette/2D/test4/main.cpp`), applied mechanically by that function; the eligibility
  tests and the ratio are stated there, the FREEZE artifact carries the SELECTED candidate and its
  parameters, and the SWEEP artifact (`tests/Alouette/2D/test4/fixture_sweep.json`) carries all
  eight candidates' per-size records, accepted or refused, with their trajectories. (vi) *The
  suite-count deviation (+1).* The plan expected
  native 158 / build-sloth 141 / MGIS 164 after the P3 test; the measured baseline was one higher
  in each tree (the S1 lane's `t.offline_batch`, commit `aa5a8d0`, which the plan's S0-era
  baseline predates), so the trees measure 159 / 142 / 165, each exactly +1 from this stage's
  work, verified by configuring the parent commit. (vii) *The COPYONLY trap's second measured
  instance.* After editing the P3-S scripts, one family run used a build-tree copy one configure
  stale and `t.rank_invariance` failed on three checks that were the stale copy's artefact; every
  script/check run is now preceded by the re-configure and a `cmp` of the copy (the first instance
  was P2's check-script edit). (viii) *The P3-S no-slimming deviation.* The plan's P3-S passage
  mentions slimming the artifacts to their load-bearing fields; the lane's non-negotiables
  required the check-consumed schemas stable and the frozen artifacts byte-stable, so only the CODE
  was slimmed (the apps 409 lines lighter, the scripts 251, the harness 739 documented lines
  added: family 12 819 -> 12 934). (ix) *The macro state's cross-np restart as a recorded
  limitation.* The rank-crossing claim is MICRO-only: a checkpoint written at np = 4 resumes
  bit-identically at np = 1, but the macro state's own restart is same-rank-count only (a
  partitioned solve is not bit-identical to a serial one; the design's risk table records "one
  file per macro rank"). (x) *The 1e-13 SPMD spread, recorded not claimed.* At np = 4 the micro
  side is bit-identical to np = 1 (the per-identity hashes agree) and the macro's mean current
  differs at 1.3e-16 relative, one ULP, 3619.752809448671 against 3619.7528094486706, the
  parallel reduction order, with the three macro probes bit-identical across np; the evolving
  rank-invariance extension (np 1/2/4 with the micro bit-exact per persistent identity) is
  DEFERRED and recorded, not measured, as S2 recorded its SPMD spread.
- **The deferred and limitation surface, stated rather than hidden.** The evolving rank-invariance
  extension is DEFERRED (recorded above). The macro state's cross-np restart is same-rank-count
  (recorded). The T0 scope is temperature 0 with r(T) identically 1: the ABI REFUSES a non-zero
  macro temperature by name, and S3a (T-lambda) / S3b (T-feedback) remain design-only. Their
  checks are UNEXECUTED, the temperature amendment is NOT council-reviewed, and S3a is an ABI bump
  regardless (the reserved thermal configuration becomes fields). The tensor branch (the
  matrix-norm form / a tensor macro extension) is a named separate decision, not taken; the scalar
  v1 projection's claim is scoped to morphologies away from the percolation threshold, with the
  bound at 0.10 unmoved. The ALouette-side micro surface stays v1; the warm-start iterate seed
  remains ABI-blocked (it is the FIRST candidate bump, and P4's decision below is NO BUMP). Lane F
  stays blocked on its re-scope; Lane T's S3a/S3b are the continuation. (Written at the S3 close
  and true then; superseded 2026-10-25/26: the amendment was council-reviewed and folded, and S3a
  is executed and closed, see the S3a exit record below.)

**S3a exit record (2026-10-26): CLOSED.** S3a (T-lambda) delivered the temperature-dependent
phase conductivities under the amended contract (`DESIGN_SLOTH_COUPLING_TEMPERATURE.md`,
council-reviewed 2026-10-25, its nine must-fixes folded): P1 the ABI v1->v2 bump, P2 the genuinely
new fixture freeze and the scale-separation screen, P3 the manager's T-lambda mode and the four
temperature checks. The implementation splits: one alouette-side commit `c0d33f0` (the ABI v2,
tests included) and four SLOTH-side commits on `alouette-multiscale`, LOCAL ONLY, never pushed
(the standing rule of 2026-10-24), `3efdc88` (P2a: the test6 protocol app and the
`AlouetteMicro.hpp` law tail and wrappers), `1ad2f31` (P2b: the four committed artifacts),
`cbbddf8` (the G2 remediation) and `5aeb59b` (P3: the manager's T-lambda mode and the four
checks, 10 files, +3842/-120). The ABI v2 is frozen from P1 on (`ALOUETTE_MICRO_ABI_VERSION 2`,
the live stamp, never a literal); no further bump was taken or needed. Every check named below
is EXECUTED, and every headline number was independently reproduced by the phase-check oracles
from their own runs (G1 and G2: attempt 1, one MATERIAL each, remediated before the next phase
opened; G3: attempt 1, NO MATERIAL, three NOTEs, all discharged in this record); no proposed
check was converted into a claimed pass.

- **P1: the ABI v1->v2 bump (`c0d33f0`; SLOTH `cb9387c` + the stamp remediation `f3d33a1`).**
  The case matrix of the amendment sec 2.1: both the integer and the version string moved to
  `alouette-micro/2`; `parameters[]`/`n_parameters` are NOT reinterpreted and `exchange` stays
  refused; the NEW property-field query (the array shape, ownership and lifetime, the collective
  behaviour, and M6's band/fallback counts transferred); the per-point tau readback; the
  stabilized-scheme-only policy (ABM refused); the zero-selector refusal (a zero-initialized v2
  configuration REFUSED; the T0 callers edited to select T0 explicitly). The T0 path stayed
  byte-identical: the archive FNV `0x4170ce4ef95557a7` intact and the closed 11/11 T0 family
  re-run green under v2. The G1 MATERIAL (the freeze writer stamping a version LITERAL instead of
  the live macro, "version literals are mirrors") was remediated in `f3d33a1`; the stale-binary
  trap (`AlouetteAdapterProbe` is a SEPARATE make target, so the family needs all its targets
  built) was found and cleared at P1c.
- **P2: the fixture and the screen (`3efdc88` + `1ad2f31`; the four artifacts in
  `tests/Alouette/2D/test6/`, byte-reproducible: G2's full protocol re-run measured ZERO value
  differences).** The law: `lambda_i(T) = lambda_i_ref*exp[-b_i(T-T_ref)/T_ref]` with
  `lambda_1_ref` 2, `lambda_2_ref` 40, `b_1` 0.5, `b_2` 1.0, `T_ref` 600 K, the declared interval
  [500, 700] K with BOTH endpoints valid (contrast 21.738081 at 500 K, 18.400888 at 700 K; the
  common-b exact rescaling does NOT apply). The schedule `T(n) = 600 + 100 sin(2 pi n/20)` hits
  700 K exactly at n = 5 and 500 K exactly at n = 15, in-interval at every step (20/20 range
  checks). The map: `VoigtMixture`, recorded as a per-fixture decision with the
  non-universality numbers (HInterpolation 13.99 vs Voigt 4.69 at 64^2; Voigt 8.50 vs HInterp
  7.78 at 128^2; Reuss 0.705 at 64^2), never a silent default; the lever rule over the
  coexistence pair (-1,+1), never the raw [0,1] reading. Cadence k = 1 everywhere; the protocol
  runs TWO resolves per sweep step (the operational one at T(n) plus a fixed-`T_ref` one
  isolating the morphology signal from the law); the ranking adapted for k = 1 (the
  drift-to-lag ratio is identically 0 at cadence 1, so the pinned signal-to-noise is
  |fixed-T drift|/sigma with test4's tie-breaks verbatim). The FREEZE (`fixture_freeze.json`,
  schema `alouette-sloth-fixture-freeze 2`) was committed BEFORE any acceptance check existed
  (test6's CMakeLists had no `add_test` at freeze time): candidate H, mean target 0.60 (measured
  0.59999982750221781), the seeded band [4, 7] cells on the 12.0-long 64^2 cell, clock_scale
  1/64, n_sub 4, cadence 1, the fixed 8-seed set {0..7}; SNR 4.3223144357445848; the worst
  anisotropy over the RETAINED sizes 9.003988e-03 (margin 11.11x against the unmoved 0.10
  bound; all 24 candidate x size cells accepted, no size fallback); the RVE window RE-DERIVED
  0.617649615118606 (the T0 window 2.5852297633677024 NOT inherited after the map change; the
  measured gap 0.0245209 at 4.0 percent of the window); the tau readback 0.3125 = 20 x (1/64) x 1
  read from the ACTUAL `alouetteMicroTau`; the counts tripwire 4096 band / 0 fallback voxels
  per seed; the field-mean drift 7.8e-16; the staleness window N/A at k = 1 BY CONSTRUCTION with
  the T0 bound never reused; `dt_ratio` not carried (a T0 pin, no T-lambda consumer); the T0
  monotone archive NOT consumed (it is the T0 chain's proof). The SCREEN (`scale_screen.json`,
  committed with the freeze): PASS, mechanical. The interval-maximum contrast bound 21.738081
  carries the verdict, the measured energy-RMS 0.9988668 recorded beside it, the RVE temperature
  variation 0.24 K amplified to 5.217139 K, the induced relative variations lambda_1 4.3476e-3
  and lambda_2 8.6952e-3 against the PRE-REGISTERED 0.05 tolerance, and the S3b clock line
  A/T^2 = 6.6667e-3/K -> induced r 3.478e-2 recorded. The COST (`tlambda_cost.json`): the
  resolve 46.02 ms per point-step INCLUDING the property query at 1.00 ms (2.17 percent), the
  advance 3.17 ms, the 400-point k = 1 budget 393.459 s CONFIRMED against the 1800 s limit
  (the T0 1145.4 s figure was the chain WITHOUT the M6 compute; this one includes it).
- **The run-1 finding and the amendment, the honest weak-morphology-signal record.** Protocol
  run 1 FAILED as pre-registered: every one of the 8 candidates fell below the 5 percent
  fixed-T drift floor inherited from T0 (the frozen-64^2 cut the selection reads: A 1.54, B
  1.26, C 2.86, D 2.46, E 1.94, F 1.77, G 2.50, H 2.93 percent, range 1.26 to 2.93). The floor
  was mis-scoped: it is T0's evolving-claims criterion, no T-lambda consumer needs it (k = 1:
  staleness N/A, dt-ratio not carried, no k-scan), must-fix 5 has no drift item, and the
  contract sec 6 anticipates the weak signal verbatim. The AMENDMENT (recorded BEFORE the
  freeze was committed; design sec 11; accepted by G2 as a conformance correction on the
  scoping evidence) removed the floor from ELIGIBILITY only, kept every other rule verbatim,
  and ADDED recording obligations (`fixed_t_drift`, `signal_to_noise`, the
  `morphology_signal_note`); no tolerance was re-leveled and no contract pin touched. The
  physics, recorded rather than argued: T0's 9.7 percent was the THRESHOLD map's sharp-reading
  sensitivity to the shrinking minority; the Voigt band's graded mixtures dilute the same
  coarsening to 1.26-2.93 percent at this window, so the fixture's lambda*(t) motion is
  dominated by the temperature law's direct response with the morphology contribution weak,
  recorded, never attributed as microstructural feedback (the contract's close-out rule; the
  S3b attribution question owns it from here). The G2 MATERIAL (the 16^2-column drifts
  transcribed as "the" per-candidate drifts into the committed note) was remediated in
  `cbbddf8`: the note is now COMPUTED from the in-memory records, the same lesson as "version
  literals are mirrors" applied to prose. The selection is robust: candidate H is the SNR
  winner at 16^2, 32^2 AND 64^2; the tie-breaks never bind.
- **P3: the manager's T-lambda mode (`5aeb59b`).** The adapter's 4-argument `set_macro_state`
  carries temperature, the 3-argument form delegates 0.0, and every existing call site is
  byte-unchanged (G2 NOTE 1, promoted). `Options::cell.case_selector` is the authority; the
  constructor keeps two case copies; the phase handle is `T_LAMBDA` beside the explicit T0
  thermal copy; a loud k = 1 refusal and an S3b refusal guard the schedule;
  `set_macro_temperatures` validates the WHOLE vector and refuses coordinatedly BEFORE
  mutation (the F07 rule one level up, must-fix 4); the resolve goes through the ABI
  `property_field` with NO `read_field` and NO SLOTH-side map on the T path (the anti-mirror
  one level up, must-fix 2); the fingerprint appends `case=/law=/map_id=` (T0's `map=threshold`
  verbatim); the sidecar tag 2 carries the per-point ACTUAL tau under `T_LAMBDA` (must-fix 8's
  readback discipline; the ABI save/load selector non-persistence is thereby carried). The v2
  freeze reader is a SEPARATE `gate_read_fixture_v2` (the v1 reader byte-untouched; both
  schema-confusion refusals and the smoke-artifact refusal pinned). `HeatSlab` gained the
  cold/hot constructor parameters (700/800 defaults, the T0 family unchanged) and
  `element_mean`. The sec 2.1 correction of record: selector 0 is refused only when the law
  tail is non-neutral (a temperature case that forgot its selector); a neutral 0 is the legacy
  T0, which the T0 family's call sites legitimately carry. G2's seven NOTEs are dispositioned:
  1 PROMOTED (the 4-arg overload), 2 EXTENDED (`gate_read_fixture_v2` + `ABI_VERSION`), 3
  DECLINED (the `selected_candidate` index-vs-letter cosmetic: the committed artifacts'
  byte-reproducibility outweighs it, and the freeze carries the letter), 4 HONORED (the
  property refusal terminal, fail-stop, no fix-and-retry), 5 PINNED (the sidecar v2
  case/law/map_id), 6 EXERCISED (the screen-FAIL control prints "mechanism-only prototype" at
  a 100x input), 7 MOOT for P3 with the per-machine lesson recorded.
- **The four checks, EXECUTED (every claim independently re-derived by the G3 oracle from its
  own run; every tolerance names its BINDING error term and every script PINS the app's
  tolerances).** `t.temperature_law`: the pure-phase endpoints worst field 0.0 (<= 1e-13, the
  law + eta) and worst tensor 6.721e-14 (<= 1e-10); the diffuse-interface map check with the
  NaN-prefill complete, 2484 raw-[0,1]-differs voxels and the band 4096 / fallback 0 (must-fix
  2's actual-field comparison, not a helper callable); the served table BIT-EQUAL to the
  app-direct chain (8 points x 4 tensor entries, memcmp); the counts tripwire 4096/0 x 8
  against the freeze; the five-case refusal matrix with the interval case carrying
  names_point/table_unchanged/fail_stopped; the screen-FAIL control at 100x printing
  "mechanism-only prototype" (induced 0.8695 > 0.05). `t.temperature_scaling`: g(600) = 1
  exact; the worst tensor entry 2.329e-15 (<= 1e-10, the residual); the changing-contrast
  negative control 8.545198e-2 / 7.862285e-2 ASSERTED ABOVE the tolerance (the common-b
  rescaling never applied to this fixture); the unit-load flux J == (lambda*_xx, lambda*_yx)
  exactly with the Fourier sign stated. `t.temperature_laminate`: the 20^2 declared-sharp
  6/20 = 0.3 voxel-aligned field (0.3 x 64 = 19.2 is not a voxel count; 6/20 is exact); along
  1.5e-15 and cross 4.2e-14 against the transcribed arithmetic/harmonic components (<= 1e-10,
  the voxel-alignment exactness); the homogeneous phases <= 6.3e-15.
  `t.temperature_macro_anchor`: the coupled manager+slab march with the settle 1e-6 (219
  steps); the settled through-flux -8037.2515599238 against the independently transcribed
  antiderivative -8037.0885114008 (l2(500) = 47.2544165146258, l2(700) = 33.8592689956246,
  K-diff = (T_ref/b_2)(l2(700)-l2(500)) with L = 1, matching the app's own analytic to 10
  digits), rel 2.03e-5 <= the pre-registered 1e-3; the NET boundary flux -0.418 (the LEFT-face
  through-flux is the functional: the net is zero at steady state by construction); the level
  rels 4.913e-5/6.015e-6/2.029e-5 and the dt = 0.5 variant 2.463e-5 RECORDED not checked; the
  frozen-assembly recording shim (must-fix 7: TESTED, not assumed): 168192 queries over 219
  steps (768 min/step), every one bitwise equal to the resolved table snapshot; the interval
  refusal variant transactional (4/4 proof flags); the 1e-3 defensive projection window with 0
  projections in the final run and the 499 K refusal outside it.
- **The anchor's error budget: quadrature + settle tail (G3 NOTE 1, discharged here).** The
  measured finest-level error is settle-tail-DOMINATED, not quadrature-dominated. The
  quadrature part: the G3 oracle solved the exact discrete steady state of the Q1
  element-constant-lambda chain self-consistently, nx = 8/16/32 -> 7.30e-5/1.83e-5/4.56e-6,
  clean O(h^2) (the design's derived estimate "~1.1e-5" was imprecise: the formula's own
  arithmetic at dT_e = 6.25 K gives (b dT_e/T_ref)^2/24 = 4.5e-6, matching the independent
  solve). The settle-tail part: the settle criterion bounds the PER-STEP change (1e-6), but
  the remaining distance to the fixed point is amplified by r/(1-r) ~ 25 (the slowest mode's
  decay exp(-dt lambda pi^2/(rho c L^2)) = 0.962 per dt = 1 step), so the tail is bounded by
  ~2.5e-5, and the measured excess at nx = 32 (2.03e-5 - 4.6e-6 = 1.6e-5) sits exactly in
  that band. The measured 2.03e-5 and the pre-registered 1e-3 stand, at ~50x margin; the level
  differences are tail-dominated and non-monotone, so RECORDED-not-checked is right for a
  STRONGER reason than the design's stated one (a stopping-criterion tail is not a
  discretisation error, the T0 0.48-order lesson in its true form; a ratio check would be
  meaningless).
- **The refusal-matrix asymmetry (G3 NOTE 2, recorded as a hardening consideration).** The
  manager's refusal matrix is asymmetric: an EXPLICIT T0 selector with a non-neutral law tail
  is accepted; only UNSET + tail is refused. The tail is inert under T0 (the ABI reads none of
  it; the T0 path uses `options_.lambda_1/lambda_2`; the fingerprint is unaffected), the
  contract's T0 row puts "define neutral values" on the caller, and no contract consumer is
  harmed. A symmetric refusal closes the hole in a future pass; it is recorded here, not
  taken.
- **T0 preservation under v2, verified both ways.** Structural (the diff read: the 3-argument
  delegation, the T0 constructor copy producing the identical CellConfig the old single case
  copy produced, the `micro_time_` accumulation unchanged, the HeatSlab defaults 700/800 at
  every value site, the v1 reader byte-untouched, test4/test5 and InProcessMicroManager zero
  diff, and NO law evaluation anywhere in the production coupling headers, no `exp`/law
  mirror) and behavioural (the 11 T0 checks green under the P3 machinery, including
  `t.monotone_micro`'s archive memcmp, the FNV `0x4170ce4ef95557a7` chain intact, the energy
  sequence 15.2109514714 -> 11.1669572011, and `t.checkpoint`'s sidecar v2 cycle).
- **The claim-to-check matrix (must-fix 7), the S3a rows covered by the four executed checks.**
  The law evaluates where it is consumed, never in a mirror -> `t.temperature_law` (the
  actual field, the served tensor end to end, the NaN-prefill). Common-b scaling is exact and
  never applied to changing contrast -> `t.temperature_scaling`. Pure-phase/endpoint physics
  stays anchored -> `t.temperature_laminate`. The served coefficient is the frozen
  accepted-temperature one -> `t.temperature_macro_anchor` (the frozen-assembly shim). The
  macro sees the micro response end to end -> `t.temperature_law` (the served tensor) +
  `t.temperature_macro_anchor` (the flux anchor). The refusal discipline is transactional and
  collective -> every check's refusal cases. The five S3b rows (the clock, the attribution, the
  convergence, the restart, the parallel) are S3b's per the staging sec 9: UNEXECUTED and
  never claimed here.
- **The family and the budgets (G3 NOTE 3: the per-machine quoting).** The SLOTH family is 15
  ctest entries (LABELS "2D ALOUETTE"): the 11 T0 checks plus the four temperature checks
  (`t.temperature_law` 1.69 s, `t.temperature_scaling` 0.69 s, `t.temperature_laminate` 0.12 s,
  `t.temperature_macro_anchor` 29.76 s), all green in TWO independent runs, the committed
  258.47 s and the G3 oracle's own re-run 297.03 s under load. The k = 1 budget: the committed
  artifact's 393.459 s CONFIRMED against the 1800 s limit, with the per-machine range quoted:
  326.0 s (run 3's committed artifact) to 393.5 s (the committed run 4) on this box, and 472.3 s
  under the G2 oracle's concurrent load (3.8x headroom at the slowest); the verdict is robust
  to the machine's load. The warm-start iterate seed stays unexposed (T0's NO BUMP decision
  stands; the ABI v2 bump was the amendment's own pre-registered one).
- **The whole-suite re-runs (the house close-out obligation): each tree in its own shell, one
  env per shell, no concurrent MPI, the two-phase `run-ctest` runner.** The counts are
  MEASURED, never taken from arithmetic. The plan-era baselines (153/140/159) predate the
  coupling checks (all seven for native and MGIS; for build-sloth the S1/S3/S3a three, its 140
  being the S0-close count that already contains the four S0 checks) and would have
  mis-predicted all three trees. Native `build/`:
  **160/160** (114 serial + 46 MPI; 490.67 + 262.33 s), the S3-close 159 plus `t.abi_v2`, no
  other change. `build-sloth` (the coupling env, the non-Python suite): **143/143** (105 + 38;
  458.96 + 253.86 s), the S3-close 142 plus `t.abi_v2`. `build-mgis`: RE-CONFIGURED and
  rebuilt from scratch (the first full rebuild since the fission-gas branch; zero compile
  warnings), then **166/166** (120 + 46; 574.26 + 277.65 s), the S3-close 165 plus
  `t.abi_v2`. The alouette-side coupling checks are green in every tree:
  `t.communicator_isolation`, `t.coordinated_refusal`, `t.abi`, `t.abi_v2`,
  `t.abi_guard_pairing`, `t.monotone_schedule`, `t.offline_batch`.
- **The deferred surface: S3b (T-feedback) opens only behind S3a green at G4.** Its five checks
  (`t.mobility_clock`, `t.temperature_feedback`, `t.temperature_convergence`,
  `t.temperature_restart`, `t.temperature_parallel`) are UNEXECUTED and specified in the
  amendment sec 8. The effective clock `r(T) = exp[-A(1/T - 1/T_ref)]` with A = 2400 K on the
  synthetic fixture; `h_tau_max` pinned by refinement at the MAXIMUM r (`exp(4/7)` at 700 K, the
  fastest-diffusing end) with the resource refusal DELIBERATELY triggered (the ordinary fixture
  increments [0.00351, 0.01384] will not exercise a reasonable cap, the fission-gas
  frozen-path lesson: an unexercised refusal is an untested refusal). The attribution is by
  prescribed-history REPLAY legs (paired same-seed runs are NOT a controlled experiment: their
  temperature histories diverge), and the S3b deliverable is CONDITIONAL on measured
  attribution with its claim criterion pre-registered BEFORE the run. The P2 weak-signal
  record is the early hint, never a licence to attribute the direct lambda_i(T) response to
  microstructural feedback. The checkpoint metadata must carry heterogeneous per-point clocks
  (each point's ACTUAL tau; the ABI save/load selector non-persistence is carried by the
  manager's sidecar v2; under k = 1 a mid-cadence restart is not applicable, and it becomes
  mandatory the moment a cadence extension is admitted). A k > 1 cadence extension is a NEW
  decision with its three pre-registered conditions (amendment sec 5: the staleness bound
  re-derived including the direct `d lambda*/dT . dT/dt` and the temperature-accelerated
  morphology terms, both windows re-derived in a NEW committed artifact, and the cache
  prohibition amended explicitly). The manager's refusal-matrix asymmetry is the named future
  hardening; the recon's [A] ny=1 item is avoided by design (the anchor uses ny=2).
  (Written at the S3a close and true then; superseded 2026-10-25: S3b is executed and closed, see the S3b exit record below.)

**S3b exit record (2026-10-25): CLOSED.** S3b (T-feedback) delivered the temperature-dependent
effective clock under the amended contract (`DESIGN_SLOTH_COUPLING_TEMPERATURE.md`, the same
council-reviewed text S3a opened under): P1 the pre-registration (the ABI test hardening, the
adapter plumb, the refinement study, the pin, the schema-3 freeze, and one pre-check amendment
of the attribution rehearsal's control leg), P2 the manager's heterogeneous-clock mode, P3 the
five acceptance checks. Every check named below is EXECUTED and green, and every headline number
was independently recomputed by the phase-check oracles from the on-disk artifacts (G1, G2 and
G3: each attempt 1 of 3, NO material findings; the NOTEs are discharged or folded below). No
proposed check was converted into a claimed pass without execution, and no tolerance was tuned
at check time.

- **The implementation split.** The alouette side carries ONE commit, `d57c56c` (tests only:
  the seven case-3 hardening pins in `tests/test_coupling_abi_v2.cxx`, +603/-3), and ZERO
  source change: the ABI v2's case-3 surface was already complete (the P0 recon's finding,
  G1-verified item by item, the fields, the sec 4 refusal matrix, the effective-clock advance
  inside the ABI, the live tau readback), so **no ABI bump was taken or needed**; the version
  stamp stays `ALOUETTE_MICRO_ABI_VERSION 2` throughout. The SLOTH side (branch
  `alouette-multiscale`, LOCAL ONLY, never pushed per the standing rule): `78bcbff` (the
  adapter's case-3 tail + test7's refine/clock modes + the h_tau study), `caf6b74` (the
  schema-3 freeze), `3e4279a` (the amendment), `d18ef4b` (P2, the manager mode), `883dcb8`
  (the demo's flag flip + the checkpoint/restart pair), `12c3714` (the demo's presentation
  window), `8833ab0` (P3, the five checks), and the demo series `0f5c5cd`/`9f683d7`/`94007fa`
  (the user-requested applicative demo, its re-tune and its OpenMP+MPI readiness), plus
  `c8e0642` (the comment-only close-out folds that discharged G2 NOTE 1 and G3 NOTEs 2/4 in
  the tree itself).
- **P1: the pre-registration.** The seven alouette-side case-3 pins closed the recon's test
  gaps with no ABI defect found: the accepted `n_sub_effective > n_sub` advance pinned by a
  paired-handle bit-comparison with a one-substep teeth witness; the non-representable-ceiling
  and +inf-increment refusals with the no-mutation contract; `property_field` pinned
  case-invariant; the `T_FEEDBACK`+save/load tau round-trip; T-lambda's clock pinned
  temperature-invariant. The h_tau study at the maximum r (fixed 700 K, `exp(4/7)`): the
  deviation law `dev(n) = C(1/n - 1/n_ref)` with **C = 1.5707627846752479e-02** (the 128-leg
  confirmation moved the committed C by 0.023%, far inside the pre-registered 5% STOP),
  adjacent ratios 2.007931/2.003957/2.001926, first order, **NO PLATEAU**, stated in the
  freeze in those words: the pin is a cost/accuracy budget choice, there is no converged
  ceiling. **The pin: `h_tau_max = Delta_tau(700)/32 = 8.6464597286872822e-04`** (n_sub_eff
  32/19/9 at 700/600/500 K, the pin's own ceiling ratio and the study's divisor levels are
  exact dyadic integers; the 600/500 K ladder ratios are 18.07 and 8.12, whose ceilings give
  19/9), **`n_sub_max = 64`** (never binding in ordinary operation; the check crafts the
  triggering step). S = 2.0 recorded from the source (the model JSON, the codegen, the ABI's
  solver construction, a READ value) with the contract's note verbatim. The freeze
  (`fixture_freeze.json`, schema `alouette-sloth-fixture-freeze 3`) was COMPUTED by the app,
  byte-reproducible, committed with ZERO `add_test` (G1 and G3 verified at the hashes), and
  pre-registers everything the five checks consume: the fixture (candidate H carried, the
  Voigt non-universality numbers restated), the clock fields, the no-plateau budget statement,
  the attribution protocol, the convergence bands, the restart/parallel contracts, the carried
  screen, and the deferred cadence-extension conditions verbatim.
- **The pre-G1 amendment: the rehearsal's control leg, measured and corrected.** The freeze
  lane's own honest read found the structural flaw: the rehearsal's leg B (the T_LAMBDA
  control) cannot carry `h_tau_max` under the ABI v2 case matrix, so the original protocol ran
  it at the fixture's `n_sub = 4` at BOTH refinement levels, putting the B-side 4-vs-32
  substep truncation inside D where U = max(|D32-D64|, SE) could not see it (U refined only the
  A side). The amendment (decided and recorded BEFORE any check consumed the artifact): leg B
  at a FIXED `n_sub = 32` (matched to the pin's hot-end maximum, finer than leg A everywhere
  else on the schedule), the B-side refinement measured (B at 64), and the original flaw
  measured, not estimated: **|B(4)-B(32)| = 2.000e-3/7.031e-4/3.672e-4 at t=20/40/60 = 46/48/59
  percent of the amended D32 and 2.9-6.1x its own U**, the original criterion genuinely rode
  on the control's truncation. The bookkeeping identity `D_old - D_new = -taint` holds with
  residual exactly 0.0; the artifact records the amendment with the original numbers preserved
  bit-exact, nothing silently rewritten. G1 judged the amendment legitimate (the operative
  question: did any acceptance run consume the original? none did).
- **P2: the manager's heterogeneous-clock mode.** The manager CARRIES the case instead of
  refusing it, and stops pretending the clocks are shared: `temperature_case()` widened; the
  S3b guard replaced by a FIELD arm mirroring the ABI's own rules (finite A >= 0, finite
  h_tau_max > 0, n_sub_max >= 1, the shared law/interval/map arm, k = 1 naming both
  temperature cases; NO law re-implementation, the interval sweep and the r endpoints stay
  the ABI's create-time business); the shared `micro_time_` accumulation CASE-SCOPED (T0 and
  T_LAMBDA keep the v1 expression the S3a pins depend on; T_FEEDBACK accumulates nothing) with
  `micro_time()` REFUSING under T_FEEDBACK and a new live `point_tau(point)` readback, the
  authority, no mirror (G2's grep: no exp, no clockRate, no 1/T anywhere in the manager); the
  fingerprint's tail widened with the clock fields appended only under T_FEEDBACK (T0/T_LAMBDA
  byte-identical, the recon's case=3-with-no-law silent-load hole closed); the sidecar moved
  to TAG 3 for all cases with the EXACT-KEY contract (a missing required key a loud MISMATCH,
  never an implicit default, the contract's must-fix 8 closed; v1/v2 sidecars refused;
  `load_all` comparing case/map/law/clock in a read-only pre-pass). The family 17/17 at the
  P2 close, the T0 archive FNV `0x4170ce4ef95557a7` chain intact (327680 values), the four S3a
  checks' numbers unchanged, and the checkpoint cycle under T_FEEDBACK byte-identical. TWO
  forced deviations, both endorsed on exact arithmetic: the demo's t_feedback case runs the
  FREEZE's complete clock block (the demo's 3/2 t_lambda clock at the pin's ceiling needs 3072
  substeps = 48x the cap, the ceiling and the clock are ONE policy, and the freeze is the
  authority; G2 recomputed 3072.0 exactly), and test6's refusal case (c) repinned to the
  incomplete case-3 clock-policy refusal (the old assertion pinned the removed blanket guard,
  unsatisfiable by design; G2 verified the repin exercises a real refusal path through the
  unchanged machinery).
- **P3: the five checks, EXECUTED (every tolerance traced to the freeze or a named pre-check
  precedent; every criterion independently re-evaluated by the scripts).** The SLOTH family
  is **22/22** (LABELS "2D ALOUETTE", 1024.41 s serial at the committed tree, G3-verified from
  the on-disk log): the 17 entries (the 15 checks + the two demo smokes) plus the five new.
  `t.mobility_clock` (5.5 s): r(T) against two independent transcriptions (2.508e-16); the
  constant-T legs at both endpoints and the midpoint (2.006e-16); the live readback against
  the transcribed clock law integrated over the prescribed history (0.0 per step); the
  T-lambda and A=0 clocks bit-identical to T0; **the phi-invariance field comparison (the S3a
  G1 NOTE 5 obligation): a T_LAMBDA leg and a matched T0-clock leg, 4096 values, 0 mismatches,
  rel-L2 = 0.0, with a POSITIVE CONTROL (a genuinely different clock moves the same field by
  1.041e-2), so the zero is not vacuous**; the pin's study levels re-run bit-for-bit; the
  substep ratio 2.0009 in [1.8, 2.2]; **the resource refusal DELIBERATELY TRIGGERED** (a
  crafted 3 s step at 700 K derives 96 > 64; the ABI's message verbatim; transactional at both
  levels); the mass conserved at 3.886e-15. `t.temperature_feedback` (358.5 s): the coupled run
  at the freeze's configuration (60 steps x 16 points, inside the anisotropy bound, worst
  5.396e-03, fallbacks 0); leg A bit-consistent with the coupled run's served tables and
  clocks (976/976 entries, 960/960 tau, 0 mismatches); the legs' clocks differ (ratio 1.0114)
  and their morphologies differ (probe rel-L2 5.545e-2), the independent evidence; the paired
  same-seed coupled run recorded BESIDE as context, never the experiment.
  `t.temperature_convergence` (181.4 s): the macro order **0.97434331241428107** in [0.8, 1.25]
  at the SAME final time (the S3 0.48-order trap closed structurally), the substep ratio
  2.000926 in [1.8, 2.2], the spatial levels 8/16/32 recorded with the Q1 O(h^2) note, the
  conserved composition 4.774e-15 <= 1e-12, the macro heat balance 2.771e-02 <= 1.5e-1 (the
  binding term the Q1 flux). `t.temperature_restart` (75.7 s): the same-rank fingerprints and
  stitched per-step hashes identical at np 1 and 4; the cross-rank FILE crossing bit-identical
  both ways; the continuations within 1e-13 (worst ~1.9e-16, the macro's summation order
  enters the served law and then the clock at ~1e-15, exactly what the freeze's
  identical-inputs rule anticipated: the bit claims where the inputs are identical, the
  tolerance where the partition enters); the three crafted mismatches (a clock-config
  mismatch naming both fingerprints, a v2-tagged sidecar, a missing h_tau_max key) each a loud
  coordinated MISMATCH. `t.temperature_parallel` (65.7 s): np 1/2/4 with 18 prescribed entries
  bit-identical, the macro fields within 1e-13 (worst 8.788e-15), the per-rank diversity
  exercised (4/4/4/4 points, per-rank T ranges, 19 distinct substep counts inside the frozen
  9-32 ladder), and the one-rank bad-temperature refusal coordinated (identical message on
  every rank, under the timeout).
- **THE ATTRIBUTION VERDICT: the conditional deliverable resolves as a CLAIM.** By the
  criterion pre-registered in the freeze ("a claimed morphology contribution requires |D(t)| >
  U at the comparison points; otherwise the signal is weak or absent and is recorded
  honestly"), the clock-policy's morphology contribution exceeds the measured uncertainty at
  **3/3 comparison points: |D_32|/U = 1.133306 / 1.620271 / 1.642729 at t = 20/40/60** (the
  window max |mean D| = 9.279e-3 at t = 14; the script independently re-evaluates the criterion
  and fails on any disagreement). The t = 20 margin is THIN (13 percent, and U is
  SE-dominated, the cross-point standard error, not the level sensitivity, carries U at all
  three points) and is recorded as such at full precision in the check's output; the claim is
  the clock-policy's effect on the morphology measured above the honest uncertainty, and the
  direct lambda_i(T) response is never attributed to microstructural feedback. The
  pre-registered honest-weak branch was equally wired and was not needed.
- **The check-time findings, recorded rather than tuned.** The check's own leg-A
  bit-consistency check CAUGHT A REAL BUG on its first run: the post-window resolve ran on the
  previous step's temperature table (16/976 mismatches at index 60, which is the t=60
  comparison point); fixed by handing the sampled table to the manager as one action, the
  acceptance run post-fix at 0/0 mismatches, and no claim was made from the buggy numbers. The
  convergence order's first draft used the finest-reference ratio form (2^p+1, the wrong
  estimator for the freeze's adjacent-level band); fixed BEFORE the acceptance run with the
  convention documented. The macro heat balance needed the contract's own smooth compatible
  initial data (the frozen uniform start is discontinuous at the walls). The three findings
  with load-bearing effect (the leg-A bug, the order's first-draft form, the smooth IC) are
  verified in the G3 review; the lane's session record enumerates all six; none moved a
  tolerance.
- **The applicative demo (the user's standing request, twice stated).**
  `tests/Alouette/2D/demo_multiscale` is the DEMONSTRATION the other SLOTH tests' pattern asks for:
  a readable FE2 heat slab (16x8 Q1 elements, 128 material points, one 64^2 Cahn-Hilliard RVE
  per element) whose per-element conductivity is each RVE's served lambda* at the accepted
  temperature, the forming/coarsening microstructure (the in-spinodal mean 0.30, 65/35
  off-critical), a genuinely 2D temperature field (a 50 K Gaussian patch IC), printed
  narration, macro VTU + hand-written micro .vti frames verified with the real VTK reader and
  alouette's own `scripts/verify_vti.sh`, and a README, no check machinery. It is **OpenMP +
  MPI ready** (np 1/2/4, threaded, and the 2x2 hybrid, honestly measured: at 64^2 cells the
  intra-handle threading does not pay, np2xOMP2 at 90.2 s slightly SLOWER than np2xOMP1 at
  87.5 s, while pure MPI scales 1.68x/2.39x), and the `t_feedback` case demonstrates the
  milestone itself: the per-point heterogeneous clock (corr(T,tau) = +0.9987 at the scaled
  window) with the hot end's morphology forming while the cold end's lags 3.0x behind (the
  freeze's clock formula evaluated at the run's dt, the 9/19/32 ladder invariant). The demo also
  carries a minimal --checkpoint/--restart pair exercising the manager's save/load. The
  hand-rolled .vti writer records WHY (the ABI v2 exposes no output, a vti export would be
  an ABI v3 bump; alouette's C++ writers take Kokkos-backed Field types, cross-including
  them would couple the two codes at the C++ ABI the S0 seam decision forbids). The demo is
  decoupled from the frozen fixture by design; two smoke entries (`t.demo_multiscale`,
  `t.demo_multiscale_np2`) keep it from rot.
- **The claim-to-check matrix (must-fix 7), the five S3b rows now EXECUTED.** The clock is the
  declared law and only the declared law -> `t.mobility_clock` (the readback vs the
  transcribed law; T-lambda phi invariance BIT-EXACT with the positive control). Feedback
  attribution is measured, not paired -> `t.temperature_feedback` (the replay legs,
  bit-consistent with the coupled run; the claim at 3/3 with the thin margin on record). The
  coupled solution converges in dt, substep and space -> `t.temperature_convergence` (the same
  final time). Restart preserves heterogeneous per-point clocks -> `t.temperature_restart`
  (the per-point ACTUAL tau, the exact-key sidecar, the cross-rank coverage). The parallel
  response is exact where the inputs are and honest where the partition enters ->
  `t.temperature_parallel` (the identical-inputs rule). The refusal discipline is transactional
  and collective -> every check's refusal cases (including the deliberately triggered resource
  cap).
- **T0/T-LAMBDA/ABI preservation, verified three ways.** Structurally (the G1-G3 diffs: the
  T0 advance path and its clock expression untouched; the v1/v2 readers byte-untouched; the
  ABI header and source untouched alouette-side), behaviourally (the T0 archive FNV
  `0x4170ce4ef95557a7` chain intact; the four S3a checks' numbers unchanged, the anchor's
  settled through-flux -8037.251559923845 matching the record; the 17-entry family green at
  every close), and by the oracles' independent recomputation (G2's T0-sidecar-exactly-v2-keyset
  check; G3's freeze-reproduces-value-for-value check with exactly one leaf, the recorded
  command line, differing).
- **The whole-suite re-runs (the house close-out obligation): one env per shell, sequential,
  no concurrent MPI.** MEASURED, each its S3a-close count UNCHANGED, as expected for the
  tests-only alouette-side change (`d57c56c` extends an existing test file in place; no new
  `add_test`): the native `build/` **160/160** (114 serial in 478.14 s + 46 MPI in 264.27 s);
  the coupling-env `build-sloth` **143/143** (105 in 470.15 s + 38 in 264.83 s); `build-mgis`
  **166/166** (120 in 491.22 s + 46 in 274.19 s). The seven alouette-side coupling checks are
  green in every tree (`t.communicator_isolation`, `t.coordinated_refusal`, `t.abi`,
  `t.abi_v2`, `t.abi_guard_pairing`, `t.monotone_schedule`, `t.offline_batch`). The SLOTH
  family at the P3 close: **22/22**, 1024.41 s (G3-verified from the on-disk log); the
  build-alouette tree's total count is 159 (154 after the two demo smokes plus the five
  checks).
- **The deferred surface, carried forward.** A k > 1 cadence extension remains a NEW decision
  with the amendment sec 5's three pre-registered conditions (the staleness bound re-derived
  including the direct d lambda*/dT dT/dt and temperature-accelerated morphology terms; both
  windows re-derived in a NEW committed artifact; the cache prohibition amended explicitly).
  The manager's refusal-matrix asymmetry (an explicit T0 selector with a non-neutral tail
  accepted) remains the S3a record's "named future hardening", now extended by the same class
  for a stray clock tail under T0. Lane F (S4) remains blocked on its re-scope. The
  temperature-dependent thermodynamics and the thermodynamically closed micro/macro heat
  exchange remain separately scoped future work.
- **The reviews.** G1 (the pin, the freeze, the amendment, the pre-registration discipline),
  G2 (the manager mode's semantics, refusals and preservation), G3 (the checks' conformity, the
  attribution's honesty, the STOP discipline): all attempt 1 of 3, verdicts "can close", NO
  material findings. The NOTEs are discharged in this record or folded: G1 NOTE 5 (the
  phi-invariance machinery) discharged at `t.mobility_clock` with the positive control; G1
  NOTE 8 (the screen's carry) held. The checks ran the frozen coupled configuration
  unchanged; G2 NOTE 1 and G3 NOTEs 1-5 are wording-level and folded here (the |D|/U ratios
  quoted beside the claim; the balance budget 0.15 cited to the contract's sec 8 and the FEM
  tolerance 1e-13 to the spec's named class, the freeze delegates both by name; the positive
  control's pin is positivity, its recorded 1.041e-2 five orders above roundoff).

### S4: the fission-gas lane, one-way

- BLOCKED until the re-scope lands (1.2, 5.2-5.4): the GB-free sub-grain RVE with its
  intragranular population and representativeness check, the multi-grain macro (or the labelled
  mechanism-only prototype), the quantity mapping, the signed inventory equations, and the AMR
  policy; then: the reservoir exchange as new model code with its own checks (5.3); the
  phase-selective active set; the macro source through the MassSource functional;
- **exit**: the quantity-mapping, equilibrium, reservoir-`k`, conservation, `mu`-continuity and
  `test1`-non-regression checks green.

### S5: hardening, performance, outputs, docs

- the cost model and the caching; the load balance; the output (macro fields + micro drill-down);
  the restart; the documentation and the results JSON;
- **exit**: the documented performance envelope on this 4-core box; the full coupled test suite
  green; the results JSON written.

---

## 7. Cross-cutting verification

- **The reference is the scheme's own bookkeeping** (the house rule). The layered analytic is the
  continuum reference for the macro; the M4 analytic laminate limits are the micro reference; the
  Lane F conservation is the coupled bookkeeping. No check compares a per-step rate to a total.
- **Gold samples** for every physical claim, in alouette's `tests/reference/gold.h` style on the
  alouette side, and in SLOTH's `create_col_comparison` style on the SLOTH side.
- **Determinism**: the micro cells are seeded from the material-point index; the macro fields are
  bit-exact across np at fixed schedules (the M4 rank-invariance precedent); the micro solve is
  serial and deterministic.
- **Refusals**: a bad parameter set, a mismatched unit/version, a non-finite macro state, a
  material point without a cell, and a micro failure are named refusals, not silent fallbacks
  (the G0 factory rule).
- **2D before 3D**, per the house rule; the 3D extension is a later check.

---

## 8. Cost model and performance

The dominant cost is the micro solve: `n_points x d` M4 solves per `lambda*` update (d = 2 in
2D), plus the micro evolution. The first demo's budget is MEASURED in S2, wall time AND memory
(hundreds of live handles at 128^2 are GB-scale, and the rebuild-per-update semantics mean
~4e4 backend constructions at the demo schedule, so the construction cost and the handle
footprint are measured numbers, not promises); the plan does not claim a production envelope.
The levers, in order: the WARM START (seed the M4 iterate from the previous macro step's
`gradient(axis)`, the biggest single win when the morphology moves slowly between macro
steps), the material-point count (one RVE per element), the micro grid (64 vs 128), the update
cadence (every step vs every N), the M4 Anderson acceleration (already checked at 6.78x), the
`set_lambda`-style in-place update (a RECORDED OPTIMIZATION, not an existing API, "reuse of
the FFT plans" was the first draft's phantom lever, corrected by the council), and the SPMD
spread across the macro ranks. The first end-to-end run is 4-16 points; the "400-point, 64^2,
20-step demo in minutes" is the S2 measurement, confirmed or refuted there.

**Measured at S2 (2026-10-24; the S2 exit record carries the numbers).** The emphasis above
INVERTS: the construction is FREE against the solve (rebuild 0.1844 vs warm re-solve 0.1858 s per
cell at 400 points, inside run-to-run noise, not ~4e4 costly backend constructions), the solve
is 99.99 percent of the per-step schedule, the update CADENCE is the single dominant lever
(re-solving every fifth step gives ~5.5 min for the whole 400-point demo), and the WARM START is
ABI-BLOCKED (no iterate seed in v1, the "biggest single win" above is a hypothesis the frozen
surface cannot test; exposing it needs an ABI bump). The budget: 1562 s ~ 26 min CONFIRMED (the
tight five-minute reading is not met); the memory: +2695 kB per handle, 1.11 GB for 400, peak RSS
1.27 GB.

---

## 9. Risks and fallbacks

| risk | mitigation / fallback |
|---|---|
| the coupling spack install or the alouette suite fails on OpenMPI 5.0.10 | the out-of-process coupling (3.10); the dry run is green but the install is the S0 experiment, and the MPI-labelled entries are the check (a heFFTe/OpenMPI-5 failure is likely a hang, not a build error) |
| the micro collectives on the macro communicator (the F07 class) | the S0 communicator plumb, default-preserving, with the asymmetric negative-control and coordinated-refusal checks |
| SLOTH's kernel hook is not acceptable upstream | R1 (kernel-free, nodal smoothing), same ABI and manager; the coupling-member manager is kernel-free either way |
| the per-qp/per-element micro cost is too high | the warm start, the element clustering, the update cadence, the `set_lambda` optimization (measured first), the micro grid |
| the tensor `lambda*` vs the scalar assembly | the scalar v1 with repaired checks (4.1); the tensor promotion is a named explicit decision |
| the non-periodic grain boundary in Lane F | the reservoir formulation; the extension is a separate design |
| AMR stales the element-to-cell map | AMR disabled on the first prototype, or a state-transfer design (5.4) |
| the swapped switching-function output labels | the adapter reads the field definitions, not the labels (5.4) |
| the restart consistency of two codes | the checkpoint contract in S3 (one file per macro rank, aggregated, 400 per-point files inherit the per-rank-file bottleneck), HDF5, bit-identical check; SLOTH's own restart path inventoried in S0 |
| the licence (GPL-3 combined work) | adopted in-process for the prototype; the shared-library build and the section 4 obligations recorded; the process-level fallback for a non-GPL distribution |
| the time-split error | the lagged scheme declared with fixed indices (3.5); the `dt`-halving check; the Picard option |
| the toolchain drift (`spack.yaml` gcc@14 vs the cache's g++ 13.3) | the environment is the record; reconciled in S0 |
| the load imbalance across macro ranks | the active sets are rank-local; the straggler cost is a measured S2 number |
| the SLOTH fork divergence | the kernel change is additive and behind the provider predicate; the branch is rebased |

---

## 10. What this plan does not claim

- No GPU, no 3D-first, no production-scale performance; the 2D demo is the first deliverable.
- No non-periodic boundary condition in alouette; Lane F v1 is the periodic reservoir.
- No two-way Lane F in v1 (one-way, with the conservation check); the fixed point is F2.
- No change to the native alouette or SLOTH build trees; the coupling lives in separate trees.
- No claim that the spinodal thermal demo is a fuel property; it is a checked numerical
  demonstration of the double scale, and the porosity variant is the physical follow-up.
- No claim that the T0 Lane T micro is thermally driven: it is an autonomous-coarsening
  morphology (one-way, the clock only). The temperature-dependent cases are the 2026-10-22
  amendment, council-reviewed and must-fix-folded on 2026-10-25 but still design only and
  UNEXECUTED, and any thermal-history claim
  additionally requires its scale-separation check, or the run is labelled a mechanism-only
  prototype.
- No claim that Lane F v1 is a validated FE²: it is blocked on the re-scope (1.2, 5.2) and, if
  run before that, it is a labelled mechanism-only prototype.
- No claim of bit-exact macro fields across np: the micro responses are bit-exact per persistent
  cell identity, and the macro fields are tolerance-compared.

---

## 11. The eight decisions (the council's answers, adopted 2026-10-21)

The 2026-10-21 two-round council review answered these; the
user adopted its answers.

1. **Lane T micro physics: spinodal CH** (unanimous, both rounds), through the lever-rule map
   with the (-1, +1) pair and a declared clock scale, labelled an evolving-morphology
   demonstration. Bubble porosity is the recorded follow-up (4.6).
2. **The SLOTH-side hook: R2** (round 2 unanimous; round 1 was 5-1), the context-aware
   provider of 3.6, with the Fick/Fourier bit-identity regressions; R1 stays the no-kernel-edit
   fallback, and the zai seat's R1-first-runnable variant is recorded.
3. **The SLOTH branch base: `fissiongas-uo2`** (unanimous); it carries `test1`; the coupling
   commits stay additive and upstreamable.
4. **The licence: in-process for the prototype**, the combined binary is GPL-3.0-or-later;
   the alouette coupling build is a shared library; the LGPLv3 section 4 obligations recorded in
   both repos; the process-level fallback stays designed. (Recorded dissent: the deepseek seat
   preferred process-level by default.)
5. **The first demo: the 2D thermal slab** (unanimous), the rectangle, the repaired analytic
   checks.
6. **Lane F v1: the periodic reservoir, conditionally**, only after the re-scope (5.2), the
   quantity mapping (3.8) and the signed inventory equations (5.3); the non-periodic grain cut
   stays deferred.
7. **The envelope: no ABI cap; demo-measured**, the first end-to-end run at 4-16 material
   points, the 400 x 64^2 demo measured at S2, np <= 4 (the PRRTE slot limit); the production
   envelope waits for the measurement (the seats' 10^3-10^4 suggestions are recorded, not
   adopted as targets).
8. **The macro geometry: the rectangle** (unanimous), the camembert is a later integration
   regression against the standalone test.

---

## 12. Branch and deployment record

- alouette: branch `sloth-coupling` from `main` at `619cb3d`; this note; the coupling module
  (`src/coupling/`, `include/alouette/coupling/`) and the C ABI header are the first code, in S0.
- The C ABI is **FROZEN** at `ALOUETTE_MICRO_ABI_VERSION 1` (the
  `include/alouette/coupling/alouette_micro.h` contract: commits `62eb523` + the freeze-check
  remediation `750c34d`, 2026-10-22; the check-3 review approved the contract and its remediation
  landed pre-freeze). From here, any change to a field, an enum value, a signature or a documented
  semantic bumps the integer; the thermal configuration fields (the amendment's section 7
  reservation) join at S3a the same way.
- SLOTH: branch `alouette-multiscale` on `fissiongas-uo2` at `ec1d973`, the S0 skeleton
  (`084df22` the kernel provider, `75910ee` the manager + the coupled app, `dfa72af` the opt-in
  gating), the S1 offline chain (`7f28e4c`, pushed to the fork `tbarani/SLOTH`), and the S2
  in-process chain (`a7aab34`, `7469d1c`, `398d33f`, LOCAL ONLY); the second build tree
  `build-alouette/` per 3.10 item 3. STANDING USER RULE (2026-10-24): NEVER push from the SLOTH
  repo, no remote, no branch, ever; the fork remote (`fork` -> `tbarani/SLOTH`) stays as the
  S1 record left it.
- The coupling spack environment: `.spack-coupling/` over the SLOTH spack; INSTALLED AND
  SUITE-PROVEN (S0, 2026-10-22): the hashes and times in 2.4, the build-sloth recipe and the
  138/138 record in 3.10 item 2, the two-OpenMPI-install finding in 2.4 and the one-runtime link
  contract in 3.10 item 4. `spack.lock` is the reproducibility record (it pins the concrete
  compiler).
- The alouette native tree and SLOTH's native build tree are untouched by the coupling build.
- The council record: the 2026-10-21 two-round council review, the two rounds'
  seat reports verbatim, both syntheses, the resolution log, and the errata.
- The Lane T temperature amendment: `docs/DESIGN_SLOTH_COUPLING_TEMPERATURE.md` (2026-10-22,
  commit `e25253b`; council-reviewed and must-fix-folded 2026-10-25, the record is the
  2026-10-25 temperature-amendment council review), the T-lambda and T-feedback
  cases, the ABI v2 case matrix, the nine proposed checks and the S3a/S3b staging; design only
  (nothing executed), T0 remains the mandatory baseline.
