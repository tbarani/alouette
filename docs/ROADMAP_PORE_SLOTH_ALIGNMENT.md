# Roadmap: quantitative pore-migration agreement with SLOTH/PoroMigration

**Date:** 2026-11-16  
**Status:** proposed execution plan; no new physics implementation authorized
by this document alone.  
**Objective:** reproduce a precisely identified Cartesian 2D PoroMigration
test6 problem with independently verified alouette numerics, then establish
converged agreement in fields, migration and shape at affordable cost.

This roadmap continues, rather than replaces, the contracts in
`DEVELOPMENT_PLAN.md`, `HANDOFF_NONPERIODIC_BC.md` and
`DESIGN_BC_PORE_SCHEDULE_2026-11-16.md`. The implementation/review evidence is
in `STATUS_NONPERIODIC_BC_2026-11-16.md`. If an equation or schedule changes,
amend its authoritative design before implementing it.

## 1. What “caught up” means

There are three distinct goals:

1. **Same physical problem:** parameters, constitutive expressions, units,
   geometry, boundary reservoirs and initial state are matched.
2. **Verified time evolution:** the coupled schedule and nonlinear solves
   are understood and independently checked. FE and FV discretizations need
   not produce identical finite-grid arrays, but must converge toward the
   same resolved solution.
3. **Quantitative comparison:** displacement, area, contour shape, temperature,
   potential and budgets agree within an explicitly justified error budget.

A finite run, moving-pore animation, passing internal suite or similar
centroid alone does not establish any of these goals.

**Reference selected by the user:** Cartesian 2D **test6**, with a joint
Newton solve for `(phi, psi)`, followed by steady heat and algebraic
concentration reconstruction. Test5 is retained as historical source-audit
and staggered-driver evidence, not as the comparison target. Test7's
axisymmetric geometry is not in scope.

**Re-scope before implementation:** the W01–W11/R1–R8 details below were
written for test5 and are not yet a test6 implementation contract. In
particular, W04's phase-only Newton solve and W05's separate potential solve
do not implement test6's monolithic block problem. The next step is a
read-only test6 assembly/history audit and a revised design for the block
residual/Jacobian and the W03 exports. Do not code against the old work-order
details before that revision.

**Source-audit result:** the test6 residual, all four block-Jacobian terms,
capacity lag and temperature-history ordering are now documented in
[`DESIGN_PORE_TEST6_DISCRETE_MATCH.md`](DESIGN_PORE_TEST6_DISCRETE_MATCH.md).
Its evidence pins 21 inspected source files and passes 10 source/algebra
checks. This does not execute the reference integrator or implement W03.
The runtime fixture has now been selected under the user's delegation:
`test6-uniform-defaults-v1`, specified in that note's §6 (source-default
density, computed mobility and geometry, with AMR explicitly disabled).
W03 next needs the exact prescribed fields, export schema and acceptance
criteria for the joint-residual/Jacobian probes listed in its §7.

**W03 first slice (2026-11-16):** `pore_migration.test6_terms` is implemented
and green. It checks the test6 pointwise coefficients against the model's
callables and the four **local** Jacobian terms by finite differences, with
trial-capacity and trial/lagged-theta negative controls. Evidence:
[`evidence/pore_sloth_alignment/w03_terms/`](
evidence/pore_sloth_alignment/w03_terms/). This is not the full FE/FV
residual comparison and does not execute the reference.

**Verification correction:** the first slice is only a pointwise callable
comparison and self-transcribed derivative probe. Its original unit-floor
error metric masked tiny SI coefficient errors; the review corrected this,
the out-of-range rho oracle and the missing direct `L/dt` derivative.
The executed history schedule is not tested. Current evidence and exact
remaining W03 gaps are in
[`evidence/pore_sloth_alignment/w03_terms/REVIEW.md`](
evidence/pore_sloth_alignment/w03_terms/REVIEW.md). W03 is not closed.

**Subsequent W03 spatial extension:** alouette-only probing/export/oracle
tooling is now implemented under `DESIGN_W03_TEST6_PROBE.md`;
`pore_migration.test6_step` checks four prescribed cases, all four
local/spatial Jacobian blocks and the production heat stage, with 26
refused errors. Evidence: `evidence/pore_sloth_alignment/w03_step/`.
Full cross-code W03 acceptance remains deferred under the no-SLOTH-run
restriction. W04's production block Newton solve is not started.
The reviewed probes plus spatial extension passed the final default-tree
suite **268/268** (169 serial, 99 MPI); build/Doxygen/whitespace checks
are clean. See `evidence/pore_sloth_alignment/w03_step/README.md` for
the exact timings, log identities and acceptance boundary.

The four mass-balance coefficient declarations in test6 are identical to
test5's in expression, constants and piecewise ranges, but declare primary
variables `phi,psi` rather than only `psi`. This does not establish identical
evaluation states, Jacobians or trajectories. Runtime inputs are recorded
separately in the selected verification fixture; they are not inferred from
coefficient equality.

**Standing restriction:** do not build or run SLOTH. Reference-side numerical
comparison remains blocked; source inspection and alouette-only verification
can proceed.

## 2. Starting point and limitations

### Implemented machinery

- Cell-centred Cartesian 2D grid with distributed sine/cosine transforms.
- Mixed-boundary steady conduction with variable conductivity, source and
  physical boundary heat budgets.
- A transactional `BoundaryPoreSolver`: phase → steady temperature → potential,
  followed by algebraic concentration reconstruction.
- Mixed-boundary CLI, output and checkpoint support.
- Explicit thermal-history and phase-increment terms.
- Separate periodic density-primary and frozen-temperature potential-primary
  models; preserve their existing contracts.

### Important qualifications

- The phase source in the boundary driver is lagged; the current scheme is
  **not** the reference's nonlinear implicit phase solve.
- The CLI starts from a tanh pore and linear temperature, not the audited
  reference pre-initialization sequence.
- Scalar `--stabilization` is a labelled alouette numerical control, not
  SLOTH's `PhaseChangeStabilizationNLFormIntegrator`.
- A review fixed missing phase/potential bonds between MPI slabs. Old
  multi-rank boundary trajectories are not full-domain solutions. The
  corrected checkpoint fingerprint includes `|fv=2`.
- The small default pore is now centred vertically; the test5 candidate must
  explicitly request its off-centre geometry.
- The spatial test's axis-aligned shape proxy is not contour circularity.
- The latest review ran 33 focused checks, not the full regression suite,
  MGIS configuration or a long physical-reference comparison.
- No AMR, GPU, 3D boundary-pore or large-rank capability is established here.

## 3. Execution rules

- One work package at a time, with its acceptance evidence saved before the
  next dependent package.
- Do not overwrite historical output. Every comparison uses a new directory
  containing the exact command and resolved configuration.
- Do not modify the external SLOTH/PoroMigration working trees or installs.
  Do not build or run SLOTH; the earlier reference-build instructions below
  remain paused by user direction.
- No clipping, coefficient retuning, relaxed tolerances or golden replacement
  to manufacture stability/agreement.
- Preserve the periodic paths, frozen C ABI and existing FFT-kind meanings.
- Separate verification, physical comparison and performance claims.
- Freeze comparison criteria **before** measuring acceptance runs. If a
  criterion is wrong, document its replacement and retain the failed result.

## 3.1 Concrete work orders

The sections R0–R8 below describe the milestones. **The work orders in this
section are the implementation-level checklist:** filenames, experiments,
outputs and stop conditions. New filenames, APIs, test names and numerical
criteria below are proposals, not existing capabilities or measured results.
Review and freeze the proposed criteria before writing their acceptance tests.

### W00 — Save the corrected baseline, without changing physics

**Edit/create**

- `docs/evidence/pore_sloth_alignment/baseline/MANIFEST.md`
- `docs/evidence/pore_sloth_alignment/baseline/results.json`
- A clean, isolated build directory for Python-OFF shared-library checks.

**Run from `/home/tb263902/projects/alouette`**

```bash
source envAlouette.sh
export OMP_NUM_THREADS=1
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build -R '^bc\.' --output-on-failure
ctest --test-dir build -R '^pore_migration\.potential_' --output-on-failure
cmake --build build --target run-ctest
./scripts/check_docs.sh
git diff --check
```

Run the two-phase suite only once the focused tests pass. Save each command's
exit status; do not hide a build failure behind a successful log-filter command.
Use `envAlouette.sh` only if its Spack discovery works on this host; a missing
environment is a blocker, not permission to mix system and view libraries.

Record `git rev-parse HEAD`, branch, `git status --short`, the tracked diff
and hashes/copies of relevant untracked source files. A commit hash alone
does not identify this working tree. Save configure/build/test logs, CMake
options and dependency versions.

**Done when:** the exact tree can be reconstructed and every failure has a
recorded baseline comparison. Do not call this green if MONO-1 still fails.

### W01 — Build the exact reference and recover its resolved inputs

**Read-only source inspection**

- PoroMigration `tests/ThermalCoupling/2D_amr/test5/main.cpp`.
- Its `coefficients.json` and generated `StaggeredCoefficients` header.
- `src/TestParameters/TestParameters.{hpp,cpp}`.
- `src/PoreGeometry/PoreGeometry.hpp`.
- `src/Physics/UO2.hpp`.
- `src/Integrators/{SolidGas,PotentialTime,PotentialDiffusion,
  TemperatureTimePotential,LatentConcentration}NLFormIntegrator.*`.
- SLOTH's matched `Coupling`, `Variable`, `OperatorBase`, Allen–Cahn and
  time-integrator implementations.

The inspected test5 CMake target is
`Poro_ThermalCoupling2Damrtest5`. Locate its actual built executable; do not
invent a binary path. Capture its supported options before constructing the
command. Obtain exact flag spellings from `TestParameters`, including the
negative AMR/stabilization flags.

Use an isolated reference build under a new `/tmp/opencode/` directory.
Do not source the alouette and reference MPI environments into the same shell.
Do not change either installed stack or reference branch to force compilation.

**Create**

- `docs/evidence/pore_sloth_alignment/reference/manifest.json`:
  source hashes, dirty state, generated-coefficient hash, build options,
  executable hash, resolved shared-library paths and MPI version.
- `reference/command.txt`, `reference/Simulation_params`, build/run logs.
- `reference/fixture.json`: ALL parameters, mesh, FE order, AMR controls,
  nonlinear/linear tolerances, pre-initialization settings and output cadence.

**First execution:** `4x8` cells on the previously used `20x40 um` box,
one physical step, AMR off, unstabilized. This is only an executable/pairing
check: it cannot resolve the interface or validate pore kinetics.

**Stop if:** the generated coefficients do not match the frozen declaration,
the executable links a different SLOTH/MPI installation, or defaults cannot
be reconstructed. Do not proceed from a successful exit code alone.

### W02 — Produce the missing coefficient/evaluation-state audit

**Create** `docs/DESIGN_PORE_TEST5_DISCRETE_MATCH.md`, with one row per term:

```text
equation | signed expression | units | source file/symbol
         | unknown evaluated at n or n+1 | auxiliary history index
         | Newton derivative | alouette implementation location
```

Resolve these specific questions:

1. Does phase mobility remain a constant supplied at `p.temp`, or is it
   evaluated from the local temperature? Do not replace either with `M/T`.
2. Is the phase interpolation/barrier evaluated at trial phi in every Newton
   call, including the phase-change contribution?
3. `StaggeredSusceptibility` is declared explicit in inspected test5: identify
   exactly which phi/T states the generated evaluator receives. Current
   alouette uses new phi/new T for capacity; that is a candidate discrepancy,
   **not yet a proven correction**.
4. `StaggeredThetaPsi` is declared implicit: establish whether theta contains
   trial psi, whether that dependence enters the Jacobian, and whether current
   alouette's old-psi evaluation reproduces or linearizes it.
5. Generated transport/history coefficients fix a curvature ratio in their
   JSON. Verify that value and reject fixtures where runtime flags would make
   the phase law and generated potential law inconsistent.
6. Check concentration-update boundary handling separately from interior
   `rho_of`. The reference declares rho boundary data; do not assume a
   cell-centred algebraic reconstruction has identical boundary semantics.
7. Inspect pre-calculation tolerance scaling. The source uses an Allen–Cahn
   factor `1000*rhos/rhos_scaled`; record the effective absolute/relative
   tolerances and the initial residual. A nominally “steady” call may perform
   no meaningful relaxation under a very loose effective threshold.
8. Establish whether the initialization tanh argument has the same thickness
   convention and physical zero contour in both codes.

**Evidence experiment:** export coefficient values and residual contributions
on at least these states: phi `{0,0.25,0.5,0.75,1}`, T
`{1985,2000,2015} K`, psi offsets `{0,-0.01,+0.01} J/(mol K)`.
Add nonzero phase and temperature history increments. Compare callables to
the reference's actual assembly path, not just two algebraic transcriptions.

**Done when:** every `n/n+1` entry is explicit. Unknown entries block W04/W05.
If reference instrumentation requires edits, prepare them in an isolated
copy and obtain permission before changing external source.

### W03 — Create a prescribed-state, one-step comparison tool

**Proposed files**

- `tests/test_boundary_pore_reference_step.cxx`: initializes a specified
  physical state, executes or probes exactly one step and exports terms.
- `scripts/compare_pore_sloth_step.py`: reads both exports; reports errors
  per field and per equation term, rather than a single aggregate score.
- `tests/fixtures/pore_sloth/step_fixture.json`: frozen dimensions and fields.

Use a smooth nonuniform state satisfying the intended boundary traces.
Construct the exact formulas only after W02: psi boundary values depend on
`psi_eq(T_end)`, so a naive linear psi profile is not automatically the
equilibrium potential inside the box.

**Export at t=0 and after each subproblem**

```text
coordinates, phi, T, psi, rho
phase_mass, phase_diffusion, phase_barrier, phase_driving
thermal_diffusion, thermal_latent, thermal_boundary_rhs
potential_capacity, potential_diffusion, potential_phase_history,
potential_temperature_history, potential_boundary_rhs
```

Save accepted histories and coefficient-evaluation states. Use SI units and
17-digit doubles, plus a schema/version and the source manifest identifier.
For the tiny test only, a global export is acceptable; do not introduce a
global gather into production stepping.

**Checks**

- No-driving equilibrium.
- Uniform phi=0.25 with equilibrium psi: barrier term active.
- Uniform phi=0.5 with nonzero psi departure: driving term active.
- Nonuniform phase and T with both history increments active.
- Separate negative controls omitting each history term.

**Done when:** the first discrepancy can be assigned to one expression,
evaluation state, projection or solve. FE-vs-FV residual vectors need not be
entrywise equal; compare pointwise constitutive terms and each discretization's
residual against its own independently assembled equation.

### W04 — Implement the nonlinear implicit phase solve

**Superseded for test6 (2026-11-16).** The phase-only/test5 work order below
does not implement test6's monolithic block problem. The executed contract is
[`DESIGN_W04_TEST6_JOINT_NEWTON.md`](DESIGN_W04_TEST6_JOINT_NEWTON.md):
opt-in `BoundaryPoreScheme::JointTest6`, increment-based damped Newton with
FGMRES, all four Jacobian blocks, accepted-phi capacity, previous-heat
history, raw-rho reconstruction and fingerprinted restart. `LaggedV1` remains
the byte-identical default. Verification and the fixed-time timestep/rank
study are in
[`evidence/pore_sloth_alignment/w04_joint/`](evidence/pore_sloth_alignment/w04_joint/).
The full default suite passed **273/273** (171 serial, 102 MPI); build,
Doxygen and whitespace checks are clean. The MGIS tree was not re-run.
The separate 200×400, `dt=2.5e-9`, 20,000-step demonstration to `5e-5 s`
completed on 24×2: the reflected contour moved `14.15 µm` downward, with
area `-0.156%`, circularity `-1.52e-3` and width/height `-2.32e-2`; the
final checkpoint restarted serially and on 24 ranks with `phi` agreement
`2.887e-15`. Record:
[`evidence/pore_sloth_alignment/joint_demo_2026-11-16/`](evidence/pore_sloth_alignment/joint_demo_2026-11-16/).
This is exploratory, not a converged shape or physical validation.

A second, longer-in-y run used a 50×200 µm box with the pore centered at
`y=100 µm`, `dt=5e-9`, 20,000 steps to `1e-4 s`, 24×2. It moved `31.79 µm`
downward (1.27 radii); width/height went `1.000 -> 0.905` (height
`52.57 µm` vs width `47.57 µm`), circularity `0.99999 -> 0.99294`, area
`-0.413%`. The final checkpoint restarted serially and on 24 ranks with
`phi` agreement `8.549e-15` and bit-identical histories. Record:
[`evidence/pore_sloth_alignment/joint_demo_200um_2026-11-16/`](evidence/pore_sloth_alignment/joint_demo_200um_2026-11-16/).
The 50×300 µm geometry was refused by the steady-heat PCG at the verified
`1e-12` tolerance (roundoff stagnation at `1e-6` against an `8.04e-7` stop),
so it was not run.

**Modify**

- `include/alouette/time/BoundaryPoreSolver.h`
- `src/time/BoundaryPoreSolver.cxx`
- `src/cli/boundary_pore_run.cxx`
- `src/io/BoundaryPoreIO.cxx`
- `tests/test_boundary_pore.cxx`
- `src/CMakeLists.txt`, `tests/CMakeLists.txt`

**Proposed API**

```cpp
enum class BoundaryPoreScheme { LaggedV1, ImplicitTest5 };
// Add to BoundaryPoreStepParams:
// scheme, newton_max_iter, newton_rtol, newton_atol,
// krylov_max_iter, krylov_rtol, line_search_max_backtracks.
// Expose accepted nonlinear/linear iteration diagnostics.
```

Keep `LaggedV1` explicitly selectable. Do not silently reinterpret a saved
lagged checkpoint as the new scheme. The fingerprint must include scheme,
nonlinear controls and all history semantics.

For fixed accepted auxiliaries, define a source `F(phi;Tn,psin)` from W02:

```text
R(phi) = (phi-phin)/dt + M lambda A_N phi - F(phi;Tn,psin)
J(phi)v = v/dt + M lambda A_N v - dF/dphi * v
```

Generate `F` and `dF/dphi` from one symbolic definition in a proposed
`tools/codegen_pore_thermodynamics.py`; emit a build-directory header and
compare the generated force against the existing model callable before
using its derivative. Follow the handwritten-model codegen pattern; do not
add pore-specific derivatives to the generic free-energy schema by accident.

If no appropriate solver already exists, propose
`include/alouette/core/RestartedGmres.h` and
`src/core/RestartedGmres.cxx` with global dot products and collective-safe
errors. Start with a named restart dimension 30, cap 300, Newton cap 20,
backtracking cap 12 and Armijo coefficient `1e-4`. These are **initial
solver-control proposals**, not proven adequate settings or physical constants.
Use a mass-plus-Laplacian transform inverse as a preconditioner; GMRES,
not PCG, handles an indefinite phase Jacobian.

**Proposed new checks**

| Test | Required evidence |
|---|---|
| `bc.phase_force_codegen` | Generated force vs model callable on the W02 state grid |
| `bc.phase_jacobian` | `Jv` vs centred residual differences, step sizes `1e-3..1e-7`, visible truncation/roundoff trend |
| `bc.phase_dense_newton` | Tiny `5x7` residual/Jacobian vs independent dense FV assembly |
| `bc.phase_implicit_uniform` | Nonzero implicit scalar phase increments, not an equilibrium-only test |
| `bc.phase_newton_transaction` | Forced linear, nonlinear and line-search failures preserve seven fields, clock and diagnostics |
| `bc.phase_newton_mpi` | np=2/3/4, uneven and one-row slabs, rank-local refusal |

For O(1) fixtures, propose normalized equation residual `<=1e-9` and dense
solution discrepancy `<=1e-8`; confirm conditioning permits those thresholds
before freezing them. Source-derived tolerances must be scaled explicitly
for SI tests; never reuse an absolute O(1) residual threshold blindly.

### W05 — Correct capacity/theta evaluation and any potential nonlinearity

**Only start after W02 identifies the actual reference states.**

**W02 report-verification correction:** for the frozen test5 declarations,
`theta=alpha+beta*psi` is affine and capacity is independent of primary psi.
Thus implicit theta requires a modified **linear** potential system, not a
nonlinear solve just because the reference calls Newton. The explicit tag on
capacity does not lag its phi/T auxiliaries. See the corrected discrete-match
report F1 and §9.

**Status 2026-11-16: the theta half is IMPLEMENTED** as
`BoundaryPoreStepParams::potential_theta` (`Lagged` default, `Trial`
reference-faithful), with `PoreMigration::dtheta_dpsi`, the CLI flag
`--potential-theta`, checkpoint fingerprinting, and the `bc.pore_driver`
algebra/SPD/dense checks. The SPD condition is proven positive for positive
temperatures, so the guard is defensive. A reference-matching fixture must
select `Trial`. The phase nonlinear solve remains W04.

**Status 2026-11-18: the evaluation-state gates are IMPLEMENTED** as
`tests/test_boundary_pore_potential.cxx` (`bc.potential_{states,jacobian,
dense,history}` + `bc.potential_states_mpi`): the solver's step residual is
pinned at its evaluation states (coefficients at `(phi_new, T_new)`, theta at
`psi_old`/`psi_new` per mode) for both Lagged and Trial; prescribed-state
negative controls with O(1) increments discriminate the capacity/phi state
(~0.67 of the increment) and the theta convention (~0.05); the dense
Jacobian matches a finite-difference directional derivative to roundoff; the
dense solve reproduces the solved psi (< 1e-9); and the history gate pins
that the accepted histories are the previous accepted fields, survive a
checkpoint round trip, and are consumed by the post-restart step.

Implement the potential residual without dividing by capacity:

```text
Rpsi = C* (psi-psin)/dt + A_M* psi - boundary_rhs
       + b* (phi_new-phin)/dt + theta* (Tnew-Tn)/dt.
```

If `theta*=a+bpsi*psi`, include the resulting diagonal contribution in the
matrix and derive its sign; it is not automatically positive. If it is
nonlinear, generate/check its Jacobian and use the appropriate nonlinear
solve. Use PCG only after proving the assembled matrix SPD for the tested
range; otherwise use the verified nonsymmetric/indefinite solver.

Add proposed checks `bc.potential_evaluation_states`,
`bc.potential_jacobian`, `bc.potential_dense_reference` and
`bc.potential_history_controls`. Include a deliberate old/new-capacity
swap and old/new-psi theta swap as negative controls. They must produce a
measurable residual discrepancy in the chosen fixture.

**Done when:** W03's per-term comparison passes for phase, heat and potential
at a nonuniform non-equilibrium step, not merely after each internal linear
system converges.

### W06 — Add explicit reference-style initialization

**Local slice implemented:** see [W06 initialization contract](DESIGN_BOUNDARY_PORE_INITIALIZATION.md).
The CLI distinguishes analytic startup, the existing optional heat-only
preparation, and checkpoint restart; it reports executed stages and can
write time-zero stage frames. `test5-precalc` refuses pending W01. The full
reference-style phase preparation and its acceptance checks below remain open.

**Proposed implementation**

- `include/alouette/time/BoundaryPoreInitialization.h`
- `src/time/BoundaryPoreInitialization.cxx`
- CLI flag `--initialization analytic|test5-precalc`.
- Separate initialization-control object and resolved initialization report.

Do not use a huge transient timestep as a substitute for steady phase
preparation. Implement the audited steady residual/stopping rule, including
the actual constraints and tolerance scaling. Report whether any iteration
occurred. Provide no volume constraint unless it exists in the target or is
explicitly introduced as a different initialization.

Write frames `analytic_ic`, `after_phase_prepare`,
`after_steady_heat`, `after_potential_update`. Export:
area, centroid, zero-contour radii, interface energy, equation residuals,
boundary heat and max `abs(psi-psi_eq(T))`.

Proposed tests: `bc.initialization_order`, `bc.initialization_reference`,
`bc.initialization_no_hidden_collapse`, `bc.initialization_restart_skip`.
A restart must not rerun pre-calculation or reset histories/time.

**Stop if:** a pore disappears or changes size without an explained reference
analogue. Retain the evidence; do not restore the old radius behind the user.

### W07 — Replace shape proxies with a shared contour definition

**Local slice implemented:** `scripts/pore_contour_metrics.py` accepts
Cartesian sample coordinates, reflects a cell-centred or nodal half-domain,
and returns one set of metrics per closed loop. It uses linear edge
intersections and a bilinear saddle decider (`ac-bd` for the cyclic
bottom-left, bottom-right, top-right, top-left corners, after subtracting
the contour level). It refuses exact saddles and open or non-manifold loops.
Enclosed-loop areas do not subtract holes; selecting a pore requires one
loop or a seed lying in exactly one loop.

`scripts/pore_joint_report.py` uses the shared extractor with its real VTK
reader. For multiple pores, `--seed X Y` selects the loop containing a
fixed point in metres at every frame. The CLI's thresholded area and diffuse
centroid remain separate diagnostics, not contour measurements.

`bc.pore_contour_metrics` checks full circles/ellipses and reflected
cell-centred/nodal circles at four resolutions and three offsets, plus
both saddle pairings, an exact saddle, open-loop refusal and explicit
selection. At the 256-sample level the worst relative errors on these
analytic fixtures are `9.66e-5` (area), `3.68e-5` (perimeter) and `2.53e-5`
(circularity); these are fixture errors, not production uncertainty bounds.
Reference-format adaptation and cross-code application still require a
verified reference export; W07's cross-code exit is not yet met.

**Proposed files**

- `scripts/pore_contour_metrics.py`: analysis implementation shared by both
  code outputs; no dependency on an alouette time integrator.
- `tests/python/pore_contour_metrics.py`: analytic tests.
- `scripts/export_poro_reference_fields.py`: verified reference-reader
  adapter, using actual available FE/VTK formats.

Algorithm contract:

1. Obtain scalar samples at known physical coordinates.
2. Reflect across `x=Lx` without duplicating the symmetry-axis segment.
   Cell-centre sampling must be extended consistently at the symmetry plane.
3. Extract the `phi=0.5` contour with linear edge intersections.
4. Resolve saddle-cell ambiguity with a documented bilinear/asymptotic
   decider; never depend on iteration order.
5. Join closed loops; refuse unexplained open contours.
6. Compute polygon area and centroid by signed polygon formulas and
   perimeter by Euclidean segment lengths.
7. Report each connected component; select the tracked pore explicitly,
   rather than summing unrelated components into one “pore”.

Test circles and ellipses at 32/64/128/256 samples, translated by fractions
`{0,0.25,0.5}` of a cell, plus a reflected half-circle. Quantify area,
centroid/perimeter/circularity errors against analytic values and high-
accuracy ellipse perimeter evaluation. Include intentionally open contours
and ambiguous saddle cells as refusal/selection tests.

**Done when:** physical shape comparisons use these metrics, with their
measured discretization uncertainty. Keep the old grid-edge metric only
under an explicitly named compatibility/proxy label.

### W08 — Execute this specific comparison matrix

Do not run every row immediately. Each row is unlocked by the preceding one.
All dimensions below refer to the candidate Cartesian rectangle unless noted.

| ID | Problem | Grid / temporal window | Purpose |
|---|---|---|---|
| E0 | Uniform/dense O(1) fixtures | `5x7`, one step; np=1/2/3/4 | Equations, histories, MPI and nonlinear algebra |
| E1 | Reference executable smoke | `4x8`, `20x40 um`, one physical step | Build/link/output only, no physical claim |
| E2 | Static SI half-pore, fixed phase | `100x600`, `200x1200`, `400x2400`; steady heat only | Conduction/projection and pre-initialization |
| E3 | Prepared SI half-pore | `100x600`; 1, 2, 5, 10 steps at `dt=1e-10 s` | Find first cross-code evolution discrepancy cheaply |
| E4 | Same final time | `200x1200`; `dt={1e-10,5e-11,2.5e-11} s`, `Tf=1e-8 s` | 100/200/400-step temporal study |
| E5 | Fixed physical geometry | `100x600`, `200x1200`, `400x2400`; common `Tf=1e-8 s` and a time-resolved dt | Spatial study; `eps/h={2,4,8}` |
| E6 | Later-window check | candidate `Tf=1e-7`, then `1e-6 s` | Repeat temporal/shape evidence after startup |
| E7 | Production candidate | up to `Tf=5e-4 s` | Only after accuracy and measured cost gates |

The coarsest grid is a diagnostic level, not an assumed resolved interface.
If E5 does not converge, a fourth `800x4800` level is a **budget decision**,
not an automatic launch. Preserve `eps=1 um`, `R=25 um`, geometry,
coefficients and preparation protocol at every level.

For E2–E7, use `centre_y/Ly=5/6`, bottom/top `2015/1985 K` and the mobility
frozen in W01. Zero-temperature-gradient and gradient-reversal cases must
change both reservoir values and the temperature-dependent equilibrium
potential consistently.

Run E3 first with no scalar stabilization. Do not try `dt=1e-9 s` until the
implicit scheme passes E3/E4; then add it as an extra refinement leg at the
same final time, not as a replacement for the accurate dt.

**Proposed scientific accuracy target, to approve before E4/E5**

- Final displacement uncertainty at most 5% of the displacement signal.
- Area uncertainty at most 1% of initial contour area.
- Report circularity changes only if their magnitude exceeds three times
  estimated contour+mesh+temporal uncertainty.
- Require a temporal level-difference ratio consistent with first order;
  initially propose `[1.5,3]` where the leading error exceeds solver noise.
  Otherwise mark the order unresolved, rather than fitting a forced slope.
- Require three spatial levels with decreasing differences; do not assume
  a second-order rate for a threshold/contour observable.

These are proposed product-accuracy requirements, not established acceptance
results. If the displacement is too small to meet the signal requirement,
extend the window under the resource gate or report “unresolved”.

Cross-code acceptance is **combined uncertainty**, not “within 5% because
the curves look close”. Estimate separately for each code:

```text
U = U_time + U_space + U_solver + U_projection + U_diagnostic
```

For a first-order temporal study, estimate `U_time` from the two finest
levels after observing the order. Estimate spatial uncertainty conservatively
from observed refinement; use Richardson extrapolation only when a credible
asymptotic regime exists. Test whether `abs(Q_alouette-Q_reference)` lies within
the combined budgets and whether those budgets meet the product targets.

### W09 — Run corrected performance probes before choosing a long run

Add timing/iteration counters to `BoundaryPoreSolver` and expose them in the
CLI: phase assembly, phase Krylov/Newton, thermal solve, potential solve,
transform plan creation, transpose/halo, reductions and output.

Initial benchmark matrix on this host:

```text
grid: 100x600, then 200x1200 if feasible
MPI ranks: 1, 2, 4, 8, 16, 32
OpenMP: first 1; then the best MPI settings at 2 and 4
window: 10 untimed warm-up steps + 100 timed steps, 3 repeats
output: snapshots off, diagnostic cadence recorded
```

Use an accurate timestep already accepted by W08. Pin placement and prevent
competing MPI jobs. Take maximum rank elapsed time; record median/spread,
iteration counts, total job memory and per-rank peak RSS distinctly.

Before E6/E7, produce:

```text
steps = ceil(Tf / dt)
projected compute time = steps * measured seconds_per_step
projected storage = frames * measured bytes_per_frame + checkpoints
```

Include initialization and observed iteration growth; startup-only timings
are not a reliable long-run upper bound.

Proposed launch policy: no individual exploratory job beyond 15 minutes and
no full candidate beyond an agreed wall-time/storage budget without owner
approval. Stop after the first failed refinement level; do not automatically
launch every larger grid/window. A 500-microsecond run at `dt=1e-10 s`
requires **5,000,000 steps**; at `1e-9 s`, **500,000 steps**. State those
counts explicitly before discussing practicality.

### W10 — Make comparison runs reproducible from one command

Proposed runner: `scripts/run_pore_sloth_comparison.py`. It must:

1. Refuse a pre-existing run directory unless explicitly resuming a compatible
   run; never overwrite historical fields.
2. Validate fixture/source/executable hashes and write the resolved manifest.
3. Launch exactly one MPI job at a time, in a clean environment appropriate
   to its executable, with finite timeouts.
4. Save stdout/stderr, return code, actual times, fields and diagnostics.
5. Validate VTK with the real reader.
6. Run shared contour/field/budget comparison and emit `comparison.json`.
7. Mark missing/failed legs as failed or untested, never as matching.

Proposed invocation **after implementation**:

```bash
python scripts/run_pore_sloth_comparison.py \
  --fixture tests/fixtures/pore_sloth/test5_unstabilized.json \
  --alouette build/src/alouette \
  --reference-executable /absolute/path/to/Poro_ThermalCoupling2Damrtest5 \
  --case E3 --ranks 4 --out /tmp/opencode/pore-match-E3-unique
```

Do not execute this command today: neither the proposed runner nor all its
options exist yet.

### W11 — Deliver bindings and sign off the claim

Only after the C++ scheme passes W03–W08:

- Add proposed `src/python/boundary_pore.cxx`; register it in the existing
  Python binding build/module without leaking pybind11 into core.
- Expose boundary grid, controls, initializer, accepted local fields,
  collective step, diagnostics and checkpointing.
- Ensure zero-copy views keep the solver alive, borrowed models stay alive,
  and `finalize()` refuses while dependent objects exist.
- Extend `OutputSeries` binding deliberately for the boundary solver instead
  of wrapping a fake periodic solver.
- Add a dedicated `examples/18_boundary_pore/` demonstration after checking
  that the number/path is still free. Its README must name the reference
  revision, formulation, scheme, preparation and validation window.
- Re-run full default regression, Python-OFF shared/ABI checks and the
  optional MGIS configuration when claiming that configuration preserved.

Final report must contain a table with **one row per claim**: evidence path,
source pair, physical window, mesh/timestep/rank coverage, error bound and
remaining limitation. “Matches SLOTH” without that scope is not an acceptable
closing sentence.

## R0 — Establish a reproducible corrected baseline

**Status (2026-11-16): W00 default-tree baseline is GREEN. One `run-ctest`
invocation passed 266/266 (167/167 serial in 233.77 s, 99/99 MPI in 998.42 s).
The serial phase uses the detected physical cores (`ALOUETTE_CTEST_JOBS`, 32
here); the MPI phase stays sequential by default. The MONO-1 byte pin was
resolved as a same-toolchain contract (FMA/libm dependent; enforced only under
`ALOUETTE_MONOTONE_STRICT=1`, with the portable invariants always checked).
Logs, the toolchain probe and a post-test source snapshot are archived in
[`evidence/pore_sloth_alignment/baseline/MANIFEST.md`](
evidence/pore_sloth_alignment/baseline/MANIFEST.md) and
[`evidence/pore_sloth_alignment/mono1_toolchain/`](
evidence/pore_sloth_alignment/mono1_toolchain/). The MGIS tree was not re-run.
W01 is paused by user instruction: do not build or run SLOTH; its
reproducible build/run record remains incomplete. W02 source/algebra report is
available as
[`DESIGN_PORE_TEST5_DISCRETE_MATCH.md`](DESIGN_PORE_TEST5_DISCRETE_MATCH.md).
Verification corrected material errors in that report; its assembly-path
sweep remains unexecuted. The trial-`psi` theta half of W05 is implemented and
checked (`bc.pore_driver`); the phase nonlinear solve (W04) and the fixture
freeze are not. W03 and later remain stopped for owner review and the fixture
decisions in that note's §6.**

**Purpose:** ensure later disagreements are not caused by mixed revisions,
old executables or the recently fixed MPI stencil.

### Tasks

1. Inventory `main`, the existing potential-primary uncommitted work and
   other worktrees. Record the exact source state without discarding anything.
2. Organize the current fixes into reviewable changes; do not silently absorb
   unrelated audit-branch work.
3. Reconfigure/rebuild and run:
   - the 33 focused review checks;
   - the default two-phase full suite;
   - Python-OFF shared-library boundary and frozen-ABI checks;
   - Doxygen and whitespace checks.
4. Reproduce and attribute any existing failures. In particular, do not
   rewrite the MONO-1 archive simply to remove its historical toolchain
   mismatch.
5. Save compiler, MPI, FFTW, dependency and Python versions plus logs.

### Gate R0

No new unexplained regression. MPI rank checks must use the corrected global
FV operator and independent full-domain residuals, not merely the solver's
own residual. Report all suite results by configuration.

**Deliverable:** baseline manifest and durable evidence directory.

## R1 — Freeze the external target and equation map

**Depends on:** R0.

### Tasks

1. Confirm the reference choice with the owner: unstabilized test5 initially.
2. Reproduce the known audited pairing:
   - PoroMigration `026b99b737ecd733ef6d2dc3b9f7c9561ad7f71f`;
   - SLOTH `46e7b11`.
   These identify the inspected pairing, not a claim about the latest remote
   revisions. A newer target requires a new source-difference assessment.
3. Capture the actual executable command and generated `Simulation_params`.
   Cluster scripts selecting another test are not a test5 run specification.
4. Produce a term-by-term coefficient table:
   - phase mass, mobility, barrier, gradient and potential driving;
   - thermal conductivity and unweighted latent phase increment;
   - potential capacity `C=T chi`, mobility, `b phi_t` and `theta_ref T_t`;
   - every coefficient's units and evaluation state.
5. Trace current/old auxiliary fields through a complete step, including
   which unknown-dependent terms are evaluated inside Newton. Do not assume
   that freezing a coefficient in alouette is reference-equivalent.
6. Verify source normalization on nonzero uniform increments, not just on
   equilibrium where missing coefficients are invisible.

### Candidate configuration to resolve explicitly

| Item | Candidate / required decision |
|---|---|
| Domain | `Lx=50e-6 m`, `Ly=300e-6 m` |
| Pore | right-wall half-pore, centre `(50e-6,250e-6) m`, `R=25e-6 m` |
| Interface | `eps=1e-6 m`; verify the profile/thickness convention |
| Loading | midpoint temperature `2000 K`, gradient `1e5 K/m` |
| Reservoir temperatures | bottom `2015 K`, top `1985 K` |
| Phase BCs | all Neumann |
| Thermal/potential BCs | y Dirichlet, x insulating |
| Mobility | choose reference default formula OR explicit `250`; never conflate |
| Integration | reference Euler, initial candidate `dt=1e-9 s` |
| Final window | staged short windows first; `5e-4 s` is a later candidate |
| Stabilization | initially disabled in both codes |
| Spatial reference | uniform FE first if available; AMR is a later comparison |

The table is a candidate, not evidence that a corresponding reference run
already exists. Record every remaining physical coefficient in a machine-
readable fixture, not only the abbreviated table above.

### Gate R1

A reproducible reference build/run, complete resolved fixture, signed
equations and explicit coefficient/history map. Unresolved normalization or
evaluation-state questions block the matched evolution implementation.

## R2 — Match and audit initialization

**Depends on:** R1.

### Tasks

1. Inspect the reference's actual pre-relaxation stopping conditions,
   constraints and field promotion. An unconstrained equilibrium phase solve
   can remove a pore; do not invent a volume constraint or silently accept
   collapse.
2. Add an explicit, opt-in initialization workflow in the C++ boundary path:
   phase preparation → steady conduction → equilibrium potential using that
   solved temperature. Follow the audited sequence if it differs.
3. Save before/after fields and diagnostics: pore area/radius/centroid,
   interface energy, thermal residual, boundary heat, and potential departure.
4. Distinguish two comparisons:
   - **matched-state test:** both codes evolve the same deliberately
     prescribed smooth state, isolating the stepping equations;
   - **end-to-end initialization test:** each code performs its corresponding
     pre-initialization and the resulting states are compared.
5. Specify FE-to-cell-centre sampling/projection, bounds and interpolation
   errors. Use physical coordinates; never concatenate overlapping PVTI pieces.

### Gate R2

The initial condition is reproducible, physically matched and does not hide
an unexplained geometry change. Quantify projection and relaxation
differences separately from subsequent evolution.

## R3 — Match nonlinear time integration

**Depends on:** R1; use prescribed states before R2 is complete.

### R3a: phase equation

1. Keep the existing lagged scheme available under an explicit scheme name.
2. Implement the audited implicit phase residual with accepted `T^n,psi^n`
   as auxiliaries and the correct trial-phase dependence.
3. Generate new thermodynamic derivatives; do not hand-maintain a second
   expression for the nonlinear derivative.
4. Add damped Newton/Krylov or another justified nonlinear method. The phase
   Jacobian can be indefinite: do not apply PCG without an SPD proof.
5. Use residual-based convergence, a line search/damping policy, iteration
   caps, finite-state guards and collective failures.
6. Preserve the transaction boundary: nonlinear iterations cannot promote
   accepted state or histories.

### R3b: heat and potential equations

1. Retain actual trial-minus-accepted phase and temperature increments.
2. Match capacity/mobility/history-coefficient evaluation states to R1.
3. Determine whether potential-dependent terms require a nonlinear solve.
   Keep PCG only for a proven SPD frozen-coefficient subproblem; do not
   label the present linearization as exact without checking.
4. Check true residuals of the intended equations independently of each
   solver's assembled linear system.
5. Keep Euler physical-step time distinct from any future stage time.

### R3c: optional stabilized test5

Only after unstabilized matching is understood, optionally specify and
implement the reference's prediction-length-dependent stabilization.
Its equation, prefactors, nonlinear derivative and stage-time usage need
their own tests and fixture. Scalar `S` cannot be tuned into equivalence.

### Gate R3

- Nonzero barrier-only and potential-only increments match independent
  residuals/reference checks.
- Jacobian-action checks on nonuniform states with unequal temperatures and
  nonzero potential departure.
- Manufactured/discrete-oracle checks with independently specified sources.
- Same-final-time temporal convergence on at least three timestep levels.
- Failed nonlinear, thermal or potential solves preserve the full state.
- Rank-local invalid inputs terminate uniformly under timeouts.

**Deliverable:** verified reference-matched stepping mode, distinct from the
legacy lagged mode, with scheme identity included in checkpoints/run records.

## R4 — Establish trustworthy observables

**Depends on:** R1; implement alongside R2/R3.

### Tasks

1. Define shared physical-coordinate diagnostics:
   - diffuse-weight and contour-area centroids, explicitly distinguished;
   - hot/cold interface positions and displacement;
   - contour area, perimeter and `4*pi*A/P^2`;
   - temperature distortion and potential departure;
   - phase/thermal/potential residuals and iteration counts;
   - latent heat, boundary heat, capacity/history terms and reservoir flux.
2. Use area and perimeter from the **same** piecewise-linear `phi=0.5`
   contour. Specify ambiguous marching-squares cells and edge handling.
3. Reflect the right-wall half-pore before computing full-pore perimeter and
   circularity. The reflecting wall is not a physical pore-interface segment.
4. Validate diagnostics with translated circles, ellipses, reflected half-
   circles, grid offsets and mesh refinement. Quantify sub-cell bias.
5. Save full-precision time-zero and sampled diagnostics. For restart,
   distinguish displacement from the original IC from displacement since
   restart; preserve the baseline or label a segment-relative quantity.
6. Export common data from the reference rather than comparing screenshots.

### Gate R4

Independent diagnostic implementations agree on analytic fixtures. Sampling,
contour and projection error budgets are documented. A tiny change near
circularity one is not claimed as deformation without exceeding those errors.

## R5 — Short matched cross-code comparisons

**Depends on:** R2, R3 and R4.

### Comparison ladder

1. Uniform equilibrium and nonzero uniform phase increments.
2. Static-pore steady conduction: homogeneous coefficient limit, then actual
   phase-dependent conductivity with the same reservoirs.
3. One coupled step from a prescribed smooth state.
4. Several steps from the same state at identical physical sample times.
5. End-to-end prepared-pore evolution over a short resolved window.

For each rung compare individual terms before reducing everything to one
centroid. Use at least one case where each coupling term is measurably active.

### Error budget and acceptance protocol

- Tighten linear/nonlinear tolerances until solver error is subordinate to
  the temporal/spatial errors being measured.
- Estimate projection error, timestep error and mesh error independently.
- Freeze allowed field/observable discrepancies from those estimates and
  the intended scientific accuracy **before** the acceptance comparison.
- Use absolute tolerances or a stated physical scale for near-zero cross
  terms and tiny displacements; pure relative errors are ill-conditioned.
- If disagreement remains, identify the first divergent subproblem/term.
  Do not jump immediately to a longer run or a fitted mobility.

### Gate R5

Agreement within the frozen budget on both full fields and physical
observables. Direction-only agreement is insufficient.

**Deliverable:** cross-code report with commands, revisions, raw diagnostics,
projection method, error decomposition and unresolved differences.

## R6 — Convergence and corrected MPI evidence at physical scales

**Depends on:** R5.

### Tasks

1. Repeat the corrected small-box and test5-scale smoke studies. Do not reuse
   the old missing-bond MPI trajectories as reference results.
2. Use at least three mesh levels with fixed physical domain, radius,
   interface thickness and initialization protocol.
3. Use at least three timesteps at a common final physical time. Repeat the
   temporal study later in the trajectory, not only during startup.
4. Compare displacement, contour shape, field norms and all budgets.
5. Run np=1/2/3/4 on uneven slabs, including single-row slabs; test checkpoint
   crossing and continuation across rank counts.
6. Include gradient reversal and reflected-geometry controls.
7. Compare against spatially and temporally refined reference results,
   including AMR sensitivity when the reference uses AMR.

### Gate R6

Displacement and shape differences decrease consistently under refinement,
and the cross-code discrepancy lies within the documented combined error.
Do not claim an order from a noisy/sub-cell signal or a changing physical
interface width. Extend the window only if the shorter studies justify it.

## R7 — Make the long window affordable

**Depends on:** a correctness baseline from R3–R6; profiling may start earlier,
but optimizations must preserve that baseline.

### Tasks

1. Profile phase assembly/nonlinear iterations, heat, potential, transforms,
   halos, reductions, initialization and I/O separately.
2. Measure corrected MPI/OpenMP configurations on this machine; historical
   periodic timings and broken-operator cost scans do not predict this path.
3. Record iteration counts and accuracy alongside wall time and memory.
4. Prioritize evidence-backed changes:
   - reuse FFT plans and work buffers;
   - precompute invariant coefficients/face data;
   - improve preconditioning without weakening convergence;
   - reduce avoidable synchronization while preserving coordinated refusals;
   - use appropriate output/diagnostic cadence.
5. Establish the largest **accurate**, not merely finite, timestep through
   convergence studies.
6. If thermal-solve cadence is investigated, treat it as a new approximation:
   test history terms, cadence convergence, budgets and checkpoint state.
7. Recompute total cost and disk needs for each proposed physical window.
   Agree a resource budget before launching the full candidate.

### Gate R7

A measured, reproducible cost/accuracy report and feasible staged run plan.
If the full `500 us` candidate remains impractical, report that honestly.
AMR is a separately scoped project, not a prerequisite to invent silently;
GPU acceleration cannot repair unresolved equations or timestep accuracy.

## R8 — User-facing delivery and final claim review

**Depends on:** the verified C++ path; Python work can proceed after R3.

### Tasks

1. Expose explicit initialization, scheme, boundary loading and restart
   semantics in the CLI and resolved run manifest.
2. Add thin boundary-path Python bindings without faking a periodic `Solver`:
   `(Nz,Ny,Nx)` convention, local/global distinction, collectivity,
   keep-alive and strict shutdown.
3. Test serial C++/Python equivalence, uneven MPI slabs, cross-rank restart,
   lifecycle failures and real VTK output.
4. Add a dedicated reproducible example; preserve example 17's periodic
   meaning and historical results.
5. Run the agreed regression configurations and reconcile documentation.
6. Publish a claim matrix:
   - implemented;
   - independently verified;
   - cross-code compared, with regime and error;
   - physically validated, if an independent physical basis exists;
   - untested/deferred.

### Gate R8

Another user can reproduce the comparison from its exact inputs and
documented build. No claim of AMR equivalence, experimental validation, GPU,
3D or large-rank performance follows automatically from a 2D cross-code match.

## 4. Dependency order and review-sized changes

```text
R0 corrected baseline
  -> R1 target/equation freeze
       -> R2 initialization --------+
       -> R3 implicit evolution ----+-> R5 matched short runs
       -> R4 observables -----------+       -> R6 physical convergence
                                                    -> R7 long-window decision
R3 verified C++ -> R8 bindings/example; final claims require R5/R6 evidence
```

Suggested logical changes:

1. Baseline evidence and frozen reference fixture.
2. Reference-run/export tooling and coefficient/history audit.
3. Explicit initialization workflow and tests.
4. Generated nonlinear derivatives and phase residual/Jacobian tests.
5. Transactional implicit phase solver.
6. Any required reference-matched potential nonlinear terms.
7. Contour/reflection diagnostics and analytic tests.
8. Short cross-code comparison harness and error budget.
9. Three-level temporal/spatial/MPI study.
10. Profile-guided optimizations, each independently revalidated.
11. Thin bindings, dedicated example and documentation close-out.

Do not commit unrelated pre-existing work together, and do not push without
asking. There is no credible calendar estimate until the reference build,
nonlinear solver behaviour and corrected physical-scale cost are measured.

## 5. Next concrete session

1. Finish R0's regression/configuration record at the corrected tree.
2. Confirm the initial target is **unstabilized test5** and choose its mobility.
3. Recover/reproduce the isolated reference build and capture a tiny uniform-
   mesh run, including pre-initialization and the first accepted steps.
4. Save raw fields and coefficient/history diagnostics.
5. Compare a prescribed-state one-step residual before attempting to make
   the alouette long trajectory look like the reference.

The immediate deliverable is a **small reproducible reference fixture and
first-divergence report**, not a larger animation or a new 500-microsecond run.
