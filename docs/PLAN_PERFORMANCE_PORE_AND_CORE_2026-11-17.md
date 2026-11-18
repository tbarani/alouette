# Implementation plan: pore-migration and shared-core performance

**Date:** 2026-11-17  
**Status:** P0 instrumentation, P1 persistent heat plans, P2 reusable
workspaces/allocation-free commit, P3 temperature-only constitutive cache, P4a
eigenvalue tables, P4b halo/face caches, full P5 (halo-only storage plus fused
block action), and the first P7 packed-Schur-reduction slice IMPLEMENTED in the
`perf/pore-core-2026-11-17` worktree. The final smoke `.vti` is byte-identical
to the baseline and the focused `bc.*` plus `pore_migration.test6_terms` suite
is 33/33. A 200-step long-case pilot measures **1.331x** (24.9% less step time)
against the exact binary that completed the 10,000-step run. The archived
[full candidate run](evidence/performance_2026-11-17/FULL_CASE_D25_HALFX.md)
completed; its measured step-time sum was 1.477x faster than the baseline's,
not an end-to-end or matched-load speedup. The P9 control slice is implemented with defaults
unchanged, and the P9 spectral-Schur prototype was tried and rejected on
robustness grounds. [P8 CGS2](evidence/performance_2026-11-17/P8_REPORT.md)
is implemented as an opt-in study; MGS remains the default. Recent
timings were taken on a loaded host and are not decision-grade; a quiet rerun
(load1 ≈ 0.36) confirmed the 200-step pilot at **1.328x**, and the P7 heat slice
measured **1.344x** in a later partially loaded pilot.
**Scope:** prioritize the mixed-boundary `JointTest6` pore calculation, then
improve the periodic phase-field and homogenization infrastructure.  
**Reviewed source:** HEAD `4bfb7f9dbdfdfe585a49c64bd594b942e7c0134f` **plus the
existing modified and untracked sources**. HEAD alone does not identify the
reviewed implementation.

## 1. Objective and authority

Reduce time to an accepted physical simulation time at unchanged physical
parameters, spatial resolution, boundary conditions and numerical accuracy.
Begin with removal of repeated setup, allocation, evaluation and communication.
Changes to iterative algorithms, timestep selection, mesh resolution and
execution hardware are separate, explicitly gated phases.

This is an implementation backlog, not a replacement for the equation contracts:

- [Development plan](DEVELOPMENT_PLAN.md).
- [Joint test6 solver design](DESIGN_W04_TEST6_JOINT_NEWTON.md).
- [Test6 discrete-match audit](DESIGN_PORE_TEST6_DISCRETE_MATCH.md).
- [Periodic pore model](DESIGN_PORE_MIGRATION.md).
- [Mixed-boundary implementation handoff](HANDOFF_NONPERIODIC_BC.md).
- [Boundary Python contract](DESIGN_BOUNDARY_PORE_PYTHON.md).
- [Earlier general performance/GPU audit](AUDIT_USABILITY_PERFORMANCE_GPU_2026-11-13.md).

The earlier general audit predates the joint solver. Its shared-core findings
remain relevant, but its FFT-centered assessment must not be applied unchanged
to the current boundary calculation.

Writing this plan does not authorize changing the frozen C ABI, physical
coefficients, legacy defaults or timestep/history convention. Numerical-method
extensions below require a design decision and their own verification before
default promotion. Do not build or run SLOTH as part of this work.

### 1.1 Operating rules

- Preserve all pre-existing modified/untracked work. Do not reset, clean or stash
  it to manufacture a baseline.
- Do not interrupt active calculations, rebuild their executable in place, or
  run competing benchmarks/builds during their timing windows.
- Use separate baseline/candidate build trees and output directories.
- Include relevant untracked joint sources in baseline capture; a worktree made
  from HEAD alone would omit part of the implementation under review.
- Do not commit or push as part of this plan unless separately requested.
- Do not infer GPU support, AMR equivalence, physical validation or large-rank
  scaling from local CPU verification.

## 2. Two different performance paths

| Path | Numerical work | First targets |
|---|---|---|
| Periodic `PoreMigration` through `StabilizedSemiImplicit` | FFT stages, spectral derivatives, constitutive evaluation | Selective derivative/flux work, typed kernels, explicit cache validity |
| Mixed-boundary `BoundaryPoreScheme::JointTest6` | Newton, right-preconditioned FGMRES, inner Schur PCG, then steady heat PCG | Persistent storage/plans, constitutive and face caches, communication and iteration costs |

The long-running boundary calculation examined during the assessment uses the
second path. r2c is already the periodic default and is not a new optimization
still to implement. The boundary solver uses separate cosine/sine transforms.

### 2.1 Source map and confirmed mechanisms

The following are source findings, **not measured runtime percentages**:

| File/function | Current work to address |
|---|---|
| `src/time/BoundaryPoreJointStep.cxx`, `step_joint_test6` | Entry snapshot, per-step operator/work vectors, per-step heat construction, candidate allocation and allocation-based field assignments |
| `src/time/BoundaryPoreSolver.cxx`, `snapshot` | Seven independent field copies; construction/assignment currently also creates replaceable backing storage |
| `src/time/JointPoreOperator.cxx`, `Impl` | Owns another complete state copy, although the joint operator reads only part of the restart state |
| Same, `evaluate`/`residual` | Repeated generated coefficients, including temperature-only thermodynamics at fixed joint temperature |
| Same, `pad`/`diffusion` | Full-slab padding/copying, coefficient and iterate halo exchanges, repeated harmonic faces |
| Same, `jacobian` | Four generic diffusion applications per Jacobian action |
| Same, `precondition` | Fresh work vectors and up to 100 inner PCG iterations, with separate scalar reductions |
| `src/core/FlexibleGmres.cxx` | Full basis allocation per restart; two-pass modified Gram-Schmidt with individual global dots |
| `src/thermal/BoundaryConduction.cxx` | Per-solve PCG fields, cold start from the lift, repeated conductivity halos/faces |
| `src/fft/DistributedRealTransform.cxx` | Fixed eigenvalues evaluated in diagonal application; two distributed transposes per inverse |
| `src/fft/RealTransform.cxx` | Two FFTW plans per line-transform object; input/output staging; `FFTW_ESTIMATE` planning |
| `src/core/Field.cxx`, copy assignment | Allocates a new backing field rather than copying into existing same-shape storage |
| `src/cli/boundary_pore_run.cxx` | `step_wall` excludes subsequent output, checkpoints, pore statistics and logging |

`JointTest6` currently constructs a new heat solver every step: two line
transforms with forward/inverse plans mean four FFTW plans per rank per step.
For 10,000 steps this is 40,000 plan creations per rank, excluding initial
preparation. Planning is `FFTW_ESTIMATE`; the time saved must be measured rather
than inferred from this count.

Each current Jacobian action invokes ten padding operations, hence twenty
`MPI_Sendrecv` calls, including calls with `MPI_PROC_NULL` neighbors. This is a
source-derived call count, not a network-latency measurement.

### 2.2 Current step structure

```text
copy accepted state/histories
construct joint operator and storage
evaluate zero-increment residual and fixed stopping scales
for each Newton iteration:
    evaluate coefficients and linearize
    FGMRES:
        approximately solve positive Schur system by PCG
        apply full nonsymmetric Jacobian
        orthogonalize and update
        verify true linear residual
    evaluate Armijo candidates
construct and solve steady heat problem
reconstruct raw-mixture rho
validate fields and compute budgets
commit fields, histories, diagnostics and time
```

Repeated work inside Schur PCG is multiplied by inner iterations, outer Krylov
iterations, Newton iterations and timesteps. Instrument those nested costs
before deciding which component dominates.

## 3. Non-negotiable numerical and compatibility requirements

### 3.1 Joint equations and evaluation states

Preserve:

- Capacity evaluated at accepted `phi_n,T_a`.
- Mobility and nonlinear coefficients at the required trial state.
- Previous-heat history `T_a-T_b`, not the new heat increment.
- Joint phase/potential evolution followed by heat and raw-rho reconstruction.
- Increment unknowns, fixed per-step row scaling and separate equation stops.
- Harmonic faces, physical non-wrapping halos and half-cell Dirichlet closures.
- Generated constitutive and harmonic derivatives; no hand-coded replacement.
- True-residual acceptance and collective-safe data-dependent refusals.
- All seven accepted/restart fields, histories, clock and last-accepted
  diagnostics unchanged after a failed step.

Keep the near-solid complement identity and the accepted-potential/increment
split. Recombining a tiny increment with a large equilibrium potential before
differencing reintroduces the documented SI cancellation failure.

The heat source continues to use the stored-state phase difference, as specified
by the joint design; do not silently substitute the Newton increment.

### 3.2 Classify every change

| Class | Examples | Required proof |
|---|---|---|
| A: storage/lifetime | Retained plans, preallocated vectors, same-expression caches | Preserve arithmetic where possible, contracts, rollback and restart |
| B: equivalent execution/algebra | Cached faces, fused block action, reordered sums | Independent operator/Jacobian checks and justified numerical comparisons |
| C: numerical algorithm | Warm starts, CGS2, new preconditioner/forcing/predictor/dt | Explicit policy, robust solver tests, common-time accuracy and restart evidence |

Warm starts preserve equations but change the iteration/stopping trajectory;
isolate them from allocation cleanup. Do not weaken tolerances to recover speed.

### 3.3 Compatibility and identity

- Leave `LaggedV1` and protected periodic/c2c archives unchanged unless a
  separately reviewed amendment says otherwise.
- Keep C ABI v2 byte-stable and the shared-library/non-Python build working.
- Preserve public `snapshot()` independent-copy semantics.
- Preserve stable public `Field` object addresses borrowed by `OutputSeries`.
- Boundary Python fields are owned copies; generic spectral Python fields can
  be live views. Do not generalize buffer-swapping rules between those APIs.
- Keep cold-start/MGS reference policies available during algorithm comparison.
- Record new numerical policies in run manifests. Extend/version restart
  identity when a policy can change continuation; explicitly decide which
  execution-only caches are reconstructible and excluded from physical state.
- Same-rank continuation must not depend on unrecorded warm-start or predictor
  state. Do not simply relax the existing bit-identical restart test.

## 4. Work packages and dependency graph

All packages below are **not started** in this plan.

| ID | Deliverable | Dependencies | Risk |
|---|---|---|---|
| P0 | Source freeze, instrumentation, benchmark protocol | None | Low |
| P1 | Persistent heat object/plans, unchanged cold start | P0 | Low |
| P2 | Reusable Newton/Krylov/Schur/heat storage and safe commit | P0; integrate with P1 | Low-medium |
| P3 | Temperature-only constitutive cache and generated subsets | P0, P2 | Low-medium |
| P4 | Eigenvalue tables, coefficient halos and face caches | P0, P1, P2 | Medium |
| P5 | Halo-only storage and fused block Jacobian | P3, P4 | Medium |
| P6 | Heat warm start and convergence-ordering experiments | P1, P2, P4 | Medium |
| P7 | Packed Schur reductions and validated private kernels | P0, P2, P4 | Medium |
| P8 | Optional CGS2 FGMRES | P0, P2; evaluate after P7 | Medium-high |
| P9 | Inner accuracy, preconditioner and Newton-forcing studies | P0-P7 cost evidence | High |
| P10 | Shared-core spectral/kernel/Anderson/I/O track | P0; independent subpackages | Varies |
| P11 | Newton predictor and timestep studies | Equation-preserving campaign closed | High |
| P12 | GPU/AMR/domain-reduction feasibility | Measured bottleneck and accuracy case | Major project |

```text
P0 -> P1 -> P2 -> P3/P4 -> P5
                  P4 -> P6
              P2/P4 -> P7 -> P8
        measured P0-P7 -> P9
P0 -> independently gated P10 subpackages
equation-preserving close -> P11
measured remaining need -> P12
```

This is the recommended order, not a claim that P1 dominates runtime. Reorder
implementation after P0 if its profile supports a different priority; record why.

## 5. P0: baseline, instrumentation and measurement protocol

### 5.1 Source/configuration freeze

- [ ] Capture branch, HEAD, tracked diff and hashes of relevant untracked source,
  generator inputs, fixtures and numerical configuration.
- [ ] Include the new joint operator/step/FGMRES sources and generated-law inputs.
  Do not archive huge output trees or unrelated work as part of source capture.
- [ ] Record compiler/dependency versions, CMake cache, build flags, MPI runtime,
  physical-core topology, placement, thread settings and output filesystem.
- [ ] Freeze the actual production geometry from its resolved manifest. Do not
  assume an older full-domain demonstration matches the active run.
- [ ] Freeze seeds, initial states/checkpoints, final physical times, solver
  tolerances, reporting/output cadence and numerical comparison rules.
- [ ] Use matching Release builds. The reviewed build already uses
  `-O3 -DNDEBUG`; compiler optimization is not simply disabled.

### 5.2 Instrumentation

Use optional solver-local counters/coarse timers, not global mutable state.
Do not insert a barrier or Allreduce into every timed region.

| Region | Timers/counters |
|---|---|
| Whole run | Setup, initial heat, stepping, diagnostics, snapshots, checkpoints, total |
| Joint stage | Entry preparation, temperature cache, residual, linearization, line search, reconstruction, budgets, commit |
| FGMRES | Preconditioner, Jv, orthogonalization, vector updates, true residual, restart allocation |
| Schur | Iterations per application, operator/halo/dot time, cap hits and residual reduction |
| Heat | Setup, PCG iterations, operator, transforms, transposes, reductions and residual replacements |
| Storage/communication | Plan creations, large allocations/capacity growth, halo messages/bytes, Allreduce/Alltoallv calls |

Record FGMRES counts **per Newton correction**, not only their timestep total.
Report inclusive/exclusive timings to prevent double-counting nested solvers.
Aggregate local statistics at reporting boundaries, with rank min/mean/max where
useful. MPI time includes load-imbalance waiting; it is not pure communication
cost. Summing each region's rank maximum does not necessarily give critical-path
wall time because different ranks may be slowest in different regions.

`step_wall` currently excludes work after `solver.step()`. Add separate
end-to-end iteration and total-run measurements rather than silently redefining
the old metric.

Measure instrumentation overhead against the disabled path. A proposed ceiling
is 2%; predeclare the actual criterion in the protocol and do not call it passed
without evidence.

### 5.3 Workload matrix

| Fixture | Purpose |
|---|---|
| Tiny nonuniform joint problem | Independent residual/Jacobian/endpoint checks |
| Existing 200x400 demonstration | Short development loop and historical context |
| Actual production configuration | Relevant time-to-solution decision |
| Archived 400x2400 configuration | Large workspace/transform comparison, distinct from other geometries |
| Startup window | Thermal/species transient |
| Later-time checkpoint window | Moving-pore cost away from initialization |
| Output-heavy window | Snapshot/checkpoint/diagnostic overhead |
| Periodic CH/thermal/pore and cell cases | Baselines for relevant P10 subpackages |

Use valid decompositions. First verify np=1/2/3/4, including uneven and single-row
slabs. For performance, select a bounded physical-core placement matrix; compare
MPI-only and hybrid placements on the **same fixture**. Larger-rank/multi-node
claims require actual hardware evidence.

### 5.4 Timing/evidence rules

1. Run sequentially on a quiet machine; never compete with the active long run.
2. Separate setup/warm-up from measured stepping and report both.
3. Collect at least five samples per comparison, alternating baseline/candidate
   order. Retain every sample, exit code and actual execution order.
4. Predeclare how interruptions invalidate a sample. Do not discard slow
   samples after observing the result.
5. Report median/spread, iterations, final residuals, field comparisons and peak
   memory. Label per-rank/max-process/aggregate RSS correctly; launcher RSS is
   not total job memory.
6. Distinguish fixed-work kernel measurements from time to the same accepted
   physical endpoint. Neither replaces the other.
7. Record I/O bytes, cadence, filesystem and cache policy.
8. Predeclare useful-speedup/regression decision rules before collecting candidate
   timings. No arbitrary speedup factor is promised by this plan.

Proposed durable evidence root: `docs/evidence/performance_2026-11-17/`, containing
the protocol, source manifests, commands, raw results, comparison outputs and
per-package reports. Scratch outputs belong under `/tmp/opencode/`.

**P0 exit:** reproducible baseline, cost breakdown, actual inner-iteration
distribution and explicit accuracy/performance criteria. No later package is
called a speed improvement solely from its source-derived operation counts.

## 6. P1: persistent heat object and FFTW plans

**Files:** `include/alouette/time/BoundaryPoreSolver.h`,
`src/time/BoundaryPoreJointStep.cxx`, `include/alouette/thermal/BoundaryConduction.h`,
`src/thermal/BoundaryConduction.cxx`; transform files only where necessary.

### Tasks

- [ ] Retain one heat solver per joint solver for its fixed grid/boundary kinds.
- [ ] Update conductivity/source every step; do not retain stale inputs.
- [ ] Keep the original zero-correction/cold-start solve initially.
- [ ] Retain transform plans and their existing staging/normalization contract.
- [ ] Define construction, restore and parameter-update behavior explicitly.
- [ ] Do not add a process-global FFT plan cache or shared mutable scratch.
- [ ] Keep initial heat preparation semantically separate; reuse its resources
  only if history preparation remains unchanged.

**Tests:** original versus persistent cold-start solves; changed conductivity and
source; constant-k zero-source case; failure then retry; multiple solver objects
and subcommunicators; plan-creation counter independent of timestep count.

**Exit:** plan creation is O(1) per solver rather than O(steps), unchanged accepted
physics/solver policy, no stale-input behavior, measured setup/step impact.

## 7. P2: persistent workspaces, entry views and transaction boundaries

**Files:** boundary solver/step, `JointPoreOperator.{h,cxx}`,
`FlexibleGmres.{h,cxx}`, heat solver; avoid changing global `Field` assignment
semantics during this package.

### 7.1 Storage design

| Lifetime | Data |
|---|---|
| Solver | Candidate fields; heat/Newton/Krylov/Schur scratch and capacity |
| Timestep | Frozen entry state, temperature data, accepted capacity, row scales |
| Linearization | Mobility, local Jacobian coefficients, faces, Schur approximation |
| Action | Changing input/output and boundary rows |
| Line-search candidate | Separate trial fields/mobility/residual, not linearization cache |

- [ ] Add private reusable workspaces; decide copy/move/destructor semantics
  explicitly if new owning members affect existing class behavior.
- [ ] Acquire host pointers outside scalar loops after validation.
- [ ] Use validated same-shape in-place copies into existing buffers. Assignment
  through `Field::operator=` currently allocates and defeats workspace reuse.
- [ ] Retain public `snapshot()` deep-copy semantics and the public operator's
  owning-entry contract.
- [ ] First stop copying unused entry fields; then introduce a private read-only
  step-entry view if justified. The accepted solver storage remains immutable
  until commit. Do not silently make a public owning constructor borrow.

### 7.2 FGMRES capacity

For restart m, basis storage is `(m+1)` Arnoldi vectors and `m` preconditioned
vectors. With two double unknowns per voxel, the payload is
`16*(2*m+1)*N` bytes. At m=30 this is `976*N` bytes: about 0.94 GB across the job
for the archived 400x2400 example, excluding all other workspaces.

- [ ] Reuse capacity across restarts, Newton corrections and timesteps.
- [ ] Initialize only data that can be read; clear the small Hessenberg/rotation
  work each solve.
- [ ] Preserve the existing convenience API with an internal workspace overload
  if useful.
- [ ] Do not change restart length or numerical stopping policy in this package.

### 7.3 Safe commit and failure reuse

- [ ] Prepare candidate diagnostics and finish all required collectives before
  accepted-state mutation.
- [ ] Validate candidate fields, histories used, reconstructed rho and clock.
- [ ] Make commit allocation-free and non-throwing: old accepted -> history,
  candidate -> accepted, then scalars/time. Preserve public Field object identity.
- [ ] Ensure failed attempts cannot seed later solves from rejected candidates.
- [ ] Rebuild/invalidate reconstructible workspace state on restore.

**Tests:** scratch NaN prefill; repeated calls; no large warmed-up allocations
inside residual/Jv/preconditioner/Krylov/heat loops; all forced failures preserve
the seven fields and diagnostics; failure/retry matches a fresh solver at the
same state; output keeps following accepted Field objects.

**Exit:** allocation/copy counters and peak-memory report, preserved owning/public
contracts and rollback/restart behavior, no numerical-control changes.

## 8. P3: temperature-only constitutive cache and generated subsets

**Files:** `tools/codegen_pore_test6.py`, `tools/pore_test6_laws.json`,
`src/time/JointPoreOperator.cxx`, joint step/reconstruction as appropriate.

### Tasks

- [ ] Prepare per-step `rho_v_eq(T_a)`, `psi_eq(T_a)`, temperature/inverse-
  temperature factors, `(T_a-T_b)/dt`, accepted capacity and row scales.
- [ ] Refactor generation into temperature preparation, residual terms,
  linearization terms and reconstruction terms, with a compatibility wrapper.
- [ ] Keep differentiation and harmonic derivatives generated.
- [ ] Avoid materializing all twelve coefficient outputs when a call needs a
  subset, but measure compiler elimination before claiming its cost.
- [ ] Refresh trial-phi/psi-dependent coefficients for every relevant residual
  candidate and linearization.
- [ ] Preserve current formulas/evaluation protections first; do not combine this
  with an alternative equilibrium formula, lookup tables, approximate math,
  new clamps or `-ffast-math`.

### Required cache invalidation

| Event | Action |
|---|---|
| New timestep/accepted temperature | Refresh temperature cache and accepted coefficients |
| `set_dt` | Refresh history rates, row scales and dt-dependent preconditioner data |
| New residual candidate | Refresh candidate-dependent data only |
| `linearize` | Refresh frozen linearization data and generation identifier |
| Line-search evaluation | Must not overwrite the frozen Jacobian cache |
| Initial state/restore/retry after rejection | Refresh from accepted driver state; ignore rejected candidates |
| Model/grid/boundary change | Reconstruct or explicitly invalidate affected caches |

**Tests:** old/new evaluator comparison; current constitutive checks; near-solid
80-digit oracle; clamp/raw-rho behavior outside [0,1]; four-block finite
differences; independent SI oracle; restore/dt invalidation; poisoned scratch.

**Exit:** temperature-only work is per timestep, dynamic coefficients remain at
their specified evaluation state, numerical checks pass and cost is measured.

## 9. P4: transform tables and cached finite-volume coefficients

**Files:** `src/fft/DistributedRealTransform.cxx`,
`src/fft/RealTransform.cxx`, associated headers, joint and heat operators.

### 9.1 Eigenvalue tables

- [ ] Store fixed axis eigenvalues `lambda_x(i)` and `lambda_y(j)` once.
- [ ] Preserve global mode offsets, basis, normalization and dimension conventions.
- [ ] Apply `1/[mass + scale*(lambda_x + lambda_y)]` from those tables.
- [ ] Consider full reciprocal-diagonal caching only after measuring its memory/
  arithmetic tradeoff; invalidate it when mass or scale changes.

### 9.2 Face/operator caches

- [ ] Cache coefficient halos and harmonic conductances per coefficient update.
- [ ] Refresh heat faces after conductivity updates; refresh joint frozen faces
  after each linearization.
- [ ] Use separate trial-residual and linearization caches.
- [ ] Reuse cached diagonals in inner Jacobi preconditioning.
- [ ] Exchange only changing iterate halos during repeated applications.
- [ ] Keep zero-mobility behavior and half-cell boundary terms exact.
- [ ] Preserve operand orientation and multiplication order initially where
  practical. Face-once storage or absorbing h^-2 factors can change rounding and
  must not be advertised as automatically byte-identical.

**Tests:** transform eigenpairs and round trips; odd/even dimensions; independent
dense FV/SPD checks; zero-mobility faces; boundary and slab-edge coefficients;
changed coefficients invalidate cache; successive line-search/linearize calls.

**Exit:** coefficient exchanges/faces are per update rather than per action,
operator tests pass, memory/time/call-count tradeoff documented.

## 10. P5: halo-only storage and fused block-Jacobian action

### 10.1 Remove full-slab padding

- [ ] Read interior cells directly from contiguous local input.
- [ ] Maintain received below/above rows only, with physical ends explicit.
- [ ] Preserve the single-row-slab case and no-periodic-wrap rule.
- [ ] Eliminate allocation/copying of `(local_ny+2)*nx` padded arrays per action.

### 10.2 Cache the block action at linearization

- [ ] Retain constant phase diffusion, local block coefficients, potential face
  conductances and necessary face-sensitivity weights.
- [ ] Prepare fixed differentiated-mobility contributions using generated
  derivatives and separate accepted-psi/increment differences.
- [ ] Apply all four blocks in one structured action.
- [ ] Pack phase/potential direction rows into a common neighbor exchange where
  useful; avoid separate exchanges of fixed mobility, accepted psi and frozen
  increments.
- [ ] Estimate persistent bytes/voxel before choosing a representation; do not
  assemble a generic dense block stencil without a memory/cost justification.
- [ ] Keep the old action as a comparison implementation until verification.

### 10.3 Optional communication overlap

Only after the blocking action passes:

1. Post receives/sends using a scoped/tag-safe protocol.
2. Compute interior rows.
3. Complete requests.
4. Compute slab-edge rows.

Measure MPI progress and available interior work. Small slabs may not hide
communication, so overlap is not an assumed benefit.

**Tests:** all four Jacobian blocks against independent oracle/finite differences;
boundary coefficient derivatives; zero mobility; uneven/single-row slabs;
accepted-potential precision; cache cannot be changed by trial residuals.

**Exit:** lower action message/copy count with preserved equations and precision
protections, validated across decomposition edge cases and representative SI
states. Report persistent memory as well as action time.

## 11. P6: heat warm start and convergence-ordering experiments

Retain the cold-start reference. For `T = ell + theta` and
`A_k theta = b = S + b_bc - A_k ell`, initialize:

```text
theta_0 = T_accepted - ell
r_0 = b - A_k theta_0
stop = atol + rtol * ||b||_V
```

Do not replace `||b||_V` with the warm-start residual norm. Accept on the same
true lifted-system residual as the reference, not a cheaper surrogate.

### Tasks

- [ ] Add an explicit, rank-consistent initial-guess policy.
- [ ] Derive seeds from accepted driver temperature in uninterrupted and
  restarted runs. Do not use hidden cached theta only in uninterrupted execution.
- [ ] After a successful heat candidate followed by driver rejection, seed the
  next attempt from accepted driver state, not the heat object's rejected state.
- [ ] Validate seed shape/finiteness collectively before communication.
- [ ] Preserve exact already-solved/zero-iteration behavior where applicable.
- [ ] Record policy in numerical metadata and make restart behavior explicit.

### Convergence-ordering experiment

The current heat loop preconditions the updated residual before testing its
recursive stopping candidate. Compare separately:

- Check recursive/true convergence first, saving the final transform when done.
- Precondition first and pack `r.r` with `r.z`, reducing synchronization but
  potentially retaining an unnecessary final transform.

Do not change true-residual acceptance or residual-replacement safeguards.
Choose from measured transform/reduction costs, not an assumption that fusion
always wins.

**Tests:** cold/warm endpoint comparison; unchanged true-residual tolerances;
constant-k zero-source; high contrast; latent sources; elongated grids;
single-row slabs; restart continuation; post-heat rejection followed by retry.

**Exit:** warm-start iteration savings exceed seed/operator overhead on the
selected workloads; no hidden-state restart dependency or weakened stopping scale.

## 12. P7: lower synchronization without weakening refusals

### 12.1 Schur PCG packed dots

- [ ] After residual update, form Jacobi z and local `r.r`/`r.z` together.
- [ ] Reduce those independent scalars in one packed reduction.
- [ ] Keep the separate `p.Ap` dependency and positivity/finiteness checks.
- [ ] Preserve current inner controls initially.
- [ ] Measure extra local work on terminating iterations against saved latency.

This can reduce a continuing inner iteration from three scalar reductions to
two; it does not remove global inner products.

### 12.2 Validation boundaries

- [ ] Validate invariant shapes/controls at construction or checked call entry.
- [ ] Keep checked public APIs; add private validated kernels rather than
  weakening their refusal contracts.
- [ ] Fuse output checks/norm/status only when failure ordering permits.
- [ ] Keep changing-state finite/positive checks before any collective that a
  locally failing rank might otherwise skip.
- [ ] Count success-path guard collectives and document every removed/merged one.

**Tests:** injected one-rank invalid vectors/states/controls under timeout;
split-communicator isolation; unchanged failure transaction; true residual,
positivity and finite checks remain effective.

**Exit:** lower measured synchronization count/time with no loss of collective
failure safety. MPI waiting reductions are not attributed solely to network cost.

## 13. P8: optional CGS2 orthogonalization for FGMRES

The current two-pass modified Gram-Schmidt requires `2*(j+1)+1` reductions at
Arnoldi index j. A full restart of m vectors uses `m*(m+2)` reductions for
orthogonalization/normalization: 960 at m=30. This does not imply production
usually completes a length-30 cycle.

### Tasks

- [ ] Introduce an explicit optional two-pass classical Gram-Schmidt policy.
- [ ] Pack all projections within each classical pass, update w, then perform
  the next pass and final norm. Approximately three reductions per Arnoldi step
  means 90 for a full m=30 cycle, excluding other solver work.
- [ ] Do not mechanically batch MGS dots: its intermediate updates are dependent.
- [ ] Retain current MGS as the reference and preserve true-residual verification,
  right-preconditioning semantics and variable-preconditioner support.
- [ ] Reuse projection/small dense workspace; keep rank decisions uniform.
- [ ] Record the algorithm policy in run/restart metadata as appropriate.

**Tests:** nonsymmetric/nonnormal and ill-conditioned systems; near-breakdown;
zero RHS; happy breakdown; variable preconditioning; several restarts;
orthogonality measurement; true-residual cap; joint SI residual-floor cases.

**Exit:** robustness and final accuracy established independently, total solve
cost improves on relevant workloads. A tenfold reduction in one call count is
not reported as a tenfold solver speedup.

## 14. P9: preconditioner and inexact-Newton experiments

This is a study with separate selectable changes, not one bundled replacement.

### 14.1 Expose and study inner accuracy

- [ ] Make current Schur cap 100 and rtol 1e-2 explicit experimental controls,
  retaining those defaults.
- [ ] Sweep a bounded predeclared set after P0 establishes actual inner costs.
- [ ] Compare total Newton wall time, outer iterations, cap hits and endpoint
  accuracy, not just cheaper individual preconditioner applications.
- [ ] Retain FGMRES for variable/inexact preconditioning.

### 14.2 Stronger positive Schur approximation

- [ ] Prototype geometric multigrid, optional established AMG, or a justified
  domain-decomposition alternative for the positive mass-plus-variable-diffusion
  approximation.
- [ ] Preserve disconnected zero-mobility regions and the positive mass term.
  Do not insert a mobility floor.
- [ ] Keep the actual nonsymmetric Jacobian unchanged; SPD assumptions apply
  only to the appropriate approximate inner problem.
- [ ] Measure setup/rebuild cost per Newton step, memory and solve cost.
- [ ] Do not add a mandatory dependency until a prototype demonstrates value.

### 14.3 Phase-block inversion

Measure `beta_phi ~ dt*M*lambda/h_min^2`. If phase diffusion is weak, replacing
the local phase inverse with another global solve may lose. If it grows under
refinement/larger dt, test a better phase inverse in block elimination.

### 14.4 Adaptive Newton forcing

- [ ] Define a bounded forcing policy for early versus late linear corrections.
- [ ] Keep the final separate phase/potential nonlinear thresholds unchanged.
- [ ] Retain Armijo and true linear residuals; log actual achieved tolerances.
- [ ] Freeze policy/parameters before acceptance measurement.
- [ ] Separate this experiment from a new preconditioner for attributable results.

**Exit:** lower total cost at equal final accuracy, retained difficult-case and
restart behavior, explicit numerical-policy identity. A blocked prototype is
reported as blocked, not completed.

## 15. P10: shared-core improvements, separate subpackages

### 15.1 Selective spectral derivatives and flux/source storage

**Files:** `include/alouette/models/Model.h`,
`src/time/StabilizedSemiImplicit.cxx`, model implementations/code generators.

Ignoring source transforms and extra integrator stages, the current work count is:

```text
transforms/stage = 4*f + (dim+1)*f_if_all_derivatives + dim*f_flux
```

For a three-field 2D derivative-taking pore model: 23 transforms with frozen T
and one flux field, or 25 with evolving T and two flux fields. These are counts,
not timings, and do not describe `JointTest6`.

- [ ] Add a dependency descriptor per field/component: gradient, Laplacian, flux,
  source and any explicitly frozen behavior.
- [ ] Default conservatively to current requests; first skip unneeded computation.
- [ ] Separately design sparse storage/accessors. Existing `FieldDerivatives`
  reference arrays and flux API assume dense layouts; shortening vectors alone
  breaks the contract.
- [ ] Unrequested derivative access must fail loudly, not return silent zeros.
- [ ] Count allocations/transforms per model; retain filter/source/stage timing.
- [ ] Verify 2D then 3D, all relevant flux and variable-mobility models, r2c/c2c,
  conservation and pinned compatibility archives.

### 15.2 Frozen fields and cross-step spectral caching

- [ ] Start with stage-local reuse, whose ownership is clear.
- [ ] Design explicit invalidation before caching across writable C++/NumPy
  access: update APIs, mutation guards or an explicit modified-state protocol.
- [ ] Do not assume removing a forward/inverse round trip is byte-identical;
  rounding/canonical spectral projection can change.
- [ ] Keep legacy archive behavior and test mutation, restore, dt/substep/source
  changes and frozen-field semantics.

### 15.3 Typed kernels and contiguous views

**Files:** runtime/Field internal kernels, generated and handwritten models,
spectral update/filter loops.

- [ ] Validate shape/memory access once and acquire lightweight pointers/views.
- [ ] Use directly compiled pointwise kernels and explicit x-fastest traversal.
- [ ] Compare flat contiguous loops and suitable typed Kokkos policies.
- [ ] Inspect vectorization reports and measure bandwidth/kernel throughput.
- [ ] Keep public backend-free boundaries where practical; avoid per-cell erased
  callback dispatch inside private kernels.
- [ ] Preserve finite guards and precision; do not use `-ffast-math`.

A `std::function` call once per Krylov action is not the same bottleneck as an
indirect call for every voxel. Profile the correct abstraction level.

### 15.4 Anderson history

**Files:** `src/core/Anderson.cxx` and associated header/tests.

- [ ] Replace discard/reallocate history with a true preallocated circular buffer.
- [ ] Preserve newest-first logical ordering, stagnation reset and singular fallback.
- [ ] Reuse small dense scratch; preserve summation order initially.
- [ ] Only then study one-triangle Gram assembly, parallel reductions and improved
  conditioning as separate numerical changes.
- [ ] Test poisoned scratch, wraparound/reset, dependent histories, global dots,
  high-contrast cells and no warmed-up slab allocations.

### 15.5 I/O, diagnostics and memory

- [ ] Measure diagnostics separately; make heavy morphology and lightweight
  budget/report cadences explicit.
- [ ] Prefer distributed reductions/output over routine global gathers.
- [ ] Retain ASCII VTK compatibility; prototype parallel HDF5/XDMF visualization
  if formatting/file-count cost justifies it.
- [ ] Verify actual readers, cell centering, global geometry and uneven layouts.
- [ ] Keep visualization independent from transactional restart.
- [ ] Do not add asynchronous MPI output without buffer ownership and MPI thread
  contracts; the current runtime is not a general threaded-MPI contract.
- [ ] Add memory estimates for Krylov/Anderson histories, FFT workspace, candidate
  fields and output staging. Profile dense laminate/MGIS storage and repacking
  before a separate compact-storage project.

**P10 exit:** each subpackage has its own numerical/performance report and
relevant regressions. Periodic/homogenization benefits are not attributed to the
boundary pore solver unless that solver actually uses the changed component.

## 16. P11: Newton predictors and timestep selection

Requires the equation-preserving campaign to close first. No automatic retries
or variable-history convention is authorized implicitly by this plan.

### 16.1 Predictor

- [ ] For fixed dt, test a predictor from previous accepted increments.
- [ ] Compute the existing zero-increment residual first and freeze the same
  phase/potential stopping thresholds from it.
- [ ] Do not redefine convergence using the predictor's smaller initial residual.
- [ ] Define predictor acceptance/fallback and include extra residual work in cost.
- [ ] Derive predictor state from recorded fields, or explicitly extend restart.

### 16.2 Fixed-dt study before adaptive dt

- [ ] Compare several fixed dt at the same final physical times, including later
  trajectory windows.
- [ ] Measure total runtime, Newton/FGMRES/Schur/heat work, displacement, area,
  circularity, width/height, fields, potential departure and budgets.
- [ ] Do not treat successful nonlinear convergence as temporal accuracy.
- [ ] Keep geometry, epsilon/h and physical parameters fixed.

### 16.3 Variable-step history design

The residual currently uses `(T_a-T_b)/dt`. The stored heat difference belongs to
a previous interval, while dt is the current step. Before adaptation, specify:

- Which physical interval each history represents.
- The intended denominator for each history term.
- Whether previous dt becomes state/checkpoint metadata.
- Rejected-step rollback and reproducible controller state.
- Whether this preserves or intentionally extends the audited schedule.

**Exit:** approved history/controller design and common-time convergence/cost
evidence. Do not implement adaptation by merely calling `set_dt()` automatically.

## 17. P12: conditional GPU, AMR and domain studies

### 17.1 GPU

Proceed only with hardware and measured remaining local-compute cost. A useful
joint-pore port needs device-resident state/candidates/Krylov basis, reductions,
generated physics, FV operators and a proven heat preconditioner. Host/device
copies must not remain inside ordinary iterations.

The boundary DCT/DST path is not replaced just by enabling periodic cuFFT.
Evaluate supported real-transform constructions or a separately validated
elliptic preconditioner. Preserve stream/MPI ordering and failure coordination.
A device-resident CH pilot proves architecture, not joint-pore acceleration.
Do not assume 32 CPU ranks should become 32 ranks sharing one GPU.

### 17.2 AMR

Treat as a new solver project after a spatial-error/cost study. Preserve
interface resolution, nonuniform face resistances, global heat solve,
consistent history transfer and an appropriate new preconditioner. Do not
truncate phase tails or freeze bulk cells using an arbitrary threshold.

### 17.3 Domain reduction

Symmetry, smaller boxes and moving windows require physical-equivalence and
boundary-sensitivity checks. A directory named "half" does not establish a
reflection symmetry. Keep changed-domain timings separate from same-problem
software speedups.

**Exit:** a separately approved feasibility/design report with accuracy and
hardware prerequisites; no automatic implementation/default promotion.

## 18. Verification and proposed new gates

### 18.1 Existing foundations

Retain `bc.joint_test6`, `bc.joint_test6_mpi_{2,3,4}`,
`bc.joint_test6_si_oracle`, `bc.conduction_operator`, distributed transform/
conduction checks, boundary checkpoint/Python checks and relevant periodic
`pore_migration.*` checks.

`tests/test_joint_pore.cxx` already compares production residuals to independent
dense FV, four Jacobian blocks to differences, endpoints to dense Newton, heat
to dense heat, raw rho to an independent mixture, plus failure/restart behavior.
Keep these independent anchors; optimized-versus-optimized comparison alone is
insufficient.

Do not quote historical suite totals as a current performance-candidate pass.
Run and archive the actual candidate's required suites after implementation.

### 18.2 New gate proposals

Names below are proposals, **not registered or passed tests**.

| Proposed gate | Required property |
|---|---|
| `perf.pore.plan_reuse` | Plan count independent of step count |
| `perf.pore.workspace_reuse` | No warmed-up slab allocations in specified inner loops |
| `perf.pore.scratch_poison` | Outputs fully written with NaN-prefilled scratch |
| `perf.pore.cache_lifecycle` | Correct initialization/restore/dt/coefficient invalidation |
| `perf.pore.trial_linearization_isolation` | Trial residual cannot change frozen Jv |
| `perf.pore.face_operator` | Cached face/boundary/inter-rank operator equivalence |
| `perf.pore.warm_heat` | Identical true-residual criterion, valid endpoint and restart seed |
| `perf.pore.post_heat_rejection` | Rejected heat candidate cannot affect retry |
| `perf.krylov.cgs2` | Difficult-system orthogonality and true-residual robustness |
| `perf.pore.policy_restart` | No hidden acceleration-state continuation dependency |

Use stable counters for structural checks. Keep noisy wall-time acceptance on a
dedicated quiet runner, not ordinary correctness CI. New MPI tests need the
repository's `mpi` label and timeout-backed one-rank failure checks.

### 18.3 Numerical comparisons

Freeze criteria in P0 before candidate results. Use:

- Same-path exact comparisons for storage/no-arithmetic contracts where justified.
- Independent existing tolerances for residual/Jacobian/dense endpoint tests.
- Full-field and physically relevant scalar comparisons at common physical time.
- Absolute potential errors and departure from local equilibrium, not only
  relative errors against its large equilibrium background.
- Absolute temperature error in kelvin, fluxes and budget errors.
- Agreed contour displacement/area/circularity/width-height metrics through the
  real reader.
- Absolute or radius-normalized displacement bounds near zero motion, where
  ordinary relative error is ill-conditioned.

Keep tolerances tied to conditioning and established discretization error.
Never enlarge a bound after seeing an optimized result to manufacture a pass.

## 19. Integration, evidence and completion

### 19.1 Change granularity

Use one reviewable change per mechanism: instrumentation; retained heat plans;
workspace reuse; temperature cache; face cache; fused action; warm start; packed
dots; optional orthogonalization; preconditioner/forcing studies. Do not combine
new numerical algorithms with storage changes and then attribute the result to
one of them.

For every package record:

1. Exact source/configuration identity and dependencies.
2. Mechanism and numerical-change class.
3. Allocation/transform/message/reduction counts before/after.
4. Component, whole-step and end-to-end timing with raw samples.
5. Iteration/residual/accuracy and memory results.
6. Failure/restart and compatibility outcomes.
7. Decision: promote, retain opt-in, reject or blocked, with the reason.

Amdahl's law governs whole-run gains. If, hypothetically, heat were 60% of step
time and its cost halved, the total speedup would be `1/(0.4+0.6/2) = 1.43`,
not 2. This is an illustration, not an Alouette speed prediction.

### 19.2 Execution checks

Implementation/build/test execution is future work. Once resource scheduling
permits it:

- Configure/build separate matched baseline/candidate trees through the supported
  native environment; keep coupling and native environments separate.
- Run focused tests first, then the relevant full default suite. Shared MGIS
  changes require its separate variant; do not quote an unexecuted MGIS pass.
- Reconfigure after CMake changes; preserve warnings and Doxygen cleanliness.
- Verify downstream frozen-ABI compatibility when shared public/core changes
  require it, without building/running SLOTH.
- Archive commands, logs and hashes; performance reports must remain reproducible.

### 19.3 Completion criteria

- [ ] P0 baseline/protocol is complete and reproducible.
- [ ] Each promoted P1-P7 change has structural, numerical, rollback/restart and
  measured performance evidence at its exact source state.
- [ ] Any selected P8-P9 policies are explicitly gated and separately reported.
- [ ] P10 subpackages are reported independently by affected workflow.
- [ ] No change weakens physical/numerical identity or silently changes defaults.
- [ ] End-to-end gains are distinguished from kernel gains and setup savings.
- [ ] Unimplemented P11/P12 studies and hardware/physical-validation gaps remain
  explicitly open.

## 20. Next concrete action

**Start with P0, not a solver replacement.** Capture the actual working-tree
implementation and freeze production-relevant startup/later-time fixtures. Add
optional timers/counters, including heat and inner-Schur iterations, then collect
the baseline only when the current calculation no longer competes for resources.

The first implementation slice after that is persistent heat plans with unchanged
cold-start arithmetic, followed by reusable storage and temperature-only caches.
There is no promised aggregate speedup until the measurements exist.

## 21. Implementation progress (2026-11-17)

**P0, P1 and P2 are implemented in the `perf/pore-core-2026-11-17` worktree.**
The worktree was populated from the main worktree's tracked diff and untracked
joint sources; it is not HEAD alone. Evidence:
[`evidence/performance_2026-11-17/P0_P1_REPORT.md`](evidence/performance_2026-11-17/P0_P1_REPORT.md)
and [`evidence/performance_2026-11-17/P2_REPORT.md`](evidence/performance_2026-11-17/P2_REPORT.md).

### P0 delivered

- `FlexibleGmresStats` (optional local counters) and the existing call sites
  remain source-compatible.
- `JointPoreStats` for residual/Jacobian/preconditioner/Schur/halo counts.
- `BoundaryPoreProfile` with cumulative region times and counters, committed
  only with an accepted step.
- CLI `--profile 0|1` per-step breakdown and cumulative summary; default off.
- `tests/test_joint_pore.cxx` checks the profile and the one-time heat setup.

### P1 delivered

- One persistent `thermal::BoundaryConduction` per `JointTest6` driver, built
  once from the fixed grid/faces. The heat solve still starts from zero
  correction; this is not a warm start.
- `LaggedV1` is unchanged and still constructs its heat solver per step.
- A failed heat solve cannot seed the next solve from a rejected candidate.

### P2 delivered

- `FlexibleGmresWorkspace`: reusable Arnoldi/preconditioned basis, Hessenberg
  matrix, Givens data and work vectors. The existing API remains
  source-compatible; a null workspace owns a local one.
- `BoundaryPoreSolver` owns one workspace and reuses it across Newton
  corrections and timesteps.
- `JointPoreOperator` reuses padding, diffusion, coefficient and residual
  scratch; `diffusion` writes caller-owned output vectors.
- The accepted/history commit copies into existing `Field` storage with
  `std::copy_n` rather than allocating new fields. Public `snapshot()` remains
  a deep copy.

### P3 delivered

- The test6 codegen emits `TemperatureData { T, rv, eq }`,
  `temperature_data(T, model)`, a cached evaluator taking that struct, and a
  compatibility wrapper for the existing `evaluate(..., T, ...)`.
- `JointPoreOperator` precomputes one `TemperatureData` per cell from the
  accepted joint temperature and uses it in the constructor, `evaluate`,
  `residual` and `linearize`.
- The reservoir-budget loop shares one `TemperatureData` per cell between the
  new and old coefficient evaluations.
- The generated expressions, clamps, complement identity and potential
  splitting are unchanged.

### P4a delivered

- `DistributedRealTransform` precomputes `lambda_x_` for this rank's global
  column block and `lambda_y_` for every global row in the constructor.
- `divide_diagonal` reads the tables instead of evaluating `real_eigenvalue`
  per coefficient. The global mode offset is still applied, once, at
  construction; the division expression and order are unchanged.
- The coefficient-halo/face caches (P4b) are not implemented.

### P4b delivered

- `JointPoreOperator` caches the padded halo of the linearization mobility
  `m` in `cached_m_padded`/`cached_m_valid`.
- `linearize` invalidates the cache, recomputes `m`, pads it once and marks it
  valid; `diffusion` uses the cache only when its coefficient argument is that
  same `m`.
- `BoundaryConduction` caches the padded heat conductivity in `k_padded_`,
  invalidated by `set_conductivity`; the conductivity halo is exchanged once
  per conductivity update rather than once per PCG iteration.
- `JointPoreOperator` caches the harmonic x/y face conductances of `m` in
  `face_x_m`/`face_y_m`, computed once in `linearize`. `face_y_m` carries one
  extra row for the above-face of the last local row, which reads the above
  halo; the MPI tests caught the missing entry in the first revision.
- The trial mobility, constant phase mobility and differentiated mobility
  still pad normally. A trial-mobility cache is deliberately not implemented:
  the trial state changes at every residual and line-search candidate.

### P5 delivered (first slice)

- `JointPoreOperator` caches the constant phase-mobility halo
  (`cached_ml_padded`/`cached_ml_valid`).
- `pad_two` exchanges the phase and potential direction halos in one message
  per direction (`2*nx` doubles) instead of two separate exchanges.
- `diffusion` accepts an optional pre-padded iterate; `jacobian` pads the two
  directions once and reuses them for the phase and potential diffusion calls.
- The four block equations, the differentiated-mobility path, the boundary
  closures and the harmonic faces are unchanged.

### P5 delivered (second slice)

- `pad_three` exchanges the phase direction, potential direction and
  differentiated mobility in one `3*nx` message per direction.
- `linearize` freezes the accepted-potential and Newton-increment halos with
  one `pad_two`; residual calls invalidate only the increment halo.
- The constant phase mobility's harmonic faces are cached once
  (`ensure_ml_faces`), like the linearization-mobility faces.
- `fused_block_action` applies all four Jacobian flux blocks in one structured
  loop while preserving each block's original face order.
- Evidence: [`evidence/performance_2026-11-17/P5B_REPORT.md`](evidence/performance_2026-11-17/P5B_REPORT.md).

### P5 completed (halo-only storage)

- `PaddedVec` stores a local-slab pointer plus only the two received y-halo
  rows; `pad`, `pad_two` and `pad_three` exchange halo rows only.
- Hot `diffusion` and `fused_block_action` loops use row pointers and select
  interior vs halo by local row (`j>0`, `j+1<local_ny`); physical ends still
  use the global row. MPI single-row/slab-edge tests pin the corrected edge
  condition.
- Evidence: [`evidence/performance_2026-11-17/P5C_REPORT.md`](evidence/performance_2026-11-17/P5C_REPORT.md).

### P9 delivered (controls; spectral prototype rejected)

- Schur cap/rtol are validated, rank-checked opt-in controls with audited
  defaults; CLI/checkpoint/Python carry them.
- The opt-in spectral Schur preconditioner was prototyped, found non-robust
  (inner cap hits and a production-size FGMRES cap exhaustion), and is explicitly
  rejected; `Jacobi` remains the only default. Evidence:
  [`evidence/performance_2026-11-17/P9A_REPORT.md`](evidence/performance_2026-11-17/P9A_REPORT.md)
  and [`evidence/performance_2026-11-17/P9B_REPORT.md`](evidence/performance_2026-11-17/P9B_REPORT.md).
- All wall-clock numbers from the loaded-host window are marked
  load-contaminated; rerun before quoting speedups.

### P7 delivered (second slice: heat PCG packed reductions)

- `BoundaryConduction::solve` now packs the independent V-weighted `r·r` and
  `r·z` into one two-element `MPI_Allreduce` per continuing heat PCG iteration.
- `p·Ap`, positivity, true-residual acceptance and residual-replacement behavior
  are unchanged; FGMRES MGS dots are deliberately left for P8.
- Evidence: [`evidence/performance_2026-11-17/P7B_REPORT.md`](evidence/performance_2026-11-17/P7B_REPORT.md).

### P7 delivered (first slice)

- `Impl::dot2` packs two independent inner products into one two-element
  `MPI_Allreduce`.
- The inner Schur PCG forms `z=r/diagonal`, then reduces `r.r` and `r.z`
  together; `p.Ap`, stopping tests, cap, tolerances and outer true-residual
  checks are unchanged.
- Evidence: [`evidence/performance_2026-11-17/P7_REPORT.md`](evidence/performance_2026-11-17/P7_REPORT.md).

### Verification recorded

- `bc.joint_test6` serial, `bc.joint_test6_mpi_2/3/4`,
  `bc.joint_test6_si_oracle` and `pore_migration.test6_terms`: PASS.
- Focused `bc.*` suite: **32/32 PASS** (49.60 s on the P2 build; 58.61 s on
  the P4a build; 59.30 s on the P4b halo build; 49.21 s on the P3 build;
  46.22 s on the P4b face-cache build).
- The FGMRES workspace-reuse test passes: the same workspace twice is
  deterministic and matches a fresh solve.
- Repeated P2 smoke runs produce identical diagnostics and final `.vti`; the
  P2 final `.vti` is byte-identical to the unmodified main-worktree binary
  (SHA-256 `b7a67fc1a712940886bad2360985282be45ce3304eec1b550e2c81f834030f9e`).
- Residual diagnostics (`phi_res`, `psi_res`, `potential_budget`) differ at
  small absolute magnitudes (relative ~1e-7 on near-zero smoke quantities).
  The initial compiler-inlining/contraction explanation was unproven; the
  follow-up residual audit establishes contraction sensitivity for the current
  operator versus baseline, not a separate historical P2 bisect.
- P4a's final smoke `.vti` is byte-identical to the baseline and its
  diagnostics are byte-identical to the P2 build.
- P4b's final smoke `.vti` is byte-identical to the baseline, repeated runs
  are identical, and the smoke joint halo-exchange counter dropped from 632 to
  390 over two steps. The face-cache residual diagnostics differ from P2 at
  roundoff level (same class as the P2 storage refactor), while the fields are
  byte-identical. The heat-conductivity halo is cached too; the heat cache is
  verified by the byte-identical fields and the `bc.*` suite (no separate
  heat-halo counter yet).
- P3's final smoke `.vti` is byte-identical to the baseline and its
  diagnostics are byte-identical to P2.
- The first P5 slice's final smoke `.vti` is byte-identical to the baseline,
  its diagnostics are byte-identical to the face-cache build, and the smoke
  joint halo-exchange counter dropped from 390 to 338 over two steps.
- The second P5 slice keeps the smoke `.vti` byte-identical to the baseline,
  moves only near-zero residual/budget diagnostics, and drops the smoke halo
  counter from 338 to 242.
- The first P7 slice keeps the smoke `.vti` byte-identical to the baseline and
  its diagnostics byte-identical to the second P5 slice; a 50-step long-case
  pilot median is 0.458325 s versus the baseline pilots 0.5726-0.5800 s.
- Full P5 keeps the smoke `.vti` and diagnostics byte-identical to the prior
  slices. Long-case pilots: 0.438466 s median at 50 steps and **0.456531 s at
  200 steps**, versus baseline 0.607531 s at 200 steps (**1.331x**, 24.9% less
  step time).
- The smoke profile demonstrates the instrumentation; it is not a
  production-size timing result and no speedup is claimed.

### Long-case pilot (measured 2026-11-17)

The exact baseline binary (`55c7e3a...`, the one that completed the 10,000-step
half-x run) and the candidate were run on the same 200x2400 geometry, 32 ranks
x 1 thread, `dt=1e-8`, `--prepare-heat 1`, `--newton-atol 1e-16`, no snapshots.

| Pilot | Baseline median | Candidate median | Speedup |
|---|---:|---:|---:|
| 50 steps, two pairs | 0.573708 s | 0.458830 s | 1.250x |
| 200 steps | 0.607531 s | 0.482865 s | 1.258x |
| 50 steps, full P5 | 0.576281 s | 0.438466 s | 1.306x |
| 200 steps, full P5 | 0.607531 s | 0.456531 s | **1.331x** |
| 200 steps, quiet rerun, baseline A/B combined | 0.660844 s | 0.497799 s | **1.328x** |

At the 200-step endpoint centroid, displacement, area, pore weight and heat
balance agree to printed precision; latent heat differs by about 2.1e-19.
Full fields are not identical: max phi difference is 1.28342e-13, max T
difference 2.27374e-13 K. The
[residual audit](evidence/performance_2026-11-17/RESIDUAL_AUDIT.md) establishes
contraction-sensitive same-input operator differences, exact agreement when
contraction is disabled, and cross-acceptance of both Newton solutions from
the completed baseline's late-time checkpoint under the original tolerances.
The candidate profile attributes 75% of the remaining step to
FGMRES/Schur and 10% to heat: the inner Schur solve is the next target (P9),
not further heat-plan work. Full record:
[`evidence/performance_2026-11-17/LONG_CASE_PILOT.md`](evidence/performance_2026-11-17/LONG_CASE_PILOT.md).

The subsequent [10,000-step comparison](evidence/performance_2026-11-17/FULL_CASE_C082C45_VALIDATION.md)
used the rebuilt heat-packed candidate with the default solver policies.
Both runs completed; elapsed times were 6978.47 s and 4412.41 s (1.582×).
The baseline saw more host contention, so the ratio is not a matched-load
speedup. All seven final checkpoint fields agreed to within 8.24e-13 relative
to their respective baseline field maxima. No physical-validation claim is made.
The full regression retry passed: 277/277 default and 289/289 MGIS, with
four serial jobs, one MPI test at a time, and benchmark pinning disabled.

### Still open

Production-size profiling, a matched-load full-case comparison with the rebuilt
heat-packed binary, P6, the rest of P7, further P8 stress tests, P9–P12,
large-rank/multi-node runs and physical validation remain open.
The CGS2 pilot shows no clear wall-time advantage;
keep MGS as the default. The P9
spectral-Schur prototype is rejected on robustness grounds; do not spend more
time on constant-coefficient spectral Schur unless a new preconditioner design is
proposed.
