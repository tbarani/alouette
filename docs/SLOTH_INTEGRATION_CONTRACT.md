# SLOTH integration development contract

**Status: Signed off for fixed-mesh Host coupling (2026-12-28); Device/GPU qualification remains separate.** This
document specifies deliverables and acceptance tests, not hardware
qualification. See [Host verification](SLOTH_HOST_VERIFICATION.md) for the
build-tree, installed-package and downstream checks. P0 makes the in-process backend
usable without duplicating numerical work. P1 makes it easier to extend and
scale. The identifiers below are work items, not API names.

## Ownership and compatibility

SLOTH owns the FE mesh, FE-to-grid transfer, macro time step, coupling order,
acceptance or rejection, and output. Alouette owns distributed FFT layouts,
spectral operators, equation assembly, micro integration and homogenization.
An Alouette solve must not implicitly accept a SLOTH macro step.

Keep three independently usable entry points:

1. **Numerics:** distributed transforms and operators without a model.
2. **Physics:** assembled equations and persistent cells without a run file.
3. **Application:** `Problem`, `Coupling` and `alouette run`, built on the
   same numerics and physics. Embedding must not require this driver.

The boundary is the installed C++20 `alouette::core` target. No MFEM or
SLOTH dependency in Alouette, private headers in consumers, mandatory FFTW,
new C ABI or offline process. Preserve existing owning APIs and the default
Host path. Extend existing abstractions before introducing parallel ones.

## Baseline to preserve

The SLOTH adapters in `kernel/src/FFT/AlouetteSpectralBackend.cpp` and
`kernel/src/Multiscale/AlouetteThermalRvePool.cpp` consume the inner v1
`model.equationSystem` object via `equationSystemFromJson`, `resolve` and
`assembleSpectral`. This is distinct from JIT physics and a full CLI input.

- `equation_system_json`: bind primary variables to evolved fields and
  auxiliaries to frozen inputs **by name and role**, never by declaration
  order. Export only evolved fields. An absent energy functional is not a
  non-finite solution.
- `micro_equation_system_json`: one evolved phase and optional uniform input
  `T` per RVE. Hold `T` fixed over micro substeps. The equation runs in
  micro time, independently of the macro-to-micro clock law.
- Keep SLOTH coefficient callbacks, native models and plugins usable. Do not
  require conversion of arbitrary constitutive laws to JSON.

## P0 — embedding essentials

### FFT-1: reusable spectral operators

Expose gradient, divergence, Laplacian and the solver's two-thirds filter
through the public FFT layer. Reuse an existing compatible plan and workspace.
Specify physical lengths, global mode offsets, normalization, Nyquist handling,
filter selection and aliasing rules. A read-only input must survive a transform
even when the vendor backend overwrites its working buffer.

`SpectralOperators` borrows a live, unmoved `FieldFft`. Serialize access,
keep the communicator alive and enter each operation on all owning ranks.
Reject a moved-from plan collectively before any transform. Supply three
components even in 2D: divergence validates the z layout but ignores its values.

**Accept when:** analytic periodic modes on odd and even grids, constants,
Nyquist modes and both sides of the cutoff pass for R2C and C2C on one and
multiple ranks. Check the discrete gradient/divergence adjoint identity.
Repeated evaluations after setup create no additional plan. SLOTH can remove
`filtered_mode_23`, `compute_spectral_gradient_slab` and its diagnostic-only
FFT plan without changing grand-potential fluxes or variational energy.

### FIELD-1: borrowed fields and explicit transfers

Let an embedding caller bind compatible local buffers to named evolved fields
and read-only inputs. Describe extents, offsets, strides, scalar type,
residency, access mode, lifetime and synchronization. Validate before
execution. Incompatible layouts must fail or use an explicitly requested
staging path. Report copies and bytes staged; do not imply that FE projection
or FFT transposes disappear.

`FieldState::binding(name)` returns a descriptor by value. It retains any
supplied lifetime token, not a copy of the data. Keep unpinned buffers alive
until all aliases are released. Rebind between steps only, preserving the
local shape and global offsets. Do not write through frozen inputs.

**Accept when:** an installed client advances compatible Host buffers without
an extra full-field import/export copy. Frozen buffers remain unchanged.
Rebinding between steps updates the next solve. Reject duplicate, missing,
wrong-role and incompatible bindings collectively. Compare borrowed and owned
results with `T` in slot zero and evolved `c` in a later slot. For uniform
data and explicit reaction `r*(T-c)`, verify `c_next = c + dt*r*(T-c)`.
Test `energyPolicy: none` separately from a declared diagnostic energy.

### RVE-1: persistent trials and rollback

Extend the existing spectral trial and cell machinery so a caller can prepare
once, checkpoint accepted state, advance and homogenize a trial, then accept
or discard it. A retry starts from the same accepted state with possibly
different temperature and step size. Cover fields, micro time, integrator
history, material history, effective properties and any cache or warm start
that affects the result. A failed trial must remain discardable.

For `ThermalRve`:

- `beginTrial(0)` starts a property-only trial. Set frozen inputs and
  conductivities as needed, then call `homogenize(tau, 0)`. Do not set
  substeps or call `advance`. Acceptance publishes properties without
  evolving fields, changing integrator history or advancing micro time.
- Inspect `trialState()` read-only. `setTrialTemperature` accepts a frozen
  model input, returns false for an absent field and rejects an evolved
  field. A new trial, input change, advance or failed operation invalidates
  pending results. Never use a previous convergence flag to accept a trial.
  Discard failed trials. Read committed values via the accepted accessors.
- Within a transaction, schedule homogenization by accepted step, not
  Picard sweep. Reevaluate every sweep on scheduled steps. An intentional
  skip reports `skipped` and carries forward the accepted tensor; an explicit
  conductivity override forces evaluation even off cadence. Rejection does
  not consume a step. SLOTH retains its own clock and scheduling policy.

**Accept when:** rejecting after successful homogenization and retrying
matches a clean run at the retry inputs, including the next accepted step.
Repeat for an injected local failure, an unchanged conductivity and a changed
one. Verify homogeneous and laminate conductivity analytically. Count plan
creation: no rebuild for a temperature-only update on an unchanged grid.
Require communicator isolation below from the first implementation.

## P1 — extensibility and scale

### MPI-1: explicit execution context

Make communicator ownership, lifetime and collective scope explicit across
models, plans, diagnostics and cells. Do not rely on the default no-op
`Model::setMpiComm` for collective models. Preserve caller-owned MPI and
Kokkos lifetimes. P1 standardizes the interface; isolation is already required
for P0 correctness.

**Accept when:** disjoint subcommunicators run different problems; ranks
with unequal or zero local RVEs make independent `MPI_COMM_SELF` calls.
Inject a failure on one rank. Coordinate it on the owning communicator before
the next collective, then let SLOTH propagate failure at its macro boundary.
No world collective inside a local RVE, hang or premature finalization.
Exercise a non-finite time on just one rank and inconsistent cadence before
the run/skip branch. Require coordinated failure, not a timeout.

### TENSOR-1: typed homogenization results

Expose full conductivity and stiffness tensors, convergence, residual and
iterations directly, without parsing `SolveReport` metric names. Specify
component order, shear convention, flux sign, dimensional reduction and
units relative to inputs. Distinguish an effective secant from a consistent
tangent; report unsupported tangents explicitly. Keep existing metrics.

**Accept when:** compare every supported tensor column with independent
unit-load solves, including off-diagonal entries and a rotated material.
Check available tangents against perturbations from the same accepted state.
Failed solves must not publish stale tensors as converged.

### BATCH-1: batched independent RVEs

After RVE-1 and MPI-1, group compatible grids and execution spaces. Share
immutable plans or workspaces where safe, never mutable physical history.
Preserve global point identity, heterogeneous temperatures, per-point status,
rollback and deterministic initialization across partitions.

`ThermalRveBatch` is opt-in, sequential and rank-local. Borrowed states
use singleton groups. Only read-only inputs may overlap across points;
reject even partial overlap involving a writable current or history field
at registration and after rebinding, before publication. Keep `discard()`
available for recovery. Use separate groups or scalar execution for
different micro intervals. Grouping alone does not imply FFT fusion or speedup.

**Accept when:** compare scalar and batched trajectories for empty, singleton,
partial and full batches, including one failed point and a retry. Record setup
time, steady-state time per RVE, peak memory, plan counts and staged bytes
against the scalar baseline on identical inputs. Do not change the default
path without measured benefit and numerical parity.

## Delivery and sign-off

Start FFT-1 and FIELD-1 independently. Prove RVE-1 on the owning Host path,
then repeat with borrowed buffers. Develop TENSOR-1 against the persistent
cell before optimizing batches. For each item:

1. **Alouette** supplies a public-header example, negative tests and an
   installed-package consumer. Check 2D first, then 3D; use one and multiple
   MPI ranks. Record numerical tolerances and their independent references.
2. **SLOTH** replaces the corresponding adapter work and runs the affected
   downstream checks against that installation. From a configured SLOTH
   build with the test executables built:

   ```sh
   OMP_NUM_THREADS=1 ctest --output-on-failure --no-tests=error \
     -R '^(Unit\.(FFTRuntime|FFTReviewChecks|ThermalRvePool)\.np|FFT2DCoupledCHHeat|FFT[23]DMultiscaleThermalFE2)'
   ```

   Confirm the equation-specific cases were compiled, not skipped by a
   missing `Runtime.h`. Add targeted cases for new guarantees; the baseline
   suite alone does not establish copy counts, scaling or device support.
3. **Both sides** record revisions, build options, execution space, ranks,
   commands, results and remaining exclusions. Mark an item complete only
   after both sides pass. Qualify Device paths separately on actual hardware;
   Host success is not GPU evidence.

## Host sign-off record (2026-12-28)

Signed off for fixed-mesh Host coupling against installed Alouette `8893c2c`
(`feat/composable-equations`, no tracked edits) and SLOTH `0b9b8e3` (`fft`),
built in `Release`, C++20, Host, Open MPI 4.1.8, `SLOTH_USE_ALOUETTE=ON`,
`OMP_NUM_THREADS=1`, `OMP_PROC_BIND=false`.

| Item | Status | Alouette & SLOTH evidence |
|---|---|---|
| `FFT-1` | Signed off (Host) | Alouette `sloth_fft` (`18/18` installed consumers); SLOTH removed `filtered_mode_23`, `compute_spectral_gradient_slab` and `aux_fft_`, with GDB plan-count check at `d3c9832` (26 factory calls, 26 non-move `FieldFft` constructions, 48 `SpectralOperators::gradient` calls per rank at np1 and np2). |
| `FIELD-1` | Signed off (Host) | Alouette `sloth_field` (0 staged copies/bytes on 1, 2 and 4 ranks); SLOTH `Unit_FFTReviewChecks` covers frozen aliases, rebinding, ABM retry and absent vs non-finite energy. |
| `RVE-1` | Signed off (Host) | Alouette `sloth_rve`; SLOTH `Unit_ThermalRvePool`, 2D/3D `FFT*MultiscaleThermalFE2` (3D rejection/retry parity for owning and borrowed modes) and heterogeneous 3D `[sloth-rve-benchmark]` at 16³ (np1) and 24³ (np8). `transactional_trials` and `transactional_borrowed_fields` remain opt-in (`false` default). |
| `MPI-1` | Signed off (Host) | Alouette `embedding.field_split_mpi` and `test_problems_coupling` MPI rollback; SLOTH empty-rank, one-rank failure coordination and 2D/3D MPI extrema checks (`1cee322`, `0b9b8e3`). |
| `TENSOR-1` | Signed off (Host) | Alouette `sloth_tensor`; SLOTH `Unit_FFTRuntime` (`test_TypedTensors.cpp`) thermal/mechanical column parity (`2e-9` comparison, `1e-12` solver tolerance; mechanics secants are not labeled consistent tangents). |
| `BATCH-1` | Signed off (Host, scalar default) | Alouette `sloth_batch` (0 max diff vs `1e-12` limit; faster in 4/11 2D and 5/11 3D runs). Per contract policy, SLOTH keeps scalar pool execution with no production batching switch. |

**Verification boundary:** Alouette's installed consumer suite passed `18/18`.
SLOTH's focused `FFT|ThermalRvePool` run passed `30/30` at `0b9b8e3`. The full
SLOTH Host regression passed `332/332` cumulatively at `955f858` (with 3D pool
edits) prior to the test-only commits `1cee322` and `0b9b8e3`.

**Exclusions:** Device/GPU qualification, stateful RVE migration across macro
mesh changes, MGIS migration, and interpolation/threading/scaling work remain
outside this sign-off. Legacy non-transactional paths remain for native models
(e.g., `spinodal_ch`) and unmatched homogenization options. See
[SLOTH_HOST_VERIFICATION.md](SLOTH_HOST_VERIFICATION.md) and SLOTH's
`doc/ALOUETTE_MIGRATION_PLAN.md` for full command lines, tolerances and
measurements.
