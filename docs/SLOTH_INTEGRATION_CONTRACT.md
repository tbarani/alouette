# SLOTH integration development contract

**Status: proposed.** This document specifies deliverables and acceptance tests,
not shipped APIs or hardware qualification. P0 makes the in-process backend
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
     -R '^(Unit\.(FFTRuntime|FFTReviewChecks|ThermalRvePool)\.np|FFT2D(CoupledCHHeat|MultiscaleThermalFE2))'
   ```

   Confirm the equation-specific cases were compiled, not skipped by a
   missing `Runtime.h`. Add targeted cases for new guarantees; the baseline
   suite alone does not establish copy counts, scaling or device support.
3. **Both sides** record revisions, build options, execution space, ranks,
   commands, results and remaining exclusions. Mark an item complete only
   after both sides pass. Qualify Device paths separately on actual hardware;
   Host success is not GPU evidence.
