# Compiled physics and numerical restart identity (2026-11-13)

## Scope and contract

This implements three slices of backlog item 1 in the usability/performance/GPU audit:
**generated free-energy models**, CLI declaration validation, optional Python
declaration validation, transactional checkpoint coefficient identity, explicit
numerical-restart metadata/policies, and built-in handwritten-model identity.
It does not change any numerical kernel or the frozen C ABI header. The added
C++ virtual changes the C++ class ABI: rebuild all C++ consumers and bindings.

Both generator paths embed the declaration in the actual generated class, so
direct C++ construction and registry construction have the same identity. Nothing
re-reads a source-tree declaration to determine what an existing binary contains.

`canonical_physics_definition` parses JSON, sorts object keys, preserves array
order, normalizes numbers to finite binary64 (including signed zero), and removes
**only top-level** `grid`, `initial_condition`, `notes`, and `description`. Every
other key is retained, including source terms, field layout, stabilization,
reference splits, and unknown keys. Nested annotations are retained conservatively.
This is declaration identity, not symbolic algebraic equivalence: changes to an
expression's spelling or explicit/implicit defaults may require rebuilding even
when the resulting mathematics would be equivalent.

The diagnostic `alouette-physics-v1:fnv1a64:…` fingerprint is deterministic but
**not cryptographic**. Runtime validation and restart compare the **entire
canonical definition**, never hashes alone, so a hash collision cannot authorize
a mismatched declaration. It identifies declarations, not compiler versions or
generator implementation revisions.

## User-facing behavior

- `phase_field_run --model …` compares the supplied declaration with the compiled
  class before creating the grid, solver, or output. A mismatch explains that
  changing physics requires rebuilding. Validation failures are coordinated over
  the runtime communicator. Successful runs print their compiled fingerprint.
- Python `Model("spinodal_ch")` retains name-only construction: this explicitly
  selects compiled coefficients, with no implied source-file validation.
- Python `Model("spinodal_ch", declaration=spec)` accepts a dict or JSON text,
  and refuses mismatched physics before returning the model. It is local,
  like model construction generally; SPMD callers must coordinate any rank-local
  construction failures before constructing solvers.
- `model.physics_definition()` (canonical JSON in Python) and
  `model.physics_fingerprint()` expose the resolved compiled definition.

## Checkpoint policy

New checkpoints use HDF5 **format 4**, retaining existing geometry/time/field
metadata and adding `physics_definition`. Built-in models always supply and
expect the canonical definition. A differing or missing definition is refused
inside `read_checkpoint`, before reading datasets or mutating fields/clock. An
identity mismatch on just one rank is coordinated before collective dataset I/O.

HDF5 formats 2 and 3 remain readable by the low-level API with an explicit empty
`expected_physics` (the backwards-compatible default), but built-in solvers
**refuse missing physical identity**. Format 3 has physical identity, but requires
explicit acknowledgement of its unavailable numerical metadata (below). There is
no automatic physical-identity backfill from model name and no CLI/Python bypass
of physical identity. Low-level callers that opt out are responsible for
independently establishing provenance before migration. Old builds do not read
format 4.

The first two slices left handwritten models with an empty identity. The third
slice below closes that gap for ThermalPhaseField, FissionGas and PoreMigration.
Custom models which do not override `physics_definition()` still explicitly record
unverified physics; they retain only name/shape physical checks.

## Handwritten-model identity (third slice)

These models serialize their actual immutable runtime parameters to canonical JSON,
including an explicit formulation identifier and field semantics. The existing
format-4 attribute and full-definition comparison apply unchanged; no format bump
or hash-only acceptance is needed. Python inherits the existing identity queries.

- **ThermalPhaseField**: all nine coefficients, fields `(phi,H)`, and
  `thermal_enthalpy_fixed_T_flux_v1` identify the negative-latent enthalpy,
  fixed-temperature relaxation and flux-divergence implementation. Non-finite
  coefficients refuse the query instead of silently serializing JSON `null`.
- **FissionGas**: phase count, ordered interaction table, both species' four
  thermodynamic coefficients, scalar barrier, kappa, mobility, stabilization,
  atomic volume, physical/reference diffusivities and both production rates.
  `fission_gas_inventory_flux_scalar_barrier_v1` pins the scalar-barrier and
  inventory-flux formulation and bubble/grains/gas/vacancy field ordering.
  An arbitrary `manufactured_source` callback **refuses checkpoint save/load**:
  neither its address nor its type name establishes reproducible source identity.
  Callback-based stepping remains available; callback serialization is not added.
- **PoreMigration**: all runtime coefficients and the resolved reference splits,
  `pore_rho_full_chain_rule_continuum_rates_v1`, explicit clamp policy, and
  frozen/periodic-conduction/affine temperature semantics. Initial-profile-only
  `temp_ref` and `grad_temp` are excluded because checkpoint fields replace those
  profiles. A negative automatic-split sentinel and its equal explicit resolved
  value identify the same update. Other coefficients are conservatively retained
  even if inactive in the selected mode; split/stabilization changes have no
  physical-identity override in this slice.

An affine pore identity requires `set_geometry()` before save/load (not before
solver construction). It includes **global** `origin_y`, `dy` and `ly` under
`affine_geometry`, plus the imposed gradient and field-1 meaning `T_periodic`.
It excludes rank-local `local_y0`/`ny`: those belong to the partition, not the
physical coordinate map. Thus changing MPI rank count does not change identity;
changing the physical origin/spacing/period or held gradient does.

Identity-query errors are coordinated at solver save/load before any HDF5 call.
Save also compares the **full canonical definition across ranks** before writing
global metadata. A last-rank-only coefficient change cannot create an apparently
verified checkpoint containing a different rank's physics. The geometry setter's
existing caller contract remains: identity does not validate rank-local geometry
against the solver grid or certify a physically valid state.

Existing handwritten checkpoints with an empty physical identity now **refuse**
solver restart, even if numerical legacy permissions are supplied. As with legacy
generated checkpoints, independently verified migration/inspection is possible
through the explicit low-level empty-expected-physics API; there is no automatic
backfill or permissive solver bypass.

Formulation identifiers are maintained compatibility versions, **not source-code
hashes or proofs of scientific correctness**. Changes to equations, generated
fission-gas thermodynamics/interpolation, clamp/field semantics or affine mapping
must deliberately revise the affected formulation identifier. No PDE kernel or
numerical codegen changes are part of this slice. Edits to pore model files occur
only in the isolated audit worktree, not in the user's main pore working tree.

## Numerical restart metadata (second slice)

Format 4 adds `integration_version`, currently **1**, followed by attributes
`integration_scheme`, `integration_filter`, `integration_dt`,
`integration_substeps`, `integration_predictor_order`,
`integration_corrector_order`, `integration_corrector_steps` and
`integration_history`. A low-level writer may use version zero to explicitly
mark unavailable numerical identity. Unknown versions, unsupported schemes/filter
policies, malformed/missing attributes, non-finite/non-positive dt, invalid
substeps/orders/corrector counts and contradictory history policies refuse even
when legacy acknowledgement is enabled.

The filter names are `legacy_two_thirds_v1` (the existing `3|m| > N` mask,
including its known retained cubic aliases) and `none`. The schemes are
`stabilized_semi_implicit` and `adams_bashforth_moulton`. Schema 1 pins AB/AM
orders to the existing supported range 1–5. These are compatibility identifiers,
not a claim of alias-free evaluation or higher integration order.

All solver saves obtain metadata through a virtual query, including calls via
base-class pointers. An integrator subclass with a different update must override
that query. `dt` and substeps describe the configured `step()` schedule, **not**
a reconstruction of past low-level `advance(h,t)` calls or an adaptive schedule.
Real-space checkpoints may cross MPI decompositions and c2c/r2c representations;
FFT representation is deliberately not an identity restriction.

Default `load_checkpoint(path)` requires the stored scheme, filter, orders,
corrector count, dt and substeps to match. ABM histories remain **omitted**, so
even matching ABM checkpoints refuse by default. This prevents a history-reset
restart being mistaken for exact multistep continuation.

The options overload returns `CheckpointInfo`, with stored numerical metadata
and `timestep_changed`, `history_reset` and `integration_unverified` flags:

```cpp
alouette::CheckpointRestartOptions options;
options.allow_history_reset = true;  // ABM: consciously restart from AB1
const auto report = solver.load_checkpoint(path, options);
```

Python exposes the same independent permissions as keyword-only arguments and
returns a dict of flags and `stored_*` numerical settings:

```python
report = solver.load_checkpoint(path, allow_history_reset=True)
```

- `allow_timestep_change`: permit differing dt/substeps and **keep the caller's
  configuration**, recording the difference. No settings are silently restored.
- `allow_history_reset`: acknowledge omitted ABM history. The history reset runs
  only after all metadata validation and field reads succeed; a refused read
  leaves fields, clock **and live history** untouched. A fresh ABM ramp starts
  at AB1, with the existing corrector startup cap.
- `allow_unverified_integration`: accept unavailable legacy/version-zero numerical
  metadata only after independently verifying it. The report marks it unverified;
  it cannot claim whether a timestep changed. ABM still separately requires
  `allow_history_reset`.

Known physics, scheme, filter and order mismatches are never overrideable by these
options. All MPI ranks must use compatible solver settings and participate; a
rank-local numerical mismatch/refusal is coordinated before dataset reads.

The generic CLI supports `--restart-allow-timestep-change` and
`--restart-allow-unverified-integration`, only with `--restart`. It prints accepted
timestep changes and warns for unverified legacy numerical settings. This CLI
constructs the single-step scheme, so it has no history-reset flag. The dedicated
fission-gas CLI remains strict without override flags.

**Frozen C ABI exception:** its handle constructor uses a placeholder solver dt;
every advance installs the effective host-selected dt/substeps anew. Its adapter
therefore explicitly permits timestep changes on load, preserving existing ABI
behavior, rather than interpreting the placeholder as a requested continuation
schedule. This is a narrow adapter policy: physical/scheme/filter/history guards
and legacy numerical verification remain active. The C ABI header is unchanged.

## Follow-ups — not closed by this slice

1. Reproducible identity/serialization for arbitrary source callbacks (currently
   explicitly refused for FissionGas checkpoint operations).
2. Exact ABM continuation through serialized multistep history (not implemented;
   explicit AB1 reseeding is the only supported ABM restart policy).
3. Full execution-history and binary/dependency provenance. Resolved configuration
   manifests and limited build provenance are implemented in
   [DESIGN_RUN_MANIFEST.md](DESIGN_RUN_MANIFEST.md); they do not archive state or
   certify reproducible builds.
4. A cryptographic digest if external archival/authenticity requirements arise.

## Regression gates

- `models.physics_identity`: every generated declaration has identity; grid/IC
  annotations are excluded, coefficient/source/field-layout changes refuse;
  2D then 3D exact restart; same-name wrong physics, missing identity and legacy
  format-2 restart refuse without changing any field bytes or the clock.
- `models.physics_identity_np2`: the same checks with two MPI ranks, including
  a mismatch on the last rank only and an explicit low-level legacy inspection.
- `m8.physics_identity`: Python dict/text construction and CLI execution with
  matching and mismatching coefficients, expressions, and field semantics.
- `models.handwritten_identity` / `_np2`: 2D then 3D coefficient sweeps for all
  three models, species and interaction-table changes, resolved splits,
  temperature formulation and q-order mismatches, exact matching round trips,
  and missing-identity refusal. Rank-local coefficient changes refuse both reads
  and writes; failed writes preserve the last good checkpoint. Affine-map,
  missing-geometry, arbitrary-callback and non-finite-identity checks are included.
- `models.affine_identity_np{1,2}_{write,read}`: fixture-paired checkpoint transfers
  1→2 and 2→1 ranks, comparing all local field bytes against independent
  global-index-defined values, with the real rank-local geometry descriptors.
- `m8.checkpoint_integration` additionally checks inherited handwritten-model
  JSON/fingerprint queries, same-physics reads, and changed-physics refusal even
  with every numerical override permission enabled.

The generated header baseline is intentionally updated for the added identity
method. Generated numerical `.cxx` hashes must remain unchanged.

### Executed verification

The following is the first-slice record; the numerical-metadata extension is
verified separately below.

On 2026-11-13, the isolated Release build passed **14 targeted CTest entries**:
the three new gates above; `codegen.double_well`; `test_checkpoint` (including
cross-rank and malformed-file cases); `test_abm`; `m8.binding_contract`,
`m8.serial_equivalence`, `m8.cli_reproduction`, `m8.checkpoint_from_python`;
`fission_gas.checkpoint`; `pore_migration.thermal_checkpoint`;
`r2c.solver_equivalence` and `r2c.checkpoint`. The full suite and MGIS variant
were not run for this slice. `scripts/check_codegen_baseline.sh` passed, all
16 numerical `.cxx` hashes were unchanged, and `scripts/check_docs.sh` passed
with Doxygen 1.9.1. One pre-existing unresolved Doxygen link in FftBackend's
prose was replaced with plain wording to keep that gate warning-clean.

### Second-slice verification and baseline qualification

The numerical-metadata extension adds `checkpoint.integration`,
`checkpoint.integration_np2` and `m8.checkpoint_integration`. Their coverage is:
2D then 3D; strict dt/substep/filter/scheme/order checks; explicit timestep
overrides retaining caller settings; virtual ABM metadata through a base save;
explicit AB1 reseeding matching an independently fresh solver; refused reads
preserving live ABM history; one-rank-only mismatch/permission failures;
rank-local invalid writes preserving the previous checkpoint; failed dataset
reads preserving live ABM history;
unknown-version, invalid-substep, NaN-dt, missing-attribute and wrong-type
refusals; and independently acknowledged legacy metadata/history reset.
The Python/CLI check also pins override reports and stray-flag refusal.

The initial broader run exposed a real compatibility regression in `t.abi` and
`t.abi_v2`: comparing saved effective timesteps against fresh handles' placeholder
timesteps. The narrow adapter policy described above fixed it; both gates pass
without changing their tests or the C ABI header.

One additional check, `t.monotone_schedule`, **fails** its frozen IC/archive hashes
in this environment. An isolated build at the prior commit **`7c770e2`** reproduces
the exact same failure:

| Value | Golden | Baseline and extension |
|---|---|---|
| IC FNV-1a | `0xde6827f8c9cb2e93` | `0x3d81f6d7d83b7500` |
| trajectory FNV-1a | `0x4170ce4ef95557a7` | `0x5fbafb5e32fcb6ca` |

`cmp` reports the two 2,622,064-byte generated trajectory archives **identical**;
both have SHA256
`261104e9d4a6383807a7ce35347205e52b4ce5cbf7700b13bbfce64192b5efb3`.
Each run's two independent passes also match byte-for-byte and all its energy
decay checks pass. This demonstrates the new checkpoint metadata did not cause
that archive mismatch.

**Root cause (2026-11-16):** the byte pin is toolchain-dependent, not a physics
regression. The test source is unchanged since the reference was recorded
(`5f8bd64`) apart from comments and the explicit c2c pin. A verbatim copy of the
IC generator compiled with the project's `-march=skylake-avx512` flags gives
`0x3d81f6d7d83b7500`; the same code with `-ffp-contract=off` gives
`0x0ece1489f4c990ca`; the reference is neither. The mean and second-phase
fraction are identical to 17 digits in both builds, so the difference is
last-ulp FMA/libm arithmetic. The `-march` option is an INTERFACE of the Kokkos
target, so the byte contract depends on the Kokkos build architecture. It is a
**same-toolchain** contract with the SLOTH-side manager, not a portable
regression pin. The test now always checks regenerability, per-advance
monotonicity, the total drop and the second-pass byte identity, records the hashes with
the compiler/FMA/libm environment, and enforces the reference bytes only under
`ALOUETTE_MONOTONE_STRICT=1`. No goldens were regenerated. Full-suite evidence
and the exact experiment are in
[`docs/evidence/validation_2026-11-16/REPORT.md`](evidence/validation_2026-11-16/REPORT.md).

Final targeted verification on 2026-11-13 passed **19/19 CTest entries**: the
first slice's 14, the three numerical-metadata gates, and `t.abi`/`t.abi_v2`.
`scripts/check_codegen_baseline.sh`, warning-clean Doxygen 1.9.1 and
`git diff --check` also pass. The additional archive check remains the explicitly
reproduced baseline failure above. Neither the full suite nor MGIS was run.

### Third-slice executed verification (2026-11-13)

The full default build completed, and **47/47 targeted CTest entries passed**
with `OMP_NUM_THREADS=1` (46.56 s in the final run):

| Family | Entries |
|---|---:|
| Generated/handwritten identity and affine cross-rank transfers | 8 |
| Integration metadata (serial/MPI) | 2 |
| Existing checkpoint and ABM checks | 2 |
| Thermal phase-field 2D/3D and flux conservation | 4 |
| Fission-gas gates, thermodynamics, interpolation, 3D, MPI, checkpoint, CLI/Python | 10 |
| Pore constitutive/kernel, affine kernel/MPI, thermal kernel/scheme/checkpoint, CLI | 10 |
| Python integration/physics identity, binding, equivalence, CLI and checkpoint | 6 |
| r2c equivalence/checkpoint | 2 |
| Frozen C ABI v1/v2 checks and communicator isolation | 3 |

Both `scripts/check_codegen_baseline.sh` (all 16 declarations) and
`scripts/check_fission_gas_baseline.sh` passed byte-identical. Doxygen 1.9.1 is
warning-clean and `git diff --check` passes. No reference/golden files changed.
The complete default CTest suite and MGIS tree were **not** run for this slice;
the second-slice baseline archive-hash qualification remains unresolved, not
reclassified as passed.
