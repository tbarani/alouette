# Compiled physics and numerical restart identity (2026-11-13)

## Scope and contract

This implements the first two slices of backlog item 1 in the usability/performance/GPU audit:
**generated free-energy models**, CLI declaration validation, optional Python
declaration validation, transactional checkpoint coefficient identity, and explicit
numerical-restart metadata/policies.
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
metadata and adding `physics_definition`. Generated solvers always supply and
expect the canonical definition. A differing or missing definition is refused
inside `read_checkpoint`, before reading datasets or mutating fields/clock. An
identity mismatch on just one rank is coordinated before collective dataset I/O.

HDF5 formats 2 and 3 remain readable by the low-level API with an explicit empty
`expected_physics` (the backwards-compatible default), but generated solvers
**refuse missing physical identity**. Format 3 has physical identity, but requires
explicit acknowledgement of its unavailable numerical metadata (below). There is
no automatic physical-identity backfill from model name and no CLI/Python bypass
of physical identity. Low-level callers that opt out are responsible for
independently establishing provenance before migration. Old builds do not read
format 4.

Handwritten models currently inherit an **empty identity** and retain their
existing name/shape-only physical restart protection. Format 4 records this honestly as
an empty definition; numerical integration metadata is still checked. This is a
known remaining gap, not verification of those
models' parameters; in particular, this branch does not edit the pore model.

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

1. Runtime parameter/field-unit identity for ThermalPhaseField, FissionGas and
   PoreMigration, including affine geometry and formulation semantics.
2. Exact ABM continuation through serialized multistep history (not implemented;
   explicit AB1 reseeding is the only supported ABM restart policy).
3. Full resolved run manifests and implementation/build provenance.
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
that archive mismatch; it does **not** establish why the golden differs. No
goldens were regenerated, and the full suite must not be described as green.

Final targeted verification on 2026-11-13 passed **19/19 CTest entries**: the
first slice's 14, the three numerical-metadata gates, and `t.abi`/`t.abi_v2`.
`scripts/check_codegen_baseline.sh`, warning-clean Doxygen 1.9.1 and
`git diff --check` also pass. The additional archive check remains the explicitly
reproduced baseline failure above. Neither the full suite nor MGIS was run.
