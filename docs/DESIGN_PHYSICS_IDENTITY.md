# Compiled physics identity — first implementation (2026-11-13)

## Scope and contract

This is the first slice of backlog item 1 in the usability/performance/GPU audit:
**generated free-energy models**, CLI declaration validation, optional Python
declaration validation, and transactional checkpoint coefficient identity.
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

New checkpoints use HDF5 **format 3**, retaining existing geometry/time/field
metadata and adding `physics_definition`. Generated solvers always supply and
expect the canonical definition. A differing or missing definition is refused
inside `read_checkpoint`, before reading datasets or mutating fields/clock. An
identity mismatch on just one rank is coordinated before collective dataset I/O.

HDF5 format 2 remains readable by the low-level API with an explicit empty
`expected_physics` (the backwards-compatible default), but generated solvers
**refuse unverified legacy restarts**. There is no automatic backfill from model
name and no CLI/Python bypass. Low-level callers that opt out are responsible for
independently establishing provenance before migration. Old builds do not read
format 3.

Handwritten models currently inherit an **empty identity** and retain their
existing name/shape-only restart protection. Format 3 records this honestly as
an empty definition. This is a known remaining gap, not verification of those
models' parameters; in particular, this branch does not edit the pore model.

## Follow-ups — not closed by this slice

1. Runtime parameter/field-unit identity for ThermalPhaseField, FissionGas and
   PoreMigration, including affine geometry and formulation semantics.
2. Versioned integration metadata (scheme, filter policy, dt/substeps, ABM orders
   and explicit history-reset/continuation policy), with deliberate override rules.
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
