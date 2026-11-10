# Action plan for the 2026-11-09 audit coverage gaps

Date: 2026-11-10. Status: **executed 2026-11-10** at `main` `3648270` plus the
uncommitted post-fix tree (`git diff HEAD` sha256
`9527ac37a988948131a3e61288031b72e05e84a9aea4c58f558406d13bedf623`).
P0, P1, P3 and P4 are closed with durable evidence, including the oracle-review
addendum `docs/evidence/audit_2026-11-09/review_addendum/` (correct
equilibrium-seed measurement, durable hang negative control, checkpoint
workload note). P2 is partial (guepier ABI, loader and one-runtime checks pass,
exact scalar goldens are blocked at last ulp, strong external T0 is not claimed);
P5 remains hardware-blocked. Final post-fix two-tree suites: 204/204 default
(138 serial + 66 MPI) and 216/216 MGIS (146 serial + 70 MPI), archived in
`docs/evidence/audit_2026-11-09/final_postfix/`. P4 full protocol and triage are
in `docs/evidence/audit_2026-11-09/p4/`; P2 guepier evidence is in
`docs/evidence/audit_2026-11-09/p2/`. Two defects found
during execution (CLI `--fft c2c` never assigned `FftKind::C2C` in both front
ends, and `fission_gas_run` called `MPI_Allreduce` inside `if (rank == 0)`) are
fixed and pinned by `cli.fft_selection` in `scripts/check_cli_fft_selection.sh`.
The dated follow-up verification in [the audit](AUDIT_2026-11-09.md) records the
execution update.

This plan addresses §16 of [the code audit](AUDIT_2026-11-09.md). Its starting
revision is `3648270`. It separates the original audit's scope, the subsequent
regression runs, and the independent validation still needed. A passing existing
test establishes only the properties that test actually checks.

The implementation contract remains [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md).
The design notes indexed in [README.md](README.md) define the individual models
and interfaces. This plan does not expand the physics scope or close GPU and
large-rank milestones.

## 1. Objective and completion rules

Produce an evidence-backed disposition for each of §16's six exclusions:

1. Exercise the MGIS-specific distributed failure paths that ordinary successful
   constitutive runs do not cover.
2. State exactly what the local coupling checks establish, and distinguish that
   from verification of the separate guepier application.
3. Independently assess the references and numerical claims behind fission-gas
   stages 4 and 5.
4. Measure the relevant performance effects of the audit fixes under controlled
   conditions.
5. Preserve explicit hardware blockers and define the evidence needed to remove
   them.
6. Reconcile current documentation claims with source, tests and dated evidence.

There are two completion decisions:

- **Local follow-up complete:** the locally executable work below has evidence,
  every discrepancy has a disposition, and the documentation records the result.
- **External validation complete:** the separately tracked guepier and hardware
  work has actually run against identified revisions and environments.

The first decision must never imply the second. Use `planned`, `in progress`,
`established`, `limited`, `refuted`, or `blocked` per claim. A documented omission
is not a passed check. A newly discovered defect receives its own identifier and
reproducer; do not silently absorb it into an old finding's closure.

## 2. Starting evidence and its limits

The assessment preceding this plan inspected the six closure commits
`c40f79d`, `4391de1`, `27c8f89`, `2b68c80`, `056e628`, and `3648270`.
Their messages record the implementation and targeted verification of A01–A12.
This is evidence to review, not a fresh independent verification of every fix.

The saved post-fix logs report:

| Tree | Serial | MPI | Total | Existing evidence |
|---|---:|---:|---:|---|
| `build/` | 138 passed | 65 passed | 203/203 | `docs/evidence/audit_2026-11-09/ctest_p6_default_postfix.log` |
| `build-mgis/` | 144 passed | 65 passed | 209/209 | `docs/evidence/audit_2026-11-09/ctest_mgis_p6_postfix.log` |

Both logs include the seven local `t.*` checks. The MGIS log includes the six
MGIS-specific entries. The volatile originals were copied into
`docs/evidence/audit_2026-11-09/` with hashes in `MANIFEST.md`; the counts
describe the recorded runs, not future suite sizes. No new suite run was
performed for this plan. The P0 ledger is
[AUDIT_2026-11-09_RESOLUTION.md](AUDIT_2026-11-09_RESOLUTION.md).

Known documentation discrepancies to resolve:

- `docs/README.md` still calls A01–A12 unimplemented.
- The audit introduction still describes the regression checks as absent.
- The audit's status-label explanation says this machine cannot build MGIS;
  subsequent successful builds contradict that statement.
- §16's statements that MGIS was not rebuilt and `t.*` was not rerun need an
  explicit historical scope and a post-fix update.
- `AGENTS.md` still gives pre-fix suite totals as current totals.

## 3. Order, responsibility and evidence budget

Assign one responsible maintainer per row when execution starts. The roles below
describe ownership; they do not require parallel agents or independent builds.

| Step | Responsible role | Depends on | Main deliverable |
|---|---|---|---|
| P0 | Evidence maintainer | None | Revision/configuration manifest and closure ledger |
| P1 | MGIS maintainer | P0 | Real-adapter distributed failure checks |
| P2 | Coupling maintainer | P0; P1 if shared code changes | Local claim map and external compatibility disposition |
| P3 | Physics reviewer | P0 | Independent stage-4/5 reference assessment |
| P4 | Performance reviewer | P1 and any resulting source fixes settled | Reproducible before/after measurements |
| P5 | Hardware validation owner | P0 | Explicit blockers and external execution prerequisites |
| P6 | Documentation maintainer | P0 through P5 dispositions | Updated audit, index and current-status claims |

P3 can proceed independently of P1. Timing work must run on a quiet machine,
without concurrent builds or MPI tests. P6 can collect discrepancies throughout
the work, but its final conclusions depend on the evidence ledger.

Verification budget:

- Reuse the saved runs only for unchanged code and clearly identified claims.
  Missing provenance means historical evidence, not a newly certified HEAD.
- During implementation, run the changed checks and their affected families.
- At the final code revision, run each required full tree once. Repeat only for
  subsequent relevant changes, a failure, or unresolved evidence.
- Documentation-only edits need link/content review and `git diff --check`.
  Run `scripts/check_docs.sh` when source/API documentation changes and at the
  close of an implementation campaign.
- External application and hardware validation have separate budgets and records.

## 4. P0: preserve evidence and reconcile the historical record

### Work

1. Record HEAD, dirty-tree status, compiler, build type, dependency versions,
   MPI runtime, `ALOUETTE_WITH_MGIS`, Python option and FFT selection. Record
   actual values from each tree rather than assuming identical caches.
2. Preserve available logs in an identified artifact location. Record hashes,
   commands, dates and the revision they can be associated with. If the original
   invocation or revision cannot be established, state that limitation.
3. Add a dated resolution ledger to the audit. For each A01–A12 entry, record
   the fixing commit, regression check, pre-fix evidence if available, post-fix
   result, and remaining qualification.
4. Keep the original baseline findings readable as historical findings. Add a
   prominent current-status note rather than rewriting the original observations
   as though the audit occurred after the fixes.
5. Treat A08 as an explicitly retained numerical limitation with documentation
   and a behaviour check. Do not describe it as removal of cubic aliasing.
6. Preserve A09's evidence limit: successful overwrite/reload tests do not by
   themselves demonstrate interrupted-write recovery. Record that separately.

### Exit check P0

Every status statement has a revision and an evidence reference. The ledger
distinguishes implementation, regression coverage and independent validation.
No conclusion depends solely on a volatile `/tmp/opencode` pathname; the durable log copies and hashes are in `docs/evidence/audit_2026-11-09/MANIFEST.md`.

## 5. P1: MGIS-specific distributed failures

### Claim

A failure raised by the real `MgisLaw` while a cell solver evaluates a local slab
must become a coordinated exception before peers enter the next collective.
Successful MGIS runs and failures from `IsotropicLaw` alone cannot establish this.

### Inspection and fixture design

Read `src/materials/MgisLaw.cxx`, the mechanics driver, the existing MGIS adapter
tests and [DESIGN_M5_ELASTICITY.md](DESIGN_M5_ELASTICITY.md), especially the
borrowing, state-promotion and Newton restrictions. Inventory each adapter failure
site and identify its caller's next collective. Separate construction failures
from failures inside guarded solve calls.

Prefer the shipped elastic behaviour and an actual invalid strain in rank 1's
local slab. This needs no test-only production switch. A fake `LocalLaw` is useful
for the generic guard but is insufficient for this claim.

### Required cases

| Case | Input and path | Required observation |
|---|---|---|
| M1 | Valid elastic fixture, direct solve | Correct load and constitutive response through the real adapter |
| M2 | Same fixture, non-finite strain on rank 1 only, direct solve | All ranks catch the same MGIS-origin diagnostic and finish |
| M3 | Valid homogeneous-tangent fixture, Newton solve | Valid solve remains within the documented Newton contract |
| M4 | Same fixture, non-finite strain on rank 1 only, Newton solve | Coordinated refusal from the tangent/stress path |

Start in 2D at `np=1` for the valid and single-process refusal controls, then
`np=2` for the asymmetric failure. Run a small 3D version after 2D passes to
exercise the slab indexing; avoid duplicating the full physics suite.

For each MPI failure, the test must count caught exceptions globally and compare
the full diagnostic across ranks. A process exit, nonzero launcher status, or
timeout alone is not success. Require the diagnostic to identify the failing rank
and the adapter operation. Do not demand bit-identical field state after a failed
solve unless the API promises transactionality.

Investigate a finite-input MGIS integration failure separately. First determine
whether an existing behaviour provides a deterministic failure without relying on
unphysical, version-dependent numerical breakdown. If not, record that narrower
branch as untested, or justify a minimal test behaviour before adding it. A NaN
refusal must not be relabelled as coverage of MGIS's integration-status handling.

### Test wiring and discrimination

- Register proposed `mgis.collective_failure_*` entries only under
  `ALOUETTE_WITH_MGIS=ON`. Confirm they are absent from the OFF tree.
- Use `LABELS mpi`, `OMP_NUM_THREADS=1` and a bounded timeout, initially 60 s for
  these tiny cases. A timeout is a failed test.
- In an isolated scratch revision, bypass only the relevant coordination guard
  and show that the asymmetric test fails or times out. Keep this mutation out of
  production. Do not revert unrelated fixes in the user's working tree.
- Use existing test infrastructure and the real behaviour library. Keep generated
  thermodynamics and the frozen coupling header unchanged.

### Exit check P1

M1–M4 pass through the real adapter; the negative control rejects the unguarded
path; OFF still has no MGIS tests. Each additional failure branch is established
or explicitly limited. Any defect found has a focused fix and regression check.

## 6. P2: local coupling coverage and external compatibility

### Local work

Map each existing check to the specific contract it asserts:

`t.communicator_isolation`, `t.coordinated_refusal`, `t.abi`,
`t.abi_guard_pairing`, `t.abi_v2`, `t.monotone_schedule`, and `t.offline_batch`.

Read their assertions rather than inferring coverage from their names. Record
which exercise terminal errors, ABI version pairing, communicator isolation,
offline output, case-3 clocks and the frozen trajectory. Identify missing claims
before proposing additional tests. Preserve `ALOUETTE-MONO-1` and its explicit
c2c selection.

Verify the frozen ABI header is byte-stable relative to the declared baseline.
Check the shared-library configuration with `ALOUETTE_BUILD_PYTHON=OFF` in an
appropriate separate tree if the existing evidence does not cover it. Keep its
MPI runtime consistent with the intended consumer.

### External work

The FE² application now lives in `/home/tommy/projects/guepier`. Its recorded
alouette pin is `d6a8790`; inspect the current pin before drawing conclusions.
Local alouette tests at HEAD cannot validate an application using a different
revision.

Prepare a separate compatibility task in that repository, following its own
instructions. Record both revisions, the loaded shared library, the ABI version
and MPI linkage. Run its documented coupling checks against the intended candidate
library and preserve its normal pinned setup. Cover the T0 trajectory and the
temperature/clock/restart contracts actually claimed by the application.

Do not mix native and coupling environments in one shell. Do not use stale
`build-sloth/` results as candidate evidence. The standing prohibition on pushes
from the SLOTH repository remains in force.

### Exit check P2

The local ABI claims have a test-to-claim map and current evidence. End-to-end
compatibility is either established for an explicit revision pair or marked
blocked/pending with a next action. “All `t.*` passed” must not become “S3b
revalidated end to end.”

## 7. P3: independent fission-gas stage-4/5 assessment

### Claim

The stage-4/5 numerical checks compare the implemented model against defensible
physical and mathematical references, with consistent units and error budgets.
Their current green status is supporting evidence, not an independent derivation.

### Source and equation review

Use [DESIGN_AAGESEN_UO2.md](DESIGN_AAGESEN_UO2.md),
[DESIGN_FISSION_GAS_PDE.md](DESIGN_FISSION_GAS_PDE.md),
[DESIGN_STAGE4_INTERFACE.md](DESIGN_STAGE4_INTERFACE.md) and
[DESIGN_STAGE5_MULTID.md](DESIGN_STAGE5_MULTID.md) as the claim inventory.
Check cited original equations against typeset pages, not extracted text alone.
Record publication, page, equation/table and parameter provenance.

Independently reconstruct:

- The scalar barrier prefactor, interaction convention and pure-phase zero.
- The `gamma = 3/2` planar profile and interface energy, including the width
  convention and physical units.
- The general-gamma interface reference and its numerical convergence.
- The bubble/grain-boundary chemical-potential and angle comparisons, including
  curvature, sign, geometry, periodic images and finite-interface effects.
- The species equilibrium parameters and the distinction between Kim's factory
  values and the mixed-provenance demonstration parameters.
- The 3D manufactured-solution source, dimensional factors and measured error
  functional. Check what the planar-in-3D case cannot exercise.

Reference calculations must be independent of production helper routines.
Where symbolic derivatives are needed, derive them symbolically rather than
adding hand-coded production derivatives. Compare references to the generated
kernels and the model's assembled path, not only to an auxiliary callable.

### Numerical evidence

1. Build a claim table with the existing assertion, reference source, tolerance
   rationale and failure mode it can detect.
2. Freeze any new comparison's observable, normalization, final time and
   acceptance rule before evaluating the production result.
3. Check 2D first. Separate mesh, time-step, interface-width and domain-size
   studies so a changed physical problem is not mistaken for convergence.
4. Use nonuniform states and unequal interactions where needed to expose assembly
   errors. A zero-mobility path does not test an order-parameter force.
5. Recheck 3D axis dependence and the existing `np=1/2/4` slab reconstruction.
   Preserve the stated distinction between bitwise field agreement and reduction
   tolerances for energies.
6. Demonstrate that at least one meaningful sign, coefficient or dimensional
   mutation fails each newly added reference check. Use isolated scratch changes.

Write the outcome in a dedicated assessment note linked from the stage notes.
For each claim, report established, limited or refuted, with actual numbers.
Keep stage 6 and experimental validation separate. A demonstration of bubble
evolution is not validation against a measured material history.

### Exit check P3

Every claimed stage-4/5 physical result has a traceable reference and a justified
error comparison, or a named unresolved item. Any revised tolerance follows a
documented error budget, never the observed discrepancy alone.

## 8. P4: controlled performance follow-up

### Questions and baseline

Measure the cost of added collective guards, the mandatory first projection in
cell solves, and the checkpoint temporary-file/rename path. Separately check
whether the documented r2c advantage still holds for the selected workloads.

Use `8903118` as the pre-fix source baseline and a frozen post-follow-up revision
as the candidate. Build them separately with the same compiler, dependencies,
flags and FFT kind. Select valid workloads that avoid the known pre-fix defects.
For an already-converged seed, report the intentional extra projection as a
behaviour change rather than hiding it inside a speed ratio.

### Measurement protocol

- Freeze commands, inputs, seeds, stopping rules and output policy before timing.
- Cover a small collective-sensitive cell, a representative larger thermal and
  elastic cell, an FFT-dominated phase-field run, and a checkpoint workload.
- Run `np=1/2/4` with `OMP_NUM_THREADS=1`; measure `np=1, OMP_NUM_THREADS=4`
  separately for the r2c comparison. Do not present eight hyperthreads as eight
  physical cores.
- Validate returned fields/properties before comparing wall times. Record both
  fixed-work timings and time to a stated convergence tolerance where appropriate.
- Perform a warm-up and at least five measured runs, alternating baseline and
  candidate order. Report raw samples, median, spread, iterations, peak RSS and
  environment. If noise masks the difference, report it as unresolved.
- For checkpoint timing, report size and filesystem/cache conditions. Successful
  timing does not establish crash recovery or durable storage after power loss.
- Investigate a repeatable slowdown above 10% as a triage trigger, not as a
  correctness failure. State the threshold before measurement. Do not remove a
  correctness guard merely to recover a timing number.

### Exit check P4

The report gives reproducible, workload-specific before/after results and explains
changes in iteration count. Historical speedups are retained only with their
original scope, or replaced by new measurements with equivalent conditions.
No local result is extrapolated to thousands of ranks.

## 9. P5: hardware-blocked work

Replace §16's “Neither exists here” with the precise statement that no GPU
execution or ≥1024-rank validation was performed. Small-rank CPU MPI coverage
remains separately documented.

Maintain two explicit blocked entries:

| Item | Prerequisites | Evidence required before closure |
|---|---|---|
| GPU/M7 | Device access, supported dependency build, device-safe field access and kernels | 2D then 3D CPU/device comparisons, refusal/lifetime checks and measured performance under the M7 contract |
| Large-rank/M2 | Suitable HPC allocation, supported grid/decomposition, reproducible launcher and I/O plan | The development plan's ≥1024-rank weak-scaling experiment and numerical checks, with actual efficiency and memory measurements |

For r2c, check the half-spectrum rank ceiling against the chosen grid before
scheduling a job. State the existing two-axis `.pvti` limitation and choose a
supported output path for the experiment. Hardware access alone does not remove
the `Field` host-access and device-kernel work needed for GPU support.

### Exit check P5

Each blocked item has prerequisites, a responsible role and a next concrete action.
Neither appears as passed in summaries or reports. Full hardware closure remains
outside the locally executable completion decision.

## 10. P6: documentation reconciliation

### Priority order

1. Audit introduction, status-label definition, §16 and the P0 resolution ledger.
2. `docs/README.md` and `AGENTS.md` current-status and verification instructions.
3. Current environment/build instructions and FFT/decomposition limits.
4. MGIS, coupling and fission-gas claims affected by P1–P3.
5. Performance summaries affected by P4.

Review the corpus through an inventory, not a global wording replacement. For
each document, record its authority, current versus historical sections, claims
checked, discrepancies and disposition. Historical milestone counts may remain
when clearly dated; current suite totals must match the final recorded revision.

Known inspection targets include `DEVELOPMENT_PLAN.md`'s old spack path and sample
specs, the physical-core wording, and `docs/README.md`'s description of rationale
inside source headers after the minimal-header policy. Verify these against the
current repository instructions and environment before editing. Do not rewrite
historical design decisions as if they had always matched the implementation.

Check technical claims, not only links and Doxygen syntax. A warning-clean
documentation build cannot validate a formula, a performance claim or a test count.
Avoid changing code during documentation reconciliation; any newly discovered
code defect gets a separate fix with its own evidence.

### Exit check P6

Every document in the selected inventory is marked reviewed or explicitly deferred.
The current-status documents agree, original audit observations remain dated, and
§16 links to the follow-up evidence and remaining limits. Do not label the entire
documentation corpus audited if only selected documents were checked.

## 11. Execution and final verification

For native work, use `source envAlouette.sh` with the appropriate build directory.
After editing `CMakeLists.txt`, reconfigure before building a new target.
Keep `ALOUETTE_WITH_MGIS=OFF` in the default tree and ON in `build-mgis/`.
Use the native environment only in these shells.

At the final code revision, run the two-phase suite target in each tree:

```bash
cmake --build build --target run-ctest
cmake --build build-mgis --target run-ctest
./scripts/check_docs.sh
git diff --check
git ls-files '*.cpp' '*.hpp'
```

Run the suite commands sequentially, after configuration and build have succeeded
for both trees. The last command must print nothing. The two-phase target controls
serial-test concurrency and runs MPI entries sequentially. Do not launch a second
MPI suite or performance experiment alongside it.

Preserve the generated-code baselines. If a demonstrated defect requires a codegen
change, explain the intended change and its independent reference before updating
the hashes. Do not update them merely to silence a failure.

The final result record must contain:

- Source revisions, configurations, commands and durable artifact references.
- Actual test totals and failures, with skipped or unavailable checks explicit.
- P0–P6 dispositions and the evidence supporting each conclusion.
- New findings, their fixes or outstanding actions, and negative-control results.
- External revision pairs tested, or their blocked status.
- A revised §16 that distinguishes original audit exclusions from present limits.

## 12. First concrete step

Execute P0: capture the current revisions/configurations, preserve the available
post-fix logs with their provenance limits, and draft the A01–A12 resolution ledger.
Then inspect the real MGIS stress and tangent refusal paths and implement the
smallest M1–M4 fixture that reaches them through `MechanicsCell`.

This document creates the plan only. None of P0–P6 is marked complete by its
publication.
