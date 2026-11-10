# Handover plan for the remaining audit coverage work

Date: 2026-11-10. Status: **executed 2026-11-10**. Outcome: P4 complete
(`docs/evidence/audit_2026-11-09/p4/`), P2 partial (`docs/evidence/audit_2026-11-09/p2/`),
final post-fix suites 204/204 default and 216/216 MGIS
(`docs/evidence/audit_2026-11-09/final_postfix/`), two new CLI defects fixed and
pinned by `cli.fft_selection`. Remaining open: guepier scalar-golden decision,
strong external T0, P5 hardware. This document turns the latest
verification findings into a bounded task for the next agent. It supplements
[the coverage plan](PLAN_AUDIT_2026-11-09_COVERAGE.md), especially §§6, 8 and 11;
it does not replace its acceptance criteria.

## 1. Objective and completion rule

Complete the locally feasible P4 performance protocol, investigate its timing
changes, and establish P2 external compatibility for an explicit alouette/guepier
revision pair. Reconcile the evidence and documentation at the final source state.

Completion requires all of the following:

- P4 has the prescribed workload and rank/thread coverage, validated numerical
  results, reproducible measurements and a disposition for timing changes.
- P2 has candidate-linked downstream evidence, or a precise blocker with the
  attempted command, failure and next action. A blocker is not a pass.
- Final verification and archived evidence identify the exact source state.
- Audit, plan, resolution ledger and manifest agree about what remains open.

P5 GPU and ≥1024-rank execution remains blocked here. Do not claim it passed.
Keep all work uncommitted unless the user asks for a commit. Do not push.

## 2. Established state to preserve

The working tree contains uncommitted audit documentation, comment changes and
the new `tests/test_mgis_collective_failures.cxx` with six registrations.
Inspect `git status` and the diff before editing. Do not reset, clean or overwrite
unfamiliar work. No production behaviour change was part of the latest review fixes.

The latest verification established:

| Item | Evidence and limits |
|---|---|
| P0 evidence preservation | Six logs under `docs/evidence/audit_2026-11-09/`; all six SHA-256 hashes matched the manifest |
| P1 nonzero-z refusal | Fresh target build and six checks passed; both 3D cases reported local `k=1` on both ranks, with `8x8x2` local slabs |
| Header and wording fixes | Minimal seven-line test opening; CMake says six cases with 60 s bounds; applied comment fixes no longer called deferred |
| Full suites | Archived 203/203 default and 215/215 MGIS runs predate the final nonzero-z test adjustment |
| P4 samples | Six entries with five passing samples each per revision; preliminary evidence only |
| P2 | Local claim map exists; external guepier candidate validation remains pending |

The fresh P1 verification logs are `/tmp/opencode/verify_mgis_build.log` and
`/tmp/opencode/verify_mgis_review.log`. These are temporary, not durable evidence.
Copy them with provenance and hashes if still present, or rerun and archive.

Do not reopen A01–A12 or repeat the already-closed header/comment work without
new evidence of a defect. Preserve all existing evidence logs.

## 3. First actions and source identification

1. Read the repository instructions, `docs/README.md`,
   `docs/DEVELOPMENT_PLAN.md`, the audit's dated follow-up verification, the
   coverage plan and resolution ledger. Read applicable downstream instructions
   before entering guepier.
2. Capture branch, HEAD, status, diff and relevant untracked files. The candidate
   is an uncommitted tree, so HEAD alone does not identify it. Archive its diff
   and a hash manifest of relevant source, configuration and untracked inputs,
   or make an exact isolated snapshot with equivalent provenance. Do not commit
   solely to obtain an identifier without user authorization.
3. Inspect the existing baseline worktree at
   `/tmp/opencode/alouette-baseline-8903118`, if present. Verify its revision and
   cleanliness rather than assuming it is usable. Preserve unrelated worktrees.
4. Record the compiler, dependency versions, CMake caches, MPI launcher/runtime,
   FFT kind, physical core count and thread settings for both builds. Use
   separate baseline and candidate build trees with matching Release settings.
5. Create the P4 protocol and result schema before collecting new timings.
   Record exact commands, input files and their hashes, seeds, grids, loads,
   tolerances, iteration budgets, output policy and acceptance comparisons.

Use `source envAlouette.sh` for native work. Never source native and coupling
environments in the same shell. Run timed jobs on a quiet machine without
concurrent builds, MPI launches or other benchmark work.

## 4. P4 workload selection and protocol

Choose concrete existing executables where they meet the requirements. Inspect
their source and assertions first. A convenient ctest name is not sufficient
evidence that it measures the intended cost. If a small measurement driver is
needed, document it and keep it separate from production behaviour changes.

Freeze a workload table containing these rows:

| Workload | Required purpose and measurements |
|---|---|
| Small cell | Expose collective-guard cost; include the already-converged seed case to show the intentional first projection |
| Larger thermal cell | Representative solve cost, returned effective property and residual, fixed-work and tolerance-stop measurements where applicable |
| Larger elastic cell | Same separation of numerical result, iterations and wall time for mechanics |
| FFT-dominated phase field | Fixed input and step count; compare field/energy results and measure r2c versus c2c under equivalent conditions |
| Checkpoint | Fixed field payload, file size, write/read correctness, output path, filesystem and cache conditions |

For each applicable workload, run `np=1/2/4`, `OMP_NUM_THREADS=1`. Separately
run the r2c/c2c comparison at `np=1`, `OMP_NUM_THREADS=4`, as required by the
coverage plan. Choose valid decomposition sizes for both FFT kinds. State any
inapplicable matrix entry with its reason before timing, rather than silently
omitting it.

Measurement rules:

1. Validate baseline and candidate returned fields/properties with a justified
   comparison. Choose workloads that avoid the baseline's known defects. Where
   A01 intentionally changes behaviour, report the extra projection explicitly;
   do not describe different amounts of work as a like-for-like speed comparison.
2. Warm up both builds. Take at least five measured samples per configuration,
   alternating baseline/candidate order. Record the actual execution order.
3. Preserve every measured sample and exit status. Do not discard slow samples
   after looking at the result. Record interruptions and rerun the affected
   comparison using a documented rule.
4. Record wall time, iterations, numerical comparisons, peak RSS and environment.
   State whether RSS is per rank, the largest process or aggregate. A launcher's
   RSS must not be presented as total MPI job memory.
5. Report median and spread for each workload/configuration. Distinguish fixed
   work from time to convergence. Keep raw outputs and the analysis commands.
6. For checkpoints, record bytes, filesystem, location and cache policy. Measure
   a representative write separately from whole-test setup if needed to identify
   the source of a change. Do not claim power-loss durability from a timing run.

Do not use `ctest --repeat until-pass:5` to collect five successful samples:
it stops at the first pass. The earlier corrected preliminary logs used
`until-fail:5`, but the new alternating protocol needs an explicit run order.
Use fail-fast command execution so a failed build or test cannot be followed by
a misleading success marker.

### Required timing triage

Preserve and discuss the preliminary medians:

| Entry | Baseline seconds | Candidate seconds | Observation |
|---|---:|---:|---|
| `fft.roundtrip` | 0.370 | 0.490 | +32.4%, exceeds the 10% slowdown trigger |
| `test_checkpoint` | 6.930 | 7.730 | +11.5%, exceeds the trigger; ranges do not overlap |
| `m4.anderson` | 1.450 | 1.170 | Improvement with non-overlapping ranges |

The near-equal aggregate totals, 186.10 and 186.21 s, do not resolve these
changes. Neither does calling them noise. The A09 temporary-file/rename path is
only a hypothesis for checkpoint cost.

Use the controlled runs to determine whether each change repeats. Separate
launcher/setup cost from compute or write cost where relevant. If necessary,
use a focused, isolated experiment to test a proposed cause. Never remove a
correctness guard to recover timing. Report a supported cause, an unresolved
repeatable change, or a non-repeatable preliminary observation with its evidence.
Do not manufacture a performance pass threshold beyond the plan's triage rule.

### P4 deliverables and exit

- A protocol and machine-readable raw results under the audit evidence directory.
- A report with exact source identities, commands, workload matrix, comparisons,
  timing summaries, iterations, RSS, I/O conditions and triage conclusions.
- Logs and hashes sufficient to recompute every reported number.
- An explicit checklist against coverage-plan §8. Mark P4 complete only when
  its requirements are satisfied; list any remaining limitation individually.

## 5. P2 external compatibility execution

1. Read `/home/tommy/projects/guepier` instructions and current build/test docs.
   Inspect its actual dependency pin and working tree. `d6a8790` is the recorded
   historical pin, not an assumption about the current checkout.
2. Preserve its normal pinned configuration. Create a separate compatibility
   build against the identified alouette candidate. Record downstream revision
   and any uncommitted changes used by the experiment.
3. Build the candidate shared library with `ALOUETTE_BUILD_PYTHON=OFF` and
   `BUILD_SHARED_LIBS=ON` under the consumer's compatible environment. Verify
   the frozen C ABI header against the declared baseline and record ABI version.
4. Verify the actual loaded library path and MPI linkage/runtime. A successful
   configure is not proof that the process loaded the candidate library. Record
   runtime resolution evidence and exclude mixed OpenMPI runtimes.
5. Run the downstream documented coupling checks that establish the claimed T0
   trajectory, temperature law, effective clock, rank behaviour and restart
   contracts. Map each claim to its command/assertion and outcome. Do not infer
   end-to-end validation from local alouette `t.*` names.
6. Archive logs, exact revision pairing, environment and results. If blocked,
   record the concrete attempted operation, missing prerequisite, responsible
   role and next command/action. Leave the compatibility claim pending.

Do not change the ABI or downstream pin to make the experiment pass. Any real
compatibility defect needs its own diagnosis, scoped change and regression
evidence. Never push from the SLOTH repository.

## 6. Final validation and documentation

After source changes, run the affected checks first. At the final source state,
follow coverage-plan §11 for both complete trees. Run them sequentially:

```bash
source envAlouette.sh
export OMP_NUM_THREADS=1
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DALOUETTE_WITH_MGIS=OFF
cmake --build build -j8
cmake --build build --target run-ctest
cmake -S . -B build-mgis -DCMAKE_BUILD_TYPE=Release -DALOUETTE_WITH_MGIS=ON
cmake --build build-mgis -j8
cmake --build build-mgis --target run-ctest
./scripts/check_docs.sh
git diff --check
git ls-files '*.cpp' '*.hpp'
```

Execute with fail-fast handling and capture each command's exit status and full
output. Reconfigure after CMake edits. Do not run timing measurements alongside
these suites. Do not overwrite earlier logs or describe historical totals as
results for the final revision. Report actual counts, not expected counts.

Update together:

- `docs/AUDIT_2026-11-09.md`, dated follow-up status only; preserve historical findings.
- `docs/PLAN_AUDIT_2026-11-09_COVERAGE.md`, summary and remaining requirements.
- `docs/AUDIT_2026-11-09_RESOLUTION.md`, evidence and validation chronology.
- `docs/evidence/audit_2026-11-09/MANIFEST.md`, new files, hashes and source identities.
- This plan's execution status, and any current-status index that otherwise
  contradicts the results.

Final answer must distinguish completed, unresolved and hardware-blocked work,
give the evidence paths and state that changes remain uncommitted. If the
session ends before completion, write a handoff with the next concrete command.

## 7. Suggested task to give the next agent

> Execute `docs/PLAN_AUDIT_2026-11-09_REMAINING_WORK.md`. First inspect the
> uncommitted tree and the audit's dated verification findings. Complete the P4
> protocol and timing triage, then validate P2 against the actual guepier
> consumer using a separate candidate build. Preserve existing evidence and
> downstream pins. Record exact source states, commands and outcomes. Follow
> the final verification requirements and reconcile the audit documents. Do not
> commit or push. Do not mark preliminary timings, pending external validation
> or hardware-blocked checks complete.
