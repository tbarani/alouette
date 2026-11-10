# P2 external compatibility report, 2026-11-10

This report records the P2 external-validation lane of
`docs/PLAN_AUDIT_2026-11-09_COVERAGE.md` §6 and
`docs/PLAN_AUDIT_2026-11-09_REMAINING_WORK.md` §5. The native P4 lane is
complete; this lane starts after it. Every P2 shell used ONLY
`source /home/tommy/projects/guepier/scripts/env.sh`; no `envAlouette.sh` or
coupling environment was sourced in these shells, and all builds and tests ran
sequentially.

Scope: build the current uncommitted alouette working tree as a shared library
and validate the guepier application against it. No alouette audit/plan/
resolution document, root evidence manifest, guepier tracked file, `deps.lock`,
submodule, ABI header or pin was edited. No commit or push.

## 1. Revision pair and source identity

| Item | Value |
|---|---|
| Guepier | `fc43998c74bd787f900a5397c716e386e49272f8` (`docs: reconcile AGENTS.md with the pristine-submodule pipeline`), worktree clean before and after |
| Guepier pins | `deps/alouette` = `d6a8790e0aac0f2403ca9d32995af61931fb293c`, `deps/sloth` = `d0dc052b5e9caaac54bbb08e0c532592ed046f0b`; `deps.lock` sha256 `62246ef680c2e0a72cf3f5993c384432a719fdcfbce7db8336ef50024f81d569` |
| Alouette candidate | `main` @ `3648270c9f61e2a8ed54347c4b500116802d2e4c` plus the uncommitted docs/tests and the verified post-fix source changes: the `--fft c2c` assignment in both CLI front ends and the fission-gas np>1 per-rank mean reduction fix |
| Candidate patch | `candidate_postfix.patch`, 28619 bytes, sha256 `9527ac37a988948131a3e61288031b72e05e84a9aea4c58f558406d13bedf623` |
| Candidate snapshot | `/tmp/opencode/alouette-cand-postfix` (rsync of the worktree excluding `.git`, `build`, `build-mgis`, `.spack-env`, `out_*`); 58 MB |
| Candidate shared library | `libalouette_core.so` sha256 `b6cb3f93f4931a501c9395b296845b0ee18680050236f751ea960222be95942e` |
| Pinned control library | d6a8790 rebuilt by the same procedure: sha256 `9a813da81391c25eb45784bb5aa637229f673770ca01f31640f45d0d577e8335` |

`src/include` diff at capture: `src/cli/main.cxx` +2 (c2c), and
`src/cli/fission_gas_run.cxx` 40 lines (the pre-existing comment hunk plus the
np>1 Allreduce fix). No solver, model or coupling source is changed by the
uncommitted work.

## 2. Build

The candidate library was built from the snapshot against the guepier Alouette
view (OpenMPI 5.0.10, hash `5yylz57`):

```
cmake -S /tmp/opencode/alouette-cand-postfix \
  -B /tmp/opencode/alouette-cand-postfix-build \
  -DCMAKE_BUILD_TYPE=Release -DALOUETTE_BUILD_PYTHON=OFF \
  -DBUILD_SHARED_LIBS=ON -DALOUETTE_WITH_MGIS=OFF \
  -DALOUETTE_CODEGEN_PYTHON=<view>/bin/python3 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_PREFIX_PATH=$GUEPIER_ALOUETTE_VIEW
cmake --build ... --target alouette_core -j4
```

Configure exit 0, build exit 0. The pinned d6a8790 control was built with the
identical command in `/tmp/opencode/alouette-pin-scratch-build`; configure and
build exit 0. Build configurations are in `build_configs.txt`.

Guepier was configured into `/tmp/opencode/guepier-build-candidate` with
`GUEPIER_ALOUETTE_SOURCE` pointing at the candidate snapshot,
`GUEPIER_ALOUETTE_BUILD` at the candidate build and
`GUEPIER_ALOUETTE_LIBRARY` at the candidate `.so`; all targets built (-j4,
`GUEPIER_NATIVE_OPTIMIZATION=ON`). The control build
`/tmp/opencode/guepier-build-pin-scratch` points at the pinned scratch build.
The existing `build/` deployment (pinned `.deps` library) was used only as the
pre-existing pinned `t.one_point` baseline.

## 3. ABI verification

- `ALOUETTE_MICRO_ABI_VERSION` is 2 in the candidate header and in
  `deps/alouette`; `deps.lock` records `ALOUETTE_ABI=2`.
- Raw header hashes differ (`201f6747...` candidate vs `e15d34b7...` pinned),
  as expected: the candidate has the minimal-header policy, so the large
  rationale comment block was removed. The **preprocessed surface is
  byte-identical**: both `g++ -E -P` outputs have sha256
  `2cc0d95ebed22c7a3b128a888eb427ab7474ecf4939db0b7a27187873edb269a`.
- `guepier version` prints `alouette_abi=2`, `alouette_version=alouette-micro/2`
  and `abi_check=PASS`. The `alouette_commit` stamp is the `deps.lock` value
  `d6a8790` by construction; it does not describe the candidate library. The
  candidate provenance is out-of-band in this report and the loader proof.

## 4. Loaded library and MPI runtime

- `readelf -d` on the candidate-built `guepier`: `NEEDED libalouette_core.so`
  and a RUNPATH whose coupling directory is
  `/tmp/opencode/alouette-cand-postfix-build/src`.
- `ldd` resolves `libalouette_core.so` to
  `/tmp/opencode/alouette-cand-postfix-build/src/libalouette_core.so`; its
  sha256 equals the candidate build's `b6cb3f93...` (`LOADED_CANDIDATE_SHA_MATCH=yes`).
- `LD_DEBUG=libs` shows the loader searching for `libalouette_core.so` and
  finding the candidate directory.
- `scripts/check-mpi-runtime.sh /tmp/opencode/guepier-build-candidate/guepier`
  prints PASS: one MPI runtime, the Alouette OpenMPI
  `openmpi-5.0.10-5yylz57...`; `guepier version` reports the same `mpi_runtime`.
- `guepier version` also runs the 1x1 slab probe: `seam=PASS`.

## 5. Test results

Fast set, `ctest -LE parity`, np as configured by each test, `OMP_NUM_THREADS=1`:

| Test | Result | Time |
|---|---|---|
| t.abi_version | Passed | 0.00 s |
| t.config_refusals | Passed | 0.46 s |
| t.one_point | **Failed** | 2.99 s |
| t.patch_series | Passed | 0.09 s |
| t.patch_series_copy | Passed | 0.04 s |
| t.one_runtime | Passed | 0.93 s |
| t.feedback_clock_dt | Passed | 3.49 s |
| t.sha256 | Passed | 0.00 s |
| t.rank_invariance | Passed | 5.90 s |
| t.t0_smoke | Passed | 6.79 s |

9/10 passed; `t.one_point` failed. Total 20.71 s.

Parity set, `ctest -L parity`:

| Test | Result | Time |
|---|---|---|
| t.parity_t_lambda | **Failed** | 118.34 s |
| t.parity_t_feedback | **Failed** | 54.48 s |
| t.restart_same_np | Passed | 371.45 s |

1/3 passed; the two exact-golden parity tests failed. Total 544.28 s.

Every failure is an exact-comparison mismatch of the reported scalar tables at
the last few ulp. No test aborted, no ABI/version refusal, no runtime mismatch.

## 6. The last-ulp scalar drift (P2 finding)

`t.one_point` reports 76 of 128 first-resolve `lambda_star` values differing
from the archived golden. Quantified in `one_point_drift.txt`: maximum absolute
difference `1.066e-14` on a value of 26.44, maximum relative difference
**4.031e-16** (about two ulp). The candidate and pinned dry runs are each
deterministic across repeated processes.

The drift is attributed to the **alouette source revision**, not to the build
procedure, the ABI or the loader:

- The existing pinned deployment build passes `t.one_point` (4.23 s).
- The pinned d6a8790 rebuilt from source with the exact candidate build
  procedure (`/tmp/opencode/alouette-pin-scratch-build`) also passes
  `t.one_point` (4.71 s).
- The candidate build from the same procedure fails it.
- Both builds use the same compiler, flags, guepier view, Kokkos and FFTW
  packages, and the candidate coupling explicitly pins `FftKind::C2C` (the
  pinned revision predates the r2c feature and is c2c-only), so the r2c default
  flip is not the cause. The drift comes from the committed thermal-cell /
  spectral / audit changes between `d6a8790` and `3648270`.

Important nuance: the **evolved fields are byte-identical to the archived
outputs**. `parity_output_hash_check.txt` shows the t_lambda and t_feedback
`micro/phi_000008.vti` and `macro/Cycle000008/proc000000.vtu` sha256 values
matching their goldens exactly. What changed is the reported scalar summary
(first-resolve `lambda*`, per-step `lambda_min`/`lambda_max`/`tau_max`, final
`T`/`lambda*`/`tau`), which now differs at a few ulp. `t.parity_t_lambda` and
`t.parity_t_feedback` use exact `!=` comparisons on those scalars, so they fail
even though the field payloads match.

This is a real P2 compatibility finding. The candidate is ABI-, lifecycle-,
loader- and one-runtime-compatible, and its evolved fields reproduce the
archive, but it is not bit-identical in the scalar goldens that guepier's exact
tests pin.

## 7. Claim map

The machine-readable map is `claim_map.json`; the table is `claim_map.md`.

| Claim | Status |
|---|---|
| ABI v2 integer and runtime version pairing | PASS |
| Config refusals | PASS |
| First resolve / served `lambda*` matches the golden exactly | **FAIL** (ulp) |
| Temperature law | PARTIAL (clock-dt PASS; exact parity FAIL at ulp; fields match) |
| Effective clock / T-feedback | PARTIAL (clock-dt PASS; exact parity FAIL at ulp; fields match) |
| Rank behaviour | PASS |
| Restart at the same np | PASS |
| One runtime and loaded candidate | PASS |
| SLOTH pins untouched | PASS |
| Archived field outputs byte-identical | PASS (additional observation) |
| T0 trajectory | LIMITED (`t.t0_smoke` only: 2 steps, threshold saturation) |
| Strong external T0 frozen revalidation | NOT CLAIMED (alouette-local `t.monotone_schedule` / ALOUETTE-MONO-1 was not run) |
| Guepier tree and pins untouched | PASS |

## 8. Disposition and next actions

- P2 **ABI / runtime / loaded-library compatibility is established** for the
  pair above.
- P2 **exact-golden parity is not established**: two tests fail on scalar
  last-ulp comparisons. This is not a blocker to be called a pass. The next
  decision belongs to guepier: re-pin the scalar goldens at the candidate
  revision, add a documented ulp tolerance to the scalar comparisons, or
  require alouette to restore bit-identical scalar reporting. That is a
  guepier tracked change and was deliberately not made here.
- The strong T0 frozen trajectory remains alouette-local; `t.t0_smoke` is
  explicitly weak and is not external T0 validation.
- P5 GPU and >=1024-rank work is unrelated and remains blocked.

## 9. Hygiene and limitations

- `git status --porcelain` in guepier is empty before and after; both
  submodules are clean; `deps.lock` and every pin are unchanged. No guepier
  tracked file, no alouette audit/plan/resolution document, no root evidence
  manifest and no ABI header was edited.
- No commit or push anywhere. No SLOTH push.
- The host was not fully idle (agent runtime and desktop; load about 3); no
  competing build/test process was present before each batch, and the runs were
  sequential. Timing is not a P2 claim.
- The guepier `alouette_commit=d6a8790` line in `version` is the pinned stamp,
  not the loaded candidate revision; the loaded library is proven by the
  RUNPATH, `ldd`, sha256 and `LD_DEBUG` evidence.
- No full alouette suite and no P4 remeasurement were run.

## 10. Evidence index

- Identity: `candidate_identity.txt`, `candidate_postfix.patch`,
  `candidate_git_status.txt`, `guepier_provenance.txt`.
- Environment: `env_alouette_candidate.txt`, `env_guepier_candidate.txt`,
  `build_configs.txt`.
- Builds: `build_alouette_candidate*.log`,
  `build_alouette_pin_scratch*.log`, `build_guepier_candidate*.log`,
  `build_guepier_pin_scratch*.log`.
- ABI: `abi_header_diff.txt`, `abi_header_raw_sha256.txt`,
  `abi_preprocessed_equality.txt`.
- Runtime: `candidate_so_linkage.txt`, `loaded_candidate_proof.txt`,
  `guepier_version_candidate.log`, `check_mpi_runtime_candidate.log`.
- Tests: `ctest_fast_candidate.log`, `ctest_parity_candidate.log`,
  `ctest_pinned_one_point.log`, `ctest_pin_scratch_one_point.log`.
- Drift: `dryrun_candidate*.log`, `dryrun_pinned*.log`,
  `one_point_drift.txt`, `parity_output_hash_check.txt`.
- Claim map: `claim_map.json`, `claim_map.md`.
- `README.txt` lists every command; `MANIFEST.md` pins every file by sha256.
