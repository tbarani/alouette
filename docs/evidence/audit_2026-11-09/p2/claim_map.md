# P2 external claim map (2026-11-10)

Pair: guepier `fc43998` (clean) x alouette `3648270` + uncommitted postfix patch `9527ac37...`.

| Claim | Test / command | Status | Evidence |
|---|---|---|---|
| ABI v2 integer and runtime version pairing | t.abi_version; guepier version; header preprocess diff | **PASS** | ctest_fast_candidate.log: t.abi_version Passed; guepier_version_candidate.log: abi_check=PASS, alouette_version=alouette-micro/2, alouette_abi=2; abi_preprocessed_equality.txt: PREPROCESSED_EQUAL=yes; ALOUETTE_MICRO_ABI_VERSION=2 in both headers; deps.lock ALOUETTE_ABI=2 |
| Config refusals and the three valid configs | t.config_refusals | **PASS** | ctest_fast_candidate.log: t.config_refusals Passed (0.46 s) |
| First resolve / served lambda* matches the archived golden exactly | t.one_point (driver.py first-resolve) | **FAIL** | ctest_fast_candidate.log: t.one_point FAILED; 76 of 128 values differ; one_point_drift.txt: max abs 1.066e-14, max rel 4.031e-16; ctest_pin_scratch_one_point.log: pinned d6a8790 rebuilt by the same procedure PASSES; ctest_pinned_one_point.log: existing pinned deployment build PASSES |
| Temperature law | t.feedback_clock_dt; t.parity_t_lambda | **PARTIAL** | ctest_fast_candidate.log: t.feedback_clock_dt Passed (3.49 s); ctest_parity_candidate.log: t.parity_t_lambda FAILED on exact step lambda_min/max and final lambda*/T at ulp; parity_output_hash_check.txt: micro phi and macro vtu hashes match the golden |
| Effective clock / T-feedback | t.feedback_clock_dt; t.parity_t_feedback | **PARTIAL** | ctest_fast_candidate.log: t.feedback_clock_dt Passed; ctest_parity_candidate.log: t.parity_t_feedback FAILED on exact step lambda_*/tau_max and final tau at ulp; parity_output_hash_check.txt: micro phi and macro vtu hashes match the golden |
| Rank behaviour (first resolve bit-exact at np 1, 2, 4) | t.rank_invariance | **PASS** | ctest_fast_candidate.log: t.rank_invariance Passed (5.90 s) |
| Restart at the same np | t.restart_same_np | **PASS** | ctest_parity_candidate.log: t.restart_same_np Passed (371.45 s) |
| One MPI runtime and the loaded library is the candidate | t.one_runtime; readelf/ldd/LD_DEBUG; sha256; check-mpi-runtime.sh | **PASS** | ctest_fast_candidate.log: t.one_runtime Passed; loaded_candidate_proof.txt: NEEDED libalouette_core.so; RUNPATH includes the candidate build; ldd resolves to it; LOADED_CANDIDATE_SHA_MATCH=yes; check_mpi_runtime_candidate.log: PASS, one MPI runtime (openmpi 5.0.10 5yylz57); guepier_version_candidate.log: mpi_runtime=...5yylz57... |
| SLOTH patch series and pins untouched | t.patch_series; t.patch_series_copy; t.sha256; git status | **PASS** | ctest_fast_candidate.log: t.patch_series, t.patch_series_copy, t.sha256 all Passed; guepier_provenance.txt: deps.lock hash unchanged, both submodules clean, app worktree clean |
| Archived micro/macro field outputs are byte-identical | sha256 of the parity run's micro/phi_000008.vti and macro/Cycle000008/proc000000.vtu vs the goldens | **PASS** | parity_output_hash_check.txt: all four hashes match the t_lambda and t_feedback goldens |
| T0 trajectory | t.t0_smoke | **LIMITED** | ctest_fast_candidate.log: t.t0_smoke Passed (6.79 s) |
| Strong external T0 frozen-trajectory revalidation | not run | **NOT CLAIMED** | The archived T0 family is alouette-local: t.monotone_schedule and the ALOUETTE-MONO-1 archive; it was not run in P2. |
| Guepier tracked tree and pins untouched | git status --porcelain; git submodule status; deps.lock sha256 | **PASS** | guepier_provenance.txt: clean app worktree, clean deps/alouette and deps/sloth, deps.lock sha256 62246ef6...; pins unchanged |

## Detailed notes

### abi_v2_version_pairing (PASS)
Raw header hashes differ only by the documented comment/doc block; the preprocessed surface is byte-identical.

### first_resolve_lambda_star (FAIL)
The candidate revision's thermal/cell arithmetic drifts by a few ulp; the evolved fields still hash-match the archived outputs (see archived_field_outputs).
Next action: Guepier must decide: re-pin the scalar goldens at the candidate revision, add a documented ulp tolerance, or require alouette bit-identical scalar reporting. This is a guepier tracked change and was not made here.

### temperature_law (PARTIAL)
The clock-dt logic and the evolved fields are consistent; the exact scalar golden is not bit-identical.

### effective_clock (PARTIAL)
Same last-ulp scalar drift as the temperature law; the field outputs are byte-identical.

### restart_same_np (PASS)
Same-np only, as the v0.1 contract states.

### archived_field_outputs (PASS)
This is an additional observation, not a named guepier test; the exact scalar golden tests still fail.

### t0_trajectory (LIMITED)
2-step smoke with the demo's mean-0.30 threshold saturation; explicitly weak. This is not the frozen T0 revalidation.

### strong_t0_frozen_revalidation (NOT CLAIMED)
Must not be inferred from t.t0_smoke.
