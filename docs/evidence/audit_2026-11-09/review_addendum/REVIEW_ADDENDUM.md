# Review addendum to the P4/P1 evidence, 2026-11-10

This addendum responds to the oracle review of the P4 and P1 lanes. It adds
durable evidence only; it does not edit the existing P4/P2/final-postfix
manifests or reports, any tracked source, or any audit/plan document. No
commit or push. Native environment only (`source envAlouette.sh`,
`OMP_NUM_THREADS=1`), sequential runs.

## 1. The "already-converged seed" measurement was on the wrong fixture; a correct one is now recorded

The P4 W1b row used `tests/test_m4_iterate_guards mean|curl` as the
"already-converged seed" case. Those tests check the `mean` and `curl`
iteration-guard paths on their own fixtures; they do not express the A01
seed-acceptance path of the production cell. The oracle finding is correct: the
W1b row was not a valid demonstration of the intentional first projection.

A correct measurement is now archived under `equilibrium_seed/`. It uses only
the public `ThermalCell` API, with no production change:

- 32x32 grid, uniform `lambda_voxels = 2.0`, explicit `lambda_ref = 2.0`,
  `WillotFD`, harmonic faces, Anderson off;
- `set_applied_gradient({1, 0, 0})`, then `solve(50, 1e-12)`;
- the uniform flux has zero divergence, so the monitor eta is exactly 0 at the
  seed, which is the exact discrete solution.

A scratch driver was compiled against both trees and run five times each,
alternating B/C order (warm-up plus five measured samples; `equilibrium_seed/
samples.csv`). Results, identical on every sample:

| Build | Iterations | Converged | Residual | effective_xx | Wall median |
|---|---:|---|---:|---:|---:|
| B `8903118` | 1 | yes | 0 | 2 | 0.220 s |
| C current | 2 | yes | 0 | 2 | 0.230 s |

Baseline accepts the exact seed at the seed monitor (`it = 0`, one monitored
iteration). The candidate performs the intentional A01 first projection and
exits at `it = 1` (two monitored iterations). The returned state is the same:
zero residual and `effective_xx = 2`. The wall numbers are process/FFT-setup
dominated and are recorded for completeness, not as a speed claim.

The cell source is unchanged by the later CLI-only fixes: a recursive diff of
`src/homogenization/thermal` and `include/alouette/homogenization/thermal`
against the P4 candidate snapshot is empty (`equilibrium_seed/
source_identity_check.txt`).

Scratch driver, compile flags/link commands, binaries' hashes, logs and time
files are archived. **Disposition:** the P4 "already-converged seed"
measurement requirement is now **closed with correct evidence**. The driver is
an untracked scratch instrument, so the tracked suite still has no permanent
seed-acceptance regression; adding one would be a separate, optional test
change outside this evidence-only addendum.

## 2. Hang negative control is now durable

The `fission_gas_run` np>1 Allreduce fix was verified earlier; this addendum
archives the pre-fix hang and the fixed positive control under
`hang_negative_control/`, using the 4x8 params JSON already used by the CLI
check.

- **Pre-fix baseline CLI** (`/tmp/opencode/alouette-baseline-8903118/build/src/
  alouette`): `timeout -k 5 30 mpirun -x OMP_NUM_THREADS=1 -np 2 ...` exits
  **124** after printing `time` and `F`, with **0** `mean` lines. No processes
  left after the timeout (`ps_after_baseline.txt` is empty).
- **Fixed current CLI** (`build/src/alouette`): the same command exits **0**
  and prints **5** `mean` lines (`eta0`, `eta1`, `eta2`, `c_g`, `c_v`). No
  processes left (`ps_after_fixed.txt` is empty).

The optional phase-field c2c pre-fix negative control was also run through
`scripts/check_cli_fft_selection.sh` with the baseline CLI as its fourth
argument: the script prints 10 `ok` lines including
`ok negative control: the pre-fix CLI refuses --fft c2c at np=4`, and the
pre-fix child log carries the `HeffteBackendR2C ... = 3` ceiling.

Logs, exit codes, the params JSON and its sha256 are in
`hang_negative_control/`.

## 3. W5a is not a like-for-like checkpoint comparison

See `checkpoint_workload_note.md`. The baseline `test_checkpoint` driver
launches 12 workers; the candidate launches 13 because A09 added
`worker_overwrite` (`tests/test_checkpoint.cxx:848`). The archived P4 logs show
the 12/13 difference directly. W5a's medians therefore compare different work
and cannot be attributed to checkpoint cost. The controlled comparison is P4
W5b (identical 64x64, 200-step CLI workloads; none/warm/fresh variants;
39,240-byte payload), which shows no resolved write-cost signal. The A09
temp+rename hypothesis is not supported by that evidence.

## 4. Remaining open P4 items

- **Closed by this addendum:** the "already-converged seed" measurement
  (correct fixture now measured on B and C).
- **Recorded, not closed:** there is no tracked regression for the
  seed-acceptance path; the new measurement is an untracked scratch driver.
  A permanent check would be a test-only change if the maintainer wants it.
- **Recorded, not closed:** the W5a checkpoint comparison is not like-for-like;
  the P4 report's W5a delta should be read as mixed workload/setup, and the
  W5b variants are the checkpoint I/O evidence. No resolved write-cost signal
  exists at the 39,240-byte payload.
- The P4 r2c CLI defect was fixed after the P4 campaign; the final post-fix
  suite now covers it with `cli.fft_selection`. The P4 r2c measurements
  themselves used the measurement-only instruments and are unchanged.
- The P4 findings on the mechanics np=4 collective-guard cost and the r2c RSS
  bar at 256x256/np4 remain measured results, not open work.
- P5 GPU and >=1024-rank validation remain hardware-blocked.

## 5. Hygiene and source state

No tracked source, audit document, plan, resolution ledger, existing evidence
manifest/report or root manifest was edited by this lane. The only addition is
this `review_addendum/` directory. No commit or push. The runs were native-env
only and sequential; no full suite and no guepier work was repeated.

The source identity at the final-validation lane was `git diff HEAD` sha256
`9527ac37...`. At this addendum's close the whole-tree diff hash is
`53f79b3c00ddd2668f6316285b458ab0dfc598b5936f3328089e9490f5f8f62f`, because
`AGENTS.md` and some audit docs were updated by the orchestrator/system after
that lane; those are documentation changes, not this lane's. The source files
the measurements depend on are unchanged: `src/cli/main.cxx` sha256
`354a4f57...`, `src/cli/fission_gas_run.cxx` sha256 `29de2e38...`, and
`src/homogenization/thermal/ThermalCell.cxx` sha256 `b1c332e7...`; the thermal
tree is recursively identical to the P4 candidate snapshot.
