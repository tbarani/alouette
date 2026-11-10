# P4 performance report, 2026-11-10

This report records the locally executable Phase 1 P4 work of
`docs/PLAN_AUDIT_2026-11-09_COVERAGE.md` §8, following the handover in
`docs/PLAN_AUDIT_2026-11-09_REMAINING_WORK.md`. It is measurement evidence, not
a documentation reconciliation: the audit, coverage plan, resolution ledger and
root evidence manifest are owned by the orchestrator and were not edited.

Everything was run in the native alouette environment
(`source envAlouette.sh`), never the coupling environment, sequentially, with no
concurrent build, test or benchmark. Volatile work lived in
`/tmp/opencode/p4_2026-11-10/`.

## 1. Source identity and builds

| Item | Value |
|---|---|
| Candidate C | `main` @ `3648270c9f61e2a8ed54347c4b500116802d2e4c` plus uncommitted docs/tests and one comment-only hunk in `src/cli/fission_gas_run.cxx` (`+2` comment lines) |
| Candidate patch | `candidate.patch`, 23830 bytes, sha256 `1115e755aeeb403972835622ba6ecdf6d766864460fe401d5ac7289fea1bf80e` |
| Baseline B | `/tmp/opencode/alouette-baseline-8903118` @ `89031182f07986e9f612fa024d004854ea2c46fe`, clean before and after |
| Candidate build | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DALOUETTE_WITH_MGIS=OFF`; exit 0. `cmake --build build -j8`; exit 0 (incremental, 3 s, already current) |
| Baseline build | same commands in the baseline worktree, with CMAKE_PREFIX_PATH pointing at the main repo's spack view; configure exit 0, full build exit 0 (99 s) |
| Toolchain | g++ 13.3.0, cmake 3.28.6, OpenMPI 4.1.8, Python 3.14.5 |
| Host | 4 physical cores, 8 logical; `OMP_NUM_THREADS=1` everywhere except W4b np=1 OMP=4 (`OMP_PROC_BIND=false`) |
| FFT default | r2c (`src/cli/main.cxx:220`); the frozen CLI's `--fft c2c` is defective, see §7 |
| Filesystems | `/home/tommy` ecryptfs over `/dev/nvme0n1p5` ext4 (94% used); `/tmp` on the same ext4 root |

The build and configure logs are `build_candidate*.log` and
`build_baseline*.log`. No `ctest` suite was run: the task scoped P4 to direct
binaries and examples, and the full-suite requirement belongs to the final
verification, not this lane.

No production behaviour was changed. The candidate tree was frozen for the
whole campaign. The one real defect found (§7) is reported with a proposed
patch and was not applied.

## 2. Workload matrix and inapplicable cells

The frozen matrix is in `samples.csv`; `run_meta.csv` records each run's full
argv, cwd, np, OMP and launcher-only RSS. The tags are
`row__build__sN`, with `s0` the unmeasured warm-up.

| Workload | Configurations measured | Purpose |
|---|---|---|
| W1a `test_collective_validation` | np=1, np=2; B,C | small collective-guard cell |
| W1b `test_m4_iterate_guards` | `mean`, `curl`; C only | A01 already-converged seed: extra projection is a behaviour change |
| W1c `test_m4_rank_invariance` | np=1 anchor, np=2, np=4; B,C | fixed work per rank; np=1 anchor runs first in every sample |
| W1d coordinated refusals | `mechanics_nan_coordinated`, `mechanics_property_coordinated`, `output_provider_throw`, `nan-mpi`; C only, np=2 | A03 refusal paths |
| W2a thermal gates | `m4.contrast_1e4`, `m4.laminate_2d`, `m4.anderson`; np=1; B,C | larger thermal solve |
| W2b `examples/thermal_cell` | np=1, np=2, np=4; B,C | thermal cell at rank counts |
| W3a elastic gates | `m5.bounds contrast`, `m5.laminate exact`, `m5.laminate teeth`; np=1; B,C | larger elastic solve |
| W3b candidate-only | `m5.mean_stress_consistent`, `m5.iterate_guards`; np=1; C | A01/A02 regressions |
| W3c `examples/mechanics_cell` | np=1, np=2, np=4; B,C | elastic cell at rank counts |
| W4 phase field | `model_pf_256.json` (256x256, L=2pi), 1000 steps, dt=0.05, seed 12345, `--fft r2c`; np=1/2/4; B,C | FFT-dominated phase-field workload |
| W4b r2c/c2c | same W4 command, np=1, OMP=4, `--fft r2c` vs `c2c`; B,C | r2c worth-it comparison |
| W5a `test_checkpoint` | one np=1 process (self-launches its own mpiruns); B,C | checkpoint driver triage |
| W5b CLI checkpoint | 64x64 `spinodal_ch`, 200 steps; np=1/2/4; variants none / warm overwrite / fresh file; B,C | controlled checkpoint I/O |
| T1 triage | `test_fft_roundtrip`, CLI `--steps 0`; np=1; B,C | fft.roundtrip launch-floor triage |

Cells stated inapplicable before timing, with their reasons:

- **m4/m5 gate binaries are serial-only.** They are written for a full
  single-rank voxel field and abort under `mpirun`; the multi-rank thermal and
  elastic cells are therefore measured through `examples/thermal_cell` and
  `examples/mechanics_cell`.
- **A03 fixtures are np=1/2 only.** `runtime.collective_validation`'s A03
  cases have no np=4 variant; only np=2 is meaningful for the rank-local
  refusal.
- **`test_checkpoint` is self-launching.** It spawns its own 12 mpiruns; it was
  run directly, never wrapped in an outer mpirun, and its wall is
  launcher-dominated by construction.
- **OMP=4 only at W4b np=1.** Every other row is `OMP_NUM_THREADS=1`.
- **np=8 not run.** This box has 4 physical cores (8 hyperthreads); np=8 needs
  oversubscription and would measure hyperthread contention, not scaling.
- **MGIS tree out of P4 scope** (ALOUETTE_WITH_MGIS=OFF for both builds).
- **3D optional workload not run.** No 3D P4 row was required; the budget was
  spent on the prescribed 2D matrix and the triage.

## 3. Protocol and sample counts

- One unmeasured warm-up per row/config/build, with the build order alternating
  by group.
- Five measured samples per row/config/build. The build order alternates by
  sample parity: B first on odd samples, C first on even samples on the main
  round; the confirmation round runs its warm-up C then B and its samples in the
  same parity rule. The actual order is recorded in the `order_index` column.
- Everything is strictly sequential; `batch_state.log` records uptime and a
  process-name scan at every group start. No competing
  mpirun/mpiexec/ctest/cmake/make process was present. The host still ran the
  agent runtime and desktop applications (load average about 2-2.6 on 4 cores);
  that is recorded, not hidden, and is the reason for alternating order and
  median/spread reporting.
- np=1 runs use `/usr/bin/time -v -o job.time`. np>1 runs wrap
  `mpirun -x OMP_NUM_THREADS=1 -np N` around a per-rank
  `/usr/bin/time -v -o rss.$OMPI_COMM_WORLD_RANK`; the outer job.time is the
  launcher wall and its RSS is labelled **launcher-only** in `run_meta.csv`.
  `rss_kB_per_rank` is the maximum rank RSS; `sum_rss_kB` is the rank sum.
- Counts: main matrix 76 step/configs = 456 runs (76 warm-up + 380 measured);
  confirmation 14 step/configs = 84 runs (14 + 70); fixed-CLI W4b 4
  step/configs = 24 runs (4 + 20). Every main/confirm/W4b-fixed run exited 0.
  Auxiliary 512x512/256x256 r2c/c2c runs and the two canonical bench runs are
  additional and are listed in their own CSVs/logs.

## 4. Numerical validation before timing comparison

- W4 and W4b (fixed instrument): the rank-0 `Lyapunov F` and `field 0 mean`
  printed strings are **byte-identical** between B and C and across np=1/2/4
  and r2c/c2c. W4 values: `F = 4.18876876004`, mean =
  `0.000221847818466`; cross-build and cross-np relative differences are 0.0 in
  `validation.json`.
- W5b: `F = 6.27723884696`, mean = `0.000645090945181` on every variant, build
  and rank count, identical strings.
- W1c, W1a, W2a, W3a and W5a exited 0, so their internal numerical assertions
  (mean strain, effective properties, exact laminates, byte-exact restarts)
  passed on both builds.
- W1d's four coordinated-refusal modes exited 0 on C and printed the expected
  `rank`-tagged diagnostics.
- A01 behaviour change: `test_m4_iterate_guards mean|curl` takes
  **2 iterations** on an already-converged seed in the candidate (the first
  projected iterate is required). There is no baseline binary (the test was
  added by the audit closure), so this is reported as an intentional behaviour
  change, not as a speed ratio. The fixed-work rows above are all converged
  iterative solves, not seed-only cases.
- Iteration counts for the elastic example are identical B/C: 38, 37, 37, 36,
  36 for the five loads. The thermal example's returned properties are identical
  B/C.

## 5. Summary table

Full table, including RSS and every row, is `summary.md` / `summary.json`.
Medians (seconds) and candidate-minus-baseline deltas on the main round; the
pooled column includes the confirmation round where one exists.

| Row | B median | C median | delta main % | delta pooled % |
|---|---:|---:|---:|---:|
| W1a tcv np1 | 0.210 | 0.190 | -9.5 | -9.5 |
| W1a tcv np2 | 0.210 | 0.230 | +9.5 | +9.5 |
| W1c rank np1 | 0.240 | 0.220 | -8.3 | -8.3 |
| W1c rank np2 | 0.240 | 0.230 | -4.2 | -4.2 |
| W1c rank np4 | 0.260 | 0.240 | -7.7 | -7.7 |
| W2a m4 contrast | 0.530 | 0.530 | 0.0 | 0.0 |
| W2a m4 laminate | 2.290 | 2.320 | +1.3 | +1.3 |
| W2a m4 anderson | 0.650 | 0.650 | 0.0 | +0.7 |
| W2b thermal np1 | 0.890 | 0.850 | -4.5 | -4.5 |
| W2b thermal np2 | 0.640 | 0.650 | +1.6 | +1.6 |
| W2b thermal np4 | 0.500 | 0.560 | +12.0 | +0.9 |
| W3a m5 contrast | 19.010 | 19.250 | +1.3 | +1.3 |
| W3a m5 laminate exact | 11.280 | 11.730 | +4.0 | +4.0 |
| W3a m5 laminate teeth | 4.090 | 4.070 | -0.5 | -0.5 |
| W3c mechanics np1 | 1.320 | 1.290 | -2.3 | -2.3 |
| W3c mechanics np2 | 0.830 | 0.820 | -1.2 | -1.2 |
| W3c mechanics np4 | 0.630 | 0.710 | **+12.7** | **+12.6** |
| W4 pf256 np1 | 10.150 | 10.180 | +0.3 | +0.3 |
| W4 pf256 np2 | 6.220 | 6.170 | -0.8 | -0.8 |
| W4 pf256 np4 | 4.370 | 4.520 | +3.4 | +3.4 |
| W5a checkpoint | 3.430 | 3.670 | +7.0 | +7.4 |
| T1 fft.roundtrip | 0.200 | 0.200 | 0.0 | 0.0 |
| T1 CLI steps 0 | 0.220 | 0.230 | +4.5 | +4.5 |

Sub-second rows carry 10-60% spreads; only the repeatable rows below are
treated as changes.

## 6. Timing triage

The threshold was stated before measurement: a **repeatable >10% slowdown** is
a triage item, never a correctness failure. Repeatability is judged on the
main round, the confirmation round and the pooled distributions, not on an
aggregate suite total.

### 6.1 `fft.roundtrip` (+32.4% preliminary) - non-repeatable preliminary observation

Controlled np=1, OMP=1: B median 0.200 s, C median 0.200 s, delta 0.0% in the
main round; B 0.200 s, C 0.200 s, delta 0.0% in the confirmation round
(pooled 0.0%). The CLI `--steps 0` launch floor is 0.220 s (B) and 0.230 s (C),
the same order as the whole test: this entry is launch-dominated at about 0.2 s
and cannot support a 32.4% compute claim. The preliminary 0.370/0.490 figures
were not reproduced. No 20-run follow-up was needed because the change is not
repeatable and is below the trigger.

### 6.2 `test_checkpoint` (+11.5% preliminary) - not confirmed as a >10% repeatable slowdown

Controlled direct run (never wrapped in mpirun): main B 3.430 s to C 3.670 s,
+7.0%, ranges B [3.29,3.70] and C [3.64,3.91] overlap slightly; confirmation
B 3.420 s to C 3.820 s, +11.7%, ranges B [3.39,3.47] and C [3.66,3.88] are
separated; pooled B 3.425 s to C 3.680 s, **+7.4%**, below the 10% trigger.
The candidate is consistently in the slower direction, but the pooled median
does not confirm the preliminary magnitude as a repeatable >10% slowdown.

The A09 temporary-file/rename hypothesis is **not supported** by the
controlled W5b write path. The 64x64 checkpoint is 39,240 bytes for every
build, rank count and variant. The warm-overwrite minus no-checkpoint medians
are: np=1 B +0.0%, C -11.8%; np=2 B +7.1%, C +0.0%; np=4 B +14.3%, C +10.0%;
the fresh-file minus no-checkpoint medians are np=1 B +6.7%, C -11.8%; np=2
B +3.6%, C +3.6%; np=4 B +14.3%, C +23.3%. These sub-second rows have
10-60% spreads, the sign is not consistent across rank counts, and the absolute
write is 39 kB (four writes per run). No repeatable write cost is visible at
this payload. The residual `test_checkpoint` direction therefore sits in the
driver's repeated launcher/setup sequence, not in the measured A09 write path.
Disposition: **non-repeatable preliminary observation as a >10% change**; the
small consistent direction is recorded, not attributed.

### 6.3 `m4.anderson` (1.450 to 1.170 preliminary) - non-repeatable preliminary observation

Controlled np=1: main B 0.650 s, C 0.650 s, 0.0%; confirmation B 0.740 s,
C 0.730 s, -1.4%; pooled +0.7%. The printed algorithm evidence is identical
B/C on all five samples: AA iterations 139, plain iterations 942, speedup
6.777, AA final eta 9.120447e-09, plain final eta 9.990726e-09, lambda*
relative difference 1.439e-10. There is no algorithmic change to explain a
speedup, and the controlled timings do not reproduce one. The preliminary
1.450/1.170 pair was a contended observation.

### 6.4 Additional repeatable >10% change: `examples/mechanics_cell` np=4 - supported cause

Main B 0.630 s to C 0.710 s, +12.7%; confirmation B 0.640 s to C 0.730 s,
+14.1%; pooled +12.6%. The iteration counts are identical B/C (38/37/37/36/36),
so this is **not** extra solver work. At np=1 the candidate is -2.3% and at
np=2 -1.2% (within noise); the slowdown appears only at np=4, where a
collective is paid. The A03 fix added one `core::collective_guard` (one
`MPI_Allreduce`) around every constitutive evaluation in
`MechanicsCell::assemble_polarisation`. With ~184 law evaluations per example
run, the measured +0.07-0.08 s is about 0.4 ms per guarded evaluation at
np=4. Disposition: **repeatable change with supported cause** - the measurable
cost of the added collective guard, zero at np=1, consistent with the P4
question about guard cost. It is not a correctness regression and no guard was
removed for timing.

The other sub-second >10% medians in one round (thermal np4 +12.0% then -10.0%;
W5b np1 none +13.3% then -3.2%; W5b np4 fresh +15.6% then pooled +9.0%)
changed sign or fell below the trigger in the confirmation round and are
classified as non-repeatable.

## 7. r2c versus c2c, and a real CLI defect

### 7.1 Defect: `--fft c2c` never selects C2C

The r2c flip commit `d90222c` changed the CLI default from `C2C` to `R2C` but
did not add an explicit C2C assignment for `--fft c2c`. The current block
(`src/cli/main.cxx:274`) is:

```cpp
alouette::FftKind fft_kind = alouette::FftKind::R2C;
if (fft_name == "r2c") {
  fft_kind = alouette::FftKind::R2C;
} else if (fft_name != "c2c") {
  ... unknown-value error ...
}
```

so `--fft c2c` passes validation and silently runs r2c. This is present in the
baseline `8903118` too (the flip is older), so it is not a candidate
regression. It invalidates every post-flip CLI-based r2c/c2c comparison,
including the W4b rows of the frozen-CLI campaign and the canonical
`scripts/bench_r2c.sh` (both sides were r2c). It also contradicts the
documented "c2c is one flag away" claim.

Reproduction: on a 4x8 grid at np=4, the frozen CLI's `--fft c2c` exits 2 with
the **r2c** rank-ceiling message (`min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny) = 3`),
which c2c would not enforce; the frozen `--fft r2c` exits 2 as expected.
With the measurement instrument (below), `--fft c2c` exits 0 and `--fft r2c`
still exits 2. Logs: `fft_discriminator/`.

Proposed smallest fix, archived as `c2c_cli_fix.patch` and **not applied** to
the frozen tree:

```cpp
    } else if (fft_name == "c2c") {
      fft_kind = alouette::FftKind::C2C;
```

### 7.2 Measurement-only instrument

To respect the source freeze, the fix was applied only to /tmp copies of
`src/cli/main.cxx` (candidate and baseline), compiled with each build tree's
flags and linked against that tree's `libalouette_core.a`. The instrument is
`/tmp/opencode/p4_2026-11-10/cli_fixed/alouette_c2c_{C,B}`. It changes no
library code and no measurement row outside W4b/bench_r2c.

### 7.3 Results

Frozen W4b workload, 256x256, 1000 steps, np=1, OMP=4 (5 alternating samples):

| Build | r2c median | c2c median | wall ratio | wall bar <=0.8 | r2c RSS | c2c RSS | RSS ratio | RSS bar <=0.75 |
|---|---:|---:|---:|---|---:|---:|---:|---|
| B | 6.90 s | 11.86 s | 0.582 | PASS | 29028 kB | 35496 kB | 0.818 | FAIL |
| C | 7.00 s | 11.79 s | 0.594 | PASS | 29048 kB | 35576 kB | 0.817 | FAIL |

The r2c wall advantage is real: 1.72x (B) and 1.68x (C), inside the design
note's 1.4-1.8x OMP=4 range. The 0.75 RSS bar is not met at this 256x256,
single-field payload (0.817-0.818; about -18% RSS, inside the note's reported
-10..-35% range but not at its best end).

Canonical `scripts/bench_r2c.sh`, 512x512, 1000 steps, OMP=1:

| Build | np | r2c | c2c | wall ratio | wall bar | RSS ratio | RSS bar |
|---|---:|---:|---:|---:|---|---:|---|
| B | 1 | 44.78 s | 91.02 s | 0.492 | PASS | 0.680 | PASS |
| B | 4 | 20.85 s | 40.49 s | 0.515 | PASS | 0.828 | FAIL |
| C | 1 | 45.09 s | 95.72 s | 0.471 | PASS | 0.674 | PASS |
| C | 4 | 20.56 s | 41.20 s | 0.499 | PASS | 0.827 | FAIL |

The documented wall advantage reproduces strongly (2.0-2.1x at np=1, 1.9-2.0x
at np=4), and the RSS bar passes at 512x512 np=1 (0.674-0.680) but not at
np=4 (0.827-0.828). The earlier "no advantage" reading from the frozen CLI is
explained entirely by the `--fft c2c` defect, not by the workload.

Consequence for the documentation: the design note's wall claim stands once
the CLI selects c2c; its RSS claim is directionally reproduced but the
coverage plan's 0.75 bar is not universal across np and payload size.

## 8. Checkpoint I/O conditions

- Payload: 64x64, one field, 200 steps, `dt=0.05`, seed 12345, r2c; checkpoint
  file **39,240 bytes** on every build, rank count and variant (identical
  `bytes` sets in `checkpoint_files.csv` and `validation.json`).
- Filesystem: ecryptfs over ext4 (94% used); checkpoint files under
  `/tmp/opencode/p4_2026-11-10` on the ext4 root. `df -T` is in `env.txt`.
- Cache policy: one warm-up run per variant/build/rank before the measured
  samples; `sync` executed before every W5b run (harness source is archived).
  `drop_caches` was not possible without root, so the runs are warm-cache by
  construction, not cold-cache.
- `h5dump -H` headers for warm and fresh files at np=1/2/4 on both builds are
  in `h5dump/`; they show the expected root attributes and the `(1, 64, 64)`
  global dataset shape per field.
- No power-loss durability claim is made. A successful overwrite and a
  byte-identical reload do not establish interrupted-write recovery.

## 9. Coverage plan §8 checklist

| §8 requirement | Status in this lane |
|---|---|
| Small collective-sensitive cell | Done: W1a np=1/2, W1c np=1/2/4, W1d np=2 refusals; W1b A01 behaviour reported |
| Already-converged seed / first projection | Done, candidate-only: 2 iterations on `mean` and `curl`, reported as behaviour change, not speed |
| Larger thermal cell, fixed work and result | Done: m4 gates np=1; `thermal_cell` np=1/2/4; identical returned properties |
| Larger elastic cell, iterations and result | Done: m5 gates np=1; `mechanics_cell` np=1/2/4; identical iteration counts and results |
| FFT-dominated phase field, np=1/2/4 | Done: W4, exact identical F/mean across builds and ranks |
| r2c versus c2c, np=1, OMP=4 | Done with the measurement instrument; wall bar PASS, RSS bar FAIL at the frozen payload; canonical OMP=1 bench also recorded |
| Checkpoint size, filesystem, cache, correctness | Done: 39,240 B, ecryptfs/ext4, warm cache, h5dump; no durability claim |
| np=1/2/4, OMP=1; separate OMP=4 case | Done except the stated inapplicable cells; OMP=4 only W4b np=1 |
| Warm-up and >=5 measured samples, alternating order | Done: 380 + 70 + 20 measured samples; order in `order_index` |
| Preserve every sample and exit status | Done: all raw logs and time files; zero nonzero exits in measured runs |
| Wall, iterations, numerical comparisons, RSS, environment | Done; launcher RSS labelled separately |
| Median and spread, fixed work vs convergence | Done: `summary.json`/`summary.md`; all rows fixed work; no tolerance-stop totals are compared |
| Triage `fft.roundtrip`, `test_checkpoint`, `m4.anderson` | Done: two non-repeatable preliminary observations; checkpoint below the pooled trigger and A09 not supported |
| Additional repeatable >10% change | `mechanics_cell` np=4, supported cause: A03 collective guard |
| Do not remove guards for timing | No guard removed; the guard is the measured cost |
| GPU / >=1024 ranks | **Blocked, not run, not claimed** |

Remaining limitations, stated rather than hidden:

- The host was not fully idle (agent runtime and desktop; load 2-2.6 on 4
  physical cores). Alternating order and medians mitigate it; sub-second rows
  still carry 10-60% spreads and are not used for changes.
- `checkpoint` timing is warm-cache; cold-cache and power-loss recovery are not
  tested.
- The r2c/c2c comparison required a measurement-only CLI instrument because of
  the defect in §7.1. The frozen tree was not modified.
- 3D, MGIS and np=8/GPU/large-rank work are out of this lane.

## 10. Evidence layout

`README.txt` lists every command. Raw per-run output is in `logs/` and the
matching `/usr/bin/time -v` files in `time/`; `run_meta.csv` carries the exact
argv and launcher RSS. `samples.csv`, `confirm/samples.csv`,
`w4b_fixed/samples.csv`, `summary.json`, `summary.md` and `validation.json` are
the machine-readable results. `MANIFEST.md` pins every file's sha256.
