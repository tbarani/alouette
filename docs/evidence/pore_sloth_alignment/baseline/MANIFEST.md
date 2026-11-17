# Corrected pore-alignment baseline — 2026-11-16

## Latest result: reviewed W03 plus spatial extension

**268/268 default-tree tests passed**, in one `run-ctest` invocation:
169/169 serial (225.31 s), 99/99 MPI (990.10 s). Build diagnostics are
warning/error-free, Doxygen and whitespace checks passed. This includes
both the reviewed pointwise probe and `pore_migration.test6_step`.
Final logs and scope:
[`../w03_step/README.md`](../w03_step/README.md).
No MGIS result or external reference execution is claimed.

**Chronology note:** the W03 verification review subsequently corrected the
new test and its error metric. The full-suite logs below remain unmodified
historical evidence; they are not post-review suite runs. See
[`../w03_terms/REVIEW.md`](../w03_terms/REVIEW.md) for the corrections and
post-review focused checks.

## Historical outcome (after W03's first slice)

**267/267 default-tree tests passed; baseline green.**

| Phase | Result | Wall time |
|---|---|---|
| Serial (`run-ctest` phase 1, `ctest -j32 -LE mpi`) | 168/168 | 262.15 s |
| MPI (`run-ctest` phase 2, `ctest -j1 -L mpi`) | 99/99 | 989.63 s |
| Doxygen (`scripts/check_docs.sh`) | exit 0 | not recorded |
| Whitespace (`git diff --check`) | exit 0 | not recorded |

`run-ctest` returned 0. The extra serial entry is
`pore_migration.test6_terms` (W03's pointwise test6 probe); see
[`../w03_terms/`](../w03_terms/). Log:
`w03-green-20261116.log` (sha256
`9433e0d440a1d215e60101aac0e92956287bee512e9feca70079ec2b419cffda`).

## Previous outcome (after the MONO-1 disposition)

**266/266 default-tree tests passed.**

| Phase | Result | Wall time |
|---|---|---|
| Serial (`run-ctest` phase 1, `ctest -j32 -LE mpi`) | 167/167 | 233.77 s |
| MPI (`run-ctest` phase 2, `ctest -j1 -L mpi`) | 99/99 | 998.42 s |
| Doxygen (`scripts/check_docs.sh`) | exit 0 | not recorded |
| Whitespace (`git diff --check`) | exit 0 | not recorded |

`run-ctest` returned 0, so both phases ran in one invocation. The serial phase
now uses the detected physical cores (`ALOUETTE_CTEST_JOBS=32` on this
32-core/64-thread host, up from the hard-coded `-j4`); the MPI phase stays
sequential by default (`ALOUETTE_CTEST_MPI_JOBS=1`) to protect the wall-time
gate `m2.strong_scale`.

The `t.monotone_schedule` byte pin is now a **same-toolchain** contract. The
investigation (`../mono1_toolchain/`) showed the IC hash moves with FMA
contraction from the Kokkos target's `-march=skylake-avx512`; the frozen
reference matches no locally available toolchain, while the mean, phase
fraction and Lyapunov sequence are unchanged. The test always checks the
portable invariants and records the hashes; the frozen bytes are enforced only
under `ALOUETTE_MONOTONE_STRICT=1`, which still reports both `MISMATCH` here
(the negative control). No reference value was regenerated.

The green log is `w00-green-j32-20261116.log` in this directory.

## Earlier run (before the MONO-1 disposition; historical record)

**265/266 default-tree tests passed; baseline NOT green.**

| Phase | Result | Wall time |
|---|---|---|
| Serial (`run-ctest` first phase: `ctest -j4 -LE mpi`) | 166/167 | 515.84 s |
| MPI (separately launched `ctest -L mpi`) | 99/99 | 1091.78 s |
| Doxygen (`scripts/check_docs.sh`) | exit 0 | not recorded |
| Whitespace (`git diff --check`) | exit 0 | not recorded |

`run-ctest` returned 2 because the serial phase failed; its MPI phase was
therefore skipped. The separate MPI command completed successfully. These
are two phase runs, not a successful invocation of the full-suite target.

The sole failure was `t.monotone_schedule`:

| Frozen quantity | Computed FNV | Reference FNV |
|---|---|---|
| Initial condition | `0x3d81f6d7d83b7500` | `0xde6827f8c9cb2e93` |
| MONO-1 trajectory archive | `0x5fbafb5e32fcb6ca` | `0x4170ce4ef95557a7` |

The archive mismatch is identical to the pre-existing result documented in
`docs/STATUS_NONPERIODIC_BC_2026-11-16.md` under “Final verification”.
The energy-decrease checks and same-executable byte-reproducibility checks
passed, but neither excuses the frozen-reference mismatch. No frozen
reference was changed.

## Durable evidence

- `w00-green-j32-20261116.log` (sha256
  `5461658a2248de63b617313d8cdd466fd2f4fad25c0bbd73e086faaa2714f1b2`):
  the 266-test green `run-ctest` invocation, both phases.
- `w03-green-20261116.log` (sha256
  `9433e0d440a1d215e60101aac0e92956287bee512e9feca70079ec2b419cffda`):
  the 267-test green invocation including `pore_migration.test6_terms`.
- [`../mono1_toolchain/`](../mono1_toolchain/): the standalone IC probe, its
  recorded results and the toolchain analysis.

[`run_lnnewtkc/`](run_lnnewtkc/) contains the earlier, non-green run:

- `w00-full-suite-20261116.log`: serial-phase output and target failure.
- `w00-mpi-20261116.log`: separately executed MPI phase.
- `manifest.json`: SHA-256 identities of copied logs and capture-command
  return codes, including Doxygen and whitespace checks.
- `head.txt`, `branch.txt`, `status.txt`, `working-tree.patch`,
  `source_hashes.json`, `sources.tar.gz`: post-test working-tree identity.
- `CMakeCache.txt`, compiler/MPI/Python/CMake version records and executable
  shared-library resolution.
- The earlier build/focused logs, preserved for chronology only.

The captured HEAD is `4bfb7f9dbdfdfe585a49c64bd594b942e7c0134f`; the working tree
is dirty, so HEAD alone does not identify the tested implementation.

## Commands

Run from `/home/tb263902/projects/alouette`, with the existing Spack-view
`bin` first in `PATH`, `OMP_NUM_THREADS=1` and `OMP_PROC_BIND=false`:

```bash
cmake -S . -B build          # picks up ALOUETTE_CTEST_JOBS from the host
cmake --build build --target run-ctest
python3 docs/evidence/pore_sloth_alignment/capture_baseline.py
```

`ALOUETTE_CTEST_JOBS` (default: detected physical cores) and
`ALOUETTE_CTEST_MPI_JOBS` (default: 1) are cache variables. The capture script
saves already-produced test logs; it does not run the test suite. It does run
Doxygen and the whitespace check.

## Limits and remaining work

- The snapshot was captured **after** testing, not frozen before the run.
  The green run was made after the MONO-1 test change and the CMake job-count
  change; the earlier snapshot does not contain them.
- The earlier 62/62 focused run overlapped source edits/rebuilds. It is not
  evidence for a single fixed working tree.
- No fresh configure from an empty build directory, isolated Python-OFF
  shared-library build or MGIS suite was performed in this run.
- Historical source/evidence files outside this capture are not silently
  overwritten; `.worktrees/` is excluded from the source snapshot.
- **W00 is closed for the default tree:** 266/266, both phases in one
  `run-ctest` invocation. The MGIS tree has not been re-run.
- **W01 is paused by user instruction:** do not build or run SLOTH.
  No reference build or execution was launched.
- W03/fixture freeze and later physics changes remain unstarted.
