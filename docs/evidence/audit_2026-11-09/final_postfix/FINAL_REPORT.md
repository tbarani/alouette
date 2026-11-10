# Final post-fix validation report, 2026-11-10

This directory holds the first full two-tree verification logs at the final
post-fix source state. They supersede the earlier `final_default_2026-11-10.log`
and `final_mgis_2026-11-10.log` for current-state claims: those predate the
`cli.fft_selection` check, the `--fft c2c` CLI fix and the `fission_gas_run`
np>1 Allreduce fix.

Lane scope: full verification of the current uncommitted source state only.
No P2/guepier work, no P4 timing. Native environment only
(`source envAlouette.sh`), `OMP_NUM_THREADS=1`, sequential runs, no concurrent
build/test/MPI job during the suites.

## 1. Source identity

| Item | Value |
|---|---|
| Branch | `main` |
| HEAD | `3648270c9f61e2a8ed54347c4b500116802d2e4c` (`Close audit A08: document the 2/3 filter's scope and pin the cubic alias`) |
| `git diff HEAD` | sha256 `9527ac37a988948131a3e61288031b72e05e84a9aea4c58f558406d13bedf623`, 28619 bytes |
| Worktree | uncommitted audit docs/tests plus the verified post-fix changes below |
| `src/include` diff stat | `src/cli/fission_gas_run.cxx` 40 lines (pre-existing comment hunk + np>1 Allreduce fix), `src/cli/main.cxx` +2 (`--fft c2c`) |
| New test/check | `tests/test_mgis_collective_failures.cxx`, `scripts/check_cli_fft_selection.sh`, ctest `cli.fft_selection` |
| Full status | `source_identity.txt`; also in `git_checks.txt` |

The two production fixes whose presence this validation certifies:
`FftKind::C2C` assignment in both CLI front ends, and the fission-gas report's
per-field mean reductions moved outside the rank-0 guard. Both are present at
the captured source.

## 2. Builds

Both trees were reconfigured and rebuilt from the final CMake state:

```
source envAlouette.sh
export OMP_NUM_THREADS=1
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DALOUETTE_WITH_MGIS=OFF
cmake --build build -j8
cmake -S . -B build-mgis -DCMAKE_BUILD_TYPE=Release -DALOUETTE_WITH_MGIS=ON
cmake --build build-mgis -j8
```

| Tree | Configure | Build | Incremental wall | Warnings |
|---|---|---|---|---|
| `build/` (MGIS OFF) | exit 0 | exit 0 | 3 s | none |
| `build-mgis/` (MGIS ON) | exit 0 | exit 0 | 12 s | none |

Logs: `build_default_configure.log`, `build_default.log`,
`build_mgis_configure.log`, `build_mgis.log`, `build_exits.txt`.

## 3. Full suites

Run exactly through the two-phase targets, sequentially:

```
cmake --build build --target run-ctest
cmake --build build-mgis --target run-ctest
```

| Tree | Serial | MPI | Total | Serial wall | MPI wall | Target wall | Exit |
|---|---:|---:|---:|---:|---:|---:|---:|
| `build/` | 138/138 | 66/66 | **204/204** | 408.95 s | 239.20 s | 648 s | 0 |
| `build-mgis/` | 146/146 | 70/70 | **216/216** | 431.79 s | 247.39 s | 679 s | 0 |

No failures, no skipped entries in either log. Each total is one more than the
pre-fix baseline (203 default / 215 MGIS) because `cli.fft_selection` is new in
both trees. Logs: `ctest_default_full.log`, `ctest_mgis_full.log`,
`ctest_default_exit.txt`, `ctest_mgis_exit.txt`.

## 4. Targeted new/affected checks

```bash
ctest --test-dir build -R '^cli\.fft_selection$' --output-on-failure
ctest --test-dir build-mgis \
  -R '^mgis\.collective_failure_|^cli\.fft_selection$' --output-on-failure
```

| Command | Result | Wall |
|---|---|---|
| default `cli.fft_selection` | 1/1 passed | 6.18 s |
| MGIS `mgis.collective_failure_*` + `cli.fft_selection` | 7/7 passed | 8.41 s |

The MGIS set covers all six `mgis.collective_failure_*` entries (including the
two 3D cases) and the CLI FFT-selection check. Logs:
`ctest_targeted_cli_default.log`, `ctest_targeted_mgis.log`,
`ctest_targeted_exits.txt`.

## 5. Documentation and hygiene gates

| Gate | Command | Result |
|---|---|---|
| Doxygen | `./scripts/check_docs.sh` | PASS: doxygen is warning-clean (1.9.8) |
| Whitespace | `git diff --check` | clean |
| File convention | `git ls-files '*.cpp' '*.hpp'` | empty |
| Worktree | `git status --short` | recorded in `git_checks.txt`; the only addition from this lane is this evidence directory |

No tracked source, audit document, plan, resolution ledger or root evidence
manifest was edited. No commit or push.

## 6. Limitations

- The host was not fully idle (agent runtime and desktop; load about 2.7-3.3
  on 4 physical cores). The runs were strictly sequential and no competing
  build/test/MPI process was present at the suite starts; the suite wall times
  are therefore valid for this machine state, not a quiet-lab benchmark.
- No P2/guepier validation and no P4 timing were run in this lane.
- P5 GPU and >=1024-rank validation remain hardware-blocked and are not
  claimed.
- These logs certify the current uncommitted source state; they do not commit
  it.

## 7. Evidence files

`source_identity.txt`, `build_*.log`, `build_exits.txt`,
`ctest_default_full.log`, `ctest_mgis_full.log`, `ctest_*_exit.txt`,
`ctest_targeted_*.log`, `ctest_targeted_exits.txt`, `check_docs.log`,
`check_docs_exit.txt`, `git_checks.txt`, `quiet_machine.txt`, `README.txt`,
and `MANIFEST.md` (sha256 rows for every file here).
