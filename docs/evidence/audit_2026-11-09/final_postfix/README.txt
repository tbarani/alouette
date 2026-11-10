Final post-fix validation evidence README, 2026-11-10
=====================================================

This directory is the durable evidence for the final full two-tree
verification at the post-fix source state. It is the first full-suite record
that includes `cli.fft_selection`, the `--fft c2c` CLI fix and the
`fission_gas_run` np>1 Allreduce fix; the older `final_*_2026-11-10.log` files
predate those changes.

Environment: native alouette only. Every shell ran

    cd /home/tommy/projects/alouette
    source envAlouette.sh
    export OMP_NUM_THREADS=1

Sequential execution; no concurrent build/test/MPI job during the suites.

Contents
--------
- source_identity.txt        HEAD, branch, `git diff HEAD` sha256, status, fix presence.
- build_exits.txt            both configure/build exit statuses and incremental walls.
- build_default_configure.log, build_default.log
- build_mgis_configure.log, build_mgis.log
- ctest_default_full.log     the full default two-phase suite (138 serial + 66 MPI).
- ctest_default_exit.txt     target exit status and wall (648 s).
- ctest_mgis_full.log        the full MGIS two-phase suite (146 serial + 70 MPI).
- ctest_mgis_exit.txt        target exit status and wall (679 s).
- ctest_targeted_cli_default.log   `ctest -R '^cli\.fft_selection$'` in build/.
- ctest_targeted_mgis.log    `ctest -R '^mgis\.collective_failure_|^cli\.fft_selection$'` in build-mgis/.
- ctest_targeted_exits.txt   both targeted exit statuses.
- check_docs.log, check_docs_exit.txt   `./scripts/check_docs.sh` output (PASS).
- git_checks.txt             `git diff --check`, `git ls-files '*.cpp' '*.hpp'`, `git status --short`.
- quiet_machine.txt          uptime before the build/suite batch.
- FINAL_REPORT.md            the report and result table.
- MANIFEST.md                sha256 rows for every file here.

Exact commands
--------------
1. Identity

    git rev-parse HEAD
    git diff HEAD | sha256sum
    git status --short
    git diff --stat HEAD -- src/ include/

2. Reconfigure and rebuild both trees

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DALOUETTE_WITH_MGIS=OFF
    cmake --build build -j8
    cmake -S . -B build-mgis -DCMAKE_BUILD_TYPE=Release -DALOUETTE_WITH_MGIS=ON
    cmake --build build-mgis -j8

3. Full two-phase suites (sequential)

    cmake --build build --target run-ctest
    cmake --build build-mgis --target run-ctest

4. Documentation and git gates

    ./scripts/check_docs.sh
    git diff --check
    git ls-files '*.cpp' '*.hpp'
    git status --short

5. Targeted new/affected checks

    ctest --test-dir build -R '^cli\.fft_selection$' --output-on-failure
    ctest --test-dir build-mgis \
      -R '^mgis\.collective_failure_|^cli\.fft_selection$' --output-on-failure

Results
-------
- Default tree: 138 serial + 66 MPI = 204/204 passed; serial 408.95 s,
  MPI 239.20 s, target wall 648 s, exit 0.
- MGIS tree: 146 serial + 70 MPI = 216/216 passed; serial 431.79 s,
  MPI 247.39 s, target wall 679 s, exit 0.
- Targeted: default `cli.fft_selection` 1/1 (6.18 s); MGIS
  `mgis.collective_failure_*` + `cli.fft_selection` 7/7 (8.41 s).
- `check_docs.sh`: PASS, doxygen warning-clean (1.9.8).
- `git diff --check`: clean; `git ls-files '*.cpp' '*.hpp'`: empty.
- No commit or push; no tracked source/docs edited by this lane.
