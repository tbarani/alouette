P2 external-validation evidence README, 2026-11-10
====================================================

This directory is the durable P2 evidence for the 2026-11-09 audit coverage
work. The native P4 lane is complete; this P2 lane starts after it.

ENVIRONMENT RULE: every P2 shell used ONLY
`source /home/tommy/projects/guepier/scripts/env.sh`. No envAlouette.sh and no
coupling environment was sourced in these shells. One environment per shell;
all builds and tests ran sequentially on a machine with no competing
build/test process (the agent runtime/desktop load is recorded, not hidden).

Contents
--------
- candidate_identity.txt       alouette HEAD/status/patch hashes and the snapshot.
- candidate_postfix.patch      `git diff HEAD` of the candidate worktree.
- candidate_git_status.txt     `git status --porcelain`.
- guepier_provenance.txt       guepier HEAD/status, submodules, deps.lock hash, pins.
- env_alouette_candidate.txt   the guepier-env shell that built the candidate.
- env_guepier_candidate.txt    the guepier-env shell that built the app.
- build_configs.txt            CMake caches for candidate, pinned control and app.
- build_alouette_candidate*.log, build_alouette_pin_scratch*.log,
  build_guepier_candidate*.log, build_guepier_pin_scratch*.log
                               configure/build logs.
- libalouette_core.so.sha256, libalouette_pin_scratch.so.sha256
- abi_header_diff.txt, abi_header_raw_sha256.txt, abi_preprocessed_equality.txt
- candidate_so_linkage.txt     readelf/ldd of the candidate .so.
- loaded_candidate_proof.txt   readelf/ldd/LD_DEBUG/sha256 proof of the loaded app.
- guepier_version_candidate.log, check_mpi_runtime_candidate.log
- ctest_fast_candidate.log, ctest_parity_candidate.log
- ctest_pinned_one_point.log, ctest_pin_scratch_one_point.log
- dryrun_candidate*.log, dryrun_pinned*.log, one_point_drift.txt
- parity_output_hash_check.txt
- claim_map.json, claim_map.md
- P2_REPORT.md
- MANIFEST.md                   sha256 rows for every file here.
- quiet_machine_*.txt          uptime captures before the test batches.

Commands, in execution order
----------------------------
All commands below were run with `set -euo pipefail`; where a test was expected
to fail, the exit status was captured explicitly.

1. Alouette identity and snapshot (plain shell; no build env needed)

    cd /home/tommy/projects/alouette
    P2=docs/evidence/audit_2026-11-09/p2
    git rev-parse HEAD
    git status --porcelain > $P2/candidate_git_status.txt
    git diff HEAD > $P2/candidate_postfix.patch
    git diff HEAD | sha256sum
    git diff --stat HEAD -- src/ include/
    rsync -a --exclude='.git' --exclude='build' --exclude='build-mgis' \
          --exclude='.spack-env' --exclude='out_*' \
          /home/tommy/projects/alouette/ /tmp/opencode/alouette-cand-postfix/

2. Candidate shared library (guepier env)

    cd /home/tommy/projects/guepier
    source scripts/env.sh
    cmake -S /tmp/opencode/alouette-cand-postfix \
      -B /tmp/opencode/alouette-cand-postfix-build \
      -DCMAKE_BUILD_TYPE=Release -DALOUETTE_BUILD_PYTHON=OFF \
      -DBUILD_SHARED_LIBS=ON -DALOUETTE_WITH_MGIS=OFF \
      -DALOUETTE_CODEGEN_PYTHON="$(command -v python3)" \
      -DCMAKE_CXX_COMPILER="${CXX:-/usr/bin/g++}" \
      -DCMAKE_PREFIX_PATH="$GUEPIER_ALOUETTE_VIEW"
    cmake --build /tmp/opencode/alouette-cand-postfix-build \
      --target alouette_core -j4
    sha256sum /tmp/opencode/alouette-cand-postfix-build/src/libalouette_core.so

3. Pinned control build (same procedure, d6a8790 from deps/alouette)

    cmake -S deps/alouette -B /tmp/opencode/alouette-pin-scratch-build \
      <same options as step 2>
    cmake --build /tmp/opencode/alouette-pin-scratch-build \
      --target alouette_core -j4

4. ABI checks (guepier env)

    CAND_H=/tmp/opencode/alouette-cand-postfix/include/alouette/coupling/alouette_micro.h
    PIN_H=deps/alouette/include/alouette/coupling/alouette_micro.h
    grep -n ALOUETTE_MICRO_ABI_VERSION "$CAND_H" "$PIN_H"
    grep -n '^ALOUETTE_ABI=' deps.lock
    sha256sum "$CAND_H" "$PIN_H"
    diff -u "$PIN_H" "$CAND_H"
    /usr/bin/g++ -std=c++20 -E -P -I/tmp/opencode/alouette-cand-postfix/include \
      "$CAND_H" > /tmp/opencode/abi_cand.i
    /usr/bin/g++ -std=c++20 -E -P -Ideps/alouette/include "$PIN_H" \
      > /tmp/opencode/abi_pin.i
    diff -q /tmp/opencode/abi_cand.i /tmp/opencode/abi_pin.i
    sha256sum /tmp/opencode/abi_cand.i /tmp/opencode/abi_pin.i

5. Guepier candidate build (guepier env)

    cmake -S . -B /tmp/opencode/guepier-build-candidate \
      -DGUEPIER_ALOUETTE_SOURCE=/tmp/opencode/alouette-cand-postfix \
      -DGUEPIER_ALOUETTE_BUILD=/tmp/opencode/alouette-cand-postfix-build \
      -DGUEPIER_ALOUETTE_LIBRARY=/tmp/opencode/alouette-cand-postfix-build/src/libalouette_core.so
    cmake --build /tmp/opencode/guepier-build-candidate -j4

6. Loaded-library and runtime proof (guepier env)

    readelf -d /tmp/opencode/guepier-build-candidate/guepier | \
      grep -E 'NEEDED|RUNPATH|RPATH'
    ldd /tmp/opencode/guepier-build-candidate/guepier | \
      grep -E 'libalouette_core|libmpi\.so'
    sha256sum /tmp/opencode/alouette-cand-postfix-build/src/libalouette_core.so
    LD_DEBUG=libs /tmp/opencode/guepier-build-candidate/guepier version \
      2> /tmp/opencode/guepier_version_lddebug.err
    grep -m1 libalouette_core /tmp/opencode/guepier_version_lddebug.err
    /tmp/opencode/guepier-build-candidate/guepier version
    ./scripts/check-mpi-runtime.sh /tmp/opencode/guepier-build-candidate/guepier

7. Tests, sequential (guepier env, OMP_NUM_THREADS=1)

    ctest --test-dir /tmp/opencode/guepier-build-candidate -LE parity \
      --output-on-failure
    ctest --test-dir /tmp/opencode/guepier-build-candidate -L parity \
      --output-on-failure

8. Pinned controls for the one_point drift

    ctest --test-dir /home/tommy/projects/guepier/build -R '^t\.one_point$' \
      --output-on-failure
    # build guepier against the pinned scratch library, same options:
    cmake -S . -B /tmp/opencode/guepier-build-pin-scratch \
      -DGUEPIER_ALOUETTE_SOURCE=/home/tommy/projects/guepier/deps/alouette \
      -DGUEPIER_ALOUETTE_BUILD=/tmp/opencode/alouette-pin-scratch-build \
      -DGUEPIER_ALOUETTE_LIBRARY=/tmp/opencode/alouette-pin-scratch-build/src/libalouette_core.so
    cmake --build /tmp/opencode/guepier-build-pin-scratch -j4
    ctest --test-dir /tmp/opencode/guepier-build-pin-scratch -R '^t\.one_point$' \
      --output-on-failure

9. Drift quantification and field-hash check

    /tmp/opencode/guepier-build-candidate/guepier \
      run tests/configs/t_lambda.json --dry-run > <candidate log>
    build/guepier run tests/configs/t_lambda.json --dry-run > <pinned log>
    # Python stdlib parses the point lines and writes one_point_drift.txt
    # (max abs 1.066e-14, max rel 4.031e-16).
    # Python stdlib sha256 of the parity outputs vs the golden hashes writes
    # parity_output_hash_check.txt (all four hashes match).

10. Hygiene

    git status --porcelain          # empty throughout
    git submodule status            # pins unchanged
    git -C deps/alouette status --porcelain   # empty
    git -C deps/sloth status --porcelain      # empty
    sha256sum deps.lock

Results are summarised in P2_REPORT.md and claim_map.md. The short version:
ABI, loader, one-runtime, rank, restart, config and pin claims pass; the exact
scalar goldens fail at <= 4.0e-16 relative while the archived field payloads
remain byte-identical. No source or pin was changed.
