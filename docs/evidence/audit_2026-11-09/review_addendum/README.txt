Review-addendum evidence README, 2026-11-10
=============================================

This directory supplements the existing P4/P1 evidence. It does not modify any
existing manifest or report. Native env only, sequential, no commit/push.

Contents
--------
- REVIEW_ADDENDUM.md            the corrections and dispositions.
- checkpoint_workload_note.md  why W5a is not like-for-like; W5b is the controlled evidence.
- equilibrium_seed/            exact-equilibrium-seed measurement on B and C.
- hang_negative_control/       pre-fix hang vs fixed positive control, and the c2c pre-fix control.
- MANIFEST.md                  sha256 rows for every file here.

Environment (every shell)
-------------------------
    cd /home/tommy/projects/alouette
    source envAlouette.sh
    export OMP_NUM_THREADS=1

Commands, in execution order
----------------------------
1. Inspect the APIs and the prior fixture

    grep -n 'class ThermalCell' -A80 include/alouette/homogenization/thermal/ThermalCell.h
    grep -n 'kFirstProjectedIteration\|iterations_ =' \
      src/homogenization/thermal/ThermalCell.cxx
    grep -n 'kFirstProjectedIteration\|iterations_ =' \
      /tmp/opencode/alouette-baseline-8903118/src/homogenization/thermal/ThermalCell.cxx
    grep -n 'run(1, "overwrite"\|ok &= run(' tests/test_checkpoint.cxx
    grep -n 'ok &= run(' /tmp/opencode/alouette-baseline-8903118/tests/test_checkpoint.cxx
    grep '^\[' docs/evidence/audit_2026-11-09/p4/logs/W5a_checkpoint__B__s1.log
    grep '^\[' docs/evidence/audit_2026-11-09/p4/logs/W5a_checkpoint__C__s1.log

2. Build the exact-equilibrium-seed driver against both trees (scratch, not tracked)

    OUT=/tmp/opencode/review_addendum
    # For each tree, take the test_m4_laminate_2d compile flags and link line:
    #   <build>/tests/CMakeFiles/test_m4_laminate_2d.dir/flags.make and link.txt
    # compile:
    #   /usr/bin/c++ $(CXX_FLAGS) $(CXX_DEFINES) $(CXX_INCLUDES) \
    #     -c $OUT/equilibrium_seed_driver.cxx -o $OUT/equilibrium_seed_<B|C>.o
    # link: substitute the object in link.txt and change -o to the driver name
    #   (the archived link_B.sh / link_C.sh are the exact commands).
    # The driver uses the public ThermalCell API only:
    #   32x32, uniform lambda=2, lambda_ref=2, WillotFD, harmonic faces,
    #   Anderson off, set_applied_gradient({1,0,0}), solve(50, 1e-12).

3. Five alternating B/C samples (+ one warm-up each)

    bash /tmp/opencode/review_addendum/run_equilibrium_samples.sh
    # Writes equilibrium_seed/samples.csv, logs/ and time/. Order:
    # warm-up B then C; sample 1 B first, sample 2 C first, alternating.

4. Hang negative control (4x8 params JSON from the c2c CLI check)

    EVID=docs/evidence/audit_2026-11-09/review_addendum/hang_negative_control
    timeout -k 5 30 mpirun -x OMP_NUM_THREADS=1 -np 2 \
      /tmp/opencode/alouette-baseline-8903118/build/src/alouette \
      fission_gas_run --params $EVID/fg_4x8.json --steps 1 --dt 0.05 \
      --out $EVID/out_baseline > $EVID/baseline_np2.log 2>&1
    # expected exit 124; 0 `mean` lines; only time/F printed.
    timeout -k 5 30 mpirun -x OMP_NUM_THREADS=1 -np 2 \
      build/src/alouette fission_gas_run --params $EVID/fg_4x8.json \
      --steps 1 --dt 0.05 --out $EVID/out_fixed > $EVID/fixed_np2.log 2>&1
    # expected exit 0; 5 `mean` lines.
    # After each: ps for leftover mpirun/mpiexec/alouette processes.

5. Phase-field c2c pre-fix negative control

    scripts/check_cli_fft_selection.sh "$PWD/build/src/alouette" "$PWD" \
      /tmp/opencode/review_addendum/c2c_pre_fix_work \
      /tmp/opencode/alouette-baseline-8903118/build/src/alouette
    # expected PASS with 10 `ok` lines including the pre-fix negative control.

6. Checkpoint like-for-like note

    # Source and archived P4 log inspection as in step 1; the W5a logs show
    # 12 worker launches for B and 13 for C (the extra `overwrite` worker).
    # W5b controlled evidence: docs/evidence/audit_2026-11-09/p4/P4_REPORT.md
    # section 6.2 and p4/summary.json/summary.md.

Results
-------
- Source state: HEAD `3648270c9f61e2a8ed54347c4b500116802d2e4c`. The
  final-validation diff hash was `9527ac37...`; at this addendum's close the
  whole-tree `git diff HEAD` hash is
  `53f79b3c00ddd2668f6316285b458ab0dfc598b5936f3328089e9490f5f8f62f` because
  `AGENTS.md`/audit docs were updated afterwards. The measured source is
  unchanged: `src/cli/main.cxx` `354a4f57...`, `src/cli/fission_gas_run.cxx`
  `29de2e38...`, `ThermalCell.cxx` `b1c332e7...`; the thermal tree is identical
  to the P4 candidate snapshot.
- Equilibrium seed: B iterations=1, C iterations=2, both converged with
  residual 0 and effective_xx=2 on every sample. Wall medians 0.220/0.230 s
  (setup dominated; not a speed claim).
- Hang control: baseline exit 124 with time/F and 0 mean lines; fixed exit 0
  with 5 mean lines; no leftover processes.
- c2c pre-fix control: PASS, 10 ok lines, R2C ceiling in the pre-fix child log.
- Checkpoint: W5a is 12 vs 13 workers, not like-for-like; W5b (identical
  workload, 39,240-byte payload) shows no resolved write-cost signal.
