P4 evidence README, 2026-11-10
================================

This directory is the durable P4 performance evidence for the 2026-11-09 audit
coverage work. It was produced in ONE native alouette shell
(`source envAlouette.sh`, never the coupling env), sequentially, with no
concurrent builds/tests/benchmarks. Temporary work lived under
`/tmp/opencode/p4_2026-11-10/`; this directory holds the frozen copies.

Contents
--------
- candidate_identity.txt   source identity at the freeze, and the baseline pin.
- candidate.patch          `git diff HEAD` of the candidate worktree.
- c2c_cli_fix.patch        PROPOSED one-line CLI c2c fix; NOT applied (defect).
- env.txt                  host, toolchain, FFT default, core counts, filesystems.
- model_pf_256.json        frozen W4 model (spinodal_ch + 256x256 grid).
- model_pf_512.json        auxiliary 512x512 model (bench_r2c comparison).
- model_fft_discriminator.json, model_fft_disc2.json
                           tiny grids used to prove the --fft selection defect.
- samples.csv              main matrix: row,config,build,sample,order_index,
                           wall_s,rss_kB_per_rank,sum_rss_kB,exit.
- run_meta.csv             per-run np, OMP, launcher-only RSS, full argv, cwd.
- checkpoint_files.csv     checkpoint path/bytes/exit per run.
- batch_state.log          uptime and competing-process checks per batch.
- confirm/samples.csv      confirmation round (triage rows).
- w4b_fixed/samples.csv    r2c/c2c with the measurement-only c2c CLI instrument.
- w4b_fixed/summary.json   fixed-CLI r2c/c2c medians and bar results.
- bench_r2c*/              canonical scripts/bench_r2c.sh logs, frozen CLI
                           (invalid, both r2c) and instrument (valid) runs.
- aux512/, aux256_omp1/    auxiliary r2c/c2c size/thread checks.
- fft_discriminator/       the --fft selection defect reproduction.
- h5dump/                  h5dump -H headers of the W5b checkpoint files.
- logs/, time/             raw stdout/stderr and /usr/bin/time -v files for the
                           main matrix (one pair per run, tag = row__build__sN).
- confirm/logs, confirm/time
                           the same for the confirmation round.
- harness.py, confirm.py, analyze.py, make_summary.py
                           the exact measurement and analysis code.
- summary.json, summary.md, validation.json
                           computed medians/spreads/deltas and validations.
- build_candidate*.log, build_baseline*.log
                           configure/build logs.
- P4_REPORT.md             the report and the coverage-plan §8 checklist.
- MANIFEST.md              sha256 rows for every file in this directory.

Environment and build commands
------------------------------
All commands were run with `set -euo pipefail` after:

    cd /home/tommy/projects/alouette
    source envAlouette.sh >/dev/null      # native env, view-first
    export OMP_NUM_THREADS=1

Candidate (C), default tree:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DALOUETTE_WITH_MGIS=OFF
    cmake --build build -j8

Baseline (B), separate worktree:

    cd /tmp/opencode/alouette-baseline-8903118
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DALOUETTE_WITH_MGIS=OFF
    cmake --build build -j8

`envAlouette.sh` supplies CMAKE_PREFIX_PATH pointing at the main repo's spack
view (the baseline worktree has no view of its own). Configure exits were 0
and build exits were 0 for both trees; see build_*.log.

Measurement commands
--------------------
Main matrix (76 step/configs, one warm-up + five samples each, alternating
B/C order by sample parity, strictly sequential):

    python3 /tmp/opencode/p4_2026-11-10/harness.py

Confirmation round (named triage rows and sub-second rows whose first-round
median moved >10%):

    python3 /tmp/opencode/p4_2026-11-10/confirm.py

Analysis and summary:

    python3 /tmp/opencode/p4_2026-11-10/analyze.py
    python3 /tmp/opencode/p4_2026-11-10/make_summary.py

The harness runs each command through `/usr/bin/time -v -o <tag>.time`; for
np > 1 it wraps `mpirun -x OMP_NUM_THREADS=1 -np N` around a bash exec that
runs `/usr/bin/time -v -o rss.$OMPI_COMM_WORLD_RANK` per rank, so the outer
job.time is the launcher wall and the per-rank files are the rank RSS. The
exact argv and cwd of every run are recorded in run_meta.csv.

Auxiliary r2c/c2c command (candidate, OMP=4, np=1, 512^2, 200 steps), with the
fft loop alternating r2c/c2c by sample parity, is reproduced by the CSV rows in
aux512/samples.csv; the 256^2 OMP=1 version is in aux256_omp1/samples.csv.

Canonical r2c benchmark:

    ./scripts/bench_r2c.sh build                      # frozen CLI
    OMP_NUM_THREADS=1 ./scripts/bench_r2c.sh <instC>  # measurement instrument

W5b checkpoint headers:

    h5dump -H /tmp/opencode/p4_2026-11-10/w5b/warm_ck_<B|C>_np<1|2|4>.h5

The c2c CLI defect instrument (source tree NOT modified)
--------------------------------------------------------
The frozen CLI accepts `--fft c2c` but never sets `FftKind::C2C` (see
P4_REPORT.md and c2c_cli_fix.patch). To measure r2c versus c2c without changing
the frozen source, copies of `src/cli/main.cxx` (candidate and baseline) were
patched in /tmp by inserting:

    } else if (fft_name == "c2c") {
      fft_kind = alouette::FftKind::C2C;

They were compiled with the build tree's own flags and linked against that
tree's `libalouette_core.a` by substituting the main object in
`build/src/CMakeFiles/alouette.dir/link.txt`. The resulting binaries are
`/tmp/opencode/p4_2026-11-10/cli_fixed/alouette_c2c_{C,B}`. The selection was
verified with the 4x8, np=4 discriminator: c2c exits 0 (its ceiling allows 4
ranks), r2c exits 2 with the r2c ceiling message. The same instrument was then
used for w4b_fixed/ and bench_r2c_fixed/.

Quiet-machine checks
--------------------
Before every batch the harness writes uptime and a process-name scan to
batch_state.log. No mpirun/mpiexec/ctest/cmake/make process was present at any
batch start. The host still ran the agent runtime and desktop applications
(load average about 2-2.6 on 4 physical cores); this is recorded rather than
hidden, and the alternating order plus medians/spreads are the mitigation.
OMP_NUM_THREADS was 1 everywhere except the W4b np=1 OMP=4 rows, which set
OMP_PROC_BIND=false as required.
