# Checkpoint like-for-like note (review addendum)

Date: 2026-11-10. This note corrects the interpretation of the P4 W5a
`test_checkpoint` timing comparison. It does not change the P4 measurements;
it records why W5a is not a like-for-like checkpoint performance comparison and
which evidence is.

## The workload changed between the two revisions

`tests/test_checkpoint.cxx` is a self-launching driver: the process is not an
MPI program itself, it runs a sequence of named workers through `mpirun`.

- Baseline `8903118` launches **12 workers** (`tests/test_checkpoint.cxx`
  749-767: self np1, self np4, write np4, read np1, badgrid, wrongmodel,
  badattr_multi, badattr_type, badattr_lx_inf, badattr_time_nan, badmissing,
  abm).
- Candidate launches **13 workers**: the A09 closure added
  `worker_overwrite` and its call at `tests/test_checkpoint.cxx:848`
  (`run(1, "overwrite", ckpt_overwrite, false)`), between `read` and
  `badgrid`.

The archived P4 logs show this directly, in their first sample:

- `p4/logs/W5a_checkpoint__B__s1.log`: 12 `[np=...]` lines.
- `p4/logs/W5a_checkpoint__C__s1.log`: 13 lines, including the extra
  `[np=1] overwrite ckpt_overwrite.h5`.

Each worker is an `mpirun` launch (np=1 or np=4), so the candidate runs one
extra process launch and one extra save+reload sequence. The W5a medians
(`p4/summary.json`: main 3.430 to 3.670 s, +7.0%; confirmation 3.420 to
3.820 s, +11.7%; pooled +7.4%) therefore compare different amounts of work.
They cannot be attributed to checkpoint-code cost, and the A09 write path is
not isolated by them.

## The like-for-like checkpoint I/O evidence is W5b

W5b in `p4/P4_REPORT.md` §6.2 (and `p4/summary.json`, `p4/summary.md`) is the
controlled comparison: the same CLI command (`phase_field_run`, 64x64
`spinodal_ch`, 200 steps, dt=0.05, seed 12345, r2c) with three variants that
differ only in the checkpoint policy:

- `none`: no checkpoint;
- `warm`: `--checkpoint <fixed path> --checkpoint-every 50`, overwriting a file
  that already exists from the warm-up;
- `fresh`: the same write cadence into a new path per sample.

All variants produced a **39,240-byte** checkpoint at np=1/2/4 on both builds.
The warm-minus-none and fresh-minus-none medians changed sign and fell inside
the sub-second spread (np=1: 0.0% and -11.8%; np=2: +7.1% and +0.0%; np=4:
+14.3% and +23.3% across B/C, with 10-60% relative spreads). No resolved
write-cost signal is visible at this payload. The A09 temporary-file/rename
hypothesis remains a hypothesis; it is not supported by the controlled W5b
data.

## Consequence

- W5a must be read as a launcher/setup-dominated mixed workload, not as a
  checkpoint performance comparison. The extra candidate worker is the A09
  regression coverage, which is correct and desirable.
- The checkpoint I/O comparison is W5b, where the workloads are identical and
  the file payload is 39,240 bytes. It shows no repeatable write-cost signal.
- No rerun was performed for this note; it is a re-reading of the archived
  P4 evidence under `docs/evidence/audit_2026-11-09/p4/`.
