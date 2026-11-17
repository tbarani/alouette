# P9 first slice: opt-in Schur inner-accuracy controls and bounded sweep

**Date:** 2026-11-17
**Decision:** expose the controls, run a bounded pilot sweep, **do not promote any
non-default value**. Defaults remain the audited `schur_max_iter=100`,
`schur_rtol=1e-2`.

**Timing caveat:** the host was loaded during this sweep (load average ~19), so the
medians below are provenance, not decision-grade. The no-promotion decision rests
on iteration/cap behavior plus the later spectral robustness failure, and any
speedup must be re-measured on a quiet machine.

## Implementation

- `BoundaryPoreStepParams` gains `schur_max_iter` and `schur_rtol`, defaulted to
  `kDefaultSchurMaxIter` / `kDefaultSchurRtol`.
- The solver validates them (`max_iter >= 1`, `rtol` finite in `(0,1)`) and
  includes both in the rank-consistency reduction, so peers cannot diverge onto
  different collective paths.
- `JointPoreOperator` uses the parameters instead of the old file-local
  constants. The outer FGMRES true-residual acceptance is unchanged.
- CLI gains `--schur-max-iter` and `--schur-rtol`; the checkpoint identity and
  Python `BoundaryPoreStepParams` expose both fields, so restarts record the
  policy.
- Tests: defaults pinned, invalid cap/rtol refused, rank-disagreeing Schur
  controls refused on MPI.

## Verification

- `bc.joint_test6` serial, MPI 2/3/4, `bc.joint_test6_si_oracle`,
  `pore_migration.test6_terms`: PASS.
- Full affected build, focused `bc.*` + `pore_migration.test6_terms`:
  **33/33 PASS** (45.50 s). Logs: [p9_controls/](p9_controls/).
- Default smoke `.vti` **byte-identical** to the original baseline; smoke
  diagnostics **byte-identical** to full P5.

## Bounded 50-step long-case sweep

Same 200x2400, 32-rank, `dt=1e-8`, no-snapshot protocol. `step_wall` medians;
machine load varied between runs, so treat small differences cautiously.

| Setting | Median step | Schur iterations | FGMRES iterations | Cap hits |
|---|---:|---:|---:|---:|
| default `100 / 1e-2` | 0.401328 s | 49,837 | 856 | 0 |
| loose `rtol 1e-1` | 0.470200 s | 50,834 | 1,380 | 0 |
| tight `rtol 1e-3` | 0.415527 s | 55,668 | 734 | 147 |
| cap `50` | 0.413563 s | 48,300 | 966 | 965 |

Looser inner accuracy increases outer work and is slower. Tighter accuracy or a
lower cap trades inner iterations for more outer iterations and cap hits without
a clear wall-time win in this pilot. **No non-default Schur setting is
promoted.** The next P9 question is a stronger Schur preconditioner, not a
tolerance change.

## Limits

- 50-step pilots only; no full 10,000-step run, full default suite, or MGIS
  tree for this slice.
