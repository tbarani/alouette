# P9 second slice: spectral Schur preconditioner prototype — REJECTED

**Date:** 2026-11-17
**Decision:** reject `SchurPreconditioner::Spectral`; do not promote. The default
remains `Jacobi`. This decision is based on solver robustness (inner cap hits and
an outer FGMRES true-residual cap exhaustion), **not** on wall-clock timings: the
machine was loaded during these runs, so all timings here are explicitly
load-contaminated and not decision-grade.

## Prototype

- Opt-in `BoundaryPoreStepParams::schur_pc` with `Jacobi` (default) or
  `Spectral`.
- Spectral path builds one `DistributedRealTransform` per operator on the fixed
  grid (x insulated `CosineII`, y Dirichlet `SineII`) and applies
  `(mass_ref + scale_ref * A_unit)^{-1}` with globally reduced midpoint
  references for the Schur mass and mobility.
- Exposed through CLI `--schur-pc`, checkpoint identity and Python bindings;
  rank-consistency and validity checks treat it like the other joint controls.
- The outer FGMRES true-residual acceptance and all equations are unchanged.

## Verification of the default path

- `bc.joint_test6` serial, MPI 2/3/4, `bc.joint_test6_si_oracle`,
  `pore_migration.test6_terms`: PASS.
- Full affected build, focused `bc.*` + `pore_migration.test6_terms`:
  **33/33 PASS** (49.54 s under load). Logs: [p9_spectral/](p9_spectral/).
- Default smoke `.vti` **byte-identical** to the original baseline; default
  diagnostics unchanged from the P9 control build.
- New tests pin the Jacobi default, spectral finiteness on the small gate, and a
  successful opt-in spectral Newton step on that small case.

## Why it was rejected

Under the same loaded machine, the 20x40 smoke with `--schur-pc spectral` moved
from `krylov_it=10, schur=85, schur_cap=0` per 2 steps (Jacobi) to
`krylov_it=174, schur=12997, schur_cap=57`. More importantly, a 50-step
200x2400/32-rank run with `--schur-pc spectral` failed with
`FGMRES: iteration cap exhausted (true residual)`. That is a convergence
failure, not a timing artifact. A constant-coefficient spectral inverse is a poor
stand-in for the variable Schur block on this workload.

## Timing caveat and quiet rerun

The 50-step medians recorded in `p9_controls/` and `p9_spectral/` were taken while
the host load average was high and are archived for provenance only; they were not
used to rank binaries. A quiet-machine rerun (1-minute load ≈ 0.36) of the 200-step
protocol gave baseline medians 0.665882 / 0.653728 s (two passes) versus candidate
0.497799 s: **1.328x**, consistent with the earlier full-P5 pilot. The spectral
rejection stands on robustness, not on those timings.

## Limits

- No quiet-machine timing was taken for this slice.
- No full default suite or MGIS tree run.
- The rejected spectral switch remains in the tree as an explicit study option and
  is documented as not for promotion.
