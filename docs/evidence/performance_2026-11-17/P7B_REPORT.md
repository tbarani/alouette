# P7 second slice: packed heat PCG reductions

**Date:** 2026-11-17
**Scope:** the remaining safe P7 fusion in the heat PCG. The independent
V-weighted `r·r` and `r·z` local sums are now formed together and reduced in one
two-element `MPI_Allreduce` on every continuing iteration. `p·Ap`, the positivity
check, the true-residual acceptance and the recursive-residual replacement
safeguard are unchanged. FGMRES Arnoldi dots are dependent MGS updates and are left
for the separate opt-in P8 study.

## Implementation

- New `weighted_dot2(grid, a, b, c, d)` scales both local sums by the cell
  measure exactly as `weighted_inner`, then performs one `MPI_Allreduce`.
- `BoundaryConduction::solve` uses it after each preconditioner application:
  `recursive_norm = sqrt(r·r)` and `rz_new = r·z` come from the same reduction.
  The direction update still uses the same `beta`, and the residual `r` is not
  modified before the packed values are used.

## Verification

- Full affected build, focused `bc.*` + `pore_migration.test6_terms`:
  **33/33 PASS** (47.12 s). Logs: [p7_heat/](p7_heat/).
- Smoke final `.vti` **byte-identical** to the original baseline.
- Smoke diagnostics **byte-identical** to the prior default build.
- Quiet-ish 200-step candidate rerun: median **0.491565 s** versus the quiet
  baseline pair median **0.660844 s** → **1.344x** (25.6% less step time). The
  1-minute load had risen to ~6 during this run, so treat the last digit as
  pilot noise; it is consistent with the earlier quiet 1.328x.

## Limits

- Heat is only ~10% of the measured step, so the expected whole-step gain is
  modest; no separate heat-kernel speedup is claimed.
- No full default suite or MGIS tree run for this slice.
- FGMRES/P8 orthogonalization remains the larger reduction-count question.
