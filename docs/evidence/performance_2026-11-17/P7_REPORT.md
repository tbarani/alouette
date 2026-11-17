# P7 first slice report: packed Schur PCG reductions

**Date:** 2026-11-17  
**Scope:** P7 §12.1 only. The independent inner-PCG inner products `r·r` and
`r·z` are now formed locally and reduced together in one `MPI_Allreduce` of
two doubles. The separate `p·Ap` reduction, positivity/finiteness checks,
inner iteration cap, relative tolerance and true outer FGMRES residual are
unchanged.

## Implementation

- `JointPoreOperator::Impl::dot2(a,b,c,d)` computes two local sums and performs
  one two-element `MPI_Allreduce`.
- `precondition` forms the Jacobi vector `z = r/diagonal`, then packs
  `dot2(r,r,r,z)`. On a terminating iteration this does a little extra local
  work compared with the old early exit; on every continuing iteration it
  replaces two scalar reductions with one.
- No numerical tolerance, equation, cache or restart state changed.

## Verification

- `bc.joint_test6` serial, MPI 2/3/4, `bc.joint_test6_si_oracle`,
  `pore_migration.test6_terms`: PASS.
- Full affected build, then focused `bc.*` + `pore_migration.test6_terms`:
  **33/33 PASS** (46.63 s wall). Logs: [p7/](p7/).
- Smoke final `.vti` is **byte-identical** to the original baseline.
- Smoke diagnostics are **byte-identical** to the fused-P5 build, including
  `schur=85` over two steps.
- 50-step production pilot (`200x2400`, 32 ranks, `dt=1e-8`, no snapshots):
  median `step_wall` **0.458325 s**, consistent with the earlier 0.4552-0.4606 s
  candidate pilots and the baseline 0.5726-0.5800 s pilots.

## Limits

- This is one 50-step pilot under a loaded machine, not a full long-run or
  production-size benchmark.
- FGMRES Arnoldi dots and heat-PCG reductions are not packed yet.
- No full default suite or MGIS tree run was executed for this slice.
