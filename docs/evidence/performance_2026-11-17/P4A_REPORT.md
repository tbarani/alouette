# P4a implementation report: precomputed transform eigenvalues

**Date:** 2026-11-17  
**Branch:** `perf/pore-core-2026-11-17`  
**Source:** HEAD `4bfb7f9dbdfdfe585a49c64bd594b942e7c0134f` plus the
uncommitted P0/P1/P2/P4a implementation in this worktree.  
**Scope:** the eigenvalue-table part of P4 from
[`docs/PLAN_PERFORMANCE_PORE_AND_CORE_2026-11-17.md`](../../PLAN_PERFORMANCE_PORE_AND_CORE_2026-11-17.md).
The coefficient-halo/face caches (P4b) are not implemented.

## What was implemented

- `include/alouette/fft/DistributedRealTransform.h`: added `lambda_x_` and
  `lambda_y_` tables.
- `src/fft/DistributedRealTransform.cxx`: the tables are filled once in the
  constructor. `lambda_x_[i]` is the fast-axis eigenvalue at GLOBAL mode
  `local_x0() + i`; `lambda_y_[j]` is the slow-axis eigenvalue at global mode
  `j`. The global offset is therefore still applied, just once.
- `divide_diagonal` now reads the tables instead of evaluating
  `real_eigenvalue` (a `sin`) for every coefficient. The division expression
  and its order are unchanged: `mass + scale * (lx + ly)`.

This is a storage/hoisting change, not a numerical-policy change.

## Verification executed

Environment: existing spack view, Release build (`-O3 -DNDEBUG`),
`OMP_NUM_THREADS=1` for the focused tests.

| Check | Result |
|---|---|
| Focused `bc.*` suite | **32/32 PASS** (58.61 s wall) |
| `bc.transform_eigenpairs`, `bc.distributed_*`, `bc.conduction_operator` | PASS (in the suite) |
| P4a final smoke `.vti` vs baseline | **byte-identical** |
| P4a diagnostics vs P2 | **byte-identical** |

The smoke case is the same 20x40, 2-step, 1e-9 s case used for P1/P2.

## What was not established

- No production-size timing of the eigenvalue hoist.
- No coefficient-halo or face cache (P4b).
- No full default suite or MGIS tree run.
- No P3 temperature cache yet.

## Next step

P4b: cache coefficient halos and harmonic face conductances per coefficient
update, with separate trial-residual and linearization caches. P3
(temperature-only constitutive cache) remains the other next slice.
