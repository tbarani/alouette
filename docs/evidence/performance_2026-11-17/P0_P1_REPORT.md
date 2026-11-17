# P0/P1 implementation report: instrumentation and persistent heat plans

**Date:** 2026-11-17  
**Branch:** `perf/pore-core-2026-11-17`  
**Source:** HEAD `4bfb7f9dbdfdfe585a49c64bd594b942e7c0134f` plus the
uncommitted implementation in this worktree. The worktree was populated from
the main worktree's tracked diff and untracked joint sources, so it is not
HEAD alone.  
**Scope:** P0 (baseline instrumentation) and P1 (persistent heat solver/FFTW
plans with unchanged cold-start arithmetic) from
[`docs/PLAN_PERFORMANCE_PORE_AND_CORE_2026-11-17.md`](../../PLAN_PERFORMANCE_PORE_AND_CORE_2026-11-17.md).

## What was implemented

### P0: local diagnostic instrumentation

- `include/alouette/core/FlexibleGmres.h` + `src/core/FlexibleGmres.cxx`:
  optional `FlexibleGmresStats` counters (iterations, restarts, preconditioner
  calls, operator calls, true-residual checks). The existing call sites are
  source-compatible; passing `nullptr` preserves the old path.
- `include/alouette/time/JointPoreOperator.h` + `src/time/JointPoreOperator.cxx`:
  `JointPoreStats` counters for residual evaluations, Jacobian actions,
  preconditioner applications, inner Schur iterations/cap hits and halo
  exchanges. The counters are local and never enter a stopping decision.
- `include/alouette/time/BoundaryPoreSolver.h` + `src/time/BoundaryPoreJointStep.cxx`:
  cumulative `BoundaryPoreProfile` with region times (entry, initial residual,
  linearization, FGMRES, line search, heat, reconstruction, budgets, commit)
  and the corresponding counters. The profile is committed only with an
  accepted step.
- `src/cli/boundary_pore_run.cxx`: `--profile 0|1` prints a per-step region
  breakdown and a cumulative average/counter line. The default is off; existing
  log formats are unchanged.
- `tests/test_joint_pore.cxx`: checks that the profile counts two accepted
  steps, constructs the persistent heat solver once, and records positive
  nonlinear/Krylov/Schur/heat/halo work and region times.

### P1: persistent heat solver

- `BoundaryPoreSolver` now owns one `thermal::BoundaryConduction` for the
  `JointTest6` path, constructed once from the fixed grid and y-Dirichlet
  faces. The legacy `LaggedV1` path is unchanged.
- `step_joint_test6` updates conductivity/source and calls the persistent
  solver. The heat solve still starts from zero correction (the original
  cold-start lift), so this is a storage/lifetime change, not a warm start.
- The heat object is not seeded from a rejected candidate. A failed heat solve
  leaves the driver's accepted state untouched; the next solve recomputes from
  zero correction.

## Verification executed

Environment: the existing spack view at
`/home/tb263902/projects/alouette/.spack-env/view`; Release build with
`-O3 -DNDEBUG`; `OMP_NUM_THREADS=1` for the focused tests.

| Check | Result |
|---|---|
| `bc.joint_test6` serial | PASS |
| `bc.joint_test6_mpi_2/3/4` | PASS |
| `bc.joint_test6_si_oracle` | PASS |
| Focused `bc.*` suite | **32/32 PASS** (85.32 s wall) |
| `--profile` smoke run (20x40, 2 steps) | PASS; profile lines emitted |
| Baseline vs candidate final `.vti` | **byte-identical** (SHA-256 `b7a67fc1...`) |
| Baseline vs candidate `diagnostics.csv` | **byte-identical** |

Logs and the comparison record are in this directory:
`bc_joint_test6.log`, `profile_smoke.log`, `p1_equivalence.txt`.

The smoke case is a 20x40, 2-step, 1e-9 s run. Its profile
(`avg_step=0.008389 s`, heat `0.002113 s`, Krylov `0.002695 s`) demonstrates
that the instrumentation works; it is **not** a production-size performance
measurement and no speedup is claimed.

## What was not established

- No production-size or long-window timing comparison.
- No full default suite, MGIS tree, large-rank or multi-node run.
- No warm-start, workspace-reuse or constitutive-cache implementation yet.
- No claim that the persistent heat setup is a measurable fraction of the
  production step; P0's production profile is still required.

## Next step

P2: persistent Newton/Krylov/Schur workspaces and allocation-free commit, with
the existing public `snapshot()` and owning-operator contracts preserved.
