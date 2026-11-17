# P2 implementation report: reusable workspaces and allocation-free commit

**Date:** 2026-11-17  
**Branch:** `perf/pore-core-2026-11-17`  
**Source:** HEAD `4bfb7f9dbdfdfe585a49c64bd594b942e7c0134f` plus the uncommitted
P0/P1/P2 implementation in this worktree.  
**Scope:** P2 from
[`docs/PLAN_PERFORMANCE_PORE_AND_CORE_2026-11-17.md`](../../PLAN_PERFORMANCE_PORE_AND_CORE_2026-11-17.md):
reusable FGMRES storage, reusable joint-operator action scratch, and an
allocation-free accepted-state commit.

## What was implemented

### P2a: reusable FGMRES storage

- `include/alouette/core/FlexibleGmres.h`: `FlexibleGmresWorkspace` holds the
  Arnoldi basis (`v`), preconditioned basis (`z`), Hessenberg matrix, Givens
  rotations, transformed residual, small solution and the `r`/`ax`/`w` work
  vectors.
- `src/core/FlexibleGmres.cxx`: the basis is sized once per local length and
  restart dimension, then reused across restarts and solves. Every entry read
  is written first; `h` and `g` are zeroed per restart. The existing API
  remains source-compatible: a null workspace owns a local one.
- `BoundaryPoreSolver` owns one workspace and passes it to every Newton
  correction, so the basis is reused across Newton iterations and timesteps.

### P2b: reusable joint-operator scratch

- `src/time/JointPoreOperator.cxx`: `pad`, `diffusion`, `evaluate`, `residual`,
  `jacobian` and `precondition` now write into reusable member scratch
  instead of allocating per call. `diffusion` writes a caller-owned output
  vector; the coefficient/iterate/direction padding buffers are reused.
- The coefficient vector is reused through `s_coeff`; the accepted-state and
  increment vectors are reused through `s_psin`/`s_dv`.
- The equations, evaluation states, harmonic faces, boundary closures and
  generated derivatives are unchanged.

### P2c: allocation-free commit

- `src/time/BoundaryPoreJointStep.cxx`: the accepted/history commit copies
  into the existing `Field` storage with `std::copy_n` rather than assigning a
  new `Field` (which allocates a new backing store). Public `snapshot()`
  remains a deep copy; the public owning-operator contract is unchanged.

## Verification executed

Environment: existing spack view, Release build (`-O3 -DNDEBUG`),
`OMP_NUM_THREADS=1` for the focused tests.

| Check | Result |
|---|---|
| `bc.joint_test6` serial | PASS |
| `bc.joint_test6_mpi_2/3/4` | PASS |
| `bc.joint_test6_si_oracle` | PASS |
| Focused `bc.*` suite | **32/32 PASS** (49.60 s wall) |
| FGMRES workspace reuse test | PASS (same workspace twice; deterministic and matches fresh solve) |
| Repeated P2 smoke runs | diagnostics and final `.vti` identical |
| P2 vs baseline final `.vti` | **byte-identical** |

The P2 smoke is a 20x40, 2-step, 1e-9 s case. Its final `.vti` is byte-identical
to the unmodified main-worktree binary. The residual diagnostics
(`phi_res`, `psi_res`, `potential_budget`) differ at small absolute magnitudes
(relative ~1e-7 on near-zero quantities). Compiler contraction was initially
suggested without a controlled experiment. The later
[residual audit](RESIDUAL_AUDIT.md) establishes contraction sensitivity for
baseline versus the P5-slice operator, but does not individually bisect P2.
The smoke fields and the dense-oracle results passed the recorded comparisons.

## What was not established

- No allocation counter or production-size allocation trace.
- No production-size or long-window timing comparison.
- No full default suite or MGIS tree run.
- No warm-start, constitutive cache or fused-Jacobian implementation yet.

## Next step

P3 (temperature-only constitutive cache) and P4 (eigenvalue tables and cached
face coefficients) are the next contained slices. Neither changes the
equations; both require the existing constitutive/oracle checks and the
focused `bc.*` suite.
