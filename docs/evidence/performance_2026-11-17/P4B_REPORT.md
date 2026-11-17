# P4b implementation report: cached linearization-mobility halo

**Date:** 2026-11-17  
**Branch:** `perf/pore-core-2026-11-17`  
**Source:** HEAD `4bfb7f9dbdfdfe585a49c64bd594b942e7c0134f` plus the
uncommitted P0/P1/P2/P4a/P4b implementation in this worktree.  
**Scope:** P4b from
[`docs/PLAN_PERFORMANCE_PORE_AND_CORE_2026-11-17.md`](../../PLAN_PERFORMANCE_PORE_AND_CORE_2026-11-17.md):
cache the padded halo and harmonic faces of the linearization mobility `m`,
and the padded halo of the heat conductivity `k`. A trial-mobility cache is
deliberately not implemented: the trial state changes at every residual and
line-search candidate, so a cache would not be reused.

## What was implemented

- `JointPoreOperator::Impl` owns `cached_m_padded` and `cached_m_valid`.
- `linearize` invalidates the cache, recomputes `m`, pads it once into
  `cached_m_padded`, and marks it valid.
- `diffusion` uses the cached halo when its coefficient argument is the
  linearization mobility (`&k == &m`) and the cache is valid; every other
  coefficient (trial mobility, constant phase mobility, differentiated
  mobility, heat conductivity) still pads normally.
- The cache is invalidated at the start of every `linearize`, so a new Newton
  iterate cannot reuse the previous mobility halo.
- `BoundaryConduction` caches the padded heat conductivity in `k_padded_`,
  invalidated by `set_conductivity`. `apply_operator` exchanges the
  conductivity halo once per conductivity update rather than once per PCG
  iteration; the iterate halo is still exchanged every application.
- `JointPoreOperator` also caches the harmonic x/y face conductances of `m`
  in `face_x_m`/`face_y_m`, computed once in `linearize`. `diffusion` uses
  them for the `m` case when no differentiated mobility is requested.
  `face_y_m` carries one extra row for the above-face of the last local row
  (which reads the above halo); the MPI tests caught the missing entry in the
  first revision.

This removes the `m` halo exchange and harmonic-face evaluation from every
Jacobian and preconditioner action of a Newton correction, and the `k` halo
exchange from every heat PCG iteration after the first. A trial-mobility cache
is not useful because the trial state changes at every residual.

## Verification executed

Environment: existing spack view, Release build (`-O3 -DNDEBUG`),
`OMP_NUM_THREADS=1` for the focused tests.

| Check | Result |
|---|---|
| `bc.joint_test6` serial and `_mpi_2/3/4` | PASS |
| `bc.joint_test6_si_oracle` | PASS |
| Focused `bc.*` suite | **32/32 PASS** (59.30 s mobility-cache build; 55.91 s with the heat cache; 46.22 s with the face cache) |
| P4b final smoke `.vti` vs baseline | **byte-identical** |
| P4b repeated runs | diagnostics and final `.vti` identical |
| P4b diagnostics vs P2 | fields byte-identical; residual diagnostics differ at roundoff (same class as P2) |
| Smoke joint halo exchanges (2 steps) | **632 -> 390** (source counter) |

The smoke case is the same 20x40, 2-step, 1e-9 s case used for P1/P2/P4a.
The halo count is the structural evidence; the smoke wall time is not a
production-size performance claim. The face cache's final fields are
byte-identical to the baseline; the residual diagnostics differ at small
absolute magnitudes. Attribution to compiler contraction was initially
unproven. The later [residual audit](RESIDUAL_AUDIT.md) establishes contraction
sensitivity for the current operator versus baseline, not a separate P4b
bisect.

## What was not established

- No production-size timing or halo-byte measurement.
- No trial-mobility cache, deliberately: the trial state changes at every
  residual and line-search candidate.
- No heat-halo counter in the profile (the heat cache is verified by the
  byte-identical fields and the `bc.*` suite, not by a counter).
- No full default suite or MGIS tree run.

## Next step

P5: fused block-Jacobian action and halo-only storage, preserving the existing
constitutive/oracle checks.
