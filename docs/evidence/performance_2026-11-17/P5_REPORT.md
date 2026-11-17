# P5 implementation report (first slice): fused direction exchange

**Date:** 2026-11-17  
**Branch:** `perf/pore-core-2026-11-17`  
**Source:** HEAD `4bfb7f9dbdfdfe585a49c64bd594b942e7c0134f` plus the
uncommitted P0-P4b/P5 implementation in this worktree.  
**Scope:** the first P5 slice from
[`docs/PLAN_PERFORMANCE_PORE_AND_CORE_2026-11-17.md`](../../PLAN_PERFORMANCE_PORE_AND_CORE_2026-11-17.md):
cache the constant phase-mobility halo and pack the phase/potential direction
halos into one exchange. The full fused block-Jacobian action and halo-only
storage remain open.

## What was implemented

- `JointPoreOperator::Impl` owns `cached_ml_padded`/`cached_ml_valid` for the
  constant phase mobility `ml_vec`.
- `pad_two` exchanges the halos of the phase and potential directions in one
  message per direction (`2*nx` doubles), instead of two separate exchanges.
- `diffusion` accepts an optional pre-padded iterate (`u_padded`), so the
  Jacobian's phase/potential diffusion calls reuse the packed halos.
- `jacobian` pads the two directions once and passes the padded vectors to the
  phase and potential diffusion calls.
- The four block equations, the differentiated-mobility path, the boundary
  closures and the harmonic faces are unchanged.

## Verification executed

Environment: existing spack view, Release build (`-O3 -DNDEBUG`),
`OMP_NUM_THREADS=1` for the focused tests.

| Check | Result |
|---|---|
| `bc.joint_test6` serial and `_mpi_2/3/4` | PASS |
| `bc.joint_test6_si_oracle` | PASS |
| Focused `bc.*` suite | **32/32 PASS** (47.55 s wall) |
| P5 final smoke `.vti` vs baseline | **byte-identical** |
| P5 diagnostics vs face-cache build | **byte-identical** |
| Smoke joint halo exchanges (2 steps) | **390 -> 338** (source counter) |

The smoke case is the same 20x40, 2-step, 1e-9 s case used for P1-P4b. The
halo count is the structural evidence; the smoke wall time is not a
production-size performance claim.

## What was not established

- The full fused block-Jacobian action (the four blocks are still separate
  `diffusion` calls).
- Halo-only storage: the iterate and coefficient padding still copy the full
  local slab.
- Cached padded accepted-psi/increment/differentiated-mobility halos.
- No production-size timing.
- No full default suite or MGIS tree run.

## Next step

Complete P5 (fused block action and halo-only storage) or move to P6 (heat
warm start), preserving the existing constitutive/oracle checks.
