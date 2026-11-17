# P3 implementation report: temperature-only constitutive cache

**Date:** 2026-11-17  
**Branch:** `perf/pore-core-2026-11-17`  
**Source:** HEAD `4bfb7f9dbdfdfe585a49c64bd594b942e7c0134f` plus the
uncommitted P0/P1/P2/P3/P4a/P4b implementation in this worktree.  
**Scope:** P3 from
[`docs/PLAN_PERFORMANCE_PORE_AND_CORE_2026-11-17.md`](../../PLAN_PERFORMANCE_PORE_AND_CORE_2026-11-17.md):
cache the temperature-only generated quantities while the joint temperature is
fixed.

## What was implemented

- `tools/codegen_pore_test6.py` now emits:
  - `TemperatureData { T, rv, eq }`;
  - `temperature_data(T, model)`, which evaluates `rho_vap_eq(T)` and
    `psi_eq(T)` once;
  - `evaluate(f, psi, const TemperatureData&, model)`, the cached path;
  - `evaluate(f, psi, T, model)`, a compatibility wrapper that builds the
    temperature data on the fly.
- `JointPoreOperator` precomputes one `TemperatureData` per cell from the
  accepted joint temperature and uses it in the constructor, `evaluate`,
  `residual` and `linearize`. The trial phase/potential-dependent quantities
  are still recomputed at every residual/linearization.
- The reservoir-budget loop computes one `TemperatureData` per cell and shares
  it between the new and old coefficient evaluations.
- The generated expressions, clamps, near-solid complement identity and
  accepted-potential/increment split are unchanged.

## Verification executed

Environment: existing spack view, Release build (`-O3 -DNDEBUG`),
`OMP_NUM_THREADS=1` for the focused tests.

| Check | Result |
|---|---|
| `bc.joint_test6` serial and `_mpi_2/3/4` | PASS |
| `bc.joint_test6_si_oracle` | PASS |
| `pore_migration.test6_terms` | PASS |
| Focused `bc.*` suite | **32/32 PASS** (49.21 s wall) |
| P3 final smoke `.vti` vs baseline | **byte-identical** |
| P3 diagnostics vs P2 | **byte-identical** |

The smoke case is the same 20x40, 2-step, 1e-9 s case used for P1/P2/P4a/P4b.
Its average step fell from ~0.0072 s (P4b heat cache) to ~0.0059 s (P3), but
this is a tiny case and is **not** a production-size speedup claim.

## What was not established

- No production-size timing of the temperature cache.
- `reconstruct_rho` still builds the temperature data per cell (once per step);
  it is not part of the hot Newton/Krylov path.
- No full default suite or MGIS tree run.
- No remaining P4b caches (harmonic faces, trial mobility) yet.

## Next step

The remaining P4b caches (harmonic faces and trial mobility), or P5 (fused
block-Jacobian action and halo-only storage), preserving the existing
constitutive/oracle checks.
