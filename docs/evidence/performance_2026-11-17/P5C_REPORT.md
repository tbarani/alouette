# P5 complete: halo-only storage plus fused block action

**Date:** 2026-11-17  
**Scope:** completes P5. The fused block action from the second slice is retained,
and all per-action halo exchange now stores only the two received y rows instead
of copying a `(local_ny+2)*nx` padded slab. Hot loops use row pointers, so the
halo-only view does not add a per-neighbour branch.

## Implementation

- `Impl::PaddedVec` is a local-slab pointer plus `below`/`above` rows.
  `pad`, `pad_two` and `pad_three` exchange only those rows.
- `diffusion` and `fused_block_action` select interior vs halo rows once per
  row (`j>0`, `j+1<local_ny`); physical ends remain explicit through the
  global row index (`gj`). The first row-pointer revision keyed row selection
  by `gj`, which read past a slab edge at MPI boundaries; MPI 2/3/4 caught it
  and the corrected condition is pinned by those tests.
- Face caches, frozen accepted-potential/increment halos, packed three-vector
  Jacobian exchange and packed Schur reductions are retained.
- Persistent scratch per halo view is `2*nx` doubles, not `(local_ny+2)*nx`.

## Verification

- `bc.joint_test6` serial, MPI 2/3/4 (including single-row slabs),
  `bc.joint_test6_si_oracle`, `pore_migration.test6_terms`: PASS.
- Full affected build, then focused `bc.*` + `pore_migration.test6_terms`:
  **33/33 PASS** (46.65 s wall). Logs: [p5_haloonly/](p5_haloonly/).
- Smoke final `.vti` **byte-identical** to the original baseline
  (SHA-256 `b7a67fc1a712940886bad2360985282be45ce3304eec1b550e2c81f834030f9e`).
- Smoke diagnostics **byte-identical** to the P7 smoke; halo calls remain 242
  over two steps, now with halo-only payloads.
- Long-case pilots, same 200x2400 geometry, 32 ranks x 1 thread, `dt=1e-8`,
  no snapshots:

| Run | Median `step_wall` | Versus baseline |
|---|---:|---:|
| baseline 50-step x2 | 0.572600 / 0.579962 s | 1.000x |
| baseline 200-step | 0.607531 s | 1.000x |
| full-P5 50-step | 0.438466 s | 1.306x |
| full-P5 200-step | 0.456531 s | **1.331x (24.9% less time)** |

- 200-step endpoint state quantities agree to printed precision except
  roundoff-scale solver residuals: centroid `...849958` vs `...849936`,
  displacement difference ~2.2e-19, area/heat balance identical, pore weight
  differs by 9e-13.

## Limits

- These are 50/200-step pilots, not the full 10,000-step run.
- No full default suite or MGIS tree run was executed for this slice.
- P6 and the rest of P7-P12 remain open.
