# P5 second slice report: fused block action and frozen-row halos

**Date:** 2026-11-17  
**Scope:** the remaining tractable part of P5's fused block action: one packed
three-vector halo exchange per Jacobian, cached constant phase-mobility faces,
cached accepted-potential/increment halos between linearizations, and one
structured loop for all four Jacobian flux blocks. Full halo-only storage
(interior reads without any padded slab) remains open.

## Implementation

- `pad_three` exchanges the phase direction, potential direction and
  differentiated mobility in one `3*nx` message per direction.
- `linearize` freezes the accepted `psi` and Newton-increment halos with one
  `pad_two`; a residual call with a different increment invalidates only the
  increment cache.
- The constant phase mobility's harmonic x/y faces are built once by
  `ensure_ml_faces`, mirroring the linearization-mobility face cache.
- `fused_block_action` computes `fp`, `fq`, `fm` and `fm_inc` in one cell loop.
  Each output keeps the same face order as the separate `diffusion` calls it
  replaced; boundary closures and differentiated faces are unchanged.

## Verification

- `bc.joint_test6` serial, MPI 2/3/4, `bc.joint_test6_si_oracle`,
  `pore_migration.test6_terms`: PASS.
- Full affected build, then focused `bc.*` + `pore_migration.test6_terms`:
  **33/33 PASS** (46.63 s wall). Logs: [p5_fused/](p5_fused/).
- Smoke final `.vti` is **byte-identical** to the original baseline
  (SHA-256 `b7a67fc1a712940886bad2360985282be45ce3304eec1b550e2c81f834030f9e`).
- Smoke diagnostics differ from the previous P5 slice only in near-zero
  residual/budget fields; accepted fields are byte-identical.
- Smoke joint halo exchanges over two steps: **338 -> 242**.
- 50-step production pilot (`200x2400`, 32 ranks, no snapshots): median
  **0.4583 s** after the following P7 packed reduction; the fused-only run
  measured 0.5692 s in one noisy window and is not used as a speedup claim.

## Limits

- No production-size speedup is claimed from this slice alone.
- Full halo-only storage is not implemented: varying action vectors still use
  padded `(local_ny+2)*nx` buffers.
- No full default suite or MGIS run was executed for this slice.
