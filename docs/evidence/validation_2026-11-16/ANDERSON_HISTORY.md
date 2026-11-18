# Anderson circular history and allocation gate (2026-11-16)

## Scope

Branch `audit/physics-identity`, commit `11f6aa4`. Same-machine,
same-toolchain result (GCC 11.4.0, OpenMPI 4.1.8, heFFTe 2.4.1, 4 physical
cores). The main pore-migration working tree was not modified.

This records the validation of the circular Anderson history
(`include/alouette/core/Anderson.h`, `src/core/Anderson.cxx`), the preallocated
dense scratch, the `Field` allocation instrumentation, and the conditioning
guard. It is not a performance benchmark; the only timing entry is the existing
`m2.strong_scale` gate.

## Results

| Check | Result |
|---|---|
| `anderson.history` | **pass** |
| `m4.anderson` | **pass**: AA 139 / plain 942 (6.777×), λ* rel 1.439e-10 |
| M4/M5/M6 family | **47/47** |
| Default suite (Release, Python ON, MGIS OFF) | **263/263** (174 serial + 89 MPI) |
| MGIS suite (Release, Python ON, MGIS ON), first run | **274/275**; the only failure was `m2.strong_scale` (np=2 speedup 1.25 < 1.3) |
| `m2.strong_scale` quiet rerun in the MGIS tree | **pass** |
| Doxygen | warning-clean |

The `m2.strong_scale` first-run failure is the known timing-sensitive entry:
the suite was not run on a quiet machine (the direct `m4.anderson` probe and
the default-suite cleanup overlapped). The rerun on an otherwise idle machine
passes in 4.32 s. The first-run log is kept so the flake is auditable; the
rerun is the acceptance evidence, not a deletion of the failure.

## What changed

- **Circular history.** `head_` names the newest physical slot and logical
  index `j` lives at `(head_ - j + m) % m`. A step overwrites the oldest slot
  instead of shifting `m` rows and constructing `2*d` new `Field`s. The
  history is allocated once at construction.
- **Preallocated dense scratch.** The packed Gram block, reduced Gram, original
  KKT matrix, KKT solution and per-slot pointer arrays are sized for `m()` at
  construction. A steady-state step allocates neither a slab nor dense scratch.
- **One Gram triangle.** Only the upper triangle is accumulated; the lower
  triangle is mirrored before the single packed `MPI_Allreduce`. The products
  are commutative, so the reduced Gram is bitwise identical to the old
  full-block version. `m4.anderson` reproduces the design-table counts exactly
  (139/942) and the λ* agreement (1.439e-10 vs 1.44e-10).
- **Allocation instrumentation.** `Field<T>::total_allocations()` and
  `live_allocations()` are process-wide counters maintained by `FieldImpl`'s
  constructor/destructor: a move transfers the store and does not count, a deep
  copy allocates a new store and does. The `anderson.history` gate records the
  total before and after 50 steady-state steps and requires no change, and the
  live count to stay constant.
- **Conditioning guard.** A relative Cholesky pivot floor on the Gram at 1e-12
  was tried first and **rejected**: it fired 6308 times on the legitimate
  high-contrast history in `m4.laminate_2d` (pivot ratios 1e-13 to 1e-16, with
  `max_diag` ~1e-12) and destroyed the acceleration, so the 1000-contrast
  laminates no longer converged. The KKT constraint already makes the system
  nonsingular. The guard is now a scale-aware backward-error check on the
  SOLVED KKT system (`||A x - b||_inf <= 1e-10 (||A||_inf ||x||_inf n +
  ||b||_inf)`); a singular or inaccurate solve falls back to the newest entry.
  The exact-zero pivot check is kept as a safety net.

## Measured details

- `m4.anderson`: AA 139 iterations, plain 942, speedup 6.777× (check ≥3×),
  λ*(0,0) AA `1.6636941349716188` vs plain `1.6636941347322527`, relative
  `1.439e-10` (check ≤1e-6).
- `m4.laminate_2d`: passes; the recorded 5-layer counts are 1745 series / 364
  parallel. The design note's older 1375/323 were measured before the r2c
  default flip; the counts are recorded, not checked, and the exact laminate
  limits and the convergence checks are the gate.
- `anderson.history`: the inverse-variance weights of the live residuals match
  an independent formula; the oldest component is exactly zero after the
  overwrite; 50 steady-state steps add zero `Field` backing stores and leak
  none; a rank-deficient pair stays finite and bounded (the constrained LS
  gives `(0, 2e-8)`); a zero residual row still yields the newest entry; reset
  clears the live history.

## Limits

- The allocation gate counts `Field` backing stores, not `std::vector` metadata
  or MPI-internal buffers. The audit's "full-slab allocation" wording is what
  it measures.
- The backward-error check is a safety net, not a proof that the constrained LS
  is well-conditioned; a legitimate ill-conditioned history can still produce a
  large extrapolation. The high-contrast M4/M5 families are the measured
  evidence that the chosen policy converges.
- The `m2.strong_scale` result is timing-sensitive and machine-specific; the
  first-run failure and the quiet rerun are both recorded.
- No GPU measurement and no speedup claim for the Anderson change; the
  iteration counts are the numerical evidence.

The logs are indexed with byte counts and SHA256 in `MANIFEST.md`.
