# Lyapunov packed reduction (2026-11-16)

## Scope

Branch `audit/physics-identity`, commit `1b13b66`. Same-machine,
same-toolchain result (GCC 11.4.0, OpenMPI 4.1.8, heFFTe 2.4.1, 4 physical
cores). The main pore-migration working tree was not modified.

This records the P5 fix from the 2026-11-13 audit: `lyapunov()` issued two
scalar `MPI_Allreduce` calls (bulk and gradient) while `AGENTS.md` claimed one.
The two values are now packed into one two-element `MPI_Allreduce`.

## Result

| Check | Result |
|---|---|
| Targeted `lyapunov` / `m3.*` / `m8.rank_invariance_1` | **16/16** |
| Default suite (Release, Python ON, MGIS OFF) | **263/263** (174 serial + 89 MPI) |
| MGIS tree rebuild + `mgis.*` surface | **7/7** |
| Doxygen | warning-clean |

The last full MGIS suite is at `11f6aa4`: **274/275**, with the only failure
the timing-sensitive `m2.strong_scale` (np=2 speedup 1.25 < 1.3); the quiet
rerun passes. The Lyapunov change is a bitwise-identical reduction in the
shared solver and does not touch the MGIS adapter, so the MGIS tree was
rebuilt and its `mgis.*` surface re-run rather than repeating the full suite.

## Why it is bitwise identical

`MPI_Allreduce` with `MPI_SUM` applies the reduction per element. The old code
reduced `local_bulk` and `local_grad` separately; the new code reduces
`{local_bulk, local_grad}` in one call. Each element sees the same operation
and the same rank order, so both values are bitwise identical. The local sums
remain serial on purpose: a parallel reduction would change the summation order
and the last bits, and the reproducibility policy is to keep the thread count
out of the result.

## What is not changed

- The per-field forward FFTs in the gradient term (`kappa_a != 0` only) are
  unchanged; they are the spectral gradient, not a redundant transform.
- The serial local sums are unchanged; the audit's "parallel local reductions"
  is a separate change that would move the last bits and needs its own
  reproducibility decision.
- No collective-count instrumentation was added. The reduction count is a
  source-level fact (one call), and the audit's broader P6 request (count all
  collectives per step/iteration) remains open.

## Limits

- This is not a timing benchmark; the gain is one collective per `lyapunov()`
  call, not a measured wall-time speedup.
- The full MGIS suite was not repeated for this bitwise-identical change; the
  last full MGIS result is the `11f6aa4` run, and the MGIS-specific surface was
  re-run here.

The logs are indexed with byte counts and SHA256 in `MANIFEST.md`.
