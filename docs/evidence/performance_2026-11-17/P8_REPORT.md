# P8: opt-in CGS2 for FGMRES

Two-pass modified Gram-Schmidt (MGS) remains the default. Set
`--fgmres-cgs2 1` for `joint-test6` to use two classical passes, each with
one packed reduction, followed by a separate normalization reduction.
The projection workspace is reused and the outer true-residual check is
unchanged. The run manifest records the selection; opt-in checkpoints
have a distinct fingerprint and the default checkpoint identity is unchanged.

The first test failure was in the fixture: the intentional iteration-cap
failure overwrote the converged MGS solution before the CGS2 comparison.
Giving the failure its own output buffer fixes that comparison. The rebuild
also exposed an unqualified `BoundaryGrid` in the previously committed P7
heat helper, which had left prior tests running stale binaries.

After a successful full affected rebuild, all **33 focused tests passed**.
The new checks cover true-residual acceptance and cap refusal, zero RHS,
restarted solves with variable right preconditioning, poisoned workspace,
rank disagreement, the joint dense Newton endpoint, and bit-identical
same-policy checkpoint continuation. In the three-iteration fixture,
Arnoldi reductions drop from **15 to 9**.

## Short production-grid pilot

Each leg used 20 startup steps of the 25 µm half-x case, a 200×2400 grid and
32 ranks × 1 thread, with `ppr:16:socket --bind-to core`, profiling enabled
in both modes, and the same rebuilt binary. Outputs and raw logs are at
`/tmp/opencode/p8-pilot.XqQTUq`.

| Run order | Median step (s) | FGMRES iterations | Schur iterations |
|---|---:|---:|---:|
| MGS A | 0.455243 | 334 | 19,660 |
| CGS2 A | 0.453456 | 335 | 19,701 |
| CGS2 B | 0.445684 | 335 | 19,701 |
| MGS B | 0.444038 | 334 | 19,660 |

All legs completed with zero Schur cap hits. The first pair's centroid
differed by at most 5.43e-19 m and area was unchanged across all 20 steps.
The timing order flips between pairs, so this does not establish a speedup.
Leave CGS2 opt-in. Standalone ill-conditioning/orthogonality stress tests and
matched later-time timing remain open.
