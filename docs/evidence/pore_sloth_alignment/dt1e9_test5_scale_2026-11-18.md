# dt=1e-9 at test5 scale: verified local diagnostics (2026-11-18)

These are Alouette-only runs at the test5 candidate's **geometry and loading**,
not a reconstruction of the reference's initialization or a cross-code
validation. All reruns below use one MPI rank, one OpenMP thread, a 100×600
grid, a 50×300 µm domain, and a 25 µm half-pore on the right wall at y=250 µm.
Initial temperature is the CLI's linear profile with 2015/1985 K reservoirs.

## Lagged PCG cap and subsequent oscillation

With `lagged-v1`, `dt=1e-9 s`, mobility `0.125`, `rhos_tilde=5e-6`,
and `rtol=atol=1e-12`, caps of 2000 and 2300 both refuse the first step.
A cap of 2600 completes step 1 but refuses step 2. This brackets the
first-step cap threshold; it does not identify the failing subsolve or
establish a condition-number estimate. The same exception is emitted by
PCG for both phase and potential. The constant-coefficient phase operator
already has a matching transform preconditioner; attributing the cap to
phase conditioning from the timestep alone is not justified.

A cap of 20000 lets eight steps finish, but integrated latent heat alternates
sign and its magnitude rises from `4.14e-6` at step 1 to `1.57e-2` at step 8.
At step 8 `phi_res=3.38e-17`, `psi_res=2.56e-12`, and displacement is
`-1.10e-7 m`. Raising the cap therefore does not remove the oscillation.
These data do not identify the growing mode or prove the periodic port's
`4.71e9 s^-1` local coupling estimate is the mixed-boundary amplification rate.

## Original scheme comparison: confounded by CLI defaults

The original 16-rank runs did report `-1.372649e-8 m` (`lagged-v1`,
`dt=1e-10 s`) versus `-1.626303e-18 m` (`joint-test6`, `dt=1e-9 s`)
at `t=1e-8 s`. The joint CLI's run manifest confirms that switching schemes
also changed `rhos_tilde` from `5e-6` to `39100` and mobility from `0.125`
to `1.591635086789624e-11`. The two first-step centroid displacements printed
the same near-roundoff value **at different times**; that does not show
first-step field equality. The ten-order displacement ratio is not evidence
of a scheme-only discrepancy. Equal thresholded area is not a field error
bound, and similar heat balances do not validate either migration rate.

The original joint runs at `t=1e-7 s` completed at all three timesteps, but
their near-roundoff displacements cannot demonstrate migration convergence.
The quoted serial profile (0.33 s/step, Newton 1–2, FGMRES 5–9) was a six-step
sample with the joint defaults, not a matched test5-scale cost benchmark.

## Controlled joint timestep check

Explicitly setting `--mobility 0.125 --rhos-tilde 5e-6` removes the
parameter confound. With the same timestep and cap (20000), at `t=8e-9 s`
the joint solve finishes with displacement `-1.107030e-8 m` and latent
heat `-7.475664e-5`, versus lagged-v1's oscillatory result above. This is
an early-time observation, not a long-time stability guarantee.

At the smaller **matched** timestep `dt=1e-10 s` and the default cap of
2000, both schemes complete 80 steps to `t=8e-9 s`. The displacements
are `-1.202847e-8 m` (lagged-v1) and `-1.197407e-8 m` (joint-test6), a
difference of `5.44e-11 m` (0.45% of the lagged displacement). This
comparison controls for both the coefficients and timestep; it is a
single-window comparison of one observable, not field equivalence.

With the default cap of 2000, joint-test6 reached the same final time of
`1e-8 s` at three timestep levels:

| dt (s) | Steps | Centroid displacement (m) |
|---:|---:|---:|
| 1e-9 | 10 | -1.287950e-8 |
| 5e-10 | 20 | -1.332816e-8 |
| 2.5e-10 | 40 | -1.354743e-8 |

The ratio of successive displacement differences is 2.05. For the final
60,000-cell VTI fields, ratios of successive RMS differences are 2.048
(`phi`), 2.058 (`T`), 2.058 (`psi`), and 2.046 (`rho`). That supports
first-order temporal self-convergence on this grid and short window.
It does not establish a production migration rate, test5 schedule
equivalence, or readiness for the 500,000-step reference window.

## Regression verification

The default build succeeded. The focused CTest selection
`bc\.|checkpoint|physics_identity|monotone|abi|handwritten|affine`
passed **64/64**: 27/27 without the `mpi` label and 37/37 with it,
run in separate phases. This is not a full-suite or MGIS run.

Reproduction (replace `DT`, `STEPS`, `SCHEME`, `CAP` and `OUT`):

```bash
OMP_NUM_THREADS=1 OMP_PROC_BIND=false build/src/alouette boundary_pore_run \
  --nx 100 --ny 600 --lx 50e-6 --ly 300e-6 --radius 25e-6 \
  --center-y-frac 0.8333333333333334 --dt DT --steps STEPS \
  --mobility 0.125 --rhos-tilde 5e-6 --scheme SCHEME \
  --max-iter CAP --snapshot-every 0 --out OUT
```

Session logs and frames: `/tmp/opencode/dt1e9_probe/` (original runs),
`/tmp/opencode/test5-verify.tHz37z/`, and
`/tmp/opencode/test5-refine.Wyi27s/` (controlled reruns).
