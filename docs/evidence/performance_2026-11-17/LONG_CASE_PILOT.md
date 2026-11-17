# Long-case pilot: baseline vs optimized pore solver

**Date:** 2026-11-17  
**Purpose:** measure the optimized worktree build against the exact binary
that completed the 10,000-step half-x long case.

## Source identity

| Item | Value |
|---|---|
| Baseline binary | `/home/tb263902/projects/alouette/build/src/alouette` |
| Baseline SHA-256 | `55c7e3a3673124acd7b8ee4a69557674ae63b368d722dbea1bfb96ffb7a4fe19` |
| Long-run record | `docs/evidence/pore_sloth_alignment/joint_demo_d25_y600_halfx_2026-11-17/long_job.json` |
| Candidate binary | `.worktrees/performance-pore-core/build/src/alouette` |
| Candidate SHA-256 | `cff7b04097e9f552e5947fcafbe67afbcf9d1f76122cb54f321738acfdc2e00d` |
| Candidate implementation | P0-P4b plus the first P5 slice |

The baseline SHA-256 matches the `executable_sha256` recorded by the completed
long run, so the comparison is against the real long-case executable, not a
reconstruction.

## Command

Both runs used the long-case geometry and tolerances:

```text
OMP_NUM_THREADS=1 OMP_PLACES=cores OMP_PROC_BIND=close
mpirun --map-by ppr:16:socket --bind-to core -np 32 <binary> boundary_pore_run
  --scheme joint-test6 --nx 200 --ny 2400 --lx 5e-5 --ly 6e-4
  --radius 1.25e-5 --center-x-frac 0.5 --center-y-frac 0.8333333333333334
  --rhos-tilde 5e-6 --steps <N> --dt 1e-8 --prepare-heat 1
  --newton-atol 1e-16 --snapshot-every 0 --out <dir>
```

`--snapshot-every 0` writes only the final frame, so the comparison measures
stepping, not frame output. The production long run also wrote frames and
checkpoints on cadence; those costs are outside this pilot.

## Results

`step_wall` is the CLI's per-step max-over-ranks time for `solver.step()`.

| Pilot | Baseline median | Candidate median | Speedup | Time saved |
|---|---:|---:|---:|---:|
| 50 steps, run 1 | 0.572600 s | 0.455235 s | 1.258x | 20.5% |
| 50 steps, run 2 | 0.579962 s | 0.460630 s | 1.259x | 20.6% |
| 50 steps, combined | 0.573708 s | 0.458830 s | 1.250x | 20.0% |
| 200 steps | 0.607531 s | 0.482865 s | 1.258x | 20.5% |
| 50 steps, full P5 row-halo build | 0.576281 s | 0.438466 s | 1.306x | 23.3% |
| 200 steps, full P5 row-halo build | 0.607531 s | 0.456531 s | **1.331x** | **24.9%** |
| 200 steps, quiet rerun 2026-11-17 19:35 (load1 ≈ 0.36), baseline A/B | 0.665882 / 0.653728 s | 0.497799 s | **1.328x** | 24.7% |

The two 50-step runs were taken in separate baseline/candidate pairs; the
200-step pair is a single longer confirmation. The full-P5 rows rerun the same
protocol after halo-only storage. A quiet-machine rerun (1-minute load ≈ 0.36)
repeated 200 steps as baseline A, candidate, baseline B: medians 0.665882,
0.497799 and 0.653728 s, i.e. **1.328x** versus the combined baseline median —
consistent with the earlier 1.331x and recorded under
[quiet_rerun_20261117/](quiet_rerun_20261117/). Still not the full 10,000-step
case.

## Physical comparison

At the 200-step endpoint (`t = 2e-6 s`), the final diagnostics agree to printed
precision for the quantities that describe the state:

| Quantity | Baseline | Candidate |
|---|---:|---:|
| centroid_y | 0.00049948693256849958 | 0.00049948693256849958 |
| displacement_y | -5.1306743149869861e-07 | -5.1306743149869861e-07 |
| pore_area | 4.9025000000004791e-10 | 4.9025000000004791e-10 |
| pore_weight | 3679.1978511161437 | 3679.1978511161437 |
| latent_heat | 1.7462630563387403e-06 | 1.7462630563389465e-06 |
| heat_balance | 7.3079320372926304e-12 | 7.3079320372926304e-12 |

The solver diagnostics differ, as do the fields at very small magnitudes.
The follow-up [residual audit](RESIDUAL_AUDIT.md) measures a maximum phi
difference of 1.28342e-13 and T difference of 2.27374e-13 K after 200 steps.
It establishes contraction-sensitive same-input operator differences and
cross-checks both Newton solutions from the actual late-time checkpoint.
The heat residual differs by up to 0.88% relative; blanket "only residuals
differ at roundoff" wording is not justified. No physical or reference-validation
claim is made from this pilot.

## Where the candidate time goes

A 20-step candidate profile (`--profile 1`) gives the cumulative breakdown:

| Region | Seconds / step | Share |
|---|---:|---:|
| FGMRES (incl. Schur) | 0.3421 | 75% |
| Heat | 0.0474 | 10% |
| Line search | 0.0214 | 5% |
| Linearization | 0.0176 | 4% |
| Initial residual | 0.0091 | 2% |
| Budgets | 0.0060 | 1% |
| Reconstruction/entry/commit | 0.0059 | 1% |

The inner Schur solve is the dominant remaining cost: 19,651 Schur iterations
for 334 FGMRES iterations over 20 steps (~59 inner iterations per outer
application). That is the natural target for P9, not further heat-plan work.

## Limits

- These are **pilots**, not the full 10,000-step run. The completed baseline
  long run took 6,205.7 s; at the measured 1.25x rate the candidate would take
  about 5.0 ks (~1.4 h), before output/checkpoint differences.
- Late-time pore motion, iteration growth and output cadence are not measured
  here. A full candidate run remains the definitive long-case check.
- No physical validation, AMR, GPU, large-rank or multi-node claim is made.
