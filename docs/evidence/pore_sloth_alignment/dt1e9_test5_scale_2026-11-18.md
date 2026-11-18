# dt=1e-9 at the frozen test5 scale: scheme comparison, 2026-11-18

Diagnostic session on `main` at `656a994` (post merge-repair), serial or
`mpirun -np 16`, `OMP_NUM_THREADS=1`, default Release build. Frozen fixture from
`docs/DESIGN_BC_PORE_SCHEDULE_2026-11-16.md`: `nx=100 ny=600 lx=50e-6 ly=300e-6
radius=25e-6 center=(lx, 5/6 ly) temp=2000 gradt=1e5` (ends 2015/1985 K),
`eps=1e-6` (`eps/dx = eps/dy = 2`). Raw logs under `/tmp/opencode/dt1e9_probe/`
(session evidence, not archived).

## 1. The lagged-v1 PCG cap is mild in count, but dt=1e-9 is not trusted there

`BoundaryPoreSolver::pcg_solve` (lagged-v1 phase and potential subsolves) with the
default `--max-iter 2000 --rtol 1e-12` **refuses** at the first step at `dt=1e-9`
("PCG cap exhausted", exit 1). Bisecting the cap, one step needs **between 2301 and
2600** iterations (2300 refuses, 2600 passes). At `dt=1e-10` the default 2000 cap
suffices (2026-11-16 scan), so the iteration growth is a dt effect: the phase
matrix is `(1/dt + S) I + M lambda A_N`, and as `1/dt` falls from 1e10 to 1e9 the
diffusion part dominates the mass, degrading the spectral preconditioner.

With the cap raised (`--max-iter 20000`), 8 steps at `dt=1e-9` run but the latent
heat grows with alternating sign and ~x1.7 per step (`4.1e-6, -7.3e-4, 8.3e-4,
-1.9e-3, 3.1e-3, -5.8e-3, 9.8e-3, -1.6e-2`) — the explicit phase source at
`dt * 4.71e9 s^-1 ~ 4.7` (the §11 item 7 loop gain) is the growing mode; solver
residuals are converged (`phi_res ~ 3e-17`), so this is NOT a linear-tolerance
artifact. This matches the 2026-11-16 np=16/32 blow-up at step 6. The opt-in
`--stabilization` damps it (S=1e10: 100 stable steps) but the displacement is
S-dependent, as recorded before.

## 2. joint-test6 runs dt=1e-9 stably, cheaply, and dt-converged

`--scheme joint-test6` at `dt=1e-9`, same fixture:

- 6 steps serial: Newton 1-2, FGMRES 5-9, Schur 68-129 (`schur_cap=0`, never hit),
  heat 26 iterations, `phi_res ~ 1e-25`, wall 0.26-0.41 s/step serial
  (`profile_total ... avg_step=0.3276`).
- dt-convergence at fixed `t = 1e-7 s`: `dt=1e-9` (100 steps) and `dt=5e-10`
  (200 steps) give **identical printed** `disp_y = -7.426785e-18`;
  `dt=2.5e-10` (400 steps) gives `-7.372575e-18` (0.7% relative). Latent
  `-1.7295e-5 / -1.7252e-5 / -1.7336e-5`. Heat balance `~1e-10 W/m`,
  potential budget `~1e-20`, area `9.825e-10 m^2` in all three.

So at the frozen scale the reference-faithful joint scheme is the one that can
hold `dt=1e-9`; the lagged-v1 PCG cap is a symptom of that scheme's conditioning
at this dt, not the primary blocker.

## 3. NEW first-divergence finding: the two schemes disagree by 1e10 in disp_y at t=1e-8

Same fixture, `mpirun -np 16`, same final time `t = 1e-8 s`:

| scheme | dt, steps | disp_y at t=1e-8 | centroid_y | latent | heat bal |
|---|---|---:|---|---:|---:|
| lagged-v1 | 1e-10, 100 | **-1.372649e-08 m** | 2.499862735e-04 | -5.990e-5 | -9.8e-11 |
| joint-test6 | 1e-9, 10 | **-1.626303e-18 m** | 2.500000000e-04 | -6.525e-5 | -9.5e-11 |

The FIRST step is identical (`disp_y = -1.626303e-19` in both). Afterwards
lagged-v1 drifts smoothly and monotonically at ~-1.4e-10 m per step (a ~1.4 m/s
apparent velocity — not a plausible test5 migration rate), while joint-test6
stays at ~1e-18 m. Latent heat and heat balance agree to ~10% between the
schemes, and the thresholded area is identical, so the phi fields are close in
magnitude; the centroid asymmetry is what differs.

Disposition: recorded as an OPEN first-divergence item between the two local
schemes. Arbitrating it against the SLOTH reference is blocked (W01 paused by
user instruction: no SLOTH builds/runs). The local next step is a pointwise
field comparison at t=1e-8 (phi/psi frames from both schemes plus the integrated
driving term), which the W03 prescribed-state tooling can produce without the
reference.

## 4. Cost note

joint-test6 at 100x600: 0.33 s/step serial, ~0.26 s/step at np=16 for the first
steps. The frozen 500,000-step `dt=1e-9` candidate would still be hours-to-tens-
of-hours on this uniform grid — unchanged conclusion: full test5 needs AMR (out
of scope) or a justified coarser/larger-dt study, now additionally gated on
resolving the §3 scheme divergence.
