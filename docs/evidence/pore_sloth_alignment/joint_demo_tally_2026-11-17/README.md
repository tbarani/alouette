# Full pore, y enlarged threefold — 2026-11-17

## User request and geometry

The user asked for a 2–3× extension of the **current 200 µm y dimension**.
Selected: **100×600 µm**, full Cartesian pore centred at `(50,300) µm`,
radius 25 µm, grid **400×2400**. Spacing stays 0.25 µm (`epsilon/h=4`).
Initial y clearance is 275 µm on either side. Do not interpret this as an
axisymmetric discretization or reference-SLOTH equivalence.

Preserve the `1e5 K/m` gradient and midpoint 2000 K: bottom/top
**2030/1970 K**. Preserve `rhos_tilde=5e-6`, computed mobility
`0.12446586378694859`, and all other demonstration physics. This is the
script-density demonstration, not the frozen source-default-density fixture.

The previous 100×200 µm full-x run was interrupted on the user's steering.
Its output/log is retained under
`../joint_demo_fullx_2026-11-17/` and
`out_pore_joint_demo_fullx_2026-11-17/`. The larger domain starts from its own
analytic phase/linear T plus explicit `--prepare-heat 1`; no smaller-domain
checkpoint is interpolated or relabelled.

## Executed preflight

All jobs were sequential. All used heat `rtol=atol=1e-12`, Newton
`rtol=1e-9, atol=1e-16`, FGMRES rtol `1e-8`. Pilot heat iteration cap was
200 to bound failure cost; every pilot succeeded without reaching that cap.
No solver, equation, or tolerance relaxation was needed. The earlier
50×300 µm pilot failure is not a general height ceiling.

| Pilot | dt [s] | Steps / final time | Placement | Median step [s] |
|---|---:|---|---|---:|
| `pilot_600um` | `1e-8` | 3 / `3e-8 s` | 24×2 | 2.058995 |
| `600um_dt1e-8_24x2` | `1e-8` | 10 / `1e-7 s` | 24×2 | 2.091870 |
| `600um_dt5e-9_24x2` | `5e-9` | 20 / `1e-7 s` | 24×2 | 1.697369 |
| `600um_dt1e-8_32x1` | `1e-8` | 10 / `1e-7 s` | 32×1 | 1.781600 |

Each subdirectory contains `command.json`, `result.json`, and `run.log`.
Pilot outputs/checkpoints are under `/tmp/opencode/pore_tally_*_20261117*`;
the summaries and comparisons are copied here.

At common final time `1e-7 s`:

- dt `1e-8` versus `5e-9`: max phase difference `4.640e-5`, max T
  difference `3.363e-6 K`, max psi difference `5.495e-3`.
  Full-pore polygon displacements are `-3.936073e-8 m` and
  `-3.930678e-8 m`, a **0.137%** difference relative to the finer result.
  This is two-level startup sensitivity, not a measured order or long-window
  accuracy bound. Historical three-level first-order evidence remains for
  the smaller geometry only.
- 24×2 versus 32×1 at dt `1e-8`: max phase difference `9.015e-14`,
  T `2.274e-13 K`, psi `2.842e-13`, rho `4.930e-19`.
  32×1 is about **1.17× faster** on this pilot (15% less time).
- Checkpoint history fields at *different dt* refer to different previous
  times; the history differences in `time_comparison.json` are not
  common-time accuracy comparisons.
- Both pilot final full-pore contours are single closed loops, read with the
  real VTK reader and `--no-reflect`. Analytic contour self-tests pass.

## Long-job selection and limits

Preserve the previous final time `1e-4 s`, dt `1e-8`, **10,000 steps**.
Use **32 MPI ranks × 1 thread**, explicitly bound to all 32 physical cores:
the requested 24×2 placement was tested but is slower on this larger grid.
Use the default heat cap 2000 (not a looser tolerance), snapshots every 250
steps (41 frames including initial), checkpoints every 1000 steps.

Projected stepping time from the 32×1 pilot: `10000*1.7816 s = 4.95 hours`,
excluding output, setup, and possible iteration growth. Expected frame
storage is roughly 3 GB, plus the checkpoint/log. This is a cost projection,
not a completion guarantee. Preserve all failed/interrupted output.

Long-job status is reported in `long_job.json` and `logs/long_run.log`;
successful pilot results do not mean the long run has completed.

No new production code was changed for the y extension. The historical
273/273 suite result predates the full-x CLI extension; only the checks
explicitly rerun here may be quoted for the current working tree.
The current `bc.*` suite passed **28/28 in 23.24 s**, including the full-x
CLI regression; Doxygen is warning-clean and `git diff --check` passes.
No SLOTH build/run, physical validation, AMR, GPU, 3D, large-rank or
long-window mesh/time-convergence claim is made.
