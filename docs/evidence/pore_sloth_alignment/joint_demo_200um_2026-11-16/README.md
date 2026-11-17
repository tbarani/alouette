# Joint test6 200 µm-domain demonstration — 2026-11-16

**Status:** exploratory alouette-only run. Not a reference comparison, physical
validation, AMR result or converged long-trajectory claim. No SLOTH build/run
occurred.

## Configuration

- Domain `50 x 200 µm`; right-wall half-pore `R=25 µm`, centered at
  `y=100 µm` (`--center-y-frac 0.5`), so the initial pore has 75 µm of
  clearance above and below.
- Grid `200 x 800` (`h=0.25 µm`, `epsilon/h=4`); same `1e5 K/m` gradient as
  the first demonstration: bottom/top `2010/1990 K`.
- `epsilon=1 µm`, `sigma=0.57 J/m²`, `D_v=1e-3 m²/s`, `xi=1`, `k=1e4`,
  `kappa_s/kappa_g=2.25/0.63 W/(m K)`.
- `rhos=3.91e4 mol/m³`, **`rhos_tilde=5e-6 mol/m³`**, computed mobility
  `0.12446586378694859 m³/(J s)` (the formula, not the `-mob 250` override).
- `--prepare-heat 1`, `dt=5e-9 s`, 20,000 steps to `1e-4 s`; Newton rtol
  `1e-9`, atol `1e-16`; FGMRES restart 30, cap 300, rtol `1e-8`; heat
  rtol/atol `1e-12`.
- 24 MPI ranks x 2 OpenMP threads, explicit `ppr:12:socket:PE=2` binding.
  48 threads on 32 physical cores (SMT); not 48 physical cores.

The exact command is `command.txt`; resolved arguments, ranks, thread count
and checkpoint fingerprint are in `run_manifest.json`.

## Result

The run completed all 20,000 steps with no failure. Every step used Newton 3 /
FGMRES 15; phase and potential normalized residuals stayed at `~4e-16` and
`~3e-18`; the thermal balance error stayed at `~1e-11 W/m`. Median step wall
was `0.18 s`; the run took about 60 minutes and wrote 41 frames (486 MB in the
gitignored `out_pore_joint_demo_200um_2026-11-16/`).

Reflected closed `phi=0.5` contour, read through the real VTK reader:

| t [s] | centroid y [m] | area [m²] | circularity | width/height |
|---:|---:|---:|---:|---:|
| 0 | `1.000000e-4` | `1.963459e-9` | `0.999989663` | `1.000000109` |
| `2e-5` | `9.367783e-5` | `1.962076e-9` | `0.999643880` | `0.985717498` |
| `4e-5` | `8.734951e-5` | `1.960389e-9` | `0.999022964` | `0.969194869` |
| `6e-5` | `8.099309e-5` | `1.958699e-9` | `0.997816505` | `0.950210509` |
| `8e-5` | `7.461200e-5` | `1.957007e-9` | `0.995870532` | `0.928890782` |
| `1e-4` | `6.821097e-5` | `1.955342e-9` | `0.992939211` | `0.904879161` |

Final displacement is **`-3.178903e-5 m` (31.79 µm downward)**, about 1.27
initial radii. The pore remains closed and well above the bottom reservoir
(final bottom edge `~43.2 µm`). Relative area change is `-4.134e-3`;
circularity changes by `-7.050e-3`; width/height changes by `-9.512e-2`.
The pore is now clearly elongated along the migration direction: height
`52.57 µm` vs width `47.57 µm` (about 10.5% taller than wide). The diffuse-
weight centroid from the CLI agrees: `-3.176388e-5 m`.

The deformation grows monotonically with migration distance: width/height
`1.000 -> 0.986 -> 0.969 -> 0.950 -> 0.929 -> 0.905` at `0, 2, 4, 6, 8,
10 x 1e-5 s`. This is a measured exploratory trend, not a converged shape
law.

## Why 200 µm, not 300 µm

A 50×300 µm pilot (200×1200) was refused by the steady-heat PCG at the
verified `rtol=1e-12`: the true residual stagnated at `1e-6` against a stop
of `8.04e-7` (RHS norm `8.04e5`), and raising the cap from 2000 to 6000 did
not move it. That is the roundoff floor of this preconditioned solve, not a
slow-convergence trend. The 200 µm box converges cleanly at 2000 iterations
and provides enough runway for the observed 31.8 µm migration. Loosening the
heat tolerance for 300 µm would be a separate, documented numerical choice,
not a silent fix.

## Restart verification

The final checkpoint was loaded twice and advanced one step at `dt=5e-9`:
serial and 24×2. The two post-step states agree to:

| field | max absolute difference |
|---|---:|
| `phi` | `8.549e-15` |
| `T` | `2.274e-13` |
| `psi` | `5.684e-14` |
| `rho` | `5.336e-20` |
| `phi_old`, `T_old`, `psi_old` | `0` (bit-identical) |

The serial single step took `3.59 s`; the 24×2 step took `0.185 s`.

## Files

| File | Content |
|---|---|
| `pore_motion.gif` | 41-frame contour animation |
| `pore_contours.png` | initial/intermediate/final contours |
| `contour_metrics.csv` | per-frame reflected contour metrics |
| `contour_summary.json` | initial/final deltas and scope |
| `diagnostics.csv` | per-step CLI diagnostics |
| `logs/run.log` | complete 20,000-step log |
| `run_manifest.json` | resolved arguments, ranks, threads, fingerprint |
| `checkpoint.h5` | final seven-field checkpoint |
| `restart_serial_vs_24x2.json` | restart cross-rank comparison |
| `logs/restart-{serial,24x2}.log` | restart commands' output |
| `SHA256SUMS` | file identities |

The 41 VTK frames remain in the gitignored
`out_pore_joint_demo_200um_2026-11-16/` at the repository root.

## Reproduction

```bash
export PATH="$PWD/.spack-env/view/bin:$PATH"
OMP_NUM_THREADS=2 OMP_PLACES=threads OMP_PROC_BIND=close \
mpirun --use-hwthread-cpus --map-by ppr:12:socket:PE=2 --bind-to hwthread -np 24 \
  ./build/src/alouette boundary_pore_run --scheme joint-test6 \
  --nx 200 --ny 800 --lx 5e-5 --ly 2e-4 --radius 2.5e-5 --center-y-frac 0.5 \
  --rhos-tilde 5e-6 --steps 20000 --dt 5e-9 --prepare-heat 1 \
  --newton-atol 1e-16 --snapshot-every 500 \
  --checkpoint out_pore_joint_demo_200um_2026-11-16/checkpoint.h5 --checkpoint-every 2000 \
  --out out_pore_joint_demo_200um_2026-11-16
/usr/bin/python3 scripts/pore_joint_report.py out_pore_joint_demo_200um_2026-11-16 --movie
```

## Limits

- No SLOTH reference run; no cross-code agreement claim.
- No physical UO2 validation; the `5e-6` density is a named script-density
  demonstration option, not a test6 source default.
- No AMR, GPU, 3D, large-rank or long-window convergence claim.
- One grid level (`epsilon/h=4`); the 300 µm geometry was not run at the
  verified heat tolerance.
- The contour metric is a reflected piecewise-linear `phi=0.5` polygon;
  sub-cell and interface-width uncertainty are not separately budgeted here.
