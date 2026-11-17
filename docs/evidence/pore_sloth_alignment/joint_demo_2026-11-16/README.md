# Joint test6 long moving-pore demonstration — 2026-11-16

**Status:** exploratory alouette-only run. Not a reference comparison, physical
validation, AMR result or converged long-trajectory claim. No SLOTH build/run
occurred.

## Configuration

- Grid `200 x 400` on `50 x 100 µm` (`h=0.25 µm`, `epsilon/h=4`), right-wall
  half-pore `R=25 µm`, centre `y=50 µm`.
- Bottom/top `2005/1995 K`; `epsilon=1 µm`, `sigma=0.57 J/m²`, `D_v=1e-3 m²/s`,
  `xi=1`, `k=1e4`, `kappa_s/kappa_g=2.25/0.63 W/(m K)`.
- `rhos=3.91e4 mol/m³`, **`rhos_tilde=5e-6 mol/m³`**, computed mobility
  `0.12446586378694859 m³/(J s)` (the formula, not the `-mob 250` override).
- `--prepare-heat 1`: zero-source steady heat at the analytic tanh phase, then
  `psi=psi_eq(T_a)`; the analytic linear temperature remains `T_b`. This is a
  named demonstration preparation, not the reference pre-calculation.
- `dt=2.5e-9 s`, 20,000 steps, `Tf=5e-5 s`; Newton rtol `1e-9`, atol `1e-16`;
  FGMRES restart 30, cap 300, rtol `1e-8`; heat rtol/atol `1e-12`.
- 24 MPI ranks x 2 OpenMP threads, explicit `ppr:12:socket:PE=2` binding.
  48 threads on 32 physical cores (SMT); not 48 physical cores.

The exact command is `command.txt`; the resolved arguments, ranks, thread
count and checkpoint fingerprint are in `run_manifest.json`.

## Result

Run completed all 20,000 steps with no failure. Every step used Newton 3 /
FGMRES 15; phase and potential normalized residuals stayed at `~3e-16` and
`~2e-18`; the thermal balance error stayed at `~1e-12 W/m`. Median step wall
was `0.084 s`; the run took about 28 minutes and wrote 101 frames (654 MB in
the gitignored `out_pore_joint_demo_2026-11-16/`).

Reflected closed `phi=0.5` contour, read through the real VTK reader:

| t [s] | centroid y [m] | area [m²] | circularity | width/height |
|---:|---:|---:|---:|---:|
| 0 | `5.000000e-5` | `1.963459e-9` | `0.999989662` | `1.000000000` |
| `1e-5` | `4.715799e-5` | `1.963099e-9` | `0.999810756` | `0.995067114` |
| `2e-5` | `4.433364e-5` | `1.962387e-9` | `0.999675186` | `0.989780476` |
| `3e-5` | `4.150614e-5` | `1.961750e-9` | `0.999427454` | `0.984766842` |
| `4e-5` | `3.867786e-5` | `1.961089e-9` | `0.999035183` | `0.980417091` |
| `5e-5` | `3.585161e-5` | `1.960405e-9` | `0.998469628` | `0.976823170` |

Final displacement is **`-1.414839e-5 m` (14.15 µm downward)**, about 57% of
the initial radius, toward the hot bottom reservoir. The pore remains closed
and well above the reservoir (final bottom edge `~10.85 µm`). Relative area
change is `-1.556e-3`; circularity changes by `-1.520e-3`; width/height changes
by `-2.318e-2`. The pore is measurably elongated along the migration direction
(height `50.48 µm` vs width `49.31 µm`). The diffuse-weight centroid from the
CLI agrees: `-1.412352e-5 m`.

The deformation is small but monotone and resolved over many frames; it is
**not** a converged shape claim. The 200×400 grid is one level (`epsilon/h=4`);
no 400×800 or long-window temporal study was run.

## Restart verification

The final checkpoint was loaded twice and advanced one step at `dt=2.5e-9`:
serial and 24×2. The two post-step states agree to:

| field | max absolute difference |
|---|---:|
| `phi` | `2.887e-15` |
| `T` | `2.274e-13` |
| `psi` | `5.684e-14` |
| `rho` | `4.235e-20` |
| `phi_old`, `T_old`, `psi_old` | `0` (bit-identical) |

This verifies the long-run checkpoint identity and cross-rank continuation.
The serial single step took `1.44 s`; the 24×2 step took `0.0887 s` (startup
and one step, not a scaling measurement).

## Files

| File | Content |
|---|---|
| `pore_motion.gif` | 101-frame contour animation |
| `pore_contours.png` | initial/intermediate/final contours |
| `contour_metrics.csv` | per-frame reflected contour metrics |
| `contour_summary.json` | initial/final deltas and scope |
| `diagnostics.csv` | per-step CLI diagnostics |
| `run.log` | complete 20,000-step log |
| `run_manifest.json` | resolved arguments, ranks, threads, fingerprint |
| `checkpoint.h5` | final seven-field checkpoint |
| `restart_serial_vs_24x2.json` | restart cross-rank comparison |
| `logs/restart-{serial,24x2}.log` | restart commands' output |
| `SHA256SUMS` | file identities |

The 101 VTK frames remain in the gitignored
`out_pore_joint_demo_2026-11-16/` at the repository root.

## Reproduction

```bash
export PATH="$PWD/.spack-env/view/bin:$PATH"
OMP_NUM_THREADS=2 OMP_PLACES=threads OMP_PROC_BIND=close \
mpirun --use-hwthread-cpus --map-by ppr:12:socket:PE=2 --bind-to hwthread -np 24 \
  ./build/src/alouette boundary_pore_run --scheme joint-test6 \
  --nx 200 --ny 400 --lx 5e-5 --ly 1e-4 --radius 2.5e-5 \
  --rhos-tilde 5e-6 --steps 20000 --dt 2.5e-9 --prepare-heat 1 \
  --newton-atol 1e-16 --snapshot-every 200 \
  --checkpoint out_pore_joint_demo_2026-11-16/checkpoint.h5 --checkpoint-every 2000 \
  --out out_pore_joint_demo_2026-11-16
/usr/bin/python3 scripts/pore_joint_report.py out_pore_joint_demo_2026-11-16 --movie
```

## Limits

- No SLOTH reference run; no cross-code agreement claim.
- No physical UO2 validation; the `5e-6` density is a named script-density
  demonstration option, not a test6 source default.
- No AMR, GPU, 3D, large-rank or long-window convergence claim.
- The contour metric is a reflected piecewise-linear `phi=0.5` polygon;
  sub-cell and interface-width uncertainty are not separately budgeted here.
