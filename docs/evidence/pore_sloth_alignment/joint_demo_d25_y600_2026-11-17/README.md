# User-corrected pore diameter: 25 µm, full 100×600 µm box

Date: 2026-11-17. This is a new exploratory Cartesian initial-value problem,
not a SLOTH comparison or physical validation.

## Frozen geometry and parameters

The user explicitly confirmed **25 µm diameter**. Use `--radius 1.25e-5`,
not the `2.5e-5` radius used by prior runs and the reference source default.
The previous 50 µm-diameter run was interrupted on this correction; its
outputs remain under `../joint_demo_tally_2026-11-17/` and the gitignored
`out_pore_joint_demo_600um_2026-11-17/`.

- Full Cartesian pore, radius **12.5 µm**, centre `(50,300) µm`.
- Domain **100×600 µm**, grid **400×2400**, spacing **0.25 µm**. The diameter
  spans 100 cells; interface epsilon stays 1 µm (`epsilon/h=4`).
- Midpoint T 2000 K and gradient `1e5 K/m`; bottom/top **2030/1970 K**.
- `rhos_tilde=5e-6`, `rhos=39100`, computed mobility
  `0.12446586378694859`; other thermodynamics/transport unchanged.
- New analytic tanh phase and explicit `--prepare-heat 1`. No old
  checkpoint interpolation or rescaling.
- Heat rtol/atol `1e-12`; Newton rtol/atol `1e-9/1e-16`; FGMRES rtol
  `1e-8`. No coefficient changes, phase clipping or relaxed tolerances.

## Executed smaller-pore pilots

Both used **32 MPI ranks × 1 thread**, one physical core per rank, and the
same final time **`1e-7 s`**. The heat iteration cap was 200 to bound pilot
cost; both completed without reaching it.

| Case | dt | Steps | Median step [s] | Contour displacement [m] |
|---|---:|---:|---:|---:|
| `dt1e-8` | `1e-8` | 10 | 1.647224 | `-3.620366e-8` |
| `dt5e-9` | `5e-9` | 20 | 1.380326 | `-3.615992e-8` |

The two contour displacements differ by **0.121%** of the finer result.
Max common-time field differences are phase `4.055e-5`, T `2.241e-6 K`,
psi `3.114e-3`. This is a two-level short-window sensitivity measurement,
not a convergence order or a long-trajectory accuracy bound. History
arrays in the two checkpoints refer to different previous physical times;
their differences in `time_comparison.json` are not common-time errors.

The real-VTK full-pore contour check (`--no-reflect`) gives initial width
and height **24.998764 µm**, and full area `4.908359e-10 m²`, consistent with
radius 12.5 µm. Both final pilot contours are single closed loops.

Each pilot subdirectory records command/environment, return code, timing,
full log, resolved run manifest and contour report. Checkpoints and VTK
files are under `/tmp/opencode/pore_d25_y600_*_20261117*`.

## Long run

Select dt `1e-8`, **10,000 steps to `1e-4 s`**, 32×1, with the default heat
iteration cap 2000 and the same tolerances as the pilots. Save 41 frames
(initial plus every 250 steps), and checkpoint every 1000 steps.

Projected stepping time: `10000*1.647224 s = 4.58 hours`, plus setup/I/O
and any iteration growth. Approximately 3 GB of VTK output is expected.
The current status and command are in `long_job.json`, `long_command.txt`
and `logs/long_run.log`. **Pilot success is not long-run completion.**
Output directory:
`/home/tb263902/projects/alouette/out_pore_joint_demo_d25_y600_2026-11-17/`.

After successful completion, read every frame with real VTK and use
`scripts/pore_joint_report.py --no-reflect --movie` to measure/animate
deformation. Report actual motion, area, circularity and width/height;
do not assume that the smaller pore must deform more.

No production source changes were needed for this diameter correction.
The latest rerun boundary suite is the preceding y-extension check:
28/28 in 23.24 s. The historical 273/273 full suite predates the full-x
CLI extension. No new full suite, MGIS, AMR, GPU, 3D, experimental
validation or axisymmetric equivalence is claimed.
