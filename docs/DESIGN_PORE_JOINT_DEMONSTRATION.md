# Joint-test6 long demonstration protocol — 2026-11-16

User requested a long moving/deforming pore simulation and suggested 24 MPI
ranks x 2 OpenMP threads. This does not lift the prohibition on SLOTH runs.

## Distinct configurations

1. `test6-source-default-density`: `rhos_tilde=39100`, computed mobility
   `1.591635086789624e-11`; the W03 frozen input is NOT changed.
2. `joint-script-density-demo-v1`: explicitly selected `rhos_tilde=5e-6`,
   computed mobility `0.12446586378694859`, all other thermodynamics unchanged.
   The density is the option in PoroMigration
   `clusters/run_example_{topaze,pleiades}.sh` (lines 50/35), NOT a test6
   source default or a claim that either script runs test6. These scripts
   select `-mob 250`, corresponding to 0.125 at 2000 K; here mobility remains
   the computed formula, not that explicit override.

Use source geometry: 50x100 µm, right-wall half-pore radius25 µm, centre y50 µm,
epsilon1 µm, bottom/top2005/1995 K. Uniform grids 100x200 (diagnostic,
epsilon/h=2), 200x400 (epsilon/h=4), and optionally 400x800 (epsilon/h=8)
at fixed physical parameters. No phase pre-relaxation is claimed. Explicit
`--prepare-heat 1` solves zero-source steady heat at the analytic tanh phase,
sets psi=psi_eq(T_a), and retains analytic linear T as T_b. This is a named
demonstration preparation, not the reference pre-calculation.

## Short-window gates before the long run

- On 200x400, fixed final time1e-7 s with dt1e-8,5e-9,2.5e-9. If the largest
  step fails, retain its failure; try smaller steps, never relax tolerances.
- Compare full fields and reflected phi=0.5 polygon metrics at the SAME time.
  Require successively decreasing phase-field and centroid differences;
  report an order only if the differences are above noise. A long movie is
  exploratory, not a converged trajectory claim.
- Use a system-Python VTK reader for actual VTI/PVTI data; reflect the
  half-pore across the right wall at the **cell-centre coordinates**, without
  duplicating a wall point. No contour saddle cells or open loops accepted.
  Report polygon area, centroid, perimeter, circularity and width/height.
  Translate/refine analytic circles to test the metric code.
- Benchmark the same short case at 24x2 and 8x1, jobs sequential, explicit
  MPI binding. 24x2 uses SMT on this 32-core/64-thread machine.
- Numerical controls: no stabilization, Newton rtol1e-9/atol1e-16;
  FGMRES rtol1e-8, restart30, cap300; heat rtol1e-12/atol1e-12.
  If a tolerance floor is inadequate, tighten it and record why.

## Second demonstration geometry (2026-11-16, user request)

The user asked for a longer domain in y to observe more deformation. A
50×200 µm box with the pore centered at `y=100 µm` (200×800 grid,
`epsilon/h=4`) keeps the same `1e5 K/m` gradient (bottom/top `2010/1990 K`)
and gives 75 µm of clearance above and below the initial pore. It is the
selected geometry. The run is `dt=5e-9`, 20,000 steps to `1e-4 s`, 24×2,
snapshots every 500 steps.

A 50×300 µm pilot (200×1200) was refused by the steady-heat PCG at the
verified `rtol=1e-12`: the true residual stagnated at `1e-6` against a stop
of `8.04e-7` (RHS norm `8.04e5`), and raising the cap from 2000 to 6000 did
not move it. That is the roundoff floor of this preconditioned solve, not a
slow-convergence trend. The 300 µm geometry is therefore not used at the
verified tolerance; the 200 µm box converges cleanly at 2000 iterations.
Loosening the heat tolerance would be a separate, documented numerical
choice, not a silent fix.

**Executed (2026-11-16).** The 200 µm run completed 20,000 steps to `1e-4 s`
on 24×2 with Newton 3 / FGMRES 15 throughout. The reflected contour moved
`31.79 µm` downward (1.27 radii); area changed `-0.413%`, circularity
`-7.05e-3`, and width/height `-9.51e-2` (height `52.57 µm` vs width
`47.57 µm`). The width/height sequence at `0,2,4,6,8,10 x 1e-5 s` is
`1.000, 0.986, 0.969, 0.950, 0.929, 0.905`. The final checkpoint restarted
serially and on 24 ranks with `phi` agreement `8.549e-15` and bit-identical
histories. Record and movie:
`evidence/pore_sloth_alignment/joint_demo_200um_2026-11-16/`.

## Full-pore doubled-x check (2026-11-17)

The reference test6 uses a right-wall symmetry plane, i.e. a half-pore
reduction of a full pore. The half-domain runs above are consistent with that
reduction; they cannot show whether the full pore stays left-right symmetric.
`boundary_pore_run --center-x-frac 0.5` now places a **full** pore inside the
box (default `1.0` preserves the right-wall half-pore arithmetic). The CLI
refuses a full pore that does not fit between the side walls, and the
diagnostics test pins the full/half initial-area ratio at about 2.

Full-domain configuration: `100 x 200 µm`, `400 x 800` (`epsilon/h=4`), pore
centered at `(50,100) µm`, same `1e5 K/m` gradient (bottom/top `2010/1990 K`),
`rhos_tilde=5e-6`, 24×2. A `dt=1e-8` vs `5e-9` pilot at `1e-7 s` differed by
0.14% in displacement, so the demonstration uses `dt=1e-8`, 10,000 steps to
`1e-4 s` (the half-domain 200 µm run at `dt=5e-9` remains the refined temporal
reference). The contour report uses `--no-reflect` for the full pore.

## Long exploratory window

### Superseding request: y dimension 2–3× longer (2026-11-17)

The user requested **400–600 µm in y**, relative to the current 200 µm.
The width remains the doubled-x full-pore value, 100 µm. Retain 0.25 µm
cell spacing: grids 400×1600 (2× y) or 400×2400 (3× y); radius 25 µm,
initial centre `(50,Ly/2)` µm. Do not enlarge the pore or change density/
mobility to obtain additional deformation.

Keep the `1e5 K/m` gradient: bottom/top 2020/1980 K at 400 µm, or 2030/1970 K
at 600 µm. These different reservoir values are an explicit consequence of
preserving the gradient. Continue with `--prepare-heat 1`; no reference
initialization or axisymmetric equivalence is implied by a Cartesian box.
The 100×200 µm full-x run is superseded; existing output is retained.

Pilot the larger geometry with the existing heat rtol/atol `1e-12`,
Newton rtol/atol `1e-9/1e-16`, and FGMRES rtol `1e-8`. Any failed pilot is
retained and not called a working geometry. Do not label the earlier heat
stagnation a proven roundoff floor without an independent diagnostic; the
printed six-decimal residuals alone do not prove its cause. If neither
geometry works without numerical changes, report the blocker rather than
silently relaxing the acceptance tolerances.

Use the pilot to estimate compute and output costs before launching a long
job on 24 MPI ranks × 2 threads. Do not run competing MPI benchmarks. Save
commands, resolved controls, log, checkpoints and full-pore (`--no-reflect`)
VTK contour reports separately from all prior runs.

**Preflight passed:** 100×600 µm, 400×2400. Heat tolerances remain `1e-12`;
no solver change was required. At `1e-7 s`, dt `1e-8` versus `5e-9` gives
max phase difference `4.640e-5` and a 0.137% contour displacement difference.
The 32×1 pilot took 1.7816 s/step versus 2.09187 s/step at 24×2; full-field
phase difference was `9.015e-14`. Select 32×1 (all physical cores) for the
10,000-step, `1e-4 s` exploratory run: approximately 5 hours plus I/O.
Evidence and current job state:
`evidence/pore_sloth_alignment/joint_demo_tally_2026-11-17/`.

### Diameter correction (2026-11-17, user-confirmed)

The user intended **25 µm diameter**. Earlier runs and the reference source
default use 25 µm **radius** (50 µm diameter). They remain labelled with
their actual sizes. Stop the running 50 µm-diameter, 600 µm-height case and
retain its incomplete output.

The corrected case uses **radius 12.5 µm**, domain 100×600 µm, grid
400×2400 (spacing 0.25 µm, epsilon/h=4), centre `(50,300) µm`,
bottom/top 2030/1970 K, and unchanged script-density physics. No phase
profile scaling, coefficient retuning or restart interpolation is implied.
Run a new analytic initial state with explicit `--prepare-heat 1`.

Check dt `1e-8` versus `5e-9` at a common short final time before selecting
the long step; keep the existing solver tolerances. Target `1e-4 s`, with
32×1 selected from the measured tall-domain placement comparison. Budget
and status must reflect the smaller-pore pilot, not just the previous one.
Evidence: `evidence/pore_sloth_alignment/joint_demo_d25_y600_2026-11-17/`.

After verification and short-window gates, aim first at1e-5 s, then1e-4 s
only if the pore persists, solvers converge and measured cost is affordable.
At dt2.5e-9 these are4000 and40000 steps, respectively; dt1e-9 would be10000
and100000 steps. Choose the actual timestep from the measured short tests,
not just stability. Save snapshots/checkpoints and the exact resolved
manifest, log, diagnostics and common-time comparisons. Do not promise that
deformation will be visible; measure it rather than changing the model to
force an image. Never overwrite evidence or run concurrent MPI benchmarks.
