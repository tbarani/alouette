# 17: pore-shape diagnostics (Python only)

A gas pore in UO2 under a temperature gradient migrates up the gradient, and a
migrating pore is not expected to stay a circle: evaporation on the hot face
and condensation on the cold face reshape it. Example 16 follows the pore's
CENTROID. This example supplies the other half of the measurement: it starts
the same SI physics from a prescribed ellipse, writes the frames, and reduces
every snapshot to one row of shape descriptors (area, centroid, covariance
axes, diffuse-interface perimeter, collar validity) in a CSV file.

**Read this first.** The default 20-step run is a MACHINERY demonstration,
not a migration-rate validation. This example now defaults to the C++ core's
**potential-primary** formulation (`--formulation potential`): field 2 is
`psi`, and `rho` is reconstructed for output. `--formulation density` retains
the original density-primary path for comparison. The latter's old SI
stability-window limitations do not describe the new path. For the 3 µm
circle studied in [the onset investigation](../../docs/PORE_ONSET_2026-11-12.md),
the potential-primary formulation completed 200 ns on both 192 × 288 and
384 × 576 meshes, with consistent hot-side displacement. This does not
establish stability for arbitrary configurations or a production migration
rate. The default 20 steps still reach only `2e-11 s`, and the morphology
numbers carry pixel-scale resolution.

This is a **Python-only** example: there is no C++ program, because the
subject is numpy reductions over gathered frames, a CSV, and a boolean
diagnostic. The precedent is `11_python_bindings`; `examples.python_smoke`
executes it like every other mirror and `pore_migration.morphology_example`
checks the file outputs.

## Relationship to example 16

Same model, same hand-written `PoreMigration` class, same SLOTH/PoroMigration
`test1` coefficient set, same frozen periodic profile, same derived arrays.
The differences are the ones that make shape measurement possible:

| quantity | example 16 | example 17 |
|---|---|---|
| box | `Lx = Ly = 1e-4 m` | `Lx = 2e-4 m`, `Ly = 1e-4 m` (rectangular) |
| grid | 320 x 640 | 640 x 640 (the SAME spacings: `dx = 3.125e-7`, `dy = 1.5625e-7 m`) |
| pore | circle `R = 2.5e-5 m` | ellipse, default circle `a_x = a_y = 2e-5 m` (eight radii of x collar) |
| steps / cadence | 40 / 20 | 20 / 5 |
| evolved field 2 | rho | psi by default; rho via `--formulation density` |
| output | frames only | frames plus `morphology.csv` |
| driver | C++ and Python | Python only |

The collar is the reason for the rectangular box and the smaller default
circle: the pore must keep `max(a_x, a_y)` of clear space to every periodic
seam, and a square box with a circle of `R = Ly/4` leaves only `R` on y.

## The workflow (the seven steps, in Python)

The example follows `examples/README.md`'s skeleton: 1 model
(`PoreMigration.sloth_parameters()`, with `temp_ref` and `grad_temp` overridden
by the command line), 2 `Grid`, 3 `Solver(dt)`, 4 the GLOBAL `(1, Ny, Nx)`
initial state, 5 `OutputSeries` with the three fields and five derived arrays,
6 the time loop with a snapshot every cadence step, 7 the final report. The
SPMD rules are the binding's: every rank calls `step()`, `gather(0)` and
`write()`, only rank 0 computes the diagnostics and writes the CSV, and the
strict `finalize()` runs after every live object is dropped.

The IC is a function of the GLOBAL node coordinates `i dx`, `j dy`, the same
convention as example 16. The state is `phi` from the distance below, `T` from
the frozen profile, and `rho = rho_eq(phi, T)` from the model's own callable,
with `T` broadcast to the full plane before the call (the binding pairs
identical shapes, not numpy broadcasts). That last choice puts
`psi = psi_eq(T0)` everywhere: the run starts on the constrained equilibrium
of the frozen profile. In potential-primary mode `psi_eq(T0)` is assigned
directly to field 2 instead of assigning rho. Both modes write the same
physical array names (`phi`, `T`, `rho`, `psi`, `mu`, `rho_eq`, `chi`, `M_psi`),
but exchange which of rho/psi is evolved and which is derived. `--eps` is
also passed to the C++ model's thickness, not just the initial tanh profile.

## Shape semantics and the signed distance

`--shape circle|oblate|prolate` selects a preset of equal nominal area
`pi * 4e-10 m^2`:

| shape | `a_x` [m] | `a_y` [m] | meaning |
|---|---|---|---|
| `circle` | `2.0e-5` | `2.0e-5` | equal axes |
| `oblate` | `2.5e-5` | `1.6e-5` | wider along x |
| `prolate` | `1.6e-5` | `2.5e-5` | taller along y |

`--semi-axis-x` and `--semi-axis-y` override either axis independently. The
combination is validated, never silently repaired: `circle` requires equal
axes, `oblate` requires `a_x > a_y`, `prolate` requires `a_y > a_x`, and an
explicit axis that contradicts the named shape is refused with a message
saying so. The other checks are finite positive `lx`, `ly`, `eps`, `dt` and
axes, positive integer counts, at least three cells per `eps` on BOTH axes
(the achieved `eps/dx = 3.20` and `eps/dy = 6.40` are printed), a strictly
positive `T0(y)`, and the collar rule below.

The initial condition is a signed EUCLIDEAN distance to the ellipse
`((x-c_x)/a_x)^2 + ((y-c_y)/a_y)^2 = 1`, computed from the closest point on the
ellipse. A circle reduces exactly to `hypot(x-c_x, y-c_y) - a`; the centre and
the principal-axis points have closed-form distances; every other point uses a
vectorised safeguarded Newton refinement of the closest-point parameter
(64 angular samples locate the basin, 24 clamped Newton iterations drive the
parameter to machine precision, and the result is never worse than the sampled
minimum). Negative is inside. Then

```
phi = 0.5 * (1 + tanh(2 d / eps))
```

so the `phi = 0.5` level set is the exact ellipse and the `tanh` gives the
same diffuse profile the model's `(lambda, omega)` pair makes stationary in
the planar limit. It is an INITIALIZATION, not a stationary curved-interface
solution: this frozen configuration has no Gibbs-Thomson term, so the shape
relaxes from the IC.

**The collar.** `R_c = max(a_x, a_y)` and the initial ellipse must satisfy
`c_x - a_x >= R_c`, `L_x - c_x - a_x >= R_c`, and the same two inequalities in
y. The rule keeps the pore's periodic images out of its own moment sums. It is
checked at initialization with the nominal axes and NO slack. At every
snapshot it is re-checked on the **occupied mask's bounds**: the min/max `x`
and `y` node coordinates of the cells with `phi < 0.5`, with half a coarse
cell of slack (the threshold mask's own resolution). The covariance
semi-axes are NOT used for this. They are RMS extents, not bounds: a deformed
mask, or one touching the seam, can have a cell well outside
`centroid +/- semi-axis`, and ora-8 reproduced `collar_ok=True` with a gas
node on the seam from exactly that substitution. The `collar_ok` column
records the verdict; the first `0` stops the run with a clear message after
the row is written, because the ordinary moments are not meaningful once the
pore approaches its periodic image.

Every rank-0 failure travels through one `OutputSeries` provider (`M_psi`),
whose refusal `write()` coordinates across every rank: a collar break, a
diagnostic exception (an empty or degenerate mask, a non-finite plane) and a
CSV open/write/flush failure all terminate every rank with the same message.
A rank-0 exception raised directly would unwind rank 0 while its peers
entered the next collective; `pore_migration.morphology_failure_2` is the
np = 2 regression that pins the coordination.

## The frozen loading

The temperature is the same exactly periodic sine as example 16,

```
T0(y) = T_ref - (dT/2) sin(2 pi (y - Ly/2)/Ly),   dT = grad_temp Ly / pi,
```

chosen so the gradient at the box centre is `-grad_temp`. A linear ramp has a
seam with `1/k` Fourier coefficients and its spectral derivative rings; the
sine is smooth and periodic. `--temp-ref` and `--grad-temp` override the two
values (defaults 2000 K and `1e5 K/m`), and the profile is checked positive
everywhere before the run. `T` is frozen: `evolve_temperature` stays at its
default `False`, matching example 16.

**No affine held-gradient mode here.** The M-d affine mode (a held
`grad T`, with the temperature-dependent thermodynamics evaluated at
`Theta = T_periodic - grad_temp (y - Ly/2)`) is entered through
`PoreMigration::set_geometry`. The Python binding does not expose
`set_geometry`, so a `PoreMigration` built from Python cannot supply the
per-rank geometry layout: this example offers no affine mode and stays in the
frozen periodic-sine configuration. The binding carries the model parameters
only; the affine workflow exists on the C++/CLI side (the
`pore_migration.affine_*` gates).

## Frames and the CSV

Each frame carries `phi`, `T`, `rho` and the model-derived `psi`, `mu`,
`rho_eq`, `chi`, `M_psi`, the same eight arrays as example 16. Frame 0, every
`--cadence` steps, and the final state are written (the final state is not
written twice when it coincides with a cadence). The frames are the usual
`.vti` (np = 1) or `.pvti` mosaic plus one `.pvd` collector; `scripts/verify_vti.sh`
loads them with the real VTK reader.

`morphology.csv` sits next to the frames, written by rank 0, one row per
snapshot, with exactly these columns:

```
frame,step,time_s,area_m2,centroid_x_m,centroid_y_m,perimeter_tv_m,
semi_axis_major_m,semi_axis_minor_m,major_angle_rad,semi_axis_x_m,
semi_axis_y_m,axis_ratio_y_over_x,phi_min,phi_max,collar_ok
```

Definitions, on the gathered `(Ny, Nx)` plane with `w = 1[phi < 0.5]` and
`dA = dx dy` (the `phi = 0.5` interface nodes are excluded from the mask):

* `area_m2 = dA * sum(w)`;
* `centroid_* = sum(w x) / sum(w)`, `sum(w y) / sum(w)` on the SAME node
  coordinates as the IC, `i dx` and `j dy`. There is no seam-node
  reweighting: the mask is compact and the collar keeps it that way;
* `C = sum(w (r-r_c)(r-r_c)^T) / sum(w)`, and `2 sqrt(eigenvalue)` recovers the
  semi-axes (a uniform ellipse has `C = diag(a^2/4, b^2/4)`);
* `semi_axis_major/minor` are `2 sqrt(eigenvalue)` of that covariance, in
  decreasing order (the measured ellipse's semi-axes);
  `semi_axis_x/y` are `2 sqrt(C_xx)` and `2 sqrt(C_yy)` (the axis-aligned RMS
  extents, equal to the semi-axes for an axis-aligned shape);
* `major_angle_rad` is the major eigenvector direction modulo `pi`, written
  `nan` when the two semi-axes agree within 2%: at these grids a thresholded
  circle measures a ~0.7% axis difference from the anisotropic `dx != dy`
  mesh, and an angle there would be the grid's anisotropy, not a shape;
* `perimeter_tv_m = dA * sum(hypot(Dx phi, Dy phi))` with periodic CENTRED
  differences at the physical spacings. For a `tanh` interface this total
  variation equals the contour length times the unit jump, so it is a
  diffuse-interface perimeter ESTIMATE, not an exact contour length (a binary
  staircase mask reads ~5% high at these widths; the `tanh` profile reads
  within 0.1%);
* `phi_min`/`phi_max` are the plane's actual extremes (the diffuse profile
  need not reach 0 in a small pore);
* `collar_ok` is `1` when the gaps from the mask's bounding box (the min/max
  `x`/`y` of the `phi < 0.5` cells) to the four periodic seams are at least
  `R_c` minus the half-cell slack, `0` otherwise.

A non-finite plane, an empty mask, a degenerate mask (zero extent, i.e. a zero
minor covariance eigenvalue) and any non-finite or non-positive descriptor
(area, perimeter, semi-axes) raise an exception that names the problem; the
run then stops through the collective refusal above. The CSV never carries a
row of zeros, nans or infs to hide a failed diagnostic. The threshold-based
descriptors have pixel-scale resolution, so their last digits are grid noise.

## Running it

From the repository root (so `out_*` lands there), with the spack-env Python
and the built module:

```bash
export PYTHONPATH=$PWD/build/python
python examples/17_pore_morphology/pore_morphology.py 5          # circle
python examples/17_pore_morphology/pore_morphology.py --shape oblate
python examples/17_pore_morphology/pore_morphology.py --shape prolate
python examples/17_pore_morphology/pore_morphology.py --shape prolate \
    --semi-axis-x 1.4e-5 --semi-axis-y 2.9e-5 --steps 10 --cadence 2
./scripts/verify_vti.sh out_pore_morphology_py
paraview out_pore_morphology_py/pore_morphology.pvd
head out_pore_morphology_py/morphology.csv
```

The first positional argument is the step count and wins over `--steps` (the
smoke passes `5`); the default is 20 steps and a frame every 5. `--out`
changes the directory (default `out_pore_morphology_py`, relative to the
current directory). Under `mpirun`, set `OMP_NUM_THREADS=1` and keep the
collectives on every rank: the driver already does. The 2D rank ceiling at
640 x 640 with the default r2c backend is `min(Ny, Nx/2 + 1) = 321` ranks.

The tiny configuration the checked entry uses (96 x 96 at the same physical
spacings, presets scaled by 1/8) runs in a few seconds:

```bash
python examples/17_pore_morphology/pore_morphology.py \
    --shape circle --semi-axis-x 3e-6 --semi-axis-y 3e-6 \
    --lx 3e-5 --ly 1.5e-5 --nx 96 --ny 96 --eps 1e-6 \
    --dt 1e-12 --substeps 4 --steps 2 --cadence 1
```

## What the diagnostics can and cannot show

* **The window is an early transient.** At `dt = 1e-12 s` and `t = 2e-11 s`
  the run is more than six orders below `R/v*`. Any area or perimeter drift in
  the CSV is the initial condition's sub-cell relaxation and grid noise.
* **Perimeter-only changes do not establish deformation.** The perimeter is a
  total-variation estimate with pixel-scale noise, and a shape change has to
  show in the covariance axes (with the collar satisfied) before it means
  anything. The checked tests deliberately assert no migration direction, no
  rate and no circle-to-oblate evolution.
* **The IC is not a stationary solution.** Nothing here solves for the
  equilibrium shape of a finite pore in a gradient (Gibbs-Thomson and the
  thermal field would both enter). The ellipse is a well-defined starting
  point, not a predicted state.
* **Periodic images are real.** The collar rule is what keeps them out of the
  moments; a run that breaks it stops instead of reporting a contaminated
  centroid or covariance.
* **The temperature is frozen.** This is example 16's `evolve_temperature =
  False` configuration, so the transient conduction equation and the latent
  heat of M-d play no role.
* **No production SI rate.** The scheme's explicit window, not a physical
  bound, is what sets the step. The reference solves this case implicitly at
  `1e-9 s`; reaching a migration window needs that, not a shorter `dt` here.

## The checks

### Investigating a long-run refusal

`scripts/diagnose_pore_onset.py` reproduces the 3 µm circle on a
15 × 30 µm box with 192 × 288 cells, `eps = 1 µm` and frozen sinusoidal
temperature. It records the actual C++ model's recovered potential as well as
the phase extrema, without writing thousands of ParaView frames:

```bash
# From the repository root, with the built binding on PYTHONPATH.
mpirun -x OMP_NUM_THREADS=1 -np 12 python3 scripts/diagnose_pore_onset.py \
    --out /tmp/opencode/pore_probe_baseline
# Independent controls, run sequentially and into NEW directories:
# --dt 5e-13             same final time, half the step
# --refine 2             same geometry and interface width, twice the resolution
# --frozen-phi           disable phase evolution, retain potential transport
# --uniform-temperature remove thermal loading, retain the curved interface
```

Each run writes `config.json`, `metrics.csv`, `latest_finite.npz` and
`status.json`. Existing output directories are refused, not overwritten.
The default cap is `1e-8 s`, with samples every `1e-10 s`; `--until` and
`--sample-time` change those. A refusal exits nonzero. The last finite
*sample* is not necessarily the last finite *step*. The soft centroid uses
`1-phi` and can be contaminated by bulk oscillations; neither centroid is a
validated migration measurement. Frozen-phase and uniform-temperature runs
are diagnostic controls, not replacements for the original physics.

Phase extrema alone can miss the onset: a nearly bounded `phi` can already
have a large `psi - psi_eq(T)` on the low-susceptibility solid side. A
finiteness check is not a stability or convergence proof, and neither a
smaller timestep nor an implicit method should be called a fix without the
common-final-time comparison.

### Existing automated checks

The potential-primary experiment, its promotion to the C++ core, and its
measured 200 ns results on both meshes are documented in
[`docs/PORE_ONSET_2026-11-12.md`](../../docs/PORE_ONSET_2026-11-12.md).
The original frozen prototype is retained only as a test reference. The
example uses `PoreMigrationParams.evolve_potential=True` in the core by
default. The potential-primary core uses a distinct checkpoint model name;
rho-primary checkpoints are not compatible and are refused transactionally.
The historical experimental runner checkpoints use yet another model name.

`tests/python/test_pore_morphology_example.py` carries two jobs in one file,
on purpose: the example directory may hold no auxiliary module
(`examples.python_smoke` executes every `examples/*/*.py` as a script).

* **The analytic unit tests** (`python -m unittest discover -s tests/python`)
  import the example by path and test `ellipse_signed_distance` and
  `pore_morphology` on synthetic circle/ellipse fields. The references are
  analytic or independently computed (the exact radial distance, the
  closed-form on-axis distances, a dense parametric sampling of the ellipse, a
  distinct method from the example's own, and the continuous covariance
  `C = diag(a^2/4, b^2/4)`), never an observed evolution; nothing here asserts
  a migration direction, a rate or a circle-to-oblate shape change. The
  distance is pure numpy, which is what lets these tests run without a solver.
  The `alouette` import is stubbed ONLY when the module is genuinely absent: a
  binding that is installed but broken fails loudly instead of being stubbed
  over, and `sys.modules` is restored after the import.
* **The ctest drivers** (the `__main__` branch, so unittest discovery stays
  fast). `pore_migration.morphology_example` runs the example three times in
  isolated scratch directories (circle, oblate, prolate) on the tiny config,
  then checks the exit code, the frames and the CSV rows, the pinned schema,
  the monotone times, the eight arrays through the real VTK reader, the
  descriptors and the moment ordering. `pore_migration.morphology_failure_2`
  runs two rank-0 failure scenarios under `mpirun -np 2` (a one-node mask, and
  a `morphology.csv` occupied by a directory) and asserts that BOTH ranks
  print the same coordinated refusal and exit nonzero inside a bounded time: a
  rank-0 unwind that stranded its peers would show up as the timeout.

## Related files

* `examples/16_pore_migration`: the same physics, the centroid measurement,
  and the time-step window scan this example reuses.
* `docs/DESIGN_PORE_MIGRATION.md`: the model contract, the faithful transform
  and the gate table.
* `tests/python/test_pore_morphology_example.py`: the analytic tests of the
  distance and morphology functions, plus the `pore_migration.morphology_example`
  end-to-end check.
