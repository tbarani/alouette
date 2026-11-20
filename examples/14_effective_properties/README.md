# 14: Effective properties from a phase-field run (M6 pipeline)

**Teaches:** M6 is not a new solver, it is a **pipeline**. A `spinodal_ch`
Cahn–Hilliard run (the M1 machinery, unchanged) evolves a microstructure, and at
every snapshot the field is turned into a material-property field that the
**unchanged** M4 `ThermalCell` homogenizes. The output is a $\lambda^\*(t)$
table: two unit loads per snapshot, one row per snapshot. Two workflows run the
same pipeline: in-process (the default) and the **two-run checkpoint form**
(`--checkpoint-every`, then `--from-checkpoint`), which give the same
snapshot result at matching numerical settings.
The coupling is deliberately **one-directional**: the property never feeds back
into the evolution.

## Try the CUDA pipeline

```bash
source envAlouette.sh build-gpu
./build-gpu/examples/effective_properties --execution cuda --steps 4 \
  --snapshot-every 2 --checkpoint-every 4 --out out_properties_cuda
./scripts/verify_vti.sh out_properties_cuda
./build-gpu/examples/effective_properties --execution cuda \
  --from-checkpoint out_properties_cuda/effective_properties_000004.h5
```

Host stays the default. CUDA covers CH evolution, geometry, mapping and
both thermal loads. The example uploads its deterministic initial
conditions and stages VTK/HDF5 data as needed, but does not stage between
mapping and the cell. `--cuda-allow-shared` is for MPI correctness checks
with ranks sharing one GPU; it is not a scaling recommendation. See the
[G11 qualification](../../docs/evidence/gpu_2026-11-18/G11_PROGRESS.md).

## The physics

### The evolution is unchanged

The free energy is the symmetric double well of example 01,

$$f(\phi) = \tfrac14(\phi^2-1)^2 ,$$

and $\phi$ evolves by conserved (Cahn–Hilliard) dynamics,

$$\frac{\partial \phi}{\partial t}
  = M \nabla^2 \frac{\delta F}{\delta \phi},
  \qquad F[\phi] = \int\left[f(\phi) + \frac{\kappa}{2}|\nabla\phi|^2\right]dV ,$$

with `free_energies/spinodal_ch.json`'s $\kappa = 0.125$, $M = 1$, $S = 2$ and
the wells at $\phi = \pm 1$. The example adds **no term** to this equation: the
solver, the integrator, the FFT layer and the model are exactly example 01's.

### The composite precompute (design note D2)

At a snapshot, `PhaseFieldMap` builds the interface geometry from the field and
a **coexistence pair** $(c_1, c_2)$, never from a presumed `[0, 1]` scale:

```
band   = { x : c1 < phi(x) < c2 }        (strict; the pure voxels are the rest)
f2(x)  = (phi(x) - c1) / (c2 - c1)       (the lever rule; 0 or 1 outside the band)
n(x)   = grad(phi) / |grad(phi)|         (the SPECTRAL gradient: exact, periodic,
                                          no halo; the z component is exactly 0 in 2D)
```

For `spinodal_ch` the wells *are* the binodal compositions, so
$(c_1, c_2) = (-1, +1)$, stated as the assumption, and the reason a `[0, 1]`
reading would be the M3-kernel failure class: smooth, self-consistent,
plausible-looking, and wrong. At $t = 0$ the state sits at $\phi \approx 0$,
inside the band, so **every** voxel is an interface voxel: the band fraction is
1 and the lever fraction is $\approx 0.5$.

A band voxel whose $|\nabla\phi|$ is below the pinned floor is a **loud, counted
fallback** to the nearer well's phase (the count is a table column). On resolved
snapshots it is expected to be 0; the teeth fixture lives in
`m6.normal_spectral`, so the path stays measurable.

### The four scalar rules (design note D3)

Inside the band the four maps differ; outside it every map returns the phase's
exact property. With $f = f_2(x)$:

| `--map` | rule |
|---|---|
| `threshold` | $\lambda = \lambda_2$ if $f > \tfrac12$ else $\lambda_1$ (the baseline; at the $(0,1)$ reading this is $\phi > 0.5$) |
| `h` | $\lambda = h(f)\lambda_2 + (1-h(f))\lambda_1$, $h = f^3(6f^2-15f+10)$ (the Moelans quintic, the house `ThermalPhaseField`'s own interpolation) |
| `reuss` | $\lambda = \left(f/\lambda_2 + (1-f)/\lambda_1\right)^{-1}$ (the series mixture) |
| `voigt` | $\lambda = f\lambda_2 + (1-f)\lambda_1$ (the parallel mixture) |

The **default is `reuss`**, and that is a *choice*, not a ranking: the
literature's scalar-laminate rationale is a thermal flux crossing the layers,
where the series response is the normal-resistance limit (design note P5, the
high-contrast coating: "from 100 % to 1 %"). The measured ranking lives in the
`m6.scalar_maps` check on its controlled fixture, see *Choosing the map*.

### The cell solve is unchanged

With the mapped conductivity field $\lambda(x)$, the M4 steady problem is

$$\nabla\cdot\big(\lambda(x)(\nabla\theta + E)\big) = 0,
  \qquad \langle\theta\rangle = 0,$$

$$\lambda^\*_{ij} = \big\langle \lambda\,(\nabla\theta_j + e_j)_i \big\rangle ,$$

solved by the direct Lippmann–Schwinger fixed point with the **WillotFD** Green
operator, **harmonic** faces, the midpoint reference $\lambda^0$ and Anderson
AA(5), the `ThermalCell` defaults, untouched. Two unit loads ($e_x$, $e_y$)
give the diagonal entries printed here; the full matrix is available per
snapshot (`effective(i, j)`), and the off-diagonal antisymmetry is the
self-adjointness monitor. "The composite voxel is only a material property
modification", which is why the cell class needed no change for M6.

### One direction only

The CH evolution never sees $\lambda(x)$. The pipeline is
`phi(t) -> geometry -> lambda(x) -> cell -> lambda*(t)`, and the frames are
post-processing. That is the M6 contract, and it is what makes the two
workflows interchangeable: the same snapshot always produces the same row.

## The fixture

| quantity | value |
|---|---|
| grid | 128 × 128 cells, $L_x = L_y = 64$, so $h = 0.5$ (`SpectralGrid2D(128, 128, 64, 64)`) |
| model | `spinodal_ch`: $f = (\phi^2-1)^2/4$, $\kappa = 0.125$, $M = 1$, $S = 2$, wells $\pm1$ |
| initial state | $\phi = 0$ + deterministic 0.05 noise, a function of the GLOBAL index |
| coexistence pair | $(-1, +1)$, the wells; never a $[0, 1]$ reading |
| property pair | $(\lambda_1, \lambda_2) = (1, 10)$, contrast 10 (overridable: `--lambdas`) |
| map | `reuss` by default (overridable: `--map`) |
| time | $\Delta t = 0.05$, 1000 steps ($t = 50$), a snapshot every 100 |
| cell | `eta_tol = 1e-8`, `max_iter = 20000`, Anderson on; the iterate starts from a deterministic zero-mean perturbation (amplitude 0.3) so a clean start cannot pass for a converged solve |
| checkpoint | `effective_properties_<step:06d>.h5`, in `--out` when given, else the current directory |

At $\kappa = 0.125$ the fastest spinodal mode is $k^\* = \sqrt{1/(2\kappa)} = 2$
(wavelength $\pi$), so the box holds about 20 wavelengths, the M1 resolution.
The run is **not asymptotic**: the series is still moving at $t = 50$, and no
plateau is claimed.

## The skeleton in `effective_properties.cxx`

The seven steps of `examples/README.md`, with the M6 additions in steps 3, 6 and
7:

1. **model**: `generated::FreeEnergy_spinodal_ch`, the codegen'd class from
   `free_energies/spinodal_ch.json`.
2. **grid**: `SpectralGrid2D(128, 128, 64, 64)`: the GLOBAL box. Every later
   query goes through the solver, never through this object.
3. **solver**: `StabilizedSemiImplicit` for the evolution; for the
   homogenization, a **fresh `ThermalCell` per snapshot** built from the mapped
   field. `ThermalCell` takes its conductivity at construction and has no
   update path, so the rebuild is the recorded v1 form (design note R14c):
   correct, wasteful, and the reason a `set_lambda`-style API is a recorded
   optimization rather than something smuggled in here.
4. **initial state**: the M1 noise recipe, on this rank's slab, from the
   GLOBAL index (`examples/support.h`).
5. **output**: `OutputSeries` frames of `phi`, `lambda` and `f2`; this is the
   **ParaView view**, not the pipeline's data interface (the checkpoint is).
6. **time loop**: `step()`; every snapshot: precompute → map → two unit loads
   → one table row; optionally a checkpoint.
7. **final report**: the $\lambda^\*(t)$ table, the lever invariant, the band
   decay, the fallbacks, the self-adjointness line, $F$ and the mean-$\phi$
   drift.

**The slab-alignment check (D6/R14b).** The cell and the precompute build their
own FFT backends internally, so the driver cannot ask them for this rank's slab
before construction. The factory is deterministic for fixed
`(extents, communicator)`, so a **probe** built the same way predicts the
decomposition. The example compares the probe's box **offsets** against the
solver's `local_x0()/local_y0()/local_z0()` and its **extents** against the
solver field's. Offsets, not just extents: the cell's constructor already checks
extents, and a drift confined to the offsets would leave every shape valid and
silently misindex every value. A mismatch throws with both triples in the
message. Hoisting the probe into a shared helper is the design note's recorded
follow-up.

## Run it

```bash
# one-time per shell (AGENTS.md, "Build / test"):
source /tmp/alouette_env.sh
export CMAKE_PREFIX_PATH=$PWD/.spack-env/view:$CMAKE_PREFIX_PATH

cmake --build build --target effective_properties
OMP_NUM_THREADS=1 ./build/examples/effective_properties
```

Measured (np = 1, `OMP_NUM_THREADS=1`, about 7 s at 128², the whole 1000-step
run, including eleven snapshot homogenizations, 22 cell solves):

```
effective_properties: M6 post-hoc pipeline -- a CH spinodal drives a thermal cell, np = 1
   model: spinodal_ch (generated from free_energies/spinodal_ch.json; wells at +-1)
   grid: 128 x 128 cells, Lx = Ly = 64 (h = 0.5)
   coexistence pair (c1, c2) = (-1, 1): the band is {c1 < phi < c2}; f2 = (phi - c1)/(c2 - c1), reported at the conserved mean composition
   property pair (lambda1, lambda2) = (1, 10) (contrast 10)
   scalar map: reuss (the series-biased mixture; the choice is the user's -- m6.scalar_maps measures the ranking)
   this rank's slab: 128 x 128 x 1 cells, local origin (x0 = 0, y0 = 0, z0 = 0)
   slab alignment: probe backend == solver offsets and extents (CHECKED, design note D6/R14b)
   solver: stabilized semi-implicit, dt = 0.05; 1000 steps, snapshot every 100

-- lambda*(t) under the reuss map (two unit loads per snapshot; iters = e_x/e_y)
     step          t      f2_lever     f_band     band   fallbk       iters    lambda*_xx    lambda*_yy
        0     0.0000   0.500012468  1.000e+00    16384        0         6/6     1.8185333     1.8185486
   t=0 anchor: uniform map at the measured f2 = 0.500012468 gives 1.8182189; max rel dev = 1.81e-04 (O(noise^2))
      100     5.0000   0.500012468  9.999e-01    16382        0       39/38      2.101659     2.1050511
      200    10.0000   0.500012468  9.985e-01    16360        0       41/41     2.2510802     2.2486402
      300    15.0000   0.500012468  9.943e-01    16291        0       41/41     2.3490523     2.3426748
      400    20.0000   0.500012468  9.832e-01    16108        0       42/42     2.4132722     2.3989109
      500    25.0000   0.500012468  9.733e-01    15947        0       41/40     2.4537702     2.4333696
      600    30.0000   0.500012468  9.637e-01    15789        0       40/40     2.4925916     2.4584071
      700    35.0000   0.500012468  9.575e-01    15687        0       40/40     2.5306401     2.4758751
      800    40.0000   0.500012468  9.506e-01    15574        0       40/40     2.5718018     2.4902452
      900    45.0000   0.500012468  9.443e-01    15471        0       40/40     2.6197079     2.4998724
     1000    50.0000   0.500012468  9.317e-01    15265        0       40/39       2.66177     2.5090108

-- invariants and the series' endpoints
   lever fraction: max |f2(t) - f2(0)| = 0.000e+00 (CH conserves <phi>; roundoff only)
   band fraction: 1.000e+00 -> 9.317e-01 (statistically non-increasing under coarsening; blips exist)
   sub-floor fallbacks over the run: 0 (expected ~0 on resolved snapshots; the teeth fixture in m6.normal_spectral keeps the path measurable)
   lambda* series: first (xx, yy) = (1.8185333, 1.8185486), last = (2.66177, 2.5090108)
   direction is MAP-DEPENDENT (design note R13): no monotonicity is asserted; the defensible one-sided quantity is the band fraction
   self-adjointness: max |lambda*_xy - lambda*_yx| = 1.259e-10
   F(0) = 1027.889524  F(1000) = 393.5836107  (decreased);  mean phi drift = 7.413e-17

   no --out directory given: no frames written (the .vti frames are the visualization output, not the pipeline's data interface)
   no checkpoints written (--checkpoint-every N writes the two-run workflow's first half; the checkpoint is the data interface)
```

With `--out out_effective` the run also writes one frame per snapshot (11 frames
of `phi`, `lambda`, `f2`) plus the `.pvd` collector, and the example prints the
independent-check command:

```bash
./build/examples/effective_properties --out out_effective
./scripts/verify_vti.sh out_effective     # the REAL VTK reader, not a text scan
paraview out_effective/effective_properties.pvd
```

The characteristics summary at the top is the whole configuration in one block:
the model and its wells, the grid and $h$, the coexistence pair and the lever
rule's reading, the property pair and its contrast, the map, this rank's slab,
the alignment verdict, and the schedule (or, in the checkpoint form, the loaded
file and its restored clock).

## What the numbers say, and what they do not

* **The $t = 0$ anchor.** At $t = 0$ nearly every voxel is in the band, so the
  state is a near-uniform mixture at the measured lever fraction; the cell's
  $\lambda^\*$ must then be the map's value at that fraction, plus
  $O(\text{noise}^2)$. The printed anchor (`1.8182189`) and the measured
  `1.8185333 / 1.8185486` differ by `1.81e-04`, second order in the 0.05 noise.
  The anchor restates the map formula inside the example on purpose; it is a
  *print*, not a second kernel. The kernel is
  `PhaseFieldMap::scalar_property`, and its check is `m6.scalar_maps`.
* **The lever fraction is the conserved invariant, at the composition.** The
  definition to check is
  $f_2 = (\langle\phi\rangle - c_1)/(c_2 - c_1)$: CH conserves
  $\langle\phi\rangle$ (drift `7.4e-17`), so this fraction does not move. It is
  **not** the average of the per-voxel `f2` field: outside the band that field
  is clamped to exactly 0 or 1, so its mean is the phase-2 **volume** fraction,
  which moves as the band shrinks. The two agree at $t = 0$ (all band) and
  differ by ~$10^{-4}$ late in the run. Averaging the clamped field would print
  a real volume-fraction change as if it were the invariant's roundoff, the
  AGENTS.md "same bookkeeping on both sides" trap. The table reports the
  composition lever.
* **The band fraction decreases**: `1.000 -> 0.9317` over the run, coarsening
  reduces the interface volume. The motion is statistical, not monotone per
  snapshot (blips exist), which is why the check tests a one-sided trend, not a
  strict inequality.
* **The $\lambda^\*$ direction is map-dependent** (design note R13): under
  Reuss this run's series increases from `1.8185` to `2.6618 / 2.5090`; Reuss
  starts far below the two-phase HS bracket at $f = 0.5$
  ($[2.385, 4.194]$ in 2D), and the interface density falls as the structure
  coarsens. Under Voigt or `h` it starts near `5.5` and moves the other
  way. **No monotonicity is asserted for any map**; the defensible one-sided
  quantities are the band fraction and the energy, and the series' check in the
  check is the per-map envelope, not a slope.
* **Self-adjointness**: `max |lambda*_xy - lambda*_yx| = 1.259e-10`, the
  discrete problem is symmetric, and the residue is the solve tolerance.
* **The CH invariants are intact**: $F$ decreased (`1027.889524 -> 393.583611`),
  the mean $\phi$ drifted `7.4e-17`, the lever fraction did not move.
* **Iteration counts are recorded, not claimed.** They sit at ~40 per load and
  vary by a count or two between snapshots (Anderson's weights are global
  reductions; the cell is rebuilt each time). Composite voxels are not a
  convergence-speed feature, the literature's measured claim is accuracy at
  fixed resolution, and M6 inherits that scope.
* **No fallbacks**: `0` on every snapshot. The fallback path is exercised by a
  planted sub-floor fixture in `m6.normal_spectral`, not by this resolved field.

## Choosing the map

The four rules answer different physical questions, and the example refuses to
rank them for you:

* `reuss`, the **series** limit: heat flux normal to layered phases. The
  example's default, for the coating rationale above.
* `voigt`, the **parallel** limit: flux tangent to the layers.
* `h`, a smooth interpolation between the phases; the naive phase-field
  default, and the one the literature predicts will sit *between* the two
  mixtures depending on the load direction (the quintic re-weights the
  fraction).
* `threshold`, the plan's baseline: a sharp staircase at $f = \tfrac12$. Its
  error is the one the composite exists to remove.

The controlled ranking is **measured** in `m6.scalar_maps` on a periodic tilted
laminate, against the exact 1D reduction through the band: the Reuss map's
series response is exact for the fixture, the Voigt map's tangential response is
exact, the `h`-interpolation is biased in both directions, and the threshold is
biased everywhere (the staircase). The order is *derived for that fixture*, and
only **measured**, never pre-asserted, on the spinodal (design note R4/R10).
On this run the choice changes the numbers substantially (Reuss starts at
`1.82`, Voigt at `5.5`), so `--map` is not cosmetic; the header prints the
chosen map so two runs are self-documenting.

## The two-run checkpoint workflow

The checkpoint is the pipeline's **data interface**; the `.vti` frames are the
visualization output. (The repo writes `.vti` but has no `.vti` reader, so the
disk round-trip rides the m2-validated, np-portable HDF5 checkpoint, design
note D6's amendment.)

Half 1 writes the state at every snapshot step:

```bash
OMP_NUM_THREADS=1 ./build/examples/effective_properties \
    --steps 1000 --snapshot-every 100 --checkpoint-every 100 --out out_effective
```

Measured (the table and the checkpoint lines around the file this walkthrough
loads):

```
        0     0.0000   0.500012468  1.000e+00    16384        0         6/6     1.8185333     1.8185486
   t=0 anchor: uniform map at the measured f2 = 0.500012468 gives 1.8182189; max rel dev = 1.81e-04 (O(noise^2))
   checkpoint: out_effective/effective_properties_000000.h5 (step 0)
      100     5.0000   0.500012468  9.999e-01    16382        0       39/38      2.101659     2.1050511
   checkpoint: out_effective/effective_properties_000100.h5 (step 100)
      200    10.0000   0.500012468  9.985e-01    16360        0       41/41     2.2510802     2.2486402
   checkpoint: out_effective/effective_properties_000200.h5 (step 200)

   ...

   wrote 11 frame(s) of phi/lambda/f2:  out_effective/effective_properties_000000.vti
   collector: out_effective/effective_properties.pvd   (paraview out_effective/effective_properties.pvd)
   independent check: ./scripts/verify_vti.sh out_effective
   11 checkpoint(s) written: the two-run workflow's first half. Load one with --from-checkpoint <file>
```

Half 2 loads **one** checkpoint, maps it, solves the same cell and prints **one**
row:

```bash
OMP_NUM_THREADS=1 ./build/examples/effective_properties \
    --from-checkpoint out_effective/effective_properties_000200.h5
```

Measured:

```
effective_properties: M6 post-hoc pipeline -- a CH spinodal drives a thermal cell, np = 1
   model: spinodal_ch (generated from free_energies/spinodal_ch.json; wells at +-1)
   grid: 128 x 128 cells, Lx = Ly = 64 (h = 0.5)
   coexistence pair (c1, c2) = (-1, 1): the band is {c1 < phi < c2}; f2 = (phi - c1)/(c2 - c1), reported at the conserved mean composition
   property pair (lambda1, lambda2) = (1, 10) (contrast 10)
   scalar map: reuss (the series-biased mixture; the choice is the user's -- m6.scalar_maps measures the ranking)
   this rank's slab: 128 x 128 x 1 cells, local origin (x0 = 0, y0 = 0, z0 = 0)
   slab alignment: probe backend == solver offsets and extents (CHECKED, design note D6/R14b)
   restart: out_effective/effective_properties_000200.h5 (loaded; model, extents and slab validated)
   loaded state: t = 10, F = 658.2779171, mean phi = 2.4936553018e-05 (the checkpoint's clock and fields)

-- lambda*(t) under the reuss map (two unit loads per snapshot; iters = e_x/e_y)
     step          t      f2_lever     f_band     band   fallbk       iters    lambda*_xx    lambda*_yy
        -    10.0000   0.500012468  9.985e-01    16360        0       41/41     2.2510802     2.2486402

   the two-run workflow's second half: ONE checkpoint -> the precompute -> the map -> two cell solves -> the row above.
   The in-process run's row at the same step reproduces this one bit-exactly (the checkpoint is the m2-validated read path, design note D6).
   choose the SAME --map and --lambdas as the run that wrote the file; the frames are never read back (there is no .vti reader).
```

**The agreement is bit-exact**, not "to tolerance". Compare every column at step
200: `f2_lever 0.500012468`, `f_band 9.985e-01`, `band 16360`, `fallbk 0`,
`iters 41/41`, `lambda*_xx 2.2510802`, `lambda*_yy 2.2486402`, the strings are
identical in the two logs. The reason is structural: the checkpoint restores
the field bit-for-bit, and the whole analysis (the precompute, the map, the
deterministic initial iterate and its perturbation) is a pure function of that
field. The step column prints `-` because the file stores the state and the
clock, not the step index; the file name carries the step, which is why the
writer zero-pads it.

Three rules make the form safe:

* **Choose the same `--map` and `--lambdas`** as the run that wrote the file.
  They are pipeline parameters, not checkpoint metadata; a mismatch is a
  different row, not an error.
* **`--from-checkpoint` refuses flags that do not apply** rather than silently
  ignoring them: `--out`, `--checkpoint-every`, and an explicit `--steps` or
  `--snapshot-every`.
* **The checkpoint is collective** (every rank calls `load_checkpoint`), and its
  validation covers the model name, the extents, the field count and this
  rank's slab shape, a mismatched restart is an error, never a silently wrong
  run.

## Refusals (exit 2, one clean message)

A bad flag value or an impossible flag combination is the user's mistake and
exits **2**; a failed checkpoint read or a solve that throws stays a runtime
failure at **1**. Measured:

```
$ ./build/examples/effective_properties --map bad
effective_properties: --map expects one of threshold, h, reuss, voigt (got 'bad'); the four rules are design note D3
$ echo $?
2
```

```
$ ./build/examples/effective_properties --from-checkpoint out_effective/effective_properties_000200.h5 --out x
effective_properties: --from-checkpoint processes ONE loaded snapshot and writes no frames; drop --out (the .vti frames are the visualization output of the in-process run)
$ echo $?
2
```

An unknown flag is refused with its own name and a pointer to `--help`; a
missing value is refused at the flag; a malformed `--lambdas` or a
non-positive/non-finite number names the flag and the token. The grammar is
`print_usage()`'s, and `--help` exits 0.

## Parallel (`mpirun`)

The driver is SPMD and branches on `np` nowhere. Every rank calls every
collective; `step()`, `lyapunov()`, `save_checkpoint()`/`load_checkpoint()`,
the precompute, the two cell solves and the monitor, and only the printing is
rank-0-guarded. The alignment check runs on every rank and compares that rank's
own slab, so a decomposition drift is loud before any value is written.

The 2D rank ceiling is $\min(N_x, N_y) = 128$; with an `--out` directory the
writer picks `.vti` (np = 1) or a `.pvti` mosaic + per-rank pieces (np > 1) by
itself. The v1 M6 check family is serial (the 2D-first discipline, the design
note's §9); the multi-rank mirrors of these checks are recorded follow-ups. This
example's probe/offset check is the part that makes the parallel path's layout
assumption *checked* rather than assumed, and it is the same check the test
carries.

## Adapt it

* **The property pair**: `--lambdas 1,50` charges the contrast; the anchor,
  the envelopes and the table all follow. Non-positive or non-finite values are
  refused.
* **The map**: `--map threshold|h|reuss|voigt`, and the header records it. If
  you add a fifth rule, the enum and `PhaseFieldMap::scalar_property` change
  (plus its `m6.scalar_maps` check); the example's `uniform_property` restatement
  is only the $t = 0$ anchor print and must be kept in step.
* **The schedule**: `--steps`, `--dt`, `--snapshot-every`. The default
  `1000 × 0.05` reaches $t = 50$; a shorter run under `--map voigt` is a quick
  way to see the other direction of the series.
* **Another model**: the constants at the top (`kNx`, `kLx`, `kC1`, `kC2`) and
  the model include/construction. The coexistence pair is load-bearing:
  `pfhub_bm1`'s wells are $0.3/0.7$, so its pair is `(0.3, 0.7)`, not `(-1, 1)`.
  The rule the example teaches is *never read the field on a presumed scale*.
* **Another property field**: replace the precompute + map with any rule for
  $\lambda(x)$; the cell takes a field. The composite precompute is the M6
  bridge, not a requirement of the cell.
* **The cost**: the cell is rebuilt per snapshot (R14c). That is the honest v1
  cost; the recorded optimization is a `set_lambda`-style update API on the M4
  cell, which is a library-surface decision, not an example change.
* **The elastic side**: `LaminateLaw` (design note D4) is the exact
  anisotropic tensor composite at the M5 `LocalLaw` seam; this example stays on
  the scalar thermal path, whose v1 scope is the D3 rules. The tensor thermal
  input is D5's recorded v2 (a new scheme, not a tweak), and example 13 is the
  elastic cell.

## Go deeper

* `docs/DESIGN_M6_PIPELINE.md`, the authority: D2 (the coexistence-pair
  precompute and the band/lever/normal conventions), D3 (the four scalar rules
  as a named enum), D6 (the driver and the slab-alignment check), R13 (why no
  monotonicity is asserted), R14b (the probe follow-up) and R14c (the
  per-snapshot cell rebuild); §6 is the check table (`m6.scalar_maps`,
  `m6.pipeline_endtoend`, `m6.composite_vs_threshold`, `m6.normal_spectral`,
  ...), §9 what M6 does not do.
* `include/alouette/homogenization/composite/PhaseFieldMap.h`, the precompute
  API and the band/fallback/refusal contract;
  `include/alouette/homogenization/thermal/ThermalCell.h`, the unchanged cell.
* `examples/12_thermal_cell/`, the steady cell in isolation: the two exact
  laminate limits, the Hashin–Shtrikman bounds, the operator and face-rule
  negative controls, `--structure` for Mérope/PNG microstructures.
* `examples/01_spinodal_decomposition/`, the evolution this example reuses
  unchanged; `examples/13_mechanics_cell/`, the tensor (elastic) sibling and
  the `LocalLaw` seam.
* The checked versions are the `m6.*` ctest entries (sources
  `tests/test_m6_*.cxx`): the controlled map ranking, the end-to-end pipeline
  with the $t = 0$ anchor and the per-map envelopes, the composite-vs-threshold
  comparison, and the spectral-normal/fallback teeth. This example prints; the
  checks assert.

## The Python mirror is deliberately absent

Unlike most of the suite, this example ships **no** `.py` mirror, and that is a
scope statement rather than an omission. The M8 module binds the solver, the
output series, the voxel path and `ThermalCell`; it does **not** bind
`PhaseFieldMap` or `ScalarMap` today (there is no composite binding in
`src/python/`), so a mirror could not run this pipeline without first adding a
new binding surface; outside this example's task. The precedent is example
13's recorded Python deferral (design note D14 in
`docs/DESIGN_M5_ELASTICITY.md`). The smoke entry `examples.python_smoke`
enumerates `examples/*/*.py`, so an absent mirror is simply not enumerated,
never a failure.
