# 12: Steady thermal cell (M4 homogenization)

**Teaches:** the M4 steady solver, no `Model`, no `dt`, no time loop: a
conductivity field $\lambda(x)$ goes in, the effective conductivity
$\lambda^\*$ comes out, one column per applied unit load. Two fixtures with
analytic references: a laminate whose series/parallel limits are **exact** for
the discrete bond network, and Willot's disk bracketed by the 2D
Hashin–Shtrikman bounds.

## The physics

The steady periodic cell problem for a given voxel conductivity
$\lambda(x)$:

$$\nabla\cdot\big(\lambda(x)(\nabla\theta + E)\big) = 0,
  \qquad \langle\theta\rangle = 0,$$

$$\lambda^\*_{ij} = \big\langle \lambda\,(\nabla\theta_j + e_j)_i \big\rangle
  = \langle J_i^{(j)} \rangle ,$$

with $E = e_j$ the applied **unit** macroscopic gradients (two in 2D) and
$J$ the flux at bond centres. The extracted matrix must be **symmetric**,
the discrete problem is self-adjoint, and the diagonal entries are the
effective conductivities along the two axes.

The solver is the direct Lippmann–Schwinger fixed point in the **gradient**
form (the potential $\theta$ is never stored; it exists only as the inverse
transform inside the operator application):

$$P^k_i = (\lambda_{\text{face},i} - \lambda^0)\,\varepsilon^k_i,
  \qquad
  \varepsilon^{k+1} = E - \tilde G^0 * P^k ,$$

one FFT pair per iteration, accelerated with **Anderson AA(5)** on the
fixed-point residual. Three design decisions are load-bearing and each is
visible in the printed numbers:

* **The face conductance is the harmonic mean** of the two adjacent voxels.
  The 1D periodic bond network has the exact effective conductance
  $N / \sum_b (1/g_b)$, so matching the exact series composition
  $N / \sum_\alpha (n_\alpha/\lambda^\alpha)$ forces
  $1/g = \tfrac12(1/\lambda^\alpha + 1/\lambda^\beta)$, the **harmonic**
  mean. That is what makes the voxel-aligned laminate's series limit exact
  rather than second-order (design note §3(b)). The *arithmetic* rule is kept
  as the documented negative control (see *Adapt it*).
* **$\lambda^0$ is the midpoint of the field's extremes** (Willot's eq. 12).
  For two phases the plain iteration's contraction factor is then
  $(\lambda_{\max}-\lambda_{\min})/(\lambda_{\max}+\lambda_{\min}) < 1$ for
  **any** contrast. Stability is free; *speed* is what Anderson buys.
* **The stopping monitor is Willot 2014's $\eta_1$** (current conservation
  $\|\nabla\!\cdot J\|_2 / \|\langle J\rangle\|_2$), dimensionless and
  evaluated in the *same* FFT pair as the operator application, no real-space
  pass, no halos. There is **no dealiasing**: the fixed point *is* the
  definition of the discrete problem (§3(f)).

## The two fixtures

| fixture | geometry | reference |
|---|---|---|
| two-layer laminate | 50/50 split at $i=32$, $\lambda = 1$ / $1000$ (contrast $10^3$) | series load $E=e_x$: the voxel-weighted **harmonic** mean = `1.998001998…`; parallel load $E=e_y$: the **arithmetic** mean = `500.5`, exact |
| Willot's disk | radius $64\sqrt{0.25/\pi} \approx 18.054$ cells at $(32,32)$, $\lambda = 1$ / $100$ (contrast 100) | 2D **Hashin–Shtrikman bounds** around each diagonal entry, computed with the **measured** voxel fraction |

Both references are recomputed *inside the example* from the voxel array,
independently of the solver, exactly as the `m4.laminate_2d` check does, the
reference and the measurement share the problem's own bookkeeping. The disk
radius is not voxel-aligned, so the realised inclusion fraction is
$1033/4096 = 0.2522$, not $0.25$; the bounds use the measured one.

For $\lambda_1 < \lambda_2$, fractions $f_1, f_2$, dimension $d$ (design note
§3(e)):

$$\lambda^-_{HS} = \lambda_1 + \frac{f_2}{\frac{1}{\lambda_2-\lambda_1}
  + \frac{f_1}{d\,\lambda_1}},
  \qquad
  \lambda^+_{HS} = \lambda_2 + \frac{f_1}{\frac{1}{\lambda_1-\lambda_2}
  + \frac{f_2}{d\,\lambda_2}}.$$

At $d = 1$ both collapse to the harmonic mean and as $d \to \infty$ both tend
to the arithmetic mean. Using the wrong $d$ *widens the bracket silently*,
which is why the example passes the grid's actual dimension (2) and prints it.

## The skeleton in `thermal_cell.cxx`

The seven steps of `examples/README.md`, adapted to a steady solve, the two
that do not apply are marked and explained in the file header:

1. **model**: *N/A*: the "model" here is the conductivity field
   $\lambda(x)$, **data** built by the caller (`Field<double>`), not a codegen
   free energy. No JSON is involved.
2. **grid**: `SpectralGrid2D(64, 64, 64, 64)`: the global box, $h = 1$.
3. **solver**: `ThermalCell(grid, comm, lambda)`: `WillotFD` operator,
   harmonic faces, midpoint reference, Anderson on. It owns its own FFT
   backend (as the integrator does) and does not touch `time/`.
4. **initial state**: `set_applied_gradient(E)` resets the iterate to
   $\varepsilon = E$; a deterministic zero-mean perturbation then moves it
   **off** the answer. That is not decoration: the parallel laminate's exact
   solution *is* $\varepsilon = E$, so a clean start would pass vacuously
   (design note §6).
5. **output**: one frame of the disk's $\lambda$ and its converged gradient,
   written **only when a directory is passed** (see *The output frame*).
6. **time loop**: *N/A*: `solve(max_iter, eta_tol)` runs the fixed-point
   iteration until the monitor reaches `eta_tol`. The "iteration count" is
   this example's clock.
7. **final report**: the $2\times2$ $\lambda^\*$ of each fixture, the exact
   references and their deviations, the HS bounds, the iteration counts, the
   self-adjointness line.

The two loads are swept explicitly: for the applied load along axis $j$,
`solve()` writes **column $j$** of $\lambda^\*$ (every row $i$ becomes
$\langle J_i\rangle$), so the full matrix is two solves and a read.

## Run it

```bash
# one-time per shell (AGENTS.md, "Build / test"):
source ./envAlouette.sh build

cmake --build build --target thermal_cell        # after the one-time configure
./build/examples/thermal_cell --help             # usage summary
./build/examples/thermal_cell                    # prints only
./build/examples/thermal_cell out_thermal_cell   # also writes ONE frame
```

Measured (`./build/examples/thermal_cell`, np = 1, about a second at 64²):

```
thermal_cell: M4 steady cell problem, 64x64 cells, Lx = Ly = 64 (h = 1), np = 1
   solver: WillotFD Green operator, harmonic faces, lambda0 = midpoint of the extremes (D4), Anderson AA(5)
   this rank's slab: 64 x 64 cells, local origin (x0 = 0, y0 = 0)

-- Fixture 1: two-layer laminate, 50/50 at i = 32 (lam1 = 1, lam2 = 1000, contrast 1000)
   references from the voxel array: harmonic = 1.9980019980020318  arithmetic = 500.5
   lambda0 (D4 midpoint of the extremes) = 500.5
   load E = e_x  iterations = 440     eta = 9.821e-11  converged = yes
   load E = e_y  iterations = 81      eta = 8.071e-11  converged = yes
   lambda* = [ 1.998001998  -1.546497696e-19 ]
             [ -2.289641044e-26  500.5 ]
   lambda*_xx = 1.9980019980193411  vs harmonic   1.9980019980020318  (rel dev 8.663e-12)
   lambda*_yy = 500.50000000000011  vs arithmetic 500.5  (rel dev 2.271e-16)
   off-diagonal (a laminate carries no shear coupling): -1.546e-19  -2.290e-26

-- Fixture 2: Willot's disk, r = 18.054067 cells at (32, 32), lam1 = 1, lam2 = 100 (contrast 100)
   measured voxel fraction: f2 = 1033/4096 = 0.2521972656 (analytic target 0.25; the radius is not voxel-aligned)
   2D Hashin-Shtrikman bounds (d = 2): HS- = 1.656759647  HS+ = 15.40715799
   lambda0 (D4 midpoint of the extremes) = 50.5
   load E = e_x  iterations = 139     eta = 9.120e-09  converged = yes
   load E = e_y  iterations = 139     eta = 9.228e-09  converged = yes
   lambda* = [ 1.663694135  -1.33370228e-12 ]
             [ 1.573879331e-16  1.663694135 ]
   lambda*_xx = 1.663694135 in [HS-, HS+] = [1.656759647, 15.40715799]: yes
   lambda*_yy = 1.663694135 in [HS-, HS+] = [1.656759647, 15.40715799]: yes
   symmetry: |lambda*_xy - lambda*_yx| = 1.334e-12 (self-adjointness, design note section 3(d))

   no output directory given: nothing written (pass one as argv[1] for one frame of the disk)
```

What the numbers say, and what they do **not**:

* The laminate's two limits are hit to the **solve tolerance**, not to
  roundoff: the printed deviations ($8.7\times10^{-12}$ and
  $2.3\times10^{-16}$) are what `eta_tol = 1e-10` leaves on the table. The
  check (`m4.laminate_2d`) runs at `1e-10` too and its GOLD margin is the
  discrete answer's own exactness, the example only has to be *legible*.
* The harmonic reference moves in its last digits with the reduction order
  ($1/\langle1/\lambda\rangle$ is an `MPI_Allreduce` sum): `…020318` at np = 1,
  `…020212` at np = 4. The design note's `m4.rank_invariance` row accepts
  `lambda*` to `1e-12` for exactly this reason (the one documented non-bit
  comparison, as in `m8.rank_invariance`).
* The disk at contrast 100 lands just above the lower HS bound, expected for
  a 25% low-contrast inclusion, and the bounds bracket it from far above.
* **Iteration counts are recorded, not checked.** The series laminate takes
  hundreds of iterations because the midpoint reference's contraction factor at
  contrast $10^3$ is $999/1001 \approx 0.998$: stable, and slow. That is the
  design note's point in one line, *stability is free; speed is what Anderson
  buys*, and the checked version of the comparison is `m4.anderson`.

## Parallel (`mpirun`)

The example is **SPMD-safe at any np** up to the 2D ceiling
$\min(N_x, N_y) = 64$ (it was run at np = 1, 2 and 4 while this README was
written). The cell builds its own FFT backend internally, so the
caller cannot ask it where this rank's slab is before constructing it; the
example therefore builds a **probe** with the same factory the cell uses
(`make_heffte_backend` with the cell's own transform kind, `FftKind::C2C`)
and reads its inbox. That is a *checked*
convention, not an assumed one: the constructor compares the $\lambda$ field's
local extents with its own backend's box and throws a descriptive error on a
mismatch, so a decomposition drift is loud, never a silently misindexed solve.
Every value written into a slab is a function of the **global** index
(`low + local`), and every reduction (the references, the inclusion count)
is one `MPI_Allreduce` over the full grid.

```bash
OMP_NUM_THREADS=1 mpirun --oversubscribe -np 4 ./build/examples/thermal_cell out_np4
```

Measured at np = 4: identical structure and slab `64 x 16` per rank; the
printed $\lambda^\*$ matches the np = 1 values, and the frame is written as a
`.pvti` mosaic (`thermal_cell_000000.pvti` + per-rank pieces), the writer
picks `.vti` vs `.pvti` **by itself**; nothing in the driver branches on np.
One honest caveat: the **iteration counts** of the laminate move a little with
np (440/81 at np = 1, 449/80 at np = 2, 315/108 at np = 4) because Anderson's
mixing weights are `MPI_Allreduce` sums whose last bits change with the rank
count; $\lambda^\*$ is unaffected at the printed precision, and the disk's
139/139 counts did not move at all. The design note's rank-invariance row pins
the *fields* and $\lambda^\*$, not the counts.
`OMP_NUM_THREADS=1` is not optional on a small box (see `examples/README.md`).

## The output frame (only when you pass a directory)

`thermal_cell.cxx` queries its slab geometry via
`alouette_examples::make_periodic_state(...)` and writes frames lazily through
`FieldState` + `VtiPostProcessing` (which wraps `OutputSeries`). One frame
carries three arrays:

| array | what it is |
|---|---|
| `lambda` | the disk's voxel conductivity |
| `eps_x`, `eps_y` | the converged gradient $\varepsilon$ of the **last** solve ($E = e_y$) |

```bash
./build/examples/thermal_cell out_thermal_cell
./scripts/verify_vti.sh out_thermal_cell   # the real VTK reader, not a text scan
paraview out_thermal_cell/thermal_cell.pvd
```

Both the serial `.vti` and the np = 4 `.pvti` mosaic were verified with
`scripts/verify_vti.sh` (the real `vtkXMLImageDataReader` /
`vtkXMLPImageDataReader`). A steady solve has no time, so the frame's timestamp
is a formality; there is one frame and no time series.

**The Python mirror** is `thermal_cell.py` in this directory: wrapped in
`with alouette.session():`, it runs both analytic fixtures through
`alouette.ThermalCell` **and** demonstrates the composable
`FieldState.periodic` + `HomogenizationProblem(HomogenizationKind.Thermal)`
workflow on the default disk fixture (using `ScalarMap.HInterpolation`). The
`--structure` path continues to drive `ThermalCell` directly with the exact
same `--coeffs`, `--phase-map`, `--lambdas`, and `--help` CLI flags. The
checked equivalents of the Python workflow are `tests/python/voxel_pipeline.py`
(`voxel.python_binding`, `voxel.python_rank_invariance_{1,2,4}`).

## Conductivity from an MFront material property (`--conductivity`)

The optional flag replaces the analytic fixtures' constant phases with a
**compiled MFront material property** evaluated per voxel:

```bash
LD_LIBRARY_PATH=$PWD/.spack-env/view/lib \
./build/examples/thermal_cell --conductivity \
    build/behaviours/ThermalConductivity/src/libGenericAlouette.so:Alouette_ThermalConductivity
```

Two naming rules are load-bearing, and both are the measured ones:

* **The property name is the MGIS compound `<Material>_<Law>` name.** The
  checked-in demonstrator (`behaviours/ThermalConductivity.mfront`) declares
  `@Material Alouette` and `@Law ThermalConductivity`, so the name MGIS
  registers for its material-property function is
  `Alouette_ThermalConductivity`; *not* the bare law name (measured;
  `include/alouette/materials/MgisProperty.h`). The law is
  `k = 0.4 + 0.072 (T - 300)` with declared usage bounds `[250:350] K`.
* **The argument is keyed by the input's glossary name.** The `.mfront`
  declares `@Input T` with `T.setGlossaryName("Temperature")`, so the per-voxel
  argument the adapter passes is the `Temperature` field (the same convention
  MGIS uses for every behaviour's mandatory `Temperature`).

The section maps **temperature onto the phases**: `T = 300 K` onto the
`lambda = 0.4` phase and `T = 350 K` onto the `lambda = 4` phase, so the
demonstrator evaluates to exactly the m4 laminate anchors and the two paths
describe the same medium. Each of the section's own fixtures (the laminate and
the disk, both at the 0.4/4.0 pair) is then solved **twice**, once on the
constants, once on the property-evaluated field, with the same geometry and
the same deterministic perturbation, and the two `lambda*` tables print side by
side with the field's max deviation and the tables' worst deviation. The
adapter's policy is **STRICT**: an argument outside the declared `@Bounds` is
refused (its status is checked on every call), never extrapolated, the
`m5.mgis_conductivity` check's out-of-bounds fixture is exactly that refusal.

Under `ALOUETTE_WITH_MGIS=OFF` the flag is refused with a message naming the
flag and the build option, the analytic fixtures run unchanged, and the process
exits 0, the same both-builds contract as example 13's `--mgis`:

```
thermal_cell: --conductivity build/behaviours/ThermalConductivity/src/libGenericAlouette.so:Alouette_ThermalConductivity was given, but this build was configured with MFront/MGIS support OFF (ALOUETTE_WITH_MGIS=OFF; reconfigure with -DALOUETTE_WITH_MGIS=ON for the property path). Running the analytic fixtures without it.
```

A malformed `<library.so>:<property>` value, no colon, an empty half, a
missing value, is a usage error in EITHER build and exits 2 (grammar first,
feature second), as does combining the flag with `--structure` (the section
applies to the analytic fixtures only) or with an output directory (it is a
two-path comparison and writes no frame):

```
thermal_cell: --conductivity expects <library.so>:<property> (e.g. /path/to/libGenericAlouette.so:Alouette_ThermalConductivity, the MGIS <Material>_<Law> compound name); got 'nomad'
```

Measured (`ALOUETTE_WITH_MGIS=ON`; the base fixtures' output above is
byte-identical, the section is **additive**, nothing in the existing path
moved):

```
-- Conductivity from an MFront material property (--conductivity <library.so>:<property>)
   library:  build/behaviours/ThermalConductivity/src/libGenericAlouette.so
   property: Alouette_ThermalConductivity (the MGIS <Material>_<Law> compound name)
   temperature mapping: phase lam = 0.4 -> T = 300 K;  phase lam = 4 -> T = 350 K
   (the checked-in ThermalConductivity demonstrator, k = 0.4 + 0.072 (T - 300), evaluates to k = 0.4 at T = 300 K exactly and to k = 4 at T = 350 K within one ulp -- the printed field difference measures the residue; the adapter's STRICT policy refuses an argument outside the declared bounds)
   both fixtures run TWICE -- once on the constants, once on the property-evaluated field -- with the same perturbation
   [laminate 0.4/4.0] field max |lambda_property - lambda_direct| = 4.441e-16
   [laminate 0.4/4.0] solving on the direct constants:
   load E = e_x  iterations = 19      eta = 9.040e-11  converged = yes
   load E = e_y  iterations = 15      eta = 1.571e-11  converged = yes
   [laminate 0.4/4.0] solving on the property-evaluated field:
   load E = e_x  iterations = 19      eta = 9.040e-11  converged = yes
   load E = e_y  iterations = 15      eta = 1.571e-11  converged = yes
   lambda* (laminate 0.4/4.0, direct constants) = [ 0.7272727273  -1.233090848e-24 ]
             [ -2.675224545e-27  2.2 ]
   lambda* (laminate 0.4/4.0, property field) = [ 0.7272727273  -1.491369731e-27 ]
             [ -2.101573872e-27  2.2 ]
   [laminate 0.4/4.0] worst |lambda*_property - lambda*_direct| = 1.332e-15; table scale (max |lambda*|) = 2.2
   [laminate 0.4/4.0] worst deviation / scale = 6.056e-16  vs eta_tol = 1e-10: within the solve tolerance
   [disk 0.4/4.0] field max |lambda_property - lambda_direct| = 4.441e-16
   [disk 0.4/4.0] solving on the direct constants:
   load E = e_x  iterations = 36      eta = 6.735e-09  converged = yes
   load E = e_y  iterations = 36      eta = 6.586e-09  converged = yes
   [disk 0.4/4.0] solving on the property-evaluated field:
   load E = e_x  iterations = 36      eta = 6.735e-09  converged = yes
   load E = e_y  iterations = 36      eta = 6.586e-09  converged = yes
   lambda* (disk 0.4/4.0, direct constants) = [ 0.6088993758  -2.047328755e-12 ]
             [ 1.94287861e-17  0.6088993759 ]
   lambda* (disk 0.4/4.0, property field) = [ 0.6088993758  -2.047344682e-12 ]
             [ 3.949497222e-18  0.6088993759 ]
   [disk 0.4/4.0] worst |lambda*_property - lambda*_direct| = 3.331e-16; table scale (max |lambda*|) = 0.6088993759
   [disk 0.4/4.0] worst deviation / scale = 5.470e-16  vs eta_tol = 1e-08: within the solve tolerance
```

The anchors are the m4 pair: the laminate lands on the harmonic mean
`8/11 = 0.7272727273` (series) and the arithmetic mean `2.2` (parallel); the
disk on `0.6088993758`. The field difference is the property's roundoff, not
physics: `k = 0.4 + 0.072 (T - 300)` evaluates to `0.4` at `T = 300 K` exactly
and to `4` at `T = 350 K` within one ulp, the printed
`4.441e-16 = 2^-51` is that one step below `4.0` in the `[2,4)` binade, so the
two `lambda*` tables agree to the solve tolerance (`6.1e-16` and `5.5e-16` of
the table scale, against `1e-10` and `1e-8`). The iteration counts are
identical on both halves of each pair, and the checked version is
`m5.mgis_conductivity` (design note D12: the thermal MGIS consumption is a
property precompute with a strict out-of-bounds policy, and the cell class does
not change). The elastic sibling, a **behaviour** rather than a property,
and the `LocalLaw` seam, is example 13's `--mgis`.

## Reading a Mérope voxelization (`--structure`)

The two fixtures above are built by `fill_two_layer` / `fill_disk`. The optional
flags read a **Mérope** voxelization instead, the AMITEX workflow, `Zone.vtk` +
`Coeffs.txt`, and solve a **d-load sweep** (2 or 3, from the file's own shape)
on the loaded field:

```bash
# the AMITEX path: the file's ids go through the Coeffs.txt table
./build/examples/thermal_cell --structure Zone.vtk --coeffs Coeffs.txt

# explicit id -> lambda pairs instead (JSON, see below); positional out_dir still works
./build/examples/thermal_cell --structure Zone.vtk --phase-map map.json out_dir

# inline pairs, no file at all
./build/examples/thermal_cell --structure Zone.vtk --lambdas 0=1.0,1=50.0

# the checked-in REAL Merope file, in parallel, with frames:
OMP_NUM_THREADS=1 mpirun -np 4 ./build/examples/thermal_cell \
    --structure tests/reference/merope_zone64/Zone.vtk \
    --lambdas 0=1.0,1=50.0 out_merope_np4
```

The file defines the geometry: the grid is built **from the file**, `L = n*dx`
per axis, because `SPACING` is the file's authority (design note §3), the
example prints the derivation. The path is **parallel and 2D/3D**: a probe
backend tells each rank its own slab (the backend's inbox is the only authority
on the decomposition), each rank fills its own box through
`voxel::fill_local`, and `np` that does not divide the split extent (y for a 2D
file, z for a 3D one) is refused loudly on every rank. With an output directory
the structure path writes **one frame per load** (the microstructure + that
solve's gradient fields), so ParaView can flip through the responses; at
`np > 1` those are `.pvti` mosaics. The reference for an arbitrary
microstructure is the **Wiener bracket**
$\big[1/\langle1/\lambda\rangle,\,\langle\lambda\rangle\big]$ recomputed from
the loaded array (every diagonal entry of $\lambda^\*$ must lie inside), and
the self-adjointness line is printed as usual. One honest footnote: a
**voxel-aligned laminate ATTAINS both bounds**, the Wiener interval is tight
for layered media, so on a laminate file the computed entry sits ON the
boundary and roundoff can print it microscopically outside (a `NO` by 1e-9
with the value matching the bound to 9 digits is the extremal case working,
not a failure).

Measured (the checked-in REAL Mérope file, 64³, 20 spheres, written by Mérope
itself, `tests/reference/merope_zone64/`, at np = 4, all three frames
verified by the real VTK reader):

```
thermal_cell: structure input, 64x64x64 voxels, dx/dy/dz = 1/1/1, SCALARS "MaterialId" (unsigned_short ids), d = 3
   the file's voxels ARE the solver's cells; solving on 4 rank(s)
   phase map: inline --lambdas (2 phases)
   read tests/reference/merope_zone64/Zone.vtk: MaterialId, 2 phases in use
   phase summary (decreasing surface fraction):
        phase 0:      244023 voxels   93.087387%   lambda = 1
        phase 1:      18121 voxels    6.912613%   lambda = 50
   load E = e_x  iterations = 141     eta = 8.961e-09  converged = yes
   load E = e_y  iterations = 134     eta = 9.591e-09  converged = yes
   load E = e_z  iterations = 140     eta = 8.968e-09  converged = yes
   lambda*_xx = 1.207927697 in [1.072666283, 4.387180328]: yes
   lambda*_yy = 1.217518546 in [1.072666283, 4.387180328]: yes
   lambda*_zz = 1.215196921 in [1.072666283, 4.387180328]: yes
   symmetry: max|lambda*_ij - lambda*_ji| = 3.532e-12 (self-adjointness, design note section 3(d))
```

What the three map flags mean, and the one caveat that matters:

* `--coeffs Coeffs.txt` is the Mérope/AMITEX convention: **line `i` (0-based)
  is the coefficient of phase `i`** (design note §2.6, `printCoeffs`), read by
  `PhaseMap::from_coeffs`.
* `--phase-map map.json` takes explicit pairs:
  `{"phases": [{"id": 0, "lambda": 1.5}, ...]}`, read by
  `PhaseMap::from_json`.
* `--lambdas "0=1.0,1=50.0"` defines the same table inline
  (`PhaseMap::define` per pair), the no-file form; malformed pairs and
  non-physical values are refused at the cause.
* **A `removeUnusedPhase` `Coeffs.txt` is not a coefficient list.** That writer
  path renumbers phases and its values are an *id map* (`phaseValues[i] = i`,
  design note §2.6, `ConvertGrix.ixx`), so `--coeffs` refuses it at the first
  line (a `0` coefficient is non-positive, and non-positive is refused), and
  where the values all happen to be positive it would read them as
  conductivities. Write the corresponding `--phase-map` or `--lambdas` pairs
  instead.
* A **real-valued** structure (`float`/`double` SCALARS; Mérope's `Pure(real)`
  voxelization bakes the coefficients per phase) is used 1:1, the payload *is*
  $\lambda(x)$, so a map is refused; an id structure without a map is refused
  too (there is no default conductivity, design note D2, an unmapped id
  throws rather than poisoning the solve).

The reader is exercised three ways: `tests/test_voxel_cross_read.cxx` (ctest
`voxel.vtk_cross_read`) reads a hand-authored Merope-format BINARY file with
**both** alouette's reader and VTK's own legacy reader, run out of process by
`scripts/verify_voxel_vtk.sh`, which can also be used by hand on any file, and
compares the **full** id array (not a sample); a deliberately mis-authored
little-endian twin is the negative control; and **case 2 of the same check reads
the file the REAL Mérope wrote** (the checked-in `Zone.vtk` above, the
hand-authored fixture proves the reader against the spec, the real file proves
it against the writer; see its provenance README). The format facts (cell-data
DIMENSIONS are node counts, big-endian payload, x-fastest order) and every
refusal are specified in `docs/DESIGN_VOXEL_INPUT.md` §2; the frozen API is
`include/alouette/io/voxel.h`.

**A caveat that WAS a bug, now fixed and checked.** On a file with anisotropic
`SPACING` ($h_x \ne h_y$) the printed `eta` monitor used to stall around
$10^{-2}$ and report `converged = no` even though the iterate *is* the discrete
fixed point (its physical divergence is roundoff). The monitor symbols were
built per-axis in pixel units, which is only a divergence when the $h$'s are
equal; every isotropic run was blind to it. The fix builds the residual from
the **physical** backward symbols (bit-identical at $h = 1$, so no isotropic
number moved), and `m4.anisotropic_monitor` checks it with teeth a laminate
cannot provide: the disk's fixed point carries currents in both directions,
where the old form stalls at $\eta \approx 9.4\times10^{-2}$ and
$4.8\times10^{-2}$ while the fixed form converges in a few hundred iterations
(the anisotropic-pitch laminate converges under BOTH forms, at its fixed
points the residual degenerates, so the disk is the regression cover).

## Reading a grayscale PNG (`--structure x.png`)

`--structure` also accepts a **grayscale PNG**, a segmented microstructure
image (an SEM segmentation exported as PNG, a black/white reconstruction) *is*
a phase field. The semantics are one decision, and it is the load-bearing one:
**the gray value IS the phase id, directly, with no renumbering.** An 8-bit
image yields ids 0…255, a 16-bit one 0…65535 (the `uint16` id space exactly),
so a black/white segmentation is the two phases `{0, 255}` and the map assigns
the physics. This is a **label image, not an intensity image**: a 256-gray
photo is not "smoothed" into phases; every gray the map does not cover
refuses **loudly** through the ordinary D2 path (`fill_local` names the id),
instead of being silently renumbered. That refusal *is* the proof that nothing
was renumbered: a renumbering decoder would map the photo onto 256 fresh ids
and fill it happily; here the first unmapped gray stops the run with its value
in the message.

Supported scope, stated rather than hidden: **8- or 16-bit grayscale (PNG
color type 0), non-interlaced**. Color, palette and alpha images refuse
(convert to grayscale first), as do 1/2/4-bit depths (convert), Adam7
interlacing, chunk CRC mismatches, truncated or corrupt zlib streams and
filter bytes outside 0..4, each naming the reason (`voxel.png_read` checks
every refusal). The geometry is `(nx, ny, 1)` voxels with spacing
`(1, 1, 1)`: PNG carries no physical scale; `pHYs` is a *display* hint and is
deliberately not inferred, so the physics is the caller's rescale through
`L = n·dx`, the same derivation as for a Mérope file. PNG **row 0 is grid
`j = 0`** (no flip; ParaView draws y upward, so the image may appear
vertically mirrored there; `pattern_16bit.png` is the fixture with y-flip
teeth). The reader is dispatched by extension, case-insensitively; anything
that is neither `.vtk` nor `.png` is refused up front, naming **both** readers
and their formats, and the two readers produce the same `VoxelStructure`, so
**everything downstream is shared**: the map flags, the probe/slab fill, the
solve, the frames.

Right after reading, **both** structure paths print the **characteristics
summary**. What was read: the dimensions, the scalar name (the bit-depth
descriptor `Gray8`/`Gray16` for a PNG), the phase count, and each phase's
**surface fraction in decreasing order** (voxels and percentage; ties by
ascending id), with the mapped `lambda` beside each row. More than 12 phases
in use: the top 10 rows, then `... N more phases` and the lambda range over
all of them.

### The fixture walkthrough

`tests/reference/png/lam2d_8bit.png` is 64×64, gray 0 for `x < 32` else 255,
the `m4.laminate_2d` two-layer geometry rendered in gray levels. Mapped at the
m4 contrast (`0 → 1`, `255 → 10`) its discrete anchors are the `m4`
laminate's own: **series `20/11 = 1.8181818181818181`** (the load normal to
the layers, `lambda*_xx`) and **parallel `5.5`** (the load tangent,
`lambda*_yy`), exact for the discrete bond network, attained to the
structure path's `eta_tol = 1e-8`.

```bash
./build/examples/thermal_cell --structure tests/reference/png/lam2d_8bit.png --lambdas 0=1.0,255=10.0
   # series 1.8181818181818181 / parallel 5.5 (the m4 laminate anchors)

# the Python mirror, same flags:
PYTHONPATH=$PWD/build/python python examples/12_thermal_cell/thermal_cell.py \
    --structure tests/reference/png/lam2d_8bit.png --lambdas 0=1.0,255=10.0
```

The characteristics lines are these (both frontends print them identically):

```
   read tests/reference/png/lam2d_8bit.png: 64x64 pixels, Gray8, 2 phases in use
   phase summary (decreasing surface fraction):
        phase 0:      2048 voxels   50.000000%   lambda = 1
        phase 255:    2048 voxels   50.000000%   lambda = 10
```

Frames and parallelism are **exactly those of the VTK path**, because after
the reader it *is* the VTK path: pass an output directory for one frame per
load (`lambda` + the converged gradient of each solve, `.pvti` mosaics under
`mpirun`), and the usual 2D constraint applies, a PNG splits y exactly like
a 2D `.vtk`, so `np` must divide `ny = 64`.

Fixture provenance: `tests/reference/png/README.md` (the inventory with the
expected arrays) and the generator `tests/reference/png/generate.py`; PIL
writes the real-encoder fixtures, and the hand-authored ones plant all five
PNG filters and the multi-IDAT split. The decoder is cross-read against the
real PIL reader, out of process, by `scripts/verify_png_gray.py` (itself
self-tested: it must accept the valid fixtures and reject `corrupt_crc.png`),
and the check `voxel.png_read` pins the whole `VoxelStructure` (dims,
`nz = 1`, spacing `(1,1,1)`, `integral`, `scalar_name = Gray8/Gray16`) plus
the **gray=id negative control**: a map covering only `{0, 1}` on this 0/255
fixture refuses, naming 255. The pipeline check `voxel.png_thermal_cell` runs
the fixture through `read_png_gray → PhaseMap → fill_local → ThermalCell` and
pins the two anchors above.

## Adapt it

* **A different microstructure**: replace `fill_disk` / `fill_two_layer` with
  any rule for the voxel field `lambda(x)`. It is **data**, not a declaration:
  no JSON, no codegen. (Building $\lambda(\phi)$ from a phase field is M6's
  bridge, deliberately out of scope here.) To load the field from a Mérope
  voxelization instead, use `--structure`, the section above.
* **The contrast**: the constants at the top (`kLam2`, `kDiskLam2`). At
  contrast $10^4$ the discrete operator still converges in a finite iteration
  count (`m4.contrast_1e4`); the *continuous* operator does not (see the next
  point).
* **The operator kind**: `GreenOperatorKind::Classical` (the
  Moulinec–Suquet continuous symbol $q_iq_j/|q|^2$) is the documented
  **negative control**: at high contrast it stalls or rings at interfaces.
  `ThermalCell` takes it as a constructor argument in place of `WillotFD`;
  `m4.classical_negative_control` is the checked version.
* **The face rule**: `FaceRule::ArithmeticMean` is the second negative
  control: it breaks the laminate's series limit by an $O(1/N)$ interface
  error per boundary (`m4.laminate_teeth`). The default, harmonic, is the
  rule the network computation forces.
* **Other loads**: v1 accepts **unit** loads only (exactly one component
  1.0); the general $E$ needs the apparent conductivity, which is not what
  the checks pin. The full matrix comes from the sweep.
* **Tolerance and budget**: `eta_tol` is the knob that trades iterations for
  accuracy; the monitor floors out in double precision, so do not ask for
  $10^{-16}$ (design note §8).
* **3D**: the cell itself is already 3D-capable (`Nz > 1` flips it to
  $d = 3$ and the operator becomes the 7-point Laplacian); what a 3D driver
  would need is a 3D fixture and its own reference. This example stays 2D
  because the design note's fixtures and references are 2D first (its
  `m4.three_d` row is the checked 3D extension).

## Go deeper

* `tests/test_m4_laminate_2d.cxx` (`m4.laminate_2d`), `test_m4_anderson.cxx`
  (`m4.anderson`), `test_m4_contrast_1e4.cxx`, `test_m4_laminate_teeth.cxx`,
  `test_m4_classical_negative_control.cxx`, `test_m4_mean_gradient.cxx`, the
  checked versions: the laminate GOLD sample, the ≥3× Anderson factor, the
  contrast budget, the two negative controls, and the exact
  $\langle\varepsilon\rangle = E$ bookkeeping. The design note's §6 table is
  the full check set; its `m4.hs_bounds_2d` and `m4.symmetry` rows cover the
  two diagnostics this example prints beside the solves.
* `docs/DESIGN_M4_HOMOGENIZATION.md`: §2 the problem and the fixed point,
  §3(b) why harmonic, §3(d) self-adjointness, §3(e) the bounds and the
  dimension trap, §5 the decisions D1–D10, §6 the full check list.
* `include/alouette/thermal/ThermalCell.h` and `GreenOperator.h`, the API and
  the wave-number bookkeepings (physical symbols for the operator AND for the
  monitor: pixel-unit at the isotropic h = 1 of the analytic fixtures, a true
  divergence on anisotropic pitches, see `m4.anisotropic_monitor`).
* `examples/04_coupled_thermal/`, the phase-field thermal evolution
  (`ThermalPhaseField`); M6 is where its $\phi$ field would feed this
  example's `lambda(x)`.
