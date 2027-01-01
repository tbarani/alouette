# 15: fission gas -- the coupled Allen-Cahn / grand-potential model

A 2D periodic UO2 bicrystal with fission-gas bubbles on two grain boundaries,
solved with the hand-written `FissionGas` model: the Allen-Cahn equations for
the bubble and grain order parameters, coupled to two conserved species (gas
atoms and uranium vacancies) in the grand-potential form. The geometry and
the initial condition mirror the SLOTH reference implementation's test1
(`tbarani/SLOTH`, branch `fissiongas-uo2`,
`tests/Studies/fissiongas/test1`), periodically continued; the parameters
are the reference's mix (Kim's thermodynamics with the 2019 paper's
transport, interface and production).

## The equations

With the bubble order parameter `eta_b` (index 0), the grains (indices 1..N),
the switching weight `h = eta_b^2 / Q`, `Q = sum_i eta_i^2`, the barrier
`B = m [sum_i (eta_i^4/4 - eta_i^2/2) + sum_{i<j} gamma_ij eta_i^2 eta_j^2 + 1/4]`,
and the gas/vacancy site fractions `c_g`, `c_v`:

```
d_t eta_i = L kappa lap eta_i - L [ dB/deta_i + h_eta_i (omega_b - omega_m) ]
d_t c_s   = div( Va D_s chi_s grad mu_s ) + Va s_s0 (1 - h)
```

The species thermodynamics (`mu_s`, `chi_s`, the phase grand potentials) come
from the generated stage-1 kernel; the barrier and the pointwise force from
the stage-2 generator. The factors to notice:

* the production is switched by the MATRIX weight `(1 - h)`: gas and
  vacancies are produced in the fuel, not in the bubbles (the 2019 paper's
  `s_s0 h_m`), and it sits in the density path because it is a function of
  the state;
* the transport is a flux divergence, `J_s = Va D_s chi_s grad mu_s`.
  The solver recovers `mu_s` on the full stage before filtering its spectrum
  and taking the gradient. Filtering concentrations and phase fields separately
  first would disturb a uniform chemical potential across an interface.
  The nonlinear flux is filtered before taking its divergence. Its zero mode
  cannot change the inventories, so only production changes their totals.
  The numerical split `D_ref_s = D_s` adds an implicit `-D_ref k^2` symbol
  with matching explicit compensation on every mode, outside the filter.
  This does not guarantee positive concentrations or unconditional stability;
* `c_s` is the SITE FRACTION; `mu_s` is conjugate to the NUMBER density
  `c_s/Va`. The model's derived fields are `h`, `mu_g`, `mu_v`, `chi_g`,
  `chi_v`, `rho_g`, `rho_v`.

## The configuration (the SLOTH test1 mapping)

The reference's cell is 600 nm across by 1120 nm along the boundary, with
symmetry planes on the two x faces, the grain boundary at the middle, and five
44 nm bubbles on it; the interface width is 30 nm and the initial condition
puts each phase at its own equilibrium composition (`mu = 0`). A periodic
cell with two grains necessarily carries TWO grain boundaries, so the
periodic version is 1200 nm across with boundaries at x = 300 and x = 900 nm
and a 600 nm grain between: exactly one full period of the reference's stack,
with the two boundaries as copies (5 bubbles each, same reproducible jitter).
The x = 600 nm split of the bubble integral is therefore a symmetry canary:
the two halves must agree to the printed digits (they do).

**Why ten bubbles and not five.** A periodic cell with two grains must contain
an even number of grain boundaries: a single interface would have to jump back
to the other grain somewhere, and that place is a second interface. The
reference avoids the pair by simulating a HALF-grain, with symmetry planes at
x = 0 and x = 600 nm and the boundary in the middle; its periodic continuation
is the full grain, 1200 nm wide, with boundaries at 300 and 900 nm. The
example therefore has 5 bubbles on each of the two boundaries: 10 total, in
twice the area. The quantities that matter are unchanged: the areal density is
7.4405e-6 bubbles/nm2 in both cells (5/672,000 = 10/1,344,000 nm2), the
per-bubble diffuse area is 6661.9 nm2 here against the reference's -nb 1
6664.7 (0.04%, the discrete tanh on this grid), and each bubble sees the same
600 nm of matrix across the grain (300 nm on each side of its boundary). A
600 nm periodic cell with 5 bubbles would have 300 nm grains, double the
grain-boundary density and half the gas supply per bubble; that is a
different microstructure, and the review that caught it is why this cell is
1200 nm.

* 240 x 224 cells, dx = 5 nm, `Lx = 1200 nm`, `Ly = 1120 nm`;
* bubble radius 44 nm, interface 30 nm, `eta_b = 0.5 - 0.5 tanh(2(r-R)/30)`
  (this IS the model's `gamma = 3/2` kink: both have central slope 1/30 per
  nm, so the initial profile is the equilibrium one);
* the two-kink grain profile `s1 = L(x-300) + 1 - L(x-900)` (the logistic of
  the same width), masked by `(1 - eta_b)`;
* `c_s = c_eq(h)`, i.e. `mu = 0`, built from the MODEL's own `h` (a
  hand-rolled `eta_b^2/Q` would be the mirror-kernel pattern this branch has
  been bitten by twice).

## The parameters, and their provenance

| quantity | value | source |
|---|---|---|
| curvatures `k_m`, `k_b` | 2.57e9, 9.0e10 J/m3 | Kim et al. (2022) Table 1 |
| `c_gb,eq`, `c_vb,eq` | 0.454, 0.546 | Kim's Table 1 (the Vac-Xe edge) |
| matrix equilibrium | 2.507e-13 | exp(-3 eV/kT) at 1200 K (2019) |
| `sigma_GB` | 1.5 J/m2 | 2019 |
| interface width `l` | 30 nm | 2019 (Kim's 480 nm cannot resolve a 44 nm bubble) |
| `m`, `kappa` | 3.0e8 J/m3, 3.375e-8 J/m | 2019 Eqs. (16)-(17) from `sigma_GB`, `l` |
| `gamma` | 0.922 bubble-grain, 1.5 grain-grain | Kim Eqs. (12a-b) |
| `L` | 1.5625e-11 m3/(J s) | 2019 |
| `D_g = D_v` | 1e-19 m2/s | 2019 (0.1 nm2/s) |
| `s_g0`, `s_v0` | 2.35e18, 2.35e19 /(m3 s) | 2019 (`s_v0 = 10 s_g0`) |

The interface energies do NOT depend on the width: `sqrt(kappa m) = 3.182`,
`sigma_mm = 1.5` and `sigma_mb = 1.167 J/m2` exactly (Eq. 15). This is NOT
`kimParameters()` (that factory is Kim's 480 nm interface, its 6.4e-21
diffusivities and its zero matrix fractions); the mix is the SLOTH
reference's own choice, and it is deliberate. Note the temperature mix: Kim's
curvatures and the 2.507e-13 matrix fraction are 1200 K values, while Kim's
transport coefficients are quoted at 1000 K; the reference takes Kim's
curvature with the 2019 transport and interface, and this example follows it.

One genuine difference from the reference: SLOTH uses ONE curvature for both
phases, deliberately, which makes `chi` constant and its `mu` problems
linear. The model here has per-phase curvatures (Kim's 2.57e9 / 9.0e10), so
`chi` is interpolated and the inversion is pointwise. The two codes therefore
agree qualitatively, not numerically.

## What the default run shows, and what it does not

`dt = 0.5 s`, 20 steps, `t = 10 s`: exactly the SLOTH ctest's time schedule.
But the ctest runs ONE bubble in 600 x 224 nm, while this example runs the
paper's five-bubbles-per-boundary microstructure in 1200 x 1120 nm. Measured
in this cell over the window:

* the bubble integral grows 66,619 -> 67,068 nm2 (+0.67%);
* `c_g` grows by 9.6e-10 and `c_v` by 9.6e-9 (the production; the integrated
  production budget below);
* `mu_g` mean 4.7e-23 J, `mu_v` mean 5.7e-23 J, with interface extremes of
  about +/-2e-21 J: the extremes are the PHASE-CHANGE coupling of the moving
  interfaces (they persist with the transport off and at half the mesh), not
  a supersaturation; the mean is the reference's column;
* the Helmholtz functional (the model's `lyapunov()`) falls 5.4146e-6 ->
  5.3766e-6 (production makes it non-monotone; the number is printed and
  labelled, not narrated as a decay).

It does NOT show growth: at `mu = 0` a bubble's curvature shrinks it only on
`R^2/(2 L kappa) = 1839 s`, so less than 0.2 nm in this window, and the
reference production needs `t ~ 1e7 s` to drive visible growth. The frames
show the coupled fields and lens-like bubbles, not a growing bubble. For a
growth demonstration scale the sources, the diffusivity and the mobility
together (`--source-factor`, `--diffusivity-factor`, `--mobility-factor`);
`D_ref = D` treats the constant-coefficient diffusion implicitly, but the
interfacial flux and source terms still require timestep checks. In particular,
the mobility is sensitive to the timestep:
its explicit stability and coupling ceilings scale as `1/L` (the baseline is
`L m dt = 2.3e-3`, with a ~214 s nonlinear ceiling and the reference's ~400 s
staggered-coupling estimate at dx = 5 nm). The numbers in any growth demo
must be MEASURED for the factors used, not predicted.

## The diagnostics, and which functional each one is

Per step (rank 0 prints; every reduction is global):

* `eta_b` integral in nm2: the AMOUNT of bubble phase, integrated over the
  full range with no threshold (the reference's convention), and split at
  x = 600 nm into the two boundaries' shares (the symmetry canary);
* the gas and vacancy inventories against the INTEGRATED production: the
  change is `sum_steps dt Va s_s0 (1-h)`; the measured residual is ~3e-8 of
  the production for the gas and ~4e-9 for the vacancy (about 1e-15 of the
  inventory total), which is the transform's roundoff, not a scheme
  residual. The inventory integrals use a compensated sum: a plain
  sequential sum over 54k cells leaves ~1e-13 relative, enough to fake a
  residual;
* `mu_g` and `mu_v` mean and min/max. The mean is the reference's
  `mu_*_average`; the min/max are the interface coupling (see above). The
  vacancy rises ten times faster and carries the larger Gibbs-Thomson weight
  (0.546 against 0.454);
* the model's Helmholtz functional, labelled as such.

## The reference comparison: read the CSVs carefully

To reproduce the reference's ctest-shaped cell, set `kBubbles = 1`
(Python: `BUBBLES = 1`), `kLy = 224e-9` and `kNy = 45` (the reference's
`round(224/5)` cells per period): the cell is then 1200 x 224 nm with one
bubble on each of the two boundaries, the periodic mirror of their `-nb 1`
half-cell, and the bubble integral starts at 2 x 6664.7 nm2. Leaving the
domain at 1120 nm and only reducing the count is a different spacing, not the
reference's cell.

The SLOTH `ref/*.csv` files label their columns `Time[s]` and
`Density[J.m-3]`, but the VALUES are nondimensional: the ctest's `t = 100`
is 10 s, and `Sigma ~ 8.8` is in units of 64e9 J/m3. Their energy column is
the GRAND potential, not the Helmholtz printed here; at `mu = 0` the two
share only the barrier part, and with production neither is monotone. Their
`eta_b0_integral` at t = 0 (6664.66) is `pi * 44^2 * 1.09` in nm2, the
diffuse area of the 44 nm circle: a useful sanity line. Do not build a
per-parameter nondimensional-to-SI table (their nondimensionalization is not
one coherent system for every parameter); map the quantities instead: width
30 nm, decay 7.5 nm, `sqrt(kappa m) = 3.18 J/m2`, `L kappa = 0.527 nm2/s`,
`D`, the production rates.

## The numerical notes

* The equilibrium logistic decay is `sqrt(kappa/(2 m)) = 7.5 nm`, 1.5 cells
  at dx = 5 nm: the diffusive interface is barely resolved. The ENERGETICS
  are fine (the spectral method is exponentially accurate on an analytic
  profile), but the lens angle carries a diffuse-core bias of order a degree;
  the checked angle lives in `fission_gas.bubble_gb`, not here.
* A moving interface changes the local equilibrium composition. To separate
  that effect from artificial transport, set both production rates and the
  phase mobility to zero, leaving diffusion on. The initial uniform `mu`
  should then keep both inventories stationary **pointwise**, not just in
  the mean. This control does not establish positivity in an evolving run.
* The frame payload is 12 ASCII arrays per frame, about 13 MB at 240 x 224;
  the default writes two frames. The run takes about 4 s serial.

## Run it

```bash
# C++ (from the repository root; the output lands in ./out_fission_gas):
./build/examples/fission_gas                       # 20 steps, t = 10 s
./build/examples/fission_gas out_try 200 50        # 200 steps, a frame every 50
./build/examples/fission_gas out_demo 200 100 --source-factor 1e4 \
    --diffusivity-factor 100 --mobility-factor 10  # a growth demo (measure it)
./scripts/verify_vti.sh out_fission_gas            # the REAL VTK reader

# Python mirror (needs the spack env Python and the built module):
PYTHONPATH=$PWD/build/python python examples/15_fission_gas/fission_gas.py
PYTHONPATH=$PWD/build/python python examples/15_fission_gas/fission_gas.py 5
```

## One GPU

Select the CUDA build explicitly; one process on one GPU needs no `mpirun`:

```bash
source envAlouette.sh build-gpu
OMP_NUM_THREADS=1 OMP_PROC_BIND=false \
  ./build-gpu/examples/fission_gas out_fission_gas_cuda 20 20 --execution cuda
./scripts/verify_vti.sh out_fission_gas_cuda

OMP_NUM_THREADS=1 OMP_PROC_BIND=false \
  PYTHONPATH=$PWD/build-gpu/python \
  python examples/15_fission_gas/fission_gas.py 20 --device cuda
```

Host remains the default. Both the C++ driver and the Python mirror use the
composable `FieldState` (`makePeriodicState` / `FieldState.periodic`),
`SpectralEvolutionProblem` wrapping `FissionGas`, and `VtiPostProcessing`
(with `with alouette.session():` in Python). The CUDA path runs the same
`FissionGas` model through the device companion qualified by
`gpu.fission_io_2d/3d`, `gpu.step_assembly_2d/3d` and `gpu.cli_fission_gas`:
the five evolved fields stay device-resident, VTK I/O stages them explicitly
via `VtiPostProcessing`, and the seven derived arrays are recomputed for each
frame directly from `FieldState` (staging to Host automatically on device).
`--cuda-transport staged|aware` selects the distributed FFT transport policy
(`staged` is the default; `aware` requires CUDA-aware MPI), and
`--cuda-share-device` is for MPI correctness runs with several ranks on one GPU,
not a performance recommendation. The Python mirror remains SERIAL-ONLY (see
below), so use the C++ driver for `mpirun`.
The Host and CUDA trajectories agree to roundoff (measured maximum relative
difference ~1e-14 in every evolved field over 20 steps), and the production
budget's residual stays at its printed roundoff level.

The Python mirror reproduces the same configuration through
`alouette.FissionGas`, passing every constructor keyword EXPLICITLY (the
binding's defaults are Kim's 480 nm set), and writes
`out_fission_gas_py/`. `--device cuda` selects the binding's CUDA solver;
`--device host` (the default) is the same run as before. The mirror is SERIAL
ONLY (np = 1): the binding
returns the model's derived fields as the LOCAL slab, so the mirror's
c construction cannot feed `setField` at np > 1 until the stage-5 binding
coverage lands, and it refuses `alouette.size() > 1` up front with that
reason. The C++ driver IS correct under `mpirun` (every diagnostic is a
global reduction, and the writer picks the `.pvti` mosaic by itself) -- run
that one for the parallel path. At np = 1 the two drivers print the same
diagnostics; they are not bit-identical (the mirror rebuilds the IC with
numpy, whose vectorized arithmetic can differ in the last bit; the
byte-exact binding check is `fission_gas.python`, not this example).

There is deliberately NO `--checkpoint` option. The five-field
checkpoint/restart is not checked yet, and an
example is user-facing documentation; `06_checkpoint_restart` teaches the
pattern on a checked model.

## What this is not

No nucleation (the bubbles are initialised), no gas release through the
periodic boundary, no elastic coupling, no grain tracking, and no
reproduction of the 2019 paper's results. The 20-step window is a smoke run
of the coupled fields, not a growth or validation claim; the reference
comparison is qualitative (different cell size, number of bubbles, curvature
model and discretization).
