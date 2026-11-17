# Examples

Runnable, documented examples of how to use `alouette`. Each directory holds one
self-contained program that builds and runs, plus a `README.md` that presents the
physics, the equations solved, and what to change to make it yours.

These are **not checks**. They print rather than assert, they deliberately pick
small and sometimes slow configurations so the physics is visible, and they are
not registered as ctest tests. The *checked* versions of the same workflows live in
`tests/`, this directory's job is to be read and copied.

## The common skeleton

Every example is the same seven steps, in the same order, with the same section
comments, so the differences between them are exactly the interesting parts:

```
1. model          build the Model (generated / generated-by-name / hand-written)
2. grid           SpectralGrid2D: the GLOBAL box (a 2D problem is Nz = 1)
3. solver         StabilizedSemiImplicit solver(grid, model, dt)
4. initial state  fill the solver's OWN fields over this rank's LOCAL slab,
                  with coordinates from the GLOBAL index
5. output         OutputSeries: one directory, one .pvd, every array in one frame
6. time loop      step(); snapshot every N; report
7. final report   lyapunov(), means, where the files are
```

Three rules the examples exist to teach, and which bite only under `mpirun`:

* **the initial condition is a function of the global cell index**: a
  local-index-only coordinate gives every rank the same wave and the run silently
  changes with `np`;
* **every collective call is called by every rank**: `lyapunov()`, `write()`,
  `save_checkpoint()`; put the `printf` in a rank-0 guard, never the collective;
* **the writer picks `.vti` vs `.pvti` by itself**: nothing in a driver branches
  on `np` for that.

`support.h` holds the three helpers those rules need (decomposition-safe noise,
global reductions, the rank-0 guard), each documented with the trap it avoids.

## The suite

| # | Example | Model | Teaches | Python mirror |
|---|---|---|---|---|
| 01 | [spinodal_decomposition](01_spinodal_decomposition/README.md) | `spinodal_ch` (CH) | the minimal complete workflow; `add()` and `add_derived()` | `spinodal_decomposition.py` |
| 02 | [grain_growth](02_grain_growth/README.md) | `grain_growth` (4-field AC) | multi-field layouts; a tanh initial condition; why `S > 0` | `grain_growth.py` |
| 03 | [grand_potential](03_grand_potential/README.md) | `gp_fixture` (KKS) | a derived field (`mu`) in the frames; a two-phase window | `grand_potential.py` |
| 04 | [coupled_thermal](04_coupled_thermal/README.md) | `ThermalPhaseField` | two coupled physics; derived `T` and `alpha`; the Gibbs–Thomson radius | `coupled_thermal.py` |
| 05 | [custom_model](05_custom_model/README.md) | hand-written CH | the whole `Model` contract, for your own physics | `custom_model.py` |
| 06 | [checkpoint_restart](06_checkpoint_restart/README.md) | `spinodal_ch` | stop and continue the SAME trajectory (HDF5, any np) | `checkpoint_restart.py` |
| 07 | [parallel_output](07_parallel_output/README.md) | `spinodal_ch` | `mpirun`, the `.pvti` mosaic, and the global-index IC | `parallel_output.py` |
| 08 | [three_dimensional](08_three_dimensional/README.md) | `spinodal_ch` | 3D is the general case; `host(i,j,k)` and the 2D-accessor trap | `three_dimensional.py` |
| 09 | [data_driven_run](09_data_driven_run/README.md) | any declared | a driver configured by the JSON alone (the CLI's pattern) | `data_driven_run.py` |
| 10 | [new_free_energy](10_new_free_energy/README.md) | (a JSON) | declaring and validating a NEW free energy | `new_free_energy.py` |
| 11 | [python_bindings](11_python_bindings/README.md) | `gp_fixture` | the Python surface itself: SPMD, views, `gather`, derived frames | `run.py` |
| 12 | [thermal_cell](12_thermal_cell/README.md) | `spinodal_ch` + disk | the steady cell problem: the two laminate limits, the Hashin–Shtrikman bounds, one frame per load; `--structure` reads a Mérope voxelization OR a grayscale-PNG label image (with a per-phase surface-fraction summary); `--conductivity` evaluates a compiled MFront property per voxel | `thermal_cell.py` |
| 13 | [mechanics_cell](13_mechanics_cell/README.md) | (a per-voxel stiffness field) | the steady **elastic** tensor cell: the 2D generalized-plane-strain five-load sweep, the 6×6 $C^\*$; `--mgis` drives the same solve through a compiled MFront behaviour (needs `ALOUETTE_WITH_MGIS=ON`) | (deferred, D14, see below) |
| 14 | [effective_properties](14_effective_properties/README.md) | `spinodal_ch` + the M4/M5 cells | the microstructure → effective-properties pipeline: `lambda*(t)` and `C*` from the same snapshots, the composite-voxel laminate rule, and the two-run checkpoint form | `effective_properties.py` |
| 15 | [fission_gas](15_fission_gas/README.md) | `FissionGas` (hand-written) | the coupled AC/CH grand-potential fission-gas model in SI: bubbles on two periodic grain boundaries, the `mu = 0` initial condition, production-driven inventories and their budget, the honest mapping to the SLOTH test1 reference | `fission_gas.py` |
| 16 | [pore_migration](16_pore_migration/README.md) | `PoreMigration` (hand-written) | thermally driven pore migration in SI: a frozen periodic `T0(y)`, the periodisation of Dirichlet boundary data, derived `psi`/`mu`/`rho_eq`/`chi`/`M_psi`, and the pore centroid against `v*` | `pore_migration.py` |
| 17 | [pore_morphology](17_pore_morphology/README.md) | `PoreMigration` (hand-written) | the pore SHAPE: a signed-distance elliptical IC, the covariance semi-axes and a diffuse-interface perimeter in a CSV, and the single-pore collar rule; Python-only (no C++ program) | `pore_morphology.py` (the example itself) |
| 18 | [boundary_pore](18_boundary_pore/README.md) | `BoundaryPoreSolver` + `PoreMigration` | native mixed-boundary joint stepping; full 25 µm-diameter Cartesian pore near the cold edge, local NumPy ICs, VTK and complete-history restart; smoke and overnight presets | `boundary_pore.py` (Python-only) |

## Build and run

```bash
# one-time per shell (see AGENTS.md, "Build / test"):
source /tmp/alouette_env.sh
export CMAKE_PREFIX_PATH=$PWD/.spack-env/view:$CMAKE_PREFIX_PATH

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # once, or after CMakeLists edits
cmake --build build -j8                          # builds the examples too
```

Run one (from the repository root, so relative paths resolve):

```bash
./build/examples/spinodal_decomposition            # out_spinodal/, 1000 steps
./build/examples/spinodal_decomposition out_try 300
```

Run one **in parallel** (the parallel example):

```bash
OMP_NUM_THREADS=1 mpirun -np 4 ./build/examples/parallel_output out_np4 600
./scripts/verify_vti.sh out_np4      # the real VTK reader, not a text scan
```

`OMP_NUM_THREADS=1` on `mpirun` is not optional on a small box: Kokkos' OpenMP
backend otherwise runs `nproc` threads in EVERY rank. (Kokkos prints an
`OMP_PROC_BIND` advisory at startup either way; it is harmless.)

The 2D rank ceiling is `np <= min(Nx, Ny)`; a two-axis decomposition cannot be
written to `.pvti` yet. Both are in `docs/HEFFTE_LIMITATION.md`.

## Python mirrors

Every C++ example has a Python mirror (`<name>.py` in the same directory) that
reproduces the same workflow through the `alouette` module, same model, grid,
dt and printed diagnostics. Three examples are **Python-only** and have no C++
program: `11_python_bindings` (the binding tour) and `17_pore_morphology` (the
shape diagnostics, whose subject is numpy reductions and a CSV), and
`18_boundary_pore` (the native mixed-boundary driver); for those the
script IS the example. Three qualification notes. (`12_thermal_cell`'s
mirror prints the physics but writes no frame: the Python `OutputSeries` binds
Solver fields, and the cell is not a Solver, the mirror's header says why.
`13_mechanics_cell` has no mirror yet: it is **deferred by design note D14**
(the CLI and the Python binding are not in M5's exit check, and the binding has
no `LocalLaw`/`MgisLaw` analogue today). The smoke entry below enumerates
`examples/*/*.py`, so an absent mirror is simply not enumerated, never a
failure.) They need the spack-env Python (the only supported interpreter) and
the built module on `PYTHONPATH`:

```bash
export PYTHONPATH=$PWD/build/python
python examples/01_spinodal_decomposition/spinodal_decomposition.py
OMP_NUM_THREADS=1 mpirun -x OMP_NUM_THREADS=1 -np 4 \
    python examples/07_parallel_output/parallel_output.py
```

They print rather than assert, exactly like the C++ suite, and take an optional
step-count override as `argv[1]`. A script has no build step to rot it against
the library, so the single ctest entry `examples.python_smoke` runs every
mirror with a tiny step count and checks exit codes only, a rot alarm, not a
physics check. The same rules apply in Python (every rank runs the same calls;
periodic ICs use the GLOBAL `(Nz, Ny, Nx)` grid; example 18 instead transfers
LOCAL `(1, local_ny, nx)` arrays). The API is documented in
`AGENTS.md` ("Python interface (M8)") and checked in `tests/python/` (`m8.*`).

## Conventions the examples assume

**Units.** The examples are nondimensional except `15_fission_gas` and
`16_pore_migration`, `17_pore_morphology` and `18_boundary_pore`, which are SI:
the material coefficients are quoted in SI
and the point of those examples is the application case. Their READMEs state
the provenance of every number.

* **Non-dimensional units.** `f` and `kappa` carry no units; real units are a
  prerequisite for the application layer.
* **2D is `Nz = 1`**, and one integrator/codegen/FFT layer serves both 2D and 3D.
* **Free energies are declared in JSON and code-generated.** Adding one is adding
  a JSON (example 10); adding a *kind* of PDE is a class behind `Model`
  (example 05). Never touch the integrator.
* The examples write to `out_*` directories, which `.gitignore` covers.

## Where to go next

* `AGENTS.md`, the project's orientation: build, tests, traps, conventions.
* `docs/README.md`: which document is authoritative for what.
* `tests/`, the checked versions of these workflows, with the assertions and the
  measured tolerances.
