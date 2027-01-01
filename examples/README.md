# Examples

Runnable, documented examples of how to use `alouette`. Each directory holds one
self-contained program that builds and runs, plus a `README.md` that presents the
physics, the equations solved, and what to change to make it yours.

These are **not checks**. They print rather than assert, they deliberately pick
small and sometimes slow configurations so the physics is visible, and they are
not registered as ctest tests. The *checked* versions of the same workflows live in
`tests/`, this directory's job is to be read and copied.

## The common skeleton

Every example follows the same composable multiphysics workflow, built from
`Parameters`, `Coefficient`, `FieldState`, `Problem`, `Coupling`, and
`PostProcessing` (with `with alouette.session():` managing runtime startup and
teardown in Python):

```
1. parameters     typed Parameters container (grid, dt, material/solver knobs)
2. grid & state   SpectralGrid2D/3D (or BoundaryGrid) + decomposition-matched
                  FieldState (makePeriodicState / FieldState.periodic)
3. initial state  initializeField(name, Coefficient) or fill over the local
                  slab using GLOBAL coordinates
4. problems       SpectralEvolutionProblem / HomogenizationProblem /
                  BoundaryEvolutionProblem / SteadyConductionProblem
5. coupling       StaggeredCoupling or PicardCoupling (transactional commit /
                  rollback across MPI ranks)
6. post-process   VtiPostProcessing, CheckpointPostProcessing (HDF5 FieldState),
                  CsvDiagnosticsPostProcessing
7. time loop      explicit user-owned loop calling coupling.execute(state, t, dt)
                  and post-processing hooks; final diagnostics
```

Three rules the examples exist to teach, and which bite only under `mpirun`:

* **the initial condition is a function of the global cell index**: a
  local-index-only coordinate gives every rank the same wave and the run silently
  changes with `np`;
* **every collective call is called by every rank**: `execute()`, `lyapunov()`,
  `saveFieldStateH5()` / `loadFieldStateH5()`, and `VtiPostProcessing`;
  put the `printf` in a rank-0 guard, never the collective;
* **the writer picks `.vti` vs `.pvti` by itself**: nothing in a driver branches
  on `np` for that.

`support.h` holds the shared example helpers (decomposition-safe noise, global
reductions, the rank-0 guard, and `makePeriodicState`), each documented with
the trap it avoids.

## The suite

| # | Example | Model | Teaches | Python mirror |
|---|---|---|---|---|
| 01 | [spinodal_decomposition](01_spinodal_decomposition/README.md) | `spinodal_ch` (CH) | the minimal complete workflow; `add()` and `addDerived()` | `spinodal_decomposition.py` |
| 02 | [grain_growth](02_grain_growth/README.md) | `grain_growth` (4-field AC) | multi-field layouts; a tanh initial condition; why `S > 0` | `grain_growth.py` |
| 03 | [grandPotential](03_grand_potential/README.md) | `gp_fixture` (KKS) | a derived field (`mu`) in the frames; a two-phase window | `grandPotential.py` |
| 04 | [coupled_thermal](04_coupled_thermal/README.md) | `ThermalPhaseField` | two coupled physics; derived `T` and `alpha`; the Gibbs–Thomson radius | `coupled_thermal.py` |
| 05 | [custom_model](05_custom_model/README.md) | hand-written CH | the whole `Model` contract, for your own physics | `custom_model.py` |
| 06 | [checkpoint_restart](06_checkpoint_restart/README.md) | `spinodal_ch` | stop and continue the SAME trajectory (HDF5, any np) | `checkpoint_restart.py` |
| 07 | [parallel_output](07_parallel_output/README.md) | `spinodal_ch` | `mpirun`, the `.pvti` mosaic, and the global-index IC | `parallel_output.py` |
| 08 | [three_dimensional](08_three_dimensional/README.md) | `spinodal_ch` | 3D is the general case; `host(i,j,k)` and the 2D-accessor trap | `three_dimensional.py` |
| 09 | [data_driven_run](09_data_driven_run/README.md) | any declared | a driver configured by the JSON alone (the CLI's pattern) | `data_driven_run.py` |
| 10 | [new_free_energy](10_new_free_energy/README.md) | (a JSON) | declaring and validating a NEW free energy | `new_free_energy.py` |
| 11 | [python_bindings](11_python_bindings/README.md) | `gp_fixture` | the Python surface itself: SPMD, views, `gather`, derived frames | `run.py` |
| 12 | [thermal_cell](12_thermal_cell/README.md) | `spinodal_ch` + disk | the steady cell problem: the two laminate limits, the Hashin–Shtrikman bounds, one frame per load; `--structure` reads a Mérope voxelization OR a grayscale-PNG label image (with a per-phase surface-fraction summary); `--conductivity` evaluates a compiled MFront property per voxel | `thermal_cell.py` |
| 13 | [mechanics_cell](13_mechanics_cell/README.md) | (a per-voxel stiffness field) | the steady **elastic** tensor cell: the 2D generalized-plane-strain five-load sweep, the 6×6 $C^\*$; `--mgis` drives the same solve through a compiled MFront behaviour (needs `ALOUETTE_WITH_MGIS=ON`) | `mechanics_cell.py` |
| 14 | [effective_properties](14_effective_properties/README.md) | `spinodal_ch` + the M4/M5 cells | the microstructure → effective-properties pipeline via `FieldState`, `SpectralEvolutionProblem`, `HomogenizationProblem`, `VtiPostProcessing`, and HDF5 `FieldState` checkpoints (`saveFieldStateH5` / `loadFieldStateH5`); Python adds `PhaseFieldMap` + `LaminateLaw` + `MechanicsCell` | `effective_properties.py` |
| 15 | [fission_gas](15_fission_gas/README.md) | `FissionGas` (hand-written) | the coupled AC/CH grand-potential fission-gas model in SI via `FieldState`, `SpectralEvolutionProblem`, and `VtiPostProcessing`: bubbles on two periodic grain boundaries, the `mu = 0` initial condition, production-driven inventories and their budget | `fission_gas.py` |
| 16 | [composable_multiphysics](16_composable_multiphysics/README.md) | `spinodal_ch` + `HomogenizationProblem` | end-to-end composable multiphysics (`Parameters`, `Coefficient`, `FieldState`, `StaggeredCoupling`, `CsvDiagnosticsPostProcessing`, `VtiPostProcessing`), declarative `alouette run config.json`, Python `alouette.session()`, and out-of-tree Schema v2 plugin (`external_consumer/`) | `composable_multiphysics.py` |
| 17 | [composable_equations](17_composable_equations/README.md) | `EquationSystem` + `cahnHilliard` | heat diffusion, closed and driven Cahn–Hilliard, frozen input `T`, comparison of C++, Python and `alouette run` | `equation_frontends.py` |
| 18 | [coupling_diagnostics_rollback](18_coupling_diagnostics_rollback/README.md) | `spinodal_ch` + `HomogenizationProblem` | `SolveReport` diagnostics (`tolerance`, `failing_problem`), forced failure rollback, retry parity, and HDF5 restart | `coupling_diagnostics_rollback.py` |
| 19 | [abm_fieldstate_restart](19_abm_fieldstate_restart/README.md) | `EquationSystem` + ABM(3) | exact assembled ABM `FieldState` v2 checkpoint/restart preserving multistep history and frozen inputs | `abm_fieldstate_restart.py` |

## Build and run

```bash
# one-time configure + env setup (see AGENTS.md, "Build, Configure & Test"):
./configureAlouette.sh
source ./envAlouette.sh build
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

The periodic 2D ceiling is `min(Ny, floor(Nx/2)+1)` for default `r2c` or
`min(Ny,Nx)` for `c2c`. Supported two-axis 3D layouts also write `.pvti`.
See the [rank and output notes](../docs/USER_MANUAL.md#7-mpi-cuda-and-output-conventions).

## Declarative CLI (`alouette run`) and out-of-tree plugins

`examples/16_composable_multiphysics/` also demonstrates running the same
composable workflow without writing C++ or Python via `alouette run`, and
consuming an installed Alouette prefix from a standalone CMake project:

```bash
# Declarative JSON config (supports --dry-run and dotted --set overrides):
./build/src/alouette run examples/16_composable_multiphysics/config.json --dry-run
OMP_NUM_THREADS=1 ./build/src/alouette run examples/16_composable_multiphysics/config.json \
    --set coupling.steps=10

# Out-of-tree Schema v2 physics plugin via find_package(Alouette):
cmake --install build --prefix /path/to/alouette-install
cmake -S examples/16_composable_multiphysics/external_consumer \
      -B build-out-of-tree \
      -DAlouette_DIR=/path/to/alouette-install/lib/cmake/Alouette
cmake --build build-out-of-tree
OMP_NUM_THREADS=1 ./build-out-of-tree/out_of_tree_app
```

See [16_composable_multiphysics/README.md](16_composable_multiphysics/README.md)
for details on `external_consumer/physics/custom_ch.json` and runtime parameter
overrides with `loadPhysics`.

## Python mirrors

All 16 examples have a Python mirror (`<name>.py` in the same directory;
`11_python_bindings` is Python-only and uses `run.py`). Every mirror uses
`with alouette.session():` so live Kokkos/MPI handles are released cleanly
before `finalize()` runs. Use the environment Python and the matching built
module on `PYTHONPATH`:

```bash
source ./envAlouette.sh build
OMP_NUM_THREADS=1 python3 examples/01_spinodal_decomposition/spinodal_decomposition.py
OMP_NUM_THREADS=1 mpirun -x OMP_NUM_THREADS=1 -np 4 \
    python3 examples/07_parallel_output/parallel_output.py
```

They print rather than assert, exactly like the C++ suite, and take an optional
step-count (or `max_iter` in `13_mechanics_cell`) override as `argv[1]`. A
script has no build step to rot it against the library, so the single ctest
entry `examples.python_smoke` runs every mirror with `argv[1] = "5"` and checks
exit codes only — a rot alarm, not a physics check. The same rules apply in
Python (every rank runs the same calls; periodic ICs use the GLOBAL
`(Nz, Ny, Nx)` grid).

## Conventions the examples assume

**Units.** The examples are nondimensional except `15_fission_gas`, which is
SI: the material coefficients are quoted in SI
and the point of that example is the application case. Its README states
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
